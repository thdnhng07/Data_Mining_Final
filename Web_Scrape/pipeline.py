"""
pipeline.py — Crawl → classify → write orchestration glue.

Both backfill.py and incremental.py call into this module.
Classifier logic is not smeared across both crawlers.

Public API:
    process_article(raw: dict) -> tuple[dict, list[dict]]
        → (article_row, ticker_rows)

    build_article_row(raw, macro_tags, ticker_matches) -> dict
    build_ticker_row(article_id, match, publish_time, source) -> dict

Field mapping from library output → schema columns:
    library "content"       → schema "markdown_content"  (already markdown via html2text)
    stripped markdown       → schema "content"            (plain text)
    library "tags" (str)    → schema "tags" (list[str])   (split on comma)
    publish_time (str|dt)   → schema "publish_time"       (tz-aware VNT datetime)
"""

from __future__ import annotations

import logging
import re
import unicodedata
from datetime import datetime, timezone
from typing import Any

import hashlib
import unicodedata
from datetime import timedelta, timezone
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from dateutil import parser as dateutil_parser

from Web_Scrape.classifier.macro import classify_macro
from Web_Scrape.classifier.ticker import TickerMatch, extract_tickers

VNT = timezone(timedelta(hours=7))

_TRACKING_PARAMS = frozenset({
    "utm_source", "utm_medium", "utm_campaign", "utm_content", "utm_term",
    "ref", "fbclid", "gclid", "source", "from", "_ga",
})


def canonicalize_url(raw_url: str) -> str:
    parsed = urlparse(raw_url)
    clean_params = sorted(
        [(k, v) for k, v in parse_qsl(parsed.query) if k not in _TRACKING_PARAMS]
    )
    path = parsed.path.rstrip("/") or "/"
    return urlunparse((
        parsed.scheme, parsed.netloc, path,
        parsed.params, urlencode(clean_params), "",
    ))


def url_hash(canonical_url: str) -> str:
    return hashlib.sha256(canonical_url.encode()).hexdigest()[:16]


def parse_vi_timestamp(raw_ts: str) -> datetime | None:
    if not raw_ts or not raw_ts.strip():
        return None
    s = raw_ts.strip()
    now = datetime.now(tz=VNT)

    m = re.search(r"(\d+)\s*giờ\s*trước", s, re.IGNORECASE)
    if m:
        return now - timedelta(hours=int(m.group(1)))
    m = re.search(r"(\d+)\s*phút\s*trước", s, re.IGNORECASE)
    if m:
        return now - timedelta(minutes=int(m.group(1)))
    m = re.search(r"(\d+)\s*ngày\s*trước", s, re.IGNORECASE)
    if m:
        return now - timedelta(days=int(m.group(1)))
    m = re.search(r"[Hh]ôm\s*nay[,\s]+(\d{1,2}):(\d{2})", s)
    if m:
        return now.replace(hour=int(m.group(1)), minute=int(m.group(2)), second=0, microsecond=0)
    m = re.search(r"[Hh]ôm\s*qua[,\s]+(\d{1,2}):(\d{2})", s)
    if m:
        yesterday = now - timedelta(days=1)
        return yesterday.replace(hour=int(m.group(1)), minute=int(m.group(2)), second=0, microsecond=0)
    m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4})(?:\s+(\d{1,2}):(\d{2}))?", s)
    if m:
        try:
            return datetime(
                int(m.group(3)), int(m.group(2)), int(m.group(1)),
                int(m.group(4) or 0), int(m.group(5) or 0),
                tzinfo=VNT,
            )
        except ValueError:
            pass
    try:
        dt = dateutil_parser.parse(s, dayfirst=True)
        return dt.replace(tzinfo=VNT) if dt.tzinfo is None else dt.astimezone(VNT)
    except (ValueError, OverflowError):
        return None

logger = logging.getLogger(__name__)

_MARKDOWN_STRIP = re.compile(r"[#*`>\[\]_~]")


def _strip_markdown(text: str) -> str:
    """Rough markdown → plain text. Removes formatting markers, keeps content."""
    if not text:
        return ""
    return _MARKDOWN_STRIP.sub("", text).strip()


def _parse_publish_time(raw: Any) -> datetime | None:
    """
    Normalize publish_time from library output to a tz-aware VNT datetime.

    Library returns one of:
      - datetime object (possibly naive, possibly UTC)
      - str ("15 phút trước", ISO 8601, "DD/MM/YYYY", ...)
      - None / NaN
    """
    if raw is None:
        return None

    # Already a datetime
    if isinstance(raw, datetime):
        if raw.tzinfo is None:
            return raw.replace(tzinfo=VNT)
        return raw.astimezone(VNT)

    # Pandas NaT or float NaN
    try:
        import pandas as pd
        if pd.isnull(raw):
            return None
    except Exception:
        pass

    # String → parse_vi_timestamp
    if isinstance(raw, str):
        parsed = parse_vi_timestamp(raw)
        return parsed  # already VNT-aware from parser

    return None


def _parse_tags(raw: Any) -> list[str]:
    """Library returns tags as comma-separated string or None."""
    if not raw:
        return []
    if isinstance(raw, list):
        return [str(t).strip() for t in raw if str(t).strip()]
    return [t.strip() for t in str(raw).split(",") if t.strip()]


def _safe_int(val: Any) -> int | None:
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _safe_str(val: Any) -> str:
    if val is None:
        return ""
    # Handle pandas NaN
    try:
        import math
        if isinstance(val, float) and math.isnan(val):
            return ""
    except Exception:
        pass
    return str(val).strip()


# ---------------------------------------------------------------------------
# Row builders
# ---------------------------------------------------------------------------

def build_article_row(
    raw: dict,
    macro_tags: list[str],
    ticker_matches: list[TickerMatch],
) -> dict:
    """
    Assemble a single article dict conforming to ARTICLES_SCHEMA.

    raw keys (from library DataFrame row as dict):
        url, title, short_description, content (markdown), publish_time,
        crawled_time (optional), author, category, tags, view_counts,
        image_url, site_name (= source), feed_source (for crawl_method).
    """
    url = _safe_str(raw.get("url") or raw.get("link", ""))
    canonical = canonicalize_url(url) if url else ""
    article_id = url_hash(canonical) if canonical else ""

    markdown_content = _safe_str(raw.get("content", ""))
    plain_content = _strip_markdown(markdown_content)

    publish_time = _parse_publish_time(raw.get("publish_time"))
    crawled_time = raw.get("crawled_time") or datetime.now(timezone.utc)
    if isinstance(crawled_time, str):
        crawled_time = _parse_publish_time(crawled_time) or datetime.now(timezone.utc)

    source = _safe_str(raw.get("site_name") or raw.get("source", ""))

    # crawl_method: infer from feed_source URL or explicit key
    crawl_method = _safe_str(raw.get("crawl_method", ""))
    if not crawl_method:
        feed_source = _safe_str(raw.get("feed_source", ""))
        crawl_method = "rss" if "rss" in feed_source.lower() else "sitemap"

    return {
        "article_id":        article_id,
        "url":               canonical or url,
        "source":            source,
        "title":             _safe_str(raw.get("title", "")),
        "short_description": _safe_str(raw.get("short_description", "")),
        "content":           plain_content,
        "markdown_content":  markdown_content,
        "publish_time":      publish_time,
        "crawled_time":      crawled_time,
        "author":            _safe_str(raw.get("author", "")),
        "category":          _safe_str(raw.get("category", "")),
        "tags":              _parse_tags(raw.get("tags")),
        "view_counts":       _safe_int(raw.get("view_counts")),
        "image_url":         _safe_str(raw.get("image_url", "")),
        "macro_topics":      macro_tags,
        "is_macro":          len(macro_tags) > 0,
        "has_tickers":       len(ticker_matches) > 0,
        "crawl_method":      crawl_method,
    }


def build_ticker_row(
    article_id: str,
    match: TickerMatch,
    publish_time: datetime | None,
    source: str,
) -> dict:
    """Assemble a single ticker dict conforming to ARTICLE_TICKERS_SCHEMA."""
    return {
        "article_id":    article_id,
        "ticker":        match.ticker,
        "exchange":      match.exchange,
        "mention_count": match.mention_count,
        "match_source":  match.match_source,
        "match_type":    match.match_type,
        "confidence":    float(match.confidence),
        "publish_time":  publish_time,
        "source":        source,
    }


def process_article(raw: dict) -> tuple[dict, list[dict]]:
    """
    Classify a raw article dict from the library and build schema-conformant rows.

    Args:
        raw: dict from a library DataFrame row (as dict).

    Returns:
        (article_row, ticker_rows)
        article_row  — one dict matching ARTICLES_SCHEMA
        ticker_rows  — zero or more dicts matching ARTICLE_TICKERS_SCHEMA
    """
    title = _safe_str(raw.get("title", ""))
    # Use plain content for classification (markdown syntax creates noise)
    markdown_content = _safe_str(raw.get("content", ""))
    plain_content = _strip_markdown(markdown_content)

    macro_tags = classify_macro(title, plain_content)
    ticker_matches = extract_tickers(title, plain_content)

    article_row = build_article_row(raw, macro_tags, ticker_matches)

    ticker_rows = [
        build_ticker_row(
            article_row["article_id"],
            m,
            article_row["publish_time"],
            article_row["source"],
        )
        for m in ticker_matches
    ]

    return article_row, ticker_rows
