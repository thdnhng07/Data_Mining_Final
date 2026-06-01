"""
crawlers/incremental.py — RSS-based incremental crawl (for cron).

Why sync (not async)? RSS feeds are small: ~50 items × 8 sites = 400 URLs.
Of those, typically 50–100 are new per run. Async overhead is not worth
the complexity. The bottleneck is per-article HTML fetch, handled one at
a time with a polite delay.

Flow:
  1. For each site with RSS URLs:
       Crawler(site_name).get_articles_from_feed(limit_per_feed=50)
  2. Canonicalize each URL, compute hash.
  3. Filter to new URLs only (query SeenURLStore).
  4. For each new URL, fetch full article via BatchCrawler.fetch_details_for_urls().
  5. Classify → write articles + tickers.
  6. Mark URLs as seen in SQLite.

Sites without RSS (cafef, vneconomy, baodautu, ktsg, dddn) are skipped
in incremental mode — their articles are captured via backfill / sitemap crawl.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from Web_Scrape.config.sites import SITES, SiteConfig
from Web_Scrape.pipeline import process_article
from Web_Scrape.storage.state import SeenURLStore
from Web_Scrape.storage.writer import write_articles, write_tickers

from Web_Scrape.pipeline import canonicalize_url, url_hash

logger = logging.getLogger(__name__)

_RSS_LIMIT = 50   # articles per feed per run
_BATCH_SIZE = 25  # rows per parquet write


@dataclass
class IncrementalReport:
    total_checked: int = 0
    total_new: int = 0
    total_written: int = 0
    total_tickers: int = 0
    skipped_seen: int = 0
    failed_urls: list[str] = field(default_factory=list)
    sites_processed: list[str] = field(default_factory=list)
    sites_skipped_no_rss: list[str] = field(default_factory=list)


def _get_stubs(site_name: str) -> list[dict]:
    """Fetch article stubs from RSS feeds for a site."""
    try:
        from vnstock_news.core.crawler import Crawler
    except ImportError as exc:
        logger.error("Cannot import Crawler: %s", exc)
        return []

    try:
        crawler = Crawler(site_name=site_name)
        stubs = crawler.get_articles_from_feed(limit_per_feed=_RSS_LIMIT)
        return stubs if stubs else []
    except Exception as exc:
        logger.warning("get_articles_from_feed failed for %s: %s", site_name, exc)
        return []


def _fetch_details(site_name: str, urls: list[str]) -> list[dict]:
    """Fetch full article content for a list of URLs."""
    if not urls:
        return []
    try:
        from vnstock_news.core.batch import BatchCrawler
    except ImportError as exc:
        logger.error("Cannot import BatchCrawler: %s", exc)
        return []

    try:
        site_cfg = SITES[site_name]
        crawler = BatchCrawler(
            site_name=site_name,
            request_delay=site_cfg.request_delay,
        )
        df = crawler.fetch_details_for_urls(urls)
        if df is None or len(df) == 0:
            return []
        return df.to_dict(orient="records")
    except Exception as exc:
        logger.warning("fetch_details_for_urls failed for %s: %s", site_name, exc)
        return []


def _stub_url(stub: dict) -> str:
    """Extract URL from a stub dict — field name varies by library version."""
    return stub.get("url") or stub.get("link") or stub.get("href", "")


def incremental_run(
    output_dir: Path,
    state_path: Path,
) -> IncrementalReport:
    """
    Run one incremental sweep across all sites with RSS feeds.

    Args:
        output_dir: Root parquet output directory.
        state_path: Path to SQLite seen-URL database.

    Returns:
        IncrementalReport with counts.
    """
    report = IncrementalReport()
    output_dir.mkdir(parents=True, exist_ok=True)

    with SeenURLStore(state_path) as store:
        for site_name, cfg in SITES.items():
            if not cfg.rss_urls:
                report.sites_skipped_no_rss.append(site_name)
                logger.debug("Skipping %s (no RSS URLs configured)", site_name)
                continue

            logger.info("Incremental: processing %s (%d RSS feeds)", site_name, len(cfg.rss_urls))
            report.sites_processed.append(site_name)

            # 1. Fetch stubs from RSS
            stubs = _get_stubs(site_name)
            if not stubs:
                logger.info("No stubs returned for %s", site_name)
                continue

            report.total_checked += len(stubs)

            # 2. Build (url_hash, url) candidates
            candidates: list[tuple[str, str]] = []
            for stub in stubs:
                raw_url = _stub_url(stub)
                if not raw_url:
                    continue
                canonical = canonicalize_url(raw_url)
                h = url_hash(canonical)
                candidates.append((h, canonical))

            # 3. Filter to new URLs
            new_candidates = store.filter_new(candidates, site_name)
            report.skipped_seen += len(candidates) - len(new_candidates)
            report.total_new += len(new_candidates)

            if not new_candidates:
                logger.info("No new articles for %s", site_name)
                continue

            new_urls = [url for _, url in new_candidates]
            logger.info("%s: %d new URLs to fetch", site_name, len(new_urls))

            # 4. Fetch full article details
            details = _fetch_details(site_name, new_urls)
            if not details:
                logger.warning("No details returned for %s", site_name)
                continue

            article_batch: list[dict] = []
            ticker_batch: list[dict] = []
            seen_to_mark: list[tuple[str, str, str]] = []

            for raw in details:
                raw["site_name"] = site_name
                raw["crawl_method"] = "rss"
                raw["crawled_time"] = datetime.now(timezone.utc)

                url = raw.get("url") or raw.get("link", "")
                canonical = canonicalize_url(url) if url else ""
                h = url_hash(canonical) if canonical else ""

                try:
                    article_row, ticker_rows = process_article(raw)
                except Exception as exc:
                    logger.warning("process_article failed for %s: %s", url, exc)
                    report.failed_urls.append(url)
                    continue

                article_batch.append(article_row)
                ticker_batch.extend(ticker_rows)
                seen_to_mark.append((h, canonical, site_name))

                if len(article_batch) >= _BATCH_SIZE:
                    report.total_written += write_articles(article_batch, output_dir)
                    report.total_tickers += write_tickers(ticker_batch, output_dir)
                    store.mark_seen_batch(seen_to_mark)
                    article_batch.clear()
                    ticker_batch.clear()
                    seen_to_mark.clear()

                # Polite delay between articles
                time.sleep(cfg.request_delay)

            # Flush remaining
            if article_batch:
                report.total_written += write_articles(article_batch, output_dir)
                report.total_tickers += write_tickers(ticker_batch, output_dir)
                store.mark_seen_batch(seen_to_mark)

    logger.info(
        "Incremental run done: checked=%d new=%d written=%d tickers=%d "
        "seen_skipped=%d failed=%d",
        report.total_checked, report.total_new, report.total_written,
        report.total_tickers, report.skipped_seen, len(report.failed_urls),
    )
    return report
