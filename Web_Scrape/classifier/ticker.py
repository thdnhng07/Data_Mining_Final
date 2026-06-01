"""
classifier/ticker.py — Article → list[TickerMatch]

Interface:
    extract_tickers(title: str, content: str) -> list[TickerMatch]

Design:
    - Iterates the TICKERS whitelist — does NOT scan for unknown caps.
      This prevents GDP, USD, FED, IMF, WTO, CPI from being tagged as stocks.
    - Symbol match: word-boundary regex \\bVCB\\b, case-sensitive.
    - Alias match: case-insensitive substring.
    - Confidence heuristic (spec §4.5):
        Symbol in title                → 0.95
        Symbol in content, >= 2 times  → 0.85
        Symbol in content, 1 time      → 0.60
        Alias only                     → 0.70

Disambiguation mitigations (documented limitation):
    - Blacklist context phrases prevent common false positives
      (e.g. "FPT University", "Đại học FPT" → FPT not tagged).
    - Finance context gate: low-confidence symbol matches require a nearby
      finance context word ("cổ phiếu", "tăng", "giảm", "phiên", "khớp lệnh", etc.).
    - The confidence column is exposed so NLP can filter further.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from Web_Scrape.config.tickers import TICKERS

# ---------------------------------------------------------------------------
# False-positive blacklist: if ANY of these phrases appear near the ticker
# symbol (within the whole article), the match is suppressed.
# ---------------------------------------------------------------------------
_BLACKLIST_CONTEXTS: dict[str, list[str]] = {
    "FPT": ["Đại học FPT", "FPT University", "FPT Polytechnic", "FPT Education",
            "FPT Software", "FPT Telecom"],
    "VND": ["VND", "đồng Việt Nam"],   # VND is a currency, not a ticker
    "USD": ["USD"],
    "EUR": ["EUR"],
    "GBP": ["GBP"],
    "JPY": ["JPY"],
    "CNY": ["CNY"],
    # Add more as false positives are discovered
}

# Finance context words — required for low-confidence (single content) matches
_FINANCE_CONTEXT = re.compile(
    r"cổ phiếu|tăng|giảm|phiên|khớp lệnh|thị giá|mã chứng khoán|"
    r"room ngoại|giao dịch|EPS|P/E|cổ tức|niêm yết|sàn|HOSE|HNX|UPCOM",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TickerMatch:
    ticker: str
    exchange: str                                   # "HOSE" | "HNX" | "UPCOM"
    mention_count: int
    match_source: Literal["title", "content", "both"]
    match_type: Literal["symbol", "alias"]
    confidence: float                               # 0.0 – 1.0


@lru_cache(maxsize=None)
def _symbol_pattern(ticker: str) -> re.Pattern:
    """Word-boundary regex for exact symbol match, case-sensitive."""
    return re.compile(rf"\b{re.escape(ticker)}\b")


def _has_blacklist_context(ticker: str, full_text: str) -> bool:
    phrases = _BLACKLIST_CONTEXTS.get(ticker, [])
    for phrase in phrases:
        if phrase.lower() in full_text.lower():
            return True
    return False


def _has_finance_context(full_text: str) -> bool:
    return bool(_FINANCE_CONTEXT.search(full_text))


def _count_symbol(ticker: str, text: str) -> int:
    return len(_symbol_pattern(ticker).findall(text))


def _has_alias(aliases: list[str], text: str) -> bool:
    text_lower = text.lower()
    return any(alias.lower() in text_lower for alias in aliases if alias)


def extract_tickers(title: str, content: str) -> list[TickerMatch]:
    """
    Extract stock ticker mentions from article title and content.

    Args:
        title:   Article headline (plain text).
        content: Article body (plain text or markdown).

    Returns:
        List of TickerMatch, one per matched ticker. May be empty.
    """
    if not TICKERS:
        return []

    title = title or ""
    content = content or ""
    full_text = f"{title}\n{content}"
    has_finance = _has_finance_context(full_text)

    results: list[TickerMatch] = []

    for ticker, meta in TICKERS.items():
        exchange: str = meta.get("exchange", "")
        aliases: list[str] = meta.get("aliases", [])

        # Blacklist check: suppress if context phrases present
        if _has_blacklist_context(ticker, full_text):
            continue

        # --- Symbol match ---
        title_hits = _count_symbol(ticker, title)
        content_hits = _count_symbol(ticker, content)
        total_symbol = title_hits + content_hits

        if total_symbol > 0:
            # Determine confidence
            if title_hits > 0:
                confidence = 0.95
            elif content_hits >= 2:
                confidence = 0.85
            else:
                # Single content hit — require finance context
                if not has_finance:
                    continue
                confidence = 0.60

            if title_hits > 0 and content_hits > 0:
                source: Literal["title", "content", "both"] = "both"
            elif title_hits > 0:
                source = "title"
            else:
                source = "content"

            results.append(TickerMatch(
                ticker=ticker,
                exchange=exchange,
                mention_count=total_symbol,
                match_source=source,
                match_type="symbol",
                confidence=confidence,
            ))
            continue  # symbol match wins; skip alias check for this ticker

        # --- Alias match (only if no symbol match) ---
        if aliases and _has_alias(aliases, full_text):
            in_title = _has_alias(aliases, title)
            in_content = _has_alias(aliases, content)
            if in_title and in_content:
                a_source: Literal["title", "content", "both"] = "both"
            elif in_title:
                a_source = "title"
            else:
                a_source = "content"

            results.append(TickerMatch(
                ticker=ticker,
                exchange=exchange,
                mention_count=1,
                match_source=a_source,
                match_type="alias",
                confidence=0.70,
            ))

    return results
