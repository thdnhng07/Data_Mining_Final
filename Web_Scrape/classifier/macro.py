"""
classifier/macro.py — Article → list[macro_topic_key]

Interface:
    classify_macro(title: str, content: str) -> list[str]
    Returns list of matched macro_topic keys. Empty list = not macro.
    Always returns a list, never None.

Thresholding:
    - Any single keyword match in title  → topic tagged (title weight = 2)
    - >= 2 keyword matches in content    → topic tagged (content weight = 1)
    This prevents tagging a 5000-word article that mentions "lãi suất" once in passing.

Unicode handling:
    - NFC-normalizes input before matching (handles composed vs decomposed diacritics)
    - Also checks tone-stripped fallback (unidecode) for noisy sources that strip tones
    - Documented limitation: tone-stripped matching may produce false positives on
      abbreviations that happen to look like Vietnamese words without tones.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Iterator

from Web_Scrape.config.macro_keywords import MACRO_TOPICS


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _strip_tones(text: str) -> str:
    """Remove Vietnamese diacritics (tones + base marks) via NFD decomposition."""
    nfd = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


@lru_cache(maxsize=None)
def _compiled_patterns() -> dict[str, list[re.Pattern]]:
    """Pre-compile case-insensitive patterns for each keyword in each topic."""
    result: dict[str, list[re.Pattern]] = {}
    for topic, keywords in MACRO_TOPICS.items():
        patterns = []
        for kw in keywords:
            # Match the keyword as a whole phrase; use word boundaries where possible.
            # re.escape handles special chars in keywords like "USD/VND".
            escaped = re.escape(_nfc(kw))
            patterns.append(re.compile(escaped, re.IGNORECASE))
        result[topic] = patterns
    return result


def _count_hits(text: str, patterns: list[re.Pattern]) -> int:
    """Count total keyword hits across all patterns for a topic in given text."""
    text_nfc = _nfc(text)
    text_stripped = _strip_tones(text_nfc)
    total = 0
    for pat in patterns:
        # Count in NFC text
        hits = len(pat.findall(text_nfc))
        if hits == 0:
            # Fallback: try tone-stripped match (lower precision, catches noisy sources)
            stripped_pat = re.compile(
                re.escape(_strip_tones(pat.pattern)), re.IGNORECASE
            )
            hits = len(stripped_pat.findall(text_stripped))
        total += hits
    return total


def classify_macro(title: str, content: str) -> list[str]:
    """
    Classify article into zero or more macro topic keys.

    Args:
        title:   Article headline (plain text).
        content: Article body (plain text or markdown).

    Returns:
        Sorted list of matched topic keys from MACRO_TOPICS.
        Empty list if no macro topics matched.
    """
    if not title and not content:
        return []

    patterns = _compiled_patterns()
    matched: list[str] = []

    for topic, topic_patterns in patterns.items():
        title_hits = _count_hits(title or "", topic_patterns)
        content_hits = _count_hits(content or "", topic_patterns)

        # Threshold logic (spec §4.4):
        #   - Any hit in title → tagged (title is stronger signal)
        #   - >= 2 hits in content → tagged
        if title_hits >= 1 or content_hits >= 2:
            matched.append(topic)

    return sorted(matched)
