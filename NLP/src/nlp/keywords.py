from __future__ import annotations

import math
import re
from collections import Counter

import pandas as pd

from .config import KEYWORD_NGRAM_MAX, KEYWORD_NGRAM_MIN, KEYWORD_TOP_N


TOKEN_RE = re.compile(r"\b[\w]+\b", flags=re.UNICODE)
URLISH_TOKEN_RE = re.compile(r"(?:http|https|www|cdn|image|images|static|media)")
MEDIA_NOISE_TOKEN_RE = re.compile(r"(?:jpg|jpeg|png|gif|webp|avif|svg|mp4|mov|avi)")
MIXED_DIGIT_TOKEN_RE = re.compile(r"\d")


class KeywordExtractor:
    """
    Lightweight keyword extractor for the current NLP stage.

    This is intentionally dependency-light so the pipeline remains runnable now.
    It can later be swapped with a KeyBERT-based implementation without changing
    the runner flow or article-level output schema.
    """

    def __init__(
        self,
        top_n: int = KEYWORD_TOP_N,
        ngram_min: int = KEYWORD_NGRAM_MIN,
        ngram_max: int = KEYWORD_NGRAM_MAX,
    ) -> None:
        self.top_n = top_n
        self.ngram_min = ngram_min
        self.ngram_max = ngram_max

    def _tokenize(self, text: str) -> list[str]:
        if not text:
            return []
        tokens = [token.strip().lower() for token in TOKEN_RE.findall(text) if token.strip()]
        return [token for token in tokens if self._is_valid_token(token)]

    def _is_valid_token(self, token: str) -> bool:
        if len(token) <= 1:
            return False
        if URLISH_TOKEN_RE.search(token):
            return False
        if MEDIA_NOISE_TOKEN_RE.search(token):
            return False
        if token.isdigit():
            return False
        if len(token) >= 6 and MIXED_DIGIT_TOKEN_RE.search(token):
            return False
        return True

    def _generate_ngrams(self, tokens: list[str]) -> list[str]:
        ngrams: list[str] = []

        for n in range(self.ngram_min, self.ngram_max + 1):
            if len(tokens) < n:
                continue
            for start in range(0, len(tokens) - n + 1):
                ngram = " ".join(tokens[start:start + n]).strip()
                if ngram:
                    ngrams.append(ngram)

        return ngrams

    def _score_candidates(self, tokens: list[str], related_tickers: list[str]) -> list[str]:
        if not tokens:
            ticker_keywords = [ticker.upper() for ticker in related_tickers if str(ticker).strip()]
            return ticker_keywords[:self.top_n]

        ngrams = self._generate_ngrams(tokens)
        counts = Counter(ngrams)

        # Prefer phrases that occur repeatedly and are not extremely short.
        scored = []
        for phrase, count in counts.items():
            if not self._is_valid_phrase(phrase):
                continue
            token_count = len(phrase.split())
            score = count * math.log(token_count + 1)
            scored.append((phrase, score))

        scored.sort(key=lambda item: (-item[1], item[0]))

        keywords: list[str] = []
        seen: set[str] = set()

        # Always retain ticker symbols if they exist.
        for ticker in related_tickers:
            ticker_text = str(ticker).strip().upper()
            if ticker_text and ticker_text not in seen:
                seen.add(ticker_text)
                keywords.append(ticker_text)

        for phrase, _score in scored:
            if phrase in seen:
                continue
            seen.add(phrase)
            keywords.append(phrase)
            if len(keywords) >= self.top_n:
                break

        return keywords[:self.top_n]

    def _is_valid_phrase(self, phrase: str) -> bool:
        words = phrase.split()
        if not words:
            return False
        if all(not self._is_valid_token(word) for word in words):
            return False
        if any(URLISH_TOKEN_RE.search(word) for word in words):
            return False
        if any(MEDIA_NOISE_TOKEN_RE.search(word) for word in words):
            return False
        if len(phrase) <= 2:
            return False
        return True

    def extract_one(self, text: str, related_tickers: list[str] | None = None) -> list[str]:
        related_tickers = related_tickers or []
        tokens = self._tokenize(text)
        return self._score_candidates(tokens, related_tickers)

    def extract_batch(
        self,
        texts: list[str],
        ticker_lists: list[list[str]] | None = None,
    ) -> list[list[str]]:
        if ticker_lists is None:
            ticker_lists = [[] for _ in texts]

        results: list[list[str]] = []
        for text, tickers in zip(texts, ticker_lists):
            results.append(self.extract_one(text, tickers))
        return results


def add_keywords(
    df: pd.DataFrame,
    extractor: KeywordExtractor | None = None,
    text_column: str = "text_for_keywords_topics",
    ticker_column: str = "related_tickers",
) -> pd.DataFrame:
    """
    Add a `keywords` column to the article-level DataFrame.
    """
    df = df.copy()
    extractor = extractor or KeywordExtractor()

    if text_column not in df.columns:
        raise ValueError(f"Input DataFrame must contain '{text_column}' for keyword extraction.")

    if ticker_column not in df.columns:
        raise ValueError(f"Input DataFrame must contain '{ticker_column}' for keyword extraction.")

    texts = df[text_column].fillna("").astype(str).tolist()
    ticker_lists = [
        tickers if isinstance(tickers, list) else []
        for tickers in df[ticker_column].tolist()
    ]

    df["keywords"] = extractor.extract_batch(texts, ticker_lists)
    return df


def print_keyword_summary(df: pd.DataFrame) -> None:
    print("\nKeyword Summary")
    print("---------------")
    print(f"Shape: {df.shape}")

    if "keywords" in df.columns:
        keyword_lengths = df["keywords"].apply(lambda value: len(value) if isinstance(value, list) else 0)
        print("Keyword count statistics:")
        print(keyword_lengths.describe())

    preview_cols = ["title", "related_tickers", "keywords"]
    existing_cols = [column for column in preview_cols if column in df.columns]
    print("\nPreview keywords")
    print("----------------")
    print(df[existing_cols].head(10))
