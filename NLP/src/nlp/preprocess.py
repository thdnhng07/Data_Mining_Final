import ast
import html
import re
import unicodedata
from typing import Any

import pandas as pd

from .schema import normalize_related_tickers


HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
DOMAIN_RE = re.compile(r"\b(?:cdn|static|media|image|images)\.[\w.-]+\b")
LONG_NUMBER_RE = re.compile(r"\b\d{6,}\b")
MEDIA_TOKEN_RE = re.compile(r"\b(?:jpg|jpeg|png|gif|webp|avif|svg|mp4|mov|avi)\b", flags=re.IGNORECASE)
MEDIA_PATH_RE = re.compile(r"\b[\w-]+\.(?:jpg|jpeg|png|gif|webp|avif|svg|mp4|mov|avi)\b", flags=re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"\b\w+\b", flags=re.UNICODE)

# Lightweight Vietnamese stopword seed for phase 2.
# Keep this small and safe for now; it can be expanded later without
# changing the rest of the pipeline.
VI_STOPWORDS = {
    "và",
    "là",
    "của",
    "có",
    "cho",
    "với",
    "các",
    "những",
    "được",
    "trong",
    "khi",
    "đã",
    "đang",
    "theo",
    "tại",
    "từ",
    "một",
    "này",
    "đó",
    "về",
    "trên",
    "sau",
    "ra",
    "vào",
    "như",
}
TOPIC_STOPWORDS = {
    "người",
    "không",
    "công",
    "thông",
    "này",
    "đó",
    "các",
    "những",
    "được",
    "trong",
    "khi",
    "đã",
    "đang",
    "theo",
    "tại",
    "từ",
    "một",
    "về",
    "trên",
    "sau",
    "ra",
    "vào",
    "như",
    "cho",
    "với",
    "là",
    "có",
    "và",
}


def coalesce_duplicate_columns(df: pd.DataFrame, column_name: str) -> pd.DataFrame:
    """
    Merge duplicate columns with the same label into one column.

    This is a defensive fix for Stage-2 scraper data where alias renaming can
    leave duplicate labels such as:
    - content + markdown_content -> content
    """
    positions = [index for index, name in enumerate(df.columns) if name == column_name]
    if len(positions) <= 1:
        return df

    duplicate_block = df.iloc[:, positions]
    merged_series = duplicate_block.bfill(axis=1).iloc[:, 0]

    keep_positions = [index for index, name in enumerate(df.columns) if name != column_name]
    df = df.iloc[:, keep_positions].copy()
    df[column_name] = merged_series
    return df


def coalesce_stage2_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Resolve duplicate labels that may exist in the Stage-2 joined article table.
    """
    for column_name in [
        "title",
        "short_description",
        "content",
        "publish_time",
        "language",
        "related_tickers",
    ]:
        df = coalesce_duplicate_columns(df, column_name)

    return df

def clean_text(text: Any) -> str:
    """
    Clean a text field:
    - Convert NaN/None to empty string
    - Convert to string
    - Strip leading/trailing whitespace
    - Collapse multiple spaces into one
    """
    if text is None:
        return ""

    try:
        if pd.isna(text):
            return ""
    except Exception:
        pass

    text = str(text).strip()
    text = WHITESPACE_RE.sub(" ", text)
    return text


def normalize_tickers(value: Any) -> list[str]:
    """
    Backward-compatible ticker normalization used by the old pipeline.

    For the new pipeline, prefer related_tickers + normalize_related_tickers
    from schema.py. This wrapper is kept so old code does not break.
    """
    if value is None:
        return []

    try:
        if pd.isna(value) and not isinstance(value, (list, tuple, set, dict)):
            return []
    except Exception:
        pass

    if isinstance(value, (list, tuple, set)):
        return [str(x).strip() for x in value if str(x).strip()]

    if hasattr(value, "tolist") and not isinstance(value, str):
        converted = value.tolist()
        if isinstance(converted, list):
            return [str(x).strip() for x in converted if str(x).strip()]
        return [str(converted).strip()] if str(converted).strip() else []

    if isinstance(value, str):
        value = value.strip()

        if not value:
            return []

        if not value.startswith("["):
            return [value]

        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except (ValueError, SyntaxError):
            return []

    return []


def strip_html(text: Any) -> str:
    """
    Remove HTML tags and unescape HTML entities.
    """
    text = clean_text(text)
    if not text:
        return ""

    text = html.unescape(text)
    text = HTML_TAG_RE.sub(" ", text)
    return clean_text(text)


def remove_keyword_noise(text: Any) -> str:
    """
    Remove obvious non-semantic noise before keyword/topic extraction.

    Examples:
    - URLs
    - media/cdn domain fragments
    - very long numeric ids
    """
    text = clean_text(text)
    if not text:
        return ""

    text = URL_RE.sub(" ", text)
    text = DOMAIN_RE.sub(" ", text)
    text = MEDIA_PATH_RE.sub(" ", text)
    text = MEDIA_TOKEN_RE.sub(" ", text)
    text = LONG_NUMBER_RE.sub(" ", text)
    return clean_text(text)


def normalize_unicode(text: Any) -> str:
    """
    Normalize text to Unicode NFC form.
    """
    text = clean_text(text)
    if not text:
        return ""
    return unicodedata.normalize("NFC", text)


def lowercase_text(text: Any) -> str:
    """
    Lowercase text for downstream NLP stages.
    """
    text = clean_text(text)
    return text.lower()


def build_input_text(row: pd.Series) -> str:
    """
    Build article text from the new schema:
    title + short_description + content
    """
    parts = [
        clean_text(row.get("title", "")),
        clean_text(row.get("short_description", "")),
        clean_text(row.get("content", "")),
    ]
    parts = [part for part in parts if part]
    return clean_text(" ".join(parts))


def build_legacy_text_used(row: pd.Series) -> str:
    """
    Backward-compatible text builder for the old raw schema:
    prefer body, fall back to headline.
    """
    headline = clean_text(row.get("headline", ""))
    body = clean_text(row.get("body", ""))
    return body if body else headline


def tokenize_simple(text: str) -> list[str]:
    """
    Lightweight tokenizer for phase 2.

    This is a safe fallback before adding underthesea/pyvi integration.
    """
    return WORD_RE.findall(text)


def remove_stopwords(
    tokens: list[str],
    keep_tokens: set[str] | None = None,
    stopwords: set[str] | None = None,
) -> list[str]:
    """
    Remove a small Vietnamese stopword set while preserving important tokens
    such as ticker symbols passed in keep_tokens.
    """
    keep_tokens = keep_tokens or set()
    stopwords = stopwords or VI_STOPWORDS
    cleaned_tokens: list[str] = []

    for token in tokens:
        normalized = token.strip()
        if not normalized:
            continue
        if normalized in keep_tokens:
            cleaned_tokens.append(normalized)
            continue
        if normalized in stopwords:
            continue
        cleaned_tokens.append(normalized)

    return cleaned_tokens


def build_text_for_keywords_topics(text: str, related_tickers: list[str]) -> str:
    """
    Build a lighter normalized text representation for keyword/topic stages.
    """
    denoised = remove_keyword_noise(text)
    lowered = lowercase_text(denoised)
    tokens = tokenize_simple(lowered)

    # Preserve ticker tokens in lowercase form if they appear in the text.
    keep_tokens = {ticker.lower() for ticker in related_tickers}
    tokens = remove_stopwords(tokens, keep_tokens=keep_tokens, stopwords=VI_STOPWORDS)

    return clean_text(" ".join(tokens))


def build_text_for_topic_modeling(text: str, related_tickers: list[str]) -> str:
    """
    Build a stricter text representation for topic classification.
    """
    denoised = remove_keyword_noise(text)
    lowered = lowercase_text(denoised)
    tokens = tokenize_simple(lowered)

    keep_tokens = {ticker.lower() for ticker in related_tickers}
    tokens = remove_stopwords(
        tokens,
        keep_tokens=keep_tokens,
        stopwords=VI_STOPWORDS | TOPIC_STOPWORDS,
    )

    return clean_text(" ".join(tokens))


def parse_publish_time(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert publish_time to pandas datetime and create date column.
    Invalid rows become NaT and are dropped.
    """
    df = df.copy()
    df["publish_time"] = pd.to_datetime(df["publish_time"], errors="coerce")
    df = df[df["publish_time"].notna()].copy()
    df["date"] = df["publish_time"].dt.date
    return df


def parse_published_at(df: pd.DataFrame) -> pd.DataFrame:
    """
    Backward-compatible parser for the old pipeline schema.
    """
    df = df.copy()
    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce")
    df = df[df["published_at"].notna()].copy()
    df["date"] = df["published_at"].dt.date
    return df


def preprocess_articles_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess the new Stage-2 article schema.

    Steps:
    1. Filter Vietnamese rows only when language exists
    2. Drop duplicate article_id rows
    3. Normalize related_tickers
    4. Build combined text
    5. Apply HTML stripping + Unicode normalization
    6. Create text_for_sentiment and text_for_keywords_topics
    7. Parse publish_time and create date
    8. Drop rows with empty sentiment text
    """
    df = df.copy()

    # First collapse any duplicate column labels produced by Stage-2 input.
    # groupby(level=0).first() keeps the first non-null value for duplicate labels.
    df = df.T.groupby(level=0).first().T

    # Keep the defensive merge helper too.
    df = coalesce_stage2_duplicate_columns(df)
    if "language" in df.columns:
        df["language"] = df["language"].fillna("").astype(str).str.lower().str.strip()

        # Keep explicit Vietnamese rows.
        # If language is missing/blank, keep the row for now because the current
        # scraper export does not seem to populate language consistently yet.
        df = df[(df["language"] == "vi") | (df["language"] == "")].copy()

        # Fill blank language as "vi" for the current v1 Vietnamese-only scope.
        df["language"] = df["language"].replace("", "vi")

    if "article_id" in df.columns:
        df["article_id"] = df["article_id"].astype(str).str.strip()
        df = df[df["article_id"] != ""].copy()
        df = df.drop_duplicates(subset=["article_id"]).copy()

    if "related_tickers" in df.columns:
        df["related_tickers"] = df["related_tickers"].apply(normalize_related_tickers)
    else:
        df["related_tickers"] = [[] for _ in range(len(df))]

    df["title"] = df["title"].apply(clean_text)
    if "short_description" not in df.columns:
        df["short_description"] = ""
    df["short_description"] = df["short_description"].apply(clean_text)
    df["content"] = df["content"].apply(clean_text)

    df["text_raw_combined"] = df.apply(build_input_text, axis=1)
    df["text_for_sentiment"] = (
        df["text_raw_combined"]
        .apply(strip_html)
        .apply(normalize_unicode)
        .apply(clean_text)
    )
    df["text_for_keywords_topics"] = [
        build_text_for_keywords_topics(
            text,
            tickers if isinstance(tickers, list) else [],
        )
        for text, tickers in zip(
            df["text_for_sentiment"].tolist(),
            df["related_tickers"].tolist(),
        )
    ]
    df["text_for_topic_modeling"] = [
        build_text_for_topic_modeling(
            text,
            tickers if isinstance(tickers, list) else [],
        )
        for text, tickers in zip(
            df["text_for_sentiment"].tolist(),
            df["related_tickers"].tolist(),
        )
    ]

    df["token_count"] = df["text_for_keywords_topics"].apply(
        lambda text: len(tokenize_simple(text))
    )

    df = parse_publish_time(df)

    # Ensure text columns are plain strings before string operations.
    df["text_for_sentiment"] = df["text_for_sentiment"].fillna("").astype(str)
    df["text_for_keywords_topics"] = df["text_for_keywords_topics"].fillna("").astype(str)
    df["text_for_topic_modeling"] = df["text_for_topic_modeling"].fillna("").astype(str)

    df = df[df["text_for_sentiment"].str.len() > 0].copy()
    df = df.reset_index(drop=True)
    return df


def preprocess_news_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Backward-compatible entry point.

    - If the new schema is present, run the new Stage-2 preprocess.
    - Otherwise, fall back to the old simplified raw-news preprocess.
    """
    df = df.copy()

    # New Stage-2 schema path
    if {"article_id", "title", "content", "publish_time"}.issubset(df.columns):
        return preprocess_articles_df(df)

    # Old simplified pipeline path
    if {"headline", "body", "published_at", "tickers"}.issubset(df.columns):
        df["headline"] = df["headline"].apply(clean_text)
        df["body"] = df["body"].apply(clean_text)
        df["text_used"] = df.apply(build_legacy_text_used, axis=1)
        df = parse_published_at(df)
        df["tickers"] = df["tickers"].apply(normalize_tickers)
        df = df[df["text_used"].str.len() > 0].copy()

        if "url" in df.columns:
            df = df.drop_duplicates(subset=["url"]).copy()

        df = df.reset_index(drop=True)
        return df

    raise ValueError(
        "Unsupported input schema for preprocess_news_df. "
        "Expected either the old raw-news schema or the new Stage-2 article schema."
    )


def print_preprocess_summary(df_before: pd.DataFrame, df_after: pd.DataFrame) -> None:
    """
    Print before/after summary for debugging.
    """
    print("\nPreprocess Summary")
    print("------------------")
    print(f"Before shape: {df_before.shape}")
    print(f"After shape : {df_after.shape}")
    print(f"Columns after preprocess: {list(df_after.columns)}")

    if "date" in df_after.columns:
        print(f"Unique dates: {df_after['date'].nunique()}")

    if "tickers" in df_after.columns:
        sample_tickers = df_after["tickers"].head(5).tolist()
        print(f"Sample normalized tickers: {sample_tickers}")

    if "related_tickers" in df_after.columns:
        sample_tickers = df_after["related_tickers"].head(5).tolist()
        print(f"Sample related_tickers: {sample_tickers}")

    if "language" in df_after.columns:
        print("Language distribution:")
        print(df_after["language"].value_counts(dropna=False).head(10))

    if "token_count" in df_after.columns:
        print("\nToken count statistics:")
        print(df_after["token_count"].describe())
