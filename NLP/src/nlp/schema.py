from collections.abc import Iterable

import pandas as pd


# Map old / alternate article column names into the internal schema
# used by the new NLP pipeline.
ARTICLE_COLUMN_ALIASES = {
    "headline": "title",
    "short_desc": "short_description",
    "description": "short_description",
    "body": "content",
    "markdown_content": "content",
    "published_at": "publish_time",
    "tickers": "related_tickers",
}

# Map alternate ticker-mapping column names into a standard
# article_tickers schema: one row = one (article_id, ticker) pair.
ARTICLE_TICKER_COLUMN_ALIASES = {
    "tickers": "ticker",
    "symbol": "ticker",
}

# Minimum columns required from the article dataset before
# the NLP stage can continue.
REQUIRED_ARTICLE_COLUMNS = [
    "article_id",
    "title",
    "content",
    "source",
    "publish_time",
]

# Columns that are useful for the new design doc, but may not exist
# in every raw scraper export yet.
OPTIONAL_ARTICLE_COLUMNS = [
    "short_description",
    "language",
    "is_macro",
    "has_tickers",
    "related_tickers",
]

# Minimum columns required from the article_tickers dataset.
REQUIRED_ARTICLE_TICKER_COLUMNS = [
    "article_id",
    "ticker",
]

# Canonical article-level schema we want to maintain internally
# after loading and standardization.
INTERNAL_ARTICLE_COLUMNS = [
    "article_id",
    "title",
    "short_description",
    "content",
    "source",
    "publish_time",
    "language",
    "related_tickers",
    "is_macro",
    "has_tickers",
]


def _deduplicate_preserve_order(values: Iterable[object]) -> list[str]:
    """
    Remove empty / duplicate values while keeping the original order.

    Used mainly for ticker lists so we do not lose the first-seen order.
    """
    seen: set[str] = set()
    cleaned: list[str] = []

    for value in values:
        if value is None:
            continue

        text = str(value).strip()
        if not text:
            continue

        if text not in seen:
            seen.add(text)
            cleaned.append(text)

    return cleaned


def rename_article_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rename raw article columns into the internal article schema.
    """
    return df.rename(columns=ARTICLE_COLUMN_ALIASES)


def rename_article_ticker_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rename raw article_tickers columns into the internal mapping schema.
    """
    return df.rename(columns=ARTICLE_TICKER_COLUMN_ALIASES)


def validate_required_columns(
    df: pd.DataFrame,
    required_columns: list[str],
    df_name: str,
) -> None:
    """
    Fail early if a dataset is missing columns required by the pipeline.
    """
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"{df_name} is missing required columns: {missing}")


def standardize_articles_schema(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize the main article dataset into a predictable schema.

    Steps:
    1. Rename known aliases
    2. Validate required columns
    3. Add missing optional columns
    4. Parse publish_time
    5. Normalize simple field types
    """
    df = rename_article_columns(df).copy()
    validate_required_columns(df, REQUIRED_ARTICLE_COLUMNS, "articles")

    # Ensure optional columns always exist so downstream code can rely on them.
    for column in OPTIONAL_ARTICLE_COLUMNS:
        if column not in df.columns:
            df[column] = None

    # Convert publish time into pandas datetime for later filtering and aggregation.
    df["publish_time"] = pd.to_datetime(df["publish_time"], errors="coerce")

    # Normalize language tags such as "VI", "vi ", "En" -> "vi", "en".
    if "language" in df.columns:
        df["language"] = df["language"].fillna("").astype(str).str.lower().str.strip()

    # Standardize boolean-like columns.
    for bool_column in ["is_macro", "has_tickers"]:
        if bool_column in df.columns:
            df[bool_column] = df[bool_column].fillna(False).astype(bool)

    # Ensure ticker information is always stored as list[str].
    if "related_tickers" in df.columns:
        df["related_tickers"] = df["related_tickers"].apply(normalize_related_tickers)

    return df


def standardize_article_tickers_schema(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize the article_tickers mapping table.

    Expected output:
    - article_id: non-empty string
    - ticker: non-empty string
    """
    df = rename_article_ticker_columns(df).copy()
    validate_required_columns(df, REQUIRED_ARTICLE_TICKER_COLUMNS, "article_tickers")

    df["article_id"] = df["article_id"].astype(str).str.strip()
    df["ticker"] = df["ticker"].astype(str).str.strip()

    # Drop invalid mapping rows early.
    df = df[
        (df["article_id"] != "") &
        (df["ticker"] != "")
    ].copy()

    return df


def normalize_related_tickers(value: object) -> list[str]:
    """
    Normalize ticker containers into list[str].

    Handles:
    - list / tuple / set
    - numpy-like arrays with tolist()
    - single string
    - None / NaN
    """
    if value is None:
        return []

    if isinstance(value, list):
        return _deduplicate_preserve_order(value)

    if isinstance(value, tuple):
        return _deduplicate_preserve_order(value)

    if isinstance(value, set):
        return _deduplicate_preserve_order(sorted(value))

    if pd.isna(value):
        return []

    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        return [text]

    if hasattr(value, "tolist") and not isinstance(value, str):
        converted = value.tolist()
        if isinstance(converted, list):
            return _deduplicate_preserve_order(converted)
        return _deduplicate_preserve_order([converted])

    return _deduplicate_preserve_order([value])


def aggregate_article_tickers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert an article_tickers mapping table into one row per article_id.

    Input:
    - many rows per article_id, one ticker per row

    Output:
    - one row per article_id
    - related_tickers as list[str]
    """
    standardized = standardize_article_tickers_schema(df)

    grouped = (
        standardized.groupby("article_id", sort=False)["ticker"]
        .agg(lambda values: _deduplicate_preserve_order(values))
        .reset_index()
        .rename(columns={"ticker": "related_tickers"})
    )

    return grouped


def validate_joined_articles(df: pd.DataFrame) -> None:
    """
    Validate the final joined article-level table after merging articles
    with article_tickers.

    This ensures downstream preprocess / sentiment stages can assume:
    - required article columns exist
    - related_tickers is present
    - related_tickers is list-like row by row
    """
    validate_required_columns(df, REQUIRED_ARTICLE_COLUMNS, "joined_articles")

    if "related_tickers" not in df.columns:
        raise ValueError("joined_articles is missing required column: ['related_tickers']")

    invalid_tickers = df["related_tickers"].apply(lambda value: not isinstance(value, list))
    if invalid_tickers.any():
        raise ValueError("joined_articles contains non-list values in 'related_tickers'")