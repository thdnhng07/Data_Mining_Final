import pandas as pd


def normalize_tickers_for_aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure the aggregation ticker column is always list[str].

    Supports both:
    - old schema: tickers
    - new schema: related_tickers
    """
    df = df.copy()

    ticker_column = None
    if "related_tickers" in df.columns:
        ticker_column = "related_tickers"
    elif "tickers" in df.columns:
        ticker_column = "tickers"
    else:
        raise ValueError("Input DataFrame must contain either 'related_tickers' or 'tickers'.")

    def ensure_list(x):
        if isinstance(x, list):
            return x
        try:
            if pd.isna(x):
                return []
        except (TypeError, ValueError):
            # pd.isna raises on array-like (e.g. numpy arrays from parquet)
            pass
        if hasattr(x, "tolist"):
            return [str(v) for v in x.tolist() if v]
        if isinstance(x, str):
            return [x] if x.strip() else []
        return []

    df[ticker_column] = df[ticker_column].apply(ensure_list)
    return df


def build_ticker_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate article-level sentiment into ticker-date level features.

    Required input columns:
        - date
        - score
        - label
        - and one of:
            - tickers
            - related_tickers

    Output columns:
        - ticker
        - date
        - sentiment_mean
        - sentiment_min
        - sentiment_max
        - article_count
        - negative_ratio
        - positive_ratio
    """
    required_cols = ["date", "score", "label"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for aggregation: {missing}")

    if "related_tickers" in df.columns:
        ticker_source_col = "related_tickers"
    elif "tickers" in df.columns:
        ticker_source_col = "tickers"
    else:
        raise ValueError("Missing required ticker column: expected 'related_tickers' or 'tickers'.")

    df = normalize_tickers_for_aggregate(df)

    exploded = df.explode(ticker_source_col).rename(columns={ticker_source_col: "ticker"})

    exploded = exploded[
        exploded["ticker"].notna() &
        (exploded["ticker"].astype(str).str.strip() != "")
    ].copy()

    grouped = exploded.groupby(["ticker", "date"]).agg(
        sentiment_mean=("score", "mean"),
        sentiment_min=("score", "min"),
        sentiment_max=("score", "max"),
        article_count=("score", "count"),
        negative_ratio=("label", lambda x: (x == "negative").mean()),
        positive_ratio=("label", lambda x: (x == "positive").mean()),
    ).reset_index()

    if "weight" in exploded.columns:
        tmp = exploded[["ticker", "date", "score", "weight"]].copy()
        tmp["sw"] = tmp["score"] * tmp["weight"]
        agg = tmp.groupby(["ticker", "date"]).agg(
            sw_sum=("sw", "sum"), w_sum=("weight", "sum"), score_mean=("score", "mean"),
        )
        denom = agg["w_sum"].where(agg["w_sum"] > 0)          # 0 -> NaN (no div-by-zero warning)
        agg["weighted_sentiment"] = (agg["sw_sum"] / denom).fillna(agg["score_mean"])
        weighted = agg["weighted_sentiment"].reset_index()
        grouped = grouped.merge(weighted, on=["ticker", "date"], how="left")

    return grouped


def build_topic_daily(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate article-level sentiment into topic-date features.
    """
    required_cols = ["date", "score", "label", "topic_id", "topic"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for topic aggregation: {missing}")

    topic_df = df[
        df["topic_id"].notna() &
        df["topic"].notna() &
        (df["topic"].astype(str).str.strip() != "")
    ].copy()

    grouped = topic_df.groupby(["topic_id", "topic", "date"]).agg(
        sentiment_mean=("score", "mean"),
        sentiment_min=("score", "min"),
        sentiment_max=("score", "max"),
        article_count=("score", "count"),
        negative_ratio=("label", lambda x: (x == "negative").mean()),
        positive_ratio=("label", lambda x: (x == "positive").mean()),
    ).reset_index()

    metadata_columns = [column for column in ["topic_label_readable", "topic_keywords"] if column in topic_df.columns]
    if metadata_columns:
        metadata = (
            topic_df.groupby(["topic_id", "topic"])[metadata_columns]
            .agg(lambda series: series.iloc[0])
            .reset_index()
        )
        grouped = grouped.merge(metadata, on=["topic_id", "topic"], how="left")

    if "weight" in topic_df.columns:
        tmp = topic_df[["topic_id", "topic", "date", "score", "weight"]].copy()
        tmp["sw"] = tmp["score"] * tmp["weight"]
        agg = tmp.groupby(["topic_id", "topic", "date"]).agg(
            sw_sum=("sw", "sum"), w_sum=("weight", "sum"), score_mean=("score", "mean"),
        )
        denom = agg["w_sum"].where(agg["w_sum"] > 0)          # 0 -> NaN (no div-by-zero warning)
        agg["weighted_sentiment"] = (agg["sw_sum"] / denom).fillna(agg["score_mean"])
        weighted = agg["weighted_sentiment"].reset_index()
        grouped = grouped.merge(weighted, on=["topic_id", "topic", "date"], how="left")

    return grouped


def print_ticker_sentiment_summary(df: pd.DataFrame) -> None:
    """
    Print summary for ticker-level sentiment output.
    """
    print("\nTicker Sentiment Summary")
    print("------------------------")
    print(f"Shape: {df.shape}")

    if "ticker" in df.columns:
        print(f"Unique tickers: {df['ticker'].nunique()}")

    if "date" in df.columns:
        print(f"Unique dates: {df['date'].nunique()}")

    print("\nPreview ticker-level sentiment")
    print("------------------------------")
    print(df.head(10))


def print_topic_daily_summary(df: pd.DataFrame) -> None:
    print("\nTopic Daily Summary")
    print("-------------------")
    print(f"Shape: {df.shape}")

    if "topic_id" in df.columns:
        print(f"Unique topic_ids: {df['topic_id'].nunique()}")

    if "topic" in df.columns:
        print(f"Unique topics   : {df['topic'].nunique()}")

    if "topic_label_readable" in df.columns:
        print(f"Readable labels : {df['topic_label_readable'].nunique()}")

    if "date" in df.columns:
        print(f"Unique dates    : {df['date'].nunique()}")

    print("\nPreview topic-level sentiment")
    print("-----------------------------")
    print(df.head(10))
