import argparse

import pandas as pd

from .aggregate import (
    build_ticker_sentiment,
    build_topic_daily,
    print_ticker_sentiment_summary,
    print_topic_daily_summary,
)
from .article_pipeline import (
    print_article_sentiment_summary,
    score_articles,
)
from .config import (
    ARTICLES_INPUT_DIR,
    ARTICLES_NLP_OUTPUT,
    ARTICLE_TICKERS_INPUT_DIR,
    CHECKPOINT_SCORED,
    MODEL_NAME,
    NLP_OUTPUT_DIR,
    PHOBERT_MODEL_NAME,
    TICKER_DAILY_OUTPUT,
    TOPIC_DAILY_OUTPUT,
    TOPIC_DEFAULT_ENABLED,
)
from .keywords import KeywordExtractor, add_keywords, print_keyword_summary
from .load_data import (
    join_articles_with_tickers,
    load_article_tickers_dataset,
    load_articles_dataset,
    print_basic_info,
)
from .llm_topics import GPTTopicConfig, LLMTopicClassifier, print_topic_summary
from .preprocess import preprocess_news_df, print_preprocess_summary
from .sentiment_model import (
    DummySentimentClassifier,
    PhoBertSentimentClassifier,
)
from .weights import add_article_weights


def get_classifier():
    model_name = MODEL_NAME.lower().strip()

    if model_name == "dummy":
        return DummySentimentClassifier()

    if model_name == "phobert":
        return PhoBertSentimentClassifier(model_name=PHOBERT_MODEL_NAME)

    raise ValueError(
        f"Unsupported MODEL_NAME: {MODEL_NAME!r}. "
        "Expected one of {'dummy', 'phobert'}."
    )


def ensure_output_dirs() -> None:
    NLP_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def select_article_output_columns(df):
    preferred_columns = [
        "article_id",
        "title",
        "source",
        "publish_time",
        "date",
        "language",
        "related_tickers",
        "text_for_sentiment",
        "text_for_keywords_topics",
        "text_for_topic_modeling",
        "score",
        "label",
        "signal",
        "confidence",
        "source_credibility",
        "recency_decay",
        "weight",
        "keywords",
        "topic_id",
        "topic",
        "topic_keywords",
        "topic_label_readable",
    ]
    existing_columns = [column for column in preferred_columns if column in df.columns]
    return df[existing_columns].copy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Stage-2 Vietnamese NLP pipeline on scraper outputs."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of joined article rows to process for debugging.",
    )
    topic_group = parser.add_mutually_exclusive_group()
    topic_group.add_argument(
        "--enable-topics",
        action="store_true",
        default=TOPIC_DEFAULT_ENABLED,
        help="Run GPT topic classification and save topic_daily output.",
    )
    topic_group.add_argument(
        "--enable-topics-gpt",
        action="store_true",
        help="Run topic classification with OpenAI GPT.",
    )
    topic_group.add_argument(
        "--enable-topics-gemini",
        action="store_true",
        help="Run topic classification with Google Gemini.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Ignore any saved checkpoint and re-run sentiment + keywords from scratch.",
    )
    return parser.parse_args()


def main(
    limit: int | None = None,
    enable_topics: bool = TOPIC_DEFAULT_ENABLED,
    topic_provider: str | None = None,
    force: bool = False,
) -> None:
    if topic_provider:
        enable_topics = True
    resolved_topic_provider = topic_provider or "openai"

    print("Running Vietnamese Stage-2 NLP pipeline...")
    print(f"Articles input dir       : {ARTICLES_INPUT_DIR}")
    print(f"Article tickers input dir: {ARTICLE_TICKERS_INPUT_DIR}")
    print(f"Topic stage enabled      : {enable_topics}")
    print(f"Topic provider           : {resolved_topic_provider}")

    ensure_output_dirs()

    use_checkpoint = CHECKPOINT_SCORED.exists() and limit is None and not force

    if use_checkpoint:
        print(f"\nCheckpoint found — skipping load/preprocess/sentiment/keywords.")
        print(f"Loading: {CHECKPOINT_SCORED}")
        df_article = pd.read_parquet(CHECKPOINT_SCORED)
        print(f"Checkpoint shape: {df_article.shape}")
        # Re-apply weights so config changes (e.g. RECENCY_DECAY_TAU_DAYS) take
        # effect without a full --force re-run of the expensive scoring step.
        df_article = add_article_weights(df_article)
    else:
        # 1. Load Stage-2 scraper outputs
        articles_df = load_articles_dataset(ARTICLES_INPUT_DIR)
        article_tickers_df = load_article_tickers_dataset(ARTICLE_TICKERS_INPUT_DIR)

        print_basic_info(articles_df, "Articles Dataset")
        print_basic_info(article_tickers_df, "Article Tickers Dataset")

        # 2. Join article rows with ticker mappings
        joined_df = join_articles_with_tickers(articles_df, article_tickers_df)
        print_basic_info(joined_df, "Joined Articles")

        if limit is not None:
            joined_df = joined_df.head(limit).copy()
            print_basic_info(joined_df, f"Joined Articles Sample ({limit} rows)")

        # 3. Preprocess Stage-2 schema
        df_clean = preprocess_news_df(joined_df)
        print_preprocess_summary(joined_df, df_clean)

        # 4. Article-level sentiment
        classifier = get_classifier()
        df_article = score_articles(df_clean, classifier)
        df_article = add_article_weights(df_article)
        print_article_sentiment_summary(df_article)

        # 5. Keyword extraction
        keyword_extractor = KeywordExtractor()
        df_article = add_keywords(df_article, extractor=keyword_extractor)
        print_keyword_summary(df_article)

        # Save checkpoint so the 1.5-hour sentiment step can be skipped on re-runs
        print(f"\nSaving checkpoint: {CHECKPOINT_SCORED}")
        df_article.to_parquet(CHECKPOINT_SCORED, index=False)

    # 6. Optional topic modeling
    df_topic_daily = None
    if enable_topics:
        topic_modeler = LLMTopicClassifier(GPTTopicConfig(provider=resolved_topic_provider))
        df_article = topic_modeler.fit_transform(df_article)
        print_topic_summary(df_article)
        df_topic_daily = build_topic_daily(df_article)
        print_topic_daily_summary(df_topic_daily)

    # 7. Ticker-level aggregation
    df_ticker = build_ticker_sentiment(df_article)
    print_ticker_sentiment_summary(df_ticker)

    # 8. Save Stage-2 outputs
    df_article_output = select_article_output_columns(df_article)
    df_article_output.to_parquet(ARTICLES_NLP_OUTPUT, index=False)
    df_ticker.to_parquet(TICKER_DAILY_OUTPUT, index=False)
    if df_topic_daily is not None:
        df_topic_daily.to_parquet(TOPIC_DAILY_OUTPUT, index=False)

    print("\nSaved outputs")
    print("-------------")
    print(f"Article-level parquet: {ARTICLES_NLP_OUTPUT}")
    print(f"Ticker-level parquet : {TICKER_DAILY_OUTPUT}")
    if df_topic_daily is not None:
        print(f"Topic-level parquet  : {TOPIC_DAILY_OUTPUT}")


if __name__ == "__main__":
    args = parse_args()
    topic_provider = None
    if args.enable_topics or args.enable_topics_gpt:
        topic_provider = "openai"
    elif args.enable_topics_gemini:
        topic_provider = "gemini"
    main(
        limit=args.limit,
        enable_topics=bool(topic_provider),
        topic_provider=topic_provider,
        force=args.force,
    )
