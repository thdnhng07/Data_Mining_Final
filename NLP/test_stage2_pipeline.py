from src.nlp.config import ARTICLES_INPUT_DIR, ARTICLE_TICKERS_INPUT_DIR
from src.nlp.load_data import (
    join_articles_with_tickers,
    load_article_tickers_dataset,
    load_articles_dataset,
    print_basic_info,
)
from src.nlp.preprocess import preprocess_news_df, print_preprocess_summary
from src.nlp.article_pipeline import score_articles, print_article_sentiment_summary
from src.nlp.aggregate import build_ticker_sentiment, print_ticker_sentiment_summary
from src.nlp.run_pipeline import get_classifier


def main() -> None:
    # 1. Load Stage-2 scraper outputs
    articles_df = load_articles_dataset(ARTICLES_INPUT_DIR)
    article_tickers_df = load_article_tickers_dataset(ARTICLE_TICKERS_INPUT_DIR)

    print_basic_info(articles_df, "Articles Dataset")
    print_basic_info(article_tickers_df, "Article Tickers Dataset")

    # 2. Join article rows with ticker mappings
    joined_df = join_articles_with_tickers(articles_df, article_tickers_df)
    print_basic_info(joined_df, "Joined Articles")

    # Limit sample size for fast debugging during Stage-2 migration
    joined_df = joined_df.head(500).copy()
    print_basic_info(joined_df, "Joined Articles Sample (100 rows)")

    # 3. Preprocess Stage-2 schema
    df_clean = preprocess_news_df(joined_df)
    print_preprocess_summary(joined_df, df_clean)

    # 4. Article-level sentiment
    classifier = get_classifier()
    df_scored = score_articles(df_clean, classifier)
    print_article_sentiment_summary(df_scored)

    # 5. Ticker-level aggregation
    df_ticker = build_ticker_sentiment(df_scored)
    print_ticker_sentiment_summary(df_ticker)


if __name__ == "__main__":
    main()