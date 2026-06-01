from pathlib import Path

from src.nlp.load_data import load_one_parquet, print_basic_info
from src.nlp.preprocess import preprocess_news_df, print_preprocess_summary
from src.nlp.article_pipeline import score_articles, print_article_sentiment_summary
from src.nlp.aggregate import build_ticker_sentiment, print_ticker_sentiment_summary
from src.nlp.run_pipeline import get_classifier


def main():
    project_root = Path(__file__).resolve().parent
    file_path = project_root / "data" / "raw" / "news_2026-04-06.parquet"

    # 1. Load raw data
    df_raw = load_one_parquet(file_path)
    print_basic_info(df_raw, "Raw Data")

    # 2. Preprocess
    df_clean = preprocess_news_df(df_raw)
    print_preprocess_summary(df_raw, df_clean)

    # 3. Article-level sentiment
    classifier = get_classifier()
    df_scored = score_articles(df_clean, classifier)
    print_article_sentiment_summary(df_scored)

    # 4. Ticker-level aggregation
    df_ticker = build_ticker_sentiment(df_scored)
    print_ticker_sentiment_summary(df_ticker)


if __name__ == "__main__":
    main()
