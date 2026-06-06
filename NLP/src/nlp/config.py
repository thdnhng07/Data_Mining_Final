from pathlib import Path


NLP_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = NLP_ROOT.parent
DATA_DIR = NLP_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTICLE_SENTIMENT_DIR = PROCESSED_DIR / "article_sentiment"
TICKER_SENTIMENT_DIR = PROCESSED_DIR / "ticker_sentiment"

ARTICLE_SENTIMENT_OUTPUT = ARTICLE_SENTIMENT_DIR / "article_sentiment.parquet"
TICKER_SENTIMENT_OUTPUT = TICKER_SENTIMENT_DIR / "ticker_sentiment.parquet"

SCRAPER_OUTPUT_DIR = PROJECT_ROOT / "data" / "output"
ARTICLES_INPUT_DIR = SCRAPER_OUTPUT_DIR / "articles"
ARTICLE_TICKERS_INPUT_DIR = SCRAPER_OUTPUT_DIR / "article_tickers"
NLP_OUTPUT_DIR = PROJECT_ROOT / "data" / "nlp"
ARTICLES_NLP_OUTPUT = NLP_OUTPUT_DIR / "articles_nlp.parquet"
TICKER_DAILY_OUTPUT = NLP_OUTPUT_DIR / "ticker_daily.parquet"
TOPIC_DAILY_OUTPUT = NLP_OUTPUT_DIR / "topic_daily.parquet"
TOPIC_MODEL_DIR = NLP_OUTPUT_DIR / "bertopic_model"
CHECKPOINT_SCORED = NLP_OUTPUT_DIR / "checkpoint_articles_scored.parquet"

# Sentiment backend selector.
MODEL_NAME = "phobert"

# PhoBERT sentiment configuration
PHOBERT_MODEL_NAME = "wonrax/phobert-base-vietnamese-sentiment"
PHOBERT_MAX_LENGTH = 256
PHOBERT_BATCH_SIZE = 32
PHOBERT_DEVICE = "cpu"

# Canonical internal label order expected by the pipeline.
SENTIMENT_LABELS = ["negative", "neutral", "positive"]

# Weight configuration
RECENCY_DECAY_TAU_DAYS = float("inf")  # no time-decay for historical feature building
DEFAULT_SOURCE_CREDIBILITY = 1.0

# Keyword extraction configuration
KEYWORD_TOP_N = 8
KEYWORD_NGRAM_MIN = 1
KEYWORD_NGRAM_MAX = 3

# Topic modeling configuration
TOPIC_DEFAULT_ENABLED = False
TOPIC_TEXT_COLUMN = "text_for_topic_modeling"
TOPIC_EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
TOPIC_LANGUAGE = "multilingual"
TOPIC_MIN_TOPIC_SIZE = 5
TOPIC_TOP_N_WORDS = 8
TOPIC_NGRAM_MIN = 1
TOPIC_NGRAM_MAX = 2
TOPIC_MIN_DF = 2
TOPIC_REDUCE_OUTLIERS = True
TOPIC_LABEL_WORDS = 4
