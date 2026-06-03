"""Stage 5 prediction pipeline configuration."""

from pathlib import Path

DATASET_ID = "thdnhng07/Data_Mining_Project"

REPO_ROOT = Path(__file__).resolve().parents[1]
FEATURE_MATRIX_PARQUET = REPO_ROOT / "data" / "feature_matrix" / "feature_matrix.parquet"
FEATURE_MATRIX_CSV = REPO_ROOT / "data" / "feature_matrix" / "feature_matrix.csv"
OUTPUT_DIR = REPO_ROOT / "data" / "predict"

TARGET_COL = "target_up"
DATE_COL = "date"
SYMBOL_COL = "symbol"

SEED = 42
N_SPLITS = 5
TEST_FRAC = 0.15
VAL_FRAC = 0.15
EMBARGO_DAYS = 1
DEFAULT_THRESHOLD = 0.5

RAW_PRICE_COLS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "macd",
    "macd_signal",
    "macd_hist",
    "bb_upper",
    "bb_lower",
    "bb_middle",
]

TA_COLS = [
    "rsi",
    "return_1d",
    "return_5d",
    "macd_pct",
    "macd_signal_pct",
    "macd_hist_pct",
    "bb_pct",
    "volume_log",
    "obv_chg_1d",
]

TICKER_SENTIMENT_COLS = [
    "sent_mean",
    "sent_weighted",
    "sent_min",
    "sent_max",
    "pos_ratio",
    "neg_ratio",
    "article_count",
    "article_count_excl",
    "article_count_shared",
    "article_count_log",
    "has_news",
    "days_since_news",
]

MOMENTUM_COLS = [
    "sent_w_mean_3d",
    "sent_w_mean_7d",
    "has_news_7d",
    "sent_accel",
    "vol_z_3d",
    "vol_z_7d",
]

MACRO_MARKET_COLS = [
    "market_sent_mean",
    "market_article_count",
    "macro_banking_finance_n",
    "macro_banking_finance_sent",
    "macro_business_consumer_n",
    "macro_business_consumer_sent",
    "macro_energy_commodities_n",
    "macro_energy_commodities_sent",
    "macro_real_estate_n",
    "macro_real_estate_sent",
    "macro_technology_ai_n",
    "macro_technology_ai_sent",
]

TOPIC_COLS = ["dominant_topic_label"]

ABLATION_BLOCKS = {
    "B0 Majority": [],
    "B1 TA only": TA_COLS,
    "B2 + Ticker sentiment": TA_COLS + TICKER_SENTIMENT_COLS,
    "B3 + Momentum": TA_COLS + TICKER_SENTIMENT_COLS + MOMENTUM_COLS,
    "B4 + Macro/market": TA_COLS + TICKER_SENTIMENT_COLS + MOMENTUM_COLS + MACRO_MARKET_COLS,
    "B5 Full": TA_COLS + TICKER_SENTIMENT_COLS + MOMENTUM_COLS + MACRO_MARKET_COLS + TOPIC_COLS,
}
