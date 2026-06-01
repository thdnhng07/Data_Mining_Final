"""
Feature Matrix pipeline — configuration constants.

Edit here to change paths, windows, or macro buckets.
feature_matrix.py imports everything from this file.
"""

# ── Paths ─────────────────────────────────────────────────────────────────────
TA_CSV       = "data/TA/ochlv.csv"
ARTICLES_NLP = "data/nlp/articles_nlp.parquet"
OUTPUT_DIR   = "data/feature_matrix"

# ── Session cutoff (ICT, ~15 min before 15:00 close) ─────────────────────────
# Articles published after this time on day T are assigned to T+1 before the
# trading-day snap.  Post-cutoff, weekend, and holiday articles all forward to
# the next session via the same searchsorted logic.
SESSION_CUTOFF_TIME = "14:45"

# ── Rolling / warm-up windows (in trading days) ───────────────────────────────
MOMENTUM_WINDOWS = (3, 7)   # short / long momentum windows
WARMUP_DAYS      = 7        # rows dropped from the head of each symbol so every
                             # _7d rolling feature is fully populated

# ── Macro topic buckets ───────────────────────────────────────────────────────
# Fixed list of topic_label_readable values used as market-wide / macro features.
# Aligned to the domain categories in Web_Scrape/config/macro_keywords.py.
# Hardcoded (not data-derived) to prevent distribution leakage.
# "education_labor", "general_news", "health_lifestyle", "transport_weather"
# are excluded — not macro-economically relevant to VN30 direction.
MACRO_BUCKETS = [
    "banking_finance",
    "business_consumer",
    "energy_commodities",
    "real_estate",
    "technology_ai",
]
