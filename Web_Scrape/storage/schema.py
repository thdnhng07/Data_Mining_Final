"""
storage/schema.py — Single source of truth for parquet schemas.

Both classifiers, both crawlers, and the writer import from here.
Change a column in one place only.

Schema version: 1.0.0
Breaking changes → write to articles_v2/, article_tickers_v2/.
Additive changes (new nullable col) → bump minor version, update _SCHEMA_VERSION file.
"""

import pyarrow as pa

SCHEMA_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# articles — one row per crawled article
# Partition keys: source, year_month (derived from publish_time at write time)
# ---------------------------------------------------------------------------
ARTICLES_SCHEMA = pa.schema([
    ("article_id",        pa.string()),                            # sha256(normalize_url)[:16]
    ("url",               pa.string()),                            # canonical URL
    ("source",            pa.string()),                            # partition col
    ("title",             pa.string()),
    ("short_description", pa.string()),                            # nullable
    ("content",           pa.string()),                            # plain text (markdown stripped)
    ("markdown_content",  pa.string()),                            # html2text output, for NLP
    ("publish_time",      pa.timestamp("ns", tz="Asia/Ho_Chi_Minh")),
    ("crawled_time",      pa.timestamp("ns", tz="UTC")),           # wall clock at crawl moment
    ("author",            pa.string()),                            # nullable
    ("category",          pa.string()),                            # from source site, nullable
    ("tags",              pa.list_(pa.string())),                  # from source, not classifier
    ("view_counts",       pa.int64()),                             # rarely populated, nullable
    ("image_url",         pa.string()),                            # nullable
    ("macro_topics",      pa.list_(pa.string())),                  # classifier output; [] if none
    ("is_macro",          pa.bool_()),                             # len(macro_topics) > 0
    ("has_tickers",       pa.bool_()),                             # any ticker matched
    ("crawl_method",      pa.string()),                            # "rss" | "sitemap"
])

# ---------------------------------------------------------------------------
# article_tickers — one row per (article, ticker) pair
# Partition keys: source, year_month — mirrors articles for join locality
# publish_time and source denormalized so NLP can filter without joining articles
# ---------------------------------------------------------------------------
ARTICLE_TICKERS_SCHEMA = pa.schema([
    ("article_id",    pa.string()),                                # FK → articles.article_id
    ("ticker",        pa.string()),                                # e.g. "VCB"
    ("exchange",      pa.string()),                                # "HOSE" | "HNX" | "UPCOM"
    ("mention_count", pa.int32()),                                 # >= 1
    ("match_source",  pa.string()),                                # "title" | "content" | "both"
    ("match_type",    pa.string()),                                # "symbol" | "alias"
    ("confidence",    pa.float32()),                               # 0.0 – 1.0
    ("publish_time",  pa.timestamp("ns", tz="Asia/Ho_Chi_Minh")), # denormalized for filtering
    ("source",        pa.string()),                                # denormalized + partition col
])
