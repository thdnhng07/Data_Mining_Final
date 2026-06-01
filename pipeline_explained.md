# Stock Prediction Pipeline — Production-Grade Reference (v3)

## Overview

This pipeline predicts next-day price movement direction (**UP / DOWN**) for VN30 stocks by
combining technical analysis with a **two-tier news sentiment system**: ticker-specific
Vietnamese financial news AND broad macro/geopolitical news that affects the entire market.

```
┌─────────────────────────────────────────────────────────────────┐
│                      Web Scraping (Stage 1)                     │
│                                                                 │
│  Tier 1: Ticker-Specific          Tier 2: Macro/Broad News      │
│  ─────────────────────────        ──────────────────────────    │
│  CafeF ticker pages               CafeF macro section           │
│  VnEconomy ticker pages           VnExpress economy/world       │
│  Vietstock ticker pages           Tuoi Tre economy              │
│                                   Nhan Dan economy              │
│                                   Reuters RSS (English)         │
│                                   AP News RSS (English)         │
│                                                                 │
│           ↓ Relevance Filter (removes entertainment/celebrity)  │
└──────────────────────────────┬──────────────────────────────────┘
                               │
        ┌──────────────────────┴──────────────────────┐
        ▼                                             ▼
  Ticker Sentiment (Stage 2A)              Macro Sentiment (Stage 2B)
  Per (ticker, date)                       Per (date) — market-wide
        │                                             │
        └──────────────────────┬──────────────────────┘
                               ▼
                    Feature Matrix (Stage 4)
                    TA features + ticker sentiment + macro sentiment
                               │
                               ▼
                    Prediction Model (Stage 5)
```

**Why macro news matters for VN30:**

- **FED rate decisions** directly affect VND/USD exchange rates, which drives import-cost
  risk for Vietnamese manufacturers and profit margins for export-oriented firms.
- **Geopolitical events** (wars, sanctions) disrupt commodity supply chains. HPG (steel),
  GVR (rubber), PLX (petroleum) are highly sensitive.
- **US-China trade tensions** affect Vietnam's role as a manufacturing alternative.
  FPT, MWG, and textile-sector firms benefit or suffer based on trade flow redirections.
- **Domestic policy decisions** (State Bank of Vietnam rate changes, government spending)
  affect banking stocks (VCB, BID, CTG) more than any single company news.

**Critical framing:** Expected directional accuracy on out-of-sample data is 52–58%.
Above 60% triggers a data leakage audit before any celebration.

---

## Changelog vs. v2

| # | Stage | Change |
|---|-------|--------|
| 1 | 1 | Two-tier source architecture: ticker-specific + macro/broad category sources |
| 2 | 1 | `SourceConfig` extended with `scrape_mode`, `category_urls`, `category_label`, `language` |
| 3 | 1 | RSS feed parsing via `feedparser` for English-language international sources |
| 4 | 1 | Keyword-based relevance filter — excludes entertainment, celebrity, sports |
| 5 | 1 | `article_category` field: classifies each article into macro subcategory |
| 6 | 1 | Language detection: routes articles to correct NLP model (Vietnamese vs. English) |
| 7 | 1 | Output schema updated: adds `language`, `scrape_mode`, `article_category`, `relevance_score` |
| 8 | 2 | Split into 2A (ticker sentiment) and 2B (macro sentiment aggregation) |
| 9 | 2 | Macro sentiment creates market-wide features: `macro_sentiment_mean`, `fed_sentiment_mean`, `geo_sentiment_mean`, `trade_sentiment_mean`, `macro_uncertainty_index` |
| 10 | 4 | Macro sentiment features join to ALL ticker rows by date (broadcast join) |
| 11 | 5 | Ablation updated: TA-only vs TA+ticker NLP vs TA+ticker NLP+macro NLP |

---

## Stage 1 — Web Scraping Pipeline

### Goal

Collect two categories of news articles with accurate, timezone-aware timestamps:

1. **Ticker-specific articles**: news that names or directly discusses a VN30 stock
2. **Macro/broad articles**: FED decisions, geopolitical events, trade policy, commodity
   prices, Vietnam domestic macroeconomic news — content that affects market direction
   without mentioning individual tickers

### Output Format

```python
# DataFrame saved as: data/raw/news/news_YYYY-MM-DD.parquet
pd.DataFrame({
    "headline":          pd.Series(dtype="string"),
    "body":              pd.Series(dtype="string"),
    "url":               pd.Series(dtype="string"),             # Canonical URL
    "published_at":      pd.Series(dtype="datetime64[ns, UTC+07:00]"),  # Always VNT
    "source":            pd.Series(dtype="string"),             # Source name
    "language":          pd.Series(dtype="string"),             # "vi" | "en"
    "scrape_mode":       pd.Series(dtype="string"),             # "ticker" | "category"
    "article_category":  pd.Series(dtype="string"),             # See category taxonomy below
    "tickers":           pd.Series(dtype="object"),             # list[str]; empty for macro articles
    "relevance_score":   pd.Series(dtype="int16"),              # Keyword match count; 0 = filtered out
})
```

**Article category taxonomy:**

| `article_category` | Meaning | Example trigger |
|---|---|---|
| `ticker_specific` | Names a VN30 stock | "VIC reports Q2 earnings" |
| `monetary_policy` | Central bank rates, FED, FOMC, SBV | "Fed raises rates by 25bps" |
| `geopolitical` | Wars, sanctions, diplomatic tensions | "Ukraine conflict disrupts wheat supply" |
| `trade_tariffs` | Tariffs, trade agreements, export restrictions | "US imposes 25% tariff on Vietnamese goods" |
| `domestic_macro` | Vietnam GDP, CPI, budget, government stimulus | "Vietnam CPI rises 4.2% YoY" |
| `commodities` | Oil, gold, steel, rubber, copper prices | "Brent crude falls below $70" |
| `currency` | USD/VND, DXY, exchange rate policy | "VND weakens to 25,400 vs USD" |
| `global_macro` | US jobs, PMI, recession signals, China GDP | "US non-farm payrolls miss forecast" |

### Expected Output (sample)

```
=== Scrape run: 2024-03-15 ===
Tier 1 (ticker-specific):  84 articles fetched, 71 unique
Tier 2 (macro/category):  127 articles fetched, 109 unique
After relevance filtering: 163 total (17 discarded as irrelevant)

article_category     | count | avg_relevance_score
---------------------|-------|--------------------
ticker_specific      |  71   | 4.2
domestic_macro       |  28   | 3.8
monetary_policy      |  18   | 5.1
geopolitical         |  21   | 3.2
trade_tariffs        |  12   | 4.6
commodities          |   8   | 3.0
currency             |   3   | 3.5
global_macro         |   2   | 2.8

Language breakdown:  Vietnamese: 149, English: 14
```

---

### 1.1 Two-tier source architecture

Sources are split into two modes defined on the `SourceConfig` dataclass:

- **`ticker` mode**: URL template contains `{ticker}` and `{page}` placeholders.
  The scraper queries one URL per stock per source. These produce `ticker_specific` articles.

- **`category` mode**: Fixed URL list for topic/section pages (economy, world news, etc.).
  No ticker parameter. The scraper iterates these URLs and classifies articles by keyword.

```python
from dataclasses import dataclass, field
from typing import Literal

@dataclass
class SourceConfig:
    name: str
    language: Literal["vi", "en"]
    scrape_mode: Literal["ticker", "category", "rss"]

    # ── Ticker mode ────────────────────────────────────────────────
    search_url_template: str | None = None   # {ticker} and {page} placeholders

    # ── Category mode ──────────────────────────────────────────────
    category_urls: list[str] = field(default_factory=list)
    # Each entry maps one URL to its primary macro category:
    # [("https://vnexpress.net/kinh-doanh", "domestic_macro"), ...]
    category_url_map: list[tuple[str, str]] = field(default_factory=list)

    # ── RSS mode ───────────────────────────────────────────────────
    rss_urls: list[str] = field(default_factory=list)  # feedparser-compatible URLs

    # ── Common ─────────────────────────────────────────────────────
    article_list_selector: str = ""         # CSS selector (not used for RSS)
    headline_selector: str = ""
    url_selector: str = ""
    timestamp_selector: str = ""
    body_selectors: list[str] = field(default_factory=list)
    url_prefix: str = ""
    max_pages: int = 3
```

---

### 1.2 Source registry

> **⚠️ WARNING:** URL templates, CSS selectors, and RSS feed URLs below are structural
> examples. Every single URL and CSS selector **must** be verified against the live site
> DOM before running. Sites redesign without warning. Verify in a browser first.

**Tier 1 — Ticker-specific sources (scrape_mode = "ticker"):**

```python
TICKER_SOURCES: dict[str, SourceConfig] = {
    "cafef": SourceConfig(
        name="CafeF", language="vi", scrape_mode="ticker",
        search_url_template="https://cafef.vn/[VERIFY-PATH]/{ticker}.chn?page={page}",
        article_list_selector="[VERIFY-SELECTOR]",
        headline_selector="[VERIFY-SELECTOR]",
        url_selector="a",
        timestamp_selector="[VERIFY-SELECTOR]",
        body_selectors=["[VERIFY-SELECTOR-1]", "[VERIFY-SELECTOR-2]"],
        url_prefix="https://cafef.vn",
        max_pages=3,
    ),
    "vneconomy": SourceConfig(
        name="VnEconomy", language="vi", scrape_mode="ticker",
        search_url_template="https://vneconomy.vn/[VERIFY-PATH]/{ticker}.htm?page={page}",
        article_list_selector="[VERIFY-SELECTOR]",
        headline_selector="[VERIFY-SELECTOR]",
        url_selector="a",
        timestamp_selector="[VERIFY-SELECTOR]",
        body_selectors=["[VERIFY-SELECTOR]"],
        url_prefix="https://vneconomy.vn",
        max_pages=2,
    ),
    "vietstock": SourceConfig(
        name="Vietstock", language="vi", scrape_mode="ticker",
        search_url_template="https://vietstock.vn/{ticker}/tin-tuc/{page}.htm",
        article_list_selector="[VERIFY-SELECTOR]",
        headline_selector="[VERIFY-SELECTOR]",
        url_selector="a",
        timestamp_selector="[VERIFY-SELECTOR]",
        body_selectors=["[VERIFY-SELECTOR]"],
        url_prefix="https://vietstock.vn",
        max_pages=2,
    ),
}
```

**Tier 2 — Macro/category sources (scrape_mode = "category"):**

```python
CATEGORY_SOURCES: dict[str, SourceConfig] = {
    "cafef_macro": SourceConfig(
        name="CafeF Macro", language="vi", scrape_mode="category",
        category_url_map=[
            ("https://cafef.vn/vi-mo-dau-tu.chn",    "domestic_macro"),
            ("https://cafef.vn/tai-chinh-ngan-hang.chn", "monetary_policy"),
            ("https://cafef.vn/hang-hoa.chn",         "commodities"),
        ],
        # Selectors same structure as ticker sources but on category pages
        article_list_selector="[VERIFY-SELECTOR]",
        headline_selector="[VERIFY-SELECTOR]",
        url_selector="a",
        timestamp_selector="[VERIFY-SELECTOR]",
        body_selectors=["[VERIFY-SELECTOR]"],
        url_prefix="https://cafef.vn",
        max_pages=2,
    ),
    "vnexpress_macro": SourceConfig(
        name="VnExpress", language="vi", scrape_mode="category",
        category_url_map=[
            ("https://vnexpress.net/kinh-doanh",    "domestic_macro"),
            ("https://vnexpress.net/the-gioi",      "geopolitical"),
            ("https://vnexpress.net/kinh-doanh/quoc-te", "global_macro"),
        ],
        article_list_selector="[VERIFY-SELECTOR]",
        headline_selector="[VERIFY-SELECTOR]",
        url_selector="a",
        timestamp_selector="[VERIFY-SELECTOR]",
        body_selectors=["[VERIFY-SELECTOR]"],
        url_prefix="https://vnexpress.net",
        max_pages=2,
    ),
    "tuoitre_macro": SourceConfig(
        name="Tuoi Tre", language="vi", scrape_mode="category",
        category_url_map=[
            ("https://tuoitre.vn/kinh-te.htm",   "domestic_macro"),
            ("https://tuoitre.vn/the-gioi.htm",  "geopolitical"),
        ],
        article_list_selector="[VERIFY-SELECTOR]",
        headline_selector="[VERIFY-SELECTOR]",
        url_selector="a",
        timestamp_selector="[VERIFY-SELECTOR]",
        body_selectors=["[VERIFY-SELECTOR]"],
        url_prefix="https://tuoitre.vn",
        max_pages=2,
    ),
    "nhandan_macro": SourceConfig(
        name="Nhan Dan", language="vi", scrape_mode="category",
        # Party-aligned — useful for policy signals before official announcements
        category_url_map=[
            ("https://nhandan.vn/kinhte/",    "domestic_macro"),
            ("https://nhandan.vn/thegioi/",   "geopolitical"),
        ],
        article_list_selector="[VERIFY-SELECTOR]",
        headline_selector="[VERIFY-SELECTOR]",
        url_selector="a",
        timestamp_selector="[VERIFY-SELECTOR]",
        body_selectors=["[VERIFY-SELECTOR]"],
        url_prefix="https://nhandan.vn",
        max_pages=1,
    ),
}
```

**Tier 2 — International RSS sources (scrape_mode = "rss"):**

```python
RSS_SOURCES: dict[str, SourceConfig] = {
    "reuters_business": SourceConfig(
        name="Reuters Business", language="en", scrape_mode="rss",
        rss_urls=[
            "https://feeds.reuters.com/reuters/businessNews",
            "https://feeds.reuters.com/reuters/companyNews",
        ],
        # RSS body fetching still needs body_selectors for the article page
        body_selectors=["[VERIFY-SELECTOR]"],
    ),
    "ap_business": SourceConfig(
        name="AP News Business", language="en", scrape_mode="rss",
        rss_urls=[
            "https://rsshub.app/apnews/topics/business",     # Verify this route is active
            "https://rsshub.app/apnews/topics/world-news",
        ],
        body_selectors=["[VERIFY-SELECTOR]"],
    ),
}
```

> **RSS note:** RSS feed URLs change. The `rsshub.app` routes are community-maintained
> and may break. Always have a fallback HTML-scraping version of the same source.
> RSS timestamps are ISO 8601 — no Vietnamese timestamp parsing needed. They arrive
> in UTC and must still be converted to VNT for the pre-market filter.

---

### 1.3 RSS feed parsing

RSS sources bypass BeautifulSoup list-parsing. Use `feedparser`:

```python
import feedparser
from datetime import datetime, timezone, timedelta

VNT = timezone(timedelta(hours=7))

def parse_rss_feed(rss_url: str, target_date: date) -> list[dict]:
    """
    Parse an RSS feed and return article metadata for target_date.
    RSS timestamps are already structured — no custom Vietnamese parsing needed.
    """
    feed = feedparser.parse(rss_url)

    if feed.bozo:
        logger.warning("Malformed RSS feed at %s: %s", rss_url, feed.bozo_exception)
        return []

    results = []
    for entry in feed.entries:
        # feedparser normalizes timestamps to time.struct_time in UTC
        if not hasattr(entry, "published_parsed") or entry.published_parsed is None:
            logger.debug("RSS entry has no timestamp: %s", entry.get("title", "?"))
            continue

        published_at = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
        published_at_vnt = published_at.astimezone(VNT)

        if published_at_vnt.date() != target_date:
            continue

        results.append({
            "headline":   entry.get("title", ""),
            "url":        entry.get("link", ""),
            "published_at": published_at_vnt,
            "summary":    entry.get("summary", ""),   # Often sufficient; body fetch is optional
        })

    return results
```

---

### 1.4 Relevance filtering

> **This is the most important addition in v3.** Category pages (VnExpress world news,
> Tuoi Tre, etc.) contain a mix of market-relevant and market-irrelevant articles.
> Without filtering, celebrity deaths, sports results, and lifestyle content pollute
> your sentiment features. A news article about a pop star "winning big" will score
> as positive sentiment and corrupt your market signal.

**Design:** A keyword whitelist organized by macro category. Articles must score ≥ 2
to be kept. Headline matches count double (more signal per word than body). Articles
matching any blacklist keyword are immediately discarded regardless of whitelist score.

```python
# ── Relevance whitelist — organized by article_category ───────────────────
RELEVANCE_KEYWORDS: dict[str, list[str]] = {
    "monetary_policy": [
        # English
        "federal reserve", "fed", "fomc", "interest rate", "rate hike", "rate cut",
        "basis points", "bps", "quantitative easing", "qe", "taper", "central bank",
        "jerome powell", "inflation target", "monetary policy", "yield curve",
        # Vietnamese
        "ngân hàng trung ương", "lãi suất", "lạm phát", "nhnn", "ngân hàng nhà nước",
        "chính sách tiền tệ", "tỷ lệ lãi suất", "cục dự trữ liên bang",
    ],
    "geopolitical": [
        # English
        "war", "conflict", "sanctions", "invasion", "ceasefire", "nato", "missile",
        "ukraine", "russia", "israel", "hamas", "taiwan strait", "south china sea",
        "biển đông", "military", "geopolitical", "embargo", "nuclear",
        # Vietnamese
        "chiến tranh", "xung đột", "trừng phạt", "xâm lược", "ngừng bắn", "tên lửa",
        "địa chính trị", "quân sự", "cấm vận", "căng thẳng địa chính trị",
    ],
    "trade_tariffs": [
        # English
        "tariff", "trade war", "import duty", "export ban", "trade deficit",
        "trade surplus", "wto", "rcep", "cptpp", "supply chain", "protectionism",
        "anti-dumping", "countervailing", "section 301", "section 232",
        # Vietnamese
        "thuế nhập khẩu", "chiến tranh thương mại", "xuất khẩu", "nhập khẩu",
        "chuỗi cung ứng", "hiệp định thương mại", "rào cản thương mại",
        "thặng dư thương mại", "thâm hụt thương mại",
    ],
    "domestic_macro": [
        # English
        "vietnam gdp", "vietnam cpi", "vietnam inflation", "vietnam growth",
        "state budget", "fiscal deficit", "government bond", "vietnam bond",
        # Vietnamese
        "gdp", "tăng trưởng kinh tế", "chỉ số giá tiêu dùng", "cpi",
        "ngân sách nhà nước", "trái phiếu chính phủ", "thâm hụt ngân sách",
        "fdi", "vốn đầu tư nước ngoài", "tổng sản phẩm quốc nội",
        "sản xuất công nghiệp", "bán lẻ", "xuất khẩu việt nam",
    ],
    "commodities": [
        # English
        "crude oil", "brent", "wti", "opec", "gold price", "silver", "copper",
        "iron ore", "steel price", "rubber", "coal", "natural gas", "commodity",
        "raw material",
        # Vietnamese
        "giá dầu", "dầu thô", "vàng", "đồng", "thép", "quặng sắt",
        "cao su", "than đá", "khí đốt", "hàng hóa", "nguyên liệu",
    ],
    "currency": [
        # English
        "usd vnd", "exchange rate", "dollar", "dxy", "currency devaluation",
        "currency appreciation", "forex", "fx rate", "vnd weakens", "vnd strengthens",
        # Vietnamese
        "tỷ giá", "đồng đô la", "usd", "tỷ giá usd/vnd", "phá giá",
        "mất giá", "tăng giá", "ngoại tệ", "dự trữ ngoại hối",
    ],
    "global_macro": [
        # English
        "non-farm payrolls", "nfp", "unemployment rate", "pmi", "ism",
        "consumer confidence", "recession", "gdp growth", "china gdp",
        "us cpi", "us inflation", "yield", "treasury", "debt ceiling",
        "imf", "world bank", "oecd",
        # Vietnamese
        "kinh tế mỹ", "kinh tế trung quốc", "kinh tế toàn cầu",
        "suy thoái kinh tế", "tăng trưởng toàn cầu", "imf", "ngân hàng thế giới",
    ],
}

# All whitelist terms flattened into a single set for fast lookup
ALL_WHITELIST = {
    term for terms in RELEVANCE_KEYWORDS.values() for term in terms
}

# ── Blacklist — immediate discard regardless of whitelist score ────────────
BLACKLIST_KEYWORDS: list[str] = [
    # Entertainment / celebrity
    "celebrity", "singer", "actor", "actress", "movie", "film", "concert",
    "music video", "album", "dating", "wedding", "divorce", "scandal",
    "hot girl", "streamer", "youtuber", "tiktok star",
    # Vietnamese entertainment
    "ca sĩ", "diễn viên", "phim", "nhạc", "concert", "đám cưới", "ly hôn",
    "sao việt", "hoa hậu", "người mẫu", "hot boy", "hot girl",
    # Sports (unless financial/sponsorship angle — those will still score whitelist points)
    "football", "soccer", "world cup", "olympics", "nba", "nfl", "tennis",
    "bóng đá", "cầu thủ", "clb", "câu lạc bộ bóng đá",
    # Lifestyle / non-market
    "recipe", "food", "restaurant", "travel", "tourism", "fashion", "beauty",
    "ẩm thực", "du lịch", "thời trang", "làm đẹp",
]

def score_relevance(headline: str, body: str) -> tuple[int, str]:
    """
    Score an article's market relevance and classify its category.

    Returns:
        (relevance_score, article_category)
        relevance_score = 0 means discard; category = "irrelevant"

    Scoring:
        - Each whitelist keyword match in body:    +1
        - Each whitelist keyword match in headline: +2 (more signal per word)
        - Any blacklist keyword match:              immediately return (0, "irrelevant")
    """
    text_lower     = (headline + " " + body).lower()
    headline_lower = headline.lower()

    # ── Blacklist check first ──────────────────────────────────────────────
    for bad_kw in BLACKLIST_KEYWORDS:
        if bad_kw in text_lower:
            return 0, "irrelevant"

    # ── Whitelist scoring per category ────────────────────────────────────
    category_scores: dict[str, int] = {}
    for category, keywords in RELEVANCE_KEYWORDS.items():
        score = 0
        for kw in keywords:
            if kw in headline_lower:
                score += 2   # Headline hit = double weight
            elif kw in text_lower:
                score += 1
        if score > 0:
            category_scores[category] = score

    if not category_scores:
        return 0, "irrelevant"

    # Article belongs to the category with the highest keyword score
    best_category = max(category_scores, key=category_scores.get)
    total_score   = sum(category_scores.values())

    # Minimum threshold: at least 2 points total to be considered relevant
    if total_score < 2:
        return 0, "irrelevant"

    return total_score, best_category
```

> **Tuning note:** The threshold of `score ≥ 2` is a starting point.
> After your first scrape run, manually review the 20 lowest-scoring accepted articles
> and 20 highest-scoring discarded articles. Adjust the threshold and keyword lists
> based on what you find. This is not a set-and-forget step.

---

### 1.5 Language detection

Articles need to be routed to the correct NLP model in Stage 2:
- Vietnamese (`"vi"`) → PhoBERT or translate → FinBERT
- English (`"en"`) → FinBERT directly (no translation needed)

For this pipeline, language is known from the source config (`SourceConfig.language`).
No runtime language detection library is needed. RSS sources from Reuters/AP are English;
all Vietnamese news sites are Vietnamese. Set `language` in the config, propagate it to the
article record, and route in Stage 2 based on this field.

```python
# Language is determined at the source level, not per-article
article["language"] = config.language   # "vi" or "en"
```

> **Edge case:** Some Vietnamese sites occasionally publish English-language articles.
> This is rare enough to ignore for an academic project. If you find it causing errors,
> add a simple `langdetect` check on the headline as a fallback.

---

### 1.6 Vietnamese timestamp parsing (timezone-aware)

> **⚠️ CRITICAL:** `datetime.now()` returns local server time. If your server runs
> in UTC, relative timestamps ("2 giờ trước") are computed against the wrong base time.
> Vietnam Standard Time is **UTC+7** with no daylight saving. Always use it explicitly.

```python
from datetime import datetime, timedelta, timezone
import dateutil.parser, re

VNT = timezone(timedelta(hours=7))

def _now_vnt() -> datetime:
    return datetime.now(tz=VNT)   # Never call datetime.now() without tz

def parse_vi_timestamp(raw: str) -> datetime | None:
    """
    Parse Vietnamese relative and absolute timestamps.
    Returns None on failure — callers must skip articles with None timestamps.
    A wrong timestamp is worse than a missing article.
    """
    raw = raw.strip()
    now = _now_vnt()

    m = re.match(r"(\d+)\s*giờ\s*trước", raw)
    if m: return now - timedelta(hours=int(m.group(1)))

    m = re.match(r"(\d+)\s*phút\s*trước", raw)
    if m: return now - timedelta(minutes=int(m.group(1)))

    m = re.match(r"(\d+)\s*ngày\s*trước", raw)
    if m: return now - timedelta(days=int(m.group(1)))

    m = re.match(r"[Hh]ôm\s*nay[,\s]+(\d{1,2}):(\d{2})", raw)
    if m: return now.replace(hour=int(m.group(1)), minute=int(m.group(2)),
                              second=0, microsecond=0)

    m = re.match(r"[Hh]ôm\s*qua[,\s]+(\d{1,2}):(\d{2})", raw)
    if m:
        yesterday = now - timedelta(days=1)
        return yesterday.replace(hour=int(m.group(1)), minute=int(m.group(2)),
                                  second=0, microsecond=0)

    m = re.match(r"(\d{1,2})/(\d{1,2})/(\d{4})(?:\s+(\d{1,2}):(\d{2}))?", raw)
    if m:
        try:
            return datetime(int(m.group(3)), int(m.group(2)), int(m.group(1)),
                            int(m.group(4) or 0), int(m.group(5) or 0), tzinfo=VNT)
        except ValueError:
            return None

    try:
        parsed = dateutil.parser.parse(raw)
        return parsed.replace(tzinfo=VNT) if parsed.tzinfo is None else parsed
    except (ValueError, OverflowError):
        logger.warning("Unparseable timestamp: %r — article skipped", raw)
        return None
```

---

### 1.7 Canonical URL deduplication

> **⚠️ KNOWN FAILURE MODE:** The same macro article is often republished across multiple
> Vietnamese sites on the same day. VnExpress will carry an MBS (State Bank) announcement
> that CafeF and Tuoi Tre also carry verbatim. Without canonicalization + deduplication,
> this triple-counts the same event's sentiment.

```python
import hashlib
from urllib.parse import urlparse, urlunparse, parse_qs, urlencode

_TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_content", "utm_term",
    "ref", "fbclid", "gclid", "source", "from", "_ga",
}

def canonicalize_url(url: str) -> str:
    parsed   = urlparse(url)
    clean_qs = {k: v for k, v in parse_qs(parsed.query).items()
                if k.lower() not in _TRACKING_PARAMS}
    return urlunparse((
        parsed.scheme, parsed.netloc, parsed.path,
        parsed.params, urlencode(sorted(clean_qs.items()), doseq=True), ""
    )).rstrip("/")

_seen_hashes: set[str] = set()

def is_new(url: str) -> bool:
    h = hashlib.sha256(canonicalize_url(url).encode()).hexdigest()[:16]
    if h in _seen_hashes: return False
    _seen_hashes.add(h)
    return True
```

> **Limitation of URL deduplication:** Two different URLs pointing to the same story
> (e.g., Reuters originals vs. a VnExpress translation) will pass deduplication.
> Headline similarity deduplication (e.g., MinHash or simple edit distance) would catch
> these, but adds significant complexity. For academic scope, URL deduplication is sufficient
> with a note in your limitations section.

---

### 1.8 Hardened HTTP session

```python
import random, time
from urllib.parse import urlparse
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_4) AppleWebKit/605.1.15 Version/17.4 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64; rv:125.0) Gecko/20100101 Firefox/125.0",
]

def make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=3, backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        respect_retry_after_header=True,
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session

class PoliteFetcher:
    """Per-domain rate limiting with jitter. One instance shared across all sources."""

    def __init__(self, min_delay: float = 1.5, max_delay: float = 3.5, timeout: int = 15):
        self.session   = make_session()
        self.min_delay = min_delay
        self.max_delay = max_delay
        self.timeout   = timeout
        self._last: dict[str, float] = {}

    def get(self, url: str) -> requests.Response | None:
        domain  = urlparse(url).netloc
        elapsed = time.monotonic() - self._last.get(domain, 0.0)
        delay   = random.uniform(self.min_delay, self.max_delay)
        if elapsed < delay:
            time.sleep(delay - elapsed)

        try:
            resp = self.session.get(
                url,
                headers={"User-Agent": random.choice(USER_AGENTS),
                         "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8"},
                timeout=self.timeout,
            )
            self._last[domain] = time.monotonic()
            return resp if resp.status_code == 200 else None
        except requests.exceptions.RequestException as e:
            logger.warning("Fetch failed for %s: %s", url, e)
            return None
```

---

### 1.9 Article body fetch

Used for both ticker and category modes. RSS sources may skip body fetch if the
RSS summary is sufficient (check `entry.summary` length — often 200–500 chars).

```python
def fetch_body(url: str, body_selectors: list[str], fetcher: PoliteFetcher) -> str:
    resp = fetcher.get(url)
    if resp is None:
        logger.warning("Body fetch failed: %s", url)
        return ""

    soup = BeautifulSoup(resp.text, "html.parser")
    for selector in body_selectors:
        el = soup.select_one(selector)
        if el:
            return el.get_text(separator=" ", strip=True)

    logger.warning("No body selector matched for %s", url)
    return ""
```

---

### 1.10 Main scraping orchestration

```python
from datetime import date

def scrape_all(target_date: date, fetcher: PoliteFetcher) -> pd.DataFrame:
    """
    Run Tier 1 (ticker) + Tier 2 (category + RSS) scraping for target_date.
    Returns a single deduplicated DataFrame with relevance scores applied.
    """
    all_articles = []

    # ── Tier 1: Ticker-specific ────────────────────────────────────────────
    for source_key, config in TICKER_SOURCES.items():
        for ticker in VN30_TICKERS:
            articles = scrape_ticker_source(config, ticker, target_date, fetcher)
            for art in articles:
                art["scrape_mode"]      = "ticker"
                art["article_category"] = "ticker_specific"
                art["tickers"]          = [ticker]
                art["language"]         = config.language
                art["relevance_score"]  = 99   # Ticker articles bypass relevance filter
            all_articles.extend(articles)

    # ── Tier 2: Category HTML scraping ────────────────────────────────────
    for source_key, config in CATEGORY_SOURCES.items():
        for url, primary_category in config.category_url_map:
            articles = scrape_category_source(config, url, target_date, fetcher)
            for art in articles:
                if not is_new(art["url"]):
                    continue
                art["scrape_mode"]  = "category"
                art["tickers"]      = []
                art["language"]     = config.language
                score, category     = score_relevance(art["headline"], art.get("body", ""))
                art["relevance_score"]   = score
                art["article_category"]  = category
                if score >= 2:
                    all_articles.append(art)
                else:
                    logger.debug("Filtered (score=%d): %s", score, art["headline"][:80])

    # ── Tier 2: RSS feeds ─────────────────────────────────────────────────
    for source_key, config in RSS_SOURCES.items():
        for rss_url in config.rss_urls:
            raw_entries = parse_rss_feed(rss_url, target_date)
            for entry in raw_entries:
                if not is_new(entry["url"]):
                    continue
                # Fetch full body for RSS (summary alone is often too short for sentiment)
                entry["body"]     = fetch_body(entry["url"], config.body_selectors, fetcher)
                entry["source"]   = config.name
                entry["language"] = config.language
                entry["scrape_mode"] = "rss"
                entry["tickers"]  = []
                score, category   = score_relevance(entry["headline"], entry.get("body", ""))
                entry["relevance_score"]  = score
                entry["article_category"] = category
                if score >= 2:
                    all_articles.append(entry)

    df = pd.DataFrame(all_articles)
    logger.info(
        "Scrape complete: %d articles | ticker_specific=%d | macro=%d | filtered=%d",
        len(df),
        (df["article_category"] == "ticker_specific").sum(),
        (df["article_category"] != "ticker_specific").sum(),
        len(all_articles) - len(df),   # This undercounts — fix with a counter in production
    )
    return df
```

---

### 1.11 Persist output

```python
output_path = Path(f"data/raw/news/news_{target_date}.parquet")
df.to_parquet(output_path, index=False)
```

### Key risks

| Risk | Consequence | Mitigation |
|------|-------------|------------|
| Category page returns entertainment articles | Sentiment corrupted by non-market content | Relevance filter with keyword whitelist + blacklist |
| Same story published on multiple sites | Triple-counted sentiment spike | URL deduplication (limitation: translation copies not caught) |
| RSS feed URL changes silently | Zero macro articles with no alert | Check `len(rss_articles) == 0` and log ERROR |
| English articles routed to Vietnamese NLP | Wrong sentiment model, degraded accuracy | Language field from `SourceConfig.language` routes to correct model |
| Relevance threshold too low | Entertainment leaks through | Manually review 20 lowest-scoring accepted articles; tune threshold |
| Relevance threshold too high | Legitimate macro news discarded | Check daily `article_category` distribution; investigate zero-count categories |

---

## Stage 2 — NLP Pipeline

This stage now produces **two separate sentiment DataFrames**:

- **2A — Ticker Sentiment**: same as before; `article_category == "ticker_specific"` articles
  only; indexed by `(ticker, date)`
- **2B — Macro Sentiment**: new; all other article categories; indexed by `date` only;
  represents market-wide conditions, not company-specific news

### Output Format

**2A — Ticker Sentiment DataFrame**

```python
# Saved as: data/processed/sentiment/ticker_sentiment_YYYY-MM-DD.parquet
# Indexed by: (ticker, date)
pd.DataFrame({
    "ticker":           pd.Series(dtype="string"),
    "date":             pd.Series(dtype="datetime64[ns]"),
    "sentiment_mean":   pd.Series(dtype="float64"),   # [-1, 1]
    "sentiment_min":    pd.Series(dtype="float64"),
    "sentiment_max":    pd.Series(dtype="float64"),
    "article_count":    pd.Series(dtype="int64"),      # 0 on no-news days
    "negative_ratio":   pd.Series(dtype="float64"),
    "positive_ratio":   pd.Series(dtype="float64"),
}).set_index(["ticker", "date"])
```

**2B — Macro Sentiment DataFrame**

```python
# Saved as: data/processed/sentiment/macro_sentiment_YYYY-MM-DD.parquet
# Indexed by: date (one row per trading day, same for ALL tickers)
pd.DataFrame({
    "date":                    pd.Series(dtype="datetime64[ns]"),
    "macro_sentiment_mean":    pd.Series(dtype="float64"),  # All macro articles combined
    "macro_sentiment_std":     pd.Series(dtype="float64"),  # Disagreement = uncertainty signal
    "macro_article_count":     pd.Series(dtype="int64"),
    "fed_sentiment_mean":      pd.Series(dtype="float64"),  # monetary_policy articles only
    "fed_article_count":       pd.Series(dtype="int64"),    # 0 on non-FED days
    "geo_sentiment_mean":      pd.Series(dtype="float64"),  # geopolitical articles only
    "geo_article_count":       pd.Series(dtype="int64"),
    "trade_sentiment_mean":    pd.Series(dtype="float64"),  # trade_tariffs articles only
    "trade_article_count":     pd.Series(dtype="int64"),
    "domestic_sentiment_mean": pd.Series(dtype="float64"),  # domestic_macro articles only
    "domestic_article_count":  pd.Series(dtype="int64"),
}).set_index("date")
```

### Expected Output (sample — 2B)

```
date       | macro_sent | macro_std | macro_n | fed_sent | fed_n | geo_sent | geo_n
-----------|------------|-----------|---------|----------|-------|----------|------
2024-03-13 |  0.12      |  0.31     |  38     |  0.00    |  0    | -0.22    |  7
2024-03-14 |  0.08      |  0.28     |  41     |  0.00    |  0    | -0.19    |  8
2024-03-15 | -0.34      |  0.44     |  52     | -0.61    |  4    | -0.41    | 14
 ↑ FED hiked rates on 2024-03-15: fed_n > 0 and fed_sent < 0
```

> **`macro_sentiment_std` is a signal, not noise.** High standard deviation on a given day
> means the market is receiving conflicting signals — some sources reporting positively,
> others negatively. This disagreement itself is a volatility predictor. Include it as a
> feature; do not average it away.

### Steps

**2.1–2.3** (Unicode normalization, tokenization note, ticker extraction): unchanged from v2.

**2.4 Sentiment route — by language and category**

Route articles to the correct model based on `language` field:

```python
def score_article(article: dict) -> tuple[float, str]:
    """
    Route to correct sentiment model based on language.
    Returns (score, label) where score ∈ [-1, +1].
    """
    if article["language"] == "en":
        # English articles (Reuters, AP) → FinBERT directly (no translation needed)
        return score_finbert(article["body"] or article["headline"])
    else:
        # Vietnamese articles → PhoBERT with chunking (or translate → FinBERT)
        return score_phobert(article["body"] or article["headline"])
```

> **Why not translate Vietnamese macro articles to English for FinBERT?**
> You could. But macro articles from VnExpress/CafeF are often 800–1500 words.
> Google Translate's free tier is 500k characters/day. With 100+ macro articles
> per day across 30 tickers × backfill over 4 years, you will hit the limit.
> PhoBERT is the better default for Vietnamese. Use FinBERT only for genuinely
> English-language sources.

**2.5 Pre-market filter (timezone-aware)**: unchanged from v2.

**2.6A — Ticker sentiment aggregation** (ticker_specific articles only):

```python
ticker_df = pre_market[pre_market["article_category"] == "ticker_specific"].copy()

ticker_df["date"] = ticker_df["published_at"].apply(
    lambda ts: ts.astimezone(VNT).date()
)
ticker_df_exploded = ticker_df.explode("tickers").rename(columns={"tickers": "ticker"})
ticker_df_exploded = ticker_df_exploded[ticker_df_exploded["ticker"].notna()]

ticker_sentiment = ticker_df_exploded.groupby(["ticker", "date"]).agg(
    sentiment_mean=("score", "mean"),
    sentiment_min=("score", "min"),
    sentiment_max=("score", "max"),
    article_count=("score", "count"),
    negative_ratio=("label", lambda x: (x == "negative").mean()),
    positive_ratio=("label", lambda x: (x == "positive").mean()),
)
```

**2.6B — Macro sentiment aggregation** (all non-ticker articles):

```python
macro_df = pre_market[pre_market["article_category"] != "ticker_specific"].copy()
macro_df["date"] = macro_df["published_at"].apply(
    lambda ts: ts.astimezone(VNT).date()
)

def agg_category(df: pd.DataFrame, category: str) -> pd.DataFrame:
    """Aggregate sentiment for a specific macro category."""
    sub = df[df["article_category"] == category]
    if sub.empty:
        return pd.DataFrame()
    return sub.groupby("date").agg(
        **{f"{category[:3]}_sentiment_mean": ("score", "mean"),
           f"{category[:3]}_article_count":  ("score", "count")}
    )

# Overall macro aggregation
macro_overall = macro_df.groupby("date").agg(
    macro_sentiment_mean=("score", "mean"),
    macro_sentiment_std=("score", "std"),    # Disagreement = uncertainty signal
    macro_article_count=("score", "count"),
).fillna({"macro_sentiment_std": 0.0})      # std is NaN when only 1 article

# Per-category aggregation
fed_agg      = agg_category(macro_df, "monetary_policy")
geo_agg      = agg_category(macro_df, "geopolitical")
trade_agg    = agg_category(macro_df, "trade_tariffs")
domestic_agg = agg_category(macro_df, "domestic_macro")

# Join all into one macro sentiment DataFrame
macro_sentiment = macro_overall \
    .join(fed_agg,      how="left") \
    .join(geo_agg,      how="left") \
    .join(trade_agg,    how="left") \
    .join(domestic_agg, how="left")

# Fill missing category days with 0.0 and 0 count
score_cols = [c for c in macro_sentiment.columns if "sentiment" in c]
count_cols = [c for c in macro_sentiment.columns if "count" in c]
macro_sentiment[score_cols] = macro_sentiment[score_cols].fillna(0.0)
macro_sentiment[count_cols] = macro_sentiment[count_cols].fillna(0).astype("int64")
```

### Key risks

| Risk | Consequence | Mitigation |
|------|-------------|------------|
| English articles sent to PhoBERT | Wrong tokenizer, random scores | Route by `article["language"]` |
| `macro_sentiment_std` filled with 0.0 on single-article days | Std=0 ≠ no uncertainty | Fill with 0.0 but add note in model interpretation |
| FED days produce outlier macro sentiment | Normal aggregation smooths out the signal | `fed_sentiment_mean` is a *separate* feature; don't merge into overall macro mean |
| Macro sentiment always positive/negative for weeks | Stale signal from low article count | `macro_article_count` and `fed_article_count` as features let the model discount low-volume days |

---

## Stage 3 — Technical Analysis Pipeline

No changes from v2. See v2 for full detail.

**Output Format** (summary):

```python
# data/processed/ta/ta_{symbol}.parquet
# Indexed by date; ~13 columns including 'close' (for label construction only)
# First 25+ rows are NaN — dropped in Stage 4
```

---

## Stage 4 — Feature Matrix Assembly

### Goal

Merge TA features, ticker-specific sentiment, and macro sentiment into a single matrix.
Macro features broadcast to **every ticker row** by date — one macro reading per day,
shared across all 30 stocks.

### Output Format

```python
# X shape: (n_trading_days, n_features)  — approximately 32 features total
# y shape: (n_trading_days,)
# Saved as: data/processed/feature_matrix/{symbol}_X.parquet
#           data/processed/feature_matrix/{symbol}_y.parquet

X.columns = [
    # ── Technical Analysis (12 features) ────────────────────────────────
    "rsi_14", "rsi_ob", "rsi_os",
    "macd_line", "macd_signal", "macd_cross",
    "bb_width", "bb_position",
    "obv", "volume_ratio",
    "ret_1d", "ret_5d",
    # ── Ticker-Specific Sentiment (6 features) ───────────────────────────
    "sentiment_mean", "sentiment_min", "sentiment_max",
    "article_count", "negative_ratio", "positive_ratio",
    # ── Macro Sentiment (14 features) ───────────────────────────────────
    "macro_sentiment_mean", "macro_sentiment_std", "macro_article_count",
    "fed_sentiment_mean",   "fed_article_count",
    "geo_sentiment_mean",   "geo_article_count",
    "trade_sentiment_mean", "trade_article_count",
    "dom_sentiment_mean",   "dom_article_count",
    # commodity and currency can be added following same pattern
]
```

### Expected Output (sample)

```
X shape: (987, 32)
y shape: (987,)
y distribution:  1 (UP)=0.534   0 (DOWN)=0.466

Feature group summary:
  TA features (12):              non-null: 987/987
  Ticker sentiment (6):          non-null: 987/987  (NaN filled to 0.0)
  Macro sentiment (14):          non-null: 987/987  (NaN filled to 0.0)

Days with zero macro articles:   12/987  ← check; >5% suggests scraping issue
Days with FED articles (fed_n>0): 31/987 ← ~8 FOMC meetings/year × 4 years ✓
```

### Steps

**4.1 Left join — TA + ticker sentiment**: unchanged from v2.

**4.2 Broadcast join — macro sentiment to all ticker rows**

Macro sentiment is indexed by `date` only. Every ticker on the same date gets the
same macro features. This is a broadcast join:

```python
# ta_features: indexed by date
# ticker_sentiment: indexed by (ticker, date)
# macro_sentiment: indexed by date

# Step 1: Join TA + ticker sentiment (per ticker, per date)
combined = ta_features.join(ticker_sentiment, how="left")

# Step 2: Broadcast macro sentiment to all ticker rows by date
# combined.index is date; macro_sentiment.index is date — direct join works
combined = combined.join(macro_sentiment, how="left")

# At this point, every ticker row on 2024-03-15 has the same macro features
# (same fed_sentiment_mean, same geo_sentiment_mean, etc.)
```

**4.3 Fill NaN columns**

```python
ticker_score_cols = ["sentiment_mean", "sentiment_min", "sentiment_max",
                     "negative_ratio", "positive_ratio"]
macro_score_cols  = [c for c in combined.columns
                     if "sentiment" in c and c not in ticker_score_cols]
count_cols        = [c for c in combined.columns if "count" in c]

combined[ticker_score_cols] = combined[ticker_score_cols].fillna(0.0)
combined[macro_score_cols]  = combined[macro_score_cols].fillna(0.0)
combined[count_cols]        = combined[count_cols].fillna(0).astype("int64")
```

**4.4 Build prediction label**: unchanged from v2 — use `combined["close"]`, not a
separate DataFrame. Drop `close` before training.

**4.5 Drop NaN rows + check class balance**: unchanged from v2.

### Key risks

| Risk | Consequence | Mitigation |
|------|-------------|------------|
| Macro features joined before pre-market filter applied | Post-market macro news leaks into features | Pre-market filter applied in Stage 2B before aggregation — verify ordering |
| Macro broadcast join on wrong index level | All macro features become NaN | Verify `combined.index` is `date`; reset multi-index if needed before joining |
| `macro_sentiment_std` NaN on days with 1 article | NaN propagates to X | `fillna(0.0)` — document as "no disagreement" |

---

## Stage 5 — Prediction Model

### Ablation — updated for three feature groups

The ablation now tests three configurations to quantify the contribution of each feature
group independently:

```python
ta_cols          = ["rsi_14", "rsi_ob", "rsi_os", "macd_line", "macd_signal",
                    "macd_cross", "bb_width", "bb_position", "obv", "volume_ratio",
                    "ret_1d", "ret_5d"]
ticker_nlp_cols  = ["sentiment_mean", "sentiment_min", "sentiment_max",
                    "article_count", "negative_ratio", "positive_ratio"]
macro_nlp_cols   = ["macro_sentiment_mean", "macro_sentiment_std", "macro_article_count",
                    "fed_sentiment_mean", "fed_article_count",
                    "geo_sentiment_mean", "geo_article_count",
                    "trade_sentiment_mean", "trade_article_count",
                    "dom_sentiment_mean", "dom_article_count"]

configs = {
    "TA only":            X[ta_cols],
    "TA + Ticker NLP":    X[ta_cols + ticker_nlp_cols],
    "TA + Ticker + Macro":X[ta_cols + ticker_nlp_cols + macro_nlp_cols],
}

for name, X_config in configs.items():
    aucs = []
    for train_idx, test_idx in tscv.split(X_config):
        best_model.fit(X_config.iloc[train_idx], y.iloc[train_idx])
        aucs.append(roc_auc_score(y.iloc[test_idx],
                                  best_model.predict_proba(X_config.iloc[test_idx])[:, 1]))
    print(f"{name:30s}: ROC-AUC = {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
```

Expected output:
```
TA only                       : ROC-AUC = 0.531 ± 0.024
TA + Ticker NLP               : ROC-AUC = 0.543 ± 0.021
TA + Ticker + Macro           : ROC-AUC = 0.558 ± 0.019
```

> If Macro adds less than 0.005 ROC-AUC over Ticker NLP alone, your macro news
> is not capturing a signal the model can use — likely because macro events are
> already priced in by the time your pre-market filter runs. This is a valid and
> publishable finding. Do not fabricate significance.

All other steps in Stage 5 are unchanged from v2.

---

## Quick Reference — Leakage Prevention Checklist

| Check | Rule | Failure Mode |
|---|---|---|
| News timestamp timezone | Always convert to VNT (`UTC+7`) before filtering | Post-market articles included |
| Pre-market filter | `published_at.astimezone(VNT).hour < 9` | Wrong with `.dt.hour` sans tz |
| Macro pre-market filter | Applied in Stage 2B **before** aggregation | Post-market macro news in features |
| NaN fill — ticker sentiment | `fillna(0.0)` on score cols; `article_count` stays `0` | `ffill()` carries stale news forward |
| NaN fill — macro sentiment | `fillna(0.0)` on all macro score cols | Silent NaN propagation to model |
| Label construction | From `combined["close"]`, not separate `df` | Index misalignment corrupts labels |
| Closing price in X | Drop `close` before training | Direct look-ahead |
| Cross-validation | `TimeSeriesSplit` only | K-Fold shuffles future into past |
| Rolling indicator NaNs | `dropna()` — never fill TA NaNs | Fabricated warmup-period data |
| StandardScaler | Fit inside `Pipeline` per fold | Scaler sees test set stats |
| Relevance filter | Applied **before** sentiment scoring | Entertainment corrupts macro sentiment |
| Ablation | TA → TA+Ticker → TA+Ticker+Macro | No way to attribute performance gains |
| Performance sanity | Accuracy >60% or AUC >0.65 → audit | Good results = suspect, not celebration |

---

## Dependencies

```
# requirements.txt
requests>=2.31.0
urllib3>=2.0.0
beautifulsoup4>=4.12.0
lxml>=5.0.0
feedparser>=6.0.11         # RSS feed parsing (NEW)
python-dateutil>=2.9.0
pandas>=2.2.0
pyarrow>=16.0.0
transformers>=4.40.0
torch>=2.2.0
underthesea>=6.8.0
deep-translator>=1.11.4    # For Option A (translate → FinBERT)
xgboost>=2.0.0
scikit-learn>=1.4.0
pandas-ta>=0.3.14b0
vnstock>=0.3.0             # v3 API
```