# NLP Stage — Design Document

## Context
Stage 2 of the VN30 prediction pipeline. Consumes the scraper output in `data/output/articles/` (+ `data/output/article_tickers/`) and produces per-article sentiment, keywords, topics, and a composite weight, plus aggregate tables consumed by Stage 4 (feature matrix). **v1 scope: Vietnamese articles only.** English articles (Reuters/AP) are flagged with `language == "en"` and skipped; v2 will add English via FinBERT.

## 1. NLP Pipeline Structure

The stage runs as a sequential pipeline per batch of articles.

### 1.1 NLP overview
1. **Load & filter** — read parquet partitions; drop non-Vietnamese, empty content, duplicates by `article_id`.
2. **Preprocess** — HTML strip, Unicode NFC normalization, lowercase, Vietnamese word segmentation (`underthesea` or `pyvi`), Vietnamese stopword removal. Ticker symbols preserved.
3. **Sentiment analysis** — PhoBERT 3-class classifier (§1.2).
4. **Keyword extraction** — lightweight Vietnamese keyword heuristics (§1.4).
5. **Topic extraction** — GPT topic classification over Vietnamese financial labels (§1.5).
6. **Trend analysis** — rolling counts and sentiment per (ticker, day) and (topic, day) (§1.3).
7. **Weight assignment** — composite per-article weight (§1.6).
8. **Write outputs** — per-article parquet + aggregate tables (§3).

### 1.2 Sentiment analysis
- Input text: `title + short_description + content` (first ~256 tokens to fit PhoBERT context).
- Model: PhoBERT fine-tuned for Vietnamese financial sentiment (candidate: `wonrax/phobert-base-vietnamese-sentiment`, or fine-tune `vinai/phobert-base-v2` on a labeled subset).
- Output per article: `signal ∈ {Positive, Neutral, Negative}` and `confidence ∈ [0, 1]` (softmax max).
- Long articles split into 256-token chunks; chunk sentiments aggregated by confidence-weighted average.

### 1.3 Trend analysis
- **Ticker-daily**: `(ticker, date) → article_count, sentiment_mean, weighted_sentiment, positive_ratio, negative_ratio`.
- **Topic-daily**: `(topic, date) → article_count, sentiment_mean`.
- **Momentum features**: 3-day and 7-day rolling deltas of sentiment and volume z-score, to surface surges.
- Saved as auxiliary aggregate parquet tables (§3) alongside the per-article output.

### 1.4 Keyword extraction
- Lightweight n-gram keyword extraction over cleaned Vietnamese text; n-gram range 1–3.
- Output: top 5–10 keywords per article (`list[str]`).
- Vietnamese stopwords removed before extraction; ticker symbols always retained.
- YAKE / TF-IDF kept as a lightweight fallback for low-resource batches.

### 1.5 Topic extraction
- GPT classifies each Vietnamese article into exactly one fixed financial topic label.
- The topic taxonomy is kept in `NLP/src/nlp/config.py` as `GPT_TOPIC_LABELS`.
- Results are cached by `article_id` so reruns do not call the API again for already-classified articles.
- Topic labels are written to the downstream columns: `topic_id`, `topic`, `topic_keywords`, `topic_label_readable`.

### 1.6 Weight (composite)
```
weight = confidence × recency_decay × source_credibility
```
- **confidence** — softmax max from sentiment model, `[0, 1]`.
- **recency_decay** — `exp(-Δdays / τ)` with `τ = 3` days. Newer articles count more for next-day prediction.
- **source_credibility** — static multiplier per source in `[0.5, 1.2]`. Example: VnEconomy / Vietstock = 1.2, CafeF / CafeBiz = 1.0, lower-tier blogs = 0.5. Maintained in `NLP/src/nlp/source_weights.py`.
- Consumed by Stage 4 when aggregating per-article sentiment up to (ticker, day).

## 2. EDA

EDA is the first concrete deliverable in the NLP folder — before training or tuning anything, we measure what the scraper has actually produced.

### 2.1 Checklist
- **Volume** — articles per source per day; gaps and spikes.
- **Ticker coverage** — articles per VN30 ticker; skew and tail.
- **Length distributions** — char and token counts for `content` / `markdown_content`; outliers.
- **Missing fields** — null rate for `title`, `publish_time`, `author`, `category`, `tags`, `content`.
- **Language split** — Vietnamese vs English (confirm v1 scope holds; quantify what v1 drops).
- **Duplicates** — exact by `article_id`, near-duplicates by normalized title hash.
- **Time-of-day patterns** — hourly publish distribution per source.
- **Macro vs ticker** — counts by `is_macro` and `has_tickers`.
- **Category / tag frequency** — top categories and tags.
- **Crawl method split** — `crawl_method == 'rss'` vs `'sitemap'`, and any coverage difference.
- **Sentiment baseline** — class balance of an initial sentiment pass on a 1k-article sample (sanity check before scaling).

### 2.2 Code sketches (pandas / pyarrow)
```python
import pyarrow.dataset as ds
import pandas as pd

articles = (
    ds.dataset("data/output/articles", partitioning="hive")
      .to_table()
      .to_pandas()
)
tickers = (
    ds.dataset("data/output/article_tickers", partitioning="hive")
      .to_table()
      .to_pandas()
)

# Volume by source/day
vol = articles.groupby(["source", articles.publish_time.dt.date]).size()

# Ticker coverage
coverage = tickers["ticker"].value_counts()

# Length distribution
articles["char_len"] = articles["content"].fillna("").str.len()
print(articles["char_len"].describe())

# Missing fields
print(articles.isna().mean().sort_values(ascending=False))

# Duplicates
dup_id    = articles.duplicated(subset=["article_id"]).sum()
dup_title = articles["title"].str.lower().str.strip().duplicated().sum()

# Time-of-day per source
articles["hour"] = articles.publish_time.dt.hour
hod = articles.groupby(["source", "hour"]).size().unstack(fill_value=0)

# Macro vs ticker share
share = articles[["is_macro", "has_tickers"]].mean()
```

### 2.3 Visualizations
All figures saved under `NLP/eda/figures/` as PNG.
- Daily article count per source — line chart.
- Article length — histogram (char and token).
- Top 30 tickers by mention count — bar chart.
- Source × hour-of-day publish density — heatmap.
- Source × week (or month) volume — heatmap.
- Macro vs ticker share — stacked bar.
- Top 20 categories / tags — bar chart.
- Sentiment class balance on EDA sample — bar chart.

## 3. Expected Output

### 3.1 Per-article table
Written to `data/nlp/articles_nlp.parquet`.

| Column | Type | Description |
|---|---|---|
| `article_id` | string | sha256 hash — joins to Stage 1 `articles.article_id` |
| `title` | string | Article title / topic line (denormalized from Stage 1) |
| `topic` | string | GPT topic label (e.g., `interest_rate_fx`, `real_estate`) |
| `keywords` | list[string] | Top lightweight keyword candidates from the cleaned article text |
| `signal` | string | `Positive` \| `Neutral` \| `Negative` |
| `confidence` | float | Sentiment model softmax max, `[0, 1]` |
| `weight` | float | `confidence × recency_decay × source_credibility` |
| `source` | string | Crawl source (e.g., `cafef`, `vnexpress`, `vneconomy`) |
| `related_tickers` | list[string] | VN30 tickers from `article_tickers` join |
| `publish_time` | timestamp | Asia/Ho_Chi_Minh timezone |
| `language` | string | `vi` (v1 only writes Vietnamese) |
| `summary` | string | Optional: 1–2 sentence extractive summary |
| `model_version` | string | Sentiment + topic model tags, for reproducibility |

### 3.2 Aggregate tables (for Stage 4)
- `data/nlp/ticker_daily.parquet` - `(ticker, date) -> article_count, sentiment_mean, weighted_sentiment, positive_ratio, negative_ratio`.
- `data/nlp/topic_daily.parquet` - `(topic, date) -> article_count, sentiment_mean`. This file is created when GPT/Gemini topic classification is enabled.

## 4. Current Runtime Files
- `NLP/src/run_pipeline.py` - terminal entry point.
- `NLP/src/nlp/run_pipeline.py` - pipeline orchestrator: load -> preprocess -> sentiment -> weights -> keywords -> topics -> aggregate -> write.
- `NLP/src/nlp/preprocess.py` - Vietnamese cleaning and text-column preparation.
- `NLP/src/nlp/sentiment_model.py` - PhoBERT inference wrapper with batching and chunking.
- `NLP/src/nlp/keywords.py` - lightweight keyword extraction.
- `NLP/src/nlp/llm_topics.py` - GPT/Gemini topic classification and cache.
- `NLP/src/nlp/weights.py` - composite weight calculator.
- `NLP/src/nlp/source_weights.py` - per-source credibility table.
- `NLP/src/nlp/aggregate.py` - ticker-level and topic-level daily aggregation.

## 5. Verification
- Run `python NLP/src/run_pipeline.py --limit 100 --enable-topics-gpt` on a 100-article sample; spot-check sentiment and topics by hand.
- Verify the output schema matches §3 via `pyarrow.parquet.ParquetFile(...).schema_arrow`.
- Confirm `weight ∈ [0, 1.2]` and no nulls in required columns.
- Run the EDA notebook end-to-end; verify all figures are generated under `NLP/eda/figures/`.
- Join `articles_nlp.parquet` ↔ `articles.parquet` on `article_id`; confirm 100% match for Vietnamese rows.
