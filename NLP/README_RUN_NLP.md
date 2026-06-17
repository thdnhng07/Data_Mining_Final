# Run NLP Pipeline

This document explains how to run the current Stage-2 Vietnamese NLP pipeline.

Run commands from the project root:

```bash
cd "/c/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Course-related Project 1/CRP/Data_Mining_Final"
source .comp4040_proj/Scripts/activate
```

If your virtual environment is already active, you only need to run the Python commands below.

## Full NLP Run

### Full run with OpenAI GPT topics

```bash
python NLP/src/run_pipeline.py --enable-topics-gpt
```

This is the recommended full NLP command when you want:

- PhoBERT sentiment
- keyword extraction
- article-level weights
- GPT topic classification
- ticker-level daily output
- topic-level daily output

`--enable-topics` is kept as a backwards-compatible alias for `--enable-topics-gpt`.

### Full run without topic classification

```bash
python NLP/src/run_pipeline.py
```

This skips GPT/Gemini topics and only produces article-level NLP plus ticker-level
sentiment features.

### Full run with Gemini topics

```bash
python NLP/src/run_pipeline.py --enable-topics-gemini
```

Use this only when you want topic classification from Gemini instead of OpenAI.

## API Keys

Topic classification is optional. If you enable GPT or Gemini topics, create this file:

```text
Data_Mining_Final/.env
```

Add the key for the provider you want to use:

```text
OPENAI_API_KEY=your_openai_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
```

Only `OPENAI_API_KEY` is required for `--enable-topics-gpt`.
Only `GEMINI_API_KEY` is required for `--enable-topics-gemini`.

The `.env` file is ignored by Git, so API keys should not be committed.

## Inputs

The NLP pipeline reads scraper outputs from:

| Path | Required | Meaning |
|------|----------|---------|
| `data/output/articles/**/*.parquet` | Yes | Article records from Stage 1 scraper. |
| `data/output/article_tickers/**/*.parquet` | Yes | Mapping between articles and related VN30 tickers. |
| `Data_Mining_Final/.env` | Only for topics | API keys for OpenAI or Gemini topic classification. |

The article input is expected to contain article text, title, source, publish time,
language, and article identifiers. The article-ticker input connects each article to
one or more stock tickers.

## Outputs

The NLP pipeline writes outputs to:

| Path | Created When | Meaning |
|------|--------------|---------|
| `data/nlp/checkpoint_articles_scored.parquet` | Always | Intermediate checkpoint after sentiment, weights, and keywords. |
| `data/nlp/articles_nlp.parquet` | Always | Article-level NLP table. |
| `data/nlp/ticker_daily.parquet` | Always | Daily ticker-level sentiment features. |
| `data/nlp/topic_daily.parquet` | Only with topics | Daily topic-level sentiment features. |
| `data/nlp/llm_topic_cache.jsonl` | Only with topics | Cache for GPT/Gemini topic calls. |

### `articles_nlp.parquet`

Main article-level output. Important columns include:

- `article_id`
- `title`
- `source`
- `publish_time`
- `date`
- `language`
- `related_tickers`
- `score`
- `label`
- `signal`
- `confidence`
- `source_credibility`
- `recency_decay`
- `weight`
- `keywords`
- `topic_id`
- `topic`
- `topic_keywords`
- `topic_label_readable`

Topic columns are present when topic classification is enabled.

### `ticker_daily.parquet`

Main downstream NLP feature table for the feature matrix. Important columns include:

- `ticker`
- `date`
- `article_count`
- `sentiment_mean`
- `sentiment_min`
- `sentiment_max`
- `negative_ratio`
- `neutral_ratio`
- `positive_ratio`
- `weighted_sentiment`

### `topic_daily.parquet`

Optional topic-level feature table. It is created only when using:

```bash
--enable-topics-gpt
```

or:

```bash
--enable-topics-gemini
```

Important columns include:

- `topic_id`
- `topic`
- `topic_label_readable`
- `date`
- `article_count`
- `sentiment_mean`
- `weighted_sentiment`

## Resume and Rebuild

Normal rerun:

```bash
python NLP/src/run_pipeline.py --enable-topics-gpt
```

This reuses:

- `data/nlp/checkpoint_articles_scored.parquet`
- `data/nlp/llm_topic_cache.jsonl`

Use this when a previous run stopped during GPT/Gemini topic classification.

Full rebuild:

```bash
python NLP/src/run_pipeline.py --enable-topics-gpt --force
```

Use `--force` only when you intentionally want to rerun preprocessing, PhoBERT sentiment,
weights, keywords, and topics from scratch. It is slower because it does not reuse the
checkpoint.

## Debug Runs

Fast run without topics:

```bash
python NLP/src/run_pipeline.py --limit 100
```

Fast run with GPT topics:

```bash
python NLP/src/run_pipeline.py --limit 100 --enable-topics-gpt
```

Fast run with Gemini topics:

```bash
python NLP/src/run_pipeline.py --limit 100 --enable-topics-gemini
```

Use `--limit` to check schema, logs, and topic quality before running the full dataset.

## What the Pipeline Does

The Stage-2 NLP flow is:

1. Load article parquet files from `data/output/articles`.
2. Load article-ticker parquet files from `data/output/article_tickers`.
3. Join articles with ticker mappings by `article_id`.
4. Preprocess Vietnamese text and create model-specific text columns.
5. Run PhoBERT sentiment inference.
6. Add article-level credibility and confidence weights.
7. Extract lightweight Vietnamese keywords.
8. Optionally classify topics with OpenAI GPT or Gemini.
9. Aggregate article sentiment into daily ticker features.
10. Optionally aggregate topic sentiment into daily topic features.
11. Save parquet outputs under `data/nlp`.

## Notes

- PhoBERT uses GPU when `PHOBERT_DEVICE = "cuda"` and CUDA-enabled PyTorch is installed.
- Topic classification is usually the slowest part because uncached articles require API calls.
- GPT/Gemini topic progress is printed every 50 articles to avoid flooding the terminal.
- If the API quota is exhausted or rate-limited, stop the run and resume later without `--force`.
