# NLP Pipeline Files

This document maps the current Stage-2 Vietnamese NLP pipeline to the main source files
under `NLP/src/nlp`.

For run commands, inputs, and outputs, see `NLP/README_RUN_NLP.md`.
For the full process explanation, see `NLP/PIPELINE_EXPLAIN.md`.

## Current Pipeline Flow

1. Load article parquet files from `data/output/articles`.
2. Load article-ticker parquet files from `data/output/article_tickers`.
3. Join articles with ticker mappings by `article_id`.
4. Preprocess Vietnamese text.
5. Run PhoBERT sentiment.
6. Add article-level weights.
7. Extract keywords.
8. Optionally run OpenAI GPT or Gemini topic classification.
9. Aggregate ticker-level daily sentiment.
10. Optionally aggregate topic-level daily sentiment.
11. Save parquet outputs into `data/nlp`.

## Main Files

### `config.py`

Central configuration file.

Defines:

- input directories
- output directories
- PhoBERT model settings
- keyword settings
- GPT/Gemini topic settings
- topic labels
- topic cache path

Common edits:

- change `PHOBERT_DEVICE`
- change `PHOBERT_BATCH_SIZE`
- change GPT/Gemini model names
- change `GPT_TOPIC_LABELS`
- change `LLM_TOPIC_REQUEST_DELAY_SECONDS`

### `load_data.py`

Loads and joins Stage-1 scraper outputs.

Main responsibilities:

- load `data/output/articles/**/*.parquet`
- load `data/output/article_tickers/**/*.parquet`
- join article records with ticker mappings
- print dataset summaries

### `schema.py`

Schema normalization helpers.

Main responsibilities:

- normalize old/new column aliases
- normalize ticker lists
- keep the pipeline tolerant of scraper schema changes

### `preprocess.py`

Vietnamese text cleaning and preprocessing.

Main responsibilities:

- collapse duplicate columns from scraper joins
- normalize language handling
- clean article title and body text
- parse `publish_time`
- create `date`
- create model-specific text columns:
  - `text_for_sentiment`
  - `text_for_keywords_topics`
  - `text_for_topic_modeling`

If sentiment, keyword, or topic quality looks poor, inspect this file first.

### `sentiment_model.py`

Sentiment model backends.

Main responsibilities:

- implement `PhoBertSentimentClassifier`
- keep `DummySentimentClassifier` for fallback/debugging
- chunk long article text
- run batched PhoBERT inference
- map model output to:
  - `score`
  - `label`
  - `signal`
  - `confidence`

Current model:

```text
wonrax/phobert-base-vietnamese-sentiment
```

### `article_pipeline.py`

Applies article-level sentiment scoring.

Main responsibilities:

- call the selected sentiment classifier
- use batched prediction when available
- append sentiment columns to the article DataFrame

### `source_weights.py`

Source credibility lookup table.

Main responsibility:

- define per-source credibility multipliers

### `weights.py`

Computes article-level weights.

Formula:

```text
weight = confidence * recency_decay * source_credibility
```

Main responsibilities:

- add `source_credibility`
- add `recency_decay`
- add final `weight`

### `keywords.py`

Lightweight keyword extraction.

Main responsibilities:

- tokenize cleaned Vietnamese text
- create n-gram candidates
- filter obvious noise
- preserve ticker symbols
- output `keywords`

This extractor is heuristic and does not require a separate embedding model.

### `llm_topics.py`

OpenAI GPT and Google Gemini topic classification layer.

Main responsibilities:

- load `OPENAI_API_KEY` or `GEMINI_API_KEY` from `.env` or environment variables
- classify Vietnamese financial articles into a fixed topic taxonomy
- cache per-article topic results
- assign:
  - `topic_id`
  - `topic`
  - `topic_keywords`
  - `topic_label_readable`

Cache output:

```text
data/nlp/llm_topic_cache.jsonl
```

The old BERTopic runtime path has been removed from the active pipeline.

### `aggregate.py`

Builds aggregated NLP features.

Main functions:

- `build_ticker_sentiment(df)`
- `build_topic_daily(df)`

Outputs:

- `data/nlp/ticker_daily.parquet`
- `data/nlp/topic_daily.parquet` when topics are enabled

### `run_pipeline.py`

Main Stage-2 NLP runner.

Path:

```text
NLP/src/nlp/run_pipeline.py
```

Main responsibilities:

- orchestrate the whole NLP pipeline
- support `--limit`
- support `--force`
- support `--enable-topics-gpt`
- support `--enable-topics-gemini`
- save final parquet outputs

### `src/run_pipeline.py`

Thin terminal wrapper.

Path:

```text
NLP/src/run_pipeline.py
```

Use this file from the terminal:

```bash
python NLP/src/run_pipeline.py --enable-topics-gpt
```

## Supporting Scripts

### `test_stage2_pipeline.py`

Debug script for older Stage-2 validation. The main supported runner is now:

```text
NLP/src/run_pipeline.py
```

### `test.py`

Legacy test script for an older raw-news path.

## Current Outputs

The active pipeline writes:

- `data/nlp/checkpoint_articles_scored.parquet`
- `data/nlp/articles_nlp.parquet`
- `data/nlp/ticker_daily.parquet`
- `data/nlp/topic_daily.parquet` when topics are enabled
- `data/nlp/llm_topic_cache.jsonl` when topics are enabled

## Practical Guidance

If you need to improve:

- sentiment quality: start with `sentiment_model.py`
- keyword quality: start with `preprocess.py` and `keywords.py`
- topic quality: start with `preprocess.py`, `llm_topics.py`, and `config.py`
- output feature quality: start with `aggregate.py`
- run behavior: start with `run_pipeline.py`
