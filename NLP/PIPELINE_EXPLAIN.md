# NLP Pipeline Explain

This file explains the current Stage-2 NLP pipeline at a process level.

The NLP stage converts raw Vietnamese financial news from the scraper into structured
features for the stock prediction pipeline.

## High-Level Purpose

Input:

- raw article data from Stage 1 scraper
- article-to-ticker mappings from Stage 1 scraper

Output:

- article-level sentiment and topic data
- ticker-level daily sentiment features
- optional topic-level daily sentiment features

These outputs are used by Stage 4 Feature Matrix and then Stage 5 Prediction.

## Entry Point

Main command from the project root:

```bash
python NLP/src/run_pipeline.py --enable-topics-gpt
```

Main Python runner:

```text
NLP/src/nlp/run_pipeline.py
```

Thin terminal wrapper:

```text
NLP/src/run_pipeline.py
```

## Step-by-Step Flow

### 1. Load Article Data

Code:

```text
NLP/src/nlp/load_data.py
```

Reads:

```text
data/output/articles/**/*.parquet
```

This contains the article-level scraper output, such as title, text, source, publish time,
language, and article ID.

### 2. Load Article-Ticker Mapping

Code:

```text
NLP/src/nlp/load_data.py
```

Reads:

```text
data/output/article_tickers/**/*.parquet
```

This connects each article to one or more related stock tickers.

### 3. Join Articles With Tickers

Code:

```text
NLP/src/nlp/load_data.py
```

The pipeline joins article records and ticker mappings by `article_id`.

After this step, each article has its article content plus `related_tickers`.

### 4. Preprocess Vietnamese Text

Code:

```text
NLP/src/nlp/preprocess.py
```

This step cleans and standardizes text for later NLP tasks.

It creates model-specific text columns:

- `text_for_sentiment`
- `text_for_keywords_topics`
- `text_for_topic_modeling`

It also normalizes dates and article metadata.

### 5. Run PhoBERT Sentiment

Code:

```text
NLP/src/nlp/sentiment_model.py
NLP/src/nlp/article_pipeline.py
```

The sentiment model is:

```text
wonrax/phobert-base-vietnamese-sentiment
```

The model predicts:

- `label`: `positive`, `neutral`, or `negative`
- `score`: numeric sentiment score
- `signal`: directional sentiment signal
- `confidence`: model confidence

If CUDA PyTorch is installed and `PHOBERT_DEVICE = "cuda"`, PhoBERT runs on GPU.

### 6. Add Article Weights

Code:

```text
NLP/src/nlp/weights.py
NLP/src/nlp/source_weights.py
```

The pipeline computes a final article weight:

```text
weight = confidence * recency_decay * source_credibility
```

Current historical batch runs use:

```text
RECENCY_DECAY_TAU_DAYS = inf
```

So old articles are not down-weighted by age during historical feature building.

### 7. Extract Keywords

Code:

```text
NLP/src/nlp/keywords.py
```

The current keyword extractor is a lightweight heuristic extractor. It creates keyword
candidates from cleaned Vietnamese text, filters noise, and preserves ticker symbols.

Output column:

```text
keywords
```

### 8. Save Checkpoint

Output:

```text
data/nlp/checkpoint_articles_scored.parquet
```

This checkpoint is saved after sentiment, weights, and keywords.

Reason:

PhoBERT can take a long time on the full dataset. The checkpoint lets future runs skip
the expensive sentiment step when `--force` is not used.

### 9. Optional LLM Topic Classification

Code:

```text
NLP/src/nlp/llm_topics.py
```

Enabled with OpenAI:

```bash
python NLP/src/run_pipeline.py --enable-topics-gpt
```

Enabled with Gemini:

```bash
python NLP/src/run_pipeline.py --enable-topics-gemini
```

The old BERTopic step has been removed from the active pipeline. The current topic step
uses an LLM to classify each Vietnamese article into one fixed financial topic label.

Topic labels are configured in:

```text
NLP/src/nlp/config.py
```

Main output columns:

- `topic_id`
- `topic`
- `topic_keywords`
- `topic_label_readable`

Topic API results are cached in:

```text
data/nlp/llm_topic_cache.jsonl
```

This prevents repeated API calls for articles that were already classified.

### 10. Aggregate Ticker-Level Features

Code:

```text
NLP/src/nlp/aggregate.py
```

Output:

```text
data/nlp/ticker_daily.parquet
```

This table aggregates article sentiment by:

```text
ticker + date
```

It is the main NLP feature table used downstream.

Typical features:

- `article_count`
- `sentiment_mean`
- `sentiment_min`
- `sentiment_max`
- `negative_ratio`
- `neutral_ratio`
- `positive_ratio`
- `weighted_sentiment`

### 11. Optional Topic-Level Aggregation

Code:

```text
NLP/src/nlp/aggregate.py
```

Output:

```text
data/nlp/topic_daily.parquet
```

This table exists only when topic classification is enabled.

It aggregates sentiment by:

```text
topic + date
```

This can be used for broader market theme features.

### 12. Save Final Article Output

Output:

```text
data/nlp/articles_nlp.parquet
```

This is the full article-level NLP table. It is useful for debugging, evaluation, and
manual inspection.

## Runtime Modes

### Full GPT NLP

```bash
python NLP/src/run_pipeline.py --enable-topics-gpt
```

### Full Gemini NLP

```bash
python NLP/src/run_pipeline.py --enable-topics-gemini
```

### Full NLP Without Topics

```bash
python NLP/src/run_pipeline.py
```

### Sample Test

```bash
python NLP/src/run_pipeline.py --limit 100 --enable-topics-gpt
```

### Rebuild From Scratch

```bash
python NLP/src/run_pipeline.py --enable-topics-gpt --force
```

Use `--force` carefully because it reruns expensive parts of the pipeline.

## Resume Behavior

If a full run stops during topic classification, rerun:

```bash
python NLP/src/run_pipeline.py --enable-topics-gpt
```

Do not add `--force`.

The pipeline can reuse:

- `data/nlp/checkpoint_articles_scored.parquet`
- `data/nlp/llm_topic_cache.jsonl`

This means it should skip completed PhoBERT sentiment work and avoid repeating cached
topic API calls.

## Where to Modify Things

| Goal | File |
|------|------|
| Change input/output paths | `NLP/src/nlp/config.py` |
| Change PhoBERT device or batch size | `NLP/src/nlp/config.py` |
| Improve text cleaning | `NLP/src/nlp/preprocess.py` |
| Improve sentiment handling | `NLP/src/nlp/sentiment_model.py` |
| Improve keyword extraction | `NLP/src/nlp/keywords.py` |
| Change GPT/Gemini topic labels | `NLP/src/nlp/config.py` |
| Change topic prompt/API logic | `NLP/src/nlp/llm_topics.py` |
| Change ticker/topic aggregation | `NLP/src/nlp/aggregate.py` |

## Current Topic Design

The pipeline uses fixed topic labels instead of unsupervised BERTopic.

Reason:

- The project data is Vietnamese.
- BERTopic was more suitable for the earlier English-news assumption.
- GPT/Gemini can classify Vietnamese financial articles directly into a controlled
  taxonomy.

This makes downstream features more stable because topic IDs and topic names are fixed
instead of being regenerated by a clustering model.
