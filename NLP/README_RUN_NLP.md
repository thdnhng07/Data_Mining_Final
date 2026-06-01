# Run NLP Pipeline

This document explains how to run the current Vietnamese NLP pipeline.

## Current input

The Stage-2 pipeline expects scraper outputs in:

- [data/output/articles](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/data/output/articles>)
- [data/output/article_tickers](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/data/output/article_tickers>)

## Current output

The pipeline writes to:

- [articles_nlp.parquet](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/data/output/nlp/articles_nlp.parquet>)
- [ticker_daily.parquet](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/data/output/nlp/ticker_daily.parquet>)
- [topic_daily.parquet](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/data/output/nlp/topic_daily.parquet>)

## Run location

Run commands from the [NLP](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/NLP>) folder.

## Main run command

### Run without BERTopic

```bash
../.comp4040_proj/Scripts/python.exe src/run_pipeline.py
```

This runs the full article sentiment + keyword + ticker aggregation pipeline.

### Run with BERTopic enabled

```bash
../.comp4040_proj/Scripts/python.exe src/run_pipeline.py --enable-topics
```

This adds topic modeling and saves `topic_daily.parquet`.

## Recommended debug commands

### Fast sample run without BERTopic

```bash
../.comp4040_proj/Scripts/python.exe src/run_pipeline.py --limit 100
```

### Fast sample run with BERTopic

```bash
../.comp4040_proj/Scripts/python.exe src/run_pipeline.py --limit 100 --enable-topics
```

### Medium sample run with BERTopic

```bash
../.comp4040_proj/Scripts/python.exe src/run_pipeline.py --limit 300 --enable-topics
```

## When to use which mode

Use `--limit` when:
- debugging
- checking output schema
- validating BERTopic quality
- avoiding long full-dataset runs

Run without `--limit` when:
- you want the full dataset
- the sample run already looks stable

## What the pipeline does

The current pipeline performs:

1. load Stage-2 articles
2. load Stage-2 article tickers
3. join by `article_id`
4. preprocess Vietnamese text
5. run PhoBERT sentiment
6. compute article-level weights
7. extract keywords
8. optionally run BERTopic
9. aggregate ticker-level features
10. optionally aggregate topic-level features
11. save parquet outputs

## Output meaning

### `articles_nlp.parquet`
Article-level enriched NLP output.

Important columns:
- `article_id`
- `title`
- `source`
- `date`
- `related_tickers`
- `score`
- `label`
- `signal`
- `confidence`
- `weight`
- `keywords`
- `topic_id`
- `topic`
- `topic_keywords`
- `topic_label_readable`

### `ticker_daily.parquet`
Main ticker-level feature table for downstream modeling.

Important columns:
- `ticker`
- `date`
- `sentiment_mean`
- `sentiment_min`
- `sentiment_max`
- `article_count`
- `negative_ratio`
- `positive_ratio`
- `weighted_sentiment`

### `topic_daily.parquet`
Topic-level aggregate table from BERTopic.

Important columns:
- `topic_id`
- `topic`
- `topic_label_readable`
- `topic_keywords`
- `date`
- `article_count`
- `sentiment_mean`
- `weighted_sentiment`

## BERTopic notes

BERTopic is optional and heavier than the rest of the pipeline.

Use BERTopic when you want:
- theme-level analysis
- narrative grouping
- topic-level daily sentiment features

Current readable labels such as `banking_finance` or `real_estate` are heuristic labels built on top of BERTopic cluster words.

## Common issues

### 1. Missing Stage-2 inputs
If `data/output/articles` or `data/output/article_tickers` is missing, the pipeline cannot run.

### 2. BERTopic dependency errors
If BERTopic packages are missing, install:

```bash
../.comp4040_proj/Scripts/pip.exe install bertopic sentence-transformers umap-learn hdbscan
```

### 3. Slow full runs
Full runs can take a long time because:
- PhoBERT runs on CPU
- articles are long
- BERTopic computes embeddings and clustering

Start with `--limit 100` or `--limit 300`.

### 4. Topic labels look noisy
This is usually improved by:
- better preprocessing
- larger sample size
- BERTopic parameter tuning
- readable label heuristics

## Recommended workflow

1. run `--limit 100`
2. check article, ticker, and topic summaries
3. run `--limit 300`
4. if output still looks good, run full mode

## Teammate handoff

For feature matrix work:

- use [ticker_daily.parquet](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/data/output/nlp/ticker_daily.parquet>) as the main NLP feature table
- use [topic_daily.parquet](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/data/output/nlp/topic_daily.parquet>) as an optional extended feature table
- use [articles_nlp.parquet](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/data/output/nlp/articles_nlp.parquet>) when article-level inspection is needed
