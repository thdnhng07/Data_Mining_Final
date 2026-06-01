# NLP Pipeline Files

This document explains the main Python files in the current Vietnamese NLP pipeline under [NLP/src/nlp](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/NLP/src/nlp>).

## Current pipeline flow

The current Stage-2 flow is:

1. Load article parquet files from `data/output/articles`
2. Load article-ticker parquet files from `data/output/article_tickers`
3. Join articles with ticker mappings
4. Preprocess Vietnamese article text
5. Run PhoBERT sentiment
6. Add article-level weights
7. Extract keywords
8. Optionally run BERTopic
9. Aggregate ticker-level sentiment
10. Optionally aggregate topic-level sentiment
11. Save parquet outputs into `data/output/nlp`

## Main files

### [config.py](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/NLP/src/nlp/config.py>)
Central configuration file.

It defines:
- input directories
- output directories
- PhoBERT model settings
- keyword settings
- BERTopic settings

Change this file when you want to:
- switch models
- change batch size
- adjust BERTopic parameters
- change output locations

### [load_data.py](</C:/Users\HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/NLP/src/nlp/load_data.py>)
Loads and joins Stage-2 scraper outputs.

Main responsibilities:
- load article dataset
- load article_tickers dataset
- join by `article_id`
- print dataset summaries for debugging

### [schema.py](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/NLP/src/nlp/schema.py>)
Schema normalization helpers.

Main responsibilities:
- normalize aliases between old and new schemas
- normalize `related_tickers`

### [preprocess.py](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/NLP/src/nlp/preprocess.py>)
Text cleaning and Stage-2 preprocessing.

Main responsibilities:
- collapse duplicate columns from Stage-2 input
- normalize language handling
- clean and normalize article text
- create:
  - `text_for_sentiment`
  - `text_for_keywords_topics`
  - `text_for_topic_modeling`
- compute `token_count`
- parse `publish_time`
- create `date`

If BERTopic quality needs improvement, this is one of the first files to inspect.

### [sentiment_model.py](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/NLP/src/nlp/sentiment_model.py>)
Sentiment model backends.

Main responsibilities:
- keep the dummy classifier for fallback
- implement `PhoBertSentimentClassifier`
- chunk long texts
- batch inference
- map model output to:
  - `score`
  - `label`
  - `signal`
  - `confidence`

### [article_pipeline.py](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/NLP/src/nlp/article_pipeline.py>)
Applies article-level sentiment scoring.

Main responsibilities:
- call classifier on article texts
- support batched prediction when available
- append sentiment columns to article DataFrame

### [source_weights.py](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project\Data_Mining_Project/NLP/src/nlp/source_weights.py>)
Source credibility lookup table.

Main responsibilities:
- define per-source credibility multipliers

### [weights.py](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/NLP/src/nlp/weights.py>)
Computes article-level weights.

Main responsibilities:
- source credibility
- recency decay
- final `weight`

The current formula is:

`weight = confidence * recency_decay * source_credibility`

### [keywords.py](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/NLP/src/nlp/keywords.py>)
Lightweight keyword extraction.

Main responsibilities:
- tokenize cleaned article text
- create n-gram candidates
- filter obvious noise
- preserve ticker symbols
- output `keywords`

This is a heuristic extractor, not KeyBERT.

### [topics.py](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/NLP/src/nlp/topics.py>)
BERTopic integration layer.

Main responsibilities:
- check BERTopic dependencies
- build BERTopic model
- run embeddings + clustering
- reduce outliers
- assign:
  - `topic_id`
  - `topic`
  - `topic_keywords`
  - `topic_label_readable`

This file also contains the readable-label heuristic that maps BERTopic words into broader themes such as:
- `banking_finance`
- `real_estate`
- `business_consumer`
- `technology_ai`

### [aggregate.py](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/NLP/src/nlp/aggregate.py>)
Builds aggregated NLP features.

Main responsibilities:
- `build_ticker_sentiment(df)`
- `build_topic_daily(df)`

Outputs include:
- ticker-level sentiment features
- topic-level sentiment features
- weighted sentiment when `weight` is present

### [run_pipeline.py](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/NLP/src/nlp/run_pipeline.py>)
The main Stage-2 NLP runner.

Main responsibilities:
- orchestrate the whole pipeline
- support `--limit`
- support `--enable-topics`
- save article/ticker/topic parquet outputs

### [src/run_pipeline.py](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/NLP/src/run_pipeline.py>)
Thin wrapper entry point.

Use this file from the terminal when running the pipeline.

## Supporting scripts

### [test_stage2_pipeline.py](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/NLP/test_stage2_pipeline.py>)
Debug script for the Stage-2 pipeline.

Useful for:
- quick local validation
- checking intermediate summaries

### [test.py](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/NLP/test.py>)
Legacy test script for the older raw-news path.

## Current outputs

The pipeline currently writes:

- [articles_nlp.parquet](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/data/output/nlp/articles_nlp.parquet>)
- [ticker_daily.parquet](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/data/output/nlp/ticker_daily.parquet>)
- [topic_daily.parquet](</C:/Users/HieuTM/Documents/SOPHOMORE/SPING SEM (2026)/Data Mining/Git Final Project/Data_Mining_Project/data/output/nlp/topic_daily.parquet>)

## Practical guidance

If you need to improve:

- sentiment quality: start with `sentiment_model.py`
- keyword quality: start with `preprocess.py` and `keywords.py`
- topic quality: start with `preprocess.py`, `topics.py`, and `config.py`
- final feature outputs: start with `aggregate.py`
