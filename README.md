# Data_Mining_Project

A 5-stage pipeline that scrapes Vietnamese financial news, scores article sentiment with NLP,
computes technical-analysis indicators for the VN30 basket, builds a combined feature matrix,
and trains/evaluates a next-day price-direction (UP/DOWN) classifier.

| # | Stage | Entry point | Depends on |
|---|-------|-------------|------------|
| 1 | Scrape | `Web_Scrape/run_backfill.py` \| `run_incremental.py` | – |
| 2 | NLP (sentiment) | `NLP/src/run_pipeline.py` | 1 |
| 3 | Technical Analysis | `TA_pipeline/ta_pipeline.py` | – |
| 4 | Feature Matrix | `Feature_Matrix/feature_matrix.py` | 2, 3 |
| 5 | Predict | `Predict Pipeline/predict_pipeline.py` | 4 |

`run.py` orchestrates all five stages in dependency order (`1 -> 2`, `3` independent, `(2, 3) -> 4 -> 5`),
running each one as a subprocess from the project root with the active Python interpreter.

## Setup

### 1. Create an environment

```bash
python -m venv .comp4040_proj
source .comp4040_proj/bin/activate
```

or

```bash
conda create -n "comp4040_proj" python=3.13.5
conda activate comp4040_proj
```

**NOTE:** Make sure your environment is using Python 3.10 - 3.14.

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Install the vnstock CLI (required by Stage 1 scraper and Stage 3 TA pipeline)

This installs the sponsor-tier `vnstock_news` / `vnstock_ta` / `vnstock_data` packages,
which are not on public PyPI and are not covered by `requirements.txt`. Without them,
Stage 1 logs an `ImportError` per site and returns 0 articles, and Stage 3 cannot fetch
OHLCV data.

For macOS, copy and paste the commands below:

```bash
curl -o vnstock-cli-installer.run https://vnstocks.com/files/vnstock-cli-installer.run
chmod +x vnstock-cli-installer.run
./vnstock-cli-installer.run
```

For Windows, follow the instructions from
[vnstock installation for Windows](https://vnstocks.com/onboard-member/cai-dat-go-loi/cai-dat-phan-mem)
and copy the commands below:

```bash
pip install --extra-index-url https://vnstocks.com/api/simple vnstock_installer
vnstock-installer
```

If `vnstock-installer` doesn't work, use this command instead:

```bash
python -m vnstock_installer
```

## Running the pipeline

`run.py` runs the whole pipeline — or any subset — in the correct order, with the correct
working directory and paths, as a single command. A bare `python run.py` is **idempotent**:
every stage runs only if its output artifacts are missing.

### Quick start

```bash
# Idempotent: build only the stages whose outputs are missing
python run.py

# Preview the resolved plan without running anything
python run.py --dry-run

# Rebuild every stage from scratch
python run.py --force
```

### Stage selection (default: idempotent over all 5 stages)

| Flag | Description |
|------|-------------|
| *(none)* | Run all 5 stages; each stage runs only if its outputs are missing. |
| `--only N` | Run only stage `N` (1-5). |
| `--from A` | Run from stage `A` onward (through stage 5). |
| `--to B` | Run from stage 1 up to stage `B`. |
| `--stages LIST` | Run an explicit comma-separated set, e.g. `--stages 3,4,5`. |
| `--force` | Run selected stages unconditionally, ignoring existing outputs (also deletes the NLP checkpoint so stage 2 does a full rebuild). |
| `--skip-existing` | Apply the idempotent "skip if output exists" rule even within an explicit selection (`--only`/`--from`/`--to`/`--stages`). |
| `--dry-run`, `--list` | Print the resolved plan and exit without running anything. |

### Scrape (stage 1)

| Flag | Description |
|------|-------------|
| `--scrape {backfill,incremental}` | Scrape mode when stage 1 runs (default: `backfill`). `incremental` is a fast RSS-only crawl. |
| `--scrape-start YYYY-MM-DD` | Backfill start date (default: `--start`). |
| `--scrape-end YYYY-MM-DD` | Backfill end date (default: `--end`). |
| `--scrape-site SITE [SITE ...]` | Sites to backfill (default: `all`). |

### Shared / pass-through

| Flag | Description |
|------|-------------|
| `--start YYYY-MM-DD` | Window start for TA, Feature Matrix, and backfill (default: `2025-01-01`). |
| `--end YYYY-MM-DD` | Window end (default: `2026-05-26`). |
| `--tickers TICKER [TICKER ...]` | TA ticker subset (default: full VN30 basket). |
| `--nlp-limit N` | NLP debug row limit (stage 2). |
| `--enable-topics` / `--enable-topics-gpt` | Enable OpenAI GPT topic classification in NLP (stage 2); feeds the B5 topic feature. |
| `--enable-topics-gemini` | Enable Google Gemini topic classification in NLP (stage 2); feeds the B5 topic feature. |
| `--macro-exclude-vn30` | Feature Matrix: build macro features from non-VN30 articles only. |
| `--model {logistic,tree,xgboost}` | Stage 5 model (default: `tree`). |
| `--predict-source {auto,local,hf}` | Stage 5 data source (default: `auto`). `auto` uses the local feature matrix first, then falls back to the Hugging Face mirror. |

### Robustness

| Flag | Description |
|------|-------------|
| `--continue-on-error` | Keep going if a stage fails (default: stop on the first failure). |
| `--log-file PATH` | Tee combined stage output to a log file. |

### Examples

```bash
python run.py                          # idempotent: build only what's missing
python run.py --dry-run                # show the plan, run nothing
python run.py --force                  # rebuild every stage from scratch
python run.py --only 5 --model xgboost # retrain just the predictor
python run.py --from 4                 # rebuild Feature Matrix + Predict
python run.py --only 1 --scrape incremental   # fast RSS scrape only
python run.py --stages 3,4,5           # TA -> Feature Matrix -> Predict
```

Run `python run.py --help` at any time for the full, up-to-date option list.

> **Note:** Stage 1 `backfill` crawls live news sites across the full `--start`/`--end`
> date range and can take a long time. Use `--scrape incremental` for a quick run, or
> `--dry-run` to preview the plan first.

## Running the full NLP pipeline

Stage 2 can be run directly from the project root. This is the recommended command
when you want the full Vietnamese NLP output with OpenAI GPT topic classification:

```bash
python NLP/src/run_pipeline.py --enable-topics-gpt
```

To run the full NLP stage without topic classification:

```bash
python NLP/src/run_pipeline.py
```

To use Gemini topic classification instead of OpenAI:

```bash
python NLP/src/run_pipeline.py --enable-topics-gemini
```

For topic classification, create `Data_Mining_Final/.env` and add the key for the
provider you choose:

```text
OPENAI_API_KEY=your_openai_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
```

NLP inputs:

| Input | Meaning |
|-------|---------|
| `data/output/articles/**/*.parquet` | Article data produced by the scraper. |
| `data/output/article_tickers/**/*.parquet` | Article-to-ticker mappings produced by the scraper. |
| `.env` | API keys for optional GPT/Gemini topic classification. |

NLP outputs:

| Output | Meaning |
|--------|---------|
| `data/nlp/checkpoint_articles_scored.parquet` | Checkpoint after sentiment, weights, and keywords. Used to resume without re-running PhoBERT. |
| `data/nlp/articles_nlp.parquet` | Article-level NLP result with sentiment, keywords, weights, and optional topics. |
| `data/nlp/ticker_daily.parquet` | Daily ticker-level sentiment features for the feature matrix. |
| `data/nlp/topic_daily.parquet` | Daily topic-level sentiment features, only created when topic classification is enabled. |
| `data/nlp/llm_topic_cache.jsonl` | Cache for GPT/Gemini topic results so reruns do not call the API again for classified articles. |

Use `--force` only when you want to rebuild the NLP stage from scratch. A normal rerun
without `--force` reuses the checkpoint and topic cache when available.

## Output artifacts

The idempotent default run checks for these files to decide whether a stage needs to run:

| Stage | Output checked |
|-------|-----------------|
| 1 Scrape | `data/output/articles/**/*.parquet` |
| 2 NLP | `data/nlp/articles_nlp.parquet` |
| 3 TA | `data/TA/ochlv.csv` |
| 4 Feature Matrix | `data/feature_matrix/feature_matrix.parquet` |
| 5 Predict | `data/predict/metrics.json` |

## Running a single stage directly

Each stage is also a standalone script with its own `--help`:

```bash
python -m Web_Scrape.run_backfill --help
python -m Web_Scrape.run_incremental --help
python NLP/src/run_pipeline.py --help
python TA_pipeline/ta_pipeline.py --help
python Feature_Matrix/feature_matrix.py --help
python "Predict Pipeline/predict_pipeline.py" --help
```

This is our first Github repo
```
https://github.com/thdnhng07/Data_Mining_Project
```
We are afraid of data leakage and Github scan our data; therefore, we have decided to create a new Github repo.

However, this first repo has the fullest member contribution record.
