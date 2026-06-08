# Project Pipeline Analysis After Pull

Pulled commit: `21897c5 Update .gitignore & requirements.txt`

## Executive summary

The repository is now much closer to a runnable end-to-end project. The biggest
change is that root `run.py` has been replaced with a real five-stage
orchestrator. Several earlier pipeline issues were also fixed:

- Stage 2 now writes NLP outputs to `data/nlp`, matching Stage 4.
- Stage 4 now correctly masks the final row per ticker before building
  `target_up`.
- Stage 4 no longer requires BERTopic output; missing topic labels become
  neutral/zero topic features.
- NLP recency weighting no longer decays historical articles by default.
- Stage 5 now includes threshold calibration, permutation importance, and a
  simple long-only backtest.
- `pipeline_explained.md` and generated prediction artifacts were removed from
  the tracked repo.

One new bug remains: `Predict Pipeline/predict_pipeline.py` references
`hf_hub_download`, but the import is missing. Local prediction still works when
`data/feature_matrix/feature_matrix.{parquet,csv}` exists; Hugging Face fallback
can fail.

## Repository structure

```text
run.py                         end-to-end orchestrator
Web_Scrape/                    Stage 1 scraping, classification, storage
NLP/                           Stage 2 preprocessing, sentiment, topics
TA_pipeline/                   Stage 3 OHLCV and technical indicators
Feature_Matrix/                Stage 4 fused feature matrix and target
Predict Pipeline/              Stage 5 model training/evaluation
requirements.txt               unified dependencies
PROJECT_PIPELINE_ANALYSIS.md   this refreshed analysis
```

Generated outputs are ignored by `.gitignore`: Parquet, CSV, JSON, Joblib, logs,
and schema-version files.

## Stage 0: root orchestrator

File: `run.py`

The previous exploratory root script is now an orchestrator. It launches each
stage as a subprocess using the active Python interpreter:

```text
1 -> 2
3 independent
(2, 3) -> 4 -> 5
```

Important behavior:

- A bare `python run.py` is idempotent and skips stages whose output sentinels
  already exist.
- `--force` rebuilds selected stages and removes the NLP checkpoint.
- `--only`, `--from`, `--to`, and `--stages` select subsets.
- `--dry-run` prints the plan without executing.
- Stage 5 may use Hugging Face data, so dependency checks are relaxed unless
  `--predict-source local` is used.

Example:

```powershell
py run.py --dry-run
py run.py --from 4 --model tree
py run.py --only 1 --scrape incremental
```

Verified locally:

```text
py run.py --dry-run --only 5 --predict-source local
```

prints the expected Stage 5 command.

## Stage 1: web scraping

Files:

- `Web_Scrape/run_backfill.py`
- `Web_Scrape/run_incremental.py`
- `Web_Scrape/pipeline.py`
- `Web_Scrape/storage/writer.py`

The scraping design is mostly unchanged. It has two modes:

- Backfill uses sitemap crawling over a date range.
- Incremental uses RSS feeds plus a SQLite seen-URL store.

Article identity is still:

```text
article_id = sha256(canonical_url)[:16]
```

The classifier still performs:

- macro-topic keyword tagging,
- ticker extraction from a whitelist,
- confidence assignment based on title/body/alias evidence.

Storage writes partitioned Parquet:

```text
data/output/articles/source={source}/year_month={YYYY-MM}/part-{n}.parquet
data/output/article_tickers/source={source}/year_month={YYYY-MM}/part-{n}.parquet
```

New storage improvement:

- Compaction now reads partition files through `pyarrow.dataset` instead of
  directly concatenating tables. This is safer when older files and newer files
  use different Arrow encodings for string columns.

## Stage 2: NLP

Main runner: `NLP/src/nlp/run_pipeline.py`

The key path fix is in `NLP/src/nlp/config.py`:

```text
NLP_OUTPUT_DIR = PROJECT_ROOT / "data" / "nlp"
```

That aligns the NLP output with Stage 4's configured input.

The NLP flow is still:

1. Load `data/output/articles` and `data/output/article_tickers`.
2. Join article rows with ticker lists.
3. Clean text and normalize Vietnamese article fields.
4. Run PhoBERT sentiment.
5. Add article weights.
6. Extract keywords.
7. Optionally run BERTopic.
8. Aggregate article sentiment by ticker/date and topic/date.

Important algorithm details:

```text
score = P(positive) - P(negative)
label = argmax([negative, neutral, positive])
confidence = max(class probabilities)
```

Weighting changed. `RECENCY_DECAY_TAU_DAYS` is now `float("inf")`, so historical
batch processing no longer downweights older articles just because they appear
earlier than the dataset maximum date. The previous look-ahead-like behavior is
also explicitly warned about if a finite tau is used with an auto-derived
reference time.

Aggregation now handles zero total weight without divide-by-zero warnings:

```text
weighted_sentiment = sum(score * weight) / sum(weight)
fallback = unweighted mean when sum(weight) is zero
```

## Stage 3: technical analysis

File: `TA_pipeline/ta_pipeline.py`

The TA stage still fetches VN30 OHLCV from KBS through `vnstock`, then computes:

- RSI-14,
- MACD, MACD signal, MACD histogram,
- Bollinger upper/lower/middle bands,
- OBV,
- 1-day return,
- 5-day return.

The default end date is now `2026-05-26`, and the root orchestrator writes the
output to:

```text
data/TA/ochlv.csv
```

Note the filename is consistently spelled `ochlv.csv` in current config/code,
even though "OHLCV" is the usual acronym.

## Stage 4: feature matrix

File: `Feature_Matrix/feature_matrix.py`

The feature matrix stage is still the main leakage-control boundary. It:

1. Loads TA as the trading-day spine.
2. Loads article-level NLP.
3. Applies a `14:45` ICT session cutoff.
4. Snaps articles to the first trading day on or after their decision date.
5. Aggregates ticker-specific and macro news features.
6. Joins everything onto `(symbol, date)`.
7. Engineers normalized TA features.
8. Builds `target_up`.
9. Fills no-news values.
10. Drops final/no-label rows and warm-up rows.

Important fixed target logic:

```python
next_close = fm.groupby("symbol", sort=False)["close"].shift(-1)
fm["target_up"] = (
    (next_close > fm["close"])
    .astype("Int8")
    .where(next_close.notna())
)
```

This fixes the previous bug where `NaN > close` silently became `False`.

Stage 4 also now tolerates missing topics:

- if `topic_label_readable` is missing, macro bucket features are zeroed,
- `dominant_topic_label` becomes `"none"`,
- `top_keyword` is filled with `"none"`.

This means `--enable-topics` is no longer required for Stage 4 to run.

## Stage 5: prediction model

Files:

- `Predict Pipeline/predict_pipeline.py`
- `Predict Pipeline/config.py`

Stage 5 has expanded substantially. It still performs cumulative feature-block
ablation:

```text
B0 Majority
B1 TA only
B2 + Ticker sentiment
B3 + Momentum
B4 + Macro/market
B5 Full
```

It still uses chronological date-grouped splitting with a one-session embargo,
so all 30 ticker rows for a given date stay in the same split.

Models:

- `DummyClassifier` for B0,
- balanced logistic regression,
- `HistGradientBoostingClassifier`,
- XGBoost.

New Stage 5 features:

- validation-only threshold calibration,
- `balanced_accuracy` or `f1` as calibration metric,
- permutation importance saved as `feature_importance.csv`,
- naive equal-weight long-only backtest saved as `backtest.csv`,
- backtest metrics included in `metrics.json`,
- console notes about cross-sectional dependence and effective sample size.

Important caveat:

Permutation importance and backtest are computed on the held-out test set after
model selection. This is acceptable as reporting/economic sanity checking, but
it should not be used for another round of model selection.

## Current regression / bug

`Predict Pipeline/predict_pipeline.py` uses `hf_hub_download` but no longer
imports it:

```text
line 161: hf_hub_download is None
line 170: hf_hub_download is not None
line 174: hf_hub_download(...)
```

A targeted AST check confirmed:

```text
hf_hub_download defined=False
```

Impact:

- `--source local` works if local matrix files exist.
- `--source auto` works only if local matrix files exist.
- `--source hf`, or `auto` with no local matrix, can fail with `NameError`.

Fix:

```python
try:
    from huggingface_hub import hf_hub_download
except ImportError:
    hf_hub_download = None
```

## Verification performed

Static compilation succeeded:

```powershell
py -m py_compile run.py Web_Scrape\storage\writer.py `
  NLP\src\nlp\aggregate.py NLP\src\nlp\weights.py NLP\src\nlp\topics.py `
  NLP\src\nlp\config.py Feature_Matrix\feature_matrix.py `
  "Predict Pipeline\predict_pipeline.py"
```

Dry-run orchestration succeeded:

```powershell
py run.py --dry-run --only 5 --predict-source local
```

Python launcher availability:

```text
python: not on PATH
py.exe: available
```

No full pipeline execution was run because Stage 1/2/3 can be long and depend on
network/API/model downloads.

## Stale local artifacts

After pulling, the repo still has local untracked/generated files from the prior
run:

```text
data/predict_tree/metrics.json
data/predict_tree/model_b3_plus_momentum.joblib
PROJECT_PIPELINE_ANALYSIS.md
```

The upstream repo removed generated prediction artifacts and ignores them now.
Treat local `data/predict_tree/*` as stale unless regenerated with the new Stage 5.

The stale local metrics reported:

```text
best_config: B3 + Momentum
ROC-AUC:     0.5554
accuracy:    0.5438
```

Those numbers came from the old prediction run and do not include the newly
added threshold calibration, feature importance, or backtest.

## Recommended next fixes

1. Restore the missing `hf_hub_download` import.
2. Add `py run.py --dry-run` and Stage 5 local-load smoke tests to CI or a
   simple verification script.
3. Decide whether generated `PROJECT_PIPELINE_ANALYSIS.md` should be tracked or
   left local.
4. Regenerate Stage 5 outputs with the new code after rebuilding or confirming
   the current feature matrix.
5. Consider adding an inference mode that emits the latest unlabeled feature row
   for true next-day prediction.
