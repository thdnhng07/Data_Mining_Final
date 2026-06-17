# Prediction Model — Design Document (Stage 5)

## Context
Stages 1–4 produce a single, leak-free, model-ready table — the **Feature Matrix**
(`data/feature_matrix/feature_matrix.parquet` / `.csv`). It fuses per-ticker technical indicators
(TA) with news-sentiment features (NLP) at the grain of one row per `(symbol, trading-day)`, and
already carries the prediction label `target_up` (`1` if next trading day's close > today's close).
**Stage 5 — the Prediction Model — is the only unbuilt stage** (`Predict Pipeline/predict_pipeline.py`
is an empty stub).

This document specifies that model: a **binary, next-day price-direction classifier** for the VN30
universe. Given every feature known by day `T`'s session cutoff (~14:45 ICT), it predicts whether
each ticker closes **up or down** on the next trading session `T+1`. The project's core question is
whether the NLP blocks add predictive signal **over TA alone**, so the model is built as an explicit,
incremental ablation and judged on a leakage-safe, chronological evaluation.

> **Scope note (vs. the original brief).** The brief used "25 May 2026 → predict 26 May 2026". The
> (regenerated) matrix now ends exactly **2026-05-25**, so the example aligns: that final labelled
> row already encodes the move into the next session. Forecasting strictly *beyond* the last
> available close uses the thin inference path in §4.7.

## 0. Input — the Feature Matrix (verified against the regenerated file)

| Property | Value |
|---|---|
| Path | `data/feature_matrix/feature_matrix.{parquet,csv}` |
| Grain | one row per `(symbol, date)`, sorted `(symbol, date)` |
| Shape | **16,560 rows × 55 columns** (30 VN30 tickers × **552 trading days**) |
| Date range | **2024-03-05 → 2026-05-25** |
| Target balance | `target_up`: **54.8% down (0) / 45.2% up (1)**; complete, no NaN |
| News coverage | `has_news=1` on **68.1%** of rows, **dense across the whole range** (54–73% per quarter) |
| Missing values | zero NaN in all numeric columns (Stage-4 neutral-fills baked in); `top_keyword` sparse |

**No cold-start regime.** NLP features are live from the first row (2024-03-05) to the last
(2026-05-25), so the fused model and the ablation can use the **entire dataset** — no window
restriction needed.

> Note: the matrix begins 2024-03-05 (not 2024-01-01) because the Stage-4 warm-up drop and TA
> indicator look-back consume the first weeks of the raw series. This is expected and harmless.

## 1. Locked modeling decisions

| Decision | Choice | Rationale |
|---|---|---|
| Task | Binary classification of `target_up` (next-day close-to-close direction) | matches the Stage-4 label |
| Model type | **One pooled model across all 30 tickers** | shares the cross-sectional signal; per-ticker models would fragment the data |
| Evaluation data | **Full matrix, 2024-03-05 → 2026-05-25 (16,560 rows)** | news is dense throughout, so all rows are usable |
| Split | **Chronological, grouped-by-date, purged + embargoed** (§3) | panel data with strong cross-sectional correlation — random / naive row splits leak |
| Headline metric | **ROC-AUC** (+ accuracy, balanced-accuracy, F1) | threshold-free; robust to the mild imbalance |
| Decision gate | NLP blocks must beat TA-only on walk-forward AUC or they are dropped (§4.3) | answers "does NLP help?" before shipping 40 columns |

## 2. Structure of the Prediction Model

### 2.1 Feature set (reconciled to the *actual* columns)
40 model features; raw price-level columns and identifiers are **excluded**.

**Excluded** — keys `symbol,date` (kept as index/group); label `target_up`; **raw price-scaled**
`open, high, low, close, volume, macd, macd_signal, macd_hist, bb_upper, bb_lower, bb_middle`
(per-ticker scale, not pooled-comparable, look-ahead-adjacent; dropping `close` also satisfies the
project's hard "drop close before training" rule); optional sparse `top_keyword` (off by default).

**Included (40), grouped into ablation blocks**

| Block | Columns | n |
|---|---|---|
| **TA** | `rsi, return_1d, return_5d, macd_pct, macd_signal_pct, macd_hist_pct, bb_pct, volume_log, obv_chg_1d` | 9 |
| **Ticker sentiment** | `sent_mean, sent_weighted, sent_min, sent_max, pos_ratio, neg_ratio, article_count, article_count_excl, article_count_shared, article_count_log` + coverage `has_news, days_since_news` | 12 |
| **Momentum** | `sent_w_mean_3d, sent_w_mean_7d, has_news_7d, sent_accel, vol_z_3d, vol_z_7d` | 6 |
| **Macro / market** | `market_sent_mean, market_article_count` + `macro_{banking_finance,business_consumer,energy_commodities,real_estate,technology_ai}_{n,sent}` | 12 |
| **Topic tag** | `dominant_topic_label` (categorical, 10 levels → one-hot; rare non-macro levels collapsed to `other`) | 1 |

### 2.2 Ablation blocks (incremental — the §6 gate of the feature-matrix design)

| Config | Features | n |
|---|---|---|
| **B0 Majority** | none (predict train-majority class) | 0 |
| **B1 TA-only** | TA | 9 |
| **B2 + Ticker sentiment** | B1 + Ticker sentiment | 21 |
| **B3 + Momentum** | B2 + Momentum | 27 |
| **B4 + Macro/market** | B3 + Macro/market | 39 |
| **B5 Full (+ topic tag)** | B4 + Topic tag | 40 |

Each block is a column-subset toggle, so the ablation is one loop over configs.

### 2.3 Algorithms
~16.5k rows over 552 dates — but rows are heavily cross-sectionally correlated (all VN30 in one
concentrated market), so effective independent samples ≪ 16.5k. This favours **regularized,
low-capacity** learners over deep nets.

| Role | Model | Notes |
|---|---|---|
| Floor | **Majority-class** (`DummyClassifier`) | the number to beat |
| Linear baseline | **Logistic Regression** (L2, `class_weight="balanced"`) | interpretable; `StandardScaler` fit inside each fold |
| **Primary** | **XGBoost** (`hist`) | shallow (`max_depth 3–4`), `learning_rate≈0.03`, `subsample/colsample≈0.7`, high `reg_lambda`, `n_estimators` via early stopping on validation |
| Alternatives (robustness) | **LightGBM**, **RandomForest**, sklearn **HistGradientBoosting** | LightGBM/HGB give native categorical + missing handling; RF is a low-variance sanity check |
| Probability layer | **`CalibratedClassifierCV`** (isotonic/Platt) on the chosen model | calibrated `P(up)` is needed for the backtest threshold (§4.5) |

**Selection rule:** pick the model + hyperparameters that maximise mean walk-forward **validation**
AUC; the **test window is touched exactly once**, at the end. Adds `xgboost>=2.0.0` (and optionally
`lightgbm>=4.0.0`) to `requirements.txt`; everything else is already present.

### 2.4 Per-fold preprocessing pipeline (leakage-safe)
Wrap every step in an sklearn `Pipeline`/`ColumnTransformer` **fit on train only** inside each fold:
numeric `StandardScaler` (LogReg) / pass-through (trees); categorical `dominant_topic_label`
→ `OneHotEncoder(handle_unknown="ignore")` (or native categorical for LightGBM/HGB); no imputation
needed (matrix is NaN-free) but assert finiteness; `class_weight`/`scale_pos_weight` from the
**training** class ratio only.

## 3. How the Dataset Is Split

### 3.1 Why not the obvious splits
- **Random K-fold / `train_test_split`** — shuffles future into past; with `target_up` from
  `close[T+1]`, adjacent rows share information → optimistic, invalid.
- **Plain `TimeSeriesSplit` on the matrix as stored** — the file is sorted `(symbol, date)`, so row
  order is *all ACB, then all BCM…*; a naive row split trains on some tickers and tests on others,
  and splits a single date across folds. **Both are wrong here** and supersede the sketch in
  `pipeline_explained.md`.

### 3.2 Purged, grouped, embargoed chronological split
Operate on the **sorted unique trading dates** (552), keep **all 30 tickers of a date in the same
split**, and **embargo one session** at each boundary (drop the boundary date's rows, whose `T+1`
label would otherwise straddle the split):

| Split | Dates (≈70/15/15; exact boundaries configurable) | Sessions | Rows |
|---|---|---|---|
| **Train** | 2024-03-05 → 2025-09-19 | 386 | 11,580 |
| *embargo* | drop 2025-09-22 | 1 | 30 |
| **Validation** | 2025-09-23 → 2026-01-16 | 82 | 2,460 |
| *embargo* | drop 2026-01-19 | 1 | 30 |
| **Test (held-out)** | 2026-01-20 → 2026-05-25 | 82 | 2,460 |

Validation drives model/hyperparameter selection + early stopping; the test window is evaluated
**once**.

> **Regime drift to report:** the held-out test window (Jan–May 2026) is more down-skewed
> (**≈58% down**) than the full sample (54.8%). The relevant floor on the test window is therefore
> the **test-window base rate (~58%)**, not the global 54.8% — the model must beat *that*.

### 3.3 Walk-forward CV (model selection, inside train+val)
Expanding-window folds over the date axis (purged + embargoed identically), ~5–6 folds each adding
~60–80 sessions of validation. Report **mean ± std** AUC across folds — the number used to pick the
model and run the ablation gate. (Implementation: split the unique-date array, map each date back to
its 30 rows; a thin custom splitter, or `TimeSeriesSplit` applied to the *date* array.)

### 3.4 Leakage checklist (must all hold)
`close`/raw prices dropped · scalers/encoders fit on train only · split by date not by row ·
1-session embargo at every boundary · CV is `TimeSeriesSplit`-style, never shuffled · test touched
once · `scale_pos_weight` from train ratio only.

## 4. Expected Output

### 4.1 Predictions table — `data/predict/predictions_test.{parquet,csv}`
| Column | Meaning |
|---|---|
| `symbol`, `date` | identifies the row (day `T`) |
| `proba_up` | calibrated `P(target_up=1)` |
| `pred_up` | `1` if `proba_up ≥ threshold` (default 0.5) |
| `target_up` | actual label (test window) |
| `correct` | `pred_up == target_up` |

### 4.2 Metrics scorecard — `data/predict/metrics.json` + console
Per walk-forward fold **and** on the held-out test window: **ROC-AUC, accuracy, balanced accuracy,
precision, recall, F1**, plus a **confusion matrix**. Reported as mean ± std across folds.

### 4.3 Ablation table — `data/predict/ablation.csv` (headline deliverable)
Walk-forward AUC per config (illustrative targets from the design docs):

```
Config                     ROC-AUC (val, mean ± std)
B0 Majority                0.500
B1 TA only                 0.531 ± 0.024
B2 + Ticker sentiment      0.543 ± 0.021
B3 + Momentum              0.548 ± 0.020
B4 + Macro/market          0.558 ± 0.019
B5 Full                    0.557 ± 0.020
```
**Gate:** if NLP blocks don't beat B1 on walk-forward AUC, report that as the finding (a valid,
publishable negative result) — do not ship the extra columns or fabricate significance.

### 4.4 Feature importance — `data/predict/feature_importance.csv` + plot
Permutation importance (model-agnostic, on validation) and, for XGBoost/LightGBM, gain + a SHAP
summary, to show which TA and sentiment features carry the signal.

### 4.5 Trading backtest — `data/predict/backtest.{csv,png}`
Naive economic sanity check on the **test window**: each day go long tickers with `proba_up ≥ τ`
(optionally short `≤ 1−τ`), equal-weighted, P&L from `return_1d[T+1]`. Report cumulative return,
hit-rate, Sharpe vs **buy-and-hold VN30** and vs a **random** baseline. Directional sanity only
(no costs/slippage/liquidity modelled).

### 4.6 Artifacts
`data/predict/model_<config>.joblib` (fitted pipeline), resolved feature lists, and the run config
(window, split dates, seed, hyperparameters) for reproducibility.

### 4.7 Predicting the *true* next day (production inference)
The matrix's last labelled row is **2026-05-25**, already encoding the move into the next session.
To forecast strictly beyond the last available close, Stage 4 drops each symbol's final *unlabelled*
row — so re-run the builder with `--drop-last false` (or an `--inference` flag) to emit a label-less
feature row for the latest day `T`, load the fitted pipeline, and output `proba_up`/`pred_up` per
ticker. Thin inference entry point — documented here, optional for offline evaluation.

## 5. Expected performance & sanity bounds
- Realistic out-of-sample **accuracy ≈ 52–58%**, **AUC ≈ 0.52–0.58**. Daily equity direction is
  near-efficient; small, stable edges are the goal. With 552 dates the error bars are tighter than a
  short window, but still report std across folds.
- **Audit trigger:** test **accuracy > 60%** or **AUC > 0.65** ⇒ stop and hunt for leakage before
  celebrating (project leakage checklist).
- Beat the **test-window base rate (~58% down)** on the test window, not just the global 54.8%.

## 6. Files to create (Stage 5)
- `Predict Pipeline/predict_pipeline.py` — load matrix → build splits → per-fold Pipeline → ablation
  loop → metrics/importance/backtest → write artifacts. CLI mirrors `Feature_Matrix/feature_matrix.py`
  (`--start`, `--end`, `--config`, `--model`, `--threshold`, `--seed`).
- `Predict Pipeline/config.py` — feature-block lists, split fractions/embargo, model grids, paths,
  seed (mirrors `Feature_Matrix/config.py`).
- `Predict Pipeline/predict_pipeline_design.md` — this document.
- `requirements.txt` — add `xgboost>=2.0.0` (optionally `lightgbm>=4.0.0`).
- Outputs under `data/predict/`.

## 7. Verification
- **No-leak:** deleting test rows must not change any train/val fit; scalers refit per fold.
- **Split integrity:** no date in two splits; 1-session embargo present; train ≺ val ≺ test in time.
- **Baselines first:** B0 majority (train ≈ 54.8%, test window ≈ 58%); B1 TA-only computed before any
  NLP block is added.
- **Ablation honesty:** NLP lift shown (or not) on walk-forward AUC with std; no test peeking.
- **Sanity:** test AUC within 0.52–0.58 band (else audit); calibration curve roughly diagonal.
- **Backtest:** strategy compared vs buy-and-hold and random; no negative-cost magic.

## 8. Known limitations
- **Cross-sectional dependence.** All 30 VN30 names co-move; effective independent samples ≪ 16,560,
  so confidence intervals are wider than the row count suggests — always report fold std.
- **Regime drift.** The test window (2026) is more down-skewed than 2024–25; chronological splits
  expose (correctly) any non-stationarity. Compare against the test-window base rate.
- **Survivorship / point-in-time VN30** and **macro↔ticker collinearity** carry over from the
  feature-matrix design (§7 there); collinearity mainly distorts feature-importance attribution.
- **Close-to-close only.** The overnight gap weekend news arguably drives is not separately modelled
  (no intraday bars).
- **Off-the-shelf sentiment/topic labels.** PhoBERT/GPT topics aren't tuned on returns, so NLP→target leakage is
  unlikely — but whether the scores correlate with direction at all is exactly what §4.3 tests.
