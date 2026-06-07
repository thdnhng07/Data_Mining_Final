"""
Stage 5 - Prediction Model.

This stage consumes the feature matrix produced by Stage 4, or the Hugging Face
dataset mirror, then evaluates next-day UP/DOWN classifiers with leakage-safe
date-grouped splits.

Examples:
    python "Predict Pipeline/predict_pipeline.py"
    python "Predict Pipeline/predict_pipeline.py" --source hf --model tree
    python "Predict Pipeline/predict_pipeline.py" --matrix data/feature_matrix/feature_matrix.csv
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from datasets import DatasetDict, load_dataset
except ImportError:  # pragma: no cover - handled by CLI error message.
    DatasetDict = None
    load_dataset = None

try:
    from huggingface_hub import hf_hub_download
except ImportError:  # installed with datasets in normal environments.
    hf_hub_download = None

try:
    from config import (
        ABLATION_BLOCKS,
        DATASET_ID,
        DATE_COL,
        DEFAULT_THRESHOLD,
        EMBARGO_DAYS,
        FEATURE_MATRIX_CSV,
        FEATURE_MATRIX_PARQUET,
        N_SPLITS,
        OUTPUT_DIR,
        RAW_PRICE_COLS,
        SEED,
        SYMBOL_COL,
        TARGET_COL,
        TEST_FRAC,
        VAL_FRAC,
    )
except ImportError:
    from predict_config import (  # type: ignore
        ABLATION_BLOCKS,
        DATASET_ID,
        DATE_COL,
        DEFAULT_THRESHOLD,
        EMBARGO_DAYS,
        FEATURE_MATRIX_CSV,
        FEATURE_MATRIX_PARQUET,
        N_SPLITS,
        OUTPUT_DIR,
        RAW_PRICE_COLS,
        SEED,
        SYMBOL_COL,
        TARGET_COL,
        TEST_FRAC,
        VAL_FRAC,
    )


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("predict_pipeline")


@dataclass(frozen=True)
class DateSplit:
    name: str
    train_dates: np.ndarray
    test_dates: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the Stage 5 prediction model.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--source",
        choices=["auto", "local", "hf"],
        default="auto",
        help="auto uses local feature_matrix first, then Hugging Face.",
    )
    parser.add_argument("--matrix", default=None, help="Optional path to feature_matrix parquet/csv.")
    parser.add_argument("--output", default=str(OUTPUT_DIR), help="Directory for metrics and predictions.")
    parser.add_argument("--model", choices=["logistic", "tree", "xgboost"], default="tree")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument(
        "--calibrate-threshold",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Tune the decision threshold on the validation split (leak-free). "
             "Use --no-calibrate-threshold to keep the fixed --threshold value.",
    )
    parser.add_argument(
        "--calibrate-metric",
        choices=["balanced_accuracy", "f1"],
        default="balanced_accuracy",
        help="Metric maximized when calibrating the threshold. balanced_accuracy "
             "resists the all-positive degenerate solution on weak classifiers; "
             "f1 tends to collapse to it.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    parser.add_argument("--embargo-days", type=int, default=EMBARGO_DAYS)
    return parser.parse_args()


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = (
        out.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
    )
    return out


def load_local_matrix(path: Path | None) -> pd.DataFrame | None:
    candidates = [path] if path else [FEATURE_MATRIX_PARQUET, FEATURE_MATRIX_CSV]
    for candidate in candidates:
        if candidate is None or not Path(candidate).exists():
            continue
        candidate = Path(candidate)
        log.info("Loading local feature matrix: %s", candidate)
        if candidate.suffix.lower() == ".parquet":
            return pd.read_parquet(candidate)
        return pd.read_csv(candidate)
    return None


def load_hf_matrix() -> pd.DataFrame:
    if hf_hub_download is None and load_dataset is None:
        raise RuntimeError("Missing dependency: pip install datasets")

    hf_files = [
        "data/feature_matrix/feature_matrix.parquet",
        "data/feature_matrix/feature_matrix.csv",
        "feature_matrix.parquet",
        "feature_matrix.csv",
    ]
    if hf_hub_download is not None:
        for filename in hf_files:
            try:
                log.info("Downloading Hugging Face file: %s/%s", DATASET_ID, filename)
                path = Path(hf_hub_download(repo_id=DATASET_ID, filename=filename, repo_type="dataset"))
                if path.suffix.lower() == ".parquet":
                    return pd.read_parquet(path)
                return pd.read_csv(path)
            except Exception as exc:
                log.debug("Could not load %s: %s", filename, exc)

    log.info("Falling back to load_dataset with explicit feature-matrix data_files.")
    ds = load_dataset(
        "parquet",
        data_files={"train": f"hf://datasets/{DATASET_ID}/data/feature_matrix/feature_matrix.parquet"},
    )
    if DatasetDict is not None and isinstance(ds, DatasetDict):
        split_name = "train" if "train" in ds else next(iter(ds.keys()))
        log.info("Using dataset split: %s", split_name)
        return ds[split_name].to_pandas()
    return ds.to_pandas()


def load_matrix(args: argparse.Namespace) -> pd.DataFrame:
    matrix_path = Path(args.matrix) if args.matrix else None
    df = None if args.source == "hf" else load_local_matrix(matrix_path)
    if df is None:
        if args.source == "local":
            raise FileNotFoundError("No local feature matrix found.")
        df = load_hf_matrix()

    df = normalize_columns(df)
    if DATE_COL not in df.columns or TARGET_COL not in df.columns:
        raise ValueError(f"Expected columns '{DATE_COL}' and '{TARGET_COL}' in feature matrix.")

    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    sort_cols = [DATE_COL] + ([SYMBOL_COL] if SYMBOL_COL in df.columns else [])
    df = df.dropna(subset=[DATE_COL, TARGET_COL]).sort_values(sort_cols).reset_index(drop=True)
    df[TARGET_COL] = df[TARGET_COL].astype(int)
    log.info("Matrix loaded: %s rows, %s columns", f"{len(df):,}", len(df.columns))
    log.info("Date range: %s -> %s", df[DATE_COL].min().date(), df[DATE_COL].max().date())
    log.info("target_up rate: %.3f", df[TARGET_COL].mean())
    return df


def available_features(df: pd.DataFrame, requested: list[str]) -> tuple[list[str], list[str]]:
    blocked = {TARGET_COL, DATE_COL, SYMBOL_COL, *RAW_PRICE_COLS}
    present = [col for col in requested if col in df.columns and col not in blocked]
    missing = [col for col in requested if col not in df.columns]
    return present, missing


def config_features(df: pd.DataFrame) -> dict[str, list[str]]:
    configs: dict[str, list[str]] = {}
    for name, requested in ABLATION_BLOCKS.items():
        present, missing = available_features(df, requested)
        configs[name] = present
        if missing:
            log.warning("%s missing columns: %s", name, missing)
    return configs


def holdout_date_splits(dates: np.ndarray, embargo_days: int) -> dict[str, np.ndarray]:
    n_dates = len(dates)
    test_n = max(1, int(round(n_dates * TEST_FRAC)))
    val_n = max(1, int(round(n_dates * VAL_FRAC)))

    test_start = n_dates - test_n
    val_end = max(0, test_start - embargo_days)
    val_start = max(0, val_end - val_n)
    train_end = max(0, val_start - embargo_days)

    return {
        "train": dates[:train_end],
        "val": dates[val_start:val_end],
        "test": dates[test_start:],
    }


def walk_forward_splits(dates: np.ndarray, n_splits: int, embargo_days: int) -> list[DateSplit]:
    if len(dates) < n_splits + embargo_days + 2:
        raise ValueError("Not enough unique dates for walk-forward validation.")

    fold_test_n = max(1, len(dates) // (n_splits + 2))
    splits = []
    for i in range(n_splits):
        test_start = len(dates) - fold_test_n * (n_splits - i)
        train_end = max(0, test_start - embargo_days)
        test_end = min(len(dates), test_start + fold_test_n)
        train_dates = dates[:train_end]
        test_dates = dates[test_start:test_end]
        if len(train_dates) and len(test_dates):
            splits.append(DateSplit(f"fold_{i + 1}", train_dates, test_dates))
    return splits


def rows_for_dates(df: pd.DataFrame, dates: np.ndarray) -> np.ndarray:
    return np.flatnonzero(df[DATE_COL].isin(dates).to_numpy())


def make_preprocessor(df: pd.DataFrame, features: list[str], scale_numeric: bool) -> ColumnTransformer:
    categorical = [col for col in features if df[col].dtype == "object" or str(df[col].dtype) == "category"]
    numeric = [col for col in features if col not in categorical]

    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # scikit-learn < 1.2
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(numeric_steps), numeric),
            ("categorical", encoder, categorical),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def make_estimator(model_name: str, seed: int, y_train: pd.Series):
    if model_name == "logistic":
        return LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)

    if model_name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise RuntimeError("Missing dependency: pip install xgboost") from exc

        neg = max(1, int((y_train == 0).sum()))
        pos = max(1, int((y_train == 1).sum()))
        return XGBClassifier(
            n_estimators=350,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.75,
            colsample_bytree=0.75,
            reg_lambda=5.0,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            scale_pos_weight=neg / pos,
            random_state=seed,
        )

    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.03,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=seed,
    )


def make_model(df: pd.DataFrame, features: list[str], model_name: str, seed: int, y_train: pd.Series):
    if not features:
        return DummyClassifier(strategy="most_frequent")

    estimator = make_estimator(model_name, seed, y_train)
    return Pipeline(
        steps=[
            ("prep", make_preprocessor(df, features, scale_numeric=model_name == "logistic")),
            ("model", estimator),
        ]
    )


def score_predictions(y_true: pd.Series, proba: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = (proba >= threshold).astype(int)
    auc = roc_auc_score(y_true, proba) if y_true.nunique() == 2 else np.nan
    return {
        "roc_auc": float(auc),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }


def predict_proba(model: Any, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    raise TypeError(
        f"Model {type(model).__name__} lacks predict_proba; cannot produce probabilities."
    )


def evaluate_fold(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    features: list[str],
    model_name: str,
    seed: int,
    threshold: float,
) -> tuple[dict[str, Any], Any, np.ndarray]:
    X_train = df.iloc[train_idx][features] if features else df.iloc[train_idx][[DATE_COL]]
    X_test = df.iloc[test_idx][features] if features else df.iloc[test_idx][[DATE_COL]]
    y_train = df.iloc[train_idx][TARGET_COL]
    y_test = df.iloc[test_idx][TARGET_COL]

    model = make_model(df, features, model_name, seed, y_train)
    model.fit(X_train, y_train)
    proba = predict_proba(model, X_test)
    return score_predictions(y_test, proba, threshold), model, proba


def run_ablation(
    df: pd.DataFrame,
    configs: dict[str, list[str]],
    cv_splits: list[DateSplit],
    args: argparse.Namespace,
) -> pd.DataFrame:
    rows = []
    for config_name, features in configs.items():
        fold_scores = []
        for split in cv_splits:
            train_idx = rows_for_dates(df, split.train_dates)
            test_idx = rows_for_dates(df, split.test_dates)
            metrics, _, _ = evaluate_fold(
                df, train_idx, test_idx, features, args.model, args.seed, args.threshold
            )
            fold_scores.append(metrics)
            rows.append(
                {
                    "config": config_name,
                    "fold": split.name,
                    "n_features": len(features),
                    **{k: v for k, v in metrics.items() if k != "confusion_matrix"},
                }
            )

        auc_values = [score["roc_auc"] for score in fold_scores]
        log.info(
            "%-24s ROC-AUC = %.3f +/- %.3f",
            config_name,
            float(np.nanmean(auc_values)),
            float(np.nanstd(auc_values)),
        )
    return pd.DataFrame(rows)


def choose_best_config(ablation: pd.DataFrame) -> str:
    means = ablation.groupby("config", sort=False)["roc_auc"].mean()
    return str(means.idxmax())


def heldout_test(
    df: pd.DataFrame,
    features: list[str],
    holdout: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], pd.DataFrame, Any]:
    train_dates = np.concatenate([holdout["train"], holdout["val"]])
    train_idx = rows_for_dates(df, train_dates)
    test_idx = rows_for_dates(df, holdout["test"])

    metrics, model, proba = evaluate_fold(
        df, train_idx, test_idx, features, args.model, args.seed, args.threshold
    )

    pred = (proba >= args.threshold).astype(int)
    id_cols = [col for col in [SYMBOL_COL, DATE_COL] if col in df.columns]
    predictions = df.iloc[test_idx][id_cols + [TARGET_COL]].copy()
    predictions["proba_up"] = proba
    predictions["pred_up"] = pred
    predictions["correct"] = predictions["pred_up"].eq(predictions[TARGET_COL])
    return metrics, predictions, model


def best_threshold_on_val(
    df: pd.DataFrame,
    features: list[str],
    holdout: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> float:
    """
    Pick the decision threshold that maximizes F1 on the validation split, using a
    model trained on train-only. Leak-free: the held-out test set is never consulted
    for threshold selection. Empty-feature configs (DummyClassifier) keep 0.5.
    """
    if not features:
        return args.threshold

    train_idx = rows_for_dates(df, holdout["train"])
    val_idx = rows_for_dates(df, holdout["val"])
    y_train = df.iloc[train_idx][TARGET_COL]

    model = make_model(df, features, args.model, args.seed, y_train)
    model.fit(df.iloc[train_idx][features], y_train)
    val_proba = predict_proba(model, df.iloc[val_idx][features])
    y_val = df.iloc[val_idx][TARGET_COL]

    if args.calibrate_metric == "f1":
        score_fn = lambda yt, yp: f1_score(yt, yp, zero_division=0)
    else:  # balanced_accuracy
        score_fn = balanced_accuracy_score

    best_t, best_s = 0.5, -1.0
    for t in np.linspace(0.30, 0.70, 41):
        score = score_fn(y_val, (val_proba >= t).astype(int))
        if score > best_s:
            best_s, best_t = score, float(t)
    return best_t


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def compute_feature_importance(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    output_dir: Path,
    seed: int,
) -> "pd.DataFrame | None":
    """
    Permutation importance (model-agnostic, scored by ROC-AUC) on the passed dataset.

    Permutes each input feature in turn through the full sklearn Pipeline so the
    importance scores are expressed in terms of the original feature names.
    Saves feature_importance.csv and returns the sorted DataFrame.
    Returns None when the model is a DummyClassifier or the dataset is too small.
    """
    if isinstance(model, DummyClassifier) or X.empty or len(X) < 10:
        log.info("Skipping feature importance (DummyClassifier or too few samples).")
        return None
    try:
        result = permutation_importance(
            model,
            X,
            y,
            n_repeats=10,
            random_state=seed,
            n_jobs=1,
            scoring="roc_auc",
        )
        imp = (
            pd.DataFrame(
                {
                    "feature": X.columns.tolist(),
                    "importance_mean": result.importances_mean,
                    "importance_std": result.importances_std,
                }
            )
            .sort_values("importance_mean", ascending=False)
            .reset_index(drop=True)
        )
        path = output_dir / "feature_importance.csv"
        imp.to_csv(path, index=False)
        log.info("Feature importance saved → %s", path)
        return imp
    except Exception as exc:
        log.warning("Feature importance computation failed: %s", exc)
        return None


def run_backtest(
    df: pd.DataFrame,
    predictions: pd.DataFrame,
    threshold: float,
    output_dir: Path,
    seed: int,
) -> "dict[str, Any] | None":
    """
    Naive long-only daily backtest on the test window.

    Signal:     go long (equal-weight) every ticker with proba_up >= threshold.
    Return:     next-day close-to-close return = return_1d shifted back one row
                within each symbol group.
    Benchmarks: buy-and-hold VN30 (all tickers, equal-weight, every day) and a
                random baseline (same portfolio size, tickers picked at random).

    Saves backtest.csv with daily P&L series and cumulative returns.
    Returns a summary dict that is added to metrics.json; returns None when
    required columns are absent.
    """
    if "return_1d" not in df.columns:
        log.warning("Backtest skipped: 'return_1d' column missing from feature matrix.")
        return None
    if SYMBOL_COL not in predictions.columns:
        log.warning("Backtest skipped: '%s' column absent from predictions.", SYMBOL_COL)
        return None

    # next-day return for row (symbol, T) = return_1d at row (symbol, T+1)
    df_bt = df[[SYMBOL_COL, DATE_COL, "return_1d"]].copy()
    df_bt["next_return"] = df_bt.groupby(SYMBOL_COL, sort=False)["return_1d"].shift(-1)

    preds = predictions.merge(
        df_bt[[SYMBOL_COL, DATE_COL, "next_return"]],
        on=[SYMBOL_COL, DATE_COL],
        how="left",
    ).dropna(subset=["next_return"])   # last test date has no T+1 — drop it

    if preds.empty:
        log.warning("Backtest: no rows with a valid next_return after join.")
        return None

    rng = np.random.default_rng(seed)
    daily_rows = []
    for date, grp in preds.groupby(DATE_COL, sort=True):
        returns = grp["next_return"].to_numpy(dtype=float)
        n = len(returns)
        long_mask = (grp["proba_up"] >= threshold).to_numpy()
        n_long = int(long_mask.sum())

        strat_ret = float(returns[long_mask].mean()) if n_long > 0 else 0.0
        bh_ret = float(returns.mean())
        rand_n = max(1, n_long)
        rand_ret = float(returns[rng.choice(n, size=rand_n, replace=False)].mean())

        daily_rows.append(
            {
                DATE_COL: date,
                "n_tickers": n,
                "n_long": n_long,
                "strategy_return": strat_ret,
                "bh_return": bh_ret,
                "random_return": rand_ret,
            }
        )

    daily_df = pd.DataFrame(daily_rows).sort_values(DATE_COL).reset_index(drop=True)
    daily_df["cum_strategy"] = (1 + daily_df["strategy_return"]).cumprod() - 1
    daily_df["cum_bh"] = (1 + daily_df["bh_return"]).cumprod() - 1
    daily_df["cum_random"] = (1 + daily_df["random_return"]).cumprod() - 1

    def _sharpe(col: str) -> float:
        r = daily_df[col]
        return float((r.mean() / (r.std() + 1e-9)) * np.sqrt(252))

    long_rows = preds[preds["proba_up"] >= threshold]
    hit_rate = (
        float((long_rows[TARGET_COL] == 1).mean()) if not long_rows.empty else float("nan")
    )

    summary: dict[str, Any] = {
        "strategy_cum_return": float(daily_df["cum_strategy"].iloc[-1]),
        "bh_cum_return": float(daily_df["cum_bh"].iloc[-1]),
        "random_cum_return": float(daily_df["cum_random"].iloc[-1]),
        "strategy_sharpe": _sharpe("strategy_return"),
        "bh_sharpe": _sharpe("bh_return"),
        "hit_rate": hit_rate,
        "n_trading_days": int(len(daily_df)),
        "avg_positions_per_day": float(daily_df["n_long"].mean()),
    }

    path = output_dir / "backtest.csv"
    daily_df.to_csv(path, index=False)
    log.info("Backtest results saved → %s", path)
    return summary


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_matrix(args)
    configs = config_features(df)

    dates = np.array(sorted(df[DATE_COL].dropna().unique()))
    holdout = holdout_date_splits(dates, args.embargo_days)
    cv_dates = np.concatenate([holdout["train"], holdout["val"]])
    cv_splits = walk_forward_splits(cv_dates, args.n_splits, args.embargo_days)

    log.info("Holdout train dates: %s -> %s", holdout["train"][0], holdout["train"][-1])
    log.info("Holdout val dates:   %s -> %s", holdout["val"][0], holdout["val"][-1])
    log.info("Holdout test dates:  %s -> %s", holdout["test"][0], holdout["test"][-1])

    ablation = run_ablation(df, configs, cv_splits, args)
    ablation_path = output_dir / "ablation.csv"
    ablation.to_csv(ablation_path, index=False)

    best_config = choose_best_config(ablation)
    log.info("Best validation config: %s", best_config)

    if args.calibrate_threshold:
        chosen = best_threshold_on_val(df, configs[best_config], holdout, args)
        log.info("Calibrated threshold on validation: %.3f (was %.3f)", chosen, args.threshold)
        args.threshold = chosen

    test_metrics, predictions, model = heldout_test(df, configs[best_config], holdout, args)
    predictions_path = output_dir / "predictions_test.csv"
    predictions.to_csv(predictions_path, index=False)
    try:
        predictions.to_parquet(output_dir / "predictions_test.parquet", index=False)
    except Exception as exc:
        log.warning("Could not write parquet predictions: %s", exc)

    # ── Feature importance (permutation, on test set) ─────────────────────────
    test_idx = rows_for_dates(df, holdout["test"])
    X_test_fi = (
        df.iloc[test_idx][configs[best_config]]
        if configs[best_config]
        else pd.DataFrame()
    )
    y_test_fi = df.iloc[test_idx][TARGET_COL]
    imp_df = compute_feature_importance(model, X_test_fi, y_test_fi, output_dir, args.seed)

    # ── Trading backtest ──────────────────────────────────────────────────────
    backtest_metrics = run_backtest(df, predictions, args.threshold, output_dir, args.seed)

    metrics_payload = {
        "dataset_id": DATASET_ID,
        "model": args.model,
        "best_config": best_config,
        "threshold": args.threshold,
        "threshold_calibrated": bool(args.calibrate_threshold),
        "calibrate_metric": args.calibrate_metric if args.calibrate_threshold else None,
        "seed": args.seed,
        "n_rows": int(len(df)),
        "n_dates": int(len(dates)),
        "date_range": [str(dates[0]), str(dates[-1])],
        "holdout": {k: [str(v[0]), str(v[-1]), int(len(v))] for k, v in holdout.items()},
        "test_metrics": test_metrics,
        "backtest": backtest_metrics,
    }
    save_json(output_dir / "metrics.json", metrics_payload)
    joblib.dump(model, output_dir / f"model_{best_config.lower().replace(' ', '_').replace('+', 'plus')}.joblib")

    # ── Console output ────────────────────────────────────────────────────────
    n_cv_dates = len(cv_dates)
    n_test_dates = len(holdout["test"])

    print("\n=== Stage 5 Ablation ===")
    abl_summary = (
        ablation.groupby("config", sort=False)
        .agg(
            n_features=("n_features", "max"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            accuracy_mean=("accuracy", "mean"),
            f1_mean=("f1", "mean"),
        )
        .reset_index()
    )
    print(abl_summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(
        f"\n  Note: ±std is across {args.n_splits} walk-forward folds. Effective "
        f"independent samples ≈ {n_cv_dates} unique dates, not {len(df) - len(test_idx):,} "
        f"rows — all 30 VN30 tickers co-move on each date (cross-sectional dependence). "
        f"Interpret ±std as date-level uncertainty."
    )

    print("\n=== Held-out Test ===")
    print(json.dumps(test_metrics, indent=2))
    print(
        f"\n  Note: test window spans {n_test_dates} unique dates "
        f"({len(test_idx):,} rows). Effective N for significance ≈ {n_test_dates} dates."
    )

    if imp_df is not None:
        print("\n=== Feature Importance — top 10 (permutation ROC-AUC, test set) ===")
        print(imp_df.head(10).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    if backtest_metrics is not None:
        print("\n=== Backtest — test window ===")
        print(f"  {'strategy_cum_return':<30} {backtest_metrics['strategy_cum_return']:+.2%}")
        print(f"  {'bh_cum_return (VN30)':<30} {backtest_metrics['bh_cum_return']:+.2%}")
        print(f"  {'random_cum_return':<30} {backtest_metrics['random_cum_return']:+.2%}")
        print(f"  {'strategy_sharpe':<30} {backtest_metrics['strategy_sharpe']:.3f}")
        print(f"  {'bh_sharpe':<30} {backtest_metrics['bh_sharpe']:.3f}")
        print(f"  {'hit_rate':<30} {backtest_metrics['hit_rate']:.3f}")
        print(f"  {'avg_positions_per_day':<30} {backtest_metrics['avg_positions_per_day']:.1f}")

    print(f"\nSaved: {ablation_path}")
    print(f"Saved: {predictions_path}")
    print(f"Saved: {output_dir / 'metrics.json'}")
    if imp_df is not None:
        print(f"Saved: {output_dir / 'feature_importance.csv'}")
    if backtest_metrics is not None:
        print(f"Saved: {output_dir / 'backtest.csv'}")

    if test_metrics["accuracy"] > 0.60 or test_metrics["roc_auc"] > 0.65:
        print("\nLeakage audit warning: unusually high test score. Re-check split, target, and raw-price leakage.")


if __name__ == "__main__":
    main()
