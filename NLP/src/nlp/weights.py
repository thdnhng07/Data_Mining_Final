from __future__ import annotations

import math
import warnings

import pandas as pd

from .config import DEFAULT_SOURCE_CREDIBILITY, RECENCY_DECAY_TAU_DAYS
from .source_weights import SOURCE_CREDIBILITY_WEIGHTS


def normalize_source_name(source: object) -> str:
    if source is None:
        return ""
    return str(source).strip().lower()


def get_source_credibility(source: object) -> float:
    normalized_source = normalize_source_name(source)
    return float(SOURCE_CREDIBILITY_WEIGHTS.get(normalized_source, DEFAULT_SOURCE_CREDIBILITY))


def compute_recency_decay(
    publish_time: object,
    reference_time: pd.Timestamp,
    tau_days: float = RECENCY_DECAY_TAU_DAYS,
) -> float:
    if publish_time is None or pd.isna(publish_time):
        return 0.0

    publish_timestamp = pd.Timestamp(publish_time)
    reference_timestamp = pd.Timestamp(reference_time)

    if publish_timestamp.tzinfo is not None and reference_timestamp.tzinfo is None:
        reference_timestamp = reference_timestamp.tz_localize(publish_timestamp.tzinfo)
    elif publish_timestamp.tzinfo is None and reference_timestamp.tzinfo is not None:
        publish_timestamp = publish_timestamp.tz_localize(reference_timestamp.tzinfo)

    delta_days = max((reference_timestamp - publish_timestamp).total_seconds() / 86400.0, 0.0)
    return float(math.exp(-delta_days / tau_days))


def compute_weight(
    confidence: float,
    recency_decay: float,
    source_credibility: float,
) -> float:
    weight = float(confidence) * float(recency_decay) * float(source_credibility)
    return float(max(min(weight, 1.2), 0.0))


def add_article_weights(
    df: pd.DataFrame,
    reference_time: pd.Timestamp | None = None,
    tau_days: float = RECENCY_DECAY_TAU_DAYS,
) -> pd.DataFrame:
    """
    Add recency/source-based weight columns to the article-level DataFrame.

    Output columns:
    - source_credibility
    - recency_decay
    - weight
    """
    df = df.copy()

    if "confidence" not in df.columns:
        raise ValueError("Input DataFrame must contain 'confidence' before weight calculation.")

    if "publish_time" not in df.columns:
        raise ValueError("Input DataFrame must contain 'publish_time' before weight calculation.")

    if "source" not in df.columns:
        raise ValueError("Input DataFrame must contain 'source' before weight calculation.")

    if reference_time is None:
        valid_publish_times = pd.to_datetime(df["publish_time"], errors="coerce").dropna()
        if valid_publish_times.empty:
            raise ValueError("Could not derive reference_time because all publish_time values are invalid.")
        reference_time = valid_publish_times.max()
        if not math.isinf(tau_days):
            warnings.warn(
                f"reference_time auto-derived as the dataset maximum ({reference_time}). "
                "With a finite tau_days, articles near the dataset start receive lower "
                "recency_decay than they would at decision time, introducing look-ahead "
                "into the weights. Pass an explicit reference_time (e.g. the article's "
                "effective date) or keep tau_days=inf for historical batch processing.",
                UserWarning,
                stacklevel=2,
            )

    df["source_credibility"] = df["source"].apply(get_source_credibility)
    df["recency_decay"] = df["publish_time"].apply(
        lambda publish_time: compute_recency_decay(
            publish_time=publish_time,
            reference_time=reference_time,
            tau_days=tau_days,
        )
    )
    df["weight"] = [
        compute_weight(confidence, recency_decay, source_credibility)
        for confidence, recency_decay, source_credibility in zip(
            df["confidence"].tolist(),
            df["recency_decay"].tolist(),
            df["source_credibility"].tolist(),
        )
    ]

    return df
