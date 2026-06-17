"""
Feature Matrix builder — Stage 4.

Fuses TA (OHLCV + technical indicators from data/TA/ochlv.csv) with NLP
(per-article sentiment from data/nlp/articles_nlp.parquet) into a single,
leak-free per-(symbol, trading-day) table with a binary next-day direction
target (target_up).

Key design decisions (full rationale in feature_matrix_design.md):
  - TA trading-day spine; NLP left-joined.
  - Session cutoff 14:45 ICT: articles after cutoff roll to the next trading
    session, so weekend / holiday / post-close news is always on T+1.
  - Momentum computed on the SPARSE news series (NaN on no-news days), never
    on a zero-filled series.
  - Raw OBV dropped; MACD and Bollinger features scaled by close price.
  - Macro features come from a fixed domain bucket list (not top-K).

Usage:
  python feature_matrix.py
  python feature_matrix.py --start 2025-01-01 --end 2025-12-31
  python feature_matrix.py --macro-exclude-vn30
  python feature_matrix.py --output data/feature_matrix/fm_v2
  python feature_matrix.py --drop-warmup 0   # keep all rows
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Local config (same directory)
from config import (
    TA_CSV, ARTICLES_NLP, OUTPUT_DIR,
    SESSION_CUTOFF_TIME, WARMUP_DAYS, MOMENTUM_WINDOWS, MACRO_BUCKETS,
)


# ── VN30 basket (current; see TA_pipeline/ta_pipeline.py) ────────────────────
VN30_TICKERS = [
    "ACB", "BCM", "BID", "BVH", "CTG",
    "FPT", "GAS", "GVR", "HDB", "HPG",
    "MBB", "MSN", "MWG", "PLX", "POW",
    "SAB", "SHB", "SSB", "SSI", "STB",
    "TCB", "TPB", "VCB", "VHM", "VIB",
    "VIC", "VJC", "VNM", "VPB", "VRE",
]
VN30_SET = set(VN30_TICKERS)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Build the Feature Matrix (Stage 4).",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
examples:
  python feature_matrix.py
  python feature_matrix.py --start 2025-06-01 --end 2025-12-31
  python feature_matrix.py --macro-exclude-vn30
  python feature_matrix.py --output data/feature_matrix/fm_v2 --drop-warmup 0
        """,
    )
    parser.add_argument(
        "--start", default="2025-01-01", metavar="YYYY-MM-DD",
        help="Start date (inclusive). Default: 2025-01-01",
    )
    parser.add_argument(
        "--end", default=None, metavar="YYYY-MM-DD",
        help="End date (inclusive). Default: last date in TA data",
    )
    parser.add_argument(
        "--output", default=OUTPUT_DIR, metavar="DIR",
        help=f"Output directory for .parquet and .csv. Default: {OUTPUT_DIR}",
    )
    parser.add_argument(
        "--macro-exclude-vn30", action="store_true",
        help=(
            "Build macro/market features only from articles NOT tagged to any "
            "VN30 ticker, reducing collinearity with the ticker-sentiment block."
        ),
    )
    parser.add_argument(
        "--drop-warmup", type=int, default=WARMUP_DAYS, metavar="N",
        help=(
            f"Trading-day warm-up rows to drop from the head of each symbol "
            f"(ensures _7d rolling features are fully populated). Default: {WARMUP_DAYS}"
        ),
    )
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def first_trading_day_on_or_after(d, trading_days: pd.DatetimeIndex):
    """
    Snap calendar date d to the first trading day on or after it.
    Returns pd.NaT if d is beyond the last trading day in our universe.
    Handles weekends, Tet closures, and any multi-day market holiday uniformly.
    """
    i = trading_days.searchsorted(pd.Timestamp(d).normalize(), side="left")
    return trading_days[i] if i < len(trading_days) else pd.NaT


def apply_session_cutoff(
    art: pd.DataFrame, trading_days: pd.DatetimeIndex
) -> pd.DataFrame:
    """
    Compute eff_date for every article:
      1. Convert publish_time to ICT.
      2. If published after SESSION_CUTOFF_TIME, advance decision date by 1 day.
      3. Snap decision date to the first trading day on or after it.

    Articles that fall after the last trading day in our window are dropped.
    """
    cutoff = pd.Timestamp(SESSION_CUTOFF_TIME).time()

    local = art["publish_time"].dt.tz_convert("Asia/Ho_Chi_Minh")
    after_close = local.dt.time > cutoff
    decision_day = (
        local.dt.tz_localize(None).dt.normalize()
        + pd.to_timedelta(after_close.astype(int), "D")
    )

    art = art.copy()
    art["eff_date"] = decision_day.apply(
        lambda d: first_trading_day_on_or_after(d, trading_days)
    )
    return art.dropna(subset=["eff_date"])


def days_since_news_series(group: pd.DataFrame) -> pd.Series:
    """
    Per-symbol helper: count trading days elapsed since the last news day.
    0 on a news day, 1 the next trading day with no news, etc.
    Assumes the group is already sorted by date ascending.
    """
    counts, c = [], 0
    for h in group["has_news"].values:
        c = 0 if h else c + 1
        counts.append(c)
    return pd.Series(counts, index=group.index, dtype="int16")


# ─────────────────────────────────────────────────────────────────────────────
# Stage helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_ta(args) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Load TA CSV, normalize dates, filter range, derive trading calendar."""
    log = logging.getLogger(__name__)
    log.info("Loading TA data …")

    ta = pd.read_csv(TA_CSV)
    ta["symbol"] = ta["symbol"].str.upper().str.strip()
    ta["date"]   = pd.to_datetime(ta["time"]).dt.normalize()
    ta = ta.drop(columns=["time"])

    ta = ta[ta["date"] >= pd.Timestamp(args.start)]
    if args.end:
        ta = ta[ta["date"] <= pd.Timestamp(args.end)]

    ta = ta.sort_values(["symbol", "date"]).reset_index(drop=True)
    trading_days = pd.DatetimeIndex(sorted(ta["date"].unique()))

    log.info(
        f"TA: {len(ta):,} rows | {ta['symbol'].nunique()} tickers | "
        f"{trading_days[0].date()} → {trading_days[-1].date()}"
    )
    return ta, trading_days


def load_and_prep_articles(trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Load articles_nlp, compute inverse-cardinality ticker_share, apply session
    cutoff, and return the prepped DataFrame (still one row per article).
    """
    log = logging.getLogger(__name__)
    log.info("Loading articles_nlp …")

    art = pd.read_parquet(ARTICLES_NLP)
    art = art.dropna(subset=["publish_time"])

    # Inverse-cardinality weight: articles about many tickers share credit
    art["n_tickers"]    = art["related_tickers"].str.len().clip(lower=1)
    art["ticker_share"] = 1.0 / art["n_tickers"]
    art["w_eff"]        = art["weight"] * art["ticker_share"]

    log.info("Applying session cutoff …")
    art = apply_session_cutoff(art, trading_days)

    log.info(f"Articles after cutoff snap: {len(art):,}")
    return art


def build_macro_block(art: pd.DataFrame, macro_exclude_vn30: bool) -> pd.DataFrame:
    """
    Build market-wide and per-topic-bucket sentiment features, broadcast by date.

    Columns produced:
      market_sent_mean, market_article_count
      macro_{bucket}_sent, macro_{bucket}_n  for each bucket in MACRO_BUCKETS
    """
    log = logging.getLogger(__name__)
    log.info("Building macro/topic block …")

    art_m = art.copy()
    if macro_exclude_vn30:
        art_m = art_m[
            art_m["related_tickers"].apply(
                lambda ts: not any(t.upper() in VN30_SET for t in (ts or []))
            )
        ]

    # Market-wide
    market = (
        art_m.groupby("eff_date", sort=False)
        .agg(market_sent_mean=("score", "mean"),
             market_article_count=("score", "count"))
        .reset_index()
        .rename(columns={"eff_date": "date"})
    )

    # Per-bucket (topic_label_readable is absent when GPT topics were not run)
    if "topic_label_readable" not in art_m.columns:
        log.warning("topic_label_readable missing — macro bucket features will be 0.")
        art_m = art_m.copy()
        art_m["topic_label_readable"] = "unknown"
    art_buckets = art_m[art_m["topic_label_readable"].isin(MACRO_BUCKETS)]
    if not art_buckets.empty:
        bucket_grp = (
            art_buckets.groupby(["eff_date", "topic_label_readable"], sort=False)
            .agg(sent=("score", "mean"), n=("score", "count"))
            .reset_index()
        )
        macro_wide = bucket_grp.pivot_table(
            index="eff_date", columns="topic_label_readable",
            values=["sent", "n"], fill_value=0,
        )
        # Flatten MultiIndex: ("sent","banking_finance") → macro_banking_finance_sent
        macro_wide.columns = [
            f"macro_{bucket}_{stat}" for stat, bucket in macro_wide.columns
        ]
        macro_wide = macro_wide.reset_index().rename(columns={"eff_date": "date"})
    else:
        macro_wide = pd.DataFrame(columns=["date"])

    # Guarantee all bucket columns exist (0 for buckets absent from the data)
    for bucket in MACRO_BUCKETS:
        for suffix in ("sent", "n"):
            col = f"macro_{bucket}_{suffix}"
            if col not in macro_wide.columns:
                macro_wide[col] = 0.0

    macro = market.merge(macro_wide, on="date", how="outer").sort_values("date")
    return macro


def build_ticker_nlp_block(art: pd.DataFrame) -> pd.DataFrame:
    """
    Explode articles to one row per (article × ticker), then aggregate to
    per-(symbol, eff_date) NLP features.

    Returned columns:
      symbol, eff_date (→ renamed to date when joining)
      sent_mean, sent_min, sent_max, sent_weighted
      neg_ratio, pos_ratio
      article_count, article_count_excl, article_count_shared, article_count_log
      dominant_topic_label, top_keyword
    """
    log = logging.getLogger(__name__)
    log.info("Exploding articles by ticker …")

    art_exp = (
        art.explode("related_tickers")
           .rename(columns={"related_tickers": "symbol"})
           .copy()
    )
    art_exp["symbol"] = art_exp["symbol"].astype(str).str.upper().str.strip()
    art_exp = art_exp[
        art_exp["symbol"].notna()
        & art_exp["symbol"].ne("")
        & art_exp["symbol"].isin(VN30_SET)
    ]

    log.info(f"Ticker-exploded rows: {len(art_exp):,}")

    # ── Core aggregations ─────────────────────────────────────────────────────
    g = art_exp.groupby(["symbol", "eff_date"], sort=False)

    agg = g.agg(
        sent_mean          = ("score",     "mean"),
        sent_min           = ("score",     "min"),
        sent_max           = ("score",     "max"),
        neg_ratio          = ("label",     lambda s: (s == "negative").mean()),
        pos_ratio          = ("label",     lambda s: (s == "positive").mean()),
        article_count      = ("score",     "count"),
        article_count_excl = ("n_tickers", lambda s: (s == 1).sum()),
    ).reset_index()
    agg["article_count_shared"] = agg["article_count"] - agg["article_count_excl"]
    agg["article_count_log"]    = np.log1p(agg["article_count"])

    # ── Weighted sentiment: Σ(score × w_eff) / Σ(w_eff) ─────────────────────
    art_exp["score_x_w"] = art_exp["score"] * art_exp["w_eff"]
    w_num     = art_exp.groupby(["symbol", "eff_date"])["score_x_w"].sum()
    w_den_raw = art_exp.groupby(["symbol", "eff_date"])["w_eff"].sum()
    n_under   = (w_den_raw <= 1e-30).sum()
    if n_under:
        log.warning(
            f"{n_under} (symbol, date) groups have underflowed weights — "
            f"sent_weighted set to NaN (→ 0 after fill). "
            f"Check NLP weight computation (recency_decay may be near zero)."
        )
    sent_w = (
        (w_num / w_den_raw.clip(lower=1e-10))
        .where(w_den_raw > 1e-30, np.nan)
        .rename("sent_weighted")
        .reset_index()
    )
    agg = agg.merge(sent_w, on=["symbol", "eff_date"], how="left")

    # ── Dominant topic: topic_label_readable of the highest-weight article ────
    if "topic_label_readable" in art_exp.columns:
        dom = (
            art_exp.sort_values("weight", ascending=True)
                   .groupby(["symbol", "eff_date"])["topic_label_readable"]
                   .last()                               # last after asc sort = highest weight
                   .rename("dominant_topic_label")
                   .reset_index()
        )
        agg = agg.merge(dom, on=["symbol", "eff_date"], how="left")
    else:
        agg["dominant_topic_label"] = "none"

    # ── Top keyword: most frequent keyword across the day's articles ──────────
    kw_long = (
        art_exp[["symbol", "eff_date", "keywords"]]
        .explode("keywords")
        .dropna(subset=["keywords"])
    )
    kw_long = kw_long[kw_long["keywords"].astype(str).ne("")]
    if not kw_long.empty:
        kw_counts = (
            kw_long.groupby(["symbol", "eff_date", "keywords"], sort=False)
            .size()
            .reset_index(name="cnt")
        )
        top_kw = (
            kw_counts.sort_values("cnt", ascending=False)
                     .drop_duplicates(subset=["symbol", "eff_date"])
                     .rename(columns={"keywords": "top_keyword"})
            [["symbol", "eff_date", "top_keyword"]]
        )
    else:
        top_kw = pd.DataFrame(columns=["symbol", "eff_date", "top_keyword"])

    agg = agg.merge(top_kw, on=["symbol", "eff_date"], how="left")

    return agg.rename(columns={"eff_date": "date"})


# ─────────────────────────────────────────────────────────────────────────────
# Main build function
# ─────────────────────────────────────────────────────────────────────────────

def build(args) -> pd.DataFrame:
    log = logging.getLogger(__name__)

    # ── 1. TA ─────────────────────────────────────────────────────────────────
    ta, trading_days = load_ta(args)

    # ── 2. Articles ───────────────────────────────────────────────────────────
    art = load_and_prep_articles(trading_days)

    # ── 3. NLP blocks ─────────────────────────────────────────────────────────
    macro      = build_macro_block(art, args.macro_exclude_vn30)
    ticker_nlp = build_ticker_nlp_block(art)

    # ── 4. Join onto TA spine ─────────────────────────────────────────────────
    log.info("Joining onto TA spine …")
    fm = ta.merge(ticker_nlp, on=["symbol", "date"], how="left")
    fm = fm.merge(macro,      on="date",              how="left")
    fm = fm.sort_values(["symbol", "date"]).reset_index(drop=True)

    # ── 5. Engineered TA features ─────────────────────────────────────────────
    log.info("Engineering TA features …")

    close = fm["close"].replace(0, np.nan)

    fm["macd_pct"]        = fm["macd"]        / close
    fm["macd_signal_pct"] = fm["macd_signal"] / close
    fm["macd_hist_pct"]   = fm["macd_hist"]   / close

    bb_range   = (fm["bb_upper"] - fm["bb_lower"]).replace(0, np.nan)
    fm["bb_pct"] = (fm["close"] - fm["bb_lower"]) / bb_range   # 0=at lower, 1=at upper

    fm["volume_log"] = np.log1p(fm["volume"])

    fm["obv_chg_1d"] = fm.groupby("symbol", sort=False)["obv"].diff()
    fm["obv_chg_1d"] = fm["obv_chg_1d"].fillna(0.0)

    # Raw OBV is cumulative from an arbitrary base → not comparable across tickers
    fm = fm.drop(columns=["obv"])

    # ── 6. Target ─────────────────────────────────────────────────────────────
    log.info("Computing target_up …")
    # Build next_close first so we can explicitly mask missing values.
    # NaN > x evaluates to False (not NA) in pandas, so comparing directly
    # and casting to Int8 would silently label the last row per symbol as DOWN.
    next_close = fm.groupby("symbol", sort=False)["close"].shift(-1)
    fm["target_up"] = (
        (next_close > fm["close"])
        .astype("Int8")
        .where(next_close.notna())   # last row per symbol → pd.NA → dropped later
    )

    # ── 7. Metadata ───────────────────────────────────────────────────────────
    log.info("Computing has_news / days_since_news …")
    fm["has_news"] = fm["article_count"].notna().astype("int8")

    # Build days_since_news without groupby.apply (avoid pandas index-column conflict)
    dsn_parts = []
    for _, grp in fm.groupby("symbol", sort=False):
        c, vals = 0, []
        for h in grp["has_news"].values:
            c = 0 if h else c + 1
            vals.append(c)
        dsn_parts.append(pd.Series(vals, index=grp.index, dtype="int16"))
    fm["days_since_news"] = pd.concat(dsn_parts)

    # ── 8. Momentum (on the SPARSE series — NaN where no news) ───────────────
    log.info("Computing momentum features …")
    sparse = fm["sent_weighted"]   # NaN on no-news days; intentionally not zero-filled

    for w in MOMENTUM_WINDOWS:
        fm[f"sent_w_mean_{w}d"] = (
            sparse.groupby(fm["symbol"]).transform(
                lambda s: s.rolling(w, min_periods=1).mean()
            )
        )
        cnt = fm["article_count"].fillna(0)
        rm  = cnt.groupby(fm["symbol"]).transform(lambda s: s.rolling(w).mean())
        rs  = cnt.groupby(fm["symbol"]).transform(lambda s: s.rolling(w).std())
        # vol_z: 0 when std is zero (sparse ticker — avoids divide-by-zero)
        fm[f"vol_z_{w}d"] = ((cnt - rm) / (rs + 1e-9)).where(rs > 0, 0.0)

    fm["has_news_7d"] = fm["sent_w_mean_7d"].notna().astype("int8")
    fm["sent_accel"]  = fm["sent_w_mean_3d"].fillna(0) - fm["sent_w_mean_7d"].fillna(0)

    # ── 9. Fill levels (signed sentiment → 0 = neutral on no-news days) ──────
    log.info("Filling no-news days with neutrals …")
    level_cols = [
        "sent_mean", "sent_weighted", "sent_min", "sent_max",
        "pos_ratio", "neg_ratio",
        "article_count", "article_count_excl", "article_count_shared",
        "article_count_log",
        "sent_w_mean_3d", "sent_w_mean_7d",
    ]
    for col in level_cols:
        if col in fm.columns:
            fm[col] = fm[col].fillna(0.0)

    # Macro / market columns: 0 on days with no news coverage at all
    macro_cols = [c for c in fm.columns
                  if c.startswith("macro_") or c.startswith("market_")]
    fm[macro_cols] = fm[macro_cols].fillna(0.0)

    # TA-derived engineered columns: fill residual NaN from degenerate windows
    fm["bb_pct"] = fm["bb_pct"].fillna(0.5)        # missing BB range → mid
    for col in ["macd_pct", "macd_signal_pct", "macd_hist_pct"]:
        fm[col] = fm[col].fillna(0.0)

    # Categorical / string
    fm["dominant_topic_label"] = (
        fm["dominant_topic_label"].fillna("none").astype("category")
    )
    fm["top_keyword"] = fm["top_keyword"].fillna("none")

    # ── 10. Drop last row per symbol (no T+1) and warm-up rows ───────────────
    log.info(
        f"Dropping: last row per symbol (no target) "
        f"+ first {args.drop_warmup} warm-up rows …"
    )
    fm = fm.dropna(subset=["target_up"])
    fm["target_up"] = fm["target_up"].astype("int8")

    if args.drop_warmup > 0:
        # cumcount gives 0-based position within each symbol — keep rows ≥ drop_warmup
        keep = fm.groupby("symbol", sort=False).cumcount() >= args.drop_warmup
        fm = fm[keep]

    fm = fm.reset_index(drop=True)

    # ── 11. Column ordering ───────────────────────────────────────────────────
    key_cols     = ["symbol", "date"]
    meta_cols    = ["has_news", "days_since_news"]
    target_col   = ["target_up"]
    ta_raw       = ["open", "high", "low", "close", "volume"]
    ta_bounded   = ["rsi", "return_1d", "return_5d"]
    ta_scaled    = ["macd", "macd_signal", "macd_hist",
                    "bb_upper", "bb_lower", "bb_middle"]
    ta_eng       = ["macd_pct", "macd_signal_pct", "macd_hist_pct",
                    "bb_pct", "volume_log", "obv_chg_1d"]
    sent_cols    = ["sent_mean", "sent_weighted", "sent_min", "sent_max",
                    "pos_ratio", "neg_ratio",
                    "article_count", "article_count_excl",
                    "article_count_shared", "article_count_log"]
    momentum_cols = [f"sent_w_mean_{w}d" for w in MOMENTUM_WINDOWS] + \
                    ["has_news_7d", "sent_accel"] + \
                    [f"vol_z_{w}d" for w in MOMENTUM_WINDOWS]
    market_cols  = ["market_sent_mean", "market_article_count"]
    bucket_cols  = sorted(c for c in fm.columns if c.startswith("macro_"))
    tag_cols     = ["dominant_topic_label", "top_keyword"]

    ordered = (
        key_cols + meta_cols + target_col
        + ta_raw + ta_bounded + ta_scaled + ta_eng
        + sent_cols + momentum_cols
        + market_cols + bucket_cols
        + tag_cols
    )
    # Only keep columns that actually exist (guards against optional features)
    ordered = [c for c in ordered if c in fm.columns]
    extra   = [c for c in fm.columns if c not in ordered]   # catch any stragglers
    fm = fm[ordered + extra]

    # ── 12. Sanity assertions ─────────────────────────────────────────────────
    log.info("Running sanity checks …")
    nan_counts = fm.isnull().sum()
    nan_cols   = nan_counts[nan_counts > 0]
    if not nan_cols.empty:
        log.warning(f"Columns with residual NaNs:\n{nan_cols.to_string()}")
    else:
        log.info("✓ No NaNs found.")

    inf_cols = {
        c for c in fm.select_dtypes(include="number").columns
        if np.isinf(fm[c]).any()
    }
    if inf_cols:
        log.warning(f"Columns with non-finite values: {inf_cols}")
    else:
        log.info("✓ No non-finite values found.")

    up_rate = fm["target_up"].mean()
    if not (0.35 < up_rate < 0.65):
        log.warning(f"target_up rate {up_rate:.3f} is outside the expected 0.35–0.65 range.")
    else:
        log.info(f"✓ target_up rate: {up_rate:.3f}")

    # ── 13. Write output ──────────────────────────────────────────────────────
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = out_dir / "feature_matrix.parquet"
    csv_path     = out_dir / "feature_matrix.csv"

    fm.to_parquet(parquet_path, index=False)
    fm.to_csv(csv_path, index=False)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print("FEATURE MATRIX — DONE")
    print("=" * 62)
    print(f"Shape            : {fm.shape[0]:,} rows × {fm.shape[1]} columns")
    print(f"Tickers          : {fm['symbol'].nunique()}")
    print(f"Date range       : {fm['date'].min().date()} → {fm['date'].max().date()}")
    print(f"has_news rate    : {fm['has_news'].mean():.3f}")
    print(f"target_up rate   : {up_rate:.3f}")
    zero_news = sorted(
        fm.groupby("symbol")["has_news"].max()
          .pipe(lambda s: s[s == 0].index.tolist())
    )
    if zero_news:
        print(f"Zero-news tickers: {zero_news}  (TA-only; all NLP features are 0)")
    print(f"Saved to         : {parquet_path}")
    print(f"              and  {csv_path}")

    print("\nSample (first 3 rows, selected columns):")
    sample_cols = [
        "symbol", "date", "close", "rsi", "macd_pct",
        "sent_weighted", "pos_ratio", "sent_accel",
        "has_news", "days_since_news", "target_up",
    ]
    print(fm[[c for c in sample_cols if c in fm.columns]].head(3).to_string(index=False))
    print("=" * 62)

    return fm


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    args = parse_args()
    build(args)
