# Feature Matrix — Design Document (Stage 4)

## Context
Stages 1–3 produce two independent streams: **TA** (`data/TA/ochlv.csv` — daily OHLCV + technical
indicators per VN30 ticker) and **NLP** (`data/nlp/` — per-article sentiment, plus
ticker-daily and topic-daily aggregates). The prediction model (Stage 5, `Predict Pipeline/`)
needs a single, model-ready table. This document defines **Stage 4: the Feature Matrix** — a
leak-free, per-`(ticker, trading-day)` table that fuses price/technical features with
news-sentiment features and a next-day direction target.

Decisions locked with the user:
- **Target:** binary direction — `target_up = 1` if next trading day's close > today's close.
- **Temporal alignment:** features known by an article's *session cutoff* (~14:45 ICT, just before
  the 15:00 close) on day `T` predict the move into `T+1`. Anything after the cutoff, on a weekend,
  or on a holiday snaps forward to the next trading session.
- **Row spine:** TA trading days are the spine; NLP is left-joined; missing-news cells are
  neutral-filled with a `has_news` flag (levels only — *not* momentum).
- **NLP features:** ticker-daily sentiment + rolling momentum + macro/topic market features +
  per-article keyword/topic tags (all four).

## Revision log (v2 — corrections folded in from review)
- **Must-fix:** session cutoff so post-close news rolls to next day (#1); momentum computed on the
  *sparse* news series, never zero-filled (#2); `vol_z` divide-by-zero guard (#3); MACD scaled
  per-ticker (#5); warm-up drop = 7 trading days, fixing the lag-7 off-by-one (#9); raw `obv`
  dropped from model features (#10); §2.5 shortcut rewritten to reuse the trading-day snap so
  multi-day holidays (Tet) are handled (#12).
- **Adopted with a variation:** optional macro aggregation that *excludes* VN30-tagged articles to
  cut collinearity (#7); macro topic buckets come from a **fixed domain list**, not a data-driven
  top-K, removing distribution leakage (#8); `article_count` split into exclusive/shared plus
  inverse-cardinality weighting for "mentions vs aboutness" (#11).
- **Documented as known limitations (§7):** point-in-time / survivorship of the VN30 spine (#4);
  sample size & cross-sectional dependence → CV methodology (#6, new §5); macro↔ticker collinearity
  residual (#7); mentions-vs-aboutness residual (#11); NLP-score validity assumption & why
  pipeline-level target leakage is low here (Q-A).
- **New:** §5 Data Adequacy & Validation; §6 Baselines & Ablation Gate (Q-B).

---

## 0. Inputs (verified against the actual files)

| Input | Path | Grain | Rows | Key columns | Date range |
|---|---|---|---|---|---|
| TA OHLCV+indicators | `data/TA/ochlv.csv` | (symbol, day) | 16,591 | `symbol, time, open, high, low, close, volume, rsi, macd, macd_signal, macd_hist, bb_upper, bb_lower, bb_middle, obv, return_1d, return_5d` | ~2024-02 → 2026-05 |
| NLP per-article | `data/nlp/articles_nlp.parquet` | article | 30,855 | `article_id, source, publish_time(tz), date, language, related_tickers[], score, label, signal, confidence, weight, keywords[], topic_id, topic, topic_keywords[], topic_label_readable` | 2025-01 → 2026-05-18 |
| NLP ticker-daily | `data/nlp/ticker_daily.parquet` | (ticker, date) | 9,530 | `ticker, date, sentiment_mean, sentiment_min, sentiment_max, article_count, negative_ratio, positive_ratio, weighted_sentiment` | 2025-01-01 → 2026-05-18 |
| NLP topic-daily | `data/nlp/topic_daily.parquet` | (topic, date) | 25,714 | `topic_id, topic, date, sentiment_mean, …, article_count, …, topic_label_readable, topic_keywords` | 2025-01-01 → 2026-05-18 |

**Data-quality facts that shape the design:**
1. **Sentiment score `score`** is signed, ~`[-1, 1]`; `label ∈ {negative, neutral, positive}`.
2. **Ticker universe mismatch.** TA uses the *current* VN30 (30 tickers). NLP `ticker_daily` has
   30 tickers from a *different* basket (contains `EIB, KDH, NVL, PDR`; missing `ACB`, etc.) — the
   same root cause as the point-in-time issue in §7. The left-join on the TA spine keeps TA's 30;
   non-matching NLP tickers are dropped; TA tickers with no news get `has_news=0`.
3. **Date overlap.** Usable sentiment exists only from **2025-01-01**. TA before that has no news.
4. **Sparsity.** Many `related_tickers` lists are empty → most VN30 ticker-days have no
   ticker-specific news. The macro/topic block exists partly to cover this.

---

## 1. Structure of the Feature Matrix

- **Grain:** exactly one row per `(symbol, date)` where `date` is a **trading day** from TA.
- **Sort order:** `(symbol, date)` ascending. Rolling/target ops run within each `symbol`.
- **Range:** restrict to `date >= 2025-01-01` (sentiment-available window); configurable.

### Column schema (grouped by block)

**Keys & metadata**

| Column | Type | Notes |
|---|---|---|
| `symbol` | str | VN30 ticker (TA spine) |
| `date` | date | trading day `T` |
| `has_news` | int8 | 1 if ≥1 article mapped to `(symbol, T)`, else 0 |
| `days_since_news` | int16 | trading days since this symbol's last news day (0 on a news day) |

**Target**

| Column | Type | Definition |
|---|---|---|
| `target_up` | int8 | `1` if `close[T+1] > close[T]` within the same `symbol`, else `0`. Last day per symbol → dropped (no `T+1`). |

**TA block** (from `ochlv.csv`)

| Group | Columns | Treatment |
|---|---|---|
| Bounded / stationary — use directly | `rsi` (0–100), `return_1d`, `return_5d` | model features as-is |
| Price-scaled — **need per-ticker scaling** | `open, high, low, close, volume, macd, macd_signal, macd_hist, bb_upper, bb_lower, bb_middle` | kept for target/scaling; flagged `scale_per_ticker`; not fed raw to a pooled model |
| Engineered stationary replacements | `macd_pct=macd/close`, `macd_signal_pct`, `macd_hist_pct`, `bb_pct=(close-bb_lower)/(bb_upper-bb_lower)`, `volume_log=log1p(volume)`, `obv_chg_1d=obv.diff()` per symbol | model features |

> Raw `obv` is **dropped** from model features (cumulative from an arbitrary base, not cross-ticker
> comparable in a pooled model). `macd*` were previously mis-labeled "bounded" — they're in price
> units and scale with price level, so they get the same `_pct` treatment as OHLC (#5).

**Sentiment block** (ticker-daily, news mapped to trading day `T`)

| Column | Source |
|---|---|
| `sent_mean` | mean `score` over the day's articles for this ticker |
| `sent_weighted` | weight-averaged `score`, weight = `article_weight × ticker_share` (see §2.3) |
| `sent_min`, `sent_max` | `min`/`max` `score` |
| `pos_ratio`, `neg_ratio` | share of `label==positive` / `==negative` |
| `article_count_excl` | # articles whose `related_tickers == [this ticker]` (about this name only) |
| `article_count_shared` | # articles mentioning this ticker alongside others |
| `article_count` | `excl + shared` (kept for continuity; interpret with §7 caveat) |
| `article_count_log` | `log1p(article_count)` |

> Level features above are **zero-filled** on no-news days (signed `score`, 0 = neutral) and gated by
> `has_news` / `days_since_news`. Momentum (below) is **not** computed off these zero-fills (#2).

**Momentum block** (per symbol over trading days; computed on the *sparse* news series; causal, ≤ `T`)

| Column | Definition |
|---|---|
| `sent_w_mean_3d`, `sent_w_mean_7d` | mean of `sent_weighted` over **news-present** days within the last 3 / 7 trading days (`rolling(min_periods=1)` on a NaN-where-no-news series); NaN→0 with a `has_news_7d` flag |
| `has_news_7d` | 1 if any news in the last 7 trading days |
| `sent_accel` | `sent_w_mean_3d − sent_w_mean_7d` (short-vs-long; replaces the phantom lag-7 delta) |
| `vol_z_3d`, `vol_z_7d` | `(article_count − roll_mean_N) / (roll_std_N + ε)`; if `roll_std_N==0` → `0`. ε guards sparse tickers (#3) |

**Macro/topic market block** (topic-daily, broadcast to every symbol on date `T`)

Buckets `L` come from a **fixed domain list** aligned to `Web_Scrape/config/macro_keywords.py`
(e.g. `banking, interest_rate, real_estate, energy_commodities, fed, fx`), *not* a data-driven
top-K (#8). Optional `--macro-exclude-vn30` computes these only from articles **not** tagged to any
VN30 ticker, reducing overlap with the ticker block (#7).

| Column pattern | Source |
|---|---|
| `macro_{L}_sent` | mean sentiment of bucket `L` on date `T` (market-wide) |
| `macro_{L}_n` | article count of bucket `L` on date `T` |
| `market_sent_mean` | mean sentiment over all articles on date `T` |
| `market_article_count` | total articles on date `T` |

**Per-article keyword/topic tags** (aggregated to `(symbol, T)`)

| Column | Definition |
|---|---|
| `dominant_topic_label` | `topic_label_readable` of the highest-`weight` article (categorical; encode downstream) |
| `top_keyword` | most frequent keyword across the day's articles (optional; high cardinality) |

---

## 2. How It Is Constructed

Source of truth: build from **`articles_nlp.parquet`** (per-article), re-keying each article to its
*effective trading day*. This yields ticker-daily, momentum, macro, and tag blocks consistently and
leak-free. `ticker_daily.parquet` / `topic_daily.parquet` are convenience tables usable as a faster
approximation (§2.5).

### 2.1 Load, normalize keys, and per-mention weight
```python
ta = pd.read_csv("data/TA/ochlv.csv")
ta["symbol"] = ta["symbol"].str.upper()
ta["date"]   = pd.to_datetime(ta["time"]).dt.normalize()        # drop 07:00:00 time-of-day

art = pd.read_parquet("data/nlp/articles_nlp.parquet")
art["n_tickers"]    = art["related_tickers"].str.len().clip(lower=1)
art["ticker_share"] = 1.0 / art["n_tickers"]                    # inverse-cardinality (#11)
art = art.explode("related_tickers").rename(columns={"related_tickers": "symbol"})
art["symbol"] = art["symbol"].astype(str).str.upper().str.strip()
art = art[art["symbol"].ne("") & art["symbol"].notna()]
```

### 2.2 Trading calendar + session cutoff + weekend / holiday news  ← (your question, corrected #1)
Trading days = the dates that actually appear in TA. Each article snaps to the first trading day on
or after its **decision date**, where the decision date rolls to the next calendar day if the
article was published after the session cutoff:

```python
SESSION_CUTOFF = pd.Timestamp("14:45").time()           # ~15 min before the 15:00 close
trading_days   = pd.DatetimeIndex(sorted(ta["date"].unique()))

def first_trading_day_on_or_after(d):                    # handles weekends AND multi-day Tet
    i = trading_days.searchsorted(pd.Timestamp(d).normalize(), side="left")
    return trading_days[i] if i < len(trading_days) else pd.NaT

local        = art["publish_time"].dt.tz_convert("Asia/Ho_Chi_Minh")   # keep tz, don't strip
after_close  = local.dt.time > SESSION_CUTOFF
decision_day = local.dt.tz_localize(None).dt.normalize() + pd.to_timedelta(after_close.astype(int), "D")
art["eff_date"] = decision_day.map(first_trading_day_on_or_after)
art = art.dropna(subset=["eff_date"])
```

**Weekend / holiday / after-close behavior.** Sat/Sun, Tet (4–6 day closures), and any
post-14:45 article all snap to the **next session** — the first time the market can react. A
weekday article published before the cutoff stays on its own day. Equivalently, the news attached to
trading day `T` is the window `(previous session's cutoff, T's cutoff]`; for a Monday that absorbs
the whole weekend, for the first day after Tet it absorbs the whole holiday.

**Why leak-free.** Everything in day `T`'s row was public by `T`'s 14:45 cutoff; the target is the
`T → T+1` close move, strictly later — and tradeable at `T`'s close. Weekend/holiday news therefore
predicts the first-session-after → next-session move.

**Known limitation (called out).** The Friday-close→Monday-close *gap* itself — which weekend news
arguably drives — is the *target* of Friday's row, but Friday's features can't see the weekend news.
Modeling that overnight gap cleanly needs intraday bars we don't have. Acceptable for v1.

### 2.3 Build the NLP blocks (keyed on `eff_date`)
```python
art["w_eff"] = art["weight"] * art["ticker_share"]
g = art.groupby(["symbol", "eff_date"])
ticker_daily = g.agg(
    sent_mean=("score", "mean"),
    sent_min=("score", "min"),
    sent_max=("score", "max"),
    neg_ratio=("label", lambda s: (s == "negative").mean()),
    pos_ratio=("label", lambda s: (s == "positive").mean()),
    article_count=("score", "count"),
).reset_index()
# sent_weighted = Σ(score·w_eff)/Σ(w_eff); article_count_excl from n_tickers==1; shared = rest
```
Macro block: from the **fixed bucket list**, group `art` (optionally excluding rows with any VN30
tag) by `(eff_date, topic_label_readable)` → mean `score`, count → pivot wide → join on `date` only.
`market_*` = same without the topic split.

### 2.4 Assemble, target, momentum, fill
```python
fm = ta.merge(ticker_daily, left_on=["symbol", "date"],
              right_on=["symbol", "eff_date"], how="left")        # TA spine, left-join NLP
fm = fm.merge(macro_wide, on="date", how="left").sort_values(["symbol", "date"])

# target: next trading day's direction, per symbol
fm["target_up"] = (fm.groupby("symbol")["close"].shift(-1) > fm["close"]).astype("int8")

# metadata
fm["has_news"]        = fm["article_count"].notna().astype("int8")
fm["days_since_news"] = days_since_last_news(fm)                  # per symbol, over trading days

# momentum on the SPARSE series (NaN where no news) — NOT on a zero-filled column (#2)
sparse = fm["sent_weighted"]                                     # NaN on no-news days
for w in (3, 7):
    fm[f"sent_w_mean_{w}d"] = sparse.groupby(fm["symbol"]).transform(
        lambda s: s.rolling(w, min_periods=1).mean())
    cnt = fm["article_count"].fillna(0)
    rm  = cnt.groupby(fm["symbol"]).transform(lambda s: s.rolling(w).mean())
    rs  = cnt.groupby(fm["symbol"]).transform(lambda s: s.rolling(w).std())
    fm[f"vol_z_{w}d"] = ((cnt - rm) / (rs + 1e-9)).where(rs > 0, 0.0)
fm["has_news_7d"] = (fm["sent_w_mean_7d"].notna()).astype("int8")
fm["sent_accel"]  = fm["sent_w_mean_3d"].fillna(0) - fm["sent_w_mean_7d"].fillna(0)

# fill LEVELS only (signed score, 0 = neutral); momentum means NaN→0 (gated by has_news_7d)
level_cols = ["sent_mean","sent_weighted","sent_min","sent_max","pos_ratio","neg_ratio",
              "article_count","article_count_excl","article_count_shared",
              "sent_w_mean_3d","sent_w_mean_7d"]
fm[level_cols] = fm[level_cols].fillna(0.0)
```

### 2.5 Optional shortcut (corrected for holidays #12)
Instead of recomputing from the per-article file, snap `ticker_daily.parquet`'s calendar `date` with
the **same** `first_trading_day_on_or_after`, then re-aggregate rows that collapse onto the same
session (sum counts, weight-average means). `searchsorted` collapses any-length gap (Tet included),
so there is no "weekend-only" special case. `min`/`max` become approximate — the per-article path
(§2.3) is exact and preferred.

---

## 3. How the Output Is Constructed
- **Format:** Parquet (preserves dtypes) + a CSV mirror for eyeballing.
  - `data/feature_matrix/feature_matrix.parquet` and `…/feature_matrix.csv`
- **Sort:** `(symbol, date)`.
- **Row policy:**
  - Drop the last row per `symbol` (`target_up` undefined).
  - Drop the **first 7 trading days per symbol** so all rolling/`_7d` features are fully defined
    (fixes the lag-7 off-by-one #9); configurable.
  - Keep `has_news=0` rows — real trading days; the flags let the model condition on them.
- **NaN policy:** after the fills above, assert zero NaNs and **zero non-finite** `vol_z` values.
- **Dtypes:** floats for features, `int8`/`int16` for flags/counts, `category` for
  `dominant_topic_label`. Price-scaled columns carry a `scale_per_ticker` marker for Stage 5.

Sample (illustrative):

| symbol | date | close | rsi | macd_pct | sent_weighted | pos_ratio | article_count | sent_accel | macro_banking_sent | has_news | days_since_news | target_up |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FPT | 2025-03-10 | 132.5 | 58.2 | 0.0031 | 0.62 | 0.75 | 4 | 0.08 | 0.18 | 1 | 0 | 1 |
| FPT | 2025-03-11 | 131.0 | 55.1 | 0.0030 | 0.00 | 0.00 | 0 | 0.05 | 0.05 | 0 | 1 | 0 |

---

## 4. Which Features Are Included (and why)

**From TA — see the §1 grouped table.** Bounded/stationary used directly (`rsi`, returns);
price-scaled columns get `_pct`/`_log` engineered replacements and a per-ticker-scaling flag;
**MACD is scaled** (it is *not* bounded #5); **raw `obv` dropped** (#10).

**From NLP — all four blocks:**
- **Ticker-daily sentiment** — core per-stock signal; `article_count` now split exclusive/shared and
  sentiment weighted by inverse mention-cardinality (#11).
- **Rolling momentum** — computed on the sparse news series, so "silence" no longer fabricates decay
  or reversals (#2); `vol_z` guarded against zero-variance windows (#3).
- **Macro/topic market features** — fixed domain buckets (#8), optional VN30-exclusion (#7); main
  coverage for ticker-days with no direct news.
- **Keyword/topic tags** — `dominant_topic_label` (+ optional `top_keyword`); raw keyword lists not
  exploded into the matrix.

**Deliberately excluded:** raw text (`text_for_*`, `title`), `topic_id`/`topic` (use readable label),
`language` (v1 `vi`), per-article `weight`/`confidence` (folded into `sent_weighted`), raw `obv`.

---

## 5. Data Adequacy & Validation Methodology (new — #6)
- **Size:** ~30 tickers × ~340 trading days − warm-up/last ≈ **~10k rows**. Workable for a
  regularized gradient-boosted tree; tight for anything higher-capacity.
- **Dependence is the real constraint.** Rows are heavily cross-sectionally correlated (all VN30 in
  one concentrated market), so effective independent samples ≪ 10k. **Never random-split.** Use
  **purged, embargoed, grouped time-series CV**: split by date, group all tickers of a date
  together, and embargo a few sessions around each boundary so `T`-features and `T+1`-targets don't
  straddle the split. Report metrics walk-forward.
- **Regularization & capacity** chosen with this in mind (shallow trees / strong L2, early stopping).

## 6. Baselines & Ablation Gate (new — Q-B)
Before trusting any fused model, Stage 5 must clear:
1. **Majority-class** baseline on `target_up` (the always-up/down rate).
2. **TA-only** model (sentiment/macro blocks dropped).
3. **TA + ticker-sentiment**, then **+ momentum**, then **+ macro** (incremental ablation).

The block structure makes these column-subset toggles. **Acceptance gate:** the NLP blocks must beat
TA-only on the walk-forward CV metric, or they are not added. This answers "do the NLP features add
anything" *before* shipping a 40-column matrix.

## 7. Known Limitations
- **Survivorship / point-in-time universe (#4).** Spine = *current* VN30; membership changed across
  2025–2026, so the population is mildly curated (a Stage-3 data-acquisition issue, bounded over a
  ~17-month window). Same root cause as the §0 ticker mismatch. Mitigation: source point-in-time
  VN30 membership if/when feasible.
- **Macro↔ticker collinearity (#7).** Even with `--macro-exclude-vn30`, mega-cap news influences
  both blocks. For tree models this affects feature-importance attribution more than accuracy; many
  empty-`related_tickers` articles keep macro largely complementary.
- **Mentions vs aboutness (#11).** `article_count`/`*_excl`/`*_shared` and inverse-cardinality
  weighting approximate relevance; a true per-(article,ticker) relevance score is a Stage-3 upgrade.
- **NLP-score validity & pipeline leakage (Q-A).** Stage 3 uses off-the-shelf
  `wonrax/phobert-base-vietnamese-sentiment` + GPT topic classification — neither tuned on stock
  direction — so **target leakage into the NLP outputs is unlikely**. Open assumption to verify:
  that these scores correlate with returns at all (answered by §6's ablation).
- **Overnight gap not modeled (§2.2).** Weekend/holiday news predicts the next *close-to-close* move,
  not the open gap; needs intraday data.

## 8. Files to Create (downstream of this doc)
- `Feature_Matrix/feature_matrix.py` — builder (load → cutoff/calendar snap → NLP blocks → join →
  target → momentum → fill → write), CLI mirroring `TA_pipeline/ta_pipeline.py`
  (`--start`, `--end`, `--output`, `--macro-exclude-vn30`, `--drop-warmup`).
- `Feature_Matrix/feature_matrix_design.md` — this document.
- (optional) `Feature_Matrix/config.py` — fixed macro bucket list, window sizes, cutoff, paths.

## 9. Verification
- **No-leak / cutoff:** an article published `T` 16:00 must land on `T+1`; confirm none of `T`'s
  features change if `T+1…` rows are deleted.
- **Weekend & Tet:** a Monday's `article_count` includes the prior Sat/Sun; the first post-Tet
  session absorbs the whole closure.
- **Momentum honesty:** a single news day followed by silence does **not** produce a decaying mean or
  a phantom `sent_accel`; `vol_z` is finite everywhere (assert).
- **Join integrity:** for a few `has_news=1` cells, hand re-aggregate matching `articles_nlp` rows.
- **Coverage:** report `has_news` rate per ticker; EIB/KDH/NVL/PDR absent; ACB present, mostly
  `has_news=0`.
- **Baselines (§6):** majority-class and TA-only computed; ablation shows NLP lift (or not) under
  purged grouped time-series CV.
- **Sanity:** no NaNs / non-finite post-fill; `target_up` balance ≈ 45–55%; range starts 2025-01-01;
  shape ≈ (#tickers)×(#sessions) − warm-up/last.
