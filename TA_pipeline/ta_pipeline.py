import time
import argparse
import pandas as pd
import ta
from vnstock.api.quote import Quote


# =========================================
# VN30 Basket
# NOTE: VN30 rebalances quarterly (Jan, Apr, Jul, Oct).
# Verify this list at: https://www.hsx.vn/Modules/Listed/Web/Vn30
# Last verified: May 2026
# =========================================

VN30_TICKERS = [
    "ACB", "BCM", "BID", "BVH", "CTG",
    "FPT", "GAS", "GVR", "HDB", "HPG",
    "MBB", "MSN", "MWG", "PLX", "POW",
    "SAB", "SHB", "SSB", "SSI", "STB",
    "TCB", "TPB", "VCB", "VHM", "VIB",
    "VIC", "VJC", "VNM", "VPB", "VRE",
]


# =========================================
# CLI Arguments
# =========================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Fetch OHLCV + TA features for VN30 or custom tickers.",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
examples:
  # Full VN30, default dates
  python ta_pipeline_vn30.py

  # Single ticker
  python ta_pipeline_vn30.py --tickers VIC

  # Custom subset
  python ta_pipeline_vn30.py --tickers VIC FPT HPG

  # Custom date range
  python ta_pipeline_vn30.py --start 2024-01-01 --end 2025-12-31

  # Custom output path + slower crawl
  python ta_pipeline_vn30.py --output ./data/features.csv --delay 2.0
        """
    )

    parser.add_argument(
        "--tickers",
        nargs="+",
        metavar="TICKER",
        default=None,
        help="Space-separated tickers to process.\nDefaults to the full VN30 basket if omitted.",
    )
    parser.add_argument(
        "--start",
        default="2025-01-01",
        metavar="YYYY-MM-DD",
        help="Start date for OHLCV history. (default: 2025-01-01)",
    )
    parser.add_argument(
        "--end",
        default="2026-05-26",
        metavar="YYYY-MM-DD",
        help="End date for OHLCV history. (default: 2026-05-26)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.5,
        metavar="SECONDS",
        help="Seconds to wait between API calls. (default: 1.5)",
    )
    parser.add_argument(
        "--output",
        default="ohclv.csv",
        metavar="PATH",
        help="Output CSV file path. (default: ta_features_vn30.csv)",
    )

    return parser.parse_args()


args = parse_args()

TICKERS    = [t.upper() for t in args.tickers] if args.tickers else VN30_TICKERS
START_DATE = args.start
END_DATE   = args.end
DELAY_SEC  = args.delay
OUTPUT     = args.output


# =========================================
# T1 — Fetch OHLCV Data
# =========================================

def fetch_ohlcv(symbol: str) -> pd.DataFrame:
    q = Quote(symbol=symbol, source="KBS")
    df = q.history(start=START_DATE, end=END_DATE, interval="1D")
    return df


# =========================================
# T2–T6 — Compute TA Features
# =========================================

def compute_features(df: pd.DataFrame, symbol: str) -> pd.DataFrame:

    # --- Clean ---
    df = df.dropna()
    numeric_cols = ["open", "high", "low", "close", "volume"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=numeric_cols)

    # Guard: need at least 26 rows for MACD (slow window)
    if len(df) < 26:
        raise ValueError(f"{symbol}: insufficient rows ({len(df)}) after cleaning")

    # --- RSI-14 ---
    df["rsi"] = ta.momentum.RSIIndicator(close=df["close"], window=14).rsi()

    # --- MACD ---
    macd = ta.trend.MACD(close=df["close"])
    df["macd"]        = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_hist"]   = macd.macd_diff()

    # --- Bollinger Bands ---
    bb = ta.volatility.BollingerBands(close=df["close"], window=20, window_dev=2)
    df["bb_upper"]  = bb.bollinger_hband()
    df["bb_lower"]  = bb.bollinger_lband()
    df["bb_middle"] = bb.bollinger_mavg()

    # --- OBV ---
    df["obv"] = ta.volume.OnBalanceVolumeIndicator(
        close=df["close"], volume=df["volume"]
    ).on_balance_volume()

    # --- Lagged Returns ---
    df["return_1d"] = df["close"].pct_change(1)
    df["return_5d"] = df["close"].pct_change(5)

    # --- Drop NaN from indicator warm-up ---
    df = df.dropna()

    # --- Tag symbol ---
    df["symbol"] = symbol

    return df[[
        "symbol", "time",
        "open", "high", "low", "close", "volume",
        "rsi",
        "macd", "macd_signal", "macd_hist",
        "bb_upper", "bb_lower", "bb_middle",
        "obv",
        "return_1d", "return_5d",
    ]]


# =========================================
# Main Loop — All VN30 Tickers
# =========================================

all_features = []
failed_tickers = []

print(f"Start : {START_DATE}  →  End : {END_DATE}")
print(f"Tickers ({len(TICKERS)}): {', '.join(TICKERS)}\n")

for i, symbol in enumerate(TICKERS, start=1):
    print(f"[{i:02d}/{len(TICKERS)}] Fetching {symbol}...", end=" ", flush=True)

    try:
        raw = fetch_ohlcv(symbol)
        features = compute_features(raw, symbol)
        all_features.append(features)
        print(f"OK  ({len(features)} rows)")

    except Exception as e:
        failed_tickers.append(symbol)
        print(f"FAILED — {e}")

    # Rate-limit guard (skip delay after last ticker)
    if i < len(TICKERS):
        time.sleep(DELAY_SEC)


# =========================================
# Combine & Save
# =========================================

if not all_features:
    raise RuntimeError("All tickers failed. Check your API source or network.")

combined = pd.concat(all_features, ignore_index=True)


combined.to_csv(OUTPUT, index=False)


# =========================================
# Summary Report
# =========================================

print("\n" + "=" * 50)
print("VN30 TA PIPELINE — DONE")
print("=" * 50)
print(f"Tickers succeeded : {len(TICKERS) - len(failed_tickers)}/{len(TICKERS)}")
print(f"Total rows        : {len(combined)}")
print(f"Saved to          : {OUTPUT}")

if failed_tickers:
    print(f"\nFailed tickers ({len(failed_tickers)}): {', '.join(failed_tickers)}")
    print("Re-run or investigate these manually.")

print("\nSample output (last 3 rows):")
print(combined.tail(3).to_string(index=False))