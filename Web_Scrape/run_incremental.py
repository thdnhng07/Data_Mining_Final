"""
run_incremental.py — CLI entry point for RSS-based incremental crawl.

Usage:
    python run_incremental.py
    python run_incremental.py --output ./data --state ./data/state.db

Cron example (every 30 min):
    */30 * * * * cd /path/to/project && .comp4040_proj/bin/python3 \\
        macro_ticker_crawler/run_incremental.py >> logs/incremental.log 2>&1

Notes:
    - Processes only sites with RSS URLs configured (cafebiz, vietstock, thoibaotaichinhvietnam).
    - Sites without RSS (cafef, vneconomy, baodautu, ktsg, dddn) are skipped and
      should be covered by the backfill job.
    - Expect 20–100 new articles per run, runtime < 5 min.
"""

import argparse
import logging
import sys
from pathlib import Path

from Web_Scrape.crawlers.incremental import incremental_run

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("run_incremental")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RSS incremental crawl for macro_ticker_crawler"
    )
    parser.add_argument(
        "--output",
        default="./data",
        type=Path,
        help="Root output directory (default: ./data)",
    )
    parser.add_argument(
        "--state",
        default="./data/state.db",
        type=Path,
        help="Path to SQLite seen-URL database (default: ./data/state.db)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    logger.info("Incremental run starting: output=%s  state=%s", args.output, args.state)

    report = incremental_run(output_dir=args.output, state_path=args.state)

    print("\n=== Incremental Run Summary ===")
    print(f"  Sites processed:  {report.sites_processed}")
    print(f"  Sites skipped (no RSS): {report.sites_skipped_no_rss}")
    print(f"  URLs checked:     {report.total_checked}")
    print(f"  New (unseen):     {report.total_new}")
    print(f"  Articles written: {report.total_written}")
    print(f"  Ticker rows:      {report.total_tickers}")
    print(f"  Skipped (seen):   {report.skipped_seen}")
    print(f"  Failed:           {len(report.failed_urls)}")
    if report.failed_urls:
        logger.warning("Failed URLs:\n  %s", "\n  ".join(report.failed_urls[:20]))


if __name__ == "__main__":
    main()
