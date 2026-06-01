"""
run_backfill.py — CLI entry point for historical sitemap backfill.

Usage:
    python run_backfill.py --site cafef --start 2024-01-01 --end 2024-12-31
    python run_backfill.py --site all --start 2024-01-01 --end 2024-12-31
    python run_backfill.py --site cafef vietstock --start 2025-01-01 --end 2025-03-31

Notes:
    - Sites run SEQUENTIALLY to avoid IP-level rate limits across shared infra
      (cafef + cafebiz share VCCorp network).
    - Expect 30–90 min per site per year at max_concurrency=5.
    - Run without --site (or --site all) to backfill all 8 sites.
    - Output is partitioned parquet under --output / articles / and / article_tickers /.
"""

import argparse
import asyncio
import logging
import sys
from datetime import date
from pathlib import Path

from Web_Scrape.config.sites import SITES
from Web_Scrape.crawlers.backfill import backfill_all_sites

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("run_backfill")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Historical sitemap backfill for macro_ticker_crawler"
    )
    parser.add_argument(
        "--site",
        nargs="+",
        default=["all"],
        help=(
            "Site(s) to backfill. Use 'all' for all 8 sites. "
            f"Available: {', '.join(SITES)}. Default: all"
        ),
    )
    parser.add_argument(
        "--start",
        required=True,
        type=date.fromisoformat,
        metavar="YYYY-MM-DD",
        help="Start date (inclusive)",
    )
    parser.add_argument(
        "--end",
        required=True,
        type=date.fromisoformat,
        metavar="YYYY-MM-DD",
        help="End date (inclusive)",
    )
    parser.add_argument(
        "--output",
        default="./data",
        type=Path,
        help="Root output directory (default: ./data)",
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()

    if args.start > args.end:
        logger.error("--start must be <= --end")
        sys.exit(1)

    site_names = list(SITES.keys()) if "all" in args.site else args.site
    for s in site_names:
        if s not in SITES:
            logger.error("Unknown site '%s'. Available: %s", s, list(SITES))
            sys.exit(1)

    logger.info(
        "Backfill starting: sites=%s  dates=[%s, %s]  output=%s",
        site_names, args.start, args.end, args.output,
    )

    reports = await backfill_all_sites(site_names, args.start, args.end, args.output)

    # Summary
    print("\n=== Backfill Summary ===")
    total_written = 0
    total_tickers = 0
    for r in reports:
        print(
            f"  {r.site:30s}  fetched={r.total_fetched:6d}  "
            f"written={r.total_written:6d}  tickers={r.total_tickers:6d}  "
            f"out_of_range={r.skipped_out_of_range:5d}  failed={len(r.failed_urls):3d}"
        )
        total_written += r.total_written
        total_tickers += r.total_tickers
    print(f"  {'TOTAL':30s}  written={total_written:6d}  tickers={total_tickers:6d}")


if __name__ == "__main__":
    asyncio.run(main())
