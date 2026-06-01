"""
run_compaction.py — Weekly compaction job for parquet partitions.

Reads each partition, deduplicates by article_id (keeping latest crawled_time),
and rewrites as a single part-0.parquet per partition.

Without this, incremental writes accumulate many small files → degrading
read performance and wasting disk.

Usage:
    python run_compaction.py
    python run_compaction.py --output ./data

Cron example (weekly, Sunday 03:00):
    0 3 * * 0 cd /path/to/project && .comp4040_proj/bin/python3 \\
        macro_ticker_crawler/run_compaction.py >> logs/compaction.log 2>&1
"""

import argparse
import logging
import sys
from pathlib import Path

from Web_Scrape.storage.schema import ARTICLES_SCHEMA, ARTICLE_TICKERS_SCHEMA
from Web_Scrape.storage.writer import compact_table

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("run_compaction")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Weekly compaction: deduplicate and rewrite parquet partitions"
    )
    parser.add_argument(
        "--output",
        default="./data",
        type=Path,
        help="Root output directory (default: ./data)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.output.exists():
        logger.error("Output directory does not exist: %s", args.output)
        sys.exit(1)

    logger.info("Compaction starting: output=%s", args.output)

    articles_after = compact_table(args.output, "articles", ARTICLES_SCHEMA)
    tickers_after = compact_table(args.output, "article_tickers", ARTICLE_TICKERS_SCHEMA)

    print("\n=== Compaction Summary ===")
    print(f"  articles rows after dedup:       {articles_after}")
    print(f"  article_tickers rows after dedup: {tickers_after}")
    logger.info("Compaction done.")


if __name__ == "__main__":
    main()
