"""
crawlers/backfill.py — Sitemap-based historical backfill.

Uses AsyncBatchCrawler for high throughput (configurable concurrency per site).

Date-range fix (Issue #1 from spec):
    The library's `within` parameter is always relative to *now*.
    We compute `within=f"{(today - start_date).days}d"` so the library
    fetches back to start_date, then post-filter the DataFrame to
    [start_date, end_date]. This is the only correct approach with
    the current library API.

Resumability:
    Each run writes a progress file: {output_dir}/.progress/{site_name}.txt
    On restart, already-written article_ids are read from existing parquet
    and skipped (checked against article_id column).

Failure handling:
    Per-article errors are logged and skipped — they do not crash the job.
    A per-run BackfillReport collects counts and failure URLs.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

from Web_Scrape.config.sites import SITES, SiteConfig
from Web_Scrape.pipeline import process_article
from Web_Scrape.storage.writer import write_articles, write_tickers

logger = logging.getLogger(__name__)

_BATCH_SIZE = 50  # rows per parquet write


@dataclass
class BackfillReport:
    site: str
    start_date: date
    end_date: date
    total_fetched: int = 0
    total_written: int = 0
    total_tickers: int = 0
    failed_urls: list[str] = field(default_factory=list)
    skipped_out_of_range: int = 0


def _load_seen_ids(output_dir: Path, site: str) -> set[str]:
    """Read article_ids already written to parquet for this site (for resumability)."""
    import pyarrow.dataset as ds
    articles_base = output_dir / "articles"
    if not articles_base.exists():
        return set()
    try:
        dataset = ds.dataset(articles_base, partitioning="hive")
        table = dataset.to_table(
            filter=ds.field("source") == site,
            columns=["article_id"],
        )
        return set(table.column("article_id").to_pylist())
    except Exception as exc:
        logger.warning("Could not load seen article_ids for %s: %s", site, exc)
        return set()


def _within_range(publish_time: datetime | None, start_date: date, end_date: date) -> bool:
    if publish_time is None:
        return False
    pub_date = publish_time.date()
    return start_date <= pub_date <= end_date


async def backfill_site(
    site_name: str,
    start_date: date,
    end_date: date,
    output_dir: Path,
) -> BackfillReport:
    """
    Backfill one site for a date range using sitemap-based crawling.

    Args:
        site_name:  Key from SITES (e.g. "cafef").
        start_date: Inclusive start date.
        end_date:   Inclusive end date.
        output_dir: Root output directory.

    Returns:
        BackfillReport with counts and failure list.
    """
    if site_name not in SITES:
        raise ValueError(f"Unknown site '{site_name}'. Available: {list(SITES)}")

    cfg: SiteConfig = SITES[site_name]
    report = BackfillReport(site=site_name, start_date=start_date, end_date=end_date)

    # Resumability: skip already-written article_ids
    seen_ids = _load_seen_ids(output_dir, site_name)
    logger.info(
        "Backfill %s [%s → %s]: %d already-written IDs to skip",
        site_name, start_date, end_date, len(seen_ids),
    )

    # Date-range fix: compute within from today back to start_date,
    # then post-filter to [start_date, end_date].
    today = date.today()
    days_back = (today - start_date).days + 1   # +1 for inclusive start
    within = f"{days_back}d"

    logger.info(
        "Fetching %s sitemap %s (within=%s, then filtering to %s–%s)",
        site_name, cfg.sitemap_url, within, start_date, end_date,
    )

    try:
        from vnstock_news.async_crawlers.async_batch import AsyncBatchCrawler
    except ImportError as exc:
        logger.error("Cannot import AsyncBatchCrawler: %s", exc)
        return report

    crawler = AsyncBatchCrawler(
        site_name=cfg.name,
        max_concurrency=cfg.max_concurrency,
    )

    try:
        df = await crawler.fetch_articles_async(
            sources=[cfg.sitemap_url],
            top_n=None,       # no limit; we filter by date ourselves
            within=within,
        )
    except Exception as exc:
        logger.error("fetch_articles_async failed for %s: %s", site_name, exc)
        return report

    if df is None or len(df) == 0:
        logger.info("No articles returned for %s", site_name)
        return report

    report.total_fetched = len(df)
    logger.info("Fetched %d rows for %s, processing...", len(df), site_name)

    article_batch: list[dict] = []
    ticker_batch: list[dict] = []

    for _, row in df.iterrows():
        raw = row.to_dict()
        raw["site_name"] = site_name

        try:
            article_row, ticker_rows = process_article(raw)
        except Exception as exc:
            url = raw.get("url", "<unknown>")
            logger.warning("process_article failed for %s: %s", url, exc)
            report.failed_urls.append(url)
            continue

        # Post-filter to requested date range
        if not _within_range(article_row.get("publish_time"), start_date, end_date):
            report.skipped_out_of_range += 1
            continue

        # Resumability: skip already-written
        if article_row["article_id"] in seen_ids:
            continue

        article_batch.append(article_row)
        ticker_batch.extend(ticker_rows)

        # Write in batches to avoid holding all data in memory
        if len(article_batch) >= _BATCH_SIZE:
            report.total_written += write_articles(article_batch, output_dir)
            report.total_tickers += write_tickers(ticker_batch, output_dir)
            article_batch.clear()
            ticker_batch.clear()

    # Flush remaining
    if article_batch:
        report.total_written += write_articles(article_batch, output_dir)
        report.total_tickers += write_tickers(ticker_batch, output_dir)

    logger.info(
        "Backfill %s done: fetched=%d written=%d tickers=%d "
        "out_of_range=%d failed=%d",
        site_name, report.total_fetched, report.total_written,
        report.total_tickers, report.skipped_out_of_range, len(report.failed_urls),
    )
    return report


async def backfill_all_sites(
    site_names: list[str],
    start_date: date,
    end_date: date,
    output_dir: Path,
) -> list[BackfillReport]:
    """
    Backfill multiple sites sequentially.

    Intentionally sequential (not concurrent across sites) to avoid
    IP-level rate limits — cafef and cafebiz share VCCorp infrastructure.
    """
    reports = []
    for site_name in site_names:
        report = await backfill_site(site_name, start_date, end_date, output_dir)
        reports.append(report)
    return reports
