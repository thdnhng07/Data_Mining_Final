"""
storage/writer.py — Partitioned parquet writer for articles and article_tickers.

Partition layout (both tables):
    {output_dir}/articles/source={source}/year_month={YYYY-MM}/part-{n}.parquet
    {output_dir}/article_tickers/source={source}/year_month={YYYY-MM}/part-{n}.parquet

Dedup strategy: write-then-compact (not dedup-on-write).
Writers append blindly. A separate weekly compaction job deduplicates.
NLP should call drop_duplicates(["article_id"]) if reading pre-compaction data.

Schema version file:
    {output_dir}/articles/_SCHEMA_VERSION       → "1.0.0"
    {output_dir}/article_tickers/_SCHEMA_VERSION → "1.0.0"
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.dataset as pa_ds
import pyarrow.parquet as pq

from Web_Scrape.storage.schema import (
    ARTICLE_TICKERS_SCHEMA,
    ARTICLES_SCHEMA,
    SCHEMA_VERSION,
)

logger = logging.getLogger(__name__)

_ARTICLES_DIR = "articles"
_TICKERS_DIR = "article_tickers"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _partition_path(base: Path, table_dir: str, source: str, year_month: str) -> Path:
    return base / table_dir / f"source={source}" / f"year_month={year_month}"


def _next_part_path(partition_dir: Path) -> Path:
    partition_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(partition_dir.glob("part-*.parquet"))
    n = len(existing)
    return partition_dir / f"part-{n}.parquet"


def _year_month(dt: datetime | None) -> str:
    if dt is None:
        return "unknown"
    return dt.strftime("%Y-%m")


def _ensure_schema_version(base: Path, table_dir: str) -> None:
    version_file = base / table_dir / "_SCHEMA_VERSION"
    version_file.parent.mkdir(parents=True, exist_ok=True)
    if not version_file.exists():
        version_file.write_text(SCHEMA_VERSION)


def _cast_to_schema(table: pa.Table, schema: pa.Schema) -> pa.Table:
    """
    Cast columns to match the target schema.
    Adds missing columns as null arrays, drops extra columns.
    """
    columns: dict[str, pa.Array] = {}
    for i, field in enumerate(schema):
        if field.name in table.schema.names:
            col = table.column(field.name)
            try:
                col = col.cast(field.type)
            except (pa.ArrowInvalid, pa.ArrowNotImplementedError):
                logger.warning("Cannot cast column %r to %s — using nulls", field.name, field.type)
                col = pa.nulls(len(table), type=field.type)
        else:
            col = pa.nulls(len(table), type=field.type)
        columns[field.name] = col
    return pa.table(columns, schema=schema)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def write_articles(
    rows: list[dict[str, Any]],
    output_dir: Path,
) -> int:
    """
    Write a batch of article rows to partitioned parquet.

    Each row must have at least: article_id, source, publish_time.
    Rows are grouped by (source, year_month) and written to separate partitions.

    Returns: number of rows written.
    """
    if not rows:
        return 0

    _ensure_schema_version(output_dir, _ARTICLES_DIR)
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        source = row.get("source", "unknown")
        ym = _year_month(row.get("publish_time"))
        groups.setdefault((source, ym), []).append(row)

    written = 0
    for (source, ym), group_rows in groups.items():
        table = pa.Table.from_pylist(group_rows)
        table = _cast_to_schema(table, ARTICLES_SCHEMA)
        part_dir = _partition_path(output_dir, _ARTICLES_DIR, source, ym)
        part_path = _next_part_path(part_dir)
        pq.write_table(table, part_path)
        logger.info("Wrote %d articles → %s", len(group_rows), part_path)
        written += len(group_rows)

    return written


def write_tickers(
    rows: list[dict[str, Any]],
    output_dir: Path,
) -> int:
    """
    Write a batch of article_ticker rows to partitioned parquet.

    Each row must have at least: article_id, ticker, source, publish_time.
    Returns: number of rows written.
    """
    if not rows:
        return 0

    _ensure_schema_version(output_dir, _TICKERS_DIR)
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        source = row.get("source", "unknown")
        ym = _year_month(row.get("publish_time"))
        groups.setdefault((source, ym), []).append(row)

    written = 0
    for (source, ym), group_rows in groups.items():
        table = pa.Table.from_pylist(group_rows)
        table = _cast_to_schema(table, ARTICLE_TICKERS_SCHEMA)
        part_dir = _partition_path(output_dir, _TICKERS_DIR, source, ym)
        part_path = _next_part_path(part_dir)
        pq.write_table(table, part_path)
        logger.info("Wrote %d ticker rows → %s", len(group_rows), part_path)
        written += len(group_rows)

    return written


def compact_table(output_dir: Path, table_dir: str, schema: pa.Schema) -> int:
    """
    Read all partitions under table_dir, deduplicate by article_id
    (keeping the row with the latest crawled_time), rewrite each partition.

    Returns total rows after compaction.
    """
    base = output_dir / table_dir
    if not base.exists():
        logger.warning("Compaction: %s does not exist", base)
        return 0

    total_after = 0
    for source_dir in sorted(base.glob("source=*")):
        for ym_dir in sorted(source_dir.glob("year_month=*")):
            parts = sorted(ym_dir.glob("part-*.parquet"))
            if not parts:
                continue

            # Read the whole partition via the dataset API rather than
            # pa.concat_tables([pq.read_table(p) ...]): older part files may
            # encode string columns (e.g. `source`) as plain strings while newer
            # ones use dictionary encoding, which concat_tables refuses to merge.
            # The dataset reader unifies these encodings transparently.
            combined = pa_ds.dataset([str(p) for p in parts], format="parquet").to_table()
            df = combined.to_pandas()

            if "article_id" in df.columns:
                sort_col = "crawled_time" if "crawled_time" in df.columns else df.columns[0]
                df = (
                    df.sort_values(sort_col, ascending=False)
                    .drop_duplicates(subset=["article_id"], keep="first")
                    .sort_values("publish_time" if "publish_time" in df.columns else sort_col)
                )

            compacted = pa.Table.from_pandas(df, schema=schema, preserve_index=False)

            # Overwrite: remove all existing parts, write single part-0
            for p in parts:
                p.unlink()
            pq.write_table(compacted, ym_dir / "part-0.parquet")
            total_after += len(compacted)
            logger.info(
                "Compacted %s/%s: %d → %d rows",
                source_dir.name, ym_dir.name, len(combined), len(compacted),
            )

    return total_after
