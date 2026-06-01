"""
storage/state.py — Seen-URL tracking for the incremental crawler.

Uses SQLite for ACID guarantees and O(1) hash lookups.
Parquet linear-scan is wrong here: URL set grows to millions of rows.

Single-writer guarantee: only incremental.py writes to this DB.
Do not use from multiple processes simultaneously.

Schema:
    seen_urls(url_hash TEXT PK, url TEXT, source TEXT, seen_at TIMESTAMP)
    idx_source ON seen_urls(source)
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

_DDL = """
CREATE TABLE IF NOT EXISTS seen_urls (
    url_hash   TEXT PRIMARY KEY,
    url        TEXT NOT NULL,
    source     TEXT NOT NULL,
    seen_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_source ON seen_urls(source);
"""


class SeenURLStore:
    """Persistent set of (url_hash, url, source) tuples backed by SQLite."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(str(db_path), check_same_thread=True)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.executescript(_DDL)
        self._conn.commit()
        logger.info("SeenURLStore opened: %s", db_path)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "SeenURLStore":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def is_seen(self, url_hash: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM seen_urls WHERE url_hash = ?", (url_hash,)
        ).fetchone()
        return row is not None

    def mark_seen(self, url_hash: str, url: str, source: str) -> None:
        now_utc = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            "INSERT OR IGNORE INTO seen_urls(url_hash, url, source, seen_at) "
            "VALUES (?, ?, ?, ?)",
            (url_hash, url, source, now_utc),
        )
        self._conn.commit()

    def mark_seen_batch(self, rows: list[tuple[str, str, str]]) -> None:
        """Insert multiple (url_hash, url, source) tuples atomically."""
        now_utc = datetime.now(timezone.utc).isoformat()
        self._conn.executemany(
            "INSERT OR IGNORE INTO seen_urls(url_hash, url, source, seen_at) "
            "VALUES (?, ?, ?, ?)",
            [(h, u, s, now_utc) for h, u, s in rows],
        )
        self._conn.commit()

    def filter_new(
        self, candidates: list[tuple[str, str]], source: str
    ) -> list[tuple[str, str]]:
        """
        Given a list of (url_hash, url) pairs, return only the unseen ones.
        Efficient: single IN query.
        """
        if not candidates:
            return []
        hashes = [h for h, _ in candidates]
        placeholders = ",".join("?" * len(hashes))
        seen_set = {
            row[0]
            for row in self._conn.execute(
                f"SELECT url_hash FROM seen_urls WHERE url_hash IN ({placeholders})",
                hashes,
            )
        }
        return [(h, u) for h, u in candidates if h not in seen_set]

    def count(self, source: str | None = None) -> int:
        if source:
            return self._conn.execute(
                "SELECT COUNT(*) FROM seen_urls WHERE source = ?", (source,)
            ).fetchone()[0]
        return self._conn.execute("SELECT COUNT(*) FROM seen_urls").fetchone()[0]
