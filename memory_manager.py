"""Optional SQLite history for scoped datasets and explicitly named refresh families.

Legacy keys and warning rows stay in place. New warning records have their own
primary key including review provenance.
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import AsyncIterator, List, Optional

import aiosqlite

from memory_schema import AnalystMemoryStore, JoinMemoryRecord, QualityWarning

logger = logging.getLogger(__name__)

# Default path — override by passing db_path to MemoryManager()
DEFAULT_DB_PATH = Path("analyst_memory.db")


class MemorySourceConflict(ValueError):
    """The mission cannot safely use its input as writable memory."""


def _file_identities(path: Path, *, sqlite: bool) -> set[Path | tuple[int, int]]:
    # SQLite can truncate or unlink its journal even when creating a brand new DB.
    # Reserve sidecar names before creation, and compare existing files by inode too.
    main = path.resolve()
    identities: set[Path | tuple[int, int]] = set()
    for suffix in (("", "-journal", "-wal", "-shm") if sqlite else ("",)):
        candidate = main.with_name(main.name + suffix)
        identities.add(candidate.resolve())
        try:
            info = candidate.stat()
        except FileNotFoundError:
            continue
        identities.add((info.st_dev, info.st_ino))
    return identities

# ---------------------------------------------------------------------------
# DDL
# ---------------------------------------------------------------------------

_DDL = """
CREATE TABLE IF NOT EXISTS join_records (
    schema_hash             TEXT    NOT NULL,
    left_sheet              TEXT    NOT NULL,
    right_sheet             TEXT    NOT NULL,
    on_column               TEXT    NOT NULL,
    join_type               TEXT    NOT NULL,
    result_name             TEXT    NOT NULL,
    row_count_after_join    INTEGER NOT NULL DEFAULT 0,
    critic_score            REAL    NOT NULL DEFAULT 0.0,
    created_at              TEXT    NOT NULL,
    last_seen_at            TEXT    NOT NULL,
    PRIMARY KEY (schema_hash, left_sheet, right_sheet, on_column, join_type)
);

CREATE TABLE IF NOT EXISTS quality_warnings (
    schema_hash                  TEXT    NOT NULL,
    finding_type                 TEXT    NOT NULL,
    affected_column_or_insight   TEXT    NOT NULL,
    reason                       TEXT    NOT NULL,
    severity                     TEXT    NOT NULL,
    times_seen                   INTEGER NOT NULL DEFAULT 1,
    first_seen_at                TEXT    NOT NULL,
    last_seen_at                 TEXT    NOT NULL,
    PRIMARY KEY (schema_hash, finding_type, affected_column_or_insight)
);

CREATE TABLE IF NOT EXISTS quality_warnings_v2 (
    schema_hash TEXT NOT NULL,
    finding_type TEXT NOT NULL,
    affected_column_or_insight TEXT NOT NULL,
    provenance TEXT NOT NULL CHECK (provenance IN ('accepted', 'draft')),
    reason TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity = 'warn'),
    times_seen INTEGER NOT NULL,
    first_seen_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL,
    PRIMARY KEY (schema_hash, finding_type, affected_column_or_insight, provenance)
);

CREATE TABLE IF NOT EXISTS run_log (
    schema_hash  TEXT    PRIMARY KEY,
    total_runs   INTEGER NOT NULL DEFAULT 0,
    last_run_at  TEXT    NOT NULL
);
"""

# Check existing tables before adding anything to a legacy store. A matching
# filename or table name alone does not establish that this is our database.
_TABLES = {
    "join_records": ("schema_hash left_sheet right_sheet on_column join_type",
                     "result_name row_count_after_join critic_score created_at last_seen_at"),
    "quality_warnings": ("schema_hash finding_type affected_column_or_insight",
                         "reason severity times_seen first_seen_at last_seen_at"),
    "quality_warnings_v2": ("schema_hash finding_type affected_column_or_insight provenance",
                            "reason severity times_seen first_seen_at last_seen_at"),
    "run_log": ("schema_hash", "total_runs last_run_at"),
}


async def _check_layout(conn: aiosqlite.Connection) -> None:
    tables = {row[0] for row in await conn.execute_fetchall(
        "SELECT name FROM sqlite_master WHERE type IN ('table','view') AND name NOT GLOB 'sqlite_*'"
    )}
    if not tables:
        return
    for table, (key, fields) in _TABLES.items():
        if table == "quality_warnings_v2" and table not in tables:
            continue
        columns = await conn.execute_fetchall(f"PRAGMA table_info({table})")
        primary = [row["name"] for row in sorted(columns, key=lambda r: r["pk"]) if row["pk"]]
        if primary != key.split() or {r["name"] for r in columns} != set(key.split() + fields.split()):
            raise ValueError("Unrecognized memory database layout.")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_dt(value: str) -> datetime:
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("Unknown timestamp zone.")
    return stamp


# ---------------------------------------------------------------------------
# MemoryManager
# ---------------------------------------------------------------------------

class MemoryManager:
    """
    Thin async wrapper around aiosqlite.

    Usage (typical mission flow)
    ────────────────────────────
    manager = MemoryManager()
    await manager.init()

    # Load context before the CDO planning phase
    store = await manager.load(schema_hash)

    # ... run agents ...

    # Persist successful joins + critic warnings at mission end
    await manager.persist(store, new_joins, new_warnings, critic_approved=True)

    await manager.close()
    """

    def __init__(self, db_path: Path | None = None) -> None:
        if db_path is None:
            db_path = Path(os.getenv("ANALYST_MEMORY_DB") or DEFAULT_DB_PATH)
        # Pin the working directory at selection time, including for the legacy default.
        self._db_path = Path(db_path) if str(db_path) == ":memory:" else Path(db_path).absolute()
        self.source_path: str | None = None
        self._source_files: set[Path | tuple[int, int]] = set()
        self._path_unavailable = False
        self._conn: Optional[aiosqlite.Connection] = None

    def protect_source(self, source: Path, *, sqlite: bool = False) -> None:
        """Remember the original file identity even if its path is later renamed."""
        self.source_path = str(source.resolve(strict=True))
        self._source_files = _file_identities(source, sqlite=sqlite)
        try:
            self._check_source()
        except (OSError, RuntimeError):
            # An inaccessible memory destination must never be opened. Actual
            # overlaps still raise MemorySourceConflict and stop preflight.
            self._path_unavailable = True

    def _check_source(self) -> None:
        if not self._source_files or str(self._db_path) == ":memory:":
            return
        if self._source_files & _file_identities(self._db_path, sqlite=True):
            raise MemorySourceConflict("Source and analyst memory overlap on the same file. "
                                       "Choose a separate source or set ANALYST_MEMORY_DB.")

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def init(self) -> None:
        """Open the connection and run DDL (idempotent)."""
        if self._path_unavailable:
            raise OSError("Memory destination unavailable.")
        self._check_source()
        self._conn = await aiosqlite.connect(str(self._db_path))
        try:
            conn = self._conn
            conn.row_factory = aiosqlite.Row
            await _check_layout(conn)
            await conn.executescript("BEGIN;\n" + _DDL)
            await conn.commit()
        except BaseException:
            await self.close()
            raise

    async def close(self) -> None:
        conn, self._conn = self._conn, None
        if conn is not None:
            await conn.close()

    @asynccontextmanager
    async def session(self) -> AsyncIterator["MemoryManager"]:
        """Async context manager that handles init/close automatically."""
        await self.init()
        try:
            yield self
        finally:
            await self.close()

    # ------------------------------------------------------------------
    # Internal guard
    # ------------------------------------------------------------------

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("MemoryManager not initialised — call await manager.init() first.")
        return self._conn

    # ------------------------------------------------------------------
    # READ
    # ------------------------------------------------------------------

    async def load(self, schema_hash: str) -> AnalystMemoryStore:
        """
        Load the full memory store for a schema family.
        Returns an empty store (not None) if this is the first run.
        """
        conn = self._require_conn()
        store = AnalystMemoryStore(schema_hash=schema_hash)

        async with conn.execute(
            "SELECT * FROM join_records WHERE schema_hash = ?", (schema_hash,)
        ) as cur:
            async for row in cur:
                try:
                    fields = dict(row)
                    if isinstance(fields["on_column"], bytes):
                        fields["key_pairs"] = json.loads(fields.pop("on_column"))
                    for field in ("created_at", "last_seen_at"):
                        fields[field] = _parse_dt(fields[field])
                    hint = JoinMemoryRecord.model_validate(fields)
                    if (hint.join_type not in {"left", "inner", "outer"} or hint.row_count_after_join < 0
                            or not 0 <= hint.critic_score <= 1):
                        raise ValueError("Invalid stored join.")
                    store.successful_joins.append(hint)
                except (ValueError, TypeError, OverflowError, RecursionError):
                    store.skipped_records += 1

        # Legacy warnings have no reliable provenance. Never infer it from free text.
        tables = ["quality_warnings_v2"]
        if not schema_hash.startswith("v2:"):
            tables.append("quality_warnings")
        for table in tables:
            async with conn.execute(f"SELECT * FROM {table} WHERE schema_hash = ?", (schema_hash,)) as cur:
                async for row in cur:
                    try:
                        fields = dict(row)
                        for field in ("first_seen_at", "last_seen_at"):
                            fields[field] = _parse_dt(fields[field])
                        if table == "quality_warnings":
                            fields["provenance"] = "legacy"
                        elif fields["provenance"] not in ("accepted", "draft") or fields["severity"] != "warn":
                            raise ValueError("Invalid warning provenance.")
                        store.quality_warnings.append(QualityWarning.model_validate(fields))
                    except (ValueError, TypeError, OverflowError):
                        store.skipped_records += 1

        async with conn.execute(
            "SELECT total_runs, last_run_at FROM run_log WHERE schema_hash = ?", (schema_hash,)
        ) as cur:
            row = await cur.fetchone()
            if row:
                try:
                    if type(row["total_runs"]) is not int or row["total_runs"] < 0:
                        raise ValueError("Invalid review count.")
                    store.last_run_at = _parse_dt(row["last_run_at"])
                    store.total_runs = row["total_runs"]
                except (ValueError, TypeError, OverflowError):
                    store.skipped_records += 1

        logger.info(
            "Memory loaded — hash=%s joins=%d warnings=%d runs=%d",
            schema_hash,
            len(store.successful_joins),
            len(store.quality_warnings),
            store.total_runs,
        )
        return store

    # ------------------------------------------------------------------
    # WRITE
    # ------------------------------------------------------------------

    async def persist(
        self,
        store: AnalystMemoryStore,
        new_joins: List[JoinMemoryRecord],
        new_warnings: List[QualityWarning],
        *,
        critic_approved: bool,
    ) -> None:
        """Record a single final review atomically, including warning-free rejections."""
        if not store.history_available or store.skipped_records:
            raise ValueError("Incomplete history is read-only.")
        if any(w.schema_hash != store.schema_hash for w in new_warnings):
            raise ValueError("Warning belongs to a different memory family.")
        provenance = "accepted" if critic_approved else "draft"
        # Provenance is determined by the paired decision, never by model text.
        # Within one review, keep the final explanation for each distinct key.
        warnings = {(w.finding_type, w.affected_column_or_insight): w
                    for w in new_warnings if w.severity == "warn"}
        conn = self._require_conn()
        await conn.execute("BEGIN IMMEDIATE")
        try:
            await self._write_review(store, new_joins if critic_approved else [], list(warnings.values()), provenance)
            await conn.commit()
        except BaseException:
            await conn.rollback()
            raise

    async def _write_review(self, store: AnalystMemoryStore, new_joins: list[JoinMemoryRecord],
                            warnings: list[QualityWarning], provenance: str) -> None:
        conn = self._require_conn()
        now = _now_iso()

        # --- upsert join_records ---
        for j in new_joins:
            if not j.eligible_for_storage(store.schema_hash):
                continue
            await conn.execute(
                """
                INSERT INTO join_records
                    (schema_hash, left_sheet, right_sheet, on_column,
                     join_type, result_name, row_count_after_join,
                     critic_score, created_at, last_seen_at)
                VALUES (?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(schema_hash, left_sheet, right_sheet, on_column, join_type)
                DO UPDATE SET
                    result_name          = excluded.result_name,
                    row_count_after_join = excluded.row_count_after_join,
                    critic_score         = excluded.critic_score,
                    last_seen_at         = excluded.last_seen_at
                """,
                (
                    store.schema_hash,
                    j.left_sheet,
                    j.right_sheet,
                    j.storage_key(),
                    j.join_type,
                    j.result_name,
                    j.row_count_after_join,
                    j.critic_score,
                    j.created_at.isoformat(),
                    now,
                ),
            )

        for w in warnings:
            await conn.execute(
                """
                INSERT INTO quality_warnings_v2
                    (schema_hash, finding_type, affected_column_or_insight, provenance,
                     reason, severity, times_seen, first_seen_at, last_seen_at)
                VALUES (?,?,?,?,?,?,1,?,?)
                ON CONFLICT(schema_hash, finding_type, affected_column_or_insight, provenance)
                DO UPDATE SET
                    reason       = excluded.reason,
                    times_seen   = times_seen + 1,
                    last_seen_at = excluded.last_seen_at
                """,
                (store.schema_hash, w.finding_type, w.affected_column_or_insight, provenance,
                 w.reason, w.severity, now, now),
            )

        # --- increment run_log ---
        await conn.execute(
            """
            INSERT INTO run_log (schema_hash, total_runs, last_run_at)
            VALUES (?, 1, ?)
            ON CONFLICT(schema_hash)
            DO UPDATE SET
                total_runs  = total_runs + 1,
                last_run_at = excluded.last_run_at
            """,
            (store.schema_hash, now),
        )

    # ------------------------------------------------------------------
    # HOUSEKEEPING
    # ------------------------------------------------------------------

    async def prune_stale_joins(
        self, schema_hash: str, older_than_days: int = 365
    ) -> int:
        """
        Remove join records not seen in `older_than_days` days.
        Returns the number of rows deleted.
        """
        if type(older_than_days) is not int or older_than_days <= 0:
            raise ValueError("Retention must be a positive integer number of days.")
        try:
            cutoff = datetime.now(timezone.utc) - timedelta(days=older_than_days)
        except OverflowError as exc:
            raise ValueError("Retention exceeds the supported date range.") from exc

        # Compare instants, not ISO strings with possibly different UTC offsets.
        # Leave unknown ages intact and never delete a row refreshed since selection.
        conn = self._require_conn()
        stale = []
        async with conn.execute(
            "SELECT rowid, last_seen_at FROM join_records WHERE schema_hash = ?", (schema_hash,)
        ) as rows:
            async for rowid, timestamp in rows:
                try:
                    seen = _parse_dt(timestamp)
                except (TypeError, ValueError):
                    continue
                if seen.tzinfo is not None and seen < cutoff:
                    stale.append((schema_hash, rowid, timestamp))
        if not stale:
            return 0
        async with conn.executemany(
            "DELETE FROM join_records WHERE schema_hash = ? AND rowid = ? AND last_seen_at = ?",
            stale,
        ) as cur:
            deleted = cur.rowcount
        await conn.commit()

        logger.info("Pruned %d stale join records for hash=%s", deleted, schema_hash)
        return deleted
