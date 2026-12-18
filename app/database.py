"""Compact async SQLite persistence layer using stdlib sqlite3 and WAL mode."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

from app.exceptions import DatabaseError, IdempotencyConflictError
from app.masking import mask_sensitive_data
from app.metrics import PersistedStats
from app.schemas import ProcessingStatus, TicketStats

_T = TypeVar("_T")

_UTC_ISO_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"


def _default_clock() -> datetime:
    return datetime.now(timezone.utc)


def format_utc_timestamp(dt: datetime) -> str:
    """Format a timezone-aware datetime into fixed-width UTC ISO-8601 for SQLite."""
    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        raise ValueError("Timestamp must be timezone-aware")
    return dt.astimezone(timezone.utc).strftime(_UTC_ISO_FORMAT)


def parse_utc_timestamp(raw: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp stored in SQLite."""
    parsed = datetime.fromisoformat(raw)
    if parsed.tzinfo is None or parsed.tzinfo.utcoffset(parsed) is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


_TICKET_SELECT_COLUMNS = (
    "ticket_id, description, processing_status, result_json, "
    "idempotency_key, created_at, updated_at, error_code, "
    "session_id, category, priority, ticket_type"
)


def _ci_contains(haystack: Any, needle: Any) -> int:
    """Case-insensitive Unicode substring check registered as a SQLite UDF."""
    if not isinstance(haystack, str) or not isinstance(needle, str) or not needle:
        return 0
    return 1 if needle.casefold() in haystack.casefold() else 0


@dataclass(frozen=True, slots=True)
class TicketRow:
    """Typed projection of a row in the `tickets` table."""

    ticket_id: str
    description: str
    processing_status: str
    result_json: str | None
    idempotency_key: str | None
    created_at: datetime
    updated_at: datetime
    error_code: str | None
    session_id: str | None = None
    category: str | None = None
    priority: str | None = None
    ticket_type: str | None = None


@dataclass(frozen=True, slots=True)
class CacheRow:
    """Typed projection of a row in the `analysis_cache` table."""

    cache_key: str
    analysis_json: str
    created_at: datetime
    expires_at: datetime


def _row_to_ticket(row: sqlite3.Row) -> TicketRow:
    keys = row.keys()
    return TicketRow(
        ticket_id=row["ticket_id"],
        description=row["description"],
        processing_status=row["processing_status"],
        result_json=row["result_json"],
        idempotency_key=row["idempotency_key"],
        created_at=parse_utc_timestamp(row["created_at"]),
        updated_at=parse_utc_timestamp(row["updated_at"]),
        error_code=row["error_code"],
        session_id=row["session_id"] if "session_id" in keys else None,
        category=row["category"] if "category" in keys else None,
        priority=row["priority"] if "priority" in keys else None,
        ticket_type=row["ticket_type"] if "ticket_type" in keys else None,
    )


def _row_to_cache(row: sqlite3.Row) -> CacheRow:
    return CacheRow(
        cache_key=row["cache_key"],
        analysis_json=row["analysis_json"],
        created_at=parse_utc_timestamp(row["created_at"]),
        expires_at=parse_utc_timestamp(row["expires_at"]),
    )


class Database:
    """Async-safe SQLite wrapper running stdlib sqlite3 off the event loop."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        busy_timeout_ms: int = 5000,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if busy_timeout_ms < 0:
            raise ValueError("busy_timeout_ms must be >= 0")
        self._db_path = str(db_path)
        self._busy_timeout_ms = busy_timeout_ms
        self._clock = clock or _default_clock
        self._conn: sqlite3.Connection | None = None
        self._lock = asyncio.Lock()
        self._initialized = False

    @property
    def db_path(self) -> str:
        """Configured SQLite database path."""
        return self._db_path

    async def __aenter__(self) -> Database:
        await self.initialize()
        return self

    async def __aexit__(self, *_exc_info: Any) -> None:
        await self.close()

    def _connect_and_migrate_sync(self) -> None:
        if self._conn is None:
            if self._db_path != ":memory:" and not self._db_path.startswith("file:"):
                Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                self._db_path,
                timeout=max(0.1, self._busy_timeout_ms / 1000.0),
                isolation_level=None,
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            self._conn = conn

        conn = self._conn
        conn.create_function("ci_contains", 2, _ci_contains, deterministic=True)
        conn.execute(f"PRAGMA busy_timeout = {int(self._busy_timeout_ms)};")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")

        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS tickets (
                ticket_id TEXT PRIMARY KEY,
                description TEXT NOT NULL,
                processing_status TEXT NOT NULL,
                result_json TEXT,
                idempotency_key TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                error_code TEXT,
                session_id TEXT,
                category TEXT,
                priority TEXT,
                ticket_type TEXT
            );
            """
        )

        existing_columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(tickets);").fetchall()
        }
        added_classification_columns = False
        for col_name in ("session_id", "category", "priority", "ticket_type"):
            if col_name not in existing_columns:
                conn.execute(f"ALTER TABLE tickets ADD COLUMN {col_name} TEXT;")
                if col_name in ("category", "priority", "ticket_type"):
                    added_classification_columns = True

        if added_classification_columns:
            conn.execute(
                """
                UPDATE tickets
                SET category = json_extract(result_json, '$.category'),
                    priority = json_extract(result_json, '$.priority'),
                    ticket_type = json_extract(result_json, '$.type')
                WHERE result_json IS NOT NULL
                  AND json_valid(result_json) = 1
                """
            )

        conn.executescript(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_tickets_idempotency_key
                ON tickets(idempotency_key)
                WHERE idempotency_key IS NOT NULL;

            CREATE INDEX IF NOT EXISTS idx_tickets_processing_status_updated_at
                ON tickets(processing_status, updated_at);

            CREATE INDEX IF NOT EXISTS idx_tickets_created_at
                ON tickets(created_at DESC);

            CREATE INDEX IF NOT EXISTS idx_tickets_processing_status_created_at
                ON tickets(processing_status, created_at DESC);

            CREATE INDEX IF NOT EXISTS idx_tickets_category_created_at
                ON tickets(category, created_at DESC);

            CREATE INDEX IF NOT EXISTS idx_tickets_priority_created_at
                ON tickets(priority, created_at DESC);

            CREATE INDEX IF NOT EXISTS idx_tickets_session_id_created_at
                ON tickets(session_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS analysis_cache (
                cache_key TEXT PRIMARY KEY,
                analysis_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_analysis_cache_expires_at
                ON analysis_cache(expires_at);
            """
        )
        self._initialized = True

    async def initialize(self) -> None:
        """Open the SQLite connection, configure pragmas, and ensure schema exists."""
        async with self._lock:
            if self._initialized and self._conn is not None:
                return
            try:
                await asyncio.to_thread(self._connect_and_migrate_sync)
            except sqlite3.Error as exc:
                raise DatabaseError("Failed to initialize SQLite database.") from exc

    async def close(self) -> None:
        """Close the SQLite connection if open."""
        async with self._lock:
            if self._conn is not None:
                conn = self._conn
                self._conn = None
                self._initialized = False
                await asyncio.to_thread(conn.close)

    async def _run(self, fn: Callable[[sqlite3.Connection], _T]) -> _T:
        """Execute a synchronous DB unit of work in a worker thread under lock."""
        async with self._lock:
            if not self._initialized or self._conn is None:
                try:
                    await asyncio.to_thread(self._connect_and_migrate_sync)
                except sqlite3.Error as exc:
                    raise DatabaseError("Failed to initialize SQLite database.") from exc
            assert self._conn is not None
            conn = self._conn

            def _wrapped() -> _T:
                try:
                    return fn(conn)
                except IdempotencyConflictError:
                    raise
                except sqlite3.Error as exc:
                    raise DatabaseError("SQLite operation failed.") from exc

            return await asyncio.to_thread(_wrapped)

    async def get_pragma_settings(self) -> dict[str, Any]:
        """Return active SQLite journal_mode and busy_timeout for diagnostics/tests."""

        def _query(conn: sqlite3.Connection) -> dict[str, Any]:
            journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            busy_timeout = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
            return {"journal_mode": journal_mode, "busy_timeout": busy_timeout}

        return await self._run(_query)

    async def ping(self) -> None:
        """Verify that SQLite storage is reachable with a lightweight read query."""

        def _query(conn: sqlite3.Connection) -> int:
            row = conn.execute("SELECT 1;").fetchone()
            return int(row[0]) if row is not None else 0

        await self._run(_query)

    async def create_or_get_ticket(
        self,
        *,
        ticket_id: str,
        description: str,
        idempotency_key: str | None = None,
        session_id: str | None = None,
        now: datetime | None = None,
    ) -> tuple[TicketRow, bool]:
        """Atomically create a Pending ticket or return an existing idempotent match.

        Raises IdempotencyConflictError if `idempotency_key` already exists with
        different ticket `description` or a different session owner.
        """
        ts = format_utc_timestamp(now or self._clock())
        safe_description = mask_sensitive_data(description)

        def _op(conn: sqlite3.Connection) -> tuple[TicketRow, bool]:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                if idempotency_key is not None:
                    existing = conn.execute(
                        f"""
                        SELECT {_TICKET_SELECT_COLUMNS}
                        FROM tickets
                        WHERE idempotency_key = ?
                        """,
                        (idempotency_key,),
                    ).fetchone()
                    if existing is not None:
                        if existing["session_id"] != session_id:
                            conn.execute("ROLLBACK;")
                            raise IdempotencyConflictError(
                                "Ключ идемпотентности уже использован для другого обращения."
                            )
                        if existing["description"] != safe_description:
                            conn.execute("ROLLBACK;")
                            raise IdempotencyConflictError(
                                "Ключ идемпотентности уже использован для другого обращения."
                            )
                        conn.execute("ROLLBACK;")
                        return _row_to_ticket(existing), False

                conn.execute(
                    """
                    INSERT INTO tickets (
                        ticket_id, description, processing_status, result_json,
                        idempotency_key, created_at, updated_at, error_code,
                        session_id, category, priority, ticket_type
                    )
                    VALUES (?, ?, ?, NULL, ?, ?, ?, NULL, ?, NULL, NULL, NULL)
                    """,
                    (
                        ticket_id,
                        safe_description,
                        ProcessingStatus.PENDING.value,
                        idempotency_key,
                        ts,
                        ts,
                        session_id,
                    ),
                )
                created = conn.execute(
                    f"""
                    SELECT {_TICKET_SELECT_COLUMNS}
                    FROM tickets
                    WHERE ticket_id = ?
                    """,
                    (ticket_id,),
                ).fetchone()
                conn.execute("COMMIT;")
                assert created is not None
                return _row_to_ticket(created), True
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise

        return await self._run(_op)

    async def get_ticket(self, ticket_id: str) -> TicketRow | None:
        """Fetch a ticket row by UUID string."""

        def _query(conn: sqlite3.Connection) -> TicketRow | None:
            row = conn.execute(
                f"""
                SELECT {_TICKET_SELECT_COLUMNS}
                FROM tickets
                WHERE ticket_id = ?
                """,
                (ticket_id,),
            ).fetchone()
            return _row_to_ticket(row) if row is not None else None

        return await self._run(_query)

    async def get_ticket_by_idempotency_key(self, idempotency_key: str) -> TicketRow | None:
        """Fetch a ticket row by idempotency_key."""

        def _query(conn: sqlite3.Connection) -> TicketRow | None:
            row = conn.execute(
                f"""
                SELECT {_TICKET_SELECT_COLUMNS}
                FROM tickets
                WHERE idempotency_key = ?
                """,
                (idempotency_key,),
            ).fetchone()
            return _row_to_ticket(row) if row is not None else None

        return await self._run(_query)

    async def list_tickets(
        self,
        *,
        search: str | None = None,
        category: str | None = None,
        priority: str | None = None,
        processing_status: str | None = None,
        session_id: str | None = None,
        uncategorized_only: bool = False,
        unprioritized_only: bool = False,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[TicketRow], int]:
        """Query a filtered, paginated page of tickets ordered newest-first in SQLite."""
        if limit < 1 or limit > 100:
            raise ValueError("limit must be between 1 and 100")
        if offset < 0:
            raise ValueError("offset must be >= 0")

        conditions: list[str] = []
        params: list[Any] = []

        if session_id is not None:
            conditions.append("session_id = ?")
            params.append(session_id)

        if uncategorized_only:
            conditions.append("category IS NULL")
        elif category is not None:
            conditions.append("category = ?")
            params.append(category)

        if unprioritized_only:
            conditions.append("priority IS NULL")
        elif priority is not None:
            conditions.append("priority = ?")
            params.append(priority)

        if processing_status is not None:
            conditions.append("processing_status = ?")
            params.append(processing_status)

        if search is not None:
            cleaned_search = search.strip()
            if cleaned_search:
                conditions.append(
                    "(ci_contains(description, ?) = 1 OR ci_contains(ticket_id, ?) = 1)"
                )
                params.extend([cleaned_search, cleaned_search])

        where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        def _query(conn: sqlite3.Connection) -> tuple[list[TicketRow], int]:
            count_row = conn.execute(
                f"""
                SELECT COUNT(*) AS total
                FROM tickets
                {where_sql}
                """,
                tuple(params),
            ).fetchone()
            total = int(count_row["total"]) if count_row is not None else 0

            if total == 0 or offset >= total:
                return [], total

            rows = conn.execute(
                f"""
                SELECT {_TICKET_SELECT_COLUMNS}
                FROM tickets
                {where_sql}
                ORDER BY created_at DESC, rowid DESC
                LIMIT ? OFFSET ?
                """,
                (*params, limit, offset),
            ).fetchall()
            return [_row_to_ticket(row) for row in rows], total

        return await self._run(_query)

    async def get_ticket_stats(self, *, session_id: str | None = None) -> TicketStats:
        """Compute aggregate ticket counts directly in SQLite."""

        def _query(conn: sqlite3.Connection) -> TicketStats:
            if session_id is not None:
                rows = conn.execute(
                    """
                    SELECT processing_status, COUNT(*) AS cnt
                    FROM tickets
                    WHERE session_id = ?
                    GROUP BY processing_status
                    """,
                    (session_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT processing_status, COUNT(*) AS cnt
                    FROM tickets
                    GROUP BY processing_status
                    """
                ).fetchall()

            counts = {row["processing_status"]: int(row["cnt"]) for row in rows}
            return TicketStats(
                total_tickets=sum(counts.values()),
                completed_tickets=counts.get(ProcessingStatus.COMPLETED.value, 0),
                pending_tickets=counts.get(ProcessingStatus.PENDING.value, 0),
                processing_tickets=counts.get(ProcessingStatus.PROCESSING.value, 0),
                failed_tickets=counts.get(ProcessingStatus.FAILED.value, 0),
            )

        return await self._run(_query)

    async def transition_ticket_status(
        self,
        ticket_id: str,
        *,
        from_statuses: tuple[str, ...],
        to_status: str,
        result_json: str | None = None,
        error_code: str | None = None,
        category: str | None = None,
        priority: str | None = None,
        ticket_type: str | None = None,
        now: datetime | None = None,
    ) -> TicketRow | None:
        """Atomically transition a ticket status when currently in `from_statuses`."""
        if not from_statuses:
            raise ValueError("from_statuses cannot be empty")
        ts = format_utc_timestamp(now or self._clock())
        placeholders = ",".join("?" for _ in from_statuses)

        def _op(conn: sqlite3.Connection) -> TicketRow | None:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                cursor = conn.execute(
                    f"""
                    UPDATE tickets
                    SET processing_status = ?,
                        result_json = ?,
                        error_code = ?,
                        category = ?,
                        priority = ?,
                        ticket_type = ?,
                        updated_at = ?
                    WHERE ticket_id = ?
                      AND processing_status IN ({placeholders})
                    """,
                    (
                        to_status,
                        result_json,
                        error_code,
                        category,
                        priority,
                        ticket_type,
                        ts,
                        ticket_id,
                        *from_statuses,
                    ),
                )
                if cursor.rowcount == 0:
                    conn.execute("ROLLBACK;")
                    return None
                row = conn.execute(
                    f"""
                    SELECT {_TICKET_SELECT_COLUMNS}
                    FROM tickets
                    WHERE ticket_id = ?
                    """,
                    (ticket_id,),
                ).fetchone()
                conn.execute("COMMIT;")
                return _row_to_ticket(row) if row is not None else None
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise

        return await self._run(_op)

    async def recover_processing_tickets(
        self,
        *,
        exclude_ticket_ids: set[str] | None = None,
        updated_before: datetime | None = None,
        target_status: str = ProcessingStatus.PENDING.value,
        error_code: str | None = "INTERRUPTED_RECOVERY",
        now: datetime | None = None,
    ) -> list[TicketRow]:
        """Atomically transition orphaned Processing tickets to `target_status`."""
        ts = format_utc_timestamp(now or self._clock())
        excluded = sorted(exclude_ticket_ids) if exclude_ticket_ids else []

        def _op(conn: sqlite3.Connection) -> list[TicketRow]:
            conditions = ["processing_status = ?"]
            params: list[Any] = [ProcessingStatus.PROCESSING.value]

            if updated_before is not None:
                conditions.append("updated_at <= ?")
                params.append(format_utc_timestamp(updated_before))

            if excluded:
                placeholders = ",".join("?" for _ in excluded)
                conditions.append(f"ticket_id NOT IN ({placeholders})")
                params.extend(excluded)

            where_clause = " AND ".join(conditions)

            conn.execute("BEGIN IMMEDIATE;")
            try:
                rows = conn.execute(
                    f"""
                    SELECT ticket_id
                    FROM tickets
                    WHERE {where_clause}
                    ORDER BY created_at ASC
                    """,
                    tuple(params),
                ).fetchall()
                target_ids = [row["ticket_id"] for row in rows]
                if not target_ids:
                    conn.execute("ROLLBACK;")
                    return []

                id_placeholders = ",".join("?" for _ in target_ids)
                conn.execute(
                    f"""
                    UPDATE tickets
                    SET processing_status = ?,
                        error_code = ?,
                        updated_at = ?
                    WHERE ticket_id IN ({id_placeholders})
                      AND processing_status = ?
                    """,
                    (
                        target_status,
                        error_code,
                        ts,
                        *target_ids,
                        ProcessingStatus.PROCESSING.value,
                    ),
                )
                updated_rows = conn.execute(
                    f"""
                    SELECT {_TICKET_SELECT_COLUMNS}
                    FROM tickets
                    WHERE ticket_id IN ({id_placeholders})
                    ORDER BY created_at ASC
                    """,
                    tuple(target_ids),
                ).fetchall()
                conn.execute("COMMIT;")
                return [_row_to_ticket(row) for row in updated_rows]
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise

        return await self._run(_op)

    async def get_cache_entry(
        self,
        cache_key: str,
        *,
        now: datetime | None = None,
    ) -> CacheRow | None:
        """Return a non-expired cache entry or None (purging expired match if found)."""
        now_dt = now or self._clock()
        now_ts = format_utc_timestamp(now_dt)

        def _op(conn: sqlite3.Connection) -> CacheRow | None:
            row = conn.execute(
                """
                SELECT cache_key, analysis_json, created_at, expires_at
                FROM analysis_cache
                WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
            if row is None:
                return None
            if row["expires_at"] <= now_ts:
                conn.execute("BEGIN IMMEDIATE;")
                try:
                    conn.execute(
                        "DELETE FROM analysis_cache WHERE cache_key = ? AND expires_at <= ?",
                        (cache_key, now_ts),
                    )
                    conn.execute("COMMIT;")
                except BaseException:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK;")
                    raise
                return None
            return _row_to_cache(row)

        return await self._run(_op)

    async def upsert_cache_entry(
        self,
        cache_key: str,
        analysis_json: str,
        *,
        created_at: datetime,
        expires_at: datetime,
    ) -> None:
        """Insert or update a cached validated analysis entry."""
        created_ts = format_utc_timestamp(created_at)
        expires_ts = format_utc_timestamp(expires_at)

        def _op(conn: sqlite3.Connection) -> None:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute(
                    """
                    INSERT INTO analysis_cache (cache_key, analysis_json, created_at, expires_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        analysis_json = excluded.analysis_json,
                        created_at = excluded.created_at,
                        expires_at = excluded.expires_at
                    """,
                    (cache_key, analysis_json, created_ts, expires_ts),
                )
                conn.execute("COMMIT;")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise

        await self._run(_op)

    async def delete_cache_entry(self, cache_key: str) -> None:
        """Delete a single cache entry by key."""

        def _op(conn: sqlite3.Connection) -> None:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute("DELETE FROM analysis_cache WHERE cache_key = ?", (cache_key,))
                conn.execute("COMMIT;")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise

        await self._run(_op)

    async def purge_expired_cache(self, *, now: datetime | None = None) -> int:
        """Delete all expired rows from `analysis_cache` and return deleted count."""
        now_ts = format_utc_timestamp(now or self._clock())

        def _op(conn: sqlite3.Connection) -> int:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                cursor = conn.execute(
                    "DELETE FROM analysis_cache WHERE expires_at <= ?",
                    (now_ts,),
                )
                conn.execute("COMMIT;")
                return int(cursor.rowcount)
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise

        return await self._run(_op)

    async def get_persisted_stats(self, *, now: datetime | None = None) -> PersistedStats:
        """Query aggregate persisted counts from SQLite tables."""
        now_ts = format_utc_timestamp(now or self._clock())

        def _query(conn: sqlite3.Connection) -> PersistedStats:
            ticket_rows = conn.execute(
                """
                SELECT processing_status, COUNT(*) AS cnt
                FROM tickets
                GROUP BY processing_status
                """
            ).fetchall()
            counts_by_status = {row["processing_status"]: int(row["cnt"]) for row in ticket_rows}

            cache_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_cache,
                    COALESCE(SUM(CASE WHEN expires_at > ? THEN 1 ELSE 0 END), 0) AS active_cache
                FROM analysis_cache
                """,
                (now_ts,),
            ).fetchone()

            total_tickets = sum(counts_by_status.values())
            return PersistedStats(
                total_tickets=total_tickets,
                pending_tickets=counts_by_status.get(ProcessingStatus.PENDING.value, 0),
                processing_tickets=counts_by_status.get(ProcessingStatus.PROCESSING.value, 0),
                completed_tickets=counts_by_status.get(ProcessingStatus.COMPLETED.value, 0),
                failed_tickets=counts_by_status.get(ProcessingStatus.FAILED.value, 0),
                active_cache_entries=int(cache_row["active_cache"]) if cache_row else 0,
                total_cache_entries=int(cache_row["total_cache"]) if cache_row else 0,
            )

        return await self._run(_query)
