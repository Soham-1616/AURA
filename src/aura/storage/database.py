"""SQLite database initialization, schema versioning, and safe transaction management."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

CURRENT_SCHEMA_VERSION = 1


class AuditRepositoryError(Exception):
    """Raised when an audit database read, write, or migration fails."""


_MIGRATION_V1_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS schema_migrations (
        version INTEGER PRIMARY KEY,
        applied_at_utc TEXT NOT NULL,
        description TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS missions (
        mission_id TEXT PRIMARY KEY,
        vehicle_id TEXT NOT NULL,
        scenario_id TEXT NOT NULL,
        goal_type TEXT NOT NULL,
        plan_hash TEXT NOT NULL,
        safety_status TEXT NOT NULL,
        current_phase TEXT NOT NULL,
        operator_approved INTEGER NOT NULL DEFAULT 0,
        approved_by TEXT,
        approved_at_utc TEXT,
        intent_json TEXT NOT NULL,
        planned_mission_json TEXT NOT NULL,
        safety_report_json TEXT NOT NULL,
        created_at_utc TEXT NOT NULL,
        updated_at_utc TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS audit_events (
        seq_no INTEGER PRIMARY KEY AUTOINCREMENT,
        event_id TEXT NOT NULL UNIQUE,
        mission_id TEXT NOT NULL,
        event_type TEXT NOT NULL,
        actor TEXT NOT NULL,
        phase TEXT,
        payload_json TEXT NOT NULL,
        created_at_utc TEXT NOT NULL,
        FOREIGN KEY (mission_id) REFERENCES missions(mission_id) ON DELETE RESTRICT
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_audit_events_mission_seq
    ON audit_events (mission_id, seq_no)
    """,
    """
    CREATE TRIGGER IF NOT EXISTS prevent_audit_event_update
    BEFORE UPDATE ON audit_events
    BEGIN
        SELECT RAISE(ABORT, 'audit_events is strictly append-only; updates are forbidden');
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS prevent_audit_event_delete
    BEFORE DELETE ON audit_events
    BEGIN
        SELECT RAISE(ABORT, 'audit_events is strictly append-only; deletes are forbidden');
    END
    """,
    """
    CREATE TABLE IF NOT EXISTS telemetry_snapshots (
        seq_no INTEGER PRIMARY KEY AUTOINCREMENT,
        snapshot_id TEXT NOT NULL UNIQUE,
        mission_id TEXT NOT NULL,
        timestamp_utc TEXT NOT NULL,
        sim_elapsed_s REAL NOT NULL,
        phase TEXT NOT NULL,
        waypoint_index INTEGER NOT NULL,
        east_m REAL NOT NULL,
        north_m REAL NOT NULL,
        altitude_m REAL NOT NULL,
        lat_deg REAL,
        lon_deg REAL,
        gps_fix_valid INTEGER NOT NULL,
        ground_speed_mps REAL NOT NULL,
        heading_deg REAL NOT NULL,
        battery_pct REAL NOT NULL,
        link_ok INTEGER NOT NULL,
        is_stale INTEGER NOT NULL,
        active_faults_json TEXT NOT NULL,
        status_message TEXT NOT NULL,
        FOREIGN KEY (mission_id) REFERENCES missions(mission_id) ON DELETE RESTRICT
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_telemetry_mission_seq
    ON telemetry_snapshots (mission_id, seq_no)
    """,
    """
    CREATE TRIGGER IF NOT EXISTS prevent_telemetry_update
    BEFORE UPDATE ON telemetry_snapshots
    BEGIN
        SELECT RAISE(ABORT, 'telemetry_snapshots is strictly append-only; updates are forbidden');
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS prevent_telemetry_delete
    BEFORE DELETE ON telemetry_snapshots
    BEGIN
        SELECT RAISE(ABORT, 'telemetry_snapshots is strictly append-only; deletes are forbidden');
    END
    """,
)


class SQLiteDatabase:
    """Thread-safe SQLite connection manager with explicit transactions and migrations."""

    def __init__(self, db_path: str | Path) -> None:
        self._raw_path = str(db_path)
        self._lock = threading.RLock()
        try:
            if self._raw_path != ":memory:":
                Path(self._raw_path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(
                self._raw_path,
                check_same_thread=False,
                isolation_level=None,
            )
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA foreign_keys = ON")
            if self._raw_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
            self._apply_migrations()
        except sqlite3.Error as exc:
            raise AuditRepositoryError(f"Failed to initialize SQLite database '{self._raw_path}': {exc}") from exc

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Provide an atomic SQLite transaction with automatic rollback on failure."""
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
            except sqlite3.Error as exc:
                raise AuditRepositoryError(f"Failed to begin SQLite transaction: {exc}") from exc
            try:
                yield self._conn
                self._conn.execute("COMMIT")
            except AuditRepositoryError:
                self._safe_rollback()
                raise
            except sqlite3.Error as exc:
                self._safe_rollback()
                raise AuditRepositoryError(f"SQLite transaction failed: {exc}") from exc
            except Exception as exc:
                self._safe_rollback()
                raise AuditRepositoryError(f"Unexpected error during database transaction: {exc}") from exc

    @contextmanager
    def read_connection(self) -> Iterator[sqlite3.Connection]:
        """Acquire lock for safe read queries."""
        with self._lock:
            yield self._conn

    def _safe_rollback(self) -> None:
        try:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass

    def _apply_migrations(self) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at_utc TEXT NOT NULL,
                    description TEXT NOT NULL
                )
                """
            )
            row = conn.execute("SELECT COALESCE(MAX(version), 0) AS ver FROM schema_migrations").fetchone()
            current_ver = int(row["ver"]) if row else 0
            if current_ver < 1:
                for stmt in _MIGRATION_V1_STATEMENTS:
                    conn.execute(stmt)
                now_utc = datetime.now(timezone.utc).isoformat()
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at_utc, description) VALUES (?, ?, ?)",
                    (1, now_utc, "Initial AURA audit schema v1 with append-only triggers"),
                )

    def get_schema_version(self) -> int:
        """Return the highest applied database schema version."""
        with self.read_connection() as conn:
            try:
                row = conn.execute("SELECT COALESCE(MAX(version), 0) AS ver FROM schema_migrations").fetchone()
                return int(row["ver"]) if row else 0
            except sqlite3.Error as exc:
                raise AuditRepositoryError(f"Failed to read schema version: {exc}") from exc

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error as exc:
                raise AuditRepositoryError(f"Failed to close database: {exc}") from exc
