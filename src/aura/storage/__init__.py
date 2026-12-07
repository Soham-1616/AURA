"""Persistent SQLite storage and append-only audit trails for AURA."""

from aura.storage.audit_repo import (
    AuditEventRecord,
    AuditEventType,
    MissionRecord,
    SQLiteAuditRepository,
    TelemetryHistoryRecord,
)
from aura.storage.database import (
    CURRENT_SCHEMA_VERSION,
    AuditRepositoryError,
    SQLiteDatabase,
)

__all__ = [
    "AuditEventRecord",
    "AuditEventType",
    "AuditRepositoryError",
    "CURRENT_SCHEMA_VERSION",
    "MissionRecord",
    "SQLiteAuditRepository",
    "SQLiteDatabase",
    "TelemetryHistoryRecord",
]
