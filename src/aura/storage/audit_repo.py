"""Persistent SQLite audit repository for AURA missions, events, and telemetry."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import Field

from aura.core.schemas import (
    ExecutionPhase,
    PlannedMission,
    SafetyReport,
    SafetyStatus,
    StrictBaseModel,
)
from aura.simulation.models import TelemetrySnapshot
from aura.storage.database import AuditRepositoryError, SQLiteDatabase


class AuditEventType(str, Enum):
    """Canonical append-only audit event categories."""

    MISSION_PLANNED = "MISSION_PLANNED"
    SAFETY_EVALUATED = "SAFETY_EVALUATED"
    MISSION_APPROVED = "MISSION_APPROVED"
    MISSION_REJECTED = "MISSION_REJECTED"
    SIM_INITIALIZED = "SIM_INITIALIZED"
    EXECUTION_STARTED = "EXECUTION_STARTED"
    EXECUTION_PAUSED = "EXECUTION_PAUSED"
    EXECUTION_RESUMED = "EXECUTION_RESUMED"
    EXECUTION_COMPLETED = "EXECUTION_COMPLETED"
    EXECUTION_STOPPED = "EXECUTION_STOPPED"
    EXECUTION_FAILED = "EXECUTION_FAILED"
    EMERGENCY_STOP = "EMERGENCY_STOP"
    FAULT_INJECTED = "FAULT_INJECTED"


class MissionRecord(StrictBaseModel):
    """Stored summary and serialized canonical mission record."""

    mission_id: str
    vehicle_id: str
    scenario_id: str
    goal_type: str
    plan_hash: str
    safety_status: SafetyStatus
    current_phase: ExecutionPhase
    operator_approved: bool
    approved_by: str | None = None
    approved_at_utc: datetime | None = None
    planned_mission: PlannedMission
    safety_report: SafetyReport
    created_at_utc: datetime
    updated_at_utc: datetime


class AuditEventRecord(StrictBaseModel):
    """Immutable chronological audit log entry."""

    seq_no: int = Field(..., ge=1)
    event_id: str
    mission_id: str
    event_type: AuditEventType
    actor: str
    phase: ExecutionPhase | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at_utc: datetime


class TelemetryHistoryRecord(StrictBaseModel):
    """Persisted telemetry snapshot entry."""

    seq_no: int = Field(..., ge=1)
    snapshot_id: str
    mission_id: str
    snapshot: TelemetrySnapshot


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteAuditRepository:
    """Append-only SQLite repository for mission lifecycle, safety, and telemetry audit trails."""

    def __init__(self, db_path: str | Path = "data/aura_audit.db") -> None:
        self._db = SQLiteDatabase(db_path)

    @property
    def database(self) -> SQLiteDatabase:
        """Expose underlying database manager (primarily for schema/diagnostics)."""
        return self._db

    def get_schema_version(self) -> int:
        return self._db.get_schema_version()

    def close(self) -> None:
        self._db.close()

    def create_mission(self, planned: PlannedMission, actor: str = "planner") -> MissionRecord:
        """Persist a new planned mission and append initial planning & safety audit events."""
        now_iso = _utc_now_iso()
        initial_phase = (
            ExecutionPhase.PENDING_APPROVAL
            if planned.safety_report.status == SafetyStatus.APPROVED
            else ExecutionPhase.REJECTED
        )
        intent_json = planned.intent.model_dump_json()
        planned_json = planned.model_dump_json()
        safety_json = planned.safety_report.model_dump_json()

        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO missions (
                    mission_id, vehicle_id, scenario_id, goal_type, plan_hash,
                    safety_status, current_phase, operator_approved, approved_by,
                    approved_at_utc, intent_json, planned_mission_json,
                    safety_report_json, created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, NULL, NULL, ?, ?, ?, ?, ?)
                """,
                (
                    planned.mission_id,
                    planned.vehicle_id,
                    planned.scenario_id,
                    planned.intent.goal_type.value,
                    planned.plan_hash,
                    planned.safety_report.status.value,
                    initial_phase.value,
                    intent_json,
                    planned_json,
                    safety_json,
                    now_iso,
                    now_iso,
                ),
            )

            self._insert_event(
                conn=conn,
                mission_id=planned.mission_id,
                event_type=AuditEventType.MISSION_PLANNED,
                actor=actor,
                phase=initial_phase,
                payload={
                    "plan_hash": planned.plan_hash,
                    "waypoint_count": len(planned.waypoints),
                    "total_distance_m": planned.total_distance_m,
                    "estimated_duration_s": planned.estimated_duration_s,
                    "estimated_remaining_battery_pct": planned.energy_report.estimated_remaining_pct,
                },
                created_at_utc=now_iso,
            )

            self._insert_event(
                conn=conn,
                mission_id=planned.mission_id,
                event_type=AuditEventType.SAFETY_EVALUATED,
                actor="safety_gate",
                phase=initial_phase,
                payload={
                    "safety_status": planned.safety_report.status.value,
                    "blocking_reasons": planned.safety_report.blocking_reasons,
                    "rules": [r.model_dump(mode="json") for r in planned.safety_report.rules],
                },
                created_at_utc=now_iso,
            )

            if planned.safety_report.status == SafetyStatus.REJECTED:
                self._insert_event(
                    conn=conn,
                    mission_id=planned.mission_id,
                    event_type=AuditEventType.MISSION_REJECTED,
                    actor="safety_gate",
                    phase=ExecutionPhase.REJECTED,
                    payload={"reasons": planned.safety_report.blocking_reasons},
                    created_at_utc=now_iso,
                )

        record = self.get_mission(planned.mission_id)
        if record is None:
            raise AuditRepositoryError(f"Mission '{planned.mission_id}' missing immediately after insert")
        return record

    def record_approval(
        self, mission_id: str, plan_hash: str, operator_id: str
    ) -> MissionRecord:
        """Bind explicit operator approval to a safety-approved mission's SHA-256 plan hash."""
        if not operator_id.strip():
            raise AuditRepositoryError("operator_id cannot be empty")
        now_iso = _utc_now_iso()

        with self._db.transaction() as conn:
            row = conn.execute(
                "SELECT safety_status, plan_hash, current_phase FROM missions WHERE mission_id = ?",
                (mission_id,),
            ).fetchone()
            if row is None:
                raise AuditRepositoryError(f"Mission '{mission_id}' not found")
            if row["safety_status"] != SafetyStatus.APPROVED.value:
                raise AuditRepositoryError(
                    f"Cannot approve mission '{mission_id}': safety_status is {row['safety_status']}"
                )
            if row["plan_hash"] != plan_hash:
                raise AuditRepositoryError(
                    f"Plan hash mismatch approving mission '{mission_id}'"
                )
            if row["current_phase"] == ExecutionPhase.REJECTED.value:
                raise AuditRepositoryError(
                    f"Mission '{mission_id}' has already been rejected and cannot be approved"
                )

            conn.execute(
                """
                UPDATE missions
                SET operator_approved = 1,
                    approved_by = ?,
                    approved_at_utc = ?,
                    current_phase = ?,
                    updated_at_utc = ?
                WHERE mission_id = ?
                """,
                (
                    operator_id,
                    now_iso,
                    ExecutionPhase.APPROVED.value,
                    now_iso,
                    mission_id,
                ),
            )
            self._insert_event(
                conn=conn,
                mission_id=mission_id,
                event_type=AuditEventType.MISSION_APPROVED,
                actor=f"operator:{operator_id}",
                phase=ExecutionPhase.APPROVED,
                payload={"approved_plan_hash": plan_hash, "operator_id": operator_id},
                created_at_utc=now_iso,
            )

        record = self.get_mission(mission_id)
        assert record is not None
        return record

    def record_rejection(
        self, mission_id: str, actor: str, reason: str
    ) -> MissionRecord:
        """Record explicit mission rejection and append an audit event."""
        now_iso = _utc_now_iso()
        with self._db.transaction() as conn:
            row = conn.execute(
                "SELECT mission_id FROM missions WHERE mission_id = ?", (mission_id,)
            ).fetchone()
            if row is None:
                raise AuditRepositoryError(f"Mission '{mission_id}' not found")

            conn.execute(
                """
                UPDATE missions
                SET operator_approved = 0,
                    current_phase = ?,
                    updated_at_utc = ?
                WHERE mission_id = ?
                """,
                (ExecutionPhase.REJECTED.value, now_iso, mission_id),
            )
            self._insert_event(
                conn=conn,
                mission_id=mission_id,
                event_type=AuditEventType.MISSION_REJECTED,
                actor=actor,
                phase=ExecutionPhase.REJECTED,
                payload={"reason": reason},
                created_at_utc=now_iso,
            )

        record = self.get_mission(mission_id)
        assert record is not None
        return record

    def update_mission_phase_and_log_event(
        self,
        mission_id: str,
        phase: ExecutionPhase,
        event_type: AuditEventType,
        actor: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        """Atomically update current mission phase and append an immutable audit event."""
        now_iso = _utc_now_iso()
        with self._db.transaction() as conn:
            cursor = conn.execute(
                "UPDATE missions SET current_phase = ?, updated_at_utc = ? WHERE mission_id = ?",
                (phase.value, now_iso, mission_id),
            )
            if cursor.rowcount == 0:
                raise AuditRepositoryError(f"Mission '{mission_id}' not found")
            self._insert_event(
                conn=conn,
                mission_id=mission_id,
                event_type=event_type,
                actor=actor,
                phase=phase,
                payload=payload or {},
                created_at_utc=now_iso,
            )

    def append_event(
        self,
        mission_id: str,
        event_type: AuditEventType,
        actor: str,
        phase: ExecutionPhase | None = None,
        payload: dict[str, Any] | None = None,
    ) -> str:
        """Append an immutable audit event for an existing mission."""
        now_iso = _utc_now_iso()
        with self._db.transaction() as conn:
            event_id = self._insert_event(
                conn=conn,
                mission_id=mission_id,
                event_type=event_type,
                actor=actor,
                phase=phase,
                payload=payload or {},
                created_at_utc=now_iso,
            )
        return event_id

    def record_telemetry_snapshot(self, mission_id: str, snapshot: TelemetrySnapshot) -> str:
        """Persist a normalized telemetry snapshot in append-only storage."""
        snapshot_id = uuid.uuid4().hex
        faults_json = json.dumps([f.value for f in snapshot.active_faults])
        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO telemetry_snapshots (
                    snapshot_id, mission_id, timestamp_utc, sim_elapsed_s, phase,
                    waypoint_index, east_m, north_m, altitude_m, lat_deg, lon_deg,
                    gps_fix_valid, ground_speed_mps, heading_deg, battery_pct,
                    link_ok, is_stale, active_faults_json, status_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot_id,
                    mission_id,
                    snapshot.timestamp_utc.isoformat(),
                    snapshot.sim_elapsed_s,
                    snapshot.phase.value,
                    snapshot.current_waypoint_index,
                    snapshot.east_m,
                    snapshot.north_m,
                    snapshot.altitude_m,
                    snapshot.lat_deg,
                    snapshot.lon_deg,
                    1 if snapshot.gps_fix_valid else 0,
                    snapshot.ground_speed_mps,
                    snapshot.heading_deg,
                    snapshot.battery_pct,
                    1 if snapshot.link_ok else 0,
                    1 if snapshot.is_stale else 0,
                    faults_json,
                    snapshot.status_message,
                ),
            )
        return snapshot_id

    def get_mission(self, mission_id: str) -> MissionRecord | None:
        """Retrieve a single mission record by mission_id."""
        with self._db.read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM missions WHERE mission_id = ?", (mission_id,)
            ).fetchone()
            if row is None:
                return None
            return self._row_to_mission_record(row)

    def list_missions(self, limit: int = 100) -> list[MissionRecord]:
        """Retrieve mission history ordered by most recently created first."""
        if limit <= 0:
            raise ValueError("limit must be positive")
        with self._db.read_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM missions ORDER BY created_at_utc DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._row_to_mission_record(r) for r in rows]

    def get_mission_events(self, mission_id: str) -> list[AuditEventRecord]:
        """Retrieve all audit events for a mission in strict chronological sequence."""
        with self._db.read_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_events WHERE mission_id = ? ORDER BY seq_no ASC",
                (mission_id,),
            ).fetchall()
            return [
                AuditEventRecord(
                    seq_no=int(r["seq_no"]),
                    event_id=r["event_id"],
                    mission_id=r["mission_id"],
                    event_type=AuditEventType(r["event_type"]),
                    actor=r["actor"],
                    phase=ExecutionPhase(r["phase"]) if r["phase"] else None,
                    payload=json.loads(r["payload_json"]),
                    created_at_utc=datetime.fromisoformat(r["created_at_utc"]),
                )
                for r in rows
            ]

    def get_telemetry_history(self, mission_id: str) -> list[TelemetryHistoryRecord]:
        """Retrieve recorded telemetry snapshots for a mission in chronological sequence."""
        with self._db.read_connection() as conn:
            vehicle_id = self._lookup_vehicle_id(conn, mission_id)
            rows = conn.execute(
                "SELECT * FROM telemetry_snapshots WHERE mission_id = ? ORDER BY seq_no ASC",
                (mission_id,),
            ).fetchall()
            history: list[TelemetryHistoryRecord] = []
            for r in rows:
                faults = json.loads(r["active_faults_json"])
                snap = TelemetrySnapshot(
                    mission_id=r["mission_id"],
                    vehicle_id=vehicle_id,
                    timestamp_utc=datetime.fromisoformat(r["timestamp_utc"]),
                    sim_elapsed_s=float(r["sim_elapsed_s"]),
                    phase=ExecutionPhase(r["phase"]),
                    current_waypoint_index=int(r["waypoint_index"]),
                    east_m=float(r["east_m"]),
                    north_m=float(r["north_m"]),
                    altitude_m=float(r["altitude_m"]),
                    lat_deg=float(r["lat_deg"]) if r["lat_deg"] is not None else None,
                    lon_deg=float(r["lon_deg"]) if r["lon_deg"] is not None else None,
                    gps_fix_valid=bool(r["gps_fix_valid"]),
                    ground_speed_mps=float(r["ground_speed_mps"]),
                    heading_deg=float(r["heading_deg"]),
                    battery_pct=float(r["battery_pct"]),
                    link_ok=bool(r["link_ok"]),
                    is_stale=bool(r["is_stale"]),
                    active_faults=faults,
                    status_message=r["status_message"],
                )
                history.append(
                    TelemetryHistoryRecord(
                        seq_no=int(r["seq_no"]),
                        snapshot_id=r["snapshot_id"],
                        mission_id=r["mission_id"],
                        snapshot=snap,
                    )
                )
            return history

    def _lookup_vehicle_id(self, conn: Any, mission_id: str) -> str:
        row = conn.execute(
            "SELECT vehicle_id FROM missions WHERE mission_id = ?", (mission_id,)
        ).fetchone()
        return str(row["vehicle_id"]) if row else "unknown"

    def _insert_event(
        self,
        conn: Any,
        mission_id: str,
        event_type: AuditEventType,
        actor: str,
        phase: ExecutionPhase | None,
        payload: dict[str, Any],
        created_at_utc: str,
    ) -> str:
        event_id = uuid.uuid4().hex
        conn.execute(
            """
            INSERT INTO audit_events (
                event_id, mission_id, event_type, actor, phase, payload_json, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                mission_id,
                event_type.value,
                actor,
                phase.value if phase else None,
                json.dumps(payload, sort_keys=True),
                created_at_utc,
            ),
        )
        return event_id

    def _row_to_mission_record(self, row: Any) -> MissionRecord:
        return MissionRecord(
            mission_id=row["mission_id"],
            vehicle_id=row["vehicle_id"],
            scenario_id=row["scenario_id"],
            goal_type=row["goal_type"],
            plan_hash=row["plan_hash"],
            safety_status=SafetyStatus(row["safety_status"]),
            current_phase=ExecutionPhase(row["current_phase"]),
            operator_approved=bool(row["operator_approved"]),
            approved_by=row["approved_by"],
            approved_at_utc=(
                datetime.fromisoformat(row["approved_at_utc"])
                if row["approved_at_utc"]
                else None
            ),
            planned_mission=PlannedMission.model_validate_json(row["planned_mission_json"]),
            safety_report=SafetyReport.model_validate_json(row["safety_report_json"]),
            created_at_utc=datetime.fromisoformat(row["created_at_utc"]),
            updated_at_utc=datetime.fromisoformat(row["updated_at_utc"]),
        )
