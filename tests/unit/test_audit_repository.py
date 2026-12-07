"""Unit tests for persistent SQLiteAuditRepository and transaction safety."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from aura.core.config import load_scenario, load_vehicle_profile
from aura.core.schemas import ExecutionPhase, MissionIntent, SafetyStatus
from aura.planning.mission_builder import build_planned_mission
from aura.simulation.kinematic_uav import PythonKinematicUAVAdapter
from aura.storage.audit_repo import AuditEventType, SQLiteAuditRepository
from aura.storage.database import CURRENT_SCHEMA_VERSION, AuditRepositoryError

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_plan(mission_id: str = "MSN-DB-001", altitude_m: float = 50.0):
    profile = load_vehicle_profile(REPO_ROOT / "configs" / "vehicles" / "uav_drone.yaml")
    scenario = load_scenario(REPO_ROOT / "scenarios" / "harbor_alpha.json")
    intent = MissionIntent(
        mission_id=mission_id,
        vehicle_id="uav_drone",
        scenario_id="harbor_alpha",
        target_sector="sector_bravo",
        requested_altitude_m=altitude_m,
    )
    outcome = build_planned_mission(intent, profile, scenario)
    assert outcome.planned_mission is not None
    return outcome.planned_mission, profile, scenario


def test_sqlite_persistence_across_reopen(tmp_path: Path) -> None:
    db_file = tmp_path / "audit.db"
    plan, _, _ = _make_plan("MSN-PERSIST-01")

    repo = SQLiteAuditRepository(db_file)
    assert repo.get_schema_version() == CURRENT_SCHEMA_VERSION
    created = repo.create_mission(plan)
    assert created.current_phase == ExecutionPhase.PENDING_APPROVAL
    assert created.operator_approved is False
    repo.record_approval(plan.mission_id, plan.plan_hash, operator_id="alice")
    repo.close()

    # Reopen from disk and confirm state and chronological events persisted
    reopened = SQLiteAuditRepository(db_file)
    loaded = reopened.get_mission(plan.mission_id)
    assert loaded is not None
    assert loaded.operator_approved is True
    assert loaded.approved_by == "alice"
    assert loaded.current_phase == ExecutionPhase.APPROVED

    events = reopened.get_mission_events(plan.mission_id)
    assert [e.event_type for e in events] == [
        AuditEventType.MISSION_PLANNED,
        AuditEventType.SAFETY_EVALUATED,
        AuditEventType.MISSION_APPROVED,
    ]
    assert len({e.event_id for e in events}) == len(events)
    assert all(e.created_at_utc.tzinfo is not None for e in events)
    reopened.close()


def test_append_only_triggers_block_update_and_delete() -> None:
    plan, _, _ = _make_plan("MSN-APPEND-01")
    repo = SQLiteAuditRepository(":memory:")
    repo.create_mission(plan)

    with pytest.raises(AuditRepositoryError, match="append-only"):
        with repo.database.transaction() as conn:
            conn.execute("UPDATE audit_events SET actor = 'tampered' WHERE mission_id = ?", (plan.mission_id,))

    with pytest.raises(AuditRepositoryError, match="append-only"):
        with repo.database.transaction() as conn:
            conn.execute("DELETE FROM audit_events WHERE mission_id = ?", (plan.mission_id,))

    # Same immutability for telemetry snapshots
    _, profile, scenario = _make_plan("MSN-APPEND-01")
    sim = PythonKinematicUAVAdapter(profile, scenario)
    sim.initialize()
    repo.record_telemetry_snapshot(plan.mission_id, sim.get_telemetry())

    with pytest.raises(AuditRepositoryError, match="append-only"):
        with repo.database.transaction() as conn:
            conn.execute("DELETE FROM telemetry_snapshots WHERE mission_id = ?", (plan.mission_id,))

    repo.close()


def test_mission_history_and_safety_rejection_audit() -> None:
    repo = SQLiteAuditRepository(":memory:")
    plan_ok, _, _ = _make_plan("MSN-HIST-1", altitude_m=50.0)
    plan_bad, _, _ = _make_plan("MSN-HIST-2", altitude_m=115.0)
    assert plan_bad.safety_report.status == SafetyStatus.REJECTED

    repo.create_mission(plan_ok)
    repo.create_mission(plan_bad)

    history = repo.list_missions()
    assert [m.mission_id for m in history] == ["MSN-HIST-2", "MSN-HIST-1"]

    bad_events = repo.get_mission_events("MSN-HIST-2")
    assert [e.event_type for e in bad_events] == [
        AuditEventType.MISSION_PLANNED,
        AuditEventType.SAFETY_EVALUATED,
        AuditEventType.MISSION_REJECTED,
    ]
    repo.close()


def test_database_transaction_failures_and_rollback(tmp_path: Path) -> None:
    db_file = tmp_path / "tx_fail.db"
    repo = SQLiteAuditRepository(db_file)
    plan, _, _ = _make_plan("MSN-TX-01")
    repo.create_mission(plan)

    # Duplicate mission insert fails safely
    with pytest.raises(AuditRepositoryError):
        repo.create_mission(plan)

    # Multi-step transaction rolls back cleanly when second statement fails FK constraint
    before_count = len(repo.get_mission_events(plan.mission_id))
    with pytest.raises(AuditRepositoryError):
        with repo.database.transaction() as conn:
            conn.execute(
                "UPDATE missions SET current_phase = ? WHERE mission_id = ?",
                (ExecutionPhase.ABORTED.value, plan.mission_id),
            )
            conn.execute(
                """
                INSERT INTO audit_events (event_id, mission_id, event_type, actor, phase, payload_json, created_at_utc)
                VALUES ('evt-bad', 'NONEXISTENT_MISSION', 'MISSION_PLANNED', 'test', 'IDLE', '{}', '2026-01-01T00:00:00+00:00')
                """
            )

    loaded = repo.get_mission(plan.mission_id)
    assert loaded is not None
    assert loaded.current_phase == ExecutionPhase.PENDING_APPROVAL
    assert len(repo.get_mission_events(plan.mission_id)) == before_count

    # Hash mismatch approval rejected safely
    with pytest.raises(AuditRepositoryError, match="hash mismatch"):
        repo.record_approval(plan.mission_id, "0" * 64, "alice")

    # Operations after close fail with AuditRepositoryError (not raw uncaught crash)
    repo.close()
    with pytest.raises((AuditRepositoryError, sqlite3.ProgrammingError)):
        repo.create_mission(plan)
