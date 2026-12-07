"""Integration tests for MissionExecutionService linking planning, audit, and simulator."""

from __future__ import annotations

from pathlib import Path

import pytest

from aura.core.config import load_scenario, load_vehicle_profile
from aura.core.schemas import ExecutionPhase, MissionIntent
from aura.planning.mission_builder import build_planned_mission
from aura.services.mission_service import MissionExecutionService
from aura.simulation.kinematic_uav import PythonKinematicUAVAdapter
from aura.simulation.models import (
    FaultInjectionRule,
    FaultType,
    MissionAuthorizationError,
)
from aura.storage.audit_repo import AuditEventType, SQLiteAuditRepository

REPO_ROOT = Path(__file__).resolve().parents[2]


def _setup_service(
    db_path: str | Path = ":memory:",
    fault_rules: list[FaultInjectionRule] | None = None,
):
    profile = load_vehicle_profile(REPO_ROOT / "configs" / "vehicles" / "uav_drone.yaml")
    scenario = load_scenario(REPO_ROOT / "scenarios" / "harbor_alpha.json")
    repo = SQLiteAuditRepository(db_path)
    sim = PythonKinematicUAVAdapter(profile, scenario, fault_rules=fault_rules)
    service = MissionExecutionService(audit_repo=repo, simulator=sim)
    service.initialize_simulator()
    return service, repo, profile, scenario


def test_full_authorized_mission_lifecycle_and_audit_trail(tmp_path: Path) -> None:
    service, repo, profile, scenario = _setup_service(tmp_path / "aura.db")
    intent = MissionIntent(
        mission_id="MSN-E2E-001",
        vehicle_id="uav_drone",
        scenario_id="harbor_alpha",
        target_sector="sector_bravo",
        requested_altitude_m=45.0,
        inspect_duration_s=20.0,
    )
    outcome = build_planned_mission(intent, profile, scenario)
    assert outcome.success and outcome.planned_mission is not None
    planned = outcome.planned_mission

    rec = service.register_planned_mission(planned)
    assert rec.current_phase == ExecutionPhase.PENDING_APPROVAL

    approved_rec = service.approve_mission(
        mission_id=planned.mission_id,
        plan_hash=planned.plan_hash,
        operator_id="soham",
    )
    assert approved_rec.operator_approved is True

    start_state = service.start_mission(planned.mission_id)
    assert start_state.phase == ExecutionPhase.RUNNING

    # Run a few ticks, pause, resume, then finish
    service.step_simulation(planned.mission_id, 10.0)
    assert service.pause_mission(planned.mission_id, "soham").phase == ExecutionPhase.PAUSED
    assert service.resume_mission(planned.mission_id, "soham").phase == ExecutionPhase.RUNNING

    final_state = service.run_mission_to_completion(planned.mission_id, dt_s=5.0)
    assert final_state.phase == ExecutionPhase.COMPLETED

    events = service.get_mission_events(planned.mission_id)
    event_types = [e.event_type for e in events]
    assert event_types == [
        AuditEventType.MISSION_PLANNED,
        AuditEventType.SAFETY_EVALUATED,
        AuditEventType.MISSION_APPROVED,
        AuditEventType.EXECUTION_STARTED,
        AuditEventType.EXECUTION_PAUSED,
        AuditEventType.EXECUTION_RESUMED,
        AuditEventType.EXECUTION_COMPLETED,
    ]
    telemetry = service.get_telemetry_history(planned.mission_id)
    assert len(telemetry) > 5
    assert telemetry[-1].snapshot.phase == ExecutionPhase.COMPLETED
    repo.close()


def test_service_blocks_unapproved_and_safety_rejected_missions() -> None:
    service, repo, profile, scenario = _setup_service()

    # 1. Safety-approved plan without operator approval cannot start
    intent_ok = MissionIntent(
        mission_id="MSN-NO-APPROVAL",
        vehicle_id="uav_drone",
        scenario_id="harbor_alpha",
        target_sector="sector_bravo",
        requested_altitude_m=45.0,
    )
    planned_ok = build_planned_mission(intent_ok, profile, scenario).planned_mission
    assert planned_ok is not None
    service.register_planned_mission(planned_ok)

    with pytest.raises(MissionAuthorizationError, match="operator approval"):
        service.start_mission(planned_ok.mission_id)

    # 2. Safety-rejected plan cannot be approved or started
    intent_bad = MissionIntent(
        mission_id="MSN-SAFETY-FAIL",
        vehicle_id="uav_drone",
        scenario_id="harbor_alpha",
        target_sector="sector_bravo",
        requested_altitude_m=115.0,
    )
    planned_bad = build_planned_mission(intent_bad, profile, scenario).planned_mission
    assert planned_bad is not None
    service.register_planned_mission(planned_bad)

    with pytest.raises(MissionAuthorizationError, match="Safety gate"):
        service.start_mission(planned_bad.mission_id)

    repo.close()


def test_service_logs_fault_and_emergency_stop_events() -> None:
    # Fault injection path
    fault_rule = FaultInjectionRule(
        fault_type=FaultType.GPS_FAILURE,
        trigger_at_elapsed_s=5.0,
    )
    service, repo, profile, scenario = _setup_service(fault_rules=[fault_rule])
    intent = MissionIntent(
        mission_id="MSN-FAULT-001",
        vehicle_id="uav_drone",
        scenario_id="harbor_alpha",
        target_sector="sector_bravo",
        requested_altitude_m=45.0,
    )
    planned = build_planned_mission(intent, profile, scenario).planned_mission
    assert planned is not None

    service.register_planned_mission(planned)
    service.approve_mission(planned.mission_id, planned.plan_hash, "soham")
    service.start_mission(planned.mission_id)
    final_state = service.run_mission_to_completion(planned.mission_id, dt_s=2.0)

    assert final_state.phase == ExecutionPhase.FAILED
    event_types = [e.event_type for e in service.get_mission_events(planned.mission_id)]
    assert AuditEventType.FAULT_INJECTED in event_types
    assert AuditEventType.EXECUTION_FAILED in event_types
    repo.close()

    # Emergency stop path
    service2, repo2, profile2, scenario2 = _setup_service()
    service2.register_planned_mission(planned)
    service2.approve_mission(planned.mission_id, planned.plan_hash, "soham")
    service2.start_mission(planned.mission_id)
    service2.step_simulation(planned.mission_id, 4.0)
    estop = service2.emergency_stop(planned.mission_id, "Airspace intrusion", "soham")

    assert estop.phase == ExecutionPhase.ABORTED
    event_types_2 = [e.event_type for e in service2.get_mission_events(planned.mission_id)]
    assert AuditEventType.EMERGENCY_STOP in event_types_2
    repo2.close()
