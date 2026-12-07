"""Integration tests for LangGraph MissionOrchestrator and interrupt-based human approval."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from aura.ai.mission_parser import NaturalLanguageMissionParser, ParseStatus
from aura.ai.ollama_client import OllamaStructuredClient
from aura.core.config import load_scenario, load_vehicle_profile
from aura.core.schemas import ExecutionPhase, SafetyStatus
from aura.orchestrator.workflow import MissionOrchestrator
from aura.services.mission_service import MissionExecutionService
from aura.simulation.kinematic_uav import PythonKinematicUAVAdapter
from aura.simulation.models import MissionAuthorizationError
from aura.storage.audit_repo import AuditEventType, SQLiteAuditRepository

REPO_ROOT = Path(__file__).resolve().parents[2]


class _StubOllamaBackend:
    def __init__(self, handler: Any) -> None:
        self._handler = handler

    def chat(
        self,
        model: str = "",
        messages: list[dict[str, str]] | None = None,
        *,
        format: dict[str, Any] | str | None = None,
        options: dict[str, Any] | None = None,
    ) -> Any:
        return self._handler(model, messages, format, options)


def _reply(payload: dict[str, Any]) -> dict[str, Any]:
    return {"message": {"content": json.dumps(payload)}}


def _build_orchestrator(handler: Any):
    profile = load_vehicle_profile(REPO_ROOT / "configs" / "vehicles" / "uav_drone.yaml")
    scenario = load_scenario(REPO_ROOT / "scenarios" / "harbor_alpha.json")
    repo = SQLiteAuditRepository(":memory:")
    sim = PythonKinematicUAVAdapter(profile, scenario)
    service = MissionExecutionService(repo, sim)
    service.initialize_simulator()
    client = OllamaStructuredClient(backend=_StubOllamaBackend(handler))
    parser = NaturalLanguageMissionParser(client)
    orchestrator = MissionOrchestrator(
        parser=parser,
        execution_service=service,
        profile=profile,
        scenario=scenario,
        monitor_dt_s=2.0,
    )
    return orchestrator, service, repo


def test_end_to_end_nl_to_approval_and_execution_workflow() -> None:
    orchestrator, service, repo = _build_orchestrator(
        lambda m, msg, fmt, opts: _reply(
            {
                "status": "complete",
                "goal_type": "inspect_area",
                "target_sector": "sector_alpha",
                "requested_altitude_m": 50.0,
                "inspect_duration_s": 60.0,
                "requested_actions": ["TAKEOFF", "GOTO_WAYPOINT", "INSPECT_AREA", "RETURN_TO_BASE", "LAND"],
                "return_to_base": True,
            }
        )
    )

    # Phase 1: Start workflow -> pauses at HUMAN_APPROVAL interrupt
    paused = orchestrator.start_mission_workflow(
        mission_id="MSN-LG-001",
        instruction="Inspect Sector Alpha at 50 meters altitude, hover for 60 seconds and return home.",
    )
    assert paused.awaiting_approval is True
    assert paused.status == "AWAITING_APPROVAL"
    assert paused.parse_result is not None and paused.parse_result.status == ParseStatus.PARSED
    assert paused.approval_packet is not None
    assert paused.approval_packet.interpreted_intent.target_sector == "sector_alpha"
    assert len(paused.approval_packet.waypoints) >= 5
    assert paused.approval_packet.energy_report.is_feasible is True
    assert paused.approval_packet.safety_report.status == SafetyStatus.APPROVED
    assert paused.node_history == [
        "INTERPRET",
        "VALIDATE_SCHEMA",
        "PLAN_ROUTE",
        "ESTIMATE_ENERGY",
        "SAFETY_GATE",
        "HUMAN_APPROVAL",
    ]

    # Unauthorized dispatch before approval must fail
    with pytest.raises(MissionAuthorizationError, match="operator approval"):
        service.start_mission("MSN-LG-001")
    assert service.get_execution_state().phase == ExecutionPhase.READY

    # Check checkpoint persistence via get_workflow_state
    checkpoint_state = orchestrator.get_workflow_state("MSN-LG-001")
    assert checkpoint_state.awaiting_approval is True
    assert checkpoint_state.approval_packet is not None
    assert checkpoint_state.approval_packet.plan_hash == paused.approval_packet.plan_hash

    # Phase 2: Operator approves with exact plan_hash -> DISPATCH -> MONITOR -> COMPLETED
    completed = orchestrator.submit_approval_decision(
        mission_id="MSN-LG-001",
        approved=True,
        operator_id="soham",
        plan_hash=paused.approval_packet.plan_hash,
    )
    assert completed.awaiting_approval is False
    assert completed.status == ExecutionPhase.COMPLETED.value
    assert completed.execution_state is not None
    assert completed.execution_state.phase == ExecutionPhase.COMPLETED
    assert completed.telemetry_snapshot is not None
    assert completed.telemetry_snapshot.battery_pct < 100.0
    assert completed.node_history[-2:] == ["DISPATCH", "MONITOR"]

    events = service.get_mission_events("MSN-LG-001")
    event_types = [e.event_type for e in events]
    assert AuditEventType.MISSION_PLANNED in event_types
    assert AuditEventType.SAFETY_EVALUATED in event_types
    assert AuditEventType.MISSION_APPROVED in event_types
    assert AuditEventType.EXECUTION_STARTED in event_types
    assert AuditEventType.EXECUTION_COMPLETED in event_types
    repo.close()


def test_operator_rejection_blocks_dispatch_and_records_audit() -> None:
    orchestrator, service, repo = _build_orchestrator(
        lambda m, msg, fmt, opts: _reply(
            {
                "status": "complete",
                "target_sector": "sector_bravo",
                "requested_altitude_m": 40.0,
                "inspect_duration_s": 20.0,
                "return_to_base": True,
            }
        )
    )
    paused = orchestrator.start_mission_workflow(
        mission_id="MSN-LG-REJECT",
        instruction="Inspect Sector Bravo at 40m for 20s and return.",
    )
    assert paused.awaiting_approval is True and paused.approval_packet is not None

    rejected = orchestrator.submit_approval_decision(
        mission_id="MSN-LG-REJECT",
        approved=False,
        operator_id="soham",
        plan_hash=paused.approval_packet.plan_hash,
        reason="Weather deteriorating at harbor",
    )
    assert rejected.awaiting_approval is False
    assert rejected.status == "REJECTED_BY_OPERATOR"
    assert "DISPATCH" not in rejected.node_history
    assert service.get_execution_state().phase == ExecutionPhase.READY

    events = service.get_mission_events("MSN-LG-REJECT")
    assert events[-1].event_type == AuditEventType.MISSION_REJECTED
    repo.close()


def test_unsafe_mission_rejected_by_safety_gate_never_reaches_approval_or_dispatch() -> None:
    orchestrator, service, repo = _build_orchestrator(
        lambda m, msg, fmt, opts: _reply(
            {
                "status": "complete",
                "target_sector": "sector_alpha",
                "requested_altitude_m": 115.0,  # Exceeds harbor_alpha 100m ceiling
                "inspect_duration_s": 30.0,
                "return_to_base": True,
            }
        )
    )

    result = orchestrator.start_mission_workflow(
        mission_id="MSN-LG-UNSAFE",
        instruction="Inspect Sector Alpha at 115 meters altitude and return.",
    )
    assert result.awaiting_approval is False
    assert result.status == "SAFETY_REJECTED"
    assert result.planned_mission is not None
    assert result.planned_mission.safety_report.status == SafetyStatus.REJECTED
    assert "HUMAN_APPROVAL" not in result.node_history
    assert "DISPATCH" not in result.node_history
    assert service.get_execution_state().phase == ExecutionPhase.READY

    events = service.get_mission_events("MSN-LG-UNSAFE")
    assert AuditEventType.MISSION_REJECTED in [e.event_type for e in events]
    repo.close()


def test_plan_hash_mismatch_on_approval_blocks_dispatch() -> None:
    orchestrator, service, repo = _build_orchestrator(
        lambda m, msg, fmt, opts: _reply(
            {
                "status": "complete",
                "target_sector": "sector_bravo",
                "requested_altitude_m": 45.0,
                "inspect_duration_s": 20.0,
                "return_to_base": True,
            }
        )
    )
    paused = orchestrator.start_mission_workflow(
        mission_id="MSN-LG-HASH",
        instruction="Inspect Sector Bravo at 45m.",
    )
    assert paused.awaiting_approval is True

    resumed = orchestrator.submit_approval_decision(
        mission_id="MSN-LG-HASH",
        approved=True,
        operator_id="soham",
        plan_hash="f" * 64,
    )
    assert resumed.awaiting_approval is False
    assert resumed.status == "APPROVAL_HASH_MISMATCH"
    assert "DISPATCH" not in resumed.node_history
    assert service.get_execution_state().phase == ExecutionPhase.READY
    assert service.get_mission_events("MSN-LG-HASH")[-1].event_type == AuditEventType.MISSION_REJECTED
    repo.close()


def test_ollama_failure_stops_workflow_before_planning() -> None:
    def fail_connect(m, msg, fmt, opts):
        raise httpx.ConnectError("Ollama daemon offline")

    orchestrator, service, repo = _build_orchestrator(fail_connect)
    result = orchestrator.start_mission_workflow(
        mission_id="MSN-LG-OLLAMA-DOWN",
        instruction="Inspect Sector Alpha at 50m.",
    )
    assert result.awaiting_approval is False
    assert result.status == ParseStatus.LLM_UNAVAILABLE.value
    assert result.node_history == ["INTERPRET"]
    assert service.get_execution_state().phase == ExecutionPhase.READY
    repo.close()


def test_direct_dispatch_node_cannot_bypass_approval() -> None:
    orchestrator, _, repo = _build_orchestrator(lambda m, msg, fmt, opts: _reply({}))
    out = orchestrator._node_dispatch({"mission_id": "MSN-BYPASS", "status": "SAFETY_APPROVED", "node_history": []})
    assert out["status"] == "DISPATCH_BLOCKED"
    repo.close()
