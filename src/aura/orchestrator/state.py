"""Typed state and approval contracts for the LangGraph mission orchestrator."""

from __future__ import annotations

from typing import Any, TypedDict

from pydantic import Field

from aura.ai.mission_parser import MissionParseResult
from aura.core.schemas import (
    EnergyReport,
    ExecutionState,
    MissionIntent,
    PlannedMission,
    SafetyReport,
    StrictBaseModel,
    Waypoint,
)
from aura.simulation.models import TelemetrySnapshot


class ApprovalReviewPacket(StrictBaseModel):
    """Structured operator review package emitted by the HUMAN_APPROVAL interrupt."""

    mission_id: str
    original_instruction: str
    interpreted_intent: MissionIntent
    waypoints: list[Waypoint]
    total_distance_m: float
    estimated_duration_s: float
    energy_report: EnergyReport
    safety_report: SafetyReport
    plan_hash: str


class ApprovalDecision(StrictBaseModel):
    """Explicit operator decision resuming the HUMAN_APPROVAL interrupt."""

    approved: bool
    operator_id: str = Field(..., min_length=1)
    plan_hash: str = Field(..., min_length=1)
    reason: str = ""


class MissionWorkflowState(TypedDict, total=False):
    """Typed LangGraph state passed across THINK -> PLAN -> ACT -> VERIFY nodes."""

    mission_id: str
    user_prompt: str
    initial_battery_pct: float
    status: str
    parse_result: MissionParseResult | None
    intent: MissionIntent | None
    target_enu: tuple[float, float] | None
    outbound_pts: list[tuple[float, float]]
    return_pts: list[tuple[float, float]]
    outbound_distance_m: float
    return_distance_m: float
    return_to_base: bool
    waypoints: list[Waypoint]
    total_distance_m: float
    estimated_duration_s: float
    energy_report: EnergyReport | None
    safety_report: SafetyReport | None
    planned_mission: PlannedMission | None
    plan_hash: str | None
    approval_decision: dict[str, Any] | None
    execution_state: ExecutionState | None
    telemetry_snapshot: TelemetrySnapshot | None
    error_message: str | None
    node_history: list[str]


class WorkflowResult(StrictBaseModel):
    """Typed summary returned after starting or resuming the LangGraph workflow."""

    mission_id: str
    status: str
    awaiting_approval: bool = False
    approval_packet: ApprovalReviewPacket | None = None
    parse_result: MissionParseResult | None = None
    planned_mission: PlannedMission | None = None
    execution_state: ExecutionState | None = None
    telemetry_snapshot: TelemetrySnapshot | None = None
    error_message: str | None = None
    node_history: list[str] = Field(default_factory=list)
