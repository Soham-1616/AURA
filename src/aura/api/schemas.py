"""Strict Pydantic v2 request and response schemas for the AURA FastAPI backend."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import Field, field_validator

from aura.ai.mission_parser import ParseStatus
from aura.core.config import AltitudeRestrictions, BoundariesEnu
from aura.core.schemas import (
    ExecutionPhase,
    ExecutionState,
    MissionIntent,
    PlannedMission,
    SafetyReport,
    SafetyStatus,
    StrictBaseModel,
)
from aura.orchestrator.state import ApprovalReviewPacket
from aura.simulation.models import TelemetrySnapshot
from aura.storage.audit_repo import AuditEventRecord, TelemetryHistoryRecord

_HEX_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _require_non_empty_stripped(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} cannot be empty or whitespace")
    return stripped


# ---------------------------------------------------------------------------
# Mission Creation, Review & Lifecycle Schemas
# ---------------------------------------------------------------------------


class MissionCreateRequest(StrictBaseModel):
    """Request payload to interpret, plan, and safety-check a mission instruction."""

    instruction: str = Field(..., min_length=1, max_length=2000)
    scenario_id: str = Field(..., min_length=2, max_length=64)
    operator_id: str = Field(..., min_length=1, max_length=64)
    initial_battery_pct: float = Field(default=100.0, ge=0.0, le=100.0)

    @field_validator("instruction", "scenario_id", "operator_id")
    @classmethod
    def validate_non_blank(cls, value: str, info: Any) -> str:
        return _require_non_empty_stripped(value, info.field_name)


class MissionSubmitResponse(StrictBaseModel):
    """Response returned after running NL interpretation, planning, and safety validation."""

    mission_id: str
    parse_status: ParseStatus
    workflow_status: str
    awaiting_approval: bool = False
    interpreted_intent: MissionIntent | None = None
    clarification_questions: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    review_packet: ApprovalReviewPacket | None = None
    safety_report: SafetyReport | None = None
    error_message: str | None = None


class MissionSummary(StrictBaseModel):
    """Compact summary item for mission history listing."""

    mission_id: str
    vehicle_id: str
    scenario_id: str
    goal_type: str
    safety_status: SafetyStatus
    current_phase: ExecutionPhase
    operator_approved: bool
    approved_by: str | None = None
    plan_hash: str
    created_at_utc: datetime
    updated_at_utc: datetime


class MissionListResponse(StrictBaseModel):
    """Collection of stored mission summaries."""

    count: int = Field(..., ge=0)
    missions: list[MissionSummary] = Field(default_factory=list)


class MissionDetailResponse(StrictBaseModel):
    """Complete mission state, review packet, execution state, and latest telemetry."""

    mission_id: str
    workflow_status: str
    awaiting_approval: bool = False
    current_phase: ExecutionPhase
    operator_approved: bool = False
    approved_by: str | None = None
    approved_at_utc: datetime | None = None
    plan_hash: str | None = None
    planned_mission: PlannedMission | None = None
    review_packet: ApprovalReviewPacket | None = None
    execution_state: ExecutionState | None = None
    latest_telemetry: TelemetrySnapshot | None = None
    error_message: str | None = None


class MissionApprovalRequest(StrictBaseModel):
    """Explicit operator approval payload bound to an exact SHA-256 plan hash."""

    operator_id: str = Field(..., min_length=1, max_length=64)
    plan_hash: str = Field(..., min_length=64, max_length=64)
    approved: bool = True
    reason: str = Field(default="", max_length=500)

    @field_validator("operator_id")
    @classmethod
    def validate_operator(cls, value: str) -> str:
        return _require_non_empty_stripped(value, "operator_id")

    @field_validator("plan_hash")
    @classmethod
    def validate_sha256_hex(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not _HEX_SHA256_RE.match(cleaned):
            raise ValueError("plan_hash must be a valid 64-character SHA-256 hex digest")
        return cleaned


class MissionRejectionRequest(StrictBaseModel):
    """Operator rejection payload recorded in the audit log."""

    operator_id: str = Field(..., min_length=1, max_length=64)
    reason: str = Field(default="Rejected by operator", min_length=1, max_length=500)

    @field_validator("operator_id", "reason")
    @classmethod
    def validate_non_blank(cls, value: str, info: Any) -> str:
        return _require_non_empty_stripped(value, info.field_name)


class MissionControlRequest(StrictBaseModel):
    """Request payload for execution control endpoints (pause, resume, stop, e-stop)."""

    operator_id: str = Field(default="operator", min_length=1, max_length=64)
    reason: str = Field(default="", max_length=500)

    @field_validator("operator_id")
    @classmethod
    def validate_operator(cls, value: str) -> str:
        return _require_non_empty_stripped(value, "operator_id")


class MissionActionResponse(StrictBaseModel):
    """Response emitted after approval, rejection, or execution control operations."""

    mission_id: str
    workflow_status: str
    execution_state: ExecutionState | None = None
    telemetry: TelemetrySnapshot | None = None
    message: str


# ---------------------------------------------------------------------------
# Health, Scenario, Telemetry & Audit Schemas
# ---------------------------------------------------------------------------


class HealthResponse(StrictBaseModel):
    """Service health differentiating backend/DB/sim readiness from Ollama availability."""

    status: Literal["ok", "degraded"]
    backend_status: Literal["ok"] = "ok"
    database_status: Literal["ok", "error"]
    simulator_status: str
    ollama_status: Literal["available", "unavailable"]
    ollama_models: list[str] = Field(default_factory=list)
    api_env: str
    version: str
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ScenarioSectorDTO(StrictBaseModel):
    """Named inspection sector metadata with projected ENU coordinates for UI mapping."""

    sector_id: str
    description: str = ""
    lat_deg: float
    lon_deg: float
    east_m: float
    north_m: float
    recommended_alt_m: float
    default_inspect_duration_s: float


class NoGoZoneDTO(StrictBaseModel):
    """Restricted airspace zone with projected ENU polygon vertices for map rendering."""

    zone_id: str
    description: str = ""
    min_altitude_m: float
    max_altitude_m: float
    polygon_enu: list[tuple[float, float]]


class ScenarioMetadataResponse(StrictBaseModel):
    """Scenario world description exposed to the operator dashboard over HTTP."""

    scenario_id: str
    name: str
    description: str = ""
    is_simulated: bool = True
    home_base_enu: tuple[float, float]
    boundaries_enu: BoundariesEnu
    altitude_restrictions: AltitudeRestrictions
    sectors: list[ScenarioSectorDTO] = Field(default_factory=list)
    no_go_zones: list[NoGoZoneDTO] = Field(default_factory=list)


class ScenarioListResponse(StrictBaseModel):
    """Available simulation scenarios."""

    count: int = Field(..., ge=0)
    scenarios: list[ScenarioMetadataResponse] = Field(default_factory=list)


class TelemetryResponse(StrictBaseModel):
    """Latest normalized telemetry for a mission."""

    mission_id: str
    is_simulated: bool = True
    telemetry: TelemetrySnapshot


class TelemetryHistoryResponse(StrictBaseModel):
    """Chronological simulated telemetry snapshots for a mission."""

    mission_id: str
    is_simulated: bool = True
    count: int = Field(..., ge=0)
    snapshots: list[TelemetryHistoryRecord] = Field(default_factory=list)


class AuditHistoryResponse(StrictBaseModel):
    """Chronological append-only audit events for a mission."""

    mission_id: str
    count: int = Field(..., ge=0)
    events: list[AuditEventRecord] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Standard API Error Schema
# ---------------------------------------------------------------------------


class ApiErrorDetail(StrictBaseModel):
    """Sanitized validation or field-level error detail."""

    field: str | None = None
    message: str
    error_type: str | None = None


class ApiErrorResponse(StrictBaseModel):
    """Consistent error envelope returned by all API exception handlers."""

    error_code: str
    message: str
    details: list[ApiErrorDetail] | None = None
    request_id: str | None = None
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
