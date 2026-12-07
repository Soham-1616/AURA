"""Simulator-independent canonical mission schemas for AURA."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictBaseModel(BaseModel):
    """Base schema rejecting unknown fields and validating assignments."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


def _ensure_finite(value: float, field_name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite number")
    return value


class MissionAction(str, Enum):
    """Canonical high-level actions supported by AURA mission plans."""

    TAKEOFF = "TAKEOFF"
    GOTO_WAYPOINT = "GOTO_WAYPOINT"
    INSPECT_AREA = "INSPECT_AREA"
    RETURN_TO_BASE = "RETURN_TO_BASE"
    LAND = "LAND"


class MissionGoalType(str, Enum):
    """Canonical mission goal categories."""

    INSPECT_AREA = "inspect_area"
    WAYPOINT_TRANSIT = "waypoint_transit"
    SURVEY = "survey"


class SafetyStatus(str, Enum):
    """Deterministic safety gate verdict."""

    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class ExecutionPhase(str, Enum):
    """Mission lifecycle and virtual execution state machine."""

    NOT_SUBMITTED = "NOT_SUBMITTED"
    PENDING_APPROVAL = "PENDING_APPROVAL"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    IDLE = "IDLE"
    DISCONNECTED = "DISCONNECTED"
    CONNECTING = "CONNECTING"
    READY = "READY"
    MISSION_LOADED = "MISSION_LOADED"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    ABORTED = "ABORTED"
    FAILED = "FAILED"
    LINK_LOST = "LINK_LOST"


class Waypoint(StrictBaseModel):
    """A canonical 3D mission waypoint in local ENU meters with optional WGS84."""

    step: int = Field(..., ge=1, description="1-based sequential waypoint index")
    action: MissionAction
    east_m: float = Field(..., description="Local ENU East coordinate in meters")
    north_m: float = Field(..., description="Local ENU North coordinate in meters")
    altitude_m: float = Field(..., ge=0.0, description="Altitude above origin in meters")
    lat_deg: float | None = Field(default=None, ge=-90.0, le=90.0)
    lon_deg: float | None = Field(default=None, ge=-180.0, le=180.0)
    hold_duration_s: float = Field(default=0.0, ge=0.0)
    speed_mps: float | None = Field(default=None, gt=0.0)

    @field_validator("east_m", "north_m", "altitude_m", "hold_duration_s")
    @classmethod
    def validate_finite_numbers(cls, value: float, info: Any) -> float:
        return _ensure_finite(value, info.field_name)

    @field_validator("lat_deg", "lon_deg", "speed_mps")
    @classmethod
    def validate_optional_finite(cls, value: float | None, info: Any) -> float | None:
        if value is not None:
            return _ensure_finite(value, info.field_name)
        return value

    @model_validator(mode="after")
    def validate_wgs84_pair(self) -> Waypoint:
        has_lat = self.lat_deg is not None
        has_lon = self.lon_deg is not None
        if has_lat != has_lon:
            raise ValueError("lat_deg and lon_deg must either both be set or both be None")
        return self


class MissionIntent(StrictBaseModel):
    """Structured mission request before deterministic pathing and safety checks."""

    mission_id: str = Field(..., min_length=3, max_length=64)
    vehicle_id: str = Field(..., min_length=2, max_length=64)
    scenario_id: str = Field(..., min_length=2, max_length=64)
    goal_type: MissionGoalType = MissionGoalType.INSPECT_AREA
    target_sector: str | None = Field(default=None, min_length=1, max_length=64)
    target_lat_deg: float | None = Field(default=None, ge=-90.0, le=90.0)
    target_lon_deg: float | None = Field(default=None, ge=-180.0, le=180.0)
    requested_altitude_m: float = Field(..., gt=0.0, description="Target cruise altitude in meters")
    inspect_duration_s: float = Field(default=30.0, ge=0.0)
    avoid_zone_ids: list[str] = Field(default_factory=list)
    return_to_base: bool = True
    initial_battery_pct: float = Field(default=100.0, ge=0.0, le=100.0)

    @field_validator("requested_altitude_m", "inspect_duration_s", "initial_battery_pct")
    @classmethod
    def validate_finite_fields(cls, value: float, info: Any) -> float:
        return _ensure_finite(value, info.field_name)

    @model_validator(mode="after")
    def validate_target_specified(self) -> MissionIntent:
        has_sector = self.target_sector is not None
        has_lat = self.target_lat_deg is not None
        has_lon = self.target_lon_deg is not None
        if has_lat != has_lon:
            raise ValueError("target_lat_deg and target_lon_deg must both be provided together")
        if not has_sector and not (has_lat and has_lon):
            raise ValueError(
                "MissionIntent requires either target_sector or (target_lat_deg, target_lon_deg)"
            )
        if has_lat and self.target_lat_deg is not None:
            _ensure_finite(self.target_lat_deg, "target_lat_deg")
        if has_lon and self.target_lon_deg is not None:
            _ensure_finite(self.target_lon_deg, "target_lon_deg")
        return self


class EnergyReport(StrictBaseModel):
    """Segmented UAV energy estimation breakdown in battery percentage."""

    takeoff_pct: float = Field(..., ge=0.0)
    climb_pct: float = Field(..., ge=0.0)
    outbound_cruise_pct: float = Field(..., ge=0.0)
    inspect_hover_pct: float = Field(..., ge=0.0)
    return_cruise_pct: float = Field(..., ge=0.0)
    descent_pct: float = Field(..., ge=0.0)
    landing_pct: float = Field(..., ge=0.0)
    total_required_pct: float = Field(..., ge=0.0)
    initial_battery_pct: float = Field(..., ge=0.0, le=100.0)
    estimated_remaining_pct: float = Field(..., le=100.0)
    min_reserve_pct: float = Field(..., ge=0.0, le=100.0)
    is_feasible: bool
    assumptions: dict[str, float] = Field(default_factory=dict)


class SafetyRuleResult(StrictBaseModel):
    """Outcome of a single deterministic safety check."""

    rule_id: str = Field(..., min_length=2)
    description: str
    passed: bool
    measured_value: str | float | None = None
    threshold: str | float | None = None
    reason: str


class SafetyReport(StrictBaseModel):
    """Aggregate deterministic safety verdict with per-rule audit records."""

    status: SafetyStatus
    checked_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    rules: list[SafetyRuleResult] = Field(..., min_length=1)
    blocking_reasons: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def enforce_fail_closed_status(self) -> SafetyReport:
        failed = [rule for rule in self.rules if not rule.passed]
        if failed and self.status != SafetyStatus.REJECTED:
            raise ValueError("SafetyReport cannot be APPROVED when any safety rule failed")
        if not failed and self.status != SafetyStatus.APPROVED:
            raise ValueError("SafetyReport status must be APPROVED when all rules pass")
        return self


def compute_plan_hash(
    mission_id: str,
    vehicle_id: str,
    scenario_id: str,
    waypoints: list[Waypoint],
    safety_status: SafetyStatus,
) -> str:
    """Compute a deterministic SHA-256 digest binding approval to exact plan content."""
    payload = {
        "mission_id": mission_id,
        "vehicle_id": vehicle_id,
        "scenario_id": scenario_id,
        "safety_status": safety_status.value,
        "waypoints": [wp.model_dump(mode="json") for wp in waypoints],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class PlannedMission(StrictBaseModel):
    """Complete deterministically planned and safety-checked mission package."""

    schema_version: str = Field(default="1.0")
    mission_id: str = Field(..., min_length=3, max_length=64)
    vehicle_id: str = Field(..., min_length=2, max_length=64)
    scenario_id: str = Field(..., min_length=2, max_length=64)
    intent: MissionIntent
    waypoints: list[Waypoint] = Field(..., min_length=1)
    total_distance_m: float = Field(..., ge=0.0)
    estimated_duration_s: float = Field(..., ge=0.0)
    energy_report: EnergyReport
    safety_report: SafetyReport
    plan_hash: str = Field(..., min_length=64, max_length=64)

    @model_validator(mode="after")
    def verify_plan_hash(self) -> PlannedMission:
        expected = compute_plan_hash(
            mission_id=self.mission_id,
            vehicle_id=self.vehicle_id,
            scenario_id=self.scenario_id,
            waypoints=self.waypoints,
            safety_status=self.safety_report.status,
        )
        if self.plan_hash != expected:
            raise ValueError("plan_hash does not match mission waypoints and safety status")
        return self


_EXECUTION_REQUIRES_APPROVAL = {
    ExecutionPhase.APPROVED,
    ExecutionPhase.MISSION_LOADED,
    ExecutionPhase.RUNNING,
    ExecutionPhase.PAUSED,
    ExecutionPhase.COMPLETED,
}


class ExecutionState(StrictBaseModel):
    """Runtime execution and telemetry tracking state for a mission."""

    mission_id: str = Field(..., min_length=3, max_length=64)
    phase: ExecutionPhase = ExecutionPhase.NOT_SUBMITTED
    operator_approved: bool = False
    approved_plan_hash: str | None = None
    current_waypoint_index: int = Field(default=0, ge=0)
    position_enu: tuple[float, float, float] | None = None
    battery_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    last_telemetry_utc: datetime | None = None
    is_telemetry_stale: bool = False
    error_message: str | None = None

    @model_validator(mode="after")
    def enforce_approval_invariant(self) -> ExecutionState:
        if self.phase in _EXECUTION_REQUIRES_APPROVAL:
            if not self.operator_approved or not self.approved_plan_hash:
                raise ValueError(
                    f"Execution phase {self.phase.value} requires explicit operator approval and plan hash"
                )
        return self
