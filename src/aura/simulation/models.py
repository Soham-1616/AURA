"""Simulator-independent telemetry, fault injection, and simulator error contracts."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import Field, field_validator, model_validator

from aura.core.schemas import ExecutionPhase, StrictBaseModel


class SimulatorError(Exception):
    """Base exception for simulator adapter failures."""


class MissionAuthorizationError(SimulatorError):
    """Raised when an unapproved, unsafe, or hash-mismatched mission is submitted."""


class SimulatorStateError(SimulatorError):
    """Raised on invalid simulator lifecycle transitions."""


class FaultType(str, Enum):
    """Supported deterministic fault injection modes."""

    LOW_BATTERY = "LOW_BATTERY"
    COMMUNICATION_LOSS = "COMMUNICATION_LOSS"
    MOTOR_FAILURE = "MOTOR_FAILURE"
    GPS_FAILURE = "GPS_FAILURE"


class FaultInjectionRule(StrictBaseModel):
    """Deterministic rule defining when and how a simulated fault triggers."""

    fault_type: FaultType
    trigger_at_step: int | None = Field(default=None, ge=1)
    trigger_at_elapsed_s: float | None = Field(default=None, ge=0.0)
    trigger_immediately: bool = False
    battery_drop_to_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    message: str = ""

    @model_validator(mode="after")
    def validate_trigger_condition(self) -> FaultInjectionRule:
        if (
            not self.trigger_immediately
            and self.trigger_at_step is None
            and self.trigger_at_elapsed_s is None
        ):
            raise ValueError(
                "FaultInjectionRule requires trigger_immediately=True, "
                "trigger_at_step, or trigger_at_elapsed_s"
            )
        return self


class TelemetrySnapshot(StrictBaseModel):
    """Normalized vehicle telemetry emitted by any simulator adapter."""

    mission_id: str | None = None
    vehicle_id: str = Field(..., min_length=2)
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    sim_elapsed_s: float = Field(..., ge=0.0)
    phase: ExecutionPhase
    current_waypoint_index: int = Field(..., ge=0)
    east_m: float
    north_m: float
    altitude_m: float = Field(..., ge=0.0)
    lat_deg: float | None = Field(default=None, ge=-90.0, le=90.0)
    lon_deg: float | None = Field(default=None, ge=-180.0, le=180.0)
    gps_fix_valid: bool = True
    velocity_enu_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ground_speed_mps: float = Field(..., ge=0.0)
    heading_deg: float = Field(..., ge=0.0, lt=360.0)
    battery_pct: float = Field(..., ge=0.0, le=100.0)
    link_ok: bool = True
    is_stale: bool = False
    active_faults: list[FaultType] = Field(default_factory=list)
    status_message: str = ""

    @field_validator("sim_elapsed_s", "east_m", "north_m", "altitude_m", "ground_speed_mps", "heading_deg", "battery_pct")
    @classmethod
    def validate_finite_floats(cls, value: float, info: Any) -> float:
        if not math.isfinite(value):
            raise ValueError(f"{info.field_name} must be finite")
        return value

    @model_validator(mode="after")
    def validate_gps_pair(self) -> TelemetrySnapshot:
        if (self.lat_deg is None) != (self.lon_deg is None):
            raise ValueError("lat_deg and lon_deg must both be set or both be None")
        return self
