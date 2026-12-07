"""Core schemas, configuration loaders, and coordinate utilities for AURA."""

from aura.core.config import (
    ScenarioConfig,
    VehicleProfile,
    load_scenario,
    load_vehicle_profile,
)
from aura.core.coordinates import LocalENUConverter, validate_enu, validate_wgs84
from aura.core.schemas import (
    EnergyReport,
    ExecutionPhase,
    ExecutionState,
    MissionAction,
    MissionGoalType,
    MissionIntent,
    PlannedMission,
    SafetyReport,
    SafetyRuleResult,
    SafetyStatus,
    Waypoint,
    compute_plan_hash,
)

__all__ = [
    "EnergyReport",
    "ExecutionPhase",
    "ExecutionState",
    "LocalENUConverter",
    "MissionAction",
    "MissionGoalType",
    "MissionIntent",
    "PlannedMission",
    "SafetyReport",
    "SafetyRuleResult",
    "SafetyStatus",
    "ScenarioConfig",
    "VehicleProfile",
    "Waypoint",
    "compute_plan_hash",
    "load_scenario",
    "load_vehicle_profile",
    "validate_enu",
    "validate_wgs84",
]
