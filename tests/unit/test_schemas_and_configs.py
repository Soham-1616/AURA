"""Unit tests for canonical mission schemas and YAML/JSON config loaders."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from aura.core.config import load_scenario, load_vehicle_profile
from aura.core.schemas import (
    EnergyReport,
    ExecutionPhase,
    ExecutionState,
    MissionAction,
    MissionIntent,
    PlannedMission,
    SafetyReport,
    SafetyRuleResult,
    SafetyStatus,
    Waypoint,
    compute_plan_hash,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_load_default_uav_profile() -> None:
    profile = load_vehicle_profile(REPO_ROOT / "configs" / "vehicles" / "uav_drone.yaml")
    assert profile.vehicle_id == "uav_drone"
    assert profile.limits.max_altitude_m == 120.0
    assert profile.limits.min_battery_reserve_pct == 25.0
    assert MissionAction.TAKEOFF in profile.navigation.allowed_actions


def test_load_default_harbor_scenario() -> None:
    scenario = load_scenario(REPO_ROOT / "scenarios" / "harbor_alpha.json")
    assert scenario.scenario_id == "harbor_alpha"
    assert scenario.is_simulated is True
    assert "sector_alpha" in scenario.named_sectors
    assert len(scenario.no_go_zones) == 2


def test_mission_intent_requires_sector_or_coordinates() -> None:
    with pytest.raises(ValidationError):
        MissionIntent(
            mission_id="MSN-001",
            vehicle_id="uav_drone",
            scenario_id="harbor_alpha",
            requested_altitude_m=50.0,
        )

    with pytest.raises(ValidationError):
        MissionIntent(
            mission_id="MSN-001",
            vehicle_id="uav_drone",
            scenario_id="harbor_alpha",
            target_lat_deg=18.93,
            requested_altitude_m=50.0,
        )


def test_waypoint_rejects_nan_and_half_wgs84() -> None:
    with pytest.raises(ValidationError):
        Waypoint(
            step=1,
            action=MissionAction.TAKEOFF,
            east_m=float("nan"),
            north_m=0.0,
            altitude_m=50.0,
        )

    with pytest.raises(ValidationError):
        Waypoint(
            step=1,
            action=MissionAction.GOTO_WAYPOINT,
            east_m=10.0,
            north_m=20.0,
            altitude_m=50.0,
            lat_deg=18.92,
        )


def test_safety_report_enforces_fail_closed_invariant() -> None:
    failed_rule = SafetyRuleResult(
        rule_id="MAX_ALTITUDE",
        description="Altitude within limit",
        passed=False,
        measured_value=150.0,
        threshold=100.0,
        reason="Altitude exceeds scenario ceiling",
    )
    with pytest.raises(ValidationError):
        SafetyReport(
            status=SafetyStatus.APPROVED,
            rules=[failed_rule],
            blocking_reasons=["Altitude exceeds scenario ceiling"],
        )

    report = SafetyReport(
        status=SafetyStatus.REJECTED,
        rules=[failed_rule],
        blocking_reasons=["Altitude exceeds scenario ceiling"],
    )
    assert report.status == SafetyStatus.REJECTED


def test_planned_mission_verifies_plan_hash() -> None:
    intent = MissionIntent(
        mission_id="MSN-001",
        vehicle_id="uav_drone",
        scenario_id="harbor_alpha",
        target_sector="sector_alpha",
        requested_altitude_m=50.0,
    )
    waypoints = [
        Waypoint(step=1, action=MissionAction.TAKEOFF, east_m=0.0, north_m=0.0, altitude_m=50.0),
        Waypoint(step=2, action=MissionAction.LAND, east_m=0.0, north_m=0.0, altitude_m=0.0),
    ]
    energy = EnergyReport(
        takeoff_pct=1.5,
        climb_pct=1.25,
        outbound_cruise_pct=0.0,
        inspect_hover_pct=0.0,
        return_cruise_pct=0.0,
        descent_pct=0.5,
        landing_pct=0.5,
        total_required_pct=3.75,
        initial_battery_pct=100.0,
        estimated_remaining_pct=96.25,
        min_reserve_pct=25.0,
        is_feasible=True,
    )
    safety = SafetyReport(
        status=SafetyStatus.APPROVED,
        rules=[
            SafetyRuleResult(
                rule_id="OK",
                description="All checks passed",
                passed=True,
                reason="OK",
            )
        ],
    )
    valid_hash = compute_plan_hash("MSN-001", "uav_drone", "harbor_alpha", waypoints, SafetyStatus.APPROVED)
    plan = PlannedMission(
        mission_id="MSN-001",
        vehicle_id="uav_drone",
        scenario_id="harbor_alpha",
        intent=intent,
        waypoints=waypoints,
        total_distance_m=100.0,
        estimated_duration_s=50.0,
        energy_report=energy,
        safety_report=safety,
        plan_hash=valid_hash,
    )
    assert plan.plan_hash == valid_hash

    with pytest.raises(ValidationError):
        PlannedMission(
            mission_id="MSN-001",
            vehicle_id="uav_drone",
            scenario_id="harbor_alpha",
            intent=intent,
            waypoints=waypoints,
            total_distance_m=100.0,
            estimated_duration_s=50.0,
            energy_report=energy,
            safety_report=safety,
            plan_hash="0" * 64,
        )


def test_execution_state_blocks_unapproved_execution() -> None:
    with pytest.raises(ValidationError):
        ExecutionState(mission_id="MSN-001", phase=ExecutionPhase.RUNNING, operator_approved=False)

    approved = ExecutionState(
        mission_id="MSN-001",
        phase=ExecutionPhase.RUNNING,
        operator_approved=True,
        approved_plan_hash="a" * 64,
    )
    assert approved.phase == ExecutionPhase.RUNNING
