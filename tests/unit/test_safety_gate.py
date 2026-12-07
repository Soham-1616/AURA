"""Unit tests for the deterministic fail-closed safety validation engine."""

from __future__ import annotations

from pathlib import Path

from aura.core.config import load_scenario, load_vehicle_profile
from aura.core.schemas import (
    MissionAction,
    MissionIntent,
    SafetyStatus,
    Waypoint,
)
from aura.planning.energy import estimate_segmented_energy
from aura.planning.mission_builder import build_planned_mission
from aura.planning.world import ScenarioWorld
from aura.safety.gate import evaluate_mission_safety

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_defaults():
    profile = load_vehicle_profile(REPO_ROOT / "configs" / "vehicles" / "uav_drone.yaml")
    scenario = load_scenario(REPO_ROOT / "scenarios" / "harbor_alpha.json")
    return profile, scenario, ScenarioWorld(scenario)


def test_valid_mission_end_to_end_approved() -> None:
    profile, scenario, _ = _load_defaults()
    intent = MissionIntent(
        mission_id="MSN-VALID-001",
        vehicle_id="uav_drone",
        scenario_id="harbor_alpha",
        target_sector="sector_alpha",
        requested_altitude_m=50.0,
        inspect_duration_s=30.0,
        initial_battery_pct=100.0,
    )
    outcome = build_planned_mission(intent, profile, scenario)
    assert outcome.success is True
    assert outcome.planned_mission is not None
    assert outcome.safety_report.status == SafetyStatus.APPROVED
    assert all(rule.passed for rule in outcome.safety_report.rules)


def test_altitude_exceeding_scenario_ceiling_rejected() -> None:
    profile, scenario, _ = _load_defaults()
    # Profile allows 120m, but harbor_alpha scenario restricts altitude to 100m
    intent = MissionIntent(
        mission_id="MSN-ALT-110",
        vehicle_id="uav_drone",
        scenario_id="harbor_alpha",
        target_sector="sector_bravo",
        requested_altitude_m=110.0,
        initial_battery_pct=100.0,
    )
    outcome = build_planned_mission(intent, profile, scenario)
    assert outcome.success is False
    assert outcome.safety_report.status == SafetyStatus.REJECTED
    alt_rule = next(r for r in outcome.safety_report.rules if r.rule_id == "ALTITUDE_BOUNDS")
    assert alt_rule.passed is False


def test_insufficient_battery_rejected_by_safety_gate() -> None:
    profile, scenario, _ = _load_defaults()
    intent = MissionIntent(
        mission_id="MSN-LOW-BAT",
        vehicle_id="uav_drone",
        scenario_id="harbor_alpha",
        target_sector="sector_alpha",
        requested_altitude_m=50.0,
        inspect_duration_s=30.0,
        initial_battery_pct=30.0,  # Will drop well below 25% reserve
    )
    outcome = build_planned_mission(intent, profile, scenario)
    assert outcome.success is False
    assert outcome.safety_report.status == SafetyStatus.REJECTED
    bat_rule = next(r for r in outcome.safety_report.rules if r.rule_id == "BATTERY_RESERVE")
    assert bat_rule.passed is False


def test_manual_route_crossing_geofence_and_clearance_rejected() -> None:
    profile, scenario, world = _load_defaults()
    intent = MissionIntent(
        mission_id="MSN-UNSAFE-SEG",
        vehicle_id="uav_drone",
        scenario_id="harbor_alpha",
        target_sector="sector_alpha",
        requested_altitude_m=50.0,
    )
    target = world.sectors_enu["sector_alpha"]
    # Straight line across zone_alpha without detouring
    waypoints = [
        Waypoint(step=1, action=MissionAction.TAKEOFF, east_m=0.0, north_m=0.0, altitude_m=50.0),
        Waypoint(step=2, action=MissionAction.GOTO_WAYPOINT, east_m=target[0], north_m=target[1], altitude_m=50.0),
        Waypoint(step=3, action=MissionAction.RETURN_TO_BASE, east_m=0.0, north_m=0.0, altitude_m=50.0),
        Waypoint(step=4, action=MissionAction.LAND, east_m=0.0, north_m=0.0, altitude_m=0.0),
    ]
    dist = 2.0 * (target[0] ** 2 + target[1] ** 2) ** 0.5
    energy = estimate_segmented_energy(profile, dist / 2, dist / 2, 50.0, 0.0, 100.0)
    report = evaluate_mission_safety(intent, waypoints, dist, energy, profile, world)

    assert report.status == SafetyStatus.REJECTED
    geo_rule = next(r for r in report.rules if r.rule_id == "GEOFENCE_INTERSECTION")
    clr_rule = next(r for r in report.rules if r.rule_id == "OBSTACLE_CLEARANCE")
    assert geo_rule.passed is False
    assert clr_rule.passed is False


def test_disallowed_action_and_boundary_exit_rejected() -> None:
    profile, scenario, world = _load_defaults()
    # Remove INSPECT_AREA from allowed actions temporarily to test profile enforcement
    profile.navigation.allowed_actions = [
        MissionAction.TAKEOFF,
        MissionAction.GOTO_WAYPOINT,
        MissionAction.RETURN_TO_BASE,
        MissionAction.LAND,
    ]
    intent = MissionIntent(
        mission_id="MSN-ACTION-OOB",
        vehicle_id="uav_drone",
        scenario_id="harbor_alpha",
        target_sector="sector_bravo",
        requested_altitude_m=50.0,
    )
    waypoints = [
        Waypoint(step=1, action=MissionAction.TAKEOFF, east_m=0.0, north_m=0.0, altitude_m=50.0),
        Waypoint(step=2, action=MissionAction.INSPECT_AREA, east_m=3000.0, north_m=100.0, altitude_m=50.0),
        Waypoint(step=3, action=MissionAction.LAND, east_m=0.0, north_m=0.0, altitude_m=0.0),
    ]
    dist = 2.0 * (3000.0**2 + 100.0**2) ** 0.5
    energy = estimate_segmented_energy(profile, dist / 2, dist / 2, 50.0, 0.0, 100.0)
    report = evaluate_mission_safety(intent, waypoints, dist, energy, profile, world)

    assert report.status == SafetyStatus.REJECTED
    failed_ids = {r.rule_id for r in report.rules if not r.passed}
    assert "ALLOWED_ACTIONS" in failed_ids
    assert "SCENARIO_BOUNDARIES" in failed_ids


def test_tampered_distance_and_missing_rtb_rejected() -> None:
    profile, scenario, world = _load_defaults()
    intent = MissionIntent(
        mission_id="MSN-TAMPER",
        vehicle_id="uav_drone",
        scenario_id="harbor_alpha",
        target_sector="sector_bravo",
        requested_altitude_m=50.0,
        return_to_base=True,
    )
    target = world.sectors_enu["sector_bravo"]
    waypoints = [
        Waypoint(step=1, action=MissionAction.TAKEOFF, east_m=0.0, north_m=0.0, altitude_m=50.0),
        Waypoint(step=2, action=MissionAction.GOTO_WAYPOINT, east_m=target[0], north_m=target[1], altitude_m=50.0),
    ]
    energy = estimate_segmented_energy(profile, 500.0, 0.0, 50.0, 0.0, 100.0)
    report = evaluate_mission_safety(intent, waypoints, 1.0, energy, profile, world)

    assert report.status == SafetyStatus.REJECTED
    route_rule = next(r for r in report.rules if r.rule_id == "ROUTE_VALIDITY")
    assert route_rule.passed is False
    assert "LAND" in route_rule.reason
    assert "mismatches" in route_rule.reason


def test_unknown_target_sector_fails_closed() -> None:
    profile, scenario, _ = _load_defaults()
    intent = MissionIntent(
        mission_id="MSN-BAD-SECTOR",
        vehicle_id="uav_drone",
        scenario_id="harbor_alpha",
        target_sector="nonexistent_sector",
        requested_altitude_m=50.0,
    )
    outcome = build_planned_mission(intent, profile, scenario)
    assert outcome.success is False
    assert outcome.planned_mission is None
    assert outcome.safety_report.status == SafetyStatus.REJECTED


def test_wgs84_coordinate_target_mission_approved() -> None:
    profile, scenario, _ = _load_defaults()
    # Direct WGS84 target near sector_bravo without using named target_sector
    intent = MissionIntent(
        mission_id="MSN-WGS84-001",
        vehicle_id="uav_drone",
        scenario_id="harbor_alpha",
        target_lat_deg=18.924,
        target_lon_deg=72.754,
        requested_altitude_m=45.0,
        inspect_duration_s=20.0,
    )
    outcome = build_planned_mission(intent, profile, scenario)
    assert outcome.success is True
    assert outcome.planned_mission is not None
    assert outcome.planned_mission.waypoints[0].lat_deg is not None


def test_max_range_exceeded_rejected() -> None:
    profile, scenario, _ = _load_defaults()
    # Tighten vehicle max range below round-trip distance to sector_alpha
    profile.limits.max_range_m = 500.0
    intent = MissionIntent(
        mission_id="MSN-RANGE-FAIL",
        vehicle_id="uav_drone",
        scenario_id="harbor_alpha",
        target_sector="sector_alpha",
        requested_altitude_m=50.0,
    )
    outcome = build_planned_mission(intent, profile, scenario)
    assert outcome.success is False
    assert outcome.safety_report.status == SafetyStatus.REJECTED
    range_rule = next(r for r in outcome.safety_report.rules if r.rule_id == "MAX_RANGE")
    assert range_rule.passed is False
