"""Pure Python, fail-closed deterministic safety validation gate.

This module has zero LLM or RAG dependencies. Every rule returns an explicit
pass/fail SafetyRuleResult, and any single failure forces SafetyStatus.REJECTED.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

from shapely.geometry import LineString

from aura.core.config import VehicleProfile
from aura.core.schemas import (
    EnergyReport,
    MissionAction,
    MissionIntent,
    SafetyReport,
    SafetyRuleResult,
    SafetyStatus,
    Waypoint,
)
from aura.planning.astar import polyline_distance_m
from aura.planning.world import ScenarioWorld


def _segment_violations_over_altitude_band(
    world: ScenarioWorld,
    p1: tuple[float, float],
    p2: tuple[float, float],
    alt1_m: float,
    alt2_m: float,
    clearance_m: float,
) -> list[str]:
    """Check if segment [p1, p2] intersects any obstacle overlapping [min(alt), max(alt)]."""
    low_alt = min(alt1_m, alt2_m)
    high_alt = max(alt1_m, alt2_m)
    seg = LineString([p1, p2])
    violations: list[str] = []
    for obs in world.obstacles:
        if obs.overlaps_altitude_band(low_alt, high_alt):
            if obs.inflated(clearance_m).intersects(seg):
                violations.append(obs.zone_id)
    return violations


def evaluate_mission_safety(
    intent: MissionIntent,
    waypoints: list[Waypoint],
    total_distance_m: float,
    energy_report: EnergyReport,
    profile: VehicleProfile,
    world: ScenarioWorld,
) -> SafetyReport:
    """Evaluate all deterministic safety rules and return a fail-closed SafetyReport."""
    rules: list[SafetyRuleResult] = []
    scenario = world.scenario

    # 1. Schema & identity consistency
    schema_errors: list[str] = []
    if intent.vehicle_id != profile.vehicle_id:
        schema_errors.append(
            f"intent.vehicle_id='{intent.vehicle_id}' does not match profile='{profile.vehicle_id}'"
        )
    if intent.scenario_id != scenario.scenario_id:
        schema_errors.append(
            f"intent.scenario_id='{intent.scenario_id}' does not match scenario='{scenario.scenario_id}'"
        )
    if not waypoints:
        schema_errors.append("Mission contains zero waypoints")
    else:
        expected_steps = list(range(1, len(waypoints) + 1))
        actual_steps = [wp.step for wp in waypoints]
        if actual_steps != expected_steps:
            schema_errors.append(f"Waypoint steps {actual_steps} are not sequential 1..{len(waypoints)}")

    rules.append(
        SafetyRuleResult(
            rule_id="SCHEMA_CONSISTENCY",
            description="Mission IDs, non-empty waypoints, and sequential steps are valid",
            passed=len(schema_errors) == 0,
            measured_value=len(waypoints),
            threshold=">=1 sequential waypoints",
            reason="OK" if not schema_errors else "; ".join(schema_errors),
        )
    )

    # 2. Permitted actions
    allowed_set = set(profile.navigation.allowed_actions)
    disallowed = sorted({wp.action.value for wp in waypoints if wp.action not in allowed_set})
    rules.append(
        SafetyRuleResult(
            rule_id="ALLOWED_ACTIONS",
            description="All waypoint actions are permitted by vehicle profile",
            passed=bool(waypoints) and len(disallowed) == 0,
            measured_value=", ".join(disallowed) if disallowed else "all permitted",
            threshold=", ".join(a.value for a in profile.navigation.allowed_actions),
            reason=(
                "OK"
                if waypoints and not disallowed
                else ("No waypoints to validate" if not waypoints else f"Disallowed actions: {disallowed}")
            ),
        )
    )

    # 3. Altitude bounds (min and max across vehicle profile and scenario restrictions)
    effective_min_alt = max(
        profile.limits.min_altitude_m, scenario.altitude_restrictions.min_altitude_m
    )
    effective_max_alt = min(
        profile.limits.max_altitude_m, scenario.altitude_restrictions.max_altitude_m
    )
    alt_violations: list[str] = []
    max_seen_alt = 0.0
    if intent.requested_altitude_m > effective_max_alt or intent.requested_altitude_m < effective_min_alt:
        alt_violations.append(
            f"Requested altitude {intent.requested_altitude_m}m outside [{effective_min_alt}, {effective_max_alt}]m"
        )
    for wp in waypoints:
        max_seen_alt = max(max_seen_alt, wp.altitude_m)
        if wp.action == MissionAction.LAND:
            if wp.altitude_m < 0.0 or wp.altitude_m > effective_max_alt:
                alt_violations.append(f"Step {wp.step} LAND altitude {wp.altitude_m}m invalid")
        else:
            if wp.altitude_m < effective_min_alt or wp.altitude_m > effective_max_alt:
                alt_violations.append(
                    f"Step {wp.step} ({wp.action.value}) altitude {wp.altitude_m}m outside [{effective_min_alt}, {effective_max_alt}]m"
                )

    rules.append(
        SafetyRuleResult(
            rule_id="ALTITUDE_BOUNDS",
            description="Requested and waypoint altitudes stay within vehicle and scenario limits",
            passed=len(alt_violations) == 0,
            measured_value=max(max_seen_alt, intent.requested_altitude_m),
            threshold=f"[{effective_min_alt}, {effective_max_alt}] m",
            reason="OK" if not alt_violations else "; ".join(alt_violations),
        )
    )

    # 4. Scenario boundaries (points and connecting segments)
    boundary_violations: list[str] = []
    for wp in waypoints:
        if not world.is_point_within_bounds(wp.east_m, wp.north_m):
            boundary_violations.append(f"Step {wp.step} ({wp.east_m:.1f}, {wp.north_m:.1f}) out of bounds")
    for w1, w2 in zip(waypoints[:-1], waypoints[1:]):
        if not world.is_segment_within_bounds((w1.east_m, w1.north_m), (w2.east_m, w2.north_m)):
            boundary_violations.append(f"Segment {w1.step}->{w2.step} exits scenario bounds")

    rules.append(
        SafetyRuleResult(
            rule_id="SCENARIO_BOUNDARIES",
            description="All waypoints and flight legs remain inside scenario boundaries",
            passed=bool(waypoints) and len(boundary_violations) == 0,
            measured_value=len(boundary_violations),
            threshold=0,
            reason=(
                "OK"
                if waypoints and not boundary_violations
                else ("No waypoints to validate" if not waypoints else "; ".join(boundary_violations))
            ),
        )
    )

    # 5. Direct geofence intersections (clearance = 0m)
    geofence_hits: list[str] = []
    for wp in waypoints:
        if wp.action in (MissionAction.TAKEOFF, MissionAction.LAND):
            col_hits = world.find_vertical_column_violations(
                wp.east_m, wp.north_m, 0.0, max(wp.altitude_m, intent.requested_altitude_m), clearance_m=0.0
            )
            if col_hits:
                geofence_hits.append(f"Step {wp.step} vertical column intersects {col_hits}")
        else:
            pt_hits = world.find_point_violations(wp.east_m, wp.north_m, wp.altitude_m, clearance_m=0.0)
            if pt_hits:
                geofence_hits.append(f"Step {wp.step} inside no-go zone(s) {pt_hits}")

    for w1, w2 in zip(waypoints[:-1], waypoints[1:]):
        seg_hits = _segment_violations_over_altitude_band(
            world,
            (w1.east_m, w1.north_m),
            (w2.east_m, w2.north_m),
            w1.altitude_m,
            w2.altitude_m,
            clearance_m=0.0,
        )
        if seg_hits:
            geofence_hits.append(f"Segment {w1.step}->{w2.step} intersects {seg_hits}")

    rules.append(
        SafetyRuleResult(
            rule_id="GEOFENCE_INTERSECTION",
            description="No waypoints, vertical columns, or flight legs intersect restricted no-go zones",
            passed=bool(waypoints) and len(geofence_hits) == 0,
            measured_value=len(geofence_hits),
            threshold=0,
            reason=(
                "OK"
                if waypoints and not geofence_hits
                else ("No waypoints to validate" if not waypoints else "; ".join(geofence_hits))
            ),
        )
    )

    # 6. Minimum obstacle clearance buffer
    clearance_m = profile.limits.obstacle_clearance_m
    clearance_hits: list[str] = []
    for wp in waypoints:
        if wp.action in (MissionAction.TAKEOFF, MissionAction.LAND):
            col_hits = world.find_vertical_column_violations(
                wp.east_m,
                wp.north_m,
                0.0,
                max(wp.altitude_m, intent.requested_altitude_m),
                clearance_m=clearance_m,
            )
            if col_hits:
                clearance_hits.append(
                    f"Step {wp.step} vertical column violates {clearance_m}m clearance of {col_hits}"
                )
        else:
            pt_hits = world.find_point_violations(
                wp.east_m, wp.north_m, wp.altitude_m, clearance_m=clearance_m
            )
            if pt_hits:
                clearance_hits.append(
                    f"Step {wp.step} violates {clearance_m}m clearance of {pt_hits}"
                )

    for w1, w2 in zip(waypoints[:-1], waypoints[1:]):
        seg_hits = _segment_violations_over_altitude_band(
            world,
            (w1.east_m, w1.north_m),
            (w2.east_m, w2.north_m),
            w1.altitude_m,
            w2.altitude_m,
            clearance_m=clearance_m,
        )
        if seg_hits:
            clearance_hits.append(
                f"Segment {w1.step}->{w2.step} violates {clearance_m}m clearance of {seg_hits}"
            )

    rules.append(
        SafetyRuleResult(
            rule_id="OBSTACLE_CLEARANCE",
            description=f"All flight legs maintain >= {clearance_m}m obstacle clearance",
            passed=bool(waypoints) and len(clearance_hits) == 0,
            measured_value=len(clearance_hits),
            threshold=f">= {clearance_m} m",
            reason=(
                "OK"
                if waypoints and not clearance_hits
                else ("No waypoints to validate" if not waypoints else "; ".join(clearance_hits))
            ),
        )
    )

    # 7. Battery reserve & vehicle maximum range
    min_reserve = profile.limits.min_battery_reserve_pct
    battery_ok = (
        energy_report.is_feasible
        and energy_report.estimated_remaining_pct >= min_reserve
        and energy_report.estimated_remaining_pct >= 0.0
    )
    rules.append(
        SafetyRuleResult(
            rule_id="BATTERY_RESERVE",
            description="Estimated remaining battery meets minimum reserve threshold",
            passed=battery_ok,
            measured_value=energy_report.estimated_remaining_pct,
            threshold=f">= {min_reserve} %",
            reason=(
                "OK"
                if battery_ok
                else f"Remaining battery {energy_report.estimated_remaining_pct:.2f}% is below reserve {min_reserve:.2f}%"
            ),
        )
    )

    range_ok = math.isfinite(total_distance_m) and 0.0 <= total_distance_m <= profile.limits.max_range_m
    rules.append(
        SafetyRuleResult(
            rule_id="MAX_RANGE",
            description="Total mission horizontal distance is within vehicle range limit",
            passed=range_ok,
            measured_value=round(total_distance_m, 2) if math.isfinite(total_distance_m) else "inf",
            threshold=f"<= {profile.limits.max_range_m} m",
            reason=(
                "OK"
                if range_ok
                else f"Mission distance {total_distance_m:.2f}m exceeds max range {profile.limits.max_range_m}m"
            ),
        )
    )

    # 8. Route structural validity (starts with TAKEOFF, consistent distance, RTB/LAND if required)
    route_errors: list[str] = []
    if not waypoints:
        route_errors.append("Route is empty")
    else:
        if waypoints[0].action != MissionAction.TAKEOFF:
            route_errors.append(f"First action must be TAKEOFF, got {waypoints[0].action.value}")
        home_dist_start = math.hypot(
            waypoints[0].east_m - world.home_enu[0],
            waypoints[0].north_m - world.home_enu[1],
        )
        if home_dist_start > 1.0:
            route_errors.append(f"TAKEOFF must start at home base (offset {home_dist_start:.2f}m)")

        computed_dist = polyline_distance_m([(wp.east_m, wp.north_m) for wp in waypoints])
        if not math.isfinite(total_distance_m) or abs(computed_dist - total_distance_m) > 1.0:
            route_errors.append(
                f"Reported distance {total_distance_m:.2f}m mismatches waypoint polyline {computed_dist:.2f}m"
            )

        if profile.safety.require_return_to_base or intent.return_to_base:
            if waypoints[-1].action != MissionAction.LAND:
                route_errors.append(
                    f"Return-to-base mission must end with LAND, got {waypoints[-1].action.value}"
                )
            home_dist_end = math.hypot(
                waypoints[-1].east_m - world.home_enu[0],
                waypoints[-1].north_m - world.home_enu[1],
            )
            if home_dist_end > 1.0:
                route_errors.append(
                    f"Final waypoint must return to home base (offset {home_dist_end:.2f}m)"
                )

    rules.append(
        SafetyRuleResult(
            rule_id="ROUTE_VALIDITY",
            description="Route starts with TAKEOFF, matches distance geometry, and satisfies RTB/LAND",
            passed=len(route_errors) == 0,
            measured_value="valid" if not route_errors else f"{len(route_errors)} error(s)",
            threshold="valid sequence",
            reason="OK" if not route_errors else "; ".join(route_errors),
        )
    )

    blocking = [f"[{r.rule_id}] {r.reason}" for r in rules if not r.passed]
    status = SafetyStatus.REJECTED if blocking else SafetyStatus.APPROVED

    return SafetyReport(
        status=status,
        checked_at_utc=datetime.now(timezone.utc),
        rules=rules,
        blocking_reasons=blocking,
    )
