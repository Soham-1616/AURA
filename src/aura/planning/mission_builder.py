"""Deterministic mission planning pipeline combining world, A*, energy, and safety gate."""

from __future__ import annotations

from dataclasses import dataclass

from aura.core.config import ScenarioConfig, VehicleProfile
from aura.core.schemas import (
    EnergyReport,
    MissionAction,
    MissionIntent,
    PlannedMission,
    SafetyReport,
    SafetyRuleResult,
    SafetyStatus,
    Waypoint,
    compute_plan_hash,
)
from aura.planning.astar import plan_route_25d
from aura.planning.energy import estimate_flight_duration_s, estimate_segmented_energy
from aura.planning.world import ScenarioWorld
from aura.safety.gate import evaluate_mission_safety


@dataclass(frozen=True)
class PlanningOutcome:
    """Result of deterministic mission planning and safety validation."""

    success: bool
    planned_mission: PlannedMission | None
    safety_report: SafetyReport
    error_reason: str | None = None


def resolve_target_enu(
    intent: MissionIntent, world: ScenarioWorld
) -> tuple[float, float] | None:
    """Resolve an intent's named sector or WGS84 coordinates to local ENU (east_m, north_m)."""
    if intent.target_sector is not None:
        return world.sectors_enu.get(intent.target_sector)
    if intent.target_lat_deg is not None and intent.target_lon_deg is not None:
        east_m, north_m, _ = world.converter.wgs84_to_enu(
            intent.target_lat_deg,
            intent.target_lon_deg,
            world.scenario.origin.alt_m,
        )
        return (east_m, north_m)
    return None


def assemble_waypoints(
    intent: MissionIntent,
    outbound_pts: list[tuple[float, float]],
    return_pts: list[tuple[float, float]],
    target_enu: tuple[float, float],
    profile: VehicleProfile,
    world: ScenarioWorld,
    return_to_base: bool,
) -> list[Waypoint]:
    """Assemble canonical sequential 3D Waypoints from planned 2.5D ENU polylines."""
    waypoints: list[Waypoint] = []
    step = 1
    alt_m = intent.requested_altitude_m
    cruise_speed = profile.kinematics.cruise_speed_mps

    def add_wp(
        action: MissionAction,
        east_m: float,
        north_m: float,
        wp_alt_m: float,
        hold_s: float = 0.0,
    ) -> None:
        nonlocal step
        lat_deg, lon_deg, _ = world.converter.enu_to_wgs84(
            east_m, north_m, world.scenario.origin.alt_m
        )
        waypoints.append(
            Waypoint(
                step=step,
                action=action,
                east_m=round(east_m, 4),
                north_m=round(north_m, 4),
                altitude_m=round(wp_alt_m, 4),
                lat_deg=round(lat_deg, 8),
                lon_deg=round(lon_deg, 8),
                hold_duration_s=hold_s,
                speed_mps=(
                    cruise_speed
                    if action in (MissionAction.GOTO_WAYPOINT, MissionAction.RETURN_TO_BASE)
                    else None
                ),
            )
        )
        step += 1

    add_wp(MissionAction.TAKEOFF, world.home_enu[0], world.home_enu[1], alt_m)
    for east_m, north_m in outbound_pts[1:]:
        add_wp(MissionAction.GOTO_WAYPOINT, east_m, north_m, alt_m)
    if intent.inspect_duration_s > 0.0:
        add_wp(
            MissionAction.INSPECT_AREA,
            target_enu[0],
            target_enu[1],
            alt_m,
            hold_s=intent.inspect_duration_s,
        )
    if return_to_base:
        for east_m, north_m in return_pts[1:]:
            add_wp(MissionAction.RETURN_TO_BASE, east_m, north_m, alt_m)
        add_wp(MissionAction.LAND, world.home_enu[0], world.home_enu[1], 0.0)

    return waypoints


def build_planned_mission(
    intent: MissionIntent,
    profile: VehicleProfile,
    scenario: ScenarioConfig,
) -> PlanningOutcome:
    """Deterministically plan, energy-check, and safety-validate a MissionIntent."""
    world = ScenarioWorld(scenario)
    target_enu = resolve_target_enu(intent, world)
    if target_enu is None:
        reason = f"Unknown target_sector '{intent.target_sector}' in scenario '{scenario.scenario_id}'"
        failed_report = SafetyReport(
            status=SafetyStatus.REJECTED,
            rules=[
                SafetyRuleResult(
                    rule_id="TARGET_RESOLUTION",
                    description="Mission target resolves to valid coordinates",
                    passed=False,
                    measured_value=intent.target_sector,
                    threshold="known sector or coordinates",
                    reason=reason,
                )
            ],
            blocking_reasons=[f"[TARGET_RESOLUTION] {reason}"],
        )
        return PlanningOutcome(
            success=False,
            planned_mission=None,
            safety_report=failed_report,
            error_reason=reason,
        )

    alt_m = intent.requested_altitude_m
    grid_res_m = profile.navigation.grid_resolution_m
    clearance_m = profile.limits.obstacle_clearance_m

    outbound = plan_route_25d(
        world=world,
        start_enu=world.home_enu,
        goal_enu=target_enu,
        altitude_m=alt_m,
        grid_resolution_m=grid_res_m,
        clearance_m=clearance_m,
    )
    if not outbound.found:
        reason = outbound.failure_reason or "Outbound pathfinding failed"
        empty_energy = estimate_segmented_energy(
            profile=profile,
            outbound_distance_m=0.0,
            return_distance_m=0.0,
            cruise_altitude_m=alt_m,
            inspect_duration_s=intent.inspect_duration_s,
            initial_battery_pct=intent.initial_battery_pct,
        )
        safety_report = evaluate_mission_safety(
            intent=intent,
            waypoints=[],
            total_distance_m=0.0,
            energy_report=empty_energy,
            profile=profile,
            world=world,
        )
        return PlanningOutcome(
            success=False,
            planned_mission=None,
            safety_report=safety_report,
            error_reason=reason,
        )

    return_to_base = intent.return_to_base or profile.safety.require_return_to_base
    return_pts: list[tuple[float, float]] = []
    return_dist_m = 0.0
    if return_to_base:
        inbound = plan_route_25d(
            world=world,
            start_enu=target_enu,
            goal_enu=world.home_enu,
            altitude_m=alt_m,
            grid_resolution_m=grid_res_m,
            clearance_m=clearance_m,
        )
        if not inbound.found:
            reason = inbound.failure_reason or "Return pathfinding failed"
            empty_energy = estimate_segmented_energy(
                profile=profile,
                outbound_distance_m=outbound.total_distance_m,
                return_distance_m=0.0,
                cruise_altitude_m=alt_m,
                inspect_duration_s=intent.inspect_duration_s,
                initial_battery_pct=intent.initial_battery_pct,
            )
            safety_report = evaluate_mission_safety(
                intent=intent,
                waypoints=[],
                total_distance_m=0.0,
                energy_report=empty_energy,
                profile=profile,
                world=world,
            )
            return PlanningOutcome(
                success=False,
                planned_mission=None,
                safety_report=safety_report,
                error_reason=reason,
            )
        return_pts = inbound.waypoints_enu
        return_dist_m = inbound.total_distance_m

    waypoints = assemble_waypoints(
        intent=intent,
        outbound_pts=outbound.waypoints_enu,
        return_pts=return_pts,
        target_enu=target_enu,
        profile=profile,
        world=world,
        return_to_base=return_to_base,
    )

    total_distance_m = round(outbound.total_distance_m + return_dist_m, 4)
    duration_s = estimate_flight_duration_s(
        profile=profile,
        outbound_distance_m=outbound.total_distance_m,
        return_distance_m=return_dist_m,
        cruise_altitude_m=alt_m,
        inspect_duration_s=intent.inspect_duration_s,
    )
    energy_report: EnergyReport = estimate_segmented_energy(
        profile=profile,
        outbound_distance_m=outbound.total_distance_m,
        return_distance_m=return_dist_m,
        cruise_altitude_m=alt_m,
        inspect_duration_s=intent.inspect_duration_s,
        initial_battery_pct=intent.initial_battery_pct,
    )
    safety_report = evaluate_mission_safety(
        intent=intent,
        waypoints=waypoints,
        total_distance_m=total_distance_m,
        energy_report=energy_report,
        profile=profile,
        world=world,
    )
    plan_hash = compute_plan_hash(
        mission_id=intent.mission_id,
        vehicle_id=profile.vehicle_id,
        scenario_id=scenario.scenario_id,
        waypoints=waypoints,
        safety_status=safety_report.status,
    )
    planned = PlannedMission(
        mission_id=intent.mission_id,
        vehicle_id=profile.vehicle_id,
        scenario_id=scenario.scenario_id,
        intent=intent,
        waypoints=waypoints,
        total_distance_m=total_distance_m,
        estimated_duration_s=duration_s,
        energy_report=energy_report,
        safety_report=safety_report,
        plan_hash=plan_hash,
    )
    return PlanningOutcome(
        success=(safety_report.status == SafetyStatus.APPROVED),
        planned_mission=planned,
        safety_report=safety_report,
        error_reason=None if safety_report.status == SafetyStatus.APPROVED else "; ".join(safety_report.blocking_reasons),
    )
