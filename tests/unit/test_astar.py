"""Unit tests for 2.5D A* pathfinding, obstacle clearance, and collision-checked smoothing."""

from __future__ import annotations

from pathlib import Path

import pytest

from aura.core.config import NoGoZone, PolygonVertex, load_scenario
from aura.planning.astar import plan_route_25d, polyline_distance_m
from aura.planning.world import ScenarioWorld

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_direct_route_when_clear() -> None:
    scenario = load_scenario(REPO_ROOT / "scenarios" / "harbor_alpha.json")
    world = ScenarioWorld(scenario)

    # Sector Bravo is clear of zone_alpha and zone_bravo_low
    goal = world.sectors_enu["sector_bravo"]
    result = plan_route_25d(
        world=world,
        start_enu=world.home_enu,
        goal_enu=goal,
        altitude_m=50.0,
        grid_resolution_m=20.0,
        clearance_m=15.0,
    )
    assert result.found is True
    assert len(result.waypoints_enu) == 2
    assert result.total_distance_m == pytest.approx(polyline_distance_m(result.waypoints_enu))


def test_astar_detours_around_no_go_zone_with_clearance() -> None:
    scenario = load_scenario(REPO_ROOT / "scenarios" / "harbor_alpha.json")
    world = ScenarioWorld(scenario)

    # Direct path from home_base to sector_alpha crosses zone_alpha
    goal = world.sectors_enu["sector_alpha"]
    direct_violations = world.find_segment_violations(
        world.home_enu, goal, altitude_m=50.0, clearance_m=15.0
    )
    assert "zone_alpha" in direct_violations

    result = plan_route_25d(
        world=world,
        start_enu=world.home_enu,
        goal_enu=goal,
        altitude_m=50.0,
        grid_resolution_m=20.0,
        clearance_m=15.0,
    )
    assert result.found is True
    assert len(result.waypoints_enu) >= 3
    assert len(result.waypoints_enu) <= len(result.raw_waypoints_enu)

    # Verify NO segment of smoothed path crosses any active obstacle or clearance buffer
    for p1, p2 in zip(result.waypoints_enu[:-1], result.waypoints_enu[1:]):
        assert world.is_segment_within_bounds(p1, p2)
        assert world.find_segment_violations(p1, p2, altitude_m=50.0, clearance_m=15.0) == []


def test_altitude_band_awareness_25d() -> None:
    scenario = load_scenario(REPO_ROOT / "scenarios" / "harbor_alpha.json")
    world = ScenarioWorld(scenario)

    # zone_bravo_low spans 0..35m; flight at 60m clears it, flight at 25m must avoid it
    assert world.active_obstacles(60.0) == [
        obs for obs in world.obstacles if obs.zone_id != "zone_bravo_low"
    ]
    assert any(obs.zone_id == "zone_bravo_low" for obs in world.active_obstacles(25.0))


def test_start_or_destination_out_of_bounds_rejected() -> None:
    scenario = load_scenario(REPO_ROOT / "scenarios" / "harbor_alpha.json")
    world = ScenarioWorld(scenario)

    res_oob_goal = plan_route_25d(world, world.home_enu, (5000.0, 5000.0), altitude_m=50.0)
    assert res_oob_goal.found is False
    assert "outside scenario boundaries" in (res_oob_goal.failure_reason or "")

    res_oob_start = plan_route_25d(world, (-500.0, 0.0), (100.0, 100.0), altitude_m=50.0)
    assert res_oob_start.found is False
    assert "outside scenario boundaries" in (res_oob_start.failure_reason or "")


def test_destination_inside_obstacle_rejected() -> None:
    scenario = load_scenario(REPO_ROOT / "scenarios" / "harbor_alpha.json")
    world = ScenarioWorld(scenario)

    # Center of zone_alpha
    zone = scenario.no_go_zones[0]
    avg_lat = sum(v.lat for v in zone.polygon_wgs84) / len(zone.polygon_wgs84)
    avg_lon = sum(v.lon for v in zone.polygon_wgs84) / len(zone.polygon_wgs84)
    blocked_goal_e, blocked_goal_n, _ = world.converter.wgs84_to_enu(avg_lat, avg_lon, 0.0)

    res = plan_route_25d(world, world.home_enu, (blocked_goal_e, blocked_goal_n), altitude_m=50.0)
    assert res.found is False
    assert "violates no-go zone" in (res.failure_reason or "")


def test_completely_walled_off_destination_returns_no_path() -> None:
    scenario = load_scenario(REPO_ROOT / "scenarios" / "harbor_alpha.json")
    # Add a full-width barrier wall across the north=400..500m band from min_east to max_east
    wall = NoGoZone(
        zone_id="wall_barrier",
        min_altitude_m=0.0,
        max_altitude_m=200.0,
        polygon_wgs84=[
            PolygonVertex(lat=18.9235, lon=72.7400),
            PolygonVertex(lat=18.9235, lon=72.7800),
            PolygonVertex(lat=18.9250, lon=72.7800),
            PolygonVertex(lat=18.9250, lon=72.7400),
        ],
    )
    scenario.no_go_zones.append(wall)
    world = ScenarioWorld(scenario)

    goal = world.sectors_enu["sector_alpha"]
    res = plan_route_25d(world, world.home_enu, goal, altitude_m=50.0)
    assert res.found is False
    assert "No collision-free path" in (res.failure_reason or "")


@pytest.mark.parametrize(
    ("altitude", "resolution", "clearance"),
    [
        (0.0, 20.0, 15.0),
        (-10.0, 20.0, 15.0),
        (50.0, 0.0, 15.0),
        (50.0, 20.0, -5.0),
        (float("nan"), 20.0, 15.0),
    ],
)
def test_invalid_astar_parameters_raise(
    altitude: float, resolution: float, clearance: float
) -> None:
    scenario = load_scenario(REPO_ROOT / "scenarios" / "harbor_alpha.json")
    world = ScenarioWorld(scenario)
    with pytest.raises(ValueError):
        plan_route_25d(
            world,
            world.home_enu,
            world.sectors_enu["sector_bravo"],
            altitude_m=altitude,
            grid_resolution_m=resolution,
            clearance_m=clearance,
        )
