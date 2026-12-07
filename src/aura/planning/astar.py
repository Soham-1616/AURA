"""2.5D Altitude-Band A* Pathfinding Engine.

Pathfinding Mode: 2.5D
----------------------
- Horizontal navigation plans over a discrete 2D grid in local ENU meters
  `(east_m, north_m)` at the mission's cruise `altitude_m`, using 8-connected
  neighbors with Euclidean step costs and diagonal corner-cutting prevention.
- Vertical altitude awareness (the `.5D` dimension):
  1. Only no-go zones whose `[min_altitude_m, max_altitude_m]` span overlaps
     `altitude_m` block the horizontal cruise plane.
  2. Takeoff/climb at the start location and descent/landing at the goal
     location are validated against vertical column intersections across
     `[0.0, altitude_m]`.
- Route smoothing uses continuous Shapely segment-polygon intersection checks
  against inflated obstacle polygons so a smoothed path can never clip or cross
  an obstacle or leave scenario boundaries.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import LineString
from shapely.prepared import PreparedGeometry, prep

from aura.planning.world import ScenarioWorld


@dataclass(frozen=True)
class PathfindingResult:
    """Outcome of a 2.5D A* pathfinding request."""

    found: bool
    waypoints_enu: list[tuple[float, float]] = field(default_factory=list)
    raw_waypoints_enu: list[tuple[float, float]] = field(default_factory=list)
    total_distance_m: float = 0.0
    expanded_nodes: int = 0
    failure_reason: str | None = None


def polyline_distance_m(points: list[tuple[float, float]]) -> float:
    """Compute exact 2D Euclidean distance along an ordered ENU polyline."""
    if len(points) < 2:
        return 0.0
    total = 0.0
    for (x1, y1), (x2, y2) in zip(points[:-1], points[1:]):
        total += math.hypot(x2 - x1, y2 - y1)
    return total


def _validate_inputs(
    start_enu: tuple[float, float],
    goal_enu: tuple[float, float],
    altitude_m: float,
    grid_resolution_m: float,
    clearance_m: float,
) -> None:
    for name, val in (
        ("start_east_m", start_enu[0]),
        ("start_north_m", start_enu[1]),
        ("goal_east_m", goal_enu[0]),
        ("goal_north_m", goal_enu[1]),
        ("altitude_m", altitude_m),
        ("grid_resolution_m", grid_resolution_m),
        ("clearance_m", clearance_m),
    ):
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite")
    if altitude_m <= 0.0:
        raise ValueError("altitude_m must be strictly positive")
    if grid_resolution_m <= 0.0:
        raise ValueError("grid_resolution_m must be strictly positive")
    if clearance_m < 0.0:
        raise ValueError("clearance_m cannot be negative")


def _smooth_path(
    path: list[tuple[float, float]],
    world: ScenarioWorld,
    prepared_obstacles: list[PreparedGeometry],
) -> list[tuple[float, float]]:
    """Greedy line-of-sight shortcutting verified against continuous obstacles."""
    if len(path) <= 2:
        return list(path)

    smoothed: list[tuple[float, float]] = [path[0]]
    current_idx = 0
    last_idx = len(path) - 1

    while current_idx < last_idx:
        chosen_next = current_idx + 1
        for candidate_idx in range(last_idx, current_idx + 1, -1):
            p1 = path[current_idx]
            p2 = path[candidate_idx]
            seg = LineString([p1, p2])
            if not world.boundary_box.covers(seg):
                continue
            if any(obs.intersects(seg) for obs in prepared_obstacles):
                continue
            chosen_next = candidate_idx
            break

        smoothed.append(path[chosen_next])
        current_idx = chosen_next

    return smoothed


def plan_route_25d(
    world: ScenarioWorld,
    start_enu: tuple[float, float],
    goal_enu: tuple[float, float],
    altitude_m: float,
    grid_resolution_m: float = 20.0,
    clearance_m: float = 15.0,
) -> PathfindingResult:
    """Plan a collision-free 2.5D ENU path using A* and continuous collision-checked smoothing."""
    _validate_inputs(start_enu, goal_enu, altitude_m, grid_resolution_m, clearance_m)

    # 1. Start & destination boundary validation
    if not world.is_point_within_bounds(*start_enu):
        return PathfindingResult(
            found=False,
            failure_reason=f"Start point {start_enu} is outside scenario boundaries",
        )
    if not world.is_point_within_bounds(*goal_enu):
        return PathfindingResult(
            found=False,
            failure_reason=f"Destination point {goal_enu} is outside scenario boundaries",
        )

    # 2. Start & destination obstacle + vertical column validation
    start_violations = world.find_vertical_column_violations(
        start_enu[0], start_enu[1], 0.0, altitude_m, clearance_m
    )
    if start_violations:
        return PathfindingResult(
            found=False,
            failure_reason=f"Start point violates no-go zone(s) {start_violations}",
        )

    goal_violations = world.find_vertical_column_violations(
        goal_enu[0], goal_enu[1], 0.0, altitude_m, clearance_m
    )
    if goal_violations:
        return PathfindingResult(
            found=False,
            failure_reason=f"Destination point violates no-go zone(s) {goal_violations}",
        )

    if math.hypot(goal_enu[0] - start_enu[0], goal_enu[1] - start_enu[1]) < 1e-6:
        return PathfindingResult(
            found=True,
            waypoints_enu=[start_enu],
            raw_waypoints_enu=[start_enu],
            total_distance_m=0.0,
            expanded_nodes=0,
        )

    active_obs = world.active_obstacles(altitude_m)
    inflated_polys = [obs.inflated(clearance_m) for obs in active_obs]
    prepared_obs = [prep(poly) for poly in inflated_polys]

    # Fast exact check: if direct straight-line segment is clear, return immediately
    direct_seg = LineString([start_enu, goal_enu])
    if world.boundary_box.covers(direct_seg) and not any(
        obs.intersects(direct_seg) for obs in prepared_obs
    ):
        waypoints = [start_enu, goal_enu]
        return PathfindingResult(
            found=True,
            waypoints_enu=waypoints,
            raw_waypoints_enu=waypoints,
            total_distance_m=polyline_distance_m(waypoints),
            expanded_nodes=0,
        )

    # 3. Build discrete occupancy grid over scenario boundaries
    bounds = world.scenario.boundaries_enu
    nx = int(math.floor((bounds.max_east_m - bounds.min_east_m) / grid_resolution_m)) + 1
    ny = int(math.floor((bounds.max_north_m - bounds.min_north_m) / grid_resolution_m)) + 1

    def to_xy(ix: int, iy: int) -> tuple[float, float]:
        return (
            bounds.min_east_m + ix * grid_resolution_m,
            bounds.min_north_m + iy * grid_resolution_m,
        )

    occupied = np.zeros((nx, ny), dtype=bool)
    if inflated_polys:
        from shapely import intersects_xy

        xs = bounds.min_east_m + np.arange(nx) * grid_resolution_m
        ys = bounds.min_north_m + np.arange(ny) * grid_resolution_m
        grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
        for poly in inflated_polys:
            occupied |= intersects_xy(poly, grid_x, grid_y)

    def nearest_accessible_node(target: tuple[float, float]) -> tuple[int, int] | None:
        base_ix = min(max(round((target[0] - bounds.min_east_m) / grid_resolution_m), 0), nx - 1)
        base_iy = min(max(round((target[1] - bounds.min_north_m) / grid_resolution_m), 0), ny - 1)
        candidates: list[tuple[float, int, int]] = []
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                cx, cy = base_ix + dx, base_iy + dy
                if 0 <= cx < nx and 0 <= cy < ny and not occupied[cx, cy]:
                    node_xy = to_xy(cx, cy)
                    seg = LineString([target, node_xy])
                    if not any(obs.intersects(seg) for obs in prepared_obs):
                        dist = math.hypot(node_xy[0] - target[0], node_xy[1] - target[1])
                        candidates.append((dist, cx, cy))
        if not candidates:
            return None
        candidates.sort()
        _, best_ix, best_iy = candidates[0]
        return (best_ix, best_iy)

    start_node = nearest_accessible_node(start_enu)
    goal_node = nearest_accessible_node(goal_enu)
    if start_node is None:
        return PathfindingResult(
            found=False,
            failure_reason="Unable to connect start location to a collision-free grid node",
        )
    if goal_node is None:
        return PathfindingResult(
            found=False,
            failure_reason="Unable to connect destination location to a collision-free grid node",
        )

    # 4. Run 8-connected A* search
    diag_cost = grid_resolution_m * math.sqrt(2.0)
    neighbors = [
        (1, 0, grid_resolution_m),
        (-1, 0, grid_resolution_m),
        (0, 1, grid_resolution_m),
        (0, -1, grid_resolution_m),
        (1, 1, diag_cost),
        (1, -1, diag_cost),
        (-1, 1, diag_cost),
        (-1, -1, diag_cost),
    ]

    def heuristic(a: tuple[int, int], b: tuple[int, int]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1]) * grid_resolution_m

    open_heap: list[tuple[float, float, tuple[int, int]]] = []
    heapq.heappush(open_heap, (heuristic(start_node, goal_node), 0.0, start_node))
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    g_score: dict[tuple[int, int], float] = {start_node: 0.0}
    closed: set[tuple[int, int]] = set()
    expanded = 0

    while open_heap:
        _, current_g, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        closed.add(current)
        expanded += 1

        if current == goal_node:
            grid_nodes: list[tuple[int, int]] = [current]
            while current in came_from:
                current = came_from[current]
                grid_nodes.append(current)
            grid_nodes.reverse()

            raw_path: list[tuple[float, float]] = [start_enu]
            for node in grid_nodes:
                pt = to_xy(*node)
                if math.hypot(pt[0] - raw_path[-1][0], pt[1] - raw_path[-1][1]) > 1e-6:
                    raw_path.append(pt)
            if math.hypot(goal_enu[0] - raw_path[-1][0], goal_enu[1] - raw_path[-1][1]) > 1e-6:
                raw_path.append(goal_enu)

            smoothed_path = _smooth_path(raw_path, world, prepared_obs)
            return PathfindingResult(
                found=True,
                waypoints_enu=smoothed_path,
                raw_waypoints_enu=raw_path,
                total_distance_m=polyline_distance_m(smoothed_path),
                expanded_nodes=expanded,
            )

        cx, cy = current
        for dx, dy, step_cost in neighbors:
            nx_i, ny_i = cx + dx, cy + dy
            if not (0 <= nx_i < nx and 0 <= ny_i < ny):
                continue
            if occupied[nx_i, ny_i]:
                continue
            # Prevent diagonal corner cutting through adjacent blocked cells
            if dx != 0 and dy != 0:
                if occupied[cx + dx, cy] or occupied[cx, cy + dy]:
                    continue

            neighbor = (nx_i, ny_i)
            tentative_g = current_g + step_cost
            if tentative_g < g_score.get(neighbor, math.inf):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score = tentative_g + heuristic(neighbor, goal_node)
                heapq.heappush(open_heap, (f_score, tentative_g, neighbor))

    return PathfindingResult(
        found=False,
        expanded_nodes=expanded,
        failure_reason="No collision-free path found within scenario boundaries",
    )
