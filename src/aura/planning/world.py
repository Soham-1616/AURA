"""Shared 2.5D metric world model built from ScenarioConfig and LocalENUConverter."""

from __future__ import annotations

from dataclasses import dataclass

from shapely.geometry import LineString, Point, Polygon, box

from aura.core.config import ScenarioConfig
from aura.core.coordinates import LocalENUConverter


@dataclass(frozen=True)
class Obstacle2D:
    """Projected 2D ENU obstacle polygon with vertical altitude bounds."""

    zone_id: str
    min_altitude_m: float
    max_altitude_m: float
    polygon: Polygon

    def overlaps_altitude(self, altitude_m: float) -> bool:
        """Return True if a horizontal flight plane at altitude_m intersects this zone."""
        return self.min_altitude_m <= altitude_m <= self.max_altitude_m

    def overlaps_altitude_band(self, low_m: float, high_m: float) -> bool:
        """Return True if a vertical range [low_m, high_m] overlaps this zone."""
        return not (high_m < self.min_altitude_m or low_m > self.max_altitude_m)

    def inflated(self, clearance_m: float) -> Polygon:
        """Return the obstacle polygon expanded by Euclidean clearance_m."""
        if clearance_m <= 0.0:
            return self.polygon
        return self.polygon.buffer(clearance_m)


class ScenarioWorld:
    """Metric ENU world representation shared by pathfinding and safety validation."""

    def __init__(self, scenario: ScenarioConfig, converter: LocalENUConverter | None = None) -> None:
        self.scenario = scenario
        self.converter = converter or LocalENUConverter.from_scenario(scenario)

        bounds = scenario.boundaries_enu
        self.boundary_box = box(
            bounds.min_east_m,
            bounds.min_north_m,
            bounds.max_east_m,
            bounds.max_north_m,
        )

        home_e, home_n, _ = self.converter.wgs84_to_enu(
            scenario.home_base.lat,
            scenario.home_base.lon,
            scenario.origin.alt_m,
        )
        self.home_enu: tuple[float, float] = (home_e, home_n)

        self.sectors_enu: dict[str, tuple[float, float]] = {}
        for sector_id, sector in scenario.named_sectors.items():
            se, sn, _ = self.converter.wgs84_to_enu(
                sector.lat,
                sector.lon,
                scenario.origin.alt_m,
            )
            self.sectors_enu[sector_id] = (se, sn)

        self.obstacles: list[Obstacle2D] = []
        for zone in scenario.no_go_zones:
            pts = self.converter.polygon_wgs84_to_enu(
                [(v.lat, v.lon) for v in zone.polygon_wgs84]
            )
            poly = Polygon(pts)
            if not poly.is_valid or poly.area <= 0.0:
                raise ValueError(f"No-go zone '{zone.zone_id}' produced an invalid polygon")
            self.obstacles.append(
                Obstacle2D(
                    zone_id=zone.zone_id,
                    min_altitude_m=zone.min_altitude_m,
                    max_altitude_m=zone.max_altitude_m,
                    polygon=poly,
                )
            )

    def active_obstacles(self, altitude_m: float) -> list[Obstacle2D]:
        """Return obstacles active at the specified horizontal cruise altitude."""
        return [obs for obs in self.obstacles if obs.overlaps_altitude(altitude_m)]

    def is_point_within_bounds(self, east_m: float, north_m: float) -> bool:
        """Return True if (east_m, north_m) lies inside or on the scenario boundary."""
        return bool(self.boundary_box.covers(Point(east_m, north_m)))

    def is_segment_within_bounds(
        self, start: tuple[float, float], end: tuple[float, float]
    ) -> bool:
        """Return True if the entire straight segment stays inside scenario bounds."""
        return bool(self.boundary_box.covers(LineString([start, end])))

    def find_point_violations(
        self,
        east_m: float,
        north_m: float,
        altitude_m: float,
        clearance_m: float = 0.0,
    ) -> list[str]:
        """Return zone_ids of obstacles violated by a point at altitude_m."""
        pt = Point(east_m, north_m)
        violations: list[str] = []
        for obs in self.active_obstacles(altitude_m):
            if obs.inflated(clearance_m).intersects(pt):
                violations.append(obs.zone_id)
        return violations

    def find_segment_violations(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        altitude_m: float,
        clearance_m: float = 0.0,
    ) -> list[str]:
        """Return zone_ids of obstacles intersected by a horizontal segment."""
        seg = LineString([start, end])
        violations: list[str] = []
        for obs in self.active_obstacles(altitude_m):
            if obs.inflated(clearance_m).intersects(seg):
                violations.append(obs.zone_id)
        return violations

    def find_vertical_column_violations(
        self,
        east_m: float,
        north_m: float,
        low_alt_m: float,
        high_alt_m: float,
        clearance_m: float = 0.0,
    ) -> list[str]:
        """Return zone_ids of obstacles intersecting a vertical climb/descent column."""
        pt = Point(east_m, north_m)
        violations: list[str] = []
        for obs in self.obstacles:
            if obs.overlaps_altitude_band(low_alt_m, high_alt_m):
                if obs.inflated(clearance_m).intersects(pt):
                    violations.append(obs.zone_id)
        return violations
