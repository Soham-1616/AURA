"""Geographic WGS84 <-> Local ENU coordinate conversion using pyproj."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from pyproj import Transformer

if TYPE_CHECKING:
    from aura.core.config import ScenarioConfig

_MIN_ALT_M = -500.0
_MAX_ALT_M = 100_000.0
_MAX_LOCAL_OFFSET_M = 500_000.0


def validate_wgs84(lat_deg: float, lon_deg: float, alt_m: float = 0.0) -> None:
    """Validate geographic WGS84 coordinates and ellipsoidal altitude."""
    for name, val in (("lat_deg", lat_deg), ("lon_deg", lon_deg), ("alt_m", alt_m)):
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
            raise ValueError(f"{name} must be a finite numeric value")
    if not (-90.0 <= lat_deg <= 90.0):
        raise ValueError(f"lat_deg={lat_deg} out of valid range [-90.0, 90.0]")
    if not (-180.0 <= lon_deg <= 180.0):
        raise ValueError(f"lon_deg={lon_deg} out of valid range [-180.0, 180.0]")
    if not (_MIN_ALT_M <= alt_m <= _MAX_ALT_M):
        raise ValueError(f"alt_m={alt_m} out of valid range [{_MIN_ALT_M}, {_MAX_ALT_M}]")


def validate_enu(east_m: float, north_m: float, up_m: float = 0.0) -> None:
    """Validate local ENU meter coordinates."""
    for name, val in (("east_m", east_m), ("north_m", north_m), ("up_m", up_m)):
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
            raise ValueError(f"{name} must be a finite numeric value")
    if abs(east_m) > _MAX_LOCAL_OFFSET_M or abs(north_m) > _MAX_LOCAL_OFFSET_M:
        raise ValueError(
            f"Local ENU horizontal offset ({east_m}, {north_m}) exceeds +/-{_MAX_LOCAL_OFFSET_M}m tangent-plane limit"
        )
    if not (_MIN_ALT_M <= up_m <= _MAX_ALT_M):
        raise ValueError(f"up_m={up_m} out of valid range [{_MIN_ALT_M}, {_MAX_ALT_M}]")


class LocalENUConverter:
    """Exact ellipsoidal WGS84 <-> Topocentric ENU converter anchored at a scenario origin."""

    def __init__(self, origin_lat_deg: float, origin_lon_deg: float, origin_alt_m: float = 0.0) -> None:
        validate_wgs84(origin_lat_deg, origin_lon_deg, origin_alt_m)
        self.origin_lat_deg = float(origin_lat_deg)
        self.origin_lon_deg = float(origin_lon_deg)
        self.origin_alt_m = float(origin_alt_m)

        pipeline = (
            "+proj=pipeline "
            "+step +proj=unitconvert +xy_in=deg +xy_out=rad "
            "+step +proj=cart +ellps=WGS84 "
            f"+step +proj=topocentric +lon_0={self.origin_lon_deg} "
            f"+lat_0={self.origin_lat_deg} +h_0={self.origin_alt_m} +ellps=WGS84"
        )
        self._transformer = Transformer.from_pipeline(pipeline)

    @classmethod
    def from_scenario(cls, scenario: ScenarioConfig) -> LocalENUConverter:
        """Create a converter anchored at a scenario's defined geographic origin."""
        return cls(
            origin_lat_deg=scenario.origin.lat,
            origin_lon_deg=scenario.origin.lon,
            origin_alt_m=scenario.origin.alt_m,
        )

    def wgs84_to_enu(
        self, lat_deg: float, lon_deg: float, alt_m: float = 0.0
    ) -> tuple[float, float, float]:
        """Convert WGS84 (lat_deg, lon_deg, alt_m) to local (east_m, north_m, up_m)."""
        validate_wgs84(lat_deg, lon_deg, alt_m)
        east_m, north_m, up_m = self._transformer.transform(lon_deg, lat_deg, alt_m)
        return (float(east_m), float(north_m), float(up_m))

    def enu_to_wgs84(
        self, east_m: float, north_m: float, up_m: float = 0.0
    ) -> tuple[float, float, float]:
        """Convert local (east_m, north_m, up_m) back to WGS84 (lat_deg, lon_deg, alt_m)."""
        validate_enu(east_m, north_m, up_m)
        lon_deg, lat_deg, alt_m = self._transformer.transform(
            east_m, north_m, up_m, direction="INVERSE"
        )
        return (float(lat_deg), float(lon_deg), float(alt_m))

    def polygon_wgs84_to_enu(
        self, vertices: Sequence[tuple[float, float]]
    ) -> list[tuple[float, float]]:
        """Project a sequence of (lat_deg, lon_deg) vertices to 2D local ENU (east_m, north_m)."""
        projected: list[tuple[float, float]] = []
        for lat_deg, lon_deg in vertices:
            east_m, north_m, _ = self.wgs84_to_enu(lat_deg, lon_deg, self.origin_alt_m)
            projected.append((east_m, north_m))
        return projected
