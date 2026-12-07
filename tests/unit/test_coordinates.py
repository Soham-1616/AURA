"""Unit tests for pyproj-based WGS84 <-> Local ENU coordinate conversion."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from aura.core.config import load_scenario
from aura.core.coordinates import LocalENUConverter

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_origin_maps_to_zero_enu() -> None:
    converter = LocalENUConverter(origin_lat_deg=18.92, origin_lon_deg=72.75, origin_alt_m=0.0)
    east, north, up = converter.wgs84_to_enu(18.92, 72.75, 0.0)
    assert east == pytest.approx(0.0, abs=1e-9)
    assert north == pytest.approx(0.0, abs=1e-9)
    assert up == pytest.approx(0.0, abs=1e-9)


def test_known_geodetic_offsets_and_altitude() -> None:
    scenario = load_scenario(REPO_ROOT / "scenarios" / "harbor_alpha.json")
    converter = LocalENUConverter.from_scenario(scenario)

    sector_alpha = scenario.named_sectors["sector_alpha"]
    east, north, up = converter.wgs84_to_enu(sector_alpha.lat, sector_alpha.lon, 50.0)

    # Sector alpha is ~0.012 deg east (~1.26 km) and 0.010 deg north (~1.11 km)
    assert 1200.0 < east < 1300.0
    assert 1050.0 < north < 1150.0
    assert 49.5 < up < 50.1


def test_round_trip_conversion_accuracy() -> None:
    converter = LocalENUConverter(origin_lat_deg=18.92, origin_lon_deg=72.75, origin_alt_m=12.5)
    lat_in, lon_in, alt_in = 18.936, 72.766, 75.0

    east, north, up = converter.wgs84_to_enu(lat_in, lon_in, alt_in)
    lat_out, lon_out, alt_out = converter.enu_to_wgs84(east, north, up)

    assert lat_out == pytest.approx(lat_in, abs=1e-9)
    assert lon_out == pytest.approx(lon_in, abs=1e-9)
    assert alt_out == pytest.approx(alt_in, abs=1e-6)


def test_polygon_projection() -> None:
    scenario = load_scenario(REPO_ROOT / "scenarios" / "harbor_alpha.json")
    converter = LocalENUConverter.from_scenario(scenario)
    zone = scenario.no_go_zones[0]

    poly = converter.polygon_wgs84_to_enu([(v.lat, v.lon) for v in zone.polygon_wgs84])
    assert len(poly) == 4
    assert all(e > 0.0 and n > 0.0 for e, n in poly)


@pytest.mark.parametrize(
    ("lat", "lon", "alt"),
    [
        (91.0, 72.75, 10.0),
        (-90.1, 72.75, 10.0),
        (18.92, 181.0, 10.0),
        (18.92, -180.5, 10.0),
        (math.nan, 72.75, 10.0),
        (18.92, math.inf, 10.0),
        (18.92, 72.75, -1000.0),
    ],
)
def test_invalid_wgs84_rejected(lat: float, lon: float, alt: float) -> None:
    converter = LocalENUConverter(origin_lat_deg=18.92, origin_lon_deg=72.75, origin_alt_m=0.0)
    with pytest.raises(ValueError):
        converter.wgs84_to_enu(lat, lon, alt)


@pytest.mark.parametrize(
    ("east", "north", "up"),
    [
        (float("nan"), 0.0, 10.0),
        (0.0, float("inf"), 10.0),
        (600_000.0, 0.0, 10.0),
        (0.0, 0.0, -600.0),
    ],
)
def test_invalid_enu_rejected(east: float, north: float, up: float) -> None:
    converter = LocalENUConverter(origin_lat_deg=18.92, origin_lon_deg=72.75, origin_alt_m=0.0)
    with pytest.raises(ValueError):
        converter.enu_to_wgs84(east, north, up)
