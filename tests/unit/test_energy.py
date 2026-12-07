"""Unit tests for segmented UAV energy estimation."""

from __future__ import annotations

from pathlib import Path

import pytest

from aura.core.config import load_vehicle_profile
from aura.planning.energy import estimate_flight_duration_s, estimate_segmented_energy

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_nominal_mission_energy_breakdown() -> None:
    profile = load_vehicle_profile(REPO_ROOT / "configs" / "vehicles" / "uav_drone.yaml")
    report = estimate_segmented_energy(
        profile=profile,
        outbound_distance_m=1500.0,
        return_distance_m=1500.0,
        cruise_altitude_m=50.0,
        inspect_duration_s=30.0,
        initial_battery_pct=100.0,
    )

    assert report.takeoff_pct == pytest.approx(1.5)
    assert report.climb_pct == pytest.approx(1.25)
    assert report.outbound_cruise_pct == pytest.approx(5.25)
    assert report.inspect_hover_pct == pytest.approx(2.0)
    assert report.return_cruise_pct == pytest.approx(5.25)
    assert report.descent_pct == pytest.approx(0.5)
    assert report.landing_pct == pytest.approx(0.5)
    assert report.total_required_pct == pytest.approx(16.25)
    assert report.estimated_remaining_pct == pytest.approx(83.75)
    assert report.is_feasible is True


def test_insufficient_battery_marks_infeasible() -> None:
    profile = load_vehicle_profile(REPO_ROOT / "configs" / "vehicles" / "uav_drone.yaml")
    # Required is 16.25%, reserve is 25% -> starting at 40% leaves 23.75% < 25%
    report = estimate_segmented_energy(
        profile=profile,
        outbound_distance_m=1500.0,
        return_distance_m=1500.0,
        cruise_altitude_m=50.0,
        inspect_duration_s=30.0,
        initial_battery_pct=40.0,
    )
    assert report.estimated_remaining_pct == pytest.approx(23.75)
    assert report.is_feasible is False


def test_boundary_exact_reserve_is_feasible() -> None:
    profile = load_vehicle_profile(REPO_ROOT / "configs" / "vehicles" / "uav_drone.yaml")
    # Required is 16.25%, reserve is 25% -> exact boundary is 41.25%
    report = estimate_segmented_energy(
        profile=profile,
        outbound_distance_m=1500.0,
        return_distance_m=1500.0,
        cruise_altitude_m=50.0,
        inspect_duration_s=30.0,
        initial_battery_pct=41.25,
    )
    assert report.estimated_remaining_pct == pytest.approx(25.0)
    assert report.is_feasible is True


def test_energy_and_duration_invalid_inputs() -> None:
    profile = load_vehicle_profile(REPO_ROOT / "configs" / "vehicles" / "uav_drone.yaml")
    with pytest.raises(ValueError):
        estimate_segmented_energy(profile, -10.0, 100.0, 50.0, 30.0, 100.0)
    with pytest.raises(ValueError):
        estimate_segmented_energy(profile, 100.0, 100.0, 50.0, 30.0, 105.0)
    with pytest.raises(ValueError):
        estimate_flight_duration_s(profile, 100.0, 100.0, float("nan"), 30.0)


def test_flight_duration_calculation() -> None:
    profile = load_vehicle_profile(REPO_ROOT / "configs" / "vehicles" / "uav_drone.yaml")
    # 50m / 3 mps + (1500+1500)/10 mps + 30s + 50m / 2 mps = 16.67 + 300 + 30 + 25 = 371.67
    duration = estimate_flight_duration_s(profile, 1500.0, 1500.0, 50.0, 30.0)
    assert duration == pytest.approx(371.67, abs=0.05)
