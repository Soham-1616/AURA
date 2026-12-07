"""Segmented UAV energy estimation and flight duration modeling."""

from __future__ import annotations

import math

from aura.core.config import VehicleProfile
from aura.core.schemas import EnergyReport


def _validate_non_negative_finite(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number (got {value})")


def estimate_segmented_energy(
    profile: VehicleProfile,
    outbound_distance_m: float,
    return_distance_m: float,
    cruise_altitude_m: float,
    inspect_duration_s: float,
    initial_battery_pct: float = 100.0,
) -> EnergyReport:
    """Compute a segmented battery consumption report from configurable profile rates."""
    _validate_non_negative_finite(outbound_distance_m, "outbound_distance_m")
    _validate_non_negative_finite(return_distance_m, "return_distance_m")
    _validate_non_negative_finite(cruise_altitude_m, "cruise_altitude_m")
    _validate_non_negative_finite(inspect_duration_s, "inspect_duration_s")
    _validate_non_negative_finite(initial_battery_pct, "initial_battery_pct")
    if initial_battery_pct > 100.0:
        raise ValueError(f"initial_battery_pct cannot exceed 100.0 (got {initial_battery_pct})")

    em = profile.energy_model
    min_reserve_pct = profile.limits.min_battery_reserve_pct

    takeoff_pct = em.takeoff_base_pct
    climb_pct = (cruise_altitude_m / 100.0) * em.climb_pct_per_100m
    outbound_cruise_pct = (outbound_distance_m / 1000.0) * em.cruise_pct_per_km
    inspect_hover_pct = (inspect_duration_s / 60.0) * em.hover_inspect_pct_per_min
    return_cruise_pct = (return_distance_m / 1000.0) * em.cruise_pct_per_km
    descent_pct = (cruise_altitude_m / 100.0) * em.descent_pct_per_100m
    landing_pct = em.landing_base_pct

    total_required_pct = round(
        takeoff_pct
        + climb_pct
        + outbound_cruise_pct
        + inspect_hover_pct
        + return_cruise_pct
        + descent_pct
        + landing_pct,
        4,
    )
    estimated_remaining_pct = round(initial_battery_pct - total_required_pct, 4)
    is_feasible = estimated_remaining_pct >= min_reserve_pct

    return EnergyReport(
        takeoff_pct=round(takeoff_pct, 4),
        climb_pct=round(climb_pct, 4),
        outbound_cruise_pct=round(outbound_cruise_pct, 4),
        inspect_hover_pct=round(inspect_hover_pct, 4),
        return_cruise_pct=round(return_cruise_pct, 4),
        descent_pct=round(descent_pct, 4),
        landing_pct=round(landing_pct, 4),
        total_required_pct=total_required_pct,
        initial_battery_pct=initial_battery_pct,
        estimated_remaining_pct=estimated_remaining_pct,
        min_reserve_pct=min_reserve_pct,
        is_feasible=is_feasible,
        assumptions={
            "takeoff_base_pct": em.takeoff_base_pct,
            "climb_pct_per_100m": em.climb_pct_per_100m,
            "cruise_pct_per_km": em.cruise_pct_per_km,
            "hover_inspect_pct_per_min": em.hover_inspect_pct_per_min,
            "descent_pct_per_100m": em.descent_pct_per_100m,
            "landing_base_pct": em.landing_base_pct,
            "min_battery_reserve_pct": min_reserve_pct,
        },
    )


def estimate_flight_duration_s(
    profile: VehicleProfile,
    outbound_distance_m: float,
    return_distance_m: float,
    cruise_altitude_m: float,
    inspect_duration_s: float,
) -> float:
    """Estimate total mission flight duration in seconds from profile kinematics."""
    _validate_non_negative_finite(outbound_distance_m, "outbound_distance_m")
    _validate_non_negative_finite(return_distance_m, "return_distance_m")
    _validate_non_negative_finite(cruise_altitude_m, "cruise_altitude_m")
    _validate_non_negative_finite(inspect_duration_s, "inspect_duration_s")

    kin = profile.kinematics
    climb_s = cruise_altitude_m / kin.climb_rate_mps
    cruise_s = (outbound_distance_m + return_distance_m) / kin.cruise_speed_mps
    descent_s = cruise_altitude_m / kin.descent_rate_mps
    return round(climb_s + cruise_s + inspect_duration_s + descent_s, 2)
