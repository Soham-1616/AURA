"""Typed loaders for YAML vehicle profiles and JSON scenario world definitions."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from pydantic import Field, model_validator

from aura.core.schemas import MissionAction, StrictBaseModel


class VehicleLimits(StrictBaseModel):
    max_altitude_m: float = Field(..., gt=0.0)
    min_altitude_m: float = Field(..., ge=0.0)
    max_range_m: float = Field(..., gt=0.0)
    min_battery_reserve_pct: float = Field(..., ge=0.0, lt=100.0)
    obstacle_clearance_m: float = Field(..., ge=0.0)

    @model_validator(mode="after")
    def validate_altitude_bounds(self) -> VehicleLimits:
        if self.min_altitude_m >= self.max_altitude_m:
            raise ValueError("min_altitude_m must be strictly less than max_altitude_m")
        return self


class VehicleKinematics(StrictBaseModel):
    cruise_speed_mps: float = Field(..., gt=0.0)
    climb_rate_mps: float = Field(..., gt=0.0)
    descent_rate_mps: float = Field(..., gt=0.0)


class VehicleEnergyModel(StrictBaseModel):
    takeoff_base_pct: float = Field(..., ge=0.0)
    climb_pct_per_100m: float = Field(..., ge=0.0)
    cruise_pct_per_km: float = Field(..., ge=0.0)
    hover_inspect_pct_per_min: float = Field(..., ge=0.0)
    descent_pct_per_100m: float = Field(..., ge=0.0)
    landing_base_pct: float = Field(..., ge=0.0)


class VehicleNavigation(StrictBaseModel):
    coordinate_frame: str = Field(..., min_length=2)
    grid_resolution_m: float = Field(..., gt=0.0)
    allowed_actions: list[MissionAction] = Field(..., min_length=1)


class VehicleSafetyConfig(StrictBaseModel):
    require_operator_approval: bool = True
    require_return_to_base: bool = True


class VehicleProfile(StrictBaseModel):
    """Typed vehicle configuration loaded from YAML."""

    vehicle_id: str = Field(..., min_length=2)
    vehicle_type: str = Field(..., min_length=2)
    description: str = ""
    navigation_dimension: int = Field(..., ge=2, le=3)
    pathfinding_mode: str = Field(default="2.5d")
    limits: VehicleLimits
    kinematics: VehicleKinematics
    energy_model: VehicleEnergyModel
    navigation: VehicleNavigation
    safety: VehicleSafetyConfig


class GeoPoint(StrictBaseModel):
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    alt_m: float = Field(default=0.0, ge=-500.0, le=20000.0)


class HomeBase(GeoPoint):
    name: str = Field(..., min_length=1)


class BoundariesEnu(StrictBaseModel):
    min_east_m: float
    max_east_m: float
    min_north_m: float
    max_north_m: float

    @model_validator(mode="after")
    def validate_bounds(self) -> BoundariesEnu:
        if self.min_east_m >= self.max_east_m:
            raise ValueError("min_east_m must be less than max_east_m")
        if self.min_north_m >= self.max_north_m:
            raise ValueError("min_north_m must be less than max_north_m")
        return self


class AltitudeRestrictions(StrictBaseModel):
    min_altitude_m: float = Field(..., ge=0.0)
    max_altitude_m: float = Field(..., gt=0.0)

    @model_validator(mode="after")
    def validate_bounds(self) -> AltitudeRestrictions:
        if self.min_altitude_m >= self.max_altitude_m:
            raise ValueError("min_altitude_m must be less than max_altitude_m")
        return self


class NamedSector(StrictBaseModel):
    description: str = ""
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    recommended_alt_m: float = Field(..., gt=0.0)
    default_inspect_duration_s: float = Field(default=30.0, ge=0.0)


class PolygonVertex(StrictBaseModel):
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)


class NoGoZone(StrictBaseModel):
    zone_id: str = Field(..., min_length=1)
    description: str = ""
    min_altitude_m: float = Field(..., ge=0.0)
    max_altitude_m: float = Field(..., gt=0.0)
    polygon_wgs84: list[PolygonVertex] = Field(..., min_length=3)

    @model_validator(mode="after")
    def validate_altitude_range(self) -> NoGoZone:
        if self.min_altitude_m >= self.max_altitude_m:
            raise ValueError(f"No-go zone {self.zone_id}: min_altitude_m must be < max_altitude_m")
        return self


class ScenarioConfig(StrictBaseModel):
    """Typed simulation scenario world loaded from JSON."""

    scenario_id: str = Field(..., min_length=2)
    name: str
    description: str = ""
    is_simulated: bool = True
    origin: GeoPoint
    home_base: HomeBase
    boundaries_enu: BoundariesEnu
    altitude_restrictions: AltitudeRestrictions
    named_sectors: dict[str, NamedSector] = Field(default_factory=dict)
    no_go_zones: list[NoGoZone] = Field(default_factory=list)


def load_vehicle_profile(path: str | Path) -> VehicleProfile:
    """Load and strictly validate a YAML vehicle profile."""
    file_path = Path(path)
    raw = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Vehicle profile {file_path} must deserialize to a mapping")
    return VehicleProfile.model_validate(raw)


def load_scenario(path: str | Path) -> ScenarioConfig:
    """Load and strictly validate a JSON scenario configuration."""
    file_path = Path(path)
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    return ScenarioConfig.model_validate(raw)
