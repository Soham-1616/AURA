"""Health check and scenario metadata endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from aura.api.dependencies import AppContainer, get_container
from aura.api.schemas import (
    HealthResponse,
    NoGoZoneDTO,
    ScenarioListResponse,
    ScenarioMetadataResponse,
    ScenarioSectorDTO,
)
from aura.core.coordinates import LocalENUConverter
from aura.storage.database import AuditRepositoryError

router = APIRouter(tags=["Health & Scenarios"])


@router.get("/health", response_model=HealthResponse)
async def get_health(
    container: AppContainer = Depends(get_container),
) -> HealthResponse:
    """Report backend, SQLite, simulator, and local Ollama daemon availability."""
    try:
        container.audit_repo.get_schema_version()
        db_status = "ok"
    except AuditRepositoryError:
        db_status = "error"

    sim_phase = container.execution_service.get_execution_state().phase.value
    ollama_ok, ollama_models = await container.probe_ollama_health()
    ollama_status = "available" if ollama_ok else "unavailable"
    overall = "ok" if (db_status == "ok" and ollama_ok) else "degraded"

    return HealthResponse(
        status=overall,
        backend_status="ok",
        database_status=db_status,
        simulator_status=sim_phase,
        ollama_status=ollama_status,
        ollama_models=ollama_models,
        api_env=container.settings.api_env,
        version=container.settings.api_version,
    )


@router.get("/scenarios", response_model=ScenarioListResponse)
async def list_scenarios(
    container: AppContainer = Depends(get_container),
) -> ScenarioListResponse:
    """Return available simulated scenarios with ENU-projected sectors and no-go zones."""
    items: list[ScenarioMetadataResponse] = []
    for scenario in container.scenarios.values():
        converter = LocalENUConverter.from_scenario(scenario)
        home_e, home_n, _ = converter.wgs84_to_enu(
            scenario.home_base.lat,
            scenario.home_base.lon,
            scenario.origin.alt_m,
        )
        sectors: list[ScenarioSectorDTO] = []
        for sector_id, sec in scenario.named_sectors.items():
            se, sn, _ = converter.wgs84_to_enu(sec.lat, sec.lon, scenario.origin.alt_m)
            sectors.append(
                ScenarioSectorDTO(
                    sector_id=sector_id,
                    description=sec.description,
                    lat_deg=sec.lat,
                    lon_deg=sec.lon,
                    east_m=round(se, 4),
                    north_m=round(sn, 4),
                    recommended_alt_m=sec.recommended_alt_m,
                    default_inspect_duration_s=sec.default_inspect_duration_s,
                )
            )
        zones: list[NoGoZoneDTO] = []
        for zone in scenario.no_go_zones:
            poly_enu = converter.polygon_wgs84_to_enu(
                [(v.lat, v.lon) for v in zone.polygon_wgs84]
            )
            zones.append(
                NoGoZoneDTO(
                    zone_id=zone.zone_id,
                    description=zone.description,
                    min_altitude_m=zone.min_altitude_m,
                    max_altitude_m=zone.max_altitude_m,
                    polygon_enu=[(round(e, 4), round(n, 4)) for e, n in poly_enu],
                )
            )
        items.append(
            ScenarioMetadataResponse(
                scenario_id=scenario.scenario_id,
                name=scenario.name,
                description=scenario.description,
                is_simulated=scenario.is_simulated,
                home_base_enu=(round(home_e, 4), round(home_n, 4)),
                boundaries_enu=scenario.boundaries_enu,
                altitude_restrictions=scenario.altitude_restrictions,
                sectors=sectors,
                no_go_zones=zones,
            )
        )
    return ScenarioListResponse(count=len(items), scenarios=items)
