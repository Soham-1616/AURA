"""Telemetry retrieval and authorized execution-control endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from aura.api.dependencies import AppContainer, get_container
from aura.api.exceptions import ResourceNotFoundError, StateConflictError
from aura.api.schemas import (
    MissionActionResponse,
    MissionControlRequest,
    TelemetryHistoryResponse,
    TelemetryResponse,
)

router = APIRouter(prefix="/missions/{mission_id}", tags=["Telemetry & Controls"])


def _require_mission_exists(container: AppContainer, mission_id: str) -> None:
    if container.audit_repo.get_mission(mission_id) is None:
        raise ResourceNotFoundError(
            f"Mission '{mission_id}' not found.", error_code="MISSION_NOT_FOUND"
        )


def _require_active_simulator_mission(container: AppContainer, mission_id: str) -> None:
    _require_mission_exists(container, mission_id)
    sim_state = container.execution_service.get_execution_state()
    if sim_state.mission_id != mission_id:
        raise StateConflictError(
            f"Mission '{mission_id}' is not the currently loaded simulator mission (active: '{sim_state.mission_id}')."
        )


@router.get("/telemetry", response_model=TelemetryResponse)
async def get_latest_telemetry(
    mission_id: str,
    container: AppContainer = Depends(get_container),
) -> TelemetryResponse:
    """Return latest simulated telemetry for an active or previously executed mission."""
    _require_mission_exists(container, mission_id)
    sim_state = container.execution_service.get_execution_state()
    if sim_state.mission_id == mission_id:
        return TelemetryResponse(
            mission_id=mission_id,
            is_simulated=True,
            telemetry=container.execution_service.get_live_telemetry(),
        )

    history = container.audit_repo.get_telemetry_history(mission_id)
    if not history:
        raise StateConflictError(
            f"No telemetry recorded yet for mission '{mission_id}'."
        )
    return TelemetryResponse(
        mission_id=mission_id,
        is_simulated=True,
        telemetry=history[-1].snapshot,
    )


@router.get("/telemetry/history", response_model=TelemetryHistoryResponse)
async def get_telemetry_history(
    mission_id: str,
    container: AppContainer = Depends(get_container),
) -> TelemetryHistoryResponse:
    """Return chronological simulated telemetry snapshots persisted in SQLite."""
    _require_mission_exists(container, mission_id)
    snapshots = container.execution_service.get_telemetry_history(mission_id)
    return TelemetryHistoryResponse(
        mission_id=mission_id,
        is_simulated=True,
        count=len(snapshots),
        snapshots=snapshots,
    )


@router.post("/pause", response_model=MissionActionResponse)
async def pause_mission(
    mission_id: str,
    payload: MissionControlRequest | None = None,
    container: AppContainer = Depends(get_container),
) -> MissionActionResponse:
    """Pause an actively running simulated mission."""
    ctrl = payload or MissionControlRequest()
    async with container.background_runner.sim_lock:
        _require_active_simulator_mission(container, mission_id)
        exec_state = container.execution_service.pause_mission(
            mission_id=mission_id,
            operator_id=ctrl.operator_id,
        )
        telemetry = container.execution_service.get_live_telemetry()
    return MissionActionResponse(
        mission_id=mission_id,
        workflow_status=exec_state.phase.value,
        execution_state=exec_state,
        telemetry=telemetry,
        message=f"Mission '{mission_id}' paused.",
    )


@router.post("/resume", response_model=MissionActionResponse)
async def resume_mission(
    mission_id: str,
    payload: MissionControlRequest | None = None,
    container: AppContainer = Depends(get_container),
) -> MissionActionResponse:
    """Resume a paused simulated mission."""
    ctrl = payload or MissionControlRequest()
    async with container.background_runner.sim_lock:
        _require_active_simulator_mission(container, mission_id)
        exec_state = container.execution_service.resume_mission(
            mission_id=mission_id,
            operator_id=ctrl.operator_id,
        )
        telemetry = container.execution_service.get_live_telemetry()
    if not container.background_runner.is_running():
        await container.background_runner.start(mission_id)
    return MissionActionResponse(
        mission_id=mission_id,
        workflow_status=exec_state.phase.value,
        execution_state=exec_state,
        telemetry=telemetry,
        message=f"Mission '{mission_id}' resumed.",
    )


@router.post("/stop", response_model=MissionActionResponse)
async def stop_mission(
    mission_id: str,
    payload: MissionControlRequest | None = None,
    container: AppContainer = Depends(get_container),
) -> MissionActionResponse:
    """Gracefully stop an active or paused simulated mission."""
    ctrl = payload or MissionControlRequest()
    _require_active_simulator_mission(container, mission_id)
    exec_state = await container.background_runner.stop_mission(
        mission_id=mission_id,
        reason=ctrl.reason or "Operator stop requested",
        operator_id=ctrl.operator_id,
    )
    telemetry = container.execution_service.get_live_telemetry()
    return MissionActionResponse(
        mission_id=mission_id,
        workflow_status=exec_state.phase.value,
        execution_state=exec_state,
        telemetry=telemetry,
        message=f"Mission '{mission_id}' stopped.",
    )


@router.post("/emergency-stop", response_model=MissionActionResponse)
async def emergency_stop_mission(
    mission_id: str,
    payload: MissionControlRequest | None = None,
    container: AppContainer = Depends(get_container),
) -> MissionActionResponse:
    """Immediately halt vehicle execution and cancel background simulation."""
    ctrl = payload or MissionControlRequest()
    _require_active_simulator_mission(container, mission_id)
    exec_state = await container.background_runner.emergency_stop(
        mission_id=mission_id,
        reason=ctrl.reason or "Emergency stop triggered",
        operator_id=ctrl.operator_id,
    )
    telemetry = container.execution_service.get_live_telemetry()
    return MissionActionResponse(
        mission_id=mission_id,
        workflow_status=exec_state.phase.value,
        execution_state=exec_state,
        telemetry=telemetry,
        message=f"Emergency stop executed for mission '{mission_id}'.",
    )
