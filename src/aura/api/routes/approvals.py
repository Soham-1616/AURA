"""Operator approval and rejection endpoints bound to SHA-256 plan hashes."""

from __future__ import annotations

import anyio
from fastapi import APIRouter, Depends

from aura.api.dependencies import AppContainer, get_container
from aura.api.exceptions import (
    AuthorizationDeniedError,
    ResourceNotFoundError,
    StateConflictError,
)
from aura.api.schemas import (
    MissionActionResponse,
    MissionApprovalRequest,
    MissionRejectionRequest,
)
from aura.core.schemas import ExecutionPhase, SafetyStatus
from aura.storage.audit_repo import AuditEventType

router = APIRouter(prefix="/missions/{mission_id}", tags=["Approvals"])


@router.post("/approve", response_model=MissionActionResponse)
async def approve_mission(
    mission_id: str,
    payload: MissionApprovalRequest,
    container: AppContainer = Depends(get_container),
) -> MissionActionResponse:
    """Explicitly approve a safety-validated mission and start background simulation."""
    record = container.audit_repo.get_mission(mission_id)
    if record is None:
        raise ResourceNotFoundError(
            f"Mission '{mission_id}' not found.", error_code="MISSION_NOT_FOUND"
        )

    if not payload.approved:
        raise StateConflictError(
            "POST /approve requires approved=true; use POST /reject to reject a mission."
        )

    if record.safety_status != SafetyStatus.APPROVED:
        raise AuthorizationDeniedError(
            f"Mission '{mission_id}' was rejected by the deterministic safety gate and cannot be approved."
        )

    if record.current_phase != ExecutionPhase.PENDING_APPROVAL:
        raise StateConflictError(
            f"Mission '{mission_id}' cannot be approved in phase {record.current_phase.value}."
        )

    orchestrator = container.get_orchestrator(record.scenario_id)
    wf_state = orchestrator.get_workflow_state(mission_id)
    if not wf_state.awaiting_approval:
        raise StateConflictError(
            f"Mission '{mission_id}' is not paused at the human approval checkpoint."
        )

    if payload.plan_hash != record.plan_hash:
        container.execution_service.record_audit_event(
            mission_id=mission_id,
            event_type=AuditEventType.EXECUTION_FAILED,
            actor=f"operator:{payload.operator_id}",
            phase=record.current_phase,
            payload={
                "reason": "Plan hash mismatch on approval request",
                "provided_plan_hash": payload.plan_hash,
                "expected_plan_hash": record.plan_hash,
            },
        )
        raise AuthorizationDeniedError(
            "Approval rejected: plan_hash does not match the validated mission plan.",
            error_code="PLAN_HASH_MISMATCH",
        )

    await container.ensure_simulator_ready_for_new_mission()

    async with container.background_runner.sim_lock:
        wf_result = await anyio.to_thread.run_sync(
            orchestrator.submit_approval_decision,
            mission_id,
            True,
            payload.operator_id,
            payload.plan_hash,
            payload.reason,
        )

    if (
        wf_result.execution_state is None
        or wf_result.execution_state.phase != ExecutionPhase.RUNNING
    ):
        raise StateConflictError(
            wf_result.error_message
            or f"Failed to dispatch approved mission '{mission_id}' (status={wf_result.status})."
        )

    await container.background_runner.start(mission_id)

    return MissionActionResponse(
        mission_id=mission_id,
        workflow_status=wf_result.status,
        execution_state=wf_result.execution_state,
        telemetry=container.execution_service.get_live_telemetry(),
        message=f"Mission '{mission_id}' approved by '{payload.operator_id}' and dispatched.",
    )


@router.post("/reject", response_model=MissionActionResponse)
async def reject_mission(
    mission_id: str,
    payload: MissionRejectionRequest,
    container: AppContainer = Depends(get_container),
) -> MissionActionResponse:
    """Explicitly reject a pending mission and record the rejection in SQLite."""
    record = container.audit_repo.get_mission(mission_id)
    if record is None:
        raise ResourceNotFoundError(
            f"Mission '{mission_id}' not found.", error_code="MISSION_NOT_FOUND"
        )

    if record.current_phase != ExecutionPhase.PENDING_APPROVAL:
        raise StateConflictError(
            f"Mission '{mission_id}' cannot be rejected from phase {record.current_phase.value}."
        )

    orchestrator = container.get_orchestrator(record.scenario_id)
    wf_state = orchestrator.get_workflow_state(mission_id)
    if wf_state.awaiting_approval:
        wf_result = await anyio.to_thread.run_sync(
            orchestrator.submit_approval_decision,
            mission_id,
            False,
            payload.operator_id,
            record.plan_hash,
            payload.reason,
        )
        workflow_status = wf_result.status
    else:
        container.execution_service.reject_mission(
            mission_id=mission_id,
            operator_id=payload.operator_id,
            reason=payload.reason,
        )
        workflow_status = "REJECTED_BY_OPERATOR"

    return MissionActionResponse(
        mission_id=mission_id,
        workflow_status=workflow_status,
        execution_state=None,
        telemetry=None,
        message=f"Mission '{mission_id}' rejected by '{payload.operator_id}': {payload.reason}",
    )
