"""Mission submission, inspection, listing, and audit history endpoints."""

from __future__ import annotations

import uuid

import anyio
from fastapi import APIRouter, Depends, Query

from aura.ai.mission_parser import ParseStatus
from aura.api.dependencies import AppContainer, get_container
from aura.api.exceptions import ResourceNotFoundError
from aura.api.schemas import (
    AuditHistoryResponse,
    MissionCreateRequest,
    MissionDetailResponse,
    MissionListResponse,
    MissionSubmitResponse,
    MissionSummary,
)
from aura.core.schemas import ExecutionState

router = APIRouter(prefix="/missions", tags=["Missions"])


@router.post("", response_model=MissionSubmitResponse)
async def submit_mission(
    payload: MissionCreateRequest,
    container: AppContainer = Depends(get_container),
) -> MissionSubmitResponse:
    """Interpret a natural-language mission, plan route/energy, and evaluate safety."""
    orchestrator = container.get_orchestrator(payload.scenario_id)
    mission_id = f"MSN-{uuid.uuid4().hex[:12].upper()}"

    wf_result = await anyio.to_thread.run_sync(
        orchestrator.start_mission_workflow,
        mission_id,
        payload.instruction,
        payload.initial_battery_pct,
    )

    parse_res = wf_result.parse_result
    parse_status = parse_res.status if parse_res is not None else ParseStatus.INVALID_MODEL_OUTPUT
    interpreted_intent = (
        wf_result.approval_packet.interpreted_intent
        if wf_result.approval_packet is not None
        else (parse_res.intent if parse_res is not None else None)
    )
    safety_report = (
        wf_result.planned_mission.safety_report
        if wf_result.planned_mission is not None
        else None
    )

    return MissionSubmitResponse(
        mission_id=mission_id,
        parse_status=parse_status,
        workflow_status=wf_result.status,
        awaiting_approval=wf_result.awaiting_approval,
        interpreted_intent=interpreted_intent,
        clarification_questions=parse_res.clarification_questions if parse_res else [],
        missing_fields=parse_res.missing_fields if parse_res else [],
        review_packet=wf_result.approval_packet,
        safety_report=safety_report,
        error_message=wf_result.error_message,
    )


@router.get("", response_model=MissionListResponse)
async def list_missions(
    limit: int = Query(default=50, ge=1, le=500),
    container: AppContainer = Depends(get_container),
) -> MissionListResponse:
    """List persisted missions ordered from most recent to oldest."""
    records = container.audit_repo.list_missions(limit=limit)
    summaries = [
        MissionSummary(
            mission_id=r.mission_id,
            vehicle_id=r.vehicle_id,
            scenario_id=r.scenario_id,
            goal_type=r.goal_type,
            safety_status=r.safety_status,
            current_phase=r.current_phase,
            operator_approved=r.operator_approved,
            approved_by=r.approved_by,
            plan_hash=r.plan_hash,
            created_at_utc=r.created_at_utc,
            updated_at_utc=r.updated_at_utc,
        )
        for r in records
    ]
    return MissionListResponse(count=len(summaries), missions=summaries)


@router.get("/{mission_id}", response_model=MissionDetailResponse)
async def get_mission_detail(
    mission_id: str,
    container: AppContainer = Depends(get_container),
) -> MissionDetailResponse:
    """Retrieve a mission's persisted plan, LangGraph review packet, and execution state."""
    record = container.audit_repo.get_mission(mission_id)
    if record is None:
        raise ResourceNotFoundError(
            f"Mission '{mission_id}' not found.", error_code="MISSION_NOT_FOUND"
        )

    orchestrator = container.get_orchestrator(record.scenario_id)
    wf_state = orchestrator.get_workflow_state(mission_id)

    sim_state = container.execution_service.get_execution_state()
    if sim_state.mission_id == mission_id:
        exec_state: ExecutionState | None = sim_state
        latest_telemetry = container.execution_service.get_live_telemetry()
    else:
        history = container.audit_repo.get_telemetry_history(mission_id)
        latest_telemetry = history[-1].snapshot if history else None
        exec_state = ExecutionState(
            mission_id=record.mission_id,
            phase=record.current_phase,
            operator_approved=record.operator_approved,
            approved_plan_hash=record.plan_hash if record.operator_approved else None,
            battery_pct=latest_telemetry.battery_pct if latest_telemetry else None,
            last_telemetry_utc=latest_telemetry.timestamp_utc if latest_telemetry else None,
            is_telemetry_stale=latest_telemetry.is_stale if latest_telemetry else False,
        )

    workflow_status = (
        "AWAITING_APPROVAL"
        if wf_state.awaiting_approval
        else (
            wf_state.status
            if wf_state.status != "UNKNOWN"
            else record.current_phase.value
        )
    )

    return MissionDetailResponse(
        mission_id=record.mission_id,
        workflow_status=workflow_status,
        awaiting_approval=wf_state.awaiting_approval,
        current_phase=record.current_phase,
        operator_approved=record.operator_approved,
        approved_by=record.approved_by,
        approved_at_utc=record.approved_at_utc,
        plan_hash=record.plan_hash,
        planned_mission=record.planned_mission,
        review_packet=wf_state.approval_packet,
        execution_state=exec_state,
        latest_telemetry=latest_telemetry,
        error_message=wf_state.error_message,
    )


@router.get("/{mission_id}/audit", response_model=AuditHistoryResponse)
async def get_mission_audit(
    mission_id: str,
    container: AppContainer = Depends(get_container),
) -> AuditHistoryResponse:
    """Retrieve chronological append-only audit events for a mission."""
    record = container.audit_repo.get_mission(mission_id)
    if record is None:
        raise ResourceNotFoundError(
            f"Mission '{mission_id}' not found.", error_code="MISSION_NOT_FOUND"
        )
    events = container.audit_repo.get_mission_events(mission_id)
    return AuditHistoryResponse(mission_id=mission_id, count=len(events), events=events)
