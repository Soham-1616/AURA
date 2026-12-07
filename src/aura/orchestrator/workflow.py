"""LangGraph mission orchestrator implementing THINK -> PLAN -> ACT -> VERIFY."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from aura.ai.mission_parser import NaturalLanguageMissionParser, ParseStatus
from aura.core.config import ScenarioConfig, VehicleProfile
from aura.core.schemas import (
    MissionIntent,
    PlannedMission,
    SafetyStatus,
    compute_plan_hash,
)
from aura.orchestrator.state import (
    ApprovalDecision,
    ApprovalReviewPacket,
    MissionWorkflowState,
    WorkflowResult,
)
from aura.planning.astar import plan_route_25d
from aura.planning.energy import estimate_flight_duration_s, estimate_segmented_energy
from aura.planning.mission_builder import assemble_waypoints, resolve_target_enu
from aura.planning.world import ScenarioWorld
from aura.safety.gate import evaluate_mission_safety
from aura.services.mission_service import MissionExecutionService
from aura.simulation.models import MissionAuthorizationError, SimulatorError
from aura.storage.audit_repo import AuditEventType


class MissionOrchestrator:
    """Stateful LangGraph workflow connecting NL parsing, planning, safety, approval, and execution."""

    def __init__(
        self,
        parser: NaturalLanguageMissionParser,
        execution_service: MissionExecutionService,
        profile: VehicleProfile,
        scenario: ScenarioConfig,
        checkpointer: BaseCheckpointSaver | None = None,
        auto_run_simulation: bool = True,
        monitor_dt_s: float = 1.0,
    ) -> None:
        self._parser = parser
        self._service = execution_service
        self._profile = profile
        self._scenario = scenario
        self._world = ScenarioWorld(scenario)
        self._checkpointer = checkpointer or MemorySaver()
        self._auto_run_simulation = auto_run_simulation
        self._monitor_dt_s = monitor_dt_s
        self._graph = self._compile_graph()

    def _compile_graph(self) -> Any:
        builder = StateGraph(MissionWorkflowState)

        builder.add_node("INTERPRET", self._node_interpret)
        builder.add_node("VALIDATE_SCHEMA", self._node_validate_schema)
        builder.add_node("PLAN_ROUTE", self._node_plan_route)
        builder.add_node("ESTIMATE_ENERGY", self._node_estimate_energy)
        builder.add_node("SAFETY_GATE", self._node_safety_gate)
        builder.add_node("HUMAN_APPROVAL", self._node_human_approval)
        builder.add_node("DISPATCH", self._node_dispatch)
        builder.add_node("MONITOR", self._node_monitor)

        builder.add_edge(START, "INTERPRET")
        builder.add_conditional_edges(
            "INTERPRET",
            self._route_after_interpret,
            {"VALIDATE_SCHEMA": "VALIDATE_SCHEMA", "END": END},
        )
        builder.add_conditional_edges(
            "VALIDATE_SCHEMA",
            self._route_after_validate,
            {"PLAN_ROUTE": "PLAN_ROUTE", "END": END},
        )
        builder.add_conditional_edges(
            "PLAN_ROUTE",
            self._route_after_plan,
            {"ESTIMATE_ENERGY": "ESTIMATE_ENERGY", "END": END},
        )
        builder.add_edge("ESTIMATE_ENERGY", "SAFETY_GATE")
        builder.add_conditional_edges(
            "SAFETY_GATE",
            self._route_after_safety,
            {"HUMAN_APPROVAL": "HUMAN_APPROVAL", "END": END},
        )
        builder.add_conditional_edges(
            "HUMAN_APPROVAL",
            self._route_after_approval,
            {"DISPATCH": "DISPATCH", "END": END},
        )
        builder.add_conditional_edges(
            "DISPATCH",
            self._route_after_dispatch,
            {"MONITOR": "MONITOR", "END": END},
        )
        builder.add_edge("MONITOR", END)

        return builder.compile(checkpointer=self._checkpointer)

    # ------------------------------------------------------------------
    # Graph Nodes (each node owns a single well-defined responsibility)
    # ------------------------------------------------------------------

    def _node_interpret(self, state: MissionWorkflowState) -> dict[str, Any]:
        """THINK: Invoke local Ollama parser (sole LLM-calling node in the graph)."""
        history = [*state.get("node_history", []), "INTERPRET"]
        parse_result = self._parser.parse(
            mission_id=state["mission_id"],
            instruction=state["user_prompt"],
            profile=self._profile,
            scenario=self._scenario,
            initial_battery_pct=state.get("initial_battery_pct", 100.0),
        )
        if parse_result.status != ParseStatus.PARSED or parse_result.intent is None:
            return {
                "status": parse_result.status.value,
                "parse_result": parse_result,
                "intent": None,
                "error_message": parse_result.error_message,
                "node_history": history,
            }
        return {
            "status": "INTERPRETED",
            "parse_result": parse_result,
            "intent": parse_result.intent,
            "error_message": None,
            "node_history": history,
        }

    def _node_validate_schema(self, state: MissionWorkflowState) -> dict[str, Any]:
        """Strictly re-validate MissionIntent and resolve target coordinates before planning."""
        history = [*state.get("node_history", []), "VALIDATE_SCHEMA"]
        raw_intent = state.get("intent")
        if raw_intent is None:
            return {
                "status": "VALIDATION_FAILED",
                "error_message": "No MissionIntent available for schema validation.",
                "node_history": history,
            }

        try:
            intent = MissionIntent.model_validate(raw_intent.model_dump())
        except ValidationError as exc:
            return {
                "status": "VALIDATION_FAILED",
                "error_message": f"MissionIntent validation error: {exc}",
                "node_history": history,
            }

        if intent.vehicle_id != self._profile.vehicle_id:
            return {
                "status": "VALIDATION_FAILED",
                "error_message": (
                    f"Vehicle ID mismatch: '{intent.vehicle_id}' != '{self._profile.vehicle_id}'"
                ),
                "node_history": history,
            }
        if intent.scenario_id != self._scenario.scenario_id:
            return {
                "status": "VALIDATION_FAILED",
                "error_message": (
                    f"Scenario ID mismatch: '{intent.scenario_id}' != '{self._scenario.scenario_id}'"
                ),
                "node_history": history,
            }

        target_enu = resolve_target_enu(intent, self._world)
        if target_enu is None:
            return {
                "status": "VALIDATION_FAILED",
                "error_message": f"Unable to resolve mission target '{intent.target_sector}'",
                "node_history": history,
            }

        return {
            "status": "SCHEMA_VALIDATED",
            "intent": intent,
            "target_enu": target_enu,
            "error_message": None,
            "node_history": history,
        }

    def _node_plan_route(self, state: MissionWorkflowState) -> dict[str, Any]:
        """PLAN: Compute collision-free 2.5D A* outbound and return routes."""
        history = [*state.get("node_history", []), "PLAN_ROUTE"]
        intent = state["intent"]
        target_enu = state["target_enu"]
        assert intent is not None and target_enu is not None

        alt_m = intent.requested_altitude_m
        grid_res_m = self._profile.navigation.grid_resolution_m
        clearance_m = self._profile.limits.obstacle_clearance_m

        outbound = plan_route_25d(
            world=self._world,
            start_enu=self._world.home_enu,
            goal_enu=target_enu,
            altitude_m=alt_m,
            grid_resolution_m=grid_res_m,
            clearance_m=clearance_m,
        )
        if not outbound.found:
            return {
                "status": "PLANNING_FAILED",
                "error_message": outbound.failure_reason or "Outbound route planning failed",
                "node_history": history,
            }

        return_to_base = intent.return_to_base or self._profile.safety.require_return_to_base
        return_pts: list[tuple[float, float]] = []
        return_dist_m = 0.0
        if return_to_base:
            inbound = plan_route_25d(
                world=self._world,
                start_enu=target_enu,
                goal_enu=self._world.home_enu,
                altitude_m=alt_m,
                grid_resolution_m=grid_res_m,
                clearance_m=clearance_m,
            )
            if not inbound.found:
                return {
                    "status": "PLANNING_FAILED",
                    "error_message": inbound.failure_reason or "Return route planning failed",
                    "node_history": history,
                }
            return_pts = inbound.waypoints_enu
            return_dist_m = inbound.total_distance_m

        waypoints = assemble_waypoints(
            intent=intent,
            outbound_pts=outbound.waypoints_enu,
            return_pts=return_pts,
            target_enu=target_enu,
            profile=self._profile,
            world=self._world,
            return_to_base=return_to_base,
        )
        total_distance_m = round(outbound.total_distance_m + return_dist_m, 4)

        return {
            "status": "ROUTE_PLANNED",
            "outbound_pts": outbound.waypoints_enu,
            "return_pts": return_pts,
            "outbound_distance_m": outbound.total_distance_m,
            "return_distance_m": return_dist_m,
            "return_to_base": return_to_base,
            "waypoints": waypoints,
            "total_distance_m": total_distance_m,
            "error_message": None,
            "node_history": history,
        }

    def _node_estimate_energy(self, state: MissionWorkflowState) -> dict[str, Any]:
        """Compute segmented UAV battery burn and estimated flight duration."""
        history = [*state.get("node_history", []), "ESTIMATE_ENERGY"]
        intent = state["intent"]
        assert intent is not None

        outbound_dist = state["outbound_distance_m"]
        return_dist = state["return_distance_m"]
        energy_report = estimate_segmented_energy(
            profile=self._profile,
            outbound_distance_m=outbound_dist,
            return_distance_m=return_dist,
            cruise_altitude_m=intent.requested_altitude_m,
            inspect_duration_s=intent.inspect_duration_s,
            initial_battery_pct=intent.initial_battery_pct,
        )
        duration_s = estimate_flight_duration_s(
            profile=self._profile,
            outbound_distance_m=outbound_dist,
            return_distance_m=return_dist,
            cruise_altitude_m=intent.requested_altitude_m,
            inspect_duration_s=intent.inspect_duration_s,
        )
        return {
            "status": "ENERGY_ESTIMATED",
            "energy_report": energy_report,
            "estimated_duration_s": duration_s,
            "node_history": history,
        }

    def _node_safety_gate(self, state: MissionWorkflowState) -> dict[str, Any]:
        """VERIFY: Run pure-Python fail-closed safety gate and persist audit record."""
        history = [*state.get("node_history", []), "SAFETY_GATE"]
        intent = state["intent"]
        waypoints = state["waypoints"]
        energy_report = state["energy_report"]
        assert intent is not None and energy_report is not None

        safety_report = evaluate_mission_safety(
            intent=intent,
            waypoints=waypoints,
            total_distance_m=state["total_distance_m"],
            energy_report=energy_report,
            profile=self._profile,
            world=self._world,
        )
        plan_hash = compute_plan_hash(
            mission_id=intent.mission_id,
            vehicle_id=self._profile.vehicle_id,
            scenario_id=self._scenario.scenario_id,
            waypoints=waypoints,
            safety_status=safety_report.status,
        )
        planned = PlannedMission(
            mission_id=intent.mission_id,
            vehicle_id=self._profile.vehicle_id,
            scenario_id=self._scenario.scenario_id,
            intent=intent,
            waypoints=waypoints,
            total_distance_m=state["total_distance_m"],
            estimated_duration_s=state["estimated_duration_s"],
            energy_report=energy_report,
            safety_report=safety_report,
            plan_hash=plan_hash,
        )
        self._service.register_planned_mission(planned, actor="langgraph_orchestrator")

        if safety_report.status != SafetyStatus.APPROVED:
            return {
                "status": "SAFETY_REJECTED",
                "safety_report": safety_report,
                "planned_mission": planned,
                "plan_hash": plan_hash,
                "error_message": "; ".join(safety_report.blocking_reasons),
                "node_history": history,
            }

        return {
            "status": "SAFETY_APPROVED",
            "safety_report": safety_report,
            "planned_mission": planned,
            "plan_hash": plan_hash,
            "error_message": None,
            "node_history": history,
        }

    def _node_human_approval(self, state: MissionWorkflowState) -> dict[str, Any]:
        """Pause workflow via LangGraph interrupt() until operator approves or rejects exact plan hash."""
        history = [*state.get("node_history", []), "HUMAN_APPROVAL"]
        planned = state["planned_mission"]
        assert planned is not None

        review_packet = ApprovalReviewPacket(
            mission_id=planned.mission_id,
            original_instruction=state["user_prompt"],
            interpreted_intent=planned.intent,
            waypoints=planned.waypoints,
            total_distance_m=planned.total_distance_m,
            estimated_duration_s=planned.estimated_duration_s,
            energy_report=planned.energy_report,
            safety_report=planned.safety_report,
            plan_hash=planned.plan_hash,
        )

        raw_decision = interrupt(review_packet.model_dump(mode="json"))

        try:
            decision = ApprovalDecision.model_validate(raw_decision)
        except ValidationError as exc:
            reason = f"Invalid operator approval payload: {exc}"
            self._service.reject_mission(planned.mission_id, "system", reason)
            return {
                "status": "APPROVAL_INVALID",
                "approval_decision": raw_decision if isinstance(raw_decision, dict) else None,
                "error_message": reason,
                "node_history": history,
            }

        if not decision.approved:
            reason = decision.reason or "Rejected by operator"
            self._service.reject_mission(planned.mission_id, decision.operator_id, reason)
            return {
                "status": "REJECTED_BY_OPERATOR",
                "approval_decision": decision.model_dump(),
                "error_message": reason,
                "node_history": history,
            }

        if decision.plan_hash != planned.plan_hash:
            reason = (
                f"Approval rejected: plan_hash mismatch "
                f"(received '{decision.plan_hash}', expected '{planned.plan_hash}')"
            )
            self._service.reject_mission(planned.mission_id, decision.operator_id, reason)
            return {
                "status": "APPROVAL_HASH_MISMATCH",
                "approval_decision": decision.model_dump(),
                "error_message": reason,
                "node_history": history,
            }

        self._service.approve_mission(
            mission_id=planned.mission_id,
            plan_hash=decision.plan_hash,
            operator_id=decision.operator_id,
        )
        return {
            "status": "APPROVED",
            "approval_decision": decision.model_dump(),
            "error_message": None,
            "node_history": history,
        }

    def _node_dispatch(self, state: MissionWorkflowState) -> dict[str, Any]:
        """ACT: Dispatch approved mission via MissionExecutionService."""
        history = [*state.get("node_history", []), "DISPATCH"]
        planned = state.get("planned_mission")
        if planned is None or state.get("status") != "APPROVED":
            return {
                "status": "DISPATCH_BLOCKED",
                "error_message": "Cannot dispatch mission without explicit approval.",
                "node_history": history,
            }

        try:
            exec_state = self._service.start_mission(planned.mission_id)
        except (MissionAuthorizationError, SimulatorError) as exc:
            return {
                "status": "DISPATCH_FAILED",
                "error_message": str(exc),
                "node_history": history,
            }

        return {
            "status": "DISPATCHED",
            "execution_state": exec_state,
            "telemetry_snapshot": self._service.get_live_telemetry(),
            "error_message": None,
            "node_history": history,
        }

    def _node_monitor(self, state: MissionWorkflowState) -> dict[str, Any]:
        """Monitor virtual simulator execution and capture final state & telemetry."""
        history = [*state.get("node_history", []), "MONITOR"]
        mission_id = state["mission_id"]

        try:
            if self._auto_run_simulation:
                exec_state = self._service.run_mission_to_completion(
                    mission_id, dt_s=self._monitor_dt_s
                )
            else:
                exec_state = self._service.get_execution_state()
            telemetry = self._service.get_live_telemetry()
        except SimulatorError as exc:
            return {
                "status": "MONITOR_FAILED",
                "error_message": str(exc),
                "node_history": history,
            }

        return {
            "status": exec_state.phase.value,
            "execution_state": exec_state,
            "telemetry_snapshot": telemetry,
            "error_message": exec_state.error_message,
            "node_history": history,
        }

    # ------------------------------------------------------------------
    # Conditional Routing Edges
    # ------------------------------------------------------------------

    def _route_after_interpret(self, state: MissionWorkflowState) -> str:
        return "VALIDATE_SCHEMA" if state.get("status") == "INTERPRETED" else "END"

    def _route_after_validate(self, state: MissionWorkflowState) -> str:
        return "PLAN_ROUTE" if state.get("status") == "SCHEMA_VALIDATED" else "END"

    def _route_after_plan(self, state: MissionWorkflowState) -> str:
        return "ESTIMATE_ENERGY" if state.get("status") == "ROUTE_PLANNED" else "END"

    def _route_after_safety(self, state: MissionWorkflowState) -> str:
        return "HUMAN_APPROVAL" if state.get("status") == "SAFETY_APPROVED" else "END"

    def _route_after_approval(self, state: MissionWorkflowState) -> str:
        return "DISPATCH" if state.get("status") == "APPROVED" else "END"

    def _route_after_dispatch(self, state: MissionWorkflowState) -> str:
        return "MONITOR" if state.get("status") == "DISPATCHED" else "END"

    # ------------------------------------------------------------------
    # Public Orchestration API (UI-Independent)
    # ------------------------------------------------------------------

    def start_mission_workflow(
        self,
        mission_id: str,
        instruction: str,
        initial_battery_pct: float = 100.0,
    ) -> WorkflowResult:
        """Start mission orchestration from natural language; pauses at HUMAN_APPROVAL if safe."""
        config = {"configurable": {"thread_id": mission_id}}
        initial_state: MissionWorkflowState = {
            "mission_id": mission_id,
            "user_prompt": instruction,
            "initial_battery_pct": initial_battery_pct,
            "node_history": [],
        }
        raw_output = self._graph.invoke(initial_state, config)
        return self._to_workflow_result(mission_id, raw_output)

    def submit_approval_decision(
        self,
        mission_id: str,
        approved: bool,
        operator_id: str,
        plan_hash: str,
        reason: str = "",
    ) -> WorkflowResult:
        """Resume an interrupted workflow with an explicit operator approval or rejection."""
        config = {"configurable": {"thread_id": mission_id}}
        decision = ApprovalDecision(
            approved=approved,
            operator_id=operator_id,
            plan_hash=plan_hash,
            reason=reason,
        )
        raw_output = self._graph.invoke(Command(resume=decision.model_dump()), config)
        return self._to_workflow_result(mission_id, raw_output)

    def get_workflow_state(self, mission_id: str) -> WorkflowResult:
        """Inspect persisted LangGraph checkpoint state for a mission thread."""
        config = {"configurable": {"thread_id": mission_id}}
        snapshot = self._graph.get_state(config)
        values = snapshot.values or {}
        interrupts = [
            intr.value
            for task in (snapshot.tasks or ())
            for intr in (getattr(task, "interrupts", ()) or ())
        ]
        packet = (
            ApprovalReviewPacket.model_validate(interrupts[0])
            if interrupts
            else None
        )
        return WorkflowResult(
            mission_id=mission_id,
            status="AWAITING_APPROVAL" if packet else values.get("status", "UNKNOWN"),
            awaiting_approval=packet is not None,
            approval_packet=packet,
            parse_result=values.get("parse_result"),
            planned_mission=values.get("planned_mission"),
            execution_state=values.get("execution_state"),
            telemetry_snapshot=values.get("telemetry_snapshot"),
            error_message=values.get("error_message"),
            node_history=values.get("node_history", []),
        )

    def _to_workflow_result(
        self, mission_id: str, raw_output: dict[str, Any]
    ) -> WorkflowResult:
        interrupts = raw_output.get("__interrupt__") or ()
        if interrupts:
            packet = ApprovalReviewPacket.model_validate(interrupts[0].value)
            self._service.record_audit_event(
                mission_id=mission_id,
                event_type=AuditEventType.SAFETY_EVALUATED,
                actor="langgraph_orchestrator",
                phase=None,
                payload={
                    "awaiting_human_approval": True,
                    "plan_hash": packet.plan_hash,
                },
            )
            return WorkflowResult(
                mission_id=mission_id,
                status="AWAITING_APPROVAL",
                awaiting_approval=True,
                approval_packet=packet,
                parse_result=raw_output.get("parse_result"),
                planned_mission=raw_output.get("planned_mission"),
                execution_state=raw_output.get("execution_state"),
                telemetry_snapshot=raw_output.get("telemetry_snapshot"),
                error_message=raw_output.get("error_message"),
                node_history=[*raw_output.get("node_history", []), "HUMAN_APPROVAL"],
            )

        return WorkflowResult(
            mission_id=mission_id,
            status=raw_output.get("status", "UNKNOWN"),
            awaiting_approval=False,
            approval_packet=None,
            parse_result=raw_output.get("parse_result"),
            planned_mission=raw_output.get("planned_mission"),
            execution_state=raw_output.get("execution_state"),
            telemetry_snapshot=raw_output.get("telemetry_snapshot"),
            error_message=raw_output.get("error_message"),
            node_history=raw_output.get("node_history", []),
        )
