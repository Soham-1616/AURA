"""Service layer binding mission approval, simulator execution, and SQLite auditing."""

from __future__ import annotations

from aura.core.schemas import (
    ExecutionPhase,
    ExecutionState,
    PlannedMission,
    SafetyStatus,
    compute_plan_hash,
)
from aura.simulation.base import BaseSimulatorAdapter
from aura.simulation.models import (
    MissionAuthorizationError,
    SimulatorError,
    SimulatorStateError,
    TelemetrySnapshot,
)
from aura.storage.audit_repo import (
    AuditEventRecord,
    AuditEventType,
    MissionRecord,
    SQLiteAuditRepository,
    TelemetryHistoryRecord,
)


class MissionExecutionService:
    """Coordinates authorized mission execution and append-only audit persistence."""

    def __init__(
        self,
        audit_repo: SQLiteAuditRepository,
        simulator: BaseSimulatorAdapter,
    ) -> None:
        self._repo = audit_repo
        self._sim = simulator

    def initialize_simulator(self) -> ExecutionState:
        """Initialize the configured simulator adapter."""
        return self._sim.initialize()

    def register_planned_mission(
        self, planned: PlannedMission, actor: str = "planner"
    ) -> MissionRecord:
        """Persist a planned mission and its safety validation verdict."""
        return self._repo.create_mission(planned, actor=actor)

    def approve_mission(
        self, mission_id: str, plan_hash: str, operator_id: str
    ) -> MissionRecord:
        """Record explicit operator approval bound to the SHA-256 plan hash."""
        return self._repo.record_approval(
            mission_id=mission_id, plan_hash=plan_hash, operator_id=operator_id
        )

    def reject_mission(
        self, mission_id: str, operator_id: str, reason: str
    ) -> MissionRecord:
        """Record explicit operator rejection."""
        return self._repo.record_rejection(
            mission_id=mission_id, actor=f"operator:{operator_id}", reason=reason
        )

    def record_audit_event(
        self,
        mission_id: str,
        event_type: AuditEventType,
        actor: str,
        phase: ExecutionPhase | None = None,
        payload: dict[str, object] | None = None,
    ) -> str:
        """Append an immutable audit event through the service boundary."""
        return self._repo.append_event(
            mission_id=mission_id,
            event_type=event_type,
            actor=actor,
            phase=phase,
            payload=payload,
        )

    def start_mission(self, mission_id: str) -> ExecutionState:
        """Verify persisted safety & operator approval, then launch simulator execution."""
        record = self._repo.get_mission(mission_id)
        if record is None:
            raise MissionAuthorizationError(f"Mission '{mission_id}' does not exist")

        planned = record.planned_mission
        if record.safety_status != SafetyStatus.APPROVED or planned.safety_report.status != SafetyStatus.APPROVED:
            reason = "Safety gate did not approve mission"
            self._repo.append_event(
                mission_id=mission_id,
                event_type=AuditEventType.EXECUTION_FAILED,
                actor="service",
                phase=record.current_phase,
                payload={"reason": reason},
            )
            raise MissionAuthorizationError(reason)

        if not record.operator_approved:
            reason = f"Mission '{mission_id}' lacks explicit operator approval"
            self._repo.append_event(
                mission_id=mission_id,
                event_type=AuditEventType.EXECUTION_FAILED,
                actor="service",
                phase=record.current_phase,
                payload={"reason": reason},
            )
            raise MissionAuthorizationError(reason)

        recomputed_hash = compute_plan_hash(
            mission_id=planned.mission_id,
            vehicle_id=planned.vehicle_id,
            scenario_id=planned.scenario_id,
            waypoints=planned.waypoints,
            safety_status=planned.safety_report.status,
        )
        if record.plan_hash != recomputed_hash:
            reason = f"Stored plan hash mismatch for mission '{mission_id}'"
            self._repo.append_event(
                mission_id=mission_id,
                event_type=AuditEventType.EXECUTION_FAILED,
                actor="service",
                phase=record.current_phase,
                payload={"reason": reason},
            )
            raise MissionAuthorizationError(reason)

        try:
            state = self._sim.start_mission(planned, record.plan_hash)
        except SimulatorError as exc:
            self._repo.update_mission_phase_and_log_event(
                mission_id=mission_id,
                phase=ExecutionPhase.FAILED,
                event_type=AuditEventType.EXECUTION_FAILED,
                actor="simulator",
                payload={"reason": str(exc)},
            )
            raise

        self._repo.update_mission_phase_and_log_event(
            mission_id=mission_id,
            phase=state.phase,
            event_type=AuditEventType.EXECUTION_STARTED,
            actor="simulator",
            payload={"plan_hash": record.plan_hash},
        )
        snap = self._sim.get_telemetry()
        self._repo.record_telemetry_snapshot(mission_id, snap)
        return state

    def step_simulation(self, mission_id: str, dt_s: float) -> TelemetrySnapshot:
        """Advance simulator one tick, record telemetry, and audit any terminal/fault transitions."""
        state_before = self._sim.get_execution_state()
        if state_before.mission_id != mission_id:
            raise SimulatorStateError(
                f"Active simulator mission '{state_before.mission_id}' does not match '{mission_id}'"
            )

        step_fn = getattr(self._sim, "step", None)
        snapshot = step_fn(dt_s) if callable(step_fn) else self._sim.get_telemetry()
        self._repo.record_telemetry_snapshot(mission_id, snapshot)

        if snapshot.phase != state_before.phase:
            if snapshot.phase == ExecutionPhase.COMPLETED:
                self._repo.update_mission_phase_and_log_event(
                    mission_id=mission_id,
                    phase=ExecutionPhase.COMPLETED,
                    event_type=AuditEventType.EXECUTION_COMPLETED,
                    actor="simulator",
                    payload={
                        "sim_elapsed_s": snapshot.sim_elapsed_s,
                        "final_battery_pct": snapshot.battery_pct,
                    },
                )
            elif snapshot.phase in {ExecutionPhase.FAILED, ExecutionPhase.LINK_LOST}:
                if snapshot.active_faults:
                    self._repo.append_event(
                        mission_id=mission_id,
                        event_type=AuditEventType.FAULT_INJECTED,
                        actor="simulator",
                        phase=snapshot.phase,
                        payload={
                            "faults": [f.value for f in snapshot.active_faults],
                            "message": snapshot.status_message,
                        },
                    )
                self._repo.update_mission_phase_and_log_event(
                    mission_id=mission_id,
                    phase=snapshot.phase,
                    event_type=AuditEventType.EXECUTION_FAILED,
                    actor="simulator",
                    payload={
                        "reason": snapshot.status_message,
                        "sim_elapsed_s": snapshot.sim_elapsed_s,
                    },
                )

        return snapshot

    def run_mission_to_completion(
        self, mission_id: str, dt_s: float = 1.0, max_steps: int = 10_000
    ) -> ExecutionState:
        """Step deterministic simulation until execution leaves RUNNING or reaches max_steps."""
        for _ in range(max_steps):
            state = self._sim.get_execution_state()
            if state.phase != ExecutionPhase.RUNNING:
                return state
            self.step_simulation(mission_id, dt_s)
        raise SimulatorStateError(
            f"Mission '{mission_id}' did not reach terminal state within {max_steps} steps"
        )

    def pause_mission(
        self, mission_id: str, operator_id: str = "operator"
    ) -> ExecutionState:
        """Pause active simulator execution and record audit event."""
        self._ensure_active_mission(mission_id)
        state = self._sim.pause_mission()
        self._repo.record_telemetry_snapshot(mission_id, self._sim.get_telemetry())
        self._repo.update_mission_phase_and_log_event(
            mission_id=mission_id,
            phase=state.phase,
            event_type=AuditEventType.EXECUTION_PAUSED,
            actor=f"operator:{operator_id}",
            payload={"waypoint_index": state.current_waypoint_index},
        )
        return state

    def resume_mission(
        self, mission_id: str, operator_id: str = "operator"
    ) -> ExecutionState:
        """Resume paused simulator execution and record audit event."""
        self._ensure_active_mission(mission_id)
        state = self._sim.resume_mission()
        self._repo.record_telemetry_snapshot(mission_id, self._sim.get_telemetry())
        self._repo.update_mission_phase_and_log_event(
            mission_id=mission_id,
            phase=state.phase,
            event_type=AuditEventType.EXECUTION_RESUMED,
            actor=f"operator:{operator_id}",
            payload={"waypoint_index": state.current_waypoint_index},
        )
        return state

    def stop_mission(
        self,
        mission_id: str,
        reason: str = "Operator stop requested",
        operator_id: str = "operator",
    ) -> ExecutionState:
        """Stop active/paused execution and record audit event."""
        self._ensure_active_mission(mission_id)
        state = self._sim.stop_mission(reason=reason)
        self._repo.record_telemetry_snapshot(mission_id, self._sim.get_telemetry())
        self._repo.update_mission_phase_and_log_event(
            mission_id=mission_id,
            phase=state.phase,
            event_type=AuditEventType.EXECUTION_STOPPED,
            actor=f"operator:{operator_id}",
            payload={"reason": reason},
        )
        return state

    def emergency_stop(
        self,
        mission_id: str,
        reason: str = "Emergency stop triggered",
        operator_id: str = "operator",
    ) -> ExecutionState:
        """Immediately halt vehicle and record EMERGENCY_STOP audit event."""
        self._ensure_active_mission(mission_id)
        state = self._sim.emergency_stop(reason=reason)
        self._repo.record_telemetry_snapshot(mission_id, self._sim.get_telemetry())
        self._repo.update_mission_phase_and_log_event(
            mission_id=mission_id,
            phase=state.phase,
            event_type=AuditEventType.EMERGENCY_STOP,
            actor=f"operator:{operator_id}",
            payload={"reason": reason},
        )
        return state

    def get_mission(self, mission_id: str) -> MissionRecord | None:
        return self._repo.get_mission(mission_id)

    def list_missions(self, limit: int = 100) -> list[MissionRecord]:
        return self._repo.list_missions(limit=limit)

    def get_mission_events(self, mission_id: str) -> list[AuditEventRecord]:
        return self._repo.get_mission_events(mission_id)

    def get_telemetry_history(self, mission_id: str) -> list[TelemetryHistoryRecord]:
        return self._repo.get_telemetry_history(mission_id)

    def get_live_telemetry(self) -> TelemetrySnapshot:
        return self._sim.get_telemetry()

    def get_execution_state(self) -> ExecutionState:
        return self._sim.get_execution_state()

    def _ensure_active_mission(self, mission_id: str) -> None:
        state = self._sim.get_execution_state()
        if state.mission_id != mission_id:
            raise SimulatorStateError(
                f"Active simulator mission '{state.mission_id}' does not match '{mission_id}'"
            )
