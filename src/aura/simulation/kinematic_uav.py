"""Deterministic Python kinematic UAV simulator adapter."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

from aura.core.config import ScenarioConfig, VehicleProfile
from aura.core.coordinates import LocalENUConverter
from aura.core.schemas import (
    ExecutionPhase,
    ExecutionState,
    MissionAction,
    PlannedMission,
    SafetyStatus,
    Waypoint,
    compute_plan_hash,
)
from aura.simulation.base import BaseSimulatorAdapter
from aura.simulation.models import (
    FaultInjectionRule,
    FaultType,
    MissionAuthorizationError,
    SimulatorStateError,
    TelemetrySnapshot,
)

_DEFAULT_SIM_EPOCH = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)


class PythonKinematicUAVAdapter(BaseSimulatorAdapter):
    """Deterministic 3D kinematic UAV simulator independent of planning/safety core."""

    def __init__(
        self,
        profile: VehicleProfile,
        scenario: ScenarioConfig,
        fault_rules: list[FaultInjectionRule] | None = None,
        sim_start_utc: datetime | None = None,
    ) -> None:
        self._profile = profile
        self._scenario = scenario
        self._converter = LocalENUConverter.from_scenario(scenario)
        self._fault_rules = list(fault_rules or [])
        self._sim_start_utc = sim_start_utc or _DEFAULT_SIM_EPOCH

        home_e, home_n, _ = self._converter.wgs84_to_enu(
            scenario.home_base.lat,
            scenario.home_base.lon,
            scenario.origin.alt_m,
        )
        self._home_enu: tuple[float, float, float] = (home_e, home_n, 0.0)

        self._phase: ExecutionPhase = ExecutionPhase.IDLE
        self._mission: PlannedMission | None = None
        self._approved_plan_hash: str | None = None
        self._operator_approved: bool = False
        self._wp_index: int = 0
        self._position_enu: tuple[float, float, float] = self._home_enu
        self._velocity_enu: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._heading_deg: float = 0.0
        self._battery_pct: float = 100.0
        self._sim_elapsed_s: float = 0.0
        self._takeoff_deducted: bool = False
        self._hold_remaining_s: float = 0.0
        self._gps_fix_valid: bool = True
        self._link_ok: bool = True
        self._is_stale: bool = False
        self._active_faults: list[FaultType] = []
        self._triggered_rule_indices: set[int] = set()
        self._error_message: str | None = None
        self._status_message: str = "Simulator created (IDLE)"

    def initialize(self) -> ExecutionState:
        """Reset vehicle to home base and transition simulator to READY."""
        self._phase = ExecutionPhase.READY
        self._mission = None
        self._approved_plan_hash = None
        self._operator_approved = False
        self._wp_index = 0
        self._position_enu = self._home_enu
        self._velocity_enu = (0.0, 0.0, 0.0)
        self._heading_deg = 0.0
        self._battery_pct = 100.0
        self._sim_elapsed_s = 0.0
        self._takeoff_deducted = False
        self._hold_remaining_s = 0.0
        self._gps_fix_valid = True
        self._link_ok = True
        self._is_stale = False
        self._active_faults = []
        self._triggered_rule_indices = set()
        self._error_message = None
        self._status_message = "Simulator initialized and READY at home base"
        return self.get_execution_state()

    def start_mission(self, mission: PlannedMission, approval_hash: str) -> ExecutionState:
        """Verify safety verdict and SHA-256 approval hash, then begin execution."""
        if self._phase not in {
            ExecutionPhase.READY,
            ExecutionPhase.COMPLETED,
            ExecutionPhase.ABORTED,
        }:
            raise SimulatorStateError(
                f"Cannot start mission while simulator is in phase {self._phase.value}"
            )

        if mission.safety_report.status != SafetyStatus.APPROVED:
            raise MissionAuthorizationError(
                "Refusing to execute mission without SafetyStatus.APPROVED"
            )

        expected_hash = compute_plan_hash(
            mission_id=mission.mission_id,
            vehicle_id=mission.vehicle_id,
            scenario_id=mission.scenario_id,
            waypoints=mission.waypoints,
            safety_status=mission.safety_report.status,
        )
        if not approval_hash or approval_hash != mission.plan_hash or approval_hash != expected_hash:
            raise MissionAuthorizationError(
                "Approval hash mismatch: mission plan has not been validly approved"
            )

        if mission.vehicle_id != self._profile.vehicle_id:
            raise SimulatorStateError(
                f"Mission vehicle '{mission.vehicle_id}' does not match simulator profile '{self._profile.vehicle_id}'"
            )
        if mission.scenario_id != self._scenario.scenario_id:
            raise SimulatorStateError(
                f"Mission scenario '{mission.scenario_id}' does not match simulator scenario '{self._scenario.scenario_id}'"
            )

        self._mission = mission
        self._approved_plan_hash = approval_hash
        self._operator_approved = True
        self._position_enu = self._home_enu
        self._velocity_enu = (0.0, 0.0, 0.0)
        self._heading_deg = 0.0
        self._battery_pct = mission.intent.initial_battery_pct
        self._sim_elapsed_s = 0.0
        self._takeoff_deducted = False
        self._enter_waypoint(0)
        self._gps_fix_valid = True
        self._link_ok = True
        self._is_stale = False
        self._active_faults = []
        self._triggered_rule_indices = set()
        self._error_message = None
        self._phase = ExecutionPhase.RUNNING
        self._status_message = f"Executing mission {mission.mission_id}"
        return self.get_execution_state()

    def pause_mission(self) -> ExecutionState:
        """Pause an actively running mission."""
        if self._phase != ExecutionPhase.RUNNING:
            raise SimulatorStateError(
                f"Cannot pause mission from phase {self._phase.value}"
            )
        self._phase = ExecutionPhase.PAUSED
        self._velocity_enu = (0.0, 0.0, 0.0)
        self._status_message = "Mission paused at current position"
        return self.get_execution_state()

    def resume_mission(self) -> ExecutionState:
        """Resume a paused mission."""
        if self._phase != ExecutionPhase.PAUSED:
            raise SimulatorStateError(
                f"Cannot resume mission from phase {self._phase.value}"
            )
        self._phase = ExecutionPhase.RUNNING
        self._status_message = "Mission resumed"
        return self.get_execution_state()

    def stop_mission(self, reason: str = "Operator stop requested") -> ExecutionState:
        """Gracefully abort an active or paused mission."""
        if self._phase not in {
            ExecutionPhase.RUNNING,
            ExecutionPhase.PAUSED,
            ExecutionPhase.MISSION_LOADED,
        }:
            raise SimulatorStateError(
                f"Cannot stop mission from phase {self._phase.value}"
            )
        self._phase = ExecutionPhase.ABORTED
        self._velocity_enu = (0.0, 0.0, 0.0)
        self._error_message = reason
        self._status_message = f"Mission stopped: {reason}"
        return self.get_execution_state()

    def emergency_stop(self, reason: str = "Emergency stop triggered") -> ExecutionState:
        """Immediately halt all vehicle motion regardless of current active state."""
        if self._phase in {ExecutionPhase.IDLE, ExecutionPhase.READY}:
            raise SimulatorStateError(
                f"No active mission to emergency-stop in phase {self._phase.value}"
            )
        self._velocity_enu = (0.0, 0.0, 0.0)
        if self._phase not in {ExecutionPhase.COMPLETED, ExecutionPhase.FAILED, ExecutionPhase.ABORTED}:
            self._phase = ExecutionPhase.ABORTED
        self._error_message = f"EMERGENCY_STOP: {reason}"
        self._status_message = f"EMERGENCY_STOP: {reason}"
        return self.get_execution_state()

    def step(self, dt_s: float) -> TelemetrySnapshot:
        """Advance deterministic simulation physics by dt_s seconds."""
        if not math.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError(f"dt_s must be a finite positive number (got {dt_s})")

        if self._phase != ExecutionPhase.RUNNING or self._mission is None:
            return self.get_telemetry()

        self._sim_elapsed_s = round(self._sim_elapsed_s + dt_s, 6)

        # Evaluate deterministic fault injection rules
        if self._evaluate_fault_rules():
            return self.get_telemetry()

        waypoints = self._mission.waypoints
        time_budget = dt_s
        em = self._profile.energy_model
        kin = self._profile.kinematics

        while time_budget > 1e-9 and self._phase == ExecutionPhase.RUNNING:
            if self._wp_index >= len(waypoints):
                self._finish_mission()
                break

            wp = waypoints[self._wp_index]
            if wp.action == MissionAction.TAKEOFF and not self._takeoff_deducted:
                self._deduct_battery(em.takeoff_base_pct, "Battery depleted during takeoff")
                self._takeoff_deducted = True
                if self._phase != ExecutionPhase.RUNNING:
                    break

            de = wp.east_m - self._position_enu[0]
            dn = wp.north_m - self._position_enu[1]
            dz = wp.altitude_m - self._position_enu[2]
            horiz_dist = math.hypot(de, dn)

            if horiz_dist > 1e-6 or abs(dz) > 1e-6:
                v_horiz = wp.speed_mps or kin.cruise_speed_mps
                v_vert = kin.climb_rate_mps if dz > 0.0 else kin.descent_rate_mps
                t_horiz = horiz_dist / v_horiz if horiz_dist > 1e-6 else 0.0
                t_vert = abs(dz) / v_vert if abs(dz) > 1e-6 else 0.0
                t_required = max(t_horiz, t_vert)

                dt_used = min(time_budget, t_required)
                frac = dt_used / t_required

                step_de = de * frac
                step_dn = dn * frac
                step_dz = dz * frac

                horiz_step = math.hypot(step_de, step_dn)
                if horiz_step > 1e-6:
                    self._heading_deg = (math.degrees(math.atan2(step_de, step_dn))) % 360.0

                energy_used = (horiz_step / 1000.0) * em.cruise_pct_per_km
                if step_dz > 0.0:
                    energy_used += (step_dz / 100.0) * em.climb_pct_per_100m
                elif step_dz < 0.0:
                    energy_used += (abs(step_dz) / 100.0) * em.descent_pct_per_100m

                self._deduct_battery(energy_used, "Battery depleted during flight")
                if self._phase != ExecutionPhase.RUNNING:
                    break

                self._position_enu = (
                    self._position_enu[0] + step_de,
                    self._position_enu[1] + step_dn,
                    max(0.0, self._position_enu[2] + step_dz),
                )
                self._velocity_enu = (
                    step_de / dt_used,
                    step_dn / dt_used,
                    step_dz / dt_used,
                )
                time_budget -= dt_used

                if frac >= 1.0 - 1e-9:
                    self._position_enu = (wp.east_m, wp.north_m, wp.altitude_m)
                    if self._hold_remaining_s <= 1e-9:
                        self._complete_waypoint(wp)
            else:
                if self._hold_remaining_s > 1e-9:
                    hold_used = min(time_budget, self._hold_remaining_s)
                    hover_energy = (hold_used / 60.0) * em.hover_inspect_pct_per_min
                    self._deduct_battery(hover_energy, "Battery depleted during hover inspection")
                    if self._phase != ExecutionPhase.RUNNING:
                        break
                    self._velocity_enu = (0.0, 0.0, 0.0)
                    self._hold_remaining_s -= hold_used
                    time_budget -= hold_used

                if self._hold_remaining_s <= 1e-9:
                    self._complete_waypoint(wp)

        return self.get_telemetry()

    def _enter_waypoint(self, index: int) -> None:
        self._wp_index = index
        if self._mission is not None and index < len(self._mission.waypoints):
            self._hold_remaining_s = self._mission.waypoints[index].hold_duration_s
        else:
            self._hold_remaining_s = 0.0

    def _complete_waypoint(self, wp: Waypoint) -> None:
        if wp.action == MissionAction.LAND:
            self._deduct_battery(
                self._profile.energy_model.landing_base_pct,
                "Battery depleted during landing",
            )
            if self._phase == ExecutionPhase.RUNNING:
                self._enter_waypoint(self._wp_index + 1)
                self._finish_mission()
        else:
            next_idx = self._wp_index + 1
            self._enter_waypoint(next_idx)
            if self._mission is not None and self._wp_index >= len(self._mission.waypoints):
                self._finish_mission()

    def _finish_mission(self) -> None:
        self._phase = ExecutionPhase.COMPLETED
        self._velocity_enu = (0.0, 0.0, 0.0)
        self._status_message = (
            f"Mission {self._mission.mission_id} COMPLETED" if self._mission else "Mission COMPLETED"
        )

    def _deduct_battery(self, amount_pct: float, depleted_msg: str) -> None:
        self._battery_pct = max(0.0, self._battery_pct - amount_pct)
        if self._battery_pct <= 0.0:
            self._trigger_fault(FaultType.LOW_BATTERY, depleted_msg, ExecutionPhase.FAILED)

    def _evaluate_fault_rules(self) -> bool:
        current_step = self._wp_index + 1
        for idx, rule in enumerate(self._fault_rules):
            if idx in self._triggered_rule_indices:
                continue
            matched = (
                rule.trigger_immediately
                or (rule.trigger_at_step is not None and current_step >= rule.trigger_at_step)
                or (
                    rule.trigger_at_elapsed_s is not None
                    and self._sim_elapsed_s >= rule.trigger_at_elapsed_s
                )
            )
            if not matched:
                continue

            self._triggered_rule_indices.add(idx)
            if rule.fault_type == FaultType.LOW_BATTERY:
                target_pct = (
                    rule.battery_drop_to_pct
                    if rule.battery_drop_to_pct is not None
                    else max(0.0, self._profile.limits.min_battery_reserve_pct - 5.0)
                )
                self._battery_pct = target_pct
                msg = rule.message or (
                    f"Injected LOW_BATTERY fault: battery dropped to {target_pct:.2f}%"
                )
                self._trigger_fault(FaultType.LOW_BATTERY, msg, ExecutionPhase.FAILED)
                return True
            if rule.fault_type == FaultType.COMMUNICATION_LOSS:
                self._link_ok = False
                self._is_stale = True
                msg = rule.message or "Injected COMMUNICATION_LOSS fault: telemetry link lost"
                self._trigger_fault(FaultType.COMMUNICATION_LOSS, msg, ExecutionPhase.LINK_LOST)
                return True
            if rule.fault_type == FaultType.MOTOR_FAILURE:
                msg = rule.message or "Injected MOTOR_FAILURE fault: propulsion loss"
                self._trigger_fault(FaultType.MOTOR_FAILURE, msg, ExecutionPhase.FAILED)
                return True
            if rule.fault_type == FaultType.GPS_FAILURE:
                self._gps_fix_valid = False
                msg = rule.message or "Injected GPS_FAILURE fault: navigation fix lost"
                self._trigger_fault(FaultType.GPS_FAILURE, msg, ExecutionPhase.FAILED)
                return True
        return False

    def _trigger_fault(
        self, fault_type: FaultType, message: str, target_phase: ExecutionPhase
    ) -> None:
        if fault_type not in self._active_faults:
            self._active_faults.append(fault_type)
        self._velocity_enu = (0.0, 0.0, 0.0)
        self._phase = target_phase
        self._error_message = message
        self._status_message = message

    def get_telemetry(self) -> TelemetrySnapshot:
        """Return normalized telemetry snapshot at the current deterministic simulation clock."""
        east_m, north_m, alt_m = self._position_enu
        lat_deg: float | None = None
        lon_deg: float | None = None
        if self._gps_fix_valid:
            lat_deg, lon_deg, _ = self._converter.enu_to_wgs84(
                east_m, north_m, self._scenario.origin.alt_m
            )

        vx, vy, vz = self._velocity_enu
        ground_speed = math.hypot(vx, vy)
        timestamp_utc = self._sim_start_utc + timedelta(seconds=self._sim_elapsed_s)

        return TelemetrySnapshot(
            mission_id=self._mission.mission_id if self._mission else None,
            vehicle_id=self._profile.vehicle_id,
            timestamp_utc=timestamp_utc,
            sim_elapsed_s=round(self._sim_elapsed_s, 4),
            phase=self._phase,
            current_waypoint_index=self._wp_index,
            east_m=round(east_m, 4),
            north_m=round(north_m, 4),
            altitude_m=round(alt_m, 4),
            lat_deg=round(lat_deg, 8) if lat_deg is not None else None,
            lon_deg=round(lon_deg, 8) if lon_deg is not None else None,
            gps_fix_valid=self._gps_fix_valid,
            velocity_enu_mps=(round(vx, 4), round(vy, 4), round(vz, 4)),
            ground_speed_mps=round(ground_speed, 4),
            heading_deg=round(self._heading_deg % 360.0, 4),
            battery_pct=round(self._battery_pct, 4),
            link_ok=self._link_ok,
            is_stale=self._is_stale,
            active_faults=list(self._active_faults),
            status_message=self._status_message,
        )

    def get_execution_state(self) -> ExecutionState:
        """Return canonical ExecutionState for the current simulator session."""
        mission_id = self._mission.mission_id if self._mission else "SIM-IDLE"
        timestamp_utc = self._sim_start_utc + timedelta(seconds=self._sim_elapsed_s)
        return ExecutionState(
            mission_id=mission_id,
            phase=self._phase,
            operator_approved=self._operator_approved,
            approved_plan_hash=self._approved_plan_hash,
            current_waypoint_index=self._wp_index,
            position_enu=(
                round(self._position_enu[0], 4),
                round(self._position_enu[1], 4),
                round(self._position_enu[2], 4),
            ),
            battery_pct=round(self._battery_pct, 4),
            last_telemetry_utc=timestamp_utc,
            is_telemetry_stale=self._is_stale,
            error_message=self._error_message,
        )
