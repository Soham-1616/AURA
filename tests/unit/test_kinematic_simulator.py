"""Unit tests for PythonKinematicUAVAdapter and BaseSimulatorAdapter contracts."""

from __future__ import annotations

from pathlib import Path

import pytest

from aura.core.config import load_scenario, load_vehicle_profile
from aura.core.schemas import ExecutionPhase, MissionIntent, PlannedMission, SafetyStatus
from aura.planning.mission_builder import build_planned_mission
from aura.simulation.base import BaseSimulatorAdapter
from aura.simulation.kinematic_uav import PythonKinematicUAVAdapter
from aura.simulation.models import (
    FaultInjectionRule,
    FaultType,
    MissionAuthorizationError,
    SimulatorStateError,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _build_valid_plan(
    mission_id: str = "MSN-SIM-001",
    sector: str = "sector_alpha",
    initial_battery_pct: float = 100.0,
) -> tuple[PlannedMission, object, object]:
    profile = load_vehicle_profile(REPO_ROOT / "configs" / "vehicles" / "uav_drone.yaml")
    scenario = load_scenario(REPO_ROOT / "scenarios" / "harbor_alpha.json")
    intent = MissionIntent(
        mission_id=mission_id,
        vehicle_id="uav_drone",
        scenario_id="harbor_alpha",
        target_sector=sector,
        requested_altitude_m=50.0,
        inspect_duration_s=30.0,
        initial_battery_pct=initial_battery_pct,
    )
    outcome = build_planned_mission(intent, profile, scenario)
    assert outcome.success and outcome.planned_mission is not None
    return outcome.planned_mission, profile, scenario


def test_simulator_initialization_and_interface() -> None:
    _, profile, scenario = _build_valid_plan()
    sim = PythonKinematicUAVAdapter(profile, scenario)
    assert isinstance(sim, BaseSimulatorAdapter)

    initial_state = sim.get_execution_state()
    assert initial_state.phase == ExecutionPhase.IDLE

    ready_state = sim.initialize()
    assert ready_state.phase == ExecutionPhase.READY
    assert ready_state.position_enu == (0.0, 0.0, 0.0)

    tel = sim.get_telemetry()
    assert tel.phase == ExecutionPhase.READY
    assert tel.battery_pct == 100.0
    assert tel.gps_fix_valid is True
    assert tel.link_ok is True
    assert tel.lat_deg == pytest.approx(scenario.home_base.lat, abs=1e-7)
    assert tel.lon_deg == pytest.approx(scenario.home_base.lon, abs=1e-7)


def test_mission_execution_waypoint_navigation_and_battery_consumption() -> None:
    plan, profile, scenario = _build_valid_plan()
    sim = PythonKinematicUAVAdapter(profile, scenario)
    sim.initialize()

    state = sim.start_mission(plan, plan.plan_hash)
    assert state.phase == ExecutionPhase.RUNNING
    assert state.operator_approved is True

    snapshots = [sim.get_telemetry()]
    for _ in range(2000):
        if sim.get_execution_state().phase != ExecutionPhase.RUNNING:
            break
        snapshots.append(sim.step(1.0))

    final_state = sim.get_execution_state()
    final_tel = sim.get_telemetry()
    assert final_state.phase == ExecutionPhase.COMPLETED
    assert final_tel.altitude_m == pytest.approx(0.0, abs=1e-3)
    assert final_tel.east_m == pytest.approx(0.0, abs=1e-3)
    assert final_tel.north_m == pytest.approx(0.0, abs=1e-3)
    assert final_tel.ground_speed_mps == 0.0

    # Vehicle climbed to 50m and reached sector_alpha along the trajectory
    assert max(s.altitude_m for s in snapshots) == pytest.approx(50.0, abs=0.1)
    assert any(s.east_m > 1200.0 and s.north_m > 1050.0 for s in snapshots)
    assert any(s.ground_speed_mps > 0.0 for s in snapshots)

    # Battery monotonically decreased and matches Step 1 segmented energy estimate closely
    batteries = [s.battery_pct for s in snapshots]
    assert all(b2 <= b1 for b1, b2 in zip(batteries[:-1], batteries[1:]))
    assert final_tel.battery_pct == pytest.approx(
        plan.energy_report.estimated_remaining_pct, abs=0.5
    )


def test_pause_and_resume_preserves_state() -> None:
    plan, profile, scenario = _build_valid_plan(sector="sector_bravo")
    sim = PythonKinematicUAVAdapter(profile, scenario)
    sim.initialize()
    sim.start_mission(plan, plan.plan_hash)

    for _ in range(30):
        sim.step(1.0)
    paused_state = sim.pause_mission()
    assert paused_state.phase == ExecutionPhase.PAUSED
    paused_tel = sim.get_telemetry()
    assert paused_tel.ground_speed_mps == 0.0

    # Stepping while paused does not move vehicle or drain battery
    after_wait_tel = sim.step(10.0)
    assert after_wait_tel.position_enu if hasattr(after_wait_tel, "position_enu") else True
    assert after_wait_tel.east_m == paused_tel.east_m
    assert after_wait_tel.north_m == paused_tel.north_m
    assert after_wait_tel.battery_pct == paused_tel.battery_pct

    resumed_state = sim.resume_mission()
    assert resumed_state.phase == ExecutionPhase.RUNNING
    for _ in range(1000):
        if sim.get_execution_state().phase != ExecutionPhase.RUNNING:
            break
        sim.step(1.0)
    assert sim.get_execution_state().phase == ExecutionPhase.COMPLETED


def test_stop_and_emergency_stop() -> None:
    plan, profile, scenario = _build_valid_plan()
    sim = PythonKinematicUAVAdapter(profile, scenario)
    sim.initialize()
    sim.start_mission(plan, plan.plan_hash)
    sim.step(15.0)

    estop_state = sim.emergency_stop("Obstacle incursion detected")
    assert estop_state.phase == ExecutionPhase.ABORTED
    assert "EMERGENCY_STOP" in (estop_state.error_message or "")
    assert sim.get_telemetry().ground_speed_mps == 0.0

    # Stopping from idle/ready raises SimulatorStateError
    sim.initialize()
    with pytest.raises(SimulatorStateError):
        sim.stop_mission("Not running")


@pytest.mark.parametrize(
    ("fault_rule", "expected_phase"),
    [
        (
            FaultInjectionRule(
                fault_type=FaultType.LOW_BATTERY,
                trigger_at_elapsed_s=10.0,
                battery_drop_to_pct=12.0,
            ),
            ExecutionPhase.FAILED,
        ),
        (
            FaultInjectionRule(
                fault_type=FaultType.COMMUNICATION_LOSS,
                trigger_at_elapsed_s=10.0,
            ),
            ExecutionPhase.LINK_LOST,
        ),
        (
            FaultInjectionRule(
                fault_type=FaultType.MOTOR_FAILURE,
                trigger_at_step=2,
            ),
            ExecutionPhase.FAILED,
        ),
        (
            FaultInjectionRule(
                fault_type=FaultType.GPS_FAILURE,
                trigger_at_elapsed_s=10.0,
            ),
            ExecutionPhase.FAILED,
        ),
    ],
)
def test_fault_injection_modes(
    fault_rule: FaultInjectionRule, expected_phase: ExecutionPhase
) -> None:
    plan, profile, scenario = _build_valid_plan()
    sim = PythonKinematicUAVAdapter(profile, scenario, fault_rules=[fault_rule])
    sim.initialize()
    sim.start_mission(plan, plan.plan_hash)

    for _ in range(60):
        tel = sim.step(2.0)
        if tel.phase != ExecutionPhase.RUNNING:
            break

    final_tel = sim.get_telemetry()
    assert final_tel.phase == expected_phase
    assert fault_rule.fault_type in final_tel.active_faults
    assert final_tel.ground_speed_mps == 0.0

    if fault_rule.fault_type == FaultType.COMMUNICATION_LOSS:
        assert final_tel.link_ok is False
        assert final_tel.is_stale is True
    if fault_rule.fault_type == FaultType.GPS_FAILURE:
        assert final_tel.gps_fix_valid is False
        assert final_tel.lat_deg is None
        assert final_tel.lon_deg is None
    if fault_rule.fault_type == FaultType.LOW_BATTERY:
        assert final_tel.battery_pct == pytest.approx(12.0)


def test_rejects_unapproved_and_hash_mismatched_missions() -> None:
    plan, profile, scenario = _build_valid_plan()
    sim = PythonKinematicUAVAdapter(profile, scenario)
    sim.initialize()

    with pytest.raises(MissionAuthorizationError):
        sim.start_mission(plan, "bad_hash_" + "0" * 55)

    # Construct a safety-rejected mission manually
    rejected_profile = load_vehicle_profile(REPO_ROOT / "configs" / "vehicles" / "uav_drone.yaml")
    unsafe_intent = MissionIntent(
        mission_id="MSN-UNSAFE-999",
        vehicle_id="uav_drone",
        scenario_id="harbor_alpha",
        target_sector="sector_alpha",
        requested_altitude_m=115.0,  # Exceeds scenario ceiling 100m
    )
    unsafe_outcome = build_planned_mission(unsafe_intent, rejected_profile, scenario)
    assert unsafe_outcome.planned_mission is not None
    assert unsafe_outcome.planned_mission.safety_report.status == SafetyStatus.REJECTED

    with pytest.raises(MissionAuthorizationError):
        sim.start_mission(unsafe_outcome.planned_mission, unsafe_outcome.planned_mission.plan_hash)


def test_simulation_is_deterministic() -> None:
    plan, profile, scenario = _build_valid_plan(sector="sector_bravo")

    def run_once():
        sim = PythonKinematicUAVAdapter(profile, scenario)
        sim.initialize()
        sim.start_mission(plan, plan.plan_hash)
        trace = []
        for _ in range(500):
            if sim.get_execution_state().phase != ExecutionPhase.RUNNING:
                break
            trace.append(sim.step(2.0).model_dump())
        return trace

    assert run_once() == run_once()
