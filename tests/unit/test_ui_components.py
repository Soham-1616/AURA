"""Unit tests for Streamlit UI components, Plotly visuals, isolation, and AppTest flows."""

from __future__ import annotations

import ast
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from streamlit.testing.v1 import AppTest

from aura.ui.api_client import (
    AltitudeRestrictionsData,
    AuditEventData,
    AuditHistoryData,
    BackendConnectionError,
    BoundariesData,
    EnergyReportData,
    ExecutionStateData,
    HealthData,
    MissionActionData,
    MissionDetailData,
    MissionIntentData,
    MissionListData,
    MissionSubmitData,
    MissionSummaryData,
    NoGoZoneData,
    PlannedMissionData,
    ReviewPacketData,
    SafetyReportData,
    SafetyRuleData,
    ScenarioData,
    ScenarioListData,
    SectorData,
    TelemetryHistoryData,
    TelemetryHistoryItemData,
    TelemetryResponseData,
    TelemetrySnapshotData,
    WaypointData,
)
from aura.ui.components import (
    build_route_figure,
    build_telemetry_charts,
    extract_review_summary,
    format_audit_rows,
    format_mission_history_rows,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
UI_ROOT = REPO_ROOT / "src" / "aura" / "ui"


def _sample_scenario() -> ScenarioData:
    return ScenarioData(
        scenario_id="harbor_alpha",
        name="Harbor Alpha",
        description="Test range",
        is_simulated=True,
        home_base_enu=(0.0, 0.0),
        boundaries_enu=BoundariesData(
            min_east_m=-200.0, max_east_m=2200.0, min_north_m=-200.0, max_north_m=2200.0
        ),
        altitude_restrictions=AltitudeRestrictionsData(min_altitude_m=5.0, max_altitude_m=100.0),
        sectors=[
            SectorData(
                sector_id="sector_alpha",
                description="Pier",
                lat_deg=18.93,
                lon_deg=72.762,
                east_m=1264.0,
                north_m=1107.0,
                recommended_alt_m=50.0,
                default_inspect_duration_s=60.0,
            )
        ],
        no_go_zones=[
            NoGoZoneData(
                zone_id="zone_alpha",
                description="Crane corridor",
                min_altitude_m=0.0,
                max_altitude_m=150.0,
                polygon_enu=[(400.0, 400.0), (700.0, 400.0), (700.0, 700.0), (400.0, 700.0)],
            )
        ],
    )


def _sample_detail(awaiting_approval: bool = True, phase: str = "PENDING_APPROVAL") -> MissionDetailData:
    now = datetime.now(timezone.utc)
    plan_hash = "a" * 64
    intent = MissionIntentData(
        mission_id="MSN-UI-101",
        vehicle_id="uav_drone",
        scenario_id="harbor_alpha",
        goal_type="inspect_area",
        target_sector="sector_alpha",
        requested_altitude_m=50.0,
        inspect_duration_s=60.0,
        return_to_base=True,
        initial_battery_pct=100.0,
    )
    waypoints = [
        WaypointData(step=1, action="TAKEOFF", east_m=0.0, north_m=0.0, altitude_m=50.0),
        WaypointData(step=2, action="GOTO_WAYPOINT", east_m=800.0, north_m=300.0, altitude_m=50.0),
        WaypointData(step=3, action="INSPECT_AREA", east_m=1264.0, north_m=1107.0, altitude_m=50.0, hold_duration_s=60.0),
        WaypointData(step=4, action="LAND", east_m=0.0, north_m=0.0, altitude_m=0.0),
    ]
    energy = EnergyReportData(
        takeoff_pct=1.5,
        climb_pct=1.25,
        outbound_cruise_pct=6.1,
        inspect_hover_pct=4.0,
        return_cruise_pct=6.1,
        descent_pct=0.5,
        landing_pct=0.5,
        total_required_pct=19.95,
        initial_battery_pct=100.0,
        estimated_remaining_pct=80.05,
        min_reserve_pct=25.0,
        is_feasible=True,
    )
    safety = SafetyReportData(
        status="APPROVED",
        checked_at_utc=now,
        rules=[
            SafetyRuleData(
                rule_id="ALTITUDE_BOUNDS",
                description="Altitude within limits",
                passed=True,
                measured_value=50.0,
                threshold="[5.0, 100.0] m",
                reason="OK",
            )
        ],
    )
    packet = ReviewPacketData(
        mission_id="MSN-UI-101",
        original_instruction="Inspect Sector Alpha at 50m, hover 60s and return home.",
        interpreted_intent=intent,
        waypoints=waypoints,
        total_distance_m=3500.0,
        estimated_duration_s=450.0,
        energy_report=energy,
        safety_report=safety,
        plan_hash=plan_hash,
    )
    planned = PlannedMissionData(
        mission_id="MSN-UI-101",
        vehicle_id="uav_drone",
        scenario_id="harbor_alpha",
        intent=intent,
        waypoints=waypoints,
        total_distance_m=3500.0,
        estimated_duration_s=450.0,
        energy_report=energy,
        safety_report=safety,
        plan_hash=plan_hash,
    )
    tel = TelemetrySnapshotData(
        mission_id="MSN-UI-101",
        vehicle_id="uav_drone",
        timestamp_utc=now,
        sim_elapsed_s=25.0,
        phase=phase if phase in {"RUNNING", "PAUSED", "COMPLETED", "ABORTED"} else "READY",
        current_waypoint_index=1,
        east_m=250.0,
        north_m=100.0,
        altitude_m=50.0,
        lat_deg=18.921,
        lon_deg=72.752,
        ground_speed_mps=10.0,
        heading_deg=68.2,
        battery_pct=96.0,
        status_message="Simulating",
    )
    return MissionDetailData(
        mission_id="MSN-UI-101",
        workflow_status="AWAITING_APPROVAL" if awaiting_approval else phase,
        awaiting_approval=awaiting_approval,
        current_phase=phase,
        operator_approved=not awaiting_approval,
        plan_hash=plan_hash,
        planned_mission=planned,
        review_packet=packet if awaiting_approval else None,
        execution_state=ExecutionStateData(
            mission_id="MSN-UI-101",
            phase=phase,
            operator_approved=not awaiting_approval,
            approved_plan_hash=plan_hash if not awaiting_approval else None,
        ),
        latest_telemetry=tel,
    )


def test_ui_architecture_isolation_no_backend_imports() -> None:
    forbidden = (
        "aura.orchestrator",
        "aura.storage",
        "aura.simulation",
        "aura.planning",
        "aura.safety",
        "aura.services",
        "aura.api",
        "sqlite3",
        "langgraph",
    )
    for py_file in UI_ROOT.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden), (
                        f"{py_file.name} imports forbidden module {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden), (
                    f"{py_file.name} imports forbidden module {node.module}"
                )


def test_route_map_and_telemetry_chart_builders() -> None:
    scenario = _sample_scenario()
    detail = _sample_detail()
    history = [
        TelemetryHistoryItemData(
            seq_no=1,
            snapshot_id="s1",
            mission_id="MSN-UI-101",
            snapshot=detail.latest_telemetry,  # type: ignore[arg-type]
        )
    ]

    fig = build_route_figure(
        scenario=scenario,
        waypoints=detail.planned_mission.waypoints,  # type: ignore[union-attr]
        telemetry=detail.latest_telemetry,
        history_snapshots=history,
    )
    trace_names = [t.name for t in fig.data]
    assert "Scenario Boundary" in trace_names
    assert any(name.startswith("No-Go: zone_alpha") for name in trace_names)
    assert "Named Sectors" in trace_names
    assert "Home Base" in trace_names
    assert "Planned Route" in trace_names
    assert "Simulated Flight Track" in trace_names
    assert "Simulated UAV Position" in trace_names

    alt_fig, bat_fig = build_telemetry_charts(history)
    assert len(alt_fig.data) == 1
    assert len(bat_fig.data) == 1


def test_review_summary_and_audit_formatters() -> None:
    detail = _sample_detail()
    summary = extract_review_summary(detail)
    assert summary["mission_id"] == "MSN-UI-101"
    assert summary["target_display"] == "sector_alpha"
    assert summary["requested_altitude_m"] == 50.0
    assert summary["plan_hash"] == "a" * 64

    now = datetime.now(timezone.utc)
    hist_rows = format_mission_history_rows(
        [
            MissionSummaryData(
                mission_id="MSN-UI-101",
                vehicle_id="uav_drone",
                scenario_id="harbor_alpha",
                goal_type="inspect_area",
                safety_status="APPROVED",
                current_phase="PENDING_APPROVAL",
                operator_approved=False,
                plan_hash="a" * 64,
                created_at_utc=now,
                updated_at_utc=now,
            )
        ]
    )
    assert hist_rows[0]["Mission ID"] == "MSN-UI-101"
    assert hist_rows[0]["Approved"] == "No"

    audit_rows = format_audit_rows(
        [
            AuditEventData(
                seq_no=1,
                event_id="evt1",
                mission_id="MSN-UI-101",
                event_type="SAFETY_EVALUATED",
                actor="safety_gate",
                phase="PENDING_APPROVAL",
                payload={"safety_status": "APPROVED"},
                created_at_utc=now,
            )
        ]
    )
    assert audit_rows[0]["Event Type"] == "SAFETY_EVALUATED"
    assert '"safety_status": "APPROVED"' in audit_rows[0]["Details"]


def test_streamlit_app_handles_backend_offline_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import streamlit as st

    st.cache_resource.clear()
    offline_client = MagicMock()
    offline_client.get_health.side_effect = BackendConnectionError("Connection refused")

    monkeypatch.setattr("aura.ui.api_client.AuraApiClient", lambda *args, **kwargs: offline_client)
    at = AppTest.from_file(str(UI_ROOT / "app.py"), default_timeout=15)
    at.run()

    assert not at.exception
    error_texts = [e.value for e in at.error]
    assert any("Backend unavailable" in txt or "Connection refused" in txt for txt in error_texts)
    st.cache_resource.clear()


def test_streamlit_app_composer_review_approve_telemetry_and_audit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import streamlit as st

    st.cache_resource.clear()
    now = datetime.now(timezone.utc)
    scenario = _sample_scenario()
    detail_pending = _sample_detail(awaiting_approval=True, phase="PENDING_APPROVAL")

    mock_client = MagicMock()
    mock_client.get_health.return_value = HealthData(
        status="ok",
        backend_status="ok",
        database_status="ok",
        simulator_status="READY",
        ollama_status="available",
        ollama_models=["qwen2.5:3b"],
        api_env="test",
        version="0.1.0",
        timestamp_utc=now,
    )
    mock_client.list_scenarios.return_value = ScenarioListData(count=1, scenarios=[scenario])
    mock_client.list_missions.return_value = MissionListData(
        count=1,
        missions=[
            MissionSummaryData(
                mission_id="MSN-UI-101",
                vehicle_id="uav_drone",
                scenario_id="harbor_alpha",
                goal_type="inspect_area",
                safety_status="APPROVED",
                current_phase="PENDING_APPROVAL",
                operator_approved=False,
                plan_hash="a" * 64,
                created_at_utc=now,
                updated_at_utc=now,
            )
        ],
    )
    mock_client.get_mission_detail.return_value = detail_pending
    mock_client.submit_mission.return_value = MissionSubmitData(
        mission_id="MSN-UI-101",
        parse_status="PARSED",
        workflow_status="AWAITING_APPROVAL",
        awaiting_approval=True,
        interpreted_intent=detail_pending.review_packet.interpreted_intent,  # type: ignore[union-attr]
        review_packet=detail_pending.review_packet,
        safety_report=detail_pending.review_packet.safety_report,  # type: ignore[union-attr]
    )
    mock_client.approve_mission.return_value = MissionActionData(
        mission_id="MSN-UI-101",
        workflow_status="RUNNING",
        message="Mission approved and dispatched.",
    )
    mock_client.reject_mission.return_value = MissionActionData(
        mission_id="MSN-UI-101",
        workflow_status="REJECTED_BY_OPERATOR",
        message="Mission rejected by operator_1.",
    )
    mock_client.emergency_stop.return_value = MissionActionData(
        mission_id="MSN-UI-101",
        workflow_status="ABORTED",
        message="Emergency stop executed.",
    )
    mock_client.get_latest_telemetry.return_value = TelemetryResponseData(
        mission_id="MSN-UI-101",
        is_simulated=True,
        telemetry=detail_pending.latest_telemetry,  # type: ignore[arg-type]
    )
    mock_client.get_telemetry_history.return_value = TelemetryHistoryData(
        mission_id="MSN-UI-101",
        is_simulated=True,
        count=1,
        snapshots=[
            TelemetryHistoryItemData(
                seq_no=1,
                snapshot_id="s1",
                mission_id="MSN-UI-101",
                snapshot=detail_pending.latest_telemetry,  # type: ignore[arg-type]
            )
        ],
    )
    mock_client.get_mission_audit.return_value = AuditHistoryData(
        mission_id="MSN-UI-101",
        count=1,
        events=[
            AuditEventData(
                seq_no=1,
                event_id="evt1",
                mission_id="MSN-UI-101",
                event_type="SAFETY_EVALUATED",
                actor="safety_gate",
                phase="PENDING_APPROVAL",
                payload={"safety_status": "APPROVED"},
                created_at_utc=now,
            )
        ],
    )

    monkeypatch.setattr("aura.ui.api_client.AuraApiClient", lambda *args, **kwargs: mock_client)
    at = AppTest.from_file(str(UI_ROOT / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception

    # 1. Submit mission from Mission Composer
    submit_btn = next(b for b in at.button if b.label == "Submit Mission to AURA")
    submit_btn.click().run()
    assert not at.exception
    mock_client.submit_mission.assert_called_once()

    # 2. Approve mission from Review & Approval
    approve_btn = next(b for b in at.button if b.label == "Approve & Dispatch Mission")
    approve_btn.click().run()
    assert not at.exception
    mock_client.approve_mission.assert_called_once_with(
        mission_id="MSN-UI-101",
        operator_id="operator_1",
        plan_hash="a" * 64,
        reason="",
    )

    # 3. Reject mission from Review & Approval
    reject_btn = next(b for b in at.button if b.label == "Reject Mission")
    reject_btn.click().run()
    assert not at.exception
    mock_client.reject_mission.assert_called_once()

    # 4. Verify simulated telemetry & audit endpoints rendered cleanly
    mock_client.get_telemetry_history.assert_called()
    mock_client.get_mission_audit.assert_called_with("MSN-UI-101")

    # 5. Switch detail to RUNNING and verify Emergency Stop button triggers backend endpoint
    detail_running = _sample_detail(awaiting_approval=False, phase="RUNNING")
    mock_client.get_mission_detail.return_value = detail_running
    # Navigate to Telemetry & Controls tab/section cleanly (avoiding fragment auto-rerun in Overview)
    at.sidebar.radio[0].set_value("Telemetry & Controls").run()
    estop_btn = next(b for b in at.button if b.label == "EMERGENCY STOP")
    estop_btn.click().run()
    assert not at.exception
    mock_client.emergency_stop.assert_called_once()
    st.cache_resource.clear()
