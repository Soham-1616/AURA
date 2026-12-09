"""Section E: Simulated UAV Telemetry Dashboard, Charts, and Execution Controls."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from aura.ui.api_client import (
    AuraApiClient,
    AuraApiClientError,
    MissionDetailData,
    ScenarioData,
    TelemetryHistoryItemData,
    TelemetrySnapshotData,
)
from aura.ui.components.route_map import render_route_map
from aura.ui.components.status_cards import (
    render_kpi_cards,
    render_simulation_banner,
    render_status_badge,
)


def build_telemetry_charts(
    history_snapshots: list[TelemetryHistoryItemData],
) -> tuple[go.Figure, go.Figure]:
    """Build Plotly dark altitude and battery time-series figures from simulated telemetry."""
    times = [item.snapshot.sim_elapsed_s for item in history_snapshots]
    altitudes = [item.snapshot.altitude_m for item in history_snapshots]
    batteries = [item.snapshot.battery_pct for item in history_snapshots]

    alt_fig = go.Figure(
        go.Scatter(
            x=times,
            y=altitudes,
            mode="lines+markers",
            name="Altitude (m)",
            line=dict(color="#38BDF8", width=2),
            marker=dict(size=4),
        )
    )
    alt_fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#0B1120",
        title="Simulated Altitude Profile (m)",
        xaxis_title="Simulated Time (s)",
        yaxis_title="Altitude (m)",
        height=270,
        margin=dict(l=40, r=20, t=42, b=36),
    )

    bat_fig = go.Figure(
        go.Scatter(
            x=times,
            y=batteries,
            mode="lines+markers",
            name="Battery (%)",
            line=dict(color="#10B981", width=2),
            marker=dict(size=4),
        )
    )
    bat_fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#0B1120",
        title="Simulated Battery Remaining (%)",
        xaxis_title="Simulated Time (s)",
        yaxis_title="Battery (%)",
        yaxis_range=[0, 105],
        height=270,
        margin=dict(l=40, r=20, t=42, b=36),
    )

    return alt_fig, bat_fig


def _render_telemetry_metrics(tel: TelemetrySnapshotData, mission_status: str) -> None:
    pos_str = f"({tel.east_m:.1f}, {tel.north_m:.1f}) m"
    lat_lon_str = (
        f"({tel.lat_deg:.5f}, {tel.lon_deg:.5f})"
        if tel.lat_deg is not None and tel.lon_deg is not None
        else "GPS LOST"
    )
    render_kpi_cards(
        [
            ("ENU Position", pos_str),
            ("Altitude", f"{tel.altitude_m:.1f} m"),
            ("Ground Speed", f"{tel.ground_speed_mps:.1f} m/s"),
            ("Heading", f"{tel.heading_deg:.1f} deg"),
            ("Battery", f"{tel.battery_pct:.1f}%"),
        ]
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.caption("Execution Phase")
        tone = (
            "info"
            if tel.phase == "RUNNING"
            else ("success" if tel.phase == "COMPLETED" else ("warning" if tel.phase == "PAUSED" else "danger"))
        )
        render_status_badge(tel.phase, tone)
    with c2:
        st.caption("Telemetry Link")
        link_label = "LINK OK" if (tel.link_ok and not tel.is_stale) else "LINK LOST / STALE"
        render_status_badge(link_label, "success" if (tel.link_ok and not tel.is_stale) else "danger")
    with c3:
        st.caption("GPS Fix (Simulated)")
        render_status_badge(
            f"VALID {lat_lon_str}" if tel.gps_fix_valid else "NO FIX",
            "success" if tel.gps_fix_valid else "danger",
        )
    with c4:
        st.caption("Mission Status / Clock")
        st.markdown(f"`{mission_status}` | `t={tel.sim_elapsed_s:.1f}s` | WP `{tel.current_waypoint_index}`")

    if tel.active_faults:
        st.error("Active Simulated Faults: " + ", ".join(tel.active_faults))
    if tel.status_message:
        st.caption(f"Simulator Status: {tel.status_message}")


def _render_controls(
    client: AuraApiClient,
    mission_id: str,
    phase: str,
    operator_id: str,
) -> None:
    st.markdown("#### Execution Controls")
    c_pause, c_resume, c_stop, c_estop = st.columns(4)

    with c_pause:
        if st.button(
            "Pause",
            disabled=phase != "RUNNING",
            key=f"ctrl_pause_{mission_id}",
            width="stretch",
        ):
            try:
                res = client.pause_mission(mission_id, operator_id)
                st.info(res.message)
                st.rerun()
            except AuraApiClientError as exc:
                st.error(f"Pause failed: {exc}")

    with c_resume:
        if st.button(
            "Resume",
            disabled=phase != "PAUSED",
            key=f"ctrl_resume_{mission_id}",
            width="stretch",
        ):
            try:
                res = client.resume_mission(mission_id, operator_id)
                st.success(res.message)
                st.rerun()
            except AuraApiClientError as exc:
                st.error(f"Resume failed: {exc}")

    with c_stop:
        if st.button(
            "Stop Mission",
            disabled=phase not in {"RUNNING", "PAUSED"},
            key=f"ctrl_stop_{mission_id}",
            width="stretch",
        ):
            try:
                res = client.stop_mission(mission_id, operator_id)
                st.warning(res.message)
                st.rerun()
            except AuraApiClientError as exc:
                st.error(f"Stop failed: {exc}")

    with c_estop:
        if st.button(
            "EMERGENCY STOP",
            type="primary",
            disabled=phase not in {"RUNNING", "PAUSED", "LINK_LOST", "MISSION_LOADED"},
            key=f"ctrl_estop_{mission_id}",
            width="stretch",
        ):
            try:
                res = client.emergency_stop(
                    mission_id,
                    operator_id,
                    reason="Operator triggered EMERGENCY STOP from dashboard",
                )
                st.error(res.message)
                st.rerun()
            except AuraApiClientError as exc:
                st.error(f"Emergency stop failed: {exc}")


def render_telemetry_panel(
    client: AuraApiClient,
    *,
    detail: MissionDetailData | None,
    scenario: ScenarioData | None,
    operator_id: str,
    refresh_interval_s: float = 1.5,
) -> None:
    """Render live simulated telemetry, charts, map tracking, and execution controls."""
    st.subheader("Simulated UAV Telemetry & Execution Monitor")
    render_simulation_banner()

    if detail is None:
        st.info("Select or submit a mission to monitor simulated telemetry.")
        return

    mission_id = detail.mission_id
    waypoints = detail.planned_mission.waypoints if detail.planned_mission else []
    is_active = detail.current_phase in {"RUNNING", "PAUSED"}

    def _draw_live_body() -> None:
        latest_tel: TelemetrySnapshotData | None = None
        history_items: list[TelemetryHistoryItemData] = []
        current_phase = detail.current_phase
        mission_status = detail.workflow_status

        try:
            fresh_detail = client.get_mission_detail(mission_id)
            current_phase = fresh_detail.current_phase
            mission_status = fresh_detail.workflow_status
            latest_tel = fresh_detail.latest_telemetry
        except AuraApiClientError as exc:
            st.warning(f"Telemetry refresh warning: {exc}")
            latest_tel = detail.latest_telemetry

        if latest_tel is None:
            try:
                tel_resp = client.get_latest_telemetry(mission_id)
                latest_tel = tel_resp.telemetry
            except AuraApiClientError:
                latest_tel = None

        try:
            hist_resp = client.get_telemetry_history(mission_id)
            history_items = hist_resp.snapshots
        except AuraApiClientError:
            history_items = []

        if latest_tel is None:
            st.info(
                f"Mission `{mission_id}` has not started simulated execution yet "
                f"(current phase: `{current_phase}`)."
            )
            return

        _render_telemetry_metrics(latest_tel, mission_status)
        _render_controls(client, mission_id, latest_tel.phase, operator_id)

        col_map, col_charts = st.columns([3, 2])
        with col_map:
            render_route_map(
                scenario=scenario,
                waypoints=waypoints,
                telemetry=latest_tel,
                history_snapshots=history_items,
                chart_key=f"telemetry_map_{mission_id}",
            )
        with col_charts:
            if history_items:
                alt_fig, bat_fig = build_telemetry_charts(history_items)
                st.plotly_chart(alt_fig, width="stretch", key=f"alt_chart_{mission_id}")
                st.plotly_chart(bat_fig, width="stretch", key=f"bat_chart_{mission_id}")
            else:
                st.info("Telemetry time-series charts populate once simulation steps begin.")

    if is_active:
        @st.fragment(run_every=refresh_interval_s)
        def _live_fragment() -> None:
            st.caption(f"Auto-refreshing simulated telemetry every {refresh_interval_s:.1f}s")
            _draw_live_body()

        _live_fragment()
    else:
        _draw_live_body()
