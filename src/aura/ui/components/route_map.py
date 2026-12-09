"""Interactive Plotly ENU route, obstacle, sector, and live simulated UAV map."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from aura.ui.api_client import (
    ScenarioData,
    TelemetryHistoryItemData,
    TelemetrySnapshotData,
    WaypointData,
)


def build_route_figure(
    scenario: ScenarioData | None,
    waypoints: list[WaypointData],
    telemetry: TelemetrySnapshotData | None = None,
    history_snapshots: list[TelemetryHistoryItemData] | None = None,
) -> go.Figure:
    """Build a dark Plotly 2D ENU map using actual backend scenario and waypoint data."""
    fig = go.Figure()

    if scenario is not None:
        b = scenario.boundaries_enu
        # 1. Scenario bounds rectangle
        fig.add_trace(
            go.Scatter(
                x=[b.min_east_m, b.max_east_m, b.max_east_m, b.min_east_m, b.min_east_m],
                y=[b.min_north_m, b.min_north_m, b.max_north_m, b.max_north_m, b.min_north_m],
                mode="lines",
                name="Scenario Boundary",
                line=dict(color="#475569", width=1.5, dash="dash"),
                hoverinfo="skip",
            )
        )

        # 2. No-go zones
        for zone in scenario.no_go_zones:
            if not zone.polygon_enu:
                continue
            xs = [pt[0] for pt in zone.polygon_enu] + [zone.polygon_enu[0][0]]
            ys = [pt[1] for pt in zone.polygon_enu] + [zone.polygon_enu[0][1]]
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    fill="toself",
                    fillcolor="rgba(239, 68, 68, 0.25)",
                    line=dict(color="#EF4444", width=2),
                    name=f"No-Go: {zone.zone_id} ({zone.min_altitude_m:.0f}-{zone.max_altitude_m:.0f}m)",
                    text=f"{zone.zone_id}: {zone.description}",
                    hoverinfo="text+name",
                )
            )

        # 3. Named sectors
        if scenario.sectors:
            fig.add_trace(
                go.Scatter(
                    x=[s.east_m for s in scenario.sectors],
                    y=[s.north_m for s in scenario.sectors],
                    mode="markers+text",
                    name="Named Sectors",
                    marker=dict(symbol="diamond", size=11, color="#38BDF8", line=dict(width=1, color="#E0F2FE")),
                    text=[s.sector_id for s in scenario.sectors],
                    textposition="top center",
                    hovertext=[
                        f"{s.sector_id} (E={s.east_m:.1f}m, N={s.north_m:.1f}m, rec={s.recommended_alt_m:.0f}m)"
                        for s in scenario.sectors
                    ],
                    hoverinfo="text",
                )
            )

        # 4. Home base
        fig.add_trace(
            go.Scatter(
                x=[scenario.home_base_enu[0]],
                y=[scenario.home_base_enu[1]],
                mode="markers+text",
                name="Home Base",
                marker=dict(symbol="square", size=12, color="#10B981", line=dict(width=1.5, color="#ECFDF5")),
                text=["HOME"],
                textposition="bottom center",
                hovertext=f"Home Base (E={scenario.home_base_enu[0]:.1f}m, N={scenario.home_base_enu[1]:.1f}m)",
                hoverinfo="text",
            )
        )

    # 5. Planned route waypoints
    if waypoints:
        fig.add_trace(
            go.Scatter(
                x=[wp.east_m for wp in waypoints],
                y=[wp.north_m for wp in waypoints],
                mode="lines+markers",
                name="Planned Route",
                line=dict(color="#22D3EE", width=2.5),
                marker=dict(size=8, color="#06B6D4", line=dict(width=1, color="#ECFEFF")),
                hovertext=[
                    (
                        f"Step {wp.step}: {wp.action}<br>"
                        f"ENU: ({wp.east_m:.1f}m, {wp.north_m:.1f}m, alt={wp.altitude_m:.1f}m)"
                        + (f"<br>WGS84: ({wp.lat_deg:.6f}, {wp.lon_deg:.6f})" if wp.lat_deg is not None else "")
                    )
                    for wp in waypoints
                ],
                hoverinfo="text",
            )
        )

    # 6. Simulated flight trace
    if history_snapshots:
        fig.add_trace(
            go.Scatter(
                x=[item.snapshot.east_m for item in history_snapshots],
                y=[item.snapshot.north_m for item in history_snapshots],
                mode="lines",
                name="Simulated Flight Track",
                line=dict(color="#FBBF24", width=2, dash="dot"),
            )
        )

    # 7. Current simulated UAV pose
    if telemetry is not None:
        fig.add_trace(
            go.Scatter(
                x=[telemetry.east_m],
                y=[telemetry.north_m],
                mode="markers+text",
                name="Simulated UAV Position",
                marker=dict(symbol="star", size=16, color="#F59E0B", line=dict(width=1.5, color="#FEF3C7")),
                text=[f"UAV ({telemetry.altitude_m:.1f}m)"],
                textposition="top right",
                hovertext=(
                    f"SIMULATED UAV ({telemetry.phase})<br>"
                    f"ENU: ({telemetry.east_m:.1f}m, {telemetry.north_m:.1f}m, {telemetry.altitude_m:.1f}m)<br>"
                    f"Battery: {telemetry.battery_pct:.1f}% | Speed: {telemetry.ground_speed_mps:.1f} m/s"
                ),
                hoverinfo="text",
            )
        )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#0B1120",
        title="2D Mission Route & Airspace Map (Local ENU Meters)",
        xaxis_title="East (m)",
        yaxis_title="North (m)",
        yaxis_scaleanchor="x",
        yaxis_scaleratio=1,
        height=470,
        margin=dict(l=40, r=20, t=48, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="left", x=0),
    )
    return fig


def render_route_map(
    scenario: ScenarioData | None,
    waypoints: list[WaypointData],
    telemetry: TelemetrySnapshotData | None = None,
    history_snapshots: list[TelemetryHistoryItemData] | None = None,
    *,
    chart_key: str = "route_map_chart",
) -> None:
    """Render the interactive Plotly ENU route map inside Streamlit."""
    fig = build_route_figure(
        scenario=scenario,
        waypoints=waypoints,
        telemetry=telemetry,
        history_snapshots=history_snapshots,
    )
    st.plotly_chart(fig, width="stretch", key=chart_key)
