"""Sidebar navigation, connection health indicators, scenario selector, and operator identity."""

from __future__ import annotations

import streamlit as st

from aura.ui.api_client import HealthData, MissionSummaryData, ScenarioData
from aura.ui.components.status_cards import render_status_badge

NAV_SECTIONS: tuple[str, ...] = (
    "Mission Control (All)",
    "Mission Composer",
    "Mission Review & Approval",
    "Telemetry & Controls",
    "History & Audit Log",
)


def render_sidebar(
    *,
    backend_url: str,
    health: HealthData | None,
    backend_error: str | None,
    scenarios: list[ScenarioData],
    missions: list[MissionSummaryData],
) -> tuple[str, str, str]:
    """Render sidebar controls and return (nav_section, selected_scenario_id, operator_id)."""
    with st.sidebar:
        st.markdown("### AURA Mission Control")
        st.caption(f"Backend: `{backend_url}`")

        st.divider()
        st.markdown("**System Connectivity**")

        if health is not None and backend_error is None:
            render_status_badge("BACKEND: ONLINE", "success")
            sim_tone = (
                "info"
                if health.simulator_status in {"RUNNING", "PAUSED"}
                else ("danger" if health.simulator_status in {"FAILED", "LINK_LOST"} else "success")
            )
            render_status_badge(f"SIMULATOR: {health.simulator_status}", sim_tone)
            ollama_tone = "success" if health.ollama_status == "available" else "warning"
            render_status_badge(f"OLLAMA: {health.ollama_status.upper()}", ollama_tone)
            if health.ollama_models:
                st.caption("Models: " + ", ".join(health.ollama_models[:4]))
            st.caption(f"SQLite DB: `{health.database_status}` | Env: `{health.api_env}`")
        else:
            render_status_badge("BACKEND: OFFLINE", "danger")
            render_status_badge("SIMULATOR: UNKNOWN", "neutral")
            render_status_badge("OLLAMA: UNKNOWN", "neutral")
            if backend_error:
                st.error(backend_error)

        st.divider()
        st.markdown("**Navigation**")
        nav_section = st.radio(
            "Dashboard Section",
            options=list(NAV_SECTIONS),
            key="nav_section",
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("**Mission Context**")
        operator_id = st.text_input(
            "Operator ID",
            key="operator_id",
            help="Operator identity bound to approval, rejection, and control audit events.",
        ).strip() or "operator_1"

        scenario_ids = [s.scenario_id for s in scenarios] or ["harbor_alpha"]
        if st.session_state.get("selected_scenario_id") not in scenario_ids:
            st.session_state["selected_scenario_id"] = scenario_ids[0]
        selected_scenario_id = st.selectbox(
            "Active Scenario",
            options=scenario_ids,
            key="selected_scenario_id",
        )

        if missions:
            mission_options = [m.mission_id for m in missions]
            current_active = st.session_state.get("active_mission_id")
            if current_active not in mission_options:
                current_active = mission_options[0]
                st.session_state["active_mission_id"] = current_active
            st.session_state["sidebar_mission_selector"] = current_active

            def _on_mission_select() -> None:
                st.session_state["active_mission_id"] = st.session_state["sidebar_mission_selector"]

            st.selectbox(
                "Selected Mission",
                options=mission_options,
                key="sidebar_mission_selector",
                on_change=_on_mission_select,
                format_func=lambda mid: next(
                    (f"{m.mission_id} ({m.current_phase})" for m in missions if m.mission_id == mid),
                    mid,
                ),
            )

        if st.button("Refresh Status", width="stretch"):
            st.rerun()

    return nav_section, selected_scenario_id, operator_id
