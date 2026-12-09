"""AURA Streamlit Operator Dashboard entry point (HTTP-only client)."""

from __future__ import annotations

import streamlit as st

from aura.ui.api_client import (
    AuraApiClient,
    AuraApiClientError,
    HealthData,
    MissionDetailData,
    MissionSummaryData,
    ScenarioData,
)
from aura.ui.components import (
    inject_dark_theme_css,
    render_audit_log,
    render_mission_composer,
    render_mission_review,
    render_sidebar,
    render_telemetry_panel,
)
from aura.ui.config import UISettings, get_ui_settings


@st.cache_resource
def _get_api_client(base_url: str, request_timeout_s: float, submit_timeout_s: float) -> AuraApiClient:
    return AuraApiClient(
        base_url=base_url,
        timeout_s=request_timeout_s,
        submit_timeout_s=submit_timeout_s,
    )


def _init_session_state(settings: UISettings) -> None:
    if "operator_id" not in st.session_state:
        st.session_state["operator_id"] = settings.default_operator_id
    if "nav_section" not in st.session_state:
        st.session_state["nav_section"] = "Mission Control (All)"
    if "active_mission_id" not in st.session_state:
        st.session_state["active_mission_id"] = None


def main() -> None:
    """Render the AURA Mission Control Streamlit application."""
    settings = get_ui_settings()
    st.set_page_config(
        page_title=settings.page_title,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_dark_theme_css()
    _init_session_state(settings)

    client = _get_api_client(
        settings.backend_url,
        settings.request_timeout_s,
        settings.submit_timeout_s,
    )

    health: HealthData | None = None
    backend_error: str | None = None
    scenarios: list[ScenarioData] = []
    missions: list[MissionSummaryData] = []

    try:
        health = client.get_health()
        scenarios = client.list_scenarios().scenarios
        missions = client.list_missions(limit=50).missions
    except AuraApiClientError as exc:
        backend_error = str(exc)

    nav_section, selected_scenario_id, operator_id = render_sidebar(
        backend_url=settings.backend_url,
        health=health,
        backend_error=backend_error,
        scenarios=scenarios,
        missions=missions,
    )

    st.markdown(
        """
        <div class="aura-header-bar">
            <p class="aura-header-title">AURA — Autonomous Mission Management & Decision Engine</p>
            <p class="aura-header-sub">
                Offline Neuro-Symbolic UAV Mission Control | Deterministic Safety Gate | Simulated Execution
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if backend_error is not None:
        st.error(
            f"Backend unavailable ({backend_error}). Start FastAPI with "
            "`uvicorn aura.api.app:app --host 127.0.0.1 --port 8000` and click Refresh Status."
        )

    selected_scenario = next(
        (s for s in scenarios if s.scenario_id == selected_scenario_id),
        None,
    )

    active_mission_id: str | None = st.session_state.get("active_mission_id")
    active_detail: MissionDetailData | None = None
    if active_mission_id and backend_error is None:
        try:
            active_detail = client.get_mission_detail(active_mission_id)
        except AuraApiClientError as exc:
            st.warning(f"Could not load mission '{active_mission_id}': {exc}")

    if nav_section == "Mission Control (All)":
        tab_comp, tab_rev, tab_tel, tab_aud = st.tabs(
            [
                "1. Mission Composer",
                "2. Review & Approval",
                "3. Live Telemetry & Controls",
                "4. History & Audit Log",
            ]
        )
        with tab_comp:
            render_mission_composer(
                client,
                scenario_id=selected_scenario_id,
                operator_id=operator_id,
                scenario=selected_scenario,
                backend_online=(backend_error is None),
            )
        with tab_rev:
            render_mission_review(
                client,
                detail=active_detail,
                scenario=selected_scenario,
                operator_id=operator_id,
            )
        with tab_tel:
            render_telemetry_panel(
                client,
                detail=active_detail,
                scenario=selected_scenario,
                operator_id=operator_id,
                refresh_interval_s=settings.telemetry_refresh_interval_s,
            )
        with tab_aud:
            render_audit_log(
                client,
                missions=missions,
                active_mission_id=active_mission_id,
            )
    elif nav_section == "Mission Composer":
        render_mission_composer(
            client,
            scenario_id=selected_scenario_id,
            operator_id=operator_id,
            scenario=selected_scenario,
            backend_online=(backend_error is None),
        )
    elif nav_section == "Mission Review & Approval":
        render_mission_review(
            client,
            detail=active_detail,
            scenario=selected_scenario,
            operator_id=operator_id,
        )
    elif nav_section == "Telemetry & Controls":
        render_telemetry_panel(
            client,
            detail=active_detail,
            scenario=selected_scenario,
            operator_id=operator_id,
            refresh_interval_s=settings.telemetry_refresh_interval_s,
        )
    elif nav_section == "History & Audit Log":
        render_audit_log(
            client,
            missions=missions,
            active_mission_id=active_mission_id,
        )


if __name__ == "__main__":
    main()
