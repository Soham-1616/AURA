"""Section B: Natural-language Mission Composer component."""

from __future__ import annotations

import streamlit as st

from aura.ui.api_client import (
    AuraApiClient,
    AuraApiClientError,
    MissionSubmitData,
    ScenarioData,
)
from aura.ui.components.status_cards import render_status_badge

EXAMPLE_MISSIONS: list[tuple[str, str]] = [
    (
        "Valid Inspection (Sector Alpha)",
        "Inspect Sector Alpha at 50 meters altitude, hover for 60 seconds and return home.",
    ),
    (
        "Short Buoy Check (Sector Bravo)",
        "Inspect Sector Bravo at 40 meters altitude, hover for 20 seconds and return home.",
    ),
    (
        "Safety Ceiling Breach (115m)",
        "Inspect Sector Alpha at 115 meters altitude, hover for 30 seconds and return home.",
    ),
    (
        "Missing Altitude (Clarification)",
        "Inspect Sector Alpha and return home.",
    ),
]


def _render_submission_outcome(res: MissionSubmitData) -> None:
    st.markdown("#### Interpretation & Workflow Result")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.caption("Mission ID")
        st.code(res.mission_id, language=None)
    with c2:
        st.caption("Parse Status")
        tone = (
            "success"
            if res.parse_status == "PARSED"
            else ("warning" if res.parse_status == "CLARIFICATION_NEEDED" else "danger")
        )
        render_status_badge(res.parse_status, tone)
    with c3:
        st.caption("Workflow Status")
        wf_tone = (
            "info"
            if res.awaiting_approval
            else ("danger" if "REJECT" in res.workflow_status or "FAIL" in res.workflow_status else "warning")
        )
        render_status_badge(res.workflow_status, wf_tone)

    if res.parse_status == "CLARIFICATION_NEEDED":
        st.warning("Additional mission details are required before planning:")
        if res.missing_fields:
            st.caption("Missing fields: " + ", ".join(f"`{f}`" for f in res.missing_fields))
        for question in res.clarification_questions:
            st.markdown(f"- {question}")

    if res.error_message and res.parse_status != "CLARIFICATION_NEEDED":
        st.error(res.error_message)

    if res.interpreted_intent is not None:
        intent = res.interpreted_intent
        st.success(
            f"Interpreted intent: **{intent.goal_type}** -> "
            f"`{intent.target_sector or f'({intent.target_lat_deg}, {intent.target_lon_deg})'}` "
            f"at **{intent.requested_altitude_m:.1f} m** (hover `{intent.inspect_duration_s:.0f} s`, "
            f"RTB=`{intent.return_to_base}`)."
        )

    if res.awaiting_approval:
        st.info(
            "Safety validation passed. Proceed to **Mission Review & Approval** to inspect the route, "
            "energy breakdown, and SHA-256 plan hash before approving execution."
        )


def render_mission_composer(
    client: AuraApiClient,
    *,
    scenario_id: str,
    operator_id: str,
    scenario: ScenarioData | None,
    backend_online: bool,
) -> None:
    """Render the Mission Composer section and submit instructions to FastAPI."""
    st.subheader("Mission Composer")

    if scenario is not None:
        sector_names = ", ".join(s.sector_id for s in scenario.sectors) or "none"
        st.caption(
            f"Scenario `{scenario.scenario_id}` | Sectors: `{sector_names}` | "
            f"Altitude limits: `{scenario.altitude_restrictions.min_altitude_m:.0f}–"
            f"{scenario.altitude_restrictions.max_altitude_m:.0f} m`"
        )

    if "composer_instruction" not in st.session_state:
        st.session_state["composer_instruction"] = EXAMPLE_MISSIONS[0][1]

    st.caption("Example Mission Templates")
    btn_cols = st.columns(len(EXAMPLE_MISSIONS))
    for idx, (label, text) in enumerate(EXAMPLE_MISSIONS):
        with btn_cols[idx]:
            if st.button(label, key=f"example_btn_{idx}", width="stretch"):
                st.session_state["composer_instruction"] = text
                st.rerun()

    instruction = st.text_area(
        "Natural-Language Mission Instruction",
        key="composer_instruction",
        height=100,
        placeholder="e.g., Inspect Sector Alpha at 50 meters altitude, hover for 60 seconds and return home.",
    )

    col_bat, col_submit = st.columns([2, 1])
    with col_bat:
        initial_battery_pct = st.slider(
            "Simulated Initial Battery (%)",
            min_value=10.0,
            max_value=100.0,
            value=100.0,
            step=5.0,
            help="Lower this value to verify deterministic low-battery safety gate rejection.",
        )
    with col_submit:
        st.markdown("<div style='height: 26px'></div>", unsafe_allow_html=True)
        submitted = st.button(
            "Submit Mission to AURA",
            type="primary",
            disabled=not backend_online,
            width="stretch",
        )

    if submitted:
        if not instruction.strip():
            st.error("Please enter a mission instruction before submitting.")
        else:
            try:
                with st.spinner("Interpreting mission via Ollama and running deterministic planning & safety gate..."):
                    result = client.submit_mission(
                        instruction=instruction.strip(),
                        scenario_id=scenario_id,
                        operator_id=operator_id,
                        initial_battery_pct=float(initial_battery_pct),
                    )
                st.session_state["last_submit_response"] = result
                if result.review_packet is not None or result.safety_report is not None:
                    st.session_state["active_mission_id"] = result.mission_id
                    st.rerun()
            except AuraApiClientError as exc:
                st.error(f"Mission submission failed: {exc}")

    last_res: MissionSubmitData | None = st.session_state.get("last_submit_response")
    if last_res is not None:
        _render_submission_outcome(last_res)
