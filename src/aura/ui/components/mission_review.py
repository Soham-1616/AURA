"""Section C: Mission Review, Safety Gate Inspection, and Human Approval Controls."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from aura.ui.api_client import (
    AuraApiClient,
    AuraApiClientError,
    MissionDetailData,
    ScenarioData,
)
from aura.ui.components.route_map import render_route_map
from aura.ui.components.status_cards import render_kpi_cards, render_status_badge


def extract_review_summary(detail: MissionDetailData) -> dict[str, Any]:
    """Extract normalized display attributes from a backend MissionDetailData response."""
    packet = detail.review_packet
    planned = detail.planned_mission
    intent = (
        packet.interpreted_intent
        if packet is not None
        else (planned.intent if planned is not None else None)
    )
    waypoints = (
        packet.waypoints
        if packet is not None
        else (planned.waypoints if planned is not None else [])
    )
    energy = (
        packet.energy_report
        if packet is not None
        else (planned.energy_report if planned is not None else None)
    )
    safety = (
        packet.safety_report
        if packet is not None
        else (planned.safety_report if planned is not None else None)
    )
    total_distance_m = (
        packet.total_distance_m
        if packet is not None
        else (planned.total_distance_m if planned is not None else 0.0)
    )
    estimated_duration_s = (
        packet.estimated_duration_s
        if packet is not None
        else (planned.estimated_duration_s if planned is not None else 0.0)
    )
    plan_hash = (
        packet.plan_hash
        if packet is not None
        else (planned.plan_hash if planned is not None else detail.plan_hash)
    )

    target_display = "N/A"
    if intent is not None:
        target_display = (
            intent.target_sector
            if intent.target_sector is not None
            else f"({intent.target_lat_deg}, {intent.target_lon_deg})"
        )

    return {
        "mission_id": detail.mission_id,
        "original_instruction": packet.original_instruction if packet is not None else None,
        "goal_type": intent.goal_type if intent is not None else "N/A",
        "target_display": target_display,
        "requested_altitude_m": intent.requested_altitude_m if intent is not None else None,
        "inspect_duration_s": intent.inspect_duration_s if intent is not None else None,
        "return_to_base": intent.return_to_base if intent is not None else None,
        "waypoints": waypoints,
        "total_distance_m": total_distance_m,
        "estimated_duration_s": estimated_duration_s,
        "energy_report": energy,
        "safety_report": safety,
        "plan_hash": plan_hash,
    }


def render_mission_review(
    client: AuraApiClient,
    *,
    detail: MissionDetailData | None,
    scenario: ScenarioData | None,
    operator_id: str,
) -> None:
    """Render backend-validated mission review, route map, safety report, and approval actions."""
    st.subheader("Mission Review, Route & Safety Gate")

    if detail is None:
        st.info("No mission selected. Submit a mission in the Composer or pick one from the sidebar.")
        return

    summary = extract_review_summary(detail)
    safety = summary["safety_report"]
    energy = summary["energy_report"]
    waypoints = summary["waypoints"]

    # Header status row
    h1, h2, h3 = st.columns(3)
    with h1:
        st.caption("Mission ID")
        st.code(detail.mission_id, language=None)
    with h2:
        st.caption("Safety Verdict")
        safety_status = safety.status if safety is not None else "UNKNOWN"
        render_status_badge(
            safety_status,
            "success" if safety_status == "APPROVED" else "danger",
        )
    with h3:
        st.caption("Lifecycle Phase")
        phase_tone = (
            "info"
            if detail.awaiting_approval or detail.current_phase == "RUNNING"
            else (
                "success"
                if detail.current_phase in {"APPROVED", "COMPLETED"}
                else ("danger" if detail.current_phase in {"REJECTED", "FAILED", "LINK_LOST", "ABORTED"} else "neutral")
            )
        )
        render_status_badge(detail.current_phase, phase_tone)

    if summary["original_instruction"]:
        st.caption("Original Operator Instruction")
        st.info(summary["original_instruction"])

    # KPI summary cards
    alt_str = (
        f"{summary['requested_altitude_m']:.1f} m"
        if summary["requested_altitude_m"] is not None
        else "N/A"
    )
    dur_str = (
        f"{summary['inspect_duration_s']:.0f} s"
        if summary["inspect_duration_s"] is not None
        else "N/A"
    )
    render_kpi_cards(
        [
            ("Objective", str(summary["goal_type"])),
            ("Target", str(summary["target_display"])),
            ("Cruise Altitude", alt_str),
            ("Inspect Hover", dur_str),
            ("Return to Base", str(summary["return_to_base"])),
        ]
    )

    rem_pct = f"{energy.estimated_remaining_pct:.2f}%" if energy is not None else "N/A"
    req_pct = f"{energy.total_required_pct:.2f}%" if energy is not None else "N/A"
    render_kpi_cards(
        [
            ("Total Distance", f"{summary['total_distance_m']:.1f} m"),
            ("Est. Flight Time", f"{summary['estimated_duration_s']:.1f} s"),
            ("Est. Energy Used", req_pct),
            ("Remaining Battery", rem_pct),
            ("Waypoints", str(len(waypoints))),
        ]
    )

    # Interactive Plotly route + no-go map
    render_route_map(
        scenario=scenario,
        waypoints=waypoints,
        telemetry=detail.latest_telemetry,
        chart_key=f"review_map_{detail.mission_id}",
    )

    # Energy & Waypoint tabs
    tab_safety, tab_energy, tab_waypoints = st.tabs(
        ["Deterministic Safety Rules", "Segmented Energy Report", "Planned Waypoints"]
    )

    with tab_safety:
        if safety is not None:
            if safety.blocking_reasons:
                for reason in safety.blocking_reasons:
                    st.error(reason)
            safety_rows = [
                {
                    "Rule ID": r.rule_id,
                    "Status": "PASS" if r.passed else "FAIL",
                    "Measured": str(r.measured_value),
                    "Threshold": str(r.threshold),
                    "Reason": r.reason,
                }
                for r in safety.rules
            ]
            st.dataframe(safety_rows, width="stretch", hide_index=True)
        else:
            st.warning("No safety report available.")

    with tab_energy:
        if energy is not None:
            energy_rows = [
                {"Phase": "Takeoff", "Consumption (%)": energy.takeoff_pct},
                {"Phase": "Climb", "Consumption (%)": energy.climb_pct},
                {"Phase": "Outbound Cruise", "Consumption (%)": energy.outbound_cruise_pct},
                {"Phase": "Inspect Hover", "Consumption (%)": energy.inspect_hover_pct},
                {"Phase": "Return Cruise", "Consumption (%)": energy.return_cruise_pct},
                {"Phase": "Descent", "Consumption (%)": energy.descent_pct},
                {"Phase": "Landing", "Consumption (%)": energy.landing_pct},
                {"Phase": "Total Required", "Consumption (%)": energy.total_required_pct},
                {"Phase": "Initial Battery", "Consumption (%)": energy.initial_battery_pct},
                {"Phase": "Estimated Remaining", "Consumption (%)": energy.estimated_remaining_pct},
                {"Phase": "Minimum Reserve", "Consumption (%)": energy.min_reserve_pct},
            ]
            st.dataframe(energy_rows, width="stretch", hide_index=True)
        else:
            st.warning("No energy report available.")

    with tab_waypoints:
        if waypoints:
            wp_rows = [
                {
                    "Step": wp.step,
                    "Action": wp.action,
                    "East (m)": wp.east_m,
                    "North (m)": wp.north_m,
                    "Alt (m)": wp.altitude_m,
                    "Lat": wp.lat_deg,
                    "Lon": wp.lon_deg,
                    "Hold (s)": wp.hold_duration_s,
                    "Speed (m/s)": wp.speed_mps,
                }
                for wp in waypoints
            ]
            st.dataframe(wp_rows, width="stretch", hide_index=True)
        else:
            st.info("No waypoints generated.")

    # SHA-256 Plan Hash
    st.caption("SHA-256 Plan Hash (Approval Integrity Binding)")
    safe_hash = html.escape(summary["plan_hash"] or "N/A")
    st.markdown(f'<div class="aura-hash-box">{safe_hash}</div>', unsafe_allow_html=True)

    # Human Approval Gate Controls
    st.divider()
    st.markdown("#### Human-in-the-Loop Approval Gate")

    if detail.operator_approved:
        st.success(
            f"Approved by `{detail.approved_by}` at `{detail.approved_at_utc}`."
        )
    elif detail.awaiting_approval and summary["plan_hash"]:
        reason_input = st.text_input(
            "Approval / Rejection Note",
            key=f"approval_reason_{detail.mission_id}",
            placeholder="Optional note for approval, or required reason if rejecting...",
        )
        col_approve, col_reject = st.columns(2)
        with col_approve:
            if st.button(
                "Approve & Dispatch Mission",
                type="primary",
                key=f"approve_btn_{detail.mission_id}",
                width="stretch",
            ):
                try:
                    action_res = client.approve_mission(
                        mission_id=detail.mission_id,
                        operator_id=operator_id,
                        plan_hash=summary["plan_hash"],
                        reason=reason_input.strip(),
                    )
                    st.success(action_res.message)
                    st.rerun()
                except AuraApiClientError as exc:
                    st.error(f"Approval failed: {exc}")
        with col_reject:
            if st.button(
                "Reject Mission",
                key=f"reject_btn_{detail.mission_id}",
                width="stretch",
            ):
                try:
                    action_res = client.reject_mission(
                        mission_id=detail.mission_id,
                        operator_id=operator_id,
                        reason=reason_input.strip() or "Rejected by operator from dashboard",
                    )
                    st.warning(action_res.message)
                    st.rerun()
                except AuraApiClientError as exc:
                    st.error(f"Rejection failed: {exc}")
    else:
        st.info(
            f"Approval controls are locked because mission status is `{detail.current_phase}` "
            f"(workflow: `{detail.workflow_status}`)."
        )
