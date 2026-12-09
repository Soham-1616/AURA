"""Section F: Mission History and Chronological Append-Only Audit Log."""

from __future__ import annotations

import json
from typing import Any

import streamlit as st

from aura.ui.api_client import (
    AuditEventData,
    AuraApiClient,
    AuraApiClientError,
    MissionSummaryData,
)


def format_mission_history_rows(missions: list[MissionSummaryData]) -> list[dict[str, Any]]:
    """Format backend MissionSummaryData records into clean table rows."""
    return [
        {
            "Mission ID": m.mission_id,
            "Scenario": m.scenario_id,
            "Objective": m.goal_type,
            "Safety": m.safety_status,
            "Phase": m.current_phase,
            "Approved": "Yes" if m.operator_approved else "No",
            "Approved By": m.approved_by or "-",
            "Plan Hash (Prefix)": m.plan_hash[:12] + "...",
            "Created (UTC)": m.created_at_utc.strftime("%Y-%m-%d %H:%M:%S"),
        }
        for m in missions
    ]


def format_audit_rows(events: list[AuditEventData]) -> list[dict[str, Any]]:
    """Format chronological AuditEventData records into structured table rows."""
    return [
        {
            "Seq": e.seq_no,
            "Timestamp (UTC)": e.created_at_utc.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "Event Type": e.event_type,
            "Actor": e.actor,
            "Phase": e.phase or "-",
            "Details": json.dumps(e.payload, sort_keys=True) if e.payload else "{}",
        }
        for e in events
    ]


def render_audit_log(
    client: AuraApiClient,
    *,
    missions: list[MissionSummaryData],
    active_mission_id: str | None,
) -> None:
    """Render mission history and chronological audit events fetched from FastAPI."""
    st.subheader("Mission History & Audit Trail")

    if not missions:
        st.info("No missions recorded in the audit database yet.")
        return

    st.markdown("#### Persisted Mission History")
    st.dataframe(format_mission_history_rows(missions), width="stretch", hide_index=True)

    mission_ids = [m.mission_id for m in missions]
    default_idx = (
        mission_ids.index(active_mission_id)
        if active_mission_id in mission_ids
        else 0
    )
    selected_id = st.selectbox(
        "Inspect Chronological Audit Events For Mission",
        options=mission_ids,
        index=default_idx,
        key="audit_inspect_mission_id",
    )

    if st.button("Load Selected Mission into Workspace", key="load_audit_mission_btn"):
        st.session_state["active_mission_id"] = selected_id
        st.rerun()

    try:
        audit_resp = client.get_mission_audit(selected_id)
        st.markdown(f"#### Audit Events for `{selected_id}` ({audit_resp.count} events)")
        st.dataframe(
            format_audit_rows(audit_resp.events),
            width="stretch",
            hide_index=True,
        )
    except AuraApiClientError as exc:
        st.error(f"Failed to load audit trail for `{selected_id}`: {exc}")
