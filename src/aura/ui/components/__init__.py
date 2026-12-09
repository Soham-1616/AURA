"""Modular Streamlit UI components for AURA Mission Control."""

from aura.ui.components.audit_log import format_audit_rows, format_mission_history_rows, render_audit_log
from aura.ui.components.mission_composer import EXAMPLE_MISSIONS, render_mission_composer
from aura.ui.components.mission_review import extract_review_summary, render_mission_review
from aura.ui.components.route_map import build_route_figure, render_route_map
from aura.ui.components.sidebar import NAV_SECTIONS, render_sidebar
from aura.ui.components.status_cards import (
    inject_dark_theme_css,
    render_kpi_cards,
    render_simulation_banner,
    render_status_badge,
)
from aura.ui.components.telemetry_panel import build_telemetry_charts, render_telemetry_panel

__all__ = [
    "EXAMPLE_MISSIONS",
    "NAV_SECTIONS",
    "build_route_figure",
    "build_telemetry_charts",
    "extract_review_summary",
    "format_audit_rows",
    "format_mission_history_rows",
    "inject_dark_theme_css",
    "render_audit_log",
    "render_kpi_cards",
    "render_mission_composer",
    "render_mission_review",
    "render_route_map",
    "render_sidebar",
    "render_simulation_banner",
    "render_status_badge",
    "render_telemetry_panel",
]
