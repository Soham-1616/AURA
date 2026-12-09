"""Dark mission-control theme styling, status badges, and KPI metric cards."""

from __future__ import annotations

import html
from typing import Literal

import streamlit as st

BadgeTone = Literal["success", "warning", "danger", "info", "neutral"]

_TONE_STYLES: dict[BadgeTone, tuple[str, str, str]] = {
    "success": ("#064E3B", "#34D399", "#059669"),
    "warning": ("#451A03", "#FBBF24", "#D97706"),
    "danger": ("#450A0A", "#F87171", "#DC2626"),
    "info": ("#0C4A6E", "#38BDF8", "#0284C7"),
    "neutral": ("#1F2937", "#D1D5DB", "#4B5563"),
}


def inject_dark_theme_css() -> None:
    """Apply dark aerospace mission-control CSS styling to the Streamlit viewport."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0B1120;
            color: #E2E8F0;
        }
        [data-testid="stSidebar"] {
            background-color: #0F172A;
            border-right: 1px solid #1E293B;
        }
        .aura-header-bar {
            background: linear-gradient(90deg, #0F172A 0%, #1E293B 100%);
            border: 1px solid #334155;
            border-radius: 10px;
            padding: 14px 20px;
            margin-bottom: 14px;
        }
        .aura-header-title {
            font-size: 1.45rem;
            font-weight: 700;
            color: #F8FAFC;
            letter-spacing: 0.03em;
            margin: 0;
        }
        .aura-header-sub {
            font-size: 0.85rem;
            color: #94A3B8;
            margin: 4px 0 0 0;
        }
        .aura-card {
            background-color: #111827;
            border: 1px solid #1F2937;
            border-radius: 8px;
            padding: 12px 14px;
            margin-bottom: 8px;
        }
        .aura-card-label {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            margin-bottom: 4px;
        }
        .aura-card-value {
            font-size: 1.25rem;
            font-weight: 700;
            color: #F8FAFC;
        }
        .aura-sim-banner {
            background-color: #172554;
            border: 1px solid #1D4ED8;
            color: #BFDBFE;
            border-radius: 8px;
            padding: 8px 14px;
            font-size: 0.84rem;
            font-weight: 600;
            margin-bottom: 12px;
        }
        .aura-hash-box {
            background-color: #0F172A;
            border: 1px solid #334155;
            border-radius: 6px;
            padding: 8px 12px;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.80rem;
            color: #38BDF8;
            word-break: break-all;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_status_badge(label: str, tone: BadgeTone = "neutral") -> None:
    """Render a high-contrast pill badge in Streamlit."""
    bg, fg, border = _TONE_STYLES.get(tone, _TONE_STYLES["neutral"])
    safe_label = html.escape(label)
    st.markdown(
        f"""
        <span style="
            display:inline-block;
            padding:3px 10px;
            border-radius:999px;
            background:{bg};
            color:{fg};
            border:1px solid {border};
            font-size:0.78rem;
            font-weight:600;
            letter-spacing:0.03em;
        ">{safe_label}</span>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_cards(items: list[tuple[str, str]]) -> None:
    """Render a horizontal row of styled KPI cards."""
    if not items:
        return
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        safe_label = html.escape(label)
        safe_value = html.escape(value)
        with col:
            st.markdown(
                f"""
                <div class="aura-card">
                    <div class="aura-card-label">{safe_label}</div>
                    <div class="aura-card-value">{safe_value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_simulation_banner() -> None:
    """Render explicit notice distinguishing simulated UAV telemetry from real hardware."""
    st.markdown(
        """
        <div class="aura-sim-banner">
            SIMULATED ENVIRONMENT — Telemetry and flight execution come from the local
            Python Kinematic UAV Simulator (not real-world UAV hardware).
        </div>
        """,
        unsafe_allow_html=True,
    )
