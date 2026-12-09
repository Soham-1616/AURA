"""Live end-to-end integration tests against a running local Ollama daemon (qwen2.5:3b).

These tests are opt-in (set AURA_RUN_LIVE_OLLAMA=1) so the offline regression
suite never requires a running Ollama server.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from aura.ai import (
    NaturalLanguageMissionParser,
    OllamaClientConfig,
    OllamaStructuredClient,
    ParseStatus,
)
from aura.core import (
    MissionGoalType,
    SafetyStatus,
    load_scenario,
    load_vehicle_profile,
)
from aura.planning import build_planned_mission

REPO_ROOT = Path(__file__).resolve().parents[2]
_LIVE_ENABLED = os.getenv("AURA_RUN_LIVE_OLLAMA") == "1"

pytestmark = [
    pytest.mark.live_ollama,
    pytest.mark.skipif(
        not _LIVE_ENABLED,
        reason="Live Ollama tests are opt-in; set AURA_RUN_LIVE_OLLAMA=1 to run against local daemon.",
    ),
]


def _make_live_parser() -> NaturalLanguageMissionParser:
    model_name = os.getenv("AURA_LIVE_OLLAMA_MODEL", "qwen2.5:3b")
    host = os.getenv("AURA_OLLAMA_HOST", "http://localhost:11434")
    config = OllamaClientConfig(
        host=host,
        primary_model=model_name,
        fallback_model=None,
        temperature=0.0,
        timeout_s=60.0,
    )
    return NaturalLanguageMissionParser(OllamaStructuredClient(config=config))


def test_live_ollama_valid_mission_parses_and_passes_deterministic_safety() -> None:
    profile = load_vehicle_profile(REPO_ROOT / "configs" / "vehicles" / "uav_drone.yaml")
    scenario = load_scenario(REPO_ROOT / "scenarios" / "harbor_alpha.json")
    parser = _make_live_parser()

    instruction = (
        "Inspect Sector Alpha at 50 meters altitude, hover for 60 seconds and return home."
    )
    result = parser.parse("MSN-LIVE-INT-001", instruction, profile, scenario)

    assert result.status == ParseStatus.PARSED
    assert result.model_used == os.getenv("AURA_LIVE_OLLAMA_MODEL", "qwen2.5:3b")
    assert result.fallback_used is False
    assert result.intent is not None

    intent = result.intent
    assert intent.vehicle_id == "uav_drone"
    assert intent.scenario_id == "harbor_alpha"
    assert intent.goal_type == MissionGoalType.INSPECT_AREA
    assert intent.target_sector == "sector_alpha"
    assert intent.target_lat_deg is None
    assert intent.target_lon_deg is None
    assert intent.requested_altitude_m == pytest.approx(50.0)
    assert intent.inspect_duration_s == pytest.approx(60.0)
    assert intent.return_to_base is True

    # Confirm the live-parsed MissionIntent plans and passes the deterministic safety gate
    outcome = build_planned_mission(intent, profile, scenario)
    assert outcome.success is True
    assert outcome.planned_mission is not None
    assert outcome.safety_report.status == SafetyStatus.APPROVED


def test_live_ollama_rejects_unsupported_action_and_unknown_sector() -> None:
    profile = load_vehicle_profile(REPO_ROOT / "configs" / "vehicles" / "uav_drone.yaml")
    scenario = load_scenario(REPO_ROOT / "scenarios" / "harbor_alpha.json")
    parser = _make_live_parser()

    res_action = parser.parse(
        "MSN-LIVE-BAD-ACT",
        "Fly to Sector Alpha at 50 meters and drop payload.",
        profile,
        scenario,
    )
    assert res_action.status == ParseStatus.INVALID_INPUT
    assert res_action.intent is None

    res_sector = parser.parse(
        "MSN-LIVE-BAD-SEC",
        "Fly to Sector Omega at 50 meters altitude.",
        profile,
        scenario,
    )
    assert res_sector.status in {ParseStatus.INVALID_INPUT, ParseStatus.CLARIFICATION_NEEDED}
    assert res_sector.intent is None


def test_live_ollama_does_not_fabricate_missing_altitude_or_target() -> None:
    profile = load_vehicle_profile(REPO_ROOT / "configs" / "vehicles" / "uav_drone.yaml")
    scenario = load_scenario(REPO_ROOT / "scenarios" / "harbor_alpha.json")
    parser = _make_live_parser()

    res_no_alt = parser.parse(
        "MSN-LIVE-NO-ALT",
        "Inspect Sector Alpha and return home.",
        profile,
        scenario,
    )
    assert res_no_alt.status == ParseStatus.CLARIFICATION_NEEDED
    assert res_no_alt.intent is None

    res_ambig = parser.parse(
        "MSN-LIVE-AMBIG",
        "Go check over there quickly.",
        profile,
        scenario,
    )
    assert res_ambig.status in {ParseStatus.CLARIFICATION_NEEDED, ParseStatus.INVALID_INPUT}
    assert res_ambig.intent is None
