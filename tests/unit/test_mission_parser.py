"""Unit tests covering all 14 natural-language mission parser validation scenarios."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import ollama

from aura.ai.mission_parser import (
    NaturalLanguageMissionParser,
    ParseStatus,
)
from aura.ai.ollama_client import OllamaClientConfig, OllamaStructuredClient
from aura.core.config import load_scenario, load_vehicle_profile
from aura.core.schemas import MissionGoalType

REPO_ROOT = Path(__file__).resolve().parents[2]


class _MockOllamaBackend:
    def __init__(self, handler: Any) -> None:
        self.calls: list[str] = []
        self._handler = handler

    def chat(
        self,
        model: str = "",
        messages: list[dict[str, str]] | None = None,
        *,
        format: dict[str, Any] | str | None = None,
        options: dict[str, Any] | None = None,
    ) -> Any:
        self.calls.append(model)
        return self._handler(model, messages, format, options)


def _load_configs():
    profile = load_vehicle_profile(REPO_ROOT / "configs" / "vehicles" / "uav_drone.yaml")
    scenario = load_scenario(REPO_ROOT / "scenarios" / "harbor_alpha.json")
    return profile, scenario


def _json_reply(payload: dict[str, Any]) -> dict[str, Any]:
    return {"message": {"content": json.dumps(payload)}}


def test_1_valid_mission_instruction() -> None:
    profile, scenario = _load_configs()
    backend = _MockOllamaBackend(
        lambda m, msg, fmt, opts: _json_reply(
            {
                "status": "complete",
                "goal_type": "inspect_area",
                "target_sector": "Sector Alpha",
                "requested_altitude_m": 50.0,
                "inspect_duration_s": 60.0,
                "requested_actions": ["TAKEOFF", "GOTO_WAYPOINT", "INSPECT_AREA", "RETURN_TO_BASE", "LAND"],
                "return_to_base": True,
            }
        )
    )
    parser = NaturalLanguageMissionParser(OllamaStructuredClient(backend=backend))
    res = parser.parse(
        "MSN-001",
        "Inspect Sector Alpha at 50 meters altitude, hover for 60 seconds and return home.",
        profile,
        scenario,
    )
    assert res.status == ParseStatus.PARSED
    assert res.intent is not None
    assert res.intent.target_sector == "sector_alpha"
    assert res.intent.requested_altitude_m == 50.0
    assert res.intent.inspect_duration_s == 60.0
    assert res.intent.return_to_base is True
    assert res.intent.goal_type == MissionGoalType.INSPECT_AREA


def test_2_missing_target_location_requests_clarification() -> None:
    profile, scenario = _load_configs()
    backend = _MockOllamaBackend(
        lambda m, msg, fmt, opts: _json_reply(
            {
                "status": "clarification_needed",
                "requested_altitude_m": 50.0,
                "missing_fields": ["target_location"],
                "clarification_questions": ["Which sector should the UAV inspect?"],
            }
        )
    )
    parser = NaturalLanguageMissionParser(OllamaStructuredClient(backend=backend))
    res = parser.parse("MSN-002", "Fly at 50 meters and hover for 30 seconds.", profile, scenario)
    assert res.status == ParseStatus.CLARIFICATION_NEEDED
    assert res.intent is None
    assert "target_location" in res.missing_fields


def test_3_unknown_sector_name_rejected() -> None:
    profile, scenario = _load_configs()
    backend = _MockOllamaBackend(
        lambda m, msg, fmt, opts: _json_reply(
            {
                "status": "complete",
                "target_sector": "sector_omega",
                "requested_altitude_m": 50.0,
            }
        )
    )
    parser = NaturalLanguageMissionParser(OllamaStructuredClient(backend=backend))
    res = parser.parse("MSN-003", "Inspect Sector Omega at 50m.", profile, scenario)
    assert res.status == ParseStatus.INVALID_INPUT
    assert res.intent is None
    assert "Unknown sector" in (res.error_message or "")


def test_4_missing_altitude_requests_clarification() -> None:
    profile, scenario = _load_configs()
    backend = _MockOllamaBackend(
        lambda m, msg, fmt, opts: _json_reply(
            {
                "status": "complete",
                "target_sector": "sector_alpha",
                "requested_altitude_m": None,
            }
        )
    )
    parser = NaturalLanguageMissionParser(OllamaStructuredClient(backend=backend))
    res = parser.parse("MSN-004", "Inspect Sector Alpha and return home.", profile, scenario)
    assert res.status == ParseStatus.CLARIFICATION_NEEDED
    assert res.intent is None
    assert "requested_altitude_m" in res.missing_fields


def test_5_invalid_altitude_rejected() -> None:
    profile, scenario = _load_configs()
    backend = _MockOllamaBackend(
        lambda m, msg, fmt, opts: _json_reply(
            {
                "status": "complete",
                "target_sector": "sector_alpha",
                "requested_altitude_m": -25.0,
            }
        )
    )
    parser = NaturalLanguageMissionParser(OllamaStructuredClient(backend=backend))
    res = parser.parse("MSN-005", "Inspect Sector Alpha at -25 meters.", profile, scenario)
    assert res.status == ParseStatus.INVALID_INPUT
    assert res.intent is None
    assert "Invalid altitude" in (res.error_message or "")


def test_6_unsupported_action_rejected() -> None:
    profile, scenario = _load_configs()
    backend = _MockOllamaBackend(
        lambda m, msg, fmt, opts: _json_reply(
            {
                "status": "complete",
                "target_sector": "sector_alpha",
                "requested_altitude_m": 50.0,
                "requested_actions": ["DROP_PAYLOAD"],
            }
        )
    )
    parser = NaturalLanguageMissionParser(OllamaStructuredClient(backend=backend))
    res = parser.parse("MSN-006", "Fly to Sector Alpha at 50m and drop payload.", profile, scenario)
    assert res.status == ParseStatus.INVALID_INPUT
    assert res.intent is None
    assert "Unsupported or disallowed action" in (res.error_message or "")


def test_7_ambiguous_mission_instruction_requests_clarification() -> None:
    profile, scenario = _load_configs()
    backend = _MockOllamaBackend(
        lambda m, msg, fmt, opts: _json_reply(
            {
                "status": "clarification_needed",
                "missing_fields": ["target_location", "requested_altitude_m"],
                "clarification_questions": [
                    "Which sector do you mean by 'over there'?",
                    "What altitude should the UAV maintain?",
                ],
            }
        )
    )
    parser = NaturalLanguageMissionParser(OllamaStructuredClient(backend=backend))
    res = parser.parse("MSN-007", "Go check over there quickly.", profile, scenario)
    assert res.status == ParseStatus.CLARIFICATION_NEEDED
    assert len(res.clarification_questions) == 2
    assert res.intent is None


def test_8_malformed_json_response_rejected() -> None:
    profile, scenario = _load_configs()
    backend = _MockOllamaBackend(
        lambda m, msg, fmt, opts: {"message": {"content": "Here is your plan: {broken_json"}}
    )
    parser = NaturalLanguageMissionParser(
        OllamaStructuredClient(OllamaClientConfig(fallback_model=None), backend=backend)
    )
    res = parser.parse("MSN-008", "Inspect Sector Alpha at 50m.", profile, scenario)
    assert res.status == ParseStatus.INVALID_MODEL_OUTPUT
    assert res.intent is None


def test_9_ollama_connection_failure() -> None:
    profile, scenario = _load_configs()

    def fail_connect(m, msg, fmt, opts):
        raise httpx.ConnectError("Connection refused")

    parser = NaturalLanguageMissionParser(OllamaStructuredClient(backend=_MockOllamaBackend(fail_connect)))
    res = parser.parse("MSN-009", "Inspect Sector Alpha at 50m.", profile, scenario)
    assert res.status == ParseStatus.LLM_UNAVAILABLE
    assert res.intent is None


def test_10_primary_model_unavailable() -> None:
    profile, scenario = _load_configs()

    def missing_model(model, msg, fmt, opts):
        raise ollama.ResponseError(f"model '{model}' not found", status_code=404)

    parser = NaturalLanguageMissionParser(
        OllamaStructuredClient(
            OllamaClientConfig(primary_model="qwen2.5:7b", fallback_model=None),
            backend=_MockOllamaBackend(missing_model),
        )
    )
    res = parser.parse("MSN-010", "Inspect Sector Alpha at 50m.", profile, scenario)
    assert res.status == ParseStatus.MODEL_UNAVAILABLE
    assert res.intent is None


def test_11_fallback_model_behaviour() -> None:
    profile, scenario = _load_configs()

    def handler(model, msg, fmt, opts):
        if model == "qwen2.5:7b":
            raise ollama.ResponseError("model 'qwen2.5:7b' not found", status_code=404)
        return _json_reply(
            {
                "status": "complete",
                "target_sector": "sector_bravo",
                "requested_altitude_m": 40.0,
                "inspect_duration_s": 20.0,
                "return_to_base": True,
            }
        )

    backend = _MockOllamaBackend(handler)
    parser = NaturalLanguageMissionParser(OllamaStructuredClient(backend=backend))
    res = parser.parse("MSN-011", "Inspect Sector Bravo at 40m for 20s and return.", profile, scenario)

    assert res.status == ParseStatus.PARSED
    assert res.model_used == "qwen2.5:3b"
    assert res.fallback_used is True
    assert res.intent is not None
    assert res.intent.target_sector == "sector_bravo"


def test_12_llm_attempting_to_invent_coordinates_rejected() -> None:
    profile, scenario = _load_configs()
    # User never gave lat/lon numbers, yet LLM fabricated coordinates
    backend = _MockOllamaBackend(
        lambda m, msg, fmt, opts: _json_reply(
            {
                "status": "complete",
                "target_lat_deg": 18.9300,
                "target_lon_deg": 72.7620,
                "requested_altitude_m": 50.0,
            }
        )
    )
    parser = NaturalLanguageMissionParser(OllamaStructuredClient(backend=backend))
    res = parser.parse("MSN-012", "Inspect the north pier at 50 meters.", profile, scenario)
    assert res.status == ParseStatus.INVALID_MODEL_OUTPUT
    assert res.intent is None
    assert "invent coordinates" in (res.error_message or "")


def test_13_empty_user_instruction_rejected() -> None:
    profile, scenario = _load_configs()
    backend = _MockOllamaBackend(lambda m, msg, fmt, opts: _json_reply({}))
    parser = NaturalLanguageMissionParser(OllamaStructuredClient(backend=backend))
    res = parser.parse("MSN-013", "   \n\t  ", profile, scenario)
    assert res.status == ParseStatus.INVALID_INPUT
    assert backend.calls == []  # Did not invoke LLM


def test_14_extremely_long_user_instruction_rejected() -> None:
    profile, scenario = _load_configs()
    backend = _MockOllamaBackend(lambda m, msg, fmt, opts: _json_reply({}))
    parser = NaturalLanguageMissionParser(
        OllamaStructuredClient(backend=backend), max_prompt_chars=500
    )
    res = parser.parse("MSN-014", "Fly to Sector Alpha. " * 100, profile, scenario)
    assert res.status == ParseStatus.INVALID_INPUT
    assert "exceeds maximum allowed length" in (res.error_message or "")
    assert backend.calls == []
