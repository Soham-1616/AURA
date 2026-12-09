"""Unit tests for UI settings and HTTP-only AuraApiClient."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import httpx
import pytest

from aura.ui.api_client import (
    AuraApiClient,
    BackendConnectionError,
    BackendHttpError,
    BackendResponseError,
)
from aura.ui.config import UISettings


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def test_ui_settings_defaults_and_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    defaults = UISettings(_env_file=None)
    assert defaults.backend_url == "http://127.0.0.1:8000"
    assert defaults.telemetry_refresh_interval_s == 1.5

    monkeypatch.setenv("AURA_UI_BACKEND_URL", "http://localhost:9000/")
    monkeypatch.setenv("AURA_UI_REQUEST_TIMEOUT_S", "20.0")
    overridden = UISettings(_env_file=None)
    assert overridden.backend_url == "http://localhost:9000"
    assert overridden.request_timeout_s == 20.0


def test_api_client_success_endpoints() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/v1/health":
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "backend_status": "ok",
                    "database_status": "ok",
                    "simulator_status": "READY",
                    "ollama_status": "available",
                    "ollama_models": ["qwen2.5:3b"],
                    "api_env": "development",
                    "version": "0.1.0",
                    "timestamp_utc": _now_iso(),
                },
            )
        if path == "/api/v1/missions" and request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            assert body["scenario_id"] == "harbor_alpha"
            return httpx.Response(
                200,
                json={
                    "mission_id": "MSN-UI-001",
                    "parse_status": "PARSED",
                    "workflow_status": "AWAITING_APPROVAL",
                    "awaiting_approval": True,
                    "clarification_questions": [],
                    "missing_fields": [],
                },
            )
        if path == "/api/v1/missions/MSN-UI-001/approve":
            body = json.loads(request.content.decode("utf-8"))
            assert body["plan_hash"] == "a" * 64
            return httpx.Response(
                200,
                json={
                    "mission_id": "MSN-UI-001",
                    "workflow_status": "RUNNING",
                    "message": "Mission approved and dispatched.",
                },
            )
        if path == "/api/v1/missions/MSN-UI-001/audit":
            return httpx.Response(
                200,
                json={
                    "mission_id": "MSN-UI-001",
                    "count": 1,
                    "events": [
                        {
                            "seq_no": 1,
                            "event_id": "evt1",
                            "mission_id": "MSN-UI-001",
                            "event_type": "MISSION_APPROVED",
                            "actor": "operator:soham",
                            "phase": "APPROVED",
                            "payload": {"approved_plan_hash": "a" * 64},
                            "created_at_utc": _now_iso(),
                        }
                    ],
                },
            )
        return httpx.Response(404, json={"error_code": "NOT_FOUND", "message": "Unknown"})

    client = AuraApiClient(transport=httpx.MockTransport(handler))
    health = client.get_health()
    assert health.ollama_status == "available"
    assert health.simulator_status == "READY"

    sub = client.submit_mission("Inspect Sector Alpha at 50m", "harbor_alpha", "soham")
    assert sub.mission_id == "MSN-UI-001"
    assert sub.awaiting_approval is True

    app_res = client.approve_mission("MSN-UI-001", "soham", "a" * 64)
    assert app_res.workflow_status == "RUNNING"

    audit = client.get_mission_audit("MSN-UI-001")
    assert audit.count == 1
    assert audit.events[0].event_type == "MISSION_APPROVED"
    client.close()


def test_api_client_connection_and_timeout_errors() -> None:
    def fail_connect(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    client_conn = AuraApiClient(transport=httpx.MockTransport(fail_connect))
    with pytest.raises(BackendConnectionError, match="Unable to reach AURA backend"):
        client_conn.get_health()
    client_conn.close()

    def fail_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out", request=request)

    client_to = AuraApiClient(transport=httpx.MockTransport(fail_timeout))
    with pytest.raises(BackendConnectionError, match="timed out"):
        client_to.get_health()
    client_to.close()


def test_api_client_http_error_and_malformed_response_handling() -> None:
    def http_err(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            json={
                "error_code": "PLAN_HASH_MISMATCH",
                "message": "Approval rejected: plan_hash does not match.",
                "details": [{"field": "plan_hash", "message": "mismatch"}],
            },
        )

    client_err = AuraApiClient(transport=httpx.MockTransport(http_err))
    with pytest.raises(BackendHttpError) as exc_info:
        client_err.approve_mission("MSN-1", "soham", "b" * 64)
    assert exc_info.value.status_code == 403
    assert exc_info.value.error_code == "PLAN_HASH_MISMATCH"
    assert "plan_hash: mismatch" in exc_info.value.message
    client_err.close()

    # Non-JSON response body
    client_bad_json = AuraApiClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, text="<html>oops</html>"))
    )
    with pytest.raises(BackendResponseError, match="invalid JSON"):
        client_bad_json.get_health()
    client_bad_json.close()

    # Unexpected schema missing required fields
    client_bad_schema = AuraApiClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"unexpected": 123}))
    )
    with pytest.raises(BackendResponseError, match="did not match expected schema"):
        client_bad_schema.get_health()
    client_bad_schema.close()


def test_api_client_scenarios_telemetry_reject_and_controls() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/v1/scenarios":
            return httpx.Response(
                200,
                json={
                    "count": 1,
                    "scenarios": [
                        {
                            "scenario_id": "harbor_alpha",
                            "name": "Harbor Alpha",
                            "description": "Test",
                            "is_simulated": True,
                            "home_base_enu": [0.0, 0.0],
                            "boundaries_enu": {
                                "min_east_m": -200.0,
                                "max_east_m": 2200.0,
                                "min_north_m": -200.0,
                                "max_north_m": 2200.0,
                            },
                            "altitude_restrictions": {"min_altitude_m": 5.0, "max_altitude_m": 100.0},
                            "sectors": [],
                            "no_go_zones": [],
                        }
                    ],
                },
            )
        if path == "/api/v1/missions/MSN-1/telemetry":
            return httpx.Response(
                200,
                json={
                    "mission_id": "MSN-1",
                    "is_simulated": True,
                    "telemetry": {
                        "mission_id": "MSN-1",
                        "vehicle_id": "uav_drone",
                        "timestamp_utc": _now_iso(),
                        "sim_elapsed_s": 12.0,
                        "phase": "RUNNING",
                        "current_waypoint_index": 1,
                        "east_m": 100.0,
                        "north_m": 50.0,
                        "altitude_m": 50.0,
                        "ground_speed_mps": 10.0,
                        "heading_deg": 63.4,
                        "battery_pct": 95.0,
                    },
                },
            )
        if path in {
            "/api/v1/missions/MSN-1/reject",
            "/api/v1/missions/MSN-1/pause",
            "/api/v1/missions/MSN-1/resume",
            "/api/v1/missions/MSN-1/stop",
            "/api/v1/missions/MSN-1/emergency-stop",
        }:
            return httpx.Response(
                200,
                json={
                    "mission_id": "MSN-1",
                    "workflow_status": "OK",
                    "message": f"Handled {path}",
                },
            )
        return httpx.Response(404, json={"error_code": "NOT_FOUND", "message": "Unknown"})

    client = AuraApiClient(transport=httpx.MockTransport(handler))
    scenarios = client.list_scenarios()
    assert scenarios.count == 1
    assert scenarios.scenarios[0].scenario_id == "harbor_alpha"

    tel = client.get_latest_telemetry("MSN-1")
    assert tel.is_simulated is True
    assert tel.telemetry.altitude_m == 50.0

    assert "reject" in client.reject_mission("MSN-1", "soham", "Unsafe weather").message
    assert "pause" in client.pause_mission("MSN-1", "soham").message
    assert "resume" in client.resume_mission("MSN-1", "soham").message
    assert "stop" in client.stop_mission("MSN-1", "soham").message
    assert "emergency-stop" in client.emergency_stop("MSN-1", "soham").message
    client.close()
