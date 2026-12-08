"""Unit tests for Step 4 Phase 1: API config, schemas, exception handling, and Python 3.13 compatibility."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from aura.api.config import AppSettings, get_settings
from aura.api.exceptions import (
    AuthorizationDeniedError,
    ResourceNotFoundError,
    ServiceUnavailableError,
    StateConflictError,
    register_exception_handlers,
)
from aura.api.schemas import (
    ApiErrorResponse,
    HealthResponse,
    MissionApprovalRequest,
    MissionControlRequest,
    MissionCreateRequest,
    MissionRejectionRequest,
    MissionSubmitResponse,
)
from aura.ai.mission_parser import ParseStatus
from aura.simulation.models import MissionAuthorizationError, SimulatorError, SimulatorStateError
from aura.storage.database import AuditRepositoryError


def test_python_313_and_step4_imports() -> None:
    import fastapi
    import plotly
    import pydantic_settings
    import streamlit
    import uvicorn

    assert sys.version_info[:2] == (3, 13)
    assert fastapi.__version__ == "0.165.2"
    assert uvicorn.__version__ == "0.56.0"
    assert streamlit.__version__ == "1.68.0"
    assert plotly.__version__ == "7.2.0"
    assert pydantic_settings.__version__ == "2.16.4"


def test_app_settings_defaults_and_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    get_settings.cache_clear()
    defaults = AppSettings(_env_file=None)
    assert defaults.api_env == "development"
    assert defaults.db_path == Path("data/aura_audit.db")
    assert defaults.sim_tick_interval_s == 0.25
    assert defaults.ollama_primary_model == "qwen2.5:7b"
    assert defaults.ollama_fallback_model == "qwen2.5:3b"
    assert "http://localhost:8501" in defaults.cors_allow_origins

    monkeypatch.setenv("AURA_API_ENV", "production")
    monkeypatch.setenv("AURA_DB_PATH", "tmp/custom_audit.db")
    monkeypatch.setenv("AURA_SIM_TICK_INTERVAL_S", "0.5")
    monkeypatch.setenv("AURA_OLLAMA_HOST", "http://127.0.0.1:11435")
    monkeypatch.setenv("AURA_OLLAMA_FALLBACK_MODEL", "")
    monkeypatch.setenv("AURA_CORS_ALLOW_ORIGINS", '["https://aura.internal"]')

    overridden = get_settings()
    assert overridden.api_env == "production"
    assert overridden.db_path == Path("tmp/custom_audit.db")
    assert overridden.sim_tick_interval_s == 0.5
    assert overridden.ollama_host == "http://127.0.0.1:11435"
    assert overridden.ollama_fallback_model is None
    assert overridden.cors_allow_origins == ["https://aura.internal"]
    get_settings.cache_clear()


def test_app_settings_rejects_unsafe_cors_and_invalid_tick() -> None:
    with pytest.raises(ValidationError):
        AppSettings(
            _env_file=None,
            cors_allow_origins=["*"],
            cors_allow_credentials=True,
        )

    with pytest.raises(ValidationError):
        AppSettings(_env_file=None, sim_tick_interval_s=0.0)


def test_mission_create_request_validation() -> None:
    valid = MissionCreateRequest(
        instruction="  Inspect Sector Alpha at 50m. ",
        scenario_id="harbor_alpha",
        operator_id="soham",
    )
    assert valid.instruction == "Inspect Sector Alpha at 50m."
    assert valid.initial_battery_pct == 100.0

    with pytest.raises(ValidationError):
        MissionCreateRequest(instruction="   ", scenario_id="harbor_alpha", operator_id="soham")

    with pytest.raises(ValidationError):
        MissionCreateRequest(
            instruction="Fly to Sector Alpha",
            scenario_id="harbor_alpha",
            operator_id="soham",
            initial_battery_pct=120.0,
        )

    with pytest.raises(ValidationError):
        MissionCreateRequest(
            instruction="Fly to Sector Alpha",
            scenario_id="harbor_alpha",
            operator_id="soham",
            extra_field="forbidden",  # type: ignore[call-arg]
        )


def test_approval_rejection_and_control_schema_validation() -> None:
    valid_hash = "A" * 64
    approval = MissionApprovalRequest(
        operator_id="soham",
        plan_hash=valid_hash,
        approved=True,
    )
    assert approval.plan_hash == "a" * 64

    with pytest.raises(ValidationError):
        MissionApprovalRequest(operator_id="soham", plan_hash="short_hash")

    with pytest.raises(ValidationError):
        MissionApprovalRequest(operator_id="soham", plan_hash="z" * 64)

    with pytest.raises(ValidationError):
        MissionRejectionRequest(operator_id="soham", reason="   ")

    ctrl = MissionControlRequest(operator_id="soham", reason="Abort test")
    assert ctrl.operator_id == "soham"


def test_response_schemas_construction() -> None:
    health = HealthResponse(
        status="degraded",
        database_status="ok",
        simulator_status="ready",
        ollama_status="unavailable",
        api_env="test",
        version="0.1.0",
    )
    assert health.backend_status == "ok"

    sub = MissionSubmitResponse(
        mission_id="MSN-100",
        parse_status=ParseStatus.CLARIFICATION_NEEDED,
        workflow_status="CLARIFICATION_NEEDED",
        clarification_questions=["What altitude?"],
        missing_fields=["requested_altitude_m"],
    )
    assert sub.awaiting_approval is False


def test_centralized_exception_handlers_sanitize_errors(caplog: pytest.LogCaptureFixture) -> None:
    test_app = FastAPI()
    register_exception_handlers(test_app)

    @test_app.post("/validate-test")
    async def validate_endpoint(payload: MissionCreateRequest) -> dict[str, str]:
        return {"ok": payload.scenario_id}

    @test_app.get("/not-found")
    async def not_found_endpoint() -> None:
        raise ResourceNotFoundError("Mission MSN-999 not found")

    @test_app.get("/conflict")
    async def conflict_endpoint() -> None:
        raise StateConflictError("Simulation already running")

    @test_app.get("/auth-denied")
    async def auth_denied_endpoint() -> None:
        raise AuthorizationDeniedError("Missing operator approval")

    @test_app.get("/sim-auth")
    async def sim_auth_endpoint() -> None:
        raise MissionAuthorizationError("Plan hash mismatch")

    @test_app.get("/sim-state")
    async def sim_state_endpoint() -> None:
        raise SimulatorStateError("Cannot pause from IDLE")

    @test_app.get("/sim-err")
    async def sim_err_endpoint() -> None:
        raise SimulatorError("Internal simulator socket /var/run/sim.sock failed")

    @test_app.get("/db-err")
    async def db_err_endpoint() -> None:
        raise AuditRepositoryError("sqlite3 constraint at C:/secret/aura_audit.db")

    @test_app.get("/unhandled")
    async def unhandled_endpoint() -> None:
        raise RuntimeError("INTERNAL_SECRET_KEY=super_sensitive_token")

    @test_app.get("/unavailable")
    async def unavailable_endpoint() -> None:
        raise ServiceUnavailableError("Backend shutting down")

    client = TestClient(test_app, raise_server_exceptions=False)

    # 422 sanitized request validation error
    r422 = client.post("/validate-test", json={"instruction": "", "scenario_id": "a"}, headers={"X-Request-ID": "req-422"})
    assert r422.status_code == 422
    err_422 = ApiErrorResponse.model_validate(r422.json())
    assert err_422.error_code == "VALIDATION_ERROR"
    assert err_422.request_id == "req-422"
    assert err_422.details is not None and len(err_422.details) >= 1

    # 404 / 409 / 403 / 503
    assert client.get("/not-found").status_code == 404
    assert client.get("/conflict").status_code == 409
    assert client.get("/auth-denied").status_code == 403
    assert client.get("/sim-auth").status_code == 403
    assert client.get("/sim-state").status_code == 409
    assert client.get("/unavailable").status_code == 503

    # 502 SimulatorError hides internal path details
    r502 = client.get("/sim-err")
    assert r502.status_code == 502
    assert "/var/run/sim.sock" not in r502.text

    # 500 AuditRepositoryError & unhandled RuntimeError hide internal details but log them
    with caplog.at_level(logging.ERROR, logger="aura.api"):
        r_db = client.get("/db-err")
        r_unhandled = client.get("/unhandled")

    assert r_db.status_code == 500
    assert "aura_audit.db" not in r_db.text
    assert r_db.json()["error_code"] == "AUDIT_PERSISTENCE_ERROR"

    assert r_unhandled.status_code == 500
    assert "super_sensitive_token" not in r_unhandled.text
    assert "Traceback" not in r_unhandled.text
    assert r_unhandled.json()["error_code"] == "INTERNAL_SERVER_ERROR"
    assert "super_sensitive_token" in caplog.text
