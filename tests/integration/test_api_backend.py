"""Integration tests for FastAPI backend, /api/v1 routes, and async background runner."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest

from aura.api.app import create_app
from aura.api.config import AppSettings
from aura.core.config import load_scenario, load_vehicle_profile
from aura.core.schemas import ExecutionPhase, SafetyStatus
from aura.simulation.kinematic_uav import PythonKinematicUAVAdapter
from aura.simulation.models import FaultInjectionRule, FaultType
from aura.storage.audit_repo import AuditEventType

REPO_ROOT = Path(__file__).resolve().parents[2]


class _StubOllamaBackend:
    def __init__(self, handler: Any) -> None:
        self._handler = handler

    def chat(
        self,
        model: str = "",
        messages: list[dict[str, str]] | None = None,
        *,
        format: dict[str, Any] | str | None = None,
        options: dict[str, Any] | None = None,
    ) -> Any:
        return self._handler(model, messages, format, options)


def _reply(payload: dict[str, Any]) -> dict[str, Any]:
    return {"message": {"content": json.dumps(payload)}}


def _make_settings(tmp_path: Path, tick_interval_s: float = 0.01, step_dt_s: float = 10.0) -> AppSettings:
    return AppSettings(
        _env_file=None,
        api_env="test",
        db_path=tmp_path / "test_aura.db",
        vehicle_profile_path=REPO_ROOT / "configs" / "vehicles" / "uav_drone.yaml",
        scenarios_dir=REPO_ROOT / "scenarios",
        sim_tick_interval_s=tick_interval_s,
        sim_step_dt_s=step_dt_s,
    )


@asynccontextmanager
async def _open_test_client(
    tmp_path: Path,
    ollama_handler: Any,
    *,
    tick_interval_s: float = 0.01,
    step_dt_s: float = 10.0,
    fault_rules: list[FaultInjectionRule] | None = None,
    ollama_probe_ok: bool = True,
):
    settings = _make_settings(tmp_path, tick_interval_s=tick_interval_s, step_dt_s=step_dt_s)
    sim = None
    if fault_rules is not None:
        profile = load_vehicle_profile(settings.vehicle_profile_path)
        scenario = load_scenario(settings.scenarios_dir / "harbor_alpha.json")
        sim = PythonKinematicUAVAdapter(profile, scenario, fault_rules=fault_rules)

    async def probe() -> tuple[bool, list[str]]:
        return (True, ["qwen2.5:7b", "qwen2.5:3b"]) if ollama_probe_ok else (False, [])

    app = create_app(
        settings=settings,
        ollama_backend=_StubOllamaBackend(ollama_handler),
        simulator=sim,
        ollama_health_probe=probe,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            yield client, app


def _valid_bravo_llm(_m, _msg, _fmt, _opts):
    return _reply(
        {
            "status": "complete",
            "goal_type": "inspect_area",
            "target_sector": "sector_bravo",
            "requested_altitude_m": 45.0,
            "inspect_duration_s": 20.0,
            "requested_actions": ["TAKEOFF", "GOTO_WAYPOINT", "INSPECT_AREA", "RETURN_TO_BASE", "LAND"],
            "return_to_base": True,
        }
    )


def test_health_and_scenarios_endpoints(tmp_path: Path) -> None:
    async def run() -> None:
        async with _open_test_client(tmp_path, _valid_bravo_llm, ollama_probe_ok=True) as (client, _):
            r_ok = await client.get("/api/v1/health")
            assert r_ok.status_code == 200
            body_ok = r_ok.json()
            assert body_ok["status"] == "ok"
            assert body_ok["backend_status"] == "ok"
            assert body_ok["database_status"] == "ok"
            assert body_ok["ollama_status"] == "available"
            assert "qwen2.5:7b" in body_ok["ollama_models"]

            r_scen = await client.get("/api/v1/scenarios")
            assert r_scen.status_code == 200
            scen_body = r_scen.json()
            assert scen_body["count"] >= 1
            harbor = scen_body["scenarios"][0]
            assert harbor["scenario_id"] == "harbor_alpha"
            assert len(harbor["sectors"]) == 3
            assert len(harbor["no_go_zones"]) == 2
            assert len(harbor["no_go_zones"][0]["polygon_enu"]) == 4

        async with _open_test_client(tmp_path, _valid_bravo_llm, ollama_probe_ok=False) as (client, _):
            r_deg = await client.get("/api/v1/health")
            assert r_deg.status_code == 200
            body_deg = r_deg.json()
            assert body_deg["status"] == "degraded"
            assert body_deg["backend_status"] == "ok"
            assert body_deg["ollama_status"] == "unavailable"

    asyncio.run(run())


def test_mission_submission_clarification_retrieval_and_background_completion(tmp_path: Path) -> None:
    def handler(_m, msg, _fmt, _opts):
        prompt = msg[-1]["content"]
        if "unclear" in prompt:
            return _reply(
                {
                    "status": "clarification_needed",
                    "missing_fields": ["target_location", "requested_altitude_m"],
                    "clarification_questions": ["Which sector and altitude?"],
                }
            )
        return _valid_bravo_llm(_m, msg, _fmt, _opts)

    async def run() -> None:
        async with _open_test_client(tmp_path, handler, tick_interval_s=0.01, step_dt_s=15.0) as (client, app):
            # 1. Clarification response
            r_clar = await client.post(
                "/api/v1/missions",
                json={"instruction": "Go somewhere unclear", "scenario_id": "harbor_alpha", "operator_id": "soham"},
            )
            assert r_clar.status_code == 200
            assert r_clar.json()["parse_status"] == "CLARIFICATION_NEEDED"
            assert r_clar.json()["awaiting_approval"] is False

            # 2. Unknown scenario returns 404
            r_bad_scen = await client.post(
                "/api/v1/missions",
                json={"instruction": "Inspect Sector Bravo at 45m", "scenario_id": "unknown_world", "operator_id": "soham"},
            )
            assert r_bad_scen.status_code == 404

            # 3. Valid mission submission -> pauses for human approval
            r_sub = await client.post(
                "/api/v1/missions",
                json={"instruction": "Inspect Sector Bravo at 45m for 20s and return.", "scenario_id": "harbor_alpha", "operator_id": "soham"},
            )
            assert r_sub.status_code == 200
            sub = r_sub.json()
            mission_id = sub["mission_id"]
            assert sub["parse_status"] == "PARSED"
            assert sub["awaiting_approval"] is True
            plan_hash = sub["review_packet"]["plan_hash"]

            # 4. List & detail retrieval
            r_list = await client.get("/api/v1/missions")
            assert r_list.status_code == 200
            assert r_list.json()["count"] == 1

            r_detail = await client.get(f"/api/v1/missions/{mission_id}")
            assert r_detail.status_code == 200
            assert r_detail.json()["awaiting_approval"] is True
            assert r_detail.json()["plan_hash"] == plan_hash

            # 5. Unauthorized pause/telemetry before approval rejected (409)
            assert (await client.post(f"/api/v1/missions/{mission_id}/pause")).status_code == 409
            assert (await client.get(f"/api/v1/missions/{mission_id}/telemetry")).status_code == 409

            # 6. Approve with exact plan_hash -> dispatches & completes in background
            r_app = await client.post(
                f"/api/v1/missions/{mission_id}/approve",
                json={"operator_id": "soham", "plan_hash": plan_hash, "approved": True},
            )
            assert r_app.status_code == 200
            assert r_app.json()["workflow_status"] == "RUNNING"

            await app.state.container.background_runner.wait_for_completion(timeout_s=5.0)

            r_tel = await client.get(f"/api/v1/missions/{mission_id}/telemetry")
            assert r_tel.status_code == 200
            tel_body = r_tel.json()
            assert tel_body["is_simulated"] is True
            assert tel_body["telemetry"]["phase"] == ExecutionPhase.COMPLETED.value

            r_hist = await client.get(f"/api/v1/missions/{mission_id}/telemetry/history")
            assert r_hist.status_code == 200
            assert r_hist.json()["count"] >= 3

            r_audit = await client.get(f"/api/v1/missions/{mission_id}/audit")
            assert r_audit.status_code == 200
            event_types = [e["event_type"] for e in r_audit.json()["events"]]
            assert AuditEventType.MISSION_APPROVED.value in event_types
            assert AuditEventType.EXECUTION_STARTED.value in event_types
            assert AuditEventType.EXECUTION_COMPLETED.value in event_types

    asyncio.run(run())


def test_rejection_invalid_hash_and_safety_rejection_blocking(tmp_path: Path) -> None:
    def handler(_m, msg, _fmt, _opts):
        prompt = msg[-1]["content"]
        if "115m" in prompt:
            return _reply(
                {
                    "status": "complete",
                    "target_sector": "sector_bravo",
                    "requested_altitude_m": 115.0,
                    "inspect_duration_s": 20.0,
                    "return_to_base": True,
                }
            )
        return _valid_bravo_llm(_m, msg, _fmt, _opts)

    async def run() -> None:
        async with _open_test_client(tmp_path, handler) as (client, _):
            # 1. Safety-rejected mission cannot be approved (403)
            r_unsafe = await client.post(
                "/api/v1/missions",
                json={"instruction": "Fly to Sector Bravo at 115m.", "scenario_id": "harbor_alpha", "operator_id": "soham"},
            )
            unsafe_body = r_unsafe.json()
            assert unsafe_body["workflow_status"] == "SAFETY_REJECTED"
            assert unsafe_body["safety_report"]["status"] == SafetyStatus.REJECTED.value
            unsafe_id = unsafe_body["mission_id"]

            r_unsafe_approve = await client.post(
                f"/api/v1/missions/{unsafe_id}/approve",
                json={"operator_id": "soham", "plan_hash": "a" * 64, "approved": True},
            )
            assert r_unsafe_approve.status_code == 403

            # 2. Plan-hash mismatch blocked (403) and audited
            r_sub = await client.post(
                "/api/v1/missions",
                json={"instruction": "Inspect Sector Bravo at 45m.", "scenario_id": "harbor_alpha", "operator_id": "soham"},
            )
            msn_id = r_sub.json()["mission_id"]

            r_bad_hash = await client.post(
                f"/api/v1/missions/{msn_id}/approve",
                json={"operator_id": "soham", "plan_hash": "0" * 64, "approved": True},
            )
            assert r_bad_hash.status_code == 403
            assert r_bad_hash.json()["error_code"] == "PLAN_HASH_MISMATCH"

            # 3. Operator rejection succeeds and blocks subsequent approval (409)
            r_rej = await client.post(
                f"/api/v1/missions/{msn_id}/reject",
                json={"operator_id": "soham", "reason": "Airspace congested"},
            )
            assert r_rej.status_code == 200
            assert r_rej.json()["workflow_status"] == "REJECTED_BY_OPERATOR"

            r_re_approve = await client.post(
                f"/api/v1/missions/{msn_id}/approve",
                json={"operator_id": "soham", "plan_hash": r_sub.json()["review_packet"]["plan_hash"], "approved": True},
            )
            assert r_re_approve.status_code == 409

    asyncio.run(run())


def test_pause_resume_stop_emergency_stop_and_duplicate_prevention(tmp_path: Path) -> None:
    async def run() -> None:
        async with _open_test_client(tmp_path, _valid_bravo_llm, tick_interval_s=0.02, step_dt_s=1.0) as (client, app):
            # Submit two valid missions
            m1 = (await client.post("/api/v1/missions", json={"instruction": "Inspect Sector Bravo at 45m", "scenario_id": "harbor_alpha", "operator_id": "soham"})).json()
            m2 = (await client.post("/api/v1/missions", json={"instruction": "Inspect Sector Bravo at 45m", "scenario_id": "harbor_alpha", "operator_id": "soham"})).json()
            id1, hash1 = m1["mission_id"], m1["review_packet"]["plan_hash"]
            id2, hash2 = m2["mission_id"], m2["review_packet"]["plan_hash"]

            # Approve m1 -> starts background loop
            assert (await client.post(f"/api/v1/missions/{id1}/approve", json={"operator_id": "soham", "plan_hash": hash1})).status_code == 200

            # Duplicate execution attempt on m2 while m1 is active -> 409
            r_dup = await client.post(f"/api/v1/missions/{id2}/approve", json={"operator_id": "soham", "plan_hash": hash2})
            assert r_dup.status_code == 409

            # Duplicate task start directly on runner -> 409
            with pytest.raises(Exception, match="Duplicate simulation rejected"):
                await app.state.container.background_runner.start(id2)

            await asyncio.sleep(0.06)

            # Pause -> Resume -> Stop
            assert (await client.post(f"/api/v1/missions/{id1}/pause", json={"operator_id": "soham"})).json()["execution_state"]["phase"] == "PAUSED"
            # Pausing again while paused -> 409
            assert (await client.post(f"/api/v1/missions/{id1}/pause", json={"operator_id": "soham"})).status_code == 409

            assert (await client.post(f"/api/v1/missions/{id1}/resume", json={"operator_id": "soham"})).json()["execution_state"]["phase"] == "RUNNING"
            r_stop = await client.post(f"/api/v1/missions/{id1}/stop", json={"operator_id": "soham", "reason": "Mission cut short"})
            assert r_stop.status_code == 200
            assert r_stop.json()["execution_state"]["phase"] == "ABORTED"
            assert not app.state.container.background_runner.is_running()

            # Now approve m2 and test immediate emergency stop
            assert (await client.post(f"/api/v1/missions/{id2}/approve", json={"operator_id": "soham", "plan_hash": hash2})).status_code == 200
            await asyncio.sleep(0.05)

            r_estop = await client.post(
                f"/api/v1/missions/{id2}/emergency-stop",
                json={"operator_id": "soham", "reason": "Crane intrusion"},
            )
            assert r_estop.status_code == 200
            assert r_estop.json()["execution_state"]["phase"] == "ABORTED"
            assert "EMERGENCY_STOP" in r_estop.json()["execution_state"]["error_message"]
            assert not app.state.container.background_runner.is_running()

            events_2 = [e["event_type"] for e in (await client.get(f"/api/v1/missions/{id2}/audit")).json()["events"]]
            assert AuditEventType.EMERGENCY_STOP.value in events_2

    asyncio.run(run())


def test_background_fault_handling_and_recovery(tmp_path: Path) -> None:
    fault_rules = [
        FaultInjectionRule(
            fault_type=FaultType.COMMUNICATION_LOSS,
            trigger_at_elapsed_s=5.0,
        )
    ]

    async def run() -> None:
        async with _open_test_client(
            tmp_path,
            _valid_bravo_llm,
            tick_interval_s=0.01,
            step_dt_s=5.0,
            fault_rules=fault_rules,
        ) as (client, app):
            sub = (await client.post("/api/v1/missions", json={"instruction": "Inspect Sector Bravo at 45m", "scenario_id": "harbor_alpha", "operator_id": "soham"})).json()
            msn_id = sub["mission_id"]
            plan_hash = sub["review_packet"]["plan_hash"]

            assert (await client.post(f"/api/v1/missions/{msn_id}/approve", json={"operator_id": "soham", "plan_hash": plan_hash})).status_code == 200
            await app.state.container.background_runner.wait_for_completion(timeout_s=5.0)

            tel = (await client.get(f"/api/v1/missions/{msn_id}/telemetry")).json()["telemetry"]
            assert tel["phase"] == ExecutionPhase.LINK_LOST.value
            assert tel["link_ok"] is False
            assert tel["is_stale"] is True
            assert FaultType.COMMUNICATION_LOSS.value in tel["active_faults"]

            events = [e["event_type"] for e in (await client.get(f"/api/v1/missions/{msn_id}/audit")).json()["events"]]
            assert AuditEventType.FAULT_INJECTED.value in events
            assert AuditEventType.EXECUTION_FAILED.value in events

            # Missing mission returns 404 cleanly
            assert (await client.get("/api/v1/missions/MSN-NONEXISTENT")).status_code == 404

            # Invalid approve payload with approved=false returns 409
            sub2 = (await client.post("/api/v1/missions", json={"instruction": "Inspect Sector Bravo at 45m", "scenario_id": "harbor_alpha", "operator_id": "soham"})).json()
            assert (await client.post(f"/api/v1/missions/{sub2['mission_id']}/approve", json={"operator_id": "soham", "plan_hash": sub2["review_packet"]["plan_hash"], "approved": False})).status_code == 409

            # Approving a new mission after prior LINK_LOST fault safely recovers simulator to READY -> RUNNING
            app.state.container.simulator._fault_rules = []
            assert (await client.post(f"/api/v1/missions/{sub2['mission_id']}/approve", json={"operator_id": "soham", "plan_hash": sub2["review_packet"]["plan_hash"], "approved": True})).status_code == 200
            # Resuming while already RUNNING returns 409
            assert (await client.post(f"/api/v1/missions/{sub2['mission_id']}/resume")).status_code == 409
            await app.state.container.background_runner.wait_for_completion(timeout_s=5.0)
            assert (await client.get(f"/api/v1/missions/{sub2['mission_id']}/telemetry")).json()["telemetry"]["phase"] == ExecutionPhase.COMPLETED.value

    asyncio.run(run())
