"""Shared application container and FastAPI dependency injection providers."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from pathlib import Path

import httpx
from fastapi import Request
from langgraph.checkpoint.memory import MemorySaver

from aura.ai.mission_parser import NaturalLanguageMissionParser
from aura.ai.ollama_client import (
    OllamaChatBackend,
    OllamaClientConfig,
    OllamaStructuredClient,
)
from aura.api.background import SimulationBackgroundRunner
from aura.api.config import AppSettings, get_settings
from aura.api.exceptions import (
    ResourceNotFoundError,
    ServiceUnavailableError,
    StateConflictError,
)
from aura.core.config import (
    ScenarioConfig,
    VehicleProfile,
    load_scenario,
    load_vehicle_profile,
)
from aura.core.schemas import ExecutionPhase
from aura.orchestrator.workflow import MissionOrchestrator
from aura.services.mission_service import MissionExecutionService
from aura.simulation.base import BaseSimulatorAdapter
from aura.simulation.kinematic_uav import PythonKinematicUAVAdapter
from aura.storage.audit_repo import SQLiteAuditRepository

logger = logging.getLogger("aura.api.dependencies")

OllamaHealthProbe = Callable[[], Awaitable[tuple[bool, list[str]]]]


def _load_scenarios_from_dir(scenarios_dir: Path) -> dict[str, ScenarioConfig]:
    if not scenarios_dir.exists():
        raise FileNotFoundError(f"Scenarios directory not found: {scenarios_dir}")
    loaded: dict[str, ScenarioConfig] = {}
    for file_path in sorted(scenarios_dir.glob("*.json")):
        scenario = load_scenario(file_path)
        loaded[scenario.scenario_id] = scenario
    if not loaded:
        raise ValueError(f"No scenario JSON files found in '{scenarios_dir}'")
    return loaded


class AppContainer:
    """Lifecycle-managed container owning shared AURA backend dependencies."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        ollama_backend: OllamaChatBackend | None = None,
        simulator: BaseSimulatorAdapter | None = None,
        audit_repo: SQLiteAuditRepository | None = None,
        ollama_health_probe: OllamaHealthProbe | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.profile: VehicleProfile = load_vehicle_profile(self.settings.vehicle_profile_path)
        self.scenarios: dict[str, ScenarioConfig] = _load_scenarios_from_dir(
            self.settings.scenarios_dir
        )
        default_scenario = self.scenarios.get("harbor_alpha") or next(
            iter(self.scenarios.values())
        )

        self.audit_repo = audit_repo or SQLiteAuditRepository(self.settings.db_path)
        self.simulator: BaseSimulatorAdapter = simulator or PythonKinematicUAVAdapter(
            profile=self.profile,
            scenario=default_scenario,
        )
        self.execution_service = MissionExecutionService(
            audit_repo=self.audit_repo,
            simulator=self.simulator,
        )
        self.execution_service.initialize_simulator()

        ollama_cfg = OllamaClientConfig(
            host=self.settings.ollama_host,
            primary_model=self.settings.ollama_primary_model,
            fallback_model=self.settings.ollama_fallback_model,
            temperature=self.settings.ollama_temperature,
            timeout_s=self.settings.ollama_timeout_s,
        )
        self.ollama_client = OllamaStructuredClient(
            config=ollama_cfg,
            backend=ollama_backend,
        )
        self.mission_parser = NaturalLanguageMissionParser(self.ollama_client)
        self._checkpointer = MemorySaver()
        self._orchestrators: dict[str, MissionOrchestrator] = {
            scenario_id: MissionOrchestrator(
                parser=self.mission_parser,
                execution_service=self.execution_service,
                profile=self.profile,
                scenario=scenario,
                checkpointer=self._checkpointer,
                auto_run_simulation=False,
                monitor_dt_s=self.settings.sim_step_dt_s,
            )
            for scenario_id, scenario in self.scenarios.items()
        }
        self.background_runner = SimulationBackgroundRunner(
            execution_service=self.execution_service,
            tick_interval_s=self.settings.sim_tick_interval_s,
            step_dt_s=self.settings.sim_step_dt_s,
        )
        self._ollama_health_probe = ollama_health_probe

    def get_scenario(self, scenario_id: str) -> ScenarioConfig:
        scenario = self.scenarios.get(scenario_id)
        if scenario is None:
            raise ResourceNotFoundError(
                f"Scenario '{scenario_id}' not found. Available: {sorted(self.scenarios.keys())}",
                error_code="SCENARIO_NOT_FOUND",
            )
        return scenario

    def get_orchestrator(self, scenario_id: str) -> MissionOrchestrator:
        orchestrator = self._orchestrators.get(scenario_id)
        if orchestrator is None:
            raise ResourceNotFoundError(
                f"Scenario '{scenario_id}' not found.",
                error_code="SCENARIO_NOT_FOUND",
            )
        return orchestrator

    async def ensure_simulator_ready_for_new_mission(self) -> None:
        """Reject concurrent active missions and re-initialize after prior terminal faults."""
        if self.background_runner.is_running():
            raise StateConflictError(
                f"Simulator is busy executing mission '{self.background_runner.active_mission_id}'."
            )
        async with self.background_runner.sim_lock:
            state = self.execution_service.get_execution_state()
            if state.phase in {ExecutionPhase.RUNNING, ExecutionPhase.PAUSED}:
                raise StateConflictError(
                    f"Simulator is currently active ({state.phase.value}) for mission '{state.mission_id}'."
                )
            if state.phase in {
                ExecutionPhase.IDLE,
                ExecutionPhase.FAILED,
                ExecutionPhase.LINK_LOST,
                ExecutionPhase.DISCONNECTED,
            }:
                self.execution_service.initialize_simulator()

    async def probe_ollama_health(self) -> tuple[bool, list[str]]:
        """Non-blocking probe checking whether local Ollama daemon is reachable."""
        if self._ollama_health_probe is not None:
            return await self._ollama_health_probe()

        tags_url = f"{self.settings.ollama_host.rstrip('/')}/api/tags"
        try:
            async with httpx.AsyncClient(timeout=self.settings.ollama_health_timeout_s) as client:
                resp = await client.get(tags_url)
                if resp.status_code != 200:
                    return (False, [])
                data = resp.json()
                models = [
                    str(m.get("name"))
                    for m in data.get("models", [])
                    if isinstance(m, dict) and m.get("name")
                ]
                return (True, models)
        except (httpx.HTTPError, OSError, ValueError):
            return (False, [])

    async def shutdown(self) -> None:
        """Stop background simulation tasks and close persistent database resources."""
        await self.background_runner.shutdown()
        self.audit_repo.close()
        logger.info("AURA AppContainer shut down cleanly")


def get_container(request: Request) -> AppContainer:
    """FastAPI dependency returning the initialized AppContainer from app.state."""
    container = getattr(request.app.state, "container", None)
    if container is None:
        raise ServiceUnavailableError("AURA backend container is not initialized.")
    return container
