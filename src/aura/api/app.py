"""FastAPI application factory, lifespan lifecycle, CORS, and structured logging."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from aura.ai.ollama_client import OllamaChatBackend
from aura.api.config import AppSettings, get_settings
from aura.api.dependencies import AppContainer, OllamaHealthProbe
from aura.api.exceptions import register_exception_handlers
from aura.api.routes import approvals, health, missions, telemetry
from aura.simulation.base import BaseSimulatorAdapter
from aura.storage.audit_repo import SQLiteAuditRepository


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    root_logger = logging.getLogger("aura")
    if not root_logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%SZ",
        )
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)
    root_logger.setLevel(level)


def create_app(
    settings: AppSettings | None = None,
    container: AppContainer | None = None,
    ollama_backend: OllamaChatBackend | None = None,
    simulator: BaseSimulatorAdapter | None = None,
    audit_repo: SQLiteAuditRepository | None = None,
    ollama_health_probe: OllamaHealthProbe | None = None,
) -> FastAPI:
    """Create and configure a FastAPI instance for AURA."""
    resolved_settings = settings or get_settings()
    _configure_logging(resolved_settings.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        owns_container = container is None
        active_container = container or AppContainer(
            settings=resolved_settings,
            ollama_backend=ollama_backend,
            simulator=simulator,
            audit_repo=audit_repo,
            ollama_health_probe=ollama_health_probe,
        )
        application.state.container = active_container
        logging.getLogger("aura.api").info(
            "AURA API started (env=%s, db=%s, tick_interval=%.3fs)",
            active_container.settings.api_env,
            active_container.settings.db_path,
            active_container.settings.sim_tick_interval_s,
        )
        try:
            yield
        finally:
            if owns_container:
                await active_container.shutdown()
            else:
                await active_container.background_runner.shutdown()

    application = FastAPI(
        title=resolved_settings.api_title,
        version=resolved_settings.api_version,
        description="Universal Autonomous Mission Management & Decision Engine API (Simulated Environment)",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_allow_origins,
        allow_credentials=resolved_settings.cors_allow_credentials,
        allow_methods=resolved_settings.cors_allow_methods,
        allow_headers=resolved_settings.cors_allow_headers,
    )

    register_exception_handlers(application)

    api_v1 = APIRouter(prefix="/api/v1")
    api_v1.include_router(health.router)
    api_v1.include_router(missions.router)
    api_v1.include_router(approvals.router)
    api_v1.include_router(telemetry.router)
    application.include_router(api_v1)

    return application


app = create_app()
