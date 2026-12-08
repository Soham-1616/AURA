"""Environment-configurable application settings for the AURA FastAPI backend."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Typed application settings loaded from environment variables (prefix AURA_)."""

    model_config = SettingsConfigDict(
        env_prefix="AURA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API & runtime environment
    api_env: Literal["development", "staging", "production", "test"] = "development"
    api_title: str = Field(default="AURA Mission Management API", min_length=1)
    api_version: str = Field(default="0.1.0", min_length=1)
    api_host: str = Field(default="127.0.0.1", min_length=1)
    api_port: int = Field(default=8000, ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # Persistence & world configuration paths
    db_path: Path = Field(default=Path("data/aura_audit.db"))
    vehicle_profile_path: Path = Field(default=Path("configs/vehicles/uav_drone.yaml"))
    scenarios_dir: Path = Field(default=Path("scenarios"))

    # Background simulation execution parameters
    sim_tick_interval_s: float = Field(default=0.25, gt=0.0, le=60.0)
    sim_step_dt_s: float = Field(default=1.0, gt=0.0, le=60.0)

    # Local Ollama inference settings
    ollama_host: str = Field(default="http://localhost:11434", min_length=1)
    ollama_primary_model: str = Field(default="qwen2.5:7b", min_length=1)
    ollama_fallback_model: str | None = Field(default="qwen2.5:3b")
    ollama_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    ollama_timeout_s: float = Field(default=60.0, gt=0.0)
    ollama_health_timeout_s: float = Field(default=2.0, gt=0.0, le=30.0)

    # CORS policy (restricted by default to local Streamlit origins)
    cors_allow_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:8501", "http://127.0.0.1:8501"]
    )
    cors_allow_methods: list[str] = Field(default_factory=lambda: ["GET", "POST"])
    cors_allow_headers: list[str] = Field(default_factory=lambda: ["*"])
    cors_allow_credentials: bool = False

    @field_validator("ollama_fallback_model", mode="before")
    @classmethod
    def normalize_empty_fallback(cls, value: str | None) -> str | None:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("cors_allow_origins")
    @classmethod
    def normalize_cors_origins(cls, origins: list[str]) -> list[str]:
        cleaned = [origin.strip() for origin in origins if origin.strip()]
        if not cleaned:
            raise ValueError("cors_allow_origins must contain at least one origin")
        return cleaned

    @model_validator(mode="after")
    def validate_cors_credentials_policy(self) -> AppSettings:
        if self.cors_allow_credentials and "*" in self.cors_allow_origins:
            raise ValueError(
                "cors_allow_credentials cannot be True when cors_allow_origins contains '*'"
            )
        return self


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached AppSettings instance (call get_settings.cache_clear() in tests)."""
    return AppSettings()
