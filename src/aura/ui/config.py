"""Environment-configurable settings for the AURA Streamlit Operator Dashboard."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class UISettings(BaseSettings):
    """Configuration for the Streamlit dashboard loaded from AURA_UI_* env vars."""

    model_config = SettingsConfigDict(
        env_prefix="AURA_UI_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    backend_url: str = Field(default="http://127.0.0.1:8000", min_length=1)
    request_timeout_s: float = Field(default=15.0, gt=0.0, le=300.0)
    submit_timeout_s: float = Field(default=75.0, gt=0.0, le=600.0)
    telemetry_refresh_interval_s: float = Field(default=1.5, gt=0.2, le=60.0)
    default_operator_id: str = Field(default="operator_1", min_length=1, max_length=64)
    page_title: str = Field(default="AURA — UAV Mission Control", min_length=1)

    @field_validator("backend_url")
    @classmethod
    def strip_trailing_slash(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned:
            raise ValueError("backend_url cannot be empty")
        return cleaned


@lru_cache(maxsize=1)
def get_ui_settings() -> UISettings:
    """Return cached UISettings instance."""
    return UISettings()
