"""Unit tests for the modular OllamaStructuredClient (mocked backend, offline)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import ollama
import pytest
from pydantic import Field

from aura.ai.ollama_client import (
    OllamaClientConfig,
    OllamaInvalidOutputError,
    OllamaModelNotFoundError,
    OllamaStructuredClient,
    OllamaTimeoutError,
    OllamaUnavailableError,
)
from aura.core.schemas import StrictBaseModel


class _DemoSchema(StrictBaseModel):
    sector: str
    altitude_m: float = Field(..., gt=0.0)


class _StubBackend:
    def __init__(self, handler: Any) -> None:
        self.calls: list[dict[str, Any]] = []
        self._handler = handler

    def chat(
        self,
        model: str = "",
        messages: list[dict[str, str]] | None = None,
        *,
        format: dict[str, Any] | str | None = None,
        options: dict[str, Any] | None = None,
    ) -> Any:
        self.calls.append(
            {"model": model, "messages": messages, "format": format, "options": options}
        )
        return self._handler(model, messages, format, options)


def test_primary_model_structured_json_success() -> None:
    backend = _StubBackend(
        lambda m, msg, fmt, opts: {
            "message": {"content": json.dumps({"sector": "sector_alpha", "altitude_m": 50.0})}
        }
    )
    client = OllamaStructuredClient(OllamaClientConfig(temperature=0.0, timeout_s=30.0), backend=backend)

    result = client.generate_structured("sys", "user", _DemoSchema)
    assert isinstance(result.parsed, _DemoSchema)
    assert result.parsed.sector == "sector_alpha"
    assert result.model_used == "qwen2.5:7b"
    assert result.fallback_used is False
    assert backend.calls[0]["options"] == {"temperature": 0.0}
    assert isinstance(backend.calls[0]["format"], dict)


def test_connection_failure_raises_unavailable_without_fallback_delay() -> None:
    def fail_connect(m, msg, fmt, opts):
        raise httpx.ConnectError("Connection refused")

    backend = _StubBackend(fail_connect)
    client = OllamaStructuredClient(backend=backend)
    with pytest.raises(OllamaUnavailableError, match="Unable to connect"):
        client.generate_structured("sys", "user", _DemoSchema)
    assert len(backend.calls) == 1


def test_primary_model_missing_falls_back_to_3b() -> None:
    def handler(model, msg, fmt, opts):
        if model == "qwen2.5:7b":
            raise ollama.ResponseError("model 'qwen2.5:7b' not found", status_code=404)
        return {"message": {"content": json.dumps({"sector": "sector_bravo", "altitude_m": 40.0})}}

    backend = _StubBackend(handler)
    client = OllamaStructuredClient(backend=backend)
    result = client.generate_structured("sys", "user", _DemoSchema)

    assert result.model_used == "qwen2.5:3b"
    assert result.fallback_used is True
    assert result.parsed.sector == "sector_bravo"
    assert [c["model"] for c in backend.calls] == ["qwen2.5:7b", "qwen2.5:3b"]


def test_both_models_missing_raises_model_not_found() -> None:
    def handler(model, msg, fmt, opts):
        raise ollama.ResponseError(f"model '{model}' not found", status_code=404)

    backend = _StubBackend(handler)
    client = OllamaStructuredClient(backend=backend)
    with pytest.raises(OllamaModelNotFoundError):
        client.generate_structured("sys", "user", _DemoSchema)
    assert [c["model"] for c in backend.calls] == ["qwen2.5:7b", "qwen2.5:3b"]


def test_fallback_invalid_output_cannot_bypass_validation() -> None:
    def handler(model, msg, fmt, opts):
        if model == "qwen2.5:7b":
            raise ollama.ResponseError("model 'qwen2.5:7b' not found", status_code=404)
        # Fallback returns negative altitude violating schema gt=0.0
        return {"message": {"content": json.dumps({"sector": "sector_alpha", "altitude_m": -10.0})}}

    backend = _StubBackend(handler)
    client = OllamaStructuredClient(backend=backend)
    with pytest.raises(OllamaInvalidOutputError, match="schema validation"):
        client.generate_structured("sys", "user", _DemoSchema)


def test_malformed_json_and_timeout_errors() -> None:
    bad_json_backend = _StubBackend(
        lambda m, msg, fmt, opts: {"message": {"content": "{not valid json"}}
    )
    client_bad = OllamaStructuredClient(
        OllamaClientConfig(fallback_model=None), backend=bad_json_backend
    )
    with pytest.raises(OllamaInvalidOutputError, match="malformed JSON"):
        client_bad.generate_structured("sys", "user", _DemoSchema)

    def raise_timeout(m, msg, fmt, opts):
        raise httpx.ReadTimeout("timed out")

    timeout_backend = _StubBackend(raise_timeout)
    client_timeout = OllamaStructuredClient(
        OllamaClientConfig(fallback_model=None, timeout_s=5.0), backend=timeout_backend
    )
    with pytest.raises(OllamaTimeoutError, match="timed out"):
        client_timeout.generate_structured("sys", "user", _DemoSchema)
