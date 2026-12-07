"""Modular local Ollama client with structured JSON output and fallback handling."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

import httpx
import ollama
from pydantic import BaseModel, Field, ValidationError

from aura.core.schemas import StrictBaseModel

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class OllamaClientError(Exception):
    """Base exception for local Ollama inference failures."""


class OllamaUnavailableError(OllamaClientError):
    """Raised when the local Ollama daemon cannot be reached."""


class OllamaModelNotFoundError(OllamaClientError):
    """Raised when the requested Ollama model is not installed locally."""


class OllamaTimeoutError(OllamaClientError):
    """Raised when the Ollama inference call exceeds the configured timeout."""


class OllamaInvalidOutputError(OllamaClientError):
    """Raised when model output is empty, invalid JSON, or fails schema validation."""


class OllamaChatBackend(Protocol):
    """Minimal protocol matching ollama.Client.chat for dependency injection and testing."""

    def chat(
        self,
        model: str = "",
        messages: list[dict[str, str]] | None = None,
        *,
        format: dict[str, Any] | str | None = None,
        options: dict[str, Any] | None = None,
    ) -> Any: ...


class OllamaClientConfig(StrictBaseModel):
    """Configuration for offline local Ollama inference."""

    host: str = Field(default="http://localhost:11434", min_length=1)
    primary_model: str = Field(default="qwen2.5:7b", min_length=1)
    fallback_model: str | None = Field(default="qwen2.5:3b")
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    timeout_s: float = Field(default=60.0, gt=0.0)


@dataclass(frozen=True)
class OllamaGenerationResult:
    """Validated structured output returned by OllamaStructuredClient."""

    parsed: BaseModel
    model_used: str
    fallback_used: bool
    raw_content: str


def _extract_content(response: Any) -> str:
    if isinstance(response, dict):
        message = response.get("message")
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, str):
                return content
    message_obj = getattr(response, "message", None)
    content_attr = getattr(message_obj, "content", None)
    if isinstance(content_attr, str):
        return content_attr
    raise OllamaInvalidOutputError("Ollama response missing message.content string")


def _is_model_not_found(exc: ollama.ResponseError) -> bool:
    msg = (getattr(exc, "error", "") or str(exc)).lower()
    return exc.status_code == 404 or "not found" in msg


class OllamaStructuredClient:
    """Client requesting strict Pydantic-validated JSON from a local Ollama daemon."""

    def __init__(
        self,
        config: OllamaClientConfig | None = None,
        backend: OllamaChatBackend | None = None,
    ) -> None:
        self.config = config or OllamaClientConfig()
        self._backend: OllamaChatBackend = backend or ollama.Client(
            host=self.config.host,
            timeout=self.config.timeout_s,
        )

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[SchemaT],
    ) -> OllamaGenerationResult:
        """Invoke primary model (with optional fallback) and strictly validate JSON against schema."""
        models_to_try = [self.config.primary_model]
        if (
            self.config.fallback_model
            and self.config.fallback_model != self.config.primary_model
        ):
            models_to_try.append(self.config.fallback_model)

        last_error: OllamaClientError | None = None
        for idx, model_name in enumerate(models_to_try):
            fallback_used = idx > 0
            try:
                raw_content = self._invoke_chat(
                    model_name=model_name,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    json_schema=response_schema.model_json_schema(),
                )
                parsed = self._validate_json(raw_content, response_schema)
                return OllamaGenerationResult(
                    parsed=parsed,
                    model_used=model_name,
                    fallback_used=fallback_used,
                    raw_content=raw_content,
                )
            except OllamaUnavailableError:
                # Daemon is unreachable; fallback model on same host cannot succeed.
                raise
            except (OllamaModelNotFoundError, OllamaTimeoutError, OllamaInvalidOutputError) as exc:
                last_error = exc
                if idx < len(models_to_try) - 1:
                    continue
                raise

        assert last_error is not None
        raise last_error

    def _invoke_chat(
        self,
        model_name: str,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
    ) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            response = self._backend.chat(
                model=model_name,
                messages=messages,
                format=json_schema,
                options={"temperature": self.config.temperature},
            )
        except ollama.ResponseError as exc:
            if _is_model_not_found(exc):
                raise OllamaModelNotFoundError(
                    f"Ollama model '{model_name}' not found (status {exc.status_code}): {exc.error}"
                ) from exc
            raise OllamaClientError(
                f"Ollama API error for model '{model_name}' (status {exc.status_code}): {exc.error}"
            ) from exc
        except (httpx.TimeoutException, TimeoutError) as exc:
            raise OllamaTimeoutError(
                f"Ollama request to '{model_name}' timed out after {self.config.timeout_s}s"
            ) from exc
        except (httpx.ConnectError, ConnectionError, OSError) as exc:
            raise OllamaUnavailableError(
                f"Unable to connect to local Ollama daemon at '{self.config.host}': {exc}"
            ) from exc

        return _extract_content(response)

    def _validate_json(self, raw_content: str, response_schema: type[SchemaT]) -> SchemaT:
        if not raw_content or not raw_content.strip():
            raise OllamaInvalidOutputError("Ollama returned an empty response")
        try:
            payload = json.loads(raw_content)
        except json.JSONDecodeError as exc:
            raise OllamaInvalidOutputError(f"Ollama returned malformed JSON: {exc}") from exc
        try:
            return response_schema.model_validate(payload)
        except ValidationError as exc:
            raise OllamaInvalidOutputError(
                f"Ollama JSON failed schema validation: {exc}"
            ) from exc
