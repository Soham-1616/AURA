"""Centralized exception types and FastAPI error handlers (no stack trace leakage)."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from aura.api.schemas import ApiErrorDetail, ApiErrorResponse
from aura.simulation.models import (
    MissionAuthorizationError,
    SimulatorError,
    SimulatorStateError,
)
from aura.storage.database import AuditRepositoryError

logger = logging.getLogger("aura.api")


class ApiError(Exception):
    """Base application-level HTTP exception producing a structured ApiErrorResponse."""

    def __init__(
        self,
        status_code: int,
        error_code: str,
        message: str,
        details: list[ApiErrorDetail] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        self.details = details


class ResourceNotFoundError(ApiError):
    """Raised when a requested mission or scenario does not exist."""

    def __init__(self, message: str, error_code: str = "RESOURCE_NOT_FOUND") -> None:
        super().__init__(
            status_code=status.HTTP_404_NOT_FOUND,
            error_code=error_code,
            message=message,
        )


class StateConflictError(ApiError):
    """Raised on duplicate active execution or invalid mission state transitions."""

    def __init__(self, message: str, error_code: str = "STATE_CONFLICT") -> None:
        super().__init__(
            status_code=status.HTTP_409_CONFLICT,
            error_code=error_code,
            message=message,
        )


class AuthorizationDeniedError(ApiError):
    """Raised when safety approval, operator approval, or plan hash verification fails."""

    def __init__(self, message: str, error_code: str = "AUTHORIZATION_DENIED") -> None:
        super().__init__(
            status_code=status.HTTP_403_FORBIDDEN,
            error_code=error_code,
            message=message,
        )


class ServiceUnavailableError(ApiError):
    """Raised when a required backend subsystem is unavailable."""

    def __init__(self, message: str, error_code: str = "SERVICE_UNAVAILABLE") -> None:
        super().__init__(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code=error_code,
            message=message,
        )


def _extract_request_id(request: Request) -> str | None:
    req_id = getattr(request.state, "request_id", None)
    if isinstance(req_id, str) and req_id:
        return req_id
    return request.headers.get("X-Request-ID")


def build_error_response(
    status_code: int,
    error_code: str,
    message: str,
    details: list[ApiErrorDetail] | None = None,
    request_id: str | None = None,
) -> JSONResponse:
    """Serialize a sanitized ApiErrorResponse into a FastAPI JSONResponse."""
    payload = ApiErrorResponse(
        error_code=error_code,
        message=message,
        details=details,
        request_id=request_id,
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump(mode="json"))


def register_exception_handlers(app: FastAPI) -> None:
    """Attach centralized, non-leaking exception handlers to a FastAPI application."""

    @app.exception_handler(ApiError)
    async def handle_api_error(request: Request, exc: ApiError) -> JSONResponse:
        logger.warning(
            "API error %s (%s) on %s %s: %s",
            exc.status_code,
            exc.error_code,
            request.method,
            request.url.path,
            exc.message,
        )
        return build_error_response(
            status_code=exc.status_code,
            error_code=exc.error_code,
            message=exc.message,
            details=exc.details,
            request_id=_extract_request_id(request),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        sanitized_details: list[ApiErrorDetail] = []
        for err in exc.errors():
            loc = ".".join(str(part) for part in err.get("loc", ()))
            sanitized_details.append(
                ApiErrorDetail(
                    field=loc or None,
                    message=str(err.get("msg", "Invalid input")),
                    error_type=str(err.get("type", "validation_error")),
                )
            )
        logger.info(
            "Request validation failed on %s %s (%d error(s))",
            request.method,
            request.url.path,
            len(sanitized_details),
        )
        return build_error_response(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="VALIDATION_ERROR",
            message="Request validation failed.",
            details=sanitized_details,
            request_id=_extract_request_id(request),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else "HTTP request error."
        return build_error_response(
            status_code=exc.status_code,
            error_code=f"HTTP_{exc.status_code}",
            message=detail,
            request_id=_extract_request_id(request),
        )

    @app.exception_handler(MissionAuthorizationError)
    async def handle_mission_authorization_error(
        request: Request, exc: MissionAuthorizationError
    ) -> JSONResponse:
        logger.warning("Authorization rejected on %s: %s", request.url.path, exc)
        return build_error_response(
            status_code=status.HTTP_403_FORBIDDEN,
            error_code="AUTHORIZATION_DENIED",
            message=str(exc),
            request_id=_extract_request_id(request),
        )

    @app.exception_handler(SimulatorStateError)
    async def handle_simulator_state_error(
        request: Request, exc: SimulatorStateError
    ) -> JSONResponse:
        logger.warning("Simulator state conflict on %s: %s", request.url.path, exc)
        return build_error_response(
            status_code=status.HTTP_409_CONFLICT,
            error_code="SIMULATOR_STATE_CONFLICT",
            message=str(exc),
            request_id=_extract_request_id(request),
        )

    @app.exception_handler(SimulatorError)
    async def handle_simulator_error(
        request: Request, exc: SimulatorError
    ) -> JSONResponse:
        logger.error("Simulator failure on %s: %s", request.url.path, exc)
        return build_error_response(
            status_code=status.HTTP_502_BAD_GATEWAY,
            error_code="SIMULATOR_ERROR",
            message="Simulator execution failed.",
            request_id=_extract_request_id(request),
        )

    @app.exception_handler(AuditRepositoryError)
    async def handle_audit_repo_error(
        request: Request, exc: AuditRepositoryError
    ) -> JSONResponse:
        logger.exception("Audit repository failure on %s", request.url.path)
        return build_error_response(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="AUDIT_PERSISTENCE_ERROR",
            message="Failed to persist or read mission audit data.",
            request_id=_extract_request_id(request),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled internal error on %s %s", request.method, request.url.path)
        return build_error_response(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="INTERNAL_SERVER_ERROR",
            message="An unexpected internal server error occurred.",
            request_id=_extract_request_id(request),
        )
