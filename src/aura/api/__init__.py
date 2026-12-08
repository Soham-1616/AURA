"""FastAPI backend package for AURA mission management.

Phase 1 provides configuration, strict API schemas, and centralized exception
handling. Subsequent phases add background execution, dependencies, routes, and
the FastAPI application factory.
"""

from aura.api.config import AppSettings, get_settings
from aura.api.exceptions import (
    ApiError,
    AuthorizationDeniedError,
    ResourceNotFoundError,
    ServiceUnavailableError,
    StateConflictError,
    register_exception_handlers,
)
from aura.api.schemas import (
    ApiErrorDetail,
    ApiErrorResponse,
    AuditHistoryResponse,
    HealthResponse,
    MissionActionResponse,
    MissionApprovalRequest,
    MissionControlRequest,
    MissionCreateRequest,
    MissionDetailResponse,
    MissionListResponse,
    MissionRejectionRequest,
    MissionSubmitResponse,
    MissionSummary,
    NoGoZoneDTO,
    ScenarioListResponse,
    ScenarioMetadataResponse,
    ScenarioSectorDTO,
    TelemetryHistoryResponse,
    TelemetryResponse,
)

__all__ = [
    "ApiError",
    "ApiErrorDetail",
    "ApiErrorResponse",
    "AppSettings",
    "AuditHistoryResponse",
    "AuthorizationDeniedError",
    "HealthResponse",
    "MissionActionResponse",
    "MissionApprovalRequest",
    "MissionControlRequest",
    "MissionCreateRequest",
    "MissionDetailResponse",
    "MissionListResponse",
    "MissionRejectionRequest",
    "MissionSubmitResponse",
    "MissionSummary",
    "NoGoZoneDTO",
    "ResourceNotFoundError",
    "ScenarioListResponse",
    "ScenarioMetadataResponse",
    "ScenarioSectorDTO",
    "ServiceUnavailableError",
    "StateConflictError",
    "TelemetryHistoryResponse",
    "TelemetryResponse",
    "get_settings",
    "register_exception_handlers",
]
