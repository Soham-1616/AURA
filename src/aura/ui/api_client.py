"""Dedicated HTTP API client for AURA Streamlit dashboard communication with FastAPI."""

from __future__ import annotations

from datetime import datetime
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

TModel = TypeVar("TModel", bound=BaseModel)


class UIModel(BaseModel):
    """Permissive UI DTO base matching backend JSON contracts without backend imports."""

    model_config = ConfigDict(extra="ignore")


# ---------------------------------------------------------------------------
# UI Response DTOs mirroring FastAPI /api/v1 JSON contracts
# ---------------------------------------------------------------------------


class HealthData(UIModel):
    status: str
    backend_status: str
    database_status: str
    simulator_status: str
    ollama_status: str
    ollama_models: list[str] = Field(default_factory=list)
    api_env: str
    version: str
    timestamp_utc: datetime


class SectorData(UIModel):
    sector_id: str
    description: str = ""
    lat_deg: float
    lon_deg: float
    east_m: float
    north_m: float
    recommended_alt_m: float
    default_inspect_duration_s: float


class NoGoZoneData(UIModel):
    zone_id: str
    description: str = ""
    min_altitude_m: float
    max_altitude_m: float
    polygon_enu: list[tuple[float, float]] = Field(default_factory=list)


class BoundariesData(UIModel):
    min_east_m: float
    max_east_m: float
    min_north_m: float
    max_north_m: float


class AltitudeRestrictionsData(UIModel):
    min_altitude_m: float
    max_altitude_m: float


class ScenarioData(UIModel):
    scenario_id: str
    name: str
    description: str = ""
    is_simulated: bool = True
    home_base_enu: tuple[float, float]
    boundaries_enu: BoundariesData
    altitude_restrictions: AltitudeRestrictionsData
    sectors: list[SectorData] = Field(default_factory=list)
    no_go_zones: list[NoGoZoneData] = Field(default_factory=list)


class ScenarioListData(UIModel):
    count: int
    scenarios: list[ScenarioData] = Field(default_factory=list)


class MissionIntentData(UIModel):
    mission_id: str
    vehicle_id: str
    scenario_id: str
    goal_type: str
    target_sector: str | None = None
    target_lat_deg: float | None = None
    target_lon_deg: float | None = None
    requested_altitude_m: float
    inspect_duration_s: float
    avoid_zone_ids: list[str] = Field(default_factory=list)
    return_to_base: bool
    initial_battery_pct: float = 100.0


class WaypointData(UIModel):
    step: int
    action: str
    east_m: float
    north_m: float
    altitude_m: float
    lat_deg: float | None = None
    lon_deg: float | None = None
    hold_duration_s: float = 0.0
    speed_mps: float | None = None


class EnergyReportData(UIModel):
    takeoff_pct: float
    climb_pct: float
    outbound_cruise_pct: float
    inspect_hover_pct: float
    return_cruise_pct: float
    descent_pct: float
    landing_pct: float
    total_required_pct: float
    initial_battery_pct: float
    estimated_remaining_pct: float
    min_reserve_pct: float
    is_feasible: bool


class SafetyRuleData(UIModel):
    rule_id: str
    description: str
    passed: bool
    measured_value: str | float | None = None
    threshold: str | float | None = None
    reason: str


class SafetyReportData(UIModel):
    status: str
    checked_at_utc: datetime
    rules: list[SafetyRuleData] = Field(default_factory=list)
    blocking_reasons: list[str] = Field(default_factory=list)


class ReviewPacketData(UIModel):
    mission_id: str
    original_instruction: str
    interpreted_intent: MissionIntentData
    waypoints: list[WaypointData] = Field(default_factory=list)
    total_distance_m: float
    estimated_duration_s: float
    energy_report: EnergyReportData
    safety_report: SafetyReportData
    plan_hash: str


class PlannedMissionData(UIModel):
    mission_id: str
    vehicle_id: str
    scenario_id: str
    intent: MissionIntentData
    waypoints: list[WaypointData] = Field(default_factory=list)
    total_distance_m: float
    estimated_duration_s: float
    energy_report: EnergyReportData
    safety_report: SafetyReportData
    plan_hash: str


class ExecutionStateData(UIModel):
    mission_id: str
    phase: str
    operator_approved: bool = False
    approved_plan_hash: str | None = None
    current_waypoint_index: int = 0
    position_enu: tuple[float, float, float] | None = None
    battery_pct: float | None = None
    last_telemetry_utc: datetime | None = None
    is_telemetry_stale: bool = False
    error_message: str | None = None


class TelemetrySnapshotData(UIModel):
    mission_id: str | None = None
    vehicle_id: str
    timestamp_utc: datetime
    sim_elapsed_s: float
    phase: str
    current_waypoint_index: int
    east_m: float
    north_m: float
    altitude_m: float
    lat_deg: float | None = None
    lon_deg: float | None = None
    gps_fix_valid: bool = True
    velocity_enu_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ground_speed_mps: float
    heading_deg: float
    battery_pct: float
    link_ok: bool = True
    is_stale: bool = False
    active_faults: list[str] = Field(default_factory=list)
    status_message: str = ""


class MissionSubmitData(UIModel):
    mission_id: str
    parse_status: str
    workflow_status: str
    awaiting_approval: bool = False
    interpreted_intent: MissionIntentData | None = None
    clarification_questions: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    review_packet: ReviewPacketData | None = None
    safety_report: SafetyReportData | None = None
    error_message: str | None = None


class MissionSummaryData(UIModel):
    mission_id: str
    vehicle_id: str
    scenario_id: str
    goal_type: str
    safety_status: str
    current_phase: str
    operator_approved: bool
    approved_by: str | None = None
    plan_hash: str
    created_at_utc: datetime
    updated_at_utc: datetime


class MissionListData(UIModel):
    count: int
    missions: list[MissionSummaryData] = Field(default_factory=list)


class MissionDetailData(UIModel):
    mission_id: str
    workflow_status: str
    awaiting_approval: bool = False
    current_phase: str
    operator_approved: bool = False
    approved_by: str | None = None
    approved_at_utc: datetime | None = None
    plan_hash: str | None = None
    planned_mission: PlannedMissionData | None = None
    review_packet: ReviewPacketData | None = None
    execution_state: ExecutionStateData | None = None
    latest_telemetry: TelemetrySnapshotData | None = None
    error_message: str | None = None


class MissionActionData(UIModel):
    mission_id: str
    workflow_status: str
    execution_state: ExecutionStateData | None = None
    telemetry: TelemetrySnapshotData | None = None
    message: str


class TelemetryResponseData(UIModel):
    mission_id: str
    is_simulated: bool = True
    telemetry: TelemetrySnapshotData


class TelemetryHistoryItemData(UIModel):
    seq_no: int
    snapshot_id: str
    mission_id: str
    snapshot: TelemetrySnapshotData


class TelemetryHistoryData(UIModel):
    mission_id: str
    is_simulated: bool = True
    count: int
    snapshots: list[TelemetryHistoryItemData] = Field(default_factory=list)


class AuditEventData(UIModel):
    seq_no: int
    event_id: str
    mission_id: str
    event_type: str
    actor: str
    phase: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at_utc: datetime


class AuditHistoryData(UIModel):
    mission_id: str
    count: int
    events: list[AuditEventData] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Client Exceptions
# ---------------------------------------------------------------------------


class AuraApiClientError(Exception):
    """Base error raised by AuraApiClient."""


class BackendConnectionError(AuraApiClientError):
    """Raised when the FastAPI backend is unreachable or times out."""


class BackendHttpError(AuraApiClientError):
    """Raised when the FastAPI backend returns a 4xx or 5xx error response."""

    def __init__(self, status_code: int, error_code: str, message: str) -> None:
        super().__init__(f"[{status_code} {error_code}] {message}")
        self.status_code = status_code
        self.error_code = error_code
        self.message = message


class BackendResponseError(AuraApiClientError):
    """Raised when the backend returns malformed JSON or an unexpected schema."""


# ---------------------------------------------------------------------------
# HTTP Client
# ---------------------------------------------------------------------------


class AuraApiClient:
    """Thread-safe HTTP client communicating exclusively with FastAPI /api/v1 endpoints."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        timeout_s: float = 15.0,
        submit_timeout_s: float = 75.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.strip().rstrip("/")
        self.timeout_s = timeout_s
        self.submit_timeout_s = submit_timeout_s
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout_s,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def _request(
        self,
        method: str,
        path: str,
        response_model: type[TModel],
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> TModel:
        try:
            response = self._client.request(
                method=method,
                url=f"/api/v1{path}",
                json=json_body,
                params=params,
                timeout=timeout_s or self.timeout_s,
            )
        except httpx.TimeoutException as exc:
            raise BackendConnectionError(
                f"Backend request to {path} timed out after {timeout_s or self.timeout_s:.1f}s."
            ) from exc
        except httpx.RequestError as exc:
            raise BackendConnectionError(
                f"Unable to reach AURA backend at {self.base_url}: {exc}"
            ) from exc

        if response.status_code >= 400:
            self._raise_http_error(response)

        try:
            data = response.json()
        except ValueError as exc:
            raise BackendResponseError(
                f"Backend returned invalid JSON for {method} {path}."
            ) from exc

        try:
            return response_model.model_validate(data)
        except ValidationError as exc:
            raise BackendResponseError(
                f"Backend response for {method} {path} did not match expected schema."
            ) from exc

    def _raise_http_error(self, response: httpx.Response) -> None:
        error_code = f"HTTP_{response.status_code}"
        message = f"Request failed with HTTP {response.status_code}."
        try:
            payload = response.json()
            if isinstance(payload, dict):
                error_code = str(payload.get("error_code") or error_code)
                message = str(payload.get("message") or payload.get("detail") or message)
                details = payload.get("details")
                if isinstance(details, list) and details:
                    detail_msgs = [
                        f"{d.get('field')}: {d.get('message')}"
                        if isinstance(d, dict) and d.get("field")
                        else str(d.get("message", ""))
                        for d in details
                        if isinstance(d, dict)
                    ]
                    joined = "; ".join(m for m in detail_msgs if m)
                    if joined:
                        message = f"{message} ({joined})"
        except ValueError:
            pass
        raise BackendHttpError(
            status_code=response.status_code,
            error_code=error_code,
            message=message,
        )

    def get_health(self) -> HealthData:
        return self._request("GET", "/health", HealthData, timeout_s=5.0)

    def list_scenarios(self) -> ScenarioListData:
        return self._request("GET", "/scenarios", ScenarioListData)

    def submit_mission(
        self,
        instruction: str,
        scenario_id: str,
        operator_id: str,
        initial_battery_pct: float = 100.0,
    ) -> MissionSubmitData:
        return self._request(
            "POST",
            "/missions",
            MissionSubmitData,
            json_body={
                "instruction": instruction,
                "scenario_id": scenario_id,
                "operator_id": operator_id,
                "initial_battery_pct": initial_battery_pct,
            },
            timeout_s=self.submit_timeout_s,
        )

    def list_missions(self, limit: int = 50) -> MissionListData:
        return self._request(
            "GET", "/missions", MissionListData, params={"limit": limit}
        )

    def get_mission_detail(self, mission_id: str) -> MissionDetailData:
        return self._request("GET", f"/missions/{mission_id}", MissionDetailData)

    def get_mission_audit(self, mission_id: str) -> AuditHistoryData:
        return self._request("GET", f"/missions/{mission_id}/audit", AuditHistoryData)

    def approve_mission(
        self,
        mission_id: str,
        operator_id: str,
        plan_hash: str,
        reason: str = "",
    ) -> MissionActionData:
        return self._request(
            "POST",
            f"/missions/{mission_id}/approve",
            MissionActionData,
            json_body={
                "operator_id": operator_id,
                "plan_hash": plan_hash,
                "approved": True,
                "reason": reason,
            },
        )

    def reject_mission(
        self,
        mission_id: str,
        operator_id: str,
        reason: str,
    ) -> MissionActionData:
        return self._request(
            "POST",
            f"/missions/{mission_id}/reject",
            MissionActionData,
            json_body={
                "operator_id": operator_id,
                "reason": reason or "Rejected by operator",
            },
        )

    def get_latest_telemetry(self, mission_id: str) -> TelemetryResponseData:
        return self._request(
            "GET", f"/missions/{mission_id}/telemetry", TelemetryResponseData
        )

    def get_telemetry_history(self, mission_id: str) -> TelemetryHistoryData:
        return self._request(
            "GET", f"/missions/{mission_id}/telemetry/history", TelemetryHistoryData
        )

    def pause_mission(self, mission_id: str, operator_id: str) -> MissionActionData:
        return self._request(
            "POST",
            f"/missions/{mission_id}/pause",
            MissionActionData,
            json_body={"operator_id": operator_id, "reason": "Operator pause"},
        )

    def resume_mission(self, mission_id: str, operator_id: str) -> MissionActionData:
        return self._request(
            "POST",
            f"/missions/{mission_id}/resume",
            MissionActionData,
            json_body={"operator_id": operator_id, "reason": "Operator resume"},
        )

    def stop_mission(
        self, mission_id: str, operator_id: str, reason: str = "Operator stop requested"
    ) -> MissionActionData:
        return self._request(
            "POST",
            f"/missions/{mission_id}/stop",
            MissionActionData,
            json_body={"operator_id": operator_id, "reason": reason},
        )

    def emergency_stop(
        self,
        mission_id: str,
        operator_id: str,
        reason: str = "Emergency stop triggered from dashboard",
    ) -> MissionActionData:
        return self._request(
            "POST",
            f"/missions/{mission_id}/emergency-stop",
            MissionActionData,
            json_body={"operator_id": operator_id, "reason": reason},
        )
