"""Natural-language mission parser converting operator text into validated MissionIntent."""

from __future__ import annotations

import math
import re
from enum import Enum

from pydantic import Field, ValidationError

from aura.ai.ollama_client import (
    OllamaClientError,
    OllamaInvalidOutputError,
    OllamaModelNotFoundError,
    OllamaStructuredClient,
    OllamaTimeoutError,
    OllamaUnavailableError,
)
from aura.core.config import ScenarioConfig, VehicleProfile
from aura.core.schemas import (
    MissionAction,
    MissionGoalType,
    MissionIntent,
    StrictBaseModel,
)

DEFAULT_MAX_PROMPT_CHARS = 2000
_FLOAT_PATTERN = re.compile(r"[-+]?\d+(?:\.\d+)?")


class LLMExtractionStatus(str, Enum):
    """Status returned by the local LLM inside its structured extraction JSON."""

    COMPLETE = "complete"
    CLARIFICATION_NEEDED = "clarification_needed"
    INVALID_REQUEST = "invalid_request"


class LLMExtractedMission(StrictBaseModel):
    """Intermediate structured JSON schema requested from Ollama."""

    status: LLMExtractionStatus
    goal_type: MissionGoalType | None = None
    target_sector: str | None = None
    target_lat_deg: float | None = None
    target_lon_deg: float | None = None
    requested_altitude_m: float | None = None
    inspect_duration_s: float | None = None
    requested_actions: list[str] = Field(default_factory=list)
    avoid_zone_ids: list[str] = Field(default_factory=list)
    return_to_base: bool | None = None
    missing_fields: list[str] = Field(default_factory=list)
    clarification_questions: list[str] = Field(default_factory=list)
    rejection_reason: str | None = None


class ParseStatus(str, Enum):
    """Deterministic outcome classification for NL mission parsing."""

    PARSED = "PARSED"
    CLARIFICATION_NEEDED = "CLARIFICATION_NEEDED"
    INVALID_INPUT = "INVALID_INPUT"
    INVALID_MODEL_OUTPUT = "INVALID_MODEL_OUTPUT"
    LLM_UNAVAILABLE = "LLM_UNAVAILABLE"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"


class MissionParseResult(StrictBaseModel):
    """Validated result of parsing an operator instruction."""

    status: ParseStatus
    intent: MissionIntent | None = None
    clarification_questions: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    model_used: str | None = None
    fallback_used: bool = False
    error_message: str | None = None


def _build_system_prompt(profile: VehicleProfile, scenario: ScenarioConfig) -> str:
    sectors_desc = "\n".join(
        f"  - {sector_id}: {sector.description or 'sector'}"
        for sector_id, sector in scenario.named_sectors.items()
    )
    zones_desc = ", ".join(z.zone_id for z in scenario.no_go_zones) or "none"
    allowed_actions = ", ".join(a.value for a in profile.navigation.allowed_actions)

    return (
        "You are AURA's Mission Intent Parser for an offline autonomous UAV.\n"
        "Convert the operator's natural-language instruction into strict JSON matching the schema.\n\n"
        f"Active Vehicle Profile: {profile.vehicle_id} ({profile.vehicle_type})\n"
        f"Permitted Actions: [{allowed_actions}]\n"
        f"Vehicle Altitude Range: {profile.limits.min_altitude_m}m to {profile.limits.max_altitude_m}m\n"
        f"Active Scenario: {scenario.scenario_id}\n"
        f"Available Named Sectors (ONLY use exact IDs from this list):\n{sectors_desc}\n"
        f"Known No-Go Zones: [{zones_desc}]\n\n"
        "STRICT RULES:\n"
        "1. NEVER invent or guess latitude/longitude coordinates. Only populate target_lat_deg and "
        "target_lon_deg if the operator explicitly wrote numeric coordinates in their message.\n"
        "2. ONLY use sector IDs from the Available Named Sectors list. If the user names a location "
        "not in the list, set status='invalid_request' or 'clarification_needed'.\n"
        "3. ONLY map to Permitted Actions. If the user asks for an unsupported action (e.g. drop payload, "
        "land on water, attack, etc.), set status='invalid_request' and populate requested_actions.\n"
        "4. If target location OR target altitude is missing or ambiguous, set status='clarification_needed', "
        "list missing_fields, and write clear clarification_questions.\n"
        "5. Do not fabricate missing parameters."
    )


def _normalize_sector_id(raw_sector: str, scenario: ScenarioConfig) -> str | None:
    if raw_sector in scenario.named_sectors:
        return raw_sector
    normalized = raw_sector.strip().lower().replace(" ", "_").replace("-", "_")
    for key in scenario.named_sectors:
        if key.lower() == normalized:
            return key
    return None


def _coordinates_present_in_prompt(
    instruction: str, lat_deg: float, lon_deg: float
) -> bool:
    """Verify both extracted coordinates appear as numeric literals in the raw prompt."""
    matches = _FLOAT_PATTERN.findall(instruction)
    if len(matches) < 2:
        return False
    numbers: list[float] = []
    for token in matches:
        try:
            numbers.append(float(token))
        except ValueError:
            continue

    lat_idx = next((i for i, val in enumerate(numbers) if abs(val - lat_deg) <= 1e-6), None)
    if lat_idx is None:
        return False
    lon_idx = next(
        (i for i, val in enumerate(numbers) if i != lat_idx and abs(val - lon_deg) <= 1e-6),
        None,
    )
    return lon_idx is not None


class NaturalLanguageMissionParser:
    """Converts natural-language UAV commands into strictly validated MissionIntent."""

    def __init__(
        self,
        llm_client: OllamaStructuredClient,
        max_prompt_chars: int = DEFAULT_MAX_PROMPT_CHARS,
    ) -> None:
        if max_prompt_chars <= 0:
            raise ValueError("max_prompt_chars must be positive")
        self._client = llm_client
        self._max_prompt_chars = max_prompt_chars

    def parse(
        self,
        mission_id: str,
        instruction: str,
        profile: VehicleProfile,
        scenario: ScenarioConfig,
        initial_battery_pct: float = 100.0,
    ) -> MissionParseResult:
        """Parse and deterministically validate an operator instruction."""
        if not isinstance(instruction, str) or not instruction.strip():
            return MissionParseResult(
                status=ParseStatus.INVALID_INPUT,
                error_message="Mission instruction cannot be empty.",
            )
        if len(instruction) > self._max_prompt_chars:
            return MissionParseResult(
                status=ParseStatus.INVALID_INPUT,
                error_message=(
                    f"Mission instruction length ({len(instruction)}) exceeds maximum "
                    f"allowed length ({self._max_prompt_chars} characters)."
                ),
            )

        system_prompt = _build_system_prompt(profile, scenario)
        try:
            gen_result = self._client.generate_structured(
                system_prompt=system_prompt,
                user_prompt=instruction.strip(),
                response_schema=LLMExtractedMission,
            )
        except (OllamaUnavailableError, OllamaTimeoutError) as exc:
            return MissionParseResult(
                status=ParseStatus.LLM_UNAVAILABLE,
                error_message=str(exc),
            )
        except OllamaModelNotFoundError as exc:
            return MissionParseResult(
                status=ParseStatus.MODEL_UNAVAILABLE,
                error_message=str(exc),
            )
        except (OllamaInvalidOutputError, OllamaClientError) as exc:
            return MissionParseResult(
                status=ParseStatus.INVALID_MODEL_OUTPUT,
                error_message=str(exc),
            )

        extracted = gen_result.parsed
        assert isinstance(extracted, LLMExtractedMission)
        model_used = gen_result.model_used
        fallback_used = gen_result.fallback_used

        # 1. Check requested actions against vehicle profile (fail closed even if LLM marked complete)
        allowed_action_names = {a.value for a in profile.navigation.allowed_actions}
        valid_enum_names = {a.value for a in MissionAction}
        unsupported_actions = [
            act
            for act in extracted.requested_actions
            if act.strip().upper() not in allowed_action_names
            or act.strip().upper() not in valid_enum_names
        ]
        if unsupported_actions:
            return MissionParseResult(
                status=ParseStatus.INVALID_INPUT,
                model_used=model_used,
                fallback_used=fallback_used,
                error_message=f"Unsupported or disallowed action(s): {unsupported_actions}",
            )

        # 2. Prevent LLM coordinate fabrication regardless of status
        has_lat = extracted.target_lat_deg is not None
        has_lon = extracted.target_lon_deg is not None
        if has_lat != has_lon:
            return MissionParseResult(
                status=ParseStatus.INVALID_MODEL_OUTPUT,
                model_used=model_used,
                fallback_used=fallback_used,
                error_message="Model returned partial lat/lon coordinates.",
            )
        if has_lat and has_lon:
            assert extracted.target_lat_deg is not None and extracted.target_lon_deg is not None
            if not (
                math.isfinite(extracted.target_lat_deg)
                and math.isfinite(extracted.target_lon_deg)
            ):
                return MissionParseResult(
                    status=ParseStatus.INVALID_MODEL_OUTPUT,
                    model_used=model_used,
                    fallback_used=fallback_used,
                    error_message="Model returned non-finite coordinates.",
                )
            if not _coordinates_present_in_prompt(
                instruction, extracted.target_lat_deg, extracted.target_lon_deg
            ):
                return MissionParseResult(
                    status=ParseStatus.INVALID_MODEL_OUTPUT,
                    model_used=model_used,
                    fallback_used=fallback_used,
                    error_message=(
                        "Rejected model output: LLM attempted to invent coordinates "
                        "not present in the operator instruction."
                    ),
                )

        # 3. Handle explicit LLM invalid_request / clarification_needed statuses
        if extracted.status == LLMExtractionStatus.INVALID_REQUEST:
            return MissionParseResult(
                status=ParseStatus.INVALID_INPUT,
                model_used=model_used,
                fallback_used=fallback_used,
                error_message=extracted.rejection_reason or "Mission request rejected as invalid.",
            )

        if extracted.status == LLMExtractionStatus.CLARIFICATION_NEEDED:
            questions = extracted.clarification_questions or [
                "Please clarify the target location and requested altitude in meters."
            ]
            return MissionParseResult(
                status=ParseStatus.CLARIFICATION_NEEDED,
                clarification_questions=questions,
                missing_fields=extracted.missing_fields,
                model_used=model_used,
                fallback_used=fallback_used,
                error_message="Clarification required before mission planning.",
            )

        # 4. Validate target sector vs. coordinates
        resolved_sector: str | None = None
        if extracted.target_sector is not None:
            resolved_sector = _normalize_sector_id(extracted.target_sector, scenario)
            if resolved_sector is None:
                return MissionParseResult(
                    status=ParseStatus.INVALID_INPUT,
                    model_used=model_used,
                    fallback_used=fallback_used,
                    error_message=(
                        f"Unknown sector '{extracted.target_sector}' in scenario "
                        f"'{scenario.scenario_id}'. Valid sectors: {list(scenario.named_sectors.keys())}"
                    ),
                )

        if resolved_sector is None and not (has_lat and has_lon):
            return MissionParseResult(
                status=ParseStatus.CLARIFICATION_NEEDED,
                missing_fields=["target_location"],
                clarification_questions=[
                    f"Which target sector ({', '.join(scenario.named_sectors.keys())}) or coordinates should the UAV visit?"
                ],
                model_used=model_used,
                fallback_used=fallback_used,
                error_message="Missing target location.",
            )

        # 5. Validate altitude
        if extracted.requested_altitude_m is None:
            return MissionParseResult(
                status=ParseStatus.CLARIFICATION_NEEDED,
                missing_fields=["requested_altitude_m"],
                clarification_questions=["What target altitude in meters should the UAV fly at?"],
                model_used=model_used,
                fallback_used=fallback_used,
                error_message="Missing requested altitude.",
            )

        if (
            not math.isfinite(extracted.requested_altitude_m)
            or extracted.requested_altitude_m <= 0.0
        ):
            return MissionParseResult(
                status=ParseStatus.INVALID_INPUT,
                model_used=model_used,
                fallback_used=fallback_used,
                error_message=(
                    f"Invalid altitude {extracted.requested_altitude_m}m: must be > 0."
                ),
            )

        # 6. Validate inspect duration and avoid zones
        inspect_duration_s = (
            extracted.inspect_duration_s
            if extracted.inspect_duration_s is not None
            else (
                scenario.named_sectors[resolved_sector].default_inspect_duration_s
                if resolved_sector is not None
                else 30.0
            )
        )
        if not math.isfinite(inspect_duration_s) or inspect_duration_s < 0.0:
            return MissionParseResult(
                status=ParseStatus.INVALID_INPUT,
                model_used=model_used,
                fallback_used=fallback_used,
                error_message=f"Invalid inspect_duration_s: {inspect_duration_s}",
            )

        known_zones = {z.zone_id for z in scenario.no_go_zones}
        invalid_zones = [z for z in extracted.avoid_zone_ids if z not in known_zones]
        if invalid_zones:
            return MissionParseResult(
                status=ParseStatus.INVALID_INPUT,
                model_used=model_used,
                fallback_used=fallback_used,
                error_message=f"Unknown no-go zone(s) referenced: {invalid_zones}",
            )

        return_to_base = (
            extracted.return_to_base
            if extracted.return_to_base is not None
            else profile.safety.require_return_to_base
        )

        # 7. Construct and strictly validate canonical MissionIntent
        try:
            intent = MissionIntent(
                mission_id=mission_id,
                vehicle_id=profile.vehicle_id,
                scenario_id=scenario.scenario_id,
                goal_type=extracted.goal_type or MissionGoalType.INSPECT_AREA,
                target_sector=resolved_sector,
                target_lat_deg=extracted.target_lat_deg,
                target_lon_deg=extracted.target_lon_deg,
                requested_altitude_m=extracted.requested_altitude_m,
                inspect_duration_s=inspect_duration_s,
                avoid_zone_ids=extracted.avoid_zone_ids,
                return_to_base=return_to_base,
                initial_battery_pct=initial_battery_pct,
            )
        except ValidationError as exc:
            return MissionParseResult(
                status=ParseStatus.INVALID_MODEL_OUTPUT,
                model_used=model_used,
                fallback_used=fallback_used,
                error_message=f"MissionIntent validation failed: {exc}",
            )

        return MissionParseResult(
            status=ParseStatus.PARSED,
            intent=intent,
            model_used=model_used,
            fallback_used=fallback_used,
        )
