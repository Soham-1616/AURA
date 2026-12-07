"""Local AI integration (Ollama client and natural-language mission parser)."""

from aura.ai.mission_parser import (
    DEFAULT_MAX_PROMPT_CHARS,
    LLMExtractedMission,
    LLMExtractionStatus,
    MissionParseResult,
    NaturalLanguageMissionParser,
    ParseStatus,
)
from aura.ai.ollama_client import (
    OllamaClientConfig,
    OllamaClientError,
    OllamaGenerationResult,
    OllamaInvalidOutputError,
    OllamaModelNotFoundError,
    OllamaStructuredClient,
    OllamaTimeoutError,
    OllamaUnavailableError,
)

__all__ = [
    "DEFAULT_MAX_PROMPT_CHARS",
    "LLMExtractedMission",
    "LLMExtractionStatus",
    "MissionParseResult",
    "NaturalLanguageMissionParser",
    "OllamaClientConfig",
    "OllamaClientError",
    "OllamaGenerationResult",
    "OllamaInvalidOutputError",
    "OllamaModelNotFoundError",
    "OllamaStructuredClient",
    "OllamaTimeoutError",
    "OllamaUnavailableError",
    "ParseStatus",
]
