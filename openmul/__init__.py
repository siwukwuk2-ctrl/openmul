"""OpenMul — a lightweight multi-agent system."""

from openmul.orchestrator import OpenMul, run
from openmul.providers import (
    AnthropicProvider,
    LLMProvider,
    MockProvider,
    OllamaProvider,
    OpenAIProvider,
    get_provider,
)
from openmul.types import AgentMessage, RunResult

__all__ = [
    "OpenMul",
    "run",
    "LLMProvider",
    "OpenAIProvider",
    "AnthropicProvider",
    "OllamaProvider",
    "MockProvider",
    "get_provider",
    "AgentMessage",
    "RunResult",
]

__version__ = "0.1.0"
