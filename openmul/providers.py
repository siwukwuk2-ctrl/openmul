"""LLM provider adapters.

A `LLMProvider` is anything with a ``.complete(system, user) -> str`` method.
We ship adapters for OpenAI, Anthropic, Ollama, plus a deterministic Mock
provider so the framework is testable without any API keys.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict, Optional, Protocol


class LLMProvider(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


class MockProvider:
    """Deterministic provider for tests/demos.

    Returns canned output keyed by the agent role hinted in the system prompt.
    Each agent's output is tagged so the orchestrator pipeline is exercised
    end-to-end without any network calls.
    """

    name = "mock"

    def __init__(self, responder: Optional[Callable[[str, str], str]] = None) -> None:
        self._responder = responder

    def complete(self, system: str, user: str) -> str:
        if self._responder is not None:
            return self._responder(system, user)
        # Match on the "You are <ROLE>" preamble so we don't get fooled by
        # roles being mentioned in another agent's prompt body.
        first_line = (system.splitlines() or [""])[0].lower()
        if "planner" in first_line:
            return (
                "1. ANALYST: break down the query and reason about it.\n"
                "2. CRITIC: review the analyst's reasoning.\n"
                "3. SYNTHESIZER: produce final user-facing answer."
            )
        if "synthesizer" in first_line:
            return f"(mock answer) {user.strip().splitlines()[0][:200]}"
        if "critic" in first_line:
            return "OK. No errors detected. confidence=0.95"
        if "analyst" in first_line:
            return (
                "- Parsed the query.\n"
                "- Applied direct reasoning.\n"
                "- Result: see synthesizer."
            )
        return "(mock) no-op"


class OpenAIProvider:
    """Adapter for the OpenAI Chat Completions API.

    Requires the ``openai`` package. Reads ``OPENAI_API_KEY`` and (optionally)
    ``OPENAI_BASE_URL`` from the environment, but both can be overridden via
    constructor args.

    This adapter also works against any OpenAI-compatible endpoint (LiteLLM,
    DeepSeek, Z.ai / GLM, Groq, vLLM, OpenRouter, custom proxies, …) by
    pointing ``base_url`` at the ``/v1`` root of that service.
    """

    name = "openai"

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        # Each agent is hard-capped at 120 words by its system prompt, so a
        # generous-but-not-huge token budget keeps reasoning models snappy.
        max_tokens: int = 1024,
        temperature: float = 0.2,
        max_retries: int = 8,
        retry_backoff: float = 0.75,
        retry_backoff_cap: float = 8.0,
        **client_kwargs: Any,
    ) -> None:
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:  # pragma: no cover - import guard
            raise ImportError(
                "openai package not installed. Run: pip install 'openmul[openai]'"
            ) from exc
        if api_key is not None:
            client_kwargs.setdefault("api_key", api_key)
        if base_url is not None:
            client_kwargs.setdefault("base_url", base_url)
        self._client = OpenAI(**client_kwargs)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_retries = max(1, max_retries)
        self.retry_backoff = max(0.0, retry_backoff)
        self.retry_backoff_cap = max(self.retry_backoff, retry_backoff_cap)

    def complete(self, system: str, user: str) -> str:
        import time

        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries):
            if attempt > 0 and self.retry_backoff > 0:
                # Exponential backoff (capped) — flaky proxies often recover
                # within a few seconds.
                delay = min(self.retry_backoff * (2 ** (attempt - 1)), self.retry_backoff_cap)
                time.sleep(delay)
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
            except Exception as exc:  # noqa: BLE001 — bubble up after retries
                last_error = exc
                continue
            if resp.choices:
                return (resp.choices[0].message.content or "").strip()
            # Some OpenAI-compatible endpoints (notably reasoning-model
            # proxies) intermittently return choices=null with zero
            # completion tokens. Retry a couple of times before giving up.
            last_error = RuntimeError(
                "OpenAI-compatible endpoint returned no choices "
                f"(attempt {attempt + 1}/{self.max_retries}); "
                "model may have hit max_tokens during reasoning."
            )
        raise RuntimeError(
            f"OpenAI-compatible endpoint failed after {self.max_retries} attempts: {last_error}"
        )


class AnthropicProvider:
    """Adapter for Anthropic's Messages API."""

    name = "anthropic"

    def __init__(self, model: str = "claude-3-5-sonnet-latest", **client_kwargs: Any) -> None:
        try:
            from anthropic import Anthropic  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "anthropic package not installed. Run: pip install 'openmul[anthropic]'"
            ) from exc
        self._client = Anthropic(**client_kwargs)
        self.model = model

    def complete(self, system: str, user: str) -> str:
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        parts = []
        for block in resp.content:
            text = getattr(block, "text", None)
            if text:
                parts.append(text)
        return "".join(parts).strip()


class OllamaProvider:
    """Adapter for a local Ollama server (default: http://localhost:11434)."""

    name = "ollama"

    def __init__(
        self,
        model: str = "llama3.1",
        base_url: str = "http://localhost:11434",
    ) -> None:
        try:
            import httpx  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "httpx not installed. Run: pip install 'openmul[http]'"
            ) from exc
        self._httpx = httpx
        self.model = model
        self.base_url = base_url.rstrip("/")

    def complete(self, system: str, user: str) -> str:
        payload: Dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {"temperature": 0.2},
        }
        resp = self._httpx.post(
            f"{self.base_url}/api/chat", json=payload, timeout=120
        )
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict) and "message" in data:
            return (data["message"].get("content") or "").strip()
        return json.dumps(data)


def get_provider(name: Optional[str] = None) -> LLMProvider:
    """Resolve a provider by name (or env var ``OPENMUL_PROVIDER``).

    Defaults to ``mock`` so the package always works out of the box.
    """

    chosen = (name or os.environ.get("OPENMUL_PROVIDER") or "mock").lower()
    if chosen == "mock":
        return MockProvider()
    if chosen in ("openai", "custom", "openai_compatible"):
        # "custom" / "openai_compatible" are aliases for the OpenAI adapter
        # used against an arbitrary OpenAI-compatible endpoint. They look at
        # OPENMUL_BASE_URL first (preferred) and fall back to OPENAI_BASE_URL.
        base_url = (
            os.environ.get("OPENMUL_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or None
        )
        api_key = os.environ.get("OPENMUL_API_KEY") or os.environ.get("OPENAI_API_KEY")
        default_model = "gpt-4o-mini"
        kwargs: Dict[str, Any] = {
            "model": os.environ.get("OPENMUL_MODEL", default_model),
            "api_key": api_key,
            "base_url": base_url,
        }
        for env_name, kwarg_name, cast in (
            ("OPENMUL_MAX_TOKENS", "max_tokens", int),
            ("OPENMUL_MAX_RETRIES", "max_retries", int),
            ("OPENMUL_RETRY_BACKOFF", "retry_backoff", float),
            ("OPENMUL_TEMPERATURE", "temperature", float),
        ):
            raw = os.environ.get(env_name)
            if raw:
                try:
                    kwargs[kwarg_name] = cast(raw)
                except ValueError:
                    pass
        return OpenAIProvider(**kwargs)
    if chosen == "anthropic":
        return AnthropicProvider(
            model=os.environ.get("OPENMUL_MODEL", "claude-3-5-sonnet-latest")
        )
    if chosen == "ollama":
        return OllamaProvider(
            model=os.environ.get("OPENMUL_MODEL", "llama3.1"),
            base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    raise ValueError(f"Unknown provider: {chosen!r}")
