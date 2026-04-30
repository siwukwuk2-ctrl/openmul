"""Orchestrator that wires PLANNER → ANALYST ↔ CRITIC → SYNTHESIZER."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, List, Optional

from openmul.agents import Analyst, Critic, Planner, Synthesizer
from openmul.providers import LLMProvider, get_provider
from openmul.types import AgentMessage, RunResult

OnMessage = Callable[[AgentMessage], None]

_TRIVIAL_PATTERNS = [
    re.compile(r"^\s*(hi|hello|hey|halo|hai|test|ping)\b", re.IGNORECASE),
    re.compile(r"^\s*\d+\s*[+\-*/]\s*\d+\s*=?\s*\?*\s*$"),
]


def _looks_trivial(query: str) -> bool:
    """Heuristic for the failsafe path.

    Trivial = very short, greeting, or a one-shot arithmetic/yes-no question.
    Anything longer than ~80 chars or containing a question mark plus a comma
    is treated as complex.
    """
    q = query.strip()
    if not q:
        return True
    if len(q) <= 24 and "?" not in q:
        return True
    for pat in _TRIVIAL_PATTERNS:
        if pat.search(q):
            return True
    return False


@dataclass
class OpenMul:
    """High-level entrypoint to the OpenMul pipeline."""

    provider: LLMProvider
    max_iterations: int = 2
    confidence_threshold: float = 0.9

    @classmethod
    def from_provider_name(cls, name: Optional[str] = None, **kwargs) -> "OpenMul":
        return cls(provider=get_provider(name), **kwargs)

    def run(
        self,
        query: str,
        on_message: Optional[OnMessage] = None,
    ) -> RunResult:
        """Execute the multi-agent pipeline.

        ``on_message`` is invoked once for every ``AgentMessage`` as it is
        produced, in order — useful for streaming progress to a UI (e.g. the
        Telegram bot) instead of waiting for the final synthesised answer.
        Exceptions raised inside the callback are swallowed so a buggy UI
        never breaks the pipeline.
        """
        messages: List[AgentMessage] = []

        def emit(msg: AgentMessage) -> None:
            messages.append(msg)
            if on_message is not None:
                try:
                    on_message(msg)
                except Exception:  # noqa: BLE001 — UI errors must not break the run
                    pass

        if _looks_trivial(query):
            synth = Synthesizer(self.provider).direct(query)
            emit(synth)
            return RunResult(
                query=query,
                answer=synth.output,
                messages=messages,
                confidence=1.0,
                iterations=0,
                skipped_multi_agent=True,
            )

        planner = Planner(self.provider)
        analyst = Analyst(self.provider)
        critic = Critic(self.provider)
        synthesizer = Synthesizer(self.provider)

        plan_msg = planner.plan(query)
        emit(plan_msg)

        analyst_msg = analyst.analyze(query, plan_msg.output)
        emit(analyst_msg)

        critic_msg = critic.review(query, analyst_msg.output)
        emit(critic_msg)
        confidence = Critic.parse_confidence(critic_msg.output)

        iterations = 1
        while confidence < self.confidence_threshold and iterations < self.max_iterations:
            analyst_msg = analyst.analyze(query, plan_msg.output, critic_msg.output)
            emit(analyst_msg)
            critic_msg = critic.review(query, analyst_msg.output)
            emit(critic_msg)
            confidence = Critic.parse_confidence(critic_msg.output)
            iterations += 1

        validated = [plan_msg, analyst_msg, critic_msg]
        synth_msg = synthesizer.synthesize(query, validated)
        emit(synth_msg)

        return RunResult(
            query=query,
            answer=synth_msg.output,
            messages=messages,
            confidence=confidence,
            iterations=iterations,
            skipped_multi_agent=False,
        )


def run(
    query: str,
    provider: Optional[str] = None,
    on_message: Optional[OnMessage] = None,
    **kwargs,
) -> RunResult:
    """Convenience function: ``openmul.run("What is X?")``."""
    return OpenMul.from_provider_name(provider, **kwargs).run(query, on_message=on_message)
