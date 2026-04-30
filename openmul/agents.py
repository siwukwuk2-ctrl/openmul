"""Thin agent wrappers around an `LLMProvider`.

Each agent owns its system prompt and returns a structured `AgentMessage`.
"""

from __future__ import annotations

import re
from typing import List

from openmul import prompts
from openmul.providers import LLMProvider
from openmul.types import AgentMessage


class _Agent:
    name: str = ""
    system: str = ""

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    def _call(self, user: str, task: str) -> AgentMessage:
        output = self.provider.complete(self.system, user)
        return AgentMessage(agent=self.name, task=task, output=output.strip())


class Planner(_Agent):
    name = "PLANNER"
    system = prompts.PLANNER_SYSTEM

    def plan(self, query: str) -> AgentMessage:
        return self._call(
            user=f"User query:\n{query}\n\nProduce the task breakdown.",
            task="Decompose query into sub-tasks",
        )


class Analyst(_Agent):
    name = "ANALYST"
    system = prompts.ANALYST_SYSTEM

    def analyze(self, query: str, plan: str, critic_feedback: str = "") -> AgentMessage:
        feedback = (
            f"\n\nCRITIC feedback to address:\n{critic_feedback}" if critic_feedback else ""
        )
        return self._call(
            user=f"User query:\n{query}\n\nPlan:\n{plan}{feedback}",
            task="Execute reasoning",
        )


class Critic(_Agent):
    name = "CRITIC"
    system = prompts.CRITIC_SYSTEM

    def review(self, query: str, analyst_output: str) -> AgentMessage:
        return self._call(
            user=f"User query:\n{query}\n\nANALYST output:\n{analyst_output}",
            task="Review analyst output",
        )

    @staticmethod
    def parse_confidence(output: str) -> float:
        match = re.search(r"confidence\s*=\s*([0-9]*\.?[0-9]+)", output, re.IGNORECASE)
        if not match:
            return 0.0
        try:
            value = float(match.group(1))
        except ValueError:
            return 0.0
        return max(0.0, min(1.0, value))


class Synthesizer(_Agent):
    name = "SYNTHESIZER"
    system = prompts.SYNTHESIZER_SYSTEM

    def synthesize(self, query: str, validated_messages: List[AgentMessage]) -> AgentMessage:
        rendered = "\n\n".join(m.render() for m in validated_messages) or "(none)"
        return self._call(
            user=(
                f"User query:\n{query}\n\nValidated agent outputs:\n{rendered}\n\n"
                "Produce the final answer to the user."
            ),
            task="Produce final answer",
        )

    def direct(self, query: str) -> AgentMessage:
        """Failsafe: skip the multi-agent dance for trivial queries."""
        return self._call(
            user=f"User query:\n{query}\n\nAnswer directly and concisely.",
            task="Direct answer (failsafe)",
        )
