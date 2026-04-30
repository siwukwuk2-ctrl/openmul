"""Shared dataclasses used across OpenMul."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class AgentMessage:
    """A single structured message emitted by an agent."""

    agent: str  # PLANNER | ANALYST | CRITIC | SYNTHESIZER
    task: str
    output: str

    def render(self) -> str:
        return f"[{self.agent}]\nTask: {self.task}\nOutput:\n{self.output}"


@dataclass
class RunResult:
    """The result of running OpenMul on a query."""

    query: str
    answer: str
    messages: List[AgentMessage] = field(default_factory=list)
    confidence: float = 0.0
    iterations: int = 0
    skipped_multi_agent: bool = False
