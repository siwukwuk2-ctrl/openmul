"""Tests for the OpenMul orchestrator using a scripted mock provider."""

from __future__ import annotations

from openmul.orchestrator import OpenMul, _looks_trivial
from openmul.providers import MockProvider
from openmul.types import AgentMessage


def _scripted(responses):
    """Return a MockProvider that replies based on the agent role in ``system``."""

    def responder(system: str, user: str) -> str:
        # Match on the "You are <ROLE>" preamble so we don't get fooled by
        # roles being mentioned in another agent's prompt body.
        first_line = system.splitlines()[0].lower()
        if "planner" in first_line:
            return responses["planner"]
        if "synthesizer" in first_line:
            return responses["synthesizer"]
        if "critic" in first_line:
            return responses["critic"].pop(0) if responses["critic"] else "(no more critic)"
        if "analyst" in first_line:
            return responses["analyst"].pop(0) if responses["analyst"] else "(no more analyst)"
        return "(unmatched)"

    return MockProvider(responder=responder)


def test_trivial_query_skips_multi_agent():
    engine = OpenMul(provider=MockProvider())
    result = engine.run("hi")
    assert result.skipped_multi_agent is True
    assert result.iterations == 0
    assert len(result.messages) == 1
    assert result.messages[0].agent == "SYNTHESIZER"


def test_complex_query_runs_full_pipeline_high_confidence():
    provider = _scripted(
        {
            "planner": "1. ANALYST: do work\n2. SYNTHESIZER: produce answer",
            "analyst": ["- step a\n- step b"],
            "critic": ["Looks correct. confidence=0.95"],
            "synthesizer": "Final answer here.",
        }
    )
    engine = OpenMul(provider=provider)
    result = engine.run("Explain how to implement a singly linked list in Python.")
    assert result.skipped_multi_agent is False
    assert result.iterations == 1
    assert result.confidence == 0.95
    assert result.answer == "Final answer here."
    agents = [m.agent for m in result.messages]
    assert agents == ["PLANNER", "ANALYST", "CRITIC", "SYNTHESIZER"]


def test_low_confidence_triggers_second_iteration():
    provider = _scripted(
        {
            "planner": "1. ANALYST: do work",
            "analyst": ["- v1 reasoning", "- v2 reasoning (fixed)"],
            "critic": [
                "Missing edge case. confidence=0.40",
                "Now correct. confidence=0.92",
            ],
            "synthesizer": "Final answer v2.",
        }
    )
    engine = OpenMul(provider=provider, max_iterations=2)
    result = engine.run(
        "Write a function that reverses a string and analyse its complexity in detail."
    )
    assert result.iterations == 2
    assert result.confidence == 0.92
    assert result.answer == "Final answer v2."


def test_max_iterations_is_respected():
    provider = _scripted(
        {
            "planner": "1. ANALYST: do work",
            "analyst": ["v1", "v2", "v3"],
            "critic": [
                "bad. confidence=0.10",
                "still bad. confidence=0.20",
                "still bad. confidence=0.20",
            ],
            "synthesizer": "Best-effort final answer.",
        }
    )
    engine = OpenMul(provider=provider, max_iterations=2)
    result = engine.run(
        "Discuss tradeoffs of different sorting algorithms in distributed systems."
    )
    assert result.iterations == 2
    assert result.answer == "Best-effort final answer."


def test_confidence_parser_handles_missing_value():
    from openmul.agents import Critic

    assert Critic.parse_confidence("looks fine") == 0.0
    assert Critic.parse_confidence("ok confidence=0.7 more text") == 0.7
    assert Critic.parse_confidence("CONFIDENCE = 1.5") == 1.0


def test_looks_trivial_heuristic():
    assert _looks_trivial("hi")
    assert _looks_trivial("2+2")
    assert not _looks_trivial(
        "Explain in detail how the Raft consensus algorithm tolerates leader failures."
    )


def test_run_invokes_on_message_callback_in_order():
    provider = _scripted(
        {
            "planner": "1. ANALYST: do work\n2. SYNTHESIZER: produce answer",
            "analyst": ["- step a\n- step b"],
            "critic": ["Looks correct. confidence=0.95"],
            "synthesizer": "Final answer here.",
        }
    )
    seen: list[AgentMessage] = []
    engine = OpenMul(provider=provider)
    result = engine.run(
        "Explain how to implement a singly linked list in Python.",
        on_message=seen.append,
    )
    # Callback should fire once per agent message, in pipeline order.
    assert [m.agent for m in seen] == ["PLANNER", "ANALYST", "CRITIC", "SYNTHESIZER"]
    assert seen == result.messages


def test_run_swallows_callback_errors():
    provider = _scripted(
        {
            "planner": "1. SYNTHESIZER: short answer",
            "analyst": ["- ok"],
            "critic": ["all good. confidence=0.95"],
            "synthesizer": "Done.",
        }
    )

    def boom(_msg: AgentMessage) -> None:
        raise RuntimeError("UI exploded")

    engine = OpenMul(provider=provider)
    # Should not propagate the callback error.
    result = engine.run(
        "Explain CAP theorem in distributed systems clearly.",
        on_message=boom,
    )
    assert result.answer == "Done."


def test_trivial_query_emits_only_synthesizer_via_callback():
    seen: list[AgentMessage] = []
    engine = OpenMul(provider=MockProvider())
    engine.run("hi", on_message=seen.append)
    assert [m.agent for m in seen] == ["SYNTHESIZER"]


def test_on_step_start_fires_before_each_agent():
    provider = _scripted(
        {
            "planner": "1. ANALYST: do work\n2. SYNTHESIZER: produce answer",
            "analyst": ["- step a"],
            "critic": ["fine. confidence=0.95"],
            "synthesizer": "Final.",
        }
    )
    starts: list[str] = []
    msgs: list[str] = []
    engine = OpenMul(provider=provider)
    engine.run(
        "Explain how to implement a singly linked list in Python.",
        on_message=lambda m: msgs.append(m.agent),
        on_step_start=lambda name: starts.append(name),
    )
    # Each step_start happens immediately before its corresponding message.
    assert starts == ["PLANNER", "ANALYST", "CRITIC", "SYNTHESIZER"]
    assert msgs == ["PLANNER", "ANALYST", "CRITIC", "SYNTHESIZER"]


def test_force_direct_skips_multi_agent_even_for_complex_query():
    provider = _scripted(
        {
            "planner": "should not be called",
            "analyst": ["should not be called"],
            "critic": ["should not be called"],
            "synthesizer": "Direct answer to a complex question.",
        }
    )
    engine = OpenMul(provider=provider)
    seen: list[AgentMessage] = []
    result = engine.run(
        "Explain in detail how the Raft consensus algorithm tolerates leader failures.",
        on_message=seen.append,
        force_direct=True,
    )
    assert result.skipped_multi_agent is True
    assert [m.agent for m in seen] == ["SYNTHESIZER"]
    assert result.answer == "Direct answer to a complex question."


def test_default_max_iterations_is_one():
    # Faster default — only run the Critic once.
    assert OpenMul(provider=MockProvider()).max_iterations == 1
