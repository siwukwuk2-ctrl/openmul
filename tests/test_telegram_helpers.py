"""Tests for the pure-Python helpers in ``openmul.telegram_bot``.

These run without the optional ``python-telegram-bot`` dependency installed
because the helpers don't import it.
"""

from __future__ import annotations

from openmul.orchestrator import OpenMul
from openmul.providers import MockProvider
from openmul.telegram_bot import (
    RateLimiter,
    chunk_message,
    format_verbose_trace,
    is_allowed,
    parse_allowed_users,
)


def test_rate_limiter_first_call_allowed():
    rl = RateLimiter(interval_seconds=5)
    assert rl.check(user_id=1, now=100.0) is None


def test_rate_limiter_blocks_within_window():
    rl = RateLimiter(interval_seconds=5)
    assert rl.check(user_id=1, now=100.0) is None
    wait = rl.check(user_id=1, now=102.0)
    assert wait is not None
    assert 2.9 <= wait <= 3.1


def test_rate_limiter_lets_through_after_window():
    rl = RateLimiter(interval_seconds=5)
    assert rl.check(user_id=1, now=100.0) is None
    assert rl.check(user_id=1, now=110.0) is None


def test_rate_limiter_per_user():
    rl = RateLimiter(interval_seconds=5)
    assert rl.check(user_id=1, now=100.0) is None
    assert rl.check(user_id=2, now=100.5) is None


def test_rate_limiter_disabled_when_zero():
    rl = RateLimiter(interval_seconds=0)
    for _ in range(10):
        assert rl.check(user_id=1) is None


def test_parse_allowed_users_handles_mixed_input():
    assert parse_allowed_users(None) is None
    assert parse_allowed_users("") is None
    assert parse_allowed_users("   ") is None
    assert parse_allowed_users("123,456, 789") == {123, 456, 789}
    # invalid entries are dropped, not raised
    assert parse_allowed_users("123,foo,456") == {123, 456}
    assert parse_allowed_users("nope") is None


def test_is_allowed_open_when_no_list():
    assert is_allowed(123, None) is True
    assert is_allowed(None, None) is True


def test_is_allowed_blocks_when_not_in_list():
    allow = {1, 2, 3}
    assert is_allowed(2, allow) is True
    assert is_allowed(99, allow) is False
    assert is_allowed(None, allow) is False


def test_chunk_message_short_text_unchanged():
    assert chunk_message("hello", limit=100) == ["hello"]


def test_chunk_message_splits_on_newline_when_possible():
    text = "line1\n" + ("a" * 80) + "\nline3"
    chunks = chunk_message(text, limit=85)
    assert all(len(c) <= 85 for c in chunks)
    assert "".join(chunks).replace("\n", "") == text.replace("\n", "")


def test_chunk_message_hard_split_when_no_newline():
    text = "x" * 250
    chunks = chunk_message(text, limit=100)
    assert [len(c) for c in chunks] == [100, 100, 50]


def test_format_verbose_trace_includes_all_agents():
    engine = OpenMul(provider=MockProvider())
    result = engine.run(
        "Explain how a hash map handles collisions in detail and why it matters."
    )
    rendered = format_verbose_trace(result, limit=10_000)
    assert "[PLANNER]" in rendered
    assert "[ANALYST]" in rendered
    assert "[CRITIC]" in rendered
    assert "[SYNTHESIZER]" in rendered
    assert "iterations=" in rendered


def test_format_verbose_trace_truncates_when_too_long():
    engine = OpenMul(provider=MockProvider())
    result = engine.run(
        "Explain how a hash map handles collisions in detail and why it matters."
    )
    rendered = format_verbose_trace(result, limit=80)
    assert len(rendered) <= 80
    assert rendered.endswith("(truncated)")
