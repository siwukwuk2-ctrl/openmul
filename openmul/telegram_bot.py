"""Telegram bot frontend for OpenMul.

Run with:

    OPENMUL_TELEGRAM_TOKEN=123456:abc \
    OPENMUL_PROVIDER=openai OPENAI_API_KEY=sk-... \
    openmul-bot

Optional configuration (all env vars):

- ``OPENMUL_TELEGRAM_TOKEN``      — Telegram bot token (required).
- ``OPENMUL_TELEGRAM_ALLOWED``    — comma-separated list of allowed Telegram
                                    user IDs. If unset, the bot is open to
                                    everyone.
- ``OPENMUL_TELEGRAM_RATE_LIMIT`` — minimum seconds between queries from the
                                    same user (default: 5).
- ``OPENMUL_TELEGRAM_VERBOSE``    — ``1`` to send the full agent trace by
                                    default (users can also toggle per-chat
                                    with ``/verbose``).
- ``OPENMUL_TELEGRAM_MAX_LEN``    — max reply length per message; longer
                                    answers are split into chunks (default
                                    3500).

The bot reuses the standard OpenMul provider stack, so any provider
configured via ``OPENMUL_PROVIDER`` / ``OPENMUL_BASE_URL`` / ``OPENMUL_MODEL``
just works.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set

from openmul.orchestrator import OpenMul
from openmul.providers import get_provider
from openmul.types import RunResult

log = logging.getLogger("openmul.telegram")


# ---------------------------------------------------------------------------
# Pure helpers (kept free of telegram imports so they can be unit-tested
# without the optional dependency installed).
# ---------------------------------------------------------------------------


@dataclass
class RateLimiter:
    """Per-user minimum interval between accepted queries."""

    interval_seconds: float = 5.0
    _last_seen: Dict[int, float] = field(default_factory=dict)

    def check(self, user_id: int, now: Optional[float] = None) -> Optional[float]:
        """Return ``None`` if allowed, else seconds the user must still wait."""
        if self.interval_seconds <= 0:
            return None
        t = time.time() if now is None else now
        last = self._last_seen.get(user_id)
        if last is not None and (t - last) < self.interval_seconds:
            return self.interval_seconds - (t - last)
        self._last_seen[user_id] = t
        return None


def parse_allowed_users(raw: Optional[str]) -> Optional[Set[int]]:
    """Parse a comma-separated allow-list. Empty/missing -> ``None`` (open)."""
    if not raw or not raw.strip():
        return None
    out: Set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.add(int(part))
        except ValueError:
            log.warning("Ignoring non-integer Telegram user id %r in allow-list", part)
    return out or None


def chunk_message(text: str, limit: int = 3500) -> List[str]:
    """Split ``text`` into chunks <= ``limit`` chars, preferring line breaks."""
    if limit <= 0 or len(text) <= limit:
        return [text]
    chunks: List[str] = []
    remaining = text
    while len(remaining) > limit:
        cut = remaining.rfind("\n", 0, limit)
        if cut <= 0:
            cut = limit
        chunks.append(remaining[:cut])
        remaining = remaining[cut:].lstrip("\n")
    if remaining:
        chunks.append(remaining)
    return chunks


def format_verbose_trace(result: RunResult, limit: int = 3000) -> str:
    """Render the full agent trace for ``/verbose`` replies."""
    lines: List[str] = []
    for msg in result.messages:
        lines.append(msg.render())
        lines.append("")
    lines.append(
        f"-- iterations={result.iterations} "
        f"confidence={result.confidence:.2f} "
        f"skipped_multi_agent={result.skipped_multi_agent}"
    )
    text = "\n".join(lines).strip()
    if len(text) > limit:
        text = text[: limit - 20].rstrip() + "\n…(truncated)"
    return text


def is_allowed(user_id: Optional[int], allow_list: Optional[Iterable[int]]) -> bool:
    if allow_list is None:
        return True
    if user_id is None:
        return False
    return user_id in set(allow_list)


# ---------------------------------------------------------------------------
# Bot wiring (only imports python-telegram-bot when actually run).
# ---------------------------------------------------------------------------


HELP_TEXT = (
    "OpenMul — multi-agent helper.\n\n"
    "Just send me any message and I'll route it through the\n"
    "PLANNER → ANALYST ↔ CRITIC → SYNTHESIZER pipeline.\n\n"
    "Commands:\n"
    "/ask <query>   — explicitly ask a question\n"
    "/verbose       — toggle full agent trace in replies\n"
    "/status        — show provider, verbose mode, your user id\n"
    "/help          — show this message"
)


class _BotState:
    """Per-process state shared across handlers."""

    def __init__(
        self,
        engine: OpenMul,
        provider_name: str,
        rate_limiter: RateLimiter,
        allowed: Optional[Set[int]],
        default_verbose: bool,
        max_message_len: int,
    ) -> None:
        self.engine = engine
        self.provider_name = provider_name
        self.rate_limiter = rate_limiter
        self.allowed = allowed
        self.default_verbose = default_verbose
        self.max_message_len = max_message_len
        # Per-chat verbose override.
        self.verbose_chats: Set[int] = set()


def _wants_verbose(state: _BotState, chat_id: int) -> bool:
    if state.default_verbose:
        return chat_id not in state.verbose_chats  # default on, toggle off
    return chat_id in state.verbose_chats  # default off, toggle on


def build_application(
    token: str,
    state: _BotState,
):  # pragma: no cover — exercised via integration, not unit tests
    """Wire up python-telegram-bot handlers and return the Application."""
    try:
        from telegram import Update
        from telegram.ext import (
            ApplicationBuilder,
            CommandHandler,
            ContextTypes,
            MessageHandler,
            filters,
        )
    except ImportError as exc:
        raise ImportError(
            "python-telegram-bot not installed. Run: pip install 'openmul[telegram]'"
        ) from exc

    async def _reject_if_disallowed(update: "Update") -> bool:
        user = update.effective_user
        uid = user.id if user else None
        if not is_allowed(uid, state.allowed):
            if update.effective_chat is not None:
                await update.effective_chat.send_message(
                    "Sorry, you're not on this bot's allow-list."
                )
            return True
        return False

    async def _send_chunked(update: "Update", text: str) -> None:
        chat = update.effective_chat
        if chat is None:
            return
        for chunk in chunk_message(text, limit=state.max_message_len):
            await chat.send_message(chunk)

    async def cmd_start(update: "Update", _ctx: "ContextTypes.DEFAULT_TYPE") -> None:
        if await _reject_if_disallowed(update):
            return
        await _send_chunked(update, HELP_TEXT)

    async def cmd_help(update: "Update", _ctx: "ContextTypes.DEFAULT_TYPE") -> None:
        if await _reject_if_disallowed(update):
            return
        await _send_chunked(update, HELP_TEXT)

    async def cmd_status(update: "Update", _ctx: "ContextTypes.DEFAULT_TYPE") -> None:
        if await _reject_if_disallowed(update):
            return
        chat = update.effective_chat
        user = update.effective_user
        verbose = _wants_verbose(state, chat.id) if chat else False
        await _send_chunked(
            update,
            (
                f"provider: {state.provider_name}\n"
                f"verbose:  {verbose}\n"
                f"your id:  {user.id if user else 'unknown'}\n"
                f"allow-list: "
                f"{'open' if state.allowed is None else len(state.allowed)} user(s)"
            ),
        )

    async def cmd_verbose(update: "Update", _ctx: "ContextTypes.DEFAULT_TYPE") -> None:
        if await _reject_if_disallowed(update):
            return
        chat = update.effective_chat
        if chat is None:
            return
        if chat.id in state.verbose_chats:
            state.verbose_chats.discard(chat.id)
        else:
            state.verbose_chats.add(chat.id)
        verbose = _wants_verbose(state, chat.id)
        await chat.send_message(f"verbose mode: {'ON' if verbose else 'OFF'}")

    async def cmd_ask(update: "Update", ctx: "ContextTypes.DEFAULT_TYPE") -> None:
        if await _reject_if_disallowed(update):
            return
        query = " ".join(ctx.args or []).strip()
        await _handle_query(update, query)

    async def on_message(update: "Update", _ctx: "ContextTypes.DEFAULT_TYPE") -> None:
        if await _reject_if_disallowed(update):
            return
        text = (update.message.text if update.message else None) or ""
        await _handle_query(update, text.strip())

    async def _handle_query(update: "Update", query: str) -> None:
        chat = update.effective_chat
        user = update.effective_user
        if chat is None or user is None:
            return
        if not query:
            await chat.send_message("Send me a question, e.g. /ask what is RAFT?")
            return
        wait = state.rate_limiter.check(user.id)
        if wait is not None:
            await chat.send_message(
                f"Rate limit: please wait {wait:.1f}s before the next query."
            )
            return
        try:
            await chat.send_chat_action(action="typing")
        except Exception:  # noqa: BLE001 — typing indicator is best-effort
            pass
        try:
            result = await asyncio.to_thread(state.engine.run, query)
        except Exception as exc:  # noqa: BLE001 — surface model/provider errors
            log.exception("OpenMul.run failed")
            msg = str(exc)
            if "no choices" in msg or "choices=null" in msg:
                await chat.send_message(
                    "Provider lagi flaky / nge-block (return empty completions). "
                    "Coba ulang sebentar lagi, atau ganti model / provider."
                )
            else:
                await chat.send_message(f"Provider error: {msg}")
            return
        await _send_chunked(update, result.answer or "(empty answer)")
        if _wants_verbose(state, chat.id):
            await _send_chunked(update, format_verbose_trace(result))

    app = ApplicationBuilder().token(token).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("verbose", cmd_verbose))
    app.add_handler(CommandHandler("ask", cmd_ask))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_message))
    return app


def _build_state_from_env() -> tuple[str, _BotState]:
    token = os.environ.get("OPENMUL_TELEGRAM_TOKEN")
    if not token:
        raise SystemExit(
            "OPENMUL_TELEGRAM_TOKEN is not set. Get a bot token from @BotFather "
            "and export it before running openmul-bot."
        )
    provider_name = os.environ.get("OPENMUL_PROVIDER") or "mock"
    provider = get_provider(provider_name)
    engine = OpenMul(provider=provider)

    interval = float(os.environ.get("OPENMUL_TELEGRAM_RATE_LIMIT", "5"))
    allowed = parse_allowed_users(os.environ.get("OPENMUL_TELEGRAM_ALLOWED"))
    default_verbose = os.environ.get("OPENMUL_TELEGRAM_VERBOSE", "0") in ("1", "true", "yes")
    max_len = int(os.environ.get("OPENMUL_TELEGRAM_MAX_LEN", "3500"))

    state = _BotState(
        engine=engine,
        provider_name=provider_name,
        rate_limiter=RateLimiter(interval_seconds=interval),
        allowed=allowed,
        default_verbose=default_verbose,
        max_message_len=max_len,
    )
    return token, state


def main() -> int:  # pragma: no cover — long-running, integration only
    logging.basicConfig(
        level=os.environ.get("OPENMUL_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    token, state = _build_state_from_env()
    app = build_application(token, state)
    log.info(
        "openmul-bot starting (provider=%s, allow-list=%s, rate=%ss)",
        state.provider_name,
        "open" if state.allowed is None else f"{len(state.allowed)} user(s)",
        state.rate_limiter.interval_seconds,
    )
    app.run_polling(close_loop=False)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
