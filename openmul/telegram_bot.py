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
from openmul.types import AgentMessage, RunResult

# Compact single-emoji glyph per agent — used in the Hermes-style live feed
# where each line is a single action ("🧠 PLANNER: …").
AGENT_GLYPHS = {
    "PLANNER": "🧠",
    "ANALYST": "🔬",
    "CRITIC": "⚖️",
    "SYNTHESIZER": "✨",
}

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


def agent_snippet(msg: AgentMessage, limit: int = 60) -> str:
    """Extract a short, single-line snippet of an agent's output.

    Hermes-style activity feeds show ~50 chars of "what was just done".
    We pick the first meaningful line of the output (skipping numbering),
    strip markdown bullets, then truncate.
    """
    body = (msg.output or "").strip()
    snippet = ""
    for raw in body.splitlines():
        line = raw.strip().lstrip("-*•").strip()
        # Strip "1. " / "1) " style numbering at the start.
        if len(line) >= 2 and line[0].isdigit():
            cleaned = line.lstrip("0123456789").lstrip(".)").strip()
            if cleaned:
                line = cleaned
        if line:
            snippet = line
            break
    if not snippet:
        snippet = msg.task or "(no output)"
    if len(snippet) > limit:
        snippet = snippet[: limit - 1].rstrip() + "…"
    return snippet


def format_live_feed(lines: List[str], header: str = "🤖 *OpenMul agents working…*") -> str:
    """Render the running list of agent activity as a single Telegram message."""
    if not lines:
        return header
    return header + "\n\n" + "\n".join(lines)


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
    "Send me any message and a team of agents collaborates on the answer:\n"
    "🧠 PLANNER → 🔬 ANALYST ↔ ⚖️ CRITIC → ✨ SYNTHESIZER\n\n"
    "Commands:\n"
    "/ask <query>   — explicitly ask a question\n"
    "/quiet         — toggle: only show the final SYNTHESIZER answer\n"
    "                 (default: stream every agent step)\n"
    "/fast          — toggle: skip multi-agent, single-shot answer (fastest)\n"
    "/status        — show provider, current mode, your user id\n"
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
        default_stream: bool,
        max_message_len: int,
    ) -> None:
        self.engine = engine
        self.provider_name = provider_name
        self.rate_limiter = rate_limiter
        self.allowed = allowed
        # `default_stream` is the per-process default for "stream every agent
        # step" behaviour. Per-chat overrides live in ``quiet_chats``.
        self.default_stream = default_stream
        self.max_message_len = max_message_len
        # Chats that have flipped the default — if default_stream is True,
        # presence in this set means quiet mode; if False, presence means
        # stream mode.
        self.quiet_chats: Set[int] = set()
        # Chats that opted into "fast" mode: skip multi-agent and go straight
        # to a synthesizer-direct answer.
        self.fast_chats: Set[int] = set()


def _wants_stream(state: _BotState, chat_id: int) -> bool:
    """Return True if this chat should see per-agent streaming messages."""
    flipped = chat_id in state.quiet_chats
    return state.default_stream ^ flipped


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
        stream = _wants_stream(state, chat.id) if chat else state.default_stream
        await _send_chunked(
            update,
            (
                f"provider: {state.provider_name}\n"
                f"mode:     {'stream agents' if stream else 'quiet (final only)'}\n"
                f"your id:  {user.id if user else 'unknown'}\n"
                f"allow-list: "
                f"{'open' if state.allowed is None else len(state.allowed)} user(s)"
            ),
        )

    async def cmd_quiet(update: "Update", _ctx: "ContextTypes.DEFAULT_TYPE") -> None:
        if await _reject_if_disallowed(update):
            return
        chat = update.effective_chat
        if chat is None:
            return
        if chat.id in state.quiet_chats:
            state.quiet_chats.discard(chat.id)
        else:
            state.quiet_chats.add(chat.id)
        stream = _wants_stream(state, chat.id)
        await chat.send_message(
            "mode: " + ("stream every agent step" if stream else "quiet (final answer only)")
        )

    async def cmd_fast(update: "Update", _ctx: "ContextTypes.DEFAULT_TYPE") -> None:
        if await _reject_if_disallowed(update):
            return
        chat = update.effective_chat
        if chat is None:
            return
        if chat.id in state.fast_chats:
            state.fast_chats.discard(chat.id)
            await chat.send_message("fast mode: OFF — full multi-agent pipeline")
        else:
            state.fast_chats.add(chat.id)
            await chat.send_message(
                "fast mode: ON — single-shot SYNTHESIZER answer (no Planner / Analyst / Critic)"
            )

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

        stream = _wants_stream(state, chat.id)
        fast = chat.id in state.fast_chats
        loop = asyncio.get_running_loop()

        # Hermes-style live activity feed: ONE message that grows over time.
        # Each line is "<glyph> AGENT: <snippet>" — initially "thinking…",
        # then replaced with a short snippet of the actual output.
        feed_lines: List[str] = []
        feed_msg_id: Dict[str, Optional[int]] = {"id": None}
        edit_lock = asyncio.Lock()
        last_edited_text: Dict[str, str] = {"text": ""}

        async def _push_feed_text(text: str) -> None:
            """Send the feed message if it doesn't exist yet, else edit it."""
            if text == last_edited_text["text"]:
                return  # no-op edit; Telegram would reject anyway
            async with edit_lock:
                if feed_msg_id["id"] is None:
                    try:
                        msg = await chat.send_message(text, parse_mode="Markdown")
                        feed_msg_id["id"] = msg.message_id
                        last_edited_text["text"] = text
                    except Exception:  # noqa: BLE001
                        log.exception("Failed to send live feed message")
                    return
                try:
                    await chat.get_bot().edit_message_text(
                        chat_id=chat.id,
                        message_id=feed_msg_id["id"],
                        text=text,
                        parse_mode="Markdown",
                    )
                    last_edited_text["text"] = text
                except Exception:  # noqa: BLE001
                    # Edit can fail if Markdown is unbalanced or content
                    # didn't change — both are recoverable.
                    pass

        async def _on_step_start_async(agent: str) -> None:
            if not stream or agent == "SYNTHESIZER":
                # We don't surface the synthesizer in the live feed; its
                # output IS the final answer that we send as a clean
                # standalone message below.
                return
            glyph = AGENT_GLYPHS.get(agent, "•")
            feed_lines.append(f"{glyph} *{agent}*: _thinking…_")
            await _push_feed_text(format_live_feed(feed_lines))

        async def _on_message_async(msg: AgentMessage) -> None:
            if not stream or msg.agent == "SYNTHESIZER":
                return
            glyph = AGENT_GLYPHS.get(msg.agent, "•")
            snippet = agent_snippet(msg)
            # Replace the matching "thinking…" line with the resolved one.
            replaced = False
            for i in range(len(feed_lines) - 1, -1, -1):
                if feed_lines[i].startswith(f"{glyph} *{msg.agent}*:") and "thinking" in feed_lines[i]:
                    feed_lines[i] = f'{glyph} *{msg.agent}*: "{snippet}"'
                    replaced = True
                    break
            if not replaced:
                feed_lines.append(f'{glyph} *{msg.agent}*: "{snippet}"')
            await _push_feed_text(format_live_feed(feed_lines))

        def _on_step_start(agent: str) -> None:
            asyncio.run_coroutine_threadsafe(_on_step_start_async(agent), loop)

        def _on_message(msg: AgentMessage) -> None:
            if not stream:
                return
            asyncio.run_coroutine_threadsafe(_on_message_async(msg), loop)

        # Keep the Telegram "typing…" indicator alive for the entire run,
        # but cap it at TYPING_MAX_SECONDS so a hung / very slow model
        # doesn't make the chat permanently look like the bot is typing.
        # The agents keep running in the background even after we stop
        # sending the typing action.
        TYPING_INTERVAL = 4
        TYPING_MAX_SECONDS = 120

        async def _typing_loop() -> None:
            try:
                elapsed = 0
                while elapsed < TYPING_MAX_SECONDS:
                    try:
                        await chat.send_chat_action(action="typing")
                    except Exception:  # noqa: BLE001 — best-effort
                        pass
                    await asyncio.sleep(TYPING_INTERVAL)
                    elapsed += TYPING_INTERVAL
            except asyncio.CancelledError:
                pass

        typing_task = asyncio.create_task(_typing_loop())
        try:
            result = await asyncio.to_thread(
                state.engine.run, query, _on_message, _on_step_start, fast
            )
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
        finally:
            typing_task.cancel()
        # Cap the live feed with a "done" marker so the user sees that the
        # team finished, then send the final synthesised answer as its own
        # clean message.
        if stream and feed_msg_id["id"] is not None:
            done_lines = list(feed_lines)
            done_lines.append("✨ *SYNTHESIZER*: _final answer below_")
            try:
                await _push_feed_text(format_live_feed(done_lines, header="🤖 *OpenMul — done*"))
            except Exception:  # noqa: BLE001
                pass

        header = "✨ *Final answer*\n\n" if stream and feed_msg_id["id"] is not None else ""
        final_text = header + (result.answer or "(empty answer)")
        try:
            for chunk in chunk_message(final_text, limit=state.max_message_len):
                await chat.send_message(chunk, parse_mode="Markdown")
        except Exception:  # noqa: BLE001
            await _send_chunked(update, result.answer or "(empty answer)")

    app = ApplicationBuilder().token(token).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("quiet", cmd_quiet))
    app.add_handler(CommandHandler("fast", cmd_fast))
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
    default_stream = os.environ.get("OPENMUL_TELEGRAM_STREAM", "1") in ("1", "true", "yes")
    max_len = int(os.environ.get("OPENMUL_TELEGRAM_MAX_LEN", "3500"))

    state = _BotState(
        engine=engine,
        provider_name=provider_name,
        rate_limiter=RateLimiter(interval_seconds=interval),
        allowed=allowed,
        default_stream=default_stream,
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
