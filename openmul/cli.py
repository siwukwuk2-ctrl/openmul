"""Command-line interface for OpenMul."""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from openmul.orchestrator import OpenMul
from openmul.providers import get_provider


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openmul",
        description="OpenMul — a lightweight multi-agent system.",
    )
    parser.add_argument("query", nargs="*", help="The user query (use - to read from stdin).")
    parser.add_argument(
        "--provider",
        default=None,
        help="LLM provider: openai, anthropic, ollama, or mock (default: $OPENMUL_PROVIDER or mock).",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=2,
        help="Max ANALYST↔CRITIC iterations (default: 2).",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.9,
        help="Confidence threshold to stop iterating (default: 0.9).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print every agent message in addition to the final answer.",
    )
    return parser


def _read_query(args: argparse.Namespace) -> str:
    if args.query and args.query != ["-"]:
        return " ".join(args.query)
    return sys.stdin.read().strip()


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    query = _read_query(args)
    if not query:
        parser.error("no query provided (pass as args or via stdin)")

    engine = OpenMul(
        provider=get_provider(args.provider),
        max_iterations=args.max_iterations,
        confidence_threshold=args.confidence,
    )
    result = engine.run(query)

    if args.verbose:
        for msg in result.messages:
            sys.stderr.write(msg.render() + "\n\n")
        sys.stderr.write(
            f"-- iterations={result.iterations} confidence={result.confidence:.2f} "
            f"skipped_multi_agent={result.skipped_multi_agent}\n"
        )

    print(result.answer)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
