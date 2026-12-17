"""CLI runner for ``python -m use_cases``."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from . import USE_CASE_REGISTRY, run_all_use_cases


def _format_human_report(payload: dict[str, Any], seed: int) -> str:
    lines: list[str] = [
        "=" * 84,
        f"Verbal Reflexion Loop - Practical Use Cases (offline, seed={seed})",
        "=" * 84,
    ]
    for uc in payload["use_cases"]:
        lines.append(f"\n[{uc['slug']}] {uc['title']}")
        lines.append(f"  Summary: {uc['summary']}")
        lines.append("  Key Metrics:")
        for key, val in uc["metrics"].items():
            lines.append(f"    - {key}: {val}")
    lines.append("\n" + "=" * 84)
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    valid_slugs = [entry["slug"] for entry in USE_CASE_REGISTRY]
    parser = argparse.ArgumentParser(
        prog="use_cases",
        description="Run practical offline use cases built on verbal_reflexion.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic integer seed (default: 42).",
    )
    parser.add_argument(
        "--case",
        choices=valid_slugs,
        default=None,
        help="Optional single use-case slug to run (default: run all).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.case is not None:
        selected = next(e for e in USE_CASE_REGISTRY if e["slug"] == args.case)
        payload = {"use_cases": [selected["runner"](seed=args.seed)]}
    else:
        payload = run_all_use_cases(seed=args.seed)

    if args.as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(_format_human_report(payload, seed=args.seed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
