#!/usr/bin/env python3
"""Run the BetterBasket product matching pipeline end to end."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import DEFAULT_DEBUG_OUTPUT, DEFAULT_OUTPUT
from src.pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate BetterBasket matches.csv")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--debug-output", type=Path, default=DEFAULT_DEBUG_OUTPUT)
    parser.add_argument("--no-write", action="store_true")
    parser.add_argument("--use-cache", action="store_true")
    parser.add_argument("--write-samples", action="store_true")
    parser.add_argument("--use-llm", dest="use_llm", action="store_true", default=True)
    parser.add_argument("--no-llm", dest="use_llm", action="store_false")
    parser.add_argument("--limit-a", type=int, default=None)
    parser.add_argument("--limit-b", type=int, default=None)
    parser.add_argument("--min-confidence", type=float, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    kwargs = {
        "output_path": args.output,
        "debug_path": args.debug_output,
        "no_write": args.no_write,
        "use_cache": args.use_cache,
        "write_samples": args.write_samples,
        "use_llm": args.use_llm,
        "limit_a": args.limit_a,
        "limit_b": args.limit_b,
    }
    if args.min_confidence is not None:
        kwargs["min_confidence"] = args.min_confidence

    result = run_pipeline(**kwargs)
    print("BetterBasket matching complete.")
    print(f"  Store A reviewed: {result.total_a:,}")
    print(f"  Matches found:    {result.matched_count:,}")
    if args.no_write:
        print("  Output writing:   disabled")
    else:
        print(f"  Output:           {result.output_path}")
        print(f"  Debug:            {result.debug_path}")
        if result.samples_path:
            print(f"  Samples:          {result.samples_path}")
    if args.use_llm:
        print(f"  LLM reviewed:     {result.llm_reviewed_count:,}")
        print(f"  LLM selected:     {result.llm_selected_count:,}")
    else:
        print("  LLM:              disabled")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
