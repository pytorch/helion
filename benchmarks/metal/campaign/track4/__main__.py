"""Command line of Track 4 (see the package docstring)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .campaign import run
from .reduction import reduce


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m benchmarks.metal.campaign.track4")
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="tune, check and time (resumable)")
    r.add_argument("out", type=Path)
    r.add_argument("--expected-head", required=True)
    r.add_argument("--checkpoints", help="comma-separated names (default: all)")
    r.add_argument("--rounds", type=int, default=3)
    r.add_argument("--reps", type=int, default=3)
    r.add_argument("--budget-seconds", type=float, default=24 * 3600)
    r.add_argument(
        "--verify-only",
        action="store_true",
        help="time the verify sizes alone, cooled after the fill, and run no checks",
    )
    r.add_argument(
        "--head-note",
        help="how the Helion head was built, when it is no branch's commit",
    )
    r.add_argument(
        "--prefill-only",
        action="store_true",
        help="time the prefill alone on a cooled GPU with its clock up (one repetition per "
        "unit, after a cooldown and a clock-up), and run no checks",
    )
    r.add_argument(
        "--prefill-depth",
        type=int,
        help="a prefill-only run's context: tokens filled untimed into the cache the timed "
        "prompt runs on (default 1024)",
    )
    r.add_argument(
        "--prefill-cool-s",
        type=int,
        help="a prefill-only run's cooldown in seconds before each timed prefill, for every "
        "engine (llama.cpp: llama-bench's --delay) (default 120)",
    )
    d = sub.add_parser(
        "reduce", help="the report's summary of a run (several directories: one report)"
    )
    d.add_argument("out", type=Path, nargs="+")
    d.add_argument("--to", type=Path, required=True)
    d.add_argument(
        "--verify-run",
        type=Path,
        action="append",
        default=[],
        help="a verify-only run directory whose verify rows replace those of its checkpoints",
    )
    d.add_argument(
        "--prefill-run",
        type=Path,
        action="append",
        default=[],
        help="a prefill-only run directory whose prefill rows replace those of its "
        "checkpoints",
    )
    d.add_argument(
        "--msl-identity",
        type=Path,
        help="the record that the earlier directories' kernels render the same MSL at "
        "every directory's Helion head",
    )
    a = ap.parse_args(argv)
    if a.command == "run":
        if not a.prefill_only and (
            a.prefill_depth is not None or a.prefill_cool_s is not None
        ):
            ap.error("--prefill-depth and --prefill-cool-s need --prefill-only")
        return run(
            a.out.resolve(),
            expected_head=a.expected_head,
            checkpoints=a.checkpoints.split(",") if a.checkpoints else None,
            rounds=a.rounds,
            reps=a.reps,
            budget_s=a.budget_seconds,
            verify_only=a.verify_only,
            head_note=a.head_note,
            prefill_cool_s=(120 if a.prefill_cool_s is None else a.prefill_cool_s)
            if a.prefill_only
            else None,
            prefill_depth=(1024 if a.prefill_depth is None else a.prefill_depth)
            if a.prefill_only
            else 0,
        )
    reduce(a.out, a.to, a.msl_identity, a.verify_run, a.prefill_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
