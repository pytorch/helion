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
    d = sub.add_parser(
        "reduce", help="the report's summary of a run (several directories: one report)"
    )
    d.add_argument("out", type=Path, nargs="+")
    d.add_argument("--to", type=Path, required=True)
    d.add_argument(
        "--msl-identity",
        type=Path,
        help="the record that the earlier directories' kernels render the same MSL at "
        "every directory's Helion head",
    )
    a = ap.parse_args(argv)
    if a.command == "run":
        return run(
            a.out.resolve(),
            expected_head=a.expected_head,
            checkpoints=a.checkpoints.split(",") if a.checkpoints else None,
            rounds=a.rounds,
            reps=a.reps,
            budget_s=a.budget_seconds,
        )
    reduce(a.out, a.to, a.msl_identity)
    return 0


if __name__ == "__main__":
    sys.exit(main())
