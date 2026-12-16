"""Command line of Track 3 (see the package docstring)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import reduce
from . import run
from . import summarize


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.metal.campaign.track3")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="run (or resume) the campaign, then summarize it")
    p.add_argument("out", type=Path)
    p.add_argument("--expected-head", required=True, help="the checkout's exact commit")
    p.add_argument("--budget-seconds", type=int, default=9000)
    p.add_argument(
        "--tune-budget-s", type=int, default=6, help="per-kernel autotune budget"
    )
    p.add_argument("--disk-reserve-gib", type=int, default=3)
    p.add_argument("--warmup-s", type=float, default=1.0)
    p.add_argument("--ids", help="comma-separated graph ids (default: all 51)")
    p = sub.add_parser("summarize", help="write summary.json, rows.jsonl, matrix.csv")
    p.add_argument("out", type=Path)
    p = sub.add_parser("reduce", help="write t3_summary.json, t3_graphs.csv, charts")
    p.add_argument("out", type=Path)
    p.add_argument(
        "--roof-gbps", type=float, help="measured copy roofline (default: no shares)"
    )
    p.add_argument("--to", type=Path, required=True, help="output directory")
    a = parser.parse_args()
    if a.command == "run":
        raise SystemExit(
            run(
                a.out,
                expected_head=a.expected_head,
                budget_s=a.budget_seconds,
                tune_budget_s=a.tune_budget_s,
                disk_reserve_gib=a.disk_reserve_gib,
                warmup_s=a.warmup_s,
                ids=a.ids.split(",") if a.ids else None,
            )
        )
    if a.command == "summarize":
        print(json.dumps(summarize(a.out), indent=2))
    else:
        reduce(a.out, a.roof_gbps, a.to)


if __name__ == "__main__":
    main()
