"""Tables from ``CompareSearch`` jobs: how the config each search selected
reads beside the reference search's, kernel by kernel.

    python compare_report.py --run-dir RUN --arm cmp1 --reference full

Every ratio is a config's re-reading over the reference config's, both taken
in the compare job's process (the median of its interleaved rounds), so 1.00
is "as fast as the reference". ``best seed`` is the fastest of the compiler
seeds read again there, ``untuned`` the config the kernel runs with untuned,
and ``best known`` the fastest config any of the compared searches selected
(also a reference: ``--reference "best known"``).
Kernels are grouped by corpus (the target's prefix) and, within the examples,
by whether the kernel has the flash-attention knobs.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
from typing import Any


def geomean(values: list[float]) -> float:
    values = [v for v in values if v > 0 and math.isfinite(v)]
    if not values:
        return math.nan
    return math.exp(sum(math.log(v) for v in values) / len(values))


def load(run_dir: Path, arm: str) -> list[dict[str, Any]]:
    """One row per compared kernel: its target, group, each label's ratio
    inputs and each label's search cost."""
    rows = []
    plans = run_dir / "plans"
    for job_dir in sorted((run_dir / "jobs" / arm).iterdir()):
        status = job_dir / "status.json"
        if not status.exists():
            continue
        job_status = json.loads(status.read_text())
        if job_status.get("returncode"):
            # A failed job: its readings can be of a config that failed.
            continue
        # The plan the job ran from names the arm behind each label.
        plan_env = job_status.get("env", {})
        plan_path = Path(plan_env.get("AUTOTUNE_STUDY_PLAN", plans / "missing.json"))
        arms = json.loads(plan_path.read_text())["arms"] if plan_path.exists() else {}
        for record_path in sorted(job_dir.glob("compare-*.json")):
            record = json.loads(record_path.read_text())
            ordinal = record["ordinal"]
            space_path = job_dir / f"space-{ordinal:03d}.json"
            keys: set[str] = set()
            if space_path.exists():
                space = json.loads(space_path.read_text())
                keys = {field["key"] for field in space["flat_spec"]}
            readings: dict[str, float] = {}
            firsts: dict[str, float] = {}
            for label, entry in record["configs"].items():
                if "error" in entry:
                    continue
                if entry.get("reading") is not None:
                    readings[label] = entry["reading"]
                if entry.get("first") is not None and math.isfinite(entry["first"]):
                    firsts[label] = entry["first"]
            seeds = [v for k, v in readings.items() if k.startswith("seed:")]
            # What the searches found between them: the reference that no
            # single search is. (A minimum over several readings, so a
            # percent or two of it is the luck of the fastest reading.)
            found = [
                v
                for k, v in readings.items()
                if not k.startswith("seed:") and k != "untuned"
            ]
            if found:
                readings["best known"] = min(found)
            if seeds:
                readings["best seed"] = min(seeds)
            cost: dict[str, tuple[float, float]] = {}
            for label, source_arm in arms.items():
                result = (
                    run_dir
                    / "jobs"
                    / source_arm
                    / job_dir.name
                    / (f"result-{ordinal:03d}.json")
                )
                if result.exists():
                    data = json.loads(result.read_text())
                    metrics = data.get("metrics", {})
                    cost[label] = (
                        float(metrics.get("num_configs_tested", math.nan)),
                        float(data.get("elapsed_s", math.nan)),
                    )
            prefix = job_dir.name.split("__", 1)[0]
            corpora = {
                "bb": "better-benchmark",
                "mm": "matmul",
                "ag": "attention-gym",
                "ab": "attention backward",
            }
            group = corpora.get(prefix, "examples")
            if prefix not in corpora and any(
                key.startswith("cute_flash") for key in keys
            ):
                group = "examples (flash)"
            rows.append(
                {
                    "target": job_dir.name,
                    "ordinal": ordinal,
                    "group": group,
                    "seeds": record.get("seeds", 0),
                    "readings": readings,
                    "firsts": firsts,
                    "cost": cost,
                }
            )
    return rows


def table(rows: list[dict[str, Any]], reference: str, labels: list[str]) -> None:
    usable = [row for row in rows if reference in row["readings"]]
    print(
        f"{len(usable)} kernels with a {reference} reading "
        f"({len(rows) - len(usable)} without); "
        f"{sum(row['seeds'] == 0 for row in usable)} without a seed"
    )
    header = (
        f"  {'config':14s} {'n':>4s} {'geomean':>8s} {'median':>7s} {'<=2%':>5s} "
        f"{'<=5%':>5s} {'<=10%':>6s} {'worst':>6s} {'configs':>8s} {'seconds':>8s}"
    )
    print(header)
    # (the reference first: its row has the cost the others are held to)
    for label in [reference, *labels]:
        ratios = [
            row["readings"][label] / row["readings"][reference]
            for row in usable
            if label in row["readings"]
        ]
        if not ratios:
            continue
        costs = [row["cost"][label] for row in usable if label in row["cost"]]
        configs = statistics.median([c[0] for c in costs]) if costs else math.nan
        seconds = statistics.median([c[1] for c in costs]) if costs else math.nan

        def within(bound: float, ratios: list[float] = ratios) -> str:
            return f"{sum(r <= bound for r in ratios) / len(ratios):.0%}"

        print(
            f"  {label:14s} {len(ratios):4d} {geomean(ratios):8.3f} "
            f"{statistics.median(ratios):7.3f} {within(1.02):>5s} {within(1.05):>5s} "
            f"{within(1.10):>6s} {max(ratios):6.2f} {configs:8.0f} {seconds:8.0f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--arm", required=True, help="the CompareSearch arm")
    parser.add_argument("--reference", required=True, help="the label ratios are over")
    parser.add_argument("--labels", nargs="*", default=None)
    parser.add_argument(
        "--common", action="store_true", help="only kernels every label has"
    )
    parser.add_argument(
        "--rows",
        type=float,
        default=None,
        metavar="RATIO",
        help="list kernels where some label is slower by this factor",
    )
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    rows = load(args.run_dir, args.arm)
    labels = args.labels
    if labels is None:
        seen: dict[str, None] = {}
        for row in rows:
            for label in row["readings"]:
                if not label.startswith("seed:"):
                    seen.setdefault(label)
        labels = [label for label in seen if label != args.reference]
        derived = ("best known", "untuned", "best seed")
        labels.sort(key=lambda label: (label in derived, label))
    if args.common:
        rows = [
            row for row in rows if all(label in row["readings"] for label in labels)
        ]
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["group"], []).append(row)
    for group, members in [("all", rows), *sorted(groups.items())]:
        print(f"\n== {group}")
        table(members, args.reference, labels)
    if args.rows is not None:
        print(f"\nkernels with a label at {args.rows}x or more:")
        for row in rows:
            if args.reference not in row["readings"]:
                continue
            ratios = {
                label: row["readings"][label] / row["readings"][args.reference]
                for label in labels
                if label in row["readings"] and label != "untuned"
            }
            if any(ratio >= args.rows for ratio in ratios.values()):
                cells = " ".join(
                    f"{label}={ratio:.2f}" for label, ratio in ratios.items()
                )
                print(f"  {row['target']}#{row['ordinal']} [{row['group']}] {cells}")
    if args.json is not None:
        args.json.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
