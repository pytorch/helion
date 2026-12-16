"""Derive a ``StagedSearch`` policy from the one-at-a-time sweeps.

    python policy.py --run-dir RUN --budget 100 [--exclude-fold 3] --out policy.json

The sweeps around each kernel's best compiler seed say, move by move, how
often a single change makes the kernel faster and by how much. A policy
orders those moves by the gain one attempt is worth on average (an attempt
that generates code already timed costs nothing, so a move that rarely
applies is not penalized), and names the knobs worth a full walk afterwards
and the ones a search should leave as the seed has them.

Kernels are split into folds by the name of their job, so that a policy can
be derived without the kernels it is then judged on (``--exclude-fold``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.cute.autotune_study import analyze
from benchmarks.cute.autotune_study import dataset

FOLDS = 5
# A move enters a policy when one attempt gains at least this much on
# average over the kernels that have its knob, on at least this many kernels.
MIN_MEAN_GAIN = 0.001
MIN_GAIN_KERNELS = 2
# A knob gets an early walk when some value of it is a gain on this share of
# the kernels that have it.
WALK_GAIN_SHARE = 0.04
# A knob gets a branch when its best other value costs this much around the
# tuned config on at least this many kernels.
BRANCH_COST = 1.3
BRANCH_MIN_KERNELS = 2
# A tuned config needs its value of a knob when the knob's best other value
# costs this much around it.
STRUCTURE_COST = 1.05
# Per-site lists and permutations: walked, never branched on.
LIST_KEYS = ("load_eviction_policies", "loop_orders")
# A knob is left as the seed has it when, on at least this many kernels,
# its best other value costs this much at the median and gains nowhere.
LEAVE_MIN_KERNELS = 2
LEAVE_MEDIAN_COST = 1.3


def fold_of(job: str) -> int:
    return int(hashlib.sha256(job.encode()).hexdigest(), 16) % FOLDS


def job_of(search_name: str) -> str:
    return search_name.split("#", 1)[0]


def move_spec(row: dict[str, Any]) -> dict[str, Any] | None:
    """A sweep move as a policy move (None: not one a policy can name)."""
    label = analyze.move_label(row)
    key = row["key"]
    if label in ("x2", "/2"):
        return {"key": key, "step": 1 if label == "x2" else -1}
    if label.startswith("all="):
        return {"key": key, "fill": row["value"][0]}
    if label.startswith("=") and not isinstance(row["value"], list):
        return {"key": key, "to": row["value"]}
    return None


def load_bearing(rows: list[dict[str, Any]]) -> dict[tuple[str, str], float]:
    """Per kernel and knob (per-site lists apart): what the best other value
    of the knob costs around the kernel's tuned config."""
    cheapest: dict[tuple[str, str], float] = {}
    for row in rows:
        if (
            row["base"] == "best"
            and row["key"] not in LIST_KEYS
            and not isinstance(row["value"], list)
            and not row["inert"]
            and math.isfinite(row["ratio"])
        ):
            where = (row["search"], row["key"])
            cheapest[where] = min(cheapest.get(where, math.inf), row["ratio"])
    return cheapest


def bundles(
    searches: list[dataset.Search],
    rows: list[dict[str, Any]],
    limit: int = 6,
) -> list[dict[str, Any]]:
    """Sets of knob values that tuned configs have, that their kernel's best
    seed lacks and that the tuned config needs, on more than one kernel:
    structures the compiler's seeds do not offer there, each for a search
    to try whole (one such knob changed alone is usually invalid or a loss).

    A kernel's set is what its tuned config changes against its best seed
    (the spec's default where it has no seed), counting a knob only where
    the sweep around the tuned config says that its best other value costs
    ``STRUCTURE_COST`` there: a tuned config's value of a knob that makes no
    difference is an accident. Candidates are those sets and their pairwise
    intersections of two or more values; a candidate's support is the number
    of kernels whose set contains it.
    """
    costs = load_bearing(rows)
    deltas: list[frozenset[tuple[str, str]]] = []
    for search in searches:
        if not search.ok or not search.selected_config:
            continue
        kernel_of, settled = analyze.source_readings(search)
        seeds = [
            seed
            for seed in search.space.get("compiler_seeds", [])
            if kernel_of.get(seed["config_id"]) in settled
        ]
        if seeds:
            start = min(seeds, key=lambda seed: settled[kernel_of[seed["config_id"]]])[
                "config"
            ]
        else:
            start = search.space.get("default", {}).get("config", {})
        delta = frozenset(
            (key, json.dumps(value))
            for key, value in search.selected_config.items()
            if start.get(key) != value
            and costs.get((search.name, key), 0.0) >= STRUCTURE_COST
            # A kernel's loop geometry (sizes per block) is its own.
            and not (
                isinstance(value, list) and any(type(item) is int for item in value)
            )
        )
        if len(delta) >= 2:
            deltas.append(delta)
    candidates = set(deltas)
    for first in deltas:
        for second in deltas:
            common = first & second
            if len(common) >= 2:
                candidates.add(common)
    scored = []
    for candidate in candidates:
        support = sum(candidate <= delta for delta in deltas)
        if support >= 2:
            scored.append((support, len(candidate), sorted(candidate)))
    scored.sort(reverse=True)
    chosen: list[dict[str, Any]] = []
    for support, _size, items in scored[:limit]:
        chosen.append(
            {
                "set": {key: json.loads(value) for key, value in items},
                "kernels": support,
            }
        )
    return chosen


def derive(
    rows: list[dict[str, Any]],
    budget: int,
    searches: list[dataset.Search] | None = None,
) -> dict[str, Any]:
    """A policy for ``budget`` timed configs from sweep rows
    (``analyze.oat_moves``) and, for its bundles, the tuner's searches of
    the same kernels."""
    seed_rows = [row for row in rows if row["base"] == "best_seed"]
    kernels_with: dict[str, set[str]] = {}
    for row in seed_rows:
        kernels_with.setdefault(row["key"], set()).add(row["search"])
    # Per move and kernel: the best reading the move gives on any coordinate
    # of its key (1.0 where it changes nothing).
    by_move: dict[str, dict[str, float]] = {}
    specs: dict[str, dict[str, Any]] = {}
    for row in seed_rows:
        spec = move_spec(row)
        if spec is None:
            continue
        name = json.dumps(spec, sort_keys=True)
        specs[name] = spec
        ratio = row["ratio"] if math.isfinite(row["ratio"]) else math.inf
        kernel = by_move.setdefault(name, {})
        kernel[row["search"]] = min(kernel.get(row["search"], math.inf), ratio)
    # Moves of one knob are alternatives: after the first, another is worth
    # only what it adds where the ones before it fell short. So each knob's
    # moves are ordered greedily by that marginal gain, which is also the
    # score they are merged by across knobs (changes of different knobs
    # mostly compose).
    by_key: dict[str, list[str]] = {}
    for name in by_move:
        by_key.setdefault(specs[name]["key"], []).append(name)
    moves = []
    for key, names in by_key.items():
        population = len(kernels_with[key])
        reached: dict[str, float] = {}
        remaining = list(names)
        while remaining:
            scores = {
                name: sum(
                    max(0.0, reached.get(kernel, 1.0) - ratio)
                    for kernel, ratio in by_move[name].items()
                )
                / population
                for name in remaining
            }
            chosen = max(remaining, key=lambda name: scores[name])
            gain = scores[chosen]
            gain_kernels = sum(ratio < 0.98 for ratio in by_move[chosen].values())
            remaining.remove(chosen)
            if gain < MIN_MEAN_GAIN or gain_kernels < MIN_GAIN_KERNELS:
                continue
            for kernel, ratio in by_move[chosen].items():
                reached[kernel] = min(reached.get(kernel, 1.0), ratio)
            moves.append(
                {
                    **specs[chosen],
                    "mean_gain": round(gain, 5),
                    "gain_kernels": gain_kernels,
                    "kernels": population,
                }
            )
    moves.sort(key=lambda move: -move["mean_gain"])
    # Knobs by what any single change of them gains around the best seed:
    # the ones that paid off somewhere get a walk first, most promising
    # first; the ones whose every change is a clear loss wherever it changes
    # the code (they select the kernel's structure, which the seed chose) or
    # that never change the code are left alone; the rest are walked last.
    walk: list[tuple[float, str]] = []
    leave: list[str] = []
    for key, kernels in kernels_with.items():
        best: dict[str, float] = {}
        for row in seed_rows:
            if row["key"] == key and not row["inert"] and math.isfinite(row["ratio"]):
                best[row["search"]] = min(
                    best.get(row["search"], math.inf), row["ratio"]
                )
        share = sum(ratio < 0.98 for ratio in best.values()) / len(kernels)
        mean_gain = sum(max(0.0, 1 - ratio) for ratio in best.values()) / len(kernels)
        if share >= WALK_GAIN_SHARE:
            walk.append((mean_gain, key))
        elif not best or (
            len(best) >= LEAVE_MIN_KERNELS
            and analyze.quantile(list(best.values()), 0.5) >= LEAVE_MEDIAN_COST
            and min(best.values()) >= 0.99
        ):
            leave.append(key)
    walk.sort(reverse=True)
    walk_keys = [key for _gain, key in walk]
    # Structure knobs: unordered knobs whose other value is a clear loss
    # around tuned configs (the tuned structure depends on them), most
    # widely live first. A search gives each a branch of its own.
    branch: list[tuple[int, str]] = []
    for key in kernels_with:
        if key in analyze.ORDERED_KEYS or key in LIST_KEYS:
            continue
        worst: dict[str, float] = {}
        # Switches and named modes only: a numeric choice is walked.
        if not all(
            isinstance(row["value"], (bool, str)) for row in rows if row["key"] == key
        ):
            continue
        for row in rows:
            if (
                row["base"] == "best"
                and row["key"] == key
                and not row["inert"]
                and math.isfinite(row["ratio"])
            ):
                worst[row["search"]] = min(
                    worst.get(row["search"], math.inf), row["ratio"]
                )
        costly = sum(ratio >= BRANCH_COST for ratio in worst.values())
        if costly >= BRANCH_MIN_KERNELS:
            branch.append((costly, key))
    branch.sort(reverse=True)
    branch_keys = [key for _count, key in branch]
    policy: dict[str, Any] = {
        "budget": budget,
        "seed_order": "diverse",
        "moves": moves,
        "derived_from_kernels": len({row["search"] for row in seed_rows}),
    }
    if budget <= 20:
        policy.update(
            # Kernels with two or three dozen seeds need about six of them
            # (most different first) to have a good one among them.
            seed_trials=max(2, round(0.6 * budget)),
            tiers=[],
            passes=0,
            confirm_top=2,
        )
    else:
        policy.update(
            seed_trials=8,
            tiers=[walk_keys, ["*"]],
            skip=sorted(leave),
            passes=3,
            confirm_top=3,
            # Every knob left alone is a structure knob too: its other
            # value alone is a loss, which says nothing about that value
            # with a geometry of its own.
            branch_keys=[
                *branch_keys,
                *[key for key in sorted(leave) if key not in branch_keys],
            ],
            bundles=bundles(searches or [], rows),
        )
    return policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--arm", default="oat")
    parser.add_argument("--tuner-arm", default="lfbo-full")
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--exclude-fold", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    rows = analyze.oat_moves(args.run_dir, args.arm)
    searches = dataset.load_run(args.run_dir, arms=[args.tuner_arm])
    if args.exclude_fold is not None:
        rows = [
            row for row in rows if fold_of(job_of(row["search"])) != args.exclude_fold
        ]
        searches = [s for s in searches if fold_of(s.job) != args.exclude_fold]
    policy = derive(rows, args.budget, searches)
    text = json.dumps(policy, indent=1)
    if args.out:
        args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
