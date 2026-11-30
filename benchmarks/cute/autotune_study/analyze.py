"""Tables of what the study's searches recorded.

    python analyze.py convergence --run-dir RUN [--arm lfbo-full]
    python analyze.py oat --run-dir RUN [--arm oat]

``convergence``: per search of a tuner arm, how close its best config so far
is to the config it ended with after N timed trials, and how the untuned
default and the compiler's seeds compare.

``oat``: the one-at-a-time sweeps, knob by knob across kernels: how often a
knob exists, how often changing it changes the generated code at all, what a
wrong value costs around the tuned config, and what one change gains around
the best compiler seed.

Readings are compared kernel by kernel as ratios to that kernel's own
reference, never as absolute times across kernels.
"""

from __future__ import annotations

import argparse
import json
import math
import operator
from pathlib import Path
import statistics
import sys
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.cute.autotune_study import dataset

BUDGETS = (1, 2, 3, 5, 10, 20, 30, 50, 100, 200)


def geomean(values: list[float]) -> float:
    values = [v for v in values if v > 0 and math.isfinite(v)]
    if not values:
        return math.nan
    return math.exp(sum(math.log(v) for v in values) / len(values))


def quantile(values: list[float], q: float) -> float:
    values = sorted(v for v in values if math.isfinite(v))
    if not values:
        return math.nan
    position = q * (len(values) - 1)
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


def source_readings(search: dataset.Search) -> tuple[dict[str, str], dict[str, float]]:
    """Each config's kernel (its generated source, or the config itself where
    the search recorded no source) and each kernel's settled reading: the
    median of every reading of every config of it, on one scale
    (``Search.calibrated_readings``)."""
    kernel_of: dict[str, str] = {}
    for trial in search.trials:
        kernel_of.setdefault(trial.config_id, trial.source_hash or trial.config_id)
    readings: dict[str, list[float]] = {}
    timed = {trial.config_id for trial in search.trials if trial.timed}
    for config_id, values in search.calibrated_readings().items():
        # A deduplicated row repeats its kernel's first reading: count the
        # reading once, under the config that was timed.
        if config_id in timed:
            readings.setdefault(kernel_of[config_id], []).extend(values)
    settled = {kernel: statistics.median(vals) for kernel, vals in readings.items()}
    return kernel_of, settled


def convergence_row(search: dataset.Search) -> dict[str, Any] | None:
    kernel_of, settled = source_readings(search)
    if not settled:
        return None
    best = min(settled.values())

    def ratio(config_id: str | None) -> float:
        if config_id is None or config_id not in kernel_of:
            return math.nan
        reading = settled.get(kernel_of[config_id])
        return math.nan if reading is None else reading / best

    row: dict[str, Any] = {
        "search": search.name,
        "family": search.family,
        "kind": search.kind,
        "best_us": best * 1e3,
        "noise": search.noise(),
        "elapsed_s": search.elapsed_s,
        "n_configs": len(kernel_of),
        "n_kernels": len(settled),
        "n_seeds": len(search.seed_ids()),
        "n_coords": len(search.space.get("flat_spec", [])),
        "selected": ratio(search.selected_id),
        "fragment_default": ratio(search.default_id()),
        "exec_default": ratio(execution_default_id(search)),
    }
    seed_ratios = [ratio(seed) for seed in search.seed_ids()]
    seed_ratios = [r for r in seed_ratios if math.isfinite(r)]
    row["best_seed"] = min(seed_ratios, default=math.nan)
    row["first_seed"] = seed_ratios[0] if seed_ratios else math.nan
    row["median_seed"] = statistics.median(seed_ratios) if seed_ratios else math.nan
    # Best settled reading among the kernels timed within the first N timed
    # trials, in the search's own order.
    seen: set[str] = set()
    running = math.inf
    timed = 0
    after: dict[int, float] = {}
    elapsed_at: dict[int, float] = {}
    for trial in search.trials:
        if not trial.timed:
            continue
        timed += 1
        kernel = kernel_of[trial.config_id]
        if kernel not in seen:
            seen.add(kernel)
            running = min(running, settled[kernel])
        if timed in BUDGETS:
            after[timed] = running / best
            elapsed_at[timed] = trial.elapsed_s
    row["timed"] = timed
    for budget in BUDGETS:
        row[f"after_{budget}"] = after.get(budget, running / best)
        row[f"elapsed_{budget}"] = elapsed_at.get(budget, math.nan)
    for within in (1.10, 1.05, 1.02):
        count = 0
        running = math.inf
        reached = math.nan
        seen = set()
        for trial in search.trials:
            if not trial.timed:
                continue
            count += 1
            running = min(running, settled[kernel_of[trial.config_id]])
            if running <= best * within:
                reached = count
                break
        row[f"trials_to_{within:.2f}"] = reached
    return row


def execution_default_id(search: dataset.Search) -> str | None:
    """The untuned config's id among the search's trial rows."""
    recorded = search.space.get("execution_default_id")
    if recorded:
        return recorded
    config = search.space.get("execution_default")
    if config is None:
        return None
    # Runs recorded before the sidecar transferred it: the untuned config is
    # a compiler seed the backend promoted, or else the spec's default.
    for seed in search.space.get("compiler_seeds", []):
        if _same_named_values(config, seed["config"]):
            return seed["config_id"]
    default = search.space.get("default")
    if default and _same_named_values(config, default["config"]):
        return default["config_id"]
    return None


def _same_named_values(named: dict[str, Any], full: dict[str, Any]) -> bool:
    """Whether ``full`` has every value ``named`` names."""
    return all(full.get(key) == value for key, value in named.items())


def print_table(rows: list[dict[str, Any]], columns: list[str]) -> None:
    widths = [max([len(c), *(len(_cell(r.get(c))) for r in rows)]) for c in columns]
    print("  ".join(c.ljust(w) for c, w in zip(columns, widths, strict=True)))
    for row in rows:
        print(
            "  ".join(
                _cell(row.get(c)).ljust(w) for c, w in zip(columns, widths, strict=True)
            )
        )


def _cell(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        if math.isnan(value):
            return "-"
        return f"{value:.3f}" if abs(value) < 100 else f"{value:.0f}"
    return str(value)


def convergence(args: argparse.Namespace) -> None:
    searches = dataset.load_run(args.run_dir, arms=[args.arm])
    rows = [row for s in searches if s.ok and (row := convergence_row(s)) is not None]
    print(f"{len(rows)} searches of arm {args.arm}")
    if args.rows:
        print_table(
            rows,
            [
                "search",
                "best_us",
                "noise",
                "timed",
                "elapsed_s",
                "n_seeds",
                "fragment_default",
                "exec_default",
                "best_seed",
                "after_10",
                "after_100",
                "trials_to_1.05",
            ],
        )
    summary = []
    columns = [
        "fragment_default",
        "exec_default",
        "first_seed",
        "best_seed",
        *[f"after_{b}" for b in BUDGETS],
        "selected",
    ]
    for column in columns:
        values = [row[column] for row in rows if math.isfinite(row[column])]
        summary.append(
            {
                "what": column,
                "n": len(values),
                "geomean": geomean(values),
                "median": quantile(values, 0.5),
                "p90": quantile(values, 0.9),
                "max": max(values, default=math.nan),
                "within_2%": sum(v <= 1.02 for v in values) / max(len(values), 1),
                "within_5%": sum(v <= 1.05 for v in values) / max(len(values), 1),
                "within_10%": sum(v <= 1.10 for v in values) / max(len(values), 1),
            }
        )
    print("\nslowdown against the search's best kernel (1.0 = as fast):")
    print_table(
        summary,
        [
            "what",
            "n",
            "geomean",
            "median",
            "p90",
            "max",
            "within_2%",
            "within_5%",
            "within_10%",
        ],
    )
    for name in ("timed", "elapsed_s", "n_seeds", "n_coords", "noise", "best_us"):
        values = [row[name] for row in rows if row[name] is not None]
        print(
            f"{name}: median {quantile(values, 0.5):.3g}, p10 {quantile(values, 0.1):.3g}, "
            f"p90 {quantile(values, 0.9):.3g}, total {sum(values):.4g}"
        )
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))


def oat_moves(run_dir: Path, arm: str) -> list[dict[str, Any]]:
    """One row per move of every sweep and name of its base: the kernel, the
    base, the knob, the value it was moved to, and the reading against the
    base's. A sweep answers for every base that names its config (the
    record's ``aliases``), so its rows are there under each of those names."""
    rows: list[dict[str, Any]] = []
    for search in dataset.load_run(run_dir, arms=[arm]):
        path = run_dir / "jobs" / arm / search.job / f"oat-{search.index:03d}.json"
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        kernel_of, settled = source_readings(search)
        noise = search.noise()
        base_readings = {
            base["name"]: settled.get(kernel_of.get(base["config_id"], ""))
            for base in record["bases"]
        }
        for base in record["bases"]:
            base_reading = base_readings[base["name"]]
            if base_reading is None:
                continue
            base_flat = dataset.flatten_config(base["config"])
            first_row = len(rows)
            for move in base["moves"]:
                row = {
                    "search": search.name,
                    "family": search.family,
                    "base": base["name"],
                    "base_us": base_reading * 1e3,
                    "best_base_us": min(
                        (r for r in base_readings.values() if r), default=math.nan
                    )
                    * 1e3,
                    "noise": noise,
                    "key": move["key"],
                    "index": move["sequence_index"],
                    "value": move["value"],
                    "outcome": move["outcome"],
                    "ratio": math.nan,
                    "inert": False,
                }
                position = move["sequence_index"]
                coordinate = (
                    move["key"] if position is None else f"{move['key']}[{position}]"
                )
                row["from"] = base_flat.get(coordinate, base["config"].get(move["key"]))
                config_id = move.get("config_id")
                if move["outcome"] == "normalizes_to_base":
                    row["inert"] = True
                    row["ratio"] = 1.0
                elif config_id in kernel_of:
                    if kernel_of[config_id] == kernel_of.get(base["config_id"]):
                        row["inert"] = True
                        row["ratio"] = 1.0
                    elif kernel_of[config_id] in settled:
                        row["ratio"] = settled[kernel_of[config_id]] / base_reading
                    else:
                        row["outcome"] = "failed"
                rows.append(row)
            swept = rows[first_row:]
            for alias in base.get("aliases", []):
                rows.extend({**row, "base": alias} for row in swept)
    return rows


def oat(args: argparse.Namespace) -> None:
    rows = oat_moves(args.run_dir, args.arm)
    searches = sorted({row["search"] for row in rows})
    print(f"{len(rows)} rows over {len(searches)} kernels")
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1, default=repr))
    for base in sorted({row["base"] for row in rows}):
        base_rows = [row for row in rows if row["base"] == base]
        kernels = {row["search"] for row in base_rows}
        print(f"\n=== base {base}: {len(kernels)} kernels ===")
        table = []
        for key in sorted({row["key"] for row in base_rows}):
            key_rows = [row for row in base_rows if row["key"] == key]
            by_kernel: dict[str, list[dict[str, Any]]] = {}
            for row in key_rows:
                by_kernel.setdefault(row["search"], []).append(row)
            live = 0  # kernels where some value of the knob changes the code
            worst: list[float] = []
            best: list[float] = []
            gains = 0
            for kernel_rows in by_kernel.values():
                ratios = [
                    row["ratio"]
                    for row in kernel_rows
                    if not row["inert"] and math.isfinite(row["ratio"])
                ]
                if not ratios:
                    continue
                live += 1
                noise = kernel_rows[0]["noise"] or 0.0
                worst.append(max(ratios))
                best.append(min(ratios))
                # A gain: faster than the base by more than twice the spread
                # of repeated readings of one config, and by at least 2%.
                if min(ratios) < 1 - max(0.02, 2 * noise):
                    gains += 1
            table.append(
                {
                    "key": key,
                    "kernels": len(by_kernel),
                    "live": live,
                    "live%": live / max(len(by_kernel), 1),
                    "gain_kernels": gains,
                    "gain%": gains / max(len(kernels), 1),
                    "best_med": quantile(best, 0.5),
                    "best_p10": quantile(best, 0.1),
                    "best_min": min(best, default=math.nan),
                    "worst_med": quantile(worst, 0.5),
                    "worst_p90": quantile(worst, 0.9),
                }
            )
        table.sort(key=lambda r: (-r["gain_kernels"], -r["live"]))
        print_table(
            table,
            [
                "key",
                "kernels",
                "live",
                "live%",
                "gain_kernels",
                "gain%",
                "best_med",
                "best_p10",
                "best_min",
                "worst_med",
                "worst_p90",
            ],
        )


def move_label(row: dict[str, Any]) -> str:
    """What a move does, in terms that mean the same on every kernel: a step
    of an ordered knob in powers of two (``x2``, ``/4``), a per-site list
    filled with one value (``all=l2_last``) or changed at one site
    (``site=l2_last``), else the value moved to."""
    value, origin = row["value"], row["from"]
    if isinstance(value, list):
        if isinstance(origin, (list, tuple)) and len(origin) == len(value):
            changed = [v for v, o in zip(value, origin, strict=True) if v != o]
            if len(set(value)) == 1 and len(value) > 1:
                return f"all={value[0]!r}"
            if len(changed) == 1:
                return f"site={changed[0]!r}" if len(value) > 1 else f"={changed[0]!r}"
        return "list"
    numeric = (
        isinstance(value, int)
        and isinstance(origin, int)
        and not isinstance(value, bool)
        and not isinstance(origin, bool)
    )
    if numeric and row["key"] in ORDERED_KEYS:
        if origin <= 0 or value <= 0:
            return f"{origin}->{value}" if origin <= 0 else f"->{value}"
        steps = math.log2(value / origin)
        if steps == int(steps):
            return f"x{2 ** int(steps)}" if steps > 0 else f"/{2 ** int(-steps)}"
    return f"={value!r}"


ORDERED_KEYS = (
    "block_sizes",
    "num_threads",
    "reduction_loops",
    "cute_vector_widths",
    "cute_lane_unroll",
)


def knobs(args: argparse.Namespace) -> None:
    """Knob by knob: what the sweeps say about how a search should treat it."""
    rows = oat_moves(args.run_dir, args.arm)
    all_kernels = {row["search"] for row in rows}
    print(f"{len(all_kernels)} kernels")
    report: dict[str, Any] = {}
    table = []
    for key in sorted({row["key"] for row in rows}):
        entry: dict[str, Any] = {"key": key}
        for base in ("best", "best_seed"):
            by_kernel: dict[str, list[dict[str, Any]]] = {}
            for row in rows:
                if row["key"] == key and row["base"] == base:
                    by_kernel.setdefault(row["search"], []).append(row)
            live = []
            for kernel_rows in by_kernel.values():
                ratios = [
                    r["ratio"]
                    for r in kernel_rows
                    if not r["inert"] and math.isfinite(r["ratio"])
                ]
                if ratios:
                    noise = kernel_rows[0]["noise"] or 0.0
                    live.append((min(ratios), max(ratios), max(0.02, 2 * noise)))
            entry[f"{base}_kernels"] = len(by_kernel)
            entry[f"{base}_live"] = len(live)
            entry[f"{base}_gain_n"] = sum(low < 1 - bar for low, _high, bar in live)
            entry[f"{base}_gain_mean"] = sum(
                max(0.0, 1 - low) for low, _high, _bar in live
            ) / max(len(by_kernel), 1)
            entry[f"{base}_next_med"] = quantile([low for low, _h, _b in live], 0.5)
            entry[f"{base}_next_p90"] = quantile([low for low, _h, _b in live], 0.9)
            entry[f"{base}_worst_med"] = quantile([high for _l, high, _b in live], 0.5)
        kernels = entry["best_kernels"]
        live_share = entry["best_live"] / max(kernels, 1)
        gain_share = entry["best_seed_gain_n"] / max(entry["best_seed_kernels"], 1)
        if live_share < 0.05:
            kind = "inert"
        elif gain_share >= 0.15:
            kind = "search-first"
        elif gain_share >= 0.04:
            kind = "search-later"
        elif entry["best_next_med"] >= 1.5:
            kind = "mode (keep the seed's)"
        else:
            kind = "keep the seed's"
        entry["class"] = kind
        entry["present"] = kernels / max(len(all_kernels), 1)
        entry["live_share"] = live_share
        entry["seed_gain_share"] = gain_share
        table.append(entry)
        report[key] = entry
    table.sort(key=lambda e: (-e["best_seed_gain_mean"], -e["live_share"]))
    print_table(
        table,
        [
            "key",
            "class",
            "present",
            "live_share",
            "seed_gain_share",
            "best_seed_gain_mean",
            "best_seed_next_med",
            "best_next_med",
            "best_next_p90",
            "best_worst_med",
        ],
    )
    # Value by value: how often a move helps around the best seed, and what
    # it costs around the tuned config.
    print("\nmoves (around the best seed: share of kernels where the move is a")
    print("gain; around the tuned config: median and p90 cost of the move):")
    moves = []
    labelled: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = {}
    for row in rows:
        if row["base"] not in ("best", "best_seed"):
            continue
        label = move_label(row)
        labelled.setdefault((row["key"], label), {}).setdefault(row["base"], []).append(
            row
        )
    for (key, label), by_base in sorted(labelled.items()):
        seed_rows = [
            r
            for r in by_base.get("best_seed", [])
            if not r["inert"] and math.isfinite(r["ratio"])
        ]
        best_rows = [
            r
            for r in by_base.get("best", [])
            if not r["inert"] and math.isfinite(r["ratio"])
        ]
        seed_kernels: dict[str, float] = {}
        for r in seed_rows:
            seed_kernels[r["search"]] = min(
                seed_kernels.get(r["search"], math.inf), r["ratio"]
            )
        best_kernels: dict[str, float] = {}
        for r in best_rows:
            best_kernels[r["search"]] = min(
                best_kernels.get(r["search"], math.inf), r["ratio"]
            )
        if len(seed_kernels) + len(best_kernels) < args.min_kernels:
            continue
        gains = sum(v < 0.98 for v in seed_kernels.values())
        moves.append(
            {
                "key": key,
                "move": label,
                "seed_live": len(seed_kernels),
                "seed_gains": gains,
                "seed_gain_share": gains / max(len(seed_kernels), 1),
                "seed_med": quantile(list(seed_kernels.values()), 0.5),
                "seed_p10": quantile(list(seed_kernels.values()), 0.1),
                "best_live": len(best_kernels),
                "best_med": quantile(list(best_kernels.values()), 0.5),
                "best_p90": quantile(list(best_kernels.values()), 0.9),
            }
        )
    moves.sort(key=lambda m: (m["key"], -m["seed_gain_share"]))
    print_table(
        moves,
        [
            "key",
            "move",
            "seed_live",
            "seed_gains",
            "seed_gain_share",
            "seed_med",
            "seed_p10",
            "best_live",
            "best_med",
            "best_p90",
        ],
    )
    if args.out:
        args.out.write_text(json.dumps({"knobs": report, "moves": moves}, indent=1))


def staged_rows(run_dir: Path, arm: str) -> list[dict[str, Any]]:
    """One row per search of a budgeted-search arm: its pick against the
    reference config, both read in the search's own process."""
    rows: list[dict[str, Any]] = []
    for directory in dataset.finished_job_dirs(run_dir, arm):
        status = json.loads((directory / "status.json").read_text())
        for path in sorted(directory.glob("staged-[0-9]*.json")):
            record = json.loads(path.read_text())

            def against(entry: dict[str, Any], reference: dict[str, Any]) -> float:
                # Readings of the confirming rounds where both have one, else
                # both candidate readings: never one of each.
                kind = (
                    "reading"
                    if entry.get("reading") and reference.get("reading")
                    else "first"
                )
                return entry[kind] / reference[kind]

            selected = record["selected"]
            row: dict[str, Any] = {
                "job": directory.name,
                "kernel": record.get("plan_kernel"),
                "ordinal": record["ordinal"],
                "timed": record["timed"],
                "selected_us": (selected.get("reading") or selected["first"]) * 1e3,
                "job_s": status.get("elapsed_s"),
                "returncode": status.get("returncode"),
            }
            for name, reference in record["references"].items():
                row[f"vs_{name}"] = against(selected, reference)
                row[f"seeds_vs_{name}"] = against(record["seeds_best"], reference)
            result_path = directory / f"result-{record['ordinal']:03d}.json"
            if result_path.exists():
                row["search_s"] = json.loads(result_path.read_text()).get("elapsed_s")
            rows.append(row)
    return rows


def staged(args: argparse.Namespace) -> None:
    summary = []
    for arm in args.arm:
        rows = staged_rows(args.run_dir, arm)
        if args.rows:
            print(f"--- {arm}")
            print_table(
                rows,
                [
                    "job",
                    "kernel",
                    "timed",
                    "selected_us",
                    *sorted({k for r in rows for k in r if "vs_" in k}),
                    "search_s",
                ],
            )
        for column in sorted({k for r in rows for k in r if "vs_" in k}):
            values = [r[column] for r in rows if column in r]
            summary.append(
                {
                    "arm": arm,
                    "what": column,
                    "n": len(values),
                    "geomean": geomean(values),
                    "median": quantile(values, 0.5),
                    "p90": quantile(values, 0.9),
                    "max": max(values, default=math.nan),
                    "within_2%": sum(v <= 1.02 for v in values) / max(len(values), 1),
                    "within_5%": sum(v <= 1.05 for v in values) / max(len(values), 1),
                    "within_10%": sum(v <= 1.10 for v in values) / max(len(values), 1),
                    "search_s_med": quantile(
                        [r["search_s"] for r in rows if r.get("search_s")], 0.5
                    ),
                    "timed_med": quantile([float(r["timed"]) for r in rows], 0.5),
                }
            )
    print_table(
        summary,
        [
            "arm",
            "what",
            "n",
            "geomean",
            "median",
            "p90",
            "max",
            "within_2%",
            "within_5%",
            "within_10%",
            "search_s_med",
            "timed_med",
        ],
    )


def compare(args: argparse.Namespace) -> None:
    """One table for the kernels every listed arm has: slowdown against the
    reference tuner's own pick of the untuned config, the best seed, the
    reference tuner cut off after N timed configs, and each budgeted arm."""
    reference: dict[tuple[str, int], dict[str, Any]] = {}
    for search in dataset.load_run(args.run_dir, arms=[args.reference]):
        if not search.ok:
            continue
        row = convergence_row(search)
        if row is None or not math.isfinite(row["selected"]):
            continue
        # convergence_row is against the fastest kernel the tuner read;
        # everything here is against the config it returned.
        scale = row["selected"]
        entry: dict[str, Any] = {
            "kernel": search.name,
            "family": search.family,
            "n_seeds": row["n_seeds"],
            "untuned": row["exec_default"] / scale,
            "best_seed": row["best_seed"] / scale,
            f"{args.reference}_s": row["elapsed_s"],
            f"{args.reference}_timed": row["timed"],
        }
        for budget in (10, 100):
            entry[f"{args.reference}@{budget}"] = row[f"after_{budget}"] / scale
        reference[(search.job, search.index)] = entry
    columns = ["untuned", "best_seed", f"{args.reference}@10", f"{args.reference}@100"]
    if args.quick:
        # The quick tuner's pick was read beside the reference's in the
        # budgeted arms' own processes: its slowdown is the quotient.
        for search in dataset.load_run(args.run_dir, arms=[args.quick]):
            found = reference.get((search.job, search.index))
            row = convergence_row(search) if search.ok else None
            if found is not None and row is not None:
                found[f"{args.quick}_s"] = row["elapsed_s"]
                found[f"{args.quick}_timed"] = row["timed"]
        for row in staged_rows(args.run_dir, args.arm[-1]):
            found = reference.get((row["job"], row["ordinal"]))
            if found is not None and "vs_quick" in row and "vs_selected" in row:
                found[args.quick] = row["vs_selected"] / row["vs_quick"]
        columns.append(args.quick)
    for arm in args.arm:
        for row in staged_rows(args.run_dir, arm):
            found = reference.get((row["job"], row["ordinal"]))
            if found is not None and "vs_selected" in row:
                found[arm] = row["vs_selected"]
                found[f"{arm}_s"] = row.get("search_s")
                found[f"{arm}_timed"] = row["timed"]
        columns.append(arm)
    needed = [*args.arm, *([args.quick] if args.quick else [])]
    rows = [entry for entry in reference.values() if all(c in entry for c in needed)]
    if args.seeded_only:
        rows = [row for row in rows if row["n_seeds"]]
    if args.jobs:
        wanted = set(json.loads(args.jobs.read_text())["jobs"])
        rows = [
            row
            for row in rows
            if (row["kernel"].split("#", 1)[0] in wanted) != args.exclude_jobs
        ]
    print(f"{len(rows)} kernels with every arm")
    if args.rows:
        ordered = sorted(rows, key=operator.itemgetter("kernel"))
        print_table(ordered, ["kernel", *columns])
    summary = []
    for column in columns:
        values = [
            row[column] for row in rows if math.isfinite(row.get(column, math.nan))
        ]
        seconds = [row[f"{column}_s"] for row in rows if row.get(f"{column}_s")]
        timed = [
            float(row[f"{column}_timed"]) for row in rows if f"{column}_timed" in row
        ]
        summary.append(
            {
                "what": column,
                "n": len(values),
                "geomean": geomean(values),
                "median": quantile(values, 0.5),
                "p90": quantile(values, 0.9),
                "max": max(values, default=math.nan),
                "within_2%": sum(v <= 1.02 for v in values) / max(len(values), 1),
                "within_5%": sum(v <= 1.05 for v in values) / max(len(values), 1),
                "within_10%": sum(v <= 1.10 for v in values) / max(len(values), 1),
                "timed_med": quantile(timed, 0.5),
                "search_s_med": quantile(seconds, 0.5),
            }
        )
    reference_seconds = [row[f"{args.reference}_s"] for row in rows]
    summary.append(
        {
            "what": f"{args.reference} (its pick)",
            "n": len(rows),
            "geomean": 1.0,
            "median": 1.0,
            "timed_med": quantile(
                [float(row[f"{args.reference}_timed"]) for row in rows], 0.5
            ),
            "search_s_med": quantile(reference_seconds, 0.5),
        }
    )
    print_table(
        summary,
        [
            "what",
            "n",
            "geomean",
            "median",
            "p90",
            "max",
            "within_2%",
            "within_5%",
            "within_10%",
            "timed_med",
            "search_s_med",
        ],
    )
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))


def verify(args: argparse.Namespace) -> None:
    """The harness's readings of each variant's pick (``verify_port.py``):
    slowdown against the reference variant, port by port."""
    rows = []
    for directory in dataset.finished_job_dirs(args.run_dir, args.arm):
        path = directory / "record.json"
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        readings: dict[str, list[float]] = {}
        for entry in record["rounds"]:
            value = entry.get("helion_cute", {}).get(args.timer)
            if value:
                readings.setdefault(entry["variant"], []).append(value)
        if args.reference not in readings:
            continue
        base = statistics.median(readings[args.reference])
        row: dict[str, Any] = {"port": record["repro"], f"{args.reference}_us": base}
        for variant, values in readings.items():
            row[variant] = statistics.median(values) / base
            row[f"{variant}_spread"] = (max(values) - min(values)) / min(values)
        rows.append(row)
    variants = sorted(
        {
            k
            for row in rows
            for k in row
            if not k.endswith(("_us", "_spread")) and k != "port"
        }
    )
    print(f"{len(rows)} ports, timer {args.timer}, against {args.reference}")
    if args.rows:
        print_table(rows, ["port", f"{args.reference}_us", *variants])
    summary = []
    for variant in variants:
        values = [row[variant] for row in rows if variant in row]
        spreads = [row[f"{variant}_spread"] for row in rows if variant in row]
        summary.append(
            {
                "variant": variant,
                "n": len(values),
                "geomean": geomean(values),
                "median": quantile(values, 0.5),
                "p90": quantile(values, 0.9),
                "max": max(values, default=math.nan),
                "within_2%": sum(v <= 1.02 for v in values) / max(len(values), 1),
                "within_5%": sum(v <= 1.05 for v in values) / max(len(values), 1),
                "within_10%": sum(v <= 1.10 for v in values) / max(len(values), 1),
                "repeat_spread_med": quantile(spreads, 0.5),
            }
        )
    print_table(
        summary,
        [
            "variant",
            "n",
            "geomean",
            "median",
            "p90",
            "max",
            "within_2%",
            "within_5%",
            "within_10%",
            "repeat_spread_med",
        ],
    )


# The stages of a ``StagedSearch`` that spend its budget, which are also the
# phase names it times their configs under.
STAGES = ("seeds", "moves", "descend", "branch", "restart")


def phases(args: argparse.Namespace) -> None:
    """Where a budgeted arm's timed configs go, and where its steps come
    from: per stage, the timed configs and the contests a candidate won
    against the search's incumbent.

    A trajectory event names its stage (``StagedSearch._stage``): what a
    branch or a restart times and contests is theirs, and of their contests
    only the closing one, their best config against the search's incumbent,
    is a step. A record without those tags is read by its phase names: a
    timed config belongs to the phase it was timed under and a contest to
    the phase of the configs timed before it, which credits the moves and
    walks inside a branch, and every contest there, to ``moves`` and
    ``descend``."""
    spent: dict[str, int] = {}
    kernels = 0
    won: dict[str, int] = {}
    gain: dict[str, float] = {}
    paths = [
        path
        for directory in dataset.finished_job_dirs(args.run_dir, args.arm)
        for path in sorted(directory.glob("staged-[0-9]*.json"))
    ]
    for path in paths:
        record = json.loads(path.read_text())
        kernels += 1
        tolerance = record.get("tolerance", 0.01)
        stage = "seeds"
        for event in record["trajectory"]:
            name = event["phase"]
            if "stage" in event:
                stage = event["stage"]
            elif name in STAGES:
                stage = name
            if name in STAGES:
                if event.get("counted") and event.get("outcome") != "deduplicated":
                    spent[stage] = spent.get(stage, 0) + 1
            elif name == "contest" and not event.get("within_branch"):
                held = event.get("incumbent_ms")
                best = min(
                    (c["perf_ms"] for c in event["candidates"] if c.get("perf_ms")),
                    default=None,
                )
                if held and best and best < held * (1 - tolerance):
                    won[stage] = won.get(stage, 0) + 1
                    gain[stage] = gain.get(stage, 0.0) + math.log(held / best)
    print(f"{kernels} kernels of arm {args.arm}")
    table = [
        {
            "stage": name,
            "timed_per_kernel": spent.get(name, 0) / max(kernels, 1),
            "steps_per_kernel": won.get(name, 0) / max(kernels, 1),
            "mean_log_gain": gain.get(name, 0.0) / max(kernels, 1),
            "gain_per_timed": gain.get(name, 0.0) / max(spent.get(name, 0), 1),
        }
        for name in STAGES
    ]
    print_table(
        table,
        [
            "stage",
            "timed_per_kernel",
            "steps_per_kernel",
            "mean_log_gain",
            "gain_per_timed",
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("convergence")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--arm", default="lfbo-full")
    p.add_argument("--rows", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    p.set_defaults(fn=convergence)
    p = sub.add_parser("oat")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--arm", default="oat")
    p.add_argument("--out", type=Path, default=None)
    p.set_defaults(fn=oat)
    p = sub.add_parser("knobs")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--arm", default="oat")
    p.add_argument("--min-kernels", type=int, default=3)
    p.add_argument("--out", type=Path, default=None)
    p.set_defaults(fn=knobs)
    p = sub.add_parser("verify")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--reference", default="lfbo")
    p.add_argument(
        "--timer", default="cold_us", choices=("cold_us", "bb_us", "kernel_us")
    )
    p.add_argument("--rows", action="store_true")
    p.set_defaults(fn=verify)
    p = sub.add_parser("phases")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--arm", required=True)
    p.set_defaults(fn=phases)
    p = sub.add_parser("compare")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--reference", default="lfbo-full")
    p.add_argument("--arm", nargs="+", required=True)
    p.add_argument("--rows", action="store_true")
    p.add_argument("--seeded-only", action="store_true")
    p.add_argument("--quick", default=None, help="a quick tuner's arm to list too")
    p.add_argument(
        "--jobs",
        type=Path,
        default=None,
        help="a frozen-policies file: only the kernels of its jobs",
    )
    p.add_argument(
        "--exclude-jobs",
        action="store_true",
        help="with --jobs: only the kernels of other jobs (held out)",
    )
    p.add_argument("--out", type=Path, default=None)
    p.set_defaults(fn=compare)
    p = sub.add_parser("staged")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--arm", nargs="+", required=True)
    p.add_argument("--rows", action="store_true")
    p.set_defaults(fn=staged)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
