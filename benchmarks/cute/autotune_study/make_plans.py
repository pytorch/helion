"""Write the plan files the study's search classes read.

    python make_plans.py oat --run-dir RUN --from-arm lfbo-full

``oat``: for every finished job of ``--from-arm``, ``RUN/plans/oat/<target>.json``
names, search by search, the bases of ``OATSearch``'s one-at-a-time sweeps: the
config that arm selected (``best``), the compiler seed that arm read fastest
(``best_seed``) and the config the kernel runs with untuned (``exec_default``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.cute.autotune_study import analyze
from benchmarks.cute.autotune_study import dataset
from benchmarks.cute.autotune_study import policy


def oat(args: argparse.Namespace) -> None:
    out_dir = args.run_dir / "plans" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    by_job: dict[str, list[dataset.Search]] = {}
    for search in dataset.load_run(args.run_dir, arms=[args.from_arm]):
        by_job.setdefault(search.job, []).append(search)
    written = 0
    for job, searches in by_job.items():
        if any(s.job_status.get("returncode") != 0 for s in searches):
            continue
        entries = []
        for search in sorted(searches, key=lambda s: s.index):
            bases: dict[str, object] = {}
            if "selected" in search.result:
                bases["best"] = search.result["selected"]
            readings = search.best_reading()
            seeds = [
                seed
                for seed in search.space.get("compiler_seeds", [])
                if seed["config_id"] in readings
            ]
            if seeds:
                best_seed = min(seeds, key=lambda seed: readings[seed["config_id"]])
                bases["best_seed"] = best_seed["config"]
            # The untuned config, where the backend promoted a seed to it:
            # around the spec's own default most knobs change nothing.
            untuned = search.space.get("execution_default")
            fragment_default = search.space.get("default", {}).get("config", {})
            if untuned and any(
                fragment_default.get(key) != value for key, value in untuned.items()
            ):
                bases["exec_default"] = untuned
            entries.append({"kernel": search.kernel, "bases": bases})
        (out_dir / f"{job}.json").write_text(
            json.dumps({"searches": entries}, indent=1)
        )
        written += 1
    print(f"wrote {written} plans to {out_dir}")


def staged(args: argparse.Namespace) -> None:
    """The config ``--from-arm`` selected, as the reference a budgeted search
    is read against in its own process."""
    out_dir = args.run_dir / "plans" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    by_job: dict[str, list[dataset.Search]] = {}
    for search in dataset.load_run(args.run_dir, arms=[args.from_arm]):
        by_job.setdefault(search.job, []).append(search)
    # A policy per fold, derived without the fold's kernels.
    policies: dict[int, dict[str, object]] = {}
    frozen: dict[str, Any] = {}
    if args.frozen_policies:
        # Policies derived once (``freeze``): the jobs they were derived
        # from get their fold's policy, every other job the policy of all
        # of them, which none of its kernels had a part in.
        frozen = json.loads(args.frozen_policies.read_text())
        policies = {int(fold): entry for fold, entry in frozen["folds"].items()}
    elif args.policy_budget:
        rows = analyze.oat_moves(args.run_dir, args.policy_arm)
        tuned = dataset.load_run(args.run_dir, arms=[args.policy_tuner_arm])
        for fold in range(policy.FOLDS):
            kept = [
                row
                for row in rows
                if policy.fold_of(policy.job_of(row["search"])) != fold
            ]
            others = [s for s in tuned if policy.fold_of(s.job) != fold]
            policies[fold] = policy.derive(kept, args.policy_budget, others)
        (out_dir / "policies.json").write_text(json.dumps(policies, indent=1))
    extra_arms = dict(item.split("=", 1) for item in args.reference)
    overrides = {
        key: json.loads(value)
        for key, value in (item.split("=", 1) for item in args.policy_set)
    }
    written = 0
    for job, searches in by_job.items():
        if any(s.job_status.get("returncode") != 0 for s in searches):
            continue
        entries = []
        for search in sorted(searches, key=lambda s: s.index):
            references: dict[str, object] = {}
            if "selected" in search.result:
                references["selected"] = search.result["selected"]
            # The config the arm read fastest, which its final selection (a
            # shootout in another timing regime) need not have returned.
            readings = search.best_reading()
            configs = {trial.config_id: trial.config for trial in search.trials}
            if readings:
                fastest = min(readings, key=lambda config_id: readings[config_id])
                if fastest != search.selected_id:
                    references["fastest_read"] = configs[fastest]
            for name, arm in extra_arms.items():
                path = (
                    args.run_dir
                    / "jobs"
                    / arm
                    / job
                    / f"result-{search.index:03d}.json"
                )
                if path.exists():
                    other = json.loads(path.read_text())
                    if "selected" in other:
                        references[name] = other["selected"]
            entry: dict[str, object] = {
                "kernel": search.kernel,
                "references": references,
            }
            if frozen and job not in frozen["jobs"]:
                entry["policy"] = {**frozen["all"], **overrides}
                entry["held_out"] = True
            elif policies:
                entry["policy"] = {**policies[policy.fold_of(job)], **overrides}
            elif overrides:
                entry["policy"] = overrides
            entries.append(entry)
        (out_dir / f"{job}.json").write_text(
            json.dumps({"searches": entries}, indent=1)
        )
        written += 1
    print(f"wrote {written} plans to {out_dir}")


def _job_searches(job_dir: Path) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """A finished job's searches in order: each one's space and result
    record, up to the first search without a selected config."""
    searches = []
    for ordinal in range(1000):
        space = job_dir / f"space-{ordinal:03d}.json"
        result = job_dir / f"result-{ordinal:03d}.json"
        if not space.exists() or not result.exists():
            break
        record = json.loads(result.read_text())
        if "selected" not in record:
            break
        searches.append((json.loads(space.read_text()), record))
    return searches


def compare(args: argparse.Namespace) -> None:
    """Plans of ``CompareSearch``: per target, the config each arm selected
    for each of its searches. A target needs ``--min-arms`` finished arms;
    an arm whose search at some ordinal is of another kernel than the first
    arm's (another name, or other knobs) is left out there. Arms may run
    checkouts whose default config differs: the kernel's name and its knobs
    are what their searches of one kernel share."""
    arms = dict(item.split("=", 1) for item in args.arm)
    out_dir = args.run_dir / "plans" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs_root = args.run_dir / "jobs"
    targets: set[str] = set()
    for arm in arms.values():
        if (jobs_root / arm).is_dir():
            targets.update(path.name for path in (jobs_root / arm).iterdir())
    written = 0
    for target in sorted(targets):
        if args.prefix and not target.startswith(tuple(args.prefix)):
            continue
        if (out_dir / f"{target}.json").exists():
            # A job may have run from it already.
            continue
        found: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
        for label, arm in arms.items():
            job_dir = jobs_root / arm / target
            status = job_dir / "status.json"
            if not status.exists():
                continue
            if json.loads(status.read_text()).get("returncode") != 0:
                continue
            searches = _job_searches(job_dir)
            if searches:
                found[label] = searches
        if len(found) < args.min_arms or not set(args.require) <= set(found):
            continue
        first = next(iter(found.values()))

        def signature(
            search: tuple[dict[str, Any], dict[str, Any]],
        ) -> tuple[object, ...]:
            space, result = search
            name = result.get("metrics", {}).get("kernel_name")
            return name, *(field["key"] for field in space["flat_spec"])

        entries = []
        for ordinal, search in enumerate(first):
            configs = {}
            for label, searches in found.items():
                if ordinal >= len(searches):
                    continue
                if signature(searches[ordinal]) != signature(search):
                    continue
                configs[label] = searches[ordinal][1]["selected"]
            entries.append({"kernel": str(ordinal), "configs": configs})
        (out_dir / f"{target}.json").write_text(
            json.dumps({"searches": entries, "arms": arms}, indent=1)
        )
        written += 1
    print(f"wrote {written} plans to {out_dir}")


def freeze(args: argparse.Namespace) -> None:
    """Derive the policies for one budget once, from the kernels swept so
    far: one per fold (without the fold's kernels) and one from all of them
    for kernels that are swept later, or never."""
    # Several sweep arms, and the arms whose searches they swept around,
    # give one policy: a move is scored over the kernels that have its knob,
    # whichever corpus they are from.
    sweeps = [args.policy_arm, *args.more_policy_arm]
    tuners = [args.policy_tuner_arm, *args.more_policy_tuner_arm]
    rows = [row for arm in sweeps for row in analyze.oat_moves(args.run_dir, arm)]
    tuned = dataset.load_run(args.run_dir, arms=tuners)
    jobs = sorted({policy.job_of(row["search"]) for row in rows})
    folds = {}
    for fold in range(policy.FOLDS):
        kept = [
            row for row in rows if policy.fold_of(policy.job_of(row["search"])) != fold
        ]
        others = [s for s in tuned if s.job in jobs and policy.fold_of(s.job) != fold]
        folds[fold] = policy.derive(kept, args.budget, others)
    everything = policy.derive(rows, args.budget, [s for s in tuned if s.job in jobs])
    args.out.write_text(
        json.dumps(
            {"budget": args.budget, "jobs": jobs, "folds": folds, "all": everything},
            indent=1,
        )
    )
    print(
        f"froze policies for budget {args.budget} from {len(jobs)} jobs to {args.out}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("oat")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--from-arm", default="lfbo-full")
    p.add_argument("--name", default="oat")
    p.set_defaults(fn=oat)
    p = sub.add_parser("staged")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--from-arm", default="lfbo-full")
    p.add_argument("--name", default="staged")
    p.add_argument(
        "--policy-budget",
        type=int,
        default=0,
        help="give every search the policy for this budget that policy.py "
        "derives from --policy-arm's sweeps of the other folds' kernels",
    )
    p.add_argument("--policy-arm", default="oat")
    p.add_argument("--policy-tuner-arm", default="lfbo-full")
    p.add_argument("--frozen-policies", type=Path, default=None)
    p.add_argument(
        "--policy-set",
        action="append",
        default=[],
        metavar="KEY=JSON",
        help="a policy entry every search gets on top of the derived policy",
    )
    p.add_argument(
        "--reference",
        action="append",
        default=[],
        metavar="NAME=ARM",
        help="also read each search against the config this arm selected",
    )
    p.set_defaults(fn=staged)
    p = sub.add_parser("compare")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument(
        "--arm", action="append", default=[], metavar="LABEL=ARM", required=True
    )
    p.add_argument("--min-arms", type=int, default=2)
    p.add_argument("--require", nargs="*", default=[], metavar="LABEL")
    p.add_argument("--prefix", nargs="*", default=[])
    p.set_defaults(fn=compare)
    p = sub.add_parser("freeze")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--budget", type=int, required=True)
    p.add_argument("--policy-arm", default="oat")
    p.add_argument("--policy-tuner-arm", default="lfbo-full")
    p.add_argument("--more-policy-arm", nargs="*", default=[])
    p.add_argument("--more-policy-tuner-arm", nargs="*", default=[])
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(fn=freeze)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
