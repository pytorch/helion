"""Offline evaluation of a config model on logged quick searches.

For each searched kernel (one per repro, the largest if a repro has several),
train on every *other* kernel (leave-one-kernel-out) and score the held-out
kernel's logged configs. Report, as slowdowns over the best logged config:

- model@1: the config the model ranks first among the logged ones;
- model@5: the best true time among the model's top 5 (time 5, keep fastest);
- first:   the first config the search timed (its lead seed / default);
- spearman: rank correlation of scores and true times.

Usage::

    python benchmarks/cute/config_model/offline_eval.py RUNS_DIR [--kind gbt|tree] \
        [--only REPRO [--save MODEL.json]]

RUNS_DIR holds ``run_point.py --log-details`` records (``*.quick.json``).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from helion._compiler.backend_registry import get_backend
from helion.autotuner.config_model.dataset import load_search
from helion.autotuner.config_model.features import FEATURES_VERSION
from helion.autotuner.config_model.model import ConfigModel


def first_timed(base: Path, run_id: str, configs: dict) -> dict | None:
    csv.field_size_limit(1 << 30)
    with base.with_suffix(".csv").open() as f:
        for row in csv.DictReader(f):
            if (
                row["run_id"] == run_id
                and row["status"] == "ok"
                and row["config_id"] in configs
            ):
                return configs[row["config_id"]]
    return None


def spearman(a: list[float], b: list[float]) -> float:
    def ranks(x: list[float]) -> list[float]:
        # Tied values share the mean of their ranks (a tree scores many
        # configs the same).
        order = sorted(range(len(x)), key=x.__getitem__)
        r = [0.0] * len(x)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
                j += 1
            for k in order[i : j + 1]:
                r[k] = (i + j) / 2
            i = j + 1
        return r

    ra, rb = ranks(a), ranks(b)
    ma, mb = statistics.fmean(ra), statistics.fmean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else 0.0


def load(runs: Path) -> dict[str, tuple]:
    kernels = {}
    for f in sorted(runs.glob("*.quick.json")):
        rec = json.loads(f.read_text())
        # recover_features.py's base, whose records carry features of this
        # Helion's version, when the search logged older ones.
        base = Path(rec["work_dir"]) / f"autotune_v{FEATURES_VERSION}"
        if not base.with_suffix(".meta.jsonl").exists():
            base = Path(rec["work_dir"]) / "autotune"
        found = load_search(base)
        if not found:
            continue
        k = max(found, key=lambda k: k.best_ms)  # the kernel that matters most
        # The configs of every record of the search (re-runs append one each).
        configs: dict[str, dict] = {}
        for line in base.with_suffix(".meta.jsonl").read_text().splitlines():
            record = json.loads(line)
            if record["run_id"] == k.run_id:
                configs.update(record.get("configs") or {})
        first = first_timed(base, k.run_id, configs)
        kernels[rec["repro"]] = (k, first)
    return kernels


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("runs")
    p.add_argument("--kind", default="gbt")
    p.add_argument("--only", default=None)
    p.add_argument(
        "--save", default=None, help="train on all but --only and save the model here"
    )
    args = p.parse_args()
    if args.save and not args.only:
        p.error("--save needs --only: it keeps the model trained on all other kernels")
    surface = get_backend("cute").config_spec_extension()
    kernels = load(Path(args.runs))
    print(
        f"{len(kernels)} kernels, {sum(len(k.samples) for k, _ in kernels.values())} timed configs"
    )
    rows: list[tuple[float, float, float, float]] = []
    for repro, (kernel, first) in sorted(kernels.items()):
        if args.only and repro != args.only:
            continue
        train = [k for r, (k, _) in kernels.items() if r != repro]
        model = ConfigModel.fit(train, kind=args.kind, surface=surface)
        if args.save:
            model.save(args.save)
        configs = [c for c, _ in kernel.samples]
        times = [ms for _, ms in kernel.samples]
        scores = list(model.score(kernel.features, configs, surface))
        order = sorted(range(len(configs)), key=scores.__getitem__)
        best = min(times)
        m1 = times[order[0]] / best
        m5 = min(times[i] for i in order[:5]) / best
        f = next((ms for c, ms in kernel.samples if c == first), float("nan")) / best
        rho = spearman(scores, times)
        rows.append((m1, m5, f, rho))
        print(
            f"{repro:32} n={len(configs):3} model@1={m1:6.2f} model@5={m5:6.2f} first={f:6.2f} rho={rho:5.2f} best={best:.4f}ms"
        )
    if len(rows) > 1:

        def g(i: int) -> float:
            return math.exp(
                statistics.fmean(math.log(r[i]) for r in rows if math.isfinite(r[i]))
            )

        print(
            f"geomean: model@1={g(0):.3f} model@5={g(1):.3f} first={g(2):.3f}  mean rho={statistics.fmean(r[3] for r in rows):.2f}"
        )


if __name__ == "__main__":
    main()
