"""Deterministic train/val/test split of better-benchmark.

The unit is the (repro, shape) point (4,977 at better-benchmark b26e76a42), but
every shape of a repro lands in the same split (no shape leakage). Groups by
reduction count into tiers: pointwise, 1-, 2-, 3+-reduction. Within each
tier, repros are taken in the order of a hash of their id and each goes to the
split furthest below its target share of the tier's points (68 / 17 / 15%,
~ 3390 / 866 / 721 of 4977), so big many-shape repros cannot skew a tier.

Writes split.json: {"commit": ..., "repros": {repro_id: {"split", "tier", "n_shapes"}}}.
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any

BB = Path(
    os.environ.get(
        "BETTER_BENCHMARK_ROOT",
        Path(__file__).resolve().parents[4] / "better-benchmark",
    )
)


def tier(meta: dict) -> str:
    n = len(meta.get("reduction_types") or [])
    return "pointwise" if n == 0 else f"{min(n, 3)}-reduction"


TARGETS = {"train": 0.68, "val": 0.17, "test": 0.15}


def assign(repros: dict[str, dict[str, Any]]) -> None:
    by_tier = collections.defaultdict(list)
    for rid, r in repros.items():
        by_tier[r["tier"]].append(rid)
    for rids in by_tier.values():
        rids.sort(key=lambda rid: hashlib.sha256(rid.encode()).hexdigest())
        got = dict.fromkeys(TARGETS, 0)
        for rid in rids:
            total = sum(got.values()) + repros[rid]["n_shapes"]
            s = min(
                TARGETS,
                key=lambda s: (got[s] + repros[rid]["n_shapes"]) / total - TARGETS[s],
            )
            repros[rid]["split"] = s
            got[s] += repros[rid]["n_shapes"]


def main() -> None:
    repros: dict[str, dict[str, Any]] = {}
    for d in sorted((BB / "repros" / "canonical").iterdir()):
        if not (d / "meta.json").exists():
            continue
        meta = json.loads((d / "meta.json").read_text())
        shapes = json.loads((d / "shapes.json").read_text())["points"]
        repros[d.name] = {"split": None, "tier": tier(meta), "n_shapes": len(shapes)}
    assign(repros)
    commit = subprocess.check_output(
        ["git", "-C", str(BB), "rev-parse", "HEAD"], text=True
    ).strip()
    out = Path(__file__).with_name("split.json")
    out.write_text(json.dumps({"commit": commit, "repros": repros}, indent=0))
    points = collections.Counter()
    for r in repros.values():
        points[(r["tier"], r["split"])] += r["n_shapes"]
    for t in ("1-reduction", "2-reduction", "3-reduction", "pointwise"):
        print(t, {s: points[(t, s)] for s in ("train", "val", "test")})
    print(
        "total",
        {
            s: sum(v for (t, ss), v in points.items() if ss == s)
            for s in ("train", "val", "test")
        },
    )


if __name__ == "__main__":
    main()
