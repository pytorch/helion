"""Summarize a Track 3 campaign without inventing data or hiding failures.

``write_summary(out)`` writes ``summary.json`` (counts and geometric means),
``rows.jsonl`` (every point with its primary and rescue records and the
selected pair) and ``matrix.csv`` (one row per point) into the campaign
directory.  A pair's ``speedup`` is stock's wall time per call over the
Helion arm's; ``gpu_speedup`` the same of their GPU time per call, when
both arms have one.  A point's pair: stock's time against the "tuned" arm when both
pass the gate, else against the untuned "helion" arm when both pass, else
the first timed Helion arm (timing only); never the faster of two Helion
measurements chosen after seeing the results.  The selected pair is the
qualified primary, else the qualified rescue (both arms at the rescue's
matched options), else whichever pair was timed.
"""

from __future__ import annotations

from collections import Counter
import contextlib
import csv
import json
import math
from typing import TYPE_CHECKING
from typing import Any
from typing import Iterable

if TYPE_CHECKING:
    from pathlib import Path


def family(gid: str) -> str:
    """The graph's family, by the reductions its id names."""
    if gid.startswith("pointwise"):
        return "pointwise"
    if "amax" in gid:
        return "row max / exp-sum (softmax, cross-entropy)"
    if gid.startswith(("var", "mean_var", "mean_mean")):
        return "mean / variance statistics (norms)"
    return "sums and means (gradients, pooling)"


def band(gib: float) -> str:
    """The size band of a graph streaming ``gib`` GiB."""
    mib = gib * 1024
    if mib < 32:
        return "< 32 MiB"
    if mib < 1024:
        return "32 MiB - 1 GiB"
    return ">= 1 GiB"


def journal(path: Path) -> list[dict[str, Any]]:
    """The records of a JSON-lines file (none if it does not exist); a last
    line a stop cut short is left out."""
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    rows = [json.loads(line) for line in lines[:-1]]
    if lines:
        with contextlib.suppress(json.JSONDecodeError):
            rows.append(json.loads(lines[-1]))
    return rows


def valid_us(x: object) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x) and x > 0


def pick_pair(rec: dict[str, Any]) -> dict[str, Any] | None:
    stock = rec.get("stock", {})
    if not valid_us(stock.get("us")):
        return None
    cands = [(a, rec.get(a, {})) for a in ("tuned", "helion")]
    cands = [(a, v) for a, v in cands if valid_us(v.get("us"))]
    if not cands:
        return None
    a, v = next(
        ((a, v) for a, v in cands if stock.get("status") == v.get("status") == "ok"),
        cands[0],
    )
    gpu = (
        {
            "stock_gpu_us": stock["gpu_us"],
            "helion_gpu_us": v["gpu_us"],
            "gpu_speedup": stock["gpu_us"] / v["gpu_us"],
        }
        if valid_us(stock.get("gpu_us")) and valid_us(v.get("gpu_us"))
        else {}
    )
    return {
        "arm": a,
        "stock_us": stock["us"],
        "helion_us": v["us"],
        "speedup": stock["us"] / v["us"],
        **gpu,
        "qualified": stock.get("status") == v.get("status") == "ok",
        "stock_status": stock.get("status"),
        "helion_status": v.get("status"),
        "stock_gate": stock.get("gate"),
        "helion_gate": v.get("gate"),
    }


def stats(groups: Iterable[dict[str, Any]]) -> dict[str, Any]:
    groups = list(groups)
    ratios = [x["speedup"] for x in groups]
    return {
        "pairs": len(ratios),
        "wins": sum(r > 1 for r in ratios),
        "geomean_speedup": math.exp(sum(map(math.log, ratios)) / len(ratios))
        if ratios
        else None,
        "arms": dict(Counter(x["arm"] for x in groups)),
        "sources": dict(Counter(x["source"] for x in groups)),
    }


def classify(
    rec: dict[str, Any], event: dict[str, Any], pair: dict[str, Any] | None
) -> str:
    if pair:
        return "qualified-pair" if pair["qualified"] else "timing-only-pair"
    e = event.get("action", "not-started")
    if e in (
        "not-started",
        "not-run",
        "memory-stopped",
        "disk-stopped",
        "timed-out",
        "budget-stopped",
        "process-error",
    ):
        return e
    arms = [rec.get(a, {}) for a in ("input", "stock", "helion", "tuned", "timing")]
    if any(x.get("status") == "memory-stopped" for x in arms):
        return "memory-stopped"
    if any("out of memory" in str(x.get("error", "")).lower() for x in arms):
        return "oom"
    if any(x.get("status") == "compile-error" for x in arms):
        return "compile-error"
    if any(x.get("status") == "numerics-error" for x in arms):
        return "numerics-error-no-pair"
    return "no-pair"


def summarize(root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = json.loads((root / "manifest.json").read_text())
    settings = json.loads((root / "settings.json").read_text())
    events = journal(root / "events.jsonl")
    last = {(e["id"], e["tag"]): e for e in events}
    assert len(manifest) == len({(x["id"], x["shape"]) for x in manifest}) == 51
    result: list[dict[str, Any]] = []
    for p in manifest:
        i, s = p["id"], p["shape"]
        rows: dict[str, dict[str, Any]] = {}
        pairs: dict[str, dict[str, Any]] = {}
        for tag in ("primary", "rescue"):
            e = last.get((i, tag), {})
            raw = journal(root / "cases" / f"{i}.{tag}" / "raw.jsonl")
            assert len(raw) <= 1 and all(r["id"] == i and r["shape"] == s for r in raw)
            if not raw and not e:
                continue
            rec = raw[0] if raw else {}
            row = rows[tag] = {
                "event": e,
                "raw": rec,
                "classification": classify(rec, e, pick_pair(rec)),
            }
            pair = pick_pair(rec)
            if pair:
                pairs[tag] = {
                    **pair,
                    "source": tag,
                    "protocol": e.get("protocol"),
                    "shared_overrides": rec.get("shared_overrides", {}),
                }
                row["pair"] = pairs[tag]
        selected = next(
            (
                pairs[t]
                for t in ("primary", "rescue")
                if t in pairs and pairs[t]["qualified"]
            ),
            pairs.get("primary", pairs.get("rescue")),
        )
        result.append(
            {
                **p,
                "primary": rows.get("primary", {}),
                "rescue": rows.get("rescue", {}),
                "selected": selected,
            }
        )
    selected_pairs = [r["selected"] for r in result if r["selected"]]
    primary_pairs = [r["primary"]["pair"] for r in result if "pair" in r["primary"]]
    summary = {
        "settings": settings,
        "pinned_cases": len(result),
        "primary_begun": len(
            {
                e["id"]
                for e in events
                if e["tag"] == "primary" and e["action"] == "start"
            }
        ),
        "primary_raw": sum(bool(r["primary"].get("raw")) for r in result),
        "primary_classifications": dict(
            Counter(r["primary"].get("classification", "not-started") for r in result)
        ),
        "primary_timed": stats(primary_pairs),
        "primary_qualified": stats(x for x in primary_pairs if x["qualified"]),
        "selected_timed": stats(selected_pairs),
        "selected_qualified": stats(x for x in selected_pairs if x["qualified"]),
        "no_timing_pair": [r["id"] for r in result if not r["selected"]],
        "timing_only": [
            r["id"] for r in result if r["selected"] and not r["selected"]["qualified"]
        ],
        "elapsed_case_seconds": sum(e.get("elapsed_s", 0) for e in events),
        "aggregate_is_all51": len(selected_pairs) == 51,
        "numerical_aggregate_is_all51": sum(x["qualified"] for x in selected_pairs)
        == 51,
    }
    return summary, result


MATRIX_FIELDS = [
    "id",
    "shape",
    "stream_gib",
    "primary_classification",
    "primary_status",
    "stock_status",
    "default_status",
    "tuned_status",
    "stock_gate",
    "helion_gate",
    "selected_source",
    "selected_arm",
    "qualified",
    "stock_us",
    "helion_us",
    "speedup",
    "selected_overrides",
    "stock_gpu_us",
    "helion_gpu_us",
    "gpu_speedup",
]


def write_summary(root: Path) -> dict[str, Any]:
    summary, result = summarize(root)
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (root / "rows.jsonl").write_text("".join(json.dumps(x) + "\n" for x in result))
    with (root / "matrix.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MATRIX_FIELDS)
        w.writeheader()
        for r in result:
            raw = r["primary"].get("raw", {})
            s = r["selected"] or {}
            row = {
                k: s.get(k)
                for k in (
                    "stock_gate",
                    "helion_gate",
                    "qualified",
                    "stock_us",
                    "helion_us",
                    "speedup",
                    "stock_gpu_us",
                    "helion_gpu_us",
                    "gpu_speedup",
                )
            }
            row.update(
                id=r["id"],
                shape=r["shape"],
                stream_gib=r["stream_bytes"] / 2**30,
                primary_classification=r["primary"].get(
                    "classification", "not-started"
                ),
                primary_status=r["primary"].get("event", {}).get("action"),
                stock_status=raw.get("stock", {}).get("status"),
                default_status=raw.get("helion", {}).get("status"),
                tuned_status=raw.get("tuned", {}).get("status"),
                selected_source=s.get("source"),
                selected_arm=s.get("arm"),
                selected_overrides=json.dumps(
                    s.get("shared_overrides", {}), sort_keys=True
                )
                if s
                else None,
            )
            w.writerow(row)
    return summary
