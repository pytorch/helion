"""Track 4's reduction: per checkpoint and measurement, Transformers + Helion's tokens per
second against its reference engine's, paired by round (``speedup`` = Helion / reference
tokens per second = reference time / Helion time for the same work), as the median over the
clean rounds with their range.  A decode takes each engine in its faster mode (``DECODE_RULE``:
the mode of the higher median over the clean rounds; a tie is ``synced``), and its row gives
both modes of both engines.

Writes ``t4_summary.json`` (the report's plot 4), ``t4_cells.csv`` and the markdown the
report's appendix shows.  A checkpoint's rows fail (``status`` other than ``ok``) when one of
its units failed, when a Helion run computed a linear outside Helion's kernels or loaded
dense, when a timing run tuned, when the engines of the check did not run the same token ids,
when top-1 agreement with the reference engine, or of Helion's decode parts with the dense
reference (``engines.PARTS``), is below ``pins.TOP1_GATE``, or when fewer than ``MIN_ROUNDS`` rounds are clean
(a timing unit still spoiled after its attempts drops its round).
"""

from __future__ import annotations

import csv
import json
import statistics
from typing import TYPE_CHECKING
from typing import Any

from . import pins
from .campaign import plan
from .campaign import unit_path
from .engines import PARTS

if TYPE_CHECKING:
    from pathlib import Path

MIN_ROUNDS = 3
STOCK_ABSENT = "the stock Hub kernels have no build for torch 2.16"
DECODE_RULE = "Decode: each engine in its faster mode (synced per step, or its own generation loop)."
ENGINE_NAMES = {
    "helion": "Transformers + Helion",
    "llamacpp": "llama.cpp",
    "mlxlm": "mlx-lm",
}


def load(t4: Path, name: str) -> dict[str, Any]:
    """A checkpoint's unit records: ``tune``, ``reference``, ``dense``, ``check`` and ``time``
    (round -> engine -> record); a missing unit is absent."""
    settings = json.loads((t4 / "settings.json").read_text())
    rounds = settings["request"]["rounds"]
    recs: dict[str, Any] = {"time": {}}
    for u in plan([name], rounds):
        path = unit_path(t4, u)
        if not path.exists():
            continue
        rec = json.loads(path.read_text())
        if u["phase"] == "time":
            recs["time"].setdefault(u["round"], {})[u["engine"]] = rec
        else:
            recs[u["phase"]] = rec
    return recs


def helion_problem(rec: dict[str, Any] | None, phase: str) -> str | None:
    """Why a Transformers + Helion unit does not count: did not finish, a linear outside
    Helion's kernels or a dense load, or (timing) a tune."""
    if rec is None:
        return f"no {phase} run"
    result = rec.get("result")
    if rec.get("rc") != 0 or result is None:
        return f"{phase} run failed (rc {rec.get('rc')})"
    if (result.get("linears") or {}).get("problem"):
        return result["linears"]["problem"]
    calls = result.get("stand_in_calls") or {}
    if calls.get("mul_mat_vec") or calls.get("dequantize"):
        return f"linears ran outside Helion's kernels ({calls})"
    tuned = {
        **((rec.get("previous") or {}).get("tuned") or {}),
        **(result.get("tuned") or {}),
    }
    if phase == "time" and any(tuned.values()):
        n = sum(len(k) for k in tuned.values())
        return f"tuned {n} kernel shapes during timing"
    return None


def check_entry(c: pins.Checkpoint, rec: dict[str, Any] | None) -> dict[str, Any]:
    """``numbers.checks``'s entry of a checkpoint: what its check compared, over which
    positions."""
    result = (rec or {}).get("result") or {}
    n_ctx = pins.TEXT["n_ctx"]
    return {
        "panel": c.panel,
        "model": c.label,
        "engine": ENGINE_NAMES[c.reference],
        "n_ctx": n_ctx,
        "positions": result.get("positions"),
        "scored": (
            f"positions {n_ctx // 2}-{n_ctx - 2} of each of {pins.TEXT['chunks']} {n_ctx}-token "
            "chunks of WikiText-2 test (BOS first when the model adds one), as llama-perplexity "
            "scores them"
        ),
        "tokens_identical": result.get("tokens_identical"),
        "helion_vs_reference_top1": result.get("helion_vs_reference_top1"),
        "helion_vs_dense": result.get("helion_vs_dense"),
        "reference_vs_dense": result.get("reference_vs_dense"),
        # Helion decoding one token per step from 1 and from 4096 cached tokens, against
        # the dense forward over the same tokens.
        **{
            name: {
                k: result[name].get(k)
                for k in ("depth", "steps", "tokens_identical", "helion_vs_dense")
            }
            if result.get(name)
            else None
            for name in PARTS
        },
    }


def faster_mode(rounds: list[dict[str, Any]], side: str, label: str) -> str:
    """The mode of ``side``'s higher median tokens per second over the rounds (a tie, as
    llama-bench's single decode loop gives, is ``synced``)."""
    med = {
        mode: statistics.median(
            x[side][f"{label}|{mode}"]["tps_median"] for x in rounds
        )
        for mode in pins.MODES
    }
    return max(pins.MODES, key=lambda mode: (med[mode], mode == "synced"))


def reduce_checkpoint(t4: Path, name: str) -> dict[str, Any]:
    c = pins.CHECKPOINTS[name]
    recs = load(t4, name)
    problem = helion_problem(recs.get("tune"), "tune") or helion_problem(
        recs.get("check"), "check"
    )
    for phase in ("reference", "dense"):
        rec = recs.get(phase)
        if problem is None and (rec is None or rec.get("rc") != 0):
            problem = f"the {phase} run failed"
    check = check_entry(c, recs.get("check"))
    top1 = check["helion_vs_reference_top1"]
    parts = [check[name] for name in PARTS if check[name]]
    if problem is None and (
        check["tokens_identical"] is False
        or any(p["tokens_identical"] is False for p in parts)
    ):
        problem = "the check's engines ran different token ids"
    if problem is None and top1 is not None and top1 < pins.TOP1_GATE:
        problem = f"top-1 agreement {top1:.1%} < {pins.TOP1_GATE:.0%}"
    for p in parts:
        part_top1 = (p["helion_vs_dense"] or {}).get("top1")
        if problem is None and part_top1 is not None and part_top1 < pins.TOP1_GATE:
            problem = (
                f"top-1 agreement of the decode after {p['depth']} tokens with the dense "
                f"reference {part_top1:.1%} < {pins.TOP1_GATE:.0%}"
            )
    rounds = []
    for r, engines in sorted(recs["time"].items()):
        h, b = engines.get("helion"), engines.get(c.reference)
        if h is None or b is None:
            continue
        # A failure or a run outside Helion's kernels fails the rows, spoiled or not; a
        # spoiled run that completed only drops its round.
        hp = helion_problem(h, "time")
        if problem is None and hp:
            problem = f"round {r}: {hp}"
        if problem is None and (b.get("rc") != 0 or b.get("result") is None):
            problem = f"round {r}: the {ENGINE_NAMES[c.reference]} run failed (rc {b.get('rc')})"
        if hp or b.get("rc") != 0 or b.get("result") is None:
            continue
        if h.get("spoiled") or b.get("spoiled"):
            continue
        rounds.append(
            {
                "round": r,
                "helion": h["result"]["measurements"],
                "reference": b["result"]["measurements"],
            }
        )
    if problem is None and len(rounds) < MIN_ROUNDS:
        problem = f"{len(rounds)} clean rounds < {MIN_ROUNDS}"
    rows = []
    for m in pins.MEASUREMENTS:
        decode = m["phase"] == "decode"
        modes: dict[str, str | None] = {"helion": None, "reference": None}
        if decode and rounds:
            modes = {s: faster_mode(rounds, s, m["label"]) for s in modes}
        hk = f"{m['label']}|{modes['helion']}" if decode else m["label"]
        bk = f"{m['label']}|{modes['reference']}" if decode else m["label"]
        ratios = [
            x["helion"][hk]["tps_median"] / x["reference"][bk]["tps_median"]
            for x in rounds
        ]
        h_tps = [x["helion"][hk]["tps_median"] for x in rounds]
        b_tps = [x["reference"][bk]["tps_median"] for x in rounds]
        # Per token for decode (each record says how many tokens its time covers), the
        # whole prompt for prefill: ms_median / tokens is the time of the median
        # repetition per token, the report's latency.
        h_ms = [
            x["helion"][hk]["ms_median"] / (x["helion"][hk]["tokens"] if decode else 1)
            for x in rounds
        ]
        b_ms = [
            x["reference"][bk]["ms_median"]
            / (x["reference"][bk]["tokens"] if decode else 1)
            for x in rounds
        ]
        row = {
            "panel": c.panel,
            "model": c.label,
            "checkpoint": name,
            "phase": m["phase"],
            "tokens": m["tokens"],
            "depth": m["depth"],
            "label": m["label"],
            "system": "helion",
            "baseline": ENGINE_NAMES[c.reference],
            "speedup": statistics.median(ratios) if ratios else None,
            "speedup_range": [min(ratios), max(ratios)] if ratios else None,
            "rounds": len(ratios),
            "system_tps": statistics.median(h_tps) if h_tps else None,
            "baseline_tps": statistics.median(b_tps) if b_tps else None,
            "system_ms": statistics.median(h_ms) if h_ms else None,
            "baseline_ms": statistics.median(b_ms) if b_ms else None,
            "system_mode": modes["helion"],
            "baseline_mode": modes["reference"],
            "modes": {
                out_side: {
                    mode: statistics.median(
                        x[side][f"{m['label']}|{mode}"]["tps_median"] for x in rounds
                    )
                    for mode in pins.MODES
                }
                for out_side, side in (("helion", "helion"), ("baseline", "reference"))
            }
            if decode and rounds
            else None,
            "gpu_speedup": None,
            "status": problem or "ok",
        }
        rows.append(row)
    return {
        "checkpoint": name,
        "rows": rows,
        "check": check,
        "tuned_keys": tuned_count(recs.get("tune")),
        "tune_s": (recs.get("tune") or {}).get("elapsed_s"),
        "problem": problem,
    }


def tuned_count(rec: dict[str, Any] | None) -> int | None:
    result = (rec or {}).get("result") or {}
    tuned = result.get("tuned")
    return None if tuned is None else sum(len(k) for k in tuned.values())


def markdown(settings: dict[str, Any], per: list[dict[str, Any]]) -> str:
    req = settings["request"]
    n_ctx = pins.TEXT["n_ctx"]
    lines = [
        (
            "Transformers + Helion against the engine each checkpoint's format belongs to, on the "
            "same file: llama.cpp for GGUF, mlx-lm for mlx 4-bit. Batch 1, as llama-bench defines "
            "the measurements: prefill of 512 and 2048 prompt tokens into an empty cache, every "
            "engine computing the logits of the last position only; decode of 128 greedy tokens "
            "after 0 and 4096 cached tokens. Decode is measured in two modes, synced per step (as "
            "llama-bench's tg) and each engine's own generation loop (llama-bench's tg, mlx-lm's "
            "stream_generate, Transformers' generate; 128 one-token steps after an untimed fill), and "
            f"{DECODE_RULE[0].lower()}{DECODE_RULE[1:]} {req['rounds']} rounds, each engine in a "
            f"fresh process per round, the order alternating; {req['reps']} timed repetitions per "
            "measurement after one untimed one; the median over rounds of the per-round ratio, "
            "with its range. The check compares log probabilities at positions "
            f"{n_ctx // 2}-{n_ctx - 2} of {pins.TEXT['chunks']} {n_ctx}-token chunks of "
            "WikiText-2 test, the same token ids in every engine, with a dense fp32 reference "
            "(every quantized weight unpacked to float32, float32 throughout)."
        ),
        "",
        (
            f"Pins: Helion {req['helion_head']}; hub {pins.HUB['url']} at {pins.HUB['commit']}; "
            f"llama.cpp {pins.LLAMA_CPP['tag']} ({pins.LLAMA_CPP['commit'][:9]}, Metal); "
            f"transformers {pins.VERSIONS['transformers']}, kernels {pins.VERSIONS['kernels']}; "
            f"mlx-lm and MLX as Tracks 1-3. Stock Transformers is absent: {STOCK_ABSENT}."
        ),
        "",
        "| checkpoint | measurement | Helion tok/s | baseline tok/s | speedup [range] | status |",
        "|---|---|---|---|---|---|",
    ]
    for p in per:
        for row in p["rows"]:
            sp = (
                f"{row['speedup']:.3f} [{row['speedup_range'][0]:.3f}, {row['speedup_range'][1]:.3f}]"
                if row["speedup"] is not None
                else "-"
            )
            h_mode = f" ({row['system_mode']})" if row["system_mode"] else ""
            b_mode = f", {row['baseline_mode']}" if row["baseline_mode"] else ""
            lines.append(
                f"| {row['model']} | {row['label']} | {row['system_tps'] or 0:.1f}{h_mode} | "
                f"{row['baseline_tps'] or 0:.1f} ({row['baseline']}{b_mode}) | {sp} | {row['status']} |"
            )
    return "\n".join(lines) + "\n"


def reduce(t4: Path, out_dir: Path) -> dict[str, Any]:
    settings = json.loads((t4 / "settings.json").read_text())
    names = settings["request"]["checkpoints"]
    per = [reduce_checkpoint(t4, n) for n in names]
    rows = [r for p in per for r in p["rows"]]
    summary = {
        "markdown": markdown(settings, per),
        "helion_commit": settings["request"]["helion_head"],
        "stock_absent": STOCK_ABSENT,
        "decode_rule": DECODE_RULE,
        "pins": {
            "checkpoints": settings["checkpoints"],
            "llama_cpp": settings["llama_cpp"],
            "hub": settings["hub"],
            "versions": settings["versions"],
            "text": settings["text"],
        },
        "numbers": {
            "rows": rows,
            "checks": {p["checkpoint"]: p["check"] for p in per},
            "tuning": {
                p["checkpoint"]: {"keys": p["tuned_keys"], "seconds": p["tune_s"]}
                for p in per
            },
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "t4_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    with (out_dir / "t4_cells.csv").open("w", newline="") as f:
        fields = (
            [k for k in rows[0] if k not in ("speedup_range", "modes")] if rows else []
        )
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return summary


# The files ``reduce`` writes into its output directory.
OUTPUTS = ("t4_summary.json", "t4_cells.csv")
