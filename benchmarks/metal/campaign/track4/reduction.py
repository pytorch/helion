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
when the check recorded no two-path comparison or no measure of the model's definition (a run
from before them), when the reference engine's log probabilities at float32 precision
(``definition``) depart from the dense fp32 reference's by more than ``DEFINITION_GATE`` in KL or
put more than ``OUTSIDE_LIMIT`` of their probability outside the tokens both resolve (Transformers
builds another model than the engine runs), when llama.cpp's decode path differs from its
stepped run by more than
``engines.STEPPED_TOLERANCE``, when top-1 agreement with the reference engine on either path
(``engines.PATHS``), or of Helion's decode parts with the dense reference (``engines.PARTS``),
is below ``pins.TOP1_GATE``, when a linear's input in its calls of more than 16 rows in the check
was not finite or, where the operands are float16 (``engines.float16_operands``), reached
``engines.LINEAR_INPUT_LIMIT``, when a packed linear did not run through its module in the prefill
path's forward or the check recorded no linear inputs (inputs unchecked), or when fewer than
``MIN_ROUNDS`` rounds are clean (a timing unit still spoiled after its attempts drops its round).
"""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
from typing import TYPE_CHECKING
from typing import Any

from . import pins
from .campaign import PROBE_MARGIN
from .campaign import SLOTS
from .campaign import attempt_summary
from .campaign import plan
from .campaign import unit_path
from .engines import LINEAR_INPUT_LIMIT
from .engines import PARTS
from .engines import PATHS
from .engines import STEPPED_TOLERANCE

if TYPE_CHECKING:
    from pathlib import Path

# Clean rounds a checkpoint needs: each has every engine twice, in ABBA order, every unit clean.
MIN_ROUNDS = 5
# Megabytes per page of vm_stat's counters (16 KiB pages on Apple silicon).
PAGE_MB = 16384 / 1e6
STOCK_ABSENT = "the stock Hub kernels have no build for torch 2.16"
DECODE_RULE = "Decode: each engine in its faster mode (synced per step, or its own generation loop)."
# The definition gate: the reference engine's mean KL to the dense fp32 reference, nats, with
# the engine computing at float32 precision, one token per step (``definition``): llama.cpp's
# decode path (one-token kernels in float32, its float16 KV cache), mlx-lm's model cast to
# float32.  The dense reference is Transformers' definition of the model with the engine's own
# quantized weights in float32, so a larger divergence is a model Transformers builds
# differently from the engine's.  Measured on an Apple M5 Max with the five checkpoints'
# definitions matching: 4.2e-8 to 9.3e-7 (llama.cpp) and 8e-11 (mlx-lm); transformers dropping a
# GGUF file's RoPE scaling gave 1.7e-3 (Llama 3.1) and 2.9e-2 (Gemma 3).
DEFINITION_GATE = 1e-4
# The same comparison's mean probability, on either side, on tokens outside the ones both resolve
# within the 16-nat window, which its KL cannot see (``engines.compare``'s ``outside_mean``).
# With the definitions matching: 1.4e-7 to 4.6e-7 (llama.cpp's decode path, M4 Max) and 6e-9
# (mlx-lm in float32); the window's prefill-path comparisons reach 8e-6.
OUTSIDE_LIMIT = 1e-4
# What each of the check's paths runs, in every engine (the summary's ``check_paths``).
CHECK_PATHS = {
    "prefill": (
        "one forward over each window, keeping the logits of the scored positions "
        "(llama.cpp: llama-perplexity with a batch and micro-batch of one window)"
    ),
    "decode": (
        "every token of each window one per step through the KV cache (llama.cpp: "
        "llama-perplexity with one-token micro-batches)"
    ),
}
ENGINE_NAMES = {
    "helion": "Transformers + Helion",
    "llamacpp": "llama.cpp",
    "mlxlm": "mlx-lm",
}
# Differences of the window's KL estimator from the KL over every token that the notes report
# pair by pair (``estimator_note``), nats.
ESTIMATOR_TOLERANCE = 1e-8


def load(t4: Path, name: str) -> dict[str, Any]:
    """A checkpoint's unit records: ``tune``, ``reference``, ``dense``, ``check`` and ``time``
    (round -> engine -> its records in the round's order, a missing one None); a missing
    unit of the other phases is absent."""
    settings = json.loads((t4 / "settings.json").read_text())
    rounds = settings["request"]["rounds"]
    recs: dict[str, Any] = {"time": {}}
    # Timing records named as before ABBA rounds (time-r<round>-<engine>.json).
    recs["legacy"] = any(
        re.fullmatch(r"time-r\d+-[a-z]+\.json", p.name)
        for p in (t4 / name).glob("time-r*")
    )
    for u in plan([name], rounds):
        path = unit_path(t4, u)
        rec = json.loads(path.read_text()) if path.exists() else None
        if u["phase"] == "time":
            recs["time"].setdefault(u["round"], {}).setdefault(u["engine"], []).append(
                rec
            )
        elif rec is not None:
            recs[u["phase"]] = rec
    return recs


def merged(results: list[dict[str, Any]]) -> dict[str, Any]:
    """An engine's measurements in one round from its units (each a record's ``result``): per
    measurement the geometric mean of the units' medians (``tps_median``, ``ms_median``) and
    the units' own medians (``units``)."""
    out = {}
    for key, first in results[0]["measurements"].items():
        each = [r["measurements"][key] for r in results]
        out[key] = {
            "tps_median": math.prod(m["tps_median"] for m in each) ** (1 / len(each)),
            "ms_median": math.prod(m["ms_median"] for m in each) ** (1 / len(each)),
            "tokens": first["tokens"],
            "units": [m["tps_median"] for m in each],
        }
    return out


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
        "reference": c.reference,
        "engine": ENGINE_NAMES[c.reference],
        "n_ctx": n_ctx,
        "positions": result.get("positions"),
        "scored": (
            f"positions {n_ctx // 2}-{n_ctx - 2} of each of {pins.TEXT['chunks']} {n_ctx}-token "
            "chunks of WikiText-2 test (BOS first when the model adds one), as llama-perplexity "
            "scores them"
        ),
        "tokens_identical": result.get("tokens_identical"),
        # The dtype Transformers + Helion computed the checkpoint in (mlx-lm computes an mlx
        # checkpoint in the same one, the dtype its scales are stored in).
        "dtype": result.get("dtype"),
        # Per path (``CHECK_PATHS``): Helion's top-1 agreement with the engine on that path,
        # and each one's KL and top-1 agreement with the dense fp32 reference.
        "paths": {
            path: {
                k: (result.get("paths") or {}).get(path, {}).get(k)
                for k in (
                    "helion_vs_reference_top1",
                    "helion_vs_dense",
                    "reference_vs_dense",
                )
            }
            for path in PATHS
        },
        # llama.cpp's decode path against its run of one-token batches (mlx-lm: null).
        "reference_stepped": result.get("reference_stepped"),
        # mlx-lm with its model cast to float32 against the dense reference (llama.cpp: null).
        "reference_float32_vs_dense": result.get("reference_float32_vs_dense"),
        # The largest |input| of Helion's packed linears in their calls of more than 16 rows in
        # the check, the module that received it, and how many of them ran through their modules
        # on the prefill path (``engines.linear_inputs_record``).
        "linear_inputs": result.get("linear_inputs"),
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


def definition(check: dict[str, Any]) -> tuple[str, float | None, float | None]:
    """A ``check_entry``'s measure of the model's definition: what it compares, the reference
    engine's mean KL to the dense fp32 reference at float32 precision, one token per step, and
    the mean probability outside the tokens both resolve.  mlx-lm's model in float32 (two
    float32 arrays: the KL over every token); llama.cpp's decode path, whose one-token kernels
    compute in float32 (its file resolves 16 nats: the window's KL)."""
    if check["reference"] == "mlxlm":
        d = check["reference_float32_vs_dense"]
        how, key = "with its model in float32, one token per step", "kl_mean_all"
    else:
        d = check["paths"]["decode"]["reference_vs_dense"]
        how, key = "on the decode path", "kl_mean"
    return (how, d.get(key), d.get("outside_mean")) if d else (how, None, None)


def float32_pairs(check: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """A ``check_entry``'s comparisons of two full float32 arrays (Helion's, mlx-lm's, the dense
    reference's), each with its KL over the window's tokens and over every token, labelled."""
    pairs = []
    for path in PATHS:
        for key in ("helion_vs_dense", "reference_vs_dense"):
            d = check["paths"][path][key]
            if d and "kl_mean_all" in d:
                pairs.append((f"{check['model']}, {path} path, {key}", d))
    d = check.get("reference_float32_vs_dense")
    if d and "kl_mean_all" in d:
        pairs.append((f"{check['model']}, reference_float32_vs_dense", d))
    for name in PARTS:
        if (
            check.get(name)
            and (d := check[name]["helion_vs_dense"])
            and "kl_mean_all" in d
        ):
            pairs.append((f"{check['model']}, {name} decode part, helion_vs_dense", d))
    return pairs


def estimator_note(checks: list[dict[str, Any]]) -> str:
    """The notes' sentence on the KL estimator: what it sums over, and how far it lies from the
    KL over every token on the float32 comparisons (both values, pair by pair, past
    ``ESTIMATOR_TOLERANCE``)."""
    pairs = [
        (label, d)
        for c in checks
        for label, d in float32_pairs(c)
        if not d.get("invalid")
        and d["kl_mean"] is not None
        and d["kl_mean_all"] is not None
    ]
    text = (
        "Every KL is over the tokens within 16 nats of the largest log probability on both sides, "
        "each side renormalized over them, as llama-perplexity's file resolves no others"
    )
    if not pairs:
        return text + "."
    diffs = [(abs(d["kl_mean"] - d["kl_mean_all"]), label, d) for label, d in pairs]
    worst = max(diff for diff, _, _ in diffs)
    text += (
        f"; on the {len(pairs)} comparisons of two float32 distributions (Transformers + Helion, "
        f"mlx-lm, dense) its mean differs from the KL over every token by at most {worst:.1e}"
    )
    far = [
        f"{label}: {d['kl_mean']:.3e} (window) / {d['kl_mean_all']:.3e} (every token)"
        for diff, label, d in diffs
        if diff > ESTIMATOR_TOLERANCE
    ]
    return (
        text
        + (f"; past {ESTIMATOR_TOLERANCE:.0e}: " + "; ".join(far) if far else "")
        + "."
    )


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


def check_problem(
    c: pins.Checkpoint, recs: dict[str, Any], check: dict[str, Any]
) -> str | None:
    """Why a checkpoint's check does not count (None: it does): a unit of it failed or ran a
    linear outside Helion's kernels; it recorded no two-path comparison, no measure of the
    model's definition or (llama.cpp) no stepped run, as a run from before them would; the
    engines ran different tokens; the model's definition differs from the engine's; llama.cpp's
    decode path differs from its stepped run; a linear input of Helion's was not finite, came near
    float16's range where the operands are float16, went unchecked or was not recorded; or a
    top-1 agreement is below the gate."""
    problem = helion_problem(recs.get("check"), "check")
    for phase in ("reference", "dense"):
        rec = recs.get(phase)
        if problem is None and (rec is None or rec.get("rc") != 0):
            problem = f"the {phase} run failed"
    if problem:
        return problem
    measured = [
        check["paths"][path][k]
        for path in PATHS
        for k in ("helion_vs_reference_top1", "helion_vs_dense", "reference_vs_dense")
    ]
    if any(m is None for m in measured):
        return "the check recorded no comparison on both paths (a run from before them)"
    parts = [check[name] for name in PARTS]
    if any(p is None or p["helion_vs_dense"] is None for p in parts):
        return "the check recorded no decode parts"
    # Before the invalid positions: a non-finite input would make them, and the status then
    # names the module.
    inputs = check["linear_inputs"]
    if not inputs or "finite" not in inputs or "float16" not in inputs:
        return "the check recorded no linear inputs (unchecked against float16's range)"
    if not inputs["finite"]:
        return f"a linear's input was not finite ({inputs['module']}) in a call of more than 16 rows"
    if inputs["float16"] and (inputs["max"] or 0.0) >= LINEAR_INPUT_LIMIT:
        return (
            f"a linear's input reached {inputs['max']:.3g} ({inputs['module']}) in a call of more "
            f"than 16 rows, >= {LINEAR_INPUT_LIMIT:g} (float16 activations)"
        )
    if inputs["seen"] < inputs["total"]:
        return (
            f"{inputs['total'] - inputs['seen']} of {inputs['total']} packed linears did not run "
            "through their modules in the prefill path's forward (inputs unchecked)"
        )
    compared = {
        **{
            f"{key} on the {path} path": check["paths"][path][key]
            for path in PATHS
            for key in ("helion_vs_dense", "reference_vs_dense")
        },
        "reference_float32_vs_dense": check["reference_float32_vs_dense"],
        **{f"the {name} decode part": check[name]["helion_vs_dense"] for name in PARTS},
    }
    invalid = {k: d.get("invalid") for k, d in compared.items() if d}
    if any(n is None for n in invalid.values()) or any(invalid.values()):
        where = "; ".join(f"{k}: {n}" for k, n in invalid.items() if n != 0)
        return (
            "the check found positions with a NaN, an infinity or no tokens in common, or "
            f"recorded none ({where})"
        )
    if check["tokens_identical"] is False or any(
        p["tokens_identical"] is False for p in parts
    ):
        return "the check's engines ran different token ids"
    how, kl, out = definition(check)
    if kl is None or out is None:
        return "the check recorded no measure of the model's definition"
    if kl > DEFINITION_GATE or out > OUTSIDE_LIMIT:
        return (
            f"model definition differs from {ENGINE_NAMES[c.reference]} (its KL to dense fp32 "
            f"{how} {kl:.2g}, gate {DEFINITION_GATE:.0e}; probability outside the tokens both "
            f"resolve {out:.2g}, gate {OUTSIDE_LIMIT:.0e})"
        )
    stepped = check["reference_stepped"]
    if c.reference == "llamacpp":
        if not stepped or stepped.get("max_abs_diff") is None:
            return (
                "the check recorded no stepped run of llama.cpp, or one with a log "
                "probability that is not finite"
            )
        if not stepped["max_abs_diff"] <= STEPPED_TOLERANCE:
            return (
                "llama.cpp's decode path differs from its stepped run (log probabilities by "
                f"up to {stepped['max_abs_diff']:.2g} nats)"
            )
    for path in PATHS:
        top1 = check["paths"][path]["helion_vs_reference_top1"]
        if top1 < pins.TOP1_GATE:
            return (
                f"top-1 agreement on the {path} path {top1:.1%} < {pins.TOP1_GATE:.0%}"
            )
    for p in parts:
        part_top1 = p["helion_vs_dense"]["top1"]
        if part_top1 < pins.TOP1_GATE:
            return (
                f"top-1 agreement of the decode after {p['depth']} tokens with the dense "
                f"reference {part_top1:.1%} < {pins.TOP1_GATE:.0%}"
            )
    return None


def reduce_checkpoint(t4: Path, name: str) -> dict[str, Any]:
    c = pins.CHECKPOINTS[name]
    recs = load(t4, name)
    check = check_entry(c, recs.get("check"))
    failed = check_problem(c, recs, check)
    # The check's verdict, apart from the timing's (the report's precision count keeps to the
    # checkpoints whose check counts).
    check["status"] = failed or "ok"
    problem = helion_problem(recs.get("tune"), "tune") or failed
    if problem is None and recs.get("legacy"):
        problem = (
            "timing units of a run from before ABBA rounds (time-r<round>-<engine>); "
            "time it again"
        )
    rounds = []
    for r, engines in sorted(recs["time"].items()):
        hs, bs = engines.get("helion") or [], engines.get(c.reference) or []
        # A failure or a run outside Helion's kernels fails the rows, spoiled or not, even in
        # a round not yet complete; a spoiled run that completed drops its round (every unit
        # of a round must be clean: the ABBA order balances only the whole round).
        hp = next(
            (p for h in hs if h is not None and (p := helion_problem(h, "time"))), None
        )
        bad = next(
            (
                b
                for b in bs
                if b is not None and (b.get("rc") != 0 or b.get("result") is None)
            ),
            None,
        )
        if problem is None and hp:
            problem = f"round {r}: {hp}"
        if problem is None and bad is not None:
            problem = f"round {r}: the {ENGINE_NAMES[c.reference]} run failed (rc {bad.get('rc')})"
        if len(hs) < 2 or len(bs) < 2 or None in hs or None in bs:
            continue
        if hp or bad is not None or any(x.get("spoiled") for x in hs + bs):
            continue
        rounds.append(
            {
                "round": r,
                "helion": merged([h["result"] for h in hs]),
                "reference": merged([b["result"] for b in bs]),
            }
        )
    if problem is None and len(rounds) < MIN_ROUNDS:
        problem = f"{len(rounds)} clean rounds < {MIN_ROUNDS}"
    units = sorted(
        (
            {"round": r, "engine": engine, **a}
            for r, engines in recs["time"].items()
            for engine, records in engines.items()
            for rec in records
            if rec is not None
            for a in [*(rec.get("history") or []), attempt_summary(rec)]
        ),
        key=lambda u: (u["round"], u["slot"] or 0, u["attempt"] or 0),
    )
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
            # Each engine's spread: its values per clean round (the geometric mean of its two
            # units in the round), their range, and every unit's own value.
            "system_tps_range": [min(h_tps), max(h_tps)] if h_tps else None,
            "baseline_tps_range": [min(b_tps), max(b_tps)] if b_tps else None,
            "rounds_counted": [x["round"] for x in rounds],
            "system_tps_rounds": h_tps,
            "baseline_tps_rounds": b_tps,
            "system_tps_units": [x["helion"][hk]["units"] for x in rounds],
            "baseline_tps_units": [x["reference"][bk]["units"] for x in rounds],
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
        "units": units,
        "tuned_keys": tuned_count(recs.get("tune")),
        "tune_s": (recs.get("tune") or {}).get("elapsed_s"),
        "problem": problem,
    }


def tuned_count(rec: dict[str, Any] | None) -> int | None:
    result = (rec or {}).get("result") or {}
    tuned = result.get("tuned")
    return None if tuned is None else sum(len(k) for k in tuned.values())


def markdown(
    settings: dict[str, Any],
    per: list[dict[str, Any]],
    probe: dict[str, Any] | None = None,
) -> str:
    req = settings["request"]
    limits = req.get("foreign_limits")
    gate_text = (
        f"no foreign process passed {limits['proc_pct']:g} % CPU, nor all of them "
        f"{limits['total_pct']:g} %,"
        if limits
        else "no foreign process passed the gate's limits (this run recorded none),"
    )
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
            f"{DECODE_RULE[0].lower()}{DECODE_RULE[1:]} {req['rounds']} rounds, each engine twice "
            "per round in a fresh process each time, in ABBA order (the engine first alternating "
            f"between rounds); {req['reps']} timed repetitions per measurement after one untimed "
            "one; an engine's value in a round is the geometric mean of its two units; each "
            "engine's median over rounds with its range, and the median over rounds of the "
            f"per-round ratio with its range. A unit counts only if {gate_text} in a reading "
            "(every two seconds) during one of its timed repetitions, first after one, or right "
            "after the unit; one that did is run again. The check compares log probabilities "
            "at positions "
            f"{n_ctx // 2}-{n_ctx - 2} of {pins.TEXT['chunks']} {n_ctx}-token chunks of "
            "WikiText-2 test, the same token ids in every engine, on two paths in every engine: "
            f"prefill, {CHECK_PATHS['prefill']}; decode, {CHECK_PATHS['decode']}. Each is "
            "compared with the engine's on the same path and with a dense fp32 reference (one "
            "batched forward per window, every quantized weight unpacked to float32, float32 "
            "throughout); the precision comparison between engines is the prefill path's. A "
            "checkpoint fails when its engine's mean KL to dense fp32 at float32 precision, one "
            "token per step (llama.cpp's decode path; mlx-lm with its model cast to float32, "
            f"over every token), exceeds {DEFINITION_GATE:.0e} nats, or either side puts more "
            f"than {OUTSIDE_LIMIT:.0e} of its probability on tokens outside the ones both "
            "resolve: a model Transformers builds differently from the engine's."
        ),
        "",
        (
            f"Pins: Helion {req['helion_head']}; hub {settings['hub']['url']} at "
            f"{settings['hub']['commit']}; llama.cpp {settings['llama_cpp']['tag']} "
            f"({settings['llama_cpp']['commit'][:9]}, Metal); transformers "
            f"{settings['versions']['transformers']}, kernels {settings['versions']['kernels']}; "
            f"mlx-lm and MLX as Tracks 1-3. Stock Transformers is absent: {STOCK_ABSENT}."
        ),
        "",
        (
            "| checkpoint | measurement | Helion tok/s [range] | baseline tok/s [range] | "
            "speedup [range] | status |"
        ),
        "|---|---|---|---|---|---|",
    ]

    def spread(median: float | None, rng: list[float] | None, digits: int = 1) -> str:
        if median is None or not rng:
            return "-"
        return f"{median:.{digits}f} [{rng[0]:.{digits}f}, {rng[1]:.{digits}f}]"

    for p in per:
        for row in p["rows"]:
            h_mode = f" ({row['system_mode']})" if row["system_mode"] else ""
            b_mode = f", {row['baseline_mode']}" if row["baseline_mode"] else ""
            lines.append(
                f"| {row['model']} | {row['label']} | "
                f"{spread(row['system_tps'], row['system_tps_range'])}{h_mode} | "
                f"{spread(row['baseline_tps'], row['baseline_tps_range'])} "
                f"({row['baseline']}{b_mode}) | "
                f"{spread(row['speedup'], row['speedup_range'], 3)} | {row['status']} |"
            )
    rounds = sorted({n for p in per for r in p["rows"] for n in r["rounds_counted"]})
    if rounds:
        lines += [
            "",
            (
                "Each engine's tokens per second in every clean round (the geometric mean of its "
                "two units), in the mode the row takes:"
            ),
            "",
            "| checkpoint | measurement | engine | "
            + " | ".join(f"round {n}" for n in rounds)
            + " |",
            "|---|---|---|" + "---|" * len(rounds),
        ]
        for p in per:
            for row in p["rows"]:
                for engine, key in (
                    ("Transformers + Helion", "system_tps_rounds"),
                    (row["baseline"], "baseline_tps_rounds"),
                ):
                    by_round = dict(zip(row["rounds_counted"], row[key], strict=True))
                    values = [
                        f"{by_round[n]:.1f}" if n in by_round else "-" for n in rounds
                    ]
                    lines.append(
                        f"| {row['model']} | {row['label']} | {engine} | "
                        + " | ".join(values)
                        + " |"
                    )
    units = [unit_line(p["check"]["model"], u) for p in per for u in p["units"]]
    if units:
        lines += [
            "",
            (
                "Every timing unit and attempt in the order they ran, with what the monitor saw: "
                "whether it was clean (finished, not spoiled; a round counts only with its four "
                "units clean); the prefill measurements' tokens per second and, during their "
                "timed repetitions, the GPU's mean performance state over their first second and "
                "over all of them (P1-P15, P15 the fastest), mean power, seconds under a thermal "
                "cap and the seconds the GPU idled before the measurement (its cooldown); the "
                "largest foreign CPU use during "
                "the unit (the top process, and all of them); the megabytes paged in and swapped "
                "out from the first prefill repetition to the last; the thermal state at its "
                "start and end; the unit before it and the seconds from its end to this unit's "
                "start; and the GPU's time off and active, and its mean power, between the "
                "previous unit and its start (in the same driver process)."
                + (
                    f" The run's probe read P{probe['pstate_first_s']:.2f} on a cooled GPU; once "
                    "it was kept, a unit with a prefill measurement starting more than "
                    f"{PROBE_MARGIN:g} below it is spoiled."
                    if probe and probe.get("pstate_first_s") is not None
                    else ""
                )
            ),
            "",
            (
                "| checkpoint | unit | attempt | clean | "
                "pp512 tok/s (P-state first s / all, W, capped s, idle s) | "
                "pp2048 tok/s (P-state first s / all, W, capped s, idle s) | "
                "foreign max: process, total | "
                "paged in / swapped out MB | thermal | after (gap s) | "
                "GPU before: off / active s, W |"
            ),
            "|---|---|---|---|---|---|---|---|---|---|---|",
            *units,
        ]

    def nats(x: float | None) -> str:
        return "–" if x is None else f"{x:.2g}"

    def share(x: float | None) -> str:
        return "–" if x is None else f"{x:.1%}"

    steps = [
        f"| {p['check']['model']} | {stepped['positions']} | "
        f"{nats(stepped['max_abs_diff'])} | {share(stepped['top1'])} |"
        for p in per
        if (stepped := p["check"]["reference_stepped"])
    ]
    if steps:
        lines += [
            "",
            (
                "llama.cpp's decode path (one-token micro-batches) against its run of "
                "one-token batches over the first window:"
            ),
            "",
            (
                "| checkpoint | positions | largest difference of log probabilities (nats) "
                "| top-1 agreement |"
            ),
            "|---|---|---|---|",
            *steps,
        ]

    def kl(x: float | None) -> str:
        return "–" if x is None else f"{x:.1e}"

    parts = [
        f"| {p['check']['model']} | {part['steps']} after {part['depth']} | "
        f"{kl(h['kl_mean'])} / {kl(h['kl_max'])} | {h['top1']:.1%} |"
        for p in per
        for name in PARTS
        if (part := p["check"][name]) and (h := part["helion_vs_dense"])
    ]
    if parts:
        lines += [
            "",
            (
                "Transformers + Helion decoding one token per step after an untimed fill, as "
                "the timing does, against the dense fp32 reference's forward over the same "
                "tokens:"
            ),
            "",
            "| checkpoint | tokens decoded after cached tokens | KL mean / max | top-1 agreement |",
            "|---|---|---|---|",
            *parts,
        ]
    return "\n".join(lines) + "\n"


def mlx_note(checks: list[dict[str, Any]]) -> str:
    """The notes' sentence on the mlx side: mlx-lm in float32 checks the definition only, and
    the accuracy rows compare both engines in the dtype the checkpoint's scales are stored in,
    bfloat16 ones named with their values."""
    mlx = [c for c in checks if c["engine"] == ENGINE_NAMES["mlxlm"] and c.get("dtype")]
    dtype = {c["model"]: str(c["dtype"]).removeprefix("torch.") for c in mlx}
    text = (
        "mlx-lm with its model cast to float32 is a definition check only, neither timed nor an "
        "accuracy row: the rows compare each engine in the dtype it computes the checkpoint in, "
        "for an mlx 4-bit checkpoint the dtype its scales are stored in"
    )
    if dtype:
        text += " (" + "; ".join(f"{m}: {d}" for m, d in dtype.items()) + ")"
    for c in mlx:
        p = c["paths"]["prefill"]
        h, r = (
            (p["helion_vs_dense"] or {}).get("kl_mean"),
            (p["reference_vs_dense"] or {}).get("kl_mean"),
        )
        if dtype[c["model"]] == "bfloat16" and h is not None and r is not None:
            text += (
                f". Both engines compute {c['model']} in bfloat16 (7 stored mantissa bits to "
                "float16's "
                f"10), so both sit further from dense fp32 there: prefill-path KL {h:.1e} "
                f"(Transformers + Helion) and {r:.1e} (mlx-lm)"
            )
    return text + "."


def unit_label(u: dict[str, Any]) -> str:
    """A unit as the appendix names it: "r2b Transformers + Helion" for a timing unit, "check
    Transformers + Helion" for another, "dense" for the dense reference."""
    engine = ENGINE_NAMES.get(u.get("engine", ""), u.get("engine", "?"))
    phase = u.get("phase", "time")
    if phase == "dense":
        return "dense"
    if phase != "time":
        return f"{phase} {engine}"
    slot = u.get("slot")
    return f"r{u.get('round')}{SLOTS[slot] if slot is not None else '?'} {engine}"


def unit_line(model: str, u: dict[str, Any]) -> str:
    """A timing unit's attempt as a row of the appendix's table of units."""
    diag = u.get("diagnostics") or {}
    name = unit_label({**u, "phase": "time"})

    def num(x: float | None, digits: int) -> str:
        return "-" if x is None else f"{x:.{digits}f}"

    def cell(label: str) -> str:
        tps = (u.get("tps") or {}).get(label)
        d = (diag.get("measurements") or {}).get(label) or {}
        idle = (d.get("cooldown") or {}).get("idle_s")
        return (
            "-"
            if tps is None
            else f"{tps:.1f} ({num(d.get('start_pstate'), 1)} / "
            f"{num(d.get('gpu_mean_pstate'), 2)}, {num(d.get('gpu_power_w'), 1)}, "
            f"{num(d.get('gpu_capped_s'), 1)}, {num(idle, 0)})"
        )

    top = diag.get("foreign_max_proc")
    total = diag.get("foreign_max_total")
    foreign = (
        "-"
        if top is None
        else f"{top[2].rsplit('/', 1)[-1]} {top[0]:.0f} %, {total or 0:.0f} %"
    )
    before = diag.get("gpu_before")
    gpu = (
        "-"
        if not before
        else f"{before['off_s']:.0f} / {before['active_s']:.0f}, "
        f"{num(before.get('power_w'), 1)}"
    )
    prev = diag.get("previous_unit")
    after = (
        "-"
        if prev is None
        else f"{unit_label(prev)}{' (interrupted)' if prev.get('interrupted') else ''} "
        f"({num(diag.get('gap_s'), 0)})"
    )
    vm = diag.get("prefill_vm") or {}
    memory = (
        f"{num(vm['pageins'] * PAGE_MB if 'pageins' in vm else None, 0)} / "
        f"{num(vm['swapouts'] * PAGE_MB if 'swapouts' in vm else None, 0)}"
    )
    clean = "no" if u.get("spoiled") or u.get("rc") != 0 else "yes"
    thermal = f"{diag.get('thermal_start', '-')} -> {diag.get('thermal_end', '-')}"
    return (
        f"| {model} | {name} | {u.get('attempt')} | {clean} | {cell('pp512')} | "
        f"{cell('pp2048')} | {foreign} | {memory} | {thermal} | {after} | {gpu} |"
    )


def check_notes(checks: list[dict[str, Any]], settings: dict[str, Any]) -> list[str]:
    """What the check's numbers rest on, for the report beside its table: the definition gate,
    the KL estimator, and which precision each path's numbers show."""
    chip = settings.get("chip") or ""
    float16 = settings["hub"].get("gguf_float16_activations")
    hub_gguf = (
        ""
        if float16 is None or not any(c["reference"] == "llamacpp" for c in checks)
        else ": GGUF linears take float16 activations past 16 rows"
        if float16
        else ": GGUF linears take float32 operands"
    )
    m5 = (
        "pass activations to matmul2d as float with relaxed precision, which the hardware "
        "truncates to a 10-bit mantissa (round toward zero, float32's exponent range; a probe of "
        "that kernel shape on an M5 Max matched such a reference to 1e-6 relative)"
    )
    llama = (
        f"llama.cpp's matrix kernels {m5}"
        if "M5" in chip
        else "llama.cpp's matrix kernels stage activations as half"
        if chip
        else f"llama.cpp's matrix kernels stage activations as half on M1-M4 and on the M5 {m5}"
    )
    values = [
        f"{c['model']} ({c['engine']}, {how}) {kl:.1e}"
        for c in checks
        for how, kl, _ in [definition(c)]
        if kl is not None
    ]
    return [
        (
            "A checkpoint fails when its engine's mean KL to dense fp32 at float32 precision, one "
            f"token per step, exceeds {DEFINITION_GATE:.0e} nats, or either side puts more than "
            f"{OUTSIDE_LIMIT:.0e} of its probability on tokens outside the ones both resolve: "
            "llama.cpp's decode path (its one-token kernels compute in float32, with a float16 KV "
            "cache) and mlx-lm with its model cast to float32, so a larger divergence is a model "
            "Transformers builds differently from the engine's"
            + (": " + "; ".join(values) if values else "")
            + "."
        ),
        estimator_note(checks),
        mlx_note(checks),
        (
            "The prefill path's precision is each engine's on the GPU it ran on"
            + (f" ({chip})" if chip else "")
            + (
                f": {llama}"
                if any(c["reference"] == "llamacpp" for c in checks)
                else ""
            )
            + "; Transformers + Helion's is the default of the pinned hub "
            f"({settings['hub']['commit'][:9]}{hub_gguf})."
        ),
    ]


def reduce(t4: Path, out_dir: Path) -> dict[str, Any]:
    settings = json.loads((t4 / "settings.json").read_text())
    names = settings["request"]["checkpoints"]
    per = [reduce_checkpoint(t4, n) for n in names]
    probe_path = t4 / "gpu_probe.json"
    probe = json.loads(probe_path.read_text()) if probe_path.exists() else None
    rows = [r for p in per for r in p["rows"]]
    summary = {
        "markdown": markdown(settings, per, probe),
        "helion_commit": settings["request"]["helion_head"],
        "stock_absent": STOCK_ABSENT,
        "decode_rule": DECODE_RULE,
        "check_paths": CHECK_PATHS,
        "definition_gate": DEFINITION_GATE,
        "check_notes": check_notes([p["check"] for p in per], settings),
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
            # Every timing unit's attempts with their diagnostics (spoiled ones included).
            "units": {p["checkpoint"]: p["units"] for p in per},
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
