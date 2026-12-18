"""Track 4's reduction: per checkpoint and measurement, Transformers + Helion's and the reference
engine's tokens per second against stock Transformers', paired by round (``speedup`` = system /
stock tokens per second = stock time / system time for the same work), as the median over the
clean rounds with their range, and Transformers + Helion's over the reference engine's (the
appendix's table).  A decode takes each engine in its faster mode (``DECODE_RULE``: the mode of
the higher median over the clean rounds; a tie is ``synced``), and its rows give both modes.

Writes ``t4_summary.json`` (the report's plot 4), ``t4_cells.csv`` and the markdown the
report's appendix shows.  A checkpoint's rows fail (``status`` other than ``ok``) until its
check has run, when one of its units failed, when a Helion run computed a linear outside
Helion's kernels or loaded dense, when a timing run tuned or a linear's input in its untimed
prefill reached the limit below, when stock Transformers ran other kernels than the pinned
ones, when the engines of the check did not run the same token ids,
when the check recorded no two-path comparison or no measure of the model's definition (a run
from before them), when the reference engine's log probabilities at float32 precision
(``definition``) depart from the dense fp32 reference's by more than ``DEFINITION_GATE`` in KL or
put more than ``OUTSIDE_LIMIT`` of their probability outside the tokens both resolve (Transformers
builds another model than the engine runs), when llama.cpp's decode path differs from its
stepped run by more than
``engines.STEPPED_TOLERANCE``, when top-1 agreement with the reference engine on either path
(``engines.PATHS``), or of Helion's parts with the dense reference (``engines.PARTS``),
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
import operator
import os
from pathlib import Path
import re
import statistics
import subprocess
from typing import Any

from . import monitor
from . import pins
from .campaign import CACHE_INVENTORY
from .campaign import FULL_CLOCK_MARGIN
from .campaign import PROBE_MARGIN
from .campaign import SLOTS
from .campaign import attempt_summary
from .campaign import engines_of
from .campaign import merge_keys
from .campaign import plan
from .campaign import unit_path
from .engines import LINEAR_INPUT_LIMIT
from .engines import PARTS
from .engines import PATHS
from .engines import STEPPED_TOLERANCE
from .engines import key as result_key

# Clean rounds a checkpoint needs: each has every engine once, in an order that rotates between
# rounds, every unit clean.
MIN_ROUNDS = 3
# Prefill is taken at each unit's first timed repetition (``unit_value``): a cooldown, the
# untimed repetition, then the timed one, the same position for every engine.  The repetitions
# after it run back to back on a GPU the forwards before them heat, a slow engine's 2-4 s
# forwards into the thermal cap, which their median would count against the slower engine.
FIRST_REP = frozenset(m["label"] for m in pins.MEASUREMENTS if m["phase"] == "prefill")
# The phases of a checkpoint's correctness check, whose records judge its rows.
CHECK_PHASES = ("reference", "dense", "check")
# A first prefill repetition the appendix lists as capped: at least this share of its seconds
# under a thermal cap (median over the counted rounds; ``first_rep_capped``).
CAPPED_SHARE = 0.05
# A re-timed prefill whose prompt's first second averages more than this many P-states below
# the same engine's warm first repetition on the same checkpoint (its own first second, or the
# first second of its timed repetitions where the unit recorded no repetition's own) is named
# in the appendix (``cold_prefill_starts``).
COLD_START_MARGIN = 0.15
# Megabytes per page of vm_stat's counters (16 KiB pages on Apple silicon).
PAGE_MB = 16384 / 1e6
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
    "stock": "stock Transformers",
    "llamacpp": "llama.cpp",
    "mlxlm": "mlx-lm",
}
# A unit whose largest foreign process passed this share of a core counts as one with high foreign
# CPU in ``foreign_effect``: the default of the campaign's per-process limit
# (METAL_CAMPAIGN_FOREIGN_PROC_PCT, protocol.PROTOCOL["foreign_proc_pct"]), which a run may
# raise.  A literal: importing ``protocol`` here would load torch into every Track 4 process.
HIGH_FOREIGN_PCT = 80.0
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
    # Timing records of a run from before these rounds: named as before ABBA rounds
    # (time-r<round>-<engine>.json), or of ABBA rounds against the engine alone (settings without
    # stock kernels), whose units the plan's names would partly match.
    recs["legacy"] = "stock_kernels" not in settings or any(
        re.fullmatch(r"time-r\d+-[a-z]+\.json", p.name)
        for p in (t4 / name).glob("time-r*")
    )
    for u in plan([name], rounds):
        if recs["legacy"] and u["phase"] == "time":
            continue  # its units are not this plan's, whatever their names
        path = unit_path(t4, u)
        rec = json.loads(path.read_text()) if path.exists() else None
        if u["phase"] == "time":
            if u["engine"] == "helion":
                logged_tunes(rec, path.with_suffix(".log"))
            recs["time"].setdefault(u["round"], {}).setdefault(u["engine"], []).append(
                rec
            )
        elif rec is not None:
            recs[u["phase"]] = rec
    return recs


# The hub's log line of each runtime autotune it starts (``HELION_HUB_LOG``, which the
# engines run with): "autotuned <kernel> at ..." or "autotune of <kernel> (<key>) failed: ...".
HUB_TUNE_LINE = re.compile(r"^\[helion-hub\] autotune(d| of) (\S+)", re.MULTILINE)


def logged_tunes(rec: dict[str, Any] | None, log: Path) -> None:
    """Gives a Transformers + Helion timing record from before ``tune_calls`` the autotunes
    its log shows, or None when it has no log to read them from."""
    result = (rec or {}).get("result")
    if result is None or "tune_calls" in result:
        return
    result["tune_calls"] = (
        [
            {"kernel": kernel, "failed": form == " of"}
            for form, kernel in HUB_TUNE_LINE.findall(log.read_text())
        ]
        if log.exists()
        else None
    )


def unit_value(m: dict[str, Any], key: str) -> tuple[float, float]:
    """A unit's tokens per second and milliseconds for one measurement (decode's over all of its
    tokens): prefill's first timed repetition (``FIRST_REP``), else the median repetition."""
    if key in FIRST_REP:
        s = m["seconds"][0]
        return m["tokens"] / s, 1e3 * s
    return m["tps_median"], m["ms_median"]


def merged(results: list[dict[str, Any]]) -> dict[str, Any]:
    """An engine's measurements in one round from its units (each a record's ``result``): per
    measurement the geometric mean of the units' values (``unit_value``: ``tps``, ``ms``) and
    the units' own tokens per second (``units``)."""
    out = {}
    for key, first in results[0]["measurements"].items():
        each = [r["measurements"][key] for r in results]
        values = [unit_value(m, key) for m in each]
        out[key] = {
            "tps": math.prod(v[0] for v in values) ** (1 / len(values)),
            "ms": math.prod(v[1] for v in values) ** (1 / len(values)),
            "tokens": first["tokens"],
            "units": [v[0] for v in values],
            # Every unit's timed decodes' first greedy tokens (None from runs before they
            # were kept).
            "token_ids": [ids for m in each for ids in m["token_ids"]]
            if all(m.get("token_ids") for m in each)
            else None,
        }
    return out


def helion_problem(rec: dict[str, Any] | None, phase: str) -> str | None:
    """Why a Transformers + Helion unit does not count: did not finish, a linear outside
    Helion's kernels or a dense load, or (timing) a tune: a key it added to the hub cache, or
    an autotune it started, whose search may have failed without one."""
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
    tuned = merge_keys(
        (rec.get("previous") or {}).get("tuned") or {},
        result.get("tuned") or {},
        rec.get("cache_added") or {},
    )
    if phase == "time" and tuned:
        n = sum(len(k) for k in tuned.values())
        return f"tuned {n} kernel shapes during timing"
    # A search that raised wrote no key, but ran (``engines.count_tunes``; ``load`` reads a
    # record from before them from its log).
    tunes = result.get("tune_calls", []) if phase == "time" else []
    if tunes is None:
        return "no record of the hub's autotunes during timing (no log)"
    if tunes:
        failed = sum(1 for t in tunes if t.get("failed"))
        return f"started {len(tunes)} autotunes during timing ({failed} failed)"
    inputs = result.get("linear_inputs") if phase == "time" else None
    if inputs is not None and not inputs["finite"]:
        return "a linear's input was not finite in the untimed prefill"
    if (
        inputs is not None
        and inputs["float16"]
        and inputs["max"] is not None
        and inputs["max"] >= inputs["limit"]
    ):
        return (
            f"a linear's input reached {inputs['max']:.3g} in the untimed prefill "
            f"({inputs['module']}; float16 operands, limit {inputs['limit']:.0e})"
        )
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
                for k in (
                    "depth",
                    "steps",
                    "sizes",
                    "tokens_identical",
                    "helion_vs_dense",
                )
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
            pairs.append((f"{check['model']}, {name} part, helion_vs_dense", d))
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
        mode: statistics.median(x[side][f"{label}|{mode}"]["tps"] for x in rounds)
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
        return "the check recorded no parts (a run from before its verify part)"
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
        **{f"the {name} part": check[name]["helion_vs_dense"] for name in PARTS},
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
                f"top-1 agreement of the {part_label(p)} part with the dense reference "
                f"{part_top1:.1%} < {pins.TOP1_GATE:.0%}"
            )
    return None


def engine_problem(rec: dict[str, Any] | None, engine: str) -> str | None:
    """Why a timing unit does not count, apart from being spoiled: Transformers + Helion's
    (``helion_problem``), stock Transformers' (did not finish, or not the pinned stock kernels
    and default cache), the reference engine's (did not finish)."""
    if engine == "helion":
        return helion_problem(rec, "time")
    if rec is None:
        return "no time run"
    result = rec.get("result")
    if rec.get("rc") != 0 or result is None:
        return f"time run failed (rc {rec.get('rc')})"
    for label, m in (result.get("measurements") or {}).items():
        lf = m.get("long_forward") or {}
        if lf.get("uncooled"):
            return (
                f"{label}: a forward of {lf['longest_s']:.2f} s, over the long-forward rule's "
                f"{lf['threshold_s']:g} s, with no cooldown before the next (llama-bench runs "
                "its repetitions back to back)"
            )
    return (result.get("stock") or {}).get("problem") if engine == "stock" else None


def foreign_effect(
    name: str, recs: dict[str, Any], rounds: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Per engine and measurement (each mode of a decode), its clean rounds' tokens per second
    (``unit_value``) split by whether the repetitions they come from (``value_peak``: prefill's
    first timed repetition and the reading after it; another measurement's timed window, its
    spans and the reading after each, ``monitor.window``; the whole unit for a measurement
    without spans, ``peak``) saw a foreign process above ``HIGH_FOREIGN_PCT`` of a core: each
    side's
    median and the round-to-round range of the side with two or more rounds (the rounds without,
    when both have), ``flagged`` when the medians differ by more than that range.  With one round
    on each side there is no range: ``range`` None, never flagged."""
    out = []
    counted = [x["round"] for x in rounds]
    for engine in engines_of(name):
        units = [(recs["time"][r][engine] or [None])[-1] for r in counted]
        if not units or None in units:
            continue
        for label in units[0]["result"]["measurements"]:
            tps = [
                unit_value(u["result"]["measurements"][label], label)[0] for u in units
            ]
            high = [value_peak(u, label) > HIGH_FOREIGN_PCT for u in units]
            hi = [v for v, h in zip(tps, high, strict=True) if h]
            lo = [v for v, h in zip(tps, high, strict=True) if not h]
            if not hi or not lo:
                continue
            base = lo if len(lo) > 1 else hi if len(hi) > 1 else None
            spread = max(base) - min(base) if base else None
            diff = statistics.median(hi) - statistics.median(lo)
            out.append(
                {
                    "engine": engine,
                    "label": label,
                    "high_rounds": len(hi),
                    "low_rounds": len(lo),
                    "high_median": statistics.median(hi),
                    "low_median": statistics.median(lo),
                    "range": spread,
                    "flagged": spread is not None and abs(diff) > spread,
                }
            )
    return out


def value_peak(unit: dict[str, Any], label: str) -> float:
    """The largest foreign process's CPU use over the repetitions a measurement's value comes
    from (``unit_value``): prefill's first timed repetition and the reading after it, else the
    measurement's whole timed window (``peak``)."""
    spans = unit["result"]["measurements"][label].get("spans")
    if label in FIRST_REP and spans:
        top = monitor.window(unit["monitor"], [spans[0]])["foreign_max_proc"]
        return top[0] if top else 0.0
    return peak(unit, label)


def peak(unit: dict[str, Any], label: str) -> float:
    """The largest foreign process's CPU use over a measurement's timed window, or over the
    whole unit for a measurement without spans (as ``campaign.spoiled`` judges it), 0 without a
    reading."""
    diag = unit.get("diagnostics") or {}
    window = (diag.get("measurements") or {}).get(label)
    top = (window or diag).get("foreign_max_proc")
    return top[0] if top else 0.0


def decode_clocks(
    name: str, recs: dict[str, Any], rounds: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Per engine, the GPU's clock over its decode windows: in the engine's faster decode mode,
    each counted round's mean performance state and power over the timed window
    (``campaign.diagnostics``), their medians over the rounds."""
    c = pins.CHECKPOINTS[name]
    sides = {"stock": "stock", "helion": "helion", c.reference: "reference"}
    decode = next(m for m in pins.MEASUREMENTS if m["phase"] == "decode")
    out = []
    for engine in engines_of(name) if rounds else ():
        mode = faster_mode(rounds, sides[engine], decode["label"])
        windows = [
            (recs["time"][x["round"]][engine][-1].get("diagnostics") or {})
            .get("measurements", {})
            .get(result_key(decode, mode))
            or {}
            for x in rounds
        ]
        pstate = [
            w["gpu_mean_pstate"]
            for w in windows
            if w.get("gpu_mean_pstate") is not None
        ]
        power = [w["gpu_power_w"] for w in windows if w.get("gpu_power_w") is not None]
        out.append(
            {
                "engine": engine,
                "mode": mode,
                "pstate": statistics.median(pstate) if pstate else None,
                "power_w": statistics.median(power) if power else None,
                "rounds": len(pstate),
            }
        )
    return out


def shared_prefix(a: list[int], b: list[int]) -> int:
    """How many tokens two greedy decodes agree on before they first part (after that, their
    histories differ and a match is coincidence)."""
    return next(
        (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y),
        min(len(a), len(b)),
    )


def decode_tokens(name: str, rounds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per counted round, decode mode and engine other than stock that keeps them, its timed
    decodes' first greedy tokens against stock Transformers' first timed decode for the same
    prompt: per comparison, the timed repetitions compared, the tokens kept (``of``), each
    repetition's tokens shared with stock before it first parts (``shared_each``) and
    whether a token of it differs (``parted_each``), the fewest (``shared``) and the
    repetition that shares them (``rep``), with whether stock's own repetitions agree.
    llama.cpp keeps none (llama-bench feeds random tokens); mlx-lm's own loop is left out:
    stream_generate may pick an end-of-sequence token that generate (with min_new_tokens)
    never does, so the two would part by policy."""
    c = pins.CHECKPOINTS[name]
    decode = next(m for m in pins.MEASUREMENTS if m["phase"] == "decode")
    out = []
    for x in rounds:
        for mode in pins.MODES:
            label = result_key(decode, mode)
            stock = x["stock"][label].get("token_ids")
            for side, engine in (("helion", "helion"), ("reference", c.reference)):
                reps = x[side][label].get("token_ids")
                if (
                    not stock
                    or not reps
                    or (engine == "mlxlm" and mode != pins.MODES[0])
                ):
                    continue
                shared = [shared_prefix(stock[0], r) for r in reps]
                out.append(
                    {
                        "round": x["round"],
                        "mode": mode,
                        "engine": engine,
                        "reps": len(reps),
                        "of": min(len(stock[0]), *(len(r) for r in reps)),
                        "shared": min(shared),
                        # Each repetition's shared tokens, whether a token of it differs from
                        # stock's (not just one list running out), and the one (from 1)
                        # sharing the fewest.
                        "shared_each": shared,
                        "parted_each": [
                            n < min(len(stock[0]), len(r))
                            for n, r in zip(shared, reps, strict=True)
                        ],
                        "rep": shared.index(min(shared)) + 1,
                        "stock_reps_agree": all(r == stock[0] for r in stock),
                    }
                )
    return out


def long_forwards(
    name: str, recs: dict[str, Any], rounds: list[dict[str, Any]]
) -> dict[str, Any]:
    """Over a checkpoint's counted rounds, its prefill and verify measurements' longest forward
    (``longest_s``, with ``where`` it ran: a run from before the long-forward rule records its
    timed forwards alone, ``timed_only``) and where the rule ran cooldowns (``triggered``:
    engine, measurement, round, cooldowns)."""
    longest, where, timed_only, triggered = 0.0, None, False, []
    for x in rounds:
        for engine, rs in recs["time"][x["round"]].items():
            for rec in rs:
                for label, m in rec["result"]["measurements"].items():
                    if "|" in label:  # a decode mode: one-token forwards
                        continue
                    lf = m.get("long_forward")
                    s = (
                        lf["longest_s"]
                        if lf
                        else max(m.get("seconds") or [m.get("ms_median", 0.0) / 1e3])
                    )
                    timed_only = timed_only or lf is None
                    if s > longest:
                        longest = s
                        where = (
                            f"{pins.CHECKPOINTS[name].label} {ENGINE_NAMES[engine]} "
                            f"{label}, round {x['round']}"
                        )
                    if lf and lf["cooldowns"]:
                        triggered.append(
                            {
                                "engine": engine,
                                "label": label,
                                "round": x["round"],
                                "cooldowns": len(lf["cooldowns"]),
                            }
                        )
    return {
        "longest_s": longest,
        "where": where,
        "timed_only": timed_only,
        "triggered": triggered,
    }


def ended_hot(
    recs: dict[str, Any], rounds: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The counted timing units that ended with the thermal state not nominal (counted because
    every timed prefill repetition passed the post-check): engine, round, end state, the probe's
    P-state and each prefill measurement's repetitions' first-second P-states."""
    out = []
    for x in rounds:
        for engine, rs in recs["time"][x["round"]].items():
            for rec in rs:
                diag = rec.get("diagnostics") or {}
                end = diag.get("thermal_end") or (rec.get("after") or {}).get("thermal")
                if end in (None, "nominal"):
                    continue
                out.append(
                    {
                        "engine": engine,
                        "round": x["round"],
                        "thermal_end": end,
                        "probe": (rec.get("probe") or {}).get("pstate_first_s"),
                        "full_clock": (rec.get("probe") or {}).get(
                            "pstate_last_half_s"
                        ),
                        "rep_starts": {
                            label: w.get("rep_starts")
                            for label, w in (diag.get("measurements") or {}).items()
                            if label.startswith("pp")
                        },
                        # A prefill-only run's units are waived by their clock-up's end.
                        "clock_up_ends": {
                            label: (
                                w.get("clock_up_ends")
                                if w.get("burst")
                                else w.get("paced_starts")
                            )
                            for label, w in (diag.get("measurements") or {}).items()
                            if label.startswith("pp") and w.get("clock_up")
                        },
                    }
                )
    return out


def first_rep_capped(
    name: str, recs: dict[str, Any], rounds: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Per engine and prefill measurement, over the counted rounds: the estimated seconds of
    each unit's first timed repetition (the one prefill is taken at, ``FIRST_REP``) spent under
    a thermal cap (``monitor.window`` over its span, which prorates each GPU sample by its
    overlap) and its seconds, with the medians and the median of the per-round capped shares
    (``share``); ``listed`` when that reaches ``CAPPED_SHARE``.  An engine none of whose rounds
    has a span and a cap reading is kept with ``rounds`` 0, unjudged.  A capped repetition runs
    slower than at full clocks.  ``start_pstate``: the median over the counted rounds of the
    repetition's own first-second P-state (``rep_starts``; for a unit without them, the first
    second of its timed repetitions together, ``campaign.start_of``), where the unit recorded
    it.  ``prompt_s``: the median of the repetition's seconds over the counted rounds.  For a
    prefill-only run's burst engines, the medians of the burst's end P-state
    (``clock_up_end``) and of its gap to the prompt (``clock_up_gap_s``)."""
    out = []
    counted = [x["round"] for x in rounds]
    for engine in engines_of(name):
        for label in sorted(FIRST_REP):
            capped, seconds, starts, ends, gaps, prompts = [], [], [], [], [], []
            for r in counted:
                rec = recs["time"][r][engine][-1]
                diag = ((rec.get("diagnostics") or {}).get("measurements") or {}).get(
                    label
                ) or {}
                # The first repetition's own first second; the combined first second only for
                # a unit that records no repetition's own (a round whose first has no reading
                # is left out).
                start = (
                    diag["rep_starts"][0]
                    if diag.get("rep_starts")
                    else diag.get("start_pstate")
                )
                if start is not None:
                    starts.append(start)
                # A prefill-only run's burst: its end P-state and its gap to the prompt.
                end = (diag.get("clock_up_ends") or [None])[0]
                if end is not None:
                    ends.append(end)
                gap = (diag.get("clock_up_gaps") or [None])[0]
                if gap is not None:
                    gaps.append(gap)
                prompt = (
                    rec["result"]["measurements"][label].get("seconds") or [None]
                )[0]
                if prompt is not None:
                    prompts.append(prompt)
                spans = rec["result"]["measurements"][label].get("spans")
                if not spans:
                    continue
                w = monitor.window(rec["monitor"], [spans[0]])
                if w["gpu_capped_s"] is None:
                    continue
                capped.append(w["gpu_capped_s"])
                seconds.append(spans[0][1] - spans[0][0])
            share = (
                statistics.median(c / t for c, t in zip(capped, seconds, strict=True))
                if capped
                else None
            )
            out.append(
                {
                    "engine": engine,
                    "label": label,
                    "capped_s": statistics.median(capped) if capped else None,
                    "seconds": statistics.median(seconds) if seconds else None,
                    "share": share,
                    "rounds": len(capped),
                    "listed": share is not None and share >= CAPPED_SHARE,
                    "start_pstate": statistics.median(starts) if starts else None,
                    "clock_up_end": statistics.median(ends) if ends else None,
                    "clock_up_gap_s": statistics.median(gaps) if gaps else None,
                    "prompt_s": statistics.median(prompts) if prompts else None,
                }
            )
    return out


def verify_capped(
    name: str, recs: dict[str, Any], rounds: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Per engine and verify measurement, over the counted rounds: the estimated share of the
    unit's timed verify forwards' seconds spent under a thermal cap (``monitor.window`` over
    each forward's span, prorating each GPU sample by its overlap), the median of the
    per-round shares (``share``, over the rounds with spans and cap readings: ``rounds``),
    ``listed`` from ``CAPPED_SHARE``.  A capped forward runs slower than at full clocks."""
    out = []
    counted = [x["round"] for x in rounds]
    labels = [result_key(m) for m in pins.MEASUREMENTS if m["phase"] == "verify"]
    for engine in engines_of(name):
        for label in labels:
            shares = []
            for r in counted:
                rec = recs["time"][r][engine][-1]
                spans = rec["result"]["measurements"][label].get("spans")
                if not spans:
                    continue
                windows = [monitor.window(rec["monitor"], [s]) for s in spans]
                if any(w["gpu_capped_s"] is None for w in windows):
                    continue
                total = sum(s[1] - s[0] for s in spans)
                shares.append(sum(w["gpu_capped_s"] for w in windows) / total)
            share = statistics.median(shares) if shares else None
            out.append(
                {
                    "engine": engine,
                    "label": label,
                    "share": share,
                    "rounds": len(shares),
                    "listed": share is not None and share >= CAPPED_SHARE,
                }
            )
    return out


def verify_capped_text(per: list[dict[str, Any]]) -> str:
    """The appendix's line on the verify measurements whose timed forwards ran partly under a
    thermal cap (``verify_capped``, of the run each checkpoint's verify rows come from)."""
    parts = [
        f"{p['check']['model']} {ENGINE_NAMES[u['engine']]} {u['label']}: median share "
        f"{u['share']:.0%} over {u['rounds']} round{'s' if u['rounds'] != 1 else ''}"
        for p in per
        for u in p["verify_capped"]
        if u["listed"]
    ]
    unjudged = [
        f"{p['check']['model']} {ENGINE_NAMES[u['engine']]} {u['label']}"
        for p in per
        for u in p["verify_capped"]
        if not u["rounds"]
    ]
    return (
        "Verify forwards under a thermal cap (each counted unit's timed verify forwards; "
        f"listed from a median {CAPPED_SHARE:.0%} of their seconds capped over the counted "
        "rounds with spans and cap readings, estimated from the GPU samples overlapping each "
        "forward): "
        + ("; ".join(parts) if parts else "none")
        + (
            f"; not judged (no span or cap reading): {', '.join(unjudged)}"
            if unjudged
            else ""
        )
        + "."
    )


# The request key of a run that times one phase alone, whose rows of that phase replace a run
# directory's (``reduce``'s ``verify_runs`` and ``prefill_runs``).
PHASE_ONLY = {"verify": "verify_only", "prefill": "prefill_only"}
# Each measurement's phase, by its label (a decode's label without its mode).
PHASE_OF = {m["label"]: m["phase"] for m in pins.MEASUREMENTS}


def load_phase_runs(
    dirs: list[Path], runs: list[tuple[Path, dict[str, Any]]], phase: str
) -> dict[str, tuple[Path, dict[str, Any]]]:
    """Per checkpoint, the ``phase``-only run directory (``PHASE_ONLY``) whose rows of that
    phase replace those of the run directory that holds it.  Refuses a directory that is no
    such run, one whose protocol (``PROTOCOL_KEYS``; for a prefill-only run, whose estimator
    takes each unit's one timed repetition, every key but ``reps``) or pins other than its
    Helion head (``SHARED_PINS``) differ from the first run directory's, a checkpoint no run
    directory holds or re-timed from other pinned files, a checkpoint two such runs hold, and
    prefill-only runs of different contexts or cooldowns (one definition of prefill per
    report)."""
    held = {n: s for _, s in runs for n in s["request"]["checkpoints"]}
    first = runs[0][1]
    kind = f"{phase}-only run"
    skip = {"reps"} if phase == "prefill" else set()
    out: dict[str, tuple[Path, dict[str, Any]]] = {}
    for d in dirs:
        settings = json.loads((d / "settings.json").read_text())
        if not settings["request"].get(PHASE_ONLY[phase]):
            raise ValueError(f"{d} is no {kind} (track4 run --{phase}-only)")
        if phase == "prefill" and (
            settings["request"].get("prefill_cool_s") is None
            or settings["request"].get("prefill_clock_up_s") is None
        ):
            # An earlier runner's prefill-only run: no recorded cooldown or burst clock-up.
            raise ValueError(
                f"{d} records no prefill cooldown or clock-up (prefill_cool_s, "
                "prefill_clock_up_s): it ran before the clock-up this reduction describes"
            )
        differ = [
            k
            for k, v in protocol(settings).items()
            if k not in skip and v != protocol(first)[k]
        ]
        differ += [k for k in SHARED_PINS if settings.get(k) != first.get(k)]
        if differ:
            raise ValueError(
                f"{kind} {d} differs from {runs[0][0]} in " + ", ".join(differ)
            )
        for n in settings["request"]["checkpoints"]:
            if n not in held:
                raise ValueError(f"{kind} {d} re-times {n}, which no run holds")
            if settings["checkpoints"].get(n) != held[n]["checkpoints"].get(n):
                raise ValueError(
                    f"{kind} {d} re-times {n} from other files than the run whose "
                    "checks would judge it (its pinned repo, revision or file differ)"
                )
            if n in out:
                raise ValueError(f"two {phase}-only runs re-time {n}: {out[n][0]}, {d}")
            out[n] = (d, settings)
    if phase == "prefill":
        ways = {
            (
                s["request"].get("prefill_depth"),
                s["request"].get("prefill_cool_s"),
                s["request"].get("prefill_clock_up_s"),
            )
            for _, s in out.values()
        }
        if len(ways) > 1:
            raise ValueError(
                "prefill-only runs of different contexts, cooldowns or clock-ups: "
                + ", ".join(
                    f"{d} tokens after {c} s and a {b} s burst"
                    for d, c, b in sorted(ways)
                )
            )
    return out


def with_phase_run(
    p: dict[str, Any], main: Path, name: str, run: Path, out_dir: Path, phase: str
) -> dict[str, Any]:
    """A checkpoint's reduction ``p`` (from ``main``) with its rows of ``phase`` replaced by
    those of the ``phase``-only run ``run``, judged by ``main``'s correctness checks; its other
    rows, checks and records stay ``main``'s.  What the appendix says of the replaced rows
    (foreign-CPU effect, long-forward cooldowns, thermal caps: ``verify_capped`` or
    ``first_rep_capped``) comes from ``run``, and ``{phase}_run`` names it, its units (for the
    appendix's table) and its tuned keys."""
    checks = {k: v for k, v in load(main, name).items() if k in CHECK_PHASES}
    if phase == "prefill":
        # A prefill-only run judged by an earlier rule (its timed prompt's own first second:
        # its diagnostics record no ``burst``, or its bursts no engine reading of their end)
        # is refused: its verdicts are not this reduction's.
        for rs in load(run, name).get("time", {}).values():
            for engine_recs in rs.values():
                for rec in engine_recs:
                    if rec is None or not rec.get("result"):
                        continue
                    diag = (rec.get("diagnostics") or {}).get("measurements") or {}
                    for label, m in (rec["result"].get("measurements") or {}).items():
                        w = diag.get(label) or {}
                        if not (label.startswith("pp") and w.get("clock_up")):
                            continue
                        if "burst" not in w:
                            raise ValueError(
                                f"{run} was judged by an earlier post-check (its prompts' "
                                "own starts, not their clock-ups' end)"
                            )
                        if any("end_pstate" not in c for c in m.get("clock_ups") or []):
                            raise ValueError(
                                f"{run} was judged by an earlier post-check (a monitor window "
                                "over its bursts' end, not the engine's own reading)"
                            )
    v = reduce_checkpoint(run, name, checks)
    order = {m["label"]: i for i, m in enumerate(pins.MEASUREMENTS)}
    rows = [r for r in p["rows"] if r["phase"] != phase]
    # A prefill-only run's prompt follows its context (its request's ``prefill_depth``).
    depth = json.loads((run / "settings.json").read_text())["request"].get(
        "prefill_depth"
    )
    rows += [
        {**r, "depth": depth} if phase == "prefill" and depth else r
        for r in v["rows"]
        if r["phase"] == phase
    ]
    rows.sort(key=lambda r: (order[r["label"]], r["system"] != "helion"))

    def of_phase(x: dict[str, Any]) -> bool:
        return PHASE_OF.get(str(x["label"]).split("|")[0]) == phase

    long_forward = {
        **p["long_forward"],
        "triggered": [t for t in p["long_forward"]["triggered"] if not of_phase(t)]
        + [t for t in v["long_forward"]["triggered"] if of_phase(t)],
    }
    capped = "verify_capped" if phase == "verify" else "first_rep_capped"
    units = v[capped]
    if phase == "prefill":
        # Each engine's warm level: its first repetition's first-second P-state in the run
        # directory (``warm_start_pstate``; ``first_rep_capped``'s ``start_pstate``), beside the
        # prefill-only run's prompt start, whose clock-up the post-check judged but not the
        # prompt itself.
        warm = {(u["engine"], u["label"]): u.get("start_pstate") for u in p[capped]}
        units = [
            {**u, "warm_start_pstate": warm.get((u["engine"], u["label"]))}
            for u in units
        ]
    return {
        **p,
        "rows": rows,
        "foreign_effect": [e for e in p["foreign_effect"] if not of_phase(e)]
        + [e for e in v["foreign_effect"] if of_phase(e)],
        "long_forward": long_forward,
        # The phase run's counted units that ended hot are listed too, apart from the run
        # directory's own (whose end-state rule they do not count against).
        "phase_ended_hot": p.get("phase_ended_hot", [])
        + [{**u, "run": phase} for u in v["ended_hot"]],
        capped: units,
        f"{phase}_run": {
            "dir": str(run),
            "path": os.path.relpath(run.resolve(), out_dir.resolve()),
            "units": v["units"],
            "tuned_keys": v["tuned_keys"],
            "problem": next(
                (r["status"] for r in v["rows"] if r["status"] != "ok"), None
            ),
        },
    }


def side_tps(x: dict[str, Any], side: str, keys: dict[str, str]) -> float:
    """A round's tokens per second of ``side`` at its key (``keys``: side -> key)."""
    return x[side][keys[side]]["tps"]


def side_ms(x: dict[str, Any], side: str, keys: dict[str, str], decode: bool) -> float:
    """A round's time of ``side`` (``unit_value``: prefill's first timed repetition, else the
    median one), per token for decode (each record says how many tokens its time covers), per
    forward for verify and prefill."""
    v = x[side][keys[side]]
    return v["ms"] / (v["tokens"] if decode else 1)


def reduce_checkpoint(
    t4: Path, name: str, check_recs: dict[str, Any] | None = None
) -> dict[str, Any]:
    """A checkpoint's rows and appendix records from its run directory ``t4``; ``check_recs``:
    the correctness-check records to judge it by in place of its own (a verify-only run, which
    runs none, is judged by the checks of the run whose rows it re-times)."""
    c = pins.CHECKPOINTS[name]
    recs = load(t4, name)
    if check_recs is not None:
        recs.update(check_recs)
    # A verify-only or prefill-only run measures that phase alone: its rows, and nothing of
    # the other phases.
    req = json.loads((t4 / "settings.json").read_text())["request"]
    only = next((ph for ph, k in PHASE_ONLY.items() if req.get(k)), None)
    check = check_entry(c, recs.get("check"))
    failed = check_problem(c, recs, check)
    # The check's verdict, apart from the timing's (the report's precision count keeps to the
    # checkpoints whose check counts).  The checks run after the timing; until a checkpoint's
    # check has run, its rows do not count.
    check["status"] = failed or "ok"
    problem = (
        "timing units of a run from before rounds over stock Transformers (ABBA rounds "
        "or older); time it again"
        if recs.get("legacy")
        else helion_problem(recs.get("tune"), "tune") or failed
    )
    sides = {"helion": "helion", "stock": "stock", c.reference: "reference"}
    rounds = []
    for r, engines in sorted(recs["time"].items()):
        units = {e: engines.get(e) or [] for e in engines_of(name)}
        # A failure fails the rows, spoiled or not, even in a round not yet complete; a spoiled
        # unit that completed drops its round (every unit of a round must be clean: the
        # rotating order balances only whole rounds).
        bad = next(
            (
                (e, p)
                for e, rs in units.items()
                for rec in rs
                if rec is not None and (p := engine_problem(rec, e))
            ),
            None,
        )
        if problem is None and bad is not None:
            problem = f"round {r}: {ENGINE_NAMES[bad[0]]}: {bad[1]}"
        everything = [rec for rs in units.values() for rec in rs]
        if bad is not None or not everything or None in everything:
            continue
        if any(not rs for rs in units.values()):
            continue
        if any(rec.get("spoiled") for rec in everything):
            continue
        rounds.append(
            {
                "round": r,
                **{
                    sides[e]: merged([rec["result"] for rec in rs])
                    for e, rs in units.items()
                },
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
    effect = foreign_effect(name, recs, rounds)
    clocks = [] if only else decode_clocks(name, recs, rounds)
    agreement = [] if only else decode_tokens(name, rounds)
    forwards = long_forwards(name, recs, rounds)
    capped = [] if only == "verify" else first_rep_capped(name, recs, rounds)
    verify_hot = [] if only == "prefill" else verify_capped(name, recs, rounds)
    ended = ended_hot(recs, rounds)
    rows = []
    for m in pins.MEASUREMENTS:
        if only and m["phase"] != only:
            continue
        decode = m["phase"] == "decode"
        modes: dict[str, str | None] = dict.fromkeys(("helion", "stock", "reference"))
        if decode and rounds:
            modes = {s: faster_mode(rounds, s, m["label"]) for s in modes}
        keys = {s: result_key(m, modes[s]) for s in modes}

        stock_tps = [side_tps(x, "stock", keys) for x in rounds]
        stock_ms = [side_ms(x, "stock", keys, decode) for x in rounds]
        over_ref = [
            side_tps(x, "helion", keys) / side_tps(x, "reference", keys) for x in rounds
        ]
        for side in ("helion", "reference"):
            system = "helion" if side == "helion" else c.reference
            ratios = [
                side_tps(x, side, keys) / side_tps(x, "stock", keys) for x in rounds
            ]
            values = [side_tps(x, side, keys) for x in rounds]
            times = [side_ms(x, side, keys, decode) for x in rounds]
            row = {
                "panel": c.panel,
                "model": c.label,
                "checkpoint": name,
                "phase": m["phase"],
                "tokens": m["tokens"],
                "depth": m["depth"],
                "label": m["label"],
                "system": system,
                "engine": ENGINE_NAMES[system],
                "baseline": ENGINE_NAMES["stock"],
                # The system's speedup over stock Transformers: the median over rounds of each
                # round's system / stock tokens per second, with its range.
                "speedup": statistics.median(ratios) if ratios else None,
                "speedup_range": [min(ratios), max(ratios)] if ratios else None,
                "rounds": len(ratios),
                "system_tps": statistics.median(values) if values else None,
                "baseline_tps": statistics.median(stock_tps) if stock_tps else None,
                "system_tps_range": [min(values), max(values)] if values else None,
                "baseline_tps_range": [min(stock_tps), max(stock_tps)]
                if stock_tps
                else None,
                "rounds_counted": [x["round"] for x in rounds],
                "system_tps_rounds": values,
                "baseline_tps_rounds": stock_tps,
                "system_ms": statistics.median(times) if times else None,
                "baseline_ms": statistics.median(stock_ms) if stock_ms else None,
                "system_mode": modes[side],
                "baseline_mode": modes["stock"],
                "modes": {
                    out_side: {
                        mode: statistics.median(
                            x[s][f"{m['label']}|{mode}"]["tps"] for x in rounds
                        )
                        for mode in pins.MODES
                    }
                    for out_side, s in (("system", side), ("baseline", "stock"))
                }
                if decode and rounds
                else None,
                "status": problem or "ok",
            }
            if side == "helion":
                # Transformers + Helion over the engine of the checkpoint's format, round by
                # round (the appendix's table).
                row["over_reference"] = (
                    statistics.median(over_ref) if over_ref else None
                )
                row["over_reference_range"] = (
                    [min(over_ref), max(over_ref)] if over_ref else None
                )
            rows.append(row)
    return {
        "checkpoint": name,
        "rows": rows,
        "check": check,
        "foreign_effect": effect,
        "decode_clocks": clocks,
        "decode_tokens": agreement,
        "long_forward": forwards,
        "ended_hot": ended,
        "first_rep_capped": capped,
        "verify_capped": verify_hot,
        "units": units,
        "tuned_keys": tuned_count(recs.get("tune")),
        "tune_s": (recs.get("tune") or {}).get("elapsed_s"),
        "problem": problem,
    }


def below_stock(per: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The reference engines' rows (llama.cpp, mlx-lm) whose speedup over stock Transformers
    is below 1, wherever the row has one (whatever its status)."""
    return [
        r
        for p in per
        for r in p["rows"]
        if r["system"] != "helion" and r["speedup"] is not None and r["speedup"] < 1.0
    ]


def part_label(part: dict[str, Any]) -> str:
    """How the appendix names a check part: "128 after 1" (one token per step) or "verify 1, 4,
    16 after 1024" (per size, one forward keeping every position's logits and one keeping the
    last position's, as timed)."""
    if part.get("sizes"):
        sizes = ", ".join(str(n) for n in part["sizes"])
        return f"verify {sizes} after {part['depth']}"
    return f"{part['steps']} after {part['depth']}"


def tuned_count(rec: dict[str, Any] | None) -> int | None:
    result = (rec or {}).get("result") or {}
    tuned = result.get("tuned")
    return None if tuned is None else sum(len(k) for k in tuned.values())


def markdown(
    settings: dict[str, Any],
    per: list[dict[str, Any]],
    probe: dict[str, Any] | None = None,
    heads: list[dict[str, Any]] | None = None,
    identity: dict[str, Any] | None = None,
    verify_heads: list[dict[str, Any]] | None = None,
    prefill_heads: list[dict[str, Any]] | None = None,
) -> str:
    """The appendix's Track 4 section.  ``settings`` are the first run directory's (the
    protocol every directory shares); ``heads``, each directory's own heads when there are
    several (``run_heads``), and ``identity`` the MSL-identity record that joins them."""
    req = settings["request"]
    limits = req.get("foreign_limits")
    gate_text = (
        f"no foreign process passed {limits['proc_pct']:g} % CPU, nor all of them "
        f"{limits['total_pct']:g} %,"
        if limits
        else "no foreign process passed the gate's limits (this run recorded none),"
    )
    n_ctx = pins.TEXT["n_ctx"]
    # The run's own protocol: decode's untimed repetitions (a run without the key had one) and
    # whether verify was timed warm (a run without the key does not say: before the warm verify
    # it was timed right after the fill, and the first runs with it did not record it).
    warm = int(req.get("decode_warm") or 1)
    # The long-forward rule of the report's run directories (those from before it joined only
    # where it would not have triggered: ``rule_problem``).
    rule = next(
        (
            h["long_forward"]["rule_s"]
            for h in heads or []
            if h["long_forward"]["rule_s"]
        ),
        req.get("long_forward_s"),
    )
    end_rule = any(h["end_state"]["rule"] for h in heads or []) or bool(
        req.get("end_state_by_post_check")
    )
    tg = next(m for m in pins.MEASUREMENTS if m["phase"] == "decode")["tokens"]
    lines = [
        (
            "Stock Transformers (1x), Transformers + Helion and the engine each checkpoint's "
            "format belongs to, on the same file: llama.cpp for GGUF, mlx-lm for mlx 4-bit. "
            "Batch 1, in this order for every engine: decode of 128 one-token steps from an empty "
            "cache (llama-bench's tg128, which feeds a random token each step; the others feed "
            "their greedy token); verify, one synchronized forward over 1, 4 and 16 new tokens "
            "against a cache of 1024 tokens (llama-bench's pp at depth 1024)"
            + (
                ", timed warm: Transformers and mlx-lm run it once untimed first and roll the "
                "cache back, so the timed forward starts on warm buffers with the cache's "
                "steady-state room, as a speculative decoder's back-to-back verify steps run"
                if req.get("verify_warm")
                else " (whether its forward was timed warm is not recorded for this run)"
            )
            + "; prefill of a "
            "2048-token prompt into an empty cache. Verify and prefill keep the logits of the "
            "last position only, as llama-bench's pp does; Transformers computes its head for "
            "that position alone, mlx-lm's model call computes it for every new token of a verify "
            "(at most 16 rows). Decode is measured in two modes, "
            "synced per step and each engine's own generation loop (llama-bench's tg, mlx-lm's "
            "stream_generate, Transformers' generate; 128 one-token steps from an empty "
            f"cache), and {DECODE_RULE[0].lower()}{DECODE_RULE[1:]} {req['rounds']} rounds, each "
            "engine once per round in a fresh process, in an order that rotates by one place "
            "each round; before each decode mode, before the verify sizes together and before "
            "prefill, every engine waits until the GPU has idled for the run's cooldown"
            + (
                f", and within prefill and verify a timed forward that follows a forward "
                f"longer than {rule:g} s (untimed or timed, a verify's cache fill included) "
                "waits for it again, the prefill post-check judging each such repetition's "
                "first second too (llama-bench runs its repetitions back to back, so a "
                f"llama.cpp forward over {rule:g} s fails the checkpoint's rows)"
                if rule
                else ""
            )
            + (
                "; a unit that ends with the thermal state not nominal still counts when every "
                "timed prefill repetition started within the post-check's margin of the probe, "
                "at full clocks"
                if end_rule
                else ""
            )
            + "; "
            f"{req['reps']} timed repetitions per measurement after one untimed one"
            + (
                f", and for decode after {warm} untimed ones back to back (about {warm * tg} "
                f"tokens of continuous generation; llama-bench -r {warm + req['reps']}, keeping "
                f"the last {req['reps']}), so an engine whose GPU clock sags under sustained "
                "load is measured sagged"
                if warm > 1
                else ""
            )
            + "; decode and verify take each unit's median repetition, prefill its first timed "
            "one (after the cooldown and the untimed repetition: the same position for every "
            "engine), because the repetitions after it run back to back on a GPU the forwards "
            "before them heat, a slow engine's into the thermal cap, and an engine whose first "
            f"repetitions ran at least {CAPPED_SHARE:.0%} capped (the median over the rounds "
            "with a cap reading) is listed in the appendix (a capped stock repetition raises "
            "the engines' speedups over stock, a capped engine repetition lowers its own)"
            + (
                "; the prefill rows listed under Prefill re-timed come from prefill-only runs "
                "instead, and measure a different prompt: 2048 tokens after a context of "
                f"{prefill_heads[0].get('prefill_depth')} tokens (the run directories' prefill "
                "starts from an empty cache), timed on a cooled GPU with its clock up: once "
                "per unit (Transformers and mlx-lm: after their full work once untimed, the "
                "context filled into a cache, the GPU cooldown and a burst of dense matmuls "
                "right before the prompt on that cache, so that no timed prefill runs on the "
                "heat of its engine's own warm-up or context; llama.cpp: after a depth-0 "
                "prompt test as its warm-up, the cooldown, then its own fill of the context "
                "right before its prompt)"
                if prefill_heads
                else ""
            )
            + "; "
            "each "
            "engine's median over rounds with its range, and the median over rounds of the "
            "per-round speedup with its range."
            + (
                " Timed warm, a Transformers or mlx-lm verify forward follows its own cache fill "
                "and untimed forward (llama-bench restores a saved state), whose heat can leave "
                "it partly under the thermal cap, unevenly across engines (the appendix lists "
                "each engine's capped share), and the long-forward rule paces only fills longer "
                "than its seconds"
                + (
                    "; the verify rows listed under Verify re-timed come from verify-only runs, "
                    "which time Transformers' and mlx-lm's verify forwards on a GPU cooled after "
                    "their fill and untimed forwards (llama.cpp, after its cooldown, still fills "
                    "the prefix at its first verify repetition)"
                    if verify_heads
                    else ""
                )
                + "."
                if req.get("verify_warm")
                else ""
            )
            + (
                " Above 8 rows (transformers' GgufLinear, MAX_GEMV_ROWS) stock Transformers "
                "unpacks every GGUF linear's weight but the head's (which sees one row) to "
                "float32 on each forward, so its GGUF verify 16 and prefill times include that "
                "unpacking."
                if any(p["check"]["panel"] == "gguf" for p in per)
                else ""
            )
            + (
                " Stock Transformers runs Qwen3.5's own PyTorch gated delta net on its GGUF "
                "file: the pinned ggml-gated-delta-net loses its recurrent state under "
                "transformers 5.27 (it reads cache_params, which transformers passes as cache), "
                "which favors the engines over stock there."
                if any(p["checkpoint"] == "qwen35-27b-gguf" for p in per)
                else ""
            )
            + " "
            f"A unit counts only if {gate_text} in a reading "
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
        *(
            [
                "Run directories (one report: the same protocol, machine, Python side and pins "
                "but Helion): "
                + "; ".join(
                    f"{h['dir']} "
                    f"({', '.join(pins.CHECKPOINTS[n].label for n in h['checkpoints'])}): "
                    f"Helion {h['helion_head'][:9]}"
                    + (
                        f", hub cache seeded from {h['hub_cache_seed']['source']}"
                        if h.get("hub_cache_seed")
                        else ""
                    )
                    + (
                        f", GPU probe P{h['probe']['pstate_first_s']:.2f}"
                        if (h.get("probe") or {}).get("pstate_first_s") is not None
                        else ", no GPU probe kept"
                    )
                    + rule_text(h, rule)
                    for h in heads
                )
                + "."
                + (f" {msl_identity_text(identity)}" if identity else ""),
                "",
            ]
            if heads and len(heads) > 1
            else []
        ),
        (
            "Pins: Helion "
            + (
                "per run directory (above)"
                if heads and len(heads) > 1
                else req["helion_head"]
            )
            + f"; hub {settings['hub']['url']} at "
            f"{settings['hub']['commit']}; llama.cpp {settings['llama_cpp']['tag']} "
            f"({settings['llama_cpp']['commit'][:9]}, Metal); transformers "
            f"{settings['versions']['transformers']}, kernels {settings['versions']['kernels']}; "
            "stock kernels "
            + "; ".join(
                f"{k['repo']} version {k['version']} at {k['revision'][:9]}"
                for k in (settings.get("stock_kernels") or {}).values()
            )
            + "; mlx-lm at Tracks 1-3's pinned build (checked before the run; MLX's version "
            "is not recorded)."
            + (
                " The hub cache was seeded from "
                f"{settings['hub_cache_seed']['source']} (Helion tree "
                f"{settings['hub_cache_seed']['helion_tree'][:9]}, hub "
                f"{settings['hub_cache_seed']['hub_commit'][:9]}, torch "
                f"{settings['hub_cache_seed']['torch']}"
                + (
                    f"; {settings['hub_cache_seed']['hub_note']}"
                    if settings["hub_cache_seed"].get("hub_note")
                    else ""
                )
                + "); shapes it lacked were tuned in this run."
                if settings.get("hub_cache_seed") and not (heads and len(heads) > 1)
                else ""
            )
        ),
        "",
        (
            "| checkpoint | measurement | stock tok/s [range] | Transformers + Helion tok/s "
            "[range], speedup [range] | engine tok/s [range], speedup [range] | status |"
        ),
        "|---|---|---|---|---|---|",
    ]

    def spread(median: float | None, rng: list[float] | None, digits: int = 1) -> str:
        if median is None or not rng:
            return "-"
        return f"{median:.{digits}f} [{rng[0]:.{digits}f}, {rng[1]:.{digits}f}]"

    def mode(m: str | None) -> str:
        return f" ({m})" if m else ""

    pairs = [
        (row, ref)
        for p in per
        for row, ref in zip(p["rows"][::2], p["rows"][1::2], strict=True)
    ]
    for row, ref in pairs:
        lines.append(
            f"| {row['model']} | {row['label']} | "
            f"{spread(row['baseline_tps'], row['baseline_tps_range'])}"
            f"{mode(row['baseline_mode'])} | "
            f"{spread(row['system_tps'], row['system_tps_range'])}{mode(row['system_mode'])}, "
            f"{spread(row['speedup'], row['speedup_range'], 2)} | "
            f"{spread(ref['system_tps'], ref['system_tps_range'])} {ref['engine']}"
            f"{mode(ref['system_mode'])}, {spread(ref['speedup'], ref['speedup_range'], 2)} | "
            f"{row['status']} |"
        )
    lines += [
        "",
        (
            "Transformers + Helion over the engine of each checkpoint's format: the median "
            "over rounds of each round's ratio of tokens per second, with its range:"
        ),
        "",
        "| checkpoint | measurement | engine | Helion / engine [range] |",
        "|---|---|---|---|",
    ]
    for row, ref in pairs:
        lines.append(
            f"| {row['model']} | {row['label']} | {ref['engine']} | "
            f"{spread(row['over_reference'], row['over_reference_range'], 3)} |"
        )
    clocks = [
        f"{p['check']['model']}: "
        + ", ".join(
            f"{ENGINE_NAMES[k['engine']]} P{k['pstate']:.1f} at "
            + ("-" if k["power_w"] is None else f"{k['power_w']:.0f} W")
            for k in p["decode_clocks"]
            if k["pstate"] is not None
        )
        for p in per
        if any(k["pstate"] is not None for k in p["decode_clocks"])
    ]
    if clocks:
        lines += [
            "",
            "Decode clocks (the GPU's mean performance state and power over each decode "
            "window, in the engine's faster mode, the median over counted rounds; a higher "
            "state is a faster clock): "
            + "; ".join(clocks)
            + (
                f". Each decode window follows about {warm * tg} tokens of continuous "
                "generation (README, Track 4)."
                if warm > 1
                else ". Each decode window follows a GPU cooldown and one untimed repetition."
            ),
        ]
    lines += [
        "",
        tokens_text(per),
        "",
        first_rep_capped_text(per),
        "",
        verify_capped_text(per),
    ]
    if verify_heads:
        lines += [
            "",
            verify_runs_text(per, verify_heads)
            # The record the join rests on, when no "Run directories" line cites it.
            + (
                f" {msl_identity_text(identity)}"
                if identity and len(heads or []) <= 1
                else ""
            ),
        ]
    if prefill_heads:
        lines += [
            "",
            prefill_runs_text(per, prefill_heads)
            + (
                f" {msl_identity_text(identity)}"
                if identity and len(heads or []) <= 1 and not verify_heads
                else ""
            ),
        ]
    if rule:
        lines += ["", long_forward_text(per, rule)]
    if end_rule or any(p.get("phase_ended_hot") for p in per):
        lines += ["", ended_hot_text(per)]
    below = below_stock(per)
    lines += [
        "",
        "Reference engines below stock Transformers (each to be looked at before the numbers "
        "are published): "
        + (
            "; ".join(
                f"{r['model']} {r['label']} {r['engine']} {r['speedup']:.2f}x"
                for r in below
            )
            + "."
            if below
            else "none."
        ),
    ]
    rounds = sorted({n for p in per for r in p["rows"] for n in r["rounds_counted"]})
    if rounds:
        lines += [
            "",
            "Each engine's tokens per second in every clean round, in the mode the row takes:",
            "",
            "| checkpoint | measurement | engine | "
            + " | ".join(f"round {n}" for n in rounds)
            + " |",
            "|---|---|---|" + "---|" * len(rounds),
        ]
        for row, ref in pairs:
            for engine, values in (
                (row["baseline"], row["baseline_tps_rounds"]),
                (row["engine"], row["system_tps_rounds"]),
                (ref["engine"], ref["system_tps_rounds"]),
            ):
                by_round = dict(zip(row["rounds_counted"], values, strict=True))
                cells = [f"{by_round[n]:.1f}" if n in by_round else "-" for n in rounds]
                lines.append(
                    f"| {row['model']} | {row['label']} | {engine} | "
                    + " | ".join(cells)
                    + " |"
                )
    effects = [(p["check"]["model"], e) for p in per for e in p["foreign_effect"]]
    flagged = [(model, e) for model, e in effects if e["flagged"]]
    ranged = [e for _, e in effects if e["range"] is not None]
    lines += [
        "",
        "Foreign CPU: each unit's diagnostics give each foreign process name's peak CPU use "
        "among the readings' top five. "
        + (
            "Measurements whose timed window (prefill's: its first timed repetition, the one "
            "it is taken at) saw a foreign process above "
            f"{HIGH_FOREIGN_PCT:g} % (the whole unit's peak, for a measurement without spans) "
            "against the rest, per engine and measurement where both occur, measured against "
            "the range of the side with two or more rounds (the rounds without, when both have): "
            + (
                "; ".join(
                    f"{model} {ENGINE_NAMES[e['engine']]} {e['label']}: "
                    f"{e['high_median']:.1f} vs {e['low_median']:.1f} tok/s "
                    f"(range {e['range']:.1f})"
                    for model, e in flagged
                )
                + " differ by more than that range"
                if flagged
                else f"none of {len(ranged)} differs by more than that range"
            )
            + (
                f"; {len(effects) - len(ranged)} with one round on each side have no range."
                if len(ranged) < len(effects)
                else "."
            )
            if effects
            else (
                "Measurements whose timed window saw a foreign process above "
                f"{HIGH_FOREIGN_PCT:g} %: no engine had both kinds among its counted rounds."
            )
        ),
    ]
    units = [unit_line(p["check"]["model"], u) for p in per for u in p["units"]] + [
        unit_line(f"{p['check']['model']} ({phase}-only run)", u)
        for phase in PHASE_ONLY
        for p in per
        if p.get(f"{phase}_run")
        for u in p[f"{phase}_run"]["units"]
    ]
    if units:
        lines += [
            "",
            (
                "Every timing unit and attempt in the order they ran, with what the monitor saw: "
                "whether it was clean (finished, not spoiled; a round counts only with its three "
                "units clean); the synced decode's and the prefill's tokens per second (each the "
                "median of the unit's timed repetitions, which the per-round values take for "
                "decode; prefill's take the first repetition) and, during "
                "their timed repetitions, the GPU's mean performance state over their first second "
                "and "
                "over all of them (P1-P15, P15 the fastest), mean power, seconds under a thermal "
                "cap and the seconds the GPU idled before the measurement (its cooldown); the "
                "largest foreign CPU use during "
                "the unit (the top process, and all of them); the megabytes paged in and swapped "
                "out from the first prefill repetition to the last; the thermal state at its "
                "start and end; the unit before it and the seconds from its end to this unit's "
                "start; and the GPU's time off and active, and its mean power, between the "
                "previous unit and its start (in the same driver process)."
                + (
                    " A run directory's probe (above) read its cooled GPU; once it was kept, "
                    "a unit of that directory with a prefill measurement starting more than "
                    f"{PROBE_MARGIN:g} below it is spoiled (a directory with no probe kept had "
                    "no such check)."
                    if heads
                    and len(heads) > 1
                    and any((h.get("probe") or {}).get("pstate_first_s") for h in heads)
                    else ""
                    if heads and len(heads) > 1
                    else f" The run's probe read P{probe['pstate_first_s']:.2f} on a cooled "
                    "GPU; once it was kept, a unit with a prefill measurement starting more "
                    f"than {PROBE_MARGIN:g} below it is spoiled."
                    if probe and probe.get("pstate_first_s") is not None
                    else ""
                )
            ),
            "",
            (
                "| checkpoint | unit | attempt | clean | "
                "tg128 synced tok/s (P-state first s / all, W, capped s, idle s) | "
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
        f"| {p['check']['model']} | {part_label(part)} | "
        f"{kl(h['kl_mean'])} / {kl(h['kl_max'])} | {h['top1']:.1%} |"
        for p in per
        for name in PARTS
        if (part := p["check"][name]) and (h := part["helion_vs_dense"])
    ]
    if parts:
        lines += [
            "",
            (
                "Transformers + Helion on the timing's paths after an untimed fill, decoding one "
                "token per step, or running per verify size one forward keeping every new "
                "position's logits and one keeping the last position's as timed, against the "
                "dense fp32 reference's forward over the same tokens:"
            ),
            "",
            "| checkpoint | tokens after cached tokens | KL mean / max | top-1 agreement |",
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
    place = SLOTS[slot] if slot is not None and slot < len(SLOTS) else "?"
    return f"r{u.get('round')}{place} {engine}"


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
        f"| {model} | {name} | {u.get('attempt')} | {clean} | {cell('tg128|synced')} | "
        f"{cell('pp2048')} | {foreign} | {memory} | {thermal} | {after} | {gpu} |"
    )


# The decode steps (from an empty cache, counting from 0) whose partings the appendix counts
# apart: the first calls, over a cache of only 1 to 3 keys (the Qwen3.5 hub tunes failed their
# accuracy checks at the first).
EARLY_STEPS = 3


def tokens_text(per: list[dict[str, Any]]) -> str:
    """The appendix's line on the engines' decode tokens against stock Transformers'
    (``decode_tokens``): per checkpoint and engine, how many comparisons, and all the kept
    tokens shared, or the fewest a repetition shared before it parted and where, with how many
    timed decodes part within the first ``EARLY_STEPS`` decode steps; the checkpoints without a
    counted comparison (no tokens kept, or no counted round) are named."""
    parts, missing = [], []
    # the tokens every comparison kept (their own counts; the pin for a run without any)
    kept = min(
        (t["of"] for p in per for t in p["decode_tokens"]),
        default=pins.DECODE_TOKENS_KEPT,
    )
    for p in per:
        by_engine: dict[str, list[dict[str, Any]]] = {}
        for t in p["decode_tokens"]:
            by_engine.setdefault(t["engine"], []).append(t)
        if not by_engine:
            missing.append(p["check"]["model"])
            continue
        said = []
        for engine, ts in by_engine.items():
            worst = min(ts, key=operator.itemgetter("shared", "round"))
            reps = sum(t["reps"] for t in ts)
            early = sum(
                parted and x < EARLY_STEPS
                for t in ts
                for x, parted in zip(t["shared_each"], t["parted_each"], strict=True)
            )
            said.append(
                f"{ENGINE_NAMES[engine]} "
                + (
                    f"all {worst['of']} in all {reps} timed decodes"
                    if worst["shared"] == worst["of"]
                    else f"the first {worst['shared']} of {worst['of']} at the fewest of "
                    f"{reps} timed decodes (round {worst['round']}, {worst['mode']}, "
                    f"repetition {worst['rep']}; they part at decode step {worst['shared']})"
                )
                + (
                    ""
                    if all(t["stock_reps_agree"] for t in ts)
                    else " (stock Transformers' own repetitions disagree)"
                )
                + (
                    f", with {early} of its {reps} timed decodes parting within decode steps "
                    f"0-{EARLY_STEPS - 1}"
                    if early
                    else ""
                )
            )
        parts.append(f"{p['check']['model']}: " + ", ".join(said))
    return (
        "Decode tokens (each counted round's timed decodes' first greedy tokens, at least decode "
        f"steps 0 to {kept - 1} from an empty cache, against stock Transformers' first timed "
        "decode for the same prompt, as the tokens both share before they first part; "
        "llama-bench feeds random tokens, so llama.cpp has none, and mlx-lm's own loop, which "
        "may pick an end-of-sequence token that generate never does, is left out): "
        + "; ".join(parts)
        + ("; " if parts and missing else "")
        + (f"no counted comparison for {', '.join(missing)}" if missing else "")
        + "."
    )


def rule_text(h: dict[str, Any], rule: float | None) -> str:
    """A run directory's long-forward rule in the appendix's list of run directories: none when
    no directory of the report has one, else the rule's seconds, or (a directory from before it)
    its longest counted forward, under the rule's seconds."""
    lf = h["long_forward"]
    if rule is None:
        return ""
    if lf["rule_s"] is not None:
        return f", long-forward rule at {lf['rule_s']:g} s" + (
            ", end state judged by the post-check" if h["end_state"]["rule"] else ""
        )
    return (
        ", no long-forward rule: "
        + (
            "no counted rounds"
            if lf["where"] is None
            else "its recorded prefill and verify forwards in counted rounds"
            + (
                " (the timed ones; its untimed forwards were not recorded)"
                if lf["timed_only"]
                else ""
            )
            + f" were all at most {rule:g} s (the longest {lf['longest_s']:.2f} s, "
            f"{lf['where']})"
        )
        + (
            "; no end-state rule: none of its counted units ended with the thermal state not "
            "nominal"
            if not h["end_state"]["rule"]
            else ""
        )
    )


def verify_runs_text(
    per: list[dict[str, Any]], verify_heads: list[dict[str, Any]]
) -> str:
    """The appendix's line on the verify-only runs whose verify rows the report takes: each
    run's checkpoints, Helion head (and how it was built), hub cache seed and GPU probe, and
    how it timed verify."""
    runs = "; ".join(
        f"{h['dir']} ({', '.join(pins.CHECKPOINTS[n].label for n in h['checkpoints'])}): "
        f"Helion {h['helion_head'][:9]}"
        + (f" ({h['head_note']})" if h.get("head_note") else "")
        + (
            f", hub cache seeded from {h['hub_cache_seed']['source']}"
            if h.get("hub_cache_seed")
            else ""
        )
        + (
            f", GPU probe P{h['probe']['pstate_first_s']:.2f}"
            if (h.get("probe") or {}).get("pstate_first_s") is not None
            else ", no GPU probe kept"
        )
        for h in verify_heads
    )
    failed = [
        f"{p['check']['model']}: {p['verify_run']['problem']}"
        for p in per
        if p.get("verify_run") and p["verify_run"]["problem"]
    ]
    return (
        "Verify re-timed (the verify rows of these checkpoints come from verify-only runs; "
        "their checks, and the rows no other run re-timed, from the run directories above): "
        + runs
        + ". A verify-only run times, in every engine but llama.cpp, the verify sizes after "
        "one cache fill: each size's forward once untimed, then the GPU cooldown, then one "
        "untimed forward of verify 1 (it brings the GPU's clock up from idle), then every "
        "size's timed forwards back to back in the same order, each on a fresh copy of the "
        "filled cache (mlx-lm: the cache rolled back after each), so that no timed forward "
        "runs on the heat of its own engine's fill; llama.cpp runs llama-bench's verify tests "
        "after the cooldown, which fill the prefix at verify 1's first repetition (each later "
        "repetition restores the saved state), so that repetition follows a fill."
        + (f" Not counted: {'; '.join(failed)}." if failed else "")
    )


def prefill_runs_text(
    per: list[dict[str, Any]], prefill_heads: list[dict[str, Any]]
) -> str:
    """The appendix's line on the prefill-only runs whose prefill rows the report takes: each
    run's checkpoints, Helion head (and how it was built), hub cache seed and GPU probe, how
    it timed prefill, and per checkpoint and engine the median first-second P-state of its
    timed prefills (``first_rep_capped``'s ``start_pstate``)."""
    runs = "; ".join(
        f"{h['dir']} ({', '.join(pins.CHECKPOINTS[n].label for n in h['checkpoints'])}): "
        f"Helion {h['helion_head'][:9]}"
        + (f" ({h['head_note']})" if h.get("head_note") else "")
        + (
            f", hub cache seeded from {h['hub_cache_seed']['source']}"
            if h.get("hub_cache_seed")
            else ""
        )
        + (
            f", GPU probe P{h['probe']['pstate_first_s']:.2f}"
            if (h.get("probe") or {}).get("pstate_first_s") is not None
            else ", no GPU probe kept"
        )
        for h in prefill_heads
    )
    (way,) = {
        (h.get("prefill_depth"), h.get("prefill_cool_s"), h.get("clock_up_s"))
        for h in prefill_heads
    }
    context, cool, clock_up = way
    fulls = [
        h["probe"]["pstate_last_half_s"]
        for h in prefill_heads
        if (h.get("probe") or {}).get("pstate_last_half_s") is not None
    ]
    starts = [
        prefill_start_text(p, u)
        for p in per
        if p.get("prefill_run")
        for u in p["first_rep_capped"]
        if u.get("start_pstate") is not None
    ]
    compared = any(
        u.get("start_pstate") is not None and u.get("warm_start_pstate") is not None
        for p in per
        if p.get("prefill_run")
        for u in p["first_rep_capped"]
    )
    cold = cold_prefill_starts(per)
    failed = [
        f"{p['check']['model']}: {p['prefill_run']['problem']}"
        for p in per
        if p.get("prefill_run") and p["prefill_run"]["problem"]
    ]
    return (
        "Prefill re-timed (the prefill rows of these checkpoints come from prefill-only runs; "
        "their checks, and the rows no other run re-timed, from the run directories above): "
        + runs
        + f". A prefill-only run times one 2048-token prompt after a {context}-token context "
        "per unit, on a cooled GPU with its clock up: Transformers and mlx-lm run the whole "
        "of it once untimed (compiles, allocation, first calls), fill the context into a "
        f"cache untimed, wait for a {cool} s GPU cooldown, run {clock_up:g} s of dense "
        "float16 matmuls (4096 x 4096, the GPU probe's; the same shape, dtype and length for "
        "every one of them, which brings the GPU's clock up from idle) and time the prompt on "
        "that cache right "
        f"after; llama.cpp runs llama-bench's prompt test at depths 0 and {context}, one "
        f"repetition each and no warm-up run, sleeping {cool} s before each test, and keeps "
        "the second (the first is the warm-up; the second runs in a fresh context of the same "
        "loaded model, its pipelines already compiled, on llama-bench's random tokens): its "
        "work right before its timed prompt is its own untimed fill of the context, not the "
        "burst, which nothing can run inside llama-bench. Each clock-up ended no more than "
        f"{FULL_CLOCK_MARGIN:g} P-states below the probe's full-clock level (for Transformers "
        "and mlx-lm the burst's last quarter second, which the engine reads itself around "
        "that part alone; for llama.cpp the prompt's first second from the monitor's "
        "samples, as its clock-up is its own fill inside llama-bench, too short for a window "
        "at its end, which would reach back into the idle sleep). The "
        "full-clock level is the probe burst's last half second"
        + (f": P{', '.join(f'{x:.2f}' for x in fulls)}" if fulls else "")
        + ". Median first-second P-state of the timed prompts, against the same engine's "
        "first timed prompt's own first second in the run directories (where not recorded, "
        "the first second of its timed prompts together; warm"
        + (
            f", on a different prompt: the first 2048 tokens into an empty cache, where the "
            f"prefill-only run's follow a {context}-token context"
            if context
            else ""
        )
        + "; a prompt's own first second is the workload's, which the clock-up check does "
        "not judge)"
        + (": " + "; ".join(starts) if starts else ": not recorded")
        + "."
        + (
            f" More than {COLD_START_MARGIN:g} P-states below its warm start (a difference "
            "to look into: a clock that fell between the clock-up and the prompt, or the "
            "prompts' own difference): "
            + "; ".join(cold)
            + ". Where a listed engine's clock fell, its prompt ran slower and its own speedup "
            "over stock reads lower; where stock's fell, the engines' read higher; where both "
            "are listed, their relative slowdowns decide the net direction."
            if cold
            else (
                f" No engine started more than {COLD_START_MARGIN:g} P-states below its warm "
                "start."
                if compared
                else ""
            )
        )
        + (f" Not counted: {'; '.join(failed)}." if failed else "")
    )


def prefill_start_text(
    p: dict[str, Any], u: dict[str, Any], more: tuple[str, ...] = ()
) -> str:
    """A re-timed prefill's prompt start, with its warm start when the run directory has it
    and the ``more`` parts, in one parenthesis."""
    parts = [
        *(
            [f"warm P{u['warm_start_pstate']:.2f}"]
            if u.get("warm_start_pstate") is not None
            else []
        ),
        *more,
    ]
    return (
        f"{p['check']['model']} {ENGINE_NAMES[u['engine']]} P{u['start_pstate']:.2f}"
        + (f" ({'; '.join(parts)})" if parts else "")
    )


def cold_prefill_starts(per: list[dict[str, Any]]) -> list[str]:
    """The re-timed prefills whose prompt started more than ``COLD_START_MARGIN`` P-states
    below the same engine's warm start on the same checkpoint (the run directory's empty-cache
    prompt): a difference to look into, as a clock that fell between the clock-up and the
    prompt, which the post-check would not see, would show here.  Each with its warm start,
    its burst's end and gap to the prompt (burst engines) and its median prompt seconds."""
    return [
        prefill_start_text(
            p,
            u,
            tuple(
                x
                for x in (
                    f"burst end P{u['clock_up_end']:.2f}, "
                    f"{u['clock_up_gap_s'] * 1000:.0f} ms before the prompt"
                    if u.get("clock_up_end") is not None
                    and u.get("clock_up_gap_s") is not None
                    else "",
                    f"prompt {u['prompt_s']:.3f} s"
                    if u.get("prompt_s") is not None
                    else "",
                )
                if x
            ),
        )
        for p in per
        if p.get("prefill_run")
        for u in p["first_rep_capped"]
        if u.get("start_pstate") is not None
        and u.get("warm_start_pstate") is not None
        and u["start_pstate"] < u["warm_start_pstate"] - COLD_START_MARGIN
    ]


def first_rep_capped_text(per: list[dict[str, Any]]) -> str:
    """The appendix's line on the first prefill repetitions that ran partly under a thermal cap
    (``first_rep_capped``), and the engines it could not judge."""
    listed, unjudged = [], []
    for p in per:
        for u in p["first_rep_capped"]:
            what = f"{p['check']['model']} {ENGINE_NAMES[u['engine']]} {u['label']}"
            if u["listed"]:
                listed.append(
                    f"{what}: median share {u['share']:.0%} over {u['rounds']} "
                    f"round{'s' if u['rounds'] != 1 else ''} (median {u['capped_s']:.2f} s "
                    f"capped, median repetition {u['seconds']:.2f} s)"
                )
            elif not u["rounds"]:
                unjudged.append(what)
    cooled = any(p.get("prefill_run") for p in per)
    return (
        "First prefill repetitions under a thermal cap (each counted unit's first timed "
        "repetition, the one prefill is taken at"
        + (
            "; for the checkpoints under Prefill re-timed, the prefill-only run's one timed "
            "repetition"
            if cooled
            else ""
        )
        + f"; listed from a median {CAPPED_SHARE:.0%} of "
        "its seconds capped over the counted rounds with a span and a cap reading, estimated "
        "from the GPU samples overlapping it; a capped repetition runs slower than at full "
        "clocks, so a capped "
        "stock repetition raises the engines' speedups over stock and a capped engine "
        "repetition lowers its own): "
        + ("; ".join(listed) if listed else "none")
        + (
            f"; not judged (no span or cap reading): {', '.join(unjudged)}"
            if unjudged
            else ""
        )
        + "."
    )


def ended_hot_text(per: list[dict[str, Any]]) -> str:
    """The appendix's line on the counted units that ended with the thermal state not nominal
    (``ended_hot``): by checkpoint, engine and round, with its prefill repetitions' first-second
    P-states against the probe."""
    parts = []
    for p in per:
        for u in p["ended_hot"] + p.get("phase_ended_hot", []):
            starts = "; ".join(
                f"{label} P" + ", ".join(f"{s:.2f}" for s in ss if s is not None)
                for label, ss in u["rep_starts"].items()
                if ss
            )
            ends = "; ".join(
                f"{label} clock-up end P"
                + ", ".join(f"{s:.2f}" for s in ss if s is not None)
                for label, ss in (u.get("clock_up_ends") or {}).items()
                if ss
            )
            parts.append(
                f"{p['check']['model']} {ENGINE_NAMES[u['engine']]}, round {u['round']}"
                + (f" of the {u['run']}-only run" if u.get("run") else "")
                + f" (ended {u['thermal_end']}; "
                + (
                    "; ".join(x for x in (starts, ends) if x)
                    or "no prefill repetitions"
                )
                + (f", probe P{u['probe']:.2f}" if u["probe"] is not None else "")
                + (
                    f", full-clock level P{u['full_clock']:.2f}"
                    if ends and u.get("full_clock") is not None
                    else ""
                )
                + ")"
            )
    return (
        "Counted units that ended with the thermal state not nominal (each timed prefill "
        f"repetition started within {PROBE_MARGIN:g} P-state of the probe; a prefill-only "
        f"run's clock-up ended no more than {FULL_CLOCK_MARGIN:g} P-states below its "
        "full-clock level): " + ("; ".join(parts) if parts else "none") + "."
    )


def long_forward_text(per: list[dict[str, Any]], rule: float) -> str:
    """The appendix's line on where the long-forward rule (``rule`` seconds) ran cooldowns in
    the counted rounds."""
    parts = []
    for p in per:
        by: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for t in p["long_forward"]["triggered"]:
            by.setdefault((t["engine"], t["label"]), []).append(t)
        for (engine, label), ts in by.items():
            n = sum(t["cooldowns"] for t in ts)
            parts.append(
                f"{p['check']['model']} {ENGINE_NAMES[engine]} {label}: {n} "
                f"cooldown{'s' if n != 1 else ''} in round{'s' if len(ts) != 1 else ''} "
                + ", ".join(str(t["round"]) for t in ts)
                + (
                    " (each a cooldown before a timed repetition that engines whose forwards "
                    "stay under the rule do not get, which favors this engine)"
                    if label.startswith("pp")
                    else ""
                )
            )
    return (
        f"Long-forward cooldowns (a timed forward after a forward over {rule:g} s): "
        + ("; ".join(parts) if parts else "none in the counted rounds")
        + "."
    )


def msl_identity_text(identity: dict[str, Any]) -> str:
    """The appendix's sentence for an MSL-identity record: {"heads": [Helion heads], "kernels":
    how many tuned kernels were rendered at every head, "differing": the ones whose MSL differs,
    "how": how they were rendered, "file": where the record and the MSL are}."""
    differing = identity.get("differing") or []
    return (
        f"MSL identity: {identity['kernels']} tuned kernels of the earlier directories' "
        f"checkpoints rendered at Helion {' and '.join(h[:9] for h in identity['heads'])} "
        f"({identity['how']}): "
        + (
            f"{len(differing)} differ ({', '.join(differing)})"
            if differing
            else "every one's MSL is identical"
        )
        + f"; {identity['file']}."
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


# What every run directory of one report must have recorded, and recorded alike: the protocol,
# the machine and the Python side (a directory's Helion head is its own).
PROTOCOL_KEYS = (
    "rounds",
    "reps",
    "decode_warm",
    "verify_warm",
    "foreign_limits",
    "machine_id",
    "python",
    "torch",
)


# The protocol keys of rules a run from before them lacks (None): such a directory joins one with
# the rule only where it would not have changed anything (``rule_problem``).
RULE_KEYS = ("long_forward_s", "end_state_by_post_check")
# The pins every run directory of one report must share: only the Helion head may differ.
SHARED_PINS = ("hub", "llama_cpp", "versions", "stock_kernels", "text")
# The keys an MSL-identity record holds (``msl_identity_text``).
IDENTITY_KEYS = ("heads", "kernels", "differing", "how", "file")


def protocol(settings: dict[str, Any]) -> dict[str, Any]:
    """A run's protocol keys, a missing decode warm-up as the one untimed repetition it was."""
    req = settings["request"]
    return {k: req.get(k, 1 if k == "decode_warm" else None) for k in PROTOCOL_KEYS}


def load_runs(t4s: list[Path]) -> list[tuple[Path, dict[str, Any]]]:
    """Each run directory with its settings.  With several, refuses a checkpoint two directories
    hold, a directory whose protocol (``PROTOCOL_KEYS``) is unrecorded or differs from the
    first's, and one whose pins other than its Helion head (``SHARED_PINS``) differ."""
    runs = [(t4, json.loads((t4 / "settings.json").read_text())) for t4 in t4s]
    for t4, settings in runs:
        if settings["request"].get("prefill_only"):
            raise ValueError(
                f"{t4} is a prefill-only run: it holds prefill rows alone, which join a run "
                "directory's only as its prefill rows (--prefill-run)"
            )
    if len(runs) == 1:
        return runs
    held: dict[str, Path] = {}
    for t4, settings in runs:
        for name in settings["request"]["checkpoints"]:
            if name in held:
                raise ValueError(f"{name} is in both {held[name]} and {t4}")
            held[name] = t4
        unknown = [k for k, v in protocol(settings).items() if v is None]
        if unknown:
            raise ValueError(f"{t4} does not record {', '.join(unknown)}")
    for k in RULE_KEYS:
        values = {s["request"].get(k) for _, s in runs} - {None}
        if len(values) > 1:
            raise ValueError(f"run directories with different {k}: {values}")
    first = runs[0][1]
    for t4, settings in runs[1:]:
        differ = [k for k, v in protocol(settings).items() if v != protocol(first)[k]]
        differ += [k for k in SHARED_PINS if settings.get(k) != first.get(k)]
        if differ:
            raise ValueError(
                f"{t4} measured with another protocol or pins than {runs[0][0]}: "
                + ", ".join(differ)
            )
    return runs


def rule_problem(heads: list[dict[str, Any]]) -> str | None:
    """Why run directories from before the long-forward or the end-state rule cannot join one
    with it: a counted prefill or verify forward of theirs over the rule's seconds (the rule
    would have triggered there), or a counted unit of theirs that ended with the thermal state
    not nominal (before the end-state rule such a unit was spoiled, so none should count)."""
    rule = next(
        (h["long_forward"]["rule_s"] for h in heads if h["long_forward"]["rule_s"]),
        None,
    )
    end_rule = any(h["end_state"]["rule"] for h in heads)
    for h in heads:
        lf = h["long_forward"]
        if rule is not None and lf["rule_s"] is None and lf["longest_s"] > rule:
            return (
                f"{h['dir']} has no long-forward rule, and its {lf['where']} forward of "
                f"{lf['longest_s']:.2f} s is over the rule's {rule:g} s"
            )
        if end_rule and not h["end_state"]["rule"] and h["end_state"]["ended_hot"]:
            return (
                f"{h['dir']} has no end-state rule, and {h['end_state']['ended_hot']} of its "
                "counted units ended with the thermal state not nominal"
            )
    return None


def helion_tree(head: str) -> str | None:
    """The tree of ``helion/`` at commit ``head``, the compiler a run directory's kernels came
    from, read from this checkout's repository; None when the repository lacks the commit."""
    got = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{head}:helion"],
        cwd=Path(__file__).resolve().parents[4],
        capture_output=True,
        text=True,
        check=False,
    )
    return got.stdout.strip() or None if got.returncode == 0 else None


def other_compiler(head: str, last: str) -> bool:
    """Whether a directory at Helion ``head`` ran another compiler than one at ``last``:
    another commit whose ``helion/`` tree differs, or is unknown (``helion_tree``).  Commits
    that differ outside ``helion/`` render the same MSL."""
    if head == last:
        return False
    tree = helion_tree(head)
    return tree is None or tree != helion_tree(last)


def kernel_configs(t4: Path, checkpoints: list[str]) -> set[tuple[str, str, str]]:
    """The Helion configs a run directory's units could run, as (cache file, key, config):
    every key of its hub cache (``hub-cache/``), seeded from an earlier run or tuned, and every
    key its checkpoints' tune units added.  A config is its canonical JSON, so the same config
    under the same key in two directories (a cache seeded from another run's) counts once in
    their union, and another config under that key counts apart; a tuned key the cache does
    not hold counts apart for its directory.  Refused (ValueError): a directory without a hub
    cache or without a config, a cache file that does not read as a JSON object, or a cache
    that lacks keys the run's own inventory of it records (``CACHE_INVENTORY``)."""
    root = t4 / "hub-cache"
    if not root.is_dir():
        raise ValueError(f"{t4} has no hub cache to count its kernels from")
    cache: dict[tuple[str, str], str] = {}
    for path in sorted(root.rglob("*.json")):
        try:
            keys = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            raise ValueError(f"{path} does not read: {error}") from error
        if not isinstance(keys, dict):
            raise ValueError(f"{path} is not a JSON object of configs")
        rel = str(path.relative_to(root))
        for k, v in keys.items():
            cache[rel, k] = json.dumps(v, sort_keys=True)
    configs = {(f, k, c) for (f, k), c in cache.items()}
    for name in checkpoints:
        path = unit_path(t4, {"checkpoint": name, "phase": "tune", "engine": "helion"})
        rec = json.loads(path.read_text()) if path.exists() else {}
        tuned = (rec.get("result") or {}).get("tuned") or {}
        configs |= {
            (f, k, cache.get((f, k)) or f"a config {t4}'s cache lacks")
            for f, keys in tuned.items()
            for k in keys
        }
    if not configs:
        raise ValueError(f"{t4}'s hub cache holds no configs")
    # The run's own inventory of its cache (a run from before it has none to compare with).
    inventory = t4 / CACHE_INVENTORY
    if inventory.exists():
        recorded = {
            (f, k)
            for f, keys in json.loads(inventory.read_text()).items()
            for k in keys
        }
        if missing := recorded - set(cache):
            raise ValueError(
                f"{t4}'s hub cache lacks {len(missing)} of the configs its run recorded "
                f"({CACHE_INVENTORY})"
            )
    return configs


def identity_problem(
    identity: dict[str, Any], heads: list[str], earlier_kernels: int
) -> str | None:
    """Why an MSL-identity record cannot join run directories at ``heads``: keys missing, heads
    it does not cover, fewer kernels rendered than the earlier directories could run
    (``earlier_kernels``: the configs of the directories whose compiler is not the last
    directory's, ``other_compiler``), or kernels whose MSL differs."""
    missing = [k for k in IDENTITY_KEYS if k not in identity]
    if missing:
        return f"the MSL-identity record lacks {', '.join(missing)}"
    if not isinstance(identity["heads"], list) or not isinstance(
        identity["differing"], list
    ):
        return "the MSL-identity record's heads and differing must be lists"
    uncovered = sorted(set(heads) - set(identity["heads"]))
    if uncovered:
        return f"the MSL-identity record does not cover Helion {', '.join(uncovered)}"
    kernels = identity["kernels"]
    if (
        not isinstance(kernels, int)
        or isinstance(kernels, bool)
        or kernels < max(1, earlier_kernels)
    ):
        return (
            f"the MSL-identity record rendered {kernels!r} kernels; the earlier directories "
            f"could run {earlier_kernels}"
        )
    if identity["differing"]:
        return "the MSL-identity record has kernels whose MSL differs: " + ", ".join(
            identity["differing"]
        )
    return None


def run_heads(t4: Path, settings: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """A run directory's own record: its checkpoints, Helion head, hub cache seed and GPU probe,
    with the hub, llama.cpp and versions it shares with the report's other directories."""
    probe_path = t4 / "gpu_probe.json"
    return {
        "dir": str(t4),
        # The same directory relative to the summary's own directory (``out_dir``), for checks
        # made from another working directory, without publishing a local absolute path.
        "path": os.path.relpath(t4.resolve(), out_dir.resolve()),
        "checkpoints": settings["request"]["checkpoints"],
        "helion_head": settings["request"]["helion_head"],
        "hub": settings["hub"]["commit"],
        "llama_cpp": {k: settings["llama_cpp"][k] for k in ("tag", "commit")},
        "versions": settings["versions"],
        "hub_cache_seed": settings.get("hub_cache_seed"),
        "probe": json.loads(probe_path.read_text()) if probe_path.exists() else None,
        # What tells the directory's Mac and Python side apart (its machine id stays
        # unpublished), for the report step's check of a summary against its own run.
        "python": settings["request"].get("python"),
        "torch": settings["request"].get("torch"),
        "chip": settings.get("chip"),
        # The run's long-forward rule (None before it); ``reduce`` turns it into
        # ``long_forward`` with the directory's longest counted forward.
        "long_forward_s": settings["request"].get("long_forward_s"),
        # The run's end-state rule (None before it); ``reduce`` turns it into ``end_state``.
        "end_state_by_post_check": settings["request"].get("end_state_by_post_check"),
    }


def reduce(
    t4s: Path | list[Path],
    out_dir: Path,
    msl_identity: Path | None = None,
    verify_runs: list[Path] | None = None,
    prefill_runs: list[Path] | None = None,
) -> dict[str, Any]:
    """The report's summary of one run directory or of several, whose checkpoints differ and
    whose protocol is the same (``load_runs``); ``msl_identity``: a JSON record that the
    checkpoints of the earlier directories render the same MSL at every directory's Helion
    head, cited in the appendix; ``verify_runs`` and ``prefill_runs``: verify-only and
    prefill-only run directories whose rows of that phase replace those of their checkpoints
    (``load_phase_runs``, ``with_phase_run``)."""
    runs = load_runs(t4s if isinstance(t4s, list) else [t4s])
    t4, settings = runs[0]
    overrides = {
        "verify": load_phase_runs(verify_runs or [], runs, "verify"),
        "prefill": load_phase_runs(prefill_runs or [], runs, "prefill"),
    }

    def checkpoint(d: Path, n: str) -> dict[str, Any]:
        p = reduce_checkpoint(d, n)
        for phase, by in overrides.items():
            if n in by:
                p = with_phase_run(p, d, n, by[n][0], out_dir, phase)
        return p

    per = [checkpoint(d, n) for d, s in runs for n in s["request"]["checkpoints"]]
    identity = json.loads(msl_identity.read_text()) if msl_identity else None
    if msl_identity and not isinstance(identity, dict):
        raise ValueError(
            f"{msl_identity} does not hold an MSL-identity record (a JSON object)"
        )
    heads = [run_heads(d, s, out_dir) for d, s in runs]
    for h in heads:
        mine = [p["long_forward"] for p in per if p["checkpoint"] in h["checkpoints"]]
        top = max(mine, key=operator.itemgetter("longest_s"), default=None)
        h["long_forward"] = {
            "rule_s": h.pop("long_forward_s"),
            "longest_s": top["longest_s"] if top else 0.0,
            "where": top["where"] if top else None,
            "timed_only": any(lf["timed_only"] for lf in mine),
            "cooldowns": sum(t["cooldowns"] for lf in mine for t in lf["triggered"]),
        }
        h["end_state"] = {
            "rule": bool(h.pop("end_state_by_post_check")),
            "ended_hot": sum(
                len(p["ended_hot"]) for p in per if p["checkpoint"] in h["checkpoints"]
            ),
        }
    if len(heads) > 1 and (problem := rule_problem(heads)):
        raise ValueError(problem)
    phase_heads: dict[str, list[dict[str, Any]]] = {}
    for phase, by in overrides.items():
        phase_heads[phase] = []
        seen_dirs: set[str] = set()
        for d, s in by.values():
            if str(d) in seen_dirs:
                continue
            seen_dirs.add(str(d))
            h = run_heads(d, s, out_dir)
            for k in ("long_forward_s", "end_state_by_post_check"):
                h.pop(k)
            phase_heads[phase].append(
                {
                    **h,
                    PHASE_ONLY[phase]: True,
                    "head_note": s["request"].get("head_note"),
                    **(
                        {
                            "prefill_cool_s": s["request"].get("prefill_cool_s"),
                            "prefill_depth": s["request"].get("prefill_depth"),
                            "clock_up_s": s["request"].get("prefill_clock_up_s"),
                        }
                        if phase == "prefill"
                        else {}
                    ),
                }
            )
    verify_heads, prefill_heads = phase_heads["verify"], phase_heads["prefill"]
    probe = heads[0]["probe"]
    distinct = sorted({h["helion_head"] for h in heads + verify_heads + prefill_heads})
    # The kernels the record has to cover: every config the directories, verify-only ones
    # included, whose Helion compiler is not the last run directory's could run
    # (``kernel_configs``: seeded or tuned).
    last = heads[-1]["helion_head"]
    earlier_kernels = len(
        {
            config
            for h in heads + verify_heads + prefill_heads
            if other_compiler(h["helion_head"], last)
            for config in kernel_configs(Path(h["dir"]), h["checkpoints"])
        }
    )
    problem = (
        identity_problem(identity, distinct, earlier_kernels)
        if identity is not None
        else "run directories at different Helion heads join only with an MSL-identity record "
        "(--msl-identity)"
        if len(distinct) > 1
        else None
    )
    if problem:
        raise ValueError(problem)
    rows = [r for p in per for r in p["rows"]]
    summary = {
        "markdown": markdown(
            settings, per, probe, heads, identity, verify_heads, prefill_heads
        ),
        "helion_commit": settings["request"]["helion_head"],
        # Each run directory's checkpoints and heads (one entry for a single directory).
        "runs": heads,
        # The verify-only and prefill-only run directories whose rows of that phase replace
        # their checkpoints'.
        "verify_runs": verify_heads,
        "prefill_runs": prefill_heads,
        "prefill_cold_starts": cold_prefill_starts(per),
        "msl_identity": identity,
        "decode_rule": DECODE_RULE,
        "check_paths": CHECK_PATHS,
        "definition_gate": DEFINITION_GATE,
        "check_notes": check_notes([p["check"] for p in per], settings),
        "pins": {
            "checkpoints": {k: v for _, s in runs for k, v in s["checkpoints"].items()},
            "llama_cpp": settings["llama_cpp"],
            "hub": settings["hub"],
            "stock_kernels": settings.get("stock_kernels"),
            # One directory's seed; with several, each directory's (runs).
            "hub_cache_seed": settings.get("hub_cache_seed")
            if len(runs) == 1
            else None,
            "versions": settings["versions"],
            "text": settings["text"],
        },
        "numbers": {
            "rows": rows,
            "checks": {p["checkpoint"]: p["check"] for p in per},
            # Every timing unit's attempts with their diagnostics (spoiled ones included).
            "units": {p["checkpoint"]: p["units"] for p in per},
            # Units with high foreign CPU against the rest (``foreign_effect``).
            "foreign_effect": {p["checkpoint"]: p["foreign_effect"] for p in per},
            # Each engine's GPU clock over its decode windows (``decode_clocks``).
            "decode_clocks": {p["checkpoint"]: p["decode_clocks"] for p in per},
            # The engines' decode tokens against stock Transformers' (``decode_tokens``).
            "decode_tokens": {p["checkpoint"]: p["decode_tokens"] for p in per},
            # Each checkpoint's longest counted prefill or verify forward and where the
            # long-forward rule ran cooldowns (``long_forwards``).
            "long_forward": {p["checkpoint"]: p["long_forward"] for p in per},
            # Each checkpoint's first prefill repetitions under a thermal cap
            # (``first_rep_capped``).
            "first_rep_capped": {p["checkpoint"]: p["first_rep_capped"] for p in per},
            # Each checkpoint's verify forwards under a thermal cap, from the run its verify
            # rows come from (``verify_capped``).
            "verify_capped": {p["checkpoint"]: p["verify_capped"] for p in per},
            # Reference engines below stock Transformers, to be looked at (``below_stock``).
            "below_stock": [
                {
                    k: r[k]
                    for k in ("checkpoint", "label", "engine", "speedup", "status")
                }
                for r in below_stock(per)
            ],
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
