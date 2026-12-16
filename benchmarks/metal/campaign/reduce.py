"""Reduce a campaign's cell records into the report's tables.

usage: python -m benchmarks.metal.campaign.reduce [--t1 DIR] [--t1-rerun DIR]...
           [--t2 DIR] [--roof JSONL] [--previous-t1 DIR] [--previous-t2 DIR]
           --out DIR

--t1-rerun takes a later run's Track 1 directory whose cells replace the same
cells of --t1 (``join_reruns`` says when it refuses).

Speedup per cell and baseline, baseline / helion (> 1: Helion faster): in
dual-regime records (the default), the baseline's time over Helion's, each
the median of its block values in its faster regime for that metric; in
single-regime records (and the per-regime columns), the median of the paired
block ratios over clean blocks.  The metrics:

  issue  latency per call (call-to-completion): from the host call to the
         GPU's end of the call's last command buffer, so Python, launch and
         GPU time together (the report's headline metric);
  gpu    GPU time per call: the Metal command-buffer span of one call
         (shown beside latency, to separate kernel quality from launch cost);
  wall   synchronized wall time of one call: latency plus how late the
         runtime's wait notices that the GPU finished, which differs
         between PyTorch and MLX and is no kernel's doing (shown in the
         suite aggregates, with the measured wake-up times).

Operator summaries: geometric mean over shapes, exact min/max, count >= 1.00
and the denominator.  Suite aggregates under the legacy mapping (native MLX,
llama.cpp b13311's kernels for Q6_K, and for RoPE mx.fast.rope: Track 1's own MLX
arm from manifest llm-4 on; for earlier records, whose Track 1 arm is
composed ops, Track 2's rope_fast cells when Track 2 timed them) and the
compiled-chain mapping (mx.compile for the operators MLX writes as composed
ops).
Supplementary cells (KERNEL:@...) never enter operator or suite aggregates.
OUT/columns.md documents the CSV columns.

``--previous-t1`` / ``--previous-t2`` name an earlier snapshot to compare
against (the November 2026 M5 report's ``report_tip`` directory of
``agg_<run>.json`` files, and its Track 2 audit directory); cells that moved
by more than 10 % are listed for triage.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import operator
from pathlib import Path
import re
import statistics
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable

from ..manifest import VERSION
from .protocol import block_value
from .protocol import iqr_over_median
from .protocol import timing_status
from .roofline import roof_record

if TYPE_CHECKING:
    from collections.abc import Iterable

HANDWRITTEN = (
    "q6k_matmul",
    "decode_attention",
    "layer_norm-bwd",
    "qmm_affine4",
    "int4_gemm",
    "rms_norm-bwd",
    "flash_attention",
    "rms_norm",
    "welford",
    "qmv_affine4",
    "gemm",
    "softmax",
    "layer_norm",
)
# Operators whose MLX arm is MLX's composed library ops, not one kernel and not
# a chain mx.compile fuses: grouped_gemm (concatenate, then one matmul) and
# cross_entropy (mlx.nn.losses.cross_entropy), 5 kernels per call each.
COMPOSED = ("grouped_gemm", "cross_entropy")
# Operators MLX writes as composed ops (no single hand-written kernel).
CHAINS = (
    "jsd",
    "kl_div",
    "gdn_fwd_h",
    "mamba2_chunk_scan",
    "mamba2_chunk_state",
    "qk_norm_rope",
    "rms_norm_add_rms_norm",
)
FIG5_CHAINS = ("gdn_fwd_h", "mamba2_chunk_scan", "jsd", "kl_div")
BASELINES = ("mlx", "mlx_compile", "torch_eager", "torch_compile")
# Every metric is reduced (CSV columns in this order); the report presents
# REPORT_METRICS in its order, latency first.
METRICS = ("gpu", "issue", "wall")
REPORT_METRICS = ("issue", "gpu", "wall")
REGIMES = ("hold", "handoff")
# Per-provider record fields of each metric: median, clean-block values, regime.
FIELDS = {
    "wall": ("median_ms", "block_ms", "wall_regime"),
    "gpu": ("gpu_median_ms", "gpu_block_ms", "gpu_regime"),
    "issue": ("issue_median_ms", "issue_block_ms", "issue_regime"),
}
# Per-baseline ratio fields of each metric in a record's summary.ratios.
RATIO_FIELDS = {"wall": "median", "gpu": "gpu_median", "issue": "issue_median"}
# Per-slot fields of each metric in a timing block (protocol.block_value).
SLOT_KEYS = {"wall": "median_wall_ms", "gpu": "gpu_span_ms", "issue": "issue_end_ms"}
OLD_CHANGED = {
    "gemm",
    "grouped_gemm",
    "int4_gemm",
    "flash_attention",
    "decode_attention",
    "gdn_fwd_h",
    "mamba2_chunk_scan",
    "mamba2_chunk_state",
    "qmm_affine4",
    "q6k_matmul",
    "cross_entropy",
}
TRIAGE = 0.10

COLUMNS_MD = """\
# CSV columns

Speedups are baseline / Helion (> 1: Helion faster). Times are milliseconds
per call: the median, over a cell's clean blocks, of a provider's block
values (the geometric mean of its two slot medians). In dual-regime records
(both GPU-clock regimes) each provider's time comes from its faster regime,
per metric, and `<b>_<metric>` divides the baseline's time by Helion's; the
single-regime columns `<b>_<metric>_hold` / `_handoff` (and every speedup of
a single-regime record) are the median of the paired block ratios. `<p>` is a provider (helion, mlx, mlx_compile, torch_eager,
torch_compile; helion_aa / mlx_aa are A/A arms), `<b>` a baseline.

Three metrics per call:

- `issue`: latency per call (call-to-completion), from the host call to the
  GPU's end of the call's last command buffer: Python, launch and GPU time
  together. The report's headline metric ("latency").
- `gpu`: GPU time per call, the span of the call's Metal command buffers on the
  GPU's clock. Shown beside latency, to separate kernel quality from launch cost.
- `wall`: synchronized wall time of one call (host call to the return of the
  runtime's synchronize: torch.mps.synchronize for Helion and the PyTorch
  arms in the operator suite, mx.eval for MLX and for every arm of the model
  patterns). Per call it equals `issue` plus the wake-up below. Shown in the
  report's suite aggregates.

Columns (t1_cells.csv, t2_cells.csv):

| column | meaning |
|---|---|
| `<p>_gpu_ms`, `<p>_issue_ms`, `<p>_wall_ms` | provider's time per call by each metric |
| `<p>_wake_ms` | synchronize return minus the GPU's end of the call's last command buffer (wake-up of the runtime's wait) |
| `<b>_gpu`, `<b>_issue`, `<b>_wall` | speedup over baseline `<b>` by each metric |
| `<p>_gpu_regime`, `<p>_issue_regime`, `<p>_wall_regime` | GPU-clock regime the provider's figure comes from (hold or handoff; each provider in its faster regime per metric) |
| `<b>_<metric>_hold`, `<b>_<metric>_handoff` | speedup with both providers timed in that one regime |
| `<b>_wall_iqr`, `<b>_gpu_iqr` | block-ratio IQR / median (single-regime records with >= 4 blocks) |
| `helion_aa_<metric>`, `mlx_aa_<metric>` | A/A: the arm against the provider it repeats, block by block, in the provider's regime (`_blocks`: how many blocks) |
| `<b>_nominal_diag_wall`, `<b>_fair_diag_wall` | diagnostics for cells without enough clean blocks (synchronized wall) |
| `old_*`, `delta_vs_old`, `helion_ms_delta_vs_old` | November snapshot (wall latency of a back-to-back loop) and the change of the new latency speedup / Helion latency against it |
| `delta_vs_old_wall` | as `delta_vs_old`, with the new synchronized wall time |
| `<p>_compute_per_call`, `<p>_blits_per_call`, `<p>_kernels` | GPU work per call from the encoder hooks |
| `<p>_max_abs`, `<p>_max_rel`, `<p>_mismatches` | correctness check against the reference (unpoisoned call) |
| `<p>_max_abs_<gate>` | the same call against an operator's further reference (rope's `tables`: the product of the tables the table readers read, at FP32) |
| `helion_configs`, `helion_lowerings`, `helion_msl` | Helion's configs, matmul lowerings and MSL hashes |
| `status`, `reason`, `attempt`, `previous_status`, `attempt_history` | the cell's outcome (ok: enough clean blocks in every regime) and earlier attempts |
| `run_dir` | the later run's Track 1 directory a re-timed cell comes from (`--t1-rerun`); empty for the main run's |
| `dtype` | t1_cells.csv: the dtype the cell's record names (empty for a record from before its workload was built) |
| `manifest_version` | the suite definition that timed the cell (Track 1; empty in records before llm-4) |
| `regimes`, `clean_blocks`, `blocks_run`, `thermal_flagged_blocks`, `foreign_flagged_blocks` | the blocks a cell ran and why some did not count |
| `clean_block_dev`, `flagged_block_dev` | spread of the MLX wall ratio over clean blocks, and of flagged blocks against them |

Operator tables: `t1_operators_<mapping>_<metric>.csv` for metric issue, gpu
and wall (legacy mapping: MLX's native kernels, llama.cpp b13311 for Q6_K, and for
RoPE mx.fast.rope, Track 1's own arm from manifest llm-4 on, else Track 2's
when it ran, else MLX's composed ops; compiled_chain: mx.compile for the
composed-op operators).
"""


def gmean(xs: Iterable[float | None]) -> float | None:
    """Geometric mean of the positive values; None when there are none."""
    vals = [x for x in xs if x is not None and x > 0]
    return math.exp(sum(math.log(x) for x in vals) / len(vals)) if vals else None


def q(xs: list[float], f: float) -> float:
    s = sorted(xs)
    return s[int(round(f * (len(s) - 1)))]


# --- an earlier snapshot (the November 2026 report) -----------------------------


def old_t1(directory: Path | None) -> dict[str, dict[str, Any]]:
    """Per cell of the November 2026 M5 report (report_tip.py's selection):
    ``directory`` holds its ``agg_<run>.json`` files."""
    cells: dict[str, dict[str, Any]] = {}
    if directory is None:
        return cells
    for run in ("m5_4831", "m5_4831_llm", "m5_tip"):
        path = directory / f"agg_{run}.json"
        if not path.exists():
            continue
        fresh = run == "m5_tip"
        for c in json.loads(path.read_text())["run"]["cells"].values():
            if (c["kernel"] in OLD_CHANGED) == fresh:
                cells[f"{c['kernel']}:{c['index']}"] = {
                    "vs": c.get("vs", {}),
                    "helion_ms": (c["providers"].get("helion") or {}).get("latency_ms"),
                    "mlx_ms": (c["providers"].get("mlx") or {}).get("latency_ms"),
                    "run": run,
                }
    return cells


def old_t2(directory: Path | None) -> dict[str, float]:
    """Track 2 speedups of the November 2026 audit (GPU time over interleaved
    batches): ``directory`` holds attn/results.json, conv.json,
    gated_norm.json and rope_fast.json."""
    out: dict[str, float] = {}
    if directory is None:
        return out
    attn = directory / "attn/results.json"
    if attn.exists():
        for k, v in json.loads(attn.read_text()).items():
            case, rest = k.split("/")
            lp, sp = rest.split(",")
            out[f"{case}:{lp.split('=')[1]}x{sp.split('=')[1]}"] = v["speedup"]
    conv = directory / "conv.json"
    if conv.exists():
        for k, v in json.loads(conv.read_text()).items():
            out[f"conv:{k.split('=')[1]}"] = v["speedup"]
    gn = directory / "gated_norm.json"
    if gn.exists():
        for k, v in json.loads(gn.read_text()).items():
            name, t = k.split(" ")
            out[f"{'gnq' if name == 'qwen3_next' else 'gnn'}:{t.split('=')[1]}"] = v[
                "speedup"
            ]
    rf = directory / "rope_fast.json"
    if rf.exists():
        for v in json.loads(rf.read_text()).values():
            out[f"rope_fast:{v['hidden']}x{v['T']}"] = v["speedup"]
    return out


# --- new records ---------------------------------------------------------------------------


# Statuses a cell's timing record decides; reduce re-derives them with
# protocol.timing_status, so records written before its binding-constraint
# classification read the same.
TIMING_STATUSES = {"ok", "unavailable_thermal", "foreign_cpu", "deadline", "incomplete"}


def nominal_ratio(timing: dict[str, Any], base: str) -> tuple[float | None, int]:
    """Diagnostic: median block ratio over every nominal-nominal block,
    foreign-flagged ones included, and how many blocks that is."""
    rs = []
    for b in timing["blocks"]:
        if b["thermal_before"] == b["thermal_after"] == "nominal":
            h = [s["median_wall_ms"] for s in b["slots"] if s["provider"] == "helion"]
            m = [s["median_wall_ms"] for s in b["slots"] if s["provider"] == base]
            if len(h) == 2 and len(m) == 2:
                gm, gh = gmean(m), gmean(h)
                if gm and gh:
                    rs.append(gm / gh)
    return (statistics.median(rs) if rs else None), len(rs)


def fair_ratio(timing: dict[str, Any], base: str) -> float | None:
    """Diagnostic: median block ratio over matched fair-fair blocks."""
    rs = []
    for b in timing["blocks"]:
        if b["thermal_before"] == b["thermal_after"] == "fair":
            h = [s["median_wall_ms"] for s in b["slots"] if s["provider"] == "helion"]
            m = [s["median_wall_ms"] for s in b["slots"] if s["provider"] == base]
            if len(h) == 2 and len(m) == 2:
                gm, gh = gmean(m), gmean(h)
                if gm and gh:
                    rs.append(gm / gh)
    return statistics.median(rs) if rs else None


def aa_ratios(t: dict[str, Any], arm: str, base_name: str, metric: str) -> list[float]:
    """An A/A arm against the provider it repeats, block by block, over the
    clean blocks of the regime the provider's figure comes from (dual
    records), each ratio from one block that has both values."""
    base = t["summary"]["providers"].get(base_name) or {}
    regime = base.get(FIELDS[metric][2]) if t.get("summary_by_regime") else None
    out = []
    for b in t["blocks"]:
        if not b["clean"] or (regime is not None and b.get("regime") != regime):
            continue
        x = block_value(b, arm, SLOT_KEYS[metric])
        y = block_value(b, base_name, SLOT_KEYS[metric])
        if x and y:
            out.append(x / y)
    return out


def row_of(d: dict[str, Any], tune: dict[str, Any] | None) -> dict[str, Any]:
    cell = d.get("cell") or ""
    kernel, _, idx = cell.partition(":")
    row: dict[str, Any] = {
        "cell": cell,
        "kernel": kernel,
        "index": idx,
        "supplementary": idx.startswith("@"),
        "label": d.get("label") or d.get("shape") or "",
        "params": d.get("params") or {},
        "status": d.get("status"),
        "reason": d.get("reason") or d.get("error") or "",
        "tune_s": (tune or {}).get("tune_s"),
        "tune_status": (tune or {}).get("status"),
        "attempt": d.get("attempt", 1),
        "previous_status": d.get("previous_status"),
        "manifest_version": d.get("manifest_version"),
        # Track 1's records name it once their workload is built.
        **({"dtype": d["dtype"]} if "dtype" in d else {}),
    }
    provs = d.get("providers") or {}
    for name, rec in provs.items():
        if not isinstance(rec, dict):
            continue
        if "status" in rec:
            row[f"{name}_status"] = rec["status"]
        if rec.get("error"):
            row[f"{name}_error"] = rec["error"]
        disp = rec.get("dispatch")
        if disp:
            row[f"{name}_compute_per_call"] = disp["compute_per_call"]
            row[f"{name}_blits_per_call"] = disp["blits_per_call"]
            row[f"{name}_kernels"] = ";".join(
                f"{k}x{v:g}" for k, v in disp["names_per_call"].items()
            )
        chk = rec.get("check") or {}
        if chk:
            un = chk.get("unpoisoned") or {}
            # A check that failed before comparing an element (numel 0: a
            # wrong shape or dtype) has no maximum to report.
            row[f"{name}_max_abs"] = None if un.get("numel") == 0 else un.get("max_abs")
            row[f"{name}_max_rel"] = None if un.get("numel") == 0 else un.get("max_rel")
            row[f"{name}_mismatches"] = un.get("mismatches")
            for gate, g in (un.get("gates") or {}).items():
                row[f"{name}_max_abs_{gate}"] = (
                    None if g.get("numel") == 0 else g.get("max_abs")
                )
    lowers = sorted(
        {m["lowering"] for m in d.get("msl_compiled", []) + d.get("msl_exported", [])}
    )
    row["helion_lowerings"] = "+".join(lowers)
    row["helion_msl"] = ";".join(
        f"{m['kernel']}:{m['sha256'][:12]}"
        for m in d.get("msl_compiled", []) + d.get("msl_exported", [])
    )
    ev = (provs.get("helion") or {}).get("evidence") or {}
    row["helion_configs"] = " | ".join(k["config"] for k in ev.get("kernels", []))
    if d.get("config"):
        row["helion_configs"] = d["config"]
    t = d.get("timing")
    if t and row["status"] in TIMING_STATUSES:
        row["status"] = timing_status(t)
    if t:
        s = t["summary"]
        row["clean_blocks"] = t["clean_blocks"]
        row["blocks_run"] = len(t["blocks"])
        row["regimes"] = "+".join(t.get("regimes") or [])
        row["thermal_flagged_blocks"] = sum(
            1
            for b in t["blocks"]
            if b["thermal_before"] != "nominal" or b["thermal_after"] != "nominal"
        )
        row["foreign_flagged_blocks"] = sum(
            1 for b in t["blocks"] if (b.get("foreign") or {}).get("flag", True)
        )
        # Flagged blocks against the clean ones: |flagged ratio / clean median - 1|
        # and the clean blocks' own |ratio / median - 1|, for the MLX ratio.

        def block_ratio(b: dict[str, Any]) -> float | None:
            h = [x["median_wall_ms"] for x in b["slots"] if x["provider"] == "helion"]
            m = [x["median_wall_ms"] for x in b["slots"] if x["provider"] == "mlx"]
            gm, gh = gmean(m), gmean(h)
            return gm / gh if len(h) == 2 and len(m) == 2 and gm and gh else None

        clean_r = [r for r in (block_ratio(b) for b in t["blocks"] if b["clean"]) if r]
        flag_r = [
            r for r in (block_ratio(b) for b in t["blocks"] if not b["clean"]) if r
        ]
        if clean_r:
            med = statistics.median(clean_r)
            row["clean_block_dev"] = statistics.median(
                abs(r / med - 1) for r in clean_r
            )
            if flag_r:
                row["flagged_block_dev"] = statistics.median(
                    abs(r / med - 1) for r in flag_r
                )
        single = (
            (t.get("regimes") or [None])[0]
            if len(t.get("regimes") or []) == 1
            else None
        )
        for name, p in s["providers"].items():
            row[f"{name}_gpu_ms"] = p["gpu_median_ms"]
            row[f"{name}_issue_ms"] = p.get("issue_median_ms")
            row[f"{name}_wall_ms"] = p["median_ms"]
            row[f"{name}_wake_ms"] = p.get("wake_median_ms")
            # The regime each figure came from (dual records: each provider's
            # faster one per metric; single-regime records: that regime).
            for metric in METRICS:
                regkey = FIELDS[metric][2]
                if regkey in p:
                    row[f"{name}_{metric}_regime"] = p[regkey]
                elif single is not None:
                    row[f"{name}_{metric}_regime"] = single
        for name, r in s["ratios"].items():
            if name.endswith("_aa"):
                continue
            row[f"{name}_gpu"] = r["gpu_median"]
            row[f"{name}_issue"] = r.get("issue_median")
            row[f"{name}_wall"] = r["median"]
            row[f"{name}_wall_iqr"] = r["iqr_over_median"]
            gr = r["gpu_block_ratios"]
            if len(gr) >= 4:
                row[f"{name}_gpu_iqr"] = iqr_over_median(gr)
            # Both providers in one regime (dual records).
            for regime, rr in (r.get("by_regime") or {}).items():
                for metric in METRICS:
                    row[f"{name}_{metric}_{regime}"] = rr.get(RATIO_FIELDS[metric])
            if row["status"] == "unavailable_thermal":
                row[f"{name}_fair_diag_wall"] = fair_ratio(t, name)
            if row["status"] != "ok":
                row[f"{name}_nominal_diag_wall"], row["nominal_diag_blocks"] = (
                    nominal_ratio(t, name)
                )
        # A/A: an arm against the provider it aliases, block by block.
        for name in s["providers"]:
            if not name.endswith("_aa") or name[:-3] not in s["providers"]:
                continue
            for metric in METRICS:
                rs = aa_ratios(t, name, name[:-3], metric)
                if rs:
                    row[f"{name}_{metric}"] = statistics.median(rs)
                    row[f"{name}_{metric}_blocks"] = len(rs)
                    if len(rs) >= 4:
                        row[f"{name}_{metric}_iqr"] = iqr_over_median(rs)
    return row


def record_files(dirpath: Path | None) -> list[Path]:
    """A track directory's cell records (time/*.json), in file-name order."""
    if dirpath is None or not (dirpath / "time").exists():
        return []
    return sorted((dirpath / "time").glob("*.json"))


def cell_of(f: Path, d: dict[str, Any]) -> str:
    """A record's cell; a record written before supervisors filled it in (a
    worker that died early) is named by its file."""
    kernel, sep, rest = f.stem.partition("__")
    return str(d.get("cell") or (f"{kernel}:{rest}" if sep else f.stem))


def join_reruns(
    rows: list[dict[str, Any]], reruns: list[Path]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """``rows`` with every cell a later run re-timed taken from that run
    (``run_dir`` names it; a later directory wins), in cell-file order; per
    re-run directory the cells the result takes from it and every cell it
    holds; and why the join is refused, if it is:
    - a directory given twice, holding no Track 1 records or no suite cell
      (the campaign's ``run --cells`` re-times suite cells, with any
      supplementary ones beside them), or left with no cell (later
      directories re-time all of the cells it gave);
    - a re-timed cell the main run lacks, or that is another workload (a
      manifest change moved or changed it): another label or parameters than
      the cell's latest accepted record that names them, or another dtype
      than the cell's accepted records (``dtype_arm``: on the same arm for an
      operator of ``DTYPE_CHANGED``, whose change of arm changed its dtype, as
      q6k_matmul's float16 became float32 with llama.cpp b13311 at llm-5); a
      record from a worker that died before building its workload names
      none, and is not compared;
    - a re-timed cell that did not finish ok in place of one that did;
    - an operator with an ok suite cell re-timed, left with ok suite cells
      on more than one arm of a system (``VERSIONED_ARMS``) or at two
      dtypes, some re-timed on a later manifest and the rest not: its value
      would come from some of its shapes, or merge two baselines or
      workloads. The operators of ``CHECKED_IN_EVERY_RUN`` are checked so in
      any run, joined or not."""
    joined = {r["cell"]: r for r in rows}
    # What each cell times: the latest accepted record that names its
    # workload (the main run's, or a re-run's that passed against it), and
    # the dtype of its accepted records per arm. A record whose worker died
    # before building its workload is neither, so every re-timing is
    # compared with a workload.
    named = {r["cell"]: r for r in rows if r["label"]}
    dtypes = {(r["cell"], dtype_arm(r)): r.get("dtype") for r in rows if r["label"]}
    problems = []
    dirs: list[Path] = []
    gave: dict[str, int] = {}
    held: dict[str, list[str]] = {}
    for d in reruns:
        if d in dirs:
            problems.append(f"{d} is given twice")
            continue
        dirs.append(d)
        found = load_rows(d)
        if not found:
            problems.append(f"no Track 1 records in {d}")
        elif all(r["supplementary"] for r in found):
            problems.append(
                f"{d} holds no suite cell: re-time supplementary cells beside the "
                "suite cells of their run (run --cells t1=... --extra-cells t1=...)"
            )
        held[str(d)] = [r["cell"] for r in found]
        for r in found:
            was = joined.get(r["cell"])
            if was is None:
                problems.append(f"{r['cell']} in {d} is no cell of the main run")
                continue
            ref = named.get(r["cell"])
            arm = (r["cell"], dtype_arm(r))
            if (
                r["label"]
                and ref is not None
                and (
                    (r["label"], r["params"]) != (ref["label"], ref["params"])
                    or dtypes.get(arm, r.get("dtype")) != r.get("dtype")
                )
            ):
                problems.append(
                    f"{r['cell']} in {d} is another workload ({r['label']}, "
                    f"{r.get('dtype')}; the cell's: {ref['label']}, "
                    f"{dtypes.get(arm, ref.get('dtype'))})"
                )
                continue
            if was["status"] == "ok" and r["status"] != "ok":
                problems.append(
                    f"{r['cell']} in {d} is {r['status']}, in place of an ok record"
                )
                continue
            if r["label"]:
                named[r["cell"]] = r
                dtypes[arm] = r.get("dtype")
            joined[r["cell"]] = {**r, "run_dir": str(d)}
            gave[str(d)] = gave.get(str(d), 0) + 1
    order = sorted(joined, key=lambda c: c.replace(":", "__"))
    out = [joined[c] for c in order]
    retimed = {
        r["kernel"]
        for r in out
        if r.get("run_dir") and not r["supplementary"] and r["status"] == "ok"
    }
    for kernel in sorted(retimed | set(CHECKED_IN_EVERY_RUN)):
        cells = [
            r
            for r in out
            if r["kernel"] == kernel and not r["supplementary"] and r["status"] == "ok"
        ]
        pairs = {(arm_of(r), r.get("dtype")) for r in cells}
        if len(pairs) > 1:
            arms = len({a for a, _ in pairs})
            what = (
                f"{in_words(arms)} {ARM_SYSTEMS.get(kernel, 'MLX')} arms"
                if arms > 1
                else f"{in_words(len(pairs))} dtypes"
            )
            later = [r["cell"] for r in cells if r.get("run_dir")]
            problems.append(
                f"{kernel} would time {what}: "
                + (
                    f"{len(later)} of its {len(cells)} cells are re-timed "
                    f"({', '.join(later)})"
                    + (
                        " on another manifest than the rest; re-time all of them"
                        if len(later) < len(cells)
                        else "; re-time them on one manifest"
                    )
                    if later
                    else f"its {len(cells)} cells come from more than one suite "
                    "definition; re-time all of them on one"
                )
            )
    given = [
        {
            "dir": str(d),
            "cells": [r["cell"] for r in out if r.get("run_dir") == str(d)],
            "held": held[str(d)],
        }
        for d in dirs
    ]
    problems += [
        f"{g['dir']} is left with no cell: later directories re-time all of the "
        "cells it gave"
        for g in given
        if gave.get(g["dir"]) and not g["cells"]
    ]
    return out, given, problems


#: Operators a later manifest moved to another dtype together with an arm
#: change (q6k_matmul's float16 became float32 with llama.cpp b13311 at
#: llm-5): ``join_reruns`` compares their dtype within an arm, every other
#: operator's across its arms.
DTYPE_CHANGED = ("q6k_matmul",)


def in_words(n: int) -> str:
    """A small count, as join_reruns' refusals say it."""
    return {2: "two", 3: "three"}.get(n, str(n))


def dtype_arm(r: dict[str, Any]) -> int | None:
    """The arm within which ``join_reruns`` compares a record's dtype: its
    arm for an operator of ``DTYPE_CHANGED``, else one (None)."""
    return arm_of(r) if r["kernel"] in DTYPE_CHANGED else None


def arm_of(r: dict[str, Any]) -> int | None:
    """A record's arm for ``join_reruns``' arm and dtype checks: for a
    ``VERSIONED_ARMS`` operator, which of its arms the record times (a bool
    where it has two); for any other operator, one arm (None)."""
    arm = VERSIONED_ARMS.get(r["kernel"])
    return arm(r) if arm is not None else None


def load_rows(dirpath: Path | None) -> list[dict[str, Any]]:
    if dirpath is None or not (dirpath / "time").exists():
        return []
    tunes = {}
    for f in (dirpath / "tune").glob("*.json") if (dirpath / "tune").exists() else []:
        tunes[f.name] = json.loads(f.read_text())
    rows = []
    for f in record_files(dirpath):
        d = json.loads(f.read_text())
        d["cell"] = cell_of(f, d)
        row = row_of(d, tunes.get(f.name))
        # Earlier attempts, each classified by the binding constraint like
        # the current record (attempts written before that classification
        # carry their old label).
        history = []
        for a in sorted(
            (dirpath / "time" / "attempts").glob(f"{f.stem}.*.json"),
            key=lambda x: int(x.name.rsplit(".", 2)[1]),
        ):
            ad = json.loads(a.read_text())
            st = ad.get("status")
            if ad.get("timing") and st in TIMING_STATUSES:
                st = timing_status(ad["timing"])
            history.append(st)
        if history:
            row["attempt_history"] = history
            row["previous_status"] = history[-1]
        rows.append(row)
    return rows


def ok(r: dict[str, Any], base: str, metric: str) -> float | None:
    if r["status"] != "ok":
        return None
    return r.get(f"{base}_{metric}")


#: Track 1's q6k_matmul MLX arm, as an operator chart brackets it: llama.cpp
#: b13311's Q6_K kernels in records from manifest llm-5 on, ExecuTorch
#: 8c3f75df's port of llama.cpp's earlier kernels before, and both for a set
#: of records that mixes them.
Q6K_B13311 = "llama.cpp b13311"
Q6K_PORT = "llama.cpp (ExecuTorch port)"
Q6K_MIXED = "llama.cpp (b13311 and ExecuTorch port)"


def llm_version(row: dict[str, Any]) -> int:
    """The LLM operators' revision of the suite that timed a Track 1 row
    (``+llm-N`` in its manifest version; 0 for records without one)."""
    version = re.search(r"(?:^|\+)llm-(\d+)$", row.get("manifest_version") or "")
    return 0 if version is None else int(version[1])


def q6k_b13311(row: dict[str, Any]) -> bool:
    """Whether a Track 1 row comes from manifest llm-5 on, whose q6k_matmul
    MLX arm is llama.cpp b13311's Q6_K kernels."""
    return llm_version(row) >= 5


def from_llm6(row: dict[str, Any]) -> bool:
    """Whether a Track 1 row comes from manifest llm-6 on, whose rms_norm
    torch arms run ``F.rms_norm`` (eager; torch.compile compiles it), whose
    qk_norm_rope MLX arm writes its output without a copy, and whose 4-bit
    operators' torch arms run PyTorch's int4 matmul on its int4pack format at
    few rows (``ops/_int4pack.takes_kernel``; before, they dequantized the
    whole weight on every call at every row count)."""
    return llm_version(row) >= 6


def int4_gemm_arm(row: dict[str, Any]) -> int:
    """int4_gemm's torch arms in a Track 1 row: 0 before manifest llm-6 (the
    example's dequantize at every row count), 1 at llm-6 (in eager PyTorch's
    int4 kernel up to 64 rows and the mask-first unpack past them), 2 from
    llm-7 on (in eager the kernel up to 16 rows and the example's dequantize
    past them)."""
    return sum(llm_version(row) >= v for v in (6, 7))


def q6k_baseline(rows: list[dict[str, Any]]) -> str:
    """The q6k_matmul MLX arm ``rows`` timed, from each q6k_matmul row's
    manifest version (``Q6K_MIXED`` when they differ); without such rows,
    this checkout's (``manifest.VERSION``)."""
    arms = {q6k_b13311(r) for r in rows if r.get("kernel") == "q6k_matmul"}
    if not arms:
        arms = {q6k_b13311({"manifest_version": VERSION})}
    if len(arms) > 1:
        return Q6K_MIXED
    return Q6K_B13311 if arms == {True} else Q6K_PORT


def fast_rope(row: dict[str, Any]) -> bool:
    """Whether a Track 1 rope row's MLX arm is mx.fast.rope: records from
    manifest llm-4 on carry ``manifest_version``; earlier records time
    MLX's composed ops."""
    return bool(row.get("manifest_version"))


# The operators whose arm of some system a manifest version changed, and what
# tells the arms apart in a row: q6k_matmul's llama.cpp kernels (b13311 from
# llm-5 on), rope's mx.fast.rope (from llm-4 on), from llm-6 on
# (``from_llm6``) rms_norm's and the 4-bit operators' torch eager and
# torch.compile, and qk_norm_rope's MLX, and from llm-7 on int4_gemm's torch
# eager again (``int4_gemm_arm``).
VERSIONED_ARMS: dict[str, Callable[[dict[str, Any]], int]] = {
    "q6k_matmul": q6k_b13311,
    "rope": fast_rope,
    "rms_norm": from_llm6,
    "qk_norm_rope": from_llm6,
    "int4_gemm": int4_gemm_arm,
    "qmm_affine4": from_llm6,
    "qmv_affine4": from_llm6,
}
# The operators whose arms changed at manifest llm-6 or later. join_reruns
# checks their arms in any run, joined or not: a retry pass with later code
# (the supervisor's --only-retry) re-times some of their cells.
CHECKED_IN_EVERY_RUN = (
    "rms_norm",
    "qk_norm_rope",
    "int4_gemm",
    "qmm_affine4",
    "qmv_affine4",
)
# The system whose arm changed, for an operator of ``VERSIONED_ARMS`` whose
# change is not MLX's.
ARM_SYSTEMS = dict.fromkeys(
    ("rms_norm", "int4_gemm", "qmm_affine4", "qmv_affine4"), "torch"
)


def operator_table(
    rows: list[dict[str, Any]],
    mapping: dict[str, str],
    metric: str,
    rope: list[tuple[str, float]] | None = None,
) -> list[dict[str, Any]]:  # type: ignore[no-untyped-def]
    """Per operator, the speedups over ``mapping``'s MLX arm; ``rope``, when
    given, is RoPE's against mx.fast.rope (replacing Track 1's rope rows)."""
    by: dict[str, list[tuple[str, float]]] = {}
    for r in rows:
        if r["supplementary"]:
            continue
        k = r["kernel"]
        if k == "rope" and rope is not None:
            continue
        v = ok(r, mapping.get(k, "mlx"), metric)
        if v:
            by.setdefault(k, []).append((r["label"], v))
    if rope is not None:
        by["rope"] = rope
    out = []
    for k, vals in sorted(by.items()):
        xs = [v for _, v in vals]
        out.append(
            {
                "kernel": k,
                "baseline": "mx.fast.rope"
                if (k == "rope" and rope is not None)
                else mapping.get(k, "mlx"),
                "n": len(xs),
                "geomean": gmean(xs),
                "min": min(xs),
                "max": max(xs),
                "at_or_above_1": sum(1 for x in xs if x >= 1.0),
                "min_shape": min(vals, key=operator.itemgetter(1))[0],
                "max_shape": max(vals, key=operator.itemgetter(1))[0],
            }
        )
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                    for k, v in r.items()
                }
            )


def spread(values: Iterable[float | None]) -> dict[str, Any] | None:
    xs = [x for x in values if x is not None]
    if not xs:
        return None
    return {
        "n": len(xs),
        "median": statistics.median(xs),
        "min": min(xs),
        "max": max(xs),
        "p10": q(xs, 0.1),
        "p90": q(xs, 0.9),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Reduce a campaign's cell records into the report's tables."
    )
    ap.add_argument("--t1", type=Path)
    ap.add_argument(
        "--t1-rerun",
        type=Path,
        action="append",
        default=[],
        help="a later run's Track 1 directory whose cells replace the same cells "
        "of --t1 (repeatable; a later one wins)",
    )
    ap.add_argument("--t2", type=Path)
    ap.add_argument("--roof", type=Path, help="roofline.py's output")
    ap.add_argument(
        "--previous-t1", type=Path, help="earlier snapshot's Track 1 (agg_*.json)"
    )
    ap.add_argument("--previous-t2", type=Path, help="earlier snapshot's Track 2 audit")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    t1, reruns, problems = join_reruns(load_rows(args.t1), args.t1_rerun)
    if problems:
        raise SystemExit("reduce: REFUSED to join: " + "; ".join(problems))
    t2 = load_rows(args.t2)
    old1, old2 = old_t1(args.previous_t1), old_t2(args.previous_t2)
    for given, found in ((args.previous_t1, old1), (args.previous_t2, old2)):
        if given is not None and not found:
            raise SystemExit(f"reduce: no earlier snapshot's records in {given}")
    for r in t1:
        o = old1.get(r["cell"])
        if o:
            # November measured wall latency of a back-to-back loop; the new
            # side is the call-to-completion latency (the report's latency).
            r["old_mlx_wall"] = o["vs"].get("mlx")
            r["old_mlx_compile_wall"] = o["vs"].get("mlx_compile")
            r["old_helion_wall_ms"] = o["helion_ms"]
            r["old_mlx_wall_ms"] = o["mlx_ms"]
            if r.get("mlx_issue") and r["old_mlx_wall"]:
                r["delta_vs_old"] = r["mlx_issue"] / r["old_mlx_wall"] - 1
            if r.get("mlx_wall") and r["old_mlx_wall"]:
                r["delta_vs_old_wall"] = r["mlx_wall"] / r["old_mlx_wall"] - 1
            if r.get("helion_issue_ms") and o["helion_ms"]:
                r["helion_ms_delta_vs_old"] = r["helion_issue_ms"] / o["helion_ms"] - 1
    for r in t2:
        o = old2.get(r["cell"])
        if o:
            r["old_mlx_gpu_batched"] = o
            if r.get("mlx_gpu"):
                r["delta_vs_old"] = r["mlx_gpu"] / o - 1
    write_csv(out / "t1_cells.csv", t1)
    write_csv(out / "t2_cells.csv", t2)
    (out / "columns.md").write_text(COLUMNS_MD)

    legacy = dict.fromkeys(HANDWRITTEN + COMPOSED + CHAINS + ("rope",), "mlx")
    compiled = {**legacy, **dict.fromkeys(CHAINS, "mlx_compile")}
    # RoPE against mx.fast.rope, per metric, from one source: Track 1's own
    # rope rows whose MLX arm is mx.fast.rope (records from manifest llm-4
    # on), else Track 2's rope_fast cells, else none (Track 1's composed-op
    # rows then stand as they are). Rows of the two kinds never mix.
    t1_rope = [r for r in t1 if r["kernel"] == "rope" and not r["supplementary"]]
    t2_rope = [r for r in t2 if r["kernel"] == "rope_fast"]

    def rope_values(col: str) -> list[tuple[str, float]] | None:
        for rows in ([r for r in t1_rope if fast_rope(r)], t2_rope):
            vals = [
                (r["label"] or r["cell"], v) for r in rows if (v := ok(r, "mlx", col))
            ]
            if vals:
                return vals
        return None

    def suite_values(mapping: dict[str, str], col: str) -> tuple[list[float], bool]:
        """Every shape's speedup under ``mapping`` from column suffix ``col``,
        RoPE against mx.fast.rope when a source has it (``rope_values``)."""
        rope = rope_values(col)
        vals = []
        for r in t1:
            if r["supplementary"] or (r["kernel"] == "rope" and rope is not None):
                continue
            v = ok(r, mapping.get(r["kernel"], "mlx"), col)
            if v:
                vals.append(v)
        return vals + [v for _, v in rope or []], rope is not None

    summary: dict[str, Any] = {
        "tables": {},
        "suite": {},
        "metrics": list(METRICS),
        "report_metrics": list(REPORT_METRICS),
    }
    for metric in METRICS:
        rope = rope_values(metric)
        for name, mapping in (("legacy", legacy), ("compiled_chain", compiled)):
            table = operator_table(t1, mapping, metric, rope)
            write_csv(out / f"t1_operators_{name}_{metric}.csv", table)
            summary["tables"][f"{name}_{metric}"] = table
            vals, fast = suite_values(mapping, metric)
            has_rope = fast or any(
                ok(r, mapping.get("rope", "mlx"), metric) for r in t1_rope
            )
            summary["suite"][f"{name}_{metric}"] = {
                "shapes": len(vals),
                "operators": len(table),
                "geomean": gmean(vals),
                "at_or_above_1": sum(1 for x in vals if x >= 1.0),
                # RoPE's baseline: mx.fast.rope when a source has it, else
                # Track 1's composed ops.
                "rope_baseline": (
                    ("mx.fast.rope" if fast else "mlx") if has_rope else None
                ),
            }
        # The rope row against MLX's composed ops: Track 1's rows from before
        # manifest llm-4 (later rows time mx.fast.rope).
        summary["suite"][f"rope_composed_{metric}"] = gmean(
            [ok(r, "mlx", metric) for r in t1_rope if not fast_rope(r)]
        )

    # Sensitivity to the regime choice: the suite with both providers held to
    # one regime, against each provider in its faster regime.
    sens: dict[str, Any] = {}
    for metric in REPORT_METRICS:
        for regime in REGIMES:
            vals, _ = suite_values(legacy, f"{metric}_{regime}")
            if vals:
                sens[f"{metric}_{regime}"] = {
                    "shapes": len(vals),
                    "geomean": gmean(vals),
                    "at_or_above_1": sum(1 for x in vals if x >= 1.0),
                }
    summary["regime_sensitivity"] = sens

    # Which regime each provider's figure came from, over timed cells.
    regimes: dict[str, dict[str, dict[str, int]]] = {}
    for metric in METRICS:
        for r in t1 + t2:
            if r["status"] != "ok":
                continue
            for k, v in r.items():
                suffix = f"_{metric}_regime"
                if k.endswith(suffix) and v:
                    p = k[: -len(suffix)]
                    regimes.setdefault(metric, {}).setdefault(p, {}).setdefault(v, 0)
                    regimes[metric][p][v] += 1
    summary["regimes"] = regimes

    # How late each runtime's synchronize returned after the GPU's end, in ms.
    summary["wake"] = {}
    for track, rows in (("t1", t1), ("t2", t2)):
        provs = sorted(
            {k[: -len("_wake_ms")] for r in rows for k in r if k.endswith("_wake_ms")}
        )
        for p in provs:
            sp = spread([r.get(f"{p}_wake_ms") for r in rows if r["status"] == "ok"])
            if sp:
                summary["wake"][f"{track}:{p}"] = sp

    def cells(kernel: str, supplementary: bool = False) -> list[dict[str, Any]]:
        """The kernel's timed cells (status ok); skipped and failed cells are
        listed in not_ok instead."""
        return [
            r
            for r in t1
            if r["kernel"] == kernel
            and r["supplementary"] == supplementary
            and r["status"] == "ok"
        ]

    per_cell = (
        [f"{p}_{m}_ms" for p in ("helion", "mlx") for m in METRICS]
        + [f"mlx_{m}" for m in METRICS]
        + ["helion_wake_ms", "mlx_wake_ms"]
        + [f"{p}_{m}_regime" for p in ("helion", "mlx") for m in REPORT_METRICS]
    )
    fig3 = {
        "decode_attention": [
            {
                k: r.get(k)
                for k in [
                    "cell",
                    "label",
                    "params",
                    "status",
                    *per_cell,
                    "mlx_kernels",
                    "helion_lowerings",
                ]
            }
            for r in cells("decode_attention")
        ],
        "int4_gemm": [
            {
                k: r.get(k)
                for k in [
                    "cell",
                    "label",
                    "params",
                    "status",
                    *per_cell,
                    "mlx_kernels",
                    "helion_lowerings",
                ]
            }
            for r in cells("int4_gemm")
        ],
        "int4_sweep": [
            {
                k: r.get(k)
                for k in [
                    "cell",
                    "label",
                    "params",
                    "status",
                    *per_cell,
                    "mlx_kernels",
                    "helion_kernels",
                    "helion_lowerings",
                ]
            }
            for r in cells("int4_gemm", True)
        ],
    }
    summary["fig3"] = fig3

    def slice_(
        kernel: str, pred: Callable[[dict[str, Any]], bool], metric: str
    ) -> list[tuple[str, float]]:
        return [
            (r["label"], v)
            for r in cells(kernel)
            if pred(r["params"]) and (v := ok(r, "mlx", metric))
        ]

    slices = {}
    for metric in METRICS:
        slices[metric] = {
            "qmm_affine4 1 row": slice_(
                "qmm_affine4", lambda p: p.get("M") == 1, metric
            ),
            "q6k_matmul 1 row": slice_("q6k_matmul", lambda p: p.get("M") == 1, metric),
            "softmax 6.8K-12.7K": slice_(
                "softmax", lambda p: 6800 <= p.get("N", 0) <= 12800, metric
            ),
            "qmv_affine4 1 row": slice_(
                "qmv_affine4", lambda p: p.get("M") == 1, metric
            ),
        }
    summary["slices"] = slices

    fig5 = {"patterns": [], "chains": []}
    for r in t2:
        if r["kernel"] in ("gptoss", "gemma3", "gemma2", "conv", "gnq", "gnn"):
            fig5["patterns"].append(
                {
                    k: r.get(k)
                    for k in [
                        "cell",
                        "kernel",
                        "label",
                        "status",
                        *per_cell,
                        "helion_compute_per_call",
                        "mlx_compute_per_call",
                        "mask_build_compute_per_call",
                        "old_mlx_gpu_batched",
                        "helion_lowerings",
                    ]
                }
            )
    for k in FIG5_CHAINS:
        vals = [
            (r["label"], r["cell"], ok(r, "mlx_compile", m), m)
            for r in cells(k)
            for m in METRICS
        ]
        for metric in METRICS:
            vs = [(lab, c, v) for lab, c, v, mm in vals if mm == metric and v]
            if vs:
                fig5["chains"].append(
                    {
                        "kernel": k,
                        "metric": metric,
                        "n": len(vs),
                        "geomean": gmean([v for *_, v in vs]),
                        "min": min(vs, key=operator.itemgetter(2)),
                        "max": max(vs, key=operator.itemgetter(2)),
                    }
                )
        for r in cells(k):
            fig5["chains"].append(
                {
                    "kernel": k,
                    "cell": r["cell"],
                    "label": r["label"],
                    "helion_compute_per_call": r.get("helion_compute_per_call"),
                    "helion_blits_per_call": r.get("helion_blits_per_call"),
                    "mlx_compute_per_call": r.get("mlx_compute_per_call"),
                    "mlx_compile_compute_per_call": r.get(
                        "mlx_compile_compute_per_call"
                    ),
                    "helion_kernels": r.get("helion_kernels"),
                }
            )
    summary["fig5"] = fig5

    aa: list[dict[str, Any]] = []
    for r in t1 + t2:
        for name in ("helion_aa", "mlx_aa"):
            if any(r.get(f"{name}_{m}") is not None for m in METRICS):
                aa.append(
                    {
                        "cell": r["cell"],
                        "arm": name,
                        "status": r["status"],
                        **{m: r.get(f"{name}_{m}") for m in METRICS},
                        **{f"{m}_iqr": r.get(f"{name}_{m}_iqr") for m in METRICS},
                    }
                )
    summary["aa"] = aa
    floor: dict[str, Any] = {}
    for m in METRICS:
        devs = [abs(a[m] - 1) for a in aa if a.get(m)]
        if devs:
            floor[f"{m}_abs_dev_median"] = statistics.median(devs)
            floor[f"{m}_abs_dev_max"] = max(devs)
            floor[f"{m}_arm_cells"] = len(devs)
        iqrs = [a[f"{m}_iqr"] for a in aa if a.get(f"{m}_iqr") is not None]
        if iqrs:
            floor[f"{m}_iqr_median"] = statistics.median(iqrs)
    if floor:
        summary["aa_floor"] = floor
    summary["not_ok"] = [
        {
            k: r.get(k)
            for k in (
                "cell",
                "label",
                "status",
                "reason",
                "helion_status",
                "helion_error",
                "mlx_status",
                "mlx_error",
                "mlx_compile_status",
                "torch_eager_status",
                "torch_compile_status",
            )
        }
        for r in t1 + t2
        if r["status"] != "ok"
    ]
    summary["provider_failures"] = [
        {
            "cell": r["cell"],
            "provider": k[:-7],
            "status": v,
            "error": r.get(k[:-7] + "_error"),
        }
        for r in t1 + t2
        for k, v in r.items()
        if k.endswith("_status")
        and k not in ("tune_status", "previous_status")
        and v not in ("ok", None)
        and not k.startswith("mask_build")
    ]
    previous = {
        k: str(v)
        for k, v in (("t1", args.previous_t1), ("t2", args.previous_t2))
        if v is not None
    }
    summary["previous"] = previous or None
    summary["triage"] = [
        {
            k: r.get(k)
            for k in (
                "cell",
                "label",
                "mlx_issue",
                "old_mlx_wall",
                "delta_vs_old",
                "helion_issue_ms",
                "old_helion_wall_ms",
                "helion_ms_delta_vs_old",
                "mlx_issue_ms",
                "old_mlx_wall_ms",
                "mlx_gpu",
                "old_mlx_gpu_batched",
            )
        }
        for r in t1 + t2
        if r.get("delta_vs_old") is not None and abs(r["delta_vs_old"]) > TRIAGE
    ]
    devs = [
        (r["clean_block_dev"], r["flagged_block_dev"])
        for r in t1 + t2
        if r.get("flagged_block_dev") is not None
    ]
    if devs:
        summary["flag_diag"] = {
            "cells": len(devs),
            "clean_dev_median": statistics.median(c for c, _ in devs),
            "flagged_dev_median": statistics.median(f for _, f in devs),
            "flagged_dev_p90": q([f for _, f in devs], 0.9),
        }
    summary["retried"] = [
        {
            "cell": r["cell"],
            "previous_status": r["previous_status"],
            "status": r["status"],
            "history": r.get("attempt_history") or [r["previous_status"]],
        }
        for r in t1 + t2
        if r.get("attempt", 1) > 1
    ]
    statuses: dict[str, int] = {}
    for r in t1:
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
    summary["t1_statuses"] = statuses
    summary["t2_statuses"] = {
        s: sum(1 for r in t2 if r["status"] == s) for s in {r["status"] for r in t2}
    }
    blocks = {"blocks": 0, "flagged": 0}
    # The foreign-CPU gates (one process, total) the records were timed with,
    # over the records the tables take (a re-timed cell's, not the one it
    # replaced).
    gates: set[tuple[float, float]] = set()
    taken = {(r.get("run_dir"), r["cell"]) for r in t1}
    files = [(None, f) for f in record_files(args.t1)]
    files += [(str(d), f) for d in args.t1_rerun for f in record_files(d)]
    t1_files = len(files)
    files += [(None, f) for f in record_files(args.t2)]
    for i, (run_dir, f) in enumerate(files):
        d = json.loads(f.read_text())
        if i < t1_files and (run_dir, cell_of(f, d)) not in taken:
            continue
        t = d.get("timing") or {}
        blocks["blocks"] += len(t.get("blocks", []))
        blocks["flagged"] += sum(1 for b in t.get("blocks", []) if not b["clean"])
        proto = d.get("protocol") or {}
        if t and "foreign_proc_pct" in proto:
            gates.add((proto["foreign_proc_pct"], proto["foreign_total_pct"]))
    summary["blocks"] = blocks
    summary["gates"] = sorted(gates)
    summary["t1_reruns"] = reruns
    if args.roof and args.roof.exists():
        big = roof_record(args.roof)
        summary["roof"] = {
            "GBps": max(big["GB_per_s"].values()),
            "by_group": big["GB_per_s"],
            "copy_bytes_including_rw": big["copy_bytes_including_rw"],
        }
    (out / "reduced.json").write_text(json.dumps(summary, indent=1, default=str))
    print(
        json.dumps(
            {
                "suite": {
                    k: v for k, v in summary["suite"].items() if k.startswith("legacy")
                },
                "t1_statuses": statuses,
                "t2_statuses": summary["t2_statuses"],
                "aa_floor": summary.get("aa_floor"),
                "regime_sensitivity": sens,
                "triage": len(summary["triage"]),
                "not_ok": len(summary["not_ok"]),
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
