"""Charts and report.md from reduce's output (and Tracks 3's and 4's summaries).

usage: python -m benchmarks.metal.campaign.report REDUCED_DIR [--t3 JSON]
           [--t4 JSON] [--pins JSON] [--findings MD] [--session2 DIR]
           [--archive-url URL] --out DIR

report.md leads with four plots, each a speedup against one baseline: a
title, what was measured and how to read a number, a TL;DR of one bullet per
plot, then

1. operators: Helion, torch.compile and MLX (llama.cpp for Q6_K) against
   torch eager per operator by latency (MLX as reduce's compiled mapping
   takes it), with a suite table holding GPU time too; the appendix holds
   the charts against MLX;
2. model fragments: Track 2's cells, one Helion kernel against mlx-lm's code;
3. Helion as torch.compile's backend against stock Inductor (``--t3``);
4. Transformers + Helion against llama.cpp and mlx-lm (``--t4``), or a line
   saying the measurement is pending.

Then the draft's numbers beside the new ones and the findings ("What changed
since the draft", from ``--findings``; default REDUCED_DIR/findings.md when it
exists).  An appendix holds the rest: the metric definitions, the method notes
(report_notes.md beside this module), the machine, the
draft's Figure 3 and the Figure 4/5 tables with raw times, Helion against
every baseline, Tracks 3's and 4's details, statuses and failures, and how to
reproduce the run.

The headline metric is latency per call (call to completion: from the host
call to the GPU's end of the call's last command buffer, so Python, launch
and GPU time together); GPU time per call (the span of the call's command
buffers) stands beside it, in parentheses in the text, to separate kernel
quality from launch cost; the suite aggregates add synchronized wall time.
Plots 1, 3 and 4 take one color per system (HELION_C, INDUCTOR_C, MLX_C,
LLAMACPP_C): Plot 1 is a scorecard in Plot 4's style, a cell per operator
and system holding its speedup over torch eager, white at 1x, green faster,
red slower, its rows labelled in the system colors; Plot 2 draws latency
dark and GPU time light, red marking Helion slower; Plot 3 draws each
graph's wall-time speedup in Helion's color along the x-axis, grouped by
family, against stock Inductor's dashed 1x line in Inductor's color, red
values marking Helion slower; Plot 4 draws Transformers + Helion blue and
the format's engine orange (llama.cpp) or purple (mlx-lm) against stock
Transformers' dashed 1x line.

Track 4's summary (``--t4``, t4_summary.json) holds ``numbers.rows``, one per
(panel, model, label, system): ``panel`` "gguf" (Q4_K_M files) or "mlx4"
(mlx 4-bit checkpoints), ``checkpoint``, ``model``, ``phase`` "decode",
"verify" or "prefill", ``label`` (tg128, verify1, verify4, verify16, pp2048),
``system`` "helion" or the format's engine ("llamacpp", "mlxlm"), ``speedup``
(stock Transformers' time over the system's: stock Transformers is 1x),
``speedup_range`` [min, max] over rounds and ``status`` ("ok", or why the row
failed); decode rows add ``system_mode`` and ``baseline_mode`` ("synced" or
"own loop": the mode the system's and stock Transformers' numbers took) and
``modes`` ({"system"|"baseline": {"synced": tok/s, "own loop": tok/s}}); the
Helion rows add ``over_reference`` and its range (Transformers + Helion over
the format's engine, the appendix's table). ``numbers.checks`` maps each checkpoint to its
correctness against a dense fp32 reference: ``panel``, ``model``,
``tokens_identical`` and ``paths`` ({"prefill"|"decode": {
``helion_vs_dense`` and ``reference_vs_dense`` ({top1, kl_mean, kl_max}),
``helion_vs_reference_top1``}}: each engine's log probabilities on that path)
and ``status`` (the check's verdict: "ok" or why it does not count).
At the top level: ``markdown`` (the appendix's details), ``helion_commit``,
``decode_rule``, ``check_paths`` ({path: what it runs}), ``check_notes``
(sentences on what the check's numbers rest on), ``runs`` (each Track 4 run
directory's ``checkpoints`` and ``helion_head``; several when the summary
joins directories) and ``msl_identity`` (the record that joins them).
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import textwrap
from typing import TYPE_CHECKING
from typing import Any
from typing import TypeGuard

import matplotlib  # pyrefly: ignore[missing-import]

matplotlib.use("Agg")

import operator

from matplotlib.lines import Line2D  # pyrefly: ignore[missing-import]
from matplotlib.patches import Patch  # pyrefly: ignore[missing-import]
from matplotlib.patches import Rectangle  # pyrefly: ignore[missing-import]
import matplotlib.pyplot as plt  # pyrefly: ignore[missing-import]
from matplotlib.ticker import FixedLocator  # pyrefly: ignore[missing-import]
from matplotlib.ticker import FuncFormatter  # pyrefly: ignore[missing-import]
from matplotlib.ticker import NullFormatter  # pyrefly: ignore[missing-import]
from matplotlib.transforms import Bbox  # pyrefly: ignore[missing-import]

from ..compile_options import TORCH_COMPILE_FULLGRAPH
from ..compile_options import TORCH_COMPILE_MODE
from . import claims
from .reduce import CHAINS
from .reduce import COMPOSED
from .reduce import HANDWRITTEN
from .reduce import Q6K_B13311
from .reduce import Q6K_MIXED
from .reduce import Q6K_PORT
from .reduce import fast_rope
from .reduce import gmean
from .reduce import q6k_baseline

if TYPE_CHECKING:
    from matplotlib.axes import Axes  # pyrefly: ignore[missing-import]
    from matplotlib.backend_bases import RendererBase  # pyrefly: ignore[missing-import]
    from matplotlib.figure import Figure  # pyrefly: ignore[missing-import]
    from matplotlib.text import Text  # pyrefly: ignore[missing-import]

# One color per system, for Plots 1, 3 and 4 and the appendix's MLX = 1x charts
# (Plot 2 keeps LAT_C and GPU_C): Helion blue, MLX and mlx-lm purple
# and llama.cpp orange as Plot 4 has them, and torch.compile with its default
# backend (Inductor) green. A baseline is a dashed line at 1x; torch eager,
# which no plot draws as bars against itself, is grey.
HELION_C = "#3a6bc5"
INDUCTOR_C = "#3a9a68"
MLX_C = "#8a5aad"
LLAMACPP_C = "#c47a3a"
EAGER_C = "#8c8c8c"
PLOT_INK = "#1c2b3a"
PLOT_NOTE_C = "#5a6470"
LAT_C = "#1f6fd1"
GPU_C = "#8fbcf0"
LOSS_C = "#d9534f"
LOSS_L = "#f2b8b5"
# Text on the GPU-time bars and lines: dark enough to read on the light bars.
GPU_TEXT = "#1a1a1a"
PLT = {
    "font.size": 16,
    "axes.titlesize": 20,
    "axes.labelsize": 17,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 15,
}
plt.rcParams.update(PLT)

# The report's metrics: reduce's keys and their names, headline first.
LAT, GPU, WALL = "issue", "gpu", "wall"
METRICS = (LAT, GPU, WALL)
NAME = {LAT: "latency", GPU: "GPU time", WALL: "synchronized wall time"}
LONG = {
    LAT: "latency per call",
    GPU: "GPU time per call",
    WALL: "synchronized wall time per call",
}

LEGEND = [
    Patch(color=LAT_C, label=LONG[LAT]),
    Patch(color=GPU_C, label=LONG[GPU]),
    Patch(color=LOSS_C, label="red: Helion slower"),
]
LOG_TICKS = [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 20, 30, 50, 100]
WIDE_TICKS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500]
NARROW_TICKS = [0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.2, 1.3, 1.5, 1.75, 2, 2.5]
SHOW = {"helion": "Helion", "mlx": "MLX", "mlx_compile": "mx.compile"}


def log_ticks(lo: float, hi: float) -> list[float]:
    """Speedup ticks between lo and hi, 1x always among them: tenths when the
    range is narrow, 1-2-5 per decade when it spans more than a decade and
    a half."""
    base = NARROW_TICKS if hi / lo < 2.5 else LOG_TICKS if hi / lo < 30 else WIDE_TICKS
    return sorted({1, *(t for t in base if lo * 0.8 <= t <= hi * 1.25)})


def log_axis(ax: Axes, lo: float, hi: float) -> None:
    ax.set_xscale("log")
    # 1x, the baseline, is always on the axis.
    ticks = log_ticks(lo, hi)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(min(lo, 1) * 0.8, max(hi, 1) * 1.35)


def fx(v: float | None, digits: int = 2) -> str:
    return "–" if v is None else f"{v:.{digits}f}x"


def fms(v: float | None) -> str:
    if v is None:
        return "–"
    return f"{v:.3f}" if v < 10 else f"{v:.1f}"


def fus(v: float | None) -> str:
    return "–" if v is None else str(round(1e3 * v))


def frange(lo: float | None, hi: float | None) -> str:
    return "–" if lo is None or hi is None else f"{lo:.2f}-{hi:.2f}x"


def plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def load_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in list(r.items()):
            if v in ("", None):
                r[k] = None
                continue
            try:
                r[k] = float(v) if any(c in v for c in ".e") or v.isdigit() else v
            except ValueError:
                r[k] = v
        r["params"] = (
            json.loads(r["params"])
            if isinstance(r.get("params"), str)
            else (r.get("params") or {})
        )
    return rows


# Every bar chart is compact: at most CHART_W inches wide and CHART_H inches
# tall at DPI (about 1320 x 1400 px), labels at 11 pt or more. Plot 3 runs
# its graphs along the x-axis; the other bar charts are horizontal.
DPI = 110
CHART_W = 12.0
CHART_H = 12.7
VALUE_PT = 11
TICK_PT = 11.5
# Every value label and in-place note sits on a white box above the bars and
# lines, so that a geomean line or a neighbouring bar never runs through it.
LABEL_BOX = {"facecolor": "white", "edgecolor": "none", "pad": 1.0}
LABEL_Z = 7


def chart_height(rows: float, extra: float, per_row: float = 0.32) -> float:
    """A chart's height in inches: up to per_row per row plus extra for its
    titles, axis and legend, within CHART_H."""
    return min(CHART_H, extra + rows * per_row)


def hbar_rows(
    ax: Axes, rows: list[dict[str, Any]], baseline: str
) -> dict[object, tuple[float, float]]:
    """Speedup rows on a horizontal chart, top to bottom. A row with a
    "header" is a bold section label. A bar row has one dark bar for its
    headline ("lat", from 1x), a light thinner bar for GPU time ("gpu")
    inside or beyond it, optionally a thin grey reference bar ("ref"), a
    range line ("spread") and a note in place of a missing bar ("note"); its
    values sit at the bar's end as 'headline (GPU)'. Red where Helion is
    slower. The x axis is a log speedup axis with the 1x line labelled with
    the baseline. Returns each row "group"'s y span."""
    n = len(rows)
    seen = [1.0]
    ticks: list[float] = []
    labels: list[str] = []
    spans: dict[object, tuple[float, float]] = {}
    for i, row in enumerate(rows):
        y = float(n - 1 - i)
        if row.get("header"):
            ax.axhspan(y - 0.5, y + 0.5, color="#edf1f7", zorder=0)
            ax.text(
                0.004,
                y,
                row["header"],
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=TICK_PT,
                fontweight="bold",
                zorder=6,
                bbox={"facecolor": "#edf1f7", "edgecolor": "none", "pad": 1},
            )
            continue
        if "group" in row:
            lo_y, hi_y = spans.get(row["group"], (y, y))
            spans[row["group"]] = (min(lo_y, y), max(hi_y, y))
        ticks.append(y)
        labels.append(str(row.get("label", "")))
        lat, gpu, ref = row.get("lat"), row.get("gpu"), row.get("ref")
        spread, ref_spread = row.get("spread"), row.get("ref_spread")
        if ref:
            # A thin grey bar a little below the row's center, with a diamond
            # at its value, above the 1x line, so that 1x still shows.
            ax.barh(y - 0.32, ref - 1, 0.16, left=1, color=SYSTEM_C["stock"], zorder=2)
            ax.plot([ref], [y - 0.32], "D", color="#555", ms=4.5, zorder=6)
            seen.append(ref)
            if ref_spread:
                ax.hlines(y - 0.32, ref_spread[0], ref_spread[1], color="#555", lw=1.2)
                seen += list(ref_spread)
        if lat:
            ax.barh(
                y, lat - 1, 0.62, left=1, color=LAT_C if lat >= 1 else LOSS_C, zorder=2
            )
            seen.append(lat)
        if gpu:
            ax.barh(
                y, gpu - 1, 0.24, left=1, color=GPU_C if gpu >= 1 else LOSS_L, zorder=3
            )
            seen.append(gpu)
        if spread:
            ax.hlines(y, spread[0], spread[1], color="black", lw=1.4, zorder=4)
            seen += list(spread)
        stock = f"stock {ref:.2f}" if ref else ""
        if lat:
            # The values go right of the row's rightmost end (or of 1x), where
            # they never meet the category labels.
            ends = [1.0, lat, *([gpu] if gpu else []), *(spread or ())]
            ends += [ref, *(ref_spread or ())] if ref else []
            ax.text(
                max(ends) * 1.03,
                y,
                f"{lat:.2f}"
                + (f" ({gpu:.2f})" if gpu else "")
                + (f"; {stock}" if stock else ""),
                va="center",
                ha="left",
                fontsize=VALUE_PT,
                zorder=LABEL_Z,
                bbox=LABEL_BOX,
            )
        elif row.get("note") or stock:
            ax.text(
                max([1.0, *([ref] if ref else []), *(ref_spread or ())]) * 1.03,
                y,
                "; ".join(t for t in (row.get("note"), stock) if t),
                va="center",
                ha="left",
                fontsize=VALUE_PT,
                style="italic",
                zorder=LABEL_Z,
                bbox=LABEL_BOX,
            )
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=TICK_PT)
    ax.set_ylim(-0.6, n - 0.4)
    lo, hi = min(*seen, 1), max(*seen, 1)
    log_axis(ax, lo, hi)
    # Room for the values right of the bars, in proportion to the range.
    ax.set_xlim(lo / 1.15, hi * max(1.3, (hi / lo) ** 0.3))
    ax.tick_params(axis="x", labelsize=VALUE_PT)
    ax.axvline(1.0, color="black", lw=1.4, zorder=5)
    ax.text(
        1.0,
        1.003,
        f"{baseline} = 1x",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=TICK_PT,
        fontweight="bold",
    )
    return spans


# The legend of every chart with headline and GPU-time bars.
ROW_LEGEND = [
    Patch(color=LAT_C, label="latency per call (dark)"),
    Patch(color=GPU_C, label="GPU time per call (light)"),
    Patch(color=LOSS_C, label="red: Helion slower"),
]


def save(fig: Figure, out: Path, name: str) -> str:
    path = out / name
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path.name


def fig3(red: dict[str, Any], out: Path, chip: str) -> str | None:
    """The draft's Figure 3: Helion against MLX per shape, decode_attention
    and int4_gemm, one panel each."""
    dec = red["fig3"]["decode_attention"]
    i4 = red["fig3"]["int4_gemm"]
    if not dec and not i4:
        return None
    panels: list[tuple[str, str, list[dict[str, Any]]]] = []
    if dec:
        dec = sorted(dec, key=lambda r: (r["params"]["T"], r["params"]["L"]))
        panels.append(
            (
                "decode_attention (FP16, 32 Q / 8 KV heads, D=128)",
                "mx.fast SDPA",
                [
                    {
                        "label": f"{r['params']['T']} row"
                        f"{'s' if r['params']['T'] > 1 else ''}, "
                        f"{r['params']['L'] // 1024}K keys",
                        "lat": r.get(f"mlx_{LAT}"),
                        "gpu": r.get(f"mlx_{GPU}"),
                    }
                    for r in dec
                ],
            )
        )
    if i4:
        i4 = sorted(i4, key=lambda r: (r["params"]["L"], r["params"]["B"]))
        rows = []
        for r in i4:
            p = r["params"]
            m = p["B"] * p["L"]
            rows.append(
                {
                    "label": f"M={m if m < 1000 else str(m // 1024) + 'K'}, "
                    f"{p['K']}x{p['N']}",
                    "lat": r.get(f"mlx_{LAT}"),
                    "gpu": r.get(f"mlx_{GPU}"),
                }
            )
        panels.append(("int4_gemm (BF16 x INT4)", "mx.quantized_matmul", rows))
    sizes = [len(p[2]) for p in panels]
    height = chart_height(sum(sizes), 1.4 + 0.9 * len(panels))
    fig, axes = plt.subplots(
        len(panels),
        1,
        figsize=(CHART_W, height),
        gridspec_kw={"height_ratios": sizes},
        squeeze=False,
    )
    for ax, (title, base, rows) in zip(axes[:, 0], panels, strict=True):
        hbar_rows(ax, rows, base)
        ax.set_title(title, fontsize=13, pad=18)
        ax.set_xlabel(f"speedup over {base} (log scale)", fontsize=VALUE_PT)
    fig.legend(handles=ROW_LEGEND, loc="lower center", ncol=3, fontsize=VALUE_PT)
    fig.suptitle(f"Shape adaptivity on {chip}: Helion vs MLX, per shape", fontsize=14)
    fig.tight_layout(rect=(0, 0.45 / height, 1, 1))
    return save(fig, out, "fig3_shape_adaptivity.png")


# A color per system, Helion's the strongest; stock Transformers is Plot 4's
# light reference.
SYSTEM_C = {
    "helion": HELION_C,
    "torch_compile": INDUCTOR_C,
    "torch_eager": EAGER_C,
    "mlx": MLX_C,
    "llamacpp": LLAMACPP_C,
    "stock": "#c4c4c4",
}
SYSTEM_NAME = {
    "helion": "Helion",
    "torch_compile": "torch.compile",
    "torch_eager": "torch eager",
    "mlx": "MLX",
    "llamacpp": "llama.cpp",
    "stock": "stock Transformers",
}
# The operator charts' baselines: the name at 1x and the systems compared,
# Helion first. Plot 1 (a scorecard) takes torch eager; the appendix's bar
# charts take MLX.
OPERATOR_BASES = {
    "torch_eager": ("torch eager", ("helion", "torch_compile", "mlx")),
    "mlx": ("MLX", ("helion", "torch_compile", "torch_eager")),
}
# The quantized formats. q6k_matmul's eager arm (ops/) dequantizes the whole
# weight on every call, then multiplies: PyTorch has no MPS kernel for Q6_K.
QUANTIZED = ("q6k_matmul", "qmv_affine4", "qmm_affine4", "int4_gemm")
# The 4-bit ones. PyTorch has an int4 MPS kernel, _weight_int4pack_mm, with
# its own packed layout, which their eager and torch.compile arms call at few
# rows from manifest llm-6 on (ops/_int4pack.takes_kernel), dequantizing the
# whole weight past them and at every row count before; a cell that ran it
# records a kernel named INT4PACK among its dispatches.
INT4_OPS = ("int4_gemm", "qmm_affine4", "qmv_affine4")
INT4PACK = "int4pack"
# What a reader needs about some operators' arms: MLX's on decode_attention
# (its SDPA, whose full-attention kernel serves the 16-query-row shapes),
# the two int4 formats' bytes (ops/int4_gemm.py: no scales, and MLX's
# 16-bit scale and bias per GROUP weights), and RoPE's tables (ops/rope.py:
# two T x D tables beside Q_HEADS + KV_HEADS heads read and written).
MLX_ARM_NOTES = {
    "decode_attention": "MLX's SDPA (mx.fast.scaled_dot_product_attention)",
}
# Bytes per weight of MLX's affine 4-bit format: half a byte, and a 16-bit scale
# and bias per group of 64 weights (ops/int4_gemm.py's GROUP), against Helion's
# half a byte without scales.
INT4_MLX_BYTES = 0.5 + 4 / 64
INT4_GEMM_BYTES = (
    "int4_gemm: Helion's format carries no scales (0.5 bytes per weight); MLX's "
    f"affine format adds a 16-bit scale and bias per 64 weights ({INT4_MLX_BYTES:g})."
)
ROPE_TABLE_BYTES = (
    "On rope, Helion, torch eager and torch.compile read cos and sin tables, which "
    "add 2.5% to the Q and K bytes mx.fast.rope reads and writes."
)


def bar_from_one(
    ax: Axes, y: float, v: float, h: float, color: str, bold: bool
) -> Text:
    """A horizontal speedup bar drawn from 1x (left when below 1x), with its
    value at the end; returns the value's label. Bars this close together
    get no label box: ``clear_labels`` moves a label off its neighbour's
    instead."""
    ax.barh(y, v - 1, h, left=1, color=color)
    return ax.text(
        v * 1.04 if v >= 1 else v / 1.04,
        y,
        f"{v:.2f}x",
        va="center",
        ha="left" if v >= 1 else "right",
        fontsize=VALUE_PT,
        fontweight="bold" if bold else "normal",
        color="black" if bold else GPU_TEXT,
        zorder=LABEL_Z,
    )


def speedup_over(
    r: dict[str, Any], base: str, system: str, metric: str
) -> float | None:
    """The system's speedup over the baseline in one cell. Helion's is the
    baseline's speedup column (its time over Helion's, as reduce takes it);
    another system's divides the baseline's median time by its own
    (``<p>_<metric>_ms``), each in its faster regime in dual-regime records,
    so no ratio passes through Helion's time: in a single-regime record the
    speedup columns are medians of per-block ratios to Helion, and the
    quotient of two of them is neither system's time over the other's."""
    if system == "helion":
        return cell_ratio(r, base, metric)
    b = cell_time(r, base, metric)
    own = cell_time(r, system, metric)
    return b / own if b and own else None


# Why an MLX RoPE bar is missing against torch eager for records from before
# manifest llm-4, whose Track 1 MLX arm is composed ops.
ROPE_NOT_TIMED = "mx.fast.rope not timed against torch eager"


# How an operator chart names MLX's arm when it is MLX's composed library ops
# (reduce.COMPOSED), not its own kernel.
MLX_OPS = "MLX ops"


def operator_rows(rdir: Path, metric: str, base: str = "mlx") -> list[dict[str, Any]]:
    """An operator chart's data: per operator, each system's speedup over
    the chart's baseline per shape, and why a system has none. MLX is what
    reduce's compiled mapping takes (``mlx_as`` names it): its hand-written
    kernel (llama.cpp's kernels for Q6_K: b13311's from manifest llm-5 on),
    its composed ops under mx.compile
    for the chains, and for RoPE mx.fast.rope. Track 1's rope rows time
    mx.fast.rope from manifest llm-4 on (``reduce.fast_rope``); earlier rows
    time composed ops. RoPE's comparisons with MLX take only the
    mx.fast.rope rows, as reduce does: against MLX, Track 2's mx.fast.rope
    cells stand in when Track 1 has none for this metric (else the
    composed-op rows), and against torch eager MLX has no bar on composed-op
    rows, which would understate MLX."""
    suite = suite_cells(rdir)
    fast = [
        r
        for r in suite
        if r["kernel"] == "rope" and fast_rope(r) and cell_ratio(r, "mlx", metric)
    ]
    rope_fast = (
        [
            r
            for r in load_csv(rdir / "t2_cells.csv")
            if r.get("kernel") == "rope_fast"
            and r.get("status") == "ok"
            and cell_ratio(r, "mlx", metric)
        ]
        if base == "mlx" and not fast
        else []
    )
    per: dict[str, list[dict[str, Any]]] = {"rope": []} if rope_fast else {}
    for r in suite:
        per.setdefault(r["kernel"], []).append(r)
    out = []
    for k, rows in sorted(per.items()):
        mlx_col = "mlx_compile" if k in CHAINS else "mlx"
        mlx_as = (
            "mx.compile"
            if k in CHAINS
            else q6k_baseline(rows)
            if k == "q6k_matmul"
            else MLX_OPS
            if k in COMPOSED
            else "MLX"
        )
        src, base_col = rows, mlx_col if base == "mlx" else base
        if k == "rope" and base == "mlx":
            src, mlx_as = (
                (fast, "mx.fast.rope")
                if fast
                else (rope_fast, "mx.fast.rope")
                if rope_fast
                else (rows, "MLX composed ops")
            )
        values: dict[str, list[float]] = {}
        why: dict[str, str] = {}
        for system in OPERATOR_BASES[base][1]:
            col = mlx_col if system == "mlx" else system
            timed = src
            if system == "mlx" and k == "rope":
                # Against torch eager, MLX's RoPE bar takes the mx.fast.rope
                # rows only.
                timed = [r for r in src if fast_rope(r)]
                if timed:
                    mlx_as = "mx.fast.rope"
                if len(timed) < len(src):
                    why[system] = ROPE_NOT_TIMED
            vals = [x for r in timed if (x := speedup_over(r, base_col, col, metric))]
            if vals:
                values[system] = vals
            if len(vals) == len(timed):
                continue
            if any(r.get(f"{col}_status") == "failed_correctness" for r in timed):
                why[system] = "wrong results"
            elif timed is rope_fast:
                why[system] = "not timed against mx.fast.rope"
            else:
                why[system] = "no timing"
        out.append(
            {
                "kernel": k,
                "mlx_as": mlx_as,
                "shapes": len(src),
                "values": values,
                "why": why,
            }
        )
    return out


def operator_suite(
    lat: list[dict[str, Any]], gpu: list[dict[str, Any]], base: str = "mlx"
) -> dict[str, dict[str, Any]]:
    """Per system, over every shape it ran: the geomean speedup over the
    chart's baseline by latency and by GPU time, and the shapes faster
    (above 1.00x) by each."""
    out = {}
    for system in OPERATOR_BASES[base][1]:
        lv = [v for o in lat for v in o["values"].get(system, [])]
        gv = [v for o in gpu for v in o["values"].get(system, [])]
        if lv:
            out[system] = {
                "geomean": gmean(lv),
                "wins": sum(v > 1 for v in lv),
                "n": len(lv),
                "gpu": gmean(gv),
                "gpu_wins": sum(v > 1 for v in gv),
                "gpu_n": len(gv),
            }
    return out


def suite_table(suite: dict[str, dict[str, Any]], base: str) -> str:
    """An operator chart's suite table: one row per system."""
    name = OPERATOR_BASES[base][0]
    return table(
        [
            "system",
            f"latency geomean vs {name}",
            f"shapes faster than {name}",
            f"GPU-time geomean vs {name}",
        ],
        [
            [SYSTEM_NAME[s], fx(v["geomean"]), f"{v['wins']}/{v['n']}", fx(v["gpu"])]
            for s, v in suite.items()
        ],
    )


def suite_shapes(ops: list[dict[str, Any]], base: str) -> str:
    """Which shapes each system's row covers, and why it misses any."""
    total = sum(o["shapes"] for o in ops)
    parts = []
    for system in OPERATOR_BASES[base][1]:
        n = sum(len(o["values"].get(system, [])) for o in ops)
        gaps = [
            f"{o['kernel']}'s {o['shapes'] - len(o['values'].get(system, []))}: "
            + o["why"].get(system, "no timing on some shapes")
            for o in ops
            if len(o["values"].get(system, [])) < o["shapes"]
        ]
        parts.append(
            f"{SYSTEM_NAME[system]} {n} of {total}"
            + (f" ({'; '.join(gaps)})" if gaps else "")
        )
    return "Shapes: " + "; ".join(parts) + "."


def plot_operators(
    ops: list[dict[str, Any]],
    out: Path,
    chip: str,
    metric: str,
    name: str,
    base: str = "mlx",
) -> str | None:
    """An operator chart: per operator, the other systems against one
    baseline (1x), sorted by Helion's speedup."""
    base_name, systems = OPERATOR_BASES[base]
    ops = sorted(
        (o for o in ops if o["values"].get("helion")),
        key=lambda o: gmean(o["values"]["helion"]) or 0,
    )
    if not ops:
        return None
    height = chart_height(len(ops), 1.9, per_row=0.5)
    fig, ax = plt.subplots(figsize=(CHART_W, height))
    h = 0.27
    offsets = dict(zip(systems, (h, 0.0, -h), strict=True))
    seen = [1.0]
    notes: list[tuple[float, str]] = []
    labels: dict[int, list[Text]] = {}
    for y, o in enumerate(ops):
        for system, dy in offsets.items():
            vals = o["values"].get(system)
            if not vals:
                notes.append((y + dy, f"{SYSTEM_NAME[system]}: {o['why'][system]}"))
                continue
            v = gmean(vals) or 1.0
            color = LOSS_C if system == "helion" and v < 1 else SYSTEM_C[system]
            labels.setdefault(y, []).append(
                bar_from_one(ax, y + dy, v, h, color, system == "helion")
            )
            seen.append(v)
    # The bracket names how MLX is taken where it is not its own kernel: as
    # the baseline against MLX, as its bar against another baseline.

    def bracket(o: dict[str, Any]) -> str:
        if o["mlx_as"] == "MLX" or (base != "mlx" and not o["values"].get("mlx")):
            return ""
        return f"  [{'' if base == 'mlx' else 'MLX: '}{o['mlx_as']}]"

    bracketed = sorted({o["mlx_as"] for o in ops if bracket(o)})
    ax.set_yticks(range(len(ops)))
    ax.set_yticklabels([o["kernel"] + bracket(o) for o in ops], fontsize=TICK_PT)
    ax.set_ylim(-0.6, len(ops) - 0.4)
    log_axis(ax, min(seen), max(seen))
    # Room right of the longest bar for its value, and for a missing bar's
    # note beside its neighbours' values.
    lo, hi = min(*seen, 1) / 3.5, max(*seen, 1) * (3.2 if notes else 2.4)
    ax.set_xlim(lo, hi)
    ax.tick_params(axis="x", labelsize=VALUE_PT)
    ax.axvline(1.0, color="black", lw=1.6)
    ax.text(
        1.0,
        1.003,
        f"{base_name} = 1x",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=TICK_PT,
        fontweight="bold",
    )
    # Under the axis: a legend inside it would cover a row's bars or notes.
    fig.legend(
        handles=[
            *(Patch(color=SYSTEM_C[s], label=SYSTEM_NAME[s]) for s in systems),
            Patch(color=LOSS_C, label=f"red: Helion slower than {base_name}"),
        ],
        loc="lower center",
        ncol=4,
        fontsize=VALUE_PT,
    )
    ax.set_xlabel(
        f"speedup over {base_name} by {NAME[metric]} (geomean over the operator's "
        "shapes)",
        fontsize=VALUE_PT + 0.5,
    )
    names = [SYSTEM_NAME[s] for s in systems]
    drawn = ", ".join(names[:-1]) + " and " + names[-1]
    mlx_note = (
        "MLX = 1x: its hand-written kernel"
        if base == "mlx"
        else "MLX: its hand-written kernel"
    )
    ax.set_title(
        f"Operators on {chip}: {drawn} against {base_name}"
        + (f"\nby {NAME[metric]}" if metric != LAT else "")
        + f"\n({mlx_note}"
        + (f"; [bracketed]: {', '.join(bracketed)}" if bracketed else "")
        + ")",
        fontsize=13,
        pad=20,
    )
    fig.tight_layout(rect=(0, 0.4 / height, 1, 1))
    clear_labels(ax, labels)
    place_notes(ax, notes, labels, lo, hi)
    return save(fig, out, name)


# Plot 1, a scorecard in Plot 4's style: a wide figure with a bold title, a
# grey subtitle and a footnote; per operator a column of cells, one per system
# (Helion, torch.compile, MLX, or llama.cpp for q6k_matmul), each holding the
# system's speedup over torch eager, colored white at 1x, green faster, red
# slower. Columns are grouped by family, sorted by Helion within each.
SCORE_W = 13.4
# Characters of a 10 pt footnote line that fit SCORE_W's text width.
FOOTNOTE_CHARS = 165
SCORE_VALUE_PT = 9
SCORE_SUITE_GAP = 0.45
# Where the cell color saturates: green at 16x faster, red at 2x slower.
SCORE_FAST, SCORE_SLOW = 16.0, 0.5
SCORE_GREEN, SCORE_RED = "#1a7f45", "#c0392b"
SCORE_MISSING = "#eeeeee"
# The border of the color key's white 1x swatch.
SCORE_KEY_EDGE = "#b0b0b0"
# The q6k_matmul llama.cpp cell's outline: inset (in cells) and width.
SCORE_INSET, SCORE_OUTLINE_PT = 0.0, 1.4
# Plot 1's families, column blocks left to right; the last takes every
# operator not in the others.
OPERATOR_FAMILIES = (
    (
        "Matmuls and attention",
        (
            "gemm",
            "grouped_gemm",
            "int4_gemm",
            "q6k_matmul",
            "qmm_affine4",
            "qmv_affine4",
            "flash_attention",
            "decode_attention",
        ),
    ),
    (
        "Scans, RoPE and losses",
        (
            "gdn_fwd_h",
            "mamba2_chunk_scan",
            "mamba2_chunk_state",
            "rope",
            "qk_norm_rope",
            "cross_entropy",
            "jsd",
            "kl_div",
        ),
    ),
    ("Norms and softmax", ()),
)
# Plot 1's rows: the system, its name on the row, its color.
SCORE_ROWS = (
    ("helion", "Helion", HELION_C),
    (
        "torch_compile",
        f"torch.compile\n(Inductor,\n{TORCH_COMPILE_MODE.removesuffix('-no-cudagraphs')})",
        INDUCTOR_C,
    ),
    ("mlx", "MLX", MLX_C),
)


def column_value(v: float) -> str:
    """Plot 1's values: two decimals below 10x, one from 10x up ("2.42×",
    "14.1×"), so that near-equal values read apart."""
    return f"{v:.2f}×" if v < 10 else f"{v:.1f}×"


def score_color(v: float) -> tuple[tuple[float, float, float], bool]:
    """A cell's color for speedup ``v``: white at 1x, toward green on a log
    scale up to ``SCORE_FAST``, toward red up to ``SCORE_SLOW``; and whether
    its text should be white (a dark cell)."""
    if v >= 1:
        f = min(math.log(v) / math.log(SCORE_FAST), 1.0)
        target = matplotlib.colors.to_rgb(SCORE_GREEN)
    else:
        f = min(math.log(v) / math.log(SCORE_SLOW), 1.0)
        target = matplotlib.colors.to_rgb(SCORE_RED)
    r, g, b = (1 - f * (1 - c) for c in target)
    # Relative luminance (sRGB weights): white text below about the middle.
    return (r, g, b), 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.55


def operator_plot_text(
    ops: list[dict[str, Any]],
    suite: dict[str, dict[str, Any]],
    chip: str,
    int4_native: dict[str, dict[str, dict[str, int]]],
) -> tuple[str, str, list[str]]:
    """Plot 1's title, subtitle and short footnote lines, from the data: the
    shapes Helion is faster on, what a cell and the Suite column are, what
    each system is (torch.compile's mode, MLX as its cells took it with the
    chains marked †, q6k_matmul's third system: ``mlx_brief``), what
    PyTorch's cells of the quantized operators ran and the int4 formats'
    bytes (``quantized_brief``, from ``int4_native``), and the values
    missing. The report's text under the plot gives the details
    (``mlx_row``, ``mlx_arm_notes``, ``quantized_line``)."""
    h = suite.get("helion") or {}
    subtitle = "Latency per call, geometric mean over each operator's shapes" + (
        f"; Helion faster than torch eager on {h['wins']} of {h['n']} shapes"
        if h
        else ""
    )
    quantized = sorted(o["kernel"] for o in ops if o["kernel"] in QUANTIZED)
    missing = [
        f"{SYSTEM_NAME[third(o) if s == 'mlx' else s]} on {o['kernel']} "
        f"({o['why'].get(s) or 'no timing'})"
        for o in ops
        for s in ("helion", "torch_compile", "mlx")
        if not o["values"].get(s)
    ]
    lines = [
        (
            "Cell: torch eager latency / system latency, geomean over the operator's "
            "shapes; Suite: geomean over operators. Green faster (full at "
            f"{SCORE_FAST:g}×), red slower (full at {SCORE_SLOW:g}×)."
        ),
        " ".join(
            part
            for part in (
                (
                    f'torch.compile: Inductor, mode="{TORCH_COMPILE_MODE}", '
                    f"fullgraph={TORCH_COMPILE_FULLGRAPH}."
                ),
                mlx_brief(ops),
            )
            if part
        ),
        *([quantized_brief(quantized, int4_native)] if quantized else []),
        *([f"No value (grey): {'; '.join(missing)}."] if missing else []),
    ]
    lines[-1] += f" {chip}."
    return "Operators on Metal: speedups over torch eager", subtitle, lines


def mlx_brief(ops: list[dict[str, Any]]) -> str:
    """Plot 1's footnote on its MLX row, in short, from how its cells took
    MLX: its own kernels (mx.fast.rope among them), composed ops where it
    has none, † for the chains under mx.compile, and q6k_matmul's third
    cell, which the MLX row's Suite value (‡) includes; empty when no cell
    has an MLX value."""
    drawn = [o for o in ops if o["values"].get("mlx")]
    took = {o["mlx_as"] for o in drawn if o["kernel"] != "q6k_matmul"}
    own = bool(took & {"MLX", "mx.fast.rope"})
    kinds = ["own kernels"] if own else []
    if took & {MLX_OPS, "MLX composed ops"}:
        kinds.append("else composed ops" if own else "composed ops")
    chains = "mx.compile" in took
    text = (
        f"MLX: {', '.join(kinds)}"
        + ("; †: its composed ops under mx.compile" if chains else "")
        + "."
        if kinds
        else "MLX: its composed ops under mx.compile (†)."
        if chains
        else ""
    )
    q6k = next((o for o in drawn if o["kernel"] == "q6k_matmul"), None)
    if q6k:
        text += (
            f" Orange outline: {q6k_footnote(q6k['mlx_as'])}, which MLX's Suite "
            "value (‡) includes."
        )
    return text.strip()


def quantized_brief(
    quantized: list[str], int4: dict[str, dict[str, dict[str, int]]]
) -> str:
    """Plot 1's footnote on the quantized operators, in short: q6k_matmul's
    PyTorch cells dequantizing on every call (PyTorch has no Q6_K kernel);
    the 4-bit operators' PyTorch cells, from ``int4``'s counts summed over
    those operators: on PyTorch's int4 kernel up to the arms' row cutoff
    (``ops/_int4pack.takes_kernel``) and dequantizing past it when some cell
    recorded that kernel, with the counts; the cells without kernel names
    when none did and some recorded none; else dequantizing on every call;
    and the systems without a timing on an operator; and the int4 formats'
    bytes."""
    systems = (("torch_eager", "torch eager"), ("torch_compile", "torch.compile"))
    parts = []
    if "q6k_matmul" in quantized and all(
        dequantizes(int4, s, "q6k_matmul") for s, _ in systems
    ):
        parts.append(
            "PyTorch has no Q6_K kernel: q6k_matmul's torch cells dequantize on "
            "every call."
        )
    four = [k for k in quantized if k in INT4_OPS]
    if four:
        rows = []
        for s, name in systems:
            ns = [(k, (int4.get(s) or {}).get(k)) for k in four]
            counted = [n for _, n in ns if n]
            rows.append(
                (
                    name,
                    sum(n["int4pack"] for n in counted),
                    sum(n["timed"] for n in counted),
                    sum(n["unrecorded"] for n in counted),
                    [k for k, n in ns if n and not n["timed"]],
                    bool(counted),
                )
            )
        untimed = [f"{name} on {', '.join(ks)}" for name, *_, ks, _ in rows if ks]
        if any(native for _, native, *_ in rows):
            shown = "; ".join(
                f"{name}: the kernel on {native} of {timed} shapes"
                + (f", no kernel names on {unrecorded}" if unrecorded else "")
                for name, native, timed, unrecorded, _, _ in rows
                if timed
            )
            parts.append(
                "4-bit operators: torch runs PyTorch's int4 kernel up to a row "
                f"cutoff and dequantizes past it ({shown})."
            )
        elif any(unrecorded for *_, unrecorded, _, _ in rows):
            shown = "; ".join(
                f"{name}: no kernel names on {unrecorded} of {timed} shapes"
                for name, _, timed, unrecorded, _, _ in rows
                if timed
            )
            parts.append(
                f"4-bit operators: no torch cell recorded PyTorch's int4 kernel ({shown})."
            )
        else:
            # Without counts a system's cells are taken as dequantizing, as
            # ``dequantizes`` takes them; a system with counts but no timing
            # is named under "No timing" instead.
            said = [
                name for name, _, timed, _, _, counts in rows if timed or not counts
            ]
            if said:
                verb = "dequantizes" if len(said) == 1 else "dequantize"
                parts.append(
                    f"4-bit operators: {' and '.join(said)} {verb} on every call."
                )
        if untimed:
            parts.append(f"No timing: {'; '.join(untimed)}.")
    if "int4_gemm" in quantized:
        parts.append(
            "int4_gemm: Helion's format has no scales (0.5 bytes per weight; MLX's "
            f"{INT4_MLX_BYTES:g})."
        )
    return " ".join(parts)


def quantized_line(
    quantized: list[str], int4: dict[str, dict[str, dict[str, int]]]
) -> str:
    """Why the quantized operators' speedups over torch eager are large, from
    what PyTorch's cells ran (``int4``, ``pytorch_int4``'s counts): the
    operators whose torch eager and torch.compile cells all dequantize the
    whole weight on every call (``dequantizes``), against Helion and MLX
    reading the packed weight (on q6k_matmul, which MLX has no kernel for,
    llama.cpp's kernels in MLX's runtime); and per other operator what each
    PyTorch system's cells show."""
    systems = (("torch_eager", "torch eager"), ("torch_compile", "torch.compile"))
    both = [k for k in quantized if all(dequantizes(int4, s, k) for s, _ in systems)]
    parts = []
    if both:
        others = [k for k in both if k != "q6k_matmul"]
        readers = (
            "Helion and MLX read the packed weight"
            if len(others) == len(both)
            else "Helion and llama.cpp (in MLX's runtime) read the packed weight"
            if not others
            else f"Helion reads the packed weight, as do MLX on {', '.join(others)} "
            "and llama.cpp's kernels (in MLX's runtime) on q6k_matmul"
        )
        parts.append(
            f"{', '.join(both)}: torch eager and torch.compile run PyTorch code that "
            f"dequantizes the whole weight on every call; {readers}."
            + (
                " PyTorch's int4 MPS kernel (_weight_int4pack_mm) has its own packed "
                "layout, which these eager arms do not use."
                if any(k in INT4_OPS for k in both)
                else ""
            )
        )
    for k in quantized:
        if k not in both:
            parts.append(
                f"{k}: "
                + "; ".join(f"{name} {int4_shapes(int4, s, k)}" for s, name in systems)
                + "."
            )
    return " ".join(parts)


def dequantizes(
    int4: dict[str, dict[str, dict[str, int]]], system: str, k: str
) -> bool:
    """Whether every shape of ``k`` the PyTorch system timed recorded
    dispatches without PyTorch's int4 kernel (true without counts, as
    q6k_matmul's eager arm in ops/ does, and the 4-bit ones do past
    ``ops/_int4pack.takes_kernel``'s rows and did at every row count before
    manifest llm-6)."""
    n = (int4.get(system) or {}).get(k)
    return n is None or (n["timed"] > 0 and n["int4pack"] == 0 and n["unrecorded"] == 0)


def int4_shapes(int4: dict[str, dict[str, dict[str, int]]], system: str, k: str) -> str:
    """What a PyTorch system's cells of ``k`` show, from their counts: the
    shapes running PyTorch's int4 kernel, dequantizing, and recording no
    dispatches, or that it timed none."""
    n = (int4.get(system) or {}).get(k)
    if n is None:
        return "dequantizes the whole weight on every call"
    if not n["timed"]:
        return "has no timing on it"
    dequant = n["timed"] - n["int4pack"] - n["unrecorded"]
    parts = []
    if n["int4pack"]:
        parts.append(
            "runs PyTorch's int4 MPS kernel (_weight_int4pack_mm) on "
            + (
                "every shape"
                if n["int4pack"] == n["timed"]
                else f"{n['int4pack']} of {n['timed']} shapes"
            )
        )
    if dequant:
        parts.append(
            "dequantizes the whole weight on "
            + (
                "every call"
                if dequant == n["timed"]
                else f"{dequant} of {n['timed']} shapes"
            )
        )
    if n["unrecorded"]:
        parts.append(
            f"recorded no kernel names on {n['unrecorded']} of {n['timed']} shapes"
        )
    return ", ".join(parts)


def pytorch_int4(rdir: Path) -> dict[str, dict[str, dict[str, int]]]:
    """Per PyTorch system (torch eager, torch.compile) and quantized operator,
    the suite shapes the system timed, and of them how many recorded
    PyTorch's int4 MPS kernel (an ``INT4PACK`` kernel) among their dispatches
    and how many recorded no kernel names (no dispatches, or only the
    tracer's placeholders: ``named``)."""
    cells = suite_cells(rdir)
    out: dict[str, dict[str, dict[str, int]]] = {}
    for system in ("torch_eager", "torch_compile"):
        out[system] = {}
        for kernel in QUANTIZED:
            rows = [r for r in cells if r["kernel"] == kernel]
            if not rows:
                continue
            names = [
                str(r.get(f"{system}_kernels") or "")
                for r in rows
                if cell_ratio(r, system, LAT)
            ]
            out[system][kernel] = {
                "timed": len(names),
                "int4pack": sum(INT4PACK in n for n in names),
                "unrecorded": sum(INT4PACK not in n and not named(n) for n in names),
            }
    return out


def named(kernels: str) -> bool:
    """Whether a ``<system>_kernels`` field names a kernel: an entry that is
    not the tracer's placeholder for a dispatch it could not name (``?``, or
    ``pso:...`` for a pipeline it did not see created), nor a blit (``|copy``,
    ``|fill``)."""
    names = (entry.rpartition("x")[0] for entry in kernels.split(";") if entry)
    return any(n != "?" and not n.startswith(("pso:", "|")) for n in names)


def regime_figures(rdir: Path) -> dict[str, dict[str, Any]]:
    """Helion's suite geomeans by latency over torch eager and over MLX
    (mx.compile for the fused chains; RoPE's rows chosen as
    ``operator_rows`` does for the suite against MLX), over the shapes with a
    ratio in both GPU-clock regimes: as the plots report them (each system in
    its faster regime: the ratio of the two best medians) and with both
    systems held to one regime (the median of paired block ratios in it)."""
    cells = suite_cells(rdir)
    fast = [
        r
        for r in cells
        if r["kernel"] == "rope" and fast_rope(r) and cell_ratio(r, "mlx", LAT)
    ]
    rope_fast = (
        [
            r
            for r in load_csv(rdir / "t2_cells.csv")
            if r.get("kernel") == "rope_fast"
            and r.get("status") == "ok"
            and cell_ratio(r, "mlx", LAT)
        ]
        if not fast
        else []
    )
    rope = fast or rope_fast or [r for r in cells if r["kernel"] == "rope"]
    against = {
        "torch_eager": [(r, "torch_eager") for r in cells],
        "mlx": [
            (r, "mlx_compile" if r["kernel"] in CHAINS else "mlx")
            for r in cells
            if r["kernel"] != "rope"
        ]
        + [(r, "mlx") for r in rope],
    }
    out = {}
    for base, pairs in against.items():
        rows = [
            [cell_ratio(r, col, m) for m in (LAT, f"{LAT}_hold", f"{LAT}_handoff")]
            for r, col in pairs
        ]
        rows = [v for v in rows if all(v)]
        out[base] = {
            "shapes": len(rows),
            "reported": gmean([v[0] for v in rows]),
            "hold": gmean([v[1] for v in rows]),
            "handoff": gmean([v[2] for v in rows]),
        }
    return out


def mlx_arm_notes(ops: list[dict[str, Any]]) -> str:
    """``MLX_ARM_NOTES`` for the operators with an MLX value, as one
    sentence each."""
    return " ".join(
        f"{o['kernel']}'s MLX cell: {MLX_ARM_NOTES[o['kernel']]}."
        for o in ops
        if o["kernel"] in MLX_ARM_NOTES and o["values"].get("mlx")
    )


def third(o: dict[str, Any]) -> str:
    """The system of an operator's third cell: llama.cpp on q6k_matmul,
    else MLX."""
    return "llamacpp" if o["kernel"] == "q6k_matmul" else "mlx"


def operator_means(ops: list[dict[str, Any]]) -> dict[str, tuple[float, int]]:
    """Per Plot 1 system, the geomean of its per-operator geomeans (each
    operator counted once, whatever its number of shapes) and how many
    operators it has values for."""
    out: dict[str, tuple[float, int]] = {}
    for system, _, _ in SCORE_ROWS:
        means = [gmean(o["values"].get(system) or []) for o in ops]
        got = [m for m in means if m]
        if got and (g := gmean(got)):
            out[system] = (g, len(got))
    return out


def plot_operator_scorecard(
    ops: list[dict[str, Any]],
    suite: dict[str, dict[str, Any]],
    out: Path,
    chip: str,
    int4_native: dict[str, dict[str, dict[str, int]]],
) -> str | None:
    """Plot 1: per operator a column of cells, Helion, torch.compile and MLX
    (llama.cpp for q6k_matmul), each the system's latency speedup over
    torch eager (geomean over the operator's shapes), its value printed and
    its color by ``score_color``. Columns are grouped by family under a
    header, separated by thin rules, sorted by Helion within each; the
    operators whose MLX arm is mx.compile are marked †; a missing value is
    a grey "—" with its reason in the footnote. A last column, set apart
    and framed, holds each system's geomean over the operators, each
    operator counted once (``operator_means``), colored the same way."""
    ops = [o for o in ops if o["values"].get("helion")]
    if not ops:
        return None
    named = {k for _, members in OPERATOR_FAMILIES for k in members}
    cols: list[dict[str, Any]] = []
    blocks: list[tuple[int, int, str]] = []
    for header, members in OPERATOR_FAMILIES:
        group = sorted(
            (
                o
                for o in ops
                if (o["kernel"] in members if members else o["kernel"] not in named)
            ),
            key=lambda o: -(gmean(o["values"]["helion"]) or 0),
        )
        if group:
            blocks.append((len(cols), len(cols) + len(group), header))
            cols += group
    title, subtitle, footnote = operator_plot_text(ops, suite, chip, int4_native)
    footnote = [w for line in footnote for w in textwrap.wrap(line, FOOTNOTE_CHARS)]
    top_in, cells_in, labels_in, note_in = 1.45, 1.35, 1.35, 0.22
    height = top_in + cells_in + labels_in + note_in * len(footnote) + 0.3
    fig = plt.figure(figsize=(SCORE_W, height), dpi=DPI)

    def fy(inches: float) -> float:
        """A height ``inches`` below the figure's top, as a figure fraction."""
        return 1 - inches / height

    left, right = 0.12, 0.985
    fig.text(
        0.054,
        fy(0.42),
        title,
        fontsize=21,
        fontweight="bold",
        color=PLOT_INK,
        ha="left",
        va="center",
    )
    fig.text(
        0.054,
        fy(0.78),
        subtitle,
        fontsize=13,
        color=PLOT_NOTE_C,
        ha="left",
        va="center",
    )
    ax = fig.add_axes((left, fy(top_in + cells_in), right - left, cells_in / height))
    renderer = fig.canvas.get_renderer()  # pyrefly: ignore[missing-attribute]
    n = len(SCORE_ROWS)
    suite_x = len(cols) + SCORE_SUITE_GAP
    # The limits first: fit_in_cell measures a cell in display space.
    ax.set_xlim(0, suite_x + 1)
    ax.set_ylim(0, n)
    for x, o in enumerate(cols):
        for i, (system, _, _) in enumerate(SCORE_ROWS):
            y = n - 1 - i
            vals = o["values"].get(system)
            if not vals:
                ax.add_patch(
                    Rectangle(
                        (x, y), 1, 1, facecolor=SCORE_MISSING, edgecolor="white", lw=1.5
                    )
                )
                ax.text(
                    x + 0.5,
                    y + 0.5,
                    "—",
                    ha="center",
                    va="center",
                    fontsize=SCORE_VALUE_PT,
                    color="#999999",
                )
                continue
            v = gmean(vals) or 1.0
            color, dark = score_color(v)
            ink = "white" if dark else PLOT_INK
            ax.add_patch(
                Rectangle((x, y), 1, 1, facecolor=color, edgecolor="white", lw=1.5)
            )
            tagged = system == "mlx" and third(o) == "llamacpp"
            ax.text(
                x + 0.5,
                y + (0.62 if tagged else 0.5),
                column_value(v),
                ha="center",
                va="center",
                fontsize=SCORE_VALUE_PT,
                fontweight="bold",
                color=ink,
            )
            if tagged:
                ax.add_patch(
                    Rectangle(
                        (x + SCORE_INSET, y + SCORE_INSET),
                        1 - 2 * SCORE_INSET,
                        1 - 2 * SCORE_INSET,
                        facecolor="none",
                        edgecolor=LLAMACPP_C,
                        lw=SCORE_OUTLINE_PT,
                        # Above the neighbouring cells' white edges.
                        zorder=3,
                    )
                )
                fit_in_cell(ax, renderer, x, y + 0.27, "llama.cpp", ink)
    means = operator_means(cols)
    # The MLX row's third cell on q6k_matmul is llama.cpp's kernels, and so is
    # that operator's share of the row's Suite value: its cell carries a ‡
    # under the value, which the footnote's note on the orange outline explains.
    mixed = any(third(o) == "llamacpp" and o["values"].get("mlx") for o in cols)
    for i, (system, _, _) in enumerate(SCORE_ROWS):
        y = n - 1 - i
        v, covered = means.get(system, (None, 0))
        if v:
            color, dark = score_color(v)
            ink, text = ("white" if dark else PLOT_INK), column_value(v)
        else:
            color, ink, text = SCORE_MISSING, "#999999", "—"
        ax.add_patch(
            Rectangle((suite_x, y), 1, 1, facecolor=color, edgecolor="white", lw=1.5)
        )
        tags = [f"{covered} of {len(cols)}"] if v and covered < len(cols) else []
        if v and system == "mlx" and mixed:
            tags.append("‡")
        ax.text(
            suite_x + 0.5,
            y + (0.62 if tags else 0.5),
            text,
            ha="center",
            va="center",
            fontsize=SCORE_VALUE_PT,
            fontweight="bold",
            color=ink,
        )
        if tags:
            fit_in_cell(ax, renderer, suite_x, y + 0.27, " ".join(tags), ink)
    ax.add_patch(
        Rectangle(
            (suite_x, 0),
            1,
            n,
            facecolor="none",
            edgecolor=PLOT_INK,
            lw=1.2,
            zorder=3,
            clip_on=False,
        )
    )
    ax.text(
        suite_x + 0.5,
        n + 0.12,
        "Suite",
        ha="center",
        va="bottom",
        fontsize=12,
        fontweight="bold",
        color=PLOT_INK,
    )
    for a, b, header in blocks:
        if a:
            ax.axvline(a, color=PLOT_INK, lw=1.2)
        ax.text(
            (a + b) / 2,
            n + 0.12,
            header,
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
            color=PLOT_INK,
        )
    ax.set_yticks([n - 1 - i + 0.5 for i in range(n)])
    ax.set_yticklabels([name for _, name, _ in SCORE_ROWS], fontsize=11.5)
    for label, (_, _, color) in zip(ax.get_yticklabels(), SCORE_ROWS, strict=True):
        label.set_color(color)
        label.set_fontweight("bold")
    ax.set_xticks([x + 0.5 for x in range(len(cols))] + [suite_x + 0.5])
    ax.set_xticklabels(
        [o["kernel"] + (" †" if o["mlx_as"] == "mx.compile" else "") for o in cols]
        + [f"all {len(cols)} operators"],
        rotation=45,
        ha="right",
        rotation_mode="anchor",
        fontsize=10,
        color=PLOT_INK,
    )
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    score_key(fig, fy(0.36))
    for j, line in enumerate(footnote):
        fig.text(
            0.054,
            fy(height - 0.22 - note_in * (len(footnote) - 1 - j)),
            line,
            fontsize=10,
            color=PLOT_NOTE_C,
            ha="left",
            va="center",
        )
    return save(fig, out, "plot1_operators.png")


def fit_in_cell(
    ax: Axes, renderer: RendererBase, x: float, y: float, text: str, ink: str
) -> Text:
    """``text`` centered in cell column ``x`` at height ``y``, at the largest
    size from 7 pt down that leaves 2 px either side of it inside the cell's
    outline (``SCORE_INSET``, ``SCORE_OUTLINE_PT``)."""
    cell = ax.transData.transform((x + 1, 0))[0] - ax.transData.transform((x, 0))[0]
    line = SCORE_OUTLINE_PT * ax.figure.dpi / 72
    room = cell * (1 - 2 * SCORE_INSET) - 2 * line - 4
    label = ax.text(x + 0.5, y, text, ha="center", va="center", color=ink, zorder=4)
    for size in (7.0, 6.5, 6.0, 5.5, 5.0):
        label.set_fontsize(size)
        if label.get_window_extent(renderer).width <= room:
            break
    return label


def score_key(fig: Figure, y: float) -> None:
    """The cell colors' key, top right: the colors at 0.5x to 16x."""
    stops = (SCORE_SLOW, 0.71, 1.0, 2.0, 4.0, 8.0, SCORE_FAST)
    key = fig.add_axes((0.72, y, 0.265, 0.13 / fig.get_figheight()))
    for i, v in enumerate(stops):
        key.add_patch(
            Rectangle((i, 0), 1, 1, facecolor=score_color(v)[0], edgecolor="white")
        )
        if v == 1.0:
            # White on white: a thin grey border, so it does not read as a gap.
            key.add_patch(
                Rectangle(
                    (i, 0),
                    1,
                    1,
                    facecolor="none",
                    edgecolor=SCORE_KEY_EDGE,
                    lw=0.6,
                    zorder=3,
                    # Its outer half lies past the key's axes.
                    clip_on=False,
                )
            )
        key.text(
            i + 0.5,
            -0.25,
            f"{v:g}×",
            ha="center",
            va="top",
            fontsize=8.5,
            color=PLOT_NOTE_C,
        )
    key.set_xlim(0, len(stops))
    key.set_ylim(0, 1)
    key.axis("off")


def extent(text: Text, renderer: RendererBase) -> Bbox:
    """A label's or note's footprint in display space: its white box when it
    has one (the padding included), else its text."""
    patch = text.get_bbox_patch()
    if patch is None:
        return text.get_window_extent(renderer)
    text.update_bbox_position_size(renderer)
    return patch.get_window_extent(renderer)


def clear_labels(ax: Axes, labels: dict[int, list[Text]]) -> None:
    """Within each operator's group of bars, move a value label that would
    overlap the one above it along its row, away from 1x, until it clears;
    a label that would leave the axes stays where it was."""
    renderer = ax.figure.canvas.get_renderer()  # pyrefly: ignore[missing-attribute]
    frame = ax.get_window_extent(renderer)
    for texts in labels.values():
        placed: list[Text] = []
        for t in sorted(texts, key=lambda t: -t.get_position()[1]):
            start = t.get_position()[0]
            moved = True
            while moved:
                moved = False
                box = extent(t, renderer)
                for other in placed:
                    o = extent(other, renderer)
                    if box.overlaps(o):
                        right = t.get_horizontalalignment() == "left"
                        moved = shift_past(ax, t, box, o.x1 + 4 if right else o.x0 - 4)
                        break
            box = extent(t, renderer)
            if box.x0 < frame.x0 or box.x1 > frame.x1:
                t.set_x(start)
            placed.append(t)


# How far a note may move up or down from its row, in rows, nearest first.
NOTE_SHIFTS = (0.0, -0.04, 0.04, -0.08, 0.08, -0.12, 0.12, -0.16, 0.16)


def place_notes(
    ax: Axes,
    notes: list[tuple[float, str]],
    labels: dict[int, list[Text]],
    lo: float,
    hi: float,
) -> None:
    """Each missing bar's note, on a white box, inside the axes and clear of
    every value label and earlier note: beside 1x on the side with more
    room, else on the other; in its row, else moved up or down within a
    sixth of a row, else pushed along its row past what it meets. Failing
    all of those, beside 1x in its row on the side with more room."""
    first = "right" if math.log(hi) >= math.log(1 / lo) else "left"
    sides = (first, "left" if first == "right" else "right")
    others = [t for texts in labels.values() for t in texts]
    for y, note in notes:
        text = ax.text(
            1.0,
            y,
            note,
            va="center",
            fontsize=VALUE_PT,
            style="italic",
            color="#222",
            zorder=LABEL_Z,
            bbox=LABEL_BOX,
        )
        if not place_note(ax, text, y, sides, others):
            set_beside_one(text, first, y)
        others.append(text)


def set_beside_one(text: Text, side: str, y: float) -> None:
    text.set_x(1.07 if side == "right" else 1 / 1.07)
    text.set_horizontalalignment("left" if side == "right" else "right")
    text.set_y(y)


def place_note(
    ax: Axes, text: Text, y: float, sides: tuple[str, str], others: list[Text]
) -> bool:
    """Move ``text`` to the first spot ``place_notes`` names where its box is
    inside the axes and meets none of ``others`` and no bar; False when
    there is none."""
    renderer = ax.figure.canvas.get_renderer()  # pyrefly: ignore[missing-attribute]
    frame = ax.get_window_extent(renderer)
    bars = [p.get_window_extent(renderer) for p in ax.patches]

    def met() -> list[Bbox]:
        box = extent(text, renderer)
        boxes = [extent(t, renderer) for t in others] + bars
        return [b for b in boxes if b.overlaps(box)]

    def inside() -> bool:
        box = extent(text, renderer)
        return (
            frame.x0 + 4 <= box.x0
            and box.x1 <= frame.x1 - 4
            and frame.y0 <= box.y0
            and box.y1 <= frame.y1
        )

    for side in sides:
        for dy in NOTE_SHIFTS:
            set_beside_one(text, side, y + dy)
            if inside() and not met():
                return True
        set_beside_one(text, side, y)
        while (boxes := met()) and inside():
            edge = (
                max(b.x1 for b in boxes) + 6
                if side == "right"
                else min(b.x0 for b in boxes) - 6
            )
            if not shift_past(ax, text, extent(text, renderer), edge):
                break
        if inside() and not met():
            return True
    return False


def shift_past(ax: Axes, text: Text, box: Bbox, edge: float) -> bool:
    """Move ``text`` along its row so that its drawn box (``box``, padding
    included) starts at display x ``edge`` (a left-aligned text) or ends
    there (a right-aligned one); False when that would not move it away
    from 1x, so that a caller's loop always ends."""
    anchor = ax.transData.transform(text.get_position())[0]
    if text.get_horizontalalignment() == "left":
        target = edge + (anchor - box.x0)
        if target <= anchor:
            return False
    else:
        target = edge - (box.x1 - anchor)
        if target >= anchor:
            return False
    text.set_x(ax.transData.inverted().transform((target, 0))[0])
    return True


# Track 2's cells in the order Plot 2 draws them; RoPE is mlx-lm's
# mx.fast.rope.
FRAGMENT_LABELS = {
    "gptoss": "gpt-oss sliding window",
    "gemma3": "Gemma 3 sliding window",
    "gemma2": "Gemma 2 softcapped attention",
    "conv": "Qwen3-Next short conv + SiLU",
    "gnn": "Nemotron-H gated RMSNorm",
    "gnq": "Qwen3-Next gated RMSNorm",
    "rope_fast": "RoPE on q and k",
}


def label_key(label: object) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", str(label)))


def kernel_count(rows: list[dict[str, Any]], provider: str) -> str:
    """A provider's compute dispatches per call over a group's cells."""
    counts = sorted(
        {
            int(v)
            for r in rows
            if isinstance(v := r.get(f"{provider}_compute_per_call"), float)
        }
    )
    if not counts:
        return "?"
    return str(counts[0]) if len(counts) == 1 else f"{counts[0]}-{counts[-1]}"


def cell_label(v: object) -> str:
    """A cell's shape label as written (CSV reading turns "1" into 1.0)."""
    return str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)


def fragment_groups(rdir: Path) -> list[dict[str, Any]]:
    """Plot 2's data: Track 2's cells by pattern, with each side's kernels
    per call."""
    rows = [r for r in load_csv(rdir / "t2_cells.csv") if r.get("status") == "ok"]
    out = []
    for case, label in FRAGMENT_LABELS.items():
        rs = sorted(
            (r for r in rows if r.get("kernel") == case),
            key=lambda r: label_key(r.get("label")),
        )
        if not rs:
            continue
        theirs, ours = kernel_count(rs, "mlx"), kernel_count(rs, "helion")
        noun = "kernel" if theirs == "1" else "kernels"
        out.append(
            {
                "case": case,
                "label": label,
                "rows": rs,
                "kernels": f"mlx-lm {theirs} {noun} -> Helion {ours}",
                "lat": gmean([r.get(f"mlx_{LAT}") for r in rs]),
                "gpu": gmean([r.get(f"mlx_{GPU}") for r in rs]),
            }
        )
    return out


def plot_fragments(groups: list[dict[str, Any]], out: Path, chip: str) -> str | None:
    """Plot 2: every Track 2 cell, one Helion kernel against mlx-lm's code
    (1x), grouped by pattern under headers naming each side's kernels."""
    if not groups:
        return None
    rows: list[dict[str, Any]] = []
    for g in groups:
        rows.append({"header": f"{g['label']}: {g['kernels']}"})
        rows += [
            {
                "label": cell_label(r.get("label")),
                "lat": r.get(f"mlx_{LAT}"),
                "gpu": r.get(f"mlx_{GPU}"),
            }
            for r in g["rows"]
        ]
    height = chart_height(len(rows), 1.7)
    fig, ax = plt.subplots(figsize=(CHART_W, height))
    hbar_rows(ax, rows, "mlx-lm")
    ax.set_xlabel("speedup over mlx-lm's code (log scale)", fontsize=VALUE_PT)
    ax.set_title(
        f"Model fragments on {chip}: one Helion kernel vs mlx-lm's code\n"
        "(both in MLX's runtime; each header: kernels per call)",
        fontsize=13,
        pad=20,
    )
    fig.legend(handles=ROW_LEGEND, loc="lower center", ncol=3, fontsize=VALUE_PT)
    fig.tight_layout(rect=(0, 0.4 / height, 1, 1))
    return save(fig, out, "plot2_fragments.png")


def inductor_graphs(
    t3: dict[str, Any] | None, graphs_csv: Path | None
) -> list[dict[str, Any]]:
    """Track 3's qualified graphs from the t3_graphs.csv beside its summary,
    when it holds the summary's graphs."""
    n = (t3 or {}).get("numbers") or {}
    graphs = [
        r
        for r in (load_csv(graphs_csv) if graphs_csv else [])
        if r.get("status") == "qualified"
    ]
    return graphs if graphs and len(graphs) == n.get("qualified") else []


def inductor_label(r: dict[str, Any]) -> str:
    """A graph's x-axis label: its reduction pattern, the id without its hash."""
    return str(r.get("id")).rsplit("_", 1)[0]


def plot_inductor(
    t3: dict[str, Any] | None, graphs: list[dict[str, Any]], out: Path, chip: str
) -> str | None:
    """Plot 3: Track 3's graphs along the x-axis, grouped by family, each bar
    Helion inside torch.compile over stock torch.compile (Inductor, 1x) by
    wall time per call, with each family's geomean."""
    n = (t3 or {}).get("numbers") or {}
    if not graphs:
        return None

    def num_or_none(v: object) -> float | None:
        return v if isinstance(v, float) and v > 0 else None

    def times(v: object) -> str:
        return f"{v:.2f}×" if isinstance(v, float) and v > 0 else "–"

    bars: list[tuple[float, float]] = []
    ticks: list[tuple[float, str]] = []
    groups: list[tuple[float, float, str, dict[str, Any]]] = []
    x = 0.0
    for fam, fv in sorted(
        (n.get("families") or {}).items(), key=lambda kv: -(kv[1]["geomean"] or 0)
    ):
        rs = sorted(
            (r for r in graphs if r.get("family") == fam),
            key=lambda r: -(num_or_none(r.get("speedup")) or 0),
        )
        x0 = x
        for r in rs:
            v = num_or_none(r.get("speedup"))
            if v is not None:
                bars.append((x, v))
            ticks.append((x, inductor_label(r)))
            x += 1
        groups.append((x0, x - 1, str(fam), fv))
        x += 1
    if not bars:
        return None
    top = max(v for _, v in bars)
    fig, ax = plt.subplots(figsize=(CHART_W, 9.0))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.bar([b[0] for b in bars], [b[1] for b in bars], 0.72, color=HELION_C, zorder=3)
    for bx, v in bars:
        ax.text(
            bx,
            v + 0.04 * top,
            f"{v:.2f}×",
            rotation=90,
            ha="center",
            va="bottom",
            fontsize=VALUE_PT,
            color=LOSS_C if v < 1 else "#222222",
            bbox=LABEL_BOX,
            zorder=LABEL_Z,
        )
    ax.axhline(1.0, color=INDUCTOR_C, lw=1.8, ls="--", zorder=4)
    for i, (x0, x1, fam, fv) in enumerate(groups):
        gw = fv.get("geomean")
        if isinstance(gw, float) and gw > 0:
            ax.hlines(
                gw, x0 - 0.45, x1 + 0.45, colors="#1c3d73", lw=1.6, ls=":", zorder=5
            )
        name, _, why = fam.partition(" (")
        head = name + (f"\n({why}" if why else "")
        ax.text(
            (x0 + x1) / 2,
            1.02,
            f"{head}\n{fv['n']} graph{'s' if fv['n'] != 1 else ''}, "
            f"{fv['wins']} faster\ngeomean {times(gw)}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=VALUE_PT,
            color="#222222",
        )
        if i:
            ax.axvline(x0 - 1, color="#dddddd", lw=1.0, zorder=1)
    ax.set_xticks([t[0] for t in ticks])
    ax.set_xticklabels([t[1] for t in ticks], rotation=90, fontsize=VALUE_PT)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.8, x - 1.2)
    ax.set_ylim(0, max(top, 1.0) * 1.22)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.tick_params(axis="y", labelsize=TICK_PT)
    ax.grid(axis="y", color="#eeeeee", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylabel(
        "speedup over stock torch.compile\n(wall time per call)", fontsize=VALUE_PT
    )
    fig.suptitle(
        f"Helion as torch.compile's backend vs stock Inductor on {chip}\n"
        f"{n.get('qualified') or len(graphs)} memory-bound graphs: geomean "
        f"{times(n.get('geomean'))}, Helion faster on {n.get('wins')}",
        fontsize=13,
        y=0.985,
    )
    fig.legend(
        handles=[
            Patch(color=HELION_C, label="Helion as torch.compile's backend"),
            Line2D(
                [],
                [],
                color=INDUCTOR_C,
                ls="--",
                lw=1.8,
                label="stock torch.compile (Inductor) = 1×",
            ),
            Line2D([], [], color="#1c3d73", ls=":", lw=1.6, label="family geomean"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.03),
        ncol=3,
        fontsize=VALUE_PT,
        frameon=False,
    )
    fig.text(
        0.5,
        0.01,
        "Under each bar: the graph's reduction pattern. Red values: Helion slower.",
        ha="center",
        va="bottom",
        fontsize=VALUE_PT,
        color="#555555",
    )
    fig.subplots_adjust(left=0.085, right=0.99, top=0.835, bottom=0.305)
    return save(fig, out, "plot3_inductor.png")


# Track 4's rows of Plot 4: (panel, title, engine), and per panel its
# checkpoints in the order the row draws them.
T4_PANELS = (
    ("gguf", "GGUF Q4_K_M", "llama.cpp"),
    ("mlx4", "mlx-lm 4-bit checkpoints", "mlx-lm"),
)
T4_ROW_NOTE = {
    "gguf": "All three configurations use the same GGUF file",
    "mlx4": "All three configurations use the same checkpoint",
}
T4_ORDER = {
    "gguf": ("qwen35-27b-gguf", "llama31-8b-gguf", "gemma3-12b-gguf"),
    "mlx4": ("qwen35-27b-mlx4", "llama31-8b-mlx4", "glimmer-30b-mlx4"),
}
T4_MODEL = {
    "qwen35-27b": "Qwen3.5-27B",
    "llama31-8b": "Llama 3.1 8B",
    "gemma3-12b": "Gemma 3 12B",
    "glimmer-30b": "Muse Glimmer 30B",
}
# How the TL;DR names each panel's checkpoints.
T4_SHORT = {"GGUF Q4_K_M": "GGUF Q4_K_M", "mlx-lm 4-bit checkpoints": "MLX 4-bit"}
# The measurements in the order Plot 4 draws them, with their names there.
T4_LABELS = ("tg128", "verify1", "verify4", "verify16", "pp2048")
T4_LABEL_NAME = {
    "tg128": "Decode",
    "verify1": "Verify\n1 token",
    "verify4": "Verify\n4 tokens",
    "verify16": "Verify\n16 tokens",
    "pp2048": "Prefill\n2,048",
}
# The figure's colors: Transformers + Helion blue, llama.cpp orange, mlx-lm
# purple (each row's header in its engine's color), text in a dark slate.
T4_ENGINE_C = {"llamacpp": LLAMACPP_C, "mlxlm": MLX_C}
T4_HELION_C = HELION_C
T4_INK = PLOT_INK
T4_NOTE_C = PLOT_NOTE_C
# Plot 4's footnote, two short lines in small type (the report's text under the plot
# gives the rest, the decode rule among it): the measurements, with the prefill clause
# when the checkpoint of a drawn prefill bar has first repetitions listed as capped
# (the summary's ``first_rep_capped``); then the chip and rounds, with the GGUF stock
# path when a GGUF row is drawn and its Qwen3.5 clause.
T4_FOOTNOTE_DV = (
    "Decode: time per generated token. Verify: one forward pass over 1, 4 or 16 new "
    "tokens at a 1,024-token context."
)
T4_FOOTNOTE_PREFILL = "Prefill: one 2,048-token prompt"
T4_FOOTNOTE = T4_FOOTNOTE_DV + " " + T4_FOOTNOTE_PREFILL
T4_CAPPED = "; some ran partly thermally throttled (appendix)"
# The prefill clause when every drawn prefill bar comes from a prefill-only run (the
# summary's ``prefill_runs``): the prompt after its context, timed cooled with the clock up.
T4_COOLED = " after a {depth:,}-token context, timed on a cooled GPU with its clock up"
T4_GGUF = " Stock Transformers unpacks GGUF weights to float32 above 8 tokens"
T4_GDN = " and runs PyTorch's gated delta net on Qwen3.5-27B GGUF"
T4_FOOT_PT = 8
# Plot 4's height in inches; the layout places everything in inches from the top.
T4_FIG_H = 7.5


def t4_prefill_cooled(t4: dict[str, Any] | None) -> set[str]:
    """The checkpoints whose prefill rows come from a prefill-only run (the summary's
    ``prefill_runs``: one prompt timed per round after a warm-up and a GPU cooldown)."""
    return {
        n for run in (t4 or {}).get("prefill_runs") or [] for n in run["checkpoints"]
    }


def t4_drawn_prefills(t4: dict[str, Any] | None) -> set[str]:
    """The checkpoints of Plot 4's drawn prefill bars (rows over stock that ``t4_ok``)."""
    return {
        str(r.get("checkpoint"))
        for r in t4_rows(t4)
        if r.get("label") == "pp2048" and t4_ok(r)
    }


def t4_all_cooled(t4: dict[str, Any] | None) -> bool:
    """Every drawn prefill bar comes from prefill-only runs at one context length."""
    drawn = t4_drawn_prefills(t4)
    return (
        bool(drawn)
        and drawn <= t4_prefill_cooled(t4)
        and len(t4_prefill_depths(t4)) == 1
    )


def t4_label_name(label: str, t4: dict[str, Any] | None) -> str:
    """A measurement's tick label; prefill's names its context on a third line when every
    drawn prefill bar comes from prefill-only runs at one context length (``t4_all_cooled``:
    "Prefill\n2,048\nat 1,024", narrow enough beside "16 tokens")."""
    if label == "pp2048" and t4_all_cooled(t4):
        return f"{T4_LABEL_NAME[label]}\nat {t4_prefill_depths(t4)[0]:,}"
    return T4_LABEL_NAME[label]


def t4_clock_up_s(t4: dict[str, Any] | None) -> float | None:
    """The burst length of the summary's prefill-only runs (``clock_up_s``; None for a summary
    without it, from before the burst)."""
    runs = (t4 or {}).get("prefill_runs") or []
    if not runs or any(run.get("clock_up_s") is None for run in runs):
        return None
    return max(float(run["clock_up_s"]) for run in runs)


def t4_prefill_cools(t4: dict[str, Any] | None) -> list[float]:
    """The cooldowns of the summary's prefill-only runs (``prefill_cool_s``)."""
    return sorted(
        {
            float(run["prefill_cool_s"])
            for run in (t4 or {}).get("prefill_runs") or []
            if run.get("prefill_cool_s") is not None
        }
    )


def t4_prefill_depths(t4: dict[str, Any] | None) -> list[int]:
    """The context lengths of the summary's prefill-only runs (``prefill_depth``)."""
    return sorted(
        {
            int(run.get("prefill_depth") or 0)
            for run in (t4 or {}).get("prefill_runs") or []
        }
    )


def t4_rows(t4: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Track 4's rows over stock Transformers (a summary from before them, whose rows hold
    Helion over the engines, has none)."""
    rows = ((t4 or {}).get("numbers") or {}).get("rows") or []
    return [
        r
        for r in rows
        if isinstance(r, dict) and r.get("baseline") == "stock Transformers"
    ]


def t4_ok(r: dict[str, Any]) -> bool:
    v = r.get("speedup")
    return r.get("status") == "ok" and isinstance(v, (int, float)) and v > 0


def t4_summary(
    t4: dict[str, Any] | None,
) -> list[tuple[str, str, float | None, float | None, int, float | None]]:
    """Per panel: (title, engine, Transformers + Helion's prefill and decode
    geomeans over stock Transformers across models, models, and the engine's
    geomean over stock Transformers across models and measurements)."""
    out = []
    rows = [r for r in t4_rows(t4) if t4_ok(r)]
    for key, title, base in T4_PANELS:
        hr = [r for r in rows if r.get("panel") == key and r.get("system") == "helion"]
        er = [r for r in rows if r.get("panel") == key and r.get("system") != "helion"]
        if hr:
            out.append(
                (
                    title,
                    base,
                    gmean(
                        [float(r["speedup"]) for r in hr if r.get("phase") == "prefill"]
                    ),
                    gmean(
                        [float(r["speedup"]) for r in hr if r.get("phase") == "decode"]
                    ),
                    len({r.get("model") for r in hr}),
                    gmean([float(r["speedup"]) for r in er]),
                )
            )
    return out


def phases(prefill: float | None, decode: float | None, mark: str = "") -> str:
    """'prefill X and decode Y', leaving out a phase without a result."""
    return " and ".join(
        f"{name} {mark}{fx(v)}{mark}"
        for name, v in (("prefill", prefill), ("decode", decode))
        if v is not None
    )


def num(v: object) -> TypeGuard[float]:
    """A JSON number (not a bool)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def t4_check_entries(t4: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    checks = ((t4 or {}).get("numbers") or {}).get("checks") or {}
    return {str(k): c for k, c in checks.items() if isinstance(c, dict)}


def t4_present(t4: dict[str, Any] | None) -> bool:
    """Whether Track 4's summary holds anything: timing rows or checks."""
    return bool(t4_rows(t4) or t4_check_entries(t4))


def t4_panel_rows(
    rows: list[dict[str, Any]], checkpoint: str
) -> dict[tuple[str, str], dict[str, Any]]:
    """A checkpoint's rows by (label, "helion" or "engine")."""
    return {
        (str(r.get("label")), "helion" if r.get("system") == "helion" else "engine"): r
        for r in rows
        if r.get("checkpoint") == checkpoint
    }


def t4_value(v: float) -> str:
    """A Plot 4 bar's value as the figure writes it: two decimals below 2x, one
    from 2x up ("1.13×", "6.8×")."""
    return f"{v:.2f}×" if v < 2 else f"{v:.1f}×"


def t4_unclash(
    fig: Figure,
    labels: list[Text],
    values: list[float],
    ticks: list[int] | None = None,
) -> None:
    """When value labels of one panel would overlap (pairs of near-equal bars), stack
    them in their bars' order (``values``: each label's bar): the taller bar's label
    rises above the other's, until no two overlap.  The two labels of a measurement
    (``ticks``: each label's measurement; by default the tick nearest it) that print
    the same value always sit side by side at the same height (``t4_level_equal``)
    and move as one, so that no stacking suggests a lead the printed values do not
    show.  The passes end: a group moves only because of a group below it in that
    order (its tallest bar, then its position), so the lowest never moves; once the
    k - 1 groups below one have stopped, it rises at most k - 1 more times, at least
    once in each pass in which it moves, so fewer than n ** 2 passes settle a panel
    of n groups."""
    renderer = fig.canvas.get_renderer()  # pyrefly: ignore[missing-attribute]
    if ticks is None:
        ticks = [round(t.get_position()[0]) for t in labels]
    panels: dict[int, list[tuple[Text, tuple[float, float], int]]] = {}
    for text, v, tick in zip(labels, values, ticks, strict=True):
        if text.axes is not None:
            panels.setdefault(id(text.axes), []).append(
                (text, (v, text.get_position()[0]), tick)
            )
    for group in panels.values():
        units = t4_level_equal(group, renderer)
        for _ in range(len(units) ** 2 + 1):
            moved = False
            for (p, kp), (q, kq) in itertools.combinations(units, 2):
                ps = [extent(t, renderer) for t in p]
                qs = [extent(t, renderer) for t in q]
                if not any(x.overlaps(y) for x in ps for y in qs):
                    continue
                a, b = Bbox.union(ps), Bbox.union(qs)
                below, (high, above) = (a, (q, b)) if kp < kq else (b, (p, a))
                inv = high[0].axes.transData.inverted()  # pyrefly: ignore[missing-attribute]
                lift = (
                    inv.transform((0, below.y1 + 1))[1]
                    - inv.transform((0, above.y0))[1]
                )
                for t in high:
                    x, y = t.get_position()
                    t.set_position((x, y + lift))
                moved = True
            if not moved:
                break


def t4_level_equal(
    group: list[tuple[Text, tuple[float, float], int]], renderer: RendererBase
) -> list[tuple[list[Text], tuple[float, float]]]:
    """A panel's labels as the groups ``t4_unclash`` stacks, each with its order key (its
    tallest bar, then its position): the two labels of one measurement (the same tick) that
    print the same value sit at the higher one's height, spread apart just enough to clear
    each other when they would overlap, and form one group; every other label is a group of
    its own.  Leveling a level pair again moves nothing."""
    paired: set[int] = set()
    units: list[tuple[list[Text], tuple[float, float]]] = []
    for (p, kp, tp), (q, kq, tq) in itertools.combinations(group, 2):
        if id(p) in paired or id(q) in paired:
            continue
        if tp != tq or p.get_text() != q.get_text():
            continue
        left, right = sorted((p, q), key=lambda t: t.get_position()[0])
        y = max(p.get_position()[1], q.get_position()[1])
        left.set_y(y)
        right.set_y(y)
        gap = extent(left, renderer).x1 - extent(right, renderer).x0 + 2
        if gap > 0:
            inv = left.axes.transData.inverted()  # pyrefly: ignore[missing-attribute]
            dx = inv.transform((gap / 2, 0))[0] - inv.transform((0, 0))[0]
            left.set_x(left.get_position()[0] - dx)
            right.set_x(right.get_position()[0] + dx)
        paired |= {id(p), id(q)}
        units.append(([left, right], max(kp, kq)))
    units += [([t], k) for t, k, _ in group if id(t) not in paired]
    return units


def t4_fit(fig: Figure, rows: list[tuple[list[Axes], list[Text]]]) -> bool:
    """Raise each row's shared y-limit, on every axes of the row, until all of
    its value labels lie inside their axes, below the panels' titles (a stack of
    labels can climb past the headroom); whether it raised one. A label's anchor
    is in data units and its height in pixels, so a limit ``Y`` fits it when
    ``y / Y * H + h <= H`` (``H`` the axes' height): ``Y >= y / (1 - h / H)``.
    A raised limit makes every label taller in data units, so stacked labels can
    overlap again: ``plot_transformers`` reruns ``t4_unclash`` until this raises
    nothing."""
    renderer = fig.canvas.get_renderer()  # pyrefly: ignore[missing-attribute]
    raised = False
    for axes, labels in rows:
        top = axes[0].get_ylim()[1]
        need = top
        for t in labels:
            ax = t.axes
            assert ax is not None
            room = ax.get_window_extent(renderer).height
            h = extent(t, renderer).height + 2
            if h < room:
                need = max(need, t.get_position()[1] / (1 - h / room))
        if need > top * (1 + 1e-9):
            for ax in axes:
                ax.set_ylim(0, need)
            raised = True
    return raised


def plot_transformers(t4: dict[str, Any] | None, out: Path, chip: str) -> str | None:
    """Plot 4, in the owner's figure's layout: a bold title and subtitle, one
    legend line, then one row per checkpoint format (GGUF Q4_K_M; mlx-lm 4-bit
    checkpoints) under a header in its engine's color, one panel per
    checkpoint, and per measurement (Decode, Verify 1, 4 and 16 tokens, Prefill
    2,048) a pair of vertical bars: the format's engine (llama.cpp orange,
    mlx-lm purple), then Transformers + Helion (blue), each its speedup over
    stock Transformers in the same format (the dashed 1× line), its value in its
    color and a thin line for its range over rounds. The y scale is shared
    within a row. A vertical small-multiples chart by design: the owner gave
    this figure as the example. The footnote is two short lines in small type
    (``T4_FOOTNOTE``): the measurements, then the chip with the rounds and, when
    a GGUF row is drawn, the GGUF stock path; the report's text under the plot
    gives the rest, the decode rule among it."""
    rows_all = t4_rows(t4)
    if not any(t4_ok(r) for r in rows_all):
        return None

    def fy(inches: float) -> float:
        """A height ``inches`` below the figure's top, as a figure fraction."""
        return 1 - inches / T4_FIG_H

    fig = plt.figure(figsize=(13.4, T4_FIG_H), dpi=DPI)
    fig.text(
        0.054,
        fy(0.43),
        "Transformers on Metal: speedups by checkpoint format",
        fontsize=21,
        fontweight="bold",
        color=T4_INK,
        ha="left",
        va="center",
    )
    fig.text(
        0.054,
        fy(0.82),
        "Speedup over stock Transformers in the same checkpoint format",
        fontsize=13,
        color=T4_NOTE_C,
        ha="left",
        va="center",
    )
    handles = [
        Patch(color=T4_HELION_C, label="Transformers + Helion"),
        Patch(color=T4_ENGINE_C["llamacpp"], label="llama.cpp"),
        Patch(color=T4_ENGINE_C["mlxlm"], label="mlx-lm"),
        Line2D(
            [], [], color="#555555", lw=1.2, ls="--", label="Stock Transformers (1×)"
        ),
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.048, fy(1.19)),
        ncol=4,
        frameon=False,
        fontsize=11,
        handlelength=1.6,
        columnspacing=2.2,
    )
    # The prefill tick's third line (``t4_label_name``) reaches lower: the last rule and the
    # footnote below it move down 0.05 in.
    low = 0.05 if t4_all_cooled(t4) else 0.0
    for y in (fy(1.42), fy(4.31), fy(6.96 + low)):
        fig.add_artist(Line2D([0.054, 0.95], [y, y], color="#dddddd", lw=1.0))
    x = list(range(len(T4_LABELS)))
    width = 0.42
    lefts = (0.054, 0.364, 0.674)
    labels: list[Text] = []
    values: list[float] = []
    ticks: list[int] = []
    rows: list[tuple[list[Axes], list[Text]]] = []
    drawn: list[dict[str, Any]] = []
    ranges = False
    for (key, title, _), (head_y, bottom) in zip(
        T4_PANELS, ((fy(1.60), fy(3.55)), (fy(4.49), fy(6.44))), strict=True
    ):
        engine_c = T4_ENGINE_C["llamacpp" if key == "gguf" else "mlxlm"]
        fig.text(
            0.054,
            head_y,
            title,
            fontsize=15,
            fontweight="bold",
            color=engine_c,
            ha="left",
            va="center",
        )
        fig.text(
            0.95,
            head_y,
            T4_ROW_NOTE[key],
            fontsize=11,
            color=T4_NOTE_C,
            ha="right",
            va="center",
        )
        axes = [fig.add_axes((left, bottom, 0.276, 1.44 / T4_FIG_H)) for left in lefts]
        top = 1.0
        row_labels: list[Text] = []
        row_values: list[float] = []
        row_ticks: list[int] = []
        for name, ax in zip(T4_ORDER[key], axes, strict=True):
            found = t4_panel_rows(rows_all, name)
            model = T4_MODEL.get(name.rsplit("-", 1)[0], name)
            ax.set_title(
                model, loc="left", fontsize=13, fontweight="bold", color=T4_INK
            )
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color("#bbbbbb")
            ax.axhline(1.0, color="#555555", lw=1.1, ls="--", zorder=4)
            ax.set_xticks(x)
            ax.set_xticklabels(
                [t4_label_name(lab, t4) for lab in T4_LABELS],
                fontsize=10,
                color=T4_INK,
            )
            ax.tick_params(axis="both", length=0, labelsize=10, colors=T4_INK)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
            ax.grid(axis="y", color="#eeeeee", lw=0.8, zorder=0)
            ax.set_axisbelow(True)
            ax.set_xlim(-0.6, len(T4_LABELS) - 0.4)
            drew = False
            for i, lab in enumerate(T4_LABELS):
                for side, dx in (("engine", -width / 2), ("helion", width / 2)):
                    r = found.get((lab, side))
                    if r is None or not t4_ok(r):
                        continue
                    v = float(r["speedup"])
                    color = (
                        T4_HELION_C
                        if side == "helion"
                        else T4_ENGINE_C.get(str(r.get("system")), "#888888")
                    )
                    ax.bar(i + dx, v, width * 0.94, color=color, zorder=3)
                    drawn.append(r)
                    hi = v
                    rng = r.get("speedup_range")
                    if isinstance(rng, list) and len(rng) == 2:
                        lo_r, hi_r = float(rng[0]), float(rng[1])
                        if hi_r > lo_r:
                            ax.plot(
                                [i + dx, i + dx],
                                [lo_r, hi_r],
                                color="#333333",
                                lw=0.8,
                                zorder=5,
                            )
                            ranges = True
                        hi = max(hi, hi_r)
                    row_values.append(v)
                    row_ticks.append(i)
                    row_labels.append(
                        ax.text(
                            i + dx,
                            hi,
                            t4_value(v),
                            ha="center",
                            va="bottom",
                            fontsize=7.5,
                            fontweight="bold",
                            color=color,
                            zorder=LABEL_Z,
                        )
                    )
                    top = max(top, hi)
                    drew = True
            if not drew:
                ax.text(
                    0.5,
                    0.5,
                    "no result",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=11,
                    color="#999999",
                )
        for ax in axes:
            ax.set_ylim(0, top * 1.28)
        labels += row_labels
        values += row_values
        ticks += row_ticks
        rows.append((axes, row_labels))
    # Each fit that raises a row's limit can bring stacked labels back together.
    for _ in range(16):
        t4_unclash(fig, labels, values, ticks)
        if not t4_fit(fig, rows):
            break
    # The rounds, when every drawn bar records its count; the range lines' meaning, when
    # one was drawn.
    counts = sorted({int(r.get("rounds") or 0) for r in drawn})
    rounds = (
        ""
        if not counts or counts[0] == 0
        else f"; median of {plural(counts[0], 'round')}"
        if len(counts) == 1
        else f"; median of {counts[0]}-{counts[-1]} rounds"
    )
    numbers = (t4 or {}).get("numbers") or {}
    # The capped units are prefill's: the clause needs a drawn prefill bar of their
    # checkpoint.
    prefills = {str(r.get("checkpoint")) for r in drawn if r.get("label") == "pp2048"}
    capped = any(
        u.get("listed")
        for name, us in (numbers.get("first_rep_capped") or {}).items()
        if name in prefills
        for u in us
    )
    gguf = {str(r.get("checkpoint")) for r in drawn if r.get("panel") == "gguf"}
    cooled = t4_prefill_cooled(t4)
    depths = t4_prefill_depths(t4)
    prefill = (
        T4_COOLED.format(depth=depths[0])
        if prefills and prefills <= cooled and len(depths) == 1
        else ""
    ) + (T4_CAPPED if capped else "")
    # The cooled and capped clauses together do not fit on the measurements' line: the
    # prefill sentence then takes a line of its own.
    split = bool(prefills and prefills <= cooled and capped)
    lines = [
        *(
            [T4_FOOTNOTE_DV, T4_FOOTNOTE_PREFILL + prefill + "."]
            if split
            else [T4_FOOTNOTE + prefill + "."]
        ),
        f"{chip}{rounds}"
        + ("; thin lines: range" if ranges else "")
        + "."
        + (
            T4_GGUF + (T4_GDN if "qwen35-27b-gguf" in gguf else "") + "."
            if gguf
            else ""
        ),
    ]
    # Two lines 0.17 in apart, or three 0.15 in apart from a little higher.
    top, step = (7.11, 0.17) if len(lines) == 2 else (7.08, 0.15)
    top += low
    for i, line in enumerate(lines):
        fig.text(
            0.054,
            fy(top + step * i),
            line,
            fontsize=T4_FOOT_PT,
            color=T4_NOTE_C,
            ha="left",
            va="center",
        )
    return save(fig, out, "plot4_transformers.png")


T4_CHECK_PATHS = ("prefill", "decode")


def t4_checks(t4: dict[str, Any] | None) -> list[list[str]]:
    """Track 4's correctness against a dense fp32 reference, one row per
    checkpoint and path (``T4_CHECK_PATHS``, as the entry has them): the
    engine, the path, Helion's and the engine's KL (mean / max) and top-1
    agreement with dense fp32 on that path, Helion's top-1 agreement with the
    engine on it, and whether all of them ran the same tokens."""
    panels: dict[str, set[object]] = {}
    for r in t4_rows(t4):
        panels.setdefault(str(r.get("model")), set()).add(r.get("panel"))
    # A model's panel from the rows only when it sits in one panel.
    panel_of = {m: next(iter(ps)) for m, ps in panels.items() if len(ps) == 1}
    engine = {key: base for key, _, base in T4_PANELS}

    def kl(d: object) -> str:
        if not isinstance(d, dict):
            return "–"
        mean, top, top1 = d.get("kl_mean"), d.get("kl_max"), d.get("top1")
        return (
            f"{mean:.1e} / {top:.1e}, " if num(mean) and num(top) else "– / –, "
        ) + (f"{top1:.1%}" if num(top1) else "–")

    out = []
    for name, c in t4_check_entries(t4).items():
        model = str(c.get("model") or name)
        same = c.get("tokens_identical")
        paths = c.get("paths") if isinstance(c.get("paths"), dict) else {}
        for path in T4_CHECK_PATHS:
            p = paths.get(path)
            if not isinstance(p, dict):
                continue
            top1 = p.get("helion_vs_reference_top1")
            out.append(
                [
                    model,
                    engine.get(str(c.get("panel") or panel_of.get(model)), "engine"),
                    path,
                    kl(p.get("helion_vs_dense")),
                    kl(p.get("reference_vs_dense")),
                    f"{top1:.1%}" if num(top1) else "–",
                    {True: "yes", False: "no"}[same] if isinstance(same, bool) else "–",
                ]
            )
    return out


def t4_closer(t4: dict[str, Any] | None) -> tuple[int, int]:
    """Checkpoints where, on the prefill path (where the engines' precisions
    are compared), Helion's mean KL to dense fp32 is at most the engine's, and
    checkpoints with both, among those whose check counts (``status`` "ok", or
    no status)."""
    prefill = [
        (c.get("paths") or {}).get("prefill") or {}
        for c in t4_check_entries(t4).values()
        if isinstance(c.get("paths"), dict) and c.get("status", "ok") == "ok"
    ]
    pairs = [
        (
            (p.get("helion_vs_dense") or {}).get("kl_mean"),
            (p.get("reference_vs_dense") or {}).get("kl_mean"),
        )
        for p in prefill
        if isinstance(p, dict)
    ]
    pairs = [(h, e) for h, e in pairs if num(h) and num(e)]
    return sum(h <= e for h, e in pairs), len(pairs)


def t4_modes(t4: dict[str, Any] | None) -> list[list[str]]:
    """Decode in both modes, from the rows' medians: per checkpoint and
    system, the system's tokens/s synced per step and in its own generation
    loop, stock Transformers' the same, and the modes the speedup took."""
    out = []
    for r in t4_rows(t4):
        modes = r.get("modes")
        if not isinstance(modes, dict):
            continue
        cells = []
        for side in ("system", "baseline"):
            m = modes.get(side) or {}
            cells += [
                f"{m[k]:.1f}" if num(m.get(k)) else "–" for k in ("synced", "own loop")
            ]
        out.append(
            [
                str(r.get("model")),
                str(r.get("engine") or r.get("system")),
                *cells,
                f"{r.get('system_mode') or '–'} / {r.get('baseline_mode') or '–'}",
            ]
        )
    return out


def int4_sweep(red: dict[str, Any], out: Path) -> str | None:
    """Speedup over MLX across row counts, one pair of lines per (K, N);
    points where Helion is slower are red."""
    sw = [r for r in red["fig3"].get("int4_sweep") or [] if r.get(f"mlx_{LAT}")]
    if not sw:
        return None
    series: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for r in sorted(sw, key=lambda r: r["params"]["B"] * r["params"]["L"]):
        series.setdefault((r["params"]["K"], r["params"]["N"]), []).append(r)
    fig, ax = plt.subplots(figsize=(CHART_W - 1, 6.2))
    markers = "o^Dv<>"
    values: list[float] = []
    kernels: dict[tuple[int, int], dict[int, str]] = {}

    def kernel(r: dict[str, Any]) -> str:
        name = (r.get("mlx_kernels") or "").split(";")[0]
        return name.split("_float")[0].split("_bfloat")[0].removeprefix("affine_")

    for j, ((k, n), rows) in enumerate(sorted(series.items())):
        tag = f" (K={k}, N={n})" if len(series) > 1 else ""
        mk = markers[j % len(markers)]
        ms = [r["params"]["B"] * r["params"]["L"] for r in rows]
        kernels[(k, n)] = {m: kernel(r) for m, r in zip(ms, rows, strict=True)}
        for metric, color, loss, style, size in (
            (LAT, LAT_C, LOSS_C, "-", 10),
            (GPU, GPU_C, LOSS_L, "--", 9),
        ):
            pts = [
                (m, r[f"mlx_{metric}"])
                for m, r in zip(ms, rows, strict=True)
                if r.get(f"mlx_{metric}")
            ]
            if not pts:
                continue
            xs, vs = [m for m, _ in pts], [v for _, v in pts]
            ax.plot(
                xs,
                vs,
                f"{mk}{style}",
                color=color,
                lw=2.4 if metric == LAT else 2,
                ms=size - 2,
                label=LONG[metric] + tag,
            )
            # Red where Helion is slower.
            lost = [(x, v) for x, v in pts if v < 1]
            if lost:
                ax.plot(
                    [x for x, _ in lost],
                    [v for _, v in lost],
                    mk,
                    color=loss,
                    ms=size,
                    zorder=3,
                )
            values += vs
    ax.set_xscale("log", base=2)
    ticks = sorted({m for ks in kernels.values() for m in ks})
    ax.set_xticks(ticks)
    ax.minorticks_off()
    if len(series) == 1:
        # One series: MLX's kernel under each row count shows where it
        # switches kernels.
        ((kn, ks),) = kernels.items()
        ax.set_xticklabels([f"{m}\n{ks[m][:16]}" for m in ticks], fontsize=VALUE_PT)
        ax.set_xlabel(
            f"rows M (K={kn[0]}, N={kn[1]}); below each: MLX's kernel",
            fontsize=VALUE_PT + 0.5,
        )
    else:
        ax.set_xticklabels([str(m) for m in ticks], fontsize=VALUE_PT)
        ax.set_xlabel(
            "rows M; MLX's kernels per (K, N) in the table below",
            fontsize=VALUE_PT + 0.5,
        )
    ax.tick_params(axis="y", labelsize=VALUE_PT)
    ax.axhline(1.0, color="black", lw=1.2)
    ax.set_ylim(min([*values, 1.0]) * 0.92, max([*values, 1.0]) * 1.08)
    ax.set_ylabel("speedup over mx.quantized_matmul (x)", fontsize=VALUE_PT + 0.5)
    ax.set_title(
        "int4_gemm at fixed (K, N): Helion vs MLX across row counts", fontsize=13
    )
    ax.legend(
        handles=[*ax.get_legend_handles_labels()[0], LEGEND[2]],
        loc="lower right",
        fontsize=VALUE_PT,
    )
    fig.tight_layout()
    return save(fig, out, "int4_fixed_kn_sweep.png")


def table(headers: list[str], rows: list[list[str]]) -> str:
    """A Markdown table; a literal pipe in a cell (an error message) is
    escaped so that it cannot split the cell."""

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"

    out = [line(headers), "|" + "---|" * len(headers)]
    out += [line(r) for r in rows]
    return "\n".join(out)


def repeatability(main_dir: Path, s2: Path) -> str:
    """A second session (fresh processes, cached configs, another cell order)
    against the main one, per cell: speedups over MLX by latency and GPU time."""
    rows, devs_w, devs_g = [], [], []
    versions = 0
    for name in ("t1_cells.csv", "t2_cells.csv"):
        main = {r["cell"]: r for r in load_csv(main_dir / name)}
        for r in load_csv(s2 / name):
            m = main.get(r["cell"])
            if not m or r.get("status") != "ok" or m.get("status") != "ok":
                continue
            # Different suite definitions time different baselines (rope's
            # MLX arm changed at manifest llm-4): no run-to-run comparison.
            if (m.get("manifest_version") or None) != (
                r.get("manifest_version") or None
            ):
                versions += 1
                continue
            w1, w2 = m.get(f"mlx_{LAT}"), r.get(f"mlx_{LAT}")
            g1, g2 = m.get(f"mlx_{GPU}"), r.get(f"mlx_{GPU}")
            if not (g1 and g2 and w1 and w2):
                continue
            dw, dg = w2 / w1 - 1, g2 / g1 - 1
            devs_w.append(abs(dw))
            devs_g.append(abs(dg))
            rows.append((r["cell"], w1, w2, dw, g1, g2, dg))
    if not rows:
        return (
            f"No comparable cells: the {plural(versions, 'cell')} finished in "
            "both sessions were timed by different suite versions."
            if versions
            else "No cell finished in both sessions."
        )
    rows.sort(key=lambda x: -max(abs(x[3]), abs(x[6])))

    med = statistics.median
    head = (
        f"{len(rows)} cells timed in both sessions. Speedup over MLX, session 2 "
        f"against session 1: median |change| {100 * med(devs_w):.1f}% by latency and "
        f"{100 * med(devs_g):.1f}% by GPU time; largest {100 * max(devs_w):.1f}% and "
        f"{100 * max(devs_g):.1f}%; {sum(1 for d in devs_w if d > 0.05)} cells move "
        f"more than 5% by latency, {sum(1 for d in devs_g if d > 0.05)} by GPU time."
        + (
            f" {plural(versions, 'cell')} timed by different suite versions in the "
            "two sessions are left out."
            if versions
            else ""
        )
    )
    tab = table(
        ["cell", "latency s1", "latency s2", "change", "GPU s1", "GPU s2", "change"],
        [
            [
                c,
                fx(w1),
                fx(w2),
                f"{100 * dw:+.1f}%",
                fx(g1),
                fx(g2),
                f"{100 * dg:+.1f}%",
            ]
            for c, w1, w2, dw, g1, g2, dg in rows[:12]
        ],
    )
    return head + "\n\nThe cells that moved most:\n\n" + tab


def regime_line(red: dict[str, Any]) -> str | None:
    """Which regime each provider's figures came from."""
    reg = red.get("regimes") or {}
    parts = []
    for metric in (LAT, GPU):
        per = reg.get(metric) or {}
        provs = [p for p in ("helion", "mlx", "mlx_compile") if p in per]
        if not provs or not any(len(per[p]) > 1 or "handoff" in per[p] for p in provs):
            continue
        parts.append(
            f"{NAME[metric]}: "
            + "; ".join(
                f"{SHOW[p]} "
                + ", ".join(f"{r} {per[p].get(r, 0)}" for r in ("hold", "handoff"))
                for p in provs
            )
        )
    if not parts:
        return None
    return "Regime each figure came from (timed cells): " + "; ".join(parts) + "."


def sensitivity_line(red: dict[str, Any]) -> str | None:
    sens = red.get("regime_sensitivity") or {}
    s = red["suite"]
    parts = []
    for metric in (LAT, GPU):
        hold, hand = sens.get(f"{metric}_hold"), sens.get(f"{metric}_handoff")
        if hold and hand:
            best = s.get(f"legacy_{metric}", {}).get("geomean")
            parts.append(
                f"{NAME[metric]} {fx(best, 3)} with each provider in its faster regime, "
                f"{fx(hold['geomean'], 3)} with both in hold, "
                f"{fx(hand['geomean'], 3)} with both in handoff"
            )
    if not parts:
        return None
    return (
        "Sensitivity to the regime choice (operator suite, legacy mapping, "
        "geometric mean): "
        + "; ".join(parts)
        + ". A single regime keeps its penalty on the kernels it slows (hold: "
        "grids that fill every core exactly once; handoff: the smallest kernels), "
        "so each one alone can sit below the figure that gives each provider its "
        "faster regime."
    )


def wake_text(red: dict[str, Any]) -> str | None:
    """This run's wake-up of each runtime's wait after the GPU finished."""
    wk = red.get("wake") or {}
    h, m = wk.get("t1:helion"), wk.get("t1:mlx")
    if not (h and m):
        return None
    return (
        f"torch.mps.synchronize, which completes Helion's calls and the PyTorch "
        f"baselines', returned {fus(h['median'])} us after the GPU finished "
        f"(median over the operator suite's timed cells; 10th to 90th percentile "
        f"{fus(h['p10'])} to {fus(h['p90'])} us), MLX's mx.eval {fus(m['median'])} us "
        f"({fus(m['p10'])} to {fus(m['p90'])} us)"
    )


def gates_text(red: dict[str, Any]) -> str:
    """The foreign-CPU gates the records were timed with."""
    gates = red.get("gates") or [[80.0, 300.0]]
    return "; ".join(
        f"{proc:g}% one process / {total:g}% total" for proc, total in gates
    )


def later_side(red: dict[str, Any]) -> str:
    """The side whose wait woke up later in this run."""
    wk = red.get("wake") or {}
    h, m = wk.get("t1:helion"), wk.get("t1:mlx")
    if not (h and m) or h["median"] == m["median"]:
        return "the side whose wait wakes up later"
    return "the PyTorch side" if h["median"] > m["median"] else "the MLX side"


def metrics_section(red: dict[str, Any], level: str = "##") -> list[str]:
    """The three metrics, defined in plain words."""
    wake = wake_text(red)
    wake_sentence = (
        f" in this run {wake}." if wake else " the CSVs keep each provider's wake-up."
    )
    return [
        f"{level} How to read the numbers",
        "",
        (
            "Every number compares Helion with one named baseline on the same inputs, "
            "as a speedup: the baseline's time divided by Helion's, so above 1.00x "
            "Helion is faster. Three times are taken for every timed call:"
        ),
        "",
        (
            "- **Latency per call** (the headline): from the moment Python calls the "
            "operator until the GPU finishes the last piece of work that call launched. "
            "It counts everything a user waits for: Python and framework overhead, "
            "kernel launch, and the GPU's work. It ends at the GPU's own completion "
            "timestamp, not when the program notices the completion."
        ),
        (
            "- **GPU time per call**: from the start of the call's first Metal command "
            "buffer on the GPU to the end of its last, so the kernels' own speed without "
            "the host side. Shown beside latency: where latency and GPU time disagree, "
            "launch cost decides the comparison, not kernel quality."
        ),
        "- **Synchronized wall time per call**: what a loop that waits for every call "
        "sees, i.e. latency plus the time the runtime's wait takes to wake up after "
        "the GPU has finished. That wake-up belongs to the runtime, not to any "
        "kernel, and it can differ between the two sides:"
        + wake_sentence
        + f" Synchronized wall time therefore charges {later_side(red)} more per "
        "call, a cost a pipelined program does not pay per call; the suite "
        "aggregates show it for completeness.",
        "",
        (
            "Each provider is timed in two GPU-clock regimes and reported in its faster "
            "one, separately per metric (How the numbers were taken)."
        ),
        "",
    ]


BASELINES = (
    ("mlx", "MLX"),
    ("mlx_compile", "mx.compile"),
    ("torch_eager", "torch eager (MPS)"),
    ("torch_compile", "torch.compile (Inductor on MPS)"),
)
# The baselines "Helion against every baseline" takes on every operator, where
# Plot 1 and the TL;DR take them on some (mx.compile for the fused chains).
EVERY_OPERATOR = {"mlx_compile": "mx.compile on every operator"}


def suite_cells(rdir: Path) -> list[dict[str, Any]]:
    """The operator suite's timed shapes: supplementary cells (KERNEL:@...)
    stay out, as in every other aggregate (the int4 sweep repeats two
    manifest shapes)."""
    return [
        r
        for r in load_csv(rdir / "t1_cells.csv")
        if r.get("status") == "ok" and str(r.get("supplementary")) != "True"
    ]


def cell_ratio(r: dict[str, Any], name: str, metric: str) -> float | None:
    v = r.get(f"{name}_{metric}")
    return v if isinstance(v, float) and v > 0 else None


def cell_time(r: dict[str, Any], name: str, metric: str) -> float | None:
    """A provider's median time per call in a cell, in ms (``<p>_<metric>_ms``)."""
    v = r.get(f"{name}_{metric}_ms")
    return v if isinstance(v, float) and v > 0 else None


# A composed-op rope row beside rows that timed mx.fast.rope: left out of
# MLX's comparisons, so that one MLX arm stands for RoPE.
COMPOSED_ROPE = "composed ops (earlier records)"


def timed_fast_rope(rows: list[dict[str, Any]], name: str, metric: str) -> bool:
    """Whether a rope row that timed mx.fast.rope has a ratio for baseline
    ``name`` and ``metric``: then that baseline's RoPE takes only such rows,
    as reduce's does, per metric."""
    return any(
        r["kernel"] == "rope" and fast_rope(r) and cell_ratio(r, name, metric)
        for r in rows
    )


def mlx_arm_ratio(
    r: dict[str, Any], name: str, metric: str, fast: bool
) -> float | None:
    """``cell_ratio`` for the every-baseline tables: when rope rows that
    timed mx.fast.rope have this baseline and metric (``fast``), the MLX
    baselines take only those of its rope rows."""
    if fast and name.startswith("mlx") and r["kernel"] == "rope" and not fast_rope(r):
        return None
    return cell_ratio(r, name, metric)


def baseline_stats(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per baseline and metric: (geomean, shapes at 1.00x or more, shapes
    timed); and the shapes without a latency for it, by reason."""
    out = []
    for name, label in BASELINES:
        st: dict[str, Any] = {"name": name, "label": label}
        for metric in METRICS:
            fast = timed_fast_rope(rows, name, metric)
            vals = [
                x for x in (mlx_arm_ratio(r, name, metric, fast) for r in rows) if x
            ]
            st[metric] = (gmean(vals), sum(x >= 1 for x in vals), len(vals))
        why: dict[str, int] = {}
        kernels: set[str] = set()
        fast = timed_fast_rope(rows, name, LAT)
        for r in rows:
            if mlx_arm_ratio(r, name, LAT, fast) is None:
                reason = (
                    COMPOSED_ROPE
                    if cell_ratio(r, name, LAT) is not None
                    else str(r.get(f"{name}_status") or "no timing")
                )
                why[reason] = why.get(reason, 0) + 1
                kernels.add(r["kernel"])
        st["left_out"] = (why, sorted(kernels))
        out.append(st)
    return out


def wins(st: tuple[float | None, int, int]) -> str:
    return f"{st[1]}/{st[2]}"


def every_baseline_section(
    red: dict[str, Any], rows: list[dict[str, Any]], stats: list[dict[str, Any]]
) -> list[str]:
    """One compact table: Helion against each baseline of the operator suite."""
    if not rows:
        return []
    lines = [
        "### Helion against every baseline",
        "",
        (
            "The operator suite times Helion and four baselines in the same "
            "interleaved blocks. Each cell is Helion's speedup over the baseline, "
            f"the geometric mean over the suite's {len(rows)} shapes; wins counts the "
            "shapes at 1.00x or more (per operator: Appendix)."
        ),
        "",
        table(
            [
                "baseline",
                "latency geomean",
                "wins",
                "GPU geomean",
                "wins",
                "sync wall geomean",
            ],
            [
                [
                    EVERY_OPERATOR.get(st["name"], st["label"]),
                    fx(st[LAT][0]),
                    wins(st[LAT]),
                    fx(st[GPU][0]),
                    wins(st[GPU]),
                    fx(st[WALL][0]),
                ]
                for st in stats
            ],
        ),
        "",
    ]
    notes = [
        (
            "MLX is the suite's own MLX arm: its hand-written kernels where it has "
            f"one, composed ops otherwise, {q6k_kernels(q6k_baseline(rows))} for Q6_K."
        )
    ]
    legacy = red["suite"].get(f"legacy_{LAT}") or {}
    # Records before manifest llm-4: the suite's RoPE comes from Track 2's
    # mx.fast.rope cells, the MLX arm here is composed ops.
    if (
        legacy.get("rope_baseline") == "mx.fast.rope"
        and legacy.get("geomean")
        and red["suite"].get(f"rope_composed_{LAT}")
        and not any(r["kernel"] == "rope" and fast_rope(r) for r in rows)
    ):
        notes.append(
            f"The suite aggregates' legacy figure ({fx(legacy['geomean'])}, above) "
            f"takes RoPE against mx.fast.rope instead of this arm's composed ops "
            f"({fx(red['suite'].get(f'rope_composed_{LAT}'))} on RoPE)."
        )
    for st in stats:
        why, kernels = st["left_out"]
        if why:
            notes.append(
                f"{st['label']} has no timing on "
                f"{plural(sum(why.values()), 'shape')} "
                f"({', '.join(f'{k} {v}' for k, v in sorted(why.items()))}: "
                f"{', '.join(kernels)})."
            )
    return [*lines, " ".join(notes), ""]


def operator_baseline_table(rows: list[dict[str, Any]]) -> str:
    """Per operator and baseline: geomean over the operator's shapes,
    'latency (GPU time)'."""
    fast = {
        (name, m): timed_fast_rope(rows, name, m)
        for name, _ in BASELINES
        for m in (LAT, GPU)
    }
    per: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        per.setdefault(r["kernel"], []).append(r)
    body = []
    for k in sorted(per):
        cells = [k, str(len(per[k]))]
        for name, _ in BASELINES:
            lat = gmean([mlx_arm_ratio(r, name, LAT, fast[name, LAT]) for r in per[k]])
            gpu = gmean([mlx_arm_ratio(r, name, GPU, fast[name, GPU]) for r in per[k]])
            cells.append(
                "–" if lat is None and gpu is None else f"{fx(lat)} ({fx(gpu)})"
            )
        body.append(cells)
    return table(["operator", "shapes", *(label for _, label in BASELINES)], body)


def machine_line(m: dict[str, Any]) -> str:
    parts = [m.get("chassis"), m.get("soc")]
    if m.get("ram_gb"):
        parts.append(f"{m['ram_gb']} GB")
    if m.get("macos"):
        parts.append(f"macOS {m['macos']}")
    if m.get("power"):
        parts.append(m["power"])
    return ", ".join(str(p) for p in parts if p)


def measured_commit(pins: dict[str, Any]) -> str | None:
    """The Helion commit the records were measured at."""
    sha = (
        pins.get("helion_commit")
        or (str(pins["pinned_versions"].get("helion_ref") or "").split(" ")[0])
    )
    return sha if re.fullmatch(r"[0-9a-f]{7,40}", sha or "") else None


def generator_commit() -> tuple[str, bool] | None:
    """The commit of this checkout (the one generating the report), and
    whether its tracked files have local changes."""
    root = Path(__file__).resolve().parents[3]
    try:
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = head.stdout.strip()
    if head.returncode or not sha:
        return None
    return sha, bool(status.stdout.strip())


def demote(markdown: str) -> str:
    """Headings one level down, for a section moved into the appendix."""
    return "\n".join(
        "#" + line if line.startswith("##") else line for line in markdown.splitlines()
    )


def say(cv: dict[str, tuple[str, str]], *claims_: str) -> list[tuple[str, str]] | None:
    """The new values (latency, GPU time) of these draft claims, or None when
    one of them has no value."""
    vals = [cv.get(c) for c in claims_]
    if any(v is None or v[0] in ("", "–") for v in vals):
        return None
    return [v for v in vals if v is not None]


def machine_short(m: dict[str, Any]) -> str | None:
    """The Mac in a few words: model, chip and GPU cores, memory, macOS;
    None when the run did not record it."""
    if not m.get("chip"):
        return None
    soc = str(m.get("soc") or m["chip"])
    if ";" in soc:  # "(40-core GPU; 18 ... CPU cores)": the GPU part
        soc = soc.split(";")[0]
        soc += ")" if "(" in soc else ""
    parts = [str(m.get("chassis") or "").split(",")[0], soc]
    if m.get("ram_gb"):
        parts.append(f"{m['ram_gb']} GB")
    if m.get("macos"):
        parts.append(f"macOS {str(m['macos']).split(' ')[0]}")
    return ", ".join(p for p in parts if p)


def t4_heads(t4: dict[str, Any] | None, key: str = "runs") -> dict[str, list[str]]:
    """Track 4's Helion heads, each with its run directories' checkpoints, in order (``key``
    "verify_runs" or "prefill_runs": the verify-only or prefill-only runs whose rows of that
    phase the summary takes)."""
    out: dict[str, list[str]] = {}
    for run in (t4 or {}).get(key) or []:
        out.setdefault(run["helion_head"], []).extend(run["checkpoints"])
    return out


def t4_checkpoint_label(name: str) -> str:
    """A Track 4 checkpoint as the report names it: "Llama 3.1 8B GGUF"."""
    model = T4_MODEL.get(name.rsplit("-", 1)[0], name)
    return f"{model} {'GGUF' if name.endswith('gguf') else 'MLX 4-bit'}"


def rerun_clause(pins: dict[str, Any]) -> str:
    """The Track 1 operators a later run re-timed (``--t1-rerun``), with
    the commit it ran at: " (q6k_matmul and rope re-timed at 1234567ab in a
    later run)"; empty without one."""
    parts = [
        f"{' and '.join(r.get('kernels') or ['some cells'])} re-timed at "
        f"{str(r.get('helion_commit') or 'an unrecorded commit')[:9]}"
        + (
            f" on macOS {r['macos']}"
            if r.get("macos")
            and r.get("macos") != (pins.get("machine") or {}).get("macos")
            else ""
        )
        for r in pins.get("t1_reruns") or []
    ]
    return f" ({'; '.join(parts)} in a later run)" if parts else ""


def header_lines(
    pins: dict[str, Any], chip: str, t4: dict[str, Any] | None
) -> list[str]:
    """The title, two sentences on what was measured, and how to read a
    number."""
    commit = measured_commit(pins)
    short = machine_short(pins["machine"])
    where = f"a {short}" if short else "an unrecorded machine"
    at = f", at Helion commit {commit[:9]}" if commit else ""
    t4c = (t4 or {}).get("helion_commit")
    joined = t4_heads(t4)
    directories = len((t4 or {}).get("runs") or [])
    if len(joined) > 1:
        at += (
            " (Plot 4 at "
            + " and ".join(
                f"{head[:9]} for {', '.join(t4_checkpoint_label(n) for n in names)}"
                for head, names in joined.items()
            )
            + ")"
        )
    elif isinstance(t4c, str) and t4c and not (commit and t4c.startswith(commit[:9])):
        at += f" (Plot 4 at {t4c[:9]})"
    retimed = {phase: t4_heads(t4, f"{phase}_runs") for phase in ("verify", "prefill")}
    for phase, by in retimed.items():
        if by:
            at += (
                f" (Plot 4's {phase} bars re-timed at "
                + " and ".join(
                    f"{head[:9]} for {', '.join(t4_checkpoint_label(n) for n in names)}"
                    for head, names in by.items()
                )
                + ")"
            )
    kinds = [phase for phase, by in retimed.items() if by]
    bars = " and ".join(kinds)
    only_runs = " and ".join(f"{phase}-only" for phase in kinds)
    only_cmds = ", ".join(f"`track4 run --{phase}-only`" for phase in kinds)
    at += rerun_clause(pins)
    return [
        f"# Helion on Metal on the {chip} (blog benchmarks)",
        "",
        (
            f"Measured on {where}{at}. One command takes every number here: "
            "`python benchmarks/run_metal_campaign.py run OUT` (Appendix: "
            "Reproduction)"
            + (
                f", except Plot 4, which joins {directories} Track 4 run directories, each "
                "run on its own"
                + (
                    f", and takes its {bars} bars from {only_runs} runs ({only_cmds})"
                    if kinds
                    else ""
                )
                if directories > 1
                else f", except Plot 4's {bars} bars, which {only_runs} runs took "
                f"({only_cmds})"
                if kinds
                else ""
            )
            + (
                ", except the re-timed Track 1 cells, which a later run took and "
                "`report OUT --t1-rerun OUT2` joins"
                if pins.get("t1_reruns")
                else ""
            )
            + "."
        ),
        "",
        (
            "How to read a number: it is a speedup, the baseline's time divided by "
            "the system's, so above 1.00x is faster than the plot's baseline (named "
            "on each plot). Latency per call is the headline (from the Python call "
            "until the GPU finishes that call's work; Plot 3: wall time per call; "
            "Plot 4: time per prompt or generated token), with GPU time per call in "
            "parentheses where it was measured. Plot 1 prints every speedup in a "
            "cell, green where the system is faster than torch eager and red where "
            "it is slower; Plot 2 draws the headline dark and GPU time light, red "
            "marking Helion slower than the baseline; Plot 3 draws one wall-time bar "
            "per graph, its value red where Helion is slower, with GPU time in its "
            "table."
        ),
        "",
    ]


def tldr_lines(
    op_suite: dict[str, dict[str, Any]],
    mlx_suite: dict[str, dict[str, Any]],
    groups: list[dict[str, Any]],
    t3: dict[str, Any] | None,
    t4: dict[str, Any] | None,
    compiled_chains: bool = True,
) -> list[str]:
    """Four bullets, one per plot, latency first and GPU time in
    parentheses; ``compiled_chains``: whether MLX's arm is mx.compile on some
    operator (the fused chains), which the operators bullet then says."""
    out = []
    h, hm = op_suite.get("helion"), mlx_suite.get("helion")
    if h:
        others = ", ".join(
            f"{SYSTEM_NAME[s]} {fx(op_suite[s]['geomean'])} ({fx(op_suite[s]['gpu'])})"
            for s in ("mlx", "torch_compile")
            if s in op_suite
        )
        out.append(
            f"**Operators** (Plot 1): against torch eager, Helion "
            f"**{fx(h['geomean'])}** ({fx(h['gpu'])})"
            + (f", {others}" if others else "")
            + (
                "; Helion against MLX"
                + (" (mx.compile for the fused chains)" if compiled_chains else "")
                + f" **{fx(hm['geomean'])}** ({fx(hm['gpu'])}), faster on {hm['wins']} "
                f"of {plural(hm['n'], 'shape')} by latency ({hm['gpu_wins']}"
                + ("" if hm["gpu_n"] == hm["n"] else f" of {hm['gpu_n']}")
                + " by GPU time)"
                if hm
                else ""
            )
            + "."
        )
    else:
        out.append("**Operators** (Plot 1): not measured in this run.")
    cells = [r for g in groups for r in g["rows"]]
    if cells:
        best = max(cells, key=lambda r: r.get(f"mlx_{LAT}") or 0)
        out.append(
            f"**Model fragments** (Plot 2): one Helion kernel against mlx-lm's code, "
            f"**{fx(gmean([r.get(f'mlx_{LAT}') for r in cells]))}** "
            f"({fx(gmean([r.get(f'mlx_{GPU}') for r in cells]))}) over "
            f"{plural(len(cells), 'shape')} of {plural(len(groups), 'pattern')}, up to "
            f"{fx(best.get(f'mlx_{LAT}'))} ({FRAGMENT_LABELS[best['kernel']]}, "
            f"{best.get('label')})."
        )
    else:
        out.append("**Model fragments** (Plot 2): not measured in this run.")
    n = (t3 or {}).get("numbers") or {}
    if n.get("geomean"):
        out.append(
            f"**Helion as torch.compile's backend** (Plot 3): **{fx(n['geomean'])}** "
            f"in wall time per call ({fx((n.get('gpu') or {}).get('geomean'))}) over "
            f"stock Inductor, {n.get('wins')} of {n.get('qualified')} graphs faster."
        )
    else:
        out.append(
            "**Helion as torch.compile's backend** (Plot 3): not measured in this run."
        )
    t4s = t4_summary(t4)
    out.append(
        "**Transformers + Helion** (Plot 4): "
        + (
            "; ".join(
                f"over stock Transformers on {T4_SHORT[title]} checkpoints, "
                + phases(p, d, "**")
                + f" ({base}: {fx(e)} over stock across measurements)"
                for title, base, p, d, _, e in t4s
            )
            + " (geomean over models)."
            if t4s
            else "no Helion row passed its checks (Plot 4 lists them)."
            if t4_rows(t4)
            else "timing pending (Plot 4 has the correctness checks)."
            if t4_present(t4)
            else "measurement pending."
        )
    )
    return ["## TL;DR", "", *(f"- {b}" for b in out), ""]


def t3_family_rows(n: dict[str, Any], graphs: list[dict[str, Any]]) -> list[list[str]]:
    """Track 3 by graph family: graphs, speedup (GPU time), Helion faster."""

    def gpu(fam: str) -> str:
        return fx(
            gmean([r.get("gpu_speedup") for r in graphs if r.get("family") == fam])
        )

    rows = [
        [
            "all",
            str(n.get("qualified")),
            f"{fx(n.get('geomean'))} ({fx((n.get('gpu') or {}).get('geomean'))})",
            str(n.get("wins")),
        ]
    ]
    for fam, v in sorted(
        (n.get("families") or {}).items(), key=lambda kv: -(kv[1]["geomean"] or 0)
    ):
        rows.append(
            [fam, str(v["n"]), f"{fx(v['geomean'])} ({gpu(fam)})", str(v["wins"])]
        )
    return rows


def q6k_kernels(baseline: str) -> str:
    """The Q6_K kernels ``reduce.q6k_baseline`` named, as a phrase."""
    if baseline == Q6K_B13311:
        return "llama.cpp b13311's kernels"
    if baseline == Q6K_PORT:
        return "ExecuTorch 8c3f75df's port of llama.cpp's kernels"
    return (
        "llama.cpp b13311's kernels and ExecuTorch 8c3f75df's port of llama.cpp's "
        "earlier kernels (records of both manifests)"
    )


def q6k_footnote(baseline: str) -> str:
    """The Q6_K kernels ``reduce.q6k_baseline`` named, as Plot 1's footnote
    writes them ("llama.cpp b13311's Q6_K kernels")."""
    return q6k_kernels(baseline).replace("kernels", "Q6_K kernels", 1)


def mlx_meaning(ops: list[dict[str, Any]], dagger: bool = False) -> str:
    """What MLX is on an operator chart, from how its rows took it (with
    ``dagger``, the chains are named as marked with a dagger)."""
    took = {o["mlx_as"] for o in ops}
    parts = ["its hand-written kernel where it has one"] if "MLX" in took else []
    composed = sorted(o["kernel"] for o in ops if o["mlx_as"] == MLX_OPS)
    if composed:
        parts.append(f"its composed ops for {' and '.join(composed)}")
    for baseline in (Q6K_B13311, Q6K_PORT, Q6K_MIXED):
        if baseline in took:
            parts.append(f"{q6k_kernels(baseline)} for Q6_K")
    if "mx.fast.rope" in took:
        parts.append("mx.fast.rope for RoPE")
    if "MLX composed ops" in took:
        parts.append("its composed ops for RoPE (no mx.fast.rope timing from Track 2)")
    if "mx.compile" in took:
        parts.append(
            "its composed ops under mx.compile for the fused chains"
            + (" (†)" if dagger else "")
        )
    if not parts:
        return ""
    listed = parts[0] if len(parts) == 1 else ", ".join(parts[:-1])
    if len(parts) > 1:
        listed += (", and " if len(parts) > 2 else " and ") + parts[-1]
    return listed


def operator_gpu_table(ops: list[dict[str, Any]]) -> str:
    """Plot 1's systems by GPU time: per operator (by Helion's value), each
    system's geomean speedup over torch eager, with its shape count where it
    timed fewer than the operator's shapes, or why it has none."""
    body = []
    for o in sorted(ops, key=lambda o: -(gmean(o["values"].get("helion") or []) or 0)):
        cells = [o["kernel"], str(o["shapes"])]
        for system in ("helion", "torch_compile", "mlx"):
            vals = o["values"].get(system)
            cells.append(
                f"{fx(gmean(vals))}"
                + (f" ({len(vals)})" if len(vals) < o["shapes"] else "")
                if vals
                else f"– ({o['why'].get(system) or 'no timing'})"
            )
        body.append(cells)
    return table(
        [
            "operator",
            "shapes",
            "Helion",
            "torch.compile",
            "MLX (q6k_matmul: llama.cpp)",
        ],
        body,
    )


def mlx_row(ops: list[dict[str, Any]]) -> str:
    """What Plot 1's MLX row is, from how its cells took MLX, as one or two
    sentences: MLX's arms (the chains marked †), and q6k_matmul's third
    cell, llama.cpp's; empty when no cell has an MLX value."""
    drawn = [o for o in ops if o["values"].get("mlx")]
    meaning = mlx_meaning([o for o in drawn if o["kernel"] != "q6k_matmul"], True)
    q6k = next((o for o in drawn if o["kernel"] == "q6k_matmul"), None)
    return " ".join(
        part
        for part in (
            f"MLX: {meaning}." if meaning else "",
            f"q6k_matmul's third cell (orange outline): {q6k_footnote(q6k['mlx_as'])}."
            if q6k
            else "",
        )
        if part
    )


def eager_losses(rdir: Path) -> list[dict[str, Any]]:
    """The suite shapes where Helion trails torch eager by latency, each with
    its latency and GPU-time speedups (each provider in its faster regime),
    and whether the gap is host-side: both latencies come from one clock
    regime, and in that regime Helion is slower by latency while its GPU
    time is not longer (latency and GPU time can otherwise come from
    different regimes, whose difference is no host time)."""
    out = []
    for r in suite_cells(rdir):
        lat = cell_ratio(r, "torch_eager", LAT)
        if lat is None or lat >= 1:
            continue
        regime = r.get(f"helion_{LAT}_regime")
        host = False
        if regime and regime == r.get(f"torch_eager_{LAT}_regime"):
            # The paired ratios within that regime; a record that ran one
            # regime has only the unsuffixed ones.
            lat_r = cell_ratio(r, "torch_eager", f"{LAT}_{regime}")
            gpu_r = cell_ratio(r, "torch_eager", f"{GPU}_{regime}")
            if str(r.get("regimes")) == regime:
                lat_r, gpu_r = lat, cell_ratio(r, "torch_eager", GPU)
            host = lat_r is not None and gpu_r is not None and lat_r < 1 <= gpu_r
        out.append(
            {
                "shape": f"{r['kernel']} {cell_label(r.get('label'))}",
                "lat": lat,
                "gpu": cell_ratio(r, "torch_eager", GPU),
                "host": host,
            }
        )
    return out


# Track 1's rope providers, as the accuracy line names them.
ROPE_PROVIDERS = (
    ("torch_eager", "torch eager"),
    ("torch_compile", "torch.compile"),
    ("helion", "Helion"),
    ("mlx", "MLX (mx.fast.rope)"),
    ("mlx_compile", "mx.compile"),
)


def rope_accuracy(rdir: Path) -> str | None:
    """Track 1's rope rows that timed mx.fast.rope: each provider's largest
    error against RoPE as exact math, and the table readers' against the
    product of their own tables (rope's second gate); None for earlier
    records."""
    rows = [
        r
        for r in load_csv(rdir / "t1_cells.csv")
        if r.get("kernel") == "rope"
        and str(r.get("supplementary")) != "True"
        and fast_rope(r)
    ]
    if not rows:
        return None

    def worst(col: str) -> float | None:
        vals = [v for r in rows if isinstance(v := r.get(col), float)]
        return max(vals) if vals else None

    parts = []
    for col, what in (
        ("max_abs", "against RoPE as exact math (float64 angles)"),
        (
            "max_abs_tables",
            "the table readers against the float64 product of their tables (FP32 gate)",
        ),
    ):
        items = [
            f"{name} {v:.1e}"
            for p, name in ROPE_PROVIDERS
            if (v := worst(f"{p}_{col}")) is not None
        ]
        if items:
            parts.append(f"{what}: {', '.join(items)}")
    failed = [
        name
        for p, name in ROPE_PROVIDERS
        if any(r.get(f"{p}_status") == "failed_correctness" for r in rows)
    ]
    return (
        f"RoPE accuracy, largest |error| over Track 1's "
        f"{plural(len(rows), 'rope shape')}: "
        + "; ".join(parts)
        + "."
        + (f" Failed a check: {', '.join(failed)}." if failed else "")
    )


def mlx_operator_lines(
    charts: dict[str, str | None],
    ops: list[dict[str, Any]],
    suite: dict[str, dict[str, Any]],
    rope: str | None = None,
) -> list[str]:
    """The appendix's operator charts against MLX (latency, GPU time), with
    their suite table and notes (``rope``: the RoPE accuracy line)."""
    if not suite.get("helion"):
        return []
    L = ["### Operators against MLX", ""]
    for key, what in (("mlx_ops", "latency"), ("mlx_ops_gpu", "GPU time")):
        if charts.get(key):
            L += [f"![Operators against MLX by {what}]({charts[key]})", ""]
    L += [suite_table(suite, "mlx"), "", suite_shapes(ops, "mlx"), ""]
    per = sorted(
        (
            (o["kernel"], gmean(o["values"]["helion"]))
            for o in ops
            if o["values"].get("helion")
        ),
        key=lambda kv: -(kv[1] or 0),
    )
    below = [f"{k} {fx(v)}" for k, v in per if v is not None and v < 1]
    gaps: dict[tuple[str, str], list[str]] = {}
    for o in ops:
        for system, reason in o["why"].items():
            if not o["values"].get(system):
                gaps.setdefault((reason, o["kernel"]), []).append(SYSTEM_NAME[system])
    items = [
        (
            f"Helion against MLX by operator: largest "
            f"{', '.join(f'{k} {fx(v)}' for k, v in per[:3])}; below 1.00x: "
            f"{', '.join(below) if below else 'none'}."
        ),
        (
            "Bars left out: "
            + "; ".join(
                f"{' and '.join(systems)} on {kernel}: {reason}"
                for (reason, kernel), systems in sorted(gaps.items())
            )
            + "."
        )
        if gaps
        else None,
        (
            f"MLX = 1x is "
            f"{mlx_meaning([o for o in ops if o['values'].get('helion')])} "
            "(bracketed on the chart)."
        ),
        rope,
    ]
    return [*L, *(f"- {b}" for b in items if b), ""]


def plots_section(
    charts: dict[str, str | None],
    ops: list[dict[str, Any]],
    op_suite: dict[str, dict[str, Any]],
    losses: list[dict[str, Any]],
    groups: list[dict[str, Any]],
    t3: dict[str, Any] | None,
    graphs: list[dict[str, Any]],
    t4: dict[str, Any] | None,
    facts: dict[str, Any],
) -> list[str]:
    """The four plots, each with at most three caption bullets."""
    L: list[str] = []

    def bullets(items: list[str | None]) -> None:
        L.extend(f"- {b}" for b in items if b)
        L.append("")

    L += ["## Plot 1. Operators: torch eager, torch.compile, MLX and Helion", ""]
    h = op_suite.get("helion")
    if charts.get("plot1") and h:
        L += [f"![Plot 1]({charts['plot1']})", ""]
        L += [suite_table(op_suite, "torch_eager"), ""]
        L += [suite_shapes(ops, "torch_eager"), ""]
        plotted = [o for o in ops if o["values"].get("helion")]
        means = operator_means(plotted)
        if means:
            most = max(k for _, k in means.values())
            mixed = any(
                third(o) == "llamacpp" and o["values"].get("mlx") for o in plotted
            )

            def notes(s: str, k: int) -> str:
                said = [f"on {k}"] if k < most else []
                if s == "mlx" and mixed:
                    said.append("llama.cpp's kernels on q6k_matmul")
                return f" ({'; '.join(said)})" if said else ""

            per_op = ", ".join(
                f"{SYSTEM_NAME[s]} {fx(g)}{notes(s, k)}" for s, (g, k) in means.items()
            )
            line = (
                "Each operator counted once instead of each shape (the geomean of "
                f"the {most} operators' geomeans, Plot 1's Suite column): {per_op} "
                "over torch eager."
            )
            L += [line, ""]
        regimes = facts.get("regime_figures") or {}
        eager, mlx = regimes.get("torch_eager") or {}, regimes.get("mlx") or {}
        mlx_n = ((facts.get("mlx_suite") or {}).get("helion") or {}).get("n")
        if eager.get("shapes"):
            L += [
                "Each system is reported in its faster GPU-clock regime: a cell's "
                "value is the ratio of the two systems' best medians. Held to one "
                "regime instead, as the median of paired block ratios in it, Helion "
                f"is {fx(eager['hold'])} (both in hold) and {fx(eager['handoff'])} "
                f"(both in handoff) over torch eager, against {fx(eager['reported'])} "
                f"reported, on the {eager['shapes']} shapes timed in both"
                + (
                    f"; over MLX {fx(mlx['hold'])} and {fx(mlx['handoff'])}, against "
                    f"{fx(mlx['reported'])} reported on those {mlx['shapes']} shapes"
                    + (
                        " (the suite against MLX, Appendix)"
                        if mlx["shapes"] == mlx_n
                        else ""
                    )
                    if mlx.get("shapes")
                    else ""
                )
                + ".",
                "",
            ]
        quantized = sorted(
            (
                (o["kernel"], gmean(o["values"]["helion"]))
                for o in ops
                if o["kernel"] in QUANTIZED and o["values"].get("helion")
            ),
            key=lambda kv: -(kv[1] or 0),
        )
        host = [x for x in losses if x["host"]]
        int4 = facts.get("int4_native") or {}
        dequant = [k for k, _ in quantized if dequantizes(int4, "torch_eager", k)]
        lead = []
        for k, _ in sorted(
            (
                (o["kernel"], gmean(o["values"]["helion"]))
                for o in ops
                if o["values"].get("helion")
            ),
            key=lambda kv: -(kv[1] or 0),
        ):
            if k not in QUANTIZED:
                break
            lead.append(k)
        rope = next((o for o in ops if o["kernel"] == "rope"), None)
        fast = next((g for g in groups if g["case"] == "rope_fast"), None)
        wrong = [
            o["kernel"] for o in ops if o["why"].get("torch_compile") == "wrong results"
        ]
        bullets(
            [
                (
                    "Helion's values on the quantized operators are "
                    + ", ".join(f"{k} {fx(v)}" for k, v in quantized)
                    + ". "
                    + quantized_line(
                        [k for k, _ in quantized], facts.get("int4_native") or {}
                    )
                    + (
                        " PyTorch has no MPS kernel for Q6_K."
                        if any(k == "q6k_matmul" for k, _ in quantized)
                        else ""
                    )
                    + (
                        f" On {', '.join(dequant)} these values measure the "
                        "dequantization, not kernel quality alone."
                        if dequant
                        else ""
                    )
                    + (
                        " " + INT4_GEMM_BYTES
                        if any(k == "int4_gemm" for k, _ in quantized)
                        else ""
                    )
                    + (
                        f" Plot 1's {len(lead)} largest Helion values are "
                        f"{', '.join(lead)}."
                        if len(lead) > 1
                        else ""
                    )
                )
                if quantized
                else None,
                (
                    f"Helion trails torch eager by latency on {len(losses)} of "
                    f"{h['n']} shapes, latency (GPU time): "
                    + ", ".join(
                        f"{x['shape']} {fx(x['lat'])} ({fx(x['gpu'])})" for x in losses
                    )
                    + "."
                    + (
                        f" On {len(host)} of them ("
                        + ", ".join(x["shape"] for x in host)
                        + ") Helion's GPU time is not longer than eager's in the "
                        "clock regime both latencies come from, so the gap there "
                        "is host-side time per call (launch and Python), as far "
                        "as the per-metric medians tell."
                        if host
                        else ""
                    )
                )
                if losses
                else "Helion is at least as fast as torch eager on every shape by "
                "latency.",
                " ".join(
                    part
                    for part in (
                        mlx_row(ops),
                        mlx_arm_notes(ops),
                        "q6k_matmul's llama.cpp kernels run inside MLX's runtime "
                        "(mx.fast.metal_kernel)."
                        if any(
                            o["kernel"] == "q6k_matmul" and o["values"].get("mlx")
                            for o in ops
                        )
                        else None,
                        ROPE_TABLE_BYTES
                        if rope and rope["values"].get("mlx")
                        else None,
                        (
                            "Its RoPE baseline, mx.fast.rope, was not timed against "
                            "torch eager, so the MLX RoPE cell is grey"
                            + (
                                "; the fragments track timed it, and there Helion "
                                f"runs at {fx(fast['lat'])} ({fx(fast['gpu'])}) "
                                "against mx.fast.rope"
                                if fast
                                else ""
                            )
                            + "."
                        )
                        if rope
                        and rope["why"].get("mlx") == ROPE_NOT_TIMED
                        and not rope["values"].get("mlx")
                        else None,
                        f"torch.compile returns wrong results on {', '.join(wrong)}."
                        if wrong
                        else None,
                        (
                            "Every call reuses the same inputs, so a working set that "
                            "fits the chip's system-level cache can stay in it across "
                            "calls."
                        ),
                        (
                            "By GPU time: the table above and Plot 1 by GPU time in "
                            "the Appendix; against MLX: the Appendix."
                        ),
                    )
                    if part
                ),
            ]
        )
    else:
        L += ["No operator-suite records with torch eager in this run.", ""]

    L += ["## Plot 2. Model fragments: mlx-lm's code vs one Helion kernel", ""]
    if charts.get("plot2"):
        L += [f"![Plot 2]({charts['plot2']})", ""]
        bullets(
            [
                (
                    "Per pattern, geomean over its shapes: "
                    + "; ".join(
                        f"{g['label']} {fx(g['lat'])} ({fx(g['gpu'])})" for g in groups
                    )
                    + "."
                ),
                (
                    "Under each group, the kernels per call of mlx-lm's code and of "
                    "Helion; mlx-lm's sliding-window attention is one SDPA kernel over a "
                    "mask built once, outside the timing."
                ),
                (
                    "Both arms run in MLX's runtime: Helion's kernel is exported through "
                    "mx.fast.metal_kernel and completes through the same mx.eval."
                ),
            ]
        )
    else:
        L += ["No model-fragment records in this run.", ""]

    L += ["## Plot 3. Helion as torch.compile's backend vs stock Inductor", ""]
    n = (t3 or {}).get("numbers") or {}
    if n.get("geomean"):
        if charts.get("plot3"):
            L += [f"![Plot 3]({charts['plot3']})", ""]
        L += [
            table(
                ["graph family", "graphs", "speedup: wall (GPU)", "Helion faster"],
                t3_family_rows(n, graphs),
            ),
            "",
        ]
        tuned = n.get("tuned") or {}
        bullets(
            [
                (
                    f"Helion inside torch.compile against stock torch.compile, both "
                    f"generating Metal kernels: **{fx(n['geomean'])}** in wall time per "
                    f"call ({fx((n.get('gpu') or {}).get('geomean'))} in GPU time), "
                    f"{n.get('wins')} of {n.get('qualified')} graphs faster."
                ),
                (
                    f"Helion is autotuned on {tuned.get('n')} graphs (6 s each) and runs "
                    f"its untuned default on the {(n.get('untuned') or {}).get('n')} "
                    "largest."
                )
                if tuned.get("n")
                else None,
                (
                    "Wall time per call over synchronized batches of back-to-back calls; "
                    "both arms run in PyTorch and share the synchronize (per-graph chart "
                    "and details: Appendix)."
                ),
            ]
        )
    else:
        L += ["No TorchInductor records in this run.", ""]

    L += ["## Plot 4. Transformers on Metal: speedups by checkpoint format", ""]
    rows = t4_rows(t4)
    rule = str((t4 or {}).get("decode_rule") or "").strip()
    if rows:
        if charts.get("plot4"):
            L += [f"![Plot 4]({charts['plot4']})", ""]
        t4s = t4_summary(t4)
        failed = sorted(
            {
                f"{r.get('model')} {r.get('label')} ({r.get('system')}): "
                f"{r.get('status')}"
                for r in rows
                if not t4_ok(r)
            }
        )
        # A reference engine below stock Transformers is flagged for a look.
        below = [
            r
            for r in rows
            if r.get("system") != "helion"
            and num(r.get("speedup"))
            and r["speedup"] < 1
        ]
        bullets(
            [
                "; ".join(
                    f"{title} ({plural(m, 'model')}): Transformers + Helion over stock "
                    f"Transformers {phases(p, d)}; {base} {fx(e)} across measurements"
                    for title, base, p, d, m, e in t4s
                )
                + " (geomean over models)."
                if t4s
                else "No Transformers + Helion row passed its checks.",
                (
                    (
                        "Each bar is a speedup over stock Transformers on the same "
                        "file (the dashed line at 1x): the median over rounds of each "
                        "round's ratio, the thin line its range; "
                        if charts.get("plot4")
                        else "Each speedup is over stock Transformers on the same "
                        "file: the median over rounds of each round's ratio; "
                    )
                    + "the engines run in an order that rotates each round, each "
                    "measurement after a GPU cooldown"
                    + (f"; failed: {'; '.join(failed)}" if failed else "")
                    + "."
                    + (
                        " The y-axis scale is shared within each row, not between rows."
                        if charts.get("plot4")
                        else ""
                    )
                    + (
                        (
                            " Prefill is one 2,048-token prompt after a "
                            f"{(t4_prefill_depths(t4) or [0])[0]:,}"
                            "-token context, timed once per round on a cooled GPU with "
                            "its clock up: after a "
                            + (
                                f"{t4_prefill_cools(t4)[0]:g} s "
                                if t4_prefill_cools(t4)
                                else ""
                            )
                            + "GPU cooldown, Transformers and mlx-lm run "
                            + (
                                f"{t4_clock_up_s(t4):g} s of dense float16 matmuls"
                                if t4_clock_up_s(t4) is not None
                                else "a clock-up"
                            )
                            + " right before the timed prompt on their filled cache, and "
                            "llama.cpp its own untimed fill of the context (Appendix: Prefill "
                            "re-timed). This definition is new: "
                            "prefill was a prompt into an empty cache, timed right after its "
                            "untimed full-size repetition, which a slow engine's own heat "
                            "could throttle."
                            if t4_all_cooled(t4)
                            else " Prefill is each round's first timed repetition, or, for "
                            "the checkpoints re-timed in prefill-only runs, one prompt after "
                            "a context, timed on a cooled GPU with its clock up (Appendix: "
                            "Prefill re-timed)."
                            if t4_prefill_cooled(t4)
                            else " Prefill is each round's first timed repetition."
                        )
                        if "first_rep_capped" in ((t4 or {}).get("numbers") or {})
                        else ""
                    )
                    + (f" {rule}" if rule else "")
                ),
                "Transformers + Helion over llama.cpp and mlx-lm directly: Appendix.",
                (
                    "Below stock Transformers, to be looked at before publishing: "
                    + "; ".join(
                        f"{r.get('model')} {r.get('label')} {r.get('engine')} "
                        f"{fx(float(r['speedup']))}"
                        for r in below
                    )
                    + "."
                    if below
                    else None
                ),
            ]
        )
    elif t4_present(t4):
        L += ["Timing pending: Track 4's summary has no timing rows yet.", ""]
    else:
        L += [
            (
                "Measurement pending: this run has no Track 4 records (Transformers + "
                "Helion against llama.cpp on GGUF checkpoints and against mlx-lm on MLX "
                "4-bit checkpoints)."
            ),
            "",
        ]
    checks = t4_checks(t4)
    if checks:
        closer, both = t4_closer(t4)
        defined = (t4 or {}).get("check_paths")
        defined = defined if isinstance(defined, dict) else {}
        notes = (t4 or {}).get("check_notes")
        notes = (
            [n for n in notes if isinstance(n, str)] if isinstance(notes, list) else []
        )
        L += [
            (
                "Correctness against a dense fp32 reference (KL divergence of "
                "the next-token distributions, mean / max, and top-1 agreement), "
                "each engine on each path:"
            ),
            "",
            table(
                [
                    "checkpoint",
                    "engine",
                    "path",
                    "Helion vs dense fp32",
                    "engine vs dense fp32",
                    "Helion vs engine, top-1",
                    "same tokens",
                ],
                checks,
            ),
            "",
            *(
                f"- {path}: {defined[path]}."
                for path in T4_CHECK_PATHS
                if isinstance(defined.get(path), str)
            ),
            *(
                [""]
                if any(isinstance(defined.get(p), str) for p in T4_CHECK_PATHS)
                else []
            ),
            *(line for n in notes for line in (n, "")),
            (
                f"On the prefill path, Helion's mean KL to dense fp32 is at most "
                f"the engine's on {closer} of {plural(both, 'checkpoint')} whose "
                "check passed."
            ),
            "",
        ]
    return L


def figure_tables(
    red: dict[str, Any],
    charts: dict[str, str | None],
    cv: dict[str, tuple[str, str]],
    q6k: str,
) -> list[str]:
    """The appendix's tables of the draft's Figures 3-5, raw times included,
    with Figure 3's chart; ``q6k`` is the Q6_K baseline the run timed
    (``reduce.q6k_baseline``)."""
    L: list[str] = []
    A = L.append
    s = red["suite"]
    if charts.get("fig3"):
        A("### Shape adaptivity (the draft's Figure 3)")
        A("")
        A(f"![Shape adaptivity]({charts['fig3']})")
        A("")
        one = say(cv, "decode, 1 row (1K / 8K / 32K keys)")
        multi = say(cv, "decode at 32K, 4 rows", "decode at 32K, 16 rows")
        few = say(cv, claims.I4_FEW, claims.I4_M16)
        big = say(cv, claims.I4_BIG)
        L.extend(
            f"- {b}"
            for b in (
                (
                    "decode_attention, one query row at 1K / 8K / 32K cached keys: "
                    f"{one[0][0]} ({one[0][1]})"
                )
                if one
                else None,
                (
                    f"decode_attention at 32K keys, 4 and 16 rows: {multi[0][0]} and "
                    f"{multi[1][0]} ({multi[0][1]} and {multi[1][1]})"
                )
                if multi
                else None,
                (
                    "int4_gemm's row sweep (K=8192, N=7168) at 1, 2 and 4 rows: "
                    f"{few[0][0]} ({few[0][1]}); at M=16, where MLX switches kernels: "
                    f"{few[1][0]} ({few[1][1]})"
                )
                if few
                else None,
                (
                    "int4_gemm's suite cells at M=64 and 16K-65K-row prefill: "
                    f"{big[0][0]} ({big[0][1]})"
                )
                if big
                else None,
            )
            if b
        )
        A("")
        A("decode_attention against mx.fast SDPA:")
        A("")
        rows = [
            [
                f"{r['params']['T']}",
                f"{r['params']['L']}",
                fms(r.get("helion_issue_ms")),
                fms(r.get("mlx_issue_ms")),
                fx(r.get(f"mlx_{LAT}")),
                fms(r.get("helion_gpu_ms")),
                fms(r.get("mlx_gpu_ms")),
                fx(r.get(f"mlx_{GPU}")),
                (r.get("mlx_kernels") or "").split(";")[0][:40],
            ]
            for r in sorted(
                red["fig3"]["decode_attention"],
                key=lambda r: (r["params"]["T"], r["params"]["L"]),
            )
        ]
        if rows:
            A(
                table(
                    [
                        "rows",
                        "keys",
                        "Helion latency ms",
                        "MLX latency ms",
                        "speedup (latency)",
                        "Helion GPU ms",
                        "MLX GPU ms",
                        "speedup (GPU)",
                        "MLX kernel",
                    ],
                    rows,
                )
            )
            A("")
        A("int4_gemm against mx.quantized_matmul:")
        A("")
        rows = []
        for r in sorted(
            red["fig3"]["int4_gemm"], key=lambda r: (r["params"]["L"], r["params"]["B"])
        ):
            p = r["params"]
            rows.append(
                [
                    f"{p['B'] * p['L']}",
                    f"{p['K']}",
                    f"{p['N']}",
                    fx(r.get(f"mlx_{LAT}")),
                    fx(r.get(f"mlx_{GPU}")),
                    fms(r.get("helion_issue_ms")),
                    fms(r.get("mlx_issue_ms")),
                    r.get("helion_lowerings") or "",
                    (r.get("mlx_kernels") or "").split(";")[0][:40],
                ]
            )
        if rows:
            A(
                table(
                    [
                        "M",
                        "K",
                        "N",
                        "speedup (latency)",
                        "speedup (GPU)",
                        "Helion latency ms",
                        "MLX latency ms",
                        "Helion lowering",
                        "MLX kernel",
                    ],
                    rows,
                )
            )
            A("")
    if charts.get("int4_sweep"):
        A("### int4_gemm across rows at fixed (K, N)")
        A("")
        A(f"![int4 sweep]({charts['int4_sweep']})")
        A("")
        rows = [
            [
                str(r["params"]["B"] * r["params"]["L"]),
                str(r["params"]["K"]),
                str(r["params"]["N"]),
                fx(r.get(f"mlx_{LAT}")),
                fx(r.get(f"mlx_{GPU}")),
                fms(r.get("helion_issue_ms")),
                fms(r.get("mlx_issue_ms")),
                fms(r.get("helion_gpu_ms")),
                fms(r.get("mlx_gpu_ms")),
                (r.get("mlx_kernels") or "")[:70],
                r.get("helion_lowerings") or "",
            ]
            for r in sorted(
                red["fig3"]["int4_sweep"],
                key=lambda r: (
                    r["params"]["K"],
                    r["params"]["N"],
                    r["params"]["B"] * r["params"]["L"],
                ),
            )
        ]
        A(
            table(
                [
                    "M",
                    "K",
                    "N",
                    "speedup (latency)",
                    "speedup (GPU)",
                    "Helion latency ms",
                    "MLX latency ms",
                    "Helion GPU ms",
                    "MLX GPU ms",
                    "MLX kernels per call",
                    "Helion lowering",
                ],
                rows,
            )
        )
        A("")
    lt = {r["kernel"]: r for r in red["tables"].get(f"legacy_{LAT}", [])}
    if lt:
        gt = {r["kernel"]: r for r in red["tables"].get(f"legacy_{GPU}", [])}

        def base_label(k: str, b: str) -> str:
            if b == "mx.fast.rope":
                return "mx.fast.rope"
            if k == "q6k_matmul":
                return {
                    Q6K_B13311: "llama.cpp b13311 Q6_K kernels",
                    Q6K_PORT: "ExecuTorch 8c3f75df's port of llama.cpp Q6_K kernels",
                }.get(q6k, "llama.cpp Q6_K kernels (b13311 and ExecuTorch port)")
            if k in HANDWRITTEN:
                return "MLX hand-written kernel"
            if k in CHAINS or k in COMPOSED or k == "rope":
                return "MLX composed ops"
            return b

        A("### Operators against MLX, both mappings (the draft's Figure 4)")
        A("")
        A(
            f"All {len(lt)} operators against MLX under the legacy mapping (MLX's "
            "composed ops for the fused chains; Plot 1 takes mx.compile for them):"
        )
        A("")
        rows = []
        for k, w in sorted(lt.items(), key=lambda kv: -(kv[1]["geomean"] or 0)):
            g = gt.get(k, {})
            label = base_label(k, w["baseline"])
            if g and g["baseline"] != w["baseline"]:
                # RoPE when Track 2 timed mx.fast.rope by one metric only.
                label = f"{label} (latency); {base_label(k, g['baseline'])} (GPU)"
            rows.append(
                [
                    k,
                    label,
                    str(w["n"]),
                    fx(w["geomean"]),
                    frange(w["min"], w["max"]),
                    f"{w['at_or_above_1']}/{w['n']}",
                    fx(g.get("geomean")),
                    frange(g.get("min"), g.get("max")),
                    f"{g.get('at_or_above_1', 0)}/{g.get('n', 0)}" if g else "–",
                ]
            )
        A(
            table(
                [
                    "operator",
                    "baseline (1x)",
                    "shapes",
                    "latency geomean",
                    "latency range",
                    "latency >= 1.00",
                    "GPU geomean",
                    "GPU range",
                    "GPU >= 1.00",
                ],
                rows,
            )
        )
        A("")
        A("Suite aggregates against MLX (geometric mean over every shape):")
        A("")
        suite_rows = []
        for name in ("legacy", "compiled_chain"):
            if f"{name}_{LAT}" not in s:
                continue
            row = [
                name.replace("_", " "),
                str(s[f"{name}_{LAT}"]["operators"]),
                str(s[f"{name}_{LAT}"]["shapes"]),
            ]
            for metric in METRICS:
                agg_ = s.get(f"{name}_{metric}") or {}
                row += [
                    fx(agg_.get("geomean"), 3),
                    f"{agg_.get('at_or_above_1', 0)}/{agg_.get('shapes', 0)}",
                ]
            suite_rows.append(row)
        A(
            table(
                [
                    "mapping",
                    "operators",
                    "shapes",
                    "latency geomean",
                    "latency >= 1.00",
                    "GPU geomean",
                    "GPU >= 1.00",
                    "sync wall geomean",
                    "sync wall >= 1.00",
                ],
                suite_rows,
            )
        )
        A("")
        # Only for the metrics whose suite figure is against mx.fast.rope.
        instead = [
            f"{fx(s.get(f'rope_composed_{m}'))} by {words}"
            for m, words in ((LAT, "latency"), (GPU, "GPU time"))
            if s.get(f"legacy_{m}", {}).get("rope_baseline") == "mx.fast.rope"
            and s.get(f"rope_composed_{m}")
        ]
        if instead:
            A(
                "RoPE against MLX's composed ops instead of mx.fast.rope: "
                + ", ".join(instead)
                + "."
            )
            A("")
        sl = red.get("slices") or {}
        rows = []
        for name in sl.get(LAT, {}):
            w = [x for _, x in sl[LAT][name]]
            g = [x for _, x in sl.get(GPU, {}).get(name, [])]
            rows.append(
                [
                    name,
                    frange(min(w), max(w)) if w else "–",
                    frange(min(g), max(g)) if g else "–",
                    ", ".join(f"{lab}: {x:.2f}" for lab, x in sl[LAT][name])[:160],
                ]
            )
        if rows:
            A("Named slices that were losses in the draft (speedup over MLX):")
            A("")
            A(
                table(
                    ["slice", "latency range", "GPU range", "per shape (latency)"], rows
                )
            )
            A("")
    if red["fig5"]["patterns"] or red["fig5"]["chains"]:
        A("### Model patterns and chains per shape (the draft's Figure 5)")
        A("")
        rows = [
            [
                p["cell"],
                str(p["status"]),
                fx(p.get(f"mlx_{LAT}")),
                fx(p.get(f"mlx_{GPU}")),
                fms(p.get("helion_issue_ms")),
                fms(p.get("mlx_issue_ms")),
                f"{p.get('helion_compute_per_call')}",
                f"{p.get('mlx_compute_per_call')}",
                fx(p.get("old_mlx_gpu_batched")),
            ]
            for p in red["fig5"]["patterns"]
        ]
        if rows:
            A("Model patterns against mlx-lm's code:")
            A("")
            A(
                table(
                    [
                        "pattern cell",
                        "status",
                        "speedup (latency)",
                        "speedup (GPU)",
                        "Helion latency ms",
                        "mlx-lm latency ms",
                        "Helion kernels",
                        "mlx-lm kernels",
                        "Nov (batched GPU)",
                    ],
                    rows,
                )
            )
            A("")
        rows = [
            [
                c["kernel"],
                LONG[c["metric"]],
                str(c["n"]),
                fx(c["geomean"]),
                f"{c['min'][2]:.2f}x ({c['min'][0]})",
                f"{c['max'][2]:.2f}x ({c['max'][0]})",
            ]
            for metric in (LAT, GPU)
            for c in red["fig5"]["chains"]
            if c.get("metric") == metric
        ]
        if rows:
            A("Multi-op chains against MLX under mx.compile:")
            A("")
            A(
                table(
                    [
                        "chain",
                        "metric",
                        "shapes",
                        "geomean vs mx.compile",
                        "min (shape)",
                        "max (shape)",
                    ],
                    rows,
                )
            )
            A("")
        rows = [
            [
                c["cell"],
                str(c.get("helion_compute_per_call")),
                str(c.get("helion_blits_per_call")),
                str(c.get("mlx_compute_per_call")),
                str(c.get("mlx_compile_compute_per_call")),
            ]
            for c in red["fig5"]["chains"]
            if "cell" in c
        ]
        if rows:
            A(
                "GPU work per call (compute dispatches, from the encoder hooks; Helion's "
                "count includes the surrounding PyTorch wrapper kernels):"
            )
            A("")
            A(
                table(
                    [
                        "cell",
                        "Helion compute",
                        "Helion blits",
                        "MLX compute",
                        "mx.compile compute",
                    ],
                    rows,
                )
            )
            A("")
    return L


def q6k_pin(versions: dict[str, Any], q6k: str) -> str:
    """The pin of the Q6_K kernels ``q6k`` (``reduce.q6k_baseline``) names.
    A pins.json from before manifest llm-5 names the port as
    ``llama_cpp_q6k`` and has no ``llama_cpp_q6k_until_llm4``."""
    port: str = (
        versions["llama_cpp_q6k_until_llm4"]
        if "llama_cpp_q6k_until_llm4" in versions
        else versions["llama_cpp_q6k"]
    )
    if q6k == Q6K_PORT:
        return port
    if q6k == Q6K_B13311:
        return versions["llama_cpp_q6k"]
    return f"{versions['llama_cpp_q6k']}; earlier records: {port}"


def machine_table(pins: dict[str, Any], roof: dict[str, Any] | None, q6k: str) -> str:
    """The run's machine and pins; ``q6k`` is the Q6_K baseline the run timed
    (``reduce.q6k_baseline``), whose kernels the pins name by manifest."""
    m, v = pins["machine"], pins["pinned_versions"]
    rt = pins.get("runtime_versions") or {}
    return table(
        ["item", "value"],
        [
            ["Mac", machine_line(m)],
            ["Xcode / Metal", str(m.get("metal") or "–")],
            ["Helion", v["helion_ref"]],
            [
                "PyTorch",
                v["pytorch"] + (f" (ran {rt['torch']})" if rt.get("torch") else ""),
            ],
            ["MLX", v["mlx"] + (f" (ran {rt['mlx']})" if rt.get("mlx") else "")],
            ["mlx-lm", v["mlx_lm"]],
            ["llama.cpp Q6_K", q6k_pin(v, q6k)],
            [
                "Python",
                v["python"] + (f" (ran {rt['python']})" if rt.get("python") else ""),
            ],
            ["Autotuning", pins["autotuning"]["tracks_1_2"]],
            *(
                [
                    [
                        "DRAM copy roofline (measured)",
                        f"{roof['GBps']:.1f} GB/s (4 GiB read + 4 GiB write, uint4 copy)",
                    ]
                ]
                if roof
                else []
            ),
        ],
    )


def method_lines(red: dict[str, Any]) -> list[str]:
    L = [
        "### Method",
        "",
        (
            "Per cell: a tune phase, then a time phase that replays the tuned configs "
            "(a re-tune fails the cell); two sentinel-poisoned strict checks per "
            "provider; an untimed dispatch-count pass; a 5 s load streak; then paired "
            "palindromic blocks (rotated order, then reversed), each slot an untimed "
            "same-provider primer followed by timed synchronized calls. Blocks "
            "alternate between the two GPU-clock regimes until each has 3 clean "
            "blocks: hold (a background process keeps one SIMD group of one GPU core "
            "busy) and handoff (that process pauses around each timed call). A block "
            "counts only when the thermal state is nominal before and after it and no "
            f"foreign process passes the CPU gates ({gates_text(red)}). Each provider "
            "is reported in its faster regime, separately for latency, GPU time and "
            "synchronized wall time."
        ),
        "",
    ]
    for line in (regime_line(red), sensitivity_line(red)):
        if line:
            L += [line, ""]
    wake = wake_text(red)
    if wake:
        L += [f"Synchronize wake-up in this run: {wake}.", ""]
    f = red.get("aa_floor") or {}
    parts = [
        f"{100 * f[f'{metric}_abs_dev_median']:.2f}% by {NAME[metric]} "
        f"(worst {100 * f[f'{metric}_abs_dev_max']:.1f}%)"
        for metric in METRICS
        if f"{metric}_abs_dev_median" in f
    ]
    if parts:
        n = max(f.get(f"{metric}_arm_cells", 0) for metric in METRICS)
        L += [
            (
                f"Noise floor from in-session A/A arms (each arm repeats a provider in "
                f"the same blocks; {n} arm-cells): median |A/A - 1| "
                + ", ".join(parts)
                + "."
            ),
            "",
        ]
    return L


def status_lines(red: dict[str, Any]) -> list[str]:
    bl_ = red.get("blocks") or {}
    statuses = (
        "Cell statuses (operator suite): "
        + ", ".join(f"{k} {v}" for k, v in sorted(red["t1_statuses"].items()))
        + "."
        + (
            " Model patterns: "
            + ", ".join(f"{k} {v}" for k, v in sorted(red["t2_statuses"].items()))
            + "."
            if red.get("t2_statuses")
            else ""
        )
        + (
            f" {bl_['flagged']} of {bl_['blocks']} timed blocks did not count (thermal "
            "state or foreign CPU) and were repeated."
            if bl_.get("blocks")
            else ""
        )
    )
    L = ["### Cell statuses, skips and provider failures", "", statuses, ""]
    if red["not_ok"]:
        L += [
            table(
                ["cell", "status", "reason"],
                [
                    [
                        r["cell"],
                        str(r["status"]),
                        (r.get("reason") or r.get("helion_error") or "")[:120],
                    ]
                    for r in red["not_ok"]
                ],
            ),
            "",
        ]
    if red.get("retried"):
        L += [
            "Cells timed again (earlier attempts' records are kept in the data archive): "
            + ", ".join(
                f"{r['cell']} ({' -> '.join(map(str, r.get('history') or [r['previous_status']]))}"
                f" -> {r['status']})"
                for r in red["retried"]
            )
            + ".",
            "",
        ]
    pf = [p for p in red["provider_failures"] if p["provider"] != "mask_build"]
    if pf:
        groups: dict[tuple[str, str, str], list[str]] = {}
        for p in pf:
            groups.setdefault(
                (p["cell"].split(":")[0], p["provider"], str(p["status"])), []
            ).append(p["cell"])
        L += [
            (
                "Provider failures inside timed cells (those cells carry no timing for "
                "that provider):"
            ),
            "",
            table(
                ["operator", "provider", "status", "cells", "example error"],
                [
                    [
                        k[0],
                        k[1],
                        k[2],
                        f"{len(cells)}: "
                        + ", ".join(c.split(":", 1)[1] for c in cells)[:150],
                        next(
                            (
                                p.get("error") or ""
                                for p in pf
                                if p["cell"] == cells[0] and p["provider"] == k[1]
                            ),
                            "",
                        )[:100],
                    ]
                    for k, cells in sorted(groups.items())
                ],
            ),
            "",
        ]
    return L


def rerun_reproduction(
    reruns: list[dict[str, Any]], generator: str | None, also: str = ""
) -> list[str]:
    """How to reproduce the Track 1 cells later runs re-timed (``--t1-rerun``):
    each re-run from a checkout of its commit, timing the cells its
    directory holds (suite cells by ``--cells``, supplementary ones by
    ``--extra-cells``; the join takes what a later directory does not win),
    then the report joining them in order from a checkout that has
    ``--t1-rerun`` (the ``generator`` commit), and which directory gave
    which cells; nothing without a re-run.  ``also``: the report command's other
    arguments (a joined Plot 4's ``--t4-run``), so that it rebuilds the whole report."""
    if not reruns:
        return []
    commands = []
    for i, r in enumerate(reruns):
        held = r.get("held") or []
        suite = [c for c in held if not c.partition(":")[2].startswith("@")]
        extra = [c for c in held if c.partition(":")[2].startswith("@")]
        commands += [
            f"# from a clean checkout of {r.get('helion_commit') or 'its commit'}:",
            f"python benchmarks/run_metal_campaign.py run OUT{i + 2} --tracks 1"
            f" \\\n  --cells t1={','.join(suite)}"
            + (
                f" \\\n  --extra-cells {shlex.quote('t1=' + ';'.join(extra))}"
                if extra
                else ""
            ),
            "# from a checkout that has --t1-rerun"
            + (f", such as {generator}" if generator else "")
            + ":"
            if i == len(reruns) - 1
            else "",
        ]
    return [
        (
            "The report takes some Track 1 cells from later runs on the same machine "
            "and software stack, joined in this order (a later one wins a cell):"
        ),
        "",
        "```",
        *[c for c in commands if c],
        "python benchmarks/run_metal_campaign.py report OUT "
        + " ".join(f"--t1-rerun OUT{i + 2}" for i in range(len(reruns)))
        + (f" {also}" if also else ""),
        "```",
        "",
        "where "
        + "; ".join(
            f"OUT{i + 2} is {shlex.quote(str(r.get('dir')))}, which gave "
            f"{', '.join(r.get('cells') or [])}"
            for i, r in enumerate(reruns)
        )
        + ".",
        "",
    ]


def reproduction_lines(
    pins: dict[str, Any],
    archive_url: str | None,
    t4: dict[str, Any] | None = None,
    with_t3: bool = False,
) -> list[str]:
    L = [
        "### Reproduction",
        "",
        (
            "From a clean checkout of the measured Helion commit, in an environment "
            "built from benchmarks/metal/campaign/pins.json (benchmarks/metal/README.md, "
            "Reproducing the blog numbers), as one exclusive use of the GPU:"
        ),
        "",
        "```",
        "python benchmarks/run_metal_campaign.py run OUT",
        "  # every track: tune -> time (track 1 with the int4 row sweep); one retry",
        "  # pass for cells without enough clean blocks; Tracks 3 and 4, each with",
        "  # its own driver; the copy roofline; then:",
        "python benchmarks/run_metal_campaign.py report OUT   # reduce + report again",
        "```",
        "",
    ]
    gen = generator_commit()
    reruns = pins.get("t1_reruns") or []
    joined = (t4 or {}).get("runs") or []
    verify_runs = (t4 or {}).get("verify_runs") or []
    prefill_runs = (t4 or {}).get("prefill_runs") or []
    multi = t4_present(t4) and len(joined) + len(verify_runs) + len(prefill_runs) > 1
    # A joined Plot 4's arguments (its run directories, verify-only and prefill-only runs),
    # which the Track 1 re-runs' report command carries too.
    t4_args = (
        " ".join(f"--t4-run DIR{i + 1}" for i in range(len(joined)))
        + "".join(f" --t4-verify-run VDIR{i + 1}" for i in range(len(verify_runs)))
        + "".join(f" --t4-prefill-run PDIR{i + 1}" for i in range(len(prefill_runs)))
        + (
            " --t4-msl-identity MSL_IDENTITY.json"
            if (t4 or {}).get("msl_identity")
            else ""
        )
        if multi
        else ""
    )
    L += rerun_reproduction(reruns, gen[0] if gen else None, t4_args)
    if multi:
        assert t4 is not None
        L += [
            (
                f"Plot 4 joins {len(joined)} Track 4 run "
                f"director{'ies' if len(joined) != 1 else 'y'}"
                + "".join(
                    f" and takes its {phase} rows from {len(phase_runs)} {phase}-only "
                    f"run{'s' if len(phase_runs) != 1 else ''} (`track4 run --{phase}-only`)"
                    for phase, phase_runs in (
                        ("verify", verify_runs),
                        ("prefill", prefill_runs),
                    )
                    if phase_runs
                )
                + ", each run on its own "
                "(`python -m benchmarks.metal.campaign.track4 run DIR --expected-head SHA "
                "--checkpoints ...`), into one summary; their checkpoints and heads"
                + (
                    ", and the MSL-identity record that joins them,"
                    if t4.get("msl_identity")
                    else ""
                )
                + " are in Transformers + Helion details. `run_metal_campaign.py report "
                "OUT --t4-run DIR ...` reduces the directories into that summary itself "
                "(each run on the campaign's machine with its Python and torch; their Helion "
                "commits may differ); without --t4-run it keeps a summary whose directories "
                "include the campaign's OUT/t4, matching the run's environment (it leaves "
                "Plot 4 out otherwise); the report module renders any joined summary. To make "
                "the summary and the report again, in one step or two:"
            ),
            "",
            "```",
            "python benchmarks/run_metal_campaign.py report OUT "
            + "".join(f"--t1-rerun OUT{i + 2} " for i in range(len(reruns)))
            + t4_args
            + " [--findings MD] [--archive-url URL]",
            "# or",
            "python -m benchmarks.metal.campaign.track4 reduce "
            + " ".join(f"DIR{i + 1}" for i in range(len(joined)))
            + "".join(f" --verify-run VDIR{i + 1}" for i in range(len(verify_runs)))
            + "".join(f" --prefill-run PDIR{i + 1}" for i in range(len(prefill_runs)))
            + " --to OUT/report"
            + (" --msl-identity MSL_IDENTITY.json" if t4.get("msl_identity") else ""),
            "python -m benchmarks.metal.campaign.report OUT/report \\",
            "  "
            + " ".join(
                (["--t3 OUT/report/t3_summary.json"] if with_t3 else [])
                + ["--t4 OUT/report/t4_summary.json"]
            )
            + " \\",
            "  [--findings MD] [--archive-url URL] --out OUT/report",
            "```",
            "",
            "where "
            + "; ".join(
                [
                    f"DIR{i + 1} is {shlex.quote(run['dir'])}"
                    for i, run in enumerate(joined)
                ]
                + [
                    f"VDIR{i + 1} is {shlex.quote(run['dir'])}"
                    for i, run in enumerate(verify_runs)
                ]
                + [
                    f"PDIR{i + 1} is {shlex.quote(run['dir'])}"
                    for i, run in enumerate(prefill_runs)
                ]
            )
            + ".",
            "",
        ]
    elif t4_present(t4):
        details = bool((t4 or {}).get("markdown"))
        L += [
            (
                "Plot 4 comes from Track 4 of the same run (`--tracks 4` runs it "
                "alone; its checkpoints, llama.cpp build and Helion kernels for "
                "Transformers are set up as benchmarks/metal/README.md says)"
                + (
                    "; its commit, pins and method are in Transformers + Helion details"
                    if details
                    else ""
                )
                + ". The report takes its summary with the run's other inputs:"
            ),
            "",
            "```",
            "python -m benchmarks.metal.campaign.report OUT/report \\",
            "  "
            + " ".join(
                (["--t3 OUT/report/t3_summary.json"] if with_t3 else [])
                + ["--t4 t4_summary.json"]
            )
            + " \\",
            "  [--findings MD] [--archive-url URL] --out OUT/report",
            "```",
            "",
        ]
    measured = measured_commit(pins)
    if measured and gen and (gen[1] or not gen[0].startswith(measured)):
        L += [
            (
                f"The numbers were measured at Helion commit {measured}"
                + (
                    " (Plot 4's at its run directories' heads: Transformers + Helion "
                    "details)"
                    if len(joined) > 1
                    else ""
                )
                + rerun_clause(pins)
                + f"; this report was generated from those records by commit {gen[0]}"
                + (" with local changes" if gen[1] else "")
                + ", whose reduction and report code made the tables and charts."
            ),
            "",
        ]
    archive = (
        f"data archive {archive_url}"
        if archive_url
        else "the data archive published with this report"
    )
    L.append(
        "Per-cell CSVs (every provider's latency, GPU time, synchronized wall time and "
        "wake-up in ms, speedups per metric and per regime, dispatch counts, kernel "
        "names, configs, MSL hashes): `t1_cells.csv`, `t2_cells.csv`; column "
        f"definitions in `columns.md`. Raw records, autotuned configs and compiled Metal "
        f"source: {archive}."
    )
    return L


def write_md(
    red: dict[str, Any],
    rdir: Path,
    out: Path,
    charts: dict[str, str | None],
    data: dict[str, Any],
    t3: dict[str, Any] | None,
    t4: dict[str, Any] | None,
    pins: dict[str, Any],
    findings: str | None,
    session2: Path | None,
    archive_url: str | None,
) -> None:
    """report.md: the four plots first, then the draft's numbers and the
    findings, and an appendix with everything else."""
    chip = pins["machine"].get("chip") or "Apple silicon"
    evaluated = claims.evaluate(red, t3)
    cv = claims.values(evaluated)
    rows = suite_cells(rdir)
    stats = baseline_stats(rows) if rows else []
    lines = header_lines(pins, chip, t4)
    lines += tldr_lines(
        data["op_suite"],
        data["mlx_suite"],
        data["groups"],
        t3,
        t4,
        any(o["mlx_as"] == "mx.compile" for o in data["ops_mlx"]),
    )
    lines += plots_section(
        charts,
        data["ops"],
        data["op_suite"],
        data["losses"],
        data["groups"],
        t3,
        data["graphs"],
        t4,
        data,
    )
    lines += [
        "## Numbers to update in the draft",
        "",
        (
            "The draft's numbers are wall latency (the November harness: a back-to-back "
            "latency loop, MLX 0.32.4, torch nightly). The new ones are latency per call "
            "and GPU time per call (Appendix: How to read the numbers)."
        ),
        "",
        claims.table(red, t3, evaluated),
        "",
    ]
    if findings:
        lines += [findings.rstrip(), ""]
    A = lines.append
    A("## Appendix")
    A("")
    lines += metrics_section(red, level="###")
    A(demote((Path(__file__).parent / "report_notes.md").read_text().rstrip()))
    A("")
    A("### Machine and software")
    A("")
    A(machine_table(pins, red.get("roof"), q6k_baseline(rows)))
    A("")
    if data.get("ops_gpu"):
        A("### Plot 1 by GPU time")
        A("")
        A(
            "Plot 1's comparison by GPU time per call: each system's speedup over "
            "torch eager, geometric mean over the shapes it timed (its count in "
            "parentheses where it is not every shape of the operator)."
        )
        A("")
        A(operator_gpu_table(data["ops_gpu"]))
        A("")
    lines += mlx_operator_lines(
        charts, data["ops_mlx"], data["mlx_suite"], data.get("rope_accuracy")
    )
    lines += figure_tables(red, charts, cv, q6k_baseline(rows))
    lines += every_baseline_section(red, rows, stats)
    if rows:
        A("### Helion against every baseline, per operator")
        A("")
        A(
            "Geometric mean over each operator's shapes, latency (GPU time); "
            "> 1.00x: Helion faster:"
        )
        A("")
        A(operator_baseline_table(rows))
        A("")
    if t3:
        A("### TorchInductor details")
        A("")
        A(
            "This track uses its own harness and timing: wall time per call over "
            "batches of back-to-back calls (up to 32 calls, about 8 ms, one synchronize "
            "per batch), the median over orders balanced between the arms; both arms "
            "run in PyTorch, so they share the synchronize."
        )
        A("")
        A(t3.get("markdown", ""))
        A("")
    modes = t4_modes(t4)
    if modes or (t4 and t4.get("markdown")):
        A("### Transformers + Helion details")
        A("")
    if modes:
        rule = str((t4 or {}).get("decode_rule") or "").strip()
        A(
            "Decode in both modes (tokens/s, medians over rounds)."
            + (f" {rule}" if rule else "")
            + " The last column names the modes the speedup took:"
        )
        A("")
        A(
            table(
                [
                    "checkpoint",
                    "system",
                    "system synced",
                    "system own loop",
                    "stock synced",
                    "stock own loop",
                    "modes (system / stock)",
                ],
                modes,
            )
        )
        A("")
    if t4 and t4.get("markdown"):
        A(str(t4["markdown"]))
        A("")
    if session2 is not None:
        A("### Repeatability: second session")
        A("")
        A(repeatability(rdir, session2))
        A("")
    if red.get("previous"):
        triage_section(red, lines)
    lines += method_lines(red)
    lines += status_lines(red)
    lines += reproduction_lines(pins, archive_url, t4, with_t3=t3 is not None)
    (out / "report.md").write_text("\n".join(lines) + "\n")


def triage_section(red: dict[str, Any], lines: list[str]) -> None:
    """Cells that moved more than 10 % against the earlier snapshot."""
    A = lines.append
    A("### Changes against the November snapshot (> 10%)")
    A("")
    tri = red["triage"]
    if not tri:
        A("None.")
        A("")
        return
    A(
        "Triage triggers, not confirmed regressions: between the snapshots the Helion "
        "tree, MLX (0.32.4 -> 0.32.5), torch (nightly -> 2.16.0 RC) and the timing "
        "method all changed. November measured wall latency of a back-to-back loop; "
        "the new latency is call-to-completion (it ends at the GPU's end of the call, "
        "not at the synchronize's return), with each provider in its faster GPU-clock "
        "regime. \"Which side moved\" compares each arm's own time with November's: a "
        "side counts as moved beyond 10%. Small cells run faster on both sides here, "
        "because the GPU no longer drops its clock between calls and the synchronize's "
        "wake-up is left out, so for them the ratio is the comparable number."
    )
    A("")

    def side(t: dict[str, Any]) -> str:
        h0, h1, m0, m1 = (
            t.get("old_helion_wall_ms"),
            t.get("helion_issue_ms"),
            t.get("old_mlx_wall_ms"),
            t.get("mlx_issue_ms"),
        )
        if not (h0 and h1 and m0 and m1):
            return "-"
        h, m = h1 / h0 - 1, m1 / m0 - 1

        def word(d: float, who: str) -> str:
            return f"{who} {'faster' if d < 0 else 'slower'} {100 * abs(d):.0f}%"

        if abs(h) > 0.10 and abs(m) > 0.10:
            return word(h, "Helion") + ", " + word(m, "MLX")
        if abs(h) > 0.10:
            return word(h, "Helion")
        if abs(m) > 0.10:
            return word(m, "MLX")
        return "neither alone"

    t1t: list[dict[str, Any]] = [t for t in tri if t.get("old_mlx_wall") is not None]
    t2t: list[dict[str, Any]] = [t for t in tri if t.get("old_mlx_wall") is None]
    if t1t:
        A(
            f"Operator suite ({len(t1t)} cells), speedup over MLX by latency against "
            "November's wall latency:"
        )
        A("")
        A(
            table(
                [
                    "cell",
                    "new (latency)",
                    "Nov (wall)",
                    "change",
                    "Helion ms new / Nov",
                    "MLX ms new / Nov",
                    "which side moved",
                    "new (GPU)",
                ],
                [
                    [
                        t["cell"],
                        fx(t.get(f"mlx_{LAT}")),
                        fx(t.get("old_mlx_wall")),
                        f"{100 * t['delta_vs_old']:+.0f}%",
                        f"{fms(t.get('helion_issue_ms'))} / {fms(t.get('old_helion_wall_ms'))}",
                        f"{fms(t.get('mlx_issue_ms'))} / {fms(t.get('old_mlx_wall_ms'))}",
                        side(t),
                        fx(t.get(f"mlx_{GPU}")),
                    ]
                    for t in sorted(t1t, key=operator.itemgetter("delta_vs_old"))
                ],
            )
        )
        A("")
    if t2t:
        A(
            f"Model patterns ({len(t2t)} cells): November's Track 2 measured GPU time "
            "over interleaved batches (calls overlapping in flight), this campaign GPU "
            "time per synchronized call; the change compares those two GPU numbers:"
        )
        A("")
        A(
            table(
                [
                    "cell",
                    "new (GPU per call)",
                    "Nov (GPU, batched)",
                    "change",
                    "new (latency)",
                ],
                [
                    [
                        t["cell"],
                        fx(t.get(f"mlx_{GPU}")),
                        fx(t.get("old_mlx_gpu_batched")),
                        f"{100 * t['delta_vs_old']:+.0f}%",
                        fx(t.get(f"mlx_{LAT}")),
                    ]
                    for t in sorted(t2t, key=operator.itemgetter("delta_vs_old"))
                ],
            )
        )
        A("")


def input_problem(
    findings: Path | None,
    session2: Path | None,
    t3: Path | None = None,
    t4: Path | None = None,
) -> str | None:
    """Why an explicitly named input cannot be used, if it cannot."""
    for flag, path in (("--findings", findings), ("--t3", t3), ("--t4", t4)):
        if path is not None and not path.is_file():
            return f"{flag} {path} is not a file"
    if session2 is not None:
        tables = [session2 / name for name in ("t1_cells.csv", "t2_cells.csv")]
        if not any(t.exists() for t in tables) or any(
            t.exists() and not t.is_file() for t in tables
        ):
            return f"--session2 {session2} holds no t1/t2_cells.csv files"
    return None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Charts and report.md from reduce's output."
    )
    ap.add_argument("reduced", type=Path)
    ap.add_argument("--t3", type=Path, help="Track 3's t3_summary.json")
    ap.add_argument(
        "--t4",
        type=Path,
        help="Track 4's t4_summary.json (Transformers + Helion; Plot 4)",
    )
    ap.add_argument(
        "--pins",
        type=Path,
        help="the run's pins.json (default REDUCED/pins.json)",
    )
    ap.add_argument(
        "--findings",
        type=Path,
        help="Markdown for 'What changed since the draft' "
        "(default: REDUCED/findings.md when it exists)",
    )
    ap.add_argument(
        "--session2", type=Path, help="a second session's reduce output, to compare"
    )
    ap.add_argument("--archive-url", help="the data archive's URL, for Reproduction")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    problem = input_problem(args.findings, args.session2, args.t3, args.t4)
    if problem:
        raise SystemExit(f"report: {problem}")
    args.out.mkdir(parents=True, exist_ok=True)
    red = json.loads((args.reduced / "reduced.json").read_text())
    pins = json.loads((args.pins or args.reduced / "pins.json").read_text())
    chip = pins["machine"].get("chip") or "Apple silicon"
    t3 = json.loads(args.t3.read_text()) if args.t3 else None
    t4 = json.loads(args.t4.read_text()) if args.t4 else None
    ops = operator_rows(args.reduced, LAT, "torch_eager")
    ops_gpu = operator_rows(args.reduced, GPU, "torch_eager")
    ops_mlx = operator_rows(args.reduced, LAT)
    ops_mlx_gpu = operator_rows(args.reduced, GPU)
    data = {
        "ops": ops,
        "op_suite": operator_suite(ops, ops_gpu, "torch_eager"),
        "ops_gpu": ops_gpu,
        "losses": eager_losses(args.reduced),
        "ops_mlx": ops_mlx,
        "mlx_suite": operator_suite(ops_mlx, ops_mlx_gpu),
        "rope_accuracy": rope_accuracy(args.reduced),
        "int4_native": pytorch_int4(args.reduced),
        "regime_figures": regime_figures(args.reduced),
        "groups": fragment_groups(args.reduced),
        "graphs": inductor_graphs(t3, args.t3.parent / "t3_graphs.csv" if t3 else None),
    }
    charts = {
        "plot1": plot_operator_scorecard(
            ops, data["op_suite"], args.out, chip, data["int4_native"]
        ),
        "mlx_ops": plot_operators(ops_mlx, args.out, chip, LAT, "operators_vs_mlx.png"),
        "mlx_ops_gpu": plot_operators(
            ops_mlx_gpu, args.out, chip, GPU, "operators_vs_mlx_gpu.png"
        ),
        "plot2": plot_fragments(data["groups"], args.out, chip),
        "plot3": plot_inductor(t3, data["graphs"], args.out, chip),
        "plot4": plot_transformers(t4, args.out, chip),
        "fig3": fig3(red, args.out, chip),
        "int4_sweep": int4_sweep(red, args.out),
    }
    findings_path = args.findings or (args.reduced / "findings.md")
    findings = findings_path.read_text() if findings_path.exists() else None
    write_md(
        red,
        args.reduced,
        args.out,
        charts,
        data,
        t3,
        t4,
        pins,
        findings,
        args.session2,
        args.archive_url,
    )
    print(json.dumps(charts))


if __name__ == "__main__":
    main()
