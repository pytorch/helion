"""Charts and report.md from reduce's output (and Tracks 3's and 4's summaries).

usage: python -m benchmarks.metal.campaign.report REDUCED_DIR [--t3 JSON]
           [--t4 JSON] [--pins JSON] [--findings MD] [--session2 DIR]
           [--archive-url URL] --out DIR

report.md leads with four plots, each a speedup against one baseline: a
title, what was measured and how to read a number, a TL;DR of one bullet per
plot, then

1. operators: Helion, torch.compile and torch eager against MLX per operator
   (MLX as reduce's compiled mapping takes it), with a suite table;
2. model fragments: Track 2's cells, one Helion kernel against mlx-lm's code;
3. Helion as torch.compile's backend against stock Inductor (``--t3``);
4. Transformers + Helion against llama.cpp and mlx-lm (``--t4``), or a line
   saying the measurement is pending.

Then the draft's numbers beside the new ones and the findings ("What changed
since the draft", from ``--findings``; default REDUCED_DIR/findings.md when it
exists).  An appendix holds the rest: the metric definitions, the method notes
(report_notes.md beside this module), the machine, Plot 1 by GPU time, the
draft's Figure 3 and the Figure 4/5 tables with raw times, Helion against
every baseline, Tracks 3's and 4's details, statuses and failures, and how to
reproduce the run.

The headline metric is latency per call (call to completion: from the host
call to the GPU's end of the call's last command buffer, so Python, launch
and GPU time together); GPU time per call (the span of the call's command
buffers) stands beside it, in parentheses in the text, to separate kernel
quality from launch cost; the suite aggregates add synchronized wall time.
Plot 1 gives each system its own color; Plots 2 and 3 draw latency (or wall
time) dark and GPU time light; Plot 4 draws Transformers + Helion dark and
stock Transformers light; red marks Helion slower.

Track 4's summary (``--t4``, t4_summary.json) holds ``numbers.rows``, one per
(panel, model, label, system): ``panel`` "gguf" (llama.cpp = 1x) or "mlx4"
(mlx-lm = 1x), ``model``, ``phase`` "prefill" or "decode", ``label`` (pp512,
pp2048, tg128, tg128@4096), ``system`` "helion" or "stock", ``speedup`` (the
engine's time over the system's), ``speedup_range`` [min, max] over rounds
and ``status`` ("ok", or why the row failed); decode rows add
``system_mode`` and ``baseline_mode`` ("synced" or "own loop": the mode each
side's number took) and ``modes`` ({"helion"|"baseline": {"synced": tok/s,
"own loop": tok/s}}). ``numbers.checks`` maps each checkpoint to its
correctness against a dense fp32 reference: ``panel``, ``model``,
``helion_vs_dense`` and ``reference_vs_dense`` ({top1, kl_mean, kl_max}),
``helion_vs_reference_top1`` and ``tokens_identical``. At the top level:
``markdown`` (the appendix's details), ``helion_commit``, ``decode_rule``
and, when no stock Transformers row exists, ``stock_absent`` (why).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import statistics
import subprocess
from typing import TYPE_CHECKING
from typing import Any
from typing import TypeGuard

import matplotlib  # pyrefly: ignore[missing-import]

matplotlib.use("Agg")

import operator

from matplotlib.lines import Line2D  # pyrefly: ignore[missing-import]
from matplotlib.patches import Patch  # pyrefly: ignore[missing-import]
import matplotlib.pyplot as plt  # pyrefly: ignore[missing-import]
from matplotlib.ticker import FixedLocator  # pyrefly: ignore[missing-import]
from matplotlib.ticker import FuncFormatter  # pyrefly: ignore[missing-import]
from matplotlib.ticker import NullFormatter  # pyrefly: ignore[missing-import]

from . import claims
from .reduce import CHAINS
from .reduce import HANDWRITTEN
from .reduce import gmean

if TYPE_CHECKING:
    from matplotlib.axes import Axes  # pyrefly: ignore[missing-import]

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
WIDE_TICKS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]
SHOW = {"helion": "Helion", "mlx": "MLX", "mlx_compile": "mx.compile"}


def log_ticks(lo: float, hi: float) -> list[float]:
    """Speedup ticks between lo and hi, 1x always among them; 1-2-5 per
    decade when the range spans more than a decade and a half."""
    base = LOG_TICKS if hi / lo < 30 else WIDE_TICKS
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


def bar_pairs(
    ax: Axes,
    labels: list[str],
    lat: list[float | None],
    gpu: list[float | None],
    title: str,
    baseline: str,
) -> None:
    xs = list(range(len(labels)))
    w = 0.4
    lc = [LAT_C if (v or 0) >= 1 else LOSS_C for v in lat]
    gc = [GPU_C if (g or 0) >= 1 else LOSS_L for g in gpu]
    ax.bar([x - w / 2 for x in xs], [v or 0 for v in lat], w, color=lc, label=LONG[LAT])
    ax.bar([x + w / 2 for x in xs], [g or 0 for g in gpu], w, color=gc, label=LONG[GPU])
    for x, v, g in zip(xs, lat, gpu, strict=True):
        if v:
            ax.text(
                x - w / 2,
                v,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=14,
                fontweight="bold",
                rotation=90,
            )
        if g:
            ax.text(
                x + w / 2,
                g,
                f"{g:.2f}",
                ha="center",
                va="bottom",
                fontsize=13,
                rotation=90,
                color=GPU_TEXT,
            )
    ax.axhline(1.0, color="black", lw=1.2)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_ylabel(f"speedup over {baseline} (x)")
    ax.set_title(title)
    top = max([v or 0 for v in lat] + [g or 0 for g in gpu] + [1.2])
    ax.set_ylim(0, top * 1.25)


def fig3(red: dict[str, Any], out: Path, chip: str) -> str | None:
    dec = red["fig3"]["decode_attention"]
    i4 = red["fig3"]["int4_gemm"]
    if not dec and not i4:
        return None
    fig, axes = plt.subplots(
        1, 2, figsize=(22, 8.5), gridspec_kw={"width_ratios": [9, 8]}
    )
    if dec:
        dec = sorted(dec, key=lambda r: (r["params"]["T"], r["params"]["L"]))
        labels = [
            f"{r['params']['T']} row{'s' if r['params']['T'] > 1 else ''}\n"
            f"{r['params']['L'] // 1024}K keys"
            for r in dec
        ]
        bar_pairs(
            axes[0],
            labels,
            [r.get(f"mlx_{LAT}") for r in dec],
            [r.get(f"mlx_{GPU}") for r in dec],
            "decode_attention (FP16, 32 Q / 8 KV heads, D=128)",
            "mx.fast SDPA",
        )
    if i4:
        i4 = sorted(i4, key=lambda r: (r["params"]["L"], r["params"]["B"]))
        labels = []
        for r in i4:
            p = r["params"]
            m = p["B"] * p["L"]
            labels.append(
                f"M={m if m < 1000 else str(m // 1024) + 'K'}\n{p['K']}x{p['N']}"
            )
        bar_pairs(
            axes[1],
            labels,
            [r.get(f"mlx_{LAT}") for r in i4],
            [r.get(f"mlx_{GPU}") for r in i4],
            "int4_gemm (BF16 x INT4)",
            "mx.quantized_matmul",
        )
        axes[1].tick_params(axis="x", labelsize=13)
    axes[0].legend(handles=LEGEND, loc="upper left")
    fig.suptitle(f"Shape adaptivity on {chip}: Helion vs MLX, per shape", fontsize=22)
    fig.tight_layout()
    path = out / "fig3_shape_adaptivity.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path.name


# A color per system, Helion's the strongest; stock Transformers is Plot 4's
# light reference.
SYSTEM_C = {
    "helion": "#1546b8",
    "torch_compile": "#f28e2b",
    "torch_eager": "#3f9b8f",
    "stock": "#c4c4c4",
}
SYSTEM_NAME = {
    "helion": "Helion",
    "torch_compile": "torch.compile",
    "torch_eager": "torch eager",
    "stock": "stock Transformers",
}
OPERATOR_SYSTEMS = ("helion", "torch_compile", "torch_eager")


def log_yaxis(ax: Axes, lo: float, hi: float, baseline: str, room: float = 1.6) -> None:
    """A log speedup axis on y that always shows 1x, labelled with the
    plot's baseline."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator(log_ticks(lo, hi)))
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{baseline} = 1x" if v == 1 else f"{v:g}x")
    )
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(min(lo, 1) / 1.6, max(hi, 1) * room)


def group_labels(
    ax: Axes, spans: list[tuple[float, float, str, str]], first: float = -0.07
) -> None:
    """Under a vertical bar chart: each group's name (bold) and a detail
    line, centred under its bars, with a dotted line between groups."""
    for i, (a, b, name, detail) in enumerate(spans):
        mid = (a + b) / 2
        ax.text(
            mid,
            first,
            name,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=15,
            fontweight="bold",
        )
        ax.text(
            mid,
            first - (0.11 if "\n" in name else 0.065),
            detail,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=14,
        )
        if i:
            ax.axvline((spans[i - 1][1] + a) / 2, color="#999", lw=1, ls=":")


def bar_from_one(
    ax: Axes,
    x: float,
    v: float,
    w: float,
    color: str,
    bold: bool,
    horizontal: bool,
    spread: tuple[float, float] | None = None,
) -> None:
    """A speedup bar drawn from 1x (left or down when below 1x), with its
    value beyond its end (and beyond its spread's line, when given)."""
    text = f"{v:.2f}" if horizontal is False else f"{v:.2f}x"
    style = {
        "fontsize": 14 if bold else 13,
        "fontweight": "bold" if bold else "normal",
        "color": "black" if bold else GPU_TEXT,
    }
    if horizontal:
        ax.barh(x, v - 1, w, left=1, color=color)
        ax.text(
            v * 1.05 if v >= 1 else v / 1.05,
            x,
            text,
            va="center",
            ha="left" if v >= 1 else "right",
            **style,
        )
    else:
        ax.bar(x, v - 1, w, bottom=1, color=color)
        end = v
        if spread is not None:
            ax.vlines(x, spread[0], spread[1], color="black", lw=1.6)
            end = max(v, spread[1]) if v >= 1 else min(v, spread[0])
        ax.text(
            x,
            end * 1.04 if v >= 1 else end / 1.04,
            text,
            ha="center",
            va="bottom" if v >= 1 else "top",
            rotation=90,
            **style,
        )


def speedup_over(
    r: dict[str, Any], base: str, system: str, metric: str
) -> float | None:
    """The system's speedup over the baseline in one cell, from the cell's
    speedup columns (each a provider's time over Helion's): Helion's is the
    baseline's column itself, as reduce takes it; another system's divides
    the baseline's column by its own."""
    b = cell_ratio(r, base, metric)
    if b is None or system == "helion":
        return b
    own = cell_ratio(r, system, metric)
    return b / own if own else None


def operator_rows(rdir: Path, metric: str) -> list[dict[str, Any]]:
    """Plot 1's data: per operator, each system's speedup over MLX per shape,
    and why a system has none. MLX is what reduce's compiled mapping takes:
    its hand-written kernel (llama.cpp's kernels for Q6_K), its composed ops
    under mx.compile for the chains, and for RoPE mx.fast.rope from Track 2's
    cells when they have this metric, else Track 1's MLX arm, composed ops."""
    rope_fast = [
        r
        for r in load_csv(rdir / "t2_cells.csv")
        if r.get("kernel") == "rope_fast"
        and r.get("status") == "ok"
        and cell_ratio(r, "mlx", metric)
    ]
    per: dict[str, list[dict[str, Any]]] = {"rope": []} if rope_fast else {}
    for r in suite_cells(rdir):
        per.setdefault(r["kernel"], []).append(r)
    out = []
    for k, rows in sorted(per.items()):
        src, base = rows, "mlx_compile" if k in CHAINS else "mlx"
        baseline = (
            "mx.compile" if k in CHAINS else "llama.cpp" if k == "q6k_matmul" else "MLX"
        )
        if k == "rope":
            src, baseline = (
                (rope_fast, "mx.fast.rope") if rope_fast else (rows, "MLX composed ops")
            )
        values: dict[str, list[float]] = {}
        why: dict[str, str] = {}
        for system in OPERATOR_SYSTEMS:
            vals = [x for r in src if (x := speedup_over(r, base, system, metric))]
            if vals:
                values[system] = vals
            elif any(r.get(f"{system}_status") == "failed_correctness" for r in src):
                why[system] = "wrong results"
            elif src is rope_fast:
                why[system] = "not timed against mx.fast.rope"
            else:
                why[system] = "no timing"
        out.append({"kernel": k, "baseline": baseline, "values": values, "why": why})
    return out


def operator_suite(
    lat: list[dict[str, Any]], gpu: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Per system, over every shape it ran: the geomean speedup over MLX by
    latency and by GPU time, and the shapes at 1.00x or more."""
    out = {}
    for system in OPERATOR_SYSTEMS:
        lv = [v for o in lat for v in o["values"].get(system, [])]
        gv = [v for o in gpu for v in o["values"].get(system, [])]
        if lv:
            out[system] = {
                "geomean": gmean(lv),
                "wins": sum(v > 1 for v in lv),
                "n": len(lv),
                "gpu": gmean(gv),
            }
    return out


def plot_operators(
    ops: list[dict[str, Any]], out: Path, chip: str, metric: str, name: str
) -> str | None:
    """Plot 1: per operator, Helion, torch.compile and torch eager against
    MLX (1x), sorted by Helion's speedup."""
    ops = sorted(
        (o for o in ops if o["values"].get("helion")),
        key=lambda o: gmean(o["values"]["helion"]) or 0,
    )
    if not ops:
        return None
    fig, ax = plt.subplots(figsize=(17, 0.9 * len(ops) + 3))
    h = 0.27
    offsets = {"helion": h, "torch_compile": 0.0, "torch_eager": -h}
    seen = [1.0]
    for y, o in enumerate(ops):
        for system, dy in offsets.items():
            vals = o["values"].get(system)
            if not vals:
                ax.text(
                    1.07,
                    y + dy,
                    f"{SYSTEM_NAME[system]}: {o['why'][system]}",
                    va="center",
                    fontsize=12,
                    style="italic",
                    color="#222",
                )
                continue
            v = gmean(vals) or 1.0
            color = LOSS_C if system == "helion" and v < 1 else SYSTEM_C[system]
            bar_from_one(ax, y + dy, v, h, color, system == "helion", True)
            seen.append(v)
    bracketed = sorted({o["baseline"] for o in ops} - {"MLX"})
    ax.set_yticks(range(len(ops)))
    ax.set_yticklabels(
        [
            o["kernel"] + ("" if o["baseline"] == "MLX" else f"  [{o['baseline']}]")
            for o in ops
        ],
        fontsize=15,
    )
    ax.set_ylim(-0.6, len(ops) - 0.4)
    log_axis(ax, min(seen), max(seen))
    ax.set_xlim(min(*seen, 1) / 3.5, max(*seen, 1) * 2.4)
    ax.axvline(1.0, color="black", lw=1.8)
    ax.text(
        1.0,
        1.003,
        "MLX = 1x",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=15,
        fontweight="bold",
    )
    # Under the axis: a legend inside it would cover a row's bars or notes.
    fig.legend(
        handles=[
            *(Patch(color=SYSTEM_C[s], label=SYSTEM_NAME[s]) for s in OPERATOR_SYSTEMS),
            Patch(color=LOSS_C, label="red: Helion slower than MLX"),
        ],
        loc="lower center",
        ncol=4,
        fontsize=15,
    )
    ax.set_xlabel(
        f"speedup over MLX by {NAME[metric]} (geomean over the operator's shapes)"
    )
    ax.set_title(
        f"Operators on {chip}: torch eager, torch.compile, MLX and Helion"
        + (f" ({NAME[metric]})" if metric != LAT else "")
        + "\n(MLX = 1x: its hand-written kernel"
        + (f"; [bracketed]: {', '.join(bracketed)}" if bracketed else "")
        + ")",
        pad=28,
    )
    fig.tight_layout(rect=(0, 0.75 / (0.9 * len(ops) + 3), 1, 1))
    path = out / name
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path.name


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


def two_lines(label: str) -> str:
    """A group label on two lines: the model (or the operation), then the
    pattern."""
    head, _, rest = label.partition(" ")
    if head == "Gemma":
        num, _, rest = rest.partition(" ")
        head = f"{head} {num}"
    return f"{head}\n{rest}" if rest else head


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
    (1x), grouped by pattern."""
    if not groups:
        return None
    fig, ax = plt.subplots(figsize=(27, 11))
    w = 0.4
    x = 0.0
    ticks: list[float] = []
    ticklabels: list[str] = []
    spans: list[tuple[float, float, str, str]] = []
    seen = [1.0]
    for g in groups:
        start = x
        for r in g["rows"]:
            for metric, dx, c, cl in (
                (LAT, -w / 2, LAT_C, LOSS_C),
                (GPU, w / 2, GPU_C, LOSS_L),
            ):
                v = r.get(f"mlx_{metric}")
                if v:
                    bar_from_one(
                        ax, x + dx, v, w, c if v >= 1 else cl, metric == LAT, False
                    )
                    seen.append(v)
            ticks.append(x)
            ticklabels.append(cell_label(r.get("label")))
            x += 1
        spans.append((start, x - 1, two_lines(g["label"]), g["kernels"]))
        x += 1.1
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticklabels, fontsize=13, rotation=30, ha="right")
    ax.set_xlim(-0.8, x - 1.1 + 0.2)
    log_yaxis(ax, min(seen), max(seen), "mlx-lm", room=2.2)
    ax.axhline(1.0, color="black", lw=1.8)
    group_labels(ax, spans, first=-0.13)
    ax.legend(handles=LEGEND, loc="upper right")
    ax.set_ylabel("speedup over mlx-lm's code (x, log scale)")
    ax.set_title(
        f"Model fragments on {chip}: mlx-lm's code vs one Helion kernel "
        "(mlx-lm = 1x; both in MLX's runtime)"
    )
    fig.subplots_adjust(left=0.07, right=0.99, top=0.93, bottom=0.27)
    path = out / "plot2_fragments.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path.name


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


def plot_inductor(
    t3: dict[str, Any] | None, graphs: list[dict[str, Any]], out: Path, chip: str
) -> str | None:
    """Plot 3: Track 3's graphs, Helion inside torch.compile against stock
    torch.compile (1x), grouped by family with the family geomeans."""
    n = (t3 or {}).get("numbers") or {}
    if not graphs:
        return None
    fams = sorted(
        (n.get("families") or {}).items(), key=lambda kv: -(kv[1]["geomean"] or 0)
    )
    fig, ax = plt.subplots(figsize=(25, 10))
    w = 0.42
    x = 0.0
    spans: list[tuple[float, float, str, str]] = []
    seen = [1.0]
    for fam, fv in fams:
        rs = sorted(
            (r for r in graphs if r.get("family") == fam),
            key=lambda r: -(r.get("speedup") or 0),
        )
        start = x
        for r in rs:
            for key, dx, c, cl in (
                ("speedup", -w / 2, LAT_C, LOSS_C),
                ("gpu_speedup", w / 2, GPU_C, LOSS_L),
            ):
                v = r.get(key)
                if isinstance(v, float) and v > 0:
                    ax.bar(x + dx, v - 1, w, bottom=1, color=c if v >= 1 else cl)
                    seen.append(v)
            x += 1
        gw = fv.get("geomean")
        gg = gmean([r.get("gpu_speedup") for r in rs])
        for v, style, color in ((gw, "--", "black"), (gg, ":", "#333")):
            if v:
                ax.hlines(
                    v, start - 0.5, x - 0.5, colors=color, linestyles=style, lw=2.4
                )
        if gw:
            ax.text(
                x - 0.5,
                gw * 1.04,
                f"{gw:.2f}x",
                ha="right",
                va="bottom",
                fontsize=15,
                fontweight="bold",
            )
        spans.append(
            (
                start,
                x - 1,
                fam,
                f"{fv['n']} graphs: {fx(gw)} ({fx(gg)}), {fv['wins']} faster",
            )
        )
        x += 1.6
    ax.set_xticks([])
    ax.set_xlim(-1, x - 1.6 + 0.5)
    log_yaxis(ax, min(seen), max(seen), "stock", room=1.35)
    ax.axhline(1.0, color="black", lw=1.8)
    group_labels(ax, spans, first=-0.03)
    ax.legend(
        handles=[
            Patch(color=LAT_C, label="wall time per call"),
            Patch(color=GPU_C, label="GPU time per call"),
            Patch(color=LOSS_C, label="red: Helion slower"),
            Line2D(
                [], [], color="black", ls="--", lw=2.4, label="family geomean (wall)"
            ),
            Line2D([], [], color="#333", ls=":", lw=2.4, label="family geomean (GPU)"),
        ],
        loc="upper right",
        ncol=2,
    )
    ax.set_ylabel("speedup over stock torch.compile (x, log scale)")
    ax.set_title(
        f"Helion as torch.compile's backend vs stock Inductor on {chip}: "
        f"{len(graphs)} memory-bound graphs (stock = 1x), by family"
    )
    fig.subplots_adjust(left=0.07, right=0.99, top=0.93, bottom=0.14)
    path = out / "plot3_inductor.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path.name


# Track 4's panels, and the measurements of each model in the order Plot 4
# draws them (prefill of 512 and 2048 prompt tokens; decode of 128 tokens
# from a short context and at a depth of 4096 cached tokens).
T4_PANELS = (
    ("gguf", "GGUF checkpoints", "llama.cpp"),
    ("mlx4", "MLX 4-bit checkpoints", "mlx-lm"),
)
# How the TL;DR names each panel's checkpoints.
T4_SHORT = {"GGUF checkpoints": "GGUF", "MLX 4-bit checkpoints": "MLX 4-bit"}
T4_LABELS = ("pp512", "pp2048", "tg128", "tg128@4096")


def t4_rows(t4: dict[str, Any] | None) -> list[dict[str, Any]]:
    rows = ((t4 or {}).get("numbers") or {}).get("rows") or []
    return [r for r in rows if isinstance(r, dict)]


def t4_ok(r: dict[str, Any]) -> bool:
    v = r.get("speedup")
    return r.get("status") == "ok" and isinstance(v, (int, float)) and v > 0


def t4_summary(
    t4: dict[str, Any] | None,
) -> list[tuple[str, str, float | None, float | None, int]]:
    """Per panel: (checkpoints, engine, Helion's prefill and decode geomeans
    over models and measurements, models)."""
    out = []
    rows = [r for r in t4_rows(t4) if r.get("system") == "helion" and t4_ok(r)]
    for key, title, base in T4_PANELS:
        pr = [r for r in rows if r.get("panel") == key]
        if pr:
            out.append(
                (
                    title,
                    base,
                    gmean(
                        [float(r["speedup"]) for r in pr if r.get("phase") == "prefill"]
                    ),
                    gmean(
                        [float(r["speedup"]) for r in pr if r.get("phase") == "decode"]
                    ),
                    len({r.get("model") for r in pr}),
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


# How a decode tick names each side's mode: Transformers + Helion's, then
# the engine's.
MODE_SHORT = {"synced": "sync", "own loop": "own"}


def num(v: object) -> TypeGuard[float]:
    """A JSON number (not a bool)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def t4_check_entries(t4: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    checks = ((t4 or {}).get("numbers") or {}).get("checks") or {}
    return {str(k): c for k, c in checks.items() if isinstance(c, dict)}


def t4_present(t4: dict[str, Any] | None) -> bool:
    """Whether Track 4's summary holds anything: timing rows or checks."""
    return bool(t4_rows(t4) or t4_check_entries(t4))


def helion_modes(rows: list[dict[str, Any]]) -> bool:
    """Whether a Helion row names its decode modes (the ticks show them)."""
    return any(r.get("system") == "helion" and mode_line(r) for r in rows)


def t4_drawn(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The rows of the panels Plot 4 draws: those with a passing row."""
    drawn = {r.get("panel") for r in rows if t4_ok(r)}
    return [r for r in rows if r.get("panel") in drawn]


def mode_line(r: dict[str, Any] | None) -> str | None:
    """'own / sync': the modes a decode row's two sides' numbers used."""
    if r is None or not (r.get("system_mode") or r.get("baseline_mode")):
        return None
    return " / ".join(
        MODE_SHORT.get(str(m), str(m)) if m else "?"
        for m in (r.get("system_mode"), r.get("baseline_mode"))
    )


def t4_find(
    rows: list[dict[str, Any]], model: str, label: str, system: str
) -> dict[str, Any] | None:
    """The row for one model, measurement and system, if the summary has it."""
    return next(
        (
            r
            for r in rows
            if str(r.get("model")) == model
            and str(r.get("label")) == label
            and r.get("system") == system
        ),
        None,
    )


def plot_transformers(t4: dict[str, Any] | None, out: Path, chip: str) -> str | None:
    """Plot 4: Transformers + Helion against llama.cpp (GGUF checkpoints)
    and mlx-lm (MLX 4-bit checkpoints), one panel each, per model and
    measurement; decode ticks name each side's mode; stock Transformers,
    when measured, as a light reference bar."""
    rows = t4_rows(t4)
    panels = [
        (title, base, [r for r in rows if r.get("panel") == key])
        for key, title, base in T4_PANELS
    ]
    panels = [p for p in panels if any(t4_ok(r) for r in p[2])]
    if not panels:
        return None
    width = max(
        16.0,
        3.0
        + max(
            1.3 * len({(r.get("model"), r.get("label")) for r in prs})
            + 0.8 * len({r.get("model") for r in prs})
            for _, _, prs in panels
        ),
    )
    fig, axes = plt.subplots(
        len(panels), 1, figsize=(width, 8.5 * len(panels) + 1.5), squeeze=False
    )
    for ax, (title, base, prs) in zip(axes[:, 0], panels, strict=True):
        models = list(dict.fromkeys(str(r.get("model")) for r in prs))
        found = {str(r.get("label")) for r in prs}
        labels = [lab for lab in T4_LABELS if lab in found] + sorted(
            found - set(T4_LABELS)
        )
        stock = any(r.get("system") == "stock" and t4_ok(r) for r in prs)
        w = 0.38 if stock else 0.6
        x = 0.0
        ticks: list[float] = []
        ticklabels: list[str] = []
        spans: list[tuple[float, float, str, str]] = []
        seen = [1.0]

        for model in models:
            start = x
            for lab in labels:
                if (
                    t4_find(prs, model, lab, "helion") is None
                    and t4_find(prs, model, lab, "stock") is None
                ):
                    continue
                for system, dx in (
                    ("helion", -w / 2 if stock else 0.0),
                    ("stock", w / 2),
                ):
                    if system == "stock" and not stock:
                        continue
                    r = t4_find(prs, model, lab, system)
                    if r is None:
                        continue
                    if not t4_ok(r):
                        ax.text(
                            x + dx,
                            1.02,
                            str(r.get("status") or "no result"),
                            rotation=90,
                            ha="center",
                            va="bottom",
                            fontsize=12,
                            style="italic",
                        )
                        continue
                    v = float(r["speedup"])
                    color = (
                        SYSTEM_C["stock"]
                        if system == "stock"
                        else (SYSTEM_C["helion"] if v >= 1 else LOSS_C)
                    )
                    rng = r.get("speedup_range")
                    spread = (
                        (float(rng[0]), float(rng[1]))
                        if isinstance(rng, list) and len(rng) == 2
                        else None
                    )
                    bar_from_one(
                        ax, x + dx, v, w, color, system == "helion", False, spread
                    )
                    seen += [v, *(spread or ())]
                modes = mode_line(t4_find(prs, model, lab, "helion"))
                ticks.append(x)
                ticklabels.append(f"{lab}\n{modes}" if modes else lab)
                x += 1
            spans.append((start, x - 1, model, ""))
            x += 0.8
        ax.set_xticks(ticks)
        ax.set_xticklabels(ticklabels, fontsize=13)
        ax.set_xlim(-0.7, x - 0.8 + 0.2)
        log_yaxis(ax, min(seen), max(seen), base, room=1.8)
        ax.axhline(1.0, color="black", lw=1.8)
        group_labels(ax, spans, first=-0.13)
        ax.set_ylabel(f"speedup over {base} (x, log scale)")
        ax.set_title(f"{title}: Transformers + Helion vs {base}")
    handles = [Patch(color=SYSTEM_C["helion"], label="Transformers + Helion")]
    if any(r.get("system") == "stock" and t4_ok(r) for r in rows):
        handles.append(Patch(color=SYSTEM_C["stock"], label="stock Transformers"))
    handles += [
        Patch(color=LOSS_C, label="red: Helion slower"),
        Line2D([], [], color="black", lw=1.6, label="range over rounds"),
    ]
    height = 8.5 * len(panels) + 2.5
    fig.set_size_inches(width, height)
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        bbox_to_anchor=(0.5, 1 - 1.15 / height),
    )
    fig.suptitle(
        f"Transformers + Helion on {chip}: prefill (pp: prompt tokens) and decode "
        "(tg: generated tokens, @: cached depth)"
        + (
            "\ndecode modes, Transformers + Helion / engine: sync = synced per "
            "step, own = its own generation loop"
            if helion_modes(t4_drawn(rows))
            else ""
        ),
        fontsize=19,
        y=1 - 0.15 / height,
        va="top",
    )
    fig.subplots_adjust(
        left=2.3 / width,
        right=1 - 0.3 / width,
        top=1 - 2.4 / height,
        bottom=1.6 / height,
        hspace=0.5,
    )
    path = out / "plot4_transformers.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path.name


def t4_checks(t4: dict[str, Any] | None) -> list[list[str]]:
    """Track 4's correctness against a dense fp32 reference, one row per
    checkpoint: the engine, Helion's and the engine's KL (mean / max) and
    top-1 agreement with dense fp32, Helion's top-1 agreement with the
    engine, and whether the generated tokens were identical."""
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
            f"{mean:.4f} / {top:.4f}, " if num(mean) and num(top) else "– / –, "
        ) + (f"{top1:.1%}" if num(top1) else "–")

    out = []
    for name, c in t4_check_entries(t4).items():
        model = str(c.get("model") or name)
        top1 = c.get("helion_vs_reference_top1")
        same = c.get("tokens_identical")
        out.append(
            [
                model,
                engine.get(str(c.get("panel") or panel_of.get(model)), "engine"),
                kl(c.get("helion_vs_dense")),
                kl(c.get("reference_vs_dense")),
                f"{top1:.1%}" if num(top1) else "–",
                {True: "yes", False: "no"}[same] if isinstance(same, bool) else "–",
            ]
        )
    return out


def t4_closer(t4: dict[str, Any] | None) -> tuple[int, int]:
    """Checkpoints where Helion's mean KL to dense fp32 is at most the
    engine's, and checkpoints with both."""
    pairs = [
        (
            (c.get("helion_vs_dense") or {}).get("kl_mean"),
            (c.get("reference_vs_dense") or {}).get("kl_mean"),
        )
        for c in t4_check_entries(t4).values()
    ]
    pairs = [(h, e) for h, e in pairs if num(h) and num(e)]
    return sum(h <= e for h, e in pairs), len(pairs)


def t4_modes(t4: dict[str, Any] | None) -> list[list[str]]:
    """Decode in both modes, from the Helion rows' medians: per checkpoint
    and measurement, each side's tokens/s synced per step and in its own
    generation loop, and the modes the headline took."""
    out = []
    for r in t4_rows(t4):
        modes = r.get("modes")
        if r.get("system") != "helion" or not isinstance(modes, dict):
            continue
        cells = []
        for side in ("helion", "baseline"):
            m = modes.get(side) or {}
            cells += [
                f"{m[k]:.1f}" if num(m.get(k)) else "–" for k in ("synced", "own loop")
            ]
        out.append(
            [
                str(r.get("model")),
                str(r.get("label")),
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
    fig, ax = plt.subplots(figsize=(14, 7.5))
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
                lw=3 if metric == LAT else 2.5,
                ms=size,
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
        ax.set_xticklabels([f"{m}\n{ks[m][:16]}" for m in ticks], fontsize=13)
        ax.set_xlabel(f"rows M (K={kn[0]}, N={kn[1]}); below each: MLX's kernel")
    else:
        ax.set_xticklabels([str(m) for m in ticks])
        ax.set_xlabel("rows M; MLX's kernels per (K, N) in the table below")
    ax.axhline(1.0, color="black", lw=1.2)
    ax.set_ylim(min([*values, 1.0]) * 0.92, max([*values, 1.0]) * 1.08)
    ax.set_ylabel("speedup over mx.quantized_matmul (x)")
    ax.set_title("int4_gemm at fixed (K, N): Helion vs MLX across row counts")
    ax.legend(
        handles=[*ax.get_legend_handles_labels()[0], LEGEND[2]], loc="lower right"
    )
    fig.tight_layout()
    path = out / "int4_fixed_kn_sweep.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path.name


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
    for name in ("t1_cells.csv", "t2_cells.csv"):
        main = {r["cell"]: r for r in load_csv(main_dir / name)}
        for r in load_csv(s2 / name):
            m = main.get(r["cell"])
            if not m or r.get("status") != "ok" or m.get("status") != "ok":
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
        return "No cell finished in both sessions."
    rows.sort(key=lambda x: -max(abs(x[3]), abs(x[6])))

    med = statistics.median
    head = (
        f"{len(rows)} cells timed in both sessions. Speedup over MLX, session 2 "
        f"against session 1: median |change| {100 * med(devs_w):.1f}% by latency and "
        f"{100 * med(devs_g):.1f}% by GPU time; largest {100 * max(devs_w):.1f}% and "
        f"{100 * max(devs_g):.1f}%; {sum(1 for d in devs_w if d > 0.05)} cells move "
        f"more than 5% by latency, {sum(1 for d in devs_g if d > 0.05)} by GPU time."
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


def baseline_stats(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per baseline and metric: (geomean, shapes at 1.00x or more, shapes
    timed); and the shapes without a latency for it, by reason."""
    out = []
    for name, label in BASELINES:
        st: dict[str, Any] = {"name": name, "label": label}
        for metric in METRICS:
            vals = [x for x in (cell_ratio(r, name, metric) for r in rows) if x]
            st[metric] = (gmean(vals), sum(x >= 1 for x in vals), len(vals))
        why: dict[str, int] = {}
        kernels: set[str] = set()
        for r in rows:
            if cell_ratio(r, name, LAT) is None:
                reason = str(r.get(f"{name}_status") or "no timing")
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
                    st["label"],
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
            "one, composed ops otherwise, llama.cpp's kernels for Q6_K."
        )
    ]
    legacy = red["suite"].get(f"legacy_{LAT}") or {}
    if legacy.get("rope_baseline") == "mx.fast.rope" and legacy.get("geomean"):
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
    per: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        per.setdefault(r["kernel"], []).append(r)
    body = []
    for k in sorted(per):
        cells = [k, str(len(per[k]))]
        for name, _ in BASELINES:
            lat = gmean([cell_ratio(r, name, LAT) for r in per[k]])
            gpu = gmean([cell_ratio(r, name, GPU) for r in per[k]])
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


def header_lines(
    pins: dict[str, Any], chip: str, t4: dict[str, Any] | None
) -> list[str]:
    """The title, two sentences on what was measured, and how to read a
    number."""
    commit = measured_commit(pins)
    short = machine_short(pins["machine"])
    where = f"a {short}" if short else "an unrecorded machine"
    at = ""
    if commit:
        at = f", at Helion commit {commit[:9]}"
        t4c = (t4 or {}).get("helion_commit")
        if isinstance(t4c, str) and t4c and not t4c.startswith(commit[:9]):
            at += f" (Plot 4 at {t4c[:9]})"
    return [
        f"# Helion on Metal on the {chip} (blog benchmarks)",
        "",
        (
            f"Measured on {where}{at}. "
            + (
                "One command takes the numbers of Plots 1-3: `python "
                "benchmarks/run_metal_campaign.py run OUT`; Plot 4 comes from Track "
                "4's summary (Appendix: Reproduction)."
                if t4_present(t4)
                else "One command takes every number here: `python "
                "benchmarks/run_metal_campaign.py run OUT` (Appendix: Reproduction)."
            )
        ),
        "",
        (
            "How to read a number: it is a speedup, the baseline's time divided by "
            "the system's, so above 1.00x is faster than the plot's baseline (named "
            "on each plot). Latency per call is the headline (from the Python call "
            "until the GPU finishes that call's work; Plot 3: wall time per call; "
            "Plot 4: time per prompt or generated token), with GPU time per call in "
            "parentheses where it was measured. Plot 1 gives each system its own "
            "color; Plots 2 and 3 draw the headline dark and GPU time light; red "
            "marks Helion slower than the baseline."
        ),
        "",
    ]


def tldr_lines(
    op_suite: dict[str, dict[str, Any]],
    groups: list[dict[str, Any]],
    t3: dict[str, Any] | None,
    t4: dict[str, Any] | None,
) -> list[str]:
    """Four bullets, one per plot, latency first and GPU time in
    parentheses."""
    out = []
    h = op_suite.get("helion")
    if h:
        others = ", ".join(
            f"{SYSTEM_NAME[s]} {fx(v['geomean'])} ({fx(v['gpu'])})"
            for s, v in op_suite.items()
            if s != "helion"
        )
        out.append(
            f"**Operators** (Plot 1): against MLX, Helion **{fx(h['geomean'])}** "
            f"({fx(h['gpu'])}) over {plural(h['n'], 'shape')}, {h['wins']} of them "
            f"faster" + (f"; {others}" if others else "") + "."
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
                f"against {base} on {T4_SHORT[title]} checkpoints, "
                + phases(p, d, "**")
                for title, base, p, d, _ in t4s
            )
            + " (geomean over models and measurements)."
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


def mlx_meaning(ops: list[dict[str, Any]]) -> str:
    """Plot 1's caption on what MLX is, from the baselines its rows took."""
    took = {o["baseline"] for o in ops}
    parts = ["its hand-written kernel where it has one"]
    if "llama.cpp" in took:
        parts.append("llama.cpp's kernels for Q6_K")
    if "mx.fast.rope" in took:
        parts.append("mx.fast.rope for RoPE")
    if "MLX composed ops" in took:
        parts.append("its composed ops for RoPE (no mx.fast.rope timing from Track 2)")
    if "mx.compile" in took:
        parts.append("its composed ops under mx.compile for the fused chains")
    listed = parts[0] if len(parts) == 1 else ", ".join(parts[:-1])
    if len(parts) > 1:
        listed += (", and " if len(parts) > 2 else " and ") + parts[-1]
    return (
        f"MLX is {listed} (bracketed on the chart); the GPU-time chart is in the "
        "Appendix."
    )


def plots_section(
    charts: dict[str, str | None],
    ops: list[dict[str, Any]],
    op_suite: dict[str, dict[str, Any]],
    groups: list[dict[str, Any]],
    t3: dict[str, Any] | None,
    graphs: list[dict[str, Any]],
    t4: dict[str, Any] | None,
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
        L += [
            table(
                [
                    "system",
                    "latency geomean vs MLX",
                    "shapes faster than MLX",
                    "GPU-time geomean vs MLX",
                ],
                [
                    [
                        SYSTEM_NAME[s],
                        fx(v["geomean"]),
                        f"{v['wins']}/{v['n']}",
                        fx(v["gpu"]),
                    ]
                    for s, v in op_suite.items()
                ],
            ),
            "",
        ]
        per = sorted(
            (
                (o["kernel"], gmean(o["values"]["helion"]))
                for o in ops
                if o["values"].get("helion")
            ),
            key=lambda kv: -(kv[1] or 0),
        )
        below = [f"{k} {fx(v)}" for k, v in per if v is not None and v < 1]
        # Missing bars by reason and operators: which systems, and why.
        gaps: dict[tuple[str, str], list[str]] = {}
        for o in ops:
            for system, reason in o["why"].items():
                gaps.setdefault((reason, o["kernel"]), []).append(SYSTEM_NAME[system])
        bullets(
            [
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
                mlx_meaning([o for o in ops if o["values"].get("helion")]),
            ]
        )
    else:
        L += ["No operator-suite records in this run.", ""]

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

    L += ["## Plot 4. Transformers + Helion vs llama.cpp and mlx-lm", ""]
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
        stock = any(r.get("system") == "stock" and t4_ok(r) for r in rows)
        absent = str((t4 or {}).get("stock_absent") or "").rstrip(".")
        bullets(
            [
                "; ".join(
                    f"{title} against {base} ({plural(m, 'model')}): {phases(p, d)}"
                    for title, base, p, d, m in t4s
                )
                + " (geomean over models and measurements)."
                if t4s
                else "No Transformers + Helion row passed its checks.",
                (
                    "Each bar is the median over interleaved rounds (the line: their "
                    "range), gated on top-1 agreement with the engine's output"
                    + (f"; failed: {'; '.join(failed)}" if failed else "")
                    + "."
                    + (f" {rule}" if rule else "")
                    + (
                        " Decode ticks name each side's mode, Transformers + Helion's "
                        "then the engine's (sync: synced per step; own: its own "
                        "generation loop)."
                        if charts.get("plot4") and helion_modes(t4_drawn(rows))
                        else ""
                    )
                ),
                (
                    "Light bars: stock Transformers on the same checkpoints."
                    if stock
                    else "No stock Transformers bar: its rows failed (listed above)."
                    if any(r.get("system") == "stock" for r in rows)
                    else f"No stock Transformers bar: {absent}."
                    if absent
                    else "Stock Transformers was not measured."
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
        L += [
            (
                "Correctness against a dense fp32 reference (KL divergence of "
                "the next-token distributions, mean / max, and top-1 agreement):"
            ),
            "",
            table(
                [
                    "checkpoint",
                    "engine",
                    "Helion vs dense fp32",
                    "engine vs dense fp32",
                    "Helion vs engine, top-1",
                    "same tokens",
                ],
                checks,
            ),
            "",
            (
                f"Helion's mean KL to dense fp32 is at most the engine's on "
                f"{closer} of {plural(both, 'checkpoint')}."
            ),
            "",
        ]
    return L


def figure_tables(
    red: dict[str, Any],
    charts: dict[str, str | None],
    cv: dict[str, tuple[str, str]],
) -> list[str]:
    """The appendix's tables of the draft's Figures 3-5, raw times included,
    with Figure 3's chart."""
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
        few = say(cv, "int4_gemm at 1-4 rows", "int4_gemm at M=16 (MLX cutover)")
        big = say(cv, "int4_gemm at M=64 and 16K-65K prefill")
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
                    f"int4_gemm at 1-4 rows: {few[0][0]} ({few[0][1]}); at M=16, where "
                    f"MLX switches kernels: {few[1][0]} ({few[1][1]})"
                )
                if few
                else None,
                (
                    f"int4_gemm at M=64 and 16K-65K-row prefill: {big[0][0]} ({big[0][1]})"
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
                return "llama.cpp Q6_K kernels"
            if k in HANDWRITTEN:
                return "MLX hand-written kernel"
            if k in CHAINS or k == "rope":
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


def machine_table(pins: dict[str, Any], roof: dict[str, Any] | None) -> str:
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
            ["llama.cpp Q6_K", v["llama_cpp_q6k"]],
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
        "  # pass for cells without enough clean blocks; the copy roofline; then:",
        "python benchmarks/run_metal_campaign.py report OUT   # reduce + report again",
        "```",
        "",
    ]
    if t4_present(t4):
        details = bool((t4 or {}).get("markdown"))
        L += [
            (
                "Plot 4 is drawn from Track 4's summary"
                + (
                    " (its commit, pins and method are in Transformers + Helion "
                    "details)"
                    if details
                    else ""
                )
                + ", which the report takes directly, with the run's other inputs:"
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
    measured, gen = measured_commit(pins), generator_commit()
    if measured and gen and (gen[1] or not gen[0].startswith(measured)):
        L += [
            (
                f"The numbers were measured at Helion commit {measured}; this report "
                f"was generated from those records by commit {gen[0]}"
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
    lines += tldr_lines(data["op_suite"], data["groups"], t3, t4)
    lines += plots_section(
        charts,
        data["ops"],
        data["op_suite"],
        data["groups"],
        t3,
        data["graphs"],
        t4,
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
    A(machine_table(pins, red.get("roof")))
    A("")
    if charts.get("plot1_gpu"):
        A("### Plot 1 by GPU time")
        A("")
        A(f"![Plot 1 by GPU time]({charts['plot1_gpu']})")
        A("")
    lines += figure_tables(red, charts, cv)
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
            + " The last column names the mode each side's headline took:"
        )
        A("")
        A(
            table(
                [
                    "checkpoint",
                    "measurement",
                    "Helion synced",
                    "Helion own loop",
                    "engine synced",
                    "engine own loop",
                    "headline modes (Helion / engine)",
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
    ops = operator_rows(args.reduced, LAT)
    ops_gpu = operator_rows(args.reduced, GPU)
    data = {
        "ops": ops,
        "op_suite": operator_suite(ops, ops_gpu),
        "groups": fragment_groups(args.reduced),
        "graphs": inductor_graphs(t3, args.t3.parent / "t3_graphs.csv" if t3 else None),
    }
    charts = {
        "plot1": plot_operators(ops, args.out, chip, LAT, "plot1_operators.png"),
        "plot1_gpu": plot_operators(
            ops_gpu, args.out, chip, GPU, "plot1_operators_gpu.png"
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
