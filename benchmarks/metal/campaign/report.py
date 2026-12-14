"""Charts and report.md from reduce's output (and Track 3's summary).

usage: python -m benchmarks.metal.campaign.report REDUCED_DIR [--t3 JSON]
           [--pins JSON] [--findings MD] [--session2 DIR] [--archive-url URL]
           --out DIR

report.md leads with what the blog uses: a title and two sentences (what was
measured, how to read a number), a TL;DR of at most five bullets, the blog's
Figures 3-5 with the numbers it cites and the TorchInductor result, the
draft's numbers beside the new ones, one table of Helion against every
baseline, and the findings ("What changed since the draft", from
``--findings``; default REDUCED_DIR/findings.md when it exists).  An appendix
holds the rest: the metric definitions, the method notes (report_notes.md
beside this module), the machine, the per-figure and per-operator tables with
raw times, Track 3's details and charts, statuses and failures, and how to
reproduce the run.

The headline metric is latency per call (call to completion: from the host
call to the GPU's end of the call's last command buffer, so Python, launch
and GPU time together); GPU time per call (the span of the call's command
buffers) stands beside it, in parentheses in the text, to separate kernel
quality from launch cost; the suite aggregates add synchronized wall time.
Every chart is a speedup (> 1: Helion faster) against one baseline per panel:
dark bars latency, light bars GPU time, red where Helion is slower.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
from typing import TYPE_CHECKING
from typing import Any

import matplotlib  # pyrefly: ignore[missing-import]

matplotlib.use("Agg")

import operator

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
SHOW = {"helion": "Helion", "mlx": "MLX", "mlx_compile": "mx.compile"}


def log_axis(ax: Axes, lo: float, hi: float) -> None:
    ax.set_xscale("log")
    # 1x, the baseline, is always on the axis.
    ticks = sorted({1, *(t for t in LOG_TICKS if lo * 0.8 <= t <= hi * 1.25)})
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


def hbar(
    ax: Axes,
    rows: list[dict[str, Any]],
    title: str,
    baseline_label: str,
    legend: bool = True,
) -> None:
    rows = sorted(rows, key=lambda r: r["lat"]["geomean"] or 0)
    ys = list(range(len(rows)))
    h = 0.38
    for y, r in zip(ys, rows, strict=True):
        w, g = r["lat"], r["gpu"]
        if w["geomean"]:
            c = LAT_C if w["geomean"] >= 1 else LOSS_C
            ax.barh(y + h / 2, w["geomean"], h, color=c)
            ax.plot([w["min"], w["max"]], [y + h / 2] * 2, color="black", lw=1.5)
            ax.text(
                max(w["max"], w["geomean"]) * 1.03,
                y + h / 2,
                f"{w['geomean']:.2f}x",
                va="center",
                fontsize=15,
                fontweight="bold",
            )
        if g and g.get("geomean"):
            c = GPU_C if g["geomean"] >= 1 else LOSS_L
            ax.barh(y - h / 2, g["geomean"], h, color=c)
            ax.plot([g["min"], g["max"]], [y - h / 2] * 2, color="#666", lw=1.2)
            ax.text(
                max(g["max"], g["geomean"]) * 1.03,
                y - h / 2,
                f"{g['geomean']:.2f}x",
                va="center",
                fontsize=14,
                color=GPU_TEXT,
            )
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r['label']} ({r['lat']['n']})" for r in rows])
    ax.axvline(1.0, color="black", lw=1.2)
    lo = min(min(r["lat"]["min"], (r["gpu"] or r["lat"])["min"]) for r in rows)
    hi = max(max(r["lat"]["max"], (r["gpu"] or r["lat"])["max"]) for r in rows)
    log_axis(ax, lo, hi)
    if legend:
        ax.legend(handles=LEGEND, loc="lower right")
    ax.set_xlabel(
        f"speedup over {baseline_label}\n"
        "(x, log scale; bar = geomean over shapes, line = min-max)"
    )
    ax.set_title(title)


def fig4_rows(red: dict[str, Any]) -> list[dict[str, Any]]:
    """Figure 4's rows: the operators with a hand-written baseline."""
    lt = {r["kernel"]: r for r in red["tables"].get(f"legacy_{LAT}", [])}
    gt = {r["kernel"]: r for r in red["tables"].get(f"legacy_{GPU}", [])}
    rows = []
    # RoPE is a hand-written row only against mx.fast.rope (Track 2's cells),
    # by both metrics; against Track 1's MLX arm it is composed ops, in the
    # operator table.
    fast = [t.get("rope", {}).get("baseline") == "mx.fast.rope" for t in (lt, gt)]
    rope = ["rope"] if all(fast) else []
    for k in [*HANDWRITTEN, *rope]:
        if k in lt and lt[k]["geomean"]:
            lab = k + (" vs mx.fast.rope" if k == "rope" else "")
            lab = lab if k != "q6k_matmul" else "q6k_matmul (llama.cpp)"
            rows.append({"kernel": k, "label": lab, "lat": lt[k], "gpu": gt.get(k)})
    return rows


def fig4(red: dict[str, Any], out: Path, chip: str) -> str | None:
    rows = fig4_rows(red)
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(16, 0.7 * len(rows) + 2.8))
    hbar(
        ax,
        rows,
        f"Helion vs hand-written Metal kernels on {chip}",
        "each operator's hand-written kernel\n"
        "(MLX's; llama.cpp's for Q6_K; mx.fast.rope for RoPE)",
    )
    fig.tight_layout()
    path = out / "fig4_handwritten_baselines.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path.name


# The model patterns that are attention (Figure 5's first caption line).
ATTENTION_PATTERNS = ("gptoss", "gemma3", "gemma2")
PATTERN_LABELS = {
    "gptoss": "gpt-oss sliding window (128 keys)",
    "gemma3": "Gemma 3 sliding window (1K keys)",
    "gemma2": "Gemma 2 softcapped attention",
    "conv": "Qwen3-Next short conv + SiLU",
    "gnn": "Nemotron-H gated RMSNorm",
    "gnq": "Qwen3-Next gated RMSNorm",
}


def agg(vals: list[float | None]) -> dict[str, Any] | None:
    xs = [v for v in vals if v]
    if not xs:
        return None
    return {
        "geomean": math.exp(sum(map(math.log, xs)) / len(xs)),
        "min": min(xs),
        "max": max(xs),
        "n": len(xs),
    }


def chain_agg(c: dict[str, Any] | None) -> dict[str, Any] | None:
    if not c:
        return None
    return {
        "geomean": c["geomean"],
        "min": c["min"][2],
        "max": c["max"][2],
        "n": c["n"],
    }


def fig5(
    red: dict[str, Any], out: Path, chip: str
) -> tuple[str | None, list[dict[str, Any]]]:
    rows = []
    pats = red["fig5"]["patterns"]
    for case, label in PATTERN_LABELS.items():
        cs = [p for p in pats if p["kernel"] == case and p["status"] == "ok"]
        w = agg([p.get(f"mlx_{LAT}") for p in cs])
        if not w:
            continue
        rows.append(
            {
                "label": label,
                "lat": w,
                "gpu": agg([p.get(f"mlx_{GPU}") for p in cs]),
                "group": "mlx-lm",
                "case": case,
            }
        )
    chains = [c for c in red["fig5"]["chains"] if "metric" in c]
    for k in ("gdn_fwd_h", "mamba2_chunk_scan", "jsd", "kl_div"):
        w = next((c for c in chains if c["kernel"] == k and c["metric"] == LAT), None)
        g = next((c for c in chains if c["kernel"] == k and c["metric"] == GPU), None)
        if w:
            rows.append(
                {
                    "label": k,
                    "lat": chain_agg(w),
                    "gpu": chain_agg(g),
                    "group": "mx.compile",
                }
            )
    if not rows:
        return None, rows
    # One baseline per panel: the patterns against mlx-lm's code, the chains
    # against MLX under mx.compile.
    panels = [
        (
            [r for r in rows if r["group"] == grp],
            title,
            baseline,
        )
        for grp, title, baseline in (
            ("mlx-lm", "Model patterns", "mlx-lm's code"),
            ("mx.compile", "Multi-op chains", "MLX under mx.compile"),
        )
    ]
    panels = [p for p in panels if p[0]]
    n = max(len(p[0]) for p in panels)
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(11.5 * len(panels), 0.95 * n + 3.6),
        squeeze=False,
        gridspec_kw={"width_ratios": [1.15] + [1] * (len(panels) - 1)},
    )
    for i, (ax, (prow, title, baseline)) in enumerate(
        zip(axes[0], panels, strict=True)
    ):
        hbar(ax, prow, f"{title} vs {baseline}", baseline, legend=i == 0)
    fig.suptitle(f"Where MLX lacks one fused kernel ({chip})", fontsize=22)
    fig.tight_layout()
    path = out / "fig5_fusion.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path.name, rows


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


def rope_phrase(baselines: dict[str, str | None]) -> str:
    """How the suite's RoPE baseline reads, given each metric's (by the
    metric's words: "latency", "GPU time", ...)."""
    name = {"mx.fast.rope": "mx.fast.rope", "mlx": "MLX's composed ops"}
    known = {m: b for m, b in baselines.items() if b is not None}
    if not known:
        return ""
    # One phrase only when every metric has RoPE against the same baseline.
    if len(known) == len(baselines) and len(set(known.values())) == 1:
        return f"; RoPE against {name[next(iter(known.values()))]}"
    return "; RoPE against " + ", ".join(f"{name[b]} by {m}" for m, b in known.items())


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


def suite_baseline(s: dict[str, Any]) -> str:
    """What the suite's MLX figure compares against, RoPE's baseline per
    metric included."""
    rope = rope_phrase(
        {
            "latency": (s.get(f"legacy_{LAT}") or {}).get("rope_baseline"),
            "GPU time": (s.get(f"legacy_{GPU}") or {}).get("rope_baseline"),
        }
    )
    return (
        "its hand-written kernels where it has one, composed ops otherwise, "
        f"llama.cpp's kernels for Q6_K{rope}"
    )


def wins(st: tuple[float | None, int, int]) -> str:
    return f"{st[1]}/{st[2]}"


def every_baseline_section(
    red: dict[str, Any], rows: list[dict[str, Any]], stats: list[dict[str, Any]]
) -> list[str]:
    """One compact table: Helion against each baseline of the operator suite."""
    if not rows:
        return []
    lines = [
        "## Helion against every baseline",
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
            f"The TL;DR's {fx(legacy['geomean'])} takes RoPE against mx.fast.rope "
            f"(Figure 4) instead of this arm's composed ops "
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


def short_range(vals: list[float]) -> str:
    return fx(vals[0]) if len(vals) == 1 else f"{min(vals):.2f}-{max(vals):.2f}x"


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


def header_lines(pins: dict[str, Any], chip: str) -> list[str]:
    """The title and two sentences: what was measured, how to read it."""
    commit = measured_commit(pins)
    short = machine_short(pins["machine"])
    where = f"a {short}" if short else "an unrecorded machine"
    at = f", at Helion commit {commit[:9]}" if commit else ""
    return [
        f"# Helion on Metal on the {chip} (blog benchmarks)",
        "",
        (
            f"Measured on {where}{at}, with one command: "
            "`python benchmarks/run_metal_campaign.py run OUT` (Appendix: "
            "Reproduction). Every number is a speedup, the baseline's time divided "
            "by Helion's (above 1.00x Helion is faster): dark bars, and the first "
            "number in the text, are latency per call, the headline (from the Python "
            "call until the GPU finishes that call's work; for TorchInductor, wall "
            "time per call over batched calls); light bars, and the number in "
            "parentheses, are GPU time per call; red marks Helion slower."
        ),
        "",
    ]


def tldr_lines(
    red: dict[str, Any],
    cv: dict[str, tuple[str, str]],
    fig5_rows: list[dict[str, Any]],
    t3: dict[str, Any] | None,
    stats: list[dict[str, Any]],
) -> list[str]:
    """At most five bullets: the headline numbers, latency first, GPU time
    in parentheses."""
    s = red["suite"]
    ll, lg = s.get(f"legacy_{LAT}") or {}, s.get(f"legacy_{GPU}") or {}
    cl, cg = s.get(f"compiled_chain_{LAT}") or {}, s.get(f"compiled_chain_{GPU}") or {}
    out = []
    if ll.get("geomean"):
        out.append(
            f"**Operator suite**: **{fx(ll['geomean'])}** ({fx(lg.get('geomean'))}) "
            f"over MLX across {plural(ll.get('shapes', 0), 'shape')} of "
            f"{plural(ll.get('operators', 0), 'operator')}, "
            f"{ll.get('at_or_above_1', 0)} of them at 1.00x or more "
            f"({suite_baseline(s)}); {fx(cl.get('geomean'))} "
            f"({fx(cg.get('geomean'))}) with MLX's composed-op operators under "
            "mx.compile."
        )
    best = say(cv, "multi-row decode attention, best case")
    one = say(cv, "decode, 1 row (1K / 8K / 32K keys)")
    if best:
        out.append(
            f"**Shape adaptivity** (Figure 3): decode attention with several query "
            f"rows up to **{best[0][0]}** ({best[0][1]})"
            + (
                f"; with one row {one[0][0]} ({one[0][1]}) at 1K / 8K / 32K keys"
                if one
                else ""
            )
            + "."
        )
    pats = [r for r in fig5_rows if r["group"] == "mlx-lm"]
    chains = [r for r in fig5_rows if r["group"] == "mx.compile"]
    parts = []
    if pats:
        lat = [r["lat"]["geomean"] for r in pats]
        gpu = [(r["gpu"] or {}).get("geomean") for r in pats]
        gpu = [g for g in gpu if g]
        top = max(pats, key=lambda r: r["lat"]["geomean"])
        parts.append(
            f"mlx-lm model patterns **{short_range(lat)}** "
            f"({short_range(gpu) if gpu else '–'}) against mlx-lm's code, "
            f"{fx(top['lat']['geomean'])} for {top['label']}"
        )
    if chains:
        lat = [r["lat"]["geomean"] for r in chains]
        gpu = [g for r in chains if (g := (r["gpu"] or {}).get("geomean"))]
        parts.append(
            f"multi-op chains **{short_range(lat)}** "
            f"({short_range(gpu) if gpu else '–'}) against MLX under mx.compile"
        )
    if parts:
        out.append(f"**Fusion** (Figure 5): {'; '.join(parts)}.")
    n = (t3 or {}).get("numbers") or {}
    if n.get("geomean"):
        out.append(
            f"**TorchInductor**: **{fx(n['geomean'])}** in wall time per call over "
            f"batched calls ({fx((n.get('gpu') or {}).get('geomean'))}) over stock "
            f"torch.compile on {n.get('graphs', 51)} memory-bound graphs, "
            f"{n.get('wins')} of {n.get('qualified')} faster."
        )
    torch_ = [st for st in stats if st["name"] in ("torch_eager", "torch_compile")]
    if torch_:
        out.append(
            "**Against PyTorch on the same shapes**: "
            + ", ".join(
                f"{st['label']} {fx(st[LAT][0])} ({fx(st[GPU][0])})" for st in torch_
            )
            + "."
        )
    return ["## TL;DR", "", *(f"- {b}" for b in out[:5]), ""]


def t3_family_rows(n: dict[str, Any], graphs_csv: Path | None) -> list[list[str]]:
    """Track 3 by graph family: graphs, speedup (GPU time), Helion faster.
    The families' GPU figures come from the summary's own t3_graphs.csv, and
    only when it holds the summary's qualified graphs."""
    graphs = [
        r
        for r in (load_csv(graphs_csv) if graphs_csv else [])
        if r.get("status") == "qualified"
    ]
    if len(graphs) != n.get("qualified"):
        graphs = []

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


def figures_section(
    red: dict[str, Any],
    charts: dict[str, str | None],
    cv: dict[str, tuple[str, str]],
    fig5_rows: list[dict[str, Any]],
    t3: dict[str, Any] | None,
    t3_graphs: Path | None,
) -> list[str]:
    """The draft's Figures 3-5, each with its numbers, and the TorchInductor
    result."""
    L = ["## The blog's figures", ""]

    def bullets(items: list[str | None]) -> None:
        L.extend(f"- {b}" for b in items if b)
        L.append("")

    if charts.get("fig3"):
        L += [
            "### Figure 3: shape adaptivity",
            "",
            f"![Figure 3]({charts['fig3']})",
            "",
        ]
        one = say(cv, "decode, 1 row (1K / 8K / 32K keys)")
        multi = say(
            cv,
            "decode at 32K, 4 rows",
            "decode at 32K, 16 rows",
            "decode at 32K: Helion latency, 4 rows",
            "decode at 32K: Helion latency, 16 rows",
            "decode at 32K: MLX latency, 4 rows",
            "decode at 32K: MLX latency, 16 rows",
        )
        few = say(cv, "int4_gemm at 1-4 rows", "int4_gemm at M=16 (MLX cutover)")
        big = say(cv, "int4_gemm at M=64 and 16K-65K prefill")
        bullets(
            [
                (
                    f"decode_attention, one query row at 1K / 8K / 32K cached keys: "
                    f"{one[0][0]} ({one[0][1]})"
                )
                if one
                else None,
                (
                    f"decode_attention at 32K keys, 4 and 16 rows: {multi[0][0]} and "
                    f"{multi[1][0]} ({multi[0][1]} and {multi[1][1]}); latency per "
                    f"call Helion {multi[2][0]} and {multi[3][0]}, MLX {multi[4][0]} "
                    f"and {multi[5][0]}"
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
            ]
        )
    if charts.get("fig4"):
        L += [
            "### Figure 4: hand-written baselines",
            "",
            f"![Figure 4]({charts['fig4']})",
            "",
        ]
        s = red["suite"]
        ll, lg = s.get(f"legacy_{LAT}") or {}, s.get(f"legacy_{GPU}") or {}
        shown = fig4_rows(red)

        def op(r: dict[str, Any]) -> str:
            name = r["kernel"]
            if name == "q6k_matmul":
                name = "q6k_matmul against llama.cpp"
            gpu = (r["gpu"] or {}).get("geomean")
            return f"{name} {fx(r['lat']['geomean'])} ({fx(gpu)})"

        def over_shapes(metric: str) -> float | None:
            # The geomean over the chart's shapes, from its rows' geomeans.
            rows = [r[metric] for r in shown if r[metric] and r[metric].get("geomean")]
            n = sum(r["n"] for r in rows)
            if not n:
                return None
            return math.exp(sum(r["n"] * math.log(r["geomean"]) for r in rows) / n)

        top = sorted(shown, key=lambda r: -r["lat"]["geomean"])[:3]
        below = [r for r in shown if r["lat"]["geomean"] < 1]
        shapes = plural(sum(r["lat"]["n"] for r in shown), "shape")
        gpu_shapes = sum((r["gpu"] or {}).get("n", 0) for r in shown)
        if gpu_shapes != sum(r["lat"]["n"] for r in shown):
            shapes += f" ({gpu_shapes} by GPU time)"
        bullets(
            [
                (
                    f"The {plural(len(shown), 'operator')} with a hand-written "
                    f"baseline: {fx(over_shapes('lat'))} ({fx(over_shapes('gpu'))}) "
                    f"over their {shapes}, "
                    f"{sum(r['lat']['at_or_above_1'] for r in shown)} at 1.00x or more"
                )
                if shown
                else None,
                f"Largest: {', '.join(op(r) for r in top)}" if top else None,
                (
                    f"Below 1.00x by latency: {', '.join(op(r) for r in below)}"
                    if below
                    else "No operator below 1.00x by latency"
                )
                if shown
                else None,
                (
                    f"The whole suite, composed-op operators included: "
                    f"{fx(ll['geomean'])} ({fx(lg.get('geomean'))}) against MLX "
                    f"({suite_baseline(s)})"
                )
                if ll.get("geomean")
                else None,
            ]
        )
    if charts.get("fig5"):
        L += [
            "### Figure 5: fusion and model patterns",
            "",
            f"![Figure 5]({charts['fig5']})",
            "",
        ]

        def row(r: dict[str, Any]) -> str:
            return (
                f"{r['label']} {fx(r['lat']['geomean'])} "
                f"({fx((r['gpu'] or {}).get('geomean'))})"
            )

        pats = [r for r in fig5_rows if r["group"] == "mlx-lm"]
        attn = [r for r in pats if r.get("case") in ATTENTION_PATTERNS]
        rest = [r for r in pats if r.get("case") not in ATTENTION_PATTERNS]
        chains = [r for r in fig5_rows if r["group"] == "mx.compile"]
        bullets(
            [
                (
                    "Attention patterns against mlx-lm's code: "
                    f"{', '.join(map(row, attn))}"
                )
                if attn
                else None,
                (
                    "Norm and convolution patterns against mlx-lm's code: "
                    f"{', '.join(map(row, rest))}"
                )
                if rest
                else None,
                (
                    "Multi-op chains against MLX under mx.compile: "
                    f"{', '.join(map(row, chains))}"
                )
                if chains
                else None,
                (
                    "Both arms of a model pattern run in MLX's runtime (Helion's "
                    "kernels exported through mx.fast.metal_kernel) and complete "
                    "through the same mx.eval"
                )
                if pats
                else None,
            ]
        )
    n = (t3 or {}).get("numbers") or {}
    if n.get("geomean"):
        L += [
            "### TorchInductor: memory-bound graphs",
            "",
            (
                f"Helion through helion.inductor against stock torch.compile, both "
                f"generating Metal kernels, on {n.get('graphs', 51)} memory-bound "
                f"graphs: **{fx(n['geomean'])}** geometric-mean speedup in wall time "
                f"per call ({fx((n.get('gpu') or {}).get('geomean'))} in GPU time), "
                f"{n.get('wins')} of {n.get('qualified')} graphs faster (charts and "
                "details: Appendix)."
            ),
            "",
            table(
                ["graph family", "graphs", "speedup: wall (GPU)", "Helion faster"],
                t3_family_rows(n, t3_graphs),
            ),
            "",
        ]
    return L


def figure_tables(red: dict[str, Any], charts: dict[str, str | None]) -> list[str]:
    """The appendix's per-figure tables, raw times included."""
    L: list[str] = []
    A = L.append
    s = red["suite"]
    if charts.get("fig3"):
        A("### Figure 3 per shape")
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

        A("### Figure 4: every operator against MLX")
        A("")
        A(
            f"All {len(lt)} operators against MLX (the suite's legacy mapping; "
            "Figure 4 shows the hand-written rows):"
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
    if charts.get("fig5"):
        A("### Figure 5: model patterns and chains per shape")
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


def reproduction_lines(pins: dict[str, Any], archive_url: str | None) -> list[str]:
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
    fig5_rows: list[dict[str, Any]],
    t3: dict[str, Any] | None,
    pins: dict[str, Any],
    findings: str | None,
    session2: Path | None,
    archive_url: str | None,
    t3_graphs: Path | None = None,
) -> None:
    """report.md: the blog's figures first, then the draft's numbers, every
    baseline in one table, the findings, and an appendix with everything
    else."""
    chip = pins["machine"].get("chip") or "Apple silicon"
    evaluated = claims.evaluate(red, t3)
    cv = claims.values(evaluated)
    rows = suite_cells(rdir)
    stats = baseline_stats(rows) if rows else []
    lines = header_lines(pins, chip)
    lines += tldr_lines(red, cv, fig5_rows, t3, stats)
    lines += figures_section(red, charts, cv, fig5_rows, t3, t3_graphs)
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
    lines += every_baseline_section(red, rows, stats)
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
    lines += figure_tables(red, charts)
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
    if session2 is not None:
        A("### Repeatability: second session")
        A("")
        A(repeatability(rdir, session2))
        A("")
    if red.get("previous"):
        triage_section(red, lines)
    lines += method_lines(red)
    lines += status_lines(red)
    lines += reproduction_lines(pins, archive_url)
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


def input_problem(findings: Path | None, session2: Path | None) -> str | None:
    """Why an explicitly named input cannot be used, if it cannot."""
    if findings is not None and not findings.is_file():
        return f"--findings {findings} is not a file"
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
    problem = input_problem(args.findings, args.session2)
    if problem:
        raise SystemExit(f"report: {problem}")
    args.out.mkdir(parents=True, exist_ok=True)
    red = json.loads((args.reduced / "reduced.json").read_text())
    pins = json.loads((args.pins or args.reduced / "pins.json").read_text())
    chip = pins["machine"].get("chip") or "Apple silicon"
    charts = {
        "fig3": fig3(red, args.out, chip),
        "fig4": fig4(red, args.out, chip),
        "int4_sweep": int4_sweep(red, args.out),
    }
    charts["fig5"], fig5_rows = fig5(red, args.out, chip)
    t3 = json.loads(args.t3.read_text()) if args.t3 and args.t3.exists() else None
    findings_path = args.findings or (args.reduced / "findings.md")
    findings = findings_path.read_text() if findings_path.exists() else None
    write_md(
        red,
        args.reduced,
        args.out,
        charts,
        fig5_rows,
        t3,
        pins,
        findings,
        args.session2,
        args.archive_url,
        args.t3.parent / "t3_graphs.csv" if t3 is not None else None,
    )
    print(json.dumps(charts))


if __name__ == "__main__":
    main()
