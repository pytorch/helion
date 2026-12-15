"""Charts and report.md from ``reduce``'s reduced.json and CSVs.

usage: python -m benchmarks.metal.campaign.report REDUCED_DIR [--t3 JSON]
           [--pins JSON] [--findings MD] [--session2 DIR] [--archive-url URL]
           --out DIR

The headline metric is latency per call (call to completion: from the host
call to the GPU's end of the call's last command buffer, so Python, launch
and GPU time together); GPU time per call (the span of the call's command
buffers) stands beside it, to separate kernel quality from launch cost; the
suite aggregates add synchronized wall time, with the runtimes' measured
wake-up times that make it lopsided.  Every chart is a speedup (> 1: Helion
faster) against one baseline per panel; solid bars are latency, the lighter
bars beside them GPU time.

The narrative "What changed since the draft" comes from ``--findings``
(default: REDUCED_DIR/findings.md when it exists), written from the numbers
after a run; the method notes come from report_notes.md beside this module.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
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
PLT = {
    "font.size": 15,
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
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
    ticks = [t for t in LOG_TICKS if lo * 0.8 <= t <= hi * 1.25] or [1]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(min(lo, 1) * 0.8, hi * 1.35)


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
                fontsize=11,
                rotation=90,
            )
        if g:
            ax.text(
                x + w / 2,
                g,
                f"{g:.2f}",
                ha="center",
                va="bottom",
                fontsize=11,
                rotation=90,
                color="#555",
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
        1, 2, figsize=(20, 7.5), gridspec_kw={"width_ratios": [9, 8]}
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
        axes[1].tick_params(axis="x", labelsize=11)
    axes[0].legend(handles=LEGEND, loc="upper left")
    fig.suptitle(f"Shape adaptivity on {chip}: Helion vs MLX, per shape", fontsize=20)
    fig.tight_layout()
    path = out / "fig3_shape_adaptivity.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path.name


def hbar(ax: Axes, rows: list[dict[str, Any]], title: str, baseline_label: str) -> None:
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
                fontsize=12,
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
                fontsize=11,
                color="#555",
            )
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r['label']} ({r['lat']['n']})" for r in rows])
    ax.axvline(1.0, color="black", lw=1.2)
    lo = min(min(r["lat"]["min"], (r["gpu"] or r["lat"])["min"]) for r in rows)
    hi = max(max(r["lat"]["max"], (r["gpu"] or r["lat"])["max"]) for r in rows)
    log_axis(ax, lo, hi)
    ax.legend(handles=LEGEND, loc="lower right")
    ax.set_xlabel(
        f"speedup over {baseline_label}\n"
        "(x, log scale; bar = geomean over shapes, line = min-max)"
    )
    ax.set_title(title)


def fig4(red: dict[str, Any], out: Path, chip: str) -> str | None:
    lt = {r["kernel"]: r for r in red["tables"].get(f"legacy_{LAT}", [])}
    gt = {r["kernel"]: r for r in red["tables"].get(f"legacy_{GPU}", [])}
    rows = []
    # RoPE is a hand-written row only against mx.fast.rope (Track 2's cells),
    # by both metrics; against Track 1's MLX arm it is composed ops, in the
    # operator table.
    fast = [t.get("rope", {}).get("baseline") == "mx.fast.rope" for t in (lt, gt)]
    rope = ["rope"] if all(fast) else []
    for k in [*HANDWRITTEN, *rope]:
        if k in lt:
            lab = k + (" vs mx.fast.rope" if k == "rope" else "")
            lab = lab if k != "q6k_matmul" else "q6k_matmul (llama.cpp)"
            rows.append({"label": lab, "lat": lt[k], "gpu": gt.get(k)})
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(15, 0.62 * len(rows) + 2.5))
    hbar(
        ax,
        rows,
        f"Helion vs hand-written Metal kernels on {chip}",
        "the hand-written kernel",
    )
    fig.tight_layout()
    path = out / "fig4_handwritten_baselines.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path.name


PATTERN_LABELS = {
    "gptoss": "Sliding-window attention, gpt-oss (128 keys)",
    "gemma3": "Sliding-window attention, Gemma 3 (1,024 keys)",
    "conv": "Short depthwise conv + SiLU, Qwen3-Next",
    "gnn": "Gated RMSNorm, Nemotron-H",
    "gnq": "Gated RMSNorm, Qwen3-Next",
    "gemma2": "Softcapped attention, Gemma 2",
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
            }
        )
    chains = [c for c in red["fig5"]["chains"] if "metric" in c]
    for k in ("gdn_fwd_h", "mamba2_chunk_scan", "jsd", "kl_div"):
        w = next((c for c in chains if c["kernel"] == k and c["metric"] == LAT), None)
        g = next((c for c in chains if c["kernel"] == k and c["metric"] == GPU), None)
        if w:
            rows.append(
                {
                    "label": f"{k} (vs mx.compile)",
                    "lat": chain_agg(w),
                    "gpu": chain_agg(g),
                    "group": "mx.compile",
                }
            )
    if not rows:
        return None, rows
    fig, ax = plt.subplots(figsize=(15, 0.62 * len(rows) + 2.5))
    hbar(
        ax,
        rows,
        f"Where MLX lacks one fused kernel ({chip})",
        "mlx-lm's code (patterns) or MLX under mx.compile (chains)",
    )
    fig.tight_layout()
    path = out / "fig5_fusion.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path.name, rows


def int4_sweep(red: dict[str, Any], out: Path) -> str | None:
    """Speedup over MLX across row counts, one pair of lines per (K, N)."""
    sw = [r for r in red["fig3"].get("int4_sweep") or [] if r.get(f"mlx_{LAT}")]
    if not sw:
        return None
    series: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for r in sorted(sw, key=lambda r: r["params"]["B"] * r["params"]["L"]):
        series.setdefault((r["params"]["K"], r["params"]["N"]), []).append(r)
    fig, ax = plt.subplots(figsize=(13, 6.5))
    every_m: set[int] = set()
    markers = "o^Dv<>"
    for j, ((k, n), rows) in enumerate(sorted(series.items())):
        tag = f" (K={k}, N={n})" if len(series) > 1 else ""
        mk = markers[j % len(markers)]
        ms = [r["params"]["B"] * r["params"]["L"] for r in rows]
        every_m.update(ms)
        lat = [r[f"mlx_{LAT}"] for r in rows]
        ax.plot(ms, lat, f"{mk}-", color=LAT_C, lw=2.5, ms=9, label=LONG[LAT] + tag)
        gpu = [
            (m, r[f"mlx_{GPU}"])
            for m, r in zip(ms, rows, strict=True)
            if r.get(f"mlx_{GPU}")
        ]
        if gpu:
            ax.plot(
                [m for m, _ in gpu],
                [v for _, v in gpu],
                f"{mk}--",
                color=GPU_C,
                lw=2,
                ms=8,
                label=LONG[GPU] + tag,
            )
        for m, r in zip(ms, rows, strict=True):
            kern = (
                (r.get("mlx_kernels") or "")
                .split(";")[0]
                .split("_float")[0]
                .split("_bfloat")[0]
            )
            ax.annotate(
                kern[:22],
                (m, r[f"mlx_{LAT}"]),
                textcoords="offset points",
                xytext=(0, 12),
                ha="center",
                fontsize=10,
                rotation=30,
            )
    ax.set_xscale("log", base=2)
    ticks = sorted(every_m)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(m) for m in ticks])
    ax.axhline(1.0, color="black", lw=1.2)
    if len(series) == 1:
        ((k, n),) = series
        ax.set_xlabel(f"rows M (K={k}, N={n}); label: MLX's kernel")
    else:
        ax.set_xlabel("rows M; label: MLX's kernel")
    ax.set_ylabel("speedup over mx.quantized_matmul (x)")
    ax.set_title("int4_gemm at fixed (K, N): Helion vs MLX across row counts")
    ax.legend()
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


def metrics_section(red: dict[str, Any]) -> list[str]:
    """The three metrics, defined once in plain words."""
    wake = wake_text(red)
    wake_sentence = (
        f" in this run {wake}." if wake else " the CSVs keep each provider's wake-up."
    )
    return [
        "## How to read the numbers",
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
    ("mlx", "MLX (llama.cpp's kernels for Q6_K)"),
    ("mlx_compile", "mx.compile"),
    ("torch_eager", "torch eager (MPS)"),
    ("torch_compile", "torch.compile (Inductor on MPS)"),
)


def baselines_section(rdir: Path) -> str | None:
    """Track 1's speedup over every baseline it times: suite aggregates and
    per-operator geomeans, by latency and by GPU time."""
    # The suite's shapes: supplementary cells (KERNEL:@...) stay out, as in
    # every other aggregate (the int4 sweep repeats two manifest shapes).
    rows = [
        r
        for r in load_csv(rdir / "t1_cells.csv")
        if r.get("status") == "ok" and str(r.get("supplementary")) != "True"
    ]
    if not rows:
        return None

    def ratio(r: dict[str, Any], name: str, metric: str) -> float | None:
        v = r.get(f"{name}_{metric}")
        return v if isinstance(v, float) and v > 0 else None

    out: list[str] = []
    suite = []
    for name, label in BASELINES:
        per_metric = {}
        for metric in METRICS:
            vals = [x for x in (ratio(r, name, metric) for r in rows) if x]
            per_metric[metric] = (
                fx(gmean(vals), 3),
                f"{sum(x >= 1 for x in vals)}/{len(vals)}",
                len(vals),
            )
        missing = [r for r in rows if ratio(r, name, LAT) is None]
        why: dict[str, int] = {}
        for r in missing:
            reason = str(r.get(f"{name}_status") or "no timing")
            why[reason] = why.get(reason, 0) + 1
        kernels = sorted({r["kernel"] for r in missing})
        excluded = (
            (
                f"{len(missing)} ({', '.join(f'{k}: {v}' for k, v in sorted(why.items()))}; "
                f"{', '.join(kernels)})"
            )
            if missing
            else "0"
        )
        suite.append(
            [label, str(per_metric[LAT][2])]
            + [x for metric in METRICS for x in per_metric[metric][:2]]
            + [excluded]
        )
    out.extend(
        [
            (
                "Track 1 times five providers in the same interleaved blocks. Helion's "
                "speedup over each (geometric mean over the suite's shapes), by each "
                "metric. A provider that fails a cell's "
                "correctness check is left out of that cell; the last column says where "
                "and why."
            ),
            "",
            table(
                [
                    "baseline",
                    "shapes",
                    "latency geomean",
                    "latency >= 1.00",
                    "GPU geomean",
                    "GPU >= 1.00",
                    "sync wall geomean",
                    "sync wall >= 1.00",
                    "shapes left out",
                ],
                suite,
            ),
            "",
        ]
    )
    per: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        per.setdefault(r["kernel"], []).append(r)
    for metric in (LAT, GPU):
        op_rows = [
            [k, str(len(per[k]))]
            + [
                fx(gmean([ratio(r, name, metric) for r in per[k]]))
                for name, _ in BASELINES
            ]
            for k in sorted(per)
        ]
        out.extend(
            [
                f"Per operator, {NAME[metric]} geomean over its shapes:",
                "",
                table(
                    ["operator", "shapes"] + [label for _, label in BASELINES], op_rows
                ),
                "",
            ]
        )
    return "\n".join(out).rstrip()


def machine_line(m: dict[str, Any]) -> str:
    parts = [m.get("chassis"), m.get("soc")]
    if m.get("ram_gb"):
        parts.append(f"{m['ram_gb']} GB")
    if m.get("macos"):
        parts.append(f"macOS {m['macos']}")
    if m.get("power"):
        parts.append(m["power"])
    return ", ".join(str(p) for p in parts if p)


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
) -> None:
    s = red["suite"]
    lines: list[str] = []
    A = lines.append
    m, v = pins["machine"], pins["pinned_versions"]
    chip = m.get("chip") or "Apple silicon"
    A(f"# Helion on Metal on the {chip} (blog benchmarks)")
    A("")
    lines.extend(metrics_section(red))
    A("## TL;DR")
    A("")
    ll, lg, lw = (s.get(f"legacy_{metric}", {}) for metric in (LAT, GPU, WALL))
    rope_text = rope_phrase(
        {
            "latency": ll.get("rope_baseline"),
            "GPU time": lg.get("rope_baseline"),
            "synchronized wall time": lw.get("rope_baseline"),
        }
    )
    A(
        f"- Operator suite ({plural(ll.get('operators', 0), 'operator')}, "
        f"{plural(ll.get('shapes', 0), 'shape')}, against MLX's hand-written kernels "
        f"and llama.cpp's Q6_K kernels{rope_text}): geometric-mean speedup "
        f"**{fx(ll.get('geomean'))}** by latency ({ll.get('at_or_above_1', 0)}/"
        f"{ll.get('shapes', 0)} shapes at 1.00x or more), **{fx(lg.get('geomean'))}** "
        f"by GPU time ({lg.get('at_or_above_1', 0)}/{lg.get('shapes', 0)}), "
        f"{fx(lw.get('geomean'))} by synchronized wall time."
    )
    cl, cg = (s.get(f"compiled_chain_{metric}", {}) for metric in (LAT, GPU))
    A(
        f"- Same suite with MLX's composed-op operators under mx.compile: "
        f"**{fx(cl.get('geomean'))}** by latency, **{fx(cg.get('geomean'))}** by GPU time."
    )
    dec = {
        (r["params"]["T"], r["params"]["L"]): r for r in red["fig3"]["decode_attention"]
    }
    d16, d4, d1 = dec.get((16, 32768)), dec.get((4, 32768)), dec.get((1, 32768))
    if d16 and d4 and d1:
        A(
            f"- decode_attention at 32K cached keys, latency per call (Helion / MLX): "
            f"1 row {fms(d1.get('helion_issue_ms'))} / {fms(d1.get('mlx_issue_ms'))} ms, "
            f"4 rows {fms(d4.get('helion_issue_ms'))} / {fms(d4.get('mlx_issue_ms'))} ms, "
            f"16 rows {fms(d16.get('helion_issue_ms'))} / {fms(d16.get('mlx_issue_ms'))} ms "
            f"(**{fx(d4.get(f'mlx_{LAT}'))}** and **{fx(d16.get(f'mlx_{LAT}'))}**; by GPU "
            f"time {fx(d4.get(f'mlx_{GPU}'))} and {fx(d16.get(f'mlx_{GPU}'))})."
        )
    if fig5_rows:
        pr = [r for r in fig5_rows if r["group"] == "mlx-lm"]
        cr = [r for r in fig5_rows if r["group"] == "mx.compile"]
        if pr:
            A(
                "- mlx-lm model patterns (Helion exported into MLX's runtime against "
                "mlx-lm's code), geomean over shapes by latency (GPU time): "
                + "; ".join(
                    f"{r['label']} **{fx(r['lat']['geomean'])}** "
                    f"({fx((r['gpu'] or {}).get('geomean'))})"
                    for r in pr
                )
                + "."
            )
        if cr:
            A(
                "- Multi-op chains against MLX under mx.compile, geomean by latency "
                "(GPU time): "
                + "; ".join(
                    f"{r['label'].split(' (')[0]} **{fx(r['lat']['geomean'])}** "
                    f"({fx((r['gpu'] or {}).get('geomean'))})"
                    for r in cr
                )
                + "."
            )
    if t3:
        A(f"- TorchInductor, 51 memory-bound graphs: {t3.get('headline', '')}")
    if red.get("roof"):
        A(
            f"- Measured DRAM copy roofline: **{red['roof']['GBps']:.1f} GB/s** "
            "(4 GiB read + 4 GiB write, uint4 copy)."
        )
    if findings:
        A("- What changed since the draft, and why: see the next sections.")
    A("")
    A("## Numbers to update in the draft")
    A("")
    A(
        "The draft's numbers are wall latency (the November harness: a back-to-back "
        "latency loop, MLX 0.32.4, torch nightly). The new ones are latency per call "
        "and GPU time per call, defined above."
    )
    A("")
    A(claims.table(red, t3))
    A("")
    if findings:
        A(findings.rstrip())
        A("")
    A((Path(__file__).parent / "report_notes.md").read_text().rstrip())
    A("")
    A("## Machine and software")
    A("")
    rt = pins.get("runtime_versions") or {}
    A(
        table(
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
                    v["python"]
                    + (f" (ran {rt['python']})" if rt.get("python") else ""),
                ],
                ["Autotuning", pins["autotuning"]["tracks_1_2"]],
            ],
        )
    )
    A("")
    if charts.get("fig3"):
        A("## Figure 3: shape adaptivity")
        A("")
        A(f"![Figure 3]({charts['fig3']})")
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
    if charts.get("fig4"):
        A("## Figure 4: hand-written baselines and the suite")
        A("")
        A(f"![Figure 4]({charts['fig4']})")
        A("")
        lt = {r["kernel"]: r for r in red["tables"][f"legacy_{LAT}"]}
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

        A(
            f"All {len(lt)} operators (the suite's legacy mapping; the chart shows the "
            "hand-written rows):"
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
        A("Suite aggregates (geometric mean over every shape), by each metric:")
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
        sl = red["slices"]
        rows = []
        for name in sl[LAT]:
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
        A("Named slices that were losses in the draft (speedup over MLX):")
        A("")
        A(table(["slice", "latency range", "GPU range", "per shape (latency)"], rows))
        A("")
    bl = baselines_section(rdir)
    if bl:
        A("## Every Track 1 baseline")
        A("")
        A(bl)
        A("")
    if charts.get("fig5"):
        A("## Figure 5: fusion and model patterns")
        A("")
        A(f"![Figure 5]({charts['fig5']})")
        A("")
        A(
            "The model patterns run both arms in MLX's runtime (Helion's kernels "
            "exported through mx.fast.metal_kernel), so both sides complete through "
            "the same mx.eval."
        )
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
    if t3:
        A("## TorchInductor: 51 memory-bound graphs")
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
        A("## Repeatability: second session")
        A("")
        A(repeatability(rdir, session2))
        A("")
    if red.get("previous"):
        triage_section(red, lines)
    A("## Method")
    A("")
    A(
        "Per cell: a tune phase, then a time phase that replays the tuned configs (a "
        "re-tune fails the cell); two sentinel-poisoned strict checks per provider; an "
        "untimed dispatch-count pass; a 5 s load streak; then paired palindromic blocks "
        "(rotated order, then reversed), each slot an untimed same-provider primer "
        "followed by timed synchronized calls. Blocks alternate between the two "
        "GPU-clock regimes until each has 3 clean blocks: hold (a background process "
        "keeps one SIMD group of one GPU core busy) and handoff (that process pauses "
        "around each timed call). A block counts only when the thermal state is nominal "
        "before and after it and no foreign process passes the CPU gates "
        f"({gates_text(red)}). Each provider is reported in its faster regime, "
        "separately for latency, GPU time and synchronized wall time."
    )
    A("")
    for line in (regime_line(red), sensitivity_line(red)):
        if line:
            A(line)
            A("")
    wake = wake_text(red)
    if wake:
        A(f"Synchronize wake-up in this run: {wake}.")
        A("")
    if red.get("aa_floor"):
        f = red["aa_floor"]
        parts = [
            f"{100 * f[f'{metric}_abs_dev_median']:.2f}% by {NAME[metric]} "
            f"(worst {100 * f[f'{metric}_abs_dev_max']:.1f}%)"
            for metric in METRICS
            if f"{metric}_abs_dev_median" in f
        ]
        if parts:
            n = max(f.get(f"{metric}_arm_cells", 0) for metric in METRICS)
            A(
                f"Noise floor from in-session A/A arms (each arm repeats a provider in "
                f"the same blocks; {n} arm-cells): median |A/A - 1| "
                + ", ".join(parts)
                + "."
            )
            A("")
    bl_ = red.get("blocks") or {}
    A(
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
    A("")
    if red["not_ok"]:
        A(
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
            )
        )
        A("")
    if red.get("retried"):
        A(
            "Cells timed again (earlier attempts' records are kept in the data archive): "
            + ", ".join(
                f"{r['cell']} ({' -> '.join(map(str, r.get('history') or [r['previous_status']]))}"
                f" -> {r['status']})"
                for r in red["retried"]
            )
            + "."
        )
        A("")
    pf = [p for p in red["provider_failures"] if p["provider"] != "mask_build"]
    if pf:
        groups: dict[tuple[str, str, str], list[str]] = {}
        for p in pf:
            groups.setdefault(
                (p["cell"].split(":")[0], p["provider"], str(p["status"])), []
            ).append(p["cell"])
        A(
            "Provider failures inside timed cells (those cells carry no timing for that "
            "provider):"
        )
        A("")
        A(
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
            )
        )
        A("")
    A("## Reproduction")
    A("")
    A(
        "From a clean checkout of the Helion commit above, in an environment built "
        "from benchmarks/metal/campaign/pins.json (benchmarks/metal/README.md, "
        "Reproducing the blog numbers), as one exclusive use of the GPU:"
    )
    A("")
    A("```")
    A("python benchmarks/run_metal_campaign.py run OUT")
    A("  # every track: tune -> time (track 1 with the int4 row sweep); one retry")
    A("  # pass for cells without enough clean blocks; the copy roofline; then:")
    A("python benchmarks/run_metal_campaign.py report OUT   # reduce + report again")
    A("```")
    A("")
    archive = (
        f"data archive {archive_url}"
        if archive_url
        else "the data archive published with this report"
    )
    A(
        "Per-cell CSVs (every provider's latency, GPU time, synchronized wall time and "
        "wake-up in ms, speedups per metric and per regime, dispatch counts, kernel "
        "names, configs, MSL hashes): `t1_cells.csv`, `t2_cells.csv`; column "
        f"definitions in `columns.md`. Raw records, autotuned configs and compiled Metal "
        f"source: {archive}."
    )
    (out / "report.md").write_text("\n".join(lines) + "\n")


def triage_section(red: dict[str, Any], lines: list[str]) -> None:
    """Cells that moved more than 10 % against the earlier snapshot."""
    A = lines.append
    A("## Changes against the November snapshot (> 10%)")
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
    )
    print(json.dumps(charts))


if __name__ == "__main__":
    main()
