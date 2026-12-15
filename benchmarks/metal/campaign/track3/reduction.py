"""Reduce a Track 3 campaign for the report, with the machine's measured
copy roofline.

``reduce(t3_dir, roof_gbps, out_dir)`` reads the campaign's ``matrix.csv``
and ``rows.jsonl`` (``summarize.write_summary``) and writes
``t3_summary.json`` (``headline``, ``markdown`` and ``numbers`` for the
report), ``t3_graphs.csv`` (one row per graph) and two charts: the speedup
of every qualified graph and each arm's share of the copy roofline (the
graph's minimum bytes over its time per call).  The speedups are wall time
per call (``numbers.geomean``); ``numbers.gpu`` gives the same over GPU
time per call.
"""

from __future__ import annotations

import csv
import json
import math
from typing import TYPE_CHECKING
from typing import Any

from .summary import band
from .summary import family

if TYPE_CHECKING:
    from pathlib import Path


def gmean(xs: list[Any]) -> float | None:
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else None


# The files ``reduce`` writes into its output directory.
OUTPUTS = ("t3_graphs.csv", "t3_summary.json", "t3_speedup.png", "t3_roofline.png")
# The charts' value labels sit on a white box above the bars and lines, as in
# the campaign report's charts.
LABEL_BOX = {"facecolor": "white", "edgecolor": "none", "pad": 1.0}


def reduce(t3_dir: Path, roof_gbps: float | None, out_dir: Path) -> dict[str, Any]:
    """``roof_gbps`` None (no roofline measured) leaves the roofline shares out."""
    out_dir.mkdir(parents=True, exist_ok=True)
    roof = (roof_gbps or 0) * 1e9
    rows = list(csv.DictReader((t3_dir / "matrix.csv").open()))
    full = {
        json.loads(x)["id"]: json.loads(x)
        for x in (t3_dir / "rows.jsonl").read_text().splitlines()
    }
    settings = json.loads((t3_dir / "settings.json").read_text())

    def pct(gib: float, us: float) -> float:
        return 100 * gib * 2**30 / roof / (us * 1e-6)

    out_rows = []
    batches: list[int] = []
    for r in rows:
        rec = full.get(r["id"], {})
        src = r["selected_source"] or "primary"
        raw = (rec.get(src) or {}).get("raw") or {}
        if r["qualified"] == "True":
            batches += [
                raw[a]["batch"]
                for a in ("stock", "helion", "tuned")
                if "batch" in raw.get(a, {})
            ]
        # Arms that passed the gate only (failed ones may be timed too).
        st, de, tu = (
            arm.get("us") if arm.get("status") == "ok" else None
            for arm in (raw.get(a) or {} for a in ("stock", "helion", "tuned"))
        )
        gib = float(r["stream_gib"])
        q = r["qualified"] == "True"
        row: dict[str, Any] = {
            "id": r["id"],
            "shape": r["shape"],
            "family": family(r["id"]),
            "size_band": band(gib),
            "stream_gib": gib,
            "status": "qualified"
            if q
            else (
                "timed, an arm fails the gate"
                if r["speedup"]
                else r["primary_classification"]
            ),
            "selected_source": src,
            "selected_arm": r["selected_arm"],
            "overrides": r["selected_overrides"],
            "stock_us": float(r["stock_us"]) if r["stock_us"] else None,
            "helion_us": float(r["helion_us"]) if r["helion_us"] else None,
            "speedup": float(r["speedup"]) if r["speedup"] else None,
            "stock_gpu_us": float(r["stock_gpu_us"]) if r.get("stock_gpu_us") else None,
            "helion_gpu_us": float(r["helion_gpu_us"])
            if r.get("helion_gpu_us")
            else None,
            "gpu_speedup": float(r["gpu_speedup"]) if r.get("gpu_speedup") else None,
            "stock_default_us": st,
            "default_us": de,
            "tuned_us": tu,
        }
        if roof and row["stock_us"] and row["helion_us"]:
            row["stock_roof_pct"] = pct(gib, row["stock_us"])
            row["helion_roof_pct"] = pct(gib, row["helion_us"])
        if st and de:
            row["default_vs_stock"] = st / de
        if de and tu:
            row["tuning_gain"] = de / tu
        out_rows.append(row)
    keys = list(dict.fromkeys(k for r in out_rows for k in r))
    with (out_dir / "t3_graphs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(out_rows)

    qual = [r for r in out_rows if r["status"] == "qualified"]
    strict = [r for r in qual if r["selected_source"] == "primary"]
    rescue = [r for r in qual if r["selected_source"] == "rescue"]
    sp = [r["speedup"] for r in qual]
    fams: dict[str, list[dict[str, Any]]] = {}
    for r in qual:
        fams.setdefault(r["family"], []).append(r)
    tuned = [r for r in qual if r["selected_arm"] == "tuned"]
    untuned = [r for r in qual if r["selected_arm"] != "tuned"]
    gpu = [r for r in qual if r["gpu_speedup"]]
    statuses: dict[str, int] = {}
    for r in out_rows:
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
    n: dict[str, Any] = {
        "graphs": len(out_rows),
        "statuses": statuses,
        "qualified": len(qual),
        "geomean": gmean(sp),
        "wins": sum(1 for s in sp if s > 1),
        "strict_defaults": {
            "n": len(strict),
            "geomean": gmean([r["speedup"] for r in strict]),
            "wins": sum(1 for r in strict if r["speedup"] > 1),
        },
        "matched_rescue": {
            "n": len(rescue),
            "geomean": gmean([r["speedup"] for r in rescue]),
            "ids": [r["id"] for r in rescue],
        },
        "families": {
            k: {
                "n": len(v),
                "geomean": gmean([r["speedup"] for r in v]),
                "wins": sum(1 for r in v if r["speedup"] > 1),
            }
            for k, v in fams.items()
        },
        "tuned": {
            "n": len(tuned),
            "geomean": gmean([r["speedup"] for r in tuned]),
            # Over the tuned graphs whose untuned arm passed the gate too.
            "ratio_n": len(both := [r for r in tuned if r.get("tuning_gain")]),
            "default_vs_stock": gmean([r.get("default_vs_stock") for r in both]),
            "tuning_gain": gmean([r.get("tuning_gain") for r in both]),
        },
        "untuned": {
            "n": len(untuned),
            "geomean": gmean([r["speedup"] for r in untuned]),
        },
        "gpu": {
            "n": len(gpu),
            "geomean": gmean([r["gpu_speedup"] for r in gpu]),
            "wins": sum(1 for r in gpu if r["gpu_speedup"] > 1),
        },
        # Calls per timed batch (sized by the slowest arm's first timed call).
        "batch_calls": [min(batches), max(batches)] if batches else None,
        "roof_gbps": roof_gbps,
        "stock_roof_pct": gmean([r.get("stock_roof_pct") for r in qual]),
        "helion_roof_pct": gmean([r.get("helion_roof_pct") for r in qual]),
    }
    headline = (
        f"**{n['geomean']:.2f}x** geometric-mean speedup of Helion over stock "
        f"torch.compile on {n['qualified']} qualified graphs ({n['wins']} faster)"
        if qual
        else "no qualified graph"
    )
    if qual and roof:
        headline += (
            f"; copy-roofline share {n['stock_roof_pct']:.0f}% stock -> "
            f"{n['helion_roof_pct']:.0f}% Helion (roof {roof_gbps:.0f} GB/s)"
        )
    headline += "."
    tuner = settings["tuner"]
    lo, hi = n["batch_calls"] or (None, None)
    calls = "-" if lo is None else (f"{lo}" if lo == hi else f"{lo}-{hi}")
    md = [
        (
            f"Pinned harness: better-benchmark "
            f"{settings.get('better_benchmark_head', '')[:8]}, 51 graphs, one fresh "
            f"process per graph; both arms emulate_precision_casts; Helion tuned "
            f"{tuner['budget_s']} s / {tuner['generations']} generations (seed "
            f"{tuner['seed']}) below 3 GiB, untuned default above. Time per call: "
            f"wall time over synchronized batches of back-to-back calls ({calls} "
            f"call(s) each), six per arm, arm orders balanced."
        ),
        "",
        "| status | graphs |\n|---|---|",
    ]
    md += [f"| {k} | {v} |" for k, v in sorted(statuses.items())]
    md.append("")
    md.append(
        "| set | graphs | geomean (stock / Helion) | Helion faster |\n|---|---|---|---|"
    )
    md.append(
        f"| all qualified | {n['qualified']} | {n['geomean'] or 0:.2f}x | {n['wins']} |"
    )
    md.append(
        f"| strict stock defaults | {n['strict_defaults']['n']} | "
        f"{n['strict_defaults']['geomean'] or 0:.2f}x | {n['strict_defaults']['wins']} |"
    )
    md.append(
        f"| matched rescue options | {n['matched_rescue']['n']} | "
        f"{(n['matched_rescue']['geomean'] or 0):.2f}x | - |"
    )
    md.extend(
        f"| {k} | {v['n']} | {v['geomean']:.2f}x | {v['wins']} |"
        for k, v in sorted(n["families"].items())
    )
    md.append(
        f"| tuned (< 3 GiB) | {n['tuned']['n']} | {(n['tuned']['geomean'] or 0):.2f}x | - |"
    )
    md.append(
        f"| untuned default | {n['untuned']['n']} | "
        f"{(n['untuned']['geomean'] or 0):.2f}x | - |"
    )
    md.append("")
    if n["gpu"]["n"]:
        md.append(
            f"GPU time per call (the union of each batch's Metal command buffers on "
            f"the GPU's clock, measured after the wall samples, same batches): "
            f"geomean stock / Helion {n['gpu']['geomean']:.2f}x over "
            f"{n['gpu']['n']} qualified graphs ({n['gpu']['wins']} faster)."
        )
        md.append("")
    if n["tuned"]["default_vs_stock"] and n["tuned"]["tuning_gain"]:
        md.append(
            f"On the {n['tuned']['ratio_n']} tuned graphs whose untuned arm passed "
            f"the gate too, Helion's untuned default against stock is "
            f"{n['tuned']['default_vs_stock']:.2f}x and tuning adds "
            f"{n['tuned']['tuning_gain']:.2f}x."
        )
        md.append("")
    if qual and roof:
        md.append(
            f"Copy roofline {roof_gbps:.1f} GB/s (4 GiB read + 4 GiB write); "
            f"geometric-mean share of it over the qualified graphs (graph minimum "
            f"bytes / time): stock {n['stock_roof_pct']:.1f}%, Helion "
            f"{n['helion_roof_pct']:.1f}%."
        )
    if qual:
        _charts(qual, n, roof_gbps, out_dir, settings.get("chip") or "MPS")
        md += ["", "![Inductor speedups](t3_speedup.png)"]
        if roof:
            md += ["", "![Inductor roofline](t3_roofline.png)"]
    result = {"headline": headline, "markdown": "\n".join(md), "numbers": n}
    (out_dir / "t3_summary.json").write_text(json.dumps(result, indent=1, default=str))
    print(headline)
    return result


def _charts(
    qual: list[dict[str, Any]],
    n: dict[str, Any],
    roof_gbps: float | None,
    out_dir: Path,
    chip: str,
) -> None:
    import matplotlib  # pyrefly: ignore [missing-import]

    matplotlib.use("Agg")
    from matplotlib.patches import Patch  # pyrefly: ignore [missing-import]
    import matplotlib.pyplot as plt  # pyrefly: ignore [missing-import]
    from matplotlib.ticker import FixedLocator  # pyrefly: ignore [missing-import]
    from matplotlib.ticker import FuncFormatter  # pyrefly: ignore [missing-import]
    from matplotlib.ticker import NullFormatter  # pyrefly: ignore [missing-import]

    plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11.5})
    # The report's colors: dark = the headline time (here wall time per call),
    # light and thinner = GPU time per call, red where Helion is slower. Each
    # chart is horizontal, at most 12 x 12.7 inches (about 1320 x 1400 px).
    dark, light, loss, loss_light = "#1f6fd1", "#8fbcf0", "#d9534f", "#f2b8b5"
    q2 = sorted(qual, key=lambda r: -r["speedup"])
    height = min(12.7, 1.6 + 0.21 * len(q2))
    fig, ax = plt.subplots(figsize=(12, height))
    ys = [len(q2) - 1 - i for i in range(len(q2))]
    seen = [1.0]
    for y, r in zip(ys, q2, strict=True):
        w, g = r["speedup"], r.get("gpu_speedup")
        ax.barh(y, w - 1, 0.62, left=1, color=dark if w >= 1 else loss, zorder=2)
        seen.append(w)
        if g:
            ax.barh(
                y, g - 1, 0.24, left=1, color=light if g >= 1 else loss_light, zorder=3
            )
            seen.append(g)
        # The values go right of the row's rightmost end (or of 1x).
        ax.text(
            max(1.0, w, *([g] if g else [])) * 1.02,
            y,
            f"{w:.2f}" + (f" ({g:.2f})" if g else ""),
            va="center",
            ha="left",
            fontsize=11,
            zorder=7,
            bbox=LABEL_BOX,
        )
    ax.set_yticks(ys)
    ax.set_yticklabels([r["id"][:30] for r in q2], fontsize=11)
    ax.set_ylim(-0.6, len(q2) - 0.4)
    ax.axvline(1.0, color="black", lw=1.4, zorder=5)
    ax.text(
        1.0,
        1.003,
        "stock torch.compile = 1x",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xscale("log")
    lo, hi = min(seen), max(seen)
    # 1x, the baseline, is always on the axis.
    ticks = sorted(
        {
            1,
            *(
                t
                for t in (0.5, 0.75, 0.9, 1.25, 1.5, 2, 3, 4, 6, 8)
                if lo * 0.9 <= t <= hi * 1.1
            ),
        }
    )
    # Room for the values beside the bars, in proportion to the range.
    lo, hi = min(lo, 1), max(hi, 1)
    ax.set_xlim(lo / 1.15, hi * max(1.3, (hi / lo) ** 0.3))
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", labelsize=11)
    ax.set_xlabel("speedup over stock torch.compile (log scale)")
    ax.set_title(
        f"TorchInductor on {chip}: {len(q2)} qualified graphs, "
        f"geomean {n['geomean']:.2f}x",
        pad=20,
    )
    fig.legend(
        handles=[
            Patch(color=dark, label="wall time per call (dark)"),
            Patch(color=light, label="GPU time per call (light)"),
            Patch(color=loss, label="red: Helion slower"),
        ],
        loc="lower center",
        ncol=3,
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.4 / height, 1, 1))
    fig.savefig(out_dir / "t3_speedup.png", dpi=110)
    plt.close(fig)
    if not roof_gbps:
        return
    q3 = sorted(qual, key=lambda r: -(r.get("helion_roof_pct") or 0))
    height = min(12.7, 1.6 + 0.21 * len(q3))
    fig, ax = plt.subplots(figsize=(12, height))
    yl = [len(q3) - 1 - i for i in range(len(q3))]
    tops = [10.0]
    for y, r in zip(yl, q3, strict=True):
        h, st = r.get("helion_roof_pct") or 0, r.get("stock_roof_pct") or 0
        ax.barh(y, h, 0.62, color=dark, zorder=2)
        ax.barh(y, st, 0.24, color="#f0a030", zorder=3)
        ax.text(
            max(h, st) + 0.8,
            y,
            f"{h:.0f}% ({st:.0f}%)",
            va="center",
            ha="left",
            fontsize=11,
            zorder=7,
            bbox=LABEL_BOX,
        )
        tops += [h, st]
    ax.set_yticks(yl)
    ax.set_yticklabels([r["id"][:30] for r in q3], fontsize=11)
    ax.set_ylim(-0.6, len(q3) - 0.4)
    ax.set_xlim(0, max(tops) * 1.2)
    ax.tick_params(axis="x", labelsize=11)
    ax.set_xlabel(f"% of the measured copy roofline ({roof_gbps:.0f} GB/s)")
    ax.set_title(
        f"Copy-roofline share: stock {n['stock_roof_pct']:.0f}%, "
        f"Helion {n['helion_roof_pct']:.0f}% (geomean)"
    )
    fig.legend(
        handles=[
            Patch(color=dark, label="Helion (dark)"),
            Patch(color="#f0a030", label="stock torch.compile (thin)"),
        ],
        loc="lower center",
        ncol=2,
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.4 / height, 1, 1))
    fig.savefig(out_dir / "t3_roofline.png", dpi=110)
    plt.close(fig)
