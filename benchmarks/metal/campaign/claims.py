"""The blog draft's numbers (the PyTorch blog draft "Helion on Metal", from
the Nov 28-30 2026 M5 campaign) beside this campaign's, for the report's
"Numbers to update in the draft" table.

Each claim names the draft's value (wall latency of a back-to-back loop, MLX
0.32.4, torch nightly) and a function of reduce's reduced.json (and Track 3's
summary) giving the new values by GPU time per call and by latency per call
(reduce's "issue" metric); the table shows latency first.
"""

from __future__ import annotations

from typing import Any
from typing import Callable

from .reduce import gmean

# The report's headline metric: latency per call, call to completion
# (reduce's key).
LAT = "issue"
# The int4 row sweep's shape (K, N).
SWEEP_KN = (8192, 7168)
# The int4_gemm claims' labels (the report's Fig. 3 bullets quote them).
I4_FEW = "int4_gemm 8192x7168 at 1, 2 and 4 rows (row sweep)"
I4_M16 = "int4_gemm 8192x7168 at M=16, MLX cutover (row sweep)"
I4_BIG = "int4_gemm at M=64 and 16K-65K prefill (suite cells)"


def fx(v: float | None) -> str:
    return "–" if v is None else f"{v:.2f}x"


def rng(lo: float | None, hi: float | None) -> str:
    return "–" if lo is None or hi is None else f"{lo:.2f}-{hi:.2f}x"


class Ctx:
    def __init__(self, red: dict[str, Any], t3: dict[str, Any] | None) -> None:
        self.red = red
        self.t3 = (t3 or {}).get("numbers") or {}

    def op(self, kernel: str, metric: str) -> dict[str, Any]:
        for r in self.red["tables"].get(f"legacy_{metric}", []):
            if r["kernel"] == kernel:
                return r
        return {}

    def multi_row_decode(self, metric: str) -> list[float]:
        """decode_attention's speedups over MLX at more than one query row."""
        return [
            r[f"mlx_{metric}"]
            for r in self.red["fig3"]["decode_attention"]
            if r["params"]["T"] > 1 and r.get(f"mlx_{metric}")
        ]

    def rope_note(self, kernel: str, metric: str) -> str:
        """A marker when RoPE's figure by ``metric`` is against composed MLX
        ops, not mx.fast.rope (no Track 2 records for that metric)."""
        if kernel != "rope":
            return ""
        table = self.op("rope", metric)
        return (
            ""
            if table.get("baseline", "mx.fast.rope") == "mx.fast.rope"
            else " (RoPE vs composed MLX ops)"
        )

    def dec(self, t: int, keys: int) -> dict[str, Any]:
        for r in self.red["fig3"]["decode_attention"]:
            if r["params"]["T"] == t and r["params"]["L"] == keys:
                return r
        return {}

    def i4(
        self, m: int, k: int | None = None, n: int | None = None
    ) -> list[dict[str, Any]]:
        out = []
        for r in self.red["fig3"]["int4_gemm"]:
            p = r["params"]
            if (
                p["B"] * p["L"] == m
                and (k is None or p["K"] == k)
                and (n is None or p["N"] == n)
            ):
                out.append(r)
        return out

    def sweep(self, *ms: int) -> list[dict[str, Any]]:
        """The int4 row sweep's cells at each of ``ms`` rows: int4_gemm at
        K=8192, N=7168 (the draft's row figures come from it); none when one
        of them is missing, so a claim that names its rows has them all."""
        cells = {
            r["params"]["B"] * r["params"]["L"]: r
            for r in self.red["fig3"].get("int4_sweep", [])
            if (r["params"]["K"], r["params"]["N"]) == SWEEP_KN
        }
        return [cells[m] for m in ms] if all(m in cells for m in ms) else []

    def pattern(
        self, case: str, metric: str
    ) -> tuple[float | None, float | None, float | None]:
        vals = [
            p.get(f"mlx_{metric}")
            for p in self.red["fig5"]["patterns"]
            if p["kernel"] == case and p["status"] == "ok"
        ]
        vals = [v for v in vals if v]
        return (gmean(vals), min(vals) if vals else None, max(vals) if vals else None)

    def chain(self, kernel: str, metric: str) -> dict[str, Any]:
        for c in self.red["fig5"]["chains"]:
            if c.get("kernel") == kernel and c.get("metric") == metric:
                return c
        return {}

    def slice_(self, name: str, metric: str) -> tuple[float | None, float | None]:
        vals = [v for _, v in self.red["slices"][metric].get(name, [])]
        return (min(vals), max(vals)) if vals else (None, None)


def op_geo(k: str) -> Callable[[Ctx], tuple[str, str]]:
    return lambda c: (
        fx(c.op(k, "gpu").get("geomean")) + c.rope_note(k, "gpu"),
        fx(c.op(k, LAT).get("geomean")) + c.rope_note(k, LAT),
    )


def dec_ratio(t: int, keys: int) -> Callable[[Ctx], tuple[str, str]]:
    return lambda c: (
        fx(c.dec(t, keys).get("mlx_gpu")),
        fx(c.dec(t, keys).get(f"mlx_{LAT}")),
    )


def dec_ms(t: int, keys: int, who: str) -> Callable[[Ctx], tuple[str, str]]:
    def f(c: Ctx) -> tuple[str, str]:
        r = c.dec(t, keys)
        g, w = r.get(f"{who}_gpu_ms"), r.get(f"{who}_{LAT}_ms")
        return (
            "–" if g is None else f"{g:.3f} ms",
            "–" if w is None else f"{w:.3f} ms",
        )

    return f


def i4_range(
    rows: Callable[[Ctx], list[dict[str, Any]]],
) -> Callable[[Ctx], tuple[str, str]]:
    def span(vals: list[float | None]) -> str:
        # A metric missing at one of the cells leaves the claim without it.
        if not vals or any(v is None for v in vals):
            return "–"
        got = [v for v in vals if v is not None]
        return fx(got[0]) if len(got) == 1 else rng(min(got), max(got))

    def f(c: Ctx) -> tuple[str, str]:
        rs = rows(c)
        return (
            span([r.get("mlx_gpu") for r in rs]),
            span([r.get(f"mlx_{LAT}") for r in rs]),
        )

    return f


def pat(case: str, mode: str = "geo") -> Callable[[Ctx], tuple[str, str]]:
    def f(c: Ctx) -> tuple[str, str]:
        g, w = c.pattern(case, "gpu"), c.pattern(case, LAT)
        i = 0 if mode == "geo" else 2
        return (fx(g[i]), fx(w[i]))

    return f


def chain_geo(k: str) -> Callable[[Ctx], tuple[str, str]]:
    return lambda c: (
        fx(c.chain(k, "gpu").get("geomean")),
        fx(c.chain(k, LAT).get("geomean")),
    )


def chains_span(c: Ctx) -> tuple[str, str]:
    out = []
    for metric in ("gpu", LAT):
        vals = [
            c.chain(k, metric).get("geomean")
            for k in ("kl_div", "jsd", "mamba2_chunk_scan", "gdn_fwd_h")
        ]
        vals = [v for v in vals if v]
        out.append(rng(min(vals), max(vals)) if vals else "–")
    return out[0], out[1]


def suite(metric: str, what: str, mapping: str = "legacy") -> Callable[[Ctx], str]:
    """The operator suite against MLX in a mapping: the draft's (legacy, the
    fused chains against MLX's uncompiled ops) or ``compiled_chain`` (against
    mx.compile, MLX's best arm for them)."""

    def f(c: Ctx) -> str:
        s = c.red["suite"].get(f"{mapping}_{metric}", {})
        if what == "geo":
            return fx(s.get("geomean"))
        return f"{s.get('at_or_above_1')}/{s.get('shapes')}"

    return f


def slice_rng(name: str) -> Callable[[Ctx], tuple[str, str]]:
    return lambda c: (rng(*c.slice_(name, "gpu")), rng(*c.slice_(name, LAT)))


# (section, claim as the draft states it, draft value, new (GPU time, latency) or a note-only string)
CLAIMS: list[tuple[str, str, str, Callable[[Ctx], Any]]] = [
    (
        "TL;DR",
        "multi-row decode attention, best case",
        "up to 5.58x",
        lambda c: (
            fx(max(c.multi_row_decode("gpu"), default=None)),
            fx(max(c.multi_row_decode(LAT), default=None)),
        ),
    ),
    ("TL;DR", "fused operator chains over mx.compile", "1.9x-5.7x", chains_span),
    ("TL;DR", "sliding-window attention (gpt-oss)", "14.7x", pat("gptoss")),
    (
        "Fig. 3",
        "decode, 1 row (1K / 8K / 32K keys)",
        "0.95x-1.01x",
        lambda c: (
            " / ".join(fx(c.dec(1, k).get("mlx_gpu")) for k in (1024, 8192, 32768)),
            " / ".join(fx(c.dec(1, k).get(f"mlx_{LAT}")) for k in (1024, 8192, 32768)),
        ),
    ),
    (
        "Fig. 3",
        "decode at 32K: Helion latency, 1 row",
        "0.44 ms",
        dec_ms(1, 32768, "helion"),
    ),
    (
        "Fig. 3",
        "decode at 32K: Helion latency, 4 rows",
        "0.47 ms",
        dec_ms(4, 32768, "helion"),
    ),
    (
        "Fig. 3",
        "decode at 32K: Helion latency, 16 rows",
        "0.62 ms",
        dec_ms(16, 32768, "helion"),
    ),
    ("Fig. 3", "decode at 32K: MLX latency, 1 row", "0.44 ms", dec_ms(1, 32768, "mlx")),
    (
        "Fig. 3",
        "decode at 32K: MLX latency, 4 rows",
        "0.81 ms",
        dec_ms(4, 32768, "mlx"),
    ),
    (
        "Fig. 3",
        "decode at 32K: MLX latency, 16 rows",
        "3.48 ms",
        dec_ms(16, 32768, "mlx"),
    ),
    ("Fig. 3", "decode at 32K, 4 rows", "1.81x", dec_ratio(4, 32768)),
    ("Fig. 3", "decode at 32K, 16 rows", "5.58x", dec_ratio(16, 32768)),
    ("Fig. 3", I4_FEW, "0.89x-0.97x", i4_range(lambda c: c.sweep(1, 2, 4))),
    ("Fig. 3", I4_M16, "1.83x", i4_range(lambda c: c.sweep(16))),
    (
        "Fig. 3",
        I4_BIG,
        "1.06x-1.08x",
        i4_range(lambda c: c.i4(64) + c.i4(16384) + c.i4(65536)),
    ),
    ("Fig. 4", "flash_attention", "1.03x", op_geo("flash_attention")),
    ("Fig. 4", "rms_norm", "1.01x", op_geo("rms_norm")),
    ("Fig. 4", "welford", "1.00x", op_geo("welford")),
    ("Fig. 4", "qmv_affine4", "0.99x", op_geo("qmv_affine4")),
    ("Fig. 4", "cross_entropy", "0.99x", op_geo("cross_entropy")),
    ("Fig. 4", "gemm", "0.98x", op_geo("gemm")),
    ("Fig. 4", "softmax", "0.98x", op_geo("softmax")),
    ("Fig. 4", "layer_norm", "0.98x", op_geo("layer_norm")),
    ("Fig. 4", "grouped_gemm", "0.95x", op_geo("grouped_gemm")),
    ("Fig. 4", "rope vs mx.fast.rope (geomean)", "1.09x", op_geo("rope")),
    ("Fig. 4", "q6k_matmul (vs llama.cpp)", "1.92x", op_geo("q6k_matmul")),
    ("Fig. 4", "decode_attention", "1.64x", op_geo("decode_attention")),
    ("Fig. 4", "layer_norm-bwd", "1.53x", op_geo("layer_norm-bwd")),
    ("Fig. 4", "qmm_affine4", "1.17x", op_geo("qmm_affine4")),
    ("Fig. 4", "int4_gemm", "1.07x", op_geo("int4_gemm")),
    (
        "Suite",
        "shapes at or above 1.00x",
        "105/164",
        lambda c: (suite("gpu", "count")(c), suite(LAT, "count")(c)),
    ),
    (
        "Suite",
        "overall geometric mean (rope vs mx.fast.rope)",
        "1.35x",
        lambda c: (
            suite("gpu", "geo")(c) + c.rope_note("rope", "gpu"),
            suite(LAT, "geo")(c) + c.rope_note("rope", LAT),
        ),
    ),
    (
        "Suite",
        "overall geometric mean, mx.compile for the fused chains (not in the draft)",
        "–",
        lambda c: (
            suite("gpu", "geo", "compiled_chain")(c) + c.rope_note("rope", "gpu"),
            suite(LAT, "geo", "compiled_chain")(c) + c.rope_note("rope", LAT),
        ),
    ),
    ("Suite", "1-row qmm_affine4", "0.79x-0.94x", slice_rng("qmm_affine4 1 row")),
    (
        "Suite",
        "1-row qmv_affine4 (the routing fix)",
        "parity",
        slice_rng("qmv_affine4 1 row"),
    ),
    ("Suite", "1-row q6k_matmul", "0.82x-0.85x", slice_rng("q6k_matmul 1 row")),
    (
        "Suite",
        "wide-row softmax (6.8K-12.7K columns)",
        "0.82x-0.86x",
        slice_rng("softmax 6.8K-12.7K"),
    ),
    ("Fig. 5", "kl_div over mx.compile", "1.90x", chain_geo("kl_div")),
    ("Fig. 5", "jsd over mx.compile", "2.21x", chain_geo("jsd")),
    (
        "Fig. 5",
        "mamba2_chunk_scan over mx.compile",
        "3.29x",
        chain_geo("mamba2_chunk_scan"),
    ),
    ("Fig. 5", "gdn_fwd_h over mx.compile", "5.72x", chain_geo("gdn_fwd_h")),
    ("Fig. 5", "Gemma 2 softcapped attention", "1.82x", pat("gemma2")),
    ("Fig. 5", "Nemotron-H gated RMSNorm", "2.00x", pat("gnn")),
    (
        "Fig. 5",
        "Qwen3-Next short conv + SiLU (max)",
        "2.30x (3.22x)",
        lambda c: tuple(
            f"{a} ({b})"
            for a, b in zip(pat("conv")(c), pat("conv", "max")(c), strict=True)
        ),
    ),
    ("Fig. 5", "Gemma 3 sliding window", "2.87x", pat("gemma3")),
    (
        "Fig. 5",
        "gpt-oss sliding window (max)",
        "14.70x (29.83x)",
        lambda c: tuple(
            f"{a} ({b})"
            for a, b in zip(pat("gptoss")(c), pat("gptoss", "max")(c), strict=True)
        ),
    ),
]


def evaluate(
    red: dict[str, Any], t3: dict[str, Any] | None
) -> list[tuple[str, str, str, str, str, bool]]:
    """Every claim once: (where, claim, draft, latency, GPU time, ok); a
    claim whose cells did not finish shows the exception's type."""
    c = Ctx(red, t3)
    out = []
    for section, claim, draft, f in CLAIMS:
        try:
            g, w = f(c)
            ok = True
        except Exception as error:  # a claim whose cells did not finish
            g, w, ok = "", f"({type(error).__name__})", False
        out.append((section, claim, draft, w, g, ok))
    return out


def values(
    evaluated: list[tuple[str, str, str, str, str, bool]],
) -> dict[str, tuple[str, str]]:
    """The evaluated claims' new values, (latency, GPU time), by claim."""
    return {claim: (w, g) for _, claim, _, w, g, ok in evaluated if ok}


def table(
    red: dict[str, Any],
    t3: dict[str, Any] | None,
    evaluated: list[tuple[str, str, str, str, str, bool]] | None = None,
) -> str:
    c = Ctx(red, t3)
    lines = [
        "| where | claim | draft (Nov, wall) | new, latency | new, GPU time |",
        "|---|---|---|---|---|",
    ]
    for section, claim, draft, w, g, _ in evaluated or evaluate(red, t3):
        lines.append(f"| {section} | {claim} | {draft} | {w} | {g} |")
    n = c.t3
    if n:
        # Track 3's own metric: wall time per call over batches of
        # back-to-back calls (both arms in PyTorch); GPU time from its
        # command-buffer pass.
        gpu = n.get("gpu") or {}
        lines.append(
            "| Inductor | 51 graphs vs stock torch.compile (draft: M4 Pro) | "
            f"1.47x, 41/51 faster | {fx(n.get('geomean'))}, {n.get('wins')}/"
            f"{n.get('qualified')} faster (wall time per call over batches of "
            f"back-to-back calls) | {fx(gpu.get('geomean'))} |"
        )
        stock, helion = n.get("stock_roof_pct"), n.get("helion_roof_pct")
        if stock is not None and helion is not None:
            lines.append(
                "| Inductor | copy-roofline share, stock -> Helion (draft: M4 Pro) | "
                f"34% -> 49% | {stock:.0f}% -> {helion:.0f}% | – |"
            )
    return "\n".join(lines)
