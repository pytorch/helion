# ruff: noqa: ANN401
"""Track 2 of the campaign: mlx-lm's model patterns and the matched analytic
RoPE, each Helion kernel exported into MLX's runtime
(``mx.fast.metal_kernel``) against the code mlx-lm runs, both timed with the
campaign's protocol (``protocol.py``), so both arms complete through
``mx.eval``.

Cells (CASE:SHAPE):
  gptoss:LxS, gemma3:LxS   sliding-window attention (mlx-lm: mx.fast SDPA
                           with the bool window mask, prebuilt once per
                           forward as mlx-lm shares it across layers)
  gemma2:LxS               softcapped attention (mlx-lm's op-by-op body)
  conv:L                   Qwen3-Next short depthwise conv + SiLU
  gnq:T, gnn:T             gated RMSNorm, Qwen3-Next / Nemotron-H
  rope_fast:HIDDENxT       RoPE: Helion's table rope_fwd vs mx.fast.rope on
                           q and k (the analytic contract mlx-lm calls)

  tune CELL OUT   autotune the Helion kernel on MPS (HELION_CACHE_DIR)
  time CELL OUT   bind from the cache (a re-tune fails the cell), export,
                  check both arms (two sentinels), count dispatches, time.

mlx-lm must be the pinned commit's (``supervisor.T2_MLX_LM_COMMIT``, as
``pins.json`` names it): a worker refuses another build (status
``mlx_lm_mismatch``; mlx-lm's version is in the track's fingerprint, so the
cell reruns once the pinned build is installed) and every record names the
version it ran.  Its layers are imported where a cell is built, after that
check, so that a missing or older build refuses rather than fails the import;
the bodies it runs for gemma2's attention and the two gated norms are
transcribed below with their file and lines.
"""

from __future__ import annotations

import importlib.metadata
import operator
import os
import time
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch

from .. import harness
from ..correctness import compare
from ..ops import rope as rope_op
from . import protocol as blogcore
from .protocol import Provider
from .supervisor import t2_mlx_lm_problem
from .t2src.attn_kernels import gqa_attention
from .t2src.attn_kernels import reference_fp32
from .t2src.pattern_kernels import EPS
from .t2src.pattern_kernels import gate_then_group_norm
from .t2src.pattern_kernels import norm_then_gate
from .t2src.pattern_kernels import short_conv_silu
from .trace import TRACE
from helion._testing import import_example
from helion._utils import counters
from helion.runtime import capture_metal_launches

if TYPE_CHECKING:
    from pathlib import Path

rope_fwd = import_example("rope").rope_fwd

MX_DTYPE = {
    torch.float32: mx.float32,
    torch.float16: mx.float16,
    torch.bfloat16: mx.bfloat16,
    torch.int32: mx.int32,
    torch.int64: mx.int64,
    torch.int16: mx.int16,
    torch.int8: mx.int8,
    torch.uint8: mx.uint8,
    torch.bool: mx.bool_,
}


def to_mx(t: torch.Tensor) -> mx.array:
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        return mx.array(t.view(torch.int16).numpy()).view(mx.bfloat16)
    return mx.array(t.numpy())


def to_torch(a: mx.array) -> torch.Tensor:
    if a.dtype == mx.bfloat16:
        return torch.from_numpy(np.array(a.view(mx.int16))).view(torch.bfloat16)
    return torch.from_numpy(np.array(a))


def helion_under_mlx(kernel: Any, args: tuple[Any, ...], config: Any) -> Any:
    """``fn(*mx_args)``: Helion's launches for ``args`` at ``config``,
    captured and run through ``mx.fast.metal_kernel``; ``fn.launches`` and
    ``fn.specs`` keep the captures."""
    launches = capture_metal_launches(kernel, args, config)
    specs = [launch.to_mlx(init_value=None) for launch in launches]
    fns: list[Any] = [
        mx.fast.metal_kernel(
            name=k.name,
            input_names=list(k.input_names),
            output_names=list(k.output_names),
            source=k.source,
            header=k.header,
        )
        for k in specs
    ]
    tensor_args = [a for a in args if isinstance(a, torch.Tensor)]

    def key(t: Any) -> tuple[int, int]:
        return (t.untyped_storage().data_ptr(), int(t.storage_offset()))

    arg_slot = {key(t): i for i, t in enumerate(tensor_args)}

    def fn(*mx_args: Any) -> Any:
        produced: dict[tuple[int, int], mx.array] = {}
        outs = None
        for k, f, launch in zip(specs, fns, launches, strict=False):
            inputs = []
            for t in k.inputs:
                kk = key(t)
                if kk in produced:
                    inputs.append(produced[kk].reshape(t.shape))
                elif kk in arg_slot:
                    inputs.append(mx_args[arg_slot[kk]].reshape(t.shape))
                else:
                    inputs.append(to_mx(t))
            outs = f(
                inputs=inputs,
                grid=k.grid,
                threadgroup=k.threadgroup,
                output_shapes=[list(s) for s in k.output_shapes],
                output_dtypes=[MX_DTYPE[d] for d in k.output_dtypes],
                init_value=k.init_value,
            )
            by_name = {a.name: a for a in launch.arguments}
            written = [
                by_name[p.name].value
                for p in launch.msl.params
                if not p.by_value and by_name[p.name].written
            ]
            for t, o in zip(written, outs, strict=False):
                produced[key(t)] = o
        return outs

    fn.launches = launches  # pyrefly: ignore [missing-attribute]
    fn.specs = specs  # pyrefly: ignore [missing-attribute]
    return fn


# --- mlx-lm's code ---------------------------------------------------------------------
# mlx_lm/models/gemma2/layers.py:61-84 at mlx-lm 2d4df8d94 (Attention.__call__
# after RoPE and the cache update; self.* passed in, o_proj input transpose
# left out).
def gemma2_attention(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    mask: mx.array | None,
    *,
    scale: float,
    softcap: float,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
) -> mx.array:
    B, _, L, _ = queries.shape
    repeats = n_heads // n_kv_heads
    queries = queries * scale
    if repeats > 1:
        queries = queries.reshape(B, n_kv_heads, repeats, L, head_dim)
        keys = mx.expand_dims(keys, 2)
        values = mx.expand_dims(values, 2)
    scores = queries @ keys.swapaxes(-1, -2)
    scores = mx.tanh(scores / softcap)
    scores *= softcap
    if mask is not None:
        if mask.dtype == mx.bool_:
            scores = mx.where(
                mask, scores, mx.array(mx.finfo(scores.dtype).min, scores.dtype)
            )
        else:
            scores = scores + mask
    scores = mx.softmax(scores, precise=True, axis=-1)
    output = scores @ values
    if repeats > 1:
        output = output.reshape(B, n_heads, L, head_dim)
    return output


# mlx_lm/layers/attention.py:95-102 (the non-quantized branch)
def sdpa(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    scale: float,
    mask: mx.array | None,
    sinks: mx.array | None = None,
) -> mx.array:
    return mx.fast.scaled_dot_product_attention(
        queries, keys, values, scale=scale, mask=mask, sinks=sinks
    )


ATTN: dict[str, dict[str, Any]] = {
    "gemma2": {
        "H": 16,
        "Hkv": 8,
        "D": 256,
        "softcap": 50.0,
        "window": 0,
        "sinks": False,
    },
    "gptoss": {
        "H": 64,
        "Hkv": 8,
        "D": 64,
        "softcap": 0.0,
        "window": 128,
        "sinks": True,
    },
    "gemma3": {
        "H": 16,
        "Hkv": 8,
        "D": 256,
        "softcap": 0.0,
        "window": 1024,
        "sinks": False,
    },
}
Q_STD = 4.0

# Accuracy gates against each case's fp32 (float64 for RoPE) reference:
# (max |err|, relative RMS error).  Helion's gate is the case's strict one;
# a baseline whose own arithmetic is coarser (mlx-lm's gemma2 body computes
# the scores, tanh and softmax input in bf16) gets its own, named here.
GATES: dict[str, dict[str, tuple[float, float]]] = {
    "gemma2": {"helion": (0.03, 0.004), "mlx": (0.40, 0.035)},
    "gptoss": {"helion": (0.03, 0.004), "mlx": (0.03, 0.004)},
    "gemma3": {"helion": (0.03, 0.004), "mlx": (0.03, 0.004)},
}
# Elementwise bf16 outputs whose magnitudes reach 8-16 (bf16 half-ulp up to
# 0.06): the harness's strict bf16 tolerance (benchmarks/metal/manifest.py
# BF16), |got - ref| <= atol + rtol * |ref|, for both arms.
ELEMENTWISE: dict[str, tuple[float, float]] = {
    "conv": (2e-2, 1e-3),
    "gnq": (2e-2, 1e-3),
    "gnn": (2e-2, 1e-3),
}


def parse(cell: str) -> tuple[str, str]:
    case, shape = cell.split(":", 1)
    return case, shape


class Case:
    """One Track 2 cell: Helion kernel + MPS args, MLX inputs, the mlx-lm
    arm, the reference and its gate."""

    kernel: Any
    args: tuple[Any, ...]
    mx_args: tuple[mx.array, ...]
    mlx_fn: Callable[[], Any]
    mask_build: Callable[[], Any] | None = None
    ref: Any
    helion_out: Callable[[Any], Any]
    rope_atol: float

    def __init__(self, cell: str) -> None:
        self.cell = cell
        case, shape = parse(cell)
        self.case = case
        self.meta: dict[str, Any] = {"cell": cell, "case": case, "shape": shape}
        getattr(self, f"_build_{'attn' if case in ATTN else case}")(shape)
        # As the benchmark binds Helion (benchmarks/metal/providers.py): the
        # backend pinned on the kernel, static shapes.
        self.kernel.settings.backend = "metal"
        self.kernel.settings.static_shapes = True

    # attention
    def _build_attn(self, shape: str) -> None:
        c = ATTN[self.case]
        L, S = (int(x) for x in shape.split("x"))
        g = torch.Generator().manual_seed(L * 7 + S)
        q = (torch.randn(1, c["H"], L, c["D"], generator=g) * Q_STD).to(torch.bfloat16)
        k = torch.randn(1, c["Hkv"], S, c["D"], generator=g).to(torch.bfloat16)
        v = torch.randn(1, c["Hkv"], S, c["D"], generator=g).to(torch.bfloat16)
        sinks = (torch.randn(c["H"], generator=g) * 2).to(torch.bfloat16)
        scale = c["D"] ** -0.5
        self.meta.update(L=L, S=S, **c)
        self.kernel = gqa_attention
        self.args = (
            q.to("mps"),
            k.to("mps"),
            v.to("mps"),
            sinks.to("mps"),
            scale,
            c["softcap"],
            c["window"],
            c["sinks"],
        )
        qm, km, vm, sm = (to_mx(t) for t in (q, k, v, sinks))
        self.mx_args = (qm, km, vm, sm)
        self.out_shape = q.shape
        # Here, not at the module's top: see the module docstring.
        from mlx_lm.layers.attention import create_causal_mask

        if self.case == "gemma2":
            mask = create_causal_mask(L, S - L)
            mx.eval(mask)

            def mlx_lm() -> Any:
                return gemma2_attention(
                    qm,
                    km,
                    vm,
                    mask,
                    scale=scale,
                    softcap=c["softcap"],
                    n_heads=c["H"],
                    n_kv_heads=c["Hkv"],
                    head_dim=c["D"],
                )

            self.mask_build = lambda: create_causal_mask(L, S - L)
        else:
            W = c["window"]
            mask = create_causal_mask(L, S - L, window_size=W)
            mx.eval(mask)
            snk = sm if c["sinks"] else None

            def mlx_lm() -> Any:
                return sdpa(qm, km, vm, scale, mask, snk)

            self.mask_build = lambda: create_causal_mask(L, S - L, window_size=W)
        self.mlx_fn = mlx_lm
        t0 = time.perf_counter()
        self.ref = reference_fp32(
            q,
            k,
            v,
            scale=scale,
            softcap=c["softcap"],
            window=c["window"],
            sinks=sinks if c["sinks"] else None,
        )
        self.meta["reference_s"] = time.perf_counter() - t0
        self.helion_out = lambda outs: outs[0].reshape(self.out_shape)

    # Qwen3-Next short depthwise conv + SiLU
    def _build_conv(self, shape: str) -> None:
        L = int(shape)
        C, K = 8192, 4
        gen = torch.Generator().manual_seed(0)
        w = (torch.randn(C, K, generator=gen) * 0.5).to(torch.bfloat16)
        g2 = torch.Generator().manual_seed(1000 + L)
        x = torch.randn(1, L, C, generator=g2).to(torch.bfloat16)
        state = torch.randn(1, K - 1, C, generator=g2).to(torch.bfloat16)
        conv = nn.Conv1d(C, C, kernel_size=K, groups=C, padding=0, bias=False)
        conv.weight = to_mx(w).reshape(C, K, 1)
        xm, sm, wm = to_mx(x), to_mx(state), to_mx(w)

        def mlx_lm() -> Any:
            return nn.silu(conv(mx.concatenate([sm, xm], axis=1)))

        self.meta.update(L=L, C=C, K=K)
        self.kernel = short_conv_silu
        self.args = (x.to("mps"), state.to("mps"), w.to("mps"))
        self.mx_args = (xm, sm, wm)
        self.mlx_fn = mlx_lm
        xin = torch.cat([state, x], dim=1).float()
        ref = torch.nn.functional.conv1d(
            xin.transpose(1, 2), w.float()[:, None, :], groups=C
        ).transpose(1, 2)
        self.ref = ref * torch.sigmoid(ref)
        self.helion_out = operator.itemgetter(0)

    # gated RMSNorm, Qwen3-Next (norm, then gate)
    def _build_gnq(self, shape: str) -> None:
        T = int(shape)
        Hv, Dv = 32, 128
        gen = torch.Generator().manual_seed(0)
        wq = (1 + 0.1 * torch.randn(Dv, generator=gen)).to(torch.bfloat16)
        g2 = torch.Generator().manual_seed(2000 + T)
        h = torch.randn(T * Hv, Dv, generator=g2).to(torch.bfloat16)
        z = torch.randn(T * Hv, Dv, generator=g2).to(torch.bfloat16)
        hf, zf = h.float(), z.float()
        self.ref = (
            hf
            * torch.rsqrt((hf * hf).mean(-1, keepdim=True) + EPS)
            * wq.float()
            * zf
            * torch.sigmoid(zf)
        )
        hm, zm, wm = to_mx(h), to_mx(z), to_mx(wq)
        # Here, not at the module's top: see the module docstring.
        from mlx_lm.layers.common import precise_swiglu

        def mlx_lm() -> Any:
            # Qwen3NextRMSNormGated.__call__ with a gate
            # (mlx_lm/models/qwen3_next/layers.py:45-50 at 2d4df8d94)
            x = mx.fast.rms_norm(hm, wm, EPS)
            return precise_swiglu(hm, zm, x)

        self.meta.update(T=T, Hv=Hv, Dv=Dv)
        self.kernel = norm_then_gate
        self.args = (h.to("mps"), z.to("mps"), wq.to("mps"))
        self.mx_args = (hm, zm, wm)
        self.mlx_fn = mlx_lm
        self.helion_out = operator.itemgetter(0)

    # gated RMSNorm, Nemotron-H (gate, then group norm)
    def _build_gnn(self, shape: str) -> None:
        T = int(shape)
        C, G = 8192, 8
        S = C // G
        gen = torch.Generator().manual_seed(0)
        wn = (1 + 0.1 * torch.randn(G, S, generator=gen)).to(torch.bfloat16)
        g2 = torch.Generator().manual_seed(3000 + T)
        x = torch.randn(T, G, S, generator=g2).to(torch.bfloat16)
        z = torch.randn(T, G, S, generator=g2).to(torch.bfloat16)
        xf, zf = x.float(), z.float()
        y = zf * torch.sigmoid(zf) * xf
        self.ref = y * torch.rsqrt((y * y).mean(-1, keepdim=True) + EPS) * wn.float()
        xm, zm = to_mx(x), to_mx(z)
        wm = to_mx(wn).reshape(C)
        # Here, not at the module's top: see the module docstring.
        from mlx_lm.layers.common import swiglu

        def mlx_lm() -> Any:
            # MambaRMSNormGated.__call__ with a gate
            # (mlx_lm/models/nemotron_h/layers.py:50-55 at 2d4df8d94)
            v = swiglu(zm.reshape(T, C), xm.reshape(T, C))
            v = mx.unflatten(v, axis=-1, shape=(-1, S))
            v = mx.fast.rms_norm(v, weight=None, eps=EPS)
            return wm * v.flatten(-2)

        self.meta.update(T=T, C=C, G=G)
        self.kernel = gate_then_group_norm
        self.args = (x.to("mps"), z.to("mps"), wn.to("mps"))
        self.mx_args = (xm, zm, to_mx(wn))
        self.mlx_fn = mlx_lm
        self.helion_out = operator.itemgetter(0)

    # RoPE against mx.fast.rope (NeoX, base 10000, scale 1, offset 0, fp32,
    # 32 q heads and 8 kv heads), checked against the float64 analytic RoPE.
    def _build_rope_fast(self, shape: str) -> None:
        hidden, T = (int(x) for x in shape.split("x"))
        hd = hidden // 32
        gen = torch.Generator().manual_seed(0)
        q = torch.randn(1, 32, T, hd, generator=gen)
        k = torch.randn(1, 8, T, hd, generator=gen)
        # The tables a model computes once per forward and every layer reads.
        inv_freq = 1.0 / 10000.0 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd)
        freqs = torch.arange(T, dtype=torch.float32)[:, None] * inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)[None]
        cos, sin = emb.cos(), emb.sin()
        self.meta.update(hidden=hidden, T=T, head_dim=hd)
        self.kernel = rope_fwd
        self.args = tuple(a.to("mps") for a in (q, k, cos, sin))
        qm, km, cm, sm = (to_mx(a) for a in (q, k, cos, sin))
        self.mx_args = (qm, km, cm, sm)

        def fast() -> Any:
            return [
                mx.fast.rope(
                    qm, hd, traditional=False, base=10000.0, scale=1.0, offset=0
                ),
                mx.fast.rope(
                    km, hd, traditional=False, base=10000.0, scale=1.0, offset=0
                ),
            ]

        self.mlx_fn = fast
        # RoPE as exact math and its contract's bound, shared with Track 1's
        # rope cells (benchmarks/metal/ops/rope.py); Helion's rope_fwd reads
        # the tables, so it also passes the tables' gate there.
        self.ref = [rope_op.analytic(q), rope_op.analytic(k)]
        xmax = max(q.abs().max().item(), k.abs().max().item())
        self.rope_atol = rope_op.analytic_atol(xmax, T)
        self.meta["rope_atol"] = self.rope_atol
        self.table_ref = list(rope_op.table_product(q, k, cos, sin))
        self.helion_out = lambda outs: list(outs)

    # --- checks -------------------------------------------------------------------------
    def compare(self, arm: str, host_out: Any) -> dict[str, Any]:
        if self.case == "rope_fast":
            outs = host_out if isinstance(host_out, (list, tuple)) else [host_out]
            max_abs = 0.0
            for got, ref in zip(outs, self.ref, strict=True):
                got = got.double().reshape(ref.shape)
                max_abs = max(max_abs, (got - ref).abs().max().item())
            ok = max_abs <= self.rope_atol and all(
                torch.isfinite(o).all().item() for o in outs
            )
            out: dict[str, Any] = {
                "passed": bool(ok),
                "max_abs": max_abs,
                "atol": self.rope_atol,
                "reason": None
                if ok
                else f"max |err| {max_abs:.3g} > {self.rope_atol:.3g}",
            }
            if arm == "helion":
                # The tables' gate: the float64 product of the tables it read,
                # at FP32's tolerance.
                rtol, atol = rope_op.TABLE_TOLERANCE
                gate = compare(
                    [
                        o.reshape(r.shape)
                        for o, r in zip(outs, self.table_ref, strict=True)
                    ],
                    self.table_ref,
                    rtol,
                    atol,
                )
                out["gates"] = {"tables": vars(gate)}
                if ok and not gate.passed:
                    out.update(passed=False, reason=f"tables: {gate.reason}")
            return out
        got = host_out.float().reshape(self.ref.shape)
        ref = self.ref
        finite = bool(torch.isfinite(got).all().item())
        if self.case in ELEMENTWISE:
            rtol, atol = ELEMENTWISE[self.case]
            diff = (got.double() - ref.double()).abs()
            bad = (
                int((diff > atol + rtol * ref.double().abs()).sum().item())
                if finite
                else got.numel()
            )
            ok = finite and bad == 0
            return {
                "passed": bool(ok),
                "max_abs": diff.max().item() if finite else float("inf"),
                "mismatches": bad,
                "rtol": rtol,
                "atol": atol,
                "reason": None
                if ok
                else f"{bad} values out of tolerance (rtol {rtol}, atol {atol})",
            }
        err = (got - ref).abs()
        max_abs = err.max().item() if finite else float("inf")
        rel_rms = (
            ((got - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
            if finite
            else float("inf")
        )
        gate = GATES[self.case]["helion" if arm == "helion" else "mlx"]
        ok = finite and max_abs <= gate[0] and rel_rms <= gate[1]
        return {
            "passed": bool(ok),
            "max_abs": max_abs,
            "rel_rms": rel_rms,
            "gate": gate,
            "reason": None
            if ok
            else f"max {max_abs:.3g} / rms {rel_rms:.3g} vs gate {gate}",
        }


def _mx_complete(out: object) -> None:
    mx.eval(out)


def _mx_host(out: Any) -> object:
    if isinstance(out, (list, tuple)):
        return [to_torch(o) for o in out]
    return to_torch(out)


def refuse_mlx_lm(cell: str, phase: str, out: Path) -> bool:
    """Write a refusal record when the installed mlx-lm is not the pinned
    one; True if it did."""
    problem = t2_mlx_lm_problem()
    if problem is not None:
        rec = {
            "cell": cell,
            "phase": phase,
            "status": "mlx_lm_mismatch",
            "error": problem,
        }
        blogcore.write_json(out, rec)
    return problem is not None


def tune(cell: str, out: Path) -> None:
    if refuse_mlx_lm(cell, "tune", out):
        return
    c = Case(cell)
    rec: dict[str, Any] = {
        **c.meta,
        "phase": "tune",
        "effort": os.environ.get("HELION_AUTOTUNE_EFFORT"),
        "mlx_lm": importlib.metadata.version("mlx-lm"),
    }
    blogcore.write_json(out, {**rec, "status": "running"})
    cache0 = harness._helion_cache_files()
    c.kernel.reset()
    t0 = time.perf_counter()
    try:
        c.kernel(*c.args)
        torch.mps.synchronize()
        rec["status"] = "tuned"
        rec["config"] = repr(c.kernel.bind(c.args)._config)
    except Exception as error:
        rec.update(status=harness.classify(error), error=harness.first_line(error))
    rec["tune_s"] = time.perf_counter() - t0
    rec["new_cache_files"] = sorted(harness._helion_cache_files() - cache0)
    blogcore.write_json(out, rec)


def time_cell(cell: str, out: Path) -> None:
    if refuse_mlx_lm(cell, "time", out):
        return
    rec: dict[str, Any] = {
        "cell": cell,
        "phase": "time",
        "protocol": blogcore.PROTOCOL,
        "mlx_lm": importlib.metadata.version("mlx-lm"),
        "thermal_start": TRACE.thermal(),
        "status": "running",
    }
    blogcore.write_json(out, rec)
    c = Case(cell)
    rec.update(c.meta)
    cache0 = harness._helion_cache_files()
    misses0 = counters["autotune"]["cache_miss"]
    c.kernel.reset()
    c.kernel(*c.args)
    torch.mps.synchronize()
    new = harness._helion_cache_files() - cache0
    # A search that writes nothing, or rewrites an unreadable file under its
    # name, leaves the file names alone: the autotuner's miss counter sees it.
    misses = counters["autotune"]["cache_miss"] - misses0
    config = c.kernel.bind(c.args)._config
    rec["config"] = repr(config)
    rec["cache_misses"] = misses
    rec["config_source"] = "tuned" if new or misses else "cache"
    if new or misses:
        rec.update(status="retuned", error="Helion tuned during the timing phase")
        blogcore.write_json(out, rec)
        return
    exported = helion_under_mlx(c.kernel, c.args, config)
    # A spec's ``source`` is only the call of its kernel; the kernel itself
    # is in ``header``.
    msl = [
        {
            "kernel": s.name,
            "sha256": blogcore.sha256_text(s.header + s.source),
            "lowering": blogcore.lowering_of(s.header + s.source),
        }
        for s in exported.specs
    ]
    msl_dir = out.parent / "msl" / cell.replace(":", "__")
    msl_dir.mkdir(parents=True, exist_ok=True)
    for s, m in zip(exported.specs, msl, strict=True):
        (msl_dir / f"{s.name}_{m['sha256'][:12]}.metal").write_text(
            s.header + "\n// body\n" + s.source
        )
    rec["msl_exported"] = msl
    mx_args = c.mx_args

    def helion_fn() -> Any:
        return c.helion_out(exported(*mx_args))

    arms = {
        "helion": Provider("helion", "mlx", helion_fn, _mx_complete, _mx_host),
        "mlx": Provider("mlx", "mlx", c.mlx_fn, _mx_complete, _mx_host),
    }
    records: dict[str, Any] = {}
    provs = []
    for name, p in arms.items():
        r: dict[str, Any] = {}
        records[name] = r
        try:
            r["check"] = blogcore.check_provider(
                p, lambda h, name=name: c.compare(name, h)
            )
        except Exception as error:
            r.update(status=harness.classify(error), error=harness.first_line(error))
            continue
        if not r["check"]["passed"]:
            r["status"] = "failed_correctness"
            continue
        r["dispatch"] = blogcore.count_dispatches(p)
        r["status"] = "ok"
        provs.append(p)
    if c.mask_build is not None:
        records["mask_build"] = {
            "dispatch": blogcore.count_dispatches(
                Provider("mask_build", "mlx", c.mask_build, _mx_complete)
            )
        }
    rec["providers"] = records
    if os.environ.get("METAL_CAMPAIGN_CHECK_ONLY") == "1":
        rec["status"] = "checked"
        blogcore.write_json(out, rec)
        return
    if len(provs) < 2:
        rec["status"] = "failed_correctness"
        blogcore.write_json(out, rec)
        return
    aa = [x for x in os.environ.get("METAL_CAMPAIGN_AA", "").split(",") if x]
    for name in aa:
        base = arms.get(name)
        if base is not None and base in provs:
            provs.append(
                Provider(
                    f"{name}_aa",
                    "mlx",
                    base.call,
                    base.complete,
                    base.to_host,
                    alias_of=name,
                )
            )
    timing = blogcore.time_providers(provs, baseline_order_seed=cell)
    rec["timing"] = timing
    rec["thermal_end"] = TRACE.thermal()
    rec["status"] = blogcore.timing_status(timing)
    blogcore.write_json(out, rec)


def run(phase: str, cell: str, out: Path) -> None:
    """The worker's entry point (``worker.py``): ``phase`` of ``cell``."""
    (tune if phase == "tune" else time_cell)(cell, out)
