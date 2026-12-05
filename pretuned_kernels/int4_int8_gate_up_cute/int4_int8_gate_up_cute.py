"""Fused int4 x int8 gate/up projection with SiLU-and-mul for RTX 50-series (sm120) -- Helion CuTe backend.

The gated counterpart of ``int4_int8_gemm_cute``: the same activation and weight
formats, with the weight's first ``F`` rows the gate projection and the next
``F`` rows the up projection (``qdata`` uint8 ``[2F, K / 2]``, ``scale`` /
``offset`` fp16 ``[2F, K / gs]``).  One kernel computes both projections of an
output tile and the epilogue

    out[m, f] = bf16(bf16(silu(bf16(gate[m, f]))) * bf16(up[m, f]))

(``silu`` computed in FP32).  At ``gs = 256`` the CuTe backend lowers it to its
register-MMA program on sm120 with two INT32 accumulators per tile, and at
``gs = 128`` (a one-trip sub-group loop) Helion's default config is that program
too (untuned); the ``gs = 32`` and ``64`` branches run Helion's default lowering,
slowly.  The tuned configs and the benchmark sweep cover ``gs = 256``.  The
kernel takes a weight of at least one row per projection (``F >= 1``): the
register-MMA program matches no axis of extent 0.
``int4_int8_gate_up_cute_dynamic`` (M a runtime size) returns an empty output
for an empty weight or an empty activation (M = 0).

Benchmarked against the same kernel source on Helion's Triton backend (the fixed
config ``block_sizes=[64, 64]``, 4 warps, 3 stages) and against BF16 cuBLAS:
``F.linear`` of the dequantized activations and weights, then ``F.silu(gate) * up``
(dequantized once per shape, outside the timed region).
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

import helion
from helion._testing import import_path
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

_linear = import_path(
    Path(__file__).resolve().parents[1]
    / "int4_int8_gemm_cute"
    / "int4_int8_gemm_cute.py"
)

# (M, F, K, gs): a decoder layer's fused gate/up projection (2F weight rows) at a
# 4096- and a 1024-token prefill.
SHAPES = [
    (4096, 19968, 6656, 256),
    (1024, 19968, 6656, 256),
]
# The dynamic-M benchmark (``main(dynamic=True)``, ``--dynamic``).
DYNAMIC_SHAPES = [(m, 19968, 6656, 256) for m in (5, 64, 128, 300, 1024, 4096)]
TRITON_CONFIG = helion.Config(block_sizes=[64, 64], num_warps=4, num_stages=3)


# fast_math stays off: the epilogue's exp and division round as the Triton kernel's do.
@helion.aot_kernel(
    backend="cute",
    static_shapes=True,
    dot_precision="tf32x3",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def int4_int8_gate_up_cute(
    codes: torch.Tensor,  # [M, K] int8
    a_scale: torch.Tensor,  # [M] fp16
    group_sum: torch.Tensor,  # [M, K / gs] int32
    qdata: torch.Tensor,  # [2F, K / 2] uint8, pack_codes layout; gate rows, then up rows
    scale: torch.Tensor,  # [2F, K / gs] fp16
    offset: torch.Tensor,  # [2F, K / gs] fp16
) -> torch.Tensor:
    """Return BF16 ``silu(gate) * up`` ``[M, F]``."""
    m = codes.size(0)
    k = hl.specialize(codes.size(1))
    f = hl.specialize(qdata.size(0)) // 2
    groups = hl.specialize(scale.size(1))
    # Under ``static_shapes=False`` (M dynamic) the weight's dims and every
    # stride are fixed too (the cache keys them), so the tiles below have
    # static layouts; the activation's three tensors each hold M rows.
    hl.specialize(qdata.size(1))
    hl.specialize(scale.size(0))
    hl.specialize(offset.size(0))
    hl.specialize(offset.size(1))
    hl.specialize(group_sum.size(1))
    hl.specialize(codes.stride(0))
    hl.specialize(codes.stride(1))
    hl.specialize(a_scale.stride(0))
    hl.specialize(group_sum.stride(0))
    hl.specialize(group_sum.stride(1))
    hl.specialize(qdata.stride(0))
    hl.specialize(qdata.stride(1))
    hl.specialize(scale.stride(0))
    hl.specialize(scale.stride(1))
    hl.specialize(offset.stride(0))
    hl.specialize(offset.stride(1))
    group_size = k // groups
    blocks = k // 256
    block_k = min(group_size, 128)
    sub_groups = max(128 // group_size, 1)
    halves = 2 if group_size < 256 else 1
    codes_v = codes.view(m, blocks, 2, 128)
    qdata_v = qdata.view(2, f, blocks, 128)
    scale_g = scale.view(2, f, groups)
    offset_g = offset.view(2, f, groups)
    scale_v = scale.view(2, f, blocks, halves, sub_groups)
    out = torch.empty([m, f], dtype=torch.bfloat16, device=codes.device)
    for tile_m, tile_f in hl.tile([m, f]):
        acc_gate = hl.zeros([tile_m, tile_f], dtype=torch.float32)
        acc_up = hl.zeros([tile_m, tile_f], dtype=torch.float32)
        for tile_g in hl.tile(groups, block_size=16):
            asum = group_sum[tile_m, tile_g].to(torch.float32)
            centered_gate = scale_g[0, tile_f, tile_g].to(torch.float32) * (
                offset_g[0, tile_f, tile_g].to(torch.float32) * 16.0 + 128.0
            )
            centered_up = scale_g[1, tile_f, tile_g].to(torch.float32) * (
                offset_g[1, tile_f, tile_g].to(torch.float32) * 16.0 + 128.0
            )
            acc_gate = hl.dot(asum, centered_gate.T, acc=acc_gate)
            acc_up = hl.dot(asum, centered_up.T, acc=acc_up)
        for b in hl.grid(blocks):
            if group_size == 256:
                dot_gate = hl.zeros([tile_m, tile_f], dtype=torch.int32)
                dot_up = hl.zeros([tile_m, tile_f], dtype=torch.int32)
                for tile_j in hl.tile(128, block_size=block_k):
                    a_lo = codes_v[tile_m, b, 0, tile_j]
                    a_hi = codes_v[tile_m, b, 1, tile_j]
                    packed = qdata_v[0, tile_f, b, tile_j]
                    lo = ((packed & 15).to(torch.int32) * 16 - 128).to(torch.int8)
                    hi = ((packed >> 4).to(torch.int32) * 16 - 128).to(torch.int8)
                    dot_gate = hl.dot(a_lo, lo.T, acc=dot_gate)
                    dot_gate = hl.dot(a_hi, hi.T, acc=dot_gate)
                    packed = qdata_v[1, tile_f, b, tile_j]
                    lo = ((packed & 15).to(torch.int32) * 16 - 128).to(torch.int8)
                    hi = ((packed >> 4).to(torch.int32) * 16 - 128).to(torch.int8)
                    dot_up = hl.dot(a_lo, lo.T, acc=dot_up)
                    dot_up = hl.dot(a_hi, hi.T, acc=dot_up)
                scale_gate = scale_v[0, tile_f, b, 0, 0].to(torch.float32)
                acc_gate = acc_gate + dot_gate.to(torch.float32) * scale_gate[None, :]
                scale_up = scale_v[1, tile_f, b, 0, 0].to(torch.float32)
                acc_up = acc_up + dot_up.to(torch.float32) * scale_up[None, :]
            else:
                for sub in hl.static_range(sub_groups):
                    gate_lo = hl.zeros([tile_m, tile_f], dtype=torch.int32)
                    gate_hi = hl.zeros([tile_m, tile_f], dtype=torch.int32)
                    up_lo = hl.zeros([tile_m, tile_f], dtype=torch.int32)
                    up_hi = hl.zeros([tile_m, tile_f], dtype=torch.int32)
                    for tile_j in hl.tile(
                        sub * group_size, (sub + 1) * group_size, block_size=block_k
                    ):
                        a_lo = codes_v[tile_m, b, 0, tile_j]
                        a_hi = codes_v[tile_m, b, 1, tile_j]
                        packed = qdata_v[0, tile_f, b, tile_j]
                        lo = ((packed & 15).to(torch.int32) * 16 - 128).to(torch.int8)
                        hi = ((packed >> 4).to(torch.int32) * 16 - 128).to(torch.int8)
                        gate_lo = hl.dot(a_lo, lo.T, acc=gate_lo)
                        gate_hi = hl.dot(a_hi, hi.T, acc=gate_hi)
                        packed = qdata_v[1, tile_f, b, tile_j]
                        lo = ((packed & 15).to(torch.int32) * 16 - 128).to(torch.int8)
                        hi = ((packed >> 4).to(torch.int32) * 16 - 128).to(torch.int8)
                        up_lo = hl.dot(a_lo, lo.T, acc=up_lo)
                        up_hi = hl.dot(a_hi, hi.T, acc=up_hi)
                    s = scale_v[0, tile_f, b, 0, sub].to(torch.float32)
                    acc_gate = acc_gate + gate_lo.to(torch.float32) * s[None, :]
                    s = scale_v[0, tile_f, b, 1, sub].to(torch.float32)
                    acc_gate = acc_gate + gate_hi.to(torch.float32) * s[None, :]
                    s = scale_v[1, tile_f, b, 0, sub].to(torch.float32)
                    acc_up = acc_up + up_lo.to(torch.float32) * s[None, :]
                    s = scale_v[1, tile_f, b, 1, sub].to(torch.float32)
                    acc_up = acc_up + up_hi.to(torch.float32) * s[None, :]
        token_scale = (a_scale[tile_m].to(torch.float32) * 0.0625)[:, None]
        gate = (acc_gate * token_scale).to(torch.bfloat16).to(torch.float32)
        up = (acc_up * token_scale).to(torch.bfloat16).to(torch.float32)
        activated = (gate / (1.0 + torch.exp(-gate))).to(torch.bfloat16)
        out[tile_m, tile_f] = (activated.to(torch.float32) * up).to(torch.bfloat16)
    return out


def make_inputs(
    m: int, f: int, k: int, group_size: int, seed: int = 0, device: str = "cuda"
) -> tuple[torch.Tensor, ...]:
    """The kernel's six operands: ``2F`` weight rows, gate then up."""
    return _linear.make_inputs(m, 2 * f, k, group_size, seed, device)


def check_rows(
    actual: torch.Tensor, args: tuple[torch.Tensor, ...], count: int = 32
) -> None:
    """``actual`` finite and within the BF16 bound of the exact result at ``count`` sampled rows
    (``silu(gate) * up`` of the exact projections; an element off that bound counts only
    if it is also further from the exact value than the rounded BF16 epilogue of the
    exact projections, whose BF16 ties a projection one rounding step away may flip)."""
    m, f = actual.shape
    rows = torch.unique(
        torch.linspace(0, m - 1, min(count, m), device=actual.device).long()
    )
    projections = _linear.reference_rows(args, rows)
    gate, up = projections[:, :f].double(), projections[:, f:].double()
    exact = (F.silu(gate) * up).float()
    gate_b = gate.to(torch.bfloat16).float()
    up_b = up.to(torch.bfloat16).float()
    rounded = (
        (F.silu(gate_b).to(torch.bfloat16).float() * up_b).to(torch.bfloat16).float()
    )
    got = actual[rows].float()
    bound = exact.abs() * 2**-7 + exact.abs().max() * 2**-12
    # Written so that a NaN (which compares false) counts as outside.
    outside = ~((got - exact).abs() <= bound)
    real = outside & ~((got - exact).abs() <= (rounded - exact).abs() + bound)
    assert int(real.sum()) == 0, (
        f"{int(real.sum())} elements outside the BF16 bound of the exact result"
    )


@functools.cache
def triton_kernel() -> helion.Kernel:
    """The same kernel source on Helion's Triton backend (the baseline)."""
    return helion.kernel(
        int4_int8_gate_up_cute.fn,
        backend="triton",
        config=TRITON_CONFIG,
        static_shapes=True,
        dot_precision="tf32x3",
        ignore_warnings=[helion.exc.FastMathUnused],
    )


def baselines(args: tuple[torch.Tensor, ...]) -> list[tuple[str, Callable[[], object]]]:
    """Named zero-argument baseline calls for one shape's inputs."""
    triton = triton_kernel()
    check_rows(triton(*args), args)
    x, w = _linear.dequantize(args)
    f = w.size(0) // 2

    def torch_bf16() -> torch.Tensor:
        y = F.linear(x, w)
        return F.silu(y[:, :f]) * y[:, f:]

    return [("helion_triton", lambda: triton(*args)), ("torch_bf16", torch_bf16)]


def int4_int8_gate_up_cute_dynamic(*args: torch.Tensor) -> torch.Tensor:
    """``int4_int8_gate_up_cute`` with M a runtime size, at the config of M's
    range for the weight (the linear entry's ``range_kernels``)."""
    return _linear.run_dynamic(
        "int4_int8_gate_up_cute", int4_int8_gate_up_cute.fn, args, args[3].size(0) // 2
    )


def use_cudagraph() -> bool:
    """Whether main() benchmarks under CUDA graphs (read by pretuned_kernels/run.py)."""
    return True


def correctness_check(shapes: list[tuple[int, int, int, int]] | None = None) -> None:
    """Check the CuTe kernel against the exact result at sampled rows."""
    for m, f, k, group_size in shapes or [
        (256, 384, 1024, 256),
        (128, 256, 1024, 128),
        (128, 256, 512, 32),
    ]:
        args = make_inputs(m, f, k, group_size)
        check_rows(int4_int8_gate_up_cute(*args), args)


def dynamic_correctness_check(f: int = 384, k: int = 1024) -> None:
    """Check the dynamic-M kernel against the exact result at sampled rows
    (the linear entry's ``check_dynamic_kernel``)."""
    _linear.check_dynamic_kernel(
        "int4_int8_gate_up_cute",
        int4_int8_gate_up_cute.fn,
        int4_int8_gate_up_cute_dynamic,
        make_inputs,
        check_rows,
        f,
        k,
    )


def main(verbose: bool = True, dynamic: bool = False) -> dict:
    """Benchmark the CuTe kernel over ``SHAPES``; with ``dynamic``, the
    dynamic-M kernel at the config of each M's range over ``DYNAMIC_SHAPES``,
    beside the static-M kernel (``helion_static``) and the baselines."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from _bench import run_sweep

    def make_calls(shape: tuple[int, int, int, int]) -> tuple:
        m, f, k, group_size = shape
        args = make_inputs(m, f, k, group_size)
        check_rows(int4_int8_gate_up_cute(*args), args)
        others = baselines(args)

        def helion_call() -> None:
            int4_int8_gate_up_cute(*args)

        if dynamic:
            check_rows(int4_int8_gate_up_cute_dynamic(*args), args)
            others.insert(0, ("helion_static", helion_call))

            def helion_call() -> None:
                int4_int8_gate_up_cute_dynamic(*args)

        cells = f"{m:>6d}  {f:>6d}  {k:>6d}  {group_size:>4d}"
        return helion_call, others, cells

    return run_sweep(
        DYNAMIC_SHAPES if dynamic else SHAPES,
        make_calls,
        use_cudagraph=use_cudagraph(),
        verbose=verbose,
        shape_header=f"{'M':>6s}  {'F':>6s}  {'K':>6s}  {'gs':>4s}",
    )


if __name__ == "__main__":
    main(dynamic="--dynamic" in sys.argv)
