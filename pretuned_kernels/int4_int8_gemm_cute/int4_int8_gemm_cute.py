"""Int4 x int8 linear for RTX 50-series (sm120) -- Helion CuTe backend.

``y = a_scale[:, None] * (codes @ ((q + offset) * scale).T)`` in BF16: per-token
symmetric INT8 activations (``codes`` int8 ``[M, K]``, ``a_scale`` fp16
``[M]``, the per-group code sums ``group_sum`` int32 ``[M, K / gs]``) times
4-bit weights with a scale and an fp16 offset per group of ``gs`` K values
(``qdata`` uint8 ``[N, K / 2]``, ``scale`` / ``offset`` fp16 ``[N, K / gs]``),
for a group size ``gs`` of 32, 64, 128 or 256.  Within each 256-element block
of K, byte ``j`` of ``qdata`` holds code ``j`` in its low nibble and code
``j + 128`` in its high nibble (:func:`pack_codes`).

The kernel computes

    y[m, n] = a_scale[m] / 16 * (sum_g (scale * (16 * offset + 128))[n, g] * group_sum[m, g]
                                 + sum_g scale[n, g] * dot_g(16 * (q - 8), codes))

with the offset term a 3xTF32 dot over chunks of 16 groups into the initial
accumulator and each group's code dot an INT8 ``hl.dot`` into INT32.  At
``gs = 256`` Helion's CuTe backend lowers it to its register-MMA program on
sm120: ``mma.sync`` INT8 MMAs on TMA-fed tiles, the nibbles unpacked four at a
time in registers, the ring's slots released through per-slot mbarriers.  At
``gs = 128`` the sub-group loop is one trip, and Helion's default config is that
program too (untuned); the ``gs = 32`` and ``64`` branches (sub-group loops over
offset ranges) are not matched by it and run Helion's default lowering, slowly.
The tuned configs and the benchmark sweep cover ``gs = 256``.

Benchmarked against the same kernel source on Helion's Triton backend (the
fixed config ``block_sizes=[64, 128]``, 4 warps, 3 stages) and against a BF16
cuBLAS ``F.linear`` of the dequantized activations and weights (dequantized
once per shape, outside the timed region).
"""

from __future__ import annotations

import functools
import os
import sys
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

import helion
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

# (M, N, K, gs): projections of a decoder layer at a 4096- and a 1024-token
# prefill (the fused gate/up projection is ``int4_int8_gate_up_cute``).
SHAPES = [
    (4096, 8704, 6656, 256),
    (4096, 6656, 4096, 256),
    (4096, 6656, 19968, 256),
    (4096, 202048, 6656, 256),
    (1024, 8704, 6656, 256),
    (1024, 6656, 4096, 256),
    (1024, 6656, 19968, 256),
    (1024, 202048, 6656, 256),
]
BLOCK_K = 256
GROUP_SIZES = (32, 64, 128, 256)
# The Triton baseline's config (the same kernel source on Helion's Triton backend).
TRITON_CONFIG = helion.Config(block_sizes=[64, 128], num_warps=4, num_stages=3)


# fast_math stays off: the epilogue rounds as the Triton kernel does.
@helion.aot_kernel(
    backend="cute",
    static_shapes=True,
    dot_precision="tf32x3",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def int4_int8_gemm_cute(
    codes: torch.Tensor,  # [M, K] int8
    a_scale: torch.Tensor,  # [M] fp16
    group_sum: torch.Tensor,  # [M, K / gs] int32
    qdata: torch.Tensor,  # [N, K / 2] uint8, pack_codes layout
    scale: torch.Tensor,  # [N, K / gs] fp16
    offset: torch.Tensor,  # [N, K / gs] fp16
) -> torch.Tensor:
    """Return BF16 ``[M, N]``."""
    m = codes.size(0)
    k = hl.specialize(codes.size(1))
    n = qdata.size(0)
    groups = hl.specialize(scale.size(1))
    group_size = k // groups
    blocks = k // 256
    block_k = min(group_size, 128)
    sub_groups = max(128 // group_size, 1)
    halves = 2 if group_size < 256 else 1
    codes_v = codes.view(m, blocks, 2, 128)
    qdata_v = qdata.view(n, blocks, 128)
    scale_v = scale.view(n, blocks, halves, sub_groups)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=codes.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_g in hl.tile(groups, block_size=16):
            asum = group_sum[tile_m, tile_g].to(torch.float32)
            centered = scale[tile_n, tile_g].to(torch.float32) * (
                offset[tile_n, tile_g].to(torch.float32) * 16.0 + 128.0
            )
            acc = hl.dot(asum, centered.T, acc=acc)
        for b in hl.grid(blocks):
            if group_size == 256:
                dot = hl.zeros([tile_m, tile_n], dtype=torch.int32)
                for tile_j in hl.tile(128, block_size=block_k):
                    packed = qdata_v[tile_n, b, tile_j]
                    lo = ((packed & 15).to(torch.int32) * 16 - 128).to(torch.int8)
                    hi = ((packed >> 4).to(torch.int32) * 16 - 128).to(torch.int8)
                    dot = hl.dot(codes_v[tile_m, b, 0, tile_j], lo.T, acc=dot)
                    dot = hl.dot(codes_v[tile_m, b, 1, tile_j], hi.T, acc=dot)
                group_scale = scale_v[tile_n, b, 0, 0].to(torch.float32)
                acc = acc + dot.to(torch.float32) * group_scale[None, :]
            else:
                # Group sub (sub + sub_groups) of block b covers its low (high)
                # nibbles [sub * gs, (sub + 1) * gs).
                for sub in hl.static_range(sub_groups):
                    dot_lo = hl.zeros([tile_m, tile_n], dtype=torch.int32)
                    dot_hi = hl.zeros([tile_m, tile_n], dtype=torch.int32)
                    for tile_j in hl.tile(
                        sub * group_size, (sub + 1) * group_size, block_size=block_k
                    ):
                        packed = qdata_v[tile_n, b, tile_j]
                        lo = ((packed & 15).to(torch.int32) * 16 - 128).to(torch.int8)
                        hi = ((packed >> 4).to(torch.int32) * 16 - 128).to(torch.int8)
                        dot_lo = hl.dot(codes_v[tile_m, b, 0, tile_j], lo.T, acc=dot_lo)
                        dot_hi = hl.dot(codes_v[tile_m, b, 1, tile_j], hi.T, acc=dot_hi)
                    scale_lo = scale_v[tile_n, b, 0, sub].to(torch.float32)
                    acc = acc + dot_lo.to(torch.float32) * scale_lo[None, :]
                    scale_hi = scale_v[tile_n, b, 1, sub].to(torch.float32)
                    acc = acc + dot_hi.to(torch.float32) * scale_hi[None, :]
        token_scale = a_scale[tile_m].to(torch.float32) * 0.0625
        out[tile_m, tile_n] = (acc * token_scale[:, None]).to(torch.bfloat16)
    return out


def pack_codes(codes: torch.Tensor) -> torch.Tensor:
    """uint8 codes ``[N, K]`` (values 0..15) -> the kernel's ``[N, K / 2]``
    layout: within each 256-element block, byte ``j`` holds code ``j`` (low
    nibble) and code ``j + 128`` (high nibble)."""
    n, k = codes.shape
    assert k % BLOCK_K == 0
    blocks = codes.view(n, k // BLOCK_K, BLOCK_K)
    return (blocks[..., :128] | (blocks[..., 128:] << 4)).reshape(n, k // 2)


def unpack_codes(qdata: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`pack_codes`: uint8 codes ``[N, K]``."""
    n, half_k = qdata.shape
    blocks = qdata.view(n, -1, 128)
    return torch.cat((blocks & 15, blocks >> 4), -1).reshape(n, 2 * half_k)


def quantize_weight(
    w: torch.Tensor, group_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32 ``[N, K]`` -> (codes uint8 ``[N, K]``, scale fp16, offset fp16 ``[N, K / gs]``).

    Per group, the offset puts the group's minimum at code 0, and the scale spans
    the group's range over 15 steps, but is at least ``max |w| / 2048`` so that
    the offset (``min / scale``) stays a finite fp16 where the span is tiny or
    zero (``full((1, 256), 2**20)``, for example, gets scale 512, offset 2048
    and zero codes).  Its domain is therefore ``max |w| <= 2048 * 65504`` and a
    span of at most ``15 * 65504`` per group; weights outside it, whose fp16
    scale or offset would overflow, raise ``ValueError``.
    """
    n, k = w.shape
    rows = w.float().reshape(n, k // group_size, group_size)
    low = rows.amin(-1, keepdim=True)
    high = rows.amax(-1, keepdim=True)
    span = high - low
    largest = torch.maximum(low.abs(), high.abs())
    scale = torch.maximum(span * (1 / 15), largest * (1 / 2048))
    scale = scale.clamp_min(2**-24).half()
    offset = (low / scale.float()).half()
    if not (torch.isfinite(scale).all() and torch.isfinite(offset).all()):
        raise ValueError(
            "weights outside the fp16 domain of the scale and offset: "
            "max |w| <= 2048 * 65504 and a group span <= 15 * 65504"
        )
    codes = (
        torch.round(rows / scale.float() - offset.float())
        .clamp(0, 15)
        .to(torch.uint8)
        .reshape(n, k)
    )
    return codes, scale.squeeze(-1), offset.squeeze(-1)


def quantize_activation(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token symmetric INT8 of ``x`` ``[M, K]``: (codes int8, scale fp16 ``[M]``)."""
    xf = x.float()
    scale = (xf.abs().amax(-1, keepdim=True) * (1 / 127)).clamp_min(2**-24).half()
    codes = torch.round(xf / scale.float()).clamp(-127, 127).to(torch.int8)
    return codes, scale.squeeze(-1)


def make_inputs(
    m: int, n: int, k: int, group_size: int, seed: int = 0, device: str = "cuda"
) -> tuple[torch.Tensor, ...]:
    """The kernel's six operands for one shape, from random activations and weights."""
    generator = torch.Generator(device).manual_seed(seed)
    groups = k // group_size
    codes_w = torch.empty(n, k, dtype=torch.uint8, device=device)
    scale = torch.empty(n, groups, dtype=torch.float16, device=device)
    offset = torch.empty(n, groups, dtype=torch.float16, device=device)
    # In chunks of rows: a whole FP32 weight of the largest shapes does not fit
    # a 16 GB card beside its temporaries.
    for start in range(0, n, 8192):
        stop = min(start + 8192, n)
        w = torch.randn(stop - start, k, device=device, generator=generator) * 0.02
        if start == 0:
            w[: max(1, n // 64), :group_size] = 0.01  # constant groups (span 0)
        codes_w[start:stop], scale[start:stop], offset[start:stop] = quantize_weight(
            w, group_size
        )
        del w
    x = torch.randn(m, k, device=device, generator=generator)
    codes, a_scale = quantize_activation(x)
    group_sum = codes.view(m, -1, group_size).sum(-1, dtype=torch.int32)
    return codes, a_scale, group_sum, pack_codes(codes_w), scale, offset


def reference_rows(args: tuple[torch.Tensor, ...], rows: torch.Tensor) -> torch.Tensor:
    """The exact FP32 result at ``rows``: ``a_scale * sum_g scale * (dot(q, codes) +
    offset * group_sum)``, each group's integer dot exact (columns in chunks)."""
    codes, a_scale, _group_sum, qdata, scale, offset = args
    n, groups = scale.shape
    a = codes[rows].double()
    a = a.view(len(rows), groups, -1)
    asum = a.sum(-1)
    out = torch.empty(len(rows), n, dtype=torch.float32, device=codes.device)
    for start in range(0, n, 8192):
        stop = min(start + 8192, n)
        q = unpack_codes(qdata[start:stop]).double().view(stop - start, groups, -1)
        dot = torch.einsum("mgk,ngk->mng", a, q)
        terms = dot + offset[start:stop].double()[None] * asum[:, None, :]
        y = (terms * scale[start:stop].double()[None]).sum(-1)
        out[:, start:stop] = (y * a_scale[rows].double()[:, None]).float()
    return out


def check_rows(
    actual: torch.Tensor, args: tuple[torch.Tensor, ...], count: int = 32
) -> None:
    """``actual`` finite and within the BF16 bound of the exact result at ``count``
    sampled rows: ``|d| <= 2**-7 |exact| + 2**-12 max |exact|``."""
    m = actual.size(0)
    rows = torch.unique(
        torch.linspace(0, m - 1, min(count, m), device=actual.device).long()
    )
    expected = reference_rows(args, rows)
    got = actual[rows].float()
    bound = expected.abs() * 2**-7 + expected.abs().max() * 2**-12
    # A NaN compares false against the bound: count the non-finite elements.
    bad = int((~((got - expected).abs() <= bound)).sum())
    assert bad == 0, f"{bad} elements outside the BF16 bound of the exact result"


@functools.cache
def triton_kernel() -> helion.Kernel:
    """The same kernel source on Helion's Triton backend (the baseline)."""
    return helion.kernel(
        int4_int8_gemm_cute.fn,
        backend="triton",
        config=TRITON_CONFIG,
        static_shapes=True,
        dot_precision="tf32x3",
        ignore_warnings=[helion.exc.FastMathUnused],
    )


def dequantize(args: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16 activations ``codes * a_scale`` and weights ``(q + offset) * scale``."""
    codes, a_scale, _group_sum, qdata, scale, offset = args
    x = (codes.float() * a_scale.float()[:, None]).to(torch.bfloat16)
    n, groups = scale.shape
    w = torch.empty(n, codes.size(1), dtype=torch.bfloat16, device=codes.device)
    for start in range(0, n, 8192):
        stop = min(start + 8192, n)
        q = unpack_codes(qdata[start:stop]).float().view(stop - start, groups, -1)
        deq = (q + offset[start:stop].float()[..., None]) * scale[start:stop].float()[
            ..., None
        ]
        w[start:stop] = deq.view(stop - start, -1).to(torch.bfloat16)
    return x, w


def baselines(args: tuple[torch.Tensor, ...]) -> list[tuple[str, Callable[[], object]]]:
    """Named zero-argument baseline calls for one shape's inputs."""
    triton = triton_kernel()
    check_rows(triton(*args), args)
    x, w = dequantize(args)
    return [
        ("helion_triton", lambda: triton(*args)),
        ("torch_bf16", lambda: F.linear(x, w)),
    ]


def use_cudagraph() -> bool:
    """Whether main() benchmarks under CUDA graphs (read by pretuned_kernels/run.py)."""
    return True


def correctness_check(shapes: list[tuple[int, int, int, int]] | None = None) -> None:
    """Check the CuTe kernel against the exact result at sampled rows."""
    for m, n, k, group_size in shapes or [
        (256, 512, 1024, 256),
        (128, 384, 1024, 128),
        (128, 384, 512, 32),
    ]:
        args = make_inputs(m, n, k, group_size)
        check_rows(int4_int8_gemm_cute(*args), args)


def main(verbose: bool = True) -> dict:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from _bench import run_sweep

    def make_calls(shape: tuple[int, int, int, int]) -> tuple:
        m, n, k, group_size = shape
        args = make_inputs(m, n, k, group_size)
        check_rows(int4_int8_gemm_cute(*args), args)

        def helion_call() -> None:
            int4_int8_gemm_cute(*args)

        cells = f"{m:>6d}  {n:>7d}  {k:>6d}  {group_size:>4d}"
        return helion_call, baselines(args), cells

    return run_sweep(
        SHAPES,
        make_calls,
        use_cudagraph=use_cudagraph(),
        verbose=verbose,
        shape_header=f"{'M':>6s}  {'N':>7s}  {'K':>6s}  {'gs':>4s}",
    )


if __name__ == "__main__":
    main()
