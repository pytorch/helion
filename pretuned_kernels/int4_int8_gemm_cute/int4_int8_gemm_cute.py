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
The tuned configs and the benchmark sweep cover ``gs = 256``.  The kernel takes
a weight of at least one row: the register-MMA program matches no axis of
extent 0.  ``int4_int8_gemm_cute_dynamic`` (M a runtime size) returns an empty
output for an empty weight or an empty activation (M = 0).

Benchmarked against the same kernel source on Helion's Triton backend (the
fixed config ``block_sizes=[64, 128]``, 4 warps, 3 stages) and against a BF16
cuBLAS ``F.linear`` of the dequantized activations and weights (dequantized
once per shape, outside the timed region).
"""

from __future__ import annotations

import functools
import json
import math
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING
from typing import TypeVar

import torch
import torch.nn.functional as F

import helion
from helion._testing import import_path
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

_T = TypeVar("_T")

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
# The dynamic-M benchmark (``main(dynamic=True)``, ``--dynamic``): each
# projection's weight at M from 5 to 4096.
DYNAMIC_SHAPES = [
    (m, n, k, 256)
    for n, k in ((8704, 6656), (6656, 4096), (6656, 19968), (202048, 6656))
    for m in (5, 64, 128, 300, 1024, 4096)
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
    n = hl.specialize(qdata.size(0))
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
    span of at most ``15 * 65504`` per group, where the fp16 scale and offset
    stay finite; other weights, non-finite ones included, raise ``ValueError``.
    """
    n, k = w.shape
    rows = w.float().reshape(n, k // group_size, group_size)
    low = rows.amin(-1, keepdim=True)
    high = rows.amax(-1, keepdim=True)
    span = high - low
    largest = torch.maximum(low.abs(), high.abs())
    # A NaN fails both comparisons.
    if not ((largest <= 2048 * 65504) & (span <= 15 * 65504)).all():
        raise ValueError(
            "weights outside the fp16 domain of the scale and offset: "
            "max |w| <= 2048 * 65504 and a group span <= 15 * 65504"
        )
    scale = torch.maximum(span * (1 / 15), largest * (1 / 2048))
    scale = scale.clamp_min(2**-24).half()
    offset = (low / scale.float()).half()
    codes = (
        torch.round(rows / scale.float() - offset.float())
        .clamp(0, 15)
        .to(torch.uint8)
        .reshape(n, k)
    )
    return codes, scale.squeeze(-1), offset.squeeze(-1)


def quantize_activation(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token symmetric INT8 of ``x`` ``[M, K]``: (codes int8, scale fp16 ``[M]``).

    Its domain is ``max |x| <= 127 * 65504`` per row, where the fp16 scale stays
    finite; other activations, non-finite ones included, raise ``ValueError``.
    """
    xf = x.float()
    largest = xf.abs().amax(-1, keepdim=True)
    # A NaN fails the comparison.
    if not (largest <= 127 * 65504).all():
        raise ValueError(
            "activations outside the fp16 domain of the scale: max |x| <= 127 * 65504"
        )
    scale = (largest * (1 / 127)).clamp_min(2**-24).half()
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


# Dynamic M: the kernel source with M a runtime size (``static_shapes=False``;
# the body specializes every other size and every stride), one config per range
# of M.  ``_m_ranges_<kernel>_cuda_<arch>.py`` maps a weight shape (N or F, K,
# gs) to ``((last M, config), ..., (None, config))``, ranges in ascending M.


@functools.cache
def m_range_table(name: str, arch: str) -> dict:
    """The M-range table of entry ``name`` for ``arch`` (``"sm120"``), or an
    empty one where none is shipped."""
    path = (
        Path(__file__).resolve().parents[1] / name / f"_m_ranges_{name}_cuda_{arch}.py"
    )
    return import_path(path).M_RANGES if path.exists() else {}


def nearest_m_ranges(
    table: dict, n: int, k: int, group_size: int
) -> tuple[tuple[int | None, dict[str, object]], ...] | None:
    """The M ranges of a weight of N (gate/up: F) rows over K at
    ``group_size``: the table's entry for (N, K, gs), else that of the
    nearest listed (N, K) of the group size (smallest sum of absolute
    log-ratios, a size below 1 counted as 1); None (Helion's default config)
    where the group size has no entry."""
    keys = [key for key in table if key[2] == group_size]
    if not keys:
        return None
    return table[
        min(
            keys,
            key=lambda key: (
                abs(math.log(key[0] / max(n, 1))) + abs(math.log(key[1] / max(k, 1)))
            ),
        )
    ]


def pick_range(ranges: Sequence[tuple[int | None, _T]], m: int) -> _T:
    """The value of the range holding M among ``(last M or None, value)``
    ranges in ascending M, the last one open."""
    for last, value in ranges:
        if last is None or m <= last:
            return value
    raise AssertionError("M ranges must end with an open range")


def select_m_range(
    table: dict, m: int, n: int, k: int, group_size: int
) -> dict[str, object] | None:
    """The config of the range holding M among ``nearest_m_ranges``; None
    (Helion's default config) where the group size has no entry."""
    ranges = nearest_m_ranges(table, n, k, group_size)
    return None if ranges is None else pick_range(ranges, m)


@functools.cache
def device_arch(device_index: int) -> str:
    major, minor = torch.cuda.get_device_capability(device_index)
    return f"sm{major}{minor}"


@functools.cache
def dynamic_kernel(fn: Callable[..., torch.Tensor], config: str) -> helion.Kernel:
    """The CuTe kernel of ``fn`` with M a runtime size at one config (JSON;
    ``null``: Helion's default config): one object per config, whose bindings
    serve every M of their alignment class."""
    settings = json.loads(config)
    return helion.kernel(
        fn,
        backend="cute",
        static_shapes=False,
        dot_precision="tf32x3",
        ignore_warnings=[helion.exc.FastMathUnused],
        config=None if settings is None else helion.Config(**settings),
        autotune_effort="none",
    )


@functools.cache
def range_kernels(
    name: str,
    fn: Callable[..., torch.Tensor],
    arch: str,
    n: int,
    k: int,
    group_size: int,
) -> tuple[tuple[int | None, helion.Kernel], ...]:
    """The dynamic-M kernel of each M range of a weight (``nearest_m_ranges``
    of entry ``name``'s table for ``arch``): ``(last M or None, kernel)``."""
    ranges = nearest_m_ranges(m_range_table(name, arch), n, k, group_size)
    if ranges is None:
        return ((None, dynamic_kernel(fn, "null")),)
    return tuple(
        (last, dynamic_kernel(fn, json.dumps(config, sort_keys=True)))
        for last, config in ranges
    )


def run_dynamic(
    name: str, fn: Callable[..., torch.Tensor], args: tuple[torch.Tensor, ...], n: int
) -> torch.Tensor:
    """Run entry ``name``'s kernel ``fn`` with M a runtime size at the config of
    M's range for its weight of N (gate/up: F) rows (``range_kernels``); an
    empty weight or activation gives an empty output, without a binding (the
    register-MMA program does not match an axis of extent 0)."""
    codes, scale = args[0], args[4]
    m, k = codes.shape
    if m == 0 or n == 0:
        return codes.new_empty((m, n), dtype=torch.bfloat16)
    arch = device_arch(codes.device.index or 0)
    kernels = range_kernels(name, fn, arch, n, k, k // scale.size(1))
    return pick_range(kernels, m)(*args)


def int4_int8_gemm_cute_dynamic(*args: torch.Tensor) -> torch.Tensor:
    """``int4_int8_gemm_cute`` with M a runtime size, at the config of M's
    range for the weight (``range_kernels``)."""
    return run_dynamic(
        "int4_int8_gemm_cute", int4_int8_gemm_cute.fn, args, args[3].size(0)
    )


def check_dynamic_kernel(
    name: str,
    fn: Callable[..., torch.Tensor],
    entry: Callable[..., torch.Tensor],
    inputs: Callable[..., tuple[torch.Tensor, ...]],
    check: Callable[[torch.Tensor, tuple[torch.Tensor, ...]], None],
    n: int,
    k: int,
) -> None:
    """Check entry ``name``'s dynamic-M kernel (of kernel source ``fn``, run
    by ``entry``) against the exact result at sampled rows (``check``) for a
    weight of N (gate/up: F) rows over K: at gs 256 each M at the config of
    its range, on both sides of each edge of the weight's ranges; at gs 128
    and 32, Helion's default config; an empty activation (first, before any
    M of its alignment class binds) or weight gives an empty BF16 output.
    M = 5 and then 37 (one alignment class) must reuse one compiled kernel."""
    arch = device_arch(torch.cuda.current_device())
    ranges = nearest_m_ranges(m_range_table(name, arch), n, k, 256) or ()
    edges = [last for last, _ in ranges if last is not None]
    first = range_kernels(name, fn, arch, n, k, 256)[0][1]
    args = inputs(5, n, k, 256)
    out = entry(*(t[:0] for t in args[:3]), *args[3:])
    assert out.shape == (0, n) and out.dtype == torch.bfloat16, out
    bound: dict = {}
    compiled: list[int] = []
    for m in (5, 37, *sorted({*edges, *(e + 1 for e in edges)})):
        args = inputs(m, n, k, 256)
        check(entry(*args), args)
        if m == 5:
            bound = dict(first._bound_kernels)
            compiled = [len(b._compile_cache) for b in bound.values()]
            assert len(bound) == 1 and compiled == [1], (len(bound), compiled)
        elif m == 37:
            assert first._bound_kernels == bound, "M = 37 bound a new kernel"
            assert [len(b._compile_cache) for b in bound.values()] == compiled
    for group_size in (128, 32):
        for m in (5, 37):
            args = inputs(m, n, k, group_size)
            check(entry(*args), args)
    args = inputs(5, n, k, 256)
    out = entry(*args[:3], *(t[:0] for t in args[3:]))
    assert out.shape == (5, 0) and out.dtype == torch.bfloat16, out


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


def dynamic_correctness_check(n: int = 384, k: int = 1024) -> None:
    """Check the dynamic-M kernel against the exact result at sampled rows
    (``check_dynamic_kernel``)."""
    check_dynamic_kernel(
        "int4_int8_gemm_cute",
        int4_int8_gemm_cute.fn,
        int4_int8_gemm_cute_dynamic,
        make_inputs,
        check_rows,
        n,
        k,
    )


def main(verbose: bool = True, dynamic: bool = False) -> dict:
    """Benchmark the CuTe kernel over ``SHAPES``; with ``dynamic``, the
    dynamic-M kernel at the config of each M's range over ``DYNAMIC_SHAPES``,
    beside the static-M kernel (``helion_static``) and the baselines."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from _bench import run_sweep

    def make_calls(shape: tuple[int, int, int, int]) -> tuple:
        m, n, k, group_size = shape
        args = make_inputs(m, n, k, group_size)
        check_rows(int4_int8_gemm_cute(*args), args)
        others = baselines(args)

        def helion_call() -> None:
            int4_int8_gemm_cute(*args)

        if dynamic:
            check_rows(int4_int8_gemm_cute_dynamic(*args), args)
            others.insert(0, ("helion_static", helion_call))

            def helion_call() -> None:
                int4_int8_gemm_cute_dynamic(*args)

        cells = f"{m:>6d}  {n:>7d}  {k:>6d}  {group_size:>4d}"
        return helion_call, others, cells

    return run_sweep(
        DYNAMIC_SHAPES if dynamic else SHAPES,
        make_calls,
        use_cudagraph=use_cudagraph(),
        verbose=verbose,
        shape_header=f"{'M':>6s}  {'N':>7s}  {'K':>6s}  {'gs':>4s}",
    )


if __name__ == "__main__":
    main(dynamic="--dynamic" in sys.argv)
