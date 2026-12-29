"""K-loop matmuls lowered on 8x8 simdgroup-matrix fragments built in
registers (``metal_matmul="fragment"``, ``metal/fragment_mma.py``).

Each kernel runs once per configuration; its values are checked against
float64 references on the CPU and its MSL for the fragment form: the op is
``simdgroup_multiply_accumulate`` on operand elements each lane computes,
with no ``matmul2d`` and no threadgroup tile.
"""

from __future__ import annotations

import functools
import itertools
import math
import re
import sys
from typing import TYPE_CHECKING
from typing import cast
import unittest
from unittest import mock

import pytest
import torch

import helion
from helion._compiler.metal import bit_windows
from helion._compiler.metal import fragment_mma
from helion._compiler.metal.coop_layout import fast_half_inputs
from helion._compiler.metal.fragment_matmul_heuristic import (
    MetalFragmentMatmulHeuristic,
)
from helion._compiler.metal.mpp_support import mpp_available
from helion._testing import import_example
from helion._testing import pairwise
from helion._testing import skipUnlessBackends
from helion._testing.metal import held_partner_relu
from helion._testing.metal import held_partner_sum
from helion._testing.metal import heuristic_seeds
from helion._testing.metal import run_with_msl
from helion._testing.metal_fragment import GROUPED_KINDS
from helion._testing.metal_fragment import affine_args
from helion._testing.metal_fragment import affine_mm
from helion._testing.metal_fragment import affine_mm_f16
from helion._testing.metal_fragment import affine_reference
from helion._testing.metal_fragment import affine_swiglu_f16
from helion._testing.metal_fragment import batched_k_loop
from helion._testing.metal_fragment import batched_whole_k
from helion._testing.metal_fragment import chained_half
from helion._testing.metal_fragment import chained_rhs
from helion._testing.metal_fragment import combine_chunks
from helion._testing.metal_fragment import e4m3
from helion._testing.metal_fragment import filled
from helion._testing.metal_fragment import fp8_rows
from helion._testing.metal_fragment import fragment_atom
from helion._testing.metal_fragment import fragment_config
from helion._testing.metal_fragment import fragment_transposed
from helion._testing.metal_fragment import grouped_scale_args
from helion._testing.metal_fragment import grouped_scale_attention
from helion._testing.metal_fragment import grouped_scale_attention_2d
from helion._testing.metal_fragment import held_bfloat
from helion._testing.metal_fragment import jagged_args
from helion._testing.metal_fragment import jagged_rows
from helion._testing.metal_fragment import k_from_16
from helion._testing.metal_fragment import matmul2d_copy_repro
from helion._testing.metal_fragment import matmul_softmax
from helion._testing.metal_fragment import matmul_softmax_fast
from helion._testing.metal_fragment import mixed_computed_rhs
from helion._testing.metal_fragment import mixed_dot
from helion._testing.metal_fragment import mixed_pv_attention
from helion._testing.metal_fragment import nvfp4_rows
from helion._testing.metal_fragment import online_rescale
from helion._testing.metal_fragment import online_rescale_ref
from helion._testing.metal_fragment import row_lse
from helion._testing.metal_fragment import seeded_rhs
from helion._testing.metal_fragment import swiglu_reference
from helion._testing.metal_fragment import two_groups
from helion._testing.metal_fragment import two_range_attention
from helion._testing.metal_fragment import two_range_reference
from helion._testing.metal_fragment import two_shared_rhs
from helion._testing.metal_fragment import views_epilogue
from helion.autotuner.config_generation import ConfigGeneration
from helion.autotuner.finite_search import FiniteSearch
import helion.language as hl

if TYPE_CHECKING:
    from helion.autotuner.benchmark_provider import BenchmarkResult
    from helion.autotuner.config_spec import ConfigSpec
    from helion.runtime.kernel import BoundKernel

DEVICE = "mps"
#: The few-row affine cases.  The few-row form takes 4- or 8-bit codes over
#: whole K tiles, both at once, so its cases pair each of those bit widths
#: with every group (one, two or four per K tile of 128) and every row count
#: (1 and 4 pad x's 8-column fragment, 16 takes two); the cases that keep x
#: computed, 5- and 6-bit codes (which straddle words) and a K tail (masked
#: loads), pair their own groups with the row counts.
_FEW_ROWS = [
    *(
        (bits, group, rows, False)
        for bits, group, rows in pairwise(
            bits=(4, 8), group=(32, 64, 128), rows=(1, 4, 8, 16)
        )
    ),
    *((bits, 128, rows, False) for bits, rows in ((5, 1), (5, 16), (6, 4), (6, 8))),
    *((4, group, rows, True) for group, rows in ((32, 8), (64, 4))),
]
F32 = torch.float32
S = {"backend": "metal", "static_shapes": True}

# jagged_rows' lhs load when it runs unconditionally: at its row moved inside
# the tensor (``fragment_mma.INSIDE_LOAD``), not at element 0 of the whole
# offset when the row is masked off.
_MOVED_ROW = (
    r"_helion_masked\(a_packed\[\(\(static_cast<int>\(\(\(\(\w+ \+ _e_m\) < 0\) \? 0 : "
)
_WHOLE_OFFSET = r"a_packed\[[^\]]*: 0\)\]"

# Metal kernels on macOS only: other backends' suites skip the module.
pytestmark = [
    pytest.mark.skipif(sys.platform != "darwin", reason="Metal tests require macOS"),
    skipUnlessBackends(["metal"]),
]
_requires_mps = unittest.skipUnless(
    sys.platform == "darwin" and torch.backends.mps.is_available(),
    "requires a Metal GPU",
)


def _run(
    kernel: helion.Kernel, args: tuple[object, ...], config: helion.Config
) -> tuple[torch.Tensor, str]:
    """Compile and run ``kernel`` at ``config``; its output and its MSL."""
    out, _, msl = run_with_msl(kernel, args, config)
    return cast("torch.Tensor", out), msl


def _whole_masks(test: unittest.TestCase) -> None:
    """A dequantized weight whose N and K tiles are whole, which builds its
    masks true (``fragment_mma.whole_masks``), and with a tail along N or
    K, which keeps them, on the GPU against float64 with the weight
    rounded to half: 4-bit codes at N = 128 and K = 512 in tiles of 64 and
    32 and at N = 96, and 6-bit codes, which straddle words, at K = 576 in
    tiles of 128; and over whole tiles at ``range_num_stages=2``, whose K
    loop loads the weight's words a tile early, 4- and 6-bit."""
    for bits, group, rows, n, k, blocks, stages in (
        (4, 32, 40, 128, 512, [32, 64, 32], 0),
        (4, 32, 40, 96, 512, [32, 64, 32], 0),
        (6, 64, 40, 128, 576, [32, 64, 128], 0),
        (4, 32, 40, 128, 512, [32, 64, 32], 2),
        (6, 128, 40, 128, 512, [32, 64, 64], 2),
    ):
        with test.subTest(bits=bits, n=n, k=k, stages=stages):
            args = affine_args(bits, group, rows, n, k, DEVICE)
            config = fragment_config(blocks, range_num_stages=[stages])
            out, msl = _run(affine_mm_f16, args, config)
            if stages and bits == 4:
                # The weight's words load a tile early (whole tiles); a code
                # that straddles words reads its next word clamped, which no
                # load issued early holds.
                test.assertRegex(msl, r"auto _early_\d+_next = w\[")
            torch.testing.assert_close(
                out.cpu().double(),
                affine_reference(args, torch.float16),
                atol=2e-3,
                rtol=2e-3,
            )


def _partner_held_values(test: unittest.TestCase) -> None:
    """``held_partner_sum`` and ``held_partner_relu`` on the GPU, on the atom
    the test class sets, against float64: values held over one accumulator
    that read its partner, and a loop that reads a partner's held value."""
    gen = torch.Generator().manual_seed(4)
    x, y, z = (
        torch.randn(*shape, generator=gen).to(DEVICE, torch.float16)
        for shape in ((32, 64), (64, 128), (64, 128))
    )
    a, b = (x.cpu().double() @ w.cpu().double() for w in (y, z))
    cases = (
        (held_partner_sum, (a + b, 2 * (a + b), a.sum(-1))),
        (held_partner_relu, (torch.relu(b), a + 2 * torch.relu(b), a.sum(-1))),
    )
    for kernel, refs in cases:
        with test.subTest(kernel=kernel.name):
            outs, _, msl = run_with_msl(kernel, (x, y, z), fragment_config([32, 32]))
            test.assertNotIn("_mpp_mat", msl)
            for out, ref in zip(
                cast("tuple[torch.Tensor, ...]", outs), refs, strict=True
            ):
                torch.testing.assert_close(
                    out.cpu().double(), ref, atol=1e-3, rtol=1e-3
                )


def _partner_epilogue(test: unittest.TestCase) -> None:
    """``affine_swiglu_f16`` on the GPU against its float64 reference, on the
    atom the test class sets, its MSL free of Scalar-layout materializations:
    4-bit codes over 8 rows, 5-bit over 16 with SIMD groups splitting the K
    loop, 6-bit over 8 at a K tile of 64 split over 8 SIMD groups, and 4-bit
    over 40 rows (an M tail)."""
    cases = (
        (4, 32, 8, [16, 16, 128], 4),
        (5, 32, 16, [16, 32, 128], 8),
        (6, 128, 8, [16, 16, 64], 8),
        (4, 32, 40, [32, 32, 128], 4),
    )
    for bits, group, rows, blocks, warps in cases:
        args = affine_args(bits, group, rows, 128, 512, DEVICE)
        ref = swiglu_reference(args)
        config = fragment_config(blocks, num_threads=[1, 1, 32], num_warps=warps)
        with test.subTest(bits=bits, rows=rows, blocks=blocks, warps=warps):
            out, msl = _run(affine_swiglu_f16, args, config)
            test.assertNotIn("_mpp_mat", msl)
            err = (out.cpu().double() - ref).abs().max() / ref.abs().max()
            test.assertLess(err.item(), 2e-3)


#: ``two_range_attention``'s configs on the GPU: over 1 and 2 SIMD groups,
#: and staged, loaded a tile ahead or not.
_TWO_RANGE_KNOBS: tuple[dict[str, object], ...] = (
    {},
    {"metal_fragment_row_split": 2},
    {"metal_fragment_stage": True},
    {"metal_fragment_stage": True, "range_num_stages": [2, 2]},
)


def _two_ranges(test: unittest.TestCase, knobs: tuple[dict[str, object], ...]) -> None:
    """``two_range_attention`` on the GPU at tiles of 32 under each of
    ``knobs``, half inputs, against its float64 reference: the second
    loop's accumulator copied from the first's in registers."""
    args = tuple(
        torch.randn(*shape, device=DEVICE, dtype=torch.float16)
        for shape in ((2, 32, 64), (2, 80, 64), (2, 80, 64), (2, 48, 64), (2, 48, 64))
    )
    ref = two_range_reference(*args)
    for extra in knobs:
        with test.subTest(**extra):
            config = fragment_config([32, 32, 32], **extra)
            out, msl = _run(two_range_attention, args, config)
            torch.testing.assert_close(out.cpu().double(), ref, atol=1e-2, rtol=1e-2)
            test.assertRegex(msl, r"\n\s*(\w+)\[0\] = acc\[0\];")


#: The grouped-scale attention cases Metal's compiler got wrong without
#: each workaround (``fragment_mma.MMA_FENCE``), and a half one
#: (:func:`_grouped_scales`): (2-D, key tile, codes of ``GROUPED_KINDS``, V
#: the same tensors as K, keys, dtype).
_GROUPED = [
    # The reported kernel: the 16x16 atom's copies at constant indices.
    (False, 64, "bytes", False, 4096, torch.bfloat16),
    # The 8x8 atom's MMA fences.
    (False, 64, "pairs", False, 4096, torch.bfloat16),
    # The 16x16 atom's selects in float.
    (True, 128, "nibbles", False, 4096, torch.bfloat16),
    (True, 64, "nibbles", False, 4000, torch.float16),
]

#: More grouped-scale attention cases, all pairs of: the 2-D (``addmm``) or
#: 3-D (``baddbmm``) form; a key tile of one, two or four 32-deep steps of
#: P @ V; each of ``GROUPED_KINDS``; V the same tensors as K (whose loads
#: then stay conditional, ``msl_ast_walker.select_masked_loads``) or not;
#: and keys a whole number of key tiles per chunk (4096) or not (4000, a K
#: tail whose selects mask some keys).
_GROUPED_PAIRS = [
    (two_d, tile, kind, same, keys, torch.bfloat16)
    for two_d, tile, kind, same, keys in pairwise(
        two_d=(False, True),
        tile=(32, 64, 128),
        kind=GROUPED_KINDS,
        same=(False, True),
        keys=(4096, 4000),
    )
]


def _grouped_scales(
    test: unittest.TestCase,
    cases: list[tuple[bool, int, str, bool, int, torch.dtype]],
) -> list[tuple[torch.dtype, str]]:
    """Flash-decoding partials over K and V dequantized per head-dim
    element, each element's scale gathered through a loaded index row
    (``grouped_scale_attention``), against float64; each case's dtype and
    MSL.  Metal's compiler computed some bfloat ones wrong from right MSL
    until fragment runs made their bfloat selects in float and runs of
    bfloat fragments over a computed operand copied their elements at
    constant indices and fenced their MMAs (``fragment_mma.MMA_FENCE``)."""
    msls = []
    for two_d, tile, kind, same, keys, dtype in cases:
        with test.subTest(
            two_d=two_d, tile=tile, kind=kind, same=same, keys=keys, dtype=dtype
        ):
            args, ref = grouped_scale_args(keys, kind, same, dtype, DEVICE)
            kernel = grouped_scale_attention_2d if two_d else grouped_scale_attention
            blocks = [16, tile] if two_d else [1, 16, tile]
            code = GROUPED_KINDS.index(kind)
            (o, lse), _, msl = run_with_msl(
                kernel, (*args, 8, code), fragment_config(blocks)
            )
            out = combine_chunks(cast("torch.Tensor", o), cast("torch.Tensor", lse))
            err = ((out - ref).abs().max() / ref.abs().max()).item()
            test.assertLess(err, 2e-2)
            msls.append((dtype, msl))
    return msls


@helion.kernel(backend="metal", static_shapes=False)
def dequant_rows(x: torch.Tensor, wq: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """x @ W.T for any number of rows of x, W 4-bit (element k is nibble
    k % 8 of word k // 8, scaled per 32 elements)."""
    m = x.size(0)
    k = hl.specialize(x.size(1))
    n = hl.specialize(wq.size(0))
    hl.specialize(x.stride())
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            words = wq[tile_n, tile_k.index // 8]
            nib = (words >> ((tile_k.index % 8) * 4)[None, :]) & 0xF
            w = (nib.to(F32) - 8.0) * s[tile_n, tile_k.index // 32]
            acc = torch.addmm(acc, x[tile_m, tile_k], w.T.to(x.dtype))
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(**S)
def transposed_views(x: torch.Tensor, yt: torch.Tensor) -> torch.Tensor:
    """hl.dot of views of x and of yt's transpose (no unit stride along N)."""
    m, k = x.size()
    n = yt.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], yt[tile_n, tile_k].T, acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(**S)
def computed_both(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Both operands computed; the accumulator seeded from c, and scaled
    before each K step's op (an in-place update)."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = c[tile_m, tile_n].to(F32)
        for tile_k in hl.tile(k):
            acc = acc * 0.5
            a = (x[tile_m, tile_k].to(F32) * 2.0).to(x.dtype)
            b = (y[tile_k, tile_n].to(F32) + 1.0).to(x.dtype)
            acc = torch.addmm(acc, a, b)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(**S)
def computed_lhs(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A computed lhs beside a view rhs: the accumulator is not transposed."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, torch.sigmoid(x[tile_m, tile_k]), y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(**S)
def broadcast_lhs(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """x's K dim of size 1, broadcast over y's K tiles."""
    m = x.size(0)
    k, n = y.size()
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(**S)
def dot_computed_lhs(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """hl.dot of a computed lhs and a view rhs."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            acc = hl.dot(torch.sigmoid(x[tile_m, tile_k]), y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(**S)
def whole_k_dot(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """hl.dot over a ':' K, outside any K loop."""
    m, _ = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = hl.dot(x[tile_m, :], y[:, tile_n], out_dtype=F32)
    return out


@helion.kernel(**S)
def hoisted_reciprocal(
    x: torch.Tensor, y: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    """``1 / (x + b) @ y`` over N tiles: the computed lhs reads only values
    loaded before the N loop, so ``metal_fragment_hoist`` builds it once."""
    m, _ = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m in hl.tile(m):
        rows = x[tile_m, :]
        bias = b[()]
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = hl.dot(torch.reciprocal(rows + bias), y[:, tile_n])
    return out


@helion.kernel(**S)
def running_sums(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """out[b] = x[0] @ y[0] + ... + x[b] @ y[b]: an accumulator an outer
    loop carries from one K loop to the next, stored after each."""
    nb, m, k = x.size()
    n = y.size(2)
    out = torch.empty([nb, m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for b in hl.grid(nb):
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, x[b, tile_m, tile_k], y[b, tile_k, tile_n])
            out[b, tile_m, tile_n] = acc
    return out


@helion.kernel(**S)
def two_k_loops(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """x @ y + 1 and z @ w: two K loops one after the other, the first's
    accumulator starting from 1, each result stored."""
    m, k = x.size()
    n = y.size(1)
    k2 = z.size(1)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    out2 = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        a = hl.full([tile_m, tile_n], 1.0, dtype=F32)
        for tile_k in hl.tile(k):
            a = torch.addmm(a, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = a
        b = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k2):
            b = torch.addmm(b, z[tile_m, tile_k], w[tile_k, tile_n])
        out2[tile_m, tile_n] = b
    return out, out2


def _nibbles(wq: torch.Tensor, k: int, bits: int) -> torch.Tensor:
    """The codes of words ``wq`` as integers, code ``i`` of word ``i * bits //
    32`` at bit ``(i * bits) % 32``."""
    per = 32 // bits
    shifts = torch.arange(per, device=wq.device) * bits
    codes = (wq.long()[..., None] >> shifts) & ((1 << bits) - 1)
    return codes.reshape(wq.size(0), k)


def _mm_t(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``x @ w.T`` in float64 on the CPU."""
    return x.cpu().double() @ w.cpu().double().T


@functools.cache
def _quantized(
    fmt: str, m: int, n: int, k: int
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    """Arguments of the ``fmt`` kernel and its float64 reference, once per
    shape."""
    torch.manual_seed(0)
    x = torch.randn(m, k, device=DEVICE).to(torch.bfloat16)
    if fmt == "int4":
        wq = torch.randint(
            -(2**31), 2**31 - 1, (n, k // 8), device=DEVICE, dtype=torch.int32
        )
        s = torch.rand(n, k // 32, device=DEVICE) + 0.5
        w = (_nibbles(wq, k, 4) - 8.0) * s.repeat_interleave(32, 1)
        return (x, wq, s), _mm_t(x, w.to(torch.bfloat16))
    if fmt == "nvfp4":
        wq = torch.randint(
            -(2**31), 2**31 - 1, (n, k // 8), device=DEVICE, dtype=torch.int32
        )
        s = torch.randint(0, 0x60, (n, k // 16), device=DEVICE, dtype=torch.uint8)
        codes = _nibbles(wq, k, 4)
        mag = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=DEVICE)
        q = mag[codes & 7] * torch.where(codes & 8 != 0, -1.0, 1.0)
        w = q * e4m3(s.to(torch.int32)).repeat_interleave(16, 1)
        return (x, wq, s), _mm_t(x, w.to(torch.bfloat16)).to(torch.bfloat16)
    assert fmt == "fp8"
    wq = torch.randint(
        -(2**31), 2**31 - 1, (n, k // 4), device=DEVICE, dtype=torch.int32
    )
    codes = _nibbles(wq, k, 8)
    # Finite E4M3 codes only: 0x7F and 0xFF are NaN.
    codes = torch.where((codes & 0x7F) == 0x7F, 0, codes)
    wq = (codes.reshape(n, k // 4, 4) << (torch.arange(4, device=DEVICE) * 8)).sum(-1)
    wq = wq.to(torch.int64).where(wq < 2**31, wq - 2**32).to(torch.int32)
    s = torch.randint(120, 130, (n, k // 32), device=DEVICE, dtype=torch.uint8)
    sc = torch.pow(2.0, s.float() - 127).repeat_interleave(32, 1)
    w = (e4m3(codes.to(torch.int32)) * sc).to(torch.bfloat16)
    return (x, wq, s), _mm_t(x, w)


#: The int4_gemm example's kernel on Metal: its rhs unpacks two 4-bit codes
#: to a byte along K, a K held as per-thread parts (``factored_dims``).
int4_gemm_metal = helion.kernel(import_example("int4_gemm").matmul_bf16_int4.fn, **S)


@functools.cache
def _int4_args(
    m: int, k: int, n: int
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """int4_gemm's bf16 activation and its codes packed two to a byte along
    K ([K / 2, N], the even k in the low nibble), with every code in [-8, 7],
    and their float64 product, once per shape."""
    gen = torch.Generator().manual_seed(0)
    a = torch.randn(m, k, generator=gen).to(torch.bfloat16)
    w = torch.randint(-8, 8, (k, n), generator=gen, dtype=torch.int32)
    pairs = w.to(torch.int8).reshape(k // 2, 2, n)
    b = ((pairs[:, 0] & 0xF) | (pairs[:, 1] << 4)).to(torch.int8)
    ref = a.double() @ w.double()
    return (a.to(DEVICE), b.to(DEVICE)), ref


def _factored_k(test: unittest.TestCase, nax: bool) -> None:
    """int4_gemm's K held as per-thread parts on fragments, on the GPU
    against float64: under a K split (``num_warps=2``), loading a tile ahead
    (``range_num_stages=2``), with tails along M (5 rows of a 16-row tile),
    N (48 in tiles of 32) and K (96, K tiles of 64).  The accumulator is not
    transposed (``fragment_mma.transposed``); on the 16x16 atom, a lane's B
    rows are the two codes of one byte (``FragmentAtom.side_decls``'
    ``kperm``)."""
    for m, k, n, blocks, knobs in (
        (16, 256, 64, [32, 16, 32], {}),
        (16, 256, 64, [16, 16, 32], {"num_warps": 2}),
        (16, 256, 64, [16, 16, 32], {"range_num_stages": [2]}),
        (5, 128, 48, [16, 16, 32], {"num_warps": 2}),
        (16, 96, 64, [32, 16, 32], {}),
    ):
        with test.subTest(m=m, k=k, n=n, blocks=blocks, **knobs):
            args, ref = _int4_args(m, k, n)
            out, msl = _run(int4_gemm_metal, args, fragment_config(blocks, **knobs))
            torch.testing.assert_close(out.cpu().double(), ref, atol=1e-2, rtol=1e-2)
            test.assertFalse(fragment_transposed(msl))
            test.assertEqual("2 * _fm + ((_fi >> 2) & 1)" in msl, nax)
            test.assertEqual("_nax_op.run(_nax_a, _nax_b, _nax_c);" in msl, nax)


@helion.kernel(**S)
def signed_zero_rows(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The reciprocal of the accumulator's row max and row min, with its
    column 0 negated, added to every element."""
    m, k = x.size()
    n = y.size(1)
    hi = torch.empty([m, n], dtype=F32, device=x.device)
    lo = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        s = torch.where(tile_n.index[None, :] == 0, -acc, acc)
        hi[tile_m, tile_n] = acc + torch.reciprocal(torch.amax(s, dim=1))[:, None]
        lo[tile_m, tile_n] = acc + torch.reciprocal(torch.amin(s, dim=1))[:, None]
    return hi, lo


#: :func:`signed_zero_rows` under ``fast_math``, whose lanes' folds keep
#: the tie-break of +0 and -0 (``fragment_lines.FAST_LANE_COMBINE``).
signed_zero_rows_fast = helion.kernel(signed_zero_rows.fn, **S, fast_math=True)


@_requires_mps
class TestFragmentMma(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        # The 8x8 form these tests check, on every Apple GPU; the M5's 16x16
        # atom has its own (TestFragmentNax).
        self.enterContext(fragment_atom(False))

    def _assert_fragments(self, msl: str, transposed: bool | None = None) -> None:
        """The op is MMAs on register fragments: no matmul2d, no threadgroup
        memory, no barrier."""
        self.assertIn("simdgroup_multiply_accumulate(", msl)
        self.assertIn("[[thread_index_in_simdgroup]]", msl)
        self.assertNotIn("matmul2d", msl)
        self.assertNotIn("metal_tensor", msl)
        self.assertNotIn("threadgroup_barrier", msl)
        self.assertNotRegex(msl, r"\bthreadgroup \w+ ")
        if transposed is not None:
            self.assertEqual(fragment_transposed(msl), transposed)

    def _close(self, out: torch.Tensor, ref: torch.Tensor, tol: float = 1e-2) -> None:
        torch.testing.assert_close(out.cpu().double(), ref.double(), atol=tol, rtol=tol)

    def test_two_ranges(self) -> None:
        """Attention over two key ranges in turn (``two_range_attention``):
        the second range's loop starts from the first's accumulator, row
        max and sum, both ranges with a tail (80 and 48 keys in tiles of
        32), over 1 and 2 SIMD groups, and with k and v from threadgroup
        tiles that the two loops share, loaded a tile ahead or not."""
        _two_ranges(self, _TWO_RANGE_KNOBS)

    def test_grouped_scales(self) -> None:
        """:func:`_grouped_scales` on the 8x8 atom: an MMA fence before
        each step's MMAs of bfloat fragments over a computed operand, which
        the 3-D kernel over nibbles with a scale and bias per group, at
        tile 64, needs."""
        for dtype, msl in _grouped_scales(self, _GROUPED):
            self._assert_fragments(msl)
            self.assertEqual(
                "simdgroup_barrier(mem_flags::mem_none);" in msl,
                dtype == torch.bfloat16,
            )

    @pytest.mark.slow
    def test_grouped_scales_pairs(self) -> None:
        """:func:`_grouped_scales` over ``_GROUPED_PAIRS`` on the 8x8 atom."""
        _grouped_scales(self, _GROUPED_PAIRS)

    def test_jagged_rows(self) -> None:
        """A jagged grouped GEMM (``jagged_rows``): groups of 37, 0, 64 and
        29 rows, so tiles straddle a group's end and the last passes the
        tensor's; N and K have tails.  Masked loads read at each masked
        position moved inside its dim (``INSIDE_LOAD``), not at element 0
        of the whole offset, and select 0, over 1 and 2 SIMD groups of
        rows."""
        args, ref = jagged_args((37, 0, 64, 29), 72, 40, torch.float16, DEVICE)
        for split in (1, 2):
            with self.subTest(row_split=split):
                config = fragment_config(
                    [32, 32, 16],
                    metal_fragment_row_split=split,
                    loop_orders=[[2, 0, 1]],
                )
                out, msl = _run(jagged_rows, args, config)
                self._close(out, ref)
                self._assert_fragments(msl)
                self.assertRegex(msl, _MOVED_ROW)
                self.assertNotRegex(msl, _WHOLE_OFFSET)

    def test_dequant_rows(self) -> None:
        """int4 weights decoded into the rhs, the computed operand, with M
        dynamic (rows past m masked by the stores) and K on lanes or on
        threads; the accumulator is transposed so the weights are the
        MMA's A."""
        for m, config in (
            (5, fragment_config([16, 16, 32], [1, 1, 32])),
            (11, fragment_config([16, 16, 64])),
            (8, fragment_config([16, 16, 128], [1, 1, 32])),
        ):
            with self.subTest(m=m, config=config):
                args, ref = _quantized("int4", m, 64, 256)
                out, msl = _run(dequant_rows, args, config)
                self._close(out, ref)
                self._assert_fragments(msl, transposed=True)
        # Bound to static shapes, its unmasked words and scales load a K tile
        # early under 2 stages; of its decode, ``(q - 8) * scale``, the code's
        # conversion is a 16-entry lookup and the scale per group stays
        # computed.
        static = helion.kernel(dequant_rows.fn, backend="metal", static_shapes=True)
        args, ref = _quantized("int4", 8, 64, 256)
        config = fragment_config(
            [16, 16, 64],
            [1, 1, 512],
            range_num_stages=[2],
            metal_tabulate_max_entries=16,
        )
        out, msl = _run(static, args, config)
        self._close(out, ref)
        self.assertRegex(msl, r"auto _early_\d+_next = wq\[")
        self.assertRegex(msl, r"auto _early_\d+_next = s\[")
        self.assertIn("constant float _helion_table_0[16] = {", msl)
        self.assertNotIn("_helion_table_1", msl)

    def test_factored_k(self) -> None:
        """int4_gemm's two codes to a byte along K (:func:`_factored_k`) on
        the 8x8 atom."""
        _factored_k(self, nax=False)

    def test_rows_past_end(self) -> None:
        """Rows past M's end and columns past N's read at their tile's first
        and are never stored (``test_metal_fragment_rows``): computed
        operands (and the float32 views half operands round) with tails
        along M, N and K, also split over two SIMD groups, and 4 rows of a
        dequantizing matmul's 8-row tile."""
        # bfloat inputs cast to half stay computed operands; float32 ones are
        # the views they round (``test_metal_narrowed_operands``).
        for dtype, num_warps in itertools.product(
            (torch.bfloat16, torch.float32), (1, 2)
        ):
            with self.subTest(dtype=dtype, num_warps=num_warps):
                x = torch.randn(13, 40, device=DEVICE).to(dtype)
                y = torch.randn(40, 20, device=DEVICE).to(dtype)
                ref = x.half().cpu().double()[:, 16:] @ y.half().cpu().double()[16:]
                config = fragment_config([16, 16, 16], num_warps=num_warps)
                out, msl = _run(k_from_16, (x, y), config)
                self._close(out, ref)
                if dtype == torch.bfloat16:
                    self.assertIn("_clamped_indices_0", msl)
        (xq, wq, s), ref = _quantized("nvfp4", 8, 48, 256)
        out, msl = _run(
            nvfp4_rows, (xq[:4], wq, s), fragment_config([8, 16, 64], [1, 1, 512])
        )
        self._close(out, ref[:4])
        self.assertRegex(msl, r"\? \(offset_\d+ \+ _e_m\) : offset_\d+\)")

    def test_nvfp4(self) -> None:
        """nvfp4 codes through half bits and a bitcast (view(dtype)), E4M3
        scales, at 8 rows and at one (decode)."""
        (x, wq, s), ref = _quantized("nvfp4", 8, 48, 256)
        out, msl = _run(
            nvfp4_rows, (x[:1], wq, s), fragment_config([1, 16, 64], [1, 1, 512])
        )
        self._close(out, ref[:1])
        self._assert_fragments(msl, transposed=True)
        # The row's block of 1 grows to the B fragment's 8 columns, which the
        # element loops skip past the block.
        self.assertIn("if (_e_m < 1 && _e_n < 16) {", msl)
        knobs = {"metal_tabulate_max_entries": 16, "range_num_stages": [2]}
        config = fragment_config([16, 16, 64], [1, 1, 512], **knobs)
        out, msl = _run(nvfp4_rows, (x, wq, s), config)
        self._close(out, ref)
        self._assert_fragments(msl, transposed=True)
        # The steps are unrolled and each element's word and scale indices
        # folded over the K tile's offset, a multiple of 64.  A lane's K
        # positions are one run of 16 (column j of step s is K 8 * j + s), so
        # over all 8 steps it reads two words, offset / 8 + fn and the next,
        # and no division is left in the operand loops (the two left compute
        # the grid).  The indices stay ints, as the signed tile index is.
        words = set(re.findall(r"= static_cast<int>\((\(.*offset_\d+ / 8.*\))\);", msl))
        self.assertEqual(
            {w.replace(re.findall(r"offset_\d+", w)[0], "o") for w in words},
            {"(_fn + (o / 8))", "((_fn + (o / 8)) + 1)"},
        )
        self.assertEqual(msl.count("c10::metal::floor_divide"), 2)
        # The code's decode, from its nibble, is a lookup in a 16-entry table
        # (metal_tabulate_max_entries=16; none without it).
        self.assertIn("constant float _helion_table_0[16] = {", msl)
        self.assertRegex(msl, r"= _helion_table_0\[v_\d+\];")
        # With 2 stages the K loop loads each word, scale and x element a
        # tile early: for the first tile before the loop, for the next at
        # its top.
        self.assertRegex(msl, r"auto _early_0_next = wq\[")
        self.assertRegex(msl, r"if \(offset_\d+ \+ 64 < 256\) \{")
        self.assertRegex(msl, r"auto words = _early_\d+;")
        # x is loaded unmasked, so a tile early too: every tile of M and K
        # lies inside its extent.
        self.assertRegex(msl, r"_early_\d+_next = x\[_fm \* 8 \+ _fn \* 256 \+")
        # Without the keys the loads stay in the operand loop, re-run per
        # element at the element's K, and there is no table.
        _, msl = _run(
            nvfp4_rows, (x, wq, s), fragment_config([16, 16, 64], [1, 1, 512])
        )
        self.assertNotIn("_early", msl)
        self.assertNotIn("_helion_table", msl)
        # Each element at its lane base plus its constant
        # (``element_offsets``): the first element's constant is 0.
        self.assertRegex(
            msl,
            r"\bx\[\(\(static_cast<int>\(\(offset_\d+ \+ static_cast<int>\(_fn\)\)\) "
            r"\* 256\) \+ static_cast<int>\(\(offset_\d+ \+ "
            r"static_cast<int>\(\(8 \* _fm\)\)\)\)\)\]",
        )

    def test_fp8(self) -> None:
        """mxfp8 codes and E8M0 scales through hl.dot; a K tail (K = 224 in
        tiles of 64) masks the computed operand past the live length.  In
        tiles of 16, a tile is half a scale group: a lane's scale index
        folds to one floor term of its K run and the tile's offset, a
        multiple of 16 only."""
        args, ref = _quantized("fp8", 8, 40, 224)
        out, msl = _run(fp8_rows, args, fragment_config([16, 16, 64]))
        self._close(out, ref)
        self._assert_fragments(msl, transposed=True)
        self.assertRegex(msl, r"_e_k < \(end_\d+ - offset_\d+\)\) \? ")
        self.assertNotIn("_helion_table", msl)
        # A byte's decode takes a 256-entry table, and a 16-entry cap keeps it.
        for cap, table in ((16, False), (256, True)):
            with self.subTest(cap=cap):
                config = fragment_config([16, 16, 64], metal_tabulate_max_entries=cap)
                out, msl = _run(fp8_rows, args, config)
                self._close(out, ref)
                self.assertEqual("constant float _helion_table_0[256]" in msl, table)
        # Under 2 stages the K tail's loads, all masked, stay in their tile.
        out, msl = _run(
            fp8_rows, args, fragment_config([16, 16, 64], range_num_stages=[2])
        )
        self._close(out, ref)
        self.assertNotIn("_early", msl)
        # Without a tail the words, scales and x load a tile early, beside a
        # 256-entry table: neither mechanism keys on one format.
        args, ref = _quantized("fp8", 8, 48, 256)
        config = fragment_config(
            [16, 16, 64],
            [1, 1, 512],
            range_num_stages=[2],
            metal_tabulate_max_entries=256,
        )
        out, msl = _run(fp8_rows, args, config)
        self._close(out, ref)
        self.assertRegex(msl, r"auto _early_\d+_next = wq\[")
        self.assertIn("constant float _helion_table_0[256]", msl)
        out, msl = _run(fp8_rows, args, fragment_config([16, 16, 16]))
        self._close(out, ref)
        self.assertRegex(
            msl, r"= static_cast<int>\(\(\(\(_fn \* 2\) \+ offset_\d+\) / 32\)\);"
        )

    def test_views(self) -> None:
        """Both operands views with tails along M, N and K (M = 13, N = 20,
        K = 40 in tiles of 16), clamped past M's and N's extents and masked
        past K's, with a stored epilogue reading a bias, also over one row;
        and a view of a transposed tensor."""
        x = torch.randn(13, 40, device=DEVICE, dtype=torch.float16)
        y = torch.randn(40, 20, device=DEVICE, dtype=torch.float16)
        bias = torch.randn(20, device=DEVICE)
        ref = torch.relu(x.cpu().double() @ y.cpu().double() + bias.cpu().double())
        out, msl = _run(views_epilogue, (x, y, bias), fragment_config([16, 16, 16]))
        self._close(out, ref)
        self._assert_fragments(msl, transposed=False)
        # One row: its block of 1 grows to an 8-row fragment, whose rows past
        # the block the element loops skip.
        out, msl = _run(views_epilogue, (x[:1], y, bias), fragment_config([1, 16, 16]))
        self._close(out, ref[:1])
        self._assert_fragments(msl, transposed=False)
        self.assertIn("if (_e_m < 1 && _e_n < 16) {", msl)
        yt = torch.randn(24, 40, device=DEVICE, dtype=torch.float16)
        out, msl = _run(transposed_views, (x, yt), fragment_config([16, 16, 16]))
        self._close(out, x.cpu().double() @ yt.cpu().double().T)
        self._assert_fragments(msl, transposed=False)
        # A dim of size 1 broadcasts: K, and K and M alike.
        for rows in (13, 1):
            with self.subTest(broadcast_rows=rows):
                x1 = torch.randn(rows, 1, device=DEVICE, dtype=torch.float16)
                out, msl = _run(broadcast_lhs, (x1, y), fragment_config([16, 16, 16]))
                ref = x1.cpu().double().expand(rows, 40) @ y.cpu().double()
                self._close(out, ref)
                self._assert_fragments(msl, transposed=False)

    def test_computed_both(self) -> None:
        """Both operands computed, the accumulator seeded from a tensor
        (staged, then read into the fragments between barriers) and updated
        in place before each op."""
        x = torch.randn(16, 48, device=DEVICE, dtype=torch.float16)
        y = torch.randn(48, 24, device=DEVICE, dtype=torch.float16)
        c = torch.randn(16, 24, device=DEVICE)
        out, msl = _run(computed_both, (x, y, c), fragment_config([16, 16, 16]))
        acc = c.cpu().double()
        a, b = x.cpu().double() * 2, y.cpu().double() + 1
        for k0 in range(0, 48, 16):
            acc = acc * 0.5 + a[:, k0 : k0 + 16] @ b[k0 : k0 + 16]
        self._close(out, acc)
        self.assertIn("simdgroup_multiply_accumulate(", msl)
        self.assertNotIn("matmul2d", msl)
        # A seed of a transposed accumulator, also over one row (the row's
        # block of 1 grows to 8 columns of the fragments).
        y = torch.randn(48, 16, device=DEVICE, dtype=torch.float16)
        for rows, config in (
            (16, fragment_config([16, 16, 16])),
            (1, fragment_config([1, 16, 16])),
        ):
            with self.subTest(rows=rows):
                args = (x[:rows], y, c[:rows, :16])
                out, msl = _run(seeded_rhs, args, config)
                ref = c[:rows, :16].cpu().double() + x[:rows].cpu().double() @ (
                    y.cpu().double() * 2
                )
                self._close(out, ref)
                self.assertRegex(msl, r"int _e_n = 8 \* \(_fi >> 1\) \+ _fm;")

    def test_computed_lhs(self) -> None:
        """A computed lhs beside a view rhs keeps the accumulator's
        orientation, also over one row, which a fragment group needn't
        stage (MPP refuses a staged operand over a block of 1)."""
        x = torch.randn(24, 32, device=DEVICE, dtype=torch.float16)
        y = torch.randn(32, 16, device=DEVICE, dtype=torch.float16)
        ref = torch.sigmoid(x.cpu().double()).half().double() @ y.cpu().double()
        for rows, config in (
            (24, fragment_config([16, 16, 16])),
            (1, fragment_config([1, 16, 16])),
        ):
            with self.subTest(rows=rows):
                out, msl = _run(computed_lhs, (x[:rows], y), config)
                self._close(out, ref[:rows])
                self._assert_fragments(msl, transposed=False)

    def test_dots(self) -> None:
        """hl.dot is admitted by the fragment rules: one row of a computed lhs
        lowers on fragments, and so does a ':' K, one run from zeroed
        fragments."""
        x = torch.randn(16, 32, device=DEVICE, dtype=torch.float16)
        y = torch.randn(32, 16, device=DEVICE, dtype=torch.float16)
        xd, yd = x.cpu().double(), y.cpu().double()
        out, msl = _run(dot_computed_lhs, (x[:1], y), fragment_config([1, 16, 16]))
        self._close(out, torch.sigmoid(xd[:1]).half().double() @ yd)
        self._assert_fragments(msl, transposed=False)
        out, msl = _run(whole_k_dot, (x, y), fragment_config([16, 16]))
        self._close(out, xd @ yd)
        self.assertIn("simdgroup_multiply_accumulate", msl)

    def test_batched(self) -> None:
        """Batched matmuls on a batch tile of 1: a baddbmm K loop with a
        computed lhs, and attention-shaped scores, a ':' K bmm per N tile
        against a transposed view."""
        x = torch.randn(3, 16, 32, device=DEVICE, dtype=torch.float16)
        y = torch.randn(3, 32, 24, device=DEVICE, dtype=torch.float16)
        xd = x.cpu().double()
        out, msl = _run(batched_k_loop, (x, y), fragment_config([1, 16, 16, 16]))
        ref = (x.cpu() * 0.5).double() @ y.cpu().double() + 1.0
        self._close(out, ref)
        self._assert_fragments(msl, transposed=False)
        yt = torch.randn(3, 24, 32, device=DEVICE, dtype=torch.float16)
        out, msl = _run(batched_whole_k, (x, yt), fragment_config([1, 16, 16]))
        self._close(out, xd @ yt.cpu().double().transpose(1, 2))
        self._assert_fragments(msl, transposed=False)

    def test_lines(self) -> None:
        """Row values kept in registers (``fragment_lines``): a softmax of
        the accumulator over 13 rows, an online logsumexp over N tiles with
        an N tail (N = 40 in tiles of 16), and an accumulator rescaled by a
        running row max before each N tile's op."""
        x = torch.randn(13, 32, device=DEVICE, dtype=torch.float16)
        y = torch.randn(32, 32, device=DEVICE, dtype=torch.float16)
        ref = torch.softmax(x.cpu().double() @ y.cpu().double(), 1)
        for kernel in (matmul_softmax, matmul_softmax_fast):
            out, msl = _run(kernel, (x, y), fragment_config([16, 16]))
            self._close(out, ref)
            self.assertIn("simd_shuffle_xor(_lr, 8)", msl)
        xf = torch.randn(13, 32, device=DEVICE) * 0.3
        yf = torch.randn(32, 40, device=DEVICE) * 0.3
        out, msl = _run(row_lse, (xf, yf), fragment_config([16, 16]))
        ref = torch.logsumexp(xf.cpu().double() @ yf.cpu().double(), 1)
        self._close(out, ref)
        args = tuple(
            torch.randn(*shape, device=DEVICE) * 0.3
            for shape in ((16, 32), (32, 48), (16, 48), (48, 16))
        )
        out, msl = _run(online_rescale, args, fragment_config([16, 16]))
        self._close(out, online_rescale_ref(*args, block_n=16))
        self.assertNotIn("threadgroup_barrier", msl)

    def test_chain(self) -> None:
        """Operands built from another group's fragments: attention's P
        (``examples/attention.py``, bfloat, a K tail-free S of 96 in tiles of
        16 and 32, and its log-sum-exp), also with its rows split over 2 and
        4 SIMD groups (``metal_fragment_row_split``; 64 rows leave an M
        tail), and a chained rhs whose K is the scores' M."""
        ex = import_example("attention")
        kernel = helion.kernel(
            ex.attention.fn, backend="metal", static_shapes=True, fast_math=True
        )
        q, k, v = (
            torch.randn(2, 3, 96, 128, device=DEVICE, dtype=torch.bfloat16)
            for _ in range(3)
        )
        ref, ref_lse = ex._attention_reference(
            q.cpu().float(), k.cpu().float(), v.cpu().float()
        )
        for block_m, block_n, hoist, split in (
            (16, 16, False, 1),
            (16, 32, False, 1),
            (16, 16, True, 1),
            (32, 32, False, 2),
            (64, 16, True, 4),
        ):
            with self.subTest(block_m=block_m, block_n=block_n, hoist=hoist):
                config = fragment_config(
                    [1, block_m, block_n],
                    metal_fragment_hoist=hoist,
                    metal_fragment_row_split=split,
                )
                (out, lse), _, msl = run_with_msl(kernel, (q, k, v), config)
                self._close(cast("torch.Tensor", out), ref, tol=2e-2)
                self._close(cast("torch.Tensor", lse), ref_lse, tol=2e-2)
                self.assertIn("simdgroup_matrix<bfloat, 8, 8> _frag_a[2];", msl)
        # S = 80 in tiles of 32: P's K tail reads bfloat zeros.
        q, k, v = (t[:, :, :80] for t in (q, k, v))
        ref, ref_lse = ex._attention_reference(
            q.cpu().float(), k.cpu().float(), v.cpu().float()
        )
        (out, lse), _, _ = run_with_msl(kernel, (q, k, v), fragment_config([1, 16, 32]))
        self._close(cast("torch.Tensor", out), ref, tol=2e-2)
        self._close(cast("torch.Tensor", lse), ref_lse, tol=2e-2)
        args = tuple(
            torch.randn(*shape, device=DEVICE) * 0.3
            for shape in ((32, 16), (16, 24), (16, 32))
        )
        out, msl = _run(chained_rhs, args, fragment_config([16, 16]))
        x, y, w = (a.cpu().double() for a in args)
        self._close(out, w @ torch.exp(x @ y))

    def test_hoist_k_tail(self) -> None:
        """A hoisted operand over a K of 12 in a K tile of 16: its elements
        past K are 0, as a run's are, where ``1 / (x + 0)`` past K is inf
        and the MMA's ``inf * 0`` would be NaN in every output."""
        x = torch.rand(16, 12, device=DEVICE) + 0.5
        y = torch.randn(12, 32, device=DEVICE)
        b = torch.zeros((), device=DEVICE)
        ref = torch.reciprocal(x.cpu().double()) @ y.cpu().double()
        for hoist in (False, True):
            with self.subTest(hoist=hoist):
                config = fragment_config([16, 16], metal_fragment_hoist=hoist)
                out, msl = _run(hoisted_reciprocal, (x, y, b), config)
                self._close(out, ref)
                self.assertEqual("_frag_h" in msl, hoist)

    def test_stage(self) -> None:
        """Operands loaded from threadgroup tiles (``metal_fragment_stage``):
        half views with tails along M, N and K (masked copies of one element
        at a time), over one row (a block of 1 grown to an 8-row fragment),
        and a transposed view (its B fragments loaded transposed); two runs
        of one K loop over float tiles (2 elements a copy); and attention
        with S = 80 in K and V tiles of 32 (a tail), its rows split over 4
        SIMD groups, its queries hoisted."""
        x = torch.randn(13, 40, device=DEVICE, dtype=torch.float16)
        y = torch.randn(40, 20, device=DEVICE, dtype=torch.float16)
        bias = torch.randn(20, device=DEVICE)
        ref = torch.relu(x.cpu().double() @ y.cpu().double() + bias.cpu().double())
        stage = functools.partial(fragment_config, metal_fragment_stage=True)
        out, msl = _run(views_epilogue, (x, y, bias), stage([16, 16, 16]))
        self._close(out, ref)
        self.assertIn("_frag_tile", msl)
        out, _ = _run(views_epilogue, (x[:1], y, bias), stage([1, 16, 16]))
        self._close(out, ref[:1])
        yt = torch.randn(24, 40, device=DEVICE, dtype=torch.float16)
        out, msl = _run(transposed_views, (x, yt), stage([16, 16, 16]))
        self._close(out, x.cpu().double() @ yt.cpu().double().T)
        self.assertIn("ulong2(0, 0), true);", msl)
        xf, yf, zf = (
            torch.randn(*shape, device=DEVICE)
            for shape in ((32, 64), (64, 32), (64, 32))
        )
        out2, _, msl = run_with_msl(two_groups, (xf, yf, zf), stage([16, 16, 16]))
        a, b = cast("tuple[torch.Tensor, torch.Tensor]", out2)
        self._close(a, xf.cpu().double() @ yf.cpu().double())
        self._close(b, xf.cpu().double() @ zf.cpu().double())
        self.assertIn("packed_uint2", msl)
        ex = import_example("attention")
        kernel = helion.kernel(
            ex.attention.fn, backend="metal", static_shapes=True, fast_math=True
        )
        q, k, v = (
            torch.randn(2, 3, 80, 128, device=DEVICE, dtype=torch.bfloat16)
            for _ in range(3)
        )
        ref_out, ref_lse = ex._attention_reference(
            q.cpu().float(), k.cpu().float(), v.cpu().float()
        )
        config = stage(
            [1, 32, 32], metal_fragment_row_split=4, metal_fragment_hoist=True
        )
        (out, lse), _, msl = run_with_msl(kernel, (q, k, v), config)
        self._close(cast("torch.Tensor", out), ref_out, tol=2e-2)
        self._close(cast("torch.Tensor", lse), ref_lse, tol=2e-2)
        self.assertIn("packed_ushort4", msl)

    def test_stage_transposed(self) -> None:
        """A transposed group (its rhs computed) loads its lhs view's
        fragments, the MMA's B side, from a threadgroup tile: a seeded
        half matmul with tails along M, N and K, also loading a tile ahead,
        and an nvfp4 few-row matmul of 8 rows (a tile shorter than the
        block), also loading a tile ahead and at the search's featured
        seed, which also splits the grid rows (N's) over 4 SIMD groups."""
        stage = functools.partial(fragment_config, metal_fragment_stage=True)
        x = torch.randn(13, 40, device=DEVICE, dtype=torch.float16)
        y = torch.randn(40, 20, device=DEVICE, dtype=torch.float16)
        c = torch.randn(13, 20, device=DEVICE)
        ref = c.cpu().double() + x.cpu().double() @ (y.cpu().double() * 2)
        (x4, wq, s), nvfp4_ref = _quantized("nvfp4", 8, 48, 256)
        threads = [1, 2, 16]
        # The search's featured fragment seed (``seed_configs``), which the
        # transposed group's staging turns on.
        spec = nvfp4_rows.bind((x4, wq, s)).config_spec
        seed = next(
            c
            for c in spec.autotune_seed_configs()
            if c.config.get("metal_fragment_stage")
        )
        self.assertEqual(seed.config.get("metal_fragment_row_split"), 4, seed)
        self.assertEqual(seed.config.get("range_num_stages"), [2], seed)
        for kernel, args, expected, config in (
            (seeded_rhs, (x, y, c), ref, stage([16, 16, 16])),
            (seeded_rhs, (x, y, c), ref, stage([16, 32, 32], range_num_stages=[2])),
            (nvfp4_rows, (x4, wq, s), nvfp4_ref, stage([8, 16, 16], threads)),
            (
                nvfp4_rows,
                (x4, wq, s),
                nvfp4_ref,
                stage([8, 16, 32], threads, range_num_stages=[2]),
            ),
            (nvfp4_rows, (x4, wq, s), nvfp4_ref, seed),
        ):
            with self.subTest(kernel=kernel.name, config=config):
                out, msl = _run(kernel, args, config)
                self._close(out, expected)
                self.assertTrue(fragment_transposed(msl))
                self.assertRegex(
                    msl,
                    r"simdgroup_load\(_frag_b\[0\], _frag_tile \+ \(0\) \* \d+ \+ 8,",
                )

    def _assert_pipelined(self, msl: str) -> None:
        """The K loop's tile copies load a tile ahead
        (``fragment_mma.pipeline_tile_copies``): each thread's registers of
        the first tile loaded before the loop, the next tile's at the top of
        each iteration, and the tile written from them."""
        self.assertIn("_frag_tile", msl)
        self.assertRegex(msl, r"_pipe0_frag_tile\w*_next = \*reinterpret_cast<")
        self.assertIn("const int _pipe_next = ", msl)
        self.assertRegex(
            msl, r"<threadgroup \w+\*>\(_frag_tile\w* [^;]*\) = _pipe0_frag_tile\w*;"
        )

    def test_pipelined_stage(self) -> None:
        """Tile copies loaded a tile ahead (``metal_fragment_stage`` with
        ``range_num_stages=[2]``): a half matmul with tails along M, N and K
        (K 40 in tiles of 16 and 32: the last tile ahead is masked, past the
        loop's end none is loaded), and attention (S = 80) at its first
        fragment seed, which stages, and in K and V tiles of 32 (a tail)."""
        x = torch.randn(13, 40, device=DEVICE, dtype=torch.float16)
        y = torch.randn(40, 20, device=DEVICE, dtype=torch.float16)
        bias = torch.randn(20, device=DEVICE)
        ref = torch.relu(x.cpu().double() @ y.cpu().double() + bias.cpu().double())
        pipelined = functools.partial(
            fragment_config, metal_fragment_stage=True, range_num_stages=[2]
        )
        for block_k in (16, 32):
            with self.subTest(block_k=block_k):
                out, msl = _run(
                    views_epilogue, (x, y, bias), pipelined([16, 16, block_k])
                )
                self._close(out, ref)
                self._assert_pipelined(msl)
        ex = import_example("attention")
        kernel = helion.kernel(
            ex.attention.fn, backend="metal", static_shapes=True, fast_math=True
        )
        q, k, v = (
            torch.randn(2, 3, 80, 128, device=DEVICE, dtype=torch.bfloat16)
            for _ in range(3)
        )
        ref_out, ref_lse = ex._attention_reference(
            q.cpu().float(), k.cpu().float(), v.cpu().float()
        )
        # Attention's MPP seeds (mpp_chain_heuristic) come first where MPP is
        # available.
        seed = next(
            c
            for c in _seeds(kernel.bind((q, k, v)).config_spec)
            if c.config.get("metal_matmul") == "fragment"
        )
        self.assertTrue(seed.config.get("metal_fragment_stage"), seed)
        self.assertEqual(seed.config.get("range_num_stages"), [2], seed)
        for config in (seed, pipelined([1, 16, 32])):
            with self.subTest(config=config):
                (out, lse), _, msl = run_with_msl(kernel, (q, k, v), config)
                self._close(cast("torch.Tensor", out), ref_out, tol=2e-2)
                self._close(cast("torch.Tensor", lse), ref_lse, tol=2e-2)
                self._assert_pipelined(msl)

    def test_two_groups(self) -> None:
        """Two fragment groups in one K loop share the lane preamble, each
        with its own step loop, also on tiles that keep 13 fragments live in
        each lane, which run slower but right."""
        x = torch.randn(8, 48, device=DEVICE, dtype=torch.float16)
        y = torch.randn(48, 32, device=DEVICE, dtype=torch.float16)
        z = torch.randn(48, 32, device=DEVICE, dtype=torch.float16)
        out, _, msl = run_with_msl(two_groups, (x, y, z), fragment_config([16, 16, 16]))
        a, b = cast("tuple[torch.Tensor, torch.Tensor]", out)
        xd = x.cpu().double()
        self._close(a, xd @ y.cpu().double())
        self._close(b, xd @ z.cpu().double())
        self._assert_fragments(msl, transposed=False)
        self.assertEqual(msl.count("constexpr short _fs = 0;"), 2)
        # Under 2 stages both runs load ahead, under one test for a next tile.
        config = fragment_config([16, 16, 16], range_num_stages=[2])
        out, _, msl = run_with_msl(two_groups, (x, y, z), config)
        a, b = cast("tuple[torch.Tensor, torch.Tensor]", out)
        self._close(a, xd @ y.cpu().double())
        self._close(b, xd @ z.cpu().double())
        self.assertIn("_early_0_next = ", msl)
        self.assertEqual(len(re.findall(r"if \(offset_\d+ \+ 16 < 48\) \{", msl)), 1)
        out, _, msl = run_with_msl(two_groups, (x, y, z), fragment_config([16, 32, 16]))
        a, b = cast("tuple[torch.Tensor, torch.Tensor]", out)
        self._close(a, xd @ y.cpu().double())
        self._close(b, xd @ z.cpu().double())
        self._assert_fragments(msl, transposed=False)

    def test_partner_epilogue(self) -> None:
        """silu(g) * u of an MLP's fused gate and up projection (4-, 5- and
        6-bit codes), the two results read together in the epilogue
        (partners): over 8 to 40 rows and SIMD groups splitting the K loop."""
        _partner_epilogue(self)

    def test_whole_masks(self) -> None:
        """A computed weight's masks over whole N and K tiles built true, and
        kept over a tail along N or K (:func:`_whole_masks`)."""
        _whole_masks(self)

    def test_partner_held_values(self) -> None:
        """Values held over one partner's elements that read the other."""
        _partner_held_values(self)

    def test_split(self) -> None:
        """SIMD groups splitting the K loop (``num_warps`` > 1) give one SIMD
        group's results up to the order of the fp32 additions, the same bits
        at every launch: with a table and loads a tile early, under a
        persistent grid, where a SIMD group has no K tile (K 40 in tiles of
        16 over four) and M and N leave tails, for two accumulators in one
        loop, an accumulator that starts from 0.5, over a K tail (K 224 in
        tiles of 64), for a dynamic M, for an accumulator an outer loop
        carries from one split K loop to the next, for two split K loops in
        a row, and under a persistent grid whose threadgroups each run
        several tiles, which combine again into the same threadgroup
        memory."""
        (x, wq, s), nvfp4_ref = _quantized("nvfp4", 8, 48, 256)
        # More tiles of 16 columns than threadgroups at one per GPU core.
        wide = 16 * (2 * helion.runtime.get_num_sm(torch.device(DEVICE)) + 1)
        (xw, wqw, sw), wide_ref = _quantized("nvfp4", 8, wide, 256)
        xs = torch.randn(3, 8, 48, device=DEVICE, dtype=torch.float16)
        ys = torch.randn(3, 48, 32, device=DEVICE, dtype=torch.float16)
        sums_ref = torch.cumsum(xs.cpu().double() @ ys.cpu().double(), 0)
        z3 = torch.randn(8, 32, device=DEVICE, dtype=torch.float16)
        w3 = torch.randn(32, 32, device=DEVICE, dtype=torch.float16)
        xv = torch.randn(13, 40, device=DEVICE, dtype=torch.float16)
        yv = torch.randn(40, 20, device=DEVICE, dtype=torch.float16)
        bias = torch.randn(20, device=DEVICE)
        views_ref = torch.relu(xv.cpu().double() @ yv.cpu().double() + bias.cpu())
        x2 = torch.randn(8, 48, device=DEVICE, dtype=torch.float16)
        y2 = torch.randn(48, 32, device=DEVICE, dtype=torch.float16)
        z2 = torch.randn(48, 32, device=DEVICE, dtype=torch.float16)
        fp8_args, fp8_ref = _quantized("fp8", 8, 40, 224)
        int4_args, int4_ref = _quantized("int4", 11, 64, 256)
        threads = [1, 2, 16]
        for kernel, args, ref, config in (
            (
                nvfp4_rows,
                (x, wq, s),
                nvfp4_ref,
                fragment_config([8, 16, 16], threads, num_warps=2),
            ),
            (
                nvfp4_rows,
                (x, wq, s),
                nvfp4_ref,
                fragment_config(
                    [8, 16, 16],
                    threads,
                    num_warps=8,
                    range_num_stages=[2],
                    metal_tabulate_max_entries=16,
                ),
            ),
            (
                nvfp4_rows,
                (x, wq, s),
                nvfp4_ref,
                fragment_config(
                    [8, 16, 16],
                    threads,
                    num_warps=4,
                    pid_type="persistent_blocked",
                    range_num_stages=[2],
                ),
            ),
            (
                views_epilogue,
                (xv, yv, bias),
                views_ref,
                fragment_config([16, 16, 16], num_warps=4),
            ),
            (
                two_groups,
                (x2, y2, z2),
                (
                    x2.cpu().double() @ y2.cpu().double(),
                    x2.cpu().double() @ z2.cpu().double(),
                ),
                fragment_config([16, 16, 16], num_warps=2),
            ),
            (
                filled,
                (x2[:, :32], y2[:32, :16]),
                x2[:, :32].cpu().double() @ y2[:32, :16].cpu().double() + 0.5,
                fragment_config([16, 16, 16], num_warps=4),
            ),
            (fp8_rows, fp8_args, fp8_ref, fragment_config([16, 16, 64], num_warps=4)),
            (
                dequant_rows,
                int4_args,
                int4_ref,
                fragment_config([16, 16, 64], num_warps=2),
            ),
            (
                running_sums,
                (xs, ys),
                sums_ref,
                fragment_config([8, 16, 16], num_warps=2),
            ),
            (
                two_k_loops,
                (x2, y2, z3, w3),
                (
                    x2.cpu().double() @ y2.cpu().double() + 1,
                    z3.cpu().double() @ w3.cpu().double(),
                ),
                fragment_config([8, 16, 16, 16], num_warps=4),
            ),
            (
                nvfp4_rows,
                (xw, wqw, sw),
                wide_ref,
                fragment_config(
                    [8, 16, 16],
                    threads,
                    num_warps=2,
                    pid_type="persistent_blocked",
                    num_sm_multiplier=1,
                ),
            ),
        ):
            with self.subTest(kernel=kernel.name, config=config):
                out, _, msl = run_with_msl(kernel, args, config)
                rerun, _, _ = run_with_msl(kernel, args, config)
                outs = out if isinstance(out, tuple) else (out,)
                refs = ref if isinstance(ref, tuple) else (ref,)
                reruns = rerun if isinstance(rerun, tuple) else (rerun,)
                for o, r, a in zip(outs, refs, reruns, strict=True):
                    self._close(o, r)
                    torch.testing.assert_close(a, o, atol=0, rtol=0)
                simdgroups = config["num_warps"]
                self.assertIn("[[simdgroup_index_in_threadgroup]]", msl)
                self.assertRegex(msl, rf"\+= {simdgroups} \* _BLOCK_SIZE_\d+\)")
                self.assertIn("for (uint _s = 0; _s < ", msl)
                self.assertNotIn("matmul2d", msl)

    def test_straddling_codes(self) -> None:
        """5-bit codes that straddle 16-bit words (``affine_mm``) at each
        of the fragment matmul heuristic's seeds (a 128-wide K block: a
        lane's run of 16 codes is five whole words, its word offsets and
        shifts constants) and at a 32-wide K block loading a tile ahead
        (each element shifts by a computed amount and reads two words).
        At 8 rows each seed's MPP twin runs the same tile on MPP's
        register runs."""
        args = affine_args(5, 128, 8, 256, 1024, DEVICE)
        ref = affine_reference(args)
        seeds = heuristic_seeds(MetalFragmentMatmulHeuristic, affine_mm.bind(args))
        fragments = [c for c in seeds if c.config["metal_matmul"] == "fragment"]
        twins = [c for c in seeds if c.config["metal_matmul"] == "mpp"]
        self.assertEqual(len(fragments), 2)
        self.assertEqual(len(twins), 2 if mpp_available(torch.device(DEVICE)) else 0)
        k32 = fragment_config([16, 32, 32], num_warps=8, range_num_stages=[2])
        for config in [*fragments, k32]:
            with self.subTest(config=config):
                out, msl = _run(affine_mm, args, config)
                self._close(out, ref)
                # On fragments, its K loop split over SIMD groups (a
                # threadgroup combine, which _assert_fragments refuses).
                self.assertIn("simdgroup_multiply_accumulate(", msl)
                self.assertNotIn("matmul2d", msl)
        for config in twins:
            with self.subTest(config=config):
                out, msl = _run(affine_mm, args, config)
                self._close(out, ref)
                # The codes decode into the op's right cooperative tensor,
                # its K loop split over the twin's 8 SIMD groups.
                self.assertIn("get_right_input_cooperative_tensor", msl)
                self.assertRegex(msl, r"\+= 8 \* _BLOCK_SIZE_\d+\)")
                self.assertNotIn("simdgroup_multiply_accumulate(", msl)

    def test_few_row_affine(self) -> None:
        """Affine weights of 4 to 8 bits at groups of 32 to 128 and 1 to 16
        rows, against float64.  At 4 and 8 bits over whole K tiles x is read
        as its half view, so the accumulator is transposed and the MMAs run
        fragment by fragment, a bfloat x as a half one.  A K tail, and 5-
        and 6-bit codes, which straddle words, keep x computed and the
        accumulator untransposed."""
        for bits, group, rows, tail in _FEW_ROWS:
            with self.subTest(bits=bits, group=group, rows=rows, tail=tail):
                k = 1024 + (64 if tail else 0)
                args = affine_args(bits, group, rows, 96, k, DEVICE)
                out, msl = _run(
                    affine_mm,
                    args,
                    fragment_config([16, 32, 128], [1, 1, 32], num_warps=4),
                )
                self._close(out, affine_reference(args), tol=2e-3)
                few_rows = bits in (4, 8) and k % 128 == 0
                self._assert_fragments_split(msl, transposed=few_rows)
                self.assertEqual("simdgroup_float8x8 _frag_b15[" in msl, few_rows)
        # A bfloat activation reads its view into the float fragments too.
        x, *weight = affine_args(4, 64, 8, 96, 1024, DEVICE)
        args = (x.to(torch.bfloat16), *weight)
        config = fragment_config([16, 32, 128], [1, 1, 32], num_warps=4)
        out, msl = _run(affine_mm, args, config)
        self._close(out, affine_reference(args), tol=8e-3)
        self._assert_fragments_split(msl, transposed=True)

    def _assert_fragments_split(self, msl: str, transposed: bool) -> None:
        """The op is MMAs on register fragments whose K loop SIMD groups
        split, and its accumulator transposed or not."""
        self.assertIn("simdgroup_multiply_accumulate(", msl)
        self.assertIn("_frag_split", msl)
        self.assertNotIn("matmul2d", msl)
        self.assertEqual(fragment_transposed(msl), transposed)

    def test_k_from_16(self) -> None:
        """A K loop from 16 under 2 stages loads its first tile, K 16 to 48,
        before the loop, and the next at the top of the iteration before:
        the result is x[:, 16:] @ y[16:]."""
        # bfloat inputs are computed operands, float32 ones the views they
        # round to half (``test_metal_narrowed_operands``): both load ahead.
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                x = torch.randn(16, 80, device=DEVICE).to(dtype)
                y = torch.randn(80, 16, device=DEVICE).to(dtype)
                a, b = x.half().cpu().double(), y.half().cpu().double()
                config = fragment_config([16, 16, 32], [1, 1, 32], range_num_stages=[2])
                out, msl = _run(k_from_16, (x, y), config)
                self._close(out, a[:, 16:] @ b[16:])
                # The first tile's loads, before the loop, read from K = 16:
                # column 16 of x's row, row 16 of y (16 * 16 elements in).
                self.assertRegex(
                    msl,
                    r"auto _early_0_next = x\[_fm \* 80 \+ _fn \* 4 \+ offset_\d+ \* 80 \+ 16\];",
                )
                self.assertRegex(
                    msl,
                    r"auto _early_\d+_next = y\[_fm \* 64 \+ _fn \+ offset_\d+ \+ 256\];",
                )
                self.assertRegex(msl, r"for \(int offset_\d+ = 16;")

    def test_line_signed_zero_ties(self) -> None:
        """A row max and a row min over a tie of -0 and +0 (a zero
        accumulator with its column 0 negated) give every element of the
        row one value: the reciprocal of the row value is the same infinity
        across the row, +inf for the max and -inf for the min, the zeros of
        IEEE's maximum and minimum.  Under ``fast_math``, whose element
        folds may take either zero, every element of a row still gets one
        value, the lanes' folds keeping the tie-break (on the M4 Pro the
        rows agree without it too, so the MSL check is what pins it).
        ``num_threads=[16, 2]`` gives the 16 x 16 tile its SIMD group."""
        z = torch.zeros(16, 16, device=DEVICE)
        config = fragment_config([16, 16, 16], num_threads=[16, 2])
        (hi, lo), msl = _run(signed_zero_rows, (z, z), config)
        for out, inf in ((hi, math.inf), (lo, -math.inf)):
            torch.testing.assert_close(out.cpu(), torch.full((16, 16), inf))
        self.assertIn("as_type<uint>(_lr) & as_type<uint>(_lx)", msl)
        (hi, lo), msl = _run(signed_zero_rows_fast, (z, z), config)
        for out in (hi, lo):
            out = out.cpu()
            torch.testing.assert_close(out, out[:, :1].expand_as(out))
        self.assertIn("as_type<uint>(_lr) & as_type<uint>(_lx)", msl)
        self.assertIn("as_type<uint>(_lr) | as_type<uint>(_lx)", msl)


def _seeds(spec: ConfigSpec) -> list[helion.Config]:
    """The spec's compiler seeds completed from the defaults, as the
    search benchmarks them."""
    return [config for _, config in ConfigGeneration(spec).seed_flat_config_pairs()]


@_requires_mps
class TestFragmentMixedFloats(unittest.TestCase):
    """Operands of two float dtypes on simdgroup fragments (float fragments,
    ``fragment_mma.run_form``), on the GPU against float64."""

    def test_two_float_dtypes(self) -> None:
        """Every pair of half, bfloat and float at float32 precision, as MPP
        computes them (``TestMppMixedFloats``): the float fragments hold each
        operand exactly, so each product and the float accumulation are a
        mixed MMA's."""
        torch.manual_seed(0)
        for a, b in (
            (torch.float16, torch.bfloat16),
            (torch.bfloat16, torch.float16),
            (torch.float32, torch.float16),
            (torch.float16, torch.float32),
            (torch.float32, torch.bfloat16),
            (torch.bfloat16, torch.float32),
        ):
            with self.subTest(a=a, b=b):
                x = torch.randn(48, 96, device=DEVICE).to(a)
                y = torch.randn(96, 40, device=DEVICE).to(b)
                out, msl = _run(mixed_dot, (x, y), fragment_config([16, 16, 32]))
                self.assertIn("simdgroup_float8x8 _frag_a[2];", msl)
                ref = x.cpu().double() @ y.cpu().double()
                torch.testing.assert_close(
                    out.cpu().double(), ref, atol=1e-5 * ref.abs().max().item(), rtol=0
                )

    def test_computed_operand(self) -> None:
        """A half view times a computed float32 ``exp(y)``, converted into the
        float fragments as it is computed, at float32 precision."""
        torch.manual_seed(0)
        x = torch.randn(48, 96, device=DEVICE).half()
        y = torch.randn(96, 40, device=DEVICE) * 0.5
        out, _ = _run(mixed_computed_rhs, (x, y), fragment_config([16, 16, 32]))
        ref = x.cpu().double() @ torch.exp(y.cpu().double())
        torch.testing.assert_close(
            out.cpu().double(), ref, atol=1e-5 * ref.abs().max().item(), rtol=0
        )

    def test_attention_mix(self) -> None:
        """One head of the 8da4w build's "mix" attention, P rounded to half
        against v's bfloat tile, at its head dim (128) over 256 keys: within
        P's half rounding of the exact attention (the largest error, 7e-5 of
        the largest output on an M4 Max, is P's 2^-11)."""
        torch.manual_seed(0)
        q, k, v = (
            torch.randn(s, 128, device=DEVICE).bfloat16() for s in (64, 256, 256)
        )
        out, msl = _run(mixed_pv_attention, (q, k, v), fragment_config([32, 32]))
        self.assertNotIn("mpp::", msl)
        qd, kd, vd = (t.cpu().double() for t in (q, k, v))
        ref = torch.softmax(qd @ kd.T, -1) @ vd
        torch.testing.assert_close(
            out.cpu().double(), ref, atol=1e-3 * ref.abs().max().item(), rtol=0
        )


@_requires_mps
class TestFragmentNativeDtypeAndFoldSplit(unittest.TestCase):
    """Non-natural 8x8 16-bit operand fragments (``metal_fragment_native_dtype``)
    and K-split additive folded tile products on the Apple GPU against float64."""

    def test_native_dtype_half_and_bfloat(self) -> None:
        """Few-row computed-rhs matmuls in half and bfloat with
        ``metal_fragment_native_dtype=True`` emit 16-bit 8x8 fragments in
        fragment-by-fragment order and match float64."""

        @helion.kernel(backend="metal", static_shapes=True)
        def deq_mm(x: torch.Tensor, w: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            n = w.size(0)
            out = torch.empty([m, n], dtype=torch.float32, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    deq = w[tile_n, tile_k].to(x.dtype) * sc[tile_n, None]
                    acc = torch.addmm(acc, x[tile_m, tile_k], deq.T)
                out[tile_m, tile_n] = acc
            return out

        torch.manual_seed(0)
        for dtype, msl_t in ((torch.float16, "half"), (torch.bfloat16, "bfloat")):
            with self.subTest(dtype=dtype), fragment_atom(False):
                x = torch.randn(8, 256, device=DEVICE).to(dtype)
                w = torch.randint(-8, 8, (64, 256), dtype=torch.int8, device=DEVICE)
                sc = (torch.rand(64, device=DEVICE) * 0.5 + 0.1).to(dtype)
                ref = x.cpu().double() @ (
                    (w.cpu().to(dtype) * sc.cpu()[:, None]).double().T
                )
                cfg = fragment_config(
                    [8, 32, 64],
                    num_warps=2,
                    metal_fragment_native_dtype=True,
                )
                out, msl = _run(deq_mm, (x, w, sc), cfg)
                self.assertIn(f"simdgroup_matrix<{msl_t}, 8, 8> _frag_a[", msl)
                self.assertIn(f"simdgroup_matrix<{msl_t}, 8, 8> _frag_b0[", msl)
                torch.testing.assert_close(
                    out.cpu().double(), ref, atol=1e-4 * ref.abs().max().item(), rtol=0
                )

    def test_additive_fold_k_split(self) -> None:
        """Per-group affine 4-bit quantized linear written as an additive
        folded ``hl.dot`` over exact FP16 codes and activations, split across
        4 SIMD groups with ``metal_fragment_native_dtype=True``: matches
        float64 on random weights, non-zero seed, and overflowing-bias zero
        groups (sc=8192, off=-8, q=8)."""

        @helion.kernel(backend="metal", static_shapes=True)
        def affine_fold(
            xq: torch.Tensor,
            s: torch.Tensor,
            xsum: torch.Tensor,
            w16: torch.Tensor,
            sc: torch.Tensor,
            off: torch.Tensor,
        ) -> torch.Tensor:
            m, k = xq.size()
            n = w16.size(0)
            gs = k // sc.size(0)
            out = torch.empty([m, n], dtype=torch.float32, device=xq.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.full([tile_m, tile_n], 0.25, dtype=torch.float32)
                for tile_k in hl.tile(k):
                    word = w16[tile_n, tile_k.index // 4].to(torch.int32)
                    q = ((word >> ((tile_k.index % 4) * 4)[None, :]) & 0xF).to(
                        torch.float16
                    )
                    d = hl.dot(xq[tile_m, tile_k], q.T, out_dtype=torch.float32)
                    g = tile_k.begin // gs
                    scg = sc[g, tile_n].to(torch.float32)
                    bias = off[g, tile_n].to(torch.float32) * scg
                    xs = xsum[tile_m, tile_k.begin // 128]
                    acc = acc + (d * scg[None, :] + xs[:, None] * bias[None, :])
                out[tile_m, tile_n] = acc * s[tile_m][:, None]
            return out

        m, n, k, gs = 8, 64, 512, 256
        g = torch.Generator().manual_seed(0)
        groups = k // gs
        codes = torch.randint(256, (n, k // 2), dtype=torch.uint8, generator=g)
        sc = (torch.rand(groups, n, generator=g) * 0.004 + 0.001).half()
        off = (-torch.rand(groups, n, generator=g) * 15).half()
        # Include an accepted zero group whose off * sc (-65536) overflows FP16.
        codes[0, : gs // 2] = 0x88
        sc[0, 0] = 8192.0
        off[0, 0] = -8.0
        q = torch.stack((codes & 15, codes >> 4), -1).reshape(n, groups, gs)
        w = (
            (q.double() + off.T[..., None].double()) * sc.T[..., None].double()
        ).flatten(1)
        xq = torch.randint(-127, 128, (m, k), generator=g).half()
        s = torch.rand(m, generator=g) * 0.02 + 0.005
        xsum = xq.float().reshape(m, k // 128, 128).sum(-1).contiguous()
        ref = (xq.double() @ w.T + 0.25) * s.double()[:, None]

        with fragment_atom(False):
            cfg = fragment_config(
                [8, 32, 128],
                num_warps=4,
                metal_fragment_native_dtype=True,
            )
            out, msl = _run(
                affine_fold,
                tuple(
                    t.to(DEVICE)
                    for t in (xq, s, xsum, codes.view(torch.int16), sc, off)
                ),
                cfg,
            )
            self.assertIn("simdgroup_matrix<half, 8, 8> _frag_a[", msl)
            self.assertIn("simdgroup_matrix<half, 8, 8> _frag_b0[", msl)
            self.assertIn("_frag_split[", msl)
            torch.testing.assert_close(out.cpu().double(), ref, atol=1e-5, rtol=1e-5)


@pytest.mark.m5
@_requires_mps
@unittest.skipUnless(
    sys.platform == "darwin"
    and torch.backends.mps.is_available()
    and fast_half_inputs(),
    "requires an M5's neural accelerators",
)
class TestFragmentNax(unittest.TestCase):
    """The M5's 16x16 atom (``fragment_mma.FragmentAtom``) on the GPU, which
    its layout is the cooperative tensors' on: each kernel's values against
    a float64 reference on the CPU, and its MSL for the atom's ops."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.enterContext(fragment_atom(True))

    def _close(self, out: torch.Tensor, ref: torch.Tensor, tol: float = 1e-2) -> None:
        torch.testing.assert_close(out.cpu().double(), ref.double(), atol=tol, rtol=tol)

    def _assert_nax(self, msl: str) -> None:
        self.assertIn("_nax_op.run(_nax_a, _nax_b, _nax_c);", msl)
        self.assertNotIn("simdgroup_multiply_accumulate", msl)

    def test_partner_epilogue(self) -> None:
        """:meth:`TestFragmentMma.test_partner_epilogue` on the 16x16 atom."""
        _partner_epilogue(self)

    def test_whole_masks(self) -> None:
        """:meth:`TestFragmentMma.test_whole_masks` on the 16x16 atom."""
        _whole_masks(self)

    def test_partner_held_values(self) -> None:
        """:meth:`TestFragmentMma.test_partner_held_values` on the 16x16 atom."""
        _partner_held_values(self)

    def test_views(self) -> None:
        """Views with tails along M, N and K (M = 45, N = 40, K = 96 in
        tiles of 32, 32 and 64), half and bfloat, a rhs whose K is its
        unit-stride dim read as the op's transposed B, and the same over K
        loops that SIMD groups split (``num_warps=2``) or that load a tile
        ahead (``range_num_stages=2``)."""
        for dtype in (torch.float16, torch.bfloat16):
            x = torch.randn(45, 96, device=DEVICE, dtype=dtype)
            bias = torch.randn(40, device=DEVICE)
            for y in (
                torch.randn(96, 40, device=DEVICE, dtype=dtype),
                torch.randn(40, 96, device=DEVICE, dtype=dtype).T,
            ):
                ref = torch.relu(
                    x.cpu().double() @ y.cpu().double() + bias.cpu().double()
                )
                for knobs in ({}, {"num_warps": 2}, {"range_num_stages": [2]}):
                    with self.subTest(dtype=dtype, k_unit=y.stride(0) == 1, **knobs):
                        config = fragment_config([32, 32, 64], **knobs)
                        out, msl = _run(views_epilogue, (x, y, bias), config)
                        self._close(out, ref)
                        self._assert_nax(msl)
                        b_trans = "true" if y.stride(0) == 1 else "false"
                        self.assertIn(f"16, 16, 32, false, {b_trans}, false,", msl)

    def test_computed(self) -> None:
        """Computed operands: a 4-bit weight dequantized at each element as
        the MMA's A (the accumulator transposed) under a K split and from
        threadgroup tiles, a seeded accumulator over a computed rhs, two
        groups of one K loop and a filled one."""
        args, ref = _quantized("int4", 48, 64, 256)
        for knobs in ({}, {"num_warps": 2}, {"metal_fragment_stage": True}):
            with self.subTest(**knobs):
                out, msl = _run(
                    dequant_rows, args, fragment_config([16, 32, 128], **knobs)
                )
                self._close(out, ref)
                self._assert_nax(msl)
                self.assertTrue(fragment_transposed(msl))
        x, y = (
            torch.randn(*shape, device=DEVICE, dtype=torch.bfloat16)
            for shape in ((48, 64), (64, 32))
        )
        c = torch.randn(48, 32, device=DEVICE)
        out, msl = _run(seeded_rhs, (x, y, c), fragment_config([16, 32, 32]))
        xd, yd = x.cpu().double(), y.cpu().double()
        self._close(out, c.cpu().double() + xd @ (2 * yd))
        self._assert_nax(msl)
        z = torch.randn(64, 32, device=DEVICE, dtype=torch.bfloat16)
        out2, _, msl = run_with_msl(
            two_groups, (x, y, z), fragment_config([16, 32, 32])
        )
        a, b = cast("tuple[torch.Tensor, torch.Tensor]", out2)
        self._close(a, xd @ yd)
        self._close(b, xd @ z.cpu().double())
        self._assert_nax(msl)
        out, msl = _run(filled, (x, y), fragment_config([32, 32, 64]))
        self._close(out, xd @ yd + 0.5)
        self._assert_nax(msl)

    def test_factored_k(self) -> None:
        """int4_gemm's two codes to a byte along K (:func:`_factored_k`) on
        the 16x16 atom."""
        _factored_k(self, nax=True)

    def test_shared_factored_k(self) -> None:
        """int4_gemm's weight, a K held as two parts, shared through
        threadgroup tiles (``metal_fragment_share``) in natural K order, on
        the GPU against float64: 4 and 2 SIMD groups splitting the rows, 32-
        and 64-deep tiles of the op's K, a K loop loading a tile ahead, and
        tails along M (100 rows), N (80 in tiles of 32) and K (480 in tiles
        of 64, also built a tile ahead)."""
        for m, k, n, blocks, split, knobs in (
            (64, 256, 64, [32, 64, 64], 4, {}),
            (64, 256, 64, [32, 64, 64], 4, {"range_num_stages": [2]}),
            (100, 512, 80, [16, 64, 32], 4, {"range_num_stages": [2]}),
            (64, 480, 64, [32, 64, 64], 2, {}),
            (64, 480, 64, [32, 64, 64], 4, {"range_num_stages": [2]}),
        ):
            with self.subTest(m=m, k=k, n=n, blocks=blocks, split=split, **knobs):
                args, ref = _int4_args(m, k, n)
                config = fragment_config(
                    blocks,
                    metal_fragment_row_split=split,
                    metal_fragment_share=True,
                    **knobs,
                )
                out, msl = _run(int4_gemm_metal, args, config)
                torch.testing.assert_close(
                    out.cpu().double(), ref, atol=1e-2, rtol=1e-2
                )
                self.assertIn("_frag_share[", msl)
                self.assertNotIn("4 * (_fn & 3) + 2 * (_fi & 3) + (_fn >> 2)", msl)
                # A K loop loading a tile ahead builds the next tile during
                # this tile's MMAs (``SharePipe``).
                self.assertEqual("(_frag_phase ^ 1) * " in msl, bool(knobs))

    def test_padded(self) -> None:
        """Op dims their loops' extents cut below a multiple of 16, padded to
        the atom's 16 (``fragment_mma.nax_refusal``): 8 and 24 rows of half
        and bfloat views; a decode step's 4 and 8 rows beside a 4-bit
        weight dequantized to half at each element (``affine_mm_f16``, MLX's
        few-row kernel's form, the accumulator transposed) under a K split;
        and a chain over 24 columns, which keeps the 8x8 atom."""
        for dtype in (torch.float16, torch.bfloat16):
            for rows in (8, 24):
                with self.subTest(dtype=dtype, rows=rows):
                    x = torch.randn(rows, 96, device=DEVICE, dtype=dtype)
                    y = torch.randn(96, 40, device=DEVICE, dtype=dtype)
                    bias = torch.randn(40, device=DEVICE)
                    out, msl = _run(
                        views_epilogue, (x, y, bias), fragment_config([32, 32, 64])
                    )
                    ref = torch.relu(
                        x.cpu().double() @ y.cpu().double() + bias.cpu().double()
                    )
                    self._close(out, ref)
                    self._assert_nax(msl)
        for rows in (4, 8):
            with self.subTest(rows=rows):
                args = affine_args(4, 32, rows, 96, 1024, DEVICE)
                config = fragment_config([16, 32, 128], [1, 1, 32], num_warps=4)
                out, msl = _run(affine_mm_f16, args, config)
                self._close(out, affine_reference(args, torch.float16), tol=2e-3)
                self._assert_nax(msl)
                self.assertTrue(fragment_transposed(msl))
        x, y, w = (
            torch.randn(*shape, device=DEVICE, dtype=torch.bfloat16)
            for shape in ((32, 32), (32, 24), (32, 32))
        )
        out, msl = _run(chained_half, (x, y, w), fragment_config([32, 32]))
        xd, yd, wd = (t.cpu().double() for t in (x, y, w))
        self._close(out, wd @ (xd @ yd).to(torch.bfloat16).double(), tol=3e-2)
        self.assertIn("simdgroup_multiply_accumulate(", msl)
        self.assertNotIn("matmul2d", msl)

    def test_shared_rhs(self) -> None:
        """A dequantized weight shared through threadgroup tiles
        (``metal_fragment_share``): 4-bit codes at group 32, 5- and 6-bit
        ones, which straddle words, at groups 64 and 128, M tails (100, 77
        and 300 rows), 2 and 4 SIMD groups splitting the rows, 32- and
        64-deep K tiles (one and two steps) and a bfloat x, against float64
        with the weight rounded to x's dtype, and against the same tiles
        unshared (the group transposed, each SIMD group building its own
        weight elements), whose K order the 32-deep tiles keep: equal
        outputs; a K loop loading a tile ahead; and a persistent launch over
        an odd count of K tiles.  The tiles are written eight elements
        at a time and read four at a time (vector stores and loads)."""
        cases = [
            (4, 32, 100, 256, 512, [64, 64, 32], 4, torch.float16, True),
            (6, 128, 77, 192, 512, [64, 64, 32], 4, torch.float16, True),
            (5, 64, 64, 128, 256, [32, 64, 32], 2, torch.float16, False),
            (6, 128, 300, 256, 1024, [128, 64, 64], 4, torch.float16, False),
            (4, 32, 96, 128, 512, [64, 64, 32], 4, torch.bfloat16, False),
        ]
        for bits, group, rows, n, k, blocks, split, dtype, unshared in cases:
            with self.subTest(bits=bits, group=group, rows=rows, blocks=blocks):
                x, *weight = affine_args(bits, group, rows, n, k, DEVICE)
                args = (x.to(dtype), *weight)
                config = fragment_config(
                    blocks, metal_fragment_row_split=split, metal_fragment_share=True
                )
                out, msl = _run(affine_mm_f16, args, config)
                # The output rounds to x's dtype: bfloat keeps 8 bits.
                tol = 2e-3 if dtype == torch.float16 else 1e-2
                self._close(out, affine_reference(args, dtype), tol=tol)
                self._assert_nax(msl)
                self.assertFalse(fragment_transposed(msl))
                self.assertIn("_frag_share[", msl)
                self.assertIn("_sv = ", msl)
                if unshared:
                    plain, plain_msl = _run(
                        affine_mm_f16,
                        args,
                        fragment_config(blocks, metal_fragment_row_split=split),
                    )
                    self.assertTrue(fragment_transposed(plain_msl))
                    self.assertTrue(torch.equal(out, plain))
        # A K loop loading a tile ahead (``SharePipe``): x's loads issue a
        # tile early, the next K tile's shared tile is built from its
        # prefetched words during this tile's MMAs, and a SIMD group whose
        # rows all lie past M skips its MMAs.  M tails (100 and 77 rows: the
        # last tile's fourth, and second to fourth, SIMD groups past the
        # end), an N tail
        # (100 columns), a K tail (480), 4-, 5- and 6-bit codes, one- and
        # two-step K tiles, and a bfloat x (``MMA_FENCE``'s workarounds):
        # against float64, and equal to the same shared tiles built at their
        # own K tile.  x loads early where it is read four elements at a
        # time: a half x, over whole K tiles (a bfloat x's elements load
        # early on their own).
        pipelined = [
            (4, 32, 128, 256, 512, [64, 64, 32], torch.float16),
            (6, 128, 100, 128, 512, [64, 64, 64], torch.float16),
            (5, 64, 77, 192, 384, [64, 64, 64], torch.float16),
            (4, 32, 128, 100, 512, [64, 64, 64], torch.float16),
            (4, 32, 128, 256, 480, [64, 64, 64], torch.float16),
            (4, 32, 100, 256, 512, [64, 64, 64], torch.bfloat16),
            (6, 128, 77, 128, 512, [64, 64, 32], torch.bfloat16),
        ]
        for bits, group, rows, n, k, blocks, dtype in pipelined:
            with self.subTest(stages=2, bits=bits, rows=rows, n=n, k=k, dtype=dtype):
                x, *weight = affine_args(bits, group, rows, n, k, DEVICE)
                args = (x.to(dtype), *weight)
                knobs = {"metal_fragment_row_split": 4, "metal_fragment_share": True}
                config = fragment_config(blocks, range_num_stages=[2], **knobs)
                out, msl = _run(affine_mm_f16, args, config)
                tol = 2e-3 if dtype == torch.float16 else 1e-2
                self._close(out, affine_reference(args, dtype), tol=tol)
                vectors = dtype == torch.float16 and k % blocks[2] == 0
                self.assertEqual("_early_v" in msl, vectors)
                self.assertIn("(_frag_phase ^ 1) * ", msl)
                self.assertIn("if (offset_0 + _frag_sg * 16 < ", msl)
                plain, _ = _run(affine_mm_f16, args, fragment_config(blocks, **knobs))
                self.assertTrue(torch.equal(out, plain))
        with self.subTest(two_runs=True):
            # Two shared runs a K tile, each built at its own K tile.
            x = torch.randn(128, 256, device=DEVICE, dtype=torch.float16)
            y, z = (
                torch.randn(256, 64, device=DEVICE, dtype=torch.float16)
                for _ in range(2)
            )
            config = fragment_config(
                [64, 64, 32],
                metal_fragment_row_split=4,
                metal_fragment_share=True,
                range_num_stages=[2],
            )
            out, _, _ = run_with_msl(two_shared_rhs, (x, y, z), config)
            out_y, out_z = cast("tuple[torch.Tensor, torch.Tensor]", out)
            xd = x.cpu().double()
            self._close(out_y, xd @ (y.cpu().double() * 2), tol=2e-3)
            self._close(out_z, xd @ (z.cpu().double() * 4), tol=2e-3)
        with self.subTest(persistent=True):
            # Threadgroups that run the K loop once per output tile, over 3
            # K tiles: the runs' phase, not the K tile, alternates the tiles.
            args = affine_args(4, 32, 1024, 1024, 96, DEVICE)
            config = fragment_config(
                [64, 64, 32],
                metal_fragment_row_split=4,
                metal_fragment_share=True,
                pid_type="persistent_blocked",
                num_sm_multiplier=1,
            )
            out, _ = _run(affine_mm_f16, args, config)
            self._close(out, affine_reference(args, torch.float16), tol=2e-3)

    def test_code_windows(self) -> None:
        """3-, 5- and 6-bit codes, which straddle words, on the 16x16 atom:
        in lane order (``fragment_mma._lane_order``) a lane's run of codes
        read from an array window (``bit_windows``) at 8 and 16 rows under
        a K split, at K tiles of 128 and 64, and from a weight view one
        16-bit word into its buffer;
        natural order where no array window applies, over a K tail and
        from 16-bit words a row holds one more of (the next word
        unclamped); and natural order's windows of a step: the elements'
        own reads' outputs exactly, and float64's with the weight rounded
        to half."""
        cases = [
            (5, 128, 8, 1024, [16, 32, 128], True),
            (5, 128, 16, 1024, [16, 32, 128], True),
            (6, 64, 8, 1024, [16, 32, 128], True),
            (6, 128, 16, 1024, [16, 16, 64], True),
            (3, 64, 8, 1024, [16, 32, 128], True),
            (6, 64, 16, 1088, [16, 32, 128], False),
        ]
        for bits, group, rows, k, block, windowed in cases:
            with self.subTest(bits=bits, group=group, rows=rows, k=k, block=block):
                args = affine_args(bits, group, rows, 96, k, DEVICE)
                config = fragment_config(block, [1, 1, 32], num_warps=4)
                self._lane_run(args, config, windowed)
        config = fragment_config([16, 32, 128], [1, 1, 32], num_warps=4)
        with self.subTest(padded=True):
            args = affine_args(5, 64, 8, 96, 1024, DEVICE, padded=True)
            self._lane_run(args, config, False)
        with self.subTest(misaligned=True):
            # The weight a view one 16-bit word into its buffer, whose 32-bit
            # words the array window reads as their 16-bit halves.
            x, w, scales, biases = affine_args(5, 128, 8, 96, 1024, DEVICE)
            backing = torch.empty(w.numel() + 1, dtype=w.dtype, device=DEVICE)
            moved = backing[1:].view_as(w)
            moved.copy_(w)
            self._lane_run((x, moved, scales, biases), config, True)
        with self.subTest(natural=True):
            # Natural order's windows of a step (lane order off).
            args = affine_args(5, 128, 8, 96, 1024, DEVICE)
            with mock.patch.object(fragment_mma, "_lane_order", return_value=False):
                out, _, msl = run_with_msl(
                    affine_mm_f16, args, config, module_key="natural"
                )
                with mock.patch.object(bit_windows, "plan_windows", return_value=[]):
                    plain, _, _ = run_with_msl(
                        affine_mm_f16, args, config, module_key="natural plain"
                    )
            self.assertTrue(torch.equal(out, cast("torch.Tensor", plain)))
            self._close(out, affine_reference(args, torch.float16), tol=2e-3)
            self.assertIn("const uint _mbw0 = (", msl)

    def _lane_run(
        self, args: tuple[torch.Tensor, ...], config: helion.Config, windowed: bool
    ) -> None:
        out, msl = _run(affine_mm_f16, args, config)
        with mock.patch.object(bit_windows, "plan_windows", return_value=[]):
            plain, _, plain_msl = run_with_msl(
                affine_mm_f16, args, config, module_key=f"plain {config!r}"
            )
        # The elements' own reads give the same output, bit for bit.
        self.assertTrue(torch.equal(out, cast("torch.Tensor", plain)))
        self.assertNotIn("_mbw", plain_msl)
        self._close(out, affine_reference(args, torch.float16), tol=2e-3)
        self._assert_nax(msl)
        # Lane order where a lane's run takes an array window, else natural.
        lanes = "8 * _fs + 4 * ((_fi >> 3) & 1) + (_fi & 3)" in msl
        self.assertEqual(lanes, windowed)
        self.assertEqual(
            "const uint _mbw0_0 = (uint(_mbw0_r[_mbw0_w + 0])" in msl, windowed
        )

    def test_jagged_rows(self) -> None:
        """A jagged grouped GEMM (``jagged_rows``) on the 16x16 atom, bfloat
        and half: groups of 37, 0, 64 and 29 rows, N and K tails, rows split
        over 4 and 2 SIMD groups.  Each four of a lane's elements loads as
        one vector where all four are live (``fragment_mma.vector_view``'s
        guard: a's rows inside their group, b's columns inside N), and else
        on its own, masked, reading inside each dim (``INSIDE_LOAD``): tiles
        that straddle a group's end, N's last tile and the K tail take
        both."""
        for dtype, storage in ((torch.bfloat16, "ushort"), (torch.float16, "half")):
            args, ref = jagged_args((37, 0, 64, 29), 72, 40, dtype, DEVICE)
            for blocks, split in (([64, 32, 32], 4), ([32, 32, 32], 2)):
                with self.subTest(dtype=dtype, blocks=blocks, row_split=split):
                    config = fragment_config(
                        blocks, metal_fragment_row_split=split, loop_orders=[[2, 0, 1]]
                    )
                    out, msl = _run(jagged_rows, args, config)
                    self._close(out, ref)
                    self._assert_nax(msl)
                    self.assertRegex(msl, _MOVED_ROW)
                    self.assertNotRegex(msl, _WHOLE_OFFSET)
                    for tensor in ("a_packed", "b"):
                        self.assertIn(
                            f"_helion_packed4<packed_{storage}4>({tensor} + ", msl
                        )

    def test_held(self) -> None:
        """A bfloat value two stores read, held per element of the atom's
        accumulator in a lane's registers, 32 and 128 of them a lane."""
        x = torch.randn(64, 96, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(96, 64, device=DEVICE, dtype=torch.bfloat16)
        ref = (x.cpu().double() @ y.cpu().double()).to(torch.bfloat16).double()
        for blocks in ([32, 32, 32], [64, 64, 32]):
            with self.subTest(blocks=blocks):
                out, _, msl = run_with_msl(held_bfloat, (x, y), fragment_config(blocks))
                p, q = cast("tuple[torch.Tensor, torch.Tensor]", out)
                # One bfloat ulp: the float sum's order differs from torch's.
                self._close(p, ref, tol=8e-3)
                self._close(q, -2 * ref, tol=8e-3)
                self._assert_nax(msl)
                self.assertRegex(msl, r"bfloat _held_\d+\[\d+\];")

    def test_attention(self) -> None:
        """Attention (``examples/attention.py``, bfloat, S = 96): P built in
        place from the scores' blocks, row values over a lane's two rows of
        each block, over 1, 2 and 4 SIMD groups of 16 rows, queries hoisted,
        k and v from threadgroup tiles; and S = 80 in tiles of 32, whose
        last K tile is P's tail."""
        ex = import_example("attention")
        kernel = helion.kernel(
            ex.attention.fn, backend="metal", static_shapes=True, fast_math=True
        )
        q, k, v = (
            torch.randn(2, 3, 96, 128, device=DEVICE, dtype=torch.bfloat16)
            for _ in range(3)
        )
        for seq, block_m, split, knobs in (
            (96, 16, 1, {}),
            (96, 32, 2, {"metal_fragment_hoist": True}),
            (96, 64, 4, {"metal_fragment_hoist": True, "metal_fragment_stage": True}),
            (80, 16, 1, {}),
        ):
            with self.subTest(seq=seq, block_m=block_m, split=split, **knobs):
                qs, ks, vs = (t[:, :, :seq] for t in (q, k, v))
                ref, ref_lse = ex._attention_reference(
                    qs.cpu().float(), ks.cpu().float(), vs.cpu().float()
                )
                config = fragment_config(
                    [1, block_m, 32], metal_fragment_row_split=split, **knobs
                )
                (out, lse), _, msl = run_with_msl(kernel, (qs, ks, vs), config)
                self._close(cast("torch.Tensor", out), ref, tol=2e-2)
                self._close(cast("torch.Tensor", lse), ref_lse, tol=2e-2)
                self._assert_nax(msl)

    def test_two_ranges(self) -> None:
        """Attention over two key ranges in turn (``two_range_attention``)
        on the 16x16 atom, as on the 8x8 one."""
        _two_ranges(self, _TWO_RANGE_KNOBS)

    def test_grouped_scales(self) -> None:
        """:func:`_grouped_scales` on the 16x16 atom: in runs of bfloat
        fragments over a computed operand, every copy into an op's
        cooperative tensors at a constant index and an MMA fence before each
        B fragment's ops; in half ones, the copies in loops and no fence."""
        for dtype, msl in _grouped_scales(self, _GROUPED):
            self._assert_nax(msl)
            bf16 = dtype == torch.bfloat16
            self.assertEqual("for (short _e" in msl, not bf16)
            self.assertEqual("_nax_b[15] = " in msl, bf16)
            self.assertEqual("simdgroup_barrier(mem_flags::mem_none);" in msl, bf16)

    @pytest.mark.slow
    def test_grouped_scales_pairs(self) -> None:
        """:func:`_grouped_scales` over ``_GROUPED_PAIRS`` on the 16x16
        atom."""
        _grouped_scales(self, _GROUPED_PAIRS)

    def test_matmul2d_copy_repro(self) -> None:
        """The standalone MSL of ``matmul2d_copy_repro`` with the copies at
        constant indices, as the 16x16 atom's runs make them, against
        float64 (the copies in loops are wrong there; see its docstring)."""
        lib = torch.mps.compile_shader(matmul2d_copy_repro("constant"))  # type: ignore[attr-defined]
        p = torch.rand(16, 64).to(torch.bfloat16)
        codes = torch.randint(0, 16, (64, 128), dtype=torch.uint8)
        scales = (torch.rand(64, 4) * 0.2 + 0.05).half()
        didx = torch.arange(128, dtype=torch.int32)
        v = codes.double() * scales.double().repeat_interleave(32, 1)
        ref = p.double() @ v.to(torch.bfloat16).double()
        out = torch.zeros(16, 128, device=DEVICE)
        lib.pv_repro(
            *(t.to(DEVICE) for t in (p, codes, scales, didx)),
            out,
            64,
            threads=32,
            group_size=32,
        )
        self._close(out, ref, tol=1e-4)

    def test_causal_attention(self) -> None:
        """``examples/attention.py``'s causal_attention (bfloat), whose mask
        loads ``tile.index`` with new axes, over 1 and 2 SIMD groups of 16
        rows: 104 queries against 72 keys, so the last query tile has a
        tail and the last key tile 8 keys that its queries see."""
        ex = import_example("attention")
        kernel = helion.kernel(
            ex.causal_attention.fn, backend="metal", static_shapes=True, fast_math=True
        )
        q = torch.randn(2, 3, 104, 64, device=DEVICE, dtype=torch.bfloat16)
        k, v = (
            torch.randn(2, 3, 72, 64, device=DEVICE, dtype=torch.bfloat16)
            for _ in range(2)
        )
        s = q.cpu().double() @ k.cpu().double().transpose(-1, -2) / 8.0
        keep = torch.arange(104)[:, None] >= torch.arange(72)[None, :]
        p = torch.softmax(s.masked_fill(~keep, float("-inf")), -1)
        ref = p @ v.cpu().double()
        for block_m, split in ((16, 1), (32, 2)):
            with self.subTest(block_m=block_m, split=split):
                config = fragment_config(
                    [1, block_m, 32], metal_fragment_row_split=split
                )
                (out, _), _, msl = run_with_msl(kernel, (q, k, v), config)
                self._close(cast("torch.Tensor", out), ref, tol=2e-2)
                self._assert_nax(msl)

    def test_4bit_misaligned_view_window(self) -> None:
        """A 4-bit weight shifted by a non-16-byte storage offset
        (``backing[1:].view_as(w)``) uses lane-order narrow-word array windows
        and matches the float64 reference on M5 without misaligned vector UB."""
        x, w, scales, biases = affine_args(4, 128, 8, 64, 512, DEVICE)
        backing = torch.empty(w.numel() + 1, dtype=w.dtype, device=DEVICE)
        backing[1:].view_as(w).copy_(w)
        args = (x, backing[1:].view_as(w), scales, biases)
        config = fragment_config([16, 16, 128], num_warps=4)
        out, msl = _run(affine_mm_f16, args, config)
        self._close(out, affine_reference(args, torch.float16), tol=2e-3)
        self._assert_nax(msl)
        self.assertIn("const long _mbw0_x =", msl)

    def test_int8_nax_fragment_matmul_and_consecutive_splits(self) -> None:
        """Plain int8 x int8 -> int32 matmul (num_warps=1 and 4) and two
        consecutive split-K int8 loops verify exact int32 NAX results,
        packed_char4 loads, and the leading barrier in split combine."""

        @helion.kernel(backend="metal", static_shapes=True)
        def i8_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            m, k = a.size()
            n = b.size(0)
            out = torch.empty([m, n], dtype=torch.int32, device=a.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.int32)
                for tile_k in hl.tile(k):
                    acc = hl.dot(
                        a[tile_m, tile_k],
                        b[tile_n, tile_k].T,
                        acc=acc,
                        out_dtype=torch.int32,
                    )
                out[tile_m, tile_n] = acc
            return out

        @helion.kernel(backend="metal", static_shapes=True)
        def two_i8_splits(
            a1: torch.Tensor, b1: torch.Tensor, a2: torch.Tensor, b2: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m, k1 = a1.size()
            k2 = a2.size(1)
            n = b1.size(0)
            out1 = torch.empty([m, n], dtype=torch.int32, device=a1.device)
            out2 = torch.empty([m, n], dtype=torch.int32, device=a1.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc1 = hl.zeros([tile_m, tile_n], dtype=torch.int32)
                for tile_k in hl.tile(k1, block_size=64):
                    acc1 = hl.dot(
                        a1[tile_m, tile_k],
                        b1[tile_n, tile_k].T,
                        acc=acc1,
                        out_dtype=torch.int32,
                    )
                acc2 = hl.zeros([tile_m, tile_n], dtype=torch.int32)
                for tile_k in hl.tile(k2, block_size=64):
                    acc2 = hl.dot(
                        a2[tile_m, tile_k],
                        b2[tile_n, tile_k].T,
                        acc=acc2,
                        out_dtype=torch.int32,
                    )
                out1[tile_m, tile_n] = acc1
                out2[tile_m, tile_n] = acc2
            return out1, out2

        torch.manual_seed(0)
        a = torch.randint(-127, 128, (8, 512), dtype=torch.int8, device=DEVICE)
        b = torch.randint(-127, 128, (64, 512), dtype=torch.int8, device=DEVICE)
        ref = a.to(torch.int32) @ b.to(torch.int32).T
        for nw in (1, 4):
            with self.subTest(num_warps=nw):
                out, msl = _run(
                    i8_mm, (a, b), fragment_config([16, 32, 64], num_warps=nw)
                )
                self.assertIn("int8_t, int8_t, int", msl)
                self.assertIn("packed_char4", msl)
                self.assertTrue(torch.equal(out, ref))

        a2 = torch.randint(-127, 128, (8, 256), dtype=torch.int8, device=DEVICE)
        b2 = torch.randint(-127, 128, (64, 256), dtype=torch.int8, device=DEVICE)
        (o1, o2), _, msl2 = run_with_msl(
            two_i8_splits, (a, b, a2, b2), fragment_config([16, 32], num_warps=4)
        )
        self.assertTrue(torch.equal(cast("torch.Tensor", o1), ref))
        self.assertTrue(
            torch.equal(
                cast("torch.Tensor", o2), a2.to(torch.int32) @ b2.to(torch.int32).T
            )
        )
        self.assertIn("reinterpret_cast<threadgroup int*>(_frag_split)", msl2)

    def test_int8_nax_int32_fold_and_row_reduce(self) -> None:
        """Int32 folds over int32 products and row-reduction epilogues keep
        exact int32 precision above 2**24 (seed 16_777_217)."""

        @helion.kernel(backend="metal", static_shapes=True)
        def i8_int32_fold(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            m, k = a.size()
            n = b.size(0)
            out = torch.empty([m, n], dtype=torch.int32, device=a.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.full([tile_m, tile_n], 16_777_217, dtype=torch.int32)
                for tile_k in hl.tile(k, block_size=64):
                    d = hl.dot(
                        a[tile_m, tile_k], b[tile_n, tile_k].T, out_dtype=torch.int32
                    )
                    acc = acc + d * 2
                out[tile_m, tile_n] = acc
            return out

        @helion.kernel(backend="metal", static_shapes=True)
        def i8_row_reduce(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            m, k = a.size()
            n = b.size(0)
            out = torch.empty([m], dtype=torch.float32, device=a.device)
            for tile_m in hl.tile(m):
                acc = hl.full([tile_m, n], 16_777_217, dtype=torch.int32)
                for tile_k in hl.tile(k, block_size=64):
                    acc = hl.dot(
                        a[tile_m, tile_k],
                        b[:, tile_k].T,
                        acc=acc,
                        out_dtype=torch.int32,
                    )
                out[tile_m] = (acc - 16_777_216).to(torch.float32).sum(1)
            return out

        a = torch.zeros((16, 128), dtype=torch.int8, device=DEVICE)
        b = torch.zeros((32, 128), dtype=torch.int8, device=DEVICE)
        out_fold, _ = _run(i8_int32_fold, (a, b), fragment_config([16, 32]))
        self.assertTrue(
            torch.equal(
                out_fold,
                torch.full((16, 32), 16_777_217, dtype=torch.int32, device=DEVICE),
            )
        )
        out_red, _ = _run(
            i8_row_reduce, (a, b[:16].contiguous()), fragment_config([16])
        )
        self.assertTrue(
            torch.equal(
                out_red, torch.full((16,), 16.0, dtype=torch.float32, device=DEVICE)
            )
        )

    def test_int8_nax_fragment_8da4w_fold(self) -> None:
        """Grouped 8da4w linear (float32 fold over int32 centered nibble dot)
        lowers on 16x16 NAX fragments with narrow-word array windows,
        packed_char4 loads, and K-split across SIMD groups."""

        @helion.kernel(backend="metal", static_shapes=True)
        def w4a8_i8_fold(
            xq: torch.Tensor,
            s: torch.Tensor,
            xsum: torch.Tensor,
            w_u8: torch.Tensor,
            sc: torch.Tensor,
            off: torch.Tensor,
        ) -> torch.Tensor:
            m, k = xq.size()
            n = w_u8.size(0)
            gs = k // sc.size(0)
            tile_xs = k // xsum.size(1)
            out = torch.empty([m, n], dtype=torch.bfloat16, device=xq.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k, block_size=tile_xs):
                    byte = w_u8[tile_n, tile_k.index // 2].to(torch.int32)
                    nib = (byte >> ((tile_k.index % 2) * 4)[None, :]) & 0xF
                    d = hl.dot(
                        xq[tile_m, tile_k],
                        (nib - 8).to(torch.int8).T,
                        out_dtype=torch.int32,
                    ).to(torch.float32)
                    g = tile_k.begin // gs
                    scg = sc[g, tile_n].to(torch.float32)
                    offg = off[g, tile_n].to(torch.float32)
                    xs = xsum[tile_m, tile_k.begin // tile_xs]
                    acc = acc + (d + (8.0 + offg[None, :]) * xs[:, None]) * scg[None, :]
                out[tile_m, tile_n] = (acc * s[tile_m].to(torch.float32)[:, None]).to(
                    torch.bfloat16
                )
            return out

        torch.manual_seed(1)
        for m, k, tile_xs, nw in (
            (8, 512, 128, 4),
            (16, 512, 128, 4),
            (8, 512, 256, 2),
        ):
            with self.subTest(m=m, k=k, tile_xs=tile_xs, nw=nw):
                n, g = 64, k // 256
                xq = torch.randint(-127, 128, (m, k), dtype=torch.int8, device=DEVICE)
                s = torch.rand((m,), dtype=torch.float32, device=DEVICE) * 0.05 + 0.001
                xsum = xq.reshape(m, k // tile_xs, tile_xs).float().sum(-1)
                w_u8 = torch.randint(
                    0, 256, (n, k // 2), dtype=torch.uint8, device=DEVICE
                )
                sc = (
                    torch.rand((g, n), dtype=torch.float16, device=DEVICE) * 0.05
                    + 0.001
                )
                off = torch.full((g, n), -7.5, dtype=torch.float16, device=DEVICE)
                out, msl = _run(
                    w4a8_i8_fold,
                    (xq, s, xsum, w_u8, sc, off),
                    fragment_config([16, 32], num_warps=nw),
                )
                self.assertIn("int8_t, int8_t, int", msl)
                self.assertIn("const long _mbw0_x =", msl)
                self.assertIn("packed_char4", msl)
                self.assertNotIn("w_u8[", msl[msl.index("for (int offset_2") :])
                w_lo = w_u8.cpu().int() & 0xF
                w_hi = (w_u8.cpu().int() >> 4) & 0xF
                w_full = torch.stack([w_lo, w_hi], dim=-1).reshape(n, k).float()
                w_deq = (
                    w_full.reshape(n, g, 256) + off.cpu().T.float()[:, :, None]
                ) * sc.cpu().T.float()[:, :, None]
                ref = (
                    (xq.cpu().float() @ w_deq.reshape(n, k).T) * s.cpu()[:, None]
                ).to(torch.bfloat16)
                torch.testing.assert_close(out.cpu(), ref, rtol=1e-2, atol=1e-2)


class _TimedSearch(FiniteSearch):
    """A finite search that keeps its own measurements."""

    def benchmark_batch(
        self,
        configs: list[helion.Config],
        *,
        desc: str = "Benchmarking",
        raise_if_no_viable_config: bool = True,
    ) -> list[BenchmarkResult]:
        results = super().benchmark_batch(
            configs, desc=desc, raise_if_no_viable_config=raise_if_no_viable_config
        )
        self.timings = {r.config: r.perf for r in results}
        return results


@_requires_mps
class TestFragmentAutotune(unittest.TestCase):
    def _search(
        self,
        bound: BoundKernel,
        args: tuple[torch.Tensor, ...],
        configs: list[helion.Config],
    ) -> None:
        """The autotuner over ``configs`` compiles and times every one, both
        lowerings among them; which one wins is the GPU's call, not the
        test's."""
        search = _TimedSearch(bound, args, configs)
        search.autotune()
        timings = search.timings
        self.assertEqual(len(timings), len(configs))
        self.assertTrue(all(math.isfinite(t) for t in timings.values()), timings)
        lowerings = {c.config.get("metal_matmul", "mpp") for c in timings}
        self.assertEqual(lowerings, {"mpp", "fragment"})

    @pytest.mark.slow
    def test_autotune_times_every_seed(self) -> None:
        """A few-row nvfp4 matmul over the MPP default and the spec's seeds,
        fragments with and without tables."""
        (x, wq, s), _ = _quantized("nvfp4", 8, 4096, 4096)
        bound = nvfp4_rows.bind((x, wq, s))
        spec = bound.config_spec
        configs = [spec.default_config(), *_seeds(spec)]
        self.assertEqual(
            {bool(c.config.get("metal_tabulate_max_entries")) for c in configs},
            {False, True},
        )
        self._search(bound, (x, wq, s), configs)


if __name__ == "__main__":
    unittest.main()
