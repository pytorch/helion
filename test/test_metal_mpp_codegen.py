"""Which lowering a Metal matmul takes, read from the MSL a CPU bind renders:
MPP's matmul2d, or the Scalar contraction.  Binds CPU tensors only; the GPU
module ``test_metal_mpp_matmul.py`` compiles and runs MPP kernels."""

from __future__ import annotations

import ast
import functools
import itertools
from itertools import starmap
import re
import textwrap
import unittest
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.metal import coop_layout
from helion._compiler.metal.lane_fold import MSL_SCALAR_BYTES
from helion._compiler.metal.metal_jit import least_threadgroup_buffers
from helion._compiler.metal.metal_jit import least_threadgroup_bytes
from helion._compiler.metal.mpp_matmul import INVARIANT_VIEWS_GLOBAL
from helion._compiler.metal.mpp_matmul import stride_hint
from helion._compiler.metal.reduction import TG_BUFFER_GLOBAL_PREFIX
from helion._testing import skipUnlessBackends
from helion._testing.metal import Q_VIEW
from helion._testing.metal import attention_dot_acc
from helion._testing.metal import attention_q_before_loop
from helion._testing.metal import attention_q_before_loop_into
from helion._testing.metal import attention_split_p
from helion._testing.metal import attention_v_converted
from helion._testing.metal import bits_scaled_products
from helion._testing.metal import chained_addmm
from helion._testing.metal import chained_addmm_scaled
from helion._testing.metal import chained_around_another
from helion._testing.metal import int_row_sums
from helion._testing.metal import msl_renderer
from helion._testing.metal import render_code_and_msl
from helion._testing.metal import render_msl
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

F32 = torch.float32
I32 = torch.int32


def _float_args() -> tuple[torch.Tensor, torch.Tensor]:
    return torch.randn(32, 64), torch.randn(64, 32)


def _int8_args() -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.randint(-128, 128, (32, 64), dtype=torch.int8),
        torch.randint(-128, 128, (64, 32), dtype=torch.int8),
    )


@helion.kernel(backend="metal", static_shapes=True)
def dot_beside_a_branch_product(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Two int8 hl.dot calls in one K loop: one with an acc, and one with
    none under an ``if``, outside its K loop's own body."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=I32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=I32)
        last = hl.zeros([tile_m, tile_n], dtype=I32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
            if tile_k.begin >= 0:
                last = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], out_dtype=I32)
        out[tile_m, tile_n] = acc + last
    return out


@helion.kernel(backend="metal", static_shapes=True)
def carry_reads_its_seed(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A per-tile product updating a carry whose update reads the fill the
    carry was seeded from."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        seed = hl.full([tile_m, tile_n], 0.5, dtype=F32)
        acc = seed
        for tile_k in hl.tile(k):
            acc = acc + torch.mm(x[tile_m, tile_k], y[tile_k, tile_n]) * seed
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def per_tile_dot(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """acc + an hl.dot without an acc argument, per K tile, in the acc's dtype."""
    m, k = x.size()
    n = y.size(1)
    dtype = I32 if x.dtype == torch.int8 else F32
    out = torch.empty([m, n], dtype=dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=dtype)
        for tile_k in hl.tile(k):
            acc = acc + hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], out_dtype=dtype)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def seeded_int_acc(
    x: torch.Tensor, y: torch.Tensor, seed: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    out = torch.empty_like(seed)
    for tm, tn in hl.tile([m, y.size(1)]):
        acc = seed[tm, tn]
        for tk in hl.tile(k):
            acc = hl.dot(x[tm, tk], y[tk, tn], acc=acc)
        out[tm, tn] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def one_seed_product_first(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """One hl.zeros seeding two K loops' carries: a per-tile product's
    (acc + mm), then an accumulator's (addmm)."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        seed = hl.zeros([tile_m, tile_n], dtype=F32)
        acc1 = seed
        acc2 = seed
        for tile_k in hl.tile(k):
            acc1 = acc1 + torch.mm(x[tile_m, tile_k], y[tile_k, tile_n])
        for tile_k in hl.tile(k):
            acc2 = torch.addmm(acc2, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc1 + acc2
    return out


@helion.kernel(backend="metal", static_shapes=True)
def one_seed_group_first(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """one_seed_product_first with the two K loops swapped."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        seed = hl.zeros([tile_m, tile_n], dtype=F32)
        acc1 = seed
        acc2 = seed
        for tile_k in hl.tile(k):
            acc2 = torch.addmm(acc2, x[tile_m, tile_k], y[tile_k, tile_n])
        for tile_k in hl.tile(k):
            acc1 = acc1 + torch.mm(x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc1 + acc2
    return out


@helion.kernel(backend="metal", static_shapes=True)
def mm_store(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """A K loop's accumulator, plus a bias read in the epilogue, stored into
    ``out`` (whatever its dtype and strides)."""
    m, k = x.size()
    n = y.size(1)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = (acc + 0.5).to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def mm_store_masked(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A K loop's accumulator stored under a mask of its own."""
    m, k = x.size()
    n = y.size(1)
    out = torch.zeros([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        keep = (tile_n.index < 40)[None, :]
        hl.store(out, [tile_m, tile_n], acc.to(x.dtype), extra_mask=keep)
    return out


@helion.kernel(backend="metal", static_shapes=False)
def mm_store_last(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """A K loop's accumulator stored into the last of ``z.size(0)``
    matrices: a negative literal index into a dim of symbolic size, beside
    tile dims of static strides."""
    m = hl.specialize(x.size(0))
    k = hl.specialize(x.size(1))
    n = hl.specialize(y.size(1))
    hl.specialize(x.stride(0))
    hl.specialize(x.stride(1))
    hl.specialize(y.stride(0))
    hl.specialize(y.stride(1))
    out = torch.zeros([z.size(0), m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[-1, tile_m, tile_n] = acc
    return out


_STORE_CONFIG = helion.Config(block_sizes=[32, 64, 32], num_warps=4)


@helion.kernel(backend="metal", static_shapes=True)
def codes_by_k(
    x: torch.Tensor, wpt: torch.Tensor, signed: hl.constexpr
) -> torch.Tensor:
    """x times 4-bit codes unpacked from wpt [N, K / 2], two to a byte along
    K: signed codes (``(c ^ 8) - 8``) or the unsigned ones."""
    m, k = x.size()
    n = wpt.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32 if x.dtype != torch.int8 else I32)
        for tile_k in hl.tile(k):
            byte = wpt[tile_n, tile_k.index // 2].to(I32)
            c = (byte >> ((tile_k.index % 2) * 4)[None, :]) & 0xF
            if signed:
                c = (c ^ 8) - 8
            acc = hl.dot(x[tile_m, tile_k], c.to(x.dtype).T, acc=acc)
        out[tile_m, tile_n] = acc.to(F32)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def codes_fold_by_k(x: torch.Tensor, wpt: torch.Tensor) -> torch.Tensor:
    """codes_by_k's signed codes beside an int8 x, each K tile's product
    folded into a float32 carry: the op starts each tile's product
    afresh."""
    m, k = x.size()
    n = wpt.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            byte = wpt[tile_n, tile_k.index // 2].to(I32)
            c = (((byte >> ((tile_k.index % 2) * 4)[None, :]) & 0xF) ^ 8) - 8
            acc = acc + hl.dot(x[tile_m, tile_k], c.to(torch.int8).T).to(F32)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def codes_by_k_steps(
    x: torch.Tensor, wks: torch.Tensor, signed: hl.constexpr, tile: hl.constexpr
) -> torch.Tensor:
    """codes_by_k over K-step-major bytes wks [K / S, N, S / 2], each S-code
    K step's rows contiguous: a K tile of ``tile`` codes reads its step's
    bytes from the step's start."""
    m, k = x.size()
    _, n, half = wks.size()
    step = 2 * half
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32 if x.dtype != torch.int8 else I32)
        for tile_k in hl.tile(k, block_size=tile):
            local = tile_k.index - tile_k.begin
            byte = wks[tile_k.begin // step, tile_n, local // 2].to(I32)
            c = (byte >> ((tile_k.index % 2) * 4)[None, :]) & 0xF
            if signed:
                c = (c ^ 8) - 8
            acc = hl.dot(x[tile_m, tile_k], c.to(x.dtype).T, acc=acc)
        out[tile_m, tile_n] = acc.to(F32)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def codes_by_rows(x: torch.Tensor, wkn: torch.Tensor) -> torch.Tensor:
    """Codes unpacked as [K, N] from [K / 2, N] bytes whose K dim has unit
    stride."""
    m, k = x.size()
    n = wkn.size(1)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            byte = wkn[tile_k.index // 2, tile_n].to(I32)
            c = (byte >> ((tile_k.index % 2) * 4)[:, None]) & 0xF
            acc = hl.dot(x[tile_m, tile_k], c.to(x.dtype), acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def codes_by_n(x: torch.Tensor, wp: torch.Tensor) -> torch.Tensor:
    """Codes packed two to a byte along K in a [K / 2, N] tensor whose unit
    stride is N's: no 4-bit layout MPP reads."""
    m, k = x.size()
    n = wp.size(1)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            byte = wp[tile_k.index // 2, tile_n].to(I32)
            c = (byte >> ((tile_k.index % 2) * 4)[:, None]) & 0xF
            acc = hl.dot(x[tile_m, tile_k], c.to(x.dtype), acc=acc)
        out[tile_m, tile_n] = acc
    return out


class TestMppTileStore(unittest.TestCase):
    """A store of an MPP group's whole tile into a tensor whose N dim has
    unit stride writes the element loop's values into a cooperative tensor
    of the tensor's dtype, then stores it to a view of the tile with one
    ``cooperative_tensor::store``; any other store keeps its element-wise
    form."""

    def _msl(
        self, dtype: torch.dtype, out: torch.Tensor | None, kernel=mm_store
    ) -> str:
        x, y = torch.randn(80, 96).to(dtype), torch.randn(96, 72).to(dtype)
        args = (x, y) if kernel is mm_store_masked else (x, y, out)
        return render_msl(kernel, args, _STORE_CONFIG)

    def test_tile_store(self) -> None:
        """fp16, bf16 and fp32 inputs store into their own dtype; the view
        clips the edge tiles (80 x 72 over 32 x 64)."""
        for dtype, msl_type in (
            (torch.float16, "half"),
            (torch.bfloat16, "bfloat"),
            (F32, "float"),
        ):
            with self.subTest(dtype=dtype):
                msl = self._msl(dtype, torch.empty(80, 72, dtype=dtype))
                self.assertRegex(
                    msl,
                    r"auto _mpp_store0 = _mpp_op_0\.get_destination_cooperative_"
                    rf"tensor<[^;]*, {msl_type}>\(\);",
                )
                self.assertIn(f"_mpp_store0[_ei] = static_cast<{msl_type}>(", msl)
                self.assertRegex(
                    msl,
                    rf"auto _mpp_store0_view = tensor<device {msl_type}, "
                    r"dextents<int32_t, 2>, tensor_inline>\(out \+ [^;]*"
                    r"\(int\)metal::min\(\(long\)\(72\) - \(long\)\(offset_1\), "
                    r"\(long\)64\), \(int\)metal::min\(\(long\)\(80\) - "
                    r"\(long\)\(offset_0\), \(long\)32\)\), "
                    r"metal::array<int32_t, 2>\(\{1, 72\}\)\);",
                )
                self.assertIn("_mpp_store0.store(_mpp_store0_view);", msl)
                self.assertNotIn("out[", msl)

    def test_element_stores(self) -> None:
        """A column-major output (MPP's destination handle lists N first and
        has no transpose flag), a dtype the op's destination can't take
        (half inputs, bfloat output), a store with a mask of its own, a
        stride past int32 (MPP tensor handles hold int32 strides) and a
        negative literal index into a dim of symbolic size, which no view
        names, keep the element-wise store."""
        h = torch.float16
        wide = torch.empty_strided((1, 32), (2**31, 1))
        last = (torch.randn(64, 32), torch.randn(32, 64), torch.randn(3, 1, 1))
        for name, msl in (
            ("column-major", self._msl(h, torch.empty(72, 80, dtype=h).T)),
            (
                "bfloat from half",
                self._msl(h, torch.empty(80, 72, dtype=torch.bfloat16)),
            ),
            ("masked", self._msl(h, None, mm_store_masked)),
            (
                "stride past int32",
                render_msl(
                    mm_store,
                    (torch.randn(1, 32), torch.randn(32, 32), wide),
                    helion.Config(block_sizes=[16, 32, 32], metal_matmul="mpp"),
                ),
            ),
            (
                "last of a symbolic dim",
                render_msl(
                    mm_store_last,
                    last,
                    helion.Config(block_sizes=[32, 32, 32], metal_matmul="mpp"),
                ),
            ),
        ):
            with self.subTest(store=name):
                self.assertIn("matmul2d_descriptor", msl)
                self.assertNotIn("_mpp_store", msl)
                self.assertIn("out[", msl)


@helion.kernel(backend="metal", static_shapes=True)
def grouped_int8_products(
    xq: torch.Tensor, q: torch.Tensor, sx: torch.Tensor, sw: torch.Tensor
) -> torch.Tensor:
    """W4A8's step: each 32-deep K tile's int32 product of int8 activations
    and 4-bit codes shifted to int8 (a staged operand), scaled by its row's
    and column's group scales into a float carry."""
    m, k = xq.size()
    n = q.size(1)
    out = torch.empty([m, n], dtype=torch.float16, device=xq.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k, block_size=32):
            g = tile_k.begin // 32
            w = (q[tile_k, tile_n].to(I32) - 8).to(torch.int8)
            d = hl.dot(xq[tile_m, tile_k], w, out_dtype=I32)
            acc = acc + d.to(F32) * sx[tile_m, g][:, None] * sw[g, tile_n][None, :]
        out[tile_m, tile_n] = acc.to(torch.float16)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def mm_of_an_alias(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """x @ y, the accumulator detached each K tile."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc.detach(), x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def dot_transposed_accumulator(
    a: torch.Tensor, b: torch.Tensor, t: torch.Tensor
) -> torch.Tensor:
    """An accumulator bound to the other tile's lanes (``t[tm, tn].T``),
    stored back transposed, so no store meets it at another block."""
    m, k = a.shape
    _, n = b.shape
    out = torch.empty([n, m], dtype=torch.float32, device=a.device)
    for tm, tn in hl.tile([m, n]):
        acc = t[tm, tn].T
        for tk in hl.tile(k):
            acc = hl.dot(a[tm, tk], b[tk, tn], acc=acc)
        out[tn, tm] = acc
    return out


class TestMppCodegen(unittest.TestCase):
    def test_int8_carry_exact_past_float_precision(self) -> None:
        config = helion.Config(block_sizes=[32, 16], num_warps=4, metal_matmul="mpp")

        def args(k: int) -> tuple[torch.Tensor, torch.Tensor, int]:
            return (
                torch.empty(32, k, dtype=torch.int8),
                torch.empty(k, 128, dtype=torch.int8),
                1 << 24,
            )

        # Even -128 times -128 cannot exceed 2**24 at K=1024.
        safe = render_msl(int_row_sums, args(1024), config)
        self.assertNotIn("_mpp_hi_", safe)
        inputs = args(1072)
        _, render = msl_renderer(int_row_sums, inputs, config)
        split = render(inputs)
        self.assertIn(
            "auto _mpp_hi_0 = _mpp_op_0.get_destination_cooperative_tensor", split
        )
        run = split.index("_mpp_op_0.run(")
        carry = split.index("uint(_mpp_hi_0[_e]) << 16", run)
        self.assertIn("int(_mpp_bits & 65535u)", split[carry:])
        self.assertIn("_mpp_hi_0[_e] = int(_mpp_bits >> 16)", split[carry:])
        self.assertIn(
            "auto _fv = as_type<int>((uint(_mpp_hi_0[_ei]) << 16) | uint((*_it)));",
            split,
        )
        with patch.object(coop_layout, "exact_int8_accumulation", return_value=True):
            direct = render(inputs)
        self.assertIn("_mpp_op_0.run(", direct)
        self.assertNotIn("_mpp_hi_", direct)

    def test_int8_staged_seed_needs_both_halves_even_for_short_k(self) -> None:
        config = helion.Config(block_sizes=[16, 16, 16], metal_matmul="mpp")
        args = (*_int8_args(), torch.empty(32, 32, dtype=I32))
        msl = render_msl(seeded_int_acc, args, config)
        self.assertIn("uint _mpp_bits = uint(_mpp_seed", msl)
        self.assertIn("_mpp_hi_0[_ei] = int(_mpp_bits >> 16)", msl)
        self.assertIn("as_type<int>((uint(_mpp_hi_0[_ei]) << 16) | uint((*_it)))", msl)

    def test_transposed_accumulator_refused_at_the_matmul(self) -> None:
        """The accumulator meets the product, whose dims are its operands':
        hl.dot's result has the accumulator's own shape, so the check doesn't
        compare it with the result."""
        args = (torch.randn(64, 32), torch.randn(32, 64), torch.randn(64, 64))
        with self.assertRaisesRegex(exc.BackendUnsupported, "a matmul accumulator"):
            render_msl(
                dot_transposed_accumulator,
                args,
                helion.Config(block_sizes=[16, 16, 32], metal_matmul="scalar"),
            )

    def test_dot_into_a_carry_beside_a_reduction(self) -> None:
        """``attention_dot_acc`` renders: an hl.dot into ``acc`` returns
        ``acc``'s shape.  With its operands' dims instead (V's head dim among
        them), the loop that carries ``acc`` beside the running max of a bf16
        product taken in float32 failed the check for a reduction broadcast
        across two tile axes (``ShapeMismatch``) before any lowering ran."""
        q, k, v = (torch.randn(2, n, 64, dtype=torch.bfloat16) for n in (32, 128, 128))
        config = helion.Config(block_sizes=[1, 16, 32], metal_matmul="scalar")
        render_msl(attention_dot_acc, (q, k, v), config)

    def test_dot_the_planner_skips_keeps_every_dot_scalar(self) -> None:
        """An hl.dot without an acc argument outside its K loop's body is no
        per-tile product the planner takes, so neither dot of the kernel runs
        on MPP: both stay on the Scalar contraction, at a config whose
        threads MPP would reject."""
        config = helion.Config(block_sizes=[16, 16, 16], num_threads=[1, 1, 16])
        msl = render_msl(dot_beside_a_branch_product, _int8_args(), config)
        self.assertNotIn("_helion_mpp_run", msl)
        self.assertNotIn("matmul2d_descriptor", msl)

    def test_carry_reading_its_seed_is_not_folded(self) -> None:
        """The fill is the carry's own storage, which a fold updates in place,
        so the carry is no fold: the product is read through its
        materialization, and the MSL generates.  (Through a value computed
        from the seed: TestMppFold.test_kept_in_the_scalar_layout.)"""
        config = helion.Config(block_sizes=[16, 16, 16])
        msl = render_msl(carry_reads_its_seed, _float_args(), config)
        self.assertIn("matmul2d_descriptor", msl)
        self.assertIn("_mpp_mat", msl)

    def test_fold_beside_a_group_of_its_seed(self) -> None:
        """A seed the accumulator group's op updates in place is no storage
        for a fold: the per-tile product is read through its
        materialization, whichever loop comes first in the source (the fold
        is planned after every group has claimed its storage)."""
        config = helion.Config(block_sizes=[16, 16, 16, 16], metal_matmul="mpp")
        for kernel in (one_seed_product_first, one_seed_group_first):
            msl = render_msl(kernel, _float_args(), config)
            self.assertIn("matmul2d_descriptor", msl)
            self.assertIn("_mpp_mat", msl)

    def test_fold_decoding_bits(self) -> None:
        """A fold's update may decode a scale from its bits: an element loop
        recomputes a same-width bitcast and the alias it traces with.  MPP
        keeps the carry in the product's layout, with no materialization of
        the product, and the fragment run takes the kernel, where it refused
        the product's read in the Scalar layout."""
        args = (
            torch.randn(16, 128),
            torch.randn(64, 128),
            torch.randn(64, 4).half().view(torch.int16),
        )
        for config, op in (
            (helion.Config(block_sizes=[16, 16], metal_matmul="mpp"), "matmul2d"),
            (
                helion.Config(
                    block_sizes=[8, 32], num_warps=1, metal_matmul="fragment"
                ),
                "simdgroup_multiply_accumulate",
            ),
        ):
            with self.subTest(config=config):
                code, msl = render_code_and_msl(bits_scaled_products, args, config)
                self.assertEqual(code.count("fold=True"), 1)
                self.assertIn(op, msl)
                self.assertNotIn("_mpp_mat", msl)
                self.assertIn("as_type<half>", msl)

    def test_alias_of_the_carry_refused(self) -> None:
        """An alias of a K loop's carry is no element-wise update of its
        accumulator: the alias would name the cooperative tensor's storage
        (``acc.detach()`` traces as one)."""
        with self.assertRaisesRegex(exc.BackendUnsupported, "by alias"):
            render_msl(
                mm_of_an_alias,
                (torch.randn(32, 64), torch.randn(64, 32)),
                helion.Config(block_sizes=[16, 16, 16], metal_matmul="mpp"),
            )

    def test_float_carry_of_int8_products_in_registers(self) -> None:
        """W4A8's float carry of int8 products is a fold held as int32 bits:
        no materialization of the product per K tile, so the threadgroup
        holds only the staged operand, and a 128 x 128 tile, which a
        materialization (64 KiB of int32) would not fit, renders."""
        args = (
            torch.randint(-127, 128, (256, 128), dtype=torch.int8),
            torch.randint(0, 16, (128, 256), dtype=torch.uint8),
            torch.rand(256, 4),
            torch.rand(4, 256),
        )
        for block, warps in (([64, 64], 4), ([128, 128], 8)):
            with self.subTest(block=block):
                config = helion.Config(
                    block_sizes=block, num_warps=warps, metal_matmul="mpp"
                )
                msl = render_msl(grouped_int8_products, args, config)
                self.assertIn("acc[_e] = as_type<int>(0.0f);", msl)
                self.assertIn("*_it = as_type<int>(static_cast<float>(", msl)
                self.assertNotIn("_mpp_mat", msl)
                # The staged rhs: 32 rows of K by the N block, as int8.
                self.assertRegex(
                    msl, rf"threadgroup char _mpp_tile\w*\[{32 * block[1]}\]"
                )

    def test_per_tile_dot(self) -> None:
        """A per-K-tile hl.dot takes MPP from float and int8 operands alike;
        a config without metal_matmul that MPP can't run falls back
        (``search_surface.MatmulFallback``): a K tile of 512 to the scalar
        contraction."""
        config = helion.Config(block_sizes=[16, 16, 16])
        for args in (_int8_args(), _float_args()):
            msl = render_msl(per_tile_dot, args, config)
            self.assertIn("matmul2d_descriptor", msl)
        deep = (torch.randn(32, 1024), torch.randn(1024, 32))
        msl = render_msl(per_tile_dot, deep, helion.Config(block_sizes=[16, 16, 512]))
        self.assertNotIn("matmul2d_descriptor", msl)

    def test_four_bit_codes_by_k(self) -> None:
        """4-bit codes unpacked along K are the op's 4-bit view of their
        bytes: signed ones ``int4b_format`` beside an int8 or half left,
        unsigned ones ``uint4b_format`` beside a half left, read straight
        from device memory.  Unsigned codes beside an int8 left (MPP has no
        int8 x uint4b op) and codes packed along K in bytes whose unit
        stride is N's stay computed, staged operands."""
        config = helion.Config(
            block_sizes=[32, 64, 64], num_warps=4, metal_matmul="mpp"
        )
        wpt = torch.randint(0, 256, (64, 64), dtype=torch.uint8)
        x8 = torch.randint(-127, 128, (32, 128), dtype=torch.int8)
        x16 = torch.randn(32, 128).half()
        for x, signed, fmt in (
            (x8, True, "int4b_format"),
            (x16, True, "int4b_format"),
            (x16, False, "uint4b_format"),
        ):
            with self.subTest(dtype=x.dtype, signed=signed):
                msl = render_msl(codes_by_k, (x, wpt, signed), config)
                # Every tile whole: the view's extents are static.
                self.assertIn(
                    f"tensor<device {fmt}, extents<int32_t, 64, 64>, tensor_inline>("
                    "(device uchar*)(wpt) + ",
                    msl,
                )
                # K is the bytes' unit-stride dim: the descriptor transposes B.
                self.assertIn("matmul2d_descriptor(32, 64, 64, false, true,", msl)
                self.assertNotIn("_mpp_tile", msl)
                self.assertNotIn("threadgroup_barrier", msl)
        for msl in (
            render_msl(codes_by_k, (x8, wpt, False), config),
            render_msl(codes_by_n, (x16, wpt), config),
        ):
            self.assertNotIn("4b_format", msl)
            # Staged: threads write the codes into threadgroup memory.
            self.assertIn("threadgroup_barrier", msl)
        # One column of codes ([K / 2, 1]): a dim of size 1, which Helion's
        # loads repeat along any tile, stays staged.
        one = torch.randint(0, 256, (64, 1), dtype=torch.uint8)
        msl = render_msl(codes_by_rows, (x16, one), config)
        self.assertNotIn("4b_format", msl)
        self.assertIn("threadgroup_barrier", msl)

    @pytest.mark.m5
    def test_four_bit_codes_by_odd_k(self) -> None:
        """A K loop ending in an odd code keeps the codes a computed, staged
        operand: MPP's 4-bit view reads the last byte's other code there.
        An int8 left then makes the op int8 x int8, so an odd K long enough
        for its sum to pass 2**24, which GPUs before the M5 round, takes no
        MPP op, while a per-K-tile product, which sums one tile, keeps its
        op; K-step-major codes that a partial last step keeps computed at
        any K stay the MPP operand they were."""
        config = helion.Config(
            block_sizes=[32, 64, 64], num_warps=4, metal_matmul="mpp"
        )
        wpt = torch.randint(0, 256, (64, 136), dtype=torch.uint8)
        x8 = torch.randint(-127, 128, (32, 271), dtype=torch.int8)
        for x, signed in ((x8, True), (torch.randn(32, 271).half(), False)):
            with self.subTest(dtype=x.dtype):
                msl = render_msl(codes_by_k, (x, wpt, signed), config)
                self.assertNotIn("4b_format", msl)
                self.assertIn("matmul2d_descriptor", msl)
                self.assertIn("threadgroup_barrier", msl)
        long = torch.randint(-127, 128, (32, 16399), dtype=torch.int8)
        wide = torch.randint(0, 256, (64, 8200), dtype=torch.uint8)
        msl = render_msl(codes_by_k, (long, wide, True), config)
        self.assertNotIn("matmul2d_descriptor", msl)
        steps = torch.randint(0, 256, (257, 64, 32), dtype=torch.uint8)
        msl = render_msl(
            codes_by_k_steps,
            (long, steps, True, 64),
            helion.Config(block_sizes=[32, 64], num_warps=4, metal_matmul="mpp"),
        )
        self.assertNotIn("4b_format", msl)
        self.assertIn("matmul2d_descriptor", msl)
        # A per-K-tile product sums one tile, whose fold adds the rest
        # element-wise: it keeps its MPP op at any odd K.
        for x, w in ((x8, wpt), (long, wide)):
            with self.subTest(k=x.size(1)):
                code, msl = render_code_and_msl(codes_fold_by_k, (x, w), config)
                self.assertIn("fold=True, bits='float'", code)
                self.assertNotIn("4b_format", msl)
                self.assertIn("matmul2d_descriptor", msl)

    def test_four_bit_codes_by_k_steps(self) -> None:
        """K-step-major bytes [K / S, N, S / 2] (``codes_by_k_steps``) are the
        op's 4-bit view of one step when each K tile is a whole step: the
        step index, uniform, moves the handle's base by the step's stride in
        codes (two to a byte), and a step's rows lie S codes apart."""
        config = helion.Config(block_sizes=[32, 64], num_warps=4, metal_matmul="mpp")
        wks = torch.randint(0, 256, (2, 64, 32), dtype=torch.uint8)
        x8 = torch.randint(-127, 128, (32, 128), dtype=torch.int8)
        x16 = torch.randn(32, 128).half()
        for x, signed, fmt in (
            (x8, True, "int4b_format"),
            (x16, True, "int4b_format"),
            (x16, False, "uint4b_format"),
        ):
            with self.subTest(dtype=x.dtype, signed=signed):
                msl = render_msl(codes_by_k_steps, (x, wks, signed, 64), config)
                handle = re.search(
                    rf"tensor<device {fmt}, extents<int32_t, 64, 64>, tensor_inline>\("
                    r"\(device uchar\*\)\(wks\) \+ \(\((.*?)\) / 2\), "
                    r"extents<int32_t, 64, 64>\(\), metal::array<int32_t, 2>\(\{1, 64\}\)\);",
                    msl,
                )
                assert handle is not None, msl
                # The step's stride, 64 rows of 32 bytes, counted in codes
                # (doubled at compile time: no int product in the MSL).
                self.assertIn(" * 4096", handle.group(1))
                self.assertIn("matmul2d_descriptor(32, 64, 64, false, true,", msl)
                self.assertNotIn("_mpp_tile", msl)
                self.assertNotIn("threadgroup_barrier", msl)

    def test_four_bit_codes_by_k_steps_need_whole_steps(self) -> None:
        """A K tile that is less than its step, or a K loop whose last tile
        ends inside one, reads less than the step's codes, which a view of
        the whole step would sum: the codes stay a computed, staged
        operand."""
        config = helion.Config(block_sizes=[32, 64], num_warps=4, metal_matmul="mpp")
        x16 = torch.randn(32, 128).half()
        wks = torch.randint(0, 256, (2, 64, 32), dtype=torch.uint8)
        tail = torch.randn(32, 96).half()
        for x, tile in ((x16, 32), (tail, 64)):
            with self.subTest(k=x.size(1), tile=tile):
                msl = render_msl(codes_by_k_steps, (x, wks, True, tile), config)
                self.assertNotIn("4b_format", msl)
                self.assertIn("threadgroup_barrier", msl)

    def test_four_bit_codes_past_an_int32_span_stay_staged(self) -> None:
        """Bytes whose N stride takes an op tile's codes past 2**31 elements,
        which an MPP handle can't index, stay a computed operand: two rows
        2**24 bytes apart under an N tile of 128 (64 fits: 64 + 63 * 2 *
        2**24 < 2**31)."""
        config = helion.Config(
            block_sizes=[32, 128, 64], num_warps=4, metal_matmul="mpp"
        )
        x16 = torch.randn(32, 128).half()
        wpt = torch.zeros((1 << 24) + 64, dtype=torch.uint8).as_strided(
            (2, 64), (1 << 24, 1)
        )
        msl = render_msl(codes_by_k, (x16, wpt, False), config)
        self.assertNotIn("4b_format", msl)
        self.assertIn("threadgroup_barrier", msl)

    def test_four_bit_formats_from_macos_27(self) -> None:
        """MPP's 4-bit formats arrive with macOS 27: a kernel that runs on an
        older one keeps its codes a computed operand.  Codegen bound on CPU
        tensors takes them to exist."""
        self.assertTrue(coop_layout.mpp_4bit_formats(on_gpu=False))
        for macos in (False, True):
            with patch.object(
                coop_layout, "macos_major", return_value=27 if macos else 26
            ):
                self.assertEqual(coop_layout.mpp_4bit_formats(on_gpu=True), macos)


@functools.cache
def _q_before_loop(
    block_sizes: tuple[int, ...], num_warps: int = 4, keys: int = 256
) -> tuple[str, str]:
    """``attention_q_before_loop``'s generated module and MSL at
    ``block_sizes`` and ``num_warps``, over ``keys`` keys."""
    h = torch.float16
    args = (
        torch.randn(2, 64, 128, dtype=h),
        torch.randn(2, keys, 128, dtype=h),
        torch.randn(2, keys, 128, dtype=h),
    )
    config = helion.Config(
        block_sizes=list(block_sizes), num_warps=num_warps, metal_matmul="mpp"
    )
    return render_code_and_msl(attention_q_before_loop, args, config)


@helion.kernel(backend="metal", static_shapes=True)
def chunk_keys(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, chunks: int
) -> torch.Tensor:
    """Each of ``chunks`` (a constant) chunks of keys' unnormalized partial
    attention (flash decoding), its key loop bounded by the chunk's span."""
    g, r, d = q.size()
    n = k.size(1)
    hl.specialize(d)
    chunks = hl.specialize(chunks)
    span = (n + chunks - 1) // chunks
    o = torch.empty([chunks, g, r, d], dtype=torch.float32, device=q.device)
    for tile_c, tile_g, tile_r in hl.tile([chunks, g, r], block_size=[1, None, None]):
        begin = tile_c.begin * span
        end = min(begin + span, n)
        m_i = hl.full([tile_g, tile_r], float("-inf"), dtype=torch.float32)
        acc = hl.zeros([tile_g, tile_r, d], dtype=torch.float32)
        qt = q[tile_g, tile_r, :]
        for tile_n in hl.tile(begin, end):
            qk = torch.bmm(
                qt, k[tile_g, tile_n, :].transpose(1, 2), out_dtype=torch.float32
            )
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp2(qk - m_ij[:, :, None])
            acc = acc * torch.exp2(m_i - m_ij)[:, :, None]
            acc = torch.baddbmm(acc, p.to(v.dtype), v[tile_g, tile_n, :])
            m_i = m_ij
        o[tile_c.begin, tile_g, tile_r, :] = acc
    return o


GLOBAL_OUT = torch.empty(2, 64, 128, dtype=torch.float16)


@helion.kernel(backend="metal", static_shapes=True)
def attention_global_out(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """``attention_q_before_loop`` writing a module global, a tensor a call
    can't keep apart from q's storage."""
    b, m, d = q.size()
    n = k.size(1)
    hl.specialize(d)
    out = GLOBAL_OUT
    for tile_b, tile_m in hl.tile([b, m], block_size=[1, None]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = hl.zeros([tile_b, tile_m], dtype=torch.float32)
        acc = hl.zeros([tile_b, tile_m, d], dtype=torch.float32)
        qt = q[tile_b, tile_m, :]
        for tile_n in hl.tile(n):
            kt = k[tile_b, tile_n, :]
            qk = torch.bmm(qt, kt.transpose(1, 2), out_dtype=torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp(qk - m_ij[:, :, None])
            alpha = torch.exp(m_i - m_ij)
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = acc * alpha[:, :, None]
            acc = torch.baddbmm(acc, p.to(v.dtype), v[tile_b, tile_n, :])
            m_i = m_ij
        out[tile_b, tile_m, :] = (acc / l_i[:, :, None]).to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def joined_q(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, flag: bool
) -> torch.Tensor:
    """``attention_q_before_loop`` over a q that a run-time ``flag`` joins
    with a scratch tensor the kernel zeroes before the key loop."""
    b, m, d = q.size()
    n = k.size(1)
    hl.specialize(d)
    scratch = torch.ones_like(q)
    src = scratch if flag else q
    out = torch.empty_like(q)
    for tile_b, tile_m in hl.tile([b, m], block_size=[1, None]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = hl.zeros([tile_b, tile_m], dtype=torch.float32)
        acc = hl.zeros([tile_b, tile_m, d], dtype=torch.float32)
        qt = src[tile_b, tile_m, :]
        scratch[tile_b, tile_m, :] = 0
        for tile_n in hl.tile(n):
            kt = k[tile_b, tile_n, :]
            qk = torch.bmm(qt, kt.transpose(1, 2), out_dtype=torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp(qk - m_ij[:, :, None])
            alpha = torch.exp(m_i - m_ij)
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = acc * alpha[:, :, None]
            acc = torch.baddbmm(acc, p.to(v.dtype), v[tile_b, tile_n, :])
            m_i = m_ij
        out[tile_b, tile_m, :] = (acc / l_i[:, :, None]).to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def descending_grid(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """x[0]'s tile, loaded before a descending grid over the batch, times
    each batch's y."""
    b, m, _ = x.shape
    _, _, n = y.shape
    out = torch.empty([b, m, n], dtype=torch.float32, device=x.device)
    for tm, tn in hl.tile([m, n]):
        xt = x[0, tm, :]
        for bi in hl.grid(b - 1, -1, -1):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            acc = torch.addmm(acc, xt, y[bi, :, tn])
            out[bi, tm, tn] = acc
    return out


class TestMppInvariantViews(unittest.TestCase):
    """A load before its loop that an MPP op takes is staged once, before
    the loop, unless that tile is what leaves too little threadgroup memory,
    or the loop runs at most one trip in a kernel that writes only its own
    allocations: then the op reads it as its device view
    (``mpp_matmul._invariant_view``, ``MetalRetry``, ``_once_views``)."""

    def test_read_at_the_op_when_staging_leaves_too_little(self) -> None:
        """32 x 128 on 8 SIMD groups, whose S keeps its rows in the Scalar
        layout (``mpp_lines``: the CPU's layout of the op splits its rows
        between SIMD groups): q's tile (8 KB) beside S's materialization (16
        KB) and P's tile (8 KB) needs 32904 bytes; read at the op, 24712."""
        _, msl = _q_before_loop((32, 128), num_warps=8)
        self.assertRegex(msl, Q_VIEW)
        self.assertEqual(len(re.findall(r"threadgroup half _mpp_tile\w*\[", msl)), 1)

    def test_shared_storage_with_a_written_argument_refused(self) -> None:
        """At 32 x 128 on 8 SIMD groups, where the op reads q at the op, a
        call whose out shares q's storage is refused: codegen saw separate
        tensors, and out's writes would reach the op's reads of q.  q sharing the storage
        of k, which the kernel only reads, keeps the view."""
        h = torch.float16
        q = torch.randn(2, 64, 128, dtype=h)
        k = torch.randn(2, 256, 128, dtype=h)
        v = torch.randn(2, 256, 128, dtype=h)
        out = torch.empty_like(q)
        config = helion.Config(block_sizes=[32, 128], num_warps=8, metal_matmul="mpp")
        with self.assertRaisesRegex(
            exc.BackendUnsupported, "reads q, loaded before its loop, at the op"
        ):
            render_code_and_msl(
                attention_q_before_loop_into,
                (q, k, v, out),
                config,
                run_args=(q, k, v, q.view_as(out)),
            )
        _, msl = render_code_and_msl(
            attention_q_before_loop_into,
            (q, k, v, out),
            config,
            run_args=(k.view(-1)[: q.numel()].view_as(q), k, v, out),
        )
        self.assertRegex(msl, Q_VIEW)

    def test_staged_beside_rows_in_registers(self) -> None:
        """32 x 128 on 4 SIMD groups keeps S's rows in registers
        (``mpp_lines``): with no materialization q's tile fits, staged once
        before the loop."""
        _, msl = _q_before_loop((32, 128))
        self.assertNotRegex(msl, Q_VIEW)
        self.assertNotIn("_mpp_mat", msl)
        self.assertEqual(
            len(re.findall(r"threadgroup half _mpp_tile\w*\[4096\]", msl)), 2
        )

    def test_staged_before_the_loop_when_it_fits(self) -> None:
        """32 x 64 fits with q staged once before the loop, as before."""
        _, msl = _q_before_loop((32, 64))
        self.assertNotRegex(msl, Q_VIEW)
        self.assertRegex(msl, r"threadgroup half _mpp_tile\w*\[4096\]")
        self.assertRegex(msl, r"\{ _mpp_tile\w*\[[\s\S]*for \(int offset_")

    def test_read_at_the_op_when_the_loop_runs_once(self) -> None:
        """64 keys in one 64-key tile: the key loop runs once, so the op
        reads q at the op (``mpp_matmul._once_views``), with no staging,
        and records no call to refuse: the kernel writes only its own out."""
        code, msl = _q_before_loop((32, 64), keys=64)
        self.assertRegex(msl, Q_VIEW)
        self.assertNotRegex(msl, r"threadgroup half _mpp_tile\w*\[4096\]")
        self.assertNotIn(INVARIANT_VIEWS_GLOBAL, code)

    def test_staged_once_when_an_argument_is_written(self) -> None:
        """The same loop writing an out argument keeps q staged: a call
        could pass an out that shares q's storage."""
        h = torch.float16
        q, k, v = (torch.randn(2, 64, 128, dtype=h) for _ in range(3))
        config = helion.Config(block_sizes=[32, 64], num_warps=4, metal_matmul="mpp")
        _, msl = render_code_and_msl(
            attention_q_before_loop_into, (q, k, v, torch.empty_like(q)), config
        )
        self.assertNotRegex(msl, Q_VIEW)
        self.assertRegex(msl, r"threadgroup half _mpp_tile\w*\[4096\]")

    def test_staged_once_when_a_global_is_written(self) -> None:
        """The once-run loop of a kernel that writes a module global keeps q
        staged: only a fresh allocation is known apart from q's storage."""
        q, k, v = (torch.randn(2, 64, 128, dtype=torch.float16) for _ in range(3))
        config = helion.Config(block_sizes=[32, 64], num_warps=4, metal_matmul="mpp")
        msl = render_msl(attention_global_out, (q, k, v), config)
        self.assertNotRegex(msl, Q_VIEW)
        self.assertRegex(msl, r"threadgroup half _mpp_tile\w*\[4096\]")

    def test_staged_once_when_a_join_may_read_a_written_tensor(self) -> None:
        """q joined on host with a scratch tensor the kernel writes before
        the key loop: the once-run loop keeps the loaded tile staged, which
        holds what the load read before the write."""
        q, k, v = (torch.randn(2, 64, 128, dtype=torch.float16) for _ in range(3))
        config = helion.Config(block_sizes=[32, 64], num_warps=4, metal_matmul="mpp")
        msl = render_msl(joined_q, (q, k, v, True), config)
        self.assertRegex(msl, r"threadgroup half _mpp_tile\w*\[4096\]")
        self.assertNotRegex(msl, r"device half, extents<int32_t, 128, 32>")

    def test_descending_grid_keeps_its_tile(self) -> None:
        """A descending ``hl.grid`` over 8 batches, whose step is -1, runs 8
        trips: x's tile stays staged once before it."""
        x = torch.randn(8, 32, 64, dtype=torch.float16)
        y = torch.randn(8, 64, 32, dtype=torch.float16)
        config = helion.Config(block_sizes=[16, 32], metal_matmul="mpp", num_warps=1)
        msl = render_msl(descending_grid, (x, y), config)
        self.assertNotRegex(msl, r"device half[^;]*\(x \+")
        self.assertRegex(msl, r"threadgroup half _mpp_tile\w*\[")

    def test_a_chunk_runs_once_in_a_tile_of_its_span(self) -> None:
        """A key loop over ``hl.tile(begin, min(begin + span, n))`` with a
        constant span runs once in a tile of the span
        (``backend.extent_bound``): q is read at the op; in half the span,
        two trips, it is staged once before the loop."""
        h = torch.float16
        args = (
            torch.randn(8, 4, 128, dtype=h),
            torch.randn(8, 1024, 128, dtype=h),
            torch.randn(8, 1024, 128, dtype=h),
            4,
        )
        for keys, num_warps, view in ((256, 16, True), (128, 8, False)):
            with self.subTest(keys=keys):
                config = helion.Config(
                    block_sizes=[1, 8, keys],
                    num_warps=num_warps,
                    metal_matmul="mpp",
                )
                msl = render_msl(chunk_keys, args, config)
                self.assertEqual(bool(re.search(r"device half[^;]*\(q \+", msl)), view)

    def test_still_too_large(self) -> None:
        """64 x 128: S's materialization alone takes the threadgroup memory,
        so q stays staged before the loop (its 16 KB in the count): reading
        it at the op can't help, and no second pass is generated for it."""
        with self.assertRaisesRegex(
            exc.BackendUnsupported, "need 65800 bytes of threadgroup memory"
        ):
            _q_before_loop((64, 128))

    def test_least_buffers_bound_the_declared(self) -> None:
        """``least_threadgroup_buffers``, read from the generated module at
        codegen, counts no more bytes than the MSL declares, with q staged
        before the loop and read at the op."""
        for block_sizes, num_warps in (((32, 64), 4), ((32, 128), 8)):
            with self.subTest(block_sizes=block_sizes):
                code, msl = _q_before_loop(block_sizes, num_warps)
                module = ast.parse(code)
                (kernel,) = [
                    n
                    for n in module.body
                    if isinstance(n, ast.FunctionDef)
                    and [ast.unparse(d) for d in n.decorator_list] == ["metal_jit"]
                ]
                least = least_threadgroup_bytes(kernel.body, module.body)
                declared = sum(
                    MSL_SCALAR_BYTES[dtype] * int(slots)
                    for dtype, slots in re.findall(
                        r"threadgroup (\w+) \w+\[(\d+)\];", msl
                    )
                )
                self.assertLessEqual(least, declared)

    def test_dropped_tile_merged_into_an_earlier_one(self) -> None:
        """A dropped tile that ``share_tiles`` would merge into an earlier one
        of its dtype leaves that tile at its own size: the count without it
        is taken by merging again, not from the merged storage's name."""
        body = ast.parse(
            textwrap.dedent(
                """
                _helion_mpp_stage(A, i, s, True, ())
                acc = _helion_mpp_run(acc, A, v, spaces=[1, 0])
                _helion_mpp_stage(Q, i, s, True, ())
                acc = _helion_mpp_run(acc, Q, v, spaces=[1, 0])
                """
            )
        ).body
        declarations = ast.parse(
            f"{TG_BUFFER_GLOBAL_PREFIX}A = ('A', 'half', 512)\n"
            f"{TG_BUFFER_GLOBAL_PREFIX}Q = ('Q', 'half', 4096)\n"
        ).body
        self.assertEqual(
            least_threadgroup_buffers(body, declarations), [("A", "half", 4096)]
        )
        self.assertEqual(
            least_threadgroup_buffers(body, declarations, {"Q"}),
            [("A", "half", 512)],
        )


#: A run of an MPP op on a cooperative tensor: the op and the destination.
_RUN = r"(_mpp_op_\d+)\.run\(_mpp_a, _mpp_b, (\w+)\);"


def _mpp(block_sizes: list[int]) -> helion.Config:
    return helion.Config(block_sizes=block_sizes, num_warps=4, metal_matmul="mpp")


@helion.kernel(backend="metal", static_shapes=True)
def chained_mixed_dtypes(
    a1: torch.Tensor, a2: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    """Two addmm chained on one carry whose lhs operands differ in dtype."""
    m, k = a1.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=F32, device=a1.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=F32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, a1[tm, tk], b[tk, tn])
            acc = torch.addmm(acc, a2[tm, tk], b[tk, tn])
        out[tm, tn] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def chained_int8(a1: torch.Tensor, a2: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Two int8 addmm chained on one int32 carry."""
    m, k = a1.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=I32, device=a1.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=I32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, a1[tm, tk], b[tk, tn])
            acc = torch.addmm(acc, a2[tm, tk], b[tk, tn])
        out[tm, tn] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def chained_view_and_staged(
    a1: torch.Tensor, a2: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    """Two addmm chained on one carry, whose rhs is staged (computed) in the
    first and a view in the second."""
    m, k = a1.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=F32, device=a1.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=F32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, a1[tm, tk], b[tk, tn] * 2)
            acc = torch.addmm(acc, a2[tm, tk], b[tk, tn])
        out[tm, tn] = acc
    return out


class TestMppChainedAccumulators(unittest.TestCase):
    """Matmuls chained on one accumulator, each one's result the next one's
    acc: one cooperative tensor that the accumulator's op runs each of them
    into in turn (``mpp_matmul.MppGroup.links``)."""

    def _chain(self, msl: str, count: int) -> list[tuple[str, str]]:
        """The runs on the chain's tensor: ``count`` of them, of one op,
        each on the destination the run before it named."""
        runs = re.findall(_RUN, msl)[-count:]
        self.assertEqual(len({op for op, _ in runs}), 1)
        for (_, before), (_, after) in itertools.pairwise(runs):
            self.assertRegex(msl, rf"thread auto& {after} = {before};")
        return runs

    def test_two_links_share_their_staged_operand(self) -> None:
        """``chained_addmm``: one op runs twice per K tile, and half(b), which
        both read, has one tile."""
        h = torch.float16
        args = (
            torch.randn(48, 80, dtype=h),
            torch.randn(48, 80, dtype=h),
            torch.randn(80, 40, dtype=torch.bfloat16),
        )
        for block_sizes in ([16, 16, 32], [32, 32, 16]):
            with self.subTest(block_sizes=block_sizes):
                msl = render_msl(chained_addmm, args, _mpp(block_sizes))
                self.assertEqual(len(re.findall(_RUN, msl)), 2)
                self._chain(msl, 2)
                self.assertEqual(
                    len(re.findall(r"threadgroup half _mpp_tile\w*\[", msl)), 1
                )

    def test_another_op_between_two_links(self) -> None:
        """``chained_around_another``: the links read half(b)'s one tile on
        both sides of the other group's run, whose own staged tile is
        another (``share_tiles`` merges only tiles whose reads don't
        overlap)."""
        h, bf = torch.float16, torch.bfloat16
        args = (
            torch.randn(48, 80, dtype=h),
            torch.randn(48, 80, dtype=h),
            torch.randn(80, 40, dtype=bf),
            torch.randn(48, 80, dtype=h),
            torch.randn(80, 40, dtype=bf),
        )
        msl = render_msl(chained_around_another, args, _mpp([16, 16, 32]))
        rhs = re.findall(
            r"_mpp_b = tensor<threadgroup half, .*?tensor_inline>\((_mpp_tile\w*),", msl
        )
        runs = re.findall(_RUN, msl)
        self.assertEqual(len(runs), 3)
        self.assertEqual(len(rhs), 3)
        self.assertEqual(rhs[0], rhs[2])
        self.assertNotEqual(rhs[0], rhs[1])

    def test_update_ahead_of_three_links(self) -> None:
        """``chained_addmm_scaled``: the update runs once, on the carry, and
        the first run takes its result."""
        h = torch.float16
        args = (
            *(torch.randn(48, 80, dtype=h) for _ in range(3)),
            torch.randn(80, 40, dtype=h),
        )
        msl = render_msl(chained_addmm_scaled, args, _mpp([16, 16, 32]))
        ((_, first), *_) = self._chain(msl, 3)
        self.assertEqual(len(re.findall(_RUN, msl)), 3)
        self.assertRegex(first, r"^_mpp_u_\d+$")

    def test_split_p_attention(self) -> None:
        """``attention_split_p``: QK^T's op, then P.V's twice per key tile,
        both runs reading V's one tile."""
        bf = torch.bfloat16
        args = (
            torch.randn(2, 64, 128, dtype=bf),
            torch.randn(2, 256, 128, dtype=bf),
            torch.randn(2, 256, 128, dtype=bf),
        )
        for block_sizes in ([32, 64], [32, 32], [16, 32]):
            with self.subTest(block_sizes=block_sizes):
                msl = render_msl(attention_split_p, args, _mpp(block_sizes))
                self.assertEqual(len(re.findall(_RUN, msl)), 3)
                self._chain(msl, 2)
                v_tile = 128 * block_sizes[1]
                self.assertEqual(
                    len(re.findall(rf"threadgroup half _mpp_tile\w*\[{v_tile}\]", msl)),
                    1,
                )

    def test_links_refused(self) -> None:
        """A link whose rhs is staged beside the group's view, and int8 links
        (whose int32 accumulation the chain doesn't take)."""
        h, i8 = torch.float16, torch.int8
        for kernel, args, message in (
            (
                chained_view_and_staged,
                (
                    torch.randn(32, 64, dtype=h),
                    torch.randn(32, 64, dtype=h),
                    torch.randn(64, 32, dtype=h),
                ),
                (
                    "chained on one accumulator whose operands differ in element "
                    "type, staging"
                ),
            ),
            (
                chained_int8,
                (
                    torch.randint(-8, 8, (32, 64), dtype=i8),
                    torch.randint(-8, 8, (32, 64), dtype=i8),
                    torch.randint(-8, 8, (64, 32), dtype=i8),
                ),
                "chained on one accumulator over integer or 4-bit operands",
            ),
        ):
            with (
                self.subTest(kernel=kernel.name),
                self.assertRaisesRegex(exc.BackendUnsupported, message),
            ):
                render_msl(kernel, args, _mpp([16, 16, 32]))

    def test_links_of_two_dtypes_refused(self) -> None:
        """Each run is the accumulator's op, whose descriptor fixes its
        operands' element types."""
        args = (
            torch.randn(32, 64, dtype=torch.float16),
            torch.randn(32, 64, dtype=torch.float32),
            torch.randn(64, 32, dtype=torch.float16),
        )
        with self.assertRaisesRegex(
            exc.BackendUnsupported,
            "chained on one accumulator whose operands differ in element type",
        ):
            render_msl(chained_mixed_dtypes, args, _mpp([16, 16, 32]))


class TestMppSinkStaging(unittest.TestCase):
    """A ``:`` lane loop around the K loop that holds the ops (attention's
    head dim, which stages a computed V) moves into that loop
    (``mpp_matmul._sink_lane_loop``); the writes of a tile staged once
    before the loop, q's, run in a lane loop of their own ahead of it."""

    def test_q_staged_ahead_of_the_key_loop(self) -> None:
        """At K tiles where q's tile fits beside the others, q is staged
        once, ahead of the key loop; at 32 x 64 it doesn't, and the op reads
        q at the op, as before."""
        bf = torch.bfloat16
        args = (
            torch.randn(2, 64, 128, dtype=bf),
            torch.randn(2, 256, 128, dtype=bf),
            torch.randn(2, 256, 128, dtype=bf),
        )
        for block_sizes, staged in (
            ([32, 32], True),
            ([16, 32], True),
            ([32, 64], False),
        ):
            with self.subTest(block_sizes=block_sizes):
                msl = render_msl(attention_v_converted, args, _mpp(block_sizes))
                self.assertEqual(len(re.findall(_RUN, msl)), 2)
                q_tiles = re.findall(r"threadgroup bfloat (_mpp_tile\w*)\[\d+\];", msl)
                if staged:
                    # q's tile is written ahead of the key loop.
                    (q_tile,) = q_tiles
                    body = msl.index("kernel void")
                    self.assertLess(
                        msl.index(f"{q_tile}[", msl.index(f"{q_tile}[", body) + 1),
                        msl.index("for (int offset_", body),
                    )
                else:
                    self.assertEqual(q_tiles, [])


@helion.kernel(backend="metal", static_shapes=True)
def mm_beside_addmm(
    x: torch.Tensor, y: torch.Tensor, p: torch.Tensor, q: torch.Tensor
) -> torch.Tensor:
    """A matmul with no acc and one from a fill of zeros, added element-wise:
    partners of one layout class."""
    m, k = x.size()
    n = y.size(1)
    k = hl.specialize(k)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        zero = hl.zeros([tile_m, tile_n], dtype=F32)
        out[tile_m, tile_n] = torch.mm(x[tile_m, :], y[:, tile_n]) + torch.addmm(
            zero, p[tile_m, :], q[:, tile_n]
        )
    return out


@helion.kernel(backend="metal", static_shapes=True)
def bmm_no_acc(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A matmul with no acc per batch index: a fresh cooperative tensor whose
    views read an outer index, range-tested at the op."""
    b, m, k = x.size()
    n = y.size(2)
    k = hl.specialize(k)
    out = torch.empty([b, m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        for i in hl.grid(b):
            out[i, tile_m, tile_n] = torch.mm(x[i, tile_m, :], y[i, :, tile_n])
    return out


class TestMppElementRuns(unittest.TestCase):
    """An element loop that ends in a store, other than a tile store, writes
    it four slots at a time: each slot's value, offset and mask are captured,
    then one vector store writes the run where all four store, to
    consecutive elements from an aligned address, and each slot stores alone
    otherwise."""

    def _msl(self, out_dtype: torch.dtype, kernel=mm_store) -> str:
        h = torch.float16
        x, y = torch.randn(80, 96).to(h), torch.randn(96, 72).to(h)
        args = (
            (x, y)
            if kernel is mm_store_masked
            else (x, y, torch.empty(80, 72, dtype=out_dtype))
        )
        return render_msl(kernel, args, _STORE_CONFIG)

    def test_runs(self) -> None:
        """A bfloat output from half inputs (no tile store): the run's vector
        store, its tests and the per-slot fallback, fully unrolled."""
        msl = self._msl(torch.bfloat16)
        self.assertIn("for (ushort _ej = 0; _ej < _mpp_slots; _ej += 4) {", msl)
        self.assertIn("using _rs_t = bfloat;", msl)
        self.assertIn("_rs_o[3] == _rs_o[0] + 3", msl)
        self.assertIn("((ulong)(out + _rs_o[0]) & (sizeof(_rs_v) - 1)) == 0", msl)
        self.assertIn(
            "*(device vec<_rs_t, 4>*)(out + _rs_o[0]) = "
            "vec<_rs_t, 4>(_rs_v[0], _rs_v[1], _rs_v[2], _rs_v[3]);",
            msl,
        )
        self.assertIn("if (_rs_k[_er]) out[_rs_o[_er]] = _rs_v[_er];", msl)
        self.assertIn("} while (false);", msl)
        # The slots the runs were planned on (80 x 72 over 32 x 64 tiles of
        # four SIMD groups: 16 a thread), and every loop of the run unrolled:
        # its arrays stay in registers.
        lines = [line.strip() for line in msl.splitlines()]
        head = lines.index("for (ushort _ej = 0; _ej < _mpp_slots; _ej += 4) {")
        self.assertEqual(lines[head - 2], "constexpr ushort _mpp_slots = 16;")
        self.assertEqual(lines[head - 1], "#pragma clang loop unroll(full)")
        end = lines.index("#pragma clang loop unroll(full)", head + 1)
        self.assertTrue(lines[end + 1].startswith("for (ushort _er = 0; _er < 4;"))
        fallback = next(
            i
            for i, line in enumerate(lines)
            if line.startswith("for (ushort _er = 0; _er < 4; _er++) if")
        )
        self.assertEqual(lines[fallback - 1], "#pragma clang loop unroll(full)")

    def test_masked(self) -> None:
        """A store under a mask of its own captures the mask as the slot's."""
        msl = self._msl(torch.float16, mm_store_masked)
        self.assertRegex(msl, r"_rs_k\[_er\] = \(.+\);")
        self.assertNotIn("_rs_k[_er] = true;", msl)

    def test_tile_store_keeps_its_form(self) -> None:
        """A tile store writes the cooperative tensor with one store, not
        runs."""
        msl = self._msl(torch.float16)
        self.assertIn("_mpp_store0.store(_mpp_store0_view);", msl)
        self.assertNotIn("_rs_", msl)


class TestMppStaticViews(unittest.TestCase):
    """A device view whose tiles are all whole takes static extents
    (``mpp_matmul.whole_dims``)."""

    def _views(self, m: int, n: int, k: int) -> list[str]:
        h = torch.float16
        x, y = torch.randn(m, k, dtype=h), torch.randn(k, n, dtype=h)
        msl = render_msl(
            mm_store,
            (x, y, torch.empty(m, n, dtype=h)),
            helion.Config(block_sizes=[32, 32, 32], num_warps=4, metal_matmul="mpp"),
        )
        return re.findall(r"auto _mpp_[ab] = tensor<device [^;]*;", msl)

    def test_whole_tiles(self) -> None:
        lhs, rhs = self._views(64, 96, 128)
        for view in (lhs, rhs):
            self.assertIn("extents<int32_t, 32, 32>, tensor_inline>", view)
            self.assertIn("extents<int32_t, 32, 32>(), metal::array<int32_t, 2>", view)
            self.assertNotIn("metal::min", view)

    def test_partial_tiles(self) -> None:
        """80 rows over 32-row tiles: the lhs's M dim keeps its clamped
        extent and the handle its run-time extents, beside a whole K; the
        rhs, whole, is static."""
        lhs, rhs = self._views(80, 96, 128)
        self.assertIn("dextents<int32_t, 2>(32, (int)metal::min((long)(80)", lhs)
        self.assertIn("extents<int32_t, 32, 32>(), metal::array<int32_t, 2>", rhs)

    def test_partial_k(self) -> None:
        """A K of 100 over 32-wide K tiles: the last K tile is partial, so
        both views keep their K dim's clamped extent and run-time extents."""
        for view in self._views(64, 96, 100):
            self.assertIn("dextents<int32_t, 2>", view)
            self.assertIn("metal::min((long)(100)", view)


class TestMppFreshResults(unittest.TestCase):
    """A matmul with no acc, a per-K-tile product or a whole-K op, writes a
    fresh cooperative tensor: its op multiplies (``mode::multiply``) with no
    fill of zeros, and where its views are range-tested, the fill takes the
    place of empty views.  An accumulator its op adds to keeps
    ``multiply_accumulate`` and its fill."""

    def test_per_k_tile_product(self) -> None:
        xq = torch.randint(-127, 128, (64, 128), dtype=torch.int8)
        q = torch.randint(0, 16, (128, 64), dtype=torch.uint8)
        sx, sw = torch.rand(64, 4), torch.rand(4, 64)
        msl = render_msl(
            grouped_int8_products,
            (xq, q, sx, sw),
            helion.Config(block_sizes=[32, 32], num_warps=4),
        )
        self.assertRegex(msl, r"matmul2d_descriptor\([^;]*mode::multiply\);")
        self.assertNotRegex(msl, r"_mpp_c_\d+\[_e\] = 0;")
        # The float carry, an int32 tensor of the op's type holding its bits,
        # keeps its fill, and declares the op it never runs in the product's
        # mode: one type, one layout for the two tensors.
        self.assertIn("[_e] = as_type<int>(0.0f);", msl)
        self.assertNotIn("multiply_accumulate", msl)

    def test_k_loop_accumulator(self) -> None:
        h = torch.float16
        msl = render_msl(
            mm_store,
            (torch.randn(80, 96).to(h), torch.randn(96, 72).to(h), torch.empty(80, 72)),
            _STORE_CONFIG,
        )
        self.assertIn("mode::multiply_accumulate);", msl)
        self.assertNotIn("mode::multiply);", msl)

    def test_partners_keep_one_mode(self) -> None:
        """A result with no acc beside a partner's from a fill keeps
        ``multiply_accumulate``: partners' element loops read each other's
        tensors at one slot, so their ops take one type."""
        msl = render_msl(
            mm_beside_addmm,
            tuple(starmap(torch.randn, ((48, 64), (64, 40), (48, 64), (64, 40)))),
            helion.Config(block_sizes=[16, 32], num_warps=4, metal_matmul="mpp"),
        )
        self.assertEqual(msl.count(".run("), 2)
        # The element loop over the matmul's result reads its partner's at
        # its own slot.
        self.assertIn("(*_it) + zero[_ei]", msl)
        self.assertNotIn("mode::multiply)", msl)
        self.assertRegex(msl, r"_mpp_c_\d+\[_e\] = 0\.0f;")

    def test_range_tested_views(self) -> None:
        msl = render_msl(
            bmm_no_acc,
            (torch.randn(3, 48, 64), torch.randn(3, 64, 40)),
            helion.Config(block_sizes=[16, 32]),
        )
        self.assertRegex(msl, r"matmul2d_descriptor\([^;]*mode::multiply\);")
        self.assertRegex(msl, r"if \(0 <= _mpp_a_x0 && _mpp_a_x0 < ")
        self.assertRegex(
            msl,
            r"\} else \{\s*#pragma clang loop unroll\(full\)\s*for \(ushort _e = 0; "
            r"_e < (_mpp_c_\d+)\.get_capacity\(\); _e\+\+\) \1\[_e\] = 0\.0f;",
        )


@helion.kernel(backend="metal", static_shapes=False)
def dynamic_online_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """Online-softmax attention of dynamic size over a 256-wide ':' head dim:
    K and V's strides are run-time values, so MPP stages them inside the key
    loop, and their tiles overflow the threadgroup memory."""
    b, m, d = q.size()
    n = k.size(1)
    d = hl.specialize(d)
    out = torch.empty_like(q)
    for tile_b, tile_m in hl.tile([b, m]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=F32)
        l_i = hl.zeros([tile_b, tile_m], dtype=F32)
        acc = hl.zeros([tile_b, tile_m, d], dtype=F32)
        qq = q[tile_b, tile_m, :]
        for tile_n in hl.tile(n):
            qk = torch.bmm(qq, k[tile_b, tile_n, :].transpose(1, 2))
            m_new = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp2(qk - m_new[:, :, None])
            alpha = torch.exp2(m_i - m_new)
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = torch.baddbmm(acc * alpha[:, :, None], p, v[tile_b, tile_n, :])
            m_i = m_new
        out[tile_b, tile_m, :] = acc / l_i[:, :, None]
    return out


@helion.kernel(backend="metal", static_shapes=False)
def dynamic_online_attention_fixed_strides(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """``dynamic_online_attention`` with K and V's matrix-dim strides
    specialized, as the refusal of the former suggests: MPP reads them as
    device views and the kernel compiles for any row and key count."""
    b, m, d = q.size()
    n = k.size(1)
    d = hl.specialize(d)
    hl.specialize(k.stride(1))
    hl.specialize(k.stride(2))
    hl.specialize(v.stride(1))
    hl.specialize(v.stride(2))
    out = torch.empty_like(q)
    for tile_b, tile_m in hl.tile([b, m]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=F32)
        l_i = hl.zeros([tile_b, tile_m], dtype=F32)
        acc = hl.zeros([tile_b, tile_m, d], dtype=F32)
        qq = q[tile_b, tile_m, :]
        for tile_n in hl.tile(n):
            qk = torch.bmm(qq, k[tile_b, tile_n, :].transpose(1, 2))
            m_new = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp2(qk - m_new[:, :, None])
            alpha = torch.exp2(m_i - m_new)
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = torch.baddbmm(acc * alpha[:, :, None], p, v[tile_b, tile_n, :])
            m_i = m_new
        out[tile_b, tile_m, :] = acc / l_i[:, :, None]
    return out


class TestRuntimeStrideHint(unittest.TestCase):
    """A refusal that staging may cause names the operands staged for their
    run-time strides and the ``hl.specialize`` calls that make those strides
    compile-time facts, which MPP needs to read them as device views."""

    ARGS = (torch.randn(2, 32, 256), torch.randn(2, 96, 256), torch.randn(2, 96, 256))
    CONFIG = helion.Config(block_sizes=[1, 16, 32], num_warps=8, metal_matmul="mpp")

    def test_refusal_names_the_strides_to_specialize(self) -> None:
        with self.assertRaises(exc.BackendUnsupported) as ctx:
            render_msl(dynamic_online_attention, self.ARGS, self.CONFIG)
        message = str(ctx.exception)
        self.assertIn(
            "k, v are staged because their matrix dims' strides are run-time values",
            message,
        )
        for call in (
            "hl.specialize(k.stride(1))",
            "hl.specialize(k.stride(2))",
            "hl.specialize(v.stride(1))",
            "hl.specialize(v.stride(2))",
        ):
            self.assertIn(call, message)
        self.assertNotIn("stride(0)", message)

    def test_hint_wording(self) -> None:
        """One operand reads in the singular, several in the plural, each
        dim a call; no operand, no hint."""
        one = stride_hint({"kv[0]": (1, 2)})
        self.assertIn("kv[0] is staged because its", one)
        self.assertIn(
            "hl.specialize(kv[0].stride(1)), hl.specialize(kv[0].stride(2))", one
        )
        self.assertIn("to read it as a device view", one)
        two = stride_hint({"v": (2,), "k": (1,)})
        self.assertIn("k, v are staged because their", two)
        self.assertIn("hl.specialize(k.stride(1)), hl.specialize(v.stride(2))", two)
        self.assertEqual(stride_hint(None), "")
        self.assertEqual(stride_hint({}), "")

    def test_no_hint_without_a_unit_stride(self) -> None:
        """K and V read every other element of their rows: fixing their
        strides leaves no unit-stride dim, which a view needs, so the
        refusal names no ``hl.specialize``.  A kernel of its own: a
        dynamic-shape kernel's binding serves calls of any layout, so one
        shared with the other tests would keep the first call's plan."""
        kernel = helion.kernel(
            dynamic_online_attention.fn, backend="metal", static_shapes=False
        )
        q = torch.randn(2, 32, 256)
        k, v = (torch.randn(2, 96, 512)[:, :, ::2] for _ in "kv")
        with self.assertRaises(exc.BackendUnsupported) as ctx:
            render_msl(kernel, (q, k, v), self.CONFIG)
        self.assertNotIn("hl.specialize", str(ctx.exception))

    def test_specialized_strides_compile(self) -> None:
        msl = render_msl(dynamic_online_attention_fixed_strides, self.ARGS, self.CONFIG)
        self.assertIn("matmul2d", msl)


if __name__ == "__main__":
    unittest.main()
