"""Kernels that compute values in helper functions they call.  A helper runs
on traced tensors, so its ``x[None, :]`` traces as an ``aten.unsqueeze`` and a
full ``aten.slice.Tensor`` rather than the kernel body's ``hl.subscript``; the
Metal matmul planners read both as the same view
(``mpp_matmul._broadcast_view``).  Four kernels here generate the MSL of
their twins with the helper written out, up to the names the MSL declares;
two more check one planner each: a 1-D shift through a full slice reads
MPP's 4-bit view, and a mask of another rank than its load bounds no view.
Binds CPU tensors only."""

from __future__ import annotations

import re
import unittest

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
import helion.language as hl

# Metal codegen only: other backends' CPU lanes skip the module.
pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

F32 = torch.float32
I32 = torch.int32
S = {"backend": "metal", "static_shapes": True}


def _nibbles(w: torch.Tensor, s: torch.Tensor, tile_n: object, k: torch.Tensor):
    """4-bit code ``k % 8`` of word ``k // 8``, times its scale per 32."""
    q = (w[tile_n, k // 8] >> (4 * (k % 8))[None, :]) & 15
    return q.to(F32) * s[tile_n, k // 32]


@helion.kernel(**S)
def dequant_inline(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            a = x[tile_m, tile_k]
            kk = tile_k.index
            q = (w[tile_n, kk // 8] >> (4 * (kk % 8))[None, :]) & 15
            acc = torch.addmm(acc, a, (q.to(F32) * s[tile_n, kk // 32]).T)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(**S)
def dequant_helper(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            a = x[tile_m, tile_k]
            acc = torch.addmm(acc, a, _nibbles(w, s, tile_n, tile_k.index).T)
        out[tile_m, tile_n] = acc
    return out


def _codes(wpt: torch.Tensor, tile_n: object, k: torch.Tensor) -> torch.Tensor:
    """Unsigned 4-bit code ``k % 2`` of byte ``k // 2``."""
    byte = wpt[tile_n, k // 2].to(I32)
    return (byte >> ((k % 2) * 4)[None, :]) & 0xF


def _codes_1d(wpt: torch.Tensor, tile_n: object, k: torch.Tensor) -> torch.Tensor:
    """:func:`_codes` with the shift a 1-D value through a full slice."""
    byte = wpt[tile_n, k // 2].to(I32)
    return (byte >> ((k % 2) * 4)[:]) & 0xF


@helion.kernel(**S)
def codes_inline(x: torch.Tensor, wpt: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = wpt.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            byte = wpt[tile_n, tile_k.index // 2].to(I32)
            c = (byte >> ((tile_k.index % 2) * 4)[None, :]) & 0xF
            acc = hl.dot(x[tile_m, tile_k], c.to(x.dtype).T, acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(**S)
def codes_helper(x: torch.Tensor, wpt: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = wpt.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            c = _codes(wpt, tile_n, tile_k.index)
            acc = hl.dot(x[tile_m, tile_k], c.to(x.dtype).T, acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(**S)
def codes_helper_1d(x: torch.Tensor, wpt: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = wpt.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            c = _codes_1d(wpt, tile_n, tile_k.index)
            acc = hl.dot(x[tile_m, tile_k], c.to(x.dtype).T, acc=acc)
        out[tile_m, tile_n] = acc
    return out


def _row_mask(index: torch.Tensor, bound: int) -> torch.Tensor:
    return (index < bound)[:, None]


def _col_mask(index: torch.Tensor, bound: int) -> torch.Tensor:
    return (index < bound)[None, :]


@helion.kernel(**S)
def masked_inline(a: torch.Tensor, b: torch.Tensor, nbm: int, nbn: int) -> torch.Tensor:
    """grouped_gemm's free rows and columns, their bounds as load masks."""
    m, k = a.shape
    _, n = b.shape
    out = torch.zeros([m, n], dtype=F32, device=a.device)
    bm = hl.register_block_size(16, 64)
    bn = hl.register_block_size(16, 64)
    for gm in hl.grid(nbm):
        for gn in hl.grid(nbn):
            rows = gm * bm + hl.arange(bm)
            cols = gn * bn + hl.arange(bn)
            acc = hl.zeros([bm, bn], dtype=F32)
            for tk in hl.tile(k):
                a_blk = hl.load(a, [rows, tk.index], extra_mask=(rows < m)[:, None])
                b_blk = hl.load(b, [tk.index, cols], extra_mask=(cols < n)[None, :])
                acc = torch.addmm(acc, a_blk, b_blk)
            mask = (rows < m)[:, None] & (cols < n)[None, :]
            hl.store(out, [rows, cols], acc, extra_mask=mask)
    return out


@helion.kernel(**S)
def masked_helper(a: torch.Tensor, b: torch.Tensor, nbm: int, nbn: int) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    out = torch.zeros([m, n], dtype=F32, device=a.device)
    bm = hl.register_block_size(16, 64)
    bn = hl.register_block_size(16, 64)
    for gm in hl.grid(nbm):
        for gn in hl.grid(nbn):
            rows = gm * bm + hl.arange(bm)
            cols = gn * bn + hl.arange(bn)
            acc = hl.zeros([bm, bn], dtype=F32)
            for tk in hl.tile(k):
                a_blk = hl.load(a, [rows, tk.index], extra_mask=_row_mask(rows, m))
                b_blk = hl.load(b, [tk.index, cols], extra_mask=_col_mask(cols, n))
                acc = torch.addmm(acc, a_blk, b_blk)
            mask = _row_mask(rows, m) & _col_mask(cols, n)
            hl.store(out, [rows, cols], acc, extra_mask=mask)
    return out


def _bfloat_rows(value: torch.Tensor) -> torch.Tensor:
    return value.to(torch.bfloat16)[:, None]


def _deep_col_mask(index: torch.Tensor, bound: int) -> torch.Tensor:
    """A column mask with a dim more than the load it masks."""
    return (index < bound).unsqueeze(0).unsqueeze(0)


@helion.kernel(**S)
def masked_deep(a: torch.Tensor, b: torch.Tensor, nbm: int, nbn: int) -> torch.Tensor:
    """``masked_helper`` with b's mask of rank 3, which no view takes."""
    m, k = a.shape
    _, n = b.shape
    out = torch.zeros([m, n], dtype=F32, device=a.device)
    bm = hl.register_block_size(16, 64)
    bn = hl.register_block_size(16, 64)
    for gm in hl.grid(nbm):
        for gn in hl.grid(nbn):
            rows = gm * bm + hl.arange(bm)
            cols = gn * bn + hl.arange(bn)
            acc = hl.zeros([bm, bn], dtype=F32)
            for tk in hl.tile(k):
                a_blk = hl.load(a, [rows, tk.index], extra_mask=_row_mask(rows, m))
                b_blk = hl.load(b, [tk.index, cols], extra_mask=_deep_col_mask(cols, n))
                acc = torch.addmm(acc, a_blk, b_blk)
            mask = _row_mask(rows, m) & _col_mask(cols, n)
            hl.store(out, [rows, cols], acc, extra_mask=mask)
    return out


@helion.kernel(**S)
def bfloat_inline(x: torch.Tensor, y: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """A bfloat operand built from a row loaded before the K loop, which MPP
    stages in float (``mpp_matmul._stage_in_float``)."""
    m, k = x.shape
    _, n = y.shape
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tm, tn in hl.tile([m, n]):
        dt = d[tm]
        acc = hl.zeros([tm, tn], dtype=F32)
        for tk in hl.tile(k):
            z = hl.zeros([tm, tk], dtype=F32)
            a = (dt.to(torch.bfloat16)[:, None] + z).to(x.dtype)
            acc = torch.addmm(acc, a, y[tk, tn])
        out[tm, tn] = acc
    return out


@helion.kernel(**S)
def bfloat_helper(x: torch.Tensor, y: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    _, n = y.shape
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tm, tn in hl.tile([m, n]):
        dt = d[tm]
        acc = hl.zeros([tm, tn], dtype=F32)
        for tk in hl.tile(k):
            z = hl.zeros([tm, tk], dtype=F32)
            a = (_bfloat_rows(dt) + z).to(x.dtype)
            acc = torch.addmm(acc, a, y[tk, tn])
        out[tm, tn] = acc
    return out


_TOKEN = re.compile(r"[A-Za-z_]\w*|\d+(?:\.\d*)?f?|\S")
#: The names MSL declares: values (``auto name =``) and the kernel.
_DECLARED = re.compile(r"\bauto\s+(\w+)\s*=|\bkernel\s+void\s+(\w+)")


def _declared(msl: str) -> set[str]:
    return {name for names in _DECLARED.findall(msl) for name in names if name}


def _renaming(a: str, b: str) -> str | None:
    """None when ``b`` is ``a`` with the names it declares (:data:`_DECLARED`)
    renamed one to one and every other token the same, or the first token
    where they differ."""
    ta, tb = _TOKEN.findall(a), _TOKEN.findall(b)
    names_a, names_b = _declared(a), _declared(b)
    forward: dict[str, str] = {}
    backward: dict[str, str] = {}
    for i, (x, y) in enumerate(zip(ta, tb, strict=False)):
        if x in names_a and y in names_b:
            if forward.setdefault(x, y) != y or backward.setdefault(y, x) != x:
                return f"token {i}: {x!r} vs {y!r}"
        elif x != y:
            return f"token {i}: {x!r} vs {y!r}"
    return None if len(ta) == len(tb) else f"{len(ta)} tokens vs {len(tb)}"


class TestHelperSubscripts(unittest.TestCase):
    def _same_msl(
        self,
        inline: helion.Kernel,
        helper: helion.Kernel,
        args: tuple[object, ...],
        config: helion.Config,
    ) -> str:
        msl = render_msl(helper, args, config)
        self.assertIsNone(_renaming(render_msl(inline, args, config), msl))
        return msl

    def test_fragment_operand(self) -> None:
        """A dequantized weight computed in a helper is a fragment operand
        each lane recomputes at its elements."""
        args = (
            torch.zeros(8, 512),
            torch.zeros(256, 64, dtype=I32),
            torch.zeros(256, 16),
        )
        config = helion.Config(
            block_sizes=[16, 32, 128],
            num_threads=[1, 1, 32],
            num_warps=8,
            metal_matmul="fragment",
        )
        msl = self._same_msl(dequant_inline, dequant_helper, args, config)
        self.assertIn("simdgroup_multiply_accumulate", msl)
        self.assertNotIn("matmul2d", msl)

    def test_four_bit_view(self) -> None:
        """4-bit codes a helper unpacks along K are the op's 4-bit view of
        their bytes, read from device memory rather than staged
        (``mpp_matmul._parity_shift``), also with the shift a 1-D value
        through a full slice."""
        args = (
            torch.randn(32, 128).half(),
            torch.randint(0, 256, (64, 64), dtype=torch.uint8),
        )
        config = helion.Config(block_sizes=[32, 64, 64], num_warps=4)
        msl = self._same_msl(codes_inline, codes_helper, args, config)
        self.assertIn("tensor<device uint4b_format", msl)
        self.assertNotIn("threadgroup_barrier", msl)
        msl = render_msl(codes_helper_1d, args, config)
        self.assertIn("tensor<device uint4b_format", msl)
        self.assertNotIn("threadgroup_barrier", msl)

    def test_view_mask(self) -> None:
        """Load masks a helper broadcasts bound MPP's views of the operands
        (``mpp_matmul._view_mask``).  A mask of another rank than its load
        bounds no view: that operand is staged, over threads that take its
        columns whole."""
        args = (torch.randn(100, 72).bfloat16(), torch.randn(72, 90).bfloat16(), 4, 3)
        config = helion.Config(block_sizes=[32, 32, 16])
        msl = self._same_msl(masked_inline, masked_helper, args, config)
        self.assertIn("matmul2d_descriptor", msl)
        self.assertIn("if (_mpp_a_o0 < _mpp_a_e0", msl)
        self.assertIn("_mpp_b_e1", msl)
        msl = render_msl(masked_deep, args, helion.Config(**config, num_warps=16))
        self.assertIn("if (_mpp_a_o0 < _mpp_a_e0", msl)
        self.assertNotIn("_mpp_b_", msl)
        self.assertIn("threadgroup_barrier", msl)

    def test_bfloat_move(self) -> None:
        """A bfloat value a helper broadcasts passes on to an operand MPP
        stages in float, as a subscript does
        (``mpp_matmul._round_conversions``)."""
        args = (
            torch.randn(32, 64).bfloat16(),
            torch.randn(64, 32).bfloat16(),
            torch.randn(32),
        )
        config = helion.Config(block_sizes=[16, 16, 16])
        msl = self._same_msl(bfloat_inline, bfloat_helper, args, config)
        self.assertIn("matmul2d_descriptor", msl)
        self.assertIn("threadgroup float _mpp_tile", msl)


if __name__ == "__main__":
    unittest.main()
