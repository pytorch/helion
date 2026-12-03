"""``:`` slices over packed 4-bit codes on Metal, rendered on CPU tensors
(``helion._testing.metal.render_msl``), with no Apple GPU: the MSL's form.
``test_metal_words_mps.py`` runs the same kernels against torch."""

from __future__ import annotations

import re

import pytest
import torch

import helion
from helion import exc
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
from helion._testing.metal_words import S
from helion._testing.metal_words import dequant_rows
from helion._testing.metal_words import parts_beside_factored_k
from helion._testing.metal_words import stacked_k_batched
from helion._testing.metal_words import strided_positions
from helion._testing.metal_words import table_columns
from helion._testing.metal_words import word_scales
from helion._testing.metal_words import words_rhs_batched
from helion._testing.metal_words import words_rhs_k
from helion._testing.metal_words import words_rhs_k_tiled
from helion._testing.metal_words import words_rhs_n
import helion.language as hl

# Metal codegen only: other backends' CPU lanes skip the module.
pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

I32 = torch.int32
F16 = torch.float16


def _slice_index(msl: str, name: str) -> str:
    """The index variable of the ``:`` dim's slice loop that ``name``, an
    iota cast from it, reads; asserts that form."""
    m = re.search(rf"auto {name} = static_cast<int>\((indices_\d+)\);", msl)
    assert m is not None, msl
    index = m.group(1)
    assert re.search(
        rf"auto {index} = \(tid\[\d\] \+ \(slice_lane_\d+ \* \d+\)\);", msl
    ) or re.search(rf"auto {index} = slice_lane_\d+;", msl), msl
    return index


@helion.kernel(**S)
def _half_columns(x: torch.Tensor) -> torch.Tensor:
    """x [M, 128]: ``hl.arange(64)``, the length of no ``:`` dim."""
    m = x.size(0)
    out = torch.zeros_like(x)
    for tile_m in hl.tile(m):
        e = hl.arange(64)
        out[tile_m, e] = x[tile_m, e] * 2
    return out


@helion.kernel(**S)
def _arange_beside_tile(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``hl.arange(64)`` added to a tile of 64 columns of x, in a kernel with
    a ``:`` dim of 64 (y's)."""
    m, n = x.shape
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 64]):
        s = y[tile_m, :].sum(1, keepdim=True)
        e = hl.arange(64)
        out[tile_m, tile_n] = x[tile_m, tile_n] + s + e[None, :].to(x.dtype)
    return out


class TestColonArange:
    """``hl.arange(n)`` over the whole extent of a ``:`` dim is that dim's
    index (``free_arange._reduction_dim_index``)."""

    def test_gathers_by_position(self) -> None:
        # Element e's word, nibble shift and group scale come from the head
        # dim's index, at the default config and at one SIMD group.
        args = (torch.zeros(37, 16, dtype=I32), torch.zeros(37, 4, dtype=torch.float16))
        for config in (
            helion.Config(block_sizes=[16]),
            helion.Config(block_sizes=[8], num_warps=1),
        ):
            msl = render_msl(dequant_rows, args, config)
            index = _slice_index(msl, "e")
            assert re.search(r"floor_divide\(e, v_\d+\)", msl), msl
            assert re.search(r"remainder\(e, v_\d+\)", msl), msl
            assert f"out[((indices_0 * 128) + (0 + {index}))]" in msl, msl
        msl = render_msl(word_scales, args, helion.Config(block_sizes=[16]))
        index = _slice_index(msl, "wi")
        assert re.search(
            rf"words\[\(mask_0 \? \(\(indices_0 \* 16\) \+ \(0 \+ {index}\)\)", msl
        ), msl

    def test_masked_positions(self) -> None:
        # A ':' dim of 100 walks more positions than its extent; the gather at
        # the range's value is masked by the dim's own mask there.
        msl = render_msl(
            table_columns,
            (torch.zeros(37, 100), torch.zeros(100)),
            helion.Config(block_sizes=[16]),
        )
        index = _slice_index(msl, "e")
        mask = re.search(rf"auto (mask_\d+) = \({index} < 100\);", msl)
        assert mask is not None, msl
        assert f"table[({mask.group(1)} ? e : 0)]" in msl, msl

    def test_start_and_step(self) -> None:
        msl = render_msl(
            strided_positions, (torch.zeros(37, 128),), helion.Config(block_sizes=[16])
        )
        assert re.search(
            r"auto e = static_cast<int>\(\(16 \+ \(2 \* static_cast<int>\(indices_\d+\)\)\)\);",
            msl,
        ), msl

    def test_meets_a_tile_rejects(self) -> None:
        # The range is the ':' dim's index, held by its reduction block, so it
        # can't stand for tile_n's columns: refused, not paired by position.
        with pytest.raises(
            exc.BackendUnsupported,
            match="A Metal thread holds each element by the block ids",
        ):
            render_msl(
                _arange_beside_tile,
                (torch.zeros(37, 128), torch.zeros(37, 64)),
                helion.Config(block_sizes=[16]),
            )

    def test_other_lengths_reject(self) -> None:
        # No ':' dim of 64: the range keeps its refusal.
        with pytest.raises(
            exc.BackendUnsupported,
            match=r"hl.arange\(\) of length 64: Metal lowers only",
        ):
            render_msl(
                _half_columns, (torch.zeros(37, 128),), helion.Config(block_sizes=[16])
            )


def _mpp(**knobs: object) -> helion.Config:
    return helion.Config.from_dict({"metal_matmul": "mpp", **knobs})


class TestStackedOperands:
    """A word tile's codes, ``torch.stack(parts, d).reshape(...)`` merged into
    the ``:`` dim of the words, as an MPP operand: each thread writes its
    word's 8 parts into the staged tile at ``8 * w + j``
    (``mpp_matmul._merged_parts``), over the op's whole N or K."""

    def test_parts_over_n(self) -> None:
        # The rhs's N (128) is the words' dim (16) times 8; the K tile's tail
        # mask applies to each part (``_mask_to`` over parts).
        args = (
            torch.zeros(37, 100, dtype=torch.float16),
            torch.zeros(100, 16, dtype=I32),
        )
        for config in (
            _mpp(block_sizes=[16, 16], num_warps=4),
            _mpp(block_sizes=[16, 32], num_warps=2),
        ):
            msl = render_msl(words_rhs_n, args, config)
            assert "matmul2d_descriptor(16, 128, " in msl, msl
            for r in range(8):
                assert re.search(
                    r"_mpp_tile\[\(\(\(indices_\d+ - offset_\d+\) \* 128\) \+ "
                    rf"\(\(8 \* \(indices_\d+(__lane\d+)? - 0\)\) \+ {r}\)\)\] = "
                    r"static_cast<half>\(\(mask_\d+ \? ",
                    msl,
                ), msl
        args = (
            torch.zeros(3, 37, 100, dtype=torch.float16),
            torch.zeros(3, 100, 16, dtype=I32),
        )
        msl = render_msl(
            words_rhs_batched, args, _mpp(block_sizes=[16, 16], num_warps=4)
        )
        assert "matmul2d_descriptor(16, 128, " in msl, msl
        assert re.search(
            r"\(\(8 \* \(indices_\d+(__lane\d+)? - 0\)\) \+ 7\)\)\]", msl
        ), msl

    def test_batched_parts_over_k(self) -> None:
        # A batched rhs stacked into its K loop's tile: the op's dims are the
        # value's last two, so the parts lie over K, rows 2 k and 2 k + 1.
        msl = render_msl(
            stacked_k_batched,
            (torch.zeros(2, 37, 96, dtype=F16), torch.zeros(2, 48, 40, dtype=F16)),
            _mpp(block_sizes=[16, 32, 32], num_warps=4),
        )
        assert msl.count("matmul2d<") == 1, msl
        for r in (0, 1):
            row = rf"\(2 \* \(indices_\d+ - offset_\d+\)\) \+ {r}\)"
            assert re.search(rf"_mpp_tile\[\(\(\({row} \* 32\) \+", msl), msl

    def test_parts_beside_a_factored_k_rejects(self) -> None:
        # Parts over N beside a K of 2 * bk: the rhs holds one element per
        # thread along K, which the staged writes would put in one row of
        # each two.
        with pytest.raises(
            exc.BackendUnsupported,
            match=r"over a K of 2 \* a block whose parts lie over another dim",
        ):
            render_msl(
                parts_beside_factored_k,
                (torch.zeros(32, 64, dtype=F16), torch.zeros(16, dtype=F16)),
                _mpp(block_sizes=[16, 16]),
            )

    def test_parts_over_k(self) -> None:
        # The rhs's K (128), transposed words: part j of word w is row 8 w + j,
        # staged K-major (column n's K at n * 128) and read transposed.
        args = (
            torch.zeros(37, 128, dtype=torch.float16),
            torch.zeros(100, 16, dtype=I32),
        )
        msl = render_msl(words_rhs_k, args, _mpp(block_sizes=[16, 32], num_warps=4))
        assert "matmul2d_descriptor(16, 32, 128, false, true, " in msl, msl
        for r in range(8):
            assert re.search(
                r"_mpp_tile\[\(\(\(indices_\d+ - offset_\d+\) \* 128\) \+ "
                rf"\(\(8 \* \(indices_\d+ - 0\)\) \+ {r}\)\)\]",
                msl,
            ), msl
        assert re.search(
            r"_mpp_b = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>"
            r"\(_mpp_tile, dextents<int32_t, 2>\([^;]*128\), 32\), "
            r"metal::array<int32_t, 2>\(\{1, 128\}\)\);",
            msl,
        ), msl


class TestKMajor:
    """A stacked rhs merged into K from a ``:`` slice is staged K-major,
    ``[N][K]``, and read transposed (``TestStackedOperands.test_parts_over_k``);
    one stacked over a K loop's tile stays row-major, ``[K][N]``, whose
    threads may walk N (``mpp_matmul._stacked_from_slice``)."""

    def test_tiled_k_stays_row_major(self) -> None:
        # Codes stacked into a K loop's tile of words (K = 8 * bk), with a K
        # tail, at two tiles.
        for kw, config in (
            (16, _mpp(block_sizes=[4, 16, 32], num_warps=4)),
            (13, _mpp(block_sizes=[4, 16, 32], num_warps=4)),
            (16, _mpp(block_sizes=[2, 16, 16], num_warps=2)),
        ):
            bk, _, bn = config.block_sizes
            args = (
                torch.zeros(37, 8 * kw, dtype=torch.float16),
                torch.zeros(kw, 40, dtype=I32),
            )
            msl = render_msl(words_rhs_k_tiled, args, config)
            assert f"matmul2d_descriptor(16, {bn}, {8 * bk}, false, false, " in msl, msl
            for r in range(8):
                assert re.search(
                    rf"_mpp_tile\[\(\(\(\(8 \* \(indices_\d+(__lane\d+)? - offset_\d+\)\) "
                    rf"\+ {r}\) \* {bn}\) \+ \(indices_\d+(__lane\d+)? - offset_\d+\)\)\]",
                    msl,
                ), msl
            assert re.search(
                rf"dextents<int32_t, 2>\({bn}, \(int\)metal::min\(\(long\)\(\(8 \* \(end_\d+ - "
                rf"offset_\d+\)\)\), \(long\){8 * bk}\)\), "
                rf"metal::array<int32_t, 2>\(\{{1, {bn}\}}\)\);",
                msl,
            ), msl
