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
from helion._testing.metal_words import strided_positions
from helion._testing.metal_words import table_columns
from helion._testing.metal_words import word_scales
import helion.language as hl

# Metal codegen only: other backends' CPU lanes skip the module.
pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

I32 = torch.int32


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
