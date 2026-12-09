"""Masked loads of Metal kernels, rendered on CPU: a masked-off element keeps
the index of each full ``:`` slice that no mask bounds in its address and
moves the rest to 0 (``msl_ast_walker.select_masked_loads``), so a thread's
consecutive elements along the slice keep consecutive addresses.
``test_metal.py``'s ``TestMetalMaskedLoads`` runs them on MPS."""

from __future__ import annotations

import ast
import re

import pytest
import torch

import helion
from helion._compiler.metal.msl_ast_walker import _masked_positions_moved
from helion._testing import skipUnlessBackends
from helion._testing.metal import elementwise_add
from helion._testing.metal import previous_rows
from helion._testing.metal import render_msl
from helion._testing.metal import slice_row_sums
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


def test_row_tail_keeps_the_slice_positions() -> None:
    # 100 rows in tiles of 16: the rows are masked, the 128-wide slice
    # isn't, so a masked-off row loads row 0 at its own column.
    msl = render_msl(
        slice_row_sums, (torch.randn(100, 128),), helion.Config(block_sizes=[16])
    )
    load = (
        "_helion_masked(x[((mask_0 ? (indices_0 * 128) : 0) + "
        "(0 + indices_1__lane{}))], mask_0, 0)"
    )
    for lane in range(8):
        assert load.format(lane) in msl, msl
    assert "x[(mask_0 ?" not in msl, msl


def test_every_position_masked_selects_the_offset() -> None:
    msl = render_msl(
        elementwise_add,
        (torch.randn(1000), torch.randn(1000)),
        helion.Config(block_sizes=[256]),
    )
    assert "_helion_masked(x[(mask_0 ? indices_0 : 0)], mask_0, 0)" in msl, msl


def test_a_users_condition_selects_the_offset() -> None:
    # The columns are a tile, not a full ':' slice: under the user's
    # condition on the row the kernel may read a tile past a smaller
    # tensor, so the load selects its whole offset.
    msl = render_msl(
        previous_rows, (torch.randn(3, 128),), helion.Config(block_sizes=[128])
    )
    load = r"x\[\(v_\d+ \? \(\(sub \* 128\) \+ indices_0\) : 0\)\]"
    assert re.search(load, msl), msl


@helion.kernel(backend="metal", static_shapes=True)
def padded_row(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for r, c in hl.tile([3, 16]):
        if r.index >= 3:
            out[r, c] = x[r, c]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def padded_row_loop(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for r, c in hl.tile([3, 16]):
        for _ in hl.grid((r.index >= 3).to(torch.int32)):
            out[r, c] = x[r, c]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def padded_row_gate(
    x: torch.Tensor, out: torch.Tensor, a: float, b: float
) -> torch.Tensor:
    for r, c in hl.tile([3, 16]):
        if r.index >= 3:
            gate = a
        else:
            gate = b
        if gate > 0.0:
            out[r, c] = x[r, c]
    return out


@pytest.mark.parametrize(
    ("kernel", "extra"),
    [(padded_row, ()), (padded_row_loop, ()), (padded_row_gate, (1.0, 0.0))],
)
def test_a_users_branch_selects_the_offset(
    kernel: helion.Kernel, extra: tuple[float, ...]
) -> None:
    # Only the padded row 3, which mask_0 = r < 3 masks off, enters the
    # branch, the loop or the gate set under the branch: a 16-wide column
    # tile there may lie past a 2-wide x, so it moves with the row.
    msl = render_msl(
        kernel,
        (torch.randn(4, 2), torch.zeros(3, 16), *extra),
        helion.Config(block_sizes=[4, 16], num_threads=[4, 16], pid_type="xyz"),
    )
    load = "_helion_masked(x[(mask_0 ? ((indices_0 * 2) + indices_1) : 0)], mask_0, 0)"
    assert load in msl, msl


#: The parameters the expressions read, the same in every thread.
_UNIFORM = frozenset({"stride", "end", "indices_4__lane9"})

#: The names the lane passes made.
_LANE_COPIES = frozenset({"indices_4__lane1"})

#: The full ':' slices of the buffer that no mask bounds.
_INSIDE = frozenset({"indices_4"})


def _moved(offset: str) -> str | None:
    """:func:`_masked_positions_moved` of *offset* under ``mask_0``."""
    moved = _masked_positions_moved(
        ast.parse(offset, mode="eval").body,
        ast.parse("mask_0", mode="eval").body,
        _INSIDE,
        _UNIFORM,
        _LANE_COPIES,
    )
    return None if moved is None else ast.unparse(moved)


@pytest.mark.parametrize(
    ("offset", "moved"),
    [
        (
            "indices_2 * stride + indices_0 * 128 + indices_4__lane1",
            (
                "(indices_2 * stride + indices_0 * 128 if mask_0 else 0)"
                " + indices_4__lane1"
            ),
        ),
        # A parameter or a local of codegen's is no lane copy, whatever its
        # name.
        (
            "indices_0 * 64 + indices_4__lane9 * 32 + indices_4",
            "(indices_0 * 64 + indices_4__lane9 * 32 if mask_0 else 0) + indices_4",
        ),
        (
            "indices_0 * 64 + indices_4__lane7 * 32 + indices_4",
            "(indices_0 * 64 + indices_4__lane7 * 32 if mask_0 else 0) + indices_4",
        ),
        (
            "(end - 1) * 128 + row[0] * stride + (0 + indices_4__lane1) * stride",
            (
                "((end - 1) * 128 + row[0] * stride if mask_0 else 0)"
                " + (0 + indices_4__lane1) * stride"
            ),
        ),
    ],
)
def test_moves_all_but_the_inside_slices(offset: str, moved: str) -> None:
    # Every term moves, a uniform one or a read of memory too, but the
    # slice's index times its stride.
    assert _moved(offset) == moved


@pytest.mark.parametrize(
    ("offset", "why"),
    [
        ("indices_0 * 128 + indices_1", "no slice kept"),
        ("indices_4__lane1 * stride", "nothing moved"),
        ("indices_4__lane1 * indices_0 + indices_0 * 128", "a stride that varies"),
        ("(indices_4__lane1 + 1) * stride + indices_0 * 128", "a shifted index"),
    ],
)
def test_selects_the_offset(offset: str, why: str) -> None:
    assert _moved(offset) is None, why
