"""CPU tests: a reduction that keeps a full-slice dim reduces each element of
the kept dim on its own.  ``out[tile, :] = y[tile, :, :].sum(-1)`` keeps the
row; on fewer threads than the row has elements and with a vector width above
1, the row's reduction strategy walks a thread's elements in a constexpr
V-loop that encloses the reduction over the last dim.  ``hoist_warp_reduce``
folds the lanes of a V-loop into one accumulator ahead of the cross-thread
reduce, which is the reduction only for lanes of the reduced block: the
reduction lowering names the loops of other blocks
(``mark_vec_lanes_of_other_blocks``), a tile's and a kept dim's alike, and
the hoist leaves them alone."""

from __future__ import annotations

import ast
import functools
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion._testing.kept_row_kernels import ANOTHER_ROOTS_PACKETS
from helion._testing.kept_row_kernels import KEPT_ROW_CHUNKS
from helion._testing.kept_row_kernels import KEPT_ROW_PACKETS
from helion._testing.kept_row_kernels import PRODUCT_PACKETS
from helion._testing.kept_row_kernels import SUMMED_ROW_LOOPED
from helion._testing.kept_row_kernels import kept_row_maxima
from helion._testing.kept_row_kernels import kept_row_means
from helion._testing.kept_row_kernels import kept_row_sums
from helion._testing.kept_row_kernels import kept_row_sums_less_maxima
from helion._testing.kept_row_kernels import kept_row_sums_summed
from helion._testing.kept_row_kernels import row_sums_then_kept_row_sums
from helion._testing.kept_row_kernels import rows_times_a_matrix

if TYPE_CHECKING:
    from typing import Any

    from helion.runtime.kernel import Kernel

pytestmark = pytest.mark.cpu_only

_Y = torch.empty(3, 32, 4)
_OUT = torch.empty(3, 32)
_LAYOUTS = {**KEPT_ROW_PACKETS, **KEPT_ROW_CHUNKS}
_KERNELS = {
    "sum": kept_row_sums,
    "amax": kept_row_maxima,
    "mean": kept_row_means,
}


def _render(
    kernel: Kernel[Any], args: tuple[torch.Tensor, ...], layout: dict[str, object]
) -> ast.FunctionDef:
    """The device function of ``kernel`` at a layout."""
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(kernel, args)
        code = bound.to_code(
            bound.config_spec.normalized_config(helion.Config.from_dict(dict(layout)))
        )
    return next(
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )


@functools.cache
def _device_kernel(kernel: Kernel[Any], layout: str) -> ast.FunctionDef:
    """The device function of a kept-row kernel at a layout, rendered once
    per process."""
    return _render(kernel, (_Y, _OUT), _LAYOUTS[layout])


def _v_loops(node: ast.AST) -> list[ast.For]:
    """The constexpr lane loops under ``node``."""
    return [
        loop
        for loop in ast.walk(node)
        if isinstance(loop, ast.For)
        and ast.unparse(loop.iter).startswith("cutlass.range_constexpr(")
    ]


def _reduces(node: ast.AST) -> list[str]:
    """The cross-thread reduce calls under ``node``, by the name called."""
    names = [
        ast.unparse(call.func) for call in ast.walk(node) if isinstance(call, ast.Call)
    ]
    return [
        name
        for name in names
        if name.startswith("_cute_grouped_reduce") or "warp_reduction_" in name
    ]


def _packet_values(node: ast.AST) -> list[ast.Call]:
    """The values collected for a packet store under ``node``."""
    return [
        call
        for call in ast.walk(node)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "append"
    ]


# Three reductions (a sum, an extremum, and a sum that a division follows) at
# the seven layouts in which a thread walks several elements of the kept row
# in a constexpr V-loop: one packet per thread or several, two or four lanes
# per packet, blocked and strided, the persistent strategy's loop and the
# looped strategy's.  Every pair folded the row's lanes into the reduction.
@pytest.mark.parametrize("layout", [*KEPT_ROW_PACKETS, *KEPT_ROW_CHUNKS])
@pytest.mark.parametrize("reduction", list(_KERNELS))
def test_each_lane_of_a_kept_row_reduces_on_its_own(
    reduction: str, layout: str
) -> None:
    kernel = _device_kernel(_KERNELS[reduction], layout)
    assert "_helion_vfold_acc_" not in ast.unparse(kernel)
    # One V-loop, the row's; each of its lanes loads its own element, reduces
    # it across the threads of the other dim and adds one value to the packet.
    (lanes,) = _v_loops(kernel)
    assert isinstance(lanes.target, ast.Name)
    assert lanes.target.id == (
        "reduction_vec_lane_1"
        if "reduction_loops" in _LAYOUTS[layout]
        else "synthetic_lane_1"
    )
    assert len(_reduces(lanes)) == len(_reduces(kernel)) == 1
    assert len(_packet_values(lanes)) == len(_packet_values(kernel)) == 1


@pytest.mark.parametrize("layout", ["two_lanes", "looped"])
def test_two_reductions_in_a_kept_rows_lane_loop_both_stay(layout: str) -> None:
    """A sum and a maximum over the last dim, whose difference the row
    stores: the lane loop holds both reduces and the one packet value."""
    kernel = _device_kernel(kept_row_sums_less_maxima, layout)
    assert "_helion_vfold_acc_" not in ast.unparse(kernel)
    (lanes,) = _v_loops(kernel)
    assert len(_reduces(lanes)) == len(_reduces(kernel)) == 2
    assert len(_packet_values(lanes)) == len(_packet_values(kernel)) == 1


def test_each_column_of_a_product_is_summed_on_its_own() -> None:
    """The lanes of the columns that a matrix product keeps: they were folded
    into one sum, and the packets of all but the first lane had no value."""
    args = (torch.empty(3, 16), torch.empty(16, 32), _OUT, torch.empty(3, 16))
    kernel = _render(rows_times_a_matrix, args, PRODUCT_PACKETS)
    assert "_helion_vfold_acc_" not in ast.unparse(kernel)
    (lanes,) = _v_loops(kernel)
    assert len(_reduces(lanes)) == len(_reduces(kernel)) == 1
    assert len(_packet_values(lanes)) == len(_packet_values(kernel)) == 1


def test_a_kept_row_that_is_reduced_next_reduces_each_lane_first() -> None:
    """``y[tile, :, :].sum(-1).sum(-1)``: the first reduction keeps the row
    and the second sums it.  The row's lanes are not the first reduction's
    either way: each is reduced over the last dim inside the lane loop, and
    the reduction over the row follows the loop.  (Folding the lanes into
    the first reduction gave the same sum here, as the second took the row's
    sum anyway; the hoist does not know what follows a reduce.)"""
    kernel = _render(kept_row_sums_summed, (_Y, torch.empty(3)), SUMMED_ROW_LOOPED)
    assert "_helion_vfold_acc_" not in ast.unparse(kernel)
    (lanes,) = _v_loops(kernel)
    assert isinstance(lanes.target, ast.Name)
    assert lanes.target.id == "reduction_vec_lane_1"
    assert len(_reduces(lanes)) == 1
    assert len(_reduces(kernel)) == 2


def test_a_lane_loop_outside_the_reduction_keeps_its_fold() -> None:
    """Two root loops.  The vector lanes of the first root's column tile are
    the lanes of the row sum they feed, and the hoist folds them; the second
    root's kept-row reduction is not inside that loop and leaves it
    foldable."""
    kernel = _render(
        row_sums_then_kept_row_sums,
        (torch.empty(8, 256), _Y, torch.empty(8), _OUT),
        ANOTHER_ROOTS_PACKETS,
    )
    (lanes,) = _v_loops(kernel)
    assert isinstance(lanes.target, ast.Name)
    assert lanes.target.id == "vec_lane_1"
    # The loop adds its four lanes up and the one cross-thread reduce follows.
    assert "_helion_vfold_acc_0 = _helion_vfold_acc_0 + " in ast.unparse(lanes)
    assert not _reduces(lanes)
    assert len(_reduces(kernel)) == 1
