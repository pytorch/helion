"""A grouped tcgen05 operand whose rows are a permuted view of stored rows.

A worklist reads its weight as ``weight[group, tile_n, tile_k]``.  A program
that names the stored row of every row of the operand instead
(``weight[group, f(tile_n.index), tile_k]``) reads a permuted view of the
weight where ``f`` is a mixed-radix form of the row index: the operand's
TensorMap takes a dimension per digit, a tile is one box of it, and no copy
of the weight in the operand's order exists
(``tcgen05/operand_row_view.py``).  The tests read the fit and the generated
source. A device test also relaunches the generic fallback under different
callers. The worklist kernel device tests live in ``test_cute_worklist_program.py``.
"""

from __future__ import annotations

import ast
import contextlib
import functools
import math
import re
from typing import TYPE_CHECKING
from typing import Annotated
from typing import Any
from unittest.mock import patch

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

import helion
from helion import exc
from helion._compat import supports_torch_compile_template_lowering
from helion._compiler.compile_environment import HELION_STATIC_DIMS_ATTR
from helion._compiler.compile_environment import tensor_input_sources
from helion._compiler.cute import cute_mma
from helion._compiler.cute import grouped_row_placement
from helion._compiler.cute import target_facts
from helion._compiler.cute import thread_budget
from helion._compiler.cute.backend import CuteBackend
from helion._compiler.cute.grouped_prefix_adaptive_n import (
    grouped_prefix_adaptive_n_analysis_eligible,
)
from helion._compiler.cute.host_values import CALLER_NOT_KEYED
from helion._compiler.cute.host_values import refuse_unheld_launches
from helion._compiler.cute.state import cute_env_state
from helion._compiler.cute.tcgen05 import operand_row_view
from helion._compiler.cute.tcgen05 import search_plan
from helion._compiler.cute.tcgen05.operand_row_view import LOAD_ROWS
from helion._compiler.cute.tcgen05.operand_row_view import MAX_BOX_EXTENT
from helion._compiler.cute.tcgen05.operand_row_view import OperandRowView
from helion._compiler.cute.tcgen05.operand_row_view import fit_row_modes
from helion._compiler.cute.tcgen05_config import repair
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_MN_WORKLIST_MMA_N_CHOICES,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_WORKLIST_MMA_M_CHOICES,
)
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import cute_epilogue
from helion._testing import cute_worklist_program as wp
from helion._testing import default_cute_mma_support
from helion._testing.cute_codegen import require_cute_codegen
from helion._testing.cute_device_layout import device_layout_table
from helion._testing.far_tensors import apart
from helion.autotuner.aot_structural_export import _export_classifiers
from helion.autotuner.aot_structural_export import _export_guard_key
from helion.autotuner.aot_structural_export import export_runtime_guards
import helion.language as hl
from helion.runtime.cute.launcher import _append_cute_wrapper_plan

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.cpu_only

ORIENTATIONS = ("nm", "mn")
N = 512
# The settings of every kernel here.  The tests pin generated text, which is
# that of 32-bit row indices: the kernels state the type, so that
# ``HELION_INDEX_DTYPE`` does not choose another one for them.
_SETTINGS: dict[str, Any] = {
    "backend": "cute",
    "static_shapes": True,
    "fast_math": False,
    "index_dtype": torch.int32,
}
# The device models the admission tables are bound for.
MODELS = ("B200", "GB300")


# What each model's bound kernel records and its planner reads: the
# capability, the SM count (the bind's and the matmul search's), the
# shared-memory capacity of a CTA, the tcgen05 pipelines' budget and the
# reductions' budget.  Both models derive their pipeline budget from the
# capacity, as a device does.
_MODEL_FACTS = {
    "B200": ((10, 0), 148, 232448, 203776, 232448),
    "GB300": ((10, 3), 152, 232448, 203776, 232448),
}


@contextlib.contextmanager
def _model(model: str) -> Iterator[None]:
    """CPU binds and renders for a device model: a GB300 or a B200.  Their
    SM counts and capabilities differ, and so may what a bind is offered.
    Each target sets every fact of ``_MODEL_FACTS`` itself
    (``test_models_are_the_devices_they_name``), so a bind is of its model
    whatever surrounds it."""
    target = (
        cute_epilogue.gb300_render_target
        if model == "GB300"
        else cute_epilogue.b200_render_target
    )
    with target():
        yield


@pytest.mark.parametrize("model", MODELS)
def test_models_are_the_devices_they_name(model: str) -> None:
    """A bind made for a model records that model's capability and SM count,
    and the planner reads that model's SM count and shared-memory facts
    while it renders: a table "on both device models" is one."""
    require_cute_codegen()
    capability, sms, capacity, budget, reduction_budget = _MODEL_FACTS[model]
    with _model(model):
        bound = wp.plain_view._bind_isolated(wp.operands(n=N))
        device = bound.env.device
        assert bound.config_spec.target_device_capability == capability
        assert bound.config_spec.num_sm == sms
        assert search_plan._cuda_num_sms_or_zero(device) == sms
        assert target_facts.per_cta_smem_capacity_bytes(device) == capacity
        assert target_facts.per_cta_smem_budget_bytes(device) == budget
        assert thread_budget.shared_memory_budget_bytes() == reduction_budget


def _paired(n: int, half: int, block: int = 8) -> int:
    return (n // block % 2) * half + n // (2 * block) * block + n % block


def test_fit_reads_the_digits_off_the_rows() -> None:
    """The digits of a view are read off its values: the paired rows are
    eight rows, two halves and the blocks of a half; rows that alternate
    between the halves are two digits; the stored order is one."""
    half = N // 2
    assert fit_row_modes([_paired(n, half) for n in range(N)]) == (
        (8, 1),
        (2, half),
        (N // 16, 8),
    )
    assert fit_row_modes([_paired(n, half, 64) for n in range(N)]) == (
        (64, 1),
        (2, half),
        (N // 128, 64),
    )
    assert fit_row_modes([(n % 2) * half + n // 2 for n in range(N)]) == (
        (2, half),
        (half, 1),
    )
    assert fit_row_modes(list(range(N))) == ((N, 1),)
    # Four digits: the paired rows of each of two stacked weights.
    stacked = [(n // N) * N + _paired(n % N, half) for n in range(2 * N)]
    assert fit_row_modes(stacked) == ((8, 1), (2, half), (N // 16, 8), (2, N))
    # A view of every other stored row is a form as well (its caller asks
    # for every stored row once).
    assert fit_row_modes([2 * n for n in range(N)]) == ((N, 2),)
    # Pairs a quarter apart: the inner digits are 256 rows.
    wide = [(n % 2) * 128 + n // 2 % 128 + n // 256 * 256 for n in range(N)]
    assert fit_row_modes(wide) == ((2, 128), (128, 1), (2, 256))
    # The digits of the stored order in reverse: every stride is smaller
    # than the one before.  A tensor of rows is read as a list is.
    rows = wp.reversed_rows(torch.arange(N), half)
    assert fit_row_modes(rows) == ((2, half), (8, N // 16), (N // 16, 1))


@pytest.mark.parametrize(
    "rows",
    [
        [N - 1 - n for n in range(N)],  # the first row is not stored row 0
        [0, 3, 1, 2],  # no digit explains the second step
        [0, 1, 2, 4, 5, 6, 8, 9],  # runs of three do not divide eight rows
        [n % 4 for n in range(8)],  # the second digit would have step 0
        [0, 1, 4, 5, 2, 3, 6, 8],  # the last row leaves the form
        [],
    ],
)
def test_fit_declines_what_is_no_mixed_radix_form(rows: list[int]) -> None:
    assert fit_row_modes(rows) is None


def test_capability_marker_keeps_its_module_name_and_value() -> None:
    """Kernels outside the repository probe the marker by module and name
    and read a weight as stored only where it reads 1."""
    assert vars(operand_row_view)["GROUPED_OPERAND_ROW_VIEW"] == 1


def test_tile_is_read_in_boxes_when_its_halves_cover_whole_inner_digits() -> None:
    """Each CTA of a pair loads half a tile: a load is one box when it is
    whole groups of the inner digits' rows and at most 256 values of the
    slowest one.  192 rows are two loads of six groups of 16; 48 rows would
    be two loads of a group and a half."""
    view = OperandRowView(
        block_id=0,
        modes=((8, 1), (2, 256), (32, 8)),
        root=None,  # type: ignore[arg-type]
        nodes=(),
    )
    assert view.inner_rows == 16
    assert view.tile_decline(224) is None and view.tile_decline(256) is None
    assert view.tile_decline(192) is None and view.tile_decline(64) is None
    assert "whole groups of 16 rows" in (view.tile_decline(200) or "")
    assert "whole groups of 16 rows" in (view.tile_decline(48) or "")
    flat = OperandRowView(
        block_id=0,
        modes=((2 * MAX_BOX_EXTENT, 1),),
        root=None,  # type: ignore[arg-type]
        nodes=(),
    )
    assert f"more than {MAX_BOX_EXTENT}" in (
        flat.tile_decline(2 * MAX_BOX_EXTENT) or ""
    )
    integer = "cutlass.Int32"
    assert view.shape_expr("rows", integer) == (
        "(8, 2, cutlass.Int32(rows) // cutlass.Int32(16),)"
    )
    assert view.stride_expr("pitch", integer) == (
        "(cutlass.Int32(1) * cutlass.Int32(pitch), "
        "cutlass.Int32(256) * cutlass.Int32(pitch), "
        "cutlass.Int32(8) * cutlass.Int32(pitch),)"
    )


def test_no_tile_a_worklist_names_is_refused_for_a_view() -> None:
    """A view is taken only where the rows of its inner digits divide 16
    rows, and every tile a worklist lays over the weights' rows is whole
    pairs of 16-row loads (the output-column tiles of N,M, the widths of
    M,N): no config of a kernel is refused for the view it reads."""
    # Wide-N ``mma_n=512`` splits into two ``tcgen05_mma_bn=256`` TMA subtiles,
    # so every TMA box height a worklist issues over the weights' rows stays
    # within {64, 128, 192, 224, 256}.
    tiles = {
        *(
            tile // 2 if tile == 512 else tile
            for tile in TCGEN05_GROUPED_MN_WORKLIST_MMA_N_CHOICES
        ),
        *(tile for tile in TCGEN05_GROUPED_WORKLIST_MMA_M_CHOICES if tile),
    }
    assert tiles == {64, 128, 192, 224, 256}
    inner = [rows for rows in range(1, LOAD_ROWS + 1) if LOAD_ROWS % rows == 0]
    assert inner == [1, 2, 4, 8, 16]
    for rows in inner:
        view = OperandRowView(
            block_id=0,
            modes=((rows, 1), (4096 // rows, rows)),
            root=None,  # type: ignore[arg-type]
            nodes=(),
        )
        assert view.inner_rows == rows
        assert all(view.tile_decline(tile) is None for tile in tiles)


@helion.kernel(**_SETTINGS)
def _rows_of(
    a: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
    form: Annotated[str, hl.constexpr],
) -> torch.Tensor:
    """``wp.plain_view`` with the stored rows spelled as ``form`` says, or
    with the activations' depth or the output's columns subscripted by the
    tile's index in place of the tile."""
    experts, width, reduction = weight.shape
    half = width // 2
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        unit = tn.index
        if form == "respelled":
            # ``paired_rows`` in other words.
            stored = (unit - unit % 16) // 2 + unit % 8 + (unit % 16 // 8) * half
        elif form == "blocks of 64":
            stored = (unit // 64 % 2) * half + unit // 128 * 64 + unit % 64
        elif form == "four digits":
            # Halves of halves: eight rows, two halves, two quarters, blocks.
            stored = (
                (unit // 8 % 2) * half
                + (unit // 16 % 2) * (half // 2)
                + unit // 32 * 8
                + unit % 8
            )
        elif form == "stored order":
            stored = unit + 0
        elif form in ("tile's index", "index in the loop"):
            # The stored order by the tile's index itself, named here (the
            # load in the reduction loop reads it from outside its graph) or
            # in the load's own subscript.
            stored = tn.index
        elif form == "second name":
            # ``paired_rows`` under a second name: the copy that carries the
            # name is a statement of the kernel, and it reads the rows.
            rows = wp.paired_rows(unit, half)
            stored = rows
        elif form == "interleaved":
            # Two runs of eight rows a row apart within every 16 rows: the
            # fastest digit is not the stored rows' own.
            stored = (unit % 2) * 8 + unit // 2 % 8 + unit // 16 * 16
        elif form == "backwards":
            stored = (width - 1) - unit
        elif form == "half the rows twice":
            stored = unit // 2
        elif form == "digit read again":
            # A digit of the rows is a value the program reads below too.
            block = unit // 16
            stored = (unit // 8 % 2) * half + block * 8 + unit % 8
        elif form == "read thrice":
            # Forty lines that each read the line before three times: the
            # rows of ``paired_rows`` over 3**40 paths of arithmetic.
            stored = wp.paired_rows(unit, half)
            for _ in hl.static_range(40):
                stored = stored + stored - stored
        elif form == "wraps in int32":
            # ``paired_rows`` in exact integers; the kernel's int32 index
            # wraps at the product, so the rows it reads are other rows.
            stored = wp.paired_rows(unit, half) * 2**25 // 2**25
        elif form == "narrowed scalar":
            # The stored order in exact integers; torch narrows the divisor
            # to the index's int32, 2, and the rows are 0 and 1 again and
            # again.
            stored = unit % (2**32 + 2)
        elif form == "scaled alpha":
            # ``unit - 1 * 3``: the rows two back, around the end.  Read as
            # ``unit - 1`` it would be the stored order.  (A kernel names
            # the factor by keyword; the operator with a positional factor,
            # ``torch.ops.aten.sub.Scalar(unit, 1, 3)``, does not bind.)
            stored = (torch.sub(unit, 1, alpha=3) + 1) % width
        elif form == "two dimensions":
            # The index against itself, summed back to one value a row: the
            # stored order in exact integers, through a tile of the axis by
            # the axis.
            square = unit.reshape(-1, 1) + unit.reshape(1, -1) * 0
            stored = square.sum(1) // square.size(1) % width
        else:
            stored = wp.paired_rows(unit, half)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            if form == "depth by index":
                x = hl.load(a, [row, tk.index], extra_mask=active[:, None])
            else:
                x = hl.load(a, [row, tk], extra_mask=active[:, None])
            if form == "index in the loop":
                acc = torch.addmm(acc, x, weight[expert, tn.index, tk].T)
            else:
                acc = torch.addmm(acc, x, weight[expert, stored, tk].T)
        if form == "digit read again":
            acc = acc + block[None, :].to(torch.float32)
        elif form == "index read again":
            # ``paired_rows`` of an index the program also adds to its sums.
            acc = acc + unit[None, :].to(torch.float32)
        if form == "stored again":
            # The index is a value of the program too: it names the columns.
            hl.store(
                out,
                [row[:, None], stored],
                acc.to(out.dtype),
                extra_mask=active[:, None],
            )
        elif form == "columns by index":
            hl.store(
                out, [row, tn.index], acc.to(out.dtype), extra_mask=active[:, None]
            )
        else:
            hl.store(out, [row, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


# The three kernels below register their block sizes otherwise than
# ``wp.plain_view`` does, each in host code without a branch: a view is
# planned for a bind whose reach is proven, and host code that branches
# between registrations is none that a bind's key holds.
@helion.kernel(**_SETTINGS)
def _columns_first(
    a: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
    order: Annotated[str, hl.constexpr],
) -> torch.Tensor:
    """``wp.plain_view`` with its column tile's block size registered
    first, with a range that holds the 256 rows the heuristic reads in its
    place.  With ``order`` "backwards" the same kernel on its rows in
    reverse, which is no view."""
    experts, width, reduction = weight.shape
    bn = hl.register_block_size(256)
    bm = hl.register_block_size(256)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        if order == "backwards":
            stored = (width - 1) - tn.index
        else:
            stored = wp.paired_rows(tn.index, width // 2)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, stored, tk].T)
        hl.store(out, [row, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


@helion.kernel(**_SETTINGS)
def _narrow_columns(
    a: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
    order: Annotated[str, hl.constexpr],
) -> torch.Tensor:
    """``wp.plain_view`` with its column tile's block size registered in a
    range that ends below the 128 columns of a worklist's tile.  With
    ``order`` "backwards" the same kernel on its rows in reverse, which is
    no view."""
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(16, 64)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        if order == "backwards":
            stored = (width - 1) - tn.index
        else:
            stored = wp.paired_rows(tn.index, width // 2)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, stored, tk].T)
        hl.store(out, [row, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


@helion.kernel(**_SETTINGS)
def _k_to_128(
    a: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``wp.plain_view`` with its K tile registered up to 128 (it stops it
    at 64)."""
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(128)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        stored = wp.paired_rows(tn.index, width // 2)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, stored, tk].T)
        hl.store(out, [row, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


@helion.kernel(**_SETTINGS)
def _rows_beside(
    a: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
    kept: torch.Tensor,
    form: Annotated[str, hl.constexpr],
) -> torch.Tensor:
    """``wp.plain_view``, its rows computed again in every pass of the
    reduction loop, or beside a second statement that stores into ``kept``
    (the rows, one digit of them, an index of the column tile computed for
    it alone, or a tile of ``kept`` itself) or prints a tile of it, the tile
    subscripted by itself or by its index, as ``form`` says; or the rows in
    reverse, which are no view, beside the print or beside nothing.  Under
    any other ``form`` the kernel does not read ``kept``."""
    experts, width, reduction = weight.shape
    half = width // 2
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        if form in ("printed, no view", "no view"):
            stored = (width - 1) - tn.index
        elif form != "inside the loop":
            block = tn.index // 16
            stored = (tn.index // 8 % 2) * half + block * 8 + tn.index % 8
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            if form == "inside the loop":
                rows = wp.paired_rows(tn.index, half)
                acc = torch.addmm(acc, x, weight[expert, rows, tk].T)
            else:
                acc = torch.addmm(acc, x, weight[expert, stored, tk].T)
        hl.store(out, [row, tn], acc.to(out.dtype), extra_mask=active[:, None])
        if form == "rows kept":
            kept[tn] = stored.to(kept.dtype)
        elif form == "digit kept":
            kept[tn] = block.to(kept.dtype)
        elif form == "columns kept":
            kept[tn] = (tn.index // 16).to(kept.dtype)
        elif form == "tile copied":
            kept[tn] = kept[tn] + 1
        elif form == "tile copied by index":
            kept[tn.index] = kept[tn.index] + 1
        elif form in ("tile printed", "printed, no view"):
            hl.device_print("column ", kept[tn])
        elif form == "tile printed by index":
            hl.device_print("column ", kept[tn.index])
    return out


@helion.kernel(**_SETTINGS)
def _rows_into_own(
    a: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    select: int,
    form: Annotated[str, hl.constexpr],
    order: Annotated[str, hl.constexpr],
) -> torch.Tensor:
    """``wp.plain_fresh_view`` into an output the host selects between two of
    its own, the second two bytes off a boundary (``form`` "selected"), into
    a view of such a selection ("viewed"), or into one of its own that it
    restrides ("restrided"); with ``order`` "backwards" the same kernel on
    its rows in reverse, which is no view."""
    experts, width, reduction = weight.shape
    count = a.size(0)
    if form == "restrided":
        flat = torch.empty([count * width], dtype=a.dtype, device=a.device)
        out = torch.as_strided(flat, (count, width), (width, 1))
    elif form == "selected":
        if select > 0:
            out = torch.empty([count, width], dtype=a.dtype, device=a.device)
        else:
            spare = torch.empty([count * width + 1], dtype=a.dtype, device=a.device)
            out = spare[1:].view(count, width)
    else:
        if select > 0:
            flat = torch.empty([count * width], dtype=a.dtype, device=a.device)
        else:
            flat = torch.empty([count * width + 1], dtype=a.dtype, device=a.device)[1:]
        out = flat.view(count, width)
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, count, width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        if order == "backwards":
            stored = (width - 1) - tn.index
        else:
            stored = wp.paired_rows(tn.index, width // 2)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, stored, tk].T)
        hl.store(out, [row, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


@helion.kernel(**_SETTINGS)
def _rows_onto(
    a: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
    start_at: Annotated[str, hl.constexpr],
    order: Annotated[str, hl.constexpr],
) -> torch.Tensor:
    """``wp.plain_view`` onto an accumulator that starts at one
    (``start_at`` "one"), or onto one of the operands' own type ("operands'
    type": ``torch.addmm`` adds FP8 operands to no float32 accumulator, so
    the kernel of such operands sums in theirs); with ``order`` "backwards"
    the same kernel on its rows in reverse, which is no view, and with
    "stored" on the stored order (``wp.plain``'s operand)."""
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        if order == "backwards":
            stored = (width - 1) - tn.index
        elif order == "paired":
            stored = wp.paired_rows(tn.index, width // 2)
        if start_at == "one":
            acc = hl.full([tm, tn], 1.0, dtype=torch.float32)
        else:
            acc = hl.zeros([tm, tn], dtype=a.dtype)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            if order == "stored":
                acc = torch.addmm(acc, x, weight[expert, tn, tk].T)
            else:
                acc = torch.addmm(acc, x, weight[expert, stored, tk].T)
        hl.store(out, [row, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


@helion.kernel(**_SETTINGS)
def _columns_from_eight(
    a: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``wp.plain_view`` over the columns ``[8, width + 8)``: column ``n`` of
    ``out`` is the product with stored row ``paired_rows(n % width)``.  The
    rows at a tile index counted from zero are the paired rows; the rows
    the program reads start eight columns into them."""
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile(
        [0, 0, 8], [experts, a.size(0), width + 8], block_size=[1, bm, bn]
    ):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        stored = wp.paired_rows(tn.index % width, width // 2)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, stored, tk].T)
        hl.store(out, [row, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


@helion.kernel(**_SETTINGS)
def _rows_from_one(
    a: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``wp.plain_view`` but for row 0 of every group: the M tile runs over
    ``[1, rows + 1)``."""
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile(
        [0, 1, 0], [experts, a.size(0) + 1, width], block_size=[1, bm, bn]
    ):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        stored = wp.paired_rows(tn.index, width // 2)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, stored, tk].T)
        hl.store(out, [row, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


@helion.kernel(**_SETTINGS)
def _placed_view(
    a: torch.Tensor,
    weights: torch.Tensor,
    ends: torch.Tensor,
    routes: torch.Tensor,
    owners: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The placed-row idiom (``test_cute_grouped_row_placement.py``: row
    ``m`` of group ``g`` goes to the slot ``routes[g, m]`` names in ``first``
    or ``second``, when ``owners`` names that row for the slot) on the rows
    ``paired_rows`` names of the weights."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, m, n in hl.tile(
        [weights.size(0), a.size(0), weights.size(1)], block_size=[1, bm, bn]
    ):
        g = group.index.sum()
        start = ends[g]
        size = ends[g + 1] - start
        rows = start + m.index
        live = m.index < size
        stored = wp.paired_rows(n.index, weights.size(1) // 2)
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [rows, k], extra_mask=live[:, None])
            accum = torch.addmm(accum, x, weights[g, stored, k].T)
        value = accum.to(first.dtype)
        code = hl.load(routes, [g, m.index], extra_mask=live)
        slots = first.size(0)
        offset = code % slots
        tag = g * routes.size(1) + m.index
        for peer in hl.static_range(2):
            dest = first if peer == 0 else second
            belongs = (code // slots == peer) & (owners[peer, offset] == tag)
            hl.store(dest, [offset, n], value, extra_mask=(live & belongs)[:, None])
    return first, second


@functools.cache
def _bound(name: str, form: str = ""):
    with cute_epilogue.gb300_render_target():
        if form:
            kernel = wp.plain_rows if name == "plain_rows" else _rows_of
            return kernel._bind_isolated((*wp.operands(n=N), form))
        gated = name.startswith("gated")
        extra = ("swiglu",) if gated else ()
        width = N // 2 if gated else 0
        return getattr(wp, name)._bind_isolated(
            (*wp.operands(n=N, width=width), *extra)
        )


@functools.cache
def _code(name: str, orientation: str, form: str = "") -> str:
    require_cute_codegen()
    with cute_epilogue.gb300_render_target():
        return _bound(name, form).to_code(
            wp.worklist_config(orientation), output_origin_lines=False
        )


def _plans(code: str) -> list[dict[str, object]]:
    (line,) = [
        line for line in code.splitlines() if "._helion_cute_wrapper_plans = " in line
    ]
    return ast.literal_eval(line.split(" = ", 1)[1])


def _descriptor(code: str, operand: str) -> str:
    (line,) = [
        line.strip()
        for line in code.splitlines()
        if f"tcgen05_grouped_tensormap_real_{operand} = " in line
    ]
    return line


_I32 = "cutlass.Int32"
_STRIDE = "weight.layout.stride[1]"
_VIEW = (
    f"cute.make_layout(((8, 2, {_I32}(tcgen05_grouped_problem_n) // {_I32}(16)), "
    f"tcgen05_grouped_problem_k), stride=(({_I32}(1) * {_I32}({_STRIDE}), "
    f"{_I32}({N // 2}) * {_I32}({_STRIDE}), {_I32}(8) * {_I32}({_STRIDE})), "
    "weight.layout.stride[2]))"
)


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_descriptor_of_the_weights_has_a_dimension_per_digit(orientation: str) -> None:
    """The per-group descriptor of the weights is laid over the stored rows
    with the view's digits as its row dimensions, and the host's atom is
    built over the same modes: physical B in the M,N orientation, physical
    A in N,M."""
    code = _code("plain_view", orientation)
    operand, key = ("b", "rhs") if orientation == "mn" else ("a", "lhs")
    assert _VIEW in _descriptor(code, operand)
    (plan,) = [plan for plan in _plans(code) if plan["kind"] == "tcgen05_ab_tma"]
    assert plan[f"{key}_tma_row_modes"] == [[8, 1], [2, N // 2], [N // 16, 8]]
    other = "lhs" if key == "rhs" else "rhs"
    assert f"{other}_tma_row_modes" not in plan
    body: list[str] = []
    _append_cute_wrapper_plan(body, [], plan, num_sm=148)
    index = plan[f"{key}_idx"]
    layout = (
        f"cute.make_layout(((8, 2, {N // 16},), arg{index}_shape2), "
        f"stride=((1 * arg{index}_stride1, {N // 2} * arg{index}_stride1, "
        f"8 * arg{index}_stride1,), arg{index}_stride2))"
    )
    assert sum(layout in line for line in body) == 1
    # The kernel of the stored order has neither.
    plain = _code("plain", orientation)
    assert "tma_row_modes" not in plain and "((8, 2" not in plain


# 3 cases: the two forms of a descriptor over every group, and the two
# operands the flattened one is laid over.  M,N has both: a tile of 224
# columns ends inside a group's 512 and keeps the groups an axis of their
# own, a tile of 256 does not.
@pytest.mark.parametrize(
    ("orientation", "mma_n"), [("nm", 0), ("mn", 224), ("mn", 256)]
)
def test_immutable_descriptor_has_the_digits_beside_its_groups(
    orientation: str, mma_n: int
) -> None:
    """A worklist that allocates its output reads its weights through one
    descriptor for every group.  The view's digits are dimensions of that
    descriptor too: beside a group axis where a tile can end inside a
    group's rows (M,N), and with the groups as one more digit of the
    flattened rows where it cannot (N,M, and M,N on whole tiles).  The
    device addresses a tile as it does in the stored order."""
    require_cute_codegen()
    overrides = {"tcgen05_grouped_worklist_mma_n": mma_n} if mma_n else {}
    config = wp.worklist_config(
        orientation, tcgen05_grouped_full_allocation_a=True, **overrides
    )
    codes = []
    for name in ("plain_fresh_view", "plain_fresh"):
        with cute_epilogue.gb300_render_target():
            bound = getattr(wp, name)._bind_isolated(wp.operands(n=N)[:3])
            codes.append(bound.to_code(config, output_origin_lines=False))
    view, plain = codes
    (plan,) = [plan for plan in _plans(view) if plan["kind"] == "tcgen05_ab_tma"]
    key = "rhs" if orientation == "mn" else "lhs"
    assert plan[f"{key}_tma_row_modes"] == [[8, 1], [2, N // 2], [N // 16, 8]]
    assert plan["full_allocation_a"] is True
    group_axis = mma_n == 224
    assert plan.get("full_allocation_b_rank3", False) is group_axis
    body: list[str] = []
    _append_cute_wrapper_plan(body, [], plan, num_sm=148)
    index = plan[f"{key}_idx"]
    modes = (
        f"1 * arg{index}_stride1, {N // 2} * arg{index}_stride1, 8 * arg{index}_stride1"
    )
    layout = (
        f"cute.make_layout(((8, 2, {N // 16},), arg{index}_shape2, arg{index}_shape0), "
        f"stride=(({modes},), arg{index}_stride2, arg{index}_stride0))"
        if group_axis
        else f"cute.make_layout(((8, 2, {N // 16}, arg{index}_shape0,), arg{index}_shape2), "
        f"stride=(({modes}, arg{index}_stride0,), arg{index}_stride2))"
    )
    assert sum(layout in line for line in body) == 1
    # The weights' descriptor is not rewritten on the device, and the tile's
    # coordinates are those of the stored order.
    operand = "b" if orientation == "mn" else "a"
    assert f"tcgen05_grouped_tensormap_real_{operand} = " not in view
    coordinates = [
        [
            line.strip()
            for line in code.splitlines()
            if line.strip().startswith(f"g{operand.upper()}_tma = ")
        ]
        for code in codes
    ]
    assert coordinates[0] == coordinates[1] and len(coordinates[0]) == 1


_OWNED = re.compile(r"^\s+(pass|v_\d+ = \d+)$")
_TEMPORARY = re.compile(r"\bv_\d+\b")


def _statements(code: str, name: str) -> list[str]:
    """The lines of a rendered module but for what follows from its source
    text alone: its name and docstring, the import of the module its helper
    lives in, the numbers of its temporaries, and the constants and the
    ``pass`` the view's index arithmetic leaves (the contraction owns it)."""
    return [
        _TEMPORARY.sub("v_", line.replace(name, "KERNEL"))
        for line in code.splitlines()
        if not _OWNED.match(line)
        and " as _source_module" not in line
        and not line.lstrip().startswith(("'", '"'))
    ]


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_kernel_differs_from_the_stored_order_in_its_descriptor_alone(
    orientation: str,
) -> None:
    """Shared memory holds the tile of the view as it would hold the tile of
    a copy in that order: every statement of the kernel but the weights'
    descriptor and the plan that names its modes is the stored order's, the
    three statements of the prologue that read a group's offsets among them
    (each worklist reads its layout as the source's row indices do).  Of the
    index arithmetic the constants it names and a ``pass`` are left
    (``_statements`` takes them out); no statement computes a row."""
    view = _statements(_code("plain_view", orientation), "plain_view")
    plain = _statements(_code("plain", orientation), "plain")
    assert len(view) == len(plain)
    changed = [(a, b) for a, b in zip(view, plain, strict=True) if a != b]
    assert len(changed) == 2
    assert "tcgen05_grouped_tensormap_real_" in changed[0][0]
    assert "_helion_cute_wrapper_plans" in changed[1][0]
    assert "// 16" not in "".join(
        line for line in view if "tensormap_real_" not in line
    )
    layout = [
        line
        for line in view
        if line.split(" = ")[0].strip()
        in (
            "tcgen05_grouped_raw_start",
            "tcgen05_grouped_raw_end",
            "tcgen05_grouped_raw_extent",
        )
    ]
    assert len(layout) == 3 and set(layout).isdisjoint(a for a, _ in changed)


@pytest.mark.parametrize("form", ["stored order", "tile's index", "index in the loop"])
def test_stored_rows_spelled_with_an_index_are_the_plain_operand(form: str) -> None:
    """Row ``n`` of the operand as stored row ``n`` is no view: the kernel is
    the stored order's, descriptor and plan included.  That holds for
    arithmetic that leaves the index as it is, for the tile's index itself
    named before the reduction loop (the load reads it from outside its
    graph, where no pass turns it into the tile), and for the index in the
    load's own subscript.  The first two were the generic lowering's under
    every config on origin/main, and the third was a worklist there."""
    code = _code("", "mn", form)
    assert "tma_row_modes" not in code
    assert _descriptor(code, "b") == _descriptor(_code("plain", "mn"), "b")

    def device(lines: list[str]) -> list[str]:
        # The host function of ``_rows_of`` has the form's argument, whose
        # annotation its module imports ``hl`` for.
        host = ("import helion.language as hl", "def KERNEL(")
        return [line for line in lines if not line.startswith(host)]

    view = _statements(code, "_rows_of")
    stored = _statements(_code("plain", "mn"), "plain")
    assert device(view) == device(stored)


@pytest.mark.parametrize("form", ["depth by index", "columns by index"])
def test_subscript_by_a_tiles_index_is_the_subscript_by_the_tile(form: str) -> None:
    """``x[rows, tile.index]`` names the elements ``x[rows, tile]`` names.
    The view kernel that spells the activations' depth or the output's
    columns by the tile's index is the kernel that spells them by the tile:
    the same candidate with the same default config and seeds, and the same
    worklist over the view under that config."""
    require_cute_codegen()
    spelled, by_tile = _bound("", form), _bound("", "paired")
    for bound in (spelled, by_tile):
        assert bound.config_spec.tcgen05.search_enabled
        assert bound.config_spec.tcgen05.grouped_device_worklist_supported
    default = spelled.config_spec.default_config()
    assert default.config == by_tile.config_spec.default_config().config
    assert default["tcgen05_grouped_mode"] == "worklist_nm"
    assert [seed.config for seed in spelled.config_spec.compiler_seed_configs] == [
        seed.config for seed in by_tile.config_spec.compiler_seed_configs
    ]
    with cute_epilogue.gb300_render_target():
        codes = [
            bound.to_code(default, output_origin_lines=False)
            for bound in (spelled, by_tile)
        ]
    assert "tma_row_modes" in codes[1]
    assert _statements(codes[0], "_rows_of") == _statements(codes[1], "_rows_of")


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_lanes_gate_the_view_as_they_gate_a_copy(orientation: str) -> None:
    """The program the lanes run reads the accumulator, not the weight: the
    gate of paired columns is the same program over the view as over a copy
    in that order."""
    view = _statements(_code("gated_view", orientation), "gated_view")
    copy = _statements(_code("gated", orientation), "gated")
    changed = [(a, b) for a, b in zip(view, copy, strict=True) if a != b]
    assert len(view) == len(copy) and len(changed) == 2
    assert wp.WORKLIST_PROGRAM in _code("gated_view", orientation)


def test_view_is_read_off_the_values_not_the_spelling() -> None:
    """Other words for the same rows are the same view (a value that many
    lines read is evaluated once, not once a path)."""
    assert _VIEW in _descriptor(_code("", "mn", "respelled"), "b")
    assert _VIEW in _descriptor(_code("", "mn", "read thrice"), "b")


# 4 cases: four views beside the paired rows.  With the stored order's
# digits A, B, C fastest first the paired rows read A C B; these read B A in
# two digits, A C B again with other extents, C B A and B A C.  M,N for two
# and N,M for two; ``test_descriptor_of_the_weights_has_a_dimension_per_digit``
# has both orientations of one view.
@pytest.mark.parametrize(
    ("name", "form", "orientation", "digits"),
    [
        ("plain_rows", "strands", "mn", ((2, N // 2), (N // 2, 1))),
        ("plain_rows", "quads", "nm", ((4, 1), (2, N // 2), (N // 8, 4))),
        ("plain_rows", "reversed", "mn", ((2, N // 2), (8, N // 16), (N // 16, 1))),
        ("", "interleaved", "nm", ((2, 8), (8, 1), (N // 16, 16))),
    ],
)
def test_other_orders_of_the_digits_are_views_too(
    name: str, form: str, orientation: str, digits: tuple[tuple[int, int], ...]
) -> None:
    """Every digit is a dimension of the weights' descriptor with its step
    as the stride, whatever the order of the steps: the plan names the
    digits, and the device's descriptor has their extents and strides."""
    code = _code(name, orientation, form)
    operand, key = ("b", "rhs") if orientation == "mn" else ("a", "lhs")
    (plan,) = [plan for plan in _plans(code) if plan["kind"] == "tcgen05_ab_tma"]
    assert plan[f"{key}_tma_row_modes"] == [list(mode) for mode in digits]
    inner = [str(extent) for extent, _step in digits[:-1]]
    rows = math.prod(extent for extent, _step in digits[:-1])
    shape = (
        f"(({', '.join(inner)}, {_I32}(tcgen05_grouped_problem_n) // {_I32}({rows})), "
        "tcgen05_grouped_problem_k)"
    )
    strides = ", ".join(
        f"{_I32}({step}) * {_I32}({_STRIDE})" for _extent, step in digits
    )
    layout = f"cute.make_layout({shape}, stride=(({strides}), weight.layout.stride[2]))"
    assert layout in _descriptor(code, operand)


@pytest.mark.parametrize("name", ["plain_view", "gated_view"])
def test_config_a_kernel_starts_from_reads_the_view(name: str) -> None:
    """The narrowest tile is a box of every view that is taken, so the
    default config of a kernel that names its rows is a worklist over them:
    no such kernel is left without a config to start from."""
    require_cute_codegen()
    bound = _bound(name)
    with cute_epilogue.gb300_render_target():
        code = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )
    (plan,) = [plan for plan in _plans(code) if plan["kind"] == "tcgen05_ab_tma"]
    modes = [[8, 1], [2, N // 2], [N // 16, 8]]
    assert modes in (plan.get("lhs_tma_row_modes"), plan.get("rhs_tma_row_modes"))


# 11 forms, one for each reason an index is no view of the weight: rows
# with a negative step, rows read twice, four ways the program reads the
# index again (the last a copy of it under a second name), inner digits
# wider than a load, a fourth digit, and three ways the kernel's integers
# differ from exact ones.
@pytest.mark.parametrize(
    "form",
    [
        "backwards",
        "half the rows twice",
        "stored again",
        "digit read again",
        "index read again",
        "second name",
        "blocks of 64",
        "four digits",
        "wraps in int32",
        "narrowed scalar",
        "scaled alpha",
    ],
)
def test_other_indices_keep_the_generic_lowering(form: str) -> None:
    """Rows in reverse have no positive stride, half the rows twice are not
    a view of the stored tensor, an index the program also stores with, a
    digit of it and the tile's index it is computed from are values of the
    kernel when the program reads them again (a copy of the rows under a
    second name reads them too), 128 rows of inner digits are
    not whole in every load of a worklist and four digits are one more than
    a descriptor over all groups holds beside them, and arithmetic that
    leaves the index's integer type (a product that wraps, a scalar torch
    narrows, a difference torch scales) is a permutation only in exact
    integers: none is a worklist, as before, and a worklist config is
    refused."""
    bound = _bound("", form)
    assert not bound.config_spec.tcgen05.search_enabled
    assert _bound("plain_view").config_spec.tcgen05.search_enabled
    with (
        cute_epilogue.gb300_render_target(),
        pytest.raises(exc.InvalidConfig, match="tcgen05"),
    ):
        bound.to_code(wp.worklist_config("mn"))


@functools.cache
def _beside(form: str):
    with cute_epilogue.gb300_render_target():
        return _rows_beside._bind_isolated(
            (*wp.operands(n=N), torch.empty([N], dtype=torch.int32), form)
        )


# 8 forms.  Three for what the worklist's proof asks of a view's index
# beyond its values: that it is computed once, outside the reduction loop,
# that the operand alone reads it, and that the operand alone reads the
# arithmetic behind it.  Three for a statement beside the contraction that
# reads none of the view's nodes, which the proof does not look at: a store
# that reads the column tile's index, a store that reads a tile of a tensor,
# and a statement that is no store, a print of such a tile.  Two for the
# last two with the tile subscripted by its index: a decline is not passed
# by spelling a subscript another way.
@pytest.mark.parametrize(
    "form",
    [
        "inside the loop",
        "rows kept",
        "digit kept",
        "columns kept",
        "tile copied",
        "tile copied by index",
        "tile printed",
        "tile printed by index",
    ],
)
def test_view_whose_worklist_is_not_proven_is_no_candidate(form: str) -> None:
    """The worklist's descriptors read the rows of a view, and its lanes
    leave out the arithmetic that names them.  Rows computed again in every
    pass of the reduction loop, rows a second statement keeps, and rows one
    of whose digits a second statement keeps are views by their values, but
    the worklist's proof declines each.  A second statement that reads none
    of the view's nodes (an index of the column tile of its own, a tile of
    another tensor) passes that proof, and the collective path runs it once
    a thread: it refuses such a store when it generates the worklist, and
    it prints a constant in the place of the element a print names.  A
    kernel with an effect the worklist does not own is declined before.  No
    other tcgen05 schedule reads a view, so such a kernel is no candidate
    of the search: its config space, its default config and its seeds are
    those of a kernel whose index is no view (rows in reverse), its source
    has no tcgen05 schedule and none of a candidate's launch lines, and a
    worklist config is refused.  The print then prints the element it
    loads.  The same kernel without the second statement is a worklist."""
    require_cute_codegen()
    bound, alone = _beside(form), _beside("alone")
    assert alone.config_spec.tcgen05.search_enabled
    assert alone.config_spec.tcgen05.grouped_device_worklist_supported
    assert not bound.config_spec.tcgen05.search_enabled
    default = bound.config_spec.default_config()
    other = _bound("", "backwards").config_spec
    assert set(default.config) == set(other.default_config().config)
    assert default["block_sizes"] == other.default_config()["block_sizes"]
    assert [seed.config for seed in bound.config_spec.compiler_seed_configs] == [
        seed.config for seed in other.compiler_seed_configs
    ]
    with cute_epilogue.gb300_render_target():
        code = bound.to_code(default, output_origin_lines=False)
        with pytest.raises(exc.InvalidConfig, match="tcgen05"):
            bound.to_code(wp.worklist_config("mn"))
    assert "tcgen05" not in code and "griddepcontrol" not in code
    assert "_helion_cute_use_pdl" not in code
    if form.startswith("tile printed"):
        (printed,) = re.findall(r"cute\.printf\('column \{\}', (\w+)\)", code)
        assert re.search(rf"{printed} = \(kept\.iterator \+ .*\)\.load\(\)", code)


def test_row_count_stays_a_symbol_without_static_shapes() -> None:
    """A kernel bound without static shapes is one kernel for every size of
    its weight.  Looking at the rows' index does not take the number of the
    rows: the count stays an argument of the launch, whose grid follows the
    tensor of each call (the generic lowering, as before)."""
    require_cute_codegen()
    kernel = helion.kernel(_rows_of.fn, **(_SETTINGS | {"static_shapes": False}))
    with cute_epilogue.gb300_render_target():
        bound = kernel._bind_isolated((*wp.operands(n=N), "paired"))
        code = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )
    assert not bound.config_spec.tcgen05.search_enabled
    assert "weight.size(1)" in code
    assert f"({N} + " not in code


def _graph_tensor(
    size: list[int], stride: list[int], dtype: torch.dtype
) -> torch.Tensor:
    """The placeholder an Inductor lowering binds for a tensor of a graph:
    literal sizes, each marked static, on the strides given."""
    storage = sum((n - 1) * s for n, s in zip(size, stride, strict=True)) + 1
    tensor = torch.empty([storage], dtype=dtype).as_strided(size, stride)
    setattr(tensor, HELION_STATIC_DIMS_ATTR, frozenset(range(len(size))))
    return tensor


# 3 graphs: one that keeps every stride literal, and one for each operand of
# the contraction whose inner stride a graph may keep symbolic.
@pytest.mark.skipif(
    not supports_torch_compile_template_lowering(),
    reason="this PyTorch build lacks Helion's Inductor template lowering",
)
@pytest.mark.parametrize("symbolic", ["", "a", "weight"])
def test_kernel_of_a_graph_keeps_the_generic_lowering(symbolic: str) -> None:
    """An Inductor graph binds a kernel without static shapes: it marks
    every size static, and a stride it keeps symbolic has the number of its
    placeholder, so the bind cannot tell it from a literal one.  The
    worklist's descriptors are not built for such an operand.  A view is
    taken only in a kernel with static shapes: in a graph the kernel that
    names its rows is no candidate of the tcgen05 search, and its default
    config renders the generic lowering, whichever stride stays symbolic."""
    from helion._compiler._inductor.template_buffer import render_inductor_ast

    require_cute_codegen()
    kernel = helion.kernel(
        wp.plain_view.fn,
        **(_SETTINGS | {"static_shapes": False, "autotune_effort": "none"}),
    )
    bf16 = torch.bfloat16
    args = {
        "a": _graph_tensor([1024, 128], [128, 1], bf16),
        "weight": _graph_tensor([4, N, 128], [N * 128, 128, 1], bf16),
        "offsets": _graph_tensor([5], [1], torch.int64),
        "out": _graph_tensor([1024, N], [N, 1], bf16),
    }
    with cute_epilogue.gb300_render_target():
        bound = kernel._bind_isolated(tuple(args.values()))
        default = bound.config_spec.default_config()
        code = ast.unparse(
            render_inductor_ast(
                bound,
                default,
                symbolic_input_layouts=bool(symbolic),
                symbolic_strides=tensor_input_sources(
                    args, [args[symbolic]] if symbolic else []
                ),
            )
        )
    assert not bound.config_spec.tcgen05.search_enabled
    assert "tcgen05_grouped_mode" not in default.config
    assert "tcgen05" not in code


def test_placed_rows_start_from_a_worklist_over_the_view() -> None:
    """A kernel that stores placed rows starts from the 192-column tile of
    M,N on 128 rows, where each CTA of the pair loads 96 rows of the
    weights: six whole groups of the paired rows' 16.  Its default config is
    the worklist over the view."""
    require_cute_codegen()
    operands = (
        torch.empty((256, 256), dtype=torch.bfloat16),
        torch.empty((4, N, 256), dtype=torch.bfloat16),
        torch.tensor([0, 0, 1, 77, 193]),
        torch.empty((4, 256), dtype=torch.int32),
        torch.empty((2, 320), dtype=torch.int32),
        torch.empty((320, N), dtype=torch.bfloat16),
        torch.empty((320, N), dtype=torch.bfloat16),
    )
    with cute_epilogue.gb300_render_target():
        bound = _placed_view._bind_isolated(operands)
        default = bound.config_spec.default_config()
        code = bound.to_code(default, output_origin_lines=False)
    assert default["tcgen05_grouped_worklist_orientation"] == "mn"
    assert default["tcgen05_grouped_worklist_mma_n"] == 192
    (plan,) = [plan for plan in _plans(code) if plan["kind"] == "tcgen05_ab_tma"]
    assert plan["rhs_tma_row_modes"] == [[8, 1], [2, N // 2], [N // 16, 8]]
    assert "_helion_tc_place.store_staged_rows(" in code


def test_a_placed_view_exports_its_device_agreement_guard() -> None:
    """The structural dispatcher checks agreement on each new set of tensors."""
    require_cute_codegen()
    operands = (
        torch.empty((256, 256), dtype=torch.bfloat16),
        torch.empty((4, N, 256), dtype=torch.bfloat16),
        torch.tensor([0, 0, 1, 77, 193]),
        torch.empty((4, 256), dtype=torch.int32),
        torch.empty((2, 320), dtype=torch.int32),
        torch.empty((320, N), dtype=torch.bfloat16),
        torch.empty((320, N), dtype=torch.bfloat16),
    )
    with cute_epilogue.gb300_render_target():
        bound = _placed_view._bind_isolated(operands)
        assert bound.config_spec.tcgen05.grouped_row_placement
        assert (
            grouped_row_placement.PLACED_ROWS_ONE_DEVICE_KEY
            in bound.env.runtime_input_specializations
        )
        guards, expected = export_runtime_guards(bound, operands)
        key = grouped_row_placement.PLACED_ROWS_ONE_DEVICE_KEY
        (guard,) = (g for g in guards if g[0] == key)
        assert guard[5] == ("device",)
        checks = _export_classifiers((guard,))
        (one_device,) = (value for value in expected if value[0] == key)
        assert _export_guard_key(operands, (guard,), checks) == (one_device,)
        mode = FakeTensorMode()

        def on_device(index: int) -> tuple[torch.Tensor, ...]:
            return tuple(
                FakeTensor(
                    mode,
                    torch.empty_like(tensor, device=torch.device("meta")),
                    torch.device("cuda", index),
                )
                for tensor in operands
            )

        first, second = on_device(0), on_device(1)
        assert _export_guard_key(first, (guard,), checks) == (one_device,)
        assert _export_guard_key(second, (guard,), checks) == (one_device,)
        mixed = (*first[:-1], second[-1])
        assert _export_guard_key(mixed, (guard,), checks) != (one_device,)


def test_only_an_admitted_weight_row_view_holds_the_caller() -> None:
    """A declined view uses an ordinary launch even when a later caller has a tensor subclass."""
    require_cute_codegen()

    def launch(*args: object) -> object:
        return args[0]

    class Subclass(torch.Tensor):
        pass

    with cute_epilogue.gb300_render_target():
        small = wp.operands(n=160)
        a, weights, offsets, out = wp.operands()
        unaligned = torch.empty(out.numel() + 1, dtype=out.dtype)[1:].view_as(out)
        for args in (small, (a, weights, offsets, unaligned)):
            declined = wp.plain_view._bind_isolated(args)
            assert not declined.config_spec.tcgen05.search_enabled
            if args is small:
                assert declined.config_spec.default_config().block_sizes == [16, 16, 16]
            assert cute_env_state(declined.env).unheld_host_value == CALLER_NOT_KEYED
            assert refuse_unheld_launches(declined, launch) is launch

        plain = _rows_of._bind_isolated((*small, "backwards"))
        assert not plain.config_spec.tcgen05.search_enabled
        assert cute_env_state(plain.env).unheld_host_value == CALLER_NOT_KEYED

        admitted = wp.plain_view._bind_isolated((a, weights, offsets, out))
        assert admitted.config_spec.tcgen05.search_enabled
        assert admitted.config_spec.tcgen05.grouped_operand_row_view
        assert cute_env_state(admitted.env).unheld_host_value is None
        with pytest.raises(exc.BackendUnsupported):
            refuse_unheld_launches(admitted, launch)(
                a.as_subclass(Subclass), weights, offsets, out
            )


@pytest.mark.cuda
def test_a_declined_weight_row_view_relaunches_under_a_torch_mode() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires a Blackwell datacenter GPU")

    class Forward(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            return func(*args, **(kwargs or {}))

    class Subclass(torch.Tensor):
        pass

    a, weights, _, out = (tensor.to(DEVICE) for tensor in wp.operands(rows=256, n=160))
    a.fill_(1)
    weights.fill_(1)
    offsets = torch.tensor((0, 3, 8, 13, 16), device=DEVICE)
    args = (a, weights, offsets, out)
    bound = wp.plain_view.bind(args)
    assert not bound.config_spec.tcgen05.search_enabled
    bound.set_config(bound.config_spec.default_config())
    compiled = bound._run
    assert compiled is not None
    expected = torch.full_like(out, -11)
    expected[:16] = a.shape[1]
    for first, mode in (
        (a, Forward()),
        (a.as_subclass(Subclass), contextlib.nullcontext()),
    ):
        with mode:
            for launch in (compiled, bound):
                out.fill_(-11)
                launch(first, weights, offsets, out)
                torch.testing.assert_close(out, expected, atol=0, rtol=0)


# 2 operands: the worklist's plan asks each for its own layout.
@pytest.mark.parametrize("padded", ["weight", "activations"])
def test_subscript_by_a_tiles_index_needs_the_worklists_layouts_too(
    padded: str,
) -> None:
    """The admission table below declines ``wp.plain_view`` on weights and on
    activations whose rows are padded (136 elements for 128: a multiple of
    16 bytes, so every other condition of a view holds).  The same view with
    the activations' depth or the output's columns subscripted by the tile's
    index is declined with it: no candidate, with the default config and the
    seeds of a kernel whose index is no view."""
    require_cute_codegen()
    a, weight, offsets, out = wp.operands(n=N)
    if padded == "weight":
        weight = torch.empty((4, N, weight.size(2) + 8), dtype=weight.dtype)
        weight = weight[:, :, : a.size(1)]
        assert weight.stride(1) * weight.element_size() % 16 == 0
    else:
        a = torch.empty((a.size(0), a.size(1) + 8), dtype=a.dtype)[:, :-8]
    with cute_epilogue.gb300_render_target():
        other = _rows_of._bind_isolated((a, weight, offsets, out, "backwards"))
        spelled = [
            _rows_of._bind_isolated((a, weight, offsets, out, form))
            for form in ("depth by index", "columns by index")
        ]
    reference = other.config_spec
    for bound in spelled:
        spec = bound.config_spec
        assert not spec.tcgen05.search_enabled
        assert spec.default_config().config == reference.default_config().config
        assert [seed.config for seed in spec.compiler_seed_configs] == [
            seed.config for seed in reference.compiler_seed_configs
        ]


def _off_boundary(*shape: int) -> torch.Tensor:
    """A BF16 tensor whose first element is two bytes past a 16-byte
    boundary."""
    count = math.prod(shape)
    raw = torch.empty(count + 16, dtype=torch.bfloat16)
    start = (-raw.data_ptr() % 16) // 2 + 1
    tensor = raw[start : start + count].view(*shape)
    assert tensor.data_ptr() % 16 == 2
    return tensor


# (the row indices' type, the layout's) of the pairs a worklist's schedule
# does not read its layout in.  A kernel has 64-bit row indices by its
# ``index_dtype`` (or when input sizes or strides require them), and
# unsigned ones by its ``index_dtype``.
_UNREAD_INDEX_TYPES = {
    "64-bit rows over int32 offsets": (torch.int64, torch.int32),
    "unsigned rows over int32 offsets": (torch.uint32, torch.int32),
    "unsigned rows over int64 offsets": (torch.uint32, torch.int64),
    "unsigned 64-bit rows over int64 offsets": (torch.uint64, torch.int64),
}
# The pairs it reads beside 32-bit rows over int64 offsets, the pair of every
# other bind here: rows of the layout's own type.
_READ_INDEX_TYPES = {
    "32-bit rows over int32 offsets": (torch.int32, torch.int32),
    "64-bit rows over int64 offsets": (torch.int64, torch.int64),
}


def _most_groups(store_bytes: int = 2) -> int:
    """The most groups that the gate's bound of a plain worklist's default
    config admits, for BF16 operands and a store of ``store_bytes`` an
    element (BF16, or float32) on the device model of the caller's
    ``_model``."""
    capacity = target_facts.per_cta_smem_capacity_bytes(torch.device("cuda"))
    footprint = cute_mma._plain_worklist_default_smem_bytes
    return max(
        groups
        for groups in range(1, 1 << 14)
        if footprint(groups, 2, store_bytes) <= capacity
    )


@pytest.mark.parametrize("model", MODELS)
def test_default_of_a_view_holds_its_rings_through_5856_groups(model: str) -> None:
    """The bound the gate asks, in numbers: the three stages the default
    falls back to, on two CTAs of 128 columns, 256 rows of the group and 64
    of K, beside the layout of the groups.  With a 16-bit store 5,856
    groups take 232,420 of the 232,448 bytes a CTA of either model may
    request, and the bound of 5,857 ends 4 bytes past them; with a 32-bit
    store 5,037 take 232,436, and 5,038 are 4 bytes too many.

    Those are the gate's cutoffs, not the planner's.  The bound is priced
    on the widest tile of a seed family; the default's own takes 224 rows
    of the group, 6,144 bytes less on three stages, and holds them through
    6,164 groups (5,344 with a 32-bit store).  One group past the cutoff
    the default of the stored order's kernel is the pair on three stages
    and compiles: the gate declines a kernel there whose default would
    compile, and it keeps its generic lowering
    (``test_declined_bind_is_offered_nothing_of_the_view``)."""
    require_cute_codegen()
    footprint = cute_mma._plain_worklist_default_smem_bytes
    own = functools.partial(
        cute_mma.tcgen05_grouped_worklist_smem_bytes,
        device_split_sizes=True,
        sched_stage_count=1,
        bm=256,
        bn=224,
        bk=64,
        dtype_bytes=2,
        ab_stages=3,
        acc_stages=2,
        c_stages=2,
        cluster_m=2,
    )
    with _model(model):
        capacity = target_facts.per_cta_smem_capacity_bytes(torch.device("cuda"))
        assert _most_groups() == 5856
        assert _most_groups(4) == 5037
        stored = wp.plain._bind_isolated(
            wp.operands(experts=5857, rows=256, n=128, k=64)
        )
        default = stored.config_spec.default_config()
        assert default["block_sizes"] == list(cute_mma._WORKLIST_SEED_CARRIER_TILE)
        assert default["tcgen05_ab_stages"] == 3
        assert "tcgen05" in stored.to_code(default)
    assert capacity == 232448
    assert footprint(5856, 2, 2) == capacity - 28
    assert footprint(5037, 2, 4) == capacity - 12
    assert footprint(5857, 2, 2) == footprint(5038, 2, 4) == capacity + 4
    assert footprint(5857, 2, 2) - own(group_count=5857, output_dtype_bytes=2) == 6144
    assert own(group_count=6164, output_dtype_bytes=2) == capacity - 12
    assert own(group_count=5344, output_dtype_bytes=4) == capacity - 28
    assert own(group_count=6165, output_dtype_bytes=2) == capacity + 20
    assert own(group_count=5345, output_dtype_bytes=4) == capacity + 4


def _disqualified(fact: str):
    """(the view kernel, the same kernel on rows that are no view) bound on
    operands with ``fact``, for the device model of the caller's ``_model``."""
    a, weight, offsets, out = wp.operands(n=N)
    rows, depth = a.shape
    bf16 = a.dtype
    view, other = wp.plain_view, _rows_of
    if fact in ("statement beside", "vector the kernel does not read, out of reach"):
        kept = torch.empty([N], dtype=torch.int32)
        forms = ("tile printed", "printed, no view")
        if fact != "statement beside":
            # Elements 2**23 apart: the last lies 511 * 2**23 elements from
            # the first, past what 32-bit row indices reach.
            kept, forms = apart(kept, 1 << 23), ("alone", "no view")
        return tuple(
            _rows_beside._bind_isolated((a, weight, offsets, out, kept, form))
            for form in forms
        )
    formed_on_the_host = {
        "output selected on the host": "selected",
        "view of a selected output": "viewed",
        "output restrided on the host": "restrided",
    }
    if fact in formed_on_the_host:
        form = formed_on_the_host[fact]
        return tuple(
            _rows_into_own._bind_isolated((a, weight, offsets, 1, form, order))
            for order in ("paired", "backwards")
        )
    if fact in ("column tile registered first", "column tile's range below 128"):
        kernel = _columns_first if fact.endswith("first") else _narrow_columns
        return tuple(
            kernel._bind_isolated((a, weight, offsets, out, order))
            for order in ("paired", "backwards")
        )
    if fact in ("accumulator that starts at one", "FP8 operands"):
        start_at = "one"
        if fact == "FP8 operands":
            start_at = "operands' type"
            a, weight, out = (
                torch.empty(tensor.shape, dtype=torch.float8_e4m3fn)
                for tensor in (a, weight, out)
            )
        return tuple(
            _rows_onto._bind_isolated((a, weight, offsets, out, start_at, order))
            for order in ("paired", "backwards")
        )
    if fact == "output off a boundary":
        out = _off_boundary(rows, N)
    elif fact == "output without a unit-stride axis":
        out = torch.empty((rows, N * 8), dtype=bf16)[:, ::8]
    elif fact == "output stored along M":
        out = torch.empty((N, rows), dtype=bf16).T
    elif fact == "output rows out of reach":
        out = apart(out, 1 << 25, 1)
    elif fact == "output rows that overlap":
        out = torch.empty((1, N), dtype=bf16).expand(rows, N)
    elif fact == "weights off a boundary":
        weight = _off_boundary(*weight.shape)
    elif fact == "weights with padded rows":
        weight = torch.empty((4, N, depth + 8), dtype=bf16)[:, :, :depth]
    elif fact == "weights with padded groups":
        weight = torch.empty_strided(
            (4, N, depth), (N * depth + 8, depth, 1), dtype=bf16
        )
    elif fact == "one group that is not compact":
        weight = torch.empty_strided(
            (1, N, depth), (N * depth + 8, depth, 1), dtype=bf16
        )
        offsets = torch.empty([2], dtype=torch.int64)
    elif fact == "activations off a boundary":
        a = _off_boundary(rows, depth)
    elif fact == "activations with padded rows":
        a = torch.empty((rows, depth + 8), dtype=bf16)[:, :depth]
    elif fact == "columns in no whole 32-column stores":
        a, weight, offsets, out = wp.operands(n=48)
    elif fact == "depth of no whole K tile":
        a, weight, offsets, out = wp.operands(n=N, k=96)
    elif fact == "activations deeper than the weights":
        a = torch.empty((rows, 2 * depth), dtype=bf16)
    elif fact == "weights deeper than the activations":
        weight = torch.empty((4, N, 2 * depth), dtype=bf16)
    elif fact == "fewer columns than a worklist's tile":
        a, weight, offsets, out = wp.operands(n=64)
    elif fact == "columns in no whole tiles of 128":
        a, weight, offsets, out = wp.operands(n=160)
    elif fact == "rows in no whole tiles of 256":
        a, weight, offsets, out = wp.operands(rows=384, n=N)
    elif fact == "one group past the gate's cutoff":
        a, weight, offsets, out = wp.operands(
            experts=_most_groups() + 1, rows=256, n=128, k=64
        )
    elif fact == "one group past the cutoff of a float32 store":
        a, weight, offsets, out = wp.operands(
            experts=_most_groups(4) + 1, rows=256, n=128, k=64
        )
        out = torch.empty(out.shape, dtype=torch.float32)
    elif fact == "store of another type":
        out = torch.empty(out.shape, dtype=torch.float16)
    else:
        index, layout = _UNREAD_INDEX_TYPES[fact]
        offsets = torch.empty(offsets.shape, dtype=layout)
        settings = _SETTINGS | {"index_dtype": index}
        view = helion.kernel(wp.plain_view.fn, **settings)
        other = helion.kernel(_rows_of.fn, **settings)
    return (
        view._bind_isolated((a, weight, offsets, out)),
        other._bind_isolated((a, weight, offsets, out, "backwards")),
    )


# 34 facts for which a bind is declined.  For 32 the planner's refusals, the
# launch, the generic lowering of the statement or the worklist heuristic
# make a worklist over the view wrong, impossible or no default config: one
# for a statement beside the worklist; two for a tensor that is not proven
# within the reach of the row indices, where a bind is offered nothing that
# is added (the output with rows 2**25 elements apart, whose launches the
# launcher refuses, and a vector that the kernel does not read); seven for
# the destination (a base off a boundary, a selection on the host whose
# alignment no proof knows, a view of one, a restride on the host, which no
# proof follows, no unit-stride axis, rows one element apart, rows that
# overlap); four for the weights' layout (a base off a boundary, padded
# rows, padded groups, one group whose stride no
# contiguity test of torch reads); two for the activations' layout (a base
# off a boundary, padded rows); seven for the entries of the worklist's
# static checks that no config decides (weights' columns in no whole
# 32-column stores; a depth that is a whole K tile of no block a worklist
# takes; operands of two depths, the activations the deeper ones and the
# weights; FP8 operands; a store of neither the operands' type nor float32;
# an accumulator that starts at one); five for a bind the worklist
# heuristic gives no worklist that compiles (the column tile's size
# registered before the row tile's, which the heuristic reads by position; a
# registered range that ends below the seeds' 128 columns; fewer columns
# than those 128; columns, and rows, in no whole tiles of the seeds' 256 by
# 128); and four for the row indices (the pairs of
# ``_UNREAD_INDEX_TYPES``).  The other two are one group past the cutoff of
# the gate's bound on the default's footprint, beside a BF16 and beside a
# float32 store: the bound is priced on the widest tile of a seed family,
# so the default of such a bind would compile for some hundreds of groups
# more, and the kernel keeps its generic lowering.  2 device models: what a
# bind is offered differs between them (SM counts, capabilities), and every
# cell has to hold on both.
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize(
    "fact",
    [
        "statement beside",
        "vector the kernel does not read, out of reach",
        "output rows out of reach",
        "output off a boundary",
        "output selected on the host",
        "view of a selected output",
        "output restrided on the host",
        "output without a unit-stride axis",
        "output stored along M",
        "output rows that overlap",
        "weights off a boundary",
        "weights with padded rows",
        "weights with padded groups",
        "one group that is not compact",
        "activations off a boundary",
        "activations with padded rows",
        "columns in no whole 32-column stores",
        "depth of no whole K tile",
        "activations deeper than the weights",
        "weights deeper than the activations",
        "FP8 operands",
        "store of another type",
        "accumulator that starts at one",
        "column tile registered first",
        "column tile's range below 128",
        "fewer columns than a worklist's tile",
        "columns in no whole tiles of 128",
        "rows in no whole tiles of 256",
        "one group past the gate's cutoff",
        "one group past the cutoff of a float32 store",
        *_UNREAD_INDEX_TYPES,
    ],
)
def test_declined_bind_is_offered_nothing_of_the_view(fact: str, model: str) -> None:
    """Every admission a view brings, against every fact a bind is declined
    for, on both device models.  A kernel that names its rows
    keeps, on a bind with one of the facts, what the same kernel has on rows
    that are no view: it is no candidate of the tcgen05 search, its config
    keys and the structure of its search space are that kernel's (no
    fragment of the search is offered), its default config and its ordered
    seeds are that kernel's (no seed family), its default renders the
    generic lowering, and each explicit config of a worklist over a view
    (N,M and M,N, with per-group and with immutable descriptors) is refused
    by the name of a tcgen05 key."""
    require_cute_codegen()
    with _model(model):
        view, other = _disqualified(fact)
        spec, reference = view.config_spec, other.config_spec
        assert not spec.tcgen05.search_enabled
        assert not reference.tcgen05.search_enabled
        assert spec.supported_config_keys() == reference.supported_config_keys()
        assert (
            spec.structural_fingerprint_hash()
            == reference.structural_fingerprint_hash()
        )
        default = spec.default_config()
        assert default.config == reference.default_config().config
        assert [seed.config for seed in spec.compiler_seed_configs] == [
            seed.config for seed in reference.compiler_seed_configs
        ]
        assert "tcgen05" not in view.to_code(default)
        for orientation in ORIENTATIONS:
            for immutable in (False, True):
                config = wp.worklist_config(
                    orientation, tcgen05_grouped_full_allocation_a=immutable
                )
                with pytest.raises(exc.InvalidConfig, match="tcgen05"):
                    view.to_code(config)


def _admitted(cell: str):
    """The view kernel bound on operands with ``cell``, which rules no
    worklist out, for the device model of the caller's ``_model``."""
    a, weight, offsets, out = wp.operands(n=N)
    rows, depth = a.shape
    kernel = wp.plain_view
    if cell == "own output":
        return wp.plain_fresh_view._bind_isolated((a, weight, offsets))
    if cell == "vector the kernel does not read":
        kept = torch.empty([N], dtype=torch.int32)
        return _rows_beside._bind_isolated((a, weight, offsets, out, kept, "alone"))
    if cell == "a K tile of 128 in reach":
        operands = wp.operands(experts=4096, rows=256, n=128, k=256)
        return _k_to_128._bind_isolated(operands)
    if cell == "padded output":
        out = torch.empty((rows, N + 8), dtype=out.dtype)[:, :N]
    elif cell == "one group":
        weight = torch.empty((1, N, depth), dtype=weight.dtype)
        offsets = torch.empty([2], dtype=torch.int64)
    elif cell == "float32 output":
        out = torch.empty(out.shape, dtype=torch.float32)
    elif cell == "FP16 operands":
        a, weight, out = (
            torch.empty(tensor.shape, dtype=torch.float16)
            for tensor in (a, weight, out)
        )
    elif cell == "as many groups as the gate's cutoff":
        a, weight, offsets, out = wp.operands(
            experts=_most_groups(), rows=256, n=128, k=64
        )
    elif cell == "as many groups as the cutoff of a float32 store":
        a, weight, offsets, out = wp.operands(
            experts=_most_groups(4), rows=256, n=128, k=64
        )
        out = torch.empty(out.shape, dtype=torch.float32)
    else:
        index, layout = _READ_INDEX_TYPES[cell]
        offsets = torch.empty(offsets.shape, dtype=layout)
        kernel = helion.kernel(wp.plain_view.fn, **(_SETTINGS | {"index_dtype": index}))
    return kernel._bind_isolated((a, weight, offsets, out))


# 11 cells, one per fact of the table above that has an admitted neighbour:
# one for a tensor within the reach of the row indices, three for the
# destination and the weights' layout, two for the types of the operands and
# of the store, two for the groups (the store's type is a term of the
# footprint), one for the K tile the footprint is priced on (a kernel whose
# K tile reaches 128), two for the row indices.  2 device models, as above.
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize(
    "cell",
    [
        "vector the kernel does not read",
        "padded output",
        "own output",
        "one group",
        "float32 output",
        "FP16 operands",
        "as many groups as the gate's cutoff",
        "as many groups as the cutoff of a float32 store",
        "a K tile of 128 in reach",
        *_READ_INDEX_TYPES,
    ],
)
def test_view_is_offered_where_its_worklist_runs(cell: str, model: str) -> None:
    """The cells of the table above that are admitted, each with its reason.
    A vector that the kernel takes and does not read, its elements side by
    side: every tensor of the bind is proven within the reach of its row
    indices.  A caller's output whose rows are padded: its columns are the
    unit-stride axis and its rows a 16-byte multiple apart, which is all the
    destination's descriptor asks.  An output of the kernel's own: a fresh
    allocation.  One group: compact by its only group.  A float32 output:
    the accumulator's own type, which a worklist stores as it stores the
    operands' type.  FP16 operands: the other type a worklist takes.  As
    many groups as the gate's bound of the default config admits, with a
    BF16 and with a float32 store: the default compiles (one group more is
    a row of the table above).  A K tile of 128 within the kernel's reach,
    at 4,096 groups and a depth of twice the columns: the bind has seeds on
    that tile, whose three stages would not fit beside the layout, and its
    default is the pair on 64 of K all the same.  Row indices of the
    layout's own type, 32-bit or 64-bit: the worklist's rewrite of the row
    statements holds (every other cell has 32-bit rows over int64 offsets,
    the third pair it reads).  Each is the candidate the stored order's
    kernel is, and its default config is a worklist over the view on the
    block sizes every worklist seed carries, with the 64 of K that the
    gate's bound prices, which compiles.

    With the table above: the tcgen05 search of a kernel that names its
    rows is enabled exactly where a worklist over the view is its default
    config.  (That is with the compiler's heuristics; without them see
    ``test_view_without_the_heuristics_is_the_candidate_its_stored_order_is``.)"""
    require_cute_codegen()
    with _model(model):
        bound = _admitted(cell)
        spec = bound.config_spec
        assert spec.tcgen05.search_enabled
        assert spec.tcgen05.grouped_device_worklist_supported
        default = spec.default_config()
        assert default["tcgen05_grouped_mode"] == "worklist_nm"
        assert default["block_sizes"] == list(cute_mma._WORKLIST_SEED_CARRIER_TILE)
        assert (cell == "a K tile of 128 in reach") == any(
            seed["block_sizes"][2] == 128 for seed in spec.compiler_seed_configs
        )
        code = bound.to_code(default)
        assert "tma_row_modes" in code
        # Without the view's worklist the kernel has the generic lowering,
        # which reads each entry of the layout in its own type: the worklist
        # names the type of the bind's layout, and its launch on another is
        # refused (``cute_mma._worklist_names_layout_type``).
        (plan,) = (plan for plan in _plans(code) if "layout_idx" in plan)
        assert plan["device_layout_dtype"] in ("torch.int32", "torch.int64")


def test_view_on_a_target_the_heuristic_does_not_seed_keeps_its_lowering() -> None:
    """The worklist heuristic seeds the two Blackwell datacenter
    capabilities.  On another target whose DSL has the tcgen05 atom
    (capability (11, 0) here, with the atom stood in) the heuristic lists no
    worklist, so the view is no candidate: its kernel keeps the search, the
    default and the lowering it has without the view, where the gate left it
    a candidate on a 128-row tile of the generic lowering."""
    require_cute_codegen()
    with cpu_render_target(
        target_facts.GB300,
        mma_support=default_cute_mma_support(),
        capability=(11, 0),
    ):
        bound = wp.plain_view._bind_isolated(wp.operands(n=N))
        spec = bound.config_spec
        assert not spec.tcgen05.search_enabled
        default = spec.default_config()
        assert "tcgen05_grouped_mode" not in default.config
        assert default.block_sizes == [16, 16, 16]
        code = bound.to_code(default)
    assert "tma_row_modes" not in code and "tcgen05" not in code


# The device of a tensor without storage, which stands for one on a second
# device (``_a_second_device``).
_NO_STORAGE = torch.device("meta")


@contextlib.contextmanager
def _a_second_device(placed: list[tuple[int, ...]] | None = None):
    """Inside a CPU model, which puts every tensor of a bind on the device
    it models: a tensor without storage (device ``meta``) is one on a second
    device of the model's kind, ``cuda:1``, and so is an argument of one of
    the shapes in ``placed`` while that list holds it. The second form
    leaves the call's tensors, and with them the kernel's key, what they
    are for a call on one device: a key holds no device index."""

    normalize = CuteBackend.normalize_input_fake_tensor

    def home(backend: CuteBackend, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.device.type != "meta" and tuple(tensor.shape) not in (placed or ()):
            return normalize(backend, tensor)
        assert isinstance(tensor, FakeTensor)
        with torch._C._DisableTorchDispatch():
            meta = torch.empty_strided(
                tensor.shape, tensor.stride(), dtype=tensor.dtype, device=_NO_STORAGE
            )
        return FakeTensor(tensor.fake_mode, meta, torch.device("cuda:1"))

    with patch.object(CuteBackend, "normalize_input_fake_tensor", home):
        yield


def _assert_no_view_candidate(bound: Any) -> None:
    spec = bound.config_spec
    assert not spec.tcgen05.search_enabled
    assert spec.default_config().get("tcgen05_grouped_mode") is None
    assert spec.default_config().block_sizes == [16, 16, 16]


def test_view_with_a_tensor_on_another_device_keeps_what_it_had() -> None:
    """A conservative exclusion made when a bind is created: a view that
    stores no program, with a tensor on another device than the rest, is no
    candidate and keeps its generic lowering. The launch of a device
    worklist refuses such a tensor where it is given it (the output); a
    vector that the kernel does not read is not given to the launch, and
    its bind is excluded too. An output that the host code allocates on
    the device of an argument is on the one device.

    A program uses the stored order's worklist rule: with its
    output on another device it is the candidate that the stored order's
    program is, with that kernel's default config.

    The gate adds no fact to a kernel's key: a view's bind has the key
    facts of the stored order's kernel, which is no view."""
    require_cute_codegen()
    a, weight, offsets, out = wp.operands(n=N)
    elsewhere = torch.empty_like(out, device=_NO_STORAGE)
    kept = torch.empty([N], dtype=torch.int32)
    with cute_epilogue.gb300_render_target(), _a_second_device():
        bound = wp.plain_view._bind_isolated((a, weight, offsets, out))
        assert bound.config_spec.tcgen05.search_enabled
        assert bound.config_spec.tcgen05.grouped_operand_row_view
        stored = wp.plain._bind_isolated((a, weight, offsets, out))
        assert stored.config_spec.tcgen05.search_enabled
        assert not stored.config_spec.tcgen05.grouped_operand_row_view
        assert set(bound.env.runtime_input_specializations) == set(
            stored.env.runtime_input_specializations
        )
        _assert_no_view_candidate(
            wp.plain_view._bind_isolated((a, weight, offsets, elsewhere))
        )
        beside = [
            _rows_beside._bind_isolated((a, weight, offsets, out, vector, "alone"))
            for vector in (kept, kept.to("meta"))
        ]
        assert beside[0].config_spec.tcgen05.search_enabled
        _assert_no_view_candidate(beside[1])
        fresh = wp.plain_fresh_view._bind_isolated((a, weight, offsets))
        assert fresh.config_spec.tcgen05.search_enabled
        narrow = wp.operands(n=256, k=64, width=128)
        far = (*narrow[:3], narrow[3].to("meta"), "swiglu")
        programs = [
            kernel._bind_isolated(operands).config_spec
            for operands in ((*narrow, "swiglu"), far)
            for kernel in (wp.gated_view, wp.gated)
        ]
        for spec in programs:
            assert spec.tcgen05.search_enabled
            assert spec.tcgen05.grouped_worklist_program
        defaults = [spec.default_config().config for spec in programs]
        assert defaults[0] == defaults[1] == defaults[2] == defaults[3]


# The two orders of a call with the output on a second device and a call
# with every tensor on one.
@pytest.mark.parametrize("first", ["one device", "two devices"])
def test_view_bind_serves_the_calls_of_its_key_on_either_device(first: str) -> None:
    """The exclusion of a bind with a tensor on another device is that of
    the call that creates the bind. A kernel's key holds no tensor's device
    index, so the kernel object serves a later call that differs in a
    device alone with the bind it has, in both orders (ordinary ``bind``
    calls of one kernel object; the output is put on the second device by
    the model's input step, which leaves the call's tensors and its key as
    they are):

    - created on one device, the bind is the view's worklist, and the call
      with the output on another device gets it (its launch would be
      refused);
    - created with the output on another device, a plain view's bind keeps
      the generic lowering, and the call on one device gets that bind and
      not the worklist.

    A program is not excluded, so its bind is the stored order's candidate
    in both orders."""
    require_cute_codegen()
    plain = wp.operands(n=N)
    narrow = (*wp.operands(n=256, k=64, width=128), "swiglu")
    order = ("one device", "two devices")
    if first == "two devices":
        order = order[::-1]
    for kernel, operands, excluded in (
        (wp.plain_view, plain, True),
        (wp.gated_view, narrow, False),
    ):
        fresh = helion.kernel(kernel.fn, **_SETTINGS)
        output = tuple(operands[3].shape)
        placed: list[tuple[int, ...]] = []
        binds = []
        with cute_epilogue.gb300_render_target(), _a_second_device(placed):
            for call in order:
                placed[:] = [output] if call == "two devices" else []
                binds.append(fresh.bind(operands))
            assert binds[0] is binds[1]
            devices = {str(tensor.device) for tensor in binds[0].env.input_sources}
            assert devices == (
                {"cuda:0"} if first == "one device" else {"cuda:0", "cuda:1"}
            )
            candidate = binds[0].config_spec.tcgen05.search_enabled
            assert candidate is (first == "one device" or not excluded)


def test_view_of_more_clusters_than_a_launch_counts() -> None:
    """The launch of a device worklist refuses a grid of more clusters than
    an Int32 counts, whatever the offsets. A plain view's bind is held to
    that count at the tile of the most clusters, 8 rows by 128 columns: a
    conservative exclusion made when the bind is created (a larger tile of
    such a bind, its default's among them, can be within the count). 4,096
    groups of ``1 << 22`` rows by 256 columns are ``2**32`` clusters
    there: the bind is no candidate and keeps its generic lowering. A
    quarter of the groups is ``2**30`` clusters, and that bind is the
    view's.

    A view whose worklist runs a program uses the stored order's native
    cluster rule: at those sizes its kernel is the
    candidate that the program of the stored order is, with that kernel's
    default config and seeds."""
    require_cute_codegen()
    with cute_epilogue.gb300_render_target():
        wide = wp.operands(experts=4096, rows=1 << 22, n=256, k=64)
        bound = wp.plain_view._bind_isolated(wide)
        assert not bound.config_spec.tcgen05.search_enabled
        assert bound.config_spec.default_config().get("tcgen05_grouped_mode") is None
        quarter = wp.operands(experts=1024, rows=1 << 22, n=256, k=64)
        bound = wp.plain_view._bind_isolated(quarter)
        assert bound.config_spec.tcgen05.search_enabled
        wide = wp.operands(experts=4096, rows=1 << 22, n=256, k=64, width=128)
        view, stored = (
            kernel._bind_isolated((*wide, "swiglu")).config_spec
            for kernel in (wp.gated_view, wp.gated)
        )
        for spec in (view, stored):
            assert spec.tcgen05.search_enabled
            assert spec.tcgen05.grouped_worklist_program
        default = view.default_config().config
        assert default == stored.default_config().config
        assert default["tcgen05_grouped_mode"] == "worklist_nm"
        assert [seed.config for seed in view.compiler_seed_configs] == [
            seed.config for seed in stored.compiler_seed_configs
        ]


def test_view_takes_no_bounded_output_shift() -> None:
    """A kernel that reads its weights through a view had no worklist to
    shift (it had the generic lowering), so a config that names the bounded
    output shift is refused for it where the kernel of the stored order
    renders the shift (KNOWN_GAPS.md, ``grouped-d-shift-store-below-output``).
    Normalization refuses it by the view's name, a sample that carries it
    is repaired to the worklist without it, the search has no coordinate
    for it, and the prefix-adaptive recipes, which carry the shift, are not
    offered: the proof of the shift itself holds of the view's bind as of
    the stored order's, and its other readers keep it."""
    require_cute_codegen()
    config = wp.worklist_config(
        "nm", tcgen05_grouped_full_allocation_a=True, tcgen05_grouped_d_shift=True
    )
    with cute_epilogue.gb300_render_target():
        view = wp.plain_fresh_view._bind_isolated(wp.operands(n=N)[:3])
        spec = view.config_spec
        state = spec.tcgen05
        assert state.grouped_operand_row_view
        assert state.grouped_d_shift_supported
        assert not state.grouped_d_shift_search_enabled
        with pytest.raises(exc.InvalidConfig, match="through a view of their rows"):
            spec.normalized_config(config)
        with pytest.raises(exc.InvalidConfig, match="through a view of their rows"):
            view.to_code(config)
        repaired = dict(config.config)
        repair.fix_search_config(state, repaired)
        assert "tcgen05_grouped_d_shift" not in repaired
        assert not any(
            seed.get("tcgen05_grouped_d_shift") for seed in spec.compiler_seed_configs
        )
        analysis = cute_mma.analyze_tcgen05_grouped_worklist(
            view.env, view.host_function.device_ir, spec.matmul_facts[0]
        )
        assert analysis is not None and analysis.operand_row_view
        assert analysis.d_shift_supported
        assert not grouped_prefix_adaptive_n_analysis_eligible(
            analysis, matmul_operands_tma_provable=True
        )
        plain = wp.plain_fresh._bind_isolated(wp.operands(n=N)[:3])
        code = plain.to_code(plain.config_spec.normalized_config(config))
    (plan,) = (plan for plan in _plans(code) if "layout_idx" in plan)
    assert plan["bounded_output_shift"] is True


@pytest.mark.parametrize("model", MODELS)
def test_program_over_a_view_is_the_stored_orders_program_at_any_groups(
    model: str,
) -> None:
    """The native worklist admission and its promoted default agree for
    the row view and the stored order on the same operands.  At 8,192 groups (256 rows and
    columns, 64 of K) ``gated_view`` and ``gated`` are candidates with one
    default config and one seed list.  That default, the N,M pair on the one
    stage its tile holds beside the layout of the groups, renders the
    program of either kernel, the view's through its row modes, and the
    scalar lowering at 16×16 exchanges the panels of each.  At 12,288 groups, whose
    layout leaves no tile a stage, the planner declines the program of the
    stored order, and the view's with it: the two binds are one again."""
    require_cute_codegen()
    operands = wp.operands(experts=8192, rows=256, n=256, k=64, width=128)
    with _model(model):
        view = wp.gated_view._bind_isolated((*operands, "swiglu"))
        stored = wp.gated._bind_isolated((*operands, "swiglu"))
        spec, reference = view.config_spec, stored.config_spec
        assert spec.tcgen05.search_enabled and reference.tcgen05.search_enabled
        assert spec.tcgen05.grouped_worklist_program
        default = spec.default_config()
        assert default.config == reference.default_config().config
        seeds = spec.compiler_seed_configs
        assert [seed.config for seed in seeds] == [
            seed.config for seed in reference.compiler_seed_configs
        ]
        assert default["block_sizes"] == [256, 128, 64]
        assert default["tcgen05_ab_stages"] == 1
        for bound in (view, stored):
            code = bound.to_code(default)
            assert wp.WORKLIST_PROGRAM in code
            assert ("tma_row_modes" in code) == (bound is view)
            ordinary = bound.to_code(helion.Config(block_sizes=[16, 16, 16]))
            assert "split_smem" in ordinary and wp.WORKLIST_PROGRAM not in ordinary
        many = wp.operands(experts=12288, rows=256, n=256, k=64, width=128)
        far, far_reference = (
            kernel._bind_isolated((*many, "swiglu")).config_spec
            for kernel in (wp.gated_view, wp.gated)
        )
        for declined in (far, far_reference):
            assert not declined.tcgen05.grouped_worklist_program
            decline = declined.tcgen05.epilogue_decline
            assert decline is not None and decline.code == "E-LIMIT"
            assert (
                "in tiles without a seed: the N,M orientation has no seed where one "
                "operand stage of a tile and the layout of 12288 groups pass the "
                "shared memory of a CTA, and the M,N orientation has no seed where "
                "two operand stages of a tile and the layout of 12288 groups pass"
            ) in decline.message
        assert far.default_config().config == far_reference.default_config().config
        assert [seed.config for seed in far.compiler_seed_configs] == [
            seed.config for seed in far_reference.compiler_seed_configs
        ]


# 5 spellings of the weights' rows: a view; the stored order through an
# index tensor, in two forms; and the two operands that were worklists on
# origin/main (the tile's index in the load's own subscript, and the tile).
@pytest.mark.parametrize(
    "form", ["paired", "stored order", "tile's index", "index in the loop", "tile"]
)
def test_kernel_that_names_its_rows_reads_its_layout_as_its_row_loop_did(
    form: str,
) -> None:
    """A group's rows are ``start + tile.index`` where ``tile.index < size``,
    and torch computes both in the type of the indices: over the int64
    offsets ``[0, 2**32 + 1]`` of one group, 32-bit indices name row 0 alone
    (the size narrows to 1).  A kernel that names its weights' rows by an
    index ran that loop under every config on origin/main; the table its
    worklist fills holds the rows the loop names, in both orientations (the
    prologue's ``row_dtype``), as the table does that the worklist of the
    tile fills, and of its index in the load's own subscript."""
    require_cute_codegen()
    a, weight, offsets, out = wp.operands(experts=1, n=N)
    layout = torch.tensor([0, 2**32 + 1])
    index = torch.arange(a.size(0), dtype=torch.int32)
    start = layout[0]
    size = layout[1] - start
    assert (start + index)[index < size].tolist() == [0]
    with cute_epilogue.gb300_render_target():
        if form == "tile":
            bound = wp.plain._bind_isolated((a, weight, offsets, out))
        else:
            bound = _rows_of._bind_isolated((a, weight, offsets, out, form))
        for orientation in ORIENTATIONS:
            code = bound.to_code(wp.worklist_config(orientation))
            table = device_layout_table(
                code, "offsets", layout, orientation=orientation
            )
            assert table == [(0, 1)]


# 3 entries: the three with which a bind of the stored order reaches the
# planner (operands of two depths are no candidate in either order).
@pytest.mark.parametrize(
    ("fact", "entry"),
    [
        ("columns", "n_multiple_32"),
        ("depth", "k_multiple_block_k"),
        ("type", "f16_or_bf16_operands"),
    ],
)
def test_planner_refuses_every_worklist_on_operands_the_gate_declines(
    fact: str, entry: str
) -> None:
    """The entries of the planner's static checks that no config decides
    fail on operands the view's gate declines.  The stored order's kernel is
    a candidate on such operands, as it is on origin/main (without a
    worklist among its seeds), and the planner refuses its worklists by the
    entry's name.  The kernel that names its rows was the generic lowering's
    alone on them: it is no candidate there (the table above), because the
    bind is one the worklist heuristic does not seed
    (``_worklist_bind_unseeded``)."""
    require_cute_codegen()
    with cute_epilogue.gb300_render_target():
        if fact == "type":
            a, weight, offsets, out = wp.operands(n=N)
            a, weight, out = (
                torch.empty(tensor.shape, dtype=torch.float8_e4m3fn)
                for tensor in (a, weight, out)
            )
            bound = _rows_onto._bind_isolated(
                (a, weight, offsets, out, "operands' type", "stored")
            )
        else:
            shape = {"n": 48} if fact == "columns" else {"n": N, "k": 96}
            bound = wp.plain._bind_isolated(wp.operands(**shape))
        assert bound.config_spec.tcgen05.search_enabled
        for orientation in ORIENTATIONS:
            with pytest.raises(exc.BackendUnsupported, match=f"failed checks: {entry}"):
                bound.to_code(wp.worklist_config(orientation))


def test_index_of_two_dimensions_is_refused_before_it_is_evaluated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fit evaluates an index with the whole axis in the place of the
    tile's index.  An index that passes through a tile of the axis by the
    axis (the index broadcast against itself) would be the axis squared in
    that evaluation: it is no view, and it is declined on the dimensions its
    nodes were traced with, before the evaluator is built.  The view of the
    paired rows is evaluated."""
    require_cute_codegen()
    built: list[int] = []

    class Counted(operand_row_view._IndexEvaluator):
        def __init__(self, block_ids: object, coords: tuple[torch.Tensor, ...]) -> None:
            built.append(coords[0].numel())
            super().__init__(block_ids, coords)  # type: ignore[arg-type]

    monkeypatch.setattr(operand_row_view, "_IndexEvaluator", Counted)
    with cute_epilogue.gb300_render_target():
        squared = _rows_of._bind_isolated((*wp.operands(n=N), "two dimensions"))
        assert built == []
        paired = _rows_of._bind_isolated((*wp.operands(n=N), "paired"))
    assert built == [N]
    assert not squared.config_spec.tcgen05.search_enabled
    assert paired.config_spec.tcgen05.search_enabled


def test_view_needs_stored_rows_sixteen_bytes_apart() -> None:
    """Every digit's stride is a whole number of stored rows, and the
    strides of a TensorMap are multiples of 16 bytes.  The rows of the
    transposed view of weights stored [E, K, N] are one element apart: the
    kernel that names its rows keeps the generic lowering on them, while
    the kernel of the stored order is a worklist on the same weights."""
    require_cute_codegen()
    a, weight, offsets, out = wp.operands(n=N)
    transposed = torch.empty((4, weight.size(2), N), dtype=weight.dtype).transpose(1, 2)
    assert transposed.shape == weight.shape and transposed.stride(1) == 1
    with cute_epilogue.gb300_render_target():
        view = wp.plain_view._bind_isolated((a, transposed, offsets, out))
        plain = wp.plain._bind_isolated((a, transposed, offsets, out))
        code = view.to_code(view.config_spec.default_config())
        with pytest.raises(exc.InvalidConfig, match="tcgen05"):
            view.to_code(wp.worklist_config("mn"))
    assert not view.config_spec.tcgen05.search_enabled
    assert plain.config_spec.tcgen05.search_enabled
    assert "tcgen05" not in code


@pytest.mark.parametrize("axis", ["columns", "rows"])
def test_tile_that_starts_elsewhere_keeps_the_generic_lowering(axis: str) -> None:
    """A view is read off the rows at a tile index counted from zero, and a
    grouped schedule numbers every axis of the root from zero.  A root
    whose column tile starts at 8 reads other rows than those, and one whose
    row tile starts at 1 leaves the first row of every group alone: neither
    is a grouped contraction (``test_cute_grouped_root_origin.py``), and
    each keeps the traversal its source spells, from the begin it names."""
    require_cute_codegen()
    with cute_epilogue.gb300_render_target():
        if axis == "columns":
            bound = _columns_from_eight._bind_isolated(wp.operands(n=N, width=N + 8))
        else:
            bound = _rows_from_one._bind_isolated(wp.operands(n=N))
        code = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )
        with pytest.raises(exc.InvalidConfig, match="tcgen05"):
            bound.to_code(wp.worklist_config("mn"))
    assert not bound.config_spec.tcgen05.search_enabled
    assert "tcgen05" not in code
    begin, offset = (
        ("begin_0 = 8", "tile_offset_1 = begin_0 + ")
        if axis == "columns"
        else ("begin_0 = 1", "tile_offset_0 = begin_0 + ")
    )
    assert begin in code and offset in code


def test_config_without_a_worklist_gathers_the_rows_it_names() -> None:
    """A kernel that names its rows is a candidate of the tcgen05 search.
    Under a config that asks for no worklist it keeps the generic lowering
    it always had: every thread computes the stored row of its column and
    loads the weight there.  As a candidate its kernel now has what the
    stored order's kernel has under the same config: the launch lines, and
    a row tile of at least 128 rows (a config that names fewer runs 128)."""
    require_cute_codegen()
    config = helion.Config(block_sizes=[128, 64, 64])
    small = helion.Config(block_sizes=[64, 64, 64])
    with cute_epilogue.gb300_render_target():
        view = _bound("plain_view").to_code(config, output_origin_lines=False)
        plain = _bound("plain").to_code(config, output_origin_lines=False)
        for name in ("plain_view", "plain"):
            raised = _bound(name).to_code(small, output_origin_lines=False)
            assert "_BLOCK_SIZE_0 = 128\n" in raised and "tcgen05" not in raised
    assert "tcgen05" not in view and "tcgen05" not in plain
    # ``n % 8`` of the column, and the weight at the row computed from it.
    assert "_cute_python_mod(cutlass.Int32(indices_1), cutlass.Int32(" in view
    row = r"cutlass\.Int32\(cutlass\.Int32\(v_\d+\)\) \* cutlass\.Int32\(weight\.layout\.stride\[1\]\)"
    assert re.search(row, view) and not re.search(row, plain)
    assert "cutlass.Int32(indices_1) * cutlass.Int32(weight.layout.stride[1])" in plain
    for line in (
        "cute.arch.griddepcontrol_wait()",
        "cute.arch.griddepcontrol_launch_dependents()",
        "._helion_cute_use_pdl = True",
    ):
        assert line in view and line in plain


@pytest.mark.parametrize("model", MODELS)
def test_view_without_the_heuristics_is_the_candidate_its_stored_order_is(
    model: str,
) -> None:
    """With ``disable_autotuner_heuristics`` no heuristic seeds anything,
    and a tcgen05 candidate has the plain default of the search surface, a
    tcgen05 tile on the generic lowering.  A kernel that names its rows is,
    on a bind the worklist heuristic would seed, the candidate the same
    kernel on the stored order is: it has that kernel's default config and
    no seeds, gathers its rows under that default, and a worklist config
    reads the view.  The setting is the one exception to "the search is
    enabled exactly where a worklist over the view is the default config":
    before it read a view, such a kernel had the generic lowering's own
    default under the setting."""
    require_cute_codegen()
    settings = _SETTINGS | {"disable_autotuner_heuristics": True}
    operands = wp.operands(n=N)
    with _model(model):
        view, plain, twin = (
            helion.kernel(kernel.fn, **settings)._bind_isolated((*operands, *form))
            for kernel, form in (
                (wp.plain_view, ()),
                (wp.plain, ()),
                (_rows_of, ("backwards",)),
            )
        )
        for bound in (view, plain):
            assert bound.config_spec.tcgen05.search_enabled
            assert not bound.config_spec.compiler_seed_configs
        assert not twin.config_spec.tcgen05.search_enabled
        default = view.config_spec.default_config()
        assert default.config == plain.config_spec.default_config().config
        assert "tcgen05_grouped_mode" not in default.config
        assert default.config != twin.config_spec.default_config().config
        gathered = view.to_code(default, output_origin_lines=False)
        codes = [
            bound.to_code(wp.worklist_config("nm"), output_origin_lines=False)
            for bound in (view, plain)
        ]
    assert "tcgen05" not in gathered
    assert "_cute_python_mod(cutlass.Int32(indices_" in gathered
    # (the weights are physical A in the N,M orientation)
    modes = [
        plan.get("lhs_tma_row_modes")
        for code in codes
        for plan in _plans(code)
        if plan["kind"] == "tcgen05_ab_tma"
    ]
    assert modes == [[[8, 1], [2, N // 2], [N // 16, 8]], None]


def test_view_is_evaluated_once_a_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fit walks every row of the axis; its answer stays on the index's
    node, so the analyses of a bind and of every config rendered after it
    ask once."""
    require_cute_codegen()
    calls: list[int] = []
    evaluate = operand_row_view._view_modes

    def counted(index: object, nodes: object, tile: int, rows: int) -> object:
        calls.append(rows)
        return evaluate(index, nodes, tile, rows)  # type: ignore[arg-type]

    monkeypatch.setattr(operand_row_view, "_view_modes", counted)
    with cute_epilogue.gb300_render_target():
        bound = wp.plain_view._bind_isolated(wp.operands(n=N))
        for orientation in ORIENTATIONS:
            bound.to_code(wp.worklist_config(orientation))
    assert calls == [N]
