"""A grouped tcgen05 schedule runs the root's own range, from zero.

The grouped schedules replace the traversal of a kernel's root,
``for group, tile_m, tile_n in hl.tile([groups, rows, n], ...)``, with their
own: every group (or record of the metadata), every row of a group from its
first, every column from the first, the whole reduction extent.  A root that
spells other work keeps the traversal of its source:

- a root that starts elsewhere: over ``[1, rows + 1)`` the M tile's index
  starts at 1, so the program never reads or writes row 0 of a group, which
  the worklist would compute;
- a segment-metadata root that stops before the metadata's last record, or
  whose N range or reduction loop is shorter than the weights: the worklist
  takes all three extents from the operands;
- a segment-metadata root whose M range stops inside the activations' rows:
  the worklist computes every row a record names.  One tile of the M block's
  largest size (the bound its registration records, a power of two), the
  idiom's earlier spelling, keeps its worklist (KNOWN_GAPS.md,
  cute-segment-worklist-runs-every-row-of-a-record);
- a per-row layout root over part of the rows or columns, or a layout longer
  than the activations: its grouped schedules take their rows and columns
  from the operands and group every row of the layout.  Such a kernel keeps
  the tcgen05 pipeline over its root's own tiles, which is its default, and
  renders the generic lowering under a config that names a grouped schedule.
  The pipeline is the root's on whole tiles of the root's own ranges: a root
  that ends inside a tile has the generic lowering's thread layout, and
  keeps the generic lowering.

Every tcgen05 lowering of the per-row layout form stages its operands by the
tiles' offsets: the activations' rows of an M tile in their stored order,
whole K tiles of the operands up to the activations' depth.  Activations
that are not read by the M tile itself (or by its index), and a reduction
that ends before the activations' depth, keep the generic lowering.

A range is the one the loop's own call spells: a begin of a loop inside the
root is not the root's, and a second loop over a registered block of the
root says nothing about the root's extent.  Such kernels keep their
schedules.

The pipeline of a plain GEMM is not guarded here.  The last CPU rows hold
what it does today with a contraction under a branch the device decides: a
persistent schedule does not compile it (KNOWN_GAPS.md,
cute-persistent-tcgen05-contraction-under-an-if), and the flat pipeline
takes the row tile of a root that starts elsewhere by its index
(cute-tcgen05-gemm-misaddresses-offset-roots).
"""

from __future__ import annotations

import ast
import contextlib
import functools
import importlib
import re
import sys
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import require_cute_codegen
from helion._testing.cute_codegen import tcgen05_mma_support
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

GROUPS, ROWS, N, K = 4, 1024, 512, 128


@helion.kernel(backend="cute", static_shapes=True)
def _every_row(
    a: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
    inner: hl.constexpr = "",  # pyrefly: ignore[bad-function-definition]
) -> torch.Tensor:
    """out[offsets[g] + m] = a[offsets[g] + m] @ weight[g].T on every row of
    every group.  ``inner`` puts a loop that starts at 1 ahead of the
    contraction, over the block the root's M axis registered: ``"loop"``
    bare, ``"folded loop"`` in a branch no config takes."""
    groups, n, k = weight.shape
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, tile_m, tile_n in hl.tile(
        [groups, a.size(0), n], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        size = offsets[group + 1] - start
        row = start + tile_m.index
        active = tile_m.index < size
        if inner == "loop":
            for _unused in hl.tile(1, a.size(0) + 1, block_size=block_m):
                pass
        if inner == "folded loop":
            if tile_n.block_size > 2**20:
                for _unused in hl.tile(1, a.size(0) + 1, block_size=block_m):
                    pass
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            x = hl.load(a, [row, tile_k], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[group, tile_n, tile_k].T)
        hl.store(out, [row, tile_n], acc.to(out.dtype), extra_mask=active[:, None])
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _rows_from_one(
    a: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``_every_row`` but for row 0 of every group: the M tile starts at 1,
    and its extent is still the row count of ``a``."""
    groups, n, k = weight.shape
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, tile_m, tile_n in hl.tile(
        [0, 1, 0], [groups, a.size(0) + 1, n], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        size = offsets[group + 1] - start
        row = start + tile_m.index
        active = tile_m.index < size
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            x = hl.load(a, [row, tile_k], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[group, tile_n, tile_k].T)
        hl.store(out, [row, tile_n], acc.to(out.dtype), extra_mask=active[:, None])
    return out


# Under 64-bit indices a config that names this kernel's worklist is refused
# ("segment scalar scaffold replacement failed"); the refusal is older than
# this module.  The kernel names its index type, so its cases hold under
# either setting of HELION_INDEX_DTYPE.
@helion.kernel(backend="cute", static_shapes=False, index_dtype=torch.int32)
def _records(
    a: torch.Tensor,
    weight: torch.Tensor,
    records: torch.Tensor,
    fewer_records: hl.constexpr = 0,  # pyrefly: ignore[bad-function-definition]
    fewer_columns: hl.constexpr = 0,  # pyrefly: ignore[bad-function-definition]
    less_depth: hl.constexpr = 0,  # pyrefly: ignore[bad-function-definition]
    reuse: hl.constexpr = False,  # pyrefly: ignore[bad-function-definition]
    m_range: hl.constexpr = 256,  # pyrefly: ignore[bad-function-definition]
    m_tile: hl.constexpr = 256,  # pyrefly: ignore[bad-function-definition]
    literal_tile: hl.constexpr = False,  # pyrefly: ignore[bad-function-definition]
) -> torch.Tensor:
    """The segment-metadata form: record ``w`` of ``records`` is ``(group,
    first row, rows, stored rows)``, and the root runs one work item a
    record.  The shapes are dynamic, and the reduction is named by the
    weights' depth alone.  The three counts shorten the root's work axis, its
    N range and the reduction loop.  ``reuse`` registers the work axis's
    block and runs a second loop over it, in a branch no config takes, over
    one record fewer.  ``m_range`` spells the root's M range: a row count
    (256 is one tile of the largest size of an M block that registers 256,
    the idiom's earlier spelling), the activations' ``"rows"``, those rows in
    whole ``"tiles"``, or ``"half the rows"``.  The M block registers
    ``m_tile`` (its largest size is that rounded up to a power of two), or
    has it as its ``literal_tile``."""
    n, k = weight.size(1), weight.size(2)
    if literal_tile:
        block_m = m_tile
    else:
        block_m = hl.register_block_size(m_tile)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    if reuse:
        block_work = hl.register_block_size(1, 1)
    else:
        block_work = 1
    if m_range == "rows":
        rows = a.size(0)
    elif m_range == "tiles":
        rows = ((a.size(0) + 255) // 256) * 256
    elif m_range == "half the rows":
        rows = a.size(0) // 2
    else:
        rows = m_range
    out = torch.empty(a.size(0), n, dtype=a.dtype, device=a.device)
    for work, tile_m, tile_n in hl.tile(
        [records.size(0) - fewer_records, rows, n - fewer_columns],
        block_size=[block_work, block_m, block_n],
    ):
        record = work.begin
        group = records[record, 0]
        local = tile_m.index
        row = records[record, 1] + local
        loaded = local < records[record, 2]
        stored = local < records[record, 3]
        if reuse:
            if tile_n.block_size > 2**20:
                for _unused in hl.tile(records.size(0) - 1, block_size=block_work):
                    pass
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k - less_depth, block_size=block_k):
            x = hl.load(a, [row, tile_k], extra_mask=loaded[:, None])
            acc = torch.addmm(acc, x, weight[group, tile_n, tile_k].T)
        hl.store(out, [row, tile_n], acc.to(out.dtype), extra_mask=stored[:, None])
    return out


# The integer of this module by which ``_records_by_a_module_integer`` spells
# its root's M range; a test sets it before it binds.
_M_RANGE = 256
# The integer by which it spells its reduction.
_DEPTH = K


def _records_by_a_module_integer_fn(
    a: torch.Tensor,
    weight: torch.Tensor,
    records: torch.Tensor,
    depth_by_the_module: hl.constexpr,
) -> torch.Tensor:
    """The segment-metadata form of ``_records`` with its root's M range
    spelled by an integer of this module, ``_M_RANGE``, through a local name
    of it, and its reduction by another, ``_DEPTH``, or, without
    ``depth_by_the_module``, by the operands' depth; with
    ``"assigned again"`` the module's integer is assigned over the
    operands' depth under a branch that is known when the kernel is
    compiled.  A pretuned kernel
    spells its M range by its module's tile; the trace
    has such an integer as a symbol, whichever name reads it.  The M block
    registers 256.  ``_DEPTH`` is for static shapes: under dynamic ones no
    integer is the operands' depth."""
    n = weight.size(1)
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    rows = _M_RANGE
    depth = _DEPTH if depth_by_the_module is True else weight.size(2)
    if depth_by_the_module == "assigned again":
        depth = _DEPTH
    out = torch.empty(a.size(0), n, dtype=a.dtype, device=a.device)
    for work, tile_m, tile_n in hl.tile(
        [records.size(0), rows, n], block_size=[1, block_m, block_n]
    ):
        record = work.begin
        group = records[record, 0]
        local = tile_m.index
        row = records[record, 1] + local
        loaded = local < records[record, 2]
        stored = local < records[record, 3]
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(depth, block_size=block_k):
            x = hl.load(a, [row, tile_k], extra_mask=loaded[:, None])
            acc = torch.addmm(acc, x, weight[group, tile_n, tile_k].T)
        hl.store(out, [row, tile_n], acc.to(out.dtype), extra_mask=stored[:, None])
    return out


# Under dynamic shapes, the reduction over the operands' depth: the root's M
# range alone is the module's.
_records_by_a_module_m_range = helion.kernel(
    _records_by_a_module_integer_fn,
    backend="cute",
    static_shapes=False,
    index_dtype=torch.int32,
)
# Under static shapes, the reduction by the module's integer too.
_records_by_a_module_integer = helion.kernel(
    _records_by_a_module_integer_fn,
    backend="cute",
    static_shapes=True,
    index_dtype=torch.int32,
)


@helion.kernel(backend="cute", static_shapes=True)
def _layout_rows(
    a: torch.Tensor,
    weight: torch.Tensor,
    layout: torch.Tensor,
    out: torch.Tensor,
    fewer_rows: hl.constexpr = 0,  # pyrefly: ignore[bad-function-definition]
    fewer_columns: hl.constexpr = 0,  # pyrefly: ignore[bad-function-definition]
    less_depth: hl.constexpr = 0,  # pyrefly: ignore[bad-function-definition]
    rows_by: hl.constexpr = "tile",  # pyrefly: ignore[bad-function-definition]
) -> torch.Tensor:
    """The per-row layout form: the rows of a tile multiply the weight of
    group ``layout[first row of the tile]``, under a two-axis root.  The
    three counts shorten the root's M and N ranges and the reduction loop,
    which is named by the activations' depth.
    ``rows_by`` spells the activations' row subscript: the M ``"tile"``, its
    ``"index"`` in the reduction loop, the ``"index taken ahead"`` of that
    loop, or ``"backwards"``, from the activations' last row to their first
    (row ``r`` of the output is ``a[rows - 1 - r]`` times the weight of the
    tile's group); ``"depth backwards"`` reads the activations' columns from
    the last to the first instead (a K subscript that is not the tile)."""
    rows, k = a.size()
    n = weight.size(1)
    for tile_m, tile_n in hl.tile([rows - fewer_rows, n - fewer_columns]):
        group = layout[tile_m.begin]
        safe = torch.where(group >= 0, group, 0)
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        if rows_by == "index taken ahead":
            row = tile_m.index
        for tile_k in hl.tile(k - less_depth):
            if rows_by == "tile":
                x = a[tile_m, tile_k]
            elif rows_by == "index":
                x = a[tile_m.index, tile_k]
            elif rows_by == "index taken ahead":
                x = a[row, tile_k]
            elif rows_by == "depth backwards":
                x = a[tile_m, k - 1 - tile_k.index]
            else:
                x = a[rows - 1 - tile_m.index, tile_k]
            acc = torch.addmm(acc, x, weight[safe, tile_n, tile_k].T)
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _bind(
    kernel: helion.Kernel,
    *extra: object,
    layout_rows: int = ROWS,
    depths: tuple[int, int] = (K, K),
) -> BoundKernel:
    """``kernel`` bound for CPU tensors of the module's shape, the
    activations and the weights as deep as ``depths``.  The segment form
    takes ``(GROUPS, 4)`` records and allocates its output, the per-row
    layout form a layout of ``layout_rows`` groups and the output; the others
    take the offsets and the output."""
    require_cute_codegen()
    bf16 = torch.bfloat16
    operands = (
        torch.empty([ROWS, depths[0]], dtype=bf16),
        torch.empty([GROUPS, N, depths[1]], dtype=bf16),
    )
    if kernel.fn is _records.fn:
        metadata = (torch.empty([GROUPS, 4], dtype=torch.int32),)
    elif kernel.fn is _layout_rows.fn:
        metadata = (
            torch.empty([layout_rows], dtype=torch.int32),
            torch.empty([ROWS, N], dtype=bf16),
        )
    else:
        metadata = (
            torch.empty([GROUPS + 1], dtype=torch.int64),
            torch.empty([ROWS, N], dtype=bf16),
        )
    return kernel._bind_isolated((*operands, *metadata, *extra))


@contextlib.contextmanager
def _device_inputs() -> Iterator[None]:
    """The CPU model with the kernel's inputs traced as device tensors, which
    gives a per-row layout kernel the default config it has on a device (the
    tcgen05 pipeline over its root's tiles)."""
    with cpu_render_target(mma_support=tcgen05_mma_support(), fake_device_sm_count=148):
        yield


# The segment-metadata worklist the suite's device tests run
# (``test_cute_deepgemm_selected.py``): N,M orientation over 256-row records.
_RECORD_WORKLIST = helion.Config(
    block_sizes=[256, 128, 128],
    l2_groupings=[1],
    loop_orders=[[0, 1, 2]],
    pid_type="persistent_interleaved",
    tcgen05_cluster_m=2,
    tcgen05_cluster_n=1,
    tcgen05_ab_stages=3,
    tcgen05_acc_stages=2,
    tcgen05_c_stages=2,
    tcgen05_num_epi_warps=4,
    tcgen05_grouped_mode="worklist_nm",
    tcgen05_grouped_worklist_source_m_tile=256,
)


# The static schedule of the per-row layout form on 128-row tiles.
_LAYOUT_STATIC = helion.Config(
    block_sizes=[128, 128, 128],
    pid_type="persistent_interleaved",
    tcgen05_cluster_m=1,
    tcgen05_ab_stages=2,
    tcgen05_acc_stages=2,
    tcgen05_c_stages=2,
    tcgen05_num_epi_warps=4,
    tcgen05_grouped_mode="static",
)


def _plan(code: str, kind: str) -> dict[str, object]:
    """The wrapper plan of ``code`` of the given kind."""
    marker = "._helion_cute_wrapper_plans = "
    line = next(line for line in code.splitlines() if marker in line)
    plans = ast.literal_eval(line.split(marker, 1)[1])
    (plan,) = (plan for plan in plans if plan["kind"] == kind)
    return plan


def _grouped_plan(code: str) -> dict[str, object]:
    """The grouped scheduler's wrapper plan of ``code``."""
    return _plan(code, "tcgen05_grouped_static_persistent")


def test_root_from_zero_is_a_grouped_worklist() -> None:
    """The control: the kernel on every row is scheduled as a worklist."""
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _bind(_every_row)
        spec = bound.config_spec
        code = bound.to_code(spec.default_config())
    assert spec.tcgen05.search_enabled
    assert spec.tcgen05.grouped_device_worklist_supported
    assert _grouped_plan(code)["group_count"] == GROUPS


def test_root_that_starts_at_row_one_keeps_its_own_traversal() -> None:
    """A grouped schedule would compute row 0 of every group, which the
    program leaves alone: the kernel is no candidate of the tcgen05 search,
    its default config walks the tiles the source names from the begin the
    source gives, and a config that asks for a grouped schedule or the
    register-MMA family is refused."""
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _bind(_rows_from_one)
        spec = bound.config_spec
        code = bound.to_code(spec.default_config())
        with pytest.raises(helion.exc.InvalidConfig, match="tcgen05_grouped_mode"):
            bound.to_code(
                helion.Config(
                    block_sizes=[256, 128, 64], tcgen05_grouped_mode="worklist_nm"
                )
            )
        with pytest.raises(helion.exc.InvalidConfig, match="cute_matmul_family"):
            bound.to_code(
                helion.Config(
                    block_sizes=[32, 32, 64],
                    cute_matmul_family="warp_mma",
                    cute_warp_mma_warps=4,
                )
            )
    assert not spec.tcgen05.search_enabled
    assert not spec.tcgen05.grouped_device_worklist_supported
    assert "tcgen05_grouped" not in code
    assert "begin_0 = 1\n" in code
    assert "tile_offset_0 = begin_0 + " in code


@pytest.mark.parametrize("inner", ["loop", "folded loop"])
def test_begin_of_a_loop_inside_the_root_is_not_the_roots(inner: str) -> None:
    """A loop inside the root may run over the block the root's M axis
    registered, from a begin of its own.  The root still starts at zero: the
    kernel is the tcgen05 candidate it is without the loop.  (Nested in the
    root's own tile the bare loop is refused by every config, with or
    without tcgen05; inside a branch codegen folds, the default config is
    the worklist.)"""
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _bind(_every_row, inner)
        spec = bound.config_spec
        if inner == "loop":
            with pytest.raises(helion.exc.NestedDeviceLoopsConflict):
                bound.to_code(spec.default_config())
        else:
            code = bound.to_code(spec.default_config())
            assert _grouped_plan(code)["group_count"] == GROUPS
    assert spec.tcgen05.search_enabled
    assert spec.tcgen05.grouped_device_worklist_supported


def test_segment_worklist_runs_every_record() -> None:
    """The control of the segment-metadata form: a root over every record,
    the weights' columns and the whole reduction is a worklist under a
    config that asks for one.  The reduction is named by one operand's depth:
    dynamic operands carry distinct K symbols."""
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _bind(_records)
        spec = bound.config_spec
        plan = _grouped_plan(bound.to_code(_RECORD_WORKLIST))
    assert spec.tcgen05.search_enabled
    assert (plan["group_count"], plan["n_size"], plan["k_total_size"]) == (GROUPS, N, K)


@pytest.mark.parametrize(
    "shorter",
    [(1, 0, 0), (0, N // 2, 0), (0, 0, K // 2)],
    ids=["records", "columns", "depth"],
)
def test_segment_root_shorter_than_its_operands_keeps_its_own_traversal(
    shorter: tuple[int, int, int],
) -> None:
    """The worklist takes its record count from the metadata and its N and K
    extents from the weights.  A root that stops one record early, runs half
    the columns or reduces over half the depth would get the rest computed as
    well: such a kernel is no candidate of the tcgen05 search, and a config
    that asks for the worklist is refused."""
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _bind(_records, *shorter)
        spec = bound.config_spec
        code = bound.to_code(spec.default_config())
        with pytest.raises(helion.exc.InvalidConfig, match="tcgen05-enabled"):
            bound.to_code(_RECORD_WORKLIST)
    assert not spec.tcgen05.search_enabled
    assert "tcgen05_grouped" not in code


@pytest.mark.parametrize(
    ("m_range", "m_tile", "static_shapes", "literal_tile"),
    [
        (256, 256, False, False),
        (256, 256, True, False),
        (256, 192, False, False),
        (256, 256, False, True),
        ("rows", 256, False, False),
        ("tiles", 256, False, False),
        (2048, 256, True, False),
    ],
    ids=[
        "one tile",
        "one tile, static",
        "one tile of a registration of 192",
        "one literal tile",
        "rows",
        "whole tiles",
        "more rows",
    ],
)
def test_segment_root_m_range_that_reaches_the_rows_is_a_worklist(
    m_range: object, m_tile: int, static_shapes: bool, literal_tile: bool
) -> None:
    """The worklist runs every row a record names, and the launch holds a
    record inside the activations' rows: a root M range that reaches those
    rows covers them.  It is the rows themselves, the rows in whole tiles
    (which dynamic shapes leave an expression of the row count,
    ``((rows + 255) // 256) * 256``), or a constant that static shapes show
    to be no less.  The idiom's earlier spelling, one tile of the M block's
    largest size, keeps its worklist as well, as it has it on ``main``: the
    size is the bound the block's registration records, which is the
    registered size rounded up to a power of two (a block that registers 192
    has 256), or the block's literal size."""
    # The index type is the one that ``_records`` names.
    kernel = helion.kernel(
        _records.fn,
        backend="cute",
        static_shapes=static_shapes,
        index_dtype=torch.int32,
    )
    worklist = _RECORD_WORKLIST
    if literal_tile:
        # A literal M block is no entry of the config's block sizes.
        worklist = helion.Config(**{**worklist.config, "block_sizes": [128, 128]})
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _bind(kernel, 0, 0, 0, False, m_range, m_tile, literal_tile)
        spec = bound.config_spec
        plan = _grouped_plan(bound.to_code(worklist))
    assert spec.tcgen05.search_enabled
    assert (plan["group_count"], plan["n_size"], plan["k_total_size"]) == (GROUPS, N, K)


@pytest.mark.parametrize(
    ("m_range", "m_tile"),
    [(128, 256), (512, 256), (256, 128), (192, 192), ("half the rows", 256)],
    ids=[
        "half a tile",
        "two tiles",
        "a tile of another size",
        "the registered 192",
        "half the rows",
    ],
)
def test_segment_root_m_range_inside_the_rows_keeps_its_own_traversal(
    m_range: object, m_tile: int
) -> None:
    """A root M range that neither reaches the activations' rows nor is one
    tile of its M block's largest size stops the source inside a record:
    half a tile or two tiles of a 256-row block, a 256-row range on a block
    that registers 128, a 192-row range on a block that registers 192 (whose
    largest size is 256), or half the rows.  Such a kernel is no candidate
    of the tcgen05 search, and a config that asks for the worklist is
    refused."""
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _bind(_records, 0, 0, 0, False, m_range, m_tile)
        spec = bound.config_spec
        code = bound.to_code(spec.default_config())
        with pytest.raises(helion.exc.InvalidConfig, match="tcgen05-enabled"):
            bound.to_code(_RECORD_WORKLIST)
    assert not spec.tcgen05.search_enabled
    assert "tcgen05_grouped" not in code


@pytest.mark.parametrize("m_range", [256, 128], ids=["one tile", "half a tile"])
def test_segment_root_m_range_by_a_module_integer_is_its_value(
    m_range: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A root M range that the source spells by an integer of its module is
    the value that the module holds where the kernel is bound: the trace has
    it as a symbol.  Under dynamic shapes the search is not offered for
    such a kernel; a caller that
    turns it on for any root, as the pretuned grouped
    GEMM does for its ahead-of-time configs, compiles the worklist where the
    range is one tile of the M block's largest size.
    Half a tile stops the source inside a record, and the worklist is
    refused."""
    monkeypatch.setattr(sys.modules[__name__], "_M_RANGE", m_range)
    require_cute_codegen()
    args = (
        torch.empty([ROWS, K], dtype=torch.bfloat16),
        torch.empty([GROUPS, N, K], dtype=torch.bfloat16),
        torch.empty([GROUPS, 4], dtype=torch.int32),
    )
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _records_by_a_module_m_range._bind_isolated((*args, False))
        spec = bound.config_spec
        assert not spec.tcgen05.search_enabled
        spec.tcgen05.search_enabled = True
        if m_range == 256:
            plan = _grouped_plan(bound.to_code(_RECORD_WORKLIST))
            assert (plan["group_count"], plan["n_size"], plan["k_total_size"]) == (
                GROUPS,
                N,
                K,
            )
        else:
            with pytest.raises(
                helion.exc.BackendUnsupported,
                match="rank3 grouped semantic proof failed",
            ):
                bound.to_code(_RECORD_WORKLIST)


@pytest.mark.parametrize("depth", [K, K // 2], ids=["the depth", "half the depth"])
def test_segment_reduction_by_a_module_integer_is_its_value(
    depth: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The end of the reduction loop reads as the root's ends do: spelled by
    an integer of the module it is that integer, where the kernel's shapes
    are static (under dynamic ones no integer is the operands' depth).  A
    reduction over the operands' depth compiles the worklist, as the
    literal does, and its search is offered, the idiom's spelling of one tile
    of the M block's largest size; one over half of the depth is refused.
    The M-range test above binds the dynamic form, this one the static: no
    two of their cases render one kernel."""
    monkeypatch.setattr(sys.modules[__name__], "_DEPTH", depth)
    require_cute_codegen()
    args = (
        torch.empty([ROWS, K], dtype=torch.bfloat16),
        torch.empty([GROUPS, N, K], dtype=torch.bfloat16),
        torch.empty([GROUPS, 4], dtype=torch.int32),
    )
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _records_by_a_module_integer._bind_isolated((*args, True))
        assert bound.config_spec.tcgen05.search_enabled is (depth == K)
        bound.config_spec.tcgen05.search_enabled = True
        if depth == K:
            plan = _grouped_plan(bound.to_code(_RECORD_WORKLIST))
            assert plan["k_total_size"] == K
        else:
            with pytest.raises(
                helion.exc.BackendUnsupported,
                match="rank3 grouped semantic proof failed",
            ):
                bound.to_code(_RECORD_WORKLIST)


def test_an_end_assigned_again_under_a_known_branch_is_no_integer() -> None:
    """A range's end that the source assigns again under a branch is the
    merge of its two bindings, also where the branch's condition is known
    when the kernel is compiled.  Where the trace cannot show the two to be
    one integer (here the operands' depth and a module's integer, which the
    trace holds as a symbol; two different values likewise) the merge is a
    symbol of its own, which is neither.  Such a reduction is not the depth
    of an operand to the compiler: the kernel is no candidate of the tcgen05
    search and renders the generic lowering, though the integer is the
    operands' depth.  Two bindings of one literal stay that literal."""
    require_cute_codegen()
    args = (
        torch.empty([ROWS, K], dtype=torch.bfloat16),
        torch.empty([GROUPS, N, K], dtype=torch.bfloat16),
        torch.empty([GROUPS, 4], dtype=torch.int32),
    )
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _records_by_a_module_integer._bind_isolated((*args, "assigned again"))
        spec = bound.config_spec
        code = bound.to_code(spec.default_config())
        with pytest.raises(helion.exc.InvalidConfig, match="tcgen05-enabled"):
            bound.to_code(_RECORD_WORKLIST)
    assert not spec.tcgen05.search_enabled
    assert "tcgen05_grouped" not in code


def test_pretuned_deepgemm_kernel_compiles_an_aot_config() -> None:
    """The pretuned grouped GEMM against DeepGEMM
    (pretuned_kernels/grouped_gemm_deepgemm) spells its root's M range by
    its module's ``TILE_M``, the integer that its M block registers: one
    tile of the block's largest size.  Bound for a B200 over the arguments
    of its device test, a config of its ahead-of-time search compiles the
    N,M worklist over the two records (the first: the configs differ in
    ``tcgen05_ab_stages`` alone, which the root's proof does not read).
    The kernel is bound under the
    int32 row indices that it has by default, named here: under 64-bit
    ones a config that names its worklist is refused, as for
    ``_records``."""
    module = importlib.import_module(
        "pretuned_kernels.grouped_gemm_deepgemm.grouped_gemm_deepgemm"
    )
    args = (
        torch.empty(672, 512, dtype=torch.bfloat16),
        torch.empty(2, 128, 512, dtype=torch.bfloat16),
        torch.tensor([[0, 0, 193, 224], [1, 224, 257, 448]], dtype=torch.int32),
    )
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = cpu_bind(
            helion.kernel(
                module.grouped_gemm_deepgemm.fn,
                backend="cute",
                static_shapes=False,
                index_dtype=torch.int32,
            ),
            args,
        )
        bound.env.config_spec.tcgen05.search_enabled = True
        config = bound.config_spec.normalized_config(module._AOT_CONFIGS[0])
        plan = _grouped_plan(bound.to_code(config))
    assert (plan["group_count"], plan["n_size"], plan["k_total_size"]) == (
        2,
        128,
        512,
    )


def _has_grouped_seed(bound: BoundKernel) -> bool:
    """Whether a seed of ``bound``'s search names a grouped schedule."""
    return any(
        seed.config.get("tcgen05_grouped_mode") is not None
        for seed in bound.config_spec.compiler_seed_configs
    )


@functools.cache
def _layout_facts(rows_by: str) -> tuple[object, ...]:
    """What the search and the static schedule make of the per-row layout
    kernel over every row, column and the whole depth, by the spelling of
    its activations' rows: the candidate flag, the seeds, the default config
    and its lowering, and the static schedule's plans."""
    with _device_inputs():
        bound = _bind(_layout_rows, 0, 0, 0, rows_by)
        spec = bound.config_spec
        default = bound.to_code(spec.default_config())
        named = bound.to_code(_LAYOUT_STATIC)
    return (
        spec.tcgen05.search_enabled,
        [seed.config for seed in spec.compiler_seed_configs],
        spec.default_config().config,
        "tcgen05_grouped" in default,
        _plan(default, "tcgen05_ab_tma"),
        _grouped_plan(named),
        _plan(named, "tcgen05_ab_tma"),
    )


def test_layout_schedule_runs_every_row_column_and_depth() -> None:
    """The control of the per-row layout form: a root over every row and
    column and a reduction over the whole depth are the tcgen05 pipeline over
    the root's tiles by default, and take the static grouped schedule under a
    config that names it, with the operands' extents."""
    candidate, _seeds, default, grouped, flat, static, plan = _layout_facts("tile")
    assert candidate
    assert isinstance(default, dict) and default["block_sizes"] == [64, 64, 64]
    assert not grouped
    assert isinstance(flat, dict) and isinstance(plan, dict)
    assert (flat["m_size"], flat["n_size"], flat["k_total_size"]) == (ROWS, N, K)
    assert isinstance(static, dict) and static["group_count"] == GROUPS
    assert (plan["m_size"], plan["n_size"], plan["k_total_size"]) == (ROWS, N, K)


@pytest.mark.parametrize("rows_by", ["index", "index taken ahead"])
def test_layout_rows_by_the_tiles_index_are_the_tile(rows_by: str) -> None:
    """``a[tile_m.index, tile_k]`` reads the rows ``a[tile_m, tile_k]``
    reads, in the reduction loop or through an index taken ahead of it (which
    the loop receives as an argument): the same candidate, seeds, default
    config and static schedule."""
    assert _layout_facts(rows_by) == _layout_facts("tile")


def _launch_block(code: str) -> tuple[int, ...]:
    """The thread block ``code`` launches its kernel with."""
    (launch,) = re.findall(r"_launcher\(.*block=\(([0-9, ]+)\)", code)
    return tuple(int(threads) for threads in launch.split(","))


@pytest.mark.parametrize(
    ("shorter", "layout_rows", "stored"),
    [
        ((ROWS // 2, 0), ROWS, [ROWS // 2, N]),
        ((0, N // 2), ROWS, [ROWS, N // 2]),
        ((0, 0), ROWS + 1, None),
    ],
    ids=["rows", "columns", "layout"],
)
def test_layout_root_over_part_of_the_operands_keeps_its_own_tiles(
    shorter: tuple[int, int], layout_rows: int, stored: list[int] | None
) -> None:
    """A grouped schedule of a per-row layout takes its rows and columns from
    the operands and groups every row of the layout.  A root over part of the
    rows or of the columns, or a layout with a row behind the activations'
    (which the program never reads, and whose group the launch would refuse),
    is other work.  Such a kernel stays a candidate of the tcgen05 search
    with no grouped seed: its default config is the pipeline over the root's
    own tiles, a role launch of six warps whose stores end at the root's
    extents, and the config that names the static schedule renders the
    generic lowering."""
    with _device_inputs():
        bound = _bind(_layout_rows, *shorter, layout_rows=layout_rows)
        spec = bound.config_spec
        default = bound.to_code(spec.default_config())
        named = bound.to_code(_LAYOUT_STATIC)
    loads = _plan(default, "tcgen05_ab_tma")
    assert spec.tcgen05.search_enabled
    assert not _has_grouped_seed(bound)
    assert "tcgen05_grouped" not in default
    assert (loads["m_size"], loads["n_size"], loads["k_total_size"]) == (ROWS, N, K)
    assert _plan(default, "tcgen05_d_tma").get("d_extents") == stored
    assert _launch_block(default) == (32, 6, 1)
    assert "tcgen05" not in named


@pytest.mark.parametrize("shorter", [(8, 0), (0, 8)], ids=["rows", "columns"])
def test_layout_root_that_ends_inside_a_tile_keeps_the_generic_lowering(
    shorter: tuple[int, int],
) -> None:
    """The pipeline over the root's own tiles is a role launch: one warp
    along M, and a warp a role.  The root has that thread layout on whole
    tiles of its own ranges only.  A root that ends eight rows or eight
    columns before whole-tile operands do has the generic lowering's layout
    (16 threads along M, on which the MMA and TMA role warps do not exist),
    so its default config renders the generic lowering, as it does for
    operands that are no whole tiles.  The kernel stays a candidate of the
    tcgen05 search, with no grouped seed."""
    with _device_inputs():
        bound = _bind(_layout_rows, *shorter)
        spec = bound.config_spec
        default = bound.to_code(spec.default_config())
        named = bound.to_code(_LAYOUT_STATIC)
    assert spec.tcgen05.search_enabled
    assert not _has_grouped_seed(bound)
    assert "tcgen05" not in default
    assert _launch_block(default) == (16, 16, 1)
    assert "tcgen05" not in named


@pytest.mark.parametrize(
    ("less_depth", "rows_by", "depths"),
    [
        (0, "backwards", (K, K)),
        (K // 2, "tile", (K, K)),
        (8, "tile", (K, K)),
        (K // 2, "tile", (K, K // 2)),
    ],
    ids=[
        "rows backwards",
        "half the depth",
        "depth inside a tile",
        "the depth of shallower weights",
    ],
)
def test_layout_tiles_that_read_other_rows_or_depth_keep_the_generic_lowering(
    less_depth: int, rows_by: str, depths: tuple[int, int]
) -> None:
    """Every tcgen05 lowering of a per-row layout stages the activations'
    rows of an M tile in their stored order and whole K tiles of the
    operands, prefetched against the activations' depth.  Activations read
    from their last row to their first, and a reduction that ends before
    that depth (at half of it, at a column inside a K tile, or at the depth
    of weights half as deep, every read of which is inside its operand), are
    other reads: such a kernel is no candidate of the tcgen05 search, and
    its default config and the config that names the static schedule (whose
    options are the inert defaults for a kernel that is no candidate) render
    the generic lowering of its own traversal."""
    with _device_inputs():
        bound = _bind(_layout_rows, 0, 0, less_depth, rows_by, depths=depths)
        spec = bound.config_spec
        default = bound.to_code(spec.default_config())
        named = bound.to_code(_LAYOUT_STATIC)
    assert not spec.tcgen05.search_enabled
    assert "tcgen05" not in default
    assert "tcgen05" not in named


def test_layout_depth_read_backwards_keeps_the_generic_lowering() -> None:
    """Every tcgen05 lowering stages whole K tiles forward.  Activations whose
    columns the reduction reads from the last to the first
    (``a[tile_m, k - 1 - tile_k.index]``) are no candidate of the search, and
    where a caller turns the search on, as a pretuned kernel does for its
    ahead-of-time configs, the pipeline's own proof refuses them as well:
    the config that names the static schedule renders the generic lowering."""
    with _device_inputs():
        bound = _bind(_layout_rows, 0, 0, 0, "depth backwards")
        spec = bound.config_spec
        assert not spec.tcgen05.search_enabled
        spec.tcgen05.search_enabled = True
        named = bound.to_code(_LAYOUT_STATIC)
    assert "tcgen05" not in named


def test_layout_reduction_over_the_activations_depth_reads_deeper_weights() -> None:
    """The pipeline's prefetch bound is the activations' depth, so a
    reduction over that depth is the pipeline's whatever the weights' depth:
    over weights twice as deep, which the loop reads to its end, the kernel
    stays a candidate, and its default config is the pipeline of the kernel
    whose weights are as deep as its activations, source for source."""
    with _device_inputs():
        bound = _bind(_layout_rows, depths=(K // 2, K))
        spec = bound.config_spec
        default = bound.to_code(spec.default_config())
        same_depth = _bind(_layout_rows, depths=(K // 2, K // 2))
        control = same_depth.to_code(same_depth.config_spec.default_config())
    assert spec.tcgen05.search_enabled
    assert _plan(default, "tcgen05_ab_tma")["k_total_size"] == K // 2
    assert default == control


def test_layout_kernel_of_dynamic_shapes_keeps_its_generic_default() -> None:
    """The per-row layout form may not plan a tcgen05 search from dynamic
    extents (the worklist forms may): bound with ``static_shapes=False`` the
    kernel is no candidate, and its default config is the generic
    lowering's."""
    kernel = helion.kernel(_layout_rows.fn, backend="cute", static_shapes=False)
    with _device_inputs():
        bound = _bind(kernel)
        spec = bound.config_spec
        default = spec.default_config()
        code = bound.to_code(default)
    assert not spec.tcgen05.search_enabled
    assert default.block_sizes == [16, 16, 16]
    assert "tcgen05" not in code


def test_work_block_of_a_loop_over_fewer_records_keeps_the_worklist() -> None:
    """A registered block may serve a second loop over another extent, after
    which the block has no extent of its own.  The root's range is still the
    one its ``hl.tile`` call spells: a segment kernel whose root runs every
    record keeps its worklist beside a loop over one record fewer on the
    work axis's block."""
    config = helion.Config(
        **{**_RECORD_WORKLIST.config, "block_sizes": [256, 128, 128, 1]}
    )
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _bind(_records, 0, 0, 0, True)
        spec = bound.config_spec
        plan = _grouped_plan(bound.to_code(config))
    assert spec.tcgen05.search_enabled
    assert plan["group_count"] == GROUPS


@helion.kernel(backend="cute", static_shapes=True)
def _plain_under_a_branch(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """A plain GEMM ``out[rows] = a[rows] @ b`` over a root from row 0 whose
    contraction and store run under a branch that the device decides, on the
    tile's position: a tile runs where 256 rows lie behind its begin."""
    m, k = a.shape
    n = b.shape[1]
    for tile_m, tile_n in hl.tile([m, n]):
        if tile_m.begin + 256 <= m:
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            out[tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _plain_from_row_one(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``_plain_under_a_branch`` over a root of ``a``'s row count that starts
    at row 1.  The root names rows ``[1, m + 1)``; the branch keeps the
    contraction and the store of a tile inside the operands."""
    m, k = a.shape
    n = b.shape[1]
    for tile_m, tile_n in hl.tile([1, 0], [m + 1, n]):
        if tile_m.begin + 256 <= m:
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            out[tile_m, tile_n] = acc.to(out.dtype)
    return out


# Block sizes of a plain pipeline's tile; a config that names only them has
# the pid type ``flat``.
_PLAIN_BLOCKS = helion.Config(block_sizes=[128, 128, 64])


def _plain_args() -> tuple[torch.Tensor, ...]:
    bf16 = torch.bfloat16
    return (
        torch.empty([ROWS, 256], dtype=bf16),
        torch.empty([256, N], dtype=bf16),
        torch.empty([ROWS, N], dtype=bf16),
    )


def test_persistent_pipeline_does_not_compile_a_contraction_under_a_branch() -> None:
    """KNOWN_GAPS.md, cute-persistent-tcgen05-contraction-under-an-if.  A
    plain GEMM over a root from row 0 whose contraction runs under a branch
    the device decides is a candidate of the tcgen05 search like the same
    loop without the branch.  Under block sizes alone, whose pid type is
    flat, the pipeline renders inside the branch; the kernel's default
    config names a persistent pid type, and that config is refused by name:
    a persistent tcgen05 kernel runs a product whose K loop is a statement
    of its tile loop.  This row holds both."""
    require_cute_codegen()
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _plain_under_a_branch._bind_isolated(_plain_args())
        spec = bound.config_spec
        default = spec.default_config()
        code = bound.to_code(_PLAIN_BLOCKS)
        with pytest.raises(
            helion.exc.BackendUnsupported,
            match="has the K loop inside another loop or a branch",
        ):
            bound.to_code(default)
    assert spec.tcgen05.search_enabled
    assert default.config["pid_type"] in (
        "persistent_blocked",
        "persistent_interleaved",
    )
    assert "nvgpu.tcgen05" in code
    assert "tile_offset_0 = pid_0 * _BLOCK_SIZE_0\n" in code


def test_plain_pipeline_from_row_one_takes_a_row_tile_by_its_index() -> None:
    """KNOWN_GAPS.md, cute-tcgen05-gemm-misaddresses-offset-roots.  This
    module's change guards the grouped schedules; a plain GEMM's pipeline is
    as it was.  Over a root from row 1, under a config that names block
    sizes, it renders inside the branch with the root's offset from the
    begin and takes the row tile by its index, the offset divided by the
    tile, for the operand's TMA box and for the store: row 0's tile for the
    tile that starts at row 1.  This row holds that render until a fix
    changes it."""
    require_cute_codegen()
    args = _plain_args()
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _plain_from_row_one._bind_isolated(args)
        spec = bound.config_spec
        code = bound.to_code(_PLAIN_BLOCKS)
    assert spec.tcgen05.search_enabled
    assert "begin_0 = 1\n" in code
    assert "tile_offset_0 = begin_0 + pid_0 * _BLOCK_SIZE_0\n" in code
    assert (
        "cute.local_tile(tma_tensor_a, (128, 64), "
        "(_helion_tc_pro.floordiv_nonneg(tile_offset_0, 128), None))"
    ) in code
    assert (
        "cute.local_tile(tcgen05_tma_store_tensor, (128, 128), "
        "(tile_offset_0 // cutlass.Int32(128), tile_offset_1 // cutlass.Int32(128)))"
    ) in code


def _launch(kernel: helion.Kernel, *args: object) -> None:
    """Launch ``kernel`` and wait for it where the interpreter is released,
    so that the test's timeout ends a launch that never returns."""
    kernel(*args)
    torch.cuda.synchronize()


# A device case takes 5 to 20 s; a launch that never returns fails here.
# The timeout's thread method ends a test whose main thread is blocked in the
# driver, which the signal method (the default of a plain pytest run) cannot.
_DEVICE_TIMEOUT = 120


@pytest.mark.cuda
@pytest.mark.timeout(_DEVICE_TIMEOUT, method="thread")
def test_root_from_row_one_leaves_row_zero_alone_on_device() -> None:
    """On a device, into an output that starts as a sentinel: the kernel
    whose M tile starts at 1 stores the product on every row of a group but
    its first, which keeps the sentinel, as do the rows no group owns.  The
    kernel over every row, a worklist, stores the first rows as well."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    generator = torch.Generator(device=DEVICE).manual_seed(3)
    a = torch.randn((ROWS, K), generator=generator, device=DEVICE).bfloat16()
    weight = torch.randn((GROUPS, N, K), generator=generator, device=DEVICE) * 0.25
    weight = weight.bfloat16()
    # Four groups, the second empty, on rows 8 to 999 of the 1024.
    table = [8, 300, 300, 701, 1000]
    offsets = torch.tensor(table, device=DEVICE)
    for source, first in ((_every_row, 0), (_rows_from_one, 1)):
        kernel = helion.kernel(
            source.fn, backend="cute", static_shapes=True, autotune_effort="none"
        )
        out = torch.full((ROWS, N), 7.0, dtype=a.dtype, device=DEVICE)
        _launch(kernel, a, weight, offsets, out)
        untouched = torch.ones(ROWS, dtype=torch.bool, device=DEVICE)
        for group in range(GROUPS):
            live = slice(table[group] + first, table[group + 1])
            untouched[live] = False
            reference = a[live].float() @ weight[group].float().T
            torch.testing.assert_close(
                out[live].float(),
                reference.to(a.dtype).float(),
                rtol=2.0**-6,
                atol=2.0**-6,
            )
        assert bool((out[untouched] == 7.0).all())


# One kernel a case, each under the configs named: the control, a root inside
# the operands along each root axis (to a tile's edge, which keeps the
# pipeline, and inside a tile, which keeps the generic lowering), a reduction
# that ends inside a K tile, operands of two depths (the loop ends at the
# depth of shallower weights, which keeps the generic lowering, or runs the
# activations' depth over deeper weights, which keeps the pipeline), each
# spelling of the rows that is not the tile, and the longer layout.
@pytest.mark.cuda
@pytest.mark.timeout(_DEVICE_TIMEOUT, method="thread")
@pytest.mark.parametrize(
    ("shorter", "depths", "rows_by", "layout_rows", "configs"),
    [
        ((0, 0, 0), (K, K), "tile", ROWS, ("static",)),
        ((ROWS // 2, 0, 0), (K, K), "tile", ROWS, ("default",)),
        ((8, 0, 0), (K, K), "tile", ROWS, ("default",)),
        ((0, N // 2, 0), (K, K), "tile", ROWS, ("default",)),
        ((0, 8, 0), (K, K), "tile", ROWS, ("default",)),
        ((0, 0, 8), (K, K), "tile", ROWS, ("default",)),
        ((0, 0, K // 2), (K, K // 2), "tile", ROWS, ("default",)),
        ((0, 0, 0), (K // 2, K), "tile", ROWS, ("default",)),
        ((0, 0, 0), (K, K), "index taken ahead", ROWS, ("default", "static")),
        ((0, 0, 0), (K, K), "backwards", ROWS, ("default", "static")),
        ((0, 0, 0), (K, K), "tile", ROWS + 1, ("default", "static")),
    ],
    ids=[
        "every row, column and depth",
        "half the rows",
        "rows inside a tile",
        "half the columns",
        "columns inside a tile",
        "depth inside a tile",
        "the depth of shallower weights",
        "deeper weights",
        "index taken ahead",
        "rows backwards",
        "longer layout",
    ],
)
def test_layout_kernels_compute_what_they_spell_on_device(
    shorter: tuple[int, int, int],
    depths: tuple[int, int],
    rows_by: str,
    layout_rows: int,
    configs: tuple[str, ...],
) -> None:
    """On a device, into an output that starts as a sentinel, under the
    kernel's default config and under the config that names the static
    schedule: a per-row layout kernel stores the product its source spells,
    on the rows and columns of its root, over the depth of its reduction,
    from the rows its subscript names, and leaves the rest of the output
    alone.  The layout's last entry of the longer layout is a group of its
    own, which no row of the program reads."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    generator = torch.Generator(device=DEVICE).manual_seed(5)
    a = torch.randn((ROWS, depths[0]), generator=generator, device=DEVICE).bfloat16()
    weight = torch.randn((GROUPS, N, depths[1]), generator=generator, device=DEVICE)
    weight = (weight * 0.25).bfloat16()
    # Four ordered groups of 256 rows.
    layout = torch.arange(GROUPS, dtype=torch.int32, device=DEVICE)
    layout = layout.repeat_interleave(ROWS // GROUPS)
    if layout_rows > ROWS:
        behind = torch.tensor([99], dtype=torch.int32, device=DEVICE)
        layout = torch.cat([layout, behind])
    rows, columns, depth = ROWS - shorter[0], N - shorter[1], depths[0] - shorter[2]
    source = (a.flip(0) if rows_by == "backwards" else a).float()
    for name in configs:
        kernel = helion.kernel(
            _layout_rows.fn,
            backend="cute",
            static_shapes=True,
            autotune_effort="none",
            config=_LAYOUT_STATIC if name == "static" else None,
        )
        out = torch.full((ROWS, N), 7.0, dtype=a.dtype, device=DEVICE)
        args = (a, weight, layout, out, *shorter, rows_by)
        # The rows of a tile multiply the weight of the tile's first row.
        block_m = kernel.bind(args).config_spec.default_config().block_sizes[0]
        if name == "static":
            block_m = _LAYOUT_STATIC.block_sizes[0]
        reference = torch.full((ROWS, N), 7.0, dtype=torch.float32, device=DEVICE)
        for begin in range(0, rows, block_m):
            tile = slice(begin, min(begin + block_m, rows))
            group = int(layout[begin])
            product = source[tile, :depth] @ weight[group, :columns, :depth].float().T
            reference[tile, :columns] = product.to(a.dtype).float()
        _launch(kernel, *args)
        torch.testing.assert_close(
            out.float(),
            reference,
            rtol=2.0**-6,
            atol=2.0**-6,
            msg=lambda message, name=name: f"{name} config: {message}",
        )
