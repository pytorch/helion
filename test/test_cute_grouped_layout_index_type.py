"""How a device worklist reads its layout.

The source of a grouped worklist adds a group's start to the indices of its
row tile and compares those indices with the group's size.  PyTorch computes
both in the type of the indices: a value without dimensions takes the type
of the tile index it meets, so under the default 32-bit index type a 64-bit
start of ``2**32 + 5`` names row 5 and a size of ``2**31`` no row.  The
worklist's prologue fills its table of first rows and row counts from the
same layout (``cute_mma._emit_tcgen05_device_segments_setup``) and reads it
as the source does, in the type of the row indices: the table holds the rows
the source names, which reference mode and the kernel's generic lowering
compute.  Row indices no narrower than the layout read the layout's values
as they are.

The tests run the statements of the rendered prologue on integers that wrap
as the device's do (``helion._testing.cute_device_layout``) and compare the
table's rows with the source's own expressions, run by torch on tensors of
the kernel's types, and with the kernel's row statements run by reference
mode.  A cell (a form, a layout, a group) is of one of two classes, told
apart on the source's side:

* equal: every row the source names, after its own arithmetic and its wraps,
  is a row of ``a``.  The worklist reads exactly those rows.
* not defined: the source itself indexes in front of row 0 or behind the last
  row.  Compiled code does not bound a computed index consistently
  (``index-tensor-out-of-bounds`` in KNOWN_GAPS.md); the worklist reads rows
  of ``a`` only, those among the rows that the source names.

No cell is declined at bind: the layout is device data, and no fact of a bind
says which class a launch is of.
"""

from __future__ import annotations

import ast
import collections
import functools
import re
from typing import Any

import pytest
import torch

from test._cute_grouped_gemm_split_sizes import _require_runtime_cuda13_sm100
from test._cute_grouped_gemm_split_sizes import _selected_config

import helion
from helion._compiler.cute import cute_mma
from helion._testing import DEVICE
from helion._testing.cute_codegen import require_cute_codegen
from helion._testing.cute_codegen import tcgen05_target
from helion._testing.cute_device_layout import device_layout_statements
from helion._testing.cute_device_layout import device_layout_table
import helion.language as hl

pytestmark = pytest.mark.cpu_only

ROWS, GROUPS, COLUMNS, DEPTH = 256, 4, 128, 128
I32, I64 = torch.int32, torch.int64
FORMS = ("offsets", "clamped_start", "split_sizes")
# (layout, row indices): a 64-bit layout that 32-bit indices narrow, and the
# two pairs in which nothing is narrowed.  The fourth pair, a 32-bit layout
# under 64-bit row indices, is no worklist.
NARROWED = (I64, I32)
TYPES = (NARROWED, (I64, I64), (I32, I32))
# No product of the device test's operands.
_UNTOUCHED = -4096.0


def _grouped(a, weights, layout, out, form: hl.constexpr, contract: hl.constexpr):
    """``out[rows] = a[rows] @ weights[g].T`` for the rows of group ``g``.
    ``layout`` holds the groups' offsets, as they are or with a start clamped
    at row 0, or the groups' sizes.  Without ``contract`` the same rows get
    ``a[rows] + g`` instead: reference mode has no CPU kernel for the
    contraction's mixed-type matmul, and runs the row statements this way."""
    m_total, k = a.shape
    groups, n, _ = weights.shape
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, tile_m, tile_n in hl.tile(
        [groups, m_total, n], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        if form == "offsets":
            start = layout[group]
            size = layout[group + 1] - start
        elif form == "clamped_start":
            raw = layout[group]
            start = torch.clamp_min(raw, 0)
            size = torch.clamp_min(
                torch.clamp_min(layout[group + 1] - raw, 0) + torch.clamp_max(raw, 0),
                0,
            )
        else:
            start = (
                torch.where(group > 0, layout[0], 0)
                + torch.where(group > 1, layout[1], 0)
                + torch.where(group > 2, layout[2], 0)
            )
            size = layout[group]
        rows = start + tile_m.index
        live = tile_m.index < size
        if contract:
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k, block_size=block_k):
                x = hl.load(a, [rows, tile_k], extra_mask=live[:, None])
                acc = torch.addmm(acc, x, weights[group, tile_n, tile_k].T)
            hl.store(out, [rows, tile_n], acc.to(out.dtype), extra_mask=live[:, None])
        else:
            moved = hl.load(a, [rows, tile_n], extra_mask=live[:, None])
            hl.store(out, [rows, tile_n], moved + group, extra_mask=live[:, None])
    return out


def _source_rows(
    form: str, layout: torch.Tensor, group: int, index_dtype: torch.dtype
) -> list[int]:
    """The row indices that the source names for ``group``: ``_grouped``'s
    own expressions of the group's start and size, of its rows and of their
    mask, run by torch on tensors of the types the kernel is bound with (the
    layout's entries without dimensions, the indices of the whole row loop in
    the kernel's index type).  torch promotes and wraps here as it does in
    the source.  An index in front of row 0 or behind the last row is no row
    of ``a``: :func:`_rows_of_a` drops it."""
    index = torch.arange(ROWS, dtype=index_dtype)
    g = torch.tensor(group)
    if form == "offsets":
        start = layout[g]
        size = layout[g + 1] - start
    elif form == "clamped_start":
        raw = layout[g]
        start = torch.clamp_min(raw, 0)
        size = torch.clamp_min(
            torch.clamp_min(layout[g + 1] - raw, 0) + torch.clamp_max(raw, 0), 0
        )
    else:
        start = (
            torch.where(g > 0, layout[0], 0)
            + torch.where(g > 1, layout[1], 0)
            + torch.where(g > 2, layout[2], 0)
        )
        size = layout[g]
    rows = start + index
    live = index < size
    assert rows.dtype == index_dtype
    return rows[live].tolist()


def _rows_of_a(indices: list[int]) -> list[int]:
    return [row for row in indices if 0 <= row < ROWS]


def _reference_rows(form: str, layout: torch.Tensor) -> list[list[int]]:
    """The rows each group stores when reference mode runs ``_grouped``'s row
    statements on the CPU (eager PyTorch over the source, its tile indices of
    32 bits whatever the index type): every element of ``a`` is 1, so a row
    that group ``g`` stores holds ``1 + g``.  For layouts whose groups name
    rows of ``a`` only, and no row twice (the caller checks both)."""
    out = torch.zeros((ROWS, COLUMNS))
    kernel = helion.kernel(
        _grouped, backend="cute", static_shapes=True, ref_mode=helion.RefMode.EAGER
    )
    kernel(
        torch.ones((ROWS, DEPTH)),
        torch.empty((GROUPS, COLUMNS, DEPTH)),
        layout,
        out,
        form,
        False,
    )
    stored = [
        torch.nonzero(out[:, 0] == 1 + group).flatten().tolist()
        for group in range(GROUPS)
    ]
    assert sum(map(len, stored)) == int(torch.count_nonzero(out[:, 0]))
    return stored


def _operands(
    form: str, layout_dtype: torch.dtype, device: object = "cpu"
) -> tuple[torch.Tensor, ...]:
    entries = GROUPS if form == "split_sizes" else GROUPS + 1
    return (
        torch.empty((ROWS, DEPTH), dtype=torch.bfloat16, device=device),
        torch.empty((GROUPS, COLUMNS, DEPTH), dtype=torch.bfloat16, device=device),
        torch.zeros(entries, dtype=layout_dtype, device=device),
        torch.empty((ROWS, COLUMNS), dtype=torch.bfloat16, device=device),
    )


def _render(form: str, layout_dtype: torch.dtype, index_dtype: torch.dtype) -> str:
    """The worklist of ``form`` under a pair of types, bound and rendered."""
    require_cute_codegen()
    kernel = helion.kernel(
        _grouped, backend="cute", static_shapes=True, index_dtype=index_dtype
    )
    with tcgen05_target():
        bound = kernel.bind((*_operands(form, layout_dtype), form, True))
        return bound.to_code(_selected_config())


@functools.cache
def _rendered(form: str, layout_dtype: torch.dtype, index_dtype: torch.dtype) -> str:
    """The worklist of ``form``, rendered once per pair of types."""
    code = _render(form, layout_dtype, index_dtype)
    assert "tcgen05_grouped_starts" in code
    return code


def _rows(entry: tuple[int, int]) -> list[int]:
    first, count = entry
    return list(range(first, first + count))


def _check_rows_of_a(
    form: str,
    layout_dtype: torch.dtype,
    index_dtype: torch.dtype,
    layouts: tuple[list[int], ...],
) -> int:
    """Every cell, of either class: the table holds the rows of ``a`` among
    those the source names.  Returns how many cells held rows."""
    code = _rendered(form, layout_dtype, index_dtype)
    held = 0
    for values in layouts:
        layout = torch.tensor(values, dtype=layout_dtype)
        table = device_layout_table(code, "layout", layout)
        assert len(table) == GROUPS
        for group, entry in enumerate(table):
            clipped = _rows_of_a(_source_rows(form, layout, group, index_dtype))
            # An empty group's first row is read by nothing.
            assert _rows(entry) == clipped or (entry[1] == 0 and not clipped), (
                form,
                values,
                group,
                entry,
                clipped[:3],
                len(clipped),
            )
            held += bool(clipped)
    return held


def _check_classes(
    form: str,
    layout_dtype: torch.dtype,
    index_dtype: torch.dtype,
    layouts: tuple[list[int], ...],
) -> collections.Counter[str]:
    """The table against the source, cell by cell and by class, and what was
    compared: the ``equal`` cells that hold rows, the cells the source does
    ``not define``, and the layouts that ``reference`` mode ran."""
    code = _rendered(form, layout_dtype, index_dtype)
    counts: collections.Counter[str] = collections.Counter()
    for values in layouts:
        layout = torch.tensor(values, dtype=layout_dtype)
        table = device_layout_table(code, "layout", layout)
        assert len(table) == GROUPS
        sources = [
            _source_rows(form, layout, group, index_dtype) for group in range(GROUPS)
        ]
        for group, (entry, source) in enumerate(zip(table, sources, strict=True)):
            cell = (form, values, group, entry, source[:3], len(source))
            # Every class: the worklist reads rows of ``a`` only.
            assert 0 <= entry[0] <= entry[0] + entry[1] <= ROWS, cell
            if source != _rows_of_a(source):
                # Not defined: the source names a row that is none of ``a``.
                counts["not defined"] += 1
                continue
            # Equal.  An empty group's first row is read by nothing.
            assert _rows(entry) == source or (entry[1] == 0 and not source), cell
            counts["equal"] += bool(source)
        # The second oracle, where it applies: reference mode's tile indices
        # have 32 bits, and it runs a layout whose every cell is equal and
        # whose groups name no row twice (its one output keeps the last
        # writer of a row).
        named = [row for source in sources for row in source]
        if (
            index_dtype is I32
            and named == _rows_of_a(named)
            and len(set(named)) == len(named)
        ):
            assert _reference_rows(form, layout) == sources, (form, values)
            counts["reference"] += 1
    return counts


# Layouts whose entries, differences and running sums all lie inside 32 bits.
# The first of each table is equal in every cell: rows of A, an empty group,
# the last row.  The others add cells the source does not define (a group
# that starts in front of row 0, runs or starts behind the last row) beside
# equal ones: a range that runs backwards, 2**31 - 1 as an end, a start and
# a size.
_OFFSETS_IN_RANGE = (
    [0, 10, 10, 250, 256],
    [-3, 5, 2**31 - 1, 7, 20],
    [300, 310, -7, -2, 256],
)
_SIZES_IN_RANGE = (
    [10, 0, 240, 6],
    [5, 2**31 - 6, 0, 1],
    [-4, 9, 3, 300],
)
# 64-bit layouts with values beyond 32 bits.  The first five offset layouts
# and the first four size layouts are equal in every cell under 32-bit row
# indices: starts of 2**32 + 3, 2**33 + 250 and -2**32 + 3 (rows 3, 250 and
# 3 on), sizes of 2**32 + 100 (100 rows), 2**32 (none) and 2**31 (none:
# negative in 32 bits), differences of -2**32 - 12 (none) and of 10 - 2**32
# (negative in 64 bits, 10 rows in 32), a size of -2**32 + 3 (3 rows).  The
# last ones hold cells the source does not define there: rows behind the
# last row from a size of 2**31 - 5, and a start of 2**31 - 1 or of
# -2**31 + 4.
_OFFSETS_BEYOND = (
    [2**32 + 3, 2**32 + 10, 2**32 + 10, 2**33 + 250, 2**33 + 254],
    [5, 2**32 + 12, 2**33 + 12, 3 * 2**32 + 112, 3 * 2**32 + 112 + 2**31],
    [-(2**32) + 3, -(2**32) + 13, 2**32 + 13, 2**32 + 20, 2**32 + 20],
    [5, 2**32 + 12, 0, 2**31, 2**31],
    [2**32 + 5, 15, 2**32 + 15, 40, 40],
    [2**32, 2**32 + 10, 2**32 + 5, 2**32 + 2**31, 2**31],
    [-(2**31), 2**31 - 1, 2**31 - 1, -(2**31), 0],
)
_SIZES_BEYOND = (
    [2**32 + 5, 10, 2**32, 2**33 + 100],
    [2**31, 2**31, 7, 2**32 + 9],
    [-(2**32) + 3, 10, 2**32 + 2**31, 2**32],
    [2**31, 2**31, 6, 2**32 + 250],
    [2**32 + 5, 2**31 - 1, 3, 4],
)


# Nine cases: each of the three layout forms the worklist's proofs match has
# statements of its own, and each of the three pairs of types renders them
# differently (a 64-bit layout under 32-bit rows, 64 bits throughout, 32 bits
# throughout).
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize(("layout_dtype", "index_dtype"), TYPES)
def test_table_holds_the_rows_of_a_that_the_source_names(
    form: str, layout_dtype: torch.dtype, index_dtype: torch.dtype
) -> None:
    """A group's rows are the rows of ``a`` among those the source names with
    its row indices, in a cell the source defines and in one it does not: a
    64-bit start of ``2**32 + 3`` names row 3 under 32-bit row indices, and
    under 64-bit ones it lies behind the last row and names no row."""
    sizes = form == "split_sizes"
    layouts = _SIZES_IN_RANGE if sizes else _OFFSETS_IN_RANGE
    if layout_dtype is I64:
        layouts += _SIZES_BEYOND if sizes else _OFFSETS_BEYOND
    assert _check_rows_of_a(form, layout_dtype, index_dtype, layouts) >= 4


# The same nine cases, by class and against reference mode.
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize(("layout_dtype", "index_dtype"), TYPES)
def test_rows_of_a_layout_inside_the_index_type(
    form: str, layout_dtype: torch.dtype, index_dtype: torch.dtype
) -> None:
    """Where every value the source computes fits the row indices' type, the
    table names the source's rows whatever the two types are."""
    layouts = _SIZES_IN_RANGE if form == "split_sizes" else _OFFSETS_IN_RANGE
    counts = _check_classes(form, layout_dtype, index_dtype, layouts)
    assert counts["equal"] and counts["not defined"]
    assert counts["reference"] == (index_dtype is I32)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("index_dtype", [I32, I64])
def test_rows_of_a_layout_beyond_the_index_type(
    form: str, index_dtype: torch.dtype
) -> None:
    """A 64-bit layout whose values leave 32 bits: under 32-bit row
    indices the source narrows a start and a size
    where they meet the indices (a clamped start after its clamps, a running
    start after its sum), and the table names those rows; under 64-bit
    indices nothing is narrowed in the source or in the table."""
    layouts = _SIZES_BEYOND if form == "split_sizes" else _OFFSETS_BEYOND
    if index_dtype is I32:
        # The table is not vacuous: 64-bit arithmetic names other rows.
        wide = torch.tensor(layouts[0], dtype=I64)
        assert _rows_of_a(_source_rows(form, wide, 0, I32)) != _rows_of_a(
            _source_rows(form, wide, 0, I64)
        )
    counts = _check_classes(form, I64, index_dtype, layouts)
    assert counts["not defined"]
    if index_dtype is I32:
        assert counts["equal"] >= 8 and counts["reference"] >= 4


def test_size_of_two_to_the_32_is_no_row_under_32_bit_row_indices() -> None:
    """Offsets of 0 and ``2**32``.  Under 32-bit row indices the source gives
    group 0 a size of 0: reference mode stores no row, and the worklist's
    table holds none.  Under 64-bit row indices the size is ``2**32``, and
    the table gives the group every row of ``a``."""
    # Reference mode binds a CuTe kernel before any render does: skip where
    # the module's other tests skip.
    require_cute_codegen()
    layout = torch.tensor([0, 2**32, 2**32, 2**32, 2**32], dtype=I64)
    nothing: list[list[int]] = [[] for _ in range(GROUPS)]
    assert [
        _source_rows("offsets", layout, group, I32) for group in range(GROUPS)
    ] == nothing
    assert _reference_rows("offsets", layout) == nothing
    narrowed = device_layout_table(_rendered("offsets", *NARROWED), "layout", layout)
    assert [rows for _, rows in narrowed] == [0] * GROUPS
    assert len(_source_rows("offsets", layout, 0, I64)) == ROWS
    wide = device_layout_table(_rendered("offsets", I64, I64), "layout", layout)
    assert wide[0] == (0, ROWS)
    assert [rows for _, rows in wide[1:]] == [0] * (GROUPS - 1)


def _statement(code: str, name: str) -> str:
    match = re.search(rf"^\s*tcgen05_grouped_{name} = (.*)$", code, re.MULTILINE)
    assert match is not None, name
    return match.group(1)


def test_only_the_definitions_that_meet_the_rows_are_narrowed() -> None:
    """Under row indices narrower than the layout only the values that meet
    the rows are narrowed, then sign-extended to the layout's type: the
    entries and their difference of an offsets layout, a split layout's size
    and its running start, a clamped start and size behind their clamps.  The
    clipping statements (a group's end, its first row, the row behind its
    last, its row count) have the text they have under row indices of the
    layout's type, where nothing is narrowed."""
    load = (
        "(layout.iterator + cutlass.Int64(tcgen05_grouped_metadata_group) * "
        "cutlass.Int64(layout.layout.stride[0])).load()"
    )
    wide = _rendered("offsets", I64, I64)
    assert _statement(wide, "raw_start") == f"cutlass.Int64({load})"
    assert _statement(wide, "raw_extent") == (
        "max(tcgen05_grouped_raw_end - tcgen05_grouped_raw_start, cutlass.Int64(0))"
    )
    narrowed = _rendered("offsets", *NARROWED)
    assert _statement(narrowed, "raw_start") == f"cutlass.Int64(cutlass.Int32({load}))"
    assert _statement(narrowed, "raw_extent") == (
        "max(cutlass.Int64(cutlass.Int32(tcgen05_grouped_raw_end - "
        "tcgen05_grouped_raw_start)), cutlass.Int64(0))"
    )
    split = _rendered("split_sizes", *NARROWED)
    assert _statement(split, "raw_split_value").startswith(
        "cutlass.Int64(cutlass.Int32((layout.iterator + "
    )
    assert _statement(split, "raw_end") == (
        "cutlass.Int64(cutlass.Int32(tcgen05_grouped_running_start + "
        "tcgen05_grouped_raw_split_value))"
    )
    clamped = _rendered("clamped_start", *NARROWED)
    assert _statement(clamped, "raw_start") == f"cutlass.Int64({load})"
    assert _statement(clamped, "source_start") == (
        "cutlass.Int64(cutlass.Int32(max(tcgen05_grouped_raw_start, cutlass.Int64(0))))"
    )
    assert _statement(clamped, "source_extent") == (
        "cutlass.Int64(cutlass.Int32(max(tcgen05_grouped_raw_extent + "
        "min(tcgen05_grouped_raw_start, cutlass.Int64(0)), cutlass.Int64(0))))"
    )
    for form in ("offsets", "split_sizes"):
        for name in ("source_end", "visible_start", "visible_end", "visible_extent"):
            assert _statement(_rendered(form, *NARROWED), name) == (
                _statement(_rendered(form, I64, I64), name)
            )
    for form in FORMS:
        for layout_dtype, index_dtype in TYPES[1:]:
            code = _rendered(form, layout_dtype, index_dtype)
            prologue = "\n".join(map(ast.unparse, device_layout_statements(code)))
            assert "tcgen05_grouped_raw_end" in prologue
            assert "(cutlass.Int32(" not in prologue
            assert "tcgen05_grouped_source_start" not in code


def test_32_bit_layout_under_64_bit_rows_is_no_worklist() -> None:
    """The fourth pair of types has no prologue to read: the planner refuses
    the worklist of a 32-bit layout whose row indices have 64 bits."""
    with pytest.raises(helion.exc.BackendUnsupported, match="worklist_nm"):
        _rendered("offsets", I32, I64)


def test_unsigned_row_indices_are_refused_before_the_prologue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The prologue takes row indices of a signed type alone, and asserts
    it.  Row indices of an unsigned type (``index_dtype=torch.uint32`` or
    ``torch.uint64``) do not reach it: the planner refuses the worklist of
    such a bind where it replaces the scalar statements of the rows, which
    it takes under no unsigned type, before any device code of the worklist
    is emitted.  A recorder around the prologue counts the one call of a
    render under signed row indices and none in a render of the same form
    and layout under each unsigned type: the refusal has one place in the
    planner, in front of the device code of every form and layout type."""
    handed: list[torch.dtype] = []
    prologue = cute_mma._emit_tcgen05_device_segments_setup

    def recorded(*args: Any, **kwargs: Any) -> None:
        handed.append(kwargs["row_dtype"])
        prologue(*args, **kwargs)

    monkeypatch.setattr(cute_mma, "_emit_tcgen05_device_segments_setup", recorded)
    layout_dtype, signed = NARROWED
    assert "tcgen05_grouped_starts" in _render("offsets", layout_dtype, signed)
    assert handed == [signed]
    for index_dtype in (torch.uint32, torch.uint64):
        with pytest.raises(
            helion.exc.BackendUnsupported,
            match="segment scalar scaffold replacement failed",
        ):
            _render("offsets", layout_dtype, index_dtype)
    assert handed == [signed]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("form", FORMS)
def test_cuda_worklist_and_generic_lowering_store_the_same_rows(form: str) -> None:
    """On the device, with 64-bit layouts whose values leave 32 bits and name
    rows inside ``a`` once narrowed: the worklist stores what the kernel's
    generic lowering stores, the products of the rows the source names, and
    leaves every other row of the output as it was."""
    _require_runtime_cuda13_sm100()
    # Entries of 2**32 and more whose low 32 bits are the rows, sizes of
    # 2**32 + n (n rows), of 2**32 (none) and of 2**31 (none: negative in 32
    # bits), holes between the groups, and sizes that are negative in 64
    # bits and rows in 32: -2**32 + 3, a difference of 10 - 2**32 (which a
    # clamped start clamps to no row first, in 64 bits).  The third offsets
    # layout starts two groups in front of row 0 in 64 bits: a clamped start
    # clamps them to row 0, the first to no row and the second to 13 rows,
    # before the indices narrow anything.
    if form == "split_sizes":
        layouts = [
            [2**32 + 5, 10, 2**32, 2**33 + 100],
            [2**31, 2**31, 7, 2**32 + 9],
            [-(2**32) + 3, 10, 2**32 + 2**31, 2**32],
        ]
    else:
        layouts = [
            [2**32 + 3, 2**32 + 10, 2**32 + 10, 2**33 + 250, 2**33 + 254],
            [5, 2**32 + 12, 2**33 + 12, 3 * 2**32 + 112, 3 * 2**32 + 112 + 2**31],
            [-(2**32) + 3, -(2**32) + 13, 2**32 + 13, 2**32 + 20, 2**32 + 20],
        ]
        if form == "offsets":
            layouts.append([2**32 + 5, 15, 2**32 + 15, 40, 40])
    generator = torch.Generator().manual_seed(11)
    # Small integers: every product is exact in either lowering.
    a = torch.randint(-3, 4, (ROWS, DEPTH), generator=generator)
    weights = torch.randint(-2, 3, (GROUPS, COLUMNS, DEPTH), generator=generator)
    # The pairing under test, whatever HELION_INDEX_DTYPE says: a 64-bit
    # layout under 32-bit row indices.
    kernel = helion.kernel(
        _grouped, backend="cute", static_shapes=True, index_dtype=I32
    )
    operands = (a.to(DEVICE, torch.bfloat16), weights.to(DEVICE, torch.bfloat16))
    bound = kernel.bind(
        (*operands, *_operands(form, I64, DEVICE)[2:], form, True),
    )
    worklist = bound.compile_config(_selected_config())
    generic = bound.compile_config(helion.Config(block_sizes=[16, 16, 16]))
    for values in layouts:
        layout = torch.tensor(values, dtype=I64, device=DEVICE)
        expected = torch.full((ROWS, COLUMNS), _UNTOUCHED, dtype=torch.bfloat16)
        for group in range(GROUPS):
            rows = _source_rows(form, layout.cpu(), group, I32)
            # The generic lowering reads and stores every row the source
            # names: none may lie outside the operands.
            assert rows == _rows_of_a(rows)
            assert (expected[rows] == _UNTOUCHED).all()
            expected[rows] = (a[rows] @ weights[group].T).to(torch.bfloat16)
        assert (expected != _UNTOUCHED).any() and (expected == _UNTOUCHED).any()
        for launch in (worklist, generic):
            out = torch.full_like(expected, _UNTOUCHED, device=DEVICE)
            launch(*operands, layout, out, form, True)
            torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)
