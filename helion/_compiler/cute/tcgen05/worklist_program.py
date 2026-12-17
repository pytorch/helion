"""The program a grouped tcgen05 worklist's epilogue runs on its accumulator.

A device-offset worklist stores ``out[offsets[g] + m, n] = acc[m, n]``.  When
the stored value is a pure, row-local program of the accumulator instead (a
gate over paired columns, an activation, a product with the tile), the
thread-local planner (``fragment_epilogue``) owns the nodes between the
contraction and the store, and the worklist's epilogue lanes compute the
program on the registers they loaded and store the result themselves
(``worklist_program_store``).

The planner's region and index machinery is the dense host's.  What differs
is where the proof stops:

* the worklist tiles its rows and columns with the contraction's own
  physical tiles, not the kernel's block sizes, so the program is first made
  global: every destination column and the source columns it reads, and the
  period at which that relation repeats over the column axis.  A tile that
  is a whole number of periods then runs the same program whatever its
  origin.  How a store's columns move from one column tile to the next is
  read off its index (``_tile_step``), and two periods of column tiles say
  what every later one repeats.  Where that period is a fixed number of
  tiles (the gate's is one) the relation is not written out for the axis,
  and planning costs the same however wide the contraction is; a store
  whose period grows with the axis (columns rotated by a share of it) is
  written out for two of its periods, at most the axis;
* which elements one lane holds is read from the TMEM load the kernel builds
  (``_tcgen05_worklist_program_runtime.lane_registers``), in either
  orientation, and the tile is covered with that pattern: every output must
  find all the elements it reads in one lane's registers, and every lane
  must have the same register program.

A store's destination is a rank-2 argument, or rows of a flat one at a place
the device reads (``Tcgen05WorklistWindow``: ``buffer[(field[i] // d) * s +
rows * pitch + columns]``, an arena whose fields another kernel lays out).
The program is the same; the lanes read the place.  The program reads the
accumulator and nothing else: it loads no tensor.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import logging
import math
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch.fx.node import Node

from ....language import tile_index
from ...compile_environment import CompileEnvironment
from ...indexing_strategy import is_block_size_index
from ..fragment_epilogue import Tcgen05EpilogueDecline
from ..fragment_epilogue import Tcgen05FragmentEpiloguePlan
from ..fragment_epilogue import Tcgen05WorklistProgram
from ..fragment_epilogue import Tcgen05WorklistRows
from ..fragment_epilogue import _BoundaryRegisterMap
from ..fragment_epilogue import _broadcast_flat
from ..fragment_epilogue import _collect_demands
from ..fragment_epilogue import _coords_from_flat
from ..fragment_epilogue import _Evaluator
from ..fragment_epilogue import _extract_worklist_regions
from ..fragment_epilogue import _Index
from ..fragment_epilogue import _interpret_index
from ..fragment_epilogue import _is_iota
from ..fragment_epilogue import _logical_index_value
from ..fragment_epilogue import _mul
from ..fragment_epilogue import _node_inputs
from ..fragment_epilogue import _pointwise_operands
from ..fragment_epilogue import _Region
from ..fragment_epilogue import _shape
from ..fragment_epilogue import _SourceSubtileProgram
from ..fragment_epilogue import _uniform_block_ids
from ..fragment_epilogue import _UnsupportedFragment
from ..fragment_epilogue import _value_flat
from ..fragment_epilogue import worklist_columns
from ..fragment_epilogue import worklist_subscripts
from ..fragment_epilogue import worklist_window
from ..tcgen05_constants import TCGEN05_WORKLIST_PROGRAM_DIVISION_INSTRUCTIONS
from ..tcgen05_constants import TCGEN05_WORKLIST_PROGRAM_LIBRARY_CALL_INSTRUCTIONS
from ..tcgen05_constants import TCGEN05_WORKLIST_PROGRAM_OPERATOR_INSTRUCTIONS

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ....runtime.config import Config
    from ...device_ir import GraphInfo
    from ...inductor_lowering import CodegenState

log = logging.getLogger(__name__)

# Capability marker (see the note in ``block_scaled_row_prefix``): kernels
# outside this repository read it by module and name before they write a
# device-offset worklist whose stores are programs of its accumulator (one
# store or several), and keep their own kernels when it is missing or not 1.
GROUPED_WORKLIST_PROGRAM_ABI = 1
# The same for worklists whose program stores into rows of a flat buffer at a
# place the device reads (``Tcgen05WorklistWindow``).
GROUPED_WORKLIST_WINDOW_ABI = 1
# The same kind of marker for the epilogue warp groups of such a worklist
# (``tcgen05_epi_warp_groups`` above 1: group ``g`` of four epilogue warps
# computes and stores every G-th subtile): kernels outside this repository
# name the key only where it is 1.
GROUPED_WORKLIST_PROGRAM_WARP_GROUPS = 1
# And for the form of the lanes' subtile loop
# (``tcgen05_worklist_program_subtiles``: unrolled or looped).
GROUPED_WORKLIST_PROGRAM_SUBTILES = 1
# And for the panel of column tiles of an M,N worklist whose program stores
# into callers' tensors (a destination, a window of a flat buffer): the
# launch guard keeps them apart from what the launch loads, and a config may
# then name the panel (``tcgen05_l2_swizzle_size``) and, with the panel, the
# mixed order of its row tiles (``tcgen05_grouped_mixed_rows``).
GROUPED_WORKLIST_GUARDED_PROGRAM = 1

Offsets = tuple[tuple[int, int], ...]
# What a binding keeps of one tile: the plans of its stores, or the decline.
_Planned = tuple[
    tuple[Tcgen05FragmentEpiloguePlan, ...] | None, Tcgen05EpilogueDecline | None
]

# The operators of a program a math library routine computes (``cute.math``:
# a range reduction, the function's own instructions and its fixups, some
# behind branches): tens of instructions an output, where an add, a multiply,
# a division, a clamp or a cast is one.  A sigmoid is its ``exp``.
_LIBRARY_CALLS: frozenset[object] = frozenset(
    {
        torch.ops.aten.exp.default,
        torch.ops.aten.exp2.default,
        torch.ops.aten.expm1.default,
        torch.ops.aten.log.default,
        torch.ops.aten.log2.default,
        torch.ops.aten.log10.default,
        torch.ops.aten.log1p.default,
        torch.ops.aten.sigmoid.default,
        torch.ops.aten.erf.default,
        torch.ops.aten.erfc.default,
        torch.ops.aten.sin.default,
        torch.ops.aten.cos.default,
        torch.ops.aten.tan.default,
        torch.ops.aten.asin.default,
        torch.ops.aten.acos.default,
        torch.ops.aten.atan.default,
        torch.ops.aten.sinh.default,
        torch.ops.aten.cosh.default,
        torch.ops.aten.tanh.default,
        torch.ops.aten.asinh.default,
        torch.ops.aten.acosh.default,
        torch.ops.aten.atanh.default,
    }
)


def program_library_calls(nodes: Collection[Node]) -> int:
    """The math library calls one output of a program pays.

    ``nodes`` are the nodes the planner owns between the contraction and the
    program's stores: an elementwise program evaluates each once an output.
    The worklist's seeds read the count
    (``TCGEN05_WORKLIST_PROGRAM_EXPENSIVE_LIBRARY_CALLS``).
    """
    return sum(node.target in _LIBRARY_CALLS for node in nodes)


# The operators of a program that divide: a reciprocal's refinement and the
# test for its slow path (``cute_exact_division``), or the scaled reciprocal
# of the approximate form.
_DIVISIONS: frozenset[object] = frozenset(
    {
        torch.ops.aten.div.Tensor,
        torch.ops.aten.div.Scalar,
        torch.ops.aten.reciprocal.default,
    }
)


def program_instructions(nodes: Collection[Node]) -> int:
    """The instructions one output of a program is estimated to pay.

    ``nodes`` are the nodes the planner owns between the contraction and the
    program's stores, as for ``program_library_calls``.  Every node with a
    floating-point value is charged: a math library call and a division
    their constants, and any other one the operator's, whether it emits an
    instruction (a multiply, a clamp, a cast) or none of its own (a view of
    the accumulator, an element of a split, a literal).  Nodes with integer
    values (the subscripts, their arithmetic) are
    the kernel's addressing and are not charged.  The estimate is thus a
    measure of the program as its source writes it, and runs about half
    again above what the assembler emits: of the gates the comments of the
    constants measure, the one of an exponential is estimated at 57 for
    about 35 instructions an output and the one of two ``tanh`` at 92 for
    61.  It is only compared with thresholds stated in the same unit: it
    decides the form of the lanes' subtile loop where a config names none
    (``tcgen05_worklist_program_looped``), and which programs have their
    forms seeded.
    """
    total = 0
    for node in nodes:
        if node.op != "call_function":
            continue
        value = node.meta.get("val")
        if not isinstance(value, torch.Tensor) or not value.dtype.is_floating_point:
            continue
        if node.target in _LIBRARY_CALLS:
            total += TCGEN05_WORKLIST_PROGRAM_LIBRARY_CALL_INSTRUCTIONS
        elif node.target in _DIVISIONS:
            total += TCGEN05_WORKLIST_PROGRAM_DIVISION_INSTRUCTIONS
        else:
            total += TCGEN05_WORKLIST_PROGRAM_OPERATOR_INSTRUCTIONS
    return total


@functools.lru_cache(maxsize=32)
def query_lane_registers(
    setup: tuple[str, ...],
    tiled_mma: str,
    epi_tile: str,
    load_atom: str,
    tile_shape: tuple[int, int],
) -> tuple[Offsets, tuple[int, int]]:
    """The register offsets of an epilogue lane of the kernel being built.

    ``setup`` is the kernel's own statements that bind its tiled MMA, its
    epilogue tile and its TMEM load atom to the names given: they are run on
    the CPU, without compiling or launching anything, and the load they
    describe is asked (``lane_registers``).
    """
    import cutlass
    import cutlass.cute as cute
    from cutlass.utils.gemm.sm100 import transform_partitioned_tensor_layout

    from .._mlir_compat import ir
    from .._tcgen05_worklist_program_runtime import lane_registers

    namespace: dict[str, object] = {"cute": cute, "cutlass": cutlass}
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            for line in setup:
                exec(line, namespace)
            mma = cast("cute.TiledMma", namespace[tiled_mma])
            tile = cast("cute.Tile", namespace[epi_tile])
            accumulator = mma.make_fragment_C(
                cute.append(mma.partition_shape_C(tile_shape), 1)
            )
            tacc = transform_partitioned_tensor_layout(
                cute.make_tensor(
                    cute.make_ptr(
                        cutlass.Float32, 0, cute.AddressSpace.tmem, assumed_align=16
                    ),
                    accumulator.layout,
                )
            )
            copy = cute.nvgpu.tcgen05.make_tmem_copy(
                namespace[load_atom],
                cute.flat_divide(tacc, tile)[(None, None, 0, 0, 0)],
            )
            found = lane_registers(mma, copy, tile_shape, tile)
    if found is None:
        raise _UnsupportedFragment(
            "C-RESIDENCY",
            f"the TMEM load of a {tile_shape[0]}x{tile_shape[1]} tile does not "
            "give every residency subtile one register layout",
        )
    return found


# What a lane of a two-CTA worklist's TMEM load holds, by orientation, in
# (row, column) of the contraction's tile from the lane's first register: 32
# consecutive columns of one row (M,N), and four rows of the tile, eight
# apart, over eight of its columns (N,M; the tile's rows are the kernel's
# columns).  The plan of a configuration asks the kernel it is rendered into
# (``query_lane_registers``), which also covers the worklists these two do
# not describe.  The tables answer before a configuration exists, when the
# compiler decides whether a worklist can run the program at all
# (``worklist_program_tiles``).
_MN_LANE: Offsets = tuple((0, column) for column in range(32))
_NM_LANE: Offsets = tuple(
    (
        16 * (register // 16) + 8 * (register % 4 // 2),
        8 * (register % 16 // 4) + register % 2,
    )
    for register in range(32)
)
# The physical column tiles of a worklist, by orientation: the two CTAs' (or
# the one CTA's) rows of an N,M tile, the MMA widths of an M,N one.
_NM_COLUMN_TILES = (256, 128)
# The most columns a physical tile has in either orientation.  A program
# whose relation repeats only with the whole column axis runs on a tile that
# holds the axis: no contraction of more columns has one.
_WIDEST_PHYSICAL_TILE = 256


def canonical_lane_registers(transposed: bool) -> Offsets:
    """The registers of a lane of a two-CTA worklist's TMEM load."""
    return _NM_LANE if transposed else _MN_LANE


def worklist_program_tiles(
    graphs: Sequence[GraphInfo],
    anchor: Node,
    rows: Tcgen05WorklistRows,
    *,
    config: Config,
    source_columns: int,
    mn_column_tiles: Sequence[int],
    declines: list[Tcgen05EpilogueDecline] | None = None,
) -> frozenset[tuple[bool, int]]:
    """The (transposed, physical column tile) pairs whose lanes can run the
    program, on the canonical lane of each orientation.

    One lane pattern of each orientation is planned: a tile of more rows, or
    of more whole patterns, repeats it.  An empty result says no worklist
    runs this program, and ``declines`` then holds why.
    """
    found: set[tuple[bool, int]] = set()
    refused: list[Tcgen05EpilogueDecline] = []
    for transposed, tiles in ((True, _NM_COLUMN_TILES), (False, mn_column_tiles)):
        for columns in tiles:
            if (
                plan_worklist_program(
                    graphs,
                    anchor,
                    rows,
                    config=config,
                    transposed=transposed,
                    tile_shape=(columns, 32) if transposed else (1, columns),
                    registers=(canonical_lane_registers(transposed), (0, 0)),
                    source_columns=source_columns,
                    declines=refused,
                )
                is not None
            ):
                found.add((transposed, columns))
    if not found and declines is not None:
        declines.extend(refused[:1])
    return frozenset(found)


@functools.lru_cache(maxsize=32)
def _tile_owners(
    offsets: Offsets, tile_shape: tuple[int, int]
) -> tuple[dict[tuple[int, int], tuple[int, int]], tuple[tuple[int, int], ...]]:
    """Cover the tile with lanes: element -> (lane fragment, register).

    Every lane fragment is ``offsets`` placed at the element of its first
    register, and every element is in exactly one.  The offsets are not
    negative and start at (0, 0), so the first element in row-major order
    that no fragment holds yet is the first register of the next one: the
    cover is unique, and found in one pass.
    """
    rows, columns = tile_shape
    if not offsets or offsets[0] != (0, 0) or min(min(pair) for pair in offsets) < 0:
        raise _UnsupportedFragment(
            "C-RESIDENCY", "a lane's registers do not start at its first element"
        )
    owners: dict[tuple[int, int], tuple[int, int]] = {}
    bases: list[tuple[int, int]] = []
    for row in range(rows):
        for column in range(columns):
            if (row, column) in owners:
                continue
            for register, (row_offset, column_offset) in enumerate(offsets):
                element = (row + row_offset, column + column_offset)
                if (
                    element[0] >= rows
                    or element[1] >= columns
                    or owners.setdefault(element, (len(bases), register))
                    != (len(bases), register)
                ):
                    raise _UnsupportedFragment(
                        "C-RESIDENCY",
                        f"the lanes' registers do not cover a {rows}x{columns} tile",
                    )
            bases.append((row, column))
    return owners, tuple(bases)


def _local_program(
    region_value: Node,
    demands: Sequence[tuple[Node, _Index]],
    *,
    rows: int,
    columns: int,
    destination_columns: int,
) -> list[tuple[int, ...]]:
    """Per destination column of the kernel's tile, the source column of every
    accumulator element the value reads; each element is in the output's row."""
    result: list[tuple[int, ...]] = []
    row_symbol = _Index.variable("row", rows - 1).semantic
    plans = []
    for _boundary, index in demands:
        row_coord, column_coord = _coords_from_flat(index, [rows, columns])
        # A row the index reduces to, and a column free of it, need no row to
        # be tried; anything else is tried on every row.
        symbolic = (
            row_coord.semantic == row_symbol
            and row_symbol not in column_coord.semantic.free_symbols
        )
        plans.append((index.compile(), symbolic))
    variables = {"row": 0, "column": 0}
    for column in range(destination_columns):
        variables["column"] = column
        sources: list[int] = []
        for evaluate, symbolic in plans:
            found: set[int] = set()
            for row in (0,) if symbolic else range(rows):
                variables["row"] = row
                flat = evaluate(variables)
                if not 0 <= flat < rows * columns or flat // columns != row:
                    raise _UnsupportedFragment(
                        "C-RESIDENCY",
                        f"output element ({row}, {column}) reads the accumulator "
                        "of another row",
                        region_value,
                    )
                found.add(flat % columns)
            if len(found) != 1:
                raise _UnsupportedFragment(
                    "C-RESIDENCY",
                    f"output column {column} reads accumulator columns that "
                    "depend on the row",
                    region_value,
                )
            sources.append(found.pop())
        result.append(tuple(sources))
    return result


class _NoTileStep(Exception):
    """An index with a term that has no fixed step from a tile to the next."""


def _tile_step(index: _Index, variable: str = "tile") -> tuple[int, int]:
    """How an index moves with one of its variables: ``(period, shift)`` such
    that the index at ``variable + period`` is the index at ``variable``
    plus ``shift``, whatever the variable and the others are.

    Every term of the index grammar (``_interpret_index``) has such a pair,
    found from the pairs of its parts.  A constant and another variable
    repeat at once, without a shift, and the variable itself shifts by one.
    A sum has the least common period of its terms and the sum of what they
    shift by over it.  A product with a constant scales the shift, and a
    product of parts that all repeat without a shift repeats with them.  A
    quotient by a positive constant ``d`` repeats once its dividend has
    moved by a multiple of ``d``, which takes ``d / gcd(d, shift)`` periods
    of the dividend, and the remainder of that division then repeats
    without a shift.  The one term without a pair is a product of two parts
    that change with the tile, one of which shifts (or a division by
    anything but a positive constant): ``_NoTileStep``.
    """
    # (the value of a constant term or None, the period, the shift)
    Step = tuple[int | None, int, int]

    class Variables(dict[str, Step]):
        def __missing__(self, name: str) -> Step:
            return (None, 1, 0)

    def constant(value: int) -> Step:
        return (value, 1, 0)

    def add(parts: tuple[Step, ...]) -> Step:
        if all(part[0] is not None for part in parts):
            return (sum(cast("int", part[0]) for part in parts), 1, 0)
        period = math.lcm(*(part[1] for part in parts))
        return (None, period, sum(part[2] * (period // part[1]) for part in parts))

    def multiply(parts: tuple[Step, ...]) -> Step:
        factor = math.prod(part[0] for part in parts if part[0] is not None)
        moving = [part for part in parts if part[0] is None]
        if not moving:
            return (factor, 1, 0)
        if len(moving) == 1:
            return (None, moving[0][1], factor * moving[0][2])
        if any(part[2] for part in moving):
            raise _NoTileStep
        return (None, math.lcm(*(part[1] for part in moving)), 0)

    def divided(dividend: Step, divisor: Step) -> tuple[int, int, int]:
        """The divisor, and the dividend's periods and shift over which the
        quotient repeats."""
        value = divisor[0]
        if value is None or value <= 0:
            raise _NoTileStep
        _constant, period, shift = dividend
        turns = value // math.gcd(value, abs(shift)) if shift else 1
        return value, period * turns, shift * turns

    def floor_divide(dividend: Step, divisor: Step) -> Step:
        value, period, shift = divided(dividend, divisor)
        if dividend[0] is not None:
            return (dividend[0] // value, 1, 0)
        return (None, period, shift // value)

    def modulo(dividend: Step, divisor: Step) -> Step:
        value, period, _shift = divided(dividend, divisor)
        if dividend[0] is not None:
            return (dividend[0] % value, 1, 0)
        return (None, period, 0)

    _constant, period, shift = _interpret_index(
        index.semantic,
        Variables({variable: (None, 1, 1)}),
        constant=constant,
        add=add,
        multiply=multiply,
        floor_divide=floor_divide,
        modulo=modulo,
    )
    return period, shift


@dataclasses.dataclass(frozen=True)
class _Placed:
    """Where a store puts the columns of its value, column tile by column
    tile: ``columns[r][o]`` is the destination column of value column ``o``
    in tile ``r``, for one period of column tiles (or for every tile, where
    the axis has fewer), and tile ``r + k * len(columns)`` stores that column
    ``k * shift`` columns on (``_tile_step``)."""

    columns: tuple[tuple[int, ...], ...]
    shift: int


def _destination_columns(
    store: Node,
    value_shape: Sequence[int],
    *,
    tiles: int,
    tile_columns: int,
    n_block_id: int,
    config: Config,
) -> _Placed:
    """The destination column of every (column tile, value column)."""
    env = CompileEnvironment.current()
    _row, column = cast("tuple[object, object]", worklist_subscripts(store))
    column_value = column.meta.get("val") if isinstance(column, Node) else column
    if is_block_size_index(column_value):
        if value_shape[-1] != tile_columns:
            raise _UnsupportedFragment(
                "E-STORE", "the column tile stores a value of another width", store
            )
        return _Placed((tuple(range(tile_columns)),), tile_columns)
    assert isinstance(column, Node)
    tile_origin = _mul(_Index.variable("tile", max(tiles - 1, 0)), tile_columns)
    index = _logical_index_value(
        column,
        _broadcast_flat(_value_flat(value_shape), value_shape, _shape(column, config)),
        config=config,
        tile_origins={env.canonical_block_id(n_block_id): tile_origin},
    )
    if any(str(symbol) == "row" for symbol in index.semantic.free_symbols):
        raise _UnsupportedFragment(
            "E-STORE", "the store's columns depend on the row", column
        )
    try:
        period, shift = _tile_step(index)
    except _NoTileStep:
        raise _UnsupportedFragment(
            "E-STORE",
            "the store's columns have no fixed step from one column tile to the "
            "next (a product of two terms that change with the tile)",
            column,
        ) from None
    evaluate = index.compile()
    variables = {"row": 0, "column": 0, "tile": 0}
    # Two periods of tiles are evaluated: the second is the first, shifted.
    placed: list[tuple[int, ...]] = []
    for tile in range(min(tiles, 2 * period)):
        variables["tile"] = tile
        columns: list[int] = []
        for offset in range(value_shape[-1]):
            variables["column"] = offset
            columns.append(evaluate(variables))
        placed.append(tuple(columns))
    assert all(
        later == tuple(column + shift for column in first)
        for first, later in zip(placed, placed[period:], strict=False)
    ), "the index does not move by its step"
    return _Placed(tuple(placed[:period]), shift)


def _run_holds(run: tuple[int, int, int], column: int) -> bool:
    """Whether ``column`` is one of a run's: ``(first, step, count)`` is
    ``count`` columns from ``first``, ``step`` apart."""
    first, step, count = run
    if count == 1 or step == 0:
        return column == first
    turn, rest = divmod(column - first, step)
    return rest == 0 and 0 <= turn < count


def _runs_meet(one: tuple[int, int, int], other: tuple[int, int, int]) -> bool:
    """Whether two runs of columns share a column: integers ``i`` below the
    one's count and ``j`` below the other's with ``a + i s == b + j t``."""
    (a, s, n), (b, t, m) = one, other
    if n == 1 or s == 0:
        return _run_holds(other, a)
    if m == 1 or t == 0:
        return _run_holds(one, b)
    common = math.gcd(s, t)
    if (b - a) % common:
        return False
    # Every solution: i = i0 + k |t'| and j = j0 + k u for an integer k,
    # with s' = s / common, t' = t / common and u = s' or its negative.
    step_i = abs(t // common)
    i0 = (
        ((b - a) // common) * pow(s // common, -1, step_i) % step_i if step_i > 1 else 0
    )
    j0 = (a + i0 * s - b) // t
    step_j = (s // common) * (1 if t > 0 else -1)
    # 0 <= i0 + k step_i < n
    low, high = 0, (n - 1 - i0) // step_i
    # 0 <= j0 + k step_j < m
    if step_j > 0:
        low = max(low, -(j0 // step_j))
        high = min(high, (m - 1 - j0) // step_j)
    else:
        low = max(low, -((m - 1 - j0) // -step_j))
        high = min(high, j0 // -step_j)
    return low <= high


@dataclasses.dataclass(frozen=True)
class _Columns:
    """The destination columns a store writes, over the whole column axis,
    as runs: ``(first, step, count)`` is ``count`` columns from ``first``,
    ``step`` apart, the columns of one value column in the tiles a period of
    column tiles apart.  ``places[i]`` is the first column tile and the
    value column of run ``i``, and ``period`` the tiles of a period."""

    runs: tuple[tuple[int, int, int], ...]
    places: tuple[tuple[int, int], ...]
    period: int

    @staticmethod
    def of(placed: _Placed, tiles: int) -> _Columns:
        period = len(placed.columns)
        runs = []
        places = []
        for tile, columns in enumerate(placed.columns):
            count = (tiles - tile + period - 1) // period
            for offset, column in enumerate(columns):
                runs.append((column, placed.shift, count))
                places.append((tile, offset))
        return _Columns(tuple(runs), tuple(places), period)

    def bounds(self) -> tuple[int, int]:
        """The first and the last column written."""
        ends = [
            end
            for first, step, count in self.runs
            for end in (first, first + (count - 1) * step)
        ]
        return min(ends), max(ends)

    def meets(self, other: _Columns) -> bool:
        """Whether a column of this store is one of ``other``'s."""
        steps = {step for _first, step, count in (*self.runs, *other.runs) if count > 1}
        if len(steps) == 1 and (step := abs(next(iter(steps)))) > 0:
            # Runs of one step meet only where their columns leave the same
            # remainder.
            mine: dict[int, list[tuple[int, int, int]]] = {}
            for run in self.runs:
                mine.setdefault(run[0] % step, []).append(run)
            return any(
                _runs_meet(run, theirs)
                for theirs in other.runs
                for run in mine.get(theirs[0] % step, ())
            )
        return any(
            _runs_meet(run, theirs) for run in self.runs for theirs in other.runs
        )

    def first_fault(
        self, destination_columns: int, *, after: int
    ) -> tuple[int, int, int] | None:
        """The first (column tile, value column) from tile ``after`` on, in
        the order the tiles store, whose column lies outside the
        ``destination_columns`` or was stored by an earlier one; with that
        column.  ``after`` is at least two periods of tiles: every pair of
        tiles less than two periods apart has been written out, and what is
        asked here is what the runs say of the tiles behind them."""
        faults: list[tuple[int, int, int]] = []

        def fault(index: int, turn: int) -> None:
            tile, offset = self.places[index]
            first, step, _count = self.runs[index]
            if tile + turn * self.period >= after:
                faults.append((tile + turn * self.period, offset, first + turn * step))

        by_rest: dict[int, list[int]] = {}
        for index, (first, step, count) in enumerate(self.runs):
            if count == 1 or step == 0:
                continue
            # The first turn at which the run leaves the destination.
            leaves = (
                -((first - destination_columns) // step)
                if step > 0
                else first // -step + 1
            )
            if max(leaves, 0) < count:
                fault(index, max(leaves, 0))
            by_rest.setdefault(first % abs(step), []).append(index)
        for indices in by_rest.values():
            for one in indices:
                for other in indices:
                    (a, step, n), (b, _step, _m) = self.runs[one], self.runs[other]
                    turns = (b - a) // step
                    # Run ``one`` stores at its turn ``turns`` what ``other``
                    # stored at its first: their earliest such pair.
                    if 0 < turns < n:
                        fault(one, turns)
        return min(faults, default=None)


def _cells(
    relation: Mapping[int, tuple[int, ...]],
    source_columns: int,
    destination_columns: int,
) -> tuple[int, int, tuple[int, ...]]:
    """The cells of the global column relation: (source period, destination
    step, the destination columns of the first cell).

    ``relation[d]`` is the source columns of destination column ``d``, for
    every column the store writes out of the ``destination_columns``.  A
    cell is ``p`` source columns that the destination columns reading them
    read nothing else of.  The result is the smallest ``p`` whose cells are
    all the first one moved: cell ``c`` is read by the destination columns of
    the first cell ``c * q`` further on.  The destination columns of a cell
    need not be adjacent: a store may write the two halves of a tensor, or
    every other packet of it.  The whole axis is always one such cell.
    """
    written = sorted(relation)
    for period in range(1, source_columns + 1):
        if source_columns % period:
            continue
        members: dict[int, list[int]] = {}
        for column in written:
            sources = relation[column]
            cell = min(sources) // period
            if max(sources) // period != cell:
                break
            members.setdefault(cell, []).append(column)
        else:
            first = members.get(0)
            if first is None:
                continue
            count = source_columns // period
            if count == 1:
                return period, destination_columns, tuple(first)
            second = members.get(1)
            if second is None or second[0] <= first[0]:
                continue
            step = second[0] - first[0]
            if all(
                members.get(cell) == [column + cell * step for column in first]
                and all(
                    relation.get(column + cell * step)
                    == tuple(source + cell * period for source in relation[column])
                    for column in first
                )
                for cell in range(1, count)
            ):
                return period, step, tuple(first)
    raise AssertionError("the whole column axis is one cell")


def plan_worklist_program(
    graphs: Sequence[GraphInfo],
    anchor: Node,
    rows: Tcgen05WorklistRows,
    *,
    config: Config,
    transposed: bool,
    tile_shape: tuple[int, int],
    registers: tuple[Offsets, tuple[int, int]],
    source_columns: int,
    declines: list[Tcgen05EpilogueDecline] | None = None,
) -> tuple[Tcgen05FragmentEpiloguePlan, ...] | None:
    """The register program of every store of one configuration's tile, in
    the kernel's order, or None with the reason appended to ``declines``.

    ``tile_shape`` is the contraction's physical tile and ``registers`` what
    one lane of its TMEM load holds; ``transposed`` says the physical rows
    are the kernel's columns (the N,M orientation).

    A plan reads the graphs, the kernel's block sizes and the tile, nothing
    else of a config, and it names the nodes of the graphs it was made on,
    so no plan is kept.  Each is asked for once: by the proof that a
    worklist can run the program, for each physical tile, on the binding's
    graphs (``worklist_program_tiles``, whose answer the binding keeps by
    the program's text), and by a render for the tile of its configuration,
    on its own copies of them.
    """
    planned, decline = _plan_stores(
        graphs,
        anchor,
        rows,
        config=config,
        transposed=transposed,
        tile_shape=tile_shape,
        registers=registers,
        source_columns=source_columns,
    )
    if decline is not None and declines is not None:
        declines.append(decline)
    return planned


def _plan_stores(
    graphs: Sequence[GraphInfo],
    anchor: Node,
    rows: Tcgen05WorklistRows,
    *,
    config: Config,
    transposed: bool,
    tile_shape: tuple[int, int],
    registers: tuple[Offsets, tuple[int, int]],
    source_columns: int,
) -> _Planned:
    """``plan_worklist_program``, computed: the plans, or the decline."""
    try:
        regions = _extract_worklist_regions(graphs, anchor, rows)
        planned = [
            _plan(
                region,
                anchor,
                rows,
                config=config,
                transposed=transposed,
                tile_shape=tile_shape,
                registers=registers,
                source_columns=source_columns,
            )
            for region in regions
        ]
        # Stores into one tensor write different columns: the lanes issue a
        # tile's stores in the order of the plans, not of the columns.  (Two
        # tensors share no element: ``_extract_worklist_regions``.)
        for index, (region, (_plan_a, written)) in enumerate(
            zip(regions, planned, strict=True)
        ):
            for other, (_plan_b, earlier) in zip(
                regions[:index], planned[:index], strict=True
            ):
                if (
                    cast("Node", region.store.args[0]).meta["val"]
                    is not cast("Node", other.store.args[0]).meta["val"]
                ):
                    continue
                mine, theirs = (
                    worklist_window(region.store),
                    worklist_window(other.store),
                )
                if (
                    mine is not None
                    and theirs is not None
                    and not mine.same_place(theirs)
                ):
                    # Positions the device reads: nothing says the rows of
                    # one are not the rows of the other.
                    raise _UnsupportedFragment(
                        "E-ALIAS",
                        "two stores of the program write windows of one buffer "
                        "at places of their own",
                        region.store,
                    )
                if written.meets(earlier):
                    raise _UnsupportedFragment(
                        "E-STORE",
                        "two stores of the program write the same columns",
                        region.store,
                    )
        return tuple(plan for plan, _written in planned), None
    except _UnsupportedFragment as error:
        decline = error.decline(anchor)
    log.debug("worklist program refused for %s: %s", tile_shape, decline)
    return None, decline


def _plan(
    region: _Region,
    anchor: Node,
    rows: Tcgen05WorklistRows,
    *,
    config: Config,
    transposed: bool,
    tile_shape: tuple[int, int],
    registers: tuple[Offsets, tuple[int, int]],
    source_columns: int,
) -> tuple[Tcgen05FragmentEpiloguePlan, _Columns]:
    """The plan of one store, and the destination columns it writes."""
    env = CompileEnvironment.current()
    tile_rows = env.block_sizes[rows.m_block_id].from_config(config)
    tile_columns = env.block_sizes[rows.n_block_id].from_config(config)
    value_shape = _shape(region.value, config)
    if (
        not isinstance(tile_rows, int)
        or not isinstance(tile_columns, int)
        or len(value_shape) != 2
        or value_shape[0] != tile_rows
        or value_shape[1] <= 0
    ):
        raise _UnsupportedFragment(
            "C-RESIDENCY",
            f"the stored value {value_shape} does not have the rows of the "
            "contraction's tile",
            region.value,
        )
    for boundary in region.boundaries:
        value = boundary.meta.get("val")
        if not isinstance(value, torch.Tensor) or value.dtype is not torch.float32:
            raise _UnsupportedFragment(
                "E-NODE", "the accumulator is not a float32 tensor", boundary
            )
        if _shape(boundary, config) != [tile_rows, tile_columns]:
            raise _UnsupportedFragment(
                "C-RESIDENCY",
                f"the program reads an accumulator tile {_shape(boundary, config)}, "
                f"not the contraction's {tile_rows}x{tile_columns}",
                boundary,
            )
    output_node = region.store.args[0]
    assert isinstance(output_node, Node)
    _refuse_coordinates(region.value, output_node, region.owned, region.boundaries)
    destination_columns = worklist_columns(region.store)
    if (
        not isinstance(destination_columns, int)
        or destination_columns <= 0
        or source_columns % tile_columns
    ):
        raise _UnsupportedFragment(
            "C-RESIDENCY",
            f"column tiles of {tile_columns} do not divide the contraction's "
            f"{source_columns} columns, or the destination's are not static",
            region.store,
        )
    if destination_columns > 2**31 - 1:
        # The lanes compute a destination column in ``cutlass.Int32``: a
        # lane's first one (``worklist_program_store._lane_column``) and
        # every output's from it (``_LaneStore.output_column``).  A column
        # a store writes lies below its destination's count (the relation
        # below), so the count bounds them all.
        raise _UnsupportedFragment(
            "E-LIMIT",
            f"a store of the program into rows of {destination_columns} "
            "columns: the lanes compute a destination column in Int32 (64-bit "
            "column arithmetic is not built)",
            region.store,
        )

    # The program of the kernel's own tile, then of the whole column axis.
    output_flat = _value_flat(value_shape)
    demands = tuple(
        sorted(
            _collect_demands(region.value, output_flat, region=region, config=config),
            key=lambda item: (item[0].name, str(item[1].semantic)),
        )
    )
    if not demands:
        raise _UnsupportedFragment(
            "E-REGION", "the stored value does not read the accumulator", region.value
        )
    local = _local_program(
        region.value,
        demands,
        rows=tile_rows,
        columns=tile_columns,
        destination_columns=value_shape[1],
    )
    tiles = source_columns // tile_columns
    placed = _destination_columns(
        region.store,
        value_shape,
        tiles=tiles,
        tile_columns=tile_columns,
        n_block_id=rows.n_block_id,
        config=config,
    )
    period_tiles = len(placed.columns)
    # The relation is written out for the whole axis where that is short:
    # two periods of column tiles at most, or no more columns than a
    # physical tile can hold.  Of a longer axis it is written out for two
    # periods; every later one repeats them ``placed.shift`` columns on.
    whole = tiles <= 2 * period_tiles or source_columns <= _WIDEST_PHYSICAL_TILE
    written_tiles = tiles if whole else 2 * period_tiles
    written_out = written_tiles * tile_columns

    def stored_twice(tile: int, offset: int, column: int) -> _UnsupportedFragment:
        return _UnsupportedFragment(
            "E-STORE",
            f"value column {offset} of column tile {tile} is stored at "
            f"column {column}, outside the destination or twice",
            region.store,
        )

    relation: dict[int, tuple[int, ...]] = {}
    # The element of the stored value (a column of it, over the whole axis)
    # that every destination column holds.
    elements: dict[int, int] = {}
    for tile in range(written_tiles):
        turn, residue = divmod(tile, period_tiles)
        for offset, sources in enumerate(local):
            column = placed.columns[residue][offset] + turn * placed.shift
            if not 0 <= column < destination_columns or column in relation:
                raise stored_twice(tile, offset, column)
            relation[column] = tuple(tile * tile_columns + source for source in sources)
            elements[column] = tile * value_shape[1] + offset
    written = _Columns.of(placed, tiles)
    fault = written.first_fault(destination_columns, after=written_tiles)
    if fault is not None:
        raise stored_twice(*fault)
    source_period, destination_step, first_cell = _cells(
        relation, written_out, destination_columns
    )
    if not whole and (
        (period_tiles * tile_columns) % source_period or source_columns % source_period
    ):
        # No cell of the two periods is a cell of every later one: the axis
        # is one cell, as ``_cells`` says of any relation.
        source_period = source_columns

    # The contraction's tile, in the kernel's rows and columns.
    physical_rows, physical_columns = (
        (tile_shape[1], tile_shape[0]) if transposed else tile_shape
    )
    if physical_columns % source_period:
        raise _UnsupportedFragment(
            "C-RESIDENCY",
            f"tiles of {physical_columns} columns split the program, which "
            f"repeats every {source_period} columns",
            region.value,
        )
    offsets, _step = registers
    owners, bases = _tile_owners(offsets, tile_shape)
    # Whether the value's elements step with the cells, as its sources and
    # destination columns do: then an output is the same element of the
    # value in every tile.
    value_step = len(first_cell)
    stepping = all(
        elements[column + cell * destination_step]
        == cast("int", elements[column]) + cell * value_step
        for column in first_cell
        for cell in range(1, written_out // source_period)
    )
    # lane -> (the registers of its operands, its row, its destination
    # column, its first source column, its element of the value) of every
    # output
    outputs: dict[int, list[tuple[tuple[int, ...], int, int, int, int]]] = {}
    for cell in range(physical_columns // source_period):
        for first_column in first_cell:
            column = first_column + cell * destination_step
            sources = tuple(
                source + cell * source_period
                for source in cast("tuple[int, ...]", relation[first_column])
            )
            for row in range(physical_rows):
                slots = [
                    owners[(source, row) if transposed else (row, source)]
                    for source in sources
                ]
                if any(slot[0] != slots[0][0] for slot in slots):
                    raise _UnsupportedFragment(
                        "C-RESIDENCY",
                        f"output element ({row}, {column}) reads accumulator "
                        "elements that two lanes hold",
                        region.value,
                    )
                outputs.setdefault(slots[0][0], []).append(
                    (
                        tuple(slot[1] for slot in slots),
                        row,
                        column,
                        min(sources),
                        cast("int", elements[first_column]) + cell * value_step,
                    )
                )
    reference: tuple[tuple[tuple[int, ...], int, int, int], ...] | None = None
    # The elements of the value a lane's outputs are, from its first one, and
    # where that first one is (as ``destination_base`` for its column).
    element_reference: tuple[int, ...] | None = None
    element_base: dict[int, int] = {}
    destination_base: dict[int, int] = {}
    # Tiles start a whole number of destination tiles apart.
    alignment = physical_columns // source_period * destination_step
    lane_columns: list[int] = []
    for base, (base_m, base_n) in enumerate(bases):
        entries = sorted(outputs.get(base, ()))
        base_row, base_column = (base_n, base_m) if transposed else (base_m, base_n)
        lane_columns.append(base_column)
        if not entries:
            raise _UnsupportedFragment(
                "C-RESIDENCY", "a lane of the tile has no output", region.value
            )
        _found, _row, first, _source, element_first = entries[0]
        alignment = math.gcd(alignment, first)
        shape = tuple(
            (found, row - base_row, column - first, source - base_column)
            for found, row, column, source, _element in entries
        )
        residue, cell = base_column % source_period, base_column // source_period
        lane_elements = tuple(entry[4] - element_first for entry in entries)
        if element_reference is None:
            element_reference = lane_elements
        stepping = (
            stepping
            and lane_elements == element_reference
            and element_base.setdefault(residue, element_first - cell * value_step)
            == element_first - cell * value_step
        )
        if reference is None:
            reference = shape
        if (
            shape != reference
            or destination_base.setdefault(residue, first - cell * destination_step)
            != first - cell * destination_step
        ):
            raise _UnsupportedFragment(
                "C-RESIDENCY",
                "the register program differs between lanes",
                region.value,
            )
    assert reference is not None and element_reference is not None
    # The smallest block of columns that holds whole lanes.
    extent = max(offset[0 if transposed else 1] for offset in offsets)
    block = next(
        size
        for size in range(extent + 1, physical_columns + 1)
        if physical_columns % size == 0
        and all(column // size == (column + extent) // size for column in lane_columns)
    )
    program = _SourceSubtileProgram(
        0,
        tuple(range(len(reference))),
        tuple(
            _BoundaryRegisterMap(
                boundary,
                index,
                tuple(found[demand] for found, _row, _column, _source in reference),
            )
            for demand, (boundary, index) in enumerate(demands)
        ),
    )
    plan = Tcgen05FragmentEpiloguePlan(
        anchor=anchor,
        store_node=region.store,
        value_node=region.value,
        boundary_nodes=region.boundaries,
        owned_nodes=region.owned,
        source_shape=(1, tile_rows, tile_columns),
        destination_shape=(1, tile_rows, value_shape[1]),
        store_tile_sizes=(),
        programs=(),
        source_register_count=len(offsets),
        destination_register_count=len(reference),
        worklist=Tcgen05WorklistProgram(
            transposed=transposed,
            register_offsets=offsets,
            program=program,
            row_offsets=tuple(row for _found, row, _column, _source in reference),
            column_offsets=tuple(column for _found, _row, column, _source in reference),
            source_offsets=tuple(source for _found, _row, _column, source in reference),
            source_period=source_period,
            destination_period=destination_step,
            destination_base=tuple(sorted(destination_base.items())),
            destination_alignment=alignment,
            source_columns=source_columns,
            source_block=block,
            columns=written.bounds(),
            elements=(
                (element_reference, tuple(sorted(element_base.items())), value_step)
                if stepping
                else None
            ),
        ),
    )
    return plan, written


def _refuse_coordinates(
    value: Node,
    output_node: Node,
    owned: frozenset[Node],
    boundaries: frozenset[Node],
) -> None:
    """A stored value that reads a tile coordinate is not rendered here: the
    worklist's tiles are the contraction's, whose origins the kernel's
    ``tile.index`` and ``tile.begin`` do not name.  A coordinate is a tensor
    of them (``tile.index``, ``hl.arange``) or an integer that reads a tile's
    begin (``tile.begin // 2``), which integer arithmetic takes as an operand
    beside its tensors (``_pointwise_operands``)."""
    seen: set[Node] = set()
    stack = [value]
    while stack:
        node = stack.pop()
        if node in seen or node in boundaries or node not in owned:
            continue
        seen.add(node)
        if (
            node.target is tile_index
            or _is_iota(node)
            or any(
                not isinstance(operand.meta.get("val"), torch.Tensor)
                and _uniform_block_ids(operand.meta.get("val"), operand)
                for operand in _pointwise_operands(node) or ()
            )
        ):
            raise _UnsupportedFragment(
                "E-LIMIT",
                "a tile coordinate in the value of a grouped worklist's program",
                node,
            )
        stack.extend(_node_inputs(node, output_node, worklist=True) or ())


def render_worklist_programs(
    state: CodegenState,
    plans: Sequence[Tcgen05FragmentEpiloguePlan],
    *,
    carrier: str,
    destinations: Sequence[str],
    target_dtypes: Sequence[str],
    outputs: tuple[int, int],
    indent: str,
) -> str:
    """Fill ``outputs`` (first, length) of the ``destinations`` of ``plans``
    from the lane's T2R registers ``carrier``.

    One iteration per output value: the plans read the same registers at the
    same outputs, so the values their programs share are computed once.
    Every operator is the scalar lowering the generic store path would use,
    so the bits are those of the same expression computed outside the
    epilogue.
    """
    programs = [cast("Tcgen05WorklistProgram", plan.worklist) for plan in plans]
    # (the stores of a loop read registers of one lane: each its own)
    registers = {
        (mapping.boundary, mapping.index): mapping
        for program in programs
        for mapping in program.program.boundary_registers
    }
    first = dataclasses.replace(
        plans[0],
        boundary_nodes=frozenset(
            node for plan in plans for node in plan.boundary_nodes
        ),
    )
    df = state.device_function
    output_flat = _value_flat(_shape(first.value_node, df.config))
    position = df.new_var("tcgen05_epi_position")
    evaluator = _Evaluator(
        state,
        first,
        carrier=carrier,
        destination_position=position,
        # The plan refuses programs that read a coordinate, a join whose
        # side depends on one included.
        destination_coordinate="",
        output_flat=output_flat,
        boundary_registers=tuple(registers.values()),
        indent=indent + "    ",
        terminals={},
    )
    for plan, destination, dtype in zip(
        plans, destinations, target_dtypes, strict=True
    ):
        value = evaluator.evaluate(plan.value_node, output_flat)
        evaluator.lines.append(
            f"{indent}    {destination}[{position}] = {dtype}({ast.unparse(value)})\n"
        )
    first_output, length = outputs
    return (
        f"{indent}for {position} in range({first_output}, {first_output + length}):\n"
        f"{''.join(evaluator.lines)}"
    )
