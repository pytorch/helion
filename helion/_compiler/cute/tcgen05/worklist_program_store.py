"""The store epilogue of a grouped tcgen05 worklist that computes its values.

A worklist normally stages each epilogue subtile in shared memory and issues
one TMA store per subtile into ``out[offsets[g] + m]``.  When the stored
values are programs of the accumulator (``worklist_program``), the lanes that
loaded a subtile hold everything each of their outputs reads, so they finish
the job in registers:

* per subtile, a lane copies TMEM to its registers and releases the
  accumulator stage on the last one, as the staged epilogue does;
* it finishes its outputs a chunk at a time (eight of them, or a packet),
  so that only a chunk's operands and results are in its registers:
  * it computes the outputs from its registers, with the scalar lowering of
    every operator of the program (the bits of the same expression computed
    after a plain store).  Stores whose programs read the same registers at
    the same outputs share the loop, and so the values they have in common;
  * it stores them at the rows and columns the plan gives each output: whole
    16-byte packets where a lane's outputs are consecutive columns of one
    row (the M,N orientation, whose lanes hold rows), single elements
    otherwise (N,M, whose lanes hold a few columns over several rows).

A destination may be rows of a flat buffer at a place the device reads
(``Tcgen05WorklistWindow``): ``buffer[base + rows * pitch + columns]`` with
``base = (field[index] // divisor) * scale``.  The lanes read the field
themselves, once a tile and behind the wait of their first work item (so
behind the kernel's wait for the launch it depends on), compute the base as
the source does, and address a row from it; the rest is the same.  The
source stores the elements of a window whose index lies inside the buffer
and no other (a masked store skips them).  So do the lanes, at the price of
one test a tile: where every element
the program reaches in the rows of the tile's group lies inside the buffer
(``_window_position``), which is every launch that means its window, they
walk the tile as they walk rows of a tensor; a tile of any other window is
walked by a second loop, whose every access of the window is under the test
of its own index (``_Rows.checked``).

A buffer the program stores into can hold rows that the packed operand does
not have.  A group may start ahead of the operand or run past it: the
source's masked gather reads a row the operand does not have as zeros, and
its store writes the program of them where the row's index lies inside the
buffer.  The worklist of such a program keeps every row of the source's row
loop (``codegen_worklist_program_store``): the test of a tile also asks
that its group lies inside the operand, and the second loop walks the tiles
of a group that does not, with the source's row of each lane and every
access of a tensor under the test of that row.

The rows of a group are the source's.  The prologue reads a group's start
and its size from the layout once, as the source's row arithmetic reads
them (in the type of its row indices, ``cute_mma._grouped_layout_row_dtype``:
reference mode runs the kernel of a program with that arithmetic), and
keeps the start beside its schedule; the lanes read no layout.

There is no shared-memory staging, no barrier between the lanes, no output
TensorMap and no TMA store.  Rows the group does not have are neither read
nor stored: a chunk is under the predicate of its first row, so that rows
past the group's last cost nothing, and where its outputs are of several
rows, every store of a later row is under that row's predicate.
The arithmetic between them is one straight line for the chunk.

Lanes that share nothing can be more than four warps.  A warp runs a
chunk's chain of operators one after the other, each waiting for the one
before it, so a program of several transcendental steps an output keeps
the four warps of a CTA busy for longer than the contraction of the next
tile takes, and the tiles then follow the epilogue.  With several epilogue
warp groups (``tcgen05_epi_warp_groups``: warps ``w`` and ``w + 4`` own the
same 32 TMEM lanes) group ``g`` finishes the subtiles congruent to ``g``
modulo the group count: every warp waits for the accumulator stage ahead of
its loop and releases it after its own last TMEM load, so the stage's empty
barrier completes once every group has read the last of its subtiles.

The lanes' code is the program once for every subtile they walk, or once
inside a loop over the subtiles (``tcgen05_worklist_program_subtiles``): the
unrolled form saves the loop, and grows with the tile until the kernel no
longer keeps its code at hand.
"""

from __future__ import annotations

import ast
import dataclasses
import itertools
import textwrap
from typing import TYPE_CHECKING
from typing import cast

import torch

from .... import exc
from ...ast_extension import statement_from_string
from ...compile_environment import CompileEnvironment
from ..cutedsl_compat import emit_pipeline_advance
from ..device_state import Tcgen05Orientation
from ..state import cute_codegen_state
from ..tcgen05_constants import TCGEN05_WORKLIST_PROGRAM_SUBTILES_CONFIG_KEY
from ..tcgen05_constants import tcgen05_worklist_program_looped

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch.fx.node import Node

    from ...inductor_lowering import CodegenState
    from ..device_state import CuteTcgen05GroupedPlan
    from ..fragment_epilogue import Tcgen05WorklistProgram
    from ..fragment_epilogue import Tcgen05WorklistWindow

PROGRAM_RUNTIME = "_helion_tc_prog"
_PREAMBLE = (
    "import helion._compiler.cute._tcgen05_worklist_program_runtime as "
    f"{PROGRAM_RUNTIME}"
)
# Bytes of one vector store.
PACKET_BYTES = 16
# The outputs a lane finishes at a time, unless one packet holds more.
CHUNK_OUTPUTS = 8


def _lane_column(
    source: str, period: int, step: int, table: tuple[tuple[int, int], ...]
) -> str:
    """The column of a lane whose first register holds the global source
    column ``source``: ``source // period * step`` plus the entry of
    ``table`` for ``source % period``.  It is computed in ``cutlass.Int32``,
    which counts every column of a destination the planner admits
    (``worklist_program._plan`` declines one of more columns)."""
    cell = f"({source}) // cutlass.Int32({period}) * cutlass.Int32({step})"
    residue = f"(({source}) % cutlass.Int32({period}))"
    if len({offset for _residue, offset in table}) == 1:
        within = f"cutlass.Int32({table[0][1]})"
    else:
        (first_residue, first_offset), (second_residue, second_offset) = table[:2]
        slope, remainder = divmod(
            second_offset - first_offset, second_residue - first_residue
        )
        if remainder == 0 and all(
            offset == first_offset + slope * (current - first_residue)
            for current, offset in table
        ):
            within = (
                f"(cutlass.Int32({slope}) * {residue} + "
                f"cutlass.Int32({first_offset - slope * first_residue}))"
            )
        else:
            within = f"cutlass.Int32({table[-1][1]})"
            for current, offset in reversed(table[:-1]):
                within = (
                    f"(cutlass.Int32({offset}) if {residue} == "
                    f"cutlass.Int32({current}) else {within})"
                )
    return f"{cell} + {within}"


def _destination_column(program: Tcgen05WorklistProgram, source: str) -> str:
    """The destination column of a lane whose first register holds the
    global source column ``source`` (``Tcgen05WorklistProgram``)."""
    return _lane_column(
        source,
        program.source_period,
        program.destination_period,
        program.destination_base,
    )


def _runs(rows: Sequence[int], columns: Sequence[int]) -> list[tuple[int, int]]:
    """``(first output, length)`` of every run of outputs on consecutive
    columns of one row; output ``j`` is at ``(rows[j], columns[j])``."""
    runs: list[tuple[int, int]] = []
    for output, (row, column) in enumerate(zip(rows, columns, strict=True)):
        if runs:
            first, length = runs[-1]
            if (
                first + length == output
                and rows[first] == row
                and columns[first] + length == column
            ):
                runs[-1] = (first, length + 1)
                continue
        runs.append((output, 1))
    return runs


def _pieces(
    columns: Sequence[int], run: tuple[int, int], packet: int, *, aligned: bool
) -> list[tuple[int, int]]:
    """Split a run of outputs into ``(first output, length)`` pieces: whole
    packets of ``packet`` elements where the column starts one, single
    elements before the first and after the last.  ``aligned`` says a lane's
    columns and every row start a packet."""
    start, length = run
    if not aligned or length < packet:
        return [(start + offset, 1) for offset in range(length)]
    pieces: list[tuple[int, int]] = []
    position = start
    end = start + length
    while position < end:
        whole = not columns[position] % packet and end - position >= packet
        pieces.append((position, packet if whole else 1))
        position += packet if whole else 1
    return pieces


def _chunks(
    count: int, pieces: Sequence[Sequence[tuple[int, int]]], limit: int
) -> list[tuple[int, int]]:
    """Cut a lane's outputs into the chunks ``(first output, length)`` that
    its epilogue finishes one after the other.

    ``pieces`` are the pieces of every store of a loop, over ``count``
    outputs.  A chunk holds whole pieces of each of them and at most
    ``limit`` outputs unless a single piece has more.
    """
    cuts = set(range(count + 1))
    for split in pieces:
        cuts &= {start for start, _length in split} | {count}
    ordered = sorted(cuts)
    chunks: list[tuple[int, int]] = []
    for start, end in itertools.pairwise(ordered):
        if chunks:
            first, _length = chunks[-1]
            if end - first <= limit:
                chunks[-1] = (first, end - first)
                continue
        chunks.append((start, end - start))
    return chunks


@dataclasses.dataclass(frozen=True)
class _Rows:
    """Where the rows of a store's tensor are: the rows of the argument
    ``name``, or rows of ``pitch`` elements of the flat buffer
    ``name`` from its element ``base`` on (the kernel's name of that
    position, a multiple of ``unit`` elements: ``Tcgen05WorklistWindow``).
    Of a window the lanes also know the buffer's ``elements``, the widths
    the source's two sums wrap in, and the kernel's name ``at`` for an index
    they check.  Of a tensor they know whether its elements lie further
    apart than the kernel's index type holds (``wide``:
    ``_element_offsets_fit``)."""

    name: str
    base: str | None = None
    pitch: int = 0
    unit: int = 0
    elements: int = 0
    row_bits: int = 64
    index_bits: int = 64
    at: str = ""
    wide: bool = False

    def address(self, row: str, column: str, element_bytes: int) -> str:
        """The byte address of ``[row, column]``."""
        if self.base is None:
            offset = (
                f"cutlass.Int64({row}) * cutlass.Int64({self.name}.layout.stride[0]) "
                f"+ cutlass.Int64({column}) * "
                f"cutlass.Int64({self.name}.layout.stride[1])"
            )
        else:
            offset = (
                f"{self.base} + cutlass.Int64({row}) * cutlass.Int64({self.pitch}) "
                f"+ cutlass.Int64({column})"
            )
        return (
            f"{self.name}.iterator.toint() + ({offset}) * "
            f"cutlass.Int64({element_bytes})"
        )

    def element(self, index: str, row: str, column: str) -> str:
        """A pointer to the element ``[row, column]``: of a tensor, at an
        offset formed in the kernel's ``index`` type, or in 64 bits where
        that type does not hold the offsets of the tensor's elements
        (``wide``), as a packet's address always is."""
        if self.base is None:
            if self.wide:
                index = "cutlass.Int64"
            return (
                f"({self.name}.iterator + {index}({row}) * "
                f"{index}({self.name}.layout.stride[0]) + "
                f"{index}({column}) * "
                f"{index}({self.name}.layout.stride[1]))"
            )
        return (
            f"({self.name}.iterator + ({self.base} + cutlass.Int64({row}) * "
            f"cutlass.Int64({self.pitch}) + cutlass.Int64({column})))"
        )

    def checked(self, row: str, column: str) -> tuple[str, str, str]:
        """The element ``[row, column]`` of a window as the source names it:
        the statement that gives ``at`` its index, the condition that the
        index lies inside the buffer, and a pointer to the element.

        The index is the source's number: ``base + row * pitch`` in the
        integers of the source's rows and the sum with ``column`` in those of
        its index, each wrapping where the source's does (a row's own
        ``row * pitch + column`` does not: ``_check_worklist_window``).

        ``row`` is the source's row as a 64-bit sum of the group's start and
        the lane's row (``_SourceRows``).  Where the source adds them in 32
        bits its sum may wrap; the 64-bit sum then differs from it by a
        multiple of 2**32, which the 32 bits of the index do not hold."""
        i64 = "cutlass.Int64"
        index = f"{self.base} + {i64}({row}) * {i64}({self.pitch})"
        if self.row_bits == 32:
            index = f"{i64}(cutlass.Int32({index}))"
        index = f"{index} + {i64}({column})"
        if self.index_bits == 32:
            index = f"{i64}(cutlass.Int32({index}))"
        inside = f"{self.at} >= {i64}(0) and {self.at} < {i64}({self.elements})"
        return (f"{self.at} = {index}", inside, f"({self.name}.iterator + {self.at})")

    def row_stride(self, tensor: torch.Tensor) -> object:
        """The elements from a row to the next."""
        return tensor.stride(0) if self.base is None else self.pitch

    def column_stride(self, tensor: torch.Tensor) -> object:
        """The elements from a column to the next: a window's rows are
        consecutive elements of its buffer (``_check_worklist_window``)."""
        return tensor.stride(1) if self.base is None else 1


def _element_offsets_fit(
    shape: Sequence[object], strides: Sequence[object], bits: int
) -> bool:
    """Whether a signed index type of ``bits`` bits holds the offset of every
    element of a tensor of ``shape`` laid out with ``strides``: the sum of
    each dimension's last offset.

    The lanes form the offset of a single element as ``row * stride[0] +
    column * stride[1]`` in the kernel's index type.  The bind chooses that
    type from the element counts of its tensors, so a tensor whose rows or
    columns lie far apart passes it: 1,024 rows 2**22 elements apart keep
    32-bit indices, and the product for row 512 wraps to a negative offset.
    A tensor that does not fit has its elements' offsets formed in 64 bits
    (``_Rows.element``); one that fits keeps the arithmetic of the index
    type.  A size or a stride that is no number is not proved to fit."""
    last = 0
    for size, stride in zip(shape, strides, strict=True):
        if not isinstance(size, int) or not isinstance(stride, int):
            return False
        last += max(size - 1, 0) * stride
    return last < 1 << (bits - 1)


def _window_position(
    window: Tcgen05WorklistWindow,
    field: str,
    *,
    name: str,
    start: str,
    end: str,
    elements: int,
    columns: tuple[int, int],
) -> tuple[str, str]:
    """A window's position for the tiles of one group: the statement that
    gives ``name`` the first element of the window's rows, and the condition
    that every element the program reaches in the group's rows lies inside
    the buffer's ``elements``.

    The position is the source's number.  ``(field[index] // divisor) *
    scale`` is computed in the field's 64 bits: the division rounds down,
    also below zero, and the product wraps, as the source's do.  Where the
    source adds it to 32-bit rows the sum is one of 32-bit integers, which
    takes the low 32 bits of the position, so those are the position.

    ``start`` is the first row of the group's tiles and ``end`` one past
    their last, at most the worklist's row count, or twice that where the
    worklist keeps the rows of a group that the operand does not have (a
    group behind the operand, or wholly ahead of it, is scheduled from the
    operand's end on); ``columns`` are the first and the last column of a
    row that the program's stores of this place reach.
    The first element reached lies ``start * pitch + columns[0]`` elements
    behind the position and the last ``(end - 1) * pitch + columns[1]``, so
    all of them lie inside the buffer where the position is at least the
    negative of the first count and at most the buffer's last element less
    the second.  Both bounds are small numbers that no arithmetic wraps, and
    the position is compared with them as it is: under the condition every
    index of the window is the position plus a count between the two, a sum
    that leaves neither the buffer nor, with it, the integers of the
    source's sums (a buffer of 32-bit rows has less than 2**31 elements,
    ``_check_worklist_window``).  The lanes then need no test of an index."""
    i64 = "cutlass.Int64"
    position = (
        f"{i64}(({field}.iterator + {i64}({window.index}) * "
        f"{i64}({field}.layout.stride[0])).load())"
    )
    if window.divisor != 1:
        position = f"({position} // {i64}({window.divisor}))"
    position = f"{position} * {i64}({window.scale})"
    if window.row_bits == 32:
        position = f"{i64}(cutlass.Int32({position}))"
    first_column, last_column = columns
    first = f"{i64}({start}) * {i64}({window.pitch})"
    if first_column:
        first = f"({first} + {i64}({first_column}))"
    last = f"({i64}({end}) - {i64}(1)) * {i64}({window.pitch})"
    lowest = f"{i64}(0) - {first}"
    highest = f"{i64}({elements - 1 - last_column}) - {last}"
    return (
        f"{name} = {position}",
        f"{name} >= {lowest} and {name} <= {highest}",
    )


def _every(terms: Sequence[str]) -> str:
    """The conjunction of ``terms``, one inside the next: a flat chain of n
    terms costs the DSL 4**n nodes (``boolean_guards``)."""
    result = terms[-1]
    for term in reversed(terms[:-1]):
        result = f"({term}) and ({result})"
    return result


def _memory(dtype: str, address: str, align: str, length: int) -> str:
    """``length`` elements of global memory at a byte address."""
    return (
        f"cute.make_tensor(cute.make_ptr({dtype}, {address}, "
        f"cute.AddressSpace.gmem, assumed_align={align}), "
        f"cute.make_layout({length}))"
    )


def _registers(values: str, output: int, length: int) -> str:
    """``length`` of a lane's values from ``output`` on."""
    return f"cute.make_tensor({values}.iterator + {output}, cute.make_layout({length}))"


def _copy(
    op: str, dtype: str, align: str, bits: int, source: str, destination: str
) -> str:
    """One copy of ``bits`` bits, or as many of what the alignment allows."""
    return (
        f"cute.copy(cute.make_copy_atom(cute.nvgpu.{op}(), {dtype}, "
        f"num_bits_per_copy=min({align} * 8, {bits})), {source}, {destination})"
    )


@dataclasses.dataclass(frozen=True)
class _LaneStore:
    """One store of a lane: its program and destination, and the kernel's
    names that its statements are written with."""

    program: Tcgen05WorklistProgram
    # The destination: its rows, its element type and bytes.
    place: _Rows
    dtype: str
    element_bytes: int
    # The lane's values of the store, its first destination column, and the
    # bytes the destination's alignment lets one store span.
    values: str
    column: str
    align: str
    # The row of the lane's first register in its group and its source
    # column; the group's first row in the destination and its row count;
    # the kernel's index type.
    row: str
    source: str
    first_row: str
    rows: str
    index: str
    # The last column tile holds columns the contraction lacks, and whether
    # each of its lanes is then inside the contraction's columns or outside
    # them, whole.
    edge: bool
    whole_lanes: bool
    # Where the worklist keeps every row of the source's row loop (a program
    # that stores into rows of a flat buffer): the kernel's names for the
    # source's row of the lane's outputs, by their row past the lane's first,
    # which the walk that checks every access gives their values
    # (``_SourceRows``).  Empty for a worklist whose groups lie inside the
    # operand.
    source_rows: tuple[tuple[int, str], ...] = ()

    def output_row(self, output: int) -> str:
        """The row of an output in the destination."""
        return (
            f"{self.first_row} + {self.row} + "
            f"cutlass.Int32({self.program.row_offsets[output]})"
        )

    def checked_row(self, output: int) -> str:
        """The source's row of an output, for the walk that checks: the row
        the source's index of a window is made of."""
        if not self.source_rows:
            return self.output_row(output)
        return dict(self.source_rows)[self.program.row_offsets[output]]

    def tensor_has(self, output: int, rows: int) -> str | None:
        """Whether a tensor of ``rows`` rows has the row of an output, for
        the walk that checks; None where the worklist's groups lie inside
        the operand, whose rows every tensor of the program has."""
        if not self.source_rows:
            return None
        row = self.checked_row(output)
        return f"{row} >= cutlass.Int64(0) and {row} < cutlass.Int64({rows})"

    def output_column(self, output: int) -> str:
        """The destination column of an output."""
        return f"{self.column} + cutlass.Int32({self.program.column_offsets[output]})"

    def has_row(self, offset: int) -> str:
        """Whether the group has the row ``offset`` past the lane's first."""
        return f"{self.row} + cutlass.Int32({offset}) < {self.rows}"

    def exists(self, output: int, length: int) -> str:
        """Whether the kernel computes any of ``length`` outputs from
        ``output`` on: the group has their first row and, in a partial last
        column tile, the contraction the columns they read."""
        terms = [self.has_row(min(self.program.row_offsets[output : output + length]))]
        if self.edge:
            last = (
                0
                if self.whole_lanes
                else max(self.program.source_offsets[output : output + length])
            )
            terms.append(
                f"{self.source} + cutlass.Int32({last}) < "
                f"cutlass.Int32({self.program.source_columns})"
            )
        return " and ".join(terms)

    def whole_packets(self, tensor: torch.Tensor, alignment: int) -> bool:
        """Whether runs of the lane's outputs split into whole packets of
        ``tensor`` at fixed outputs: consecutive columns are consecutive
        elements (a packet is 16 bytes of memory, and a tensor whose columns
        are further apart, ``backing[:, ::2]``, has other elements between
        them), every lane's column (a multiple of ``alignment``) and every
        row of the tensor start a packet, and a partial last column tile
        cuts none in two, its lanes being whole.  The rows of a window start
        a packet when its position does.

        The strides this reads are the traced ones, which are the tensor's
        in every call the code serves: a program's kernel has static shapes
        (``cute_mma._rank3_rhs_program_store_info``), so its binding is
        keyed by them and no graph keeps one symbolic, and a tensor whose
        strides a launch chooses (a host selection among tensors of other
        layouts) is no tensor of a program
        (``cute_mma._worklist_program_destination_decline``)."""
        place = self.place
        element_bytes = tensor.element_size()
        stride = place.row_stride(tensor)
        columns = place.column_stride(tensor)
        return (
            alignment % (PACKET_BYTES // element_bytes) == 0
            and isinstance(columns, int)
            and columns == 1
            and isinstance(stride, int)
            and (stride * element_bytes) % PACKET_BYTES == 0
            and (place.unit * element_bytes) % PACKET_BYTES == 0
            and (self.whole_lanes or not self.edge)
        )

    def store(self, output: int, length: int) -> str:
        """Store ``length`` outputs from ``output`` on: an element or a
        packet."""
        row, column = self.output_row(output), self.output_column(output)
        if length == 1:
            return (
                f"{self.place.element(self.index, row, column)}"
                f".store({self.values}[{output}])"
            )
        return _copy(
            "CopyR2GOp",
            self.dtype,
            self.align,
            length * self.element_bytes * 8,
            _registers(self.values, output, length),
            _memory(
                self.dtype,
                self.place.address(row, column, self.element_bytes),
                self.align,
                length,
            ),
        )


def _checked_stores(lane: _LaneStore) -> list[tuple[int, int, str]]:
    """The stores of ``lane``'s outputs into a window whose tile does not
    lie inside the buffer, as ``(output, 1, statement)``: every element by
    itself, where the source's index of it lies inside the buffer."""
    stores: list[tuple[int, int, str]] = []
    for output in range(len(lane.program.row_offsets)):
        compute, inside, element = lane.place.checked(
            lane.checked_row(output), lane.output_column(output)
        )
        store = f"{element}.store({lane.values}[{output}])"
        stores.append((output, 1, f"{compute}\nif {inside}:\n    {store}"))
    return stores


def _row_checked_stores(
    lane: _LaneStore, stores: Sequence[tuple[int, int, str]], rows: int
) -> list[tuple[int, int, str]]:
    """The ``stores`` of ``lane`` into a tensor of ``rows`` rows, for the
    walk that checks: a piece is stored where the tensor has its row, as the
    source's store leaves out a row behind the tensor's last."""
    checked: list[tuple[int, int, str]] = []
    for output, length, statement in stores:
        has = lane.tensor_has(output, rows)
        if has is not None:
            statement = f"if {has}:\n" + textwrap.indent(statement, "    ")
        checked.append((output, length, statement))
    return checked


def _chunk_moves(
    lane: _LaneStore, moves: Sequence[Sequence[tuple[int, int, str]]], chunk: range
) -> list[str]:
    """The pieces ``(first output, length, statement)`` of ``moves`` (the
    stores of a loop) that a chunk of ``lane``'s outputs holds, by row: those
    of a row after the chunk's first, whose predicate the chunk is under,
    are under that row's own."""
    rows = lane.program.row_offsets
    first_row = min(rows[chunk.start : chunk.stop])
    by_row: dict[int, list[str]] = {}
    for move in moves:
        for output, _size, statement in move:
            if output in chunk:
                by_row.setdefault(rows[output], []).append(statement)
    lines: list[str] = []
    for offset in sorted(by_row):
        if offset == first_row:
            lines.extend(by_row[offset])
        else:
            lines.append(
                f"if {lane.has_row(offset)}:\n"
                + textwrap.indent("\n".join(by_row[offset]), "    ")
            )
    return lines


def _loops(
    programs: Sequence[Tcgen05WorklistProgram], shapes: Sequence[tuple[int, ...]]
) -> list[list[int]]:
    """The stores each loop of a lane computes, as positions in ``programs``
    (``shapes``: the shapes of the values they store).

    Stores share a loop when output ``i`` of each is the same element of
    their values (``Tcgen05WorklistProgram.elements``, of values of one
    shape): what the values have in common is then computed once.
    """
    loops: list[list[int]] = []
    for position, (program, shape) in enumerate(zip(programs, shapes, strict=True)):
        shared = None
        if program.elements is not None:
            shared = next(
                (
                    loop
                    for loop in loops
                    if programs[loop[0]].elements == program.elements
                    and programs[loop[0]].row_offsets == program.row_offsets
                    and programs[loop[0]].source_period == program.source_period
                    and shapes[loop[0]] == shape
                ),
                None,
            )
        if shared is None:
            loops.append([position])
        else:
            shared.append(position)
    return loops


@dataclasses.dataclass(frozen=True)
class _SourceRows:
    """The source's rows of a group whose every row the worklist keeps (a
    program that stores into rows of a flat buffer), from the two numbers the
    kernel has of the group: ``start``, the kernel's name for the source's
    first row of the group as the prologue wrote it
    (``CuteTcgen05GroupedPlan.source_starts``), and ``rows``, its name for
    the group's rows of the loop.

    The source's row of the row ``r`` of a group is ``start + r``.  The
    schedule walks them in that order from the row of the operand, or of the
    zeros behind it, that the prologue starts the group at, but for a group
    across row 0 (``start < 0 < start + rows``): its tiles read the rows the
    operand has first, rows ``0`` to ``start + rows - 1``, and the zeros of
    the rows ahead of the operand behind them
    (``cute_mma._emit_tcgen05_device_segments_setup``).  Row ``r`` of such a
    group's tiles is the source's row ``r`` below ``start + rows`` and its
    row ``r - rows`` from there on.

    ``turn``, ``first`` and ``back`` are the kernel's names for
    ``start + rows``, for the source's row of a group's first row (zero for
    a group across row 0) and for the rows to take off behind the turn
    (``rows`` for such a group, zero for any other).
    """

    start: str
    rows: str
    turn: str
    first: str
    back: str

    def load(self, grouped: CuteTcgen05GroupedPlan) -> str:
        """The statement that reads ``start`` from the prologue's table."""
        table = grouped.source_starts
        assert table is not None
        return (
            f"{self.start} = cutlass.Int64(({table}.iterator + {grouped.group_idx} "
            f"* cutlass.Int32({table}.layout.stride[0])).load())"
        )

    def inside(self, operand_rows: int) -> str:
        """Whether every row of the group is a row of the operand, which has
        ``operand_rows``: ``0 <= start <= operand_rows - rows``, in 64-bit
        integers.

        The test adds nothing to ``start``, which is any number of 64 bits:
        a layout of 64-bit row indices such as ``[2**63 - 1, -2**63]`` names
        one row, at ``2**63 - 1`` (the source's difference wraps to one),
        and ``start + rows`` would wrap below zero and pass for a group the
        prologue schedules behind the operand.  ``rows`` is at most the rows
        of the loop, which are the operand's
        (``cute_mma._emit_tcgen05_device_segments_setup``), so the
        difference neither wraps nor falls below zero."""
        i64 = "cutlass.Int64"
        return (
            f"{self.start} >= {i64}(0) and {self.start} <= "
            f"{i64}({operand_rows}) - {i64}({self.rows})"
        )

    def setup(self) -> list[str]:
        """The statements of a tile that give ``turn``, ``first`` and
        ``back`` their values."""
        i64 = "cutlass.Int64"
        across = f"{self.start} < {i64}(0) and {self.turn} > {i64}(0)"
        return [
            f"{self.turn} = {self.start} + {i64}({self.rows})",
            f"{self.first} = {i64}(0) if {across} else {self.start}",
            f"{self.back} = {i64}({self.rows}) if {across} else {i64}(0)",
        ]

    def row(self, name: str, row: str, offset: int) -> str:
        """The statement that gives ``name`` the source's row of the row
        ``offset`` past ``row``, a lane's row in its group."""
        i64 = "cutlass.Int64"
        position = f"{i64}({row})"
        if offset:
            position = f"{position} + {i64}({offset})"
        return (
            f"{name} = {self.first} + {position} - "
            f"({self.back} if {position} >= {self.turn} else {i64}(0))"
        )


def codegen_worklist_program_store(state: CodegenState) -> ast.AST | None:
    """Lower a store of a grouped worklist's program; ``None`` for any other
    store.  The first store of the program renders the epilogue of them all.

    A program that stores into rows of a flat buffer keeps every row of the
    source's row loop, the rows of a group that lie ahead of the packed
    operand's first row or behind its last one among them: the source's
    masked gather reads such a row as zeros and stores the program of them
    wherever the row's index lies inside the buffer.  The prologue then
    schedules all of a group's rows, each group's row map holds the rows the
    operand has of it and the boxes behind the map load zeros
    (``cute_mma._emit_tcgen05_device_segments_setup``), and a group that has
    such a row is walked by the loop that checks every access: a window by
    the source's index, a tensor by its rows (the source's store leaves a
    row the tensor does not have out, its masked load reads it as zero).
    The source's row there is computed from the group's first row, which the
    prologue keeps (``_SourceRows``).  A program whose every destination has
    the operand's rows stores none of those rows, and its worklist leaves
    them out as every worklist's prologue does."""
    df = state.device_function
    cute_state = df.cute_state
    first_plan = cute_state.tcgen05_fragment_epilogue_plan_for_store(state.fx_node)
    if first_plan is None or first_plan.worklist is None:
        return None
    # (the planner imports ``helion.language``, which imports this module)
    from ..fragment_epilogue import worklist_window
    from .worklist_program import program_instructions
    from .worklist_program import render_worklist_programs

    plans = (first_plan, *first_plan.worklist_peers)
    result_var = cute_state.tcgen05.matmul_fx_node_result_vars.get(first_plan.anchor)
    value = (
        None
        if result_var is None
        else cute_state.get_tcgen05_store_value(df.variable_aliases(result_var))
    )
    matmul_plan = cute_state.tcgen05.matmul_plan
    grouped = matmul_plan.grouped if matmul_plan is not None else None
    if (
        value is None
        or matmul_plan is None
        or grouped is None
        or not grouped.device_split_sizes
        or grouped.bounded_output_shift
        or not value.use_role_local_epi
        or value.epi_warp_count != 4
        or (value.epi_warp_groups != 1 and not value.epi_group)
        or matmul_plan.m_subtile_count != 1
        or value.split_k_last
        or (value.orientation is Tcgen05Orientation.NM)
        != first_plan.worklist.transposed
    ):
        raise exc.BackendUnsupported(
            "cute",
            "the program of a grouped worklist needs the device worklist with "
            "four epilogue warps and no output descriptor shift",
        )
    # Every row of the source's row loop is the worklist's where a store of
    # the program can hold one that the operand does not have (the docstring).
    kept = any(worklist_window(plan.store_node) is not None for plan in plans)
    assert kept == (grouped.source_starts is not None)
    cute_state.claim_tcgen05_store_site(value, state.fx_node)
    if state.fx_node is not first_plan.store_node:
        # A later store of the program: the first one rendered it.
        return ast.Constant(value=None)
    env = CompileEnvironment.current()
    index = env.index_type()
    index_bits = torch.iinfo(env.backend.tile_index_dtype(env.index_dtype)).bits
    lifecycle = value.lifecycle_context
    bm, bn = value.bm, value.bn
    tile_rows, tile_columns = value.source_tile_m, value.source_tile_n
    statements = df.codegen.module_statements
    if not any(ast.unparse(stmt) == _PREAMBLE for stmt in statements):
        statements.append(statement_from_string(_PREAMBLE))

    def var(label: str) -> str:
        return df.new_var(f"tcgen05_{label}")

    tacc = var("tAcc")
    tacc_epi = var("tAcc_epi")
    tiled_copy = var("tiled_copy_t2r")
    thr_copy = var("thr_copy_t2r")
    ttr_tacc_base = var("tTR_tAcc_base")
    cells = var("tTR_cC")
    racc = var("tTR_rAcc")
    tile_row = var("program_tile_row")
    tile_source = var("program_tile_source")
    first = var("program_first")
    row = var("program_row")
    source: _SourceRows | None = None
    source_rows: tuple[tuple[int, str], ...] = ()
    if kept:
        source = _SourceRows(
            start=var("program_source_start"),
            rows=grouped.problem_m,
            turn=var("program_source_turn"),
            first=var("program_source_first"),
            back=var("program_source_back"),
        )
        # One name for every row a lane's outputs lie in.
        source_rows = tuple(
            (offset, var("program_source_row"))
            for offset in sorted(
                {
                    offset
                    for plan in plans
                    if plan.worklist is not None
                    for offset in plan.worklist.row_offsets
                }
            )
        )
    ttr_tacc_stage = var("tTR_tAcc_stage")
    ttr_tacc = var("tTR_tAcc")
    subtile_count = var("subtile_count")
    transform = "cutlass.utils.gemm.sm100.transform_partitioned_tensor_layout"
    row_axis, column_axis = (1, 0) if first_plan.worklist.transposed else (0, 1)
    lane_source = f"{tile_source} + cutlass.Int32({first}[{column_axis}])"

    hoisted: list[str] = []
    setup: list[str] = []
    if source is not None:
        setup.append(source.load(grouped))
    per_subtile: list[str] = []
    lanes: list[_LaneStore] = []
    # The windows of flat buffers the program names, by place (the buffer,
    # the field, the constants of its position and the widths of its sums):
    # the kernel's names of each one's position and of an index of it, which
    # several stores of one place share, and the first and the last column
    # of a row that they reach together.  ``inside`` holds, per place,
    # the condition that all a tile's group reaches of it lies in its buffer.
    positions: dict[tuple[int, ...], tuple[str, str]] = {}
    reached: dict[tuple[int, ...], tuple[int, int]] = {}
    inside: list[str] = []
    # Every tensor the lanes address, by its argument: the destinations and
    # the fields of the windows.  ``stored`` names the destinations.
    addressed: dict[str, torch.Tensor] = {}
    stored: set[str] = set()

    def place_of(
        access: Node,
    ) -> tuple[Tcgen05WorklistWindow, tuple[int, ...]] | None:
        window = worklist_window(access)
        if window is None:
            return None
        return window, (
            id(cast("Node", access.args[0]).meta["val"]),
            id(window.field.meta["val"]),
            window.index,
            window.divisor,
            window.scale,
            window.pitch,
            window.row_bits,
            window.index_bits,
        )

    for plan in plans:
        program = plan.worklist
        assert program is not None
        if (found := place_of(plan.store_node)) is not None:
            low, high = program.columns
            first_column, last_column = reached.get(found[1], (low, high))
            reached[found[1]] = (min(first_column, low), max(last_column, high))

    def rows_of(access: Node, tensor: torch.Tensor) -> _Rows:
        """Where the store ``access`` has its rows."""
        name = df.tensor_arg(tensor).name
        addressed.setdefault(name, tensor)
        found = place_of(access)
        if found is None:
            return _Rows(
                name,
                wide=not _element_offsets_fit(
                    tensor.shape, tensor.stride(), index_bits
                ),
            )
        window, key = found
        field = df.tensor_arg(window.field.meta["val"]).name
        addressed.setdefault(field, window.field.meta["val"])
        df.placeholder_args.add(field)
        if key not in positions:
            positions[key] = (var("program_position"), var("program_index"))
            position, lies_inside = _window_position(
                window,
                field,
                name=positions[key][0],
                start=grouped.global_m_start,
                # (a group that lies behind the operand, or wholly ahead of
                # it, may end at twice the worklist's rows: the sum is one
                # of 64-bit integers)
                end=(
                    f"cutlass.Int64({grouped.global_m_start}) + "
                    f"cutlass.Int64({grouped.problem_m})"
                ),
                elements=tensor.shape[0],
                columns=reached[key],
            )
            setup.append(position)
            inside.append(lies_inside)
            # The host computed the position ahead of the contraction; the
            # lanes read it themselves.
            state.codegen.allow_dead_assignments_owned_by_nodes(tuple(window.position))
        base, at = positions[key]
        return _Rows(
            name,
            base,
            window.pitch,
            window.scale,
            elements=tensor.shape[0],
            row_bits=window.row_bits,
            index_bits=window.index_bits,
            at=at,
        )

    # Per store: the (first output, length, statement) of every piece, and
    # the same for a tile whose windows do not lie inside their buffers.
    stores: list[list[tuple[int, int, str]]] = []
    checked_stores: list[list[tuple[int, int, str]]] = []
    for plan in plans:
        program = plan.worklist
        assert program is not None
        tensor = cast("Node", plan.store_node.args[0]).meta["val"]
        assert isinstance(tensor, torch.Tensor)
        place = rows_of(plan.store_node, tensor)
        stored.add(place.name)
        # A partial last column tile: its lanes compute the outputs whose
        # columns the contraction has.
        edge = program.source_columns % tile_columns
        lane = _LaneStore(
            program=program,
            place=place,
            dtype=env.backend.dtype_str(tensor.dtype),
            element_bytes=tensor.element_size(),
            values=var("program_rD"),
            column=var("program_column"),
            align=var("program_align"),
            row=row,
            source=lane_source,
            first_row=grouped.global_m_start,
            rows=grouped.problem_m,
            index=index,
            edge=bool(edge),
            whole_lanes=edge % program.source_block == 0,
            source_rows=source_rows,
        )
        lanes.append(lane)
        packets = lane.whole_packets(tensor, program.destination_alignment)
        stores.append(
            [
                (output, length, lane.store(output, length))
                for run in _runs(program.row_offsets, program.column_offsets)
                for output, length in _pieces(
                    program.column_offsets,
                    run,
                    PACKET_BYTES // lane.element_bytes,
                    aligned=packets,
                )
            ]
        )
        checked_stores.append(
            _row_checked_stores(lane, stores[-1], int(tensor.shape[0]))
            if place.base is None
            else _checked_stores(lane)
        )
        hoisted.append(
            f"{lane.align} = min({place.name}.iterator.alignment, "
            f"{PACKET_BYTES if packets else lane.element_bytes})"
        )
        setup.append(
            f"{lane.values} = cute.make_rmem_tensor("
            f"cute.make_layout({len(program.row_offsets)}), {lane.dtype})"
        )
        per_subtile.append(
            f"{lane.column} = {_destination_column(program, lane_source)}"
        )

    chunks: list[str] = []
    checked_chunks: list[str] = []
    for loop in _loops(
        [lane.program for lane in lanes], [plan.destination_shape for plan in plans]
    ):
        lead = lanes[loop[0]]
        moves = [stores[position] for position in loop]
        for first_output, length in _chunks(
            len(lead.program.row_offsets),
            [[(output, size) for output, size, _statement in move] for move in moves],
            # (an output of a lane cut in two checks its own columns)
            CHUNK_OUTPUTS if lead.whole_lanes or not lead.edge else 1,
        ):
            chunk = range(first_output, first_output + length)
            program = render_worklist_programs(
                state,
                [plans[position] for position in loop],
                carrier=racc,
                destinations=[lanes[position].values for position in loop],
                target_dtypes=[lanes[position].dtype for position in loop],
                outputs=(first_output, length),
                indent="",
            ).rstrip("\n")
            for into, writes in ((chunks, stores), (checked_chunks, checked_stores)):
                body = [
                    program,
                    *_chunk_moves(lead, [writes[position] for position in loop], chunk),
                ]
                into.append(
                    f"if {lead.exists(first_output, length)}:\n"
                    + textwrap.indent("\n".join(body), "    ")
                )

    # The lanes address those tensors at the sizes this code is compiled
    # with (a destination's rows and columns, a window's elements, a
    # packet's consecutive columns), and no descriptor of the launch knows
    # them: the worklist's plan names each with its element type, its shape
    # and its strides, and every launch keeps them
    # (``_validate_tcgen05_grouped_program_tensors``).  It keeps what the
    # planner proved of them as well, of the tensors the kernel was bound
    # with: a destination shares no memory with another tensor of the
    # program (two destinations have no order between their stores, and a
    # field is read between the stores of other tiles), so the plan says
    # which of them the lanes store.  (The contraction's own
    # operands are the launch's to keep, as every device worklist's:
    # ``_validate_tcgen05_grouped_dynamic_ab_tensormaps``.)
    (wrapper,) = [
        plan
        for plan in cute_codegen_state(state.codegen).wrapper_plans
        if plan.get("kind") == "tcgen05_grouped_static_persistent"
    ]
    wrapper["program_tensor_names"] = list(addressed)
    wrapper["program_tensor_roles"] = [
        "store" if name in stored else "load" for name in addressed
    ]
    wrapper["program_tensor_layouts"] = [
        (
            str(tensor.dtype),
            tuple(int(env.size_hint(size)) for size in tensor.shape),
            tuple(int(env.size_hint(stride)) for stride in tensor.stride()),
        )
        for tensor in addressed.values()
    ]

    offsets = first_plan.worklist.register_offsets
    groups = value.epi_warp_groups
    # The epilogue subtiles a CTA's lanes walk: its part of the tile over
    # what 128 lanes hold of one subtile.
    subtiles = (bm // (2 if matmul_plan.is_two_cta else 1)) * bn // (128 * len(offsets))
    if subtiles < groups:
        raise exc.BackendUnsupported(
            "cute",
            f"{groups} epilogue warp groups need a subtile each; a CTA of this "
            f"worklist tile has {subtiles}",
        )
    hoisted = [
        f"{tacc} = {transform}({value.epi_acc_frag_base})",
        f"{tacc_epi} = cute.flat_divide({tacc}, {value.epi_tile})",
        (
            f"{tiled_copy} = cute.nvgpu.tcgen05.make_tmem_copy("
            f"{value.tmem_load_atom}, {tacc_epi}[(None, None, 0, 0, 0)])"
        ),
        # The kernel's load holds what the program was planned on.
        (
            f"assert {PROGRAM_RUNTIME}.lanes_hold({value.tiled_mma}, "
            f"{tiled_copy}, ({bm}, {bn}), {value.epi_tile}, {offsets!r})"
        ),
        *hoisted,
    ]
    body = [
        f"{thr_copy} = {tiled_copy}.get_slice({value.epi_tidx})",
        f"{ttr_tacc_base} = {thr_copy}.partition_S({tacc_epi})",
        # The (row, column) of each register inside the contraction's tile.
        (
            f"{cells} = {thr_copy}.partition_D(cute.flat_divide({transform}("
            f"{value.thr_mma}.partition_C(cute.make_identity_tensor(({bm}, {bn})))), "
            f"{value.epi_tile}))"
        ),
        f"{cells} = cute.group_modes({cells}, 3, cute.rank({cells}))",
        (
            f"{racc} = cute.make_rmem_tensor("
            f"{cells}[(None, None, None, 0)].shape, cutlass.Float32)"
        ),
        *setup,
        f"{tile_row} = {grouped.cta_tile_idx_m} * cutlass.Int32({tile_rows})",
        f"{tile_source} = {grouped.cta_tile_idx_n} * cutlass.Int32({tile_columns})",
        (
            f"{ttr_tacc_stage} = {ttr_tacc_base}[(None, None, None, None, None, "
            f"{lifecycle.acc_consumer_state}.index)]"
        ),
        f"{ttr_tacc} = cute.group_modes({ttr_tacc_stage}, 3, cute.rank({ttr_tacc_stage}))",
        f"{subtile_count} = cutlass.const_expr(cute.size({ttr_tacc}.shape, mode=[3]))",
    ]
    # The form of the subtile loop (``tcgen05_worklist_program_subtiles``):
    # the program once for every subtile a lane walks, or once inside a loop.
    looped = tcgen05_worklist_program_looped(
        df.config.get(TCGEN05_WORKLIST_PROGRAM_SUBTILES_CONFIG_KEY),
        instructions=program_instructions(first_plan.owned_nodes),
        outputs=len(first_plan.worklist.row_offsets),
        copies=-(-subtiles // groups),
    )
    # Group ``g`` of several walks subtiles ``g``, ``g + groups``, ...: a
    # trace-time loop over the group's own subtiles, whose index is then the
    # warp's, or, looped, one round's code inside a loop over the rounds.
    # Where the count does not split evenly the last round is under the
    # predicate of the groups that have a subtile in it.
    ragged = subtiles % groups != 0
    step = "        " if ragged else "    "
    rounds = -(-subtiles // groups)

    def walk(finished: Sequence[str], looped: bool) -> str:
        """The lanes' loop over the subtiles of a tile, which finishes each
        with ``finished``.  Each walk has loop variables of its own, named
        as the kernel's other variables are (no argument has their names)."""
        finish = textwrap.indent("\n".join([*per_subtile, *finished]), "    ")
        subtile = var("program_subtile")
        if groups == 1:
            unroll = "unroll=1" if looped else "unroll_full=True"
            return (
                f"for {subtile} in cutlass.range({subtile_count}, {unroll}):\n"
                f"    if {subtile} == 0:\n"
                f"        {lifecycle.acc_pipeline}.consumer_wait({lifecycle.acc_consumer_state})\n"
                f"    cute.copy({tiled_copy}, {ttr_tacc}[(None, None, None, "
                f"cutlass.Int32({subtile}))], {racc})\n"
                f"    if {subtile} == {subtile_count} - 1:\n"
                # The TMEM loads are asynchronous: fence them before the
                # release lets the MMA warp reuse the stage.
                "        cute.arch.fence_view_async_tmem_load()\n"
                "        with cute.arch.elect_one():\n"
                f"            {lifecycle.acc_pipeline}.consumer_release({lifecycle.acc_consumer_state})\n"
                f"    {first} = {cells}[(None, None, None, "
                f"cutlass.Int32({subtile}))][0]\n"
                f"    {row} = {tile_row} + cutlass.Int32({first}[{row_axis}])\n"
                + finish
            )
        local = var("program_round")
        return (
            (
                f"for {local} in cutlass.range({rounds}, unroll=1):\n"
                f"    {subtile} = cutlass.Int32({groups}) * {local} + "
                f"{value.epi_group}\n"
                if looped
                else f"for {local} in cutlass.range_constexpr({rounds}):\n"
                f"    {subtile} = cutlass.Int32({groups} * {local}) + "
                f"{value.epi_group}\n"
            )
            + (f"    if {subtile} < cutlass.Int32({subtiles}):\n" if ragged else "")
            + f"{step}cute.copy({tiled_copy}, {ttr_tacc}[(None, None, None, "
            f"{subtile})], {racc})\n"
            # Each warp releases the stage after its own last load: the empty
            # barrier counts every epilogue warp of the tile's CTAs, so the
            # MMA warp reuses the stage once every group has read its last
            # subtile. (The TMEM loads are asynchronous: fenced first.)
            f"{step}if {subtile} + cutlass.Int32({groups}) >= "
            f"cutlass.Int32({subtiles}):\n"
            f"{step}    cute.arch.fence_view_async_tmem_load()\n"
            f"{step}    with cute.arch.elect_one():\n"
            f"{step}        {lifecycle.acc_pipeline}.consumer_release("
            f"{lifecycle.acc_consumer_state})\n"
            f"{step}{first} = {cells}[(None, None, None, {subtile})][0]\n"
            f"{step}{row} = {tile_row} + cutlass.Int32({first}[{row_axis}])\n"
            + textwrap.indent(finish, step[4:])
        )

    walked = walk(chunks, looped)
    if inside:
        # A tile whose windows lie inside their buffers is walked as rows of
        # a tensor are.  Any other is walked by a loop of its own, one
        # round's code however the first is unrolled: every access of a
        # window is then under the test of its own index.
        checked_setup = ""
        if source is not None:
            # So is a tile of a group that has a row the operand does not
            # have: the loop that checks walks every tile of such a group,
            # with the source's row of each lane, and tests the rows of a
            # tensor as well.
            assert grouped.m_size is not None
            inside.append(source.inside(int(grouped.m_size)))
            checked_setup = "\n".join(source.setup()) + "\n"
            checked_chunks.insert(
                0,
                "\n".join(
                    source.row(name, row, offset) for offset, name in source_rows
                ),
            )
        walked = (
            f"if {_every(inside)}:\n"
            + textwrap.indent(walked, "    ")
            + "\nelse:\n"
            + textwrap.indent(checked_setup + walk(checked_chunks, True), "    ")
        )
    if groups != 1:
        walked = (
            # (the planner's count is the kernel's)
            f"assert {subtile_count} == {subtiles}\n"
            f"{lifecycle.acc_pipeline}.consumer_wait({lifecycle.acc_consumer_state})\n"
            + walked
        )
    body.append(
        walked
        + "\n"
        + f"if {lifecycle.epi_active}:\n"
        + emit_pipeline_advance(lifecycle.acc_consumer_state, indent="    ")
    )
    hoisted_stmts = [statement_from_string(line) for line in hoisted]
    sync_before = statement_from_string("cute.arch.sync_threads()")
    sync_after = statement_from_string("cute.arch.sync_threads()")
    main = statement_from_string(
        "if True:\n" + textwrap.indent("\n".join(body), "    ")
    )
    cute_state.register_tcgen05_per_tile_stmts([sync_before, main, sync_after])
    cute_state.register_tcgen05_epi_role_stmts([main])
    post_loop = [
        statement_from_string(line)
        for line in lifecycle.render_store_post_loop_lines(tma_store_pipeline_tail="")
    ]
    cute_state.register_tcgen05_post_loop_stmts(post_loop)
    for stmt in (*hoisted_stmts, sync_before, main, sync_after, *post_loop):
        state.add_statement(stmt)
    return ast.Constant(value=None)
