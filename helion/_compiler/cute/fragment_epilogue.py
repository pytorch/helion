"""Generic thread-local tcgen05 fragment epilogues.

The planner owns a pure, single-store slice of the live FX graph.  It admits
operators individually and interprets their logical coordinates; it never
recognizes an expression or workload pattern.  The execution envelope is
deliberately narrow: every accumulator value needed by an output must be in
the same thread-local T2R residency subtile as the other values for that
output.
"""

from __future__ import annotations

import ast
import dataclasses
from fractions import Fraction
import functools
import logging
import math
import operator
import os
import types
from typing import TYPE_CHECKING
from typing import Any
from typing import TypeVar
from typing import cast

import sympy
import torch
from torch.fx.node import Node
from torch.utils._sympy.functions import FloorDiv
from torch.utils._sympy.functions import Mod
from torch.utils._sympy.functions import PythonMod

from ... import exc
from ...language import _tracing_ops
from ...language import memory_ops
from ...language import tile_index
from ...language import view_ops
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..compile_environment import _symint_expr
from ..host_function import HostFunction
from ..indexing_strategy import exact_tile_block_ids
from ..indexing_strategy import is_block_size_index
from ..variable_origin import BlockSizeOrigin
from ..variable_origin import GridOrigin
from ..variable_origin import TileBeginOrigin
from ..variable_origin import TileIdOrigin
from .cute_fx_walk import build_inner_outputs_index_from_graphs
from .cute_fx_walk import reach_matmul_anchors
from .cute_fx_walk import walk_carrier_to_tcgen05_matmul
from .cute_reshape import _get_tile_shape
from .register_loads import host_load_is_readonly
from .register_loads import host_storages_may_alias

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ...runtime.config import Config
    from ..device_ir import GraphInfo
    from ..inductor_lowering import CodegenState

    _IndexEvaluator = Callable[[dict[str, int]], int]


_T = TypeVar("_T")

log = logging.getLogger(__name__)

_TCGEN05_FRAGMENT_SOURCE_BM = 128
_TCGEN05_FRAGMENT_SOURCE_BNS = (64, 128)
_TCGEN05_FRAGMENT_DTYPES = (torch.float16, torch.bfloat16)


@dataclasses.dataclass(frozen=True)
class Tcgen05EpilogueDecline:
    """Why the planner declined an epilogue program.

    ``E-`` codes decline the kernel's region, ``C-`` codes one configuration:

    ``E-NODE``       not an epilogue operator
    ``E-REGION``     impure or open region
    ``E-MASK``       store mask reads the accumulator or varies per element
    ``E-BOUNDS``     side load not provably in bounds
    ``E-ALIAS``      a loaded tensor may alias the destination
    ``E-STORE``      index map or dtype outside the admitted forms
    ``E-LIMIT``      a form the design admits that is not built (named)
    ``C-RESIDENCY``  ownership proof failed for this tile
    ``C-SINK``       store mode not legal for this program
    """

    code: str
    message: str
    node: str | None = None
    location: str | None = None

    def __str__(self) -> str:
        where = ""
        if self.node is not None:
            where = f" (node {self.node}"
            if self.location is not None:
                where += f" at {self.location}"
            where += ")"
        return f"{self.code}: {self.message}{where}"


class _UnsupportedFragment(Exception):
    """One decline: a reason code, a message and the FX node it is about."""

    def __init__(self, code: str, message: str, node: Node | None = None) -> None:
        super().__init__(code, message)
        self.code = code
        self.message = message
        self.node = node

    def decline(self, default_node: Node | None = None) -> Tcgen05EpilogueDecline:
        node = self.node if self.node is not None else default_node
        if node is None:
            return Tcgen05EpilogueDecline(self.code, self.message)
        location = node.meta.get("location")
        where = None
        if location:
            where = f"{os.path.basename(location.filename)}:{location.lineno}"
            if source := (location.line or "").strip():
                where += f": {source}"
        return Tcgen05EpilogueDecline(self.code, self.message, node.name, where)


class _UnplannedLoad(_UnsupportedFragment):
    """A load of one entry at a scalar of a tile that is read as its tile:
    where the walk before the later forms ended
    (``_extract_region_before_the_forms``)."""


def _tcgen05_fragment_dtype_supported(dtype: torch.dtype) -> bool:
    return dtype in _TCGEN05_FRAGMENT_DTYPES


def _tcgen05_fragment_source_layout_supported(
    *, bm: int, bn: int, input_dtype: torch.dtype
) -> bool:
    """Whether the source tile has an ownership layout the oracle can query."""
    return (
        bm == _TCGEN05_FRAGMENT_SOURCE_BM
        and bn in _TCGEN05_FRAGMENT_SOURCE_BNS
        and _tcgen05_fragment_dtype_supported(input_dtype)
    )


def _tcgen05_fragment_source_layout_reachable(
    *,
    min_bm: int,
    max_bm: int,
    min_bn: int,
    max_bn: int,
    input_dtype: torch.dtype,
) -> bool:
    """Whether a search range contains a supported source ownership layout."""
    return (
        _tcgen05_fragment_dtype_supported(input_dtype)
        and min_bm <= _TCGEN05_FRAGMENT_SOURCE_BM <= max_bm
        and any(min_bn <= bn <= max_bn for bn in _TCGEN05_FRAGMENT_SOURCE_BNS)
    )


@dataclasses.dataclass(frozen=True)
class _FragmentSlot:
    thread: int
    subtile: int
    register: int


@dataclasses.dataclass(frozen=True)
class _FragmentOwnership:
    source_shape: tuple[int, int]
    destination_shape: tuple[int, int]
    source_slots: tuple[_FragmentSlot, ...]
    destination_slots: tuple[_FragmentSlot, ...]
    source_subtile_count: int
    destination_subtile_count: int
    source_register_count: int
    destination_register_count: int
    thread_count: int


@dataclasses.dataclass(frozen=True)
class _BoundaryRegisterMap:
    boundary: Node
    index: _Index
    registers: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class _SourceSubtileProgram:
    source_subtile: int
    destination_registers: tuple[int, ...]
    boundary_registers: tuple[_BoundaryRegisterMap, ...]


@dataclasses.dataclass(frozen=True)
class _DestinationSubtileProgram:
    groups: tuple[_SourceSubtileProgram, ...]


@dataclasses.dataclass(frozen=True)
class Tcgen05WorklistRows:
    """The rows of a grouped worklist's tile, as its lowering proved them.

    ``row_index`` is the destination row of every row of the tile and
    ``valid`` the predicate of the rows the group has, both over the row
    tile.  The worklist renders them itself; a program of its epilogue names
    them in its store and reads neither.

    ``layout_loads`` are the loads of the worklist's layout that the source
    makes the two of: a group's first row and its size.  The worklist reads
    the layout in their place, in the prologue of every CTA, so a program is
    planned only for a layout that the kernel does not write
    (``_extract_worklist_regions``).
    """

    row_index: Node
    valid: Node
    m_block_id: int
    n_block_id: int
    layout_loads: tuple[Node, ...]


@dataclasses.dataclass(frozen=True)
class Tcgen05WorklistWindow:
    """Rows of a worklist program's tensor that lie in a flat buffer.

    A store of a worklist's program may name, instead of ``tensor[rows,
    columns]``, the elements

        buffer[base + rows[:, None] * pitch + columns]

    of a one-dimensional tensor: rows of ``pitch`` elements that another
    kernel laid out from element ``base`` on, where ``base = (field[index]
    // divisor) * scale`` (the division optional) is one value of the launch
    that the device reads (``worklist_window``).  ``row`` and ``column`` are
    the subscripts the planner reads as it reads those of ``tensor[rows,
    columns]``, and the buffer has ``pitch`` columns for it.  ``flat`` are
    the nodes of the index, which the program owns; ``position`` those of
    the base, which the host computes ahead of the contraction and the
    worklist reads again where its lanes need it.

    The source computes the index in the integers of its operands, which
    wrap: the base in the field's 64 bits, the sum ``base + rows * pitch`` in
    the ``row_bits`` of the rows (a base of no dimension takes the width of
    the rows it is added to, so 32-bit rows narrow it), and the sum with the
    columns in ``index_bits``.  The lanes compute the same numbers
    (``worklist_program_store._Rows``).
    """

    field: Node
    index: int
    divisor: int
    scale: int
    pitch: int
    row: object
    column: object
    flat: frozenset[Node]
    position: frozenset[Node]
    row_bits: int
    index_bits: int

    def same_place(self, other: Tcgen05WorklistWindow) -> bool:
        """Whether both name the same rows of their buffer, in the same
        integers."""
        return self.field.meta["val"] is other.field.meta["val"] and (
            self.index,
            self.divisor,
            self.scale,
            self.pitch,
            self.row_bits,
            self.index_bits,
        ) == (
            other.index,
            other.divisor,
            other.scale,
            other.pitch,
            other.row_bits,
            other.index_bits,
        )


@dataclasses.dataclass(frozen=True)
class Tcgen05WorklistProgram:
    """The register program of a grouped worklist's tile (``worklist_program``).

    A lane of the epilogue holds, per residency subtile, the accumulator
    elements at ``register_offsets`` (rows and columns of the contraction's
    physical tile) from the element of its first register; ``program`` fills
    ``len(row_offsets)`` output values from them.  Output ``j`` belongs to
    row ``row_offsets[j]`` past the row of that first element, reads the
    source columns from ``source_offsets[j]`` past its column on, and goes
    to the destination column ``column_offsets[j]`` past the destination
    column of the lane, which follows from the source column ``c`` of the
    first element: ``c // source_period * destination_period`` plus the
    entry of ``destination_base`` for ``c % source_period``.  Every lane's
    destination column is a multiple of ``destination_alignment``.

    The contraction has ``source_columns`` columns, and every lane holds
    columns of one block of ``source_block`` of them: a partial last column
    tile that ends on such a block has each of its lanes inside the
    contraction's columns or outside them, whole.

    ``elements`` says which elements of the stored value the outputs are:
    the columns of the value from the lane's first output, where that first
    one is (by ``c % source_period``, as ``destination_base``), and the
    value's columns to a cell; None when they do not step with the cells.
    Two stores with equal rows and elements compute the same elements of
    their values at the same outputs.

    ``columns`` are the first and the last destination column that the
    store writes, over the whole column axis.
    """

    transposed: bool
    register_offsets: tuple[tuple[int, int], ...]
    program: _SourceSubtileProgram
    row_offsets: tuple[int, ...]
    column_offsets: tuple[int, ...]
    source_offsets: tuple[int, ...]
    source_period: int
    destination_period: int
    destination_base: tuple[tuple[int, int], ...]
    destination_alignment: int
    source_columns: int
    source_block: int
    columns: tuple[int, int]
    elements: tuple[tuple[int, ...], tuple[tuple[int, int], ...], int] | None = None


@dataclasses.dataclass(frozen=True)
class Tcgen05FragmentEpiloguePlan:
    anchor: Node
    store_node: Node
    value_node: Node
    boundary_nodes: frozenset[Node]
    owned_nodes: frozenset[Node]
    source_shape: tuple[int, ...]
    destination_shape: tuple[int, ...]
    store_tile_sizes: tuple[int | torch.SymInt, ...]
    programs: tuple[_DestinationSubtileProgram, ...]
    source_register_count: int
    destination_register_count: int
    # The row mask the store applies (None: unmasked).
    mask_node: Node | None = None
    # The destination registers one evaluation of the mask covers, from the
    # T2R layout: all of a thread's when they lie in one row ("lane"), those
    # of one destination subtile ("subtile"), else one packet ("packet").
    mask_scope: str = "lane"
    # Registers per 16-byte packet of a thread's destination run, when the
    # layout puts every such packet on consecutive columns of one row and
    # starts it at a whole packet; 1 when it does not.
    destination_packet_registers: int = 1
    # The program is new to the planner and in none of its later source
    # forms (``_planned_before_the_forms`` does not hold and
    # ``_ordinary_forms`` names nothing): its kernel was a candidate all
    # along that no config planned, and is asked with each config what the
    # kernel of a later form is asked at bind
    # (``cute_mma._new_program_decline``).
    new_in_no_form: bool = False
    # The program of a grouped worklist's tile, which its own store epilogue
    # renders (``tcgen05/worklist_program_store.py``); None for a dense host.
    # A worklist with several stores commits the plan of its first store,
    # which owns the nodes of them all, with the others' as its peers.
    worklist: Tcgen05WorklistProgram | None = None
    worklist_peers: tuple[Tcgen05FragmentEpiloguePlan, ...] = ()

    @property
    def changes_shape(self) -> bool:
        return self.source_shape != self.destination_shape

    @property
    def streaming_program(self) -> _SourceSubtileProgram | None:
        """One source fragment produces one equal-sized destination fragment."""
        if self.changes_shape or not self.programs:
            return None
        first = self.programs[0]
        if len(first.groups) != 1:
            return None
        program = first.groups[0]
        if program.source_subtile != 0 or program.destination_registers != tuple(
            range(self.destination_register_count)
        ):
            return None
        signature = (
            program.destination_registers,
            tuple(
                (mapping.boundary, mapping.index, mapping.registers)
                for mapping in program.boundary_registers
            ),
        )
        for destination_subtile, current in enumerate(self.programs):
            if len(current.groups) != 1:
                return None
            group = current.groups[0]
            if group.source_subtile != destination_subtile:
                return None
            current_signature = (
                group.destination_registers,
                tuple(
                    (mapping.boundary, mapping.index, mapping.registers)
                    for mapping in group.boundary_registers
                ),
            )
            if current_signature != signature:
                return None
        return program


@functools.lru_cache(maxsize=16)
def _query_tcgen05_fragment_ownership(
    *,
    bm: int,
    bn: int,
    bk: int,
    destination_bm: int,
    destination_bn: int,
    input_dtype: torch.dtype,
    output_dtype: torch.dtype,
) -> _FragmentOwnership:
    """Query the exact CuTe T2R layout without compiling or launching a kernel."""
    if (
        not _tcgen05_fragment_source_layout_supported(
            bm=bm, bn=bn, input_dtype=input_dtype
        )
        or destination_bm != bm
        or destination_bn <= 0
        or destination_bn % 32
        or destination_bn > bn
        or not _tcgen05_fragment_dtype_supported(output_dtype)
    ):
        raise _UnsupportedFragment(
            "C-RESIDENCY",
            f"no thread-local ownership layout for a {bm}x{bn} {input_dtype} tile "
            f"stored as {destination_bm}x{destination_bn} {output_dtype} "
            f"(source {_TCGEN05_FRAGMENT_SOURCE_BM} x "
            f"{' or '.join(map(str, _TCGEN05_FRAGMENT_SOURCE_BNS))}, destination "
            "columns a multiple of 32)",
        )

    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import tcgen05
    from cutlass.utils import blackwell_helpers
    from cutlass.utils.gemm import sm100
    from cutlass.utils.layout import LayoutEnum

    from ._mlir_compat import ir

    input_type = cutlass.BFloat16 if input_dtype is torch.bfloat16 else cutlass.Float16
    output_type = (
        cutlass.BFloat16 if output_dtype is torch.bfloat16 else cutlass.Float16
    )

    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            tiled_mma = blackwell_helpers.make_trivial_tiled_mma(
                input_type,
                input_type,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.MN,
                cutlass.Float32,
                tcgen05.CtaGroup.ONE,
                (bm, bn),
                tcgen05.OperandSource.SMEM,
            )
            accumulator = tiled_mma.make_fragment_C(
                cute.append(tiled_mma.partition_shape_C((bm, bn)), 1)
            )
            tmem_ptr = cute.make_ptr(
                cutlass.Float32,
                0,
                cute.AddressSpace.tmem,
                assumed_align=16,
            )
            tacc = sm100.transform_partitioned_tensor_layout(
                cute.make_tensor(tmem_ptr, accumulator.layout)
            )
            epilogue_tile = blackwell_helpers.compute_epilogue_tile_shape(
                (bm, bn),
                False,
                LayoutEnum.ROW_MAJOR,
                output_type,
                layout_c=LayoutEnum.ROW_MAJOR,
                elem_ty_c=output_type,
            )
            descriptor = types.SimpleNamespace(
                cta_tile_shape_mnk=(bm, bn, bk),
                c_layout=LayoutEnum.ROW_MAJOR,
                c_dtype=output_type,
                acc_dtype=cutlass.Float32,
            )
            copy_atom = blackwell_helpers.get_tmem_load_op(
                descriptor.cta_tile_shape_mnk,
                descriptor.c_layout,
                descriptor.c_dtype,
                descriptor.acc_dtype,
                epilogue_tile,
                False,
            )
            tacc_epilogue = cute.flat_divide(tacc, epilogue_tile)
            tiled_copy = tcgen05.make_tmem_copy(
                copy_atom, tacc_epilogue[(None, None, 0, 0, 0)]
            )
            thread_count = int(
                cute.size(tiled_copy.layout_dst_tv_tiled.shape, mode=[0])
            )

            def query(
                shape: tuple[int, int],
            ) -> tuple[tuple[_FragmentSlot, ...], int, int]:
                coordinates = cute.make_identity_tensor(shape)
                divided = cute.flat_divide(coordinates, epilogue_tile)
                fragments = []
                for thread in range(thread_count):
                    partitioned = tiled_copy.get_slice(thread).partition_D(divided)
                    grouped = cast(
                        "Any",
                        cute.group_modes(partitioned, 3, cute.rank(partitioned)),
                    )
                    fragments.append(
                        tuple(
                            grouped[(None, None, None, subtile)]
                            for subtile in range(
                                int(cute.size(grouped.shape, mode=[3]))
                            )
                        )
                    )
                if not fragments or not fragments[0]:
                    raise _UnsupportedFragment(
                        "C-RESIDENCY", f"the T2R copy of a {shape} tile has no fragment"
                    )
                representative = fragments[0][0]
                register_count = int(cute.size(representative))
                representative_layout = str(representative.layout)
                representative_base = tuple(map(int, representative.iterator))
                offsets = tuple(
                    tuple(
                        int(coord) - base
                        for coord, base in zip(
                            representative[register],
                            representative_base,
                            strict=True,
                        )
                    )
                    for register in range(register_count)
                )
                subtile_count = len(fragments[0])
                slots: list[_FragmentSlot | None] = [None] * math.prod(shape)
                for thread, thread_fragments in enumerate(fragments):
                    if len(thread_fragments) != subtile_count:
                        raise _UnsupportedFragment(
                            "C-RESIDENCY",
                            f"threads of a {shape} tile own different subtile counts",
                        )
                    for subtile, fragment in enumerate(thread_fragments):
                        if (
                            str(fragment.layout) != representative_layout
                            or int(cute.size(fragment)) != register_count
                        ):
                            raise _UnsupportedFragment(
                                "C-RESIDENCY",
                                f"fragments of a {shape} tile differ in layout",
                            )
                        base = tuple(map(int, fragment.iterator))
                        for register, offset in enumerate(offsets):
                            coordinate = tuple(
                                component + delta
                                for component, delta in zip(base, offset, strict=True)
                            )
                            if (
                                len(coordinate) != 2
                                or not 0 <= coordinate[0] < shape[0]
                                or not 0 <= coordinate[1] < shape[1]
                            ):
                                raise _UnsupportedFragment(
                                    "C-RESIDENCY",
                                    f"a fragment of a {shape} tile leaves the tile",
                                )
                            flat = coordinate[0] * shape[1] + coordinate[1]
                            if slots[flat] is not None:
                                raise _UnsupportedFragment(
                                    "C-RESIDENCY",
                                    f"two registers own one element of a {shape} tile",
                                )
                            slots[flat] = _FragmentSlot(thread, subtile, register)
                if any(slot is None for slot in slots):
                    raise _UnsupportedFragment(
                        "C-RESIDENCY", f"no register owns an element of a {shape} tile"
                    )
                return (
                    tuple(cast("_FragmentSlot", slot) for slot in slots),
                    subtile_count,
                    register_count,
                )

            source_slots, source_subtiles, source_registers = query((bm, bn))
            if (destination_bm, destination_bn) == (bm, bn):
                destination_slots = source_slots
                destination_subtiles = source_subtiles
                destination_registers = source_registers
            else:
                (
                    destination_slots,
                    destination_subtiles,
                    destination_registers,
                ) = query((destination_bm, destination_bn))

    return _FragmentOwnership(
        (bm, bn),
        (destination_bm, destination_bn),
        source_slots,
        destination_slots,
        source_subtiles,
        destination_subtiles,
        source_registers,
        destination_registers,
        thread_count,
    )


def _destination_lane_facts(
    ownership: _FragmentOwnership, itemsize: int
) -> tuple[str, int]:
    """What the T2R layout proves about a thread's destination registers.

    Returns the scope of one row predicate (``Tcgen05FragmentEpiloguePlan.
    mask_scope``) and the registers per aligned 16-byte packet
    (``destination_packet_registers``).
    """
    columns = ownership.destination_shape[1]
    lanes: dict[tuple[int, int], dict[int, tuple[int, int]]] = {}
    for flat, slot in enumerate(ownership.destination_slots):
        lanes.setdefault((slot.thread, slot.subtile), {})[slot.register] = divmod(
            flat, columns
        )
    thread_rows: dict[int, set[int]] = {}
    subtile_rows = True
    for (thread, _subtile), registers in lanes.items():
        rows = {row for row, _column in registers.values()}
        subtile_rows &= len(rows) == 1
        thread_rows.setdefault(thread, set()).update(rows)
    if all(len(rows) == 1 for rows in thread_rows.values()):
        scope = "lane"
    else:
        scope = "subtile" if subtile_rows else "packet"
    packet = 16 // itemsize
    aligned = (
        packet > 1
        and ownership.destination_register_count % packet == 0
        and all(
            registers[first][1] % packet == 0
            and all(
                registers[first + offset]
                == (registers[first][0], registers[first][1] + offset)
                for offset in range(packet)
            )
            for registers in lanes.values()
            for first in range(0, ownership.destination_register_count, packet)
        )
    )
    return scope, packet if aligned else 1


@dataclasses.dataclass(frozen=True)
class _Region:
    store: Node
    value: Node
    owned: frozenset[Node]
    boundaries: frozenset[Node]
    # The store's row mask, which the program applies (None for an unmasked
    # store).
    mask: Node | None = None
    # ``_ordinary_forms`` of the region.
    ordinary_forms: tuple[str, ...] = ()
    # ``_planned_before_the_forms`` of the region.
    planned_before: bool = False
    # The host's values a program names without owning them: the row index
    # and the row predicate of a grouped worklist (the region of a worklist's
    # program has them, and no other region does).
    leaves: frozenset[Node] = frozenset()


_RESHAPE_TARGETS = {
    torch.ops.aten.reshape.default,
    torch.ops.aten._unsafe_view.default,
    torch.ops.aten.view.default,
}
_PERMUTE_TARGETS = {
    torch.ops.aten.permute.default,
    torch.ops.aten.transpose.int,
    torch.ops.aten.t.default,
}
_SHAPE_TARGETS = {
    *_RESHAPE_TARGETS,
    *_PERMUTE_TARGETS,
    torch.ops.aten.expand.default,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.squeeze.dim,
    view_ops.subscript,
    view_ops.split,
    view_ops.join,
}


def _is_literal_scalar(node: Node) -> bool:
    value = node.meta.get("val")
    return (
        node.op == "call_function"
        and node.target is torch.ops.aten.scalar_tensor.default
        and len(node.args) == 1
        and isinstance(node.args[0], (bool, int, float))
        and isinstance(value, torch.Tensor)
        and value.ndim == 0
        and value.dtype
        in (
            torch.bool,
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        )
    )


def _is_literal_fill(node: Node) -> bool:
    """A tensor of any shape that holds one literal (``torch.full_like(x,
    1.0)``): a constant operand of the program of a grouped worklist."""
    value = node.meta.get("val")
    return (
        node.op == "call_function"
        and node.target is torch.ops.aten.full.default
        and len(node.args) == 2
        and isinstance(node.args[1], (bool, int, float))
        and isinstance(value, torch.Tensor)
        and value.dtype in (torch.float16, torch.bfloat16, torch.float32)
    )


def _where_inputs(node: Node) -> tuple[Node, ...] | None:
    if node.target is not torch.ops.aten.where.self or len(node.args) != 3:
        return None
    if not all(
        isinstance(arg, Node) and isinstance(arg.meta.get("val"), torch.Tensor)
        for arg in node.args
    ):
        return None
    inputs = cast("tuple[Node, ...]", node.args)
    if inputs[0].meta["val"].dtype is not torch.bool:
        return None
    return inputs


def _is_uniform_integer(value: object) -> bool:
    return isinstance(value, (int, torch.SymInt)) and not isinstance(value, bool)


def _pointwise_operands(node: Node) -> tuple[Node, ...] | None:
    """The value operands of an element-wise node, in its lowering's order.

    Every operand is a tensor.  Integer and boolean results (index and mask
    arithmetic) also take integers that are uniform over a tile, such as
    ``tile.begin // 2``.
    """
    from ..inductor_lowering import PointwiseLowering

    lowering = node.meta.get("lowering")
    if not isinstance(lowering, PointwiseLowering):
        return None
    operands = lowering.input_nodes(node)
    tensors = [
        operand
        for operand in operands
        if isinstance(operand.meta.get("val"), torch.Tensor)
    ]
    if not tensors:
        return None
    if len(tensors) == len(lowering.input_names):
        return tuple(tensors)
    value = node.meta.get("val")
    if (
        len(operands) != len(lowering.input_names)
        or not isinstance(value, torch.Tensor)
        or value.dtype.is_floating_point
        or value.dtype.is_complex
        or not all(
            isinstance(operand.meta.get("val"), torch.Tensor)
            or _is_uniform_integer(operand.meta.get("val"))
            for operand in operands
        )
    ):
        return None
    return tuple(operands)


def _lane_instruction_operands(node: Node) -> tuple[Node, ...] | None:
    """The operands of an instruction over single lanes.

    ``hl.inline_asm_elementwise`` of pure scalar arithmetic
    (``is_pure_scalar_assembly``) with one result and no packing: a register
    program computes it like any other operator, once per output.

    Two instructions that pass that test are left to the scalar lowering:
    one with a read-write constraint (``+``), which that lowering refuses
    by name (``inline_asm_ops``: the compiler misbinds it), and one without
    an input, whose operand tuple the emitter here would write empty.
    """
    from ...language.inline_asm_ops import inline_asm_elementwise
    from .pure_lane_packets import is_pure_scalar_assembly

    if node.target is not inline_asm_elementwise or len(node.args) != 6:
        return None
    asm, constraints, operands, dtype, is_pure, pack = node.args
    if not (
        pack == 1
        and isinstance(dtype, torch.dtype)
        and isinstance(node.meta.get("val"), torch.Tensor)
        and isinstance(operands, (list, tuple))
        and operands
        and all(
            isinstance(operand, Node)
            and isinstance(operand.meta.get("val"), torch.Tensor)
            for operand in operands
        )
        and is_pure_scalar_assembly(asm, constraints, is_pure)
        and "+" not in cast("str", constraints)
    ):
        return None
    return tuple(cast("Node", operand) for operand in operands)


def _pointwise_inputs(node: Node) -> tuple[Node, ...] | None:
    """The tensor operands of an element-wise node."""
    operands = _pointwise_operands(node)
    if operands is None:
        return None
    return tuple(
        operand
        for operand in operands
        if isinstance(operand.meta.get("val"), torch.Tensor)
    )


def _is_split_getitem(node: Node) -> bool:
    base = node.args[0] if node.args else None
    index = node.args[1] if len(node.args) > 1 else None
    return (
        node.op == "call_function"
        and node.target is operator.getitem
        and isinstance(base, Node)
        and base.target is view_ops.split
        and index in (0, 1)
    )


def _is_host_tensor(node: Node) -> bool:
    return node.op == "call_function" and node.target is _tracing_ops._host_tensor


def _shape_only_subscript(node: Node) -> bool:
    source = node.args[0] if node.args else None
    indices = node.args[1] if len(node.args) > 1 else None
    source_value = source.meta.get("val") if isinstance(source, Node) else None
    output_value = node.meta.get("val")
    return bool(
        isinstance(source_value, torch.Tensor)
        and isinstance(output_value, torch.Tensor)
        and isinstance(indices, (list, tuple))
        and all(
            index is None or (isinstance(index, slice) and index == slice(None))
            for index in indices
        )
        and sum(isinstance(index, slice) for index in indices) == source_value.ndim
        and len(indices) == output_value.ndim
    )


def _is_iota(node: Node) -> bool:
    return node.op == "call_function" and node.target is torch.ops.prims.iota.default


def _iota_terms(node: Node) -> tuple[object, object]:
    """``(start, step)`` of an ``hl.arange``: element ``i`` is ``start + step * i``."""
    start: object = node.kwargs.get("start", 0)
    step: object = node.kwargs.get("step", 1)
    return (
        start.meta.get("val") if isinstance(start, Node) else start,
        step.meta.get("val") if isinstance(step, Node) else step,
    )


def _uniform_block_ids(value: object, node: Node | None) -> set[int]:
    """The blocks whose tile begin a tile-uniform integer reads."""
    block_ids: set[int] = set()

    def record(
        current: sympy.Expr, origin: BlockSizeOrigin | GridOrigin | None
    ) -> None:
        if isinstance(origin, BlockSizeOrigin):
            _uniform_block_extent(origin.block_id, node)
        elif isinstance(origin, GridOrigin):
            block_ids.add(
                CompileEnvironment.current().canonical_block_id(origin.block_id)
            )

    # Provenance needs only the leaves. Evaluating the arithmetic with a
    # fabricated tile begin can turn a valid divisor into zero.
    _walk_uniform_index(value, node, record)
    return block_ids


def _tile_index_block_ids(
    node: Node, *, before_the_forms: bool = False, seen: set[Node] | None = None
) -> set[int]:
    """Return tile-index provenance, rejecting data-derived indices.

    ``before_the_forms`` also rejects the later forms of index algebra, an
    ``hl.arange`` and a scalar operand (``_extract_region_before_the_forms``).
    """
    # The caller unions every leaf of the DAG. A second path to a node
    # contributes no new block and need not walk its operands again.
    if seen is None:
        seen = set()
    if node in seen:
        return set()
    seen.add(node)
    if node.target is tile_index:
        size_node = node.args[0] if node.args else None
        size = size_node.meta.get("val") if isinstance(size_node, Node) else size_node
        block_id = (
            CompileEnvironment.current().get_block_id(size)
            if isinstance(size, (int, torch.SymInt, sympy.Basic))
            else None
        )
        if block_id is not None:
            return {block_id}
    if _is_iota(node) and not before_the_forms:
        return set().union(
            *(_uniform_block_ids(term, node) for term in _iota_terms(node))
        )
    source = node.args[0] if node.args else None
    shape_target = node.target in _RESHAPE_TARGETS | _PERMUTE_TARGETS | {
        torch.ops.aten.expand.default,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.squeeze.dim,
        view_ops.subscript,
    }
    if isinstance(source, Node) and (
        shape_target or (node.target is memory_ops.load and not _is_host_tensor(source))
    ):
        if node.target is not view_ops.subscript or _shape_only_subscript(node):
            return _tile_index_block_ids(
                source, before_the_forms=before_the_forms, seen=seen
            )
    if _is_split_getitem(node):
        split = node.args[0]
        assert isinstance(split, Node)
        split_source = split.args[0]
        if isinstance(split_source, Node):
            return _tile_index_block_ids(
                split_source, before_the_forms=before_the_forms, seen=seen
            )
    if (operands := _pointwise_operands(node)) is not None and (
        not before_the_forms
        or all(
            isinstance(operand.meta.get("val"), torch.Tensor) for operand in operands
        )
    ):
        # Index arithmetic remains rooted exclusively in tile coordinates.
        # The committed renderer evaluates the owned arithmetic independently
        # for each logical lane; this step only rejects host/data provenance.
        block_ids: set[int] = set()
        for operand in operands:
            value = operand.meta.get("val")
            if isinstance(value, torch.Tensor):
                block_ids.update(
                    _tile_index_block_ids(
                        operand, before_the_forms=before_the_forms, seen=seen
                    )
                )
            elif operand not in seen:
                seen.add(operand)
                block_ids.update(_uniform_block_ids(value, operand))
        return block_ids
    raise _UnsupportedFragment(
        "E-NODE", "index is not derived from tile coordinates", node
    )


def _tile_index_roots(node: Node, *, seen: set[Node] | None = None) -> set[Node]:
    """The ``tile.index`` nodes an index expression reads.

    Each read of a tile's index is a node of its own: ``i // 2 * 2 + i % 2``
    written with ``tile.index`` twice has two.
    """
    if seen is None:
        seen = set()
    if node in seen:
        return set()
    seen.add(node)
    if node.target is tile_index:
        return {node}
    source = node.args[0] if node.args else None
    shape_target = node.target in _RESHAPE_TARGETS | _PERMUTE_TARGETS | {
        torch.ops.aten.expand.default,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.squeeze.dim,
        view_ops.subscript,
    }
    if isinstance(source, Node) and (
        shape_target or (node.target is memory_ops.load and not _is_host_tensor(source))
    ):
        if node.target is not view_ops.subscript or _shape_only_subscript(node):
            return _tile_index_roots(source, seen=seen)
    if _is_split_getitem(node):
        split = node.args[0]
        assert isinstance(split, Node)
        split_source = split.args[0]
        if isinstance(split_source, Node):
            return _tile_index_roots(split_source, seen=seen)
    if (pointwise_inputs := _pointwise_inputs(node)) is not None:
        return set().union(
            *(_tile_index_roots(arg, seen=seen) for arg in pointwise_inputs)
        )
    raise _UnsupportedFragment(
        "E-NODE", "index is not derived from tile coordinates", node
    )


def _reads_one_tile_index(subscript: object) -> bool:
    """Whether a store subscript is an index tensor over one ``tile.index``
    node, whose tile has a size: what the planner asked of each subscript of
    a store that changes the tile's shape, before the later forms."""
    if not isinstance(subscript, Node) or not isinstance(
        subscript.meta.get("val"), torch.Tensor
    ):
        return False
    try:
        roots = _tile_index_roots(subscript)
    except _UnsupportedFragment:
        return False
    if len(roots) != 1:
        return False
    (root,) = roots
    size_node = root.args[0] if root.args else None
    size = size_node.meta.get("val") if isinstance(size_node, Node) else size_node
    return isinstance(size, (int, torch.SymInt))


def _tile_index_uses_arithmetic(node: Node) -> bool:
    """Whether tile-derived addressing needs an explicit bounds predicate."""
    if _pointwise_inputs(node) is not None or _is_iota(node):
        return True
    source = node.args[0] if node.args else None
    shape_target = node.target in _RESHAPE_TARGETS | _PERMUTE_TARGETS | {
        torch.ops.aten.expand.default,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.squeeze.dim,
        view_ops.subscript,
    }
    if isinstance(source, Node) and (
        shape_target or (node.target is memory_ops.load and not _is_host_tensor(source))
    ):
        if node.target is not view_ops.subscript or _shape_only_subscript(node):
            return _tile_index_uses_arithmetic(source)
    if _is_split_getitem(node):
        split = node.args[0]
        assert isinstance(split, Node)
        split_source = split.args[0]
        return isinstance(split_source, Node) and _tile_index_uses_arithmetic(
            split_source
        )
    return False


def _fragment_store_block_ids(
    subscripts: Sequence[object], *, before_the_forms: bool = False
) -> tuple[int, ...] | None:
    """Recover tile provenance through shape and integer-index arithmetic.

    A subscript is an index tensor, which must read exactly one block, an
    exact tile (its block size) or the begin of a unit tile
    (``tile.begin``, the tile's coordinate).  An expression of a tile's
    begin (``batches - 1 - tile.begin``) names no block: the kernel is no
    candidate, and keeps the lowering it has.
    """
    env = CompileEnvironment.current()
    result: list[int] = []
    try:
        for subscript in subscripts:
            node = subscript if isinstance(subscript, Node) else None
            value = subscript if node is None else node.meta.get("val")
            if node is not None and isinstance(value, torch.Tensor):
                block_ids = _tile_index_block_ids(
                    node, before_the_forms=before_the_forms
                )
                if len(block_ids) != 1:
                    return None
                (block_id,) = block_ids
            elif isinstance(value, torch.SymInt):
                block_id = env.get_block_id(value)
                if block_id is None:
                    return None
            else:
                return None
            result.append(block_id)
    except _UnsupportedFragment:
        return None
    return tuple(result)


def _fragment_store_tile_sizes(
    block_ids: Sequence[int],
) -> tuple[int | torch.SymInt, ...]:
    """Per destination axis, the block size whose tile begin addresses it."""
    env = CompileEnvironment.current()
    return tuple(env.block_sizes[block_id].var for block_id in block_ids)


def _extent_matches_block(extent: int | torch.SymInt, block_id: int) -> bool:
    env = CompileEnvironment.current()
    size = env.block_sizes[env.canonical_block_id(block_id)].size
    return isinstance(size, (int, torch.SymInt)) and env.known_equal(extent, size)


def _has_fresh_output_allocation(node: Node) -> bool:
    """Prove a direct allocation cannot alias inputs or other host tensors."""
    from ..host_function import HostFunction

    name = node.args[0]
    body = HostFunction.current().body
    bindings = [
        child
        for statement in body
        for child in ast.walk(statement)
        if isinstance(child, ast.Name)
        and isinstance(child.ctx, ast.Store)
        and child.id == name
    ]
    if len(bindings) != 1:
        return False
    if any(
        isinstance(child, ast.Name)
        and isinstance(child.ctx, ast.Load)
        and child.id == name
        for statement in body
        if not isinstance(statement, ast.Return)
        and not (
            isinstance(statement, ast.For)
            and isinstance(statement.iter, ast.Call)
            and ast.unparse(statement.iter.func) in {"hl.tile", "hl.grid"}
        )
        for child in ast.walk(statement)
    ):
        return False
    for statement in body:
        if (
            isinstance(statement, ast.Assign)
            and statement.targets == bindings
            and isinstance(statement.value, ast.Call)
            and isinstance(statement.value.func, ast.Attribute)
            and isinstance(statement.value.func.value, ast.Name)
            and statement.value.func.value.id == "torch"
            and statement.value.func.attr in {"empty", "empty_like"}
            and all(
                keyword.arg is not None
                and (
                    keyword.arg != "out"
                    or (
                        isinstance(keyword.value, ast.Constant)
                        and keyword.value.value is None
                    )
                )
                for keyword in statement.value.keywords
            )
        ):
            return True
    return False


def _load_has_uniform_index(node: Node) -> bool:
    """Whether a host load reads at a tile-uniform integer such as ``tile.begin``."""
    indices = node.args[1] if len(node.args) > 1 else None
    return isinstance(indices, (list, tuple)) and any(
        isinstance(index, Node)
        and _is_uniform_integer(value := index.meta.get("val"))
        and not is_block_size_index(value)
        for index in indices
    )


def _ordinary_forms(
    store: Node, owned: Collection[Node], *, carriers: bool
) -> tuple[str, ...]:
    """The source forms of a region that no plan took before.

    A program that subscripts its store and its side loads by tiles and
    ``tile.index`` tensors (a store also by a tile's begin beside them:
    ``out[tile.begin, rows, columns]``), and computes element-wise on
    tensors, is the form this planner has taken as a candidate from the
    start: every config of such a kernel is a tcgen05 config.  The forms
    named here were admitted later, into kernels that compiled through the
    generic lowering until then, or not at all: a load of one entry at a
    scalar of a tile ended its kernel's bind, and one at another integer
    left its kernel a candidate that no config planned
    (``_extract_region_before_the_forms``). The planner's admission still
    requires the interleaved split-panel form
    (``cute_mma._ordinary_epilogue_decline``).  ``carriers`` says that a
    carrier of the accumulator sits between the contraction and the
    program.
    """
    forms: list[str] = []
    if len(store.args) > 3 and store.args[3] is not None:
        forms.append("store mask")
    if any(_is_iota(node) for node in owned):
        forms.append("hl.arange")
    if any(
        (operands := _pointwise_operands(node)) is not None
        and not all(
            isinstance(operand.meta.get("val"), torch.Tensor) for operand in operands
        )
        for node in owned
    ):
        forms.append("scalar operand")
    if any(
        node.target is memory_ops.load and _load_has_uniform_index(node)
        for node in owned
    ):
        forms.append("scalar side-load index")
    if carriers:
        forms.append("accumulator carrier")
    return tuple(forms)


def _planned_before_the_forms(
    subscripts: Sequence[object],
    value: Node,
    boundaries: Collection[Node],
    ordinary_forms: tuple[str, ...],
) -> bool:
    """Whether the planner took such a program before the later forms.

    Its plan then, in the terms that no config decides: a value of rank 3,
    read from accumulator tiles of rank 3 (it asked for ``(1, bm, bn)``),
    in none of the later source forms (``_ordinary_forms``), stored at the
    kernel's exact tiles or through an index tensor for every subscript.
    Exact tiles take a value of the tile's shape and no other.  Of index
    tensors that change the tile's shape it asked more: one ``tile.index``
    node in each subscript (``_reads_one_tile_index``), from which it took
    the sizes of the destination tile.  A true answer says the program's
    source form alone.  The earlier plan made its proofs under each config,
    and this predicate asks none of them: a destination of the
    contraction's extents at the tile's ratio, the store's identity proof,
    the ownership proof.  A program that the earlier plan refused under
    every config for one of them (an output a batch larger than the
    operands, a rotated store) counts as planned before.

    A program this does not hold for is new with the forms, also where the
    planner made a candidate of its kernel all along and refused it under
    every config (a rank-2 value, tiles and index tensors mixed in the
    store, a compacting subscript that reads its tile's index twice).  Each
    check that came with the forms asks this one question and applies to
    every such program: what its kernel must hold, no effect beside the
    store and no loop that begins elsewhere than at 0
    (``cute_mma._new_program_decline``), the calls of an Inductor graph or
    of a module exported without its storage facts, and a store that leads
    with the batch tile, which a program planned before keeps (both in
    ``_extract_store_region``).  The proofs of the store's subscripts, of
    the index arithmetic, of the bounds and of the aliases are made for
    every program.
    """
    if (
        ordinary_forms
        or value.meta["val"].ndim != 3
        or any(boundary.meta["val"].ndim != 3 for boundary in boundaries)
    ):
        return False
    if exact_tile_block_ids(CompileEnvironment.current(), subscripts) is not None:
        return True
    if not all(
        isinstance(subscript, Node)
        and isinstance(subscript.meta.get("val"), torch.Tensor)
        for subscript in subscripts
    ):
        return False
    return _keeps_tile_shape(value, boundaries) or all(
        _reads_one_tile_index(subscript) for subscript in subscripts
    )


def _is_tile_begin(value: object) -> bool:
    """Whether a scalar is the begin of a tile (``tile.begin``, an
    ``hl.grid`` index): not the tile's end, id or count, which carry its
    block as well."""
    expr = _symint_expr(value) if isinstance(value, torch.SymInt) else None
    if not isinstance(expr, sympy.Symbol):
        return False
    info = HostFunction.current().expr_to_origin.get(expr)
    origin = None if info is None else info.origin
    return isinstance(origin, TileBeginOrigin) or type(origin) is GridOrigin


def _is_id_of_a_unit_tile(value: object, config: Config) -> bool:
    """Whether a scalar is the id of a tile that ``config`` makes one element
    wide: ``begin // 1``, the tile's begin."""
    expr = _symint_expr(value) if isinstance(value, torch.SymInt) else None
    if not isinstance(expr, sympy.Symbol):
        return False
    info = HostFunction.current().expr_to_origin.get(expr)
    origin = None if info is None else info.origin
    if not isinstance(origin, TileIdOrigin):
        return False
    env = CompileEnvironment.current()
    size = env.block_sizes[origin.block_id].from_config(config)
    return isinstance(size, int) and size == 1


def _prove_uniform_index_in_bounds(value: object, extent: object, node: Node) -> None:
    """A tile-uniform index stays inside an axis of ``extent`` elements.

    The index is evaluated over every tile begin of the blocks it reads
    (interval arithmetic over their static extents): no runtime predicate
    guards the load.
    """
    index = _uniform_index(value, node, begin=_begin_variable)
    interval = _semantic_interval(
        index.semantic,
        {symbol: (lower, upper) for symbol, lower, upper in index.bounds},
    )
    if (
        not isinstance(extent, int)
        or interval is None
        or interval[0] < 0
        or interval[1] > extent - 1
    ):
        span = (
            "an unbounded range"
            if interval is None
            else f"[{interval[0]}, {interval[1]}]"
        )
        raise _UnsupportedFragment(
            "E-BOUNDS",
            f"side-load index {index.semantic} spans {span} of an axis of "
            f"{extent} elements",
            node,
        )
    _int32_range(index, node)


def _require_int32(lower: Fraction, upper: Fraction, what: object, node: Node) -> None:
    if lower < -(2**31) or upper > 2**31 - 1:
        raise _UnsupportedFragment(
            "E-LIMIT",
            f"index arithmetic {what} computes a value in [{lower}, {upper}], "
            "outside Int32 (64-bit index arithmetic is not built)",
            node,
        )


def _int32_range(
    index: _Index, node: Node, *, required: bool = True
) -> tuple[Fraction, Fraction]:
    """The range of ``index``, computed the way ``_Index.render`` computes it.

    The renderer evaluates tile-uniform integers and ``hl.arange`` elements in
    ``cutlass.Int32``, whatever dtype the result is cast to.  This interprets
    the index over the ranges of its variables and declines a variable, a
    constant, a partial sum or product, a quotient or a remainder that can
    leave that type, and a divisor that can be zero.  Without ``required``
    the range is the index's over the integers: only the divisor is checked.
    """

    def checked(lower: Fraction, upper: Fraction) -> tuple[Fraction, Fraction]:
        if required:
            _require_int32(lower, upper, index.semantic, node)
        return lower, upper

    def fold(
        parts: tuple[tuple[Fraction, Fraction], ...], multiply: bool
    ) -> tuple[Fraction, Fraction]:
        result = parts[0]
        for part in parts[1:]:
            if multiply:
                products = [left * right for left in result for right in part]
                result = checked(min(products), max(products))
            else:
                result = checked(result[0] + part[0], result[1] + part[1])
        return result

    def nonzero(divisor: tuple[Fraction, Fraction]) -> None:
        if divisor[0] <= 0 <= divisor[1]:
            raise _UnsupportedFragment(
                "E-LIMIT",
                f"index arithmetic {index.semantic} divides by a value that can "
                "be zero",
                node,
            )

    def floor_divide(
        numerator: tuple[Fraction, Fraction], denominator: tuple[Fraction, Fraction]
    ) -> tuple[Fraction, Fraction]:
        nonzero(denominator)
        quotients = [
            Fraction(math.floor(left / right))
            for left in numerator
            for right in denominator
        ]
        return checked(min(quotients), max(quotients))

    def modulo(
        numerator: tuple[Fraction, Fraction], denominator: tuple[Fraction, Fraction]
    ) -> tuple[Fraction, Fraction]:
        # Python's remainder has the divisor's sign and a smaller magnitude.
        nonzero(denominator)
        if denominator[0] > 0:
            return Fraction(0), denominator[1] - 1
        return denominator[0] + 1, Fraction(0)

    def power(
        base: tuple[Fraction, Fraction], exponent: int
    ) -> tuple[Fraction, Fraction]:
        # One value raised to a power: an even power is never negative.
        ends = [base[0] ** exponent, base[1] ** exponent]
        if exponent % 2 == 0 and base[0] <= 0 <= base[1]:
            return checked(Fraction(0), max(ends))
        return checked(min(ends), max(ends))

    return _interpret_index(
        index.semantic,
        {
            str(symbol): checked(Fraction(lower), Fraction(upper))
            for symbol, lower, upper in index.bounds
        },
        constant=lambda value: checked(Fraction(value), Fraction(value)),
        add=lambda parts: fold(parts, multiply=False),
        multiply=lambda parts: fold(parts, multiply=True),
        floor_divide=floor_divide,
        modulo=modulo,
        power=power,
    )


def _require_no_wrap(symbol: str, left: _Index, right: _Index, node: Node) -> None:
    """``left <symbol> right`` stays inside the integer dtype of ``node``.

    The proofs interpret index arithmetic over the integers, where
    ``((i + 10**9) * 3) // 3 - 10**9`` is ``i``.  The program computes each
    operation in its tensor's dtype and wraps past the dtype's ends, so an
    operation that is not proved to stay inside the dtype is declined: the
    program's index may then not be the one the proof simplifies it to.
    The proof is by the ranges of the two operands, each taken alone: it
    also declines arithmetic whose operands cancel at the dtype's ends.
    """
    dtype = node.meta["val"].dtype
    limits = torch.iinfo(dtype)
    a, b = (_int32_range(operand, node, required=False) for operand in (left, right))
    expression = f"({left.semantic}) {symbol} ({right.semantic})"
    if symbol == "+":
        lower, upper = a[0] + b[0], a[1] + b[1]
    elif symbol == "-":
        lower, upper = a[0] - b[1], a[1] - b[0]
    elif symbol == "*":
        products = [x * y for x in a for y in b]
        lower, upper = min(products), max(products)
    else:
        assert symbol == "//", symbol
        if b[0] <= 0 <= b[1]:
            raise _UnsupportedFragment(
                "E-LIMIT",
                f"index arithmetic {expression} divides by a value that can be zero",
                node,
            )
        quotients = [Fraction(math.floor(x / y)) for x in a for y in b]
        lower, upper = min(quotients), max(quotients)
    if lower < limits.min or upper > limits.max:
        raise _UnsupportedFragment(
            "E-LIMIT",
            f"index arithmetic {expression} computes a value in [{lower}, {upper}], "
            f"outside its dtype {str(dtype).removeprefix('torch.')}, where the "
            "program's arithmetic wraps",
            node,
        )


def _holds_every_value(dtype: torch.dtype, operand: torch.dtype) -> bool:
    """Whether the integer ``dtype`` holds every value of the integer dtype
    ``operand``: a conversion to it changes no value."""
    if dtype == operand:
        return True
    if any(
        each.is_floating_point or each.is_complex or each == torch.bool
        for each in (dtype, operand)
    ):
        return False
    wide, narrow = torch.iinfo(dtype), torch.iinfo(operand)
    return wide.min <= narrow.min and narrow.max <= wide.max


def _require_operand_in_dtype(operand: _Index, node: Node) -> None:
    """An operand that ``node`` converts to its dtype is a value of that dtype.

    The program converts a constant or tile-uniform operand to the dtype of
    the operation before it computes: ``hl.arange(7, 8, dtype=torch.int8) %
    129`` divides by -127 and ``// 129`` likewise.  A tensor operand without
    dims of a wider dtype is converted the same way, because type promotion
    takes it for a scalar.  The proofs read the operand as it is written, so
    one that the dtype does not hold is declined.  A tensor operand of a
    dtype whose every value the operation's dtype holds is not asked
    (``_holds_every_value``): the conversion widens it.
    """
    dtype = node.meta["val"].dtype
    limits = torch.iinfo(dtype)
    lower, upper = _int32_range(operand, node, required=False)
    if lower < limits.min or upper > limits.max:
        raise _UnsupportedFragment(
            "E-LIMIT",
            f"index arithmetic takes the operand {operand.semantic}, a value in "
            f"[{lower}, {upper}], outside its dtype "
            f"{str(dtype).removeprefix('torch.')}, to which the program converts "
            "the operand first",
            node,
        )


def _prove_iota_in_int32(node: Node) -> None:
    """Every element of an ``hl.arange`` is computed inside Int32, and is a
    value of the arange's own dtype.

    Element ``i`` is rendered as ``start + step * i``: the terms, the product
    and the sum each stay inside Int32 for every ``i`` below the length.  The
    program holds the element in the arange's dtype, where a value past the
    dtype's ends wraps (``hl.arange(128, 129, dtype=torch.int8)`` is -128),
    while the proofs read ``start + step * i`` over the integers: an arange
    with such an element is declined.
    """
    start, step, length = (
        _int32_range(_uniform_index(term, node, begin=_begin_variable), node)
        for term in (*_iota_terms(node), node.meta["val"].shape[0])
    )
    products = [bound * last for bound in step for last in (0, length[1] - 1)]
    _require_int32(min(products), max(products), "of an hl.arange", node)
    lower, upper = start[0] + min(products), start[1] + max(products)
    _require_int32(lower, upper, "of an hl.arange", node)
    dtype = node.meta["val"].dtype
    if dtype.is_floating_point:
        return
    limits = torch.iinfo(dtype)
    if lower < limits.min or upper > limits.max:
        raise _UnsupportedFragment(
            "E-LIMIT",
            f"an hl.arange holds a value in [{lower}, {upper}], outside its dtype "
            f"{str(dtype).removeprefix('torch.')}, where the program's value wraps",
            node,
        )


def _validate_host_load(
    node: Node,
    output_node: Node,
    *,
    in_mask: bool = False,
    before_the_forms: bool = False,
) -> None:
    """Refuse a load of a host tensor that the program may not hold.

    ``before_the_forms`` reads an integer subscript as the planner did before
    its later forms (``_extract_region_before_the_forms``): one that is no
    tile and no scalar of one (``scale[batch.begin + 1]``) is passed over,
    and the load stays in the region though no plan rendered it; a scalar of
    a tile is read as its tile.
    """
    source = node.args[0] if node.args else None
    indices = node.args[1] if len(node.args) > 1 else None
    source_value = source.meta.get("val") if isinstance(source, Node) else None
    output_value = node.meta.get("val")
    if source is output_node:
        raise _UnsupportedFragment("E-ALIAS", "side load reads the destination", node)
    if not (
        isinstance(source, Node)
        and _is_host_tensor(source)
        and isinstance(source_value, torch.Tensor)
        and isinstance(output_value, torch.Tensor)
        and isinstance(indices, (list, tuple))
        and len(indices) == source_value.ndim
        and (len(node.args) <= 2 or node.args[2] is None)
    ):
        raise _UnsupportedFragment(
            "E-NODE", "side load is not a plain subscript of a host tensor", node
        )
    # A store mask compares integers and booleans too (a live-row count).
    if source_value.dtype not in (torch.float16, torch.bfloat16, torch.float32) and (
        not in_mask
        or source_value.dtype
        not in (
            torch.bool,
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        )
    ):
        raise _UnsupportedFragment(
            "E-NODE", f"side load of {source_value.dtype} values", node
        )
    tensor_indices = [
        index
        for index in indices
        if isinstance(index, Node) and isinstance(index.meta.get("val"), torch.Tensor)
    ]
    env = CompileEnvironment.current()
    if tensor_indices and len(tensor_indices) != len(indices):
        raise _UnsupportedFragment(
            "E-NODE", "side load mixes index tensors with tiles or scalars", node
        )
    used: set[int] = set()
    output_dim = 0
    for tensor_dim, index in enumerate(indices):
        block_ids: set[int] = set()
        index_value = index.meta.get("val") if isinstance(index, Node) else index
        if isinstance(index, Node) and isinstance(index_value, torch.Tensor):
            block_ids = _tile_index_block_ids(index, before_the_forms=before_the_forms)
            if _tile_index_uses_arithmetic(index):
                # Computed addresses can combine tile axes or index a different
                # source extent. The provenance check above still rejects data
                # dependencies; the renderer evaluates these addresses per
                # output element and predicates them against source bounds.
                # A fresh output excludes cross-element read/write aliases,
                # including host reassignments and overlapping input views
                # that need not preserve fake-tensor storage identity.
                if not _has_fresh_output_allocation(output_node) or (
                    source_value.untyped_storage()
                    is output_node.meta["val"].untyped_storage()
                ):
                    raise _UnsupportedFragment(
                        "E-ALIAS",
                        "a computed side-load address needs a kernel-allocated output",
                        node,
                    )
                continue
        elif (
            before_the_forms
            and isinstance(index, Node)
            and isinstance(index_value, torch.SymInt)
        ):
            if (block_id := env.get_block_id(index_value)) is None:
                # ``scale[batch.begin + 1]``: an integer that is no tile and
                # no scalar of one.  The renderer then took every integer
                # subscript for a tile, and the load's result has no
                # coordinate for this one: no plan rendered the load, and it
                # stayed in the region.
                continue
            block_ids = {block_id}
        elif not before_the_forms and is_block_size_index(index_value):
            block_ids = {
                cast("int", env.get_block_id(cast("torch.SymInt", index_value)))
            }
        elif (
            not before_the_forms
            and isinstance(index, Node)
            and _is_uniform_integer(index_value)
        ):
            # ``row_scale[tile.begin, ...]``, ``edges[tile.begin + 1]``: one
            # element for the whole tile, proved in bounds here.
            _prove_uniform_index_in_bounds(
                index_value, source_value.shape[tensor_dim], node
            )
            continue
        elif index == slice(None) and output_dim < output_value.ndim:
            if (
                block_id := env.resolve_block_id(output_value.shape[output_dim])
            ) is not None:
                block_ids = {block_id}
        elif not (
            isinstance(index, int)
            and isinstance(source_value.shape[tensor_dim], int)
            and 0 <= index < source_value.shape[tensor_dim]
        ):
            raise _UnsupportedFragment(
                "E-BOUNDS" if isinstance(index, int) else "E-NODE",
                f"side-load index {index!r} of an axis of "
                f"{source_value.shape[tensor_dim]} elements",
                node,
            )
        if block_ids:
            if len(block_ids) != 1:
                raise _UnsupportedFragment(
                    "E-NODE", "side-load index combines several tile axes", node
                )
            (block_id,) = block_ids
            canonical = env.canonical_block_id(block_id)
            if not tensor_indices and output_dim >= output_value.ndim:
                # A scalar of a tile indexes its dimension away: the load's
                # result has no dimension left that could be this tile's.
                raise _UnplannedLoad(
                    "E-NODE", "side load indexes more tiles than it keeps axes", node
                )
            expected = (
                None
                if tensor_indices
                else env.resolve_block_id(output_value.shape[output_dim])
            )
            if (
                canonical in used
                or (
                    expected is not None
                    and canonical != env.canonical_block_id(expected)
                )
                or not _extent_matches_block(source_value.shape[tensor_dim], block_id)
            ):
                raise _UnsupportedFragment(
                    "E-NODE",
                    "a side-load axis is not its tile's axis at its whole extent",
                    node,
                )
            used.add(canonical)
            output_dim += 1
    if not tensor_indices and output_dim != output_value.ndim:
        raise _UnsupportedFragment(
            "E-NODE", "side load keeps an axis no tile indexes", node
        )


def ends_the_bind(load: Node) -> bool:
    """Whether a bind can end at ``load``, a load of a kernel's tensor: the walk before the
    later forms finds more tiles in its subscript than axes in its value
    (``_UnplannedLoad``)."""
    try:
        # (It compares the output with the tensor that is read.)
        _validate_host_load(load, load, before_the_forms=True)
    except _UnplannedLoad:
        return True
    except _UnsupportedFragment:
        return False
    return False


def _node_inputs(
    node: Node,
    output_node: Node,
    *,
    in_mask: bool = False,
    before_the_forms: bool = False,
    worklist: bool = False,
) -> tuple[Node, ...] | None:
    """The nodes that a node of a region reads, or None for a node the walk
    does not admit.  ``before_the_forms`` admits none of the later forms: no
    scalar operand and no ``hl.arange``
    (``_extract_region_before_the_forms``).  ``worklist`` admits what only
    the program of a grouped worklist takes: instructions over single lanes
    (``_lane_instruction_operands``) and tensors filled with a literal."""
    if node.op != "call_function":
        return None
    if _is_literal_scalar(node) or (worklist and _is_literal_fill(node)):
        return ()
    if (selection := _where_inputs(node)) is not None:
        return selection
    if worklist and (instruction := _lane_instruction_operands(node)) is not None:
        return instruction
    if (operands := _pointwise_operands(node)) is not None and (
        not before_the_forms
        or all(
            isinstance(operand.meta.get("val"), torch.Tensor) for operand in operands
        )
    ):
        for operand in operands:
            if not isinstance(operand.meta.get("val"), torch.Tensor):
                _int32_range(
                    _uniform_index(
                        operand.meta.get("val"), operand, begin=_begin_variable
                    ),
                    operand,
                )
        return tuple(
            operand
            for operand in operands
            if isinstance(operand.meta.get("val"), torch.Tensor)
        )
    if node.target is tile_index:
        return ()
    if _is_iota(node) and not before_the_forms:
        _prove_iota_in_int32(node)
        return ()
    if node.target is memory_ops.load:
        source = node.args[0] if node.args else None
        if not isinstance(source, Node) or (
            len(node.args) > 2 and node.args[2] is not None
        ):
            return None
        if not _is_host_tensor(source):
            return (source,) if _shape_only_subscript(node) else None
        _validate_host_load(
            node, output_node, in_mask=in_mask, before_the_forms=before_the_forms
        )
        indices = node.args[1] if len(node.args) > 1 else ()
        if not isinstance(indices, (list, tuple)):
            raise _UnsupportedFragment(
                "E-NODE", "side load is not a plain subscript of a host tensor", node
            )
        return tuple(
            index
            for index in indices
            if isinstance(index, Node)
            and isinstance(index.meta.get("val"), torch.Tensor)
        )
    if node.target is view_ops.subscript and not _shape_only_subscript(node):
        return None
    if node.target is view_ops.join:
        return tuple(arg for arg in node.args[:2] if isinstance(arg, Node))
    if node.target not in _SHAPE_TARGETS and not _is_split_getitem(node):
        return None
    source = node.args[0] if node.args else None
    return (source,) if isinstance(source, Node) else ()


def _target_name(target: object) -> str:
    """A node's target as a decline names it: an operator overload by its
    qualified name (``aten.sum.dim_IntList``), any other callable by its
    ``__name__``, which unlike its repr holds no address."""
    if isinstance(target, torch._ops.OpOverload):
        return str(target)
    return getattr(target, "__name__", str(target))


def _unsupported_region_node(node: Node) -> _UnsupportedFragment:
    """The decline of a node the region walk does not admit."""
    from ..inductor_lowering import ReductionLowering

    name = _target_name(node.target)
    if isinstance(node.meta.get("lowering"), ReductionLowering):
        return _UnsupportedFragment(
            "E-LIMIT",
            f"reduction {name} in the epilogue (reductions over windows of a tile "
            "are not built)",
            node,
        )
    return _UnsupportedFragment("E-NODE", f"{name} is not an epilogue operator", node)


def _shape_only_source(node: object) -> object:
    """The value a shape-only subscript (``rows[:, None]``) is a view of."""
    while (
        isinstance(node, Node)
        and node.target is view_ops.subscript
        and _shape_only_subscript(node)
    ):
        node = node.args[0]
    return node


def _extract_region(
    graphs: Sequence[GraphInfo],
    anchor: Node,
    expected_output_block_ids: tuple[int, ...],
) -> _Region:
    """The one store the accumulator reaches, and the program that feeds it.
    (A grouped worklist is another host, with its own stores:
    ``_extract_worklist_regions``.)"""
    inner_outputs = build_inner_outputs_index_from_graphs(graphs)
    reachable = [
        (store, value)
        for graph_info in graphs
        for store in graph_info.graph.nodes
        if store.target is memory_ops.store
        and len(store.args) > 2
        and isinstance((value := store.args[2]), Node)
        if anchor
        in reach_matmul_anchors(
            value,
            target_fx_nodes={anchor},
            inner_outputs_by_graph_id=inner_outputs,
        )
    ]
    if not reachable:
        raise _UnsupportedFragment(
            "E-REGION", "the accumulator reaches no store", anchor
        )
    if len(reachable) != 1:
        raise _UnsupportedFragment(
            "E-LIMIT",
            f"{len(reachable)} stores read one accumulator (an epilogue with "
            "several stores is not built)",
            reachable[1][0],
        )
    store, value = reachable[0]
    try:
        return _extract_store_region(
            graphs,
            anchor,
            expected_output_block_ids,
            store,
            value,
            inner_outputs,
        )
    except _UnsupportedFragment as error:
        if error.node is None:
            error.node = store
        raise


def _window_integer(value: object) -> int | None:
    """An integer the source names: a literal, or a size the binding made
    static."""
    if isinstance(value, Node):
        value = value.meta.get("val")
    if type(value) is int:
        return value
    if isinstance(value, torch.SymInt):
        env = CompileEnvironment.current()
        expression = env.specialize_expr(env.shape_env.replace(value._sympy_()))
        if isinstance(expression, sympy.Integer):
            return int(expression)
    return None


def _is_binary(node: object, target: object) -> bool:
    return (
        isinstance(node, Node)
        and node.op == "call_function"
        and node.target is target
        and not node.kwargs
        and len(node.args) == 2
    )


def worklist_window(access: Node) -> Tcgen05WorklistWindow | None:
    """The window a store names (``Tcgen05WorklistWindow``), or None for any
    other subscript.

    The form is pinned: ``buffer[base + rows * pitch + columns]`` with a
    static ``pitch`` and ``base = (field[index] // divisor) * scale`` of
    static integers, the division optional, a field of 64-bit integers, and
    sums of 32-bit or 64-bit integers.  Whether ``rows`` and ``columns`` are
    the worklist's is the caller's to check, as for the subscripts of
    ``tensor[rows, columns]``.
    """
    if access.target is not memory_ops.store:
        return None
    buffer = access.args[0] if access.args else None
    subscripts = access.args[1] if len(access.args) > 1 else None
    tensor = buffer.meta.get("val") if isinstance(buffer, Node) else None
    if not (
        isinstance(buffer, Node)
        and _is_host_tensor(buffer)
        and isinstance(tensor, torch.Tensor)
        and tensor.ndim == 1
        and isinstance(subscripts, (list, tuple))
        and len(subscripts) == 1
    ):
        return None
    (flat,) = subscripts
    if not _is_binary(flat, torch.ops.aten.add.Tensor):
        return None
    assert isinstance(flat, Node)
    rows, column = flat.args
    if not _is_binary(rows, torch.ops.aten.add.Tensor):
        return None
    assert isinstance(rows, Node)
    base, scaled = rows.args
    if not (
        _is_binary(scaled, torch.ops.aten.mul.Tensor)
        and _is_binary(base, torch.ops.aten.mul.Tensor)
    ):
        return None
    assert isinstance(scaled, Node) and isinstance(base, Node)
    row, pitch = scaled.args[0], _window_integer(scaled.args[1])
    units, scale = base.args[0], _window_integer(base.args[1])
    position = {base}
    divisor: int | None = 1
    if (
        isinstance(units, Node)
        and units.op == "call_function"
        and units.target is torch.ops.aten.div.Tensor_mode
        and units.kwargs == {"rounding_mode": "floor"}
        and len(units.args) == 2
    ):
        divisor = _window_integer(units.args[1])
        position.add(units)
        units = units.args[0]
    if not (
        isinstance(units, Node)
        and units.op == "call_function"
        and units.target is memory_ops.load
        and len(units.args) == 4
        and units.args[2:] == (None, None)
        and isinstance(units.args[0], Node)
        and _is_host_tensor(units.args[0])
        and isinstance(units.args[1], (list, tuple))
        and len(units.args[1]) == 1
    ):
        return None
    field = units.args[0]
    values = field.meta.get("val")
    index = _window_integer(units.args[1][0])
    # The widths of the two sums: of the base and the rows, and of the index.
    bits = {torch.int32: 32, torch.int64: 64}
    widths = [
        bits.get(node.meta["val"].dtype)
        if isinstance(node.meta.get("val"), torch.Tensor)
        else None
        for node in (rows, flat)
    ]
    if (
        not isinstance(values, torch.Tensor)
        or values.ndim != 1
        or values.dtype is not torch.int64
        or index is None
        or not 0 <= index < values.shape[0]
        or pitch is None
        or scale is None
        or divisor is None
        or min(pitch, scale, divisor) <= 0
        or None in widths
    ):
        return None
    position.add(units)
    row_bits, index_bits = cast("list[int]", widths)
    return Tcgen05WorklistWindow(
        field=field,
        index=index,
        divisor=divisor,
        scale=scale,
        pitch=pitch,
        row=row,
        column=column,
        flat=frozenset({flat, rows, scaled}),
        position=frozenset(position),
        row_bits=row_bits,
        index_bits=index_bits,
    )


def worklist_subscripts(access: Node) -> tuple[object, object] | None:
    """The rows and columns a store of a worklist's program names: the two
    subscripts of ``tensor[rows, columns]``, or those of a window of a flat
    buffer; None for any other subscript."""
    window = worklist_window(access)
    if window is not None:
        return window.row, window.column
    subscripts = access.args[1] if len(access.args) > 1 else None
    if isinstance(subscripts, (list, tuple)) and len(subscripts) == 2:
        return subscripts[0], subscripts[1]
    return None


def worklist_columns(access: Node) -> object:
    """The columns of the tensor a store of a worklist's program names: the
    tensor's own, or the pitch of a window's rows."""
    window = worklist_window(access)
    if window is not None:
        return window.pitch
    return cast("Node", access.args[0]).meta["val"].shape[1]


def _extract_store_region(
    graphs: Sequence[GraphInfo],
    anchor: Node,
    expected_output_block_ids: tuple[int, ...],
    store: Node,
    value: Node,
    inner_outputs: dict[int, tuple[Node | None, ...]],
    rows: Tcgen05WorklistRows | None = None,
    peers: frozenset[Node] | None = None,
) -> _Region:
    """``peers`` are the other stores of a worklist's program and the nodes
    they own: a value may feed them too, and they may sit between the
    contraction and this store.  None walks the region without the checks
    that need them (the first pass of ``_extract_worklist_regions``)."""
    output_node = store.args[0] if store.args else None
    output = output_node.meta.get("val") if isinstance(output_node, Node) else None
    subscripts = store.args[1] if len(store.args) > 1 else None
    mask = store.args[3] if len(store.args) > 3 else None
    if (
        not isinstance(output_node, Node)
        or not isinstance(output, torch.Tensor)
        or not isinstance(subscripts, (list, tuple))
    ):
        raise _UnsupportedFragment(
            "E-STORE", "the store does not subscript a host tensor", store
        )
    # A worklist's program may store rows of a flat buffer instead.
    window = None if rows is None else worklist_window(store)
    rank = 3 if rows is None else 2
    if (output.ndim != rank and window is None) or output.dtype not in (
        torch.float16,
        torch.bfloat16,
    ):
        raise _UnsupportedFragment(
            "E-STORE",
            f"the destination must be a rank-{rank} float16 or bfloat16 tensor"
            + (
                ""
                if rows is None
                else " or rows of a flat one (`buffer[(field[i] // d) * s + "
                "rows * pitch + columns]`)"
            )
            + f", not rank {output.ndim} {output.dtype}",
            store,
        )
    exact_block_ids = exact_tile_block_ids(CompileEnvironment.current(), subscripts)
    if rows is not None:
        _check_worklist_store(store, subscripts, mask, rows)
    elif (
        exact_block_ids or _fragment_store_block_ids(subscripts)
    ) != expected_output_block_ids:
        raise _UnsupportedFragment(
            "E-STORE",
            "the store subscripts are not derived one each from the contraction's "
            "batch, row and column tiles",
            store,
        )
    mask_value = mask.meta.get("val") if isinstance(mask, Node) else None
    if mask is not None and not (
        isinstance(mask, Node)
        and isinstance(mask_value, torch.Tensor)
        and mask_value.dtype is torch.bool
    ):
        raise _UnsupportedFragment(
            "E-MASK", "the store mask is not a boolean tensor", store
        )

    owned: set[Node] = set()
    boundaries: set[Node] = set()
    visiting: set[Node] = set()

    # The worklist's row index and row predicate are the host's: a program
    # names them in its store and stops there.
    host_leaves = () if rows is None else (rows.row_index, rows.valid)

    def visit(node: Node) -> None:
        if node in owned or node in boundaries or node in host_leaves:
            return
        if walk_carrier_to_tcgen05_matmul(node, {anchor}, inner_outputs) is anchor:
            boundaries.add(node)
            return
        if node.graph is not store.graph or node in visiting:
            raise _UnsupportedFragment(
                "E-REGION", "value computed outside the store's tile body", node
            )
        if rows is not None and (
            node.target is memory_ops.load
            and isinstance(node.args[0], Node)
            and _is_host_tensor(node.args[0])
        ):
            # The lanes of a worklist compute on the registers of their TMEM
            # load: they read no other tensor.
            raise _UnsupportedFragment(
                "E-NODE",
                "the program of a grouped worklist reads the accumulator alone, "
                "not a tensor",
                node,
            )
        dependencies = _node_inputs(node, output_node, worklist=rows is not None)
        if dependencies is None:
            raise _unsupported_region_node(node)
        visiting.add(node)
        for dependency in dependencies:
            visit(dependency)
        visiting.remove(node)
        owned.add(node)

    visit(value)
    for subscript in subscripts if window is None else (window.row, window.column):
        if isinstance(subscript, Node) and isinstance(
            subscript.meta.get("val"), torch.Tensor
        ):
            visit(subscript)
    if window is not None:
        # The index of a window is the program's; its position is the host's.
        owned |= window.flat

    # A store mask is a predicate on rows: its nodes pass the region's
    # checks and are owned like the value's, but it may not read the
    # accumulator (the walk is its own, so that a value node the mask reads
    # is followed to the accumulator) and it has one column.
    mask_nodes: set[Node] = set()

    def visit_mask(node: Node) -> None:
        if node in mask_nodes or node in host_leaves:
            return
        if (
            node in boundaries
            or walk_carrier_to_tcgen05_matmul(node, {anchor}, inner_outputs) is anchor
        ):
            raise _UnsupportedFragment(
                "E-MASK", "the store mask reads the accumulator", mask
            )
        if node.graph is not store.graph:
            raise _UnsupportedFragment(
                "E-REGION", "value computed outside the store's tile body", node
            )
        dependencies = _node_inputs(node, output_node, in_mask=True)
        if dependencies is None:
            raise _unsupported_region_node(node)
        mask_nodes.add(node)
        for dependency in dependencies:
            visit_mask(dependency)

    if isinstance(mask, Node) and isinstance(mask_value, torch.Tensor):
        visit_mask(mask)
        if mask_value.ndim and mask_value.shape[-1] != 1:
            raise _UnsupportedFragment(
                "E-MASK",
                "the store mask varies along columns: a row mask has one column "
                "(`rows_mask[:, None]`)",
                mask,
            )
        # The renderer evaluates the mask at the value's coordinates: it
        # broadcasts to the value, axis by axis from the last.
        known_equal = CompileEnvironment.current().known_equal
        value_shape = value.meta["val"].shape
        if mask_value.ndim > len(value_shape) or not all(
            known_equal(extent, 1) or known_equal(extent, value_extent)
            for extent, value_extent in zip(
                reversed(mask_value.shape), reversed(value_shape), strict=False
            )
        ):
            raise _UnsupportedFragment(
                "E-MASK",
                f"the store mask of shape {list(mask_value.shape)} does not "
                f"broadcast to the stored value's {list(value_shape)}",
                mask,
            )
        owned |= mask_nodes
    if not boundaries:
        raise _UnsupportedFragment(
            "E-REGION", "the stored value does not read the accumulator", value
        )
    if rows is not None and peers is None:
        return _Region(store, value, frozenset(owned), frozenset(boundaries), None, ())
    shared = peers or frozenset()
    allowed_users = {*owned, store, *shared}
    # In program order, so that the decline names the same node every time.
    for node in store.graph.nodes:
        if (node in owned or node in boundaries) and any(
            user not in allowed_users for user in node.users
        ):
            raise _UnsupportedFragment(
                "E-REGION", "a program value is also read outside the program", node
            )

    body_graph_ids = [
        graph_info.graph_id for graph_info in graphs if graph_info.graph is anchor.graph
    ]
    if len(body_graph_ids) != 1:
        raise _UnsupportedFragment(
            "E-REGION", "the contraction is not in one loop body", anchor
        )
    (body_graph_id,) = body_graph_ids
    loop_nodes = [
        node
        for node in store.graph.nodes
        if node.op == "call_function"
        and _tracing_ops.is_for_loop_target(node.target)
        and node.args
        and node.args[0] == body_graph_id
    ]
    if len(loop_nodes) != 1:
        raise _UnsupportedFragment(
            "E-REGION", "the store is not in the tile body of the contraction", store
        )
    (loop_node,) = loop_nodes
    order = {node: index for index, node in enumerate(store.graph.nodes)}
    for node in sorted(owned, key=order.__getitem__):
        if not order[loop_node] < order[node] < order[store]:
            raise _UnsupportedFragment(
                "E-REGION", "a program value is computed before the contraction", node
            )
    # The accumulator's own carriers (the loop result, ``_phi``, ``_new_var``)
    # may sit between the loop and the boundary the program reads, as long as
    # nothing but that boundary reads them.
    carriers = {
        node
        for node in store.graph.nodes
        if order[loop_node] < order[node] < order[store]
        and node not in owned
        and node not in boundaries
        and walk_carrier_to_tcgen05_matmul(node, {anchor}, inner_outputs) is anchor
    }
    carrier_between = False
    for node in store.graph.nodes:
        if (
            not (order[loop_node] < order[node] < order[store])
            or node in owned
            or node in shared
        ):
            continue
        is_loop_result = (
            node.target is operator.getitem and node.args and node.args[0] is loop_node
        )
        is_shape_scalar = isinstance(node.meta.get("val"), (int, torch.SymInt))
        is_carrier = node in carriers and all(
            user in carriers or user in boundaries for user in node.users
        )
        if (
            node.op == "call_function"
            and node not in boundaries
            and not is_loop_result
            and not is_shape_scalar
            and not _is_host_tensor(node)
        ):
            if not is_carrier:
                raise _UnsupportedFragment(
                    "E-REGION",
                    f"{_target_name(node.target)} runs between the contraction "
                    "and its store",
                    node,
                )
            carrier_between = True

    ordinary_forms = _ordinary_forms(store, owned, carriers=carrier_between)
    planned_before = _planned_before_the_forms(
        subscripts, value, boundaries, ordinary_forms
    )
    # The trace hands ``batch.block_size`` on as the batch tile itself, and
    # the source names one batch with it (batch 1 of a unit tile) where the
    # store is emitted at the tile's begin.  The two are one subscript here,
    # so a program that is new with the forms does not lead its store with
    # either: it names its batch by the tile's begin, by a unit tile's id or
    # by an index tensor.  What the planner took before (exact tiles under a
    # value of rank 3) keeps the leading tile.  No config decides this: the
    # program is declined here, at bind, and its kernel keeps what it had.
    leading = subscripts[0] if subscripts else None
    if isinstance(leading, Node):
        leading = leading.meta.get("val")
    if not planned_before and is_block_size_index(leading):
        raise _UnsupportedFragment(
            "E-STORE",
            "the store leads with its batch tile or the tile's block size, "
            "which the trace hands on as the tile (name the batch by the "
            "tile's begin)",
            store,
        )
    if not _has_fresh_output_allocation(output_node):
        # A load of a host tensor is emitted with the program of each subtile,
        # behind the stores of the tile's earlier subtiles, where the source
        # reads it before the tile's store: with a caller-owned output its
        # tensor must be read-only in the region and disjoint from every
        # destination.  (Loads at computed addresses require a fresh output
        # above.)
        env = CompileEnvironment.current()
        # The proof is over the binding's inputs, which dispatch compares
        # with every call of the binding's own.  Inductor binds a kernel to
        # example tensors, one allocation each, and calls the code with its
        # graph's buffers, of which two may be views of one: for its calls
        # (``inductor_call_facts``) the examples prove nothing.  A program
        # is planned over a caller's output there only if the planner took
        # it before it made this proof (``_planned_before_the_forms``).
        # A module exported without its storage facts asks no call which
        # of its tensors share memory (``storage_facts_enforced``): the
        # binding's proof says nothing of its calls either.
        own_launches = (
            env.dispatch_guards_enforced
            and env.storage_facts_enforced
            and env.input_alignment_limit is None
        )
        for node in sorted(owned, key=order.__getitem__):
            if not (
                node.target is memory_ops.load
                and isinstance(source := node.args[0], Node)
                and _is_host_tensor(source)
            ):
                continue
            if not planned_before and not own_launches:
                raise _UnsupportedFragment(
                    "E-ALIAS",
                    "the loaded tensor is not proved disjoint from the tensors "
                    "the kernel writes for the calls of an Inductor graph (its "
                    "buffers are not the tensors the kernel was bound to) or "
                    "of a module exported without its storage facts",
                    node,
                )
            if not host_load_is_readonly(node, env, graphs, allow_unbound=True):
                raise _UnsupportedFragment(
                    "E-ALIAS",
                    "the loaded tensor is not proved disjoint from the tensors "
                    "the kernel writes",
                    node,
                )

    if rows is not None:
        # The field of a window's position is one the kernel does not write:
        # the source reads it once for a tile, the lanes once for each of
        # the worklist's tiles (a tile of the source may be several), between
        # the stores of the others.
        for node in () if window is None else window.position:
            if node.target is memory_ops.load:
                _require_unwritten(node, graphs, "the field of a window's position")
        # The worklist stores the rows its group has: the mask is its own.
        return _Region(
            store,
            value,
            frozenset(owned),
            frozenset(boundaries),
            None,
            ("worklist program",),
            leaves=frozenset(host_leaves),
        )
    if isinstance(mask, Node) and _keeps_tile_shape(value, boundaries):
        raise _UnsupportedFragment(
            "E-LIMIT",
            "a row mask on a store that keeps the tile's shape (a row-masked "
            "store is built only for programs that change the tile's shape)",
            store,
        )
    return _Region(
        store,
        value,
        frozenset(owned),
        frozenset(boundaries),
        mask if isinstance(mask, Node) else None,
        ordinary_forms,
        planned_before,
    )


def _require_unwritten(load: Node, graphs: Sequence[GraphInfo], what: str) -> None:
    """Decline a worklist's program unless the tensor of ``load`` is one the
    kernel does not write: proved disjoint, for the tensors the kernel was
    bound with, from every tensor a store or an atomic of the kernel names
    (``host_load_is_readonly``).

    The worklist reads such a tensor where the source does not: between the
    stores of its other tiles, which may be the same tile of the source.
    ``what`` names the tensor in the decline."""
    if not host_load_is_readonly(
        load, CompileEnvironment.current(), graphs, allow_unbound=True
    ):
        raise _UnsupportedFragment(
            "E-ALIAS",
            f"{what} is not proved disjoint from the tensors the kernel writes",
            load,
        )


def _worklist_columns(index: object, rows: Tcgen05WorklistRows) -> bool:
    """Whether ``index`` is the worklist's column tile, or an index tensor
    derived from that tile alone."""
    env = CompileEnvironment.current()
    value = index.meta.get("val") if isinstance(index, Node) else index
    if isinstance(index, Node) and isinstance(value, torch.Tensor):
        block_ids = _tile_index_block_ids(index)
    elif is_block_size_index(value):
        block_ids = {cast("int", env.get_block_id(cast("torch.SymInt", value)))}
    else:
        block_ids = set()
    return {env.canonical_block_id(block_id) for block_id in block_ids} == {
        env.canonical_block_id(rows.n_block_id)
    }


def _worklist_row_mask(mask: object, rows: Tcgen05WorklistRows) -> bool:
    """Whether ``mask`` is the worklist's row predicate as a column."""
    value = mask.meta.get("val") if isinstance(mask, Node) else None
    return (
        isinstance(value, torch.Tensor)
        and value.ndim == 2
        and value.shape[-1] == 1
        and _shape_only_source(mask) is rows.valid
    )


def _extract_worklist_regions(
    graphs: Sequence[GraphInfo], anchor: Node, rows: Tcgen05WorklistRows
) -> tuple[_Region, ...]:
    """The stores the accumulator of a worklist reaches, each with the
    program that feeds it, in the order the kernel issues them.

    A worklist may store several programs of one accumulator: an activation
    and the value it was computed from, or the two halves of a derivative.
    Their programs may share nodes; each store has its own destination
    columns, and stores into one tensor write different columns (the plan
    checks it: ``worklist_program``).  A store the accumulator does not
    reach stays outside, as before.
    """
    inner_outputs = build_inner_outputs_index_from_graphs(graphs)
    reachable = [
        (store, value)
        for graph_info in graphs
        for store in graph_info.graph.nodes
        if store.target is memory_ops.store
        and len(store.args) > 2
        and isinstance((value := store.args[2]), Node)
        if anchor
        in reach_matmul_anchors(
            value,
            target_fx_nodes={anchor},
            inner_outputs_by_graph_id=inner_outputs,
        )
    ]
    if not reachable:
        raise _UnsupportedFragment(
            "E-REGION", "the accumulator reaches no store", anchor
        )
    expected = (rows.m_block_id, rows.n_block_id)

    def extract(store: Node, value: Node, peers: frozenset[Node] | None) -> _Region:
        try:
            return _extract_store_region(
                graphs, anchor, expected, store, value, inner_outputs, rows, peers
            )
        except _UnsupportedFragment as error:
            if error.node is None:
                error.node = store
            raise

    walked = [extract(store, value, None) for store, value in reachable]
    regions = []
    for index, (store, value) in enumerate(reachable):
        others = [region for other, region in enumerate(walked) if other != index]
        peers = frozenset(
            node for region in others for node in (*region.owned, region.store)
        )
        regions.append(extract(store, value, peers))
    destinations = [
        cast("Node", region.store.args[0]).meta["val"] for region in regions
    ]
    # Stores into one tensor write different columns (the plan checks it).
    # Stores into two tensors have no order between them, lane by lane, so
    # the two share no element.  Fake storages that differ do not say so
    # (two wrappers of one allocation): the proof is the one a host load's
    # tensor needs against the tensors a kernel writes.
    env = CompileEnvironment.current()
    for index, tensor in enumerate(destinations):
        for other in destinations[:index]:
            if tensor is not other and host_storages_may_alias(
                env, tensor, other, allow_unbound=True
            ):
                raise _UnsupportedFragment(
                    "E-ALIAS",
                    "two stores of the program write tensors that are not "
                    "proved disjoint",
                    regions[index].store,
                )
    # The layout is one the kernel does not write, as the field of a window
    # is.  The source reads a group's entries once for a tile, ahead of the
    # tile's stores.  The worklist reads them in the prologue of every CTA,
    # and one tile of the source may be work items of two CTAs (a row block
    # of two source tiles): the second CTA's prologue can run behind a store
    # of the first.  A store into the layout's own memory (the buffer of a
    # window in an arena that also holds the layout) would then give the two
    # halves of one tile two readings of their group.  The proof is of a
    # load's tensor in the graph that holds the load, so one load stands for
    # the others of its tensor there: a layout of sizes has a load for every
    # group, all of the one tensor.
    proved: set[tuple[int, int]] = set()
    for load in rows.layout_loads:
        source = load.args[0]
        key = (
            id(source.meta.get("val")) if isinstance(source, Node) else id(load),
            id(load.graph),
        )
        if key not in proved:
            _require_unwritten(load, graphs, "the worklist's layout")
            proved.add(key)
    return tuple(regions)


def _check_worklist_window(access: Node, rows: Tcgen05WorklistRows) -> None:
    """What a window of a flat buffer needs beyond the subscripts of
    ``tensor[rows, columns]``: a buffer whose elements are consecutive in
    memory (the lanes address a row from the position: a view such as
    ``backing[::2]`` has its elements elsewhere); a buffer that holds a row
    of ``pitch`` elements for every row of the worklist; and an element
    index of a row inside the window (``rows * pitch + columns``, which the
    lanes compute in 64 bits) that is the same number in the integers of the
    source's rows, so that only the position can make the source's sums
    wrap.  (The stride and the sizes this reads are the binding's, which a
    program's kernel keeps in every call: it has static shapes,
    ``cute_mma._rank3_rhs_program_store_info``.  The buffer a host ``if``
    selects among tensors of other layouts has no stride of the binding's:
    its elements are not known to lie one after the other.)

    Nothing is asked of the position: the lanes compute ``(field //
    divisor) * scale`` in the field's 64 bits, which wrap as the source's
    do, narrow it as the source's sums narrow it, and store an element only
    where its index, computed the same way, lies inside the buffer
    (``worklist_program_store._window_position``)."""
    window = worklist_window(access)
    if window is None:
        return
    env = CompileEnvironment.current()
    buffer = cast("Node", access.args[0]).meta["val"]
    elements = _window_integer(buffer.shape[0])
    extent = _window_integer(env.block_sizes[rows.m_block_id].size)
    if _window_integer(buffer.stride(0)) != 1:
        raise _UnsupportedFragment(
            "E-STORE",
            "the buffer of a window does not hold its elements one after the other",
            access,
        )
    if elements is None or extent is None or elements < extent * window.pitch:
        raise _UnsupportedFragment(
            "E-STORE",
            f"the buffer of a window does not hold {window.pitch} elements for "
            "every row of the worklist",
            access,
        )
    row = window.row.meta.get("val") if isinstance(window.row, Node) else None
    if not isinstance(row, torch.Tensor) or (
        row.dtype != torch.int64 and elements >= 2**31
    ):
        raise _UnsupportedFragment(
            "E-STORE",
            "the rows of a window are not 64-bit integers, and the buffer is "
            "larger than their products with the pitch can address",
            access,
        )


def _check_worklist_store(
    store: Node,
    subscripts: Sequence[object],
    mask: object,
    rows: Tcgen05WorklistRows,
) -> None:
    """The store of a worklist program: ``out[rows, columns]`` under the
    worklist's row mask, where ``rows`` is the worklist's row index (as it
    is, or as a column: ``rows[:, None]``) and ``columns`` the column tile
    or an index tensor derived from it alone."""
    named = worklist_subscripts(store)
    if named is None:
        raise _UnsupportedFragment(
            "E-STORE", "the store does not subscript rows and columns", store
        )
    row, column = named
    _check_worklist_window(store, rows)
    if _shape_only_source(row) is not rows.row_index:
        raise _UnsupportedFragment(
            "E-STORE", "the store's rows are not the rows of the worklist", store
        )
    if not _worklist_columns(column, rows):
        raise _UnsupportedFragment(
            "E-STORE",
            "the store's columns are not derived from the contraction's column tile",
            store,
        )
    if not _worklist_row_mask(mask, rows):
        raise _UnsupportedFragment(
            "E-MASK",
            "the store's mask is not the worklist's row mask (`valid[:, None]`)",
            store,
        )


def _keeps_tile_shape(value: Node, boundaries: Collection[Node]) -> bool:
    """Whether the stored value has the accumulator's rows and columns."""
    env = CompileEnvironment.current()
    shape = value.meta["val"].shape
    return len(shape) >= 2 and all(
        env.known_equal(extent, source)
        for boundary in boundaries
        for extent, source in zip(
            shape[-2:], boundary.meta["val"].shape[-2:], strict=True
        )
    )


# The reason of every refusal of ``_extract_region_before_the_forms``, which
# no caller reads.
_NO_REGION_BEFORE_THE_FORMS = ("E-REGION", "no region before the later forms")


def _extract_region_before_the_forms(
    graphs: Sequence[GraphInfo],
    anchor: Node,
    expected_output_block_ids: tuple[int, ...],
) -> _Region:
    """The region between ``anchor``'s accumulators and its one store, as the
    preflight extracted it before the planner's later forms.

    The preflight asks it what the kernel was then
    (``analyze_tcgen05_fragment_epilogue_candidate``): a candidate of the
    tcgen05 search (a region is returned), a bind that ends at a load of one
    entry at a scalar of a tile (``_UnplannedLoad``), or neither (any other
    ``_UnsupportedFragment``).  The walk is that preflight's, check for
    check and in its order, so that it answers what that preflight answered:
    none of the later forms is admitted (``before_the_forms`` of the
    helpers), and a load at an integer that is no scalar of a tile stays in
    the region, though no plan rendered it.  The region serves no plan; its
    ``planned_before`` says whether a plan took such a program then
    (``_planned_before_the_forms``, with that load for the later form it
    is).
    """
    inner_outputs = build_inner_outputs_index_from_graphs(graphs)
    reachable = [
        (store, value)
        for graph_info in graphs
        for store in graph_info.graph.nodes
        if store.target is memory_ops.store
        and len(store.args) > 2
        and isinstance((value := store.args[2]), Node)
        if anchor
        in reach_matmul_anchors(
            value,
            target_fx_nodes={anchor},
            inner_outputs_by_graph_id=inner_outputs,
        )
    ]
    if len(reachable) != 1:
        raise _UnsupportedFragment(*_NO_REGION_BEFORE_THE_FORMS)
    store, value = reachable[0]
    output_node = store.args[0] if store.args else None
    output = output_node.meta.get("val") if isinstance(output_node, Node) else None
    subscripts = store.args[1] if len(store.args) > 1 else None
    mask = store.args[3] if len(store.args) > 3 else None
    if (
        not isinstance(output_node, Node)
        or not isinstance(output, torch.Tensor)
        or output.ndim != 3
        or output.dtype not in (torch.float16, torch.bfloat16)
        or not isinstance(subscripts, (list, tuple))
        or (
            exact_tile_block_ids(CompileEnvironment.current(), subscripts)
            or _fragment_store_block_ids(subscripts, before_the_forms=True)
        )
        != expected_output_block_ids
        or mask is not None
    ):
        raise _UnsupportedFragment(*_NO_REGION_BEFORE_THE_FORMS)

    owned: set[Node] = set()
    boundaries: set[Node] = set()
    visiting: set[Node] = set()

    def visit(node: Node) -> None:
        if node in owned or node in boundaries:
            return
        if walk_carrier_to_tcgen05_matmul(node, {anchor}, inner_outputs) is anchor:
            boundaries.add(node)
            return
        if node.graph is not store.graph or node in visiting:
            raise _UnsupportedFragment(*_NO_REGION_BEFORE_THE_FORMS)
        dependencies = _node_inputs(node, output_node, before_the_forms=True)
        if dependencies is None:
            raise _UnsupportedFragment(*_NO_REGION_BEFORE_THE_FORMS)
        visiting.add(node)
        for dependency in dependencies:
            visit(dependency)
        visiting.remove(node)
        owned.add(node)

    visit(value)
    for subscript in subscripts:
        if isinstance(subscript, Node) and isinstance(
            subscript.meta.get("val"), torch.Tensor
        ):
            visit(subscript)
    if not boundaries:
        raise _UnsupportedFragment(*_NO_REGION_BEFORE_THE_FORMS)
    allowed_users = {*owned, store}
    if any(
        user not in allowed_users
        for node in (*owned, *boundaries)
        for user in node.users
    ):
        raise _UnsupportedFragment(*_NO_REGION_BEFORE_THE_FORMS)

    body_graph_ids = [
        graph_info.graph_id for graph_info in graphs if graph_info.graph is anchor.graph
    ]
    if len(body_graph_ids) != 1:
        raise _UnsupportedFragment(*_NO_REGION_BEFORE_THE_FORMS)
    (body_graph_id,) = body_graph_ids
    loop_nodes = [
        node
        for node in store.graph.nodes
        if node.op == "call_function"
        and _tracing_ops.is_for_loop_target(node.target)
        and node.args
        and node.args[0] == body_graph_id
    ]
    if len(loop_nodes) != 1:
        raise _UnsupportedFragment(*_NO_REGION_BEFORE_THE_FORMS)
    (loop_node,) = loop_nodes
    order = {node: index for index, node in enumerate(store.graph.nodes)}
    if not all(order[loop_node] < order[node] < order[store] for node in owned):
        raise _UnsupportedFragment(*_NO_REGION_BEFORE_THE_FORMS)
    for node in store.graph.nodes:
        if not (order[loop_node] < order[node] < order[store]) or node in owned:
            continue
        is_loop_result = (
            node.target is operator.getitem and node.args and node.args[0] is loop_node
        )
        is_shape_scalar = isinstance(node.meta.get("val"), (int, torch.SymInt))
        if (
            node.op == "call_function"
            and node not in boundaries
            and not is_loop_result
            and not is_shape_scalar
            and not _is_host_tensor(node)
        ):
            raise _UnsupportedFragment(*_NO_REGION_BEFORE_THE_FORMS)

    return _Region(
        store,
        value,
        frozenset(owned),
        frozenset(boundaries),
        planned_before=_planned_before_the_forms(
            subscripts,
            value,
            boundaries,
            _ordinary_forms(store, owned, carriers=False),
        ),
    )


@dataclasses.dataclass(frozen=True)
class Tcgen05FragmentEpilogueCandidate:
    """The preflight's answer: a decline, or a candidate and what it needs."""

    decline: Tcgen05EpilogueDecline | None
    # The program applies a row mask to its store: a predicated direct store
    # (``tcgen05_c_store_mode="direct"``), not the TMA store.
    masked: bool = False
    # The source forms the program uses beyond whole tiles and their index
    # tensors (``_ordinary_forms``); empty for the form the planner has
    # always owned.
    ordinary_forms: tuple[str, ...] = ()
    # The program's stores, the writes of the kernel that the plan owns (one
    # for an epilogue), and the nodes of the program.
    stores: tuple[Node, ...] = ()
    owned: frozenset[Node] = frozenset()
    # The planner took such a program before the later forms
    # (``_planned_before_the_forms``).
    planned_before: bool = False
    # The kernel was a candidate before the later forms, and no plan took its
    # program then (``_extract_region_before_the_forms``).  It stays a
    # candidate whatever the planner declines of it: the decline is
    # ``unplanned``, the reason for which each config of the candidate is
    # refused.  The preflight sets it for a program its extraction declines,
    # the gate of the later forms for one it declines
    # (``cute_mma._ordinary_epilogue_decline``).
    kept: bool = False
    unplanned: Tcgen05EpilogueDecline | None = None
    # Before the later forms the kernel's bind ended at a load of one entry
    # at a scalar of a tile: where the gate of the later forms declines the
    # program, the bind ends the same way (``unplanned_load_refusal``).
    ends_the_bind: bool = False


# The end of a bind whose kernel loads one entry at a scalar of a tile under
# a value that a fragment epilogue would store.
_UNPLANNED_LOAD_REFUSAL = (
    "a load of one entry at a scalar of a tile, such as scale[tile.begin], "
    "under a value that a tcgen05 fragment epilogue would store"
)


def unplanned_load_refusal() -> exc.BackendUnsupported:
    """The error that ends the bind of a kernel whose stored value loads one
    entry at a scalar of a tile, where the planner does not take the load."""
    return exc.BackendUnsupported("cute", _UNPLANNED_LOAD_REFUSAL)


def analyze_tcgen05_fragment_epilogue_candidate(
    graphs: Sequence[GraphInfo],
    anchor: Node,
    *,
    expected_output_block_ids: tuple[int, ...],
    rows: Tcgen05WorklistRows | None = None,
) -> Tcgen05FragmentEpilogueCandidate:
    """Side-effect-free preflight sharing the fragment planner's extraction.

    Returns why the code after the contraction is not a fragment epilogue, or
    the candidate.  ``rows`` asks for the program of a grouped worklist.

    A decline hands a kernel to the generic lowering.  A kernel that the
    preflight held before the later forms, and that compiled under no
    config then, is not handed on (``_extract_region_before_the_forms``):
    one that was a candidate whose program no plan took stays a candidate,
    with the decline as the reason for which each config is refused
    (``unplanned``), and one whose bind ended at a load of one entry at a
    scalar of a tile ends its bind the same way (``BackendUnsupported``,
    ``_UNPLANNED_LOAD_REFUSAL``).  A candidate whose program a plan took
    then is declined like any other kernel: the proofs that came with the
    forms are made for it too.
    """
    if rows is not None:
        # The program of a grouped worklist is asked for itself: what the
        # preflight held before the later forms is a fragment epilogue's.
        try:
            regions = _extract_worklist_regions(graphs, anchor, rows)
        except _UnsupportedFragment as error:
            return Tcgen05FragmentEpilogueCandidate(error.decline(anchor))
        return Tcgen05FragmentEpilogueCandidate(
            None,
            ordinary_forms=regions[0].ordinary_forms,
            stores=tuple(region.store for region in regions),
            owned=frozenset(node for region in regions for node in region.owned),
        )
    kept: _Region | None = None
    ends_the_bind = False
    try:
        kept = _extract_region_before_the_forms(
            graphs, anchor, expected_output_block_ids
        )
    except _UnplannedLoad:
        ends_the_bind = True
    except _UnsupportedFragment:
        pass
    try:
        region = _extract_region(graphs, anchor, expected_output_block_ids)
    except _UnsupportedFragment as error:
        if ends_the_bind:
            raise unplanned_load_refusal() from None
        decline = error.decline(anchor)
        if kept is None or kept.planned_before:
            return Tcgen05FragmentEpilogueCandidate(decline)
        return Tcgen05FragmentEpilogueCandidate(
            None, stores=(kept.store,), kept=True, unplanned=decline
        )
    return Tcgen05FragmentEpilogueCandidate(
        None,
        masked=region.mask is not None,
        ordinary_forms=region.ordinary_forms,
        stores=(region.store,),
        owned=region.owned,
        planned_before=region.planned_before,
        kept=kept is not None and not kept.planned_before,
        ends_the_bind=ends_the_bind,
    )


# The largest power of one value that the index grammar takes.
_MAX_INDEX_POWER = 16
# The longest text that a power renders to (``_Index.render``).
_MAX_INDEX_TEXT = 1 << 16
# The most terms that an index holds, each counted where it is written:
# a term that the expression names twice counts twice.  The planner's own
# kernels stay below 20.
_MAX_INDEX_TERMS = 128


def _require_index_size(value: sympy.Basic) -> None:
    """An index expression holds at most ``_MAX_INDEX_TERMS`` terms.

    The proofs walk an index as a tree: its simplification
    (``_simplify_semantic``), its ranges, the evaluator of the store proof
    and its text visit a term once for each place that names it.  ``p = (p
    * p + p + 1) // 3`` names the ``p`` before it twice, so a few dozen
    steps of it are an expression of few distinct terms and of more places
    than any walk ends on, whatever its values are.  The places are counted
    here over the distinct terms, each visited once, and an index is asked
    where it is built, ahead of every walk.
    """
    sizes: dict[sympy.Basic, int] = {}

    def size(term: sympy.Basic) -> int:
        known = sizes.get(term)
        if known is None:
            known = min(1 + sum(size(arg) for arg in term.args), _MAX_INDEX_TERMS + 1)
            sizes[term] = known
        return known

    if size(value) > _MAX_INDEX_TERMS:
        raise _UnsupportedFragment(
            "E-LIMIT",
            f"index arithmetic of more than {_MAX_INDEX_TERMS} terms",
        )


def _interpret_index(
    value: sympy.Expr,
    variables: Mapping[str, _T],
    *,
    constant: Callable[[int], _T],
    add: Callable[[tuple[_T, ...]], _T],
    multiply: Callable[[tuple[_T, ...]], _T],
    floor_divide: Callable[[_T, _T], _T],
    modulo: Callable[[_T, _T], _T],
    power: Callable[[_T, int], _T] | None = None,
) -> _T:
    """Interpret the complete logical-index grammar into one target domain.

    A power is a product of its base with itself (``x * x`` is ``x**2`` to
    sympy) unless the domain gives ``power``, as a range does: the square
    of a value is not the product of two values taken apart.  Its exponent
    is a positive integer of at most ``_MAX_INDEX_POWER``.
    """

    def visit(current: sympy.Expr) -> _T:
        if isinstance(current, sympy.Integer):
            return constant(int(current))
        if isinstance(current, sympy.Symbol):
            return variables[str(current)]
        if current.is_Add:
            return add(tuple(visit(cast("sympy.Expr", arg)) for arg in current.args))
        if current.is_Mul:
            return multiply(
                tuple(visit(cast("sympy.Expr", arg)) for arg in current.args)
            )
        if current.is_Pow:
            base, exponent = current.args
            if isinstance(exponent, sympy.Integer) and exponent > 0:
                # Repeated squaring doubles the exponent with each step.
                if exponent > _MAX_INDEX_POWER:
                    raise _UnsupportedFragment(
                        "E-LIMIT",
                        f"index arithmetic {current} is a power above "
                        f"{_MAX_INDEX_POWER}",
                    )
                factor = visit(cast("sympy.Expr", base))
                if power is not None:
                    return power(factor, int(exponent))
                return multiply((factor,) * int(exponent))
        if current.func is sympy.floor:
            numerator, denominator = cast(
                "sympy.Expr", current.args[0]
            ).as_numer_denom()
            return floor_divide(visit(numerator), visit(denominator))
        if current.func is sympy.Mod:
            return modulo(
                visit(cast("sympy.Expr", current.args[0])),
                visit(cast("sympy.Expr", current.args[1])),
            )
        raise _UnsupportedFragment("E-NODE", f"unsupported logical index {current}")

    return visit(value)


@dataclasses.dataclass(frozen=True)
class _Index:
    semantic: sympy.Expr
    bounds: tuple[tuple[sympy.Symbol, int, int], ...] = ()

    def __post_init__(self) -> None:
        _require_index_size(self.semantic)

    @staticmethod
    def constant(value: int) -> _Index:
        return _Index(sympy.Integer(value))

    @staticmethod
    def variable(name: str, upper: int) -> _Index:
        symbol = sympy.Symbol(name, integer=True, nonnegative=True)
        return _Index(symbol, ((symbol, 0, upper),))

    def compile(self) -> _IndexEvaluator:
        """Compile this index once for repeated exhaustive evaluation."""

        def variable(name: str) -> _IndexEvaluator:
            return operator.itemgetter(name)

        def constant(value: int) -> _IndexEvaluator:
            return lambda _values: value

        def add(parts: tuple[_IndexEvaluator, ...]) -> _IndexEvaluator:
            return lambda values: sum(part(values) for part in parts)

        def multiply(parts: tuple[_IndexEvaluator, ...]) -> _IndexEvaluator:
            return lambda values: math.prod(part(values) for part in parts)

        def floor_divide(
            numerator: _IndexEvaluator, denominator: _IndexEvaluator
        ) -> _IndexEvaluator:
            return lambda values: numerator(values) // denominator(values)

        def modulo(
            numerator: _IndexEvaluator, denominator: _IndexEvaluator
        ) -> _IndexEvaluator:
            return lambda values: numerator(values) % denominator(values)

        def power(base: _IndexEvaluator, exponent: int) -> _IndexEvaluator:
            # The base is evaluated once: powers nest (``p = (p * p + 1) // 2``).
            return lambda values: base(values) ** exponent

        variables = {
            str(symbol): variable(str(symbol)) for symbol, _lower, _upper in self.bounds
        }
        return _interpret_index(
            self.semantic,
            variables,
            constant=constant,
            add=add,
            multiply=multiply,
            floor_divide=floor_divide,
            modulo=modulo,
            power=power,
        )

    def render(self, variables: dict[str, str]) -> str:
        # The remainders of this grammar, and the range ``_semantic_interval``
        # gives one, are Python's.  CuTe's integer ``%`` truncates (it keeps
        # the dividend's sign), which is Python's value when the dividend is
        # never negative and the modulus is positive: an index with a
        # remainder not proved so takes ``_cute_python_mod`` for its remainders.
        bounds = {symbol: (lower, upper) for symbol, lower, upper in self.bounds}

        def truncation_differs(remainder: sympy.Basic) -> bool:
            dividend, modulus = (
                _semantic_interval(cast("sympy.Expr", arg), bounds)
                for arg in remainder.args
            )
            return (
                dividend is None
                or dividend[0] < 0
                or modulus is None
                or modulus[0] <= 0
            )

        python_mod = any(
            truncation_differs(remainder)
            for remainder in self.semantic.atoms(sympy.Mod)
        )

        def power(base: str, exponent: int) -> str:
            # The text of a power holds its base once a factor, and powers
            # nest (``p = (p * p + 1) // 2``): each level multiplies the text.
            if (len(base) + 3) * exponent - 1 > _MAX_INDEX_TEXT:
                raise _UnsupportedFragment(
                    "E-LIMIT",
                    "index arithmetic with nested powers renders more than "
                    f"{_MAX_INDEX_TEXT} characters",
                )
            return "(" + " * ".join([base] * exponent) + ")"

        return _interpret_index(
            self.semantic,
            variables,
            constant=lambda value: f"cutlass.Int32({value})",
            add=lambda parts: "(" + " + ".join(parts) + ")",
            multiply=lambda parts: "(" + " * ".join(parts) + ")",
            floor_divide=lambda numerator, denominator: (
                f"(({numerator}) // ({denominator}))"
            ),
            modulo=lambda numerator, denominator: (
                f"_cute_python_mod(({numerator}), ({denominator}))"
                if python_mod
                else f"(({numerator}) % ({denominator}))"
            ),
            power=power,
        )


def _merge_bounds(*indices: _Index) -> tuple[tuple[sympy.Symbol, int, int], ...]:
    merged: dict[sympy.Symbol, tuple[int, int]] = {}
    for index in indices:
        for symbol, lower, upper in index.bounds:
            if merged.setdefault(symbol, (lower, upper)) != (lower, upper):
                raise _UnsupportedFragment(
                    "E-NODE", f"index variable {symbol} has two ranges"
                )
    return tuple((symbol, *merged[symbol]) for symbol in sorted(merged, key=str))


def _semantic_interval(
    value: sympy.Expr, bounds: dict[sympy.Symbol, tuple[int, int]]
) -> tuple[Fraction, Fraction] | None:
    if value.is_Rational:
        rational = Fraction(str(value))
        return rational, rational
    if isinstance(value, sympy.Symbol):
        interval = bounds.get(value)
        if interval is None:
            return None
        return Fraction(interval[0]), Fraction(interval[1])
    if value.is_Add:
        parts = [
            _semantic_interval(cast("sympy.Expr", arg), bounds) for arg in value.args
        ]
        if any(part is None for part in parts):
            return None
        lower = Fraction(0)
        upper = Fraction(0)
        for part in parts:
            if part is not None:
                lower += part[0]
                upper += part[1]
        return lower, upper
    if value.is_Mul:
        result = (Fraction(1), Fraction(1))
        for arg in value.args:
            part = _semantic_interval(cast("sympy.Expr", arg), bounds)
            if part is None:
                return None
            products = tuple(left * right for left in result for right in part)
            result = min(products), max(products)
        return result
    if value.func is sympy.floor:
        part = _semantic_interval(cast("sympy.Expr", value.args[0]), bounds)
        if part is None:
            return None
        return Fraction(math.floor(part[0])), Fraction(math.floor(part[1]))
    if value.func is sympy.Mod:
        part = _semantic_interval(cast("sympy.Expr", value.args[0]), bounds)
        modulus = value.args[1]
        if not isinstance(modulus, sympy.Integer):
            return None
        modulus_value = int(modulus)
        if part is not None and 0 <= part[0] <= part[1] < modulus_value:
            return part
        if modulus_value > 0:
            return Fraction(0), Fraction(modulus_value - 1)
    return None


@functools.lru_cache(maxsize=512)
def _simplify_semantic(
    value: sympy.Expr, bounds_tuple: tuple[tuple[sympy.Symbol, int, int], ...]
) -> sympy.Expr:
    bounds = {symbol: (lower, upper) for symbol, lower, upper in bounds_tuple}

    def visit(current: sympy.Expr) -> sympy.Expr:
        if current.args:
            current = cast(
                "sympy.Expr",
                sympy.simplify(
                    current.func(
                        *(visit(cast("sympy.Expr", arg)) for arg in current.args)
                    )
                ),
            )
        if current.func is sympy.floor:
            interval = _semantic_interval(cast("sympy.Expr", current.args[0]), bounds)
            if interval is not None and math.floor(interval[0]) == math.floor(
                interval[1]
            ):
                return sympy.Integer(math.floor(interval[0]))
        if current.func is sympy.Mod:
            interval = _semantic_interval(cast("sympy.Expr", current.args[0]), bounds)
            modulus = current.args[1]
            if (
                interval is not None
                and isinstance(modulus, sympy.Integer)
                and 0 <= interval[0] <= interval[1] < int(modulus)
            ):
                return cast("sympy.Expr", current.args[0])
        return current

    previous = value
    for _ in range(4):
        current = visit(previous)
        if current == previous:
            return current
        previous = current
    return previous


def _binary(op: str, left: _Index | int, right: _Index | int) -> _Index:
    left = left if isinstance(left, _Index) else _Index.constant(left)
    right = right if isinstance(right, _Index) else _Index.constant(right)
    if op in ("floordiv", "mod") and right.semantic == 0:
        # A bounds proof can simplify a divisor to zero before its final
        # range check. SymPy's remainder would raise, and its quotient
        # would produce a noninteger.
        raise _UnsupportedFragment(
            "E-LIMIT", "index arithmetic divides by a value that can be zero"
        )
    bounds = _merge_bounds(left, right)
    if op == "add":
        semantic = sympy.Add(left.semantic, right.semantic)
    elif op == "mul":
        semantic = sympy.Mul(left.semantic, right.semantic)
    elif op == "floordiv":
        quotient = sympy.Mul(left.semantic, sympy.Pow(right.semantic, -1))
        semantic = cast("sympy.Expr", sympy.floor(quotient))
    elif op == "mod":
        semantic = sympy.Mod(left.semantic, right.semantic)
    else:
        raise AssertionError(op)
    # Ahead of the simplification, which walks the expression too.
    expression = cast("sympy.Expr", semantic)
    _require_index_size(expression)
    return _Index(_simplify_semantic(expression, bounds), bounds)


def _add(left: _Index | int, right: _Index | int) -> _Index:
    return _binary("add", left, right)


def _mul(left: _Index | int, right: _Index | int) -> _Index:
    return _binary("mul", left, right)


def _floordiv(left: _Index | int, right: _Index | int) -> _Index:
    return _binary("floordiv", left, right)


def _mod(left: _Index | int, right: _Index | int) -> _Index:
    return _binary("mod", left, right)


def _constant_index(index: _Index) -> int | None:
    return int(index.semantic) if isinstance(index.semantic, sympy.Integer) else None


def _coords_from_flat(flat: _Index, shape: Sequence[int]) -> list[_Index]:
    coords: list[_Index] = []
    stride = 1
    for extent in reversed(shape):
        coords.append(_mod(_floordiv(flat, stride), extent))
        stride *= extent
    return list(reversed(coords))


def _flat_from_coords(coords: Sequence[_Index], shape: Sequence[int]) -> _Index:
    result = _Index.constant(0)
    for coord, extent in zip(coords, shape, strict=True):
        result = _add(_mul(result, extent), coord)
    return result


def _broadcast_flat(
    flat: _Index, output_shape: Sequence[int], source_shape: Sequence[int]
) -> _Index:
    if len(source_shape) > len(output_shape):
        raise _UnsupportedFragment(
            "E-NODE",
            f"an operand of shape {list(source_shape)} does not broadcast to "
            f"{list(output_shape)}",
        )
    output_coords = _coords_from_flat(flat, output_shape)
    offset = len(output_shape) - len(source_shape)
    source_coords: list[_Index] = []
    for dim, source_extent in enumerate(source_shape):
        output_extent = output_shape[offset + dim]
        if source_extent == 1:
            source_coords.append(_Index.constant(0))
        elif source_extent == output_extent:
            source_coords.append(output_coords[offset + dim])
        else:
            raise _UnsupportedFragment(
                "E-NODE",
                f"an operand of shape {list(source_shape)} does not broadcast to "
                f"{list(output_shape)}",
            )
    return _flat_from_coords(source_coords, source_shape)


def _begin_variable(block_id: int) -> _Index:
    """The begin of the current tile of ``block_id``: any element of its axis."""
    env = CompileEnvironment.current()
    canonical = env.canonical_block_id(block_id)
    extent = env.block_sizes[canonical].size
    if not isinstance(extent, int) or extent <= 0:
        raise _UnsupportedFragment(
            "E-BOUNDS", f"the extent of tile axis {canonical} is not static"
        )
    return _Index.variable(f"begin_{canonical}", extent - 1)


def _uniform_block_extent(block_id: int, node: Node | None) -> int:
    env = CompileEnvironment.current()
    extent = env.block_sizes[env.canonical_block_id(block_id)].size
    if not isinstance(extent, int) or extent <= 0:
        raise _UnsupportedFragment(
            "E-NODE", f"the size of block {block_id} is not static", node
        )
    return extent


def _walk_uniform_index(
    value: object,
    node: Node | None,
    consume: Callable[[sympy.Expr, BlockSizeOrigin | GridOrigin | None], None],
) -> sympy.Expr:
    """Visit each term of a tile-uniform integer once, after its operands.

    The leaves are integer constants, block sizes and tile begins (including
    an ``hl.grid`` index). Sums, products, floor divisions and remainders
    combine them.
    """
    origins = HostFunction.current().expr_to_origin
    if isinstance(value, torch.SymInt):
        expr = _symint_expr(value)
    elif _is_uniform_integer(value):
        expr = sympy.Integer(value)
    else:
        expr = None
    if expr is None:
        raise _UnsupportedFragment(
            "E-NODE", f"{value!r} is not a tile-uniform integer", node
        )

    seen: set[sympy.Expr] = set()

    def visit(current: sympy.Expr) -> None:
        if current in seen:
            return
        seen.add(current)
        if isinstance(current, sympy.Symbol):
            info = origins.get(current)
            origin = None if info is None else info.origin
            if (
                isinstance(origin, (BlockSizeOrigin, TileBeginOrigin))
                or type(origin) is GridOrigin
            ):
                consume(current, origin)
                return
        elif isinstance(current, sympy.Integer):
            consume(current, None)
            return
        elif (
            current.is_Add
            or current.is_Mul
            or isinstance(current, (FloorDiv, Mod, PythonMod))
        ):
            for arg in current.args:
                visit(cast("sympy.Expr", arg))
            consume(current, None)
            return
        raise _UnsupportedFragment(
            "E-NODE",
            f"{current} is not built from tile begins, block sizes and constants",
            node,
        )

    visit(expr)
    return expr


def _uniform_index(
    value: object,
    node: Node | None,
    *,
    begin: Callable[[int], _Index],
    config: Config | None = None,
) -> _Index:
    """Interpret an integer that is uniform over a tile.

    ``begin`` gives the meaning of a block's tile begin: a tile origin in
    the store-identity proof, a bounded variable in bounds proofs and in
    rendering. A block size is its value under ``config``, or without one
    any size up to the block's extent.
    """
    env = CompileEnvironment.current()
    indices: dict[sympy.Expr, _Index] = {}

    def convert(
        current: sympy.Expr, origin: BlockSizeOrigin | GridOrigin | None
    ) -> None:
        if isinstance(origin, GridOrigin):
            result = begin(env.canonical_block_id(origin.block_id))
        elif isinstance(origin, BlockSizeOrigin):
            block_id = origin.block_id
            size = (
                None
                if config is None
                else env.block_sizes[block_id].from_config(config)
            )
            if isinstance(size, int):
                result = _Index.constant(size)
            else:
                extent = _uniform_block_extent(block_id, node)
                symbol = sympy.Symbol(f"size_{block_id}", integer=True, positive=True)
                result = _Index(symbol, ((symbol, 1, extent),))
        elif isinstance(current, sympy.Integer):
            result = _Index.constant(int(current))
        else:
            terms = [indices[cast("sympy.Expr", arg)] for arg in current.args]
            if current.is_Add or current.is_Mul:
                result = functools.reduce(_add if current.is_Add else _mul, terms)
            else:
                left, right = terms
                result = (_floordiv if isinstance(current, FloorDiv) else _mod)(
                    left, right
                )
        indices[current] = result

    expr = _walk_uniform_index(value, node, convert)
    return indices[expr]


def _shape(node: Node, config: Config) -> list[int]:
    value = node.meta.get("val")
    if not isinstance(value, torch.Tensor):
        raise _UnsupportedFragment("E-NODE", "not a tensor value", node)
    return _get_tile_shape(value, CompileEnvironment.current(), config)


def _permutation(node: Node, ndim: int) -> list[int]:
    if node.target is torch.ops.aten.permute.default:
        dims = node.args[1] if len(node.args) > 1 else node.kwargs.get("dims")
        if not isinstance(dims, (list, tuple)):
            raise _UnsupportedFragment("E-NODE", "unsupported view form", node)
        result: list[int] = []
        for dim in dims:
            if not isinstance(dim, int):
                raise _UnsupportedFragment("E-NODE", "unsupported view form", node)
            result.append(dim % ndim)
        return result
    if node.target is torch.ops.aten.transpose.int:
        dim0 = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim0")
        dim1 = node.args[2] if len(node.args) > 2 else node.kwargs.get("dim1")
        if not isinstance(dim0, int) or not isinstance(dim1, int):
            raise _UnsupportedFragment("E-NODE", "unsupported view form", node)
        result = list(range(ndim))
        result[dim0 % ndim], result[dim1 % ndim] = (
            result[dim1 % ndim],
            result[dim0 % ndim],
        )
        return result
    if node.target is torch.ops.aten.t.default and ndim == 2:
        return [1, 0]
    raise _UnsupportedFragment("E-NODE", "unsupported view form", node)


def _resolve_shape(
    node: Node,
    flat: _Index,
    *,
    config: Config,
    evaluate: Callable[[Node, _Index, int | None], object],
    choose: Callable[[_Index, object, object], object],
    projection: int | None = None,
) -> object:
    if node.target in _RESHAPE_TARGETS:
        source = node.args[0]
        if not isinstance(source, Node):
            raise _UnsupportedFragment("E-NODE", "unsupported view form", node)
        return evaluate(source, flat, None)
    if node.target in _PERMUTE_TARGETS:
        source = node.args[0]
        if not isinstance(source, Node):
            raise _UnsupportedFragment("E-NODE", "unsupported view form", node)
        output_coords = _coords_from_flat(flat, _shape(node, config))
        perm = _permutation(node, len(output_coords))
        source_coords = [output_coords[perm.index(dim)] for dim in range(len(perm))]
        return evaluate(
            source, _flat_from_coords(source_coords, _shape(source, config)), None
        )
    if node.target is torch.ops.aten.expand.default:
        source = node.args[0]
        if not isinstance(source, Node):
            raise _UnsupportedFragment("E-NODE", "unsupported view form", node)
        return evaluate(
            source,
            _broadcast_flat(flat, _shape(node, config), _shape(source, config)),
            None,
        )
    if node.target is torch.ops.aten.unsqueeze.default:
        source = node.args[0]
        dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)
        if not isinstance(source, Node) or not isinstance(dim, int):
            raise _UnsupportedFragment("E-NODE", "unsupported view form", node)
        coords = _coords_from_flat(flat, _shape(node, config))
        dim %= len(coords)
        return evaluate(
            source,
            _flat_from_coords(coords[:dim] + coords[dim + 1 :], _shape(source, config)),
            None,
        )
    if node.target is torch.ops.aten.squeeze.dim:
        source = node.args[0]
        dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)
        if not isinstance(source, Node) or not isinstance(dim, int):
            raise _UnsupportedFragment("E-NODE", "unsupported view form", node)
        source_shape = _shape(source, config)
        dim %= len(source_shape)
        coords = _coords_from_flat(flat, _shape(node, config))
        if source_shape[dim] == 1:
            coords.insert(dim, _Index.constant(0))
        return evaluate(source, _flat_from_coords(coords, source_shape), None)
    source_arg = node.args[0] if node.args else None
    if node.target is view_ops.subscript or (
        node.target is memory_ops.load
        and isinstance(source_arg, Node)
        and not _is_host_tensor(source_arg)
    ):
        source = source_arg
        indices = node.args[1] if len(node.args) > 1 else None
        if not isinstance(source, Node) or not isinstance(indices, (list, tuple)):
            raise _UnsupportedFragment("E-NODE", "unsupported view form", node)
        output_coords = iter(_coords_from_flat(flat, _shape(node, config)))
        source_coords: list[_Index] = []
        for index in indices:
            coord = next(output_coords)
            if index is None:
                continue
            if index != slice(None):
                raise _UnsupportedFragment("E-NODE", "unsupported view form", node)
            source_coords.append(coord)
        return evaluate(
            source, _flat_from_coords(source_coords, _shape(source, config)), None
        )
    if _is_split_getitem(node):
        split = node.args[0]
        projection_arg = node.args[1]
        assert isinstance(split, Node) and isinstance(projection_arg, int)
        source = split.args[0]
        if not isinstance(source, Node):
            raise _UnsupportedFragment("E-NODE", "unsupported view form", node)
        return evaluate(source, _add(_mul(flat, 2), projection_arg), None)
    if node.target is view_ops.split:
        if projection not in (0, 1):
            raise _UnsupportedFragment("E-NODE", "unsupported view form", node)
        source = node.args[0]
        if not isinstance(source, Node):
            raise _UnsupportedFragment("E-NODE", "unsupported view form", node)
        return evaluate(source, _add(_mul(flat, 2), projection), None)
    if node.target is view_ops.join:
        left = node.args[0] if node.args else None
        right = node.args[1] if len(node.args) > 1 else None
        if not isinstance(left, Node) or not isinstance(right, Node):
            raise _UnsupportedFragment("E-NODE", "unsupported view form", node)
        coords = _coords_from_flat(flat, _shape(node, config))
        selector = coords[-1]
        source_flat = _flat_from_coords(coords[:-1], _shape(left, config))
        return choose(
            selector,
            evaluate(left, source_flat, None),
            evaluate(right, source_flat, None),
        )
    return evaluate(node, flat, projection)


def _logical_index_value(
    node: Node,
    flat: _Index,
    *,
    config: Config,
    projection: int | None = None,
    tile_origins: Mapping[int, _Index] | None = None,
    memo: dict[tuple[Node, _Index, int | None], _Index] | None = None,
) -> _Index:
    """Interpret a tile-derived integer tensor at one logical coordinate."""
    if memo is None:
        memo = {}
    key = (node, flat, projection)
    if key in memo:
        return memo[key]

    def tile_origin(block_id: int) -> _Index:
        origin = None if tile_origins is None else tile_origins.get(block_id)
        if origin is None:
            raise _UnsupportedFragment(
                "E-STORE", f"the index reads the tile of another axis ({block_id})"
            )
        return origin

    def uniform(value: object, source: Node) -> _Index:
        return _uniform_index(value, source, begin=tile_origin, config=config)

    def evaluate(
        current: Node, current_flat: _Index, current_projection: int | None
    ) -> object:
        if (
            current is not node
            or current_flat != flat
            or current_projection != projection
        ):
            return _logical_index_value(
                current,
                current_flat,
                config=config,
                projection=current_projection,
                tile_origins=tile_origins,
                memo=memo,
            )
        if current.target is tile_index or _is_iota(current):
            shape = _shape(current, config)
            if len(shape) != 1:
                raise _UnsupportedFragment(
                    "E-STORE", "a tile coordinate is one-dimensional", current
                )
            coordinate = _coords_from_flat(current_flat, shape)[0]
            if _is_iota(current):
                start, step = _iota_terms(current)
                return _add(
                    uniform(start, current), _mul(uniform(step, current), coordinate)
                )
            if tile_origins is None:
                return coordinate
            size_node = current.args[0] if current.args else None
            size = (
                size_node.meta.get("val") if isinstance(size_node, Node) else size_node
            )
            block_id = (
                CompileEnvironment.current().get_block_id(size)
                if isinstance(size, (int, torch.SymInt, sympy.Basic))
                else None
            )
            if block_id is None:
                raise _UnsupportedFragment(
                    "E-STORE", "a tile index without a tile block", current
                )
            return _add(
                tile_origin(CompileEnvironment.current().canonical_block_id(block_id)),
                coordinate,
            )

        if _pointwise_operands(current) is None:
            raise _UnsupportedFragment(
                "E-STORE",
                f"{_target_name(current.target)} is not index arithmetic",
                current,
            )
        output_shape = _shape(current, config)

        def argument(value: object) -> _Index:
            if isinstance(value, Node) and isinstance(
                operand := value.meta.get("val"), torch.Tensor
            ):
                index = _logical_index_value(
                    value,
                    _broadcast_flat(current_flat, output_shape, _shape(value, config)),
                    config=config,
                    tile_origins=tile_origins,
                    memo=memo,
                )
                # A tensor of another dtype is converted to the operation's
                # as a constant is.  That narrows it where it has no dims:
                # type promotion takes such a tensor for a scalar.  A dtype
                # that holds every value of the operand's changes none.
                if not _holds_every_value(current.meta["val"].dtype, operand.dtype):
                    _require_operand_in_dtype(index, current)
                return index
            if isinstance(value, Node):
                scalar = uniform(value.meta.get("val"), value)
            elif isinstance(value, (int, bool)):
                scalar = _Index.constant(int(value))
            else:
                raise _UnsupportedFragment(
                    "E-STORE", f"{value!r} is not an index operand", current
                )
            _require_operand_in_dtype(scalar, current)
            return scalar

        target = current.target
        args = current.args
        binary = len(args) >= 2

        def operands(symbol: str) -> tuple[_Index, _Index]:
            """The operands of ``current``, whose result stays in its dtype."""
            left, right = argument(args[0]), argument(args[1])
            _require_no_wrap(symbol, left, right, current)
            return left, right

        if target in {
            operator.add,
            torch.ops.aten.add.Scalar,
            torch.ops.aten.add.Tensor,
        }:
            if current.kwargs.get("alpha", 1) == 1 and binary:
                return _add(*operands("+"))
        elif target in {
            operator.sub,
            torch.ops.aten.sub.Scalar,
            torch.ops.aten.sub.Tensor,
        }:
            if current.kwargs.get("alpha", 1) == 1 and binary:
                left, right = operands("-")
                return _add(left, _mul(right, -1))
        elif target in {
            operator.mul,
            torch.ops.aten.mul.Scalar,
            torch.ops.aten.mul.Tensor,
        }:
            if binary:
                return _mul(*operands("*"))
        elif target in {
            operator.floordiv,
            torch.ops.aten.floor_divide.default,
        }:
            if binary:
                return _floordiv(*operands("//"))
        elif target is torch.ops.aten.div.Tensor_mode:
            rounding_mode = (
                args[2] if len(args) > 2 else current.kwargs.get("rounding_mode")
            )
            if binary and rounding_mode == "floor":
                return _floordiv(*operands("//"))
        elif target in {
            operator.mod,
            torch.ops.aten.remainder.Scalar,
            torch.ops.aten.remainder.Tensor,
        }:
            # A remainder is smaller than its divisor: it cannot wrap.  A
            # divisor that can be zero has none.
            if binary:
                left, right = argument(args[0]), argument(args[1])
                lower, upper = _int32_range(right, current, required=False)
                if lower <= 0 <= upper:
                    raise _UnsupportedFragment(
                        "E-LIMIT",
                        f"index arithmetic ({left.semantic}) % ({right.semantic}) "
                        "divides by a value that can be zero",
                        current,
                    )
                return _mod(left, right)
        elif target in {operator.neg, torch.ops.aten.neg.default}:
            if args:
                operand = argument(args[0])
                _require_no_wrap("-", _Index.constant(0), operand, current)
                return _mul(operand, -1)
        raise _UnsupportedFragment(
            "E-STORE", f"{_target_name(target)} is not index arithmetic", current
        )

    def choose(selector: _Index, left: object, right: object) -> object:
        constant = _constant_index(selector)
        if (
            constant not in (0, 1)
            or not isinstance(left, _Index)
            or not isinstance(right, _Index)
        ):
            raise _UnsupportedFragment(
                "E-STORE", "an index joined from two values", node
            )
        return left if constant == 0 else right

    result = _resolve_shape(
        node,
        flat,
        config=config,
        evaluate=evaluate,
        choose=choose,
        projection=projection,
    )
    if not isinstance(result, _Index):
        raise _UnsupportedFragment("E-STORE", "not an index value", node)
    memo[key] = result
    return result


def _value_coords(value_shape: Sequence[int]) -> list[_Index]:
    """The coordinates of destination element (row, column) in the stored tile.

    The tile is ``(rows, columns)``, or ``(1, rows, columns)`` when the body
    keeps the unit leading tile as an axis.
    """
    row = _Index.variable("row", value_shape[-2] - 1)
    column = _Index.variable("column", value_shape[-1] - 1)
    return [*([_Index.constant(0)] * (len(value_shape) - 2)), row, column]


def _value_flat(value_shape: Sequence[int]) -> _Index:
    """The flat index of destination element (row, column) in the stored tile."""
    return _flat_from_coords(_value_coords(value_shape), value_shape)


def _prove_store_is_tile_identity(
    region: _Region,
    source_shape: Sequence[int],
    destination_shape: Sequence[int],
    value_shape: Sequence[int],
    *,
    source_global_shape: Sequence[int | torch.SymInt],
    expected_output_block_ids: Sequence[int],
    config: Config,
) -> None:
    """Prove derived indices enumerate every translated destination tile.

    ``source_shape`` and ``destination_shape`` are the (batch, row, column)
    extents of the contraction's tile and of the tile the store writes;
    ``value_shape`` is the shape of the stored value, whose axes the
    subscripts consume in order: an index tensor or an exact tile takes one,
    a tile-uniform integer none.  (Three index tensors keep today's form:
    they broadcast against a rank-3 value.)
    """
    env = CompileEnvironment.current()
    store = region.store
    subscripts = store.args[1] if len(store.args) > 1 else None
    if (
        not isinstance(subscripts, (list, tuple))
        or len(subscripts) != len(destination_shape)
        or len(source_shape) != len(destination_shape)
        or len(destination_shape) != len(expected_output_block_ids)
        or len(source_global_shape) != len(destination_shape)
    ):
        raise _UnsupportedFragment(
            "E-STORE", "the store does not subscript batch, row and column", store
        )
    output_node = store.args[0] if store.args else None
    output_value = (
        output_node.meta.get("val") if isinstance(output_node, Node) else None
    )
    if not isinstance(output_value, torch.Tensor) or any(
        not isinstance(extent, int) for extent in output_value.shape
    ):
        raise _UnsupportedFragment(
            "E-STORE", "the destination's extents are not static", store
        )
    tile_counts: list[int] = []
    for source_global, destination_global, source_extent, destination_extent in zip(
        source_global_shape,
        output_value.shape,
        source_shape,
        destination_shape,
        strict=True,
    ):
        source_global_extent = env.size_hint(source_global)
        if (
            source_extent % destination_extent
            or source_global_extent <= 0
            or source_global_extent % source_extent
            or destination_global <= 0
            or destination_global % destination_extent
        ):
            raise _UnsupportedFragment(
                "C-RESIDENCY",
                f"tiles of {source_extent} stored as {destination_extent} do not "
                f"divide an axis of {source_global_extent} stored as "
                f"{destination_global}",
                store,
            )
        if source_global_extent * destination_extent != (
            destination_global * source_extent
        ):
            raise _UnsupportedFragment(
                "E-STORE",
                f"a destination axis of {destination_global} is not the "
                f"contraction's {source_global_extent} at the tile's ratio "
                f"{source_extent}:{destination_extent}",
                store,
            )
        tile_counts.append(source_global_extent // source_extent)
    # ``exact_tile_block_ids`` takes every scalar of a tile for the tile (its
    # end, its id and its count carry its block too), and the store is
    # emitted at the tile's begin: a scalar subscript is the begin of its
    # tile, or the block size that stands for an exact tile.  The id of a
    # tile one element wide is its begin.
    for subscript in subscripts:
        scalar = subscript.meta.get("val") if isinstance(subscript, Node) else subscript
        if (
            isinstance(scalar, torch.SymInt)
            and not is_block_size_index(scalar)
            and not _is_tile_begin(scalar)
            and not _is_id_of_a_unit_tile(scalar, config)
        ):
            raise _UnsupportedFragment(
                "E-STORE",
                "a scalar store subscript is not the begin of its tile (a "
                "tile's end, id or count: the store is emitted at the tile's "
                "begin)",
                store,
            )
    if exact_tile_block_ids(env, subscripts) is not None:
        # Exact source tile indices need no expression enumeration, but a
        # compact output still needs a translated origin (for example
        # source N tile i -> destination N/2 tile i). Global tile coverage
        # above is mandatory for both paths.
        if tuple(source_shape) != tuple(destination_shape):
            raise _UnsupportedFragment(
                "E-STORE",
                "exact tile subscripts store a tile of another shape",
                store,
            )
        return
    coords = _value_coords(value_shape)
    value_flat = _flat_from_coords(coords, value_shape)
    grouped = all(
        isinstance(subscript, Node)
        and isinstance(subscript.meta.get("val"), torch.Tensor)
        for subscript in subscripts
    )
    if grouped and len(value_shape) != len(subscripts):
        raise _UnsupportedFragment(
            "E-STORE", "index tensors address a value of another rank", store
        )
    consumed = 0
    evaluators: list[tuple[_IndexEvaluator, str, int]] = []
    for dim, (
        subscript,
        source_extent,
        destination_extent,
        block_id,
        tile_count,
    ) in enumerate(
        zip(
            subscripts,
            source_shape,
            destination_shape,
            expected_output_block_ids,
            tile_counts,
            strict=True,
        )
    ):
        tile_name = f"tile_{dim}"
        tile = _Index.variable(tile_name, tile_count - 1)
        tile_origins = {env.canonical_block_id(block_id): _mul(tile, source_extent)}

        def tile_origin(
            origin_block_id: int, origins: dict[int, _Index] = tile_origins
        ) -> _Index:
            origin = origins.get(env.canonical_block_id(origin_block_id))
            if origin is None:
                raise _UnsupportedFragment(
                    "E-STORE",
                    f"the index reads the tile of another axis ({origin_block_id})",
                    store,
                )
            return origin

        node = subscript if isinstance(subscript, Node) else None
        subscript_value = subscript if node is None else node.meta.get("val")
        is_tensor = node is not None and isinstance(subscript_value, torch.Tensor)
        takes_axis = is_tensor or is_block_size_index(subscript_value)
        if grouped:
            expected = coords[dim]
        elif not takes_axis:
            expected = _Index.constant(0)
        elif consumed < len(coords):
            expected = coords[consumed]
            consumed += 1
        else:
            raise _UnsupportedFragment(
                "E-STORE", "the subscripts take more axes than the value has", store
            )
        if is_tensor:
            assert node is not None
            subscript_shape = _shape(node, config)
            if grouped:
                flat = _broadcast_flat(value_flat, value_shape, subscript_shape)
            elif subscript_shape == [value_shape[consumed - 1]]:
                flat = expected
            else:
                raise _UnsupportedFragment(
                    "E-STORE",
                    "an index tensor beside tile subscripts spans one value axis",
                    node,
                )
            value = _logical_index_value(
                node, flat, config=config, tile_origins=tile_origins
            )
        elif takes_axis:
            value = _add(
                tile_origin(
                    cast("int", env.get_block_id(cast("torch.SymInt", subscript_value)))
                ),
                expected,
            )
        elif _is_uniform_integer(subscript_value):
            value = _uniform_index(
                subscript_value, node, begin=tile_origin, config=config
            )
        else:
            raise _UnsupportedFragment(
                "E-STORE", f"{subscript!r} is not a store subscript", store
            )
        destination_origin = _mul(tile, destination_extent)
        difference = _add(
            value,
            _mul(_add(destination_origin, expected), -1),
        )
        offset = _constant_index(difference)
        if offset == 0:
            continue
        if offset is not None:
            raise _UnsupportedFragment(
                "E-LIMIT",
                f"the store writes its tile {offset} elements along axis {dim} "
                "(a store shifted from its tile's position is not built)",
                node if node is not None else store,
            )
        # Keep the fallback exact and bounded. Valid affine/floor-divide
        # compact stores simplify above; an exotic expression which does
        # not simplify is accepted only after enumerating its complete
        # finite runtime domain, never from a few sampled tile origins.
        if tile_count * destination_shape[-2] * destination_shape[-1] > 1_000_000:
            raise _UnsupportedFragment(
                "E-STORE",
                "the store index does not simplify to its tile and is too large "
                "to enumerate",
                node if node is not None else store,
            )
        evaluators.append((difference.compile(), tile_name, tile_count))
    if not grouped and consumed != len(coords):
        raise _UnsupportedFragment(
            "E-STORE", "the subscripts take fewer axes than the value has", store
        )
    variables = {"row": 0, "column": 0}
    for evaluator, tile_name, tile_count in evaluators:
        for tile_number in range(tile_count):
            variables[tile_name] = tile_number
            for m in range(destination_shape[-2]):
                variables["row"] = m
                for n in range(destination_shape[-1]):
                    variables["column"] = n
                    if evaluator(variables) != 0:
                        raise _UnsupportedFragment(
                            "E-STORE",
                            "the store index is not the destination tile: element "
                            f"({m}, {n}) of tile {tile_number} lands "
                            f"{evaluator(variables)} elements away",
                            store,
                        )


def _collect_demands(
    node: Node,
    flat: _Index,
    *,
    region: _Region,
    config: Config,
    projection: int | None = None,
    memo: dict[tuple[Node, _Index, int | None], frozenset[tuple[Node, _Index]]]
    | None = None,
) -> frozenset[tuple[Node, _Index]]:
    if memo is None:
        memo = {}
    key = (node, flat, projection)
    if key in memo:
        return memo[key]

    def evaluate(
        current: Node, current_flat: _Index, current_projection: int | None
    ) -> object:
        if (
            current is not node
            or current_flat != flat
            or current_projection != projection
        ):
            return _collect_demands(
                current,
                current_flat,
                region=region,
                config=config,
                projection=current_projection,
                memo=memo,
            )
        if current in region.boundaries:
            return frozenset({(current, current_flat)})
        if (
            current.target is tile_index
            or _is_iota(current)
            or _is_literal_scalar(current)
            or _is_literal_fill(current)
        ):
            return frozenset()
        source = current.args[0] if current.args else None
        if (
            current.target is memory_ops.load
            and isinstance(source, Node)
            and _is_host_tensor(source)
        ):
            output_shape = _shape(current, config)
            demands: set[tuple[Node, _Index]] = set()
            indices = current.args[1] if len(current.args) > 1 else None
            if not isinstance(indices, (list, tuple)):
                raise _UnsupportedFragment(
                    "E-NODE", "side load is not a plain subscript", current
                )
            for index in indices:
                if isinstance(index, Node) and isinstance(
                    index.meta.get("val"), torch.Tensor
                ):
                    index_flat = _broadcast_flat(
                        current_flat, output_shape, _shape(index, config)
                    )
                    demands.update(
                        _collect_demands(
                            index, index_flat, region=region, config=config, memo=memo
                        )
                    )
            return frozenset(demands)
        inputs = _where_inputs(current)
        if inputs is None:
            inputs = _lane_instruction_operands(current)
        if inputs is None:
            inputs = _pointwise_inputs(current)
        if inputs is not None:
            demands: set[tuple[Node, _Index]] = set()
            output_shape = _shape(current, config)
            for input_node in inputs:
                demands.update(
                    _collect_demands(
                        input_node,
                        _broadcast_flat(
                            current_flat, output_shape, _shape(input_node, config)
                        ),
                        region=region,
                        config=config,
                        memo=memo,
                    )
                )
            return frozenset(demands)
        raise _unsupported_region_node(current)

    def choose(selector: _Index, left: object, right: object) -> object:
        if not isinstance(left, frozenset) or not isinstance(right, frozenset):
            raise _UnsupportedFragment("E-NODE", "join of two non-values", node)
        if region.leaves and _constant_index(selector) is None:
            # The lanes of a grouped worklist render no output coordinate
            # (``worklist_program.render_worklist_programs``): a join there
            # is the same side at every output.
            raise _UnsupportedFragment(
                "E-LIMIT",
                "a join whose side depends on the output's row or column in the "
                "value of a grouped worklist's program",
                node,
            )
        return left | right

    result = _resolve_shape(
        node,
        flat,
        config=config,
        evaluate=evaluate,
        choose=choose,
        projection=projection,
    )
    if not isinstance(result, frozenset):
        raise _UnsupportedFragment("E-NODE", "not a program value", node)
    memo[key] = result
    return result


def analyze_tcgen05_fragment_epilogue_plan(
    graphs: Sequence[GraphInfo],
    anchor: Node,
    *,
    expected_output_block_ids: tuple[int, ...],
    config: Config,
    bm: int,
    bn: int,
    bk: int,
    input_dtype: torch.dtype,
    source_global_shape: tuple[int | torch.SymInt, ...],
    declines: list[Tcgen05EpilogueDecline] | None = None,
) -> Tcgen05FragmentEpiloguePlan | None:
    """Finalize exact thread-local fragment ownership for one configuration.

    A refusal returns None and appends its reason to ``declines``.
    """
    try:
        return _plan_tcgen05_fragment_epilogue(
            graphs,
            anchor,
            expected_output_block_ids=expected_output_block_ids,
            config=config,
            bm=bm,
            bn=bn,
            bk=bk,
            input_dtype=input_dtype,
            source_global_shape=source_global_shape,
        )
    except _UnsupportedFragment as error:
        decline = error.decline(anchor)
    except (IndexError, StopIteration, ValueError) as error:
        decline = _UnsupportedFragment(
            "C-RESIDENCY",
            f"the ownership proof ended in {type(error).__name__}: {error}",
            anchor,
        ).decline()
    log.debug("tcgen05 epilogue plan refused for %dx%dx%d: %s", bm, bn, bk, decline)
    if declines is not None:
        declines.append(decline)
    return None


def _plan_tcgen05_fragment_epilogue(
    graphs: Sequence[GraphInfo],
    anchor: Node,
    *,
    expected_output_block_ids: tuple[int, ...],
    config: Config,
    bm: int,
    bn: int,
    bk: int,
    input_dtype: torch.dtype,
    source_global_shape: tuple[int | torch.SymInt, ...],
) -> Tcgen05FragmentEpiloguePlan:
    env = CompileEnvironment.current()
    region = _extract_region(graphs, anchor, expected_output_block_ids)
    # The stored tile is (rows, columns), or (1, rows, columns) when the body
    # keeps the unit leading tile as an axis.  Either way one tile holds one
    # element of the leading (batch) axis.
    value_shape = _shape(region.value, config)
    leading = env.block_sizes[expected_output_block_ids[0]].from_config(config)
    if (
        len(value_shape) not in (2, 3)
        or (len(value_shape) == 3 and value_shape[0] != 1)
        or leading != 1
    ):
        raise _UnsupportedFragment(
            "C-RESIDENCY",
            f"the stored tile {value_shape} (leading tile of {leading}) is not "
            "the rows and columns of one batch element",
            region.value,
        )
    boundary_shapes = {
        tuple(_shape(boundary, config)) for boundary in region.boundaries
    }
    source_shape = (1, bm, bn)
    if not boundary_shapes <= {(bm, bn), source_shape}:
        raise _UnsupportedFragment(
            "C-RESIDENCY",
            f"the program reads accumulator tiles {sorted(boundary_shapes)}, not "
            f"the contraction's {bm}x{bn}",
            region.value,
        )
    destination_shape = (1, value_shape[-2], value_shape[-1])
    if (
        destination_shape[-2] != bm
        or destination_shape[-1] <= 0
        or bn % destination_shape[-1]
    ):
        raise _UnsupportedFragment(
            "C-RESIDENCY",
            f"the stored tile {value_shape} is not the contraction's {bm} rows "
            f"and a divisor of its {bn} columns",
            region.value,
        )
    _prove_store_is_tile_identity(
        region,
        source_shape,
        destination_shape,
        value_shape,
        source_global_shape=source_global_shape,
        expected_output_block_ids=expected_output_block_ids,
        config=config,
    )
    for boundary in region.boundaries:
        value = boundary.meta.get("val")
        if not isinstance(value, torch.Tensor) or value.dtype is not torch.float32:
            raise _UnsupportedFragment(
                "E-NODE", "the accumulator is not a float32 tensor", boundary
            )
    output_node = region.store.args[0] if region.store.args else None
    output_value = (
        output_node.meta.get("val") if isinstance(output_node, Node) else None
    )
    if not isinstance(output_value, torch.Tensor):
        raise _UnsupportedFragment(
            "E-STORE", "the store does not subscript a host tensor", region.store
        )
    store_tile_sizes: tuple[int | torch.SymInt, ...] = ()
    if destination_shape != source_shape:
        if (
            not isinstance(output_value.shape[-2], int)
            or not isinstance(output_value.shape[-1], int)
            or output_value.shape[-2] % destination_shape[-2]
            or output_value.shape[-1] % destination_shape[-1]
        ):
            raise _UnsupportedFragment(
                "C-RESIDENCY",
                f"the stored tile {value_shape} does not divide the destination",
                region.store,
            )
        store_tile_sizes = _fragment_store_tile_sizes(expected_output_block_ids)
    ownership = _query_tcgen05_fragment_ownership(
        bm=bm,
        bn=bn,
        bk=bk,
        destination_bm=destination_shape[-2],
        destination_bn=destination_shape[-1],
        input_dtype=input_dtype,
        output_dtype=output_value.dtype,
    )
    # The compact schedule reuses one register tensor for each source and
    # destination residency subtile. Distinct subtile *counts* are fine,
    # but a layout with different per-subtile register counts needs two
    # separately shaped buffers and is outside this first implementation.
    if ownership.source_register_count != ownership.destination_register_count:
        raise _UnsupportedFragment(
            "C-RESIDENCY",
            f"source subtiles hold {ownership.source_register_count} registers "
            f"per thread, destination subtiles "
            f"{ownership.destination_register_count}",
            region.store,
        )

    output_flat = _value_flat(value_shape)
    demands = tuple(
        sorted(
            _collect_demands(
                region.value,
                output_flat,
                region=region,
                config=config,
            ),
            key=lambda item: (item[0].name, str(item[1].semantic)),
        )
    )
    if not demands:
        raise _UnsupportedFragment(
            "E-REGION", "the stored value does not read the accumulator", region.value
        )
    demand_evaluators = tuple(index.compile() for _, index in demands)
    thread_programs: list[dict[tuple[int, int], tuple[int, tuple[int, ...]]]] = [
        {} for _ in range(ownership.thread_count)
    ]
    variables = {"row": 0, "column": 0}
    for m in range(destination_shape[-2]):
        variables["row"] = m
        for n in range(destination_shape[-1]):
            variables["column"] = n
            destination = ownership.destination_slots[m * destination_shape[-1] + n]
            source_slots: list[_FragmentSlot] = []
            for evaluate in demand_evaluators:
                source_flat = evaluate(variables)
                # A flat index into one accumulator tile, with or without its
                # unit leading axis.
                if not 0 <= source_flat < bm * bn:
                    raise _UnsupportedFragment(
                        "C-RESIDENCY",
                        f"output element ({m}, {n}) reads outside its accumulator tile",
                        region.value,
                    )
                source_slots.append(ownership.source_slots[source_flat])
            if any(slot.thread != destination.thread for slot in source_slots):
                raise _UnsupportedFragment(
                    "C-RESIDENCY",
                    f"output element ({m}, {n}) reads an accumulator element "
                    "another thread holds",
                    region.value,
                )
            source_subtiles = {slot.subtile for slot in source_slots}
            if len(source_subtiles) != 1:
                raise _UnsupportedFragment(
                    "C-RESIDENCY",
                    f"output element ({m}, {n}) reads accumulator elements of "
                    f"{len(source_subtiles)} residency subtiles",
                    region.value,
                )
            (source_subtile,) = source_subtiles
            key = (destination.subtile, destination.register)
            value = (source_subtile, tuple(slot.register for slot in source_slots))
            if key in thread_programs[destination.thread]:
                raise _UnsupportedFragment(
                    "C-RESIDENCY",
                    "two output elements share one destination register",
                    region.value,
                )
            thread_programs[destination.thread][key] = value

    reference = thread_programs[0]
    if not reference or any(program != reference for program in thread_programs):
        raise _UnsupportedFragment(
            "C-RESIDENCY",
            "the register program differs between threads",
            region.value,
        )
    programs: list[_DestinationSubtileProgram] = []
    for destination_subtile in range(ownership.destination_subtile_count):
        grouped: dict[int, list[int]] = {}
        for destination_register in range(ownership.destination_register_count):
            source_subtile, _ = reference[(destination_subtile, destination_register)]
            grouped.setdefault(source_subtile, []).append(destination_register)
        groups: list[_SourceSubtileProgram] = []
        for source_subtile, destination_registers in sorted(grouped.items()):
            boundary_registers = tuple(
                _BoundaryRegisterMap(
                    boundary,
                    index,
                    tuple(
                        reference[(destination_subtile, destination_register)][1][
                            demand_index
                        ]
                        for destination_register in destination_registers
                    ),
                )
                for demand_index, (boundary, index) in enumerate(demands)
            )
            groups.append(
                _SourceSubtileProgram(
                    source_subtile,
                    tuple(destination_registers),
                    boundary_registers,
                )
            )
        programs.append(_DestinationSubtileProgram(tuple(groups)))

    mask_scope, packet_registers = _destination_lane_facts(
        ownership, output_value.dtype.itemsize
    )
    plan = Tcgen05FragmentEpiloguePlan(
        anchor=anchor,
        store_node=region.store,
        value_node=region.value,
        boundary_nodes=region.boundaries,
        owned_nodes=region.owned,
        source_shape=source_shape,
        destination_shape=destination_shape,
        store_tile_sizes=store_tile_sizes,
        programs=tuple(programs),
        source_register_count=ownership.source_register_count,
        destination_register_count=ownership.destination_register_count,
        mask_node=region.mask,
        mask_scope=mask_scope,
        destination_packet_registers=packet_registers,
        new_in_no_form=not region.planned_before and not region.ordinary_forms,
    )
    if plan.mask_node is not None and not plan.changes_shape:
        raise _UnsupportedFragment(
            "E-LIMIT",
            "a row mask on a store that keeps the tile's shape (a row-masked "
            "store is built only for programs that change the tile's shape)",
            region.store,
        )
    if not plan.changes_shape and plan.streaming_program is None:
        raise _UnsupportedFragment(
            "C-RESIDENCY",
            "a same-shape program must map each source subtile to itself",
            region.value,
        )
    return plan


def _render_statements(statements: Sequence[ast.AST], indent: str) -> str:
    return "".join(
        f"{indent}{line}\n"
        for statement in statements
        for line in ast.unparse(ast.fix_missing_locations(statement)).splitlines()
    )


def _register_index_expression(registers: Sequence[int], position: str) -> str:
    """Compress a uniform register map into a device-index expression."""
    if not registers:
        raise RuntimeError("empty committed register map")
    if len(registers) == 1:
        return str(registers[0])
    for period in range(1, len(registers)):
        constant = registers[0]
        within = registers[1] - constant if period > 1 else 0
        across = registers[period] - constant
        if all(
            register
            == across * (index // period) + within * (index % period) + constant
            for index, register in enumerate(registers)
        ):
            terms = []
            if across:
                terms.append(f"cutlass.Int32({across}) * ({position} // {period})")
            if within:
                terms.append(f"cutlass.Int32({within}) * ({position} % {period})")
            if constant or not terms:
                terms.append(f"cutlass.Int32({constant})")
            return "(" + " + ".join(terms) + ")"
    expression = f"cutlass.Int32({registers[-1]})"
    for index in range(len(registers) - 2, -1, -1):
        expression = (
            f"cutlass.Int32({registers[index]}) if {position} == {index} "
            f"else ({expression})"
        )
    return f"({expression})"


class _Evaluator:
    def __init__(
        self,
        state: CodegenState,
        plan: Tcgen05FragmentEpiloguePlan,
        *,
        carrier: str,
        destination_position: str,
        destination_coordinate: str,
        output_flat: _Index,
        boundary_registers: tuple[_BoundaryRegisterMap, ...],
        indent: str,
        terminals: dict[tuple[str, Node, _Index], ast.AST],
    ) -> None:
        self.state = state
        self.plan = plan
        self.carrier = carrier
        self.destination_position = destination_position
        self.output_flat = output_flat
        self.boundary_registers = boundary_registers
        self.indent = indent
        self.terminals = terminals
        self.memo: dict[tuple[Node, _Index, int | None], ast.AST] = {}
        self.lines: list[str] = []
        tile_shape = plan.destination_shape
        # ``_Index.render`` substitutes a variable as it is, so each is one
        # operand: ``2 * column`` is not ``(2 * coordinate) % columns``.
        self.variables = {
            "row": (
                f"(cutlass.Int32({destination_coordinate}[0]) % "
                f"cutlass.Int32({tile_shape[-2]}))"
            ),
            "column": (
                f"(cutlass.Int32({destination_coordinate}[1]) % "
                f"cutlass.Int32({tile_shape[-1]}))"
            ),
        }

    def _uniform(self, value: object, node: Node | None) -> str:
        """Render an integer that is uniform over the tile (``tile.begin + 1``)."""
        from .emitters.memory_access import _cute_tile_begin_expr

        env = CompileEnvironment.current()

        def begin(block_id: int) -> _Index:
            index = _begin_variable(block_id)
            self.variables.setdefault(
                str(index.semantic),
                "cutlass.Int32("
                f"{_cute_tile_begin_expr(self.state, env.block_sizes[block_id].var)})",
            )
            return index

        return _uniform_index(
            value, node, begin=begin, config=self.state.device_function.config
        ).render(self.variables)

    def _bind(self, prefix: str, value: ast.AST) -> ast.AST:
        name = self.state.device_function.new_var(prefix)
        self.lines.append(
            _render_statements(
                [statement_from_string(f"{name} = {{value}}", value=value)], self.indent
            )
        )
        return expr_from_string(name)

    def _boundary(self, node: Node, flat: _Index) -> ast.AST:
        key = ("boundary", node, flat)
        if key in self.terminals:
            return self.terminals[key]
        mapping = next(
            (
                mapping
                for mapping in self.boundary_registers
                if mapping.boundary is node and mapping.index == flat
            ),
            None,
        )
        if mapping is None:
            raise RuntimeError(
                f"missing committed register mapping for {node.name}: {flat.semantic}"
            )
        source_register = _register_index_expression(
            mapping.registers, self.destination_position
        )
        expression = f"{self.carrier}[{source_register}]"
        result = self._bind("tcgen05_epi_acc", expr_from_string(expression))
        self.terminals[key] = result
        return result

    def _tile_index(self, node: Node, flat: _Index) -> ast.AST:
        from .emitters.memory_access import _cute_tile_begin_expr

        key = ("index", node, flat)
        if key in self.terminals:
            return self.terminals[key]
        size_node = node.args[0] if node.args else None
        size = size_node.meta.get("val") if isinstance(size_node, Node) else size_node
        coord = _coords_from_flat(
            flat, _shape(node, self.state.device_function.config)
        )[0]
        index = (
            f"cutlass.Int32({_cute_tile_begin_expr(self.state, size)}) + "
            f"cutlass.Int32({coord.render(self.variables)})"
        )
        # The program computes with the index in its own dtype: ``r * r`` of
        # an Int64 ``tile.index`` does not wrap where an Int32 product does.
        dtype = CompileEnvironment.current().backend.dtype_str(node.meta["val"].dtype)
        if dtype != "cutlass.Int32":
            index = f"{dtype}({index})"
        result = self._bind("tcgen05_epi_index", expr_from_string(index))
        self.terminals[key] = result
        return result

    def _iota(self, node: Node, flat: _Index) -> ast.AST:
        key = ("index", node, flat)
        if key in self.terminals:
            return self.terminals[key]
        start, step = _iota_terms(node)
        coord = _coords_from_flat(
            flat, _shape(node, self.state.device_function.config)
        )[0]
        dtype = CompileEnvironment.current().backend.dtype_str(node.meta["val"].dtype)
        result = self._bind(
            "tcgen05_epi_index",
            expr_from_string(
                f"{dtype}({self._uniform(start, node)} + "
                f"{self._uniform(step, node)} * "
                f"cutlass.Int32({coord.render(self.variables)}))"
            ),
        )
        self.terminals[key] = result
        return result

    def _host_load(self, node: Node, flat: _Index) -> ast.AST:
        from .emitters.memory_access import _cute_scalar_load_expr
        from .emitters.memory_access import _cute_tensor_dim_size_expr
        from .emitters.memory_access import _cute_tile_begin_expr

        key = ("load", node, flat)
        if key in self.terminals:
            return self.terminals[key]
        source = node.args[0]
        indices = node.args[1]
        assert isinstance(source, Node) and isinstance(indices, (list, tuple))
        tensor = source.meta["val"]
        assert isinstance(tensor, torch.Tensor)
        tensor_name = self.state.device_function.tensor_arg(tensor).name
        self.state.device_function.placeholder_args.add(tensor_name)
        output_shape = _shape(node, self.state.device_function.config)
        output_coords = _coords_from_flat(flat, output_shape)
        tensor_indices = [
            index
            for index in indices
            if isinstance(index, Node)
            and isinstance(index.meta.get("val"), torch.Tensor)
        ]
        index_exprs: list[str] = []
        bounds: list[str] = []
        env = CompileEnvironment.current()
        if tensor_indices:
            index_dtype = env.index_type()
            for tensor_dim, index in enumerate(tensor_indices):
                index_flat = _broadcast_flat(
                    flat, output_shape, _shape(index, self.state.device_function.config)
                )
                index_expr = ast.unparse(self.evaluate(index, index_flat))
                index_exprs.append(index_expr)
                if _tile_index_uses_arithmetic(index):
                    dim_size = _cute_tensor_dim_size_expr(
                        self.state, tensor, tensor_dim
                    )
                    bounds.append(
                        f"({index_dtype}({index_expr}) >= {index_dtype}(0) and "
                        f"{index_dtype}({index_expr}) < {index_dtype}({dim_size}))"
                    )
        else:
            output_dim = 0
            for index in indices:
                index_value = (
                    index.meta.get("val") if isinstance(index, Node) else index
                )
                if is_block_size_index(index_value):
                    extent = index_value
                elif isinstance(index, Node):
                    # A tile-uniform integer, proved in bounds by the plan.
                    index_exprs.append(self._uniform(index_value, index))
                    continue
                elif index == slice(None):
                    extent = node.meta["val"].shape[output_dim]
                else:
                    assert isinstance(index, int)
                    index_exprs.append(str(index))
                    continue
                index_exprs.append(
                    f"cutlass.Int32({_cute_tile_begin_expr(self.state, extent)}) + "
                    f"cutlass.Int32({output_coords[output_dim].render(self.variables)})"
                )
                output_dim += 1
        load_expr = _cute_scalar_load_expr(tensor_name, index_exprs, tensor.dtype)
        if bounds:
            dtype = env.backend.dtype_str(tensor.dtype)
            load_expr = f"({load_expr} if {' and '.join(bounds)} else {dtype}(0))"
        result = self._bind(
            "tcgen05_epi_load",
            expr_from_string(load_expr),
        )
        self.terminals[key] = result
        return result

    def _pointwise(
        self, node: Node, flat: _Index, operands: tuple[Node, ...]
    ) -> ast.AST:
        from ..inductor_lowering import PointwiseLowering
        from .scalar_lowering import lower_pointwise_scalar

        lowering = node.meta.get("lowering")
        if not isinstance(lowering, PointwiseLowering):
            raise RuntimeError(f"non-pointwise fragment node {node.name}")
        output_shape = _shape(node, self.state.device_function.config)
        input_values = [
            self.evaluate(
                operand,
                _broadcast_flat(
                    flat,
                    output_shape,
                    _shape(operand, self.state.device_function.config),
                ),
            )
            if isinstance(operand.meta.get("val"), torch.Tensor)
            else expr_from_string(self._uniform(operand.meta.get("val"), operand))
            for operand in operands
        ]
        # A sigmoid takes the pointwise lowering like every other op, with and
        # without ``fast_math`` (``SIGMOID_TEMPLATE``): a fused epilogue
        # computes the bits of the configs that do not fuse it.
        statements: list[ast.AST] = []
        result = lower_pointwise_scalar(
            self.state.codegen,
            node,
            lowering,
            input_values,
            env=self.state.env,
            statements=statements,
        )
        if not isinstance(result, ast.AST):
            raise RuntimeError(f"invalid pointwise fragment result for {node.name}")
        self.lines.append(_render_statements(statements, self.indent))
        return self._bind("tcgen05_epi_value", result)

    def _lane_instruction(
        self, node: Node, flat: _Index, operands: tuple[Node, ...]
    ) -> ast.AST:
        """One instruction over the lane's values (``hl.inline_asm_elementwise``),
        through the helper the generic lowering calls once per element."""
        config = self.state.device_function.config
        backend = CompileEnvironment.current().backend
        shape = _shape(node, config)
        values = [
            f"{backend.dtype_str(operand.meta['val'].dtype)}("
            + ast.unparse(
                self.evaluate(
                    operand, _broadcast_flat(flat, shape, _shape(operand, config))
                )
            )
            + ")"
            for operand in operands
        ]
        asm, constraints = node.args[:2]
        return self._bind(
            "tcgen05_epi_value",
            expr_from_string(
                f"_cute_inline_asm_elementwise(({', '.join(values)},), asm={asm!r}, "
                f"constraints={constraints!r}, "
                f"dtype={backend.dtype_str(node.meta['val'].dtype)}, is_pure=True)"
            ),
        )

    def _where(self, node: Node, flat: _Index, inputs: tuple[Node, ...]) -> ast.AST:
        config = self.state.device_function.config
        shape = _shape(node, config)
        condition, true_value, false_value = (
            self.evaluate(
                input_node, _broadcast_flat(flat, shape, _shape(input_node, config))
            )
            for input_node in inputs
        )
        dtype = CompileEnvironment.current().backend.dtype_str(node.meta["val"].dtype)
        # A typed selection preserves where's promotion and NaN masking;
        # multiplying by a boolean mask would keep NaNs from the unused arm.
        return self._bind(
            "tcgen05_epi_where",
            expr_from_string(
                f"({dtype}({{true_value}}) if {{condition}} else {dtype}({{false_value}}))",
                condition=condition,
                true_value=true_value,
                false_value=false_value,
            ),
        )

    def evaluate(
        self, node: Node, flat: _Index, projection: int | None = None
    ) -> ast.AST:
        key = (node, flat, projection)
        if key in self.memo:
            return self.memo[key]

        def leaf(
            current: Node, current_flat: _Index, current_projection: int | None
        ) -> object:
            if (
                current is not node
                or current_flat != flat
                or current_projection != projection
            ):
                return self.evaluate(current, current_flat, current_projection)
            if current in self.plan.boundary_nodes:
                return self._boundary(current, current_flat)
            if current.target is tile_index:
                return self._tile_index(current, current_flat)
            if _is_iota(current):
                return self._iota(current, current_flat)
            if _is_literal_scalar(current) or _is_literal_fill(current):
                dtype = CompileEnvironment.current().backend.dtype_str(
                    current.meta["val"].dtype
                )
                literal = current.args[0 if _is_literal_scalar(current) else 1]
                return self._bind(
                    "tcgen05_epi_scalar",
                    expr_from_string(
                        f"{dtype}({{value}})",
                        value=ast.Constant(cast("bool | int | float", literal)),
                    ),
                )
            if (selection := _where_inputs(current)) is not None:
                return self._where(current, current_flat, selection)
            source = current.args[0] if current.args else None
            if (
                current.target is memory_ops.load
                and isinstance(source, Node)
                and _is_host_tensor(source)
            ):
                return self._host_load(current, current_flat)
            if (instruction := _lane_instruction_operands(current)) is not None:
                return self._lane_instruction(current, current_flat, instruction)
            operands = _pointwise_operands(current)
            if operands is not None:
                return self._pointwise(current, current_flat, operands)
            raise RuntimeError(f"unsupported committed fragment node {current.name}")

        def choose(selector: _Index, left: object, right: object) -> object:
            if not isinstance(left, ast.AST) or not isinstance(right, ast.AST):
                raise RuntimeError("invalid fragment selection")
            if (constant := _constant_index(selector)) is not None:
                return left if constant == 0 else right
            return self._bind(
                "tcgen05_epi_select",
                expr_from_string(
                    f"({{left}} if ({selector.render(self.variables)}) == "
                    "cutlass.Int32(0) else {right})",
                    left=left,
                    right=right,
                ),
            )

        result = _resolve_shape(
            node,
            flat,
            config=self.state.device_function.config,
            evaluate=leaf,
            choose=choose,
            projection=projection,
        )
        if not isinstance(result, ast.AST):
            raise RuntimeError(f"invalid committed fragment result for {node.name}")
        self.memo[key] = result
        return result


def _render_tcgen05_fragment_group(
    state: CodegenState,
    plan: Tcgen05FragmentEpiloguePlan,
    program: _SourceSubtileProgram,
    *,
    carrier_name: str,
    coordinate_name: str,
    target_dtype: str,
    indent: str,
    output_name: str | None = None,
) -> tuple[str, str]:
    df = state.device_function
    output_flat = _value_flat(_shape(plan.value_node, df.config))
    output = output_name or df.new_var("tcgen05_epi_output")
    destination_position = df.new_var("tcgen05_epi_position")
    destination_index = df.new_var("tcgen05_epi_register")
    destination_coordinate = df.new_var("tcgen05_epi_coord")
    body_indent = indent + "    "
    terminals: dict[tuple[str, Node, _Index], ast.AST] = {}
    evaluator = _Evaluator(
        state,
        plan,
        carrier=carrier_name,
        destination_position=destination_position,
        destination_coordinate=destination_coordinate,
        output_flat=output_flat,
        boundary_registers=program.boundary_registers,
        indent=body_indent,
        terminals=terminals,
    )
    value = evaluator.evaluate(plan.value_node, output_flat)
    destination_register = _register_index_expression(
        program.destination_registers, destination_position
    )
    output_setup = (
        f"{indent}{output} = cute.make_rmem_tensor("
        f"cute.make_layout({carrier_name}.shape), {target_dtype})\n"
        if output_name is None
        else ""
    )
    prelude = (
        f"{indent}assert cute.size({carrier_name}.shape) == "
        f"{plan.source_register_count}, "
        '"tcgen05 source fragment must be complete"\n'
        f"{output_setup}"
        f"{indent}for {destination_position} in "
        f"range({len(program.destination_registers)}):\n"
        f"{body_indent}{destination_index} = "
        f"{destination_register}\n"
        f"{body_indent}{destination_coordinate} = "
        f"{coordinate_name}[{destination_index}]\n"
        f"{''.join(evaluator.lines)}"
        f"{body_indent}{output}[{destination_index}] = "
        f"{target_dtype}({ast.unparse(value)})\n"
    )
    return prelude, output


def render_tcgen05_fragment_epilogue_mask(
    state: CodegenState,
    plan: Tcgen05FragmentEpiloguePlan,
    *,
    coordinate: str,
    indent: str,
) -> tuple[str, str]:
    """Evaluate the store's row mask at one destination element.

    ``coordinate`` is an expression for the element's (row, column) in the
    destination.  Returns the statements and the boolean they bind: every
    mask node is its own statement, so a conjunction is combined pairwise.
    """
    mask = plan.mask_node
    assert mask is not None
    df = state.device_function
    value_shape = _shape(plan.value_node, df.config)
    output_flat = _value_flat(value_shape)
    destination_coordinate = df.new_var("tcgen05_epi_coord")
    evaluator = _Evaluator(
        state,
        plan,
        carrier="",
        destination_position="",
        destination_coordinate=destination_coordinate,
        output_flat=output_flat,
        boundary_registers=(),
        indent=indent,
        terminals={},
    )
    value = evaluator.evaluate(
        mask, _broadcast_flat(output_flat, value_shape, _shape(mask, df.config))
    )
    predicate = df.new_var("tcgen05_epi_row_mask")
    statements = (
        f"{indent}{destination_coordinate} = {coordinate}\n"
        f"{''.join(evaluator.lines)}"
        f"{indent}{predicate} = {ast.unparse(value)}\n"
    )
    return statements, predicate


def render_tcgen05_fragment_epilogue(
    state: CodegenState,
    plan: Tcgen05FragmentEpiloguePlan,
    *,
    carrier_name: str,
    coordinate_name: str,
    target_dtype: str,
    indent: str,
) -> tuple[str, str]:
    """Render a uniform same-shape thread-local register program."""
    program = plan.streaming_program
    if program is None:
        raise RuntimeError("shape-changing fragment requires the scheduled renderer")
    prelude, output = _render_tcgen05_fragment_group(
        state,
        plan,
        program,
        carrier_name=carrier_name,
        coordinate_name=coordinate_name,
        target_dtype=target_dtype,
        indent=indent,
    )
    return prelude, f"{output}.load()"


def render_tcgen05_fragment_epilogue_group(
    state: CodegenState,
    plan: Tcgen05FragmentEpiloguePlan,
    program: _SourceSubtileProgram,
    *,
    carrier_name: str,
    destination_name: str,
    coordinate_name: str,
    target_dtype: str,
    indent: str,
) -> str:
    """Fill one destination fragment from its resident source subtile."""
    prelude, _ = _render_tcgen05_fragment_group(
        state,
        plan,
        program,
        carrier_name=carrier_name,
        coordinate_name=coordinate_name,
        target_dtype=target_dtype,
        indent=indent,
        output_name=destination_name,
    )
    return prelude
