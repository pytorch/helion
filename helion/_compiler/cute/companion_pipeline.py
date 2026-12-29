"""Roots of the CuTe companion pipeline: legality facts, root slices, bound roots.

``cross_loop_pipeline="companion"`` runs a kernel's leading top-level loops
(the producers) on extra warps of the CTAs that run its last (the consumer) in
one launch: the producers' tasks are claimed from a launch-wide ticket, each
finished chunk of tasks adds to a count, and the consumer's TMA warp waits for
the counts of the rows a work tile reads (``companion_device.py`` holds the
device protocol, ``companion_codegen.py`` the generator).

The pipeline composes the roots as they compile on their own.  Each root is a
*slice* of the user's function: its statements with the other loops (and the
host statements only other loops read) blanked, at the original line numbers.
A slice binds like any kernel, so a root's config is exactly the config of the
standalone kernel that holds only that loop, and the code the pipeline runs
for it is that kernel's code.

What the device IR must prove (``analyze_companion_roots``); every statement is
about the roots and their dependencies, none about a particular kernel:

* the last top-level loop is the consumer, alone in the last phase (an
  explicit ``hl.barrier()`` or an inferred dependency orders it behind the
  loops before it, the producers), with a pure host prelude and a single
  ``return`` tail (``ordered_phases._capture_phase_bundle``);
* every producer is a mover over one task space: its first grid axis has the
  constant block size 1, the producers' task counts agree, and task ``r`` of
  each is its work for row ``r``.  A producer has no atomic access and no
  store without an allocation identity;
* the allocations a producer stores and the consumer loads are its shared
  tensors (some producer has one), each stored under one name.  The consumer
  has no access without an allocation identity, and stores nothing a
  producer accesses but windows of a flat tensor (next item);
* one flat tensor of the caller may take stores of a producer and of the
  consumer where no root loads it and each lays rows out from a base that
  is one value of the launch: the producer a row a task from element
  ``table[index] // divisor`` on, each row's place a product of 64 bits,
  the consumer a window of its worklist's program
  (``fragment_epilogue.worklist_window``), every group's rows from the one
  position its field names.  Stores into windows that lie apart need no
  order, and nothing but the two integers says whether they do: the launch
  compares them in 64 bits before any root stores, and keeps the order of
  the source where they meet (``CompanionWindows``; ``companion_device.py``,
  Alias guard).  The integers lie in tensors no root stores, under their
  own name or as the memory of another tensor.  A window is
  the rows its root can store: where every store a root has into the tensor
  is masked by a row count of the launch (a producer's ``row <
  table[index]``; a worklist's rows of a group, which end below an integer
  of its layout), the launch compares those rows
  (``CompanionWindowRows``), and a tensor laid out for the rows of a call
  takes both.  The worklist's stores are masked so: a layout's integer
  that is negative or past the worklist's rows gives a group rows outside
  the window, which the worklist stores wherever their index lies inside
  the tensor, and the launch keeps the order of the source for it;
* the producers are independent: none accesses an allocation another stores,
  so their tasks may run in any order;
* what a root stores is no memory another root reaches under another
  allocation: two tensors of the caller are two allocations here and may be
  one memory in the call, so every such pair is proven apart, by storage the
  prelude allocates or by the storage facts of the binding's arguments (its
  key holds them: a call whose arguments share storage is another binding,
  which keeps the barrier).  An argument no loop loads or stores is no
  access;
* when a producer reads raw addresses (loads without an allocation identity:
  a stack tensor's), a store of another root either targets storage allocated
  in the prelude, which no address the caller passes can name, or it is the
  launch that looks: the addresses are then the values the producer loads
  from one tensor (an *address table*), and the launch compares every one of
  them with the storage the other roots write before any root stores
  (``CompanionAddresses``; ``companion_device.py``, Alias guard).  Where an
  address names that storage the launch keeps the order of the source.
  What the guard cannot see is one buffer mapped at two addresses (it
  compares virtual addresses, as the launch-time alias guard of the
  tensor-core programs does, ``host_wrappers.mma_dag.MmaDagAliasGuard``):
  that is the caller's to rule out, so a search takes the pipeline for such
  a kernel only where its settings name it
  (``CompanionState.unsearched``), and a config that names it is taken as
  given;
* a tensor allocated in the prelude belongs to one root (the ``return`` counts
  as the consumer's), whether a root names it or a view of it: each slice
  runs the prelude statements it reads, and so allocates what it uses;
* the kernel is no kernel of a process group: there a barrier orders the
  loops of every rank, and the rows of a peer view are another rank's;
* no name of the kernel (its function, its parameters, what its body uses)
  begins like the names the join adds to the roots
  (``companion_device.OWN_NAMES``);
* the inline assembly of every loop is arithmetic on registers
  (``pure_lane_packets.is_pure_scalar_assembly``): what any other snippet
  stores, or loads through an operand (one declared pure may), no access
  says, so the program's barrier orders it and the waits for rows do not.

What a producer's task owns of a shared tensor is the consumer's to match
with what a work tile reads.  The facts say whether it is the row
(``CompanionShared.by_row``: the stores to the tensor take their leading
coordinate from the task axis and the tensor's rows share no byte, so task
``r`` writes row ``r`` and nothing of another); a consumer that waits for
rows of its operand needs that, and a producer the consumer reads nothing of
only has to finish with the launch.  They also say through which tensors the
consumer reads the storage and at how many loads (``CompanionRows``): a wait
covers what one load reads.  Where the consumer reads through another tensor
than the producer stores, the bytes between the two are the trace's only for
tensors that start with their argument in every launch: a tensor placed by a
storage offset has no offset in the facts (``_unplaced``).

What the bound roots must show is checked when a config is generated
(``companion_codegen.py``): the consumer is a grouped tcgen05 worklist whose row
operand is the one shared tensor, or a batched MXFP8 contraction that
reads it the same way (``companion_block_scaled.py``); each producer is
one warp per task on a one-dimensional grid.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import hashlib
import inspect
import linecache
import os
import textwrap
import types
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import sympy
import torch
from torch._dynamo.source import AttrSource
from torch._dynamo.source import GetItemSource
from torch._dynamo.source import LocalSource

from ... import exc
from ...language import _tracing_ops
from ...language import memory_ops
from ...language import tile_ops
from ...language import view_ops
from ...language.inline_asm_ops import inline_asm_elementwise
from ...language.tunable_ops import register_block_size
from ...runtime.kernel import Kernel
from ..ast_extension import ExtendedAST
from ..compile_environment import CompileEnvironment
from ..compile_environment import FixedBlockSizeSource
from ..runtime_tensor_guards import register_tensor_alias_specializations
from ..runtime_tensor_guards import runtime_tensors_are_proven_disjoint
from ..runtime_tensor_guards import tensors_have_proven_disjoint_storage
from ..type_info import CallableType
from ..type_info import TensorType
from .companion_config import WARPS_MAX
from .companion_device import OWN_NAMES
from .fragment_epilogue import worklist_window
from .ordered_phases import _capture_phase_bundle
from .promote_output_axis import _fresh_tensors
from .pure_lane_packets import is_pure_scalar_assembly

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Sequence

    from torch._guards import Source

    from ...runtime.kernel import BoundKernel
    from ..device_ir import DeviceIR
    from ..host_function import HostFunction
    from ..tile_dependency import TileAccess


# The most tasks a join takes.  A companion warp counts rows and tickets in
# ``Int32``.  The end of a ticket's rows is its first row plus a chunk
# before it is cut to the tasks, and every warp of the launch draws one
# claim past the last ticket (the tickets are at most the tasks): a sum or
# a claim that wraps would run no task, or tasks at rows below zero, and
# count rows as complete.  Half the range leaves 2**30 for the chunk and for
# those claims, one a companion warp: more warps than a grid that a device
# holds at once has.
TASKS_MAX = 2**30


@dataclasses.dataclass(frozen=True)
class CompanionShared:
    """A tensor a producer stores and the consumer reads."""

    # Its host name in the producer's stores.
    name: str
    # Whether task ``r`` writes row ``r`` of it, and no byte of another row.
    by_row: bool


@dataclasses.dataclass(frozen=True)
class CompanionRows:
    """Where the rows of a shared tensor lie in its allocation, for a consumer
    that matches them with the bytes it reads."""

    # The tensor (``CompanionShared.name``).
    name: str
    # Bytes from one row to the next and from the allocation's start to the
    # first, as the producer's stores lay them out.  None when the stores
    # disagree or a layout is not a number; the offset also where the trace
    # does not place the tensor for every launch (``_unplaced``).
    row_bytes: int | None
    row_offset: int | None
    # (host name, byte offset in the allocation) of every tensor the consumer
    # reads the allocation through (None for a tensor ``_unplaced`` names),
    # and the loads it has of it: a consumer that waits for the rows one of
    # its loads reads has no other.
    readers: tuple[tuple[str | None, int | None], ...]
    loads: int = 1


@dataclasses.dataclass(frozen=True)
class CompanionAddresses:
    """Addresses a producer reads memory at, and the caller's storage the
    other roots write, which the launch checks them against (module
    docstring)."""

    # The producer that reads at the addresses, by its index.
    producer: int
    # The tensor it loads them from, by its host name: contiguous 64-bit
    # entries, each an address the producer may read at.
    table: str
    entries: int
    # Bytes a read may touch from an address.
    nbytes: int
    # What the other roots store outside the kernel's own allocations: the
    # root's index (the consumer's is the number of producers), the tensor's
    # host name and the bytes from its first element to the end of its last.
    stored: tuple[tuple[int, str, int], ...]


@dataclasses.dataclass(frozen=True)
class CompanionWindowBase:
    """Where a root's rows start in a flat tensor: element
    ``(table[index] // divisor) * scale``, one value of the launch."""

    # The one-dimensional tensor of integers that holds the value, by its
    # host name: contiguous, read by the root and stored by none.
    table: str
    index: int
    divisor: int
    scale: int
    # Bytes of one of the table's integers.
    itemsize: int


@dataclasses.dataclass(frozen=True)
class CompanionWindowRows:
    """The rows of its window a root can store, where its stores say: those
    below the largest of ``count`` integers of ``table`` from ``first`` on,
    values of the launch.  A producer's limit that is negative reads as
    zero; an integer of a worklist's layout that is negative, or past the
    worklist's rows, makes the launch keep the order of the source."""

    # The one-dimensional tensor of integers, by its host name: contiguous,
    # read by the root and stored by none.
    table: str
    first: int
    count: int
    # Bytes of one of the table's integers.
    itemsize: int


# Capability markers: kernels outside this repository read them by module
# and name before they have a producer and the consumer store windows of one
# flat tensor (``CompanionWindows``), and keep the two loops in launches of
# their own when the marker is missing or not 1.  The second says that the
# launch compares the rows the two roots can store (``CompanionWindowRows``),
# so that a tensor laid out for the rows of a call takes both.
COMPANION_WINDOWS_ABI = 1
COMPANION_LIVE_WINDOWS_ABI = 1


@dataclasses.dataclass(frozen=True)
class CompanionWindows:
    """A caller's flat tensor that a producer and the consumer both store
    and no root loads: each lays rows out from a base the launch reads, and
    the launch compares the two windows before any root stores (module
    docstring)."""

    # The tensor, by its host name, and its elements.
    name: str
    elements: int
    # The producer that stores into it, by its index.
    producer: int
    # Its rows: from its base, a row every ``mover_pitch`` elements for each
    # of its ``mover_rows`` tasks, ``mover_elements`` to the end of the last.
    mover: CompanionWindowBase
    mover_elements: int
    mover_rows: int
    mover_pitch: int
    # The tasks that can store: every store the producer has into the tensor
    # is masked by ``row < table[first]``.  None where one is not: every task
    # may store.
    mover_live: CompanionWindowRows | None
    # The consumer's rows, a window of its worklist's program
    # (``fragment_epilogue.worklist_window``): from its base, a row of
    # ``worklist_pitch`` elements for each of the worklist's
    # ``worklist_rows`` rows.
    worklist: CompanionWindowBase
    worklist_elements: int
    worklist_rows: int
    worklist_pitch: int
    # The rows it can store: a group's rows start at one integer of the
    # worklist's layout and end below another (the mask of every store it has
    # into the tensor), so none lies at or past the largest, and none ahead
    # of row 0 or past the worklist's rows where every integer lies in
    # ``[0, worklist_rows]``.  The analysis names windows only with it; None
    # in facts built otherwise: every row of the worklist, and no other, may
    # be stored.
    worklist_live: CompanionWindowRows | None

    def apart(
        self,
        saved: int,
        field: int,
        mover_limit: int | None = None,
        worklist_end: int | None = None,
        worklist_begin: int | None = None,
    ) -> bool:
        """What the launch's guard decides about these two windows for the
        integers it reads (``companion_device``'s check of ``GuardWindows``):
        whether they let the roots run side by side.  ``saved`` is the
        producer's base and ``field`` the worklist's; ``mover_limit`` is the
        integer ``mover_live`` names, ``worklist_end`` the largest of those
        ``worklist_live`` names and ``worklist_begin`` the smallest (None,
        or where the facts name none: every row of the root, and for the
        smallest an integer inside the worklist's rows).

        The windows lie apart where the producer's base names rows of the
        tensor (it is not negative, and the rows the producer can store end
        inside the tensor: past it the index type of its store says where
        they land, if anywhere), the worklist's rows are a window of the
        tensor (the field is not negative and the rows end inside the
        tensor: the worklist stores what lies inside the tensor of any
        others; and no integer of its layout is negative or past the
        worklist's rows: such a group has rows outside the window), and the
        rows the two can store share no element.  It is the verdict on this
        pair alone:
        the launch runs the roots side by side where every check of its
        guard passes, those of its address tables and of its other windows
        too.  A caller that lays the tensor out can ask this much before it
        launches."""
        kept = self.mover_elements
        if self.mover_live is not None and mover_limit is not None:
            # To the end of the last task that stores; nothing without one,
            # whatever a row's columns are to the pitch.
            gap = self.mover_rows * self.mover_pitch - self.mover_elements
            live = min(max(mover_limit, 0), self.mover_rows)
            kept = max(live * self.mover_pitch - gap, 0) if live else 0
        taken = self.worklist_elements
        if (
            self.worklist_live is not None
            and worklist_begin is not None
            and not 0 <= worklist_begin <= self.worklist_rows
        ):
            return False
        if self.worklist_live is not None and worklist_end is not None:
            if not 0 <= worklist_end <= self.worklist_rows:
                return False
            taken = worklist_end * self.worklist_pitch
        rows = field // self.worklist.divisor * self.worklist.scale
        save = saved // self.mover.divisor * self.mover.scale
        return (
            saved >= 0
            and field >= 0
            and (kept == 0 or save + kept <= self.elements)
            and rows + taken <= self.elements
            and (kept == 0 or taken == 0 or save >= rows + taken or rows >= save + kept)
        )


@dataclasses.dataclass(frozen=True)
class CompanionProducer:
    """What the device IR proves about one producer root (module docstring)."""

    # The tensors the consumer reads of this producer, in the order of their
    # first stores; none when the producer only has to finish with the launch.
    shared: tuple[CompanionShared, ...]
    # The root's slice: the function's source with the other roots blanked.
    source: str


# A tensor of a call's arguments: the position of a parameter, then the steps
# from that argument to the tensor, ``("attr", name)`` or ``("item", key)``
# (``runtime.cute.companion_launch.argument_leaf`` follows them).
ArgumentPath = tuple[object, ...]


def _argument_path(source: Source, parameters: Sequence[str]) -> ArgumentPath:
    """The path of an input ``source`` the binding's key reads (a parameter,
    an attribute or an item of one)."""
    if isinstance(source, LocalSource):
        return (parameters.index(source.local_name),)
    if isinstance(source, AttrSource):
        return (*_argument_path(source.base, parameters), ("attr", source.member))
    assert isinstance(source, GetItemSource)
    return (*_argument_path(source.base, parameters), ("item", source.index))


@dataclasses.dataclass(frozen=True)
class CompanionFacts:
    """What the device IR proves about a kernel of producer roots and their
    consumer (module docstring)."""

    # The producers, in the order of their loops.
    producers: tuple[CompanionProducer, ...]
    # Tasks of every producer: task ``r`` is a producer's work for row ``r``.
    tasks: int
    # The consumer's slice.
    consumer_source: str
    # Line of the source block in its file (slices keep the line numbers).
    first_line: int
    # The rows of every shared tensor, producer by producer in the order of
    # ``CompanionProducer.shared``.
    rows: tuple[CompanionRows, ...] = ()
    # The address tables of the launch's alias guard; none when no address a
    # producer reads at can name what another root stores.
    addresses: tuple[CompanionAddresses, ...] = ()
    # The pairs of arguments whose storages the roots' orders rest on lying
    # apart (``_stores_lie_apart``), each argument by its path in a call
    # (``ArgumentPath``).
    apart: tuple[tuple[ArgumentPath, ArgumentPath], ...] = ()
    # The flat tensors a producer and the consumer both store, whose windows
    # the launch's guard compares.
    windows: tuple[CompanionWindows, ...] = ()


@dataclasses.dataclass
class CompanionRoots:
    """The roots bound as kernels of their own, with this binding's
    arguments."""

    producers: list[BoundKernel[Any]]
    consumer: BoundKernel[Any]


@dataclasses.dataclass
class CompanionState:
    """``CuteEnvState.companion``: the facts and, once bound, the roots."""

    facts: CompanionFacts
    roots: CompanionRoots | None = None
    # Why the roots could not be bound (the pipeline is then not offered).
    declined: str | None = None
    # The kernel's default config: its own knobs under the pipeline
    # (``companion_config.enter_companion_config``).
    owner_defaults: dict[str, object] | None = None
    # ``[producer config, ..., consumer config]`` seeds
    # (``companion_config.seed_root_configs``) and how many of them a search
    # starts from.
    seeds: list[list[dict[str, object]]] | None = None
    # What the consumer's form leaves of the knobs: the most companion warps
    # (a grouped worklist leaves every one, a block-scaled consumer
    # ``companion_block_scaled.WARPS_MAX``).
    warps_max: int = WARPS_MAX
    seeds_shown: int = 0
    # A search does not move to the pipeline by itself: its launch would
    # stand under an alias guard over raw addresses, which the kernel's
    # settings did not ask for (the heuristic sets it).  A config that names
    # the pipeline is taken all the same.
    unsearched: bool = False
    # Other column panels the search can try after its initial seeds.
    panel_choices: list[list[dict[str, object]]] = dataclasses.field(
        default_factory=list
    )


def _names(node: ast.AST, ctx: type[ast.expr_context]) -> set[str]:
    return {
        item.id
        for item in ast.walk(node)
        if isinstance(item, ast.Name) and isinstance(item.ctx, ctx)
    }


def _bytes(access: TileAccess, elements: object) -> int | None:
    """``elements`` of ``access``'s tensor in bytes, when it is a number."""
    value = sympy.sympify(elements)
    if access.dtype is None or not value.is_Integer:
        return None
    return int(value) * access.dtype.itemsize


def _span(statement: ast.stmt) -> tuple[int, int] | None:
    first = getattr(statement, "lineno", None)
    last = getattr(statement, "end_lineno", None)
    if not isinstance(first, int) or not isinstance(last, int):
        return None
    return first, last


def _slice_source(lines: list[str], header: int, dropped: list[tuple[int, int]]) -> str:
    """``lines`` with the decorators above line ``header`` and the ``dropped``
    statement spans blanked (1-based, inclusive)."""
    kept = list(lines)
    for first, last in [(1, header - 1), *dropped]:
        for index in range(first - 1, last):
            kept[index] = "\n"
    return "".join(kept)


def _live_prelude(prelude: list[ast.stmt], body: list[ast.stmt]) -> list[ast.stmt]:
    """The prelude statements ``body`` needs: every statement that is not a
    plain assignment, and the assignments a kept statement reads."""
    live: set[str] = set()
    for statement in body:
        live |= _names(statement, ast.Load)
    kept: list[ast.stmt] = []
    for statement in reversed(prelude):
        if isinstance(statement, ast.Assign) and not (
            _names(statement, ast.Store) & live
        ):
            continue
        kept.append(statement)
        live |= _names(statement, ast.Load)
    kept.reverse()
    return kept


def _registers_a_block_size(node: ast.AST) -> bool:
    """Whether ``node`` is a call of ``hl.register_block_size``, by the
    callable its callee was typed as: under any name, and in any expression."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ExtendedAST)
        and isinstance(callee := node.func._type_info, CallableType)
        and callee.value is register_block_size
    )


def _span_bytes(
    shape: Sequence[object], strides: Sequence[object], itemsize: int
) -> int | None:
    """Bytes from a tensor's first element to the end of its last, or None
    where its layout is not a constant one of forward strides."""
    extents = []
    for value in (*shape, *strides):
        size = sympy.sympify(value)
        if not size.is_Integer or size < 0:
            return None
        extents.append(int(size))
    sizes, steps = extents[: len(shape)], extents[len(shape) :]
    if 0 in sizes:
        return 0
    last = sum((size - 1) * step for size, step in zip(sizes, steps, strict=True))
    return (last + 1) * itemsize


def _rows_lie_apart(access: TileAccess) -> bool:
    """Whether the rows of ``access``'s tensor (the elements of one leading
    index) share no byte: a row ends within the stride to the next.  The rows
    of an overlapping view (``as_strided``), of an expanded tensor or of one
    without dimensions do not."""
    if access.dtype is None or not access.tensor_strides:
        return False
    stride = _bytes(access, access.tensor_strides[0])
    row = _span_bytes(
        access.tensor_shape[1:], access.tensor_strides[1:], access.dtype.itemsize
    )
    return stride is not None and row is not None and row <= stride


def _unplaced(prelude: Sequence[ast.stmt]) -> set[str]:
    """The prelude's tensors whose distance from the argument they view is
    not the trace's in every launch.  A view of the prelude starts where its
    owner starts (``ordered_phases._capturable_host_view``), except
    ``as_strided`` with a storage offset, which names a place in the storage
    itself.  The trace has an argument at the start of its storage (its fake
    starts at zero) and the facts key the binding on no storage offset, so
    that place lies as far from the argument as the trace says only in a
    call whose argument starts its storage.  A view of such a tensor is
    another."""
    unplaced: set[str] = set()
    for statement in prelude:
        if isinstance(statement, ast.Assign) and any(
            (isinstance(node, ast.Name) and node.id in unplaced)
            or (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "as_strided"
                and (
                    len(node.args) > 2
                    or any(isinstance(value, ast.Starred) for value in node.args)
                    or any(
                        keyword.arg in (None, "storage_offset")
                        for keyword in node.keywords
                    )
                )
            )
            for node in ast.walk(statement.value)
        ):
            unplaced |= _names(statement, ast.Store)
    return unplaced


_ADDRESS_DTYPES = (torch.int64, torch.uint64)


def _address_table(
    ir: DeviceIR, accesses: Sequence[TileAccess], read: TileAccess
) -> tuple[TileAccess, int] | None:
    """Where ``read`` (a load without an allocation identity) takes its
    addresses from: the load of ``accesses`` whose values they are and the
    bytes a read may touch from an address, or None.  The addresses are a
    stack tensor's, and a 64-bit integer conversion at most stands between
    them and the load."""

    nodes = list(ir.graphs[read.graph_id].graph.nodes)
    if not 0 <= read.graph_node_index < len(nodes):
        return None
    stack = nodes[read.graph_node_index].args[0]
    if not (
        isinstance(stack, (tuple, list))
        and len(stack) == 2
        and all(isinstance(item, torch.fx.Node) for item in stack)
    ):
        return None
    like, pointers = stack
    template = like.meta.get("val")
    if not isinstance(template, torch.Tensor):
        return None
    nbytes = _span_bytes(template.shape, template.stride(), template.element_size())
    while (
        pointers.target is torch.ops.prims.convert_element_type.default
        and len(pointers.args) == 2
        and pointers.args[1] in _ADDRESS_DTYPES
        and isinstance(pointers.args[0], torch.fx.Node)
    ):
        pointers = pointers.args[0]
    if nbytes is None or pointers.target is not memory_ops.load:
        return None
    index = nodes.index(pointers)
    loads = [
        access
        for access in accesses
        if access.graph_id == read.graph_id
        and access.graph_node_index == index
        and access.kind == "load"
    ]
    if len(loads) != 1 or loads[0].dtype not in _ADDRESS_DTYPES:
        return None
    return loads[0], nbytes


def _address_tables(
    ir: DeviceIR, accesses: Sequence[TileAccess]
) -> dict[str, tuple[int, int]] | None:
    """The address tables of a producer's ``accesses``: for every tensor it
    loads addresses from (by host name), its entries and the bytes a read may
    touch from one of them.  None where a load without an allocation identity
    has no table, a table is not a contiguous tensor with a name, or the
    producer stores into one."""
    tables: dict[str, tuple[int, int]] = {}
    written = {access.allocation_id for access in accesses if access.kind == "store"}
    for read in accesses:
        if read.allocation_id >= 0:
            continue
        found = _address_table(ir, accesses, read)
        if found is None:
            return None
        table, nbytes = found
        entries = 1
        contiguous = []
        for size in reversed(table.tensor_shape):
            contiguous.append(entries)
            if not sympy.sympify(size).is_Integer:
                return None
            entries *= int(size)
        if (
            table.tensor_name is None
            or table.allocation_id < 0
            or table.allocation_id in written
            or [*map(sympy.sympify, table.tensor_strides)] != contiguous[::-1]
        ):
            return None
        _entries, bytes_before = tables.get(table.tensor_name, (entries, 0))
        tables[table.tensor_name] = (entries, max(nbytes, bytes_before))
    return tables


def _integer(value: object) -> int | None:
    """An integer a subscript names: a literal, or a size the binding made
    static."""
    if isinstance(value, torch.fx.Node):
        value = value.meta.get("val")
    if type(value) is int:
        return value
    if isinstance(value, torch.SymInt):
        env = CompileEnvironment.current()
        expression = env.specialize_expr(env.shape_env.replace(value._sympy_()))
        if isinstance(expression, sympy.Integer):
            return int(expression)
    return None


def _binary(node: object, target: object) -> tuple[object, object] | None:
    """The operands of ``node`` where it is the call ``target(a, b)``."""
    if (
        isinstance(node, torch.fx.Node)
        and node.op == "call_function"
        and node.target is target
        and not node.kwargs
        and len(node.args) == 2
    ):
        return node.args[0], node.args[1]
    return None


def _as_int64(node: object) -> object:
    """``node`` without the conversions to 64-bit integers around it."""
    while (
        isinstance(node, torch.fx.Node)
        and node.target is torch.ops.prims.convert_element_type.default
        and len(node.args) == 2
        and node.args[1] is torch.int64
    ):
        node = node.args[0]
    return node


def _tile_block(env: CompileEnvironment, node: object, target: object) -> int | None:
    """The block of a tile whose begin or index ``node`` is (``target``)."""
    node = _as_int64(node)
    if not (
        isinstance(node, torch.fx.Node)
        and node.op == "call_function"
        and node.target is target
        and len(node.args) == 1
        and isinstance(node.args[0], torch.fx.Node)
    ):
        return None
    return env.resolve_block_id(node.args[0].meta.get("val"))


def _launch_integer(
    node: object,
) -> tuple[torch.fx.Node, int, int] | None:
    """``(table, index, divisor)`` of ``table[index] // divisor`` (the division
    optional): one element of a one-dimensional host tensor of integers,
    loaded without a mask.  The division is one of the table's integers: a
    divisor they do not hold is another number there (it wraps), and is
    none the launch could divide by."""

    divisor: int | None = 1
    if (
        isinstance(node, torch.fx.Node)
        and node.op == "call_function"
        and node.target is torch.ops.aten.div.Tensor_mode
        and node.kwargs == {"rounding_mode": "floor"}
        and len(node.args) == 2
    ):
        divisor = _integer(node.args[1])
        node = node.args[0]
    if not (
        isinstance(node, torch.fx.Node)
        and node.op == "call_function"
        and node.target is memory_ops.load
        and len(node.args) == 4
        and node.args[2:] == (None, None)
        and isinstance(table := node.args[0], torch.fx.Node)
        and table.op == "call_function"
        and table.target is _tracing_ops._host_tensor
        and isinstance(node.args[1], (list, tuple))
        and len(node.args[1]) == 1
    ):
        return None
    values = table.meta.get("val")
    index = _integer(node.args[1][0])
    if (
        not isinstance(values, torch.Tensor)
        or values.ndim != 1
        or values.dtype not in (torch.int32, torch.int64)
        or index is None
        or not 0 <= index < values.shape[0]
        or divisor is None
        or not 0 < divisor <= torch.iinfo(values.dtype).max
    ):
        return None
    return table, index, divisor


def _mover_window(
    env: CompileEnvironment, store: torch.fx.Node
) -> tuple[torch.fx.Node, int, int, int, int, int] | None:
    """What a producer's store ``buffer[base + row * pitch + column]`` into a
    flat tensor names: ``(table, index, divisor, pitch, row block, column
    block)``, where ``base = table[index] // divisor`` (the division
    optional) is one value of the launch, ``row`` the begin of a tile and
    ``column`` the index of another; None for any other subscript.  The
    row is written ``value * 0 + row`` with a 64-bit ``value`` (the base,
    where it is one), which makes ``row * pitch`` a product of 64 bits, as
    the guard's is: one of 32 bits wraps where the guard's does not, and a
    plain ``row * pitch`` is a product of the trace's integers, which this
    does not read.  The sums are of 64 bits as well: the place of the row,
    and the subscript, whose column a tile gives in the kernel's index type
    and the kernel converts (a sum with an unconverted column is one of the
    column's bits, whatever the place is)."""

    subscripts = store.args[1] if len(store.args) > 1 else None
    if not (
        store.target is memory_ops.store
        and isinstance(subscripts, (list, tuple))
        and len(subscripts) == 1
    ):
        return None
    add, mul = torch.ops.aten.add.Tensor, torch.ops.aten.mul.Tensor
    flat = _binary(subscripts[0], add)
    if flat is None:
        return None
    slot, column = flat
    column_block = _tile_block(env, column, tile_ops.tile_index)
    placed = _binary(slot, add)
    if placed is None or column_block is None:
        return None
    base, scaled = placed
    rows = _binary(scaled, mul)
    start = _launch_integer(base)
    if rows is None or start is None:
        return None
    row, pitch = rows[0], _integer(rows[1])
    widened = _binary(row, add)
    if widened is not None:
        # ``value * 0 + row``: the row as an integer of the value's width.
        zero = _binary(widened[0], mul)
        if zero is None or _integer(zero[1]) != 0:
            return None
        row = widened[1]
    row_block = _tile_block(env, row, tile_ops.tile_begin)
    if row_block is None or pitch is None or pitch <= 0:
        return None
    for computed in (scaled, slot, subscripts[0]):
        value = (
            computed.meta.get("val") if isinstance(computed, torch.fx.Node) else None
        )
        if not (isinstance(value, torch.Tensor) and value.dtype is torch.int64):
            return None
    table, index, divisor = start
    return table, index, divisor, pitch, row_block, column_block


def _mover_limit(
    env: CompileEnvironment, store: torch.fx.Node, row_block: int
) -> tuple[torch.fx.Node, int] | None:
    """``(table, index)`` where ``store`` is masked by ``row < table[index]``:
    the row the begin of ``row_block``'s tile, the integer one element of a
    one-dimensional host tensor, loaded without a mask.  Tasks from that
    integer on store nothing through it."""

    mask = store.args[3] if len(store.args) > 3 else None
    compared = _binary(mask, torch.ops.aten.gt.Scalar)
    limit = None if compared is None else _launch_integer(compared[0])
    if (
        compared is None
        or limit is None
        or limit[2] != 1
        or _tile_block(env, compared[1], tile_ops.tile_begin) != row_block
    ):
        return None
    return limit[0], limit[1]


def _without_new_axis(node: object) -> object:
    """``node`` without a trailing new axis (``value[:, None]``)."""

    if (
        isinstance(node, torch.fx.Node)
        and node.op == "call_function"
        and node.target is view_ops.subscript
        and not node.kwargs
        and len(node.args) == 2
        and isinstance(node.args[1], (list, tuple))
        and list(node.args[1]) == [slice(None, None, None), None]
    ):
        return node.args[0]
    return node


def _layout_entry(node: object) -> tuple[torch.fx.Node, object] | None:
    """``(layout, index)`` of ``layout[index]``: one element of a
    one-dimensional host tensor of integers, loaded without a mask."""

    if not (
        isinstance(node, torch.fx.Node)
        and node.op == "call_function"
        and node.target is memory_ops.load
        and len(node.args) == 4
        and node.args[2:] == (None, None)
        and isinstance(table := node.args[0], torch.fx.Node)
        and table.op == "call_function"
        and table.target is _tracing_ops._host_tensor
        and isinstance(node.args[1], (list, tuple))
        and len(node.args[1]) == 1
    ):
        return None
    values = table.meta.get("val")
    if (
        not isinstance(values, torch.Tensor)
        or values.ndim != 1
        or values.dtype not in (torch.int32, torch.int64)
    ):
        return None
    return table, node.args[1][0]


def _group_layout(
    env: CompileEnvironment, store: torch.fx.Node, rows: object
) -> torch.fx.Node | None:
    """The layout of the rows ``store`` writes, or None: the host tensor
    ``layout`` where ``rows`` is ``layout[g] + index`` of a tile and the
    store's mask is ``index < layout[g + 1] - layout[g]`` (each may carry a
    trailing new axis).  Every row the store writes then lies below
    ``layout[g + 1]``, an integer of the layout."""

    add, sub = torch.ops.aten.add.Tensor, torch.ops.aten.sub.Tensor
    mask = store.args[3] if len(store.args) > 3 else None
    placed = _binary(_without_new_axis(rows), add)
    masked = _binary(_without_new_axis(mask), torch.ops.aten.lt.Tensor)
    if placed is None or masked is None:
        return None
    start, index = placed
    size = _binary(masked[1], sub)
    first = _layout_entry(start)
    block = _tile_block(env, index, tile_ops.tile_index)
    if (
        size is None
        or first is None
        or block is None
        or size[1] is not start
        or _tile_block(env, masked[0], tile_ops.tile_index) != block
    ):
        return None
    end = _layout_entry(size[0])
    following = None if end is None else _binary(end[1], add)
    if (
        end is None
        or following is None
        or end[0].args != first[0].args
        or following[0] is not first[1]
        or _integer(following[1]) != 1
    ):
        return None
    return first[0]


def _window_rows(
    table: torch.fx.Node,
    first: int,
    count: int,
    accesses: Sequence[TileAccess],
    stored: set[int],
) -> CompanionWindowRows | None:
    """``count`` integers of ``table`` from ``first`` on as the rows a root
    can store, or None where the table is not a contiguous tensor with a
    name that the root (``accesses``) reads and no root stores (``stored``)."""
    name = table.args[0] if table.args else None
    values = table.meta.get("val")
    loads = [
        access
        for access in accesses
        if access.tensor_name == name and access.kind == "load"
    ]
    if not (
        isinstance(name, str)
        and isinstance(values, torch.Tensor)
        and values.is_contiguous()
        and loads
        and all(access.allocation_id >= 0 for access in loads)
        and not {access.allocation_id for access in loads} & stored
    ):
        return None
    return CompanionWindowRows(
        table=name, first=first, count=count, itemsize=values.element_size()
    )


def _window_base(
    table: torch.fx.Node,
    index: int,
    divisor: int,
    scale: int,
    accesses: Sequence[TileAccess],
    stored: set[int],
) -> CompanionWindowBase | None:
    """The base ``(table[index] // divisor) * scale`` of a root's window, or
    None where the table is not a contiguous tensor with a name that the
    root (``accesses``) reads and no root stores (``stored``)."""
    name = table.args[0] if table.args else None
    values = table.meta.get("val")
    loads = [
        access
        for access in accesses
        if access.tensor_name == name and access.kind == "load"
    ]
    if not (
        isinstance(name, str)
        and isinstance(values, torch.Tensor)
        and values.is_contiguous()
        and loads
        and all(access.allocation_id >= 0 for access in loads)
        and not {access.allocation_id for access in loads} & stored
    ):
        return None
    return CompanionWindowBase(
        table=name,
        index=index,
        divisor=divisor,
        scale=scale,
        itemsize=values.element_size(),
    )


def _row_tiles(row: object) -> list[torch.fx.Node]:
    """The begins and indexes of tiles that the value ``row`` is computed
    from, each once.  Every value of the expression is read once, however
    often the expression uses it, and a load ends the walk: a group's first
    row is a value the worklist loads, not a tile's."""
    tiles: list[torch.fx.Node] = []
    pending: list[object] = [row]
    seen: set[torch.fx.Node] = set()
    while pending:
        item = pending.pop()
        if (
            not isinstance(item, torch.fx.Node)
            or item in seen
            or item.target is memory_ops.load
        ):
            continue
        seen.add(item)
        if item.target in (tile_ops.tile_index, tile_ops.tile_begin):
            tiles.append(item)
            continue
        for argument in item.args:
            pending.extend(
                argument if isinstance(argument, (list, tuple)) else [argument]
            )
    return tiles


def _stored_windows(
    env: CompileEnvironment,
    ir: DeviceIR,
    producers: Sequence[Sequence[TileAccess]],
    consumer: Sequence[TileAccess],
    allocation: int,
) -> CompanionWindows | None:
    """The windows of ``allocation``, which the consumer and a producer both
    store, or None where the launch could not tell them apart: no root loads
    it, one producer stores rows of it from a base of the launch
    (``_mover_window``), a row a task and the columns of one tile, and the
    consumer's stores are one window of its worklist's program."""

    graph = ir.tile_dependency_graph
    assert graph is not None
    roots = [*producers, consumer]
    touching = [
        [access for access in accesses if access.allocation_id == allocation]
        for accesses in roots
    ]
    movers = [index for index, found in enumerate(touching[:-1]) if found]
    names = {access.tensor_name for found in touching for access in found}
    if (
        len(movers) != 1
        or len(names) != 1
        or None in names
        or any(access.kind != "store" for found in touching for access in found)
    ):
        return None
    (producer,) = movers
    (name,) = names
    assert name is not None
    stored = {
        access.allocation_id
        for accesses in roots
        for access in accesses
        if access.kind == "store"
    }

    def node_of(access: TileAccess) -> torch.fx.Node | None:
        nodes = list(ir.graphs[access.graph_id].graph.nodes)
        if not 0 <= access.graph_node_index < len(nodes):
            return None
        node = nodes[access.graph_node_index]
        return node if node.target is memory_ops.store else None

    def extent(root: int, block: int) -> int | None:
        for axis in graph.task_families[root].axes:
            # An axis whose block size is reused over another extent has none.
            if axis.block_id != block or axis.extent is None:
                continue
            size = sympy.sympify(axis.extent)
            if axis.canonical_origin and size.is_Integer:
                return int(size)
        return None

    # The buffer: one dimension, every element where the tensor lays it.
    first = node_of(touching[producer][0])
    stored_into = first.args[0] if first is not None else None
    buffer = (
        stored_into.meta.get("val") if isinstance(stored_into, torch.fx.Node) else None
    )
    if not (
        isinstance(buffer, torch.Tensor) and buffer.ndim == 1 and buffer.is_contiguous()
    ):
        return None
    elements = int(buffer.shape[0])

    # The mover's rows: task ``r`` writes the columns of one tile from
    # element ``base + r * pitch`` on.
    family = graph.task_families[producer]
    forms = set()
    saves: list[torch.fx.Node] = []
    for access in touching[producer]:
        node = node_of(access)
        found = None if node is None else _mover_window(env, node)
        if node is None or found is None:
            return None
        forms.add(found)
        saves.append(node)
    if len(forms) != 1:
        return None
    ((table, index, divisor, pitch, row_block, column_block),) = forms
    tasks = extent(producer, row_block)
    columns = extent(producer, column_block)
    if (
        row_block != family.axes[0].block_id
        or column_block == row_block
        or tasks is None
        or columns is None
        or tasks < 1
        or columns < 1
    ):
        return None
    mover = _window_base(table, index, divisor, 1, producers[producer], stored)
    # The tasks that can store: below one integer, where every store says so.
    mover_live = None
    limits = [_mover_limit(env, node, row_block) for node in saves]
    limit = limits[0]
    if limit is not None and all(
        other is not None and (other[0].args, other[1]) == (limit[0].args, limit[1])
        for other in limits
    ):
        mover_live = _window_rows(limit[0], limit[1], 1, producers[producer], stored)

    # The worklist's rows: one window, a row of it for every row of the
    # worklist (the lowering places every group's rows from one position).
    windows = []
    layouts: list[torch.fx.Node | None] = []
    for access in touching[-1]:
        node = node_of(access)
        window = None if node is None else worklist_window(node)
        if node is None or window is None:
            return None
        windows.append(window)
        layouts.append(_group_layout(env, node, window.row))
    place = windows[0]
    if not all(place.same_place(window) for window in windows[1:]):
        return None
    # The tile whose rows the window's rows are.
    blocks = {_tile_block(env, tile, tile.target) for tile in _row_tiles(place.row)}
    if len(blocks) != 1 or None in blocks:
        return None
    (row_tile,) = blocks
    assert row_tile is not None
    rows = extent(len(producers), row_tile)
    worklist = _window_base(
        place.field, place.index, place.divisor, place.scale, consumer, stored
    )
    if mover is None or worklist is None or rows is None or rows < 1:
        return None
    # The rows it can store: below the largest integer of one layout, where
    # every store's rows are a group's (``_group_layout``).
    worklist_live = None
    layout = layouts[0]
    if layout is not None and all(
        other is not None and other.args == layout.args for other in layouts
    ):
        entries = layout.meta["val"].shape[0]
        worklist_live = _window_rows(layout, 0, int(entries), consumer, stored)
    if worklist_live is None:
        # Rows the launch cannot bound: the worklist stores a row ahead of
        # row 0 or past its last wherever that row's index lies inside the
        # tensor, and only a layout the launch reads says that it has none.
        return None
    mover_elements = (tasks - 1) * pitch + columns
    worklist_elements = rows * place.pitch
    # The launch compares in 64 bits (``companion_device``'s check of
    # ``GuardWindows``): windows whose ends it could not hold are none it
    # compares.
    if max(mover_elements, worklist_elements, elements + place.scale) >= 1 << 62:
        return None
    return CompanionWindows(
        name=name,
        elements=elements,
        producer=producer,
        mover=mover,
        mover_elements=mover_elements,
        mover_rows=tasks,
        mover_pitch=pitch,
        mover_live=mover_live,
        worklist=worklist,
        worklist_elements=worklist_elements,
        worklist_rows=rows,
        worklist_pitch=place.pitch,
        worklist_live=worklist_live,
    )


def _stores_lie_apart(
    env: CompileEnvironment,
    host: HostFunction,
    roots: Sequence[Sequence[TileAccess]],
    tables: frozenset[str] = frozenset(),
) -> tuple[tuple[ArgumentPath, ArgumentPath], ...] | None:
    """Whether what a root stores is storage no other root accesses under
    another allocation identity: the pairs of arguments whose storages that
    rests on, or None where it does not hold.  Two tensors of the caller are two
    allocations to the dependency analysis and may be one memory in the call
    (a view of the other, the same bytes behind another storage): the
    barrier orders their loops whatever they are, the rows a consumer waits
    for only where it reads them as the producer's tensor.  The proof is the
    binding's: storage the prelude allocates, or the storage facts of its
    arguments, which its key holds
    (``runtime_tensor_guards.register_tensor_alias_specializations``; a call
    whose arguments share storage is another binding).  An argument no root
    loads or stores (one passed for its dtype and shape) is no access, and
    neither is a value the device code computed (a tile's index), which
    names no memory.

    ``tables`` are the tensors the launch reads ahead of every root (its
    guard's, by host name).  What a root loads of its own stores is its own
    order in either form, but the guard has read a table by then: no root
    may store into a table's memory, the root that loads it included.

    The pairs are the ones the binding's storage facts were asked for: a
    compiled kernel called directly is under no key, and its launch asks the
    call for the same pairs (``companion_launch``).  A pair with storage the
    prelude allocates rests on no argument and is none of them."""
    ir = host.device_ir
    memory = {tensor.untyped_storage()._cdata for tensor in host.tensor_to_origin}

    def tensor(access: TileAccess) -> torch.Tensor | None:
        nodes = list(ir.graphs[access.graph_id].graph.nodes)
        if not 0 <= access.graph_node_index < len(nodes):
            return None
        accessed = nodes[access.graph_node_index].args[:1]
        if not accessed or not isinstance(accessed[0], torch.fx.Node):
            return None
        value = accessed[0].meta.get("val")
        if not isinstance(value, torch.Tensor):
            return None
        # A copy the device code made (``dst = dense``) is a fake of its
        # own with the allocation of the tensor it copies: that tensor is
        # the memory.  A copy of either of two tensors is not placed.
        return host.compiler_state.ssa_source(value)

    def in_memory(value: torch.Tensor | None) -> bool:
        # An access the analysis cannot place counts as memory.
        return value is None or value.untyped_storage()._cdata in memory

    register_tensor_alias_specializations(env)
    asked: set[frozenset[Source]] = set()

    def storage_fact(left: torch.Tensor, right: torch.Tensor) -> bool:
        """The key's fact that two inputs' storages lie apart, noted."""
        if not runtime_tensors_are_proven_disjoint(
            env, left, right, allow_unbound=True
        ):
            return False
        pair = []
        for tensor in (left, right):
            source = env.tensor_input_source(tensor) or env.tensor_storage_input_source(
                tensor
            )
            assert source is not None
            pair.append(source)
        asked.add(frozenset(pair))
        return True

    proven: dict[tuple[int, int], bool] = {}
    for stores in roots:
        for other in roots:
            for store in stores:
                if store.kind != "store":
                    continue
                for access in other:
                    if other is stores and access.tensor_name not in tables:
                        continue
                    pair = (store.allocation_id, access.allocation_id)
                    if pair[0] == pair[1] or min(pair) < 0:
                        # One allocation (the facts' other rules), or an
                        # address the launch compares (the alias guard).
                        continue
                    if pair not in proven:
                        left, right = tensor(store), tensor(access)
                        proven[pair] = not (in_memory(left) and in_memory(right)) or (
                            left is not None
                            and right is not None
                            and tensors_have_proven_disjoint_storage(
                                env,
                                left,
                                right,
                                allow_unbound=True,
                                runtime_proof=storage_fact,
                            )
                        )
                    if not proven[pair]:
                        return None
    parameters = list(host.params.signature.parameters)
    pairs = [
        sorted((_argument_path(source, parameters) for source in pair), key=repr)
        for pair in asked
    ]
    return tuple(sorted(((left, right) for left, right in pairs), key=repr))


@contextlib.contextmanager
def entered(env: CompileEnvironment) -> Iterator[None]:
    """``env`` as the current environment.  A heuristic hook is handed the
    environment and may run outside it (a bound kernel's seeds read again);
    the phase capture reads the current one, and the roots' binding leaves
    it."""
    if CompileEnvironment.has_current():
        yield
    else:
        with env:
            yield


def _own_names(host: HostFunction) -> set[str]:
    """The names of ``host``'s kernel that its generated code may carry: the
    function's, its parameters' and those its body uses."""
    nodes = [node for root in (host.args, *host.body) for node in ast.walk(root)]
    return {
        host.name,
        *(node.arg for node in nodes if isinstance(node, ast.arg)),
        *(node.id for node in nodes if isinstance(node, ast.Name)),
    }


def analyze_companion_roots(
    env: CompileEnvironment, host: HostFunction
) -> CompanionFacts | None:
    """The companion facts of ``host``'s kernel under ``env``, or None (module
    docstring)."""
    ir = host.device_ir
    graph = ir.tile_dependency_graph
    count = len(ir.root_ids)
    if (
        graph is None
        or count < 2
        or len(graph.task_families) != count
        or len(ir.phases) < 2
        or len(ir.phases[-1].roots) != 1
        or [root for phase in ir.phases for root in phase.roots] != [*range(count)]
        # The roots are bound with this binding's arguments: its key must fix
        # everything theirs would.
        or not env.settings.static_shapes
        # A barrier of a process group orders the loops of every rank, and a
        # peer view's rows are another rank's to write: the tickets of one
        # launch order neither.
        or env.process_group_name is not None
        # Each root is bound and configured on its own, and each that reads
        # a tunable the kernel registers replays the registration: the
        # roots of one launch could run two values of one tunable, which
        # no config of the source program does.
        or env.config_spec.user_defined_tunables
        # The join adds parameters, variables and module names of its own.
        or any(name.startswith(OWN_NAMES) for name in _own_names(host))
        # Inline assembly may store, or read memory, where no access says:
        # the program's barrier orders both, the waits for rows neither.  A
        # snippet declared pure may still load through an operand, so only
        # one proven to be arithmetic on registers passes.
        or any(
            node.op == "call_function"
            and node.target is inline_asm_elementwise
            and not is_pure_scalar_assembly(node.args[0], node.args[1], node.args[4])
            for info in ir.graphs
            for node in info.graph.nodes
        )
    ):
        return None
    roots = [node for phase in ir.phases for node in phase.root_nodes]
    try:
        # Each root is a slice that binds on its own: a prelude view of
        # another element size is an ordinary host view there.
        bundle, plan = _capture_phase_bundle(host, ir, roots, dtype_views=True)
    except exc.BackendUnsupported:
        return None
    first, last = host.body.index(roots[0]), host.body.index(roots[-1])
    prelude, tail = host.body[:first], host.body[last + 1 :]
    if bundle.body[: plan.root_index] != prelude:
        # A folded constexpr branch: its statements are not top-level source
        # statements a slice could blank.
        return None

    *producers, consumer = (
        [access for access in graph.accesses if access.root == root]
        for root in range(count)
    )
    if any(access.allocation_id < 0 or access.is_atomic for access in consumer):
        return None
    if any(
        access.is_atomic or (access.allocation_id < 0 and access.kind == "store")
        for accesses in producers
        for access in accesses
    ):
        return None
    touched = [{a.allocation_id for a in accesses} for accesses in producers]
    stored = [
        {a.allocation_id for a in accesses if a.kind == "store"}
        for accesses in producers
    ]
    if any(
        stored[one] & touched[other]
        for one in range(len(producers))
        for other in range(len(producers))
        if one != other
    ):
        return None
    # What the consumer stores of the producers' tensors: flat tensors whose
    # rows each root lays out from a base of its own, for the launch to
    # compare (``CompanionWindows``), or nothing.
    consumer_stores = {a.allocation_id for a in consumer if a.kind == "store"}
    windows = []
    for allocation in sorted(consumer_stores & set().union(*touched)):
        found = _stored_windows(env, ir, producers, consumer, allocation)
        if found is None:
            return None
        windows.append(found)
    consumed = {a.allocation_id for a in consumer} - (
        consumer_stores & set().union(*touched)
    )
    if not any(allocations & consumed for allocations in stored):
        return None

    # One task space: a task per row, the same rows for every producer.
    unplaced = _unplaced(prelude)
    extents = set()
    shared: list[tuple[CompanionShared, ...]] = []
    rows: list[CompanionRows] = []
    for accesses, family in zip(producers, graph.task_families[:-1], strict=True):
        axis = family.axes[0]
        block = env.block_sizes[axis.block_id]
        if axis.extent is None:
            # Rows that a tensor counts: no task space the bind knows.
            return None
        extent = sympy.sympify(axis.extent)
        if not (
            axis.canonical_origin
            and extent is not None
            and extent.is_Integer
            and isinstance(source := block.block_size_source, FixedBlockSizeSource)
            and isinstance(source.value, int)
            and source.value == 1
        ):
            return None
        extents.add(int(extent))
        stores: dict[int, list[TileAccess]] = {}
        for access in accesses:
            if access.kind == "store" and access.allocation_id in consumed:
                stores.setdefault(access.allocation_id, []).append(access)
        tensors = []
        for allocation, writes in stores.items():
            names = {write.tensor_name for write in writes}
            if len(names) != 1 or None in names:
                return None
            (name,) = names
            assert name is not None
            by_row = all(
                write.layout_is_symbolically_exact
                and (row := next(iter(write.spans), None)) is not None
                and row.is_tile(axis.block_id)
                # A task that writes row ``r`` writes no byte of another row.
                and _rows_lie_apart(write)
                for write in writes
            )
            # A tensor without dimensions has no rows.
            layouts = {
                (
                    _bytes(write, write.tensor_strides[0])
                    if write.tensor_strides
                    else None,
                    _bytes(write, write.storage_offset),
                )
                for write in writes
            }
            row_bytes, row_offset = layouts.pop() if len(layouts) == 1 else (None, None)
            if name in unplaced:
                row_offset = None
            read = [access for access in consumer if access.allocation_id == allocation]
            readers = {
                (
                    access.tensor_name,
                    None
                    if access.tensor_name in unplaced
                    else _bytes(access, access.storage_offset),
                )
                for access in read
            }
            tensors.append(CompanionShared(name=name, by_row=by_row))
            rows.append(
                CompanionRows(
                    name=name,
                    row_bytes=row_bytes,
                    row_offset=row_offset,
                    readers=tuple(sorted(readers, key=repr)),
                    loads=len(read),
                )
            )
        shared.append(tuple(tensors))
    if len(extents) != 1:
        return None
    (tasks,) = extents
    if tasks > TASKS_MAX:
        return None

    # Prelude tensors: one owner each, and fresh storage under the stores of
    # the other roots when a producer reads raw addresses.
    used = [_names(root, ast.Load) for root in roots]
    used[-1] = used[-1].union(*(_names(statement, ast.Load) for statement in tail))
    if any(
        sum(name in names for names in used) > 1 for name in plan.materialized_names
    ):
        return None
    # A block size the prelude registers is registered again by every slice
    # that keeps its statement, and each slice's config chooses its value:
    # one that two slices keep could take two values in one launch.  A slice
    # keeps what it reads through whatever names (``b_copy = b``), and every
    # statement that is not a plain assignment (``_live_prelude``).
    slices = [
        *(_live_prelude(prelude, [root]) for root in roots[:-1]),
        _live_prelude(prelude, [roots[-1], *tail]),
    ]
    if any(
        sum(any(statement is kept for kept in live) for live in slices) > 1
        for statement in prelude
        if any(_registers_a_block_size(node) for node in ast.walk(statement))
    ):
        return None
    # The prelude's tensors of fresh storage, allocations and their views,
    # with the storage each names.  A slice runs the prelude statements it
    # reads, so a root that reaches an allocation through a view allocates
    # one of its own: two roots that reach one, under whatever names, would
    # each use a buffer the other never sees.
    fresh = _fresh_tensors(bundle, integer_metadata_calls=True)
    allocated = {
        target.id: info.proxy().untyped_storage()._cdata
        for statement in prelude
        if isinstance(statement, ast.Assign)
        and isinstance(statement.value, ExtendedAST)
        and isinstance(info := statement.value._type_info, TensorType)
        and info.proxy() in fresh
        for target in statement.targets
        if isinstance(target, ast.Name)
    }
    reached = [
        {allocated[name] for name in names if name in allocated} for names in used
    ]
    if any(
        reached[one] & reached[other] for one in range(count) for other in range(one)
    ):
        return None
    raw = [any(a.allocation_id < 0 for a in accesses) for accesses in producers]
    addresses: list[CompanionAddresses] = []
    if any(raw):
        fresh_names = set(allocated)
        for reader in range(len(producers)):
            if not raw[reader]:
                continue
            # What the other roots store outside the prelude's allocations:
            # an address may name it, so the launch has to look.
            guarded: dict[tuple[int, str], int] = {}
            for root, accesses in enumerate([*producers, consumer]):
                for store in accesses:
                    if (
                        root == reader
                        or store.kind != "store"
                        or store.tensor_name in fresh_names
                    ):
                        continue
                    nbytes = (
                        None
                        if store.dtype is None
                        else _span_bytes(
                            store.tensor_shape,
                            store.tensor_strides,
                            store.dtype.itemsize,
                        )
                    )
                    if store.tensor_name is None or nbytes is None:
                        return None
                    key = (root, store.tensor_name)
                    guarded[key] = max(nbytes, guarded.get(key, 0))
            if not guarded:
                continue
            tables = _address_tables(ir, producers[reader])
            if tables is None:
                return None
            addresses += [
                CompanionAddresses(
                    producer=reader,
                    table=table,
                    entries=entries,
                    nbytes=nbytes,
                    stored=tuple((*key, size) for key, size in guarded.items()),
                )
                for table, (entries, nbytes) in tables.items()
            ]

    # The slices: whole top-level statements, each on lines of its own.
    fn = host.definition.fn
    try:
        lines, first_line = inspect.getsourcelines(fn)
    except (OSError, TypeError):
        return None
    block_source = textwrap.dedent("".join(lines))
    lines = block_source.splitlines(keepends=True)
    tree = ast.parse(block_source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return None
    header = tree.body[0].lineno
    spans = [_span(statement) for statement in host.body]
    if (
        len(spans) != len(tree.body[0].body)
        or any(span is None for span in spans)
        or any(
            before is None or after is None or before[1] >= after[0]
            for before, after in zip([(header, header), *spans], spans, strict=False)
        )
    ):
        # A rewritten body, or statements that share a line.
        return None

    def slice_source(keep: list[ast.stmt]) -> str | None:
        dropped = [
            span
            for statement in host.body
            if statement not in keep and (span := _span(statement)) is not None
        ]
        source = _slice_source(lines, header, dropped)
        (definition,) = ast.parse(source).body
        assert isinstance(definition, ast.FunctionDef)
        return source if len(definition.body) == len(keep) else None

    # The barriers between the loops are in no slice.
    described = []
    for root, live, tensors in zip(roots[:-1], slices[:-1], shared, strict=True):
        source = slice_source([*live, root])
        if source is None:
            return None
        described.append(CompanionProducer(shared=tensors, source=source))
    consumer_source = slice_source([*slices[-1], roots[-1], *tail])
    if consumer_source is None:
        return None
    # Asked last: the question makes the binding one of its arguments'
    # storage (``_stores_lie_apart``), which a kernel whose root analysis
    # fails has no use for.  A kernel the heuristic declines afterwards
    # (roots that do not bind, ``worklist_refusal``) has the specialization.
    tables = {found.table for found in addresses}
    for pair in windows:
        tables |= {
            placed.table
            for placed in (
                pair.mover,
                pair.worklist,
                pair.mover_live,
                pair.worklist_live,
            )
            if placed is not None
        }
    apart = _stores_lie_apart(env, host, [*producers, consumer], frozenset(tables))
    if apart is None:
        return None
    return CompanionFacts(
        producers=tuple(described),
        tasks=tasks,
        consumer_source=consumer_source,
        first_line=first_line,
        rows=tuple(rows),
        addresses=tuple(addresses),
        apart=apart,
        windows=tuple(windows),
    )


def _slice_function(
    fn: types.FunctionType, source: str, first_line: int, role: str
) -> types.FunctionType:
    """``fn`` with the body of ``source`` (one of its slices): same globals,
    defaults and annotations, same line numbers, and a file name of its own
    whose base name is the original's (source comments stay the same).  The
    name holds the role and a digest of the slice: ``linecache`` keeps a
    function's lines by its file name (the source comments, the source hash
    and ``inspect`` read them there), and the kernels of one file each keep
    theirs."""
    original = inspect.getsourcefile(fn) or fn.__code__.co_filename
    text = "\n" * (first_line - 1) + source
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    filename = os.path.join(
        f"<helion companion {role} {digest}>", original.lstrip(os.sep)
    )
    linecache.cache[filename] = (
        len(text),
        None,
        text.splitlines(keepends=True),
        filename,
    )
    module = compile(text, filename, "exec", dont_inherit=True)
    (code,) = (
        const
        for const in module.co_consts
        if isinstance(const, types.CodeType) and const.co_name == fn.__name__
    )
    result = types.FunctionType(code, fn.__globals__, fn.__name__, fn.__defaults__)
    result.__kwdefaults__ = fn.__kwdefaults__
    result.__annotations__ = dict(fn.__annotations__)
    result.__module__ = fn.__module__
    result.__qualname__ = fn.__qualname__
    result.__doc__ = fn.__doc__
    return result


def bind_companion_roots(
    env: CompileEnvironment, host: HostFunction, facts: CompanionFacts
) -> CompanionRoots:
    """Bind the root slices with the arguments ``env`` is being bound with.
    ``env`` is the current environment; it is left while the roots compile."""

    fn = cast("types.FunctionType", host.definition.fn)
    values = env.runtime_arg_values_by_name
    parameters = list(inspect.signature(fn).parameters)
    missing = [name for name in parameters if name not in values]
    if missing:
        raise exc.BackendUnsupported(
            "cute",
            "companion pipeline: the roots bind with the kernel's arguments, "
            f"and this compile has none for {missing}",
        )
    args = tuple(values[name] for name in parameters)
    # The first producer's file name is the one a kernel of one producer had.
    slices = [
        ("producer" if index == 0 else f"producer {index}", producer.source)
        for index, producer in enumerate(facts.producers)
    ]
    bound = []
    with env.suspend():
        for role, source in (*slices, ("consumer", facts.consumer_source)):
            root = Kernel(
                _slice_function(fn, source, facts.first_line, role),
                settings=env.settings,
            )
            own = root._bind_isolated(args)
            # A block of the launch runs many tasks of the producers, and the consumer's
            # beside them: none of these programs may end it (``idle_blocks``).
            own.config_spec.cute_idle_block_sites = False
            bound.append(own)
    return CompanionRoots(producers=bound[:-1], consumer=bound[-1])
