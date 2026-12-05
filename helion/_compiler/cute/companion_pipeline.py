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
* the allocations a producer stores and the consumer accesses are its shared
  tensors (some producer has one), each stored under one name; the consumer
  only loads them.  The consumer stores nothing a producer accesses and has
  no access without an allocation identity;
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
from ...language import memory_ops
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
    consumer_stores = [a for a in consumer if a.kind == "store"]
    if {a.allocation_id for a in consumer_stores} & set().union(*touched):
        return None
    consumed = {a.allocation_id for a in consumer}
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
                and write.subscript_dims[:1] == (0,)
                and write.subscript_affine_block_ids[:1] == (axis.block_id,)
                and write.subscript_index_scales[:1] == (1,)
                and write.subscript_offsets[:1] == (0,)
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
    tables = frozenset(found.table for found in addresses)
    apart = _stores_lie_apart(env, host, [*producers, consumer], tables)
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
            bound.append(root._bind_isolated(args))
    return CompanionRoots(producers=bound[:-1], consumer=bound[-1])
