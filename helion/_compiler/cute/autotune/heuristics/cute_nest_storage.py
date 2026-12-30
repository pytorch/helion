"""What the device IR shows of a kernel's memory accesses and of the values
its loops reduce: the facts the seed gates of the row-loop heuristics share
(``CuteLaneCarryRowHeuristic``, ``CuteResidentReductionHeuristic``).

A gate keeps a family from planting seeds on a kernel its lowering declines
at every config; the lowering still proves each config it is given.
``lanes_may_reorder`` is the gate of the seeds that give a thread several
lanes around a store, whose order the lowering does not always prove.
"""

from __future__ import annotations

import ast
import dataclasses
import itertools
from typing import TYPE_CHECKING
from typing import cast

import torch

from .....language import _tracing_ops
from .....language.atomic_ops import ATOMIC_OPS
from .....language.memory_ops import is_tile_index_load
from .....language.memory_ops import load as language_load
from .....language.memory_ops import store as language_store
from ....ast_extension import ExtendedAST
from ....fx_side_effects import is_impure_node
from ....runtime_tensor_guards import tensor_pairs_with_proven_disjoint_storage
from ....utils import compute_slice_size
from ....utils import dim_subscripts

if TYPE_CHECKING:
    import sympy

    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


def is_block_size(
    dim: int | torch.SymInt, symbol: sympy.Expr, size: int | None
) -> bool:
    """Whether a dim is a block's: its size symbol or, traced at its static length, that
    ``size`` (a SymInt of the number where a dynamic kernel specializes it)."""
    return (
        dim._sympy_() in (symbol, size)
        if isinstance(dim, torch.SymInt)
        else dim == size
    )


def block_dims(value: object, symbol: sympy.Expr, size: int | None) -> int:
    """The dims of a tensor value that are a block's (``is_block_size``)."""
    if not isinstance(value, torch.Tensor):
        return 0
    return sum(is_block_size(dim, symbol, size) for dim in value.shape)


def reduces(node: torch.fx.Node, symbol: sympy.Expr, size: int | None) -> bool:
    """Whether ``node``'s value has fewer dims of a block (``block_dims``)
    than one of its inputs: a reduction along that block.  A load indexes
    its tensor and reduces nothing, however many dims of the tensor's
    static shape have the block's length (a split of as many rows as the
    rows have columns)."""
    value = node.meta.get("val")
    if node.target is language_load:
        return False
    return isinstance(value, torch.Tensor) and any(
        block_dims(argument.meta.get("val"), symbol, size)
        > block_dims(value, symbol, size)
        for argument in node.all_input_nodes
    )


def inputs(node: torch.fx.Node) -> set[torch.fx.Node]:
    """``node`` and every node its value is computed from."""
    seen: set[torch.fx.Node] = set()
    pending = [node]
    while pending:
        current = pending.pop()
        if current not in seen:
            seen.add(current)
            pending.extend(current.all_input_nodes)
    return seen


@dataclasses.dataclass(frozen=True)
class HostTensorAccesses:
    """The host tensors a kernel's device graphs load and store."""

    # Each tensor's traced value, by its name in the kernel.
    tensors: dict[str, torch.Tensor]
    loaded: frozenset[str]
    # ``(graph id, tensor name, store node)`` of every store, in graph order.
    stores: tuple[tuple[int, str, torch.fx.Node], ...]

    def stored(self, graph_id: int) -> list[str]:
        """The tensors the stores of one graph write, one per store."""
        return [name for graph, name, _node in self.stores if graph == graph_id]


def host_tensor_accesses(
    device_ir: DeviceIR, *, include_atomics: bool = False
) -> HostTensorAccesses | None:
    """The loads and stores of ``device_ir``'s graphs by host tensor, with
    ``include_atomics`` its atomic updates among the stores; ``None`` when a
    store writes anything else, or an access names no traced tensor.  A load
    of a value (a tile's index vector) reads no memory."""
    tensors: dict[str, torch.Tensor] = {}
    loaded: set[str] = set()
    stores: list[tuple[int, str, torch.fx.Node]] = []
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            write = node.target is language_store or (
                include_atomics and node.target in ATOMIC_OPS
            )
            if node.target is not language_load and not write:
                continue
            tensor = node.args[0]
            if not isinstance(tensor, torch.fx.Node):
                return None
            if tensor.target is not _tracing_ops._host_tensor:
                if write:
                    return None
                continue
            name, fake = tensor.args[0], tensor.meta.get("val")
            if not isinstance(name, str) or not isinstance(fake, torch.Tensor):
                return None
            tensors[name] = fake
            if node.target is language_load:
                loaded.add(name)
            else:
                stores.append((info.graph_id, name, node))
    return HostTensorAccesses(tensors, frozenset(loaded), tuple(stores))


def addresses_are_traced(env: CompileEnvironment, device_ir: DeviceIR) -> bool:
    """Whether every launch has all tensors that the kernel loads or stores at the
    addresses, modulo a packet, that the trace has them at (``traced_base_test``), asked
    with the host function current.

    Where a tensor starts that the wrapper places, ``buf.as_strided(size, stride, 5)`` or
    ``a.as_strided_(size, stride, a.storage_offset() // 4)``, the trace may not know
    (KNOWN_GAPS.md, cute-packet-base-proof-places-views-on-the-stand-in and
    cute-packet-base-proof-reads-a-wrapper-offset-at-the-trace), and an unversioned AOT
    bundle launches the code for inputs at any address.  Seeds that rest on this set
    ``ConfigSpec.seeds_rest_on_addresses``: a cache of such bundles that takes the binding
    later has the seeds ranked again."""
    from ...promote_output_axis import traced_base_test

    accesses = host_tensor_accesses(device_ir)
    return (
        accesses is not None
        and not env.config_spec.unversioned_aot_code
        and all(map(traced_base_test(env), accesses.tensors.values()))
    )


def proven_apart(
    env: CompileEnvironment, device_ir: DeviceIR, tensors: dict[str, torch.Tensor]
) -> set[frozenset[str]] | None:
    """The pairs of ``tensors`` the kernel's storage rule proves apart, as
    the lowering applies it (``DeviceFunction.proven_disjoint_tensor_pairs``):
    with the facts of this binding's arguments, which its cache key holds.

    Seeds are planted with no host function current; the rule reads the
    tensors' origins from the device IR's.  ``None`` without one.
    """
    host = device_ir.host_function
    if host is None:
        return None
    with host:
        return tensor_pairs_with_proven_disjoint_storage(
            env, tensors, allow_unbound=True
        )


# What host code calls to read where a tensor starts, or to move one in place.
_PLACING_CALLS = frozenset(
    {"storage_offset", "sym_storage_offset", "data_ptr", "as_strided_", "set_"}
)


def host_calls(device_ir: DeviceIR, names: frozenset[str]) -> bool:
    """Whether the host code has a function or an attribute of one of these names, also
    under a name of its own (``from torch import as_strided as place``)."""
    from ....type_info import CallableType

    host = device_ir.host_function
    return host is None or any(
        (isinstance(node, ast.Attribute) and node.attr in names)
        or (
            isinstance(node, ExtendedAST)
            and isinstance(node._type_info, CallableType)
            # (``as_strided.default`` is an overload)
            and getattr(node._type_info.value, "__name__", "").split(".")[0] in names
        )
        for statement in host.body
        for node in ast.walk(statement)
    )


def tensors_lie_as_traced(
    env: CompileEnvironment, device_ir: DeviceIR, accesses: HostTensorAccesses
) -> bool:
    """Whether every call has the tensors of ``accesses`` where the trace has them.  The
    host code can place one by a number that is 0 in the trace alone, and a packet proven
    aligned is then off its boundary (``KNOWN_GAPS.md``,
    cute-packet-base-proof-reads-a-wrapper-offset-at-the-trace)::

        rows = x.clone().as_strided(size, stride, x.storage_offset())

    So it reads no such number (``_PLACING_CALLS``).  A function that the trace cannot
    look into can: beside one, each tensor is an argument or a whole allocation.
    """
    host = device_ir.host_function
    if host is None or host_calls(device_ir, _PLACING_CALLS):
        return False
    if not env.host_calls_opaque_code:
        return True
    with host:
        return all(
            env.tensor_input_source(tensor) is not None
            or (
                not tensor._is_view()
                and env.tensor_storage_provenance(tensor)
                == ((tensor.untyped_storage(), True),)
            )
            for tensor in accesses.tensors.values()
        )


def stores_where_loaded(device_ir: DeviceIR) -> set[torch.fx.Node]:
    """The stores whose index comes from a load, so that nothing says where in its tensor
    they go: ``out[ids[tile_s, tile_r]]``, also where the index is loaded ahead of their
    loop, or computed from a value that a loop carries or returns (a sum of loaded rows).
    A subscript of a tile's own index (``tile_s.index[:, None]``) is a load in the graph
    alone, and a size is no value of its tensor."""
    from ....device_ir import control_flow_child_graph_ids
    from ....device_ir_analysis import enclosing_graph_fixed_value

    def is_loaded(place: torch.fx.Node) -> bool:
        seen: set[torch.fx.Node] = set()
        pending = [place]
        while pending:
            node = enclosing_graph_fixed_value(device_ir.graphs, pending.pop())
            if node in seen or not isinstance(node.meta.get("val"), torch.Tensor):
                continue
            seen.add(node)
            if node.target is language_load and not is_tile_index_load(node):
                return True
            if node.op == "placeholder":
                # (one that its loop binds again)
                return True
            if any(map(control_flow_child_graph_ids, node.all_input_nodes)):
                return True
            pending.extend(node.all_input_nodes)
        return False

    return {
        node
        for info in device_ir.graphs
        for node in info.graph.nodes
        if node.target is language_store
        and any(
            isinstance(at, torch.fx.Node) and is_loaded(at)
            for at in cast("list[object]", node.args[1])
        )
    }


def accessed_place(node: torch.fx.Node) -> tuple[torch.Tensor, list[object]]:
    """The tensor of a load, a store or an atomic update, and its index with the traced
    value of each node, those of a slice's bounds too."""
    tensor, index = torch.fx.map_arg(node.args[:2], lambda arg: arg.meta["val"])
    return cast("torch.Tensor", tensor), cast("list[object]", index)


def row_dims(node: torch.fx.Node, symbol: sympy.Expr, size: int) -> list[int]:
    """The dims of its tensor that an access covers over the whole row: by a slice of the
    row's length, or by an index along the row (``hl.arange(0, n)``)."""
    tensor, index = accessed_place(node)
    return [
        dim
        for dim, at in dim_subscripts(tensor.ndim, index)
        if (
            is_block_size(compute_slice_size(at, tensor.shape[dim]), symbol, size)
            if isinstance(at, slice)
            else block_dims(at, symbol, size) > 0
        )
    ]


def lanes_may_reorder(env: CompileEnvironment, device_ir: DeviceIR) -> bool:
    """Whether running a thread's lanes one after another may change what
    the kernel leaves in memory: a write (a store or an atomic update) may
    land on an element that another write lands on or that a load reads.
    That is so where a tensor is written and also loaded or written again,
    where a written tensor is not proven apart from another the kernel
    loads or writes (``proven_apart``), where a write is of no host tensor
    or a load reads through a stack tensor's pointers
    (``hl.stacktensor_like``), and where the kernel holds any other call
    kept for its effect (``is_impure_node``: inline asm that is not
    declared pure may write memory, an ``hl.device_print``), whose target
    the graph does not show.  A random draw is no such call: the device
    graph holds it as inline asm that is declared pure.

    A thread that holds several lanes of a tile (single elements of an
    axis, packets side by side, a column of unrolled lanes) runs them one
    after another: a lane's stores come ahead of a later lane's loads
    wherever the lowering does not issue the loads first, and ahead of the
    later lane's other stores, where the program loads its tile before it
    writes it and finishes one write of the tile before it begins the next
    (``KNOWN_GAPS.md``, cute-lane-loop-runs-accesses-lane-by-lane).  The
    seeds that give a thread such lanes around a store ask this of the
    kernel: the fallback tile, the masked rows, the element columns, the
    layout changes read through a shared-memory image, the rows of atomics."""
    # The heuristics are imported while ``device_ir`` still is.
    from ....device_ir import control_flow_child_graph_ids

    tensors: dict[str, torch.Tensor] = {}
    loaded: set[str] = set()
    written: list[str] = []
    for graph_info in device_ir.graphs:
        for node in graph_info.graph.nodes:
            if node.op != "call_function":
                continue
            write = node.target is language_store or node.target in ATOMIC_OPS
            if not write and node.target is not language_load:
                if is_impure_node(node) and not control_flow_child_graph_ids(node):
                    return True
                continue
            tensor = node.args[0] if node.args else None
            if not isinstance(tensor, torch.fx.Node):
                # A stack tensor (its example and its pointers): the
                # memory behind the pointers is no tensor of the kernel.
                return True
            if tensor.target is not _tracing_ops._host_tensor:
                if write:
                    return True
                # A load of a value (a tile's index vector) reads no memory.
                continue
            name, fake = tensor.args[0], tensor.meta.get("val")
            if not isinstance(name, str) or not isinstance(fake, torch.Tensor):
                return True
            tensors[name] = fake
            if write:
                written.append(name)
            else:
                loaded.add(name)
    if not written:
        return False
    apart = proven_apart(env, device_ir, tensors)
    return apart is None or not all(
        frozenset(pair) in apart
        for pair in itertools.chain(
            itertools.product(loaded, written), itertools.combinations(written, 2)
        )
    )
