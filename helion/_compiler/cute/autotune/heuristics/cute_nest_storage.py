"""What the device IR shows of a kernel's memory accesses and of the values
its loops reduce: the facts the seed gates of the row-loop heuristics share
(``CuteLaneCarryRowHeuristic``, ``CuteResidentReductionHeuristic``).

A gate keeps a family from planting seeds on a kernel its lowering declines
at every config; the lowering still proves each config it is given.
``lanes_may_reorder`` is the gate of the seeds that give a thread several
lanes around a store, whose order the lowering does not always prove.
"""

from __future__ import annotations

import dataclasses
import itertools
from typing import TYPE_CHECKING

import torch

from .....language import _tracing_ops
from .....language.atomic_ops import atomic_add as language_atomic_add
from .....language.memory_ops import load as language_load
from .....language.memory_ops import store as language_store
from ....fx_side_effects import is_impure_node
from ....runtime_tensor_guards import tensor_pairs_with_proven_disjoint_storage

if TYPE_CHECKING:
    import sympy

    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


def block_dims(value: object, symbol: sympy.Expr, size: int | None) -> int:
    """The dims of a tensor value that are a block's: of its size symbol
    or, for a dim traced at its static length, of that ``size``."""
    if not isinstance(value, torch.Tensor):
        return 0
    return sum(
        dim._sympy_() == symbol if isinstance(dim, torch.SymInt) else dim == size
        for dim in value.shape
    )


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
    device_ir: DeviceIR, *, include_atomic_add: bool = False
) -> HostTensorAccesses | None:
    """The loads and stores of ``device_ir``'s graphs by host tensor;
    ``None`` when a store writes anything else, or an access names no
    traced tensor.  A load of a value (a tile's index vector) reads no
    memory."""
    write_targets: tuple[object, ...] = (
        (language_store, language_atomic_add)
        if include_atomic_add
        else (language_store,)
    )
    tensors: dict[str, torch.Tensor] = {}
    loaded: set[str] = set()
    stores: list[tuple[int, str, torch.fx.Node]] = []
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            if node.target is not language_load and node.target not in write_targets:
                continue
            tensor = node.args[0]
            if not isinstance(tensor, torch.fx.Node):
                return None
            if tensor.target is not _tracing_ops._host_tensor:
                if node.target in write_targets:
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
    layout changes read through a shared-memory image."""
    # The heuristics are imported while ``device_ir`` still is.
    from ....device_ir import control_flow_child_graph_ids

    tensors: dict[str, torch.Tensor] = {}
    loaded: set[str] = set()
    written: list[str] = []
    for graph_info in device_ir.graphs:
        for node in graph_info.graph.nodes:
            if node.op != "call_function":
                continue
            write = node.target is language_store or (
                getattr(node.target, "__module__", "") == "helion.language.atomic_ops"
            )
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
