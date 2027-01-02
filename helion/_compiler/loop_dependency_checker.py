from __future__ import annotations

import ast
import copy
import dataclasses
import functools
from typing import TYPE_CHECKING
from typing import Literal
from typing import NamedTuple
from typing import cast

import sympy
import torch
from torch.fx import Node
from torch.fx import map_arg
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.utils._pytree import tree_leaves
from torch.utils._sympy.functions import FloorDiv

from .fx_side_effects import is_impure_node
from .tile_dependency import Unsupported
from .tile_dependency import _holds
from .tile_dependency import coordinate_axis_symbol
from .tile_dependency import index_ranges
from .tile_dependency import kernel_evaluator
from .tile_dependency import loop_carried
from .utils import dim_subscripts

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence
    from collections.abc import Set as AbstractSet

    from torch.fx.node import Argument

    from .backend import Backend
    from .device_ir import DeviceIR
    from .device_ir import GraphInfo
    from .host_function import HostFunction
    from .inductor_lowering import CodegenState
    from .tile_dependency import CoordinateDomain
    from .tile_dependency import Range
    from .tile_dependency import _Evaluator


# fx node meta key marking an access (a load, a store, an atomic, or an
# ``hl.inline_triton`` or ``hl.triton_kernel`` snippet) that must be preceded
# by a CTA barrier.
INTRA_LOOP_RAW_BARRIER_META = "_needs_debug_barrier_before"
# The tensors whose pending writes that barrier flushes (None for a write
# through device pointers, which may reach any memory).
INTRA_LOOP_RAW_BARRIER_FLUSHES_META = "_debug_barrier_before_flushes"
# The tensors whose pending reads that barrier completes, of those a write of
# the kernel may reach (None for a read through device pointers).
INTRA_LOOP_RAW_BARRIER_COMPLETES_META = "_debug_barrier_before_completes"
# fx node meta key on a load that may read what an access before it in the same
# iteration wrote, in a branch or a loop where no barrier can stand (``_meets``):
# its own thread still has to load behind that write.
INTRA_LOOP_UNFENCED_META = "_reads_a_write_without_a_barrier"
# fx node meta key on a store an earlier iteration's copy of which it may
# overwrite with no barrier between (``_meets``): through TMA it drains first,
# and in a warp-specialized loop it stores through pointers instead.
RESTORES_ITSELF_META = "_restores_its_earlier_store"
# The storage of an access through device pointers (a stack tensor): no
# storage id, as ``id`` is never 0.
_THROUGH_POINTERS = 0


def emit_intra_loop_raw_barrier(
    state: CodegenState, accessed: torch.Tensor | None = None, *, full: bool = False
) -> None:
    """The barrier ``mark_intra_loop_raw_barriers`` asks for before the node
    ``state`` lowers: an access of ``accessed`` (a load, a store or an
    atomic), or an ``hl.inline_triton`` or ``hl.triton_kernel`` snippet, that
    may meet another thread's access earlier in its loop body or in an
    earlier iteration of its loop.  ``full`` asks for the barrier that drains
    TMA stores even after reads alone."""
    if state.fx_node is not None and state.fx_node.meta.get(
        INTRA_LOOP_RAW_BARRIER_META
    ):
        from .cross_loop_codegen import _allocation
        from .cross_loop_codegen import _covering

        flushed = state.fx_node.meta[INTRA_LOOP_RAW_BARRIER_FLUSHES_META]
        # After other threads' reads alone, bar.sync completes them; a write
        # among the pending accesses may be a TMA store, which it drains.
        statements = (
            state.device_function.cta_barrier()
            if flushed or full
            else state.device_function.cta_read_barrier()
        )
        ordered = (
            accessed,
            *flushed,
            *state.fx_node.meta[INTRA_LOOP_RAW_BARRIER_COMPLETES_META],
        )
        tensors = [tensor for tensor in ordered if tensor is not None]
        # Its fence orders reads of the access's tensor, of what it flushes
        # and of what it completes alone: a ring partition reading none of
        # that drops the fence (and the loop it would replay for it).  Not
        # after an access through device pointers (None).
        if len(tensors) == len(ordered):
            statements = _covering(
                state.device_function,
                statements,
                frozenset(_allocation(tensor) for tensor in tensors),
            )
        for statement in statements:
            state.add_statement(statement)


# A root shared by every kernel argument: the caller may pass one tensor twice
# or overlapping views, so two arguments are never provably distinct storage.
HOST_ARGUMENT_ROOT = "<argument>"
# With ``distinct_arguments`` each argument gets ``<argument NAME>`` instead.
_ARGUMENT_ROOT_PREFIX = "<argument"
# A value whose storage cannot be traced (e.g. computed from globals only).
HOST_UNKNOWN_ROOT = "<unknown>"

# Calls that return a new tensor sharing storage with nothing else.
_FRESH_TORCH_FUNCTIONS = frozenset(
    {
        "arange",
        "clone",
        "empty",
        "empty_like",
        "empty_strided",
        "eye",
        "full",
        "full_like",
        "linspace",
        "ones",
        "ones_like",
        "rand",
        "rand_like",
        "randint",
        "randint_like",
        "randn",
        "randn_like",
        "randperm",
        "tensor",
        "zeros",
        "zeros_like",
    }
)
_FRESH_TENSOR_METHODS = frozenset(
    {"clone", "new_empty", "new_full", "new_ones", "new_tensor", "new_zeros"}
)


def is_host_argument_root(root: str) -> bool:
    """Whether ``root`` (of ``collect_host_tensor_roots``) is a kernel argument."""
    return root.startswith(_ARGUMENT_ROOT_PREFIX)


def collect_host_tensor_roots(
    body: list[ast.stmt], arg_names: set[str], *, distinct_arguments: bool = False
) -> dict[str, frozenset[str]]:
    """Conservative storage roots of every name the host code binds.

    A root is :data:`HOST_ARGUMENT_ROOT` (``<argument NAME>`` per argument when
    ``distinct_arguments``, for callers that may assume the caller passes
    distinct tensors), an allocation site (a call listed in
    ``_FRESH_TORCH_FUNCTIONS`` / ``_FRESH_TENSOR_METHODS``), or
    :data:`HOST_UNKNOWN_ROOT`.  Any other value is assumed to alias every
    tensor it is computed from: a view, a no-op conversion or an unknown op
    may return its input.  Every binding of a name anywhere in the host code
    (nested ``if`` / ``with`` / ``for`` blocks too) contributes, so the roots
    hold whichever binding runs.  Two host tensors are provably distinct only
    if neither has the unknown root and their roots are disjoint.
    """
    bindings: list[tuple[str, ast.expr]] = []

    def bind(target: ast.expr, value: ast.expr) -> None:
        # ``x[i] = v`` copies into x's storage and does not rebind x, but an
        # attribute store may (``x.data = v``), so it counts as a binding.
        if isinstance(target, ast.Name):
            bindings.append((target.id, value))
        elif isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                bind(element, value)
        elif isinstance(target, (ast.Starred, ast.Attribute)):
            bind(target.value, value)

    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                bind(target, node.value)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            if node.value is not None:
                bind(node.target, node.value)
        elif isinstance(node, (ast.For, ast.comprehension)):
            bind(node.target, node.iter)
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            bind(node.optional_vars, node.context_expr)

    roots: dict[str, frozenset[str]] = {
        name: frozenset(
            {f"<argument {name}>" if distinct_arguments else HOST_ARGUMENT_ROOT}
        )
        for name in arg_names
    }
    for name, _value in bindings:
        roots.setdefault(name, frozenset())

    def name_roots(name: ast.Name) -> frozenset[str]:
        # A shape, a size or another scalar cannot share tensor storage, so
        # ``x.view(rows, cols)`` aliases x and not the tensor ``rows`` came from.
        if _holds_no_storage(name):
            return frozenset()
        return roots.get(name.id, frozenset())

    def expr_roots(expr: ast.expr) -> frozenset[str]:
        if isinstance(expr, ast.Call) and _is_fresh_allocation(expr):
            return frozenset({f"<allocation {expr.lineno}:{expr.col_offset}>"})
        result: frozenset[str] = frozenset()
        for child in ast.iter_child_nodes(expr):
            if isinstance(child, ast.Name):
                result |= name_roots(child)
            elif isinstance(child, ast.expr):
                result |= expr_roots(child)
        return result

    changed = True
    while changed:
        changed = False
        for name, value in bindings:
            value_roots = (
                name_roots(value) if isinstance(value, ast.Name) else expr_roots(value)
            )
            merged = roots[name] | value_roots
            if merged != roots[name]:
                roots[name] = merged
                changed = True
    return {
        name: name_roots or frozenset({HOST_UNKNOWN_ROOT})
        for name, name_roots in roots.items()
    }


def _holds_no_storage(name: ast.Name) -> bool:
    """Whether type propagation proved ``name`` holds no tensor storage."""
    from .ast_extension import ExtendedAST
    from .type_info import CollectionType
    from .type_info import LiteralType
    from .type_info import NumericType
    from .type_info import StringType
    from .type_info import TileIndexType

    def scalar(type_info: object) -> bool:
        if isinstance(type_info, (NumericType, LiteralType, StringType, TileIndexType)):
            return True
        if isinstance(type_info, CollectionType):
            elements = type_info.element_types
            if isinstance(elements, dict):
                return all(scalar(element) for element in elements.values())
            if isinstance(elements, (list, tuple)):
                return all(scalar(element) for element in elements)
        return False

    return isinstance(name, ExtendedAST) and scalar(name._type_info)


def _is_fresh_allocation(call: ast.Call) -> bool:
    func = call.func
    if not isinstance(func, ast.Attribute):
        return False
    if isinstance(func.value, ast.Name) and func.value.id == "torch":
        return func.attr in _FRESH_TORCH_FUNCTIONS
    return func.attr in _FRESH_TENSOR_METHODS


def _storage_id(tensor: torch.Tensor) -> int:
    """The ``id`` of ``tensor``'s untyped storage, where tensor arguments that
    overlap at runtime count as one storage
    (``CompileEnvironment.input_storage_aliases``).  (A test may run a walk
    outside of a compile.)"""
    from .compile_environment import CompileEnvironment

    storage = id(tensor.untyped_storage())
    if CompileEnvironment.has_current():
        return CompileEnvironment.current().input_storage_aliases.get(storage, storage)
    return storage


def _storage_ids(graphs: Sequence[GraphInfo], graph_id: int, obj: object) -> set[int]:
    return set(_storage_tensors(graphs, graph_id, obj))


def _storage_tensors(
    graphs: Sequence[GraphInfo], graph_id: int, obj: object
) -> dict[int, torch.Tensor]:
    """The storages ``obj`` (a node, or nodes) may name, by ``id`` of their
    untyped storage, each with a (fake) tensor viewing it."""
    from .device_ir import NodeArgsGraphInfo

    if isinstance(obj, (list, tuple)):
        result: dict[int, torch.Tensor] = {}
        for item in obj:
            result.update(_storage_tensors(graphs, graph_id, item))
        return result
    if not isinstance(obj, torch.fx.Node):
        return {}
    graph_info = graphs[graph_id]
    value = obj.meta.get("val")
    result = {_storage_id(value): value} if isinstance(value, torch.Tensor) else {}
    if (
        obj.op == "placeholder"
        and obj.graph is graph_info.graph
        and isinstance(graph_info, NodeArgsGraphInfo)
    ):
        result.update(
            _storage_tensors(graphs, graph_id, graph_info.placeholder_to_outer_arg(obj))
        )
    if result:
        return result
    for arg in obj.args:
        result.update(_storage_tensors(graphs, graph_id, arg))
    return result


def memory_write_target(node: Node) -> Argument | None:
    """The target of an ordinary Helion store or atomic operation."""
    from ..language import _MEMORY_OPS
    from ..language.memory_ops import load

    if node.target in _MEMORY_OPS and node.target is not load:
        return node.args[0]
    return None


def reaches_through_pointers(target: object) -> bool:
    """Whether a memory op's ``target`` (its first argument) is a stack
    tensor, ``(tensor_like, dev_ptrs)``: the op reaches whatever memory its
    device pointers name, which no storage of the kernel bounds."""
    return isinstance(target, (list, tuple))


def opaque_access_target(node: Node) -> list[Node] | None:
    """What an op with side effects that is no load, store, atomic or control
    flow may read and write: every input it gets that may name the kernel's
    memory (``hl.inline_triton`` and ``hl.triton_kernel`` may access any
    pointer they are given, as may a distributed copy or barrier), or None
    for any other node.  A value the device code computed names no memory:
    an op given only such values reaches none (``hl.device_print`` of a
    loaded element, a random op, an in-place op on a tile), and is None too.
    ``_phi`` is impure only so that DCE keeps loop carries, and a prefetch
    orders nothing."""
    from ..language import memory_ops
    from ..language._tracing_ops import _for_loop
    from ..language._tracing_ops import _for_loop_step
    from ..language._tracing_ops import _if
    from ..language._tracing_ops import _phi
    from ..language._tracing_ops import _while_loop
    from .host_function import HostFunction

    if (
        node.op != "call_function"
        or not is_impure_node(node)
        or node.target
        in (_phi, memory_ops.prefetch, _for_loop, _for_loop_step, _if, _while_loop)
        or memory_write_target(node) is not None
    ):
        return None
    memory = {
        id(tensor.untyped_storage())
        for tensor in HostFunction.current().tensor_to_origin
    }

    def names_memory(arg: Node) -> bool:
        value = arg.meta.get("val")
        if isinstance(value, torch.Tensor):
            return id(value.untyped_storage()) in memory
        # A scalar is no pointer; anything else (a stack tensor) may be one.
        return not isinstance(
            value, (torch.SymInt, torch.SymFloat, torch.SymBool, int, float, bool)
        )

    inputs = [arg for arg in node.all_input_nodes if names_memory(arg)]
    return inputs or None


class MemoryEffect(NamedTuple):
    """One access of an op (``memory_effects``): the argument it reaches memory
    through (``target``: a tensor's node, else device pointers, which may name
    any storage: a stack tensor's ``(tensor_like, dev_ptrs)`` or an opaque op's
    input of no tensor, ``target_tensor`` None); whether it reads, writes, or
    is an atomic, which reads and then writes; and how it reaches its elements
    (``reach``): those the op's own subscript indexes (``"indexed"``; a packed
    load's flat offsets), the one element of a rank-zero tensor the subscript
    loads as a coordinate (``"coordinate"``), or any, through the pointer an
    opaque op is given (``"opaque"``)."""

    target: Argument
    kind: Literal["read", "write", "atomic"]
    reach: Literal["indexed", "coordinate", "opaque"] = "indexed"


def memory_effects(node: Node) -> list[MemoryEffect]:
    """What ``node`` does to memory, the one classification every analysis of
    the device IR takes its accesses from: a load or packed load
    (``flat_offset_loads``) reads its tensor, a store writes it, an atomic
    updates it, each first, then reads every rank-zero host tensor its
    subscript takes as a coordinate (which the generated code loads); an
    opaque op (``opaque_access_target``) reads, then writes, every input it is
    given; nothing for any other node."""
    from ..language import memory_ops
    from .host_function import HostFunction

    if node.op != "call_function":
        return []
    if node.target in flat_offset_loads():
        return [MemoryEffect(node.args[0], "read")]
    if node.target is memory_ops.load:
        effects = [MemoryEffect(node.args[0], "read")]
    elif (target := memory_write_target(node)) is not None:
        kind = "write" if node.target is memory_ops.store else "atomic"
        effects = [MemoryEffect(target, kind)]
    else:
        inputs = opaque_access_target(node) or []
        return [
            MemoryEffect(arg, kind, "opaque")
            for kind in ("read", "write")
            for arg in inputs
        ]
    index = node.args[1]
    for entry in index if isinstance(index, (list, tuple)) else ():
        value = entry.meta.get("val") if isinstance(entry, Node) else None
        if (
            isinstance(value, torch.Tensor)
            and value.ndim == 0
            # Outside a compile (a seed heuristic's walk), any may be one.
            and (
                not HostFunction.has_current()
                or value in HostFunction.current().tensor_to_origin
            )
        ):
            effects.append(MemoryEffect(entry, "read", "coordinate"))
    return effects


def target_tensor(target: object) -> torch.Tensor | None:
    """The (fake) tensor a ``MemoryEffect``'s target names, None for device
    pointers."""
    value = target.meta.get("val") if isinstance(target, Node) else None
    return value if isinstance(value, torch.Tensor) else None


def graph_memory_access_storage_ids(
    graphs: list[GraphInfo], graph_id: int
) -> tuple[set[int], set[int]]:
    """Return storage identities read and written by a graph and its subgraphs
    (``graph_accesses``: an atomic both reads and writes its target)."""
    accesses = graph_accesses(graphs, graph_id).accesses
    reads = {a.storage for a in accesses if a.kind != "write"}
    writes = {a.storage for a in accesses if a.kind != "read"}
    return reads - {_THROUGH_POINTERS}, writes - {_THROUGH_POINTERS}


def launch_storage_ids(tensor: torch.Tensor) -> set[int]:
    """The storages (by ``_storage_id``) that ``tensor`` can have at a launch: one that
    the host code picks at run time stands for each one that it may pick
    (``CompileEnvironment.tensor_storage_alternatives``)."""
    from .compile_environment import CompileEnvironment

    env = CompileEnvironment.current()
    return {
        env.input_storage_aliases.get(id(storage), id(storage))
        for storage in env.tensor_storage_alternatives(tensor)
    }


def written_storage_ids(ir: DeviceIR) -> set[int]:
    """The storages (by ``_storage_id``) that the device code may write in any
    config, as far as its accesses tell (``launch_storage_ids``). What a device
    pointer leads to is not known: a store to a stack tensor names the pointers and
    the tensor that they are like, and writes neither."""
    from .device_ir import codegen_node_order

    # Expand each written tensor before merging by storage. A selected view
    # can share the traced storage of a later read of its base, but only
    # the view can reach the other owners at launch.
    stored = {
        tensor
        for graph_id, node in codegen_node_order(
            ir.graphs, ir.root_ids, repeat_conditions=False, unreached=False
        )
        for effect in memory_effects(node)
        if effect.kind != "read" and target_tensor(effect.target) is not None
        for tensor in _storage_tensors(ir.graphs, graph_id, effect.target).values()
    }
    return {storage for tensor in stored for storage in launch_storage_ids(tensor)}


def reaches_past_arguments(ir: DeviceIR) -> bool:
    """Whether a launch of the device code may wait for another rank's
    (``hl.remote_barrier``, ``hl.make_async_remote_copy``) or write memory that no
    argument holds, which device pointers lead to: those of a stack tensor, or the
    operands of inline assembly with an effect (``st.global.u32 [$1], 0;``)."""
    from ..language.distributed_ops import make_async_remote_copy
    from ..language.distributed_ops import remote_barrier
    from ..language.inline_asm_ops import inline_asm_elementwise

    return any(
        node.target is not inline_asm_elementwise or is_impure_node(node)
        for info in ir.graphs
        for target in (remote_barrier, make_async_remote_copy, inline_asm_elementwise)
        for node in info.graph.find_nodes(op="call_function", target=target, sort=False)
    ) or any(
        _THROUGH_POINTERS in graph_accesses(ir.graphs, root_id).writes().storages()
        for root_id in ir.root_ids
    )


def steered_by_floats(ir: DeviceIR, fixed: AbstractSet[int]) -> bool:
    """Whether the device code may do more than compute other values if the floats of its
    inputs change: reach another address, ``table[(x[i] * 8).long()]``, or run another
    number of steps.

    It does not if each bool and integer that it computes from floats ends in a store,
    ``out[i] = x[i] > 0``, and each one that it reads is in ``fixed``: the storages (by
    ``_storage_id``) of the integer arguments that nothing writes.  An opaque op and a
    write through a device pointer are taken to depend on a float.  (What it reads through
    one is the caller's own memory, which a run on other inputs leaves as it is.)"""
    from ..language import memory_ops
    from .device_ir import ReductionLoopGraphInfo

    def holds_float(node: Node) -> bool:
        leaves = tree_leaves(node.meta.get("val"))
        return any(
            isinstance(v, torch.Tensor) and v.is_floating_point() for v in leaves
        )

    for info in ir.graphs:
        if isinstance(info, ReductionLoopGraphInfo):
            continue  # (The graph around it holds its nodes, too.)
        # The bools and integers that depend on a float.
        decided: set[Node] = set()
        for node in info.graph.nodes:
            effects = memory_effects(node)
            for effect in effects:
                tensor = target_tensor(effect.target)
                if effect.reach == "opaque" or (
                    effect.kind != "write"
                    and tensor is not None
                    and not tensor.is_floating_point()
                    and not _storage_ids(ir.graphs, info.graph_id, effect.target)
                    <= fixed
                ):
                    return True
            value = node.meta.get("val")
            steering: list[Node] = []
            map_arg(
                # (all but the value)
                (node.args[:2], node.args[3:])
                if node.target is memory_ops.store
                else node.args,
                steering.append,
            )
            if not decided.isdisjoint(steering) and (
                effects or not isinstance(value, torch.Tensor)
            ):
                return True
            if (
                isinstance(value, torch.Tensor)
                and not value.is_floating_point()
                and any(holds_float(n) or n in decided for n in steering)
            ):
                decided.add(node)
    return reaches_past_arguments(ir)


def implicit_index_reads(node: Node, host: HostFunction) -> Iterator[torch.Tensor]:
    """Rank-zero host tensors an indexed memory operation loads as coordinates
    (``memory_effects``' coordinate reads; ``host`` is the current one)."""
    for effect in memory_effects(node):
        if effect.reach == "coordinate":
            # pyrefly: ignore [missing-attribute]
            yield effect.target.meta["val"]


def pin_range_num_stages_for_host_aliases(ir: DeviceIR) -> None:
    """Apply triton#8259 to the storage actually read and written by a loop.

    The AST pin recognizes the original host names. The device graph also
    sees a host tensor accessed by a local name, normalized keyword calls
    and the overlap partition in the binding's cache key.
    """
    from .compile_environment import CompileEnvironment
    from .device_ir import ForLoopGraphInfo

    env = CompileEnvironment.current()
    specs = env.config_spec.range_num_stages
    if not specs:
        return
    from .host_function import HostFunction

    inputs = {_storage_id(tensor) for tensor in env.input_sources}
    host = HostFunction.current()

    def input_roots(value: torch.Tensor) -> set[int]:
        provenance = env.tensor_storage_provenance(value)
        if provenance is None:
            return inputs if value in host.tensor_to_origin else set()
        root_ids = (id(storage) for storage, _fresh in provenance)
        return {env.input_storage_aliases.get(key, key) for key in root_ids} & inputs

    regions = list(zip(ir.root_ids, ir.grid_block_ids, strict=True))
    regions.extend(
        (info.graph_id, info.block_ids)
        for info in ir.graphs
        if isinstance(info, ForLoopGraphInfo)
    )
    for graph_id, blocks in regions:
        resolves_alias = bool(host.stable_alias_loop_blocks.intersection(blocks))
        tensors: dict[int, torch.Tensor] = {}
        accesses = graph_accesses(ir.graphs, graph_id, tensors=tensors).accesses
        roots = {key: input_roots(value) for key, value in tensors.items()}
        reads: set[int] = set()
        writes: set[int] = set()
        for access in accesses:
            ids = roots.get(access.storage, ())
            if access.kind != "write":
                reads.update(ids)
            if access.kind != "read":
                writes.update(ids)
        # Distinct storage wrappers can overlap external bytes without
        # participating in the eager specialization's storage partition.
        # Apply that conservative pin only to a loop containing a rewritten
        # access. A normalized same-input write matters in every sibling.
        if reads & writes or (resolves_alias and reads and writes):
            for spec in specs:
                if not spec.pinned and set(blocks).intersection(spec.block_ids):
                    # This slot was present in configs saved before the AST
                    # pin kept a slot for every loop, even unsafe ones.
                    spec.present_in_legacy_configs = True
                    spec.pinned = True


def _child_graph_ids(graphs: Sequence[GraphInfo], node: Node) -> list[int] | None:
    """The graphs a control-flow node runs (a loop's body, an ``if``'s branches,
    a while loop's condition and body), or None for any other node."""
    from ..language._tracing_ops import _for_loop
    from ..language._tracing_ops import _for_loop_step
    from ..language._tracing_ops import _if
    from ..language._tracing_ops import _while_loop
    from .device_ir import IfGraphInfo
    from .device_ir import WhileLoopGraphInfo

    if node.target in (_for_loop, _for_loop_step):
        assert isinstance(node.args[0], int)
        return [node.args[0]]
    if node.target is _if:
        assert isinstance(node.args[1], int)
        if_info = graphs[node.args[1]]
        assert isinstance(if_info, IfGraphInfo)
        return [node.args[1]] + (
            [] if if_info.else_branch is None else [if_info.else_branch]
        )
    if node.target is _while_loop:
        assert isinstance(node.args[1], int)
        body_info = graphs[node.args[1]]
        assert isinstance(body_info, WhileLoopGraphInfo)
        return [body_info.cond_graph_id, node.args[1]]
    return None


def _non_overlapping(target: object) -> bool:
    """Whether the tensor ``target`` names maps distinct elements to distinct
    addresses in every call (``layout_is_non_overlapping``)."""
    from .compile_environment import CompileEnvironment

    value = target.meta.get("val") if isinstance(target, Node) else None
    return (
        isinstance(value, torch.Tensor)
        and CompileEnvironment.has_current()
        and CompileEnvironment.current().layout_is_non_overlapping(value)
    )


def _same_index(first: object, second: object, depth: int = 0) -> bool:
    """Whether two expressions of FX nodes and constants (subscripts, an
    op's arguments) give the same values lane for lane: the same node, or (up
    to ``depth`` ops deep) the same pure op of the same arguments (a memory op
    only as the same node: another may read another value)."""
    if first is second:
        return True
    if isinstance(first, (list, tuple)) and isinstance(second, (list, tuple)):
        return (
            type(first) is type(second)
            and len(first) == len(second)
            and all(
                _same_index(a, b, depth) for a, b in zip(first, second, strict=True)
            )
        )
    if not isinstance(first, Node) or not isinstance(second, Node):
        if isinstance(first, Node) or isinstance(second, Node):
            return False
        try:
            return type(first) is type(second) and bool(first == second)
        except Exception:
            return False
    return (
        depth > 0
        and first.op == second.op == "call_function"
        and first.target is second.target
        and first.graph is second.graph
        and not memory_effects(first)
        and not is_impure_node(first)
        and first.kwargs.keys() == second.kwargs.keys()
        and _same_index(list(first.args), list(second.args), depth - 1)
        and all(
            _same_index(first.kwargs[k], second.kwargs[k], depth - 1)
            for k in first.kwargs
        )
    )


def _keeps_positions(node: Node, shape: torch.Size) -> bool:
    """Whether ``node`` computes each element of its result from the same
    position of its operands, as a pointwise op whose result has the loaded
    ``shape`` does; a transpose or a reduction moves values between
    positions."""
    value = node.meta.get("val")
    return (
        isinstance(node.target, torch._ops.OpOverload)
        and torch.Tag.pointwise in node.target.tags
        and isinstance(value, torch.Tensor)
        and len(value.shape) == len(shape)
        and all(
            statically_known_true(size == other)
            for size, other in zip(value.shape, shape, strict=True)
        )
    )


def _ancestors(roots: Argument) -> set[Node]:
    """The FX nodes in ``roots``, and the nodes of their graph they are
    computed from."""
    stack: list[Node] = []
    map_arg(roots, stack.append)
    seen: set[Node] = set()
    while stack:
        node = stack.pop()
        if node not in seen:
            seen.add(node)
            stack.extend(node.all_input_nodes)
    return seen


@functools.cache
def _self_commuting_atomics() -> frozenset[object]:
    """The atomics two of which give the same result in either order."""
    from ..language import atomic_ops

    return frozenset(
        {
            atomic_ops.atomic_add,
            atomic_ops.atomic_and,
            atomic_ops.atomic_max,
            atomic_ops.atomic_min,
            atomic_ops.atomic_or,
            atomic_ops.atomic_xor,
        }
    )


@functools.cache
def flat_offset_loads() -> frozenset[object]:
    """The loads of the tensor they are passed at flat offsets (the packed
    quantized loads): a read of anywhere in the tensor, not of an indexed
    tile, which memory ops of the indexing config do not cover."""
    from ..language import quantized_ops

    return frozenset(
        {
            quantized_ops.load_bfloat16_x16_to_float16,
            quantized_ops.load_float4_e2m1fn_x16_to_float16,
        }
    )


def mark_intra_loop_raw_barriers(
    graphs: list[GraphInfo],
    root_graph_ids: list[int],
    backend: Backend,
    *,
    divergent_loops: Collection[Node] = (),
) -> None:
    """Mark the CTA barriers ``backend`` places: before each loop whose
    accesses meet those its earlier sibling loops issued since the last such
    barrier (``ForLoopGraphInfo.needs_barrier_before``, where
    ``Backend.supports_inter_loop_barriers``), then before each access that
    may meet another thread's earlier access of the same element with no
    barrier in between (``emit_intra_loop_raw_barrier``, where
    ``supports_intra_loop_barriers``).

    Two accesses meet when one is a write and they may touch the same
    element (``_meets``): a read after a write, and with
    ``intra_loop_barriers_order_reads`` a write after a read or a write.  Two
    atomics of one op that commutes with itself do not meet.  A snippet
    (``hl.inline_triton``, ``hl.triton_kernel``) reads and writes every
    tensor it is given, a packed quantized load reads anywhere in its tensor
    (taking the barrier only with ``intra_loop_barriers_order_flat_loads``),
    and an access through device pointers may reach any storage.  A loop body
    starts with its own accesses pending, as an earlier iteration leaves them
    (with ``intra_loop_barriers_carry_iterations``, or where the loop reaches
    through device pointers).  A hazard inside an ``hl.if`` or while body where
    no barrier can go stays pending for the next uniform access (a CuTe branch
    may diverge, and a barrier there deadlocks), and a load that so follows a
    write of its own iteration is marked (``INTRA_LOOP_UNFENCED_META``).  So does
    one inside one of the ``divergent_loops``, if the subscripts of the two
    accesses tell whether they meet, which the backend's own pass compares.  Any
    other there is refused."""
    from ..language._tracing_ops import _for_loop
    from ..language._tracing_ops import _for_loop_step
    from .device_ir import ForLoopGraphInfo

    intra = backend.supports_intra_loop_barriers(in_divergent_control_flow=False)
    if not (intra or backend.supports_inter_loop_barriers):
        return
    proofs = _Proofs(graphs)
    reads = backend.intra_loop_barriers_order_reads
    if backend.supports_inter_loop_barriers:
        for info in graphs:
            # The accesses the sibling loops since the last barrier issued, in
            # any of their iterations.
            pending = _Pending()
            for node in info.graph.nodes:
                if node.op != "call_function" or node.target not in (
                    _for_loop,
                    _for_loop_step,
                ):
                    continue
                loop_id = node.args[0]
                assert isinstance(loop_id, int)
                loop = graphs[loop_id]
                assert isinstance(loop, ForLoopGraphInfo)
                accesses = graph_accesses(graphs, loop_id)
                loop.needs_barrier_before = pending.conflicts(
                    accesses, reads=reads, proofs=proofs
                )
                if loop.needs_barrier_before:
                    pending.clear()
                pending.update(
                    (accesses if reads else accesses.writes()).carried(
                        tuple(loop.block_ids), finished=True
                    )
                )
    if not intra:
        return
    marker = _IntraLoopRawBarrierMarker(
        graphs,
        proofs,
        backend,
        mark_in_divergent_control_flow=backend.supports_intra_loop_barriers(
            in_divergent_control_flow=True
        ),
        divergent_loops=divergent_loops,
    )
    for graph_id in root_graph_ids:
        marker.written |= (
            graph_accesses(graphs, graph_id, atomics=marker.atomics).writes().storages()
        )
    for graph_id in root_graph_ids:
        marker.run_graph(graph_id, _Pending())


def intra_loop_raw_reread_block_ids(
    graphs: list[GraphInfo],
    root_graph_ids: list[int],
    grid_block_ids: list[list[int]],
    backend: Backend,
) -> set[int]:
    """Block ids of the device loops whose region would take an intra-loop
    barrier (``mark_intra_loop_raw_barriers`` for ``backend``, walked from an
    empty pending set over each loop's region, grid loops included).

    Such a loop cannot be warp-specialized: Triton's warp specialization
    distributes the body over partitions by data flow, and the CTA barrier
    Helion emits between the two accesses is split per partition."""
    result: set[int] = set()
    proofs = _Proofs(graphs)
    for graph_id, block_ids, loop in _loops(graphs, root_graph_ids, grid_block_ids):
        marker = _IntraLoopRawBarrierMarker(graphs, proofs, backend, mark=False)
        start = _Pending()
        if loop:
            start = marker._iteration_start(
                start, [graph_id], tuple(block_ids), divergent=False
            )
        marker.run_graph(graph_id, start)
        if marker.barriered:
            result.update(block_ids)
    return result


def _loops(
    graphs: Sequence[GraphInfo],
    root_graph_ids: Sequence[int],
    grid_block_ids: Sequence[Sequence[int]],
) -> list[tuple[int, Sequence[int], bool]]:
    """The graph and the block ids of each loop, and whether it is a loop of the
    device: first the grid loops of the roots."""
    from .device_ir import ForLoopGraphInfo

    return [
        *(
            (graph_id, block_ids, False)
            for graph_id, block_ids in zip(root_graph_ids, grid_block_ids, strict=True)
        ),
        *(
            (info.graph_id, info.block_ids, True)
            for info in graphs
            if isinstance(info, ForLoopGraphInfo)
        ),
    ]


def tile_dependent_block_ids(
    graphs: Sequence[GraphInfo],
    root_graph_ids: Sequence[int],
    grid_block_ids: Sequence[Sequence[int]],
) -> set[int]:
    """Block ids of the loops, grid loops included, whose result may depend on which
    of their elements share a tile: one may write what another reaches, as in

        x[i, j] = hl.load(x, [rows[i, j], cols[i, j]])
        x[i, 0] = x[i, 0] + 1

    but not in ``x[i, j] = x[i, j] * 2``.  Two elements that one op stores to one
    place count in a loop of the device, whose last tile wins.  Tiles of the grid
    run in any order."""
    result: set[int] = set()
    proofs = _Proofs(graphs)
    for graph_id, block_ids, in_order in _loops(graphs, root_graph_ids, grid_block_ids):
        issued = graph_accesses(graphs, graph_id)
        # Those of any tile of the loop, for each of its own.
        others = issued.carried(tuple(block_ids), finished=True)
        if any(
            (in_order or (other.node, other.kind) != (access.node, access.kind))
            and not _own_elements(other, access, block_ids, in_order=in_order)
            and _meets(other, access, reads=True, proofs=proofs)
            for other in others.accesses
            for access in issued.accesses
        ):
            result.update(block_ids)
    return result


class _Access(NamedTuple):
    """An access the walk tracks: its op (``node``), whether it reads,
    writes or is an atomic, the storage it may reach (``_THROUGH_POINTERS``
    for any), the block ids of the loop that issued it in an earlier
    iteration, or that has finished since (``finished``; empty for the
    current iteration or a while loop), and whether such an iteration or
    loop issued it (``stale``): the indices of the loops that run within
    that loop (``_Proofs.varying``; of any loop, for none), also those of a
    later loop over the same block ids, may have held other values then,
    while those of the loops around it hold the same ones."""

    node: Node
    kind: str
    storage: int
    loop: tuple[int, ...] = ()
    stale: bool = False
    finished: bool = False
    # How it reaches its elements (``MemoryEffect.reach``): only the op's own
    # subscript (``"indexed"``) places them for ``_apart``.
    reach: str = "indexed"


class _Pending:
    """The accesses issued since the last barrier, in the order the walk
    issued them: a set's order would follow the nodes' and storages'
    addresses, which vary from run to run, and a short-circuiting
    ``conflicts`` would then query (``_apart``) a run-dependent subset of
    the pairs, whose queries may specialize symbols."""

    __slots__ = ("accesses",)

    def __init__(self, accesses: Iterable[_Access] = ()) -> None:
        self.accesses: dict[_Access, None] = dict.fromkeys(accesses)

    def copy(self) -> _Pending:
        return _Pending(self.accesses)

    def update(self, other: _Pending) -> None:
        self.accesses.update(other.accesses)

    def clear(self) -> None:
        self.accesses.clear()

    def add(
        self, node: Node, kind: str, storages: Iterable[int], reach: str = "indexed"
    ) -> None:
        self.accesses.update(
            dict.fromkeys(
                _Access(node, kind, storage, reach=reach) for storage in storages
            )
        )

    def without(self, other: _Pending) -> _Pending:
        """These accesses but ``other``'s."""
        return _Pending(a for a in self.accesses if a not in other.accesses)

    def storages(self) -> set[int]:
        return {access.storage for access in self.accesses}

    def storage_order(self) -> list[int]:
        """``storages`` in the order of the accesses."""
        return list(dict.fromkeys(access.storage for access in self.accesses))

    def writes(self) -> _Pending:
        """These accesses but the plain reads, for a walk that orders no
        write after a read."""
        return _Pending(a for a in self.accesses if a.kind != "read")

    def carried(self, loop: tuple[int, ...], *, finished: bool = False) -> _Pending:
        """These accesses, issued since a loop's iteration began, as
        issued elsewhere (``_Access.stale``): by an earlier iteration of the
        loop over the block ids ``loop`` (none for a while loop), or, with
        ``finished``, by that loop, which has finished."""
        return _Pending(
            a._replace(loop=loop, stale=True, finished=finished) for a in self.accesses
        )

    def conflicts(
        self,
        accesses: _Pending,
        *,
        reads: bool,
        proofs: _Proofs,
        unknown: bool = False,
    ) -> bool:
        """Whether one of ``accesses`` meets one of these pending ones, with
        ``unknown`` one whose subscript does not tell so (``_subscripts_tell``)."""
        return any(
            _meets(earlier, later, reads=reads, proofs=proofs)
            for later in accesses.accesses
            for earlier in self.accesses
            if not unknown or not _subscripts_tell(earlier, later)
        )


class _MaskedAnchor(NamedTuple):
    """A masked anchor (``_Proofs._masked_anchor``): its loop's block, the
    bound on the count of one of its runs, the mask's bound ``B`` and the
    graphs of the loop (its body and those within it)."""

    block_id: int
    bound: sympy.Expr
    limit: Range
    region: frozenset[torch.fx.Graph]


class _Proofs:
    """What a walk over ``graphs`` proves about their accesses, memoized: the
    walk compares each access with every pending one, again in each pass of
    ``_iteration_start``."""

    def __init__(self, graphs: Sequence[GraphInfo]) -> None:
        from .device_ir import ForLoopGraphInfo

        # The block ids of the loops whose tiles may begin elsewhere in
        # another run (``_moving_block_ids``).
        self.moving = _moving_block_ids(graphs)
        self._within: dict[tuple[int, ...], set[int]] = {}
        for info in graphs:
            if isinstance(info, ForLoopGraphInfo):
                self._within.setdefault(tuple(info.block_ids), set()).update(
                    block_id
                    for i in graphs_within(graphs, info.graph_id)
                    if isinstance(sub := graphs[i], ForLoopGraphInfo)
                    for block_id in sub.block_ids
                )
        self.graphs = graphs
        self._evaluator: _Evaluator | None = None
        # The unmasked anchors' bounds per loop axis (``counted``), each
        # domain by the extra bounds it takes (a pair's masked anchors), a
        # masked access's anchor (``_masked_anchor``) and the outer values
        # the loops carry (``loop_carried``).
        self._bounds: dict[int, sympy.Expr] | None = None
        self._counted: dict[frozenset[tuple[int, sympy.Expr]], CoordinateDomain] = {}
        self._masked: dict[Node, _MaskedAnchor | None] = {}
        self._carried: dict[int, set[Node]] | None = None
        self._dims: dict[Node, tuple[Range, ...] | None] = {}
        self._apart: dict[tuple[_Access, _Access], bool] = {}

    def varying(self, loop: tuple[int, ...]) -> set[int] | None:
        """The block ids of the loops whose indices may differ between two
        iterations of the loop over the block ids ``loop``: those of the loops
        that run within it, its own included (None, any, for no loop)."""
        return self._within.get(loop) if loop else None

    def apart(self, earlier: _Access, later: _Access) -> bool:
        """``_apart``."""
        if (earlier, later) not in self._apart:
            self._apart[earlier, later] = _apart(earlier, later, self)
        return self._apart[earlier, later]

    def evaluator(self) -> _Evaluator:
        """The kernel's index evaluator (``kernel_evaluator``), each
        loop's coordinate also copied for an earlier iteration (``_primed``)
        and the distance to it (``_distance``), a 0-d integer value of no
        other range an opaque symbol (``_Evaluator.opaque_symbol``)."""
        if self._evaluator is None:
            self._evaluator = kernel_evaluator(
                self.graphs,
                lambda axis: (axis, _primed(axis), _distance(axis)),
                opaque=True,
            )
        return self._evaluator

    def counted(
        self, extra: frozenset[tuple[int, sympy.Expr]] = frozenset()
    ) -> CoordinateDomain:
        """The evaluator's domain, each device loop's count bounded by its
        anchors (``_anchor_count``) and the axes' bounds in ``extra`` (a
        pair's masked anchors, ``masked_anchors``)."""
        from .device_ir import ForLoopGraphInfo
        from .tile_dependency import CoordinateDomain

        if self._bounds is None:
            # Per axis (a loop's coordinate and its copies), the bound.
            self._bounds = {}
            for info in self.graphs or self.evaluator().graphs:
                if not isinstance(info, ForLoopGraphInfo) or len(info.block_ids) != 1:
                    continue
                (block_id,) = info.block_ids
                for node in info.graph.nodes:
                    if (bound := self._anchor_count(node, block_id)) is not None:
                        for axis in (block_id, _primed(block_id), _distance(block_id)):
                            _tighten(self._bounds, axis, bound)
        if extra not in self._counted:
            bounds = dict(self._bounds)
            for axis, bound in extra:
                _tighten(bounds, axis, bound)
            domain = self.evaluator().domain
            self._counted[extra] = CoordinateDomain(
                domain.axis_order,
                tuple(
                    (axis, _bounded_count(count, bounds.get(axis)))
                    for axis, count in domain.axis_counts_items
                ),
                kind=domain.kind,
            )
        return self._counted[extra]

    def masked_anchors(
        self, earlier: _Access, later: _Access
    ) -> frozenset[tuple[int, sympy.Expr]]:
        """The bounds the masked anchors of the pair's accesses give
        (``_masked_anchor_count``), per axis.  The anchor's bound holds in
        every run of its loop where its mask's bound ``B`` is positive, as in
        the run where it touches an element, which the pair's conflict
        needs: so on the anchor's own coordinate (the earlier access's,
        ``_primed`` where it was issued elsewhere).  The other access's
        coordinate takes it only where that access lies in the anchor's loop
        (its body or a graph within it: another loop over the same block,
        a ``static_range`` copy or a sibling, counts its own runs), in the
        anchor's run (the same iteration of that loop, an earlier one of
        it, or of a loop within it), or in another run with the same ``B``
        (no iteration of the loops around both that the earlier access was
        issued in changes it).  With both coordinates bounded, so is their
        distance (``_distance``)."""
        result: set[tuple[int, sympy.Expr]] = set()
        loop = earlier.loop
        varying = self.varying(loop)
        for node in dict.fromkeys((earlier.node, later.node)):
            if (found := self._masked_anchor(node)) is None:
                continue
            block_id, bound, limit, region = found
            primed = earlier.stale and (varying is None or block_id in varying)
            inside = earlier.node.graph in region and later.node.graph in region
            if not primed and not inside:
                continue  # (one coordinate symbol of two loops: none bounded)
            same_run = inside and (
                not primed or (loop == (block_id,) and not earlier.finished)
            )
            shared = same_run or (
                inside and not _earlier([limit], varying, (), self.evaluator())
            )
            mine = _primed(block_id) if primed else block_id
            axes = {mine} if node is earlier.node else set()
            if node is later.node:
                axes.add(block_id)
            if shared:
                axes.update((block_id, mine))
            if block_id in axes and mine in axes:
                axes.add(_distance(block_id))
            result.update((axis, bound) for axis in axes)
        return frozenset(result)

    def _masked_anchor(self, node: Node) -> _MaskedAnchor | None:
        """The loop over whose block ``node`` is a masked anchor, the bound on
        its count, the mask's bound ``B`` (``_masked_anchor_count``) and the
        graphs of the loop (its body and those within it), memoized (None:
        none)."""
        from .device_ir import ForLoopGraphInfo

        if node not in self._masked:
            self._masked[node] = None
            graphs = self.graphs or self.evaluator().graphs
            for info in graphs:
                if (
                    isinstance(info, ForLoopGraphInfo)
                    and len(info.block_ids) == 1
                    and info.graph is node.graph
                ):
                    (block_id,) = info.block_ids
                    found = self._masked_anchor_count(node, block_id)
                    if found is not None:
                        region = frozenset(
                            graphs[i].graph
                            for i in graphs_within(graphs, info.graph_id)
                        )
                        self._masked[node] = _MaskedAnchor(block_id, *found, region)
                    break
        return self._masked[node]

    def _masked_anchor_count(
        self, node: Node, block_id: int
    ) -> tuple[sympy.Expr, Range] | None:
        """A bound on the count of a run of the device loop over ``block_id``
        whose mask bound is positive (as in a run where the masked access
        ``node``, which its body issues in every iteration, touches an
        element), and the mask's bound: its mask is one comparison of the
        access's own index along a dimension, lane for lane
        (``_mask_comparison``), below a value ``B`` no iteration of the run
        changes, in signed integers; the index wraps in its own dtype
        (``bits``: not a narrower one an operand wraps in, whose residues a
        wider sum does not keep signed), which the device computes it in
        throughout (``_closed_width``: no wider value reaches it).  The index
        advances a step ``s`` (a positive integer below ``2**(bits - 1)``) an
        iteration past a start no iteration moves: its device values are its
        values modulo ``2**bits``, signed.  With ``B`` positive every
        negative index is below it: a lane whose index went negative (a
        start, or a value past the dtype's top: a step below ``2**(bits -
        1)`` cannot skip the negative values) would be in the mask and out of
        bounds (the language's contract keeps every lane in the mask in
        bounds); so in every iteration of the run the index stays in ``[0,
        2**(bits - 1))``, and the run has at most ``(2**(bits - 1) - 1) // s
        + 1`` tiles (None: no such mask).  Which runs the bound holds in is
        ``masked_anchors``'."""
        if not isinstance(mask := _mask_arg(node), Node):
            return None
        found = _mask_comparison(mask, node)
        dims = self.dims(node)
        if found is None or dims is None:
            return None
        dimension, limit, bits, index = found
        item = dims[dimension]
        if item.kind != "exact" or item.wraps is None:
            return None  # (an index that cannot wrap needs no count)
        if self._carried is None:
            self._carried = loop_carried(self.evaluator().graphs)
        if not _closed_width(index, self.evaluator(), self._carried):
            return None
        evaluator = self.evaluator()
        coordinate = coordinate_axis_symbol(block_id)
        low = sympy.expand(item.lo)
        step = low.coeff(coordinate)
        start = sympy.expand(low - step * coordinate)
        varying = self.varying((block_id,))
        try:
            value = evaluator.value(limit)
        except Unsupported:
            return None
        wrap_bits = torch.iinfo(item.wraps).bits
        if not (
            wrap_bits == bits
            and step.is_Integer
            and 0 < step < 2 ** (wrap_bits - 1)
            and coordinate not in start.free_symbols
            and not _earlier(
                [dataclasses.replace(item, lo=start, hi=start + 1, cap=None)],
                varying,
                (),
                evaluator,
            )
            and value.point
            and not _earlier([value], varying, (), evaluator)
        ):
            return None
        # pyrefly: ignore [unsupported-operation]
        bound = cast("sympy.Expr", FloorDiv(2 ** (wrap_bits - 1) - 1, step) + 1)
        return bound, value

    def _anchor_count(self, node: Node, block_id: int) -> sympy.Expr | None:
        """A bound on the count of the device loop over ``block_id`` from an
        access ``node`` its body issues in every iteration, unmasked, along
        a dimension of ``size`` at a step ``s`` (a positive integer) past a
        start no iteration moves: in bounds (the language's contract) its
        device index stays in ``[0, size)``, and a step of at most
        ``2**32 - size`` cannot skip the indices past the dimension modulo
        2**32, so the loop runs at most ``(size - 1) // s + 1`` tiles (None:
        no such dimension)."""
        from .compile_environment import _to_sympy

        if _mask_arg(node) is not None:
            return None
        dims = self.dims(node)
        evaluator = self.evaluator()
        if dims is None or not all(
            # (every dimension takes an index: the access touches an element)
            # pyrefly: ignore [unsupported-operation]
            item.kind == "exact" and _holds(item.end - item.lo - 1, evaluator.domain)
            for item in dims
        ):
            return None
        coordinate = coordinate_axis_symbol(block_id)
        sizes = cast("Node", node.args[0]).meta["val"].size()
        result: sympy.Expr | None = None
        for item, size in zip(dims, sizes, strict=True):
            size = _to_sympy(size).xreplace(evaluator.renames)
            low = sympy.expand(item.lo)
            step = low.coeff(coordinate)
            start = sympy.expand(low - step * coordinate)
            if not (
                step.is_Integer
                and step > 0
                and coordinate not in start.free_symbols
                and not _earlier(
                    [dataclasses.replace(item, lo=start, hi=start + 1, cap=None)],
                    self.varying((block_id,)),
                    (),
                    evaluator,
                )
                # pyrefly: ignore [unsupported-operation]
                and evaluator.holds(2**32 - step - size)
            ):
                continue
            # pyrefly: ignore [unsupported-operation]
            bound = cast("sympy.Expr", FloorDiv(size - 1, step) + 1)
            result = (
                bound
                if result is None
                else cast("sympy.Expr", sympy.Min(result, bound))
            )
        return result

    def dims(self, node: Node) -> tuple[Range, ...] | None:
        """Per dimension of the tensor the memory op ``node`` indexes, the
        indices one iteration touches (``index_ranges``; None for
        an index the rules do not model)."""
        from .compile_environment import _to_sympy

        if node not in self._dims:
            sizes = [
                _to_sympy(size)
                for size in cast("Node", node.args[0]).meta["val"].size()
            ]
            try:
                self._dims[node] = tuple(index_ranges(self.evaluator(), node, sizes)[1])
            except Unsupported:
                self._dims[node] = None
        return self._dims[node]


def _mask_arg(node: Node) -> object:
    """A load's or store's mask argument (None: none); False for another op."""
    from ..language import memory_ops

    if node.target not in (memory_ops.load, memory_ops.store):
        return False
    position = 2 if node.target is memory_ops.load else 3
    return node.args[position] if len(node.args) > position else None


def _tighten(bounds: dict[int, sympy.Expr], axis: int, bound: sympy.Expr) -> None:
    """``bound`` on the count along ``axis`` (a loop's coordinate or one of
    the walk's copies of it, ``_primed``, ``_distance``)."""
    bounds[axis] = sympy.Min(bounds.get(axis, bound), bound)


def _mask_comparison(mask: Node, access: Node) -> tuple[int, object, int, Node] | None:
    """Where ``mask`` is one comparison ``index < B`` (``<=``, or ``B >``,
    ``B >=``) of the memory op ``access``'s own index along a dimension, lane
    for lane (``_same_index`` once the zeros added to it are dropped,
    ``without_zeros``), in a signed integer dtype: the dimension, ``B``, the
    index's bits and the index (None: no such mask)."""
    from .tile_dependency import _index_entries
    from .tile_dependency import without_zeros

    aten = torch.ops.aten
    if mask.op != "call_function" or len(mask.args) != 2 or mask.kwargs:
        return None
    if mask.target in (aten.lt.Tensor, aten.lt.Scalar, aten.le.Tensor, aten.le.Scalar):
        index, limit = mask.args
    elif mask.target in (
        aten.gt.Tensor,
        aten.gt.Scalar,
        aten.ge.Tensor,
        aten.ge.Scalar,
    ):
        limit, index = mask.args
    else:
        return None
    index = without_zeros(index)
    value = index.meta.get("val") if isinstance(index, Node) else None
    target = access.args[0]
    if (
        not isinstance(value, torch.Tensor)
        or value.dtype.is_floating_point
        or value.dtype.is_complex
        or value.dtype is torch.bool
        or not value.dtype.is_signed
        or not isinstance(target, Node)
        or not isinstance(fake := target.meta.get("val"), torch.Tensor)
    ):
        return None
    try:
        entries, _ = _index_entries(access, fake.ndim)
    except Unsupported:
        return None
    for dimension, entry in enumerate(entries):
        if isinstance(entry, Node) and _same_index(index, entry, 8):
            return dimension, limit, torch.iinfo(value.dtype).bits, cast("Node", index)
    return None


def _closed_width(
    index: Node,
    evaluator: _Evaluator,
    carried: dict[int, set[Node]],
    depth: int = 32,
) -> bool:
    """Whether the device computes the integer expression ``index`` in its
    traced dtypes, as far as the walk sees (``depth`` ops, through a loop or
    branch's placeholders to the values they take; none from a
    control-flow op's outputs or a value a loop carries): no op computes a
    0-d integer narrower than 64 bits from a scalar node (a loop index, a
    size).  The lowering takes the scalar as a 0-d int64, which promotes
    a sum of 0-d values (not one with a tensor of dimensions, whose dtype it
    keeps), so a value past the narrow dtype's top stays positive there
    instead of wrapping."""
    from .device_ir import HelperFunctionGraphInfo
    from .device_ir import NodeArgsGraphInfo

    def operands(values: Iterable[object]) -> Iterator[object]:
        for value in values:
            if isinstance(value, (list, tuple)):
                yield from operands(value)
            else:
                yield value

    seen: set[Node] = set()
    stack = [(index, 0)]
    while stack:
        node, level = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        if level >= depth:
            return False
        if node.op == "placeholder":
            info = evaluator.graph_info.get(node.graph)
            if isinstance(info, NodeArgsGraphInfo) and not isinstance(
                info, HelperFunctionGraphInfo
            ):
                try:
                    outer = info.placeholder_to_outer_arg(node)
                except (KeyError, ValueError):
                    return False
                if outer in carried.get(info.graph_id, ()):
                    return False
                stack.append((outer, level + 1))
            continue  # (a combine function's parameter, a host scalar)
        if node.op != "call_function":
            continue
        if _child_graph_ids(evaluator.graphs, node) is not None:
            return False  # a control-flow op's outputs
        if memory_effects(node):
            continue  # (a value memory holds, in its dtype)
        fake = node.meta.get("val")
        args = list(operands([*node.args, *node.kwargs.values()]))
        if (
            isinstance(fake, torch.Tensor)
            and fake.ndim == 0
            and not fake.dtype.is_floating_point
            and not fake.dtype.is_complex
            and fake.dtype is not torch.bool
            and fake.dtype.itemsize < 8
            and any(
                isinstance(a, torch.SymInt)
                or (
                    # (the lowering takes an int-valued node as a 0-d int64 too)
                    isinstance(a, Node)
                    and isinstance(v := a.meta.get("val"), (int, torch.SymInt))
                    and not isinstance(v, bool)
                )
                for a in args
            )
        ):
            return False
        stack.extend((a, level + 1) for a in args if isinstance(a, Node))
    return True


def _bounded_count(count: sympy.Expr, bound: sympy.Expr | None) -> sympy.Expr:
    """A loop's ``count`` (the domain's) under a ``bound`` on it (None: none):
    the bound for a count no config fixes, the smaller of two numbers."""
    count = sympy.sympify(count)
    if bound is None or (count.is_Integer and not bound.is_Integer):
        return count
    return bound if not count.is_Integer else sympy.Min(count, bound)


def _reaches(storage: int, storages: set[int]) -> bool:
    """Whether an access of ``storage`` may meet one of ``storages``."""
    return storage in storages or _THROUGH_POINTERS in (storages | {storage})


def _subscripts_tell(earlier: _Access, later: _Access) -> bool:
    """Whether the subscripts of two accesses say if they reach one element.

    They do in one tensor that has each element in a place of its own.  They do not
    through two tensors, such as two views of one storage, through device pointers, or
    where rows may overlap, as in an argument with strides that only the launch knows.
    """
    first, second = (
        target.meta.get("val")
        if isinstance(target := access.node.args[0], Node)
        else None
        for access in (earlier, later)
    )
    return (
        first is not None
        and first is second
        and _THROUGH_POINTERS not in (earlier.storage, later.storage)
        and _non_overlapping(earlier.node.args[0])
    )


def _meets(earlier: _Access, later: _Access, *, reads: bool, proofs: _Proofs) -> bool:
    """Whether ``later`` may touch an element another thread's ``earlier``
    access touched, one of the two a write: a read (or an atomic, which reads
    its target) after a write, and with ``reads`` a write after either.
    Unless they reach different storages, both are the same atomic op that
    commutes with itself, old values unused (a histogram's or split-K's
    adds), or they touch elements apart (``_apart``)."""
    if earlier.kind == "read" and later.kind == "read":
        return False
    if later.kind == "write" and not reads:
        return False
    indexed = earlier.reach == later.reach == "indexed"
    if (
        indexed
        and earlier.node is later.node
        and _keeps_threads(later.node, proofs.moving, proofs.varying(earlier.loop))
    ):
        # The same store in an earlier iteration: each element from the same
        # thread, after its earlier copy (``RESTORES_ITSELF_META``).
        return False
    if not _reaches(earlier.storage, {later.storage}):
        return False
    if (
        earlier.kind == later.kind == "atomic"
        and earlier.node.target is later.node.target
        and later.node.target in _self_commuting_atomics()
        and not earlier.node.users
        and not later.node.users
    ):
        return False
    if (
        indexed
        and earlier.kind == "read"
        and not earlier.stale
        and later.kind == "write"
        and _writes_back(earlier.node, later.node)
    ):
        return False
    return not proofs.apart(earlier, later)


def _own_elements(
    first: _Access, second: _Access, block_ids: Sequence[int], *, in_order: bool
) -> bool:
    """Whether no two elements of the loop over ``block_ids`` reach one place through
    the two accesses: they index one tensor, and each tile of the loop the same
    dimension in both.

    In a loop of the device (``in_order``) no two rows of the tensor may overlap,
    either (``CompileEnvironment.rows_lie_apart``).  On the grid the tiles run at once,
    so a store to rows that overlap has no defined result there in any tiles.

    A dimension of one element counts only if it covers the tile's extent.  Else every
    index of a longer tile reaches it.  A call with more elements in a dimension that
    the loop loads from is bound on its own
    (``CompileEnvironment.resolve_broadcast_dim``)."""
    from .compile_environment import CompileEnvironment

    target = target_tensor(first.node.args[0])
    if (
        not first.reach == second.reach == "indexed"
        or target is None
        or target is not target_tensor(second.node.args[0])
    ):
        return False
    env = CompileEnvironment.current()
    if in_order and not env.rows_lie_apart(target):
        return False
    tiles: dict[sympy.Basic, int] = {
        env.block_sizes[block_id].symbol(): block_id for block_id in block_ids
    }
    sizes = target.size()

    def tiled_dims(index: object) -> set[tuple[int, int]]:
        if not isinstance(index, (list, tuple)):
            return set()  # the flat offsets of a packed load
        return {
            (dim, block_id)
            for dim, entry in dim_subscripts(len(sizes), index)
            if isinstance(entry, Node)
            and isinstance(value := entry.meta["val"], torch.SymInt)
            and (block_id := tiles.get(value._sympy_())) is not None
            and (
                env.size_hint(sizes[dim]) != 1 or env.covers_tiles(sizes[dim], block_id)
            )
        }

    shared = tiled_dims(first.node.args[1]) & tiled_dims(second.node.args[1])
    return {block_id for _, block_id in shared} == {*block_ids}


def _keeps_threads(
    store: Node, moving: frozenset[int] = frozenset(), varying: set[int] | None = None
) -> bool:
    """Whether every run of ``store`` stores each element from the same
    thread: a store into a tensor (no device pointers) that maps distinct
    indices to distinct addresses (``_non_overlapping``) at an index that puts
    each element at one position of its value, the same in every run (no
    tensor but a contiguous ``hl.arange(n) + base`` whose base is ``_fixed``,
    with ``varying`` among the runs in the iterations of one loop), and no
    tile or such tensor on a dimension that may have one element (which
    would broadcast every position to it), nor a tile of a loop whose tiles
    may begin elsewhere in another run (block ids in ``moving``)."""
    from ..language import memory_ops
    from .compile_environment import CompileEnvironment
    from .indexing_strategy import _contiguous_integer_tensor_index

    target, index = store.args[:2]
    if (
        store.target is not memory_ops.store
        or not isinstance(target, Node)
        or not _non_overlapping(target)
        or not isinstance(index, (list, tuple))
    ):
        return False
    sizes = iter(target.meta["val"].size())
    tiles = {info.var._sympy_() for info in CompileEnvironment.current().block_sizes}
    for entry in index:
        if entry is None:
            continue  # a new axis
        if entry is Ellipsis:
            return False
        size = next(sizes, None)
        if not isinstance(entry, Node):
            continue  # an integer or a slice
        value = entry.meta.get("val")
        if isinstance(value, torch.Tensor):
            contiguous = _contiguous_integer_tensor_index(value, entry)
            if (
                contiguous is None
                or not statically_known_true(size != 1)
                or not all(_fixed(term, varying) for _, term in contiguous.base_terms)
            ):
                return False
        elif not isinstance(value, torch.SymInt) or (
            # A tile: its lanes.
            value._sympy_().free_symbols & tiles
            and (
                not statically_known_true(size != 1)
                or CompileEnvironment.current().get_block_id(value) in moving
            )
        ):
            return False
    return True


def _moving_block_ids(graphs: Sequence[GraphInfo]) -> frozenset[int]:
    """The block ids of the device loops whose begin is not ``_fixed``:
    another run of such a loop may start its tiles elsewhere."""
    from ..language._tracing_ops import _for_loop
    from ..language._tracing_ops import _for_loop_step

    moving: set[int] = set()
    for info in graphs:
        for node in info.graph.nodes:
            if node.op == "call_function" and node.target in (
                _for_loop,
                _for_loop_step,
            ):
                block_ids = graphs[node.args[0]].block_ids
                moving.update(
                    block_id
                    for block_id, begin in zip(block_ids, node.args[1], strict=True)
                    if not _fixed(begin)
                )
    return frozenset(moving)


def graphs_within(graphs: Sequence[GraphInfo], graph_id: int) -> set[int]:
    """A graph's id and those of its subgraphs, nested."""
    result = {graph_id}
    for node in graphs[graph_id].graph.nodes:
        for child in _child_graph_ids(graphs, node) or ():
            result |= graphs_within(graphs, child)
    return result


def _fixed(value: object, varying: set[int] | None = None) -> bool:
    """Whether ``value`` is the same in every iteration of every loop: an
    integer, or an expression of host values and block sizes.  With
    ``varying``, the block ids of the loops that run within one loop, whether
    it is the same in every iteration of that loop: also an expression of the
    indices of other loops."""
    from .host_function import HostFunction
    from .variable_origin import BlockSizeOrigin
    from .variable_origin import GridOrigin

    if isinstance(value, Node):
        value = value.meta.get("val")
    if type(value) is int:
        return True
    if not isinstance(value, torch.SymInt):
        return False
    origins = HostFunction.current().expr_to_origin
    return all(
        (info := origins.get(symbol)) is not None
        and (
            info.origin.is_host()
            or isinstance(info.origin, BlockSizeOrigin)
            or (
                varying is not None
                and isinstance(info.origin, GridOrigin)
                and info.origin.block_id not in varying
            )
        )
        for symbol in value._sympy_().free_symbols
    )


def _writes_back(load: Node, store: Node) -> bool:
    """Whether ``store`` writes back what ``load`` read, in the same body
    and iteration (``x[t] = f(x[t])``): the same tensor, mapping distinct
    indices to distinct addresses, at the same index (``_keeps_threads``
    within one iteration, where every loop index holds: distinct positions
    name distinct elements), with a value computed from the loaded one by
    pointwise ops (``_keeps_positions``) that nothing but the store uses.
    Each element is then stored from the value loaded at its position, after
    its load; another thread holding a copy of the element may load it late,
    but its copy reaches nothing but the store: directly, where Triton masks
    its write off, or through a cross-thread exchange, which synchronizes
    every thread before any write."""
    from ..language import memory_ops

    if (
        load.target is not memory_ops.load
        or load.graph is not store.graph
        or load.args[0] is not store.args[0]
        or not _same_index(load.args[1], store.args[1])
        or not _keeps_threads(store, varying=set())
    ):
        return False
    loaded = load.meta.get("val")
    operands = _ancestors([arg for arg in store.args[2:] if isinstance(arg, Node)])
    if not isinstance(loaded, torch.Tensor) or load not in operands:
        return False
    users = set(load.users)
    stack = list(users)
    while stack:
        node = stack.pop()
        if node is not store:
            if node not in operands or not _keeps_positions(node, loaded.shape):
                return False
            stack.extend(user for user in node.users if user not in users)
            users.update(node.users)
    return True


def _apart(earlier: _Access, later: _Access, proofs: _Proofs) -> bool:
    """Whether two accesses of one tensor touch no element in common: pieces
    of one store epilogue subtiling split, or, in a tensor that maps distinct
    indices to distinct addresses (``_non_overlapping``), footprints
    (``_Proofs.dims``) that never meet (``_disjoint``) on some dimension of
    more than one element, the symbols of a ``stale`` access holding any
    value they held where it was issued (``_earlier``), or, for one an
    earlier iteration of a loop issued (not a loop that has finished), that
    tell its iterations apart: with any of its block's coordinates moved on
    in either access, some dimension never meets."""
    first, second = earlier.node, later.node
    varying = proofs.varying(earlier.loop)
    target = first.args[0]
    if earlier.reach != "indexed" or later.reach != "indexed":
        return False  # only the op's own subscript places its elements
    if not isinstance(target, Node) or not isinstance(second.args[0], Node):
        return False
    group = first.meta.get("epilogue_subtile_group_id")
    if (
        group is not None
        and group == second.meta.get("epilogue_subtile_group_id")
        and first.graph is second.graph
        and target is second.args[0]
        and (not earlier.stale or _keeps_threads(second, proofs.moving, varying))
    ):
        return True
    fake = target.meta.get("val")
    if (
        not isinstance(fake, torch.Tensor)
        or fake is not second.args[0].meta.get("val")
        or not _non_overlapping(target)
        or (one := proofs.dims(first)) is None
        or (other := proofs.dims(second)) is None
    ):
        return False
    pairs = [
        (a, b)
        for a, b, size in zip(one, other, fake.size(), strict=True)
        # A dimension of one element takes every index to it.
        if statically_known_true(size != 1)
    ]
    evaluator = proofs.evaluator()
    domain = evaluator.domain
    held = _earlier(one, varying, (), evaluator) if earlier.stale else {}
    masked = proofs.masked_anchors(earlier, later)
    if any(_disjoint(a.xreplace(held), b, domain, proofs, masked) for a, b in pairs):
        return True
    if earlier.finished or not earlier.loop:
        return False
    for block_id in earlier.loop:
        if sympy.sympify(domain.axis_count_expressions.get(block_id)) == 1:
            continue  # one tile: no two iterations differ on it
        held = _earlier(one, varying, (block_id,), evaluator)
        coordinate = coordinate_axis_symbol(block_id)
        # pyrefly: ignore [unsupported-operation]
        on = {coordinate: coordinate + 1 + coordinate_axis_symbol(_distance(block_id))}
        if not (
            any(
                # pyrefly: ignore [bad-argument-type]
                _disjoint(a.xreplace(held).xreplace(on), b, domain, proofs, masked)
                for a, b in pairs
            )
            and any(
                # pyrefly: ignore [bad-argument-type]
                _disjoint(a.xreplace(held), b.xreplace(on), domain, proofs, masked)
                for a, b in pairs
            )
        ):
            return False
    return True


def accesses_apart(first: Node, second: Node, graphs: Sequence[GraphInfo] = ()) -> bool:
    """Whether two accesses of one iteration (or task) touch no element in
    common (``_apart``).  ``graphs`` are those that the accesses are in, if they
    are not the device IR's own (a config's codegen graphs)."""
    one, other = _Access(first, "write", 0), _Access(second, "write", 0)
    return _apart(one, other, _Proofs(graphs))


def _primed(block_id: int) -> int:
    """The walk's axis of an earlier iteration's coordinate of a loop."""
    return -2 * block_id - 1


def _distance(block_id: int) -> int:
    """The walk's axis of the distance less one from a loop's coordinate to
    another iteration's."""
    return -2 * block_id - 2


def _earlier(
    dims: Sequence[Range],
    varying: set[int] | None,
    keep: tuple[int, ...],
    evaluator: _Evaluator,
) -> dict[sympy.Basic, sympy.Expr]:
    """What the symbols of a ``stale`` access's footprint ``dims`` held where
    it was issued, for those that may hold other values here: the coordinate
    of a loop in ``varying`` (any loop, for None) but ``keep``, as its
    earlier copy (``_primed``), and any value but a host value, a block size
    or a config value, as any value; an opaque symbol whose op is outside
    every loop of ``varying`` keeps its value."""
    from .compile_environment import CompileEnvironment
    from .host_function import HostFunction
    from .variable_origin import BlockSizeOrigin

    env = CompileEnvironment.current()
    origins = HostFunction.current().expr_to_origin
    fixed = {
        *evaluator.blocks.values(),
        *env.config_value_expressions,
    }
    opaque = evaluator.opaque or {}
    axes = {coordinate_axis_symbol(axis): axis for axis in evaluator.domain.axis_order}
    result: dict[sympy.Basic, sympy.Expr] = {}
    for item in dims:
        for bound in (item.lo, item.hi, *(() if item.cap is None else (item.cap,))):
            for symbol in bound.free_symbols - result.keys():
                # pyrefly: ignore [bad-argument-type]
                axis = axes.get(symbol)
                origin = getattr(origins.get(symbol), "origin", None)
                if axis is not None:
                    if axis not in keep and (varying is None or axis in varying):
                        result[symbol] = coordinate_axis_symbol(_primed(axis))
                elif symbol in opaque:
                    # One op's value: the same in every iteration of a loop
                    # it is outside (``_Evaluator.opaque_loops``).
                    loops = evaluator.opaque_loops(symbol)
                    if (
                        varying is None
                        or loops is None
                        or loops & {env.canonical_block_id(b) for b in varying}
                    ):
                        result[symbol] = sympy.Dummy(integer=True)
                elif not (
                    symbol in fixed
                    or (origin is not None and origin.is_host())
                    or isinstance(origin, BlockSizeOrigin)
                ):
                    result[symbol] = sympy.Dummy(integer=True)
    return result


def _disjoint(
    first: Range,
    second: Range,
    domain: CoordinateDomain,
    proofs: _Proofs,
    masked: frozenset[tuple[int, sympy.Expr]] = frozenset(),
) -> bool:
    """Whether two footprint ranges never meet at any point of ``domain``:
    one ends before the other begins.  Where one ``wraps`` (an index of
    opaque values), the device's indices are its values modulo 2**32 (the
    device computes an index in two's complement integers of 32 bits or
    more, a descriptor's coordinates in int32; a narrower dtype holds its
    values), so it also ends less than 2**32 past the other's begin, with
    each loop's count bounded by its anchors (``_Proofs.counted``): the
    opaque values cancel within one iteration; across two, the distance is
    the loop's steps (and the pair's ``masked`` anchors' bounds,
    ``_Proofs.masked_anchors``).  A scalar index that may be negative is
    taken in both of its ways (``Range.ways``)."""
    if first.from_end is not None or second.from_end is not None:
        return all(
            _disjoint(one, other, domain, proofs, masked)
            for one in first.ways
            for other in second.ways
        )
    wraps = first.wraps is not None or second.wraps is not None
    return any(
        # pyrefly: ignore [unsupported-operation]
        _holds(high.lo - low.end, domain)
        # pyrefly: ignore [unsupported-operation]
        and (not wraps or _holds(2**32 - (high.end - low.lo), proofs.counted(masked)))
        for low, high in ((first, second), (second, first))
    )


def graph_accesses(
    graphs: Sequence[GraphInfo],
    graph_id: int,
    *,
    atomics: bool = True,
    tensors: dict[int, torch.Tensor] | None = None,
) -> _Pending:
    """Every access of a graph and its subgraphs, as the marking walk
    classifies them; ``tensors`` collects a tensor of each storage."""
    tensors = {} if tensors is None else tensors
    result = _Pending()
    for node in graphs[graph_id].graph.nodes:
        if (children := _child_graph_ids(graphs, node)) is not None:
            for child in children:
                result.update(
                    graph_accesses(graphs, child, atomics=atomics, tensors=tensors)
                )
        elif (
            found := _op_accesses(graphs, graph_id, node, atomics, tensors)
        ) is not None:
            result.update(found[0])
    return result


def _op_accesses(
    graphs: Sequence[GraphInfo],
    graph_id: int,
    node: Node,
    atomics: bool,
    tensors: dict[int, torch.Tensor],
) -> tuple[_Pending, bool] | None:
    """The accesses of an op (``memory_effects``, but an atomic update without
    ``atomics``; None for none), and whether it is an opaque op: each reaches
    the storages its target names (a stack tensor its tensors'), and through
    device pointers any (``_THROUGH_POINTERS``)."""
    effects = [e for e in memory_effects(node) if atomics or e.kind != "atomic"]
    if not effects:
        return None
    accesses = _Pending()
    for target, kind, reach in effects:
        pointers = target_tensor(target) is None
        found = (
            _storage_tensors(graphs, graph_id, target)
            if not pointers or reaches_through_pointers(target)
            else {}
        )
        tensors.update(found)
        storages = [*found, *([_THROUGH_POINTERS] if pointers else [])]
        accesses.add(node, kind, storages, reach)
    return accesses, effects[0].reach == "opaque"


class _IntraLoopRawBarrierMarker:
    def __init__(
        self,
        graphs: list[GraphInfo],
        proofs: _Proofs,
        backend: Backend,
        *,
        mark_in_divergent_control_flow: bool = True,
        divergent_loops: Collection[Node] = (),
        mark: bool = True,
    ) -> None:
        self.graphs = graphs
        # The loops that are divergent control flow (``Backend.divergent_loops``).
        self.divergent_loops = divergent_loops
        self.unsupported = backend.unsupported
        self.mark_in_divergent_control_flow = mark_in_divergent_control_flow
        self.atomics = backend.intra_loop_barriers_order_atomics
        self.reads = backend.intra_loop_barriers_order_reads
        self.carries = backend.intra_loop_barriers_carry_iterations
        self.flat_loads = backend.intra_loop_barriers_order_flat_loads
        # ``mark=False`` leaves the graphs untouched and collects in
        # ``barriered`` the accesses a marking walk would mark.
        self.mark = mark
        self.barriered: set[Node] = set()
        # A tensor of each storage the walk met, by ``_storage_ids`` id.
        self.tensors: dict[int, torch.Tensor] = {}
        # The storages the kernel writes.
        self.written: set[int] = set()
        self.proofs = proofs

    def _tensors(self, storages: Iterable[int]) -> tuple[torch.Tensor | None, ...]:
        return tuple(
            None if storage == _THROUGH_POINTERS else self.tensors[storage]
            for storage in storages
        )

    def _access(
        self,
        node: Node,
        accesses: _Pending,
        pending: _Pending,
        *,
        divergent: bool,
        uneven: bool,
        markable: bool = True,
    ) -> None:
        """Order ``node`` (its ``accesses``) after the pending accesses it
        meets with a barrier before it, then add its accesses."""
        from ..language import memory_ops

        allowed = self.mark_in_divergent_control_flow or not divergent
        if self.mark and node.meta.get(INTRA_LOOP_RAW_BARRIER_META):
            # Marked by an earlier walk of this graph: its barrier orders all.
            pending.clear()
        elif (
            markable
            and (allowed or uneven)
            and pending.conflicts(
                accesses, reads=self.reads, proofs=self.proofs, unknown=not allowed
            )
        ):
            if not allowed:
                raise self.unsupported(
                    "an access that has to follow one through another view of the "
                    "tensor, through device pointers or to rows that may overlap "
                    "(static_shapes=True can rule that out), inside a loop that some "
                    "threads may skip"
                )
            self.barriered.add(node)
            if self.mark:
                node.meta[INTRA_LOOP_RAW_BARRIER_META] = True
                writes = pending.writes().storage_order()
                node.meta[INTRA_LOOP_RAW_BARRIER_FLUSHES_META] = self._tensors(writes)
                node.meta[INTRA_LOOP_RAW_BARRIER_COMPLETES_META] = self._tensors(
                    storage
                    for storage in pending.storage_order()
                    if storage not in writes
                    if _reaches(storage, self.written)
                )
            pending.clear()
        elif (
            self.mark
            and not allowed
            and node.target is memory_ops.load
            and _Pending(a for a in pending.accesses if not a.stale).conflicts(
                accesses, reads=self.reads, proofs=self.proofs
            )
        ):
            node.meta[INTRA_LOOP_UNFENCED_META] = True
        elif (
            self.mark
            and self.reads
            and node.target is memory_ops.store
            and any(
                earlier.node is node
                and earlier.stale
                and earlier.reach == later.reach == "indexed"
                and not self.proofs.apart(earlier, later)
                for earlier in pending.accesses
                for later in accesses.accesses
            )
        ):
            node.meta[RESTORES_ITSELF_META] = True
        pending.update(accesses if self.reads else accesses.writes())

    def run_graph(
        self,
        graph_id: int,
        start: _Pending,
        *,
        divergent: bool = False,
        uneven: bool = False,
    ) -> _Pending:
        """What is pending behind the graph, with ``start`` pending ahead of it.

        ``divergent``: inside a branch, a while body or one of ``divergent_loops``.
        ``uneven``: inside one of those, but in no branch or while body.
        """
        from ..language import memory_ops
        from ..language._tracing_ops import _for_loop
        from ..language._tracing_ops import _for_loop_step
        from ..language._tracing_ops import _if
        from ..language._tracing_ops import _while_loop
        from ..language.inline_triton_ops import inline_triton
        from ..language.inline_triton_ops import triton_kernel
        from .device_ir import ForLoopGraphInfo
        from .device_ir import IfGraphInfo
        from .device_ir import WhileLoopGraphInfo

        pending = start.copy()
        for node in self.graphs[graph_id].graph.nodes:
            if node.op != "call_function":
                continue
            found = _op_accesses(
                self.graphs, graph_id, node, self.atomics, self.tensors
            )
            if found is not None:
                accesses, opaque = found
                # Where the op's codegen places the barrier: a load's, and a
                # snippet's; with ``flat_loads`` a packed load's, with
                # ``reads`` a store's and with ``atomics`` an atomic's (else
                # only a coordinate it loads meets, and waits for the next).
                markable = (
                    node.target in (inline_triton, triton_kernel)
                    if opaque
                    else self.flat_loads
                    if node.target in flat_offset_loads()
                    else self.reads
                    if node.target is memory_ops.store
                    else self.atomics or node.target is memory_ops.load
                )
                self._access(
                    node,
                    accesses,
                    pending,
                    divergent=divergent,
                    uneven=uneven,
                    markable=markable,
                )
                continue
            if node.target is _if:
                if_graph_id = node.args[1]
                assert isinstance(if_graph_id, int)
                if_info = self.graphs[if_graph_id]
                assert isinstance(if_info, IfGraphInfo)
                if_pending = self.run_graph(if_graph_id, pending, divergent=True)
                if if_info.else_branch is not None:
                    pending = self.run_graph(
                        if_info.else_branch, pending, divergent=True
                    )
                pending.update(if_pending)
                continue
            if node.target in (_for_loop, _for_loop_step):
                loop_graph_id = node.args[0]
                assert isinstance(loop_graph_id, int)
                loop_info = self.graphs[loop_graph_id]
                assert isinstance(loop_info, ForLoopGraphInfo)
                if loop_info.needs_barrier_before:
                    pending.clear()
                loop = tuple(loop_info.block_ids)
                uneven_loop = uneven or (not divergent and node in self.divergent_loops)
                skipped = divergent or uneven_loop
                loop_pending = self.run_graph(
                    loop_graph_id,
                    self._iteration_start(
                        pending,
                        [loop_graph_id],
                        loop,
                        divergent=skipped,
                        uneven=uneven_loop,
                    ),
                    divergent=skipped,
                    uneven=uneven_loop,
                )
                # Zero iterations preserve the input state.
                issued = loop_pending.without(pending)
                pending.update(issued.carried(loop, finished=True))
                continue
            if node.target is _while_loop:
                body_graph_id = node.args[1]
                assert isinstance(body_graph_id, int)
                body_info = self.graphs[body_graph_id]
                assert isinstance(body_info, WhileLoopGraphInfo)
                condition_pending = self.run_graph(
                    body_info.cond_graph_id,
                    self._iteration_start(
                        pending,
                        [body_info.cond_graph_id, body_graph_id],
                        (),
                        divergent=True,
                    ),
                    divergent=True,
                )
                body_pending = self.run_graph(
                    body_graph_id, condition_pending, divergent=True
                )
                # The condition executes at least once; the body may not execute.
                pending = condition_pending
                pending.update(body_pending)
        return pending

    def _iteration_start(
        self,
        entry: _Pending,
        graph_ids: list[int],
        loop: tuple[int, ...],
        *,
        divergent: bool,
        uneven: bool = False,
    ) -> _Pending:
        """What may be pending when an iteration of the loop over the block
        ids ``loop`` (none for a while loop) whose iteration walks
        ``graph_ids`` starts: ``entry``, and where the loop carries, what an
        earlier iteration leaves pending, walked until it stops growing."""
        start = entry.copy()
        if not self.carries and not any(
            _THROUGH_POINTERS in graph_accesses(self.graphs, graph_id).storages()
            for graph_id in graph_ids
        ):
            return start
        # This walk's settings and tensors, marking nothing.
        probe = copy.copy(self)
        probe.mark = False
        probe.barriered = set()
        while True:
            pending = start
            for graph_id in graph_ids:
                pending = probe.run_graph(
                    graph_id, pending, divergent=divergent, uneven=uneven
                )
            # What the iteration issued; what was pending before it stays.
            left = pending.without(start).carried(loop)
            if left.accesses.keys() <= start.accesses.keys():
                return start
            start.update(left)
