"""What the device IR shows of a kernel's memory accesses and of the values
its loops reduce: the facts the seed gates of the row-loop heuristics share
(``CuteLaneCarryRowHeuristic``, ``CuteResidentReductionHeuristic``).

A gate keeps a family from planting seeds on a kernel its lowering declines
at every config; the lowering still proves each config it is given.
``lanes_may_reorder`` is the gate of the seeds that give a thread several
lanes around a store, whose order the lowering does not always prove;
``lanes_may_meet`` is a finer one, by the places that the accesses name.
"""

from __future__ import annotations

import ast
import dataclasses
import itertools
import math
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import TypeAlias
from typing import cast

import sympy
import torch

from .....language import _tracing_ops
from .....language.atomic_ops import ATOMIC_OPS
from .....language.atomic_ops import plain_relaxed_atomic_add
from .....language.memory_ops import is_tile_index_load
from .....language.memory_ops import load as language_load
from .....language.memory_ops import store as language_store
from .....language.tile_ops import tile_index
from ....ast_extension import ExtendedAST
from ....compile_environment import _symint_expr
from ....fx_side_effects import is_impure_node
from ....indexing_strategy import is_block_size_index
from ....runtime_tensor_guards import tensor_pairs_with_proven_disjoint_storage
from ....utils import compute_slice_size
from ....utils import dim_subscripts

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .....autotuner.config_spec import KernelGridFact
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


def accesses_traced_tensors(device_ir: DeviceIR) -> bool:
    """Whether every launch has all tensors that the kernel loads, stores or updates with
    the layout and the type of the trace (``traced_tensor_test``), asked with the host
    function current.  No tensor passes in an unversioned AOT bundle: seeds that rest on
    this set ``ConfigSpec.seeds_rest_on_addresses``, as below."""
    from ...promote_output_axis import traced_tensor_test

    accesses = host_tensor_accesses(device_ir, include_atomics=True)
    return accesses is not None and all(
        map(traced_tensor_test(), accesses.tensors.values())
    )


def addresses_are_traced(
    env: CompileEnvironment, device_ir: DeviceIR, *, views: bool = False
) -> bool:
    """Whether every launch has all tensors that the kernel loads, stores or updates at
    the addresses, modulo a packet, that the trace has them at (``traced_base_test``),
    asked with the host function current.  With ``views``, also the views that start where
    their tensors do (``view_base_test``).

    Where a tensor starts that the wrapper places, ``buf.as_strided(size, stride, 5)`` or
    ``a.as_strided_(size, stride, a.storage_offset() // 4)``, the trace may not know
    (see ``input_view_layout.record_view_placements``), and an unversioned AOT
    bundle launches the code for inputs at any address, that of a stage of its kernel
    with it (``unversioned_aot_holds_the_code``).  Seeds that rest on this set
    ``ConfigSpec.seeds_rest_on_addresses``: a cache of such bundles that takes the binding
    later has the seeds ranked again."""
    from ...lane_memory_order import unversioned_aot_holds_the_code
    from ...promote_output_axis import traced_base_test
    from ...promote_output_axis import view_base_test

    accesses = host_tensor_accesses(device_ir, include_atomics=True)
    if accesses is None or unversioned_aot_holds_the_code(env):
        return False
    tensors = accesses.tensors.values()
    return all(map(traced_base_test(env), tensors)) or (
        views and all(map(view_base_test(), tensors))
    )


def proven_apart(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    tensors: dict[str, torch.Tensor],
    *,
    views: bool = True,
) -> set[frozenset[str]] | None:
    """The pairs of ``tensors`` the kernel's storage rule proves apart, as
    the lowering applies it (``DeviceFunction.proven_disjoint_tensor_pairs``):
    with the facts of this binding's arguments, which its cache key holds.
    Without ``views`` two views of one storage are never apart, for an answer
    that the binding keeps when an AOT cache takes it.

    Seeds are planted with no host function current; the rule reads the
    tensors' origins from the device IR's.  ``None`` without one.
    """
    host = device_ir.host_function
    if host is None:
        return None
    with host:
        return tensor_pairs_with_proven_disjoint_storage(
            env, tensors, allow_unbound=True, views_of=device_ir if views else None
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
    """Keep row seeds off wrappers that may move their tensors at launch.

    The lowering proves placement per tensor (``record_view_placements``).
    The seed policy skips wrappers that read offsets directly, as in
    ``x.clone().as_strided(size, stride, x.storage_offset())``. An opaque
    call can also read an offset, so in its presence the seeds require
    direct arguments or whole allocations.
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


def lanes_may_reorder(
    env: CompileEnvironment, device_ir: DeviceIR, *, views: bool = True
) -> bool:
    """Whether running a thread's lanes one after another may change what
    the kernel leaves in memory: a write (a store or an atomic update) may
    land on an element that another write lands on or that a load reads.
    That is so where a tensor is written and also loaded or written again,
    where a written tensor is not proven apart from another the kernel
    loads or writes (``proven_apart``, ``views``), where a write is of no host tensor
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
    apart = proven_apart(env, device_ir, tensors, views=views)
    return apart is None or not all(
        frozenset(pair) in apart
        for pair in itertools.chain(
            itertools.product(loaded, written), itertools.combinations(written, 2)
        )
    )


#: Where an access is along one dimension: multiples of a tile's axes (by block id) and
#: of the values that are not read further (a node, a symbol), and a constant.
_Place: TypeAlias = tuple[dict[object, int], int]


#: What ``_place`` reads between a tile's index and a number.
_STEPS = (
    torch.ops.aten.add.Tensor,
    torch.ops.aten.sub.Tensor,
    torch.ops.aten.mul.Tensor,
)


class _Access(NamedTuple):
    """A load or a write of a host tensor in a root loop."""

    name: str
    places: tuple[_Place | slice, ...]
    write: bool
    # Whether it stands in a loop inside the root loop.
    repeated: bool
    # Whether it is an atomic add whose old value nobody reads.
    adds: bool


def _place(env: CompileEnvironment, index: int | torch.fx.Node) -> _Place:
    """``2 * tile.index + 1`` is ``({block id: 2}, 1)``."""
    if isinstance(index, int):
        return {}, index
    value = index.meta.get("val")
    if isinstance(value, torch.SymInt):
        # (A tile, and not its ``tile.begin``, which all of its elements share.)
        if is_block_size_index(value):
            return {env.get_block_id(value): 1}, 0
        expr = _symint_expr(value)
        if expr is not None:
            terms = expr.expand().as_coefficients_dict()
            if all(int(times) == times for times in terms.values()):
                multiples = {part: int(times) for part, times in terms.items()}
                number = multiples.pop(sympy.S.One, 0)
                return multiples, number
    elif index.target is tile_index:
        return _place(env, cast("torch.fx.Node", index.args[0]))
    elif (
        index.target in _STEPS
        and not index.kwargs
        and isinstance(tile := index.args[0], torch.fx.Node)
        and isinstance(by := index.args[1], int)
        and by
    ):
        parts, constant = _place(env, tile)
        if index.target is torch.ops.aten.mul.Tensor:
            return {part: times * by for part, times in parts.items()}, constant * by
        return parts, constant + (
            by if index.target is torch.ops.aten.add.Tensor else -by
        )
    return {index: 1}, 0


def _never_equal(first: _Place, second: _Place) -> bool:
    """Whether two places along a dimension differ in every lane and every turn: each
    access may have any value of each part."""
    (parts, constant), (others, other) = first, second
    if not parts and not others:
        # (``x[-1]`` may be ``x[2]``.)
        return constant != other and (constant < 0) == (other < 0)
    if any(
        # A number or a scalar below 0 counts from the end; an element of a tile that is
        # below 0 has no place.
        not all(isinstance(part, int) for part in place) if place else number < 0
        for place, number in (first, second)
    ):
        return False
    step = math.gcd(*parts.values(), *others.values())
    return (other - constant) % step != 0


def _one_after_the_other(first: slice, second: slice) -> bool:
    """Whether one of two slices of a dimension ends before the other one begins, as
    ``:half`` and ``half:`` do."""

    def ends_before(left: slice, right: slice) -> bool:
        stop, start = left.stop, right.start
        if isinstance(stop, int) and isinstance(start, int):
            return stop == start or 0 <= stop < start
        return stop is not None and stop is start

    return ends_before(first, second) or ends_before(second, first)


def _lanes_meet(
    left: _Access, right: _Access, lanes: set[int], tiles: set[int]
) -> bool:
    """Whether two accesses of one tensor, each element of which has its own address, may
    meet at an element in two lanes of a thread: lanes are elements of the axes
    ``lanes``, among them those of ``tiles``, the loop that holds the accesses."""
    if len(left.places) != len(right.places):
        return True
    named: set[object] = {*tiles}
    alike: set[object] = set()
    sliced = False
    for first, second in zip(left.places, right.places, strict=True):
        if isinstance(first, slice) and isinstance(second, slice):
            if _one_after_the_other(first, second):
                return False
            sliced |= first != second
            continue
        if isinstance(first, slice) or isinstance(second, slice):
            sliced = True
            continue
        if _never_equal(first, second):
            return False
        parts = first[0].keys() | second[0].keys()
        named |= parts
        if any(isinstance(part, torch.fx.Node) for part in parts):
            # (Its values may differ from lane to lane, whichever axis these are of.)
            named |= lanes
        elif len(parts) == 1 and first == second:
            alike |= parts
    return sliced or not named & lanes <= alike


def _commute(left: _Access, right: _Access, tensors: dict[str, torch.Tensor]) -> bool:
    """Whether two accesses are atomic adds of one type."""
    return (
        left.adds
        and right.adds
        and tensors[left.name].dtype == tensors[right.name].dtype
    )


def lanes_may_meet(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    grid: KernelGridFact,
    *,
    adds_meet: bool = True,
) -> bool:
    """Whether two lanes of a thread may meet at an element that one of them writes: a
    finer ``lanes_may_reorder``, which reads the places that the accesses name.

    A thread finishes a root loop before it begins the next one, so only the accesses of
    one loop count.  Two of these never meet in two lanes

    * where their tensors are proven apart (``proven_apart``),
    * where the places along one dimension always differ, as in ``x[r, 0]`` and
      ``x[r, 1]``, in ``x[2 * i]`` and ``x[2 * i + 1]``, or in ``x[r, :half]`` and
      ``x[r, half:]``,
    * where both name the element of every tile's axis in the same way, as in
      ``x[r, c] = x[r, c] + 1``: a lane meets itself alone, in the order of the program.

    The last two ask that the tensor's elements have an address each, which those of a
    view need not have.  A write in an inner loop may meet itself, in another turn
    (``x[i + step] = ...``).  Without ``adds_meet`` two atomic adds of one type to an
    element do not count: their order changes no more than the rounding of the sum.
    """
    # The heuristics are imported while ``device_ir`` still is.
    from ....device_ir import control_flow_child_graph_ids

    host = device_ir.host_function
    if host is None:
        return True
    root_of = dict(grid.graph_to_root)
    lanes = {*env.config_spec.num_threads.valid_block_ids()}
    tensors: dict[str, torch.Tensor] = {}
    accesses: dict[int, list[_Access]] = {}
    for info in device_ir.graphs:
        root = root_of.get(info.graph_id)
        if root is None:
            # The rolled form of a reduction, whose loads stand in the loop's graph too.
            continue
        for node in info.graph.nodes:
            if node.op != "call_function":
                continue
            write = node.target is language_store or node.target in ATOMIC_OPS
            if not write and node.target is not language_load:
                # (A merge of two values is kept as if it had an effect.)
                if (
                    node.target is not _tracing_ops._phi
                    and is_impure_node(node)
                    and not control_flow_child_graph_ids(node)
                ):
                    return True
                continue
            tensor, subscripts = node.args[:2]
            if not isinstance(tensor, torch.fx.Node):
                return True
            if tensor.target is not _tracing_ops._host_tensor:
                if write:
                    return True
                continue
            name, fake = tensor.args[0], tensor.meta.get("val")
            if not isinstance(name, str) or not isinstance(fake, torch.Tensor):
                return True
            tensors[name] = fake
            with host:
                places = tuple(
                    index if isinstance(index, slice) else _place(env, index)
                    for index in cast(
                        "Sequence[int | slice | torch.fx.Node]", subscripts
                    )
                    if index is not None
                )
            accesses.setdefault(root, []).append(
                _Access(
                    name,
                    places,
                    write,
                    repeated=info.graph_id != root,
                    adds=plain_relaxed_atomic_add(node) and not node.users,
                )
            )
    apart = proven_apart(env, device_ir, tensors)
    return apart is None or any(
        (left.write or right.write)
        and (left is not right or left.repeated)
        and (adds_meet or not _commute(left, right, tensors))
        and frozenset((left.name, right.name)) not in apart
        and (
            left.name != right.name
            or not env.layout_is_non_overlapping(tensors[left.name])
            or _lanes_meet(left, right, lanes, {*root.block_ids})
        )
        for root in grid.roots
        for left, right in itertools.combinations_with_replacement(
            accesses.get(root.root_graph_id, ()), 2
        )
    )
