"""Which stores of a loop the program orders, read from the traced graphs.

Two iterations of a device loop can store one element.  The program orders them
if it sets the size of the loop's tiles.  If the config picks the size, up to the
whole loop in one tile, two elements of the loop can be in one tile, and nothing
orders the elements of a tile.  Then only what belongs to the tile is ordered::

    for j in hl.tile(n):
        x[starts[r] + j.index] = v[j]  # an element each: not ordered
        y[rows[:]] = v[j].amax(-1)  # each tile stores again: ordered
        z[rows[j.begin]] = v[j.end - 1]  # one store for a tile: ordered

An element also stays behind an earlier one, whatever the size is, if its store
is another one, or the one of a later iteration of a loop inside.  The barrier
pass compares two statements, and the iterations of a ``for`` loop inside, by
themselves.  It does not see the two stores of a loop inside as two, nor the
iterations of a ``while`` loop: both count as ordered here.

``mark_unordered_stores`` gives each loop of the program, on its ``for``
statement, the tensors whose stores need no order between its iterations
(``HELION_UNORDERED_STORES_ATTR``).  The barrier pass orders the others where it
cannot tell from the addresses that they never meet (``lane_loops/barriers.py``).
The generated code does not tell an element's index from a tile's begin, a value
that a loop carries from a constant, or a test of the program from a tile's mask.
The graphs do.  What this module does not know belongs to the tile.
"""

from __future__ import annotations

import ast
import functools
import operator
from typing import TYPE_CHECKING
from typing import cast

import torch

from ...language import _tracing_ops
from ...language import creation_ops
from ...language import memory_ops
from ...language import tile_ops
from ...language import view_ops
from ...language.atomic_ops import ATOMIC_OPS
from ..ast_read_writes import HELION_UNORDERED_STORES_ATTR
from ..compile_environment import CompileEnvironment
from ..compile_environment import LoopSpecBlockSizeSource
from ..device_function import TensorArg
from ..device_ir import IfGraphInfo
from ..device_ir import ReductionLoopGraphInfo
from ..device_ir import control_flow_child_graph_ids
from ..device_ir import control_flow_parent_entries
from ..host_function import HostFunction
from ..inductor_lowering import ReductionLowering
from ..literal_dims import MATMUL_TARGETS
from ..rebound_dims import VIEW_TARGETS
from ..tile_dependency import loop_carried
from ..variable_origin import BlockSizeOrigin

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Sequence

    from ..device_ir import ForLoopGraphInfo
    from ..device_ir import GraphInfo
    from ..inductor_lowering import CodegenState
    from ..tile_strategy import DeviceLoopState

# What a value depends on in a loop: the index of an element of its tile, or the
# tile itself (its begin or size, all of its elements, the iterations before it).
_ELEMENT = frozenset({"element"})
_TILE = frozenset({"tile"})
_NONE: frozenset[str] = frozenset()

# Operations whose first argument gives the value; the others are sizes or dims.
_SAME_VALUE = frozenset(
    {
        _tracing_ops._new_var,
        _tracing_ops._mask_to,
        torch.ops.aten.expand.default,
        torch.ops.aten.permute.default,
        torch.ops.aten.transpose.int,
        torch.ops.aten.unsqueeze.default,
    }
)
# The same values in other dims, in the same order.
_RESHAPES = VIEW_TARGETS | {
    torch.ops.aten.squeeze.default,
    torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.dims,
}
# Operations whose second argument is one number for all elements.
_FULL = frozenset({creation_ops.full, torch.ops.aten.full.default})
# Operations on the elements that lie at one position.  ``operator.add`` gives the
# index of an epilogue's piece of a tile.
_ELEMENTWISE = frozenset(
    {
        operator.add,
        _tracing_ops._and,
        _tracing_ops._or,
        _tracing_ops._not,
        _tracing_ops._phi,
        torch.ops.prims.convert_element_type.default,
    }
)


def mark_unordered_stores(
    graph_info: ForLoopGraphInfo, state: CodegenState, device_loop: DeviceLoopState
) -> None:
    """Give each ``for`` statement of the loop ``graph_info`` its unordered stores.

    The analysis runs when the barrier pass first asks for it.
    """
    blocks = {name: block for block, name in device_loop.strategy.offset_vars.items()}
    function = state.device_function

    def names(find: Callable[[], set[int]]) -> set[str]:
        free = find()
        return {
            argument.name
            for argument in function.arguments
            if isinstance(argument, TensorArg) and _storage(argument.fake_value) in free
        }

    for loop in device_loop.loop_headers():
        name = loop.target.id if isinstance(loop.target, ast.Name) else None
        # A flattened loop walks the elements of all blocks.
        walked = [blocks[name]] if name in blocks else device_loop.block_ids
        find = functools.cache(
            functools.partial(
                unordered_stores, graph_info, state.codegen.codegen_graphs, walked
            )
        )
        marked = functools.partial(names, find)
        setattr(loop, HELION_UNORDERED_STORES_ATTR, marked)


def unordered_stores(
    loop: ForLoopGraphInfo, graphs: Sequence[GraphInfo], blocks: Collection[int]
) -> set[int]:
    """The storages whose stores need no order between the iterations of ``loop`` over ``blocks``.

    All their stores in the loop write one number.  Or they do the same in every
    iteration or, if the config picks the tiles, depend on the iteration through
    the index of an element only, and no loop inside orders them
    (``_Body.ordered_inside``).  The chunks of a rolled reduction are one
    statement of a tile, whose elements are stored in no order.
    """
    body = _Body(loop, graphs, blocks)
    if isinstance(loop, ReductionLoopGraphInfo):
        return {storage for storage in map(_target, body.stores) if storage is not None}
    tuned = all(map(_can_be_one_tile, blocks))
    stores: dict[int, list[torch.fx.Node]] = {}
    for store in body.stores:
        if (storage := _target(store)) is not None:
            stores.setdefault(storage, []).append(store)
    free: set[int] = set()
    for storage, writers in stores.items():
        if {storage, None} & body.updated:
            continue
        numbers = {_number(store) for store in writers}
        if len(numbers) == 1 and None not in numbers:
            free.add(storage)
            continue
        if body.ordered_inside(writers):
            continue
        found = _NONE.union(*map(body.store, writers))
        if found <= (_ELEMENT if tuned else _NONE):
            free.add(storage)
    return free


def _can_be_one_tile(block_id: int) -> bool:
    """Whether the program lets a config walk the loop over ``block_id`` in one tile."""
    env = CompileEnvironment.current()
    block = env.block_sizes[block_id]
    if not isinstance(block.block_size_source, LoopSpecBlockSizeSource):
        return False
    spec = env.config_spec.block_sizes.block_id_lookup(block_id)
    if spec.registered_bounds is not None:
        return isinstance(block.size, int) and block.size <= spec.registered_bounds[1]
    # A block without a size belongs to loops of different lengths: none of them
    # tells the most that it can be, so the program counts as setting it.  A
    # jagged tile and one between loaded bounds have no size either, but theirs
    # is searched like any other (``data_dependent``).
    return block.size is not None or spec.data_dependent


def _storage(tensor: torch.Tensor) -> int:
    return tensor.untyped_storage()._cdata


def _target(node: torch.fx.Node) -> int | None:
    """The storage that the store, load or atomic ``node`` accesses; None if it is not known."""
    tensor = node.args[0]
    value = tensor.meta.get("val") if isinstance(tensor, torch.fx.Node) else None
    return _storage(value) if isinstance(value, torch.Tensor) else None


def _number(store: torch.fx.Node) -> tuple[str, object] | None:
    """The number that ``store`` writes everywhere, as text, and its type; None for any other value."""
    value = store.args[2]
    while isinstance(value, torch.fx.Node) and (
        value.target in (_SAME_VALUE | _RESHAPES) - {_tracing_ops._mask_to}
        or value.target is view_ops.subscript
    ):
        value = value.args[0]
    dtype: object = None
    if isinstance(value, torch.fx.Node) and value.target in _FULL:
        dtype = value.meta["val"].dtype
        value = value.args[1]
    return (repr(value), dtype) if isinstance(value, (bool, int, float)) else None


def _shared_size(product: torch.fx.Node) -> object:
    """The size of the dim that the two matrices of ``product`` share."""
    added = product.target in (
        torch.ops.aten.addmm.default,
        torch.ops.aten.baddbmm.default,
    )
    first = product.args[1 if added else 0]
    assert isinstance(first, torch.fx.Node)
    return first.meta["val"].size(-1)


class _Body:
    """The graphs that an iteration of ``loop`` runs, and what each value in them depends on in the loop over ``blocks``."""

    def __init__(
        self,
        loop: ForLoopGraphInfo,
        graphs: Sequence[GraphInfo],
        blocks: Collection[int],
    ) -> None:
        self._env = CompileEnvironment.current()
        self._blocks = set(map(self._env.canonical_block_id, blocks))
        self._graphs = {info.graph_id: info for info in reversed(graphs)}
        self._root = self._graphs[loop.graph_id].graph
        self._carried = loop_carried(graphs)
        entry = control_flow_parent_entries(graphs).get(loop.graph_id)
        # The call that runs each graph, and the graphs by it.
        self._calls: dict[torch.fx.Graph, torch.fx.Node] = {}
        if entry is not None:
            self._calls[self._root] = entry[0]
        self._ids = {self._root: loop.graph_id}
        nodes: list[torch.fx.Node] = []
        pending = [loop.graph_id]
        while pending:
            graph = self._graphs[pending.pop()].graph
            nodes.extend(graph.nodes)
            for node in graph.nodes:
                for child in control_flow_child_graph_ids(node):
                    inner = self._graphs[child].graph
                    if inner not in self._ids:
                        self._calls[inner] = node
                        self._ids[inner] = child
                        pending.append(child)
        self.stores = [node for node in nodes if node.target is memory_ops.store]
        # The storages of the atomics, and of all writes; None for an unknown one.
        self.updated = {_target(node) for node in nodes if node.target in ATOMIC_OPS}
        self._written = self.updated | set(map(_target, self.stores))
        # The least solution: the value of an inner loop's variable depends on
        # what its iterations make of it.
        self._known = dict.fromkeys(nodes, _NONE)
        changed = True
        while changed:
            changed = False
            for node in nodes:
                found = self._known[node] | self._node(node)
                if found != self._known[node]:
                    self._known[node] = found
                    changed = True

    def store(self, node: torch.fx.Node) -> frozenset[str]:
        """What the address, the value and the presence of the store ``node`` depend on."""
        _tensor, index, value, *mask = node.args
        found = self._index(index) | self._of((value, mask))
        return found.union(*map(self._control, self._around(node)))

    def _around(self, node: torch.fx.Node) -> list[torch.fx.Node]:
        """The calls of the branches and loops around ``node`` in the body, innermost first."""
        calls: list[torch.fx.Node] = []
        while node.graph is not self._root:
            node = self._calls[node.graph]
            calls.append(node)
        return calls

    def ordered_inside(self, stores: Sequence[torch.fx.Node]) -> bool:
        """Whether a ``while`` loop in the body runs one of ``stores``, or a ``for`` loop in it two of them.

        The pieces of a store that ``epilogue_subtile`` splits are one.
        """
        seen: dict[torch.fx.Node, object] = {}
        for store in stores:
            around = self._around(store)
            if any(call.target is _tracing_ops._while_loop for call in around):
                return True
            loops = [call for call in around if call.target is not _tracing_ops._if]
            piece = store.meta.get("epilogue_subtile_group_id", store)
            if loops and seen.setdefault(loops[-1], piece) != piece:
                return True
        return False

    def _control(self, call: torch.fx.Node) -> frozenset[str]:
        """The dependence of a branch's test, or of the bounds or condition of a loop."""
        if call.target is _tracing_ops._if:
            return self._of(call.args[0])
        if call.target is _tracing_ops._while_loop:
            return self._outputs(cast("int", call.args[0]))
        return self._of((*call.args[1:3], *call.args[4:]))

    def _outputs(self, graph_id: int, index: int | None = None) -> frozenset[str]:
        """The dependence of output ``index`` of a graph, or of all of them."""
        (output,) = self._graphs[graph_id].graph.find_nodes(op="output")
        values = cast("Sequence[object]", output.args[0])
        return self._of(values if index is None else values[index])

    def _result(self, call: torch.fx.Node, index: int) -> frozenset[str]:
        """The dependence of result ``index`` of a branch or loop: what a side or the last iteration leaves, and which one that is."""
        found = self._control(call)
        if call.target is not _tracing_ops._if:
            body = 1 if call.target is _tracing_ops._while_loop else 0
            return found | self._outputs(cast("int", call.args[body]), index)
        info = self._graphs[cast("int", call.args[1])]
        assert isinstance(info, IfGraphInfo)
        source = info.result_source(call, index)
        if isinstance(source, tuple):
            return found | self._outputs(*source)
        return found | self._of(source)

    def _updates(self, call: torch.fx.Node, initial: object) -> frozenset[str]:
        """The dependence of what the iterations of the loop ``call`` make of ``initial``, a value from ahead of it."""
        body = 1 if call.target is _tracing_ops._while_loop else 0
        return _NONE.union(
            *(
                self._outputs(cast("int", call.args[body]), cast("int", user.args[1]))
                for user in call.users
                if user.target is operator.getitem
                and any(
                    phi.target is _tracing_ops._phi and phi.args[0] is initial
                    for phi in user.users
                )
            )
        )

    def _own(self, value: object) -> bool:
        """Whether ``value`` is the size, the begin, the end or the number of a tile of the loop."""
        block = self._env.resolve_block_id(value)
        return block is not None and self._env.canonical_block_id(block) in self._blocks

    def _own_dims(self, value: object) -> int:
        """The number of dims of ``value`` that hold elements of the loop's tile."""
        if not isinstance(value, torch.Tensor):
            return 0
        return sum(bool(self._of(size)) for size in value.shape)

    @staticmethod
    def _long_dims(value: object) -> list[object]:
        """The sizes of the dims of ``value`` that are not one."""
        assert isinstance(value, torch.Tensor)
        sizes = [
            _tracing_ops._val_to_sympy(size) if isinstance(size, torch.SymInt) else size
            for size in value.shape
        ]
        return [size for size in sizes if size != 1]

    def _of(self, value: object) -> frozenset[str]:
        """What ``value``, an argument of a node, depends on."""
        if isinstance(value, torch.fx.Node):
            return self._known[value]
        if isinstance(value, slice):
            return self._of((value.start, value.stop, value.step))
        if isinstance(value, (list, tuple)):
            return _NONE.union(*map(self._of, value))
        if isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            symbols = _tracing_ops._val_to_sympy(value).free_symbols
            return _TILE if any(map(self._own, symbols)) else _NONE
        return _NONE

    def _index(self, index: object) -> frozenset[str]:
        """The dependence of a subscript, in which a tile's size stands for the elements of the tile."""
        if isinstance(index, (list, tuple)):
            return _NONE.union(*map(self._index, index))
        value = index.meta.get("val") if isinstance(index, torch.fx.Node) else index
        if isinstance(value, torch.SymInt) and self._own(value):
            origin = HostFunction.current().expr_to_origin.get(
                _tracing_ops._val_to_sympy(value)
            )
            size = origin is not None and isinstance(origin.origin, BlockSizeOrigin)
            return _ELEMENT if size else _TILE
        return self._of(index)

    def _node(self, node: torch.fx.Node) -> frozenset[str]:
        if node.op == "output":
            return _NONE
        if node.op == "placeholder":
            return self._placeholder(node)
        target, value = node.target, node.meta.get("val")
        if target is torch.ops.aten.sym_size.int:
            return self._of(value)
        if isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            return self._of(value) or self._of((*node.args, *node.kwargs.values()))
        if target in (_tracing_ops._host_tensor, _tracing_ops._constant_tensor):
            return _NONE
        if target is tile_ops.tile_index:
            tile = node.args[0]
            assert isinstance(tile, torch.fx.Node)
            return _ELEMENT if self._own(tile.meta["val"]) else _NONE
        if target in _FULL:
            return self._of(node.args[1])
        if target in _SAME_VALUE:
            return self._of(node.args[0])
        if target is view_ops.subscript or target in _RESHAPES:
            # A dim with the elements of the tile that is cut or merged gives a
            # value that depends on the tile's size.
            source = cast("torch.fx.Node", node.args[0])
            before = source.meta.get("val")
            if (self._own_dims(before) or self._own_dims(value)) and (
                self._long_dims(before) != self._long_dims(value)
            ):
                return _TILE
            index = node.args[1] if target is view_ops.subscript else None
            return self._of(source) | self._index(index)
        if target is memory_ops.load:
            storage = _target(node)
            if storage is None or {storage, None} & self._written:
                return _TILE
            # The source can be a value of the kernel, such as ``j.index``.
            return self._index(node.args[1]) | self._of([node.args[0], *node.args[2:]])
        source = node.args[0] if node.args else None
        if target is operator.getitem and isinstance(source, torch.fx.Node):
            if control_flow_child_graph_ids(source):
                return self._result(source, cast("int", node.args[1]))
            return self._of(source)
        operands = self._of((*node.args, *node.kwargs.values()))
        if target in _ELEMENTWISE or (
            isinstance(target, torch._ops.OpOverload)
            and torch.Tag.pointwise in target.tags
        ):
            return operands
        inputs = [argument.meta.get("val") for argument in node.all_input_nodes]
        if target in MATMUL_TARGETS or isinstance(
            node.meta.get("lowering"), ReductionLowering
        ):
            # It reduces over the tile if it loses a dim with the tile's elements, or
            # if the two matrices share one: ``v[j, j] @ v[j, j]`` keeps two of them.
            left = self._own_dims(value)
            if all(self._own_dims(argument) <= left for argument in inputs) and not (
                target in MATMUL_TARGETS and self._of(_shared_size(node))
            ):
                return operands
        # Even of equal elements it can tell how many there are, as a sum does: the
        # last tile can be a part of one.
        known = isinstance(target, torch._ops.OpOverload) and (
            torch.Tag.nondeterministic_seeded not in target.tags
        )
        elements = any(map(self._own_dims, (value, *inputs)))
        return _NONE if known and not operands and not elements else _TILE

    def _placeholder(self, node: torch.fx.Node) -> frozenset[str]:
        """The dependence of an input of a graph: of what the call hands over, and of what the iterations of an inner loop make of it."""
        call = self._calls.get(node.graph)
        if call is None:
            return _TILE
        position = list(node.graph.find_nodes(op="placeholder")).index(node)
        graph_id = self._ids[node.graph]
        if call.target is _tracing_ops._while_loop:
            slot = 2
        else:
            other = call.target is _tracing_ops._if and graph_id == call.args[2]
            slot = 4 if other else 3
        outer = cast("Sequence[object]", call.args[slot])[position]
        if node.graph is self._root:
            # The value from ahead of the loop, unless an iteration leaves another.
            return _TILE if outer in self._carried.get(graph_id, ()) else _NONE
        if call.target is _tracing_ops._if:
            return self._of(outer)
        return self._of(outer) | self._updates(call, outer)
