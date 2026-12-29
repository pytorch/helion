"""End a block at once whose stores would all be masked off.

A kernel over lists of unequal length gives its tiles the longest one and masks what
a list does not have::

    for c_tile, i in hl.tile([lists, longest], block_size=[1, None]):
        c = c_tile.begin
        count = starts[c + 1] - starts[c]
        ...
        hl.store(out, [starts[c] + i.index], value, extra_mask=i.index < count)

A block whose tile lies past the end of its list computes ``value`` and stores none of
it.  It has no other effect either, so it may as well end before it starts::

    if not (tile_offset_1 < count):
        _cute_end_block()

The test is a condition on the block that holds wherever one element of a store passes
its mask (``_BlockMask.kept``): it may keep a block that stores nothing, and never ends
one that stores.  ``plan_idle_test`` writes it down behind the loop, whose body has
named what it reads by then, and ``insert_idle_tests`` puts it behind the tile's offsets
once the passes over the loop's body have run (those over the whole kernel follow).  It
does so only where the statements ahead show that every thread of the block reads the
same numbers (``_shared``), so that the threads end together or not at all.  A test of
an index that each thread has for itself does not go in: that of a flattened tile of
several axes, or that of the axis along which a block holds several tiles.

It takes a loop with stores alone: a loop that is atomic, prints or synchronizes has
other effects, and a store without a mask that the block decides is always made.  A
block of a cluster stays, since the others read its shared memory, one that takes its
tiles from a queue (a persistent ``pid_type``), and one that took tensor memory before
it knew its tile.  The emitters of whole programs may share work between blocks, so of
those the tensor-core programs alone get the test (``CuteBackend.end_root_loop``).

The kernel's config can turn it off (``cute_end_idle_blocks``, on where a config leaves
it out).  A block that has work waits for the integers of the test before it loads
anything else.  On a GB300 four launches whose lists fill their blocks take the time that
they took, within 0.5%.  The two whose lists do not take 0.44 and 0.57 of it.
"""

from __future__ import annotations

import ast
import dataclasses
import operator
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import TypeVar

import sympy
import torch

from ...language import _tracing_ops
from ...language import memory_ops
from ...language import tile_ops
from ...language import view_ops
from ..ast_extension import statement_from_string
from ..ast_read_writes import ReadWrites
from ..compile_environment import CompileEnvironment
from ..compile_environment import _symint_expr
from ..device_ir import control_flow_child_graph_ids
from ..fx_side_effects import is_impure_node
from ..indexing_strategy import scalar_index_may_be_negative
from ..source_location import SyntheticLocation
from .cute_mma_dag import MMA_DAG_CLUSTER_KEY
from .host_partial_sums import EPILOGUE
from .host_sums import PAIRED_SUM_KEY
from .pdl_coverage import holds_wait
from .pdl_ops import has_explicit_pdl
from .state import cute_codegen_state

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence
    from collections.abc import Set as AbstractSet

    from torch.fx import Node

    from ..device_function import DeviceFunction
    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo
    from ..generate_ast import GenerateAST

T = TypeVar("T")

END_BLOCK = "_cute_end_block"

_AND = (
    operator.and_,
    torch.ops.aten.bitwise_and.Tensor,
    torch.ops.aten.logical_and.default,
    torch.ops.aten.__and__.Tensor,
)
_OR = (
    operator.or_,
    torch.ops.aten.bitwise_or.Tensor,
    torch.ops.aten.logical_or.default,
    torch.ops.aten.__or__.Tensor,
)
_COMPARE: dict[object, str] = {
    getattr(getattr(torch.ops.aten, name), overload): sign
    for name, sign in (("lt", "<"), ("le", "<="), ("gt", ">"), ("ge", ">="))
    for overload in ("Tensor", "Scalar")
}
_COMPARE.update(
    {operator.lt: "<", operator.le: "<=", operator.gt: ">", operator.ge: ">="}
)
_MIRROR = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}
_ARITHMETIC: dict[object, str] = {
    operator.add: "+",
    operator.sub: "-",
    torch.ops.aten.add.Tensor: "+",
    torch.ops.aten.add.Scalar: "+",
    torch.ops.aten.sub.Tensor: "-",
    torch.ops.aten.sub.Scalar: "-",
}
_INTEGERS = (torch.int32, torch.int64)
# What a block computes its tile from without asking which thread it is.
_SHARED_CALLS = frozenset(
    {
        "cute.arch.block_idx",
        "cute.arch.grid_dim",
        "cutlass.Int32",
        "cutlass.Int64",
        "cutlass.Uint32",
        "cutlass.Uint64",
        "max",
        "min",
    }
)
# A mask of more operations than these stays unread.
_LONGEST_MASK = 100


def has_idle_blocks(device_ir: DeviceIR) -> bool:
    """Whether a block of one of the kernel's loops can tell that it stores nothing
    (``cute_end_idle_blocks`` is part of the search then)."""
    return not has_explicit_pdl() and any(
        _test(device_ir.graphs, device_ir.graphs[root], _Names(axes)) is not None
        for root, axes in zip(device_ir.root_ids, device_ir.grid_block_ids, strict=True)
    )


def may_end_idle_blocks(config: Mapping[str, object]) -> bool:
    """Whether the blocks of a launch under ``config`` may end on their own."""
    return (
        config.get("cute_end_idle_blocks", True) is True
        and config.get("pid_type", "flat") in ("flat", "xyz")
        # (It leaves a part of each tile's result to other blocks.)
        and config.get(MMA_DAG_CLUSTER_KEY, 1) in (None, 1)
    )


@dataclasses.dataclass(frozen=True)
class IdleTest:
    """The statements that end a block of one root loop where it is idle, and the
    variables of that loop and the arguments of the kernel that they read."""

    statements: tuple[ast.stmt, ...]
    needs: frozenset[str]


def plan_idle_test(codegen: GenerateAST, root: GraphInfo) -> None:
    """Write down the test of the root loop that was just generated."""
    fn = codegen.device_function
    offered = CompileEnvironment.current().config_spec.cute_idle_block_sites
    if not offered or not may_end_idle_blocks(fn.config.config):
        return
    if fn.cute_state.lanes.attention_item_group != 1:
        return  # The block takes the tile of its offset and the one behind it.
    names = _DeviceNames(codegen)
    # (These graphs hold the loops that the config splits a reduction into.)
    test = _test(codegen.codegen_graphs, root, names)
    if test is not None:
        lines = [*names.definitions, f"if not {test}:\n    {END_BLOCK}()"]
        statements = tuple(map(statement_from_string, lines))
        known = _assigned(codegen.statements_stack[-1]) | _arguments(fn)
        needs = frozenset(known & _read(statements))
        fn.cute_state.lanes.idle_tests.append(IdleTest(statements, needs))


def insert_idle_tests(fn: DeviceFunction, body: list[ast.stmt]) -> None:
    """Put the tests into the finished ``body``, each behind its tile's offsets.

    Not where the blocks of a cluster read each other's shared memory, nor where every
    block of the launch has work behind the loops: its share of a fill
    (``host_remainder_fills``), its part in the sum of partial rows
    (``host_partial_sums``)."""
    lanes = fn.cute_state.lanes
    if (
        max(lanes.simt_cluster_n, lanes.grid_cluster_n) > 1
        or fn.cute_state.tcgen05.cluster_shape is not None
        or cute_codegen_state(fn.codegen).remainder_fills
        or fn.config.get(PAIRED_SUM_KEY, "off") == EPILOGUE
    ):
        return
    for test in lanes.idle_tests:
        assigned, arguments = _assigned(body), _arguments(fn)
        if test.needs <= arguments or not test.needs <= assigned | arguments:
            continue  # The lowering keeps no such offset, or no such argument.
        reads = _read(test.statements)
        place = _behind(body, reads & assigned)
        # A block that takes tensor memory ahead of its tile gives it back at the end
        # of the program, and would keep it.
        plain = all(isinstance(s, ast.Assign) or _is_pdl(s) for s in place.ahead)
        if not (plain and all(map(_is_pdl, place.beyond))):
            continue
        if not _shared(place, test.statements):
            continue
        place.statements[place.index : place.index] = test.statements
        if holds_wait(body) and not holds_wait(place.ahead):
            # A launch that starts before the one ahead of it has finished waits for it
            # in every block: the test may read what that one writes, and the launch
            # behind this one takes both for finished once this one is.
            place.statements.insert(place.index, _pdl("wait"))


def _pdl(operation: str) -> ast.stmt:
    backend = CompileEnvironment.current().backend
    with SyntheticLocation():
        return statement_from_string(backend.pdl_instruction(operation))


def _is_pdl(statement: ast.stmt) -> bool:
    """Whether the block waits for the launch ahead of it, or lets the next one start
    (as it does when it ends), in the last blocks of the launch alone perhaps."""
    if isinstance(statement, ast.If):
        release = ast.unparse(_pdl("launch_dependents"))
        return all(
            isinstance(inner, ast.Pass) or ast.unparse(inner) == release
            for branch in _branches(statement)
            for inner in branch
        )
    return ast.unparse(statement) in {
        ast.unparse(_pdl(name)) for name in ("wait", "launch_dependents")
    }


def _assigned(statements: Iterable[ast.AST]) -> set[str]:
    """The variables that ``statements`` and the branches in them set."""
    return {
        node.id
        for statement in statements
        for node in ast.walk(statement)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }


def _arguments(fn: DeviceFunction) -> set[str]:
    """The arguments of the kernel (those that its body does not read are dropped)."""
    return {argument.name for argument in fn.arguments}


def _read(statements: Iterable[ast.AST]) -> set[str]:
    return set().union(*(ReadWrites.from_ast(s).reads for s in statements))


class _Place(NamedTuple):
    """A place in a program: ahead of ``statements[index]``."""

    statements: list[ast.stmt]
    index: int
    # What a thread runs before it comes there, the conditions under which it does, and
    # what it runs behind the branch that holds the place.
    ahead: list[ast.stmt]
    conditions: list[ast.expr]
    beyond: list[ast.stmt]


def _shared(place: _Place, statements: Sequence[ast.stmt]) -> bool:
    """Whether every thread of the block comes to ``place`` and finds the same numbers in
    ``statements`` there: nothing that these, the assignments ahead and the conditions
    are made of asks for the thread."""
    own: set[str] = set()

    def asks(node: ast.AST) -> bool:
        # (The threads load the test's integers from memory that the kernel only reads.)
        loads = node in statements
        return not own.isdisjoint(_read([node])) or any(
            ast.unparse(call.func) not in _SHARED_CALLS
            and not (
                loads
                and isinstance(call.func, ast.Attribute)
                and call.func.attr == "load"
            )
            for call in ast.walk(node)
            if isinstance(call, ast.Call)
        )

    *definitions, end = statements
    for statement in [*place.ahead, *definitions]:
        if _is_pdl(statement):
            continue
        change = own.update if asks(statement) else own.difference_update
        change(_assigned([statement]))
    assert isinstance(end, ast.If)
    return not any(map(asks, [*place.conditions, end.test]))


def _behind(statements: list[ast.stmt], names: AbstractSet[str]) -> _Place:
    """The first place in ``statements``, or in a branch of theirs, where ``names`` are
    set."""
    for index, statement in enumerate(statements):
        ahead = statements[:index]
        for branch in _branches(statement):
            if names <= _assigned([*ahead, *branch]):
                assert isinstance(statement, ast.If)
                inner = _behind(branch, names - _assigned(ahead))
                return inner._replace(
                    ahead=[*ahead, *inner.ahead],
                    conditions=[statement.test, *inner.conditions],
                    beyond=[*inner.beyond, *statements[index + 1 :]],
                )
        if names <= _assigned([*ahead, statement]):
            return _Place(statements, index + 1, [*ahead, statement], [], [])
    raise AssertionError(f"no place behind {sorted(names)}")


def _branches(statement: ast.stmt) -> Iterator[list[ast.stmt]]:
    if isinstance(statement, ast.If):
        yield statement.body
        yield statement.orelse


def _test(graphs: Sequence[GraphInfo], root: GraphInfo, names: _Names) -> str | None:
    """A condition that holds in a block of ``root`` that stores anything, or None."""
    stores = [node for node in root.graph.nodes if node.target is memory_ops.store]
    if any(
        _has_effect(node, graphs) for node in root.graph.nodes if node not in stores
    ):
        return None
    if not all(isinstance(store.args[0], torch.fx.Node) for store in stores):
        return None  # Through a bare pointer, or into several tensors.
    block = _BlockMask(names, stores)
    return block.joined("or", [block.kept(store.args[3]) for store in stores])


def _has_effect(node: Node, graphs: Sequence[GraphInfo]) -> bool:
    """Whether ``node`` does anything beside computing a value; a loop, a branch or a
    reduction does if a node inside does."""
    if inside := control_flow_child_graph_ids(node):
        return any(
            _has_effect(child, graphs)
            for graph_id in inside
            for child in graphs[graph_id].graph.nodes
        )
    # (FX keeps the ends of a graph and the carries of a loop as if they had effects.)
    return (
        node.op == "call_function"
        and node.target is not _tracing_ops._phi
        and is_impure_node(node)
    )


def _storage(tensor: torch.Tensor) -> int:
    return tensor.untyped_storage()._cdata


class _Names:
    """What the test calls the things it reads.  Before the kernel is generated there
    are no names, and whether there is a test is all that can be asked."""

    def __init__(self, axes: Iterable[int]) -> None:
        self.axes = axes

    def begin(self, block_id: int) -> str | None:
        """The first index of the block's tile along a root axis."""
        return "" if block_id in self.axes else None

    def size(self, block_id: int) -> int | None:
        """The size of a tile along that axis."""
        return 1

    def define(self, value: str) -> str:
        return ""

    def number(self, expr: sympy.Expr) -> str:
        return ""

    def tensor(self, fake: torch.Tensor) -> str:
        return ""


class _DeviceNames(_Names):
    """The names in the program that ``codegen`` generates.  ``definitions`` are the
    values that the test is made of, each computed once."""

    def __init__(self, codegen: GenerateAST) -> None:
        # (A loop inside the body leaves an empty list behind.)
        super().__init__(
            [axis for axis, loops in codegen.active_device_loops.items() if loops]
        )
        self.codegen = codegen
        self.fn = codegen.device_function
        self.definitions: list[str] = []
        self.begins: dict[int, str | None] = {}

    def begin(self, block_id: int) -> str | None:
        if block_id not in self.axes:
            return None
        if block_id not in self.begins:
            strategy = self.codegen.active_device_loops[block_id][-1].strategy
            # (A flattened tile of several axes is no rectangle: it has no first index
            # along one of them.)
            value = (
                self._value(strategy.grid_origin_var(block_id))
                if strategy.has_grid_origin(block_id)
                else None
            )
            self.begins[block_id] = (
                None if value is None else self.define(f"cutlass.Int64({value})")
            )
        return self.begins[block_id]

    def _value(self, name: str) -> str | None:
        """What the loop computes ``name`` from."""
        for statement in self.codegen.statements_stack[-1]:
            if isinstance(statement, ast.Assign):
                (target,) = statement.targets
                if isinstance(target, ast.Name) and target.id == name:
                    return ast.unparse(statement.value)
        return None

    def size(self, block_id: int) -> int | None:
        block_size = CompileEnvironment.current().block_sizes[block_id]
        size = block_size.from_config(self.fn.config)
        return size if isinstance(size, int) else None

    def define(self, value: str) -> str:
        name = self.fn.new_var("idle", dce=True)
        self.definitions.append(f"{name} = {value}")
        return name

    def number(self, expr: sympy.Expr) -> str:
        return self.fn.sympy_expr(expr)

    def tensor(self, fake: torch.Tensor) -> str:
        return self.fn.tensor_arg(fake).name


class _BlockMask:
    """What a whole block can tell of the masks of its stores, as device code."""

    def __init__(self, names: _Names, stores: Sequence[Node]) -> None:
        self.names = names
        self.stored = {_storage(_node(store.args[0]).meta["val"]) for store in stores}
        self.masks: dict[Node, str | None] = {}
        self.scalars: dict[Node, str | None] = {}
        self.ranges: dict[Node, tuple[str, str] | None] = {}

    def _once(
        self, known: dict[Node, T | None], node: Node, read: Callable[[Node], T | None]
    ) -> T | None:
        """What ``read`` makes of ``node``, however often the masks name it."""
        if node not in known:
            known[node] = None
            read_so_far = len(self.masks) + len(self.scalars) + len(self.ranges)
            if read_so_far <= _LONGEST_MASK:
                known[node] = read(node)
        return known[node]

    def joined(self, word: str, parts: Sequence[str | None]) -> str | None:
        """One condition out of ``parts``, or None: there are none, or the block cannot
        tell one of them.  (Two at a time, each with a name: the time that the DSL
        takes for one long expression grows exponentially.)"""
        if not parts or None in parts:
            return None
        whole, *others = dict.fromkeys(parts)
        for part in others:
            whole = self.names.define(f"{whole} {word} {part}")
        return whole

    def kept(self, mask: object) -> str | None:
        """A condition that holds where one element of ``mask`` is true, or None:
        the block cannot tell."""
        if not isinstance(mask, torch.fx.Node) or mask.op != "call_function":
            return None
        return self._once(self.masks, mask, self._kept)

    def _kept(self, mask: Node) -> str | None:
        value = mask.meta["val"]
        if not isinstance(value, torch.Tensor):
            return None
        if value.ndim == 0:
            return self.scalar(mask)
        if mask.target in _AND:
            parts = [self.kept(part) for part in mask.args[:2]]
            return self.joined("and", [part for part in parts if part is not None])
        if mask.target in _OR:
            return self.joined("or", [self.kept(part) for part in mask.args[:2]])
        if _adds_dims(mask):
            return self.kept(mask.args[0])
        sign = _COMPARE.get(mask.target)
        if sign is None or mask.kwargs:
            return None
        left, right = mask.args
        dtype = _promoted(left, right)
        for index, bound, way in ((left, right, sign), (right, left, _MIRROR[sign])):
            ends = self.ends(index)
            limit = None if ends is None else self.operand(bound, dtype)
            if ends is None or limit is None:
                continue
            first, last = ends
            # (An upper bound keeps the first element if any, a lower one the last.)
            end = first if way in ("<", "<=") else last
            test = self.names.define(f"{end} {way} {limit}")
            if _node(index).target is tile_ops.tile_index:
                return test
            # A sum that wraps inside the tile does not grow along it.
            return self.joined("or", [test, self.names.define(f"{last} < {first}")])
        return None

    def ends(self, index: object) -> tuple[str, str] | None:
        """The first and the last element of an index that grows along one tile: the
        tile's own, or that with an integer of the block added to it."""
        if not isinstance(index, torch.fx.Node) or not _is_integer(index):
            return None
        return self._once(self.ranges, index, self._ends)

    def _ends(self, index: Node) -> tuple[str, str] | None:
        if index.target is tile_ops.tile_index:
            tile = _node(index.args[0]).meta["val"]
            block_id = CompileEnvironment.current().get_block_id(tile)
            if block_id is None or (begin := self.names.begin(block_id)) is None:
                return None
            size = self.names.size(block_id)
            return None if size is None else (begin, f"{begin} + {size - 1}")
        if _ARITHMETIC.get(index.target) != "+" or index.kwargs:
            return None
        for part, other in (index.args[:2], index.args[1::-1]):
            ends = self.ends(part)
            added = None if ends is None else self.scalar(other)
            if ends is None or added is None:
                continue
            dtype = index.meta["val"].dtype
            first, last = (self.computed(dtype, end, "+", added) for end in ends)
            return self.names.define(first), self.names.define(last)
        return None

    def scalar(self, value: object) -> str | None:
        """The name of an integer (as ``cutlass.Int64``) or a Boolean that the whole
        block shares, a number's text, or None."""
        if type(value) is int:
            return str(value)
        if not isinstance(value, torch.fx.Node):
            return None
        return self._once(self.scalars, value, self._scalar)

    def _scalar(self, node: Node) -> str | None:
        value = node.meta["val"]
        if isinstance(value, (int, torch.SymInt)) and not isinstance(value, bool):
            expr = value if isinstance(value, int) else _symint_expr(value)
            number = self.names.number(sympy.sympify(expr))
            return self.names.define(f"cutlass.Int64({number})")
        if not isinstance(value, torch.Tensor) or value.ndim or node.kwargs:
            return None
        if node.target is memory_ops.load:
            return self._load(node)
        if node.target in _AND or node.target in _OR:
            if value.dtype != torch.bool:
                return None
            word = "and" if node.target in _AND else "or"
            return self.joined(word, [self.scalar(part) for part in node.args[:2]])
        compared = _COMPARE.get(node.target)
        sign = compared or _ARITHMETIC.get(node.target)
        if sign is None or not all(map(_is_integer, node.args[:2])):
            return None
        dtype = _promoted(*node.args[:2])
        if dtype != torch.int64 and any(map(_is_number, node.args[:2])):
            # The kernel computes an int32 element beside a loop's index or an argument
            # in 64 bits, and goes on with that (KNOWN_GAPS.md,
            # integer-element-with-a-symbolic-int-computed-in-int64).
            return None
        left, right = (self.operand(part, dtype) for part in node.args[:2])
        if left is None or right is None:
            return None
        if compared is not None:
            return self.names.define(f"{left} {sign} {right}")
        return self.names.define(self.computed(dtype, left, sign, right))

    def operand(self, value: object, dtype: torch.dtype) -> str | None:
        """``scalar(value)`` as an operation in ``dtype`` takes it: the kernel narrows a
        wider integer first."""
        text = self.scalar(value)
        if text is None or dtype == torch.int64:
            return text
        if type(value) is int:
            return text if -(2**31) <= value < 2**31 else None
        return f"cutlass.Int64(cutlass.Int32({text}))"

    def computed(self, dtype: torch.dtype, left: str, sign: str, right: str) -> str:
        """A sum or a difference in the width in which the kernel computes it: an
        ``int32`` one wraps."""
        if dtype == torch.int64:
            return f"{left} {sign} {right}"
        return f"cutlass.Int64(cutlass.Int32({left}) {sign} cutlass.Int32({right}))"

    def _load(self, node: Node) -> str | None:
        """An element of a tensor that the block only reads, at an index that the
        block sets.  The kernel loads the same one anyway: it has no mask."""
        tensor, index, mask = node.args[:3]
        if (
            mask is not None
            or not isinstance(tensor, torch.fx.Node)
            or tensor.target is not _tracing_ops._host_tensor
            or not isinstance(index, (list, tuple))
        ):
            return None
        fake = tensor.meta["val"]
        if fake.dtype not in _INTEGERS or _storage(fake) in self.stored:
            return None
        env = CompileEnvironment.current()
        name = self.names.tensor(fake)
        address = [f"{name}.iterator"]
        for dim, item in enumerate(index):
            if env.known_equal(fake.shape[dim], 1):
                continue  # The kernel reads the one element there is at any index.
            place = item.meta["val"] if isinstance(item, torch.fx.Node) else item
            if isinstance(place, torch.SymInt):
                if scalar_index_may_be_negative(place):
                    return None
            elif type(place) is not int or place < 0:
                return None
            if (text := self.scalar(item)) is None:
                return None
            address.append(f"{text} * cutlass.Int64({name}.layout.stride[{dim}])")
        return self.names.define(f"cutlass.Int64(({' + '.join(address)}).load())")


def _node(value: object) -> Node:
    assert isinstance(value, torch.fx.Node)
    return value


def _promoted(*operands: object) -> torch.dtype:
    """The dtype in which the kernel compares two integers: a number takes that of the
    tensor beside it, and a tensor without dims that of one that has some."""
    values = [
        value.meta["val"] if isinstance(value, torch.fx.Node) else value
        for value in operands
    ]
    tensors = [value for value in values if isinstance(value, torch.Tensor)]
    leading = [tensor for tensor in tensors if tensor.ndim] or tensors
    wide = any(tensor.dtype != torch.int32 for tensor in leading)
    return torch.int64 if wide else torch.int32


def _is_number(value: object) -> bool:
    """Whether an operand is a number that the kernel computes, no literal."""
    return isinstance(value, torch.fx.Node) and not isinstance(
        value.meta["val"], torch.Tensor
    )


def _is_integer(value: object) -> bool:
    """Whether an operand is an integer (a comparison of floats is not looked at)."""
    if isinstance(value, torch.fx.Node):
        value = value.meta["val"]
    if isinstance(value, torch.Tensor):
        return value.dtype in _INTEGERS
    return isinstance(value, (int, torch.SymInt)) and not isinstance(value, bool)


def _adds_dims(node: Node) -> bool:
    """Whether ``node`` is ``mask[:, None]``, a view with the same elements."""
    if node.target is torch.ops.aten.unsqueeze.default:
        return True
    if node.target is not view_ops.subscript:
        return False
    index = node.args[1]
    return isinstance(index, (list, tuple)) and all(
        item is None or item == slice(None) for item in index
    )
