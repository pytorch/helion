"""Which device loops the threads of a CTA run a different number of times (CuTe).

A block-wide barrier (``cute.arch.sync_threads()``) hangs in a loop that some threads
run more often than others::

    for c in hl.tile(8):
        n = ids[i] * 0
        if c.index == 1:
            n = n + 2
        for _ in hl.grid(n):  # twice on thread 1, never on the others
            ...

A thread holds one element of a tile, so the length differs by thread if it depends on
an element (``hl.grid(ids[c])``), or on which one it is, as here.  A combination of all
elements, as ``ids[c].amax(-1)``, is the same on every thread.

What the length depends on beside that, such as memory that another CTA writes, is
taken for the same on all threads.  A sum for a bound is taken for one that does not
wrap: ``hl.tile(ids[c], ids[c] + 4)`` is right for every place in a tensor.
"""

from __future__ import annotations

import collections
import operator
import re
import struct
from types import MappingProxyType
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

import sympy
import torch

from ...language import _tracing_ops
from ...language import memory_ops
from ...language._gelu_tanh_approx import _gelu_erf
from ...language._gelu_tanh_approx import _gelu_tanh_approx
from ...language._rounded_ops import _div_rn
from ...language._rounded_ops import _mul_rn
from ...language.atomic_ops import ATOMIC_OPS
from ...language.inline_asm_ops import inline_asm_elementwise
from ...language.quantized_ops import float4_e2m1fn_x2_to_float32
from ...language.tile_ops import tile_index
from ...language.view_ops import subscript
from ..compile_environment import CompileEnvironment
from ..device_ir import ForLoopGraphInfo
from ..device_ir import ReductionLoopGraphInfo
from ..device_ir import control_flow_child_graph_ids
from ..fx_side_effects import is_impure_node
from ..host_function import HostFunction
from ..indexing_strategy import is_block_size_index
from ..inductor_lowering import SympyExprLowering
from ..inductor_lowering import config_scalar_value
from ..loop_dependency_checker import flat_offset_loads
from ..loop_dependency_checker import memory_effects
from ..utils import dim_subscripts
from ..variable_origin import GridOrigin
from ..variable_origin import TileCountOrigin
from .block_uniform import loads_none_of
from .block_uniform import may_load_from
from .block_uniform import written_tensors
from .dependence import FULL
from .dependence import RESHAPES
from .dependence import SAME_VALUE
from .dependence import Dependence
from .dependence import is_elementwise
from .dependence import long_dims
from .pure_lane_packets import is_pure_scalar_assembly
from .state import cute_codegen_state
from .tile_packing import packed_grid_block

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Hashable
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence
    from collections.abc import Set as AbstractSet

    from ..device_function import DeviceFunction
    from ..device_ir import GraphInfo
    from ..generate_ast import GenerateAST

# What a value can depend on (``_Values``).
_Fact = int | str | torch.fx.Node | None
# Of a value that is another one on each thread.
_THREAD = "thread"
# The registers that all threads of a CTA read alike.
_SHARED_REGISTERS = re.compile(r"%(?:n?ctaid|ntid)\.[xyz]\b")
_ADD = frozenset({operator.add, torch.ops.aten.add.Tensor, torch.ops.aten.add.Scalar})
_SUB = frozenset({operator.sub, torch.ops.aten.sub.Tensor, torch.ops.aten.sub.Scalar})
_MUL = frozenset({operator.mul, torch.ops.aten.mul.Tensor, torch.ops.aten.mul.Scalar})
_LOADS = flat_offset_loads() | {memory_ops.load}
# Operations in which each thread works on its own element, beside those of
# ``dependence.py``.
_OWN_ELEMENT = (
    _LOADS
    | ATOMIC_OPS
    | SAME_VALUE
    | {
        memory_ops.store,
        subscript,
        # One of several results.
        operator.getitem,
        float4_e2m1fn_x2_to_float32,
        _gelu_erf,
        _gelu_tanh_approx,
        _mul_rn,
        _div_rn,
        torch.ops.aten.alias.default,
        torch.ops.aten.detach.default,
        torch.ops.aten.view.dtype,
    }
)


class DivergentCalls(NamedTuple):
    """What ``divergent_loops`` and ``divergent_branches`` give, and the branches and loops
    that make ``another_barrier_can_hang`` true."""

    loops: frozenset[torch.fx.Node] = frozenset()
    branches: frozenset[torch.fx.Node] = frozenset()
    holding: frozenset[torch.fx.Node] = frozenset()
    # What ``elements_beside_dims`` gives.
    elements: Mapping[torch.fx.Node, frozenset[int]] = MappingProxyType({})


class BarrierControl(NamedTuple):
    # Loads of possibly written memory that control each call, by call id.
    reads: dict[int, frozenset[torch.fx.Node]]
    # No extra index waits in graphs controlled by one of those calls.
    conditional: frozenset[torch.fx.Graph]
    # Even a wait outside these graphs might hang, as in a polling loop.
    holding: bool


def barrier_control(codegen: GenerateAST) -> BarrierControl:
    """Recheck which conditions depend on storage facts that the launcher
    does not enforce. Keep the binding's proof for selecting lowerings.
    """
    from .view_ops import launch_storage_proof

    state = cute_codegen_state(codegen)
    if state.barrier_control is None:
        proof = launch_storage_proof()
        if proof is None or len(codegen.codegen_graphs) == 1:
            state.barrier_control = BarrierControl({}, frozenset(), False)
        else:
            values = _Values(codegen.codegen_graphs, codegen.device_function, proof)
            state.barrier_control = values.barrier_control()
    return state.barrier_control


def divergent_loops(codegen: GenerateAST) -> frozenset[torch.fx.Node]:
    """The calls of the loops that the threads of a CTA run a different number of times."""
    return _divergent_calls(codegen).loops


def divergent_branches(codegen: GenerateAST) -> frozenset[torch.fx.Node]:
    """The calls of the branches and ``while`` loops that the tiles that a CTA runs side by side (``tile_packing.py``) may take differently.

    Those are the ones on the place of a tile, as ``if ids[row.begin] > 1``, or on a value
    that can be another one on each thread, such as its number.  One on an element of a
    tile is not among them (KNOWN_GAPS.md,
    cute-cross-thread-reduction-under-a-per-thread-branch).
    """
    return _divergent_calls(codegen).branches


def another_barrier_can_hang(codegen: GenerateAST, root: int | None = None) -> bool:
    """Whether a barrier that the kernel can do without might hang it, or with ``root`` one
    in the root loop at this place in the kernel.

    - ``while hl.atomic_cas(lock, [row], 0, 1) == 1: pass`` takes a lock: a ``while``
      loop that reads, again in each iteration, memory that the kernel writes may wait
      for another thread.  With a barrier ahead of its release, the thread that holds the
      lock waits for the others at the barrier, and they wait for the lock.
    - Two threads may load different lengths for a ``for`` loop from such memory.
    - Threads combine values, as in a sum over a warp, in a branch or a loop that others
      skip.  Those wait at a barrier behind it, and the sum waits for them.  An operation
      that ``_combined`` does not know counts as one.

    A barrier in a root loop meets only what a block runs with it.  In a flat launch that
    is the loop alone.  A block of a persistent launch goes through the root loops of a
    phase one after the other, and a thread that skips a sum in one waits at a barrier in
    the next.  Between two phases all threads wait for each other anyway.
    """
    holding = _divergent_calls(codegen).holding
    if root is None or not holding:
        return bool(holding)
    roots = [root]
    if str(codegen.device_function.config.get("pid_type", "flat")) != "flat":
        phases = codegen.host_function.device_ir.phases
        roots = next(phase.roots for phase in phases if root in phase.roots)
    return not _roots_that_hold(codegen).isdisjoint(roots)


def _roots_that_hold(codegen: GenerateAST) -> frozenset[int]:
    """The places in the kernel of the root loops that run one of the ``holding`` calls."""
    state = cute_codegen_state(codegen)
    if state.roots_that_hold is None:
        holding = _divergent_calls(codegen).holding
        # (As ``Dependence`` finds a graph by its id.)
        graphs = {info.graph_id: info for info in reversed(codegen.codegen_graphs)}
        root_ids = codegen.host_function.device_ir.root_ids
        state.roots_that_hold = frozenset(
            index
            for index, root_id in enumerate(root_ids)
            if not holding.isdisjoint(_nodes_run_by(graphs, [root_id]))
        )
    return state.roots_that_hold


def elements_beside_dims(codegen: GenerateAST, node: torch.fx.Node) -> frozenset[int]:
    """The blocks of which the store, load or loop ``node`` needs the mask although it has no dim for them.

    ``a[i, 0]`` has none for ``c`` here, but each element of the tile decides on its own
    whether it is stored::

        for c in hl.tile(13, block_size=16):
            if ids[c] < 50:
                a[i, 0] = 4

    The threads 13 to 15 have no element.  They load a zero and pass the test, so the
    store needs the mask of the tile, ``indices_1 < 13``, too.  It is the same if an
    element decides on what is stored, or where, and for a ``while`` loop, which such a
    thread may never leave.  A load beside such a store takes its mask, and so does each
    load or ``for`` loop on which a masked loop or load decides.

    ``_kept`` has the exceptions: a kernel that needs these threads.  Where one is refused
    with such masks, a root loop goes without (``CuteRegeneration``).
    """
    return _divergent_calls(codegen).elements.get(node, frozenset())


def _may_meet(access: torch.fx.Node, store: torch.fx.Node) -> bool:
    """Whether ``access`` may touch an element that ``store`` writes: not ``s[i, 0]`` beside ``s[i, 1]``."""
    if not may_load_from(access, store):
        return False
    # (Each graph names a tensor with a node of its own.)
    tensors = [_value(node.args[0]) for node in (access, store)]
    places = [node.args[1] for node in (access, store)]
    tensor = tensors[0]
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor is not tensors[1]
        or not all(isinstance(place, (list, tuple)) for place in places)
        # (An expanded view has one element at all places of a dim.)
        or not CompileEnvironment.current().layout_is_non_overlapping(tensor)
    ):
        # (Maybe two views of one storage.  The place of a packed load is a number.)
        return True
    index, other = (
        dict(
            dim_subscripts(tensor.ndim, [*map(_value, cast("Sequence[object]", place))])
        )
        for place in places
    )
    return not any(
        # (``s[i, True]`` has a mask for an index, and ``s[i, -1]`` counts from the end.)
        type(a) is int and type(b) is int and a != b and a >= 0 and b >= 0
        for a, b in ((index[dim], other[dim]) for dim in index.keys() & other.keys())
    )


def _is_one_tile(bounds: tuple[object, object, object]) -> bool:
    """Whether a loop with these bounds and this step runs at most once."""
    begin, end, step = bounds
    return (
        isinstance(begin, int)
        and isinstance(end, int)
        and isinstance(step, int)
        and (end - begin <= step if step > 0 else end - begin >= step)
    )


def _sizes(value: object) -> set[sympy.Basic]:
    """The symbols in the sizes of a tensor, or in a size itself; of several values together."""
    value = _value(value)
    if isinstance(value, torch.Tensor):
        value = [*value.shape]
    if isinstance(value, slice):
        value = [value.start, value.stop]
    if isinstance(value, (list, tuple)):
        return set().union(*map(_sizes, value))
    if isinstance(value, torch.SymInt):
        return set(_tracing_ops._val_to_sympy(value).free_symbols)
    return set()


def _divergent_calls(codegen: GenerateAST) -> DivergentCalls:
    state = cute_codegen_state(codegen)
    if state.divergent_calls is None:
        calls = [
            node
            for info in codegen.codegen_graphs
            for node in info.graph.nodes
            if (
                # Not where the host gives the bounds.
                _nodes_of((node.args[1:3], node.args[4:]))
                if _tracing_ops.is_for_loop_target(node.target)
                else control_flow_child_graph_ids(node)
            )
        ]
        state.divergent_calls = DivergentCalls()
        # A tile that gives no dim to the place of a store can decide on what it stores.
        if calls or any(
            node.target is memory_ops.store
            and not _sizes(node.args[2:]) <= _sizes(node.args[1])
            for info in codegen.codegen_graphs
            for node in info.graph.nodes
        ):
            values = _Values(codegen.codegen_graphs, codegen.device_function)
            loops = {
                call for call in calls if _tracing_ops.is_for_loop_target(call.target)
            }
            holding = frozenset(filter(values.holds_threads_up, calls))
            state.divergent_calls = DivergentCalls(
                frozenset(filter(values.length_differs, loops)),
                frozenset(
                    call
                    for call in calls
                    if call not in loops and values.tiles_differ(call)
                ),
                holding,
                values.elements_beside_dims(bool(holding)),
            )
    return state.divergent_calls


def _nodes_run_by(
    graphs: Mapping[int, GraphInfo], graph_ids: Iterable[int]
) -> set[torch.fx.Node]:
    """The nodes of these graphs and of all that they run."""
    found: set[torch.fx.Node] = set()
    pending = [*graph_ids]
    while pending:
        nodes = graphs[pending.pop()].graph.nodes
        # Two calls can run one graph (``Dependence.__init__``).
        if not found.isdisjoint(nodes):
            continue
        for node in nodes:
            found.add(node)
            pending += control_flow_child_graph_ids(node)
    return found


def _host_number(value: object) -> sympy.Expr | None:
    """``value`` as an expression, if it is a number of the host or the place of a tile."""
    known = value.meta["val"] if isinstance(value, torch.fx.Node) else value
    if isinstance(known, torch.SymInt):
        # A tunable of True or 2 is an integer too, but True is a condition to SymPy.
        expression = _tracing_ops._val_to_sympy(known)
        return expression if isinstance(expression, sympy.Expr) else None
    return sympy.Integer(known) if isinstance(known, int) else None


def _addends(node: torch.fx.Node) -> list[tuple[sympy.Expr | int, object]]:
    """The values that ``node`` adds up, each with its factor; none if it is no sum."""
    value = node.meta["val"]
    if isinstance(value, torch.Tensor) and (
        value.is_floating_point()
        or not value.dtype.is_signed
        or value.element_size() < 4
    ):
        # Such a type does not hold all indices: in uint8, 0 - 1 is 255.
        return []
    if node.target in (
        _tracing_ops._new_var,
        torch.ops.prims.convert_element_type.default,
    ):
        return [(1, node.args[0])]
    if len(node.args) == 2 and not node.kwargs:
        first, second = node.args
        if node.target in _ADD | _SUB:
            return [(1, first), (1 if node.target in _ADD else -1, second)]
        if node.target in _MUL:
            for factor, other in ((first, second), (second, first)):
                if (number := _host_number(factor)) is not None:
                    return [(number, other)]
    return []


def _literal(value: object) -> Hashable:
    """What tells the literal ``value`` from others: one, True and 1.0 are equal, and so are both zeros."""
    bits = struct.pack("<d", value) if isinstance(value, float) else value
    return type(value), bits


def _scalar(node: torch.fx.Node, function: DeviceFunction) -> Hashable:
    """What tells the number ``node`` from others in the code, None if it is no number or the code computes it from its operands."""
    value, lowering = node.meta.get("val"), node.meta.get("lowering")
    if node.target is _tracing_ops._get_symnode:
        # The code has the number of the host, or its expression.  The operand is a name
        # with 15 digits.
        value = _tracing_ops.symnode_value(node)
        if isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            return _tracing_ops._val_to_sympy(value)
        return _literal(value)
    if not isinstance(lowering, SympyExprLowering):
        # Integers are exact: two with one expression are equal.
        exact = isinstance(value, (torch.SymInt, torch.SymBool))
        return _tracing_ops._val_to_sympy(value) if exact else None
    if not isinstance(value, (float, torch.SymFloat)):
        return lowering.expr
    # The code has a float's expression, or the number that the statements compute.  For
    # a tunable ``h`` of -0.5, ``h + 0.3 + 8`` and ``h + (0.3 + 8)`` have one expression
    # and the numbers 7.8 and 7.800000000000001.
    number = None
    if lowering.of_the_config:
        number = config_scalar_value(node, function.config, function.graph_infos())
    return lowering.expr, _literal(number)


def _equal_values(
    graph: torch.fx.Graph,
    function: DeviceFunction,
    written: AbstractSet[torch.fx.Node],
) -> dict[torch.fx.Node, torch.fx.Node]:
    """For each node of ``graph`` the first one that has the same value on every thread.

    That is the same operation on the same values: ``hl.tile(ids[c], ids[c] + 4)`` loads
    one element twice.  Not a load in ``written``: the kernel may write what it reads.
    """
    equal: dict[torch.fx.Node, torch.fx.Node] = {}
    first: dict[Hashable, torch.fx.Node] = {}

    def key(value: object) -> Hashable:
        if isinstance(value, torch.fx.Node):
            return equal[value]
        if isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            return _tracing_ops._val_to_sympy(value)
        if isinstance(value, (list, tuple)):
            return tuple(map(key, value))
        if isinstance(value, slice):
            return slice, key((value.start, value.stop, value.step))
        return _literal(value)

    for node in graph.nodes:
        equal[node] = node
        if (scalar := _scalar(node, function)) is not None:
            equal[node] = first.setdefault(scalar, node)
        if scalar is not None or node.op != "call_function":
            continue
        if node.target in (_tracing_ops._host_tensor, _tracing_ops._constant_tensor):
            # Two tensors can have one name.
            equal[node] = first.setdefault((node.target, id(node.meta["val"])), node)
        elif not (
            control_flow_child_graph_ids(node)
            or is_impure_node(node)
            or (
                node in written
                if node.target is memory_ops.load
                else memory_effects(node)
            )
        ):
            named = tuple((name, key(value)) for name, value in node.kwargs.items())
            equal[node] = first.setdefault((node.target, key(node.args), named), node)
    return equal


def _is_scalar_assembly(node: torch.fx.Node) -> bool:
    """Whether ``node`` is an inline assembly that computes a thread's result from its operands alone."""
    if node.target is not inline_asm_elementwise:
        return False
    assembly = _SHARED_REGISTERS.sub("0", cast("str", node.args[0]))
    return is_pure_scalar_assembly(assembly, node.args[1], node.args[4])


def _value(argument: object) -> object:
    """The value of a node, or ``argument`` itself."""
    return argument.meta.get("val") if isinstance(argument, torch.fx.Node) else argument


def _nodes_of(arguments: object) -> list[torch.fx.Node]:
    """The nodes in the arguments of a node."""
    found: list[torch.fx.Node] = []
    # pyrefly: ignore [bad-specialization]
    torch.fx.map_arg(arguments, found.append)
    return found


class _Values(Dependence[_Fact]):
    """What each value of the kernel depends on.

    That is the blocks by whose elements it differs, None for the elements of a dim that
    no block gives, as of ``hl.arange(4)``, ``_THREAD``, each load or atomic that reads
    what the kernel writes, perhaps between the loads of two threads, and each ``while``
    loop that it comes from.  For a ``for`` loop it is what the number of its iterations
    depends on.
    """

    def __init__(
        self,
        graphs: Sequence[GraphInfo],
        function: DeviceFunction,
        runtime_proof: Callable[[torch.Tensor, torch.Tensor], bool] | None = None,
    ) -> None:
        super().__init__(graphs, HostFunction.current().device_ir.root_ids)
        self._env = CompileEnvironment.current()
        self._function = function
        self._config = function.config
        # The block of the tiles that a CTA runs side by side.
        pack = packed_grid_block(self._env.config_spec, self._config)
        self._packed = (
            set() if pack is None else {self._env.canonical_block_id(pack[0])}
        )
        # What differs by thread.
        self._threaded = {None, _THREAD, *self._packed} | {
            self._env.canonical_block_id(block)
            for block in function.tile_strategy.threaded_block_ids()
        }
        # The loads and atomics that read what the kernel writes.
        written = written_tensors()
        self._written = frozenset(
            node
            for node in self._nodes
            if node.target in ATOMIC_OPS
            or (
                node.target in _LOADS
                and not loads_none_of(written, node, runtime_proof=runtime_proof)
            )
        )
        self._stores = [node for node in self._nodes if node.target is memory_ops.store]
        # ``_equal_values`` of each graph.
        self._equal: dict[torch.fx.Graph, dict[torch.fx.Node, torch.fx.Node]] = {}
        # ``_around`` of each graph.
        self._outside: dict[torch.fx.Graph, frozenset[_Fact]] = {}
        # The loops over each block.
        self._loops: dict[int, list[torch.fx.Node]] = collections.defaultdict(list)
        for node in self._nodes:
            if _tracing_ops.is_for_loop_target(node.target):
                info = self._graphs[cast("int", node.args[0])]
                assert isinstance(info, ForLoopGraphInfo)
                for block in info.block_ids:
                    self._loops[self._env.canonical_block_id(block)].append(node)
        self._solve()

    def barrier_control(self) -> BarrierControl:
        """Include every enclosing call, even for a graph shared by rolled loops."""
        reads: dict[int, frozenset[torch.fx.Node]] = {}
        conditional: set[torch.fx.Graph] = set()
        holding = False
        for call in self._nodes:
            if not control_flow_child_graph_ids(call):
                continue
            holding = holding or self.holds_threads_up(call)
            if loaded := self._written.intersection(self._control(call)):
                reads[id(call)] = frozenset(loaded)
                conditional.update(node.graph for node in self._run_by(call))
        return BarrierControl(reads, frozenset(conditional), holding)

    def length_differs(self, loop: torch.fx.Node) -> bool:
        """Whether threads run ``loop`` a different number of times."""
        # Rolling leaves some loops behind that no root runs.
        return loop in self._known and not self._threaded.isdisjoint(self._known[loop])

    def tiles_differ(self, call: torch.fx.Node) -> bool:
        """Whether the tiles that a CTA runs side by side take the branch or ``while`` loop ``call`` differently."""
        differs = self._packed | {_THREAD} if self._packed else self._packed
        return call in self._known and not differs.isdisjoint(self._control(call))

    def holds_threads_up(self, call: torch.fx.Node) -> bool:
        """Whether the branch or loop ``call`` is one of ``another_barrier_can_hang``."""
        if call not in self._known:
            return False
        passes = self._control(call)
        read = passes & self._written
        if read and _tracing_ops.is_for_loop_target(call.target):
            return True
        if not read and passes.isdisjoint(self._threaded):
            return False
        inside = self._run_by(call)
        if call.target is _tracing_ops._while_loop and not inside.isdisjoint(read):
            return True
        return any(self._combined(node) & self._threaded for node in inside)

    def elements_beside_dims(self, waits: bool) -> dict[torch.fx.Node, frozenset[int]]:
        """``elements_beside_dims`` of each store, load and loop; ``waits`` as ``another_barrier_can_hang``."""
        kept = self._kept(waits)

        def missing(node: torch.fx.Node) -> frozenset[int]:
            """The blocks beside the dims of ``node`` whose mask it needs."""
            beside = self._decides(node) - self._own_masks(node)
            return frozenset(
                block
                for block in beside
                if isinstance(block, int) and node not in kept[block]
            )

        # Not the atomics: one thread makes such an update, which has an element, or it
        # has the masks of all tiles.
        found = {
            node: blocks
            for node in self._nodes
            if node.target in (memory_ops.store, _tracing_ops._while_loop)
            and (blocks := missing(node))
        }
        # A load without the mask of such a store would race with it.
        stores = [node for node in found if node.target is memory_ops.store]
        for node in self._nodes:
            if node.target in _LOADS and node in self._written:
                masks = [found[store] for store in stores if _may_meet(node, store)]
                if blocks := missing(node).intersection(frozenset().union(*masks)):
                    found[node] = blocks
        # With its mask such a loop or load gives a thread without an element another value
        # than before.  A load or ``for`` loop on which that value decides takes the mask
        # too: the load could lie outside of its tensor, and the loop run for very long.
        # Any other one stays as it is.
        masked = {
            node: blocks
            for node, blocks in found.items()
            if node.target is not memory_ops.store
        }
        for node in self._nodes if masked else ():
            # (All threads run the loop of a rolled reduction to its end:
            # ``LoopedReductionStrategy``.  The loads in it take the mask.)
            if node.target in _LOADS or (
                _tracing_ops.is_for_loop_target(node.target)
                and not isinstance(
                    self._graphs[cast("int", node.args[0])], ReductionLoopGraphInfo
                )
            ):
                decides, around = self._decides(node), self._loops_around(node.graph)
                # A ``while`` loop around it has not changed what decides yet, as such a
                # thread evaluates the condition ahead of the loop alone.  But a loop
                # around both can bring back what it gave.
                changed = {
                    item
                    for item in masked.keys() & decides
                    if item not in around
                    or item in self._of(item.args[2]) | self._around(item.graph)
                }
                blocks = frozenset().union(*(masked[item] for item in changed))
                # (No such thread is in the body of a loop with the mask.)
                kept_out = [
                    found.get(loop, ()) for loop, inside in around.items() if inside
                ]
                if blocks := (blocks & decides).difference(*kept_out):
                    found[node] = found.get(node, frozenset()) | blocks
        return found

    def _decides(self, node: torch.fx.Node) -> frozenset[_Fact]:
        """What decides on the store, load or loop ``node``: whether it runs, and on its place and operands or its iterations."""
        around = self._around(node.graph)
        if control_flow_child_graph_ids(node):
            return around | self._control(node)
        return around | self._subscript(node.args[1]) | self._of(node.args[2:])

    def _own_masks(self, node: torch.fx.Node) -> frozenset[_Fact]:
        """The blocks whose masks the store, load or loop ``node`` has from the dims in its subscript."""
        if node.target not in (memory_ops.store, memory_ops.load):
            return frozenset()
        index = [_value(entry) for entry in cast("Sequence[object]", node.args[1])]
        # (The size of a tile stands for the tile in it, ``c.begin`` for no element of it.)
        return self._held(index) | {
            self._env.canonical_block_id(block)
            for size in index
            if isinstance(size, torch.SymInt)
            and is_block_size_index(size)
            and (block := self._env.get_block_id(size)) is not None
        }

    def _loops_around(self, graph: torch.fx.Graph) -> dict[torch.fx.Node, bool]:
        """The loops that ``graph`` is in by each of its calls, and whether in the body: a thread that never enters a ``while`` loop evaluates its condition once."""
        found: dict[torch.fx.Node, bool] | None = None
        for call in self._calls[graph]:
            loops = self._loops_around(call.graph)
            if call.target is not _tracing_ops._if:
                body = 1 if call.target is _tracing_ops._while_loop else 0
                loops[call] = self._ids[graph] == call.args[body]
            found = (
                loops
                if found is None
                else {
                    loop: found[loop] and loops[loop] for loop in found if loop in loops
                }
            )
        return found or {}

    def _around(self, graph: torch.fx.Graph) -> frozenset[_Fact]:
        """What it depends on whether and how often ``graph`` runs."""
        if graph not in self._outside:
            self._outside[graph] = frozenset().union(
                *(
                    self._control(call) | self._around(call.graph)
                    for call in self._calls[graph]
                )
            )
        return self._outside[graph]

    def _kept(self, waits: bool) -> collections.defaultdict[int, set[torch.fx.Node]]:
        """The loads, stores and ``while`` loops that stay without the mask of a tile.

        With it a thread without an element loads a zero, and stays out of the loop.
        That can break a kernel that is right without the mask: a sum in a branch or loop
        that takes all threads, and a value that such a thread has behind the loop over
        the tile::

            for c in hl.tile(13):
                if ids[c] < 50:  # which all elements pass, and a zero
                    a[i, 0] = 4
                    v = a[i, 0]
            for d in hl.tile(16):
                out[i, d] = v

        So all that decides on that branch, and all that ``v`` comes from, stays.  So does
        what decides on where a ``for`` loop begins: all threads may have to run it.  A
        store beside another access to its tensor can stay, too, with what decides on it.
        """
        kept: collections.defaultdict[int, set[torch.fx.Node]] = (
            collections.defaultdict(set)
        )

        def keep(facts: AbstractSet[_Fact]) -> None:
            for block in facts:
                if isinstance(block, int):
                    kept[block] |= self._sources(facts, block)

        for call in self._nodes:
            if control_flow_child_graph_ids(call) and any(
                self._combined(node) & self._threaded for node in self._run_by(call)
            ):
                keep(self._control(call) | self._around(call.graph))
            if _tracing_ops.is_for_loop_target(call.target):
                keep(self._of(call.args[1]))
        for block, loops in self._loops.items():
            for result in (result for loop in loops for result in loop.users):
                # (Each result has a ``_phi``, which can be all that reads it.)
                if block in self._known[result] and any(
                    user.target is not _tracing_ops._phi or user.users
                    for user in result.users
                ):
                    kept[block] |= self._sources(self._known[result], block)
        if waits:
            self._keep_ordered_stores(kept)
        return kept

    def _keep_ordered_stores(
        self, kept: collections.defaultdict[int, set[torch.fx.Node]]
    ) -> None:
        """Add the stores to ``kept`` that only the order within each thread keeps right, in a kernel that one more barrier can hang.

        Without the mask every thread makes both of these stores and ends with the 9.
        With it on the second one, a thread without an element makes the first one alone,
        and its 6 can come behind the 9 of the others::

            a[i, 0] = 6
            if ids[c] < 50:  # which all elements pass, and a zero
                a[i, 0] = 9

        No barrier stands between the two there (KNOWN_GAPS.md,
        cute-races-where-one-more-barrier-can-hang).  So a store takes the mask only if such
        a thread never touches its tensor: any other access to it has the mask too, and the
        thread has no element in another tile.  Or if no order matters, as for a flag that
        any element can set.  (In any other kernel the barrier pass finds the accesses that
        none can order: ``MasksBesideDimsRefused``.)
        """
        # By store: the blocks beside its dims, and the other accesses to its tensor.
        beside: dict[torch.fx.Node, tuple[set[int], list[torch.fx.Node]]] = {}
        for store in self._stores:
            decides = self._decides(store) - self._own_masks(store)
            if blocks := {block for block in decides if isinstance(block, int)}:
                others = {*self._stores, *self._written} - {store}
                beside[store] = blocks, [o for o in others if _may_meet(o, store)]

        def is_a_flag(store: torch.fx.Node) -> bool:
            """Whether all that touches its elements stores the same number."""
            stored = _value(store.args[0])
            return isinstance(stored, torch.Tensor) and all(
                access.target is memory_ops.store
                and isinstance(tensor := _value(access.args[0]), torch.Tensor)
                and tensor.dtype == stored.dtype
                and not isinstance(access.args[2], torch.fx.Node)
                and _literal(access.args[2]) == _literal(store.args[2])
                for access in [store, *beside[store][1]]
            )

        def is_masked(access: torch.fx.Node, block: int) -> bool:
            return access.target not in ATOMIC_OPS and (
                block in self._own_masks(access)
                or (block in self._decides(access) and access not in kept[block])
            )

        pending = True
        while pending:
            pending = False
            for store, (blocks, others) in beside.items():
                for block in blocks:
                    if store not in kept[block] and not (
                        is_a_flag(store)
                        or (
                            self._has_one_tile(block)
                            and all(is_masked(other, block) for other in others)
                        )
                    ):
                        kept[block] |= self._sources({store}, block)
                        pending = True

    def _has_one_tile(self, block: int) -> bool:
        """Whether a thread without an element of ``block`` has none all through its root loop: every loop over it has the same tile, and no other one."""
        tiles = [self._tile_bounds(loop, block) for loop in self._loops[block]]
        return all(map(_is_one_tile, tiles)) and len({str(t[:2]) for t in tiles}) <= 1

    def _sources(self, facts: AbstractSet[_Fact], block: int) -> set[torch.fx.Node]:
        """The loads and ``while`` loops in ``facts``, and the stores that those loads may read, with what these come from, for a thread without an element of ``block``."""
        found: set[torch.fx.Node] = set()
        pending = list(facts)
        while pending:
            node = pending.pop()
            if not isinstance(node, torch.fx.Node) or node in found:
                continue
            found.add(node)
            if node in self._written:
                # (With the mask of the tile a load gives a zero, whatever is stored.)
                if block not in self._own_masks(node):
                    pending += [s for s in self._stores if may_load_from(node, s)]
            elif node.target is memory_ops.store:
                pending += self._decides(node)
        return found

    def _run_by(self, call: torch.fx.Node) -> set[torch.fx.Node]:
        """The nodes of the graphs that ``call`` runs."""
        return _nodes_run_by(self._graphs, control_flow_child_graph_ids(call))

    def _combined(self, node: torch.fx.Node) -> frozenset[_Fact]:
        """The blocks over whose elements ``node`` may combine or exchange its operands: those that a sum leaves out, or all of them, as for a scan."""
        if (
            node.op != "call_function"
            or control_flow_child_graph_ids(node)
            # ``x.size(0)`` reads no element.
            or isinstance(node.meta.get("val"), (int, torch.SymInt))
            or node.target in _OWN_ELEMENT
            or is_elementwise(node.target)
            or _is_scalar_assembly(node)
        ):
            return frozenset()
        inputs = [item.meta.get("val") for item in node.all_input_nodes]
        # Beside its dims of one, a view can have those of its operand.
        if node.target in RESHAPES and (
            long_dims(inputs[0]) == long_dims(node.meta["val"])
        ):
            return frozenset()
        held = self._held(inputs)
        return held - self._held(node.meta.get("val")) or held

    def _control(self, call: torch.fx.Node) -> frozenset[_Fact]:
        """As for any graph, but only the length of a ``for`` loop counts, not where it begins, and a ``while`` loop stands for itself as well."""
        if _tracing_ops.is_for_loop_target(call.target):
            return self._known[call]
        found = super()._control(call)
        return found | {call} if call.target is _tracing_ops._while_loop else found

    def _length(self, loop: torch.fx.Node) -> frozenset[_Fact]:
        """What the number of the iterations of ``loop`` depends on."""
        begins, ends = (cast("Sequence[object]", bounds) for bounds in loop.args[1:3])
        depends = self._of(loop.args[4:])
        for begin, end in zip(begins, ends, strict=True):
            depends |= self._difference(loop.graph, end, begin)
        return depends

    def _difference(
        self, graph: torch.fx.Graph, end: object, begin: object
    ) -> frozenset[_Fact]:
        """What ``end - begin`` depends on, for two values of ``graph``.

        What both hold cancels: ``range(c.index - 1, c.index + 2)`` has three iterations
        for each element.
        """
        # How often each value is in the difference, and the rest of it.
        counts: dict[torch.fx.Node, sympy.Expr | int] = collections.defaultdict(int)
        rest = sympy.Integer(0)

        def add(value: object, count: sympy.Expr | int) -> None:
            nonlocal rest
            if (number := _host_number(value)) is not None:
                # pyrefly: ignore [unsupported-operation]
                rest += count * number
            elif isinstance(value, torch.fx.Node):
                # pyrefly: ignore [unsupported-operation]
                counts[value] += count

        add(end, 1)
        add(begin, -1)
        if not counts:
            return self._places(rest)
        # From each sum on to its addends.
        for node in reversed(graph.nodes):
            if node in counts and (addends := _addends(node)):
                count = counts.pop(node)
                for factor, addend in addends:
                    # pyrefly: ignore [unsupported-operation]
                    add(addend, count * factor)
        if graph not in self._equal:
            self._equal[graph] = _equal_values(graph, self._function, self._written)
        equal = self._equal[graph]
        left: dict[torch.fx.Node, sympy.Expr | int] = collections.defaultdict(int)
        for node, count in counts.items():
            # pyrefly: ignore [unsupported-operation]
            left[equal[node]] += count
        depends = self._places(rest)
        for node, count in left.items():
            if (count := sympy.expand(count)) != 0:
                depends |= self._known[node] | self._places(count)
        return depends

    def _number(
        self, value: torch.SymInt | torch.SymFloat | torch.SymBool
    ) -> frozenset[_Fact]:
        return self._places(_tracing_ops._val_to_sympy(value))

    def _places(self, number: sympy.Expr) -> frozenset[_Fact]:
        """What the places of the tiles depend on that ``number`` is computed from, as ``row.begin``.

        That is where the loop over the tiles begins and ends, as in ``hl.tile(c.index,
        c.index + 4)``, and which of the tiles that a CTA runs side by side it is.  The
        number of the tiles, ``row.count``, depends on the length of the loop alone.
        """
        origins = HostFunction.current().expr_to_origin
        found: frozenset[_Fact] = frozenset()
        for symbol in number.free_symbols:
            origin = origins[symbol].origin if symbol in origins else None
            if not isinstance(origin, GridOrigin):
                continue
            block = self._env.canonical_block_id(origin.block_id)
            if isinstance(origin, TileCountOrigin):
                found = found.union(*(self._known[loop] for loop in self._loops[block]))
            else:
                found |= self._begins(block) | (self._packed & {block})
        return found

    def _begins(self, block: int) -> frozenset[_Fact]:
        """What it depends on where the loops over ``block`` begin and end."""
        return frozenset().union(
            *(self._of(loop.args[1:3]) for loop in self._loops[block])
        )

    def _subscript(self, index: object) -> frozenset[_Fact]:
        """What the place depends on that ``index`` names; the size of a tile stands for the tile in it, as in ``x[:, row]``."""
        found = self._of(index)
        for entry in index if isinstance(index, (list, tuple)) else (index,):
            size = entry.meta.get("val") if isinstance(entry, torch.fx.Node) else entry
            for block in self._blocks(size) if isinstance(size, torch.SymInt) else ():
                found |= self._begins(block)
        return found

    def _blocks(self, size: torch.SymInt) -> set[int]:
        """The blocks whose sizes ``size`` holds."""
        return {
            self._env.canonical_block_id(block)
            for symbol in _tracing_ops._val_to_sympy(size).free_symbols
            if (block := self._env.get_block_id(symbol)) is not None
        }

    def _held(self, value: object) -> frozenset[_Fact]:
        """The blocks of the dims of the tensor ``value``, or of several: a thread holds one element of each."""
        if isinstance(value, (list, tuple)):
            return frozenset().union(*map(self._held, value))
        found: set[_Fact] = set()
        for size in value.shape if isinstance(value, torch.Tensor) else ():
            if isinstance(size, torch.SymInt):
                found |= self._blocks(size) or {None}
            elif size != 1:
                found.add(None)
        return frozenset(found)

    def _node(self, node: torch.fx.Node) -> frozenset[_Fact]:
        if _tracing_ops.is_for_loop_target(node.target):
            return self._length(node)
        if node.op == "output" or control_flow_child_graph_ids(node):
            return frozenset()
        if node.op == "placeholder":
            return self._input(node)
        target, value = node.target, node.meta.get("val")
        if target in (_tracing_ops._host_tensor, _tracing_ops._constant_tensor):
            return frozenset()
        if target is torch.ops.aten.sym_size.int:
            return self._of(value)
        source = node.args[0] if node.args else None
        if target is operator.getitem and isinstance(source, torch.fx.Node):
            if control_flow_child_graph_ids(source):
                return self._result(source, cast("int", node.args[1]))
            # One of several results.
            return self._of(source)
        operands = (*node.args, *node.kwargs.values())
        if isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            return self._of(operands) | self._number(value)
        if (
            target in _MUL
            and isinstance(value, torch.Tensor)
            and not value.is_floating_point()
            # pyrefly: ignore [unsupported-operation]
            and 0 in map(_host_number, operands)
        ):
            # A zero, with which a count begins in ``n = ids[i] * 0``.
            return frozenset()
        if is_elementwise(target) or target in SAME_VALUE:
            # Not by its dims: of two that broadcast, ``n < c.index``, one stays.
            return self._of(operands)
        if target in FULL:
            return self._of(node.args[1])
        if target is inline_asm_elementwise:
            # Any other can read the number of the thread.
            thread = frozenset() if _is_scalar_assembly(node) else {_THREAD}
            return self._of(operands) | thread
        held = self._held(value)
        written = self._written & {node}
        if target is tile_index:
            return held | self._subscript(source)
        if target is memory_ops.load:
            place = self._subscript(node.args[1])
            return self._of(operands) | place | held | written
        if target in ATOMIC_OPS:
            place = self._subscript(node.args[1]) | self._issuers(node)
            return self._of(operands) | place | held | written
        if target in RESHAPES:
            assert isinstance(source, torch.fx.Node)
            if long_dims(value) == long_dims(source.meta["val"]):
                # As an elementwise operation: each thread keeps its element.
                return self._of(source)
        # The dims of an operand that go are combined, and all threads get the result,
        # but one for each of the tiles side by side.
        numbers = torch.fx.map_arg(operands, lambda _operand: None)
        found = held | self._of(numbers) | written
        for operand in node.all_input_nodes:
            lost = self._held(operand.meta.get("val")) - held - self._packed
            found |= self._known[operand] - lost
        return found

    def _issuers(self, atomic: torch.fx.Node) -> frozenset[_Fact]:
        """The blocks by whose elements the threads differ that issue ``atomic``, each of which gets another old value.

        They are those of its index and of its update.  At an index tensor without a dim
        of a tile, as ``[ids[i][None]]``, every thread issues it.  Of the threads with one
        element, the leader does and gives the others what it returns.
        """
        index = [item.meta.get("val") for item in _nodes_of(atomic.args[1])]
        update = [item.meta.get("val") for item in _nodes_of(atomic.args[2:])]
        blocks = self._held(index) | self._held(update)
        if self._held(index) <= {None} and any(
            isinstance(item, torch.Tensor) and item.ndim for item in index
        ):
            return blocks | {_THREAD}
        return blocks

    def _updates(self, call: torch.fx.Node, initial: object) -> frozenset[_Fact]:
        if _tracing_ops.is_for_loop_target(call.target) and self._runs_once(call):
            return frozenset()
        return super()._updates(call, initial)

    def _tile_bounds(
        self, loop: torch.fx.Node, block: int
    ) -> tuple[object, object, object]:
        """Where ``loop`` begins and ends along ``block``, and its step there."""
        info = self._graphs[cast("int", loop.args[0])]
        assert isinstance(info, ForLoopGraphInfo)
        blocks = [*map(self._env.canonical_block_id, info.block_ids)]
        return self._bounds(loop)[blocks.index(block)]

    def _runs_once(self, loop: torch.fx.Node) -> bool:
        """Whether ``loop`` has one tile under this config, so that no iteration sees what another one left."""
        return all(map(_is_one_tile, self._bounds(loop)))

    def _bounds(self, loop: torch.fx.Node) -> list[tuple[object, object, object]]:
        """Where ``loop`` begins and ends, and its step, for each of its blocks."""
        info = self._graphs[cast("int", loop.args[0])]
        assert isinstance(info, ForLoopGraphInfo)
        begins, ends = (cast("Sequence[object]", bounds) for bounds in loop.args[1:3])
        # The size of a block is the step of a grid, below zero if it counts down.
        steps = (
            cast("Sequence[object]", loop.args[4])
            if loop.args[4:]
            else [
                self._env.block_sizes[block].from_config(self._config)
                for block in info.block_ids
            ]
        )
        return [*zip(begins, ends, steps, strict=True)]
