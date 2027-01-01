from __future__ import annotations

import itertools
import operator
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch.fx import map_arg

from .._utils import next_power_of_2
from ..language import _MEMORY_OPS
from ..language import _tracing_ops
from ..language._rounded_ops import _div_rn
from ..language._rounded_ops import _mul_rn
from ..language._tracing_ops import _for_loop
from ..language._tracing_ops import _get_symnode
from ..language._tracing_ops import _host_tensor
from ..language._tracing_ops import _if
from ..language._tracing_ops import _while_loop
from ..language._tracing_ops import is_for_loop_target
from ..language.creation_ops import full
from ..language.matmul_ops import dot as hl_dot
from ..language.matmul_ops import dot_scaled as hl_dot_scaled
from ..language.memory_ops import CAPTURED_LOAD_META
from ..language.memory_ops import load
from ..language.memory_ops import prefetch
from ..language.memory_ops import prefetch_is_bulk
from ..language.memory_ops import store
from ..language.reduce_ops import _reduce
from ..language.reduce_ops import histogram
from ..language.scan_ops import _associative_scan
from ..language.view_ops import join as hl_join
from ..language.view_ops import split as hl_split
from ..language.view_ops import subscript
from .aten_lowering import aten_lowering_dispatch
from .aten_lowering import topk_args
from .compile_environment import CompileEnvironment
from .fx_side_effects import is_impure_node
from .host_function import HostFunction
from .indexing_strategy import LiveLength
from .indexing_strategy import PaddingMemo
from .indexing_strategy import _padded_iota_dims_once
from .indexing_strategy import load_index_axes
from .indexing_strategy import padded_index_dims
from .inductor_lowering import APIFuncLowering
from .inductor_lowering import InductorLowering
from .inductor_lowering import ReductionLowering
from .literal_dims import IDENTITY_TARGETS
from .loop_dependency_checker import memory_effects
from .loop_dependency_checker import memory_write_target
from .loop_dependency_checker import reaches_through_pointers
from .node_masking import LaneReads
from .runtime_tensor_guards import register_tensor_alias_specializations
from .runtime_tensor_guards import storage_query
from .runtime_tensor_guards import tensors_have_proven_disjoint_storage
from .utils import dim_subscripts

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Iterable

    from .compile_environment import BlockSizeInfo
    from .device_ir import DeviceIR
    from .device_ir import RolledReductionInfo

_duplicate_ops: tuple[object, ...] = (
    _host_tensor,
    _get_symnode,
    torch.ops.aten.sym_size.int,
)

# Beside the operations that PyTorch tags as pointwise.
_POINTWISE: tuple[object, ...] = (
    *IDENTITY_TARGETS,
    _div_rn,
    _mul_rn,
    full,
    torch.ops.aten.full.default,
    torch.ops.aten.expand.default,
)

# The ops that order along a dim, which rolling must not split into chunks
# without a merge.
_SELECTIONS: tuple[object, ...] = (
    torch.ops.aten.topk.default,
    torch.ops.aten.sort.default,
    torch.ops.aten.sort.stable,
)


_ADD_OR_DROP_A_DIM: tuple[object, ...] = (
    subscript,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.squeeze.dim,
)

# What a loop over a dim runs for a chunk as for the whole dim, beside what lowers through
# Inductor and the loads, the writes and the loops that ``computes_the_same_rolled`` checks.
_LOOP_AS_PERSISTENT: tuple[object, ...] = (
    _if,
    operator.getitem,
    torch.ops.prims.iota.default,
    *_ADD_OR_DROP_A_DIM,
    torch.ops.aten.permute.default,
    _tracing_ops._phi,
)


# Marks a reduction of values computed outside the loop from a free
# ``hl.arange``: on CuTe it rolls for the computed-fragment lowering, and
# ``LoopedReductionStrategy`` refuses it otherwise.
FREE_IOTA_REDUCTION_META = "helion_free_iota_reduction"


def _is_the_same_view(node: torch.fx.Node) -> bool:
    """Whether ``node`` is a ``view`` that adds or drops dims of one element only."""
    if node.target is not torch.ops.aten.view.default:
        return False
    env = CompileEnvironment.current()
    before, after = (
        [size for size in value.meta["val"].shape if not env.known_equal(size, 1)]
        for value in (cast("torch.fx.Node", node.args[0]), node)
    )
    return len(before) == len(after) and all(map(env.known_equal, before, after))


class EffectfulReductionReplay(NotImplementedError):
    """Rolling would replay an effect or carry a partial result across a call."""


def rebuilt_per_chunk(node: torch.fx.Node, size: int) -> set[torch.fx.Node] | None:
    """The nodes of ``node``, a literal stack of ``size`` rows or pointwise arithmetic on
    one, that a loop over chunks of the rows computes again for each chunk, or None where
    it cannot."""

    def occurrences(arg: torch.fx.Node) -> int:
        value = arg.meta.get("val")
        if not isinstance(value, torch.Tensor):
            return 0
        return sum(isinstance(dim, int) and dim == size for dim in value.shape)

    # An equal literal on another axis would be sliced by the same
    # mask. Require a single unambiguous axis throughout the chain.
    if occurrences(node) != 1 or CompileEnvironment.current().codegen_name != "triton":
        return None
    pending = [node]
    needed: set[torch.fx.Node] = set()
    while pending:
        current = pending.pop()
        if current in needed:
            continue
        needed.add(current)
        if current.target is torch.ops.aten.stack.default:
            tensors = current.args[0]
            assert isinstance(tensors, (list, tuple))
            if len(tensors) != size:
                return None
            continue
        if current.target is not _tracing_ops._mask_to and not (
            isinstance(current.target, torch._ops.OpOverload)
            and torch.Tag.pointwise in current.target.tags
            and not is_impure_node(current)
        ):
            return None
        sources = [arg for arg in current.all_input_nodes if occurrences(arg)]
        if not sources or any(occurrences(arg) != 1 for arg in sources):
            return None
        pending.extend(sources)
    return needed


class ReductionRoller:
    """This does the opposite of unrolling, it takes persistent reductions and turns them into looped reductions."""

    def __init__(
        self,
        device_ir: DeviceIR,
        rdim: BlockSizeInfo,
        graph_id_to_info: dict[int, RolledReductionInfo],
        enable_fusion: bool = False,
        *,
        allow_unbound_alias_facts: bool = False,
        subscript_extent: bool = False,
        legacy_control_flow: bool = False,
        factory_reductions: set[torch.fx.Node] | None = None,
        followers: Collection[torch.fx.Node] = (),
    ) -> None:
        self.device_ir = device_ir
        self.rdim = rdim
        self.graph_id_to_info = graph_id_to_info
        self.enable_fusion = enable_fusion
        # The binding pass checks placement against provisional storage
        # facts. Only code generation rewrites the actual captures and arms.
        self.allow_unbound_alias_facts = allow_unbound_alias_facts
        self.legacy_control_flow = legacy_control_flow
        # While reconstructing saved slots, an old factory axis can be
        # distinct from the block that now backs its reductions.
        self.factory_reductions = factory_reductions
        # True rolls a subscript extent's dim as older versions rolled the
        # power of two they padded it to (``DeviceIR._padded_range_dims``): a
        # value with the dim on several axes uses it once, since those axes
        # had literal sizes then, which name no reduction dim.
        self.subscript_extent = subscript_extent
        # The stores and atomics that get a loop of their own (``is_follower``).
        self.followers = frozenset(followers)
        # inner graph contains ops on the reduction dimension
        self.inner_args: list[torch.fx.Node] = []
        self.inner_graph: torch.fx.Graph = torch.fx.Graph()
        self.inner_nodes: dict[torch.fx.Node, torch.fx.Node] = {}
        self.inner_count: int = 0
        self.inner_available: set[torch.fx.Node] = set()
        # outer graph contains ops that are not on the reduction dimension
        self.outer_graph: torch.fx.Graph = torch.fx.Graph()
        self.outer_nodes: dict[torch.fx.Node, torch.fx.Node] = {}
        self.outer_count: int = 0
        self.seen: set[torch.fx.Node] = set()
        self.available: set[torch.fx.Node] = set()
        self.graphs_added: list[int] = []
        self.child_owns_sweep = False
        self.split_arm = False
        self.returns_reduction = False
        self._size_node: torch.fx.Node | None = None
        self._node_positions: dict[torch.fx.Node, int] = {}
        self._effects_seen: list[torch.fx.Node] = []
        self._effect_cache: dict[torch.fx.Node, bool] = {}
        self._memory_read_cache: dict[torch.fx.Node, bool] = {}
        self._inner_has_effect = False
        self._replayed_reads: set[torch.fx.Node] = set()
        self._replay_error: EffectfulReductionReplay | None = None
        # Values that a loop or a branch has merged, as they were ahead of it.
        self._merged_values: dict[torch.fx.Node, torch.fx.Node] = {}
        # The loops and branches of this sweep that the one before has run already.
        self._repeated: list[torch.fx.Node] = []

    def _record_replay_error(self, message: str) -> None:
        # Finish the structural analysis so saved config slots retain their
        # graph ownership. process() must still fail before returning a graph;
        # these unsafe analysis copies can never be used for emitted code.
        if self._replay_error is None:
            self._replay_error = EffectfulReductionReplay(message)

    def _nested_nodes(self, node: torch.fx.Node) -> list[torch.fx.Node]:
        # DeviceIR imports the roller, so resolve its graph-edge helper lazily.
        from .device_ir import control_flow_child_graph_ids

        return [
            child
            for graph_id in control_flow_child_graph_ids(node)
            for child in self.device_ir.graphs[graph_id].graph.nodes
        ]

    def _has_effect(self, node: torch.fx.Node) -> bool:
        if node not in self._effect_cache:
            self._effect_cache[node] = self._compute_has_effect(node)
        return self._effect_cache[node]

    def _compute_has_effect(self, node: torch.fx.Node) -> bool:
        if node.op != "call_function":
            return False
        if node.target in (_tracing_ops._phi, _tracing_ops._new_var, prefetch):
            # A prefetch only warms a cache: it orders nothing, and running
            # it again in a later sweep changes no result.
            return False
        if children := self._nested_nodes(node):
            # Control-flow markers are impure for DCE, not intrinsically
            # volatile. Pure loop-carried computations may be replayed.
            return any(self._has_effect(child) for child in children)
        return is_impure_node(node)

    def _reads_memory(self, node: torch.fx.Node) -> bool:
        if node not in self._memory_read_cache:
            self._memory_read_cache[node] = node.target is load or any(
                self._reads_memory(child) for child in self._nested_nodes(node)
            )
        return self._memory_read_cache[node]

    def _has_effect_outside_row(self, node: torch.fx.Node) -> bool:
        """A store or atomic of one value broadcast along the row still
        needs the chunk loop. Other effects in a non-row arm run once."""
        if not self._has_effect(node):
            return False
        if children := self._nested_nodes(node):
            return any(self._has_effect_outside_row(child) for child in children)
        return not self.is_follower(node)

    def _effect_may_change_read(
        self, effect: torch.fx.Node, read: torch.fx.Node
    ) -> bool:
        if children := self._nested_nodes(effect):
            return any(
                self._effect_may_change_read(child, read)
                for child in children
                if self._has_effect(child)
            )
        if children := self._nested_nodes(read):
            return any(
                self._effect_may_change_read(effect, child)
                for child in children
                if self._reads_memory(child)
            )
        written = memory_write_target(effect)
        if written is None or read.target is not load:
            return True
        return self._may_share_memory(written, read.args[0])

    def _may_share_memory(self, written: object, other: object) -> bool:
        """Whether the tensor ``written`` and the tensor ``other`` may share an element, as
        far as the binding knows."""
        if not isinstance(written, torch.fx.Node) or not isinstance(
            other, torch.fx.Node
        ):
            return True
        destination, source = written.meta.get("val"), other.meta.get("val")
        if not isinstance(destination, torch.Tensor) or not isinstance(
            source, torch.Tensor
        ):
            return True
        env = CompileEnvironment.current()
        if all(
            env.tensor_storage_input_source(tensor) is not None
            for tensor in (destination, source)
        ):
            # Record negative facts too: a later call with disjoint storage
            # must be able to select a rolled binding instead of this one.
            register_tensor_alias_specializations(env)
        # During binding the registered classifier supplies the initial fact;
        # codegen checks the immutable fact saved in the dispatch key.
        return not tensors_have_proven_disjoint_storage(
            env,
            destination,
            source,
            allow_unbound=self.allow_unbound_alias_facts,
        )

    def is_reduction(self, node: torch.fx.Node) -> bool:
        """Check if a node is a reduction: a reduction over the rolled dim,
        an ``hl.reduce`` over it that the backend folds chunk by chunk
        (``Backend.rolls_user_reduction``; of a tuple one, each result),
        or a ``torch.topk`` over it on a backend that merges a top-k across
        the loop's chunks (``Backend.rolls_topk``), unless its ``k`` results
        span the rolled dim again (a sort), which no merge after the loop
        can hand to a loop over that dim."""
        if node.op != "call_function":
            return False
        if node.target is _reduce:
            # A tuple hl.reduce has no value of its own: its results, which
            # index it, are the reductions.
            return not node.args[4] and self._rolls_user_reduction(node)
        if self._user_reduction(node) is not None:
            return True
        if node.target in _SELECTIONS:
            if not (
                node.target is torch.ops.aten.topk.default
                and CompileEnvironment.current().backend.rolls_topk()
                and self._selects_over_rdim(node)
            ):
                return False
            # ``k`` sizes the results' dim, which spans the rolled dim when it
            # resolves to that block (a literal extent, the reduction block of
            # that extent: ``literal_dims``) or the two extents are the same.
            _source, k, _dim, _largest = topk_args(node)
            size = self.rdim.size
            env = CompileEnvironment.current()
            return not (
                (isinstance(size, int) and size == k)
                or env.resolve_block_id(k) == self.rdim.block_id
            )
        if not isinstance(lowering := node.meta["lowering"], ReductionLowering):
            return False
        if self.factory_reductions is not None:
            return node in self.factory_reductions
        return lowering.block_index == self.rdim.block_id

    def _user_reduction(self, node: torch.fx.Node) -> torch.fx.Node | None:
        """The ``hl.reduce`` this loop folds that ``node`` is, or whose tuple
        result ``node`` indexes."""
        if node.target is operator.getitem:
            node = node.args[0]  # pyrefly: ignore[bad-assignment]
            if not isinstance(node, torch.fx.Node) or not (
                node.target is _reduce and node.args[4]
            ):
                return None
        if node.target is _reduce and self._rolls_user_reduction(node):
            return node
        return None

    def _rolls_user_reduction(self, node: torch.fx.Node) -> bool:
        """Whether ``node``, an ``hl.reduce``, reduces the rolled dim alone
        and the backend folds it in a reduction loop."""
        inputs = node.args[1]
        first = inputs[0] if isinstance(inputs, (tuple, list)) else inputs
        if not isinstance(first, torch.fx.Node):
            return False
        value = first.meta.get("val")
        if not isinstance(value, torch.Tensor):
            return False
        dim = node.args[2]
        if dim is None and value.ndim == 1:
            # Every dim of a vector is its one dim.
            dim = 0
        if not isinstance(dim, int):
            return False
        env = CompileEnvironment.current()
        return (
            env.get_block_id(value.shape[dim % value.ndim]) == self.rdim.block_id
            and self._count_rdim_axes_in_val(value) == 1
            and env.backend.rolls_user_reduction(self.device_ir, node)
        )

    def _selects_over_rdim(self, node: torch.fx.Node) -> bool:
        """Whether a sort or top-k orders along the rolled dim."""
        if node.target is torch.ops.aten.topk.default:
            source, _k, dim, _largest = topk_args(node)
        else:
            source = node.args[0]
            dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", -1)
            if source is None:
                # Inductor's stable sort of a 0-dim value is the value itself
                # and a constant index: it does not read its operand, which
                # ``strip_unused_inputs`` replaced with None.
                return False
        assert isinstance(source, torch.fx.Node) and isinstance(dim, int)
        value = source.meta["val"]
        assert isinstance(value, torch.Tensor)
        # A 0-dim value has no axis to order along.
        return (
            value.ndim > 0
            and CompileEnvironment.current().get_block_id(value.shape[dim])
            == self.rdim.block_id
        )

    def _caller_owns_sweep(self, call: torch.fx.Node) -> bool:
        """A row carried through the call needs the caller's sweep. When
        the row is local to the body, finish its reduction there. Otherwise
        the last maximum combines all iterations of a loop, and a branch
        repeats even its scalar arm once per chunk.
        """
        from .device_ir import control_flow_child_graph_ids

        children = control_flow_child_graph_ids(call)
        used = [i for i in children if self.graph_id_to_info[i].used_rdim]
        if not used:
            return False
        mixed = [
            i for i in used if not self.graph_id_to_info[i].can_be_rolled_by_caller
        ]
        if mixed and (
            self.legacy_control_flow
            or not all(self.graph_id_to_info[i].child_owns_sweep for i in mixed)
            or self._count_rdim_axes_in_val(call.meta.get("val"))
            or self._row_inputs(call)
        ):
            raise NotImplementedError("for loop with mixed reduction dim usage")
        if self.legacy_control_flow:
            return True

        # A nested branch can now have its own sweep alongside other row
        # work. Run the containing body once per visit, with both sweeps,
        # when no row crosses its boundary.
        if mixed:
            self.child_owns_sweep = True
            return False

        graphs = self.device_ir.graphs
        reduces = bool(call.users) and any(
            self.graph_id_to_info[i].returns_reduction for i in used
        )
        returns_row = self._count_rdim_axes_in_val(call.meta.get("val"))
        rows = self._row_inputs(call)
        if returns_row or rows:
            # At bind time, check whether a captured row can move into
            # the body (sink_row_inputs). If it cannot, a complete reduction
            # can never leave the body on each visit. Keep the config slot.
            if self.allow_unbound_alias_facts and reduces:
                if returns_row:
                    self._record_replay_error(
                        "a reduction and a row carried through the same call need different sweeps"
                    )
                elif not self._row_producers(call, rows):
                    self._record_replay_error(
                        "a captured row cannot move into the body that reduces it"
                    )
                elif (
                    self._has_effect(call)
                    and CompileEnvironment.current().backend.gives_rolled_stores_loops()
                    and not self._has_effect_outside_row(call)
                ):
                    # sink_row_inputs will move the row before codegen. Reading
                    # the result won't replay the branch and each broadcast
                    # write gets its own loop. Keep the replay check for other
                    # effects (a store in the sweep may change a later chunk)
                    # and where a lane loop could repeat the reduction.
                    self.child_owns_sweep = True
                    return False
            return True

        # An unrelated scalar result needs no change to the sweep.
        if not reduces and not any(
            self._has_effect_outside_row(node)
            for i in children
            if i not in used
            for node in graphs[i].graph.nodes
        ):
            return True
        self.child_owns_sweep = True
        return False

    def _row_inputs(self, call: torch.fx.Node) -> set[torch.fx.Node]:
        return {
            arg
            for arg in call.all_input_nodes
            if self._count_rdim_axes_in_val(arg.meta.get("val"))
        }

    def _row_producers(
        self, call: torch.fx.Node, rows: set[torch.fx.Node]
    ) -> list[torch.fx.Node]:
        """What to recompute per chunk in a body that reduces a captured
        row. Stop at scalar operands and completed reductions. Never move a
        load across an effect or repeat it in a loop that may change memory.
        """
        if not rows or (call.target is not _if and self._has_effect(call)):
            return []
        moved: set[torch.fx.Node] = set()
        pending = list(rows)
        while pending:
            node = pending.pop()
            if node in moved:
                continue
            if node.op != "call_function" or not (
                node.target
                in (
                    _host_tensor,
                    _get_symnode,
                    load,
                    _tracing_ops._mask_to,
                    _tracing_ops._new_var,
                )
                or self._is_pointwise(node)
            ):
                return []
            moved.add(node)
            pending.extend(
                arg
                for arg in node.all_input_nodes
                if arg.target in (_host_tensor, _get_symnode)
                or self._count_rdim_axes_in_val(arg.meta.get("val"))
            )
        if self._has_effect(call) and any(
            user not in moved and user is not call
            for node in moved
            if node.target not in _duplicate_ops
            for user in node.users
        ):
            return []
        first = min((node for node in moved if node.target is load), default=min(rows))
        cursor = first.next
        while cursor is not call:
            if self._has_effect(cursor):
                return []
            cursor = cursor.next
        return sorted(moved)

    def sink_row_inputs(self, call: torch.fx.Node) -> None:
        """Run the sweep in the body even when the row was named ahead
        of the call. Replace each row argument by the inputs of its slice.
        Work on the config's graph copies only, before rolling the bodies.
        """
        from .device_ir import IfGraphInfo
        from .device_ir import _control_flow_graph_entries
        from .device_ir import copy_ahead_of
        from .device_ir import eliminate_dead_code

        if not call.users or call.target is _while_loop:
            return
        entries = _control_flow_graph_entries(call)
        if self._count_rdim_axes_in_val(call.meta.get("val")) or not any(
            self.graph_id_to_info[child_id].returns_reduction for child_id, _ in entries
        ):
            return
        rows = self._row_inputs(call)
        moved = self._row_producers(call, rows)
        if not moved:
            return
        external = sorted(
            {arg for node in moved for arg in node.all_input_nodes} - set(moved)
        )
        # An operand of the original expression can also start a loop
        # carry (even through a view). Capture its value where the row was
        # formed, before the first assignment to the carried variable.
        captures = [
            copy_ahead_of(
                min(user for user in arg.users if user in moved), arg, fresh=True
            )
            if isinstance(arg.meta.get("val"), torch.Tensor)
            else arg
            for arg in external
        ]
        args = list(call.args)
        for graph_id, slot in entries:
            assert slot is not None
            inputs = args[slot]
            assert isinstance(inputs, (list, tuple))
            if not any(arg in rows for arg in inputs):
                continue
            graph = self.device_ir.graphs[graph_id].graph
            placeholders = graph.find_nodes(op="placeholder")
            copied: dict[torch.fx.Node, torch.fx.Node] = {}
            with graph.inserting_before(placeholders[-1].next):
                for arg in external:
                    copied[arg] = graph.placeholder(f"row_input_{arg.name}")
                    copied[arg].meta.update(arg.meta)
                for node in moved:
                    copied[node] = graph.node_copy(node, copied.__getitem__)
                    if node.target is load:
                        copied[node].meta.setdefault(CAPTURED_LOAD_META, node)
            for arg, placeholder in zip(inputs, placeholders, strict=True):
                if isinstance(arg, torch.fx.Node) and arg in rows:
                    placeholder.replace_all_uses_with(copied[arg])
                    graph.erase_node(placeholder)
            eliminate_dead_code(graph)
            args[slot] = [*(arg for arg in inputs if arg not in rows), *captures]
            if call.target is _if:
                branch = self.device_ir.graphs[entries[0][0]]
                assert isinstance(branch, IfGraphInfo)
                names = branch.if_arg_names if slot == 3 else branch.else_arg_names
                assert names is not None
                kept = [
                    name
                    for arg, name in zip(inputs, names, strict=True)
                    if arg not in rows
                ]
                # Only authored names can identify a pass-through result.
                kept.extend(f"row.{arg.name}" for arg in external)
                if slot == 3:
                    branch.if_arg_names = kept
                else:
                    branch.else_arg_names = kept
        call.args = tuple(args)
        eliminate_dead_code(call.graph)

    def _split_scalar_arm(self, call: torch.fx.Node, inner: torch.fx.Node) -> None:
        """A row that the branch *returns* must stay in the caller's
        sweep. Run an effect-only alternative once ahead of that sweep,
        using the same predicate, and leave an empty arm in the sweep.
        """
        from .device_ir import ElseGraphInfo
        from .device_ir import IfGraphInfo
        from .device_ir import _output_nodes

        test, yes, no, then_args, else_args = call.args
        assert isinstance(yes, int) and isinstance(no, int)
        in_row = [self.graph_id_to_info[i].used_rdim for i in (yes, no)]
        if all(in_row):
            return
        side = in_row.index(False)
        graphs = self.device_ir.graphs
        branch = graphs[yes]
        assert isinstance(branch, IfGraphInfo)
        scalar = graphs[(yes, no)[side]]
        assert isinstance(scalar, (IfGraphInfo, ElseGraphInfo))
        effects = [n for n in scalar.graph.nodes if self._has_effect(n)]
        scalar_effects = [n for n in effects if self._has_effect_outside_row(n)]
        if not scalar_effects:
            return
        captures = (then_args, else_args)[side]
        assert isinstance(captures, (tuple, list))
        if (
            len(scalar_effects) != len(effects)
            or _output_nodes(scalar.graph)
            or not isinstance(test, torch.fx.Node)
            or test not in self.outer_nodes
            or not all(arg in self.outer_nodes for arg in captures)
            or self._inner_has_effect
            or any(
                self._effect_may_change_read(effect, read)
                for read, copied in self.inner_nodes.items()
                if copied.op != "placeholder" and self._reads_memory(read)
                for effect in effects
            )
        ):
            self._record_replay_error(
                "a scalar branch effect cannot precede a row it may change"
            )
            return
        self.outer_count += 1
        self.split_arm = True
        if self.allow_unbound_alias_facts:
            # Analysis preserves the original call and config slots.
            return

        def empty() -> torch.fx.Graph:
            graph = torch.fx.Graph()
            graph.output([])
            return graph

        args = map_arg(captures, self.outer_nodes.__getitem__)
        outer_else = self.device_ir.add_graph(
            scalar.graph if side else empty(),
            ElseGraphInfo,
            node_args=args if side else [],
        )
        outer_if = self.device_ir.add_graph(
            empty() if side else scalar.graph,
            IfGraphInfo,
            node_args=[] if side else args,
            else_branch=outer_else,
            predicate_is_tensor=branch.predicate_is_tensor,
            if_arg_names=[] if side else branch.if_arg_names,
            else_arg_names=branch.else_arg_names if side else [],
            output_variables=[],
            branches_outputs=[],
        )
        once = self.outer_graph.call_function(
            _if,
            (
                self.outer_nodes[test],
                outer_if,
                outer_else,
                [] if side else args,
                args if side else [],
            ),
        )
        once.meta.update(call.meta)
        once.meta["val"] = []
        # Keep the original captures in the inner call: the arm that
        # leaves a row unchanged returns its incoming value by name.
        body = torch.fx.Graph()
        for arg in scalar.graph.find_nodes(op="placeholder"):
            body.node_copy(arg)
        body.output([])
        inner.update_arg(
            1 + side, self.device_ir.add_graph(body, type(scalar), **scalar.kwargs())
        )

    def should_go_in_inner_graph(self, node: torch.fx.Node) -> bool:
        """Nodes go in the inner graph if they use the reduction dimension"""
        if node.op in {"placeholder", "output"}:
            return False
        assert node.op == "call_function", f"Unsupported node type {node.op}"

        if node.target is _reduce:
            if self._rolls_user_reduction(node):
                return True
            raise NotImplementedError(
                "hl._reduce operations are not compatible with reduction rolling"
            )

        if node.target is _associative_scan:
            # It appears associative scans are not rollable: a scan needs the
            # running prefix from all prior elements, but the scan codegen assumes
            # the whole scan dimension is one tile (there is no cross-tile prefix
            # carry). Rolling re-runs the scan per chunk with no carry, silently
            # dropping the cross-chunk prefix. Refuse to roll -> stay persistent.
            raise NotImplementedError(
                "hl.associative_scan operations are not compatible with reduction rolling"
            )

        if node.target is histogram:
            # The counts of every value land in one tensor of bins: rolled,
            # either dim (the values' or the bins') would count one chunk an
            # iteration with no carry. Refuse to roll -> stay persistent.
            values = node.args[0]
            assert isinstance(values, torch.fx.Node)
            if self._count_rdim_axes_in_val(
                node.meta.get("val")
            ) or self._count_rdim_axes_in_val(values.meta.get("val")):
                raise NotImplementedError(
                    "hl.histogram operations are not compatible with reduction rolling"
                )
            return False

        if (
            node.target in _SELECTIONS
            and self._selects_over_rdim(node)
            and not self.is_reduction(node)
        ):
            # Ordering needs every value of its selected axis. Top-k shrinks
            # that axis, so output-shape placement would leave it outside the
            # rolled producer loop, observing only its last chunk. Sorting each
            # chunk independently likewise lacks a cross-chunk merge. Other
            # axes remain independent and may still be rolled normally.  A
            # backend that merges a top-k across chunks rolls it as a
            # reduction (``is_reduction``).
            raise NotImplementedError(
                "selection axes require complete input or a cross-chunk merge"
            )

        if is_for_loop_target(node.target) or node.target is _if:
            return self._caller_owns_sweep(node)

        if node.target in _duplicate_ops:
            if node.target is torch.ops.aten.sym_size.int:
                arg = node.args[0]
                assert isinstance(arg, torch.fx.Node)
                return self.should_go_in_inner_graph(arg)
            return False

        if node.target is hl_split:
            base = node.args[0]
            if isinstance(base, torch.fx.Node):
                return self.should_go_in_inner_graph(base)
            return False

        if node.target is operator.getitem:
            base = node.args[0]
            if isinstance(base, torch.fx.Node) and base.target is hl_split:
                return self.should_go_in_inner_graph(base)

        if node.target is hl_join:
            left = node.args[0]
            right = node.args[1]
            left_inner = isinstance(
                left, torch.fx.Node
            ) and self.should_go_in_inner_graph(left)
            right_inner = isinstance(
                right, torch.fx.Node
            ) and self.should_go_in_inner_graph(right)
            return left_inner or right_inner

        if self.is_reduction(node):
            return True

        if memory_write_target(node) is not None:
            # atomic_add(target, index, value, sem)
            target, index_arg, value, *_ = node.args
            if isinstance(value, torch.fx.Node):
                val = value.meta["val"]
                num_rdims = self._count_rdim_axes_in_val(val)
                if num_rdims == 0:
                    if isinstance(val, torch.Tensor) and any(
                        s == 1 for s in val.size()
                    ):
                        num_rdims = self._count_rdim_axes_in_subscript(
                            target, index_arg
                        )
                elif num_rdims != self._count_rdim_axes_in_subscript(target, index_arg):
                    # The value's rdim axis lands on positions another index
                    # names (``loss[tile] = rows_over_rdim``): a chunk of the
                    # rdim per iteration cannot fill them.
                    raise NotImplementedError(
                        "a value over the reduction dim is stored at positions "
                        "another index names"
                    )
            else:
                # When the stored value is a Python scalar (broadcast across
                # the indexed slice), it carries no shape, so the LHS
                # subscript determines whether the op covers the rdim. Wrap
                # the op in the reduction loop so the same rdim index_var is
                # active here as for the corresponding load; otherwise on
                # backends with looped reductions (e.g. cute), the slice
                # resolves to the grid block_id and only one element per
                # iteration is written.
                num_rdims = self._count_rdim_axes_in_subscript(target, index_arg)
        elif node.target is prefetch:
            # A prefetch has no value; its subscript says what it covers, less
            # the row segment a bulk prefetch covers by its byte count.
            target, index_arg, extra_mask = node.args
            assert isinstance(target, torch.fx.Node)
            assert isinstance(index_arg, (list, tuple))
            index = [*map_arg(index_arg, lambda arg: arg.meta["val"])]
            if prefetch_is_bulk(target.meta["val"], index, extra_mask is not None):
                index_arg = [*index_arg[:-1], 0]
            # The index of a hint, as its fake reads it: a bool in it is not
            # refused.
            num_rdims = self._count_rdim_axes_in_subscript(target, index_arg, hint=True)
        else:
            val = node.meta.get("val", None)
            num_rdims = self._count_rdim_axes_in_val(val)

        if num_rdims > 1 and not self.subscript_extent:
            raise NotImplementedError(
                "multiple reduction dims of same size not supported"
            )
        return num_rdims > 0

    def is_follower(self, node: torch.fx.Node) -> bool:
        """Whether ``node`` is a store or an atomic along the dim of a value that
        does not have it, and needs a loop: ``p[r, :] = v.expand(-1, 16)``.

        It is no use of the dim: a graph that does nothing else along it has no
        loop.  But next to a loop over it, with 8 of 16 elements a trip, the dim is
        8 elements long outside, and the store writes the first 8 only:

            for roffset_1 in tl.range(0, 16, 8):
                ...
            expand = tl.broadcast_to(v, [_BLOCK_SIZE_0, 8])
            tl.store(p + (... + tl.arange(0, 8)[None, :]), expand, mask)

        So ``process`` puts it in a loop as well:

            for roffset_1 in tl.range(0, 16, 8):
                rindex_1 = roffset_1 + tl.arange(0, 8)
                tl.store(p + (... + rindex_1[None, :]), expand, mask)
        """
        return (
            node.op == "call_function"
            and memory_write_target(node) is not None
            and not self.should_go_in_inner_graph(node)
            and self._count_rdim_axes_in_subscript(*node.args[:2]) > 0
        )

    def follower_refusal(self, node: torch.fx.Node) -> str | None:
        """Why the dim stays persistent for the follower ``node``, or None: where the
        backend gives it a loop, why that loop cannot run it."""
        target, index, *values = node.args
        assert isinstance(index, (list, tuple))
        env = CompileEnvironment.current()
        axes = self._rdim_axes_in_subscript(target, index)
        one_element = all(
            self._is_one_element_along(value, axis) for value in values for axis in axes
        )
        # ``p[r, places]``, not ``p[r, :]``
        by_places = any(
            env.resolve_block_id(size) == self.rdim.block_id
            for entry in index
            if isinstance(entry, torch.fx.Node)
            and isinstance(entry.meta["val"], torch.Tensor)
            for size in entry.meta["val"].shape
        )
        if env.backend.runs_rolled_stores_by_lane():
            # Beside another store the lanes of a thread run in one loop, and one
            # thread of the row adds, for its own lanes only:
            #
            #     for synthetic_lane_1 in range(2):
            #         rindex_lane_1 = thread_idx()[0] + synthetic_lane_1 * 8
            #         (p.iterator + ... + rindex_lane_1).store(load_1)
            #         if thread_idx()[0] == 0:
            #             atomic_add(s + crd2idx((indices_0, rindex_lane_1)), load_2)
            if node.target is store or by_places or not one_element:
                return None
            return "an atomic of one value along the reduction dim has no loop over it"
        if len(axes) > 1:
            # One loop walks both dims of ``q[r, :, :]`` together: its diagonal.
            return "a store or an atomic covers the reduction dim twice"
        if node.users or any(
            self.should_go_in_inner_graph(arg) and not self.is_reduction(arg)
            for arg in node.all_input_nodes
        ):
            # ``extra_mask=x[r, :] > 0`` is computed in another loop.
            return (
                "a store or an atomic of one value along the reduction dim and another "
                "loop over it share a value"
            )
        if by_places or not one_element:
            # Every trip would take the same 8 of 16 different elements:
            #
            #     stack = ...
            #     for roffset_1 in tl.range(0, 16, 8):
            #         tl.store(p + (... + rindex_1[None, :]), stack, mask)
            return (
                "a store or an atomic along the reduction dim takes a value from "
                "outside the loop that may differ along the dim"
            )
        return None

    def computes_the_same_rolled(self) -> bool:
        """Whether a loop over the dim surely computes what a persistent dim does.

        Not if names of the kernel share variables (KNOWN_GAPS.md,
        loop-beside-an-update-in-place), or if the loop has

        - a branch or loop in the sweep that also runs statements outside
          it, or a loop that returns a reduction. A branch outside the
          sweep can return a reduction completed in its arm.
        - a value with a second dim of that length, as ``v[:, :, None].expand(-1, -1, 64)``
          of a row of 64: its tile has one chunk for both;
        - a value from outside it with a dim of that length, which only the kernel's text
          says: ``label[r].expand(64)`` has the lanes of a chunk there, which
          ``hl.histogram`` would count, and ``torch.stack`` has all its members in each
          chunk.  But pointwise operations, loads, stores and atomics may take one value
          along the row or a view of it, also as a mask or as the place of each element;
        - a store of elements that another access can reach in another chunk
          (rolled-sweep-interleaves-overlapping-views): any access of the tensor if one of
          the two goes by places, ``x[r, places]``, also the same one in another trip;
        - a coordinate in a tensor that the kernel stores to: each chunk loads the ``i`` of
          ``q[r, i, :]`` again, an element of a host tensor."""
        length = self.rdim.size
        if HostFunction.current().compiler_state.names_share_variables or not (
            isinstance(length, (int, torch.SymInt))
        ):
            return False
        # DeviceIR imports the roller, so resolve its graph helpers lazily.
        from .device_ir import control_flow_calls
        from .device_ir import control_flow_child_graph_ids

        # Each graph ahead of those that it calls.
        graphs = [
            self.device_ir.graphs[i].graph
            for i in sorted(self.graph_id_to_info, reverse=True)
        ]
        in_loop = {
            node
            for graph in graphs
            for node in graph.nodes
            if self.should_go_in_inner_graph(node)
        }
        repeated: set[torch.fx.Graph] = set()
        for graph in graphs:
            for call in control_flow_calls(graph):
                for child_id in control_flow_child_graph_ids(call):
                    child = self.device_ir.graphs[child_id].graph
                    if graph in repeated or call.target is not _if:
                        repeated.add(child)
                    if call.target is _if and call not in in_loop:
                        # Each arm completes its own sweeps before the merge.
                        continue
                    used = in_loop.intersection(child.nodes)
                    if any(
                        map(self.is_reduction, child.output_node().all_input_nodes)
                    ) or (
                        call in in_loop
                        and not used.issuperset(filter(self.is_nontrivial, child.nodes))
                    ):
                        return False
        env = CompileEnvironment.current()

        def keeps_places(node: torch.fx.Node) -> bool:
            return (
                self._is_pointwise(node)
                or node.target in _ADD_OR_DROP_A_DIM
                or _is_the_same_view(node)
            )

        for node in itertools.chain.from_iterable(graph.nodes for graph in graphs):
            val = node.meta.get("val")
            # (An input of a graph is checked where the caller computes it: a branch or a
            # loop that takes one is no pointwise operation.)
            if (
                not isinstance(val, torch.Tensor)
                or node.op == "placeholder"
                or node.target is _host_tensor
            ):
                continue
            dims = [env.resolve_block_id(size) for size in val.shape]
            count = dims.count(self.rdim.block_id)
            if node in in_loop:
                if count > 1:
                    return False
            elif count and not (
                self.is_follower(node)  # (an atomic, which nothing reads)
                or keeps_places(node)
                and all(
                    keeps_places(user) or user.target in _MEMORY_OPS
                    for user in node.users
                )
            ):
                return False
        # Each access along the dim with its tensor and the dims of that it walks, or None.
        accesses: list[tuple[torch.fx.Node, torch.Tensor, list[int] | None]] = []
        for node in in_loop:
            if node.target is load or memory_write_target(node) is not None:
                if not isinstance(node.args[0], torch.fx.Node):
                    return False
                tensor = node.args[0].meta["val"]
                accesses.append((node, tensor, self._walked_dims(node, length)))
            elif not (
                isinstance(node.meta["lowering"], InductorLowering)
                or self._is_pointwise(node)
                or is_for_loop_target(node.target)
                or node.target in _LOOP_AS_PERSISTENT
                or _is_the_same_view(node)
            ):
                return False
        written: list[object] = []
        coordinates: list[object] = []
        for graph in graphs:
            for node in graph.nodes:
                looped = node in in_loop or self.is_follower(node)
                for effect in memory_effects(node):
                    if effect.kind != "read":
                        written.append(effect.target)
                    elif looped and effect.reach == "coordinate":
                        coordinates.append(effect.target)
        with storage_query(env, allow_unbound=self.allow_unbound_alias_facts):
            return not any(
                self._may_share_memory(target, coordinate)
                for target in written
                for coordinate in coordinates
            ) and not any(
                memory_write_target(node) is not None
                and (node is not other or node.graph in repeated)
                and not (
                    tensor is other_tensor
                    and dims is not None
                    and dims == other_dims
                    # Not ``buf.unfold(1, 4, 1)``, whose own rows share elements.
                    and env.layout_is_non_overlapping(tensor)
                )
                and self._may_share_memory(node.args[0], other.args[0])
                for node, tensor, dims in accesses
                for other, other_tensor, other_dims in accesses
            )

    def _walked_dims(
        self, access: torch.fx.Node, length: int | torch.SymInt
    ) -> list[int] | None:
        """The dims of its tensor that ``access`` walks along the rolled dim of ``length``
        elements, or None if it reaches them in another way than by ``x[r, :]``."""
        target, index = access.args[:2]
        assert isinstance(target, torch.fx.Node) and isinstance(index, (list, tuple))
        tensor = target.meta["val"]
        env = CompileEnvironment.current()
        dims = [
            dim
            for dim, entry in dim_subscripts(tensor.ndim, index)
            if entry == slice(None) and env.known_equal(tensor.size(dim), length)
        ]
        if len(dims) != self._count_rdim_axes_in_subscript(target, index):
            return None
        return dims

    def takes_places(
        self, in_loop: Collection[torch.fx.Node], followers: Iterable[torch.fx.Node]
    ) -> bool:
        """Whether a node of the loop over the dim, or a follower, takes a value with an
        element for each place along the dim from outside the loop (``_has_places``).

        The loop has no chunk of it.  Every trip adds the same 8 of 16 places:

            sort_indices = ...
            for roffset_1 in tl.range(0, 16, 8):
                sum_1_acc = sum_1_acc + sort_indices
        """
        graphs = self.device_ir.graphs
        if not any(self._has_places(node) for g in graphs for node in g.graph.nodes):
            return False
        reads = LaneReads(graphs)
        seen: set[torch.fx.Node] = set(in_loop)
        pending = [
            arg for node in (*in_loop, *followers) for arg in reads.read_inputs(node)
        ]
        while pending:
            node = pending.pop()
            if node in seen:
                continue
            seen.add(node)
            if self._has_places(node):
                return True
            pending.extend(reads.read_inputs(node))
        return False

    def _has_places(self, node: torch.fx.Node) -> bool:
        """Whether ``node`` has an element for each place along the dim and a loop over
        the dim would take all of them in every trip: a sort or a top-k, or a
        ``torch.stack`` where rolled stores run by lane.

        There, a selection that anything but a store reads is refused, and its store
        covers the row.  Elsewhere a sum rebuilds the stack for each chunk
        (``_reduction_arg``), ``follower_refusal`` finds the one that is stored, and any
        other use of its literal lanes in the loop refuses the config."""
        env = CompileEnvironment.current()
        dim: object
        if env.backend.runs_rolled_stores_by_lane():
            if node.target is not torch.ops.aten.stack.default:
                return False
            value = node.meta["val"]
            dim = node.args[1] if len(node.args) > 1 else 0
        elif node.target in _SELECTIONS:
            value = node.meta["val"][0]
            if node.target is torch.ops.aten.topk.default:
                dim = topk_args(node)[2]
            else:
                dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", -1)
        else:
            return False
        assert isinstance(dim, int)
        return (
            value.ndim > 0
            and env.resolve_block_id(value.shape[dim]) == self.rdim.block_id
        )

    def _is_one_element_along(self, value: object, axis: int) -> bool:
        """Whether ``value`` is known to be one element all along ``axis``, counted from
        the last, and has a chunk's length there in the loop:
        ``v.expand(-1, 16) * 2``, but not ``torch.stack(...)``."""
        env = CompileEnvironment.current()
        seen: set[torch.fx.Node] = set()
        stack = [value]
        while stack:
            node = stack.pop()
            if not isinstance(node, torch.fx.Node) or node in seen:
                continue
            seen.add(node)
            val = node.meta.get("val")
            if (
                not isinstance(val, torch.Tensor)
                or val.ndim < -axis
                or env.known_equal(val.shape[axis], 1)
            ):
                continue
            if (
                not self._is_pointwise(node)
                # Beside a row of symbolic length a literal 16 is not known to be the
                # dim, and stays 16 lanes wide in the loop.
                or env.resolve_block_id(val.shape[axis]) != self.rdim.block_id
            ):
                return False
            stack.extend(node.all_input_nodes)
        return True

    @staticmethod
    def _is_pointwise(node: torch.fx.Node) -> bool:
        """Whether each element of ``node`` is computed from those of its inputs at the
        same place, counted from the last axis."""
        return node.target in _POINTWISE or (
            isinstance(node.target, torch._ops.OpOverload)
            and torch.Tag.pointwise in node.target.tags
            and not is_impure_node(node)
        )

    def _count_rdim_axes_in_val(self, val: object) -> int:
        """Count how many tensor axes reference ``self.rdim``.

        Handles single tensors and ``(tuple, list)`` of tensors (e.g. the
        ``var_mean`` op returns two tensors). Non-tensor values (scalars)
        contribute 0. The caller raises when the count exceeds 1, since
        the roller's per-axis chunking only makes sense for one rdim per
        node.
        """
        if not isinstance(val, (torch.Tensor, tuple, list)):
            return 0
        env = CompileEnvironment.current()
        rdim_block_id = self.rdim.block_id

        def count_for_tensor(t: torch.Tensor) -> int:
            return sum(env.get_block_id(size) == rdim_block_id for size in t.size())

        if isinstance(val, torch.Tensor):
            return count_for_tensor(val)
        return sum(
            count_for_tensor(item) for item in val if isinstance(item, torch.Tensor)
        )

    def _count_rdim_axes_in_subscript(
        self, target: object, index: object, *, hint: bool = False
    ) -> int:
        return len(self._rdim_axes_in_subscript(target, index, hint=hint))

    def _rdim_axes_in_subscript(
        self, target: object, index: object, *, hint: bool = False
    ) -> list[int]:
        """The axes in the LHS indexing pattern that match ``self.rdim``, counted
        from the last.

        Used for store/atomic ops with scalar values: their meta val carries
        no shape, so axis counts have to come from the indexing pattern
        itself. The shape is computed the same way as for loads, so the
        store and load resolve their slices to the same block_id.
        ``hint`` is ``compute_shape``'s: the index of ``hl.prefetch``.
        """
        if reaches_through_pointers(target) and target:
            # A stack tensor ``(tensor_like, dev_ptrs)``: the subscript
            # indexes the tensor-like's dims.
            assert isinstance(target, (list, tuple))
            target = target[0]
        if not isinstance(target, torch.fx.Node):
            return []
        target_val = target.meta.get("val")
        if not isinstance(target_val, torch.Tensor) or not isinstance(
            index, (list, tuple)
        ):
            return []
        from .indexing_strategy import SubscriptIndexing

        # FX records traced SymInt/Tensor index args (and symbolic slice bounds)
        # as torch.fx.Node references; compute_shape wants the underlying values,
        # the same form it receives at register_fake time (memory_ops.load).
        normalized = [*torch.fx.node.map_arg(index, lambda node: node.meta["val"])]
        shape = SubscriptIndexing.compute_shape(target_val, normalized, hint=hint)
        env = CompileEnvironment.current()
        rdim_block_id = self.rdim.block_id
        return [
            axis - len(shape)
            for axis, size in enumerate(shape)
            if env.get_block_id(size) == rdim_block_id
        ]

    def size_node(self, meta: dict[str, object]) -> torch.fx.Node:
        """Create a node that represents the size of the reduction dimension"""
        if self._size_node is not None:
            return self._size_node
        self._size_node = node = self.outer_graph.call_function(
            _get_symnode,
            (f"rdim{self.rdim.block_id}",),
            {},
        )
        node.meta.update(meta)
        node.meta["val"] = self.rdim.size
        node.meta["lowering"] = APIFuncLowering(_get_symnode)
        return node

    def start_new_graph(self) -> None:
        if self.inner_count == 0:
            return

        from .device_ir import eliminate_dead_code

        # The sweep is complete now: a merge from behind a loop can join it later than
        # the loop.
        if not HostFunction.current().compiler_state.names_share_variables:
            for statement in self._repeated:
                self._change_own_variables(statement)
        inner_nodes: dict[torch.fx.Node, torch.fx.Node] = self.inner_nodes
        outputs = {}
        inner_node_set = set(inner_nodes)
        for orig_node, inner_node in inner_nodes.items():
            # A later loop reading a value re-adds it (``readd`` below), so
            # only users outside the loops need it as an output.  Kept as one
            # for a later loop, it would stay live here with nothing here
            # reading it, loads included, and the CuTe DSL keeps a dead
            # cache-hint load (side-effecting inline asm) in the sweep.
            needs_output = orig_node not in self.outer_nodes and (
                self.is_reduction(orig_node)
                or any(
                    user not in inner_node_set
                    and not self.should_go_in_inner_graph(user)
                    for user in orig_node.users
                )
            )
            if needs_output and "val" not in orig_node.meta:
                # A tuple hl.reduce leaves the loop through its results.
                raise NotImplementedError(
                    "a tuple hl.reduce in another reduction loop than its results"
                )
            if needs_output:
                outputs[orig_node] = inner_node
            self.available.add(orig_node)
        graph = self.inner_graph
        graph.output([*outputs.values()])
        # Pass only the arguments the live nodes read: this loop's argument
        # list leaves out the values only its dead nodes read (the later loop
        # that re-adds those nodes reads them itself).
        eliminate_dead_code(graph)
        node_args = []
        for placeholder, arg in zip(
            graph.find_nodes(op="placeholder"), self.inner_args, strict=True
        ):
            if placeholder.users:
                node_args.append(arg)
            else:
                graph.erase_node(placeholder)
        # A loop left with nothing to compute (an impure outer node split it
        # off ahead of the loop reading its values) is not emitted.
        if any(node.op == "call_function" for node in graph.nodes):
            self._emit_loop(graph, node_args, [*outputs], next(iter(inner_nodes)))

        self.inner_args = []
        self.inner_graph = torch.fx.Graph()
        self.inner_nodes = {}
        self.inner_count = 0
        self.inner_available = set()
        self._inner_has_effect = False
        self._replayed_reads = set()
        self._repeated = []

        def readd(node: torch.fx.Node) -> None:
            if (
                node not in inner_nodes
                or node in self.inner_nodes
                or self.is_reduction(node)
            ):
                return
            if inner_nodes[node].op == "placeholder":
                # The loop read the value from outside it (an outer node, a
                # loop output), and so does this one: running it again here
                # would reload a per-row scalar on every iteration, after
                # any store to its tensor in between.
                self.get_inner_arg(node)
                return
            if self._has_effect(node):
                # A value used on both sides of a reduction would be recomputed
                # in the next sweep. Opaque effects and volatile results cannot
                # be replayed; keep this reduction persistent instead.
                self._record_replay_error(
                    "reduction sweeps cannot duplicate an effectful producer"
                )
            if self._reads_memory(node) and any(
                self._node_positions[node] < self._node_positions[effect]
                and self._effect_may_change_read(effect, node)
                for effect in self._effects_seen
            ):
                # Even a discarded assembly result can overwrite an earlier
                # load's storage. Replaying that load would combine the new
                # memory value with a reduction of the original value.
                self._record_replay_error(
                    "reduction sweeps cannot reload memory across an effect"
                )
            for n in node.all_input_nodes:
                readd(n)
            new_node = self.inner_graph.create_node(
                node.op,
                node.target,
                *map_arg((node.args, node.kwargs), self.get_inner_arg),
                name=node.name,
            )
            new_node.meta.update(node.meta)
            self.inner_nodes[node] = new_node
            if self._reads_memory(node):
                self._replayed_reads.add(node)
            if is_for_loop_target(node.target) or node.target is _if:
                self._repeated.append(node)

        # re-add any nodes that still have pending users
        for node in inner_nodes:
            if {*node.users} - self.seen:
                readd(node)

    def _change_own_variables(self, statement: torch.fx.Node) -> None:
        """Let the copy of ``statement`` in this sweep, a loop or a branch, change
        variables of its own, and a loop hand on every row that it changes.

            before = b * 4
            for t in range(3):
                b = a * 0.5
                a = a + 1.0
            later = b + before
            out[0, i] = a.sum(-1)
            out[1, i] = later.sum(-1)

        The first store ends a sweep, and the sweep of the second sum runs the loop once
        more.  It reads ``b`` alone, so it has no merge of ``a``, and it runs what
        ``later`` reads in the order of its operands.  On the left ``b`` and ``before``
        are wrong, on the right nothing is:

            for t in range(3):              b_0, a_0 = b, a
                b = a * 0.5                 for t in range(3):
                v = a + 1.0                     b_0 = a_0 * 0.5
            before = b * 4                      a_0 = a_0 + 1.0
            later = b + before              before = b * 4
                                            later = b_0 + before"""
        from .device_ir import control_flow_merges

        copied = self.inner_nodes[statement]
        for result, merge, ahead in control_flow_merges(
            statement, self.device_ir.graphs
        ):
            read = self.inner_nodes.get(merge)
            if read is None and (
                statement.target is _if
                # The result of a reduction is there only behind the sweep.
                or not self._count_rdim_axes_in_val(result.meta["val"])
            ):
                continue
            value = self.get_inner_arg(ahead)
            with self.inner_graph.inserting_before(copied):
                start = self.inner_graph.call_function(_tracing_ops._new_var, (value,))
            start.meta.update(ahead.meta)
            start.meta["lowering"] = APIFuncLowering(_tracing_ops._new_var)
            copied.replace_input_with(value, start)
            if read is not None:
                read.replace_input_with(value, start)
                continue
            last = self.inner_graph.call_function(
                operator.getitem, (copied, result.args[1])
            )
            last.meta.update(result.meta)
            handed_on = self.inner_graph.call_function(_tracing_ops._phi, (start, last))
            handed_on.meta.update(merge.meta)

    def _emit_loop(
        self,
        graph: torch.fx.Graph,
        node_args: list[torch.fx.Node],
        outputs: list[torch.fx.Node],
        first: torch.fx.Node,
    ) -> None:
        """Add ``graph`` as a reduction loop over the rolled block, called with
        ``node_args``, and give each of ``outputs`` (the original nodes whose
        values the loop returns, in order) its result in the outer graph, at
        the location of ``first``, the loop's first node."""
        node_args = [self._ahead_of_its_merge(arg) for arg in node_args]
        graph_id = self.device_ir.add_reduction_loop_graph(
            graph,
            block_index=self.rdim.block_id,
            node_args=node_args,
        )
        self.graphs_added.append(graph_id)

        location_meta = {
            "location": first.meta["location"],
            "stack_trace": first.meta.get("stack_trace", ""),
        }
        output_node = self.outer_graph.call_function(
            _for_loop,
            (graph_id, [0], [self.size_node(location_meta)], node_args),
            {},
        )
        output_node.meta.update(location_meta)
        output_node.meta["val"] = [n.meta["val"] for n in outputs]
        output_node.meta["lowering"] = APIFuncLowering(_for_loop)
        for i, orig_node in enumerate(outputs):
            self.outer_nodes[orig_node] = n = self.outer_graph.call_function(
                operator.getitem,
                (output_node, i),
                {},
            )
            n.meta.update(location_meta)
            n.meta["val"] = orig_node.meta["val"]
            n.meta["lowering"] = aten_lowering_dispatch[n.target](n)

    def _ahead_of_its_merge(self, value: torch.fx.Node) -> torch.fx.Node:
        """``value`` for a rolled loop, which stands where its reduction does.

        A loop or a branch ahead of it may have given ``value``'s variable
        another value since the source read it:

            a = x[row, :]              row_0 = row
            for t in range(3):         for t in range(3): row = row + 1
                row = row + 1          for roffset_1 in range(...):
            y = a.sum(-1)                  a = load(x + row_0 ...)

        The rolled loop then reads a copy from ahead of that statement.  Not in a
        kernel that updates a tensor in place: ``value`` may have to see that."""
        from .device_ir import copy_ahead_of
        from .device_ir import statements_that_rebind

        if HostFunction.current().compiler_state.updates_in_place:
            return value
        if value not in self._merged_values:
            graphs = self.device_ir.graphs
            statements = [*statements_that_rebind(value, graphs.__getitem__)]
            if not statements:
                return value
            self._merged_values[value] = copy_ahead_of(min(statements), value)
        return self._merged_values[value]

    def _reduction_arg(self, node: torch.fx.Node) -> torch.fx.Node:
        """Rebuild a literal stack and its pointwise consumers per chunk.

        The stack axis has no block symbol, so the roller leaves the full
        stack outside the loop. Only copy the selector and pure arithmetic
        into the sweep. The selected rows (including any loads or effects)
        remain outer arguments, as does the full stack for other readers.
        """
        size = self.rdim.size
        if not isinstance(size, int) or node not in self.outer_nodes:
            return self.get_inner_arg(node)

        if (needed := rebuilt_per_chunk(node, size)) is None:
            return self.get_inner_arg(node)

        copies: dict[torch.fx.Node, torch.fx.Node] = {}
        for original in sorted(needed):
            copied = self.inner_graph.node_copy(
                original,
                lambda arg: copies[arg] if arg in copies else self.get_inner_arg(arg),
            )
            if original.target is torch.ops.aten.stack.default:
                copied.meta["rolled_stack"] = self.rdim.block_id
            copies[original] = copied
        return copies[node]

    def get_inner_arg(self, node: torch.fx.Node) -> torch.fx.Node:
        """Get the input node for the inner graph"""
        if node in self.inner_nodes:
            return self.inner_nodes[node]
        if node.target is _get_symnode:
            # this is a fake node we can duplicate in both graphs
            self.inner_nodes[node] = new_node = self.inner_graph.create_node(
                node.op,
                node.target,
                node.args,
                node.kwargs,
                name=node.name,
            )
            new_node.meta.update(node.meta)
            return new_node
        # need to create a new placeholder arg in the inner graph
        outer_node = self.outer_nodes[node]
        if (
            outer_node.target in _duplicate_ops
            or outer_node.target is _tracing_ops._mask_to
        ):
            # These fake nodes can be duplicated.  So can a reduction's mask.  A
            # value that is the same along the dim, ``x[i, 0][None].expand(7)``,
            # is computed ahead of the loop, and its mask with it, where no
            # thread has a position in the dim.  Here the mask has one::
            #
            #     for roffset_1 in range(0, 7, 4):
            #         mask_1 = roffset_1 + thread < 7
            #         acc = acc + (expand if mask_1 else 0)
            #
            # Without it the last chunk adds 4 elements, not 3.  A dim that its
            # chunks fill has no ``mask_1``.  The masks of the value's other
            # dims, such as the rows of a partial tile, move into the loop too,
            # as they stand there for a value that the loop computes.
            self.inner_nodes[node] = new_node = self.inner_graph.create_node(
                node.op,
                node.target,
                *map_arg((node.args, node.kwargs), self.get_inner_arg),
                name=node.name,
            )
            new_node.meta.update(node.meta)
            return new_node
        placeholders = self.inner_graph.find_nodes(op="placeholder")
        with self.inner_graph.inserting_after(
            placeholders[-1] if placeholders else self.inner_graph._root
        ):
            self.inner_nodes[node] = placeholder = self.inner_graph.placeholder(
                outer_node.name
            )
            placeholder.meta.update(node.meta)
        self.inner_args.append(outer_node)
        return placeholder

    def cannot_roll_graph(
        self,
        graph: torch.fx.Graph,
        *,
        free_ranges: bool = True,
        reductions: bool = True,
    ) -> bool:
        """Check if a graph uses the rdim in a way no loop over it can take:
        a matmul, fixed indexing or ``dev_ptrs`` stacking with the rdim, or
        (with ``reductions``) a use along a non-tile axis
        (``has_unrollable_rdim_use``, which ``free_ranges`` goes to)."""
        return (
            self.has_matmul_with_rdim(graph)
            or self.has_indexing_along_rdim(graph)
            or self.has_stack_tensor_with_rdim(graph)
            or (
                reductions
                and self.has_unrollable_rdim_use(graph, free_ranges=free_ranges)
            )
        )

    def persistent_reason(self, graph: torch.fx.Graph) -> str | None:
        """Why no loop over the rdim can run what ``graph`` does along it, or None.  The
        dim stays persistent for it and keeps its ``reduction_loops`` slot, pinned
        (``ReductionLoopSpec.pinned``): older versions offered it."""
        if self.reads_padded_range(graph):
            return "its reductions read a range padded past its extent"
        # FlyDSL's persistent reductions read the 64 elements that their threads have, and
        # fold all 64 of a narrower dim.  Rolling the dim is refused there.
        backend = CompileEnvironment.current().backend
        if (
            backend.max_reduction_threads() is None
            or backend.walks_wide_persistent_reductions
        ) and self.reads_a_while_loop(graph):
            return "a while loop takes or changes a value along it"
        return None

    def reads_a_while_loop(self, graph: torch.fx.Graph) -> bool:
        """Whether a ``while`` loop of ``graph`` changes a value along the rdim or uses one
        from ahead of it, as in ``total = total + row.sum(-1)``.  Rolled, that generates
        this on Triton, where ``load`` exists only inside the first loop over the chunks:

            for roffset in tl.range(0, 65, _REDUCTION_BLOCK):
                load = tl.load(...)
            while while_cond:
                load_copy = load  # NameError: load is not defined
                for roffset in tl.range(0, 65, _REDUCTION_BLOCK):
                    sum_acc = sum_acc + load_copy

        One loop over the chunks around the ``while`` loop is no way out: it would run
        the ``while`` loop once for each chunk, each time from the first ``step``.  A row
        that the ``while`` loop loads itself rolls inside it."""
        from .device_ir import control_flow_child_graph_ids
        from .device_ir import uses_input

        graphs = self.device_ir.graphs
        return any(
            self._count_rdim_axes_in_val(loop.meta.get("val"))
            or any(
                self._count_rdim_axes_in_val(placeholder.meta.get("val"))
                and uses_input(placeholder, graphs.__getitem__)
                for graph_id in control_flow_child_graph_ids(loop)
                for placeholder in graphs[graph_id].graph.find_nodes(op="placeholder")
            )
            for loop in graph.find_nodes(op="call_function", target=_while_loop)
        )

    def has_matmul_with_rdim(self, graph: torch.fx.Graph) -> bool:
        """Check if a graph contains matmul operations with rdim inputs."""

        def is_matmul_with_rdim(node: torch.fx.Node) -> bool:
            """Check if a node is a matmul operation with rdim inputs."""
            if node.op != "call_function":
                return False

            # Check multiple matmul-family operations
            if node.target not in (
                torch.ops.aten.mm.default,
                torch.ops.aten.addmm.default,
                torch.ops.aten.bmm.default,
                torch.ops.aten.baddbmm.default,
                hl_dot,
                hl_dot_scaled,
            ):
                return False

            # Check if any inputs to matmul have rdim
            env = CompileEnvironment.current()
            for input_node in node.all_input_nodes:
                val = input_node.meta.get("val", None)
                if isinstance(val, torch.Tensor):
                    for size in val.size():
                        block_idx = env.get_block_id(size)
                        if block_idx == self.rdim.block_id:
                            return True
                        # A dimension with no block_id is not tiled,
                        # so the matmul operates on it in full and
                        # cannot be sliced by the roller.
                        if block_idx is None:
                            return True
            return False

        return any(is_matmul_with_rdim(node) for node in graph.nodes)

    def has_indexing_along_rdim(self, graph: torch.fx.Graph) -> bool:
        """Check if a graph reads fixed coordinates along the rdim.

        ``torch.gather(row, dim, index)`` reads ``row`` at any position of
        ``dim``, which one chunk of the rdim per loop iteration does not hold
        (Triton's ``tl.gather`` would pick positions within the chunk). Static
        slice/select likewise address the complete tensor, not each chunk.
        Slices whose result keeps the rdim axis (start zero, unit step and full
        end) remain rollable.
        """
        env = CompileEnvironment.current()
        for node in graph.nodes:
            if node.target not in (
                torch.ops.aten.gather.default,
                torch.ops.aten.slice.Tensor,
                torch.ops.aten.select.int,
            ):
                continue
            input_node = node.args[0]
            dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)
            assert isinstance(input_node, torch.fx.Node)
            assert isinstance(dim, int)
            val = input_node.meta["val"]
            assert isinstance(val, torch.Tensor)
            if env.get_block_id(val.size(dim)) != self.rdim.block_id:
                continue
            if node.target is torch.ops.aten.slice.Tensor:
                start, step = (
                    node.args[i]
                    if len(node.args) > i
                    else node.kwargs.get(key, default)
                    for i, key, default in (
                        (2, "start", None),
                        (4, "step", 1),
                    )
                )
                if (
                    (start is None or type(start) is int and start == 0)
                    and type(step) is int
                    and step == 1
                    and env.get_block_id(node.meta["val"].size(dim))
                    == self.rdim.block_id
                ):
                    # A literal end equal to the logical size can still erase
                    # the rdim symbol (its hint may be padded). Only a result
                    # carrying that same axis stays in the rolled inner graph.
                    continue
            return True
        return False

    def has_pinned_rdim(self) -> bool:
        """Check if a guard pinned the rdim's symbol to a constant.

        A reshape to a literal size (``x[t, :].reshape(t, 1, 64)``) or
        hl.specialize does: the rdim's dims then carry a plain int that
        ``get_block_id`` cannot tell from other dims of that size, so the
        roller would move only the nodes whose dims still name the symbol (a
        store) into the loop and leave the loads they read outside it.
        """
        return not self.rdim.var._sympy_().free_symbols

    def tied_rdims(self) -> list[int]:
        """The block ids of the other rdims a guard tied the rdim's block to.

        A literal dim (``BlockSizeInfo.literal_size``: a padded factory's, or
        that of a subscript of a padded ``hl.arange``) does not join a
        dynamic full slice of its size, but an elementwise op between the two
        guards their blocks equal and names its result by only one of them,
        as ``torch.where(hl.arange(n)[None, :] == t, -1.0, row)`` beside
        ``row = x[tile, :]`` does under dynamic shapes.  Rolling either dim
        would chunk the values that name it while the values that name the
        other keep its full extent, and the op between them would combine a
        chunk with the full extent (a shape mismatch on Triton).
        """
        env = CompileEnvironment.current()
        return [
            info.block_id
            for info in env.block_sizes
            if info.reduction
            and info.block_id != self.rdim.block_id
            and env.known_equal(info.var, self.rdim.var)
        ]

    def range_meets_full_slice(self, graph: torch.fx.Graph) -> bool:
        """Check if one op reads both a value computed from an ``iota`` on the
        rdim's lanes and a loaded one, such as ``x[tile, :] + hit`` for
        ``hit`` computed from ``hl.arange(n)[None, :]``.

        Versions that padded a subscript of a range to a power of two typed
        such an op with the padded size beside the load's dim of ``n``, which
        guarded that dim to the power of two
        (``DeviceIR._record_legacy_reduction_loops``).  Values that cross
        into control flow are not followed.
        """
        env = CompileEnvironment.current()

        def on_rdim(node: torch.fx.Node) -> bool:
            val = node.meta.get("val")
            return isinstance(val, torch.Tensor) and any(
                env.resolve_block_id(dim) == self.rdim.block_id for dim in val.size()
            )

        def reach(seeds: list[torch.fx.Node]) -> set[torch.fx.Node]:
            # The values on the rdim's lanes computed from ``seeds``.
            reached: set[torch.fx.Node] = set()
            stack = seeds
            while stack:
                node = stack.pop()
                if node in reached or not on_rdim(node):
                    continue
                reached.add(node)
                stack.extend(node.users)
            return reached

        ranges = reach(
            [
                node
                for node in graph.nodes
                if node.target is torch.ops.prims.iota.default
            ]
        )
        loads = reach(
            [node for node in graph.nodes if node.target is load and node not in ranges]
        )
        return not ranges.isdisjoint(loads)

    def has_unrollable_rdim_use(
        self, graph: torch.fx.Graph, *, free_ranges: bool = True
    ) -> bool:
        """Check if a graph reduces over the rdim along a non-tile axis, or
        reads a free ``iota`` over the rdim inside the loop.

        ``free_ranges=False`` checks only the reductions: versions before the
        free ``iota`` half had only that half.

        A reduction can only be rolled into a loop when the dimension being
        reduced is indexed by a re-bindable block index var (e.g. a ``hl.tile``
        axis or a ``[..., :]`` slice), so the producing load can be re-indexed
        in ``_REDUCTION_BLOCK``-sized chunks inside the loop.  An
        ``hl.arange(n)`` over the rdim rolls when its value names the rdim's
        symbol, so it moves into the loop and takes the chunk's positions,
        and it does not index a load directly.  Otherwise it is a fixed
        full-extent ``iota`` outside the loop, and any value inside the loop
        computed from it is wrong: a shape mismatch on Triton (issue #2643),
        an unrelated coordinate on CuTe.  Such reductions stay persistent, and
        so does the dim when no reduction reads the ``iota`` but a value
        inside the loop is computed from it, as in
        ``torch.where(cols[None, :] == t, -1.0, row)`` for
        ``cols = hl.arange(n)`` beside ``row = x[tile, :]``.

        On CuTe a free ``iota`` that only reductions read, through values
        computed outside the loop, still rolls when the computed-fragment
        lowering takes the reduction (``free_iota_reductions``): it re-reads
        the iota per chunk, and any other lowering refuses a rolled reduction
        of a value from outside its loop
        (``LoopedReductionStrategy.codegen_reduction``).

        Detected by walking back from each reduction over ``self.rdim`` and
        checking each input ``iota`` node sized to the rdim, and forward from
        each ``iota`` sized to the rdim outside the loop. The output-shape
        of a load is not a reliable signal: when the arange size coincides
        with another reduction of the same size,
        ``allocate_reduction_dimension`` unifies them and the load axis
        surfaces as the rdim symbol rather than a concrete int.
        """
        env = CompileEnvironment.current()
        rdim_block_id = self.rdim.block_id

        def is_rdim_iota(node: object) -> bool:
            if not (
                isinstance(node, torch.fx.Node)
                and node.op == "call_function"
                and node.target is torch.ops.prims.iota.default
            ):
                return False
            val = node.meta.get("val", None)
            return isinstance(val, torch.Tensor) and any(
                env.resolve_block_id(size) == rdim_block_id for size in val.size()
            )

        def indexes_load(node: torch.fx.Node) -> bool:
            # load(tensor, index_list, ...): an iota in the index list cannot
            # be re-indexed in chunks inside the reduction loop.
            return any(
                user.target is load
                and any(
                    node in (arg if isinstance(arg, (list, tuple)) else (arg,))
                    for arg in user.args
                )
                for user in node.users
            )

        def inside_loop(node: torch.fx.Node) -> bool:
            if is_for_loop_target(node.target) or node.target is _if:
                return True
            try:
                return self.should_go_in_inner_graph(node)
            except NotImplementedError:
                return True

        def read_inside_loop(iota: torch.fx.Node, *, control_flow: bool = True) -> bool:
            # Whether a value inside the loop is computed from ``iota``; a
            # reduction of a value from outside the loop ends the walk, and so
            # does control flow unless ``control_flow`` counts it as inside.
            seen: set[torch.fx.Node] = set()
            stack = list(iota.users)
            while stack:
                node = stack.pop()
                if node in seen:
                    continue
                seen.add(node)
                if self.is_reduction(node):
                    source = node.args[0]
                    if isinstance(source, torch.fx.Node) and inside_loop(source):
                        return True
                    continue
                if not control_flow and (
                    is_for_loop_target(node.target) or node.target is _if
                ):
                    continue
                if inside_loop(node):
                    return True
                stack.extend(node.users)
            return False

        def unrollable(reduction: torch.fx.Node) -> bool:
            free_iota = False
            seen: set[torch.fx.Node] = set()
            stack = list(reduction.all_input_nodes)
            while stack:
                node = stack.pop()
                if node in seen:
                    continue
                seen.add(node)
                stack.extend(node.all_input_nodes)
                if not is_rdim_iota(node) or (
                    inside_loop(node) and not indexes_load(node)
                ):
                    continue
                if (
                    indexes_load(node)
                    or not env.backend.rolls_free_iota_reductions()
                    or read_inside_loop(node)
                ):
                    return True
                free_iota = True
            if free_iota:
                # Only the reductions the backend's lowering takes over roll
                # (CuTe's computed fragments); every other lowering would
                # refuse them.
                if reduction not in env.backend.free_iota_reductions(
                    self.device_ir.graphs
                ):
                    return True
                reduction.meta[FREE_IOTA_REDUCTION_META] = True
            return False

        # A free ``iota`` read inside the loop keeps the dim persistent also
        # when no reduction reads it.  The walk does not enter control flow:
        # CuTe's rank-1 recurrences pass such a range into a branch, and
        # counting the branch as a read would take the dim from them
        # (test_cute_single_token_rank1_recurrence.py).  A range read only
        # pointwise inside control flow is therefore not caught here.
        return any(
            (self.is_reduction(node) and unrollable(node))
            or (
                free_ranges
                and is_rdim_iota(node)
                and not inside_loop(node)
                and read_inside_loop(node, control_flow=False)
            )
            for node in graph.nodes
        )

    def reads_padded_range(self, graph: torch.fx.Graph) -> bool:
        """Check if a reduction over the rdim reads a padded ``iota`` on the
        rdim's lanes.

        ``hl.arange(200)`` of a static extent that is not a power of two runs
        over 256 lanes, and a load over it, ``hl.load(x, [i, hl.arange(200)])``
        in a grid kernel, has the padded size 256: a reduction over the load
        gets a reduction dim of 256 that names neither the range nor the load.
        The roller leaves both outside a loop over that dim, at their full
        extent, so every chunk would fold the same values (a shape mismatch on
        Triton).  Such a dim stays persistent, as it does when the range is
        256 long (``has_unrollable_rdim_use``), but keeps its reduction_loops
        slot, pinned (``ReductionLoopSpec.pinned``): older versions offered it.

        The walk follows the values on the rdim's lanes back from each
        reduction over it, to one computed from a padded range
        (``_padded_iota_dims``) or a load indexed by one.  A range reduced away
        before does not reach the lanes: ``hl.arange(200).sum()`` scaling a
        row, or a 3000-column load summed beside a 4096-column row.
        """
        env = CompileEnvironment.current()
        size = self.rdim.size
        if not isinstance(size, int):
            if not env.logical_widths or not isinstance(size, torch.SymInt):
                return False
            # A selected length times a block size has a symbolic backing
            # (e.g. 8 * BLOCK). The roller leaves this whole vector outside
            # the loop just as it does for a literal padded range.
            size = self.rdim.numel

        def matches(dim: int | torch.SymInt) -> bool:
            if isinstance(size, int):
                return env.resolve_block_id(dim) == self.rdim.block_id
            return isinstance(dim, torch.SymInt) and dim._sympy_() == size

        def on_rdim(node: torch.fx.Node) -> bool:
            val = node.meta.get("val")
            return isinstance(val, torch.Tensor) and any(
                matches(dim) for dim in val.size()
            )

        # One walk over the graph, which meets a value on several paths.
        memo = PaddingMemo()

        def same_shape(node: torch.fx.Node, other: torch.fx.Node) -> bool:
            # ``known_equal``: comparing the symbolic sizes would add guards.
            val = node.meta.get("val")
            other_val = other.meta.get("val")
            return (
                isinstance(val, torch.Tensor)
                and isinstance(other_val, torch.Tensor)
                and val.ndim == other_val.ndim
                and all(map(env.known_equal, val.shape, other_val.shape))
            )

        def padded_to_rdim(node: torch.fx.Node, *, any_axis: bool) -> bool | None:
            """Whether a padded range's lanes are on an axis of ``node`` on the
            rdim's lanes, or with ``any_axis`` on any axis; None where no walk
            gives ``node`` padded dims (a reduction).  A load's dims are its
            indices' (``load_index_axes``): ``x[tile, rows, :]`` puts the
            range on its second dim, beside the 256 columns."""
            dims = _padded_iota_dims_once(node, False, memo)
            if (
                dims is None
                and node.target is load
                and (axes := load_index_axes(node)) is not None
            ):
                index = node.args[1]
                assert isinstance(index, (list, tuple))
                dims = padded_index_dims(
                    node.meta["val"].shape,
                    index,
                    axes,
                    lambda position: _padded_iota_dims_once(
                        index[position], False, memo
                    ),
                )
            if dims is None:
                return None
            val = node.meta.get("val")
            return any(
                length is not None
                and (
                    length.width
                    if isinstance(length, LiveLength)
                    else next_power_of_2(length)
                )
                == size
                and (
                    any_axis
                    or not isinstance(val, torch.Tensor)
                    or val.ndim != len(dims)
                    or matches(val.size(axis))
                )
                for axis, length in enumerate(dims)
            )

        for node in graph.nodes:
            if not self.is_reduction(node):
                continue
            seen: set[torch.fx.Node] = set()
            reduction = self._user_reduction(node) or node
            stack = [arg for arg in reduction.all_input_nodes if on_rdim(arg)]
            while stack:
                value = stack.pop()
                if value in seen:
                    continue
                seen.add(value)
                # A value's padded dims follow its inputs' onto its own axes:
                # in ``hl.arange(200)[:, None] * row[None, :]`` the range pads
                # the first axis, which has a reduction dim of its own, not the
                # row's columns.  Where the walk does not follow a value, an
                # input of its shape is padded on the same axes, and one of
                # another shape (the range a load's padded size comes from)
                # wherever it is padded.
                found = padded_to_rdim(value, any_axis=False)
                if found or (
                    found is None
                    and any(
                        padded_to_rdim(arg, any_axis=not same_shape(arg, value))
                        for arg in value.all_input_nodes
                    )
                ):
                    return True
                stack.extend(arg for arg in value.all_input_nodes if on_rdim(arg))
        return False

    def has_stack_tensor_with_rdim(self, graph: torch.fx.Graph) -> bool:
        """Check if a graph contains stack tensors with rdim inputs."""

        def is_stack_with_rdim(node: torch.fx.Node) -> bool:
            """Check if a node is a stack dev_ptr with rdim inputs."""
            if node.op != "call_function":
                return False

            if node.target not in _MEMORY_OPS:
                return False

            host_tensor = node.args[0]

            if not isinstance(host_tensor, tuple):
                return False

            # Check if stack dims have rdim
            if len(host_tensor) == 2:
                assert isinstance(host_tensor[1], torch.fx.Node)
                stack = host_tensor[1].meta.get("val", None)
                if isinstance(stack, torch.Tensor):
                    for size in stack.size():
                        block_idx = CompileEnvironment.current().get_block_id(size)
                        if block_idx == self.rdim.block_id:
                            return True
            return False

        return any(is_stack_with_rdim(node) for node in graph.nodes)

    def _reorder_for_fusion(self, graph: torch.fx.Graph) -> list[torch.fx.Node]:
        """Defer each reduction's outer tail (its store plus the scalar ops
        feeding it) past sibling reductions so the roller folds independent
        reductions over ``self.rdim`` into one loop sharing a single load.
        Nodes move only where data, memory, and side-effect ordering allow."""

        def is_deferrable(node: torch.fx.Node) -> bool:
            if node.op != "call_function" or self.should_go_in_inner_graph(node):
                return False
            if (target := memory_write_target(node)) is not None:
                if not isinstance(target, torch.fx.Node):
                    return False
                val = target.meta.get("val")
                if not isinstance(val, torch.Tensor):
                    return False
                origin = HostFunction.current().tensor_to_origin.get(val)
                return origin is not None and not origin.is_argument()
            return not (is_impure_node(node) or node.target is load)

        order: list[torch.fx.Node] = []
        deferred: list[torch.fx.Node] = []
        deferred_set: set[torch.fx.Node] = set()

        def flush_through(cutoff: int) -> None:
            # Preserve ordering among deferred nodes when releasing a dependency.
            order.extend(deferred[: cutoff + 1])
            del deferred[: cutoff + 1]
            deferred_set.intersection_update(deferred)

        for node in graph.nodes:
            if is_deferrable(node) and any(
                inp in deferred_set or self.is_reduction(inp)
                for inp in node.all_input_nodes
            ):
                deferred.append(node)
                deferred_set.add(node)
                continue
            if deferred:
                if node.op != "call_function" or is_impure_node(node):
                    flush_through(len(deferred) - 1)
                else:
                    is_load = node.target is load
                    inputs = set(node.all_input_nodes)
                    cutoff = -1
                    for i, deferred_node in enumerate(deferred):
                        if deferred_node in inputs or (
                            is_load and memory_write_target(deferred_node) is not None
                        ):
                            cutoff = i
                    if cutoff >= 0:
                        flush_through(cutoff)
            order.append(node)
        order.extend(deferred)
        return order

    def process(self, graph: torch.fx.Graph) -> torch.fx.Graph:
        nodes = list(
            self._reorder_for_fusion(graph) if self.enable_fusion else graph.nodes
        )
        self._node_positions = {node: i for i, node in enumerate(nodes)}
        for node in nodes:
            if node.op == "output" and self.allow_unbound_alias_facts:
                self.returns_reduction = any(
                    self.is_reduction(arg) for arg in node.all_input_nodes
                )
            has_effect = self._has_effect(node)
            if has_effect:
                # Include the current outer effect: flushing a producer before
                # it must not prepare a replay that will execute after it.
                self._effects_seen.append(node)
            is_follower = node in self.followers
            if is_follower:
                # A loop of its own keeps the program's order: what is ahead of the
                # follower covers the whole dim before it, and it does before what
                # is behind it.
                self.start_new_graph()
            if is_follower or self.should_go_in_inner_graph(node):
                if not all(
                    (n in self.available or n in self.inner_available)
                    for n in node.all_input_nodes
                ):
                    self.start_new_graph()
                reduction = self.is_reduction(node)
                read = self._reduction_arg if reduction else self.get_inner_arg
                new_node = self.inner_graph.create_node(
                    node.op,
                    node.target,
                    *map_arg((node.args, node.kwargs), read),
                    name=node.name,
                )
                new_node.meta.update(node.meta)
                if node.target is _if and has_effect and not self.legacy_control_flow:
                    self._split_scalar_arm(node, new_node)
                self.inner_nodes[node] = new_node
                self.inner_count += self.is_nontrivial(node)
                self._inner_has_effect |= has_effect
                if not reduction:
                    self.inner_available.add(node)
            else:
                if (
                    not all((n in self.available) for n in node.all_input_nodes)
                    or node.op == "output"
                    or (is_impure_node(node) and self.inner_count > 0)
                    or (self._reads_memory(node) and self._inner_has_effect)
                ):
                    self.start_new_graph()
                if has_effect and any(
                    self._effect_may_change_read(node, read)
                    for read in self._replayed_reads
                ):
                    # A previous flush may already have queued loads for the
                    # next sweep, without increasing inner_count. This effect
                    # will execute before those loads even when there is no
                    # new graph to flush yet.
                    self._record_replay_error(
                        "reduction sweeps cannot reload memory across an effect"
                    )
                new_node = self.outer_graph.create_node(
                    node.op,
                    node.target,
                    *map_arg((node.args, node.kwargs), self.outer_nodes.__getitem__),
                    name=node.name,
                )
                new_node.meta.update(node.meta)
                self.outer_nodes[node] = new_node
                self.outer_count += self.is_nontrivial(node)
                self.available.add(node)
            self.seen.add(node)
            if is_follower:
                self.start_new_graph()
        if self._replay_error is not None:
            raise self._replay_error
        return self.outer_graph

    def is_nontrivial(self, node: torch.fx.Node) -> bool:
        """Check if a node should be counting in (outer|inner)_count"""
        return node.op == "call_function" and node.target not in _duplicate_ops
