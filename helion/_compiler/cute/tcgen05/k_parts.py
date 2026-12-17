"""Sequential K-loop (K-parts) matcher for tcgen05 matmuls.

Recognizes a maximal chain of ``P >= 2`` sequential K-reduction ``hl.tile``
loops inside one outer ``hl.tile([M, N])`` loop that accumulate into a single
zero-initialized FP32 accumulator without observing any intermediate partial
sum::

    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k0 in hl.tile(k0):
            acc = torch.addmm(acc, a0[tile_m, tile_k0], w0[tile_n, tile_k0].T)
        for tile_k1 in hl.tile(k1):
            acc = torch.addmm(acc, a1[tile_m, tile_k1], w1[tile_n, tile_k1].T)
        out[tile_m, tile_n] = epilogue(acc)

Examples include multi-term GEMM sums (``ksum``), LoRA main+adapter projection
(``x @ W^T + t @ B^T`` with rank ``r`` as a second K-part), and backward input
gradients (``dg @ Wg + du @ Wu``).

When all parts share output tile axes, dtype, and operand majorities, the chain
lowers as ONE persistent tcgen05 pipeline: the TMA warp streams parts ``0..P-1``
back-to-back through one shared ``(sA, sB)`` ring (with hardware TMA zero-fill
on any partial ``K_p``), the MMA warp accumulates all ``sum(ceil(K_p / bk))``
K-tiles into one TMEM accumulator without draining between parts, and the final
dot's existing epilogue (``store_epilogue`` / ``pointwise_epilogue`` /
``swap_ab``) runs unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
import operator
from typing import TYPE_CHECKING

import torch

from ....language import _tracing_ops
from ....language._decorators import is_api_func
from ..register_loads import _host_memory_effects
from ..register_loads import host_load_is_readonly

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...compile_environment import CompileEnvironment
    from ...device_ir import ForLoopGraphInfo
    from ...device_ir import GraphInfo
    from ..cute_mma import _MmaOperandAnalysis


def _dot_operands(
    node: torch.fx.Node,
) -> tuple[torch.fx.Node, torch.fx.Node, torch.fx.Node] | None:
    """Return ``(acc, lhs, rhs)`` for an accumulating ``aten.addmm`` or
    ``hl.dot(..., acc=acc)`` node, or ``None``."""
    if node.op != "call_function" or node.kwargs:
        return None
    if node.target is torch.ops.aten.addmm.default:
        if len(node.args) != 3:
            return None
        acc, lhs, rhs = node.args
    else:
        if not (is_api_func(node.target) and node.target.__name__ == "dot"):
            return None
        if len(node.args) not in (3, 4):
            return None
        if len(node.args) == 4 and node.args[3] not in (None, torch.float32):
            return None
        lhs, rhs, acc = node.args[0], node.args[1], node.args[2]
    if not (
        isinstance(acc, torch.fx.Node)
        and isinstance(lhs, torch.fx.Node)
        and isinstance(rhs, torch.fx.Node)
    ):
        return None
    return acc, lhs, rhs


@dataclass(frozen=True)
class KPartTerm:
    """One sequential K-loop term of a matched K-parts accumulation chain."""

    for_loop_node: torch.fx.Node
    dot_node: torch.fx.Node
    operands: _MmaOperandAnalysis
    k_size: int
    k_block_id: int


@dataclass(frozen=True)
class KPartsMatch:
    """Verified sequential K-loop chain feeding one tcgen05 accumulator."""

    parts: tuple[KPartTerm, ...]
    primary_k_index: int
    anchor_dot: torch.fx.Node
    absorbed_dots: frozenset[torch.fx.Node]
    absorbed_for_loops: frozenset[torch.fx.Node]

    @property
    def primary_k_block_id(self) -> int:
        return self.parts[self.primary_k_index].k_block_id

    def is_anchor_for_k_loop(self, node: torch.fx.Node, k_block_id: int) -> bool:
        return node is self.anchor_dot and self.parts[-1].k_block_id == k_block_id

    def primary_operands_view(
        self, operands: _MmaOperandAnalysis
    ) -> _MmaOperandAnalysis:
        primary_op = self.parts[self.primary_k_index].operands
        if operands.swapped:
            primary_op = primary_op.swapped_view()
        return replace(
            operands,
            lhs=replace(operands.lhs, block_ids=primary_op.lhs.block_ids),
            rhs=replace(operands.rhs, block_ids=primary_op.rhs.block_ids),
        )


def _find_graph_for_node(
    node: torch.fx.Node, graphs: Sequence[GraphInfo]
) -> GraphInfo | None:
    for graph_info in graphs:
        if graph_info.graph is node.graph:
            return graph_info
    return None


def _find_for_loop_call(
    graph_id: int, graphs: Sequence[GraphInfo]
) -> tuple[GraphInfo, torch.fx.Node] | None:
    for graph_info in graphs:
        for n in graph_info.graph.nodes:
            if (
                n.op == "call_function"
                and n.target is _tracing_ops._for_loop
                and len(n.args) >= 4
                and n.args[0] == graph_id
            ):
                return graph_info, n
    return None


def _single_dot_in_k_loop(
    graph_info: ForLoopGraphInfo,
) -> tuple[torch.fx.Node, torch.fx.Node, torch.fx.Node, torch.fx.Node] | None:
    """If ``graph_info`` is a single-dot 1-D K-loop returning ``[dot]`` with
    the dot's accumulator fed directly from the loop's sole placeholder, return
    ``(dot_node, acc_node, lhs_node, rhs_node)``; else ``None``."""
    from ..cute_mma import _collect_node_dependencies
    from ..cute_mma import _loop_holds_only
    from ..cute_mma import _mma_result_can_be_deferred

    if len(graph_info.block_ids) != 1:
        return None
    placeholders = list(graph_info.graph.find_nodes(op="placeholder"))
    if len(placeholders) != 1:
        return None
    out_node = graph_info.graph.output_node()
    out_args = out_node.args[0] if out_node.args else None
    if not (
        isinstance(out_args, (list, tuple))
        and len(out_args) == 1
        and isinstance(out_args[0], torch.fx.Node)
    ):
        return None
    dot_node = out_args[0]
    ops = _dot_operands(dot_node)
    if ops is None:
        return None
    acc_node, lhs_node, rhs_node = ops
    # Verify acc_node traces directly to the loop's single placeholder.
    cur = acc_node
    while (
        cur.op == "call_function"
        and cur.target is _tracing_ops._new_var
        and len(cur.args) == 1
        and isinstance(cur.args[0], torch.fx.Node)
    ):
        cur = cur.args[0]
    if cur is not placeholders[0]:
        return None
    if not _mma_result_can_be_deferred(dot_node):
        return None
    if not _loop_holds_only(graph_info.graph, _collect_node_dependencies(dot_node)):
        return None
    return dot_node, acc_node, lhs_node, rhs_node


def _for_loop_static_k(loop_node: torch.fx.Node) -> int | None:
    """Return positive static int K for ``_for_loop(gid, [0], [K], [carry])``."""
    if len(loop_node.args) < 4:
        return None
    begin = loop_node.args[1]
    end = loop_node.args[2]
    carries = loop_node.args[3]
    if not (
        isinstance(begin, (list, tuple))
        and len(begin) == 1
        and begin[0] == 0
        and isinstance(end, (list, tuple))
        and len(end) == 1
        and type(end[0]) is int
        and end[0] > 0
        and isinstance(carries, (list, tuple))
        and len(carries) == 1
        and isinstance(carries[0], torch.fx.Node)
    ):
        return None
    return int(end[0])


def _prev_loop_from_carry(
    cur_loop: torch.fx.Node, carry: torch.fx.Node
) -> torch.fx.Node | None:
    """If ``carry`` is ``_phi(prev_init, getitem(prev_loop, 0))`` whose ONLY
    users are ``cur_loop`` and ``cur_loop``'s own closing ``_phi``, return
    ``prev_loop``."""
    if (
        carry.op != "call_function"
        or carry.target is not _tracing_ops._phi
        or len(carry.args) != 2
    ):
        return None
    if len(cur_loop.users) != 1:
        return None
    (cur_getitem,) = cur_loop.users
    cur_phi = (
        next(iter(cur_getitem.users), None) if len(cur_getitem.users) == 1 else None
    )
    allowed_users = {cur_loop}
    if (
        cur_phi is not None
        and cur_phi.op == "call_function"
        and cur_phi.target is _tracing_ops._phi
        and len(cur_phi.args) == 2
        and cur_phi.args[0] is carry
        and cur_phi.args[1] is cur_getitem
    ):
        allowed_users.add(cur_phi)
    if set(carry.users) != allowed_users:
        return None
    getitem = carry.args[1]
    if (
        not isinstance(getitem, torch.fx.Node)
        or getitem.op != "call_function"
        or getitem.target is not operator.getitem
        or len(getitem.args) != 2
        or getitem.args[1] != 0
        or len(getitem.users) != 1
    ):
        return None
    prev_loop = getitem.args[0]
    if (
        not isinstance(prev_loop, torch.fx.Node)
        or prev_loop.op != "call_function"
        or prev_loop.target is not _tracing_ops._for_loop
        or len(prev_loop.users) != 1
    ):
        return None
    return prev_loop


def _next_loop_from_loop(loop_node: torch.fx.Node) -> torch.fx.Node | None:
    """If ``loop_node`` feeds exclusively into ``getitem(loop, 0) -> _phi``
    whose ONLY users are ``next_loop`` and ``next_loop``'s closing ``_phi``,
    return ``next_loop``."""
    if len(loop_node.users) != 1:
        return None
    (getitem,) = loop_node.users
    if (
        getitem.op != "call_function"
        or getitem.target is not operator.getitem
        or len(getitem.args) != 2
        or getitem.args[1] != 0
        or len(getitem.users) != 1
    ):
        return None
    (phi,) = getitem.users
    if (
        phi.op != "call_function"
        or phi.target is not _tracing_ops._phi
        or len(phi.args) != 2
        or phi.args[1] is not getitem
    ):
        return None
    for_users = [
        u
        for u in phi.users
        if u.op == "call_function"
        and u.target is _tracing_ops._for_loop
        and len(u.args) >= 4
        and isinstance(u.args[3], (list, tuple))
        and len(u.args[3]) == 1
        and u.args[3][0] is phi
    ]
    if len(for_users) != 1:
        return None
    next_loop = for_users[0]
    if len(next_loop.users) != 1:
        return None
    (next_getitem,) = next_loop.users
    next_phi = (
        next(iter(next_getitem.users), None) if len(next_getitem.users) == 1 else None
    )
    allowed_users = {next_loop}
    if (
        next_phi is not None
        and next_phi.op == "call_function"
        and next_phi.target is _tracing_ops._phi
        and len(next_phi.args) == 2
        and next_phi.args[0] is phi
        and next_phi.args[1] is next_getitem
    ):
        allowed_users.add(next_phi)
    if set(phi.users) != allowed_users:
        return None
    return next_loop


def _outer_has_intervening_effects(
    outer_graph_info: GraphInfo,
    graphs: Sequence[GraphInfo],
    first_loop: torch.fx.Node,
    last_loop: torch.fx.Node,
    chain_loops: set[torch.fx.Node],
) -> bool:
    """Ensure no side effect or other control-flow op sits between ``first_loop``
    and ``last_loop`` in ``outer_graph_info`` so absorbing earlier loops into
    ``last_loop`` cannot reorder across any observable effect."""
    nodes = list(outer_graph_info.graph.nodes)
    start_idx = nodes.index(first_loop)
    end_idx = nodes.index(last_loop)
    effect_nodes = {eff for eff, _target in _host_memory_effects(graphs, loads=True)}
    for node in nodes[start_idx + 1 : end_idx]:
        if node in chain_loops:
            continue
        if node in effect_nodes:
            return True
        if node.op == "call_function" and node.target in (
            _tracing_ops._for_loop,
            _tracing_ops._for_loop_step,
            _tracing_ops._while_loop,
            _tracing_ops._if,
        ):
            return True
    return False


def _operand_tma_stride_16b_aligned(tensor: torch.Tensor, *, k_major: bool) -> bool:
    """Verify the non-contiguous 2-D TMA stride is positive and 16-byte aligned
    and the contiguous axis has unit stride (required by SM100 TensorMap)."""
    if tensor.ndim != 2:
        return False
    s0, s1 = tensor.stride()
    elem = tensor.element_size()
    if k_major:
        # Row-major [M, K] or [N, K]: stride(1) == 1, stride(0) * elem % 16 == 0.
        return s1 == 1 and s0 > 0 and (s0 * elem) % 16 == 0
    # Column-major [M, K] or row-major [K, N]: the outer stride along the
    # non-contiguous axis must be 16-byte aligned.
    if s1 == 1:
        return s0 > 0 and (s0 * elem) % 16 == 0
    if s0 == 1:
        return s1 > 0 and (s1 * elem) % 16 == 0
    return False


def k_parts_tensors_base_aligned(env: CompileEnvironment, match: KPartsMatch) -> bool:
    """Check 16-byte base alignment for every part's A and B tensors."""
    from ..memory_ops import tensor_proven_base_alignment

    for part in match.parts:
        if (
            tensor_proven_base_alignment(env, part.operands.lhs.source_fake, (16,))
            != 16
        ):
            return False
        if (
            tensor_proven_base_alignment(env, part.operands.rhs.source_fake, (16,))
            != 16
        ):
            return False
    return True


_LATER_SEEDED_MMA_CACHE_META_KEY = "_helion_cute_later_seeded_mma_cache"


def has_later_seeded_mma_loop(
    dot_node: torch.fx.Node,
    *,
    graphs: Sequence[GraphInfo] | None,
) -> bool:
    """Whether ``dot_node`` sits in a ``_for_loop`` followed in the same outer
    graph by another ``_for_loop`` containing a seeded matmul accumulator.

    When such a sequential chain is not absorbed into one K-parts pipeline
    (for example because of mixed majorities, an observed intermediate sum, an
    intervening store, mismatched dtypes, or unaligned strides), the earlier
    loop must not run standalone tcgen05 and strip root lane loops needed by
    the later seeded loop.
    """
    if graphs is None or len(graphs) < 3:
        return False
    cache_key = tuple(id(gi.graph) for gi in graphs)
    cached = dot_node.meta.get(_LATER_SEEDED_MMA_CACHE_META_KEY)
    if cached is not None and cached[0] == cache_key:
        return cached[1]
    result = _has_later_seeded_mma_loop_uncached(dot_node, graphs=graphs)
    dot_node.meta[_LATER_SEEDED_MMA_CACHE_META_KEY] = (cache_key, result)
    return result


def _has_later_seeded_mma_loop_uncached(
    dot_node: torch.fx.Node,
    *,
    graphs: Sequence[GraphInfo],
) -> bool:
    from ...device_ir import ForLoopGraphInfo
    from ..cute_mma import _is_zero_init_acc_node

    inner_gi = _find_graph_for_node(dot_node, graphs)
    if not isinstance(inner_gi, ForLoopGraphInfo):
        return False
    outer_hit = _find_for_loop_call(inner_gi.graph_id, graphs)
    if outer_hit is None:
        return False
    outer_gi, cur_loop = outer_hit
    graph_by_id = {gi.graph_id: gi for gi in graphs}
    seen_cur = False
    for node in outer_gi.graph.nodes:
        if node is cur_loop:
            seen_cur = True
            continue
        if not seen_cur:
            continue
        if (
            node.op == "call_function"
            and node.target is _tracing_ops._for_loop
            and len(node.args) >= 4
            and isinstance(node.args[0], int)
            and isinstance(
                (later_gi := graph_by_id.get(node.args[0])), ForLoopGraphInfo
            )
        ):
            for later_node in later_gi.graph.nodes:
                ops = _dot_operands(later_node)
                if ops is not None and not _is_zero_init_acc_node(
                    ops[0], graphs=graphs
                ):
                    return True
    return False


_K_PARTS_CACHE_META_KEY = "_helion_cute_k_parts_match_cache"


def match_k_parts_chain(
    dot_node: torch.fx.Node,
    *,
    graphs: Sequence[GraphInfo] | None,
    env: CompileEnvironment,
) -> KPartsMatch | None:
    """Match a maximal sequential K-loop accumulation chain containing
    ``dot_node``, or return ``None``."""
    if graphs is None or len(graphs) < 3:
        return None
    cache_key = (id(env), tuple(id(gi.graph) for gi in graphs))
    cached = dot_node.meta.get(_K_PARTS_CACHE_META_KEY)
    if cached is not None and cached[0] == cache_key:
        return cached[1]
    result = _match_k_parts_chain_uncached(dot_node, graphs=graphs, env=env)
    dot_node.meta[_K_PARTS_CACHE_META_KEY] = (cache_key, result)
    return result


def _match_k_parts_chain_uncached(
    dot_node: torch.fx.Node,
    *,
    graphs: Sequence[GraphInfo],
    env: CompileEnvironment,
) -> KPartsMatch | None:
    from ...device_ir import ForLoopGraphInfo
    from ..cute_mma import _analyze_mma_operands
    from ..cute_mma import _is_zero_init_acc_node

    inner_gi = _find_graph_for_node(dot_node, graphs)
    if not isinstance(inner_gi, ForLoopGraphInfo):
        return None
    if _single_dot_in_k_loop(inner_gi) is None:
        return None
    outer_hit = _find_for_loop_call(inner_gi.graph_id, graphs)
    if outer_hit is None:
        return None
    outer_gi, cur_loop = outer_hit

    # Walk backward to the first loop of the carry chain.
    head = cur_loop
    seen_loops: set[torch.fx.Node] = {head}
    while True:
        carries = head.args[3] if len(head.args) >= 4 else None
        if not (isinstance(carries, (list, tuple)) and len(carries) == 1):
            break
        carry = carries[0]
        if not isinstance(carry, torch.fx.Node):
            break
        prev = _prev_loop_from_carry(head, carry)
        if prev is None or prev in seen_loops:
            break
        seen_loops.add(prev)
        head = prev

    # Walk forward from head to collect all loops in program order.
    chain_loops: list[torch.fx.Node] = [head]
    tail = head
    while True:
        nxt = _next_loop_from_loop(tail)
        if nxt is None or nxt in chain_loops:
            break
        chain_loops.append(nxt)
        tail = nxt

    if len(chain_loops) < 2 or cur_loop not in chain_loops:
        return None

    # Initial carry into chain_loops[0] must be zero-initialized.
    init_carries = chain_loops[0].args[3]
    if not (
        isinstance(init_carries, (list, tuple))
        and len(init_carries) == 1
        and isinstance(init_carries[0], torch.fx.Node)
        and _is_zero_init_acc_node(init_carries[0], graphs=graphs)
    ):
        return None

    if _outer_has_intervening_effects(
        outer_gi, graphs, chain_loops[0], chain_loops[-1], set(chain_loops)
    ):
        return None

    graph_by_id = {gi.graph_id: gi for gi in graphs}
    # Scope read-only checks to the outer root and its descendant subgraphs.
    phase_graphs: list[GraphInfo] = [outer_gi]
    seen_gids: set[int] = {outer_gi.graph_id}
    pending_gis: list[GraphInfo] = [outer_gi]
    while pending_gis:
        cur_gi = pending_gis.pop()
        for n in cur_gi.graph.nodes:
            if n.op == "call_function" and n.target in (
                _tracing_ops._for_loop,
                _tracing_ops._for_loop_step,
                _tracing_ops._while_loop,
                _tracing_ops._if,
            ):
                for a in n.args[:3]:
                    if isinstance(a, int) and a not in seen_gids and a in graph_by_id:
                        seen_gids.add(a)
                        child = graph_by_id[a]
                        phase_graphs.append(child)
                        pending_gis.append(child)
    parts: list[KPartTerm] = []
    for loop_node in chain_loops:
        k_size = _for_loop_static_k(loop_node)
        if k_size is None:
            return None
        gid = loop_node.args[0]
        gi = graph_by_id.get(gid) if isinstance(gid, int) else None
        if not isinstance(gi, ForLoopGraphInfo):
            return None
        parsed = _single_dot_in_k_loop(gi)
        if parsed is None:
            return None
        d_node, _acc_node, lhs_node, rhs_node = parsed
        op = _analyze_mma_operands(lhs_node, rhs_node, env)
        if op is None:
            return None
        if (
            op.has_leading_passthrough
            or op.lhs.logical_fake.ndim != 2
            or op.rhs.logical_fake.ndim != 2
            or op.lhs.cast_dtype is not None
            or op.rhs.cast_dtype is not None
            or op.lhs.mma_dtype
            not in (torch.bfloat16, torch.float16, torch.float8_e4m3fn)
            or op.rhs.mma_dtype != op.lhs.mma_dtype
            or op.rhs.rhs_is_grouped
        ):
            return None
        if op.lhs.mma_dtype == torch.float8_e4m3fn and (
            op.lhs.matrix_major != "row" or op.rhs.matrix_major != "col"
        ):
            return None
        if not (
            host_load_is_readonly(op.lhs.load, env, phase_graphs, allow_unbound=True)
            and host_load_is_readonly(
                op.rhs.load, env, phase_graphs, allow_unbound=True
            )
        ):
            return None
        if not (
            _operand_tma_stride_16b_aligned(
                op.lhs.source_fake, k_major=op.lhs.matrix_major == "row"
            )
            and _operand_tma_stride_16b_aligned(
                op.rhs.source_fake, k_major=op.rhs.matrix_major == "col"
            )
        ):
            return None
        if parts:
            p0 = parts[0].operands
            if (
                env.canonical_block_id(op.m_block_id)
                != env.canonical_block_id(p0.m_block_id)
                or env.canonical_block_id(op.n_block_id)
                != env.canonical_block_id(p0.n_block_id)
                or op.lhs.mma_dtype != p0.lhs.mma_dtype
                or op.lhs.matrix_major != p0.lhs.matrix_major
                or op.rhs.matrix_major != p0.rhs.matrix_major
                or op.lhs.source_to_logical_order != p0.lhs.source_to_logical_order
                or op.rhs.source_to_logical_order != p0.rhs.source_to_logical_order
                or op.lhs.matrix_rows != p0.lhs.matrix_rows
                or op.rhs.matrix_cols != p0.rhs.matrix_cols
            ):
                return None
        parts.append(
            KPartTerm(
                for_loop_node=loop_node,
                dot_node=d_node,
                operands=op,
                k_size=k_size,
                k_block_id=op.k_block_id,
            )
        )

    primary_k_index = max(range(len(parts)), key=lambda i: (parts[i].k_size, -i))
    parts_tuple = tuple(parts)
    return KPartsMatch(
        parts=parts_tuple,
        primary_k_index=primary_k_index,
        anchor_dot=parts_tuple[-1].dot_node,
        absorbed_dots=frozenset(p.dot_node for p in parts_tuple[:-1]),
        absorbed_for_loops=frozenset(p.for_loop_node for p in parts_tuple[:-1]),
    )
