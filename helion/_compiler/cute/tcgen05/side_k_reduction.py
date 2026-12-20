"""General side K-reduction and per-row side stores on tcgen05 operand-A prologues.

Recognizes a row-wise FP32 K-reduction over TMA-staged operand A (and any shared
``OperandPrologueMatch.side_2d`` buffers) that feeds the matmul's epilogue as
per-row column vectors (plus optional write-only 1-D per-row FP32 side outputs
such as ``rstd[tile_m] = r``), in either of two equivalent IR forms:

1. **Same-loop form** (e.g. ``rms_fold_mm``, ``layernorm_fold_mm``,
   ``rmsnorm_mm_reordered``, ``residual_rmsnorm_mm``)::

       for tile_m, tile_n in hl.tile([m, n]):
           ss = hl.zeros([tile_m], dtype=torch.float32)
           acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
           for tile_k in hl.tile(k):
               xk = x[tile_m, tile_k]
               ss = ss + torch.sum(f(xk), dim=-1)
               acc = torch.addmm(acc, g(xk), w[tile_k, tile_n])
           r = post(ss)
           rstd[tile_m] = r  # optional ASideKRowStore
           out[tile_m, tile_n] = epilogue(acc, r[:, None])

2. **Preceding-loop form** (e.g. multi-consumer QKV RMSNorm/LayerNorm)::

       for tile_m, tile_n in hl.tile([m, n]):
           s2 = hl.zeros([tile_m], dtype=torch.float32)
           for tile_k in hl.tile(k):
               s2 = s2 + torch.sum(f(h[tile_m, tile_k]), dim=-1)
           r = post(s2)
           rstd[tile_m] = r  # optional ASideKRowStore
           acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
           for tile_k2 in hl.tile(k):
               acc = torch.addmm(acc, h[tile_m, tile_k2], w[tile_k2, tile_n])
           out[tile_m, tile_n] = epilogue(acc, r[:, None])

Built directly on the unified :mod:`.operand_prologue` 3-stage barrier protocol
and :mod:`.pointwise_epilogue` FX-DAG TensorSSA lowering
(``lower_fx_dag_to_tensorssa`` / ``emit_fx_dag``).
"""

from __future__ import annotations

import ast
import dataclasses
import operator
from typing import TYPE_CHECKING
from typing import Literal

import torch

from ....language import _tracing_ops
from ....language import atomic_ops
from ....language import creation_ops
from ....language import matmul_ops
from ....language import memory_ops
from ....language import view_ops
from .. import cute_epilogue as _ce
from ..register_loads import has_opaque_inline_asm
from ..register_loads import host_load_is_readonly
from ..register_loads import host_storage_is_exclusive
from ..tcgen05_constants import TCGEN05_PROLOGUE_XFORM_BARRIER_ID
from .operand_prologue import OperandPrologueMatch
from .operand_prologue import _emit_mn_vec_preload_and_hoist
from .operand_prologue import _emit_ready_arrive_and_advance
from .operand_prologue import _eval_prologue_chunk
from .operand_prologue import _final_convert_to_mma
from .operand_prologue import _k_vec_1d_expr
from .operand_prologue import dtype_str
from .operand_prologue import xform_groups
from .pointwise_epilogue import LoweredFxDag
from .pointwise_epilogue import PointwiseInputSpec
from .pointwise_epilogue import emit_fx_dag
from .pointwise_epilogue import lower_fx_dag_to_tensorssa

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...compile_environment import CompileEnvironment
    from ...device_function import DeviceFunction
    from ...device_ir import ForLoopGraphInfo
    from ...device_ir import GraphInfo
    from ..cute_mma import _MmaOperandInfo


# Maximum number of parallel side K-reduction terms (e.g. 2 for LayerNorm's
# s1 = sum(h) and s2 = sum(h*h)) and post-reduction epilogue column-vector
# terminals (e.g. mean[:, None] and rstd[:, None]).
_MAX_SIDE_K_TERMS = 2
_MAX_SIDE_K_POST_TERMINALS = 2
_SIDE_K_ROW_STORE_DTYPES = frozenset({torch.float32})
_SIDE_K_REDUCTION_CACHE_META_KEY = "_helion_cute_side_k_reduction_match_cache"


@dataclasses.dataclass(frozen=True)
class ASideKReductionTerm:
    """One per-row FP32 K-reduction accumulator ``acc += sum(elem_node, dim=-1)``
    over TMA-staged operand A (and optional shared ``a_prologue.side_2d``
    operands), lowered directly via :func:`lower_fx_dag_to_tensorssa`."""

    reduce_acc_init: torch.fx.Node
    reduce_phi: torch.fx.Node
    elem_node: torch.fx.Node
    elem_dag: LoweredFxDag
    primary_loads_in_reduce: tuple[torch.fx.Node, ...]
    side_loads_in_reduce: tuple[tuple[str, torch.fx.Node], ...]


@dataclasses.dataclass(frozen=True)
class ASideKRowStore:
    """Verified 1-D per-row FP32 side store (``rstd[tile_m] = r``) writing a
    post-terminal FP32 statistic once per row from the tcgen05 epilogue."""

    store_node: torch.fx.Node
    post_terminal: torch.fx.Node
    dst_tensor: torch.Tensor


@dataclasses.dataclass(frozen=True)
class ASideKReductionMatch:
    """Verified side K-reduction (1 or 2 parallel row sums) over TMA-staged
    operand A feeding the epilogue as per-row FP32 column vectors."""

    mode: Literal["same_loop", "preceding_loop"]
    terms: tuple[ASideKReductionTerm, ...]
    post_terminals: tuple[torch.fx.Node, ...]
    post_dag: LoweredFxDag
    post_scalars: tuple[torch.fx.Node, ...]
    reduce_for_loop: torch.fx.Node | None
    reduce_loop_graph: ForLoopGraphInfo
    k_loop_nodes: frozenset[torch.fx.Node]
    root_nodes_to_suppress: frozenset[torch.fx.Node]
    row_stores: tuple[ASideKRowStore, ...] = ()

    @property
    def post_terminal_nodes(self) -> frozenset[torch.fx.Node]:
        return frozenset(self.post_terminals)

    @property
    def reduce_load_nodes(self) -> frozenset[torch.fx.Node]:
        out: set[torch.fx.Node] = set()
        for term in self.terms:
            out.update(term.primary_loads_in_reduce)
            out.update(node for _, node in term.side_loads_in_reduce)
        return frozenset(out)


@dataclasses.dataclass(frozen=True)
class SideKReductionEpilogueHandles:
    """Device-codegen handles shared between the transform warps and the
    epilogue warps for a side K-reduction."""

    post_terminals: tuple[torch.fx.Node, ...]
    stat_vars: tuple[str, ...]
    sStats_ptr: str
    stats_ready_mbar: str
    stats_empty_mbar: str
    stats_cons_state: str
    cta_m: int
    bn: int
    acc_stages: int
    # Tuple of (post_terminal_idx, tensor_arg_name, stride0) for 1-D per-row
    # FP32 side outputs (e.g. ``rstd[tile_m] = r``) emitted once at n == 0.
    row_stores: tuple[tuple[int, str, int | str], ...] = ()


def _find_graph_for_node(
    node: torch.fx.Node, graphs: Sequence[GraphInfo]
) -> GraphInfo | None:
    for gi in graphs:
        if gi.graph is node.graph:
            return gi
    return None


def _is_zeros_row_init(
    node: torch.fx.Node, *, m_block_id: int, env: CompileEnvironment
) -> bool:
    """Whether ``node`` is ``hl.zeros([tile_m], dtype=torch.float32)``."""
    if (
        node.op != "call_function"
        or node.target is not creation_ops.full
        or len(node.args) < 3
    ):
        return False
    shape_arg, fill_val, dtype_arg = node.args[0], node.args[1], node.args[2]
    if (
        not isinstance(shape_arg, (list, tuple))
        or len(shape_arg) != 1
        or fill_val != 0.0
        or dtype_arg is not torch.float32
    ):
        return False
    s0 = shape_arg[0]
    s0_val = s0.meta.get("val") if isinstance(s0, torch.fx.Node) else s0
    bid = env.resolve_block_id(s0_val)
    return bid is not None and env.canonical_block_id(bid) == env.canonical_block_id(
        m_block_id
    )


def _match_sum_update_in_graph(
    output_node: torch.fx.Node,
    acc_placeholder: torch.fx.Node,
) -> torch.fx.Node | None:
    """Match ``acc_next = _new_var(acc_placeholder) + sum(elem, dim=-1)`` (in
    either operand order) and return ``elem``."""
    if (
        output_node.op != "call_function"
        or output_node.target is not torch.ops.aten.add.Tensor
        or output_node.kwargs
        or len(output_node.args) != 2
    ):
        return None
    a0, a1 = output_node.args
    if not isinstance(a0, torch.fx.Node) or not isinstance(a1, torch.fx.Node):
        return None

    def _is_acc_carrier(n: torch.fx.Node) -> bool:
        if n is acc_placeholder:
            return True
        return (
            n.op == "call_function"
            and n.target is _tracing_ops._new_var
            and len(n.args) == 1
            and n.args[0] is acc_placeholder
        )

    if _is_acc_carrier(a0):
        sum_node = a1
    elif _is_acc_carrier(a1):
        sum_node = a0
    else:
        return None

    if (
        sum_node.op != "call_function"
        or sum_node.target is not torch.ops.aten.sum.dim_IntList
        or sum_node.kwargs
        or len(sum_node.args) < 2
    ):
        return None
    if len(sum_node.args) >= 3 and sum_node.args[2]:
        return None
    elem, dims = sum_node.args[0], sum_node.args[1]
    if not isinstance(elem, torch.fx.Node) or not isinstance(dims, (list, tuple)):
        return None
    if list(dims) not in ([-1], [1]):
        return None
    # Require an explicit FP32 sum so fusing across the whole K cannot drop
    # low-precision per-tile sum rounding or overflow semantics.
    if (
        _ce._node_tensor_dtype(sum_node) is not torch.float32
        or _ce._node_tensor_dtype(elem) is not torch.float32
    ):
        return None
    return elem


def _is_colvec_broadcast_node(node: torch.fx.Node) -> bool:
    """Whether ``node`` broadcasts a 1-D ``[tile_m]`` tensor to ``[tile_m, 1]``."""
    if node.op != "call_function":
        return False
    if node.target is view_ops.subscript and len(node.args) == 2:
        idx = node.args[1]
        return (
            isinstance(idx, (list, tuple))
            and len(idx) == 2
            and isinstance(idx[0], slice)
            and idx[0].start is None
            and idx[0].stop is None
            and idx[0].step is None
            and idx[1] is None
        )
    if node.target is torch.ops.aten.unsqueeze.default and len(node.args) == 2:
        return node.args[1] in (1, -1)
    return False


def _match_side_k_row_store(
    store_node: torch.fx.Node,
    value_node: torch.fx.Node,
    *,
    m_block_id: int,
    m_size: int | torch.SymInt,
    env: CompileEnvironment,
    graphs: Sequence[GraphInfo],
) -> ASideKRowStore | None:
    """Match an unmasked 1-D per-row side store ``rstd[tile_m] = r`` where
    ``rstd`` is a write-only 1-D ``[m_size]`` FP32 host tensor with no other
    loads, stores, or atomics aliasing its storage across ``graphs``."""
    if (
        store_node.op != "call_function"
        or store_node.target is not memory_ops.store
        or store_node.kwargs
        or len(store_node.args) < 3
        or store_node.args[2] is not value_node
        or (len(store_node.args) >= 4 and store_node.args[3] is not None)
    ):
        return None
    val_meta = value_node.meta.get("val")
    if not (
        isinstance(val_meta, torch.Tensor)
        and val_meta.ndim == 1
        and val_meta.dtype == torch.float32
    ):
        return None
    dst_node = store_node.args[0]
    if not (
        isinstance(dst_node, torch.fx.Node)
        and dst_node.op == "call_function"
        and dst_node.target is _tracing_ops._host_tensor
    ):
        return None
    dst_val = dst_node.meta.get("val")
    if not (
        isinstance(dst_val, torch.Tensor)
        and dst_val.ndim == 1
        and dst_val.dtype in _SIDE_K_ROW_STORE_DTYPES
        and env.known_equal(dst_val.shape[0], m_size)
    ):
        return None
    idx = store_node.args[1]
    if not isinstance(idx, (list, tuple)) or len(idx) != 1:
        return None
    i0 = idx[0]
    i0_val = i0.meta.get("val") if isinstance(i0, torch.fx.Node) else i0
    bid = env.resolve_block_id(i0_val)
    if bid is None or env.canonical_block_id(bid) != env.canonical_block_id(m_block_id):
        return None
    if has_opaque_inline_asm(graphs) or not host_storage_is_exclusive(
        dst_val, (store_node,), env, graphs, allow_unbound=True
    ):
        return None
    return ASideKRowStore(
        store_node=store_node,
        post_terminal=value_node,
        dst_tensor=dst_val,
    )


def _trace_post_dag_to_colvec_broadcasts(
    carrier_phis: Sequence[torch.fx.Node],
    *,
    m_block_id: int,
    m_size: int | torch.SymInt,
    env: CompileEnvironment,
    graphs: Sequence[GraphInfo],
) -> (
    tuple[tuple[torch.fx.Node, ...], set[torch.fx.Node], tuple[ASideKRowStore, ...]]
    | None
):
    """Walk forward from ``carrier_phis`` through a 1-D root-graph DAG until
    ``[:, None]`` broadcast users (and optional 1-D per-row side stores such as
    ``rstd[tile_m] = r``); return ``(ordered_post_terminals, chain_nodes, row_stores)``."""
    if not carrier_phis:
        return None
    root_graph = carrier_phis[0].graph
    chain: set[torch.fx.Node] = set(carrier_phis)
    queue: list[torch.fx.Node] = list(carrier_phis)
    terminal_set: set[torch.fx.Node] = set()
    row_stores: list[ASideKRowStore] = []
    seen_row_store_nodes: set[torch.fx.Node] = set()
    while queue:
        cur = queue.pop(0)
        users = list(cur.users)
        if not users:
            return None
        for u in users:
            if u.graph is not root_graph:
                return None
            if _is_colvec_broadcast_node(u):
                terminal_set.add(cur)
                continue
            if u.op == "call_function" and u.target is memory_ops.store:
                rs = _match_side_k_row_store(
                    u,
                    cur,
                    m_block_id=m_block_id,
                    m_size=m_size,
                    env=env,
                    graphs=graphs,
                )
                if rs is None:
                    return None
                if u not in seen_row_store_nodes:
                    seen_row_store_nodes.add(u)
                    row_stores.append(rs)
                terminal_set.add(cur)
                continue
            val = u.meta.get("val")
            if not isinstance(val, torch.Tensor) or val.ndim != 1:
                return None
            if u not in chain:
                if len(chain) >= 64:
                    return None
                chain.add(u)
                queue.append(u)
    if not (1 <= len(terminal_set) <= _MAX_SIDE_K_POST_TERMINALS):
        return None
    ordered = tuple(n for n in root_graph.nodes if n in terminal_set)
    if len(ordered) != len(terminal_set):
        return None
    return ordered, chain, tuple(row_stores)


def _find_root_for_loop_call(
    graphs: Sequence[GraphInfo], target_graph_id: int
) -> tuple[GraphInfo, torch.fx.Node] | None:
    from ...device_ir import RootGraphInfo

    for gi in graphs:
        if not isinstance(gi, RootGraphInfo):
            continue
        for node in gi.graph.nodes:
            if (
                node.op == "call_function"
                and node.target is _tracing_ops._for_loop
                and node.args
                and node.args[0] == target_graph_id
            ):
                return gi, node
    return None


def _find_phi_for_loop_output(
    for_loop_node: torch.fx.Node, out_idx: int, init_node: torch.fx.Node
) -> tuple[torch.fx.Node, torch.fx.Node] | None:
    """Locate ``(getitem, _phi)`` in ``RootGraphInfo`` for output ``out_idx``."""
    getitem_node: torch.fx.Node | None = None
    for u in for_loop_node.users:
        if (
            u.op == "call_function"
            and u.target is operator.getitem
            and len(u.args) == 2
            and u.args[0] is for_loop_node
            and u.args[1] == out_idx
        ):
            getitem_node = u
            break
    if getitem_node is None or len(getitem_node.users) != 1:
        return None
    phi = next(iter(getitem_node.users))
    if (
        phi.op != "call_function"
        or phi.target is not _tracing_ops._phi
        or len(phi.args) != 2
        or phi.args[0] is not init_node
        or phi.args[1] is not getitem_node
    ):
        return None
    return getitem_node, phi


def _all_broadcast_users_feed_matmul_stores(
    *,
    mma_node: torch.fx.Node,
    mma_gi: ForLoopGraphInfo,
    mma_for_loop: torch.fx.Node,
    ordered_terminals: Sequence[torch.fx.Node],
) -> bool:
    """Verify every forward path from every ``[:, None]`` broadcast user of
    every post-terminal ends exclusively in ``memory_ops.store`` value inputs
    that also depend on ``mma_node``'s loop output."""
    out_node = next((n for n in mma_gi.graph.nodes if n.op == "output"), None)
    if out_node is None or not out_node.args:
        return False
    raw_out = out_node.args[0]
    mma_out_idx: int | None = None
    if raw_out is mma_node:
        mma_out_idx = 0
    elif isinstance(raw_out, (list, tuple)):
        for i, item in enumerate(raw_out):
            if item is mma_node:
                mma_out_idx = i
                break
    if mma_out_idx is None or len(mma_for_loop.args) < 4:
        return False
    inits = mma_for_loop.args[3]
    if not isinstance(inits, (list, tuple)) or mma_out_idx >= len(inits):
        return False
    mma_init = inits[mma_out_idx]
    if not isinstance(mma_init, torch.fx.Node):
        return False
    phi_pair = _find_phi_for_loop_output(mma_for_loop, mma_out_idx, mma_init)
    if phi_pair is None:
        return False
    _, mma_phi = phi_pair
    root_graph = mma_phi.graph

    mma_reachable: set[torch.fx.Node] = {mma_phi}
    mma_stores: set[torch.fx.Node] = set()
    q: list[torch.fx.Node] = [mma_phi]
    while q:
        cur = q.pop()
        for u in cur.users:
            if u.graph is not root_graph:
                continue
            if u.op == "call_function" and u.target is memory_ops.store:
                if len(u.args) >= 3 and u.args[2] is cur:
                    mma_stores.add(u)
                continue
            if u not in mma_reachable:
                mma_reachable.add(u)
                q.append(u)
    if not mma_stores:
        return False

    bc_nodes: list[torch.fx.Node] = [
        u for pt in ordered_terminals for u in pt.users if _is_colvec_broadcast_node(u)
    ]
    if not bc_nodes:
        return False
    visited: set[torch.fx.Node] = set(bc_nodes)
    stack: list[torch.fx.Node] = list(bc_nodes)
    while stack:
        cur = stack.pop()
        if not cur.users:
            return False
        for u in cur.users:
            if u.graph is not root_graph:
                return False
            if u.op == "call_function" and u.target is memory_ops.store:
                if u not in mma_stores or len(u.args) < 3 or u.args[2] is not cur:
                    return False
                continue
            if u.op == "output":
                return False
            if u.op == "call_function" and (
                u.target in atomic_ops.ATOMIC_OPS or u.target is _tracing_ops._for_loop
            ):
                return False
            if u not in visited:
                visited.add(u)
                stack.append(u)
    return True


def _host_tensor_arg_name(load_node: torch.fx.Node) -> str | None:
    if not _ce._is_helion_load_node(load_node) or not load_node.args:
        return None
    src = load_node.args[0]
    if (
        isinstance(src, torch.fx.Node)
        and src.op == "call_function"
        and src.target is _tracing_ops._host_tensor
        and src.args
        and isinstance(src.args[0], str)
    ):
        return src.args[0]
    return None


def _verify_matching_row_major_2d_load(
    load_node: torch.fx.Node,
    *,
    m_block_id: int,
    k_block_id: int,
    m_size: int,
    k_size: int,
    mma_dtype: torch.dtype,
    env: CompileEnvironment,
    graphs: Sequence[GraphInfo],
) -> str | None:
    """Verify ``load_node`` is an unmasked, read-only, row-major 2-D
    ``[m_size, k_size]`` load indexed by ``[m_block_id, k_block_id]`` with
    dtype ``mma_dtype``, and return its host tensor arg name."""
    if not _ce._is_helion_load_node(load_node) or len(load_node.args) < 2:
        return None
    if load_node.kwargs or (len(load_node.args) >= 3 and load_node.args[2] is not None):
        return None
    hname = _host_tensor_arg_name(load_node)
    if hname is None:
        return None
    src_node = load_node.args[0]
    assert isinstance(src_node, torch.fx.Node)
    tensor = src_node.meta.get("val")
    if not (
        isinstance(tensor, torch.Tensor)
        and tensor.ndim == 2
        and tensor.dtype is mma_dtype
        and env.known_equal(tensor.shape[0], m_size)
        and env.known_equal(tensor.shape[1], k_size)
        and env.known_equal(tensor.stride()[1], 1)
    ):
        return None
    idx = load_node.args[1]
    if not isinstance(idx, (list, tuple)) or len(idx) != 2:
        return None
    b0 = env.resolve_block_id(
        idx[0].meta.get("val") if isinstance(idx[0], torch.fx.Node) else idx[0]
    )
    b1 = env.resolve_block_id(
        idx[1].meta.get("val") if isinstance(idx[1], torch.fx.Node) else idx[1]
    )
    if (
        b0 is None
        or b1 is None
        or env.canonical_block_id(b0) != env.canonical_block_id(m_block_id)
        or env.canonical_block_id(b1) != env.canonical_block_id(k_block_id)
    ):
        return None
    if not host_load_is_readonly(load_node, env, graphs, allow_unbound=True):
        return None
    return hname


def _lower_reduce_elem_dag(
    elem_node: torch.fx.Node,
    *,
    lhs_host_name: str,
    allowed_side_names: set[str],
    m_block_id: int,
    k_block_id: int,
    m_size: int,
    k_size: int,
    mma_dtype: torch.dtype,
    reduce_graph: torch.fx.Graph,
    env: CompileEnvironment,
    graphs: Sequence[GraphInfo],
) -> (
    tuple[
        LoweredFxDag,
        tuple[torch.fx.Node, ...],
        tuple[tuple[str, torch.fx.Node], ...],
        set[torch.fx.Node],
    ]
    | None
):
    """Collect 2-D load leaves under ``elem_node`` inside ``reduce_graph`` and
    lower ``elem_node`` directly via :func:`lower_fx_dag_to_tensorssa`."""
    primary_loads: list[torch.fx.Node] = []
    side_loads: list[tuple[str, torch.fx.Node]] = []
    leaf_specs: dict[torch.fx.Node, PointwiseInputSpec] = {}
    visited: set[torch.fx.Node] = set()

    def _collect(n: torch.fx.Node) -> bool:
        if n in visited:
            return True
        if n.graph is not reduce_graph or n.op != "call_function":
            return False
        if _ce._is_helion_load_node(n):
            hname = _verify_matching_row_major_2d_load(
                n,
                m_block_id=m_block_id,
                k_block_id=k_block_id,
                m_size=m_size,
                k_size=k_size,
                mma_dtype=mma_dtype,
                env=env,
                graphs=graphs,
            )
            if hname is None:
                return False
            if hname == lhs_host_name:
                primary_loads.append(n)
            elif hname in allowed_side_names:
                side_loads.append((hname, n))
            else:
                return False
            visited.add(n)
            leaf_specs[n] = PointwiseInputSpec(
                name=n.name,
                fx_dtype=mma_dtype,
                actual_dtype=mma_dtype,
                is_tensor=True,
                operand_index=None,
            )
            return True
        if n.target is _tracing_ops._get_symnode:
            visited.add(n)
            return True
        visited.add(n)
        return all(_collect(inp) for inp in n.all_input_nodes)

    if not _collect(elem_node) or not primary_loads:
        return None
    elem_dag = lower_fx_dag_to_tensorssa([elem_node], leaf_specs, packed_math=True)
    if elem_dag is None:
        return None
    out_spec = elem_dag.output_specs.get(elem_node)
    if out_spec is None or not out_spec.is_tensor:
        return None
    return elem_dag, tuple(primary_loads), tuple(side_loads), visited


def _lower_post_dag(
    ordered_terminals: Sequence[torch.fx.Node],
    carrier_phis: Sequence[torch.fx.Node],
) -> tuple[LoweredFxDag, tuple[torch.fx.Node, ...], set[torch.fx.Node]] | None:
    """Lower all post-reduction 1-D scalar terminals in one shared multi-root
    :class:`LoweredFxDag` over scalar FP32 ``carrier_phis`` and runtime scalars."""
    root_graph = ordered_terminals[0].graph
    carrier_set = frozenset(carrier_phis)
    leaf_specs: dict[torch.fx.Node, PointwiseInputSpec] = {
        phi: PointwiseInputSpec(
            name=phi.name,
            fx_dtype=torch.float32,
            actual_dtype=torch.float32,
            is_tensor=False,
            operand_index=None,
        )
        for phi in carrier_phis
    }
    post_scalars: list[torch.fx.Node] = []
    seen_scalars: set[torch.fx.Node] = set()
    used_carriers: set[torch.fx.Node] = set()
    visited: set[torch.fx.Node] = set()

    def _collect(n: torch.fx.Node) -> bool:
        if n in carrier_set:
            used_carriers.add(n)
            return True
        if n in visited:
            return True
        if n.graph is not root_graph:
            return False
        if n.op == "placeholder":
            sval = n.meta.get("val")
            if isinstance(sval, bool):
                sdt = torch.bool
            elif isinstance(sval, (int, torch.SymInt)):
                sdt = torch.int32
            elif isinstance(sval, (float, torch.SymFloat)):
                sdt = torch.float32
            else:
                return False
            visited.add(n)
            if n not in seen_scalars:
                seen_scalars.add(n)
                post_scalars.append(n)
                leaf_specs[n] = PointwiseInputSpec(
                    name=n.name,
                    fx_dtype=sdt,
                    actual_dtype=sdt,
                    is_tensor=False,
                    operand_index=None,
                )
            return True
        if n.op != "call_function":
            return False
        if _ce._is_helion_load_node(n):
            return False
        if n.target is _tracing_ops._get_symnode:
            sval = n.meta.get("val")
            if isinstance(sval, (int, torch.SymInt)) and not isinstance(sval, bool):
                visited.add(n)
                return True
            if isinstance(sval, (float, torch.SymFloat)):
                visited.add(n)
                if n not in seen_scalars:
                    seen_scalars.add(n)
                    post_scalars.append(n)
                    leaf_specs[n] = PointwiseInputSpec(
                        name=n.name,
                        fx_dtype=torch.float32,
                        actual_dtype=torch.float32,
                        is_tensor=False,
                        operand_index=None,
                    )
                return True
            return False
        visited.add(n)
        return all(_collect(inp) for inp in n.all_input_nodes)

    for pt in ordered_terminals:
        if not _collect(pt):
            return None
    if used_carriers != carrier_set:
        return None
    post_dag = lower_fx_dag_to_tensorssa(ordered_terminals, leaf_specs)
    if post_dag is None:
        return None
    for pt in ordered_terminals:
        ospec = post_dag.output_specs.get(pt)
        if (
            ospec is None
            or ospec.is_tensor
            or ospec.fx_dtype is not torch.float32
            or ospec.actual_dtype is not torch.float32
        ):
            return None
    return post_dag, tuple(post_scalars), visited


def match_a_side_k_reduction(
    mma_node: torch.fx.Node,
    lhs_operand: _MmaOperandInfo,
    rhs_operand: _MmaOperandInfo,
    *,
    a_prologue: OperandPrologueMatch | None = None,
    graphs: Sequence[GraphInfo] | None,
    env: CompileEnvironment,
) -> ASideKReductionMatch | None:
    """Cached wrapper around :func:`_match_a_side_k_reduction_uncached`."""
    if not graphs:
        return None
    cache = mma_node.meta.get(_SIDE_K_REDUCTION_CACHE_META_KEY)
    if not isinstance(cache, dict):
        cache = {}
        mma_node.meta[_SIDE_K_REDUCTION_CACHE_META_KEY] = cache
    key = (
        id(env),
        tuple(id(g.graph) for g in graphs),
        a_prologue is not None,
    )
    if key in cache:
        return cache[key]
    result = _match_a_side_k_reduction_uncached(
        mma_node,
        lhs_operand,
        rhs_operand,
        a_prologue=a_prologue,
        graphs=graphs,
        env=env,
    )
    cache[key] = result
    return result


def _match_a_side_k_reduction_uncached(
    mma_node: torch.fx.Node,
    lhs_operand: _MmaOperandInfo,
    rhs_operand: _MmaOperandInfo,
    *,
    a_prologue: OperandPrologueMatch | None,
    graphs: Sequence[GraphInfo],
    env: CompileEnvironment,
) -> ASideKReductionMatch | None:
    from ...device_ir import ForLoopGraphInfo

    if (
        lhs_operand.is_leading_passthrough
        or rhs_operand.is_leading_passthrough
        or lhs_operand.matrix_major != "row"
        or lhs_operand.mma_dtype not in (torch.bfloat16, torch.float16)
    ):
        return None
    if a_prologue is not None and (
        a_prologue.side != "A"
        or a_prologue.raw_mode != "inplace"
        or a_prologue.is_batched
        or a_prologue.is_mn_major
        or a_prologue.is_packed_int4
        or a_prologue.group_vecs
        or any(leaf.mode != "sw128" for leaf in a_prologue.side_2d)
    ):
        return None
    m_size = lhs_operand.matrix_rows
    k_size = rhs_operand.matrix_rows
    # Epilogue handoff requires ``cta_m == 128``: 2-CTA ``bm=256`` handles both
    # whole and partial-M / small-M shapes via TMA zero-fill + clipped TMA
    # store; 1-CTA ``bm=128`` handles whole 128-row-multiple M shapes.
    if (
        not isinstance(m_size, int)
        or m_size <= 0
        or not isinstance(k_size, int)
        or k_size < 64
        or k_size % 64 != 0
    ):
        return None
    lhs_host_name = _host_tensor_arg_name(lhs_operand.load)
    if lhs_host_name is None:
        return None
    allowed_side_names: set[str] = set()
    if a_prologue is not None:
        for sf in a_prologue.side_2d:
            sn = _host_tensor_arg_name(sf.load_node)
            if sn is not None and sn != lhs_host_name:
                allowed_side_names.add(sn)
    mma_gi = _find_graph_for_node(mma_node, graphs)
    if not isinstance(mma_gi, ForLoopGraphInfo) or len(mma_gi.block_ids) != 1:
        return None
    root_pair = _find_root_for_loop_call(graphs, mma_gi.graph_id)
    if root_pair is None:
        return None
    root_gi, mma_for_loop = root_pair
    m_block_id = lhs_operand.matrix_row_block_id
    k_block_id = rhs_operand.matrix_row_block_id

    def _finish_match(
        *,
        mode: Literal["same_loop", "preceding_loop"],
        reduce_gi: ForLoopGraphInfo,
        reduce_for_loop_node: torch.fx.Node,
        raw_terms: Sequence[
            tuple[int, torch.fx.Node, torch.fx.Node, set[torch.fx.Node]]
        ],
        k_bid_reduce: int,
    ) -> ASideKReductionMatch | None:
        if not (1 <= len(raw_terms) <= _MAX_SIDE_K_TERMS):
            return None
        terms: list[ASideKReductionTerm] = []
        suppress_root: set[torch.fx.Node] = set()
        all_k_nodes: set[torch.fx.Node] = set()
        carrier_phis: list[torch.fx.Node] = []
        for reduce_out_idx, reduce_acc_init, elem_node, extra_k_nodes in raw_terms:
            lowered = _lower_reduce_elem_dag(
                elem_node,
                lhs_host_name=lhs_host_name,
                allowed_side_names=allowed_side_names,
                m_block_id=m_block_id,
                k_block_id=k_bid_reduce,
                m_size=m_size,
                k_size=k_size,
                mma_dtype=lhs_operand.mma_dtype,
                reduce_graph=reduce_gi.graph,
                env=env,
                graphs=graphs,
            )
            if lowered is None:
                return None
            elem_dag, primary_loads, side_loads, vk = lowered
            phi_pair = _find_phi_for_loop_output(
                reduce_for_loop_node, reduce_out_idx, reduce_acc_init
            )
            if phi_pair is None:
                return None
            getitem_node, reduce_phi = phi_pair
            if not set(reduce_acc_init.users) <= {reduce_for_loop_node, reduce_phi}:
                return None
            carrier_phis.append(reduce_phi)
            suppress_root.update((reduce_acc_init, getitem_node, reduce_phi))
            all_k_nodes.update(vk)
            all_k_nodes.update(extra_k_nodes)
            terms.append(
                ASideKReductionTerm(
                    reduce_acc_init=reduce_acc_init,
                    reduce_phi=reduce_phi,
                    elem_node=elem_node,
                    elem_dag=elem_dag,
                    primary_loads_in_reduce=primary_loads,
                    side_loads_in_reduce=side_loads,
                )
            )

        post_info = _trace_post_dag_to_colvec_broadcasts(
            carrier_phis,
            m_block_id=m_block_id,
            m_size=m_size,
            env=env,
            graphs=graphs,
        )
        if post_info is None:
            return None
        ordered_terminals, post_chain_nodes, row_stores = post_info
        if not _all_broadcast_users_feed_matmul_stores(
            mma_node=mma_node,
            mma_gi=mma_gi,
            mma_for_loop=mma_for_loop,
            ordered_terminals=ordered_terminals,
        ):
            return None
        lowered_post = _lower_post_dag(ordered_terminals, carrier_phis)
        if lowered_post is None:
            return None
        post_dag, post_scalars, post_visited = lowered_post
        suppress_root.update(post_chain_nodes)
        suppress_root.update(post_visited - set(post_scalars))
        suppress_root.update(rs.store_node for rs in row_stores)
        if mode == "preceding_loop":
            suppress_root.add(reduce_for_loop_node)
        return ASideKReductionMatch(
            mode=mode,
            terms=tuple(terms),
            post_terminals=ordered_terminals,
            post_dag=post_dag,
            post_scalars=post_scalars,
            reduce_for_loop=(
                reduce_for_loop_node if mode == "preceding_loop" else None
            ),
            reduce_loop_graph=reduce_gi,
            k_loop_nodes=frozenset(all_k_nodes) if mode == "same_loop" else frozenset(),
            root_nodes_to_suppress=frozenset(suppress_root),
            row_stores=row_stores,
        )

    # --- Form 1: same_loop ---
    out_node = next((n for n in mma_gi.graph.nodes if n.op == "output"), None)
    if out_node is not None and isinstance(out_node.args[0], (list, tuple)):
        loop_outputs = list(out_node.args[0])
        placeholders = [n for n in mma_gi.graph.nodes if n.op == "placeholder"]
        loop_inits = (
            list(mma_for_loop.args[3])
            if len(mma_for_loop.args) > 3
            and isinstance(mma_for_loop.args[3], (list, tuple))
            else []
        )
        if (
            2 <= len(loop_outputs) <= 1 + _MAX_SIDE_K_TERMS
            and len(placeholders) >= len(loop_outputs)
            and len(loop_inits) >= len(loop_outputs)
            and mma_node in loop_outputs
        ):
            raw_terms: list[
                tuple[int, torch.fx.Node, torch.fx.Node, set[torch.fx.Node]]
            ] = []
            all_non_mma_matched = True
            for idx, out_val in enumerate(loop_outputs):
                if out_val is mma_node:
                    continue
                if not isinstance(out_val, torch.fx.Node):
                    all_non_mma_matched = False
                    break
                init_n = loop_inits[idx]
                if not isinstance(init_n, torch.fx.Node) or not _is_zeros_row_init(
                    init_n, m_block_id=m_block_id, env=env
                ):
                    all_non_mma_matched = False
                    break
                elem = _match_sum_update_in_graph(out_val, placeholders[idx])
                if elem is None:
                    all_non_mma_matched = False
                    break
                extra_k = {out_val}
                for a in out_val.args:
                    if isinstance(a, torch.fx.Node):
                        extra_k.add(a)
                raw_terms.append((idx, init_n, elem, extra_k))
            if all_non_mma_matched and raw_terms:
                matched = _finish_match(
                    mode="same_loop",
                    reduce_gi=mma_gi,
                    reduce_for_loop_node=mma_for_loop,
                    raw_terms=raw_terms,
                    k_bid_reduce=k_block_id,
                )
                if matched is not None:
                    return matched

    # --- Form 2: preceding_loop ---
    mma_begin = mma_for_loop.args[1] if len(mma_for_loop.args) > 1 else None
    mma_end = mma_for_loop.args[2] if len(mma_for_loop.args) > 2 else None
    for node in root_gi.graph.nodes:
        if node is mma_for_loop:
            break
        if (
            node.op != "call_function"
            or node.target is not _tracing_ops._for_loop
            or len(node.args) < 4
        ):
            continue
        red_gid, red_begin, red_end, red_inits = node.args[:4]
        if red_begin != mma_begin or red_end != mma_end:
            continue
        if (
            not isinstance(red_gid, int)
            or not isinstance(red_inits, (list, tuple))
            or not (1 <= len(red_inits) <= _MAX_SIDE_K_TERMS)
            or any(
                not isinstance(init_n, torch.fx.Node)
                or not _is_zeros_row_init(init_n, m_block_id=m_block_id, env=env)
                for init_n in red_inits
            )
        ):
            continue
        red_gi = next((g for g in graphs if g.graph_id == red_gid), None)
        if not isinstance(red_gi, ForLoopGraphInfo) or len(red_gi.block_ids) != 1:
            continue
        red_out = next((n for n in red_gi.graph.nodes if n.op == "output"), None)
        red_phs = [n for n in red_gi.graph.nodes if n.op == "placeholder"]
        if (
            red_out is None
            or not isinstance(red_out.args[0], (list, tuple))
            or len(red_out.args[0]) != len(red_inits)
            or len(red_phs) != len(red_inits)
        ):
            continue
        prec_terms: list[
            tuple[int, torch.fx.Node, torch.fx.Node, set[torch.fx.Node]]
        ] = []
        red_required: set[torch.fx.Node] = set()
        dep_stack: list[torch.fx.Node] = []
        valid_prec = True
        for idx, (out_val, init_n, ph) in enumerate(
            zip(red_out.args[0], red_inits, red_phs, strict=True)
        ):
            if not isinstance(out_val, torch.fx.Node) or not isinstance(
                init_n, torch.fx.Node
            ):
                valid_prec = False
                break
            elem = _match_sum_update_in_graph(out_val, ph)
            if elem is None:
                valid_prec = False
                break
            prec_terms.append((idx, init_n, elem, set()))
            dep_stack.append(out_val)
        if not valid_prec:
            continue
        while dep_stack:
            dn = dep_stack.pop()
            if dn in red_required or dn.graph is not red_gi.graph:
                continue
            red_required.add(dn)
            dep_stack.extend(
                inp for inp in dn.all_input_nodes if inp.graph is red_gi.graph
            )
        if any(
            n.op == "call_function" and n not in red_required
            for n in red_gi.graph.nodes
        ):
            continue
        # Reject intervening stores/atomics between the preceding loop and the
        # matmul loop unless the store is a verified ASideKRowStore.
        seen_red = False
        intervening_effect = False
        for rn in root_gi.graph.nodes:
            if rn is node:
                seen_red = True
                continue
            if rn is mma_for_loop:
                break
            if (
                seen_red
                and rn.op == "call_function"
                and (
                    rn.target in atomic_ops.ATOMIC_OPS
                    or (
                        rn.target is memory_ops.store
                        and (
                            len(rn.args) < 3
                            or not isinstance(rn.args[2], torch.fx.Node)
                            or _match_side_k_row_store(
                                rn,
                                rn.args[2],
                                m_block_id=m_block_id,
                                m_size=m_size,
                                env=env,
                                graphs=graphs,
                            )
                            is None
                        )
                    )
                )
            ):
                intervening_effect = True
                break
        if intervening_effect:
            continue
        matched = _finish_match(
            mode="preceding_loop",
            reduce_gi=red_gi,
            reduce_for_loop_node=node,
            raw_terms=prec_terms,
            k_bid_reduce=red_gi.block_ids[0],
        )
        if matched is not None:
            return matched
    return None


def _matched_side_k_reduction_for_node(
    graphs: Sequence[GraphInfo],
    matmul_fx_node: torch.fx.Node,
) -> ASideKReductionMatch | None:
    """Return the verified :class:`ASideKReductionMatch` for ``matmul_fx_node``,
    reusing the per-node cache when available."""
    from ...compile_environment import CompileEnvironment
    from ...host_function import HostFunction
    from ..cute_mma import _analyze_mma_operands
    from ..cute_mma import _decode_cute_mma_target

    graph_ids = tuple(id(g.graph) for g in graphs)
    cached = matmul_fx_node.meta.get(_SIDE_K_REDUCTION_CACHE_META_KEY)
    if not CompileEnvironment.has_current():
        if isinstance(cached, dict):
            for (_, c_gids, _), hit in cached.items():
                if c_gids == graph_ids and hit is not None:
                    return hit
        return None
    env = CompileEnvironment.current()
    if isinstance(cached, dict):
        for (c_env_id, c_gids, _), hit in cached.items():
            if c_env_id == id(env) and c_gids == graph_ids and hit is not None:
                return hit
    if not HostFunction.has_current():
        return None
    target = _decode_cute_mma_target(matmul_fx_node, graphs=graphs)
    if target is None or target.requires_accumulator_seed:
        return None
    analysis = _analyze_mma_operands(
        target.lhs,
        target.rhs,
        env,
        mma_node=matmul_fx_node,
        graphs=graphs,
    )
    if analysis is None:
        return None
    return match_a_side_k_reduction(
        matmul_fx_node,
        analysis.lhs,
        analysis.rhs,
        a_prologue=analysis.prologue,
        graphs=graphs,
        env=env,
    )


def matched_side_k_reduction_row_store_nodes(
    graphs: Sequence[GraphInfo],
    matmul_fx_node: torch.fx.Node,
) -> frozenset[torch.fx.Node]:
    """Return verified 1-D per-row side-store FX nodes owned by
    ``matmul_fx_node``'s matched side K-reduction (consuming no C ring)."""
    matched = _matched_side_k_reduction_for_node(graphs, matmul_fx_node)
    if matched is None:
        return frozenset()
    return frozenset(rs.store_node for rs in matched.row_stores)


def matched_side_k_reduction_post_terminals(
    graphs: Sequence[GraphInfo],
    matmul_fx_node: torch.fx.Node,
) -> frozenset[torch.fx.Node]:
    """Return verified post-reduction terminals of ``matmul_fx_node``'s side
    K-reduction, or an empty set when none matched."""
    matched = _matched_side_k_reduction_for_node(graphs, matmul_fx_node)
    if matched is None:
        return frozenset()
    return matched.post_terminal_nodes


def is_side_k_reduction_loop_graph(graph: torch.fx.Graph) -> bool:
    """Whether ``graph`` is a K-loop carrying one accumulating matmul and
    1 or 2 ``acc + sum(..., dim=-1)`` side K-reductions (same-loop form)."""
    out_n = next((n for n in graph.nodes if n.op == "output"), None)
    if out_n is None or not isinstance(out_n.args[0], (list, tuple)):
        return False
    outs = list(out_n.args[0])
    phs = [n for n in graph.nodes if n.op == "placeholder"]
    if not (2 <= len(outs) <= 1 + _MAX_SIDE_K_TERMS) or len(phs) < len(outs):
        return False
    mma_count = 0
    sum_count = 0
    for idx, val in enumerate(outs):
        if not isinstance(val, torch.fx.Node):
            return False
        if val.op == "call_function" and val.target in (
            torch.ops.aten.addmm.default,
            torch.ops.aten.mm.default,
            matmul_ops.dot,
        ):
            mma_count += 1
        elif _match_sum_update_in_graph(val, phs[idx]) is not None:
            sum_count += 1
    return (
        mma_count == 1
        and 1 <= sum_count <= _MAX_SIDE_K_TERMS
        and mma_count + sum_count == len(outs)
    )


def _try_build_unified_xform_dag(
    side_red: ASideKReductionMatch,
    a_prologue: OperandPrologueMatch | None,
) -> LoweredFxDag | None:
    """Lower ``side_red.terms`` (and ``a_prologue.dag_root`` when both live in
    the same FX graph with compatible leaf specs) as ONE multi-root
    :class:`LoweredFxDag`, eliminating duplicate ``bf16 -> fp32`` conversions and
    shared subexpressions (e.g. ``h = r.float() + y.float()``) across
    reduction terms and the operand prologue."""
    include_pro = (
        a_prologue is not None
        and a_prologue.dag is not None
        and a_prologue.nibble_unpack is None
        and not a_prologue.fast_int8_identity
        and a_prologue.fast_int8_bf16_scale[0] == "none"
        and side_red.mode == "same_loop"
        and all(
            term.elem_node.graph is a_prologue.dag_root.graph for term in side_red.terms
        )
    )
    if not include_pro and len(side_red.terms) < 2:
        return None
    if len(side_red.terms) >= 2 and any(
        term.elem_node.graph is not side_red.terms[0].elem_node.graph
        for term in side_red.terms[1:]
    ):
        return None
    merged_specs: dict[torch.fx.Node, PointwiseInputSpec] = {}

    def _merge(specs: dict[torch.fx.Node, PointwiseInputSpec]) -> bool:
        for node, spec in specs.items():
            prev = merged_specs.get(node)
            if prev is None:
                merged_specs[node] = spec
            elif (
                prev.fx_dtype is not spec.fx_dtype
                or prev.actual_dtype is not spec.actual_dtype
                or prev.is_tensor != spec.is_tensor
            ):
                return False
        return True

    for term in side_red.terms:
        if not _merge(term.elem_dag.input_specs):
            return None
    roots: list[torch.fx.Node] = [term.elem_node for term in side_red.terms]
    if include_pro:
        assert a_prologue is not None and a_prologue.dag is not None
        if not _merge(a_prologue.dag.input_specs):
            return None
        roots.append(a_prologue.dag_root)
    return lower_fx_dag_to_tensorssa(roots, merged_specs, packed_math=True)


def build_a_side_k_reduction_role_stmts(
    df: DeviceFunction,
    side_red: ASideKReductionMatch,
    *,
    a_prologue: OperandPrologueMatch | None,
    sA_ptr_var: str,
    side_sA_ptr_vars: Sequence[str],
    a_raw_full_mbar: str,
    a_ready_mbar: str,
    sStats_ptr_var: str,
    stats_ready_mbar: str,
    stats_empty_mbar: str,
    xform_cons_state: str,
    xform_step_var: str,
    ab_pipeline: str,
    stats_prod_state: str,
    k_vec_arg_names: Sequence[str],
    mn_vec_arg_names: Sequence[str],
    prologue_scalar_locals: dict[torch.fx.Node, str],
    post_scalar_locals: dict[torch.fx.Node, str],
    cta_m: int,
    bk: int,
    ab_stages: int,
    acc_stages: int,
    is_two_cta: bool,
    a_xform_warp_begin: int,
    xform_warps: int,
    m_size: int,
    k_size: int,
    input_dtype: torch.dtype,
    m_tile_origin_expr: str,
    mma_slice_linear_var: str,
    consolidate_ready: bool = False,
    stats_cache_ws_var: str | None = None,
    stats_cache_hit_smem_var: str | None = None,
    stats_cache_flags_byte_off: int = 0,
    stats_cache_n_tiles: int = 0,
    n_tile_origin_expr: str | None = None,
) -> list[ast.stmt]:
    """Emit the 4-warp (G=1) or 8-warp (G=2) transform/stats role body over
    SW128 ``sA`` stages using :mod:`.operand_prologue` + :func:`emit_fx_dag`."""
    assert cta_m == 128 and bk in (64, 128)
    assert k_size % bk == 0
    groups = xform_groups(xform_warps)
    use_stats_cache = stats_cache_ws_var is not None
    if use_stats_cache:
        assert a_prologue is None and groups == 1
        assert stats_cache_hit_smem_var is not None
        assert stats_cache_flags_byte_off > 0 and stats_cache_n_tiles >= 2
        assert n_tile_origin_expr is not None
    k_tiles = k_size // bk
    n_k_blks = bk // 64
    total_rows = cta_m * n_k_blks
    stage_elems = cta_m * bk
    total_chunks = total_rows * 8
    dt_str = dtype_str(input_dtype)
    n_terms = len(side_red.terms)
    n_posts = len(side_red.post_terminals)
    sstats_cols = n_posts * acc_stages + (n_terms if groups > 1 else 0)

    tidx_var = df.new_var("_sk_tidx")
    grp_var = df.new_var("_sk_grp")
    xt_var = df.new_var("_sk_xt")
    lane_var = df.new_var("_sk_lane")
    r_swz_var = df.new_var("_sk_r_swz")
    sA_flat_var = df.new_var("_sk_sA_flat")
    side_flat_vars = [
        df.new_var(f"_sk_sF_flat_{i}") for i in range(len(side_sA_ptr_vars))
    ]
    sStats_var = df.new_var("_sk_sStats")
    cta_rank_var = df.new_var("_sk_cta_rank")
    leader_rank_var = df.new_var("_sk_leader_rank")
    k_idx_var = df.new_var("_sk_k")
    s_var = df.new_var("_sk_s")
    m_base_var = df.new_var("_sk_m_base")
    acc_vec_vars = [df.new_var(f"_sk_acc_t{t}") for t in range(n_terms)]
    red_scalar_vars = [df.new_var(f"_sk_red_t{t}") for t in range(n_terms)]
    st_idx = df.new_var("_sk_st_idx")
    early_arrive = (
        f"cute.arch.mbarrier_arrive({a_ready_mbar} + {s_var}, {leader_rank_var})"
        if is_two_cta
        else f"cute.arch.mbarrier_arrive({a_ready_mbar} + {s_var})"
    )

    # Each of the 128 threads in a group owns one row (``local_tid = 0..127``)
    # and walks all 8 logical 8-element K-chunks per 64-K block using the
    # SW128 XOR swizzle ``c ^ (row % 8)``, keeping all four 8-thread LDS.128 /
    # STS.128 phases bank-conflict-free while accumulating each reduction term
    # into a single (8,) FP32 vector register (packed FADD2/FFMA2, zero
    # intra-warp shuffles).
    lines: list[str] = [
        (
            f"{tidx_var} = cutlass.Int32(cute.arch.thread_idx()[0]) "
            "+ cutlass.Int32(cute.arch.thread_idx()[1]) * cutlass.Int32(32) "
            f"- cutlass.Int32({32 * a_xform_warp_begin})"
        )
    ]
    if groups > 1:
        lines.extend(
            (
                f"{grp_var} = {tidx_var} // cutlass.Int32(128)",
                f"{xt_var} = {tidx_var} % cutlass.Int32(128)",
            )
        )
        local_tid = xt_var
    else:
        local_tid = tidx_var
    lines.extend(
        (
            f"{lane_var} = {local_tid} % cutlass.Int32(32)",
            f"{r_swz_var} = {local_tid} % cutlass.Int32(8)",
        )
    )
    if is_two_cta:
        lines.extend(
            (
                (
                    f"{cta_rank_var} = cute.arch.make_warp_uniform("
                    "cute.arch.block_idx_in_cluster())"
                ),
                f"{leader_rank_var} = ({cta_rank_var} // cutlass.Int32(2)) * cutlass.Int32(2)",
            )
        )
    lines.append(
        f"{sA_flat_var} = cute.make_tensor("
        f"cute.recast_ptr({sA_ptr_var}, dtype={dt_str}), "
        f"cute.make_layout((8, {total_chunks}, {ab_stages}), "
        f"stride=(1, 8, {stage_elems})))"
    )
    for sf_var, side_ptr in zip(side_flat_vars, side_sA_ptr_vars, strict=True):
        lines.append(
            f"{sf_var} = cute.make_tensor("
            f"cute.recast_ptr({side_ptr}, dtype={dt_str}), "
            f"cute.make_layout((8, {total_chunks}, {ab_stages}), "
            f"stride=(1, 8, {stage_elems})))"
        )
    lines.append(
        f"{sStats_var} = cute.make_tensor("
        f"{sStats_ptr_var}, cute.make_layout(({cta_m}, {sstats_cols}), stride=(1, {cta_m})))"
    )

    slot_var = ""
    ready_addr_var = ""
    done_addr_var = ""
    stats_row_base_var = ""
    is_pub_var = ""
    base_ind = ""
    if use_stats_cache:
        assert stats_cache_ws_var is not None
        assert stats_cache_hit_smem_var is not None
        assert n_tile_origin_expr is not None
        flags_byte_off = stats_cache_flags_byte_off
        slot_var = df.new_var("_sk_slot")
        ready_addr_var = df.new_var("_sk_ready_addr")
        done_addr_var = df.new_var("_sk_done_addr")
        stats_row_base_var = df.new_var("_sk_stats_row_base")
        is_pub_var = df.new_var("_sk_is_pub")
        hit_smem_var = df.new_var("_sk_hit_smem")
        hit_i32_var = df.new_var("_sk_hit_i32")
        is_cached_var = df.new_var("_sk_is_cached")
        prev_done_hit_var = df.new_var("_sk_prev_done_hit")
        slot_expr = (
            f"({m_tile_origin_expr}) // cutlass.Int32({cta_m}) "
            f"+ cutlass.Int32({mma_slice_linear_var})"
            if is_two_cta
            else f"({m_tile_origin_expr}) // cutlass.Int32({cta_m})"
        )
        lines.extend(
            (
                f"{slot_var} = {slot_expr}",
                (
                    f"{ready_addr_var} = {stats_cache_ws_var} "
                    f"+ cutlass.Int64({flags_byte_off}) "
                    f"+ cutlass.Int64({slot_var}) * cutlass.Int64(8)"
                ),
                f"{done_addr_var} = {ready_addr_var} + cutlass.Int64(4)",
                (
                    f"{stats_row_base_var} = {stats_cache_ws_var} "
                    f"+ (cutlass.Int64({slot_var}) * cutlass.Int64({n_posts * cta_m}) "
                    f"+ cutlass.Int64({local_tid})) * cutlass.Int64(4)"
                ),
                f"{is_pub_var} = ({n_tile_origin_expr}) == cutlass.Int32(0)",
                (
                    f"{hit_smem_var} = cute.make_tensor({stats_cache_hit_smem_var}, "
                    "cute.make_layout((1,), stride=(1,)))"
                ),
                f"if {local_tid} == cutlass.Int32(0):",
                f"    {hit_i32_var} = cutlass.Int32(0)",
                f"    if not {is_pub_var}:",
                f"        if _cute_ld_acquire_gpu_u32({ready_addr_var}) != cutlass.Uint32(0):",
                f"            {hit_i32_var} = cutlass.Int32(1)",
                f"    {hit_smem_var}[0] = {hit_i32_var}",
                (
                    f"cute.arch.barrier(barrier_id={TCGEN05_PROLOGUE_XFORM_BARRIER_ID}, "
                    f"number_of_threads={32 * xform_warps})"
                ),
                f"{is_cached_var} = {hit_smem_var}[0] != cutlass.Int32(0)",
                f"if {is_cached_var}:",
                f"    {st_idx} = {stats_prod_state}.index",
                (
                    f"    cute.arch.mbarrier_wait({stats_empty_mbar} + {st_idx}, "
                    f"{stats_prod_state}.phase)"
                ),
            )
        )
        for p in range(n_posts):
            col_expr = (
                f"{st_idx}"
                if n_posts == 1
                else f"{st_idx} * cutlass.Int32({n_posts}) + cutlass.Int32({p})"
            )
            addr_expr = (
                stats_row_base_var
                if p == 0
                else f"{stats_row_base_var} + cutlass.Int64({p * cta_m * 4})"
            )
            lines.append(
                f"    {sStats_var}[({local_tid}, {col_expr})] "
                f"= _cute_ld_relaxed_gpu_f32({addr_expr})"
            )
        lines.extend(
            (
                "    cute.arch.sync_warp()",
                f"    if {lane_var} == cutlass.Int32(0):",
                f"        cute.arch.mbarrier_arrive({stats_ready_mbar} + {st_idx})",
                f"    {stats_prod_state}.advance()",
                (
                    f"    cute.arch.barrier(barrier_id={TCGEN05_PROLOGUE_XFORM_BARRIER_ID}, "
                    f"number_of_threads={32 * xform_warps})"
                ),
                f"    if {local_tid} == cutlass.Int32(0):",
                (
                    f"        {prev_done_hit_var} = "
                    f"_cute_atom_add_acq_rel_gpu_u32({done_addr_var}, cutlass.Uint32(1))"
                ),
                (
                    f"        if {prev_done_hit_var} == "
                    f"cutlass.Uint32({stats_cache_n_tiles - 1}):"
                ),
                f"            _cute_st_relaxed_gpu_u32({ready_addr_var}, cutlass.Uint32(0))",
                f"            _cute_st_relaxed_gpu_u32({done_addr_var}, cutlass.Uint32(0))",
                (
                    f"    for {k_idx_var} in cutlass.range("
                    f"cutlass.Int32(0), cutlass.Int32({k_tiles}), 1, unroll=1):"
                ),
                f"        {s_var} = {xform_cons_state}.index",
                f"        if {local_tid} == cutlass.Int32(0):",
                (
                    f"            cute.arch.mbarrier_wait({a_raw_full_mbar} + {s_var}, "
                    f"{xform_cons_state}.phase)"
                ),
                f"            {early_arrive}",
                f"        {xform_cons_state}.advance()",
                "else:",
            )
        )
        base_ind = "    "

    for av in acc_vec_vars:
        lines.extend(
            (
                f"{base_ind}{av} = cute.make_rmem_tensor((8,), cutlass.Float32)",
                f"{base_ind}{av}.fill(cutlass.Float32(0.0))",
            )
        )

    # Reuse operand_prologue's MN-vec preload + hoisted_mn_dag helper when combined.
    hoist_slot_maps: list[dict[torch.fx.Node, str]] = [{}]
    if a_prologue is not None and a_prologue.mn_vecs:
        if is_two_cta:
            lines.append(
                f"{m_base_var} = ({m_tile_origin_expr}) "
                f"+ cutlass.Int32({mma_slice_linear_var}) * cutlass.Int32({cta_m})"
            )
        else:
            lines.append(f"{m_base_var} = {m_tile_origin_expr}")
        hoist_slot_maps = _emit_mn_vec_preload_and_hoist(
            df,
            a_prologue,
            lines=lines,
            pfx="_sk",
            mn_base_var=m_base_var,
            mn_local_base_var=local_tid,
            mn_step=1,
            mn_slots=1,
            mn_size=m_size,
            mn_vec_arg_names=mn_vec_arg_names,
            batch_exprs=(),
            scalar_locals=prologue_scalar_locals,
        )

    r_a0_var = df.new_var("_sk_r_a0")
    lines.append(f"{base_ind}{r_a0_var} = cute.make_rmem_tensor((8,), {dt_str})")
    r_out_var = ""
    r_side_vars: list[str] = []
    r_kv_vars: list[str] = []
    kv_src_1ds: list[str] = []
    dag_out_dt = input_dtype
    if a_prologue is not None:
        assert a_prologue.dag is not None
        r_out_var = df.new_var("_sk_r_out")
        lines.append(f"{r_out_var} = cute.make_rmem_tensor((8,), {dt_str})")
        r_side_vars = [df.new_var(f"_sk_r_sf_{j}") for j in range(len(side_flat_vars))]
        for rs_v in r_side_vars:
            lines.append(f"{rs_v} = cute.make_rmem_tensor((8,), {dt_str})")
        for ki, (kv_leaf, kv_arg) in enumerate(
            zip(a_prologue.k_vecs, k_vec_arg_names, strict=True)
        ):
            rv = df.new_var(f"_sk_kv_rmem_{ki}")
            lines.append(
                f"{rv} = cute.make_rmem_tensor((8,), {dtype_str(kv_leaf.dtype)})"
            )
            r_kv_vars.append(rv)
            kv_src_1ds.append(_k_vec_1d_expr(kv_arg, kv_leaf, ()))
        dag_out_dt = a_prologue.dag.output_specs[a_prologue.dag_root].actual_dtype

    lines.append(
        f"{base_ind}for {k_idx_var} in cutlass.range(cutlass.Int32(0), cutlass.Int32({k_tiles}), 1, unroll=1):"
    )
    ind = f"{base_ind}    "
    lines.append(f"{ind}{s_var} = {xform_cons_state}.index")
    if groups > 1:
        assert xform_step_var and ab_pipeline
        lines.append(
            f"{ind}if ({xform_step_var} % cutlass.Int32({groups})) == {grp_var}:"
        )
        ind = "        "
        if ab_stages % groups != 0:
            lines.append(
                f"{ind}{ab_pipeline}.sync_object_empty.wait("
                f"{s_var}, {xform_cons_state}.phase ^ cutlass.Int32(1))"
            )

    lines.append(
        f"{ind}cute.arch.mbarrier_wait({a_raw_full_mbar} + {s_var}, {xform_cons_state}.phase)"
    )

    unified_dag = _try_build_unified_xform_dag(side_red, a_prologue)
    unified_includes_pro = (
        unified_dag is not None
        and a_prologue is not None
        and a_prologue.dag_root in unified_dag.output_specs
    )

    def _emit_red_term_accum(
        term_idx: int, red_out: str, red_out_dt: torch.dtype
    ) -> None:
        red_f32 = (
            red_out
            if red_out_dt is torch.float32
            else f"({red_out}).to(cutlass.Float32)"
        )
        av = acc_vec_vars[term_idx]
        lines.append(f"{ind}{av}.store({av}.load() + {red_f32})")

    for k_blk in range(n_k_blks):
        row_expr = (
            local_tid
            if k_blk == 0
            else f"({local_tid} + cutlass.Int32({k_blk * cta_m}))"
        )
        for c in range(8):
            i = k_blk * 8 + c
            swz_chunk = r_swz_var if c == 0 else f"(cutlass.Int32({c}) ^ {r_swz_var})"
            q_expr = f"{row_expr} * cutlass.Int32(8) + {swz_chunk}"
            a0_ssa = df.new_var(f"_sk_a0_i{i}")
            lines.extend(
                (
                    f"{ind}cute.autovec_copy({sA_flat_var}[(None, {q_expr}, {s_var})], {r_a0_var})",
                    f"{ind}{a0_ssa} = {r_a0_var}.load()",
                )
            )
            sf_ssa_by_idx: list[str] = []
            sf_by_host: dict[str, str] = {}
            kv_ssa_by_idx: list[str] = []
            if a_prologue is not None:
                for j, (sf_leaf, sf_flat, rs_v) in enumerate(
                    zip(a_prologue.side_2d, side_flat_vars, r_side_vars, strict=True)
                ):
                    sf_ssa = df.new_var(f"_sk_sf{j}_i{i}")
                    lines.extend(
                        (
                            f"{ind}cute.autovec_copy({sf_flat}[(None, {q_expr}, {s_var})], {rs_v})",
                            f"{ind}{sf_ssa} = {rs_v}.load()",
                        )
                    )
                    sf_ssa_by_idx.append(sf_ssa)
                    sf_host = _host_tensor_arg_name(sf_leaf.load_node)
                    if sf_host is not None:
                        sf_by_host[sf_host] = sf_ssa
                for ki, (rv, src_1d) in enumerate(
                    zip(r_kv_vars, kv_src_1ds, strict=True)
                ):
                    kv_ssa = df.new_var(f"_sk_kv{ki}_i{i}")
                    chunk_idx = (
                        f"({k_idx_var} * cutlass.Int32({bk // 8}) "
                        f"+ cutlass.Int32({k_blk * 8 + c}))"
                    )
                    lines.extend(
                        (
                            f"{ind}cute.autovec_copy(cute.local_tile({src_1d}, (8,), ({chunk_idx},)), {rv})",
                            f"{ind}{kv_ssa} = {rv}.load()",
                        )
                    )
                    kv_ssa_by_idx.append(kv_ssa)

            if unified_dag is not None:
                u_leaves: dict[torch.fx.Node, str] = {}
                for term in side_red.terms:
                    for pn in term.primary_loads_in_reduce:
                        u_leaves[pn] = a0_ssa
                    for hname, snode in term.side_loads_in_reduce:
                        u_leaves[snode] = sf_by_host[hname]
                if unified_includes_pro:
                    assert a_prologue is not None
                    u_leaves.update(prologue_scalar_locals)
                    u_leaves.update(hoist_slot_maps[0])
                    u_leaves[a_prologue.primary_2d.load_node] = a0_ssa
                    for j, sf_leaf in enumerate(a_prologue.side_2d):
                        u_leaves[sf_leaf.load_node] = sf_ssa_by_idx[j]
                    for ki, kv_leaf in enumerate(a_prologue.k_vecs):
                        u_leaves[kv_leaf.load_node] = kv_ssa_by_idx[ki]
                u_bound = emit_fx_dag(
                    unified_dag,
                    u_leaves,
                    df.new_var,
                    lines,
                    indent=ind,
                    prefix=f"_sk_u_i{i}",
                )
                for t, term in enumerate(side_red.terms):
                    _emit_red_term_accum(
                        t,
                        u_bound[term.elem_node],
                        unified_dag.output_specs[term.elem_node].actual_dtype,
                    )
                if unified_includes_pro:
                    assert a_prologue is not None
                    raw_pro = u_bound[a_prologue.dag_root]
                    pro_dt = unified_dag.output_specs[a_prologue.dag_root].actual_dtype
                    store_val = _final_convert_to_mma(
                        raw_pro, pro_dt, a_prologue.mma_dtype
                    )
                    lines.extend(
                        (
                            f"{ind}{r_out_var}.store({store_val})",
                            f"{ind}cute.autovec_copy({r_out_var}, {sA_flat_var}[(None, {q_expr}, {s_var})])",
                        )
                    )
            else:
                # 1. Side K-reduction terms over raw A (+ optional shared side-2D).
                for t, term in enumerate(side_red.terms):
                    red_leaves: dict[torch.fx.Node, str] = dict.fromkeys(
                        term.primary_loads_in_reduce, a0_ssa
                    )
                    for hname, snode in term.side_loads_in_reduce:
                        red_leaves[snode] = sf_by_host[hname]
                    red_bound = emit_fx_dag(
                        term.elem_dag,
                        red_leaves,
                        df.new_var,
                        lines,
                        indent=ind,
                        prefix=f"_sk_t{t}_i{i}",
                    )
                    _emit_red_term_accum(
                        t,
                        red_bound[term.elem_node],
                        term.elem_dag.output_specs[term.elem_node].actual_dtype,
                    )

            # 2. Optional in-place pointwise prologue rewrite of sA (when not already
            # emitted as part of ``unified_dag``).
            if a_prologue is not None and not unified_includes_pro:
                pro_leaves: dict[torch.fx.Node, str] = {
                    **prologue_scalar_locals,
                    **hoist_slot_maps[0],
                    a_prologue.primary_2d.load_node: a0_ssa,
                }
                for j, sf_leaf in enumerate(a_prologue.side_2d):
                    pro_leaves[sf_leaf.load_node] = sf_ssa_by_idx[j]
                for ki, kv_leaf in enumerate(a_prologue.k_vecs):
                    pro_leaves[kv_leaf.load_node] = kv_ssa_by_idx[ki]
                store_val = _eval_prologue_chunk(
                    df,
                    a_prologue,
                    lines=lines,
                    ind=ind,
                    prefix=f"_sk_pro_i{i}",
                    p0_ssa=a0_ssa,
                    mn_slot=0,
                    hoist_slot_maps=hoist_slot_maps,
                    grp_slot_vars=(),
                    leaf_vars=pro_leaves,
                    dag_out_dt=dag_out_dt,
                )
                lines.extend(
                    (
                        f"{ind}{r_out_var}.store({store_val})",
                        f"{ind}cute.autovec_copy({r_out_var}, {sA_flat_var}[(None, {q_expr}, {s_var})])",
                    )
                )

    if consolidate_ready and groups == 1:
        if a_prologue is not None:
            lines.append(f"{ind}cute.arch.fence_proxy('async.shared', space='cta')")
        lines.extend(
            (
                (
                    f"{ind}cute.arch.barrier("
                    f"barrier_id={TCGEN05_PROLOGUE_XFORM_BARRIER_ID}, "
                    f"number_of_threads={32 * xform_warps})"
                ),
                f"{ind}if {local_tid} == cutlass.Int32(0):",
                f"{ind}    {early_arrive}",
                f"{base_ind}    {xform_cons_state}.advance()",
                *(
                    (
                        (
                            f"{base_ind}    {xform_step_var} = "
                            f"{xform_step_var} + cutlass.Int32(1)"
                        ),
                    )
                    if a_prologue is not None
                    else ()
                ),
            )
        )
    elif a_prologue is not None:
        _emit_ready_arrive_and_advance(
            lines,
            outer_ind=ind,
            lane_var=lane_var,
            ready_mbar=a_ready_mbar,
            s_var=s_var,
            is_two_cta=is_two_cta,
            leader_rank_var=leader_rank_var,
            xform_cons_state=xform_cons_state,
            xform_step_var=xform_step_var,
        )
    else:
        arrive = (
            f"cute.arch.mbarrier_arrive({a_ready_mbar} + {s_var}, {leader_rank_var})"
            if is_two_cta
            else f"cute.arch.mbarrier_arrive({a_ready_mbar} + {s_var})"
        )
        lines.extend(
            (
                f"{ind}cute.arch.sync_warp()",
                f"{ind}if {lane_var} == cutlass.Int32(0):",
                f"{ind}    {arrive}",
                f"    {xform_cons_state}.advance()",
            )
        )
        if groups > 1:
            lines.append(f"    {xform_step_var} = {xform_step_var} + cutlass.Int32(1)")

    # Reduce each thread's (8,) FP32 vector accumulator to a row scalar once
    # after the K-loop, optional G=2 cross-group merge via sStats scratch
    # columns, evaluate post_dag once per row, write sStats, and hand off to
    # epilogue warps.
    for av, sv in zip(acc_vec_vars, red_scalar_vars, strict=True):
        lines.append(
            f"{base_ind}{sv} = {av}.load().reduce(cute.ReductionOp.ADD, cutlass.Float32(0.0), 0)"
        )
    scratch_col_base = n_posts * acc_stages

    def _emit_post_stats_stores(indent_str: str) -> dict[torch.fx.Node, str]:
        post_leaves: dict[torch.fx.Node, str] = {
            **post_scalar_locals,
            **{
                term.reduce_phi: red_scalar_vars[t]
                for t, term in enumerate(side_red.terms)
            },
        }
        post_bound = emit_fx_dag(
            side_red.post_dag,
            post_leaves,
            df.new_var,
            lines,
            indent=indent_str,
            prefix="_sk_post",
        )
        for p, pt in enumerate(side_red.post_terminals):
            col_expr = (
                f"{st_idx}"
                if n_posts == 1
                else f"{st_idx} * cutlass.Int32({n_posts}) + cutlass.Int32({p})"
            )
            lines.append(
                f"{indent_str}{sStats_var}[({local_tid}, {col_expr})] "
                f"= cutlass.Float32({post_bound[pt]})"
            )
        return post_bound

    if groups > 1:
        lines.append(f"if {grp_var} == cutlass.Int32(1):")
        for t, sv in enumerate(red_scalar_vars):
            lines.append(
                f"    {sStats_var}[({local_tid}, "
                f"cutlass.Int32({scratch_col_base + t}))] = cutlass.Float32({sv})"
            )
        lines.extend(
            (
                (
                    f"cute.arch.barrier(barrier_id={TCGEN05_PROLOGUE_XFORM_BARRIER_ID}, "
                    f"number_of_threads={32 * xform_warps})"
                ),
                f"if {grp_var} == cutlass.Int32(0):",
                f"    {st_idx} = {stats_prod_state}.index",
                f"    cute.arch.mbarrier_wait({stats_empty_mbar} + {st_idx}, {stats_prod_state}.phase)",
            )
        )
        for t, sv in enumerate(red_scalar_vars):
            lines.append(
                f"    {sv} = {sv} + {sStats_var}[({local_tid}, "
                f"cutlass.Int32({scratch_col_base + t}))]"
            )
        _emit_post_stats_stores("    ")
        lines.extend(
            (
                "    cute.arch.sync_warp()",
                f"    if {lane_var} == cutlass.Int32(0):",
                f"        cute.arch.mbarrier_arrive({stats_ready_mbar} + {st_idx})",
                f"    {stats_prod_state}.advance()",
                (
                    f"cute.arch.barrier(barrier_id={TCGEN05_PROLOGUE_XFORM_BARRIER_ID}, "
                    f"number_of_threads={32 * xform_warps})"
                ),
            )
        )
    else:
        lines.extend(
            (
                f"{base_ind}{st_idx} = {stats_prod_state}.index",
                (
                    f"{base_ind}cute.arch.mbarrier_wait("
                    f"{stats_empty_mbar} + {st_idx}, {stats_prod_state}.phase)"
                ),
            )
        )
        post_bound = _emit_post_stats_stores(base_ind)
        lines.extend(
            (
                f"{base_ind}cute.arch.sync_warp()",
                f"{base_ind}if {lane_var} == cutlass.Int32(0):",
                f"{base_ind}    cute.arch.mbarrier_arrive({stats_ready_mbar} + {st_idx})",
                f"{base_ind}{stats_prod_state}.advance()",
            )
        )
        if use_stats_cache:
            prev_done_miss_var = df.new_var("_sk_prev_done_miss")
            lines.append(f"{base_ind}if {is_pub_var}:")
            for p, pt in enumerate(side_red.post_terminals):
                addr_expr = (
                    stats_row_base_var
                    if p == 0
                    else f"{stats_row_base_var} + cutlass.Int64({p * cta_m * 4})"
                )
                lines.append(
                    f"{base_ind}    _cute_st_relaxed_gpu_f32("
                    f"{addr_expr}, cutlass.Float32({post_bound[pt]}))"
                )
            lines.extend(
                (
                    (
                        f"{base_ind}cute.arch.barrier("
                        f"barrier_id={TCGEN05_PROLOGUE_XFORM_BARRIER_ID}, "
                        f"number_of_threads={32 * xform_warps})"
                    ),
                    f"{base_ind}if {local_tid} == cutlass.Int32(0):",
                    f"{base_ind}    if {is_pub_var}:",
                    (
                        f"{base_ind}        _cute_st_release_gpu_u32("
                        f"{ready_addr_var}, cutlass.Uint32(1))"
                    ),
                    (
                        f"{base_ind}    {prev_done_miss_var} = "
                        f"_cute_atom_add_acq_rel_gpu_u32({done_addr_var}, cutlass.Uint32(1))"
                    ),
                    (
                        f"{base_ind}    if {prev_done_miss_var} == "
                        f"cutlass.Uint32({stats_cache_n_tiles - 1}):"
                    ),
                    (
                        f"{base_ind}        _cute_st_relaxed_gpu_u32("
                        f"{ready_addr_var}, cutlass.Uint32(0))"
                    ),
                    (
                        f"{base_ind}        _cute_st_relaxed_gpu_u32("
                        f"{done_addr_var}, cutlass.Uint32(0))"
                    ),
                )
            )

    return ast.parse("\n".join(lines)).body
