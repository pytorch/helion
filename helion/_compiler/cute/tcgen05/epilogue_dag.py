"""Unified FX-level staged epilogue DAG analysis for SM100 ``tcgen05`` matmuls.

Decomposes any multi-stage, sub-group, or multi-reduction epilogue directly
over ``torch.fx.Node`` using :func:`pointwise_epilogue.lower_fx_dag_to_tensorssa`
with zero parallel expression ASTs:

    Stage 1 (PointwiseLowering over acc + aux + scalars)
      -> Optional Reduction(s) (scope in {"row", "subgroup"}, op in {"sum", "amax", "amin", "topk"})
      -> Optional Stage 1b (PointwiseLowering over reduction scalars + aux + scalars)
      -> Optional Stage 2 (PointwiseLowering over acc + stage-1/1b scalars + aux)
      -> Store(s) (TMA tile store, nibble-packed tile store, partial-row store,
                   scale-factor store, or top-k pair stores)

Supported regimes through this single IR:
- **Sub-group epilogues** (``scope="subgroup"``, ``group_width in {16, 32, 64}``):
  MXFP8 / NVFP4 block quantization, group RMSNorm/LayerNorm — executes in a
  single TMEM pass per subtile (all elements of each group stay in registers).
- **Row epilogues** (``scope="row"``):
  QK-Norm (+ RoPE), online LSE / cross-entropy (fused to one TMEM pass via the
  generic ``detect_online_lse_pairs`` algebraic rewrite), router softmax+top-k
  (``op="topk"``, ``k <= 8``), and general row-norm / softmax epilogues.
  A fixed row can be reread for a reduction that consumes an earlier result.
"""

from __future__ import annotations

import dataclasses
from itertools import starmap
import math
import operator
import re
from typing import TYPE_CHECKING
from typing import Literal
from typing import cast

import torch
from torch.fx import Node

from ....language import _tracing_ops
from ....language import creation_ops
from ....language import memory_ops
from ....language import tile_ops
from ....language import view_ops
from ...compile_environment import CompileEnvironment
from ...compile_environment import FixedBlockSizeSource
from ...host_function import HostFunction
from .fixed_n import analyze_fixed_n_rhs
from .fixed_n import find_interleaved_partner_root_output
from .fixed_n import full_row_width
from .fixed_n import is_zero_init_full
from .pointwise_epilogue import LoweredFxDag
from .pointwise_epilogue import PointwiseInputSpec
from .pointwise_epilogue import is_tensorssa_dtype
from .pointwise_epilogue import lower_fx_dag_to_tensorssa

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...device_ir import GraphInfo

_FLOAT_AUX_DTYPES = frozenset({torch.float16, torch.bfloat16, torch.float32})
_ADMITTED_SUBGROUP_WIDTHS = frozenset({16, 32, 64})
_DIRECT_TILE_STORE_DTYPES = frozenset(
    {
        torch.float32,
        torch.bfloat16,
        torch.float16,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.int8,
        torch.uint8,
    }
)
_SF_DTYPES = frozenset(
    {
        torch.uint8,
        torch.int8,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.bfloat16,
        torch.float16,
        torch.float32,
    }
)

_VIEW_TARGETS = frozenset(
    {
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.squeeze.dim,
        torch.ops.aten.squeeze.dims,
        torch.ops.aten.expand.default,
    }
)

_REDUCTION_OPS: dict[object, tuple[Literal["sum", "amax", "amin"], float]] = {
    torch.ops.aten.sum.dim_IntList: ("sum", 0.0),
    torch.ops.aten.amax.default: ("amax", -math.inf),
    torch.ops.aten.amin.default: ("amin", math.inf),
    torch.ops.aten.mean.dim: ("sum", 0.0),
}


# ---------------------------------------------------------------------------
# Unified Staged Epilogue IR
# ---------------------------------------------------------------------------


_VECTOR_SAFE_SCALAR_TARGETS: frozenset[object] = frozenset(
    (
        torch.ops.aten.add.Tensor,
        torch.ops.aten.sub.Tensor,
        torch.ops.aten.mul.Tensor,
        torch.ops.aten.div.Tensor,
    )
)


def stage2_safe_for_vector_s1b(dag: LoweredFxDag, s1b_nodes: set[Node]) -> bool:
    """True iff every step in ``dag`` consuming a Stage-1b/reduction leaf is a
    pure tensor-vs-scalar arithmetic op whose lowered template accepts a
    ``TensorSSA`` vector directly (no ``cute.full(...)``, ``cute.arch.*``, or
    scalar ``cutlass.<Type>(...)`` casts on that leaf)."""
    for step in dag.steps:
        if step.program is None:
            continue
        used_args = [
            f"{{arg{i}}}"
            for i, inp in enumerate(step.input_nodes)
            if dag.aliases.get(inp, inp) in s1b_nodes
        ]
        if not used_args:
            continue
        if step.node.target not in _VECTOR_SAFE_SCALAR_TARGETS:
            return False
        text = "\n".join(
            [*(rhs for _v, rhs in step.program.program), step.program.result_expr]
        )
        if "cute.full(" in text or "cute.arch." in text:
            return False
        for tok in used_args:
            if re.search(rf"cutlass\.\w+\(\s*{re.escape(tok)}\s*\)", text):
                return False
    return True


@dataclasses.dataclass(frozen=True)
class EpilogueAuxInput:
    """One non-accumulator leaf input referenced by a stage DAG."""

    node: Node
    kind: Literal[
        "row_aux",
        "col_aux",
        "rc_pair_aux",
        "zero_dim_load",
        "runtime_float",
        "tile_col_index",
    ]
    dtype: torch.dtype
    tensor: torch.Tensor | None = None
    host_tensor_node: Node | None = None
    # For ``col_aux`` sliced out of a 2-D tensor (e.g. ``nw2[None, :, 0]``).
    slice_index: int | None = None
    # For 1-D ``zero_dim_load`` (e.g. ``norm[1]`` -> ``1``; 0-D ``scale[()]`` -> ``None``).
    zero_dim_index: int | None = None
    # True when a ``torch.int64`` 1-D ``row_aux`` is compared exclusively
    # against ``tile_col_index`` (narrowed to ``Int32`` with out-of-range ``-1``).
    int64_col_target: bool = False


@dataclasses.dataclass(frozen=True)
class SelectionFold:
    """A reduction of the selected values, e.g. v.sum(-1, keepdim=True)."""

    node: Node
    op: Literal["sum", "amax", "amin"]
    input_node: Node
    # Computes the input for one rank, with earlier folds among its leaves.
    dag: LoweredFxDag


@dataclasses.dataclass(frozen=True)
class EpilogueReduction:
    """One reduction barrier between Stage 1 and Stage 1b/2."""

    node: Node
    op: Literal["sum", "amax", "amin", "topk"]
    identity: float
    scope: Literal["row", "subgroup"]
    input_node: Node
    group_width: int | None = None
    # True for ``aten.mean.dim``; row-scope divides by the active tile width,
    # subgroup-scope divides by ``group_width``.
    is_mean: bool = False
    # For ``op == "topk"``: top-k count (``k <= 8``) and optional fused softmax.
    k_top: int | None = None
    softmax_fused: bool = False
    # A key with a 16-bit value shares its word with the column:
    #     key = max(key, bits(x) | (255 - column))
    # An FP32 value keeps its column in a second register.
    packed_key: bool = False
    # The value of one rank as a function of its key x, for example
    # exp(x - amax) * (1 / sum) when the keys order softmax(x).
    value_dag: LoweredFxDag | None = None
    # The aten._softmax node that value_dag reads instead of its key.
    probability: Node | None = None
    # Pointwise work on the ranks: v / (v.sum(-1, keepdim=True) + eps)
    # has one fold and one dag for the quotient of each rank.
    folds: tuple[SelectionFold, ...] = ()
    selection_dag: LoweredFxDag | None = None
    # Index into ``Tcgen05StagedEpilogue.online_lse_pairs`` when fused with a
    # softmax (decomposed or direct ``aten._softmax``).
    softmax_lse_pair_index: int | None = None
    # True for synthetic amax/sum nodes added to compute ``aten._softmax`` online.
    synthetic: bool = False
    # Input of a fold that must see an earlier completed row reduction.
    input_dag: LoweredFxDag | None = None


@dataclasses.dataclass(frozen=True)
class EpilogueStore:
    """One output store written by a staged epilogue."""

    store_node: Node
    kind: Literal[
        "tile_tma",
        "tile_tma_nibble_pack",
        "paired_tile_tma",
        "partial_row",
        "row",
        "sf_plain",
        "topk_values",
        "topk_indices",
    ]
    value_node: Node
    tensor: torch.Tensor
    stage_index: int
    sf_group_width: int | None = None
    paired_slot: int | None = None
    topk_reduction_index: int | None = None
    # Ranks stored per row in out[tile_m, :]. Zero for out[tile_m].
    topk_columns: int = 0


@dataclasses.dataclass(frozen=True)
class OnlineLsePair:
    """Generic algebraic fusion: ``(max_red_idx, sum_exp_red_idx)`` where
    ``sum_exp_red`` reduces ``exp(x - max_red)`` over the exact same ``x``
    as ``max_red = amax(x)``, allowing single-pass online ``(m, l)`` folding."""

    max_reduction_index: int
    sum_reduction_index: int
    input_node: Node
    uses_exp2: bool = False


@dataclasses.dataclass(frozen=True)
class Tcgen05StagedEpilogue:
    """Complete lowered plan for any multi-stage or sub-group tcgen05 epilogue.

    Every arithmetic/math/cast/where/bitwise expression is stored as a frozen
    :class:`LoweredFxDag` produced by :func:`lower_fx_dag_to_tensorssa`.
    """

    anchor: Node
    acc_root: Node
    m_block_id: int
    n_block_id: int | None
    m_size: int
    n_size: int
    head_block_id: int | None = None
    head_count: int = 1
    head_dim_in_output: int | None = None
    aux_inputs: tuple[EpilogueAuxInput, ...] = ()
    stage1_dag: LoweredFxDag | None = None
    reductions: tuple[EpilogueReduction, ...] = ()
    stage1b_dag: LoweredFxDag | None = None
    stage2_dag: LoweredFxDag | None = None
    stores: tuple[EpilogueStore, ...] = ()
    owned_nodes: frozenset[Node] = frozenset()
    final_store: Node | None = None
    online_lse_pairs: tuple[OnlineLsePair, ...] = ()
    subgroup_width: int | None = None
    paired_even_odd: bool = False
    partner_anchor: Node | None = None
    partner_acc_root: Node | None = None
    e2m1_pair_inputs: tuple[Node, Node] | None = None

    @property
    def tile_store_nodes(self) -> tuple[Node, ...]:
        return tuple(
            s.store_node
            for s in self.stores
            if s.kind in ("tile_tma", "tile_tma_nibble_pack", "paired_tile_tma")
        )

    @property
    def has_tile_store(self) -> bool:
        return bool(self.tile_store_nodes)

    @property
    def needs_second_tmem_pass(self) -> bool:
        """True iff any pass-2 store or un-fused pass-2 reduction must re-read
        TMEM after full-row reduction exchange."""
        if self.subgroup_width is not None:
            return False
        fused_sum_idxs = {p.sum_reduction_index for p in self.online_lse_pairs}
        has_p2_store = any(s.stage_index == 2 for s in self.stores)
        has_unfused_p2_red = any(
            r.scope == "row"
            and i not in fused_sum_idxs
            and _node_uses_any(r.input_node, {red.node for red in self.reductions[:i]})
            for i, r in enumerate(self.reductions)
        )
        return has_p2_store or has_unfused_p2_red

    @property
    def is_subgroup_only(self) -> bool:
        return self.subgroup_width is not None

    @property
    def lane_selection(self) -> bool:
        # LD.16x64b splits a row by column parity. Selection merges the
        # winners before writing a row. A tile store needs its own layout.
        return not self.paired_even_odd and all(
            s.topk_reduction_index is not None for s in self.stores
        )

    @property
    def requires_thread_ownership(self) -> bool:
        return self.is_subgroup_only or (
            not self.lane_selection and any(r.op == "topk" for r in self.reductions)
        )

    @property
    def exchange_slots_per_row(self) -> int:
        # Scalar reductions and top-k share scratch. Each selected value
        # travels with its column, one 32-bit slot each unless both share
        # a word.
        words = [(r.k_top or 0) * (1 if r.packed_key else 2) for r in self.reductions]
        return max(1, len(self.reductions), *words)

    @property
    def all_store_nodes(self) -> frozenset[Node]:
        return frozenset(s.store_node for s in self.stores)

    @property
    def transcendental_count(self) -> int:
        total = (
            self.stage1_dag.transcendental_count if self.stage1_dag is not None else 0
        )
        for r in self.reductions:
            if r.input_dag is not None:
                total += r.input_dag.transcendental_count
        if self.stage1b_dag is not None:
            total += self.stage1b_dag.transcendental_count
        if self.stage2_dag is not None:
            total += self.stage2_dag.transcendental_count
        return total


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _store_has_extra_mask(node: Node) -> bool:
    return (len(node.args) >= 4 and node.args[3] is not None) or (
        node.kwargs.get("extra_mask") is not None
    )


def _load_has_extra_mask(node: Node) -> bool:
    return (len(node.args) >= 3 and node.args[2] is not None) or (
        node.kwargs.get("extra_mask") is not None
    )


def _unwrap_views(node: Node) -> Node:
    cur = node
    while (
        isinstance(cur, Node)
        and cur.op == "call_function"
        and (
            cur.target in _VIEW_TARGETS
            or cur.target is _tracing_ops._mask_to
            or cur.target is _tracing_ops._new_var
            or (
                (
                    cur.target is view_ops.subscript
                    or (
                        cur.target is memory_ops.load
                        and not _load_has_extra_mask(cur)
                        and cur.args
                        and isinstance(cur.args[0], Node)
                        and cur.args[0].target is not _tracing_ops._host_tensor
                    )
                )
                and len(cur.args) >= 2
                and isinstance(cur.args[1], (list, tuple))
                and all(
                    e is None
                    or (
                        isinstance(e, slice)
                        and e.start is None
                        and e.stop is None
                        and e.step is None
                    )
                    for e in cur.args[1]
                )
            )
        )
        and cur.args
        and isinstance(cur.args[0], Node)
    ):
        cur = cur.args[0]
    return cur


def _node_uses_any(root: Node, targets: set[Node]) -> bool:
    if not targets:
        return False
    seen: set[Node] = set()
    stack = [root]
    while stack:
        cur = stack.pop()
        if cur in targets:
            return True
        if cur in seen:
            continue
        seen.add(cur)
        for a in cur.args:
            if isinstance(a, Node):
                stack.append(a)
            elif isinstance(a, (list, tuple)):
                for item in a:
                    if isinstance(item, Node):
                        stack.append(item)
        for v in cur.kwargs.values():
            if isinstance(v, Node):
                stack.append(v)
    return False


def _sym_block_id(node: object) -> int | None:
    if not isinstance(node, Node):
        return None
    val = node.meta.get("val")
    if (
        isinstance(val, torch.SymInt)
        and CompileEnvironment.has_current()
        and HostFunction.has_current()
    ):
        return CompileEnvironment.current().get_block_id(val)
    return None


def _is_tile_index_expr(node: Node, n_block_id: int | None) -> bool:
    """True strictly for ``tile_n.index`` (or its full broadcast ``tile_n.index[None, :]``)."""
    if n_block_id is None:
        return False
    cur = _unwrap_views(node)
    # arange(n) == target[:, None] widens tile_n.index to int64.
    # Widen only a bare tile index. index[:, None].expand_as(acc)
    # varies by row even when the tile has as many rows as columns.
    if (
        cur.target is torch.ops.prims.convert_element_type.default
        and cur.args[1] == torch.int64
        and all(
            user.target in (torch.ops.aten.eq.Tensor, torch.ops.aten.ne.Tensor)
            for user in cur.users
        )
        and isinstance(cur.args[0], Node)
        and cur.args[0].target is tile_ops.tile_index
    ):
        cur = cur.args[0]
    if (
        cur.op == "call_function"
        and cur.target is memory_ops.load
        and len(cur.args) >= 2
        and not _load_has_extra_mask(cur)
        and isinstance(cur.args[0], Node)
        and isinstance(cur.args[1], (list, tuple))
        and all(ix is None or ix == slice(None) for ix in cur.args[1])
        and any(ix == slice(None) for ix in cur.args[1])
    ):
        cur = _unwrap_views(cur.args[0])
    val = cur.meta.get("val")
    if not isinstance(val, torch.Tensor) or val.ndim != 1:
        return False
    if cur.op == "call_function" and cur.target is tile_ops.tile_index:
        return len(cur.args) >= 1 and _sym_block_id(cur.args[0]) == n_block_id
    return False


def _only_compared_to_col_index(node: Node, n_block_id: int | None) -> bool:
    """True iff every terminal user of ``node`` (through transparent views) is
    an ``eq``/``ne`` comparison against ``tile_n.index``."""
    if n_block_id is None or not node.users:
        return False
    seen: set[Node] = set()
    stk = list(node.users)
    saw_cmp = False
    while stk:
        u = stk.pop()
        if u in seen:
            continue
        seen.add(u)
        if u.op != "call_function":
            return False
        if u.target in (
            view_ops.subscript,
            torch.ops.aten.unsqueeze.default,
            torch.ops.aten.expand.default,
            torch.ops.aten.view.default,
            torch.ops.aten.reshape.default,
        ):
            if not u.users:
                return False
            stk.extend(u.users)
            continue
        if u.target in (torch.ops.aten.eq.Tensor, torch.ops.aten.ne.Tensor):
            if len(u.args) < 2:
                return False
            a0, a1 = u.args[0], u.args[1]
            if not (isinstance(a0, Node) and isinstance(a1, Node)):
                return False
            if _is_tile_index_expr(a0, n_block_id) or _is_tile_index_expr(
                a1, n_block_id
            ):
                saw_cmp = True
                continue
        return False
    return saw_cmp


def _classify_aux_leaf(
    node: Node,
    *,
    m_block_id: int,
    n_block_id: int | None,
    m_size: int,
    n_size: int,
) -> EpilogueAuxInput | None:
    """Classify an FX leaf node that is not the matmul accumulator."""
    if node.op != "call_function":
        return None
    tgt = node.target

    # Runtime float scalar (decline SymInt to never silently narrow int64).
    if tgt is _tracing_ops._get_symnode:
        val = node.meta.get("val")
        if isinstance(val, (torch.SymFloat, float)):
            return EpilogueAuxInput(
                node=node, kind="runtime_float", dtype=torch.float32
            )
        return None

    # Tile column index (``tile_n.index``).
    if _is_tile_index_expr(node, n_block_id):
        val = node.meta.get("val")
        dt = val.dtype if isinstance(val, torch.Tensor) else torch.int32
        if dt in (torch.int32, torch.int64):
            return EpilogueAuxInput(node=node, kind="tile_col_index", dtype=torch.int32)
        return None

    # Tensor loads: 0-D scalar, row aux, col aux, or 2-D row-col pair aux.
    if (
        tgt is memory_ops.load
        and not _load_has_extra_mask(node)
        and len(node.args) >= 2
    ):
        host_node = node.args[0]
        indices = node.args[1]
        if not isinstance(host_node, Node) or not isinstance(indices, (list, tuple)):
            return None
        host_val = host_node.meta.get("val")
        load_val = node.meta.get("val")
        if not isinstance(host_val, torch.Tensor) or not isinstance(
            load_val, torch.Tensor
        ):
            return None
        # Special case: 1-D ``torch.int64`` row target (e.g. ``target[tile_m]``)
        # compared solely against ``tile_n.index`` (clamped to ``Int32`` with
        # out-of-range ``-1`` so every 64-bit value matches exact semantics).
        if (
            load_val.dtype is torch.int64
            and load_val.ndim == 1
            and host_val.ndim == 1
            and len(indices) == 1
            and _sym_block_id(indices[0]) == m_block_id
            and host_val.shape[0] == m_size
            and n_size < (1 << 31)
            and _only_compared_to_col_index(node, n_block_id)
        ):
            return EpilogueAuxInput(
                node=node,
                kind="row_aux",
                dtype=torch.int32,
                tensor=host_val,
                host_tensor_node=host_node,
                int64_col_target=True,
            )
        if not is_tensorssa_dtype(load_val.dtype):
            return None
        # 0-D scalar load (e.g. ``scale[()]`` or ``norm[idx]`` with literal idx).
        if load_val.ndim == 0:
            if host_val.ndim == 0 and len(indices) == 0:
                return EpilogueAuxInput(
                    node=node,
                    kind="zero_dim_load",
                    dtype=load_val.dtype,
                    tensor=host_val,
                    host_tensor_node=host_node,
                    zero_dim_index=None,
                )
            if (
                host_val.ndim == 1
                and len(indices) == 1
                and isinstance(indices[0], int)
                and not isinstance(indices[0], bool)
                and 0 <= indices[0] < int(host_val.shape[0])
            ):
                return EpilogueAuxInput(
                    node=node,
                    kind="zero_dim_load",
                    dtype=load_val.dtype,
                    tensor=host_val,
                    host_tensor_node=host_node,
                    zero_dim_index=int(indices[0]),
                )
            return None
        # 1-D row aux load strictly ``t[tile_m]`` on a 1-D tensor.
        if (
            load_val.ndim == 1
            and host_val.ndim == 1
            and len(indices) == 1
            and _sym_block_id(indices[0]) == m_block_id
            and host_val.shape[0] == m_size
        ):
            return EpilogueAuxInput(
                node=node,
                kind="row_aux",
                dtype=load_val.dtype,
                tensor=host_val,
                host_tensor_node=host_node,
            )
        # 1-D col aux load: ``t[tile_n]``, ``t[tile_n, slot]``, ``t[None, tile_n]``,
        # ``t[:]``, ``t[None, :]``, or ``t[None, :, slot]``.
        non_none_indices = [ix for ix in indices if ix is not None]
        if (
            host_val.ndim in (1, 2)
            and len(non_none_indices) == host_val.ndim
            and len(non_none_indices) >= 1
            and all(
                isinstance(ix, int) and not isinstance(ix, bool)
                for ix in non_none_indices[1:]
            )
            and host_val.shape[0] == n_size
            and (
                (
                    n_block_id is not None
                    and _sym_block_id(non_none_indices[0]) == n_block_id
                )
                or (
                    isinstance(non_none_indices[0], slice)
                    and non_none_indices[0] == slice(None)
                )
            )
        ):
            slot = (
                int(non_none_indices[1])
                if len(non_none_indices) == 2 and isinstance(non_none_indices[1], int)
                else None
            )
            if slot is not None and not (0 <= slot < int(host_val.shape[1])):
                return None
            return EpilogueAuxInput(
                node=node,
                kind="col_aux",
                dtype=load_val.dtype,
                tensor=host_val,
                host_tensor_node=host_node,
                slice_index=slot,
            )
        # 2-D row-col pair aux load: ``t[tile_m, :]`` or ``t[tile_m, tile_n]``
        # with exact shape ``[m_size, n_size]``.
        if (
            load_val.ndim == 2
            and host_val.ndim == 2
            and len(indices) == 2
            and _sym_block_id(indices[0]) == m_block_id
            and (
                (isinstance(indices[1], slice) and indices[1] == slice(None))
                or (n_block_id is not None and _sym_block_id(indices[1]) == n_block_id)
            )
            and host_val.shape[0] == m_size
            and host_val.shape[1] == n_size
        ):
            return EpilogueAuxInput(
                node=node,
                kind="rc_pair_aux",
                dtype=load_val.dtype,
                tensor=host_val,
                host_tensor_node=host_node,
            )
    return None


def _aux_input_to_spec(aux: EpilogueAuxInput) -> PointwiseInputSpec:
    act_dt = torch.float32 if aux.dtype in _FLOAT_AUX_DTYPES else aux.dtype
    is_tensor = aux.kind in ("col_aux", "rc_pair_aux", "tile_col_index")
    return PointwiseInputSpec(
        name=aux.node.name,
        fx_dtype=aux.dtype,
        actual_dtype=act_dt,
        is_tensor=is_tensor,
        operand_index=0,
    )


def _match_subgroup_reshape(node: Node) -> tuple[Node, int] | None:
    """Match ``x.reshape(tile_m, nb, G)`` where ``G in {16, 32, 64}``."""
    if (
        node.op == "call_function"
        and node.target in (torch.ops.aten.view.default, torch.ops.aten.reshape.default)
        and len(node.args) >= 2
        and isinstance(node.args[0], Node)
        and isinstance(node.args[1], (list, tuple))
        and len(node.args[1]) == 3
        and isinstance(node.args[1][2], int)
        and not isinstance(node.args[1][2], bool)
        and node.args[1][2] in _ADMITTED_SUBGROUP_WIDTHS
    ):
        return node.args[0], int(node.args[1][2])
    return None


def _is_nibble_shift_0_4(shift_node: Node) -> bool:
    """True strictly for ``hl.arange(0, 2) * 4`` (with optional broadcast views)."""
    cur = _unwrap_views(shift_node)
    if (
        cur.op == "call_function"
        and cur.target is torch.ops.aten.mul.Tensor
        and len(cur.args) >= 2
    ):
        a0, a1 = cur.args[0], cur.args[1]
        if isinstance(a0, Node) and a1 == 4:
            base = _unwrap_views(a0)
        elif isinstance(a1, Node) and a0 == 4:
            base = _unwrap_views(a1)
        else:
            return False
        if (
            base.op == "call_function"
            and base.target is torch.ops.prims.iota.default
            and len(base.args) >= 1
            and base.args[0] == 2
            and base.kwargs.get("start", 0) == 0
            and base.kwargs.get("step", 1) == 1
        ):
            return True
        if (
            base.op == "call_function"
            and base.target is creation_ops.arange
            and len(base.args) >= 2
            and base.args[0] == 0
            and base.args[1] == 2
        ):
            return True
    return False


_E2M1_RNE_THRESHOLDS = frozenset(
    {
        (torch.ops.aten.gt.Scalar, 0.25),
        (torch.ops.aten.ge.Scalar, 0.75),
        (torch.ops.aten.gt.Scalar, 1.25),
        (torch.ops.aten.ge.Scalar, 1.75),
        (torch.ops.aten.gt.Scalar, 2.5),
        (torch.ops.aten.ge.Scalar, 3.5),
        (torch.ops.aten.gt.Scalar, 5.0),
    }
)


def _match_e2m1_code_input(node: Node) -> Node | None:
    """Exact algebraic matcher for an IEEE-RNE FP4 E2M1 code builder:
    ``c = sum_i (abs(v) >/>= thresh_i).to(int)`` over the 7 exact E2M1 RNE
    thresholds ``{>0.25, >=0.75, >1.25, >=1.75, >2.5, >=3.5, >5.0}``, combined
    with ``((v < 0.0) & (c > 0)).to(int) << 3`` via ``|`` (or ``+``). Returns
    the float32 input ``v`` iff the tree is bit-exact with hardware
    ``cvt.rn.satfinite.e2m1x2.f32`` (+ NaN/neg-zero canonicalization)."""
    cur = _unwrap_views(node)
    if (
        cur.op != "call_function"
        or cur.target
        not in (torch.ops.aten.bitwise_or.Tensor, torch.ops.aten.add.Tensor)
        or cur.kwargs
        or len(cur.args) < 2
        or not isinstance(cur.args[0], Node)
        or not isinstance(cur.args[1], Node)
    ):
        return None

    def _is_zero_scalar(x: object) -> bool:
        return (
            isinstance(x, (int, float)) and not isinstance(x, bool) and float(x) == 0.0
        )

    def _match_sign_shift(n: Node) -> tuple[Node, Node] | None:
        # Matches ``((v < 0.0) & (c > 0)).to(int) << 3`` (either operand order on &).
        s = _unwrap_views(n)
        if (
            s.op != "call_function"
            or s.target is not torch.ops.aten.__lshift__.Scalar
            or len(s.args) < 2
            or not isinstance(s.args[0], Node)
            or s.args[1] != 3
        ):
            return None
        b_int = _unwrap_views(s.args[0])
        if (
            b_int.op == "call_function"
            and b_int.target is torch.ops.prims.convert_element_type.default
            and len(b_int.args) >= 1
            and isinstance(b_int.args[0], Node)
        ):
            b_int = _unwrap_views(b_int.args[0])
        if (
            b_int.op != "call_function"
            or b_int.target is not torch.ops.aten.bitwise_and.Tensor
            or len(b_int.args) < 2
            or not isinstance(b_int.args[0], Node)
            or not isinstance(b_int.args[1], Node)
        ):
            return None
        x0, x1 = _unwrap_views(b_int.args[0]), _unwrap_views(b_int.args[1])
        for lt_n, gt_n in ((x0, x1), (x1, x0)):
            if (
                lt_n.op == "call_function"
                and lt_n.target is torch.ops.aten.lt.Scalar
                and len(lt_n.args) >= 2
                and isinstance(lt_n.args[0], Node)
                and _is_zero_scalar(lt_n.args[1])
                and gt_n.op == "call_function"
                and gt_n.target is torch.ops.aten.gt.Scalar
                and len(gt_n.args) >= 2
                and isinstance(gt_n.args[0], Node)
                and _is_zero_scalar(gt_n.args[1])
            ):
                return _unwrap_views(lt_n.args[0]), _unwrap_views(gt_n.args[0])
        return None

    def _is_nonbool_int_tensor(node_x: Node) -> bool:
        vx = node_x.meta.get("val")
        return (
            isinstance(vx, torch.Tensor)
            and vx.dtype is not torch.bool
            and not vx.dtype.is_floating_point
            and not vx.dtype.is_complex
        )

    def _collect_thresholds(n: Node) -> tuple[Node, list[tuple[object, float]]] | None:
        # Flatten an integer ``add.Tensor`` sum tree of ``(abs(v) >/>= thresh).to(int)``.
        # Every addition and every cast leaf must have a non-bool integer dtype
        # (in PyTorch, adding bools is logical OR rather than a threshold count).
        stack: list[Node] = [n]
        abs_src: Node | None = None
        seen_terms: list[tuple[object, float]] = []
        while stack:
            item = _unwrap_views(stack.pop())
            if not _is_nonbool_int_tensor(item):
                return None
            if (
                item.op == "call_function"
                and item.target is torch.ops.aten.add.Tensor
                and not item.kwargs
                and len(item.args) >= 2
            ):
                add_a, add_b = item.args[0], item.args[1]
                if isinstance(add_a, Node) and isinstance(add_b, Node):
                    stack.extend((add_a, add_b))
                    continue
            if (
                item.op != "call_function"
                or item.target is not torch.ops.prims.convert_element_type.default
                or len(item.args) < 1
                or not isinstance(item.args[0], Node)
            ):
                return None
            item = _unwrap_views(item.args[0])
            if (
                item.op != "call_function"
                or item.target
                not in (torch.ops.aten.gt.Scalar, torch.ops.aten.ge.Scalar)
                or len(item.args) < 2
                or not isinstance(item.args[0], Node)
                or not isinstance(item.args[1], (int, float))
                or isinstance(item.args[1], bool)
            ):
                return None
            lhs_abs = _unwrap_views(item.args[0])
            if (
                lhs_abs.op != "call_function"
                or lhs_abs.target is not torch.ops.aten.abs.default
                or len(lhs_abs.args) < 1
                or not isinstance(lhs_abs.args[0], Node)
            ):
                return None
            src_v = _unwrap_views(lhs_abs.args[0])
            if abs_src is None:
                abs_src = src_v
            elif abs_src is not src_v:
                return None
            seen_terms.append((item.target, float(item.args[1])))
        if abs_src is None:
            return None
        return abs_src, seen_terms

    a0, a1 = _unwrap_views(cur.args[0]), _unwrap_views(cur.args[1])
    for mag_cand, sign_cand in ((a0, a1), (a1, a0)):
        sm = _match_sign_shift(sign_cand)
        if sm is None or sm[1] is not mag_cand:
            continue
        v_node = sm[0]
        v_val = v_node.meta.get("val")
        if not isinstance(v_val, torch.Tensor) or v_val.dtype is not torch.float32:
            continue
        th = _collect_thresholds(mag_cand)
        if th is None or th[0] is not v_node:
            continue
        if len(th[1]) == 7 and frozenset(th[1]) == _E2M1_RNE_THRESHOLDS:
            return v_node
    return None


def _match_paired_e2m1_pack(val_node: Node) -> tuple[Node, Node] | None:
    """Match ``(ce | (co << 4)).to(uint8)`` (or ``+``) where ``ce`` and ``co``
    are exact IEEE-RNE FP4 E2M1 code builders over ``(ve, vo)``."""
    cur = _unwrap_views(val_node)
    if (
        cur.op != "call_function"
        or cur.target is not torch.ops.prims.convert_element_type.default
        or len(cur.args) < 2
        or cur.args[1] is not torch.uint8
        or not isinstance(cur.args[0], Node)
    ):
        return None
    comb = _unwrap_views(cur.args[0])
    if (
        comb.op != "call_function"
        or comb.target
        not in (torch.ops.aten.bitwise_or.Tensor, torch.ops.aten.add.Tensor)
        or comb.kwargs
        or len(comb.args) < 2
        or not isinstance(comb.args[0], Node)
        or not isinstance(comb.args[1], Node)
    ):
        return None
    x0, x1 = _unwrap_views(comb.args[0]), _unwrap_views(comb.args[1])
    for lo_n, hi_n in ((x0, x1), (x1, x0)):
        if (
            hi_n.op == "call_function"
            and hi_n.target is torch.ops.aten.__lshift__.Scalar
            and len(hi_n.args) >= 2
            and isinstance(hi_n.args[0], Node)
            and hi_n.args[1] == 4
        ):
            ve = _match_e2m1_code_input(lo_n)
            vo = _match_e2m1_code_input(hi_n.args[0])
            if ve is not None and vo is not None:
                return (ve, vo)
    return None


def _match_nibble_pack_store_value(val_node: Node) -> tuple[Node, Node] | None:
    """Match 4-bit nibble packing ``sum(c.reshape(..., 2) << (arange(0, 2) * 4), -1).to(uint8)``
    -> returns ``(code_node, pack_sum_node)``."""
    cur = val_node
    if (
        cur.op == "call_function"
        and cur.target is torch.ops.prims.convert_element_type.default
        and len(cur.args) >= 2
        and cur.args[1] is torch.uint8
        and isinstance(cur.args[0], Node)
    ):
        cur = cur.args[0]
    if (
        cur.op == "call_function"
        and cur.target is torch.ops.aten.sum.dim_IntList
        and len(cur.args) >= 2
        and isinstance(cur.args[0], Node)
        and cur.args[1] in ([-1], [2])
    ):
        shifted = _unwrap_views(cur.args[0])
        if (
            shifted.op == "call_function"
            and shifted.target
            in (
                torch.ops.aten.bitwise_left_shift.Tensor,
                torch.ops.aten.__lshift__.Tensor,
            )
            and len(shifted.args) >= 2
            and isinstance(shifted.args[0], Node)
            and isinstance(shifted.args[1], Node)
            and _is_nibble_shift_0_4(shifted.args[1])
        ):
            lhs = shifted.args[0]
            lhs_val = lhs.meta.get("val")
            if (
                not isinstance(lhs_val, torch.Tensor)
                or lhs_val.ndim != 3
                or lhs_val.shape[2] != 2
            ):
                return None
            code_node = _unwrap_views(lhs)
            cval = code_node.meta.get("val")
            if (
                isinstance(cval, torch.Tensor)
                and cval.ndim in (2, 3)
                and cval.dtype
                in (
                    torch.int64,
                    torch.int32,
                    torch.uint8,
                    torch.int8,
                )
            ):
                return code_node, cur
    return None


# ---------------------------------------------------------------------------
# Generic Algebraic Rewrites
# ---------------------------------------------------------------------------


def detect_online_lse_pairs(
    reductions: Sequence[EpilogueReduction],
) -> tuple[OnlineLsePair, ...]:
    """Generic algebraic rewrite: detect ``(r_max = amax(x), r_sum = sum(exp(x - r_max)))``
    (or ``exp2``) over the same FX node ``x`` so ``staged_epilogue.py`` folds
    both into a single TMEM pass with online ``(m, l)`` rescaling."""
    pairs: list[OnlineLsePair] = []
    max_by_input: dict[Node, int] = {}
    for i, r in enumerate(reductions):
        if r.op == "amax" and r.scope == "row":
            max_by_input[_unwrap_views(r.input_node)] = i
    for j, r in enumerate(reductions):
        if r.op != "sum" or r.scope != "row":
            continue
        exp_node = _unwrap_views(r.input_node)
        if exp_node.op != "call_function":
            continue
        uses_exp2 = exp_node.target is torch.ops.aten.exp2.default
        if not uses_exp2 and exp_node.target is not torch.ops.aten.exp.default:
            continue
        if not exp_node.args or not isinstance(exp_node.args[0], Node):
            continue
        sub_node = _unwrap_views(exp_node.args[0])
        if (
            sub_node.op != "call_function"
            or sub_node.target is not torch.ops.aten.sub.Tensor
            or sub_node.kwargs
            or len(sub_node.args) < 2
            or not isinstance(sub_node.args[0], Node)
            or not isinstance(sub_node.args[1], Node)
        ):
            continue
        # The online update computes exp(x - running_max) in FP32. In
        # exp(v - v.amax(1)[:, None]).sum(1, dtype=torch.float32) with
        # BF16 v, both the subtraction and exp must round before the sum.
        if any(
            getattr(op.meta.get("val"), "dtype", None) != torch.float32
            for op in (sub_node, exp_node)
        ):
            continue
        x_node = _unwrap_views(sub_node.args[0])
        m_node = _unwrap_views(sub_node.args[1])
        max_idx = max_by_input.get(x_node)
        if max_idx is not None and reductions[max_idx].node is m_node:
            pairs.append(
                OnlineLsePair(
                    max_reduction_index=max_idx,
                    sum_reduction_index=j,
                    input_node=x_node,
                    uses_exp2=uses_exp2,
                )
            )
    return tuple(pairs)


# ---------------------------------------------------------------------------
# Main Unified FX DAG Analyzer
# ---------------------------------------------------------------------------


def _find_post_k_loop_acc_node(
    graphs: Sequence[GraphInfo], anchor: Node
) -> tuple[Node, torch.fx.Graph] | None:
    """Follow ``anchor`` out of its K-loop graph through ``_for_loop`` ->
    ``getitem`` -> ``_phi`` (or stay in the same graph if not in a K loop)."""
    gid_by_graph = {g.graph: g.graph_id for g in graphs}
    for u in anchor.users:
        if u.op == "output":
            gid = gid_by_graph.get(anchor.graph)
            out_args = u.args[0] if u.args else None
            if gid is None or not isinstance(out_args, (list, tuple)):
                return None
            out_idx = next((i for i, a in enumerate(out_args) if a is anchor), None)
            if out_idx is None:
                return None
            for ginfo in graphs:
                for node in ginfo.graph.nodes:
                    if (
                        node.op == "call_function"
                        and _tracing_ops.is_for_loop_target(node.target)
                        and node.args
                        and node.args[0] == gid
                    ):
                        for call_u in node.users:
                            if (
                                call_u.op == "call_function"
                                and call_u.target is operator.getitem
                                and len(call_u.args) >= 2
                                and call_u.args[1] == out_idx
                            ):
                                phi = next(
                                    (
                                        pu
                                        for pu in call_u.users
                                        if pu.op == "call_function"
                                        and pu.target is _tracing_ops._phi
                                    ),
                                    None,
                                )
                                root = phi if phi is not None else call_u
                                return root, root.graph
            return None
    return anchor, anchor.graph


def _is_getitem_of(node: Node, src: Node, idx: int) -> bool:
    return bool(
        node.op == "call_function"
        and node.target is operator.getitem
        and len(node.args) == 2
        and node.args[0] is src
        and node.args[1] == idx
    )


def supports_staged_topk(k: int, *, largest: object) -> bool:
    """The staged insertion sort keeps up to eight descending entries."""
    return 1 <= k <= 8 and largest is True


# topk(g(x)) = g(topk(x)) if g keeps the order of every row. log and
# sqrt do not qualify: their NaNs of negative inputs would rank first.
_INCREASING_OPS = frozenset(
    {
        torch.ops.aten.sigmoid.default,
        torch.ops.aten.exp.default,
        torch.ops.aten.tanh.default,
    }
)


def _increasing_input(node: Node) -> Node | None:
    """``x`` of a pointwise ``g(x)`` that ranks the columns like ``x``."""
    if (
        node.op != "call_function"
        or not node.args
        or not isinstance(node.args[0], Node)
        or node.kwargs
    ):
        return None
    src = _unwrap_views(node.args[0])
    val, src_val = node.meta.get("val"), src.meta.get("val")
    known_equal = CompileEnvironment.current().known_equal
    if (
        not isinstance(val, torch.Tensor)
        or not isinstance(src_val, torch.Tensor)
        or val.ndim != src_val.ndim
        or val.dtype not in _FLOAT_AUX_DTYPES
        or src_val.dtype not in _FLOAT_AUX_DTYPES
        or not all(starmap(known_equal, zip(val.shape, src_val.shape, strict=True)))
    ):
        return None
    if (
        node.target is torch.ops.prims.convert_element_type.default
        or node.target in _INCREASING_OPS
    ):
        return src
    if len(node.args) == 2 and isinstance(c := node.args[1], (int, float)):
        shift = node.target in (torch.ops.aten.add.Tensor, torch.ops.aten.sub.Tensor)
        scale = node.target in (torch.ops.aten.mul.Tensor, torch.ops.aten.div.Tensor)
        if math.isfinite(c) and (shift or (scale and c > 0)):
            return src
    return None


def _holds_sixteen_bits(node: Node) -> bool:
    """Whether every value of ``node`` is a bf16 or fp16 value."""
    node = _unwrap_views(node)
    val = node.meta.get("val")
    if not isinstance(val, torch.Tensor):
        return False
    if val.dtype == torch.float32 and (
        node.target is torch.ops.prims.convert_element_type.default
        and isinstance(node.args[0], Node)
    ):
        val = node.args[0].meta.get("val")
    return isinstance(val, torch.Tensor) and val.dtype in (
        torch.bfloat16,
        torch.float16,
    )


def _selection_key(node: Node) -> Node:
    """The value to compare in place of ``node`` in its topk.

    sigmoid(acc.to(bfloat16)) ranks like the rounded product. Comparing
    that saves n - k sigmoids per row and fits a value and its column in
    one word. The product before its rounding would need two words.
    """
    key = node
    packed = _holds_sixteen_bits(node)
    while (src := _increasing_input(node)) is not None:
        node = src
        if _holds_sixteen_bits(node):
            key, packed = node, True
        elif not packed:
            key = node
    return key


def _only_ranked(node: Node, selections: set[Node]) -> bool:
    """Whether ``node`` reaches nothing but the order of the selections."""
    return all(
        user in selections
        or (_increasing_input(user) is node and _only_ranked(user, selections))
        for user in node.users
    )


def _match_softmax(node: Node, reductions: set[Node]) -> tuple[Node, Node, Node] | None:
    """``(x, amax, sum)`` of ``exp(x - amax) / sum`` or its reciprocal form."""
    if (
        node.op != "call_function"
        or node.target not in (torch.ops.aten.div.Tensor, torch.ops.aten.mul.Tensor)
        or len(node.args) < 2
        or not isinstance(node.args[0], Node)
        or not isinstance(node.args[1], Node)
        or node.args[0].target is not torch.ops.aten.exp.default
    ):
        return None
    # exp(x) * w stays a pointwise input to topk. Only a
    # reciprocal can supply the denominator in the mul form.
    total = _unwrap_views(node.args[1])
    if node.target is torch.ops.aten.mul.Tensor:
        if (
            total.target is not torch.ops.aten.reciprocal.default
            or len(total.args) != 1
            or not isinstance(total.args[0], Node)
        ):
            return None
        total = _unwrap_views(total.args[0])
    shifted = _unwrap_views(cast("Node", node.args[0].args[0]))
    if (
        total not in reductions
        or shifted.target is not torch.ops.aten.sub.Tensor
        or shifted.kwargs
        or len(shifted.args) < 2
        or not isinstance(shifted.args[0], Node)
        or not isinstance(shifted.args[1], Node)
    ):
        return None
    peak = _unwrap_views(shifted.args[1])
    return (shifted.args[0], peak, total) if peak in reductions else None


def _selected_column(node: Node, topk: Node) -> bool:
    """Whether ``node`` is the topk's columns, in their dtype or converted."""
    node = _unwrap_views(node)
    if (
        node.target is torch.ops.prims.convert_element_type.default
        and isinstance(node.args[0], Node)
        and node.args[1] in (torch.int32, torch.int64)
    ):
        node = _unwrap_views(node.args[0])
    return _is_getitem_of(node, topk, 1)


def _is_canonical_scaled_col_index(
    item: object, n_block_id: int | None, divisor: int
) -> bool:
    """True strictly for ``tile_n.begin // divisor + hl.arange(0, tile_n // divisor)``."""
    if n_block_id is None or not isinstance(item, Node):
        return False
    cur = _unwrap_views(item)
    if (
        cur.op != "call_function"
        or cur.target is not torch.ops.aten.add.Tensor
        or len(cur.args) < 2
        or bool(cur.kwargs)
    ):
        return False
    a0, a1 = cur.args[0], cur.args[1]
    if not (isinstance(a0, Node) and isinstance(a1, Node)):
        return False

    def _is_tile_begin_div(n: Node) -> bool:
        return bool(
            n.op == "call_function"
            and n.target is operator.floordiv
            and len(n.args) == 2
            and isinstance(n.args[0], Node)
            and n.args[0].op == "call_function"
            and n.args[0].target is tile_ops.tile_begin
            and len(n.args[0].args) == 1
            and _sym_block_id(n.args[0].args[0]) == n_block_id
            and n.args[1] == divisor
        )

    def _is_unit_iota_of_tile_div(n: Node) -> bool:
        nu = _unwrap_views(n)
        if (
            nu.op == "call_function"
            and nu.target is torch.ops.prims.iota.default
            and len(nu.args) >= 1
            and nu.kwargs.get("start", 0) == 0
            and nu.kwargs.get("step", 1) == 1
        ):
            length = nu.args[0]
            if (
                isinstance(length, Node)
                and length.op == "call_function"
                and length.target is operator.floordiv
                and len(length.args) == 2
                and _sym_block_id(length.args[0]) == n_block_id
                and length.args[1] == divisor
            ):
                return True
            if (
                isinstance(length, int)
                and CompileEnvironment.has_current()
                and CompileEnvironment.current().known_equal(
                    CompileEnvironment.current().block_sizes[n_block_id].var,
                    length * divisor,
                )
            ):
                return True
        return False

    return (_is_tile_begin_div(a0) and _is_unit_iota_of_tile_div(a1)) or (
        _is_tile_begin_div(a1) and _is_unit_iota_of_tile_div(a0)
    )


def _lower_selection(
    reduction: EpilogueReduction,
    *,
    folds: Sequence[Node],
    values: Sequence[Node],
    rows: int | torch.SymInt,
    leaves: dict[Node, PointwiseInputSpec],
) -> EpilogueReduction | None:
    """Lower the work on the ``k`` selected values, one rank at a time.

    In ``v / (v.sum(-1, keepdim=True) + eps)`` every operand holds one
    value per rank or one per row, a scalar of the lane that owns the row.
    """
    env = CompileEnvironment.current()
    topk = reduction.node
    known = dict(leaves)

    def scalar(node: Node) -> PointwiseInputSpec:
        dtype = node.meta["val"].dtype
        return PointwiseInputSpec(
            name=node.name,
            fx_dtype=dtype,
            # The INT32 sum of 16777216 and 1 has no FP32 value.
            actual_dtype=torch.float32 if dtype.is_floating_point else dtype,
            is_tensor=False,
            operand_index=0,
        )

    def lower(roots: Sequence[Node]) -> LoweredFxDag | None:
        # v.reshape([4, tile_m]) or t[:, None] with four entries could
        # broadcast against the ranks along another axis.
        stack, seen = list(roots), set(known)
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            val = node.meta.get("val")
            if isinstance(val, torch.Tensor) and val.ndim:
                if (
                    val.ndim > 2
                    or not env.known_equal(val.shape[0], rows)
                    or (val.ndim == 2 and val.shape[1] not in (1, reduction.k_top))
                ):
                    return None
            stack.extend(node.all_input_nodes)
        return lower_fx_dag_to_tensorssa(roots, known)

    leaf = reduction.probability or reduction.input_node
    value = lower_fx_dag_to_tensorssa(
        [cast("Node", topk.args[0])], {**known, leaf: scalar(leaf)}
    )
    if value is None:
        return None
    for user in topk.users:
        if _is_getitem_of(user, topk, 0):
            known[user] = scalar(user)
    lowered = []
    for node in folds:
        if not _node_uses_any(node, {topk}):
            continue
        dims = node.args[1] if len(node.args) > 1 else None
        inp = node.args[0]
        if (
            node.target not in _REDUCTION_OPS
            or node.target is torch.ops.aten.mean.dim
            or dims not in ([-1], [1])
            or not isinstance(inp, Node)
            or not isinstance(val := inp.meta.get("val"), torch.Tensor)
            or val.ndim != 2
            or val.shape[1] != reduction.k_top
            or node.meta["val"].dtype not in (val.dtype, torch.float32)
        ):
            return None
        dag = lower([inp])
        if dag is None:
            return None
        lowered.append(SelectionFold(node, _REDUCTION_OPS[node.target][0], inp, dag))
        known[node] = scalar(node)
    dag = lower(values) if values else None
    if values and dag is None:
        return None
    return dataclasses.replace(
        reduction, value_dag=value, folds=tuple(lowered), selection_dag=dag
    )


def _is_tile_id_node(item: object, block_id: int | None) -> bool:
    return (
        block_id is not None
        and isinstance(item, Node)
        and item.op == "call_function"
        and item.target is tile_ops.tile_id
        and len(item.args) >= 1
        and _sym_block_id(item.args[0]) == block_id
    )


def analyze_tcgen05_staged_epilogue(
    graphs: Sequence[GraphInfo],
    anchor: Node,
    *,
    m_block_id: int | None = None,
    n_block_id: int | None = None,
    m_size: int | None = None,
    n_size: int | None = None,
) -> Tcgen05StagedEpilogue | None:
    """Analyze a tcgen05 matmul anchor's post-K-loop FX graph into a unified
    :class:`Tcgen05StagedEpilogue` plan backed strictly by ``PointwiseLowering``.

    Returns ``None`` if the epilogue has no multi-stage / sub-group / top-k /
    full-width reductions (simple tiled stores and partial reduction sinks stay on
    ``store_epilogue.py`` + ``row_reduction_epilogue.py``) or contains an
    unsupported op/layout.
    """
    found = _find_post_k_loop_acc_node(graphs, anchor)
    if found is None:
        return None
    acc_root, root_graph = found
    acc_val = acc_root.meta.get("val")
    if (
        not isinstance(acc_val, torch.Tensor)
        or acc_val.dtype is not torch.float32
        or acc_val.ndim != 2
    ):
        return None
    # Auto-infer (m_block_id, n_block_id, m_size, n_size) from the accumulator's
    # tile shape when callers pass only ``(graphs, anchor)``.
    if m_block_id is None or m_size is None or n_size is None:
        if not (CompileEnvironment.has_current() and HostFunction.has_current()):
            return None
        env = CompileEnvironment.current()
        if m_block_id is None:
            m_bid = (
                env.get_block_id(acc_val.shape[0])
                if isinstance(acc_val.shape[0], torch.SymInt)
                else None
            )
            if m_bid is None:
                return None
            m_block_id = m_bid
        if n_block_id is None and isinstance(acc_val.shape[1], torch.SymInt):
            n_block_id = env.get_block_id(acc_val.shape[1])
        if m_size is None:
            m_sz = env.block_sizes[m_block_id].size
            if not isinstance(m_sz, int):
                return None
            m_size = m_sz
        if n_size is None:
            if n_block_id is not None:
                n_sz = env.block_sizes[n_block_id].size
                if not isinstance(n_sz, int):
                    return None
                n_size = n_sz
            elif isinstance(acc_val.shape[1], int):
                n_size = int(acc_val.shape[1])
            else:
                return None

    # Detect fixed-N RHS metadata (optional head axis and paired even/odd
    # sibling ``addmm`` with verified zero accumulator init).
    head_block_id: int | None = None
    head_count = 1
    paired_even_odd = False
    partner_anchor: Node | None = None
    partner_acc_root: Node | None = None
    fn_res = None
    if (
        CompileEnvironment.has_current()
        and len(anchor.args) >= 3
        and isinstance(anchor.args[1], Node)
        and isinstance(anchor.args[2], Node)
    ):
        fn_res = analyze_fixed_n_rhs(
            anchor.args[2],
            CompileEnvironment.current(),
            anchor_addmm=anchor,
            lhs_node=anchor.args[1],
        )
        if fn_res is not None:
            fn_info = fn_res[4]
            head_block_id = fn_info.head_block_id
            head_count = fn_info.heads
            if fn_info.is_interleaved_pair:
                if fn_info.interleaved_partner_addmm is None:
                    return None
                p_out = find_interleaved_partner_root_output(
                    graphs, fn_info.interleaved_partner_addmm
                )
                if (
                    p_out is None
                    or p_out[0].graph is not root_graph
                    or not is_zero_init_full(p_out[1])
                ):
                    return None
                paired_even_odd = True
                partner_anchor = fn_info.interleaved_partner_addmm
                partner_acc_root = p_out[0]

    acc_roots_set: set[Node] = {acc_root}
    if partner_acc_root is not None:
        acc_roots_set.add(partner_acc_root)

    # Detect fixed narrow logical subgroup width ``G in {16, 32}`` on ``n_block_id``
    # (or ``G_logical in {8, 16}`` -> physical ``2 * G_logical`` when paired
    # even/odd, e.g. NVFP4 ``block_size=[None, 8]``).
    fixed_n_subgroup: int | None = None
    if n_block_id is not None and CompileEnvironment.has_current():
        n_src = CompileEnvironment.current().block_sizes[n_block_id].block_size_source
        if (
            isinstance(n_src, FixedBlockSizeSource)
            and isinstance(n_src.value, int)
            and not isinstance(n_src.value, bool)
        ):
            p_scale = 2 if paired_even_odd else 1
            if n_src.value * p_scale in (16, 32):
                fixed_n_subgroup = int(n_src.value) * p_scale

    reachable: list[Node] = []
    seen: set[Node] = set()
    stack = list(acc_roots_set)
    stores_raw: list[Node] = []
    reductions_raw: list[Node] = []
    subgroup_view_width: dict[Node, int] = {}

    while stack:
        cur = stack.pop()
        if cur in seen or cur.graph is not root_graph:
            continue
        seen.add(cur)
        reachable.append(cur)
        if cur.op == "call_function":
            sg = _match_subgroup_reshape(cur)
            if sg is not None:
                subgroup_view_width[cur] = sg[1]
            if cur.target is memory_ops.store:
                if _store_has_extra_mask(cur):
                    return None
                stores_raw.append(cur)
                continue
            if (
                cur.target in _REDUCTION_OPS
                or cur.target is torch.ops.aten.topk.default
                or cur.target is torch.ops.aten._softmax.default
            ):
                reductions_raw.append(cur)
        for u in cur.users:
            if u not in seen:
                stack.append(u)

    if not stores_raw or not reductions_raw:
        return None

    # 2. Classify all reductions (``subgroup`` vs ``row``; ``sum/amax/amin/topk``).
    #    First record top-k nodes so post-topk renormalization sums
    #    (``sum(getitem(topk, 0))``) are recognized as top-k renorm rather than
    #    a separate tile reduction.
    topk_nodes = {n for n in reductions_raw if n.target is torch.ops.aten.topk.default}
    nibble_pack_sums: set[Node] = set()
    for st in stores_raw:
        if len(st.args) >= 3 and isinstance(st.args[2], Node):
            np_match = _match_nibble_pack_store_value(st.args[2])
            if np_match is not None:
                nibble_pack_sums.add(np_match[1])
    reductions: list[EpilogueReduction] = []
    reduction_nodes: set[Node] = set()
    subgroup_widths_seen: set[int] = set()
    topk_decomposed_softmax: dict[Node, tuple[Node, Node, Node]] = {}
    topk_direct_softmax: dict[Node, Node] = {}
    selection_folds: list[Node] = []
    for rnode in (n for n in root_graph.nodes if n in set(reductions_raw)):
        if rnode in nibble_pack_sums:
            continue
        if rnode.target is torch.ops.aten.topk.default:
            if len(rnode.args) < 2 or not isinstance(rnode.args[0], Node):
                return None
            k_top = rnode.args[1]
            if type(k_top) is not int:
                return None
            dim = rnode.args[2] if len(rnode.args) >= 3 else rnode.kwargs.get("dim", -1)
            if dim not in (-1, 1):
                return None
            largest = (
                rnode.args[3]
                if len(rnode.args) >= 4
                else rnode.kwargs.get("largest", True)
            )
            if not supports_staged_topk(k_top, largest=largest):
                return None
            # topk(softmax(x).to(bfloat16)) ranks like softmax(x), which ranks
            # like x. The other values are computed for the selected ranks.
            source = rnode.args[0]
            while (
                source.target is not torch.ops.aten._softmax.default
                and _match_softmax(source, reduction_nodes) is None
                and (below := _increasing_input(source)) is not None
            ):
                source = below
            softmax_fused = True
            if (parts := _match_softmax(source, reduction_nodes)) is not None:
                inp = _selection_key(parts[0])
                topk_decomposed_softmax[rnode] = parts
            elif (
                source.target is torch.ops.aten._softmax.default
                and len(source.args) >= 2
                and isinstance(source.args[0], Node)
                and source.args[1] in (-1, 1)
            ):
                inp = source.args[0]
                topk_direct_softmax[rnode] = source
            else:
                softmax_fused = False
                inp = _selection_key(rnode.args[0])
            reductions.append(
                EpilogueReduction(
                    node=rnode,
                    op="topk",
                    identity=-math.inf,
                    scope="row",
                    input_node=inp,
                    k_top=k_top,
                    softmax_fused=softmax_fused,
                    packed_key=_holds_sixteen_bits(inp),
                )
            )
            reduction_nodes.add(rnode)
            continue

        # v.sum(-1) and v.amax(-1) of the selected values fold k registers.
        if topk_nodes and _node_uses_any(rnode, topk_nodes):
            selection_folds.append(rnode)
            continue

        if rnode.target is torch.ops.aten._softmax.default:
            if (
                len(rnode.args) >= 2
                and rnode.args[1] in (-1, 1)
                and _only_ranked(rnode, topk_nodes)
            ):
                continue
            return None

        if rnode.target not in _REDUCTION_OPS:
            return None
        op_name, ident = _REDUCTION_OPS[rnode.target]
        if len(rnode.args) < 2:
            return None
        dims = rnode.args[1]
        if not isinstance(dims, (list, tuple)) or len(dims) != 1:
            return None
        dim = dims[0]
        raw_inp = rnode.args[0]
        if raw_inp is None and "_extra_args" in rnode.kwargs:
            extra = rnode.kwargs["_extra_args"]
            if (
                isinstance(extra, (list, tuple))
                and extra
                and isinstance(extra[0], Node)
                and extra[0].args
                and isinstance(extra[0].args[0], (list, tuple))
                and extra[0].args[0]
                and isinstance(extra[0].args[0][0], Node)
            ):
                raw_inp = extra[0].args[0][0]
        if not isinstance(raw_inp, Node):
            return None
        inp = raw_inp
        inp_val = inp.meta.get("val")
        result = rnode.meta.get("val")
        # The staged accumulator is FP32. A reduction with a different
        # narrow dtype may require converting the input before the fold.
        if (
            not isinstance(inp_val, torch.Tensor)
            or not isinstance(result, torch.Tensor)
            or inp_val.dtype not in _FLOAT_AUX_DTYPES
            or result.dtype not in (inp_val.dtype, torch.float32)
        ):
            return None
        # Sub-group reduction on 3-D ``[BM, nb, G]`` along dim -1 / 2.
        if inp_val.ndim == 3 and dim in (-1, 2):
            sg_w = None
            for vnode, w in subgroup_view_width.items():
                if vnode is inp or _node_uses_any(inp, {vnode}):
                    sg_w = w
                    break
            if sg_w is None:
                return None
            subgroup_widths_seen.add(sg_w)
            reductions.append(
                EpilogueReduction(
                    node=rnode,
                    op=op_name,
                    identity=ident,
                    scope="subgroup",
                    input_node=inp,
                    group_width=sg_w,
                    is_mean=(rnode.target is torch.ops.aten.mean.dim),
                )
            )
            reduction_nodes.add(rnode)
            continue
        # Full-row (or narrow fixed-subgroup) reduction on 2-D ``[BM, BN]`` along dim 1 / -1.
        if inp_val.ndim == 2 and dim in (-1, 1):
            # v.reshape(1, -1).expand(tile_m, -1).sum(1) has the same
            # row count as v.sum(1), but spans the entire tile. Check
            # both logical dimensions before treating views as transparent.
            if not CompileEnvironment.has_current() or not all(
                CompileEnvironment.current().known_equal(
                    inp_val.size(axis), acc_val.size(axis)
                )
                for axis in (0, 1)
            ):
                return None
            if fixed_n_subgroup is not None:
                subgroup_widths_seen.add(fixed_n_subgroup)
                reductions.append(
                    EpilogueReduction(
                        node=rnode,
                        op=op_name,
                        identity=ident,
                        scope="subgroup",
                        input_node=inp,
                        group_width=fixed_n_subgroup,
                        is_mean=(rnode.target is torch.ops.aten.mean.dim),
                    )
                )
            else:
                reductions.append(
                    EpilogueReduction(
                        node=rnode,
                        op=op_name,
                        identity=ident,
                        scope="row",
                        input_node=inp,
                        is_mean=(rnode.target is torch.ops.aten.mean.dim),
                    )
                )
            reduction_nodes.add(rnode)
            continue
        return None

    if not reductions:
        return None
    if subgroup_widths_seen and (
        len(subgroup_widths_seen) > 1 or any(r.scope != "subgroup" for r in reductions)
    ):
        return None
    subgroup_width = next(iter(subgroup_widths_seen)) if subgroup_widths_seen else None

    online_lse_pairs = tuple(
        p
        for p in detect_online_lse_pairs(reductions)
        if not _node_uses_any(p.input_node, reduction_nodes)
    )
    fused_sum_idxs = {p.sum_reduction_index for p in online_lse_pairs}
    # Bind each softmax-fused top-k reduction to its exact online-LSE pair (or
    # decline if a decomposed softmax's reductions did not match online-LSE).
    lse_by_sum_node = {
        reductions[p.sum_reduction_index].node: idx
        for idx, p in enumerate(online_lse_pairs)
    }
    extra_reds: list[EpilogueReduction] = []
    for i, r in enumerate(list(reductions)):
        if r.op == "topk" and r.softmax_fused:
            if r.node in topk_decomposed_softmax:
                x_node, max_n, sum_n = topk_decomposed_softmax[r.node]
                pair_idx = lse_by_sum_node.get(sum_n)
                if pair_idx is None:
                    return None
                pair = online_lse_pairs[pair_idx]
                if max_n is not reductions[pair.max_reduction_index].node:
                    return None
                if _unwrap_views(pair.input_node) is not _unwrap_views(x_node):
                    return None
                reductions[i] = dataclasses.replace(r, softmax_lse_pair_index=pair_idx)
            else:
                m_idx = len(reductions) + len(extra_reds)
                l_idx = m_idx + 1
                extra_reds.extend(
                    (
                        EpilogueReduction(
                            node=r.node,
                            op="amax",
                            identity=-math.inf,
                            scope="row",
                            input_node=r.input_node,
                            synthetic=True,
                        ),
                        EpilogueReduction(
                            node=r.node,
                            op="sum",
                            identity=0.0,
                            scope="row",
                            input_node=r.input_node,
                            synthetic=True,
                        ),
                    )
                )
                pair_idx = len(online_lse_pairs)
                online_lse_pairs = (
                    *online_lse_pairs,
                    OnlineLsePair(
                        max_reduction_index=m_idx,
                        sum_reduction_index=l_idx,
                        input_node=r.input_node,
                        uses_exp2=False,
                    ),
                )
                fused_sum_idxs.add(l_idx)
                reductions[i] = dataclasses.replace(r, softmax_lse_pair_index=pair_idx)
    if extra_reds:
        reductions.extend(extra_reds)

    # A second scan can evaluate (x - mean[:, None]).square() only
    # after mean is complete. Require a full, unmasked row per scan.
    # A tiled mean needs the active column count on the last tile.
    dependent: list[int] = []
    for i, r in enumerate(reductions):
        if i in fused_sum_idxs or not _node_uses_any(r.input_node, reduction_nodes):
            continue
        if (
            r.op == "topk"
            or r.scope != "row"
            or n_block_id is not None
            or full_row_width(n_size) != n_size
        ):
            return None
        dependent.append(i)

    # 3. Partition stores & reductions cleanly into:
    #    - Stage 1: per-element ops over acc + aux feeding Stage-1 reductions & Pass-1 stores
    #    - Stage 1b: per-row / per-group scalar ops depending ONLY on reduction outputs +
    #      non-column aux/scalars (evaluated ONCE per row or per group, never per subtile!)
    #    - Stage 2: per-element ops over acc (or live Stage-1 values for subgroup) +
    #      Stage-1b scalars + aux feeding Pass-2 stores & Pass-2 reductions.
    stores: list[EpilogueStore] = []
    stage1_roots: list[Node] = [
        r.input_node
        for r in reductions
        if not _node_uses_any(r.input_node, reduction_nodes)
    ]
    stage1b_roots: list[Node] = []
    stage2_roots: list[Node] = []
    topk_idx_by_node = {r.node: i for i, r in enumerate(reductions) if r.op == "topk"}

    head_dim_in_output: int | None = None
    for st in (n for n in root_graph.nodes if n in set(stores_raw)):
        if (
            len(st.args) < 3
            or not isinstance(st.args[0], Node)
            or not isinstance(st.args[2], Node)
        ):
            return None
        dst_val = st.args[0].meta.get("val")
        val_node = st.args[2]
        val_fake = val_node.meta.get("val")
        if not isinstance(dst_val, torch.Tensor) or not isinstance(
            val_fake, torch.Tensor
        ):
            return None
        uses_red = _node_uses_any(val_node, reduction_nodes)

        # Top-k values / indices stores (`out_w[tile_m, :] = v`, `out_i[tile_m, :] = i`).
        matched_topk = next(
            (
                idx
                for tnode, idx in topk_idx_by_node.items()
                if _node_uses_any(val_node, {tnode})
            ),
            None,
        )
        if matched_topk is not None:
            # out[tile_m, :] stores one value per rank, or a statistic of
            # the ranks kept as [tile_m, 1]. out[tile_m] stores a scalar.
            st_indices = st.args[1] if isinstance(st.args[1], (list, tuple)) else ()
            k_top = reductions[matched_topk].k_top
            if (
                dst_val.ndim not in (1, 2)
                or len(st_indices) != dst_val.ndim
                or _sym_block_id(st_indices[0]) != m_block_id
                or st_indices[1:] not in ([], [slice(None)], (), (slice(None),))
                or not isinstance(columns := (*dst_val.shape, 0)[1], int)
                or (columns not in (0, 1) and columns != k_top)
                or not (
                    is_tensorssa_dtype(dst_val.dtype) or dst_val.dtype == torch.int64
                )
            ):
                return None
            stores.append(
                EpilogueStore(
                    store_node=st,
                    kind="topk_indices"
                    if _selected_column(val_node, reductions[matched_topk].node)
                    else "topk_values",
                    value_node=val_node,
                    tensor=dst_val,
                    stage_index=1,
                    topk_reduction_index=matched_topk,
                    topk_columns=columns,
                )
            )
            continue

        # Classify 2-D tile / paired-tile / SF / partial stores with strict
        # subscript layout validation.
        st_indices = st.args[1] if isinstance(st.args[1], (list, tuple)) else ()

        def _is_head_begin(item: object) -> bool:
            return (
                head_block_id is not None
                and isinstance(item, Node)
                and item.op == "call_function"
                and item.target is tile_ops.tile_begin
                and len(item.args) == 1
                and _sym_block_id(item.args[0]) == head_block_id
            )

        if val_fake.ndim == 2 and dst_val.dtype in _DIRECT_TILE_STORE_DTYPES:
            nibble_match = _match_nibble_pack_store_value(val_node)
            if nibble_match is not None:
                if (
                    dst_val.ndim != 2
                    or len(st_indices) != 2
                    or _sym_block_id(st_indices[0]) != m_block_id
                    or not _is_canonical_scaled_col_index(st_indices[1], n_block_id, 2)
                ):
                    return None
                nibble_code = nibble_match[0]
                stores.append(
                    EpilogueStore(
                        store_node=st,
                        kind="tile_tma_nibble_pack",
                        value_node=nibble_code,
                        tensor=dst_val,
                        stage_index=2 if uses_red else 1,
                    )
                )
                (stage2_roots if uses_red else stage1_roots).append(nibble_code)
            elif (
                paired_even_odd
                and dst_val.ndim in (3, 4)
                and len(st_indices) == dst_val.ndim
                and int(dst_val.shape[-1]) == 2
                and type(st_indices[-1]) is int
                and st_indices[-1] in (0, 1)
                and isinstance(st_indices[-2], slice)
                and st_indices[-2] == slice(None)
            ):
                paired_slot = int(st_indices[-1])
                if head_block_id is not None:
                    if dst_val.ndim != 4:
                        return None
                    if (
                        _is_head_begin(st_indices[0])
                        and _sym_block_id(st_indices[1]) == m_block_id
                    ):
                        if int(dst_val.shape[1]) != m_size or m_size % 128 != 0:
                            return None
                        st_hdim = 0
                    elif _sym_block_id(st_indices[0]) == m_block_id and _is_head_begin(
                        st_indices[1]
                    ):
                        st_hdim = 1
                    else:
                        return None
                    if head_dim_in_output is not None and head_dim_in_output != st_hdim:
                        return None
                    head_dim_in_output = st_hdim
                elif dst_val.ndim != 3 or _sym_block_id(st_indices[0]) != m_block_id:
                    return None
                stores.append(
                    EpilogueStore(
                        store_node=st,
                        kind="paired_tile_tma",
                        value_node=val_node,
                        tensor=dst_val,
                        stage_index=2 if uses_red else 1,
                        paired_slot=paired_slot,
                    )
                )
                (stage2_roots if uses_red else stage1_roots).append(val_node)
            elif (
                subgroup_width is not None
                and uses_red
                and dst_val.ndim == 2
                and len(st_indices) == 2
                and _sym_block_id(st_indices[0]) == m_block_id
                and _is_canonical_scaled_col_index(
                    st_indices[1], n_block_id, subgroup_width
                )
                and int(dst_val.shape[-1]) == n_size // subgroup_width
            ):
                stores.append(
                    EpilogueStore(
                        store_node=st,
                        kind="sf_plain",
                        value_node=val_node,
                        tensor=dst_val,
                        stage_index=1,
                        sf_group_width=subgroup_width,
                    )
                )
                stage1b_roots.append(val_node)
            else:
                acc_val = acc_root.meta.get("val")
                if (
                    not isinstance(acc_val, torch.Tensor)
                    or acc_val.ndim != 2
                    or val_fake.shape[1] != acc_val.shape[1]
                ):
                    return None
                if head_block_id is not None:
                    if (
                        dst_val.ndim != 3
                        or len(st_indices) != 3
                        or int(dst_val.shape[2]) != n_size
                        or not (
                            isinstance(st_indices[2], slice)
                            and st_indices[2] == slice(None)
                        )
                    ):
                        return None
                    if (
                        _is_head_begin(st_indices[0])
                        and _sym_block_id(st_indices[1]) == m_block_id
                    ):
                        if int(dst_val.shape[1]) != m_size or m_size % 128 != 0:
                            return None
                        st_hdim = 0
                    elif _sym_block_id(st_indices[0]) == m_block_id and _is_head_begin(
                        st_indices[1]
                    ):
                        st_hdim = 1
                    else:
                        return None
                    if head_dim_in_output is not None and head_dim_in_output != st_hdim:
                        return None
                    head_dim_in_output = st_hdim
                elif (
                    dst_val.ndim != 2
                    or int(dst_val.shape[1]) != n_size
                    or len(st_indices) != 2
                    or _sym_block_id(st_indices[0]) != m_block_id
                    or not (
                        (
                            n_block_id is not None
                            and _sym_block_id(st_indices[1]) == n_block_id
                        )
                        or (
                            isinstance(st_indices[1], slice)
                            and st_indices[1] == slice(None)
                        )
                    )
                ):
                    return None
                stores.append(
                    EpilogueStore(
                        store_node=st,
                        kind="tile_tma",
                        value_node=val_node,
                        tensor=dst_val,
                        stage_index=2 if uses_red else 1,
                    )
                )
                (stage2_roots if uses_red else stage1_roots).append(val_node)
        elif val_fake.ndim == 1 and dst_val.dtype in _SF_DTYPES:
            # For a full-width dot, sums[tile_m] has one writer per row.
            # For a tiled N, retain the required sums[tile_m, tile_n.id].
            # Require at least one full 16-column group. The narrower
            # 8-column stage needs a 64-byte K-major pitch, which a
            # BF16 block_k=16 does not provide.
            whole_row = (
                uses_red
                and fn_res is not None
                and n_size >= 16
                # The symbolic extent of b[t, :] can name a reduction
                # dimension (e.g. 96 columns), not a second writer.
                and (
                    n_block_id is None
                    or CompileEnvironment.current().block_sizes[n_block_id].reduction
                )
                and head_block_id is None
                and subgroup_width is None
                and not paired_even_odd
                and dst_val.ndim == 1
                and isinstance(dst_val.shape[0], int)
                and dst_val.shape[0] == m_size
                and len(st_indices) == 1
                and isinstance(st_indices[0], Node)
                and "tile_with_offset" not in st_indices[0].meta
                and _sym_block_id(st_indices[0]) == m_block_id
            )
            if not whole_row and (
                dst_val.ndim != 2
                or len(st_indices) != 2
                or _sym_block_id(st_indices[0]) != m_block_id
                or not _is_tile_id_node(st_indices[1], n_block_id)
            ):
                return None
            sf_expected_cols = (
                n_size // (fixed_n_subgroup // 2)
                if (fixed_n_subgroup is not None and paired_even_odd)
                else (
                    n_size // fixed_n_subgroup if fixed_n_subgroup is not None else -1
                )
            )
            if (
                fixed_n_subgroup is not None
                and uses_red
                and int(dst_val.shape[-1]) == sf_expected_cols
            ):
                stores.append(
                    EpilogueStore(
                        store_node=st,
                        kind="sf_plain",
                        value_node=val_node,
                        tensor=dst_val,
                        stage_index=1,
                        sf_group_width=fixed_n_subgroup,
                    )
                )
                stage1b_roots.append(val_node)
            else:
                stores.append(
                    EpilogueStore(
                        store_node=st,
                        kind="row" if whole_row else "partial_row",
                        value_node=val_node,
                        tensor=dst_val,
                        stage_index=1,
                    )
                )
                if uses_red and val_node not in reduction_nodes:
                    stage1b_roots.append(val_node)
        else:
            return None

    # b[tile_k, :] also occurs in kernels with only a tile store,
    # e.g. out[i, :] = v + v.sum(1)[:, None]. Keep the existing MMA
    # lowering there. Selecting the staged path for that output alone
    # would reject a 64-row CTA, which needs lane ownership.
    if (
        fn_res is not None
        and fn_res[4].rhs_k_stride_dim == 0
        and not any(
            store.kind in ("row", "topk_values", "topk_indices") for store in stores
        )
    ):
        return None

    # Validate tile store cardinality: paired_even_odd requires an exact Pass-2
    # paired (slot 0 + slot 1) store into one tensor; otherwise allow <= 1
    # plain/nibble-pack tile_tma store and <= 1 sf_plain store.
    plain_tile_stores = [
        s for s in stores if s.kind in ("tile_tma", "tile_tma_nibble_pack")
    ]
    paired_stores = [s for s in stores if s.kind == "paired_tile_tma"]
    if paired_even_odd:
        if subgroup_width is not None:
            # Paired subgroup quantization (e.g. NVFP4 ``q[tile_m, tile_n2]``):
            # one half-width uint8 ``tile_tma`` packed store (not nibble-pack,
            # which would require quarter-width geometry) and no paired stores.
            if (
                paired_stores
                or len(plain_tile_stores) > 1
                or any(s.kind == "tile_tma_nibble_pack" for s in plain_tile_stores)
            ):
                return None
        elif (
            plain_tile_stores
            or len(paired_stores) != 2
            or {s.paired_slot for s in paired_stores} != {0, 1}
            or any(s.stage_index != 2 for s in paired_stores)
            or paired_stores[0].store_node.args[0]
            is not paired_stores[1].store_node.args[0]
        ):
            return None
    elif paired_stores or len(plain_tile_stores) > 1:
        return None
    sf_stores = [s for s in stores if s.kind == "sf_plain"]
    if len(sf_stores) > 1:
        return None

    # Check whether a paired even/odd subgroup uint8 tile_tma store is an exact
    # IEEE-RNE FP4 E2M1 nibble pack ``(e2m1(ve) | (e2m1(vo) << 4)).to(uint8)``:
    # if so, lower only ``(ve, vo)`` in stage2_dag and emit Blackwell native
    # ``cutlass.Float4E2M1FN`` (``cvt.rn.satfinite.e2m1x2.f32``) + TMA store.
    e2m1_pair_inputs: tuple[Node, Node] | None = None
    if (
        paired_even_odd
        and subgroup_width is not None
        and len(plain_tile_stores) == 1
        and plain_tile_stores[0].kind == "tile_tma"
        and plain_tile_stores[0].stage_index == 2
        and plain_tile_stores[0].tensor.dtype is torch.uint8
    ):
        e2m1_match = _match_paired_e2m1_pack(plain_tile_stores[0].value_node)
        if e2m1_match is not None:
            e2m1_pair_inputs = e2m1_match
            old_val = plain_tile_stores[0].value_node
            stage2_roots = [n for n in stage2_roots if n is not old_val]
            stage2_roots.extend(e2m1_pair_inputs)

    # Keep TMEM live until the final pass stores the normalized matrix.
    if dependent and not any(s.stage_index == 2 for s in stores):
        return None

    # Add fused online-LSE Pass-2 reduction inputs (``sum(exp(x - mx))``) to stage2_roots.
    for i, r in enumerate(reductions):
        if i in fused_sum_idxs and _node_uses_any(r.input_node, reduction_nodes):
            stage2_roots.append(r.input_node)

    # 4. Discover all auxiliary / scalar leaf inputs BEFORE Stage-1b boundary
    #    extraction so column-dependent leaves (``col_aux``, ``rc_pair_aux``,
    #    ``tile_col_index``) are never hoisted into per-row Stage 1b!
    aux_by_node: dict[Node, EpilogueAuxInput] = {}
    base_leaves: dict[Node, PointwiseInputSpec] = {
        root_n: PointwiseInputSpec(
            name=root_n.name,
            fx_dtype=torch.float32,
            actual_dtype=torch.float32,
            is_tensor=True,
            operand_index=0,
        )
        for root_n in acc_roots_set
    }

    def _discover_leaves(roots: Sequence[Node], stop_nodes: set[Node]) -> None:
        visited: set[Node] = set()
        work = list(roots)
        while work:
            cur = work.pop()
            if cur in visited or cur in stop_nodes or cur in base_leaves:
                continue
            visited.add(cur)
            aux = _classify_aux_leaf(
                cur,
                m_block_id=m_block_id,
                n_block_id=n_block_id,
                m_size=m_size,
                n_size=n_size,
            )
            if aux is not None:
                aux_by_node[cur] = aux
                base_leaves[cur] = _aux_input_to_spec(aux)
                continue
            for a in cur.args:
                if isinstance(a, Node):
                    work.append(a)
                elif isinstance(a, (list, tuple)):
                    for item in a:
                        if isinstance(item, Node):
                            work.append(item)
            for v in cur.kwargs.values():
                if isinstance(v, Node):
                    work.append(v)

    fold_roots = [reductions[i].input_node for i in dependent]
    selection_roots = [
        *selection_folds,
        *(s.value_node for s in stores if s.kind == "topk_values"),
    ]
    _discover_leaves(
        [
            *stage1_roots,
            *fold_roots,
            *stage1b_roots,
            *stage2_roots,
            *selection_roots,
        ],
        reduction_nodes,
    )
    col_dependent_leaves = {
        n
        for n, aux in aux_by_node.items()
        if aux.kind in ("col_aux", "rc_pair_aux", "tile_col_index")
    }

    # Identify maximal Stage-1b scalar boundary nodes referenced by Stage 2
    # (nodes depending on reduction outputs but NOT directly on ``acc_root``
    # or any column-dependent aux leaf outside ``reduction_nodes``).
    def _is_stage1b_scalar(n: Node) -> bool:
        if n in reduction_nodes:
            return True
        if n.op != "call_function" or n in acc_roots_set or n in col_dependent_leaves:
            return False
        if not _node_uses_any(n, reduction_nodes):
            return False
        seen_s: set[Node] = set()
        stk = [n]
        while stk:
            c = stk.pop()
            if c in reduction_nodes:
                continue
            if c in acc_roots_set or c in col_dependent_leaves:
                return False
            if c in seen_s:
                continue
            seen_s.add(c)
            for a in c.args:
                if isinstance(a, Node):
                    stk.append(a)
                elif isinstance(a, (list, tuple)):
                    for it in a:
                        if isinstance(it, Node):
                            stk.append(it)
            for v in c.kwargs.values():
                if isinstance(v, Node):
                    stk.append(v)
        return True

    stage1b_boundary: list[Node] = []
    seen_s2: set[Node] = set()
    stk2 = list(stage2_roots)
    while stk2:
        c = stk2.pop()
        if c in seen_s2:
            continue
        seen_s2.add(c)
        if _is_stage1b_scalar(c):
            if c not in reduction_nodes and c not in stage1b_boundary:
                stage1b_boundary.append(c)
            continue
        for a in c.args:
            if isinstance(a, Node):
                stk2.append(a)
            elif isinstance(a, (list, tuple)):
                for it in a:
                    if isinstance(it, Node):
                        stk2.append(it)
        for v in c.kwargs.values():
            if isinstance(v, Node):
                stk2.append(v)
    for bnode in stage1b_boundary:
        if bnode not in stage1b_roots:
            stage1b_roots.append(bnode)

    # 5. Lower Stage 1, Stage 1b, and Stage 2 cleanly without redundant recomputation!
    # Scope int64 -> int32 narrowing STRICTLY to the eq/ne comparison nodes
    # consuming a verified ``int64_col_target`` leaf (never whole-DAG narrowing!).
    stage1_narrow_nodes: set[Node] = set()
    for aux_node, aux_info in aux_by_node.items():
        if aux_info.int64_col_target:
            stk_n = list(aux_node.users)
            seen_n: set[Node] = set()
            while stk_n:
                u = stk_n.pop()
                if u in seen_n:
                    continue
                seen_n.add(u)
                if u.op == "call_function" and u.target in (
                    torch.ops.aten.eq.Tensor,
                    torch.ops.aten.ne.Tensor,
                ):
                    stage1_narrow_nodes.add(u)
                else:
                    stk_n.extend(u.users)
    stage1_dag = lower_fx_dag_to_tensorssa(
        stage1_roots,
        base_leaves,
        narrow_int64_nodes=frozenset(stage1_narrow_nodes),
    )
    if stage1_dag is None:
        return None

    # Every Stage-1 reduction, top-k, and online-LSE input must lower to a
    # TensorSSA fragment rather than a broadcast scalar constant (such as
    # torch.full_like(acc, 1.0)), which neither .reduce() nor tmp_rmem.store()
    # can consume.
    s1_tensor_nodes: set[Node] = {n for n, sp in base_leaves.items() if sp.is_tensor}
    s1_tensor_nodes.update(
        st.node
        for st in stage1_dag.steps
        if st.program is not None and st.program.is_tensor_ssa
    )
    s1_tensor_nodes.update(
        n for n, sp in stage1_dag.output_specs.items() if sp.is_tensor
    )

    def _s1_is_tensor(node_x: Node) -> bool:
        return (
            node_x in s1_tensor_nodes
            or stage1_dag.aliases.get(node_x, node_x) in s1_tensor_nodes
        )

    for r in reductions:
        if not _node_uses_any(r.input_node, reduction_nodes) and not _s1_is_tensor(
            r.input_node
        ):
            return None
    for pair in online_lse_pairs:
        if not _s1_is_tensor(pair.input_node):
            return None

    red_leaves: dict[Node, PointwiseInputSpec] = dict(base_leaves)
    for r in reductions:
        if r.op == "topk" or r.synthetic:
            continue
        red_leaves[r.node] = PointwiseInputSpec(
            name=r.node.name,
            fx_dtype=r.node.meta["val"].dtype,
            actual_dtype=torch.float32,
            is_tensor=False,
            operand_index=0,
        )

    for i in dependent:
        inp = reductions[i].input_node
        dag = lower_fx_dag_to_tensorssa([inp], red_leaves)
        if dag is None or not dag.output_specs[inp].is_tensor:
            return None
        reductions[i] = dataclasses.replace(reductions[i], input_dag=dag)

    for i, r in enumerate(reductions):
        if r.op == "topk":
            selection = _lower_selection(
                dataclasses.replace(r, probability=topk_direct_softmax.get(r.node)),
                folds=selection_folds,
                values=[
                    s.value_node
                    for s in stores
                    if s.kind == "topk_values" and s.topk_reduction_index == i
                ],
                rows=acc_val.shape[0],
                # A matrix value has no rank axis, even for k == n.
                leaves={n: sp for n, sp in red_leaves.items() if not sp.is_tensor},
            )
            if selection is None:
                return None
            reductions[i] = selection

    stage1b_dag = (
        lower_fx_dag_to_tensorssa(stage1b_roots, red_leaves) if stage1b_roots else None
    )
    if stage1b_roots and stage1b_dag is None:
        return None

    # Stage 2 consumes pre-computed Stage-1b scalars (and live Stage-1 values
    # when ``subgroup_width is not None`` so nothing is evaluated twice!).
    stage2_leaves: dict[Node, PointwiseInputSpec] = dict(red_leaves)
    if stage1b_dag is not None:
        for bnode, bspec in stage1b_dag.output_specs.items():
            stage2_leaves[bnode] = dataclasses.replace(bspec, operand_index=0)
    if subgroup_width is not None:
        for s1_step in stage1_dag.steps:
            s1_val = s1_step.node.meta.get("val")
            if isinstance(s1_val, torch.Tensor) and is_tensorssa_dtype(s1_val.dtype):
                act = (
                    torch.float32 if s1_val.dtype in _FLOAT_AUX_DTYPES else s1_val.dtype
                )
                stage2_leaves[s1_step.node] = PointwiseInputSpec(
                    name=s1_step.node.name,
                    fx_dtype=s1_val.dtype,
                    actual_dtype=act,
                    is_tensor=True,
                    operand_index=0,
                )

    # Scope Stage-2 int64 -> int32 narrowing strictly to proven-bounded
    # nibble-pack code trees (constants in [-32768, 32767], aten.where over
    # proven-bounded branches, and add/bitwise_or over proven-bounded inputs;
    # never arbitrary int64 mul/shift/sub that could overflow int32).
    stage2_narrow_nodes: set[Node] = set()
    nibble_roots = [s.value_node for s in stores if s.kind == "tile_tma_nibble_pack"]
    if nibble_roots:
        proven_int_bounds: dict[Node, tuple[int, int]] = {}

        def _prove_bounded_int64(n: Node) -> tuple[int, int] | None:
            if n in proven_int_bounds:
                return proven_int_bounds[n]
            if n in stage2_leaves:
                return None
            nv = n.meta.get("val")
            if not isinstance(nv, torch.Tensor) or nv.dtype is not torch.int64:
                return None
            if n.op != "call_function":
                return None
            tgt = n.target
            if tgt in (
                torch.ops.aten.scalar_tensor.default,
                torch.ops.aten.full.default,
                torch.ops.aten.full_like.default,
            ):
                raw_c = (
                    n.args[0]
                    if tgt is torch.ops.aten.scalar_tensor.default
                    else (n.args[1] if len(n.args) >= 2 else None)
                )
                if isinstance(raw_c, int) and abs(raw_c) <= 32767:
                    proven_int_bounds[n] = (raw_c, raw_c)
                    stage2_narrow_nodes.add(n)
                    return (raw_c, raw_c)
                return None
            if tgt is torch.ops.aten.where.self and len(n.args) >= 3:
                lo_hi: list[tuple[int, int]] = []
                for br in (n.args[1], n.args[2]):
                    if isinstance(br, int) and abs(br) <= 32767:
                        lo_hi.append((br, br))
                    elif isinstance(br, Node):
                        b = _prove_bounded_int64(br)
                        if b is None:
                            return None
                        lo_hi.append(b)
                    else:
                        return None
                res = (min(lo_hi[0][0], lo_hi[1][0]), max(lo_hi[0][1], lo_hi[1][1]))
                proven_int_bounds[n] = res
                stage2_narrow_nodes.add(n)
                return res
            if tgt is torch.ops.aten.add.Tensor and not n.kwargs and len(n.args) >= 2:
                bs: list[tuple[int, int]] = []
                for arg in (n.args[0], n.args[1]):
                    if isinstance(arg, int) and abs(arg) <= 32767:
                        bs.append((arg, arg))
                    elif isinstance(arg, Node):
                        b = _prove_bounded_int64(arg)
                        if b is None:
                            return None
                        bs.append(b)
                    else:
                        return None
                lo = bs[0][0] + bs[1][0]
                hi = bs[0][1] + bs[1][1]
                if max(abs(lo), abs(hi)) <= 1 << 30:
                    proven_int_bounds[n] = (lo, hi)
                    stage2_narrow_nodes.add(n)
                    return (lo, hi)
                return None
            if tgt is torch.ops.aten.bitwise_or.Tensor and len(n.args) >= 2:
                bs = []
                for arg in (n.args[0], n.args[1]):
                    if isinstance(arg, int) and 0 <= arg <= 32767:
                        bs.append((arg, arg))
                    elif isinstance(arg, Node):
                        b = _prove_bounded_int64(arg)
                        if b is None or b[0] < 0 or b[1] > 32767:
                            return None
                        bs.append(b)
                    else:
                        return None
                hi_or = (1 << max(bs[0][1], bs[1][1]).bit_length()) - 1
                res = (0, hi_or)
                proven_int_bounds[n] = res
                stage2_narrow_nodes.add(n)
                return res
            if tgt is torch.ops.prims.convert_element_type.default and len(n.args) >= 2:
                src_n = n.args[0]
                if isinstance(src_n, Node):
                    sv = src_n.meta.get("val")
                    if isinstance(sv, torch.Tensor) and sv.dtype in (
                        torch.bool,
                        torch.uint8,
                        torch.int8,
                        torch.int16,
                    ):
                        proven_int_bounds[n] = (-32768, 32767)
                        stage2_narrow_nodes.add(n)
                        return (-32768, 32767)
            return None

        for nr in nibble_roots:
            _prove_bounded_int64(nr)

    stage2_dag = (
        lower_fx_dag_to_tensorssa(
            stage2_roots,
            stage2_leaves,
            narrow_int64_nodes=frozenset(stage2_narrow_nodes),
        )
        if stage2_roots
        else None
    )
    if (
        e2m1_pair_inputs is not None
        and stage2_dag is not None
        and not stage2_safe_for_vector_s1b(
            stage2_dag,
            {n for n, sp in stage2_leaves.items() if not sp.is_tensor},
        )
    ):
        # Stage 2 consumes a Stage-1b scalar through a scalar-only op (e.g.
        # torch.where); decline the hoisted Float4E2M1FN shortcut at admission
        # and fall back cleanly to the generic per-group uint8 packing DAG.
        e2m1_pair_inputs = None
        fallback_roots = [s.value_node for s in stores if s.stage_index == 2]
        for r in reductions:
            if r.op != "topk" and _node_uses_any(r.input_node, reduction_nodes):
                fallback_roots.append(r.input_node)
        stage2_roots = fallback_roots
        stage2_dag = (
            lower_fx_dag_to_tensorssa(
                stage2_roots,
                stage2_leaves,
                narrow_int64_nodes=frozenset(stage2_narrow_nodes),
            )
            if stage2_roots
            else None
        )
    if stage2_roots and stage2_dag is None:
        return None

    # A full-width dot has no N tile ID for the partial-row emitter.
    # Leave ordinary tiled single-stage sinks to row_reduction_epilogue.
    needs_staged_epilogue = (
        subgroup_width is not None
        or bool(online_lse_pairs)
        or any(r.op == "topk" for r in reductions)
        or any(s.stage_index == 2 for s in stores)
        or any(s.kind == "row" for s in stores)
    )
    if not needs_staged_epilogue:
        return None

    store_node_set = {s.store_node for s in stores}
    owned_nodes = frozenset(
        n for n in reachable if n not in acc_roots_set and n not in store_node_set
    )
    final_store = stores[-1].store_node
    return Tcgen05StagedEpilogue(
        anchor=anchor,
        acc_root=acc_root,
        m_block_id=m_block_id,
        n_block_id=n_block_id,
        m_size=m_size,
        n_size=n_size,
        head_block_id=head_block_id,
        head_count=head_count,
        head_dim_in_output=head_dim_in_output,
        aux_inputs=tuple(aux_by_node.values()),
        stage1_dag=stage1_dag,
        reductions=tuple(reductions),
        stage1b_dag=stage1b_dag,
        stage2_dag=stage2_dag,
        stores=tuple(stores),
        owned_nodes=owned_nodes,
        final_store=final_store,
        online_lse_pairs=online_lse_pairs,
        subgroup_width=subgroup_width,
        paired_even_odd=paired_even_odd,
        partner_anchor=partner_anchor,
        partner_acc_root=partner_acc_root,
        e2m1_pair_inputs=e2m1_pair_inputs,
    )
