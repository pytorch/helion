"""Grouped tcgen05 worklist A-operand producers: gathered-A and pointwise prologues.

Replaces the TMA-A load path on Blackwell SM100/SM103 grouped device-offset
worklists with:
- ``cpasync`` / ``gather4`` gathered-A producers (``x[tok[r], k]``, optional
  ``// topk`` floor-div and ``keep[r] < E`` validity masking),
- ``ldst`` pointwise A-prologue warps lowered directly onto
  ``pointwise_epilogue.lower_fx_dag_to_tensorssa`` / ``emit_fx_dag`` (supporting
  both TensorSSA vector steps and scalar elementwise steps for interleaved-pair
  or deep prologues, plus 1-D per-row and 2-D/3-D per-group-K aux loads), and
- ``coop_n=2`` cooperative N-cluster A-sharing across ``cluster_n=2`` pairs.
"""

from __future__ import annotations

import ast
import dataclasses
import operator
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch.fx import Node

from ....language import memory_ops
from ....language import view_ops
from ...ast_extension import statement_from_string
from ...compile_environment import CompileEnvironment
from ...inductor_lowering import PointwiseLowering
from ..device_state import Tcgen05Orientation
from ..flat_gather_lane import base_aligned_for_seed
from ..memory_ops import tensor_proven_base_alignment
from ..tcgen05_constants import TCGEN05_GROUPED_A_PRODUCER_CPASYNC
from ..tcgen05_constants import TCGEN05_GROUPED_A_PRODUCER_GATHER4
from ..tcgen05_constants import TCGEN05_GROUPED_A_PRODUCER_LDST
from ..tcgen05_constants import TCGEN05_GROUPED_COOP_BARRIER_ID
from .pointwise_epilogue import LoweredFxDag
from .pointwise_epilogue import PointwiseInputSpec
from .pointwise_epilogue import emit_fx_dag
from .pointwise_epilogue import is_tensorssa_dtype
from .pointwise_epilogue import lower_fx_dag_to_tensorssa

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from ...device_function import DeviceFunction
    from ...generate_ast import GenerateAST
    from ..device_state import CuteTcgen05GroupedPlan

GROUPED_A_PRODUCER_RUNTIME = "_helion_tc_gprod"
_PREAMBLE = (
    "import helion._compiler.cute._tcgen05_grouped_a_producer_runtime as "
    f"{GROUPED_A_PRODUCER_RUNTIME}"
)
_FLASH_RUNTIME_ALIAS = "_helion_flash_rt"
_FLASH_RUNTIME_ALT_ALIAS = "_helion_flash_rt_mod"

_INTEGER_DTYPES = frozenset({torch.int32, torch.int64})
_MMA_16BIT_DTYPES = frozenset({torch.float16, torch.bfloat16})
_PROLOGUE_LOAD_DTYPES = frozenset(
    {
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
    }
)
_CUTLASS_DTYPE_NAME: dict[torch.dtype, str] = {
    torch.float16: "cutlass.Float16",
    torch.bfloat16: "cutlass.BFloat16",
    torch.float32: "cutlass.Float32",
    torch.float8_e4m3fn: "cutlass.Float8E4M3FN",
    torch.float8_e5m2: "cutlass.Float8E5M2",
}


@dataclasses.dataclass(frozen=True, eq=False)
class GroupedPrologue2DLeaf:
    """One 2-D or 3-D-slice operand load entering an A-prologue DAG."""

    node: Node
    tensor: torch.Tensor
    tensor_arg_node: Node
    slice_index: int | None
    slice_count: int


@dataclasses.dataclass(frozen=True, eq=False)
class GroupedPrologueRowAux:
    """One 1-D per-row scalar auxiliary load entering an A-prologue DAG."""

    node: Node
    tensor: torch.Tensor
    tensor_arg_node: Node


@dataclasses.dataclass(frozen=True, eq=False)
class GroupedPrologueGroupKAux:
    """One per-group-K auxiliary load (``b[g, k]`` or ``b3[g, k, c]``)."""

    node: Node
    tensor: torch.Tensor
    tensor_arg_node: Node
    slice_index: int | None
    slice_count: int


@dataclasses.dataclass(frozen=True, eq=False)
class GroupedPointwiseAPrologue:
    """Lowered pointwise DAG feeding operand A of a grouped tcgen05 worklist."""

    root_node: Node
    output_dtype: torch.dtype
    leaves_2d: tuple[GroupedPrologue2DLeaf, ...]
    row_aux: tuple[GroupedPrologueRowAux, ...]
    group_k_aux: tuple[GroupedPrologueGroupKAux, ...]
    dag: LoweredFxDag
    owned_loads: frozenset[Node]
    owned_nodes: frozenset[Node]
    scalar_dag: LoweredFxDag | None = None


@dataclasses.dataclass(frozen=True, eq=False)
class GroupedAProducerPlan:
    """Validated gathered-LHS or pointwise-prologue specification for a grouped
    tcgen05 worklist."""

    source_tensor: torch.Tensor
    source_node: Node
    source_arg_node: Node
    index_tensor: torch.Tensor | None
    index_node: Node | None
    index_arg_node: Node | None
    index_div: int
    keep_tensor: torch.Tensor | None
    keep_node: Node | None
    keep_arg_node: Node | None
    keep_bound: int | None
    slots: int
    x_rows: int
    k_size: int
    row_index: Node
    row_offset: Node
    valid_m: Node
    valid_extent: Node
    owned_loads: frozenset[Node]
    owned_nodes: frozenset[Node]
    gathered: bool = True
    prologue: GroupedPointwiseAPrologue | None = None

    @property
    def has_keep(self) -> bool:
        return self.keep_tensor is not None

    @property
    def has_prologue(self) -> bool:
        return self.prologue is not None


@dataclasses.dataclass(frozen=True, eq=False)
class _GatheredRowScaffold:
    index_tensor: torch.Tensor
    index_node: Node
    index_arg_node: Node
    index_div: int
    keep_tensor: torch.Tensor | None
    keep_node: Node | None
    keep_arg_node: Node | None
    keep_bound: int | None
    slots: int
    row_index: Node
    row_offset: Node
    valid_m: Node
    valid_extent: Node
    owned_loads: frozenset[Node]
    owned_nodes: frozenset[Node]


def _resolve_int_literal(node: object) -> int | None:
    if isinstance(node, int) and not isinstance(node, bool):
        return int(node)
    if isinstance(node, Node):
        val = node.meta.get("val")
        if isinstance(val, int) and not isinstance(val, bool):
            return int(val)
        if (
            node.op == "call_function"
            and node.target is torch.ops.aten.scalar_tensor.default
            and node.args
            and isinstance(node.args[0], int)
            and not isinstance(node.args[0], bool)
        ):
            return int(node.args[0])
    return None


def _match_direct_row_expr(
    row_node: Node,
    *,
    cg: GenerateAST,
    m_block_id: int,
    trace_outer: Callable[[GenerateAST, Node], Node],
    is_tile_index_fn: Callable[[GenerateAST, Node, int], bool],
) -> tuple[Node, Node] | None:
    """Match ``rows = start + row_tile.index``."""
    outer = trace_outer(cg, row_node)
    if (
        outer.op != "call_function"
        or outer.target not in (operator.add, torch.ops.aten.add.Tensor)
        or len(outer.args) != 2
        or outer.kwargs
        or not all(isinstance(arg, Node) for arg in outer.args)
    ):
        return None
    a0, a1 = cast("tuple[Node, Node]", outer.args)
    if is_tile_index_fn(cg, a0, m_block_id):
        return outer, a1
    if is_tile_index_fn(cg, a1, m_block_id):
        return outer, a0
    return None


def _match_valid_lt_extent(
    node: Node,
    *,
    cg: GenerateAST,
    m_block_id: int,
    trace_outer: Callable[[GenerateAST, Node], Node],
    is_tile_index_fn: Callable[[GenerateAST, Node, int], bool],
) -> tuple[Node, Node] | None:
    """Match ``valid = row_tile.index < extent``."""
    outer = trace_outer(cg, node)
    if (
        outer.op != "call_function"
        or outer.target not in (operator.lt, torch.ops.aten.lt.Tensor)
        or len(outer.args) != 2
        or outer.kwargs
        or not isinstance(outer.args[0], Node)
        or not isinstance(outer.args[1], Node)
    ):
        return None
    if is_tile_index_fn(cg, outer.args[0], m_block_id):
        return outer, outer.args[1]
    return None


def _match_gathered_row_scaffold(
    cg: GenerateAST,
    *,
    prim_row_arg: Node,
    prim_mask_base: Node,
    m_block_id: int,
    trace_outer: Callable[[GenerateAST, Node], Node],
    is_tile_index_fn: Callable[[GenerateAST, Node, int], bool],
) -> _GatheredRowScaffold | None:
    """Unified indirect-gather row/mask scaffold matcher shared by plain
    gathered-A worklists and pointwise A-prologues."""
    owned_nodes: set[Node] = set()
    owned_loads: set[Node] = set()
    token_outer = trace_outer(cg, prim_row_arg)
    if prim_row_arg is not token_outer:
        owned_nodes.add(prim_row_arg)

    index_div = 1
    idx_load = token_outer
    if (
        token_outer.op == "call_function"
        and len(token_outer.args) == 2
        and isinstance(token_outer.args[0], Node)
        and (
            (
                token_outer.target is torch.ops.aten.div.Tensor_mode
                and token_outer.kwargs.get("rounding_mode") == "floor"
            )
            or (
                token_outer.target
                in (operator.floordiv, torch.ops.aten.floor_divide.default)
                and not token_outer.kwargs
            )
        )
    ):
        div_lit = _resolve_int_literal(token_outer.args[1])
        if div_lit is None or div_lit <= 0:
            return None
        index_div = div_lit
        owned_nodes.add(token_outer)
        idx_load = trace_outer(cg, token_outer.args[0])

    if (
        idx_load.op != "call_function"
        or idx_load.target is not memory_ops.load
        or len(idx_load.args) < 2
        or not isinstance(idx_load.args[0], Node)
        or not isinstance(idx_load.args[1], (list, tuple))
        or len(idx_load.args[1]) != 1
        or not isinstance(idx_load.args[1][0], Node)
    ):
        return None
    idx_arg = idx_load.args[0]
    idx_tensor = idx_arg.meta.get("val")
    if (
        not isinstance(idx_tensor, torch.Tensor)
        or idx_tensor.ndim != 1
        or not isinstance(idx_tensor.shape[0], int)
        or idx_tensor.dtype not in _INTEGER_DTYPES
    ):
        return None
    slots = int(idx_tensor.shape[0])
    owned_loads.add(idx_load)
    owned_nodes.add(idx_load)

    direct = _match_direct_row_expr(
        idx_load.args[1][0],
        cg=cg,
        m_block_id=m_block_id,
        trace_outer=trace_outer,
        is_tile_index_fn=is_tile_index_fn,
    )
    if direct is None:
        return None
    row_index, row_offset = direct

    mask_1d = trace_outer(cg, prim_mask_base)
    if prim_mask_base is not mask_1d:
        owned_nodes.add(prim_mask_base)
    keep_tensor: torch.Tensor | None = None
    keep_node: Node | None = None
    keep_arg: Node | None = None
    keep_bound: int | None = None
    v_direct = _match_valid_lt_extent(
        mask_1d,
        cg=cg,
        m_block_id=m_block_id,
        trace_outer=trace_outer,
        is_tile_index_fn=is_tile_index_fn,
    )
    if v_direct is not None:
        valid_m, valid_extent = v_direct
    elif (
        mask_1d.op == "call_function"
        and mask_1d.target
        in (
            operator.and_,
            torch.ops.aten.bitwise_and.Tensor,
            torch.ops.aten.logical_and.default,
        )
        and len(mask_1d.args) == 2
        and not mask_1d.kwargs
        and isinstance(mask_1d.args[0], Node)
        and isinstance(mask_1d.args[1], Node)
    ):
        owned_nodes.add(mask_1d)
        a0, a1 = cast("tuple[Node, Node]", mask_1d.args)
        v0 = _match_valid_lt_extent(
            a0,
            cg=cg,
            m_block_id=m_block_id,
            trace_outer=trace_outer,
            is_tile_index_fn=is_tile_index_fn,
        )
        v1 = _match_valid_lt_extent(
            a1,
            cg=cg,
            m_block_id=m_block_id,
            trace_outer=trace_outer,
            is_tile_index_fn=is_tile_index_fn,
        )
        if v0 is not None:
            valid_m, valid_extent = v0
            keep_cmp = trace_outer(cg, a1)
        elif v1 is not None:
            valid_m, valid_extent = v1
            keep_cmp = trace_outer(cg, a0)
        else:
            return None
        if (
            keep_cmp.op != "call_function"
            or keep_cmp.target
            not in (
                operator.lt,
                torch.ops.aten.lt.Tensor,
                torch.ops.aten.lt.Scalar,
            )
            or len(keep_cmp.args) != 2
            or not isinstance(keep_cmp.args[0], Node)
        ):
            return None
        kb = _resolve_int_literal(keep_cmp.args[1])
        if kb is None or kb <= 0:
            return None
        kload = trace_outer(cg, keep_cmp.args[0])
        if (
            kload.op != "call_function"
            or kload.target is not memory_ops.load
            or len(kload.args) < 2
            or not isinstance(kload.args[0], Node)
            or not isinstance(kload.args[1], (list, tuple))
            or len(kload.args[1]) != 1
            or not isinstance(kload.args[1][0], Node)
            or trace_outer(cg, kload.args[1][0]) is not row_index
        ):
            return None
        ktensor = kload.args[0].meta.get("val")
        if (
            not isinstance(ktensor, torch.Tensor)
            or ktensor.ndim != 1
            or ktensor.shape[0] != slots
            or ktensor.dtype not in _INTEGER_DTYPES
        ):
            return None
        if len(kload.args) > 2 and kload.args[2] is not None:
            if (
                not isinstance(kload.args[2], Node)
                or trace_outer(cg, kload.args[2]) is not valid_m
            ):
                return None
        keep_tensor, keep_node, keep_arg, keep_bound = ktensor, kload, kload.args[0], kb
        owned_loads.add(kload)
        owned_nodes.update((kload, keep_cmp))
    else:
        return None

    idx_mask = idx_load.args[2] if len(idx_load.args) > 2 else None
    if idx_mask is not None:
        if not isinstance(idx_mask, Node):
            return None
        im_outer = trace_outer(cg, idx_mask)
        if im_outer is not valid_m and im_outer is not mask_1d:
            return None

    return _GatheredRowScaffold(
        index_tensor=idx_tensor,
        index_node=idx_load,
        index_arg_node=idx_arg,
        index_div=index_div,
        keep_tensor=keep_tensor,
        keep_node=keep_node,
        keep_arg_node=keep_arg,
        keep_bound=keep_bound,
        slots=slots,
        row_index=row_index,
        row_offset=row_offset,
        valid_m=valid_m,
        valid_extent=valid_extent,
        owned_loads=frozenset(owned_loads),
        owned_nodes=frozenset(owned_nodes),
    )


def analyze_grouped_gathered_lhs(
    cg: GenerateAST,
    lhs_load: Node,
    source_fake: torch.Tensor,
    *,
    m_block_id: int,
    k_block_id: int,
    trace_outer: Callable[[GenerateAST, Node], Node],
    is_tile_index_fn: Callable[[GenerateAST, Node, int], bool],
    broadcast_mask_base_fn: Callable[[Node, int], Node | None],
    exact_block_id_fn: Callable[[object], int | None],
) -> GroupedAProducerPlan | None:
    """Match a gathered LHS load ``hl.load(x, [token, inner], extra_mask=...)``
    inside a grouped worklist K loop via ``_match_gathered_row_scaffold``."""
    if (
        lhs_load.op != "call_function"
        or lhs_load.target is not memory_ops.load
        or len(lhs_load.args) < 3
        or lhs_load.kwargs
    ):
        return None
    source_arg, indices, extra_mask = (
        lhs_load.args[0],
        lhs_load.args[1],
        lhs_load.args[2],
    )
    if (
        not isinstance(source_arg, Node)
        or not isinstance(indices, list | tuple)
        or len(indices) != 2
        or not isinstance(indices[0], Node)
        or not isinstance(indices[1], Node)
        or not isinstance(extra_mask, Node)
    ):
        return None
    if (
        source_fake.ndim != 2
        or source_fake.dtype not in _MMA_16BIT_DTYPES
        or not isinstance(source_fake.shape[0], int)
        or not isinstance(source_fake.shape[1], int)
        or source_fake.shape[0] <= 0
        or source_fake.shape[1] <= 0
        or source_fake.shape[1] % 64 != 0
        or not isinstance(source_fake.stride(0), int)
        or not isinstance(source_fake.stride(1), int)
        or source_fake.stride(1) != 1
        or (int(source_fake.stride(0)) * source_fake.element_size()) % 16 != 0
    ):
        return None
    env = CompileEnvironment.current()
    lhs_k_bid = exact_block_id_fn(indices[1])
    if lhs_k_bid is None or env.canonical_block_id(lhs_k_bid) != env.canonical_block_id(
        k_block_id
    ):
        return None
    mask_base = broadcast_mask_base_fn(extra_mask, 1)
    if mask_base is None:
        return None
    sc = _match_gathered_row_scaffold(
        cg,
        prim_row_arg=indices[0],
        prim_mask_base=mask_base,
        m_block_id=m_block_id,
        trace_outer=trace_outer,
        is_tile_index_fn=is_tile_index_fn,
    )
    if sc is None:
        return None
    return GroupedAProducerPlan(
        source_tensor=source_fake,
        source_node=lhs_load,
        source_arg_node=source_arg,
        index_tensor=sc.index_tensor,
        index_node=sc.index_node,
        index_arg_node=sc.index_arg_node,
        index_div=sc.index_div,
        keep_tensor=sc.keep_tensor,
        keep_node=sc.keep_node,
        keep_arg_node=sc.keep_arg_node,
        keep_bound=sc.keep_bound,
        slots=sc.slots,
        x_rows=int(source_fake.shape[0]),
        k_size=int(source_fake.shape[1]),
        row_index=sc.row_index,
        row_offset=sc.row_offset,
        valid_m=sc.valid_m,
        valid_extent=sc.valid_extent,
        owned_loads=sc.owned_loads | {lhs_load},
        owned_nodes=sc.owned_nodes | {lhs_load, extra_mask},
        gathered=True,
    )


def _ensure_flash_runtime_import(df: DeviceFunction) -> str:
    alias = df.module_helper_name(_FLASH_RUNTIME_ALIAS, _FLASH_RUNTIME_ALT_ALIAS)
    preamble = f"from helion._compiler.cute import _flash_runtime as {alias}"
    statements = df.codegen.module_statements
    if not any(ast.unparse(stmt) == preamble for stmt in statements):
        statements.append(statement_from_string(preamble))
    return alias


def register_grouped_a_producer_runtime_import(df: DeviceFunction) -> None:
    """Import ``_tcgen05_grouped_a_producer_runtime`` into the generated module."""
    statements = df.codegen.module_statements
    if not any(ast.unparse(stmt) == _PREAMBLE for stmt in statements):
        statements.append(statement_from_string(_PREAMBLE))


def _cta_tile_row_exprs(
    grouped: CuteTcgen05GroupedPlan,
    *,
    source_m_tile: int,
    cluster_m: int,
) -> tuple[str, str]:
    cta_rows = source_m_tile // cluster_m
    cta_rank_expr = (
        "(cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()) & cutlass.Int32(1))"
        if cluster_m > 1
        else "cutlass.Int32(0)"
    )
    tile_local_base = (
        f"{grouped.cta_tile_idx_m} * cutlass.Int32({source_m_tile}) + "
        f"{cta_rank_expr} * cutlass.Int32({cta_rows})"
    )
    return tile_local_base, f"{grouped.global_m_start} + ({tile_local_base})"


def emit_grouped_cpasync_producer_role(
    *,
    df: DeviceFunction,
    plan: GroupedAProducerPlan,
    grouped: CuteTcgen05GroupedPlan,
    source_name: str,
    index_name: str,
    keep_name: str,
    smem_ptr_name: str,
    ab_pipeline_name: str,
    warp_idx_var: str,
    lane_idx_var: str,
    ab_stage_count: int,
    source_m_tile: int,
    bk: int,
    cluster_m: int,
    num_a_warps: int,
    warp_begin: int,
    mailbox_stage_count: int | None = None,
    decoupled: bool = False,
    pre_rows_vars: tuple[str, str] | None = None,
) -> tuple[list[ast.AST], list[ast.AST], list[ast.stmt]]:
    """Emit hoisted pipeline states, per-tile role-local statements, and
    post-loop tail drain for grouped worklist ``cp.async.cg`` producer warps."""
    register_grouped_a_producer_runtime_import(df)
    issue_state = df.new_var("tcgen05_gprod_issue_state")
    commit_state = df.new_var("tcgen05_gprod_commit_state")
    pending_var = df.new_var("tcgen05_gprod_pending")
    cta_rows = source_m_tile // cluster_m
    is_two_cta = cluster_m > 1
    k_tiles = plan.k_size // bk
    cp_lag = 2 if ab_stage_count >= 4 else 0
    if mailbox_stage_count is not None:
        # With a scheduler mailbox of depth M, the producer can advance at most
        # M tiles ahead of MMA/epilogue before waiting on the next mailbox slot;
        # tile t's k_tiles stages are all signalled before that wait iff
        # cp_lag <= k_tiles * M.
        cp_lag = min(cp_lag, k_tiles * mailbox_stage_count)
    hoisted: list[ast.AST] = [
        statement_from_string(
            f"{issue_state} = cutlass.pipeline.make_pipeline_state("
            f"cutlass.pipeline.PipelineUserType.Producer, {ab_stage_count})"
        ),
        statement_from_string(
            f"{commit_state} = cutlass.pipeline.make_pipeline_state("
            f"cutlass.pipeline.PipelineUserType.Producer, {ab_stage_count})"
        ),
        statement_from_string(f"{pending_var} = cutlass.Int32(0)"),
    ]
    if pre_rows_vars is not None:
        raddr_var, nbytes_var = pre_rows_vars
        per_tile_stmt = statement_from_string(
            f"{issue_state}, {commit_state}, {pending_var} = "
            f"{GROUPED_A_PRODUCER_RUNTIME}.cpasync_gather_tile_prestaged("
            f"{smem_ptr_name}, {raddr_var}, {nbytes_var}, "
            f"{ab_pipeline_name}, {issue_state}, {commit_state}, {pending_var}, "
            f"{warp_idx_var}, {lane_idx_var}, "
            f"{k_tiles}, {cta_rows}, {bk}, "
            f"{num_a_warps}, {warp_begin}, {cp_lag}, {is_two_cta!s}, "
            f"{decoupled!s})"
        )
    else:
        tile_local_base, tile_row_base = _cta_tile_row_exprs(
            grouped, source_m_tile=source_m_tile, cluster_m=cluster_m
        )
        per_tile_stmt = statement_from_string(
            f"{issue_state}, {commit_state}, {pending_var} = "
            f"{GROUPED_A_PRODUCER_RUNTIME}.cpasync_gather_tile("
            f"{source_name}, {index_name}, {keep_name}, {smem_ptr_name}, "
            f"{ab_pipeline_name}, {issue_state}, {commit_state}, {pending_var}, "
            f"{warp_idx_var}, {lane_idx_var}, "
            f"{tile_row_base}, {tile_local_base}, {grouped.problem_m}, "
            f"cutlass.Int32({plan.x_rows}), {k_tiles}, {cta_rows}, {bk}, "
            f"{num_a_warps}, {warp_begin}, {cp_lag}, {is_two_cta!s}, "
            f"{plan.index_div}, {plan.has_keep!s}, {plan.keep_bound or 0}, "
            f"{decoupled!s})"
        )
    if decoupled:
        tail_stmt = statement_from_string(
            f"{GROUPED_A_PRODUCER_RUNTIME}.cpasync_drain_tail_decoupled("
            f"{ab_pipeline_name}, {commit_state}, {issue_state}, "
            f"{pending_var}, {lane_idx_var})"
        )
    else:
        tail_stmt = statement_from_string(
            f"{GROUPED_A_PRODUCER_RUNTIME}.cpasync_drain_tail("
            f"{ab_pipeline_name}, {commit_state}, {pending_var}, "
            f"{lane_idx_var}, {is_two_cta!s})"
        )
    return hoisted, [per_tile_stmt], [tail_stmt]


def emit_grouped_gather4_hoisted_desc(
    *,
    df: DeviceFunction,
    tma_atom_name: str,
    ab_pipeline_mbars_name: str,
) -> tuple[str, ast.AST]:
    register_grouped_a_producer_runtime_import(df)
    desc_var = df.new_var("tcgen05_gather4_desc")
    stmt = statement_from_string(
        f"{desc_var} = {GROUPED_A_PRODUCER_RUNTIME}.gather4_desc_addr("
        f"{tma_atom_name}, {ab_pipeline_mbars_name})"
    )
    return desc_var, stmt


def emit_grouped_gather4_tile_preload(
    *,
    df: DeviceFunction,
    plan: GroupedAProducerPlan,
    grouped: CuteTcgen05GroupedPlan,
    index_name: str,
    keep_name: str,
    lane_idx_var: str,
    source_m_tile: int,
    cluster_m: int,
) -> tuple[tuple[str, str, str, str, str], ast.AST]:
    register_grouped_a_producer_runtime_import(df)
    r0 = df.new_var("tcgen05_g4_r0")
    r1 = df.new_var("tcgen05_g4_r1")
    r2 = df.new_var("tcgen05_g4_r2")
    r3 = df.new_var("tcgen05_g4_r3")
    vg = df.new_var("tcgen05_g4_vg")
    cta_rows = source_m_tile // cluster_m
    tile_local_base, tile_row_base = _cta_tile_row_exprs(
        grouped, source_m_tile=source_m_tile, cluster_m=cluster_m
    )
    stmt = statement_from_string(
        f"{r0}, {r1}, {r2}, {r3}, {vg} = {GROUPED_A_PRODUCER_RUNTIME}.gather4_load_tile_rows("
        f"{index_name}, {keep_name}, {lane_idx_var}, "
        f"{tile_row_base}, {tile_local_base}, {grouped.problem_m}, "
        f"cutlass.Int32({plan.x_rows}), {cta_rows}, "
        f"{plan.index_div}, {plan.has_keep!s}, {plan.keep_bound or 0})"
    )
    return (r0, r1, r2, r3, vg), stmt


def render_grouped_gather4_k_copy_src(
    *,
    smem_ptr_name: str,
    desc_var: str,
    mbar_ptr_expr: str,
    lane_idx_var: str,
    stage_index_expr: str,
    k_tile_expr: str,
    row_vars: tuple[str, str, str, str, str],
    cta_rows: int,
    bk: int,
) -> str:
    r0, r1, r2, r3, vg = row_vars
    return (
        f"    {GROUPED_A_PRODUCER_RUNTIME}.gather4_issue_k_stage("
        f"{smem_ptr_name}, {desc_var}, {mbar_ptr_expr}, {lane_idx_var}, "
        f"{stage_index_expr}, {k_tile_expr}, {r0}, {r1}, {r2}, {r3}, {vg}, "
        f"{cta_rows}, {bk})\n"
    )


def grouped_a_producer_kind_supported(
    kind: object,
    *,
    orientation: Tcgen05Orientation,
    source_m_tile: int,
    cluster_m: int,
    bk: int,
    num_a_warps: int,
    has_prologue: bool = False,
) -> bool:
    """Validate producer kind against the worklist's physical tile shape."""
    if has_prologue:
        if kind != TCGEN05_GROUPED_A_PRODUCER_LDST:
            return False
    elif kind not in (
        TCGEN05_GROUPED_A_PRODUCER_CPASYNC,
        TCGEN05_GROUPED_A_PRODUCER_GATHER4,
    ):
        return False
    if bk % 64 != 0 or source_m_tile % cluster_m != 0:
        return False
    cta_rows = source_m_tile // cluster_m
    if cta_rows <= 0 or cta_rows % 8 != 0 or cta_rows > 128:
        return False
    if kind in (TCGEN05_GROUPED_A_PRODUCER_CPASYNC, TCGEN05_GROUPED_A_PRODUCER_LDST):
        return num_a_warps in (4, 8, 16)
    # ``gather4`` is validated for 1-CTA N,M worklists (``gather4_operand='b'``).
    return (
        orientation is Tcgen05Orientation.NM
        and cluster_m == 1
        and num_a_warps == 0
        and cta_rows % 4 == 0
        and (cta_rows // 4) <= 32
    )


def prologue_vector_align_bytes(dtype: torch.dtype, *, slice_count: int) -> int:
    if slice_count == 2:
        return min(16, 16 * dtype.itemsize)
    if slice_count == 1:
        return min(16, 8 * dtype.itemsize)
    return dtype.itemsize


def _prologue_base_aligned(
    env: CompileEnvironment, tensor: torch.Tensor, req_align: int
) -> bool:
    return (
        tensor_proven_base_alignment(
            env, tensor, (req_align,), input_aligned=base_aligned_for_seed
        )
        == req_align
    )


def _is_2d_or_3d_slice_load(
    node: Node,
) -> tuple[torch.Tensor, Node, int | None, int] | None:
    if (
        node.op != "call_function"
        or node.target is not memory_ops.load
        or len(node.args) < 2
        or not isinstance(node.args[0], Node)
        or not isinstance(node.args[1], (list, tuple))
    ):
        return None
    node_val = node.meta.get("val")
    if not isinstance(node_val, torch.Tensor) or node_val.ndim != 2:
        return None
    src_arg = node.args[0]
    src_val = src_arg.meta.get("val")
    if (
        not isinstance(src_val, torch.Tensor)
        or src_val.dtype not in _PROLOGUE_LOAD_DTYPES
    ):
        return None
    indices = node.args[1]
    if len(indices) == 2 and src_val.ndim == 2:
        req_align = prologue_vector_align_bytes(src_val.dtype, slice_count=1)
        if (
            not isinstance(src_val.shape[0], int)
            or not isinstance(src_val.shape[1], int)
            or src_val.stride(1) != 1
            or (src_val.stride(0) * src_val.dtype.itemsize) % req_align != 0
            or src_val.shape[1] % 8 != 0
        ):
            return None
        return src_val, src_arg, None, 1
    if len(indices) == 3 and src_val.ndim == 3:
        slice_idx = _resolve_int_literal(indices[2])
        if (
            slice_idx is None
            or not all(isinstance(d, int) for d in src_val.shape)
            or src_val.shape[2] < 2
            or not (0 <= slice_idx < src_val.shape[2])
            or src_val.stride(2) != 1
            or src_val.stride(1) != src_val.shape[2]
            or src_val.shape[1] % 8 != 0
        ):
            return None
        slice_count = int(src_val.shape[2])
        req_align = prologue_vector_align_bytes(src_val.dtype, slice_count=slice_count)
        if (src_val.stride(0) * src_val.dtype.itemsize) % req_align != 0:
            return None
        return src_val, src_arg, slice_idx, slice_count
    return None


def find_grouped_a_prologue_primary_load(
    root: Node,
) -> tuple[Node, torch.Tensor, torch.Tensor, torch.dtype] | None:
    """Fast structural probe for ``_trace_to_mma_operand``: locate the primary
    2-D or 3-D-slice LHS load underneath a pointwise DAG producing a 2-D
    BF16/FP16 operand tile."""
    out_val = root.meta.get("val")
    if (
        not isinstance(out_val, torch.Tensor)
        or out_val.ndim != 2
        or out_val.dtype not in _MMA_16BIT_DTYPES
        or not isinstance(root.meta.get("lowering"), PointwiseLowering)
    ):
        return None
    stack: list[Node] = [root]
    visited: set[Node] = set()
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        matched = _is_2d_or_3d_slice_load(cur)
        if matched is not None:
            src_fake, _, _, _ = matched
            rows, cols = src_fake.shape[0], src_fake.shape[1]
            logical_fake = torch.empty_strided(
                (rows, cols), (cols, 1), dtype=out_val.dtype, device=src_fake.device
            )
            return cur, src_fake, logical_fake, out_val.dtype
        lowering = cur.meta.get("lowering")
        if isinstance(lowering, PointwiseLowering):
            stack.extend(
                inp for inp in lowering.input_nodes(cur) if isinstance(inp, Node)
            )
        elif (
            cur.op == "call_function"
            and cur.target is view_ops.subscript
            and cur.args
            and isinstance(cur.args[0], Node)
        ):
            stack.append(cur.args[0])
    return None


def _match_row_aux_load(
    node: Node,
    *,
    cg: GenerateAST,
    row_index: Node,
    valid_m: Node,
    slots: int,
    trace_outer: Callable[[GenerateAST, Node], Node],
) -> GroupedPrologueRowAux | None:
    outer = trace_outer(cg, node)
    if (
        outer.op != "call_function"
        or outer.target is not memory_ops.load
        or len(outer.args) < 2
        or not isinstance(outer.args[0], Node)
        or not isinstance(outer.args[1], (list, tuple))
        or len(outer.args[1]) != 1
        or not isinstance(outer.args[1][0], Node)
    ):
        return None
    tensor = outer.args[0].meta.get("val")
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.ndim != 1
        or not isinstance(tensor.shape[0], int)
        or int(tensor.shape[0]) != slots
        or tensor.dtype not in _PROLOGUE_LOAD_DTYPES
        or trace_outer(cg, outer.args[1][0]) is not row_index
    ):
        return None
    if len(outer.args) > 2 and outer.args[2] is not None:
        if (
            not isinstance(outer.args[2], Node)
            or trace_outer(cg, outer.args[2]) is not valid_m
        ):
            return None
    return GroupedPrologueRowAux(
        node=outer, tensor=tensor, tensor_arg_node=outer.args[0]
    )


def _match_group_k_aux_load(
    node: Node,
    *,
    cg: GenerateAST,
    group_index: Node,
    group_count: int | None,
    k_block_id: int,
    k_size: int,
    trace_outer: Callable[[GenerateAST, Node], Node],
    exact_block_id_fn: Callable[[object], int | None],
) -> GroupedPrologueGroupKAux | None:
    env = CompileEnvironment.current()
    if (
        node.op != "call_function"
        or node.target is not memory_ops.load
        or len(node.args) < 2
        or not isinstance(node.args[0], Node)
        or not isinstance(node.args[1], (list, tuple))
        or (len(node.args) > 2 and node.args[2] is not None)
    ):
        return None
    src_arg = node.args[0]
    tensor = src_arg.meta.get("val")
    indices = node.args[1]
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.dtype not in _PROLOGUE_LOAD_DTYPES
        or len(indices) not in (2, 3)
        or tensor.ndim != len(indices)
        or group_count is None
        or not isinstance(tensor.shape[0], int)
        or tensor.shape[0] < group_count
        or not isinstance(indices[0], Node)
        or trace_outer(cg, indices[0]) is not group_index
    ):
        return None
    idx_k = exact_block_id_fn(indices[1])
    if (
        idx_k is None
        or env.canonical_block_id(idx_k) != env.canonical_block_id(k_block_id)
        or not isinstance(tensor.shape[1], int)
        or tensor.shape[1] != k_size
    ):
        return None
    if len(indices) == 2:
        req_align = prologue_vector_align_bytes(tensor.dtype, slice_count=1)
        if (
            tensor.stride(1) != 1
            or (tensor.stride(0) * tensor.dtype.itemsize) % req_align != 0
            or not _prologue_base_aligned(env, tensor, req_align)
        ):
            return None
        return GroupedPrologueGroupKAux(
            node=node,
            tensor=tensor,
            tensor_arg_node=src_arg,
            slice_index=None,
            slice_count=1,
        )
    slice_idx = _resolve_int_literal(indices[2])
    if (
        slice_idx is None
        or not isinstance(tensor.shape[2], int)
        or not (0 <= slice_idx < tensor.shape[2])
        or tensor.stride(2) != 1
        or tensor.stride(1) != tensor.shape[2]
    ):
        return None
    slice_count = int(tensor.shape[2])
    req_align = prologue_vector_align_bytes(tensor.dtype, slice_count=slice_count)
    if (
        tensor.stride(0) * tensor.dtype.itemsize
    ) % req_align != 0 or not _prologue_base_aligned(env, tensor, req_align):
        return None
    return GroupedPrologueGroupKAux(
        node=node,
        tensor=tensor,
        tensor_arg_node=src_arg,
        slice_index=slice_idx,
        slice_count=slice_count,
    )


def analyze_grouped_pointwise_a_prologue(
    cg: GenerateAST,
    prologue_root: Node,
    *,
    primary_load: Node,
    group_index: Node,
    group_count: int | None = None,
    m_block_id: int,
    k_block_id: int,
    trace_outer: Callable[[GenerateAST, Node], Node],
    is_tile_index_fn: Callable[[GenerateAST, Node, int], bool],
    broadcast_mask_base_fn: Callable[[Node, int], Node | None],
    exact_block_id_fn: Callable[[object], int | None],
) -> GroupedAProducerPlan | None:
    """Analyze a pointwise DAG producing operand A of a grouped tcgen05
    worklist and lower it directly via ``lower_fx_dag_to_tensorssa``."""
    env = CompileEnvironment.current()
    if not env.settings.static_shapes:
        return None
    root_val = prologue_root.meta.get("val")
    if (
        not isinstance(root_val, torch.Tensor)
        or root_val.ndim != 2
        or root_val.dtype not in _MMA_16BIT_DTYPES
    ):
        return None

    leaves_2d_by_node: dict[Node, GroupedPrologue2DLeaf] = {}
    owned_nodes: set[Node] = set()
    owned_loads: set[Node] = set()
    row_aux_by_node: dict[Node, GroupedPrologueRowAux] = {}
    group_k_aux_by_node: dict[Node, GroupedPrologueGroupKAux] = {}

    def _collect_2d_loads(cur: Node, seen: set[Node]) -> None:
        if cur in seen:
            return
        seen.add(cur)
        matched = _is_2d_or_3d_slice_load(cur)
        if matched is not None:
            src_fake, src_arg, s_idx, s_cnt = matched
            leaves_2d_by_node[cur] = GroupedPrologue2DLeaf(
                node=cur,
                tensor=src_fake,
                tensor_arg_node=src_arg,
                slice_index=s_idx,
                slice_count=s_cnt,
            )
            return
        lowering = cur.meta.get("lowering")
        if isinstance(lowering, PointwiseLowering):
            for inp in lowering.input_nodes(cur):
                if isinstance(inp, Node):
                    _collect_2d_loads(inp, seen)
        elif (
            cur.op == "call_function"
            and cur.target is view_ops.subscript
            and cur.args
            and isinstance(cur.args[0], Node)
        ):
            _collect_2d_loads(cur.args[0], seen)

    _collect_2d_loads(prologue_root, set())
    if not leaves_2d_by_node or primary_load not in leaves_2d_by_node:
        return None

    ordered_leaves_2d = (
        leaves_2d_by_node[primary_load],
        *(v for k, v in leaves_2d_by_node.items() if k is not primary_load),
    )
    primary_leaf = ordered_leaves_2d[0]
    k_size = int(primary_leaf.tensor.shape[1])
    x_rows = int(primary_leaf.tensor.shape[0])
    prim_indices = primary_leaf.node.args[1]
    assert isinstance(prim_indices, (list, tuple))
    prim_row_arg, prim_k_arg = prim_indices[0], prim_indices[1]
    if not isinstance(prim_row_arg, Node):
        return None
    prim_k_bid = exact_block_id_fn(prim_k_arg)
    if prim_k_bid is None or env.canonical_block_id(
        prim_k_bid
    ) != env.canonical_block_id(k_block_id):
        return None
    prim_mask_arg = (
        primary_leaf.node.args[2] if len(primary_leaf.node.args) > 2 else None
    )
    if not isinstance(prim_mask_arg, Node):
        return None
    prim_mask_base = broadcast_mask_base_fn(prim_mask_arg, 1)
    if prim_mask_base is None:
        return None
    prim_mask_outer = trace_outer(cg, prim_mask_base)
    prim_row_outer = trace_outer(cg, prim_row_arg)

    for leaf in ordered_leaves_2d:
        req_align = (
            16
            if leaf is primary_leaf
            else prologue_vector_align_bytes(
                leaf.tensor.dtype, slice_count=leaf.slice_count
            )
        )
        if (
            (leaf.tensor.stride(0) * leaf.tensor.dtype.itemsize) % req_align != 0
            or not _prologue_base_aligned(env, leaf.tensor, req_align)
            or int(leaf.tensor.shape[0]) != x_rows
            or int(leaf.tensor.shape[1]) != k_size
        ):
            return None
        l_idx = leaf.node.args[1]
        assert isinstance(l_idx, (list, tuple))
        lk_bid = exact_block_id_fn(l_idx[1])
        lm = leaf.node.args[2] if len(leaf.node.args) > 2 else None
        lm_base = broadcast_mask_base_fn(lm, 1) if isinstance(lm, Node) else None
        if (
            not isinstance(l_idx[0], Node)
            or trace_outer(cg, l_idx[0]) is not prim_row_outer
            or lk_bid is None
            or env.canonical_block_id(lk_bid) != env.canonical_block_id(k_block_id)
            or lm_base is None
            or trace_outer(cg, lm_base) is not prim_mask_outer
        ):
            return None
        assert isinstance(lm, Node)
        owned_loads.add(leaf.node)
        owned_nodes.update((leaf.node, lm))

    direct_match = _match_direct_row_expr(
        prim_row_arg,
        cg=cg,
        m_block_id=m_block_id,
        trace_outer=trace_outer,
        is_tile_index_fn=is_tile_index_fn,
    )
    index_tensor: torch.Tensor | None = None
    index_node: Node | None = None
    index_arg_node: Node | None = None
    index_div = 1
    if direct_match is not None:
        row_index, row_offset = direct_match
        v_match = _match_valid_lt_extent(
            prim_mask_base,
            cg=cg,
            m_block_id=m_block_id,
            trace_outer=trace_outer,
            is_tile_index_fn=is_tile_index_fn,
        )
        if v_match is None:
            return None
        valid_m, valid_extent = v_match
        slots = x_rows
        gathered = False
    else:
        sc = _match_gathered_row_scaffold(
            cg,
            prim_row_arg=prim_row_arg,
            prim_mask_base=prim_mask_base,
            m_block_id=m_block_id,
            trace_outer=trace_outer,
            is_tile_index_fn=is_tile_index_fn,
        )
        if sc is None or sc.keep_node is not None:
            # Keep-masked rows are live output rows whose masked leaf loads return 0
            # before the pointwise DAG runs (where f(0) may be non-zero).
            return None
        index_tensor = sc.index_tensor
        index_node = sc.index_node
        index_arg_node = sc.index_arg_node
        index_div = sc.index_div
        slots = sc.slots
        row_index = sc.row_index
        row_offset = sc.row_offset
        valid_m = sc.valid_m
        valid_extent = sc.valid_extent
        gathered = True
        owned_loads |= sc.owned_loads
        owned_nodes |= sc.owned_nodes

    # Discover aux loads, trace inner-loop placeholders to outer leaves, and
    # verify broadcast domains before delegating DAG lowering to
    # ``pointwise_epilogue.lower_fx_dag_to_tensorssa``.
    domains: dict[Node, str] = {}
    node_aliases: dict[Node, Node] = {}
    visiting: set[Node] = set()

    def _classify(node: Node) -> str | None:
        if node in domains:
            return domains[node]
        if node in visiting:
            return None
        visiting.add(node)
        try:
            if node in leaves_2d_by_node:
                domains[node] = "2d"
                return "2d"
            gk_aux = _match_group_k_aux_load(
                node,
                cg=cg,
                group_index=group_index,
                group_count=group_count,
                k_block_id=k_block_id,
                k_size=k_size,
                trace_outer=trace_outer,
                exact_block_id_fn=exact_block_id_fn,
            )
            if gk_aux is not None:
                group_k_aux_by_node[node] = gk_aux
                owned_loads.add(node)
                owned_nodes.add(node)
                domains[node] = "k_1d"
                return "k_1d"
            r_aux = _match_row_aux_load(
                node,
                cg=cg,
                row_index=row_index,
                valid_m=valid_m,
                slots=slots,
                trace_outer=trace_outer,
            )
            if r_aux is not None:
                row_aux_by_node[r_aux.node] = r_aux
                owned_loads.add(r_aux.node)
                owned_nodes.update((r_aux.node, node))
                if node is not r_aux.node:
                    node_aliases[node] = r_aux.node
                domains[node] = "row_1d"
                domains[r_aux.node] = "row_1d"
                return "row_1d"
            outer = trace_outer(cg, node)
            if outer is not node:
                owned_nodes.add(node)
                d = _classify(outer)
                if d is None:
                    return None
                node_aliases[node] = node_aliases.get(outer, outer)
                domains[node] = d
                return d
            if (
                node.op == "call_function"
                and node.target is view_ops.subscript
                and len(node.args) == 2
                and isinstance(node.args[0], Node)
                and isinstance(node.args[1], (list, tuple))
                and len(node.args[1]) == 2
            ):
                base_node, sub = node.args[0], node.args[1]
                bd = _classify(base_node)
                if bd is None:
                    return None
                if (sub[0] == slice(None) and sub[1] is None and bd == "row_1d") or (
                    sub[0] is None and sub[1] == slice(None) and bd == "k_1d"
                ):
                    owned_nodes.add(node)
                    domains[node] = "2d"
                    return "2d"
                return None
            if (
                node.op == "call_function"
                and node.target is torch.ops.aten.scalar_tensor.default
            ):
                owned_nodes.add(node)
                domains[node] = "scalar"
                return "scalar"
            lowering = node.meta.get("lowering")
            if not isinstance(lowering, PointwiseLowering):
                return None
            child_doms: list[str] = []
            for inp in lowering.input_nodes(node):
                if not isinstance(inp, Node):
                    return None
                d = _classify(inp)
                if d is None:
                    return None
                child_doms.append(d)
            non_scalar = {d for d in child_doms if d != "scalar"}
            if "row_1d" in non_scalar and non_scalar != {"row_1d"}:
                return None
            out_dom = (
                "2d"
                if "2d" in non_scalar
                else (next(iter(non_scalar)) if non_scalar else "scalar")
            )
            owned_nodes.add(node)
            domains[node] = out_dom
            return out_dom
        finally:
            visiting.discard(node)

    if _classify(prologue_root) != "2d":
        return None

    # Build leaf specs for TensorSSA lowering (leaves_2d + group_k_aux are vectors;
    # row_aux are per-row scalars).
    leaf_specs: dict[Node, PointwiseInputSpec] = {}
    op_idx = 0
    for leaf in ordered_leaves_2d:
        if not is_tensorssa_dtype(leaf.tensor.dtype):
            return None
        leaf_specs[leaf.node] = PointwiseInputSpec(
            name=leaf.node.name,
            fx_dtype=leaf.tensor.dtype,
            actual_dtype=leaf.tensor.dtype,
            is_tensor=True,
            operand_index=op_idx,
        )
        op_idx += 1
    for aux in group_k_aux_by_node.values():
        if not is_tensorssa_dtype(aux.tensor.dtype):
            return None
        leaf_specs[aux.node] = PointwiseInputSpec(
            name=aux.node.name,
            fx_dtype=aux.tensor.dtype,
            actual_dtype=aux.tensor.dtype,
            is_tensor=True,
            operand_index=op_idx,
        )
        op_idx += 1
    for aux in row_aux_by_node.values():
        if not is_tensorssa_dtype(aux.tensor.dtype):
            return None
        leaf_specs[aux.node] = PointwiseInputSpec(
            name=aux.node.name,
            fx_dtype=aux.tensor.dtype,
            actual_dtype=aux.tensor.dtype,
            is_tensor=False,
            operand_index=op_idx,
        )
        op_idx += 1

    dag = lower_fx_dag_to_tensorssa(
        [prologue_root], leaf_specs, node_aliases=node_aliases
    )
    if dag is None or not dag.steps or not dag.output_specs[prologue_root].is_tensor:
        return None

    # Attempt scalar elementwise lowering via the same ``lower_fx_dag_to_tensorssa``
    # for deep or interleaved-pair prologues (avoids deinterleave PRMT/IMAD and
    # lets ptxas emit FHADD.BF16 / 8-way MUFU ILP inside 24-warp register budgets).
    has_interleaved_pair = any(
        leaf.slice_count == 2 for leaf in ordered_leaves_2d
    ) or any(aux.slice_count == 2 for aux in group_k_aux_by_node.values())
    scalar_dag: LoweredFxDag | None = None
    if has_interleaved_pair or len(dag.steps) >= 8:
        scalar_leaf_specs = {
            leaf_node: PointwiseInputSpec(
                name=sp.name,
                fx_dtype=sp.fx_dtype,
                actual_dtype=sp.actual_dtype,
                is_tensor=False,
                operand_index=sp.operand_index,
            )
            for leaf_node, sp in leaf_specs.items()
        }
        cand_scalar = lower_fx_dag_to_tensorssa(
            [prologue_root],
            scalar_leaf_specs,
            node_aliases=node_aliases,
            keep_root_output_dtype=True,
        )
        if (
            cand_scalar is not None
            and cand_scalar.steps
            and not cand_scalar.output_specs[prologue_root].is_tensor
            and all(
                s.program is None or not s.program.uses_tensor_only_ops
                for s in cand_scalar.steps
            )
        ):
            scalar_dag = cand_scalar

    prologue = GroupedPointwiseAPrologue(
        root_node=prologue_root,
        output_dtype=root_val.dtype,
        leaves_2d=ordered_leaves_2d,
        row_aux=tuple(row_aux_by_node.values()),
        group_k_aux=tuple(group_k_aux_by_node.values()),
        dag=dag,
        owned_loads=frozenset(owned_loads),
        owned_nodes=frozenset(owned_nodes),
        scalar_dag=scalar_dag,
    )
    return GroupedAProducerPlan(
        source_tensor=primary_leaf.tensor,
        source_node=primary_leaf.node,
        source_arg_node=primary_leaf.tensor_arg_node,
        index_tensor=index_tensor,
        index_node=index_node,
        index_arg_node=index_arg_node,
        index_div=index_div,
        keep_tensor=None,
        keep_node=None,
        keep_arg_node=None,
        keep_bound=None,
        slots=slots,
        x_rows=x_rows,
        k_size=k_size,
        row_index=row_index,
        row_offset=row_offset,
        valid_m=valid_m,
        valid_extent=valid_extent,
        owned_loads=frozenset(owned_loads),
        owned_nodes=frozenset(owned_nodes),
        gathered=gathered,
        prologue=prologue,
    )


def emit_grouped_ldst_producer_role(
    *,
    df: DeviceFunction,
    plan: GroupedAProducerPlan,
    grouped: CuteTcgen05GroupedPlan,
    index_name: str,
    keep_name: str,
    leaf_2d_names: dict[Node, str],
    row_aux_names: dict[Node, str],
    group_k_aux_names: dict[Node, str],
    smem_ptr_name: str,
    ab_pipeline_name: str,
    warp_idx_var: str,
    lane_idx_var: str,
    ab_stage_count: int,
    source_m_tile: int,
    bk: int,
    cluster_m: int,
    num_a_warps: int,
    warp_begin: int,
    coop_n: int = 1,
    a_empty_mbar: str = "",
    a_coop_rx_mbar: str = "",
) -> tuple[list[ast.AST], list[ast.AST]]:
    """Emit hoisted pipeline state and per-tile inline ``ld.global -> emit_fx_dag
    -> st.shared.v4`` producer role for warps ``warp_begin .. warp_begin +
    num_a_warps - 1``."""
    assert plan.prologue is not None and coop_n in (1, 2)
    prologue = plan.prologue
    register_grouped_a_producer_runtime_import(df)
    flash_rt_alias = _ensure_flash_runtime_import(df) if coop_n == 2 else ""

    cta_rows = source_m_tile // cluster_m
    assert coop_n == 1 or (cta_rows % 2 == 0 and bk == 64)
    work_rows = cta_rows // coop_n
    k_tiles = plan.k_size // bk
    is_two_cta = cluster_m == 2
    R = 4 * num_a_warps
    J = (work_rows + R - 1) // R
    CH = bk // 64
    chunk_bytes = cta_rows * 128
    stage_bytes = CH * chunk_bytes
    slice_bytes = work_rows * 128

    def v(tag: str) -> str:
        return df.new_var(f"tcgen05_gldst_{tag}")

    stage_state = v("stage_state")
    hoisted: list[ast.AST] = [
        statement_from_string(
            f"{stage_state} = cutlass.pipeline.make_pipeline_state("
            f"cutlass.pipeline.PipelineUserType.Producer, {ab_stage_count})"
        )
    ]
    tile_local_base, tile_row_base = _cta_tile_row_exprs(
        grouped, source_m_tile=source_m_tile, cluster_m=cluster_m
    )

    t_var, q_var, r0_local_var, r0_var = v("t"), v("q"), v("r0_local"), v("r0")
    swz_var, s_base, src_rows, row_ok, slot_ok = (
        v("swz"),
        v("s_base"),
        v("src_rows"),
        v("row_ok"),
        v("slot_ok"),
    )
    coop_rank, coop_cj, coop_peer = v("rank"), v("cj"), v("peer")
    lines: list[str] = [
        f"{t_var} = ({warp_idx_var} - cutlass.Int32({warp_begin})) * cutlass.Int32(32) + {lane_idx_var}",
        f"{q_var} = {t_var} % cutlass.Int32(8)",
        f"{r0_local_var} = {t_var} // cutlass.Int32(8)",
    ]
    if coop_n == 2:
        lines.extend(
            [
                f"{coop_rank} = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())",
                f"{coop_cj} = {coop_rank} // cutlass.Int32(2)",
                f"{coop_peer} = {coop_rank} + cutlass.Int32(2) - cutlass.Int32(4) * {coop_cj}",
                f"{r0_var} = {r0_local_var} + {coop_cj} * cutlass.Int32({work_rows})",
            ]
        )
    else:
        lines.append(f"{r0_var} = {r0_local_var}")
    lines.extend(
        [
            f"{swz_var} = ({q_var} ^ ({r0_var} & cutlass.Int32(7))) * cutlass.Int32(16)",
            f"{s_base} = {smem_ptr_name}.toint()",
            f"{src_rows} = cute.make_rmem_tensor(({J},), cutlass.Int32)",
            f"{row_ok} = cute.make_rmem_tensor(({J},), cutlass.Int32)",
            f"{slot_ok} = cute.make_rmem_tensor(({J},), cutlass.Int32)",
        ]
    )

    row_aux_rmem: dict[Node, str] = {}
    for aux in prologue.row_aux:
        rv = v("raux")
        row_aux_rmem[aux.node] = rv
        lines.append(
            f"{rv} = cute.make_rmem_tensor(({J},), {_CUTLASS_DTYPE_NAME[aux.tensor.dtype]})"
        )

    j_var, r_var, gslot_var, lrow_var = v("j"), v("r"), v("gslot"), v("lrow")
    lines.extend(
        [
            f"for {j_var} in cutlass.range_constexpr({J}):",
            f"    {r_var} = {r0_var} + cutlass.Int32({R}) * cutlass.Int32({j_var})",
            f"    {gslot_var} = ({tile_row_base}) + {r_var}",
            f"    {lrow_var} = ({tile_local_base}) + {r_var}",
        ]
    )
    if work_rows % R != 0:
        lines.append(
            f"    if {r0_local_var} + cutlass.Int32({R}) * cutlass.Int32({j_var}) < cutlass.Int32({work_rows}):"
        )
        ind = "        "
    else:
        ind = "    "
    if plan.gathered:
        rv_row, rv_ok = v("row_val"), v("ok")
        lines.extend(
            [
                (
                    f"{ind}{rv_row}, {rv_ok} = {GROUPED_A_PRODUCER_RUNTIME}.load_gathered_row("
                    f"{index_name}, {keep_name}, {gslot_var}, {lrow_var}, {grouped.problem_m}, "
                    f"cutlass.Int32({plan.x_rows}), {plan.index_div}, {plan.has_keep!s}, "
                    f"{plan.keep_bound or 0})"
                ),
                f"{ind}{src_rows}[{j_var}] = {rv_row}",
                f"{ind}{row_ok}[{j_var}] = cutlass.Int32(1) if {rv_ok} else cutlass.Int32(0)",
                f"{ind}{slot_ok}[{j_var}] = cutlass.Int32(1) if {lrow_var} < {grouped.problem_m} else cutlass.Int32(0)",
            ]
        )
    else:
        rv_ok = v("ok")
        lines.extend(
            [
                f"{ind}{rv_ok} = {lrow_var} < {grouped.problem_m} and {gslot_var} < cutlass.Int32({plan.x_rows})",
                f"{ind}{src_rows}[{j_var}] = {gslot_var} if {rv_ok} else cutlass.Int32(0)",
                f"{ind}{row_ok}[{j_var}] = cutlass.Int32(1) if {rv_ok} else cutlass.Int32(0)",
                f"{ind}{slot_ok}[{j_var}] = cutlass.Int32(1) if {lrow_var} < {grouped.problem_m} else cutlass.Int32(0)",
            ]
        )
    for aux in prologue.row_aux:
        aname = row_aux_names[aux.node]
        adt = _CUTLASS_DTYPE_NAME[aux.tensor.dtype]
        lines.append(
            f"{ind}{row_aux_rmem[aux.node]}[{j_var}] = {GROUPED_A_PRODUCER_RUNTIME}.ld_global_scalar("
            f"{aname}, {gslot_var}) if {lrow_var} < {grouped.problem_m} else {adt}(0)"
        )
    if work_rows % R != 0:
        lines.extend(
            [
                "    else:",
                f"        {src_rows}[{j_var}] = cutlass.Int32(0)",
                f"        {row_ok}[{j_var}] = cutlass.Int32(0)",
                f"        {slot_ok}[{j_var}] = cutlass.Int32(0)",
            ]
        )

    def _partition_pairs(
        items: Sequence[GroupedPrologue2DLeaf | GroupedPrologueGroupKAux],
    ) -> tuple[
        list[
            tuple[
                GroupedPrologue2DLeaf | GroupedPrologueGroupKAux,
                GroupedPrologue2DLeaf | GroupedPrologueGroupKAux,
            ]
        ],
        list[GroupedPrologue2DLeaf | GroupedPrologueGroupKAux],
    ]:
        paired: dict[
            tuple[Node, int],
            dict[int, list[GroupedPrologue2DLeaf | GroupedPrologueGroupKAux]],
        ] = {}
        singles: list[GroupedPrologue2DLeaf | GroupedPrologueGroupKAux] = []
        for it in items:
            sc = it.slice_count
            si = it.slice_index
            if sc == 2 and si in (0, 1):
                paired.setdefault((it.tensor_arg_node, 2), {}).setdefault(
                    si, []
                ).append(it)
            else:
                singles.append(it)
        pairs: list[
            tuple[
                GroupedPrologue2DLeaf | GroupedPrologueGroupKAux,
                GroupedPrologue2DLeaf | GroupedPrologueGroupKAux,
            ]
        ] = []
        for gmap in paired.values():
            s0 = gmap.get(0, [])
            s1 = gmap.get(1, [])
            n_pairs = min(len(s0), len(s1))
            for idx_p in range(n_pairs):
                pairs.append((s0[idx_p], s1[idx_p]))
            singles.extend(s0[n_pairs:])
            singles.extend(s1[n_pairs:])
        return pairs, singles

    coalesced_2d_pairs_raw, single_2d_raw = _partition_pairs(prologue.leaves_2d)
    coalesced_2d_pairs = cast(
        "list[tuple[GroupedPrologue2DLeaf, GroupedPrologue2DLeaf]]",
        coalesced_2d_pairs_raw,
    )
    single_2d = cast("list[GroupedPrologue2DLeaf]", single_2d_raw)
    coalesced_gk_pairs_raw, single_gk_raw = _partition_pairs(prologue.group_k_aux)
    coalesced_gk_pairs = cast(
        "list[tuple[GroupedPrologueGroupKAux, GroupedPrologueGroupKAux]]",
        coalesced_gk_pairs_raw,
    )
    single_gk = cast("list[GroupedPrologueGroupKAux]", single_gk_raw)

    base_ptrs: dict[Node, str] = {}
    row_strides: dict[Node, str] = {}
    row_addrs: dict[tuple[Node, int], str] = {}
    for leaf in prologue.leaves_2d:
        if leaf.tensor_arg_node not in base_ptrs:
            tname = leaf_2d_names[leaf.node]
            bp, rs = v("xbase"), v("xld")
            base_ptrs[leaf.tensor_arg_node] = bp
            row_strides[leaf.tensor_arg_node] = rs
            esz = leaf.tensor.dtype.itemsize
            lines.extend(
                [
                    f"{bp} = {tname}.iterator.toint()",
                    f"{rs} = cutlass.Int64({tname}.layout.stride[0]) * cutlass.Int64({esz})",
                ]
            )
        rkey = (leaf.tensor_arg_node, leaf.slice_count)
        if rkey not in row_addrs:
            ra = v("raddr")
            row_addrs[rkey] = ra
            q_bytes = 8 * leaf.slice_count * leaf.tensor.dtype.itemsize
            lines.extend(
                [
                    f"{ra} = cute.make_rmem_tensor(({J},), cutlass.Int64)",
                    f"for {j_var} in cutlass.range_constexpr({J}):",
                    (
                        f"    {ra}[{j_var}] = {base_ptrs[leaf.tensor_arg_node]} + "
                        f"cutlass.Int64({src_rows}[{j_var}]) * {row_strides[leaf.tensor_arg_node]} + "
                        f"cutlass.Int64({q_var}) * cutlass.Int64({q_bytes})"
                    ),
                ]
            )
    gk_base_ptrs: dict[tuple[Node, int], str] = {}
    for aux in prologue.group_k_aux:
        gkey = (aux.tensor_arg_node, aux.slice_count)
        if gkey not in gk_base_ptrs:
            tname = group_k_aux_names[aux.node]
            bp = v("gbase")
            gk_base_ptrs[gkey] = bp
            esz = aux.tensor.dtype.itemsize
            lines.append(
                f"{bp} = {tname}.iterator.toint() + cutlass.Int64({grouped.group_idx}) * "
                f"cutlass.Int64({tname}.layout.stride[0]) * cutlass.Int64({esz}) + "
                f"cutlass.Int64({q_var}) * cutlass.Int64({8 * aux.slice_count * esz})"
            )

    def _alloc_ping_pong(
        keys: list[object],
        shape: tuple[int, int],
        dtypes: list[torch.dtype],
        tag: str,
        *,
        zero_init: bool = False,
    ) -> tuple[dict[object, str], dict[object, str]]:
        ma: dict[object, str] = {}
        mb: dict[object, str] = {}
        for key, dt_t in zip(keys, dtypes, strict=True):
            dt = _CUTLASS_DTYPE_NAME[dt_t]
            ba, bb = v(f"{tag}_a"), v(f"{tag}_b")
            ma[key] = ba
            mb[key] = bb
            lines.extend(
                [
                    f"{ba} = cute.make_rmem_tensor(({shape[0]}, {shape[1]}), {dt})",
                    f"{bb} = cute.make_rmem_tensor(({shape[0]}, {shape[1]}), {dt})",
                ]
            )
            if zero_init:
                # Pre-zero 2-D leaf buffers once before the K-loop: because
                # row_ok[j] is K-invariant, any live slot with an out-of-range
                # token is never overwritten by _emit_load_step and reads 0
                # (evaluating f(0)) on every K-tile without adding an elif
                # fill branch that breaks ld.global.v4 predication inside K.
                lines.extend(
                    [
                        f"{ba}.fill({dt}(0))",
                        f"{bb}.fill({dt}(0))",
                    ]
                )
        return ma, mb

    pair_2d_a, pair_2d_b = _alloc_ping_pong(
        [(l0.node, l1.node) for l0, l1 in coalesced_2d_pairs],
        (16, CH * J),
        [l0.tensor.dtype for l0, _ in coalesced_2d_pairs],
        "pbuf",
        zero_init=True,
    )
    leaf_a, leaf_b = _alloc_ping_pong(
        [lf.node for lf in single_2d],
        (8, CH * J),
        [lf.tensor.dtype for lf in single_2d],
        "lbuf",
        zero_init=True,
    )
    pair_gk_a, pair_gk_b = _alloc_ping_pong(
        [(a0.node, a1.node) for a0, a1 in coalesced_gk_pairs],
        (16, CH),
        [a0.tensor.dtype for a0, _ in coalesced_gk_pairs],
        "gpbuf",
    )
    gk_a, gk_b = _alloc_ping_pong(
        [ax.node for ax in single_gk],
        (8, CH),
        [ax.tensor.dtype for ax in single_gk],
        "gbuf",
    )

    k_var, c_var, dst0_var, koff_var = v("ktile"), v("chunk"), v("dst0"), v("koff")
    slot_idx_expr = f"{c_var} * {J} + {j_var}"
    out_dt = _CUTLASS_DTYPE_NAME[prologue.output_dtype]

    def _emit_load_step(
        k_expr: str,
        p2d_rmem: dict[object, str],
        l_rmem: dict[object, str],
        pgk_rmem: dict[object, str],
        g_rmem: dict[object, str],
        base_ind: str,
    ) -> None:
        i1, i2, i3 = base_ind + "    ", base_ind + "        ", base_ind + "            "
        lines.extend(
            [
                f"{base_ind}for {c_var} in cutlass.range_constexpr({CH}):",
                (
                    f"{i1}{koff_var} = cutlass.Int64(({k_expr}) * cutlass.Int32({bk}) + "
                    f"cutlass.Int32({c_var} * 64))"
                ),
            ]
        )
        for a0, a1 in coalesced_gk_pairs:
            bp = gk_base_ptrs[(a0.tensor_arg_node, 2)]
            esz = a0.tensor.dtype.itemsize
            lines.append(
                f"{i1}{GROUPED_A_PRODUCER_RUNTIME}.ld_global_vec16_into("
                f"{bp} + {koff_var} * cutlass.Int64({2 * esz}), "
                f"{pgk_rmem[(a0.node, a1.node)]}[(None, {c_var})], "
                f"{_CUTLASS_DTYPE_NAME[a0.tensor.dtype]}, {esz * 8})"
            )
        for aux in single_gk:
            bp = gk_base_ptrs[(aux.tensor_arg_node, aux.slice_count)]
            esz = aux.tensor.dtype.itemsize
            dt = _CUTLASS_DTYPE_NAME[aux.tensor.dtype]
            if aux.slice_index is None:
                lines.append(
                    f"{i1}{GROUPED_A_PRODUCER_RUNTIME}.ld_global_vec8_into("
                    f"{bp} + {koff_var} * cutlass.Int64({esz}), "
                    f"{g_rmem[aux.node]}[(None, {c_var})], {dt}, {esz * 8})"
                )
            else:
                lines.append(
                    f"{i1}{GROUPED_A_PRODUCER_RUNTIME}.ld_global_vec8_strided_into("
                    f"{bp} + ({koff_var} * cutlass.Int64({aux.slice_count}) + "
                    f"cutlass.Int64({aux.slice_index})) * cutlass.Int64({esz}), "
                    f"{g_rmem[aux.node]}[(None, {c_var})], {aux.slice_count}, {dt})"
                )
        lines.append(f"{i1}for {j_var} in cutlass.range_constexpr({J}):")
        if work_rows % R != 0:
            lines.append(
                f"{i2}if {r0_local_var} + cutlass.Int32({R}) * cutlass.Int32({j_var}) < cutlass.Int32({work_rows}) "
                f"and {row_ok}[{j_var}] != cutlass.Int32(0):"
            )
        else:
            lines.append(f"{i2}if {row_ok}[{j_var}] != cutlass.Int32(0):")
        for l0, l1 in coalesced_2d_pairs:
            ra = row_addrs[(l0.tensor_arg_node, 2)]
            esz = l0.tensor.dtype.itemsize
            lines.append(
                f"{i3}{GROUPED_A_PRODUCER_RUNTIME}.ld_global_vec16_into("
                f"{ra}[{j_var}] + {koff_var} * cutlass.Int64({2 * esz}), "
                f"{p2d_rmem[(l0.node, l1.node)]}[(None, {slot_idx_expr})], "
                f"{_CUTLASS_DTYPE_NAME[l0.tensor.dtype]}, {esz * 8})"
            )
        for leaf in single_2d:
            ra = row_addrs[(leaf.tensor_arg_node, leaf.slice_count)]
            esz = leaf.tensor.dtype.itemsize
            dt = _CUTLASS_DTYPE_NAME[leaf.tensor.dtype]
            if leaf.slice_index is None:
                lines.append(
                    f"{i3}{GROUPED_A_PRODUCER_RUNTIME}.ld_global_vec8_into("
                    f"{ra}[{j_var}] + {koff_var} * cutlass.Int64({esz}), "
                    f"{l_rmem[leaf.node]}[(None, {slot_idx_expr})], {dt}, {esz * 8})"
                )
            else:
                lines.append(
                    f"{i3}{GROUPED_A_PRODUCER_RUNTIME}.ld_global_vec8_strided_into("
                    f"{ra}[{j_var}] + ({koff_var} * cutlass.Int64({leaf.slice_count}) + "
                    f"cutlass.Int64({leaf.slice_index})) * cutlass.Int64({esz}), "
                    f"{l_rmem[leaf.node]}[(None, {slot_idx_expr})], {leaf.slice_count}, {dt})"
                )

    def _emit_store_step(
        p2d_rmem: dict[object, str],
        l_rmem: dict[object, str],
        pgk_rmem: dict[object, str],
        g_rmem: dict[object, str],
        base_ind: str,
    ) -> None:
        i1, i2 = base_ind + "    ", base_ind + "        "
        use_scalar = prologue.scalar_dag is not None
        lines.extend(
            [
                (
                    f"{base_ind}cute.arch.mbarrier_wait({a_empty_mbar} + {stage_state}.index, {stage_state}.phase)"
                    if coop_n == 2
                    else f"{base_ind}{ab_pipeline_name}.sync_object_empty.wait({stage_state}.index, {stage_state}.phase)"
                ),
                (
                    f"{base_ind}{dst0_var} = {s_base} + {stage_state}.index * cutlass.Int32({stage_bytes}) + "
                    f"{r0_var} * cutlass.Int32(128) + {swz_var}"
                ),
                f"{base_ind}for {c_var} in cutlass.range_constexpr({CH}):",
            ]
        )
        chunk_value_vars: dict[Node, str] = {}
        if not use_scalar:
            for a0, a1 in coalesced_gk_pairs:
                v0, v1 = v("gk0"), v("gk1")
                chunk_value_vars[a0.node] = v0
                chunk_value_vars[a1.node] = v1
                lines.append(
                    f"{i1}{v0}, {v1} = {GROUPED_A_PRODUCER_RUNTIME}.deinterleave_vec16_to_ssa("
                    f"{pgk_rmem[(a0.node, a1.node)]}[(None, {c_var})], "
                    f"{_CUTLASS_DTYPE_NAME[a0.tensor.dtype]})"
                )
            for aux in single_gk:
                vn = v("gk")
                chunk_value_vars[aux.node] = vn
                lines.append(f"{i1}{vn} = {g_rmem[aux.node]}[(None, {c_var})].load()")
        lines.append(f"{i1}for {j_var} in cutlass.range_constexpr({J}):")
        if work_rows % R != 0:
            lines.append(
                f"{i2}if {r0_local_var} + cutlass.Int32({R}) * cutlass.Int32({j_var}) < cutlass.Int32({work_rows}):"
            )
            rind = i2 + "    "
        else:
            rind = i2
        dst_j = v("dst")
        bind = rind + "    "
        lines.extend(
            [
                (
                    f"{rind}{dst_j} = {dst0_var} + cutlass.Int32({c_var} * {chunk_bytes}) + "
                    f"cutlass.Int32({j_var} * {R} * 128)"
                ),
                f"{rind}if {slot_ok}[{j_var}] != cutlass.Int32(0):",
            ]
        )
        if use_scalar:
            assert prologue.scalar_dag is not None
            out_rmem, ei_var = v("out8"), v("ei")
            eind = bind + "    "
            lines.extend(
                [
                    f"{bind}{out_rmem} = cute.make_rmem_tensor((8,), {out_dt})",
                    f"{bind}for {ei_var} in cutlass.range_constexpr(8):",
                ]
            )
            leaf_vars: dict[Node, str] = {}
            for a0, a1 in coalesced_gk_pairs:
                v0, v1 = v("gk0"), v("gk1")
                leaf_vars[a0.node], leaf_vars[a1.node] = v0, v1
                gk_buf = pgk_rmem[(a0.node, a1.node)]
                lines.extend(
                    [
                        f"{eind}{v0} = {gk_buf}[(2 * {ei_var}, {c_var})]",
                        f"{eind}{v1} = {gk_buf}[(2 * {ei_var} + 1, {c_var})]",
                    ]
                )
            for aux in single_gk:
                vn = v("gk")
                leaf_vars[aux.node] = vn
                lines.append(f"{eind}{vn} = {g_rmem[aux.node]}[({ei_var}, {c_var})]")
            for aux in prologue.row_aux:
                sv = v("rval")
                leaf_vars[aux.node] = sv
                lines.append(f"{eind}{sv} = {row_aux_rmem[aux.node]}[{j_var}]")
            for l0, l1 in coalesced_2d_pairs:
                v0, v1 = v("in0"), v("in1")
                leaf_vars[l0.node], leaf_vars[l1.node] = v0, v1
                in_buf = p2d_rmem[(l0.node, l1.node)]
                lines.extend(
                    [
                        f"{eind}{v0} = {in_buf}[(2 * {ei_var}, {slot_idx_expr})]",
                        f"{eind}{v1} = {in_buf}[(2 * {ei_var} + 1, {slot_idx_expr})]",
                    ]
                )
            for leaf in single_2d:
                vn = v("in")
                leaf_vars[leaf.node] = vn
                lines.append(
                    f"{eind}{vn} = {l_rmem[leaf.node]}[({ei_var}, {slot_idx_expr})]"
                )
            root_vars = emit_fx_dag(
                prologue.scalar_dag,
                leaf_vars,
                df.new_var,
                lines,
                indent=eind,
                prefix="tcgen05_gpw",
            )
            out_var = root_vars[prologue.root_node]
            s_out_dt = prologue.scalar_dag.output_specs[prologue.root_node].actual_dtype
            out_store_expr = (
                out_var if s_out_dt == prologue.output_dtype else f"{out_dt}({out_var})"
            )
            lines.extend(
                [
                    f"{eind}{out_rmem}[{ei_var}] = {out_store_expr}",
                    f"{bind}{GROUPED_A_PRODUCER_RUNTIME}.st_shared_rmem_vec8_16b({dst_j}, {out_rmem}, {out_dt})",
                ]
            )
        else:
            leaf_vars = dict(chunk_value_vars)
            for aux in prologue.row_aux:
                sv = v("rval")
                leaf_vars[aux.node] = sv
                lines.append(f"{bind}{sv} = {row_aux_rmem[aux.node]}[{j_var}]")
            for l0, l1 in coalesced_2d_pairs:
                v0, v1 = v("in0"), v("in1")
                leaf_vars[l0.node], leaf_vars[l1.node] = v0, v1
                lines.append(
                    f"{bind}{v0}, {v1} = {GROUPED_A_PRODUCER_RUNTIME}.deinterleave_vec16_to_ssa("
                    f"{p2d_rmem[(l0.node, l1.node)]}[(None, {slot_idx_expr})], "
                    f"{_CUTLASS_DTYPE_NAME[l0.tensor.dtype]})"
                )
            for leaf in single_2d:
                vn = v("in")
                leaf_vars[leaf.node] = vn
                lines.append(
                    f"{bind}{vn} = {l_rmem[leaf.node]}[(None, {slot_idx_expr})].load()"
                )
            root_vars = emit_fx_dag(
                prologue.dag,
                leaf_vars,
                df.new_var,
                lines,
                indent=bind,
                prefix="tcgen05_gpw",
            )
            out_var = root_vars[prologue.root_node]
            lines.append(
                f"{bind}{GROUPED_A_PRODUCER_RUNTIME}.st_shared_vec8_16b({dst_j}, {out_var}, {out_dt})"
            )
        lines.extend(
            [
                f"{rind}else:",
                f"{bind}{GROUPED_A_PRODUCER_RUNTIME}.st_shared_zero_16b({dst_j})",
                f'{base_ind}cute.arch.fence_proxy("async.shared", space="cta")',
            ]
        )
        if coop_n == 2:
            src_ptr_v = v("coop_src")
            lines.extend(
                [
                    (
                        f"{base_ind}cutlass.pipeline.NamedBarrier("
                        f"barrier_id={TCGEN05_GROUPED_COOP_BARRIER_ID}, "
                        f"num_threads={32 * num_a_warps}).arrive_and_wait()"
                    ),
                    f"{base_ind}if {t_var} == cutlass.Int32(0):",
                    (
                        f"{i1}{src_ptr_v} = cute.make_ptr({out_dt}, "
                        f"{s_base} + {stage_state}.index * cutlass.Int32({stage_bytes}) + "
                        f"{coop_cj} * cutlass.Int32({slice_bytes}), "
                        "cute.AddressSpace.smem, assumed_align=128)"
                    ),
                    (
                        f"{i1}{flash_rt_alias}.cpasync_bulk_s2cluster("
                        f"{src_ptr_v}, {src_ptr_v}, "
                        f"{a_coop_rx_mbar} + {stage_state}.index, "
                        f"cutlass.Int32({slice_bytes}), {coop_peer})"
                    ),
                    (
                        f"{i1}cute.arch.mbarrier_arrive_and_expect_tx("
                        f"{a_coop_rx_mbar} + {stage_state}.index, "
                        f"cutlass.Int32({slice_bytes}))"
                    ),
                    f"{base_ind}{stage_state}.advance()",
                ]
            )
        else:
            lines.extend(
                [
                    f"{base_ind}cute.arch.sync_warp()",
                    f"{base_ind}if {lane_idx_var} == cutlass.Int32(0):",
                    (
                        f"{i1}{GROUPED_A_PRODUCER_RUNTIME}.arrive_merged_ab_full("
                        f"{ab_pipeline_name}, {stage_state}.index, {is_two_cta!s})"
                    ),
                    f"{base_ind}{stage_state}.advance()",
                ]
            )

    buf_a = (pair_2d_a, leaf_a, pair_gk_a, gk_a)
    buf_b = (pair_2d_b, leaf_b, pair_gk_b, gk_b)
    if k_tiles == 1:
        _emit_load_step("cutlass.Int32(0)", *buf_a, "")
        _emit_store_step(*buf_a, "")
    elif k_tiles % 2 == 0:
        _emit_load_step("cutlass.Int32(0)", *buf_a, "")
        lines.append(f"for {k_var} in cutlass.range(0, {k_tiles}, 2, unroll=1):")
        _emit_load_step(f"{k_var} + cutlass.Int32(1)", *buf_b, "    ")
        _emit_store_step(*buf_a, "    ")
        lines.append(f"    if {k_var} + cutlass.Int32(2) < cutlass.Int32({k_tiles}):")
        _emit_load_step(f"{k_var} + cutlass.Int32(2)", *buf_a, "        ")
        _emit_store_step(*buf_b, "    ")
    else:
        _emit_load_step("cutlass.Int32(0)", *buf_a, "")
        lines.extend(
            [
                f"for {k_var} in cutlass.range(0, {k_tiles}, 2, unroll=1):",
                f"    if {k_var} + cutlass.Int32(1) < cutlass.Int32({k_tiles}):",
            ]
        )
        _emit_load_step(f"{k_var} + cutlass.Int32(1)", *buf_b, "        ")
        _emit_store_step(*buf_a, "    ")
        lines.extend(
            [
                f"    if {k_var} + cutlass.Int32(1) < cutlass.Int32({k_tiles}):",
                f"        if {k_var} + cutlass.Int32(2) < cutlass.Int32({k_tiles}):",
            ]
        )
        _emit_load_step(f"{k_var} + cutlass.Int32(2)", *buf_a, "            ")
        _emit_store_step(*buf_b, "        ")

    return hoisted, list(ast.parse("\n".join(lines)).body)


def emit_grouped_a_coop_fwd_role(
    *,
    df: DeviceFunction,
    a_coop_rx_mbar: str,
    a_full_mbar: str,
    ab_stage_count: int,
    k_tiles: int,
) -> tuple[list[ast.AST], list[ast.AST]]:
    """Emit warp-7 cooperative N-cluster forwarder hoisted state and per-tile body."""
    fwd_state = df.new_var("tcgen05_gcoop_fwd_state")
    fk_var = df.new_var("tcgen05_gcoop_fk")
    leader_var = df.new_var("tcgen05_gcoop_leader")
    hoisted: list[ast.AST] = [
        statement_from_string(
            f"{fwd_state} = cutlass.pipeline.make_pipeline_state("
            f"cutlass.pipeline.PipelineUserType.Consumer, {ab_stage_count})"
        )
    ]
    per_tile_lines = [
        (
            f"{leader_var} = "
            "(cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()) "
            "// cutlass.Int32(2)) * cutlass.Int32(2)"
        ),
        f"for {fk_var} in cutlass.range(cutlass.Int32(0), cutlass.Int32({k_tiles}), 1, unroll=1):",
        f"    cute.arch.mbarrier_wait({a_coop_rx_mbar} + {fwd_state}.index, {fwd_state}.phase)",
        "    with cute.arch.elect_one():",
        f"        {GROUPED_A_PRODUCER_RUNTIME}.arrive_coop_a_full({a_full_mbar} + {fwd_state}.index, {leader_var})",
        f"    {fwd_state}.advance()",
    ]
    return hoisted, list(ast.parse("\n".join(per_tile_lines)).body)
