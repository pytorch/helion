"""Unified codegen emitter for :class:`Tcgen05StagedEpilogue`.

Renders every multi-stage and sub-group tcgen05 epilogue through one shared
emitter backed by :func:`pointwise_epilogue.emit_fx_dag` and
:mod:`row_reduction_epilogue`:

- **Sub-group single-pass path** (``plan.is_subgroup_only``): reads each TMEM
  subtile once, evaluates Stage 1, folds per-group reductions (``G in {16, 32,
  64}``) in registers, evaluates Stage 1b per-group scalar math, stores scale
  factors, evaluates Stage 2 per-element quantization, and issues warp-0 TMA
  stores.
- **Full-row single-pass online / two-pass path**: folds Pass-1 row reductions
  (with generic online-LSE ``(m, l)`` rescaling and register top-k ``k <= 8``),
  exchanges across ``warp_pair`` SMEM or ``lanes`` shuffles, evaluates Stage 1b
  row scalars once per row, emits partial/top-k stores, and (only when
  ``plan.needs_second_tmem_pass``) re-reads TMEM for Stage 2 + warp-0 TMA
  tile stores.

All TMA tile stores, descriptor prefetches, and ``PipelineTmaStore`` calls are
guarded by warp 0 (``warp_idx == 0``) so all 32 lanes enter
``CopyBulkTensorTileS2GOp``'s internal ``elect.sync``.
"""

from __future__ import annotations

import math
import textwrap
from typing import TYPE_CHECKING
from typing import cast

import torch

from .... import exc
from ...._utils import next_power_of_2
from ...ast_extension import statement_from_string
from ...compile_environment import CompileEnvironment
from .. import target_facts
from ..emitters.memory_access import _cute_tile_begin_expr
from ..math_templates import float_literal
from ..memory_ops import cute_tensor_base_is_aligned
from ..state import cute_codegen_state
from ..strategies import tcgen05_two_cta_m128_epilogue_tile_expr
from ..tcgen05_constants import TCGEN05_ROW_REDUCTION_EXCHANGE_BYTES
from ..tcgen05_constants import tcgen05_c_smem_bytes_per_cta
from ..tcgen05_constants import tcgen05_default_epilogue_tile_size
from ..tcgen05_constants import tcgen05_tma_store_extent
from ..thread_budget import MAX_REGISTERS_PER_THREAD
from .epilogue_dag import stage2_safe_for_vector_s1b
from .pointwise_epilogue import _TENSORSSA_DTYPE_STR
from .pointwise_epilogue import LoweredFxDag
from .pointwise_epilogue import emit_fx_dag
from .row_operand_stage import PACKET_BYTES
from .row_operand_stage import ROWS
from .row_operand_stage import RowOperand
from .row_operand_stage import RowOperandFacts
from .row_operand_stage import RowOperandStage
from .row_operand_stage import row_stage_room
from .row_operand_stage import row_stage_slots
from .row_operand_stage import stages_rows
from .row_operand_stage import subtile_columns
from .row_reduction_epilogue import _combine_scalar
from .row_reduction_epilogue import _ownership as epilogue_ownership

if TYPE_CHECKING:
    import ast
    from collections.abc import Callable
    from collections.abc import Sequence

    import sympy

    from ...inductor_lowering import CodegenState
    from ..device_state import CuteTcgen05StoreValue
    from .epilogue_dag import EpilogueReduction
    from .epilogue_dag import EpilogueStore
    from .epilogue_dag import OnlineLsePair
    from .epilogue_dag import Tcgen05StagedEpilogue

_ROW_MAJOR = "cutlass.utils.layout.LayoutEnum.ROW_MAJOR"


def _cutlass_dtype(dt: torch.dtype) -> str:
    res = _TENSORSSA_DTYPE_STR.get(dt)
    if res is None:
        raise exc.BackendUnsupported("cute", f"staged epilogue dtype {dt}")
    return res


_RED_OP_MAP: dict[str, str] = {
    "amax": "cute.ReductionOp.MAX",
    "amin": "cute.ReductionOp.MIN",
    "sum": "cute.ReductionOp.ADD",
}


def _reduction_result(node: torch.fx.Node, value: str) -> str:
    # v.sum(1).float() rounds the completed sum to v.dtype first.
    # Without this, 31 BF16 ones and 1/32 give 31.03125 instead of 31.
    dtype = node.meta["val"].dtype
    if dtype == torch.float32:
        return value
    return f"cutlass.Float32({_cutlass_dtype(dtype)}({value}))"


def _fold_integers(total: str, op: str, values: list[str], dtype: str) -> list[str]:
    """Fold integers in their own type:

    total = cutlass.Int32(v0)
    total = cutlass.Int32(total + v1)

    FP32 rounds 16777216 + 1 to 16777216, and fmax takes no integers."""
    lines = [f"{total} = {dtype}({values[0]})"]
    for value in values[1:]:
        if op == "sum":
            expr = f"{total} + {value}"
        else:
            sign = ">" if op == "amax" else "<"
            expr = f"cutlass.select_({total} {sign} {value}, {total}, {value})"
        lines.append(f"{total} = {dtype}({expr})")
    return lines


def _stage1b_dtype(plan: Tcgen05StagedEpilogue, node: torch.fx.Node) -> torch.dtype:
    dag = plan.stage1b_dag
    if dag is not None and node in dag.output_specs:
        return dag.output_specs[node].actual_dtype
    return torch.float32  # Direct reduction result.


def _scalar_store_value(
    plan: Tcgen05StagedEpilogue, store: EpilogueStore, bound: dict[torch.fx.Node, str]
) -> str:
    # Stage 1b can emit s = Float32(BFloat16(sum)) for later FP32 math.
    # CuTe rejects sums[i, j] = s for BF16 sums. Narrow only the store.
    value = bound[store.value_node]
    if _stage1b_dtype(plan, store.value_node) != store.tensor.dtype:
        return f"{_cutlass_dtype(store.tensor.dtype)}({value})"
    return value


def _terminal_float_cast_bypass(
    store: EpilogueStore | None,
) -> tuple[torch.fx.Node | None, bool]:
    """When ``store`` writes a direct float->float ``convert_element_type``
    matching ``store.tensor.dtype``, return ``(src_node, sole_user)`` so the
    TMA store casts once directly and skips the dead intermediate cast step
    whenever the store is its sole FX user."""
    if store is None:
        return None, False
    vnode = store.value_node
    if (
        vnode.op == "call_function"
        and vnode.target is torch.ops.prims.convert_element_type.default
        and len(vnode.args) >= 2
        and vnode.args[1] == store.tensor.dtype
        and isinstance(vnode.args[0], torch.fx.Node)
        and isinstance((src_val := vnode.args[0].meta.get("val")), torch.Tensor)
        and src_val.dtype.is_floating_point
    ):
        return vnode.args[0], list(vnode.users) == [store.store_node]
    return None, False


def _dag_used_leaves(
    dag: LoweredFxDag | None, leaf_nodes: set[torch.fx.Node]
) -> set[torch.fx.Node]:
    """Return the subset of ``leaf_nodes`` referenced by ``dag``."""
    if dag is None:
        return set()
    used: set[torch.fx.Node] = set()
    for step in dag.steps:
        for n in step.input_nodes:
            if n in leaf_nodes:
                used.add(n)
    for root in dag.output_specs:
        if root in leaf_nodes:
            used.add(root)
    return used


def _names(values: Sequence[str]) -> str:
    """The items of a tuple, "a, b, " for a and b."""
    return "".join(f"{value}, " for value in values)


def _aux_element(element: str, dtype: torch.dtype) -> str:
    """A load of one element. A bool is a byte in memory, a bit in a register."""
    return f"({element} != cutlass.Uint8(0))" if dtype == torch.bool else element


def _emit_aux_leaf_loads(
    state: CodegenState,
    plan: Tcgen05StagedEpilogue,
    *,
    row_expr: str,
    sub_coords_var: str,
    subtile_shape_var: str,
    is_lanes: bool,
    row_guard_needed: bool,
    col_guard_needed: bool,
    m_size: int,
    n_size: int,
    prelude_lines: list[str],
    per_row_lines: list[str],
    paired_even_odd: bool = False,
    head_strip_width: int | None = None,
    epi_tile_n: int = 0,
    is_thread_owned: bool = False,
    row_stage: RowOperandStage | None = None,
) -> tuple[
    dict[torch.fx.Node, str],
    dict[torch.fx.Node, list[str]],
    dict[torch.fx.Node, list[str]],
]:
    """Emit prologue / per-row loads for scalar/row aux leaves and prepare
    per-node subtile load snippets for column / 2-D aux leaves. With column
    guards, the last result has the snippets that complete tiles take instead.

    Uses ``sub_coords_var[_st_ci]`` (from ``tTR_cC``) so column and row
    coordinates are exact across 1-CTA, 2-CTA, ``thread``, ``warp_pair``,
    and ``lanes`` ownership without hand-rolled index arithmetic.
    """
    df = state.device_function
    c_tile = (
        (epi_tile_n // 2 if paired_even_odd else epi_tile_n) if epi_tile_n > 0 else 0
    )
    if c_tile > 0:
        if head_strip_width is not None:
            col_tile_idx = (
                f"(({sub_coords_var}[0][1] % cutlass.Int32({head_strip_width})) // cutlass.Int32({2 * c_tile}))"
                if paired_even_odd
                else f"(({sub_coords_var}[0][1] % cutlass.Int32({head_strip_width})) // cutlass.Int32({c_tile}))"
            )
        else:
            col_tile_idx = (
                f"({sub_coords_var}[0][1] // cutlass.Int32({2 * c_tile}))"
                if paired_even_odd
                else f"({sub_coords_var}[0][1] // cutlass.Int32({c_tile}))"
            )
    else:
        col_tile_idx = ""
    leaf_vars: dict[torch.fx.Node, str] = {}
    subtile_lines_by_node: dict[torch.fx.Node, list[str]] = {}
    # A bias of 3001 columns has a partial tile, where a thread loads its
    # 32 values one by one, as bias[select_(col < 3001, col, 0)]. On the
    # complete tiles it loads them with four ld.global.v4.b32.
    complete_lines_by_node: dict[torch.fx.Node, list[str]] = {}
    # A thread can own a (32, 1, 1, 1) fragment. flatten keeps
    # those four modes, so autovec_copy(row, flatten(fragment))
    # fails verification against a rank-one row. Coalesce the
    # compact register layout for the copy, then load the fragment
    # in its original shape for the pointwise operations.
    shared_col2d_rmem: dict[str, str] = {}
    for aux in plan.aux_inputs:
        if aux.kind == "runtime_float":
            sval = aux.node.meta.get("val")
            v = df.new_var("tcgen05_st_rt")
            if isinstance(sval, torch.SymFloat):
                expr_s = df.sympy_expr(cast("sympy.Expr", sval.node.expr))
            else:
                assert isinstance(sval, (int, float))
                expr_s = float_literal(float(sval))
            prelude_lines.append(f"{v} = cutlass.Float32({expr_s})")
            leaf_vars[aux.node] = v
        elif aux.kind == "zero_dim_load":
            assert aux.tensor is not None
            tname = df.tensor_arg(aux.tensor).name
            dt_s = _cutlass_dtype(aux.dtype)
            v = df.new_var("tcgen05_st_s0")
            # CuTe rejects the empty coordinate in scale[()] as
            # incongruent with its scalar memory layout.
            # Use scale.iterator.load() as in ordinary scalar loads.
            raw = (
                f"{tname}[{aux.zero_dim_index}]"
                if aux.zero_dim_index is not None
                else f"{tname}.iterator.load()"
            )
            raw = _aux_element(raw, aux.dtype)
            if aux.dtype in (torch.bfloat16, torch.float16):
                prelude_lines.append(f"{v} = cutlass.Float32({dt_s}({raw}))")
            else:
                prelude_lines.append(f"{v} = {dt_s}({raw})")
            leaf_vars[aux.node] = v
        elif aux.kind == "row_aux":
            assert aux.tensor is not None
            tname = df.tensor_arg(aux.tensor).name
            dt_s = _cutlass_dtype(aux.dtype)
            v = df.new_var("tcgen05_st_raux")
            safe_row = (
                f"cutlass.select_({row_expr} < cutlass.Int32({m_size}), {row_expr}, cutlass.Int32(0))"
                if row_guard_needed
                else row_expr
            )
            raw_v = _aux_element(f"{tname}[{safe_row}]", aux.dtype)
            if aux.int64_col_target:
                raw_i64 = df.new_var("tcgen05_st_raux64")
                per_row_lines.extend(
                    [
                        f"{raw_i64} = cutlass.Int64({raw_v})",
                        (
                            f"{v} = cutlass.select_("
                            f"({raw_i64} >= cutlass.Int64(0)) & ({raw_i64} < cutlass.Int64({n_size})), "
                            f"cutlass.Int32({raw_i64}), cutlass.Int32(-1))"
                        ),
                    ]
                )
            elif aux.dtype in (torch.bfloat16, torch.float16):
                per_row_lines.append(f"{v} = cutlass.Float32({dt_s}({raw_v}))")
            else:
                per_row_lines.append(f"{v} = {dt_s}({raw_v})")
            leaf_vars[aux.node] = v
        elif aux.kind == "col_aux":
            assert aux.tensor is not None
            tname = df.tensor_arg(aux.tensor).name
            dt_s = _cutlass_dtype(aux.dtype)
            rmem = df.new_var("tcgen05_st_caux_r")
            v = df.new_var("tcgen05_st_caux")
            contiguous = (
                is_thread_owned
                and c_tile > 0
                and aux.slice_index is None
                and aux.dtype != torch.bool
                and aux.tensor.ndim == 1
                and isinstance(aux.tensor.shape[0], int)
                and isinstance(aux.tensor.stride(0), int)
                and int(aux.tensor.stride(0)) == 1
            )
            tile_lines = [
                f"{rmem} = cute.make_rmem_tensor({subtile_shape_var}, {dt_s})",
                f"cute.autovec_copy(cute.local_tile({tname}, ({c_tile},), ({col_tile_idx},)), cute.coalesce({rmem}))",
                (
                    f"{v} = {rmem}.load().to(cutlass.Float32)"
                    if aux.dtype in (torch.bfloat16, torch.float16)
                    else f"{v} = {rmem}.load()"
                ),
            ]
            if contiguous and col_guard_needed:
                complete_lines_by_node[aux.node] = tile_lines
            if (
                contiguous
                and not col_guard_needed
                and int(aux.tensor.shape[0]) % c_tile == 0
            ):
                subtile_lines_by_node[aux.node] = tile_lines
            elif (
                is_thread_owned
                and not col_guard_needed
                and c_tile > 0
                and paired_even_odd
                and aux.slice_index is not None
                and aux.tensor.ndim == 2
                and isinstance(aux.tensor.shape[0], int)
                and isinstance(aux.tensor.shape[1], int)
                and isinstance(aux.tensor.stride(0), int)
                and isinstance(aux.tensor.stride(1), int)
                and int(aux.tensor.shape[1]) == 2
                and int(aux.tensor.stride(1)) == 1
                and int(aux.tensor.stride(0)) == 2
                and int(aux.tensor.shape[0]) % c_tile == 0
            ):
                prev_rmem = shared_col2d_rmem.get(tname)
                if prev_rmem is None:
                    shared_col2d_rmem[tname] = rmem
                    use_rmem = rmem
                else:
                    use_rmem = prev_rmem
                # Match the interleaved global layout for b[tile_n, 0/1].
                # With register strides (1, 32), autovec_copy emits 64
                # ld.global.b16 for a (32, 2) bf16 tile. Strides (2, 1)
                # allow 8 ld.global.v4.b32 when the pointer is aligned.
                subtile_lines_by_node[aux.node] = [
                    f"{use_rmem} = cute.make_rmem_tensor(cute.make_layout(({c_tile}, 2), stride=(2, 1)), {dt_s})",
                    f"cute.autovec_copy(cute.local_tile({tname}, ({c_tile}, 2), ({col_tile_idx}, 0)), {use_rmem})",
                    (
                        f"{v} = {use_rmem}[(None, {aux.slice_index})].load().to(cutlass.Float32)"
                        if aux.dtype in (torch.bfloat16, torch.float16)
                        else f"{v} = {use_rmem}[(None, {aux.slice_index})].load()"
                    ),
                ]
            else:
                if head_strip_width is not None:
                    idx_expr = (
                        f"(({sub_coords_var}[2 * _st_ci][1] % cutlass.Int32({head_strip_width})) // cutlass.Int32(2))"
                        if paired_even_odd
                        else f"({sub_coords_var}[_st_ci][1] % cutlass.Int32({head_strip_width}))"
                    )
                else:
                    idx_expr = (
                        f"({sub_coords_var}[2 * _st_ci][1] // cutlass.Int32(2))"
                        if paired_even_odd
                        else f"{sub_coords_var}[_st_ci][1]"
                    )
                safe_idx = (
                    f"cutlass.select_({idx_expr} < cutlass.Int32({n_size}), {idx_expr}, cutlass.Int32(0))"
                    if col_guard_needed
                    else idx_expr
                )
                load_rhs = _aux_element(
                    f"{tname}[{safe_idx}, cutlass.Int32({aux.slice_index})]"
                    if aux.slice_index is not None
                    else f"{tname}[{safe_idx}]",
                    aux.dtype,
                )
                subtile_lines_by_node[aux.node] = [
                    f"{rmem} = cute.make_rmem_tensor({subtile_shape_var}, {dt_s})",
                    (
                        f"for _st_ci in cutlass.range_constexpr(cute.size({rmem})):\n"
                        f"    {rmem}[_st_ci] = {load_rhs}"
                    ),
                    (
                        f"{v} = {rmem}.load().to(cutlass.Float32)"
                        if aux.dtype in (torch.bfloat16, torch.float16)
                        else f"{v} = {rmem}.load()"
                    ),
                ]
            leaf_vars[aux.node] = v
        elif aux.kind == "rc_pair_aux":
            assert aux.tensor is not None
            tname = df.tensor_arg(aux.tensor).name
            dt_s = _cutlass_dtype(aux.dtype)
            rmem = df.new_var("tcgen05_st_rcaux_r")
            v = df.new_var("tcgen05_st_rcaux")
            load_v = (
                f"{v} = {rmem}.load().to(cutlass.Float32)"
                if aux.dtype in (torch.bfloat16, torch.float16)
                else f"{v} = {rmem}.load()"
            )
            contiguous = (
                is_thread_owned
                and c_tile > 0
                and aux.dtype != torch.bool
                and aux.tensor.ndim == 2
                and isinstance(aux.tensor.shape[1], int)
                and isinstance(aux.tensor.stride(1), int)
                and int(aux.tensor.stride(1)) == 1
            )
            safe_row_s = (
                f"cutlass.select_({row_expr} < cutlass.Int32({m_size}), {row_expr}, cutlass.Int32(0))"
                if row_guard_needed
                else row_expr
            )
            tile_lines = [
                f"{rmem} = cute.make_rmem_tensor({subtile_shape_var}, {dt_s})",
                f"cute.autovec_copy(cute.local_tile({tname}, (1, {c_tile}), ({safe_row_s}, {col_tile_idx}))[(0, None)], cute.coalesce({rmem}))",
                load_v,
            ]
            if contiguous and col_guard_needed:
                complete_lines_by_node[aux.node] = tile_lines
            if (
                contiguous
                and not col_guard_needed
                and int(aux.tensor.shape[1]) % c_tile == 0
            ):
                staged = (
                    row_stage.read(tname, col_tile_idx, rmem) if row_stage else None
                )
                if staged:
                    tile_lines[1] = staged
                subtile_lines_by_node[aux.node] = tile_lines
            else:
                r_expr = (
                    f"{sub_coords_var}[2 * _st_ci][0]"
                    if paired_even_odd
                    else f"{sub_coords_var}[_st_ci][0]"
                )
                if head_strip_width is not None:
                    c_expr = (
                        f"(({sub_coords_var}[2 * _st_ci][1] % cutlass.Int32({head_strip_width})) // cutlass.Int32(2))"
                        if paired_even_odd
                        else f"({sub_coords_var}[_st_ci][1] % cutlass.Int32({head_strip_width}))"
                    )
                else:
                    c_expr = (
                        f"({sub_coords_var}[2 * _st_ci][1] // cutlass.Int32(2))"
                        if paired_even_odd
                        else f"{sub_coords_var}[_st_ci][1]"
                    )
                safe_row = (
                    f"cutlass.select_({r_expr} < cutlass.Int32({m_size}), {r_expr}, cutlass.Int32(0))"
                    if row_guard_needed
                    else r_expr
                )
                safe_idx = (
                    f"cutlass.select_({c_expr} < cutlass.Int32({n_size}), {c_expr}, cutlass.Int32(0))"
                    if col_guard_needed
                    else c_expr
                )
                load_rhs = _aux_element(f"{tname}[{safe_row}, {safe_idx}]", aux.dtype)
                subtile_lines_by_node[aux.node] = [
                    f"{rmem} = cute.make_rmem_tensor({subtile_shape_var}, {dt_s})",
                    (
                        f"for _st_ci in cutlass.range_constexpr(cute.size({rmem})):\n"
                        f"    {rmem}[_st_ci] = {load_rhs}"
                    ),
                    load_v,
                ]
            leaf_vars[aux.node] = v
        elif aux.kind == "tile_col_index":
            rmem = df.new_var("tcgen05_st_cidx_r")
            v = df.new_var("tcgen05_st_cidx")
            cidx_expr = (
                f"(cutlass.Int32({sub_coords_var}[_st_ci][1]) % cutlass.Int32({head_strip_width}))"
                if head_strip_width is not None
                else f"cutlass.Int32({sub_coords_var}[_st_ci][1])"
            )
            subtile_lines_by_node[aux.node] = [
                f"{rmem} = cute.make_rmem_tensor({subtile_shape_var}, cutlass.Int32)",
                (
                    f"for _st_ci in cutlass.range_constexpr(cute.size({rmem})):\n"
                    f"    {rmem}[_st_ci] = {cidx_expr}"
                ),
                f"{v} = {rmem}.load()",
            ]
            leaf_vars[aux.node] = v
    return leaf_vars, subtile_lines_by_node, complete_lines_by_node


def _emit_scalar_tree_fold(
    lines: list[str],
    *,
    op: str,
    frag_var: str,
    partial_var: str,
    tmp_rmem: str,
    col_mask_expr: tuple[str, int, float] | None = None,
    indent: str = "",
) -> None:
    """Fold a 1-D per-row register fragment into ``partial_var`` using
    ``row_reduction_epilogue._combine_scalar`` with optional tail-N masking."""
    lines.append(f"{indent}{tmp_rmem}.store({frag_var})")
    if col_mask_expr is not None:
        sub_coords_var, n_size, ident = col_mask_expr
        lines.append(
            f"{indent}for _st_ri in cutlass.range_constexpr(cute.size({tmp_rmem})):\n"
            f"{indent}    _st_rv = {tmp_rmem}[_st_ri] if {sub_coords_var}[_st_ri][1] < cutlass.Int32({n_size}) else cutlass.Float32({float_literal(ident)})\n"
            f"{indent}    {partial_var} = {_combine_scalar(op, partial_var, '_st_rv')}"
        )
    else:
        lines.append(
            f"{indent}for _st_ri in cutlass.range_constexpr(cute.size({tmp_rmem})):\n"
            f"{indent}    {partial_var} = {_combine_scalar(op, partial_var, f'{tmp_rmem}[_st_ri]')}"
        )


def _reads_by_row_in_first_pass(plan: Tcgen05StagedEpilogue) -> bool:
    """Whether a scan before the second pass reads a matrix by row.

    A ring holds two subtiles and is filled and waited for only in the
    second pass. A reduction of earlier reductions scans in between, as
    var = (centered.square() * weights[i, :]).mean(1) after the mean does.
    With a ring it would read slots before their copies arrive, and for the
    third subtile the values of the first:

        tcgen05_st_fold = ... tcgen05_st_x1[...]  # no cp_async_wait_group

    Only a whole group of staged subtiles serves such scans.
    """
    matrices = {a.node for a in plan.aux_inputs if a.kind == "rc_pair_aux"}
    return bool(_dag_used_leaves(plan.stage1_dag, matrices)) or any(
        _dag_used_leaves(r.input_dag, matrices)
        for r in plan.reductions
        if r.input_dag is not None
    )


def row_operand_facts(plan: Tcgen05StagedEpilogue) -> RowOperandFacts | None:
    """What the search needs to size an A/B ring beside the staged rows."""
    store = next(
        (s for s in plan.stores if s.kind in ("tile_tma", "paired_tile_tma")), None
    )
    matrices = {
        id(a.tensor): a.dtype.itemsize
        for a in plan.aux_inputs
        if a.kind == "rc_pair_aux"
    }
    if store is None or plan.is_subgroup_only or not matrices:
        return None
    return RowOperandFacts(
        columns=plan.n_size,
        lanes=2 if plan.paired_even_odd else 1,
        itemsizes=tuple(matrices.values()),
        output_itemsize=store.tensor.element_size(),
        ring=not _reads_by_row_in_first_pass(plan),
    )


def _row_operand_stage(
    state: CodegenState,
    plan: Tcgen05StagedEpilogue,
    value: CuteTcgen05StoreValue,
    *,
    group_columns: int,
    block_n: int,
    epi_tile_n: int,
    store_bytes: int,
    strips: int,
    clipped: bool,
    row_var: str,
) -> RowOperandStage | None:
    """Stage every matrix read by row if the A/B ring leaves room for it."""
    df = state.device_function
    env = CompileEnvironment.current()
    mma = df.cute_state.tcgen05.matmul_plan
    lifecycle = value.lifecycle_context
    lanes = 2 if plan.paired_even_odd else 1
    columns, subtile = group_columns // lanes, epi_tile_n // lanes
    if (
        mma is None
        or not value.use_role_local_epi
        or 32 * value.epi_warp_count != ROWS
        or (value.bm // 2 if lifecycle.is_two_cta else value.bm) != ROWS
        or columns % subtile
        # These modes keep more in shared memory than the two rings.
        or mma.prologue_xform_warp_count
        or mma.has_side_k_reduction
        or mma.scheduler_warp_count
        or mma.cluster_split_k != 1
        or mma.persistent_split_k != 1
        or mma.grouped is not None
        or mma.row_union is not None
    ):
        return None
    operands: dict[str, RowOperand] = {}
    for aux in plan.aux_inputs:
        if aux.kind != "rc_pair_aux":
            continue
        t = aux.tensor
        assert t is not None
        size = t.element_size()
        # t[:, ::2] or a view that starts 4 bytes past a packet still takes
        # the element loads of _emit_aux_leaf_loads.
        if not (
            aux.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and t.ndim == 2
            and t.shape[1] == columns
            and isinstance(t.stride(0), int)
            and t.stride(1) == 1
            and subtile * size % PACKET_BYTES == 0
            and stages_rows(
                group_columns,
                block_n,
                t.stride(0) * size,
                cute_tensor_base_is_aligned(env, t, PACKET_BYTES),
            )
        ):
            return None
        name = df.tensor_arg(t).name
        if name not in operands:
            operands[name] = RowOperand(
                name,
                _cutlass_dtype(aux.dtype),
                size,
                int(t.stride(0)),
                df.new_var("tcgen05_st_x"),
            )
    if not operands:
        return None
    free = row_stage_room(
        target_facts.per_cta_smem_capacity_bytes(env.device),
        bm=mma.bm,
        bn=mma.bn,
        bk=mma.bk,
        input_itemsize=mma.input_dtype_bytes,
        ab_stages=mma.ab_stage_count,
        acc_stages=mma.acc_stage_count,
        two_ctas=lifecycle.is_two_cta,
        store_bytes=store_bytes,
    )
    # A ring reloads the matrix for every group and serves one pass over it.
    slots = row_stage_slots(
        columns,
        subtile,
        tuple(o.itemsize for o in operands.values()),
        free,
        ring=strips == 1 and not _reads_by_row_in_first_pass(plan),
    )
    if not slots:
        return None
    return RowOperandStage(
        operands=tuple(operands.values()),
        rows=plan.m_size,
        columns=columns,
        subtile=subtile,
        slots=slots,
        clipped=clipped,
        thread=value.epi_tidx,
        row=row_var,
        first_row=df.new_var("tcgen05_st_x_base"),
        local_row=df.new_var("tcgen05_st_x_row"),
    )


def codegen_tcgen05_staged_epilogue(
    state: CodegenState,
    plan: Tcgen05StagedEpilogue,
    value: CuteTcgen05StoreValue,
) -> list[ast.stmt]:
    """Emit a complete unified staged epilogue (sub-group single-pass,
    full-row online single-pass, or two-pass) into ``state.device_function``."""
    df = state.device_function
    env = CompileEnvironment.current()
    ownership = epilogue_ownership(value)
    # This walk waits on and releases exactly one accumulator. A paired
    # tile commits two and would stall at the next producer_acquire().
    mma = df.cute_state.tcgen05.matmul_plan
    if mma is not None and (mma.m_subtile_count > 1 or mma.n_subtile_count > 1):
        raise exc.BackendUnsupported(
            "cute", "staged epilogue requires one accumulator per work tile"
        )
    if value.epi_warp_groups != 1:
        raise exc.BackendUnsupported(
            "cute", "staged epilogue requires tcgen05_epi_warp_groups=1"
        )
    if ownership is None:
        raise exc.BackendUnsupported(
            "cute", "staged epilogue requires 64 or 128 rows per CTA"
        )
    if ownership == "lanes" and not plan.lane_selection:
        raise exc.BackendUnsupported(
            "cute", "64-row single-CTA staged epilogues require selection stores"
        )
    if ownership != "thread" and plan.requires_thread_ownership:
        raise exc.BackendUnsupported(
            "cute", "subgroups and mixed top-k stores need one thread per row"
        )

    lifecycle = value.lifecycle_context
    bm, bn = value.bm, value.bn
    cta_m = bm // 2 if lifecycle.is_two_cta else bm
    c_stages = max(1, value.c_stage_count)
    epi_threads = 32 * value.epi_warp_count
    epi_warp0 = value.epi_leader or f"({value.warp_idx} == cutlass.Int32(0))"
    logical_full_n = plan.n_size * 2 if plan.paired_even_odd else plan.n_size
    tf = env.config_spec.tcgen05.tile_factor
    is_head_pair = (
        tf is not None
        and tf.mode == "head_pair"
        and plan.head_block_id is not None
        and tf.block_id == plan.head_block_id
        and bn > logical_full_n
        and bn % logical_full_n == 0
    )
    row_guard_needed = (plan.m_size % bm) != 0
    col_guard_needed = False if is_head_pair else ((logical_full_n % bn) != 0)
    if (
        plan.head_block_id is not None
        and plan.head_dim_in_output == 0
        and plan.m_size % bm != 0
    ):
        raise exc.BackendUnsupported(
            "cute",
            "head-major staged epilogue flat view requires M divisible by bm",
        )
    if plan.is_subgroup_only:
        df.cute_state.tcgen05.tile_factor_applied = True

    tile_store = next(
        (
            s
            for s in plan.stores
            if s.kind in ("tile_tma", "tile_tma_nibble_pack", "paired_tile_tma")
        ),
        None,
    )
    has_tile_store = tile_store is not None
    is_nibble_pack = (
        tile_store is not None and tile_store.kind == "tile_tma_nibble_pack"
    )
    is_fp4_e2m1 = (
        tile_store is not None
        and plan.e2m1_pair_inputs is not None
        and tile_store.kind == "tile_tma"
    )
    tile_dtype_str = (
        "cutlass.Float4E2M1FN"
        if is_fp4_e2m1
        else (
            "cutlass.Uint8"
            if is_nibble_pack
            else (
                _cutlass_dtype(tile_store.tensor.dtype)
                if tile_store is not None
                else "cutlass.Float32"
            )
        )
    )
    epi_tile_m = cta_m
    is_half_width_store = is_nibble_pack or (
        plan.paired_even_odd and plan.is_subgroup_only and not is_fp4_e2m1
    )
    if ownership == "warp_pair":
        if value.has_explicit_epilogue_tile or is_half_width_store:
            raise exc.BackendUnsupported(
                "cute", "warp_pair staged epilogue requires the default full-width tile"
            )
        # Use the same per-CTA shape and no source C as the permuted
        # compute_epilogue_tile_shape expression below.
        _, epi_tile_n = tcgen05_default_epilogue_tile_size(
            cta_m,
            bn,
            elem_width_d=tile_store.tensor.dtype.itemsize * 8
            if tile_store is not None
            else 32,
            elem_width_c=None,
            is_two_cta=True,
        )
    elif is_fp4_e2m1:
        epi_tile_n = (
            64 if (bn % 64 == 0) else min(bn, max(32, plan.subgroup_width or 32))
        )
    elif has_tile_store and not is_half_width_store:
        assert tile_store is not None
        epi_tile_n = subtile_columns(
            tile_store.tensor.dtype.itemsize, bn, plan.subgroup_width or 32
        )
    elif (
        not has_tile_store
        and ownership == "thread"
        and bn % 64 == 0
        and plan.online_lse_pairs
    ):
        epi_tile_n = 64
    else:
        epi_tile_n = min(bn, max(32, plan.subgroup_width or 32))
    if ownership == "thread" and value.epi_tile:
        parts = value.epi_tile.strip("() ").split(",")
        if len(parts) == 2 and parts[1].strip().isdigit():
            epi_tile_n = int(parts[1].strip())
    # flat_divide(tAcc, (128, 32)) over 80 columns gives three subtiles.
    # The last one has 16 columns past the accumulator, which a sum of the
    # row would add. Subtiles of 16 columns end with it.
    if ownership != "warp_pair":
        epi_tile_n = math.gcd(epi_tile_n, bn)
    epi_tile_expr = f"({epi_tile_m}, {epi_tile_n})"
    store_bn = bn // 2 if is_half_width_store else bn
    store_epi_tile_n = epi_tile_n // 2 if is_half_width_store else epi_tile_n
    store_epi_tile_expr = f"({epi_tile_m}, {store_epi_tile_n})"
    if ownership == "warp_pair":
        # A 64-row CTA of a pair has a 2x2 warp grid. A plain (64, 32)
        # subtile doubles a sum over 128 columns. Match the N-permuted TMEM
        # tile of a standalone reduction, including the host TMA store.
        epi_tile_expr = store_epi_tile_expr = tcgen05_two_cta_m128_epilogue_tile_expr(
            bm, bn, tile_dtype_str, c_layout=_ROW_MAJOR
        )
    if plan.is_subgroup_only:
        assert plan.subgroup_width is not None
        if epi_tile_n % plan.subgroup_width != 0:
            raise exc.BackendUnsupported(
                "cute",
                f"sub-group width {plan.subgroup_width} must divide epi_tile_n={epi_tile_n}",
            )

    tma_d_atom = ""
    tma_d_tensor = ""
    d_flat_head_dim0 = False
    d_name = ""
    tma_n = logical_full_n
    different_rows = False
    if tile_store is not None:
        dest = tile_store.tensor
        d_name = df.tensor_arg(dest).name
        df.placeholder_args.add(d_name)
        # An ordinary matrix has one output per accumulator coordinate. Packed
        # pairs and head views use their own map of those coordinates below.
        if dest.ndim == 2 and not is_half_width_store and not is_fp4_e2m1:
            from ..cute_mma import _tcgen05_tma_matrix_major
            from .store_epilogue import tcgen05_tma_store_destination_problems

            # out[tile_m, :] binds the width, but the destination may have
            # fewer or more rows than the GEMM. Clip to their intersection.
            rows = dest.shape[0]
            different_rows = not env.known_equal(rows, plan.m_size)
            tma_n = (
                tcgen05_tma_store_extent(logical_full_n, dest.element_size())
                if _tcgen05_tma_matrix_major(dest) == "row"
                and not tcgen05_tma_store_destination_problems(env, dest)
                and (
                    not different_rows
                    or (isinstance(rows, int) and rows >= plan.m_size)
                )
                else 0
            )
    use_tma = has_tile_store and tma_n > 0
    if use_tma:
        assert tile_store is not None
        tma_d_atom = value.tma_store_atom or df.new_var("tcgen05_st_tma_atom")
        tma_d_tensor = value.tma_store_tensor or df.new_var("tcgen05_st_tma_tensor")
        df.wrapper_only_params.extend([tma_d_atom, tma_d_tensor])
        d_plan: dict[str, object] = {
            "kind": "tcgen05_d_tma",
            "d_name": d_name,
            "bm": cta_m,
            "bn": store_bn,
            "c_stage_count": c_stages,
            "output_dtype": tile_dtype_str,
            "kernel_args": [tma_d_atom, tma_d_tensor],
        }
        if ownership == "warp_pair":
            d_plan["epi_tile_raw_expr"] = store_epi_tile_expr
        else:
            d_plan.update(
                epi_tile_m=epi_tile_m,
                epi_tile_n=store_epi_tile_n,
                d_store_box_n=store_epi_tile_n,
            )
        if tma_n < logical_full_n or different_rows:
            d_plan["d_extents"] = [plan.m_size, logical_full_n]
        if tma_n < logical_full_n:
            d_plan["d_tma_extents"] = [plan.m_size, tma_n]
        if is_fp4_e2m1:
            d_plan["d_fp4_storage"] = True
        if plan.head_block_id is not None and tile_store.tensor.ndim >= 3:
            last_dim = tile_store.tensor.ndim - 1
            min_sizes = [int(s) for s in tile_store.tensor.shape]
            if plan.head_dim_in_output == 0:
                if int(tile_store.tensor.shape[1]) != plan.m_size:
                    raise exc.BackendUnsupported(
                        "cute",
                        "head-major staged epilogue flat view requires destination M == problem M",
                    )
                d_flat_head_dim0 = True
                checks: list[list[int]] = [[0, 1, int(tile_store.tensor.shape[1])]]
                if tile_store.tensor.ndim == 4:
                    checks.append([2, 3, int(tile_store.tensor.shape[3])])
                d_plan["d_flat_view"] = {
                    "rank": tile_store.tensor.ndim,
                    "shape": [plan.head_count * plan.m_size, store_bn],
                    "min_sizes": min_sizes,
                    "stride_dims": [1, last_dim],
                    "contig_checks": checks,
                }
            else:
                if tile_store.tensor.ndim == 4:
                    checks = [
                        [2, 3, int(tile_store.tensor.shape[3])],
                        [
                            1,
                            3,
                            int(tile_store.tensor.shape[2])
                            * int(tile_store.tensor.shape[3]),
                        ],
                    ]
                else:
                    checks = [[1, 2, int(tile_store.tensor.shape[2])]]
                d_plan["d_flat_view"] = {
                    "rank": tile_store.tensor.ndim,
                    "shape": [plan.m_size, plan.head_count * logical_full_n],
                    "min_sizes": min_sizes,
                    "stride_dims": [0, last_dim],
                    "contig_checks": checks,
                }
        elif plan.paired_even_odd and tile_store.tensor.ndim == 3:
            # Headless rank-3 paired output ``[M, J, 2]`` -> flat ``[M, 2 * J]``.
            d_plan["d_flat_view"] = {
                "rank": 3,
                "shape": [plan.m_size, logical_full_n],
                "min_sizes": [int(s) for s in tile_store.tensor.shape],
                "stride_dims": [0, 2],
                "contig_checks": [[1, 2, int(tile_store.tensor.shape[2])]],
            }
        wrapper_plans = cute_codegen_state(state.codegen).wrapper_plans
        if row_guard_needed and not col_guard_needed and tma_n == logical_full_n:
            # 6272 rows end with half a tile of 256. Like the plain store of
            # a clipped edge, A and B zero-fill past the edge, D clips at it
            # and loads of a second matrix check the row. Tell the launcher,
            # or it passes every layout at run time. In
            #     cute.autovec_copy(cute.local_tile(cos, (1, 32), (row, s))[0, None], c)
            # the unknown stride of cos then turns 16-byte loads into 4-byte
            # ones: 31.3 us instead of 17.4 for 6272x512x1152 on GB300.
            for ab_plan in wrapper_plans:
                k, block_k = ab_plan.get("k_total_size"), ab_plan.get("bk")
                if (
                    ab_plan.get("kind") == "tcgen05_ab_tma"
                    and isinstance(k, int)
                    and isinstance(block_k, int)
                    and k % block_k == 0
                ):
                    ab_plan["tma_clipped_edges"] = True
        wrapper_plans.append(d_plan)
    elif tile_store is not None:
        # Without a D descriptor the launch still has to check the cast in
        # rD.store(y.to(cutlass.BFloat16)) against the output's dtype.
        df.cute_state.tcgen05.compiled_dtypes[d_name] = tile_dtype_str

    # 1. Kernel-scope SMEM allocations (sD, c_pipe, exchange buffer for warp_pair).
    prefix_lines: list[str] = []
    smem_d = c_pipe = epi_bar = c_stage_idx = ""
    exchange = ""
    if use_tma:
        smem_d_layout = df.new_var("tcgen05_st_sD_layout")
        smem_d_ptr = df.new_var("tcgen05_st_sD_ptr")
        smem_d = df.new_var("tcgen05_st_sD")
        c_pipe_group = df.new_var("tcgen05_st_c_pipe_group")
        c_pipe = df.new_var("tcgen05_st_c_pipe")
        epi_bar = df.new_var("tcgen05_st_epi_bar")
        c_stage_idx = df.new_var("tcgen05_st_c_stage")
        prefix_lines.extend(
            [
                (
                    f"{smem_d_layout} = cutlass.utils.blackwell_helpers.make_smem_layout_epi("
                    f"{tile_dtype_str}, {_ROW_MAJOR}, {store_epi_tile_expr}, {c_stages})"
                ),
                (
                    f"{smem_d_ptr} = cute.arch.alloc_smem("
                    f"{tile_dtype_str}, cute.cosize({smem_d_layout}.outer), alignment=1024)"
                ),
                (
                    f"{smem_d} = cute.make_tensor("
                    f"cute.recast_ptr({smem_d_ptr}, {smem_d_layout}.inner, dtype={tile_dtype_str}), "
                    f"{smem_d_layout}.outer)"
                ),
                (
                    f"{c_pipe_group} = cutlass.pipeline.CooperativeGroup("
                    f"cutlass.pipeline.Agent.Thread, {epi_threads})"
                ),
                (
                    f"{c_pipe} = cutlass.pipeline.PipelineTmaStore.create("
                    f"num_stages={c_stages}, producer_group={c_pipe_group})"
                ),
                (
                    f"{epi_bar} = cutlass.pipeline.NamedBarrier("
                    f"barrier_id=cutlass.Int32({value.epilog_sync_barrier_id}), "
                    f"num_threads=cutlass.Int32({epi_threads}))"
                ),
                f"{c_stage_idx} = cutlass.Int32(0)",
            ]
        )
    if ownership == "warp_pair" and not plan.is_subgroup_only:
        exchange = df.new_var("tcgen05_st_exch")
        # Reuse the scalar reduction scratch after its last read. A pair
        # of warps hands off k (value, column) pairs for each of 64 rows.
        n_slots = plan.exchange_slots_per_row * 64
        prefix_lines.append(
            f"{exchange} = cute.arch.alloc_smem(cutlass.Float32, "
            f"cutlass.Int32({max(n_slots, TCGEN05_ROW_REDUCTION_EXCHANGE_BYTES // 4)}))"
        )

    # 2. Epilogue prelude & TMEM load partition (matching row_reduction_epilogue.py).
    tacc_xform = df.new_var("tcgen05_st_tAcc")
    tacc_epi = df.new_var("tcgen05_st_tAcc_epi")
    t2r_atom = df.new_var("tcgen05_st_t2r_atom")
    t2r = df.new_var("tcgen05_st_t2r")
    thr_t2r = df.new_var("tcgen05_st_thr_t2r")
    ttr_tacc_base = df.new_var("tcgen05_st_tTR_tAcc_base")
    ttr_racc = df.new_var("tcgen05_st_tTR_rAcc")
    tmp_rmem = df.new_var("tcgen05_st_tmp_r")
    r2s = thr_r2s = ttr_rout = trs_rd = trs_sd = ""

    t2r_c_dtype = (
        tile_dtype_str
        if (has_tile_store and not is_half_width_store)
        else "cutlass.Float32"
    )
    half_n_var = df.new_var("tcgen05_st_half_n")
    bq_y = df.new_var("tcgen05_st_bq_y") if is_fp4_e2m1 else ""
    sub_n_var = df.new_var("tcgen05_st_sub_n")
    if ownership == "lanes":
        # A 16x256b load interleaves two rows in each thread. With 16x64b
        # the fragment holds one row's even or odd columns, so the same
        # per-row DAG applies and a single shuffle joins both halves.
        reps = math.gcd(epi_tile_n // 2, 128)
        load_op = (
            "cute.make_copy_atom(cute.nvgpu.tcgen05.Ld16x64bOp("
            f"cute.nvgpu.tcgen05.Repetition({reps})), cutlass.Float32)"
        )
    else:
        load_op = (
            "cutlass.utils.blackwell_helpers.get_tmem_load_op("
            f"({cta_m}, {bn}, {value.bk}), {_ROW_MAJOR}, {t2r_c_dtype}, "
            f"cutlass.Float32, {epi_tile_expr}, {lifecycle.is_two_cta!s})"
        )
    prelude_lines: list[str] = [
        f"{tacc_xform} = cutlass.utils.gemm.sm100.transform_partitioned_tensor_layout({value.epi_acc_frag_base})",
        f"{t2r_atom} = {load_op}",
        f"{tacc_epi} = cute.flat_divide({tacc_xform}, {epi_tile_expr})",
        f"{t2r} = cute.nvgpu.tcgen05.make_tmem_copy({t2r_atom}, {tacc_epi}[(None, None, 0, 0, 0)])",
        f"{thr_t2r} = {t2r}.get_slice({value.epi_tidx})",
        f"{ttr_tacc_base} = {thr_t2r}.partition_S({tacc_epi})",
        (
            f"{ttr_racc} = cute.make_rmem_tensor("
            f"cute.group_modes({thr_t2r}.partition_D(cute.flat_divide("
            f"cutlass.utils.gemm.sm100.transform_partitioned_tensor_layout("
            f"{value.thr_mma}.partition_C(cute.make_identity_tensor(({bm}, {bn})))), "
            f"{epi_tile_expr})), 3, 5)[(None, None, None, 0)].shape, cutlass.Float32)"
        ),
        f"{sub_n_var} = cutlass.const_expr(cute.size({ttr_racc}))",
    ]
    if plan.paired_even_odd:
        prelude_lines.extend(
            [
                f"{half_n_var} = cutlass.const_expr({sub_n_var} // 2)",
                f"{tmp_rmem} = cute.make_rmem_tensor(({half_n_var},), cutlass.Float32)",
            ]
        )
        if is_fp4_e2m1:
            prelude_lines.append(
                f"{bq_y} = cute.make_rmem_tensor({ttr_racc}.shape, cutlass.Float32)"
            )
    else:
        prelude_lines.append(
            f"{tmp_rmem} = cute.make_rmem_tensor({ttr_racc}.shape, cutlass.Float32)"
        )
    if has_tile_store:
        ttr_rout = df.new_var("tcgen05_st_rOut")
        if use_tma:
            prelude_lines.append(
                f"if {epi_warp0}:\n    cute.nvgpu.cpasync.prefetch_descriptor({tma_d_atom})"
            )
        out_shape = (
            f"({store_epi_tile_n},)" if is_half_width_store else f"{ttr_racc}.shape"
        )
        prelude_lines.append(
            f"{ttr_rout} = cute.make_rmem_tensor({out_shape}, {tile_dtype_str})"
        )
        if use_tma and not is_half_width_store:
            r2s = df.new_var("tcgen05_st_r2s")
            thr_r2s = df.new_var("tcgen05_st_thr_r2s")
            trs_rd = df.new_var("tcgen05_st_tRS_rD")
            trs_sd = df.new_var("tcgen05_st_tRS_sD")
            prelude_lines.extend(
                [
                    (
                        f"{r2s} = cute.make_tiled_copy_D("
                        f"cutlass.utils.blackwell_helpers.get_smem_store_op("
                        f"{_ROW_MAJOR}, {tile_dtype_str}, cutlass.Float32, {t2r}), {t2r})"
                    ),
                    f"{thr_r2s} = {r2s}.get_slice({value.epi_tidx})",
                    f"{trs_rd} = {thr_r2s}.retile({ttr_rout})",
                    f"{trs_sd} = {thr_r2s}.partition_D({smem_d})",
                ]
            )

    # 3. Per-tile body (using identity coords tTR_cC so 1-CTA, 2-CTA, and
    #    warp_pair all resolve the exact global row & column per subtile).
    acc_pipeline = lifecycle.acc_pipeline
    acc_state = lifecycle.acc_consumer_state
    row_var = df.new_var("tcgen05_st_row")
    c_id = df.new_var("tcgen05_st_cC")
    tc_id = df.new_var("tcgen05_st_tCcC")
    ttr_cc = df.new_var("tcgen05_st_tTR_cC")
    subtile_count_var = df.new_var("tcgen05_st_nsub")
    m_off = _cute_tile_begin_expr(state, env.block_sizes[plan.m_block_id].var)
    h_off = (
        _cute_tile_begin_expr(state, env.block_sizes[plan.head_block_id].var)
        if plan.head_block_id is not None
        else "cutlass.Int32(0)"
    )
    n_off = (
        _cute_tile_begin_expr(state, env.block_sizes[plan.n_block_id].var)
        if plan.n_block_id is not None
        else "cutlass.Int32(0)"
    )
    ttr_tacc = df.new_var("tcgen05_st_tTR_tAcc")
    bsg_sd = bsg_gd = c_buf = ""

    n_tile_coord_expr = (
        f"(({n_off}) // cutlass.Int32({bn // 2}))"
        if (plan.paired_even_odd and plan.n_block_id is not None)
        else f"(({n_off}) // cutlass.Int32({bn}))"
    )
    body_lines: list[str] = [
        f"{ttr_tacc} = cute.group_modes({ttr_tacc_base}[(None, None, None, None, None, {acc_state}.index)], 3, cute.rank({ttr_tacc_base}) - 1)",
        (
            f"{c_id} = cute.local_tile(cute.make_identity_tensor(({plan.m_size}, {logical_full_n})), "
            f"({bm}, {bn}), (({m_off}) // cutlass.Int32({bm}), {n_tile_coord_expr}))"
        ),
        f"{tc_id} = cutlass.utils.gemm.sm100.transform_partitioned_tensor_layout({value.thr_mma}.partition_C({c_id}))",
        f"{ttr_cc} = {thr_t2r}.partition_D(cute.flat_divide({tc_id}, {epi_tile_expr}))",
        f"{ttr_cc} = cute.group_modes({ttr_cc}, 3, cute.rank({ttr_cc}))",
        f"{subtile_count_var} = cutlass.const_expr(cute.size({ttr_tacc}.shape, mode=[3]))",
        f"{row_var} = {ttr_cc}[0][0]",
    ]
    if use_tma:
        g_c = df.new_var("tcgen05_st_gC")
        tcgc = df.new_var("tcgen05_st_tCgC")
        bsg_sd = df.new_var("tcgen05_st_bSG_sD")
        bsg_gd = df.new_var("tcgen05_st_bSG_gD")
        c_buf = df.new_var("tcgen05_st_c_buf")
        cta_m_tile = (
            f"({m_off} // cutlass.Int32({cta_m}) + (cute.arch.block_idx()[0] & cutlass.Int32(1)))"
            if lifecycle.is_two_cta
            else f"({m_off} // cutlass.Int32({bm}))"
        )
        if plan.head_block_id is not None and d_flat_head_dim0:
            store_n_tile = "cutlass.Int32(0)"
            store_m_tile = (
                f"({h_off} * cutlass.Int32({plan.m_size // cta_m}) + {cta_m_tile})"
            )
        elif plan.head_block_id is not None:
            h_factor = bn // logical_full_n if bn > logical_full_n else 1
            store_n_tile = (
                f"({h_off}) // cutlass.Int32({h_factor})" if h_factor > 1 else h_off
            )
            store_m_tile = cta_m_tile
        else:
            store_n_tile = (
                f"({n_off} // cutlass.Int32({bn // 2}))"
                if (plan.paired_even_odd and plan.n_block_id is not None)
                else f"({n_off} // cutlass.Int32({bn}))"
            )
            store_m_tile = cta_m_tile
        body_lines.extend(
            [
                f"{g_c} = cute.local_tile({tma_d_tensor}, ({cta_m}, {store_bn}), ({store_m_tile}, {store_n_tile}))",
                f"{tcgc} = cute.flat_divide({g_c}, {store_epi_tile_expr})",
                f"{tcgc} = cute.group_modes({tcgc}, 2, cute.rank({tcgc}))",
                (
                    f"{bsg_sd}, {bsg_gd} = cute.nvgpu.cpasync.tma_partition("
                    f"{tma_d_atom}, 0, cute.make_layout(1), "
                    f"cute.group_modes({smem_d}, 0, cute.rank({smem_d}) - 1), "
                    f"cute.group_modes({tcgc}, 0, cute.rank({tcgc}) - 1))"
                ),
            ]
        )

    per_row_aux_lines: list[str] = []
    sub_coords_var = df.new_var("tcgen05_st_sub_c")
    row_stage = None
    if use_tma and ownership == "thread":
        row_stage = _row_operand_stage(
            state,
            plan,
            value,
            group_columns=logical_full_n,
            # A tile of two heads holds whole groups.
            block_n=logical_full_n if is_head_pair else bn,
            epi_tile_n=epi_tile_n,
            store_bytes=tcgen05_c_smem_bytes_per_cta(
                epi_tile_m=epi_tile_m,
                epi_tile_n=store_epi_tile_n,
                dtype_bytes=cast("EpilogueStore", tile_store).tensor.element_size(),
                c_stages=c_stages,
            ),
            strips=bn // logical_full_n,
            clipped=row_guard_needed,
            row_var=row_var,
        )
    if row_stage is not None:
        prefix_lines.extend(row_stage.allocations())
    leaf_vars, subtile_lines_by_node, complete_lines_by_node = _emit_aux_leaf_loads(
        state,
        plan,
        row_expr=row_var,
        sub_coords_var=sub_coords_var,
        subtile_shape_var=(
            f"({half_n_var},)" if plan.paired_even_odd else f"{ttr_racc}.shape"
        ),
        is_lanes=(ownership == "lanes"),
        row_guard_needed=row_guard_needed,
        col_guard_needed=col_guard_needed,
        m_size=plan.m_size,
        n_size=plan.n_size,
        prelude_lines=prelude_lines,
        per_row_lines=per_row_aux_lines,
        paired_even_odd=plan.paired_even_odd,
        head_strip_width=(logical_full_n if is_head_pair else None),
        epi_tile_n=epi_tile_n,
        is_thread_owned=(ownership == "thread"),
        row_stage=row_stage,
    )
    subtile_aux_keys = set(subtile_lines_by_node)
    s1_aux_nodes = _dag_used_leaves(plan.stage1_dag, subtile_aux_keys)
    s2_aux_nodes = _dag_used_leaves(plan.stage2_dag, subtile_aux_keys)

    def _subtile_aux_lines(
        nodes: set[torch.fx.Node], *, masked: bool = True
    ) -> list[str]:
        loads = subtile_lines_by_node
        if not masked:
            loads = {**loads, **complete_lines_by_node}
        return list(
            dict.fromkeys(line for n in loads if n in nodes for line in loads[n])
        )

    body_lines.extend(per_row_aux_lines)
    if row_stage is not None:
        body_lines.extend(row_stage.rows_of_tile())
        body_lines.extend(row_stage.start())
    body_lines.append(f"{acc_pipeline}.consumer_wait({acc_state})")
    if row_stage is not None and not row_stage.is_ring:
        body_lines.extend(row_stage.wait(epi_bar))

    acc_root = plan.acc_root
    assert plan.stage1_dag is not None

    def _store_subtile(lines: list[str], sub_var: str) -> None:
        # On a BF16 view of 97 columns with a 128-element pitch, TMA writes
        # columns 0..95. Each thread stores its value at column 96 only. If
        # the pitch or base cannot be encoded, the same loop starts at 0.
        if tma_n < logical_full_n:
            coord = f"{sub_coords_var}[_st_d]"
            guard = f"cute.elem_less({coord}, ({plan.m_size}, {logical_full_n}))"
            if different_rows and not tma_n:
                guard += f" and {coord}[0] < {d_name}.shape[0]"
            if tma_n:
                guard += f" and {coord}[1] >= cutlass.Int32({tma_n})"
            direct = (
                f"for _st_d in cutlass.range_constexpr(cute.size({ttr_rout})):\n"
                f"    if {guard}:\n"
                f"        {d_name}[{coord}[0], {coord}[1]] = {ttr_rout}[_st_d]"
            )
            if tma_n and logical_full_n > bn:
                direct = (
                    f"if {n_tile_coord_expr} == cutlass.Int32({tma_n // bn}):\n"
                    + textwrap.indent(direct, "    ")
                )
            lines.append(direct)
        if not use_tma:
            return
        r2s_copy_stmt = (
            f"for _st_pj in cutlass.range_constexpr({store_epi_tile_n}):\n"
            f"    {smem_d}[{value.epi_tidx}, cutlass.Int32(_st_pj), {c_buf}] = {ttr_rout}[_st_pj]"
            if is_half_width_store
            else f"cute.copy({r2s}, {trs_rd}, {trs_sd}[(None, None, None, {c_buf})])"
        )
        lines.extend(
            [
                f"{c_buf} = {c_stage_idx} % cutlass.Int32({c_stages})",
                f"{epi_bar}.arrive_and_wait()",
                # Every thread has read this subtile of a staged matrix.
                *(
                    row_stage.refill(sub_var)
                    if row_stage is not None and sub_var == "_st_s2"
                    else ()
                ),
                r2s_copy_stmt,
                "cute.arch.fence_proxy(kind='async.shared', space='cta')",
                f"{epi_bar}.arrive_and_wait()",
                (
                    f"if {epi_warp0}:\n"
                    f"    cute.copy({tma_d_atom}, {bsg_sd}[(None, {c_buf})], "
                    f"{bsg_gd}[(None, cutlass.Int32({sub_var}))])\n"
                    f"    {c_pipe}.producer_commit()"
                ),
                f"{c_stage_idx} = {c_stage_idx} + cutlass.Int32(1)",
            ]
        )

    def _emit_load_acc_leaves(
        dst_lines: list[str], tag: str
    ) -> dict[torch.fx.Node, str]:
        if plan.paired_even_odd:
            assert plan.partner_acc_root is not None
            ae = df.new_var(f"tcgen05_st_ae{tag}")
            ao = df.new_var(f"tcgen05_st_ao{tag}")
            dst_lines.extend(
                [
                    f"{ae} = cute.make_tensor({ttr_racc}.iterator, cute.make_layout(({half_n_var},), stride=(2,))).load()",
                    f"{ao} = cute.make_tensor({ttr_racc}.iterator + 1, cute.make_layout(({half_n_var},), stride=(2,))).load()",
                ]
            )
            return {acc_root: ae, plan.partner_acc_root: ao}
        a = df.new_var(f"tcgen05_st_acc{tag}")
        dst_lines.append(f"{a} = {ttr_racc}.load()")
        return {acc_root: a}

    if plan.is_subgroup_only:
        # ---- PATH A: Single-Pass Sub-Group Epilogue (MXFP8 / NVFP4 / GroupNorm) ----
        assert plan.subgroup_width is not None
        g_width = plan.subgroup_width
        groups_per_sub_expr = f"cutlass.const_expr({sub_n_var} // {g_width})"
        sf_store = next((s for s in plan.stores if s.kind == "sf_plain"), None)
        sub_lines: list[str] = []
        if use_tma:
            sub_lines.append(f"if {epi_warp0}:\n    {c_pipe}.producer_acquire()")
        sub_lines.extend(
            [
                f"{sub_coords_var} = {ttr_cc}[(None, None, None, cutlass.Int32(_st_s))]",
                f"cute.copy({t2r}, {ttr_tacc}[(None, None, None, cutlass.Int32(_st_s))], {ttr_racc})",
                (
                    f"if _st_s == {subtile_count_var} - 1:\n"
                    "    cute.arch.fence_view_async_tmem_load()\n"
                    "    with cute.arch.elect_one():\n"
                    f"        {acc_pipeline}.consumer_release({acc_state})"
                ),
            ]
        )
        # Load every column/rc_pair/tile_col_index aux used by EITHER Stage 1
        # OR Stage 2 once per subtile in deterministic dictionary order.
        sub_lines.extend(_subtile_aux_lines(s1_aux_nodes | s2_aux_nodes))
        acc_leaves_a = _emit_load_acc_leaves(sub_lines, "")
        s1_bound = emit_fx_dag(
            plan.stage1_dag,
            {**leaf_vars, **acc_leaves_a},
            df.new_var,
            sub_lines,
            prefix="tcgen05_st_s1",
        )
        # Per-group reduction + Stage 1b scalar math + SF store + Stage 2 quantize.
        g_elem = g_width // 2 if plan.paired_even_odd else g_width
        single_group_subtile = epi_tile_n == g_width
        groups_per_sub = epi_tile_n // g_width
        sf_coalesce_pack = 0
        sf_coalesce_dt = ""
        sf_tile_rmem = ""
        sf_per_tile = bn // g_width
        if (
            sf_store is not None
            and not col_guard_needed
            and sf_store.tensor.ndim == 2
            and isinstance(sf_store.tensor.stride(0), int)
            and isinstance(sf_store.tensor.stride(1), int)
            and int(sf_store.tensor.stride(1)) == 1
        ):
            sf_itemsize = sf_store.tensor.dtype.itemsize
            sf_s0 = int(sf_store.tensor.stride(0))
            if (
                sf_itemsize == 1
                and sf_per_tile % 4 == 0
                and sf_s0 % 4 == 0
                and cute_tensor_base_is_aligned(env, sf_store.tensor, 4)
            ):
                sf_coalesce_pack = 4
                sf_coalesce_dt = "cutlass.Uint32"
            elif (
                sf_itemsize == 4
                and sf_per_tile % 2 == 0
                and sf_s0 % 2 == 0
                and cute_tensor_base_is_aligned(env, sf_store.tensor, 8)
            ):
                sf_coalesce_pack = 2
                sf_coalesce_dt = "cutlass.Uint64"
            if sf_coalesce_pack > 0:
                sf_tile_rmem = df.new_var("tcgen05_st_sf_r")
                body_lines.append(
                    f"{sf_tile_rmem} = cute.make_rmem_tensor(({sf_per_tile},), {_cutlass_dtype(sf_store.tensor.dtype)})"
                )
        _red_op_map = {
            "amax": "cute.ReductionOp.MAX",
            "amin": "cute.ReductionOp.MIN",
            "sum": "cute.ReductionOp.ADD",
        }
        grp_lines: list[str] = []
        red_bound: dict[torch.fx.Node, str] = {**leaf_vars, **acc_leaves_a}
        for r in plan.reductions:
            rv = df.new_var("tcgen05_st_gred")
            src_v = s1_bound[r.input_node]
            if single_group_subtile and not col_guard_needed and r.op in _red_op_map:
                grp_lines.append(
                    f"{rv} = {src_v}.reduce({_red_op_map[r.op]}, {float_literal(r.identity)}, 0)"
                )
            elif (
                not single_group_subtile
                and r.op in ("amax", "amin")
                and g_elem % 4 == 0
            ):
                # 4-way associative tree for fmax/fmin breaks the serial
                # dependency chain across each group (IEEE-exact since fmax/fmin
                # is associative and nan=True propagates NaNs symmetrically).
                if len(plan.reductions) == 1:
                    r_tmp = tmp_rmem
                else:
                    r_tmp = df.new_var("tcgen05_st_rtmp")
                    r_shape = (
                        f"({half_n_var},)"
                        if plan.paired_even_odd
                        else f"{ttr_racc}.shape"
                    )
                    prelude_lines.append(
                        f"{r_tmp} = cute.make_rmem_tensor({r_shape}, cutlass.Float32)"
                    )
                sub_lines.append(f"{r_tmp}.store({src_v})")
                id_lit = f"cutlass.Float32({float_literal(r.identity)})"
                t0, t1, t2, t3 = (
                    df.new_var("tcgen05_st_t0"),
                    df.new_var("tcgen05_st_t1"),
                    df.new_var("tcgen05_st_t2"),
                    df.new_var("tcgen05_st_t3"),
                )
                b_expr = f"_st_g * {g_elem} + _st_gi * 4"
                grp_lines.extend(
                    [
                        f"{t0} = {id_lit}",
                        f"{t1} = {id_lit}",
                        f"{t2} = {id_lit}",
                        f"{t3} = {id_lit}",
                        (
                            f"for _st_gi in cutlass.range_constexpr({g_elem // 4}):\n"
                            f"    {t0} = {_combine_scalar(r.op, t0, f'{r_tmp}[{b_expr}]')}\n"
                            f"    {t1} = {_combine_scalar(r.op, t1, f'{r_tmp}[{b_expr} + 1]')}\n"
                            f"    {t2} = {_combine_scalar(r.op, t2, f'{r_tmp}[{b_expr} + 2]')}\n"
                            f"    {t3} = {_combine_scalar(r.op, t3, f'{r_tmp}[{b_expr} + 3]')}"
                        ),
                        f"{rv} = {_combine_scalar(r.op, _combine_scalar(r.op, t0, t1), _combine_scalar(r.op, t2, t3))}",
                    ]
                )
            else:
                g_base_expr = "0" if single_group_subtile else f"_st_g * {g_elem}"
                grp_lines.extend(
                    [
                        f"{rv} = cutlass.Float32({float_literal(r.identity)})",
                        f"{tmp_rmem}.store({src_v})",
                        (
                            f"for _st_gi in cutlass.range_constexpr({g_elem}):\n"
                            f"    {rv} = {_combine_scalar(r.op, rv, f'{tmp_rmem}[{g_base_expr} + _st_gi]')}"
                        ),
                    ]
                )
            if r.is_mean:
                grp_lines.append(
                    f"{rv} = {rv} * cutlass.Float32({float_literal(1.0 / g_elem)})"
                )
            red_bound[r.node] = _reduction_result(r.node, rv)
        if plan.stage1b_dag is not None:
            s1b_bound = emit_fx_dag(
                plan.stage1b_dag,
                red_bound,
                df.new_var,
                grp_lines,
                prefix="tcgen05_st_s1b",
            )
        else:
            s1b_bound = red_bound
        if sf_store is not None:
            sf_tname = df.tensor_arg(sf_store.tensor).name
            sf_v = _scalar_store_value(plan, sf_store, s1b_bound)
            if sf_coalesce_pack > 0:
                sf_local_idx = (
                    "cutlass.Int32(_st_s)"
                    if single_group_subtile
                    else f"cutlass.Int32(_st_s) * cutlass.Int32({groups_per_sub}) + cutlass.Int32(_st_g)"
                )
                grp_lines.append(f"{sf_tile_rmem}[{sf_local_idx}] = {sf_v}")
            else:
                sf_col = (
                    f"{n_off} // cutlass.Int32({g_elem}) + cutlass.Int32(_st_s)"
                    if single_group_subtile
                    else (
                        f"{n_off} // cutlass.Int32({g_elem}) + "
                        f"cutlass.Int32(_st_s) * cutlass.Int32({groups_per_sub_expr}) + cutlass.Int32(_st_g)"
                    )
                )
                sf_cols_total = plan.n_size // g_elem
                sf_guard = (
                    f"{row_var} < cutlass.Int32({plan.m_size}) and {sf_col} < cutlass.Int32({sf_cols_total})"
                    if col_guard_needed
                    else f"{row_var} < cutlass.Int32({plan.m_size})"
                )
                grp_lines.append(
                    f"if {sf_guard}:\n    {sf_tname}[{row_var}, {sf_col}] = {sf_v}"
                )
        s1b_only_nodes = {n for n in s1b_bound if n not in s1_bound}
        hoist_s2_vec = (
            not is_fp4_e2m1
            and not single_group_subtile
            and tile_store is not None
            and tile_store.stage_index == 2
            and not is_half_width_store
            and plan.stage2_dag is not None
            and stage2_safe_for_vector_s1b(plan.stage2_dag, s1b_only_nodes)
        )
        if is_fp4_e2m1:
            assert plan.e2m1_pair_inputs is not None
            assert plan.stage2_dag is not None
            ve_node, vo_node = plan.e2m1_pair_inputs
            # Collect per-group Stage-1b scalar leaves consumed by stage2_dag
            # into half-width register vectors so Stage 2 runs ONCE vectorized
            # across all groups of the subtile, then lowers directly to
            # Blackwell native Float4E2M1FN (cvt.rn.satfinite.e2m1x2.f32).
            s2_input_nodes = {
                inp for step in plan.stage2_dag.steps for inp in step.input_nodes
            } | {ve_node, vo_node}
            s1b_scalar_vecs: dict[torch.fx.Node, str] = {}
            for s1b_node, s1b_var in s1b_bound.items():
                if s1b_node in s2_input_nodes and s1b_node not in s1_bound:
                    s1b_dt = _cutlass_dtype(_stage1b_dtype(plan, s1b_node))
                    v_arr = df.new_var("tcgen05_st_s1b_v")
                    s1b_scalar_vecs[s1b_node] = v_arr
                    sub_lines.append(
                        f"{v_arr} = cute.make_rmem_tensor(({half_n_var},), {s1b_dt})"
                    )
                    g_base = "0" if single_group_subtile else f"_st_g * {g_elem}"
                    grp_lines.append(
                        f"for _st_vj in cutlass.range_constexpr({g_elem}):\n"
                        f"    {v_arr}[{g_base} + _st_vj] = {s1b_var}"
                    )
            if single_group_subtile:
                sub_lines.extend(grp_lines)
            else:
                sub_lines.append(
                    f"for _st_g in cutlass.range_constexpr({groups_per_sub_expr}):\n"
                    + textwrap.indent("\n".join(grp_lines), "    ")
                )
            s2_env: dict[torch.fx.Node, str] = {**s1_bound, **s1b_bound}
            for s1b_node, v_arr in s1b_scalar_vecs.items():
                v_ssa = df.new_var("tcgen05_st_s1b_l")
                sub_lines.append(f"{v_ssa} = {v_arr}.load()")
                s2_env[s1b_node] = v_ssa
            s2_bound = emit_fx_dag(
                plan.stage2_dag,
                s2_env,
                df.new_var,
                sub_lines,
                prefix="tcgen05_st_s2",
            )
            fp4_u32 = df.new_var("tcgen05_st_fp4_u32")
            ve_v = s2_bound[ve_node]
            vo_v = s2_bound[vo_node]
            sub_lines.extend(
                [
                    f"cute.make_tensor({bq_y}.iterator, cute.make_layout(({half_n_var},), stride=(2,))).store(cute.where({ve_v} == {ve_v}, {ve_v}, cute.full_like({ve_v}, 0.0)))",
                    f"cute.make_tensor({bq_y}.iterator + 1, cute.make_layout(({half_n_var},), stride=(2,))).store(cute.where({vo_v} == {vo_v}, {vo_v}, cute.full_like({vo_v}, 0.0)))",
                    f"{ttr_rout}.store({bq_y}.load().to(cutlass.Float4E2M1FN))",
                    f"{fp4_u32} = cute.recast_tensor({ttr_rout}, cutlass.Uint32)",
                    (
                        f"for _st_fw_i in cutlass.range_constexpr(cute.size({fp4_u32})):\n"
                        f"    _st_fw = {fp4_u32}[_st_fw_i]\n"
                        "    _st_nz = ((_st_fw & cutlass.Uint32(0x77777777)) + cutlass.Uint32(0x77777777)) & cutlass.Uint32(0x88888888)\n"
                        f"    {fp4_u32}[_st_fw_i] = _st_fw ^ (_st_fw & (~_st_nz) & cutlass.Uint32(0x88888888))"
                    ),
                ]
            )
        elif hoist_s2_vec:
            assert tile_store is not None and plan.stage2_dag is not None
            s2_input_nodes = {
                inp for step in plan.stage2_dag.steps for inp in step.input_nodes
            } | {tile_store.value_node}
            rcp_s1b_nodes: set[torch.fx.Node] = set()
            rcp_div_nodes: set[torch.fx.Node] = set()
            if env.settings.fast_math:
                for cand in s1b_only_nodes:
                    if cand not in s2_input_nodes or cand is tile_store.value_node:
                        continue
                    if _stage1b_dtype(plan, cand) is not torch.float32:
                        continue
                    div_steps = []
                    only_div_denom = True
                    for st in plan.stage2_dag.steps:
                        if st.program is None:
                            continue
                        resolved = [
                            plan.stage2_dag.aliases.get(inp, inp)
                            for inp in st.input_nodes
                        ]
                        if cand not in resolved:
                            continue
                        if (
                            st.node.target is torch.ops.aten.div.Tensor
                            and len(resolved) == 2
                            and resolved[1] is cand
                            and resolved[0] is not cand
                            and isinstance(
                                (st_val := st.node.meta.get("val")), torch.Tensor
                            )
                            and st_val.dtype is torch.float32
                            and st.program.result_dtype is torch.float32
                        ):
                            div_steps.append(st.node)
                        else:
                            only_div_denom = False
                            break
                    if only_div_denom and div_steps:
                        rcp_s1b_nodes.add(cand)
                        rcp_div_nodes.update(div_steps)
            s1b_scalar_vecs = {}
            for s1b_node, s1b_var in s1b_bound.items():
                if s1b_node in s2_input_nodes and s1b_node not in s1_bound:
                    s1b_dt = _cutlass_dtype(_stage1b_dtype(plan, s1b_node))
                    v_arr = df.new_var("tcgen05_st_s1b_v")
                    s1b_scalar_vecs[s1b_node] = v_arr
                    sub_lines.append(
                        f"{v_arr} = cute.make_rmem_tensor({ttr_racc}.shape, {s1b_dt})"
                    )
                    bcast_val = (
                        f"(cutlass.Float32(1.0) / ({s1b_var}))"
                        if s1b_node in rcp_s1b_nodes
                        else s1b_var
                    )
                    grp_lines.append(
                        f"for _st_vj in cutlass.range_constexpr({g_elem}):\n"
                        f"    {v_arr}[_st_g * {g_elem} + _st_vj] = {bcast_val}"
                    )
            sub_lines.append(
                f"for _st_g in cutlass.range_constexpr({groups_per_sub_expr}):\n"
                + textwrap.indent("\n".join(grp_lines), "    ")
            )
            s2_env = {**s1_bound, **s1b_bound}
            for s1b_node, v_arr in s1b_scalar_vecs.items():
                v_ssa = df.new_var("tcgen05_st_s1b_l")
                sub_lines.append(f"{v_ssa} = {v_arr}.load()")
                s2_env[s1b_node] = v_ssa
            s2_bound = emit_fx_dag(
                plan.stage2_dag,
                s2_env,
                df.new_var,
                sub_lines,
                prefix="tcgen05_st_s2",
                rcp_div_nodes=frozenset(rcp_div_nodes),
            )
            q_v = s2_bound[tile_store.value_node]
            q_spec = plan.stage2_dag.output_specs[tile_store.value_node]
            q_out = (
                f"({q_v}).to({tile_dtype_str})"
                if q_spec.actual_dtype != tile_store.tensor.dtype
                else q_v
            )
            sub_lines.append(f"{ttr_rout}.store({q_out})")
        else:
            if tile_store is not None:
                if tile_store.stage_index == 2:
                    assert plan.stage2_dag is not None
                    s2_bound = emit_fx_dag(
                        plan.stage2_dag,
                        {**s1_bound, **s1b_bound},
                        df.new_var,
                        grp_lines,
                        prefix="tcgen05_st_s2",
                    )
                    q_v = s2_bound[tile_store.value_node]
                    q_spec = plan.stage2_dag.output_specs[tile_store.value_node]
                else:
                    q_v = s1_bound[tile_store.value_node]
                    q_spec = plan.stage1_dag.output_specs[tile_store.value_node]
                if is_nibble_pack:
                    q_tmp = df.new_var("tcgen05_st_qtmp")
                    q_dt_s = _cutlass_dtype(q_spec.actual_dtype)
                    g_off_expr = "0" if single_group_subtile else f"_st_g * {g_width}"
                    o_off_expr = (
                        "0" if single_group_subtile else f"_st_g * {g_width // 2}"
                    )
                    grp_lines.extend(
                        [
                            f"{q_tmp} = cute.make_rmem_tensor({ttr_racc}.shape, {q_dt_s})",
                            f"{q_tmp}.store({q_v})",
                            (
                                f"for _st_gi in cutlass.range_constexpr({g_width // 2}):\n"
                                f"    _np_lo = cutlass.Int32({q_tmp}[{g_off_expr} + 2 * _st_gi])\n"
                                f"    _np_hi = cutlass.Int32({q_tmp}[{g_off_expr} + 2 * _st_gi + 1]) << cutlass.Int32(4)\n"
                                f"    {ttr_rout}[{o_off_expr} + _st_gi] = cutlass.Uint8((_np_lo + _np_hi) & cutlass.Int32(255))"
                            ),
                        ]
                    )
                else:
                    q_out = (
                        f"({q_v}).to({tile_dtype_str})"
                        if q_spec.actual_dtype != tile_store.tensor.dtype
                        else q_v
                    )
                    if single_group_subtile:
                        grp_lines.append(f"{ttr_rout}.store({q_out})")
                    else:
                        q_tmp = df.new_var("tcgen05_st_qtmp")
                        grp_lines.extend(
                            [
                                f"{q_tmp} = cute.make_rmem_tensor({ttr_rout}.shape, {tile_dtype_str})",
                                f"{q_tmp}.store({q_out})",
                                (
                                    f"for _st_gi in cutlass.range_constexpr({g_elem}):\n"
                                    f"    {ttr_rout}[_st_g * {g_elem} + _st_gi] = {q_tmp}[_st_g * {g_elem} + _st_gi]"
                                ),
                            ]
                        )
            if single_group_subtile:
                sub_lines.extend(grp_lines)
            else:
                sub_lines.append(
                    f"for _st_g in cutlass.range_constexpr({groups_per_sub_expr}):\n"
                    + textwrap.indent("\n".join(grp_lines), "    ")
                )
        if tile_store is not None:
            _store_subtile(sub_lines, "_st_s")
        body_lines.append(
            f"for _st_s in cutlass.range({subtile_count_var}):\n"
            + textwrap.indent("\n".join(sub_lines), "    ")
        )
        if sf_store is not None and sf_coalesce_pack > 0:
            sf_tname = df.tensor_arg(sf_store.tensor).name
            sf_vec_r = df.new_var("tcgen05_st_sf_v")
            sf_ptr = df.new_var("tcgen05_st_sf_ptr")
            sf_s0_w = int(sf_store.tensor.stride(0)) // sf_coalesce_pack
            sf_words = sf_per_tile // sf_coalesce_pack
            body_lines.extend(
                [
                    f"{sf_vec_r} = cute.recast_tensor({sf_tile_rmem}, {sf_coalesce_dt})",
                    (
                        f"if {row_var} < cutlass.Int32({plan.m_size}):\n"
                        f"    {sf_ptr} = cute.recast_ptr({sf_tname}.iterator, dtype={sf_coalesce_dt}) + "
                        f"cutlass.Int32({row_var}) * cutlass.Int32({sf_s0_w}) + "
                        f"({n_off}) // cutlass.Int32({g_elem * sf_coalesce_pack})\n"
                        f"    for _st_sfw in cutlass.range_constexpr({sf_words}):\n"
                        f"        ({sf_ptr} + cutlass.Int32(_st_sfw)).store({sf_vec_r}[_st_sfw])"
                    ),
                ]
            )
    else:
        # ---- PATH B: Full-Row Online Single-Pass OR Two-Pass Epilogue ----
        # Multi-strip widening is driven strictly by the explicit ``per_strip_128``
        # ``tile_factor`` descriptor (never inferred from output buffer shape).
        strip_count = 1
        logical_strip_n = bn
        if (
            tf is not None
            and tf.mode == "per_strip_128"
            and plan.n_block_id is not None
            and tf.block_id == plan.n_block_id
            and not plan.needs_second_tmem_pass
            and any(s.kind == "partial_row" for s in plan.stores)
            and all(s.kind in ("tile_tma", "partial_row") for s in plan.stores)
            and bn > tf.logical_size
            and bn % tf.logical_size == 0
            and (bn // epi_tile_n) % (bn // tf.logical_size) == 0
        ):
            strip_count = bn // tf.logical_size
            logical_strip_n = tf.logical_size
            df.cute_state.tcgen05.tile_factor_applied = True
        elif is_head_pair and (bn // epi_tile_n) % (bn // logical_full_n) == 0:
            strip_count = bn // logical_full_n
            logical_strip_n = logical_full_n
            df.cute_state.tcgen05.tile_factor_applied = True

        # The variance of a LayerNorm reads the accumulator a second time:
        #     for s in cutlass.range(subtiles):
        #         cute.copy(t2r, acc[..., s], fragment)
        #         r0 = r0 + fragment.load().reduce(cute.ReductionOp.ADD, 0.0, 0)
        #     for s in cutlass.range(subtiles):
        #         cute.copy(t2r, acc[..., s], fragment)
        #         d = fragment.load() - r0 * 0.0078125
        #         r1 = r1 + (d * d).reduce(cute.ReductionOp.ADD, 0.0, 0)
        # The compiler unrolls both loops, drops the loads of the second and
        # keeps the columns of the first for it. With two groups of 128
        # columns it adds 435 stores to the stack, and 2816x2816x1664 takes
        # 38.6 us instead of 20.1 on GB300. Keep the loops when the scans of
        # one group exceed the register file. A single scan folds each
        # fragment as it arrives.
        scans = 1 + sum(
            r.input_dag is not None and r.op != "topk" and not r.synthetic
            for r in plan.reductions
        )
        held = logical_strip_n * scans if scans > 1 else 0
        unroll = ", unroll=1" if held > MAX_REGISTERS_PER_THREAD else ""

        if strip_count > 1 and ownership != "thread":
            # At BN=256, warp 0 and warp 2 read columns 0 and 128 in
            # the same subtile. Combining them would mix separate strips.
            raise exc.BackendUnsupported(
                "cute",
                "staged strip reductions require 128-row-per-CTA thread ownership",
            )

        pathb_lines: list[str] = []
        lse_by_sum = {p.sum_reduction_index: p for p in plan.online_lse_pairs}
        red_vars: list[str] = []
        tk_vals_by_red: dict[int, list[str]] = {}
        tk_idxs_by_red: dict[int, list[str]] = {}
        for i, r in enumerate(plan.reductions):
            rv = df.new_var(f"tcgen05_st_r{i}")
            red_vars.append(rv)
            if r.op == "topk":
                assert r.k_top is not None
                # The sorting networks work on 2, 4 or 8 entries.
                slots = range(next_power_of_2(r.k_top))
                tk_vs = [df.new_var(f"tcgen05_st_tkv_{i}_{j}") for j in slots]
                pathb_lines.extend(
                    f"{v_s} = cutlass.Int32(-2147483648)" for v_s in tk_vs
                )
                tk_vals_by_red[i] = tk_vs
                if not r.packed_key:
                    tk_is = [df.new_var(f"tcgen05_st_tki_{i}_{j}") for j in slots]
                    pathb_lines.extend(
                        f"{i_s} = cutlass.Int32({plan.n_size})" for i_s in tk_is
                    )
                    tk_idxs_by_red[i] = tk_is
            else:
                pathb_lines.append(
                    f"{rv} = cutlass.Float32({float_literal(r.identity)})"
                )

        p1_store = next(
            (s for s in plan.stores if s.stage_index == 1 and s.kind == "tile_tma"),
            None,
        )

        def _scan_start(*, stores: bool) -> list[str]:
            lines: list[str] = []
            if strip_count > 1:
                lines.append(
                    f"_st_s1 = _st_strip * cutlass.const_expr({subtile_count_var} // {strip_count}) + _st_ls"
                )
            if stores and use_tma:
                lines.append(f"if {epi_warp0}:\n    {c_pipe}.producer_acquire()")
            lines.extend(
                [
                    f"{sub_coords_var} = {ttr_cc}[(None, None, None, cutlass.Int32(_st_s1))]",
                    f"cute.copy({t2r}, {ttr_tacc}[(None, None, None, cutlass.Int32(_st_s1))], {ttr_racc})",
                ]
            )
            return lines

        def _scan(body: Callable[[bool], list[str]]) -> None:
            loop = (
                f"for _st_ls in cutlass.range(cutlass.const_expr({subtile_count_var} // {strip_count}){unroll}):\n"
                if strip_count > 1
                else f"for _st_s1 in cutlass.range({subtile_count_var}{unroll}):\n"
            )

            def scan(masked: bool) -> str:
                return loop + textwrap.indent("\n".join(body(masked)), "    ")

            if col_guard_needed and plan.n_size > bn and not plan.paired_even_odd:
                # 50257 columns fill 196 tiles of 256 and 81 columns of one
                # more. Compare the columns with 50257 there, not in all tiles:
                #     if offset + 256 <= 50257:
                #         for s in cutlass.range(subtiles): ...
                #     else:
                #         for s in cutlass.range(subtiles):
                #             valid[i] = columns[i][1] < 50257
                pathb_lines.append(
                    f"if {n_off} + cutlass.Int32({bn}) <= cutlass.Int32({plan.n_size}):\n"
                    + textwrap.indent(scan(False), "    ")
                    + "\nelse:\n"
                    + textwrap.indent(scan(True), "    ")
                )
            else:
                pathb_lines.append(scan(col_guard_needed))

        def _fold(
            lines: list[str], red: EpilogueReduction, x: str, rv: str, masked: bool
        ) -> None:
            if not masked and red.op in _RED_OP_MAP:
                part = f"{x}.reduce({_RED_OP_MAP[red.op]}, {float_literal(red.identity)}, 0)"
                lines.append(f"{rv} = {_combine_scalar(red.op, rv, part)}")
            else:
                _emit_scalar_tree_fold(
                    lines,
                    op=red.op,
                    frag_var=x,
                    partial_var=rv,
                    tmp_rmem=tmp_rmem,
                    col_mask_expr=(sub_coords_var, plan.n_size, red.identity)
                    if masked
                    else None,
                )

        fast_math_flag = "True" if env.settings.fast_math else "False"

        def _first_pass(masked: bool) -> list[str]:
            p1_lines = _scan_start(stores=p1_store is not None)
            if not plan.needs_second_tmem_pass:
                p1_lines.append(
                    f"if _st_s1 == {subtile_count_var} - 1:\n"
                    "    cute.arch.fence_view_async_tmem_load()\n"
                    "    with cute.arch.elect_one():\n"
                    f"        {acc_pipeline}.consumer_release({acc_state})"
                )
            p1_lines.extend(_subtile_aux_lines(s1_aux_nodes, masked=masked))
            acc_leaves1 = _emit_load_acc_leaves(p1_lines, "1")
            acc_ssa1 = acc_leaves1[acc_root]
            p1_bypass_src, p1_sole_user = _terminal_float_cast_bypass(p1_store)
            p1_skip_cast = (
                frozenset({p1_store.value_node})
                if (p1_store is not None and p1_bypass_src is not None and p1_sole_user)
                else frozenset()
            )
            s1_bound = emit_fx_dag(
                plan.stage1_dag,
                {**leaf_vars, **acc_leaves1},
                df.new_var,
                p1_lines,
                prefix="tcgen05_st_p1",
                skip_nodes=p1_skip_cast,
            )
            if p1_store is not None:
                p1_spec = plan.stage1_dag.output_specs[p1_store.value_node]
                if p1_bypass_src is not None and p1_bypass_src in s1_bound:
                    p1_val_ssa = s1_bound[p1_bypass_src]
                    p1_needs_cast = True
                else:
                    p1_val_ssa = s1_bound[p1_store.value_node]
                    p1_needs_cast = p1_spec.actual_dtype != p1_store.tensor.dtype
                p1_out = (
                    f"({p1_val_ssa}).to({tile_dtype_str})"
                    if p1_needs_cast
                    else p1_val_ssa
                )
                p1_lines.append(f"{ttr_rout}.store({p1_out})")
                _store_subtile(p1_lines, "_st_s1")
            # Fold Stage-1 reductions + single-pass online LSE + register top-k.
            lse_max_handled: set[int] = set()
            for pair in plan.online_lse_pairs:
                m_var = red_vars[pair.max_reduction_index]
                l_var = red_vars[pair.sum_reduction_index]
                x_var = s1_bound.get(pair.input_node, acc_ssa1)
                sub_m = df.new_var("tcgen05_st_lse_sm")
                new_m = df.new_var("tcgen05_st_lse_nm")
                msub_v = df.new_var("tcgen05_st_lse_msub")
                scale_m = df.new_var("tcgen05_st_lse_sc")
                exp_op = "cute.math.exp2" if pair.uses_exp2 else "cute.math.exp"
                if masked:
                    # Mask before both reductions. exp(-inf - m) contributes
                    # zero, including when the whole subtile is -inf and the
                    # subtraction below uses zero for m.
                    valid = df.new_var("tcgen05_st_lse_valid")
                    masked_x = df.new_var("tcgen05_st_lse_input")
                    p1_lines.extend(
                        [
                            f"{valid} = cute.make_rmem_tensor({tmp_rmem}.shape, cutlass.Boolean)",
                            (
                                f"for _st_ri in cutlass.range_constexpr(cute.size({valid})):\n"
                                f"    {valid}[_st_ri] = {sub_coords_var}[_st_ri][1] < cutlass.Int32({plan.n_size})"
                            ),
                            f"{masked_x} = cute.where({valid}.load(), {x_var}, -float('inf'))",
                        ]
                    )
                    x_var = masked_x
                p1_lines.extend(
                    [
                        f"{sub_m} = {x_var}.reduce(cute.ReductionOp.MAX, -float('inf'), 0)",
                        f"{new_m} = cute.arch.fmax({m_var}, {sub_m}, nan=True)",
                        f"{msub_v} = cutlass.select_({new_m} == cutlass.Float32(-float('inf')), cutlass.Float32(0.0), {new_m})",
                        f"{scale_m} = {exp_op}({m_var} - {msub_v}, fastmath={fast_math_flag})",
                        f"{m_var} = {new_m}",
                    ]
                )
                exp_frag = df.new_var("tcgen05_st_lse_e")
                p1_lines.append(
                    f"{exp_frag} = {exp_op}({x_var} - {msub_v}, fastmath={fast_math_flag})"
                )
                # Sum each fragment before adding it to the running total.
                # A serial FP32 sum of [1, exp(-17), ...] loses every tail term.
                p1_lines.extend(
                    [
                        f"{tmp_rmem}.store({exp_frag})",
                        f"_st_terms = cute.size({tmp_rmem})",
                        (
                            "for _st_level in cutlass.range_constexpr((_st_terms - 1).bit_length()):\n"
                            "    _st_step = 1 << _st_level\n"
                            "    for _st_ri in cutlass.range_constexpr(0, _st_terms - _st_step, 2 * _st_step):\n"
                            f"        {tmp_rmem}[_st_ri] = {tmp_rmem}[_st_ri] + {tmp_rmem}[_st_ri + _st_step]"
                        ),
                        f"{l_var} = {l_var} * {scale_m} + {tmp_rmem}[0]",
                    ]
                )
                lse_max_handled.add(pair.max_reduction_index)

            for i, r in enumerate(plan.reductions):
                if i in lse_max_handled or i in lse_by_sum:
                    continue
                if r.op == "topk":
                    assert r.k_top is not None
                    x_var = s1_bound.get(r.input_node, acc_ssa1)
                    x_spec = plan.stage1_dag.output_specs.get(r.input_node)
                    if x_spec is not None and x_spec.actual_dtype != torch.float32:
                        x_var = f"({x_var}).to(cutlass.Float32)"
                    keys, columns = tk_vals_by_red[i], tk_idxs_by_red.get(i, [])
                    p1_lines.extend(
                        [
                            f"{tmp_rmem}.store({x_var})",
                            (
                                f"{_names([*keys, *columns])} = _cute_topk_insert("
                                f"({_names(keys)}), ({_names(columns)}), {tmp_rmem}, "
                                f"{sub_coords_var}, {plan.n_size}, "
                                f"padded={masked}, nans={not r.softmax_fused})"
                            ),
                        ]
                    )
                elif r.input_dag is None:
                    _fold(p1_lines, r, s1_bound[r.input_node], red_vars[i], masked)
            return p1_lines

        _scan(_first_pass)

        # Warp-pair SMEM exchange (bm=128 2-CTA): warp w+2
        # hands its half-row partials to warp w, which combines them (including
        # rescaled online-LSE) and broadcasts back when Stage 2 re-reads TMEM.
        store_row_guard = f"{row_var} < cutlass.Int32({plan.m_size})"
        if ownership == "warp_pair":
            assert exchange
            wp_slot = df.new_var("tcgen05_st_wp_slot")
            wp_bar = df.new_var("tcgen05_st_wp_bar")
            warp = value.warp_idx
            pathb_lines.extend(
                [
                    f"{wp_bar} = cutlass.pipeline.NamedBarrier(barrier_id=cutlass.Int32({value.epilog_sync_barrier_id}), num_threads=cutlass.Int32(128))",
                    f"{wp_slot} = ({warp} % cutlass.Int32(2)) * cutlass.Int32(32) + cute.arch.lane_idx()",
                ]
            )
            store_row_guard = f"{warp} < cutlass.Int32(2) and {store_row_guard}"
        elif ownership == "lanes":
            # With ld.16x64b the column parity is lane bit 1. Both lanes
            # need the result in pass 2, but only one writes the row.
            store_row_guard = f"(cute.arch.lane_idx() & cutlass.Int32(2)) == cutlass.Int32(0) and {store_row_guard}"

        def _read_peer_values(local: list[str]) -> list[str]:
            # The other half of a row belongs to lane ^ 2 or warp w+2.
            # Take all the inputs before combining into any local register.
            if ownership == "lanes":
                peers = [df.new_var("tcgen05_st_peer") for _ in local]
                for peer, v in zip(peers, local, strict=True):
                    pathb_lines.append(
                        f"{peer} = cute.arch.shuffle_sync_bfly({v}, offset=2)"
                    )
                return peers
            slots = [
                f"{exchange}[{wp_slot} + cutlass.Int32({64 * slot})]"
                for slot in range(len(local))
            ]
            pathb_lines.extend(
                [
                    f"if {warp} >= cutlass.Int32(2):\n"
                    + "\n".join(
                        f"    {slot} = {v}"
                        for slot, v in zip(slots, local, strict=True)
                    ),
                    f"{wp_bar}.arrive_and_wait()",
                ]
            )
            return slots

        def _exchange(scalar_red_indices: list[int]) -> None:
            if not scalar_red_indices or ownership == "thread":
                return
            lse_pairs_by_max: dict[int, list[OnlineLsePair]] = {}
            for pair in plan.online_lse_pairs:
                lse_pairs_by_max.setdefault(pair.max_reduction_index, []).append(pair)
            other_half = _read_peer_values([red_vars[i] for i in scalar_red_indices])
            peers = dict(zip(scalar_red_indices, other_half, strict=True))
            lse_done: set[int] = set()
            for m_i, pairs in lse_pairs_by_max.items():
                if m_i not in peers:
                    continue
                m_v = red_vars[m_i]
                om = peers[m_i]
                nm = df.new_var("tcgen05_st_wp_nm")
                msub = df.new_var("tcgen05_st_wp_msub")
                pathb_lines.extend(
                    [
                        f"{nm} = cute.arch.fmax({m_v}, {om}, nan=True)",
                        f"{msub} = cutlass.select_({nm} == cutlass.Float32(-float('inf')), cutlass.Float32(0.0), {nm})",
                    ]
                )
                for pair in pairs:
                    l_i = pair.sum_reduction_index
                    l_v = red_vars[l_i]
                    ol = peers[l_i]
                    exp_op = "cute.math.exp2" if pair.uses_exp2 else "cute.math.exp"
                    pathb_lines.append(
                        f"{l_v} = {l_v} * {exp_op}({m_v} - {msub}, fastmath={fast_math_flag}) "
                        f"+ {ol} * {exp_op}({om} - {msub}, fastmath={fast_math_flag})"
                    )
                    if ownership == "lanes" and plan.needs_second_tmem_pass:
                        # The two FMA orders may round differently. Read the
                        # same sum for the odd and even columns in pass 2.
                        pathb_lines.append(
                            f"{l_v} = cute.arch.shuffle_sync({l_v}, cute.arch.lane_idx() & cutlass.Int32(29))"
                        )
                    lse_done.add(l_i)
                pathb_lines.append(f"{m_v} = {nm}")
                lse_done.add(m_i)
            for r_i in scalar_red_indices:
                if r_i in lse_done:
                    continue
                other = peers[r_i]
                pathb_lines.append(
                    f"{red_vars[r_i]} = {_combine_scalar(plan.reductions[r_i].op, red_vars[r_i], other)}"
                )
            if ownership == "warp_pair":
                if plan.needs_second_tmem_pass:
                    # Broadcast combined reductions back from warp w to warp w+2
                    # so all 4 warps hold identical Stage-1b values during Pass 2.
                    pathb_lines.extend(
                        [
                            f"{wp_bar}.arrive_and_wait()",
                            f"if {warp} < cutlass.Int32(2):\n"
                            + "\n".join(
                                f"    {exchange}[{wp_slot} + cutlass.Int32({64 * slot_i})] = {red_vars[r_i]}"
                                for slot_i, r_i in enumerate(scalar_red_indices)
                            ),
                            f"{wp_bar}.arrive_and_wait()",
                            f"if {warp} >= cutlass.Int32(2):\n"
                            + "\n".join(
                                f"    {red_vars[r_i]} = {exchange}[{wp_slot} + cutlass.Int32({64 * slot_i})]"
                                for slot_i, r_i in enumerate(scalar_red_indices)
                            ),
                        ]
                    )
                # Do not let the next tile overwrite an exchange still being read.
                pathb_lines.append(f"{wp_bar}.arrive_and_wait()")

        _exchange(
            [
                i
                for i, r in enumerate(plan.reductions)
                if r.op != "topk" and r.input_dag is None
            ]
        )

        def _merge_topk(i: int, vals: list[str]) -> None:
            # Each winner of the full row must win in its half. Reuse the
            # scalar exchange for the k keys and their columns, if apart.
            # Only the row owner stores the merged registers.
            k_top = plan.reductions[i].k_top
            columns = tk_idxs_by_red.get(i, [])
            local = [*vals[:k_top], *columns[:k_top]]
            if ownership == "warp_pair":
                # The shared-memory slots are Float32.
                local = [f"cutlass.Int32({v}).bitcast(cutlass.Float32)" for v in local]
            peers = _read_peer_values(local)
            if ownership == "warp_pair":
                peers = [f"{v}.bitcast(cutlass.Int32)" for v in peers]
            pathb_lines.append(
                f"{_names([*vals, *columns])} = _cute_topk_merge("
                f"({_names(vals)}), ({_names(columns)}), "
                f"({_names(peers[:k_top])}), ({_names(peers[k_top:])}))"
            )
            if ownership == "warp_pair":
                pathb_lines.append(f"{wp_bar}.arrive_and_wait()")

        if ownership != "thread":
            for i, vals in tk_vals_by_red.items():
                _merge_topk(i, vals)

        # Finalize online-LSE sum for rows where every element was -inf:
        # eager ``sum(exp(-inf - (-inf)))`` yields NaN, while mixed -inf +
        # finite rows stay finite from the guarded subtile update above.
        for pair in plan.online_lse_pairs:
            m_v = red_vars[pair.max_reduction_index]
            l_v = red_vars[pair.sum_reduction_index]
            pathb_lines.append(
                f"{l_v} = cutlass.select_({m_v} == cutlass.Float32(-float('inf')), cutlass.Float32(float('nan')), {l_v})"
            )

        # Row finish: mean divisors (active tile/strip width, including tail
        # tiles), Stage-1b scalar math, partial & top-k stores.
        row_red_bound: dict[torch.fx.Node, str] = dict(leaf_vars)
        strip_n_off = (
            f"({n_off} + cutlass.Int32(_st_strip) * cutlass.Int32({logical_strip_n}))"
            if strip_count > 1
            else n_off
        )
        for i, r in enumerate(plan.reductions):
            if r.op == "topk" or r.synthetic:
                continue
            if r.input_dag is not None:
                # Each fold sees the completed (and rounded) values of
                # earlier reductions in FX order, including an earlier mean.

                def _later_pass(
                    masked: bool, r: EpilogueReduction = r, rv: str = red_vars[i]
                ) -> list[str]:
                    assert r.input_dag is not None
                    lines = _scan_start(stores=False)
                    leaves = _dag_used_leaves(r.input_dag, subtile_aux_keys)
                    lines.extend(_subtile_aux_lines(leaves, masked=masked))
                    values = emit_fx_dag(
                        r.input_dag,
                        {**row_red_bound, **_emit_load_acc_leaves(lines, "reduction")},
                        df.new_var,
                        lines,
                        prefix="tcgen05_st_fold",
                    )
                    _fold(lines, r, values[r.input_node], rv, masked)
                    return lines

                _scan(_later_pass)
                _exchange([i])
            if r.is_mean:
                mean_w = (
                    logical_strip_n // 2 if plan.paired_even_odd else logical_strip_n
                )
                if col_guard_needed:
                    rem = df.new_var("tcgen05_st_mean_w")
                    pathb_lines.extend(
                        [
                            f"{rem} = cutlass.Int32({plan.n_size}) - ({strip_n_off})",
                            f"{rem} = cutlass.select_({rem} < cutlass.Int32({mean_w}), {rem}, cutlass.Int32({mean_w}))",
                            f"{red_vars[i]} = {red_vars[i]} / cutlass.Float32({rem})",
                        ]
                    )
                else:
                    pathb_lines.append(
                        f"{red_vars[i]} = {red_vars[i]} * cutlass.Float32({float_literal(1.0 / mean_w)})"
                    )
            row_red_bound[r.node] = _reduction_result(r.node, red_vars[i])

        if plan.stage1b_dag is not None:
            s1b_bound = emit_fx_dag(
                plan.stage1b_dag,
                row_red_bound,
                df.new_var,
                pathb_lines,
                prefix="tcgen05_st_s1b",
            )
        else:
            s1b_bound = row_red_bound

        # One environment per rank: v / (v.sum(-1, keepdim=True) + eps)
        # folds k registers once and divides k times.
        selected: dict[int, tuple[list[dict[torch.fx.Node, str]], list[str]]] = {}
        for i, vals in tk_vals_by_red.items():
            r = plan.reductions[i]
            assert r.value_dag is not None and r.k_top is not None
            columns = tk_idxs_by_red.get(i, [])[: r.k_top]
            ranks = []
            for key in vals[: r.k_top]:
                v_s = df.new_var(f"tcgen05_st_tkv_{i}")
                pathb_lines.append(
                    f"{v_s} = _cute_topk_value({key}, packed={r.packed_key})"
                )
                if r.packed_key:
                    i_s = df.new_var(f"tcgen05_st_tki_{i}")
                    pathb_lines.append(
                        f"{i_s} = cutlass.Int32(255) - ({key} & cutlass.Int32(255))"
                    )
                    columns.append(i_s)
                if r.probability is not None:
                    # topk(torch.softmax(acc, -1)) has no pointwise softmax.
                    assert r.softmax_lse_pair_index is not None
                    pair = plan.online_lse_pairs[r.softmax_lse_pair_index]
                    m_v = red_vars[pair.max_reduction_index]
                    l_v = red_vars[pair.sum_reduction_index]
                    x_s, v_s = v_s, df.new_var("tcgen05_st_tk_p")
                    pathb_lines.append(
                        f"{v_s} = cute.math.exp({x_s} - {m_v}, fastmath={fast_math_flag}) / {l_v}"
                    )
                picked = emit_fx_dag(
                    r.value_dag,
                    {**row_red_bound, r.probability or r.input_node: v_s},
                    df.new_var,
                    pathb_lines,
                    prefix="tcgen05_st_tk_p",
                )[cast("torch.fx.Node", r.node.args[0])]
                ranks.append(
                    {
                        **row_red_bound,
                        **{u: picked for u in r.node.users if u.args[1] == 0},
                    }
                )
            for fold in r.folds:
                ranks = [
                    emit_fx_dag(
                        fold.dag, rank, df.new_var, pathb_lines, prefix="tcgen05_st_tk"
                    )
                    for rank in ranks
                ]
                total = df.new_var(f"tcgen05_st_tk_r{fold.op}")
                parts = [rank[fold.input_node] for rank in ranks]
                fold_dtype = fold.node.meta["val"].dtype
                if fold_dtype.is_floating_point:
                    if not fold.input_node.meta["val"].dtype.is_floating_point:
                        # v.sum(-1, dtype=torch.float32) widens an INT32 v first.
                        parts = [f"cutlass.Float32({part})" for part in parts]
                    expr = parts[0]
                    for part in parts[1:]:
                        expr = _combine_scalar(fold.op, expr, part)
                    pathb_lines.append(f"{total} = {expr}")
                    total = _reduction_result(fold.node, total)
                else:
                    pathb_lines.extend(
                        _fold_integers(
                            total, fold.op, parts, _cutlass_dtype(fold_dtype)
                        )
                    )
                for rank in ranks:
                    rank[fold.node] = total
            if r.selection_dag is not None:
                ranks = [
                    emit_fx_dag(
                        r.selection_dag,
                        rank,
                        df.new_var,
                        pathb_lines,
                        prefix="tcgen05_st_tk",
                    )
                    for rank in ranks
                ]
            selected[i] = ranks, columns

        # Emit full-row, partial-row and top-k stores.
        for st in plan.stores:
            if st.kind in ("row", "partial_row"):
                tname = df.tensor_arg(st.tensor).name
                val_v = _scalar_store_value(plan, st, s1b_bound)
                if st.kind == "row":
                    assert strip_count == 1
                    pathb_lines.append(
                        f"if {store_row_guard}:\n    {tname}[{row_var}] = {val_v}"
                    )
                    continue
                if strip_count > 1:
                    col_expr = f"({n_off} // cutlass.Int32({logical_strip_n}) + cutlass.Int32(_st_strip))"
                    st_cols = int(st.tensor.shape[1])
                    logical_total_cols = (
                        plan.n_size + logical_strip_n - 1
                    ) // logical_strip_n
                    col_guard = (
                        f" and ({col_expr}) < cutlass.Int32({st_cols})"
                        if (col_guard_needed or st_cols < logical_total_cols)
                        and st_cols > 0
                        else ""
                    )
                else:
                    col_expr = f"{n_off} // cutlass.Int32({bn})"
                    col_guard = ""
                pathb_lines.append(
                    f"if {store_row_guard}{col_guard}:\n"
                    f"    {tname}[{row_var}, {col_expr}] = {val_v}"
                )
            elif st.kind in ("topk_values", "topk_indices"):
                assert st.topk_reduction_index is not None
                bound, columns = selected[st.topk_reduction_index]
                tname = df.tensor_arg(st.tensor).name
                out_vs = columns
                if st.kind == "topk_values":
                    dag = plan.reductions[st.topk_reduction_index].selection_dag
                    assert dag is not None
                    spec = dag.output_specs[st.value_node]
                    out_vs = [rank[st.value_node] for rank in bound]
                    if spec.actual_dtype != st.tensor.dtype:
                        dt_s = _cutlass_dtype(st.tensor.dtype)
                        out_vs = [f"{dt_s}({v})" for v in out_vs]
                if st.topk_columns == 0:
                    st_lines = [f"    {tname}[{row_var}] = {out_vs[0]}"]
                else:
                    st_lines = [
                        f"    {tname}[{row_var}, cutlass.Int32({k_i})] = {v_expr}"
                        for k_i, v_expr in enumerate(out_vs[: st.topk_columns])
                    ]
                pathb_lines.append(f"if {store_row_guard}:\n" + "\n".join(st_lines))

        # Pass 2 subtile loop (ONLY when ``needs_second_tmem_pass``). Placed
        # inside ``pathb_lines`` so ``head_pair`` (``strip_count > 1``) runs
        # Pass 1 -> Stage 1b -> Pass 2 per head while releasing TMEM only on
        # the final subtile of the final head (``_st_s2 == nsub - 1``).
        if plan.needs_second_tmem_pass and plan.stage2_dag is not None:
            p2_store = next(
                (s for s in plan.stores if s.stage_index == 2 and s.kind == "tile_tma"),
                None,
            )
            p2_paired_even = next(
                (
                    s
                    for s in plan.stores
                    if s.stage_index == 2
                    and s.kind == "paired_tile_tma"
                    and s.paired_slot == 0
                ),
                None,
            )
            p2_paired_odd = next(
                (
                    s
                    for s in plan.stores
                    if s.stage_index == 2
                    and s.kind == "paired_tile_tma"
                    and s.paired_slot == 1
                ),
                None,
            )
            has_p2_tma = p2_store is not None or (
                p2_paired_even is not None and p2_paired_odd is not None
            )
            p2_lines: list[str] = []
            if strip_count > 1:
                p2_lines.append(
                    f"_st_s2 = _st_strip * cutlass.const_expr({subtile_count_var} // {strip_count}) + _st_ls2"
                )
            if has_p2_tma and use_tma:
                p2_lines.append(f"if {epi_warp0}:\n    {c_pipe}.producer_acquire()")
            p2_lines.extend(
                [
                    f"{sub_coords_var} = {ttr_cc}[(None, None, None, cutlass.Int32(_st_s2))]",
                    f"cute.copy({t2r}, {ttr_tacc}[(None, None, None, cutlass.Int32(_st_s2))], {ttr_racc})",
                    (
                        f"if _st_s2 == {subtile_count_var} - 1:\n"
                        "    cute.arch.fence_view_async_tmem_load()\n"
                        "    with cute.arch.elect_one():\n"
                        f"        {acc_pipeline}.consumer_release({acc_state})"
                    ),
                ]
            )
            if row_stage is not None and row_stage.is_ring:
                p2_lines.extend(row_stage.wait(epi_bar))
            p2_lines.extend(_subtile_aux_lines(s2_aux_nodes))
            acc_leaves2 = _emit_load_acc_leaves(p2_lines, "2")
            p2_bypass_src, p2_sole_user = _terminal_float_cast_bypass(p2_store)
            pe_bypass_src, pe_sole_user = _terminal_float_cast_bypass(p2_paired_even)
            po_bypass_src, po_sole_user = _terminal_float_cast_bypass(p2_paired_odd)
            p2_skip_nodes: set[torch.fx.Node] = set()
            if p2_store is not None and p2_bypass_src is not None and p2_sole_user:
                p2_skip_nodes.add(p2_store.value_node)
            if (
                p2_paired_even is not None
                and pe_bypass_src is not None
                and pe_sole_user
            ):
                p2_skip_nodes.add(p2_paired_even.value_node)
            if p2_paired_odd is not None and po_bypass_src is not None and po_sole_user:
                p2_skip_nodes.add(p2_paired_odd.value_node)
            s2_bound = emit_fx_dag(
                plan.stage2_dag,
                {**leaf_vars, **s1b_bound, **acc_leaves2},
                df.new_var,
                p2_lines,
                prefix="tcgen05_st_p2",
                skip_nodes=frozenset(p2_skip_nodes),
            )
            if p2_store is not None:
                p2_spec = plan.stage2_dag.output_specs[p2_store.value_node]
                if p2_bypass_src is not None and p2_bypass_src in s2_bound:
                    p2_val_ssa = s2_bound[p2_bypass_src]
                    p2_needs_cast = True
                else:
                    p2_val_ssa = s2_bound[p2_store.value_node]
                    p2_needs_cast = p2_spec.actual_dtype != p2_store.tensor.dtype
                p2_out = (
                    f"({p2_val_ssa}).to({tile_dtype_str})"
                    if p2_needs_cast
                    else p2_val_ssa
                )
                p2_lines.append(f"{ttr_rout}.store({p2_out})")
                _store_subtile(p2_lines, "_st_s2")
            elif p2_paired_even is not None and p2_paired_odd is not None:
                if pe_bypass_src is not None and pe_bypass_src in s2_bound:
                    ye_cast = f"({s2_bound[pe_bypass_src]}).to({tile_dtype_str})"
                else:
                    ye_v = s2_bound[p2_paired_even.value_node]
                    ye_spec = plan.stage2_dag.output_specs[p2_paired_even.value_node]
                    ye_cast = (
                        f"({ye_v}).to({tile_dtype_str})"
                        if ye_spec.actual_dtype != p2_paired_even.tensor.dtype
                        else ye_v
                    )
                if po_bypass_src is not None and po_bypass_src in s2_bound:
                    yo_cast = f"({s2_bound[po_bypass_src]}).to({tile_dtype_str})"
                else:
                    yo_v = s2_bound[p2_paired_odd.value_node]
                    yo_spec = plan.stage2_dag.output_specs[p2_paired_odd.value_node]
                    yo_cast = (
                        f"({yo_v}).to({tile_dtype_str})"
                        if yo_spec.actual_dtype != p2_paired_odd.tensor.dtype
                        else yo_v
                    )
                p2_lines.extend(
                    [
                        f"cute.make_tensor({ttr_rout}.iterator, cute.make_layout(({half_n_var},), stride=(2,))).store({ye_cast})",
                        f"cute.make_tensor({ttr_rout}.iterator + 1, cute.make_layout(({half_n_var},), stride=(2,))).store({yo_cast})",
                    ]
                )
                _store_subtile(p2_lines, "_st_s2")
            p2_loop_hdr = (
                f"for _st_ls2 in cutlass.range(cutlass.const_expr({subtile_count_var} // {strip_count}){unroll}):\n"
                if strip_count > 1
                else f"for _st_s2 in cutlass.range({subtile_count_var}{unroll}):\n"
            )
            pathb_lines.append(
                p2_loop_hdr + textwrap.indent("\n".join(p2_lines), "    ")
            )

        if strip_count > 1:
            body_lines.append(
                f"for _st_strip in cutlass.range_constexpr({strip_count}):\n"
                + textwrap.indent("\n".join(pathb_lines), "    ")
            )
        else:
            body_lines.extend(pathb_lines)

    body_lines.append(f"{acc_state}.advance()")

    # 4. Register hoisted SMEM/pipeline prefix, prelude, per-tile body, and teardown.
    prefix_stmts = [statement_from_string(line) for line in prefix_lines]
    prelude_stmts = [statement_from_string(line) for line in prelude_lines]
    if value.use_role_local_epi:
        df.cute_state.register_tcgen05_epi_role_prelude_stmts(prelude_stmts)
        main_stmt = statement_from_string(
            "if True:\n" + textwrap.indent("\n".join(body_lines), "    ")
        )
        sync_before = statement_from_string("cute.arch.sync_threads()")
        sync_after = statement_from_string("cute.arch.sync_threads()")
        df.cute_state.register_tcgen05_per_tile_stmts(
            [sync_before, main_stmt, sync_after]
        )
        df.cute_state.register_tcgen05_epi_role_stmts([main_stmt])
        main_stmts: list[ast.stmt] = [
            *prefix_stmts,
            *prelude_stmts,
            sync_before,
            main_stmt,
            sync_after,
        ]
    else:
        full_body_lines = [*prelude_lines, *body_lines]
        main_stmt = statement_from_string(
            "if True:\n    cute.arch.sync_threads()\n"
            f"    if {lifecycle.epi_active}:\n"
            + textwrap.indent("\n".join(full_body_lines), "        ")
            + "\n    cute.arch.sync_threads()"
        )
        main_stmts = [*prefix_stmts, main_stmt]
    tma_tail = (
        f"if {lifecycle.epi_active}:\n    if {epi_warp0}:\n        {c_pipe}.producer_tail()"
        if use_tma
        else ""
    )
    post_lines = list(
        lifecycle.render_store_post_loop_lines(tma_store_pipeline_tail=tma_tail)
    )
    if lifecycle.free_tmem_in_epilogue:
        post_lines.append(
            f"if {lifecycle.epi_active}:\n"
            + textwrap.indent(
                "\n".join(lifecycle.render_epilogue_tmem_free_lines()), "    "
            )
        )
    post_stmts = [statement_from_string(line) for line in post_lines]
    df.cute_state.register_tcgen05_post_loop_stmts(post_stmts)
    return [*main_stmts, *post_stmts]
