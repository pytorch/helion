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

import textwrap
from typing import TYPE_CHECKING
from typing import cast

import torch

from .... import exc
from ...ast_extension import statement_from_string
from ...compile_environment import CompileEnvironment
from ..emitters.memory_access import _cute_tile_begin_expr
from ..math_templates import float_literal
from ..memory_ops import cute_tensor_base_is_aligned
from ..state import cute_codegen_state
from ..tcgen05_constants import TCGEN05_ROW_REDUCTION_EXCHANGE_BYTES
from .epilogue_dag import stage2_safe_for_vector_s1b
from .pointwise_epilogue import _TENSORSSA_DTYPE_STR
from .pointwise_epilogue import LoweredFxDag
from .pointwise_epilogue import emit_fx_dag
from .row_reduction_epilogue import _combine_scalar
from .row_reduction_epilogue import _ownership as epilogue_ownership

if TYPE_CHECKING:
    import ast

    import sympy

    from ...inductor_lowering import CodegenState
    from ..device_state import CuteTcgen05StoreValue
    from .epilogue_dag import EpilogueStore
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
    epi_tile_n: int = 0,
    is_thread_owned: bool = False,
) -> tuple[dict[torch.fx.Node, str], dict[torch.fx.Node, list[str]]]:
    """Emit prologue / per-row loads for scalar/row aux leaves and prepare
    per-node subtile load snippets for column / 2-D aux leaves.

    Uses ``sub_coords_var[_st_ci]`` (from ``tTR_cC``) so column and row
    coordinates are exact across 1-CTA, 2-CTA, ``thread``, ``warp_pair``,
    and ``lanes`` ownership without hand-rolled index arithmetic.
    """
    df = state.device_function
    leaf_vars: dict[torch.fx.Node, str] = {}
    subtile_lines_by_node: dict[torch.fx.Node, list[str]] = {}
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
            raw = (
                f"{tname}[{aux.zero_dim_index}]"
                if aux.zero_dim_index is not None
                else f"{tname}[()]"
            )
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
            raw_v = f"{tname}[{safe_row}]"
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
            load_v = (
                f"{v} = {rmem}.load().to(cutlass.Float32)"
                if aux.dtype in (torch.bfloat16, torch.float16)
                else f"{v} = {rmem}.load()"
            )
            if (
                is_thread_owned
                and not col_guard_needed
                and epi_tile_n > 0
                and aux.slice_index is None
                and aux.tensor.ndim == 1
                and isinstance(aux.tensor.shape[0], int)
                and isinstance(aux.tensor.stride(0), int)
                and int(aux.tensor.stride(0)) == 1
                and int(aux.tensor.shape[0]) % epi_tile_n == 0
            ):
                col_tile_idx = (
                    f"({sub_coords_var}[0][1] // cutlass.Int32({epi_tile_n}))"
                )
                subtile_lines_by_node[aux.node] = [
                    f"{rmem} = cute.make_rmem_tensor({subtile_shape_var}, {dt_s})",
                    f"cute.autovec_copy(cute.local_tile({tname}, ({epi_tile_n},), ({col_tile_idx},)), cute.flatten({rmem}))",
                    load_v,
                ]
            else:
                idx_expr = f"{sub_coords_var}[_st_ci][1]"
                safe_idx = (
                    f"cutlass.select_({idx_expr} < cutlass.Int32({n_size}), {idx_expr}, cutlass.Int32(0))"
                    if col_guard_needed
                    else idx_expr
                )
                load_rhs = (
                    f"{tname}[{safe_idx}, cutlass.Int32({aux.slice_index})]"
                    if aux.slice_index is not None
                    else f"{tname}[{safe_idx}]"
                )
                subtile_lines_by_node[aux.node] = [
                    f"{rmem} = cute.make_rmem_tensor({subtile_shape_var}, {dt_s})",
                    (
                        f"for _st_ci in cutlass.range_constexpr(cute.size({rmem})):\n"
                        f"    {rmem}[_st_ci] = {load_rhs}"
                    ),
                    load_v,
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
            if (
                is_thread_owned
                and not col_guard_needed
                and epi_tile_n > 0
                and aux.tensor.ndim == 2
                and isinstance(aux.tensor.shape[1], int)
                and isinstance(aux.tensor.stride(1), int)
                and int(aux.tensor.stride(1)) == 1
                and int(aux.tensor.shape[1]) % epi_tile_n == 0
            ):
                safe_row_s = (
                    f"cutlass.select_({row_expr} < cutlass.Int32({m_size}), {row_expr}, cutlass.Int32(0))"
                    if row_guard_needed
                    else row_expr
                )
                col_tile_idx = (
                    f"({sub_coords_var}[0][1] // cutlass.Int32({epi_tile_n}))"
                )
                subtile_lines_by_node[aux.node] = [
                    f"{rmem} = cute.make_rmem_tensor({subtile_shape_var}, {dt_s})",
                    f"cute.autovec_copy(cute.local_tile({tname}, (1, {epi_tile_n}), ({safe_row_s}, {col_tile_idx}))[(0, None)], cute.flatten({rmem}))",
                    load_v,
                ]
            else:
                r_expr = f"{sub_coords_var}[_st_ci][0]"
                c_expr = f"{sub_coords_var}[_st_ci][1]"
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
                subtile_lines_by_node[aux.node] = [
                    f"{rmem} = cute.make_rmem_tensor({subtile_shape_var}, {dt_s})",
                    (
                        f"for _st_ci in cutlass.range_constexpr(cute.size({rmem})):\n"
                        f"    {rmem}[_st_ci] = {tname}[{safe_row}, {safe_idx}]"
                    ),
                    load_v,
                ]
            leaf_vars[aux.node] = v
        elif aux.kind == "tile_col_index":
            rmem = df.new_var("tcgen05_st_cidx_r")
            v = df.new_var("tcgen05_st_cidx")
            subtile_lines_by_node[aux.node] = [
                f"{rmem} = cute.make_rmem_tensor({subtile_shape_var}, cutlass.Int32)",
                (
                    f"for _st_ci in cutlass.range_constexpr(cute.size({rmem})):\n"
                    f"    {rmem}[_st_ci] = cutlass.Int32({sub_coords_var}[_st_ci][1])"
                ),
                f"{v} = {rmem}.load()",
            ]
            leaf_vars[aux.node] = v
    return leaf_vars, subtile_lines_by_node


def _emit_tma_store_subtile(
    lines: list[str],
    *,
    val_ssa: str,
    tile_dtype_str: str,
    ttr_rout: str,
    r2s: str,
    trs_rd: str,
    trs_sd: str,
    c_buf: str,
    c_stage_idx: str,
    c_stages: int,
    epi_bar: str,
    epi_warp0: str,
    tma_d_atom: str,
    bsg_sd: str,
    bsg_gd: str,
    sub_var: str,
    c_pipe: str,
    needs_cast: bool,
) -> None:
    """Emit R2S + warp-0 TMA tile store for one epilogue subtile."""
    out_val = f"({val_ssa}).to({tile_dtype_str})" if needs_cast else val_ssa
    lines.extend(
        [
            f"{ttr_rout}.store({out_val})",
            f"{c_buf} = {c_stage_idx} % cutlass.Int32({c_stages})",
            f"{epi_bar}.arrive_and_wait()",
            f"cute.copy({r2s}, {trs_rd}, {trs_sd}[(None, None, None, {c_buf})])",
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


def _emit_topk_insert(
    lines: list[str],
    *,
    val_rmem: str,
    k_top: int,
    tk_vals: list[str],
    tk_idxs: list[str],
    sub_coords_var: str,
    n_size: int,
    indent: str = "",
) -> None:
    """Emit register insertion sort for ``k_top <= 8`` per-row top-k."""
    inner: list[str] = [
        f"_tk_col = cutlass.Int32({sub_coords_var}[_st_ti][1])",
        f"_tk_v = {val_rmem}[_st_ti] if _tk_col < cutlass.Int32({n_size}) else cutlass.Float32(-float('inf'))",
        "_tk_i = _tk_col",
    ]
    for slot in range(k_top):
        v_s, i_s = tk_vals[slot], tk_idxs[slot]
        inner.extend(
            [
                f"_tk_gt = _tk_v > {v_s}",
                f"_tk_nv = cutlass.select_(_tk_gt, {v_s}, _tk_v)",
                f"_tk_ni = cutlass.select_(_tk_gt, {i_s}, _tk_i)",
                f"{v_s} = cutlass.select_(_tk_gt, _tk_v, {v_s})",
                f"{i_s} = cutlass.select_(_tk_gt, _tk_i, {i_s})",
                "_tk_v = _tk_nv",
                "_tk_i = _tk_ni",
            ]
        )
    lines.append(
        f"{indent}for _st_ti in cutlass.range_constexpr(cute.size({val_rmem})):\n"
        + textwrap.indent("\n".join(inner), f"{indent}    ")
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
    if value.epi_warp_groups != 1:
        raise exc.BackendUnsupported(
            "cute", "staged epilogue requires tcgen05_epi_warp_groups=1"
        )
    if ownership not in ("thread", "warp_pair"):
        raise exc.BackendUnsupported(
            "cute", "staged epilogue requires thread or warp_pair ownership (bm>=128)"
        )
    if plan.is_subgroup_only and ownership != "thread":
        raise exc.BackendUnsupported(
            "cute", "sub-group epilogue requires 128-row-per-CTA thread ownership"
        )
    if ownership == "warp_pair" and any(r.op == "topk" for r in plan.reductions):
        raise exc.BackendUnsupported(
            "cute",
            "staged epilogue top-k requires thread ownership (bm>=128 1-CTA or bm=256 2-CTA)",
        )

    lifecycle = value.lifecycle_context
    bm, bn = value.bm, value.bn
    cta_m = bm // 2 if lifecycle.is_two_cta else bm
    c_stages = max(1, value.c_stage_count)
    epi_threads = 32 * value.epi_warp_count
    # All 32 lanes of warp 0 (or each epilogue warp group's leader warp)
    # enter TMA stores, descriptor prefetches, and PipelineTmaStore calls so
    # CopyBulkTensorTileS2GOp's internal full-warp elect.sync never deadlocks.
    epi_warp0 = value.epi_leader or f"({value.warp_idx} == cutlass.Int32(0))"
    row_guard_needed = (plan.m_size % bm) != 0
    col_guard_needed = (plan.n_size % bn) != 0

    tile_store = next(
        (s for s in plan.stores if s.kind in ("tile_tma", "tile_tma_nibble_pack")),
        None,
    )
    has_tile_store = tile_store is not None
    is_nibble_pack = (
        tile_store is not None and tile_store.kind == "tile_tma_nibble_pack"
    )
    tile_dtype_str = (
        "cutlass.Uint8"
        if is_nibble_pack
        else (
            _cutlass_dtype(tile_store.tensor.dtype)
            if tile_store is not None
            else "cutlass.Float32"
        )
    )
    epi_tile_m = cta_m
    if has_tile_store and not is_nibble_pack:
        assert tile_store is not None
        out_itemsize = tile_store.tensor.dtype.itemsize
        if (
            out_itemsize == 1
            and bn % 64 == 0
            or out_itemsize == 2
            and bn >= 256
            and bn % 64 == 0
        ):
            epi_tile_n = 64
        else:
            epi_tile_n = min(bn, max(32, plan.subgroup_width or 32))
    elif (
        not has_tile_store
        and ownership == "thread"
        and bn % 64 == 0
        and plan.online_lse_pairs
    ):
        epi_tile_n = 64
    else:
        epi_tile_n = min(bn, max(32, plan.subgroup_width or 32))
    if value.epi_tile:
        parts = value.epi_tile.strip("() ").split(",")
        if len(parts) == 2 and parts[1].strip().isdigit():
            epi_tile_n = int(parts[1].strip())
    epi_tile_expr = f"({epi_tile_m}, {epi_tile_n})"
    store_bn = bn // 2 if is_nibble_pack else bn
    store_epi_tile_n = epi_tile_n // 2 if is_nibble_pack else epi_tile_n
    store_epi_tile_expr = f"({epi_tile_m}, {store_epi_tile_n})"
    if plan.is_subgroup_only:
        assert plan.subgroup_width is not None
        if epi_tile_n % plan.subgroup_width != 0:
            raise exc.BackendUnsupported(
                "cute",
                f"sub-group width {plan.subgroup_width} must divide epi_tile_n={epi_tile_n}",
            )

    tma_d_atom = ""
    tma_d_tensor = ""
    if has_tile_store:
        assert tile_store is not None
        d_name = df.tensor_arg(tile_store.tensor).name
        tma_d_atom = value.tma_store_atom or df.new_var("tcgen05_st_tma_atom")
        tma_d_tensor = value.tma_store_tensor or df.new_var("tcgen05_st_tma_tensor")
        df.placeholder_args.add(d_name)
        df.wrapper_only_params.extend([tma_d_atom, tma_d_tensor])
        cute_codegen_state(state.codegen).wrapper_plans.append(
            {
                "kind": "tcgen05_d_tma",
                "d_name": d_name,
                "bm": cta_m,
                "bn": store_bn,
                "c_stage_count": c_stages,
                "output_dtype": tile_dtype_str,
                "kernel_args": [tma_d_atom, tma_d_tensor],
                "epi_tile_m": epi_tile_m,
                "epi_tile_n": store_epi_tile_n,
                "d_store_box_n": store_epi_tile_n,
            }
        )

    # 1. Kernel-scope SMEM allocations (sD, c_pipe, exchange buffer for warp_pair).
    prefix_lines: list[str] = []
    smem_d = c_pipe = epi_bar = c_stage_idx = ""
    exchange = ""
    if has_tile_store:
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
        n_slots = max(1, len(plan.reductions)) * 64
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
        tile_dtype_str if (has_tile_store and not is_nibble_pack) else "cutlass.Float32"
    )
    prelude_lines: list[str] = [
        f"{tacc_xform} = cutlass.utils.gemm.sm100.transform_partitioned_tensor_layout({value.epi_acc_frag_base})",
        (
            f"{t2r_atom} = cutlass.utils.blackwell_helpers.get_tmem_load_op("
            f"({cta_m}, {bn}, {value.bk}), {_ROW_MAJOR}, {t2r_c_dtype}, "
            f"cutlass.Float32, {epi_tile_expr}, {lifecycle.is_two_cta!s})"
        ),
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
        f"{tmp_rmem} = cute.make_rmem_tensor({ttr_racc}.shape, cutlass.Float32)",
    ]
    if has_tile_store:
        ttr_rout = df.new_var("tcgen05_st_rOut")
        if is_nibble_pack:
            prelude_lines.extend(
                [
                    f"if {epi_warp0}:\n    cute.nvgpu.cpasync.prefetch_descriptor({tma_d_atom})",
                    f"{ttr_rout} = cute.make_rmem_tensor(({store_epi_tile_n},), cutlass.Uint8)",
                ]
            )
        else:
            r2s = df.new_var("tcgen05_st_r2s")
            thr_r2s = df.new_var("tcgen05_st_thr_r2s")
            trs_rd = df.new_var("tcgen05_st_tRS_rD")
            trs_sd = df.new_var("tcgen05_st_tRS_sD")
            prelude_lines.extend(
                [
                    f"if {epi_warp0}:\n    cute.nvgpu.cpasync.prefetch_descriptor({tma_d_atom})",
                    f"{ttr_rout} = cute.make_rmem_tensor({ttr_racc}.shape, {tile_dtype_str})",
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
    sub_n_var = df.new_var("tcgen05_st_sub_n")
    m_off = _cute_tile_begin_expr(state, env.block_sizes[plan.m_block_id].var)
    n_off = (
        _cute_tile_begin_expr(state, env.block_sizes[plan.n_block_id].var)
        if plan.n_block_id is not None
        else "cutlass.Int32(0)"
    )
    ttr_tacc = df.new_var("tcgen05_st_tTR_tAcc")
    bsg_sd = bsg_gd = c_buf = ""

    body_lines: list[str] = [
        f"{ttr_tacc} = cute.group_modes({ttr_tacc_base}[(None, None, None, None, None, {acc_state}.index)], 3, cute.rank({ttr_tacc_base}) - 1)",
        (
            f"{c_id} = cute.local_tile(cute.make_identity_tensor(({plan.m_size}, {plan.n_size})), "
            f"({bm}, {bn}), (({m_off}) // cutlass.Int32({bm}), ({n_off}) // cutlass.Int32({bn})))"
        ),
        f"{tc_id} = cutlass.utils.gemm.sm100.transform_partitioned_tensor_layout({value.thr_mma}.partition_C({c_id}))",
        f"{ttr_cc} = {thr_t2r}.partition_D(cute.flat_divide({tc_id}, {epi_tile_expr}))",
        f"{ttr_cc} = cute.group_modes({ttr_cc}, 3, cute.rank({ttr_cc}))",
        f"{subtile_count_var} = cutlass.const_expr(cute.size({ttr_tacc}.shape, mode=[3]))",
        f"{sub_n_var} = cutlass.const_expr(cute.size({ttr_racc}))",
        f"{row_var} = {ttr_cc}[0][0]",
    ]
    if has_tile_store:
        g_c = df.new_var("tcgen05_st_gC")
        tcgc = df.new_var("tcgen05_st_tCgC")
        bsg_sd = df.new_var("tcgen05_st_bSG_sD")
        bsg_gd = df.new_var("tcgen05_st_bSG_gD")
        c_buf = df.new_var("tcgen05_st_c_buf")
        store_n_tile = f"({n_off} // cutlass.Int32({bn}))"
        store_m_tile = (
            f"({m_off} // cutlass.Int32({cta_m}) + (cute.arch.block_idx()[0] & cutlass.Int32(1)))"
            if lifecycle.is_two_cta
            else f"({m_off} // cutlass.Int32({bm}))"
        )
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
    leaf_vars, subtile_lines_by_node = _emit_aux_leaf_loads(
        state,
        plan,
        row_expr=row_var,
        sub_coords_var=sub_coords_var,
        subtile_shape_var=f"{ttr_racc}.shape",
        is_lanes=(ownership == "lanes"),
        row_guard_needed=row_guard_needed,
        col_guard_needed=col_guard_needed,
        m_size=plan.m_size,
        n_size=plan.n_size,
        prelude_lines=prelude_lines,
        per_row_lines=per_row_aux_lines,
        epi_tile_n=epi_tile_n,
        is_thread_owned=(ownership == "thread"),
    )
    subtile_aux_keys = set(subtile_lines_by_node)
    s1_aux_nodes = _dag_used_leaves(plan.stage1_dag, subtile_aux_keys)
    s2_aux_nodes = _dag_used_leaves(plan.stage2_dag, subtile_aux_keys)
    s1_subtile_aux_lines = [
        line
        for n in subtile_lines_by_node
        if n in s1_aux_nodes
        for line in subtile_lines_by_node[n]
    ]
    s2_subtile_aux_lines = [
        line
        for n in subtile_lines_by_node
        if n in s2_aux_nodes
        for line in subtile_lines_by_node[n]
    ]
    body_lines.extend(per_row_aux_lines)
    body_lines.append(f"{acc_pipeline}.consumer_wait({acc_state})")

    acc_root = plan.acc_root

    if plan.is_subgroup_only:
        # ---- PATH A: Single-Pass Sub-Group Epilogue (MXFP8 / NVFP4 / GroupNorm) ----
        assert plan.subgroup_width is not None
        g_width = plan.subgroup_width
        groups_per_sub_expr = f"cutlass.const_expr({sub_n_var} // {g_width})"
        sf_store = next((s for s in plan.stores if s.kind == "sf_plain"), None)
        sub_lines: list[str] = []
        if has_tile_store:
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
        sg_aux_union = s1_aux_nodes | s2_aux_nodes
        for n in subtile_lines_by_node:
            if n in sg_aux_union:
                sub_lines.extend(subtile_lines_by_node[n])
        acc_ssa = df.new_var("tcgen05_st_acc")
        sub_lines.append(f"{acc_ssa} = {ttr_racc}.load()")
        s1_bound = emit_fx_dag(
            plan.stage1_dag,
            {**leaf_vars, acc_root: acc_ssa},
            df.new_var,
            sub_lines,
            prefix="tcgen05_st_s1",
        )
        # Per-group reduction + Stage 1b scalar math + SF store + Stage 2 quantize.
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
        grp_lines: list[str] = []
        red_bound: dict[torch.fx.Node, str] = {**leaf_vars, acc_root: acc_ssa}
        _red_op_map = {
            "amax": "cute.ReductionOp.MAX",
            "amin": "cute.ReductionOp.MIN",
            "sum": "cute.ReductionOp.ADD",
        }
        for r in plan.reductions:
            rv = df.new_var("tcgen05_st_gred")
            src_v = s1_bound[r.input_node]
            if single_group_subtile and not col_guard_needed and r.op in _red_op_map:
                grp_lines.append(
                    f"{rv} = {src_v}.reduce({_red_op_map[r.op]}, {float_literal(r.identity)}, 0)"
                )
            elif (
                not single_group_subtile
                and len(plan.reductions) == 1
                and r.op in ("amax", "amin")
                and g_width % 4 == 0
            ):
                # 4-way associative tree for fmax/fmin breaks the serial
                # dependency chain across the group (IEEE-exact since fmax/fmin
                # is associative and nan=True propagates NaNs symmetrically).
                sub_lines.append(f"{tmp_rmem}.store({src_v})")
                id_lit = f"cutlass.Float32({float_literal(r.identity)})"
                t0, t1, t2, t3 = (
                    df.new_var("tcgen05_st_t0"),
                    df.new_var("tcgen05_st_t1"),
                    df.new_var("tcgen05_st_t2"),
                    df.new_var("tcgen05_st_t3"),
                )
                b_expr = f"_st_g * {g_width} + _st_gi * 4"
                grp_lines.extend(
                    [
                        f"{t0} = {id_lit}",
                        f"{t1} = {id_lit}",
                        f"{t2} = {id_lit}",
                        f"{t3} = {id_lit}",
                        (
                            f"for _st_gi in cutlass.range_constexpr({g_width // 4}):\n"
                            f"    {t0} = {_combine_scalar(r.op, t0, f'{tmp_rmem}[{b_expr}]')}\n"
                            f"    {t1} = {_combine_scalar(r.op, t1, f'{tmp_rmem}[{b_expr} + 1]')}\n"
                            f"    {t2} = {_combine_scalar(r.op, t2, f'{tmp_rmem}[{b_expr} + 2]')}\n"
                            f"    {t3} = {_combine_scalar(r.op, t3, f'{tmp_rmem}[{b_expr} + 3]')}"
                        ),
                        f"{rv} = {_combine_scalar(r.op, _combine_scalar(r.op, t0, t1), _combine_scalar(r.op, t2, t3))}",
                    ]
                )
            else:
                g_base_expr = "0" if single_group_subtile else f"_st_g * {g_width}"
                grp_lines.extend(
                    [
                        f"{rv} = cutlass.Float32({float_literal(r.identity)})",
                        f"{tmp_rmem}.store({src_v})",
                        (
                            f"for _st_gi in cutlass.range_constexpr({g_width}):\n"
                            f"    {rv} = {_combine_scalar(r.op, rv, f'{tmp_rmem}[{g_base_expr} + _st_gi]')}"
                        ),
                    ]
                )
            if r.is_mean:
                grp_lines.append(
                    f"{rv} = {rv} * cutlass.Float32({float_literal(1.0 / g_width)})"
                )
            red_bound[r.node] = rv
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
            sf_v = s1b_bound[sf_store.value_node]
            if sf_coalesce_pack > 0:
                sf_local_idx = (
                    "cutlass.Int32(_st_s)"
                    if single_group_subtile
                    else f"cutlass.Int32(_st_s) * cutlass.Int32({groups_per_sub}) + cutlass.Int32(_st_g)"
                )
                grp_lines.append(f"{sf_tile_rmem}[{sf_local_idx}] = {sf_v}")
            else:
                sf_col = (
                    f"{n_off} // cutlass.Int32({g_width}) + cutlass.Int32(_st_s)"
                    if single_group_subtile
                    else (
                        f"{n_off} // cutlass.Int32({g_width}) + "
                        f"cutlass.Int32(_st_s) * cutlass.Int32({groups_per_sub_expr}) + cutlass.Int32(_st_g)"
                    )
                )
                sf_cols_total = plan.n_size // g_width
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
            not single_group_subtile
            and tile_store is not None
            and tile_store.stage_index == 2
            and not is_nibble_pack
            and plan.stage2_dag is not None
            and stage2_safe_for_vector_s1b(plan.stage2_dag, s1b_only_nodes)
        )
        if hoist_s2_vec:
            assert tile_store is not None and plan.stage2_dag is not None
            s2_input_nodes = {
                inp for step in plan.stage2_dag.steps for inp in step.input_nodes
            } | {tile_store.value_node}
            # Under fast_math, strength-reduce ``tensor / scalar_s1b`` to a
            # per-group scalar reciprocal broadcast + packed vector multiply
            # whenever the Stage-1b scalar is used solely as a div denominator.
            rcp_s1b_nodes: set[torch.fx.Node] = set()
            rcp_div_nodes: set[torch.fx.Node] = set()
            if env.settings.fast_math:
                for cand in s1b_only_nodes:
                    if cand not in s2_input_nodes or cand is tile_store.value_node:
                        continue
                    cand_dt = (
                        plan.stage1b_dag.output_specs[cand].actual_dtype
                        if (
                            plan.stage1b_dag is not None
                            and cand in plan.stage1b_dag.output_specs
                        )
                        else torch.float32
                    )
                    if cand_dt is not torch.float32:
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
            s1b_scalar_vecs: dict[torch.fx.Node, str] = {}
            for s1b_node, s1b_var in s1b_bound.items():
                if s1b_node in s2_input_nodes and s1b_node not in s1_bound:
                    if (
                        plan.stage1b_dag is not None
                        and s1b_node in plan.stage1b_dag.output_specs
                    ):
                        s1b_dt = _cutlass_dtype(
                            plan.stage1b_dag.output_specs[s1b_node].actual_dtype
                        )
                    else:
                        s1b_dt = "cutlass.Float32"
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
                        f"for _st_vj in cutlass.range_constexpr({g_width}):\n"
                        f"    {v_arr}[_st_g * {g_width} + _st_vj] = {bcast_val}"
                    )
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
                                    f"for _st_gi in cutlass.range_constexpr({g_width}):\n"
                                    f"    {ttr_rout}[_st_g * {g_width} + _st_gi] = {q_tmp}[_st_g * {g_width} + _st_gi]"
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
            r2s_copy_stmt = (
                f"for _st_pj in cutlass.range_constexpr({store_epi_tile_n}):\n"
                f"    {smem_d}[{value.epi_tidx}, cutlass.Int32(_st_pj), {c_buf}] = {ttr_rout}[_st_pj]"
                if is_nibble_pack
                else f"cute.copy({r2s}, {trs_rd}, {trs_sd}[(None, None, None, {c_buf})])"
            )
            sub_lines.extend(
                [
                    f"{c_buf} = {c_stage_idx} % cutlass.Int32({c_stages})",
                    f"{epi_bar}.arrive_and_wait()",
                    r2s_copy_stmt,
                    "cute.arch.fence_proxy(kind='async.shared', space='cta')",
                    f"{epi_bar}.arrive_and_wait()",
                    (
                        f"if {epi_warp0}:\n"
                        f"    cute.copy({tma_d_atom}, {bsg_sd}[(None, {c_buf})], "
                        f"{bsg_gd}[(None, cutlass.Int32(_st_s))])\n"
                        f"    {c_pipe}.producer_commit()"
                    ),
                    f"{c_stage_idx} = {c_stage_idx} + cutlass.Int32(1)",
                ]
            )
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
                        f"({n_off}) // cutlass.Int32({g_width * sf_coalesce_pack})\n"
                        f"    for _st_sfw in cutlass.range_constexpr({sf_words}):\n"
                        f"        ({sf_ptr} + cutlass.Int32(_st_sfw)).store({sf_vec_r}[_st_sfw])"
                    ),
                ]
            )
    else:
        # ---- PATH B: Full-Row Online Single-Pass OR Two-Pass Epilogue ----
        lse_by_sum = {p.sum_reduction_index: p for p in plan.online_lse_pairs}
        red_vars: list[str] = []
        tk_vals_by_red: dict[int, list[str]] = {}
        tk_idxs_by_red: dict[int, list[str]] = {}
        for i, r in enumerate(plan.reductions):
            rv = df.new_var(f"tcgen05_st_r{i}")
            red_vars.append(rv)
            if r.op == "topk":
                assert r.k_top is not None
                tk_vs = [df.new_var(f"tcgen05_st_tkv_{i}_{j}") for j in range(r.k_top)]
                tk_is = [df.new_var(f"tcgen05_st_tki_{i}_{j}") for j in range(r.k_top)]
                for v_s, i_s in zip(tk_vs, tk_is, strict=True):
                    body_lines.extend(
                        [
                            f"{v_s} = cutlass.Float32(-float('inf'))",
                            f"{i_s} = cutlass.Int32(0)",
                        ]
                    )
                tk_vals_by_red[i] = tk_vs
                tk_idxs_by_red[i] = tk_is
            else:
                body_lines.append(
                    f"{rv} = cutlass.Float32({float_literal(r.identity)})"
                )

        p1_store = next(
            (s for s in plan.stores if s.stage_index == 1 and s.kind == "tile_tma"),
            None,
        )
        p1_lines: list[str] = []
        if p1_store is not None:
            p1_lines.append(f"if {epi_warp0}:\n    {c_pipe}.producer_acquire()")
        p1_lines.extend(
            [
                f"{sub_coords_var} = {ttr_cc}[(None, None, None, cutlass.Int32(_st_s1))]",
                f"cute.copy({t2r}, {ttr_tacc}[(None, None, None, cutlass.Int32(_st_s1))], {ttr_racc})",
            ]
        )
        if not plan.needs_second_tmem_pass:
            p1_lines.append(
                f"if _st_s1 == {subtile_count_var} - 1:\n"
                "    cute.arch.fence_view_async_tmem_load()\n"
                "    with cute.arch.elect_one():\n"
                f"        {acc_pipeline}.consumer_release({acc_state})"
            )
        p1_lines.extend(s1_subtile_aux_lines)
        acc_ssa1 = df.new_var("tcgen05_st_acc1")
        p1_lines.append(f"{acc_ssa1} = {ttr_racc}.load()")
        p1_bypass_src, p1_sole_user = _terminal_float_cast_bypass(p1_store)
        p1_skip_cast = (
            frozenset({p1_store.value_node})
            if (p1_store is not None and p1_bypass_src is not None and p1_sole_user)
            else frozenset()
        )
        s1_bound = emit_fx_dag(
            plan.stage1_dag,
            {**leaf_vars, acc_root: acc_ssa1},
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
            _emit_tma_store_subtile(
                p1_lines,
                val_ssa=p1_val_ssa,
                tile_dtype_str=tile_dtype_str,
                ttr_rout=ttr_rout,
                r2s=r2s,
                trs_rd=trs_rd,
                trs_sd=trs_sd,
                c_buf=c_buf,
                c_stage_idx=c_stage_idx,
                c_stages=c_stages,
                epi_bar=epi_bar,
                epi_warp0=epi_warp0,
                tma_d_atom=tma_d_atom,
                bsg_sd=bsg_sd,
                bsg_gd=bsg_gd,
                sub_var="_st_s1",
                c_pipe=c_pipe,
                needs_cast=p1_needs_cast,
            )
        # Fold Stage-1 reductions + single-pass online LSE + register top-k.
        fast_math_flag = "True" if env.settings.fast_math else "False"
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
            if col_guard_needed:
                p1_lines.append(f"{sub_m} = cutlass.Float32(-float('inf'))")
                _emit_scalar_tree_fold(
                    p1_lines,
                    op="amax",
                    frag_var=x_var,
                    partial_var=sub_m,
                    tmp_rmem=tmp_rmem,
                    col_mask_expr=(sub_coords_var, plan.n_size, float("-inf")),
                )
            else:
                p1_lines.append(
                    f"{sub_m} = {x_var}.reduce(cute.ReductionOp.MAX, -float('inf'), 0)"
                )
            p1_lines.extend(
                [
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
            if col_guard_needed:
                p1_lines.append(f"{l_var} = {l_var} * {scale_m}")
                _emit_scalar_tree_fold(
                    p1_lines,
                    op="sum",
                    frag_var=exp_frag,
                    partial_var=l_var,
                    tmp_rmem=tmp_rmem,
                    col_mask_expr=(sub_coords_var, plan.n_size, 0.0),
                )
            else:
                p1_lines.append(
                    f"{l_var} = {l_var} * {scale_m} + {exp_frag}.reduce(cute.ReductionOp.ADD, 0.0, 0)"
                )
            lse_max_handled.add(pair.max_reduction_index)

        for i, r in enumerate(plan.reductions):
            if i in lse_max_handled or i in lse_by_sum:
                continue
            if r.op == "topk":
                assert r.k_top is not None
                x_var = s1_bound.get(r.input_node, acc_ssa1)
                p1_lines.append(f"{tmp_rmem}.store({x_var})")
                _emit_topk_insert(
                    p1_lines,
                    val_rmem=tmp_rmem,
                    k_top=r.k_top,
                    tk_vals=tk_vals_by_red[i],
                    tk_idxs=tk_idxs_by_red[i],
                    sub_coords_var=sub_coords_var,
                    n_size=plan.n_size,
                )
            else:
                x_var = s1_bound[r.input_node]
                if not col_guard_needed and r.op in _RED_OP_MAP:
                    p1_lines.append(
                        f"{red_vars[i]} = {_combine_scalar(r.op, red_vars[i], f'{x_var}.reduce({_RED_OP_MAP[r.op]}, {float_literal(r.identity)}, 0)')}"
                    )
                else:
                    _emit_scalar_tree_fold(
                        p1_lines,
                        op=r.op,
                        frag_var=x_var,
                        partial_var=red_vars[i],
                        tmp_rmem=tmp_rmem,
                        col_mask_expr=(sub_coords_var, plan.n_size, r.identity)
                        if col_guard_needed
                        else None,
                    )

        body_lines.append(
            f"for _st_s1 in cutlass.range({subtile_count_var}):\n"
            + textwrap.indent("\n".join(p1_lines), "    ")
        )

        # Warp-pair SMEM exchange (bm=64 1-CTA or bm=128 2-CTA): warp w+2
        # hands its half-row partials to warp w, which combines them (including
        # rescaled online-LSE) and broadcasts back when Stage 2 re-reads TMEM.
        store_row_guard = f"{row_var} < cutlass.Int32({plan.m_size})"
        if ownership == "warp_pair":
            assert exchange
            wp_slot = df.new_var("tcgen05_st_wp_slot")
            wp_bar = df.new_var("tcgen05_st_wp_bar")
            warp = value.warp_idx
            scalar_red_indices = [
                i for i, r in enumerate(plan.reductions) if r.op != "topk"
            ]
            body_lines.extend(
                [
                    f"{wp_bar} = cutlass.pipeline.NamedBarrier(barrier_id=cutlass.Int32({value.epilog_sync_barrier_id}), num_threads=cutlass.Int32(128))",
                    f"{wp_slot} = ({warp} % cutlass.Int32(2)) * cutlass.Int32(32) + cute.arch.lane_idx()",
                ]
            )
            if scalar_red_indices:
                body_lines.extend(
                    [
                        f"if {warp} >= cutlass.Int32(2):\n"
                        + "\n".join(
                            f"    {exchange}[{wp_slot} + cutlass.Int32({64 * slot_i})] = {red_vars[r_i]}"
                            for slot_i, r_i in enumerate(scalar_red_indices)
                        ),
                        f"{wp_bar}.arrive_and_wait()",
                    ]
                )
                slot_of_red = {r_i: s_i for s_i, r_i in enumerate(scalar_red_indices)}
                wp_lse_done: set[int] = set()
                for pair in plan.online_lse_pairs:
                    m_i, l_i = pair.max_reduction_index, pair.sum_reduction_index
                    m_v, l_v = red_vars[m_i], red_vars[l_i]
                    om = f"{exchange}[{wp_slot} + cutlass.Int32({64 * slot_of_red[m_i]})]"
                    ol = f"{exchange}[{wp_slot} + cutlass.Int32({64 * slot_of_red[l_i]})]"
                    nm = df.new_var("tcgen05_st_wp_nm")
                    msub = df.new_var("tcgen05_st_wp_msub")
                    exp_op = "cute.math.exp2" if pair.uses_exp2 else "cute.math.exp"
                    body_lines.extend(
                        [
                            f"{nm} = cute.arch.fmax({m_v}, {om}, nan=True)",
                            f"{msub} = cutlass.select_({nm} == cutlass.Float32(-float('inf')), cutlass.Float32(0.0), {nm})",
                            (
                                f"{l_v} = {l_v} * {exp_op}({m_v} - {msub}, fastmath={fast_math_flag}) "
                                f"+ {ol} * {exp_op}({om} - {msub}, fastmath={fast_math_flag})"
                            ),
                            f"{m_v} = {nm}",
                        ]
                    )
                    wp_lse_done.update((m_i, l_i))
                for r_i in scalar_red_indices:
                    if r_i in wp_lse_done:
                        continue
                    other = f"{exchange}[{wp_slot} + cutlass.Int32({64 * slot_of_red[r_i]})]"
                    body_lines.append(
                        f"{red_vars[r_i]} = {_combine_scalar(plan.reductions[r_i].op, red_vars[r_i], other)}"
                    )
                if plan.needs_second_tmem_pass:
                    # Broadcast combined reductions back from warp w to warp w+2
                    # so all 4 warps hold identical Stage-1b values during Pass 2.
                    body_lines.extend(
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
            store_row_guard = f"{warp} < cutlass.Int32(2) and {store_row_guard}"

        # Finalize online-LSE sum for rows where every element was -inf:
        # eager ``sum(exp(-inf - (-inf)))`` yields NaN, while mixed -inf +
        # finite rows stay finite from the guarded subtile update above.
        for pair in plan.online_lse_pairs:
            m_v = red_vars[pair.max_reduction_index]
            l_v = red_vars[pair.sum_reduction_index]
            body_lines.append(
                f"{l_v} = cutlass.select_({m_v} == cutlass.Float32(-float('inf')), cutlass.Float32(float('nan')), {l_v})"
            )

        # Row finish: mean divisors (active tile width, including tail tiles),
        # Stage-1b scalar math, partial & top-k stores.
        row_red_bound: dict[torch.fx.Node, str] = dict(leaf_vars)
        for i, r in enumerate(plan.reductions):
            if r.op == "topk" or r.synthetic:
                continue
            if r.is_mean:
                if col_guard_needed:
                    rem = df.new_var("tcgen05_st_mean_w")
                    body_lines.extend(
                        [
                            f"{rem} = cutlass.Int32({plan.n_size}) - ({n_off})",
                            f"{rem} = cutlass.select_({rem} < cutlass.Int32({bn}), {rem}, cutlass.Int32({bn}))",
                            f"{red_vars[i]} = {red_vars[i]} / cutlass.Float32({rem})",
                        ]
                    )
                else:
                    body_lines.append(
                        f"{red_vars[i]} = {red_vars[i]} * cutlass.Float32({float_literal(1.0 / bn)})"
                    )
            row_red_bound[r.node] = red_vars[i]

        if plan.stage1b_dag is not None:
            s1b_bound = emit_fx_dag(
                plan.stage1b_dag,
                row_red_bound,
                df.new_var,
                body_lines,
                prefix="tcgen05_st_s1b",
            )
        else:
            s1b_bound = row_red_bound

        # Emit partial_row and top-k stores.
        for st in plan.stores:
            if st.kind == "partial_row":
                tname = df.tensor_arg(st.tensor).name
                val_v = s1b_bound[st.value_node]
                body_lines.append(
                    f"if {store_row_guard}:\n"
                    f"    {tname}[{row_var}, {n_off} // cutlass.Int32({bn})] = {val_v}"
                )
            elif st.kind in ("topk_values", "topk_indices"):
                assert st.topk_reduction_index is not None
                r_idx = st.topk_reduction_index
                r_tk = plan.reductions[r_idx]
                assert r_tk.k_top is not None
                tname = df.tensor_arg(st.tensor).name
                tk_vs = tk_vals_by_red[r_idx]
                tk_is = tk_idxs_by_red[r_idx]
                if st.kind == "topk_values":
                    out_vs = list(tk_vs)
                    if (
                        r_tk.softmax_fused
                        and r_tk.softmax_lse_pair_index is not None
                        and r_tk.softmax_lse_pair_index < len(plan.online_lse_pairs)
                    ):
                        pair = plan.online_lse_pairs[r_tk.softmax_lse_pair_index]
                        m_v = red_vars[pair.max_reduction_index]
                        l_v = red_vars[pair.sum_reduction_index]
                        out_vs = [
                            f"(cute.math.exp({v} - {m_v}, fastmath={fast_math_flag}) / {l_v})"
                            for v in out_vs
                        ]
                    if st.topk_renormalize:
                        rsum = df.new_var("tcgen05_st_tk_rsum")
                        body_lines.append(f"{rsum} = {' + '.join(out_vs)}")
                        out_vs = [f"({v} / {rsum})" for v in out_vs]
                    st_lines = [
                        f"    {tname}[{row_var}, cutlass.Int32({k_i})] = {v_expr}"
                        for k_i, v_expr in enumerate(out_vs)
                    ]
                else:
                    st_lines = [
                        f"    {tname}[{row_var}, cutlass.Int32({k_i})] = {i_expr}"
                        for k_i, i_expr in enumerate(tk_is)
                    ]
                body_lines.append(f"if {store_row_guard}:\n" + "\n".join(st_lines))

        # Pass 2 subtile loop (ONLY when ``needs_second_tmem_pass``).
        if plan.needs_second_tmem_pass and plan.stage2_dag is not None:
            p2_store = next(
                (s for s in plan.stores if s.stage_index == 2 and s.kind == "tile_tma"),
                None,
            )
            p2_lines: list[str] = []
            if p2_store is not None:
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
            p2_lines.extend(s2_subtile_aux_lines)
            acc_ssa2 = df.new_var("tcgen05_st_acc2")
            p2_lines.append(f"{acc_ssa2} = {ttr_racc}.load()")
            p2_bypass_src, p2_sole_user = _terminal_float_cast_bypass(p2_store)
            p2_skip_cast = (
                frozenset({p2_store.value_node})
                if (p2_store is not None and p2_bypass_src is not None and p2_sole_user)
                else frozenset()
            )
            s2_bound = emit_fx_dag(
                plan.stage2_dag,
                {**leaf_vars, **s1b_bound, acc_root: acc_ssa2},
                df.new_var,
                p2_lines,
                prefix="tcgen05_st_p2",
                skip_nodes=p2_skip_cast,
            )
            if p2_store is not None:
                p2_spec = plan.stage2_dag.output_specs[p2_store.value_node]
                if p2_bypass_src is not None and p2_bypass_src in s2_bound:
                    p2_val_ssa = s2_bound[p2_bypass_src]
                    p2_needs_cast = True
                else:
                    p2_val_ssa = s2_bound[p2_store.value_node]
                    p2_needs_cast = p2_spec.actual_dtype != p2_store.tensor.dtype
                _emit_tma_store_subtile(
                    p2_lines,
                    val_ssa=p2_val_ssa,
                    tile_dtype_str=tile_dtype_str,
                    ttr_rout=ttr_rout,
                    r2s=r2s,
                    trs_rd=trs_rd,
                    trs_sd=trs_sd,
                    c_buf=c_buf,
                    c_stage_idx=c_stage_idx,
                    c_stages=c_stages,
                    epi_bar=epi_bar,
                    epi_warp0=epi_warp0,
                    tma_d_atom=tma_d_atom,
                    bsg_sd=bsg_sd,
                    bsg_gd=bsg_gd,
                    sub_var="_st_s2",
                    c_pipe=c_pipe,
                    needs_cast=p2_needs_cast,
                )
            body_lines.append(
                f"for _st_s2 in cutlass.range({subtile_count_var}):\n"
                + textwrap.indent("\n".join(p2_lines), "    ")
            )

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
        if has_tile_store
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
