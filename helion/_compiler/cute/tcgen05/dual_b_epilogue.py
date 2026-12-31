"""Fused split-half TMEM epilogue emission for dual-accumulator stacked-B
tcgen05 matmuls (``tcgen05/dual_b.py``).

Both accumulators occupy one contiguous ``2 * source_bn``-column TMEM tile:
columns ``0 .. source_bn - 1`` hold ``acc_0`` (e.g. gate) and columns
``source_bn .. 2 * source_bn - 1`` hold ``acc_1`` (e.g. up).  On ``bm=256``
CtaGroup.TWO and 1-CTA tiles, partitioning TMEM with ``epi_tile = (epi_m,
epi_n)`` where ``n_sub = source_bn // epi_n`` gives every epilogue thread the
exact same ``(row, col)`` fragment layout for ``tAcc[..., s]`` (``acc_0``) and
``tAcc[..., s + n_sub]`` (``acc_1``) with zero cross-thread shuffles.  On
``bm=128`` CtaGroup.TWO (``cta_m=64``), hardware places ``acc_0`` in TMEM rows
``0..63`` (warps 0-1) and ``acc_1`` in rows ``64..127`` (warps 2-3), so all 4
warps load in parallel and exchange halves through padded SMEM (``sXchg``)
before TMA-storing the ``source_bn``-wide output and optional pre-activation
(interleaved ``[M, I, 2]`` / ``[M, H, J, 2]`` or chunk ``[M, 2, I]``).
"""

from __future__ import annotations

import ast
import textwrap
from typing import TYPE_CHECKING
from typing import cast

import torch
import torch.fx

from ...ast_extension import expr_from_string
from ...ast_extension import statement_from_string
from ...compile_environment import CompileEnvironment
from ..state import cute_codegen_state
from ..tcgen05_constants import tcgen05_tma_store_extent
from ..tile_ops import cute_tile_begin_expr

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...device_function import DeviceFunction
    from ...inductor_lowering import CodegenState
    from ..cute_epilogue import Tcgen05UnaryEpilogueChain
    from ..cute_epilogue import _AuxiliaryTensorLoadExpr
    from ..cute_epilogue import _LeafBindings
    from ..device_state import CuteTcgen05MatmulPlan
    from ..device_state import CuteTcgen05StoreValue
    from .dual_b import DualBInterleavedStore
    from .dual_b import DualBMatch


def _dual_b_epi_tile_shape(
    *,
    is_two_cta: bool,
    bm: int,
    source_bn: int,
    has_preact: bool = False,
    allow_epi_n64: bool = False,
) -> tuple[int, int]:
    """Return ``(epi_m, epi_n)`` dividing ``(cta_m, source_bn)`` evenly.

    For 128-row non-preact epilogues with ``source_bn >= 64`` when SMEM has
    headroom for the 32 KiB ``(128, 64) x 2`` staging ring, a 64-column
    subtile halves the barrier and TMA-store count (2 subtiles vs 4 for
    ``source_bn = 128``).
    """
    epi_m = bm // 2 if is_two_cta else bm
    cands = (
        (64, 32, 16)
        if (allow_epi_n64 and not has_preact and epi_m == 128)
        else (32, 16)
    )
    for cand in cands:
        if source_bn >= cand and source_bn % cand == 0:
            return epi_m, cand
    return epi_m, source_bn


def _collect_aux_loads(
    chains: tuple[Tcgen05UnaryEpilogueChain, ...],
) -> tuple[
    list[tuple[torch.Tensor, int | None, str]],
    dict[_AuxiliaryTensorLoadExpr, str],
]:
    """Deduplicate validated aux loads across chains by ``(tensor id, broadcast_axis)``.
    Returns ``[(tensor, broadcast_axis, key), ...]`` and a map from each
    ``_AuxiliaryTensorLoadExpr`` leaf to its shared key."""
    seen: dict[tuple[int, int | None], tuple[torch.Tensor, int | None, str]] = {}
    leaf_to_key: dict[_AuxiliaryTensorLoadExpr, str] = {}
    for chain in chains:
        for aux in chain.auxiliary_tensor_loads:
            target = aux.load_node.args[0]
            assert isinstance(target, torch.fx.Node)
            aux_tensor = target.meta.get("val")
            assert isinstance(aux_tensor, torch.Tensor)
            dedup_key = (id(aux_tensor), aux.broadcast_axis)
            if dedup_key not in seen:
                seen[dedup_key] = (aux_tensor, aux.broadcast_axis, f"aux_{len(seen)}")
            leaf_to_key[aux] = seen[dedup_key][2]
    return list(seen.values()), leaf_to_key


def _emit_chain_value(
    chain: Tcgen05UnaryEpilogueChain,
    *,
    acc0_var: str,
    acc1_var: str,
    target_dtype: str,
    new_var: object,
    indent: str,
    aux_locals_by_expr: _LeafBindings | None = None,
) -> tuple[str, str]:
    """Render ``chain`` over ``(acc0_var, acc1_var)`` to a target-dtype value."""
    if not chain.steps:
        return "", f"({acc0_var}).to({target_dtype})"
    chain_bindings: _LeafBindings | None = None
    if aux_locals_by_expr:
        chain_bindings = {
            leaf: aux_locals_by_expr[leaf]
            for leaf in (*chain.auxiliary_tensor_loads, *chain.runtime_scalars)
            if leaf in aux_locals_by_expr
        }
    prelude, expr = chain.render_prelude_and_expr(
        acc0_var,
        new_var,
        indent,
        aux_locals_by_expr=chain_bindings,
        second_carrier_name=acc1_var,
    )
    return prelude, f"({expr}).to({target_dtype})"


def _bind_runtime_scalars(
    df: DeviceFunction,
    chains: Sequence[Tcgen05UnaryEpilogueChain],
    tile_body_lines: list[str],
) -> _LeafBindings:
    """Bind rank-0 device tensor scalars (e.g. ``scale[()]``) once per tile."""
    runtime_scalar_locals: _LeafBindings = {}
    for chain in chains:
        if not chain.steps:
            continue
        rs_prelude, rs_locals = chain.render_runtime_scalar_bindings(df.new_var, "")
        if rs_prelude:
            tile_body_lines.extend(ln for ln in rs_prelude.splitlines() if ln.strip())
        runtime_scalar_locals.update(rs_locals)
    return runtime_scalar_locals


def _emit_predicated_1d_aux_rmem_lines(
    r_aux: str,
    aux_1d: str,
    aux_dtype: str,
    extent: int,
    idx_expr: str,
    loaded_var: str,
    *,
    loop_count: str,
    load_expr: str | None = None,
    packets: tuple[str, str] | None = None,
    indent: str = "",
) -> list[str]:
    """Emit a predicated per-lane load of a 1-D broadcast aux tensor into ``r_aux``.
    ``packets``: a condition, and the copy that loads all lanes where it holds."""
    lines = [
        f"for _aux_k in cutlass.range_constexpr({loop_count}):",
        f"    _aux_idx = {idx_expr}",
        f"    if _aux_idx < cutlass.Int32({extent}):",
        f"        {r_aux}[_aux_k] = {aux_1d}[_aux_idx]",
        "    else:",
        f"        {r_aux}[_aux_k] = {aux_dtype}(0)",
    ]
    if packets is not None:
        whole, copy = packets
        lines = [f"if {whole}:", f"    {copy}", "else:", *(f"    {q}" for q in lines)]
    lines.append(
        f"{loaded_var} = {load_expr if load_expr is not None else f'{r_aux}.load()'}"
    )
    return [indent + line for line in lines]


def _emit_tcgen05_dual_b_swapped_epilogue(
    state: CodegenState,
    *,
    m_index: str,
    n_index: str,
    tcgen05_value: CuteTcgen05StoreValue,
    dual_match: DualBMatch,
) -> list[ast.AST]:
    """Emit the 1-CTA swapped dual-B epilogue (``C^T = [Wg; Wu] @ X^T``).

    The two TMEM slots per stage hold matching tiles indexed by weight
    (``m_index``) and token (``n_index``). Load both into registers, evaluate
    the pointwise chain and store directly without epilogue SMEM. For
    X @ W.T the coalesced SIMT store transposes those coordinates. For
    W @ X.T it keeps their order because the output is column-major.
    """
    df = state.device_function
    backend = CompileEnvironment.current().backend
    assert dual_match.combined_tensor is not None
    assert dual_match.combined_chain is not None
    out_tensor = dual_match.combined_tensor
    out_m, out_n = int(out_tensor.shape[0]), int(out_tensor.shape[1])
    if dual_match.shared_rhs:
        out_m, out_n = out_n, out_m
    out_arg_name = df.tensor_arg(out_tensor).name
    target_dtype = backend.dtype_str(out_tensor.dtype)

    mma_bm = tcgen05_value.bm
    mma_bn = tcgen05_value.bn
    bk = tcgen05_value.bk
    lifecycle = tcgen05_value.lifecycle_context
    epi_tidx = tcgen05_value.epi_tidx
    epi_active = lifecycle.epi_active
    acc_base = tcgen05_value.epi_acc_frag_base
    acc_pipe = lifecycle.acc_pipeline
    acc_cstate = lifecycle.acc_consumer_state
    assert acc_pipe and acc_cstate and epi_tidx and epi_active and acc_base

    tacc_x = df.new_var("tcgen05_dual_sw_tAcc_x")
    tacc_0_init = df.new_var("tcgen05_dual_sw_tAcc0_init")
    tacc_cur0 = df.new_var("tcgen05_dual_sw_tAcc0")
    tacc_cur1 = df.new_var("tcgen05_dual_sw_tAcc1")
    t2r = df.new_var("tcgen05_dual_sw_t2r")
    thr_t2r = df.new_var("tcgen05_dual_sw_thr_t2r")
    ttr_tacc0 = df.new_var("tcgen05_dual_sw_tTR_tAcc0")
    ttr_tacc1 = df.new_var("tcgen05_dual_sw_tTR_tAcc1")
    ttr_r0 = df.new_var("tcgen05_dual_sw_r0")
    ttr_r1 = df.new_var("tcgen05_dual_sw_r1")
    ttr_rout = df.new_var("tcgen05_dual_sw_rOut")
    ttr_c_id = df.new_var("tcgen05_dual_sw_cId")
    copy_op = df.new_var("tcgen05_dual_sw_copy_op")
    acc0_vec = df.new_var("tcgen05_dual_sw_acc0")
    acc1_vec = df.new_var("tcgen05_dual_sw_acc1")

    prelude_lines: list[str] = [
        f"{tacc_x} = cutlass.utils.gemm.sm100.transform_partitioned_tensor_layout({acc_base})",
        f"{tacc_0_init} = {tacc_x}[(None, cutlass.Int32(0)), (None, cutlass.Int32(0)), cutlass.Int32(0)]",
        (
            f"{copy_op} = cutlass.utils.blackwell_helpers.get_tmem_load_op("
            f"({mma_bm}, {mma_bn}, {bk}), cutlass.utils.layout.LayoutEnum.ROW_MAJOR, "
            f"{target_dtype}, cutlass.Float32, ({mma_bm}, {mma_bn}), False)"
        ),
        f"{t2r} = cute.nvgpu.tcgen05.make_tmem_copy({copy_op}, {tacc_0_init})",
        f"{thr_t2r} = {t2r}.get_slice({epi_tidx})",
        f"{ttr_c_id} = {thr_t2r}.partition_D(cute.make_identity_tensor(({mma_bm}, {mma_bn})))",
        f"{ttr_r0} = cute.make_rmem_tensor({ttr_c_id}.shape, cutlass.Float32)",
        f"{ttr_r1} = cute.make_rmem_tensor({ttr_c_id}.shape, cutlass.Float32)",
        f"{ttr_rout} = cute.make_rmem_tensor({ttr_c_id}.shape, {target_dtype})",
    ]

    chain = dual_match.combined_chain
    aux_entries, aux_leaf_to_key = _collect_aux_loads((chain,))
    aux_rmem_vars: dict[str, str] = {}
    aux_tensor_args: dict[str, tuple[str, torch.Tensor, int | None]] = {}
    for aux_tensor, bcast_axis, key in aux_entries:
        aux_arg_name = df.tensor_arg(aux_tensor).name
        aux_tensor_args[key] = (aux_arg_name, aux_tensor, bcast_axis)
        if not (bcast_axis in (0, 1) and mma_bm == 128):
            r_aux = df.new_var(f"tcgen05_dual_sw_rAux_{key}")
            aux_rmem_vars[key] = r_aux
            prelude_lines.append(
                f"{r_aux} = cute.make_rmem_tensor({ttr_c_id}.shape, {backend.dtype_str(aux_tensor.dtype)})"
            )

    tile_body_lines: list[str] = [
        f"{tacc_cur0} = {tacc_x}[(None, cutlass.Int32(0)), (None, cutlass.Int32(0)), {acc_cstate}.index * cutlass.Int32(2)]",
        f"{tacc_cur1} = {tacc_x}[(None, cutlass.Int32(0)), (None, cutlass.Int32(0)), {acc_cstate}.index * cutlass.Int32(2) + cutlass.Int32(1)]",
        f"{ttr_tacc0} = {thr_t2r}.partition_S({tacc_cur0})",
        f"{ttr_tacc1} = {thr_t2r}.partition_S({tacc_cur1})",
    ]

    runtime_scalar_locals = _bind_runtime_scalars(df, (chain,), tile_body_lines)

    aux_loaded_by_key: dict[str, str] = {}
    aux_post_wait_lines: list[str] = []
    for key, (aux_arg_name, aux_tensor, bcast_axis) in aux_tensor_args.items():
        aux_dtype = backend.dtype_str(aux_tensor.dtype)
        loaded_var = df.new_var(f"tcgen05_dual_sw_aux_{key}")
        aux_loaded_by_key[key] = loaded_var
        if bcast_axis in (0, 1):
            # User rowvec (indexed by user N = MMA row = m_index + rc[0]).
            aux_n = int(aux_tensor.shape[-1])
            aux_1d = df.new_var(f"tcgen05_dual_sw_aux1d_{key}")
            tile_body_lines.append(
                f"{aux_1d} = cute.make_tensor({aux_arg_name}.iterator, "
                f"cute.make_layout(({aux_n},), stride=(1,)))"
            )
            if mma_bm == 128:
                row_s = df.new_var(f"tcgen05_dual_sw_rowS_{key}")
                if aux_n % mma_bm == 0:
                    tile_body_lines.append(
                        f"{row_s} = {aux_1d}[cutlass.Int32({m_index}) + {epi_tidx}]"
                    )
                else:
                    row_c = df.new_var(f"tcgen05_dual_sw_rowC_{key}")
                    tile_body_lines.extend(
                        [
                            f"{row_c} = cutlass.Int32({m_index}) + {epi_tidx}",
                            f"{row_s} = {aux_dtype}(0)",
                            f"if {row_c} < cutlass.Int32({aux_n}):",
                            f"    {row_s} = {aux_1d}[{row_c}]",
                        ]
                    )
                aux_post_wait_lines.append(
                    f"{loaded_var} = cute.full({ttr_r0}.shape, {row_s}, {aux_dtype})"
                )
            else:
                r_aux = aux_rmem_vars[key]
                aux_post_wait_lines.extend(
                    _emit_predicated_1d_aux_rmem_lines(
                        r_aux,
                        aux_1d,
                        aux_dtype,
                        aux_n,
                        f"cutlass.Int32({m_index}) + cutlass.Int32({ttr_c_id}[_aux_k][0])",
                        loaded_var,
                        loop_count=f"cute.size({r_aux})",
                    )
                )
        else:
            # User colvec (indexed by user M = MMA col = n_index + rc[1]).
            assert bcast_axis == 2
            aux_m = int(aux_tensor.shape[0])
            aux_1d = df.new_var(f"tcgen05_dual_sw_aux1d_{key}")
            r_aux = aux_rmem_vars[key]
            tile_body_lines.append(
                f"{aux_1d} = cute.make_tensor({aux_arg_name}.iterator, "
                f"cute.make_layout(({aux_m},), stride=(1,)))"
            )
            aux_post_wait_lines.extend(
                _emit_predicated_1d_aux_rmem_lines(
                    r_aux,
                    aux_1d,
                    aux_dtype,
                    aux_m,
                    f"cutlass.Int32({n_index}) + cutlass.Int32({ttr_c_id}[_aux_k][1])",
                    loaded_var,
                    loop_count=f"cute.size({r_aux})",
                )
            )

    aux_bindings: _LeafBindings | None = (
        {
            **runtime_scalar_locals,
            **{leaf: aux_loaded_by_key[key] for leaf, key in aux_leaf_to_key.items()},
        }
        if (aux_leaf_to_key or runtime_scalar_locals)
        else None
    )
    comb_prelude, comb_expr = _emit_chain_value(
        chain,
        acc0_var=acc0_vec,
        acc1_var=acc1_vec,
        target_dtype=target_dtype,
        new_var=df.new_var,
        indent="",
        aux_locals_by_expr=aux_bindings,
    )
    comb_lines = [ln for ln in comb_prelude.splitlines() if ln.strip()]

    # The dual-B swap maps MMA coordinates (n, m) to out[m, n].
    # For A0 @ B, A1 @ B the program already writes the transposed view.
    def store(row: str, col: str) -> str:
        if dual_match.shared_rhs:
            row, col = col, row
        return f"{out_arg_name}[{row}, {col}] = {ttr_rout}[_sw_k]"

    row_expr = f"cutlass.Int32({n_index}) + cutlass.Int32(_sw_rc[1])"
    col_expr = f"cutlass.Int32({m_index}) + cutlass.Int32(_sw_rc[0])"
    store_lines = [
        f"for _sw_k in cutlass.range_constexpr(cute.size({ttr_rout})):",
        f"    _sw_rc = {ttr_c_id}[_sw_k]",
    ]
    if out_m % mma_bn == 0 and out_n % mma_bm == 0:
        store_lines.append(f"    {store(row_expr, col_expr)}")
    else:
        store_lines.extend(
            [
                f"    _sw_m = {row_expr}",
                f"    _sw_n = {col_expr}",
                f"    if _sw_m < cutlass.Int32({out_m}) and _sw_n < cutlass.Int32({out_n}):",
                f"        {store('_sw_m', '_sw_n')}",
            ]
        )

    tile_body_lines.extend(
        [
            f"{acc_pipe}.consumer_wait({acc_cstate})",
            f"cute.copy({t2r}, {ttr_tacc0}, {ttr_r0})",
            f"cute.copy({t2r}, {ttr_tacc1}, {ttr_r1})",
            "cute.arch.fence_view_async_tmem_load()",
            "with cute.arch.elect_one():",
            f"    {acc_pipe}.consumer_release({acc_cstate})",
            f"{acc_cstate}.advance()",
            *aux_post_wait_lines,
            f"{acc0_vec} = {ttr_r0}.load()",
            f"{acc1_vec} = {ttr_r1}.load()",
            *comb_lines,
            f"{ttr_rout}.store({comb_expr})",
            *store_lines,
        ]
    )

    prelude_stmts: list[ast.AST] = [
        statement_from_string(line) for line in prelude_lines
    ]
    tile_body_stmt: ast.AST = statement_from_string(
        f"if {epi_active}:\n" + "\n".join(f"    {ln}" for ln in tile_body_lines)
    )
    main_stmts: list[ast.AST] = [tile_body_stmt]
    if tcgen05_value.use_role_local_epi:
        df.cute_state.register_tcgen05_epi_role_prelude_stmts(prelude_stmts)
        df.cute_state.register_tcgen05_epi_role_stmts(main_stmts)
    else:
        df.cute_state.register_tcgen05_per_tile_stmts([*prelude_stmts, *main_stmts])
    post_loop_lines = lifecycle.render_store_post_loop_lines(tma_store_pipeline_tail="")
    post_loop_stmts: list[ast.AST] = [
        statement_from_string(line) for line in post_loop_lines
    ]
    df.cute_state.register_tcgen05_post_loop_stmts(post_loop_stmts)
    return [
        *(prelude_stmts if tcgen05_value.use_role_local_epi else []),
        *main_stmts,
        *post_loop_stmts,
    ]


def emit_tcgen05_dual_b_epilogue(
    state: CodegenState,
    *,
    tensor: torch.Tensor,
    m_index: str,
    n_index: str,
    tcgen05_value: CuteTcgen05StoreValue,
    matmul_plan: CuteTcgen05MatmulPlan | None,
    dual_match: DualBMatch,
) -> list[ast.AST]:
    """Emit the split-half T2R + fused elementwise + TMA-store epilogue for a
    dual-accumulator stacked-B tcgen05 matmul (or direct transposed SIMT store
    for swapped 1-CTA dual-B decode)."""
    if tcgen05_value.dual_b_swapped:
        return _emit_tcgen05_dual_b_swapped_epilogue(
            state,
            m_index=m_index,
            n_index=n_index,
            tcgen05_value=tcgen05_value,
            dual_match=dual_match,
        )
    df = state.device_function
    lifecycle = tcgen05_value.lifecycle_context
    is_two_cta = lifecycle.is_two_cta
    source_bn = tcgen05_value.dual_b_source_bn
    assert source_bn > 0 and tcgen05_value.bn == 2 * source_bn

    has_combined = dual_match.combined_store is not None
    inter: DualBInterleavedStore | None = dual_match.interleaved_store
    assert has_combined or inter is not None

    c_stages = max(1, tcgen05_value.c_stage_count)
    ab_stages = matmul_plan.ab_stage_count if matmul_plan is not None else 4
    input_dtype_bytes = matmul_plan.input_dtype_bytes if matmul_plan is not None else 2
    two_cta_m128 = is_two_cta and tcgen05_value.bm == 128
    cta_a_rows = tcgen05_value.bm // 2 if is_two_cta else tcgen05_value.bm
    cta_b_rows = source_bn if is_two_cta else 2 * source_bn
    ab_ring_bytes = (
        (cta_a_rows + cta_b_rows) * tcgen05_value.bk * input_dtype_bytes * ab_stages
    )
    sd64_bytes = cta_a_rows * 64 * c_stages * tensor.element_size()
    # Keep >= 8 KiB headroom for barriers/alignment under Blackwell's 227 KiB cap.
    # For transcendental dual-B combines (e.g. SwiGLU/GeGLU), epi_n=64 holds
    # 64 fp32 r0 + 64 fp32 r1 + 32 bf16 rOut + transcendental temps (>255 regs),
    # causing 120-136 B local spills; cap those at epi_n=32 (STACK:0).
    has_transcendentals = (
        dual_match.combined_chain is not None
        and dual_match.combined_chain.transcendental_op_count > 0
    )
    allow_epi_n64 = (
        has_combined
        and not has_transcendentals
        and ab_ring_bytes + sd64_bytes <= 218 * 1024
    )
    epi_m, epi_n = _dual_b_epi_tile_shape(
        is_two_cta=is_two_cta,
        bm=tcgen05_value.bm,
        source_bn=source_bn,
        has_preact=inter is not None,
        allow_epi_n64=allow_epi_n64,
    )
    n_sub = source_bn // epi_n
    backend = CompileEnvironment.current().backend
    target_dtype = backend.dtype_str(tensor.dtype)
    d_layout = "cutlass.utils.layout.LayoutEnum.ROW_MAJOR"
    wrapper_plans = cute_codegen_state(state.codegen).wrapper_plans
    batch_index = (
        cute_tile_begin_expr(state.codegen, dual_match.batch_block_id)
        if dual_match.batch_block_id is not None
        else None
    )

    # Register host TMA store plan for the combined output ``out[M, I]``.
    tensor_name = ""
    tma_d_atom = ""
    tma_d_tensor = ""
    prefix = tail = 0
    if has_combined:
        assert dual_match.combined_tensor is not None
        output = dual_match.combined_tensor
        tensor_name = df.tensor_arg(output).name
        # A padded BF16 row of 133 columns can use TMA for 128. The last
        # packet has only five values, even when the row stride is aligned.
        m_dim, n_dim = (1, 0) if dual_match.shared_rhs else (0, 1)
        width = int(output.shape[n_dim])
        prefix = tcgen05_tma_store_extent(width, output.element_size())
        tail = width - prefix
        df.placeholder_args.add(tensor_name)
        tma_d_atom = tcgen05_value.tma_store_atom
        tma_d_tensor = tcgen05_value.tma_store_tensor
        assert tma_d_atom and tma_d_tensor
        df.wrapper_only_params.extend([tma_d_atom, tma_d_tensor])
        wrapper_plans.append(
            {
                "kind": "tcgen05_d_tma",
                "d_name": tensor_name,
                **(
                    {
                        "d_flat_view": {
                            "rank": 2,
                            "shape": [int(output.shape[m_dim]), prefix or width],
                            "stride_dims": [m_dim, n_dim],
                            "min_sizes": list(output.shape),
                        }
                    }
                    if dual_match.shared_rhs or tail
                    else {}
                ),
                "bm": tcgen05_value.bm,
                "bn": source_bn,
                "c_stage_count": c_stages,
                "output_dtype": target_dtype,
                "epi_tile_m": epi_m,
                "epi_tile_n": epi_n,
                "d_store_box_n": epi_n,
                "kernel_args": [tma_d_atom, tma_d_tensor],
            }
        )

    # Optional interleaved (``[M, I, 2]`` / ``[M, H, J, 2]``) or chunk
    # (``[M, 2, I]``) pre-activation pair TMA store.
    is_chunk_pre = inter is not None and inter.chunk
    tma_pre_atom = ""
    tma_pre_tensor = ""
    tma_pre1_atom = ""
    tma_pre1_tensor = ""
    pre_dtype = target_dtype
    pre_prefix = pre_tail = 0
    pre_tensor_name = ""
    if inter is not None:
        pre_tensor_name = df.tensor_arg(inter.tensor).name
        # A column is a pair for [M, I, 2], one element per map for [M, 2, I].
        elements = 1 if is_chunk_pre else 2
        width = int(inter.tensor.shape[-1 if is_chunk_pre else -2])
        pre_prefix = tcgen05_tma_store_extent(
            width, elements * inter.tensor.element_size()
        )
        pre_tail = width - pre_prefix
        df.placeholder_args.add(pre_tensor_name)
        pre_bounds = (
            {"d_extents": [int(inter.tensor.shape[0]), pre_prefix * elements]}
            if pre_tail and pre_prefix
            else {}
        )
        if pre_tail:
            # The map can stop at 132 columns while direct stores write
            # column 132. Validate the full destination at launch.
            pre_bounds["d_pair_min_sizes"] = list(inter.tensor.shape)
        if has_combined:
            from ..cute_mma import _add_alias_plan

            _add_alias_plan(
                wrapper_plans,
                {
                    "kind": "helion_mma_dag_alias",
                    "family": "dual-B tcgen05 epilogue",
                    "tensor_names": [tensor_name, pre_tensor_name],
                    "stored": [True, True],
                },
            )
        pre_dtype = backend.dtype_str(inter.tensor.dtype)
        if is_chunk_pre:
            assert has_combined
            tma_pre_atom = df.new_var("tcgen05_tma_pre0_atom")
            tma_pre_tensor = df.new_var("tcgen05_tma_pre0_tensor")
            tma_pre1_atom = df.new_var("tcgen05_tma_pre1_atom")
            tma_pre1_tensor = df.new_var("tcgen05_tma_pre1_tensor")
            df.wrapper_only_params.extend(
                [tma_pre_atom, tma_pre_tensor, tma_pre1_atom, tma_pre1_tensor]
            )
            for slot_idx, (atom_v, tensor_v) in enumerate(
                ((tma_pre_atom, tma_pre_tensor), (tma_pre1_atom, tma_pre1_tensor))
            ):
                wrapper_plans.append(
                    {
                        "kind": "tcgen05_d_tma",
                        "d_name": pre_tensor_name,
                        "bm": tcgen05_value.bm,
                        "bn": source_bn,
                        "c_stage_count": c_stages,
                        "output_dtype": pre_dtype,
                        "epi_tile_m": epi_m,
                        "epi_tile_n": epi_n,
                        "d_store_box_n": epi_n,
                        "d_chunk_slot": slot_idx,
                        **pre_bounds,
                        "kernel_args": [atom_v, tensor_v],
                    }
                )
        else:
            if has_combined:
                tma_pre_atom = df.new_var("tcgen05_tma_pre_atom")
                tma_pre_tensor = df.new_var("tcgen05_tma_pre_tensor")
            else:
                tma_pre_atom = tcgen05_value.tma_store_atom
                tma_pre_tensor = tcgen05_value.tma_store_tensor
                assert tma_pre_atom and tma_pre_tensor
            df.wrapper_only_params.extend([tma_pre_atom, tma_pre_tensor])
            pre_plan: dict[str, object] = {
                "kind": "tcgen05_d_tma",
                "d_name": pre_tensor_name,
                **pre_bounds,
                "bm": tcgen05_value.bm,
                "bn": 2 * source_bn,
                "c_stage_count": c_stages,
                "output_dtype": pre_dtype,
                "epi_tile_m": epi_m,
                "epi_tile_n": 2 * epi_n,
                "d_store_box_n": 2 * epi_n,
                "kernel_args": [tma_pre_atom, tma_pre_tensor],
            }
            pre_plan["d_interleaved_pair"] = True
            if inter.batched:
                pre_plan["d_leading_passthrough"] = True
            wrapper_plans.append(pre_plan)

    # Collect validated auxiliary loads (2-D exact, 1-D/2-D rowvec, 1-D/2-D colvec).
    all_chains: list[Tcgen05UnaryEpilogueChain] = []
    if dual_match.combined_chain is not None:
        all_chains.append(dual_match.combined_chain)
    if inter is not None:
        all_chains.extend([inter.chain0, inter.chain1])
    aux_entries, aux_leaf_to_key = _collect_aux_loads(tuple(all_chains))
    aux_tensor_args: dict[str, tuple[str, torch.Tensor, int | None]] = {}
    for aux_tensor, bcast_axis, key in aux_entries:
        aux_arg_name = df.tensor_arg(aux_tensor).name
        aux_tensor_args[key] = (aux_arg_name, aux_tensor, bcast_axis)

    # Allocate SMEM staging buffers + TMA store pipeline + epilogue sync barrier.
    smem_d_layout = df.new_var("tcgen05_dual_sD_layout") if has_combined else ""
    smem_d_ptr = df.new_var("tcgen05_dual_sD_ptr") if has_combined else ""
    smem_d = df.new_var("tcgen05_dual_sD") if has_combined else ""
    c_pipe_group = df.new_var("tcgen05_dual_c_pipe_group")
    c_pipe = df.new_var("tcgen05_dual_c_pipe")
    c_stage_idx = df.new_var("tcgen05_dual_c_stage")
    epi_bar = df.new_var("tcgen05_dual_epi_bar")
    epi_threads = tcgen05_value.epi_warp_count * 32
    epi_bar_id = tcgen05_value.epilog_sync_barrier_id or 2

    smem_pre_layout = (
        df.new_var("tcgen05_dual_sPre_layout") if inter is not None else ""
    )
    smem_pre_ptr = df.new_var("tcgen05_dual_sPre_ptr") if inter is not None else ""
    smem_pre = df.new_var("tcgen05_dual_sPre") if inter is not None else ""
    smem_pre1_ptr = df.new_var("tcgen05_dual_sPre1_ptr") if is_chunk_pre else ""
    smem_pre1 = df.new_var("tcgen05_dual_sPre1") if is_chunk_pre else ""
    use_4warp_m128 = (
        two_cta_m128 and not aux_tensor_args and epi_n >= 32 and epi_n % 2 == 0
    )
    half_n = epi_n // 2
    sxchg_ptr = df.new_var("tcgen05_dual_sXchg_ptr") if two_cta_m128 else ""
    sxchg = df.new_var("tcgen05_dual_sXchg") if two_cta_m128 else ""
    sxchg1_ptr = df.new_var("tcgen05_dual_sXchg1_ptr") if use_4warp_m128 else ""
    sxchg1 = df.new_var("tcgen05_dual_sXchg1") if use_4warp_m128 else ""
    sxchg_stride = (half_n + 4) if use_4warp_m128 else (epi_n + 4)

    prefix_lines: list[str] = []
    if has_combined:
        prefix_lines.extend(
            [
                (
                    f"{smem_d_layout} = cutlass.utils.blackwell_helpers.make_smem_layout_epi("
                    f"{target_dtype}, {d_layout}, ({epi_m}, {epi_n}), {c_stages})"
                ),
                (
                    f"{smem_d_ptr} = cute.arch.alloc_smem("
                    f"{target_dtype}, cute.cosize({smem_d_layout}.outer), alignment=1024)"
                ),
                (
                    f"{smem_d} = cute.make_tensor("
                    f"cute.recast_ptr({smem_d_ptr}, {smem_d_layout}.inner, dtype={target_dtype}), "
                    f"{smem_d_layout}.outer)"
                ),
            ]
        )
    prefix_lines.extend(
        [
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
                f"barrier_id={epi_bar_id}, num_threads={epi_threads})"
            ),
        ]
    )
    if inter is not None:
        pre_box_n = epi_n if is_chunk_pre else 2 * epi_n
        prefix_lines.extend(
            [
                (
                    f"{smem_pre_layout} = cutlass.utils.blackwell_helpers.make_smem_layout_epi("
                    f"{pre_dtype}, {d_layout}, ({epi_m}, {pre_box_n}), {c_stages})"
                ),
                (
                    f"{smem_pre_ptr} = cute.arch.alloc_smem("
                    f"{pre_dtype}, cute.cosize({smem_pre_layout}.outer), alignment=1024)"
                ),
                (
                    f"{smem_pre} = cute.make_tensor("
                    f"cute.recast_ptr({smem_pre_ptr}, {smem_pre_layout}.inner, dtype={pre_dtype}), "
                    f"{smem_pre_layout}.outer)"
                ),
            ]
        )
        if is_chunk_pre:
            prefix_lines.extend(
                [
                    (
                        f"{smem_pre1_ptr} = cute.arch.alloc_smem("
                        f"{pre_dtype}, cute.cosize({smem_pre_layout}.outer), alignment=1024)"
                    ),
                    (
                        f"{smem_pre1} = cute.make_tensor("
                        f"cute.recast_ptr({smem_pre1_ptr}, {smem_pre_layout}.inner, dtype={pre_dtype}), "
                        f"{smem_pre_layout}.outer)"
                    ),
                ]
            )
    if use_4warp_m128:
        # 4-warp parallel split-N exchange on bm=128 CtaGroup.TWO: warps 0-1
        # publish right half of acc_0 into sXchg0 and warps 2-3 publish left
        # half of acc_1 into sXchg1, so all 4 warps compute epi_n/2 columns in
        # parallel (2x MUFU throughput and half the SMEM exchange traffic).
        prefix_lines.extend(
            [
                f"{sxchg_ptr} = cute.arch.alloc_smem(cutlass.Float32, {64 * sxchg_stride}, alignment=16)",
                f"{sxchg} = cute.make_tensor({sxchg_ptr}, cute.make_layout((64, {half_n}), stride=({sxchg_stride}, 1)))",
                f"{sxchg1_ptr} = cute.arch.alloc_smem(cutlass.Float32, {64 * sxchg_stride}, alignment=16)",
                f"{sxchg1} = cute.make_tensor({sxchg1_ptr}, cute.make_layout((64, {half_n}), stride=({sxchg_stride}, 1)))",
            ]
        )
    elif two_cta_m128:
        # On bm=128 CtaGroup.TWO (cta_m=64), hardware places acc_0 in TMEM rows
        # 0..63 (warps 0-1) and acc_1 in TMEM rows 64..127 (warps 2-3). Warps
        # 2-3 publish acc_1 into sXchg (padded +4 floats for 16B alignment and
        # zero bank conflicts) so warps 0-1 combine both halves.
        prefix_lines.extend(
            [
                f"{sxchg_ptr} = cute.arch.alloc_smem(cutlass.Float32, {64 * sxchg_stride}, alignment=16)",
                f"{sxchg} = cute.make_tensor({sxchg_ptr}, cute.make_layout((64, {epi_n}), stride=({sxchg_stride}, 1)))",
            ]
        )
    prefix_stmts = [statement_from_string(line) for line in prefix_lines]

    # Epilogue role prelude: T2R, R2S, register fragments, and descriptor prefetch.
    tacc_x = df.new_var("tcgen05_dual_tAcc_x")
    tacc_tile0 = df.new_var("tcgen05_dual_tAcc_tile0")
    tacc_epi0 = df.new_var("tcgen05_dual_tAcc_epi0")
    copy_op = df.new_var("tcgen05_dual_copy_op")
    t2r = df.new_var("tcgen05_dual_t2r")
    thr_t2r = df.new_var("tcgen05_dual_thr_t2r")
    ttr_r0 = df.new_var("tcgen05_dual_r0")
    ttr_r1 = df.new_var("tcgen05_dual_r1")
    ttr_rout = df.new_var("tcgen05_dual_rOut") if has_combined else ""
    r2s = df.new_var("tcgen05_dual_r2s") if has_combined else ""
    thr_r2s = df.new_var("tcgen05_dual_thr_r2s") if has_combined else ""
    trs_rd = df.new_var("tcgen05_dual_tRS_rD") if has_combined else ""
    trs_sd = df.new_var("tcgen05_dual_tRS_sD") if has_combined else ""
    epi_tidx = tcgen05_value.epi_tidx
    warp_idx = tcgen05_value.warp_idx
    epi_leader = tcgen05_value.epi_leader or f"{warp_idx} == cutlass.Int32(0)"
    cta_v = df.new_var("tcgen05_dual_cta_v") if is_two_cta else ""

    tmem_load_m = cta_a_rows if two_cta_m128 else tcgen05_value.bm
    t2r_pair = df.new_var("tcgen05_dual_t2r_pair") if two_cta_m128 else ""
    thr_t2r_pair = df.new_var("tcgen05_dual_thr_t2r_pair") if two_cta_m128 else ""
    ttr_r0_flat = df.new_var("tcgen05_dual_r0_flat") if two_cta_m128 else ""
    ttr_r1_flat = df.new_var("tcgen05_dual_r1_flat") if two_cta_m128 else ""
    r0_lo_4w = df.new_var("tcgen05_dual_r0_lo") if use_4warp_m128 else ""
    r0_hi_4w = df.new_var("tcgen05_dual_r0_hi") if use_4warp_m128 else ""
    r_ha_4w = df.new_var("tcgen05_dual_rHalfA") if use_4warp_m128 else ""
    r_hb_4w = df.new_var("tcgen05_dual_rHalfB") if use_4warp_m128 else ""
    row4_var = df.new_var("tcgen05_dual_row4") if use_4warp_m128 else ""
    half4_var = df.new_var("tcgen05_dual_half4") if use_4warp_m128 else ""
    epi_pair_expr = (
        f"(cute.make_layout(64), cute.make_layout(({epi_n}, 2), stride=(1, {source_bn})))"
        if two_cta_m128
        else ""
    )
    prelude_lines = [
        f"{c_stage_idx} = cutlass.Int32(0)",
        *(
            [
                f"if {epi_leader}:\n    cute.nvgpu.cpasync.prefetch_descriptor({tma_d_atom})"
            ]
            if has_combined
            else []
        ),
        (
            f"{tacc_x} = cutlass.utils.gemm.sm100."
            f"transform_partitioned_tensor_layout({tcgen05_value.epi_acc_frag_base})"
        ),
        f"{tacc_tile0} = {tacc_x}[(None, cutlass.Int32(0)), (None, cutlass.Int32(0)), cutlass.Int32(0)]",
        *(
            []
            if two_cta_m128
            else [
                f"{tacc_epi0} = cute.flat_divide({tacc_tile0}, ({epi_m}, {epi_n}))",
                (
                    f"{copy_op} = cutlass.utils.blackwell_helpers.get_tmem_load_op("
                    f"({tmem_load_m}, {tcgen05_value.bn}, {tcgen05_value.bk}), "
                    f"{d_layout}, {target_dtype}, cutlass.Float32, ({epi_m}, {epi_n}), {is_two_cta!s})"
                ),
                f"{t2r} = cute.nvgpu.tcgen05.make_tmem_copy({copy_op}, {tacc_epi0}[None, None, 0, 0])",
                f"{thr_t2r} = {t2r}.get_slice({epi_tidx})",
            ]
        ),
    ]
    if two_cta_m128:
        tacc_epi_pair0 = df.new_var("tcgen05_dual_tAcc_epiPair0")
        copy_op_pair = df.new_var("tcgen05_dual_copy_op_pair")
        prelude_lines.extend(
            [
                f"{tacc_epi_pair0} = cute.flat_divide({tacc_tile0}, {epi_pair_expr})",
                (
                    f"{copy_op_pair} = cutlass.utils.blackwell_helpers.get_tmem_load_op("
                    f"(64, {tcgen05_value.bn}, {tcgen05_value.bk}), "
                    f"{d_layout}, {target_dtype}, cutlass.Float32, {epi_pair_expr}, True)"
                ),
                f"{t2r_pair} = cute.nvgpu.tcgen05.make_tmem_copy({copy_op_pair}, {tacc_epi_pair0}[None, None, 0, 0])",
                f"{thr_t2r_pair} = {t2r_pair}.get_slice({epi_tidx})",
                (
                    f"{ttr_r0} = cute.make_rmem_tensor("
                    f"{thr_t2r_pair}.partition_D(cute.make_identity_tensor((64, ({epi_n}, 2)))).shape, "
                    "cutlass.Float32)"
                ),
                *(
                    [
                        f"{r0_lo_4w} = cute.make_tensor({ttr_r0}.iterator, cute.make_layout(({half_n},), stride=(1,)))",
                        f"{r0_hi_4w} = cute.make_tensor({ttr_r0}.iterator + cutlass.Int32({half_n}), cute.make_layout(({half_n},), stride=(1,)))",
                        f"{r_ha_4w} = cute.make_rmem_tensor(({half_n},), cutlass.Float32)",
                        f"{r_hb_4w} = cute.make_rmem_tensor(({half_n},), cutlass.Float32)",
                        f"{row4_var} = {epi_tidx} % cutlass.Int32(64)",
                        f"{half4_var} = {epi_tidx} // cutlass.Int32(64)",
                    ]
                    if use_4warp_m128
                    else [
                        f"{ttr_r1} = cute.make_rmem_tensor({ttr_r0}.shape, cutlass.Float32)",
                        f"{ttr_r0_flat} = cute.make_tensor({ttr_r0}.iterator, cute.make_layout(({epi_n},), stride=(1,)))",
                        f"{ttr_r1_flat} = cute.make_tensor({ttr_r1}.iterator, cute.make_layout(({epi_n},), stride=(1,)))",
                    ]
                ),
            ]
        )
    else:
        prelude_lines.extend(
            [
                f"{ttr_r0} = cute.make_rmem_tensor({thr_t2r}.partition_D(cute.make_identity_tensor(({epi_m}, {epi_n}))).shape, cutlass.Float32)",
                f"{ttr_r1} = cute.make_rmem_tensor({ttr_r0}.shape, cutlass.Float32)",
            ]
        )
    ttr_rout_flat = (
        df.new_var("tcgen05_dual_rOut_flat")
        if (has_combined and two_cta_m128 and not use_4warp_m128)
        else ""
    )
    if has_combined:
        if use_4warp_m128:
            prelude_lines.append(
                f"{ttr_rout} = cute.make_rmem_tensor(({half_n},), {target_dtype})"
            )
        elif two_cta_m128:
            prelude_lines.extend(
                [
                    f"{ttr_rout} = cute.make_rmem_tensor({ttr_r0}.shape, {target_dtype})",
                    f"{ttr_rout_flat} = cute.make_tensor({ttr_rout}.iterator, cute.make_layout(({epi_n},), stride=(1,)))",
                ]
            )
        else:
            prelude_lines.extend(
                [
                    f"{ttr_rout} = cute.make_rmem_tensor({ttr_r0}.shape, {target_dtype})",
                    (
                        f"{r2s} = cute.make_tiled_copy_D("
                        f"cutlass.utils.blackwell_helpers.get_smem_store_op("
                        f"{d_layout}, {target_dtype}, cutlass.Float32, {t2r}), {t2r})"
                    ),
                    f"{thr_r2s} = {r2s}.get_slice({epi_tidx})",
                    f"{trs_rd} = {thr_r2s}.retile({ttr_rout})",
                    f"{trs_sd} = {thr_r2s}.partition_D({smem_d})",
                ]
            )
    if is_two_cta:
        prelude_lines.append(
            f"{cta_v} = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()) % cutlass.Int32(2)"
        )

    # Extra prelude for optional interleaved or chunk pair store.
    ttr_rpre = ""
    ttr_rpre1 = ""
    r2s_pre = ""
    trs_rpre = ""
    trs_rpre1 = ""
    trs_spre = ""
    trs_spre1 = ""
    ttr_c_id = ""
    cluster_n = matmul_plan.cluster_n if matmul_plan is not None else 1
    aux_n_mult = source_bn * max(1, cluster_n)
    use_vec_pre_r2s = epi_m == 128 or two_cta_m128

    def _aux_needs_c_id(aux_t: torch.Tensor, bcast_axis: int | None) -> bool:
        if bcast_axis is None:
            return (
                int(aux_t.shape[0]) % tcgen05_value.bm != 0
                or int(aux_t.shape[1]) % aux_n_mult != 0
            )
        if bcast_axis in (0, 1):
            return int(aux_t.shape[-1]) % aux_n_mult != 0
        # Colvec on DP=16 (epi_m == 64, 1-CTA bm=64) needs per-lane row coords.
        return epi_m != 128

    need_c_id = not two_cta_m128 and (
        (inter is not None and not is_chunk_pre and not use_vec_pre_r2s)
        or any(
            _aux_needs_c_id(aux_t, bcast_axis)
            for _arg, aux_t, bcast_axis in aux_tensor_args.values()
        )
    )
    if inter is not None:
        prelude_lines.append(
            f"if {epi_leader}:\n    cute.nvgpu.cpasync.prefetch_descriptor({tma_pre_atom})"
        )
        if is_chunk_pre:
            prelude_lines.append(
                f"if {epi_leader}:\n    cute.nvgpu.cpasync.prefetch_descriptor({tma_pre1_atom})"
            )
            ttr_rpre = df.new_var("tcgen05_dual_rPre0")
            ttr_rpre1 = df.new_var("tcgen05_dual_rPre1")
            if use_4warp_m128:
                prelude_lines.extend(
                    [
                        f"{ttr_rpre} = cute.make_rmem_tensor(({half_n},), {pre_dtype})",
                        f"{ttr_rpre1} = cute.make_rmem_tensor(({half_n},), {pre_dtype})",
                    ]
                )
            else:
                assert not two_cta_m128
                r2s_pre = df.new_var("tcgen05_dual_r2s_pre")
                thr_r2s_pre = df.new_var("tcgen05_dual_thr_r2s_pre")
                trs_rpre = df.new_var("tcgen05_dual_tRS_rPre0")
                trs_rpre1 = df.new_var("tcgen05_dual_tRS_rPre1")
                trs_spre = df.new_var("tcgen05_dual_tRS_sPre0")
                trs_spre1 = df.new_var("tcgen05_dual_tRS_sPre1")
                prelude_lines.extend(
                    [
                        (
                            f"{r2s_pre} = cute.make_tiled_copy_D("
                            f"cutlass.utils.blackwell_helpers.get_smem_store_op("
                            f"{d_layout}, {pre_dtype}, cutlass.Float32, {t2r}), {t2r})"
                        ),
                        f"{thr_r2s_pre} = {r2s_pre}.get_slice({epi_tidx})",
                        f"{ttr_rpre} = cute.make_rmem_tensor({ttr_r0}.shape, {pre_dtype})",
                        f"{ttr_rpre1} = cute.make_rmem_tensor({ttr_r0}.shape, {pre_dtype})",
                        f"{trs_rpre} = {thr_r2s_pre}.retile({ttr_rpre})",
                        f"{trs_rpre1} = {thr_r2s_pre}.retile({ttr_rpre1})",
                        f"{trs_spre} = {thr_r2s_pre}.partition_D({smem_pre})",
                        f"{trs_spre1} = {thr_r2s_pre}.partition_D({smem_pre1})",
                    ]
                )
        elif use_4warp_m128:
            ttr_rpre = df.new_var("tcgen05_dual_rPre")
            prelude_lines.append(
                f"{ttr_rpre} = cute.make_rmem_tensor(({2 * half_n},), {pre_dtype})"
            )
        elif use_vec_pre_r2s:
            tacc_epi2 = "" if two_cta_m128 else df.new_var("tcgen05_dual_tAcc_epi2")
            copy_op2 = df.new_var("tcgen05_dual_copy_op2")
            t2r2 = df.new_var("tcgen05_dual_t2r2")
            r2s_pre = df.new_var("tcgen05_dual_r2s_pre")
            thr_r2s_pre = df.new_var("tcgen05_dual_thr_r2s_pre")
            ttr_rpre = df.new_var("tcgen05_dual_rPre")
            trs_rpre = df.new_var("tcgen05_dual_tRS_rPre")
            trs_spre = df.new_var("tcgen05_dual_tRS_sPre")
            # Layout-only dummy TMEM tensor at address 0: ``t2r2`` is never
            # used to load TMEM, only to derive ``r2s_pre``'s 2-warp store
            # atom over ``(64, 2 * epi_n)`` without crossing into TMEM row 64
            # when ``source_bn == 32``.
            tacc_epi2_src = (
                f"cute.make_tensor("
                f"cute.make_ptr(cutlass.Float32, 0, cute.AddressSpace.tmem), "
                f"cute.make_layout((64, {2 * epi_n}), stride=(65536, 1)))"
                if two_cta_m128
                else f"{tacc_epi2}[None, None, 0, 0]"
            )
            prelude_lines.extend(
                [
                    *(
                        []
                        if two_cta_m128
                        else [
                            f"{tacc_epi2} = cute.flat_divide({tacc_tile0}, ({epi_m}, {2 * epi_n}))"
                        ]
                    ),
                    (
                        f"{copy_op2} = cutlass.utils.blackwell_helpers.get_tmem_load_op("
                        f"({tmem_load_m}, {tcgen05_value.bn}, {tcgen05_value.bk}), "
                        f"{d_layout}, {pre_dtype}, cutlass.Float32, ({epi_m}, {2 * epi_n}), {is_two_cta!s})"
                    ),
                    f"{t2r2} = cute.nvgpu.tcgen05.make_tmem_copy({copy_op2}, {tacc_epi2_src})",
                    (
                        f"{r2s_pre} = cute.make_tiled_copy_D("
                        f"cutlass.utils.blackwell_helpers.get_smem_store_op("
                        f"{d_layout}, {pre_dtype}, cutlass.Float32, {t2r2}), {t2r2})"
                    ),
                    f"{thr_r2s_pre} = {r2s_pre}.get_slice({epi_tidx})",
                    f"{ttr_rpre} = cute.make_rmem_tensor({t2r2}.get_slice({epi_tidx}).partition_D(cute.make_identity_tensor(({epi_m}, {2 * epi_n}))).shape, {pre_dtype})",
                    f"{trs_rpre} = {thr_r2s_pre}.retile({ttr_rpre})",
                    f"{trs_spre} = {thr_r2s_pre}.partition_D({smem_pre})",
                ]
            )
    if need_c_id:
        ttr_c_id = df.new_var("tcgen05_dual_tTR_cId")
        prelude_lines.append(
            f"{ttr_c_id} = {thr_t2r}.partition_D(cute.make_identity_tensor(({epi_m}, {epi_n})))"
        )
    # Pre-wait register hoisting: for n_sub <= 2 aux loads (e.g. cos/sin on
    # D=64/128), load every subtile before acc_pipeline.consumer_wait so
    # GMEM/L2 latency hides behind the MMA mainloop. On two_cta_m128 (dp=32),
    # each active thread owns one row so partial-M shapes (e.g. M=16 RoPE) also
    # hoist with a single row predicate + 128-bit autovec_copy when N aligns.

    def _aux_can_hoist_pre_wait(aux_t: torch.Tensor, bcast_axis: int | None) -> bool:
        if bcast_axis == 2:
            # DP=32 colvec hoists a single scalar load per thread; DP=16 loads per tile.
            return True
        if bcast_axis in (0, 1):
            return int(aux_t.shape[-1]) % aux_n_mult == 0
        return (two_cta_m128 or int(aux_t.shape[0]) % tcgen05_value.bm == 0) and int(
            aux_t.shape[1]
        ) % aux_n_mult == 0

    hoist_aux_pre_wait = n_sub <= 2 and all(
        _aux_can_hoist_pre_wait(aux_t, bcast_axis)
        for _arg, aux_t, bcast_axis in aux_tensor_args.values()
    )
    aux_rmem_vars: dict[str, str] = {}
    for key, (_aux_arg, aux_tensor, bcast_axis) in aux_tensor_args.items():
        if bcast_axis == 2 and (two_cta_m128 or epi_m == 128):
            # DP=32 colvec binds one scalar per thread directly; no rmem buffer needed.
            continue
        r_aux = df.new_var(f"tcgen05_dual_rAux_{key}")
        aux_rmem_vars[key] = r_aux
        if two_cta_m128:
            if hoist_aux_pre_wait:
                prelude_lines.append(
                    f"{r_aux} = cute.make_rmem_tensor(({epi_n}, {n_sub}), {backend.dtype_str(aux_tensor.dtype)})"
                )
            else:
                prelude_lines.append(
                    f"{r_aux} = cute.make_rmem_tensor(({epi_n},), {backend.dtype_str(aux_tensor.dtype)})"
                )
        elif hoist_aux_pre_wait and bcast_axis != 2:
            prelude_lines.append(
                f"{r_aux} = cute.make_rmem_tensor("
                f"{thr_t2r}.partition_D(cute.flat_divide("
                f"cute.make_identity_tensor(({epi_m}, {source_bn})), "
                f"({epi_m}, {epi_n}))).shape, "
                f"{backend.dtype_str(aux_tensor.dtype)})"
            )
        else:
            prelude_lines.append(
                f"{r_aux} = cute.make_rmem_tensor({ttr_r0}.shape, {backend.dtype_str(aux_tensor.dtype)})"
            )

    if tcgen05_value.use_role_local_epi:
        prelude_stmts = [statement_from_string(line) for line in prelude_lines]
        df.cute_state.register_tcgen05_epi_role_prelude_stmts(prelude_stmts)
        flat_prelude_lines: list[str] = []
    else:
        prelude_stmts = []
        flat_prelude_lines = prelude_lines

    # Per-tile body inside ``if epi_active:``.
    tacc_tile = df.new_var("tcgen05_dual_tAcc_cur")
    tacc_epi = df.new_var("tcgen05_dual_tAcc_cur_epi")
    ttr_tacc = df.new_var("tcgen05_dual_tTR_tAcc")
    gd_tile = df.new_var("tcgen05_dual_gD_tile") if has_combined else ""
    gd_epi = df.new_var("tcgen05_dual_gD_epi") if has_combined else ""
    bsg_sd = df.new_var("tcgen05_dual_bSG_sD") if has_combined else ""
    bsg_gd = df.new_var("tcgen05_dual_bSG_gD") if has_combined else ""
    acc0_vec = df.new_var("tcgen05_dual_acc0")
    acc1_vec = df.new_var("tcgen05_dual_acc1")
    c_buf = df.new_var("tcgen05_dual_c_buf")

    if is_two_cta:
        m_tile_expr = f"(({m_index}) // cutlass.Int32({tcgen05_value.bm})) * cutlass.Int32(2) + {cta_v}"
        m_row_base_expr = f"({m_index}) + {cta_v} * cutlass.Int32({epi_m})"
    else:
        m_tile_expr = f"({m_index}) // cutlass.Int32({tcgen05_value.bm})"
        m_row_base_expr = m_index
    n_tile_expr = f"({n_index}) // cutlass.Int32({source_bn})"

    if two_cta_m128:
        tile_body_lines = [
            f"{tacc_tile} = {tacc_x}[(None, cutlass.Int32(0)), (None, cutlass.Int32(0)), {lifecycle.acc_consumer_state}.index]",
            f"{tacc_epi} = cute.flat_divide({tacc_tile}, {epi_pair_expr})",
            f"{ttr_tacc} = {thr_t2r_pair}.partition_S({tacc_epi})",
        ]
    else:
        tile_body_lines = [
            f"{tacc_tile} = {tacc_x}[(None, cutlass.Int32(0)), (None, cutlass.Int32(0)), {lifecycle.acc_consumer_state}.index]",
            f"{tacc_epi} = cute.flat_divide({tacc_tile}, ({epi_m}, {epi_n}))",
            f"{ttr_tacc} = {thr_t2r}.partition_S({tacc_epi})",
        ]
    if has_combined:
        tile_body_lines.extend(
            [
                f"{gd_tile} = cute.local_tile({tma_d_tensor}, ({epi_m}, {source_bn}), ({m_tile_expr}, {n_tile_expr}))",
                f"{gd_epi} = cute.flat_divide({gd_tile}, ({epi_m}, {epi_n}))",
                (
                    f"{bsg_sd}, {bsg_gd} = cute.nvgpu.cpasync.tma_partition("
                    f"{tma_d_atom}, 0, cute.make_layout(1), "
                    f"cute.group_modes({smem_d}, 0, 2), cute.group_modes({gd_epi}, 0, 2))"
                ),
            ]
        )
    bsg_spre = ""
    bsg_gpre = ""
    bsg_spre1 = ""
    bsg_gpre1 = ""
    if inter is not None:
        gpre_tile = df.new_var("tcgen05_dual_gPre_tile")
        gpre_epi = df.new_var("tcgen05_dual_gPre_epi")
        bsg_spre = df.new_var("tcgen05_dual_bSG_sPre")
        bsg_gpre = df.new_var("tcgen05_dual_bSG_gPre")
        if is_chunk_pre:
            gpre1_tile = df.new_var("tcgen05_dual_gPre1_tile")
            gpre1_epi = df.new_var("tcgen05_dual_gPre1_epi")
            bsg_spre1 = df.new_var("tcgen05_dual_bSG_sPre1")
            bsg_gpre1 = df.new_var("tcgen05_dual_bSG_gPre1")
            tile_body_lines.extend(
                [
                    f"{gpre_tile} = cute.local_tile({tma_pre_tensor}, ({epi_m}, {source_bn}), ({m_tile_expr}, {n_tile_expr}))",
                    f"{gpre_epi} = cute.flat_divide({gpre_tile}, ({epi_m}, {epi_n}))",
                    (
                        f"{bsg_spre}, {bsg_gpre} = cute.nvgpu.cpasync.tma_partition("
                        f"{tma_pre_atom}, 0, cute.make_layout(1), "
                        f"cute.group_modes({smem_pre}, 0, 2), cute.group_modes({gpre_epi}, 0, 2))"
                    ),
                    f"{gpre1_tile} = cute.local_tile({tma_pre1_tensor}, ({epi_m}, {source_bn}), ({m_tile_expr}, {n_tile_expr}))",
                    f"{gpre1_epi} = cute.flat_divide({gpre1_tile}, ({epi_m}, {epi_n}))",
                    (
                        f"{bsg_spre1}, {bsg_gpre1} = cute.nvgpu.cpasync.tma_partition("
                        f"{tma_pre1_atom}, 0, cute.make_layout(1), "
                        f"cute.group_modes({smem_pre1}, 0, 2), cute.group_modes({gpre1_epi}, 0, 2))"
                    ),
                ]
            )
        else:
            if inter.batched:
                assert batch_index is not None
                pre_tma_src = f"{tma_pre_tensor}[None, None, {batch_index}]"
            else:
                pre_tma_src = tma_pre_tensor
            tile_body_lines.extend(
                [
                    f"{gpre_tile} = cute.local_tile({pre_tma_src}, ({epi_m}, {2 * source_bn}), ({m_tile_expr}, {n_tile_expr}))",
                    f"{gpre_epi} = cute.flat_divide({gpre_tile}, ({epi_m}, {2 * epi_n}))",
                    (
                        f"{bsg_spre}, {bsg_gpre} = cute.nvgpu.cpasync.tma_partition("
                        f"{tma_pre_atom}, 0, cute.make_layout(1), "
                        f"cute.group_modes({smem_pre}, 0, 2), cute.group_modes({gpre_epi}, 0, 2))"
                    ),
                ]
            )

    # Partial-M epilogue skipping:
    # 1. On CtaGroup.TWO when M is not a multiple of bm (e.g. M=1/16/64 decode
    #    on bm=128 or M=384 on bm=256), a CTA whose tile starts at or past M
    #    (e.g. CTA 1 on M <= 64) has zero live output rows and only needs to
    #    consume & release the accumulator pipeline stage.
    # 2. Within a live partial-M CTA on DP=32 layouts (epi_m == 128 or
    #    two_cta_m128), each active thread owns one row (m_row_base + epi_tidx),
    #    so OOB rows skip epilogue math (TMA store clips rows >= M).
    out_m = int(tensor.shape[1 if dual_match.shared_rhs else 0])
    partial_m_two_cta = is_two_cta and out_m % tcgen05_value.bm != 0
    row_pred_compute = partial_m_two_cta and (epi_m == 128 or two_cta_m128)
    # Partition validated 2-D auxiliary tensors (e.g. cos/sin) once per tile.
    li = "        " if partial_m_two_cta else "    "
    bi = "            " if partial_m_two_cta else "        "
    ci = (bi + "    ") if (two_cta_m128 and not use_4warp_m128) else bi
    comp_ci = (ci + "    ") if row_pred_compute else ci

    def _aux_src_view(
        key: str, aux_arg_name: str, aux_tensor: torch.Tensor, aux_m: int, aux_n: int
    ) -> str:
        # Expose static row stride when contiguous so cute.autovec_copy
        # vectorizes to 128-bit LDG while preserving the runtime pointer's
        # true alignment from from_dlpack.
        if aux_tensor.is_contiguous() and (aux_n * aux_tensor.element_size()) % 16 == 0:
            aux_view = df.new_var(f"tcgen05_dual_auxView_{key}")
            tile_body_lines.append(
                f"{aux_view} = cute.make_tensor({aux_arg_name}.iterator, "
                f"cute.make_layout(({aux_m}, {aux_n}), stride=({aux_n}, 1)))"
            )
            return aux_view
        return aux_arg_name

    def _whole_subtile(rows: int, last_row: str, columns: int) -> str:
        """Whether the subtile ``_dual_s`` ends within a matrix of these rows and
        columns. What a thread loads for it then goes in packets of up to 16 bytes:

            if row + 63 < 1000 and column + 31 < 1000:
                cute.autovec_copy(gAux[...], rAux)
            else:
                ...  # an element at a time

        Asks only about an edge that cuts a tile, so nothing for 1024 x 1024."""
        tests = []
        if rows % tcgen05_value.bm:
            tests.append(f"{last_row} < cutlass.Int32({rows})")
        if columns % aux_n_mult:
            tests.append(
                f"cutlass.Int32({n_index}) + cutlass.Int32(_dual_s * {epi_n} + "
                f"{epi_n - 1}) < cutlass.Int32({columns})"
            )
        return " and ".join(tests)

    aux_subtile_load_src = ""
    aux_loaded_by_key: dict[str, str] = {}
    hoisted_aux_copy_lines: list[str] = []
    # Bind rank-0 device tensor scalars (e.g. ``scale[()]``) once per tile
    # before the accumulator wait.
    runtime_scalar_locals = _bind_runtime_scalars(df, all_chains, tile_body_lines)

    for key, (aux_arg_name, aux_tensor, bcast_axis) in aux_tensor_args.items():
        aux_dtype = backend.dtype_str(aux_tensor.dtype)
        loaded_var = df.new_var(f"tcgen05_dual_aux_{key}")
        aux_loaded_by_key[key] = loaded_var
        if bcast_axis == 2:
            # Column-vector (per-row) broadcast: contiguous 1-D view over M.
            aux_m = int(aux_tensor.shape[0])
            aux_1d = df.new_var(f"tcgen05_dual_aux1d_{key}")
            tile_body_lines.append(
                f"{aux_1d} = cute.make_tensor({aux_arg_name}.iterator, "
                f"cute.make_layout(({aux_m},), stride=(1,)))"
            )
            if two_cta_m128 or epi_m == 128:
                col_s = df.new_var(f"tcgen05_dual_col_{key}")
                full_m = aux_m % tcgen05_value.bm == 0
                if two_cta_m128:
                    # Define col_s outside ``if epi_tidx < 64:`` for MLIR SSA dominance.
                    tile_body_lines.append(f"{col_s} = {aux_dtype}(0)")
                if full_m:
                    hoisted_aux_copy_lines.append(
                        f"{col_s} = {aux_1d}[cutlass.Int32({m_row_base_expr}) + {epi_tidx}]"
                    )
                else:
                    col_r = df.new_var(f"tcgen05_dual_colR_{key}")
                    if not two_cta_m128:
                        hoisted_aux_copy_lines.append(f"{col_s} = {aux_dtype}(0)")
                    hoisted_aux_copy_lines.extend(
                        [
                            f"{col_r} = cutlass.Int32({m_row_base_expr}) + {epi_tidx}",
                            f"if {col_r} < cutlass.Int32({aux_m}):",
                            f"    {col_s} = {aux_1d}[{col_r}]",
                        ]
                    )
                aux_subtile_load_src += f"{ci}{loaded_var} = cute.full({ttr_r0}.shape, {col_s}, {aux_dtype})\n"
            else:
                r_aux = aux_rmem_vars[key]
                aux_subtile_load_src += (
                    "\n".join(
                        _emit_predicated_1d_aux_rmem_lines(
                            r_aux,
                            aux_1d,
                            aux_dtype,
                            aux_m,
                            f"cutlass.Int32({m_row_base_expr}) + cutlass.Int32({ttr_c_id}[_aux_k][0])",
                            loaded_var,
                            loop_count=f"cute.size({r_aux})",
                            indent=ci,
                        )
                    )
                    + "\n"
                )
            continue
        if bcast_axis in (0, 1):
            # Row-vector (per-column) broadcast: contiguous 1-D view over N.
            r_aux = aux_rmem_vars[key]
            aux_n = int(aux_tensor.shape[-1])
            aux_1d = df.new_var(f"tcgen05_dual_aux1d_{key}")
            tile_body_lines.append(
                f"{aux_1d} = cute.make_tensor({aux_arg_name}.iterator, "
                f"cute.make_layout(({aux_n},), stride=(1,)))"
            )
            if two_cta_m128:
                g_aux_row_epi = df.new_var(f"tcgen05_dual_gAuxRowEpi_{key}")
                tile_body_lines.append(
                    f"{g_aux_row_epi} = cute.flat_divide("
                    f"cute.local_tile({aux_1d}, ({source_bn},), ({n_tile_expr},)), ({epi_n},))"
                )
                source = g_aux_row_epi + "[None, cutlass.Int32({})]"
                held = r_aux + "[None, cutlass.Int32({})]"
                loaded = f"cute.make_tensor({r_aux}.iterator, {ttr_r0}.layout).load()"
                lanes, lane = str(epi_n), "cutlass.Int32(_aux_k)"
            else:
                aux_view = df.new_var(f"tcgen05_dual_auxView_{key}")
                g_aux_tile = df.new_var(f"tcgen05_dual_gAux_{key}")
                g_aux_epi = df.new_var(f"tcgen05_dual_gAuxEpi_{key}")
                ttr_gaux = df.new_var(f"tcgen05_dual_tTR_gAux_{key}")
                tile_body_lines.extend(
                    [
                        (
                            f"{aux_view} = cute.make_tensor({aux_arg_name}.iterator, "
                            f"cute.make_layout(({epi_m}, {aux_n}), stride=(0, 1)))"
                        ),
                        f"{g_aux_tile} = cute.local_tile({aux_view}, ({epi_m}, {source_bn}), (cutlass.Int32(0), {n_tile_expr}))",
                        f"{g_aux_epi} = cute.flat_divide({g_aux_tile}, ({epi_m}, {epi_n}))",
                        f"{ttr_gaux} = {thr_t2r}.partition_D({g_aux_epi})",
                    ]
                )
                subtile = "[(None, None, None, cutlass.Int32(0), cutlass.Int32({}))]"
                source, held = ttr_gaux + subtile, r_aux + subtile
                loaded = f"{r_aux}.load()"
                lanes = f"cute.size({r_aux})"
                lane = f"cutlass.Int32({ttr_c_id}[_aux_k][1])"
            copy = f"cute.autovec_copy({source.format('_dual_s')}, {r_aux})"
            if aux_n % aux_n_mult != 0:
                lines = _emit_predicated_1d_aux_rmem_lines(
                    r_aux,
                    aux_1d,
                    aux_dtype,
                    aux_n,
                    f"cutlass.Int32({n_index}) + cutlass.Int32(_dual_s * {epi_n}) + {lane}",
                    loaded_var,
                    loop_count=lanes,
                    load_expr=loaded,
                    packets=(_whole_subtile(0, "", aux_n), copy),
                    indent=ci,
                )
                aux_subtile_load_src += "\n".join(lines) + "\n"
            elif not hoist_aux_pre_wait:
                aux_subtile_load_src += f"{ci}{copy}\n{ci}{loaded_var} = {loaded}\n"
            else:
                for sub_i in range(n_sub):
                    hoisted_aux_copy_lines.append(
                        f"cute.autovec_copy({source.format(sub_i)}, {held.format(sub_i)})"
                    )
                held = held.format("_dual_s")
                view = f"cute.make_tensor({held}.iterator, {ttr_r0}.layout)"
                loaded = f"{view if two_cta_m128 else held}.load()"
                aux_subtile_load_src += f"{ci}{loaded_var} = {loaded}\n"
            continue

        # Exact 2-D [M, J] auxiliary load.
        r_aux = aux_rmem_vars[key]
        aux_m, aux_n = int(aux_tensor.shape[0]), int(aux_tensor.shape[1])
        g_aux_tile = df.new_var(f"tcgen05_dual_gAux_{key}")
        aux_src = _aux_src_view(key, aux_arg_name, aux_tensor, aux_m, aux_n)
        g_aux_row_epi = df.new_var(f"tcgen05_dual_gAuxRowEpi_{key}")
        if two_cta_m128:
            tile_body_lines.extend(
                [
                    f"{g_aux_tile} = cute.local_tile({aux_src}, (64, {source_bn}), ({m_tile_expr}, {n_tile_expr}))",
                    f"{g_aux_row_epi} = cute.flat_divide({g_aux_tile}[{epi_tidx}, None], ({epi_n},))",
                ]
            )
        if two_cta_m128 and aux_n % aux_n_mult == 0:
            full_m = aux_m % tcgen05_value.bm == 0
            if hoist_aux_pre_wait:
                if full_m:
                    for sub_i in range(n_sub):
                        hoisted_aux_copy_lines.append(
                            f"cute.autovec_copy({g_aux_row_epi}[None, cutlass.Int32({sub_i})], "
                            f"{r_aux}[None, cutlass.Int32({sub_i})])"
                        )
                else:
                    hoisted_aux_copy_lines.append(
                        f"if cutlass.Int32({m_row_base_expr}) + {epi_tidx} < cutlass.Int32({aux_m}):"
                    )
                    for sub_i in range(n_sub):
                        hoisted_aux_copy_lines.append(
                            f"    cute.autovec_copy({g_aux_row_epi}[None, cutlass.Int32({sub_i})], "
                            f"{r_aux}[None, cutlass.Int32({sub_i})])"
                        )
                    hoisted_aux_copy_lines.append("else:")
                    for sub_i in range(n_sub):
                        hoisted_aux_copy_lines.append(
                            f"    {r_aux}[None, cutlass.Int32({sub_i})].fill({aux_dtype}(0))"
                        )
                aux_subtile_load_src += (
                    f"{ci}{loaded_var} = cute.make_tensor("
                    f"{r_aux}[None, cutlass.Int32(_dual_s)].iterator, {ttr_r0}.layout).load()\n"
                )
            else:
                if full_m:
                    aux_subtile_load_src += (
                        f"{ci}cute.autovec_copy({g_aux_row_epi}[None, cutlass.Int32(_dual_s)], {r_aux})\n"
                        f"{ci}{loaded_var} = cute.make_tensor({r_aux}.iterator, {ttr_r0}.layout).load()\n"
                    )
                else:
                    aux_subtile_load_src += (
                        f"{ci}if cutlass.Int32({m_row_base_expr}) + {epi_tidx} < cutlass.Int32({aux_m}):\n"
                        f"{ci}    cute.autovec_copy({g_aux_row_epi}[None, cutlass.Int32(_dual_s)], {r_aux})\n"
                        f"{ci}else:\n"
                        f"{ci}    {r_aux}.fill({aux_dtype}(0))\n"
                        f"{ci}{loaded_var} = cute.make_tensor({r_aux}.iterator, {ttr_r0}.layout).load()\n"
                    )
        elif two_cta_m128:
            aux_subtile_load_src += (
                f"{ci}_aux_r = cutlass.Int32({m_row_base_expr}) + {epi_tidx}\n"
                f"{ci}if {_whole_subtile(aux_m, '_aux_r', aux_n)}:\n"
                f"{ci}    cute.autovec_copy({g_aux_row_epi}[None, cutlass.Int32(_dual_s)], {r_aux})\n"
                f"{ci}else:\n"
                f"{ci}    for _aux_k in cutlass.range_constexpr({epi_n}):\n"
                f"{ci}        _aux_c = cutlass.Int32({n_index}) + cutlass.Int32(_dual_s * {epi_n}) + cutlass.Int32(_aux_k)\n"
                f"{ci}        if _aux_r < cutlass.Int32({aux_m}) and _aux_c < cutlass.Int32({aux_n}):\n"
                f"{ci}            {r_aux}[_aux_k] = {aux_arg_name}[_aux_r, _aux_c]\n"
                f"{ci}        else:\n"
                f"{ci}            {r_aux}[_aux_k] = {aux_dtype}(0)\n"
                f"{ci}{loaded_var} = cute.make_tensor({r_aux}.iterator, {ttr_r0}.layout).load()\n"
            )
        else:
            g_aux_epi = df.new_var(f"tcgen05_dual_gAuxEpi_{key}")
            ttr_gaux = df.new_var(f"tcgen05_dual_tTR_gAux_{key}")
            tile_body_lines.extend(
                [
                    f"{g_aux_tile} = cute.local_tile({aux_src}, ({epi_m}, {source_bn}), ({m_tile_expr}, {n_tile_expr}))",
                    f"{g_aux_epi} = cute.flat_divide({g_aux_tile}, ({epi_m}, {epi_n}))",
                    f"{ttr_gaux} = {thr_t2r}.partition_D({g_aux_epi})",
                ]
            )
            if hoist_aux_pre_wait:
                for sub_i in range(n_sub):
                    hoisted_aux_copy_lines.append(
                        f"cute.autovec_copy("
                        f"{ttr_gaux}[(None, None, None, cutlass.Int32(0), cutlass.Int32({sub_i}))], "
                        f"{r_aux}[(None, None, None, cutlass.Int32(0), cutlass.Int32({sub_i}))])"
                    )
                aux_subtile_load_src += f"{ci}{loaded_var} = {r_aux}[(None, None, None, cutlass.Int32(0), cutlass.Int32(_dual_s))].load()\n"
                continue
            copy = f"cute.autovec_copy({ttr_gaux}[(None, None, None, cutlass.Int32(0), cutlass.Int32(_dual_s))], {r_aux})"
            # A thread has one of 128 rows, and of 64 rows some elements of two.
            row = epi_tidx if epi_m == 128 else f"cutlass.Int32({epi_m - 1})"
            whole = _whole_subtile(
                aux_m, f"cutlass.Int32({m_row_base_expr}) + {row}", aux_n
            )
            if not whole:
                aux_subtile_load_src += f"{ci}{copy}\n"
            else:
                aux_subtile_load_src += (
                    f"{ci}if {whole}:\n"
                    f"{ci}    {copy}\n"
                    f"{ci}else:\n"
                    f"{ci}    for _aux_k in cutlass.range_constexpr(cute.size({r_aux})):\n"
                    f"{ci}        _aux_rc = {ttr_c_id}[_aux_k]\n"
                    f"{ci}        _aux_r = cutlass.Int32({m_row_base_expr}) + cutlass.Int32(_aux_rc[0])\n"
                    f"{ci}        _aux_c = cutlass.Int32({n_index}) + cutlass.Int32(_dual_s * {epi_n}) + cutlass.Int32(_aux_rc[1])\n"
                    f"{ci}        if _aux_r < cutlass.Int32({aux_m}) and _aux_c < cutlass.Int32({aux_n}):\n"
                    f"{ci}            {r_aux}[_aux_k] = {aux_arg_name}[_aux_r, _aux_c]\n"
                    f"{ci}        else:\n"
                    f"{ci}            {r_aux}[_aux_k] = {aux_dtype}(0)\n"
                )
            aux_subtile_load_src += f"{ci}{loaded_var} = {r_aux}.load()\n"
    if hoisted_aux_copy_lines:
        if two_cta_m128:
            # Initialize colvec scalar locals before conditional warp guard so
            # MLIR SSA dominance holds across the ``if epi_tidx < 64`` block.
            tile_body_lines.append(
                f"if {epi_tidx} < cutlass.Int32(64):\n"
                + "\n".join(f"    {ln}" for ln in hoisted_aux_copy_lines)
            )
        else:
            tile_body_lines.extend(hoisted_aux_copy_lines)

    aux_bindings: _LeafBindings | None = (
        {
            **runtime_scalar_locals,
            **{leaf: aux_loaded_by_key[key] for leaf, key in aux_leaf_to_key.items()},
        }
        if (aux_leaf_to_key or runtime_scalar_locals)
        else None
    )

    tile_body_lines.append(
        f"{lifecycle.acc_pipeline}.consumer_wait({lifecycle.acc_consumer_state})"
    )

    # Render combined epilogue chain (and optional interleaved pair chains).
    comb_src = ""
    comb_r2s_src = ""
    comb_tma_src = ""
    tma_indent = "                " if partial_m_two_cta else "            "

    def store_tile(transfer: str, whole: int, remaining: int, stores: list[str]) -> str:
        # TMA stores a complete 16-byte packet even at the tensor edge.
        # For N=138 BF16, clip its map to 136. Only the subtile containing
        # columns 136:138 copies them from the same staged tile by hand.
        if not remaining:
            return textwrap.indent(transfer, tma_indent)
        body = "".join(f"            {store}\n" for store in stores)
        return textwrap.indent(
            f"_dual_start = cutlass.Int32({n_index}) + cutlass.Int32(_dual_s * {epi_n})\n"
            f"if _dual_start < cutlass.Int32({whole}):\n"
            + textwrap.indent(transfer, "    ")
            + f"if _dual_start == cutlass.Int32({whole // epi_n * epi_n}):\n"
            f"    for _dual_i in cutlass.range(cute.arch.lane_idx(), {epi_m * remaining}, 32, unroll=1):\n"
            f"        _dual_r = _dual_i // cutlass.Int32({remaining})\n"
            f"        _dual_c = _dual_i % cutlass.Int32({remaining})\n"
            f"        _dual_row = cutlass.Int32({m_row_base_expr}) + _dual_r\n"
            f"        _dual_col = cutlass.Int32({whole}) + _dual_c\n"
            f"        if _dual_row < cutlass.Int32({out_m}):\n" + body,
            tma_indent,
        )

    if has_combined:
        assert dual_match.combined_chain is not None
        comb_prelude, comb_expr = _emit_chain_value(
            dual_match.combined_chain,
            acc0_var=acc0_vec,
            acc1_var=acc1_vec,
            target_dtype=target_dtype,
            new_var=df.new_var,
            indent=comp_ci,
            aux_locals_by_expr=aux_bindings,
        )
        comb_src = comb_prelude + f"{comp_ci}{ttr_rout}.store({comb_expr})\n"
        if use_4warp_m128:
            comb_r2s_src = (
                f"{comp_ci}cute.autovec_copy({ttr_rout}, "
                f"cute.flat_divide({smem_d}[(None, None, {c_buf})], (64, {half_n}))"
                f"[({row4_var}, None, 0, {half4_var})])\n"
            )
        elif two_cta_m128:
            comb_r2s_src = (
                f"{ci}cute.autovec_copy({ttr_rout_flat}, "
                f"cute.flat_divide({smem_d}[(None, None, {c_buf})], (64, {epi_n}))"
                f"[({epi_tidx}, None, 0, 0)])\n"
            )
        else:
            comb_r2s_src = f"{ci}cute.copy({r2s}, {trs_rd}, {trs_sd}[(None, None, None, {c_buf})])\n"
        index = (
            "_dual_col, _dual_row" if dual_match.shared_rhs else "_dual_row, _dual_col"
        )
        comb_tma_src = store_tile(
            f"cute.copy({tma_d_atom}, {bsg_sd}[(None, {c_buf})], "
            f"{bsg_gd}[(None, cutlass.Int32(0), cutlass.Int32(_dual_s))])\n",
            prefix,
            tail,
            [
                f"{tensor_name}[{index}] = {smem_d}[_dual_r, cutlass.Int32({prefix % epi_n}) + _dual_c, {c_buf}]"
            ],
        )

    pre_compute_src = ""
    pre_r2s_src = ""
    pre_tma_src = ""
    if inter is not None:
        p0_prelude, p0_expr = _emit_chain_value(
            inter.chain0,
            acc0_var=acc0_vec,
            acc1_var=acc1_vec,
            target_dtype=pre_dtype,
            new_var=df.new_var,
            indent=comp_ci,
            aux_locals_by_expr=aux_bindings,
        )
        p1_prelude, p1_expr = _emit_chain_value(
            inter.chain1,
            acc0_var=acc0_vec,
            acc1_var=acc1_vec,
            target_dtype=pre_dtype,
            new_var=df.new_var,
            indent=comp_ci,
            aux_locals_by_expr=aux_bindings,
        )
        p0_val = df.new_var("tcgen05_dual_pre0")
        p1_val = df.new_var("tcgen05_dual_pre1")
        pre_compute_src = (
            p0_prelude
            + f"{comp_ci}{p0_val} = {p0_expr}\n"
            + p1_prelude
            + f"{comp_ci}{p1_val} = {p1_expr}\n"
        )
        if is_chunk_pre:
            pre_compute_src += (
                f"{comp_ci}{ttr_rpre}.store({p0_val})\n"
                f"{comp_ci}{ttr_rpre1}.store({p1_val})\n"
            )
            if use_4warp_m128:
                pre_r2s_src = (
                    f"{comp_ci}cute.autovec_copy({ttr_rpre}, "
                    f"cute.flat_divide({smem_pre}[(None, None, {c_buf})], (64, {half_n}))"
                    f"[({row4_var}, None, 0, {half4_var})])\n"
                    f"{comp_ci}cute.autovec_copy({ttr_rpre1}, "
                    f"cute.flat_divide({smem_pre1}[(None, None, {c_buf})], (64, {half_n}))"
                    f"[({row4_var}, None, 0, {half4_var})])\n"
                )
            else:
                pre_r2s_src = (
                    f"{ci}cute.copy({r2s_pre}, {trs_rpre}, "
                    f"{trs_spre}[(None, None, None, {c_buf})])\n"
                    f"{ci}cute.copy({r2s_pre}, {trs_rpre1}, "
                    f"{trs_spre1}[(None, None, None, {c_buf})])\n"
                )
        elif use_4warp_m128:
            pre_compute_src += (
                f"{comp_ci}for _dual_k in cutlass.range_constexpr({half_n}):\n"
                f"{comp_ci}    {ttr_rpre}[2 * _dual_k] = {p0_val}[_dual_k]\n"
                f"{comp_ci}    {ttr_rpre}[2 * _dual_k + 1] = {p1_val}[_dual_k]\n"
            )
            pre_r2s_src = (
                f"{comp_ci}cute.autovec_copy({ttr_rpre}, "
                f"cute.flat_divide({smem_pre}[(None, None, {c_buf})], (64, {2 * half_n}))"
                f"[({row4_var}, None, 0, {half4_var})])\n"
            )
        elif use_vec_pre_r2s:
            pre_compute_src += (
                f"{comp_ci}for _dual_k in cutlass.range_constexpr({epi_n}):\n"
                f"{comp_ci}    {ttr_rpre}[2 * _dual_k] = {p0_val}[_dual_k]\n"
                f"{comp_ci}    {ttr_rpre}[2 * _dual_k + 1] = {p1_val}[_dual_k]\n"
            )
            pre_r2s_src = (
                f"{ci}cute.copy({r2s_pre}, {trs_rpre}, "
                f"{trs_spre}[(None, None, None, {c_buf})])\n"
            )
        else:
            # bm == 64 1-CTA (dp=16): write directly to sPre at exact
            # (row, 2*col + slot) coordinates because dp=16 threads own strided
            # columns of each row.
            pre_r2s_src = (
                f"{ci}for _dual_k in cutlass.range_constexpr(cute.size({ttr_r0})):\n"
                f"{ci}    _dual_rc = {ttr_c_id}[_dual_k]\n"
                f"{ci}    {smem_pre}[_dual_rc[0], _dual_rc[1] * 2, {c_buf}] = {p0_val}[_dual_k]\n"
                f"{ci}    {smem_pre}[_dual_rc[0], _dual_rc[1] * 2 + 1, {c_buf}] = {p1_val}[_dual_k]\n"
            )

        transfer = (
            f"cute.copy({tma_pre_atom}, {bsg_spre}[(None, {c_buf})], "
            f"{bsg_gpre}[(None, cutlass.Int32(0), cutlass.Int32(_dual_s))])\n"
        )
        col = f"(cutlass.Int32({pre_prefix % epi_n}) + _dual_c)"
        if is_chunk_pre:
            transfer += (
                f"cute.copy({tma_pre1_atom}, {bsg_spre1}[(None, {c_buf})], "
                f"{bsg_gpre1}[(None, cutlass.Int32(0), cutlass.Int32(_dual_s))])\n"
            )
            stores = [
                f"{pre_tensor_name}[_dual_row, {slot}, _dual_col] = {tile}[_dual_r, {col}, {c_buf}]"
                for slot, tile in enumerate((smem_pre, smem_pre1))
            ]
        else:
            batch = f"{batch_index}, " if inter.batched else ""
            stores = [
                f"{pre_tensor_name}[_dual_row, {batch}_dual_col, {slot}] = {smem_pre}[_dual_r, 2 * {col} + {slot}, {c_buf}]"
                for slot in (0, 1)
            ]
        pre_tma_src = store_tile(transfer, pre_prefix, pre_tail, stores)

    if use_4warp_m128:
        # 4-warp parallel split-N epilogue: warps 0-1 compute cols 0..half_n-1
        # and warps 2-3 compute cols half_n..epi_n-1 in parallel, halving both
        # sXchg traffic and per-thread MUFU latency.
        gather_and_compute = (
            f"{comp_ci}if {epi_tidx} < cutlass.Int32(64):\n"
            f"{comp_ci}    cute.autovec_copy({r0_lo_4w}, {r_ha_4w})\n"
            f"{comp_ci}    cute.autovec_copy({sxchg1}[{epi_tidx}, None], {r_hb_4w})\n"
            f"{comp_ci}else:\n"
            f"{comp_ci}    cute.autovec_copy({sxchg}[{row4_var}, None], {r_ha_4w})\n"
            f"{comp_ci}    cute.autovec_copy({r0_hi_4w}, {r_hb_4w})\n"
            f"{comp_ci}{acc0_vec} = {r_ha_4w}.load()\n"
            f"{comp_ci}{acc1_vec} = {r_hb_4w}.load()\n"
            f"{pre_compute_src}"
            f"{comb_src}"
            f"{comb_r2s_src}"
            f"{pre_r2s_src}"
        )
        work_block_4w = (
            (
                f"{bi}if cutlass.Int32({m_row_base_expr}) + {row4_var} < cutlass.Int32({out_m}):\n"
                + gather_and_compute
            )
            if row_pred_compute
            else gather_and_compute
        )
        subtile_loop_src = (
            f"{li}for _dual_s in cutlass.range({n_sub}, unroll_full=True):\n"
            f"{bi}if {epi_leader}:\n"
            f"{bi}    {c_pipe}.producer_acquire()\n"
            f"{bi}cute.copy({t2r_pair}, {ttr_tacc}[(None, None, None, cutlass.Int32(0), cutlass.Int32(_dual_s))], {ttr_r0})\n"
            f"{bi}if _dual_s == {n_sub - 1}:\n"
            f"{bi}    cute.arch.fence_view_async_tmem_load()\n"
            f"{bi}    with cute.arch.elect_one():\n"
            f"{bi}        {lifecycle.acc_pipeline}.consumer_release({lifecycle.acc_consumer_state})\n"
            f"{bi}    {lifecycle.acc_consumer_state}.advance()\n"
            f"{bi}if {epi_tidx} < cutlass.Int32(64):\n"
            f"{bi}    cute.autovec_copy({r0_hi_4w}, {sxchg}[{epi_tidx}, None])\n"
            f"{bi}else:\n"
            f"{bi}    cute.autovec_copy({r0_lo_4w}, {sxchg1}[{row4_var}, None])\n"
            f"{bi}{c_buf} = {c_stage_idx} % cutlass.Int32({c_stages})\n"
            f"{bi}{epi_bar}.arrive_and_wait()\n"
            f"{work_block_4w}"
            f"{bi}cute.arch.fence_proxy(kind='async.shared', space='cta')\n"
            f"{bi}{epi_bar}.arrive_and_wait()\n"
            f"{bi}if {epi_leader}:\n"
            f"{pre_tma_src}"
            f"{comb_tma_src}"
            f"{bi}    {c_pipe}.producer_commit()\n"
            f"{bi}{c_stage_idx} = {c_stage_idx} + cutlass.Int32(1)\n"
        )
    elif two_cta_m128:
        compute_block_src = (
            (
                f"{ci}if cutlass.Int32({m_row_base_expr}) + {epi_tidx} < cutlass.Int32({out_m}):\n"
                + pre_compute_src
                + comb_src
            )
            if row_pred_compute
            else (pre_compute_src + comb_src)
        )
        # On bm=128 CtaGroup.TWO (cta_m=64), hardware places acc_0 in TMEM rows
        # 0..63 (warps 0-1) and acc_1 in TMEM rows 64..127 (warps 2-3). All 4
        # warps issue one parallel T2R load per subtile; warps 2-3 publish
        # acc_1 to sXchg so warps 0-1 combine both halves and store via R2S.
        subtile_loop_src = (
            f"{li}for _dual_s in cutlass.range({n_sub}, unroll_full=True):\n"
            f"{bi}if {epi_leader}:\n"
            f"{bi}    {c_pipe}.producer_acquire()\n"
            f"{bi}cute.copy({t2r_pair}, {ttr_tacc}[(None, None, None, cutlass.Int32(0), cutlass.Int32(_dual_s))], {ttr_r0})\n"
            f"{bi}if _dual_s == {n_sub - 1}:\n"
            f"{bi}    cute.arch.fence_view_async_tmem_load()\n"
            f"{bi}    with cute.arch.elect_one():\n"
            f"{bi}        {lifecycle.acc_pipeline}.consumer_release({lifecycle.acc_consumer_state})\n"
            f"{bi}    {lifecycle.acc_consumer_state}.advance()\n"
            f"{bi}if {epi_tidx} >= cutlass.Int32(64):\n"
            f"{bi}    cute.autovec_copy({ttr_r0_flat}, {sxchg}[{epi_tidx} - cutlass.Int32(64), None])\n"
            f"{bi}{c_buf} = {c_stage_idx} % cutlass.Int32({c_stages})\n"
            f"{bi}{epi_bar}.arrive_and_wait()\n"
            f"{bi}if {epi_tidx} < cutlass.Int32(64):\n"
            f"{bi}    cute.autovec_copy({sxchg}[{epi_tidx}, None], {ttr_r1_flat})\n"
            f"{bi}    {acc0_vec} = {ttr_r0}.load()\n"
            f"{bi}    {acc1_vec} = {ttr_r1}.load()\n"
            f"{aux_subtile_load_src}"
            f"{compute_block_src}"
            f"{comb_r2s_src}"
            f"{pre_r2s_src}"
            f"{bi}cute.arch.fence_proxy(kind='async.shared', space='cta')\n"
            f"{bi}{epi_bar}.arrive_and_wait()\n"
            f"{bi}if {epi_leader}:\n"
            f"{pre_tma_src}"
            f"{comb_tma_src}"
            f"{bi}    {c_pipe}.producer_commit()\n"
            f"{bi}{c_stage_idx} = {c_stage_idx} + cutlass.Int32(1)\n"
        )
    else:
        compute_block_src = (
            (
                f"{ci}if cutlass.Int32({m_row_base_expr}) + {epi_tidx} < cutlass.Int32({out_m}):\n"
                + pre_compute_src
                + comb_src
            )
            if row_pred_compute
            else (pre_compute_src + comb_src)
        )
        # Keep the subtile loop rolled when there are no compile-time-indexed
        # auxiliary buffers: cuts code size / MUFU instruction duplication 4x
        # and lowers register pressure under setmaxregister. Pipeline
        # ``c_pipe.producer_acquire()`` after TMEM loads and epilogue compute so
        # warps 0-3 run compute in parallel while prior TMA stores drain.
        subtile_range_expr = (
            f"cutlass.range({n_sub}, unroll_full=True)"
            if aux_entries
            else f"cutlass.range({n_sub})"
        )
        subtile_loop_src = (
            f"{li}for _dual_s in {subtile_range_expr}:\n"
            f"{bi}cute.copy({t2r}, {ttr_tacc}[(None, None, None, cutlass.Int32(0), cutlass.Int32(_dual_s))], {ttr_r0})\n"
            f"{bi}cute.copy({t2r}, {ttr_tacc}[(None, None, None, cutlass.Int32(0), cutlass.Int32(_dual_s + {n_sub}))], {ttr_r1})\n"
            f"{bi}if _dual_s == {n_sub - 1}:\n"
            f"{bi}    cute.arch.fence_view_async_tmem_load()\n"
            f"{bi}    with cute.arch.elect_one():\n"
            f"{bi}        {lifecycle.acc_pipeline}.consumer_release({lifecycle.acc_consumer_state})\n"
            f"{bi}    {lifecycle.acc_consumer_state}.advance()\n"
            f"{bi}{acc0_vec} = {ttr_r0}.load()\n"
            f"{bi}{acc1_vec} = {ttr_r1}.load()\n"
            f"{aux_subtile_load_src}"
            f"{compute_block_src}"
            f"{bi}{c_buf} = {c_stage_idx} % cutlass.Int32({c_stages})\n"
            f"{bi}if {epi_leader}:\n"
            f"{bi}    {c_pipe}.producer_acquire()\n"
            f"{bi}{epi_bar}.arrive_and_wait()\n"
            f"{comb_r2s_src}"
            f"{pre_r2s_src}"
            f"{bi}cute.arch.fence_proxy(kind='async.shared', space='cta')\n"
            f"{bi}{epi_bar}.arrive_and_wait()\n"
            f"{bi}if {epi_leader}:\n"
            f"{pre_tma_src}"
            f"{comb_tma_src}"
            f"{bi}    {c_pipe}.producer_commit()\n"
            f"{bi}{c_stage_idx} = {c_stage_idx} + cutlass.Int32(1)\n"
        )
    if partial_m_two_cta:
        subtile_loop_src = (
            f"    if cutlass.Int32({m_row_base_expr}) < cutlass.Int32({out_m}):\n"
            + subtile_loop_src
            + "    else:\n"
            + "        with cute.arch.elect_one():\n"
            + f"            {lifecycle.acc_pipeline}.consumer_release({lifecycle.acc_consumer_state})\n"
            + f"        {lifecycle.acc_consumer_state}.advance()\n"
        )

    epi_tmem_free_src = ""
    if lifecycle.free_tmem_in_epilogue:
        epi_tmem_free_src = "".join(
            f"    {line}\n" for line in lifecycle.render_epilogue_tmem_free_lines()
        )

    indented_flat_prelude = "".join(
        "".join(f"    {sub}\n" for sub in line.splitlines())
        for line in flat_prelude_lines
    )
    indented_tile_body = "".join(
        "".join(f"    {sub}\n" for sub in line.splitlines()) for line in tile_body_lines
    )
    body_src = (
        f"if {lifecycle.epi_active}:\n"
        + indented_flat_prelude
        + indented_tile_body
        + subtile_loop_src
        + epi_tmem_free_src
    )
    main_stmt = statement_from_string(body_src)
    main_stmts: list[ast.AST] = [main_stmt]
    if tcgen05_value.use_role_local_epi:
        df.cute_state.register_tcgen05_epi_role_stmts(main_stmts)
    else:
        df.cute_state.register_tcgen05_per_tile_stmts(main_stmts)

    tma_tail = (
        f"if {lifecycle.epi_active}:\n"
        f"    if {epi_leader}:\n"
        f"        {c_pipe}.producer_tail()"
    )
    post_loop_lines = lifecycle.render_store_post_loop_lines(
        tma_store_pipeline_tail=tma_tail
    )
    post_loop_stmts = [statement_from_string(line) for line in post_loop_lines]
    df.cute_state.register_tcgen05_post_loop_stmts(post_loop_stmts)

    if tcgen05_value.split_k_last:
        return [
            *prefix_stmts,
            *(prelude_stmts if tcgen05_value.use_role_local_epi else []),
            ast.If(
                test=cast("ast.expr", expr_from_string(tcgen05_value.split_k_last)),
                body=cast("list[ast.stmt]", main_stmts),
                orelse=[],
            ),
            *post_loop_stmts,
        ]
    return [
        *prefix_stmts,
        *(prelude_stmts if tcgen05_value.use_role_local_epi else []),
        *main_stmts,
        *post_loop_stmts,
    ]
