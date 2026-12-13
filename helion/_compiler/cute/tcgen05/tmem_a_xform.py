"""Blackwell (sm_100a) ``TMEM-A`` (``OperandSource.TMEM`` / ``TS`` MMA) transform
role codegen for unified operand-A prologues.

In ``tcgen05_a_source='tmem'`` mode, the 4 transform warps (warps 8..11, 128
threads = hardware warpgroup 2) read raw operand A (plus any SW128-staged
``a_prologue.side_2d`` and TMA-staged 1-D ``k_vecs``) from SMEM via
``PipelineTmaAsync`` (``a_pipe``), apply the pointwise prologue via
``emit_fx_dag`` (1 thread = 1 exact row ``row_in_cta = xf_tidx``), and issue
``tcgen05.st.32x32b.x8`` directly into a 4-stage TMEM-A ring ``tCrA`` synced
with the MMA warp through ``PipelineAsyncUmma`` (``t_pipe``).

Compared to the in-place SMEM rewrite (``tcgen05_a_source='smem'``), TMEM-A
eliminates ``st.shared``, ``fence.proxy.async``, butterfly shuffles, G=2
cross-group ``barrier_id=8``, and the warp-7 peer forwarder (``cluster_n=2``
uses hardware TMA multicast on ``a_pipe`` directly).
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from ..tcgen05_constants import TCGEN05_A_SOURCE_TMEM
from ..tcgen05_constants import TCGEN05_C_STORE_MODE_NORMAL
from ..tcgen05_constants import TCGEN05_EPILOGUE_LAYOUT_NORMAL
from .operand_prologue import dtype_str as _cutlass_dtype_str
from .pointwise_epilogue import emit_fx_dag

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

    import torch

    from ...compile_environment import CompileEnvironment
    from ...device_function import DeviceFunction
    from .operand_prologue import OperandPrologueMatch
    from .operand_prologue import PrologueVecLeaf


def tmem_a_prologue_eligible(
    *,
    prologue_side: str | None,
    prologue_raw_mode: str,
    prologue_is_mn_major: bool,
    has_side_2d: bool,
    prologue_is_batched: bool,
    has_group_vecs: bool,
    has_compact_side_2d: bool,
    has_side_store: bool,
    is_packed_int4: bool,
    primary_tma_aligned: bool = True,
) -> bool:
    """Single source of truth for whether an operand-A prologue's shape/layout
    properties can use Blackwell TMEM-A (TS MMA).

    TS MMA always requires K-major A (``OperandSource.TMEM`` forbids transpose
    A), unbatched side-A without group scales or side stores, and 16-byte TMA
    alignment on ``ldg`` / ``compact_tma`` raw primaries."""
    if (
        prologue_side != "A"
        or prologue_is_mn_major
        or prologue_is_batched
        or has_group_vecs
        or has_compact_side_2d
        or has_side_store
        or is_packed_int4
    ):
        return False
    if prologue_raw_mode == "inplace":
        return True
    if prologue_raw_mode in ("ldg", "compact_tma"):
        return not has_side_2d and primary_tma_aligned
    return False


def tcgen05_tmem_a_admitted(
    *,
    a_source: object,
    bm: int,
    bn: int,
    bk: int,
    cluster_m: int,
    cluster_n: int,
    input_dtype_bytes: int,
    m_size: int | None,
    n_size: int | None,
    k_size: int | None,
    acc_stages: int,
    prologue_side: str | None = "A",
    prologue_raw_mode: str = "inplace",
    prologue_is_mn_major: bool = False,
    has_side_2d: bool = False,
    prologue_is_batched: bool = False,
    has_group_vecs: bool = False,
    has_compact_side_2d: bool = False,
    has_side_store: bool = False,
    is_packed_int4: bool = False,
    primary_tma_aligned: bool = True,
    m_subtile_count: int = 1,
    n_subtile_count: int = 1,
    c_store_mode: object = TCGEN05_C_STORE_MODE_NORMAL,
    epilogue_layout: object = TCGEN05_EPILOGUE_LAYOUT_NORMAL,
    aux_prefetch_subtiles: int = 0,
    use_tma_store_epilogue: bool = True,
    static_full_tiles: bool = True,
    swapped_prologue: bool = False,
    cluster_split_k: bool = False,
) -> bool:
    """Single source of truth for Blackwell TMEM-A (``tcgen05_a_source='tmem'``)
    admission shared by ``plan_tcgen05_pipeline`` and
    ``_normalize_prologue_config`` config repair."""
    if a_source != TCGEN05_A_SOURCE_TMEM:
        return False
    if not tmem_a_prologue_eligible(
        prologue_side=prologue_side,
        prologue_raw_mode=prologue_raw_mode,
        prologue_is_mn_major=prologue_is_mn_major,
        has_side_2d=has_side_2d,
        prologue_is_batched=prologue_is_batched,
        has_group_vecs=has_group_vecs,
        has_compact_side_2d=has_compact_side_2d,
        has_side_store=has_side_store,
        is_packed_int4=is_packed_int4,
        primary_tma_aligned=primary_tma_aligned,
    ):
        return False
    if input_dtype_bytes != 2 or bk != 64:
        return False
    if not (isinstance(k_size, int) and k_size >= 64 and k_size % 64 == 0):
        return False
    valid_cluster = (cluster_m == 2 and bm == 256 and cluster_n in (1, 2)) or (
        cluster_m == 1 and bm == 128 and cluster_n == 1
    )
    if not valid_cluster:
        return False
    if not (isinstance(m_size, int) and m_size % bm == 0):
        return False
    swapped_one_cta = (
        swapped_prologue and cluster_m == 1 and bm == 128 and cluster_n == 1
    )
    allowed_bns = (8, 16, 32, 64, 128) if swapped_one_cta else (64, 128, 256)
    if bn not in allowed_bns:
        return False
    padded_n_ok = (
        swapped_one_cta
        and cluster_m == 1
        and cluster_n == 1
        and isinstance(n_size, int)
        and 0 < n_size < bn
    )
    if not (
        (isinstance(n_size, int) and n_size % (cluster_n * bn) == 0) or padded_n_ok
    ):
        return False
    store_and_tiles_ok = (
        (use_tma_store_epilogue and static_full_tiles)
        or (swapped_one_cta and (cluster_split_k or bn in (8, 16, 32)))
        or (
            (use_tma_store_epilogue or padded_n_ok)
            and (static_full_tiles or padded_n_ok)
        )
    )
    return (
        acc_stages == 2
        and m_subtile_count == 1
        and n_subtile_count == 1
        and c_store_mode == TCGEN05_C_STORE_MODE_NORMAL
        and epilogue_layout == TCGEN05_EPILOGUE_LAYOUT_NORMAL
        and aux_prefetch_subtiles == 0
        and store_and_tiles_ok
    )


def is_tmem_a_kvec_tma_eligible(
    env: CompileEnvironment,
    kv_leaf: PrologueVecLeaf,
    *,
    input_dtype: torch.dtype,
    k_total_size: int | None,
    check_alignment: bool = True,
) -> bool:
    """Whether a 1-D K-vector leaf can be TMA-staged into a TMEM-A SMEM ring.

    Pass ``check_alignment=False`` during search-surface SMEM pricing (which
    runs before ``bound_runtime_input_specialization_results`` is snapshotted)
    so aligned input vectors are never under-priced while non-contiguous,
    2-D/batched, or mismatched-dtype vectors still price as 0.
    """
    from ..memory_ops import tensor_proven_base_alignment

    kv_val = kv_leaf.tensor
    if not (
        kv_leaf.ndim == 1
        and not kv_leaf.is_batched
        and kv_val.ndim == 1
        and kv_val.is_contiguous()
        and kv_val.dtype == input_dtype
        and isinstance(k_total_size, int)
        and kv_val.shape[0] == k_total_size
    ):
        return False
    if not check_alignment:
        return True
    return tensor_proven_base_alignment(env, kv_val, (16,)) == 16


def tmem_a_kvec_tma_eligible_count(
    env: CompileEnvironment,
    match: OperandPrologueMatch | None,
    *,
    input_dtype: torch.dtype,
    k_total_size: int | None,
    check_alignment: bool = False,
) -> int:
    """Count of K-vector leaves in ``match`` eligible for TMEM-A TMA staging."""
    if match is None or match.side != "A" or match.raw_mode != "inplace":
        return 0
    return sum(
        is_tmem_a_kvec_tma_eligible(
            env,
            kv,
            input_dtype=input_dtype,
            k_total_size=k_total_size,
            check_alignment=check_alignment,
        )
        for kv in match.k_vecs
    )


def build_tmem_a_xform_role_stmts(
    df: DeviceFunction,
    *,
    a_prologue: OperandPrologueMatch,
    sA_var: str,
    side_sA_vars: Sequence[str],
    tCrA_xform_var: str,
    tiled_mma_var: str,
    thr_mma_var: str,
    mma_tiler_expr: str,
    a_pipe_var: str,
    a_cons_state: str,
    t_pipe_var: str,
    t_prod_state: str,
    k_vec_arg_names: Sequence[str],
    k_vec_smem_vars: Sequence[str | None],
    mn_vec_arg_names: Sequence[str],
    prologue_scalar_locals: Mapping[torch.fx.Node, str],
    cta_m: int,
    bk: int,
    ab_stages: int,
    is_two_cta: bool,
    a_xform_warp_begin: int,
    m_size: int,
    k_size: int,
    input_dtype: torch.dtype,
    m_tile_origin_expr: str,
    mma_slice_linear_var: str,
    k_tile_begin_expr: str | None = None,
    k_tile_end_expr: str | None = None,
) -> list[ast.stmt]:
    """Emit the 4-warp (128-thread) TMEM-A transform role body for one tile.

    Applies ``a_prologue`` (pointwise ops, ``side_2d``, ``mn_vecs`` with or
    without hoisted MN DAGs, and TMA-staged or GMEM-fallback ``k_vecs``) via
    ``emit_fx_dag`` and stores the transformed tile into the 4-stage TMEM-A
    ring via ``tcgen05.st.32x32b.x8``."""
    assert cta_m == 128 and bk == 64 and k_size % bk == 0
    assert a_xform_warp_begin % 4 == 0, (
        "TMEM-A tcgen05.st.32x32b requires a 4-warp hardware-aligned warpgroup"
    )
    k_tiles = k_size // bk
    dtype_str = _cutlass_dtype_str(input_dtype)
    n_groups = 4  # 64 K-elements / 16 elements per St32x32bOp(Repetition(8))

    xf_tidx = df.new_var("_ta_tidx")
    lane_var = df.new_var("_ta_lane")
    copy_atom_var = df.new_var("_ta_copy_atom")
    dst_copy_var = df.new_var("_ta_dst_copy")
    tAsA_in = df.new_var("_ta_sA_in")
    tAtA_out = df.new_var("_ta_tA_out")
    frag_shape_var = df.new_var("_ta_frag_shape")
    tArA = df.new_var("_ta_rA")
    k_idx_var = df.new_var("_ta_kt")
    prev_t_state = df.new_var("_ta_prev_t")
    m_base_var = df.new_var("_ta_m_base")
    grow_var = df.new_var("_ta_grow")

    side_in_vars = [df.new_var(f"_ta_sSide{j}_in") for j in range(len(side_sA_vars))]
    side_r_vars = [df.new_var(f"_ta_rSide{j}") for j in range(len(side_sA_vars))]

    kvec_in_vars: list[str | None] = []
    kvec_r_vars: list[str] = []
    kvec_r1d_vars: list[str | None] = []
    assert len(k_vec_smem_vars) == len(a_prologue.k_vecs)
    for ki, smem_kv in enumerate(k_vec_smem_vars):
        kvec_in_vars.append(
            df.new_var(f"_ta_sKV{ki}_in") if smem_kv is not None else None
        )
        kvec_r_vars.append(df.new_var(f"_ta_rKV{ki}_g"))
        kvec_r1d_vars.append(
            None if smem_kv is not None else df.new_var(f"_ta_rKV1d{ki}_g")
        )

    mvec_val_vars: list[str] = []
    for mi in range(len(a_prologue.mn_vecs)):
        mvec_val_vars.append(df.new_var(f"_ta_mv{mi}"))

    raw_dtype = (
        a_prologue.raw_dtype
        if a_prologue.raw_mode in ("ldg", "compact_tma")
        else input_dtype
    )
    raw_dtype_str = _cutlass_dtype_str(raw_dtype)
    raw_diff_dtype = raw_dtype is not input_dtype
    tArA_raw = df.new_var("_ta_rA_raw") if raw_diff_dtype else tArA

    lines: list[str] = [
        (
            f"{xf_tidx} = cutlass.Int32(cute.arch.thread_idx()[0]) "
            "+ cutlass.Int32(cute.arch.thread_idx()[1]) * cutlass.Int32(32) "
            f"- cutlass.Int32({32 * a_xform_warp_begin})"
        ),
        f"{lane_var} = {xf_tidx} % cutlass.Int32(32)",
        (
            f"{copy_atom_var} = cutlass.utils.mixed_input_helpers.get_copy_atom_a_transform("
            f"{dtype_str}, {is_two_cta!s}, cute.nvgpu.tcgen05.OperandSource.TMEM, "
            f"{tiled_mma_var}.partition_shape_A("
            f"cute.dice({mma_tiler_expr}, (1, None, 1))), {dtype_str})"
        ),
    ]
    if raw_diff_dtype:
        thr_r2t_var = df.new_var("_ta_thr_r2t")
        lines.extend(
            (
                (
                    f"{dst_copy_var} = cute.nvgpu.tcgen05.make_tmem_copy("
                    f"{copy_atom_var}, {tCrA_xform_var}[(None, None, None, 0)])"
                ),
                f"{thr_r2t_var} = {dst_copy_var}.get_slice({xf_tidx})",
                f"{tAsA_in} = {thr_r2t_var}.partition_S({sA_var})",
                f"{tAtA_out} = {thr_r2t_var}.partition_D({tCrA_xform_var})",
            )
        )
    else:
        lines.append(
            f"_, {dst_copy_var}, {tAsA_in}, {tAtA_out} = "
            "cutlass.utils.mixed_input_helpers.transform_partition("
            "cute.nvgpu.tcgen05.OperandSource.TMEM, "
            "cutlass.utils.mixed_input_helpers.TransformMode.ConvertOnly, "
            f"None, {copy_atom_var}, {sA_var}, {tCrA_xform_var}, {xf_tidx})"
        )
    for s_var, s_in in zip(side_sA_vars, side_in_vars, strict=True):
        lines.append(
            f"_, _, {s_in}, _ = "
            "cutlass.utils.mixed_input_helpers.transform_partition("
            "cute.nvgpu.tcgen05.OperandSource.TMEM, "
            "cutlass.utils.mixed_input_helpers.TransformMode.ConvertOnly, "
            f"None, {copy_atom_var}, {s_var}, {tCrA_xform_var}, {xf_tidx})"
        )
    lines.extend(
        (
            f"{frag_shape_var} = {tAsA_in}[(None, None, None, None, 0)].shape",
            f"{tArA} = cute.make_rmem_tensor({frag_shape_var}, {dtype_str})",
            *(
                (
                    f"{tArA_raw} = cute.make_rmem_tensor({frag_shape_var}, {raw_dtype_str})",
                )
                if raw_diff_dtype
                else ()
            ),
        )
    )
    # Issue 2-D and TMA-staged k_vec SMEM loads (sA, side_2d, sV) back-to-back
    # at the top of the K-loop so all LDS.128 latencies overlap; non-staged
    # GMEM k_vecs load per group inside the group loop below.
    grp_shape_var = df.new_var("_ta_grp_shape")
    lines.append(f"{grp_shape_var} = {tArA}[(None, None, None, 0)].shape")
    for sr_v in side_r_vars:
        lines.append(f"{sr_v} = cute.make_rmem_tensor({frag_shape_var}, {dtype_str})")

    kvec_src_1d_exprs: list[str | None] = []
    bm_mma = cta_m * (2 if is_two_cta else 1)
    grp_elems = bk // n_groups  # 16 contiguous K-elements per group
    for ki, (kv_leaf, kv_arg, smem_kv, kv_in) in enumerate(
        zip(
            a_prologue.k_vecs,
            k_vec_arg_names,
            k_vec_smem_vars,
            kvec_in_vars,
            strict=True,
        )
    ):
        kv_dt_str = _cutlass_dtype_str(kv_leaf.dtype)
        if smem_kv is not None and kv_in is not None:
            # TMA-staged k_vec: allocate a full K-tile register buffer so
            # all 4 LDS.128s issue back-to-back with sA at the top of the
            # K-loop (overlapping SMEM latency) instead of stalling inside
            # each group iteration.
            lines.append(
                f"{kvec_r_vars[ki]} = cute.make_rmem_tensor({frag_shape_var}, {kv_dt_str})"
            )
            kv_bc = df.new_var(f"_ta_sKV{ki}_bc")
            kv_part = df.new_var(f"_ta_tCsKV{ki}")
            lines.extend(
                (
                    (
                        f"{kv_bc} = cute.make_tensor({smem_kv}.iterator, "
                        f"cute.make_layout(({bm_mma}, {bk}, {ab_stages}), "
                        f"stride=(0, 1, {bk})))"
                    ),
                    f"{kv_part} = {thr_mma_var}.partition_A({kv_bc})",
                    (
                        f"_, _, {kv_in}, _ = "
                        "cutlass.utils.mixed_input_helpers.transform_partition("
                        "cute.nvgpu.tcgen05.OperandSource.TMEM, "
                        "cutlass.utils.mixed_input_helpers.TransformMode.ConvertOnly, "
                        f"None, {copy_atom_var}, {kv_part}, {tCrA_xform_var}, {xf_tidx})"
                    ),
                )
            )
            kvec_src_1d_exprs.append(None)
        else:
            # Non-staged GMEM fallback (e.g. fp32 k_vec): allocate a
            # single-group (16-element) buffer to avoid spilling live
            # registers across the GMEM loads.
            lines.append(
                f"{kvec_r_vars[ki]} = cute.make_rmem_tensor({grp_shape_var}, {kv_dt_str})"
            )
            kv_r1d = kvec_r1d_vars[ki]
            assert kv_r1d is not None
            lines.append(
                f"{kv_r1d} = cute.make_tensor("
                f"{kvec_r_vars[ki]}.iterator, cute.make_layout(({grp_elems},), stride=(1,)))"
            )
            if kv_leaf.ndim == 2:
                kv_1d_expr = (
                    f"{kv_arg}[cutlass.Int32(0), None]"
                    if kv_leaf.row_major_2d
                    else f"{kv_arg}[None, cutlass.Int32(0)]"
                )
            else:
                kv_1d_expr = kv_arg
            kvec_src_1d_exprs.append(kv_1d_expr)

    hoisted_mn_vars: dict[torch.fx.Node, str] = {}
    if a_prologue.mn_vecs:
        if is_two_cta:
            lines.append(
                f"{m_base_var} = ({m_tile_origin_expr}) "
                f"+ cutlass.Int32({mma_slice_linear_var}) * cutlass.Int32({cta_m})"
            )
        else:
            lines.append(f"{m_base_var} = {m_tile_origin_expr}")
        lines.append(
            f"{grow_var} = cutlass.min({m_base_var} + {xf_tidx}, cutlass.Int32({m_size - 1}))"
        )
        mn_inputs: dict[torch.fx.Node, str] = dict(prologue_scalar_locals)
        for mi, (mv_leaf, mv_arg) in enumerate(
            zip(a_prologue.mn_vecs, mn_vec_arg_names, strict=True)
        ):
            mv_dt_str = _cutlass_dtype_str(mv_leaf.dtype)
            if mv_leaf.ndim == 2:
                idx_expr = (
                    f"(cutlass.Int32(0), {grow_var})"
                    if mv_leaf.row_major_2d
                    else f"({grow_var}, cutlass.Int32(0))"
                )
            else:
                idx_expr = grow_var
            lines.append(f"{mvec_val_vars[mi]} = {mv_dt_str}({mv_arg}[{idx_expr}])")
            mn_inputs[mv_leaf.load_node] = mvec_val_vars[mi]
        if a_prologue.hoisted_mn_dag is not None:
            h_outs = emit_fx_dag(
                a_prologue.hoisted_mn_dag,
                mn_inputs,
                new_var=df.new_var,
                lines=lines,
                indent="",
                prefix="_ta_hmn",
            )
        else:
            h_outs = mn_inputs
        for orig_node, hoisted_root in a_prologue.hoisted_mn_bindings:
            if hoisted_root in h_outs:
                hoisted_mn_vars[orig_node] = h_outs[hoisted_root]

    k_begin_s = (
        k_tile_begin_expr if k_tile_begin_expr is not None else "cutlass.Int32(0)"
    )
    k_end_s = (
        k_tile_end_expr if k_tile_end_expr is not None else f"cutlass.Int32({k_tiles})"
    )
    lines.extend(
        (
            f"{prev_t_state} = {t_prod_state}.clone()",
            f"for {k_idx_var} in cutlass.range({k_begin_s}, {k_end_s}, 1, unroll=1):",
            f"    {a_pipe_var}.consumer_wait({a_cons_state})",
            f"    cute.autovec_copy({tAsA_in}[(None, None, None, None, {a_cons_state}.index)], {tArA_raw})",
        )
    )
    ind = "    "
    for s_in, sr_v in zip(side_in_vars, side_r_vars, strict=True):
        lines.append(
            f"{ind}cute.autovec_copy({s_in}[(None, None, None, None, {a_cons_state}.index)], {sr_v})"
        )
    for kv_in, kv_r in zip(kvec_in_vars, kvec_r_vars, strict=True):
        if kv_in is not None:
            lines.append(
                f"{ind}cute.autovec_copy({kv_in}[(None, None, None, None, {a_cons_state}.index)], {kv_r})"
            )

    # Unroll the 4 contiguous 16-element K-groups per thread (1 thread = 1 row).
    for gi in range(n_groups):
        a0_ssa = df.new_var(f"_ta_a0_g{gi}")
        lines.append(f"{ind}{a0_ssa} = {tArA_raw}[(None, None, None, {gi})].load()")
        sf_ssa_by_idx: list[str] = []
        for j, (_sf_leaf, sr_v) in enumerate(
            zip(a_prologue.side_2d, side_r_vars, strict=True)
        ):
            sf_ssa = df.new_var(f"_ta_sf{j}_g{gi}")
            lines.append(f"{ind}{sf_ssa} = {sr_v}[(None, None, None, {gi})].load()")
            sf_ssa_by_idx.append(sf_ssa)

        pro_inputs: dict[torch.fx.Node, str] = dict(prologue_scalar_locals)
        pro_inputs[a_prologue.primary_2d.load_node] = a0_ssa
        for j, sf_leaf in enumerate(a_prologue.side_2d):
            pro_inputs[sf_leaf.load_node] = sf_ssa_by_idx[j]
        for ki, kv_leaf in enumerate(a_prologue.k_vecs):
            kv_ssa = df.new_var(f"_ta_kv{ki}_g{gi}")
            kv_in = kvec_in_vars[ki]
            if kv_in is not None:
                lines.append(
                    f"{ind}{kv_ssa} = {kvec_r_vars[ki]}[(None, None, None, {gi})].load()"
                )
            else:
                src_1d = kvec_src_1d_exprs[ki]
                kv_r1d = kvec_r1d_vars[ki]
                assert src_1d is not None and kv_r1d is not None
                lines.extend(
                    (
                        (
                            f"{ind}cute.autovec_copy("
                            f"cute.local_tile({src_1d}, ({grp_elems},), "
                            f"({k_idx_var} * cutlass.Int32({n_groups}) + cutlass.Int32({gi}),)), "
                            f"{kv_r1d})"
                        ),
                        f"{ind}{kv_ssa} = {kvec_r_vars[ki]}.load()",
                    )
                )
            pro_inputs[kv_leaf.load_node] = kv_ssa
        for mi, mv_leaf in enumerate(a_prologue.mn_vecs):
            pro_inputs[mv_leaf.load_node] = mvec_val_vars[mi]
        pro_inputs.update(hoisted_mn_vars)
        assert a_prologue.dag is not None
        pro_outs = emit_fx_dag(
            a_prologue.dag,
            pro_inputs,
            new_var=df.new_var,
            lines=lines,
            indent=ind,
            prefix=f"_ta_pro_g{gi}",
        )
        pro_out = pro_outs[a_prologue.dag_root]
        # 16-element TMEM-A fragments convert natively via ``.to(...)``.
        lines.append(
            f"{ind}{tArA}[(None, None, None, {gi})].store(({pro_out}).to({dtype_str}))"
        )

    lines.extend(
        (
            f"{ind}if {k_idx_var} > {k_begin_s}:",
            f"{ind}    cute.arch.fence_view_async_tmem_store()",
            f"{ind}    {t_pipe_var}.producer_commit({prev_t_state})",
            f"{ind}{t_pipe_var}.producer_acquire({t_prod_state})",
            (
                f"{ind}cute.copy({dst_copy_var}, {tArA}, "
                f"{tAtA_out}[(None, None, None, None, {t_prod_state}.index)])"
            ),
            f"{ind}{a_pipe_var}.consumer_release({a_cons_state})",
            f"{ind}{a_cons_state}.advance()",
            f"{ind}{prev_t_state} = {t_prod_state}.clone()",
            f"{ind}{t_prod_state}.advance()",
            "cute.arch.fence_view_async_tmem_store()",
            f"{t_pipe_var}.producer_commit({prev_t_state})",
        )
    )

    return ast.parse("\n".join(lines)).body
