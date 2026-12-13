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

import torch

from ..tcgen05_constants import TCGEN05_A_SOURCE_TMEM
from ..tcgen05_constants import TCGEN05_C_STORE_MODE_NORMAL
from ..tcgen05_constants import TCGEN05_EPILOGUE_LAYOUT_NORMAL
from ..tcgen05_constants import TCGEN05_MAX_TMEM_COLS
from ..tcgen05_constants import TCGEN05_TMEM_A_STAGES
from ..tcgen05_constants import TCGEN05_TMEM_A_TWO_CTA_ACC_COLS
from .operand_prologue import dtype_str as _cutlass_dtype_str
from .pointwise_epilogue import emit_fx_dag
from .side_k_reduction import _host_tensor_arg_name
from .side_k_reduction import _try_build_unified_xform_dag

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ...compile_environment import CompileEnvironment
    from ...device_function import DeviceFunction
    from .operand_prologue import OperandPrologueMatch
    from .operand_prologue import PrologueVecLeaf
    from .side_k_reduction import ASideKReductionMatch


def tmem_a_prologue_eligible(
    *,
    prologue_side: str | None,
    prologue_raw_mode: str,
    prologue_raw_itemsize: int,
    prologue_is_mn_major: bool,
    has_side_2d: bool,
    prologue_is_batched: bool,
    has_group_vecs: bool,
    has_compact_side_2d: bool,
    has_side_store: bool,
    is_packed_int4: bool,
    primary_tma_aligned: bool = True,
    input_is_bf16: bool = False,
    has_k_vecs: bool = False,
) -> bool:
    """Single source of truth for whether an operand-A prologue's shape/layout
    properties can use Blackwell TMEM-A (TS MMA).

    TS MMA consumes K-major TMEM-A tiles: unbatched side-A prologues without
    side stores or compact side-2D rings are eligible for K-major ``inplace``
    or 16B-aligned ``ldg``/``compact_tma`` (without side-2D), K-major packed
    ``int4`` ``compact_tma`` (bf16 MMA, no side-2D or K-vectors), and MN-major
    8-bit ``compact_tma`` (bf16 MMA, no side-2D or K-vectors, transposed via
    ``ldmatrix.m16n16.x2.trans.b8``). Group-scale vectors are admitted on
    8-bit and packed-``int4`` ``compact_tma``."""
    if (
        prologue_side != "A"
        or prologue_is_batched
        or has_compact_side_2d
        or has_side_store
    ):
        return False
    is_mn8_compact = (
        prologue_raw_mode == "compact_tma"
        and prologue_is_mn_major
        and prologue_raw_itemsize == 1
        and not has_side_2d
        and primary_tma_aligned
        and input_is_bf16
        and not has_k_vecs
    )
    is_k8_compact = (
        prologue_raw_mode == "compact_tma"
        and not prologue_is_mn_major
        and not is_packed_int4
        and prologue_raw_itemsize == 1
        and not has_side_2d
        and primary_tma_aligned
    )
    is_i4_compact = (
        prologue_raw_mode == "compact_tma"
        and is_packed_int4
        and not prologue_is_mn_major
        and not has_side_2d
        and primary_tma_aligned
        and input_is_bf16
        and not has_k_vecs
    )
    if is_packed_int4:
        return is_i4_compact
    if has_group_vecs and not (is_mn8_compact or is_k8_compact):
        return False
    if prologue_is_mn_major:
        return is_mn8_compact
    if prologue_raw_mode == "inplace":
        return True
    if prologue_raw_mode in ("ldg", "compact_tma"):
        return not has_side_2d and primary_tma_aligned
    return False


def tcgen05_tmem_a_stage_count(
    *, bk: int, input_dtype_bytes: int, two_cta_per_sm: bool = False
) -> int:
    """Number of TMEM-A ring stages for a ``tcgen05_a_source='tmem'`` kernel.

    Standard 1-CTA/SM launches use ``TCGEN05_TMEM_A_STAGES`` (4) inside a
    512-column TMEM allocation. When ``two_cta_per_sm`` is active, each CTA
    allocates 256 TMEM columns (``TCGEN05_TMEM_A_TWO_CTA_ACC_COLS`` reserved for
    accumulators, the remaining 192 for the TMEM-A ring), yielding 3 stages at
    ``bk=128`` (bf16) or 4 at ``bk=64``.
    """
    if not two_cta_per_sm:
        return TCGEN05_TMEM_A_STAGES
    stage_cols = bk * input_dtype_bytes * 8 // 32
    if stage_cols <= 0:
        return TCGEN05_TMEM_A_STAGES
    return min(
        TCGEN05_TMEM_A_STAGES,
        (TCGEN05_MAX_TMEM_COLS // 2 - TCGEN05_TMEM_A_TWO_CTA_ACC_COLS) // stage_cols,
    )


def tcgen05_tmem_a_two_cta_per_sm_admitted(
    *,
    a_source_tmem: bool,
    cluster_m: int,
    cluster_n: int,
    xform_warps: int,
    bk: int,
    bn: int,
    acc_stages: int,
    input_dtype_bytes: int,
    split_k: int,
    ab_stages: int,
    ab_stages_2cta_cap: int,
) -> bool:
    """Single source of truth for whether a 1-CTA ``TMEM-A`` launch fits 2
    resident CTAs per SM on SM10x (shared by config repair and planning).

    Requires 256 TMEM columns (``acc_stages * bn <= TCGEN05_TMEM_A_TWO_CTA_ACC_COLS``
    plus ``>= 2`` TMEM-A stages in the remaining 192 columns), 4 transform warps
    (12 warps/CTA so 2 CTAs stay within 64K registers/SM without ``setmaxregister``),
    no cluster or split-K, and ``ab_stages`` within ``ab_stages_2cta_cap`` from
    ``smem.max_ab_stages_that_fit(..., ctas_per_sm=2)``.
    """
    if (
        not a_source_tmem
        or cluster_m != 1
        or cluster_n != 1
        or xform_warps != 4
        or split_k != 1
        or bk not in (64, 128)
        or input_dtype_bytes != 2
        or acc_stages * bn > TCGEN05_TMEM_A_TWO_CTA_ACC_COLS
        or ab_stages_2cta_cap < 2
        or ab_stages > ab_stages_2cta_cap
    ):
        return False
    return (
        tcgen05_tmem_a_stage_count(
            bk=bk, input_dtype_bytes=input_dtype_bytes, two_cta_per_sm=True
        )
        >= 2
    )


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
    prologue_raw_itemsize: int = 2,
    prologue_is_mn_major: bool = False,
    is_packed_int4: bool = False,
    has_side_2d: bool = False,
    prologue_is_batched: bool = False,
    has_group_vecs: bool = False,
    has_k_vecs: bool = False,
    has_compact_side_2d: bool = False,
    has_side_store: bool = False,
    primary_tma_aligned: bool = True,
    input_is_bf16: bool = False,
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
    # MN-major 8-bit ldmatrix.trans -> TMEM-A packs outputs as bf16 via
    # ``_cute_bf16x4_to_i32x2`` and does not bind K-vector fragments.
    is_mn8_compact = (
        prologue_raw_mode == "compact_tma"
        and prologue_is_mn_major
        and prologue_raw_itemsize == 1
        and not has_side_2d
        and not is_packed_int4
        and input_is_bf16
        and not has_k_vecs
    )
    is_k8_compact = (
        prologue_raw_mode == "compact_tma"
        and not prologue_is_mn_major
        and prologue_raw_itemsize == 1
        and not is_packed_int4
        and not has_side_2d
    )
    is_i4_compact = (
        prologue_raw_mode == "compact_tma"
        and is_packed_int4
        and not prologue_is_mn_major
        and not has_side_2d
        and input_is_bf16
        and not has_k_vecs
    )
    is_narrow_compact = is_mn8_compact or is_k8_compact or is_i4_compact
    if not tmem_a_prologue_eligible(
        prologue_side=prologue_side,
        prologue_raw_mode=prologue_raw_mode,
        prologue_raw_itemsize=prologue_raw_itemsize,
        prologue_is_mn_major=prologue_is_mn_major,
        has_side_2d=has_side_2d,
        prologue_is_batched=prologue_is_batched,
        has_group_vecs=has_group_vecs,
        has_compact_side_2d=has_compact_side_2d,
        has_side_store=has_side_store,
        is_packed_int4=is_packed_int4,
        primary_tma_aligned=primary_tma_aligned,
        input_is_bf16=input_is_bf16,
        has_k_vecs=has_k_vecs,
    ):
        return False
    if input_dtype_bytes != 2:
        return False
    allowed_bks = (64, 128) if is_narrow_compact else (64,)
    if bk not in allowed_bks:
        return False
    if not (isinstance(k_size, int) and k_size >= bk and k_size % bk == 0):
        return False
    valid_cluster = (cluster_m == 2 and bm == 256 and cluster_n in (1, 2)) or (
        cluster_m == 1 and bm == 128 and cluster_n == 1
    )
    if not valid_cluster:
        return False
    m_divisible = isinstance(m_size, int) and m_size > 0 and m_size % bm == 0
    m_edge_two_cta = (
        isinstance(m_size, int) and m_size > 0 and cluster_m == 2 and bm == 256
    )
    if not (m_divisible or m_edge_two_cta):
        return False
    swapped_one_cta = (
        swapped_prologue and cluster_m == 1 and bm == 128 and cluster_n == 1
    )
    allowed_bns = (
        (8, 16, 32, 64, 128, 256)
        if (is_mn8_compact and cluster_m == 1)
        else ((8, 16, 32, 64, 128) if swapped_one_cta else (64, 128, 256))
    )
    if bn not in allowed_bns:
        return False
    if (
        bk == 128
        and TCGEN05_TMEM_A_STAGES * (bk * input_dtype_bytes * 8 // 32) + acc_stages * bn
        > TCGEN05_MAX_TMEM_COLS
    ):
        # At bk=128 (256 TMEM-A cols), acc stages cannot overlap the ring;
        # TMEM-A + acc stages must fit in 512 TMEM columns.
        return False
    padded_n_ok = (
        (swapped_one_cta or (is_mn8_compact and swapped_prologue))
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
            (
                use_tma_store_epilogue
                or padded_n_ok
                or (is_mn8_compact and cluster_m == 1)
            )
            and (static_full_tiles or padded_n_ok)
        )
    )
    return (
        acc_stages in ((1, 2) if is_narrow_compact else (2,))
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
    a_prologue: OperandPrologueMatch | None,
    side_red: ASideKReductionMatch | None = None,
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
    sStats_ptr_var: str | None = None,
    stats_ready_mbar: str | None = None,
    stats_empty_mbar: str | None = None,
    stats_prod_state: str | None = None,
    k_vec_arg_names: Sequence[str],
    k_vec_smem_vars: Sequence[str | None],
    mn_vec_arg_names: Sequence[str],
    prologue_scalar_locals: Mapping[torch.fx.Node, str],
    post_scalar_locals: Mapping[torch.fx.Node, str] | None = None,
    cta_m: int,
    bk: int,
    ab_stages: int,
    acc_stages: int = 2,
    is_two_cta: bool,
    a_xform_warp_begin: int,
    m_size: int,
    k_size: int,
    input_dtype: torch.dtype,
    m_tile_origin_expr: str,
    mma_slice_linear_var: str,
    group_vec_arg_names: Sequence[str] = (),
    xform_warps: int = 4,
    sA_ptr_var: str = "",
    step_var: str = "",
    k_tile_begin_expr: str | None = None,
    k_tile_end_expr: str | None = None,
    split_k_splits: int = 1,
) -> list[ast.stmt]:
    """Emit the 4- or 8-warp TMEM-A transform role body for one tile.

    Handles pure ``a_prologue``, pure ``side_red`` (``A_fold``), and combined
    ``a_prologue + side_red`` (``A_reordered``) uniformly through
    ``emit_fx_dag``."""
    assert a_prologue is not None or side_red is not None
    is_mn8_trans = (
        a_prologue is not None
        and a_prologue.raw_mode == "compact_tma"
        and a_prologue.is_mn_major
        and a_prologue.raw_dtype.itemsize == 1
        and not a_prologue.is_packed_int4
        and input_dtype is torch.bfloat16
        and not a_prologue.k_vecs
        and side_red is None
    )
    is_k8_compact = (
        a_prologue is not None
        and a_prologue.raw_mode == "compact_tma"
        and not a_prologue.is_mn_major
        and a_prologue.raw_dtype.itemsize == 1
        and not a_prologue.is_packed_int4
    )
    is_i4_compact = (
        a_prologue is not None
        and a_prologue.is_i4_tmem_compact
        and input_dtype is torch.bfloat16
        and side_red is None
    )
    assert (
        cta_m == 128
        and bk
        in ((64, 128) if (is_mn8_trans or is_k8_compact or is_i4_compact) else (64,))
        and k_size % bk == 0
    )
    assert a_xform_warp_begin % 4 == 0, (
        "TMEM-A tcgen05.st requires a 4-warp hardware-aligned warpgroup"
    )
    k_tiles = k_size // bk
    dtype_str = _cutlass_dtype_str(input_dtype)

    if is_mn8_trans:
        assert a_prologue is not None and a_prologue.dag is not None
        assert sA_ptr_var
        assert xform_warps in (4, 8)
        n_groups_w = xform_warps // 4
        xf_tidx = df.new_var("_ta_tidx")
        grp_var = df.new_var("_ta_grp")
        xt_var = df.new_var("_ta_xt")
        q_var = df.new_var("_ta_q")
        lane_var = df.new_var("_ta_lane")
        lane_r_var = df.new_var("_ta_lr")
        m_base_var = df.new_var("_ta_m_base")
        s_ring_var = df.new_var("_ta_s_ring")
        t_ring_var = df.new_var("_ta_t_ring")
        k_idx_var = df.new_var("_ta_kt")
        s_st_var = df.new_var("_ta_s_st")
        t_st_var = df.new_var("_ta_t_st")
        lines_mn: list[str] = [
            (
                f"{xf_tidx} = cutlass.Int32(cute.arch.thread_idx()[0]) "
                "+ cutlass.Int32(cute.arch.thread_idx()[1]) * cutlass.Int32(32) "
                f"- cutlass.Int32({32 * a_xform_warp_begin})"
            ),
            f"{grp_var} = {xf_tidx} // cutlass.Int32(128)",
            f"{xt_var} = {xf_tidx} % cutlass.Int32(128)",
            f"{q_var} = {xt_var} // cutlass.Int32(32)",
            f"{lane_var} = {xt_var} % cutlass.Int32(32)",
            f"{lane_r_var} = {lane_var} % cutlass.Int32(16)",
            f"{s_ring_var} = {sA_ptr_var}.toint()",
            f"{t_ring_var} = {tCrA_xform_var}.iterator.toint()",
        ]
        # Hoist per-row mn_vecs once per tile for the 4 rows this thread owns
        # in the ldmatrix.m16n16.x2.trans.b8 / tcgen05.st.16x256b.x2 layout:
        # row[2*g + h] = m_base + 32*q + 16*g + 8*h + lane//4.
        mn_row_inputs: list[dict[torch.fx.Node, str]] = [
            dict(prologue_scalar_locals) for _ in range(4)
        ]
        mn_row_vars: list[str] = []
        if a_prologue.mn_vecs or a_prologue.group_vecs:
            if is_two_cta:
                lines_mn.append(
                    f"{m_base_var} = ({m_tile_origin_expr}) "
                    f"+ cutlass.Int32({mma_slice_linear_var}) * cutlass.Int32({cta_m})"
                )
            else:
                lines_mn.append(f"{m_base_var} = {m_tile_origin_expr}")
            for r_idx in range(4):
                g_i, h_i = r_idx // 2, r_idx % 2
                row_v = df.new_var(f"_ta_row{r_idx}")
                mn_row_vars.append(row_v)
                lines_mn.append(
                    f"{row_v} = cutlass.min("
                    f"{m_base_var} + {q_var} * cutlass.Int32(32) "
                    f"+ cutlass.Int32({16 * g_i + 8 * h_i}) "
                    f"+ ({lane_var} // cutlass.Int32(4)), "
                    f"cutlass.Int32({m_size - 1}))"
                )
                for mi, (mv_leaf, mv_arg) in enumerate(
                    zip(a_prologue.mn_vecs, mn_vec_arg_names, strict=True)
                ):
                    mv_dt_str = _cutlass_dtype_str(mv_leaf.dtype)
                    if mv_leaf.ndim == 2:
                        idx_e = (
                            f"(cutlass.Int32(0), {row_v})"
                            if mv_leaf.row_major_2d
                            else f"({row_v}, cutlass.Int32(0))"
                        )
                    else:
                        idx_e = row_v
                    mv_v = df.new_var(f"_ta_mv{mi}_r{r_idx}")
                    lines_mn.append(f"{mv_v} = {mv_dt_str}({mv_arg}[{idx_e}])")
                    mn_row_inputs[r_idx][mv_leaf.load_node] = mv_v
                if a_prologue.hoisted_mn_dag is not None:
                    h_outs = emit_fx_dag(
                        a_prologue.hoisted_mn_dag,
                        mn_row_inputs[r_idx],
                        new_var=df.new_var,
                        lines=lines_mn,
                        indent="",
                        prefix=f"_ta_hmn_r{r_idx}",
                    )
                    for orig_n, h_root in a_prologue.hoisted_mn_bindings:
                        mn_row_inputs[r_idx][orig_n] = h_outs[h_root]
                else:
                    for orig_n, h_root in a_prologue.hoisted_mn_bindings:
                        mn_row_inputs[r_idx][orig_n] = mn_row_inputs[r_idx][h_root]

        kb_e = (
            k_tile_begin_expr if k_tile_begin_expr is not None else "cutlass.Int32(0)"
        )
        ke_e = (
            k_tile_end_expr
            if k_tile_end_expr is not None
            else f"cutlass.Int32({k_tiles})"
        )
        # Preload per-(M, K-group) scales once per CTA tile into rmem when each
        # CTA's K-slice spans <= 64 groups: each warp's 32 lanes issue one
        # coalesced load per group (4x fewer GMEM loads than 4 rows/thread) and
        # distribute the 4 row scales via shuffle_sync inside the K-loop,
        # eliminating exposed GMEM latency stalls under HBM-saturated TMA.
        mn_gvec_preloaded: list[tuple[str, str, int, int] | None] = []
        if a_prologue.group_vecs:
            row_c_var: str | None = None
            eff_splits = max(1, split_k_splits)
            slice_k_tiles = -(-k_tiles // eff_splits)
            for gvi, (gv_leaf, gv_arg) in enumerate(
                zip(a_prologue.group_vecs, group_vec_arg_names, strict=True)
            ):
                n_total_g = max(1, k_size // gv_leaf.group_k)
                slice_g = min(
                    n_total_g,
                    max(1, -(-(slice_k_tiles * bk) // gv_leaf.group_k))
                    + (1 if eff_splits > 1 else 0),
                )
                if slice_g <= 64 and gv_leaf.dtype.itemsize <= 2:
                    if row_c_var is None:
                        row_c_var = df.new_var("_ta_row_c")
                        lines_mn.append(
                            f"{row_c_var} = cutlass.min("
                            f"{m_base_var} + {q_var} * cutlass.Int32(32) + {lane_var}, "
                            f"cutlass.Int32({m_size - 1}))"
                        )
                    gv_dt_str = _cutlass_dtype_str(gv_leaf.dtype)
                    g0_var = df.new_var(f"_ta_g0_{gvi}")
                    buf_var = df.new_var(f"_ta_gbuf_{gvi}")
                    gi_var = df.new_var(f"_ta_gi_{gvi}")
                    gidx_var = df.new_var(f"_ta_gidx_{gvi}")
                    g0_expr = (
                        kb_e
                        if gv_leaf.group_k == bk
                        else f"({kb_e} * cutlass.Int32({bk})) // cutlass.Int32({gv_leaf.group_k})"
                    )
                    idx_e = (
                        f"({gidx_var}, {row_c_var})"
                        if gv_leaf.group_first
                        else f"({row_c_var}, {gidx_var})"
                    )
                    lines_mn.extend(
                        (
                            f"{g0_var} = {g0_expr}",
                            f"{buf_var} = cute.make_rmem_tensor(({slice_g},), {gv_dt_str})",
                            f"for {gi_var} in cutlass.range_constexpr({slice_g}):",
                            (
                                f"    {gidx_var} = cutlass.min("
                                f"{g0_var} + cutlass.Int32({gi_var}), "
                                f"cutlass.Int32({n_total_g - 1}))"
                            ),
                            f"    {buf_var}[{gi_var}] = {gv_dt_str}({gv_arg}[{idx_e}])",
                        )
                    )
                    mn_gvec_preloaded.append(
                        (buf_var, g0_var, gv_leaf.group_k, slice_g)
                    )
                else:
                    mn_gvec_preloaded.append(None)

        lines_mn.append(
            f"for {k_idx_var} in cutlass.range({kb_e}, {ke_e}, 1, unroll=1):"
        )
        ind_m = "    "
        if n_groups_w > 1:
            assert step_var
            lines_mn.append(
                f"{ind_m}if {step_var} % cutlass.Int32({n_groups_w}) == {grp_var}:"
            )
            ind_m = "        "
        s_stage_bytes = cta_m * bk
        t_stage_cols = bk // 2
        # Resolve per-(M, K-group) scales (from preloaded rmem via shuffle_sync,
        # or via pre-wait GMEM load for very long K-slices > 64 groups).
        mn_row_inputs_k = [dict(d) for d in mn_row_inputs]
        for gvi, (gv_leaf, gv_arg) in enumerate(
            zip(a_prologue.group_vecs, group_vec_arg_names, strict=True)
        ):
            gv_dt_str = _cutlass_dtype_str(gv_leaf.dtype)
            gk_expr = (
                k_idx_var
                if gv_leaf.group_k == bk
                else f"({k_idx_var} * cutlass.Int32({bk})) // cutlass.Int32({gv_leaf.group_k})"
            )
            pre = mn_gvec_preloaded[gvi]
            if pre is not None:
                buf_var, g0_var, _, _ = pre
                sc_cur_var = df.new_var(f"_ta_gsc_{gvi}")
                lines_mn.append(
                    f"{ind_m}{sc_cur_var} = {buf_var}[{gk_expr} - {g0_var}]"
                )
                for r_idx in range(4):
                    g_i, h_i = r_idx // 2, r_idx % 2
                    src_lane = (
                        f"cutlass.Int32({16 * g_i + 8 * h_i}) "
                        f"+ ({lane_var} // cutlass.Int32(4))"
                    )
                    gv_v = df.new_var(f"_ta_gv{gvi}_r{r_idx}")
                    lines_mn.append(
                        f"{ind_m}{gv_v} = cute.arch.shuffle_sync({sc_cur_var}, {src_lane})"
                    )
                    mn_row_inputs_k[r_idx][gv_leaf.load_node] = gv_v
            else:
                for r_idx, row_v in enumerate(mn_row_vars):
                    idx_e = (
                        f"({gk_expr}, {row_v})"
                        if gv_leaf.group_first
                        else f"({row_v}, {gk_expr})"
                    )
                    gv_v = df.new_var(f"_ta_gv{gvi}_r{r_idx}")
                    lines_mn.append(f"{ind_m}{gv_v} = {gv_dt_str}({gv_arg}[{idx_e}])")
                    mn_row_inputs_k[r_idx][gv_leaf.load_node] = gv_v
        lines_mn.extend(
            (
                f"{ind_m}{a_pipe_var}.consumer_wait({a_cons_state})",
                f"{ind_m}{t_pipe_var}.producer_acquire({t_prod_state})",
                f"{ind_m}{s_st_var} = {s_ring_var} + {a_cons_state}.index * cutlass.Int32({s_stage_bytes})",
                f"{ind_m}{t_st_var} = {t_ring_var} + {t_prod_state}.index * cutlass.Int32({t_stage_cols})",
            )
        )
        word_conv = (
            "_cute_e4m3x4_word_to_f32x4"
            if a_prologue.raw_dtype is torch.float8_e4m3fn
            else "_cute_i8x4_word_to_bf16x4"
        )
        fast_i8_id = a_prologue.fast_int8_identity
        fast_i8_scale_kind, fast_i8_scale_idx = a_prologue.fast_int8_bf16_scale
        n_kp = bk // 32
        for g_i in range(2):
            m0_v = df.new_var(f"_ta_m0_g{g_i}")
            lines_mn.append(
                f"{ind_m}{m0_v} = {q_var} * cutlass.Int32(32) + cutlass.Int32({16 * g_i})"
            )
            for kp_i in range(n_kp):
                k_v = df.new_var(f"_ta_k_g{g_i}_p{kp_i}")
                addr_v = df.new_var(f"_ta_addr_g{g_i}_p{kp_i}")
                d_vars = [df.new_var(f"_ta_d{di}_g{g_i}_p{kp_i}") for di in range(4)]
                lines_mn.extend(
                    (
                        (
                            f"{ind_m}{k_v} = cutlass.Int32({32 * kp_i}) "
                            f"+ ({lane_var} // cutlass.Int32(16)) * cutlass.Int32(16) + {lane_r_var}"
                        ),
                        (
                            f"{ind_m}{addr_v} = {s_st_var} + {k_v} * cutlass.Int32(128) "
                            f"+ ((({m0_v} >> cutlass.Int32(4)) ^ ({k_v} & cutlass.Int32(7))) << cutlass.Int32(4))"
                        ),
                        f"{ind_m}{', '.join(d_vars)} = _cute_ldsm_x2_trans_b8({addr_v})",
                    )
                )
                reg_vars: list[str] = []
                for blk_i in range(2):
                    for h_i in range(2):
                        d_v = d_vars[2 * blk_i + h_i]
                        x4_v = df.new_var(f"_ta_x4_g{g_i}_p{kp_i}_b{blk_i}_h{h_i}")
                        lines_mn.append(f"{ind_m}{x4_v} = {word_conv}({d_v})")
                        if fast_i8_id:
                            pro_out = x4_v
                        elif fast_i8_scale_kind == "mn" and fast_i8_scale_idx >= 0:
                            sc_v = mn_row_inputs_k[2 * g_i + h_i][
                                a_prologue.mn_vecs[fast_i8_scale_idx].load_node
                            ]
                            pro_out = f"({x4_v} * {sc_v})"
                        elif fast_i8_scale_kind == "group" and fast_i8_scale_idx >= 0:
                            sc_v = mn_row_inputs_k[2 * g_i + h_i][
                                a_prologue.group_vecs[fast_i8_scale_idx].load_node
                            ]
                            pro_out = f"({x4_v} * {sc_v})"
                        else:
                            pro_in = dict(mn_row_inputs_k[2 * g_i + h_i])
                            pro_in[a_prologue.primary_2d.load_node] = x4_v
                            pro_outs = emit_fx_dag(
                                a_prologue.dag,
                                pro_in,
                                new_var=df.new_var,
                                lines=lines_mn,
                                indent=ind_m,
                                prefix=f"_ta_p_g{g_i}_p{kp_i}_b{blk_i}_h{h_i}",
                            )
                            pro_out = pro_outs[a_prologue.dag_root]
                        w0_v = df.new_var(f"_ta_w0_g{g_i}_p{kp_i}_b{blk_i}_h{h_i}")
                        w1_v = df.new_var(f"_ta_w1_g{g_i}_p{kp_i}_b{blk_i}_h{h_i}")
                        lines_mn.append(
                            f"{ind_m}{w0_v}, {w1_v} = _cute_bf16x4_to_i32x2({pro_out})"
                        )
                        reg_vars.extend((w0_v, w1_v))
                lines_mn.append(
                    f"{ind_m}_cute_tmem_st_16x256b_x2("
                    f"{t_st_var} + ({m0_v} << cutlass.Int32(16)) + cutlass.Int32({16 * kp_i}), "
                    f"{', '.join(reg_vars)})"
                )
        lines_mn.extend(
            (
                f"{ind_m}cute.arch.fence_view_async_tmem_store()",
                f"{ind_m}{a_pipe_var}.consumer_release({a_cons_state})",
                f"{ind_m}{t_pipe_var}.producer_commit({t_prod_state})",
                f"    {a_cons_state}.advance()",
                f"    {t_prod_state}.advance()",
                *(
                    (f"    {step_var} = {step_var} + cutlass.Int32(1)",)
                    if n_groups_w > 1
                    else ()
                ),
            )
        )
        return ast.parse("\n".join(lines_mn)).body

    n_groups = bk // 16  # 16 contiguous K-elements per St32x32bOp(Repetition(8))
    n_groups_w = (xform_warps // 4) if is_i4_compact else 1
    assert n_groups_w in (1, 2)

    xf_tidx = df.new_var("_ta_tidx")
    grp_var = df.new_var("_ta_grp") if n_groups_w > 1 else ""
    xt_var = df.new_var("_ta_xt") if n_groups_w > 1 else xf_tidx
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
    if a_prologue is not None:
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
    if a_prologue is not None:
        for mi in range(len(a_prologue.mn_vecs)):
            mvec_val_vars.append(df.new_var(f"_ta_mv{mi}"))

    n_terms = len(side_red.terms) if side_red is not None else 0
    n_posts = len(side_red.post_terminals) if side_red is not None else 0
    stat_r_vars = [df.new_var(f"_ta_rS{t}") for t in range(n_terms)]

    raw_dtype = (
        a_prologue.raw_dtype
        if a_prologue is not None and a_prologue.raw_mode in ("ldg", "compact_tma")
        else input_dtype
    )
    raw_dtype_str = _cutlass_dtype_str(raw_dtype)
    raw_diff_dtype = raw_dtype is not input_dtype and not is_i4_compact
    tArA_raw = df.new_var("_ta_rA_raw") if raw_diff_dtype else tArA
    words_per_row = bk // 8
    sA_u32_var = df.new_var("_ta_sA_u32") if is_i4_compact else ""
    rA_u32_var = df.new_var("_ta_rA_u32") if is_i4_compact else ""

    lines: list[str] = [
        (
            f"{xf_tidx} = cutlass.Int32(cute.arch.thread_idx()[0]) "
            "+ cutlass.Int32(cute.arch.thread_idx()[1]) * cutlass.Int32(32) "
            f"- cutlass.Int32({32 * a_xform_warp_begin})"
        ),
        *(
            (
                f"{grp_var} = {xf_tidx} // cutlass.Int32(128)",
                f"{xt_var} = {xf_tidx} % cutlass.Int32(128)",
            )
            if n_groups_w > 1
            else ()
        ),
        f"{lane_var} = {xt_var} % cutlass.Int32(32)",
        (
            f"{copy_atom_var} = cutlass.utils.mixed_input_helpers.get_copy_atom_a_transform("
            f"{dtype_str}, {is_two_cta!s}, cute.nvgpu.tcgen05.OperandSource.TMEM, "
            f"{tiled_mma_var}.partition_shape_A("
            f"cute.dice({mma_tiler_expr}, (1, None, 1))), {dtype_str})"
        ),
    ]
    if is_i4_compact:
        assert sA_ptr_var
        thr_r2t_var = df.new_var("_ta_thr_r2t")
        lines.extend(
            (
                (
                    f"{dst_copy_var} = cute.nvgpu.tcgen05.make_tmem_copy("
                    f"{copy_atom_var}, {tCrA_xform_var}[(None, None, None, 0)])"
                ),
                f"{thr_r2t_var} = {dst_copy_var}.get_slice({xt_var})",
                f"{tAtA_out} = {thr_r2t_var}.partition_D({tCrA_xform_var})",
                (
                    f"{sA_u32_var} = cute.make_tensor("
                    f"cute.recast_ptr({sA_ptr_var}, dtype=cutlass.Uint32), "
                    f"cute.make_layout(({words_per_row}, {cta_m}, {ab_stages}), "
                    f"stride=(1, {words_per_row}, {cta_m * words_per_row})))"
                ),
                f"{rA_u32_var} = cute.make_rmem_tensor(({words_per_row},), cutlass.Uint32)",
                f"{frag_shape_var} = {thr_r2t_var}.partition_S({tCrA_xform_var})[(None, None, None, None, 0)].shape",
                f"{tArA} = cute.make_rmem_tensor({frag_shape_var}, {dtype_str})",
            )
        )
    elif raw_diff_dtype:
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
    if not is_i4_compact:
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
    if a_prologue is not None:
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
    if a_prologue is not None and (a_prologue.mn_vecs or a_prologue.group_vecs):
        if is_two_cta:
            lines.append(
                f"{m_base_var} = ({m_tile_origin_expr}) "
                f"+ cutlass.Int32({mma_slice_linear_var}) * cutlass.Int32({cta_m})"
            )
        else:
            lines.append(f"{m_base_var} = {m_tile_origin_expr}")
        lines.append(
            f"{grow_var} = cutlass.min({m_base_var} + {xt_var}, cutlass.Int32({m_size - 1}))"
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
        if a_prologue.mn_vecs:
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
    # Preload per-(M, K-group) scales once per CTA tile into rmem only when
    # consecutive K-groups are strided in memory (not contiguous along the
    # group axis) and each CTA's K-slice spans <= 64 groups. When consecutive
    # groups of a thread's row are contiguous (stride 1, e.g. s[N, K/g] or the
    # transposed view s.t() of shape [K/g, N]), an in-loop load ahead of
    # consumer_wait hits L1 directly without spilling a dynamically indexed
    # rmem buffer to local memory.
    for sr_v in stat_r_vars:
        lines.extend(
            (
                f"{sr_v} = cute.make_rmem_tensor({grp_shape_var}, cutlass.Float32)",
                f"{sr_v}.fill(cutlass.Float32(0.0))",
            )
        )

    k_gvec_preloaded: list[tuple[str, str] | None] = []
    if a_prologue is not None and a_prologue.group_vecs:
        eff_splits = max(1, split_k_splits)
        slice_k_tiles = -(-k_tiles // eff_splits)
        for gvi, (gv_leaf, gv_arg) in enumerate(
            zip(a_prologue.group_vecs, group_vec_arg_names, strict=True)
        ):
            n_total_g = max(1, k_size // gv_leaf.group_k)
            slice_g = min(
                n_total_g,
                max(1, -(-(slice_k_tiles * bk) // gv_leaf.group_k))
                + (1 if eff_splits > 1 else 0),
            )
            grp_dim = 0 if gv_leaf.group_first else 1
            grp_contig = (
                gv_leaf.tensor.ndim == 2
                and isinstance(gv_leaf.tensor.stride(grp_dim), int)
                and gv_leaf.tensor.stride(grp_dim) == 1
            )
            if not grp_contig and slice_g <= 64 and gv_leaf.dtype.itemsize <= 2:
                gv_dt_str = _cutlass_dtype_str(gv_leaf.dtype)
                g0_var = df.new_var(f"_ta_kg0_{gvi}")
                buf_var = df.new_var(f"_ta_kgbuf_{gvi}")
                gi_var = df.new_var(f"_ta_kgi_{gvi}")
                gidx_var = df.new_var(f"_ta_kgidx_{gvi}")
                g0_expr = (
                    k_begin_s
                    if gv_leaf.group_k == bk
                    else f"({k_begin_s} * cutlass.Int32({bk})) // cutlass.Int32({gv_leaf.group_k})"
                )
                idx_expr = (
                    f"({gidx_var}, {grow_var})"
                    if gv_leaf.group_first
                    else f"({grow_var}, {gidx_var})"
                )
                lines.extend(
                    (
                        f"{g0_var} = {g0_expr}",
                        f"{buf_var} = cute.make_rmem_tensor(({slice_g},), {gv_dt_str})",
                        f"for {gi_var} in cutlass.range_constexpr({slice_g}):",
                        (
                            f"    {gidx_var} = cutlass.min("
                            f"{g0_var} + cutlass.Int32({gi_var}), "
                            f"cutlass.Int32({n_total_g - 1}))"
                        ),
                        f"    {buf_var}[{gi_var}] = {gv_dt_str}({gv_arg}[{idx_expr}])",
                    )
                )
                k_gvec_preloaded.append((buf_var, g0_var))
            else:
                k_gvec_preloaded.append(None)

    if n_groups_w > 1:
        assert step_var
        lines.extend(
            (
                f"for {k_idx_var} in cutlass.range({k_begin_s}, {k_end_s}, 1, unroll=1):",
                f"    if {step_var} % cutlass.Int32({n_groups_w}) == {grp_var}:",
            )
        )
        ind = "        "
    else:
        lines.extend(
            (
                f"{prev_t_state} = {t_prod_state}.clone()",
                f"for {k_idx_var} in cutlass.range({k_begin_s}, {k_end_s}, 1, unroll=1):",
            )
        )
        ind = "    "
    gvec_val_vars: list[str] = []
    if a_prologue is not None:
        for gvi, (gv_leaf, gv_arg) in enumerate(
            zip(a_prologue.group_vecs, group_vec_arg_names, strict=True)
        ):
            gv_dt_str = _cutlass_dtype_str(gv_leaf.dtype)
            gk_expr = (
                k_idx_var
                if gv_leaf.group_k == bk
                else f"({k_idx_var} * cutlass.Int32({bk})) // cutlass.Int32({gv_leaf.group_k})"
            )
            gv_v = df.new_var(f"_ta_gv{gvi}")
            pre = k_gvec_preloaded[gvi]
            if pre is not None:
                buf_var, g0_var = pre
                lines.append(f"{ind}{gv_v} = {buf_var}[{gk_expr} - {g0_var}]")
            else:
                idx_expr = (
                    f"({gk_expr}, {grow_var})"
                    if gv_leaf.group_first
                    else f"({grow_var}, {gk_expr})"
                )
                lines.append(f"{ind}{gv_v} = {gv_dt_str}({gv_arg}[{idx_expr}])")
            gvec_val_vars.append(gv_v)
    lines.extend(
        (
            f"{ind}{a_pipe_var}.consumer_wait({a_cons_state})",
            (
                f"{ind}cute.autovec_copy({sA_u32_var}[(None, {xt_var}, {a_cons_state}.index)], {rA_u32_var})"
                if is_i4_compact
                else f"{ind}cute.autovec_copy({tAsA_in}[(None, None, None, None, {a_cons_state}.index)], {tArA_raw})"
            ),
        )
    )
    if is_i4_compact:
        # Packed int4 never touches smem_a again once the 16 Uint32 words are in
        # registers; releasing early lets TMA refill the SMEM stage during unpack.
        lines.append(f"{ind}{a_pipe_var}.consumer_release({a_cons_state})")
    for s_in, sr_v in zip(side_in_vars, side_r_vars, strict=True):
        lines.append(
            f"{ind}cute.autovec_copy({s_in}[(None, None, None, None, {a_cons_state}.index)], {sr_v})"
        )
    for kv_in, kv_r in zip(kvec_in_vars, kvec_r_vars, strict=True):
        if kv_in is not None:
            lines.append(
                f"{ind}cute.autovec_copy({kv_in}[(None, None, None, None, {a_cons_state}.index)], {kv_r})"
            )

    unified_dag = (
        _try_build_unified_xform_dag(side_red, a_prologue)
        if side_red is not None
        else None
    )
    unified_includes_pro = (
        unified_dag is not None
        and a_prologue is not None
        and a_prologue.dag_root in unified_dag.output_specs
    )

    def _load_kvecs_for_group(gi_idx: int) -> list[str]:
        assert a_prologue is not None
        loaded: list[str] = []
        for ki in range(len(a_prologue.k_vecs)):
            kv_ssa = df.new_var(f"_ta_kv{ki}_g{gi_idx}")
            kv_in = kvec_in_vars[ki]
            if kv_in is not None:
                lines.append(
                    f"{ind}{kv_ssa} = {kvec_r_vars[ki]}[(None, None, None, {gi_idx})].load()"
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
                            f"({k_idx_var} * cutlass.Int32({n_groups}) + cutlass.Int32({gi_idx}),)), "
                            f"{kv_r1d})"
                        ),
                        f"{ind}{kv_ssa} = {kvec_r_vars[ki]}.load()",
                    )
                )
            loaded.append(kv_ssa)
        return loaded

    def _emit_stat_accum(term_idx: int, red_out: str, red_dt: torch.dtype) -> None:
        red_f32 = (
            red_out if red_dt is torch.float32 else f"({red_out}).to(cutlass.Float32)"
        )
        lines.append(
            f"{ind}{stat_r_vars[term_idx]}.store({stat_r_vars[term_idx]}.load() + {red_f32})"
        )

    if is_i4_compact:
        assert a_prologue is not None and a_prologue.nibble_unpack is not None
        assert a_prologue.dag is not None
        nib = a_prologue.nibble_unpack
        zp_off_var = ""
        if nib.fast_kind == "u4_bias128_bf16":
            sc_leaf_h = a_prologue.group_vecs[nib.scale_group_idx]
            zp_leaf_h = a_prologue.group_vecs[nib.zp_group_idx]
            zp_v_h = gvec_val_vars[nib.zp_group_idx]
            if sc_leaf_h.dtype is torch.bfloat16 and zp_leaf_h.dtype in (
                torch.uint8,
                torch.int8,
            ):
                # (q - 8) - (zp - 8) == q - zp is exact in bf16 for all int8/uint8
                # zero points, letting u4_bias128 reuse the faster SM100 s2f6x2
                # unpack with one bf16 subtract instead of two.
                zp_off_var = df.new_var("_ta_zpoff")
                lines.append(
                    f"{ind}{zp_off_var} = cutlass.BFloat16({zp_v_h}) - cutlass.BFloat16(8.0)"
                )
        # Unroll the ``n_groups`` contiguous 16-element K-groups (2 Uint32
        # words each) per thread (1 thread = 1 row), storing directly into
        # ``tArA[(None, None, None, gi)]``.
        for gi in range(n_groups):
            w_lo = f"{rA_u32_var}[{2 * gi}]"
            w_hi = f"{rA_u32_var}[{2 * gi + 1}]"
            u4_v = df.new_var(f"_ta_u4_g{gi}")
            if nib.fast_kind == "sym8_bf16":
                sc_leaf = a_prologue.group_vecs[nib.scale_group_idx]
                sc_v = gvec_val_vars[nib.scale_group_idx]
                lines.append(
                    f"{ind}{u4_v} = _cute_u4sym_x16_to_bf16x16({w_lo}, {w_hi}, {grp_shape_var})"
                )
                out_expr = (
                    f"({u4_v} * {sc_v})"
                    if sc_leaf.dtype is torch.bfloat16
                    else f"({u4_v}.to(cutlass.Float32) * cutlass.Float32({sc_v})).to({dtype_str})"
                )
                lines.append(f"{ind}{tArA}[(None, None, None, {gi})].store({out_expr})")
            elif nib.fast_kind == "u4_bias128_bf16":
                sc_leaf = a_prologue.group_vecs[nib.scale_group_idx]
                sc_v = gvec_val_vars[nib.scale_group_idx]
                zp_v = gvec_val_vars[nib.zp_group_idx]
                if zp_off_var and sc_leaf.dtype is torch.bfloat16:
                    lines.append(
                        f"{ind}{u4_v} = _cute_u4sym_x16_to_bf16x16({w_lo}, {w_hi}, {grp_shape_var})"
                    )
                    out_expr = f"(({u4_v} - {zp_off_var}) * {sc_v})"
                else:
                    lines.append(
                        f"{ind}{u4_v} = _cute_u4_x16_to_bf16x16_bias128({w_lo}, {w_hi}, {grp_shape_var})"
                    )
                    out_expr = (
                        f"((({u4_v}.to(cutlass.Float32) - cutlass.Float32(128.0)) "
                        f"- cutlass.Float32({zp_v})) * cutlass.Float32({sc_v})).to({dtype_str})"
                    )
                lines.append(f"{ind}{tArA}[(None, None, None, {gi})].store({out_expr})")
            else:
                nib_u8 = df.new_var(f"_ta_nibu8_g{gi}")
                lines.extend(
                    (
                        f"{ind}{u4_v} = _cute_u4_x16_to_bf16x16_bias128({w_lo}, {w_hi}, {grp_shape_var})",
                        f"{ind}{nib_u8} = ({u4_v} - cutlass.BFloat16(128.0)).to(cutlass.Int32).to(cutlass.Uint8)",
                    )
                )
                pro_inputs_i4: dict[torch.fx.Node, str] = dict(prologue_scalar_locals)
                pro_inputs_i4[nib.lo_nibble_node] = nib_u8
                for mi, mv_leaf in enumerate(a_prologue.mn_vecs):
                    pro_inputs_i4[mv_leaf.load_node] = mvec_val_vars[mi]
                for gvi, gv_leaf in enumerate(a_prologue.group_vecs):
                    pro_inputs_i4[gv_leaf.load_node] = gvec_val_vars[gvi]
                pro_inputs_i4.update(hoisted_mn_vars)
                pro_outs_i4 = emit_fx_dag(
                    a_prologue.dag,
                    pro_inputs_i4,
                    new_var=df.new_var,
                    lines=lines,
                    indent=ind,
                    prefix=f"_ta_pro_g{gi}",
                )
                pro_out_i4 = pro_outs_i4[a_prologue.dag_root]
                lines.append(
                    f"{ind}{tArA}[(None, None, None, {gi})].store(({pro_out_i4}).to({dtype_str}))"
                )
    else:
        # Unroll the ``n_groups`` contiguous 16-element K-groups per thread (1 thread = 1 row).
        for gi in range(n_groups):
            a0_ssa = df.new_var(f"_ta_a0_g{gi}")
            lines.append(f"{ind}{a0_ssa} = {tArA_raw}[(None, None, None, {gi})].load()")
            sf_ssa_by_idx: list[str] = []
            sf_by_host: dict[str, str] = {}
            if a_prologue is not None:
                for j, (sf_leaf, sr_v) in enumerate(
                    zip(a_prologue.side_2d, side_r_vars, strict=True)
                ):
                    sf_ssa = df.new_var(f"_ta_sf{j}_g{gi}")
                    lines.append(
                        f"{ind}{sf_ssa} = {sr_v}[(None, None, None, {gi})].load()"
                    )
                    sf_ssa_by_idx.append(sf_ssa)
                    sf_host = _host_tensor_arg_name(sf_leaf.load_node)
                    if sf_host is not None:
                        sf_by_host[sf_host] = sf_ssa

            if unified_dag is not None:
                assert side_red is not None
                u_inputs: dict[torch.fx.Node, str] = {}
                for term in side_red.terms:
                    for pn in term.primary_loads_in_reduce:
                        u_inputs[pn] = a0_ssa
                    for hname, snode in term.side_loads_in_reduce:
                        u_inputs[snode] = sf_by_host[hname]
                if unified_includes_pro:
                    assert a_prologue is not None
                    u_inputs.update(prologue_scalar_locals)
                    u_inputs[a_prologue.primary_2d.load_node] = a0_ssa
                    for j, sf_leaf in enumerate(a_prologue.side_2d):
                        u_inputs[sf_leaf.load_node] = sf_ssa_by_idx[j]
                    kv_ssas = _load_kvecs_for_group(gi)
                    for kv_leaf, kv_ssa in zip(a_prologue.k_vecs, kv_ssas, strict=True):
                        u_inputs[kv_leaf.load_node] = kv_ssa
                    for mi, mv_leaf in enumerate(a_prologue.mn_vecs):
                        u_inputs[mv_leaf.load_node] = mvec_val_vars[mi]
                    for gvi, gv_leaf in enumerate(a_prologue.group_vecs):
                        u_inputs[gv_leaf.load_node] = gvec_val_vars[gvi]
                    u_inputs.update(hoisted_mn_vars)
                u_outs = emit_fx_dag(
                    unified_dag,
                    u_inputs,
                    new_var=df.new_var,
                    lines=lines,
                    indent=ind,
                    prefix=f"_ta_u_g{gi}",
                )
                for t, term in enumerate(side_red.terms):
                    _emit_stat_accum(
                        t,
                        u_outs[term.elem_node],
                        unified_dag.output_specs[term.elem_node].actual_dtype,
                    )
                if unified_includes_pro:
                    assert a_prologue is not None
                    pro_out = u_outs[a_prologue.dag_root]
                    lines.append(
                        f"{ind}{tArA}[(None, None, None, {gi})].store(({pro_out}).to({dtype_str}))"
                    )
            elif side_red is not None:
                for t, term in enumerate(side_red.terms):
                    red_inputs: dict[torch.fx.Node, str] = dict.fromkeys(
                        term.primary_loads_in_reduce, a0_ssa
                    )
                    for hname, snode in term.side_loads_in_reduce:
                        red_inputs[snode] = sf_by_host[hname]
                    red_outs = emit_fx_dag(
                        term.elem_dag,
                        red_inputs,
                        new_var=df.new_var,
                        lines=lines,
                        indent=ind,
                        prefix=f"_ta_red{t}_g{gi}",
                    )
                    _emit_stat_accum(
                        t,
                        red_outs[term.elem_node],
                        term.elem_dag.output_specs[term.elem_node].actual_dtype,
                    )

            if a_prologue is not None and not unified_includes_pro:
                fast_k_i8_kind, fast_k_i8_idx = a_prologue.fast_int8_bf16_scale
                if (
                    raw_dtype is torch.int8
                    and input_dtype is torch.bfloat16
                    and (
                        a_prologue.fast_int8_identity
                        or (fast_k_i8_kind == "mn" and fast_k_i8_idx >= 0)
                        or (fast_k_i8_kind == "group" and fast_k_i8_idx >= 0)
                    )
                ):
                    # SM100 exact packed int8 -> bf16x16 conversion via s2f6x2 +
                    # bit-exact bf16 scale multiply (matching the MN-major path).
                    bf16_v = df.new_var(f"_ta_bf16_g{gi}")
                    lines.append(f"{ind}{bf16_v} = _cute_i8x16_to_bf16x16({a0_ssa})")
                    if a_prologue.fast_int8_identity:
                        fast_out = bf16_v
                    elif fast_k_i8_kind == "mn":
                        fast_out = f"({bf16_v} * {mvec_val_vars[fast_k_i8_idx]})"
                    else:
                        fast_out = f"({bf16_v} * {gvec_val_vars[fast_k_i8_idx]})"
                    lines.append(
                        f"{ind}{tArA}[(None, None, None, {gi})].store({fast_out})"
                    )
                else:
                    if raw_dtype is torch.float8_e4m3fn:
                        a0_expr = df.new_var(f"_ta_a0f32_g{gi}")
                        lines.append(
                            f"{ind}{a0_expr} = _cute_e4m3x16_to_f32x16({a0_ssa})"
                        )
                    elif raw_dtype is torch.int8 and input_dtype is torch.bfloat16:
                        a0_expr = df.new_var(f"_ta_a0bf_g{gi}")
                        lines.append(
                            f"{ind}{a0_expr} = _cute_i8x16_to_bf16x16({a0_ssa})"
                        )
                    else:
                        a0_expr = a0_ssa
                    pro_inputs: dict[torch.fx.Node, str] = dict(prologue_scalar_locals)
                    pro_inputs[a_prologue.primary_2d.load_node] = a0_expr
                    for j, sf_leaf in enumerate(a_prologue.side_2d):
                        pro_inputs[sf_leaf.load_node] = sf_ssa_by_idx[j]
                    kv_ssas = _load_kvecs_for_group(gi)
                    for kv_leaf, kv_ssa in zip(a_prologue.k_vecs, kv_ssas, strict=True):
                        pro_inputs[kv_leaf.load_node] = kv_ssa
                    for mi, mv_leaf in enumerate(a_prologue.mn_vecs):
                        pro_inputs[mv_leaf.load_node] = mvec_val_vars[mi]
                    for gvi, gv_leaf in enumerate(a_prologue.group_vecs):
                        pro_inputs[gv_leaf.load_node] = gvec_val_vars[gvi]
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

    if n_groups_w > 1:
        assert step_var
        lines.extend(
            (
                f"{ind}{t_pipe_var}.producer_acquire({t_prod_state})",
                (
                    f"{ind}cute.copy({dst_copy_var}, {tArA}, "
                    f"{tAtA_out}[(None, None, None, None, {t_prod_state}.index)])"
                ),
                f"{ind}cute.arch.fence_view_async_tmem_store()",
                *(
                    ()
                    if is_i4_compact
                    else (f"{ind}{a_pipe_var}.consumer_release({a_cons_state})",)
                ),
                f"{ind}{t_pipe_var}.producer_commit({t_prod_state})",
                f"    {a_cons_state}.advance()",
                f"    {t_prod_state}.advance()",
                f"    {step_var} = {step_var} + cutlass.Int32(1)",
            )
        )
    else:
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
                *(
                    ()
                    if is_i4_compact
                    else (f"{ind}{a_pipe_var}.consumer_release({a_cons_state})",)
                ),
                f"{ind}{a_cons_state}.advance()",
                f"{ind}{prev_t_state} = {t_prod_state}.clone()",
                f"{ind}{t_prod_state}.advance()",
                "cute.arch.fence_view_async_tmem_store()",
                f"{t_pipe_var}.producer_commit({prev_t_state})",
            )
        )

    if side_red is not None:
        assert sStats_ptr_var is not None
        assert stats_ready_mbar is not None
        assert stats_empty_mbar is not None
        assert stats_prod_state is not None
        sStats_var = df.new_var("_ta_sStats")
        st_idx = df.new_var("_ta_st_idx")
        sstats_cols = n_posts * acc_stages
        lines.append(
            f"{sStats_var} = cute.make_tensor("
            f"{sStats_ptr_var}, cute.make_layout(({cta_m}, {sstats_cols}), stride=(1, {cta_m})))"
        )
        red_scalars: list[str] = []
        for t in range(n_terms):
            rv = df.new_var(f"_ta_sum{t}")
            lines.append(
                f"{rv} = {stat_r_vars[t]}.load().reduce("
                "cute.ReductionOp.ADD, cutlass.Float32(0.0), 0)"
            )
            red_scalars.append(rv)
        lines.extend(
            (
                f"{st_idx} = {stats_prod_state}.index",
                f"cute.arch.mbarrier_wait({stats_empty_mbar} + {st_idx}, {stats_prod_state}.phase)",
            )
        )
        post_inputs: dict[torch.fx.Node, str] = dict(post_scalar_locals or {})
        for t, term in enumerate(side_red.terms):
            post_inputs[term.reduce_phi] = red_scalars[t]
        post_outs = emit_fx_dag(
            side_red.post_dag,
            post_inputs,
            new_var=df.new_var,
            lines=lines,
            indent="",
            prefix="_ta_post",
        )
        for p, pt in enumerate(side_red.post_terminals):
            col_expr = (
                f"{st_idx}"
                if n_posts == 1
                else f"{st_idx} * cutlass.Int32({n_posts}) + cutlass.Int32({p})"
            )
            lines.append(
                f"{sStats_var}[({xf_tidx}, {col_expr})] = cutlass.Float32({post_outs[pt]})"
            )
        lines.extend(
            (
                "cute.arch.sync_warp()",
                f"if {lane_var} == cutlass.Int32(0):",
                f"    cute.arch.mbarrier_arrive({stats_ready_mbar} + {st_idx})",
                f"{stats_prod_state}.advance()",
            )
        )

    return ast.parse("\n".join(lines)).body
