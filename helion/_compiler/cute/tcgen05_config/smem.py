"""Shared-memory pricing of tcgen05 schedules.

Module functions over the ``CuteTcgen05Config`` state object that decide
whether a tile / ring configuration fits the per-CTA budget: the AB-stage
limits of the one-CTA, paired and region pipelines, the default-layout byte
model, and the epilogue subtile and aux-prefetch depth.  The two pipeline
byte models are reached through the one pricer in
``helion/_compiler/cute/pipeline_smem.py`` (``SmemArena`` /
``max_pipeline_ab_stages``).  The per-CTA budget readers themselves
(``per_cta_smem_*``) stay on the facade class so tests can patch them there.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

import torch

from .. import target_facts
from ..dense_aligned_n import TILE_N_KEY
from ..epilogue_fanout import FANOUT_CONFIG_KEY
from ..epilogue_fanout import schedule_supported as fanout_schedule_supported
from ..grouped_ab_k import physical_grouped_ab_k
from ..pipeline_smem import TCGEN05_CTA_GROUP_CONFIG_KEY
from ..pipeline_smem import max_pipeline_ab_stages
from ..pipeline_smem import one_cta_pipeline_smem_bytes
from ..pipeline_smem import one_cta_pipeline_tile_modeled
from ..pipeline_smem import paired_pipeline_max_ab_stages
from ..pipeline_smem import paired_pipeline_tile_modeled
from ..pipeline_smem import pipeline_smem_bytes
from ..pipeline_smem import prologue_coop_n_for_shape
from ..pipeline_smem import prologue_mbar_smem_bytes
from ..pipeline_smem import prologue_stage_and_align_smem_bytes
from ..pipeline_smem import side_k_extra_smem_bytes
from ..pipeline_smem import tcgen05_priced_epilogue_tile
from ..split_k_workspace_config import WORKSPACE_KEY
from ..strategies import TCGEN05_LAYOUT_OVERRIDES_KEYS
from ..strategies import TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY
from ..strategies import TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY
from ..strategies import TCGEN05_STRATEGY_CONFIG_KEY
from ..strategies import TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY
from ..strategies import TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY
from ..strategies import TCGEN05_WARP_SPEC_STORE_WARPS_KEY
from ..strategies import Tcgen05LayoutStrategy
from ..strategies import Tcgen05PersistenceModel
from ..strategies import Tcgen05Strategy
from ..strategies import layout_overrides_from_config
from ..strategies import tcgen05_epilogue_subtile_m
from ..strategies import tcgen05_explicit_epilogue_tile_supported
from ..tcgen05.knobs import acc_stages_knob
from ..tcgen05.knobs import aux_load_mode_knob
from ..tcgen05.knobs import aux_stages_knob
from ..tcgen05.knobs import epi_subtile_n_knob
from ..tcgen05.knobs import epi_warp_groups_knob
from ..tcgen05.knobs import epi_warps_knob
from ..tcgen05.knobs import epilogue_layout_knob
from ..tcgen05.knobs import non_bool_int_knob
from ..tcgen05.knobs import positive_int_knob
from ..tcgen05.knobs import producer_ring_epi_subtile_n
from ..tcgen05_constants import TCGEN05_A_SOURCE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_A_SOURCE_TMEM
from ..tcgen05_constants import TCGEN05_AB_STAGES_THREE_RESERVED_SMEM_BYTES
from ..tcgen05_constants import TCGEN05_AUX_FRAGMENT_HOIST_MAX_BYTES_PER_THREAD
from ..tcgen05_constants import TCGEN05_AUX_LOAD_MODE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_AUX_LOAD_MODE_EPI_TMA
from ..tcgen05_constants import TCGEN05_AUX_LOAD_MODE_SIMT
from ..tcgen05_constants import TCGEN05_AUX_LOAD_MODE_TMA
from ..tcgen05_constants import TCGEN05_AUX_LOAD_MODES_STAGED
from ..tcgen05_constants import TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT
from ..tcgen05_constants import TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
from ..tcgen05_constants import TCGEN05_AUX_PREFETCH_MAX_SUBTILES
from ..tcgen05_constants import TCGEN05_AUX_STAGE_COUNT_DEFAULT
from ..tcgen05_constants import TCGEN05_C_STORE_MODE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_C_STORE_MODE_NORMAL
from ..tcgen05_constants import TCGEN05_CLC_SCHEDULER_SMEM_BYTES
from ..tcgen05_constants import TCGEN05_COL_REDUCTION_TWO_CTA_SYNC_BYTES
from ..tcgen05_constants import TCGEN05_EPILOGUE_LAYOUT_NORMAL
from ..tcgen05_constants import TCGEN05_GROUPED_A_PRODUCER_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_A_PRODUCER_CPASYNC
from ..tcgen05_constants import TCGEN05_GROUPED_A_PRODUCER_LDST
from ..tcgen05_constants import TCGEN05_GROUPED_D_SHIFT_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_DYNAMIC_MODES
from ..tcgen05_constants import TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_MODE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_WORKLIST_MAX_AB_STAGES
from ..tcgen05_constants import TCGEN05_GROUPED_WORKLIST_NM_BESIDE_MAX_AB_STAGES
from ..tcgen05_constants import TCGEN05_MERGE_ROOTS_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_ONE_CTA_MAX_BLOCK_M
from ..tcgen05_constants import TCGEN05_ONE_CTA_MIN_BLOCK_M
from ..tcgen05_constants import TCGEN05_ONE_CTA_ODD_ROW_BULK_BLOCK_NS
from ..tcgen05_constants import TCGEN05_PLAIN_NARROW_SUBTILE_BLOCK_NS
from ..tcgen05_constants import TCGEN05_PLAIN_NARROW_SUBTILE_N
from ..tcgen05_constants import TCGEN05_REGION_PID_TYPE_CLC
from ..tcgen05_constants import TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_SMEM_ALLOWANCE_SCHED_STAGES
from ..tcgen05_constants import TCGEN05_SMEM_ROW_STAGE_CHUNK_BYTES
from ..tcgen05_constants import TCGEN05_SMEM_SCHED_MAILBOX_STAGE_BYTES
from ..tcgen05_constants import TCGEN05_SMEM_SMALL_ALLOCATION_ALLOWANCE_BYTES
from ..tcgen05_constants import TCGEN05_SPLIT_K_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_SPLIT_K_EXCHANGE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_SPLIT_K_EXCHANGE_OUTPUT
from ..tcgen05_constants import TCGEN05_SWAP_AB_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_M
from ..tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_N
from ..tcgen05_constants import TCGEN05_TWO_CTA_SEED_PID_TYPE
from ..tcgen05_constants import resolve_tcgen05_grouped_worklist_mma_profile
from ..tcgen05_constants import tcgen05_ab_smem_bytes_per_cta
from ..tcgen05_constants import tcgen05_aux_ring_smem_bytes_per_cta
from ..tcgen05_constants import tcgen05_aux_subtile_fragment_bytes_per_thread
from ..tcgen05_constants import tcgen05_c_smem_bytes_per_cta
from ..tcgen05_constants import tcgen05_cluster_split_k
from ..tcgen05_constants import tcgen05_cluster_split_k_exchange_smem_bytes
from ..tcgen05_constants import tcgen05_cluster_split_k_one_cta
from ..tcgen05_constants import tcgen05_col_reduction_exchange_bytes
from ..tcgen05_constants import tcgen05_default_epilogue_tile_size
from ..tcgen05_constants import tcgen05_fallback_cluster_shape
from ..tcgen05_constants import tcgen05_fixed_smem_overhead_bytes
from ..tcgen05_constants import tcgen05_grouped_worklist_smem_bytes
from ..tcgen05_constants import tcgen05_m_pair_keeps_wide_epilogue_subtile
from ..tcgen05_constants import tcgen05_one_cta_cluster_split_k_config_thread_owned
from ..tcgen05_constants import tcgen05_one_cta_cluster_split_k_subtile
from ..tcgen05_constants import tcgen05_partial_output_row_stage_smem_bytes
from ..tcgen05_constants import tcgen05_plain_narrow_subtile_covers_n
from ..tcgen05_constants import tcgen05_round_up_smem_bytes
from ..tcgen05_constants import tcgen05_rowvec_stage_smem_bytes
from ..tcgen05_constants import tcgen05_staged_store_fits
from . import facts
from . import repair
from . import seeds
from . import surface
from .knobs import _stored_block_n

if TYPE_CHECKING:
    from ..pipeline_smem import Tcgen05PipelineSmemFacts


from .knobs import TCGEN05_GROUPED_DYNAMIC_RESERVED_SMEM_BYTES
from .knobs import TCGEN05_GROUPED_DYNAMIC_STAGE_TUPLES
from .knobs import TCGEN05_GROUPED_WORKLIST_NM_BESIDE_MISMATCH
from .knobs import TCGEN05_GROUPED_WORKLIST_NM_FOOTPRINT_MISMATCH
from .knobs import TCGEN05_GROUPED_WORKLIST_NM_INDEX_REACH_MISMATCH
from .knobs import TCGEN05_GROUPED_WORKLIST_NM_MASKED_STORE_MISMATCH
from .knobs import TCGEN05_GROUPED_WORKLIST_NM_SHAPE_MISMATCH
from .knobs import TCGEN05_GROUPED_WORKLIST_NM_STATIC_SHAPES_MISMATCH
from .knobs import Tcgen05AbStagesThreeSearchConstraints

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ..tcgen05_constants import Tcgen05RowvecAuxFacts
    from ..tcgen05_constants import Tcgen05RowvecAuxRow
    from . import CuteTcgen05Config


def stacked_ab_bm(state: CuteTcgen05Config, bm: int) -> int:
    """The staged A-tile M of a tile M ``bm``: swapped dual-B stages two
    independent A tiles (``W_g`` and ``W_u``) alongside one shared B tile
    (``X^T``), doubling A SMEM per stage."""
    if state.dual_b_count > 1 and state.swap_ab:
        return bm * state.dual_b_count
    return bm


def stacked_bn(state: CuteTcgen05Config, bn: int) -> int:
    """The MMA N of a tile N ``bn``: a members loop or dual-B stacked-B pair
    stacks its B tiles into one MMA, so its B stage and accumulator are that
    many tiles wide. Swapped dual-B stacks its two A tiles instead, leaving N
    at ``bn``."""
    if state.dual_b_count > 1:
        return bn if state.swap_ab else bn * state.dual_b_count
    return bn * (1 if state.member_major else state.member_count)


def _one_cta_pipeline_stage_limit(
    state: CuteTcgen05Config, config: dict[str, object]
) -> int | None:
    parameters = seeds._one_cta_pipeline_parameters(state, config)
    if parameters is None:
        return None
    facts = state.one_cta_pipeline_facts
    assert facts is not None
    bm, bn, bk, c_stages, acc_stages = parameters
    is_one_cta_cluster = tcgen05_cluster_split_k_one_cta(config)
    cluster_splits = tcgen05_cluster_split_k(config) if is_one_cta_cluster else 1
    thread_owned = (
        is_one_cta_cluster
        and tcgen05_one_cta_cluster_split_k_config_thread_owned(
            config, bm=bm, bn=bn, splits=cluster_splits
        )
    )
    cluster_subtile = (
        tcgen05_one_cta_cluster_split_k_subtile(bm=bm, bn=bn, splits=cluster_splits)
        if is_one_cta_cluster and not thread_owned
        else None
    )
    return max_pipeline_ab_stages(
        facts.allocations,
        bm=bm,
        bn=bn,
        bk=bk,
        # The thread-owned direct-store exchange allocates no C staging ring.
        c_stages=0 if thread_owned else c_stages,
        acc_stages=acc_stages,
        cluster_m=1,
        # the one-CTA K-split cluster's narrower C subtile
        epi_subtile_n=None if cluster_subtile is None else cluster_subtile[1],
        # the one-CTA K-split cluster's receive buffer
        # (``tcgen05_cluster_split_k_one_cta``)
        exchange_bytes=(
            tcgen05_cluster_split_k_exchange_smem_bytes(
                bm=bm,
                bn=bn,
                splits=cluster_splits,
                one_cta=True,
            )
            if is_one_cta_cluster
            else 0
        ),
        epilogue_layout=epilogue_layout_knob(config),
        a_source_tmem=(
            config.get(TCGEN05_A_SOURCE_CONFIG_KEY) == TCGEN05_A_SOURCE_TMEM
        ),
    )


def split_k_exchange_itemsize(
    state: CuteTcgen05Config, config: Mapping[str, object]
) -> int:
    """Bytes per partial a K-split cluster's receive buffer holds: 2 under
    ``tcgen05_split_k_exchange="output"`` where the repair keeps it
    (``surface.split_k_exchange_admitted``, read here so that a stage count
    judged before the repair never counts on the smaller buffer), else 4."""
    return (
        2
        if config.get(TCGEN05_SPLIT_K_EXCHANGE_CONFIG_KEY)
        == TCGEN05_SPLIT_K_EXCHANGE_OUTPUT
        and surface.split_k_exchange_admitted(state)
        else 4
    )


def _paired_pipeline_stage_limit(
    state: CuteTcgen05Config, config: dict[str, object]
) -> int | None:
    parameters = seeds._paired_pipeline_parameters(state, config)
    if parameters is None:
        return None
    facts = state.pipeline_smem_facts
    assert facts is not None
    bm, bn, bk, c_stages, acc_stages = parameters
    return max_pipeline_ab_stages(
        facts,
        max_stages=paired_pipeline_max_ab_stages(facts),
        bm=bm,
        bn=bn,
        bk=bk,
        c_stages=c_stages,
        acc_stages=acc_stages,
        epi_warp_groups=epi_warp_groups_knob(config),
        epi_subtile_n=seeds._paired_pipeline_store_subtile_n(
            state, config, bm=bm, bn=bn, bk=bk
        ),
        aux_load_placement=cast(
            "str",
            config.get(TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY, "post_acc_wait"),
        ),
        store_mode=cast("str", config.get("tcgen05_c_store_mode", "normal")),
        epi_warps=cast("int", config.get("tcgen05_num_epi_warps", 4)),
        aux_load_mode=aux_load_mode_knob(config),
        aux_stages=aux_stages_knob(config),
        exchange_bytes=(
            tcgen05_cluster_split_k_exchange_smem_bytes(
                bm=bm,
                bn=bn,
                itemsize=split_k_exchange_itemsize(state, config),
                splits=tcgen05_cluster_split_k(config),
                one_cta=tcgen05_cluster_split_k_one_cta(config),
            )
            if tcgen05_cluster_split_k(config) > 1
            else 0
        ),
        epilogue_layout=epilogue_layout_knob(config),
        cluster_n=cast("int", config.get("tcgen05_cluster_n", 1)),
        a_source_tmem=(
            config.get(TCGEN05_A_SOURCE_CONFIG_KEY) == TCGEN05_A_SOURCE_TMEM
        ),
    )


def _flat_region_ab_stage_cap(state: CuteTcgen05Config) -> int:
    """Deepest AB ring a flat GEMM launch of a chain may search.

    The dtype's hardware-validated cap (``_get_dtype_ab_stages_hard_cap``,
    the depth the standalone single-GEMM surface searches); each launch's
    tile is then clamped to its own one-CTA SMEM fit
    (``_flat_region_ab_stage_limits``).
    """
    return min(
        _get_dtype_ab_stages_hard_cap(pipeline_facts.input_dtype_bytes)
        for pipeline_facts in state.materialized_pipeline_facts
        if pipeline_facts is not None
    )


def _flat_region_ab_stage_limits(
    state: CuteTcgen05Config, config: dict[str, object]
) -> list[int] | None:
    """Deepest AB ring each GEMM launch of a chain admits as a flat launch.

    A flat (``inherit``) launch runs the one-CTA role-local pipeline on
    its region's tile.  Its ring is bounded exactly as the standalone
    single-GEMM surface bounds the same tile (``max_ab_stages_that_fit``:
    the AB ring within the per-CTA capacity less the
    ``TCGEN05_AB_STAGES_THREE_RESERVED_SMEM_BYTES`` reservation, capped at
    the dtype's validated depth) and, where the complete one-CTA model
    applies (``one_cta_pipeline_tile_modeled``), tightened to the fit of
    the whole A and B tile beside the launch's DEFAULT epilogue subtile
    ring (``tcgen05_region_c_stages`` entry or the kernel's
    ``tcgen05_c_stages``, as ``_stage_config`` applies them) and the
    barriers, priced against the region's complete single-output
    allocation proof (``materialized_pipeline_facts``).  Rings the
    standalone surface refuses are never admitted here: at bm=128/bk=128
    the deeper 16-bit rings it refuses were measured to change the GEMM's
    rounding.  ``None`` where the chain has no such proof or the config's
    block sizes do not name every launch's tile.
    """
    if surface.region_pid_type_choices(state) is None:
        return None
    blocks = config.get("block_sizes")
    if not isinstance(blocks, list):
        return None
    acc_stages = config.get("tcgen05_acc_stages", 2)
    c_stages = config.get("tcgen05_c_stages", 2)
    if type(acc_stages) is not int or type(c_stages) is not int:
        return None
    c_counts = config.get("tcgen05_region_c_stages")
    cap = _flat_region_ab_stage_cap(state)
    limits = []
    for region, (axes, pipeline_facts) in enumerate(
        zip(
            state.materialized_matmul_block_ids,
            state.materialized_pipeline_facts,
            strict=True,
        )
    ):
        assert pipeline_facts is not None
        indices = [facts._config_block_index(state, axis) for axis in axes]
        if any(index is None or index >= len(blocks) for index in indices):
            return None
        bm, bn, bk = (blocks[cast("int", index)] for index in indices)
        if not all(type(value) is int and value > 0 for value in (bm, bn, bk)):
            return None
        if bm > TCGEN05_TWO_CTA_BLOCK_M:
            # Flat one-CTA launches never run M-paired 512-row tiles; record 0
            # so a persistent 512-row sibling still prices its own two-CTA
            # budget while a flat 512-row launch is refused via ``all(limits)``.
            limits.append(0)
            continue
        c_count = c_stages
        if isinstance(c_counts, list) and region < len(c_counts):
            entry = c_counts[region]
            if type(entry) is not int:
                return None
            c_count = entry or c_stages
        ab_one = tcgen05_ab_smem_bytes_per_cta(
            bm=bm,
            bn=bn,
            bk=bk,
            dtype_bytes=pipeline_facts.input_dtype_bytes,
            ab_stages=1,
            cluster_m=1,
        )
        budget = (
            pipeline_facts.capacity_bytes - TCGEN05_AB_STAGES_THREE_RESERVED_SMEM_BYTES
        )
        limit = min(cap, max(budget, 0) // ab_one) if ab_one > 0 else 0
        if limit > 0 and one_cta_pipeline_tile_modeled(
            bm=bm, bn=bn, bk=bk, c_stages=c_count, acc_stages=acc_stages
        ):
            # The launch's epilogue rings (``region_launch_config``: the
            # staged aux rings of ``epi_tma``, the C stages of every
            # epilogue warp group, the configured subtile) share the
            # arena with the AB ring.
            launch = facts.region_launch_config(state, config, region)
            limit = max_pipeline_ab_stages(
                pipeline_facts,
                bm=bm,
                bn=bn,
                bk=bk,
                c_stages=c_count,
                acc_stages=acc_stages,
                cluster_m=1,
                max_stages=limit,
                aux_load_mode=aux_load_mode_knob(launch),
                aux_stages=aux_stages_knob(launch),
                epi_warp_groups=epi_warp_groups_knob(launch),
                epi_subtile_n=epi_subtile_n_knob(launch),
                epilogue_layout=epilogue_layout_knob(launch),
            )
        limits.append(limit)
    return limits


def region_m_pair_root_eligible(state: CuteTcgen05Config, region: int) -> bool:
    """Whether materialized GEMM launch ``region`` satisfies the per-root and
    kernel-wide preconditions for M-paired 512x256 two-CTA tiles
    (``cute_mma``'s ``tcgen05_m_subtile_count == 2``): plain 16-bit unbatched
    root (no leading passthrough axis, distinguishing rank-2 matrices from
    rank-3 size-1 batches), TMA-legal output, whole 512-row M tiles, and no
    auxiliary epilogue anywhere in the host function (codegen's M-paired gate
    reads the kernel-wide ``aux_kernel_detected`` flag)."""
    if state.aux_kernel_detected:
        return False
    if any(
        pf is None or pf.has_auxiliary_loads or pf.rows or pf.exact_aux_itemsizes
        for pf in state.materialized_pipeline_facts
    ):
        return False
    if (
        region >= len(state.materialized_matmul_shapes)
        or region >= len(state.materialized_pipeline_facts)
        or region >= len(state.materialized_output_tma_legal)
        or region >= len(state.materialized_matmul_has_leading_passthrough)
    ):
        return False
    pipeline_facts = state.materialized_pipeline_facts[region]
    return (
        pipeline_facts is not None
        and pipeline_facts.input_dtype_bytes == 2
        and not state.materialized_matmul_has_leading_passthrough[region]
        and state.materialized_output_tma_legal[region]
        and state.materialized_matmul_shapes[region][0] % (2 * TCGEN05_TWO_CTA_BLOCK_M)
        == 0
    )


def region_m_pair_eligible(
    state: CuteTcgen05Config,
    config: Mapping[str, object],
    region: int,
    *,
    bm: int,
    bn: int,
    stored_bn: int,
    has_fanout: bool,
) -> bool:
    """Whether materialized GEMM launch ``region`` may run the M-paired
    512x256 two-CTA tile: ``region_m_pair_root_eligible`` on ``region`` (and
    every root on a merged launch), canonical 512x256 power-of-two tile,
    persistent region schedule, and no output fanout."""
    if (
        bm != 2 * TCGEN05_TWO_CTA_BLOCK_M
        or bn != TCGEN05_TWO_CTA_BLOCK_N
        or stored_bn != bn
        or not state.region_pid_type_search_enabled
        or has_fanout
        or not region_m_pair_root_eligible(state, region)
    ):
        return False
    if config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True:
        return all(
            region_m_pair_root_eligible(state, idx)
            for idx in range(len(state.materialized_matmul_shapes))
        )
    return True


def _materialized_paired_stage_limits(
    state: CuteTcgen05Config, config: dict[str, object]
) -> list[int] | None:
    """Deepest AB ring per materialized GEMM launch, or ``None``.

    The persistent GEMM launches of a fission plan or ordered chain (barrier
    phases, independent GEMM roots) run the persistent CtaGroup.TWO
    schedule (``tcgen05_cta_group="two"``, ``tcgen05_cluster_m=2``,
    ``tcgen05_cluster_n in (1, 2)``; its tiles
    dealt statically, or by the hardware tile scheduler under
    ``persistent_clc``) on
    128/256/512-row tiles, whole for a fission plan's launches and partial at
    the M / N edges for an ordered chain's (below); ``tcgen05_cluster_n=2``
    (the 2x2 multicast cluster) is admitted on unmerged, fanout-free,
    unbatched plain-epilogue persistent regions with whole M tiles and whole
    N-cluster pairs (``n % (2 * bn) == 0``).  Each such region's
    budget is its complete
    single-output allocation proof (``materialized_pipeline_facts``),
    or, for a region whose two outputs the shared fanout merges, the
    typed pair proof (``materialized_pair_budget_facts``).  A chain's
    GEMM launch left flat (``inherit``) keeps the flat one-CTA pipeline
    and its validated ring depth.  At least one launch is persistent;
    anything less declines the whole recipe.
    """
    if not state.materialized_matmul_block_ids:
        return None
    pid_types = surface._region_pid_types(state, config)
    cluster_n = config.get("tcgen05_cluster_n", 1)
    if (
        config.get(TCGEN05_CTA_GROUP_CONFIG_KEY) != "two"
        or config.get("tcgen05_cluster_m", 1) != 2
        or cluster_n not in (1, 2)
        or (
            cluster_n == 2
            and (
                config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True
                or config.get(FANOUT_CONFIG_KEY, "off") != "off"
            )
        )
        or not all(
            pid_type
            in (
                "flat",
                "persistent_blocked",
                "persistent_interleaved",
                TCGEN05_REGION_PID_TYPE_CLC,
            )
            for pid_type in pid_types
        )
        or all(pid_type == "flat" for pid_type in pid_types)
        or not facts._region_two_cta_schedule_supported(state, config)
    ):
        return None
    # A chain's launches left flat keep the one-CTA pipeline at the depth
    # their tile fits; a fission plan has no flat launch to price.
    flat_limits: list[int] | None = None
    if "flat" in pid_types:
        flat_limits = _flat_region_ab_stage_limits(state, config)
        if flat_limits is None:
            return None
    fanout = config.get(FANOUT_CONFIG_KEY, "off")
    if fanout == "shared":
        if not (
            state.epilogue_fanout_plans
            and fanout_schedule_supported(config, allow_extra_schedules=True)
            and repair.epilogue_fanout_config_supported(state, config)
        ):
            return None
    elif fanout != "off":
        return None
    blocks = config.get("block_sizes")
    if not isinstance(blocks, list):
        return None
    c_counts = config.get(
        "tcgen05_region_c_stages", [0] * len(state.materialized_matmul_block_ids)
    )
    assert isinstance(c_counts, list)
    limits = []
    for region, (axes, shape, pipeline_facts, pair_facts) in enumerate(
        zip(
            state.materialized_matmul_block_ids,
            state.materialized_matmul_shapes,
            state.materialized_pipeline_facts,
            state.materialized_pair_budget_facts,
            strict=True,
        )
    ):
        if pid_types[region] == "flat":
            assert flat_limits is not None
            limits.append(flat_limits[region])
            continue
        indices = [facts._config_block_index(state, axis) for axis in axes]
        if any(index is None or index >= len(blocks) for index in indices):
            return None
        bm, bn, bk = (blocks[cast("int", index)] for index in indices)
        if (
            bm not in (128, 256, 2 * TCGEN05_TWO_CTA_BLOCK_M)
            or bn not in (64, 128, 256)
            or bk not in (64, 128, 256)
            or shape[2] % bk
        ):
            return None
        # An aligned physical width (``tcgen05_tile_n``) stores its own N
        # tiles behind the power-of-two carrier ``bn``.
        stored_bn = _stored_block_n(config, bn)
        # The last M / N tile of an ordered chain's launch may be partial: its
        # TMA loads zero-fill, its epilogue stores through the output-edge
        # TMA store where the arena holds it (``region_output_edge_store_fits``)
        # and through predicated copies otherwise, and a bias row's stage
        # reads only the row's own extent.  A fission plan's launches, a
        # batched launch and a launch with exact-shape auxiliary operands or
        # a CTA-pair output fanout (below) run whole tiles only.
        merged_edge = config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True and any(
            rm % bm or rn % stored_bn
            for rm, rn, _rk in state.materialized_matmul_shapes
        )
        edge = bool(shape[0] % bm or shape[1] % stored_bn or merged_edge)
        batches = state.materialized_matmul_batches
        if edge and (
            not state.region_pid_type_search_enabled
            or (region < len(batches) and batches[region] != 1)
        ):
            return None
        c_count = c_counts[region] or config.get("tcgen05_c_stages", 2)
        if c_count not in (2, 4):
            return None
        pairs = [
            pair for pair in state.epilogue_fanout_plans if pair.block_ids == axes[:2]
        ]
        if pairs and fanout == "shared":
            if (
                len(pairs) != 1
                or pairs[0].max_output_itemsize != 2
                or c_count != 2
                or pair_facts is None
            ):
                return None
            pipeline_facts = pair_facts
        elif pipeline_facts is None:
            return None
        assert pipeline_facts is not None
        if edge and (pairs or pipeline_facts.exact_aux_itemsizes):
            return None
        if cluster_n == 2 and (
            edge
            or stored_bn != bn
            or shape[1] % (2 * bn) != 0
            or (region < len(batches) and batches[region] != 1)
            or (
                region < len(state.materialized_matmul_has_leading_passthrough)
                and state.materialized_matmul_has_leading_passthrough[region]
            )
            or (
                region < len(state.materialized_output_tma_legal)
                and not state.materialized_output_tma_legal[region]
            )
            or pipeline_facts.has_auxiliary_loads
            or bool(pipeline_facts.rows)
            or bool(pipeline_facts.exact_aux_itemsizes)
        ):
            return None
        if bm == 2 * TCGEN05_TWO_CTA_BLOCK_M and not region_m_pair_eligible(
            state,
            config,
            region,
            bm=bm,
            bn=bn,
            stored_bn=stored_bn,
            has_fanout=bool(pairs),
        ):
            return None
        if stored_bn != bn:
            # The launch's aligned-N plan prices its exact allocations
            # (``dense_aligned_n_plan``): the carrier's arena would over-count
            # the B ring.
            plan = facts._dense_aligned_n_plan(
                state, facts.region_launch_config(state, config, region), region=region
            )
            if plan is None or pairs:
                return None
            limits.append(plan.max_ab_stages)
            continue
        # The launch's epilogue rings (``region_launch_config``: the
        # staged aux rings of ``epi_tma`` on a launch with an exact-shape
        # auxiliary operand, the C stages of every epilogue warp group,
        # the configured subtile) share the arena with the AB ring.
        launch = facts.region_launch_config(state, config, region)
        # Equal-size full output rings have 1024B-multiple sizes, so the
        # second ring adds no alignment gap beyond the existing reservation.
        base = _region_arena_bytes(
            pipeline_facts, launch, bm=bm, bn=bn, bk=bk, ab_stages=1, c_stages=c_count
        )
        ab_one = tcgen05_ab_smem_bytes_per_cta(
            bm=bm,
            bn=bn,
            bk=bk,
            dtype_bytes=pipeline_facts.input_dtype_bytes,
            ab_stages=1,
            cluster_m=2,
        )
        ring = base - ab_one - (2 * 1024 + 16 + 32)
        extra = ring if pairs else 0
        limits.append(
            max(
                (
                    count
                    for count in range(1, 17)
                    if _region_arena_bytes(
                        pipeline_facts,
                        launch,
                        bm=bm,
                        bn=bn,
                        bk=bk,
                        ab_stages=count,
                        c_stages=c_count,
                    )
                    + extra
                    <= pipeline_facts.capacity_bytes
                ),
                default=0,
            )
        )
    return limits if limits and all(limits) else None


def _materialized_one_cta_stage_limits(
    state: CuteTcgen05Config, config: dict[str, object]
) -> list[int] | None:
    """Deepest AB ring per GEMM launch of an ordered chain on the one-CTA
    region schedule, or ``None``.

    Beside the two-CTA schedule (``_materialized_paired_stage_limits``),
    the persistent GEMM launches of an ordered chain (barrier phases,
    independent GEMM roots) may run the static persistent one-CTA pipeline:
    ``tcgen05_cta_group`` left ``auto`` and no cluster, each persistent
    launch on its region's tile.  It is the pipeline of the narrow tiles no
    CTA pair runs (the paired tiles are 64 to 256 wide): a skinny M computed
    transposed puts its 16 rows on the MMA's N side, a 128 x 16 tile.  A
    persistent launch runs whole tiles of the one-CTA allocation model
    (``one_cta_pipeline_tile_modeled``, at the projected two accumulator
    stages) -- or, on a merged launch, a partial last N tile over plain
    16-bit unbatched roots or an aligned physical width priced through
    ``facts.merged_aligned_n_plans`` -- and no shared output fanout.  Its
    arena is a flat launch's, so
    every launch's ring, persistent or flat, is bounded as the chain's flat
    launches are (``_flat_region_ab_stage_limits``), a persistent one's at
    the two accumulator stages its projection runs.  At least one launch is
    persistent, and every launch's arena leaves room for one AB stage, as
    the two-CTA schedule's proof requires as well; anything less declines.
    """
    if not (
        state.materialized_matmul_block_ids and state.region_pid_type_search_enabled
    ):
        return None
    pid_types = surface._region_pid_types(state, config)
    if (
        config.get("pid_type") != "flat"
        or config.get(TCGEN05_CTA_GROUP_CONFIG_KEY, "auto") == "two"
        or config.get("tcgen05_cluster_m", 1) != 1
        or config.get("tcgen05_cluster_n", 1) != 1
        or config.get(FANOUT_CONFIG_KEY, "off") != "off"
        or not all(
            pid_type in ("flat", "persistent_blocked", "persistent_interleaved")
            for pid_type in pid_types
        )
        or all(pid_type == "flat" for pid_type in pid_types)
    ):
        return None
    if config.get(TILE_N_KEY):
        # An aligned physical width (``tcgen05_tile_n``) on a merged one-CTA
        # launch prices its physical B ring through each root's own
        # ``one_cta_aligned_n_plan``.
        if config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is not True or any(
            pid_type == "flat" for pid_type in pid_types
        ):
            return None
        plans = facts.merged_aligned_n_plans(state, config)
        return None if plans is None else [plan.max_ab_stages for plan in plans]
    flat_limits = _flat_region_ab_stage_limits(state, config)
    persistent_limits = _flat_region_ab_stage_limits(
        state, {**config, "tcgen05_acc_stages": 2}
    )
    blocks = config.get("block_sizes")
    if flat_limits is None or persistent_limits is None or not isinstance(blocks, list):
        return None
    c_counts = config.get("tcgen05_region_c_stages")
    limits = []
    for region, (axes, shape) in enumerate(
        zip(
            state.materialized_matmul_block_ids,
            state.materialized_matmul_shapes,
            strict=True,
        )
    ):
        if pid_types[region] == "flat":
            limits.append(flat_limits[region])
            continue
        indices = [facts._config_block_index(state, axis) for axis in axes]
        if any(index is None or index >= len(blocks) for index in indices):
            return None
        bm, bn, bk = (blocks[cast("int", index)] for index in indices)
        c_count = config.get("tcgen05_c_stages", 2)
        if isinstance(c_counts, list) and region < len(c_counts) and c_counts[region]:
            c_count = c_counts[region]
        # A merged one-CTA launch may run partial last N tiles over plain
        # 16-bit unbatched roots whose M and K are whole (``cute_mma``'s
        # ``tcgen05_n_edge_only``): bf16 64x4096 into N = (8192, 8) on
        # 64x64x64 at 12 AB stages runs 12.57 us merged vs 16.27 on 256x144
        # pairs (GB300).
        merged_n_edge = (
            config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True
            and all(pid_type != "flat" for pid_type in pid_types)
            and type(bn) is int
            and bn > 0
            and any(rn % bn != 0 for _rm, rn, _rk in state.materialized_matmul_shapes)
        )
        merged_m_edge = (
            config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True
            and all(pid_type != "flat" for pid_type in pid_types)
            and type(bm) is int
            and bm > 0
            and any(rm % bm != 0 for rm, _rn, _rk in state.materialized_matmul_shapes)
        )
        plain_16bit_unbatched = (
            len(state.materialized_pipeline_facts)
            == len(state.materialized_matmul_shapes)
            and all(
                pf is not None
                and pf.input_dtype_bytes == 2
                and not pf.has_auxiliary_loads
                for pf in state.materialized_pipeline_facts
            )
            and all(
                batch == 1
                for batch in (
                    state.materialized_matmul_batches
                    or (1,) * len(state.materialized_matmul_shapes)
                )
            )
        )
        n_edge_allowed = merged_n_edge and plain_16bit_unbatched
        m_edge_allowed = (
            merged_m_edge
            and plain_16bit_unbatched
            and not state.region_is_k_parts(region)
            and all(
                pf is not None and pf.output_column_major
                for pf in state.materialized_pipeline_facts
            )
        )
        if (
            not all(type(value) is int and value > 0 for value in (bm, bn, bk))
            or type(c_count) is not int
            or (shape[0] % bm and not m_edge_allowed)
            or (shape[1] % bn and not n_edge_allowed)
            or shape[2] % bk
            or not one_cta_pipeline_tile_modeled(
                bm=bm, bn=bn, bk=bk, c_stages=c_count, acc_stages=2
            )
            or persistent_limits[region] <= 0
        ):
            return None
        limits.append(persistent_limits[region])
    return limits if all(limits) else None


def ab_stages_three_fits(
    state: CuteTcgen05Config,
    *,
    bm: int,
    bn: int,
    bk: int,
    cluster_m: int,
    ab_stages: int = 3,
) -> bool:
    if state.dual_b_count > 1 and state.swap_ab:
        return (
            1
            <= ab_stages
            <= max_ab_stages_that_fit(state, bm=bm, bn=bn, bk=bk, cluster_m=cluster_m)
        )
    return _ab_stages_fit_constraints(
        constraints=state.ab_stages_three_search_constraints,
        bm=stacked_ab_bm(state, bm),
        bn=stacked_bn(state, bn),
        bk=bk,
        cluster_m=cluster_m,
        ab_stages=ab_stages,
    )


def _ab_stages_fit_constraints(
    *,
    constraints: Tcgen05AbStagesThreeSearchConstraints | None,
    bm: int,
    bn: int,
    bk: int,
    cluster_m: int,
    ab_stages: int,
) -> bool:
    if constraints is None:
        return False
    if cluster_m not in (1, 2, 4):
        return False
    if bm <= 0 or bn <= 0 or bk <= 0:
        return False
    bytes_per_cta = tcgen05_ab_smem_bytes_per_cta(
        bm=bm,
        bn=bn,
        bk=bk,
        dtype_bytes=constraints.dtype_bytes,
        ab_stages=ab_stages,
        cluster_m=cluster_m,
    )
    return bytes_per_cta <= constraints.per_cta_smem_budget_bytes


def rowvec_aux_stage_fits(
    state: CuteTcgen05Config,
    *,
    bm: int,
    bn: int,
    bk: int,
    cluster_m: int,
    ab_stages: int,
    c_stages: int,
    epi_warps: int = 4,
    acc_stages: int = 2,
    epilogue_layout: str = TCGEN05_EPILOGUE_LAYOUT_NORMAL,
) -> bool:
    """Whether ``pre_acc_wait`` row stages fit next to a tile's rings.

    Row-vector aux seeds and samples add the placement that stages the
    row in SMEM (``memory_ops``); the stage shares the per-CTA opt-in
    capacity with the AB ring and the C ring, which the AB-only gates
    (``ab_stages_three_fits``) do not count. ``default_layout_smem_fits``
    models the kernel's whole static arena against the raw capacity: a
    32-bit row on 16-bit inputs at the 2x2 256x256 ab=3 seed (192 KiB AB
    + 32 KiB (128, 64) C + 4 KiB warp-private stage) overflows, so that
    seed keeps the default placement, while the promoted 16-bit row
    ((128, 32) subtile, 1 KiB stage) fits, as does the 2 KiB stage next
    to the 192 KiB ring and 32 KiB c=4 ring of a 256x128x64 tile.
    """
    return default_layout_smem_fits(
        state,
        bm=bm,
        bn=bn,
        bk=bk,
        cluster_m=cluster_m,
        ab_stages=ab_stages,
        c_stages=c_stages,
        stage_rows=True,
        epi_warps=epi_warps,
        acc_stages=acc_stages,
        epilogue_layout=epilogue_layout,
    )


def _staged_rows(
    facts: Tcgen05RowvecAuxFacts,
    *,
    bm: int,
    cluster_m: int,
    epi_warp_groups: int,
    epilogue_layout: str,
    epi_tile_m: int | None = None,
) -> tuple[tuple[Tcgen05RowvecAuxRow, ...], int]:
    """The row vectors that an epilogue stages, and how many functions of row vectors
    alone it stages in their place, in FP32. For acc + b + relu(b + c):

        tcgen05_aux_rowvec_smem_ptr_0 = ...  # b
        tcgen05_hoisted_rv_smem_ptr_0 = ...  # relu(b + c), and nothing for c

    An epilogue tile of 64 rows, as a pair of CTAs of 128 has (or ``epi_tile_m``, set
    by hand), computes them for every row (``store_epilogue``:
    ``can_hoist_rowvec_subexprs``)."""
    if (
        facts.hoisted_rowvec_expr_count
        and facts.output_count == 1
        and (epi_tile_m or (bm // 2 if cluster_m == 2 else bm)) >= 128
        and epi_warp_groups == 1
        and epilogue_layout == TCGEN05_EPILOGUE_LAYOUT_NORMAL
    ):
        return facts.hoisted_rowvec_remaining_rows, facts.hoisted_rowvec_expr_count
    return facts.rows, 0


def default_layout_smem_bytes(
    state: CuteTcgen05Config,
    *,
    bm: int,
    bn: int,
    bk: int,
    cluster_m: int,
    ab_stages: int,
    c_stages: int,
    stage_rows: bool,
    epi_warps: int = 4,
    acc_stages: int = 2,
    aux_load_mode: str = TCGEN05_AUX_LOAD_MODE_SIMT,
    aux_stages: int = TCGEN05_AUX_STAGE_COUNT_DEFAULT,
    epi_subtile_n: int | None = None,
    epi_warp_groups: int = 1,
    extra_stage_bytes: int = 0,
    sched_stage_count: int = 1,
    epilogue_layout: str = TCGEN05_EPILOGUE_LAYOUT_NORMAL,
    shared_fanout: bool = False,
    a_source_tmem: bool = False,
) -> int | None:
    """Modelled static SMEM arena of a DEFAULT-layout tile, in bytes.

    The AB ring, the TMA-store C ring, with ``stage_rows`` the
    ``pre_acc_wait`` row stages of the store lowering
    (``tcgen05_rowvec_stage_smem_bytes``, occupying whole KiB ahead of
    the C ring's alignment) and the fixed allocations
    (``tcgen05_fixed_smem_overhead_bytes``), laid out as ptxas lays the
    kernel's allocations out (``tcgen05_constants``); exact for the
    measured plain and row-vector kernels. The C subtile follows the
    matmul plan (``cute_mma``): (128, 32) for a 16-bit output whose
    row-vector rows are all promoted and staged, or for a plain 16-bit
    store (one output, no auxiliary operand) on the 256-wide two-CTA
    tile, otherwise CuTe's with-source rule
    at the output width, which the role-local epilogue applies whether
    or not a source-C tensor exists ((128, 64) on a 256-wide 16-bit
    tile, (128, 32) on narrower ones). ``None`` without a
    recorded SMEM budget, and without store facts when rows are staged;
    rings without facts are sized for the widest (32-bit) output the
    epilogue stores (the with-source subtile rule makes that ring at
    least as large as any narrower output's), so an unanalyzed store
    chain is judged conservatively rather than refused. A staged aux load
    mode (``TCGEN05_AUX_LOAD_MODES_STAGED``) adds one ``aux_stages``-deep
    ring of the with-source epilogue subtile per operand the ring carries
    (``facts.ring_aux_itemsizes``). ``epi_subtile_n`` pins the C
    subtile to ``(per-CTA M, epi_subtile_n)`` (``tcgen05_epi_subtile_n``,
    the explicit-tile path) and ``epi_warp_groups`` multiplies the C
    stages (each epilogue warp group owns ``c_stages`` stages of the
    ring, ``tcgen05_epi_warp_groups``). ``extra_stage_bytes`` adds row
    stages taken outside ``pre_acc_wait`` (the partial-output store's,
    ``partial_output_row_stage_fits``) to the leading stage chunk.
    ``sched_stage_count`` charges the scheduler warp's work-tile mailbox
    stages past the ones the small-allocation allowance covers
    (``TCGEN05_SMEM_ALLOWANCE_SCHED_STAGES``). When ``a_source_tmem`` is True
    on a prologue kernel, ``ab_bytes`` includes the TMEM-A raw-A stage delta,
    alignment slack, and prologue mbarriers.
    """
    bn = stacked_bn(state, bn)
    constraints = state.ab_stages_three_search_constraints
    facts = state.rowvec_aux_facts
    if constraints is None or cluster_m not in (1, 2, 4):
        return None
    if facts is None and stage_rows:
        return None
    # ``c_stages=0``: no C ring (a direct store).
    if bm <= 0 or bn <= 0 or bk <= 0 or ab_stages <= 0 or c_stages < 0:
        return None
    if acc_stages <= 0 or epi_warps <= 0 or epi_warp_groups <= 0:
        return None
    ab_bytes = tcgen05_ab_smem_bytes_per_cta(
        bm=stacked_ab_bm(state, bm),
        bn=bn,
        bk=bk,
        dtype_bytes=constraints.dtype_bytes,
        ab_stages=ab_stages,
        cluster_m=cluster_m,
    )
    if state.prologue_active and a_source_tmem:
        p_stage_bytes, p_align_slack = prologue_stage_and_align_smem_bytes(
            prologue_active=True,
            prologue_side=state.prologue_side or "A",
            prologue_raw_mode=state.prologue_raw_mode,
            prologue_raw_itemsize=state.prologue_raw_itemsize,
            prologue_is_packed_int4=state.prologue_is_packed_int4,
            prologue_side_2d_modes=state.prologue_side_2d_modes,
            prologue_side_2d_itemsizes=state.prologue_side_2d_itemsizes,
            prologue_side_2d_sides=state.prologue_side_2d_sides,
            input_dtype_bytes=constraints.dtype_bytes,
            bm=bm,
            bn=bn,
            bk=bk,
            cluster_m=cluster_m,
            a_source_tmem=True,
            a_prologue_k_vec_count=state.a_prologue_k_vec_count,
        )
        ab_bytes += (
            p_stage_bytes * ab_stages
            + p_align_slack
            + prologue_mbar_smem_bytes(ab_stages, a_source_tmem=True)
        )
    if facts is None:
        output_itemsize = 4
        stage_bytes = 0
    else:
        output_itemsize = facts.output_itemsize
        effective_rows, hoisted = _staged_rows(
            facts,
            bm=bm,
            cluster_m=cluster_m,
            epi_warp_groups=epi_warp_groups,
            epilogue_layout=epilogue_layout,
        )
        hoisted_bytes = hoisted * tcgen05_round_up_smem_bytes(bn * 4, 128)
        stage_bytes = (
            tcgen05_rowvec_stage_smem_bytes(
                rows=effective_rows, bn=bn, epi_warps=epi_warps
            )
            if stage_rows
            else 0
        ) + hoisted_bytes
    stage_bytes += extra_stage_bytes
    if stage_bytes:
        # The row stages lead the arena and the C ring's 1 KiB alignment
        # follows them: a 256 B or 512 B promoted row occupies a whole KiB.
        stage_bytes = tcgen05_round_up_smem_bytes(
            stage_bytes, TCGEN05_SMEM_ROW_STAGE_CHUNK_BYTES
        )
    out_bits = output_itemsize * 8
    epi_tile_m, epi_tile_n = epilogue_subtile(
        state,
        bm=bm,
        bn=bn,
        cluster_m=cluster_m,
        stage_rows=stage_rows,
        epi_subtile_n=epi_subtile_n,
        c_stages=c_stages,
        aux_load_mode=aux_load_mode,
    )
    c_bytes = (
        tcgen05_c_smem_bytes_per_cta(
            epi_tile_m=epi_tile_m,
            epi_tile_n=epi_tile_n,
            dtype_bytes=output_itemsize,
            c_stages=c_stages * epi_warp_groups,
        )
        if c_stages
        else 0
    )
    # Separate output stores allocate one C ring per output; a proved shared
    # fanout (``tcgen05_epilogue_fanout='shared'``) or a members loop
    # (``store_epilogue``: ``member_c_ring_shared``) shares one C ring across
    # all outputs (recasting narrower outputs like ``bool`` inside it).
    if not shared_fanout and state.member_count <= 1:
        c_bytes *= max(
            1,
            facts.output_count if facts is not None else constraints.output_stores,
        )
    # The staged aux rings take the plan's with-source subtile whatever
    # the C ring's tile is (``cute_mma``: ``tcgen05_epi_tile``), but for a
    # configured subtile: the epilogue-issued ring (``epi_tma``) and the
    # producer warp's ring (``tma``, ``producer_ring_epi_subtile_n``) stage
    # the subtile the epilogue stores.
    aux_ring_bytes = 0
    if facts is not None and aux_load_mode in TCGEN05_AUX_LOAD_MODES_STAGED:
        ring_itemsizes = (
            facts.ring_aux_itemsizes
            if aux_load_mode == TCGEN05_AUX_LOAD_MODE_EPI_TMA
            else facts.producer_ring_aux_itemsizes
        )
        if ring_itemsizes:
            ring_tile_m, ring_tile_n = (
                (epi_tile_m, epi_tile_n)
                if epi_subtile_n is not None
                else tcgen05_default_epilogue_tile_size(
                    bm, bn, elem_width_d=out_bits, elem_width_c=out_bits
                )
            )
            aux_ring_bytes = tcgen05_aux_ring_smem_bytes_per_cta(
                epi_tile_m=ring_tile_m,
                epi_tile_n=ring_tile_n,
                aux_stages=aux_stages,
                ring_itemsizes=ring_itemsizes,
            )
    mailbox_bytes = (
        max(0, sched_stage_count - TCGEN05_SMEM_ALLOWANCE_SCHED_STAGES)
        * TCGEN05_SMEM_SCHED_MAILBOX_STAGE_BYTES
    )
    return (
        ab_bytes
        + c_bytes
        + stage_bytes
        + aux_ring_bytes
        + mailbox_bytes
        # the bm=128 pair's row-reduction hand-off, or the 128-row-per-CTA
        # column-reduction warp-exchange buffer (plus 2-CTA sync barriers)
        + (
            state.pipeline_smem_facts.exchange_bytes
            if state.pipeline_smem_facts is not None and cluster_m == 2 and bm == 128
            else (
                tcgen05_col_reduction_exchange_bytes(bn, state.col_reduction_sink_count)
                + (TCGEN05_COL_REDUCTION_TWO_CTA_SYNC_BYTES if cluster_m == 2 else 0)
                if state.has_col_reduction_sink
                and (
                    (cluster_m == 1 and bm == TCGEN05_ONE_CTA_MAX_BLOCK_M)
                    or (cluster_m == 2 and bm == TCGEN05_TWO_CTA_BLOCK_M)
                )
                else 0
            )
        )
        + tcgen05_fixed_smem_overhead_bytes(
            ab_stages=ab_stages,
            acc_stages=acc_stages,
            cluster_m=cluster_m,
            aux_ring_offset_bytes=ab_bytes + aux_ring_bytes if aux_ring_bytes else 0,
        )
    )


def default_layout_smem_fits(
    state: CuteTcgen05Config,
    *,
    bm: int,
    bn: int,
    bk: int,
    cluster_m: int,
    ab_stages: int,
    c_stages: int,
    stage_rows: bool,
    epi_warps: int = 4,
    acc_stages: int = 2,
    aux_load_mode: str = TCGEN05_AUX_LOAD_MODE_SIMT,
    aux_stages: int = TCGEN05_AUX_STAGE_COUNT_DEFAULT,
    epi_subtile_n: int | None = None,
    epi_warp_groups: int = 1,
    extra_stage_bytes: int = 0,
    sched_stage_count: int = 1,
    epilogue_layout: str = TCGEN05_EPILOGUE_LAYOUT_NORMAL,
    shared_fanout: bool = False,
    a_source_tmem: bool = False,
) -> bool:
    """Whether a DEFAULT-layout tile's SMEM plan fits the opt-in capacity.

    ``default_layout_smem_bytes`` plus the allowance for the small
    allocations the model does not enumerate
    (``TCGEN05_SMEM_SMALL_ALLOCATION_ALLOWANCE_BYTES``) against the raw
    per-CTA capacity, which the arena may fill exactly. Fails closed:
    ``False`` without a recorded SMEM budget, or without store facts
    when rows are staged.
    """
    arena_bytes = default_layout_smem_bytes(
        state,
        bm=bm,
        bn=bn,
        bk=bk,
        cluster_m=cluster_m,
        ab_stages=ab_stages,
        c_stages=c_stages,
        stage_rows=stage_rows,
        epi_warps=epi_warps,
        acc_stages=acc_stages,
        aux_load_mode=aux_load_mode,
        aux_stages=aux_stages,
        epi_subtile_n=epi_subtile_n,
        epi_warp_groups=epi_warp_groups,
        extra_stage_bytes=extra_stage_bytes,
        sched_stage_count=sched_stage_count,
        epilogue_layout=epilogue_layout,
        shared_fanout=shared_fanout,
        a_source_tmem=a_source_tmem,
    )
    if arena_bytes is None:
        return False
    return (
        arena_bytes + TCGEN05_SMEM_SMALL_ALLOCATION_ALLOWANCE_BYTES
        <= _arena_capacity_bytes(state)
    )


def _arena_capacity_bytes(state: CuteTcgen05Config) -> int:
    """The raw per-CTA SMEM capacity the modelled arena may fill:
    ``per_cta_smem_budget_bytes`` is the opt-in capacity less the fixed
    AB-gate reservation (``per_cta_ab_smem_budget_bytes``), and the arena
    is modelled in full, so the capacity itself."""
    constraints = state.ab_stages_three_search_constraints
    assert constraints is not None
    return (
        constraints.per_cta_smem_budget_bytes
        + TCGEN05_AB_STAGES_THREE_RESERVED_SMEM_BYTES
    )


def batched_clc_c_ring_priced(state: CuteTcgen05Config, *, bk: int) -> bool:
    """Whether the arena model (``default_layout_smem_fits``) prices a batched
    CLC pair's C ring at the subtile codegen renders.

    The model takes the plain narrow (128, 32) subtile from the store facts
    alone (``facts._plain_narrow_subtile_facts``); ``cute_mma``'s
    ``tcgen05_plain_pair_store`` also asks for a row-major output and static
    full tiles. A batched GEMM over whole pair tiles
    (``surface._batched_whole_pair_tiles``) has whole M and N tiles, so a
    row-major output over whole K tiles qualifies. A column-major output (an
    ``out.mT`` view) keeps CuTe's with-source subtile,

        tcgen05_store_epi_tile = compute_epilogue_tile_shape((256, 256), True,
            LayoutEnum.COL_MAJOR, cutlass.BFloat16, ...)  # (128, 64)

    twice the bytes of the priced ring (``c_stages_fits`` charges it).
    """
    pipeline_facts = state.pipeline_smem_facts
    extents = state.matmul_compile_time_static_extents
    return (
        pipeline_facts is not None
        and not pipeline_facts.output_column_major
        and extents is not None
        and isinstance(extents[2], int)
        and extents[2] % bk == 0
    )


def c_stages_fits(
    state: CuteTcgen05Config,
    *,
    bm: int,
    bn: int,
    bk: int,
    cluster_m: int,
    ab_stages: int,
    c_stages: int,
    has_source_c: bool,
    shared_fanout: bool = False,
) -> bool:
    bn = stacked_bn(state, bn)
    # Invariant: a deeper C-store ring (``tcgen05_c_stages=4``) is admitted
    # only when AB + C fit the ``tcgen05_ab_stages=3`` SMEM envelope (same
    # dtype bytes and per-CTA budget after the non-AB reservation); otherwise
    # ``_fix_c_stages_search_config`` demotes it to 2, because AB+C beyond
    # the budget reaches ptxas as a raw ``too much shared`` error.  The C
    # bytes use the ``Tcgen05LayoutStrategy.DEFAULT`` epilogue subtile the
    # role-local codegen allocates, not the (128, 32) EXPLICIT_EPI_TILE
    # direct-entry tile: a 256x256 16-bit tile is ``(128, 64)`` with a
    # source-C (residual family) or a column-major output, and ``(128, 32)``
    # for a plain row-major one, which takes the narrow subtile (``cute_mma``'s
    # ``tcgen05_plain_narrow_subtile``); ``has_source_c`` and the store
    # facts' ``output_column_major`` carry that distinction.
    constraints = state.ab_stages_three_search_constraints
    if constraints is None:
        return False
    if cluster_m not in (1, 2, 4):
        return False
    if bm <= 0 or bn <= 0 or bk <= 0:
        return False
    if ab_stages <= 0 or c_stages <= 0:
        return False
    ab_bytes = tcgen05_ab_smem_bytes_per_cta(
        bm=stacked_ab_bm(state, bm),
        bn=bn,
        bk=bk,
        dtype_bytes=constraints.dtype_bytes,
        ab_stages=ab_stages,
        cluster_m=cluster_m,
    )
    # The epilogue processes the full per-CTA output tile (bm, bn); unlike
    # the AB operands it is NOT split across the cluster, so the C-ring
    # bytes do not depend on cluster_m. ``elem_width`` is the OUTPUT
    # element width in bits (the operand width where the output dtype is
    # not recorded; the validated 16-bit families are uniform, an fp8 GEMM
    # stores 16-bit outputs). ``elem_width_c`` is None for no-source-C
    # (plain) kernels so the helper picks the smaller no-source-C epilogue
    # tile. Every output store owns a ring of its own (two-output
    # epilogues), so the ring bytes are charged per store.
    output_bytes = constraints.output_dtype_bytes or constraints.dtype_bytes
    elem_width = output_bytes * 8
    # A column-major output keeps CuTe's with-source subtile: the plain
    # narrow rule that stores a row-major 256-wide pair through (128, 32)
    # subtiles skips it (``cute_mma``'s ``tcgen05_plain_narrow_subtile``), so
    # out.T = b.T @ a.T on the 256x256 pair renders
    #
    #     tcgen05_store_epi_tile = compute_epilogue_tile_shape((256, 256), False,
    #         LayoutEnum.COL_MAJOR, cutlass.BFloat16, layout_c=LayoutEnum.COL_MAJOR,
    #         elem_ty_c=cutlass.BFloat16)  # (128, 64): 16 KiB per C stage
    #
    # Priced at (128, 32), its four-deep ring is charged 32 KiB of the
    # 64 KiB it allocates: fp16 4096x2048x4096 as its transpose (out.T
    # column-major) seeded the M-paired 512x256x64 tile at three 48 KiB AB
    # stages and four C stages, 208 KiB against the 199 KiB budget; priced
    # at (128, 64) the seed keeps two C stages (176 KiB). The M-paired
    # samples' C rings are judged by ``_fix_m_pair_column_major_c_stages_search_config``.
    pipeline_facts = state.pipeline_smem_facts
    with_source_tile = has_source_c or (
        pipeline_facts is not None and pipeline_facts.output_column_major
    )
    epi_tile_m, epi_tile_n = tcgen05_default_epilogue_tile_size(
        bm,
        bn,
        elem_width_d=elem_width,
        elem_width_c=elem_width if with_source_tile else None,
    )
    c_bytes = tcgen05_c_smem_bytes_per_cta(
        epi_tile_m=epi_tile_m,
        epi_tile_n=epi_tile_n,
        dtype_bytes=output_bytes,
        c_stages=c_stages,
    )
    if not shared_fanout:
        c_bytes *= max(1, constraints.output_stores)
    return ab_bytes + c_bytes <= constraints.per_cta_smem_budget_bytes


def output_edge_tma_store_smem_fits(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    bm: int,
    bn: int,
    bk: int,
    cluster_m: int,
    ab_stages: int,
    c_stages: int,
    extra_stage_bytes: int = 0,
) -> bool:
    """Whether an output-edge kernel's TMA-store C ring fits beside its AB ring.

    ``c_stages_fits`` charges the C ring against the AB-gate budget, which
    already holds back ``TCGEN05_AB_STAGES_THREE_RESERVED_SMEM_BYTES`` for
    the C ring and barriers, so it counts the ring twice and refuses
    arenas that fit: 1000x4096x2880 bf16 at 2x1 256x256x64 ab=6 (192 KiB
    AB + 32 KiB (128, 64) C ring + 172 B of barriers = 229 548 B of the
    232 448 B opt-in) fell back to the SIMT epilogue and lost to ab=5,
    while the hand-kept TMA store at ab=6 compiled and ran 2.8% faster.
    This judges the measured arena model (``default_layout_smem_fits``)
    at the C subtile the output-edge plan renders
    (``_output_edge_epi_subtile_n``: (128, 32) on plain row-major 16-bit
    two-CTA partial-output stores where ``tcgen05_plain_narrow_subtile``
    applies, otherwise CuTe's with-source subtile or a wider explicit
    override). Fails closed like the model.
    ``extra_stage_bytes`` adds the partial-output store's row stages
    (``partial_output_row_stage_fits``).
    """
    facts = state.rowvec_aux_facts
    if facts is None or cluster_m not in (1, 2, 4):
        return False
    if _store_lowering_stages_rows(config) and facts.rows:
        # This route does not admit ``pre_acc_wait`` rows (the hybrid
        # store's edge tiles read them from global memory beside the full
        # tiles' staged row; the two-stage route,
        # ``TCGEN05_TWO_CTA_EDGE_TMA_STORE_MAX_AB_STAGES``, and
        # ``c_stages_fits`` still take the hybrid store for them). The
        # defaults store an output edge's bias rows after the accumulator
        # wait (the partial-output store) where it holds them, and rely on
        # this refusal to keep few-tile rows it does not hold on the SIMT
        # store, which wins there (32768x576x128 + bias: 36.9 us, against
        # 51.3 with the staged row beside the TMA store; see
        # ``CuteTcgen05DefaultTileHeuristic._pick``).
        return False
    return _config_arena_fits(
        state,
        config,
        bm=bm,
        bn=bn,
        bk=bk,
        cluster_m=cluster_m,
        ab_stages=ab_stages,
        c_stages=c_stages,
        epi_subtile_n=_output_edge_epi_subtile_n(
            state, config, bm=bm, bn=bn, bk=bk, cluster_m=cluster_m, c_stages=c_stages
        ),
        extra_stage_bytes=extra_stage_bytes,
    )


def _simt_aux_partial_output_epilogue(config: dict[str, object]) -> bool:
    """Register (SIMT) auxiliary loads after the accumulator wait and no
    C-input warp: the epilogues the partial-output TMA-store body takes
    (``pre_acc_wait``'s per-subtile loads precede the wait, which that
    body refuses)."""
    return (
        config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY, TCGEN05_AUX_LOAD_MODE_SIMT)
        == TCGEN05_AUX_LOAD_MODE_SIMT
        and config.get(TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY)
        != TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
        and config.get(TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY, 0) == 0
    )


def simt_aux_partial_output_fits(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    bm: int,
    bn: int,
    bk: int,
    cluster_m: int,
    ab_stages: int,
    c_stages: int,
    output_column_major: bool | None = None,
) -> bool:
    """Whether register (SIMT) auxiliary loads take the partial-output
    TMA store (``cute_mma``'s ``tcgen05_partial_output_tma_store``):
    every tile of an output-edge GEMM then stores through TMA, where the
    epilogue qualifies (``_simt_aux_partial_output_epilogue``), the
    output is row-major or carries no auxiliary operand
    (``_aux_partial_output_layout_ok``; codegen passes its own
    ``output_column_major``, the search reads the store facts) and the
    arena holds its row stages (``partial_output_row_stage_fits``).
    """
    return (
        _simt_aux_partial_output_epilogue(config)
        and _aux_partial_output_layout_ok(state, output_column_major)
        and partial_output_row_stage_fits(
            state,
            config,
            bm=bm,
            bn=bn,
            bk=bk,
            cluster_m=cluster_m,
            ab_stages=ab_stages,
            c_stages=c_stages,
        )
    )


def _aux_partial_output_layout_ok(
    state: CuteTcgen05Config, output_column_major: bool | None
) -> bool:
    """Not a column-major output with auxiliary operands: there the
    partial-output body's staged and guarded auxiliary reads keep the R2S
    partition's register layout, not the accumulator's, and CuTe refuses
    their sum. ``None`` reads the store facts (row-major when there are
    none: codegen judges the output it builds again)."""
    if output_column_major is None:
        facts = state.pipeline_smem_facts
        output_column_major = facts is not None and facts.output_column_major
    return not (state.aux_kernel_detected and output_column_major)


def one_cta_n_edge_shape(
    state: CuteTcgen05Config, *, bm: int, bn: int, bk: int
) -> bool:
    """A one-CTA tile whose only partial tiles are N-edge tiles of a GEMM
    the persistent N-edge body runs: 16-bit TMA operands (the role-local
    edge path loads through TMA only), 128-row tiles (at 64 rows that
    body's register auxiliary fragment does not match the accumulator's
    layout), M and K whole, N ragged and at least one tile wide, and
    every store's destination exactly (M, N) (measured on exact-shape
    outputs only). Batched GEMMs run partial tiles on the
    flat one-CTA pipeline only (``cute_mma``'s
    ``_ragged_batched_tcgen05_config``; a persistent batched partial tile
    falls back to scalar code)."""
    extents = state.matmul_compile_time_static_extents
    constraints = state.ab_stages_three_search_constraints
    if (
        extents is None
        or state.matmul_leading_block_id is not None
        or not state.matmul_operands_tma_provable
        or not state.matmul_output_matches_extents
        # 16-bit operands (codegen's ``tcgen05_one_cta_n_edge_tma_store``)
        or constraints is None
        or constraints.dtype_bytes != 2
    ):
        return False
    m, n, k = extents
    if not (isinstance(m, int) and isinstance(n, int) and isinstance(k, int)):
        return False
    return (
        bm == TCGEN05_ONE_CTA_MAX_BLOCK_M
        and m % bm == 0
        and k % bk == 0
        and n % bn != 0
        and n >= bn
    )


def one_cta_small_grid_n_edge_shape(
    state: CuteTcgen05Config, *, bm: int, bn: int, bk: int
) -> bool:
    """A 64-row one-CTA tile over whole M and K tiles and a partial last N
    tile of a small grid (fewer 128x128 output tiles than SMs) whose
    epilogue stores the product alone, on ``one_cta_n_edge_shape``'s
    operands and output. The persistent N-edge body runs it (``cute_mma``'s
    ``tcgen05_n_edge_only``): the role-local producer's TMA loads
    zero-fill past N, and every tile goes through the predicated SIMT
    store, since the partial-output TMA store takes 128-row tiles only. A
    skinny GEMM writes few output rows, so the persistent schedule's deep
    AB ring outweighs that store: bf16 64x4096 into 8192 + 8 columns (a
    projection beside an 8-expert router's logits), 64x64x64 at 12 AB
    stages, persistent 12.53 us, flat 13.25; 128x2048 into 1000 on
    64x16x128 at 9, 4.29 against 4.97 (GB300, one process; cuBLAS 12.09 and
    4.05).
    """
    extents = state.matmul_compile_time_static_extents
    constraints = state.ab_stages_three_search_constraints
    if (
        extents is None
        or state.device_sm_count <= 0
        or state.matmul_leading_block_id is not None
        or not state.matmul_operands_tma_provable
        or not state.matmul_output_matches_extents
        or state.aux_kernel_detected
        # 16-bit operands, as ``one_cta_n_edge_shape``
        or constraints is None
        or constraints.dtype_bytes != 2
    ):
        return False
    m, n, k = extents
    if not (isinstance(m, int) and isinstance(n, int) and isinstance(k, int)):
        return False
    return (
        bm == TCGEN05_ONE_CTA_MIN_BLOCK_M
        and m % bm == 0
        and k % bk == 0
        and n % bn != 0
        and n > bn
        and -(-m // 128) * -(-n // 128) < state.device_sm_count
    )


def one_cta_odd_row_bulk_shape(
    state: CuteTcgen05Config, *, bm: int, bn: int, bk: int
) -> bool:
    """A 64- or 128-row one-CTA tile with N tile in ``(32, 64, 128)``
    (``TCGEN05_ONE_CTA_ODD_ROW_BULK_BLOCK_NS``, satisfying
    ``store_epilogue``'s ``bn % 32 == 0`` staged-store condition) covering a
    GEMM whose output rows no TMA store addresses (N x the output's element
    size not a 16-byte multiple): 16-bit TMA inputs, M and K whole, N over
    half the tile and under it, and an epilogue that stores the product alone
    into a destination exactly (M, N). The persistent N-edge body stages each
    tile in SMEM: as one bulk copy into a fresh destination
    (``store_epilogue``'s ``_staged_store_bulk``), row by row into any other.
    bf16 51200x85x256 on 128x128x64 at four AB stages: persistent 8.26 us
    (bulk) or 9.38 (row by row), flat 128x128x64 at two 9.99; bf16
    44800x36x2304 on 64x64x64 / 64x64x128: 34.2 us vs 53.8 flat 128x32x32
    (GB300)."""
    extents = state.matmul_compile_time_static_extents
    dtype = state.matmul_input_dtype
    staging = state.matmul_output_staging
    if (
        extents is None
        or state.matmul_leading_block_id is not None
        # 16-bit floating-point operands (fp16, bf16)
        or dtype is None
        or not dtype.is_floating_point
        or dtype.itemsize != 2
        or not state.matmul_inputs_tma_provable
        or state.matmul_operands_tma_provable
        or not state.matmul_output_matches_extents
        or not state.split_k_plain_body
        or state.aux_kernel_detected
        or staging is None
    ):
        return False
    m, n, k = extents
    if not (isinstance(m, int) and isinstance(n, int) and isinstance(k, int)):
        return False
    return (
        bm in (TCGEN05_ONE_CTA_MIN_BLOCK_M, TCGEN05_ONE_CTA_MAX_BLOCK_M)
        and bn in TCGEN05_ONE_CTA_ODD_ROW_BULK_BLOCK_NS
        and m % bm == 0
        and k % bk == 0
        and bn // 2 < n < bn
        and n * staging[0] % 16 != 0
    )


def odd_row_bulk_ab_stage_limit(
    state: CuteTcgen05Config, *, bm: int, bn: int, bk: int
) -> int:
    """The deepest AB ring of a one-CTA tile that leaves SMEM for its staged
    tile, where no TMA store addresses the output's rows, or 0: a deeper ring
    leaves the tile on the predicated SIMT store (51200x85x256's 128x128x64
    tile at four stages: 8.26 us beside the staged tile, 47.8 at a ring with
    no room for it). The tile packs ``bm`` rows of N columns for a fresh
    destination's bulk copy, which takes whole tiles of rows that one N tile
    covers, and pads each of ``bn`` columns' rows by 16 bytes for any other
    row-by-row store (``store_epilogue``'s ``_staged_simt_store_lines``)."""
    extents = state.matmul_compile_time_static_extents
    staging = state.matmul_output_staging
    dtype = state.matmul_input_dtype
    assert extents is not None and staging is not None and dtype is not None
    itemsize, bulk_rows = staging
    m, n, _k = cast("tuple[int, int, int]", extents)
    if bulk_rows and n <= bn and m % bm == 0:
        staged_bytes = bm * n * itemsize
    else:
        staged_bytes = bm * (bn + 16 // itemsize) * itemsize
    return next(
        (
            depth
            for depth in range(
                max_ab_stages_that_fit(state, bm=bm, bn=bn, bk=bk, cluster_m=1), 0, -1
            )
            if tcgen05_staged_store_fits(
                bm=bm,
                bn=bn,
                bk=bk,
                dtype_bytes=dtype.itemsize,
                ab_stages=depth,
                acc_stages=2,
                cluster_m=1,
                staged_bytes=staged_bytes,
            )
        ),
        0,
    )


def one_cta_n_edge_tiles(
    state: CuteTcgen05Config, config: dict[str, object], *, bm: int, bn: int, bk: int
) -> bool:
    """``one_cta_n_edge_shape`` under an epilogue the partial-output TMA
    store takes: the normal store (``direct`` turns the TMA epilogue
    off) and register auxiliary loads on a layout the search can read.
    The rings are judged separately (``one_cta_n_edge_partial_output``):
    the ring fixups after ``_fix_cluster_m1_persistent_search_config``
    may still change them, as the auxiliary fixups may change the load
    mode, so the search judges the epilogue on the final config
    (``_fix_one_cta_n_edge_rings_search_config``).
    """
    if not one_cta_n_edge_shape(state, bm=bm, bn=bn, bk=bk) or (
        config.get(TCGEN05_C_STORE_MODE_CONFIG_KEY, TCGEN05_C_STORE_MODE_NORMAL)
        != TCGEN05_C_STORE_MODE_NORMAL
    ):
        return False
    # The search keeps the sample persistent on the layout it can read:
    # an auxiliary epilogue without store facts (two outputs, say) stays
    # flat rather than run persistent on the SIMT store codegen would
    # give a column-major one.
    facts = state.pipeline_smem_facts
    return _simt_aux_partial_output_epilogue(config) and (
        not state.aux_kernel_detected
        or (facts is not None and not facts.output_column_major)
    )


def one_cta_n_edge_partial_output(
    state: CuteTcgen05Config, config: dict[str, object], *, bm: int, bn: int, bk: int
) -> bool:
    """``one_cta_n_edge_tiles`` at rings that hold the partial-output
    store's row stages (``cute_mma``'s
    ``tcgen05_one_cta_n_edge_tma_store``)."""
    if not one_cta_n_edge_tiles(state, config, bm=bm, bn=bn, bk=bk):
        return False
    ab_stages = config.get("tcgen05_ab_stages")
    c_stages = config.get("tcgen05_c_stages")
    if not (isinstance(ab_stages, int) and isinstance(c_stages, int)):
        return False
    return simt_aux_partial_output_fits(
        state,
        config,
        bm=bm,
        bn=bn,
        bk=bk,
        cluster_m=1,
        ab_stages=ab_stages,
        c_stages=c_stages,
    )


def _fix_one_cta_n_edge_rings_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    """Fit a persistent one-CTA N-edge sample's AB ring to the
    partial-output store; True where the sample must go flat.

    The body keeps such a sample persistent on its shape
    (``one_cta_n_edge_shape``); its later fixups may then leave an
    epilogue off the partial-output store, which goes flat here, or rings
    that do not hold the store's row stages. It takes the deepest AB ring
    from 1 stage that does beside its final C ring (bf16 25216x576x768 +
    bias on 128x256 tiles: the auxiliary edge epilogue's C ring of 4
    leaves ab=3 on the TMA store, 39 us, where flattening the sampled
    ab=4 ran the SIMT store's flat kernel, 52 us), and the flat pipeline
    where none does.
    """
    ab_stages = config.get("tcgen05_ab_stages")
    c_stages = config.get("tcgen05_c_stages")
    if not (
        state.search_enabled
        and state.output_edge_persistent_admitted
        and config.get("tcgen05_cluster_m", 1) == 1
        and config.get("pid_type") in ("persistent_blocked", "persistent_interleaved")
        and isinstance(ab_stages, int)
        and isinstance(c_stages, int)
        # (the single-CTA aligned-N tile owns its geometry and rings:
        # ``dense_aligned_n.one_cta_aligned_n_plan``)
        and not config.get("tcgen05_tile_n")
    ):
        return False
    view = facts._matmul_config_view(state, config)
    if view is None:
        return False
    blocks, mi, ni, ki = view
    bm, bn, bk = blocks[mi], blocks[ni], blocks[ki]
    if not (
        isinstance(bm, int)
        and isinstance(bn, int)
        and isinstance(bk, int)
        and one_cta_n_edge_shape(state, bm=bm, bn=bn, bk=bk)
    ):
        return False
    if not one_cta_n_edge_tiles(state, config, bm=bm, bn=bn, bk=bk):
        # The final epilogue knobs (the auxiliary fixups turn a sampled
        # ``tma`` load into ``simt``, say) are judged here, where they no
        # longer change: off the partial-output store the edge tiles run
        # flat.
        config["pid_type"] = "flat"
        return True
    # Down to one stage: a one-K-tile GEMM's sample (and candidate) runs
    # a single AB stage on the TMA store (bf16 25216x576x64: 8.2 us
    # persistent at ab=1, 26.9 on the flat 128x16 default).
    for depth in range(ab_stages, 0, -1):
        if partial_output_row_stage_fits(
            state,
            config,
            bm=bm,
            bn=bn,
            bk=bk,
            cluster_m=1,
            ab_stages=depth,
            c_stages=c_stages,
        ):
            config["tcgen05_ab_stages"] = depth
            return False
    config["pid_type"] = "flat"
    return True


def partial_output_row_stage_fits(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    bm: int,
    bn: int,
    bk: int,
    cluster_m: int,
    ab_stages: int,
    c_stages: int,
    slots: int = 1,
    promote_f32: bool = True,
) -> bool:
    """Whether a partial-output TMA-store epilogue's row stages fit.

    With register (SIMT) auxiliary loads the output-edge TMA store also
    takes the fringe tiles (``cute_mma``'s
    ``tcgen05_partial_output_tma_store``), and each row-vector operand
    then stages ``slots`` N tiles in its own dtype through a predicated
    copy (``store_epilogue``'s ``stage_partial_tma_rowvec``; two when the
    epilogue loads the next tile's row ahead, ``cute_mma``'s
    ``tcgen05_partial_output_row_lookahead``), which the arena judged by
    ``output_edge_tma_store_smem_fits`` does not hold: an unpromoted BF16
    row is no ``pre_acc_wait`` stage there, but 512 B of a 256-wide tile
    here. This judges that arena with those stages (an upper bound:
    ``tcgen05_partial_output_row_stage_smem_bytes``).  Callers keep
    ``pre_acc_wait`` and C-input configs away (their rows stage
    elsewhere). That arena model prices power-of-two tiles; an aligned-N
    pair's arena is its own plan's (``dense_aligned_n_plan``, up to 2 KB
    more at 160 columns), judged with the rows' ``slots`` priced, so the
    configured AB ring keeps the split store only where the rows do not
    fit beside it. Aligned-N tiles return early through
    ``_dense_aligned_n_plan``, which prices promoted buffers conservatively
    whenever two lookahead slots are active regardless of ``promote_f32``.
    A row that only a function of row vectors reads has no stage: the
    function takes its place (``_staged_rows``), and
    ``default_layout_smem_bytes`` counts that one.
    """
    rowvec_facts = state.rowvec_aux_facts
    if (
        rowvec_facts is not None
        and rowvec_facts.rows
        and facts._dense_aligned_n_plan(state, config) is not None
    ):
        # Register (SIMT) loads only: the epilogue-issued ring (``epi_tma``)
        # prices its rows' one slot in its own plan and copies them at the
        # top of each tile.
        if aux_load_mode_knob(config) != TCGEN05_AUX_LOAD_MODE_SIMT:
            return False
        # The pair is aligned (the plan above); a ``None`` here means the
        # rows leave the configured ring no room.
        plan = facts._dense_aligned_n_plan(
            state, config, partial_output_row_slots=slots
        )
        return plan is not None and ab_stages <= plan.max_ab_stages
    if rowvec_facts is None:
        return False
    rows, _functions = _staged_rows(
        rowvec_facts,
        bm=bm,
        cluster_m=cluster_m,
        epi_warp_groups=epi_warp_groups_knob(config),
        epilogue_layout=epilogue_layout_knob(config),
        epi_tile_m=layout_overrides_from_config(config).epi_tile_m,
    )
    return output_edge_tma_store_smem_fits(
        state,
        config,
        bm=bm,
        bn=bn,
        bk=bk,
        cluster_m=cluster_m,
        ab_stages=ab_stages,
        c_stages=c_stages,
        extra_stage_bytes=tcgen05_partial_output_row_stage_smem_bytes(
            rows=rows, bn=bn, slots=slots, promote_f32=promote_f32
        ),
    )


def _region_arena_bytes(
    pipeline_facts: Tcgen05PipelineSmemFacts,
    launch: dict[str, object],
    *,
    bm: int,
    bn: int,
    bk: int,
    ab_stages: int,
    c_stages: int,
) -> int:
    """A persistent materialized GEMM launch's arena: its AB, accumulator
    (two stages, ``TCGEN05_REGION_PERSISTENT_LAUNCH_PROJECTION``) and C
    rings, and the epilogue rings of ``launch`` (the config it renders,
    ``facts.region_launch_config``): the staged aux rings of ``epi_tma`` on
    a launch with an exact-shape auxiliary operand, the C stages of every
    epilogue warp group, the configured subtile, a bias row staged ahead of
    the accumulator wait; a CLC launch's scheduler buffers
    (``TCGEN05_CLC_SCHEDULER_SMEM_BYTES``)."""
    clc = (
        TCGEN05_CLC_SCHEDULER_SMEM_BYTES
        if launch.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
        == Tcgen05PersistenceModel.CLC_PERSISTENT.value
        else 0
    )
    return clc + pipeline_smem_bytes(
        pipeline_facts,
        bm=bm,
        bn=bn,
        bk=bk,
        ab_stages=ab_stages,
        c_stages=c_stages,
        acc_stages=2,
        aux_load_mode=aux_load_mode_knob(launch),
        aux_stages=aux_stages_knob(launch),
        epi_warp_groups=epi_warp_groups_knob(launch),
        epi_subtile_n=epi_subtile_n_knob(launch),
        aux_load_placement=cast(
            "str",
            launch.get(
                TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY,
                TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT,
            ),
        ),
        cluster_n=cast("int", launch.get("tcgen05_cluster_n", 1)),
    )


def materialized_region(
    state: CuteTcgen05Config, m_block_id: int | None, n_block_id: int | None
) -> int | None:
    """The materialized GEMM launch (``materialized_matmul_block_ids``) over
    these M and N blocks, or None (a single-GEMM kernel)."""
    for region, (m_id, n_id, _k_id) in enumerate(state.materialized_matmul_block_ids):
        if (m_id, n_id) == (m_block_id, n_block_id):
            return region
    return None


def region_output_edge_store_fits(
    state: CuteTcgen05Config,
    launch: dict[str, object],
    region: int,
    *,
    bm: int,
    bn: int,
    bk: int,
    ab_stages: int,
    c_stages: int,
    row_slots: int = 0,
) -> bool:
    """Whether materialized GEMM launch ``region`` holds the output-edge TMA
    store's C ring beside its AB ring, plus ``row_slots`` of the
    partial-output store's row stages.

    A materialized launch (an ordered chain's or independent roots') has no
    single-GEMM store facts (``rowvec_aux_facts``, ``pipeline_smem_facts``),
    which the single-GEMM checks (``output_edge_tma_store_smem_fits``,
    ``c_stages_fits``) read and fail closed without; its arena is its own
    allocation proof (``materialized_pipeline_facts``), priced as
    ``_materialized_paired_stage_limits`` prices it (``launch`` is the
    config the launch renders, ``facts.region_launch_config``). A launch
    with exact-shape auxiliary operands or a shared output fanout runs whole
    tiles only, and the one-CTA region schedule is priced as a flat launch
    (``_materialized_one_cta_stage_limits``), which this does not model. As
    for a single GEMM (``output_edge_tma_store_smem_fits``), rows staged
    ahead of the accumulator wait (``pre_acc_wait``) keep the SIMT store:
    merged ``pre_acc_wait`` picks on 128x64x128
    pairs failed PTX assembly on the hybrid store.
    """
    pipeline_facts = state.materialized_pipeline_facts[region]
    if (
        pipeline_facts is None
        or (_store_lowering_stages_rows(launch) and pipeline_facts.rows)
        or pipeline_facts.exact_aux_itemsizes
        or launch.get(FANOUT_CONFIG_KEY, "off") != "off"
        or launch.get(TCGEN05_CTA_GROUP_CONFIG_KEY) != "two"
        or launch.get("tcgen05_cluster_m", 1) != 2
        or bm not in (128, 256, 2 * TCGEN05_TWO_CTA_BLOCK_M)
        or bn not in (64, 128, 256)
        or bk not in (64, 128, 256)
        or (
            bm == 2 * TCGEN05_TWO_CTA_BLOCK_M
            and (
                bn != TCGEN05_TWO_CTA_BLOCK_N
                or not region_m_pair_root_eligible(state, region)
            )
        )
    ):
        return False
    arena = _region_arena_bytes(
        pipeline_facts,
        launch,
        bm=bm,
        bn=bn,
        bk=bk,
        ab_stages=ab_stages,
        c_stages=c_stages,
    )
    rows = row_slots * tcgen05_partial_output_row_stage_smem_bytes(
        rows=pipeline_facts.rows, bn=bn
    )
    return arena + rows <= pipeline_facts.capacity_bytes


def region_simt_aux_partial_output_fits(
    state: CuteTcgen05Config,
    launch: dict[str, object],
    region: int,
    *,
    bm: int,
    bn: int,
    bk: int,
    ab_stages: int,
    c_stages: int,
    row_slots: int = 1,
) -> bool:
    """``simt_aux_partial_output_fits`` for materialized GEMM launch
    ``region``: its epilogue qualifies, its output is row-major or carries
    no auxiliary operand, and its own arena holds the row stages
    (``region_output_edge_store_fits``)."""
    pipeline_facts = state.materialized_pipeline_facts[region]
    return (
        pipeline_facts is not None
        and _simt_aux_partial_output_epilogue(launch)
        and not (
            pipeline_facts.has_auxiliary_loads and pipeline_facts.output_column_major
        )
        and region_output_edge_store_fits(
            state,
            launch,
            region,
            bm=bm,
            bn=bn,
            bk=bk,
            ab_stages=ab_stages,
            c_stages=c_stages,
            row_slots=row_slots,
        )
    )


def merged_region_routes_agree(
    state: CuteTcgen05Config,
    launch: dict[str, object],
    *,
    bm: int,
    bn: int,
    bk: int,
    ab_stages: int,
    c_stages: int,
) -> bool:
    """Whether every root of a merged launch (``tcgen05_merge_roots``) takes
    the region store route, alike: each root's destinations have a TensorMap
    (``materialized_output_tma_legal``), its arena holds the output-edge TMA
    store and the register-aux partial-output body, which puts every tile of
    every root on the TMA store, and the roots stage the same rows (dtype,
    and whether the extent is whole 128-bit copies,
    ``materialized_row_operands``).

    A merged kernel shares its setup statements between its roots
    (``merged_roots``). Every root renders under one tile shape and ring
    depth (``repair._check_region_merge``) and evaluates this over every
    root's facts, so all of them take the route or none does; any other
    outcome splits them: the narrower of two roots 96 and 91 wide on 256x128
    pairs has 182-byte rows (no TensorMap) and keeps the SIMT store; of
    padded bias roots 96 and 91 wide only the first stages its row; a BF16
    row and an FP16 row stage into differently typed allocations; under
    the hybrid store a root wider than the tile stores its full tiles
    through TMA while a narrower one stays on the SIMT store.
    """
    from ..cute_epilogue import rowvec_aux_stage_copy_elems

    staged = {
        tuple(
            (
                dtype,
                rowvec_aux_stage_copy_elems(dtype.itemsize * 8, bn, extent) is not None,
            )
            for dtype, extent in rows
        )
        for rows in state.materialized_row_operands
    }
    return len(staged) == 1 and all(
        state.materialized_output_tma_legal[region]
        and region_output_edge_store_fits(
            state,
            launch,
            region,
            bm=bm,
            bn=bn,
            bk=bk,
            ab_stages=ab_stages,
            c_stages=c_stages,
        )
        and region_simt_aux_partial_output_fits(
            state,
            launch,
            region,
            bm=bm,
            bn=bn,
            bk=bk,
            ab_stages=ab_stages,
            c_stages=c_stages,
        )
        for region in range(len(state.materialized_pipeline_facts))
    )


def _output_edge_epi_subtile_n(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    bm: int,
    bn: int,
    bk: int,
    cluster_m: int,
    c_stages: int,
) -> int:
    """The C subtile width the output-edge TMA-store plan renders.

    Plain row-major 16-bit two-CTA partial-output TMA stores take the narrow
    (128, 32) subtile when ``tcgen05_plain_narrow_subtile_covers_n`` holds over
    whole K tiles (except M-paired 512-row tiles with ``c_stages <= 2``, which
    keep CuTe's (128, 64) subtile).  Every other output-edge kernel takes
    CuTe's with-source subtile, or a configured explicit tile when wider.  The
    producer warp's pair renders its configured subtile on these tiles,
    narrower ones included (``producer_ring_epi_subtile_n``), and is charged
    at it.
    """
    facts_rowvec = state.rowvec_aux_facts
    assert facts_rowvec is not None
    configured_vals = (
        epi_subtile_n_knob(config),
        layout_overrides_from_config(config).epi_tile_n,
    )
    pipeline_facts = state.pipeline_smem_facts
    extents = state.matmul_compile_time_static_extents
    if (
        all(val is None for val in configured_vals)
        and cluster_m == 2
        and not tcgen05_m_pair_keeps_wide_epilogue_subtile(bm=bm, c_stages=c_stages)
        and pipeline_facts is not None
        and not pipeline_facts.output_column_major
        and facts._plain_narrow_subtile_facts(state, bm=bm, bn=bn, cluster_m=2)
        and extents is not None
        and isinstance(extents[0], int)
        and isinstance(extents[1], int)
        and isinstance(extents[2], int)
        and extents[2] % bk == 0
        and tcgen05_plain_narrow_subtile_covers_n(
            extents[0],
            extents[1],
            extents[2],
            bm=min(bm, TCGEN05_TWO_CTA_BLOCK_M),
            bn=bn,
            bk=bk,
            sm_pairs=facts._sm_pairs(state),
        )
    ):
        return TCGEN05_PLAIN_NARROW_SUBTILE_N
    out_bits = facts_rowvec.output_itemsize * 8
    _subtile_m, subtile_n = tcgen05_default_epilogue_tile_size(
        bm, bn, elem_width_d=out_bits, elem_width_c=out_bits
    )
    for configured in configured_vals:
        if configured is not None:
            subtile_n = max(subtile_n, configured)
    producer_subtile_n = producer_ring_epi_subtile_n(config)
    if producer_subtile_n is not None:
        subtile_n = producer_subtile_n
    return subtile_n


def _config_arena_fits(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    bm: int,
    bn: int,
    bk: int,
    cluster_m: int,
    ab_stages: int,
    c_stages: int,
    epi_subtile_n: int | None,
    extra_stage_bytes: int = 0,
) -> bool:
    """``default_layout_smem_fits`` with every other input read from ``config``
    (and the one-CTA K-split cluster's receive buffer,
    ``tcgen05_cluster_split_k_one_cta``)."""
    if tcgen05_cluster_split_k_one_cta(config):
        cluster_splits = tcgen05_cluster_split_k(config)
        extra_stage_bytes += tcgen05_cluster_split_k_exchange_smem_bytes(
            bm=bm, bn=bn, splits=cluster_splits, one_cta=True
        )
        if tcgen05_one_cta_cluster_split_k_config_thread_owned(
            config, bm=bm, bn=bn, splits=cluster_splits
        ):
            # Thread-owned direct store allocates no C staging ring in SMEM.
            c_stages = 0
            epi_subtile_n = None
    return default_layout_smem_fits(
        state,
        bm=bm,
        bn=bn,
        bk=bk,
        cluster_m=cluster_m,
        ab_stages=ab_stages,
        c_stages=c_stages,
        stage_rows=_store_lowering_stages_rows(config),
        epi_warps=epi_warps_knob(config),
        acc_stages=acc_stages_knob(config),
        aux_load_mode=aux_load_mode_knob(config),
        aux_stages=aux_stages_knob(config),
        epi_subtile_n=epi_subtile_n,
        epi_warp_groups=epi_warp_groups_knob(config),
        extra_stage_bytes=extra_stage_bytes,
        sched_stage_count=positive_int_knob(
            config, TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY, 1
        ),
        epilogue_layout=epilogue_layout_knob(config),
        shared_fanout=bool(state.epilogue_fanout_plans)
        and config.get(FANOUT_CONFIG_KEY, "off") == "shared",
        a_source_tmem=(
            config.get(TCGEN05_A_SOURCE_CONFIG_KEY) == TCGEN05_A_SOURCE_TMEM
        ),
    )


def _grouped_dynamic_deep_config_matches(config: dict[str, object]) -> bool:
    block_sizes = config.get("block_sizes")
    defaults: dict[str, object] = {
        "tcgen05_cluster_m": 1,
        "tcgen05_cluster_n": 1,
        "tcgen05_acc_stages": 2,
        "tcgen05_num_epi_warps": 4,
        TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: (
            Tcgen05PersistenceModel.STATIC_PERSISTENT.value
        ),
        TCGEN05_STRATEGY_CONFIG_KEY: Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value,
        TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY: Tcgen05LayoutStrategy.DEFAULT.value,
        TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY: 0,
        TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY: 0,
        TCGEN05_WARP_SPEC_STORE_WARPS_KEY: 0,
    }
    ab_stages = config.get("tcgen05_ab_stages")
    c_stages = config.get("tcgen05_c_stages", 2)
    return (
        type(ab_stages) is int
        and type(c_stages) is int
        and (ab_stages, c_stages) in TCGEN05_GROUPED_DYNAMIC_STAGE_TUPLES
        and config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) in TCGEN05_GROUPED_DYNAMIC_MODES
        and isinstance(block_sizes, list)
        and block_sizes[:3] == [128, 64, 64]
        and config.get("pid_type") == TCGEN05_TWO_CTA_SEED_PID_TYPE
        and all(
            config.get(key, expected) == expected for key, expected in defaults.items()
        )
        and all(config.get(key) is None for key in TCGEN05_LAYOUT_OVERRIDES_KEYS)
    )


def _grouped_worklist_immutable_smem(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    """Discount descriptor allocations only for a discovered pure D-shift.

    Codegen repeats the ownership, input-domain and bounded-output proofs
    before checking the resolved allocation against the physical capacity.
    """
    facts = state.grouped_worklist_smem_facts
    return (
        state.grouped_d_shift_supported
        and facts is not None
        and facts.device_split_sizes
        and config.get(TCGEN05_GROUPED_D_SHIFT_CONFIG_KEY) is True
        and config.get(TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY) is True
    )


def _grouped_worklist_nm_ab_config_matches(
    state: CuteTcgen05Config, config: dict[str, object], ab_stages: object
) -> bool:
    return _grouped_worklist_nm_ab_config_mismatch(state, config, ab_stages) is None


def grouped_worklist_nm_ring_exceeds_footprint(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    """Whether the N,M worklist ring of ``config`` takes more than its
    per-CTA footprint, the one judgment of a ring that depends on the
    device's shared memory and on the bind: the footprint counts the
    output's dtype and the device group tables
    (``grouped_worklist_smem_facts``), so an FP32 output of 16-bit operands
    holds a shallower ring than the operands alone suggest, and a bind of
    many groups may hold none.

    Normalization refuses such a ring of four stages or more by name
    (``TCGEN05_GROUPED_WORKLIST_NM_FOOTPRINT_MISMATCH``). A ring of three
    stages is the one it gives a config none of whose deeper rings it admits
    (``grouped_worklist_nm_repaired_ring``), and it does not judge that
    ring: the same footprint refuses it where its code is generated. Both
    are answered here, and the worklist heuristic ranks no candidate for
    which this holds (``_grouped_worklist_families_within_footprint``)."""
    return (
        _grouped_worklist_nm_ab_config_mismatch(
            state, config, config.get("tcgen05_ab_stages"), shallowest=3
        )
        == TCGEN05_GROUPED_WORKLIST_NM_FOOTPRINT_MISMATCH
    )


def grouped_worklist_nm_repaired_ring(
    state: CuteTcgen05Config, config: dict[str, object], ab_stages: int
) -> int:
    """The ring that normalization gives an N,M worklist ``config`` whose
    ring of ``ab_stages`` it does not admit, where it repairs one
    (``normalize_pre_pid_type``): the deepest ring it admits for the config,
    or three stages where it admits none."""
    return next(
        (
            depth
            for depth in range(ab_stages, 3, -1)
            if _grouped_worklist_nm_ab_config_matches(state, config, depth)
        ),
        3,
    )


def _grouped_worklist_nm_ab_config_mismatch(
    state: CuteTcgen05Config,
    config: dict[str, object],
    ab_stages: object,
    *,
    shallowest: int = 4,
) -> str | None:
    """Why ``config`` at ``ab_stages`` is not an admitted N,M worklist ring.

    ``None`` when it is: the worklist shape (a 256x128 logical tile with a
    resolvable MMA profile, ``tcgen05_cluster_n=1`` or the 4-CTA cluster of
    ``tcgen05_fallback_cluster``, two accumulator and C stages, at least
    four AB stages) whose exact per-CTA footprint
    (``tcgen05_grouped_worklist_smem_bytes``) fits the target capacity.
    The footprint bounds the ring's depth in both orientations, except that
    an N,M ring beside a statement of the kernel's own
    (``grouped_worklist_owns_every_write``), in a kernel without static
    shapes (``grouped_worklist_traced_strides_hold``) or in a kernel one of
    whose tensors is not proven to lie within the reach of its row indices,
    or that is not held (``cute_mma._held_bind_proven``)
    (``grouped_worklist_index_reach_proven``), or over a table of records
    whose store has the mask of its loads
    (``grouped_worklist_store_uses_load_mask``), stops at
    ``TCGEN05_GROUPED_WORKLIST_NM_BESIDE_MAX_AB_STAGES``, the depth it had.
    The shape, those four and the footprint are reported apart, so a
    rejected explicit config learns which one it missed.

    ``shallowest`` is the ring from which the shape is a worklist's: four in
    the envelope that normalization admits, and three for the footprint of
    the ring that normalization gives a config it admits no ring of
    (``grouped_worklist_nm_ring_exceeds_footprint``).
    """
    config_view = facts._matmul_config_view(state, config)
    if config_view is None:
        block_sizes = config.get("block_sizes")
        if (
            state.matmul_block_ids is not None
            or not isinstance(block_sizes, list)
            or len(block_sizes) != 3
        ):
            return TCGEN05_GROUPED_WORKLIST_NM_SHAPE_MISMATCH
        # Reviewed/AOT configs can be normalized by a standalone ConfigSpec
        # before compiler MMA analysis registers semantic block IDs.  That
        # schema is exactly the canonical [M, N, K] triple.  Real kernels
        # always use the registered semantic indices above, including when
        # their block-size order is permuted.
        config_view = (block_sizes, 0, 1, 2)
    block_sizes, m_index, n_index, k_index = config_view
    logical_k = block_sizes[k_index]
    if type(logical_k) is not int:
        return TCGEN05_GROUPED_WORKLIST_NM_SHAPE_MISMATCH
    block_k = physical_grouped_ab_k(config, logical_k)
    profile = resolve_tcgen05_grouped_worklist_mma_profile(
        config,
        block_k=block_k,
    )
    if not (
        type(ab_stages) is int
        and shallowest <= ab_stages <= TCGEN05_GROUPED_WORKLIST_MAX_AB_STAGES
        and profile is not None
        and config.get("tcgen05_cluster_n", 1)
        in (
            (1, 2)
            if config.get("tcgen05_grouped_worklist_orientation", "nm") == "mn"
            # (two column tiles per cluster under its pair fallback: the
            # same ring per CTA, ``repair._fallback_cluster_refusal``)
            or tcgen05_fallback_cluster_shape(config) is not None
            else (1,)
        )
        and config.get("tcgen05_acc_stages", 2) == 2
        and config.get("tcgen05_c_stages", 2)
        in (
            (2, 3, 4)
            if config.get("tcgen05_grouped_worklist_orientation", "nm") == "mn"
            else (2,)
        )
        and block_sizes[m_index] == state.grouped_carrier_bm
        and block_sizes[n_index] in (state.grouped_carrier_bn, 128)
    ):
        return TCGEN05_GROUPED_WORKLIST_NM_SHAPE_MISMATCH
    if (
        ab_stages > TCGEN05_GROUPED_WORKLIST_NM_BESIDE_MAX_AB_STAGES
        and config.get("tcgen05_grouped_worklist_orientation", "nm") != "mn"
    ):
        if not state.grouped_worklist_owns_every_write:
            return TCGEN05_GROUPED_WORKLIST_NM_BESIDE_MISMATCH
        if not state.grouped_worklist_traced_strides_hold:
            return TCGEN05_GROUPED_WORKLIST_NM_STATIC_SHAPES_MISMATCH
        if not state.grouped_worklist_index_reach_proven:
            return TCGEN05_GROUPED_WORKLIST_NM_INDEX_REACH_MISMATCH
        if state.grouped_worklist_store_uses_load_mask:
            return TCGEN05_GROUPED_WORKLIST_NM_MASKED_STORE_MISMATCH
    constraints = state.ab_stages_three_search_constraints
    if constraints is None:
        # Fixed configs can be normalized before their input device is known.
        # CuTe MMA selection applies the real target's SMEM limit at codegen.
        return None
    target_capacity_bytes = (
        constraints.per_cta_smem_budget_bytes
        + TCGEN05_AB_STAGES_THREE_RESERVED_SMEM_BYTES
    )
    smem_facts = state.grouped_worklist_smem_facts
    if smem_facts is None:
        # Compiler-owned seeds register scheduler-specific allocation facts
        # and are rejected here when their exact footprint is too large.  An
        # explicit config may be normalized without a discovered worklist
        # contract, so those facts can legitimately be absent. Admit only when the
        # physical AB ring itself fits the raw target capacity, then defer
        # scheduler/mailbox allocations to the resolved worklist codegen
        # check.  That check proves the single grouped matmul and computes
        # its exact footprint before emitting any allocations.
        required_ab_bytes = tcgen05_ab_smem_bytes_per_cta(
            bm=profile.mma_m,
            bn=profile.mma_n,
            bk=cast("int", block_k),
            dtype_bytes=constraints.dtype_bytes,
            ab_stages=ab_stages,
            cluster_m=profile.cluster_m,
        )
        if required_ab_bytes <= target_capacity_bytes:
            return None
        return TCGEN05_GROUPED_WORKLIST_NM_FOOTPRINT_MISMATCH
    sched_stage_count = config.get(TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY, 1)
    if type(sched_stage_count) is not int or sched_stage_count <= 0:
        return TCGEN05_GROUPED_WORKLIST_NM_SHAPE_MISMATCH
    physical_bm, physical_bn = profile.mma_m, profile.mma_n
    # The generic AB search budget reserves 28 KiB, which is deliberately
    # conservative for general matmuls but would reject the valid
    # BK64/source-224/AB7 worklist at B200's exact 227-KiB cap. Reconstruct
    # the raw target cap and apply the same conservative worklist upper bound
    # across scheduler modes as codegen.
    overrides = layout_overrides_from_config(config)
    epi_tile_shape = (
        (overrides.epi_tile_m, overrides.epi_tile_n)
        if overrides.epi_tile_m is not None and overrides.epi_tile_n is not None
        else None
    )
    immutable_tensormaps = _grouped_worklist_immutable_smem(state, config)
    orient_str = str(config.get("tcgen05_grouped_worklist_orientation", "nm"))
    is_wide_n = orient_str == "mn" and physical_bn == 512
    smem_bn = 256 if is_wide_n else physical_bn
    smem_n_subtiles = 2 if is_wide_n else 1
    grouped_a_coop = (
        orient_str == "mn"
        and config.get(TCGEN05_GROUPED_A_PRODUCER_CONFIG_KEY)
        == TCGEN05_GROUPED_A_PRODUCER_LDST
        and profile.cluster_m == 2
        and config.get("tcgen05_cluster_n", 1) == 2
        and physical_bm == 256
        and block_k == 64
        and not state.grouped_dual_b
    )
    decoupled_a_pipeline = (
        orient_str == "mn"
        and config.get(TCGEN05_GROUPED_A_PRODUCER_CONFIG_KEY)
        == TCGEN05_GROUPED_A_PRODUCER_CPASYNC
        and profile.cluster_m == 2
        and config.get("tcgen05_cluster_n", 1) == 1
        and not grouped_a_coop
    )
    has_sched_warp = (
        config.get(TCGEN05_STRATEGY_CONFIG_KEY)
        == Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
    )
    cta_rows = physical_bm // profile.cluster_m
    pre_rows_cta_rows = (
        cta_rows
        if (
            decoupled_a_pipeline
            and has_sched_warp
            and sched_stage_count >= 2
            and cta_rows % 32 == 0
        )
        else 0
    )
    required_bytes = tcgen05_grouped_worklist_smem_bytes(
        group_count=smem_facts.group_count,
        device_split_sizes=smem_facts.device_split_sizes,
        sched_stage_count=sched_stage_count,
        bm=physical_bm,
        bn=smem_bn,
        bk=cast("int", block_k),
        dtype_bytes=constraints.dtype_bytes,
        output_dtype_bytes=smem_facts.output_dtype_bytes,
        ab_stages=ab_stages,
        acc_stages=2,
        c_stages=cast("int", config.get("tcgen05_c_stages", 2)),
        cluster_m=profile.cluster_m,
        orientation=orient_str,
        epi_tile_shape=epi_tile_shape,
        immutable_ab_tensormaps=immutable_tensormaps,
        immutable_d_tensormap=immutable_tensormaps,
        output_staging=smem_facts.output_staging,
        mailbox_clc=(
            config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
            == Tcgen05PersistenceModel.CLC_PERSISTENT.value
        ),
        grouped_dual_b=state.grouped_dual_b,
        n_subtile_count=smem_n_subtiles,
        grouped_a_coop=grouped_a_coop,
        decoupled_a_pipeline=decoupled_a_pipeline,
        pre_rows_cta_rows=pre_rows_cta_rows,
        a_alignment=(
            1024
            if orient_str == "mn"
            and (state.grouped_a_gather_required or state.grouped_a_prologue_required)
            else 128
        ),
        b_alignment=(
            1024
            if orient_str != "mn"
            and (state.grouped_a_gather_required or state.grouped_a_prologue_required)
            else 128
        ),
    )
    if required_bytes <= target_capacity_bytes:
        return None
    return TCGEN05_GROUPED_WORKLIST_NM_FOOTPRINT_MISMATCH


def grouped_dynamic_stages_fit_for_target(
    state: CuteTcgen05Config,
    *,
    dtype_bytes: int,
    output_dtype_bytes: int,
    device: torch.device,
    bm: int,
    bn: int,
    bk: int,
    cluster_m: int,
    ab_stages: int,
    c_stages: int,
) -> bool:
    if dtype_bytes != 2 or output_dtype_bytes <= 0:
        return False
    if (bm, bn, bk, cluster_m) != (128, 64, 64, 1):
        return False
    if (ab_stages, c_stages) not in TCGEN05_GROUPED_DYNAMIC_STAGE_TUPLES:
        return False
    cap_bytes = target_facts.per_cta_smem_capacity_bytes(device)
    if cap_bytes <= 0:
        return False
    elem_width = output_dtype_bytes * 8
    epi_tile_m, epi_tile_n = tcgen05_default_epilogue_tile_size(
        bm,
        bn,
        elem_width_d=elem_width,
        elem_width_c=None,
    )
    ab_bytes = tcgen05_ab_smem_bytes_per_cta(
        bm=bm,
        bn=bn,
        bk=bk,
        dtype_bytes=dtype_bytes,
        ab_stages=ab_stages,
        cluster_m=cluster_m,
    )
    c_bytes = tcgen05_c_smem_bytes_per_cta(
        epi_tile_m=epi_tile_m,
        epi_tile_n=epi_tile_n,
        dtype_bytes=output_dtype_bytes,
        c_stages=c_stages,
    )
    return ab_bytes + c_bytes + TCGEN05_GROUPED_DYNAMIC_RESERVED_SMEM_BYTES <= cap_bytes


def epilogue_subtile(
    state: CuteTcgen05Config,
    *,
    bm: int,
    bn: int,
    cluster_m: int,
    stage_rows: bool,
    epi_subtile_n: int | None = None,
    c_stages: int,
    aux_load_mode: str = TCGEN05_AUX_LOAD_MODE_SIMT,
) -> tuple[int, int]:
    """The C subtile ``(m, n)`` the role-local TMA-store epilogue renders.

    The matmul plan's choice (``cute_mma``): a configured subtile
    (``tcgen05_epi_subtile_n``, the explicit-tile path: ``(per-CTA M,
    n)``) wins; then the plan's (128, 32) for promoted 16-bit rows that
    are staged, or for a plain 16-bit store on the 192- or 256-wide
    two-CTA tile (``tcgen05_plain_narrow_subtile``: one output store and no
    auxiliary operand), or for a static-full row-major 16-bit epilogue reading
    two or more auxiliary operands outside producer-warp TMA staging
    (``tcgen05_multi_aux_subtile``) -- other two-output or single-aux
    epilogues keep CuTe's with-source (128, 64) subtile there, 64 KiB of C
    rings for two outputs, and an
    M-paired 512-row tile with ``c_stages <= 2`` also keeps (128, 64); the
    plan also asks for a single store over static full tiles, or over whole
    N and K tiles whose partial last M tile the TMA store clips); otherwise
    CuTe's with-source rule at the output width, sized for a 32-bit output
    without store facts.
    """
    constraints = state.ab_stages_three_search_constraints
    rowvec_facts = state.rowvec_aux_facts
    if epi_subtile_n is not None:
        return (
            tcgen05_epilogue_subtile_m(bm=bm, is_two_cta=cluster_m in (2, 4)),
            epi_subtile_n,
        )
    out_bits = 32 if rowvec_facts is None else rowvec_facts.output_itemsize * 8
    extents = state.matmul_compile_time_static_extents
    multi_aux_narrow = (
        rowvec_facts is not None
        and constraints is not None
        and rowvec_facts.output_itemsize == 2
        and rowvec_facts.multi_aux_operands
        and not rowvec_facts.output_column_major
        and aux_load_mode != TCGEN05_AUX_LOAD_MODE_TMA
        and cluster_m in (2, 4)
        and state.grouped_worklist_smem_facts is None
        and not state.grouped_row_union_eligible
        and extents is not None
        and isinstance(extents[0], int)
        and isinstance(extents[1], int)
        and extents[0] % bm == 0
        and extents[1] % bn == 0
        and tcgen05_explicit_epilogue_tile_supported(
            is_two_cta=True,
            bm=bm,
            bn=bn,
            tile_shape=(128, 32, 32),
        )
    )
    narrow_subtile = (
        multi_aux_narrow
        or (
            rowvec_facts is not None
            and constraints is not None
            and rowvec_facts.output_itemsize == 2
            and (
                stage_rows
                and rowvec_facts.output_count == 1
                and bool(rowvec_facts.rows)
                and all(row.promoted and row.stageable for row in rowvec_facts.rows)
            )
            and tcgen05_explicit_epilogue_tile_supported(
                is_two_cta=cluster_m in (2, 4),
                bm=bm,
                bn=bn,
                tile_shape=(128, 32, 32),
            )
        )
        or (
            not tcgen05_m_pair_keeps_wide_epilogue_subtile(bm=bm, c_stages=c_stages)
            and facts._plain_narrow_subtile_facts(
                state, bm=bm, bn=bn, cluster_m=cluster_m
            )
        )
    )
    if narrow_subtile:
        return 128, 32
    return tcgen05_default_epilogue_tile_size(
        bm, bn, elem_width_d=out_bits, elem_width_c=out_bits
    )


def epilogue_subtile_count(
    state: CuteTcgen05Config, config: dict[str, object], *, region: int | None = None
) -> int | None:
    """Epilogue subtiles of one CTA tile (the subtile loop's trip count).

    ``None`` where the per-CTA rows do not partition into the plan's
    subtile (the bm=128 CtaGroup.TWO family's permuted per-CTA tile, or a
    config without a block view).  ``region`` names the GEMM launch of a
    materialized chain.
    """
    view = facts._matmul_config_view(state, config, region=region)
    if view is None:
        return None
    blocks, mi, ni, _ki = view
    bm, bn = blocks[mi], blocks[ni]
    cluster_m = config.get("tcgen05_cluster_m", 1)
    if not (
        type(bm) is int
        and type(bn) is int
        and type(cluster_m) is int
        and bm > 0
        and bn > 0
        and cluster_m in (1, 2)
    ):
        return None
    epi_tile_m, epi_tile_n = epilogue_subtile(
        state,
        bm=bm,
        bn=bn,
        cluster_m=cluster_m,
        stage_rows=_store_lowering_stages_rows(config),
        epi_subtile_n=epi_subtile_n_knob(config),
        c_stages=non_bool_int_knob(config, "tcgen05_c_stages", 2),
        aux_load_mode=aux_load_mode_knob(config),
    )
    rows = (
        bm // 2
        if facts._config_is_two_cta_mma(state, config, bm=bm, cluster_m=cluster_m)
        else bm
    )
    if rows % epi_tile_m or bn % epi_tile_n:
        return None
    return (rows // epi_tile_m) * (bn // epi_tile_n)


def aux_fragment_itemsize(rowvec_facts: Tcgen05RowvecAuxFacts) -> int:
    """Element size an exact-shape auxiliary fragment is priced at in the
    register budgets (the hoist, the prefetch ring): the widest of the
    output and the operands, so an FP32 residual of a BF16 output is not
    priced at half its registers."""
    return max((rowvec_facts.output_itemsize, *rowvec_facts.exact_aux_itemsizes))


def aux_prefetch_depth_limit(
    state: CuteTcgen05Config, config: dict[str, object], *, region: int | None = None
) -> int | None:
    """Deepest auxiliary prefetch ring the register budget admits.

    ``(d + 1)`` subtile fragments of the config's epilogue subtile per
    thread within ``TCGEN05_AUX_FRAGMENT_HOIST_MAX_BYTES_PER_THREAD``,
    at most one less than the subtiles each epilogue warp group walks
    (a ring that reaches the group's last subtile is the whole-fragment
    hoist) and the knob's ceiling. ``None`` without store facts or a
    known subtile count.  On a materialized chain: the shallowest limit
    over the GEMM launches with an exact-shape auxiliary operand.
    """
    if region is None and state.materialized_matmul_block_ids:
        limits = [
            aux_prefetch_depth_limit(state, launch, region=launch_region)
            for launch_region, launch in facts.chain_launches(
                state, config, aux_only=True
            )
        ]
        if not limits or any(limit is None for limit in limits):
            return None
        return min(cast("list[int]", limits))
    rowvec_facts = state.rowvec_aux_facts
    count = epilogue_subtile_count(state, config, region=region)
    view = facts._matmul_config_view(state, config, region=region)
    if rowvec_facts is None or count is None or view is None:
        return None
    blocks, mi, ni, _ki = view
    bm, bn = cast("int", blocks[mi]), cast("int", blocks[ni])
    cluster_m = cast("int", config.get("tcgen05_cluster_m", 1))
    epi_tile_m, epi_tile_n = epilogue_subtile(
        state,
        bm=bm,
        bn=bn,
        cluster_m=cluster_m,
        stage_rows=_store_lowering_stages_rows(config),
        epi_subtile_n=epi_subtile_n_knob(config),
        c_stages=non_bool_int_knob(config, "tcgen05_c_stages", 2),
        aux_load_mode=aux_load_mode_knob(config),
    )
    per_subtile = tcgen05_aux_subtile_fragment_bytes_per_thread(
        epi_tile_m=epi_tile_m,
        epi_tile_n=epi_tile_n,
        itemsize=aux_fragment_itemsize(rowvec_facts),
    )
    groups = epi_warp_groups_knob(config)
    local_count = -(-count // groups)
    return max(
        0,
        min(
            TCGEN05_AUX_FRAGMENT_HOIST_MAX_BYTES_PER_THREAD // per_subtile - 1,
            local_count - 1,
            TCGEN05_AUX_PREFETCH_MAX_SUBTILES,
        ),
    )


def _store_lowering_stages_rows(config: dict[str, object]) -> bool:
    """Whether the store lowering stages ``pre_acc_wait`` rows for ``config``.

    The C-input strategy is excluded: with a productive C-input warp the
    epilogue renders the plain (128, 64) subtile and no row stage (the
    row-vector C-input seed compiles to its rings plus the fixed
    overhead, 165 068 B with a promoted bias row), so the stage model
    does not apply there.
    """
    placement = config.get(TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY)
    return placement == TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT and not config.get(
        TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY
    )


def _get_dtype_ab_stages_hard_cap(dtype_bytes: int) -> int:
    """Get hardware-validated maximum ab_stages for a dtype.

    The maximum practical ab_stages depends on dtype size because
    smaller dtypes fit more pipeline stages in the same SMEM budget:
    - FP8 (1 byte): 12 stages - validated on B200, fits 2x bf16
    - FP16/BF16 (2 bytes): 12 stages - the per-CTA SMEM budget decides
      (256x256x64 two-CTA fits 6, 256x64x64 two-CTA fits 9)
    - FP32 run as tf32 (4 bytes): 12 stages - the budget decides as for
      16-bit operands: a 32-deep fp32 K step stages the bytes of a 64-deep
      16-bit one, so the 256x256 pair fits six 32-deep stages (cuBLAS's
      tf32 ``256x256x32 ... 2sm`` tile) where the cap of 3 stopped it at
      three 64-deep ones holding the same 192 KiB. GB300, tf32
      16384x768x3072 with b K-major, in CUDA graphs over cold inputs, of
      cuBLAS: 256x256x64 x 3 0.999-1.002, 256x256x32 x 6 1.005-1.013
      (back to back at the shared clock: 0.958-0.973 -> 1.011-1.017)
    - larger: 3 stages

    Args:
        dtype_bytes: Size of data type in bytes

    Returns:
        Maximum ab_stages for this dtype, or 0 if invalid
    """
    if dtype_bytes <= 0:
        return 0
    if dtype_bytes == 1:  # FP8
        return 12
    if dtype_bytes in (2, 4):  # FP16/BF16, FP32 (tf32)
        return 12
    return 3


def max_ab_stages_that_fit(
    state: CuteTcgen05Config,
    *,
    bm: int,
    bn: int,
    bk: int,
    cluster_m: int,
    cluster_n: int = 1,
    hard_cap: int | None = None,
    split_k_cluster_splits: int = 1,
    a_source_tmem: bool = False,
    c_stages: int = 2,
    ctas_per_sm: int = 1,
    configured_epi_subtile_n: int | None = None,
    epi_layout_override: bool = False,
) -> int:
    """Compute maximum ab_stages that fits in per-CTA SMEM budget.

    Mirrors CUTLASS's ``_compute_stages``: fill SMEM with as many AB
    pipeline stages as fit the hardware budget. Uses direct calculation
    since SMEM usage scales linearly with ab_stages.

    For FP8 (1-byte operands), this enables ~2x deeper staging than
    BF16 (2-byte), which is critical for hiding K-loop TMA latency
    in compute-bound kernels.

    Args:
        bm: Block size in M dimension
        bn: Block size in N dimension
        bk: Block size in K dimension
        cluster_m: CTA cluster size (1 or 2)
        hard_cap: Optional maximum stages override. If None, uses the
            dtype-specific default (``_get_dtype_ab_stages_hard_cap``: 12
            for FP8, FP16/BF16 and FP32 run as tf32, 3 for wider dtypes)

    Returns:
        Maximum valid ab_stages in [1, hard_cap], or 0 if constraints
        are unknown or configuration is invalid (e.g., ab_stages=1
        doesn't fit budget).

    Example (GB300's per-CTA budget):
        >>> # FP8 256x256x64 cluster_m=2
        >>> smem.max_ab_stages_that_fit(state, bm=256, bn=256, bk=64, cluster_m=2)
        12  # FP8 fits the cap of 12 stages

        >>> # BF16 same tile (2x larger per stage)
        >>> smem.max_ab_stages_that_fit(state, bm=256, bn=256, bk=64, cluster_m=2)
        6  # BF16 fits 6 stages, as FP32 does at bk=32
    """
    bn = stacked_bn(state, bn)
    constraints = state.ab_stages_three_search_constraints
    if constraints is None or bm <= 0 or bn <= 0 or bk <= 0:
        return 0
    if cluster_m not in (1, 2, 4):
        return 0

    # Calculate SMEM cost for ab_stages=1 (baseline); stacked_bn above already
    # scales bn by member_count / dual_b_count, while swapped dual-B stages two
    # A tiles (Wg and Wu) alongside one shared B tile (X^T).
    ab_bm = stacked_ab_bm(state, bm)
    bytes_per_stage = tcgen05_ab_smem_bytes_per_cta(
        bm=ab_bm,
        bn=bn,
        bk=bk,
        dtype_bytes=constraints.dtype_bytes,
        ab_stages=1,
        cluster_m=cluster_m,
    )
    budget_bytes = constraints.per_cta_smem_budget_bytes
    if ctas_per_sm > 1:
        smem_capacity = (
            constraints.per_cta_smem_budget_bytes
            + TCGEN05_AB_STAGES_THREE_RESERVED_SMEM_BYTES
        )
        # Account for 1 KiB per-CTA driver SMEM reservation on each extra
        # resident CTA and any C-ring stages beyond the baseline 2.
        per_cta_cap = (smem_capacity - (ctas_per_sm - 1) * 1024) // ctas_per_sm
        out_elem_bytes = constraints.output_dtype_bytes or constraints.dtype_bytes
        extra_c_bytes = (
            max(0, c_stages - 2) * min(bm, 128) * min(bn, 32) * out_elem_bytes
        )
        budget_bytes = (
            per_cta_cap - TCGEN05_AB_STAGES_THREE_RESERVED_SMEM_BYTES - extra_c_bytes
        )
    if split_k_cluster_splits > 1:
        budget_bytes -= tcgen05_cluster_split_k_exchange_smem_bytes(
            bm=bm,
            bn=bn,
            splits=split_k_cluster_splits,
            one_cta=(cluster_m == 1),
        )
    if state.prologue_active or state.a_side_k_reduction:
        coop_n = prologue_coop_n_for_shape(
            can_coop_n2=(
                state.prologue_can_coop_n2
                and not a_source_tmem
                and not state.a_side_k_reduction
            ),
            is_two_cta=cluster_m == 2,
            cluster_m=cluster_m,
            cluster_n=cluster_n,
            bm=bm,
            bk=bk,
            bn=bn,
            fixed_k=state.prologue_fixed_k,
        )
        extra_per_stage, align_slack = prologue_stage_and_align_smem_bytes(
            prologue_active=True,
            prologue_side=state.prologue_side or "A",
            prologue_raw_mode=state.prologue_raw_mode,
            prologue_raw_itemsize=state.prologue_raw_itemsize,
            prologue_is_packed_int4=state.prologue_is_packed_int4,
            prologue_side_2d_modes=state.prologue_side_2d_modes,
            prologue_side_2d_itemsizes=state.prologue_side_2d_itemsizes,
            prologue_side_2d_sides=state.prologue_side_2d_sides,
            input_dtype_bytes=constraints.dtype_bytes,
            bm=bm,
            bn=bn,
            bk=bk,
            cluster_m=cluster_m,
            coop_n=coop_n,
            a_source_tmem=a_source_tmem,
            a_prologue_k_vec_count=state.a_prologue_k_vec_count,
        )
        bytes_per_stage += extra_per_stage
        # Reserve alignment slack + prologue/TMEM-A mbarriers up to max stage
        # count (16) + side K-reduction sStats / mbarriers when active.
        budget_bytes -= (
            align_slack
            + prologue_mbar_smem_bytes(16, coop_n=coop_n, a_source_tmem=a_source_tmem)
            + side_k_extra_smem_bytes(
                a_side_k_reduction=state.a_side_k_reduction,
                a_side_k_reduction_with_prologue=state.a_side_k_reduction_with_prologue,
                term_count=state.a_side_k_reduction_term_count,
                post_count=state.a_side_k_reduction_post_count,
                bm=bm,
                cluster_m=cluster_m,
                acc_stages=2,
                a_source_tmem=a_source_tmem,
            )
        )
    if state.dual_b_count > 1:
        epi_m = bm // 2 if cluster_m == 2 else bm
        out_elem_bytes = constraints.output_dtype_bytes or constraints.dtype_bytes
        pre_elem_bytes = state.dual_b_preact_dtype_bytes or out_elem_bytes
        # Base per_cta_smem_budget_bytes already reserves a (128, 32, 2) sD
        # buffer; charge any dual-B epilogue SMEM (sD, sPre/sPre1, bm=128
        # sXchg) that exceeds that reservation. Swapped dual-B writes directly
        # via transposed SIMT store with zero epilogue SMEM.
        base_epi_bytes = 128 * 32 * 2 * out_elem_bytes
        actual_epi_bytes = (
            0
            if (state.dual_b_interleaved_only or state.swap_ab)
            else (epi_m * 32 * 2 * out_elem_bytes)
        )
        if state.dual_b_has_preact and not state.swap_ab:
            actual_epi_bytes += epi_m * 64 * 2 * pre_elem_bytes
        if cluster_m == 2 and bm == 128 and not state.swap_ab:
            actual_epi_bytes += 2 * 64 * (16 + 4) * 4
        if state.swap_ab:
            # The fixed 28 KiB reservation budgets a BF16-sized sD (16 KiB);
            # add back only that fixed share so FP32 outputs cannot exceed
            # device SMEM capacity.
            budget_bytes += 128 * 32 * 2 * 2
        else:
            budget_bytes -= max(0, actual_epi_bytes - base_epi_bytes)

    # Edge cases: invalid calculation or even ab_stages=1 doesn't fit
    if bytes_per_stage <= 0 or budget_bytes <= 0:
        return 0
    if bytes_per_stage > budget_bytes:
        return 0

    # Direct calculation: SMEM usage scales linearly with ab_stages
    # Solve: N * bytes_per_stage <= budget
    max_from_budget = budget_bytes // bytes_per_stage

    # Apply hard cap (dtype-specific default if not provided)
    if hard_cap is None:
        hard_cap = _get_dtype_ab_stages_hard_cap(constraints.dtype_bytes)

    # Return clamped value: at least 1, at most hard_cap or budget limit.
    # For TMEM-A / side K-reductions (which add staged k_vecs / sStats and
    # epilogue rowvecs beside 1024-byte-aligned sD), cross-check against the
    # exact pipeline SMEM model.
    cap = max(1, min(max_from_budget, hard_cap))
    # Widening stores can also exceed the default reserve. For example,
    # make_smem_layout_epi(Float64, ..., (128, 64), 2) needs 128 KiB
    # before the first AB stage, including in a flat split-K kernel.
    if state.pipeline_smem_facts is not None and (
        a_source_tmem
        or state.a_side_k_reduction
        or state.pipeline_smem_facts.output_dtype_bytes > torch.float32.itemsize
    ):
        facts = state.pipeline_smem_facts
        # ``paired_pipeline_tile_modeled`` / ``one_cta_pipeline_tile_modeled``
        # model ``c_stages in (2, 4)``: price ``c_stages=3`` conservatively as
        # 4 (never under-pricing a 3rd stage) and ``c_stages=1`` as 2 (never
        # skipping the exact cross-check).
        priced_c_stages = 4 if c_stages > 2 else 2
        if cluster_m == 2 and paired_pipeline_tile_modeled(
            bm=bm, bn=bn, bk=bk, c_stages=priced_c_stages, acc_stages=2
        ):
            ext_s = state.matmul_compile_time_static_extents
            whole_k = (
                ext_s is not None and isinstance(ext_s[2], int) and ext_s[2] % bk == 0
            )
            whole_n = (
                ext_s is not None and isinstance(ext_s[1], int) and ext_s[1] % bn == 0
            )
            whole_m = (
                ext_s is not None and isinstance(ext_s[0], int) and ext_s[0] % bm == 0
            )
            n_aux_total = len(facts.rows) + len(facts.exact_aux_itemsizes)
            plain_narrow_ok = (
                not facts.has_auxiliary_loads
                and facts.output_count == 1
                and whole_k
                and whole_n
                and bn in TCGEN05_PLAIN_NARROW_SUBTILE_BLOCK_NS
            )
            multi_aux_narrow_ok = (
                n_aux_total >= 2
                and not facts.ring_aux_itemsizes
                and whole_m
                and whole_n
                and bn in TCGEN05_PLAIN_NARROW_SUBTILE_BLOCK_NS
            )
            inferred_epi_subtile_n = (
                TCGEN05_PLAIN_NARROW_SUBTILE_N
                if (
                    bm == 256
                    and not facts.output_column_major
                    and facts.input_dtype_bytes == 2
                    and facts.output_dtype_bytes == 2
                    and (plain_narrow_ok or multi_aux_narrow_ok)
                )
                else None
            )
            if epi_layout_override:
                epi_subtile_n: int | None = None
            elif configured_epi_subtile_n is not None:
                if inferred_epi_subtile_n is not None:
                    default_epi_n = inferred_epi_subtile_n
                else:
                    _, default_epi_n = tcgen05_priced_epilogue_tile(
                        bm=bm,
                        bn=bn // 2 if bn > 256 else bn,
                        output_dtype_bytes=facts.output_dtype_bytes,
                        output_column_major=facts.output_column_major,
                    )
                epi_subtile_n = max(configured_epi_subtile_n, default_epi_n)
            else:
                epi_subtile_n = inferred_epi_subtile_n
            while (
                cap > 1
                and pipeline_smem_bytes(
                    facts,
                    bm=bm,
                    bn=bn,
                    bk=bk,
                    ab_stages=cap,
                    c_stages=priced_c_stages,
                    acc_stages=2,
                    epi_subtile_n=epi_subtile_n,
                    cluster_n=cluster_n,
                    a_source_tmem=a_source_tmem,
                )
                > facts.capacity_bytes
            ):
                cap -= 1
        elif cluster_m == 1 and one_cta_pipeline_tile_modeled(
            bm=bm, bn=bn, bk=bk, c_stages=priced_c_stages, acc_stages=2
        ):
            one_cta_cap = (
                (facts.capacity_bytes - (ctas_per_sm - 1) * 1024) // ctas_per_sm
                if ctas_per_sm > 1
                else facts.capacity_bytes
            )
            while (
                cap > 1
                and one_cta_pipeline_smem_bytes(
                    facts,
                    bm=bm,
                    bn=bn,
                    bk=bk,
                    ab_stages=cap,
                    c_stages=priced_c_stages,
                    acc_stages=2,
                    a_source_tmem=a_source_tmem,
                )
                > one_cta_cap
            ):
                cap -= 1
    return cap


def pair_ab_stage_fit(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    bm: int,
    bn: int,
    bk: int,
    cluster_m: int,
) -> int:
    """Deepest AB ring of an explicit CTA pair: the pair's complete
    allocation proof, which the direct-entry validator enforces
    (``_paired_pipeline_stage_limit``), and the coarse per-stage model
    (``max_ab_stages_that_fit``) where the proof does not apply. The
    coarse model leaves a stage of the 128x128 pair unused: bf16
    1000x1024x4096 runs 13 stages at 8.3 us, 12 at 8.5."""
    proof = _paired_pipeline_stage_limit(state, config)
    if proof is not None:
        return proof
    return max_ab_stages_that_fit(
        state,
        bm=bm,
        bn=bn,
        bk=bk,
        cluster_m=cluster_m,
        cluster_n=cast("int", config.get("tcgen05_cluster_n", 1)),
        a_source_tmem=(
            config.get(TCGEN05_A_SOURCE_CONFIG_KEY) == TCGEN05_A_SOURCE_TMEM
        ),
    )


def _arena_prices_plain_config(
    state: CuteTcgen05Config, config: Mapping[str, object]
) -> bool:
    """Whether ``config`` is a kernel whose whole SMEM arena the
    DEFAULT-layout model prices from the config alone
    (``default_layout_smem_bytes``, exact for the measured plain kernels):
    one GEMM without an auxiliary operand, storing one output through the
    TMA store's C ring on the plan's own epilogue tile. A direct store, an
    explicit epilogue tile, a K split, the grouped and aligned-N families
    and a materialized chain allocate otherwise or are priced elsewhere.
    So do the forms the model was not measured on: a members loop and a
    dual-B product (stacked tiles, ``stacked_bn``, and their own epilogue
    buffers), a swapped product, sequential K parts, a widened tile
    (``tcgen05/tile_factor.py``), reduction sinks and staged epilogues, a
    one-stage C ring, whose last tile ``cute_mma`` may stage in the
    drained A ring (``tcgen05_last_tile_staging``), and an operand prologue
    or a side K-reduction, whose raw stages, barriers and statistics
    ``max_ab_stages_that_fit`` prices."""
    constraints = state.ab_stages_three_search_constraints
    return (
        constraints is not None
        and constraints.output_stores == 1
        and not state.aux_kernel_detected
        and not state.prologue_active
        and not state.materialized_matmul_block_ids
        and state.member_count <= 1
        and state.dual_b_count <= 1
        and not state.swap_ab
        and config.get(TCGEN05_SWAP_AB_CONFIG_KEY) is not True
        and state.k_parts_count <= 1
        and state.tile_factor is None
        and not state.has_col_reduction_sink
        and not state.staged_epilogue
        and config.get("tcgen05_c_stages", 2) != 1
        and config.get(
            TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY, Tcgen05LayoutStrategy.DEFAULT.value
        )
        == Tcgen05LayoutStrategy.DEFAULT.value
        and all(config.get(key) is None for key in TCGEN05_LAYOUT_OVERRIDES_KEYS)
        and config.get(TCGEN05_C_STORE_MODE_CONFIG_KEY, TCGEN05_C_STORE_MODE_NORMAL)
        == TCGEN05_C_STORE_MODE_NORMAL
        and config.get(TCGEN05_SPLIT_K_CONFIG_KEY, 1) == 1
        and not config.get(WORKSPACE_KEY)
        and not config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
        and not config.get(TILE_N_KEY)
    )


def _renders_requested_cluster(
    state: CuteTcgen05Config, *, bm: int, cluster_m: int
) -> bool:
    """Whether codegen keeps ``cluster_m`` CTAs on a ``bm``-row tile.

    It renders one CTA for a tile under 128 rows and, off the CtaGroup.TWO
    pair, for a cluster that M holds too few tiles for (``cute_mma``'s
    cluster demotion); a stage of that CTA holds the whole operand tile,
    twice the bytes the cluster's price assumes.  The pair's exemption is
    not read here: a ring priced at half the bytes is not deepened on a tile
    that can render with all of them.
    """
    if cluster_m <= 1:
        return True
    return bm >= 128 and all(
        fact.static_m is not None and fact.static_m // bm >= cluster_m
        for fact in state.config_spec.matmul_facts
    )


def config_ab_stage_fit(
    state: CuteTcgen05Config,
    config: Mapping[str, object],
    *,
    bm: int,
    bn: int,
    bk: int,
    cluster_m: int,
    cluster_n: int = 1,
    a_source_tmem: bool = False,
    split_k_cluster_splits: int = 1,
) -> int:
    """Deepest AB ring of ``config``'s tile where no pipeline proof applies:
    the AB-only fit (``max_ab_stages_that_fit``, which reads ``cluster_n``,
    ``a_source_tmem`` and ``split_k_cluster_splits`` for a kernel with an
    operand prologue), and for a plain kernel
    (``_arena_prices_plain_config``) every deeper ring the modelled arena
    still holds beside the config's own C ring (``_config_arena_fits``),
    on a tile that renders with the cluster it is priced at
    (``_renders_requested_cluster``): one CTA or the CTA pair that runs
    the pair MMA (``facts._config_is_two_cta_mma``; a two-CTA cluster off
    it, such as a 16-bit 128-row tile under ``tcgen05_cta_group="auto"``,
    runs CtaGroup.ONE with the whole operand tile in each CTA), on a tile
    of one
    MMA (an M- or N-paired 512 tile stages two subtiles a work tile, and
    the 4-CTA ``tcgen05_cluster_m`` was not measured).

    The AB-only fit keeps a flat 28 KiB of the capacity for everything
    else (``TCGEN05_AB_STAGES_THREE_RESERVED_SMEM_BYTES``: the C stages,
    the mailboxes and the TMEM bookkeeping together, whatever the config's
    C ring). A shallow ring of small subtiles leaves part of that unused,
    and the difference can be a stage. The tf32
    256x64x32 pair stages 20 KiB per AB stage and 8 KiB per (128, 16) C
    stage: ten AB stages beside two C stages are 221 484 B of 232 448,
    where the AB-only fit stops at nine (ten are 204 800 B, 1 KiB over the
    203 776 it allows); beside four C stages nine remain the deepest. So
    does the 16-bit 256x64x64 pair. GB300, tf32 1024^3, one process,
    kernel time behind an L2 flush: nine AB stages with four or two C
    stages 7.49 and 7.52 us, ten with two 7.27 us (cuBLAS 7.96); by CUDA
    events around the call 12.62 -> 11.88 us (cuBLAS 13.02).

    Never shallower than the AB-only fit: a config that fit admits keeps
    its depth, and the gates that judge the C ring beside it
    (``repair._fix_c_stages_search_config``, ``c_stages_fits``) keep
    theirs.
    """
    fit = max_ab_stages_that_fit(
        state,
        bm=bm,
        bn=bn,
        bk=bk,
        cluster_m=cluster_m,
        cluster_n=cluster_n,
        a_source_tmem=a_source_tmem,
        split_k_cluster_splits=split_k_cluster_splits,
    )
    constraints = state.ab_stages_three_search_constraints
    c_stages = config.get("tcgen05_c_stages", 2)
    values = cast("dict[str, object]", config)
    if (
        fit <= 0
        or constraints is None
        or type(c_stages) is not int
        or c_stages <= 0
        or not _arena_prices_plain_config(state, config)
        or cluster_m not in (1, 2)
        or bm > TCGEN05_TWO_CTA_BLOCK_M
        or bn > TCGEN05_TWO_CTA_BLOCK_N
        or not _renders_requested_cluster(state, bm=bm, cluster_m=cluster_m)
        # A cluster off the pair MMA runs CtaGroup.ONE: each of its CTAs
        # holds the whole operand tile, which the cluster's price halves.
        or (
            cluster_m == 2
            and not facts._config_is_two_cta_mma(
                state, values, bm=bm, cluster_m=cluster_m
            )
        )
    ):
        return fit
    hard_cap = _get_dtype_ab_stages_hard_cap(constraints.dtype_bytes)
    while fit < hard_cap and _config_arena_fits(
        state,
        values,
        bm=bm,
        bn=bn,
        bk=bk,
        cluster_m=cluster_m,
        ab_stages=fit + 1,
        c_stages=c_stages,
        epi_subtile_n=epi_subtile_n_knob(values),
    ):
        fit += 1
    return fit


def epi_tma_ab_stage_limit(
    state: CuteTcgen05Config, config: dict[str, object]
) -> int | None:
    """Deepest AB ring that fits beside the epilogue-issued aux rings.

    An aligned-N config's plan, which prices its physical width
    (``dense_aligned_n_plan``); the paired pipeline's complete allocation
    proof where it applies (``_paired_pipeline_stage_limit``), otherwise the
    DEFAULT-layout arena
    model with the staged rings charged (``default_layout_smem_fits``).
    ``None`` where no SMEM budget is recorded (nothing is proved and the
    config is left alone, as for the other budget gates), and on a
    materialized chain, whose launches' rings the region budgets price
    beside the aux rings (``_materialized_paired_stage_limits``,
    ``_flat_region_ab_stage_limits``).
    """
    if state.materialized_matmul_block_ids:
        return None
    if config.get(TILE_N_KEY):
        # An aligned-N tile allocates its physical width, not the carrier
        # its block size names, and its plan prices the aux rings beside
        # the AB and C rings (``dense_aligned_n_plan``): bf16
        # 4096x4032x4096 with a bf16 residual on the 256x224 pair fits six
        # AB stages beside two aux stages, where the carrier's 256-wide
        # ring would fit five.
        plan = facts._dense_aligned_n_plan(state, config)
        return None if plan is None else plan.max_ab_stages
    limit = _paired_pipeline_stage_limit(state, config)
    if limit is not None:
        return limit
    view = facts._matmul_config_view(state, config)
    if view is None or state.ab_stages_three_search_constraints is None:
        return None
    blocks, mi, ni, ki = view
    bm, bn, bk = blocks[mi], blocks[ni], blocks[ki]
    cluster_m = config.get("tcgen05_cluster_m", 1)
    ab_stages = config.get("tcgen05_ab_stages", 2)
    c_stages = config.get("tcgen05_c_stages", 2)
    if not all(
        type(value) is int and value > 0
        for value in (bm, bn, bk, cluster_m, ab_stages, c_stages)
    ) or cluster_m not in (1, 2, 4):
        return None
    sched_stages = positive_int_knob(
        config, TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY, default=1
    )
    if (
        default_layout_smem_bytes(
            state,
            bm=cast("int", bm),
            bn=cast("int", bn),
            bk=cast("int", bk),
            cluster_m=cast("int", cluster_m),
            ab_stages=1,
            c_stages=cast("int", c_stages),
            stage_rows=_store_lowering_stages_rows(config),
            sched_stage_count=sched_stages,
            shared_fanout=bool(state.epilogue_fanout_plans)
            and config.get(FANOUT_CONFIG_KEY, "off") == "shared",
        )
        is None
    ):
        return None
    for stages in range(cast("int", ab_stages), 0, -1):
        if default_layout_smem_fits(
            state,
            bm=cast("int", bm),
            bn=cast("int", bn),
            bk=cast("int", bk),
            cluster_m=cast("int", cluster_m),
            ab_stages=stages,
            c_stages=cast("int", c_stages),
            stage_rows=_store_lowering_stages_rows(config),
            epi_warps=epi_warps_knob(config),
            acc_stages=acc_stages_knob(config),
            aux_load_mode=TCGEN05_AUX_LOAD_MODE_EPI_TMA,
            epilogue_layout=epilogue_layout_knob(config),
            aux_stages=aux_stages_knob(config),
            epi_subtile_n=epi_subtile_n_knob(config),
            epi_warp_groups=epi_warp_groups_knob(config),
            sched_stage_count=sched_stages,
            shared_fanout=bool(state.epilogue_fanout_plans)
            and config.get(FANOUT_CONFIG_KEY, "off") == "shared",
        ):
            return stages
    return 0
