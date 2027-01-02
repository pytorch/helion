"""Seed configs of the tcgen05 GEMM families.

Module functions over the ``CuteTcgen05Config`` state object.
``autotune_seed_configs`` is the ordered list the autotuner receives after the
compiler's heuristic seeds; each family contributes its own ``*_seed_config``
builders (paired pipeline, one-CTA pipeline, small grid, split-K, warp MMA,
one-wave / multi-tile two-CTA, full-tile direct entry, CLC / aux-TMA, dense
aligned N).  Seeds never reach codegen directly: they are repaired and
normalized like any other config.
"""

from __future__ import annotations

import heapq
from itertools import starmap
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import torch

from ....exc import InvalidConfig
from ....runtime.config import Config
from ..cute_simt_gemv import simt_gemv_bm_for_m
from ..cute_warp_mma_gemm import MATMUL_FAMILY_SIMT_GEMV
from ..cute_warp_mma_gemm import MATMUL_FAMILY_TCGEN05
from ..cute_warp_mma_gemm import MATMUL_FAMILY_WARP_MMA
from ..cute_warp_mma_gemm import WARP_MMA_AUX_LOAD_KEY
from ..cute_warp_mma_gemm import WARP_MMA_AUX_LOAD_STAGED
from ..cute_warp_mma_gemm import WARP_MMA_FAMILY_KEY
from ..cute_warp_mma_gemm import WARP_MMA_K_SPLIT_KEY
from ..cute_warp_mma_gemm import WARP_MMA_K_SPLIT_SEED_MIN_STEPS
from ..cute_warp_mma_gemm import WARP_MMA_MIN_BM
from ..cute_warp_mma_gemm import WARP_MMA_SEED_TILES
from ..cute_warp_mma_gemm import WARP_MMA_STAGE_CHOICES
from ..cute_warp_mma_gemm import WARP_MMA_STAGES_KEY
from ..cute_warp_mma_gemm import WARP_MMA_WARPS_KEY
from ..cute_warp_mma_gemm import warp_mma_k_split_reason
from ..cute_warp_mma_gemm import warp_mma_k_step
from ..cute_warp_mma_gemm import warp_mma_m_tiles
from ..cute_warp_mma_gemm import warp_mma_smem_bytes
from ..cute_warp_mma_gemm import warp_mma_tile_reason
from ..cute_warp_mma_gemm import warp_mma_tiles_resident
from ..cutedsl_compat import hinted_cp_async_available
from ..dense_aligned_n import ALIGNED_N_CHOICES
from ..dense_aligned_n import DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K
from ..dense_aligned_n import ONE_CTA_ALIGNED_N_BLOCK_KS
from ..dense_aligned_n import TILE_N_KEY
from ..dense_aligned_n import carrier_n
from ..dense_aligned_n import merged_pair_tile_wave_cost
from ..epilogue_fanout import FANOUT_CONFIG_KEY
from ..one_cta_pipeline import one_cta_pipeline_supported
from ..pipeline_smem import TCGEN05_CTA_GROUP_CONFIG_KEY
from ..pipeline_smem import TCGEN05_SMEM_AWARE_MAX_AB_STAGES
from ..pipeline_smem import max_pipeline_ab_stages
from ..pipeline_smem import paired_pipeline_max_ab_stages
from ..strategies import TCGEN05_BATCH_RASTER_CONFIG_KEY
from ..strategies import TCGEN05_BATCH_RASTER_FASTEST
from ..strategies import TCGEN05_BATCH_RASTER_SLOWEST
from ..strategies import TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY
from ..strategies import TCGEN05_LAYOUT_OVERRIDES_D_STORE_BOX_N_KEY
from ..strategies import TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_M_KEY
from ..strategies import TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_N_KEY
from ..strategies import TCGEN05_LAYOUT_OVERRIDES_KEYS
from ..strategies import TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY
from ..strategies import TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY
from ..strategies import TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY
from ..strategies import TCGEN05_PERSISTENT_GRID_CAP_RESIDENT_CLUSTERS
from ..strategies import TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY
from ..strategies import TCGEN05_PERSISTENT_GRID_ROUNDS_EVEN
from ..strategies import TCGEN05_STRATEGY_CONFIG_KEY
from ..strategies import TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY
from ..strategies import TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY
from ..strategies import TCGEN05_WARP_SPEC_EPI_LOAD_WARPS_KEY
from ..strategies import TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY
from ..strategies import TCGEN05_WARP_SPEC_STORE_WARPS_KEY
from ..strategies import Tcgen05LayoutStrategy
from ..strategies import Tcgen05PersistenceModel
from ..strategies import Tcgen05Strategy
from ..target_facts import resident_clusters
from ..tcgen05.knobs import epi_subtile_n_knob
from ..tcgen05_constants import RAGGED_BATCHED_MIN_BLOCK_N
from ..tcgen05_constants import TCGEN05_A_SIDE_K_STATS_CACHE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_A_SOURCE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_A_SOURCE_SMEM
from ..tcgen05_constants import TCGEN05_A_SOURCE_TMEM
from ..tcgen05_constants import TCGEN05_AB_RING_SHIFT_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_AB_RING_SHIFT_SEARCH_CHOICES
from ..tcgen05_constants import TCGEN05_ALIGNED_N_CLIPPED_MIN_GAIN
from ..tcgen05_constants import TCGEN05_ALIGNED_N_TALL_L2_GROUPINGS
from ..tcgen05_constants import TCGEN05_ALIGNED_N_TALL_PAIR_ROWS
from ..tcgen05_constants import TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_AUX_LOAD_MODE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_AUX_LOAD_MODE_EPI_TMA
from ..tcgen05_constants import TCGEN05_AUX_LOAD_MODE_SIMT
from ..tcgen05_constants import TCGEN05_AUX_LOAD_MODE_TMA
from ..tcgen05_constants import TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT
from ..tcgen05_constants import TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
from ..tcgen05_constants import TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_AUX_STAGE_COUNT_DEFAULT
from ..tcgen05_constants import TCGEN05_BATCHED_ONE_K_TILE_SEED_AB_STAGES
from ..tcgen05_constants import TCGEN05_BATCHED_ONE_ROW_TILE_SEED_AB_STAGES
from ..tcgen05_constants import TCGEN05_BATCHED_UNIT_N_SEED_AB_STAGES
from ..tcgen05_constants import TCGEN05_C_STORE_MODE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_C_STORE_MODE_DIRECT
from ..tcgen05_constants import TCGEN05_CLC_MAX_GRID_CLUSTERS
from ..tcgen05_constants import TCGEN05_CLC_SEARCH_SCHED_STAGE_COUNT
from ..tcgen05_constants import TCGEN05_CLUSTER_N2_SEED_L2_GROUPING
from ..tcgen05_constants import TCGEN05_CLUSTER_SPLIT_K_OUTPUT_EXCHANGE_SEED_MIN_K_TILES
from ..tcgen05_constants import TCGEN05_CLUSTER_SPLIT_K_SEED_MIN_K_TILES
from ..tcgen05_constants import TCGEN05_EPI_ROUND_SUBTILES_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_EPI_SUBTILE_LOOP_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_EPI_SUBTILE_LOOP_ROLLED
from ..tcgen05_constants import TCGEN05_EPI_SUBTILE_N_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_FALLBACK_CLUSTER_STATIC_MAX_WAVES
from ..tcgen05_constants import TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_MODE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_L2_POLICY_A_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_L2_POLICY_B_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_L2_POLICY_EVICT_FIRST
from ..tcgen05_constants import TCGEN05_L2_POLICY_NONE
from ..tcgen05_constants import TCGEN05_MEMBER_MAJOR_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_MERGE_ROOTS_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_MERGED_CLC_LONG_MIN_GAIN
from ..tcgen05_constants import TCGEN05_MERGED_CLC_LONG_MIN_SAVED_K
from ..tcgen05_constants import TCGEN05_MERGED_CLC_MIN_GAIN
from ..tcgen05_constants import TCGEN05_MERGED_SEED_PADDING_TOLERANCE
from ..tcgen05_constants import TCGEN05_MERGED_SPLIT_EXCHANGE_BLOCKS
from ..tcgen05_constants import TCGEN05_MERGED_SPLIT_MIN_GAIN
from ..tcgen05_constants import TCGEN05_MERGED_TILE_FIXED_BLOCKS
from ..tcgen05_constants import TCGEN05_ONE_CTA_CLUSTER_SPLIT_K_SEED_MIN_SLICE_K_TILES
from ..tcgen05_constants import TCGEN05_ONE_CTA_MAX_BLOCK_M
from ..tcgen05_constants import TCGEN05_ONE_CTA_MIN_BLOCK_M
from ..tcgen05_constants import TCGEN05_ONE_CTA_ODD_ROW_BULK_BLOCK_NS
from ..tcgen05_constants import TCGEN05_PLAIN_NARROW_SUBTILE_N
from ..tcgen05_constants import TCGEN05_PRODUCER_PAIR_NARROW_SUBTILE_N
from ..tcgen05_constants import TCGEN05_PROLOGUE_PRECOPY_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_PROLOGUE_SWAP_AB_MAX_M
from ..tcgen05_constants import TCGEN05_PROLOGUE_XFORM_WARPS_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_REGION_PID_TYPE_CLC
from ..tcgen05_constants import TCGEN05_REGION_PID_TYPE_INHERIT
from ..tcgen05_constants import TCGEN05_REGION_PID_TYPE_PERSISTENT_BLOCKED
from ..tcgen05_constants import TCGEN05_REGION_PID_TYPES_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_REGION_SPLIT_K_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_SMALL_GRID_DIRECT_STORE_MAX_BN
from ..tcgen05_constants import TCGEN05_SMALL_N_MIN_K_BYTES
from ..tcgen05_constants import TCGEN05_SPLIT_K_CLUSTER_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_SPLIT_K_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_SPLIT_K_EXCHANGE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_SPLIT_K_EXCHANGE_OUTPUT
from ..tcgen05_constants import TCGEN05_SPLIT_K_MIN_SLICE_K_TILES
from ..tcgen05_constants import TCGEN05_STRADDLED_ROW_ROUND_SUBTILES
from ..tcgen05_constants import TCGEN05_STRADDLED_ROW_SUBTILE_N
from ..tcgen05_constants import TCGEN05_SWAP_AB_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_SWAP_AB_M64_MIN_N
from ..tcgen05_constants import TCGEN05_TILE_FACTOR_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_TMEM_A_TWO_CTA_ACC_COLS
from ..tcgen05_constants import TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_M
from ..tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_N
from ..tcgen05_constants import TCGEN05_TWO_CTA_DEEP_AB_STAGES
from ..tcgen05_constants import TCGEN05_TWO_CTA_EDGE_K_TAIL_AB_STAGES
from ..tcgen05_constants import TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K
from ..tcgen05_constants import TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_ACC_STAGES
from ..tcgen05_constants import TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_K_RANGE_FLATTEN
from ..tcgen05_constants import (
    TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_K_RANGE_MULTI_BUFFER,
)
from ..tcgen05_constants import (
    TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_K_RANGE_WARP_SPECIALIZE,
)
from ..tcgen05_constants import TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_L2_GROUPING
from ..tcgen05_constants import TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K
from ..tcgen05_constants import TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_ACC_STAGES
from ..tcgen05_constants import TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_K
from ..tcgen05_constants import TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_N
from ..tcgen05_constants import TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_L2_GROUPING
from ..tcgen05_constants import TCGEN05_TWO_CTA_EDGE_K_TAIL_SCHEDULER_L2_SWIZZLE_SIZE
from ..tcgen05_constants import TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK
from ..tcgen05_constants import TCGEN05_TWO_CTA_NARROW_BLOCK_N
from ..tcgen05_constants import TCGEN05_TWO_CTA_ONE_WAVE_BLOCK_NS
from ..tcgen05_constants import TCGEN05_TWO_CTA_PAIR128_ONE_WAVE_BLOCK_NS
from ..tcgen05_constants import TCGEN05_TWO_CTA_SEED_L2_GROUPING
from ..tcgen05_constants import TCGEN05_TWO_CTA_SEED_PID_TYPE
from ..tcgen05_constants import TCGEN05_WHOLE_K_TILE_MIN
from ..tcgen05_constants import tcgen05_cluster_split_k_exchange_smem_bytes
from ..tcgen05_constants import tcgen05_direct_entry_stage_tuple_allowed
from ..tcgen05_constants import tcgen05_one_cta_cluster_split_k_subtile
from ..tcgen05_constants import tcgen05_one_cta_cluster_split_k_thread_owned
from ..tcgen05_constants import tcgen05_rows_straddle_l2_lines
from ..tcgen05_constants import tcgen05_rowvec_stage_smem_bytes
from ..tcgen05_constants import tcgen05_split_ring_depths
from ..tcgen05_constants import tcgen05_two_cta_edge_k_tail_seed_overrides
from ..tcgen05_schedule_facts import n_edge_cluster_schedule_defaults
from . import facts
from . import repair
from . import smem
from . import surface

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ....autotuner.config_fragment import BlockSizeFragment


from .knobs import _tile_in_fragments

if TYPE_CHECKING:
    from . import CuteTcgen05Config


def full_tile_schedule_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    schedule_facts = state.full_tile_schedule_facts
    if schedule_facts is None:
        return []
    seeds: list[Config] = []
    for cluster_m in (1, 2):
        if (cluster_m == 1 and not state.full_tile_restored_pid_types) or (
            cluster_m == 2 and not state.full_tile_added_pairing
        ):
            continue
        tiles = facts._full_tile_schedule_tiles(
            state, schedule_facts, cluster_m=cluster_m
        )
        if cluster_m == 1 and tiles:
            # Existing small-grid seeds cover narrow one-wave tiles. Supply
            # the widest exact tile for multi-wave problems as well.
            widest = max(bm * bn for bm, bn, _bk in tiles)
            tiles = [tile for tile in tiles if tile[0] * tile[1] == widest]
        for bm, bn, bk in tiles:
            if bk not in (64, 128):
                continue
            maximum = smem.max_ab_stages_that_fit(
                state, bm=bm, bn=bn, bk=bk, cluster_m=cluster_m
            )
            maximum = min(maximum, (schedule_facts.shape[2] + bk - 1) // bk)
            for stages in dict.fromkeys((min(2, maximum), maximum)):
                if stages <= 0:
                    continue
                seed_blocks = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
                if seed_blocks is None:
                    continue
                values: dict[str, Any] = {
                    "block_sizes": seed_blocks,
                    "pid_type": "persistent_interleaved",
                    "tcgen05_cluster_m": cluster_m,
                    "tcgen05_cluster_n": 1,
                    "tcgen05_ab_stages": stages,
                    "tcgen05_acc_stages": 2,
                    "tcgen05_c_stages": 2,
                }
                if state.aux_kernel_detected and smem.rowvec_aux_stage_fits(
                    state,
                    bm=bm,
                    bn=bn,
                    bk=bk,
                    cluster_m=cluster_m,
                    ab_stages=stages,
                    c_stages=2,
                ):
                    values[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = (
                        TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
                    )
                seeds.append(Config(**values))
    return seeds


def n_edge_cluster_schedule_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    schedule_facts = state.n_edge_cluster_schedule_facts
    if schedule_facts is None:
        return []
    result: list[Config] = []
    for bm, bn, bk in facts._n_edge_cluster_schedule_tiles(state, schedule_facts):
        if not smem.c_stages_fits(
            state,
            bm=bm,
            bn=bn,
            bk=bk,
            cluster_m=2,
            ab_stages=2,
            c_stages=2,
            has_source_c=True,
        ):
            continue
        seed_blocks = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
        if seed_blocks is None:
            continue
        result.append(
            Config.from_dict(
                {
                    **n_edge_cluster_schedule_defaults(),
                    "block_sizes": seed_blocks,
                    "pid_type": "persistent_interleaved",
                    "tcgen05_cluster_m": 2,
                    "tcgen05_cluster_n": 2,
                    "tcgen05_ab_stages": 2,
                    "tcgen05_acc_stages": 2,
                    "tcgen05_c_stages": 2,
                }
            )
        )
    return result


def _one_cta_pipeline_parameters(
    state: CuteTcgen05Config, config: dict[str, object]
) -> tuple[int, int, int, int, int] | None:
    pipeline_facts = state.one_cta_pipeline_facts
    view = facts._matmul_config_view(state, config)
    if (
        pipeline_facts is None
        or view is None
        or config.get("pid_type") not in state.allowed_pid_types
        or state.materialized_matmul_block_ids
    ):
        return None
    blocks, mi, ni, ki = view
    tile = cast("tuple[int, int, int]", (blocks[mi], blocks[ni], blocks[ki]))
    if not one_cta_pipeline_supported(pipeline_facts, tile, config):
        return None
    return (
        *tile,
        cast("int", config.get("tcgen05_c_stages", 2)),
        cast("int", config.get("tcgen05_acc_stages", 2)),
    )


def one_cta_pipeline_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    pipeline_facts = state.one_cta_pipeline_facts
    fragments = facts._matmul_block_fragments(state)
    pid = facts._preferred_persistent_pid_type(state)
    if pipeline_facts is None or fragments is None or pid is None:
        return []
    seeds: list[Config] = []
    for bm in (64, 128):
        for bn in (16, 32, 64, 128, 256):
            for bk in (32, 64, 128, 256):
                if not _tile_in_fragments(fragments, (bm, bn, bk)):
                    continue
                blocks = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
                assert blocks is not None
                config = Config(
                    block_sizes=blocks,
                    pid_type=pid,
                    tcgen05_cluster_m=1,
                    tcgen05_cluster_n=1,
                    tcgen05_ab_stages=2,
                    tcgen05_acc_stages=2,
                    tcgen05_c_stages=2,
                )
                if pipeline_facts.allocations.has_auxiliary_loads:
                    config.config[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = (
                        "post_acc_wait"
                    )
                maximum = smem._one_cta_pipeline_stage_limit(state, config.config)
                if maximum is None:
                    continue
                maximum = min(maximum, pipeline_facts.schedule.shape[2] // bk)
                # Existing seeds already cover shallower generic rings.
                if maximum <= smem._get_dtype_ab_stages_hard_cap(1) and bk != 256:
                    continue
                config.config["tcgen05_ab_stages"] = maximum
                seeds.append(config)
    return seeds


def _paired_pipeline_parameters(
    state: CuteTcgen05Config, config: dict[str, object]
) -> tuple[int, int, int, int, int] | None:
    """Exact allocation family supported by the smaller SMEM reservation."""
    pipeline_facts = state.pipeline_smem_facts
    view = facts._matmul_config_view(state, config)
    if (
        pipeline_facts is None
        or view is None
        or config.get(TCGEN05_CTA_GROUP_CONFIG_KEY) != "two"
        or config.get("tcgen05_cluster_m", 1) not in (2, 4)
        # cluster_n=2 is the 2x2 cluster of CTA pairs (A multicast across
        # the N neighbours); cluster_m=4 is the 4x1 cluster of CTA pairs
        # (B multicast across the M neighbours); the SMEM model is per CTA
        # either way.
        or config.get("tcgen05_cluster_n", 1) not in (1, 2)
        or (
            config.get("tcgen05_cluster_m", 1) == 4
            and config.get("tcgen05_cluster_n", 1) != 1
        )
        or config.get("pid_type")
        not in (
            "persistent_blocked",
            "persistent_interleaved",
        )
        or config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) is not None
        or config.get(TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY)
        or config.get(TCGEN05_STRATEGY_CONFIG_KEY, "role_local_monolithic")
        != "role_local_monolithic"
        or config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY, "static_persistent")
        != "static_persistent"
        or config.get(TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY, "default") != "default"
        or any(config.get(key) is not None for key in TCGEN05_LAYOUT_OVERRIDES_KEYS)
        or any(
            config.get(key, 0) != 0
            for key in (
                TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY,
                TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY,
                TCGEN05_WARP_SPEC_STORE_WARPS_KEY,
            )
        )
    ):
        return None
    blocks, mi, ni, ki = view
    bm, bn, bk = blocks[mi], blocks[ni], blocks[ki]
    c_stages = config.get("tcgen05_c_stages", 2)
    acc_stages = config.get("tcgen05_acc_stages", 2)
    if (
        bm not in (128, 256)
        or (config.get("tcgen05_cluster_m", 1) == 4 and bm != TCGEN05_TWO_CTA_BLOCK_M)
        or bn not in (64, 128, 256)
        or bk not in (64, 128, 256)
        or c_stages not in (1, 2, 4)
        or acc_stages not in (1, 2)
    ):
        return None
    if (
        pipeline_facts.output_column_major
        and config.get("tcgen05_cluster_n", 1) == 2
        and not (
            (bm, bn) == (128, min(TCGEN05_TWO_CTA_PAIR128_ONE_WAVE_BLOCK_NS))
            and pipeline_facts.input_dtype_bytes == 2
            and not pipeline_facts.has_auxiliary_loads
        )
    ):
        # A column-major output keeps its priced cluster_n=1 schedule but on
        # the 64-wide 128-row pair of a 16-bit GEMM without auxiliary loads,
        # whose 2x2 CTAs take the pair's operand prefetch (their M-major A's
        # half rows share lines: ``cute_mma._flat_operand_l2_prefetch_footprint``),
        # which the 2x2 needs to beat the 2x1 cluster. helion.inductor's
        # transposed bf16 128x2304x1000, 128x3072x1000 and 128x4096x1000 with
        # b stored [K, N] (out.T = b.T @ a.T, written column-major), of
        # cuBLAS: 1.00 / 0.95 / 1.01 on 2x1 clusters, 1.02 / 1.00 / 1.06 on 2x2
        # (0.88 / 0.91 / 0.94 on 2x2 without the prefetch).
        return None
    if state.matmul_has_leading_passthrough and config.get("tcgen05_cluster_n", 1) == 2:
        # The batched cluster_n=2 kernel pairs N tiles on the scheduler's
        # swapped dim 1 and keeps the plain raster (``cute_mma`` rejects
        # the rest); mirror it so the config is invalid, not a codegen
        # failure (``_fix_batched_cluster_n2_search_config`` repairs it).
        extents = state.matmul_compile_time_static_extents
        n = extents[1] if extents is not None else None
        groupings = config.get("l2_groupings", [])
        if (
            not isinstance(n, int)
            or n % bn != 0
            or (n // bn) % 2 != 0
            or config.get(TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY, 1) != 1
            or (
                isinstance(groupings, list)
                and any(grouping != 1 for grouping in groupings)
            )
        ):
            return None
    if pipeline_facts.output_column_major:
        bounds = facts._matmul_search_bounds(state)
        if bounds is None or any(
            not low <= value <= high
            for value, (low, high) in zip((bm, bn, bk), bounds, strict=True)
        ):
            return None
    if state.member_count > 1 and not state.member_major:
        # a members loop's pair stacks its members' B tiles into one MMA
        if pipeline_facts.input_dtype_bytes != 2 or smem.stacked_bn(state, bn) > 256:
            return None
        bn = smem.stacked_bn(state, bn)
    if pipeline_facts.input_dtype_bytes == 1 and (
        not facts._fp8_paired_pipeline_tile_supported(state, bm, bn, bk)
        or config.get(TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY)
        or config.get(TCGEN05_WARP_SPEC_EPI_LOAD_WARPS_KEY, 0) != 0
        or config.get("tcgen05_num_epi_warps", 4) != 4
        or config.get("tcgen05_aux_load_mode", "simt") != "simt"
        or config.get("tcgen05_c_store_mode", "normal") not in ("normal", "direct")
        or config.get(TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY, "post_acc_wait")
        not in ("post_acc_wait", "pre_acc_wait")
        or config.get(FANOUT_CONFIG_KEY, "off") != "off"
        or config.get("cute_materialized_operand_schedule", "off") != "off"
        or config.get("cute_materialized_schedule", "off") != "off"
        or config.get("cute_split_k_workspace")
        or config.get("cute_split_k_schedule", "legacy") != "legacy"
    ):
        return None
    return cast("tuple[int, int, int, int, int]", (bm, bn, bk, c_stages, acc_stages))


def _paired_pipeline_store_subtile_n(
    state: CuteTcgen05Config, config: dict[str, object], *, bm: int, bn: int, bk: int
) -> int | None:
    """The C-ring subtile width the 256-row pair's store codegen allocates.

    A configured ``tcgen05_epi_subtile_n`` wins; otherwise the plain
    narrow rule's 32 columns where codegen applies it: the epilogue facts
    ``epilogue_subtile`` checks (``_plain_narrow_subtile_facts``) plus the
    static full tiles, row-major output and TMA-store epilogue the plan
    also asks for.  ``None`` keeps ``pipeline_smem_bytes``' with-source
    tile, the only place that width is computed.  Codegen also renders
    the 32 columns over a partial last M or N tile (whole K tiles, every
    tile on the TMA store); pricing it at the with-source tile there
    overstates its C ring, so the priced AB depth always fits: the same
    six stages beside two C stages (seven 32 KiB stages leave no room for
    a C ring either way), one fewer than the (128, 32) ring would leave
    beside four (five instead of six at bk=64, two instead of three at
    bk=128).
    """
    configured = epi_subtile_n_knob(config)
    if configured is not None:
        return configured
    pipeline_facts = state.pipeline_smem_facts
    if (
        bm == TCGEN05_TWO_CTA_BLOCK_M
        and pipeline_facts is not None
        and not pipeline_facts.output_column_major
        and config.get("tcgen05_c_store_mode", "normal") == "normal"
        and facts._plain_narrow_subtile_facts(state, bm=bm, bn=bn, cluster_m=2)
        and facts._static_full_tiles(state, bm=bm, bn=bn, bk=bk)
    ):
        return TCGEN05_PLAIN_NARROW_SUBTILE_N
    return None


def _region_two_cta_tile(
    m: int,
    n: int,
    fragments: tuple[BlockSizeFragment, BlockSizeFragment],
    *,
    pairs_per_wave: int,
    rows: int | None = None,
) -> tuple[int, int] | None:
    """The CTA-pair tile of one region from its output geometry alone.

    Whole tiles only.  A tile fills the machine when its last wave of
    CTA pairs is at least three quarters full; the widest such tile wins
    (operand reuse, fewer per-tile prologues and epilogues), the 128-row
    instruction (its 64-row per-CTA epilogue) ahead of the 256-row one
    among equals.  Where no tile fills the machine the fullest one wins:
    a narrow long-K output lands on the small tiles the standalone
    surface measured best (1024x512x4096: 128x64), wide outputs on the
    wide ones (4096x512x1024 and 4096x1024x512: 128x256).  ``rows``
    restricts the choice to one MMA M tile (the epilogue mechanisms'
    256-row pair).
    """
    best: tuple[tuple[float, int, int], tuple[int, int]] | None = None
    for bm, bn in (
        (128, 256),
        (256, 128),
        (128, 128),
        (128, 64),
        (256, 64),
        (256, 256),
    ):
        if (
            (rows is not None and bm != rows)
            or m % bm
            or n % bn
            or not fragments[0].low <= bm <= fragments[0].high
            or not fragments[1].low <= bn <= fragments[1].high
        ):
            continue
        pairs = (m // bm) * (n // bn)
        waves = -(-pairs // pairs_per_wave)
        fill = pairs / (waves * pairs_per_wave)
        score = (min(fill, 0.75), bm * bn, int(bm == 128))
        if best is None or score > best[0]:
            best = (score, (bm, bn))
    return None if best is None else best[1]


def region_two_cta_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """Two-CTA persistent GEMM launches for an ordered barrier chain.

    Per K tile (64 and 128): every GEMM launch takes its geometry's
    CTA-pair tile (``_region_two_cta_tile``) and the deepest AB ring its
    complete budget fits, under ``persistent_blocked`` (the standalone
    paired seeds' pid type); the SIMT launches keep their defaults and
    the chain stays ``flat``.  Auxiliary epilogues load ahead of the
    accumulator wait where every store admits it.  Beside the
    all-persistent seed, one seed per GEMM launch leaves that launch
    ``inherit`` (the flat one-CTA pipeline at the shared ring depth):
    an epilogue-bound short-K GEMM measures better flat, and the
    initial population then holds that mix directly.  For plain-epilogue
    unmerged chains whose persistent regions have whole N-cluster pairs,
    ``_region_two_cta_cluster_n2_seeds`` also adds 2x2 multicast
    (``tcgen05_cluster_n=2``) and fallback-cluster seeds, including M-paired
    ``512x256x64`` tiles where eligible.
    """
    if surface.region_pid_type_choices(state) is None:
        return []
    spec = state.config_spec
    fragments = [
        cast("BlockSizeFragment", item._fragment(spec)) for item in spec.block_sizes
    ]
    pairs_per_wave = facts._sm_pairs(state)
    placement = (
        TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
        if state.aux_loads_on_every_store
        else TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT
    )
    aux_regions = any(
        pipeline_facts is not None and pipeline_facts.has_auxiliary_loads
        for pipeline_facts in state.materialized_pipeline_facts
    )
    seeds: list[Config] = []
    for bk in (64, 128):
        blocks = [fragment.default() for fragment in fragments]
        ab_stages: list[int] = []
        for axes, shape, pipeline_facts in zip(
            state.materialized_matmul_block_ids,
            state.materialized_matmul_shapes,
            state.materialized_pipeline_facts,
            strict=True,
        ):
            assert pipeline_facts is not None
            m, n, k = shape
            indices = [spec.block_sizes.block_id_to_index(axis) for axis in axes]
            k_fragment = fragments[indices[2]]
            if k % bk or not k_fragment.low <= bk <= k_fragment.high:
                break
            tile = _region_two_cta_tile(
                m,
                n,
                (fragments[indices[0]], fragments[indices[1]]),
                pairs_per_wave=pairs_per_wave,
            )
            if tile is None:
                break
            bm, bn = tile
            depth = min(
                k // bk,
                max_pipeline_ab_stages(
                    pipeline_facts,
                    bm=bm,
                    bn=bn,
                    bk=bk,
                    c_stages=2,
                    acc_stages=2,
                    aux_load_placement=placement,
                ),
            )
            if depth <= 0:
                break
            for index, value in zip(indices, (bm, bn, bk), strict=True):
                blocks[index] = value
            ab_stages.append(depth)
        else:
            count = len(ab_stages)
            mixes: list[int | None] = [None]
            if count >= 2:
                mixes.extend(range(count))
            for flat_region in mixes:
                pid_types = ["persistent_blocked"] * count
                stages = list(ab_stages)
                if flat_region is not None:
                    pid_types[flat_region] = TCGEN05_REGION_PID_TYPE_INHERIT
                    stages[flat_region] = 0
                values: dict[str, Any] = {
                    "block_sizes": list(blocks),
                    "pid_type": "flat",
                    TCGEN05_REGION_PID_TYPES_CONFIG_KEY: pid_types,
                    TCGEN05_CTA_GROUP_CONFIG_KEY: "two",
                    "tcgen05_cluster_m": 2,
                    "tcgen05_cluster_n": 1,
                    "tcgen05_ab_stages": 2,
                    "tcgen05_region_ab_stages": stages,
                    "tcgen05_acc_stages": 2,
                    "tcgen05_c_stages": 2,
                    "tcgen05_num_epi_warps": 4,
                    TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: (
                        Tcgen05PersistenceModel.NON_PERSISTENT.value
                    ),
                    TCGEN05_STRATEGY_CONFIG_KEY: (
                        Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value
                    ),
                    TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY: (
                        Tcgen05LayoutStrategy.DEFAULT.value
                    ),
                }
                if aux_regions:
                    values[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = placement
                seeds.append(Config(**values))
                if flat_region is None:
                    seeds.extend(
                        _region_two_cta_aux_mechanism_seeds(
                            state,
                            values,
                            bk=bk,
                            fragments=fragments,
                            pairs_per_wave=pairs_per_wave,
                        )
                    )
                    if not aux_regions:
                        seeds.extend(
                            _region_two_cta_cluster_n2_seeds(
                                state,
                                values,
                                bk=bk,
                                fragments=fragments,
                            )
                        )
    return seeds


def _region_two_cta_cluster_n2_seeds(
    state: CuteTcgen05Config,
    base_values: dict[str, Any],
    *,
    bk: int,
    fragments: Sequence[BlockSizeFragment],
) -> list[Config]:
    """2x2 multicast cluster (``tcgen05_cluster_n=2``) seeds for unmerged
    plain-epilogue two-CTA region launches, including mixed M-paired
    ``[512, 256, 64]`` tiles for each region whose shape and epilogue admit
    them (e.g. wgrad roots beside a K-parts dgrad root)."""
    spec = state.config_spec
    shapes = state.materialized_matmul_shapes
    block_ids = state.materialized_matmul_block_ids
    count = len(shapes)
    out: list[Config] = []

    def _emit(candidate: dict[str, Any]) -> None:
        limits = smem._materialized_paired_stage_limits(state, candidate)
        if limits is None:
            return
        stages = [
            min(shape[2] // bk, limit)
            for shape, limit in zip(shapes, limits, strict=True)
        ]
        if any(s <= 0 for s in stages):
            return
        static_cfg: dict[str, Any] = {
            **candidate,
            TCGEN05_REGION_PID_TYPES_CONFIG_KEY: ["persistent_interleaved"] * count,
            "tcgen05_region_ab_stages": stages,
        }
        fb_static = {**static_cfg, TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY: True}
        if repair._fallback_cluster_refusal(state, fb_static) is None:
            static_cfg = fb_static
        out.append(Config.from_dict(static_cfg))

    base_cn2 = {**base_values, "tcgen05_cluster_n": 2}
    if len(spec.l2_groupings) == count:
        base_cn2["l2_groupings"] = [4] * count
    _emit(base_cn2)

    if bk == 64:
        mp_blocks = list(cast("list[int]", base_values["block_sizes"]))
        changed = False
        m_pair = 2 * TCGEN05_TWO_CTA_BLOCK_M
        bn_pair = TCGEN05_TWO_CTA_BLOCK_N
        for region, (axes, (_m, n, _k)) in enumerate(
            zip(block_ids, shapes, strict=True)
        ):
            if not smem.region_m_pair_root_eligible(state, region) or n % (2 * bn_pair):
                continue
            mi = spec.block_sizes.block_id_to_index(axes[0])
            ni = spec.block_sizes.block_id_to_index(axes[1])
            if (
                fragments[mi].low <= m_pair <= fragments[mi].high
                and fragments[ni].low <= bn_pair <= fragments[ni].high
            ):
                mp_blocks[mi] = m_pair
                mp_blocks[ni] = bn_pair
                changed = True
        if changed:
            _emit({**base_cn2, "block_sizes": mp_blocks})
    return out


def region_merge_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """One persistent launch over the tiles of independent GEMM roots.

    ``tcgen05_merge_roots`` runs every root on one tile (CTA-pair tiles here,
    plus single-CTA aligned-N tiles via ``_merged_one_cta_aligned_n_seeds``),
    so the
    tile is chosen from the roots' tiles together: per K tile (64 and
    128), the tile whose last wave of CTA pairs over all roots is fullest
    (three quarters full counts as full), scaled by the share of the
    computed tiles inside the outputs (partial edge tiles, which a matrix
    root without exact-shape auxiliary operands runs, compute padding;
    padding within ``TCGEN05_MERGED_SEED_PADDING_TOLERANCE`` of the cleanest
    admitted tile is credited alike, the exact share ordering tiles of equal
    area), the widest such tile winning as ``_region_two_cta_tile`` picks
    for one root; the AB ring is the deepest every root's budget fits,
    capped at the longest root's K blocks only on single-wave grids.  Where
    the roots' tiles cost unequal K blocks enough
    for greedy dealing to pay (``_merged_dealing_stats``), a twin on the CLC
    region schedule (``persistent_clc``) joins, on the tile where dealing
    gains most.
    """
    if (
        not state.region_merge_search_enabled
        or len(state.materialized_matmul_block_ids) < 2
        or surface.region_pid_type_choices(state) is None
    ):
        return []
    spec = state.config_spec
    fragments = [
        cast("BlockSizeFragment", item._fragment(spec)) for item in spec.block_sizes
    ]
    pairs_per_wave = facts._sm_pairs(state)
    # As ``region_two_cta_seed_configs``: auxiliary epilogue operands load
    # ahead of the accumulator wait where every store admits it.
    placement = (
        TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
        if state.aux_loads_on_every_store
        else TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT
    )
    aux_regions = any(
        pipeline_facts is not None and pipeline_facts.has_auxiliary_loads
        for pipeline_facts in state.materialized_pipeline_facts
    )
    roots = list(
        zip(
            state.materialized_matmul_block_ids,
            state.materialized_matmul_shapes,
            state.materialized_pipeline_facts,
            strict=True,
        )
    )
    batches = state.materialized_matmul_batches or (1,) * len(roots)
    indices = [
        [spec.block_sizes.block_id_to_index(axis) for axis in axes]
        for axes, _shape, _facts in roots
    ]
    seeds: list[Config] = []
    for bk in (64, 128):
        # Every admitted tile (bm, bn, depth, fill, inside): scored together
        # below so padding tolerance compares against the cleanest admitted
        # tile (when a root like N=48 forces padding on every 64-wide tile,
        # 256x64 within 3% of 128x64's share still wins on area: 39200x192
        # into N=(64, 48, 64), 7.48 vs 8.13 us, GB300).
        candidates: list[tuple[int, int, int, float, float]] = []
        for bm, bn in (
            (128, 256),
            (256, 128),
            (128, 128),
            (128, 64),
            (256, 64),
            (256, 256),
        ):
            merged_edge = any(m % bm or n % bn for _axes, (m, n, _k), _facts in roots)
            pairs = 0
            useful = 0
            depth = 16
            k_blocks = 0
            for (_axes, (m, n, k), pipeline_facts), (mi, ni, ki), batch in zip(
                roots, indices, batches, strict=True
            ):
                if (
                    pipeline_facts is None
                    or (
                        merged_edge
                        and (pipeline_facts.exact_aux_itemsizes or batch != 1)
                    )
                    or k % bk
                    or not fragments[mi].low <= bm <= fragments[mi].high
                    or not fragments[ni].low <= bn <= fragments[ni].high
                    or not fragments[ki].low <= bk <= fragments[ki].high
                ):
                    break
                pairs += -(-m // bm) * -(-n // bn) * max(batch, 1)
                useful += m * n * max(batch, 1)
                k_blocks = max(k_blocks, k // bk)
                depth = min(
                    depth,
                    max_pipeline_ab_stages(
                        pipeline_facts,
                        bm=bm,
                        bn=bn,
                        bk=bk,
                        c_stages=2,
                        acc_stages=2,
                        aux_load_placement=placement,
                    ),
                )
            else:
                # A CTA that runs at most one tile never prefetches past the
                # longest root's K loop; a multi-wave grid refills the ring
                # across tile boundaries (39200x192 into N=(64, 48, 64) on
                # 256x64x64: 10 stages 7.48 us vs 6 stages 8.17).
                if pairs <= pairs_per_wave:
                    depth = min(depth, k_blocks)
                if depth <= 0:
                    continue
                waves = -(-pairs // pairs_per_wave)
                fill = pairs / (waves * pairs_per_wave)
                inside = useful / (pairs * bm * bn)
                candidates.append((bm, bn, depth, fill, inside))
        if not candidates:
            continue
        best_inside = max(entry[4] for entry in candidates)
        best: tuple[tuple[float, int, float, int], tuple[int, int, int]] | None = None
        admitted: list[tuple[int, int, int]] = []
        for bm, bn, depth, fill, inside in candidates:
            # Padding within the tolerance of the cleanest tile is credited
            # alike, so a wider tile ties a narrower one on fill and wins on
            # area; the exact share then orders tiles of equal area (an
            # unpadded 256 x 128 pair before a padded 128 x 256 one).
            credited = (
                best_inside
                if best_inside - inside < TCGEN05_MERGED_SEED_PADDING_TOLERANCE
                else inside
            )
            score = (
                min(fill, 0.75) * credited,
                bm * bn,
                inside,
                int(bm == 128),
            )
            admitted.append((bm, bn, depth))
            if best is None or score > best[0]:
                best = (score, (bm, bn, depth))
        if best is None:
            continue
        bm, bn, depth = best[1]
        static_seed = _region_merge_seed(
            fragments,
            indices,
            (bm, bn, bk),
            depth,
            len(roots),
            placement if aux_regions else None,
            TCGEN05_REGION_PID_TYPE_PERSISTENT_BLOCKED,
        )
        seeds.append(static_seed)
        k_totals = (
            state.materialized_matmul_k_totals
            if len(state.materialized_matmul_k_totals) == len(roots)
            else tuple(k for _axes, (_m, _n, k), _pf in roots)
        )
        uneven_k = len(set(k_totals)) > 1
        l2_grouped_ok = (
            bk == 64
            and uneven_k
            and not aux_regions
            and len(spec.l2_groupings) == len(roots)
            and all(
                -(-m // bm) > 4 and -(-n // bn) > 1 for _axes, (m, n, _k), _pf in roots
            )
        )
        if l2_grouped_ok:
            # L2-grouped tile order keeps each root's A tiles resident across
            # its N columns instead of sweeping column-major (``l2_groupings=1``),
            # which evicts large A operands once per N column.
            seeds.append(
                Config.from_dict(
                    {**static_seed.config, "l2_groupings": [4] * len(roots)}
                )
            )
        # When a single root's A footprint exceeds ~half of L2 (>48 MiB) and
        # combined M exceeds N across multi-tile M/N roots (e.g. M-segmented
        # cat_m_mm with M0=8192, K=4096, N=4096), M-fastest raster streams all
        # M tiles per N column and evicts A from L2; N-fastest raster
        # (loop_orders=[1, 0]) keeps each M-band resident across N tiles.
        mat_shapes = state.materialized_matmul_shapes
        itemsize = (
            state.matmul_input_dtype.itemsize
            if state.matmul_input_dtype is not None
            else 2
        )
        max_root_a_bytes = max(m * k for m, _n, k in mat_shapes) * itemsize

        def _n_fastest_eligible(
            tile_bm: int,
            tile_bn: int,
            *,
            tile_bk: int = bk,
            max_a_bytes: int = max_root_a_bytes,
            shapes: Sequence[tuple[int, int, int]] = mat_shapes,
        ) -> bool:
            return (
                not aux_regions
                and tile_bk == 64
                and max_a_bytes > 48 * 1024 * 1024
                and any(m > tile_bm and n > tile_bn for m, n, _k in shapes)
                and sum(m for m, _n, _k in shapes) > max(n for _m, n, _k in shapes)
                and len(spec.loop_orders) == len(roots)
                and all(len(lo.block_ids) == 2 for lo in spec.loop_orders)
            )

        if _n_fastest_eligible(bm, bn):
            seeds.append(
                Config.from_dict(
                    {
                        **static_seed.config,
                        "loop_orders": [[1, 0] for _ in range(len(roots))],
                    }
                )
            )
        if bm < 256:
            # On two-CTA pairs, bm=256 runs full 128-row per-CTA MMAs whereas
            # bm=128 runs half-height 64-row MMAs; a slightly fuller smaller
            # tile (e.g. 128x64 at fill=0.97 vs 256x128 at fill=0.73) can still
            # lose badly on MMA throughput and operand reuse. Also seed the
            # best well-filled full-height bm=256 candidate when one exists.
            best_full_m: (
                tuple[tuple[float, int, float], tuple[int, int, int]] | None
            ) = None
            for c_bm, c_bn, c_depth, c_fill, c_inside in candidates:
                if (
                    c_bm != 256
                    or c_fill < 0.5
                    or best_inside - c_inside >= TCGEN05_MERGED_SEED_PADDING_TOLERANCE
                ):
                    continue
                c_score = (min(c_fill, 0.75), c_bn, c_inside)
                if best_full_m is None or c_score > best_full_m[0]:
                    best_full_m = (c_score, (c_bm, c_bn, c_depth))
            if best_full_m is not None:
                f_bm, f_bn, f_depth = best_full_m[1]
                full_m_seed = _region_merge_seed(
                    fragments,
                    indices,
                    (f_bm, f_bn, bk),
                    f_depth,
                    len(roots),
                    placement if aux_regions else None,
                    TCGEN05_REGION_PID_TYPE_PERSISTENT_BLOCKED,
                )
                seeds.append(full_m_seed)
                if _n_fastest_eligible(f_bm, f_bn):
                    seeds.append(
                        Config.from_dict(
                            {
                                **full_m_seed.config,
                                "loop_orders": [[1, 0] for _ in range(len(roots))],
                            }
                        )
                    )
        # The split twin (``tcgen05_region_split_k``): the long-K root's
        # tiles split where the static sweep finishes sooner for it
        # (``_merged_split``).
        split = (
            None
            if aux_regions
            or state.region_phase_deps
            or not surface.region_split_k_choices(state)
            else _merged_split(state, bm, bn, bk, pairs_per_wave, greedy=False)
        )
        if split is not None:
            seeds.append(
                Config.from_dict(
                    {**static_seed.config, TCGEN05_REGION_SPLIT_K_CONFIG_KEY: split}
                )
            )
        if (
            aux_regions
            or state.region_phase_deps
            or not surface.region_clc_plain(state)
        ):
            continue
        # The CLC twin (``persistent_clc``) takes the tile on which greedy
        # dealing gains most over the static sweep (``_merged_dealing_stats``,
        # the larger tile among equals, preferring ``bm == 128`` as ``best``
        # does), where it gains enough to pay.
        clc_gain, clc_saved_k, _clc_area, _clc_m128, clc_tile = max(
            (
                *_merged_dealing_stats(state, tile_m, tile_n, bk, pairs_per_wave),
                tile_m * tile_n,
                int(tile_m == 128),
                (tile_m, tile_n, tile_depth),
            )
            for tile_m, tile_n, tile_depth in admitted
        )
        clc_emitted = False
        if clc_gain >= TCGEN05_MERGED_CLC_MIN_GAIN or (
            clc_gain >= TCGEN05_MERGED_CLC_LONG_MIN_GAIN
            and clc_saved_k >= TCGEN05_MERGED_CLC_LONG_MIN_SAVED_K
        ):
            clc_seed = _region_merge_seed(
                fragments,
                indices,
                (*clc_tile[:2], bk),
                clc_tile[2],
                len(roots),
                None,
                TCGEN05_REGION_PID_TYPE_CLC,
            )
            seeds.append(clc_seed)
            clc_emitted = True
            if (
                bk == 64
                and uneven_k
                and len(spec.l2_groupings) == len(roots)
                and all(
                    -(-m // clc_tile[0]) > 4 and -(-n // clc_tile[1]) > 1
                    for _axes, (m, n, _k), _pf in roots
                )
            ):
                seeds.append(
                    Config.from_dict(
                        {**clc_seed.config, "l2_groupings": [4] * len(roots)}
                    )
                )
            if surface.region_split_k_choices(state):
                # Static split-K is the alternative remedy to CLC on this same
                # imbalanced tile (splitting the long-K root so its units fill
                # the first wave without CLC's dynamic scheduling): seed it
                # when ``clc_tile`` differs from ``best``.
                if clc_tile[:2] != (bm, bn):
                    static_split = _merged_split(
                        state,
                        clc_tile[0],
                        clc_tile[1],
                        bk,
                        pairs_per_wave,
                        greedy=False,
                    )
                    if static_split is not None:
                        static_twin = _region_merge_seed(
                            fragments,
                            indices,
                            (*clc_tile[:2], bk),
                            clc_tile[2],
                            len(roots),
                            None,
                            TCGEN05_REGION_PID_TYPE_PERSISTENT_BLOCKED,
                        )
                        seeds.append(
                            Config.from_dict(
                                {
                                    **static_twin.config,
                                    TCGEN05_REGION_SPLIT_K_CONFIG_KEY: static_split,
                                }
                            )
                        )
                clc_split = _merged_split(
                    state, clc_tile[0], clc_tile[1], bk, pairs_per_wave, greedy=True
                )
                if clc_split is not None:
                    seeds.append(
                        Config.from_dict(
                            {
                                **clc_seed.config,
                                TCGEN05_REGION_SPLIT_K_CONFIG_KEY: clc_split,
                            }
                        )
                    )
        if l2_grouped_ok and not clc_emitted:
            clc_l2_seed = _region_merge_seed(
                fragments,
                indices,
                (bm, bn, bk),
                depth,
                len(roots),
                None,
                TCGEN05_REGION_PID_TYPE_CLC,
            )
            clc_l2_dict = {**clc_l2_seed.config, "l2_groupings": [4] * len(roots)}
            if repair._region_clc_supported(state, clc_l2_dict):
                seeds.append(Config.from_dict(clc_l2_dict))
    m_pair = _merged_m_pair_seed(state, fragments, indices)
    if m_pair is not None:
        seeds.append(m_pair)
    aligned = _merged_aligned_n_seed(
        state, fragments, indices, placement if aux_regions else None
    )
    if aligned is not None:
        seeds.append(aligned)
    seeds.extend(_merged_one_cta_aligned_n_seeds(state, fragments, indices))
    return seeds


def _merged_m_pair_seed(
    state: CuteTcgen05Config,
    fragments: Sequence[BlockSizeFragment],
    indices: Sequence[Sequence[int]],
) -> Config | None:
    """M-paired 512x256x64 merged seed for independent plain 16-bit GEMM
    roots over whole 512-row M tiles and TMA-legal outputs.  Each work tile
    shares B across two 256-row UMMA subtiles, halving B's L2 traffic and
    raising sustained clocks at the power cap (bf16 4096x7168 into
    N=(1536, 576): 72 pairs fill 0.95 of a wave on 76 SM pairs, 70.56/78.31 us
    at 1640 MHz vs 73.28/83.32 us at 1524 MHz on 256x256 pairs, GB300).
    Offered where the 512x256 grid fills at least three quarters of a wave
    and keeps at least three quarters of its tiles inside N."""
    if state.epilogue_fanout_plans:
        return None
    bm = 2 * TCGEN05_TWO_CTA_BLOCK_M
    bn = TCGEN05_TWO_CTA_BLOCK_N
    bk = 64
    shapes = state.materialized_matmul_shapes
    if len(shapes) < 2:
        return None
    pairs_per_wave = facts._sm_pairs(state)
    pairs = 0
    useful = 0
    depth = 16
    k_blocks = 0
    for region, ((m, n, k), (mi, ni, ki)) in enumerate(
        zip(shapes, indices, strict=True)
    ):
        if (
            not smem.region_m_pair_root_eligible(state, region)
            or k % bk
            or not fragments[mi].low <= bm <= fragments[mi].high
            or not fragments[ni].low <= bn <= fragments[ni].high
            or not fragments[ki].low <= bk <= fragments[ki].high
        ):
            return None
        pipeline_facts = state.materialized_pipeline_facts[region]
        assert pipeline_facts is not None
        pairs += (m // bm) * -(-n // bn)
        useful += m * n
        k_blocks = max(k_blocks, k // bk)
        depth = min(
            depth,
            max_pipeline_ab_stages(
                pipeline_facts,
                bm=bm,
                bn=bn,
                bk=bk,
                c_stages=2,
                acc_stages=2,
                aux_load_placement=TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT,
            ),
        )
    if pairs <= pairs_per_wave:
        depth = min(depth, k_blocks)
    if depth <= 0 or pairs * 4 < pairs_per_wave * 3 or useful * 4 < pairs * bm * bn * 3:
        return None
    return _region_merge_seed(
        fragments,
        indices,
        (bm, bn, bk),
        depth,
        len(shapes),
        None,
        TCGEN05_REGION_PID_TYPE_PERSISTENT_BLOCKED,
    )


def _merged_one_cta_aligned_n_seeds(
    state: CuteTcgen05Config,
    fragments: Sequence[BlockSizeFragment],
    indices: Sequence[Sequence[int]],
) -> list[Config]:
    """The merged one-CTA aligned-N seeds at the winning width
    (``facts.region_one_cta_aligned_n_widths``) for 64-row plain K-major
    roots, at each K packet (64, 128) with the deepest AB ring every root's
    plan fits. bf16 64x8192 into N = (8192, 1024, 1024): 64x80x64 at 12
    stages runs 28.42 us (hv_seg 31.42); 64x4096 into (4096, 1024, 1024):
    64x48x64 at 14 stages runs 10.32 us (GB300)."""
    widths = facts.region_one_cta_aligned_n_widths(state)
    if not widths:
        return []
    width = widths[0]
    count = len(indices)
    seeds: list[Config] = []
    for bk in ONE_CTA_ALIGNED_N_BLOCK_KS:
        base = _region_merge_seed(
            fragments,
            indices,
            (TCGEN05_ONE_CTA_MIN_BLOCK_M, carrier_n(width), bk),
            2,
            count,
            None,
            TCGEN05_REGION_PID_TYPE_PERSISTENT_BLOCKED,
        )
        values = facts.merged_one_cta_aligned_n_config(
            state,
            dict(base.config),
            width,
            block_m=TCGEN05_ONE_CTA_MIN_BLOCK_M,
            block_k=bk,
        )
        plans = facts.merged_aligned_n_plans(state, values)
        if plans is None:
            continue
        values["tcgen05_region_ab_stages"] = [
            min(plan.max_ab_stages for plan in plans)
        ] * count
        seeds.append(Config.from_dict(values))
    return seeds


def _merged_aligned_n_seed(
    state: CuteTcgen05Config,
    fragments: Sequence[BlockSizeFragment],
    indices: Sequence[Sequence[int]],
    placement: str | None,
) -> Config | None:
    """The merged launch on the aligned-N family's tile
    (``facts.merged_aligned_n_config``), at the physical width whose tiles
    over every root fill the waves best (``merged_pair_tile_wave_cost``),
    where it leads every power-of-two pair tile by
    ``TCGEN05_ALIGNED_N_CLIPPED_MIN_GAIN``: bf16 1000x2880 into N = 4096,
    512, 512 takes 256x144 pairs (148 tiles, 1.95 waves of 76 pairs) over
    256x256 (80 tiles, 1.05 waves), 28% less; 4096x3584 into 3584, 512, 512
    keeps 256x256 (288 tiles, 3.8 waves).  The AB ring is the deepest every
    root's plan fits."""
    widths = facts.region_aligned_n_widths(state)
    if not widths:
        return None
    shapes = state.materialized_matmul_shapes
    pairs = facts._sm_pairs(state)

    def cost(width: int, block_m: int) -> float:
        return merged_pair_tile_wave_cost(
            shapes,
            width=width,
            block_m=block_m,
            sm_pairs=pairs,
            batches=state.materialized_matmul_batches,
        )

    width = min(
        widths, key=lambda value: (cost(value, TCGEN05_TWO_CTA_BLOCK_M), -value)
    )
    reference = min(
        cost(bn, bm) for bm in (128, TCGEN05_TWO_CTA_BLOCK_M) for bn in (64, 128, 256)
    )
    if cost(width, TCGEN05_TWO_CTA_BLOCK_M) > reference * (
        1 - TCGEN05_ALIGNED_N_CLIPPED_MIN_GAIN
    ):
        return None
    count = len(indices)
    base = _region_merge_seed(
        fragments,
        indices,
        (
            TCGEN05_TWO_CTA_BLOCK_M,
            carrier_n(width),
            DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K,
        ),
        2,
        count,
        placement,
        TCGEN05_REGION_PID_TYPE_PERSISTENT_BLOCKED,
    )
    values = facts.merged_aligned_n_config(state, dict(base.config), width)
    plans = facts.merged_aligned_n_plans(state, values)
    if plans is None:
        return None
    values["tcgen05_region_ab_stages"] = [
        min(plan.max_ab_stages for plan in plans)
    ] * count
    return Config.from_dict(values)


def _region_merge_seed(
    fragments: Sequence[BlockSizeFragment],
    indices: Sequence[Sequence[int]],
    tile: tuple[int, int, int],
    depth: int,
    count: int,
    placement: str | None,
    pid_type: str,
) -> Config:
    """The merged seed on ``tile`` (every root's M, N and K blocks) and AB
    ring ``depth``, each region launch on ``pid_type``."""
    blocks = [fragment.default() for fragment in fragments]
    for root_indices in indices:
        for index, value in zip(root_indices, tile, strict=True):
            blocks[index] = value
    values: dict[str, Any] = {
        "block_sizes": blocks,
        "pid_type": "flat",
        TCGEN05_MERGE_ROOTS_CONFIG_KEY: True,
        TCGEN05_REGION_PID_TYPES_CONFIG_KEY: [pid_type] * count,
        TCGEN05_CTA_GROUP_CONFIG_KEY: "two",
        "tcgen05_cluster_m": 2,
        "tcgen05_cluster_n": 1,
        "tcgen05_ab_stages": 2,
        "tcgen05_region_ab_stages": [depth] * count,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
        "tcgen05_num_epi_warps": 4,
        TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: (
            Tcgen05PersistenceModel.NON_PERSISTENT.value
        ),
        TCGEN05_STRATEGY_CONFIG_KEY: (Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value),
        TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY: (Tcgen05LayoutStrategy.DEFAULT.value),
    }
    if placement is not None:
        values[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = placement
    return Config(**values)


def _merged_makespans(
    state: CuteTcgen05Config,
    bm: int,
    bn: int,
    bk: int,
    pairs: int,
    splits: Sequence[int] | None = None,
) -> tuple[int, int, bool]:
    """The merged launch's finish on ``bm x bn x bk`` pairs by the tile-cost
    model of ``_merged_dealing_stats``: the static round-robin sweep's, the
    CLC schedule's greedy dealing's, and whether the units cost unequal K.

    A root split ``splits[root]`` ways (``tcgen05_region_split_k``) runs
    that many units a tile, each of ``ceil(K blocks / split)`` blocks plus
    ``TCGEN05_MERGED_SPLIT_EXCHANGE_BLOCKS`` for its partials' exchange.
    Roots deal in descending order of per-unit K (``ceil(K / split)``,
    program order among ties), matching ``merged_roots.merge_stage_launches``."""
    root_entries: list[tuple[int, int, int]] = []
    shapes = state.materialized_matmul_shapes
    k_part_sizes = state.materialized_matmul_k_part_sizes
    k_totals = state.materialized_matmul_k_totals
    for root, ((m, n, k), batch) in enumerate(
        zip(
            shapes,
            state.materialized_matmul_batches or (1,) * len(shapes),
            strict=True,
        )
    ):
        tiles = -(-m // bm) * -(-n // bn) * max(batch, 1)
        split = splits[root] if splits is not None else 1
        k_cost = k_totals[root] if root < len(k_totals) else k
        if root < len(k_part_sizes):
            k_blocks = sum(-(-kp // bk) for kp in k_part_sizes[root])
        else:
            k_blocks = -(-k_cost // bk)
        cost = -(-k_blocks // split) + TCGEN05_MERGED_TILE_FIXED_BLOCKS
        if split > 1:
            cost += TCGEN05_MERGED_SPLIT_EXCHANGE_BLOCKS
        root_entries.append((-(-k_cost // split), cost, tiles * split))
    ordered = [
        cost
        for _unit_k, cost, count in sorted(root_entries, key=lambda entry: -entry[0])
        for _ in range(count)
    ]
    static = [0] * pairs
    for index, cost in enumerate(ordered):
        static[index % pairs] += cost
    greedy = [0] * pairs
    for cost in ordered:
        heapq.heappush(greedy, heapq.heappop(greedy) + cost)
    return max(static), max(greedy), len({cost for _uk, cost, _n in root_entries}) > 1


def _merged_dealing_stats(
    state: CuteTcgen05Config, bm: int, bn: int, bk: int, pairs: int
) -> tuple[float, int]:
    """How much sooner the CLC schedule's greedy dealing finishes the merged
    launch on ``bm x bn x bk`` pairs than the static sweep, and how many
    K-elements per CTA pair greedy dealing saves, by a tile-cost model.

    The merged tile list puts the roots longest K first
    (``merged_roots.merge_stage_launches``); the static schedulers deal it
    round-robin (tile ``i`` to CTA pair ``i % pairs``) while the hardware
    scheduler hands each pair the next tile as it frees up. A tile costs its
    K blocks plus ``TCGEN05_MERGED_TILE_FIXED_BLOCKS`` (prologue and
    epilogue). Independent roots 384x512x4096 twice beside 4096x512x384
    twice on 128x128x64 pairs: 24 tiles of 64 K blocks, then
    256 of 6; round-robin gives the first 24 pairs a long tile and their
    share of the short ones, 1.40x the greedy finish (1.13x on 128x256
    pairs, 1.20x on 128x64). Roots of one K deal alike either way (1.0x, 0).
    The model leaves out the epilogue overlapping the next tile's mainloop
    and the bandwidth the pairs share, so it overstates the gain
    (``TCGEN05_MERGED_CLC_MIN_GAIN``); imbalanced roots measured 1.05x. On
    long multi-wave launches, fixed CLC overhead is amortized once
    ``(static - greedy) * bk >= TCGEN05_MERGED_CLC_LONG_MIN_SAVED_K``.
    """
    static, greedy, unequal = _merged_makespans(state, bm, bn, bk, pairs)
    if not unequal or greedy <= 0:
        return 1.0, 0
    return static / greedy, max(0, static - greedy) * bk


def _merged_split(
    state: CuteTcgen05Config, bm: int, bn: int, bk: int, pairs: int, *, greedy: bool
) -> list[int] | None:
    """The ``tcgen05_region_split_k`` entries a merged launch on ``bm x bn x
    bk`` pairs gains most from, by the tile-cost model (``_merged_makespans``;
    ``greedy``: the CLC schedule's dealing, else the static sweep's), where
    it finishes ``TCGEN05_MERGED_SPLIT_MIN_GAIN`` sooner than unsplit; else
    ``None``.

    Only the splittable (non-K-parts) root of the most K blocks a tile splits
    (one split workspace a launch), 2 to 4 ways, when it fits the persistent-split
    envelope (whole tiles, unbatched, accumulator-only TMA store): its long tiles
    bound the finish, and when its per-unit K still exceeds the short roots' its
    units deal first and overlap their exchange with those tiles.  On 74 pairs,
    dX 8192x1024x1024 beside dW 1024x1024x8192 on its seeded
    256x256x64 pairs: static finishes at 150 blocks, four dW splits at 79;
    on 128x256x64 pairs, static 188 -> 149 with two splits (GB200: 29.4 ->
    24.7 us) while greedy is already 133 and gains nothing.  dX 16384x768x768 beside dW 768x768x16384 on its seeded 256x256x64 pairs:
    static 289 -> 118 blocks with four splits; on 128x256x128 pairs, greedy
    131 -> 88 with three splits."""
    shapes = state.materialized_matmul_shapes
    if len(shapes) < 2 or len(state.materialized_pipeline_facts) != len(shapes):
        return None
    splittable = [
        index for index in range(len(shapes)) if not state.region_is_k_parts(index)
    ]
    if not splittable:
        return None
    k_blocks = [-(-k // bk) for _m, _n, k in shapes]
    root = max(splittable, key=lambda index: k_blocks[index])
    m, n, k = shapes[root]
    batches = state.materialized_matmul_batches
    has_passthrough = state.materialized_matmul_has_leading_passthrough
    pipeline = state.materialized_pipeline_facts[root]
    if (
        bm > 256
        or any(sm % bm != 0 or sn % bn != 0 or sk % bk != 0 for sm, sn, sk in shapes)
        or (root < len(batches) and batches[root] != 1)
        or (root < len(has_passthrough) and has_passthrough[root])
        or (greedy and (m // bm) * (n // bn) >= max(1, state.config_spec.num_sm // 2))
        or pipeline is None
        or pipeline.has_auxiliary_loads
        or root >= len(state.materialized_output_tma_legal)
        or not state.materialized_output_tma_legal[root]
    ):
        return None
    pick = 1 if greedy else 0
    base = _merged_makespans(state, bm, bn, bk, pairs)[pick]
    best: tuple[int, list[int]] | None = None
    for split in (2, 3, 4):
        if k_blocks[root] < split:
            break
        splits = [1] * len(shapes)
        splits[root] = split
        finish = _merged_makespans(state, bm, bn, bk, pairs, splits)[pick]
        if best is None or finish < best[0]:
            best = (finish, splits)
    if best is None or base < best[0] * TCGEN05_MERGED_SPLIT_MIN_GAIN:
        return None
    return best[1]


def region_one_cta_seed_configs(
    state: CuteTcgen05Config, *, per_root_seeded: bool, merge_seeded: bool
) -> list[Config]:
    """One-CTA persistent GEMM launches of an ordered chain.

    The two-CTA region seeds take only the CTA-pair tiles, 64 to 256 wide
    and whole for a batched launch.  A chain whose outputs fit none of them
    -- a skinny M computed transposed, its 16 rows on the MMA's N side --
    runs the static persistent one-CTA pipeline instead
    (``smem._materialized_one_cta_stage_limits``).  Where the two-CTA seeds
    leave the per-launch recipe out (``region_two_cta_seed_configs``,
    ``per_root_seeded`` false), per
    K tile (64 and 128) every launch persistent on the one-CTA tile that
    fills the machine best over the launch's batches (the fullest last wave
    of CTAs, three quarters counting as full; then the widest tile, the
    128-row instruction among equals); where they leave the merged launch
    out (``region_merge_seed_configs``, ``merge_seeded`` false), or where
    every root has 64 rows (any 128/256-row pair wastes at least half of M),
    independent roots as one merged launch (``tcgen05_merge_roots``) on the
    tile the roots fill best together (admitting a partial last N tile over
    plain 16-bit unbatched roots).  Each runs the deepest ring the launches'
    budgets fit, up to the longest root's K blocks.
    """
    if surface.region_pid_type_choices(state) is None:
        return []
    skinny_64_m_merge = (
        len(state.materialized_matmul_shapes) >= 2
        and state.region_merge_search_enabled
        and all(
            m == TCGEN05_ONE_CTA_MIN_BLOCK_M
            for m, _n, _k in state.materialized_matmul_shapes
        )
    )
    skinny_n_merge = (
        len(state.materialized_matmul_shapes) >= 2
        and state.region_merge_search_enabled
        and all(
            n < TCGEN05_ONE_CTA_MIN_BLOCK_M
            for _m, n, _k in state.materialized_matmul_shapes
        )
    )
    skinny_one_cta_merge = skinny_64_m_merge or skinny_n_merge
    if per_root_seeded and merge_seeded and not skinny_one_cta_merge:
        return []
    spec = state.config_spec
    fragments = [
        cast("BlockSizeFragment", item._fragment(spec)) for item in spec.block_sizes
    ]
    ctas_per_wave = max(1, state.device_sm_count or 148)
    roots = list(
        zip(
            state.materialized_matmul_block_ids,
            state.materialized_matmul_shapes,
            strict=True,
        )
    )
    batches = state.materialized_matmul_batches or (1,) * len(roots)
    indices = [
        [spec.block_sizes.block_id_to_index(axis) for axis in axes]
        for axes, _shape in roots
    ]
    count = len(roots)
    tiles = [(bm, bn) for bm in (128, 64) for bn in (256, 128, 64, 32, 16)]

    def score_root(root: int, bm: int, bn: int) -> tuple[float, int, int]:
        """One root's launch on its own: the fullest last wave of CTAs
        (three quarters counting as full), then the widest tile, then the
        128-row instruction."""
        (_axes, (m, n, _k)), batch = roots[root], batches[root]
        ctas = (m // bm) * (n // bn) * max(batch, 1)
        waves = -(-ctas // ctas_per_wave)
        return (min(ctas / (waves * ctas_per_wave), 0.75), bm * bn, int(bm == 128))

    def fits(root: int, bm: int, bn: int, bk: int) -> bool:
        m, n, k = roots[root][1]
        mi, ni, ki = indices[root]
        return (
            m % bm == 0
            and n % bn == 0
            and k % bk == 0
            and fragments[mi].low <= bm <= fragments[mi].high
            and fragments[ni].low <= bn <= fragments[ni].high
            and fragments[ki].low <= bk <= fragments[ki].high
        )

    def seed(chosen: list[tuple[int, int]], bk: int, merge: bool) -> Config | None:
        blocks = [fragment.default() for fragment in fragments]
        for root_indices, (bm, bn) in zip(indices, chosen, strict=True):
            for index, value in zip(root_indices, (bm, bn, bk), strict=True):
                blocks[index] = value
        values: dict[str, Any] = {
            "block_sizes": blocks,
            "pid_type": "flat",
            TCGEN05_REGION_PID_TYPES_CONFIG_KEY: ["persistent_blocked"] * count,
            TCGEN05_CTA_GROUP_CONFIG_KEY: "auto",
            "tcgen05_cluster_m": 1,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 2,
            "tcgen05_region_ab_stages": [1] * count,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
            "tcgen05_num_epi_warps": 4,
            TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: (
                Tcgen05PersistenceModel.NON_PERSISTENT.value
            ),
            TCGEN05_STRATEGY_CONFIG_KEY: (Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value),
            TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY: (Tcgen05LayoutStrategy.DEFAULT.value),
        }
        if merge:
            values[TCGEN05_MERGE_ROOTS_CONFIG_KEY] = True
        limits = smem._materialized_one_cta_stage_limits(state, values)
        if limits is None:
            return None
        k_blocks = [k // bk for _axes, (_m, _n, k) in roots]
        if merge:
            # One ring for every root: a root of few K blocks refills it
            # from its next tiles, so the longest root's K bounds the depth.
            depth = min(*limits, max(k_blocks))
            values["tcgen05_region_ab_stages"] = [depth] * count
        else:
            values["tcgen05_region_ab_stages"] = list(
                starmap(min, zip(limits, k_blocks, strict=True))
            )
        return Config(**values)

    seeds: list[Config] = []
    for bk in (64, 128):
        chosen: list[tuple[int, int]] = []
        for root in range(count):
            best: tuple[tuple[float, int, int], tuple[int, int]] | None = None
            for bm, bn in tiles:
                if not fits(root, bm, bn, bk):
                    continue
                key = score_root(root, bm, bn)
                if best is None or key > best[0]:
                    best = (key, (bm, bn))
            if best is None:
                break
            chosen.append(best[1])
        else:
            per_root = None if per_root_seeded else seed(chosen, bk, merge=False)
            if per_root is not None:
                seeds.append(per_root)
        if (
            (merge_seeded and not skinny_one_cta_merge)
            or count < 2
            or not state.region_merge_search_enabled
        ):
            continue
        # Plain 16-bit unbatched roots may merge across a partial last N
        # tile on one CTA (``smem._materialized_one_cta_stage_limits``):
        # bf16 64x4096 into N=(8192, 8) takes 64x64x64 at 12 stages (129
        # CTAs, one wave, 12.57 us vs 16.27 on 256x144 pairs, GB300).
        one_cta_n_edge_ok = (
            len(state.materialized_pipeline_facts) == count
            and all(
                pf is not None
                and pf.input_dtype_bytes == 2
                and not pf.has_auxiliary_loads
                for pf in state.materialized_pipeline_facts
            )
            and all(batch == 1 for batch in batches)
        )
        one_cta_m_edge_ok = one_cta_n_edge_ok and all(
            pf is not None and pf.output_column_major
            for pf in state.materialized_pipeline_facts
        )
        merged_tiles = (
            [(TCGEN05_ONE_CTA_MIN_BLOCK_M, bn) for bn in (256, 128, 64, 32, 16)]
            if merge_seeded and skinny_64_m_merge and not skinny_n_merge
            else tiles
        )
        merged_candidates: list[tuple[int, int, float, float]] = []
        for bm, bn in merged_tiles:
            if not all(
                (
                    fits(root, bm, bn, bk)
                    or (
                        one_cta_n_edge_ok
                        and roots[root][1][0] % bm == 0
                        and roots[root][1][2] % bk == 0
                        and fragments[indices[root][0]].low
                        <= bm
                        <= fragments[indices[root][0]].high
                        and fragments[indices[root][1]].low
                        <= bn
                        <= fragments[indices[root][1]].high
                        and fragments[indices[root][2]].low
                        <= bk
                        <= fragments[indices[root][2]].high
                    )
                    or (
                        one_cta_m_edge_ok
                        and not state.region_is_k_parts(root)
                        and roots[root][1][1] % bn == 0
                        and roots[root][1][2] % bk == 0
                        and fragments[indices[root][0]].low
                        <= bm
                        <= fragments[indices[root][0]].high
                        and fragments[indices[root][1]].low
                        <= bn
                        <= fragments[indices[root][1]].high
                        and fragments[indices[root][2]].low
                        <= bk
                        <= fragments[indices[root][2]].high
                    )
                )
                for root in range(count)
            ):
                continue
            ctas = sum(
                -(-m // bm) * -(-n // bn) * max(batch, 1)
                for (_axes, (m, n, _k)), batch in zip(roots, batches, strict=True)
            )
            useful = sum(
                m * n * max(batch, 1)
                for (_axes, (m, n, _k)), batch in zip(roots, batches, strict=True)
            )
            waves = -(-ctas // ctas_per_wave)
            merged_candidates.append(
                (bm, bn, ctas / (waves * ctas_per_wave), useful / (ctas * bm * bn))
            )
        if merged_candidates:
            best_inside = max(entry[3] for entry in merged_candidates)
            merged_best = max(
                merged_candidates,
                key=lambda entry: (
                    min(entry[2], 0.70)
                    * (
                        best_inside
                        if best_inside - entry[3]
                        < TCGEN05_MERGED_SEED_PADDING_TOLERANCE
                        else entry[3]
                    ),
                    entry[0] * entry[1],
                    entry[3],
                    int(entry[0] == 128),
                ),
            )
            merged_seed = seed(
                [(merged_best[0], merged_best[1])] * count, bk, merge=True
            )
            if merged_seed is not None:
                seeds.append(merged_seed)
    return seeds


def _region_two_cta_aux_mechanism_seeds(
    state: CuteTcgen05Config,
    base: dict[str, Any],
    *,
    bk: int,
    fragments: list[BlockSizeFragment],
    pairs_per_wave: int,
) -> list[Config]:
    """Twins of an all-persistent chain seed that prefetch the auxiliary operand.

    The epilogue of a GEMM launch with an exact-shape auxiliary operand
    (a relu-backward mask, a residual) reads that operand per subtile
    through registers, after the accumulator wait exposes each read's
    latency: on the squeeze_and_excitation_net backward chain the mask
    read was 2.85 us of a 9.7 us launch (flushed), the GEMM alone 6.85.
    The mechanisms that hide it -- the register prefetch ring
    (``tcgen05_aux_prefetch_subtiles``), the whole-fragment hoist
    (``tcgen05_aux_fragment_hoist``) and the epilogue-issued aux ring
    (``tcgen05_aux_load_mode="epi_tma"``) -- render on the 256-row
    CtaGroup.TWO pair tile (the 128-row pair's 64-row per-CTA epilogue
    is outside their validated envelope), so each twin moves the chain's
    auxiliary launches onto their 256-row tile at the deepest AB ring
    the region budget fits beside the launch's rings and adds one
    mechanism; the other launches keep the base seed's tiles.  Twins the
    normalizer would refuse (no 256-row tile, a fragment over the
    register budget, an aux operand the TMA cannot address) are left
    out.
    """
    spec = state.config_spec
    aux_regions = [
        region
        for region in range(len(state.materialized_matmul_block_ids))
        if facts.region_has_exact_aux(state, region)
    ]
    # The mechanisms' own admission starts from the kernel-level detector
    # (``exact_shape_aux_kernel_detected``: one compatible store value
    # whose exact-shape operands match the output); a chain it declines
    # (two GEMM launches with their own aux operands) takes no twin.
    if not aux_regions or not state.exact_shape_aux_kernel_detected:
        return []
    blocks = list(cast("list[int]", base["block_sizes"]))
    tiles: dict[int, tuple[int, int]] = {}
    for region in aux_regions:
        axes = state.materialized_matmul_block_ids[region]
        m, n, _k = state.materialized_matmul_shapes[region]
        indices = [spec.block_sizes.block_id_to_index(axis) for axis in axes]
        tile = _region_two_cta_tile(
            m,
            n,
            (fragments[indices[0]], fragments[indices[1]]),
            pairs_per_wave=pairs_per_wave,
            rows=TCGEN05_TWO_CTA_BLOCK_M,
        )
        if tile is None:
            return []
        tiles[region] = tile
        blocks[indices[0]], blocks[indices[1]] = tile

    def depths(aux_load_mode: str, placement: str) -> list[int] | None:
        stages = list(cast("list[int]", base["tcgen05_region_ab_stages"]))
        for region, (bm, bn) in tiles.items():
            pipeline_facts = state.materialized_pipeline_facts[region]
            assert pipeline_facts is not None
            depth = min(
                state.materialized_matmul_shapes[region][2] // bk,
                max_pipeline_ab_stages(
                    pipeline_facts,
                    bm=bm,
                    bn=bn,
                    bk=bk,
                    c_stages=2,
                    acc_stages=2,
                    aux_load_placement=placement,
                    aux_load_mode=aux_load_mode,
                ),
            )
            if depth <= 0:
                return None
            stages[region] = depth
        return stages

    seeds: list[Config] = []
    pre_acc_wait = TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
    placement = cast(
        "str",
        base.get(
            TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY,
            TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT,
        ),
    )
    # The register ring and the hoist read ahead of the accumulator wait.
    simt_stages = depths(TCGEN05_AUX_LOAD_MODE_SIMT, pre_acc_wait)
    if simt_stages is not None and state.aux_loads_on_every_store:
        twin: dict[str, Any] = {
            **base,
            "block_sizes": list(blocks),
            "tcgen05_region_ab_stages": simt_stages,
            TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY: pre_acc_wait,
        }
        limit = smem.aux_prefetch_depth_limit(state, twin)
        if limit:
            ring: dict[str, Any] = {
                **twin,
                TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY: limit,
            }
            seeds.append(Config(**ring))
        hoisted: dict[str, Any] = {
            **twin,
            TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY: True,
        }
        if repair.aux_fragment_hoist_admissible(state, hoisted):
            seeds.append(Config(**hoisted))
        # The hoist alone also renders on the 128-row pair's 64-row
        # per-CTA fragment (the hoist is not a subtile-loop rewrite), so
        # the base seed's own tiles take it where the fragment fits the
        # register budget.
        hoisted = {
            **base,
            TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY: pre_acc_wait,
            TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY: True,
        }
        if hoisted["block_sizes"] != blocks and repair.aux_fragment_hoist_admissible(
            state, hoisted
        ):
            seeds.append(Config(**hoisted))
    # The epilogue-issued ring stages the operand through SMEM, at the
    # deepest AB ring that fits beside its rings; either placement.
    epi_tma_stages = depths(TCGEN05_AUX_LOAD_MODE_EPI_TMA, placement)
    if epi_tma_stages is not None and state.exact_aux_tma_provable:
        staged: dict[str, Any] = {
            **base,
            "block_sizes": list(blocks),
            "tcgen05_region_ab_stages": epi_tma_stages,
            TCGEN05_AUX_LOAD_MODE_CONFIG_KEY: TCGEN05_AUX_LOAD_MODE_EPI_TMA,
        }
        if repair.epi_tma_refusal(state, staged) is None:
            seeds.append(Config(**staged))
    return seeds


def _paired_pipeline_seed_configs(
    state: CuteTcgen05Config, *, acc_stages: int = 2
) -> list[Config]:
    if (
        not surface.paired_pipeline_search_enabled(state)
        or state.tile_factor is not None
    ):
        return []
    pipeline_facts = state.pipeline_smem_facts
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    assert pipeline_facts is not None and extents is not None and fragments is not None
    m, n, k = cast("tuple[int, int, int]", extents)
    pid = (
        "persistent_blocked"
        if "persistent_blocked" in state.allowed_pid_types
        else facts._preferred_persistent_pid_type(state)
    )
    if pid is None:
        return []
    seeds: list[Config] = []
    # A batch of matrices over an M edge, an N edge or a K tail
    # (``search_plan.batched_pair128_matrix``) seeds a matrix's only, partial
    # M tile, the partial last M tile of a taller matrix on the 128-row pairs,
    # partial last N tiles and the partial last k-block past the first: the
    # pair's TMA loads zero-fill each matrix's A rows past M, its B rows past
    # N and its K tail, and its 3-D TMA store clips the M and N edges.
    ragged = state.batched_pair128_matrix
    m_edge_pair128 = surface.unbatched_pair128_m_edge_admitted(state)
    # A batched matrix's N that one 128-row pair tile covers is seeded on
    # that width alone (``repair.batched_pair128_whole_n_tile``, which the
    # search's repair projects every sampled 128-row pair onto).
    whole_n = repair.batched_pair128_whole_n_tile(state)
    # Matrices each one such pair tile over K <= 128 keep four C stages
    # (``repair.batched_pair128_c_stages``), the pair's rings sized beside them.
    pair128_c_stages = repair.batched_pair128_c_stages(state)
    # Matrices each one such pair tile over two or more 64-deep k-blocks
    # (``repair.batched_pair128_one_tile_matrices``) are also seeded with four
    # tiles' k-blocks in the AB ring beside the shallowest and deepest: bf16
    # 512 x [80, 128] @ [128, 128] ran [1, 128, 128, 64] ab6 / 7 / 8 / 9 / 12
    # c4 at 0.980 / 0.986 / 0.991 / 0.978 / 0.962 of cuBLAS (GB300, CUDA
    # graphs over cold inputs, in one process).
    one_tile = repair.batched_pair128_one_tile_matrices(state)
    for bm in (128, 256):
        for bn in (64, 128, 256):
            for bk in (
                (64, 128, 256) if pipeline_facts.input_dtype_bytes == 1 else (64, 128)
            ):
                values = (bm, bn, bk)
                if (
                    whole_n is not None
                    and bm == 128
                    and (
                        bn != whole_n or bk != repair.batched_pair128_block_k(state, bk)
                    )
                ):
                    continue
                if any(
                    (
                        pipeline_facts.input_dtype_bytes != 1
                        and extent % value != 0
                        and not (
                            (ragged or m_edge_pair128)
                            and axis == 0
                            and (
                                (ragged and extent < value)
                                or value == TCGEN05_TWO_CTA_BLOCK_M // 2
                            )
                        )
                        and not (ragged and axis == 1)
                        and not (ragged and axis == 2 and extent > value)
                    )
                    or not fragment.low <= value <= fragment.high
                    for axis, (extent, value, fragment) in enumerate(
                        zip((m, n, k), values, fragments, strict=True)
                    )
                ):
                    continue
                if pipeline_facts.input_dtype_bytes == 1 and not (
                    facts._fp8_paired_pipeline_tile_supported(state, bm, bn, bk)
                ):
                    continue
                block_sizes = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
                if block_sizes is None:
                    continue
                # A 128-row pair beside a column-major output reads its
                # row operands per subtile after the wait
                # (``pre_acc_wait_column_major_half_pair``).
                placements = (
                    ("post_acc_wait", "pre_acc_wait")
                    if pipeline_facts.has_auxiliary_loads
                    and not (pipeline_facts.output_column_major and bm == 128)
                    else ("post_acc_wait",)
                )
                # The epilogue-issued aux ring (``epi_tma``) is a second
                # aux mode on the 256-row pair tiles that stage an
                # exact-shape operand: seeded at the deepest AB ring the
                # model fits beside the rings, with both placements.
                aux_modes: tuple[str, ...] = (TCGEN05_AUX_LOAD_MODE_SIMT,)
                if (
                    pipeline_facts.ring_aux_itemsizes
                    and state.exact_aux_tma_provable
                    and bm == TCGEN05_TWO_CTA_BLOCK_M
                    and pipeline_facts.input_dtype_bytes == 2
                ):
                    aux_modes = (
                        TCGEN05_AUX_LOAD_MODE_SIMT,
                        TCGEN05_AUX_LOAD_MODE_EPI_TMA,
                    )
                c_stages = (
                    pair128_c_stages
                    if pair128_c_stages is not None and bm == 128
                    else 2
                )
                for placement in placements:
                    for aux_mode in aux_modes:
                        maximum = max_pipeline_ab_stages(
                            pipeline_facts,
                            bm=bm,
                            bn=bn,
                            bk=bk,
                            c_stages=c_stages,
                            acc_stages=acc_stages,
                            max_stages=paired_pipeline_max_ab_stages(pipeline_facts),
                            aux_load_placement=placement,
                            aux_load_mode=aux_mode,
                        )
                        # Include shallow and deepest fitting rings without
                        # changing the C/accumulator allocation or store
                        # protocol; the staged ring takes the deepest only.
                        depths = (
                            (maximum,)
                            if aux_mode == TCGEN05_AUX_LOAD_MODE_EPI_TMA
                            else (min(2, maximum), maximum)
                        )
                        if one_tile and bm == 128:
                            depths = (
                                *depths,
                                min(4 * -(-k // bk), maximum),
                            )
                        # nvjet's 2x2 clusters stage the same pair tiles
                        # 64 deep in K (``128x256_64x6_2x2_2cta``): the
                        # deepest bk=64 SIMT ring gets a 2x2 twin where
                        # the pair tile is inside the 4-CTA envelope
                        # (256 rows, whole N-tile pairs, full static
                        # tiles).  The twin's render is the pair's with
                        # the cluster lines changed, so the ring depth
                        # carries over.
                        # The epilogue-issued aux ring takes the same
                        # twin: its deepest bk=64 ring beside the aux
                        # rings is the shape nvjet's addmm runs
                        # (``128x256_64x6_2x2``), four stages here.
                        cluster_ns = (1,)
                        if (
                            bk == 64
                            and aux_mode
                            in (
                                TCGEN05_AUX_LOAD_MODE_SIMT,
                                TCGEN05_AUX_LOAD_MODE_EPI_TMA,
                            )
                            and all(
                                extent % value == 0
                                for extent, value in zip((m, n, k), values, strict=True)
                            )
                            and repair._pair_cluster_n2_is_valid(state, bm, bn)
                        ):
                            cluster_ns = (1, 2)
                        for stages in dict.fromkeys(depths):
                            if stages <= 0:
                                continue
                            for cluster_n in cluster_ns:
                                if cluster_n == 2 and stages != maximum:
                                    continue
                                seed = Config(
                                    block_sizes=block_sizes,
                                    pid_type=pid,
                                    tcgen05_cta_group="two",
                                    tcgen05_cluster_m=2,
                                    tcgen05_cluster_n=cluster_n,
                                    tcgen05_ab_stages=stages,
                                    tcgen05_c_stages=c_stages,
                                    tcgen05_acc_stages=acc_stages,
                                    tcgen05_persistence_model="static_persistent",
                                    tcgen05_strategy="role_local_monolithic",
                                    tcgen05_layout_strategy="default",
                                    tcgen05_tvm_ffi_launch=False,
                                    tcgen05_flat_role_coordinates=False,
                                    **dict.fromkeys(TCGEN05_LAYOUT_OVERRIDES_KEYS),
                                )
                                if m_edge_pair128:
                                    facts._drop_inactive_direct_entry_controls(
                                        state, seed.config
                                    )
                                if cluster_n == 2:
                                    # The 2x2 twin keeps its CTAs persistent
                                    # over the device's co-resident clusters
                                    # (``tcgen05_persistent_grid_cap``): the
                                    # pair cap would launch a second hardware
                                    # wave of one-tile CTAs (fp16
                                    # 4096x1024x1024 on the 256x128 pair tile:
                                    # 14.43 us vs 11.90 capped).
                                    seed.config[
                                        TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY
                                    ] = TCGEN05_PERSISTENT_GRID_CAP_RESIDENT_CLUSTERS
                                if pipeline_facts.has_auxiliary_loads:
                                    seed.config[
                                        TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY
                                    ] = placement
                                if aux_mode != TCGEN05_AUX_LOAD_MODE_SIMT:
                                    seed.config[TCGEN05_AUX_LOAD_MODE_CONFIG_KEY] = (
                                        aux_mode
                                    )
                                seeds.append(seed)
                                one_wave_deep_k = (
                                    not state.matmul_has_leading_passthrough
                                    and state.device_sm_count > 0
                                    and -(-m // bm) * -(-n // bn)
                                    <= state.device_sm_count // 2
                                    and k // bk > maximum
                                )
                                if (
                                    stages == maximum
                                    and c_stages == 2
                                    and one_wave_deep_k
                                    and pipeline_facts.input_dtype_bytes == 2
                                    and not state.epilogue_fanout_plans
                                    and bm == TCGEN05_TWO_CTA_BLOCK_M
                                ):
                                    # On 1-wave deep-K kernels (especially FP32
                                    # outputs whose 2-stage C ring costs 32 KiB),
                                    # a 1-stage C ring frees SMEM for an extra
                                    # AB pipeline stage while the deep K loop
                                    # hides the serialized final-tile TMA store
                                    # (e.g. bf16->fp32 768x3072x16384: 256x128
                                    # 2x2 ab=9 c=1 matches nvjet's 9-stage ring).
                                    c1_stages = max_pipeline_ab_stages(
                                        pipeline_facts,
                                        bm=bm,
                                        bn=bn,
                                        bk=bk,
                                        c_stages=1,
                                        acc_stages=acc_stages,
                                        max_stages=paired_pipeline_max_ab_stages(
                                            pipeline_facts
                                        ),
                                        aux_load_placement=placement,
                                        aux_load_mode=aux_mode,
                                    )
                                    if c1_stages > maximum:
                                        seeds.append(
                                            Config.from_dict(
                                                seed.config
                                                | {
                                                    "tcgen05_c_stages": 1,
                                                    "tcgen05_ab_stages": c1_stages,
                                                }
                                            )
                                        )
                                if (
                                    pipeline_facts.input_dtype_bytes == 1
                                    and pipeline_facts.epilogue_transcendental_ops > 0
                                    and not pipeline_facts.exchange_bytes
                                    and not pipeline_facts.has_col_exchange
                                    and not state.has_col_reduction_sink
                                    and (bm, bn, bk) == (256, 256, 128)
                                    and cluster_n == 1
                                    and stages == maximum
                                    and aux_mode == TCGEN05_AUX_LOAD_MODE_SIMT
                                ):
                                    # Transcendental-heavy FP8 epilogues (e.g.
                                    # scaled_mm + bias + GELU) are SFU-bound on
                                    # one 4-warp epilogue group; two epilogue
                                    # warp groups double SFU throughput while
                                    # keeping a 5-stage AB ring (GB300 4096^3:
                                    # 58.74 -> 46.95 us, 1.25x speedup).
                                    wg2_stages = max_pipeline_ab_stages(
                                        pipeline_facts,
                                        bm=bm,
                                        bn=bn,
                                        bk=bk,
                                        c_stages=c_stages,
                                        acc_stages=acc_stages,
                                        max_stages=paired_pipeline_max_ab_stages(
                                            pipeline_facts
                                        ),
                                        aux_load_placement=placement,
                                        aux_load_mode=aux_mode,
                                        epi_warp_groups=2,
                                    )
                                    if wg2_stages > 0:
                                        wg2_cand = {
                                            **seed.config,
                                            "tcgen05_ab_stages": wg2_stages,
                                            "tcgen05_epi_warp_groups": 2,
                                        }
                                        if (
                                            repair.epi_warp_groups_refusal(
                                                state, wg2_cand
                                            )
                                            is None
                                        ):
                                            seeds.append(Config.from_dict(wg2_cand))
                                split_c_stages = (
                                    repair.split_n_cluster_c_stages(state)
                                    if cluster_n == 2
                                    and (bm, bn, bk)
                                    == (
                                        TCGEN05_TWO_CTA_BLOCK_M,
                                        repair.TCGEN05_SPLIT_N_CLUSTER_BLOCK_N,
                                        64,
                                    )
                                    and aux_mode == TCGEN05_AUX_LOAD_MODE_SIMT
                                    else None
                                )
                                if split_c_stages is not None:
                                    # The cluster that splits a one-tile N
                                    # between its pairs also stages two tiles
                                    # of subtiles, beside the deepest A/B ring
                                    # that fits (bf16 401408x128x128: nine A/B
                                    # and four C stages, 0.992-0.995 of cuBLAS
                                    # against the twin's 0.985).
                                    split_stages = max_pipeline_ab_stages(
                                        pipeline_facts,
                                        bm=bm,
                                        bn=bn,
                                        bk=bk,
                                        c_stages=split_c_stages,
                                        acc_stages=acc_stages,
                                        max_stages=paired_pipeline_max_ab_stages(
                                            pipeline_facts
                                        ),
                                        aux_load_placement=placement,
                                        aux_load_mode=aux_mode,
                                    )
                                    if split_stages > 0:
                                        seeds.append(
                                            Config.from_dict(
                                                {
                                                    **seed.config,
                                                    "tcgen05_ab_stages": split_stages,
                                                    "tcgen05_c_stages": split_c_stages,
                                                }
                                            )
                                        )
                                if (
                                    cluster_n == 2
                                    and len(state.config_spec.l2_groupings) == 1
                                ):
                                    # The same twin on a grouped raster: the
                                    # co-resident 2x2 wave then sweeps a band
                                    # of pair rows across the cluster-N
                                    # columns while those A rows are still
                                    # in L2, instead of re-streaming A once
                                    # per cluster-N column (bf16
                                    # 16384x1024x4096: 0.91 -> 0.99 of
                                    # cuBLAS, whose 2x2 nvjet tile it now
                                    # matches).
                                    seeds.append(
                                        Config.from_dict(
                                            {
                                                **seed.config,
                                                "l2_groupings": [
                                                    TCGEN05_CLUSTER_N2_SEED_L2_GROUPING
                                                ],
                                            }
                                        )
                                    )
    seeds.extend(_one_wave_pair_half_k_twins(state, seeds))
    exchanges = _cluster_split_k_seed_exchanges(state, m=m, n=n, k=k)
    if exchanges:
        # The 128x128 pair over a 4-CTA cluster whose two pairs take the
        # tile's K halves (``tcgen05_cluster_split_k``), at the deepest AB
        # ring beside its receive buffer (16 KiB of fp32 partials, 8 KiB of
        # 16-bit ones): one cluster per tile.
        block_sizes = facts._matmul_seed_block_sizes(state, bm=128, bn=128, bk=64)
        assert block_sizes is not None
        for exchange, itemsize in exchanges:
            stages = max_pipeline_ab_stages(
                pipeline_facts,
                bm=128,
                bn=128,
                bk=64,
                c_stages=2,
                acc_stages=acc_stages,
                max_stages=paired_pipeline_max_ab_stages(pipeline_facts),
                exchange_bytes=tcgen05_cluster_split_k_exchange_smem_bytes(
                    bm=128, bn=128, itemsize=itemsize
                ),
            )
            if stages <= 0:
                continue
            seeds.append(
                Config(
                    block_sizes=block_sizes,
                    pid_type=pid,
                    tcgen05_cta_group="two",
                    tcgen05_cluster_m=2,
                    tcgen05_cluster_n=2,
                    tcgen05_split_k=2,
                    **exchange,
                    tcgen05_ab_stages=stages,
                    tcgen05_c_stages=2,
                    tcgen05_acc_stages=acc_stages,
                    tcgen05_persistence_model="static_persistent",
                    tcgen05_strategy="role_local_monolithic",
                    tcgen05_layout_strategy="default",
                    **dict.fromkeys(TCGEN05_LAYOUT_OVERRIDES_KEYS),
                )
            )
    return seeds


def _one_wave_pair_half_k_twins(
    state: CuteTcgen05Config, pair_seeds: Sequence[Config]
) -> list[Config]:
    """The half-K twins of the 16-bit 256-row pair seeds whose grid is one
    tile per CTA pair: the pair's deepest ring at half the K step, where it
    holds at least twice the seed's stages, so no fewer bytes in flight
    (``_one_wave_seed_configs`` has the study: a ring shallower than the K
    loop streams its bytes once per load latency, and smaller stages
    complete sooner).  The twin of a seed at the AB-only cap holds that
    seed's bytes: six 64-deep stages become twelve 32-deep ones, 192 KiB
    either way.  A seed that its pipeline proof holds below that cap (the
    row-bias pair with the bias staged ahead of the accumulator wait: five
    stages, 160 KiB) gets the same twelve-stage twin, 32 KiB more.

    Only a pair that runs one K loop from cold operands gains. GB300, bf16,
    kernel time behind an L2 flush in one process, the 256x256 pair at
    64 x 6 stages against 32 x 12 / 32 x 10: 2048^3 (64 tiles, cuBLAS 13.10
    us) 13.24 -> 13.15 / 13.10 us; 1024x4096x1024 with a row bias (64 tiles)
    9.11 -> 9.00 / 8.93 us. Over more tiles than pairs the persistent walk's
    64-deep ring already holds the next tile's k-blocks, and the twin loses:
    4096x4096x512 with a row bias (256 tiles) 13.58 -> 14.00 / 13.80 us.

    The explicit pair (``tcgen05_cta_group="two"``) proves its allocations
    for 64-, 128- and 256-deep stages only, so the twin asks for the pair
    the way the search's own samples do (``"auto"``: a 256-row tile on a
    two-CTA cluster runs the paired instruction), at that surface's ring cap
    (``smem.max_ab_stages_that_fit``: the depth the config layer clamps any
    sample of the tile to, not the explicit pair's
    ``_paired_pipeline_stage_limit``). It is the plain twin: an N pair per
    cluster (``tcgen05_cluster_n=2``), the epilogue-issued aux ring and the
    one-stage C ring's deeper AB ring keep their 64-deep seeds (unmeasured).
    """
    pipeline_facts = state.pipeline_smem_facts
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    constraints = state.cluster_m2_search_constraints
    if (
        pipeline_facts is None
        or pipeline_facts.input_dtype_bytes != 2
        or extents is None
        or any(value is None for value in extents)
        or fragments is None
        or constraints is None
        or state.device_sm_count <= 0
    ):
        return []
    m, n, k = cast("tuple[int, int, int]", extents)
    pairs = state.device_sm_count // 2
    # (the twin writes its K step back: no view where an axis is pinned)
    views = [
        (
            dict(seed.config),
            facts._matmul_config_view(state, dict(seed.config), writable=True),
        )
        for seed in pair_seeds
    ]
    # (a 128-deep seed's twin is the tile's 64-deep seed)
    seeded_tiles = {
        tuple(view[0][index] for index in view[1:])
        for _config, view in views
        if view is not None
    }
    twins: list[Config] = []
    for config, view in views:
        if (
            view is None
            or config.get("tcgen05_cluster_n", 1) != 1
            or config.get(TCGEN05_SPLIT_K_CONFIG_KEY, 1) != 1
            or config.get("tcgen05_c_stages", 2) != 2
            or TCGEN05_AUX_LOAD_MODE_CONFIG_KEY in config
        ):
            continue
        blocks, m_index, n_index, k_index = view
        bm, bn, bk = (cast("int", blocks[i]) for i in (m_index, n_index, k_index))
        half = bk // 2
        stages = cast("int", config["tcgen05_ab_stages"])
        if (
            bm != TCGEN05_TWO_CTA_BLOCK_M
            or (bm, bn, half) in seeded_tiles
            or bk % 2
            or k % bk
            or not fragments[2].low <= half <= fragments[2].high
            or not repair.cluster_m2_bk_is_valid(half, constraints)
            or stages >= k // bk
            or stages != smem._paired_pipeline_stage_limit(state, config)
            or state.matmul_leading_work_multiplier * -(-m // bm) * -(-n // bn) > pairs
        ):
            continue
        twin_stages = smem.max_ab_stages_that_fit(
            state, bm=bm, bn=bn, bk=half, cluster_m=2
        )
        if twin_stages < 2 * stages:
            continue
        twin_blocks = list(blocks)
        twin_blocks[k_index] = half
        twin = {
            **config,
            "block_sizes": twin_blocks,
            TCGEN05_CTA_GROUP_CONFIG_KEY: "auto",
            "tcgen05_ab_stages": min(twin_stages, k // half),
        }
        if all(twin != other.config for other in twins):
            twins.append(Config.from_dict(twin))
    return twins


def _persistent_n_edge_tile(
    state: CuteTcgen05Config, *, bm: int, bn: int, bk: int
) -> bool:
    """A one-CTA tile ending N in a partial tile that the search keeps
    persistent (``repair._fix_cluster_m1_persistent_search_config``), under
    an epilogue that stores the product alone: the 128-row tile on the
    partial-output TMA store (``smem.one_cta_n_edge_shape``) and a small
    grid's 64-row tile on the predicated SIMT store
    (``smem.one_cta_small_grid_n_edge_shape``). Both run on the role-local
    producer, whose TMA loads zero-fill past N."""
    return not state.aux_kernel_detected and (
        smem.one_cta_n_edge_shape(state, bm=bm, bn=bn, bk=bk)
        or smem.one_cta_small_grid_n_edge_shape(state, bm=bm, bn=bn, bk=bk)
    )


def _tall_narrow_n_tile(
    state: CuteTcgen05Config, *, n: int, bn_fragment: BlockSizeFragment
) -> int | None:
    """The one small-grid width that covers a tall GEMM's N in one whole
    tile (8, 16, 32 or 64 columns equal to N, or the 8-column tile a small N
    zero-fills: ``facts.small_n_persistent_zero_fill_tile``) where the
    search admits it, or None: a wider tile would leave a partial last N
    tile on every M tile, which these seeds do not take, and an N past 64
    columns is the standard tiling's. Over 16-bit operands, as measured."""
    if state.matmul_input_dtype not in (torch.float16, torch.bfloat16):
        return None
    width = 8 if n < 8 and facts.small_n_persistent_zero_fill_tile(state) else n
    if width in (8, 16, 32, 64) and bn_fragment.low <= width <= bn_fragment.high:
        return width
    return None


def _small_grid_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """One-CTA seeds for problems the standard 128x128 tiling cannot fill.

    A GEMM with fewer 128x128 output tiles than SMs is bound by per-CTA
    fixed latency and by each SM's L2->SMEM bandwidth, not by MMA
    throughput. Small one-CTA tiles spread the operand re-reads over more
    SMs (the cuBLAS heuristic picks 64x8 .. 64x32 tiles there), beside the
    paired seeds' 128-row pairs, which the small-grid default takes where
    one fills more SMs. The tiles are
    chosen from the problem's geometry only: whole tiles, or a partial last
    N tile the search keeps persistent (``_persistent_n_edge_tile``), the
    widest K packet the search admits, and an AB ring no deeper than the K
    loop (a tall GEMM's as deep as SMEM holds, below).

    Where the search admits both 64- and 128-row tiles, the 64-row tiles
    are seeded only while their grid stays within one wave (a tall GEMM's
    at any grid, below): the row split halves each CTA's A tile and its
    share of the cold-L2 fetch (fp8 256^3 on 64x16 tiles: 2.8 -> 2.6 us
    device span, cuBLAS's 64x8 tiles 2.6), while a second wave of narrow
    tiles only re-runs the per-CTA prologue.

    A tall GEMM, as many 128x128 tiles as SMs, whose N one of these tiles
    covers whole (``_tall_narrow_n_tile``) takes them too, on that one
    width: the persistent narrow tile streams A once where the standard
    tiling pads N to 128 columns. A persistent CTA runs its prologue once,
    so the 64-row tiles keep no one-wave limit, and its AB ring prefetches
    the next tiles' K steps, so the ring runs as deep as SMEM holds. The
    transposed product of a 16-token decode projection (bf16 28672x16x4096,
    the weight's 28672 rows on M) had no seed and ran its default's flat
    tile, 77.5 us; the persistent 64x16x128 tile at 9 AB stages runs 35.5,
    the 128x16x128 tile at 5 36.6 (GB300; cuBLAS 38.1).
    """
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    if (
        not state.search_enabled
        or state.device_sm_count <= 0
        or extents is None
        or fragments is None
        or any(value is None or value <= 0 for value in extents)
        or "persistent_interleaved" not in state.allowed_pid_types
    ):
        return []
    m, n, k = cast("tuple[int, int, int]", extents)
    bm_fragment, bn_fragment, bk_fragment = fragments
    # A leading passthrough (batch) axis multiplies the tile count: the
    # batched 4 x 64x128x128 GEMM has four 128x128 tiles and wants the
    # same 64x{16,32,64} spread (cuBLAS runs it as 64 CTAs of 64x8).
    batch = state.matmul_leading_work_multiplier
    standard_tiles = batch * -(-m // 128) * -(-n // 128)
    tall_bn = (
        _tall_narrow_n_tile(state, n=n, bn_fragment=bn_fragment)
        if standard_tiles >= state.device_sm_count
        else None
    )
    if standard_tiles >= state.device_sm_count and tall_bn is None:
        return []
    bk = bk_fragment.high
    while bk >= bk_fragment.low and (k % bk or bk % 16):
        bk //= 2
    if bk < bk_fragment.low or bk < 16:
        # No packet divides K: the persistent one-CTA kernel issues the
        # partial last K tile as a whole box, which TMA zero-fills past K
        # (``cute_mma``'s ``tcgen05_preserve_tma_for_one_cta_k_tail``), so
        # the widest packet runs it. helion.inductor's transposed bf16
        # 128x768x1000 with b stored [K, N] (768 x 128, K = 7 x 128 + 104)
        # took only flat tiles without these seeds (0.90 of cuBLAS on
        # GB300); the seeded persistent [64, 16, 128] tile runs 0.935.
        bk = bk_fragment.high
        if (
            bk < 16
            or bk % 16
            # (the K-tail kernel runs rank-2 16-bit GEMMs only)
            or state.matmul_has_leading_passthrough
            or state.matmul_input_dtype not in (torch.float16, torch.bfloat16)
        ):
            return []
    rowvec_aux_only = (
        state.aux_kernel_detected and not state.exact_shape_aux_kernel_detected
    )
    seeds: list[Config] = []
    input_dtype = state.matmul_input_dtype
    wide_rows_admitted = bm_fragment.low <= 128 <= bm_fragment.high and m % 128 == 0
    for bm in (64, 128):
        if not bm_fragment.low <= bm <= bm_fragment.high or m % bm:
            continue
        narrow_rows_need_one_wave = bm == 64 and wide_rows_admitted
        for bn in (8, 16, 32, 64):
            # (a small N's one zero-filled 8-column tile: a decode GEMV
            # computed transposed, out.T = b.T @ a.T over one to four rows
            # of a)
            zero_filled_n = (
                bn == 8 and n < bn and facts.small_n_persistent_zero_fill_tile(state)
            )
            # A partial last N tile where the search keeps it persistent
            # (``_persistent_n_edge_tile``). A wide member beside a narrow
            # one in one launch ends that way: bf16 64x4096 into 8192 + 8
            # columns (a projection beside an 8-expert router's logits, N =
            # 8200) has no width that divides N, and without these seeds
            # took only flat split-K tiles (15.59 us at best, GB300); the
            # 64x64x128 tile here, at 6 AB stages, runs 129 tiles in one
            # wave (the one-wave seed's 64x64x64 tile at 12 stages, 12.53
            # us; cuBLAS 12.09).
            n_edge = bool(n % bn) and _persistent_n_edge_tile(
                state, bm=bm, bn=bn, bk=bk
            )
            if not bn_fragment.low <= bn <= bn_fragment.high or (
                n % bn and not zero_filled_n and not n_edge
            ):
                continue
            if bn == 8 and (
                n > 32
                or bn < facts._tcgen05_min_block_n(state)
                or input_dtype is None
                or bk * input_dtype.itemsize < TCGEN05_SMALL_N_MIN_K_BYTES
            ):
                # 8-wide tiles only for a skinny N (the transposed product
                # of a decode GEMM): bf16 4096x16x4096 runs 128 CTAs of
                # 64x8x128 in 7.5 us, the 16-wide tile's 64 CTAs in 7.8
                # (GB300); a wider N fills the SMs with 16 columns.  Their
                # K rows reach 64 bytes: codegen refuses an 8-row TMA box of
                # 32-byte K-major B rows (``cute_mma``).
                continue
            if tall_bn is not None and bn != tall_bn:
                continue
            if (
                narrow_rows_need_one_wave
                # (a tall GEMM's persistent tiles run their prologue once)
                and tall_bn is None
                and batch * (m // bm) * -(-n // bn) > state.device_sm_count
            ):
                continue
            block_sizes = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
            assert block_sizes is not None
            fit = smem.max_ab_stages_that_fit(state, bm=bm, bn=bn, bk=bk, cluster_m=1)
            # (an AB ring as deep as the K loop, a partial last K tile
            # included; a tall GEMM's ring as deep as SMEM holds, which
            # prefetches the next tiles' K steps: bf16 51200x64x256 on
            # 64x64x128 tiles, two AB stages 8.63 us, six 6.46)
            stages = max(
                1,
                fit
                if tall_bn is not None and fit > 0
                else min(-(-k // bk), fit if fit > 0 else 2),
            )
            seed_config: dict[str, Any] = {
                "block_sizes": block_sizes,
                "pid_type": "persistent_interleaved",
                "tcgen05_cta_group": "auto",
                "tcgen05_cluster_m": 1,
                "tcgen05_cluster_n": 1,
                "tcgen05_ab_stages": stages,
                "tcgen05_c_stages": 2,
                "tcgen05_acc_stages": 2,
                "tcgen05_persistence_model": "static_persistent",
                "tcgen05_strategy": "role_local_monolithic",
                "tcgen05_layout_strategy": "default",
                **dict.fromkeys(TCGEN05_LAYOUT_OVERRIDES_KEYS),
            }
            # A row-vector epilogue (bias) on a one-tile-per-CTA kernel has
            # nothing to hide the row's cold-L2 load behind unless it is
            # issued before the accumulator wait: the promoted row stage
            # loads it at the start of the epilogue role (fp16 256^3 +
            # bias: 4.0 -> 3.0 us device time with ``pre_acc_wait``).
            if rowvec_aux_only and smem.rowvec_aux_stage_fits(
                state,
                bm=bm,
                bn=bn,
                bk=bk,
                cluster_m=1,
                ab_stages=stages,
                c_stages=2,
            ):
                seed_config[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = (
                    TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
                )
            seeds.append(Config(**seed_config))
            # (an N-edge tile keeps the normal store: at 64 rows both modes
            # run the predicated register store, and at 128 rows the normal
            # one is the partial-output TMA store)
            if bn <= TCGEN05_SMALL_GRID_DIRECT_STORE_MAX_BN and not n_edge:
                # Narrow tiles store one or two 16-byte chunks per thread:
                # the register-direct store beats the SMEM-staged TMA
                # store's fixed cost there (fp8 256^3, 128x16 tiles:
                # 3.25 -> 2.88 us device span, cuBLAS 2.91), while wide
                # tiles keep the TMA store's coalescing.  Seed the twin and
                # let the timer decide.
                direct_seed_config: dict[str, Any] = dict(seed_config)
                direct_seed_config[TCGEN05_C_STORE_MODE_CONFIG_KEY] = (
                    TCGEN05_C_STORE_MODE_DIRECT
                )
                seeds.append(Config(**direct_seed_config))
    return seeds


def _split_k_seed_configs(
    state: CuteTcgen05Config, *, deepest_one_wave: bool = False
) -> list[Config]:
    """Flat one-CTA split-K seeds for problems whose output tiles cannot
    fill the machine (``tcgen05_split_k``, ``split_k_exchange.py``).

    A GEMM with fewer output tiles than SMs leaves SMs idle however the
    tiles are cut; splitting the K loop across CTAs is the cuBLAS answer
    (its heuristic runs 512x512x65536 as 128x128 tiles x split-K plus a
    reduction kernel). Per admitted tile the seeds take the two smallest
    splits that bring the grid to at least one wave while every split
    keeps at least four K tiles, and the ring depth the SMEM budget
    admits for the tile.

    With ``deepest_one_wave`` they take instead, per admitted tile, the
    deepest such split whose grid still fits in one wave, where the
    first set lacks it: it leaves SMs idle, but exchanges fewer partials
    and runs a longer K loop per CTA than the splits that fill the
    machine. ``autotune_seed_configs`` appends these after every other
    seed, so they take no initial-population place from another seed.
    """
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    if (
        not state.search_enabled
        or extents is None
        or fragments is None
        or any(value is None or value <= 0 for value in extents)
        or "flat" not in state.allowed_pid_types
        or state.matmul_leading_work_multiplier != 1
        or state.grouped_worklist_smem_facts is not None
    ):
        return []
    m, n, k = cast("tuple[int, int, int]", extents)
    bm_fragment, bn_fragment, bk_fragment = fragments
    # Without an SM count (hosts without a device) the knob is searched
    # and seeded as on a small machine.
    sm_count = state.device_sm_count
    if sm_count > 0 and -(-m // 128) * -(-n // 128) >= sm_count:
        return []
    # The flat exchange takes power-of-two splits.
    choices = [
        split
        for split in surface.split_k_search_choices(state)
        if not split & (split - 1)
    ]
    seeds: list[Config] = []
    for bm, bn in ((128, 128), (128, 256), (64, 128), (64, 64), (64, 32)):
        if not (
            bm_fragment.low <= bm <= bm_fragment.high
            and bn_fragment.low <= bn <= bn_fragment.high
        ):
            continue
        tiles = -(-m // bm) * -(-n // bn)
        if sm_count > 0 and tiles >= sm_count:
            continue
        for bk in (128, 64):
            if not (
                bk_fragment.low <= bk <= bk_fragment.high
                and surface.split_k_tiles_supported(state, bm=bm, bn=bn, bk=bk)
            ):
                continue
            k_tiles = -(-k // bk)
            sliced = [
                split
                for split in choices
                if k_tiles // split >= TCGEN05_SPLIT_K_MIN_SLICE_K_TILES
            ]
            splits = [split for split in sliced if tiles * split >= sm_count][:2]
            if not splits:
                # No split reaches one wave with four tiles per split:
                # the deepest split that keeps four tiles.
                splits = sliced[-1:]
            if deepest_one_wave:
                # bf16 64x4096x25088 with b K-major runs its 64 [64, 64,
                # 128] tiles split two ways (128 CTAs on GB300's 152 SMs)
                # at 38.9 us, 1.003-1.008 of stock Inductor's cuBLAS
                # split-K; searches without this seed picked four splits
                # or found two by sampling, 39.4-40.2.
                one_wave = [
                    split
                    for split in sliced
                    if sm_count > 0 and tiles * split <= sm_count
                ]
                splits = (
                    one_wave[-1:] if one_wave and one_wave[-1] not in splits else []
                )
            fit = smem.max_ab_stages_that_fit(state, bm=bm, bn=bn, bk=bk, cluster_m=1)
            block_sizes = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
            assert block_sizes is not None
            for split in splits:
                stages = max(1, min(k_tiles // split, fit if fit > 0 else 2))
                seed_config: dict[str, Any] = {
                    "block_sizes": block_sizes,
                    "pid_type": "flat",
                    "tcgen05_cta_group": "auto",
                    "tcgen05_cluster_m": 1,
                    "tcgen05_cluster_n": 1,
                    "tcgen05_ab_stages": stages,
                    "tcgen05_c_stages": 2,
                    "tcgen05_acc_stages": 1,
                    TCGEN05_SPLIT_K_CONFIG_KEY: split,
                    "tcgen05_persistence_model": "non_persistent",
                    "tcgen05_strategy": "role_local_monolithic",
                    "tcgen05_layout_strategy": "default",
                    **dict.fromkeys(TCGEN05_LAYOUT_OVERRIDES_KEYS),
                }
                if bn <= TCGEN05_SMALL_GRID_DIRECT_STORE_MAX_BN:
                    seed_config[TCGEN05_C_STORE_MODE_CONFIG_KEY] = (
                        TCGEN05_C_STORE_MODE_DIRECT
                    )
                seeds.append(Config(**seed_config))
    return seeds


def persistent_split_k_choice(
    *, tiles: int, capacity: int, k_tiles: int, choices: Sequence[int]
) -> list[int]:
    """The persistent split-K factors worth seeding for ``tiles`` output
    tiles on ``capacity`` CTA slots (SMs, or SM pairs for pair tiles), each
    split keeping ``TCGEN05_SPLIT_K_MIN_SLICE_K_TILES`` K tiles: the factors
    whose (tile, split) units fill their waves to at least 80%, best filled
    first (ties: the smaller split, fewer partials), at most two; where no
    factor fills that much, the one that fills the most.

    GB300's 76 SM pairs over 54 pair tiles (bf16 2304 x 768 on 256x128):
    two splits make 108 units (two waves at 71%), four make 216 (three at
    95%); 24 tiles in three splits make 72 units (one wave at 95%); 8 tiles
    of a K loop 32 tiles deep on 152 SMs reach 42% in eight splits."""
    ranked: list[tuple[float, int]] = []
    for split in choices:
        if split <= 1 or k_tiles // split < TCGEN05_SPLIT_K_MIN_SLICE_K_TILES:
            continue
        units = tiles * split
        waves = -(-units // capacity)
        ranked.append((-units / (waves * capacity), split))
    ranked.sort()
    full = [split for fill, split in ranked if -fill >= 0.8]
    return full[:2] if full else [split for _fill, split in ranked[:1]]


def _persistent_split_k_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """Persistent split-K seeds for GEMMs whose output tiles leave a
    fractional wave (``tcgen05_split_k`` on a persistent pid type: each
    (tile, split) is a unit of the persistent scheduler,
    ``CuteTcgen05MatmulPlan.persistent_split_k``).

    Per pair tile (256 x 128 / 256 on the CtaGroup.TWO pair) and one-CTA
    tile (128 x 64 / 128 / 256), the splits ``persistent_split_k_choice``
    ranks, at the deepest AB ring the SMEM budget admits.  The search
    rarely samples a split together with a tile whose units fill the
    waves, so the seeds name them."""
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    pid_type = "persistent_blocked"
    if (
        not state.search_enabled
        or extents is None
        or fragments is None
        or any(value is None or value <= 0 for value in extents)
        or pid_type not in state.allowed_pid_types
        or state.matmul_leading_work_multiplier != 1
        or state.matmul_has_leading_passthrough
        or state.grouped_worklist_smem_facts is not None
        or not state.split_k_plain_body
        or not state.matmul_operands_tma_provable
        or state.aux_kernel_detected
        or state.device_sm_count <= 0
    ):
        return []
    choices = surface.split_k_search_choices(state)
    if not choices:
        return []
    m, n, k = cast("tuple[int, int, int]", extents)
    bm_fragment, bn_fragment, bk_fragment = fragments
    sm_count = state.device_sm_count
    seeds: list[Config] = []
    for bm, bn, cluster_m in (
        (256, 128, 2),
        (256, 256, 2),
        (128, 128, 1),
        (128, 256, 1),
        (128, 64, 1),
    ):
        bk = 64
        if not (
            bm_fragment.low <= bm <= bm_fragment.high
            and bn_fragment.low <= bn <= bn_fragment.high
            and bk_fragment.low <= bk <= bk_fragment.high
            and facts._static_full_tiles(state, bm=bm, bn=bn, bk=bk)
        ):
            continue
        tiles = -(-m // bm) * -(-n // bn)
        capacity = sm_count // cluster_m
        splits = persistent_split_k_choice(
            tiles=tiles, capacity=capacity, k_tiles=-(-k // bk), choices=choices
        )
        if not splits:
            continue
        fit = smem.max_ab_stages_that_fit(
            state, bm=bm, bn=bn, bk=bk, cluster_m=cluster_m
        )
        if fit <= 0:
            continue
        block_sizes = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
        if block_sizes is None:
            continue
        for split in splits:
            seed_config: dict[str, Any] = {
                "block_sizes": block_sizes,
                "pid_type": pid_type,
                "l2_groupings": [1],
                TCGEN05_CTA_GROUP_CONFIG_KEY: "two" if cluster_m == 2 else "auto",
                "tcgen05_cluster_m": cluster_m,
                "tcgen05_cluster_n": 1,
                "tcgen05_ab_stages": min(6, fit),
                "tcgen05_acc_stages": 2,
                "tcgen05_c_stages": 2,
                TCGEN05_SPLIT_K_CONFIG_KEY: split,
                "tcgen05_persistence_model": "static_persistent",
                "tcgen05_strategy": "role_local_monolithic",
                "tcgen05_layout_strategy": "default",
                **dict.fromkeys(TCGEN05_LAYOUT_OVERRIDES_KEYS),
            }
            if state.config_spec.indexing.length == 3:
                seed_config["indexing"] = ["tensor_descriptor"] * 3
            seeds.append(Config(**seed_config))
    return seeds


def _warp_mma_seed_bk(
    state: CuteTcgen05Config, k: int, dtype: torch.dtype
) -> int | None:
    """The widest K chunk the K fragment admits that divides K."""
    fragments = facts._matmul_block_fragments(state)
    if fragments is None:
        return None
    bk_fragment = fragments[2]
    k_step = warp_mma_k_step(dtype)
    bk = bk_fragment.high
    while bk > k_step and (k % bk or bk % k_step):
        bk //= 2
    if k % bk or bk % k_step or bk < bk_fragment.low or bk > k:
        return None
    return bk


def _warp_mma_seed_rings(
    state: CuteTcgen05Config,
    *,
    m: int,
    n: int,
    k: int,
    bm: int,
    bn: int,
    bk: int,
    warps: int,
    dtype: torch.dtype,
) -> list[tuple[int, int]]:
    """``(block_k, cute_warp_mma_stages)`` of one seed tile's seeds.

    The whole K at entry where the tile holds it with every tile's CTA
    resident at once (every latency-bound problem the family was admitted
    for before it had a ring).  Past that, the K chunk of the whole-K seed
    and half of it, each on the deepest ring that keeps the grid resident
    (``warp_mma_tiles_resident``): the stream a tile has in flight is what
    such a GEMM is bound by, and one stage past residency runs the grid in
    waves (linear 16x4096x4096 bf16 on GB300, 16x16 one-warp tiles, 256
    CTAs: 9.4 us on 12 chunks of 128, two CTAs per SM, and 13.3 on 16).
    """

    def reason(chunk: int, stages: int) -> str | None:
        return warp_mma_tile_reason(
            m=m,
            n=n,
            k=k,
            bm=bm,
            bn=bn,
            bk=chunk,
            warps=warps,
            dtype=dtype,
            stages=stages,
            whole_k=facts._warp_mma_whole_k(state),
            whole_m=facts._warp_mma_whole_m(state),
        )

    # (every tile of the grid, as codegen counts them,
    # ``CuteWarpMmaGemmMatch.total_tiles``: a batch's too.  The grouped row
    # union launches one grid over its packed rows, and what the search
    # plan calls its leading extent is no batch: with static shapes it is
    # the K of the shared B.)
    batch = (
        1
        if state.warp_mma_grouped_extents is not None
        else state.matmul_leading_work_multiplier
    )
    tiles = batch * warp_mma_m_tiles(m, bm) * (n // bn)

    def resident(staged_k: int) -> bool:
        return warp_mma_tiles_resident(
            tiles=tiles,
            smem_bytes=warp_mma_smem_bytes(
                bm=bm, bn=bn, k=staged_k, elem_bytes=dtype.itemsize
            ),
            num_sms=state.device_sm_count,
        )

    whole = reason(bk, 0) is None
    if whole and resident(k):
        return [(bk, 0)]
    fragments = facts._matmul_block_fragments(state)
    assert fragments is not None
    k_step = warp_mma_k_step(dtype)
    rings: list[tuple[int, int]] = []
    for chunk in (bk, bk // 2):
        if chunk < max(k_step, fragments[2].low) or chunk % k_step or k % chunk:
            continue
        fitting = [
            stages
            for stages in WARP_MMA_STAGE_CHOICES
            if stages and stages < k // chunk and reason(chunk, stages) is None
        ]
        co_resident = [stages for stages in fitting if resident(stages * chunk)]
        if co_resident or fitting:
            rings.append((chunk, max(co_resident or fitting)))
    return rings or ([(bk, 0)] if whole else [])


def _warp_mma_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """Register-MMA tiles for the admitted GEMMs.

    One-warp 16x8 tiles (the Helion-Triton fp8 256^3 winner's structure:
    2.24 us vs cuBLAS 2.62) and the four-warp 64x8 / 32x32 and two-warp
    32x16 tiles that won the fp16 256^3 + bias and (4, 64, 128, 128)
    probes (2.64 vs 2.88, 2.19 vs 2.66); the timer decides against the
    tcgen05 small-grid seeds.  A K the tile cannot stage whole (of a GEMM of
    few rows or columns, ``WARP_MMA_SHORT_SIDE``) takes the same tiles on a K
    ring (``_warp_mma_seed_rings``).  Over a long K
    (``WARP_MMA_K_SPLIT_SEED_MIN_STEPS``) each seed gets a twin whose atoms'
    K steps two warps share (``WARP_MMA_K_SPLIT_KEY``, where the tile runs
    it): a warp's ``mma.sync`` steps can bound such a tile (e4m3
    16x4096x4096 on GB300: 8.0 us on one warp an atom, 7.0 on two).
    """
    problem = facts._warp_mma_problem(state)
    fragments = facts._matmul_block_fragments(state)
    if problem is None or fragments is None:
        return []
    m, n, k, dtype = problem
    bk = _warp_mma_seed_bk(state, k, dtype)
    if bk is None:
        return []
    bm_fragment, bn_fragment, _bk_fragment = fragments
    leading_index = facts._config_block_index(state, state.matmul_leading_block_id)
    whole_m = facts._warp_mma_whole_m(state)
    seeds: list[Config] = []
    for bm, bn, warps in WARP_MMA_SEED_TILES:
        if not (
            bm_fragment.low <= bm <= bm_fragment.high
            and bn_fragment.low <= bn <= bn_fragment.high
        ):
            continue
        # (a partial last M tile is the family's to run; a seed tile is
        # less than a 16-row atom taller than M: M = 8 seeds the 16-row
        # tiles, and an M of several tiles every seed height)
        if n % bn or bm - WARP_MMA_MIN_BM >= m or (m % bm and whole_m):
            continue
        for chunk, stages in _warp_mma_seed_rings(
            state, m=m, n=n, k=k, bm=bm, bn=bn, bk=bk, warps=warps, dtype=dtype
        ):
            block_sizes = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=chunk)
            assert block_sizes is not None
            if leading_index is not None:
                block_sizes[leading_index] = 1
            seed_config: dict[str, Any] = {
                "block_sizes": block_sizes,
                WARP_MMA_FAMILY_KEY: MATMUL_FAMILY_WARP_MMA,
                WARP_MMA_WARPS_KEY: warps,
            }
            if stages:
                seed_config[WARP_MMA_STAGES_KEY] = stages
                if state.aux_kernel_detected:
                    # A ring streams its operands: a warp stalled on an aux
                    # row's global load holds its refills back.
                    seed_config[WARP_MMA_AUX_LOAD_KEY] = WARP_MMA_AUX_LOAD_STAGED
            seeds.append(Config(**seed_config))
            if (
                k // warp_mma_k_step(dtype) >= WARP_MMA_K_SPLIT_SEED_MIN_STEPS
                and warp_mma_k_split_reason(
                    k=k,
                    bm=bm,
                    bn=bn,
                    bk=chunk,
                    warps=warps,
                    k_split=2,
                    dtype=dtype,
                    stages=stages,
                    whole_m=whole_m,
                )
                is None
            ):
                seeds.append(Config.from_dict({**seed_config, WARP_MMA_K_SPLIT_KEY: 2}))
    return seeds


def _batched_flat_deep_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """Deep-ring 1-CTA flat and persistent seeds for 16-bit batched GEMMs
    whose search either admits only ``pid_type="flat"`` or admits the 1-CTA
    role-local persistent ragged schedule (e.g. ragged M-edge + K-tail
    narrow-N shapes like ``8 x [8000, 1000] @ [1000, 64]``). Without a
    deep-ring seed the search starts from ``[64, 64, 64] ab=2``; seeding the
    full 128-row 1-CTA tile at its deepest SMEM-fitting AB ring (up to 8
    stages) exposes deep-pipelined flat and 1-CTA persistent configs on
    generation 0."""
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    dtype = state.matmul_input_dtype
    if (
        not state.search_enabled
        or (
            state.allowed_pid_types != ("flat",)
            and not state.batched_one_cta_ragged_persistent
        )
        or not state.matmul_has_leading_passthrough
        or state.matmul_rhs_is_grouped
        or state.grouped_worklist_smem_facts is not None
        or state.aux_kernel_detected
        or state.pipeline_smem_facts is None
        or extents is None
        or fragments is None
        or dtype not in (torch.float16, torch.bfloat16)
        or any(value is None or value <= 0 for value in extents)
    ):
        return []
    m, n, k = cast("tuple[int, int, int]", extents)
    bm_fragment, bn_fragment, bk_fragment = fragments
    bm = 128
    bk = 64
    bn = min(bn_fragment.high, 1 << (n.bit_length() - 1))
    if (
        m < bm
        or k < bk * 4
        or not (bm_fragment.low <= bm <= bm_fragment.high)
        or not (bn_fragment.low <= bn <= bn_fragment.high)
        or not (bk_fragment.low <= bk <= bk_fragment.high)
    ):
        return []
    max_depth = min(8, -(-k // bk))
    ab_stages = next(
        (
            depth
            for depth in range(max_depth, 4, -1)
            if smem.ab_stages_three_fits(
                state, bm=bm, bn=bn, bk=bk, cluster_m=1, ab_stages=depth
            )
        ),
        None,
    )
    if ab_stages is None:
        return []
    block_sizes = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
    if block_sizes is None:
        return []
    out: list[Config] = []
    if (
        state.batched_one_cta_ragged_persistent
        and bn >= 64
        and n % bn == 0
        and "persistent_blocked" in state.allowed_pid_types
    ):
        for raster, ab_load_warps in (
            (TCGEN05_BATCH_RASTER_SLOWEST, 1),
            (TCGEN05_BATCH_RASTER_SLOWEST, 2),
            (TCGEN05_BATCH_RASTER_FASTEST, 1),
        ):
            out.append(
                Config.from_dict(
                    {
                        "block_sizes": block_sizes,
                        "pid_type": "persistent_blocked",
                        "tcgen05_persistence_model": "static_persistent",
                        "tcgen05_cluster_m": 1,
                        "tcgen05_cluster_n": 1,
                        "tcgen05_ab_stages": ab_stages,
                        "tcgen05_acc_stages": 2,
                        "tcgen05_c_stages": 2,
                        TCGEN05_BATCH_RASTER_CONFIG_KEY: raster,
                        "tcgen05_warp_spec_ab_load_warps": ab_load_warps,
                    }
                )
            )
    if "flat" in state.allowed_pid_types:
        out.append(
            Config.from_dict(
                {
                    "block_sizes": block_sizes,
                    "pid_type": "flat",
                    "tcgen05_cluster_m": 1,
                    "tcgen05_cluster_n": 1,
                    "tcgen05_ab_stages": ab_stages,
                    "tcgen05_acc_stages": 2,
                    "tcgen05_c_stages": 2,
                }
            )
        )
    return out


def _batched_multi_tile_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """Persistent two-CTA seeds for non-grouped batched GEMMs with several tiles
    per pair.

    cuBLAS runs 16 x 512x768x1024 fp16 as ``nvjet 128x256_64x6_2x2_2cta``:
    the 256x256 pair tile in 2x2 clusters with a six-deep 64-wide K ring,
    and a batch-major grid (batch on grid z) so the four clusters of a
    batch share its A tile across the N peers and its B tile across the
    M clusters at the same time.  The persistent equivalent is the
    ``batch_slowest`` raster at the co-resident 4-CTA cluster count: its
    per-stage cost matches cuBLAS's (394 vs 389 ns per 64-K per tile on
    the K sweep; the batch-fastest 2x2 ring paid 471 and re-fetched B from
    DRAM), 16.3 vs 15.0 us at the campaign shape (2x1 pair 16.9).  The
    search's timer cannot tell these structures apart inside its ~2 us
    quantum at this shape, so the recipe arrives as a seed, next to the
    same ring on the 2x1 pair.

    Covers 256x256 2x2 and 2x1 pair tiles (whole, or ``batched_pair_matrix``
    ragged matrices, which take the 2x1 pair's seed alone and may end in a K
    tail: ``Tcgen05ClusterM2SearchConstraints.k_tail``), narrow-N
    (``N == 128``) 256x128 2x1 pair tiles (up to
    7 AB stages, plus ``batch_fastest`` ``l2_groupings=[8]`` / ``[4]`` twins
    at up to 8 AB stages when ``batch >= 8`` and ``m // bm >= 8`` so
    shared-A batched grids keep A resident in L2 past the ``l2=[2]`` local
    minimum), and 32-deep K rings when ``bk`` is capped at 32 (up to 8 AB
    stages).  Grouped RHS / worklist binds are excluded.
    """
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    dtype = state.matmul_input_dtype
    constraints = state.cluster_m2_search_constraints
    if (
        not state.search_enabled
        or not state.matmul_has_leading_passthrough
        or state.matmul_rhs_is_grouped
        or state.grouped_worklist_smem_facts is not None
        or state.aux_kernel_detected
        or state.device_sm_count <= 0
        or extents is None
        or fragments is None
        or dtype not in (torch.float16, torch.bfloat16)
        or constraints is None
        or constraints.one_wave_only
        or any(value is None or value <= 0 for value in extents)
        or TCGEN05_TWO_CTA_SEED_PID_TYPE not in state.allowed_pid_types
    ):
        return []
    m, n, k = cast("tuple[int, int, int]", extents)
    bm_fragment, bn_fragment, bk_fragment = fragments
    batch = state.matmul_leading_work_multiplier
    narrow_n = facts.narrow_n_pair_gemm(state) and n == 128
    bk = (
        TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K
        if bk_fragment.high >= TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K
        else bk_fragment.high
        if bk_fragment.high >= 32
        else TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K
    )
    bm, bn = (
        TCGEN05_TWO_CTA_BLOCK_M,
        128 if narrow_n else TCGEN05_TWO_CTA_BLOCK_N,
    )
    # Matrices ragged against the pair tile and larger than one pair, which
    # the planner admits to the persistent pairs (``batched_pair_matrix``):
    # the 2x1 pair's seed alone. A 2x2 cluster needs whole N-tile pairs where
    # N is ragged, and where only M is, the sweep behind the admission ran
    # the 2x1 pair alone (bf16 64 x 1000x512x64: 1.20 of cuBLAS).
    ragged = (
        bool(m % bm or n % bn)
        and state.output_edge_persistent_admitted
        and (m > bm or n > bn)
    )
    cluster_ns = (1,) if (ragged or narrow_n) else (2, 1)
    if (
        (not ragged and not narrow_n and (m % bm or n % bn or (n // bn) % 2))
        or (narrow_n and (m % bm or n % bn))
        # (K in whole 64-deep steps, or the ragged pairs' K tail:
        # ``Tcgen05ClusterM2SearchConstraints.k_tail``)
        or (k % bk and not (ragged and constraints.k_tail))
        or not (bm_fragment.low <= bm <= bm_fragment.high)
        or not (bn_fragment.low <= bn <= bn_fragment.high)
        or not (bk_fragment.low <= bk <= bk_fragment.high)
        or not repair.cluster_m2_bk_is_valid(bk, constraints)
        or batch * -(-m // bm) * -(-n // bn) * 2 < state.device_sm_count
    ):
        return []
    max_depth = (
        8 if bk < TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K else (7 if narrow_n else 6)
    )
    ab_stages = next(
        (
            depth
            for depth in range(max_depth, 2, -1)
            if smem.ab_stages_three_fits(
                state, bm=bm, bn=bn, bk=bk, cluster_m=2, ab_stages=depth
            )
        ),
        None,
    )
    if ab_stages is None:
        return []
    block_sizes = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
    assert block_sizes is not None
    seeds: list[Config] = []
    pair_seed_config: dict[str, Any] | None = None
    for cluster_n in cluster_ns:
        seed_config: dict[str, Any] = {
            "block_sizes": block_sizes,
            "pid_type": TCGEN05_TWO_CTA_SEED_PID_TYPE,
            "tcgen05_cta_group": "auto",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": cluster_n,
            "tcgen05_ab_stages": ab_stages,
            "tcgen05_c_stages": 2,
            "tcgen05_acc_stages": 2,
            "l2_groupings": [1],
            TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY: 1,
            TCGEN05_BATCH_RASTER_CONFIG_KEY: TCGEN05_BATCH_RASTER_SLOWEST,
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_strategy": "role_local_monolithic",
            "tcgen05_layout_strategy": "default",
            **dict.fromkeys(TCGEN05_LAYOUT_OVERRIDES_KEYS),
        }
        seeds.append(Config(**seed_config))
        if cluster_n == 1:
            pair_seed_config = seed_config
    if surface._clc_persistence_search_enabled(state):
        # (no aux operand here: the plain CLC family)
        (pair_seed,) = [seed for seed in seeds if seed.config["tcgen05_cluster_n"] == 1]
        batched_clc = _batched_clc_seed_config(state, pair_seed, bm=bm, bn=bn, bk=bk)
        launched = repair._standalone_clc_launched_clusters(state, batched_clc.config)
        if launched is None or launched <= TCGEN05_CLC_MAX_GRID_CLUSTERS:
            seeds.append(batched_clc)
            # FP32-output batched GEMMs (e.g. attention score prepass) cannot
            # fit four (128, 32) C stages beside six AB stages, so emit a
            # narrow 16-column subtile (64B TMA box) 4-stage C ring twin with
            # L2 swizzle matching the M-tile grid (capped at 16).
            pf = state.pipeline_smem_facts
            if (
                pf is not None
                and pf.output_dtype_bytes == 4
                and batched_clc.config.get("tcgen05_c_stages") != 4
                and not ragged
                and m // bm >= 4
            ):
                sw = 1
                while sw * 2 <= min(16, m // bm):
                    sw *= 2
                for acc_stages in (2, 1):
                    narrow_clc = dict(batched_clc.config)
                    narrow_clc.update(
                        {
                            "tcgen05_c_stages": 4,
                            "tcgen05_acc_stages": acc_stages,
                            TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY: sw,
                            TCGEN05_EPI_SUBTILE_N_CONFIG_KEY: 16,
                            TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY: 1,
                        }
                    )
                    if repair.epi_subtile_refusal(state, narrow_clc) is None:
                        try:
                            check = dict(narrow_clc)
                            state.config_spec.normalize(check, _fix_invalid=False)
                        except InvalidConfig:
                            pass
                        else:
                            seeds.append(Config.from_dict(narrow_clc))
    if (
        narrow_n
        and pair_seed_config is not None
        and batch >= 8
        and m // bm >= 8
        and state.config_spec.supports_config_key("l2_groupings")
        and len(state.config_spec.l2_groupings) == 1
    ):
        deep_ab = next(
            (
                depth
                for depth in range(8, ab_stages - 1, -1)
                if smem.ab_stages_three_fits(
                    state, bm=bm, bn=bn, bk=bk, cluster_m=2, ab_stages=depth
                )
            ),
            ab_stages,
        )
        for l2_group in (8, 4):
            seeds.append(
                Config.from_dict(
                    {
                        **pair_seed_config,
                        "tcgen05_ab_stages": deep_ab,
                        "l2_groupings": [l2_group],
                        TCGEN05_BATCH_RASTER_CONFIG_KEY: (TCGEN05_BATCH_RASTER_FASTEST),
                    }
                )
            )
    return seeds


def _batched_clc_seed_config(
    state: CuteTcgen05Config, pair_seed: Config, *, bm: int, bn: int, bk: int
) -> Config:
    """The CLC twin of a batched 2x1 pair seed
    (``_batched_multi_tile_seed_configs``): the scheduler warp hands out
    the tiles through the hardware tile scheduler, publishing them through
    a staged mailbox (``TCGEN05_CLC_SEARCH_SCHED_STAGE_COUNT``), on a
    four-deep C ring where it fits beside the AB ring.

    The output-bound tiles of a batched GEMM finish at uneven rates, which
    the static sweep cannot even out; the CLC schedule's TMA-load warp
    starts a tile as soon as the AB ring has room, so the epilogue's C
    ring decides how fast tiles drain. GB300, of QuACK in one process
    (its pick there is the 256x256 pair on CLC, whose stage rule fills the
    SMEM with six AB and four C stages), bf16 32 x 4096x4096x128 on six AB
    stages, burst / sustained: two C stages 0.980 / 0.961, four 1.006 /
    0.994; the static schedule 0.993 / 0.975 (two C stages).
    """
    config: dict[str, Any] = dict(pair_seed.config)
    if smem.batched_clc_c_ring_priced(state, bk=bk) and smem.default_layout_smem_fits(
        state,
        bm=bm,
        bn=bn,
        bk=bk,
        cluster_m=2,
        ab_stages=cast("int", config["tcgen05_ab_stages"]),
        c_stages=4,
        stage_rows=False,
        sched_stage_count=TCGEN05_CLC_SEARCH_SCHED_STAGE_COUNT,
    ):
        config["tcgen05_c_stages"] = 4
    config.update(
        {
            TCGEN05_STRATEGY_CONFIG_KEY: (
                Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
            ),
            TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: (
                Tcgen05PersistenceModel.CLC_PERSISTENT.value
            ),
            TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY: 1,
            TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY: TCGEN05_CLC_SEARCH_SCHED_STAGE_COUNT,
        }
    )
    if state.config_spec.indexing.length > 0:
        config["indexing"] = ["tensor_descriptor"] * state.config_spec.indexing.length
    return Config(**config)


def _batched_aux_clc_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """Batched 256x256 2x1 CLC seeds for aux-fused epilogues (``epi_tma``
    masks/residuals and SMEM-staged batched row vectors).

    Like plain batched GEMMs (``_batched_clc_seed_config``), short-K batched
    epilogues (attention scores, ALiBi ``baddbmm``) finish tiles at uneven
    rates and gain heavily from CLC dynamic scheduling beside a 4-deep C ring
    and (on multi-tile M/N grids) L2 swizzle=8. ``epi_tma`` and batched rowvec
    SMEM staging use the 7-warp ``c_input_warps=0`` CLC layout; short-K batched
    kernels with a rank-2 producer-ring aux operand additionally seed the
    8-warp producer-warp ``tma`` (``c_input_warps=1``, 4 aux stages) layout.
    """
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    dtype = state.matmul_input_dtype
    constraints = state.cluster_m2_search_constraints
    if (
        not state.search_enabled
        or not state.matmul_has_leading_passthrough
        or not state.aux_kernel_detected
        or state.materialized_matmul_block_ids
        or not surface._clc_persistence_search_enabled(state)
        or not surface._plain_clc_persistence_search_enabled(state)
        or extents is None
        or fragments is None
        or dtype not in (torch.float16, torch.bfloat16)
        or constraints is None
        or constraints.one_wave_only
        or any(value is None or value <= 0 for value in extents)
        or TCGEN05_TWO_CTA_SEED_PID_TYPE not in state.allowed_pid_types
    ):
        return []
    m, n, k = cast("tuple[int, int, int]", extents)
    bm_fragment, bn_fragment, bk_fragment = fragments
    bm, bn, bk = (
        TCGEN05_TWO_CTA_BLOCK_M,
        TCGEN05_TWO_CTA_BLOCK_N,
        TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K,
    )
    if (
        m % bm
        or n % bn
        or k % bk
        or not (bm_fragment.low <= bm <= bm_fragment.high)
        or not (bn_fragment.low <= bn <= bn_fragment.high)
        or not (bk_fragment.low <= bk <= bk_fragment.high)
        or not repair.cluster_m2_bk_is_valid(bk, constraints)
    ):
        return []
    block_sizes = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
    if block_sizes is None:
        return []
    base: dict[str, Any] = {
        "block_sizes": block_sizes,
        "pid_type": TCGEN05_TWO_CTA_SEED_PID_TYPE,
        "tcgen05_cta_group": "auto",
        "tcgen05_cluster_m": 2,
        "tcgen05_cluster_n": 1,
        "tcgen05_acc_stages": 2,
        "l2_groupings": [1],
        TCGEN05_BATCH_RASTER_CONFIG_KEY: TCGEN05_BATCH_RASTER_SLOWEST,
        TCGEN05_STRATEGY_CONFIG_KEY: Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value,
        TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: (
            Tcgen05PersistenceModel.CLC_PERSISTENT.value
        ),
        TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY: 1,
        TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY: TCGEN05_CLC_SEARCH_SCHED_STAGE_COUNT,
        "tcgen05_layout_strategy": "default",
        **dict.fromkeys(TCGEN05_LAYOUT_OVERRIDES_KEYS),
    }
    if state.config_spec.indexing.length > 0:
        base["indexing"] = ["tensor_descriptor"] * state.config_spec.indexing.length
    bound = min(8, m // bm, n // bn)
    max_swiz = 1 << (bound.bit_length() - 1) if bound >= 1 else 1
    swizzles: tuple[int, ...] = (1, max_swiz) if max_swiz > 1 else (1,)
    seeds: list[Config] = []
    if surface.epi_tma_search_enabled(state):
        c_aux_pairs: tuple[tuple[int, int], ...] = (
            ((4, 4), (2, 4)) if k <= 256 else ((2, 2), (4, 2))
        )
        for c_stages, aux_stages in c_aux_pairs:
            ab_stages = next(
                (
                    depth
                    for depth in range(6, 1, -1)
                    if smem.default_layout_smem_fits(
                        state,
                        bm=bm,
                        bn=bn,
                        bk=bk,
                        cluster_m=2,
                        ab_stages=depth,
                        c_stages=c_stages,
                        stage_rows=False,
                        aux_load_mode=TCGEN05_AUX_LOAD_MODE_EPI_TMA,
                        aux_stages=aux_stages,
                        sched_stage_count=TCGEN05_CLC_SEARCH_SCHED_STAGE_COUNT,
                    )
                ),
                None,
            )
            if ab_stages is None:
                continue
            for swiz in swizzles:
                if swiz != 1 and (c_stages, aux_stages) != c_aux_pairs[0]:
                    continue
                cand: dict[str, object] = {
                    **base,
                    "tcgen05_ab_stages": ab_stages,
                    "tcgen05_c_stages": c_stages,
                    TCGEN05_AUX_LOAD_MODE_CONFIG_KEY: TCGEN05_AUX_LOAD_MODE_EPI_TMA,
                    "tcgen05_aux_stages": aux_stages,
                    TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY: swiz,
                }
                if repair.epi_tma_refusal(state, cand) is None:
                    seeds.append(Config.from_dict(cand))
        # On short-K batched aux kernels with a rank-2 producer-ring aux operand,
        # a dedicated producer warp (``tma`` + ``c_input_warps=1`` + 4 aux
        # stages) overlaps the next tile's aux TMA prefetch across CLC tile
        # boundaries without stalling epilogue warp 0.
        if surface._batched_aux_tma_search_enabled(state):
            for c_stages, aux_stages in ((4, 4), (2, 4)):
                ab_stages = next(
                    (
                        depth
                        for depth in range(6, 1, -1)
                        if smem.default_layout_smem_fits(
                            state,
                            bm=bm,
                            bn=bn,
                            bk=bk,
                            cluster_m=2,
                            ab_stages=depth,
                            c_stages=c_stages,
                            stage_rows=False,
                            aux_load_mode=TCGEN05_AUX_LOAD_MODE_TMA,
                            aux_stages=aux_stages,
                            sched_stage_count=TCGEN05_CLC_SEARCH_SCHED_STAGE_COUNT,
                        )
                    ),
                    None,
                )
                if ab_stages is None:
                    continue
                tma_cand: dict[str, object] = {
                    **base,
                    "tcgen05_ab_stages": ab_stages,
                    "tcgen05_c_stages": c_stages,
                    TCGEN05_AUX_LOAD_MODE_CONFIG_KEY: TCGEN05_AUX_LOAD_MODE_TMA,
                    TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY: 1,
                    "tcgen05_aux_stages": aux_stages,
                    TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY: max_swiz,
                }
                try:
                    check = dict(tma_cand)
                    state.config_spec.normalize(check, _fix_invalid=False)
                except InvalidConfig:
                    continue
                seeds.append(Config.from_dict(tma_cand))
    elif (
        not state.exact_shape_aux_kernel_detected
        and state.rowvec_aux_facts is not None
        and any(row.stageable for row in state.rowvec_aux_facts.rows)
    ):
        placement = (
            TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
            if repair.pre_acc_wait_admissible(state, base)
            else TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT
        )
        stage_rows = placement == TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
        for c_stages in (4, 2):
            ab_stages = next(
                (
                    depth
                    for depth in range(6, 1, -1)
                    if smem.default_layout_smem_fits(
                        state,
                        bm=bm,
                        bn=bn,
                        bk=bk,
                        cluster_m=2,
                        ab_stages=depth,
                        c_stages=c_stages,
                        stage_rows=stage_rows,
                        sched_stage_count=TCGEN05_CLC_SEARCH_SCHED_STAGE_COUNT,
                    )
                ),
                None,
            )
            if ab_stages is not None:
                for swiz in swizzles:
                    seeds.append(
                        Config.from_dict(
                            {
                                **base,
                                "tcgen05_ab_stages": ab_stages,
                                "tcgen05_c_stages": c_stages,
                                TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY: placement,
                                TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY: swiz,
                            }
                        )
                    )
                break
    return seeds


def _batched_one_k_tile_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """A persistent one-CTA seed for batched 16-bit GEMMs whose K is one K
    tile (output-bound: every tile loads once and stores 128x64).

    The 128x64 tile on a six-deep ring of 24 KB AB stages
    (``TCGEN05_BATCHED_ONE_K_TILE_SEED_AB_STAGES``; seven also fit and read
    slower per call), double-buffered accumulators and the batch-major
    raster: the ring runs six tiles of operands ahead of the epilogue, whose
    stores bound the kernel. GB300, CUDA graphs over cold inputs, of cuBLAS
    (its 256x256 CTA pair), bf16 x 512x512x64 on the seven-deep ring, which
    runs alike: 512 matrices 0.985-0.996 (three runs; the 256x256 pair 0.91,
    the batch-fastest raster 0.63), 384 matrices 0.98-0.995, 256 matrices
    1.00-1.006, where the full-effort search without the seed picked
    0.945-0.965, 0.98-0.995 and 0.936-1.002.
    Geometry: whole 128x64 tiles and K in one 64-deep step at most.
    """
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    dtype = state.matmul_input_dtype
    if (
        not state.search_enabled
        or not state.matmul_has_leading_passthrough
        # (a grouped GEMM's passthrough is its group loop, not a batch)
        or state.grouped_worklist_smem_facts is not None
        or state.aux_kernel_detected
        or extents is None
        or fragments is None
        or dtype not in (torch.float16, torch.bfloat16)
        or any(value is None or value <= 0 for value in extents)
        or "persistent_interleaved" not in state.allowed_pid_types
    ):
        return []
    m, n, k = cast("tuple[int, int, int]", extents)
    bm, bn = TCGEN05_ONE_CTA_MAX_BLOCK_M, 64
    bm_fragment, bn_fragment, bk_fragment = fragments
    if (
        m % bm
        or n % bn
        or k > 64
        or k % 16
        or not (bm_fragment.low <= bm <= bm_fragment.high)
        or not (bn_fragment.low <= bn <= bn_fragment.high)
        or not (bk_fragment.low <= k <= bk_fragment.high)
    ):
        return []
    ab_stages = next(
        (
            depth
            for depth in range(TCGEN05_BATCHED_ONE_K_TILE_SEED_AB_STAGES, 1, -1)
            if smem.ab_stages_three_fits(
                state, bm=bm, bn=bn, bk=k, cluster_m=1, ab_stages=depth
            )
        ),
        None,
    )
    if ab_stages is None:
        return []
    block_sizes = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=k)
    if block_sizes is None:
        return []
    seed_config: dict[str, Any] = {
        "block_sizes": block_sizes,
        "pid_type": "persistent_interleaved",
        "tcgen05_cta_group": "auto",
        "tcgen05_cluster_m": 1,
        "tcgen05_cluster_n": 1,
        "tcgen05_ab_stages": ab_stages,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
        "l2_groupings": [1],
        TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY: 1,
        TCGEN05_BATCH_RASTER_CONFIG_KEY: TCGEN05_BATCH_RASTER_SLOWEST,
        "tcgen05_persistence_model": "static_persistent",
        "tcgen05_strategy": "role_local_monolithic",
        "tcgen05_layout_strategy": "default",
        **dict.fromkeys(TCGEN05_LAYOUT_OVERRIDES_KEYS),
    }
    return [Config(**seed_config)]


def _batched_one_row_tile_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """A persistent one-CTA seed for batched 16-bit GEMMs whose matrices are
    one 64-row tile tall (memory-bound: every N tile of a matrix reads its
    whole 64 x K block of A, and B once).

    The 64x64 tile on a twelve-deep ring of 16 KB AB stages
    (``TCGEN05_BATCHED_ONE_ROW_TILE_SEED_AB_STAGES``, 192 KB of operands in
    flight a CTA), double-buffered accumulators, a four-deep C ring and the
    batch-fastest raster. For bf16 192 x 64x512x512 with A stored M-major:

        for tile_z, tile_y, tile_x in hl.tile([192, 64, 512]):
            acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
            for tile_r in hl.tile(512):  # [1, 64, 64, 64]: 1536 tiles
                ...

    eight tiles a matrix where the default's 64x256 four-deep ring runs two
    (384 tiles: 2.5 a SM), so the grid balances over the SMs and each CTA
    streams its ring through tile boundaries. GB300, CUDA graphs over cold
    inputs, of cuBLAS: 192 matrices 1.016-1.017 (the default, which the
    full-effort search keeps when it reaches no 64x64 tile, 0.978), 256
    0.999-1.000, 384 0.993, 512 1.006-1.014 (0.985), and 1024 x 64x256x256
    0.969-0.972 (0.960). The search reaches the tile on its own in some runs
    (over 128-deep k-blocks on six stages, the same 192 KB: 1.017 at 192
    matrices, 0.996 at 512), not in others. The batch-major raster runs as
    fast at K = 512 but 0.85-0.87 at 1024 x 64x256x256 (256 matrices 0.986-
    0.990). Over two k-blocks a tile the 64x128 tile the search picks runs
    ahead: 1024 x 64x128x128 0.981-0.987, the 64x64 ring 0.969-0.974.
    Geometry: M within one 64-row tile, N whole in two or more 64-wide tiles,
    K whole in four or more 64-deep k-blocks, and two or more tiles a SM.
    """
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    dtype = state.matmul_input_dtype
    if (
        not state.search_enabled
        or not state.matmul_has_leading_passthrough
        # (a grouped GEMM's passthrough is its group loop, not a batch)
        or state.grouped_worklist_smem_facts is not None
        or state.aux_kernel_detected
        or state.device_sm_count <= 0
        or extents is None
        or fragments is None
        or dtype not in (torch.float16, torch.bfloat16)
        or any(value is None or value <= 0 for value in extents)
        or "persistent_interleaved" not in state.allowed_pid_types
    ):
        return []
    m, n, k = cast("tuple[int, int, int]", extents)
    bm = bn = bk = 64
    bm_fragment, bn_fragment, bk_fragment = fragments
    if (
        m > bm
        or n % bn
        or n < 2 * bn
        or k % bk
        or k < 4 * bk
        or not (bm_fragment.low <= bm <= bm_fragment.high)
        or not (bn_fragment.low <= bn <= bn_fragment.high)
        or not (bk_fragment.low <= bk <= bk_fragment.high)
        or state.matmul_leading_work_multiplier * (n // bn) < 2 * state.device_sm_count
    ):
        return []
    ab_stages = next(
        (
            depth
            for depth in range(TCGEN05_BATCHED_ONE_ROW_TILE_SEED_AB_STAGES, 1, -1)
            if smem.default_layout_smem_fits(
                state,
                bm=bm,
                bn=bn,
                bk=bk,
                cluster_m=1,
                ab_stages=depth,
                c_stages=4,
                stage_rows=False,
            )
        ),
        None,
    )
    if ab_stages is None:
        return []
    block_sizes = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
    if block_sizes is None:
        return []
    seed_config: dict[str, Any] = {
        "block_sizes": block_sizes,
        "pid_type": "persistent_interleaved",
        "tcgen05_cta_group": "auto",
        "tcgen05_cluster_m": 1,
        "tcgen05_cluster_n": 1,
        "tcgen05_ab_stages": ab_stages,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 4,
        "l2_groupings": [1],
        TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY: 1,
        TCGEN05_BATCH_RASTER_CONFIG_KEY: TCGEN05_BATCH_RASTER_FASTEST,
        "tcgen05_persistence_model": "static_persistent",
        "tcgen05_strategy": "role_local_monolithic",
        "tcgen05_layout_strategy": "default",
        **dict.fromkeys(TCGEN05_LAYOUT_OVERRIDES_KEYS),
    }
    return [Config(**seed_config)]


def straddled_row_store_seed_configs(
    state: CuteTcgen05Config, seeds: list[Config]
) -> list[Config]:
    """Twins of the static persistent 256x256 2x1 CTA-pair seeds of a GEMM
    whose epilogue is the plain identity store (``facts.plain_identity_store``:
    the store lowering builds rounds of subtiles for it alone) and whose
    output rows straddle L2 lines (``tcgen05_rows_straddle_l2_lines``),
    storing 64-column epilogue subtiles two to a round, where the strict
    normalizer admits both (``epi_subtile_refusal``: the role-local
    TMA-store epilogue, on whole tiles or on an output edge's partial-output
    store; ``epi_round_subtiles_refusal``), walking N in the groups of M
    tiles of the default (``facts.l2_grouping``).

    A row of N 16-bit elements that is not a whole number of 128-byte L2
    lines (N = 50264: 100528 bytes, 48 past a line) starts each (128, 32)
    subtile row of the default epilogue at a varying offset in its line, so
    many of its 64-byte box rows write parts of two lines; a 128-byte box row
    covers more of each line it writes, and a round of two subtiles halves
    the epilogue's fences, named barriers and bulk commits. Whether that wins
    depends on the shape, so the twins are seeds the search times, not the
    default. GB300, bf16 on the 256x256x64 pair (six AB stages, grouped by
    32), CUDA graphs over cold inputs, us burst / sustained, default
    epilogue -> twin (cuBLAS):

        16384x50264x768   710.9 / 836.4 -> 699.4 / 813.7  (705.9 / 823.8)
        16384x50248x768   712.6 / 841.0 -> 699.7 / 812.5  (706.7 / 828.0)
        16384x50264x512   537.9 / 627.5 -> 520.6 / 610.5  (525.3 / 617.1)
        16384x3000x768     47.0 /  55.1 ->  46.5 /  54.3  (46.2 / 53.8)
        8192x10000x768     71.7 /  82.9 ->  72.6 /  83.9  (71.8 / 83.9)
        16384x50264x1024  903.8 / 1044  -> 914.6 / 1040   (903.8 / 1053)

    Rows of whole lines lose (16384x50240x768: 686.8 / 796.7 -> 690.1 /
    801.0) and get no twin.
    """
    extents = state.matmul_compile_time_static_extents
    rowvec_facts = state.rowvec_aux_facts
    if (
        not state.search_enabled
        or not facts.plain_identity_store(state)
        or extents is None
        or rowvec_facts is None
        or not all(isinstance(value, int) for value in extents)
        or len(state.config_spec.l2_groupings) != 1
    ):
        return []
    _m, n, _k = cast("tuple[int, int, int]", extents)
    if not tcgen05_rows_straddle_l2_lines(n * rowvec_facts.output_itemsize):
        return []
    twins: list[Config] = []
    for seed in seeds:
        values = seed.config
        view = facts._matmul_config_view(state, values)
        if view is None:
            continue
        blocks, m_index, n_index, _k_index = view
        if (
            values.get("tcgen05_cluster_m") != 2
            or values.get("tcgen05_cluster_n", 1) != 1
            or blocks[m_index] != TCGEN05_TWO_CTA_BLOCK_M
            or blocks[n_index] != TCGEN05_TWO_CTA_BLOCK_N
            or values.get("pid_type")
            not in {"persistent_blocked", "persistent_interleaved"}
            or values.get(
                TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY,
                Tcgen05PersistenceModel.STATIC_PERSISTENT.value,
            )
            != Tcgen05PersistenceModel.STATIC_PERSISTENT.value
            or values.get(TCGEN05_EPI_SUBTILE_N_CONFIG_KEY) is not None
        ):
            continue
        twin: dict[str, Any] = {
            **values,
            TCGEN05_EPI_SUBTILE_N_CONFIG_KEY: TCGEN05_STRADDLED_ROW_SUBTILE_N,
            TCGEN05_EPI_ROUND_SUBTILES_CONFIG_KEY: TCGEN05_STRADDLED_ROW_ROUND_SUBTILES,
            "l2_groupings": [
                facts.l2_grouping(
                    state, bm=TCGEN05_TWO_CTA_BLOCK_M, bn=TCGEN05_TWO_CTA_BLOCK_N
                )
            ],
        }
        if (
            repair.epi_subtile_refusal(state, twin) is None
            and repair.epi_round_subtiles_refusal(twin) is None
        ):
            config = Config(**twin)
            if config not in twins:
                twins.append(config)
    return twins


def batched_unit_n_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """The seed of a batched GEMM whose N is one on its zero-filled tile (a
    decode bmm computed transposed, out[i].T = b[i].T @ a[i].T over a one-row
    a[i]: ``search_plan``'s ``batched_unit_n``), which the default promotes:
    the flat tile of 128 rows by ``RAGGED_BATCHED_MIN_BLOCK_N`` columns over
    64-deep k-blocks, on an AB ring of at most
    ``TCGEN05_BATCHED_UNIT_N_SEED_AB_STAGES`` stages and no deeper than the K
    loop, so that several CTAs share an SM.
    """
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    if (
        not state.search_enabled
        or not state.batched_unit_n
        or "flat" not in state.allowed_pid_types
        or extents is None
        or fragments is None
        or any(not isinstance(value, int) or value <= 0 for value in extents)
    ):
        return []
    m, _n, k = cast("tuple[int, int, int]", extents)
    bm = TCGEN05_ONE_CTA_MAX_BLOCK_M if m >= TCGEN05_ONE_CTA_MAX_BLOCK_M else 64
    bm_fragment, bn_fragment, bk_fragment = fragments
    bn = (
        RAGGED_BATCHED_MIN_BLOCK_N
        if bn_fragment.low <= RAGGED_BATCHED_MIN_BLOCK_N <= bn_fragment.high
        else bn_fragment.low
    )
    bk = min(64, bk_fragment.high)
    if not (
        bm_fragment.low <= bm <= bm_fragment.high
        and bn_fragment.low <= bn <= bn_fragment.high
        and bk_fragment.low <= bk
    ):
        return []
    out: list[Config] = []
    candidates: list[tuple[int, int, int]] = [(bm, bn, bk)]
    if (
        bm_fragment.low <= 64 <= bm_fragment.high
        and bk_fragment.low <= 128 <= bk_fragment.high
        and k >= 128
        and k % 128 == 0
    ):
        candidates.append((64, bn, 128))
    for cand_bm, cand_bn, cand_bk in candidates:
        block_sizes = facts._matmul_seed_block_sizes(
            state, bm=cand_bm, bn=cand_bn, bk=cand_bk
        )
        if block_sizes is None:
            continue
        seed_config: dict[str, Any] = {
            "block_sizes": block_sizes,
            "pid_type": "flat",
            "tcgen05_cta_group": "auto",
            "tcgen05_cluster_m": 1,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": min(
                TCGEN05_BATCHED_UNIT_N_SEED_AB_STAGES, -(-k // cand_bk)
            ),
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
            "l2_groupings": [1],
            TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY: 1,
            TCGEN05_BATCH_RASTER_CONFIG_KEY: TCGEN05_BATCH_RASTER_FASTEST,
            "tcgen05_persistence_model": "non_persistent",
            "tcgen05_strategy": "role_local_monolithic",
            "tcgen05_layout_strategy": "default",
            **dict.fromkeys(TCGEN05_LAYOUT_OVERRIDES_KEYS),
        }
        out.append(Config(**seed_config))
    return out


def _one_wave_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """One-tile-per-CTA seeds for GEMMs whose 256x256 grid leaves SMs idle.

    cuBLAS's small-shape heuristic (fp16 1024^3, batched 8x256x256x512,
    fp8 512x1024x512) picks 2-CTA 128x64 / 256x64 tiles in 2x2 clusters
    with a ten-deep 64-wide K ring: every SM gets one tile and the ring
    keeps the whole K loop in flight.  The search's timer cannot separate
    the small-tile families inside its ~2 us quantum, so the recipe has
    to arrive as a seed.  Geometry only: the one-CTA tile and the
    two-CTA tile whose one-tile-per-CTA grid comes closest to the SM
    count without exceeding it, at the narrowest K step the search
    admits, with the deepest AB ring that fits the SMEM budget (no deeper
    than the K loop), and the 128-row CTA pair where its grid fits one
    wave with as many CTAs (``repair.plain_pair128_admitted``).  fp16
    1024^3 with a bias epilogue: the seeded 2-CTA 256x64x64 ring of 9
    runs 6.24 us vs 7.8 for the one-CTA 128x64x128 winner the unseeded
    search found (cuBLAS 5.6).

    A ring that fits fewer stages than the K loop has k-blocks paces the
    loop by its loads: over cold operands a stage takes ~0.9 us from issue
    to data whatever its size, so the loop streams the ring's bytes once
    per that latency.  Each such seed therefore gets a twin at half the K
    step, at the deepest ring that fits there, where that is at least
    twice the seed's stages (no fewer bytes in flight; not where a stage
    cap cuts it short): the loads complete sooner and the MMAs start on
    half a stage.  tf32 1024^3 (4-byte operands: the ring
    of the 64-deep step holds 4 of 16 k-blocks), GB300, kernel time behind
    an L2 flush in one process, cuBLAS (128x128x32) 8.08-8.14 us: one-CTA
    128x64x64 x 4 8.38-8.45 us, 128x64x32 x 8 7.94-8.03; the 256x64 pair
    8.30 -> 7.96.  The search does not get there from the 64-deep seed: it
    samples the 32-deep tile at that seed's four stages (11.5 us) and
    grows the ring one stage at a time (five 10.2, six 9.2), each worse
    than the incumbent until the eighth.
    """
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    dtype = state.matmul_input_dtype
    if (
        not state.search_enabled
        or state.device_sm_count <= 0
        or extents is None
        or fragments is None
        or dtype is None
        or any(value is None or value <= 0 for value in extents)
        or (state.aux_kernel_detected and state.exact_shape_aux_kernel_detected)
        or "persistent_interleaved" not in state.allowed_pid_types
    ):
        return []
    m, n, k = cast("tuple[int, int, int]", extents)
    bm_fragment, bn_fragment, bk_fragment = fragments
    batch = state.matmul_leading_work_multiplier
    sm_count = state.device_sm_count
    if batch * -(-m // 256) * -(-n // 256) * 2 >= sm_count:
        # The 256x256 two-CTA seeds already fill the machine.
        return []
    dtype_bytes = torch.empty((), dtype=dtype).element_size()
    bk_choices = (64, 128) if dtype_bytes >= 2 else (128, 64)
    bk = next(
        (
            value
            for value in bk_choices
            if k % value == 0 and bk_fragment.low <= value <= bk_fragment.high
        ),
        None,
    )
    k_tail = bk is None
    if k_tail:
        # A K no K step divides: the 16-bit 128-row CTA pairs (below) run it
        # as the edge K-tail family, over 64-deep k-blocks whose last one the
        # loads zero-fill past K; they alone are seeded. The transposed bf16
        # 512x1280x1000 (K = 15 x 64 + 40):
        #     for tile_r in hl.tile(1000):  # _BLOCK_SIZE_2 = 64: 16 k-blocks
        # seeds 40 pairs of 128x128 and 70 of 128x80 at 13 and 16 AB stages,
        # where before it had no one-wave seed (its full-effort pick ran 0.90
        # of cuBLAS on GB300: a 128x96 pair grown from them).
        if dtype_bytes != 2 or not bk_fragment.low <= 64 <= bk_fragment.high:
            return []
        bk = 64
    k_blocks = -(-k // bk)
    rowvec_aux_only = (
        state.aux_kernel_detected and not state.exact_shape_aux_kernel_detected
    )
    seeds: list[Config] = []
    constraints = state.cluster_m2_search_constraints

    def in_range(fragment: BlockSizeFragment, value: int) -> bool:
        return fragment.low <= value <= fragment.high

    def emit(
        bm: int,
        bn: int,
        cluster_m: int,
        cluster_n: int,
        cta_group: str = "auto",
        ab_load_warps: int = 1,
    ) -> None:
        def seed_at(step: int) -> tuple[Config, int]:
            """The seed at K step ``step`` and its ring's depth."""
            block_sizes = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=step)
            assert block_sizes is not None
            seed_config: dict[str, Any] = {
                "block_sizes": block_sizes,
                "pid_type": "persistent_interleaved",
                "tcgen05_cta_group": cta_group,
                "tcgen05_cluster_m": cluster_m,
                "tcgen05_cluster_n": cluster_n,
                "tcgen05_ab_stages": 2,  # set below, from the ring that fits
                "tcgen05_c_stages": 2,
                "tcgen05_acc_stages": 2,
                "l2_groupings": [1],
                "tcgen05_l2_swizzle_size": 1,
                "tcgen05_persistence_model": "static_persistent",
                "tcgen05_strategy": "role_local_monolithic",
                "tcgen05_layout_strategy": "default",
                **dict.fromkeys(TCGEN05_LAYOUT_OVERRIDES_KEYS),
            }
            if ab_load_warps != 1:
                seed_config[TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY] = ab_load_warps
            fit = (
                smem.pair_ab_stage_fit(
                    state, seed_config, bm=bm, bn=bn, bk=step, cluster_m=cluster_m
                )
                if cta_group == "two"
                # (beside the seed's own two-deep C ring: a stage more than
                # the AB-only fit on the tf32 256x64x32 pair)
                else smem.config_ab_stage_fit(
                    state, seed_config, bm=bm, bn=bn, bk=step, cluster_m=cluster_m
                )
            )
            stages = max(1, min(-(-k // step), fit if fit > 0 else 2))
            seed_config["tcgen05_ab_stages"] = stages
            if rowvec_aux_only and smem.rowvec_aux_stage_fits(
                state,
                bm=bm,
                bn=bn,
                bk=step,
                cluster_m=cluster_m,
                ab_stages=stages,
                c_stages=2,
            ):
                seed_config[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = (
                    TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
                )
            return Config(**seed_config), stages

        seed, stages = seed_at(bk)
        seeds.append(seed)
        # The twin at half the K step, for a ring shallower than the K loop
        # (the docstring's study): whole K steps only, a step the K block and
        # the pair admit, and a ring of no fewer bytes (the deepest that fits
        # at the half step, at least twice the seed's stages).
        half = bk // 2
        if (
            stages >= k_blocks
            or k_tail
            or bk % 2
            or k % half
            or not in_range(bk_fragment, half)
            or (
                cluster_m == 2
                and (
                    constraints is None
                    or not repair.cluster_m2_bk_is_valid(half, constraints)
                )
            )
        ):
            return
        twin, twin_stages = seed_at(half)
        if twin_stages >= 2 * stages:
            seeds.append(twin)

    one_cta: tuple[tuple[int, int], int, int] | None = None
    for bm in (128, 64):
        for bn in (128, 64, 32):
            if (
                k_tail
                or m % bm
                # (a partial last N tile as in ``_small_grid_seed_configs``)
                or (n % bn and not _persistent_n_edge_tile(state, bm=bm, bn=bn, bk=bk))
                or not in_range(bm_fragment, bm)
                or not in_range(bn_fragment, bn)
            ):
                continue
            ctas = batch * (m // bm) * -(-n // bn)
            if ctas > sm_count:
                continue
            key = (ctas, bm * bn)
            if one_cta is None or key > one_cta[0]:
                one_cta = (key, bm, bn)
    if one_cta is not None:
        emit(one_cta[1], one_cta[2], 1, 1)
    if (
        constraints is not None
        and (
            constraints.allow_one_wave_tiles
            # (the one-wave family takes whole K; a K tail, the edge family)
            or (k_tail and constraints.allow_edge_k_tail_family)
        )
        and repair.cluster_m2_bk_is_valid(bk, constraints)
        and (m % TCGEN05_TWO_CTA_BLOCK_M == 0 or state.output_edge_persistent_admitted)
        and in_range(bm_fragment, TCGEN05_TWO_CTA_BLOCK_M)
    ):
        two_cta: tuple[int, int] | None = None
        for bn in TCGEN05_TWO_CTA_ONE_WAVE_BLOCK_NS:
            if k_tail or n % bn or not in_range(bn_fragment, bn):
                continue
            ctas = batch * -(-m // TCGEN05_TWO_CTA_BLOCK_M) * (n // bn) * 2
            if ctas > sm_count:
                continue
            if two_cta is None or ctas > two_cta[0]:
                two_cta = (ctas, bn)
        if two_cta is not None:
            emit(TCGEN05_TWO_CTA_BLOCK_M, two_cta[1], 2, 1)
            if repair._one_wave_cluster_n2_is_valid(state, two_cta[1]):
                emit(TCGEN05_TWO_CTA_BLOCK_M, two_cta[1], 2, 2)
        # The 128-row pair (each CTA owns 64 rows of the pair tile) at the
        # width whose grid puts the most CTAs on the machine in one wave,
        # where that is at least as many as the 256-row tile's: each CTA
        # streams 64 + bn / 2 operand rows per K step against 128 + bn / 2
        # (``repair.plain_pair128_widths``: bf16 1000x1024x4096, 64 pairs
        # either way, 128x128 8.3 us against 256x64 10.2; bf16
        # 1500x384x384, 72 pairs of 128x64 2.69 us against 36 of 128x128
        # 2.84; a whole-tile M has these seeds among the paired-pipeline
        # seeds, ``_paired_pipeline_seed_configs``).
        pair128: tuple[int, int] | None = None
        for bn in repair.plain_pair128_widths(state):
            ctas = batch * -(-m // 128) * -(-n // bn) * 2
            if ctas <= sm_count and (pair128 is None or ctas > pair128[0]):
                pair128 = (ctas, bn)
        if pair128 is not None and (two_cta is None or pair128[0] >= two_cta[0]):
            emit(128, pair128[1], 2, 1, cta_group="two")
            if surface.shared_ring_producer_search_enabled(state):
                # and its twin with two A/B-load warps sharing the ring
                # (``cute_mma._build_shared_ring_producer``): the pair's
                # stages carry 12-16 KB per CTA, which one warp issues more
                # slowly than they arrive (bf16 1000x512x2880, 128x64: 0.86
                # -> 0.99 of cuBLAS; 1000x1024x1024, 128x128: 0.95 -> 0.96).
                emit(128, pair128[1], 2, 1, cta_group="two", ab_load_warps=2)
        # The aligned-N family's 128-row pair where it runs one
        # (``dense_aligned_n_block_ms``), at the searched width whose grid
        # puts the most CTAs on the machine in one wave, clipping the last N
        # tile, with the plan's deepest AB ring, and its two-warp twin:
        # - over an N no pair width divides. cuBLAS's swapped tile for the
        #   transposed bf16 1000x1024x2048 (out.T 1024 x 1000): 72 pairs of
        #   128x112, fourteen AB stages, 0.96 of cuBLAS against 0.94 for the
        #   64 pairs of 128x128 as written (GB300, in one process; the search
        #   samples no 128-row pair without a seed);
        # - beside the plain pair, where its grid puts more CTAs on the
        #   machine: the transposed bf16 512x1280x1000 (out.T 1280 x 512) runs
        #   70 pairs of 128x80 (each CTA 64 + 40 operand rows per K step)
        #   beside the 40 of 128x128 (64 + 64).
        aligned = _aligned_n_pair128_one_wave_seed(state)
        if (
            aligned is not None
            and (two_cta is None or aligned[0] >= two_cta[0])
            and (
                (pair128 is None and n % min(TCGEN05_TWO_CTA_PAIR128_ONE_WAVE_BLOCK_NS))
                or (pair128 is not None and aligned[0] > pair128[0])
            )
        ):
            seeds.append(Config.from_dict(aligned[1]))
            if surface.shared_ring_producer_search_enabled(state):
                seeds.append(
                    Config.from_dict(
                        aligned[1] | {TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY: 2}
                    )
                )
    return seeds


def _cluster_split_k_seed_exchanges(
    state: CuteTcgen05Config, *, m: int, n: int, k: int
) -> list[tuple[dict[str, Any], int]]:
    """The K-split cluster seeds (``tcgen05_split_k=2`` on the 128x128 pair's
    4-CTA cluster) the paired-pipeline seeds include, as (the exchange's
    config keys, bytes per exchanged partial): for a plain unbatched 16-bit
    GEMM with a row-major output and whole 128x128 tiles whose clusters fit
    one wave of the machine, with no SM reserved (the split launches one
    cluster per tile) and operands and an output that pass the TensorMap
    proof (``matmul_operands_tma_provable``: the exchange renders in the
    TMA-store epilogue only), the fp32 exchange from
    ``TCGEN05_CLUSTER_SPLIT_K_SEED_MIN_K_TILES`` 64-deep K tiles and, where
    the search offers it (``split_k_reduction="output"``), the 16-bit one
    (``tcgen05_split_k_exchange="output"``) from
    ``TCGEN05_CLUSTER_SPLIT_K_OUTPUT_EXCHANGE_SEED_MIN_K_TILES``.

    The split trades each pair's K loop for an exchange of half its
    partials: per CTA 2 instead of 3 operand bytes per output and k-block
    against the 128x64 pair that fills the machine unsplit, and a ~0.6 us
    reduce-scatter (16 KiB of fp32 partials per CTA through DSMEM) whatever
    K is.  bf16 CR on GB300, of cuBLAS, full effort (the unsplit pick -> the
    search's pick with this seed): 1024x512x4096 0.969 -> 1.077, 768x768x8192
    0.992 -> 1.150; at 32 K tiles the fp32 split ties the unsplit pick
    (768x768x2048 0.965 either way, one process) where the 16-bit exchange,
    half the bytes, reads 1.033 (0.971 fp32, one process); past one wave of
    4-CTA clusters the split loses (1536x1536x4096, 144 tiles: 0.51 against
    the untuned unsplit pair's 0.60).
    """
    pipeline_facts = state.pipeline_smem_facts
    fragments = facts._matmul_block_fragments(state)
    if (
        pipeline_facts is None
        or fragments is None
        or pipeline_facts.input_dtype_bytes != 2
        or pipeline_facts.output_column_major
        or pipeline_facts.has_auxiliary_loads
        or state.aux_kernel_detected
        or not state.split_k_plain_body
        or state.matmul_has_leading_passthrough
        or state.matmul_leading_work_multiplier != 1
        or state.persistent_reserved_sms > 0
        or not state.matmul_operands_tma_provable
        or 2 not in surface.split_k_search_choices(state)
        or not all(
            fragment.low <= value <= fragment.high
            for value, fragment in zip((128, 128, 64), fragments, strict=True)
        )
        or m % 128
        or n % 128
        or k % 128
        or 4 * (m // 128) * (n // 128) > state.device_sm_count
    ):
        return []
    exchanges: list[tuple[dict[str, Any], int]] = []
    if k // 64 >= TCGEN05_CLUSTER_SPLIT_K_SEED_MIN_K_TILES:
        exchanges.append(({}, 4))
    if (
        surface.split_k_exchange_search_enabled(state)
        and k // 64 >= TCGEN05_CLUSTER_SPLIT_K_OUTPUT_EXCHANGE_SEED_MIN_K_TILES
    ):
        output = {TCGEN05_SPLIT_K_EXCHANGE_CONFIG_KEY: TCGEN05_SPLIT_K_EXCHANGE_OUTPUT}
        exchanges.append((output, 2))
    return exchanges


def _aligned_n_pair128_one_wave_seed(
    state: CuteTcgen05Config,
) -> tuple[int, dict[str, Any]] | None:
    """The aligned-N family's one-wave 128-row pair (``_one_wave_seed_configs``):
    the searched physical width (``facts._dense_aligned_n_widths``) whose
    grid of 128-row pair tiles puts the most CTAs on the machine without a
    second wave, with the plan's deepest AB ring, and that CTA count; None
    where the family runs no 128-row pair."""
    extents = state.matmul_compile_time_static_extents
    pair_m = TCGEN05_TWO_CTA_BLOCK_M // 2
    if (
        extents is None
        or any(value is None for value in extents)
        or pair_m not in facts._dense_aligned_n_block_ms(state)
    ):
        return None
    m, n, _k = cast("tuple[int, int, int]", extents)
    batch = state.matmul_leading_work_multiplier
    best: tuple[int, int] | None = None
    for width in facts._dense_aligned_n_widths(state):
        ctas = batch * -(-m // pair_m) * -(-n // width) * 2
        if ctas <= state.device_sm_count and (best is None or ctas > best[0]):
            best = (ctas, width)
    if best is None:
        return None
    for values, plan in facts._dense_aligned_n_proved_plans(
        state, best[1], block_m=pair_m
    ):
        return best[0], values | {"tcgen05_ab_stages": plan.max_ab_stages}
    return None


def _multi_tile_two_cta_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """Persistent two-CTA seeds for GEMMs whose 256x256 grid is one tile per CTA.

    When the 256x256 CtaGroup.TWO grid holds at most one tile per SM, the
    generated kernel runs a single tile per CTA: its prologue and its
    whole epilogue sit on the critical path with nothing to overlap.
    Quack's autotuner picks the 256x128 two-CTA tile in a 2x2 cluster for
    that shape and runs its 128 pair tiles PERSISTENTLY on the device's
    co-resident cluster count, so the epilogue of one tile hides behind
    the mainloop of the next and the exposed tail is half a tile.  Seed
    that geometry: the narrower one-wave N tiles whose CTA count exceeds
    the SM count, in a 2x2 cluster capped at the resident clusters
    (``tcgen05_persistent_grid_cap=resident_clusters``) and as plain CTA
    pairs (already capped at one pair per SM pair), with the deepest AB
    ring that fits.  The search's timer separates these families only
    with the seeds in the initial population.
    """
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    dtype = state.matmul_input_dtype
    constraints = state.cluster_m2_search_constraints
    if (
        not state.search_enabled
        or state.device_sm_count <= 0
        or extents is None
        or fragments is None
        or dtype is None
        or constraints is None
        or not constraints.allow_one_wave_tiles
        or state.matmul_has_leading_passthrough
        or any(value is None or value <= 0 for value in extents)
        or "persistent_interleaved" not in state.allowed_pid_types
    ):
        return []
    m, n, k = cast("tuple[int, int, int]", extents)
    bm_fragment, bn_fragment, bk_fragment = fragments
    sm_count = state.device_sm_count
    bm = TCGEN05_TWO_CTA_BLOCK_M
    if (
        m % bm
        or not (bm_fragment.low <= bm <= bm_fragment.high)
        or n % TCGEN05_TWO_CTA_BLOCK_N
        or (m // bm) * (n // TCGEN05_TWO_CTA_BLOCK_N) * 2 > sm_count
    ):
        return []
    dtype_bytes = torch.empty((), dtype=dtype).element_size()
    bk_choices = (64, 128) if dtype_bytes >= 2 else (128, 64)
    bk = next(
        (
            value
            for value in bk_choices
            if k % value == 0
            and bk_fragment.low <= value <= bk_fragment.high
            and repair.cluster_m2_bk_is_valid(value, constraints)
        ),
        None,
    )
    if bk is None:
        return []
    rowvec_aux_only = (
        state.aux_kernel_detected and not state.exact_shape_aux_kernel_detected
    )
    seeds: list[Config] = []
    for bn in TCGEN05_TWO_CTA_ONE_WAVE_BLOCK_NS:
        if (
            n % bn
            or not (bn_fragment.low <= bn <= bn_fragment.high)
            or (m // bm) * (n // bn) * 2 <= sm_count
        ):
            continue
        block_sizes = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
        assert block_sizes is not None
        fit = smem.max_ab_stages_that_fit(state, bm=bm, bn=bn, bk=bk, cluster_m=2)
        stages = max(1, min(k // bk, fit if fit > 0 else 2))
        for cluster_n in (2, 1):
            if cluster_n == 2 and not repair._one_wave_cluster_n2_is_valid(state, bn):
                continue
            seed_config: dict[str, Any] = {
                "block_sizes": block_sizes,
                "pid_type": "persistent_interleaved",
                "tcgen05_cta_group": "auto",
                "tcgen05_cluster_m": 2,
                "tcgen05_cluster_n": cluster_n,
                "tcgen05_ab_stages": stages,
                "tcgen05_c_stages": 2,
                "tcgen05_acc_stages": 2,
                "l2_groupings": [1],
                "tcgen05_l2_swizzle_size": 1,
                "tcgen05_persistence_model": "static_persistent",
                "tcgen05_strategy": "role_local_monolithic",
                "tcgen05_layout_strategy": "default",
                **dict.fromkeys(TCGEN05_LAYOUT_OVERRIDES_KEYS),
            }
            if cluster_n == 2:
                seed_config[TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY] = (
                    TCGEN05_PERSISTENT_GRID_CAP_RESIDENT_CLUSTERS
                )
            if rowvec_aux_only and smem.rowvec_aux_stage_fits(
                state,
                bm=bm,
                bn=bn,
                bk=bk,
                cluster_m=2,
                ab_stages=stages,
                c_stages=2,
            ):
                pre_wait_candidate = {
                    **seed_config,
                    TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY: (
                        TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
                    ),
                }
                # Shared fan-out does not compose with SMEM-staged rowvec aux
                # (store_epilogue); keep post_acc_wait when pre_acc_wait would
                # disqualify a two-output fan-out seed.
                if not (
                    state.epilogue_fanout_plans
                    and repair.epilogue_fanout_config_supported(state, seed_config)
                    and not repair.epilogue_fanout_config_supported(
                        state, pre_wait_candidate
                    )
                ):
                    seed_config[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = (
                        TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
                    )
            if state.epilogue_fanout_plans and repair.epilogue_fanout_config_supported(
                state, seed_config
            ):
                # Two outputs of one tile share the TMEM read and the
                # bias load; the two-CTA fan-out is validated for exactly
                # this 256x128 16-bit tile.
                seed_config[FANOUT_CONFIG_KEY] = "shared"
            seeds.append(Config(**seed_config))
        # The narrowest multi-tile N keeps the seed count small; the
        # search widens or narrows the tile from there.
        break
    return seeds


def _one_cta_persistent_parameters(
    state: CuteTcgen05Config, config: dict[str, object]
) -> tuple[int, int, int] | None:
    """Plain one-CTA static-persistent role-local family (cluster 1x1).

    The same role-local ``while`` builder that emits the two-CTA TMA-role
    dependency wait serves this family, so its TMA warp can wait on a
    programmatic dependency before its first operand read.
    """
    view = facts._matmul_config_view(state, config)
    if (
        view is None
        or config.get(TCGEN05_CTA_GROUP_CONFIG_KEY, "auto") != "auto"
        or config.get("tcgen05_cluster_m", 1) != 1
        or config.get("tcgen05_cluster_n", 1) != 1
        or config.get("pid_type")
        not in (
            "persistent_blocked",
            "persistent_interleaved",
        )
        or config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) is not None
        or config.get(TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY)
        or config.get(TCGEN05_STRATEGY_CONFIG_KEY, "role_local_monolithic")
        != "role_local_monolithic"
        or config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY, "static_persistent")
        != "static_persistent"
        or config.get(TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY, "default") != "default"
        or any(config.get(key) is not None for key in TCGEN05_LAYOUT_OVERRIDES_KEYS)
        or any(
            config.get(key, 0) != 0
            for key in (
                TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY,
                TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY,
                TCGEN05_WARP_SPEC_STORE_WARPS_KEY,
            )
        )
    ):
        return None
    blocks, mi, ni, ki = view
    bm, bn, bk = blocks[mi], blocks[ni], blocks[ki]
    if (
        bm not in (64, 128)
        or not isinstance(bn, int)
        or not isinstance(bk, int)
        or not 8 <= bn <= 256
        or bn % 8
        or not 16 <= bk <= 256
        or bk % 16
    ):
        return None
    return cast("tuple[int, int, int]", (bm, bn, bk))


# The K tile, in 16-bit elements, the 256x256 pair seeds take where no proved
# dense pipeline widened the K block (``cluster_m2_seed_bk_choices``).
_NATIVE_SEED_BLOCK_K = 128


def _four_byte_operands(state: CuteTcgen05Config) -> bool:
    """Whether the GEMM's operands are 4 bytes wide (fp32 computed as tf32)."""
    dtype = state.matmul_input_dtype
    return dtype is not None and dtype.itemsize == 4


def seed_block_k(state: CuteTcgen05Config, block_k: int) -> int:
    """The K tile of a CTA-pair seed whose rings were sized on 16-bit
    operands (``block_k`` elements of 2 bytes): the same bytes per K step,
    so a 4-byte (fp32-as-tf32) operand takes half the elements. The seeds'
    stage counts stay: three 128-deep 16-bit stages hold 192 KiB of the
    256x256 pair's ring, three 64-deep fp32 ones the same. Taken as
    written, the fp32 seed is 256x256x128 at two stages, a 256 KiB ring the
    tcgen05 path refuses, so it lowers to the SIMT fallback:

        for lane_0 in range(32):
            for lane_1 in range(16):
                ...
                tmp0 = (in0.iterator + cutlass.Int32(indices_0) * ...).load()

    (tf32 16384x3072x768 with b K-major: 29 ms; the 256x256x64 three-stage
    pair it becomes here: 103 us, and its 32-deep six-stage twin, cuBLAS's
    ``256x256x32 ... 2sm`` tile: 101 us).
    """
    return block_k // 2 if _four_byte_operands(state) else block_k


def cluster_m2_seed_bk_choices(state: CuteTcgen05Config) -> tuple[int, ...]:
    """Keep the largest legal K seed and earlier/default K geometries.

    Search-range extensions preserve ``default_size`` so non-autotuned
    configs stay stable. When a proved dense pipeline widened this K
    block, its former native K128 ceiling, which may differ from that
    default, is kept too. Preserve both geometries in the initial
    population without replacing the expanded-high seed. A 4-byte
    operand's largest K seed stages the bytes of the 16-bit seeds' native
    K step (``seed_block_k``), within its K block's bounds.
    """
    constraints = state.cluster_m2_search_constraints
    fragments = facts._matmul_block_fragments(state)
    indices = facts._matmul_block_indices(state)
    if constraints is None or fragments is None or indices is None:
        return ()
    fragment = fragments[2]
    if constraints.allow_edge_k_tail_family:
        # The family's K tile, at the 16-bit seeds' bytes first: a 4-byte
        # operand's 256x256x128 tile at the family's two stages is a 256 KiB
        # ring, which lowers to the SIMT fallback (tf32 3000x3000x1000), and
        # its 64-deep tile is one the family admits.
        for bk in dict.fromkeys(
            (
                seed_block_k(state, TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K),
                TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K,
            )
        ):
            if fragment.low <= bk <= fragment.high and repair.cluster_m2_bk_is_valid(
                bk, constraints
            ):
                return (bk,)
        return ()
    bk = fragment.high
    if _four_byte_operands(state):
        # The 16-bit seeds' bytes per K step (their native 128-deep K tile):
        # a 64-deep 4-byte tile, or a shallower K block whole. A K block
        # bounded above it (``hl.register_block_size(128, 128)``) keeps its
        # own floor rather than losing every pair seed.
        scaled = min(fragment.high, seed_block_k(state, _NATIVE_SEED_BLOCK_K))
        if scaled >= fragment.low:
            bk = scaled
    while bk >= fragment.low:
        if repair.cluster_m2_bk_is_valid(bk, constraints):
            break
        bk //= 2
    else:
        return ()
    block = state.config_spec.block_sizes[indices[2]]
    choices = [bk]
    candidates = [block.default_size]
    if state._native_k_widened_block is block:
        # The native K128 ceiling that preceded the dense-pipeline widening.
        candidates.insert(0, 128)
    for candidate in candidates:
        if (
            candidate is not None
            and block.bounded_by_block_id is None
            and candidate not in choices
            and fragment.low <= candidate <= fragment.high
            and candidate > 0
            and candidate & (candidate - 1) == 0
            and repair.cluster_m2_bk_is_valid(candidate, constraints)
        ):
            choices.append(candidate)
    return tuple(choices)


def full_tile_direct_entry_seed_bk(state: CuteTcgen05Config) -> int | None:
    """Largest valid full-tile direct-entry K tile for the live shape: the
    ceiling ``full_tile_direct_entry_seed_pipeline`` picks the seed's K tile
    below (often 64).

    Mirrors the full-tile branch of the heuristic bk selection: the highest
    power-of-two ``bk`` within the K block-size fragment that divides
    ``static_k`` within the ``max_k_tiles`` cap.
    """
    constraints = state.cluster_m2_search_constraints
    fragments = facts._matmul_block_fragments(state)
    if (
        constraints is None
        or constraints.allow_edge_k_tail_family
        or constraints.one_wave_only
        or fragments is None
    ):
        return None
    bk_fragment = fragments[2]
    # (The default is such a tile, and keeps the steps that divide a head.)
    bk = bk_fragment.high if state.narrow_steps is None else state.narrow_steps[0]
    while bk >= bk_fragment.low:
        if repair.cluster_m2_bk_is_valid(bk, constraints):
            return bk
        bk //= 2
    return None


def full_tile_direct_entry_seed_pipeline(
    state: CuteTcgen05Config,
) -> tuple[int, int, int] | None:
    """``(bk, ab_stages, c_stages)`` of the direct-entry seed.

    Six 64-deep AB stages (nvjet's 64x6 staging, the same AB bytes as
    three 128-deep stages) where the K fragment and ``static_k`` admit
    64-deep tiles, validation admits the deep tuple and the arena with
    every output's C ring fits, else three stages of the largest valid K
    tile, else three 64-deep stages, whichever fits first, else ``None``
    (each tuple one ``tcgen05_direct_entry_stage_tuple_allowed`` admits).
    Device time vs cuBLAS, B200 bf16, same process: 16384x768x768 0.925 ->
    0.957, 8192x1024x1024 0.915 -> 0.958,
    16384x1024x1024 0.940 -> 0.980, 4096^3 0.969 -> 0.983 (against three
    128-deep stages); 8192x4096x576 42.3 -> 37.2 us, 16384x2048x704 52.5
    -> 42.6 us (against three 64-deep stages). A 4-stage C ring cost
    0.4-1.7% more.
    """
    bk = full_tile_direct_entry_seed_bk(state)
    if bk is None:
        return None
    deep_bk = TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K
    deep_ab = TCGEN05_TWO_CTA_DEEP_AB_STAGES
    constraints = state.cluster_m2_search_constraints
    fragments = facts._matmul_block_fragments(state)
    sixty_four_deep = (
        bk >= deep_bk
        and constraints is not None
        and fragments is not None
        and fragments[2].low <= deep_bk
        and repair.cluster_m2_bk_is_valid(deep_bk, constraints)
    )

    def fits(tile_bk: int, ab_stages: int) -> bool:
        # every output's (128, 32) C ring beside the AB ring
        return smem.default_layout_smem_fits(
            state,
            bm=TCGEN05_TWO_CTA_BLOCK_M,
            bn=TCGEN05_TWO_CTA_BLOCK_N,
            bk=tile_bk,
            cluster_m=2,
            ab_stages=ab_stages,
            c_stages=2,
            stage_rows=False,
            epi_subtile_n=32,
        )

    if (
        sixty_four_deep
        and state.deep_direct_entry_validation_enabled
        and tcgen05_direct_entry_stage_tuple_allowed(
            bk=deep_bk, ab_stage_count=deep_ab, c_stage_count=2
        )
        and fits(deep_bk, deep_ab)
    ):
        return deep_bk, deep_ab, 2

    def three_stages(tile_bk: int) -> bool:
        return tcgen05_direct_entry_stage_tuple_allowed(
            bk=tile_bk, ab_stage_count=3, c_stage_count=2
        ) and fits(tile_bk, 3)

    # The three-stage rings are judged by the same arena: at bk=128 the ring
    # holds the deep ring's AB bytes, so where several outputs' C rings
    # overflowed that, they overflow it too (three outputs at
    # 8192x4096x1024: 245,932 B against 232,448 B), and three 64-deep
    # stages (147,628 B there) take its place.
    if three_stages(bk):
        return bk, 3, 2
    if bk > deep_bk and sixty_four_deep and three_stages(deep_bk):
        return deep_bk, 3, 2
    return None


def full_tile_direct_entry_seed_eligible(state: CuteTcgen05Config) -> bool:
    """Structural eligibility for the generalized TVM-FFI direct-entry seed.

    The direct-entry codegen + runtime validator build their A/B/D TMA
    descriptors from the runtime tensor shapes, but the seed runs whole
    256x256 tiles only (an output edge's partial tiles take the pair search
    instead); the other constraints are structural: a full-tile (NOT
    edge+K-tail) CtaGroup.TWO 16-bit (bf16/fp16) GEMM, an L2 grouping for
    the M block, the 256x256 CTA tile reachable, a direct-entry-valid ``bk``,
    the ``(ab=3, c=2)`` stage tuple admitted, and a seed ring that fits
    beside each output's C ring
    (``full_tile_direct_entry_seed_pipeline``). Both ``optional_fragments``
    (to add the FFI search surface) and
    ``CuteTcgen05ClusterM2FfiHeuristic`` (to gate the seed) use this so they
    cannot disagree.
    """
    # A non-tcgen05-native matmul operand (e.g. an int16 tensor cast to
    # bf16) forces the dot through the non-tcgen05 fallback, where the
    # flat-role / FFI seed config is rejected.
    if state.matmul_has_non_tcgen05_operand or state.prologue_active:
        return False
    # The pair's two CTAs share each tile, where codegen refuses an atomic
    # (``reject_atomics_beside_warp_roles``).
    if state.kernel_has_atomics:
        return False
    # The flat-role launch path hard-requires the TMA A/B pipeline and the
    # TMA store epilogue, which codegen disables when an operand's or the
    # output destination's alignment is unprovable.
    if not state.matmul_operands_tma_provable:
        return False
    constraints = state.cluster_m2_search_constraints
    if (
        constraints is None
        or constraints.allow_edge_k_tail_family
        or constraints.one_wave_only
    ):
        return False
    if TCGEN05_TWO_CTA_SEED_PID_TYPE not in state.allowed_pid_types:
        return False
    # The direct-entry TMA descriptors, SMEM layout, and epilogue tile are
    # dtype-general for any 16-bit operand (the byte math keys on
    # ``dtype_bytes``, and bf16/fp16 are both 2 bytes), so admit bf16 and
    # fp16 with matching operand dtypes. fp32 stays excluded (no tcgen05
    # fp32 SMEM-staged MMA path).
    if state.matmul_input_dtype not in (torch.bfloat16, torch.float16):
        return False
    if (
        state.rowvec_aux_facts is not None
        and state.rowvec_aux_facts.output_itemsize != 2
    ):
        return False
    ab3 = state.ab_stages_three_search_constraints
    if ab3 is not None and ab3.output_dtype_bytes not in (None, 2):
        return False
    if state.matmul_explicit_epi_tile_compatible is not True:
        return False
    # A full-width dot in "for i in hl.tile(m)" can still cover
    # 256x256 tiles. Its 1D grid has no M/N grouping for the seed.
    axes = state.matmul_block_ids
    if axes is None or axes[0] not in state.config_spec.l2_groupings.valid_block_ids():
        return False
    fragments = facts._matmul_block_fragments(state)
    if fragments is None:
        return False
    bm_fragment, bn_fragment, _ = fragments
    if not (bm_fragment.low <= TCGEN05_TWO_CTA_BLOCK_M <= bm_fragment.high):
        return False
    if not (bn_fragment.low <= TCGEN05_TWO_CTA_BLOCK_N <= bn_fragment.high):
        return False
    # The pair's (128, 32) store boxes stay inside the runs of a head split
    # of 512 tokens, not of one of 384, which its 256 rows straddle.
    if state.matmul_radix_store is not None:
        layout, element_bytes = state.matmul_radix_store
        if not layout.renders(
            TCGEN05_TWO_CTA_BLOCK_M,
            TCGEN05_TWO_CTA_BLOCK_N,
            two_cta=True,
            element_bytes=element_bytes,
        ):
            return False
    bk = full_tile_direct_entry_seed_bk(state)
    if bk is None:
        return False
    # The flat-role coordinates and the FFI launch validator assume whole
    # 256x256 tiles; output-edge shapes reach CtaGroup.TWO search too.
    if not facts._static_full_tiles(
        state, bm=TCGEN05_TWO_CTA_BLOCK_M, bn=TCGEN05_TWO_CTA_BLOCK_N, bk=bk
    ):
        return False
    if not tcgen05_direct_entry_stage_tuple_allowed(
        bk=bk, ab_stage_count=3, c_stage_count=2
    ):
        return False
    # the seed's ring and every output's C ring fit the arena
    return full_tile_direct_entry_seed_pipeline(state) is not None


def full_tile_direct_entry_seed_config(
    state: CuteTcgen05Config, *, l2_groupings: list[object] | None = None
) -> Config | None:
    """Generalized TVM-FFI direct-entry seed config for the live shape.

    Single source of truth for the FFI ``explicit_epi_tile`` + flat-role +
    ``tvm_ffi_launch`` config: emitted into the autotuner population by
    ``CuteTcgen05ClusterM2FfiHeuristic`` AND used by
    ``_fix_target1_tvm_ffi_search_config`` to project FFI-requesting search
    candidates onto the validated CtaGroup.TWO envelope (this is what the
    per-shape ``_target{N}`` seeds used to do, generalized to any eligible
    shape). Returns ``None`` for ineligible shapes.
    """
    if not full_tile_direct_entry_seed_eligible(state):
        return None
    pipeline = full_tile_direct_entry_seed_pipeline(state)
    if pipeline is None:
        return None
    bk, ab_stages, c_stages = pipeline
    block_sizes = facts._matmul_seed_block_sizes(
        state,
        bm=TCGEN05_TWO_CTA_BLOCK_M,
        bn=TCGEN05_TWO_CTA_BLOCK_N,
        bk=bk,
    )
    if block_sizes is None:
        return None
    # A materializer or another root owns its own grouping coordinate.
    # Preserve those values when projecting an existing configuration.
    l2_groupings = (
        [item._fill_missing() for item in state.config_spec.l2_groupings]
        if l2_groupings is None
        else list(l2_groupings)
    )
    assert state.matmul_block_ids is not None
    l2_groupings[
        state.config_spec.l2_groupings.block_id_to_index(state.matmul_block_ids[0])
    ] = facts.l2_grouping(state, bm=TCGEN05_TWO_CTA_BLOCK_M, bn=TCGEN05_TWO_CTA_BLOCK_N)
    seed: dict[str, Any] = {
        "block_sizes": block_sizes,
        "l2_groupings": l2_groupings,
        "num_warps": 8,
        "num_stages": 4,
        "pid_type": TCGEN05_TWO_CTA_SEED_PID_TYPE,
        "tcgen05_cluster_m": 2,
        "tcgen05_cluster_n": 1,
        "tcgen05_ab_stages": ab_stages,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": c_stages,
        TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY: 1,
        "tcgen05_num_epi_warps": 4,
        TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: (
            Tcgen05PersistenceModel.STATIC_PERSISTENT.value
        ),
        TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY: (
            Tcgen05LayoutStrategy.EXPLICIT_EPI_TILE.value
        ),
        # The flat-role launch path uses this fixed explicit subtile.
        TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_M_KEY: 128,
        TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_N_KEY: 32,
        TCGEN05_LAYOUT_OVERRIDES_D_STORE_BOX_N_KEY: 32,
        TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY: True,
        TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY: True,
    }
    if state.config_spec.indexing.length in (3, 4):
        seed["indexing"] = ["tensor_descriptor"] * state.config_spec.indexing.length
    return Config(**seed)


def _c_input_seed_config(state: CuteTcgen05Config) -> Config | None:
    if not state.aux_kernel_detected:
        return None
    constraints = state.cluster_m2_search_constraints
    if constraints is None or constraints.one_wave_only:
        return None
    if TCGEN05_TWO_CTA_SEED_PID_TYPE not in state.allowed_pid_types:
        return None
    if state.matmul_has_leading_passthrough:
        return None
    fragments = facts._matmul_block_fragments(state)
    if fragments is None:
        return None
    bm_fragment, bn_fragment, bk_fragment = fragments
    edge_k_tail_family = constraints.allow_edge_k_tail_family
    m_tile_reachable = (
        bm_fragment.low <= TCGEN05_TWO_CTA_BLOCK_M <= bm_fragment.high
        or (edge_k_tail_family and bm_fragment.low <= TCGEN05_TWO_CTA_BLOCK_M)
    )
    n_tile_reachable = (
        bn_fragment.low <= TCGEN05_TWO_CTA_BLOCK_N <= bn_fragment.high
        or (edge_k_tail_family and bn_fragment.low <= TCGEN05_TWO_CTA_BLOCK_N)
    )
    if not (m_tile_reachable and n_tile_reachable):
        return None

    if edge_k_tail_family:
        bk = TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K
        if not (
            bk_fragment.low <= bk <= bk_fragment.high
            and repair.cluster_m2_bk_is_valid(bk, constraints)
        ):
            return None
    else:
        bk = bk_fragment.high
        while bk >= bk_fragment.low:
            if repair.cluster_m2_bk_is_valid(bk, constraints):
                break
            bk //= 2
        else:
            return None

    block_sizes = facts._matmul_seed_block_sizes(
        state, bm=TCGEN05_TWO_CTA_BLOCK_M, bn=TCGEN05_TWO_CTA_BLOCK_N, bk=bk
    )
    if block_sizes is None:
        return None
    seed_config: dict[str, Any] = {
        "block_sizes": block_sizes,
        "pid_type": TCGEN05_TWO_CTA_SEED_PID_TYPE,
        "tcgen05_cluster_m": 2,
        "tcgen05_num_epi_warps": 4,
        "tcgen05_ab_stages": 2,
        TCGEN05_STRATEGY_CONFIG_KEY: (Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value),
        TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: (
            Tcgen05PersistenceModel.STATIC_PERSISTENT.value
        ),
        TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY: 1,
        TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY: 1,
    }
    if edge_k_tail_family:
        seed_config.update(tcgen05_two_cta_edge_k_tail_seed_overrides())
        seed_config[TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY] = (
            TCGEN05_TWO_CTA_EDGE_K_TAIL_SCHEDULER_L2_SWIZZLE_SIZE
        )
        seed_config["indexing"] = [
            "tensor_descriptor"
        ] * state.config_spec.indexing.length
    else:
        seed_config["l2_groupings"] = [1]
        if state.config_spec.indexing.length == 3:
            seed_config["indexing"] = [
                "tensor_descriptor",
                "tensor_descriptor",
                "tensor_descriptor",
            ]
    return Config(**seed_config)


def _plain_clc_seed_config(
    state: CuteTcgen05Config, *, bk: int | None = None
) -> Config | None:
    """Autotune seed for the full-tile cluster_m=2 CLC family (no C-input warp).

    Mirrors ``_c_input_seed_config``'s full-tile branch for plain kernels and
    ``c_input_warps=0`` rank-2 aux kernels (``epi_tma`` or SIMT/rowvec aux):
    ROLE_LOCAL_WITH_SCHEDULER + a scheduler warp driving CLC dynamic
    persistence. Besides giving the search a head start, this seed widens the
    strategy/scheduler-warps/persistence fragments via the compiler-seed
    mechanism so neighboring configs stay explorable.
    """
    if not surface._plain_clc_persistence_search_enabled(state):
        return None
    if not surface._clc_persistence_search_enabled(state):
        return None
    if state.matmul_has_leading_passthrough:
        # Batched GEMMs take the CLC twin of their own pair seed
        # (``_batched_clc_seed_config``): batch-major and ungrouped.
        return None
    constraints = state.cluster_m2_search_constraints
    if constraints is None or constraints.one_wave_only:
        return None
    if TCGEN05_TWO_CTA_SEED_PID_TYPE not in state.allowed_pid_types:
        return None
    fragments = facts._matmul_block_fragments(state)
    if fragments is None:
        return None
    bm_fragment, bn_fragment, bk_fragment = fragments
    if not (
        bm_fragment.low <= TCGEN05_TWO_CTA_BLOCK_M <= bm_fragment.high
        and bn_fragment.low <= TCGEN05_TWO_CTA_BLOCK_N <= bn_fragment.high
    ):
        return None
    choices = cluster_m2_seed_bk_choices(state)
    if not choices or (bk is not None and bk not in choices):
        return None
    if bk is None:
        bk = choices[0]
    ab_stages = (
        3
        if smem.ab_stages_three_fits(
            state,
            bm=TCGEN05_TWO_CTA_BLOCK_M,
            bn=TCGEN05_TWO_CTA_BLOCK_N,
            bk=bk,
            cluster_m=2,
        )
        else 2
    )
    block_sizes = facts._matmul_seed_block_sizes(
        state, bm=TCGEN05_TWO_CTA_BLOCK_M, bn=TCGEN05_TWO_CTA_BLOCK_N, bk=bk
    )
    if block_sizes is None:
        return None
    seed_config: dict[str, Any] = {
        "block_sizes": block_sizes,
        "pid_type": TCGEN05_TWO_CTA_SEED_PID_TYPE,
        # The hardware scheduler hands the tiles out in the order of the
        # grouped raster, so the grouping decides what L2 holds as it does
        # for a static sweep.
        "l2_groupings": [
            facts.l2_grouping(
                state, bm=TCGEN05_TWO_CTA_BLOCK_M, bn=TCGEN05_TWO_CTA_BLOCK_N
            )
        ],
        "tcgen05_cluster_m": 2,
        "tcgen05_num_epi_warps": 4,
        "tcgen05_ab_stages": ab_stages,
        TCGEN05_STRATEGY_CONFIG_KEY: (Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value),
        TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: (
            Tcgen05PersistenceModel.CLC_PERSISTENT.value
        ),
        TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY: 1,
    }
    if state.epilogue_fanout_plans:
        seed_config[FANOUT_CONFIG_KEY] = "shared"
    if state.config_spec.supports_config_key("indexing"):
        # (the search keeps a CLC sample only with this indexing:
        # ``repair._is_validated_clc_persistence_search_candidate``)
        seed_config["indexing"] = [
            "tensor_descriptor"
        ] * state.config_spec.indexing.length
    if state.aux_kernel_detected and facts._has_any_matmul_fact_edge_tile(
        state, seed_config
    ):
        # An edge tile or a K tail under this K step: the search projects
        # the aux epilogue onto its edge schedule
        # (``repair._fix_aux_edge_search_config``).
        return None
    launched = repair._standalone_clc_launched_clusters(state, seed_config)
    if launched is not None and launched > TCGEN05_CLC_MAX_GRID_CLUSTERS:
        return None
    return Config(**seed_config)


def _fallback_cluster_seed_configs(
    state: CuteTcgen05Config, seeds: list[Config]
) -> list[Config]:
    """Twins of the 2x2 seeds launched with their pair as the fallback
    (``tcgen05_fallback_cluster``) where the grid has a 2x2 slot per four SMs
    or more: GB300 co-schedules 36 4-CTA clusters, 144 of its 152 SMs, and the
    GPU forms pairs on the rest; the CLC schedule lets the pairs take tiles at
    their own pace.  bf16 4096x50264x2048 transposed (1576 2x2 slots, one
    process, of cuBLAS): the CLC 2x2 0.941, the same with the fallback 0.994;
    the static 2x2 0.943 and 0.976 (a static schedule hands the slower pairs
    a slot's share).

    On moderate grids (up to ``TCGEN05_FALLBACK_CLUSTER_STATIC_MAX_WAVES``
    waves of 2x2 slots, e.g. bf16 1000x28672x4096 with 224 slots = 5.89 waves
    on GB300), static-persistent 2x2 seeds also receive fallback-cluster twins
    (clearing the inert ``tcgen05_persistent_grid_cap``): over a handful of
    waves, the static schedule avoids CLC's larger cluster launch and scheduler
    warp (122.69 / 146.53 us vs CLC's 123.68 / 147.01 us)."""
    extents = state.matmul_compile_time_static_extents
    if (
        not surface.fallback_cluster_search_enabled(state)
        or state.device_sm_count <= 0
        or extents is None
    ):
        return []
    m, n, _k = extents
    slot_capacity = state.device_sm_count // 4
    twins: list[Config] = []
    for seed in seeds:
        pm = (
            seed.config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
            or Tcgen05PersistenceModel.STATIC_PERSISTENT.value
        )
        is_clc = pm == Tcgen05PersistenceModel.CLC_PERSISTENT.value
        is_static = pm == Tcgen05PersistenceModel.STATIC_PERSISTENT.value
        if not (is_clc or is_static):
            continue
        if seed.config.get(TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY) is True:
            continue
        config = {**seed.config, TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY: True}
        if is_static:
            config.pop(TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY, None)
        view = facts._matmul_config_view(state, config)
        if view is None or repair._fallback_cluster_refusal(state, config) is not None:
            continue
        blocks, m_index, n_index, _k_index = view
        bm, bn = blocks[m_index], blocks[n_index]
        if not (
            type(bm) is int
            and type(bn) is int
            and isinstance(m, int)
            and isinstance(n, int)
        ):
            continue
        # one 2x2 slot per pair tile along M and two tiles along N
        n_tiles = -(-n // bn)
        slots = -(-m // bm) * -(-n_tiles // 2)
        if slots < slot_capacity:
            continue
        if is_static and (
            bn != TCGEN05_TWO_CTA_BLOCK_N
            or slots > TCGEN05_FALLBACK_CLUSTER_STATIC_MAX_WAVES * slot_capacity
        ):
            continue
        twins.append(Config.from_dict(config))
    return twins


def _plain_m_pair_seed_config(state: CuteTcgen05Config) -> Config | None:
    """Autotune seed for block_m=512 M-paired tiles (nvjet's B-reuse).

    Two 256-row CtaGroup.TWO subtiles share each K stage's B buffer,
    halving B's SMEM/L2/DRAM traffic. Measured fp16 16384^3: 986-990
    TFLOP/s vs the block_m=256 CLC winner's 908 (co-timed vs cuBLAS's
    971-981). The doubled A staging fits ab=2 at bk=128 under the B200
    SMEM cap. Rides the CLC WITH_SCHEDULER shape when enabled, else the
    static persistent default.
    """
    if not repair._m_pair_block_m_is_valid(state):
        return None
    constraints = state.cluster_m2_search_constraints
    if constraints is None or constraints.one_wave_only:
        return None
    if TCGEN05_TWO_CTA_SEED_PID_TYPE not in state.allowed_pid_types:
        return None
    fragments = facts._matmul_block_fragments(state)
    if fragments is None:
        return None
    bm_fragment, bn_fragment, bk_fragment = fragments
    pair_bm = 2 * TCGEN05_TWO_CTA_BLOCK_M
    if not (
        bm_fragment.low <= pair_bm <= bm_fragment.high
        and bn_fragment.low <= TCGEN05_TWO_CTA_BLOCK_N <= bn_fragment.high
    ):
        return None
    bk = TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K
    if not (bk_fragment.low <= bk <= bk_fragment.high):
        return None
    if not repair.cluster_m2_bk_is_valid(bk, constraints):
        return None
    block_sizes = facts._matmul_seed_block_sizes(
        state, bm=pair_bm, bn=TCGEN05_TWO_CTA_BLOCK_N, bk=bk
    )
    if block_sizes is None:
        return None
    seed_config: dict[str, Any] = {
        "block_sizes": block_sizes,
        "pid_type": TCGEN05_TWO_CTA_SEED_PID_TYPE,
        "l2_groupings": [TCGEN05_TWO_CTA_SEED_L2_GROUPING],
        "tcgen05_cluster_m": 2,
        "tcgen05_cluster_n": 1,
        "tcgen05_num_epi_warps": 4,
        "tcgen05_ab_stages": 2,
        "tcgen05_acc_stages": 2,
    }
    if surface._plain_clc_persistence_search_enabled(state) and (
        surface._clc_persistence_search_enabled(state)
    ):
        seed_config[TCGEN05_STRATEGY_CONFIG_KEY] = (
            Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
        )
        seed_config[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY] = (
            Tcgen05PersistenceModel.CLC_PERSISTENT.value
        )
        seed_config[TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY] = 1
    if state.epilogue_fanout_plans:
        seed_config[FANOUT_CONFIG_KEY] = "shared"
    if state.config_spec.supports_config_key("indexing"):
        seed_config["indexing"] = [
            "tensor_descriptor"
        ] * state.config_spec.indexing.length
    return Config(**seed_config)


def _m_pair_deep_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """nvjet's 64-wide deep ring on the M-paired (block_m=512) tile.

    The bk=128 M-pair seed stages 96 KiB per K step, so it fits two AB
    stages bare and only one next to the TMA-store C ring; a search
    rarely follows a seed that shallow.  Halving the K step halves the
    staging: three AB stages (3 x 48 KiB) plus a four-deep (128, 32) C
    ring fit the B200 budget, and that ring is what wins where the
    512x256 pair grid is the one-wave tile of the problem (fp16
    2048x4096x2048 gradient GEMMs: 34.5 us per GEMM on the 2x2 super-tile
    vs 35.3-36.2 for the 256x256 pairs, 36.9 for the bk=128 M-pair seed,
    36.4 on the 2x1 pair, 35.1 with a two-deep C ring).  Seeded on the
    2x2 super-tile and the 2x1 pair in the static-persistent monolithic
    schedule: the flat-reserve AB ring next to a four-deep (or two-deep) C
    ring at ``l2_groupings=[1]``, and—when the 512x256 2x2 grid fills at
    least one wave of the device (``slots >= device_sm_count // 4``, read
    from ``matmul_compile_time_static_extents`` and ``device_sm_count``)—also
    the deepest ring the complete arena fits beside ``c_stages=2`` at
    ``l2_groupings=[4]`` (four AB stages on B200-class parts) whenever
    ``pipeline_smem_facts`` proves a deeper AB ring than the flat reserve
    (plus a CLC-persistent fallback-cluster 2x2 seed over whole K when plain
    CLC persistence and fallback clusters are enabled).
    """
    if not repair._m_pair_block_m_is_valid(state):
        return []
    constraints = state.cluster_m2_search_constraints
    if constraints is None or constraints.one_wave_only:
        return []
    if TCGEN05_TWO_CTA_SEED_PID_TYPE not in state.allowed_pid_types:
        return []
    fragments = facts._matmul_block_fragments(state)
    if fragments is None:
        return []
    bm_fragment, bn_fragment, bk_fragment = fragments
    pair_bm = 2 * TCGEN05_TWO_CTA_BLOCK_M
    bn = TCGEN05_TWO_CTA_BLOCK_N
    bk = TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K
    if not (
        bm_fragment.low <= pair_bm <= bm_fragment.high
        and bn_fragment.low <= bn <= bn_fragment.high
        and bk_fragment.low <= bk <= bk_fragment.high
    ):
        return []
    if not repair.cluster_m2_bk_is_valid(bk, constraints):
        return []

    def fits(ab_stages: int, c_stages: int) -> bool:
        return smem.c_stages_fits(
            state,
            bm=pair_bm,
            bn=bn,
            bk=bk,
            cluster_m=2,
            ab_stages=ab_stages,
            c_stages=c_stages,
            has_source_c=False,
        )

    ab_stages = smem.max_ab_stages_that_fit(
        state, bm=pair_bm, bn=bn, bk=bk, cluster_m=2
    )
    while ab_stages > 1 and not fits(ab_stages, 2):
        ab_stages -= 1
    if ab_stages < 2:
        return []
    c_stages = 4 if fits(ab_stages, 4) else 2
    block_sizes = facts._matmul_seed_block_sizes(state, bm=pair_bm, bn=bn, bk=bk)
    if block_sizes is None:
        return []
    variants: list[tuple[int, int, int]] = [(ab_stages, c_stages, 1)]
    extents = state.matmul_compile_time_static_extents
    fills_a_wave = False
    if (
        state.device_sm_count > 0
        and extents is not None
        and isinstance(extents[0], int)
        and isinstance(extents[1], int)
    ):
        m_tiles = -(-extents[0] // pair_bm)
        n_tiles = -(-extents[1] // bn)
        slots = m_tiles * -(-n_tiles // 2)
        fills_a_wave = slots >= state.device_sm_count // 4
    pipeline_facts = state.pipeline_smem_facts
    if (
        fills_a_wave
        and pipeline_facts is not None
        and pipeline_facts.input_dtype_bytes == 2
    ):
        deep_ab = max_pipeline_ab_stages(
            pipeline_facts,
            bm=pair_bm,
            bn=bn,
            bk=bk,
            c_stages=2,
            acc_stages=2,
        )
        if deep_ab > ab_stages:
            # When the 512x256 2x2 grid fills at least one wave (at least one
            # 2x2 slot per four SMs, where fallback clusters and cross-wave B
            # reuse matter), the complete arena model fits four 48 KiB AB
            # stages beside a two-deep C ring (vs three under the flat 48 KiB
            # reserve); paired with L2 grouping 4 so B is reused across M tiles
            # (bf16 1000x28672x4096 on GB200: 138.1 / 142.9 us vs 139.7 /
            # 149.0 us at ab=3 c=4 and 138.2 / 148.0 us for QuACK).
            variants.append((deep_ab, 2, TCGEN05_TWO_CTA_SEED_L2_GROUPING))
    seeds: list[Config] = []
    shared_fanout = bool(state.epilogue_fanout_plans)
    indexing_all = (
        ["tensor_descriptor"] * state.config_spec.indexing.length
        if state.config_spec.supports_config_key("indexing")
        else None
    )

    def _m_pair_pre_acc_wait_fits(depth: int, c_depth: int) -> bool:
        return (
            state.aux_kernel_detected
            and state.aux_loads_on_every_store
            and not shared_fanout
            and state.rowvec_aux_facts is not None
            and bool(state.rowvec_aux_facts.rows)
            and smem.rowvec_aux_stage_fits(
                state,
                bm=pair_bm,
                bn=bn,
                bk=bk,
                cluster_m=2,
                ab_stages=depth,
                c_stages=c_depth,
            )
        )

    for depth, c_depth, l2_group in variants:
        stage_pre_wait = _m_pair_pre_acc_wait_fits(depth, c_depth)
        for cluster_n in (2, 1):
            seed_config: dict[str, Any] = {
                "block_sizes": list(block_sizes),
                "pid_type": TCGEN05_TWO_CTA_SEED_PID_TYPE,
                "l2_groupings": [l2_group],
                "tcgen05_cluster_m": 2,
                "tcgen05_cluster_n": cluster_n,
                "tcgen05_num_epi_warps": 4,
                "tcgen05_ab_stages": depth,
                "tcgen05_acc_stages": 2,
                "tcgen05_c_stages": c_depth,
            }
            if stage_pre_wait:
                seed_config[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = (
                    TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
                )
            if shared_fanout:
                seed_config[FANOUT_CONFIG_KEY] = "shared"
            if indexing_all is not None:
                seed_config["indexing"] = list(indexing_all)
            seeds.append(Config(**seed_config))
    clc_eligible = (
        surface._plain_clc_persistence_search_enabled(state)
        and surface._clc_persistence_search_enabled(state)
        and surface.fallback_cluster_search_enabled(state)
        and extents is not None
        and isinstance(extents[2], int)
        and extents[2] % bk == 0
    )
    if len(variants) > 1 and clc_eligible:
        # Also seed the CLC-persistent fallback-cluster 2x2 candidate of the
        # complete-arena ring over whole K alongside static (GB300 bf16
        # 1000x28672x4096: CLC 123.52/146.10 vs static 123.26/146.36 us and
        # QuACK 123.53/145.61 us).
        depth, c_depth, l2_group = variants[1]
        clc_seed: dict[str, Any] = {
            "block_sizes": list(block_sizes),
            "pid_type": TCGEN05_TWO_CTA_SEED_PID_TYPE,
            "l2_groupings": [l2_group],
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 2,
            "tcgen05_num_epi_warps": 4,
            "tcgen05_ab_stages": depth,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": c_depth,
            TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY: True,
            TCGEN05_STRATEGY_CONFIG_KEY: (
                Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
            ),
            TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: (
                Tcgen05PersistenceModel.CLC_PERSISTENT.value
            ),
            TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY: 1,
        }
        if _m_pair_pre_acc_wait_fits(depth, c_depth):
            clc_seed[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = (
                TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
            )
        if shared_fanout:
            clc_seed[FANOUT_CONFIG_KEY] = "shared"
        if indexing_all is not None:
            clc_seed["indexing"] = list(indexing_all)
        seeds.append(Config(**clc_seed))
    # For exact-shape 2-D auxiliary epilogues (e.g. residual addmm), also seed
    # the M-paired ``epi_tma`` ring (static and CLC) sized beside the aux ring.
    if (
        pipeline_facts is not None
        and pipeline_facts.input_dtype_bytes == 2
        and pipeline_facts.ring_aux_itemsizes
        and state.exact_aux_tma_provable
    ):
        epi_tma_ab = max_pipeline_ab_stages(
            pipeline_facts,
            bm=pair_bm,
            bn=bn,
            bk=bk,
            c_stages=2,
            acc_stages=2,
            aux_load_mode=TCGEN05_AUX_LOAD_MODE_EPI_TMA,
        )
        if epi_tma_ab >= 2:
            epi_base: dict[str, Any] = {
                "block_sizes": facts._matmul_seed_block_sizes(
                    state, bm=pair_bm, bn=bn, bk=bk
                ),
                "pid_type": TCGEN05_TWO_CTA_SEED_PID_TYPE,
                "l2_groupings": [TCGEN05_TWO_CTA_SEED_L2_GROUPING],
                "tcgen05_cluster_m": 2,
                "tcgen05_num_epi_warps": 4,
                "tcgen05_ab_stages": epi_tma_ab,
                "tcgen05_acc_stages": 2,
                "tcgen05_c_stages": 2,
                TCGEN05_AUX_LOAD_MODE_CONFIG_KEY: TCGEN05_AUX_LOAD_MODE_EPI_TMA,
            }
            if shared_fanout:
                epi_base[FANOUT_CONFIG_KEY] = "shared"
            if indexing_all is not None:
                epi_base["indexing"] = list(indexing_all)
            for cluster_n in (2, 1):
                seeds.append(
                    Config.from_dict(epi_base | {"tcgen05_cluster_n": cluster_n})
                )
            if clc_eligible:
                clc_extra: dict[str, Any] = {
                    TCGEN05_STRATEGY_CONFIG_KEY: (
                        Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
                    ),
                    TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: (
                        Tcgen05PersistenceModel.CLC_PERSISTENT.value
                    ),
                    TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY: 1,
                }
                seeds.extend(
                    (
                        Config.from_dict(
                            epi_base | {"tcgen05_cluster_n": 1} | clc_extra
                        ),
                        Config.from_dict(
                            epi_base
                            | {
                                "tcgen05_cluster_n": 2,
                                TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY: True,
                            }
                            | clc_extra
                        ),
                    )
                )
    return seeds


def _plain_edge_deep_ab_stages(state: CuteTcgen05Config, bk: int) -> int:
    """Deepest AB pipeline whose TMA-store C ring the AB-gate budget also
    holds (``c_stages_fits``) on the 256x256 cluster_m=2 tile: the measured
    seed depth (bf16 5000^3: ab=5 with the TMA store, against the all-SIMT
    store an overflowing C ring took). The arena model
    (``output_edge_tma_store_smem_fits``) admits the TMA store one stage
    deeper on some of these shapes; the seed keeps the measured depth.
    """
    ab_stages = smem.max_ab_stages_that_fit(
        state,
        bm=TCGEN05_TWO_CTA_BLOCK_M,
        bn=TCGEN05_TWO_CTA_BLOCK_N,
        bk=bk,
        cluster_m=2,
    )
    while ab_stages > TCGEN05_TWO_CTA_EDGE_K_TAIL_AB_STAGES and not smem.c_stages_fits(
        state,
        bm=TCGEN05_TWO_CTA_BLOCK_M,
        bn=TCGEN05_TWO_CTA_BLOCK_N,
        bk=bk,
        cluster_m=2,
        ab_stages=ab_stages,
        c_stages=2,
        has_source_c=False,
    ):
        ab_stages -= 1
    return ab_stages


def _plain_edge_seed_config(state: CuteTcgen05Config) -> Config | None:
    """Autotune seed for the plain (no-aux) edge+K-tail cluster_m=2 family.

    The deep-AB edge regime: bk=64 halves per-stage AB SMEM so a 16-bit
    kernel fits a 5-stage AB pipeline (bf16 5000^3: 948 TFLOP/s vs 815 at
    the bk=128/ab=2 projection). Partial stripes and the K tail stay
    clamped TMA boxes; the TMA-store epilogue covers fringe output tiles
    via descriptor clamping. Seeding also widens the ab-stages fragment
    via the compiler-seed mechanism so nearby depths stay explorable.
    """
    if state.aux_kernel_detected or state.matmul_has_leading_passthrough:
        return None
    constraints = state.cluster_m2_search_constraints
    if constraints is None or not constraints.allow_edge_k_tail_family:
        return None
    if TCGEN05_TWO_CTA_SEED_PID_TYPE not in state.allowed_pid_types:
        return None
    fragments = facts._matmul_block_fragments(state)
    if fragments is None:
        return None
    bm_fragment, bn_fragment, bk_fragment = fragments
    if not (
        bm_fragment.low <= TCGEN05_TWO_CTA_BLOCK_M
        and bn_fragment.low <= TCGEN05_TWO_CTA_BLOCK_N
    ):
        return None
    bk = TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K
    if not (
        bk_fragment.low <= bk <= bk_fragment.high
        and repair.cluster_m2_bk_is_valid(bk, constraints)
    ):
        bk = TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K
        if not (
            bk_fragment.low <= bk <= bk_fragment.high
            and repair.cluster_m2_bk_is_valid(bk, constraints)
        ):
            return None
    ab_stages = _plain_edge_deep_ab_stages(state, bk)
    if ab_stages <= 0:
        return None
    block_sizes = facts._matmul_seed_block_sizes(
        state, bm=TCGEN05_TWO_CTA_BLOCK_M, bn=TCGEN05_TWO_CTA_BLOCK_N, bk=bk
    )
    if block_sizes is None:
        return None
    seed_config: dict[str, Any] = {
        "block_sizes": block_sizes,
        "pid_type": TCGEN05_TWO_CTA_SEED_PID_TYPE,
        "l2_groupings": [TCGEN05_TWO_CTA_SEED_L2_GROUPING],
        "tcgen05_cluster_m": 2,
        "tcgen05_num_epi_warps": 4,
        "tcgen05_ab_stages": ab_stages,
    }
    if surface._clc_persistence_search_enabled(state):
        # CLC dynamic persistence also wins on the deep-AB edge family
        # (bf16 5000^3: 883 vs 859 TFLOP/s static, same-GPU pair).
        seed_config[TCGEN05_STRATEGY_CONFIG_KEY] = (
            Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
        )
        seed_config[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY] = (
            Tcgen05PersistenceModel.CLC_PERSISTENT.value
        )
        seed_config[TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY] = 1
    if state.config_spec.indexing.length == 3:
        seed_config["indexing"] = ["tensor_descriptor"] * 3
    return Config(**seed_config)


def _rowvec_edge_pair128_seed_base(state: CuteTcgen05Config) -> Config:
    """The knobs the 128-row pair seeds of a row-vector epilogue on the edge
    K-tail family start from (``repair.edge_pair128_rowvec_aux``): the plain
    edge seed's walk, and the rows loaded behind the accumulator wait, the
    placement under which every tile takes the pair's clipped TMA store
    (``pre_acc_wait`` keeps the split store, whose fringe pairs write
    through the SIMT store; the search still draws it)."""
    seed_config: dict[str, Any] = {
        "pid_type": TCGEN05_TWO_CTA_SEED_PID_TYPE,
        "l2_groupings": [TCGEN05_TWO_CTA_SEED_L2_GROUPING],
        "tcgen05_cluster_m": 2,
        "tcgen05_num_epi_warps": 4,
        TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY: (
            TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT
        ),
        "indexing": ["tensor_descriptor"] * state.config_spec.indexing.length,
    }
    return Config(**seed_config)


def _plain_edge_pair128_seed_configs(
    state: CuteTcgen05Config, edge_seed: Config
) -> list[Config]:
    """128-row CTA-pair twins of the plain edge seed, or of a row-vector
    epilogue's base (``_rowvec_edge_pair128_seed_base``), where the family
    runs them (``plain_pair128_admitted``), at each of its widths
    (``repair.plain_pair128_widths``). bf16 1000^3 runs the 128x128 pair at
    7.5 us against the 256-row edge seed's 11.3 and the flat one-CTA
    winner's 8.4 (burst timer; cuBLAS, a 2x1-cluster 64x112 kernel, 6.5 us
    burst and 7.4 us sustained).

    The 64-wide pair's grid runs one tile per CTA, so its ring holds the
    whole K loop where it fits, and it comes with its two-A/B-load-warp twin
    and its 2x2 cluster (A multicast across the two pairs of a cluster,
    where its N tiles pair, which the paired pipeline takes): cuBLAS runs
    bf16 128x4096x1000 with b stored [K, N] on the swapped 64x64 2-CTA tile
    in 2x2 clusters. GB300, CUDA graphs over cold inputs, of cuBLAS: the 64
    pairs of 128x64 on 2x1 clusters 0.76, on 2x2 clusters 1.02; bf16
    128x3072x1000 0.71 / 0.94 (its full-effort search picked the 2x2 at
    0.935); the one-CTA picks without them 0.78 / 0.72. With the 2x2's
    operand prefetch (``cute_mma._flat_operand_l2_prefetch_footprint``) the
    2x2 runs 1.05 and 1.02.
    """
    if not repair.plain_pair128_admitted(state):
        return []
    fragments = facts._matmul_block_fragments(state)
    assert fragments is not None
    _bm_fragment, _bn_fragment, bk_fragment = fragments
    seeds: list[Config] = []
    constraints = state.cluster_m2_search_constraints
    assert constraints is not None
    extents = state.matmul_compile_time_static_extents
    assert extents is not None
    k = cast("int", extents[2])
    for bn in repair.plain_pair128_widths(state):
        for bk, stages in ((64, 5), (128, 6)):
            if not bk_fragment.low <= bk <= bk_fragment.high:
                continue
            # The edge family's K-tile rule (a bk the search repair would
            # rewrite is no seed) and a ring depth that fits the pair.
            if not repair.cluster_m2_bk_is_valid(bk, constraints):
                continue
            fit = smem.max_ab_stages_that_fit(state, bm=128, bn=bn, bk=bk, cluster_m=2)
            if fit <= 0:
                continue
            if bn < 128:
                # (the whole K loop in flight, a partial last k-block included)
                stages = -(-k // bk)
            seed_blocks = facts._matmul_seed_block_sizes(state, bm=128, bn=bn, bk=bk)
            if seed_blocks is None:
                continue
            seed_config: dict[str, Any] = dict(edge_seed.config)
            seed_config.update(
                {
                    "block_sizes": seed_blocks,
                    TCGEN05_CTA_GROUP_CONFIG_KEY: "two",
                    "tcgen05_cluster_m": 2,
                    "tcgen05_cluster_n": 1,
                    "tcgen05_ab_stages": min(stages, fit),
                    "tcgen05_acc_stages": 2,
                    "tcgen05_c_stages": 2,
                }
            )
            for key in (
                TCGEN05_STRATEGY_CONFIG_KEY,
                TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY,
                TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY,
            ):
                seed_config.pop(key, None)
            seeds.append(Config(**seed_config))
            if bn == 128:
                # The 128-wide pair's 2x2 twin (A multicast over the two
                # pairs of an M tile), where its N tiles pair and the search
                # repair keeps it (``repair.edge_pair128_cluster_n2_is_valid``:
                # the edge K-tail family, whose single ragged edge runs one
                # N cluster).
                wide_cn2: dict[str, Any] = seed_config | {"tcgen05_cluster_n": 2}
                projected = cast(
                    "dict[str, object]", repair._container_snapshot(wide_cn2)
                )
                repair.fix_search_config(state, projected)
                if (
                    projected.get("tcgen05_cluster_n") == 2
                    and projected.get("block_sizes") == wide_cn2["block_sizes"]
                ):
                    seeds.append(Config.from_dict(wide_cn2))
                continue
            two_warps = surface.shared_ring_producer_search_enabled(state)
            if two_warps:
                seeds.append(
                    Config.from_dict(
                        seed_config | {TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY: 2}
                    )
                )
            cn2: dict[str, Any] = seed_config | {
                "tcgen05_cluster_n": 2,
                TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY: 2 if two_warps else 1,
            }
            if (
                repair._cluster_n2_n_tile_refusal(state, cn2) is None
                and _paired_pipeline_parameters(state, cn2) is not None
            ):
                seeds.append(Config.from_dict(cn2))
    return seeds


def _plain_cluster_n2_seed_config(
    state: CuteTcgen05Config, *, deep: bool = False, bk: int | None = None
) -> Config | None:
    """Autotune seed for the 4-CTA (cluster 2x2) multicast family.

    A multicast across the two CTA pairs of a cluster (B stays inside each
    pair) halves A traffic, which wins on K-dominated full-tile shapes
    (fp16 4096x4096x32768: 911 vs 824 TFLOP/s); cuBLAS's nvjet picks 2x2
    clusters for the same shape. This seeds the static-persistent
    monolithic family; a CLC-persistent variant is layered on in
    ``autotune_seed_configs`` and the search's terminal refinement
    arbitrates between them.

    ``deep`` is nvjet's ``64x6`` staging of the same tile: bk=64 with a
    six-deep AB ring (same SMEM as bk=128/ab=3). The finer stages land the
    first MMA earlier and shorten the drain after the last stage, which is
    the whole difference on one-wave shapes where every CTA runs a single
    tile (fp16 2048x4096x2048 with a bias epilogue: 28.3 vs 29.0 us device
    time, cuBLAS 26.7).

    Row-vector broadcast epilogues (``acc + bias[n]``) ride the same
    family: their per-tile aux is a 512 B row staged once per warp in SMEM,
    so they take the plain seed plus the ``pre_acc_wait`` placement that
    enables the stage. Exact-shape (source-C) epilogues keep their own
    C-input seeds.
    """
    rowvec_aux_only = (
        state.aux_kernel_detected and not state.exact_shape_aux_kernel_detected
    )
    if (
        state.aux_kernel_detected and not rowvec_aux_only
    ) or state.matmul_has_leading_passthrough:
        return None
    constraints = state.cluster_m2_search_constraints
    if (
        constraints is None
        or constraints.allow_edge_k_tail_family
        or constraints.one_wave_only
    ):
        return None
    if TCGEN05_TWO_CTA_SEED_PID_TYPE not in state.allowed_pid_types:
        return None
    fragments = facts._matmul_block_fragments(state)
    if fragments is None:
        return None
    bm_fragment, bn_fragment, bk_fragment = fragments
    if not (
        bm_fragment.low <= TCGEN05_TWO_CTA_BLOCK_M <= bm_fragment.high
        and bn_fragment.low <= TCGEN05_TWO_CTA_BLOCK_N <= bn_fragment.high
    ):
        return None
    if deep:
        assert bk is None, "deep seeds own their K tile"
        bk = seed_block_k(state, TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K)
        ab_stages = _two_cta_deep_ab_stages(state, bk)
        if not (
            bk_fragment.low <= bk <= bk_fragment.high
            and repair.cluster_m2_bk_is_valid(bk, constraints)
            and smem.ab_stages_three_fits(
                state,
                bm=TCGEN05_TWO_CTA_BLOCK_M,
                bn=TCGEN05_TWO_CTA_BLOCK_N,
                bk=bk,
                cluster_m=2,
                ab_stages=ab_stages,
            )
        ):
            return None
    else:
        choices = cluster_m2_seed_bk_choices(state)
        if not choices or (bk is not None and bk not in choices):
            return None
        if bk is None:
            bk = choices[0]
        # ab=3 only where the SMEM-budget gate admits it (B200-class
        # optin); sub-B200 devices keep the known-good ab=2 envelope.
        ab_stages = 3 if state.ab_stages_three_search_constraints is not None else 2
    block_sizes = facts._matmul_seed_block_sizes(
        state, bm=TCGEN05_TWO_CTA_BLOCK_M, bn=TCGEN05_TWO_CTA_BLOCK_N, bk=bk
    )
    if block_sizes is None:
        return None
    seed_config: dict[str, Any] = {
        "block_sizes": block_sizes,
        "pid_type": TCGEN05_TWO_CTA_SEED_PID_TYPE,
        "l2_groupings": [TCGEN05_TWO_CTA_SEED_L2_GROUPING],
        "tcgen05_cluster_m": 2,
        "tcgen05_cluster_n": 2,
        "tcgen05_num_epi_warps": 4,
        "tcgen05_ab_stages": ab_stages,
        # Persistent over the device's co-resident 2x2 clusters, as the
        # paired-pipeline 2x2 twin is: under the pair cap a grid of more
        # clusters than co-reside launches one 2x2 cluster per SM pair, so
        # the surplus run as a second hardware wave after the first has
        # finished all its tiles. bf16 2048x20008x768 transposed (79 x 4 =
        # 316 clusters on GB300, 36 co-resident): the pair cap launches 76
        # clusters, 0.70 of cuBLAS; capped at the 36, 1.01 (both at this
        # seed's L2 grouping of 4).
        TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY: (
            TCGEN05_PERSISTENT_GRID_CAP_RESIDENT_CLUSTERS
        ),
    }
    if deep:
        seed_config["tcgen05_c_stages"] = 2
    if rowvec_aux_only and smem.rowvec_aux_stage_fits(
        state,
        bm=TCGEN05_TWO_CTA_BLOCK_M,
        bn=TCGEN05_TWO_CTA_BLOCK_N,
        bk=bk,
        cluster_m=2,
        ab_stages=ab_stages,
        c_stages=2,
    ):
        seed_config[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = (
            TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
        )
    if state.config_spec.indexing.length == 3:
        seed_config["indexing"] = ["tensor_descriptor"] * 3
    return Config(**seed_config)


def _two_cta_deep_ab_stages(state: CuteTcgen05Config, bk: int) -> int:
    """AB depth of the deep (bk=64; bk=32 for 4-byte operands) 256x256
    two-CTA seed.

    nvjet's 64x6 ring for 16-bit operands; fp8 operands halve the
    per-stage SMEM, so the ring goes as deep as the budget admits (12 at
    256x256x64, nvjet's fp8 kernels run 128x6 = the same bytes in flight).
    Row-vector aux kernels whose seed stages the row hand it one AB
    stage where that is what admits the stage
    (``_deep_ab_stages_with_rowvec_stage``).
    """
    constraints = state.ab_stages_three_search_constraints
    if constraints is None or constraints.dtype_bytes != 1:
        ab_stages = TCGEN05_TWO_CTA_DEEP_AB_STAGES
    else:
        fit = smem.max_ab_stages_that_fit(
            state,
            bm=TCGEN05_TWO_CTA_BLOCK_M,
            bn=TCGEN05_TWO_CTA_BLOCK_N,
            bk=bk,
            cluster_m=2,
        )
        ab_stages = max(TCGEN05_TWO_CTA_DEEP_AB_STAGES, fit)
    return _deep_ab_stages_with_rowvec_stage(state, ab_stages, bk=bk)


def _deep_ab_stages_with_rowvec_stage(
    state: CuteTcgen05Config, ab_stages: int, *, bk: int
) -> int:
    """Make room for the deep seed's ``pre_acc_wait`` row stage.

    The AB-only depth fills the budget the seed gates see, so a row stage
    that the full SMEM model (``rowvec_aux_stage_fits``: AB ring + C ring
    + row stage) does not admit next to it would cost the seed its
    placement. Where one stage less admits the stage, take it: a 32-bit
    row's 4 KiB warp-private stage overflows next to the 192 KiB ring and
    the 32 KiB (128, 64) C ring at ab=6 (fp16) and ab=12 (fp8), and ab=5
    / ab=11 with the stage measured 2.1 us faster than the nominal depth
    without it at 2048x4096x2048 (fp16 33.8 vs 35.8 us, fp8 20.6 vs
    22.7 us; the shallower ring alone costs nothing there, and the same
    holds on the 2x1 twin). Rows that take no stage (unpromoted 16-bit
    rows) and exact-shape epilogues keep the nominal depth, as does a
    stage that one AB stage does not make room for.
    """
    facts = state.rowvec_aux_facts
    if (
        facts is None
        or not state.aux_kernel_detected
        or state.exact_shape_aux_kernel_detected
        or ab_stages <= 1
        or tcgen05_rowvec_stage_smem_bytes(
            rows=facts.rows, bn=TCGEN05_TWO_CTA_BLOCK_N, epi_warps=4
        )
        == 0
    ):
        return ab_stages

    def fits(depth: int) -> bool:
        return smem.rowvec_aux_stage_fits(
            state,
            bm=TCGEN05_TWO_CTA_BLOCK_M,
            bn=TCGEN05_TWO_CTA_BLOCK_N,
            bk=bk,
            cluster_m=2,
            ab_stages=depth,
            c_stages=2,
        )

    if fits(ab_stages) or not fits(ab_stages - 1):
        return ab_stages
    return ab_stages - 1


def _aux_tma_seed_config(
    state: CuteTcgen05Config, c_input_seed: Config
) -> Config | None:
    if not surface._aux_tma_search_enabled(state):
        return None
    seed_config: dict[str, Any] = dict(c_input_seed.config)
    seed_config[TCGEN05_AUX_LOAD_MODE_CONFIG_KEY] = TCGEN05_AUX_LOAD_MODE_TMA
    return Config(**seed_config)


def _clc_persistence_seed_config(
    state: CuteTcgen05Config, base_seed: Config
) -> Config | None:
    if not (
        surface._clc_persistence_search_enabled(state)
        and surface._aux_tma_edge_search_enabled(state)
    ):
        return None
    seed_config: dict[str, Any] = dict(base_seed.config)
    seed_config[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY] = (
        Tcgen05PersistenceModel.CLC_PERSISTENT.value
    )
    return Config(**seed_config)


def _set_clc_aux_tma_edge_perf_knobs(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    config["tcgen05_acc_stages"] = TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_ACC_STAGES
    config["l2_groupings"] = [TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_L2_GROUPING]
    range_knobs = _clc_aux_tma_edge_range_knobs(state)
    if range_knobs is not None:
        (
            config["range_flattens"],
            config["range_multi_buffers"],
            config["range_warp_specializes"],
        ) = range_knobs


def _clc_aux_tma_wide_n_seed_config(
    state: CuteTcgen05Config, clc_aux_tma_seed: Config
) -> Config:
    seed_config: dict[str, Any] = dict(clc_aux_tma_seed.config)
    _set_clc_aux_tma_edge_perf_knobs(state, seed_config)
    return Config(**seed_config)


def _clc_aux_tma_edge_range_knobs(
    state: CuteTcgen05Config,
) -> tuple[list[bool | None], list[bool | None], list[bool | None]] | None:
    k_range_index = _clc_aux_tma_matmul_k_range_index(state)
    if k_range_index is None:
        return None
    range_flattens: list[bool | None] = [None for _ in state.config_spec.range_flattens]
    range_multi_buffers: list[bool | None] = [
        None for _ in state.config_spec.range_multi_buffers
    ]
    range_warp_specializes: list[bool | None] = [
        None for _ in state.config_spec.range_warp_specialize
    ]
    range_flattens[k_range_index] = (
        TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_K_RANGE_FLATTEN
    )
    range_multi_buffers[k_range_index] = (
        TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_K_RANGE_MULTI_BUFFER
    )
    range_warp_specializes[k_range_index] = (
        TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_K_RANGE_WARP_SPECIALIZE
    )
    return range_flattens, range_multi_buffers, range_warp_specializes


def _clc_aux_tma_matmul_k_range_index(state: CuteTcgen05Config) -> int | None:
    k_range_indices: set[int] = set()
    range_flattens_ids = state.config_spec.range_flattens.valid_block_ids()
    range_multi_buffers_ids = state.config_spec.range_multi_buffers.valid_block_ids()
    range_warp_specialize_ids = (
        state.config_spec.range_warp_specialize.valid_block_ids()
    )
    for fact in state.config_spec.matmul_facts:
        k_block_id = fact.k_block_id
        if k_block_id is None:
            continue
        in_range_maps = (
            k_block_id in range_flattens_ids,
            k_block_id in range_multi_buffers_ids,
            k_block_id in range_warp_specialize_ids,
        )
        if not any(in_range_maps):
            continue
        if not all(in_range_maps):
            return None
        range_index = state.config_spec.range_flattens.block_id_to_index(k_block_id)
        if range_index != state.config_spec.range_multi_buffers.block_id_to_index(
            k_block_id
        ):
            return None
        if range_index != state.config_spec.range_warp_specialize.block_id_to_index(
            k_block_id
        ):
            return None
        k_range_indices.add(range_index)
    if len(k_range_indices) != 1:
        return None
    return next(iter(k_range_indices))


def _clc_aux_tma_deep_seed_configs(
    state: CuteTcgen05Config, clc_aux_tma_seed: Config
) -> list[Config]:
    """Half-depth K tile twins of the CLC + aux-TMA edge seed, on the 2x1
    pair and on the 2x2 cluster.

    The seed's 128-deep tile holds two AB stages beside the producer warp's
    rings; the 64-deep tile holds the same bytes in twice the stages and one
    stage more (``repair.aux_tma_edge_pair_ab_stages``), and the 2x2 cluster
    multicasts A across its two pairs, as on the plain edge family (Quack's
    winning shape for a ragged GEMM with a residual: 256x256 tiles, 2x2
    clusters, CLC, five 64-deep stages).  GB300, bf16 5000x5000x5000 with a
    bias + residual + GELU epilogue: the seed 265.8 us, its 2x2 twin 249.6,
    the deep pair 227.8, the deep 2x2 cluster 214.0 in groups of one M tile
    (237.8 in the seed's groups of eight), Quack 193.9.  Both twins start
    from the plain raster; the search owns the tile order from there.
    """
    constraints = state.cluster_m2_search_constraints
    fragments = facts._matmul_block_fragments(state)
    if constraints is None or fragments is None:
        return []
    bk = TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K
    bk_fragment = fragments[2]
    if not (
        bk_fragment.low <= bk <= bk_fragment.high
        and repair.cluster_m2_bk_is_valid(bk, constraints)
    ):
        return []
    deep: dict[str, Any] = dict(clc_aux_tma_seed.config)
    deep["block_sizes"] = facts._matmul_seed_block_sizes(
        state, bm=TCGEN05_TWO_CTA_BLOCK_M, bn=TCGEN05_TWO_CTA_BLOCK_N, bk=bk
    )
    deep["l2_groupings"] = [1]
    ab_stages = repair.aux_tma_edge_pair_ab_stages(state, deep)
    if ab_stages is None:
        return []
    deep["tcgen05_ab_stages"] = ab_stages
    twins = [Config(**deep)]
    cluster_n2: dict[str, Any] = {**deep, "tcgen05_cluster_n": 2}
    # A cluster pairs N tiles: an odd static N tile count refuses it, and
    # a single ragged edge with a K tail runs on one N cluster only.
    if repair._cluster_n2_n_tile_refusal(
        state, cluster_n2
    ) is None and not repair.single_edge_k_tail_cluster_n2(state, cluster_n2):
        twins.append(Config(**cluster_n2))
    return twins


def _clc_aux_tma_narrow_subtile_seed_config(
    state: CuteTcgen05Config, deep_seed: Config
) -> Config | None:
    """A deep CLC + aux-TMA seed (``_clc_aux_tma_deep_seed_configs``) again
    at the (128, 32) subtile, where that buys an AB stage; else None.

    The producer's ring and the C ring stage the epilogue's subtile
    (``repair._producer_pair_subtile_refusal``): 32 KiB each at the
    with-source (128, 64) of a 16-bit GEMM with one residual, 16 KiB at
    (128, 32), which is the sixth 64-deep stage. GB300, bf16 5000x5000x5000
    with a bias + residual + GELU epilogue on the deep 2x2 cluster with the
    rolled subtile loop, pinned: five stages 196.7 us at (128, 64) and 197.3
    at (128, 32), six stages at (128, 32) 193.3 to 194.3 (Quack 194.4).
    """
    narrow: dict[str, Any] = {
        **deep_seed.config,
        TCGEN05_EPI_SUBTILE_N_CONFIG_KEY: TCGEN05_PRODUCER_PAIR_NARROW_SUBTILE_N,
    }
    if repair.epi_subtile_refusal(state, narrow) is not None:
        return None
    narrow_stages = repair.aux_tma_edge_pair_ab_stages(state, narrow)
    deep_stages = cast("int", deep_seed.config["tcgen05_ab_stages"])
    if narrow_stages is None or narrow_stages <= deep_stages:
        return None
    narrow["tcgen05_ab_stages"] = narrow_stages
    return Config(**narrow)


def _clc_aux_tma_narrow_n_seed_config(
    state: CuteTcgen05Config, clc_aux_tma_seed: Config
) -> Config | None:
    if not facts._has_any_matmul_fact_n_edge_for_block_n(
        state, TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_N
    ):
        return None
    fragments = facts._matmul_block_fragments(state)
    if fragments is None:
        return None
    bn_fragment = fragments[1]
    if not (
        bn_fragment.low
        <= TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_N
        <= bn_fragment.high
    ):
        return None
    constraints = state.cluster_m2_search_constraints
    if (
        constraints is None
        or constraints.one_wave_only
        or not repair.cluster_m2_bk_is_valid(
            TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_K,
            constraints,
        )
    ):
        return None
    narrow_blocks = facts._matmul_seed_block_sizes(
        state,
        bm=TCGEN05_TWO_CTA_BLOCK_M,
        bn=TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_N,
        bk=TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_K,
    )
    if narrow_blocks is None:
        return None
    seed_config: dict[str, Any] = dict(clc_aux_tma_seed.config)
    seed_config["block_sizes"] = narrow_blocks
    seed_config["tcgen05_acc_stages"] = TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_ACC_STAGES
    seed_config["l2_groupings"] = [TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_L2_GROUPING]
    return Config(**seed_config)


# The widest ``l2_groupings`` choice (``L2GroupingSpec``) and the swizzle the
# grouped seed's 2x2 form walks under.
_EPILOGUE_GROUP_SEED_MAX_L2_GROUPING = 64
_EPILOGUE_GROUP_SEED_L2_SWIZZLE_SIZE = 4


def _epilogue_group_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """Two epilogue warp groups over (128, 32) subtiles on the register-read
    256x256 pair of a whole-tile 16-bit GEMM whose epilogue is math-bound (a
    transcendental op) and reads an exact-shape operand, on the 2x2 cluster
    and the 2x1 pair, at the deepest AB ring the search repair keeps.

    The default tile heuristic gives such an epilogue two groups, with the
    narrow subtile only where its register prefetch ring is admitted
    (``CuteTcgen05DefaultTileHeuristic._multi_group_epilogue_values``; a
    row-vector operand refuses it). The groups and the subtile each take a
    search step that loses on its own, and a search that starts beside the
    staged families' seeds (``epi_tma``, the producer warp) settles there.
    GB300, fp16 6144^3 with bias + residual + GELU, cold full searches (us
    per call on the benchmark's timer, Quack 329): this point reached from
    the register-read seeds alone 331.5; with the staged seeds beside them
    and no seed here, the epilogue-issued ring at one group, 334.9 and
    336.4 (the search's own readings: 0.2847 ms against 0.2894).

    The 2x2 form is capped at the co-resident clusters, as the family's
    static 2x2 seed (``_plain_cluster_n2_seed_config``), and walks the M
    tiles as one group under an L2 swizzle of four clusters: the tile order
    decides as much as the epilogue there. The same kernel pinned, by
    ``l2_groupings`` / ``tcgen05_l2_swizzle_size`` (us): 4 / 1 339 to 344,
    1 / 1 342, 16 / 1 333, 64 / 1 341, 4 / 4 337, 16 / 4 339, 64 / 2 336,
    64 / 4 329, 64 / 8 349. Both knobs have to move, so a search that starts
    on the family's grouping of 4 does not get there by single steps.
    """
    pipeline_facts = state.pipeline_smem_facts
    rowvec_facts = state.rowvec_aux_facts
    constraints = state.cluster_m2_search_constraints
    fragments = facts._matmul_block_fragments(state)
    if (
        pipeline_facts is None
        or not pipeline_facts.epilogue_transcendental
        or not state.exact_shape_aux_kernel_detected
        or rowvec_facts is None
        or rowvec_facts.output_itemsize != 2
        or state.matmul_has_leading_passthrough
        or constraints is None
        or constraints.allow_edge_k_tail_family
        or constraints.one_wave_only
        or TCGEN05_TWO_CTA_SEED_PID_TYPE not in state.allowed_pid_types
        or fragments is None
    ):
        return []
    bm_fragment, bn_fragment, bk_fragment = fragments
    bk = seed_block_k(state, TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K)
    if not (
        bm_fragment.low <= TCGEN05_TWO_CTA_BLOCK_M <= bm_fragment.high
        and bn_fragment.low <= TCGEN05_TWO_CTA_BLOCK_N <= bn_fragment.high
        and bk_fragment.low <= bk <= bk_fragment.high
        and repair.cluster_m2_bk_is_valid(bk, constraints)
    ):
        return []
    deepest = smem.max_ab_stages_that_fit(
        state,
        bm=TCGEN05_TWO_CTA_BLOCK_M,
        bn=TCGEN05_TWO_CTA_BLOCK_N,
        bk=bk,
        cluster_m=2,
    )
    kept = (
        "tcgen05_cluster_m",
        "tcgen05_cluster_n",
        "tcgen05_ab_stages",
        TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY,
        TCGEN05_EPI_SUBTILE_N_CONFIG_KEY,
    )
    extents = state.matmul_compile_time_static_extents
    m_tiles = (
        -(-extents[0] // TCGEN05_TWO_CTA_BLOCK_M)
        if extents is not None and extents[0] is not None and extents[0] > 0
        else None
    )
    seeds: list[Config] = []
    for cluster_n in (2, 1):
        for ab_stages in range(deepest, 1, -1):
            candidate: dict[str, Any] = {
                "block_sizes": facts._matmul_seed_block_sizes(
                    state,
                    bm=TCGEN05_TWO_CTA_BLOCK_M,
                    bn=TCGEN05_TWO_CTA_BLOCK_N,
                    bk=bk,
                ),
                "pid_type": TCGEN05_TWO_CTA_SEED_PID_TYPE,
                "l2_groupings": [TCGEN05_TWO_CTA_SEED_L2_GROUPING],
                "tcgen05_cluster_m": 2,
                "tcgen05_cluster_n": cluster_n,
                "tcgen05_num_epi_warps": 4,
                "tcgen05_ab_stages": ab_stages,
                "tcgen05_acc_stages": 2,
                "tcgen05_c_stages": 2,
                TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY: 2,
                TCGEN05_EPI_SUBTILE_N_CONFIG_KEY: 32,
                TCGEN05_AUX_LOAD_MODE_CONFIG_KEY: TCGEN05_AUX_LOAD_MODE_SIMT,
            }
            walk: tuple[str, ...] = ()
            if cluster_n == 2:
                # (under the pair cap the surplus clusters run as a second
                # hardware wave: 0.358 ms on the search's timer in the
                # search above, against 0.285)
                candidate[TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY] = (
                    TCGEN05_PERSISTENT_GRID_CAP_RESIDENT_CLUSTERS
                )
                walk = (TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY,)
                if m_tiles is not None:
                    candidate["l2_groupings"] = [
                        min(
                            _EPILOGUE_GROUP_SEED_MAX_L2_GROUPING,
                            1 << (m_tiles - 1).bit_length(),
                        )
                    ]
                    candidate[TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY] = (
                        _EPILOGUE_GROUP_SEED_L2_SWIZZLE_SIZE
                    )
                    walk = (
                        *walk,
                        "l2_groupings",
                        TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY,
                    )
                # A cluster pairs N tiles: an odd static N tile count leaves
                # the pair (the strict normalizer's check, which the search
                # repair below does not run).
                if repair._cluster_n2_n_tile_refusal(state, candidate) is not None:
                    break
            # (the search repair is the judge of the rings, the knobs and
            # the 2x2 form's walk: a seed it would rewrite is no seed)
            projected = dict(candidate)
            projected["block_sizes"] = list(candidate["block_sizes"])
            projected["l2_groupings"] = list(candidate["l2_groupings"])
            repair.fix_search_config(state, projected)
            if projected["block_sizes"] == candidate["block_sizes"] and all(
                projected.get(key) == candidate[key] for key in (*kept, *walk)
            ):
                seeds.append(Config(**candidate))
                break
    return seeds


def _resident_cluster_walk_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """The static 2x2 cluster of a whole-tile GEMM with an exact-shape
    auxiliary operand, on the co-resident clusters, walking the M tiles as
    one group under an L2 swizzle of four clusters: the 256x256 pair at its
    deep K tile (``seed_block_k``: 64 elements of 16 bits, 32 of fp32 as
    tf32), register reads, at the deepest AB ring the search repair keeps.

    The tile order decides as much as any other knob on this cluster, and
    its two knobs have to move together (``_epilogue_group_seed_configs``),
    so a search that starts beside the family's raster reaches the walk by
    luck: three cold full searches of bf16 6144^3 + residual on one surface
    read 0.990, 1.000 and 0.992 of Quack (the 1.000 found a swizzle of four
    in generation 13), and two of fp32 4096^3 with bias + residual + GELU,
    which has no paired-pipeline seeds at all, 1.010 (2x2 under a swizzle,
    from a random first-generation sample on a grouping of 1) and 0.984
    (2x1; its 2x2 samples sat on groupings of 2 and 64 without a swizzle and
    read 0.213 and 0.229 ms against 0.174). GB300, pinned, us per call: the
    fp32 GEMM's 2x1 cold winner 188.6, the 2x2 cluster on this walk (one
    group of its 16 M tiles, swizzle 4) 181.0 to 183.2, on 8 / 8 184.2, on
    8 / 4 186.2 (Quack 185.6); the bf16 residual's 2x2 cold winner on its
    own walk (8 / 1) 303.7, on this one 300.7 (Quack 301 to 302).
    """
    constraints = state.cluster_m2_search_constraints
    fragments = facts._matmul_block_fragments(state)
    extents = state.matmul_compile_time_static_extents
    if (
        not state.exact_shape_aux_kernel_detected
        or state.matmul_has_leading_passthrough
        or constraints is None
        or constraints.allow_edge_k_tail_family
        or constraints.one_wave_only
        or TCGEN05_TWO_CTA_SEED_PID_TYPE not in state.allowed_pid_types
        or fragments is None
        or extents is None
        or extents[0] is None
        or extents[0] <= 0
    ):
        return []
    bm_fragment, bn_fragment, bk_fragment = fragments
    bk = seed_block_k(state, TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K)
    if not (
        bm_fragment.low <= TCGEN05_TWO_CTA_BLOCK_M <= bm_fragment.high
        and bn_fragment.low <= TCGEN05_TWO_CTA_BLOCK_N <= bn_fragment.high
        and bk_fragment.low <= bk <= bk_fragment.high
        and repair.cluster_m2_bk_is_valid(bk, constraints)
        # (whole tiles: where the walk was measured)
        and facts._static_full_tiles(
            state, bm=TCGEN05_TWO_CTA_BLOCK_M, bn=TCGEN05_TWO_CTA_BLOCK_N, bk=bk
        )
    ):
        return []
    m_tiles = -(-extents[0] // TCGEN05_TWO_CTA_BLOCK_M)
    walk: dict[str, Any] = {
        TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY: (
            TCGEN05_PERSISTENT_GRID_CAP_RESIDENT_CLUSTERS
        ),
        "l2_groupings": [
            min(_EPILOGUE_GROUP_SEED_MAX_L2_GROUPING, 1 << (m_tiles - 1).bit_length())
        ],
        TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY: _EPILOGUE_GROUP_SEED_L2_SWIZZLE_SIZE,
    }
    kept = ("tcgen05_cluster_m", "tcgen05_cluster_n", "tcgen05_ab_stages", *walk)
    for ab_stages in range(TCGEN05_SMEM_AWARE_MAX_AB_STAGES, 1, -1):
        candidate: dict[str, Any] = {
            "block_sizes": facts._matmul_seed_block_sizes(
                state,
                bm=TCGEN05_TWO_CTA_BLOCK_M,
                bn=TCGEN05_TWO_CTA_BLOCK_N,
                bk=bk,
            ),
            "pid_type": TCGEN05_TWO_CTA_SEED_PID_TYPE,
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 2,
            "tcgen05_num_epi_warps": 4,
            "tcgen05_ab_stages": ab_stages,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
            TCGEN05_AUX_LOAD_MODE_CONFIG_KEY: TCGEN05_AUX_LOAD_MODE_SIMT,
            **walk,
        }
        # A cluster pairs N tiles: an odd static N tile count refuses it.
        if repair._cluster_n2_n_tile_refusal(state, candidate) is not None:
            return []
        # (the search repair is the judge of the cluster and the ring: a
        # seed it would rewrite is no seed)
        projected = dict(candidate)
        projected["block_sizes"] = list(candidate["block_sizes"])
        projected["l2_groupings"] = list(candidate["l2_groupings"])
        repair.fix_search_config(state, projected)
        if projected["block_sizes"] == candidate["block_sizes"] and all(
            projected.get(key) == candidate[key] for key in kept
        ):
            return [Config(**candidate)]
    return []


def _narrow_n_stream_pair128_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """The 128-row CTA pair across the whole N of a tall, narrow 16-bit GEMM
    over an output edge (``repair.narrow_n_stream_pair128_width``): one
    pair tile wide, its K in 64-deep stages, persistent over the M tiles
    on the pairs' interleaved walk (with one N tile every walk visits the
    same tiles, and the grid needs no L2 grouping). bf16 39200x176x192 on
    GB300: the 128x256 pair at four AB stages 6.66 us, seven 6.66, the flat
    search's pick 9.71 (``narrow_n_stream_pair128_width``)."""
    width = repair.narrow_n_stream_pair128_width(state)
    if width is None:
        return []
    bm = TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK
    bk = TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K
    fit = smem.max_ab_stages_that_fit(state, bm=bm, bn=width, bk=bk, cluster_m=2)
    if fit <= 0:
        return []
    seed_config: dict[str, Any] = {
        "block_sizes": facts._matmul_seed_block_sizes(state, bm=bm, bn=width, bk=bk),
        "pid_type": TCGEN05_TWO_CTA_SEED_PID_TYPE,
        "l2_groupings": [1],
        TCGEN05_CTA_GROUP_CONFIG_KEY: "two",
        "tcgen05_cluster_m": 2,
        "tcgen05_cluster_n": 1,
        "tcgen05_num_epi_warps": 4,
        "tcgen05_ab_stages": min(4, fit),
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
    }
    if state.config_spec.indexing.length == 3:
        seed_config["indexing"] = ["tensor_descriptor"] * 3
    return [Config(**seed_config)]


def _member_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """A members loop's tiles (``cute_mma._mma_member_chains``): the widest
    member tile whose stacked MMA is at most 256 columns (a plain 256-column
    tile on member-major tiles), on the 256-row pair and on one CTA, at the
    deepest AB ring that fits, with a TMEM accumulator ring of two stages
    where the stacked columns allow.

    A small launch takes narrower member tiles until its tiles fill the SMs
    (or the member tile reaches the search's floor): two 64 x 1024 x 1024
    members on 64 x 32 one-CTA tiles run 32 tiles in 3.4 us cold on GB300,
    where the pair's widest member tiles, 128 columns, run 8 in 7.0 (its
    64-column ones 16 in 4.7). A decode-sized M,
    whose search bound is 64 rows, seeds whole 64-row one-CTA tiles where M
    is a multiple of 64, and the pair otherwise (``repair`` runs a partial
    M tile there, whose TMA clips it)."""
    members = state.member_count
    if members <= 1:
        return []
    base = dict(state.config_spec.default_config().config)
    view = facts._matmul_config_view(state, base)
    bounds = facts._matmul_search_bounds(state)
    if view is None or bounds is None:
        return []
    blocks, m_index, n_index, k_index = view
    n_low, n_high = bounds[1]
    # Member-major tiles are one member's: a plain GEMM's widest tile where
    # the members do not stack, the stacked form's caps where the
    # ``tcgen05_member_major`` knob picks between the forms
    # (``CuteTcgen05Config.member_major_offered``), whose SMEM model they
    # share; such a loop seeds member-major tiles where its stacked tiles
    # leave SMs idle.
    widest = 256 if state.member_major else 1 << ((256 // members).bit_length() - 1)
    while widest > n_high and widest > n_low:
        widest //= 2
    if not n_low <= widest <= n_high:
        return []
    forms = (
        (True,)
        if state.member_major
        else (False, True)
        if state.member_major_offered
        else (False,)
    )
    extents = state.matmul_compile_time_static_extents
    m_extent = extents[0] if extents is not None else None
    n_extent = extents[1] if extents is not None else None
    k_extent = extents[2] if extents is not None else None
    tiles = [
        (bm, cluster_m)
        for bm, cluster_m in ((256, 2), (128, 1))
        if bounds[0][0] <= bm <= bounds[0][1]
    ]
    if not tiles and isinstance(m_extent, int):
        tiles = [(64, 1)] if m_extent % 64 == 0 else [(256, 2)]
    bk = seed_block_k(state, 64)

    def narrowed(bm: int, cluster_m: int, member_major: bool) -> tuple[int, bool]:
        """The member tile N narrowed while the launch's tiles (member-major
        tiles one member's each) are fewer than its CTA slots, down to the
        search's N floor (64 columns on the pair, whose paired pipeline
        takes nothing narrower, ``_paired_pipeline_parameters``; 128 on the
        pair for N-major members that may stack, whose shares the repair
        keeps whole 64-column atoms), and whether its tiles then fill the
        slots."""
        bn = widest
        if not (
            isinstance(m_extent, int)
            and isinstance(n_extent, int)
            and state.device_sm_count > 0
        ):
            return bn, True
        row_tiles = -(-m_extent // bm) * (members if member_major else 1)
        slots = state.device_sm_count // cluster_m
        floor = (
            n_low
            if cluster_m == 1
            else 128
            if not state.member_major and not state.member_b_k_major
            else max(n_low, 64)
        )
        while bn // 2 >= floor and row_tiles * -(-n_extent // bn) < slots:
            bn //= 2
        return bn, row_tiles * -(-n_extent // bn) >= slots

    seeds: list[Config] = []
    for member_major in forms:
        for bm, cluster_m in tiles:
            bn = narrowed(bm, cluster_m, member_major)[0]
            if cluster_m == 1:
                # One-CTA persistent member launches (both stacked and
                # member-major) run whole tiles only: narrow bn to a divisor of
                # N for member-major (e.g. 48 rows from 32 down to 16), and skip
                # any one-CTA seed that still leaves an output edge (repair moves
                # partial-output members to the two-CTA pair).
                if member_major and isinstance(n_extent, int):
                    while bn // 2 >= n_low and n_extent % bn != 0:
                        bn //= 2
                if any(
                    isinstance(extent, int) and extent % block != 0
                    for extent, block in ((m_extent, bm), (n_extent, bn))
                ):
                    continue
            if (
                member_major
                and state.member_major_offered
                and narrowed(bm, cluster_m, False)[1]
            ):
                # the stacked tiles already fill the SMs, reading the A tile
                # once for every member
                continue
            # The deepest AB ring the validation admits: a narrow tile streams
            # its K behind it (three 4096 x 4096 members over 16 tokens on
            # 128x16 one-CTA tiles, GB300: 13.7 us at 6 stages, 11.1 at the 10
            # that fit).
            stages = smem.max_ab_stages_that_fit(
                state, bm=bm, bn=bn, bk=bk, cluster_m=cluster_m
            )
            if stages < 2:
                continue
            block_sizes = list(blocks)
            block_sizes[m_index], block_sizes[n_index], block_sizes[k_index] = (
                bm,
                bn,
                bk,
            )
            config: dict[str, Any] = {
                **base,
                "block_sizes": block_sizes,
                "pid_type": "persistent_interleaved",
                TCGEN05_STRATEGY_CONFIG_KEY: "role_local_monolithic",
                TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: "static_persistent",
                "l2_groupings": [1]
                * len(cast("list[int]", base.get("l2_groupings", [1]))),
                "tcgen05_cluster_m": cluster_m,
                "tcgen05_cluster_n": 1,
                "tcgen05_cta_group": "two" if cluster_m == 2 else "auto",
                "tcgen05_ab_stages": stages,
                "tcgen05_acc_stages": 2 if 2 * smem.stacked_bn(state, bn) <= 512 else 1,
                "tcgen05_c_stages": 2,
                "tcgen05_num_epi_warps": 4,
                # the members' default layouts and launch (``repair``)
                "tcgen05_layout_strategy": "default",
                "tcgen05_tvm_ffi_launch": False,
                "tcgen05_flat_role_coordinates": False,
                **dict.fromkeys(TCGEN05_LAYOUT_OVERRIDES_KEYS),
            }
            if state.member_major_offered:
                config[TCGEN05_MEMBER_MAJOR_CONFIG_KEY] = member_major
            # the pair prices its C ring beside the AB ring
            # (``_validate_direct_entry_ab_stage_envelope``)
            if cluster_m == 2:
                limit = smem._paired_pipeline_stage_limit(state, config)
                if limit is None or limit < 2:
                    continue
                config["tcgen05_ab_stages"] = min(stages, limit)
            seeds.append(Config(**config))
            # A narrow-N (bn <= 32) decode member-major tile over a long K
            # streams faster at bk=128 (fewer K iterations per weight row:
            # 16x14336x4096 x2 GB300 cold 37.1 -> 36.5 us, matching cat_cuBLAS;
            # 32x14336x4096 37.4 -> 37.1 us).
            if (
                state.member_major
                and cluster_m == 1
                and bn <= 32
                and bk == 64
                and isinstance(k_extent, int)
                and k_extent >= 1024
                and bounds[2][0] <= 128 <= bounds[2][1]
            ):
                stages128 = smem.max_ab_stages_that_fit(
                    state, bm=bm, bn=bn, bk=128, cluster_m=1
                )
                if stages128 >= 2:
                    bs128 = list(block_sizes)
                    bs128[k_index] = 128
                    config128: dict[str, Any] = {
                        **config,
                        "block_sizes": bs128,
                        "tcgen05_ab_stages": stages128,
                    }
                    seeds.append(Config(**config128))
    return seeds


def odd_row_tall_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """Persistent one-CTA tiles across a tall 16-bit GEMM's whole N where no
    TMA store addresses its rows (``smem.one_cta_odd_row_bulk_shape``): one N
    tile on ``carrier_n(N)`` in ``TCGEN05_ONE_CTA_ODD_ROW_BULK_BLOCK_NS``
    (32, 64 or 128), whose staged store packs each tile's rows into one bulk
    copy (into a fresh destination; row by row into any other), at each K
    packet (64, 128) that tiles K whole with the deepest AB ring that fits
    beside the staged tile (``smem.odd_row_bulk_ab_stage_limit``). For the
    128-column carrier seeds 128-row tiles; for the 32- and 64-column
    carriers seeds both 128- and 64-row tiles. bf16 51200x85x256: 128x128x64
    at six stages (the default) 8.10 us vs 45.1 flat 64x16x16 and cuBLAS
    37.2; bf16 44800x36x2304: 64x64x64 / 64x64x128 34.2 us vs 53.8 flat
    128x32x32 (GB300)."""
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    if (
        not state.search_enabled
        or extents is None
        or fragments is None
        or any(not isinstance(value, int) or value <= 0 for value in extents)
        or state.device_sm_count <= 0
        or "persistent_interleaved" not in state.allowed_pid_types
    ):
        return []
    m, n, _k = cast("tuple[int, int, int]", extents)
    bn = carrier_n(n)
    bm_fragment, bn_fragment, bk_fragment = fragments
    if not (
        bn in TCGEN05_ONE_CTA_ODD_ROW_BULK_BLOCK_NS
        and m // TCGEN05_ONE_CTA_MAX_BLOCK_M >= state.device_sm_count
        and bn_fragment.low <= bn <= bn_fragment.high
    ):
        return []
    # For bn = 128 keep the 128-row tile; for narrower carriers (32, 64) seed
    # both 128- and 64-row tiles so the search can trade K-loop depth and L2
    # reuse against AB ring depth.
    bms = (
        (TCGEN05_ONE_CTA_MAX_BLOCK_M,)
        if bn == TCGEN05_TWO_CTA_NARROW_BLOCK_N
        else (TCGEN05_ONE_CTA_MAX_BLOCK_M, TCGEN05_ONE_CTA_MIN_BLOCK_M)
    )
    seeds: list[Config] = []
    for bm in bms:
        if not bm_fragment.low <= bm <= bm_fragment.high:
            continue
        for bk in (64, 128):
            if not (
                bk_fragment.low <= bk <= bk_fragment.high
                and smem.one_cta_odd_row_bulk_shape(state, bm=bm, bn=bn, bk=bk)
            ):
                continue
            stages = smem.odd_row_bulk_ab_stage_limit(state, bm=bm, bn=bn, bk=bk)
            block_sizes = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
            if not stages or block_sizes is None:
                continue
            seeds.append(
                Config(
                    block_sizes=block_sizes,
                    pid_type="persistent_interleaved",
                    tcgen05_cta_group="auto",
                    tcgen05_cluster_m=1,
                    tcgen05_cluster_n=1,
                    tcgen05_ab_stages=stages,
                    tcgen05_c_stages=2,
                    tcgen05_acc_stages=2,
                    tcgen05_persistence_model="static_persistent",
                    tcgen05_strategy="role_local_monolithic",
                    tcgen05_layout_strategy="default",
                    **dict.fromkeys(TCGEN05_LAYOUT_OVERRIDES_KEYS),
                )
            )
    return seeds


def _one_cta_cluster_split_k_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """One-CTA K-split cluster seeds (``tcgen05_split_k_cluster``) for a
    plain 16-bit GEMM of few output tiles and a long K loop: the S CTAs of a
    ``(1, S, 1)`` cluster each run K / S of one tile and reduce-scatter their
    fp32 partials through DSMEM, so a GEMM whose tiles leave most SMs idle
    fills them without a second launch or an L2 round trip.

    Per one-CTA tile of whole tiles (64 or 128 rows; 64 or 128 columns, plus
    the widest narrow width in (32, 16, 8) dividing N when 64 does not;
    64-deep K) whose T tiles fit in one resident wave at the widest split S in
    (16, 8, 4, 2) admitted by either the subtile-owned TMA store
    (``tcgen05_one_cta_cluster_split_k_subtile``) or the thread-owned direct
    store (``tcgen05_one_cta_cluster_split_k_thread_owned``), with K slices of
    at least ``TCGEN05_ONE_CTA_CLUSTER_SPLIT_K_SEED_MIN_SLICE_K_TILES`` K
    tiles and ``T <= resident_clusters(..., S)`` so GPC floorsweeping never
    spills a cluster into a second wave.
    """
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    pid = facts._preferred_persistent_pid_type(state)
    pipeline_facts = state.pipeline_smem_facts
    if (
        not state.search_enabled
        or state.device_sm_count <= 0
        or extents is None
        or fragments is None
        or pid is None
        or pipeline_facts is None
        or any(not isinstance(value, int) or value <= 0 for value in extents)
        or pipeline_facts.input_dtype_bytes != 2
        or (pipeline_facts.output_column_major and not state.swap_ab)
        or pipeline_facts.has_auxiliary_loads
        or state.aux_kernel_detected
        or not state.split_k_plain_body
        or state.matmul_has_leading_passthrough
        or state.matmul_leading_work_multiplier != 1
        or state.persistent_reserved_sms > 0
        or not state.matmul_inputs_tma_provable
        or state.split_k_reduction == "none"
        or state.matmul_radix_store is not None
        or not surface.split_k_search_choices(state)
    ):
        return []
    m, n, k = cast("tuple[int, int, int]", extents)
    bk = 64
    capability = state.config_spec.target_device_capability
    candidate_bns: list[int] = [64, 128]
    if n % 64 != 0:
        narrow_bn = next((width for width in (32, 16, 8) if n % width == 0), None)
        if narrow_bn is not None:
            candidate_bns.insert(0, narrow_bn)
    seeds: list[Config] = []
    for bm in (64, 128):
        for bn in candidate_bns:
            if not _tile_in_fragments(fragments, (bm, bn, bk)) or m % bm or n % bn:
                continue
            tiles = (m // bm) * (n // bn)
            if 2 * tiles > state.device_sm_count:
                continue
            splits = next(
                (
                    split
                    for split in (16, 8, 4, 2)
                    if (
                        (
                            state.matmul_operands_tma_provable
                            and tcgen05_one_cta_cluster_split_k_subtile(
                                bm=bm, bn=bn, splits=split
                            )
                            is not None
                        )
                        or tcgen05_one_cta_cluster_split_k_thread_owned(
                            bm=bm, bn=bn, splits=split
                        )
                    )
                    and k % (split * bk) == 0
                    and k // (split * bk)
                    >= TCGEN05_ONE_CTA_CLUSTER_SPLIT_K_SEED_MIN_SLICE_K_TILES
                    and tiles
                    <= resident_clusters(capability, state.device_sm_count, split)
                ),
                None,
            )
            if splits is None:
                continue
            thread_owned = tcgen05_one_cta_cluster_split_k_thread_owned(
                bm=bm, bn=bn, splits=splits
            )
            subtile = (
                None
                if thread_owned
                else tcgen05_one_cta_cluster_split_k_subtile(
                    bm=bm, bn=bn, splits=splits
                )
            )
            blocks = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
            assert blocks is not None
            config = Config(
                block_sizes=blocks,
                pid_type=pid,
                tcgen05_cluster_m=1,
                tcgen05_cluster_n=1,
                tcgen05_split_k=splits,
                tcgen05_split_k_cluster=True,
                tcgen05_ab_stages=2,
                tcgen05_acc_stages=2,
                tcgen05_c_stages=2,
            )
            stages = min(
                smem.max_ab_stages_that_fit(state, bm=bm, bn=bn, bk=bk, cluster_m=1),
                k // (splits * bk),
            )
            while stages >= 2 and not smem._config_arena_fits(
                state,
                config.config,
                bm=bm,
                bn=bn,
                bk=bk,
                cluster_m=1,
                ab_stages=stages,
                c_stages=0 if thread_owned else 2,
                epi_subtile_n=None if subtile is None else subtile[1],
            ):
                stages -= 1
            if stages < 2:
                continue
            config.config["tcgen05_ab_stages"] = stages
            seeds.append(config)
    return seeds


def _small_k_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """Seeds for 16-bit rank-2 GEMMs whose static K is narrower than one 64-deep
    k-block (``K in {16, 32}`` or 16-byte TMA-aligned ``32 < K < 64``).

    Standard paired-pipeline and multi-tile seeds require ``K >= 64`` (whole
    64-deep k-blocks), leaving pointwise convolutions such as EfficientNet
    ``conv1x1_bn`` (``25088x240x40``, ``200704x96x16``) with zero autotune
    seeds and stuck on the narrow ``[128, 16, 16]`` default config:

    - When ``K in {16, 32}``, seed ``flat [128, bn, K]`` (and
      ``persistent_interleaved`` 1x1 when M and N divide the tile) at the
      widest ``bn`` in ``(64, 32)`` dividing ``N`` (else 32): GB300
      ``200704x96x16`` ``conv1x1_bn`` silu drops from ``34.86 us`` to
      ``23.60 us`` (``1.12x`` vs QuACK ``26.51 us``).
    - When ``32 < K < 64`` (e.g. ``K=40``) and the K search reaches ``64``
      under the single-K-tile admission, seed ``persistent_interleaved``
      2-CTA ``[256, 64, 64]`` (when ``allow_single_k_tile`` clears the
      quarter-wave gate) alongside a ``flat [128, 64, 64]`` fallback: GB300
      ``25088x240x40`` ``conv1x1_bn`` silu drops from ``14.13 us`` to
      ``10.28 us`` (beating QuACK ``10.30 us``).
    """
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    dtype = state.matmul_input_dtype
    if (
        not state.search_enabled
        or state.kernel_has_atomics
        or state.matmul_has_leading_passthrough
        or state.grouped_worklist_smem_facts is not None
        or not state.matmul_operands_tma_provable
        or dtype not in (torch.float16, torch.bfloat16)
        or extents is None
        or fragments is None
        or any(v is None or v <= 0 for v in extents)
    ):
        return []
    assert dtype is not None
    m, n, k = cast("tuple[int, int, int]", extents)
    if k < 16 or k >= TCGEN05_WHOLE_K_TILE_MIN or (k * dtype.itemsize) % 16 != 0:
        return []
    if m < 128 or n < 32:
        return []
    seeds: list[Config] = []

    def _add_if_fits(
        bm: int,
        bn: int,
        bk: int,
        pid: str,
        *,
        cluster_m: int = 1,
        ab_stages: int = 2,
        c_stages: int = 2,
    ) -> None:
        if pid not in state.allowed_pid_types:
            return
        if not _tile_in_fragments(fragments, (bm, bn, bk)):
            return
        block_sizes = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
        if block_sizes is None:
            return
        cfg: dict[str, Any] = {
            "block_sizes": block_sizes,
            "pid_type": pid,
            "tcgen05_cta_group": "auto",
            "tcgen05_cluster_m": cluster_m,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": ab_stages,
            "tcgen05_c_stages": c_stages,
            "tcgen05_acc_stages": 2,
            "tcgen05_persistence_model": (
                "non_persistent" if pid == "flat" else "static_persistent"
            ),
            "tcgen05_strategy": "role_local_monolithic",
            "tcgen05_layout_strategy": "default",
            **dict.fromkeys(TCGEN05_LAYOUT_OVERRIDES_KEYS),
        }
        if state.aux_kernel_detected:
            cfg[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = (
                TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT
            )
        seeds.append(Config(**cfg))

    if k in (16, 32):
        bn = next((cand for cand in (64, 32) if n % cand == 0), 32)
        _add_if_fits(128, bn, k, "flat", ab_stages=2)
        if m % 128 == 0 and n % bn == 0:
            _add_if_fits(128, bn, k, "persistent_interleaved", ab_stages=8)
    elif k > 32:
        # 32 < K < 64 (16-byte TMA-aligned, e.g. K=40): pad to a single
        # 64-deep TMA K-box.
        constraints = state.cluster_m2_search_constraints
        if constraints is not None and constraints.allow_single_k_tile:
            _add_if_fits(
                256,
                64,
                TCGEN05_WHOLE_K_TILE_MIN,
                "persistent_interleaved",
                cluster_m=2,
                ab_stages=6,
                c_stages=4,
            )
        _add_if_fits(128, 64, TCGEN05_WHOLE_K_TILE_MIN, "flat", ab_stages=2)
    return seeds


def _simt_gemv_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """SIMT GEMV seeds (warp-per-column or cooperative multi-warp for M=1
    FP32 weight casts) for skinny M<=4 K-major dense or pure B-cast GEMMs."""
    if not state.search_enabled or not state.simt_gemv_admitted:
        return []
    if "flat" not in state.allowed_pid_types:
        return []
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    if extents is None or fragments is None:
        return []
    e0, e1, k = extents
    if not (isinstance(e0, int) and isinstance(e1, int) and isinstance(k, int)):
        return []
    m, n = (e1, e0) if state.swap_ab else (e0, e1)
    f0, f1, bk_frag = fragments
    bm_frag, bn_frag = (f1, f0) if state.swap_ab else (f0, f1)
    bm = simt_gemv_bm_for_m(m)
    bk = min(k, bk_frag.high)
    if not (bm_frag.low <= bm <= bm_frag.high and bk_frag.low <= bk <= bk_frag.high):
        return []
    if k % bk != 0:
        return []
    pdl_kw = {"cute_pdl": True} if surface._pdl_searched(state) else {}
    out: list[Config] = []
    for bn in (4, 8, 2):
        if not (bn_frag.low <= bn <= bn_frag.high) or n % bn != 0:
            continue
        seed_bm, seed_bn = (bn, bm) if state.swap_ab else (bm, bn)
        block_sizes = facts._matmul_seed_block_sizes(
            state, bm=seed_bm, bn=seed_bn, bk=bk
        )
        if block_sizes is None:
            continue
        out.append(
            Config.from_dict(
                {
                    "block_sizes": block_sizes,
                    "pid_type": "flat",
                    WARP_MMA_FAMILY_KEY: MATMUL_FAMILY_SIMT_GEMV,
                    **pdl_kw,
                }
            )
        )
    return out


def dense_swap_ab_one_cta_tiles(
    m: int, n: int, k: int, *, is_fp8: bool
) -> list[tuple[int, int, int]]:
    """The ``(bm, bn, bk)`` of the swapped one-CTA seeds of a GEMM with
    ``1 <= M < 64`` (``_dense_swap_ab_seed_configs``), in seed order: the
    tiles whose N and K blocks divide the extents, before the bounds of the
    kernel's block sizes and the shared-memory fit.  The first is the tile
    a plain bind's autotune-off default takes
    (``search_surface._config_swap_default_serves``)."""
    if is_fp8:
        if m <= 16:
            bm_choices: tuple[int, ...] = (16,)
        elif m <= 32:
            bm_choices = (16, 32)
        else:
            bm_choices = (32,)
        bn_bk_pairs: tuple[tuple[int, int], ...] = ((128, 128), (64, 128))
    else:
        if m <= 8:
            bm_choices = (8,)
        elif m <= 16:
            bm_choices = (8, 16)
        elif m <= 32:
            bm_choices = (16, 32)
        else:
            bm_choices = (32,)
        bn_bk_pairs = ((64, 128), (128, 64), (128, 128), (64, 64))
    return [
        (bm, bn, bk)
        for bm in bm_choices
        for bn, bk in bn_bk_pairs
        if n % bn == 0 and k % bk == 0
    ]


def dense_swap_ab_seed(
    state: CuteTcgen05Config, *, bm: int, bn: int, bk: int
) -> Config | None:
    """The swapped one-CTA tile of ``bm`` rows of A by ``bn`` columns of B, for a kernel
    that has the option (``surface.dense_swap_ab_search_enabled``), or ``None`` where the
    tile does not fit it."""
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    if extents is None or fragments is None:
        return None
    _, n, k = extents
    if (
        not (isinstance(n, int) and isinstance(k, int))
        or n % bn != 0
        or k % bk != 0
        or not all(
            fragment.low <= size <= fragment.high
            for fragment, size in zip(fragments, (bm, bn, bk), strict=True)
        )
    ):
        return None
    fit = smem.max_ab_stages_that_fit(state, bm=bn, bn=bm, bk=bk, cluster_m=1)
    block_sizes = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
    if fit <= 0 or block_sizes is None:
        return None
    return Config.from_dict(
        {
            "block_sizes": block_sizes,
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_cluster_m": 1,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": fit,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
            **({"tcgen05_split_k": 1} if surface.split_k_search_choices(state) else {}),
            TCGEN05_SWAP_AB_CONFIG_KEY: True,
        }
    )


def _dense_swap_ab_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """Swapped N,M one-CTA seeds for skinny-M (1 <= M < 64) 16-bit and FP8
    e4m3 dense GEMMs.

    Places logical N on the 64/128-row MMA A operand and logical M on the
    8..32-col (16-bit) or 16..32-col (FP8) MMA B operand, avoiding zero-filled
    64-row A TMA boxes and split-K overhead on decode M=1..32 fused epilogues.
    """
    if not surface.dense_swap_ab_search_enabled(state):
        return []
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    if extents is None or fragments is None:
        return []
    m, n, k = extents
    if not (isinstance(m, int) and isinstance(n, int) and isinstance(k, int)):
        return []
    bm_frag, bn_frag, bk_frag = fragments
    is_fp8 = state.matmul_input_dtype == torch.float8_e4m3fn
    if m == TCGEN05_ONE_CTA_MIN_BLOCK_M:
        # At M=64, 16-bit wide-N projections (N >= TCGEN05_SWAP_AB_M64_MIN_N)
        # win by 8-11% on swapped 2-CTA 128x64x{128,64} (ab=8/12) over plain
        # 1-CTA 64x208x128 (ab=3), clipping a 64-row partial last swapped M
        # tile (e.g. N=30528).
        if is_fp8 or n < TCGEN05_SWAP_AB_M64_MIN_N or n % 64 != 0:
            return []
        seeds_64: list[Config] = []
        for bk in (128, 64):
            if not (
                bm_frag.low <= 64 <= bm_frag.high
                and bn_frag.low <= 128 <= bn_frag.high
                and bk_frag.low <= bk <= bk_frag.high
                and k % bk == 0
            ):
                continue
            fit = smem.max_ab_stages_that_fit(state, bm=128, bn=64, bk=bk, cluster_m=2)
            if fit <= 0:
                continue
            block_sizes = facts._matmul_seed_block_sizes(state, bm=64, bn=128, bk=bk)
            if block_sizes is None:
                continue
            seeds_64.append(
                Config.from_dict(
                    {
                        "block_sizes": block_sizes,
                        "pid_type": "persistent_interleaved",
                        "tcgen05_persistence_model": "static_persistent",
                        "tcgen05_cluster_m": 2,
                        "tcgen05_cluster_n": 1,
                        "tcgen05_ab_stages": fit,
                        "tcgen05_acc_stages": 2,
                        "tcgen05_c_stages": 2,
                        **(
                            {"tcgen05_split_k": 1}
                            if surface.split_k_search_choices(state)
                            else {}
                        ),
                        TCGEN05_SWAP_AB_CONFIG_KEY: True,
                    }
                )
            )
        return seeds_64
    seeds = [
        dense_swap_ab_seed(state, bm=bm, bn=bn, bk=bk)
        for bm, bn, bk in dense_swap_ab_one_cta_tiles(m, n, k, is_fp8=is_fp8)
    ]
    return [seed for seed in seeds if seed is not None]


def _narrow_col_reduction_seeds(
    state: CuteTcgen05Config, m: int, n: int
) -> list[Config]:
    """Try narrower TMA stores on tall, unbatched GEMMs with a column sum.

    For BF16 8192x4608x1024 with one auxiliary matrix, a 192-wide tile
    can store six groups of 32 columns with six A/B stages. The original
    seed stores three groups of 64 and fits five stages. With exp and erf
    on the auxiliary matrix before the accumulator wait, the new seed
    ran in 98.60 us on GB300 vs 222.22 us for the original TMA seed.
    Keep both in the search. Use the interleaved four-tile L2 grouping
    only on a grid with at least eight row tiles and multiple column tiles.
    """
    pipeline = state.pipeline_smem_facts
    block_m = TCGEN05_TWO_CTA_BLOCK_M
    if m < 8 * block_m or pipeline is None or pipeline.epilogue_transcendental_ops < 2:
        return []
    found = []
    for width in ALIGNED_N_CHOICES:
        if width % 32 or n <= width or n % width:
            continue
        for values, plan in facts._dense_aligned_n_proved_plans(
            state, width, block_m=block_m
        ):
            if (
                values.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY)
                != TCGEN05_AUX_LOAD_MODE_EPI_TMA
            ):
                continue
            narrow = values | {
                TCGEN05_EPI_SUBTILE_N_CONFIG_KEY: 32,
                TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY: TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT,
                "pid_type": "persistent_interleaved",
                "l2_groupings": [4],
            }
            deep = facts._dense_aligned_n_plan(state, narrow)
            if deep is not None and deep.max_ab_stages > plan.max_ab_stages:
                narrow["tcgen05_ab_stages"] = deep.max_ab_stages
                found.append(Config.from_dict(narrow))
    return found


def _col_reduction_seed_configs(
    state: CuteTcgen05Config, *, search: bool = False
) -> list[Config]:
    """Deep-AB persistent tcgen05 seeds for kernels with column-reduction sinks.

    Column-reduction sinks lower on 128-row-per-CTA tiles with ``cluster_n=1``:
    ``cluster_m=1, bm=128`` or, for whole-pair full-tile shapes when two-CTA
    search is allowed (no explicit PDL and ``cluster_m=2`` not excluded),
    ``cluster_m=2, bm=256``. Large non-batched GEMMs prefer 2-CTA seeds first
    followed by 1-CTA seeds; batched or smaller shapes prefer 1-CTA seeds first.
    """
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    dtype = state.matmul_input_dtype
    if (
        not state.search_enabled
        or not state.has_col_reduction_sink
        or state.kernel_has_atomics
        or extents is None
        or fragments is None
        or dtype not in (torch.float16, torch.bfloat16)
        or any(value is None or value <= 0 for value in extents)
        or "persistent_interleaved" not in state.allowed_pid_types
    ):
        return []
    m, n, k = cast("tuple[int, int, int]", extents)
    bm_fragment, bn_fragment, bk_fragment = fragments
    seeds: list[Config] = []

    def _emit_col_seed(
        *,
        cluster_m: int,
        bm: int,
        bn: int,
        bk: int,
        max_ab: int,
        cluster_n: int = 1,
        clc: bool = False,
        aux_mode: str = TCGEN05_AUX_LOAD_MODE_SIMT,
        aux_placement: str | None = None,
        c_stages: int = 2,
        epi_subtile_n: int | None = None,
        l2_group: int = 1,
        l2_swizzle: int = 1,
    ) -> None:
        if k < bk or k % bk or not (bk_fragment.low <= bk <= bk_fragment.high):
            return
        if cluster_n == 2 and (
            cluster_m != 2 or state.matmul_has_leading_passthrough or n % (2 * bn) != 0
        ):
            return
        ab_stages = next(
            (
                depth
                for depth in range(max_ab, 1, -1)
                if smem.default_layout_smem_fits(
                    state,
                    bm=bm,
                    bn=bn,
                    bk=bk,
                    cluster_m=cluster_m,
                    ab_stages=depth,
                    c_stages=c_stages,
                    stage_rows=False,
                    aux_load_mode=aux_mode,
                    aux_stages=TCGEN05_AUX_STAGE_COUNT_DEFAULT,
                    epi_subtile_n=epi_subtile_n,
                )
            ),
            None,
        )
        if ab_stages is None:
            return
        block_sizes = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
        if block_sizes is None:
            return
        cand: dict[str, object] = {
            "block_sizes": block_sizes,
            "pid_type": "persistent_interleaved",
            "tcgen05_cta_group": "auto",
            "tcgen05_cluster_m": cluster_m,
            "tcgen05_cluster_n": cluster_n,
            "tcgen05_ab_stages": ab_stages,
            "tcgen05_c_stages": c_stages,
            "tcgen05_acc_stages": 2,
            "l2_groupings": [1 if (clc or cluster_n == 2) else l2_group],
            TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY: 1 if cluster_n == 2 else l2_swizzle,
            "tcgen05_persistence_model": (
                "clc_persistent" if clc else "static_persistent"
            ),
            "tcgen05_strategy": (
                "role_local_with_scheduler" if clc else "role_local_monolithic"
            ),
            "tcgen05_layout_strategy": "default",
            **dict.fromkeys(TCGEN05_LAYOUT_OVERRIDES_KEYS),
        }
        if clc:
            cand["tcgen05_warp_spec_scheduler_warps"] = 1
            if state.config_spec.indexing.length > 0:
                cand["indexing"] = [
                    "tensor_descriptor"
                ] * state.config_spec.indexing.length
        if aux_mode != TCGEN05_AUX_LOAD_MODE_SIMT:
            cand[TCGEN05_AUX_LOAD_MODE_CONFIG_KEY] = aux_mode
            if repair.epi_tma_refusal(state, cand) is not None:
                return
        if aux_placement is not None:
            cand[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = aux_placement
        if epi_subtile_n is not None:
            cand["tcgen05_epi_subtile_n"] = epi_subtile_n
            if repair.epi_subtile_refusal(state, cand) is not None:
                return
        if state.matmul_has_leading_passthrough:
            cand[TCGEN05_BATCH_RASTER_CONFIG_KEY] = TCGEN05_BATCH_RASTER_SLOWEST
        try:
            check = dict(cand)
            state.config_spec.normalize(check, _fix_invalid=False)
        except InvalidConfig:
            return
        seeds.append(Config.from_dict(cand))

    has_epi_tma_aux = (
        state.pipeline_smem_facts is not None
        and bool(state.pipeline_smem_facts.ring_aux_itemsizes)
        and surface.epi_tma_search_enabled(state)
    )
    has_l2_grouping = len(state.config_spec.l2_groupings) == 1
    output_is_f32 = (
        state.pipeline_smem_facts is not None
        and state.pipeline_smem_facts.output_dtype_bytes == 4
    )
    has_transcendentals = (
        state.pipeline_smem_facts is not None
        and state.pipeline_smem_facts.epilogue_transcendental_ops > 0
    )
    can_clc = surface._plain_clc_persistence_search_enabled(state)

    def _emit_family(cluster_m: int, bm: int, bn_order: tuple[int, ...]) -> None:
        if not (bm_fragment.low <= bm <= bm_fragment.high):
            return
        if cluster_m == 2 and m % bm != 0:
            return
        bn_candidates = [
            w
            for w in bn_order
            if bn_fragment.low <= w <= bn_fragment.high
            and (n >= w or w == 64)
            and (cluster_m == 1 or n % w == 0)
        ]
        if not bn_candidates:
            return
        if has_epi_tma_aux:
            epi_bn_order = (128, 256) if cluster_m == 2 and n <= 1024 else bn_order
            for bn in epi_bn_order:
                if bn not in bn_candidates or n % bn != 0:
                    continue
                epi_max_ab = (
                    6
                    if (cluster_m == 2 and bn <= 128)
                    else (5 if (cluster_m == 1 and bn == 128) else 8)
                )
                if has_transcendentals and cluster_m == 2 and bn == 128:
                    # Overlap aux load + transcendental epilogue math (e.g.
                    # gelu_bwd erf/exp) ahead of acc_pipeline.consumer_wait().
                    _emit_col_seed(
                        cluster_m=2,
                        bm=bm,
                        bn=128,
                        bk=64,
                        max_ab=5,
                        c_stages=4,
                        aux_mode=TCGEN05_AUX_LOAD_MODE_EPI_TMA,
                        aux_placement=TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT,
                        l2_group=8 if has_l2_grouping else 1,
                    )
                    _emit_col_seed(
                        cluster_m=2,
                        bm=bm,
                        bn=128,
                        bk=64,
                        max_ab=7,
                        c_stages=2,
                        aux_mode=TCGEN05_AUX_LOAD_MODE_SIMT,
                        aux_placement=TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT,
                        l2_group=8 if has_l2_grouping else 1,
                    )
                if cluster_m == 2:
                    _emit_col_seed(
                        cluster_m=cluster_m,
                        bm=bm,
                        bn=bn,
                        bk=64,
                        max_ab=epi_max_ab,
                        cluster_n=2,
                        aux_mode=TCGEN05_AUX_LOAD_MODE_EPI_TMA,
                    )
                    if can_clc and bn == TCGEN05_TWO_CTA_BLOCK_N:
                        _emit_col_seed(
                            cluster_m=cluster_m,
                            bm=bm,
                            bn=bn,
                            bk=64,
                            max_ab=epi_max_ab,
                            cluster_n=2,
                            aux_mode=TCGEN05_AUX_LOAD_MODE_EPI_TMA,
                            clc=True,
                        )
                        _emit_col_seed(
                            cluster_m=cluster_m,
                            bm=bm,
                            bn=bn,
                            bk=64,
                            max_ab=epi_max_ab,
                            cluster_n=1,
                            aux_mode=TCGEN05_AUX_LOAD_MODE_EPI_TMA,
                            clc=True,
                            l2_swizzle=8,
                        )
                        # Narrow 32-column epilogue subtiles halve epilogue
                        # register pressure and C+aux SMEM staging, unlocking
                        # ab_stages=5 with epi_tma + CLC on heavy column-sink
                        # epilogues (e.g. GELU backward).
                        _emit_col_seed(
                            cluster_m=cluster_m,
                            bm=bm,
                            bn=bn,
                            bk=64,
                            max_ab=epi_max_ab,
                            cluster_n=1,
                            aux_mode=TCGEN05_AUX_LOAD_MODE_EPI_TMA,
                            clc=True,
                            epi_subtile_n=32,
                            l2_swizzle=8,
                        )
                    if output_is_f32 and bn >= 128:
                        _emit_col_seed(
                            cluster_m=cluster_m,
                            bm=bm,
                            bn=bn,
                            bk=64,
                            max_ab=epi_max_ab,
                            cluster_n=2,
                            aux_mode=TCGEN05_AUX_LOAD_MODE_EPI_TMA,
                            epi_subtile_n=32,
                        )
                _emit_col_seed(
                    cluster_m=cluster_m,
                    bm=bm,
                    bn=bn,
                    bk=64,
                    max_ab=epi_max_ab,
                    aux_mode=TCGEN05_AUX_LOAD_MODE_EPI_TMA,
                    l2_group=4 if has_l2_grouping and cluster_m == 2 else 1,
                )
                if output_is_f32 and bn >= 128:
                    _emit_col_seed(
                        cluster_m=cluster_m,
                        bm=bm,
                        bn=bn,
                        bk=64,
                        max_ab=epi_max_ab,
                        aux_mode=TCGEN05_AUX_LOAD_MODE_EPI_TMA,
                        epi_subtile_n=32,
                    )
        bn = next((w for w in bn_candidates if n % w == 0), bn_candidates[0])
        if cluster_m == 2 and n % bn == 0:
            if can_clc:
                _emit_col_seed(
                    cluster_m=2, bm=bm, bn=bn, bk=64, max_ab=8, cluster_n=2, clc=True
                )
                _emit_col_seed(
                    cluster_m=2,
                    bm=bm,
                    bn=bn,
                    bk=64,
                    max_ab=8,
                    cluster_n=1,
                    clc=True,
                    l2_swizzle=8,
                )
                if 128 in bn_candidates and bn != 128 and n % 128 == 0:
                    _emit_col_seed(
                        cluster_m=2,
                        bm=bm,
                        bn=128,
                        bk=64,
                        max_ab=8,
                        cluster_n=1,
                        clc=True,
                        l2_swizzle=8,
                    )
            _emit_col_seed(cluster_m=2, bm=bm, bn=bn, bk=64, max_ab=8, cluster_n=2)
            _emit_col_seed(
                cluster_m=2,
                bm=bm,
                bn=bn,
                bk=64,
                max_ab=8,
                l2_group=4 if has_l2_grouping else 1,
            )
        for bk, max_ab in ((64, 8), (128, 4)):
            _emit_col_seed(cluster_m=cluster_m, bm=bm, bn=bn, bk=bk, max_ab=max_ab)

    allow_two_cta = (
        not state.config_spec.has_explicit_pdl
        and (
            state.cluster_m_search_choices is None
            or 2 in state.cluster_m_search_choices
        )
        and m >= TCGEN05_TWO_CTA_BLOCK_M
    )
    prefer_two_cta = (
        allow_two_cta and not state.matmul_has_leading_passthrough and n >= 256
    )
    if prefer_two_cta:
        _emit_family(2, TCGEN05_TWO_CTA_BLOCK_M, (256, 128))
        if state.dense_gemm_facts is not None:
            aligned = dense_aligned_n_search_seed_configs(state)
            if search and state.dense_gemm_facts.batch is None:
                aligned.extend(_narrow_col_reduction_seeds(state, m, n))
            for aligned_seed in aligned:
                try:
                    state.config_spec.normalize(
                        dict(aligned_seed.config), _fix_invalid=False
                    )
                except InvalidConfig:
                    continue
                if not any(s.config == aligned_seed.config for s in seeds):
                    seeds.append(aligned_seed)
        _emit_family(1, TCGEN05_ONE_CTA_MAX_BLOCK_M, (128, 64))
    else:
        _emit_family(1, TCGEN05_ONE_CTA_MAX_BLOCK_M, (128, 64))
        if allow_two_cta and n >= 128:
            _emit_family(2, TCGEN05_TWO_CTA_BLOCK_M, (256, 128))
    return seeds


def _batched_epi_tma_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """``epi_tma`` persistent seeds for batched rank-3 exact-shape aux kernels
    (including boolean masks staged as ``cutlass.Uint8`` and pinned-N kernels
    such as ``bmm_softmax_bwd``)."""
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    dtype = state.matmul_input_dtype
    pf = state.pipeline_smem_facts
    if (
        not state.search_enabled
        or not state.matmul_has_leading_passthrough
        or state.kernel_has_atomics
        or pf is None
        or not pf.ring_aux_itemsizes
        or not surface.epi_tma_search_enabled(state)
        or extents is None
        or fragments is None
        or dtype not in (torch.float16, torch.bfloat16)
        or any(value is None or value <= 0 for value in extents)
        or "persistent_interleaved" not in state.allowed_pid_types
    ):
        return []
    m, n, k = cast("tuple[int, int, int]", extents)
    bm_fragment, bn_fragment, bk_fragment = fragments
    seeds: list[Config] = []
    allow_two_cta = (
        not state.config_spec.has_explicit_pdl
        and (
            state.cluster_m_search_choices is None
            or 2 in state.cluster_m_search_choices
        )
        and m >= TCGEN05_TWO_CTA_BLOCK_M
        and m % TCGEN05_TWO_CTA_BLOCK_M == 0
    )
    families: list[tuple[int, int]] = []
    if allow_two_cta:
        families.append((2, TCGEN05_TWO_CTA_BLOCK_M))
    if m % TCGEN05_ONE_CTA_MAX_BLOCK_M == 0:
        families.append((1, TCGEN05_ONE_CTA_MAX_BLOCK_M))
    subtile_choices: tuple[tuple[int | None, int], ...] = (
        ((32, 4), (32, 2), (64, 2), (None, 2))
        if pf.output_dtype_bytes == 4
        else ((None, 2),)
    )
    for cluster_m, bm in families:
        if not (bm_fragment.low <= bm <= bm_fragment.high):
            continue
        for bn in (256, 128):
            if not (bn_fragment.low <= bn <= bn_fragment.high) or n % bn != 0:
                continue
            for bk in (64, 32):
                if k < bk or k % bk or not (bk_fragment.low <= bk <= bk_fragment.high):
                    continue
                for epi_subtile_n, aux_stages in subtile_choices:
                    if epi_subtile_n is not None and bn % epi_subtile_n != 0:
                        continue
                    ab_stages = next(
                        (
                            depth
                            for depth in range(6, 1, -1)
                            if smem.default_layout_smem_fits(
                                state,
                                bm=bm,
                                bn=bn,
                                bk=bk,
                                cluster_m=cluster_m,
                                ab_stages=depth,
                                c_stages=2,
                                stage_rows=False,
                                aux_load_mode=TCGEN05_AUX_LOAD_MODE_EPI_TMA,
                                aux_stages=aux_stages,
                                epi_subtile_n=epi_subtile_n,
                            )
                        ),
                        None,
                    )
                    if ab_stages is None:
                        continue
                    block_sizes = facts._matmul_seed_block_sizes(
                        state, bm=bm, bn=bn, bk=bk
                    )
                    if block_sizes is None:
                        continue
                    cand: dict[str, object] = {
                        "block_sizes": block_sizes,
                        "pid_type": "persistent_interleaved",
                        "tcgen05_cta_group": "auto",
                        "tcgen05_cluster_m": cluster_m,
                        "tcgen05_cluster_n": 1,
                        "tcgen05_ab_stages": ab_stages,
                        "tcgen05_c_stages": 2,
                        "tcgen05_acc_stages": 2,
                        TCGEN05_AUX_LOAD_MODE_CONFIG_KEY: TCGEN05_AUX_LOAD_MODE_EPI_TMA,
                        "tcgen05_aux_stages": aux_stages,
                        TCGEN05_BATCH_RASTER_CONFIG_KEY: TCGEN05_BATCH_RASTER_SLOWEST,
                        "l2_groupings": [1],
                        TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY: 1,
                        "tcgen05_persistence_model": "static_persistent",
                        "tcgen05_strategy": "role_local_monolithic",
                        "tcgen05_layout_strategy": "default",
                        **dict.fromkeys(TCGEN05_LAYOUT_OVERRIDES_KEYS),
                    }
                    if epi_subtile_n is not None:
                        cand["tcgen05_epi_subtile_n"] = epi_subtile_n
                        if repair.epi_subtile_refusal(state, cand) is not None:
                            continue
                    if repair.epi_tma_refusal(state, cand) is not None:
                        continue
                    seeds.append(Config.from_dict(cand))
                break
    return seeds


def swapped_decode_prologue_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """Persistent one-CTA (and split-K when unbatched) seeds for swapped
    operand-A / operand-B prologues (``swap_ab`` over original ``1 <= M <= 32``,
    original ``M in (64, 128)`` for wide B-side widening prologues, or
    single-batch skinny-M inplace prologues), ordered by SM occupancy."""
    extents = state.matmul_compile_time_static_extents
    bounds = facts._matmul_search_bounds(state)
    if (
        not state.search_enabled
        or not state.prologue_active
        or not state.swap_ab
        or state.matmul_block_ids is None
        or bounds is None
        or extents is None
        or any(not isinstance(v, int) or v <= 0 for v in extents)
    ):
        return []
    pref_pid = facts._preferred_persistent_pid_type(state)
    if pref_pid is None:
        return []
    m, n, k = cast("tuple[int, int, int]", extents)
    (m_lo, m_hi), (n_lo, n_hi), (k_lo, k_hi) = bounds
    min_bn = state.prologue_min_bn
    bn_choices: list[int] = []
    if n <= 16:
        prefer_bn16 = n > 8 or state.prologue_is_packed_int4
        for cand_bn in (16, 8) if prefer_bn16 else (8, 16):
            if (
                cand_bn >= min_bn
                and n_lo <= cand_bn <= n_hi
                and (n % cand_bn == 0 or n < cand_bn)
            ):
                bn_choices.append(cand_bn)
    elif (
        n <= TCGEN05_PROLOGUE_SWAP_AB_MAX_M
        and max(TCGEN05_PROLOGUE_SWAP_AB_MAX_M, min_bn) <= n_hi
        and n_lo <= TCGEN05_PROLOGUE_SWAP_AB_MAX_M
    ):
        bn_choices.append(TCGEN05_PROLOGUE_SWAP_AB_MAX_M)
    elif n in (64, 128) and n >= min_bn and n_lo <= n <= n_hi:
        bn_choices.append(n)
    if not bn_choices:
        return []
    bk_choices = [
        cand_bk for cand_bk in (64, 128) if k_lo <= cand_bk <= k_hi and k % cand_bk == 0
    ]
    if not bk_choices:
        return []
    bm_choices = [
        cand_bm for cand_bm in (128, 64) if m_lo <= cand_bm <= m_hi and m % cand_bm == 0
    ]
    if not bm_choices:
        return []
    base = dict(state.config_spec.default_config().config)
    base_blocks = list(cast("list[int]", base.get("block_sizes", [])))
    axes = state.matmul_block_ids
    m_idx = facts._config_block_index(state, axes[0])
    n_idx = facts._config_block_index(state, axes[1])
    k_idx = facts._config_block_index(state, axes[2])
    sm_count = max(1, state.device_sm_count)
    bn = bn_choices[0]
    bm = bm_choices[0]
    base_tiles = max(1, (m // bm) * max(1, -(-n // bn)))

    tmem_a_eligible = surface.tmem_a_state_eligible(state)
    k8_tmem_eligible = (
        tmem_a_eligible
        and state.prologue_raw_mode == "compact_tma"
        and not state.prologue_is_mn_major
        and state.prologue_raw_itemsize == 1
        and not state.prologue_is_packed_int4
    )
    i4_tmem_eligible = tmem_a_eligible and state.is_i4_tmem_compact
    rasters: tuple[str | None, ...] = (
        ("batch_fastest", "batch_slowest") if state.prologue_is_batched else (None,)
    )

    mn8_tmem_eligible = (
        tmem_a_eligible
        and state.prologue_raw_mode == "compact_tma"
        and state.prologue_is_mn_major
        and state.prologue_raw_itemsize == 1
        and not state.prologue_is_packed_int4
        and not state.prologue_has_k_vecs
        and state.matmul_input_dtype is torch.bfloat16
    )
    out: list[Config] = []
    seen: set[str] = set()
    for cand_bk in bk_choices:
        k_tiles = k // cand_bk
        if state.prologue_is_batched:
            valid_splits = [1]
            over_sp: int | None = None
        else:
            valid_splits = [sp for sp in (1, 2, 4, 8) if sp <= k_tiles]
            valid_splits.sort(key=lambda sp: abs(base_tiles * sp - sm_count))
            valid_splits = valid_splits[:2]
            over_sp = None
            if (tmem_a_eligible or mn8_tmem_eligible) and bn <= 64:
                over_sp = next(
                    (
                        sp
                        for sp in (4, 8)
                        if sp <= k_tiles
                        and sp not in valid_splits
                        and sm_count < base_tiles * sp <= 2 * sm_count
                    ),
                    None,
                )
                if over_sp is not None:
                    valid_splits.append(over_sp)
        for sp in valid_splits:
            is_over_sp = sp == over_sp
            for cand_bm in bm_choices:
                if is_over_sp and cand_bm != 128:
                    continue
                cluster_opts = (
                    (True,) if is_over_sp else ((True, False) if sp > 1 else (False,))
                )
                for sk_cluster in cluster_opts:
                    cand_mn8_tmem = (
                        mn8_tmem_eligible and cand_bm == 128 and (sk_cluster or sp == 1)
                    )
                    cand_k_tmem = (
                        tmem_a_eligible
                        and (
                            cand_bk == 64
                            or (
                                cand_bk == 128
                                and (k8_tmem_eligible or i4_tmem_eligible)
                            )
                        )
                        and cand_bm == 128
                        and (sk_cluster or sp == 1)
                    )
                    a_sources: tuple[str, ...] = (
                        (TCGEN05_A_SOURCE_TMEM,)
                        if is_over_sp and (cand_mn8_tmem or cand_k_tmem)
                        else (
                            (TCGEN05_A_SOURCE_TMEM, TCGEN05_A_SOURCE_SMEM)
                            if (cand_mn8_tmem or cand_k_tmem)
                            else (() if is_over_sp else (TCGEN05_A_SOURCE_SMEM,))
                        )
                    )
                    for a_src in a_sources:
                        is_tmem = a_src == TCGEN05_A_SOURCE_TMEM
                        ab = smem.max_ab_stages_that_fit(
                            state,
                            bm=cand_bm,
                            bn=bn,
                            bk=cand_bk,
                            cluster_m=1,
                            a_source_tmem=is_tmem,
                            split_k_cluster_splits=(sp if sk_cluster else 1),
                        )
                        if ab < 2:
                            continue
                        # Multi-wave swapped decode (more N-tiles than SMs, e.g.
                        # N=28672 -> 224 tiles on 152 SMs): seed 2 CTAs/SM
                        # TMEM-A (256 TMEM cols, 4 xform warps, half-SMEM ring)
                        # first so 1-wave occupancy eliminates the second wave.
                        if (
                            is_tmem
                            and sp == 1
                            and not sk_cluster
                            and cand_bm == 128
                            and base_tiles > sm_count
                            and state.matmul_input_dtype is not None
                            and state.matmul_input_dtype.itemsize == 2
                        ):
                            for bn_2cta in bn_choices:
                                if bn_2cta > TCGEN05_TMEM_A_TWO_CTA_ACC_COLS:
                                    continue
                                ab_half = smem.max_ab_stages_that_fit(
                                    state,
                                    bm=cand_bm,
                                    bn=bn_2cta,
                                    bk=cand_bk,
                                    cluster_m=1,
                                    a_source_tmem=True,
                                    ctas_per_sm=2,
                                )
                                if ab_half < 2:
                                    continue
                                ab_2cta = min(ab_half, 5)
                                for raster in rasters:
                                    cfg2 = dict(base)
                                    blocks2 = list(base_blocks)
                                    if m_idx is not None:
                                        blocks2[m_idx] = cand_bm
                                    if n_idx is not None:
                                        blocks2[n_idx] = bn_2cta
                                    if k_idx is not None:
                                        blocks2[k_idx] = cand_bk
                                    cfg2["block_sizes"] = blocks2
                                    cfg2["pid_type"] = pref_pid
                                    cfg2["tcgen05_strategy"] = "role_local_monolithic"
                                    cfg2["tcgen05_persistence_model"] = (
                                        "static_persistent"
                                    )
                                    cfg2["tcgen05_warp_spec_scheduler_warps"] = 0
                                    cfg2["tcgen05_flat_role_coordinates"] = False
                                    cfg2["tcgen05_cluster_m"] = 1
                                    cfg2["tcgen05_cluster_n"] = 1
                                    cfg2["tcgen05_cta_group"] = "auto"
                                    cfg2["tcgen05_ab_stages"] = ab_2cta
                                    cfg2["tcgen05_acc_stages"] = (
                                        1
                                        if (
                                            (
                                                mn8_tmem_eligible
                                                or k8_tmem_eligible
                                                or i4_tmem_eligible
                                            )
                                            and (
                                                base_tiles <= 2 * sm_count
                                                or 2 * bn_2cta
                                                > TCGEN05_TMEM_A_TWO_CTA_ACC_COLS
                                            )
                                        )
                                        else 2
                                    )
                                    cfg2["tcgen05_c_stages"] = 2
                                    cfg2["cute_min_blocks_per_mp"] = 2
                                    if raster is not None:
                                        cfg2["tcgen05_batch_raster"] = raster
                                    cfg2[TCGEN05_SPLIT_K_CONFIG_KEY] = 1
                                    cfg2[TCGEN05_SPLIT_K_CLUSTER_CONFIG_KEY] = False
                                    cfg2[TCGEN05_PROLOGUE_XFORM_WARPS_CONFIG_KEY] = 4
                                    cfg2[TCGEN05_A_SOURCE_CONFIG_KEY] = (
                                        TCGEN05_A_SOURCE_TMEM
                                    )
                                    try:
                                        state.config_spec.normalize(cfg2)
                                        if (
                                            cfg2.get("pid_type") == "flat"
                                            or cfg2.get(TCGEN05_A_SOURCE_CONFIG_KEY)
                                            != TCGEN05_A_SOURCE_TMEM
                                            or cfg2.get("cute_min_blocks_per_mp") != 2
                                        ):
                                            continue
                                        norm2 = Config.from_dict(cfg2)
                                    except InvalidConfig:
                                        continue
                                    key2 = repr(norm2)
                                    if key2 not in seen:
                                        seen.add(key2)
                                        out.append(norm2)
                        # When split-K oversubscribes the GPU (> 1 CTA/SM) and
                        # TMEM-A fits in 256 columns (two resident CTAs/SM),
                        # prioritize shallow ab_stages (3, 2) that stay within
                        # half the SMEM budget so two CTAs co-schedule per SM
                        # in one wave instead of spilling into two waves.
                        ab_opts: list[int] = [ab]
                        if (
                            is_tmem
                            and sp > 1
                            and base_tiles * sp > sm_count
                            and bn <= 64
                            and cand_bk == 64
                        ):
                            shallow = [ab_occ for ab_occ in (3, 2) if 2 <= ab_occ < ab]
                            ab_opts = [*shallow, ab] if is_over_sp else [ab, *shallow]
                        xw_opts = (
                            (8, 4)
                            if (is_tmem and i4_tmem_eligible)
                            else (
                                (4, 8)
                                if (is_tmem and cand_mn8_tmem)
                                else ((4,) if is_tmem else (8, 4))
                            )
                        )
                        for ab_cand in ab_opts:
                            for xw in xw_opts:
                                for raster in rasters:
                                    cfg = dict(base)
                                    blocks = list(base_blocks)
                                    if m_idx is not None:
                                        blocks[m_idx] = cand_bm
                                    if n_idx is not None:
                                        blocks[n_idx] = bn
                                    if k_idx is not None:
                                        blocks[k_idx] = cand_bk
                                    cfg["block_sizes"] = blocks
                                    cfg["pid_type"] = pref_pid
                                    cfg["tcgen05_strategy"] = "role_local_monolithic"
                                    cfg["tcgen05_persistence_model"] = (
                                        "static_persistent"
                                    )
                                    cfg["tcgen05_warp_spec_scheduler_warps"] = 0
                                    cfg["tcgen05_flat_role_coordinates"] = False
                                    cfg["tcgen05_cluster_m"] = 1
                                    cfg["tcgen05_cluster_n"] = 1
                                    cfg["tcgen05_cta_group"] = "auto"
                                    cfg["tcgen05_ab_stages"] = ab_cand
                                    cfg["tcgen05_acc_stages"] = 2
                                    cfg["tcgen05_c_stages"] = 2
                                    if "cute_min_blocks_per_mp" in cfg:
                                        cfg["cute_min_blocks_per_mp"] = 0
                                    if raster is not None:
                                        cfg["tcgen05_batch_raster"] = raster
                                    cfg[TCGEN05_SPLIT_K_CONFIG_KEY] = sp
                                    cfg[TCGEN05_SPLIT_K_CLUSTER_CONFIG_KEY] = sk_cluster
                                    cfg[TCGEN05_PROLOGUE_XFORM_WARPS_CONFIG_KEY] = xw
                                    if TCGEN05_A_SOURCE_CONFIG_KEY in cfg or is_tmem:
                                        cfg[TCGEN05_A_SOURCE_CONFIG_KEY] = a_src
                                    try:
                                        state.config_spec.normalize(cfg)
                                        if cfg.get("pid_type") == "flat":
                                            continue
                                        if (
                                            is_tmem
                                            and cfg.get(TCGEN05_A_SOURCE_CONFIG_KEY)
                                            != TCGEN05_A_SOURCE_TMEM
                                        ):
                                            continue
                                        norm = Config.from_dict(cfg)
                                    except InvalidConfig:
                                        continue
                                    key = repr(norm)
                                    if key not in seen:
                                        seen.add(key)
                                        out.append(norm)
    return out


def prologue_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """Compiler seeds for unified operand-A / operand-B tcgen05 prologues."""
    if state.swap_ab:
        decode_seeds = swapped_decode_prologue_seed_configs(state)
        if decode_seeds:
            return decode_seeds
    bounds = facts._matmul_search_bounds(state)
    if bounds is None or state.matmul_block_ids is None:
        return []
    (m_lo, m_hi), (n_lo, n_hi), (k_lo, k_hi) = bounds
    base = dict(state.config_spec.default_config().config)
    # A flat reference can copy A. These seeds read A through the
    # prologue, so keep that copy on the separate precopied GEMM seed.
    if TCGEN05_PROLOGUE_PRECOPY_CONFIG_KEY in base:
        base[TCGEN05_PROLOGUE_PRECOPY_CONFIG_KEY] = False
    base_blocks = list(cast("list[int]", base.get("block_sizes", [])))
    axes = state.matmul_block_ids
    m_idx = facts._config_block_index(state, axes[0])
    n_idx = facts._config_block_index(state, axes[1])
    k_idx = facts._config_block_index(state, axes[2])
    bk = min(max(64, k_lo), k_hi)
    out: list[Config] = []
    seen: set[str] = set()
    candidates: list[tuple[int, int, int, int, str, int]] = []
    if (
        state.prologue_side == "A"
        and state.prologue_raw_mode != "row_gather"
        and n_hi >= 512
        and not state.prologue_is_batched
        and not state.a_side_k_reduction
    ):
        # Prefer N-paired wide_n=2 (block_n=512) and coop_n=2 (2x2 cluster when
        # eligible) so A-transform work is halved.
        ext = state.matmul_compile_time_static_extents
        whole_k = (
            state.prologue_raw_mode == "tma_shifted"
            or ext is None
            or (isinstance(ext[2], int) and ext[2] % 64 == 0)
        )
        if (
            whole_k
            and ext is not None
            and isinstance(ext[1], int)
            and ext[1] % 512 != 0
        ):
            candidates.extend(
                (
                    (256, 512, 2, 1, "persistent_blocked", 8),
                    (256, 512, 2, 1, "persistent_blocked", 4),
                )
            )
        else:
            if (
                state.prologue_can_coop_n2
                and whole_k
                and ext is not None
                and isinstance(ext[1], int)
                and ext[1] >= 1024
                and ext[1] % 1024 == 0
            ):
                candidates.extend(
                    (
                        (256, 512, 2, 2, "persistent_blocked", 4),
                        (256, 512, 2, 2, "persistent_blocked", 8),
                    )
                )
            if state.prologue_can_coop_n2:
                candidates.append((256, 256, 2, 2, "persistent_blocked", 8))
            if whole_k:
                candidates.extend(
                    (
                        (256, 512, 2, 1, "persistent_blocked", 8),
                        (256, 512, 2, 1, "persistent_blocked", 4),
                    )
                )
    candidates.extend(
        (
            (256, 256, 2, 1, "persistent_blocked", 4),
            (256, 256, 2, 1, "persistent_blocked", 8),
            (256, 256, 2, 2, "persistent_blocked", 8),
            (256, 128, 2, 1, "persistent_blocked", 4),
            (256, 128, 2, 1, "persistent_blocked", 8),
            (128, 256, 1, 1, "persistent_blocked", 4),
            (128, 256, 1, 1, "persistent_blocked", 8),
            (128, 128, 1, 1, "persistent_blocked", 4),
            (128, 128, 1, 1, "persistent_blocked", 8),
            (64, 128, 1, 1, "persistent_blocked", 4),
        )
    )
    if state.a_side_k_reduction:
        candidates.append((256, 256, 2, 2, "persistent_interleaved", 4))
    # Paired-K prologues merge two half_k halves into one hardware bk = 2 * bk
    # tile; all other prologues keep their existing raw bk stage pricing.
    eff_bk = 2 * bk if state.prologue_paired_k else bk
    rasters: tuple[str | None, ...] = (
        ("batch_fastest", "batch_slowest") if state.prologue_is_batched else (None,)
    )
    for bm_req, bn_req, cm, cn, pid, xw in candidates:
        if (
            state.a_side_k_reduction
            and xw > 4
            and not state.a_side_k_reduction_with_prologue
        ):
            continue
        if state.prologue_raw_mode in ("row_gather", "tma_shifted"):
            xw = 4
            if cn > 1 and state.prologue_side_2d_modes:
                continue
        if state.prologue_side == "AB" and cn > 1:
            continue
        if state.prologue_paired_k and cn > 1:
            continue
        bm = min(max(bm_req, m_lo), m_hi)
        bn = min(max(bn_req, n_lo), n_hi)
        if state.a_side_k_reduction and bm < 128:
            continue
        if cm == 2 and bm < 256:
            cm, cn = 1, 1
        ab = smem.max_ab_stages_that_fit(
            state, bm=bm, bn=bn, bk=eff_bk, cluster_m=cm, cluster_n=cn
        )
        if ab < 2:
            continue
        swz_list = (
            (8, 1)
            if (
                state.prologue_raw_mode == "tma_shifted"
                and cm == 2
                and cn == 1
                and bn in (256, 512)
            )
            else (None,)
        )
        for raster in rasters:
            cfg = dict(base)
            blocks = list(base_blocks)
            if m_idx is not None:
                blocks[m_idx] = bm
            if n_idx is not None:
                blocks[n_idx] = bn
            if k_idx is not None:
                blocks[k_idx] = bk
            cfg["block_sizes"] = blocks
            cfg["pid_type"] = pid
            cfg["tcgen05_strategy"] = "role_local_monolithic"
            cfg["tcgen05_persistence_model"] = "static_persistent"
            cfg["tcgen05_warp_spec_scheduler_warps"] = 0
            cfg["tcgen05_flat_role_coordinates"] = False
            cfg["tcgen05_cluster_m"] = cm
            cfg["tcgen05_cluster_n"] = cn
            cfg["tcgen05_cta_group"] = "auto"
            cfg["tcgen05_ab_stages"] = ab
            cfg["tcgen05_c_stages"] = 2
            if TCGEN05_A_SOURCE_CONFIG_KEY in cfg:
                cfg[TCGEN05_A_SOURCE_CONFIG_KEY] = TCGEN05_A_SOURCE_SMEM
            if raster is not None:
                cfg["tcgen05_batch_raster"] = raster
            if bn == 512:
                cfg["tcgen05_acc_stages"] = 2
            ext_sm = state.matmul_compile_time_static_extents
            if (
                state.a_side_k_reduction
                and state.aux_loads_on_every_store
                and ext_sm is not None
                and isinstance(ext_sm[0], int)
                and ext_sm[0] % bm == 0
            ):
                cfg["tcgen05_aux_load_placement"] = "pre_acc_wait"
            cfg[TCGEN05_PROLOGUE_XFORM_WARPS_CONFIG_KEY] = xw
            for swz in swz_list:
                cand = dict(cfg)
                if swz is not None:
                    cand["tcgen05_l2_swizzle_size"] = swz
                try:
                    state.config_spec.normalize(cand)
                    if cand.get("pid_type") == "flat":
                        continue
                    norm = Config.from_dict(cand)
                except InvalidConfig:
                    continue
                key = repr(norm)
                if key not in seen:
                    seen.add(key)
                    out.append(norm)
            is_tall_m = (
                bool(state.config_spec.l2_groupings)
                and ext_sm is not None
                and isinstance(ext_sm[0], int)
                and isinstance(ext_sm[1], int)
                and ext_sm[0] > ext_sm[1]
            )
            if state.a_side_k_reduction and cm == 2 and cn == 2 and bn == 256:
                clc_base: dict[str, Any] = {
                    **cfg,
                    "pid_type": "persistent_interleaved",
                    "tcgen05_persistence_model": "clc_persistent",
                    "tcgen05_strategy": "role_local_with_scheduler",
                    "tcgen05_warp_spec_scheduler_warps": 1,
                    TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY: True,
                }
                cn2_extras: list[dict[str, Any]] = [
                    clc_base,
                    {**clc_base, TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY: False},
                ]
                if bool(state.config_spec.l2_groupings):
                    for l2g in (4, 8, 16):
                        cn2_extras.append(
                            {
                                **clc_base,
                                "l2_groupings": [l2g]
                                * len(state.config_spec.l2_groupings),
                            }
                        )
                    if surface.side_k_stats_cache_search_enabled(state):
                        # Seed row-stats caching with M-strip l2_groupings
                        # where N=0 finishes in Wave 0 (high cache hit rate).
                        for l2g in (8, 16):
                            cn2_extras.append(
                                {
                                    **clc_base,
                                    "l2_groupings": [l2g]
                                    * len(state.config_spec.l2_groupings),
                                    TCGEN05_A_SIDE_K_STATS_CACHE_CONFIG_KEY: True,
                                }
                            )
                if (
                    xw == 4
                    and not state.prologue_paired_k
                    and bk == 64
                    and k_idx is not None
                    and k_hi >= 128
                    and (
                        ext_sm is None
                        or not isinstance(ext_sm[2], int)
                        or ext_sm[2] % 128 == 0
                    )
                ):
                    ab128 = smem.max_ab_stages_that_fit(
                        state, bm=bm, bn=bn, bk=128, cluster_m=cm, cluster_n=cn
                    )
                    if ab128 >= 2:
                        bs128 = list(blocks)
                        bs128[k_idx] = 128
                        base128 = {
                            **clc_base,
                            "block_sizes": bs128,
                            "tcgen05_ab_stages": ab128,
                        }
                        cn2_extras.append(base128)
                        if bool(state.config_spec.l2_groupings):
                            for l2g in (4, 8):
                                cn2_extras.append(
                                    {
                                        **base128,
                                        "l2_groupings": [l2g]
                                        * len(state.config_spec.l2_groupings),
                                    }
                                )
                for extra in cn2_extras:
                    cand = dict(extra)
                    try:
                        state.config_spec.normalize(cand)
                        if cand.get("pid_type") == "flat":
                            continue
                        norm = Config.from_dict(cand)
                    except InvalidConfig:
                        continue
                    key = repr(norm)
                    if key not in seen:
                        seen.add(key)
                        out.append(norm)
            if state.a_side_k_reduction and cm == 2 and cn == 1 and bn == 256:
                side_k_extras: list[dict[str, Any]] = []
                if is_tall_m:
                    for l2g in (2, 16):
                        side_k_extras.append(
                            {
                                **cfg,
                                "pid_type": "persistent_interleaved",
                                "l2_groupings": [l2g]
                                * len(state.config_spec.l2_groupings),
                            }
                        )
                if bool(
                    state.config_spec.l2_groupings
                ) and surface.side_k_stats_cache_search_enabled(state):
                    side_k_extras.append(
                        {
                            **cfg,
                            "pid_type": "persistent_interleaved",
                            "l2_groupings": [16] * len(state.config_spec.l2_groupings),
                            TCGEN05_A_SIDE_K_STATS_CACHE_CONFIG_KEY: True,
                        }
                    )
                if (
                    xw == 4
                    and not state.prologue_paired_k
                    and bk == 64
                    and k_idx is not None
                    and k_hi >= 128
                    and (
                        ext_sm is None
                        or not isinstance(ext_sm[2], int)
                        or ext_sm[2] % 128 == 0
                    )
                ):
                    ab128 = smem.max_ab_stages_that_fit(
                        state, bm=bm, bn=bn, bk=128, cluster_m=cm, cluster_n=cn
                    )
                    if ab128 >= 2:
                        blocks128 = list(blocks)
                        blocks128[k_idx] = 128
                        bk128_base: dict[str, Any] = {
                            **cfg,
                            "block_sizes": blocks128,
                            "pid_type": "persistent_interleaved",
                            "tcgen05_ab_stages": ab128,
                        }
                        if is_tall_m:
                            bk128_base["l2_groupings"] = [16] * len(
                                state.config_spec.l2_groupings
                            )
                        side_k_extras.append(bk128_base)
                for extra_cand in side_k_extras:
                    try:
                        state.config_spec.normalize(extra_cand)
                        if extra_cand.get("pid_type") != "flat":
                            extra_norm = Config.from_dict(extra_cand)
                            extra_key = repr(extra_norm)
                            if extra_key not in seen:
                                seen.add(extra_key)
                                out.append(extra_norm)
                    except InvalidConfig:
                        pass
            # For 2-CTA bk=64 tma_shifted prologues (pad_k_mm / misaligned
            # slice_mm), also seed the (128, 32) explicit epilogue subtile
            # (unlocks ab_stages=6 beside 2 C stages) and its CLC-persistent
            # twin across L2 groupings [2, 4].
            if (
                state.prologue_raw_mode == "tma_shifted"
                and cm == 2
                and cn == 1
                and bm == TCGEN05_TWO_CTA_BLOCK_M
                and bn == TCGEN05_TWO_CTA_BLOCK_N
                and eff_bk == 64
            ):
                tma_shifted_extras: list[dict[str, Any]] = []
                ext_ts = state.matmul_compile_time_static_extents
                k_tiles_ts = (
                    -(-ext_ts[2] // eff_bk)
                    if ext_ts is not None
                    and isinstance(ext_ts[2], int)
                    and ext_ts[2] > 0
                    else 6
                )
                ab_epi32 = min(max(ab, 6), max(2, k_tiles_ts))
                epi32_overrides: dict[str, Any] = {
                    "tcgen05_layout_strategy": "explicit_epi_tile",
                    "tcgen05_layout_overrides_epi_tile_m": 128,
                    "tcgen05_layout_overrides_epi_tile_n": 32,
                    "tcgen05_layout_overrides_d_store_box_n": 32,
                    "tcgen05_ab_stages": ab_epi32,
                    "tcgen05_c_stages": 2,
                    "tcgen05_acc_stages": 2,
                }
                clc_overrides: dict[str, Any] = {
                    TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: (
                        Tcgen05PersistenceModel.CLC_PERSISTENT.value
                    ),
                    TCGEN05_STRATEGY_CONFIG_KEY: (
                        Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
                    ),
                    TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY: 1,
                }
                # Seed CLC/static explicit (128, 32) epilogue subtiles at ab=6
                # with L2 swizzle=8 first (l2_groupings=[1]), followed by
                # L2-grouped swz=1 variants.
                tma_shifted_extras.extend(
                    (
                        {
                            **cfg,
                            **epi32_overrides,
                            **clc_overrides,
                            "pid_type": "persistent_interleaved",
                            "l2_groupings": [1],
                            "tcgen05_l2_swizzle_size": 8,
                        },
                        {
                            **cfg,
                            **epi32_overrides,
                            "pid_type": "persistent_interleaved",
                            "l2_groupings": [1],
                            "tcgen05_l2_swizzle_size": 8,
                        },
                        {
                            **cfg,
                            **clc_overrides,
                            "pid_type": "persistent_interleaved",
                            "tcgen05_ab_stages": min(ab, 5),
                            "tcgen05_c_stages": 4,
                            "tcgen05_acc_stages": 1,
                            "l2_groupings": [1],
                            "tcgen05_l2_swizzle_size": 8,
                        },
                    )
                )
                for l2_g in (2, 4):
                    tma_shifted_extras.extend(
                        (
                            {
                                **cfg,
                                **epi32_overrides,
                                "pid_type": "persistent_interleaved",
                                "l2_groupings": [l2_g],
                                "tcgen05_l2_swizzle_size": 1,
                            },
                            {
                                **cfg,
                                **epi32_overrides,
                                **clc_overrides,
                                "pid_type": "persistent_interleaved",
                                "l2_groupings": [l2_g],
                                "tcgen05_l2_swizzle_size": 1,
                            },
                            {
                                **cfg,
                                **clc_overrides,
                                "pid_type": "persistent_interleaved",
                                "tcgen05_ab_stages": min(ab, 5),
                                "tcgen05_c_stages": 4,
                                "tcgen05_acc_stages": 1,
                                "l2_groupings": [l2_g],
                                "tcgen05_l2_swizzle_size": 1,
                            },
                        )
                    )
                for cand_ts in tma_shifted_extras:
                    if (
                        cand_ts.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
                        == Tcgen05PersistenceModel.CLC_PERSISTENT.value
                    ):
                        launched = repair._standalone_clc_launched_clusters(
                            state, cand_ts
                        )
                        if (
                            launched is not None
                            and launched > TCGEN05_CLC_MAX_GRID_CLUSTERS
                        ):
                            continue
                    try:
                        state.config_spec.normalize(cand_ts)
                        if cand_ts.get("pid_type") == "flat":
                            continue
                        norm_ts = Config.from_dict(cand_ts)
                    except InvalidConfig:
                        continue
                    key_ts = repr(norm_ts)
                    if key_ts not in seen:
                        seen.add(key_ts)
                        out.append(norm_ts)
    tmem_extra: list[Config] = []
    ext_t = state.matmul_compile_time_static_extents
    m_dim_t = ext_t[0] if ext_t is not None else None
    n_dim_t = ext_t[1] if ext_t is not None else None
    k_dim_t = ext_t[2] if ext_t is not None else None
    # For small-grid tall-K unbatched prologues (e.g. wgrad [2048, 512, 8192])
    # where 2-CTA [256, 256] leaves SMs idle, seed 2-CTA workspace split-K
    # tiles ([128, 256] cta_group="two" and [256, 256]) to saturate the GPU.
    if (
        not state.prologue_is_batched
        and not state.prologue_paired_k
        and state.prologue_raw_mode not in ("row_gather", "tma_shifted")
        and isinstance(m_dim_t, int)
        and isinstance(n_dim_t, int)
        and isinstance(k_dim_t, int)
        and k_dim_t >= 2048
    ):
        sm_count_p = state.config_spec.num_sm
        two_cta_ctas = 2 * max(1, m_dim_t // 256) * max(1, n_dim_t // 256)
        if two_cta_ctas < sm_count_p:
            sk_candidates: list[tuple[int, int, int, str, int, int]] = []
            for sk_bk in (64, 128):
                if not (k_lo <= sk_bk <= k_hi and k_dim_t % sk_bk == 0):
                    continue
                if (
                    m_lo <= 128 <= m_hi
                    and n_lo <= 256 <= n_hi
                    and m_dim_t % 128 == 0
                    and n_dim_t % 256 == 0
                ):
                    base_ctas = 2 * (m_dim_t // 128) * (n_dim_t // 256)
                    for sp in (2, 4):
                        if k_dim_t // sk_bk >= sp and base_ctas * sp <= sm_count_p * 2:
                            for xw_sk in (4, 8):
                                sk_candidates.append(
                                    (128, 256, sk_bk, "two", sp, xw_sk)
                                )
                if (
                    sk_bk == 64
                    and m_lo <= 256 <= m_hi
                    and n_lo <= 256 <= n_hi
                    and m_dim_t % 256 == 0
                    and n_dim_t % 256 == 0
                ):
                    base_ctas = 2 * (m_dim_t // 256) * (n_dim_t // 256)
                    for sp in (2, 4):
                        if k_dim_t // sk_bk >= sp and base_ctas * sp <= sm_count_p * 2:
                            sk_candidates.append((256, 256, sk_bk, "auto", sp, 4))
            for sk_bm, sk_bn, sk_bk, sk_cg, sp, xw_sk in sk_candidates:
                ab_sk = smem.max_ab_stages_that_fit(
                    state, bm=sk_bm, bn=sk_bn, bk=sk_bk, cluster_m=2, cluster_n=1
                )
                if ab_sk < 2:
                    continue
                ab_sk_opts = (
                    (ab_sk - 1, ab_sk) if (ab_sk >= 7 and xw_sk == 4) else (ab_sk,)
                )
                for ab_cur in ab_sk_opts:
                    sk_cfg = dict(base)
                    sk_blocks = list(base_blocks)
                    if m_idx is not None:
                        sk_blocks[m_idx] = sk_bm
                    if n_idx is not None:
                        sk_blocks[n_idx] = sk_bn
                    if k_idx is not None:
                        sk_blocks[k_idx] = sk_bk
                    sk_cfg["block_sizes"] = sk_blocks
                    sk_cfg["pid_type"] = "persistent_blocked"
                    sk_cfg["tcgen05_strategy"] = "role_local_monolithic"
                    sk_cfg["tcgen05_persistence_model"] = "static_persistent"
                    sk_cfg["tcgen05_warp_spec_scheduler_warps"] = 0
                    sk_cfg["tcgen05_flat_role_coordinates"] = False
                    sk_cfg["tcgen05_cluster_m"] = 2
                    sk_cfg["tcgen05_cluster_n"] = 1
                    sk_cfg["tcgen05_cta_group"] = sk_cg
                    sk_cfg["tcgen05_ab_stages"] = ab_cur
                    sk_cfg["tcgen05_c_stages"] = 2
                    sk_cfg[TCGEN05_SPLIT_K_CONFIG_KEY] = sp
                    sk_cfg[TCGEN05_SPLIT_K_CLUSTER_CONFIG_KEY] = False
                    sk_cfg[TCGEN05_PROLOGUE_XFORM_WARPS_CONFIG_KEY] = xw_sk
                    try:
                        state.config_spec.normalize(sk_cfg)
                        if sk_cfg.get("pid_type") == "flat":
                            continue
                        sk_norm = Config.from_dict(sk_cfg)
                    except InvalidConfig:
                        continue
                    sk_key = repr(sk_norm)
                    if sk_key not in seen:
                        seen.add(sk_key)
                        out.append(sk_norm)
    tmem_is_8bit_compact = (
        state.prologue_raw_mode == "compact_tma"
        and state.prologue_raw_itemsize == 1
        and not state.prologue_is_packed_int4
    )
    tmem_is_narrow_compact = tmem_is_8bit_compact or state.is_i4_tmem_compact
    tmem_bk_ok = bk == 64 or (bk == 128 and tmem_is_narrow_compact)
    if (
        surface.tmem_a_state_eligible(state)
        and state.prologue_tma_store_available
        and state.matmul_input_dtype is not None
        and state.matmul_input_dtype.itemsize == 2
        and isinstance(m_dim_t, int)
        and m_dim_t > 0
        and isinstance(n_dim_t, int)
        and isinstance(k_dim_t, int)
        and k_dim_t >= bk
        and k_dim_t % bk == 0
        and tmem_bk_ok
        and m_hi >= 256
    ):
        for bn_t in (256, 128):
            if bn_t > n_hi or bn_t < n_lo or n_dim_t % bn_t != 0:
                continue
            acc_t = 1 if (bk == 128 and bn_t == 256) else 2
            ab_t = smem.max_ab_stages_that_fit(
                state,
                bm=256,
                bn=bn_t,
                bk=bk,
                cluster_m=2,
                cluster_n=1,
                a_source_tmem=True,
            )
            if ab_t < 2:
                continue
            tmem_blocks = list(base_blocks)
            if m_idx is not None:
                tmem_blocks[m_idx] = 256
            if n_idx is not None:
                tmem_blocks[n_idx] = bn_t
            if k_idx is not None:
                tmem_blocks[k_idx] = bk
            tmem_base = dict(base)
            tmem_base.update(
                {
                    "block_sizes": tmem_blocks,
                    "pid_type": facts._preferred_persistent_pid_type(state)
                    or "persistent_interleaved",
                    "tcgen05_cluster_m": 2,
                    "tcgen05_cluster_n": 1,
                    "tcgen05_cta_group": "auto",
                    "tcgen05_ab_stages": ab_t,
                    "tcgen05_acc_stages": acc_t,
                    "tcgen05_c_stages": 2,
                    "tcgen05_flat_role_coordinates": False,
                    "tcgen05_persistence_model": "static_persistent",
                    "tcgen05_strategy": "role_local_monolithic",
                    "tcgen05_warp_spec_scheduler_warps": 0,
                    TCGEN05_A_SOURCE_CONFIG_KEY: TCGEN05_A_SOURCE_TMEM,
                    TCGEN05_PROLOGUE_XFORM_WARPS_CONFIG_KEY: 4,
                }
            )
            if state.aux_loads_on_every_store and m_dim_t % 256 == 0:
                tmem_base["tcgen05_aux_load_placement"] = "pre_acc_wait"
            clc_ov = {
                "tcgen05_persistence_model": "clc_persistent",
                "tcgen05_strategy": "role_local_with_scheduler",
                "tcgen05_warp_spec_scheduler_warps": 1,
            }
            ab_c4 = (
                max(2, ab_t - 1) if state.prologue_raw_mode == "compact_tma" else ab_t
            )
            if state.prologue_raw_mode == "compact_tma":
                variants: list[dict[str, object]] = [
                    tmem_base
                    | clc_ov
                    | {
                        "tcgen05_ab_stages": ab_c4,
                        "tcgen05_c_stages": 4,
                        "tcgen05_l2_swizzle_size": 1,
                    },
                    tmem_base | clc_ov | {"tcgen05_l2_swizzle_size": 1},
                    tmem_base | {"tcgen05_l2_swizzle_size": 8},
                    tmem_base | {"tcgen05_l2_swizzle_size": 1},
                ]
            else:
                variants = [
                    tmem_base | {"tcgen05_l2_swizzle_size": 8},
                    tmem_base | {"tcgen05_l2_swizzle_size": 1},
                    tmem_base | clc_ov | {"tcgen05_l2_swizzle_size": 1},
                ]
            # For tall-M shapes (M > N, e.g. 16384x768), rastering across N
            # via l2_groupings keeps the smaller B weight matrix resident in L2.
            if m_dim_t > n_dim_t and state.config_spec.l2_groupings:
                l2g_targets = (16,) if m_dim_t >= 8 * n_dim_t else (2, 4)
                for l2g_target in l2g_targets:
                    variants.append(
                        tmem_base
                        | clc_ov
                        | {
                            "tcgen05_l2_swizzle_size": 1,
                            "l2_groupings": [l2g_target]
                            * len(state.config_spec.l2_groupings),
                        }
                    )
            if not state.swap_ab and n_dim_t % (2 * bn_t) == 0:
                ab_t_cn2 = smem.max_ab_stages_that_fit(
                    state,
                    bm=256,
                    bn=bn_t,
                    bk=bk,
                    cluster_m=2,
                    cluster_n=2,
                    a_source_tmem=True,
                )
                if ab_t_cn2 >= 2:
                    cn2_ov = {
                        "tcgen05_cluster_n": 2,
                        "tcgen05_ab_stages": ab_t_cn2,
                    }
                    cn2_swz = 8 if m_dim_t % 256 == 0 else 1
                    variants.extend(
                        (
                            tmem_base | cn2_ov | {"tcgen05_l2_swizzle_size": cn2_swz},
                            tmem_base
                            | cn2_ov
                            | clc_ov
                            | {"tcgen05_l2_swizzle_size": 1},
                        )
                    )
            for vcfg in variants:
                v_copy = dict(vcfg)
                try:
                    state.config_spec.normalize(v_copy)
                except InvalidConfig:
                    continue
                if v_copy.get(TCGEN05_A_SOURCE_CONFIG_KEY) != TCGEN05_A_SOURCE_TMEM:
                    continue
                vnorm = Config.from_dict(v_copy)
                vkey = repr(vnorm)
                if vkey not in seen:
                    seen.add(vkey)
                    tmem_extra.append(vnorm)
            if tmem_extra:
                break
    if tmem_extra:
        out = [*out[:2], *tmem_extra, *out[2:]]
    return out


def _precopied_gemm_seed(state: CuteTcgen05Config) -> Config | None:
    """Spread the flat GEMM over the SMs after the one-time copy.

    The shifted seed uses wide N tiles to amortize realignment. Reusing
    them after the copy can leave most SMs idle: for a 765 x 172 output,
    128 x 128 launches 12 CTAs, 128 x 8 launches 132. Try the narrowest
    width that stays within one wave, with the widest K packet and an
    AB ring that fits it. Flat CTAs only need one accumulator.
    """
    bounds = facts._matmul_search_bounds(state)
    extents = state.matmul_compile_time_static_extents
    if bounds is None or extents is None:
        return None
    m, n, _ = extents
    if not isinstance(m, int) or not isinstance(n, int):
        return None
    (_, m_hi), (bn, n_hi), (_, bk) = bounds
    bm = min(m_hi, TCGEN05_ONE_CTA_MAX_BLOCK_M)
    while bn < n_hi and -(-m // bm) * -(-n // bn) > state.device_sm_count:
        bn *= 2
    blocks = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
    if blocks is None:
        return None
    stages = smem.max_ab_stages_that_fit(state, bm=bm, bn=bn, bk=bk, cluster_m=1)
    copied: dict[str, object] = {
        "block_sizes": blocks,
        TCGEN05_PROLOGUE_PRECOPY_CONFIG_KEY: True,
        "pid_type": "flat",
        TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: "non_persistent",
        "tcgen05_cluster_m": 1,
        "tcgen05_cluster_n": 1,
        "tcgen05_acc_stages": 1,
        "tcgen05_ab_stages": stages,
    }
    try:
        state.config_spec.normalize(copied, _fix_invalid=True)
    except InvalidConfig:
        return None
    return Config.from_dict(copied)


def _dual_b_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """Compiler seeds for dual-accumulator stacked-B tcgen05 matmuls
    (``tcgen05/dual_b.py``): swapped 1-CTA ``[64/128, pow2_ceil(M), bk]`` decode
    seeds when ``state.swap_ab`` is active, CtaGroup.TWO ``[256, min(128, n_high), bk]``
    pairs (2x1 and 2x2, static and CLC with L2 swizzling for M >= 8192) plus
    narrow-N ``[256, 64, 128]`` wave-balance seeds (cn=1 static/CLC and cn=2
    CLC with ``tcgen05_fallback_cluster``) when the ``bn=128`` grid under-fills
    two SM-pair waves (or FP8 ``M <= 512``), CtaGroup.TWO ``[128, bn, bk]`` pairs
    for M <= 128 decode/RoPE, and CtaGroup.ONE ``[64/128, bn, bk]`` tiles
    (``bk=128`` for FP8, ``bk=64`` for 16-bit, including a 4-stage occupancy
    seed and split-K where searched) for small-M shapes."""
    fragments = facts._matmul_block_fragments(state)
    extents = state.matmul_compile_time_static_extents
    if fragments is None or extents is None:
        return []
    bm_frag, bn_frag, bk_frag = fragments
    m_size = extents[0] or 0
    n_size = extents[1] or 0
    k_size = extents[2] or 0
    seeds: list[Config] = []

    def _add(
        *,
        bm: int,
        bn: int,
        bk: int,
        cluster_m: int,
        cluster_n: int,
        pid_type: str,
        ab_stages: int,
        persistence: str | None = None,
        l2_grouping: int | None = None,
        split_k: int | None = None,
        cta_group: str | None = None,
        persistent_grid_cap: str | None = None,
        l2_swizzle_size: int | None = None,
        fallback_cluster: bool = False,
    ) -> None:
        if not (
            bm_frag.low <= bm <= bm_frag.high
            and bn_frag.low <= bn <= bn_frag.high
            and bk_frag.low <= bk <= bk_frag.high
        ):
            return
        if ab_stages < 1:
            return
        c_stages = (
            4
            if (
                not state.swap_ab
                and not state.dual_b_has_preact
                and bm >= 128
                and not (cluster_m == 2 and bm == 128)
                and smem.c_stages_fits(
                    state,
                    bm=bm,
                    bn=bn,
                    bk=bk,
                    cluster_m=cluster_m,
                    ab_stages=ab_stages,
                    c_stages=4,
                    has_source_c=False,
                )
            )
            else 2
        )
        values: dict[str, Any] = {
            "block_sizes": facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk),
            "pid_type": pid_type,
            "tcgen05_cluster_m": cluster_m,
            "tcgen05_cluster_n": cluster_n,
            "tcgen05_ab_stages": ab_stages,
            "tcgen05_c_stages": c_stages,
            "tcgen05_acc_stages": 2,
        }
        if cta_group is not None:
            values[TCGEN05_CTA_GROUP_CONFIG_KEY] = cta_group
        if persistence is not None:
            values[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY] = persistence
            if persistence == Tcgen05PersistenceModel.CLC_PERSISTENT.value:
                values[TCGEN05_STRATEGY_CONFIG_KEY] = (
                    Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
                )
                values[TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY] = 1
        elif pid_type != "flat":
            values[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY] = (
                Tcgen05PersistenceModel.STATIC_PERSISTENT.value
            )
        if (
            persistent_grid_cap is not None
            and not state.matmul_has_leading_passthrough
            and cluster_n == 2
            and persistence != Tcgen05PersistenceModel.CLC_PERSISTENT.value
        ):
            values[TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY] = persistent_grid_cap
        if l2_swizzle_size is not None:
            values[TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY] = l2_swizzle_size
        if l2_grouping is not None and state.config_spec.l2_groupings:
            values["l2_groupings"] = [l2_grouping]
        if split_k is not None:
            values["tcgen05_split_k"] = split_k
        if fallback_cluster:
            values[TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY] = True
        seeds.append(Config(**values))

    # Swapped 1-CTA dual-B decode: weights on MMA M (64 or 128), tokens on
    # MMA N (smallest power of 2 >= M in [min_bn, 64]), two A SMEM rings
    # sharing one B ring and writing directly via coalesced transposed SIMT.
    is_fp8 = state.matmul_input_dtype == torch.float8_e4m3fn
    if state.swap_ab:
        min_bn = 16 if is_fp8 else 8
        bn_pow2 = min_bn
        while bn_pow2 < n_size and bn_pow2 < 64:
            bn_pow2 *= 2
        while bn_pow2 > bn_frag.high and bn_pow2 // 2 >= min_bn:
            bn_pow2 //= 2
        bks = (128,) if is_fp8 else (64, 128)
        for bm in (128, 64):
            if m_size > 0 and m_size % bm != 0:
                continue
            for bk in bks:
                ab = smem.max_ab_stages_that_fit(
                    state, bm=bm, bn=bn_pow2, bk=bk, cluster_m=1
                )
                if k_size > 0:
                    ab = min(ab, max(1, (k_size + bk - 1) // bk))
                _add(
                    bm=bm,
                    bn=bn_pow2,
                    bk=bk,
                    cluster_m=1,
                    cluster_n=1,
                    pid_type="persistent_interleaved",
                    ab_stages=ab,
                    l2_grouping=1,
                )
        return seeds

    # Prefill 2-CTA pairs: [256, min(128, n_high), 64|128] -> physical 256x(2*bn) UMMA.
    batched = state.matmul_has_leading_passthrough
    two_cta_bn = min(128, fragments[1].high) if batched else 128
    if (
        m_size >= 256
        and two_cta_bn >= 32
        and two_cta_bn % 32 == 0
        and (batched or n_size >= 128)
    ):
        ab64 = smem.max_ab_stages_that_fit(
            state, bm=256, bn=two_cta_bn, bk=64, cluster_m=2
        )
        if k_size > 0:
            ab64 = min(ab64, max(1, (k_size + 63) // 64))
        ab128 = smem.max_ab_stages_that_fit(
            state, bm=256, bn=two_cta_bn, bk=128, cluster_m=2
        )
        if k_size > 0:
            ab128 = min(ab128, max(1, (k_size + 127) // 128))
        allow_c2 = n_size >= 2 * two_cta_bn and (
            not batched
            or (n_size % two_cta_bn == 0 and (n_size // two_cta_bn) % 2 == 0)
        )
        default_l2g = 1 if batched else 8
        # FP8 1-byte operands fill a 128B swizzle atom at bk=128 (6+ stages);
        # emit bk=128 static + CLC + L2-grouped seeds first on FP8.
        if is_fp8 and ab128 >= 2:
            _add(
                bm=256,
                bn=two_cta_bn,
                bk=128,
                cluster_m=2,
                cluster_n=1,
                pid_type="persistent_interleaved",
                ab_stages=ab128,
                l2_grouping=1,
            )
            if not batched:
                for l2g in (4, 8):
                    _add(
                        bm=256,
                        bn=two_cta_bn,
                        bk=128,
                        cluster_m=2,
                        cluster_n=1,
                        pid_type="persistent_interleaved",
                        ab_stages=ab128,
                        l2_grouping=l2g,
                    )
            if ab128 >= 3:
                clc_swizzles = (8, 1) if (not batched and m_size >= 4096) else (1,)
                for swz in clc_swizzles:
                    _add(
                        bm=256,
                        bn=two_cta_bn,
                        bk=128,
                        cluster_m=2,
                        cluster_n=1,
                        pid_type="persistent_interleaved",
                        ab_stages=ab128,
                        persistence=Tcgen05PersistenceModel.CLC_PERSISTENT.value,
                        l2_grouping=1,
                        l2_swizzle_size=swz if swz > 1 else None,
                    )
                    if allow_c2:
                        _add(
                            bm=256,
                            bn=two_cta_bn,
                            bk=128,
                            cluster_m=2,
                            cluster_n=2,
                            pid_type="persistent_interleaved",
                            ab_stages=ab128,
                            persistence=Tcgen05PersistenceModel.CLC_PERSISTENT.value,
                            l2_grouping=1,
                            l2_swizzle_size=swz if swz > 1 else None,
                        )
            if allow_c2:
                _add(
                    bm=256,
                    bn=two_cta_bn,
                    bk=128,
                    cluster_m=2,
                    cluster_n=2,
                    pid_type="persistent_interleaved",
                    ab_stages=ab128,
                    l2_grouping=1,
                    persistent_grid_cap=TCGEN05_PERSISTENT_GRID_CAP_RESIDENT_CLUSTERS,
                )
        # Wave-balance narrow-N 2-CTA seeds ([256, 64, 128]) when the bn=128
        # grid under-fills two waves of SM pairs (e.g. M=256/1000 or N=1024/3072),
        # plus the small-M (M <= 512) FP8 rule: halving bn doubles the tile count
        # while bk=128 preserves wide TMA bursts and still fits ab_stages>=4.
        sm_pairs = facts._sm_pairs(state)
        pairs_128 = -(-m_size // 256) * -(-n_size // 128)
        underfilled_bn128 = (is_fp8 and m_size <= 512) or pairs_128 < 2 * sm_pairs
        if not batched and two_cta_bn == 128 and underfilled_bn128:
            ab64_n = smem.max_ab_stages_that_fit(
                state, bm=256, bn=64, bk=128, cluster_m=2
            )
            if k_size > 0:
                ab64_n = min(ab64_n, max(1, (k_size + 127) // 128))
            if ab64_n >= 2:
                _add(
                    bm=256,
                    bn=64,
                    bk=128,
                    cluster_m=2,
                    cluster_n=1,
                    pid_type="persistent_interleaved",
                    ab_stages=ab64_n,
                    l2_grouping=1,
                )
                if ab64_n >= 3:
                    _add(
                        bm=256,
                        bn=64,
                        bk=128,
                        cluster_m=2,
                        cluster_n=1,
                        pid_type="persistent_interleaved",
                        ab_stages=ab64_n,
                        persistence=Tcgen05PersistenceModel.CLC_PERSISTENT.value,
                        l2_grouping=1,
                    )
                    if n_size >= 128 and surface.fallback_cluster_search_enabled(state):
                        _add(
                            bm=256,
                            bn=64,
                            bk=128,
                            cluster_m=2,
                            cluster_n=2,
                            pid_type="persistent_interleaved",
                            ab_stages=ab64_n,
                            persistence=Tcgen05PersistenceModel.CLC_PERSISTENT.value,
                            l2_grouping=1,
                            fallback_cluster=True,
                        )
        if ab64 >= 2:
            _add(
                bm=256,
                bn=two_cta_bn,
                bk=64,
                cluster_m=2,
                cluster_n=1,
                pid_type="persistent_interleaved",
                ab_stages=ab64,
                l2_grouping=1,
            )
        if ab64 >= 3:
            clc_swizzles = (8, 1) if (not batched and m_size >= 8192) else (1,)
            for swz in clc_swizzles:
                _add(
                    bm=256,
                    bn=two_cta_bn,
                    bk=64,
                    cluster_m=2,
                    cluster_n=1,
                    pid_type="persistent_interleaved",
                    ab_stages=ab64,
                    persistence=Tcgen05PersistenceModel.CLC_PERSISTENT.value,
                    l2_grouping=1,
                    l2_swizzle_size=swz if swz > 1 else None,
                )
                if allow_c2:
                    _add(
                        bm=256,
                        bn=two_cta_bn,
                        bk=64,
                        cluster_m=2,
                        cluster_n=2,
                        pid_type="persistent_interleaved",
                        ab_stages=ab64,
                        persistence=Tcgen05PersistenceModel.CLC_PERSISTENT.value,
                        l2_grouping=1,
                        l2_swizzle_size=swz if swz > 1 else None,
                    )
        if ab64 >= 2:
            if not batched:
                _add(
                    bm=256,
                    bn=two_cta_bn,
                    bk=64,
                    cluster_m=2,
                    cluster_n=1,
                    pid_type="persistent_interleaved",
                    ab_stages=ab64,
                    l2_grouping=8,
                )
            if allow_c2:
                _add(
                    bm=256,
                    bn=two_cta_bn,
                    bk=64,
                    cluster_m=2,
                    cluster_n=2,
                    pid_type="persistent_interleaved",
                    ab_stages=ab64,
                    l2_grouping=1,
                    persistent_grid_cap=TCGEN05_PERSISTENT_GRID_CAP_RESIDENT_CLUSTERS,
                )
        if ab128 >= 2:
            _add(
                bm=256,
                bn=two_cta_bn,
                bk=128,
                cluster_m=2,
                cluster_n=1,
                pid_type="persistent_interleaved",
                ab_stages=ab128,
                l2_grouping=1,
            )
            if allow_c2:
                _add(
                    bm=256,
                    bn=two_cta_bn,
                    bk=128,
                    cluster_m=2,
                    cluster_n=2,
                    pid_type="persistent_interleaved",
                    ab_stages=ab128,
                    l2_grouping=1,
                    persistent_grid_cap=TCGEN05_PERSISTENT_GRID_CAP_RESIDENT_CLUSTERS,
                )
        if ab64 >= 5:
            _add(
                bm=256,
                bn=two_cta_bn,
                bk=64,
                cluster_m=2,
                cluster_n=1,
                pid_type="persistent_interleaved",
                ab_stages=ab64 - 1,
                l2_grouping=default_l2g,
            )
            if allow_c2:
                _add(
                    bm=256,
                    bn=two_cta_bn,
                    bk=64,
                    cluster_m=2,
                    cluster_n=2,
                    pid_type="persistent_interleaved",
                    ab_stages=ab64 - 1,
                    l2_grouping=1,
                    persistent_grid_cap=TCGEN05_PERSISTENT_GRID_CAP_RESIDENT_CLUSTERS,
                )
        if ab64 >= 2 and not batched:
            _add(
                bm=256,
                bn=two_cta_bn,
                bk=64,
                cluster_m=2,
                cluster_n=1,
                pid_type="persistent_interleaved",
                ab_stages=ab64,
                l2_grouping=4,
            )

    # Small-M / decode 128-row CtaGroup.TWO pairs (64 rows per CTA, 1 B TMA per
    # CTA): matches QuACK 128x128c2x1 / qk 128x64c2x1 on decode and M<=128 RoPE.
    if m_size <= 128:
        pair128_tiles = (
            ((128, 32, 128), (128, 32, 64), (128, 64, 64), (128, 64, 128))
            if batched
            else (
                (
                    (128, 128, 128),
                    (128, 128, 64),
                    (128, 64, 128),
                    (128, 64, 64),
                )
                if m_size < 16
                else (
                    (128, 64, 128),
                    (128, 64, 64),
                    (128, 128, 64),
                    (128, 128, 128),
                    (128, 32, 64),
                )
            )
        )
        for bm, bn, bk in pair128_tiles:
            ab = smem.max_ab_stages_that_fit(state, bm=bm, bn=bn, bk=bk, cluster_m=2)
            if k_size > 0:
                ab = min(ab, max(1, (k_size + bk - 1) // bk))
            if ab < 2:
                continue
            _add(
                bm=bm,
                bn=bn,
                bk=bk,
                cluster_m=2,
                cluster_n=1,
                pid_type="persistent_interleaved",
                ab_stages=ab,
                l2_grouping=1,
                cta_group="two",
            )
            allow_pair128_c2 = n_size >= 2 * bn and (
                not batched or (n_size % bn == 0 and (n_size // bn) % 2 == 0)
            )
            if allow_pair128_c2:
                _add(
                    bm=bm,
                    bn=bn,
                    bk=bk,
                    cluster_m=2,
                    cluster_n=2,
                    pid_type="persistent_interleaved",
                    ab_stages=ab,
                    l2_grouping=1,
                    cta_group="two",
                    persistent_grid_cap=TCGEN05_PERSISTENT_GRID_CAP_RESIDENT_CLUSTERS,
                )
            if bk == 64 and ab >= 3:
                _add(
                    bm=bm,
                    bn=bn,
                    bk=bk,
                    cluster_m=2,
                    cluster_n=1,
                    pid_type="persistent_interleaved",
                    ab_stages=ab,
                    persistence=Tcgen05PersistenceModel.CLC_PERSISTENT.value,
                    l2_grouping=1,
                    cta_group="two",
                )

    # 1-CTA tiles for decode (M < 256) and narrow-N / small-grid shapes.
    # CtaGroup.ONE dual-B keeps bk * dtype_bytes <= 128 (bk=64 for 16-bit,
    # bk=128 for FP8) so each B half fits one 128B swizzle atom.
    one_cta_bk = 128 if is_fp8 else 64
    if m_size < 256:
        if batched:
            # Head-batched small-M shapes (e.g. M=16/128 RoPE) need finer tiles
            # like 64x32 to fill the SM grid.
            one_cta_tiles = (
                (64, 32, one_cta_bk),
                (64, 64, one_cta_bk),
                (128, 64, one_cta_bk),
                (128, 32, one_cta_bk),
                (128, 128, one_cta_bk),
            )
        else:
            one_cta_tiles = (
                (
                    (64, 128, one_cta_bk),
                    (64, 64, one_cta_bk),
                    (64, 32, one_cta_bk),
                    (128, 64, one_cta_bk),
                )
                if m_size < 16
                else (
                    (64, 64, one_cta_bk),
                    (64, 128, one_cta_bk),
                    (64, 32, one_cta_bk),
                    (128, 64, one_cta_bk),
                )
            )
    else:
        one_cta_tiles = (
            ((128, 128, one_cta_bk), (128, 64, one_cta_bk), (128, 32, one_cta_bk))
            if batched
            else ((128, 128, one_cta_bk), (128, 64, one_cta_bk))
        )
    split_k_choices = surface.split_k_search_choices(state)
    split_k_m_limit = 128 if batched else 64
    split_k_values = (2, 4, 8) if batched else (2, 4)
    for bm, bn, bk in one_cta_tiles:
        if m_size > 1024 and n_size >= 256:
            # Skip 1-CTA fallback on large prefill shapes where 2-CTA dominates.
            continue
        ab_max = smem.max_ab_stages_that_fit(state, bm=bm, bn=bn, bk=bk, cluster_m=1)
        if k_size > 0:
            ab_max = min(ab_max, max(1, (k_size + bk - 1) // bk))
        if ab_max < 2:
            continue
        _add(
            bm=bm,
            bn=bn,
            bk=bk,
            cluster_m=1,
            cluster_n=1,
            pid_type="flat",
            ab_stages=ab_max,
        )
        if (
            not batched
            and not state.dual_b_has_preact
            and (bm, bn, bk) == (64, 64, 64)
            and ab_max > 4
        ):
            # 4 AB stages keeps per-CTA SMEM <= 104 KiB so 2 CTAs co-reside per
            # SM, turning a 1.5-wave decode grid (e.g. 224 tiles on 148 SMs)
            # into a single wave.
            _add(
                bm=bm,
                bn=bn,
                bk=bk,
                cluster_m=1,
                cluster_n=1,
                pid_type="flat",
                ab_stages=4,
            )
        if (
            m_size <= split_k_m_limit
            and split_k_choices
            and k_size >= 1024
            and bk == 64
        ):
            for sk in split_k_values:
                if sk in split_k_choices:
                    _add(
                        bm=bm,
                        bn=bn,
                        bk=bk,
                        cluster_m=1,
                        cluster_n=1,
                        pid_type="flat",
                        ab_stages=ab_max,
                        split_k=sk,
                    )
    return seeds


def _best_ab_stages_for_seed(
    state: CuteTcgen05Config,
    *,
    bm: int,
    bn: int,
    bk: int,
    cluster_m: int,
) -> int | None:
    """Largest AB pipeline stage count fitting in SMEM for ``(bm, bn, bk, cluster_m)``,
    or ``None`` when the tile cannot fit at least 2 AB stages."""
    maximum = smem.max_ab_stages_that_fit(
        state, bm=bm, bn=bn, bk=bk, cluster_m=cluster_m
    )
    if maximum < 2:
        return None
    return min(maximum, 12)


def _tile_factor_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """Formula-driven persistent seeds with deep SMEM-fitted AB staging for
    IR-widened ``tcgen05_tile_factor`` kernels."""
    tf = state.tile_factor
    if tf is None or not state.search_enabled:
        return []
    factors = [f for f in tf.allowed_factors if f > 1]
    if not factors:
        return []
    extents = state.matmul_compile_time_static_extents
    m_ext = extents[0] if extents is not None else None
    k_ext = extents[2] if extents is not None else None
    dtype = state.matmul_input_dtype
    bk_choices = (
        (128,)
        if (dtype is not None and dtype.itemsize == 1)
        else ((64, 128) if (k_ext is None or k_ext >= 128) else (64,))
    )
    base_blocks = list(state.config_spec.default_config().block_sizes)
    seeds: list[Config] = []
    allow_two_cta = (
        state.cluster_m_search_choices is not None
        and 2 in state.cluster_m_search_choices
    )
    allow_cluster_n2 = (
        not state.matmul_has_leading_passthrough
        and state.cluster_m_search_choices is not None
        and 2 in state.cluster_m_search_choices
    )
    for factor in reversed(factors):
        use_two_cta = allow_two_cta and (
            (tf.axis == "m" and tf.logical_size * factor == TCGEN05_TWO_CTA_BLOCK_M)
            or (tf.axis == "n" and (m_ext is None or m_ext >= TCGEN05_TWO_CTA_BLOCK_M))
        )
        if (
            tf.axis == "m"
            and tf.logical_size * factor == TCGEN05_TWO_CTA_BLOCK_M
            and not use_two_cta
        ):
            continue
        bm = TCGEN05_TWO_CTA_BLOCK_M if use_two_cta else TCGEN05_ONE_CTA_MAX_BLOCK_M
        n_idx = (
            facts._config_block_index(state, state.matmul_block_ids[1])
            if state.matmul_block_ids is not None
            else None
        )
        n_ext = extents[1] if extents is not None else None
        phys_n_ext = tf.extent * tf.paired_scale if tf.axis == "n" else n_ext
        if tf.axis == "n":
            bn_choices: tuple[int, ...] = (tf.logical_size * tf.paired_scale * factor,)
        elif tf.secondary_block_id is not None:
            bn_choices = (tf.secondary_logical_size * factor,)
        elif n_idx is not None and (n_ext is None or n_ext >= 256):
            bn_choices = (256, 128)
        else:
            fixed_bs = state.matmul_fixed_block_sizes
            bn_choices = (
                int(fixed_bs[1])
                if fixed_bs is not None and fixed_bs[1] is not None
                else 128,
            )
        pipeline_facts = state.pipeline_smem_facts
        want_epi_tma = (
            use_two_cta
            and pipeline_facts is not None
            and bool(pipeline_facts.ring_aux_itemsizes)
            and state.exact_aux_tma_provable
            and pipeline_facts.input_dtype_bytes == 2
        )
        for bn in bn_choices:
            can_cn2 = (
                use_two_cta
                and allow_cluster_n2
                and phys_n_ext is not None
                and phys_n_ext >= 2 * bn
                and phys_n_ext % (2 * bn) == 0
            )
            cn_choices: tuple[int, ...] = (2, 1) if can_cn2 else (1,)
            for bk in bk_choices:
                blocks = list(base_blocks)
                if state.matmul_block_ids is not None:
                    m_idx = facts._config_block_index(state, state.matmul_block_ids[0])
                    k_idx = facts._config_block_index(state, state.matmul_block_ids[2])
                    if m_idx is not None and m_idx < len(blocks):
                        blocks[m_idx] = bm
                    if n_idx is not None and n_idx < len(blocks):
                        blocks[n_idx] = bn
                    if k_idx is not None and k_idx < len(blocks):
                        blocks[k_idx] = bk
                if want_epi_tma:
                    assert pipeline_facts is not None
                    ab_epi = max_pipeline_ab_stages(
                        pipeline_facts,
                        bm=bm,
                        bn=bn,
                        bk=bk,
                        c_stages=2,
                        acc_stages=2,
                        max_stages=paired_pipeline_max_ab_stages(pipeline_facts),
                        aux_load_placement=TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT,
                        aux_load_mode=TCGEN05_AUX_LOAD_MODE_EPI_TMA,
                    )
                    if ab_epi >= 2:
                        for cn in cn_choices:
                            seeds.append(
                                Config.from_dict(
                                    {
                                        "block_sizes": blocks,
                                        TCGEN05_TILE_FACTOR_CONFIG_KEY: factor,
                                        "pid_type": "persistent_blocked",
                                        TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: "static_persistent",
                                        TCGEN05_STRATEGY_CONFIG_KEY: "role_local_monolithic",
                                        TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY: "default",
                                        TCGEN05_CTA_GROUP_CONFIG_KEY: "two",
                                        "tcgen05_cluster_m": 2,
                                        "tcgen05_cluster_n": cn,
                                        TCGEN05_AUX_LOAD_MODE_CONFIG_KEY: TCGEN05_AUX_LOAD_MODE_EPI_TMA,
                                        TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY: TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT,
                                        "tcgen05_ab_stages": ab_epi,
                                        "tcgen05_c_stages": 2,
                                    }
                                )
                            )
                ab = _best_ab_stages_for_seed(
                    state, bm=bm, bn=bn, bk=bk, cluster_m=(2 if use_two_cta else 1)
                )
                if ab is None:
                    continue
                for cn in cn_choices:
                    cfg: dict[str, object] = {
                        "block_sizes": blocks,
                        TCGEN05_TILE_FACTOR_CONFIG_KEY: factor,
                        "pid_type": (
                            "persistent_interleaved"
                            if state.matmul_has_leading_passthrough
                            else "persistent_blocked"
                        ),
                        TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: "static_persistent",
                        TCGEN05_STRATEGY_CONFIG_KEY: "role_local_monolithic",
                        TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY: "default",
                        "tcgen05_ab_stages": ab,
                        "tcgen05_c_stages": 2,
                    }
                    if state.matmul_has_leading_passthrough:
                        cfg[TCGEN05_BATCH_RASTER_CONFIG_KEY] = (
                            TCGEN05_BATCH_RASTER_SLOWEST
                        )
                    if use_two_cta:
                        cfg[TCGEN05_CTA_GROUP_CONFIG_KEY] = "two"
                        cfg["tcgen05_cluster_m"] = 2
                        cfg["tcgen05_cluster_n"] = cn
                    seeds.append(Config.from_dict(cfg))
                    if (
                        use_two_cta
                        and cn
                        in ((1,) if state.matmul_has_leading_passthrough else (1, 2))
                        and bk in (64, 128)
                        and bn == TCGEN05_TWO_CTA_BLOCK_N
                        and surface._clc_persistence_search_enabled(state)
                    ):
                        rowvec = state.rowvec_aux_facts
                        is_32bit_out = (
                            rowvec is not None and rowvec.output_itemsize == 4
                        )
                        clc_cfg: dict[str, object] = {
                            "block_sizes": blocks,
                            TCGEN05_TILE_FACTOR_CONFIG_KEY: factor,
                            "pid_type": "persistent_interleaved",
                            TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: "clc_persistent",
                            TCGEN05_STRATEGY_CONFIG_KEY: "role_local_with_scheduler",
                            TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY: "default",
                            TCGEN05_CTA_GROUP_CONFIG_KEY: "auto",
                            "tcgen05_cluster_m": 2,
                            "tcgen05_cluster_n": cn,
                            "tcgen05_ab_stages": ab,
                            "tcgen05_acc_stages": 1 if is_32bit_out else 2,
                            "tcgen05_c_stages": 4 if is_32bit_out else 2,
                            "tcgen05_l2_swizzle_size": 16 if is_32bit_out else 8,
                            "tcgen05_warp_spec_scheduler_warps": 1,
                            "tcgen05_sched_stage_count": 1,
                        }
                        if state.config_spec.supports_config_key("indexing"):
                            clc_cfg["indexing"] = [
                                "tensor_descriptor"
                            ] * state.config_spec.indexing.length
                        if state.matmul_has_leading_passthrough:
                            clc_cfg[TCGEN05_BATCH_RASTER_CONFIG_KEY] = (
                                TCGEN05_BATCH_RASTER_SLOWEST
                            )
                        if is_32bit_out:
                            clc_cfg[TCGEN05_EPI_SUBTILE_N_CONFIG_KEY] = 16
                        seeds.append(Config.from_dict(clc_cfg))
    return seeds


def _staged_epilogue_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """Persistent deep-AB tcgen05 seeds for fixed-N or tiled staged epilogues
    (e.g. ``lse_ce``, ``qk_norm``, ``router_topk``)."""
    if (
        not state.staged_epilogue
        or not state.search_enabled
        or state.tile_factor is not None
    ):
        return []
    extents = state.matmul_compile_time_static_extents
    m_ext = extents[0] if extents is not None else None
    k_ext = extents[2] if extents is not None else None
    fixed_bs = state.matmul_fixed_block_sizes
    bn = int(fixed_bs[1]) if fixed_bs is not None and fixed_bs[1] is not None else 128
    dtype = state.matmul_input_dtype
    bk_choices = (
        (128,)
        if (dtype is not None and dtype.itemsize == 1)
        else ((64, 128) if (k_ext is None or k_ext >= 128) else (64,))
    )
    base_blocks = list(state.config_spec.default_config().block_sizes)
    allow_two_cta = (
        not state.matmul_has_leading_passthrough
        and state.cluster_m_search_choices is not None
        and 2 in state.cluster_m_search_choices
        and (m_ext is None or m_ext >= TCGEN05_TWO_CTA_BLOCK_M)
    )
    seeds: list[Config] = []
    modes: list[tuple[int, int, str]] = []
    if allow_two_cta:
        modes.append((TCGEN05_TWO_CTA_BLOCK_M, 2, "two"))
    modes.append((TCGEN05_ONE_CTA_MAX_BLOCK_M, 1, "auto"))
    for bm, cm, cta_grp in modes:
        for bk in bk_choices:
            ab = _best_ab_stages_for_seed(state, bm=bm, bn=bn, bk=bk, cluster_m=cm)
            if ab is None:
                continue
            blocks = list(base_blocks)
            if state.matmul_block_ids is not None:
                m_idx = facts._config_block_index(state, state.matmul_block_ids[0])
                n_idx = facts._config_block_index(state, state.matmul_block_ids[1])
                k_idx = facts._config_block_index(state, state.matmul_block_ids[2])
                if m_idx is not None and m_idx < len(blocks):
                    blocks[m_idx] = bm
                if n_idx is not None and n_idx < len(blocks):
                    blocks[n_idx] = 128
                if k_idx is not None and k_idx < len(blocks):
                    blocks[k_idx] = bk
            cfg: dict[str, object] = {
                "block_sizes": blocks,
                "pid_type": "persistent_blocked",
                TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: "static_persistent",
                TCGEN05_STRATEGY_CONFIG_KEY: "role_local_monolithic",
                TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY: "default",
                "tcgen05_ab_stages": ab,
                "tcgen05_c_stages": 2,
            }
            if cm == 2:
                cfg[TCGEN05_CTA_GROUP_CONFIG_KEY] = cta_grp
                cfg["tcgen05_cluster_m"] = 2
                cfg["tcgen05_cluster_n"] = 1
            seeds.append(Config.from_dict(cfg))
    return seeds


def _swapped_flat_one_cta_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """Flat one-CTA seeds for swapped skinny-M GEMMs whose swapped M extent has
    a partial edge that excludes persistent schedules (``allowed_pid_types ==
    ('flat',)``).

    Without these seeds, swapped decode shapes whose logical N is not a
    multiple of 64 (e.g. padded vocabulary N=50264 with M=16) receive zero
    compiler seeds and fall back to minimal default ``bk=16`` tiles.
    """
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    if (
        not state.search_enabled
        or not state.swap_ab
        or not state.matmul_operands_tma_provable
        or state.materialized_matmul_block_ids
        or state.matmul_has_leading_passthrough
        or facts._preferred_persistent_pid_type(state) is not None
        or "flat" not in state.allowed_pid_types
        or extents is None
        or fragments is None
    ):
        return []
    m, n, k = extents
    if not (isinstance(m, int) and isinstance(n, int) and isinstance(k, int)):
        return []
    bm_frag, bn_frag, bk_frag = fragments
    bn = 1 << (n - 1).bit_length() if n > 0 else 0
    bn = max(bn_frag.low, min(bn_frag.high, bn))
    if not (bn_frag.low <= bn <= bn_frag.high):
        return []
    seeds: list[Config] = []
    for bm, bk in ((64, 128), (128, 128), (128, 64), (64, 64)):
        if not (
            bm_frag.low <= bm <= bm_frag.high and bk_frag.low <= bk <= bk_frag.high
        ):
            continue
        if k % bk != 0:
            continue
        fit = smem.max_ab_stages_that_fit(state, bm=bm, bn=bn, bk=bk, cluster_m=1)
        if fit <= 0:
            continue
        block_sizes = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
        if block_sizes is None:
            continue
        stage_choices = (min(5, fit),) if fit <= 5 else (5, fit)
        for stages in stage_choices:
            seeds.append(
                Config.from_dict(
                    {
                        "block_sizes": block_sizes,
                        "pid_type": "flat",
                        "tcgen05_cluster_m": 1,
                        "tcgen05_cluster_n": 1,
                        "tcgen05_ab_stages": stages,
                        "tcgen05_acc_stages": 2,
                        "tcgen05_c_stages": 2,
                    }
                )
            )
    return seeds


def size_row_stats_seeds(
    state: CuteTcgen05Config, configs: Sequence[Config]
) -> list[Config]:
    """Size hoisted 1-D row-stats stage ``block_sizes`` (and vectorized full-row
    reduction knobs when Stage 0 collapsed to a full-row reduction) on tcgen05
    seeds."""
    overrides = state.row_stats_stage_block_sizes
    red_seed = state.row_stats_reduction_seed
    if (not overrides and red_seed is None) or not configs:
        return list(configs)
    max_idx = max((idx for idx, _val in overrides), default=-1)
    sized: list[Config] = []
    for cfg in configs:
        updated = dict(cfg.config)
        raw_bs = updated.get("block_sizes")
        if overrides and isinstance(raw_bs, list) and max_idx < len(raw_bs):
            new_bs = list(raw_bs)
            for idx, val in overrides:
                new_bs[idx] = val
            updated["block_sizes"] = new_bs
        if red_seed is not None:
            (
                rl_len,
                rl_idx,
                nt_len,
                nt_idx,
                red_threads,
                vw_len,
                vw_idx,
                red_vec,
                red_loop,
            ) = red_seed
            # Update only Stage 0's exact reduction slot so any other reduction
            # loop (e.g. an epilogue row reduction) keeps its own settings.
            if rl_idx >= 0 and rl_len > rl_idx:
                raw_rl = updated.get("reduction_loops")
                rl: list[int | None] = (
                    list(raw_rl)
                    if isinstance(raw_rl, list) and len(raw_rl) == rl_len
                    else [None] * rl_len
                )
                rl[rl_idx] = red_loop
                updated["reduction_loops"] = rl
            if vw_idx >= 0 and vw_len > vw_idx:
                raw_vw = updated.get("cute_vector_widths")
                vw = (
                    list(raw_vw)
                    if isinstance(raw_vw, list) and len(raw_vw) == vw_len
                    else [1] * vw_len
                )
                vw[vw_idx] = red_vec
                updated["cute_vector_widths"] = vw
            if nt_idx >= 0 and nt_len > nt_idx:
                raw_nt = updated.get("num_threads")
                nt = (
                    list(raw_nt)
                    if isinstance(raw_nt, list) and len(raw_nt) == nt_len
                    else [0] * nt_len
                )
                nt[nt_idx] = red_threads
                updated["num_threads"] = nt
        sized.append(Config.from_dict(updated))
    return sized


def autotune_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    seeds = _seeds_of_the_search(state)
    if state.narrow_steps is None:
        return seeds
    # These take the widest step of K, which ends past a head here. Ahead of them come
    # those with the steps that divide a head.
    surface.narrow_steps_of_heads(state)
    narrow = _seeds_of_the_search(state)
    surface.widen_steps_of_heads(state)
    return [*narrow, *(seed for seed in seeds if seed not in narrow)]


def _seeds_of_the_search(state: CuteTcgen05Config) -> list[Config]:
    seeds = _autotune_seed_configs(state)
    if not state.prologue_active and surface.prologue_precopy_enabled(state):
        # The existing seeds may all split K and require TMA. Also
        # measure the reference GEMM reading the original row strides.
        if (copied := _precopied_gemm_seed(state)) is not None:
            direct = state.config_spec.autotune_reference_config()
            direct.config[TCGEN05_PROLOGUE_PRECOPY_CONFIG_KEY] = False
            seeds[:0] = [copied, direct]
    return seeds


def _autotune_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    if state.member_count > 1:
        # the other families' tiles are not a members loop's
        return _member_seed_configs(state)
    tf_seeds = _tile_factor_seed_configs(state) if state.tile_factor is not None else []
    staged_seeds = _staged_epilogue_seed_configs(state) if state.staged_epilogue else []
    if state.has_col_reduction_sink:
        return [*tf_seeds, *_col_reduction_seed_configs(state, search=True)]
    if state.prologue_active:
        configs = prologue_seed_configs(state)
        if surface.prologue_precopy_enabled(state):
            if (copied := _precopied_gemm_seed(state)) is not None:
                configs.insert(1, copied)
        return [*configs, *_simt_gemv_seed_configs(state)]
    if state.dual_b_count > 1:
        seeds = _dual_b_seed_configs(state)
        if surface._pdl_searched(state):
            seeds = [
                Config.from_dict({**seed.config, "cute_pdl": True}) for seed in seeds
            ]
        return seeds
    seeds: list[Config] = [
        *tf_seeds,
        *staged_seeds,
        *_batched_aux_clc_seed_configs(state),
        *_batched_epi_tma_seed_configs(state),
    ]
    paired_pipeline_seeds = _paired_pipeline_seed_configs(state)
    deferred_seeds: list[Config] = []
    deferred_seeds.extend(_narrow_n_stream_pair128_seed_configs(state))
    deferred_seeds.extend(odd_row_tall_seed_configs(state))
    deferred_seeds.extend(_small_grid_seed_configs(state))
    deferred_seeds.extend(_dense_swap_ab_seed_configs(state))
    deferred_seeds.extend(_simt_gemv_seed_configs(state))
    deferred_seeds.extend(_swapped_flat_one_cta_seed_configs(state))
    deferred_seeds.extend(_one_cta_cluster_split_k_seed_configs(state))
    deferred_seeds.extend(_small_k_seed_configs(state))
    deferred_seeds.extend(_split_k_seed_configs(state))
    deferred_seeds.extend(_persistent_split_k_seed_configs(state))
    deferred_seeds.extend(_warp_mma_seed_configs(state))
    deferred_seeds.extend(_one_wave_seed_configs(state))
    deferred_seeds.extend(_multi_tile_two_cta_seed_configs(state))
    deferred_seeds.extend(_batched_multi_tile_seed_configs(state))
    deferred_seeds.extend(_batched_flat_deep_seed_configs(state))
    deferred_seeds.extend(_batched_one_k_tile_seed_configs(state))
    deferred_seeds.extend(_batched_one_row_tile_seed_configs(state))
    deferred_seeds.extend(batched_unit_n_seed_configs(state))
    plain_clc_seed = _plain_clc_seed_config(state)
    if plain_clc_seed is not None:
        seeds.append(plain_clc_seed)
    plain_edge_seed = _plain_edge_seed_config(state)
    if plain_edge_seed is not None:
        seeds.extend(_plain_edge_pair128_seed_configs(state, plain_edge_seed))
    elif repair.edge_pair128_rowvec_aux(state):
        seeds.extend(
            _plain_edge_pair128_seed_configs(
                state, _rowvec_edge_pair128_seed_base(state)
            )
        )
    if plain_edge_seed is not None and repair.plain_pair128_widths(state) != (
        min(TCGEN05_TWO_CTA_PAIR128_ONE_WAVE_BLOCK_NS),
    ):
        # (where the family runs its 64-wide pair alone, the 256x256 tiles
        # stay out: their grid would idle most SMs, and over an N of one
        # 64-wide tile leave three quarters of its columns empty)
        seeds.append(plain_edge_seed)
        # Edge-family 4-CTA multicast variant: with the generalized CLC
        # broadcast this is quack's winning 5000^3 shape (dynamic
        # persistence + cluster 2x2), measured 907 vs the cluster_n=1
        # edge seed's 852 TFLOP/s.
        edge_n2_seed_config: dict[str, Any] = dict(plain_edge_seed.config)
        edge_n2_seed_config["tcgen05_cluster_n"] = 2
        # A cluster pairs N tiles: an odd static N tile count refuses it,
        # and a single ragged edge with a K tail runs on one N cluster only.
        if repair._cluster_n2_n_tile_refusal(
            state, edge_n2_seed_config
        ) is None and not repair.single_edge_k_tail_cluster_n2(
            state, edge_n2_seed_config
        ):
            seeds.append(Config(**edge_n2_seed_config))
    deep_clc_seed: Config | None = None
    if plain_clc_seed is not None:
        # Deep-staged bk=64 variant of the plain CLC seed (bk=32 for 4-byte
        # operands: ``seed_block_k``): halving the K
        # tile and doubling the AB pipeline depth absorbs UMMA latency on
        # SHORT-K shapes where the per-tile K loop is otherwise too short
        # to hide the drain (fp16 8192x6144x4096: ratio 1.002 vs cuBLAS
        # at ab=6/bk=64/c=2, from 0.980 at the ab=3/bk=128 pick). cuBLAS
        # nvjet uses the same 64x6 staging for this shape class.
        deep_seed_config: dict[str, Any] = dict(plain_clc_seed.config)
        deep_view = facts._matmul_config_view(state, deep_seed_config, writable=True)
        if deep_view is not None:
            blocks, m_index, n_index, k_index = deep_view
            deep_block_sizes = list(blocks)
            deep_bk = seed_block_k(state, 64)
            deep_block_sizes[k_index] = deep_bk
            constraints = state.cluster_m2_search_constraints
            if (
                constraints is not None
                and repair.cluster_m2_bk_is_valid(deep_bk, constraints)
                and smem.ab_stages_three_fits(
                    state,
                    bm=cast("int", deep_block_sizes[m_index]),
                    bn=cast("int", deep_block_sizes[n_index]),
                    bk=deep_bk,
                    cluster_m=2,
                    ab_stages=6,
                )
            ):
                deep_seed_config["block_sizes"] = deep_block_sizes
                deep_seed_config["tcgen05_ab_stages"] = 6
                deep_seed_config["tcgen05_c_stages"] = 2
                deep_clc_seed = Config(**deep_seed_config)
                seeds.append(deep_clc_seed)
    plain_cluster_n2_seed = _plain_cluster_n2_seed_config(state)
    if plain_cluster_n2_seed is not None:
        seeds.append(plain_cluster_n2_seed)
        deep_cluster_n2_seed = _plain_cluster_n2_seed_config(state, deep=True)
        if deep_cluster_n2_seed is not None:
            seeds.append(deep_cluster_n2_seed)
            # The same deep ring on the 2x1 cluster: for fp8
            # 2048x4096x2048 it lands 190/200 flushed replays in cuBLAS's
            # timer bucket where the 2x2 rings straddle it.
            deep_cluster_n1_seed_config: dict[str, Any] = dict(
                deep_cluster_n2_seed.config
            )
            deep_cluster_n1_seed_config["tcgen05_cluster_n"] = 1
            # (the grid cap is a cluster_n=2 knob)
            deep_cluster_n1_seed_config.pop(TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY)
            seeds.append(Config(**deep_cluster_n1_seed_config))
        if plain_clc_seed is not None:
            # 4-CTA multicast + CLC dynamic persistence (Quack's
            # dynamic-persistent 2x2 topology): reuse the validated CLC
            # seed shape (WITH_SCHEDULER + scheduler warp) and add the
            # cluster-N multicast on top. l2_groupings=[8] keeps the
            # concurrent wave square in TILES (G rows x ~2G tile-cols of
            # half-width boxes): measured best across the full-tile
            # cn2+CLC probes (fp16 6144^3 994 vs 962 at [4]; fp16 deepK
            # 934 vs 898; fp16 16384^3 899 vs 881).
            clc_n2_seed_config: dict[str, Any] = dict(plain_clc_seed.config)
            clc_n2_seed_config["tcgen05_cluster_n"] = 2
            clc_n2_seed_config["l2_groupings"] = [TCGEN05_CLUSTER_N2_SEED_L2_GROUPING]
            seeds.append(Config(**clc_n2_seed_config))
        if deep_clc_seed is not None and _four_byte_operands(state):
            # The deep CLC seed's own 2x2 twin (its L2 grouping kept), and
            # with it its fallback-cluster twin (``_fallback_cluster_seed_configs``),
            # for 4-byte operands, where the 32-deep ring wins in every
            # cluster form: tf32 16384x3072x768 with b K-major, of cuBLAS
            # (GB300, CUDA graphs over cold inputs), the CLC 2x2 with
            # fallback clusters on the 64-deep three-stage ring at
            # grouping 8 (the twin of the 2x2 seed above) 0.979, on the
            # 32-deep six-stage ring at grouping 8 0.994-0.999, at 4
            # 1.003-1.005; the 2x1 pairs' best, 256x256x32 x 6, 0.977-0.982.
            # The 2x2 seed above keeps the 16-bit seeds' 64-deep ring:
            #     block_sizes=[256, 256, 64], tcgen05_ab_stages=3, tcgen05_cluster_n=2, l2_groupings=[8]
            # this one:
            #     block_sizes=[256, 256, 32], tcgen05_ab_stages=6, tcgen05_cluster_n=2, l2_groupings=[4]
            deep_clc_n2_seed_config: dict[str, Any] = dict(deep_clc_seed.config)
            deep_clc_n2_seed_config["tcgen05_cluster_n"] = 2
            seeds.append(Config(**deep_clc_n2_seed_config))
    # An expanded K ceiling must not evict earlier/default geometries'
    # pipeline/aux placement. Rebuild each family at each K tile so its
    # dependent shared-memory decisions remain valid.
    for bk in cluster_m2_seed_bk_choices(state)[1:]:
        alternate_n2 = _plain_cluster_n2_seed_config(state, bk=bk)
        if alternate_n2 is not None:
            seeds.append(alternate_n2)
        alternate_clc = _plain_clc_seed_config(state, bk=bk)
        if alternate_clc is not None:
            seeds.append(alternate_clc)
            if alternate_n2 is not None:
                clc_n2 = dict(alternate_clc.config)
                clc_n2["tcgen05_cluster_n"] = 2
                clc_n2["l2_groupings"] = [TCGEN05_CLUSTER_N2_SEED_L2_GROUPING]
                seeds.append(Config.from_dict(clc_n2))
    plain_m_pair_seed = _plain_m_pair_seed_config(state)
    if plain_m_pair_seed is not None:
        seeds.append(plain_m_pair_seed)
        # 2x2 super-tile: A multicast across the cluster-N pairs on top
        # of the SMEM-shared B within each M-paired tile. Wins on
        # K-dominated shapes (fp16 4096x4096x32768: ratio 1.016 vs
        # cuBLAS, from 0.919 at block_m=256/cluster_n=1).
        m_pair_cn2_seed_config: dict[str, Any] = dict(plain_m_pair_seed.config)
        m_pair_cn2_seed_config["tcgen05_cluster_n"] = 2
        seeds.append(Config(**m_pair_cn2_seed_config))
        # The same pair tile on nvjet's 64-wide deep ring (2x2 and 2x1).
        seeds.extend(_m_pair_deep_seed_configs(state))
    c_input_seed = _c_input_seed_config(state)
    if c_input_seed is not None:
        seeds.append(c_input_seed)
        clc_c_input_seed = _clc_persistence_seed_config(state, c_input_seed)
        if clc_c_input_seed is not None:
            seeds.append(clc_c_input_seed)
        aux_tma_seed = _aux_tma_seed_config(state, c_input_seed)
        if aux_tma_seed is not None:
            seeds.append(aux_tma_seed)
            clc_aux_tma_seed = _clc_persistence_seed_config(state, aux_tma_seed)
            if clc_aux_tma_seed is not None:
                clc_aux_tma_seed = _clc_aux_tma_wide_n_seed_config(
                    state, clc_aux_tma_seed
                )
                seeds.append(clc_aux_tma_seed)
                clc_aux_tma_narrow_n_seed = _clc_aux_tma_narrow_n_seed_config(
                    state, clc_aux_tma_seed
                )
                if clc_aux_tma_narrow_n_seed is not None:
                    seeds.append(clc_aux_tma_narrow_n_seed)
                # The deep twins, and the widest of them again at the narrow
                # subtile, come after the family's other seeds: a search's
                # initial population takes compiler seeds in list order up
                # to its size, so one too small for every seed keeps the
                # ones it had.
                deep_seeds = _clc_aux_tma_deep_seed_configs(state, clc_aux_tma_seed)
                seeds.extend(deep_seeds)
                if deep_seeds:
                    narrow_subtile_seed = _clc_aux_tma_narrow_subtile_seed_config(
                        state, deep_seeds[-1]
                    )
                    if narrow_subtile_seed is not None:
                        seeds.append(narrow_subtile_seed)
    # (compact seeds of their own families, ahead of the fallback-cluster
    # expansion below as the other 2x2 seeds are, and behind the
    # paired-pipeline seeds: the default-tile heuristic keeps the first
    # seed of a tie, which a grouped register-read seed would otherwise
    # take from the paired pipeline's)
    paired_pipeline_seeds = [
        *paired_pipeline_seeds,
        *_epilogue_group_seed_configs(state),
        *_resident_cluster_walk_seed_configs(state),
    ]
    # Omit raw tcgen05_cluster_n=2 seeds whose static N-tile count is odd
    # before fallback-cluster expansion; even-tile N-edge shapes keep their
    # seeds so ConfigGeneration normalization can lower them to cluster_n=1.
    # Place the compact full-tile CLC / 2x2 / M-pair / fallback-cluster seeds
    # first, followed by paired-pipeline seeds and finally the remaining
    # specialized/split-K families, so a search's initial-population cap never
    # truncates M-pair / CLC / fallback-cluster or deepest paired-pipeline
    # seeds on shapes with 100+ total compiler seeds.

    def _filter_cn2(group: list[Config]) -> list[Config]:
        return [
            seed
            for seed in group
            if repair._cluster_n2_n_tile_refusal(state, seed.config) is None
        ]

    ordered: list[Config] = []
    for group in (seeds, paired_pipeline_seeds, deferred_seeds):
        filtered = _filter_cn2(group)
        ordered.extend(filtered)
        ordered.extend(_fallback_cluster_seed_configs(state, filtered))
    seeds = ordered
    seeds.extend(straddled_row_store_seed_configs(state, seeds))
    # The deepest one-wave split-K seeds come after every other seed: a
    # search's initial population takes compiler seeds in list order up to
    # its size, so they only fill places no other seed needs.
    seeds.extend(_split_k_seed_configs(state, deepest_one_wave=True))
    seeds = size_row_stats_seeds(state, seeds)
    # A seed whose CTAs each run one tile keeps its AB ring within the K
    # loop, as the search repair keeps a sample's
    # (``repair.one_tile_ab_stage_cap``): the stages past it only cost the
    # next launch its overlap.
    for index, seed in enumerate(seeds):
        cap = repair.one_tile_ab_stage_cap(state, seed.config)
        if cap is not None:
            seeds[index] = Config.from_dict({**seed.config, "tcgen05_ab_stages": cap})
    if surface._pdl_searched(state):
        # Every seed launches as a programmatic dependent where the knob
        # is searched.  The catalogue times a kernel back to back with
        # its neighbours, where the dependent launch is worth 1.5% (two
        # 2048x4096x2048 GEMMs: 72.7 vs 73.8 us) to 5% (8192x1024x768:
        # 15.6 vs 16.4 us), and every tcgen05 winner of the sweeps
        # carries it.  A seed without it is screened out of the final
        # selection by its own handicap before its schedule is compared
        # with the search's best, so the seeds carry the knob (which the
        # tcgen05 fragment also pins True: ``optional_fragments``), and
        # no seed list grows a twin.
        seeds = [Config.from_dict({**seed.config, "cute_pdl": True}) for seed in seeds]
    pipeline_facts = state.pipeline_smem_facts
    rowvec_facts = state.rowvec_aux_facts
    if (
        # (a staged epilogue has no such loop:
        # ``surface.epilogue_subtile_loop_search_enabled``)
        surface.epilogue_subtile_loop_search_enabled(state)
        and pipeline_facts is not None
        and pipeline_facts.epilogue_transcendental
        # (a heavy chain's loop the store lowering rolls by itself over more
        # than two subtiles and keeps unrolled over two: its seeds leave the
        # knob at ``auto``, ``Tcgen05RowvecAuxFacts.chain_rolls_subtile_loop``)
        and not (rowvec_facts is not None and rowvec_facts.chain_rolls_subtile_loop)
    ):
        # A math-bound epilogue whose loop the store lowering leaves
        # unrolled (one transcendental op: a SiLU, a sigmoid): its seeds run
        # the rolled subtile loop where their schedule has one
        # (``repair.epi_subtile_loop_refusal``; the epilogue warp groups and
        # the prefetch ring keep their trace-time loops) over more than two
        # subtiles (``repair.rolled_subtile_loop_seeded`` has the
        # measurements): it read 0.5% to 3% faster on the kernels of 4096^3
        # and 5000^3 (``TCGEN05_EPI_SUBTILE_LOOP_CONFIG_KEY``: one-output
        # 16-bit GEMMs, the kernels the paired pipeline's facts cover), and
        # a seed left unrolled is ranked by that handicap, not by its
        # schedule. A seed whose CTA walks one or two subtiles keeps the
        # unrolled loop, which is the faster one there, and so does the
        # small-grid default that promotes it (the 128x128 pair). So does a
        # seed of 64 rows per CTA (the 128-row pair, a 64-row tile) over
        # four subtiles: on the 128x256 pair a sigmoid read 2% slower rolled
        # and ``sigmoid(acc + bias[n])``, whose loop reads the row out of
        # the registers its pre-wait copy filled, 14% slower; a SiLU and a
        # tanh without an operand beside them read 1 to 7% faster, which
        # the stamp, blind to the op, gives up there.
        # The search flips the knob back where the unrolled body wins; no
        # seed list grows a twin. Other kernels with a transcendental chain
        # (``surface.epilogue_subtile_loop_search_enabled``) only search it.
        # A chain whose transcendental ops are all row-vector expressions
        # keeps the unrolled loop on every seed: where the row-vector
        # hoist runs the body is a row-bias store's, and where the loop
        # computes them the unrolled body measured faster
        # (``repair.epi_subtile_loop_math_bound``).
        rolled = {TCGEN05_EPI_SUBTILE_LOOP_CONFIG_KEY: TCGEN05_EPI_SUBTILE_LOOP_ROLLED}
        if repair.epi_subtile_loop_math_bound(state):
            seeds = [
                Config.from_dict({**seed.config, **rolled})
                if repair.rolled_subtile_loop_seeded(state, seed.config)
                else seed
                for seed in seeds
            ]
    return seeds


def streamed_operand_l2_policies(
    state: CuteTcgen05Config, config: Mapping[str, object]
) -> dict[str, str]:
    """The operands of ``config`` that its launch reads as a stream, each
    with the policy a seed gives it (``evict_first``).

    A tile reads the A rows of its M tile and the B columns of its N tile
    over the whole K. Where the output is one tile tall, each panel of B
    has one reader, and where it is one tile wide, each panel of A: that
    operand passes through the L2 once, and its lines are of no further
    use to the launch (``TCGEN05_L2_POLICY_A_CONFIG_KEY`` has the
    measurements). With more tiles along the other axis a panel is read
    again and the policy can evict it before it is; those configs keep
    their seeds and the search decides. A batched GEMM is left to the
    search as well (a shared operand is read again by every matrix), and so
    are a members loop and a dual-B pair (a shared operand is read once per
    member). So are the configs whose copies carry no policy: the
    register-MMA family where its hinted packets cannot be verified
    (``cutedsl_compat.hinted_cp_async_available``), the SIMT GEMV family, a
    grouped mode and the split-K workspace schedule
    (``repair._normalize_operand_l2_policy``).

    The rule is the kernel's: a swapped config (``tcgen05_swap_ab``) loads
    the GEMM's B as its A, walked by the N tiles, and the GEMM's A as its
    B, so the tile counts and the policies change places with them (bf16
    16x14336x4096 on the swapped 16-row tile: one tile along M, so every
    panel of the GEMM's B has one reader, and the copies of the kernel's A
    carry the policy).
    """
    view = facts._matmul_config_view(state, dict(config))
    extents = state.matmul_compile_time_static_extents
    family = config.get(WARP_MMA_FAMILY_KEY, MATMUL_FAMILY_TCGEN05)
    if (
        not surface.operand_l2_policy_search_enabled(state)
        or view is None
        or extents is None
        or any(type(value) is not int or value <= 0 for value in extents)
        or state.matmul_has_leading_passthrough
        or state.matmul_leading_work_multiplier != 1
        or state.member_count > 1
        or state.dual_b_count > 1
        or family == MATMUL_FAMILY_SIMT_GEMV
        or (family == MATMUL_FAMILY_WARP_MMA and not hinted_cp_async_available())
        or config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) is not None
        or config.get("cute_split_k_workspace")
    ):
        return {}
    block_sizes, m_index, n_index, _ = view
    m, n, _ = cast("tuple[int, int, int]", extents)
    if config.get(TCGEN05_SWAP_AB_CONFIG_KEY) is True:
        # (the kernel's M and N, as ``repair.one_tile_ab_stage_cap`` reads
        # a swapped config)
        m_index, n_index = n_index, m_index
        m, n = n, m
    bm, bn = block_sizes[m_index], block_sizes[n_index]
    width = config.get(TILE_N_KEY) or bn
    if any(type(value) is not int or value <= 0 for value in (bm, width)):
        return {}
    searched = surface.operand_l2_policy_search_keys(state)
    policies: dict[str, str] = {}
    if m <= cast("int", bm) and TCGEN05_L2_POLICY_B_CONFIG_KEY in searched:
        policies[TCGEN05_L2_POLICY_B_CONFIG_KEY] = TCGEN05_L2_POLICY_EVICT_FIRST
    if (
        n <= cast("int", width)
        and TCGEN05_L2_POLICY_A_CONFIG_KEY in searched
        # (a GEMM of one row takes A's policy on its swapped tile alone:
        # ``repair._fix_single_row_policy_a_search_config``)
        and not (
            state.single_row_gemm and config.get(TCGEN05_SWAP_AB_CONFIG_KEY) is not True
        )
    ):
        policies[TCGEN05_L2_POLICY_A_CONFIG_KEY] = TCGEN05_L2_POLICY_EVICT_FIRST
    return policies


def streamed_operand_seed_configs(
    state: CuteTcgen05Config, configs: list[Config], *, default: Config | None = None
) -> list[Config]:
    """``configs``, the seeds of a search, each with ``evict_first`` on the
    operands its launch reads as a stream (``streamed_operand_l2_policies``),
    where the search has the policies as coordinates.

    Every such seed carries the policy, as every seed carries ``cute_pdl``:
    one left without it is ranked by that handicap (12 to 20% on the GEMMs
    of ``TCGEN05_L2_POLICY_A_CONFIG_KEY``) and not by its schedule. The
    search flips the policy back where the plain loads win. A seed that
    names a policy other than ``none`` keeps it.

    ``default`` is the seed the kernel runs as when it is not autotuned
    (``ConfigSpec.compiler_default_config``). It stays in the list as it is,
    ahead of its twin with the policy: the final selection times the
    default's own kernel and has it defend its title
    (``PopulationBasedSearch._resolve_defending_default``), and that
    kernel loads plainly. It is the one seed the pass adds to a list.
    """
    if not surface.operand_l2_policy_search_enabled(state):
        return configs
    seeds: list[Config] = []
    for seed in configs:
        policies = {
            key: policy
            for key, policy in streamed_operand_l2_policies(state, seed.config).items()
            if seed.config.get(key, TCGEN05_L2_POLICY_NONE) == TCGEN05_L2_POLICY_NONE
        }
        if not policies or (default is not None and seed == default):
            seeds.append(seed)
        if policies:
            seeds.append(Config.from_dict({**seed.config, **policies}))
    return seeds


def wide_step_seed_configs(
    state: CuteTcgen05Config, configs: list[Config]
) -> list[Config]:
    """``configs``, the seeds of a K loop over heads, and behind them the same tiles with
    the steps of K that end past a head, which only now are open to the search
    (``surface.widen_steps_of_heads``). Each has the deepest ring of its step that fits.

    For heads of 160 elements, ``block_sizes=[64, 64, 32]`` with 12 stages has the twins
    ``[64, 64, 64]`` with 11 and ``[64, 64, 128]`` with 5."""
    if not surface.widen_steps_of_heads(state):
        return configs
    twins: list[Config] = []
    for seed in configs:
        values = dict(seed.config)
        view = facts._matmul_config_view(state, values)
        if view is None or values.get(WARP_MMA_FAMILY_KEY) == MATMUL_FAMILY_WARP_MMA:
            continue
        # (The view has a block for an axis of a fixed size, too. The config has none.)
        blocks, m, n, k = view
        tunable = cast("list[object]", values["block_sizes"])
        bm, bn, bk = blocks[m], blocks[n], blocks[k]
        if (
            type(bm) is not int
            or type(bn) is not int
            or type(bk) is not int
            or k >= len(tunable)
            or (values.get(TCGEN05_SPLIT_K_CONFIG_KEY) or 1) != 1
        ):
            continue
        cluster_m, cluster_n, c_stages = (
            cast("int", values.get(key, default))
            for key, default in (
                ("tcgen05_cluster_m", 1),
                ("tcgen05_cluster_n", 1),
                ("tcgen05_c_stages", 2),
            )
        )
        while (bk := 2 * bk) <= state.widest_step:
            stages = smem.max_ab_stages_that_fit(
                state,
                bm=bm,
                bn=bn,
                bk=bk,
                cluster_m=cluster_m,
                cluster_n=cluster_n,
                c_stages=c_stages,
            )
            if stages >= 2:
                sizes = [*tunable[:k], bk, *tunable[k + 1 :]]
                twin = {**values, "block_sizes": sizes, "tcgen05_ab_stages": stages}
                twins.append(Config.from_dict(twin))
    return [*configs, *(twin for twin in twins if twin not in configs)]


def whole_tile_ring_shift(
    state: CuteTcgen05Config, config: Mapping[str, object]
) -> int:
    """The ``tcgen05_ab_ring_shift`` that puts the larger operand's whole
    tile in flight on ``config``'s tile, 0 for none
    (``TCGEN05_AB_RING_SHIFT_CONFIG_KEY``).

    The larger operand of a GEMM over static extents is B where N exceeds M
    and A where M exceeds N. Where the one ring is shallower than a tile's
    k-blocks, the smallest shift a search draws that gives that operand's
    ring a stage per k-block names the split: the producer then issues the
    next tile's loads of it while the MMA warp works through this one's
    (bf16 512x65536x512 on 256x256x64 pairs: six stages for both operands
    28.8 us, four for A and eight for B 27.3). No shift where the ring
    already holds a tile's K, where no drawn shift reaches it (a long K,
    whose smaller operand then needs its depth too), on a square output, on
    a batched GEMM and on a swapped one (``tcgen05_swap_ab``: the kernel's A
    is then the GEMM's B).
    """
    view = facts._matmul_config_view(state, dict(config))
    extents = state.matmul_compile_time_static_extents
    ab_stages = config.get("tcgen05_ab_stages")
    if (
        not surface.ab_ring_shift_search_enabled(state)
        or view is None
        or extents is None
        or any(type(value) is not int or value <= 0 for value in extents)
        or type(ab_stages) is not int
        or state.matmul_has_leading_passthrough
        or state.matmul_leading_work_multiplier != 1
        or config.get(WARP_MMA_FAMILY_KEY, MATMUL_FAMILY_TCGEN05)
        != MATMUL_FAMILY_TCGEN05
        or config.get(TCGEN05_AB_RING_SHIFT_CONFIG_KEY, 0) != 0
        or config.get(TCGEN05_SWAP_AB_CONFIG_KEY) is True
    ):
        return 0
    block_sizes, m_index, n_index, k_index = view
    bm, bn, bk = block_sizes[m_index], block_sizes[n_index], block_sizes[k_index]
    if any(type(value) is not int or value <= 0 for value in (bm, bn, bk)):
        return 0
    m, n, k = cast("tuple[int, int, int]", extents)
    k_blocks = -(-k // cast("int", bk))
    if m == n or k_blocks <= ab_stages:
        return 0
    sign = 1 if n > m else -1
    for shift in sorted(
        (c for c in TCGEN05_AB_RING_SHIFT_SEARCH_CHOICES if c * sign > 0), key=abs
    ):
        depths = tcgen05_split_ring_depths(
            ab_stages, shift, bm=cast("int", bm), bn=cast("int", bn)
        )
        if depths is not None and depths[sign > 0] >= k_blocks:
            return shift
    return 0


def ring_shift_seed_configs(
    state: CuteTcgen05Config, configs: list[Config]
) -> list[Config]:
    """``configs``, the seeds of a search, each followed by its twin with a
    ring per operand where that puts the larger operand's whole tile in
    flight (``whole_tile_ring_shift``) and the kernel can take it
    (``repair.ab_ring_shift_split``, on the twin's two A/B-load warps).

    A heuristic for the seeds only: the search draws the shift everywhere
    the two-warp producer is sampled, and flips a seeded one back where the
    one ring wins.
    """
    seeds: list[Config] = []
    for seed in configs:
        seeds.append(seed)
        shift = whole_tile_ring_shift(state, seed.config)
        if shift == 0:
            continue
        twin = {
            **seed.config,
            TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY: 2,
            TCGEN05_AB_RING_SHIFT_CONFIG_KEY: shift,
        }
        repair._fix_ab_load_warps_search_config(state, twin)
        if repair.ab_ring_shift_split(state, twin) is not None:
            seeds.append(Config.from_dict(twin))
    return seeds


def even_round_seed_configs(
    state: CuteTcgen05Config, configs: list[Config], *, default: Config | None = None
) -> list[Config]:
    """``configs``, the seeds of a search, each with
    ``tcgen05_persistent_grid_rounds="even"`` where the config counts
    another grid for it than the cap's (``repair.even_grid_differs`` is
    True: a static-persistent launch that walks its tiles in several
    rounds; no seed where the config cannot count the grids) and the search
    has the knob as a coordinate.

    Every such seed carries the even grid, as every seed carries
    ``cute_pdl`` and the stream policy: it needs no more rounds than the cap
    grid, and the seeds were not measured against each other on a round
    that runs on a part of the grid
    (``TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY``). The search flips it
    back where the cap grid wins. A seed that names the knob keeps its
    value, and so does ``default``, the seed the kernel runs as when it is
    not autotuned (``ConfigSpec.compiler_default_config``): the final
    selection times the default's own kernel and has it defend its title
    (``PopulationBasedSearch._resolve_defending_default``), and that kernel
    launches the cap grid.
    """
    if not surface.persistent_grid_rounds_search_enabled(state):
        return configs
    seeds: list[Config] = []
    for seed in configs:
        if (
            repair.even_grid_differs(state, seed.config) is True
            and TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY not in seed.config
            and not (default is not None and seed == default)
        ):
            seed = Config.from_dict(
                {
                    **seed.config,
                    TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY: (
                        TCGEN05_PERSISTENT_GRID_ROUNDS_EVEN
                    ),
                }
            )
        seeds.append(seed)
    return seeds


def dense_aligned_n_search_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """The 16-bit pair at the clipped width (a partial last N tile) the wave
    model ranks first on the family's default pair M, where no seed takes it,
    as a seed of the search's initial population only:
    ``dense_aligned_n_seed_configs`` (which the autotune-off default picks
    among) takes a clipped width from a ``TCGEN05_ALIGNED_N_CLIPPED_MIN_GAIN``
    lead, and the search otherwise reaches it only by sampling. bf16
    4096x4096x16384 (K-major b) runs 304 pairs of 256x224, four full waves
    of 76, against 256 of 256x256 (3.4 waves), 12.5% less by the model: two
    full-effort searches found it once (1.086 of cuBLAS) and once kept the
    256-wide pairs (0.948).

    So does the best width that tiles N whole where the seeds skip it (an
    odd multiple of 16: ``facts._dense_aligned_n_skipped_whole_ranking``).
    bf16 131072x144x288 seeds the clipped 160, whose tiles all store through
    the SIMT epilogue (0.11 of cuBLAS); one full-effort search reached 144
    by sampling (0.97 at five stages).

    The M-paired tile (``block_m=512``) seeds the clipped width it ranks
    first too, at its deepest AB ring (plus an ``l2_groupings=[4]`` twin when
    the grid spans multiple N tiles and at least eight M tiles): bf16
    512x30528x32768 with a [K, N] row-major b runs 137 tiles of 512x224 (1.80
    waves of 76 pairs) against 120 of 512x256 (1.58), 0.989-1.008 of cuBLAS at
    four AB stages against 0.945-0.962 at three (GB300, each timed alone at
    the power cap), and bf16 4096x2112x7168 runs 72 tiles of 512x240 at four
    AB stages (65.77 / 76.86 us vs cuBLASLt 68.09 / 79.24).

    Single-tile odd-16 widths (``facts._dense_aligned_n_odd16_roundup``:
    80, 176, 208 -> 96, 192, 224) seed the rounded-up width at both pair
    heights (256 and 128 rows) and both C-ring depths (2 and 4 stages).

    When a width takes the (128, 48) odd-width subtile only at a shallower AB
    ring than ``plan.max_ab_stages`` (``plan.odd_width_max_ab_stages``, e.g.
    256x240: 6 stages with five (128, 48) subtiles vs 7 stages with fifteen
    (128, 16) subtiles), seed that depth as well (and an L2-grouped twin when
    the grid spans multiple N tiles and at least eight M tiles): fp16
    8192x2048x512 on GB300 runs 256x240 ab=7 l2=1 at 14.15 / 16.23 us, ab=6
    l2=1 at 13.61 / 15.48, ab=6 l2=4 at 13.28 / 15.31 (cuBLASLt 13.95 /
    15.65, QuACK 13.94 / 15.52).

    When a 256-row aligned-N search or default-seeded width spans an even
    count of at least four N tiles and at least one wave of 2x2 slots (up to
    ``TCGEN05_CLC_MAX_GRID_CLUSTERS``) on a fallback-cluster eligible GEMM
    (plain or 1-D broadcast SIMT aux, whole K, and whole N, whole M with
    either B layout, or K-major-B double-edge M+N),
    also emit its ``tcgen05_cluster_n=2`` fallback-cluster CLC twin priced
    under ``TCGEN05_CLC_SCHEDULER_SMEM_BYTES`` (plus a static fallback twin on
    moderate grids up to ``TCGEN05_FALLBACK_CLUSTER_STATIC_MAX_WAVES`` waves):
    on GB200, bf16 1000x5120x2880 + bias on 256x144 (72 even 2x2 slots, ab=8)
    with direct multicast CLC and PDL L2 warm-up cuts L2 traffic by 55.8 MB vs
    2x1 static (256.1 vs 311.9 MB; cuBLASLt 273.7 MB), while static 2x2f with
    L2 warm-up runs 20.47 / 27.14 us vs cuBLASLt 20.51 / 27.16 us (GB300:
    19.60 / 22.52 vs cuBLASLt 19.74 / 21.98 us)."""
    block_m = facts._dense_aligned_n_block_m(state)
    dense = state.dense_gemm_facts
    is_fp8_pair256 = facts._dense_aligned_n_fp8_general_pair256(state)
    if block_m is None or (
        not facts._dense_aligned_n_sixteen_bit(state) and not is_fp8_pair256
    ):
        return []
    if is_fp8_pair256 and not facts._dense_aligned_n_sixteen_bit(state):
        block_m = TCGEN05_TWO_CTA_BLOCK_M
    found: list[Config] = []

    def _append_l2_twin(
        entry: dict[str, Any], *, width: int, tile_m: int, group: int = 4
    ) -> None:
        if (
            dense is not None
            and dense.batch is None
            and dense.shape[1] > width
            and dense.shape[0] >= 8 * tile_m
            and "persistent_interleaved" in state.allowed_pid_types
        ):
            found.append(
                Config.from_dict(
                    entry
                    | {
                        "pid_type": "persistent_interleaved",
                        "l2_groupings": [group],
                    }
                )
            )

    def _append_fallback_twins(values: dict[str, Any], *, width: int) -> None:
        if (
            block_m != TCGEN05_TWO_CTA_BLOCK_M
            or dense is None
            or dense.batch is not None
            or dense.output_column_major
            or not surface.fallback_cluster_search_enabled(state)
            or state.device_sm_count <= 0
            or dense.shape[2] % DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K != 0
        ):
            return
        m, n, _k = dense.shape
        n_tiles = -(-n // width)
        slot_capacity = state.device_sm_count // 4
        slots = -(-m // block_m) * (n_tiles // 2)
        if (
            n_tiles < 4
            or n_tiles % 2 != 0
            or slots < slot_capacity
            or (n % width != 0 and m % block_m != 0 and not dense.rhs_k_major)
        ):
            return
        if slots <= TCGEN05_FALLBACK_CLUSTER_STATIC_MAX_WAVES * slot_capacity:
            stat_base: dict[str, Any] = values | {
                "tcgen05_cluster_n": 2,
                TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY: True,
                "l2_groupings": [1],
            }
            stat_plan = facts._dense_aligned_n_plan(state, stat_base)
            if (
                stat_plan is not None
                and repair._fallback_cluster_refusal(state, stat_base) is None
            ):
                stat_stages = (
                    stat_plan.odd_width_max_ab_stages
                    if stat_plan.odd_width_max_ab_stages is not None
                    else stat_plan.max_ab_stages
                )
                found.append(
                    Config.from_dict(stat_base | {"tcgen05_ab_stages": stat_stages})
                )
        if slots > TCGEN05_CLC_MAX_GRID_CLUSTERS:
            return
        clc_base: dict[str, Any] = values | {
            "tcgen05_cluster_n": 2,
            TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY: True,
            TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: (
                Tcgen05PersistenceModel.CLC_PERSISTENT.value
            ),
            TCGEN05_STRATEGY_CONFIG_KEY: (
                Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
            ),
            TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY: 1,
            "l2_groupings": [1],
        }
        clc_plan = facts._dense_aligned_n_plan(state, clc_base)
        if (
            clc_plan is None
            or repair._fallback_cluster_refusal(state, clc_base) is not None
        ):
            return
        stages = (
            clc_plan.odd_width_max_ab_stages
            if clc_plan.odd_width_max_ab_stages is not None
            else clc_plan.max_ab_stages
        )
        found.append(Config.from_dict(clc_base | {"tcgen05_ab_stages": stages}))

    seeded = facts._dense_aligned_n_clipped_widths(state)
    for ranking in (
        facts._dense_aligned_n_clipped_ranking(state, block_m, search=True),
        facts._dense_aligned_n_skipped_whole_ranking(state, block_m),
    ):
        for _cost, width in ranking:
            if width in seeded:
                for values, _plan in facts._dense_aligned_n_proved_plans(
                    state, width, block_m=block_m
                ):
                    _append_fallback_twins(values, width=width)
                break
            plans = list(
                facts._dense_aligned_n_proved_plans(state, width, block_m=block_m)
            )
            if plans:
                for values, plan in plans:
                    entry = values | {"tcgen05_ab_stages": plan.max_ab_stages}
                    found.append(Config.from_dict(entry))
                    if dense is not None and not dense.plain_epilogue:
                        _append_l2_twin(entry, width=width, tile_m=block_m, group=8)
                    if plan.odd_width_max_ab_stages is not None:
                        odd_values = values | {
                            "tcgen05_ab_stages": plan.odd_width_max_ab_stages
                        }
                        found.append(Config.from_dict(odd_values))
                        _append_l2_twin(odd_values, width=width, tile_m=block_m)
                    _append_fallback_twins(values, width=width)
                break
    m_pair = 2 * TCGEN05_TWO_CTA_BLOCK_M
    if m_pair in facts._dense_aligned_n_block_ms(state):
        for _cost, width in facts._dense_aligned_n_clipped_ranking(
            state, m_pair, search=True
        ):
            plans = list(
                facts._dense_aligned_n_proved_plans(state, width, block_m=m_pair)
            )
            if plans:
                for values, plan in plans:
                    entry = values | {"tcgen05_ab_stages": plan.max_ab_stages}
                    found.append(Config.from_dict(entry))
                    _append_l2_twin(entry, width=width, tile_m=m_pair)
                break
    roundup = facts._dense_aligned_n_odd16_roundup(state)
    if roundup is not None:
        # Seed both pair heights (256 and 128 rows) and both C-ring depths
        # (2 and 4 stages): rounding an odd-16 single-tile N up to the next
        # 32-multiple widens CuTe's epilogue subtiles 2x-4x (at N = 176,
        # 128x192 gets three (64, 64) subtiles instead of eleven (64, 16)
        # ones) and on 128-row pairs a 4-stage C ring still fits a deep AB
        # ring (bf16 39200x176x192: 128x192 c4 ab9 6.80 / 6.23 us vs 256x176
        # c2 ab8 7.59 / 7.07, GB300).
        for bm in facts._dense_aligned_n_block_ms(state):
            if bm == 2 * TCGEN05_TWO_CTA_BLOCK_M:
                continue
            for c_stages in (2, 4):
                for values, plan in facts._dense_aligned_n_proved_plans(
                    state, roundup, block_m=bm, c_stages=c_stages
                ):
                    seed = Config.from_dict(
                        values | {"tcgen05_ab_stages": plan.max_ab_stages}
                    )
                    if not any(existing.config == seed.config for existing in found):
                        found.append(seed)
    return found


# Eight or more idle SMs (four SM pairs) on the final wave trigger PDL L2 warm-up.
TCGEN05_PDL_WARMUP_MIN_IDLE_SM_PAIRS = 4


def swapped_dense_aligned_n_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    """Aligned-N CTA-pair seeds running the transposed orientation
    (``tcgen05_swap_ab=True``) for a plain 16-bit GEMM (N-major or K-major B)
    whose transposed wave model
    beats the as-written one: swapping keeps 128B swizzle atoms on both
    operands and unlocks finer N'-tiling (such as 256x224 and 256x240 on
    4096x2048x4096) while keeping every as-written seed intact.

    Also emits an ``l2_groupings=[4]`` twin when swapped N spans at least
    eight tiles (PID axis 0 walks MMA N on a swapped GEMM; 8008x2560x4096
    cold drops from 130.6 to 99.7 us on GB200), a same-wave runner-up width
    leaving at least four SM pairs idle for PDL warm-up when the top width
    leaves zero idle pairs, and the top swapped M-paired (``block_m'=512``)
    aligned-N seed when ``_swapped_dense_aligned_n_m_paired`` holds."""
    dense = state.swapped_dense_gemm_facts
    if dense is None:
        return []
    found: list[Config] = []
    seen: set[tuple[object, ...]] = set()

    def _add(cfg: dict[str, Any]) -> None:
        key = (
            tuple(cfg["block_sizes"]),
            cfg.get(TILE_N_KEY, 0),
            cfg.get("tcgen05_ab_stages"),
            cfg.get("tcgen05_cluster_m", 1),
            tuple(cfg.get("l2_groupings") or ()),
            cfg.get("cute_pdl_release"),
        )
        if key not in seen:
            seen.add(key)
            found.append(Config.from_dict(cfg))

    block_ms = facts._swapped_dense_aligned_n_block_ms(state)
    if not block_ms:
        return []
    block_m = block_ms[0]
    ranking = facts._swapped_dense_aligned_n_ranked_widths(state, block_m)
    sm_pairs = facts._sm_pairs(state)
    widths: list[int] = [ranking[0][1]] if ranking else []
    if len(ranking) > 1 and sm_pairs > 0:
        # When the top-ranked width fills every SM pair on its final wave
        # (leaving 0 idle SMs for dependent-launch L2 warm-up), also seed the
        # next width if it runs in the same number of waves and leaves at least
        # 4 SM pairs (8 SMs) idle: on 4096x2048x4096 swapped to 2048x4096 on
        # GB300 (76 SM pairs), 256x224 fills all 152 tiles across 76 pairs (2.00
        # waves, 38.30 b / 44.89 s us) while 256x240 runs 144 tiles (1.89 waves,
        # 16 idle SMs, 39.20 b / 44.37 s us vs cuBLASLt 40.17 b / QuACK 44.60 s).
        m_tiles = -(-dense.shape[0] // block_m)
        t0 = m_tiles * -(-dense.shape[1] // ranking[0][1])
        w0 = -(-t0 // sm_pairs)
        idle0 = w0 * sm_pairs - t0
        if idle0 == 0:
            for _c1, w1 in ranking[1:]:
                t1 = m_tiles * -(-dense.shape[1] // w1)
                if (
                    -(-t1 // sm_pairs) == w0
                    and w0 * sm_pairs - t1 >= TCGEN05_PDL_WARMUP_MIN_IDLE_SM_PAIRS
                ):
                    widths.append(w1)
                    break
    for width in widths:
        add_l2 = (
            dense.shape[1] >= 8 * width
            and dense.shape[0] > block_m
            and "persistent_interleaved" in state.allowed_pid_types
        )
        for values, plan in facts._swapped_dense_aligned_n_proved_plans(
            state, width, block_m=block_m
        ):
            depths = [plan.max_ab_stages]
            if plan.odd_width_max_ab_stages is not None:
                depths.append(plan.odd_width_max_ab_stages)
            for depth in depths:
                entry = values | {"tcgen05_ab_stages": depth}
                _add(entry)
                if add_l2:
                    _add(
                        entry
                        | {
                            "pid_type": "persistent_interleaved",
                            "l2_groupings": [4],
                        }
                    )
    m_pair = 2 * TCGEN05_TWO_CTA_BLOCK_M
    if m_pair in block_ms:
        mp_ranking = facts._swapped_dense_aligned_n_ranked_widths(state, m_pair)
        if mp_ranking:
            _mp_cost, mp_width = mp_ranking[0]
            for values, plan in facts._swapped_dense_aligned_n_proved_plans(
                state, mp_width, block_m=m_pair
            ):
                _add(values | {"tcgen05_ab_stages": plan.max_ab_stages})
                cm4_values = values | {
                    "tcgen05_cluster_m": 4,
                    "tcgen05_cluster_n": 1,
                    "l2_groupings": [1],
                    "tcgen05_ab_stages": plan.max_ab_stages,
                }
                cm4_plan = facts._dense_aligned_n_plan(state, cm4_values)
                if cm4_plan is not None:
                    cm4_entry = cm4_values | {
                        "tcgen05_ab_stages": cm4_plan.max_ab_stages
                    }
                    _add(cm4_entry)
                    # On one-wave 4x1 grids with idle SMs (pairs < sm_pairs),
                    # ``cute_pdl_release="auto"`` resolves to ``entry``, which
                    # launches dependent CTAs onto the idle SMs at t=0 where
                    # their L2 prefetches compete with the active wave's
                    # K-loop and rotating HBM writeback. Also seed an
                    # ``exit`` twin (releasing only at MMA exit) so the
                    # autotuner picks the faster release under bank rotation
                    # (GB300 1000x5120x2880+bias 512x144 4x1: 21.44 -> 21.28 us
                    # sustained, 27.91 -> 27.64 mJ/call).
                    if (
                        surface._pdl_searched(state)
                        and sm_pairs > 0
                        and (dense.shape[0] // m_pair) * -(-dense.shape[1] // mp_width)
                        < sm_pairs
                    ):
                        _add(
                            cm4_entry
                            | {
                                "cute_pdl": True,
                                "cute_pdl_release": "exit",
                            }
                        )
    np_widths = facts._swapped_dense_aligned_n_n_paired_one_wave_widths(state)
    if np_widths:
        np_width = np_widths[0]
        for values, plan in facts._swapped_dense_aligned_n_proved_plans(
            state, np_width, block_m=TCGEN05_TWO_CTA_BLOCK_M
        ):
            np_entry = values | {"tcgen05_ab_stages": plan.max_ab_stages}
            _add(np_entry)
            if (
                surface._pdl_searched(state)
                and sm_pairs > 0
                and (dense.shape[0] // TCGEN05_TWO_CTA_BLOCK_M)
                * -(-dense.shape[1] // np_width)
                < sm_pairs
            ):
                _add(
                    np_entry
                    | {
                        "cute_pdl": True,
                        "cute_pdl_release": "exit",
                    }
                )
    return found


def one_cta_aligned_n_seed_configs(
    state: CuteTcgen05Config, *, limit: int = 2
) -> list[Config]:
    """The single-CTA aligned-N tile
    (``dense_aligned_n.one_cta_aligned_n_plan``) at the ``limit`` widths
    whose grid ranks first (``facts._one_cta_aligned_n_widths``), at each
    proved K packet on the normal store
    (``facts._one_cta_aligned_n_proved_plans``) with the deepest AB ring
    that fits. bf16 64x14336x4096 seeds 150 tiles of 64x96 (one wave of 152
    SMs) and 128 of 64x112, where the power-of-two one-CTA tiles run 112
    tiles of 64x128 or two waves of 64x64; GB300, of the fastest cuBLASLt
    algorithm in one process: 64x96x64 at ten AB stages 0.988, the 64x128
    tile 0.943, the transposed product's 128x64 tile 0.959."""
    dense = state.dense_gemm_facts
    hoist_rowvec = (
        dense is not None
        and not dense.plain_epilogue
        and state.aux_kernel_detected
        and not state.exact_shape_aux_kernel_detected
    )
    seeds: list[Config] = []
    for width in facts._one_cta_aligned_n_widths(state)[:limit]:
        for values, plan in facts._one_cta_aligned_n_proved_plans(state, width):
            seed_values = values | {"tcgen05_ab_stages": plan.max_ab_stages}
            # Keep the plain seed first so ``_small_grid_one_cta_default``
            # preserves the existing untuned default; follow it immediately
            # with the pre-wait register-hoist seed for autotuning.
            seeds.append(Config.from_dict(seed_values))
            if (
                hoist_rowvec
                and plan.physical_tile[0] == TCGEN05_ONE_CTA_MIN_BLOCK_M
                and width <= 128
            ):
                seeds.append(
                    Config.from_dict(
                        seed_values
                        | {
                            TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY: (
                                TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
                            )
                        }
                    )
                )
    return seeds


def dense_aligned_n_seed_configs(state: CuteTcgen05Config) -> list[Config]:
    dense_facts = state.dense_gemm_facts
    sixteen_bit = facts._dense_aligned_n_sixteen_bit(state)
    seeds: list[Config] = [
        Config.from_dict(values | {"tcgen05_ab_stages": depth})
        for width in ALIGNED_N_CHOICES
        for values, plan in facts._dense_aligned_n_width_plans(state, width)
        for depth in dict.fromkeys(
            (plan.max_ab_stages,)
            if sixteen_bit
            else (min(2, plan.max_ab_stages), plan.max_ab_stages)
        )
    ]
    if sixteen_bit:
        assert dense_facts is not None
        if dense_facts.batch is not None:
            # Try sharing A across neighboring N tiles after the original
            # seeds in the search's starting population.
            for seed in tuple(seeds):
                paired = seed.config | {"tcgen05_cluster_n": 2}
                if facts._dense_aligned_n_plan(state, paired) is not None:
                    seeds.append(Config.from_dict(paired))
        # Tall 16-bit GEMMs read every A row block once per N tile; the
        # grouped persistent raster keeps a band of them L2-resident.
        # 25216x768x768 at width 192: grouping 2 0.93, 8 0.96, 16 1.00 of
        # cuBLAS; 32768x768x768: 8 0.98, 16 0.96.
        if (
            dense_facts.shape[0]
            >= TCGEN05_ALIGNED_N_TALL_PAIR_ROWS * TCGEN05_TWO_CTA_BLOCK_M
            # (a batch walks its matrices by its batch raster instead)
            and dense_facts.batch is None
            and "persistent_interleaved" in state.allowed_pid_types
        ):
            seeds.extend(
                Config.from_dict(
                    seed.config
                    | {
                        "pid_type": "persistent_interleaved",
                        "l2_groupings": [group],
                    }
                )
                for seed in tuple(seeds)
                for group in TCGEN05_ALIGNED_N_TALL_L2_GROUPINGS
            )
        return seeds
    # Preserve the ranked normal-store prefix exactly. Direct stores use
    # the same conservative allocation bound and append only after their
    # complete graph/geometry proof succeeds.
    for seed in tuple(seeds):
        values = seed.config | {"tcgen05_c_store_mode": "direct"}
        if facts._dense_aligned_n_plan(state, values) is not None:
            seeds.append(Config.from_dict(values))
    return seeds


_prologue_seed_configs = prologue_seed_configs
