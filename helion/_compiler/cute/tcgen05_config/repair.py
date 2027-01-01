"""Repair (``fix_invalid=True``) and strict validation of tcgen05 configs.

Module functions over the ``CuteTcgen05Config`` state object.
``fix_search_config`` is the ordered projection chain the autotuner's
population builder runs on every sampled flat config; ``normalize_pre_pid_type``
/ ``normalize_strategy`` are the strict validators the compile path runs
afterwards (with ``fix_invalid`` they repair in place).  The orchestrators are
explicit sequences: a step may depend on the tuple an earlier step produced,
so the order is the contract (``test_cute_tcgen05_normalize_fixed_point``
pins that the chain is a fixed point of the strict pass).  The validity
predicates and ``*_refusal`` readers next to them are the facts the
validators enforce; the ``InvalidConfig`` reason texts are pinned by tests.
"""

from __future__ import annotations

import copy
import functools
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import torch

from ....autotuner.block_id_sequence import flattened_entries
from ....autotuner.config_fragment import EnumFragment
from ....autotuner.config_fragment import IntegerFragment
from ....autotuner.config_fragment import PowerOfTwoFragment
from ....exc import InvalidConfig
from .. import mma_support
from ..cache_hint_forms import STAGED_LOAD_L2_HINTS
from ..cp_async_operand import TCGEN05_CP_ASYNC_A_BLOCK_KS
from ..cp_async_operand import TCGEN05_CP_ASYNC_A_TILE_M
from ..cute_epilogue import fanout_pre_wait_stages_rowvec_aux
from ..cute_simt_gemv import SIMT_GEMV_BN_CHOICES
from ..cute_simt_gemv import simt_gemv_bm_for_m
from ..cute_simt_gemv import simt_gemv_tile_reason
from ..cute_warp_mma_gemm import MATMUL_FAMILIES
from ..cute_warp_mma_gemm import MATMUL_FAMILY_SIMT_GEMV
from ..cute_warp_mma_gemm import MATMUL_FAMILY_TCGEN05
from ..cute_warp_mma_gemm import MATMUL_FAMILY_WARP_MMA
from ..cute_warp_mma_gemm import WARP_MMA_AUX_LOAD_KEY
from ..cute_warp_mma_gemm import WARP_MMA_DEFAULT_AUX_LOAD
from ..cute_warp_mma_gemm import WARP_MMA_DEFAULT_K_SPLIT
from ..cute_warp_mma_gemm import WARP_MMA_DEFAULT_STAGES
from ..cute_warp_mma_gemm import WARP_MMA_DEFAULT_WARPS
from ..cute_warp_mma_gemm import WARP_MMA_FAMILY_KEY
from ..cute_warp_mma_gemm import WARP_MMA_K_SPLIT_CHOICES
from ..cute_warp_mma_gemm import WARP_MMA_K_SPLIT_KEY
from ..cute_warp_mma_gemm import WARP_MMA_MAX_BM
from ..cute_warp_mma_gemm import WARP_MMA_MAX_BN
from ..cute_warp_mma_gemm import WARP_MMA_MIN_BM
from ..cute_warp_mma_gemm import WARP_MMA_MIN_BN
from ..cute_warp_mma_gemm import WARP_MMA_STAGE_CHOICES
from ..cute_warp_mma_gemm import WARP_MMA_STAGES_KEY
from ..cute_warp_mma_gemm import WARP_MMA_WARP_CHOICES
from ..cute_warp_mma_gemm import WARP_MMA_WARPS_KEY
from ..cute_warp_mma_gemm import warp_mma_k_split_reason
from ..cute_warp_mma_gemm import warp_mma_k_step
from ..cute_warp_mma_gemm import warp_mma_max_legal_warps
from ..cute_warp_mma_gemm import warp_mma_staged_chunks
from ..cute_warp_mma_gemm import warp_mma_tile_reason
from ..cute_warp_mma_gemm import warp_mma_warp_layout
from ..cutedsl_compat import hinted_cp_async_available
from ..dense_aligned_n import ALL_ALIGNED_N_CHOICES
from ..dense_aligned_n import ALL_PAIR_ALIGNED_N_CHOICES
from ..dense_aligned_n import DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K
from ..dense_aligned_n import N_PAIRED_ALIGNED_N_CHOICES
from ..dense_aligned_n import ONE_CTA_ALIGNED_N_BLOCK_KS
from ..dense_aligned_n import ONE_CTA_ALIGNED_N_BLOCK_MS
from ..dense_aligned_n import SWAP_AB_KEY
from ..dense_aligned_n import TILE_N_KEY
from ..dense_aligned_n import carrier_n
from ..dense_aligned_n import one_cta_aligned_n_config
from ..epilogue_fanout import FANOUT_CONFIG_KEY
from ..epilogue_fanout import FANOUT_MODES
from ..epilogue_fanout import schedule_supported as fanout_schedule_supported
from ..grouped_full_coverage import full_coverage_pipeline_supported
from ..grouped_full_coverage import full_coverage_smem_upper_bound
from ..grouped_panel_raster import GROUPED_MIXED_ROWS_KEY
from ..grouped_panel_raster import GROUPED_PANEL_ALTERNATE_KEY
from ..grouped_panel_raster import GROUPED_PANEL_RATIO_CHOICES
from ..grouped_panel_raster import GROUPED_PANEL_RATIO_KEY
from ..grouped_panel_raster import grouped_device_panel_index_domain
from ..grouped_row_union import AB_STAGES_KEY as GROUPED_ROW_UNION_AB_STAGES_KEY
from ..grouped_row_union import AB_STAGES_MIN
from ..grouped_row_union import CONFIG_KEY as GROUPED_ROW_UNION_KEY
from ..grouped_row_union import LEGACY_SCHEDULE
from ..grouped_row_union import PAIRED_CLC_SCHEDULE
from ..grouped_row_union import RESIDENT_CTAS_KEY as GROUPED_RESIDENT_CTAS_KEY
from ..grouped_row_union import SCHEDULE_KEY as GROUPED_ROW_UNION_SCHEDULE_KEY
from ..grouped_row_union import STARTUP_PREFILL_KEY
from ..grouped_row_union import ab_stages_supported as row_union_ab_stages_supported
from ..grouped_row_union import physical_schedule
from ..grouped_row_union import (
    round_subtiles_supported as row_union_round_subtiles_supported,
)
from ..grouped_row_union import schedule_by_name as row_union_schedule_by_name
from ..grouped_row_union import schedule_supported as row_union_schedule_supported
from ..pipeline_smem import TCGEN05_CTA_GROUP_CONFIG_KEY
from ..pipeline_smem import TCGEN05_SMEM_AWARE_MAX_AB_STAGES
from ..pipeline_smem import one_cta_pipeline_tile_modeled
from ..pipeline_smem import tcgen05_priced_epilogue_tile
from ..pipeline_smem import tcgen05_prologue_w2c2_admitted
from ..split_k_workspace_config import PARTITIONS_KEY
from ..split_k_workspace_config import STAGES_KEY
from ..split_k_workspace_config import WORKSPACE_KEY
from ..split_k_workspace_config import repair_workspace_geometry
from ..strategies import TCGEN05_BATCH_RASTER_CONFIG_KEY
from ..strategies import TCGEN05_BATCH_RASTER_SLOWEST
from ..strategies import TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY
from ..strategies import TCGEN05_LAYOUT_OVERRIDES_D_STORE_BOX_N_KEY
from ..strategies import TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_M_KEY
from ..strategies import TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_N_KEY
from ..strategies import TCGEN05_LAYOUT_OVERRIDES_KEYS
from ..strategies import TCGEN05_LAYOUT_OVERRIDES_SWIZZLE_A_KEY
from ..strategies import TCGEN05_LAYOUT_OVERRIDES_SWIZZLE_B_KEY
from ..strategies import TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY
from ..strategies import TCGEN05_LEGAL_L2_SWIZZLE_SIZES
from ..strategies import TCGEN05_LEGAL_SMEM_SWIZZLE_BYTES
from ..strategies import TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY
from ..strategies import TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY
from ..strategies import TCGEN05_PERSISTENT_GRID_CAP_DEFAULT
from ..strategies import TCGEN05_PERSISTENT_GRID_CAP_RESIDENT_CLUSTERS
from ..strategies import TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY
from ..strategies import TCGEN05_PERSISTENT_GRID_ROUNDS_DEFAULT
from ..strategies import TCGEN05_STRATEGY_CONFIG_KEY
from ..strategies import TCGEN05_STRATEGY_CONFIG_KEYS
from ..strategies import TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY
from ..strategies import TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY
from ..strategies import TCGEN05_WARP_SPEC_EPI_LOAD_WARPS_KEY
from ..strategies import TCGEN05_WARP_SPEC_MMA_WARPS_KEY
from ..strategies import TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY
from ..strategies import TCGEN05_WARP_SPEC_STORE_WARPS_KEY
from ..strategies import Tcgen05LayoutStrategy
from ..strategies import Tcgen05PersistenceModel
from ..strategies import Tcgen05Strategy
from ..strategies import even_round_grid
from ..strategies import layout_overrides_from_config
from ..strategies import tcgen05_epilogue_subtile_m
from ..strategies import tcgen05_explicit_epilogue_tile_supported
from ..strategies import tcgen05_is_two_cta_m128
from ..strategies import validate_tcgen05_strategy_invariants
from ..strategies import warp_spec_from_config
from ..tcgen05.knobs import acc_stages_knob
from ..tcgen05.knobs import aux_load_mode_knob
from ..tcgen05.knobs import aux_stages_knob
from ..tcgen05.knobs import epi_subtile_n_knob
from ..tcgen05.knobs import epi_warp_groups_knob
from ..tcgen05.knobs import epi_warps_knob
from ..tcgen05.knobs import epilogue_layout_knob
from ..tcgen05.knobs import non_bool_int_knob
from ..tcgen05.tmem_a_xform import tcgen05_tmem_a_admitted
from ..tcgen05.tmem_a_xform import tcgen05_tmem_a_two_cta_per_sm_admitted
from ..tcgen05_constants import TCGEN05_A_SIDE_K_STATS_CACHE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_A_SOURCE_CHOICES
from ..tcgen05_constants import TCGEN05_A_SOURCE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_A_SOURCE_SMEM
from ..tcgen05_constants import TCGEN05_A_SOURCE_TMEM
from ..tcgen05_constants import TCGEN05_AB_RING_SHIFT_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_AB_STAGES_THREE_RESERVED_SMEM_BYTES
from ..tcgen05_constants import TCGEN05_ACC_WAIT_PLACEMENT_BEFORE_SUBTILE_LOOP
from ..tcgen05_constants import TCGEN05_ACC_WAIT_PLACEMENT_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_ACC_WAIT_PLACEMENT_SUBTILE_LOOP
from ..tcgen05_constants import TCGEN05_ACC_WAIT_PLACEMENTS
from ..tcgen05_constants import TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_AUX_FRAGMENT_HOIST_MAX_BYTES_PER_THREAD
from ..tcgen05_constants import TCGEN05_AUX_LOAD_MODE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_AUX_LOAD_MODE_EPI_TMA
from ..tcgen05_constants import TCGEN05_AUX_LOAD_MODE_SIMT
from ..tcgen05_constants import TCGEN05_AUX_LOAD_MODE_TMA
from ..tcgen05_constants import TCGEN05_AUX_LOAD_MODES
from ..tcgen05_constants import TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT
from ..tcgen05_constants import TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
from ..tcgen05_constants import TCGEN05_AUX_LOAD_PLACEMENTS
from ..tcgen05_constants import TCGEN05_AUX_PREFETCH_MAX_SUBTILES
from ..tcgen05_constants import TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_AUX_PRODUCER_UNMODELED_AB_STAGES
from ..tcgen05_constants import TCGEN05_AUX_STAGE_COUNT_CHOICES
from ..tcgen05_constants import TCGEN05_AUX_STAGE_COUNT_DEFAULT
from ..tcgen05_constants import TCGEN05_AUX_STAGE_COUNT_VALIDATION_CHOICES
from ..tcgen05_constants import TCGEN05_AUX_STAGES_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_AUX_TMA_ILLEGAL_TENSOR_REASON
from ..tcgen05_constants import TCGEN05_BATCHED_ONE_TILE_PAIR_MAX_WAVES
from ..tcgen05_constants import TCGEN05_BATCHED_PAIR128_C_STAGES
from ..tcgen05_constants import TCGEN05_C_ACQUIRE_PLACEMENT_BEFORE_STORE
from ..tcgen05_constants import TCGEN05_C_ACQUIRE_PLACEMENT_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_C_ACQUIRE_PLACEMENT_PRE_LOOP
from ..tcgen05_constants import TCGEN05_C_ACQUIRE_PLACEMENTS
from ..tcgen05_constants import TCGEN05_C_STORE_MODE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_C_STORE_MODE_DIRECT
from ..tcgen05_constants import TCGEN05_C_STORE_MODE_NORMAL
from ..tcgen05_constants import TCGEN05_C_STORE_MODES
from ..tcgen05_constants import TCGEN05_CLC_MAX_GRID_CLUSTERS
from ..tcgen05_constants import TCGEN05_CLC_QUERY_PACING_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_CLC_QUERY_PACING_TILE
from ..tcgen05_constants import TCGEN05_CLC_QUERY_PACINGS
from ..tcgen05_constants import TCGEN05_CLC_SEARCH_SCHED_STAGE_COUNT
from ..tcgen05_constants import TCGEN05_CONSUMER_REGS_CHOICES
from ..tcgen05_constants import TCGEN05_CONSUMER_REGS_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_CONSUMER_REGS_DEFAULT
from ..tcgen05_constants import TCGEN05_CUBIN_LINEINFO_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_DIAGNOSTIC_INVALID_OUTPUT_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_EPI_ROUND_SUBTILES_CHOICES
from ..tcgen05_constants import TCGEN05_EPI_ROUND_SUBTILES_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_EPI_SUBTILE_LOOP_AUTO
from ..tcgen05_constants import TCGEN05_EPI_SUBTILE_LOOP_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_EPI_SUBTILE_LOOP_ROLLED
from ..tcgen05_constants import TCGEN05_EPI_SUBTILE_LOOP_UNROLLED
from ..tcgen05_constants import TCGEN05_EPI_SUBTILE_LOOPS
from ..tcgen05_constants import TCGEN05_EPI_SUBTILE_N_CHOICES
from ..tcgen05_constants import TCGEN05_EPI_SUBTILE_N_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_EPI_WARP_GROUP_CHOICES
from ..tcgen05_constants import TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_EPI_WARPS_PER_GROUP
from ..tcgen05_constants import TCGEN05_EPILOGUE_BOUND_MIN_WAVES
from ..tcgen05_constants import TCGEN05_EPILOGUE_LAYOUT_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_EPILOGUE_LAYOUT_NORMAL
from ..tcgen05_constants import TCGEN05_EPILOGUE_LAYOUTS
from ..tcgen05_constants import TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_A_PRODUCER_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_A_PRODUCER_CPASYNC
from ..tcgen05_constants import TCGEN05_GROUPED_A_PRODUCER_GATHER4
from ..tcgen05_constants import TCGEN05_GROUPED_A_PRODUCER_LDST
from ..tcgen05_constants import TCGEN05_GROUPED_A_WARP_CHOICES
from ..tcgen05_constants import TCGEN05_GROUPED_A_WARPS_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_AB_TILE_K_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_BALANCED_WORKERS_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_CONSUMER_REGS_DEFAULT
from ..tcgen05_constants import TCGEN05_GROUPED_D_SHIFT_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_DYNAMIC_MODES
from ..tcgen05_constants import TCGEN05_GROUPED_EXTERNAL_DIRECT_POINTERS_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_EXTERNAL_DIRECT_STRIDES_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_FULL_COVERAGE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_FULL_COVERAGE_DENSE
from ..tcgen05_constants import TCGEN05_GROUPED_FULL_COVERAGE_DENSE_LOCAL
from ..tcgen05_constants import TCGEN05_GROUPED_FULL_COVERAGE_OFF
from ..tcgen05_constants import TCGEN05_GROUPED_MN_WORKLIST_MMA_N_CHOICES
from ..tcgen05_constants import TCGEN05_GROUPED_MN_WORKLIST_SOURCE_M_TILE_CHOICES
from ..tcgen05_constants import TCGEN05_GROUPED_MODE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_MODE_WORKLIST_NM
from ..tcgen05_constants import TCGEN05_GROUPED_MODES
from ..tcgen05_constants import TCGEN05_GROUPED_PREFIX_ADAPTIVE_N_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_STATIC_PROBLEM_SIGNATURE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_WORKLIST_BLOCK_K_CHOICES
from ..tcgen05_constants import TCGEN05_GROUPED_WORKLIST_DEVICE_SOURCE_M_TILE_CHOICES
from ..tcgen05_constants import TCGEN05_GROUPED_WORKLIST_MEDIUM_SOURCE_M_TILE
from ..tcgen05_constants import TCGEN05_GROUPED_WORKLIST_MMA_M_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_WORKLIST_MMA_N_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_WORKLIST_ONE_CTA_SOURCE_M_TILE_CHOICES
from ..tcgen05_constants import TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT
from ..tcgen05_constants import TCGEN05_GROUPED_WORKLIST_TWO_CTA_SOURCE_M_TILE_CHOICES
from ..tcgen05_constants import TCGEN05_GROUPED_WORKLIST_WIDE_SOURCE_M_TILE
from ..tcgen05_constants import TCGEN05_K_PARTS_FIXED_COORDS
from ..tcgen05_constants import TCGEN05_L2_POLICY_A_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_L2_POLICY_CONFIG_KEYS
from ..tcgen05_constants import TCGEN05_L2_POLICY_NONE
from ..tcgen05_constants import TCGEN05_LARGE_BN_PROOF_BLOCK_SIZES
from ..tcgen05_constants import TCGEN05_LARGE_BN_PROOF_CLUSTER_M
from ..tcgen05_constants import TCGEN05_LARGE_BN_PROOF_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_LARGE_BN_PROOF_PID_TYPE
from ..tcgen05_constants import TCGEN05_LARGE_BN_PROOF_STAGE_CONFIGS
from ..tcgen05_constants import TCGEN05_MEMBER_MAJOR_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_MERGE_ROOTS_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_ONE_CTA_CLUSTER_SPLIT_K_CHOICES
from ..tcgen05_constants import TCGEN05_ONE_CTA_MAX_BLOCK_M
from ..tcgen05_constants import TCGEN05_ONE_CTA_MIN_BLOCK_M
from ..tcgen05_constants import TCGEN05_PROLOGUE_PRECOPY_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_PROLOGUE_XFORM_WARPS_CHOICES
from ..tcgen05_constants import TCGEN05_PROLOGUE_XFORM_WARPS_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_REGION_PID_TYPE_CHOICES
from ..tcgen05_constants import TCGEN05_REGION_PID_TYPE_CLC
from ..tcgen05_constants import TCGEN05_REGION_PID_TYPE_INHERIT
from ..tcgen05_constants import TCGEN05_REGION_PID_TYPES_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_REGION_SPLIT_K_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_RESIDUAL_FULL_TILE_DEEP_C_STAGES
from ..tcgen05_constants import TCGEN05_SCHED_CONSUMER_WAIT_MODE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_SCHED_CONSUMER_WAIT_MODE_NORMAL
from ..tcgen05_constants import TCGEN05_SCHED_CONSUMER_WAIT_MODES
from ..tcgen05_constants import TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_SCHED_STAGE_COUNTS
from ..tcgen05_constants import TCGEN05_SMALL_N_MIN_K_BYTES
from ..tcgen05_constants import TCGEN05_SMEM_SMALL_ALLOCATION_ALLOWANCE_BYTES
from ..tcgen05_constants import TCGEN05_SPLIT_K_CLUSTER_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_SPLIT_K_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_SPLIT_K_EXCHANGE_ACCUMULATOR
from ..tcgen05_constants import TCGEN05_SPLIT_K_EXCHANGE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_SWAP_AB_BLOCK_NKS
from ..tcgen05_constants import TCGEN05_SWAP_AB_M64_MIN_N
from ..tcgen05_constants import TCGEN05_TILE_FACTOR_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_TMEM_A_TWO_CTA_ACC_COLS
from ..tcgen05_constants import TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_M
from ..tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_N
from ..tcgen05_constants import TCGEN05_TWO_CTA_EDGE_K_TAIL_AB_STAGES
from ..tcgen05_constants import TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K
from ..tcgen05_constants import TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K
from ..tcgen05_constants import TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_ACC_STAGES
from ..tcgen05_constants import TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_K
from ..tcgen05_constants import TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_N
from ..tcgen05_constants import TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_L2_GROUPING
from ..tcgen05_constants import TCGEN05_TWO_CTA_EDGE_K_TAIL_SCHEDULER_L2_SWIZZLE_SIZE
from ..tcgen05_constants import TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK
from ..tcgen05_constants import TCGEN05_TWO_CTA_FP8_SMALL_GRID_BLOCK_M
from ..tcgen05_constants import TCGEN05_TWO_CTA_FP8_SMALL_GRID_BLOCK_N
from ..tcgen05_constants import TCGEN05_TWO_CTA_NARROW_BLOCK_N
from ..tcgen05_constants import TCGEN05_TWO_CTA_ONE_WAVE_BLOCK_NS
from ..tcgen05_constants import TCGEN05_TWO_CTA_PAIR128_ONE_WAVE_BLOCK_NS
from ..tcgen05_constants import TCGEN05_TWO_CTA_PAIR_BLOCK_NS
from ..tcgen05_constants import TCGEN05_TWO_CTA_SEED_PID_TYPE
from ..tcgen05_constants import TCGEN05_WARP_REGISTER_REALLOCATION_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_WHOLE_K_TILE_MIN
from ..tcgen05_constants import TCGEN05_WORKLIST_PROGRAM_SUBTILES_CHOICES
from ..tcgen05_constants import TCGEN05_WORKLIST_PROGRAM_SUBTILES_CONFIG_KEY
from ..tcgen05_constants import resolve_tcgen05_grouped_worklist_mma_profile
from ..tcgen05_constants import tcgen05_aux_fragment_bytes_per_thread
from ..tcgen05_constants import tcgen05_aux_prefetch_bytes_per_thread
from ..tcgen05_constants import tcgen05_cluster_split_k
from ..tcgen05_constants import tcgen05_cluster_split_k_one_cta
from ..tcgen05_constants import tcgen05_direct_entry_stage_tuple_allowed
from ..tcgen05_constants import tcgen05_edge_pair128_narrow_width_fits
from ..tcgen05_constants import tcgen05_fallback_cluster_shape
from ..tcgen05_constants import tcgen05_grouped_worklist_epilogue_shape
from ..tcgen05_constants import tcgen05_grouped_worklist_smem_bytes
from ..tcgen05_constants import tcgen05_one_cta_cluster_split_k_config_thread_owned
from ..tcgen05_constants import tcgen05_one_cta_cluster_split_k_subtile
from ..tcgen05_constants import tcgen05_role_launch_n_width
from ..tcgen05_constants import tcgen05_rowvec_stage_smem_bytes
from ..tcgen05_constants import tcgen05_split_ring_depths
from ..tcgen05_constants import tcgen05_swap_ab_block_ks
from ..tcgen05_constants import tcgen05_swap_ab_block_ms
from ..tcgen05_constants import tcgen05_swapped_prologue_padded_n
from ..tcgen05_constants import tcgen05_two_cta_edge_k_tail_seed_overrides
from ..tcgen05_constants import tcgen05_worklist_program_tile
from ..tcgen05_schedule_facts import n_edge_cluster_geometry_supported
from ..tcgen05_schedule_facts import n_edge_cluster_schedule_defaults
from ..tcgen05_schedule_facts import n_edge_cluster_schedule_supported
from ..tcgen05_schedule_facts import native_tma_schedule_supported
from . import facts
from . import seeds
from . import smem
from . import surface
from .knobs import _stored_block_n
from .knobs import _tcgen05_mma_impl_allowed

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ..epilogue_fanout import PairedFanoutPlan
    from .knobs import Tcgen05ClusterM2SearchConstraints


if TYPE_CHECKING:
    from ..split_k_workspace import WorkspaceGeometry
    from . import CuteTcgen05Config


def _full_tile_schedule_config_supported(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    schedule_facts = state.full_tile_schedule_facts
    view = facts._matmul_config_view(state, config)
    if (
        schedule_facts is None
        or view is None
        or config.get(TCGEN05_CTA_GROUP_CONFIG_KEY, "auto") != "auto"
    ):
        return False
    blocks, mi, ni, ki = view
    tile = (blocks[mi], blocks[ni], blocks[ki])
    return native_tma_schedule_supported(
        schedule_facts,
        cast("tuple[int, int, int]", tile),
        cluster_m=cast("int", config.get("tcgen05_cluster_m", 1)),
        cluster_n=cast("int", config.get("tcgen05_cluster_n", 1)),
    )


def _fix_full_tile_schedule_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    if (
        n_edge_cluster_schedule_config_supported(state, config)
        or seeds._paired_pipeline_parameters(state, config) is not None
    ):
        return
    if state.full_tile_schedule_facts is None:
        return
    added_pair = state.full_tile_added_pairing and config.get("tcgen05_cluster_m") == 2
    restored_pid = config.get("pid_type") in state.full_tile_restored_pid_types
    if not (added_pair or restored_pid):
        return
    if _full_tile_schedule_config_supported(state, config):
        if added_pair:
            config["pid_type"] = "persistent_interleaved"
        return
    # Keep unsupported tails and ownership on the pre-existing flat path.
    config["tcgen05_cluster_m"] = 1
    config["tcgen05_cluster_n"] = 1
    if restored_pid:
        config["pid_type"] = "flat"


def mn_worklist_n_pair_is_whole(n: int, mma_n: int, block_n: int) -> bool:
    """Whether codegen runs the two N peers of an M,N worklist of
    ``mma_n``-column tiles on ``n`` columns. Its clusters are two whole
    physical tiles (``mn_complete_n_clusters``): 224-column tiles pair on
    N=448, 128-column and 256-column tiles do not. The count of logical
    ``block_n``-column tiles is even as well, which codegen asks of every
    schedule with two N peers: six 224-column tiles on N=1344 are three whole
    pairs and eleven logical tiles, and are refused."""
    return n % (2 * mma_n) == 0 and -(-n // block_n) % 2 == 0


def _grouped_mn_ldst_coop_pairs_n(
    state: CuteTcgen05Config,
    config: Mapping[str, object],
    *,
    n: int,
    mma_n: int,
    cluster_m: int,
    mma_m: int,
    bk: int,
) -> bool:
    """Whether an M,N 2-CTA ``ldst`` cooperative A-sharing tile pairs two N
    clusters across ``n`` columns (even physical tile count, allowing a partial
    final tile clipped by TMA)."""
    return (
        config.get(TCGEN05_GROUPED_A_PRODUCER_CONFIG_KEY)
        == TCGEN05_GROUPED_A_PRODUCER_LDST
        and cluster_m == 2
        and mma_m == 256
        and bk == 64
        and not state.grouped_dual_b
        and mma_n in (256, 512)
        and -(-n // mma_n) % 2 == 0
    )


def _drop_unproved_n_edge_cluster_n(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """A persistent N-edge sample (whole M and K tiles, a partial last N
    tile) left at ``tcgen05_cluster_n=2`` outside the proved N-multicast
    schedule takes one N cluster: codegen refuses it (``tcgen05 N-edge
    cluster_n=2 requires ...``), e.g. on a 16-deep K tile, or on a tile
    order that a projection running after the schedule's own
    (``n_edge_cluster_schedule_defaults``) grouped again. A post-pass over
    the projected sample judges the final config, whichever projection
    moved it. An M,N worklist is judged by its own rule instead, on every N:
    codegen's N-edge refusal exempts grouped schedules, and the two N peers
    of that worklist split the physical tile of its profile, not the logical
    one (``mn_worklist_n_pair_is_whole``). It keeps the pair codegen runs
    and takes one N cluster where codegen refuses the pair. Only N and the
    tile enter that rule, so a worklist over a dynamic row count is judged
    too. An aligned-N config proved by ``facts._dense_aligned_n_plan`` is
    likewise judged on its physical width. Every other grouped config is
    judged like a dense one, which needs a static M and K as well."""
    pid_type = config.get("pid_type", "flat")
    extents = state.matmul_compile_time_static_extents
    view = facts._matmul_config_view(state, config)
    if (
        config.get("tcgen05_cluster_n") != 2
        or not (isinstance(pid_type, str) and pid_type.startswith("persistent"))
        or extents is None
        or view is None
    ):
        return
    if (
        config.get(TILE_N_KEY, 0) != 0
        and facts._dense_aligned_n_plan(state, config) is not None
    ):
        return
    blocks, mi, ni, ki = view
    tile = (blocks[mi], blocks[ni], blocks[ki])
    if not all(type(value) is int and value > 0 for value in (*tile, extents[1])):
        return
    bm, bn, bk = cast("tuple[int, int, int]", tile)
    if config.get("tcgen05_grouped_worklist_orientation", "nm") == "mn":
        profile = resolve_tcgen05_grouped_worklist_mma_profile(config, block_k=bk)
        if profile is not None:
            ldst_coop_even_n = _grouped_mn_ldst_coop_pairs_n(
                state,
                config,
                n=cast("int", extents[1]),
                mma_n=profile.mma_n,
                cluster_m=profile.cluster_m,
                mma_m=profile.mma_m,
                bk=bk,
            )
            if not ldst_coop_even_n and not mn_worklist_n_pair_is_whole(
                cast("int", extents[1]), profile.mma_n, bn
            ):
                config["tcgen05_cluster_n"] = 1
            return
    if not all(type(value) is int and value > 0 for value in extents):
        return
    m, n, k = cast("tuple[int, int, int]", extents)
    if (
        m % bm == 0
        and n % bn != 0
        and k % bk == 0
        and not n_edge_cluster_schedule_config_supported(state, config)
    ):
        config["tcgen05_cluster_n"] = 1


def single_edge_k_tail_cluster_n2(
    state: CuteTcgen05Config, config: Mapping[str, object]
) -> bool:
    """Whether ``config`` runs a persistent CTA pair (``tcgen05_cluster_m=2``)
    on two N clusters over exactly one ragged output edge with a K tail.

    ``cute_mma`` runs a single edge's partial last K tile on one N cluster
    only (``tcgen05_single_edge_k_tail``); on two, the pair has no
    role-local TMA producer and the host guard refuses every launch (bf16
    320x2048x1000 on the 256x256x64 pair). Whole tiles and a double edge
    take their K tail on two N clusters as well. Grouped worklists and the
    dense aligned-N plan own their geometry and are not judged here.
    """
    pid_type = config.get("pid_type", "flat")
    extents = state.matmul_compile_time_static_extents
    view = facts._matmul_config_view(state, dict(config))
    if (
        config.get("tcgen05_cluster_m") != 2
        or config.get("tcgen05_cluster_n") != 2
        or not (isinstance(pid_type, str) and pid_type.startswith("persistent"))
        or config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) is not None
        or config.get(TILE_N_KEY, 0) != 0
        or extents is None
        or view is None
    ):
        return False
    blocks, mi, ni, ki = view
    tile = (blocks[mi], blocks[ni], blocks[ki])
    if not all(type(value) is int and value > 0 for value in (*tile, *extents)):
        return False
    (m, n, k), (bm, bn, bk) = (
        cast("tuple[int, int, int]", extents),
        cast("tuple[int, int, int]", tile),
    )
    return k > 0 and k % bk != 0 and (m % bm != 0) != (n % bn != 0)


def _drop_single_edge_k_tail_cluster_n(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """A sampled CTA pair over one ragged edge with a K tail takes one N
    cluster (``single_edge_k_tail_cluster_n2``)."""
    if single_edge_k_tail_cluster_n2(state, config):
        config["tcgen05_cluster_n"] = 1


def n_edge_cluster_schedule_config_supported(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    schedule_facts = state.n_edge_cluster_schedule_facts
    view = facts._matmul_config_view(state, config)
    if schedule_facts is None or view is None:
        return False
    blocks, mi, ni, ki = view
    return n_edge_cluster_schedule_supported(
        schedule_facts,
        cast("tuple[int, int, int]", (blocks[mi], blocks[ni], blocks[ki])),
        config,
    )


def _fix_n_edge_cluster_schedule_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    schedule_facts = state.n_edge_cluster_schedule_facts
    view = facts._matmul_config_view(state, config)
    if schedule_facts is None or view is None:
        return
    blocks, mi, ni, ki = view
    if config.get("tcgen05_cluster_m") == config.get(
        "tcgen05_cluster_n"
    ) == 2 and n_edge_cluster_geometry_supported(
        schedule_facts,
        cast("tuple[int, int, int]", (blocks[mi], blocks[ni], blocks[ki])),
    ):
        config.update(n_edge_cluster_schedule_defaults())
        config["pid_type"] = "persistent_interleaved"
        config.pop("epilogue_subtile", None)
    elif config.get("pid_type") in state.n_edge_cluster_restored_pid_types:
        config["pid_type"] = "flat"
        config["tcgen05_cluster_m"] = config["tcgen05_cluster_n"] = 1


def _validate_cta_group_config(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    if config.get(TCGEN05_CTA_GROUP_CONFIG_KEY) != "two":
        return
    if state.dual_b_count > 1:
        view = facts._matmul_config_view(state, config)
        ok = False
        if view is not None and config.get("tcgen05_cluster_m", 1) == 2:
            blocks, mi, ni, ki = view
            bm, bn, bk = blocks[mi], blocks[ni], blocks[ki]
            ok = (
                bm in (128, TCGEN05_TWO_CTA_BLOCK_M)
                and bn in (32, 64, 128)
                and bk in (64, 128)
                and config.get("tcgen05_cluster_n", 1) in (1, 2)
                and config.get("pid_type")
                in ("persistent_blocked", "persistent_interleaved")
                and smem.max_ab_stages_that_fit(
                    state,
                    bm=bm,
                    bn=bn,
                    bk=bk,
                    cluster_m=2,
                    cluster_n=cast("int", config.get("tcgen05_cluster_n", 1)),
                )
                >= 1
            )
        if ok:
            return
        if fix_invalid:
            config[TCGEN05_CTA_GROUP_CONFIG_KEY] = "auto"
            return
        raise InvalidConfig(
            "dual-B tcgen05_cta_group='two' requires persistent tcgen05_cluster_m=2 "
            "with bm in (128, 256), source_bn in (32, 64, 128), and bk in (64, 128)"
        )
    if facts._dense_aligned_n_plan(state, config) is not None:
        _normalize_dense_aligned_n(state, config, fix_invalid=fix_invalid)
        return
    region_limits = smem._materialized_paired_stage_limits(state, config)
    if region_limits is None and config.get("tcgen05_cluster_n", 1) == 2:
        cn1_limits = smem._materialized_paired_stage_limits(
            state, {**config, "tcgen05_cluster_n": 1}
        )
        if cn1_limits is not None:
            if fix_invalid:
                config["tcgen05_cluster_n"] = 1
                region_limits = cn1_limits
            else:
                raise InvalidConfig(
                    "tcgen05_cluster_n=2 on materialized two-CTA region launches "
                    "requires unmerged, fanout-free, unbatched plain-epilogue "
                    "persistent regions with whole M tiles and whole N-cluster pairs"
                )
    if region_limits is not None:
        counts = config.get("tcgen05_region_ab_stages", [0] * len(region_limits))
        assert isinstance(counts, list)
        effective = [count or config.get("tcgen05_ab_stages", 2) for count in counts]
        if all(
            type(count) is int and 1 <= count <= limit
            for count, limit in zip(effective, region_limits, strict=True)
        ):
            return
        if fix_invalid:
            config["tcgen05_region_ab_stages"] = [
                min(cast("int", count), limit)
                for count, limit in zip(effective, region_limits, strict=True)
            ]
            return
        raise InvalidConfig(
            "materialized two-CTA AB pipelines exceed their complete per-region SMEM budgets"
        )
    limit = smem._paired_pipeline_stage_limit(state, config)
    if limit is not None and limit > 0:
        return
    if config.get("tcgen05_cluster_n", 1) == 2:
        pair_limit = smem._paired_pipeline_stage_limit(
            state, {**config, "tcgen05_cluster_n": 1}
        )
        if pair_limit is not None and pair_limit > 0:
            # The CTA pair is admitted; only the 2x2 multicast cluster
            # refuses (``_paired_pipeline_parameters``).  The search
            # keeps the sampled pair and drops the cluster rather than
            # leaving the family.
            if fix_invalid:
                config["tcgen05_cluster_n"] = 1
                return
            raise InvalidConfig(
                "tcgen05_cta_group='two' runs tcgen05_cluster_n=2 (the 2x2 "
                "multicast cluster) only with a row-major output or on the "
                "64-wide 128-row pair of a 16-bit GEMM without auxiliary "
                "loads and, on a batched GEMM, whole N-tile pairs on the plain "
                "raster (l2_groupings of 1 and no L2 swizzle)"
            )
    if fix_invalid:
        # A batched cluster_n=2 sample whose N tiles do not pair keeps
        # the CTA pair at cluster_n=1 (the search projection) before the
        # pair itself is given up.
        view = facts._matmul_config_view(state, config)
        if view is not None:
            _fix_batched_cluster_n2_search_config(state, config, view[0][view[2]])
            limit = smem._paired_pipeline_stage_limit(state, config)
            if limit is not None and limit > 0:
                return
        # A sampled pair on a tile the pair cannot run (an odd N or K
        # tile) joins the 128-row pair where a family runs it (the edge
        # and one-wave families, ``plain_pair128_admitted``), before the
        # pair itself is given up; the projection is kept only when the
        # pair then has a stage budget (a failed attempt must not leave
        # the cluster behind).
        projected = copy.deepcopy(config)
        if _project_pair128_search_config(state, projected) or _project_ragged_pair(
            state, projected
        ):
            # The search fixer canonicalizes the pair's surface after
            # this validator runs; price the stage budget on that
            # surface (a sampled strategy or layout knob is not what the
            # pair will run with).
            _apply_paired_pipeline_surface(state, projected)
            for c_stages in dict.fromkeys((projected.get("tcgen05_c_stages"), 2)):
                if c_stages is None:
                    continue
                projected["tcgen05_c_stages"] = c_stages
                limit = smem._paired_pipeline_stage_limit(state, projected)
                if limit is not None and limit > 0:
                    config.clear()
                    config.update(projected)
                    return
        config[TCGEN05_CTA_GROUP_CONFIG_KEY] = "auto"
        return
    raise InvalidConfig(
        "tcgen05_cta_group='two' requires one TMA-legal half/bfloat16 MMA "
        "or proved native FP8 MMA with FP32 broadcasts, a single output, a static "
        "persistent two-CTA schedule, and supported shared-memory geometry"
    )


def _region_clc_supported(
    state: CuteTcgen05Config,
    config: dict[str, object],
    splits: Sequence[int] | None = None,
) -> bool:
    """Whether the GEMM launches of an ordered chain may run the CLC region
    schedule (``persistent_clc``): the two-CTA region schedule without a
    shared output fanout, every launch a plain GEMM
    (``surface.region_clc_plain``) whose clusters fit grid z
    (``TCGEN05_CLC_MAX_GRID_CLUSTERS``). A CLC launch starts one cluster per
    unit, a tile of an unsplit root, ``splits[root]`` of a split one
    (``tcgen05_region_split_k``), and a merged launch every root's (two
    16384 x 16384 roots on 128x64 pairs: 65536), and a per-root one also its
    scheduler's swizzle-padding slots: its N clusters rounded up to the L2
    swizzle (``_tcgen05_num_work_clusters_expr(pad_to_swizzle=True)``; a
    32768 x 16320 root on 128x64 pairs under swizzle 2 has 256 x 255 tiles
    and launches 256 x 256). Merged roots run swizzle 1
    (``_normalize_merged_root_rasters``)."""
    cluster_n = config.get("tcgen05_cluster_n", 1)
    merged = bool(config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY))
    if not (
        config.get(TCGEN05_CTA_GROUP_CONFIG_KEY) == "two"
        and config.get("tcgen05_cluster_m", 1) == 2
        and (cluster_n == 1 or (cluster_n == 2 and not merged))
        and config.get(FANOUT_CONFIG_KEY, "off") == "off"
        and surface.region_clc_plain(state)
    ):
        return False
    blocks = config.get("block_sizes")
    if not isinstance(blocks, list):
        return False
    if merged and state.region_phase_deps:
        # Dependent merged launches keep static ascending round-robin dealing
        # so every producer tile launches before dependent consumer tiles.
        return False
    swizzle = config.get(TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY, 1)
    pad = swizzle if type(swizzle) is int and swizzle > 1 and not merged else 1
    launches = []
    for root, (axes, (m, n, _k), pid_type) in enumerate(
        zip(
            state.materialized_matmul_block_ids,
            state.materialized_matmul_shapes,
            surface._region_pid_types(state, config),
            strict=True,
        )
    ):
        tile = []
        for axis in axes[:2]:
            index = facts._config_block_index(state, axis)
            if index is None or index >= len(blocks) or type(blocks[index]) is not int:
                return False
            tile.append(blocks[index])
        if cluster_n == 2 and pid_type == TCGEN05_REGION_PID_TYPE_CLC:
            if m % tile[0] != 0 or n % (2 * tile[1]) != 0:
                return False
        n_tiles = -(-n // (tile[1] * cast("int", cluster_n)))
        n_clusters = -(-n_tiles // pad) * pad
        split = splits[root] if splits is not None and root < len(splits) else 1
        if merged or pid_type == TCGEN05_REGION_PID_TYPE_CLC:
            launches.append(-(-m // tile[0]) * n_clusters * split)
    launched = sum(launches) if merged else max(launches, default=0)
    return launched <= TCGEN05_CLC_MAX_GRID_CLUSTERS


def _normalize_region_m_pair(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """Clamp or refuse an M-paired ``block_m=512`` sample on a materialized
    GEMM launch whose schedule or tile does not admit it: only a persistent
    two-CTA launch over whole 512-row M tiles at ``block_n=256``
    (``smem.region_m_pair_eligible``) runs M-paired tiles.  A flat launch is
    checked again by ``_clamp_flat_region_overshoot``; repairing ineligible
    two-CTA samples (e.g. ``512x128`` or a flat-inherited root) here keeps
    them on the two-CTA region schedule at ``block_m=256`` instead of
    dropping the whole launch back to flat."""
    if not state.materialized_matmul_block_ids:
        return
    blocks = config.get("block_sizes")
    if not isinstance(blocks, list):
        return
    m_pair = 2 * TCGEN05_TWO_CTA_BLOCK_M
    pid_types = surface._region_pid_types(state, config)
    cluster_n = config.get("tcgen05_cluster_n", 1)
    merged = config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True
    two_cta = (
        config.get(TCGEN05_CTA_GROUP_CONFIG_KEY) == "two"
        and config.get("tcgen05_cluster_m", 1) == 2
        and (cluster_n == 1 or (cluster_n == 2 and not merged))
    )
    for region, axes in enumerate(state.materialized_matmul_block_ids):
        indices = [facts._config_block_index(state, axis) for axis in axes]
        if any(index is None or index >= len(blocks) for index in indices):
            continue
        mi, ni, _ki = (cast("int", index) for index in indices)
        bm, bn = blocks[mi], blocks[ni]
        if bm != m_pair:
            continue
        stored_bn = _stored_block_n(config, bn) if type(bn) is int else bn
        pairs = [
            pair for pair in state.epilogue_fanout_plans if pair.block_ids == axes[:2]
        ]
        eligible = (
            two_cta
            and pid_types[region] != "flat"
            and type(bn) is int
            and type(stored_bn) is int
            and smem.region_m_pair_eligible(
                state,
                config,
                region,
                bm=m_pair,
                bn=bn,
                stored_bn=stored_bn,
                has_fanout=bool(pairs),
            )
        )
        if eligible:
            continue
        if fix_invalid:
            blocks[mi] = TCGEN05_TWO_CTA_BLOCK_M
        else:
            raise InvalidConfig(
                "block_m=512 (tcgen05 M-paired tiles) on a materialized GEMM "
                "launch requires the plain 16-bit persistent two-CTA schedule "
                "(tcgen05_cta_group='two', tcgen05_cluster_m=2, "
                "tcgen05_cluster_n=1 (or 2 when unmerged), block_n=256, tcgen05_tile_n=0, whole "
                "512-row M tiles and a TMA-legal output)"
            )


def _normalize_region_launches(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``tcgen05_region_pid_types`` and the clusters of an ordered chain.

    The knob names the pid type of each GEMM launch of a flat barrier
    chain and has two subjects, the complete region schedules of its
    persistent launches with proved per-region budgets: the two-CTA
    schedule (``tcgen05_cta_group="two"``, ``tcgen05_cluster_m=2``) and the
    one-CTA schedule (``tcgen05_cta_group="auto"``, no cluster) of the
    narrow tiles no CTA pair runs (``smem._materialized_one_cta_stage_limits``,
    whose budgets bound every launch's ring here: the one-CTA schedule has
    no ``tcgen05_cta_group="two"`` validation to bound them).  All-``inherit``
    is the implicit default.  A chain has no other clustered schedule --
    its flat launches refuse clusters at codegen -- so a cluster beside
    anything else is repaired to one CTA (search) or refused (explicit
    configs).
    """
    key = TCGEN05_REGION_PID_TYPES_CONFIG_KEY
    count = len(state.materialized_matmul_block_ids)
    values = config.get(key)
    well_formed = (
        isinstance(values, list)
        and len(values) == count
        and all(value in TCGEN05_REGION_PID_TYPE_CHOICES for value in values)
    )
    if (
        well_formed
        and TCGEN05_REGION_PID_TYPE_CLC in cast("list[object]", values)
        and not _region_clc_supported(state, config)
    ):
        # The hardware tile scheduler deals the two-CTA region schedule's
        # pairs of plain GEMM launches; the one-CTA schedule and launches with
        # epilogue operands keep the static sweep.
        if not fix_invalid:
            raise InvalidConfig(
                f"{key}={TCGEN05_REGION_PID_TYPE_CLC!r} runs plain GEMM launches "
                "(no auxiliary epilogue operands, one output, no batch) on the "
                "two-CTA region schedule (tcgen05_cta_group='two', "
                "tcgen05_cluster_m=2), at most "
                f"{TCGEN05_CLC_MAX_GRID_CLUSTERS} clusters a launch"
            )
        values = [
            "persistent_interleaved" if value == TCGEN05_REGION_PID_TYPE_CLC else value
            for value in cast("list[object]", values)
        ]
        config[key] = values
    if values is None or (
        well_formed
        and all(
            value == TCGEN05_REGION_PID_TYPE_INHERIT
            for value in cast("list[object]", values)
        )
    ):
        config.pop(key, None)
    elif (
        well_formed
        and config.get("pid_type") == "flat"
        and surface.region_pid_type_choices(state) is not None
        and (
            smem._materialized_paired_stage_limits(state, config) is not None
            or smem._materialized_one_cta_stage_limits(state, config) is not None
        )
    ):
        pass
    elif fix_invalid:
        config.pop(key, None)
    else:
        raise InvalidConfig(
            f"{key}={values!r} requires one entry per GEMM launch of an "
            "ordered hl.barrier() chain, with proved per-region budgets "
            "for its persistent launches under the two-CTA schedule "
            "(tcgen05_cta_group='two', tcgen05_cluster_m=2, "
            "tcgen05_cluster_n=1) or the one-CTA schedule "
            "(tcgen05_cta_group='auto', no cluster, whole tiles of the "
            "one-CTA pipeline), each the role-local static persistent pipeline"
        )
    one_cta_limits = smem._materialized_one_cta_stage_limits(state, config)
    if one_cta_limits is not None:
        counts = config.get("tcgen05_region_ab_stages", [0] * count)
        assert isinstance(counts, list)
        effective = [entry or config.get("tcgen05_ab_stages", 2) for entry in counts]
        if not all(
            type(depth) is int and 1 <= depth <= limit
            for depth, limit in zip(effective, one_cta_limits, strict=True)
        ):
            if not fix_invalid:
                raise InvalidConfig(
                    "the one-CTA region pipelines exceed their complete "
                    f"per-region SMEM budgets (maximum AB stages: {one_cta_limits})"
                )
            config["tcgen05_region_ab_stages"] = [
                max(1, min(cast("int", depth), limit))
                for depth, limit in zip(effective, one_cta_limits, strict=True)
            ]
    if not state.region_pid_type_search_enabled:
        return
    if (
        config.get("tcgen05_cluster_m", 1) == 1
        and config.get("tcgen05_cluster_n", 1) == 1
    ) or smem._materialized_paired_stage_limits(state, config) is not None:
        return
    if fix_invalid:
        config["tcgen05_cluster_m"] = 1
        config["tcgen05_cluster_n"] = 1
        config[TCGEN05_CTA_GROUP_CONFIG_KEY] = "auto"
        config.pop(key, None)
        return
    raise InvalidConfig(
        "an ordered hl.barrier() chain runs clustered GEMM launches only as "
        f"the two-CTA region schedule ({key}=persistent_*, "
        "tcgen05_cta_group='two', tcgen05_cluster_m=2)"
    )


def _normalize_region_merge(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``tcgen05_merge_roots``: the GEMM launches of independent roots as one.

    The merged launch shares the first root's pipeline, so every launch
    takes its tile sizes (within every root's block-size range), its ring
    depths and its persistent pid type (``persistent_blocked`` when the
    first launch is flat), on a region schedule persistent region launches
    run: the one-CTA schedule, whose narrow tiles no CTA pair runs, where
    the config names it (``tcgen05_cta_group="auto"``, no cluster) and the
    tied launches fit it (``smem._materialized_one_cta_stage_limits``),
    else the two-CTA schedule (``tcgen05_cta_group="two"``,
    ``tcgen05_cluster_m=2``).  Runs before ``_normalize_region_launches``,
    which then proves the per-region budgets of the tied launches.  A given
    value another root contradicts is repaired, or raises without
    ``fix_invalid``.
    """
    key = TCGEN05_MERGE_ROOTS_CONFIG_KEY
    value = config.get(key)
    if value is not True:
        return
    axes = state.materialized_matmul_block_ids
    if not state.region_merge_search_enabled or len(axes) < 2:
        if fix_invalid:
            config[key] = False
            return
        raise InvalidConfig(
            f"{key}=True requires a kernel whose top-level loops are two or "
            "more mergeable GEMM launches"
        )
    count = len(axes)
    lookup = state.config_spec.block_sizes
    for position in range(3):
        blocks = [lookup.block_id_lookup(triple[position]) for triple in axes]
        if max(block.min_size for block in blocks) > min(
            block.max_size for block in blocks
        ):
            # The roots' ranges for this axis share no size (two block sizes
            # the user registered apart): no tile runs every root.
            if fix_invalid:
                config[key] = False
                return
            raise InvalidConfig(
                f"{key}=True needs one tile size every root's block-size range admits"
            )
    if not fix_invalid and (disagree := _roots_disagree(state, config)):
        raise InvalidConfig(
            f"{key}=True runs every root on the first root's launch; "
            f"the roots disagree in {', '.join(disagree)}"
        )
    pid_key = TCGEN05_REGION_PID_TYPES_CONFIG_KEY
    pid_types = config.get(pid_key)
    first = (
        pid_types[0]
        if isinstance(pid_types, list)
        and len(pid_types) == count
        and pid_types[0] in TCGEN05_REGION_PID_TYPE_CHOICES
        and pid_types[0] != TCGEN05_REGION_PID_TYPE_INHERIT
        else "persistent_blocked"
    )
    config[pid_key] = [first] * count
    for kind in ("ab", "c"):
        stages = config.get(f"tcgen05_region_{kind}_stages")
        if isinstance(stages, list) and len(stages) == count:
            config[f"tcgen05_region_{kind}_stages"] = [stages[0]] * count
    block_sizes = config.get("block_sizes")
    if isinstance(block_sizes, list):
        for position, block_id in enumerate(axes[0]):
            index = facts._config_block_index(state, block_id)
            if index is None or index >= len(block_sizes):
                continue
            size = block_sizes[index]
            if not isinstance(size, int) or isinstance(size, bool):
                continue
            triples = [triple[position] for triple in axes]
            low = max(lookup.block_id_lookup(bid).min_size for bid in triples)
            high = min(lookup.block_id_lookup(bid).max_size for bid in triples)
            size = min(max(size, low), high)
            for bid in triples:
                other = facts._config_block_index(state, bid)
                if other is not None and other < len(block_sizes):
                    block_sizes[other] = size
    if not (
        config.get(TCGEN05_CTA_GROUP_CONFIG_KEY, "auto") != "two"
        and config.get("tcgen05_cluster_m", 1) == 1
        and config.get("tcgen05_cluster_n", 1) == 1
        and smem._materialized_one_cta_stage_limits(state, config) is not None
    ):
        config["tcgen05_cluster_m"] = 2
        config["tcgen05_cluster_n"] = 1
        config[TCGEN05_CTA_GROUP_CONFIG_KEY] = "two"
    if state.region_phase_deps:
        # Dependent merged launches synchronize a single 4-warp epilogue group
        # and gate only the A/B TMA warp; disallow multi-group epilogues,
        # C-input/aux-TMA epilogue loaders, and cp.async A producers.
        for dep_key, expected in (
            (TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY, 1),
            (TCGEN05_AUX_LOAD_MODE_CONFIG_KEY, TCGEN05_AUX_LOAD_MODE_SIMT),
            (TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY, 0),
            (TCGEN05_WARP_SPEC_STORE_WARPS_KEY, 0),
            ("tcgen05_cp_async_a", False),
        ):
            cur = config.get(dep_key, expected)
            if cur != expected:
                if fix_invalid:
                    config[dep_key] = expected
                else:
                    raise InvalidConfig(
                        f"{key}=True with inter-phase dependencies requires "
                        f"{dep_key}={expected!r} (got {cur!r})"
                    )


def _normalize_region_aligned_n(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``tcgen05_tile_n`` on a kernel of independent GEMM roots: the
    aligned-N family on their merged launch (``tcgen05_merge_roots``), every
    root on the family's tile at the physical width
    (``facts.merged_aligned_n_config``) proving its own plan
    (``facts.merged_aligned_n_plans``), the AB ring the deepest every
    root's plan fits.  Runs after ``_normalize_region_merge``, which tied
    the roots' tiles.  Separate launches of the roots take power-of-two
    tiles.  A config outside is refused, or repaired to ``tcgen05_tile_n=0``."""
    width = config.get(TILE_N_KEY, 0)
    count = len(state.materialized_matmul_block_ids)
    if not count or type(width) is not int or width == 0:
        return
    reason = None
    tile = _merged_tile(state, config)
    explicit_one_cta = (
        config.get("tcgen05_cluster_m", 1) == 1
        and config.get(TCGEN05_CTA_GROUP_CONFIG_KEY, "auto") != "two"
    )
    one_cta = explicit_one_cta or (
        fix_invalid
        and width in facts.region_one_cta_aligned_n_widths(state)
        and width not in facts.region_aligned_n_widths(state)
    )
    edge_bm = (
        (
            tile[0]
            if explicit_one_cta
            and tile is not None
            and tile[0] in ONE_CTA_ALIGNED_N_BLOCK_MS
            else TCGEN05_ONE_CTA_MIN_BLOCK_M
        )
        if one_cta
        else TCGEN05_TWO_CTA_BLOCK_M
    )
    if config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is not True:
        reason = "their merged launch (tcgen05_merge_roots=True)"
    elif not facts.merged_root_edges_uniform(
        state.materialized_matmul_shapes, edge_bm, width
    ):
        reason = (
            "every root to end its N axis in a partial tile of the width, or "
            "none of them to (one merged kernel for every root)"
        )
    else:
        if fix_invalid:
            if one_cta:
                view = facts._matmul_config_view(state, config, region=0)
                sampled_bk = view[0][view[3]] if view is not None else None
                bk = (
                    sampled_bk
                    if isinstance(sampled_bk, int)
                    and sampled_bk in ONE_CTA_ALIGNED_N_BLOCK_KS
                    else DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K
                )
                trial = facts.merged_one_cta_aligned_n_config(
                    state, config, width, block_m=edge_bm, block_k=bk
                )
            else:
                trial = facts.merged_aligned_n_config(state, config, width)
        else:
            trial = config
        plans = facts.merged_aligned_n_plans(state, trial)
        if plans is None:
            reason = (
                "every root's aligned-N plan (dense_aligned_n_plan) on the "
                "256-row CTA pair or one-CTA tile behind the power-of-two carrier"
            )
        elif fix_invalid:
            config.update(trial)
            depth = min(plan.max_ab_stages for plan in plans)
            stages = config.get("tcgen05_region_ab_stages")
            sampled = (
                stages[0]
                if isinstance(stages, list) and stages and type(stages[0]) is int
                else 0
            )
            config["tcgen05_region_ab_stages"] = [
                min(sampled, depth) if sampled > 0 else depth
            ] * count
    if reason is None:
        return
    if not fix_invalid:
        raise InvalidConfig(f"{TILE_N_KEY} on independent GEMM roots requires {reason}")
    config[TILE_N_KEY] = 0


def _region_split_k_refusal(
    state: CuteTcgen05Config, config: dict[str, object], region: int, split: int
) -> str | None:
    """Why GEMM launch ``region`` cannot split its K ``split`` ways into
    persistent scheduler units (``tcgen05_region_split_k``), or ``None``:
    the persistent split's envelope (``_persistent_split_k_refusal``) judged
    on the launch's own config (``facts.region_launch_config``) and facts.
    The launch runs the persistent region pipeline (its own launch or the
    merged one, on the static schedulers or the CLC schedule) over a plain
    unbatched GEMM of whole tiles whose epilogue reads the accumulator alone
    into a TMA store, with at least ``split`` K tiles on one accumulator per
    CTA."""
    key = TCGEN05_REGION_SPLIT_K_CONFIG_KEY
    reason = f"{key}[{region}]={split} needs "
    if state.region_is_k_parts(region):
        return reason + "a single-K-loop GEMM (not sequential K-parts)"
    if config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True and state.region_phase_deps:
        return reason + "independent merged roots (no inter-phase dependencies)"
    launch = facts.region_launch_config(state, config, region)
    if launch.get("pid_type") not in (
        "persistent_blocked",
        "persistent_interleaved",
    ) or launch.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY, "static_persistent") not in (
        "static_persistent",
        "clc_persistent",
    ):
        return reason + (
            "the persistent region pipeline (tcgen05_region_pid_types "
            "persistent_blocked, persistent_interleaved or persistent_clc)"
        )
    if (
        launch.get(TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY, 1) != 1
        or launch.get(TCGEN05_EPI_ROUND_SUBTILES_CONFIG_KEY, 1) != 1
        or launch.get(TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY, 1) != 1
        or any(
            launch.get(warps, 0) != 0
            for warps in (
                TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY,
                TCGEN05_WARP_SPEC_STORE_WARPS_KEY,
            )
        )
        or launch.get("tcgen05_cluster_n", 1) != 1
        or launch.get("num_sm_multiplier", 1) != 1
    ):
        # The keys of ``_persistent_split_k_refusal``'s envelope the region
        # launch carries: the exchange runs on one epilogue warp group that
        # stores one subtile a round, and a reducer waits on producers of
        # co-resident CTAs only.
        return reason + (
            "one epilogue warp group storing one subtile a round, one A/B-load "
            "warp, no C-input or store warp, tcgen05_cluster_n=1 and a grid of "
            "co-resident CTAs (num_sm_multiplier=1)"
        )
    pipeline = (
        state.materialized_pipeline_facts[region]
        if region < len(state.materialized_pipeline_facts)
        else None
    )
    batches = state.materialized_matmul_batches
    has_passthrough = state.materialized_matmul_has_leading_passthrough
    if (
        pipeline is None
        or pipeline.has_auxiliary_loads
        or (region < len(batches) and batches[region] != 1)
        or (region < len(has_passthrough) and has_passthrough[region])
        or region >= len(state.materialized_output_tma_legal)
        or not state.materialized_output_tma_legal[region]
        or launch.get(TILE_N_KEY, 0)
    ):
        return reason + (
            "a plain unbatched GEMM whose epilogue reads the accumulator "
            "alone into the TMA store, on a power-of-two tile"
        )
    view = facts._matmul_config_view(state, launch, region=region)
    if view is None:
        return reason + "static tile sizes"
    blocks, m_index, n_index, k_index = view
    bm, bn, bk = blocks[m_index], blocks[n_index], blocks[k_index]
    m, n, k = state.materialized_matmul_shapes[region]
    if not (
        type(bm) is int
        and type(bn) is int
        and type(bk) is int
        and m % bm == 0
        and n % bn == 0
        and k % bk == 0
        and k // bk >= split
    ):
        return reason + f"whole tiles and at least {split} K tiles"
    # Under tcgen05_merge_roots, any sibling root with a partial tile clears
    # tcgen05_static_full_tiles for the whole merged launch (cute_mma.py).
    if config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True and any(
        sm % bm != 0 or sn % bn != 0 or sk % bk != 0
        for sm, sn, sk in state.materialized_matmul_shapes
    ):
        return reason + "whole tiles across every root of a merged launch"
    cluster_m = 2 if launch.get("tcgen05_cluster_m", 1) == 2 else 1
    if bm > 128 * cluster_m:
        return reason + "one accumulator per tile (block_m at most 128 per CTA)"
    # Under CLC, progress relies on Blackwell's in-order hardware cluster
    # hand-out (all producers precede all reducers in unit order) together
    # with keeping the split root's reducer count (one per output tile)
    # strictly below the launch's resident clusters (reserved-adjusted
    # ``config_spec.num_sm // cluster_m``) so reducers cannot fill every SM.
    if launch.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY) == "clc_persistent" and (
        m // bm
    ) * (n // bn) >= max(1, state.config_spec.num_sm // cluster_m):
        return reason + (
            "fewer output tiles than resident clusters under persistent_clc "
            "(each output tile has one waiting reducer)"
        )
    return None


def _normalize_region_split_k(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``tcgen05_region_split_k``: one K split count per GEMM launch of
    independent roots, each launch's entry judged by
    ``_region_split_k_refusal`` (1 keeps its K loop whole).  Runs after
    ``_check_region_merge``, which settled the launches.  A merged launch
    (``tcgen05_merge_roots``) splits one root at most, the root of the
    longest K among the split ones: the launcher holds one split workspace
    a launch (``merged_roots.merge_stage_sources``).  On the CLC schedule
    the split units have to fit grid z, one cluster each
    (``_region_clc_supported``), or every entry goes back to 1.  A refused
    entry is repaired to 1, or raises without ``fix_invalid``; a list of
    ones is dropped."""
    key = TCGEN05_REGION_SPLIT_K_CONFIG_KEY
    values = config.get(key)
    if values is None:
        return
    count = len(state.materialized_matmul_block_ids)
    choices = surface.region_split_k_choices(state)
    if not (
        isinstance(values, list)
        and len(values) == count
        and all(type(value) is int and value in choices for value in values)
    ):
        if not fix_invalid:
            raise InvalidConfig(
                f"{key} requires one entry of {choices} per GEMM launch of "
                "independent roots"
            )
        config.pop(key)
        return
    values = list(values)
    for region, split in enumerate(values):
        if split <= 1:
            continue
        reason = _region_split_k_refusal(state, config, region, split)
        if reason is None:
            continue
        if not fix_invalid:
            raise InvalidConfig(reason)
        values[region] = 1
    split_roots = [region for region, split in enumerate(values) if split > 1]
    if config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True and len(split_roots) > 1:
        if not fix_invalid:
            raise InvalidConfig(
                f"{key} splits at most one root of a merged launch "
                "(tcgen05_merge_roots; one split workspace a launch)"
            )
        shapes = state.materialized_matmul_shapes
        kept = max(split_roots, key=lambda region: shapes[region][2])
        values = [split if region == kept else 1 for region, split in enumerate(values)]
    if (
        any(value > 1 for value in values)
        and TCGEN05_REGION_PID_TYPE_CLC in surface._region_pid_types(state, config)
        and not _region_clc_supported(state, config, values)
    ):
        # A CLC launch starts one cluster per unit, past grid z here (its
        # unsplit tiles fit: ``_normalize_region_launches`` checked them).
        if not fix_invalid:
            raise InvalidConfig(
                f"{key}={values} starts more CLC clusters than grid z holds "
                f"({TCGEN05_CLC_MAX_GRID_CLUSTERS})"
            )
        values = [1] * count
    if all(value == 1 for value in values):
        config.pop(key)
    else:
        config[key] = values


def _roots_disagree(state: CuteTcgen05Config, config: dict[str, object]) -> list[str]:
    """The per-root keys whose given values differ between the roots."""
    count = len(state.materialized_matmul_block_ids)
    names = [
        name
        for name in (
            TCGEN05_REGION_PID_TYPES_CONFIG_KEY,
            "tcgen05_region_ab_stages",
            "tcgen05_region_c_stages",
        )
        if isinstance(values := config.get(name), list)
        and len(values) == count
        and len({repr(value) for value in values}) > 1
    ]
    if not _roots_share_tile(state, config):
        names.append("block_sizes")
    return names


def _clamp_flat_region_overshoot(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """A flat launch of an independent GEMM root keeps the planner's M / N
    ceiling: only the persistent region pipeline runs a tile larger than its
    root (``state.region_overshoot_ceilings``), so a root whose launch is
    flat (``inherit``) takes its block sizes back under that ceiling."""
    ceilings = state.region_overshoot_ceilings
    block_sizes = config.get("block_sizes")
    if not ceilings or not isinstance(block_sizes, list):
        return
    pid_types = config.get(TCGEN05_REGION_PID_TYPES_CONFIG_KEY)
    for region, axes in enumerate(state.materialized_matmul_block_ids):
        if (
            isinstance(pid_types, list)
            and region < len(pid_types)
            and pid_types[region] != TCGEN05_REGION_PID_TYPE_INHERIT
        ):
            continue
        for block_id in axes[:2]:
            ceiling = ceilings.get(block_id)
            index = facts._config_block_index(state, block_id)
            if ceiling is None or index is None or index >= len(block_sizes):
                continue
            size = block_sizes[index]
            if not isinstance(size, int) or isinstance(size, bool) or size <= ceiling:
                continue
            if not fix_invalid:
                raise InvalidConfig(
                    f"block size {size} exceeds the flat launch's ceiling {ceiling}: "
                    "only the persistent region pipeline runs a tile larger than "
                    "its GEMM"
                )
            block_sizes[index] = ceiling


def _merged_tile(
    state: CuteTcgen05Config, config: dict[str, object]
) -> tuple[int, int] | None:
    """The first root's ``(bm, bn)``, which ``_normalize_region_merge``
    gave every root."""
    block_sizes = config.get("block_sizes")
    if not isinstance(block_sizes, list):
        return None
    sizes: list[int] = []
    for block_id in state.materialized_matmul_block_ids[0][:2]:
        index = facts._config_block_index(state, block_id)
        if index is None or index >= len(block_sizes):
            return None
        size = block_sizes[index]
        if not isinstance(size, int) or isinstance(size, bool):
            return None
        sizes.append(size)
    return sizes[0], sizes[1]


def _check_region_merge(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """A merged launch needs, after ``_normalize_region_launches`` proved (or
    dropped) the region schedule, every GEMM launch persistent on the tied
    tile sizes and ring depths (a per-region budget clamp may have split
    them), and when ``tcgen05_tile_n`` is set, the roots' edge tiles alike
    on that physical tile (``facts.merged_root_edges_uniform``)."""
    key = TCGEN05_MERGE_ROOTS_CONFIG_KEY
    if config.get(key) is not True:
        return
    count = len(state.materialized_matmul_block_ids)
    pid_types = config.get(TCGEN05_REGION_PID_TYPES_CONFIG_KEY)
    problem = None
    if not (
        isinstance(pid_types, list)
        and all(value != TCGEN05_REGION_PID_TYPE_INHERIT for value in pid_types)
    ):
        problem = (
            "a persistent region schedule (two-CTA or one-CTA), with proved "
            "per-region budgets, for every GEMM launch"
        )
    elif any(
        isinstance(stages, list) and len(stages) == count and len(set(stages)) > 1
        for stages in (
            config.get("tcgen05_region_ab_stages"),
            config.get("tcgen05_region_c_stages"),
        )
    ) or not _roots_share_tile(state, config):
        problem = "one tile shape and one ring depth for every GEMM launch"
    elif (
        config.get(TILE_N_KEY)
        and (tile := _merged_tile(state, config)) is not None
        and not facts.merged_root_edges_uniform(
            state.materialized_matmul_shapes,
            tile[0],
            _stored_block_n(config, tile[1]),
        )
    ):
        problem = (
            "every root to end its M axis, and its N axis, in a partial tile on "
            "the merged tile, or none of them to"
        )
    if problem is None:
        return
    if fix_invalid:
        config[key] = False
        return
    raise InvalidConfig(f"{key}=True requires {problem}")


def _merged_root_decodes(
    state: CuteTcgen05Config, config: dict[str, object]
) -> list[tuple[int, int, int]] | None:
    """Per root ``(l2_groupings index, decode rank, tile count of the grouped
    axis)``: the facts its program-id decode renders from, or None when one is
    not static.

    ``L2GroupingProgramIDs`` groups the first PID axis in the root loop's
    order (``loop_orders``; the batch axis leads a rank-3 root), so the tile
    count is that axis' extent over its block size; a batched root runs one
    batch per tile (``materialized_matmul_batches``), whether its batch tile
    is a config block size or fixed (``block_size=[1, None, None]``, which has
    no config entry).
    """
    spec = state.config_spec
    groupings_spec = spec.l2_groupings
    orders_spec = spec.loop_orders
    orders = config.get("loop_orders")
    block_sizes = config.get("block_sizes")
    if not isinstance(block_sizes, list):
        return None
    decodes: list[tuple[int, int, int]] = []
    for region, (m_id, n_id, _k_id) in enumerate(state.materialized_matmul_block_ids):
        if m_id not in groupings_spec.valid_block_ids():
            return None
        index = groupings_spec.block_id_to_index(m_id)
        dims = list(groupings_spec[index].block_ids)
        order = list(range(len(dims)))
        if (
            isinstance(orders, list)
            and m_id in orders_spec.valid_block_ids()
            and orders_spec.block_id_to_index(m_id) < len(orders)
        ):
            order = list(orders[orders_spec.block_id_to_index(m_id)])
        axis = dims[order[0]]
        m, n, _k = state.materialized_matmul_shapes[region]
        if axis not in (m_id, n_id):
            batch = state.materialized_matmul_batches[region]
            if batch <= 0:
                return None
            decodes.append((index, len(dims), batch))
            continue
        position = facts._config_block_index(state, axis)
        if position is None or position >= len(block_sizes):
            return None
        size = block_sizes[position]
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            return None
        decodes.append((index, len(dims), -(-(m if axis == m_id else n) // size)))
    return decodes


def _merged_root_decode_form(rank: int, tiles: int, grouping: int) -> str:
    """The statements a root's tile decode hoists to the kernel's top level.

    ``merged_roots`` merges the root kernels statement by statement, so their
    top-level setups must match, and ``_split_tcgen05_invariant_setup`` hoists
    every decode statement that reads no per-tile name.  A grouping of 1
    renders the flat decode; above 1, ``L2GroupingProgramIDs``' group size is a
    constant when the grouping divides the tile count below it (full groups),
    ``num_pid_m`` when one group holds every tile, and a ``min`` over the
    per-tile ``first_pid_m`` otherwise (a partial last group, which stays in
    the tile loop).  A matrix root hoists ``num_pid_m`` only where the group
    size reads it, so full and partial groups hoist alike and one group adds
    a statement; a rank-3 root always hoists ``num_pid_m`` (its inner 2-D
    slice reads it), so full groups and one group hoist alike and a partial
    last group one statement fewer.
    """
    if grouping == 1:
        return "flat"
    partial = tiles > grouping and tiles % grouping != 0
    if rank == 2:
        return "one_group" if tiles <= grouping else "grouped"
    return "partial" if partial else "grouped"


def _normalize_merged_root_rasters(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """A merged launch (``tcgen05_merge_roots``) renders every root's tile
    decode alike and walks one concatenated tile list with the plain static
    persistent scheduler, so (repaired, or raising without ``fix_invalid``):

    - ``tcgen05_l2_swizzle_size`` is 1: the swizzled scheduler has no static
      problem shape for the concatenated walk ("role scheduler without a
      static problem shape").
    - The roots' ``loop_orders`` put M and N in one order: each root's host
      wrapper assigns its M and N block sizes in its loop order, so roots in
      different orders render different host statements ("the roots differ
      in a host statement"); a batch axis has no host statement.  A root
      whose M/N order differs from most roots' (the first root's on a tie)
      swaps its own M and N loop positions.
    - The roots' ``l2_groupings`` render one decode form
      (``_merged_root_decode_form``; a mix is "the roots differ in kernel
      structure").  A root at 1 takes the grouping that holds all the tiles of
      its grouped axis in one group (the power of two at or above their count,
      at least 2), whose grouped decode visits the tiles in the flat decode's
      order, so where that unifies the forms the repaired config computes what
      the sample asked for.  Otherwise (forms that still differ, or a root
      whose tiles one grouping cannot hold) every root takes 1.
    """
    key = TCGEN05_MERGE_ROOTS_CONFIG_KEY
    if config.get(key) is not True:
        return
    swizzle = config.get(TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY, 1)
    if swizzle != 1:
        if not fix_invalid:
            raise InvalidConfig(
                f"{key}=True walks the merged tiles with the plain static "
                f"persistent scheduler: {TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY} must "
                f"be 1, got {swizzle!r}"
            )
        config[TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY] = 1
    orders_spec = state.config_spec.loop_orders
    orders = config.get("loop_orders")
    roots = [
        (orders_spec.block_id_to_index(m_id), m_id, n_id)
        for m_id, n_id, _k_id in state.materialized_matmul_block_ids
        if m_id in orders_spec.valid_block_ids()
    ]
    if isinstance(orders, list) and all(entry < len(orders) for entry, _m, _n in roots):
        # The axes in the order the host assigns their block sizes: M and N.
        # A batch axis runs one batch per tile, and a unit block size gets
        # no host statement, so where the batch sits does not matter.
        hosts = [
            tuple(
                "m" if orders_spec[entry].block_ids[dim] == m_id else "n"
                for dim in orders[entry]
                if orders_spec[entry].block_ids[dim] in (m_id, n_id)
            )
            for entry, m_id, n_id in roots
        ]
        if len(set(hosts)) > 1:
            if not fix_invalid:
                raise InvalidConfig(
                    f"{key}=True renders every root's host code alike: "
                    f"loop_orders {[orders[e] for e, _m, _n in roots]} assign "
                    f"the roots' block sizes in different orders"
                )
            keep = max(hosts, key=hosts.count)
            repaired_orders = list(orders)
            for (entry, m_id, n_id), host in zip(roots, hosts, strict=True):
                if host == keep:
                    continue
                # The root's own M and N loop positions, in the kept order.
                dims = list(orders_spec[entry].block_ids)
                order = list(orders[entry])
                slots = [i for i, dim in enumerate(order) if dims[dim] in (m_id, n_id)]
                for slot, label in zip(slots, keep, strict=True):
                    order[slot] = dims.index(m_id if label == "m" else n_id)
                repaired_orders[entry] = order
            config["loop_orders"] = repaired_orders
    groupings = config.get("l2_groupings")
    decodes = _merged_root_decodes(state, config)
    if (
        decodes is None
        or len({rank for _index, rank, _tiles in decodes}) > 1
        or not isinstance(groupings, list)
        or any(index >= len(groupings) for index, _rank, _tiles in decodes)
        or not all(type(value) is int and value >= 1 for value in groupings)
    ):
        return
    forms = [
        _merged_root_decode_form(rank, tiles, groupings[index])
        for index, rank, tiles in decodes
    ]
    if len(set(forms)) <= 1:
        return
    if not fix_invalid:
        raise InvalidConfig(
            f"{key}=True renders every root's tile decode alike: l2_groupings "
            f"{groupings} render {', '.join(forms)} decodes"
        )
    spec = state.config_spec
    largest = spec.l2_groupings[0]._fragment(spec).high
    repaired = list(groupings)
    for (index, _rank, tiles), form in zip(decodes, forms, strict=True):
        if form == "flat":
            repaired[index] = max(2, 1 << (tiles - 1).bit_length())
    forms = [
        _merged_root_decode_form(rank, tiles, repaired[index])
        for index, rank, tiles in decodes
    ]
    if len(set(forms)) > 1 or max(repaired) > largest:
        repaired = [1] * len(groupings)
    config["l2_groupings"] = repaired


def _roots_share_tile(state: CuteTcgen05Config, config: dict[str, object]) -> bool:
    """Every root's block sizes equal the first root's."""
    block_sizes = config.get("block_sizes")
    if not isinstance(block_sizes, list):
        return True
    sizes = set()
    for axes in state.materialized_matmul_block_ids:
        indices = [facts._config_block_index(state, block_id) for block_id in axes]
        sizes.add(
            tuple(
                block_sizes[index]
                if index is not None and index < len(block_sizes)
                else None
                for index in indices
            )
        )
    return len(sizes) == 1


def _normalize_warp_mma_k_split(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    k: int,
    tile: tuple[object, object],
    bk: object,
    dtype: torch.dtype,
    fix_invalid: bool,
) -> None:
    """``cute_warp_mma_k_split`` on the register-MMA tile ``config`` names,
    once the tile itself is one the family runs
    (``warp_mma_k_split_reason``): refused, or under ``fix_invalid`` taken
    down to the largest split below it that the tile runs (1 runs on every
    tile)."""
    requested = config.get(WARP_MMA_K_SPLIT_KEY, WARP_MMA_DEFAULT_K_SPLIT)
    if requested == WARP_MMA_DEFAULT_K_SPLIT and type(requested) is int:
        return
    bm, bn = tile
    warps = config.get(WARP_MMA_WARPS_KEY, WARP_MMA_DEFAULT_WARPS)
    stages = config.get(WARP_MMA_STAGES_KEY, WARP_MMA_DEFAULT_STAGES)

    def reason(k_split: object) -> str | None:
        if any(
            type(value) is not int for value in (bm, bn, bk, warps, stages, k_split)
        ):
            return f"{WARP_MMA_K_SPLIT_KEY} and the tile it splits must be integers"
        return warp_mma_k_split_reason(
            k=k,
            bm=cast("int", bm),
            bn=cast("int", bn),
            bk=cast("int", bk),
            warps=cast("int", warps),
            k_split=cast("int", k_split),
            dtype=dtype,
            stages=cast("int", stages),
            whole_m=facts._warp_mma_whole_m(state),
        )

    refusal = reason(requested)
    if refusal is None:
        return
    if not fix_invalid:
        raise InvalidConfig(
            f"{WARP_MMA_FAMILY_KEY}={MATMUL_FAMILY_WARP_MMA!r}: {refusal}"
        )
    config[WARP_MMA_K_SPLIT_KEY] = next(
        (
            choice
            for choice in sorted(WARP_MMA_K_SPLIT_CHOICES, reverse=True)
            if type(requested) is int and choice < requested and reason(choice) is None
        ),
        WARP_MMA_DEFAULT_K_SPLIT,
    )


def _pin_warp_mma_inert_knobs(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """Pin every knob the register-MMA body ignores to its default so equal
    kernels share one autotune identity: the tcgen05 pipeline knobs, the
    rasterization knobs of the (replaced) Helion grid, the per-block thread /
    vector / lane-layout knobs, the indexing choice and the occupancy hint.

    The operand L2 policies stay where the family's packets can carry them
    (hinted ``cp.async``, which needs a disassembler for its SASS check:
    ``cutedsl_compat.hinted_cp_async_available``)."""
    search_fragments = surface.optional_fragments(state, for_search=True)
    hinted_packets = hinted_cp_async_available()
    for key, fragment in search_fragments.items():
        if key in (
            WARP_MMA_FAMILY_KEY,
            WARP_MMA_WARPS_KEY,
            WARP_MMA_STAGES_KEY,
            WARP_MMA_AUX_LOAD_KEY,
            WARP_MMA_K_SPLIT_KEY,
            "cute_pdl",
        ):
            # The family's own knobs, and the dependent launch it honors.
            continue
        if (
            key in TCGEN05_L2_POLICY_CONFIG_KEYS
            and hinted_packets
            # (a GEMM of one row: the family's A packets are predicated per
            # lane and take no hint, ``surface.operand_l2_policy_search_keys``)
            and not (state.single_row_gemm and key == TCGEN05_L2_POLICY_A_CONFIG_KEY)
        ):
            continue
        if key in config:
            config[key] = fragment.default()
    # A policy that no config of this kernel may name (a grouped bind, an
    # operand prologue: ``surface.operand_l2_policy_admitted``) is refused
    # here as it is for the tcgen05 family, and reset by the fix pass, ahead
    # of the drop below, which would hide it from the later check.
    _normalize_operand_l2_policy(state, config, fix_invalid=fix_invalid)
    for key in (
        *TCGEN05_L2_POLICY_CONFIG_KEYS,
        TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY,
        WARP_MMA_AUX_LOAD_KEY,
        WARP_MMA_K_SPLIT_KEY,
    ):
        # Where the family runs alone (a cast operand) the operand L2
        # policies are admitted and are no coordinates of the search
        # (``surface.operand_l2_policy_search_enabled``), and neither are
        # the rounds of the tcgen05 pipeline's launch grid, so normalization
        # fills no default for them: a carried value is dropped, and the
        # config is its plain twin. The family's aux load is no coordinate
        # of a kernel without an aux operand, and is dropped the same way;
        # so is the K split of a body that runs one warp an atom, once
        # normalization has refused or reset a split it carried.
        if key not in search_fragments:
            config.pop(key, None)
    for key in (
        # The grouped row-union carrier's coverage coordinates select the
        # tcgen05 lowering of the same dense union; the family lowers it
        # itself, so they are inert here.
        GROUPED_ROW_UNION_KEY,
        GROUPED_ROW_UNION_SCHEDULE_KEY,
        GROUPED_RESIDENT_CTAS_KEY,
        STARTUP_PREFILL_KEY,
    ):
        config.pop(key, None)
    spec = state.config_spec
    if "l2_groupings" in config:
        config["l2_groupings"] = [1 for _ in spec.l2_groupings]
    if "loop_orders" in config:
        config["loop_orders"] = [item._fill_missing() for item in spec.loop_orders]
    for key, default in (
        ("num_threads", 0),
        ("cute_vector_widths", 1),
        ("cute_lane_layouts", "blocked"),
        ("indexing", "pointer"),
    ):
        value = config.get(key)
        if isinstance(value, list):
            config[key] = [default for _ in value]
    if "cute_min_blocks_per_mp" in config:
        config["cute_min_blocks_per_mp"] = 0


def _normalize_warp_mma_family(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """Keep the register-MMA family and the tcgen05 tiles mutually legal.

    ``cute_matmul_family="warp_mma"`` needs the admitted problem, a tile
    the family can run (16..64 rows, 8..64 columns, a K chunk of whole
    mma steps dividing K, a warp count tiling the block) and a unit batch
    block; its tcgen05-only knobs are inert and pinned to their defaults
    so equal kernels share one identity.  The tcgen05 family keeps its
    own block floors, which the admitted family's search widened.
    """
    if not state.search_enabled:
        return
    family = config.get(WARP_MMA_FAMILY_KEY)
    if family is not None and family not in MATMUL_FAMILIES:
        if fix_invalid:
            config[WARP_MMA_FAMILY_KEY] = MATMUL_FAMILY_TCGEN05
            family = MATMUL_FAMILY_TCGEN05
        else:
            raise InvalidConfig(
                f"{WARP_MMA_FAMILY_KEY} must be one of {list(MATMUL_FAMILIES)!r}, "
                f"got {family!r}"
            )
    if not state.tcgen05_family_admitted and family != MATMUL_FAMILY_WARP_MMA:
        # (A GEMM of one row keeps the tcgen05 family, ``single_row_gemm``:
        # a provided config that does not name the register-MMA family runs
        # the tcgen05 family's zero-filled tile, ``tcgen05_shape_rejected``,
        # or the SIMT GEMV family it names.)
        # An in-register integer cast operand: TMA packets cannot carry
        # the cast to the tensor core, so the tcgen05 family (explicit or
        # the implied default) cannot run this kernel.
        if not fix_invalid:
            raise InvalidConfig(
                f"{WARP_MMA_FAMILY_KEY}={family or MATMUL_FAMILY_TCGEN05!r} "
                "cannot load this kernel's cast matmul operand (a bare "
                "``.to(bfloat16 | float16)`` of an int16 tile); the "
                f"register-MMA family {MATMUL_FAMILY_WARP_MMA!r} converts "
                "it in registers"
            )
        config[WARP_MMA_FAMILY_KEY] = MATMUL_FAMILY_WARP_MMA
        family = MATMUL_FAMILY_WARP_MMA
    view = facts._matmul_config_view(state, config, writable=True)
    demoted_simt_gemv = False
    if family == MATMUL_FAMILY_SIMT_GEMV:
        extents = state.matmul_compile_time_static_extents
        if (
            not state.simt_gemv_admitted
            or view is None
            or extents is None
            or any(not isinstance(v, int) or v <= 0 for v in extents)
        ):
            if not fix_invalid:
                raise InvalidConfig(
                    f"{WARP_MMA_FAMILY_KEY}={family!r} is not admitted for this kernel"
                )
            config[WARP_MMA_FAMILY_KEY] = MATMUL_FAMILY_TCGEN05
            family = MATMUL_FAMILY_TCGEN05
            demoted_simt_gemv = True
        else:
            e0, e1, k_s = cast("tuple[int, int, int]", extents)
            m_s, n_s = (e1, e0) if state.swap_ab else (e0, e1)
            block_sizes, idx0, idx1, k_index = view
            m_index, n_index = (idx1, idx0) if state.swap_ab else (idx0, idx1)
            bm_s, bn_s, bk_s = (
                block_sizes[m_index],
                block_sizes[n_index],
                block_sizes[k_index],
            )
            want_bm = simt_gemv_bm_for_m(m_s)
            reason_s = (
                simt_gemv_tile_reason(m=m_s, n=n_s, k=k_s, bm=bm_s, bn=bn_s, bk=bk_s)
                if type(bm_s) is int and type(bn_s) is int and type(bk_s) is int
                else f"block sizes must be integers (got {bm_s!r}, {bn_s!r}, {bk_s!r})"
            )
            if reason_s is not None:
                if not fix_invalid:
                    raise InvalidConfig(f"{WARP_MMA_FAMILY_KEY}={family!r}: {reason_s}")
                legal_bns = [b for b in SIMT_GEMV_BN_CHOICES if n_s % b == 0]
                if not legal_bns or "flat" not in state.allowed_pid_types:
                    config[WARP_MMA_FAMILY_KEY] = MATMUL_FAMILY_TCGEN05
                    family = MATMUL_FAMILY_TCGEN05
                    demoted_simt_gemv = True
                else:
                    block_sizes[m_index] = want_bm
                    if type(bn_s) is int and bn_s in legal_bns:
                        block_sizes[n_index] = bn_s
                    else:
                        block_sizes[n_index] = 4 if 4 in legal_bns else legal_bns[0]
                    block_sizes[k_index] = (
                        bk_s
                        if (
                            type(bk_s) is int
                            and bk_s > 0
                            and not (bk_s & (bk_s - 1))
                            and k_s % bk_s == 0
                        )
                        else min(256, k_s)
                    )
                    config["block_sizes"] = block_sizes
            if family == MATMUL_FAMILY_SIMT_GEMV:
                if "flat" not in state.allowed_pid_types:
                    if not fix_invalid:
                        raise InvalidConfig(
                            f"{WARP_MMA_FAMILY_KEY}={family!r} requires flat pid_type"
                        )
                    config[WARP_MMA_FAMILY_KEY] = MATMUL_FAMILY_TCGEN05
                    family = MATMUL_FAMILY_TCGEN05
                    demoted_simt_gemv = True
                else:
                    if fix_invalid:
                        # Canonicalize inert K block size so equal simt_gemv
                        # configs deduplicate to one search identity.
                        k_frags = facts._matmul_block_fragments(state)
                        canon_bk = (
                            min(k_s, k_frags[2].high)
                            if k_frags is not None
                            else min(256, k_s)
                        )
                        if canon_bk > 0 and k_s % canon_bk == 0:
                            block_sizes[k_index] = canon_bk
                            config["block_sizes"] = block_sizes
                    config["pid_type"] = "flat"
                    _pin_warp_mma_inert_knobs(state, config, fix_invalid=fix_invalid)
                    # (the register-MMA family's own knobs, and the operand
                    # policies its hinted packets carry, are inert here too)
                    for key, default in (
                        (WARP_MMA_WARPS_KEY, WARP_MMA_DEFAULT_WARPS),
                        (WARP_MMA_STAGES_KEY, WARP_MMA_DEFAULT_STAGES),
                        (WARP_MMA_AUX_LOAD_KEY, WARP_MMA_DEFAULT_AUX_LOAD),
                        (WARP_MMA_K_SPLIT_KEY, WARP_MMA_DEFAULT_K_SPLIT),
                        *(
                            (policy_key, TCGEN05_L2_POLICY_NONE)
                            for policy_key in TCGEN05_L2_POLICY_CONFIG_KEYS
                        ),
                    ):
                        if key in config:
                            config[key] = default
                    return
    if family == MATMUL_FAMILY_WARP_MMA:
        problem = facts._warp_mma_problem(state)
        if problem is None or view is None:
            if not fix_invalid:
                raise InvalidConfig(
                    f"{WARP_MMA_FAMILY_KEY}={family!r} is not admitted for this "
                    "kernel (the register-MMA family needs one latency-bound "
                    "dense GEMM with K- or M-contiguous A: static shapes, or "
                    "the proved grouped row union at a binding whose extents "
                    "the family runs)"
                )
            config[WARP_MMA_FAMILY_KEY] = MATMUL_FAMILY_TCGEN05
            family = MATMUL_FAMILY_TCGEN05
        else:
            m, n, k, dtype = problem
            block_sizes, m_index, n_index, k_index = view
            bm, bn, bk = (
                block_sizes[m_index],
                block_sizes[n_index],
                block_sizes[k_index],
            )
            warps = config.get(WARP_MMA_WARPS_KEY, WARP_MMA_DEFAULT_WARPS)
            stages = config.get(WARP_MMA_STAGES_KEY, WARP_MMA_DEFAULT_STAGES)
            values_are_ints = all(
                type(value) is int for value in (bm, bn, bk, warps, stages)
            )
            reason = (
                warp_mma_tile_reason(
                    m=m,
                    n=n,
                    k=k,
                    bm=cast("int", bm),
                    bn=cast("int", bn),
                    bk=cast("int", bk),
                    warps=cast("int", warps),
                    dtype=dtype,
                    stages=cast("int", stages),
                    whole_k=facts._warp_mma_whole_k(state),
                    whole_m=facts._warp_mma_whole_m(state),
                )
                if values_are_ints
                else "tile sizes, the warp count and the ring depth must be integers"
            )
            if reason is not None:
                if not fix_invalid:
                    raise InvalidConfig(f"{WARP_MMA_FAMILY_KEY}={family!r}: {reason}")
                k_step = warp_mma_k_step(dtype)
                # (A requested size below the family's floor is raised to
                # it: the divisor search starts at the request.)
                requested_bm = (
                    max(bm, WARP_MMA_MIN_BM) if type(bm) is int else WARP_MMA_MAX_BM
                )
                new_bm: int | None
                if facts._warp_mma_whole_m(state):
                    # (a cast operand and the grouped row union run whole M
                    # tiles)
                    new_bm = facts._warp_mma_largest_divisor(
                        m, requested_bm, low=WARP_MMA_MIN_BM, high=WARP_MMA_MAX_BM
                    )
                else:
                    # Any tile height the family runs: the last M tile may be
                    # partial (``warp_mma_tile_reason``).
                    new_bm = 1 << (min(requested_bm, WARP_MMA_MAX_BM).bit_length() - 1)
                new_bn = facts._warp_mma_largest_divisor(
                    n,
                    max(bn, WARP_MMA_MIN_BN) if type(bn) is int else WARP_MMA_MAX_BN,
                    low=WARP_MMA_MIN_BN,
                    high=WARP_MMA_MAX_BN,
                )
                new_bk = facts._warp_mma_largest_divisor(
                    k, max(bk, k_step) if type(bk) is int else k, low=k_step, high=k
                )
                if new_bk is not None and new_bk % k_step:
                    new_bk = None
                if new_bm is None or new_bn is None or new_bk is None:
                    config[WARP_MMA_FAMILY_KEY] = MATMUL_FAMILY_TCGEN05
                    family = MATMUL_FAMILY_TCGEN05
                else:
                    requested = warps if type(warps) is int else WARP_MMA_DEFAULT_WARPS
                    # The requested ring where the repaired tile runs it,
                    # else the whole K, else the deepest ring that fits; a
                    # tile that stages too much for every one of them (a
                    # cast operand's whole K, say) is halved along its
                    # longer side until one does.
                    repaired = None
                    while repaired is None:
                        legal = [
                            choice
                            for choice in WARP_MMA_WARP_CHOICES
                            if choice <= requested
                            and warp_mma_warp_layout(new_bm, new_bn, choice) is not None
                        ]
                        new_warps = (
                            max(legal)
                            if legal
                            else warp_mma_max_legal_warps(new_bm, new_bn)
                        )
                        repaired = next(
                            (
                                (new_bm, new_bn, new_warps, choice)
                                for choice in (
                                    stages,
                                    WARP_MMA_DEFAULT_STAGES,
                                    *sorted(WARP_MMA_STAGE_CHOICES, reverse=True),
                                )
                                if type(choice) is int
                                and warp_mma_tile_reason(
                                    m=m,
                                    n=n,
                                    k=k,
                                    bm=new_bm,
                                    bn=new_bn,
                                    bk=new_bk,
                                    warps=new_warps,
                                    dtype=dtype,
                                    stages=choice,
                                    whole_k=facts._warp_mma_whole_k(state),
                                    whole_m=facts._warp_mma_whole_m(state),
                                )
                                is None
                            ),
                            None,
                        )
                        if repaired is not None:
                            break
                        if new_bm > WARP_MMA_MIN_BM and (
                            new_bm >= new_bn or new_bn == WARP_MMA_MIN_BN
                        ):
                            new_bm //= 2
                        elif new_bn > WARP_MMA_MIN_BN:
                            new_bn //= 2
                        else:
                            break
                    if repaired is None:
                        config[WARP_MMA_FAMILY_KEY] = MATMUL_FAMILY_TCGEN05
                        family = MATMUL_FAMILY_TCGEN05
                    else:
                        (
                            block_sizes[m_index],
                            block_sizes[n_index],
                            config[WARP_MMA_WARPS_KEY],
                            config[WARP_MMA_STAGES_KEY],
                        ) = repaired
                        block_sizes[k_index] = new_bk
            if family == MATMUL_FAMILY_WARP_MMA:
                _normalize_warp_mma_k_split(
                    state,
                    config,
                    k=k,
                    tile=(block_sizes[m_index], block_sizes[n_index]),
                    bk=block_sizes[k_index],
                    dtype=dtype,
                    fix_invalid=fix_invalid,
                )
                leading_index = facts._config_block_index(
                    state, state.matmul_leading_block_id
                )
                if leading_index is not None and block_sizes[leading_index] != 1:
                    if not fix_invalid:
                        raise InvalidConfig(
                            f"{WARP_MMA_FAMILY_KEY}={family!r} requires a batch block of 1"
                        )
                    block_sizes[leading_index] = 1
                # One CTA per output tile on the flat grid: the persistent
                # program-id strategies wrap the device body in a
                # ``virtual_pid`` loop (shared memory allocated inside a
                # dynamic loop, a ``_NUM_SM`` parameter the body ignores).
                if "flat" not in state.allowed_pid_types:
                    if not fix_invalid:
                        raise InvalidConfig(
                            f"{WARP_MMA_FAMILY_KEY}={family!r} requires the flat "
                            "program-id grid, which this kernel disallows"
                        )
                    config[WARP_MMA_FAMILY_KEY] = MATMUL_FAMILY_TCGEN05
                    family = MATMUL_FAMILY_TCGEN05
                else:
                    config["pid_type"] = "flat"
                    ring = config.get(WARP_MMA_STAGES_KEY, WARP_MMA_DEFAULT_STAGES)
                    chunk = block_sizes[k_index]
                    if (
                        type(ring) is int
                        and ring != WARP_MMA_DEFAULT_STAGES
                        and type(chunk) is int
                        and warp_mma_staged_chunks(k, chunk, ring) == k // chunk
                    ):
                        # A ring no shorter than the K loop is the whole-K
                        # staging: one kernel, one identity.
                        config[WARP_MMA_STAGES_KEY] = WARP_MMA_DEFAULT_STAGES
                    _pin_warp_mma_inert_knobs(state, config, fix_invalid=fix_invalid)
                    return
    # tcgen05 family (explicit or implied): the admitted register-MMA
    # search widened the M / N floors; clamp them back the way the block
    # floors always clamped an under-sized request (``BlockSizeSpec``
    # raises a value below ``min_size`` silently, so a pinned
    # ``block_sizes=[16, 16, 32]`` on a tcgen05 kernel keeps running the
    # 64-row tile it always ran). A small matrix always ran that one on warp MMAs.
    if view is None or not (state.warp_mma_admitted or state.simt_gemv_admitted):
        return
    if state.matmul_is_small and not fix_invalid:
        return
    block_sizes, m_index, n_index, _k_index = view
    m_floor = (
        min(tcgen05_swap_ab_block_ms(state.matmul_input_dtype == torch.float8_e4m3fn))
        if state.dense_swap_ab_eligible and config.get(SWAP_AB_KEY) is True
        else state.tcgen05_min_search_m
    )
    for index, floor in (
        (m_index, m_floor),
        (n_index, state.tcgen05_min_search_n),
    ):
        value = block_sizes[index]
        if type(value) is int and value < floor:
            block_sizes[index] = floor
    if fix_invalid and WARP_MMA_WARPS_KEY in config:
        config[WARP_MMA_WARPS_KEY] = WARP_MMA_DEFAULT_WARPS
    if fix_invalid and WARP_MMA_STAGES_KEY in config:
        config[WARP_MMA_STAGES_KEY] = WARP_MMA_DEFAULT_STAGES
    if fix_invalid and WARP_MMA_AUX_LOAD_KEY in config:
        config[WARP_MMA_AUX_LOAD_KEY] = WARP_MMA_DEFAULT_AUX_LOAD
    if fix_invalid and WARP_MMA_K_SPLIT_KEY in config:
        config[WARP_MMA_K_SPLIT_KEY] = WARP_MMA_DEFAULT_K_SPLIT
    if demoted_simt_gemv and fix_invalid and state.prologue_active:
        _normalize_prologue_config(state, config, fix_invalid=True)


def _one_wave_two_cta_tile_is_valid(
    state: CuteTcgen05Config, bm: object, bn: object
) -> bool:
    """256 x {128, 64} CtaGroup.TWO tiles of the static problem: whole
    tiles, or whole N tiles over an admitted 16-bit output edge's partial
    last M tile (the pair's TMA store clips it)."""
    extents = state.matmul_compile_time_static_extents
    if extents is None:
        return False
    m, n, _k = extents
    constraints = state.cluster_m2_search_constraints
    clips = constraints is not None and constraints.clips
    return (
        type(bm) is int
        and type(bn) is int
        and bm == TCGEN05_TWO_CTA_BLOCK_M
        and bn in TCGEN05_TWO_CTA_ONE_WAVE_BLOCK_NS
        and isinstance(m, int)
        and isinstance(n, int)
        and (m % bm == 0 or state.output_edge_persistent_admitted or clips)
        and (n % bn == 0 or clips)
    )


def _narrow_n_pair_config(state: CuteTcgen05Config, config: dict[str, object]) -> bool:
    """Whether ``config`` runs the narrow-N GEMM's 256 x N pair
    (``facts.narrow_n_pair_gemm``), which clips an M edge, and an N edge
    under 128 columns."""
    view = facts._matmul_config_view(state, config)
    if view is None or config.get("tcgen05_cluster_m", 1) != 2:
        return False
    blocks, m_index, n_index, _k_index = view
    return (
        facts.narrow_n_pair_gemm(state)
        and blocks[m_index] == TCGEN05_TWO_CTA_BLOCK_M
        and blocks[n_index] == TCGEN05_TWO_CTA_NARROW_BLOCK_N
    )


def _one_wave_cluster_n2_is_valid(state: CuteTcgen05Config, bn: object) -> bool:
    extents = state.matmul_compile_time_static_extents
    if extents is None or type(bn) is not int or bn <= 0:
        return False
    n = extents[1]
    return (
        not state.matmul_has_leading_passthrough
        and isinstance(n, int)
        and n % bn == 0
        and (n // bn) % 2 == 0
    )


def edge_pair128_cluster_n2_is_valid(state: CuteTcgen05Config, bn: object) -> bool:
    """Whether the edge K-tail family's 128-row pair on ``bn``-wide tiles
    may run 2x2 clusters (``tcgen05_cluster_n=2``: A multicast across the
    two pairs that share an M tile).

    The pair stores every tile through one clipped TMA store, so the two
    pairs of a cluster walk one tile stream over a partial last N tile as
    over whole ones; the cluster needs an even N tile count
    (``_cluster_n2_n_tile_refusal``). GB300, CUDA graphs over cold inputs,
    2x1 -> 2x2 clusters of the 128x128 pair (cuBLAS): bf16 1000^3 6.63 ->
    6.02 us (6.1 to 6.2), with b stored [N, K] 6.12 -> 5.74 (6.0). Over
    whole M and N tiles it brings nothing (bf16 1024x1024x1000: 5.44 on
    either), so the search draws it and the seeds carry a twin; a single
    ragged edge keeps one N cluster (``single_edge_k_tail_cluster_n2``).
    """
    extents = state.matmul_compile_time_static_extents
    if (
        state.matmul_has_leading_passthrough
        or extents is None
        or type(bn) is not int
        or bn <= 0
    ):
        return False
    n = extents[1]
    return isinstance(n, int) and n > 0 and -(-n // bn) % 2 == 0


def _pair_cluster_n2_is_valid(state: CuteTcgen05Config, bm: object, bn: object) -> bool:
    """Where the deep-ring seeds place their 2x2 (4-CTA) multicast twin.

    ``tcgen05_cluster_n=2`` multicasts each A half across the two CTA
    pairs of a cluster that share an M tile and walk adjacent N tiles (B
    stays split inside each pair).  The twin seeds take the 256-row
    CtaGroup.TWO pair tile with whole N-tile pairs of an unbatched GEMM,
    the geometry the 2x2 cluster was measured on (nvjet's); the config
    layer admits the cluster more widely (``_paired_pipeline_parameters``:
    every row-major-output pair, batched GEMMs on the plain raster), and
    refuses an odd N tile count on its own (``_cluster_n2_n_tile_refusal``).
    """
    return bm == TCGEN05_TWO_CTA_BLOCK_M and _one_wave_cluster_n2_is_valid(state, bn)


def _cluster_n2_n_tile_refusal(
    state: CuteTcgen05Config, config: dict[str, object]
) -> str | None:
    """Why ``tcgen05_cluster_n=2`` cannot pair this GEMM's N tiles.

    Every 2x2 cluster family walks whole clusters of two N tiles
    (``cute_mma`` refuses an odd ``cdiv(N, block_n)`` at render, after
    the search has spent a compile on the sample).  Judged on the static
    N extent of the single matmul the config tiles; families that own
    their own geometry (grouped worklists, the dense aligned-N plan,
    materialized chains, dynamic shapes) are not judged here.
    """
    if (
        config.get("tcgen05_cluster_n", 1) != 2
        or config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) is not None
        or config.get(TILE_N_KEY, 0) != 0
        # A K-split cluster covers one N tile (its lanes split K).
        or tcgen05_cluster_split_k(config) > 1
    ):
        return None
    extents = state.matmul_compile_time_static_extents
    view = facts._matmul_config_view(state, config)
    if extents is None or view is None:
        return None
    n = extents[1]
    blocks, _m_index, n_index, _k_index = view
    bn = blocks[n_index]
    if not isinstance(n, int) or type(bn) is not int or bn <= 0:
        return None
    tiles = -(-n // bn)
    if tiles % 2 == 0:
        return None
    return (
        f"tcgen05_cluster_n=2 pairs N tiles, but cdiv({n}, {bn}) = {tiles} "
        "tiles is odd; use tcgen05_cluster_n=1 or a block_n with an even "
        "N tile count"
    )


def _validate_cluster_n_pairs_n_tiles(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    reason = _cluster_n2_n_tile_refusal(state, config)
    if reason is None:
        return
    if fix_invalid:
        config["tcgen05_cluster_n"] = 1
        return
    raise InvalidConfig(reason)


def cluster_m2_bk_is_valid(
    bk: int, constraints: Tcgen05ClusterM2SearchConstraints
) -> bool:
    if bk <= 0:
        return False
    if constraints.whole_k:
        return bk == constraints.static_k
    if constraints.clips:
        # (no pair clips its only tile of K along with an edge of M and one of N)
        return (
            bk <= constraints.static_k
            and -(-constraints.static_k // bk) <= constraints.max_k_tiles
        )
    if constraints.allow_single_k_tile:
        return bk == TCGEN05_WHOLE_K_TILE_MIN and 0 < constraints.static_k < bk
    if constraints.allow_edge_k_tail_family:
        # bk=64 halves the per-stage AB SMEM so a 16-bit edge kernel can
        # run a 5-deep AB pipeline (bf16 5000^3: 948 vs 815 TFLOP/s at the
        # bk=128 seed); a K tail stays a clamped TMA box either way. An odd
        # number of 64s is a tail for tiles of 128 only.
        return (
            bk
            in (
                TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K,
                TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K,
                TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_K,
            )
            and constraints.static_k > bk
            and (constraints.static_k + bk - 1) // bk <= constraints.max_k_tiles
        )
    if constraints.static_k % bk == 0:
        return constraints.static_k // bk <= constraints.max_k_tiles
    if constraints.k_tail:
        # (the pair's producer zero-fills a partial last k-block past the
        # first: ``Tcgen05ClusterM2SearchConstraints.k_tail``)
        return (
            constraints.static_k > bk
            and -(-constraints.static_k // bk) <= constraints.max_k_tiles
        )
    return False


def _m_pair_block_m_is_valid(state: CuteTcgen05Config) -> bool:
    """Whether block_m=512 (M-paired tiles) is admissible for this kernel.

    The codegen envelope is the plain 16-bit static family over whole
    512-row M tiles (M divisible by 512 with the canonical 256-wide N tile;
    the fix pass projects bn to 256 and validates bk), or a partial last M
    tile with an even 256-row tile count (M > 512 and M % 512 > 256, whole
    256-wide N, and whole 64-deep K, where 512-row tiles add zero padding
    over 256-row tiles and every subtile starts inside M). Over whole 512-row
    M tiles, K may end in a tail (the edge K-tail family's K,
    ``cluster_m2_bk_is_valid``): the TMA producer issues the partial last K
    tile of both 256-row A subtiles and of B as whole boxes, zero-filled past
    K (bf16 4096x2048x50264 RR transposed: 2048 x 4096, K = 785 x 64 + 24),
    and N may end in a partial last tile too (``_m_pair_n_edge_is_valid``).
    16-bit fused epilogues (SIMT, rowvec/colvec, ``epi_tma``, shared fanout)
    are admitted without a dedicated c_input producer warp. Batched kernels,
    reduction sinks, D-less row-scatter sinks, a single partial M tile
    (M < 512), M tails <= 256 rows, and M-edge + K-tail shapes keep
    block_m=256.
    """
    if (
        state.matmul_has_leading_passthrough
        # Reduction sinks need one M subtile per epilogue walk, even with
        # only one tile store (e.g. out = v, part = v.sum(1)).
        or state.has_reduction_sink
        or (
            state.pipeline_smem_facts is not None
            and state.pipeline_smem_facts.no_output_ring
        )
        or (
            state.rowvec_aux_facts is not None
            and state.rowvec_aux_facts.output_count > 1
            and not state.epilogue_fanout_plans
        )
    ):
        return False
    constraints = state.cluster_m2_search_constraints
    if constraints is None or constraints.one_wave_only:
        return False
    m_pair = 2 * TCGEN05_TWO_CTA_BLOCK_M
    for fact in state.config_spec.matmul_facts:
        if (
            fact.static_m is not None
            and fact.static_n is not None
            and fact.lhs_dtype in (torch.float16, torch.bfloat16)
            and (
                (
                    fact.static_m % m_pair == 0
                    and (
                        fact.static_n % TCGEN05_TWO_CTA_BLOCK_N == 0
                        or _m_pair_n_edge_is_valid(state, fact.static_m, fact.static_n)
                    )
                )
                # Partial last M tile with an even 256-row tile count
                # (``M > 512`` and ``M % 512 > 256``), whole 256-wide N and
                # whole 64-deep K: 512-row tiles add zero padding over
                # 256-row tiles and every subtile starts inside M, while
                # halving B's L2 traffic (bf16 1000x28672x4096: 1.76 -> 1.23 GB).
                or (
                    fact.static_m > m_pair
                    and fact.static_m % m_pair > TCGEN05_TWO_CTA_BLOCK_M
                    and fact.static_n % TCGEN05_TWO_CTA_BLOCK_N == 0
                    and fact.static_k is not None
                    and fact.static_k % TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K == 0
                )
            )
        ):
            return True
    return False


# A partial last N tile takes the M-paired tile where its zero-filled columns
# are at most this share of the padded N.
TCGEN05_M_PAIR_N_EDGE_MAX_PAD_FRACTION = 1 / 16


def _m_pair_n_edge_is_valid(state: CuteTcgen05Config, m: int, n: int) -> bool:
    """Whether the M-paired tile (``_m_pair_block_m_is_valid``) runs an
    ``m x n`` GEMM whose N ends in a partial 256-wide tile: the role-local
    N-edge producer issues that tile's B box whole, zero-filled past N, and
    each subtile's TMA store clips it at N (``cute_mma``'s M-paired
    envelope); a 2x2 sample keeps one pair per cluster there (the partial-N
    2x2 takes the 256-row pair only). Taken where the
    tile's B reuse pays: a grid of more 512x256 tiles than CTA pairs, whose
    padded columns (computed and dropped) are at most
    ``TCGEN05_M_PAIR_N_EDGE_MAX_PAD_FRACTION`` of N's tiles; a narrow N
    (bf16 131072x144: 112 of 256 columns) keeps the 256-row pairs. bf16
    512x30528x32768 with a [K, N] row-major b (120 tiles on 76 pairs, 64
    columns in the last), GB300, each timed alone at the ~1.36 kW power
    cap, of cuBLAS: the 256x256 pair 0.925-0.949 (952-986 mJ a call), the
    M-paired 512x256 tile 0.973-0.983 at four AB stages (918-942 mJ;
    cuBLAS's 2x2 879-932)."""
    padded = -(-n // TCGEN05_TWO_CTA_BLOCK_N) * TCGEN05_TWO_CTA_BLOCK_N
    return padded - n <= (
        padded * TCGEN05_M_PAIR_N_EDGE_MAX_PAD_FRACTION
    ) and facts.m_pair_grid_outnumbers_pairs(state, m, n)


def batched_pair128_c_stages(state: CuteTcgen05Config) -> int | None:
    """The C stages the 128-row CTA pair over a batch of matrices each one
    pair tile -- at most 128 rows, its N on one pair tile
    (``batched_pair128_whole_n_tile``) -- over K <= 128 (a k-block or two)
    takes whatever the search samples (``TCGEN05_BATCHED_PAIR128_C_STAGES``:
    the shapes measured); None elsewhere, where a taller matrix or a longer K
    loop keeps its sampled C ring."""
    extents = state.matmul_compile_time_static_extents
    if extents is None or batched_pair128_whole_n_tile(state) is None:
        return None
    # (``batched_pair128_whole_n_tile`` proved the extents static ints)
    m, _n, k = cast("tuple[int, int, int]", extents)
    if m > TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK or k > 2 * TCGEN05_WHOLE_K_TILE_MIN:
        return None
    return TCGEN05_BATCHED_PAIR128_C_STAGES


def batched_pair128_block_k(state: CuteTcgen05Config, block_k: int) -> int:
    """The k-block of the 128-row CTA pair over a batched matrix whose N one
    pair tile covers (``batched_pair128_whole_n_tile``) in place of a sampled
    ``block_k``: two 64-deep k-blocks where K is at most one 128-deep k-block.

    The tile's K loop then runs two MMA k-blocks, the first of them on half the
    tile's operand bytes, where one 128-deep k-block waits for all of them:
        tcgen05_ab_pipeline = _helion_tc_pro.make_tma_umma_pipeline(num_stages=10, ...)  # 64-deep stages
    rather than ``num_stages=5`` of 128-deep ones (the same bytes in flight).
    GB300, CUDA graphs over cold inputs, of cuBLAS (or Triton's template), four
    C stages, 64- / 128-deep k-blocks: bf16 512 x [128, 128] @ [128, 128] ab
    10 / 5 0.999-1.002 / 0.982-0.990 (b column-major 0.999-1.000 /
    0.985-0.987), 512 x [128, 128] @ [128, 64] ab 8 / 8 1.180-1.208 /
    1.159-1.185, 1024 x [128, 128] @ [128, 64] (a column-major) ab 9 / 8
    1.129-1.130 / 1.113-1.114, 192 x [128, 128] @ [128, 64] (b column-major)
    ab 8 / 8 1.023-1.024 / 0.994-0.996, 512 x [128, 80] @ [80, 128] ab 10 / 5
    1.028-1.034 / 1.030-1.036. The final selection's per-call timing reads
    them within its noise (512 x 128^3: the 128-deep pick 11.02 us against
    finalists up to 11.23). A longer K keeps the sampled k-block."""
    extents = state.matmul_compile_time_static_extents
    assert extents is not None
    k = cast("int", extents[2])
    if block_k > TCGEN05_WHOLE_K_TILE_MIN and k <= 2 * TCGEN05_WHOLE_K_TILE_MIN:
        return TCGEN05_WHOLE_K_TILE_MIN
    return block_k


def batched_pair128_whole_n_tile(state: CuteTcgen05Config) -> int | None:
    """The N tile of a 128-row CTA pair that covers each matrix's N whole in
    a batched 16-bit plain GEMM (TMA operands into an exact-shape
    destination): N's next power of two (64 or 128), where N is at most 128
    columns and the batch gives every SM pair at least one matrix row of pair
    tiles; None where the GEMM is not such a batch.

    The paired-pipeline search (``surface.paired_pipeline_search_enabled``)
    projects its sampled 128-row pairs onto this width and seeds it alone:
    an N split into two tiles re-reads the matrix's A once per tile and pays
    a tile's fixed costs twice, which the final selection's per-call timing
    (an L2 flush before each launch) does not see -- the splits read the same
    per call -- while back to back in a CUDA graph the whole width runs
    ahead. GB300, CUDA graphs over cold inputs, of cuBLAS (one 2-CTA pair a
    matrix), the deepest AB ring beside four C stages, batch-major:

        b K-major          whole N            N in two tiles
        512 x [128, 128] @ [128, 128]
                           [1, 128, 128, 128] 0.989  [1, 128, 64, 128] 0.966
                           [1, 128, 128, 64]  0.993  [1, 128, 64, 64]  0.962
        1024 x [128, 128] @ [128, 64]
                           [1, 128, 128, 64]  1.107  [1, 128, 64, 64]  1.014
        512 x [128, 80] @ [80, 128]
                           [1, 128, 128, 64]  1.036  [1, 128, 64, 64]  0.961
        512 x [128, 128] @ [128, 80] (``search_plan.batched_pair128_matrix``;
        AB rings of 5 and 8)
                           [1, 128, 128, 128] 1.037  [1, 128, 64, 128] 1.015

    The 512 x 128^3 full-effort search picked the split [1, 128, 64, 128]
    (0.975); its finalists read within 1% of each other per call. The pair's
    k-block is ``batched_pair128_block_k``'s: 64-deep ones over K <= 128
    (they beat K whole at four C stages, ``batched_pair128_c_stages``), the
    sampled one over a longer K. The shapes measured are one pair tile a
    matrix over K <= 128; taller matrices and longer K loops take the whole
    width too (a split re-reads each row of A once per N tile there as well),
    beside their sampled C rings. A batch too small to give every SM pair a
    matrix (16 x [128, 128]) keeps its splits, which add CTAs; a wider N (to
    256) is unmeasured and keeps its search, as do an operand TMA cannot load
    (the pair's scalar producers, whose persistent loop refuses a launch of
    more than one tile), a destination larger than the matrix and a head
    merge's hierarchical store (``matmul_radix_store``), which the 128-row
    pairs do not render."""
    extents = state.matmul_compile_time_static_extents
    pipeline_facts = state.pipeline_smem_facts
    fragments = facts._matmul_block_fragments(state)
    if (
        not state.matmul_has_leading_passthrough
        or state.aux_kernel_detected
        or not state.matmul_operands_tma_provable
        or not state.matmul_output_matches_extents
        or state.matmul_radix_store is not None
        or pipeline_facts is None
        or pipeline_facts.input_dtype_bytes != 2
        or extents is None
        or fragments is None
        or any(type(value) is not int or value <= 0 for value in extents)
        or state.device_sm_count <= 0
    ):
        return None
    m, n, _k = cast("tuple[int, int, int]", extents)
    pair_m = TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK
    widths = TCGEN05_TWO_CTA_PAIR128_ONE_WAVE_BLOCK_NS
    if (
        n > max(widths)
        or state.matmul_leading_work_multiplier * -(-m // pair_m)
        < state.device_sm_count // 2
    ):
        return None
    block_n = max(min(widths), carrier_n(n))
    bm_fragment, bn_fragment, _bk_fragment = fragments
    if not (
        bm_fragment.low <= pair_m <= bm_fragment.high
        and bn_fragment.low <= block_n <= bn_fragment.high
    ):
        return None
    return block_n


def batched_pair128_one_tile_matrices(state: CuteTcgen05Config) -> bool:
    """Whether every matrix of a batched 16-bit plain GEMM is one 128-row
    CTA pair tile -- at most 128 rows, its N on one pair tile
    (``batched_pair128_whole_n_tile``) -- over a K loop of two or more
    64-deep k-blocks, in a grid of fewer than six waves of one-CTA tiles
    (one a matrix): the search then runs only the pairs
    (``_project_one_cta_sample_onto_batched_pair128``), on the family's C
    ring and k-blocks (``batched_pair128_c_stages``,
    ``batched_pair128_block_k``).

    The final selection's per-call timing reads these kernels within 1-2% of
    each other while CUDA graphs over cold inputs separate them by up to
    20%, so the search picked between the pair and one-CTA tiles by noise.
    GB300, CUDA graphs over cold inputs, hand configs timed in one process:

        512 x [128, 128] @ [128, 64] (transposed 512 x 64x128x128):
          pair ab9 6.93-6.94 us     one-CTA persistent 128x64 +3.5-3.8%
          one-CTA flat 128x64 +19% (a full-effort pick: 8.24 us)
        192 x [128, 128] @ [128, 64] (transposed 192 x 64x128x128):
          one-CTA persistent +3.7-4.2%, flat +9.5% behind the pair
        512 x [128, 128] @ [128, 128] (b K-major), of cuBLAS: one-CTA
          persistent 0.954-0.993, flat 0.630, pair 0.997
        512 x [80, 128] @ [128, 128] (as written, M edge), of cuBLAS: the
          flat one-CTA tiles 0.740, the pair 0.989-0.995

    A K of one k-block (the batched one-K-tile family of ``search_plan``'s
    ``cluster_m2_whole_k``) keeps one-CTA tiles, and so do grids of six waves
    or more: full-effort picks there include one-CTA and flat tiles (1024 x
    64x128x128 transposed, 3072 x 128x64x128)."""
    whole_n = batched_pair128_whole_n_tile(state)
    extents = state.matmul_compile_time_static_extents
    if (
        whole_n is None
        or extents is None
        or not surface.paired_pipeline_search_enabled(state)
    ):
        return False
    # (``batched_pair128_whole_n_tile`` proved the extents static ints)
    m, _n, k = cast("tuple[int, int, int]", extents)
    if not (
        m <= TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK
        and k > TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K
        and state.matmul_leading_work_multiplier
        < TCGEN05_BATCHED_ONE_TILE_PAIR_MAX_WAVES * state.device_sm_count
    ):
        return False
    # Only where the search samples the pair at all: a kernel whose explicit
    # ``hl.pdl_wait()`` owns its launch searches one CTA only
    # (``surface.optional_fragments``), and its pair would fail to render
    # (``InvalidConfig: explicit PDL markers conflict with this schedule's
    # native release protocol``), its default config with it.
    cluster_m = surface.optional_fragments(state, for_search=True)["tcgen05_cluster_m"]
    return isinstance(cluster_m, EnumFragment) and 2 in cluster_m.choices


def _project_one_cta_sample_onto_batched_pair128(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """Project a one-CTA sample of one-tile batched matrices
    (``batched_pair128_one_tile_matrices``), flat or persistent, onto the
    128-row pair, whose search repair then takes it
    (``_fix_cluster_m2_search_config``): on the family's k-blocks
    (``batched_pair128_block_k``) and an AB ring of four tiles' k-blocks.

    The one-CTA sample's ring is no measure of the pair's: the default
    config of bf16 512 x [128, 128] @ [128, 64] (b row-major), a flat
    one-CTA tile on two AB stages, ran 7.96 us; projected onto the pair with
    its two stages, 10.06 us; the pair on eight (four tiles of two 64-deep
    k-blocks) runs 6.84 (GB300, CUDA graphs over cold inputs). Four tiles'
    k-blocks are the family's measured optimum: 512 x [80, 128] @ [128, 128]
    ran [1, 128, 128, 64] ab6 / 7 / 8 / 9 / 12 at 0.980 / 0.986 / 0.991 /
    0.978 / 0.962 of cuBLAS. The AB ring is refitted beside the C ring
    (``_validate_direct_entry_ab_stage_envelope``)."""
    config[TCGEN05_CTA_GROUP_CONFIG_KEY] = "two"
    view = facts._matmul_config_view(state, config, writable=True)
    extents = state.matmul_compile_time_static_extents
    if view is None or extents is None:
        return
    block_sizes, _m_index, _n_index, k_index = view
    sampled_k = block_sizes[k_index]
    # (``_fix_cluster_m2_search_config``'s clamp of the pair's k-block)
    if sampled_k not in (64, 128, 256):
        sampled_k = TCGEN05_WHOLE_K_TILE_MIN
    block_k = batched_pair128_block_k(state, cast("int", sampled_k))
    block_sizes[k_index] = block_k
    k = cast("int", extents[2])
    config["tcgen05_ab_stages"] = 4 * -(-k // block_k)


def plain_pair128_admitted(state: CuteTcgen05Config) -> bool:
    """Whether a 16-bit plain GEMM, or on the edge K-tail family one whose
    epilogue reads row vectors (``edge_pair128_rowvec_aux``), may run
    128-row CTA pairs
    (``tcgen05_cta_group="two"`` on ``block_m=128``: each CTA owns 64 rows
    of the pair tile): one on the edge K-tail or the one-wave family whose
    256-row pairs cannot occupy every SM once (fewer pairs than half the
    SM count; the 256x256 pair is the edge family's default projection and
    underfills such grids, and the one-wave family's 256-row tiles stream
    more operand rows per CTA). Gates the seeds, the sampled ``"two"`` and
    the search repair that keeps a sampled pair on the 128-row tile, at the
    widths ``plain_pair128_widths`` lists.

    The one-wave family's grids are streaming-bound: bf16 1000x1024x4096
    runs 64 pairs of 256x64 (each CTA streams 128 + 32 operand rows per K
    step) at 10.2 us, 64 pairs of 128x128 (64 + 64 rows) at 8.3 us
    (cuBLAS 7.75; GB300, CUDA graphs over cold inputs, 13 AB stages).

    So may one whose pairs clip any tile (``_keep_clipped_pair``).
    """
    constraints = state.cluster_m2_search_constraints
    return bool(plain_pair128_widths(state)) or (
        constraints is not None
        and constraints.clips
        and state.matmul_input_dtype in (torch.bfloat16, torch.float16)
    )


def edge_pair128_rowvec_aux(state: CuteTcgen05Config) -> bool:
    """Whether a kernel with auxiliary loads runs the edge K-tail family's
    128-row pairs: its epilogue reads broadcast vectors only (``acc +
    bias[n]``) and writes one row-major output. With row vectors alone every
    tile, fringe tiles included, takes the pair's clipped TMA store when the
    rows load behind the accumulator wait (``cute_mma``'s
    ``tcgen05_partial_output_tma_store``; ``smem.simt_aux_partial_output_fits``).
    A column vector beside the rows (``acc * scale[m, :] + bias[n]``) sends
    the fringe pairs to the masked SIMT store and keeps the family all the
    same: on the shape timed, a ragged M (1000^3), the kernel's other
    default is the flat base tile. Over whole M tiles (1024x1024x1000,
    1024x1000x1000) its other default is the flat 64x64x64 tile and the
    family's is the pair with ``pre_acc_wait``, which was not timed with a
    column vector.

    bf16 1000^3 with b stored [N, K] and a bias row (GB300, CUDA graphs over
    cold inputs; cuBLASLt 6.1 to 6.2 us): the flat one-CTA winner of the
    search without these pairs 8.4, the 128x128 pair with ``post_acc_wait``
    6.2 to 6.3 and 5.8 in 2x2 clusters, with ``pre_acc_wait`` (its fringe
    pairs on the SIMT store) 14.1, the 256-row pair 10.1. The same shape
    with ``acc * scale[m, :] + bias[n]`` at autotune-off: the 128x128 pair
    7.4, the flat 128x16x16 base tile 35.6 (the bias kernel on its pair
    6.8, on that base tile 35.6).
    """
    constraints = state.cluster_m2_search_constraints
    pipeline_facts = state.pipeline_smem_facts
    rowvec_facts = state.rowvec_aux_facts
    return (
        constraints is not None
        and constraints.allow_edge_k_tail_family
        and state.aux_kernel_detected
        and not state.exact_shape_aux_kernel_detected
        and rowvec_facts is not None
        and bool(rowvec_facts.rows)
        and rowvec_facts.output_count == 1
        and not rowvec_facts.exact_aux_itemsizes
        and not rowvec_facts.ring_aux_itemsizes
        and pipeline_facts is not None
        and not pipeline_facts.output_column_major
    )


def narrow_n_stream_pair128_width(state: CuteTcgen05Config) -> int | None:
    """The N tile of the 128-row CTA pairs on a tall, narrow 16-bit GEMM
    over an output edge, or None: an N that one pair tile covers, run whole
    on its power-of-two carrier (``carrier_n``: 256 for 176), and an M of at
    least two waves of 128-row pair tiles, the grid the persistent pairs
    stream A through once. The pair's TMA loads zero-fill the rows past M
    and N, and its TMA store clips both edges
    (``output_edge_persistent_admitted``); K runs on the pairs' 64-deep
    tiles.

    bf16 39200x176x192 (a 64 + 48 + 64 prepacked projection), GB300, CUDA
    graphs over 12 input banks: the 128x256 pair at four or seven AB stages
    runs 6.66 us, the 256x256 pair 7.18, the 128x128 pair 7.73, the flat
    one-CTA search's 128x64x64 pick 9.71 (three N tiles, one 64-deep stage,
    a register-direct store) and QuACK's 2-CTA 128x192 tile 6.81. Every one
    reads A from HBM once (15.1 MB): the flat tiles re-read it from L2 per
    N tile, and their per-tile prologue and epilogue stay exposed.
    """
    constraints = state.cluster_m2_search_constraints
    pipeline_facts = state.pipeline_smem_facts
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    if (
        not state.search_enabled
        or constraints is None
        # (the edge K-tail and one-wave families keep their own pairs, and
        # the paired pipeline its own samples: ``_fix_cluster_m2_search_config``
        # repairs them before any 128-row pair projection)
        or constraints.allow_edge_k_tail_family
        or constraints.allow_one_wave_tiles
        or surface.paired_pipeline_search_enabled(state)
        or pipeline_facts is None
        or pipeline_facts.input_dtype_bytes != 2
        or state.aux_kernel_detected
        or state.matmul_has_leading_passthrough
        or not state.output_edge_persistent_admitted
        or TCGEN05_TWO_CTA_SEED_PID_TYPE not in state.allowed_pid_types
        or extents is None
        or fragments is None
        or any(value is None or value <= 0 for value in extents)
        or state.device_sm_count <= 0
    ):
        return None
    m, n, _k = cast("tuple[int, int, int]", extents)
    width = carrier_n(n)
    bm_fragment, bn_fragment, _bk_fragment = fragments
    if not (
        min(TCGEN05_TWO_CTA_PAIR128_ONE_WAVE_BLOCK_NS)
        <= width
        <= TCGEN05_TWO_CTA_BLOCK_N
        and -(-m // TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK) >= state.device_sm_count
        and bm_fragment.low <= TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK <= bm_fragment.high
        and bn_fragment.low <= width <= bn_fragment.high
        and _pair128_block_ks(state, (TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K,))
    ):
        return None
    return width


def plain_pair128_widths(state: CuteTcgen05Config) -> tuple[int, ...]:
    """The N tiles of the 128-row CTA pairs ``plain_pair128_admitted``
    admits, widest first; empty when it admits none.

    A tall, narrow GEMM over an output edge runs one pair tile across its
    whole N (``narrow_n_stream_pair128_width``).

    The edge K-tail family runs the 128 x 128 pair, and the 64-wide pair
    where a one-wave grid of them fits (``tcgen05_edge_pair128_narrow_width_fits``),
    alone where the 128 x 128 pairs' grid sits under the quarter-wave gate:
    cuBLAS's swapped 64x64 2-CTA tile in 2x2 clusters for bf16 128x4096x1000
    with b stored [K, N] (64 pairs of 128x64), which the search ran no pair
    for (the 128x128 pair's 32 tiles sit under the quarter-wave gate): the
    one-CTA [64, 128, 64] pick ran 0.78 of cuBLAS, the 64-wide pair in its
    2x2 cluster 1.02 (GB300, CUDA graphs over cold inputs). The one-wave
    family runs whole N tiles of the widths of
    ``TCGEN05_TWO_CTA_PAIR128_ONE_WAVE_BLOCK_NS`` (128 and 64): the
    64-wide pair is the tile for grids the 128-wide pair leaves half
    empty, admitted where its grid fits one wave. bf16 1500x384x384 on
    GB300 (CUDA graphs over cold inputs): 72 pairs of 128x64 (each CTA
    streams 64 + 32 operand rows per K step) run
    2.69 us, 36 pairs of 128x128 2.84 us, the flat one-CTA winner (144
    CTAs of 128x32: 128 + 32 rows) 3.12 us; cuBLAS runs 72 pairs of the
    swapped 128x64 tile, 2.55 us.
    """
    stream_width = narrow_n_stream_pair128_width(state)
    if stream_width is not None:
        return (stream_width,)
    constraints = state.cluster_m2_search_constraints
    pipeline_facts = state.pipeline_smem_facts
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    if (
        not state.search_enabled
        or constraints is None
        or not (
            constraints.allow_edge_k_tail_family or constraints.allow_one_wave_tiles
        )
        or pipeline_facts is None
        or pipeline_facts.input_dtype_bytes != 2
        or (state.aux_kernel_detected and not edge_pair128_rowvec_aux(state))
        or TCGEN05_TWO_CTA_SEED_PID_TYPE not in state.allowed_pid_types
        or extents is None
        or fragments is None
        or any(value is None or value <= 0 for value in extents)
        or state.device_sm_count <= 0
    ):
        return ()
    m, n, _k = cast("tuple[int, int, int]", extents)
    bm_fragment, bn_fragment, _bk_fragment = fragments
    if not (bm_fragment.low <= 128 <= bm_fragment.high) or -(-m // 256) * -(
        -n // 256
    ) >= (state.device_sm_count // 2):
        # Enough 256-row pairs to put one CTA on every SM: the plain seed
        # and the 256x256 projection cover it.
        return ()
    if constraints.allow_edge_k_tail_family:
        narrow = min(TCGEN05_TWO_CTA_PAIR128_ONE_WAVE_BLOCK_NS)
        if constraints.edge_pair128_only:
            # The 128x128 pairs' own grid sits under the planner's quarter-wave
            # gate, which admits the family for its 64-wide pairs alone
            # (``search_plan.enable_cute_tcgen05_search``). bf16 128x3072x1000
            # with b stored [K, N], of cuBLAS: 24 pairs of 128x128 (48 CTAs)
            # 0.83, the pick of both final selections that kept them; 48 pairs
            # of 128x64 in 2x2 clusters 1.00-1.02.
            widths: tuple[int, ...] = (narrow,)
        else:
            widths = (TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK,)
            if tcgen05_edge_pair128_narrow_width_fits(
                rows=state.matmul_leading_work_multiplier * -(-m // 128),
                n=n,
                num_sms=state.device_sm_count,
            ):
                widths = (*widths, narrow)
    elif surface.paired_pipeline_search_enabled(state) or not _pair128_block_ks(
        state,
        (
            TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K,
            TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K,
        ),
    ):
        # Over whole M tiles the paired-pipeline search runs (and seeds)
        # the 128-row pairs itself; the one-wave family needs a K tile it
        # admits.
        return ()
    else:
        # The one-wave family runs whole N tiles and whole K tiles (only a
        # partial last M tile, which the pair's TMA store clips); a width
        # narrower than 128 only where its grid still holds at most one CTA
        # per SM (it multiplies the tile count).
        rows = state.matmul_leading_work_multiplier * -(-m // 128)
        widths = tuple(
            width
            for width in TCGEN05_TWO_CTA_PAIR128_ONE_WAVE_BLOCK_NS
            if n % width == 0
            and (width >= 128 or 2 * rows * (n // width) <= state.device_sm_count)
        )
    return tuple(
        width for width in widths if bn_fragment.low <= width <= bn_fragment.high
    )


def _block_admits(state: CuteTcgen05Config, axis: int, size: int) -> bool:
    """Whether the kernel's ``axis`` (0 M, 1 N, 2 K) block size admits
    ``size``, for a search repair that sets that block size: the search
    fragment's range holds it, and it is not below the spec's ``min_size``,
    to which strict normalization raises a smaller block size
    (``BlockSizeSpec._normalize``). A compiler ceiling under a registered
    minimum leaves the fragment below that minimum: on bf16 1000x1000x1000,
    ragged in M and N, the search caps M at 128, so
    ``hl.register_block_size(256, 256)`` for M gives the fragment [128, 128]
    over a minimum of 256."""
    indices = facts._matmul_block_indices(state)
    if indices is None:
        return True
    return _block_index_admits(state, indices[axis], size)


def _block_index_admits(state: CuteTcgen05Config, index: int, size: int) -> bool:
    spec = state.config_spec.block_sizes[index]
    fragment = spec._fragment(state.config_spec)
    return spec.min_size <= size and fragment.low <= size <= fragment.high


def _ragged_pair_rows(state: CuteTcgen05Config) -> tuple[int, ...]:
    """The rows of the pairs that ``ragged_pair_searched`` samples. (Where the pairs of
    256 rows clip their tiles, ``_keep_clipped_pair``, they are ``auto`` ones.)"""
    return (128, 256) if state.cluster_m2_search_constraints is None else (128,)


def _clipped_pair_supported(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    """Whether ``config`` runs a 16-bit product on a CTA pair that clips its edges.

    The store of a pair drops the rows and columns past the output, and its loads
    fill K up with zeros, so the pair takes any extents and any epilogue that a
    single CTA takes. The families of ``_fix_cluster_m2_search_config`` name the
    extents they were measured on, and would move the rest to one CTA."""
    view = facts._matmul_config_view(state, config)
    if (
        view is None
        or config.get(TCGEN05_CTA_GROUP_CONFIG_KEY) != "two"
        or config.get("tcgen05_cluster_m") != 2
        or config.get("tcgen05_cluster_n", 1) != 1
        or config.get("pid_type") == "flat"
        or not surface.ragged_pair_searched(state)
    ):
        return False
    blocks, m_index, n_index, k_index = view
    m, n, k = state.matmul_compile_time_static_extents or (None, None, None)
    bm, bn = blocks[m_index], blocks[n_index]
    return (
        isinstance(m, int)
        and isinstance(n, int)
        and isinstance(k, int)
        and bm in _ragged_pair_rows(state)
        and bn in (64, 128, 256)
        and blocks[k_index] == 64
        and (m % 128 != 0 or n % 64 != 0 or k % 64 != 0)
        and m > bm // 2
        and n > bn // 2
    )


def _project_ragged_pair(state: CuteTcgen05Config, config: dict[str, object]) -> bool:
    """Move the tile of a sampled CTA pair to the nearest of the tiles on which a pair
    runs extents that no tile divides (``_clipped_pair_supported``).

    Few samples have one of them. The others, such as [128, 16, 32] for outputs of
    3000 x 64, would go back to one CTA."""
    view = facts._matmul_config_view(state, config, writable=True)
    extents = state.matmul_compile_time_static_extents
    if (
        view is None
        or extents is None
        or config.get("tcgen05_cluster_m") != 2
        or not surface.ragged_pair_searched(state)
    ):
        return False
    block_sizes, *indices = view
    rows = _ragged_pair_rows(state)
    if 256 not in rows and cast("int", block_sizes[indices[0]]) > max(rows):
        # (It has the tile of an ``auto`` pair.)
        return False
    domains = rows, (64, 128, 256), (64,)
    for index, extent, domain in zip(indices, extents, domains, strict=True):
        sampled = cast("int", block_sizes[index])
        sizes = [
            size
            for size in domain
            if _block_index_admits(state, index, size)
            and extent is not None
            and extent > size // 2
        ]
        if not sizes:
            return False
        block_sizes[index] = min(sizes, key=lambda size: abs(size - sampled))
    config["pid_type"] = TCGEN05_TWO_CTA_SEED_PID_TYPE
    return _clipped_pair_supported(state, config)


def _k_tile_outside_kernel_bounds(state: CuteTcgen05Config, block_k: int) -> bool:
    """Whether a CTA-pair repair's ``block_k`` lies outside the kernel's K
    bounds: a plain kernel's K block-size range, or the range a user
    registered (``hl.register_block_size``) for any kernel. An auxiliary
    kernel may otherwise leave the compiler's own K ceiling for its validated
    tile (the narrow CLC aux-TMA tile's 256, above the default K range)."""
    if not state.aux_kernel_detected and not _block_admits(state, 2, block_k):
        return True
    indices = facts._matmul_block_indices(state)
    if indices is None:
        return False
    bounds = state.config_spec.block_sizes[indices[2]].registered_bounds
    return bounds is not None and not bounds[0] <= block_k <= bounds[1]


def _pair128_block_ks(
    state: CuteTcgen05Config, candidates: tuple[int, ...]
) -> tuple[int, ...]:
    """The candidate K tiles of a 128-row pair that the cluster search
    admits and the kernel's K block size allows: a
    ``hl.register_block_size(32, 32)`` K takes none of 64 and 128."""
    constraints = state.cluster_m2_search_constraints
    fragments = facts._matmul_block_fragments(state)
    if constraints is None or fragments is None:
        return ()
    bk_fragment = fragments[2]
    return tuple(
        value
        for value in candidates
        if cluster_m2_bk_is_valid(value, constraints)
        and bk_fragment.low <= value <= bk_fragment.high
    )


def _keep_clipped_pair(state: CuteTcgen05Config, config: dict[str, object]) -> bool:
    """Leave a sampled CTA pair the tile it has, if the pairs of the GEMM clip their tiles
    (``Tcgen05ClusterM2SearchConstraints.clips``) and it is one of theirs: 256 rows, or
    128 of 16-bit operands (``tcgen05_cta_group="two"``), by 64, 128 or 256 columns."""
    constraints = state.cluster_m2_search_constraints
    view = facts._matmul_config_view(state, config)
    if constraints is None or view is None:
        return False
    blocks, m_index, n_index, k_index = view
    bm, bn, bk = blocks[m_index], blocks[n_index], blocks[k_index]
    small = config.get(TCGEN05_CTA_GROUP_CONFIG_KEY) == "two"
    if (
        bm != (TCGEN05_ONE_CTA_MAX_BLOCK_M if small else TCGEN05_TWO_CTA_BLOCK_M)
        or (small and state.matmul_input_dtype is torch.float32)
        or bn not in (64, 128, 256)
        or type(bk) is not int
        or not cluster_m2_bk_is_valid(bk, constraints)
    ):
        return False
    if _cluster_n2_n_tile_refusal(state, config) is not None:
        config["tcgen05_cluster_n"] = 1
    _fix_batched_cluster_n2_search_config(state, config, bn)
    config["pid_type"] = TCGEN05_TWO_CTA_SEED_PID_TYPE
    config.pop("epilogue_subtile", None)
    fit = smem.pair_ab_stage_fit(
        state, config, bm=cast("int", bm), bn=cast("int", bn), bk=bk, cluster_m=2
    )
    stages = config.get("tcgen05_ab_stages", 2)
    if fit > 0 and (type(stages) is not int or stages > fit):
        config["tcgen05_ab_stages"] = fit
    return True


def _project_pair128_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    """Project a sampled explicit CTA pair (``tcgen05_cta_group="two"``)
    on a ``bm <= 128`` tile of a family that admits 128-row pairs onto a
    validated 128-row pair tile: the sampled N tile where the family runs
    it (``plain_pair128_widths``), else its widest; one N tile per pair (no N
    multicast) but for the edge K-tail family's sampled 2x2 cluster, a K tile
    the family admits and an AB depth that fits the pair's SMEM. False when the
    pair is not admitted, no K tile qualifies, or the sample is a 256-row
    tile, which keeps the 256-row projections.
    """
    widths = plain_pair128_widths(state)
    if not widths:
        return False
    view = facts._matmul_config_view(state, config, writable=True)
    if view is None:
        return False
    block_sizes, m_index, n_index, k_index = view
    bm = block_sizes[m_index]
    if not isinstance(bm, int) or isinstance(bm, bool) or bm > 128:
        return False
    constraints = state.cluster_m2_search_constraints
    assert constraints is not None
    bk = block_sizes[k_index]
    edge = constraints.allow_edge_k_tail_family
    # The K tiles the pair's seeds run; the edge family keeps any of its own,
    # and the one-wave family takes the deep 64-wide ring first.
    pair_bks = (
        (TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K, TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K)
        if edge
        else (
            TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K,
            TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K,
        )
    )
    sampled_bk = bk
    if not (
        isinstance(bk, int)
        and not isinstance(bk, bool)
        and cluster_m2_bk_is_valid(bk, constraints)
        and (bk in pair_bks or (edge and bk > max(pair_bks)))
    ):
        bk = next(iter(_pair128_block_ks(state, pair_bks)), None)
        if bk is None:
            return False
    bn = block_sizes[n_index]
    if bn not in widths:
        bn = widths[0]
    block_sizes[m_index] = 128
    block_sizes[n_index] = bn
    block_sizes[k_index] = bk
    config["tcgen05_cluster_m"] = 2
    # The edge K-tail family's pairs keep a sampled 2x2 cluster (A multicast
    # across the two pairs of a cluster) where their N tiles pair; the paired
    # pipeline admits it or the config's own repair drops it
    # (``seeds._paired_pipeline_parameters``). Each CTA streams half its A rows
    # per K step: bf16 128x4096x1000 with b stored [K, N] on 64 pairs of
    # 128x64, of cuBLAS (nvjet 64x64 2-CTA tiles in 2x2 clusters): 0.76 on 2x1
    # clusters, 1.02 on 2x2. The 128-wide pair takes it over a partial last N
    # tile too (``edge_pair128_cluster_n2_is_valid``). The whole-K one-wave
    # family keeps one N tile per pair, as measured.
    if not (
        constraints.allow_edge_k_tail_family
        and config.get("tcgen05_cluster_n", 1) == 2
        and (
            _one_wave_cluster_n2_is_valid(state, bn)
            if bn < 128
            else edge_pair128_cluster_n2_is_valid(state, bn)
        )
    ):
        config["tcgen05_cluster_n"] = 1
    config["tcgen05_acc_stages"] = 2
    config["pid_type"] = TCGEN05_TWO_CTA_SEED_PID_TYPE
    fit = smem.pair_ab_stage_fit(state, config, bm=128, bn=bn, bk=bk, cluster_m=2)
    stages = config.get("tcgen05_ab_stages", 2)
    if isinstance(stages, int) and isinstance(sampled_bk, int) and sampled_bk > bk:
        # A shallower K tile keeps the sampled ring's K depth: normalization
        # sized the sample's stages for its own tile (a 128x128x256 sample
        # asking for 10 stages arrives with 3), which at bk=64 would leave
        # the pair at 3 of its 13 stages.
        stages = stages * sampled_bk // bk
        config["tcgen05_ab_stages"] = stages
    if fit > 0 and (not isinstance(stages, int) or stages > fit):
        config["tcgen05_ab_stages"] = fit
    config.pop("epilogue_subtile", None)
    return True


def _normalize_split_k(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """Keep ``tcgen05_split_k`` at 1 unless the sampled config is a flat
    one-CTA GEMM whose K loop has at least ``split`` tiles, on whole tiles
    or the flat-edge TMA path (``split_k_flat_edge_tma``), a 4-CTA cluster
    split ``_cluster_split_k_refusal`` admits, or a persistent pid type's
    split into scheduler units ``_persistent_split_k_refusal`` admits.

    The strict pass (``fix_invalid=False``) refuses an explicit split on the
    facts it shares with the split-K pipeline's envelope in ``cute_mma``:
    the pid type, a body whose only side effect is the tile store
    (``split_k_plain_body``) and a K loop at least ``split`` tiles deep.
    The pipeline keeps the plan facts the config layer cannot see (the
    one-CTA TMA pipeline, the tile family, one epilogue warp group).
    Under ``split_k_reduction="none"`` no split is kept (or, strictly,
    accepted).
    """
    split = config.get(TCGEN05_SPLIT_K_CONFIG_KEY, 1)
    searched = state.search_enabled and bool(surface.split_k_search_choices(state))
    if (
        not isinstance(split, int)
        or split <= 1
        # The workspace schedule replaces the whole GEMM launch.
        or config.get("cute_split_k_workspace")
    ):
        if fix_invalid:
            # Off the search surface the knob is absent (a coverage witness
            # or pinned record must round-trip unchanged); on it, it reads 1.
            if searched:
                config[TCGEN05_SPLIT_K_CONFIG_KEY] = 1
            else:
                config.pop(TCGEN05_SPLIT_K_CONFIG_KEY, None)
        return
    if state.split_k_reduction == "none":
        # Off the surface (``split_k_search_choices``): the knob is absent.
        if not fix_invalid:
            raise InvalidConfig(
                f"{TCGEN05_SPLIT_K_CONFIG_KEY}={split} splits the K loop, which "
                "split_k_reduction='none' disallows"
            )
        config.pop(TCGEN05_SPLIT_K_CONFIG_KEY, None)
        return
    if config.get("pid_type", "flat") in ("flat", "xyz") and state.prologue_active:
        if not fix_invalid:
            raise InvalidConfig(
                f"{TCGEN05_SPLIT_K_CONFIG_KEY}={split} with fused operand "
                "prologues requires a persistent pid_type"
            )
        if searched:
            config[TCGEN05_SPLIT_K_CONFIG_KEY] = 1
        else:
            config.pop(TCGEN05_SPLIT_K_CONFIG_KEY, None)
        return
    if tcgen05_cluster_split_k(config) > 1:
        # The 4-CTA cluster's pairs split the tile's K (``tcgen05_split_k=2``
        # on ``tcgen05_cluster_m=2, tcgen05_cluster_n=2``), or a one-CTA
        # tile's ``(1, S, 1)`` cluster does (``tcgen05_split_k_cluster``,
        # which ``_normalize_split_k_cluster`` has kept only where it is
        # admitted).
        reason = (
            _one_cta_cluster_split_k_refusal(state, config, split)
            if tcgen05_cluster_split_k_one_cta(config)
            else _cluster_split_k_refusal(state, config)
        )
        if reason is None:
            return
        if not fix_invalid:
            raise InvalidConfig(reason)
        if searched:
            config[TCGEN05_SPLIT_K_CONFIG_KEY] = 1
        else:
            config.pop(TCGEN05_SPLIT_K_CONFIG_KEY, None)
        return
    if not fix_invalid:
        reason = _split_k_refusal(state, config, split)
        if reason is not None:
            raise InvalidConfig(reason)
        return
    if config.get("pid_type", "flat") != "flat":
        # A persistent pid type: each split is a unit of the persistent
        # scheduler (``_persistent_split_k_refusal``).
        if not (
            split in surface.split_k_search_choices(state)
            and _persistent_split_k_refusal(state, config, split) is None
        ):
            if searched:
                config[TCGEN05_SPLIT_K_CONFIG_KEY] = 1
            else:
                config.pop(TCGEN05_SPLIT_K_CONFIG_KEY, None)
        return
    view = facts._matmul_config_view(state, config)
    extents = state.matmul_compile_time_static_extents
    valid = (
        split in surface.split_k_search_choices(state)
        # the flat exchange's counters take power-of-two splits
        and not split & (split - 1)
        and view is not None
        and extents is not None
        and config.get("tcgen05_cluster_m", 1) == 1
        and config.get("tcgen05_cluster_n", 1) == 1
    )
    if valid:
        assert view is not None and extents is not None
        block_sizes, m_index, n_index, k_index = view
        bm, bn, bk = (block_sizes[index] for index in (m_index, n_index, k_index))
        k = cast("tuple[int, int, int]", extents)[2]
        valid = (
            # The tile must run the one-CTA tcgen05 MMA (a 256-row flat
            # tile falls off tcgen05, and so does one narrower than the
            # MMA's N, a small-N GEMM's scalar fallback: neither could
            # split).
            bm in (64, TCGEN05_ONE_CTA_MAX_BLOCK_M)
            and isinstance(bk, int)
            and bk > 0
            and -(-k // bk) >= split
            and isinstance(bm, int)
            and isinstance(bn, int)
            and bn >= facts._tcgen05_min_block_n(state)
            and surface.split_k_tiles_supported(state, bm=bm, bn=bn, bk=bk)
        )
    if not valid:
        if searched:
            config[TCGEN05_SPLIT_K_CONFIG_KEY] = 1
        else:
            config.pop(TCGEN05_SPLIT_K_CONFIG_KEY, None)


def _normalize_split_k_exchange(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """Keep ``tcgen05_split_k_exchange="output"`` (the K-split cluster's
    partials sent rounded to the 16-bit output dtype) only on a cluster split
    (``tcgen05_cluster_split_k``) where ``surface.split_k_exchange_admitted``:
    ``split_k_reduction="output"`` and a 16-bit output.  Elsewhere the knob
    reads "accumulator" on the search surface and is absent off it."""
    value = config.get(
        TCGEN05_SPLIT_K_EXCHANGE_CONFIG_KEY, TCGEN05_SPLIT_K_EXCHANGE_ACCUMULATOR
    )
    if value == TCGEN05_SPLIT_K_EXCHANGE_ACCUMULATOR:
        return
    if not surface.split_k_exchange_admitted(state):
        reason = (
            f'{TCGEN05_SPLIT_K_EXCHANGE_CONFIG_KEY}="output" rounds split-K partials '
            "to the output dtype: it needs split_k_reduction='output' and a 16-bit "
            "output"
        )
    elif tcgen05_cluster_split_k(config) == 1 or tcgen05_cluster_split_k_one_cta(
        config
    ):
        # (the one-CTA cluster's exchange takes fp32 partials only)
        reason = (
            f'{TCGEN05_SPLIT_K_EXCHANGE_CONFIG_KEY}="output" applies to '
            f"{TCGEN05_SPLIT_K_CONFIG_KEY}=2 on tcgen05_cluster_m=2, "
            "tcgen05_cluster_n=2"
        )
    else:
        return
    if not fix_invalid:
        raise InvalidConfig(reason)
    if state.search_enabled and surface.split_k_exchange_search_enabled(state):
        config[TCGEN05_SPLIT_K_EXCHANGE_CONFIG_KEY] = (
            TCGEN05_SPLIT_K_EXCHANGE_ACCUMULATOR
        )
    else:
        config.pop(TCGEN05_SPLIT_K_EXCHANGE_CONFIG_KEY, None)


def _fallback_cluster_refusal(
    state: CuteTcgen05Config, config: dict[str, object]
) -> str | None:
    """What a ``tcgen05_fallback_cluster`` config lacks, judged from its keys
    and the bind-time facts, or ``None``: a CtaGroup.TWO 4-CTA cluster whose
    pairs take two N tiles, on the persistent pipeline of the static or CLC
    scheduler (standalone, or unmerged multi-root ``tcgen05_region_pid_types``
    with no region split-K and every persistent region on a 256- or 512-row
    pair tile), over an unbatched GEMM without an operand prologue (or an SMEM
    side K-reduction) whose epilogue loads no exact-shape 2-D auxiliary tensor
    (``surface.fallback_cluster_search_enabled``), or over a grouped worklist
    whose pairs take two column tiles
    (``grouped_worklist_fallback_cluster_admitted``;
    ``cute_mma._fallback_cluster_refusal`` judges the rendered plan)."""
    if not (
        config.get("tcgen05_cluster_m", 1) == 2
        and config.get("tcgen05_cluster_n", 1) == 2
        and config.get(TCGEN05_CTA_GROUP_CONFIG_KEY, "auto") != "one"
        and tcgen05_cluster_split_k(config) == 1
    ):
        return (
            "a CtaGroup.TWO 4-CTA cluster (tcgen05_cluster_m=2, "
            "tcgen05_cluster_n=2) whose pairs take two N tiles (no tcgen05_split_k)"
        )
    grouped = config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) is not None
    region_pid_types = (
        surface._region_pid_types(state, config)
        if state.materialized_matmul_block_ids and config.get("pid_type") == "flat"
        else None
    )
    if region_pid_types is not None:
        if config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True:
            return "unmerged region launches (tcgen05_merge_roots=False)"
        splits = config.get(TCGEN05_REGION_SPLIT_K_CONFIG_KEY)
        if isinstance(splits, list) and any(type(s) is int and s > 1 for s in splits):
            return "no per-region split-K (tcgen05_region_split_k=1)"
        if all(p == "flat" for p in region_pid_types) or not all(
            p
            in (
                "flat",
                "persistent_blocked",
                "persistent_interleaved",
                TCGEN05_REGION_PID_TYPE_CLC,
            )
            for p in region_pid_types
        ):
            return "the persistent pipeline on the static or CLC scheduler"
        if (
            not surface.fallback_cluster_search_enabled(state)
            or config.get(TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY, 0) != 0
        ):
            return "an unbatched GEMM whose epilogue loads no exact-shape 2-D auxiliary tensor"
        blocks = config.get("block_sizes")
        if not isinstance(blocks, list):
            return "the 256- or 512-row CTA pair tile (block_m in (256, 512))"
        for axes, pid_type in zip(
            state.materialized_matmul_block_ids, region_pid_types, strict=True
        ):
            if pid_type == "flat":
                continue
            mi = facts._config_block_index(state, axes[0])
            if (
                mi is None
                or mi >= len(blocks)
                or blocks[mi]
                not in (TCGEN05_TWO_CTA_BLOCK_M, 2 * TCGEN05_TWO_CTA_BLOCK_M)
            ):
                return "the 256- or 512-row CTA pair tile (block_m in (256, 512))"
        return None
    if config.get("pid_type") not in (
        "persistent_blocked",
        "persistent_interleaved",
    ) or (
        # (A grouped config's model follows its pid type unless it names
        # CLC, which ``grouped_worklist_fallback_cluster_admitted`` refuses:
        # a sampled one still holds the flat default here.)
        not grouped
        and config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY, "static_persistent")
        not in (
            Tcgen05PersistenceModel.STATIC_PERSISTENT.value,
            Tcgen05PersistenceModel.CLC_PERSISTENT.value,
        )
    ):
        return "the persistent pipeline on the static or CLC scheduler"
    if (
        state.prologue_active
        and config.get(TCGEN05_A_SOURCE_CONFIG_KEY) == TCGEN05_A_SOURCE_TMEM
    ):
        return "a kernel without a TMEM-A operand prologue"
    view = facts._matmul_config_view(state, config)
    if grouped:
        if not grouped_worklist_fallback_cluster_admitted(state, config):
            return (
                "the device-table N,M worklist of CTA pairs on the static "
                "scheduler (no runtime-direct, full-coverage, row-union, "
                "balanced-worker, D-shift or resident-multiplier schedule)"
            )
    elif (
        not surface.fallback_cluster_search_enabled(state)
        or config.get(TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY, 0) != 0
    ):
        return (
            "an unbatched GEMM whose epilogue loads no exact-shape 2-D auxiliary tensor"
        )
    if view is None or view[0][view[1]] not in (
        # (a grouped worklist's pairs run the 256-row carrier alone:
        # ``grouped_column_lanes_supported``)
        (TCGEN05_TWO_CTA_BLOCK_M,)
        if grouped
        else (TCGEN05_TWO_CTA_BLOCK_M, 2 * TCGEN05_TWO_CTA_BLOCK_M)
    ):
        return (
            "the 256-row CTA pair tile (block_m=256)"
            if grouped
            else "the 256- or 512-row CTA pair tile (block_m in (256, 512))"
        )
    return None


def grouped_worklist_fallback_cluster_admitted(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    """Whether a grouped worklist config may run two CTA pairs per cluster
    (``tcgen05_cluster_n=2`` with ``tcgen05_fallback_cluster``): the N,M
    worklist of CTA pairs that searches the device table on the static
    scheduler, with one weight matrix for every group and an even count of
    output column tiles (``grouped_column_lanes_supported``).  A cluster's pairs take adjacent
    column tiles of one source-row tile and share that tile's packed rows
    by multicast; the kernels of the other grouped schedules (a host tile
    table, the full-coverage fold, the row union, balanced workers, the
    bounded D shift, more than one resident cluster per SM pair) address
    one pair per scheduler unit."""
    view = facts._matmul_config_view(state, config)
    profile = (
        None
        if view is None
        else resolve_tcgen05_grouped_worklist_mma_profile(
            config, block_k=view[0][view[3]]
        )
    )
    return (
        config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) == TCGEN05_GROUPED_MODE_WORKLIST_NM
        and config.get("tcgen05_grouped_worklist_orientation", "nm") == "nm"
        and state.grouped_column_lanes_supported
        and profile is not None
        and profile.cluster_m == 2
        and not _is_grouped_clc_config(config)
        and config.get(TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY, False) is False
        and config.get(
            TCGEN05_GROUPED_FULL_COVERAGE_CONFIG_KEY, TCGEN05_GROUPED_FULL_COVERAGE_OFF
        )
        == TCGEN05_GROUPED_FULL_COVERAGE_OFF
        and config.get(GROUPED_ROW_UNION_KEY, False) is False
        and config.get(TCGEN05_GROUPED_BALANCED_WORKERS_CONFIG_KEY, False) is False
        and config.get(TCGEN05_GROUPED_D_SHIFT_CONFIG_KEY, False) is False
        and config.get(TCGEN05_GROUPED_PREFIX_ADAPTIVE_N_CONFIG_KEY, False) is False
        and config.get("num_sm_multiplier", 1) == 1
    )


def _fix_grouped_worklist_cluster_n(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """A sample of a grouped kernel whose pairs can run two to a cluster
    keeps ``tcgen05_cluster_n=2`` only as the preferred cluster of a pair
    fallback (``_fallback_cluster_refusal``) or on an M,N worklist, which
    pairs N tiles itself: the search carries the coordinate for the
    fallback's sake (``grouped_column_lanes_supported``), and no other
    grouped schedule of such a kernel has a tile for the second pair. A
    grouped kernel without that flag has no such coordinate to repair: its
    samples keep what its own surface drew."""
    if (
        state.grouped_worklist_smem_facts is not None
        and state.grouped_column_lanes_supported
        and config.get("tcgen05_cluster_n", 1) != 1
        and config.get(TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY) is not True
        and config.get("tcgen05_grouped_worklist_orientation", "nm") != "mn"
    ):
        config["tcgen05_cluster_n"] = 1


def _standalone_clc_launched_clusters(
    state: CuteTcgen05Config, config: dict[str, object]
) -> int | None:
    """Launched CLC cluster count on grid z for a standalone GEMM (unbatched or
    batched), matching ``scheduler_pids._tcgen05_num_work_clusters_expr(...,
    pad_to_swizzle=True)``: only scheduler dim 1 rounds up to
    ``tcgen05_l2_swizzle_size``. Exact for ``CtaGroup.TWO`` pairs and 1-CTA
    ``(1, 1)`` grids (conservative upper bound for 1-CTA ``cluster_m=2``).
    Returns ``None`` when not applicable."""
    if (
        config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
        != Tcgen05PersistenceModel.CLC_PERSISTENT.value
        or state.grouped_worklist_smem_facts is not None
        or _is_grouped_runtime_direct_clc_config(config)
        or _is_grouped_mailbox_clc_config(config)
        or state.matmul_compile_time_static_extents is None
    ):
        return None
    view = facts._matmul_config_view(state, config)
    if view is None:
        return None
    m, n, _k = state.matmul_compile_time_static_extents
    bm = view[0][view[1]]
    tile_n = config.get(TILE_N_KEY, 0)
    bn = (
        tile_n
        if isinstance(tile_n, int) and not isinstance(tile_n, bool) and tile_n > 0
        else view[0][view[2]]
    )
    cm = config.get("tcgen05_cluster_m", 1)
    cn = config.get("tcgen05_cluster_n", 1)
    if not (
        isinstance(m, int)
        and isinstance(n, int)
        and isinstance(bm, int)
        and not isinstance(bm, bool)
        and bm > 0
        and isinstance(bn, int)
        and not isinstance(bn, bool)
        and bn > 0
        and isinstance(cm, int)
        and not isinstance(cm, bool)
        and cm > 0
        and isinstance(cn, int)
        and not isinstance(cn, bool)
        and cn > 0
    ):
        return None
    m_clusters = -(-m // bm)
    n_tiles = -(-n // bn)
    swizzle = config.get(TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY, 1)
    pad = (
        swizzle
        if isinstance(swizzle, int) and not isinstance(swizzle, bool) and swizzle > 1
        else 1
    )
    if state.matmul_block_ids is None:
        return None
    m_id, n_id, _k_id = state.matmul_block_ids
    axis_extents: dict[int, int] = {m_id: m_clusters, n_id: n_tiles}
    default_ids: list[int] = [m_id, n_id]
    if state.matmul_has_leading_passthrough:
        batch = state.matmul_leading_work_multiplier
        if not isinstance(batch, int) or isinstance(batch, bool) or batch <= 0:
            return None
        block_b = 1
        lead_id = state.matmul_leading_block_id
        if lead_id is not None:
            lead_idx = facts._config_block_index(state, lead_id)
            if lead_idx is not None and lead_idx < len(view[0]):
                cand_b = view[0][lead_idx]
                if (
                    isinstance(cand_b, int)
                    and not isinstance(cand_b, bool)
                    and cand_b > 0
                ):
                    block_b = cand_b
            axis_extents[lead_id] = -(-batch // block_b)
            default_ids = [lead_id, m_id, n_id]
        else:
            axis_extents[-1] = batch
            default_ids = [-1, m_id, n_id]
    # Build the PID axis order from the matching LoopOrderSpec permuted by its
    # effective loop_order (exactly as ``tile_strategy`` lays out ``pid_info``).
    pid_ids = default_ids
    expected_set = set(default_ids)
    loop_orders = config.get("loop_orders")
    for idx, lo_spec in enumerate(state.config_spec.loop_orders):
        if set(lo_spec.block_ids) == expected_set:
            base_ids = list(lo_spec.block_ids)
            if (
                isinstance(loop_orders, list)
                and idx < len(loop_orders)
                and isinstance(loop_orders[idx], list)
                and len(loop_orders[idx]) == len(base_ids)
            ):
                order = loop_orders[idx]
                if all(
                    isinstance(pos, int)
                    and not isinstance(pos, bool)
                    and 0 <= pos < len(base_ids)
                    for pos in order
                ):
                    pid_ids = [base_ids[pos] for pos in order]
                else:
                    pid_ids = base_ids
            else:
                pid_ids = base_ids
            break
    dims = [axis_extents[axis_id] for axis_id in pid_ids]
    if state.matmul_has_leading_passthrough and len(dims) == 3:
        raster = config.get(TCGEN05_BATCH_RASTER_CONFIG_KEY)
        if raster == TCGEN05_BATCH_RASTER_SLOWEST:
            dims = [dims[1], dims[2], dims[0]]
        elif cn == 2:
            dims = [dims[0], dims[2], dims[1]]
    if cn > 1:
        dims[1] = -(-dims[1] // cn)
    dims[1] = -(-dims[1] // pad) * pad
    launched = dims[0] * dims[1]
    if len(dims) == 3:
        launched *= dims[2]
    return launched


def _normalize_standalone_clc_grid_z(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """Enforce CUDA's 65,535 grid-z cap (``TCGEN05_CLC_MAX_GRID_CLUSTERS``)
    for standalone CLC launches (unbatched or batched, plain or aux, fallback
    or non-fallback): repair to ``static_persistent`` in search, refuse
    explicit configs."""
    launched = _standalone_clc_launched_clusters(state, config)
    if launched is None or launched <= TCGEN05_CLC_MAX_GRID_CLUSTERS:
        return
    if fix_invalid:
        config[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY] = (
            Tcgen05PersistenceModel.STATIC_PERSISTENT.value
        )
        if (
            config.get(TCGEN05_STRATEGY_CONFIG_KEY)
            == Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
            and config.get(TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY, 0) == 0
            and config.get(TCGEN05_WARP_SPEC_STORE_WARPS_KEY, 0) == 0
        ):
            config[TCGEN05_STRATEGY_CONFIG_KEY] = (
                Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value
            )
            config[TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY] = 0
        config.pop(TCGEN05_CLC_QUERY_PACING_CONFIG_KEY, None)
        config.pop(TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY, None)
        return
    raise InvalidConfig(
        f"tcgen05_persistence_model='clc_persistent' needs at most "
        f"{TCGEN05_CLC_MAX_GRID_CLUSTERS} launched clusters on grid z "
        f"(got {launched})"
    )


def _normalize_fallback_cluster(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """Keep ``tcgen05_fallback_cluster`` (the 4-CTA cluster launched with
    its pair as the fallback) where ``_fallback_cluster_refusal`` admits it.
    Elsewhere the knob reads False on the search surface and is absent off it."""
    if config.get(TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY) is not True:
        return
    refusal = _fallback_cluster_refusal(state, config)
    if refusal is None:
        return
    if not fix_invalid:
        raise InvalidConfig(
            f"{TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY}=True needs {refusal}"
        )
    if state.search_enabled and surface.fallback_cluster_searched(state):
        config[TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY] = False
    else:
        config.pop(TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY, None)


def _normalize_split_k_cluster(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """Keep ``tcgen05_split_k_cluster`` (a one-CTA tile's K splits on the
    S CTAs of a ``(1, S, 1)`` cluster, ``tcgen05_cluster_split_k_one_cta``)
    only where ``_one_cta_cluster_split_k_refusal`` admits it.

    The strict pass refuses it on the config's own terms: beside a split
    other than 2, 4, 8 or 16, on a clustered tile, or where the refusal names
    a reason.  The fix pass drops it there (the flat grid's split, which
    ``_normalize_split_k`` judges next, may still keep the split) and
    wherever no split is set, so the search times no duplicate of the
    flat or unsplit kernel under the key.
    """
    if config.get(TCGEN05_SPLIT_K_CLUSTER_CONFIG_KEY) is not True:
        return
    split = config.get(TCGEN05_SPLIT_K_CONFIG_KEY, 1)
    reason: str | None
    if not isinstance(split, int) or split <= 1:
        reason = (
            f"{TCGEN05_SPLIT_K_CLUSTER_CONFIG_KEY} needs "
            f"{TCGEN05_SPLIT_K_CONFIG_KEY} in "
            f"{TCGEN05_ONE_CTA_CLUSTER_SPLIT_K_CHOICES!r}"
        )
    elif not tcgen05_cluster_split_k_one_cta(config):
        reason = (
            f"{TCGEN05_SPLIT_K_CLUSTER_CONFIG_KEY} splits a one-CTA tile "
            "(tcgen05_cluster_m=1, tcgen05_cluster_n=1) over "
            f"{TCGEN05_SPLIT_K_CONFIG_KEY} in "
            f"{TCGEN05_ONE_CTA_CLUSTER_SPLIT_K_CHOICES!r} CTAs"
        )
    elif state.split_k_reduction == "none":
        reason = (
            f"split_k_reduction='none' disallows {TCGEN05_SPLIT_K_CLUSTER_CONFIG_KEY}"
            " (it splits the K loop over CTAs)"
        )
    else:
        reason = _one_cta_cluster_split_k_refusal(state, config, split)
        if reason is None and not _one_cta_cluster_split_k_smem_fits(state, config):
            # The receive buffer (up to 7/8 of the tile in fp32) shares the
            # SMEM with the AB ring: the fix pass keeps the deepest ring that
            # fits beside it.
            stages = config.get("tcgen05_ab_stages", 2)
            fitting = (
                next(
                    (
                        depth
                        for depth in range(stages - 1, 1, -1)
                        if _one_cta_cluster_split_k_smem_fits(
                            state, {**config, "tcgen05_ab_stages": depth}
                        )
                    ),
                    None,
                )
                if fix_invalid and isinstance(stages, int)
                else None
            )
            if fitting is not None:
                config["tcgen05_ab_stages"] = fitting
                return
            reason = (
                f"{TCGEN05_SPLIT_K_CONFIG_KEY}={split} on a one-CTA "
                f"{TCGEN05_SPLIT_K_CLUSTER_CONFIG_KEY} cluster needs its receive "
                "buffer to fit the shared memory beside "
                f"tcgen05_ab_stages={stages}"
            )
    if reason is None:
        return
    if not fix_invalid:
        raise InvalidConfig(reason)
    _drop_split_k_cluster(state, config)


def _drop_split_k_cluster(state: CuteTcgen05Config, config: dict[str, object]) -> None:
    """Turn ``tcgen05_split_k_cluster`` off: set ``False`` where the search
    samples splits (the key is part of its space), else removed."""
    if state.search_enabled and bool(surface.split_k_search_choices(state)):
        config[TCGEN05_SPLIT_K_CLUSTER_CONFIG_KEY] = False
    else:
        config.pop(TCGEN05_SPLIT_K_CLUSTER_CONFIG_KEY, None)


def _one_cta_cluster_split_k_smem_fits(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    """Whether a one-CTA K-split cluster config's AB ring, C ring (if any) and
    receive buffer fit the CTA's shared memory (``smem._config_arena_fits``,
    which adds the buffer and drops the C ring for the thread-owned direct
    store)."""
    view = facts._matmul_config_view(state, config)
    if view is None:
        return False
    blocks, m_index, n_index, k_index = view
    bm, bn, bk = blocks[m_index], blocks[n_index], blocks[k_index]
    stages = config.get("tcgen05_ab_stages", 2)
    c_stages = config.get("tcgen05_c_stages", 2)
    if not all(type(value) is int for value in (bm, bn, bk, stages, c_stages)):
        return False
    splits = tcgen05_cluster_split_k(config)
    thread_owned = tcgen05_one_cta_cluster_split_k_config_thread_owned(
        config, bm=cast("int", bm), bn=cast("int", bn), splits=splits
    )
    subtile = (
        None
        if thread_owned
        else tcgen05_one_cta_cluster_split_k_subtile(
            bm=cast("int", bm),
            bn=cast("int", bn),
            splits=splits,
        )
    )
    return smem._config_arena_fits(
        state,
        config,
        bm=cast("int", bm),
        bn=cast("int", bn),
        bk=cast("int", bk),
        cluster_m=1,
        ab_stages=cast("int", stages),
        c_stages=0 if thread_owned else cast("int", c_stages),
        epi_subtile_n=None if subtile is None else subtile[1],
    )


def _one_cta_cluster_split_k_refusal(
    state: CuteTcgen05Config, config: dict[str, object], split: int
) -> str | None:
    """Why a one-CTA tile cannot split its K over the ``split`` CTAs of a
    ``(1, split, 1)`` cluster (``tcgen05_split_k_cluster``), judged from the
    config keys and the bind-time facts ``cute_mma``'s envelope reads, or
    ``None``: the cluster split's envelope (``_cluster_split_k_refusal``) on
    the role-local persistent one-CTA pipeline, and either a subtile-owned
    TMA-store partition (``tcgen05_one_cta_cluster_split_k_subtile``) of an output
    that TMA stores to its last element, or a thread-owned direct store
    (``tcgen05_one_cta_cluster_split_k_thread_owned``)."""
    reason = _cluster_split_k_refusal(state, config, split=split)
    if reason is not None:
        return reason
    view = facts._matmul_config_view(state, config)
    assert view is not None
    blocks, m_index, n_index, _k_index = view
    bm, bn = blocks[m_index], blocks[n_index]
    prefix = (
        f"{TCGEN05_SPLIT_K_CONFIG_KEY}={split} on a one-CTA "
        f"{TCGEN05_SPLIT_K_CLUSTER_CONFIG_KEY} cluster needs "
    )
    if bm not in (64, TCGEN05_ONE_CTA_MAX_BLOCK_M):
        return prefix + "the one-CTA tcgen05 MMA (block_m 64 or 128)"
    assert isinstance(bm, int) and isinstance(bn, int)
    thread_owned = tcgen05_one_cta_cluster_split_k_config_thread_owned(
        config, bm=bm, bn=bn, splits=split
    )
    if (
        not thread_owned
        and tcgen05_one_cta_cluster_split_k_subtile(bm=bm, bn=bn, splits=split) is None
    ):
        return prefix + (
            "either 32- or 16-column epilogue subtiles in a multiple of "
            f"{split} or a thread-owned direct-store tile (block_n a multiple "
            f"of 8, block_m * block_n <= 64 * 128), not {bm}x{bn}"
        )
    if not thread_owned and not state.outputs_end_in_packets:
        return prefix + (
            f"{TCGEN05_C_STORE_MODE_CONFIG_KEY}={TCGEN05_C_STORE_MODE_DIRECT!r} for an "
            "output whose rows end inside a 16-byte packet, which TMA does not store"
        )
    if (
        config.get(TCGEN05_EPI_SUBTILE_N_CONFIG_KEY) is not None
        or any(config.get(key) is not None for key in TCGEN05_LAYOUT_OVERRIDES_KEYS)
        # a hierarchical (radix) destination stores on its own subtile
        or state.matmul_radix_store is not None
    ):
        # codegen picks the subtile (``tcgen05_one_cta_cluster_split_k_subtile``
        # or the default direct-store subtile)
        return prefix + (
            f"its own epilogue subtile: no {TCGEN05_EPI_SUBTILE_N_CONFIG_KEY}, "
            "layout override or hierarchical destination"
        )
    return None


def _cluster_split_k_refusal(
    state: CuteTcgen05Config, config: dict[str, object], *, split: int = 2
) -> str | None:
    """Why a cluster cannot split the tile's K (``tcgen05_cluster_split_k``),
    judged from the config keys and the bind-time facts ``cute_mma``'s
    envelope reads, or ``None``: the role-local persistent pipeline on the
    static scheduler with one A/B-load warp and one 4-warp epilogue group,
    over a plain unbatched single-accumulator (non-dual-B) GEMM of whole
    tiles whose K splits into ``split`` whole slices of ``block_k``.  Where
    TMA clips the tiles of one CTA (``facts.one_cta_clips``) the CTAs of a
    cluster take any tiles and share out any number of K tiles: K = 4100 has
    129 of 32 steps, of which CTA 0 of 16 takes 9 and each other one 8."""
    view = facts._matmul_config_view(state, config)
    extents = state.matmul_compile_time_static_extents
    is_one_cta = tcgen05_cluster_split_k_one_cta(config)
    reason = (
        f"{TCGEN05_SPLIT_K_CONFIG_KEY}={split} on a one-CTA "
        f"{TCGEN05_SPLIT_K_CLUSTER_CONFIG_KEY} cluster needs "
        if is_one_cta
        else f"{TCGEN05_SPLIT_K_CONFIG_KEY}=2 on a tcgen05_cluster_n=2 cluster needs "
    )
    if state.dual_b_count > 1:
        # Dual-B epilogues hold two accumulators per tile and do not go through
        # store_epilogue's cluster split-K exchange (only flat split-K reduces).
        return (
            reason
            + "a single-accumulator GEMM (dual-B supports pid_type='flat' split-K only)"
        )
    if (
        config.get("pid_type") not in ("persistent_blocked", "persistent_interleaved")
        or config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY, "static_persistent")
        != "static_persistent"
        or config.get(TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY, 1) != 1
        or any(
            config.get(key, 0) != 0
            for key in (
                TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY,
                TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY,
                TCGEN05_WARP_SPEC_STORE_WARPS_KEY,
            )
        )
        or config.get(TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY, 1) != 1
        or config.get(TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY, 1) != 1
        or epi_warps_knob(config) != 4
    ):
        return reason + (
            "the static persistent scheduler (a persistent pid_type, no "
            "scheduler, C-input or store warp, tcgen05_l2_swizzle_size=1) with "
            "one A/B-load warp and one 4-warp epilogue group"
        )
    if state.persistent_reserved_sms > 0:
        # The grid runs one cluster per tile (``Tcgen05PersistentProgramIDs``),
        # whatever the SMs ``persistent_reserved_sms`` keeps free.
        return reason + "no reserved SMs (persistent_reserved_sms=0)"
    if state.dual_b_count > 1:
        return reason + "a non-dual-B GEMM (dual-B supports flat one-CTA split-K only)"
    if not state.split_k_plain_body or state.matmul_has_leading_passthrough:
        # A tile body with another side effect would run it on both pairs.
        return reason + "a plain unbatched GEMM whose only effect is the tile store"
    if (
        state.aux_kernel_detected
        or config.get(TCGEN05_EPI_ROUND_SUBTILES_CONFIG_KEY, 1) != 1
    ):
        # The exchange sums the partials ahead of an epilogue over the
        # accumulator alone (``store_epilogue``'s split-K exchange loop).
        return reason + (
            "an epilogue over the accumulator alone (no auxiliary tensor) "
            "storing one subtile per round"
        )
    if view is None or extents is None:
        return reason + "compile-time static extents"
    blocks, m_index, n_index, k_index = view
    bm, bn, bk = blocks[m_index], blocks[n_index], blocks[k_index]
    c_store_mode = config.get(
        TCGEN05_C_STORE_MODE_CONFIG_KEY, TCGEN05_C_STORE_MODE_NORMAL
    )
    thread_owned = (
        is_one_cta
        and type(bm) is int
        and type(bn) is int
        and tcgen05_one_cta_cluster_split_k_config_thread_owned(
            config, bm=bm, bn=bn, splits=split
        )
    )
    # The subtile-owned exchange renders in the TMA-store epilogue only
    # (``normal`` + TMA-provable output); the thread-owned one-CTA exchange
    # stores directly with ``CopyR2GOp`` (``normal`` or ``direct``, TMA inputs
    # only). Diagnostic ``skip_epilogue_store`` drops the exchange and is
    # refused for both.
    if thread_owned:
        if c_store_mode not in (
            TCGEN05_C_STORE_MODE_NORMAL,
            TCGEN05_C_STORE_MODE_DIRECT,
        ):
            return reason + (
                "a non-suppressed store mode "
                f"({TCGEN05_C_STORE_MODE_CONFIG_KEY} in "
                f"({TCGEN05_C_STORE_MODE_NORMAL!r}, "
                f"{TCGEN05_C_STORE_MODE_DIRECT!r}))"
            )
        if not (
            state.matmul_inputs_tma_provable
            or (state.prologue_active and state.swap_ab)
            or (
                is_one_cta
                and facts.one_cta_clips(state)
                and config.get(TCGEN05_PROLOGUE_PRECOPY_CONFIG_KEY) is True
            )
        ):
            return reason + "TMA-loaded A and B operands"
    else:
        if c_store_mode != TCGEN05_C_STORE_MODE_NORMAL:
            return reason + (
                "the TMA-store epilogue its pairs exchange their partials in "
                f"({TCGEN05_C_STORE_MODE_CONFIG_KEY}={TCGEN05_C_STORE_MODE_NORMAL!r})"
            )
        if not state.matmul_operands_tma_provable:
            return reason + (
                "TMA-loaded operands and an output a TensorMap addresses (16-byte "
                "aligned bases and outer strides) for its TMA-store epilogue"
            )
    m_dim, n_dim, k = cast("tuple[int, int, int]", extents)
    padded_narrow_n_ok = (
        thread_owned
        and type(m_dim) is int
        and type(n_dim) is int
        and type(k) is int
        and type(bm) is int
        and type(bn) is int
        and type(bk) is int
        and tcgen05_swapped_prologue_padded_n(
            is_swapped_prologue=state.prologue_active and state.swap_ab,
            is_two_cta=False,
            m=m_dim,
            n=n_dim,
            k=k,
            bm=bm,
            bn=bn,
            bk=bk,
        )
    )
    if is_one_cta and facts.one_cta_clips(state):
        if not (isinstance(k, int) and type(bk) is int and -(-k // bk) >= split):
            return reason + f"at least {split} K tiles"
        return None
    if not (
        type(bm) is int
        and type(bn) is int
        and type(bk) is int
        and isinstance(k, int)
        and (facts._static_full_tiles(state, bm=bm, bn=bn, bk=bk) or padded_narrow_n_ok)
        and k % (split * bk) == 0
    ):
        return reason + (
            f"whole tiles and a K that splits into {split} whole slices of block_k"
        )
    return None


def _persistent_split_k_refusal(
    state: CuteTcgen05Config, config: dict[str, object], split: int
) -> str | None:
    """Why ``tcgen05_split_k=split`` cannot split a persistent pid type's
    tiles, judged from the config keys and the bind-time facts ``cute_mma``'s
    envelope reads, or ``None``: the role-local persistent pipeline (one-CTA
    or the CtaGroup.TWO pair, ``tcgen05_cluster_n=1``) on the static
    scheduler of co-resident CTAs with one epilogue warp group storing
    through the TMA-store epilogue, over a plain unbatched single-accumulator
    (non-dual-B) GEMM of whole tiles with at least ``split`` K tiles.  Each
    split is a unit of the persistent scheduler
    (``CuteTcgen05MatmulPlan.persistent_split_k``)."""
    reason = f"{TCGEN05_SPLIT_K_CONFIG_KEY}={split} on a persistent pid type needs "
    if state.dual_b_count > 1:
        # Dual-B epilogues hold two accumulators per tile and do not implement
        # the persistent split-K slab exchange (only flat split-K is supported).
        return (
            reason
            + "a single-accumulator GEMM (dual-B supports pid_type='flat' split-K only)"
        )
    if (
        config.get("pid_type") not in ("persistent_blocked", "persistent_interleaved")
        or config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY, "static_persistent")
        != "static_persistent"
        or any(
            config.get(key, 0) != 0
            for key in (
                TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY,
                TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY,
                TCGEN05_WARP_SPEC_STORE_WARPS_KEY,
            )
        )
        or config.get(TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY, 1) != 1
        or config.get(TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY, 1) != 1
        or config.get("tcgen05_cluster_n", 1) != 1
        or config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True
    ):
        return reason + (
            "the static persistent scheduler (a persistent pid_type, no "
            "scheduler, C-input or store warp, one A/B-load warp, "
            "tcgen05_cluster_n=1, no merged roots) with one epilogue warp group"
        )
    if config.get("num_sm_multiplier", 1) != 1:
        # A reducer waits on the producers of its tile, dealt to other CTAs:
        # a grid past the co-resident CTAs leaves them to a second hardware
        # wave that the waiting reducers keep from starting.
        return reason + "a grid of co-resident CTAs (num_sm_multiplier=1)"
    if state.dual_b_count > 1:
        return reason + "a non-dual-B GEMM (dual-B supports flat one-CTA split-K only)"
    if not state.split_k_plain_body or state.matmul_has_leading_passthrough:
        # A tile body with another side effect would run it once per split.
        return reason + "a plain unbatched GEMM whose only effect is the tile store"
    if (
        state.aux_kernel_detected
        or config.get(TCGEN05_EPI_ROUND_SUBTILES_CONFIG_KEY, 1) != 1
    ):
        return reason + (
            "an epilogue over the accumulator alone (no auxiliary tensor) "
            "storing one subtile per round"
        )
    if (
        config.get(TCGEN05_C_STORE_MODE_CONFIG_KEY, TCGEN05_C_STORE_MODE_NORMAL)
        != TCGEN05_C_STORE_MODE_NORMAL
    ):
        # (the producers copy TMEM out through the store's own partition,
        # which the direct store and the diagnostic store modes do not set up)
        return reason + (
            "the TMA-store epilogue whose store the last split runs "
            f"({TCGEN05_C_STORE_MODE_CONFIG_KEY}={TCGEN05_C_STORE_MODE_NORMAL!r})"
        )
    if not state.matmul_operands_tma_provable:
        return reason + (
            "TMA-loaded operands and an output a TensorMap addresses (16-byte "
            "aligned bases and outer strides) for its TMA-store epilogue"
        )
    view = facts._matmul_config_view(state, config)
    extents = state.matmul_compile_time_static_extents
    if view is None or extents is None:
        return reason + "compile-time static extents"
    blocks, m_index, n_index, k_index = view
    bm, bn, bk = blocks[m_index], blocks[n_index], blocks[k_index]
    m_dim, n_dim, k = cast("tuple[int, int, int]", extents)
    padded_narrow_n_ok = (
        type(m_dim) is int
        and type(n_dim) is int
        and type(k) is int
        and type(bm) is int
        and type(bn) is int
        and type(bk) is int
        and tcgen05_swapped_prologue_padded_n(
            is_swapped_prologue=state.prologue_active and state.swap_ab,
            is_two_cta=config.get("tcgen05_cluster_m", 1) != 1,
            m=m_dim,
            n=n_dim,
            k=k,
            bm=bm,
            bn=bn,
            bk=bk,
        )
    )
    eff_bk = bk * 2 if (type(bk) is int and state.prologue_paired_k) else bk
    if not (
        type(bm) is int
        and type(bn) is int
        and type(bk) is int
        and type(eff_bk) is int
        and isinstance(k, int)
        and (
            facts._static_full_tiles(state, bm=bm, bn=bn, bk=eff_bk)
            or padded_narrow_n_ok
        )
        and -(-k // eff_bk) >= split
    ):
        return reason + f"whole tiles and at least {split} K tiles"
    cluster_m = config.get("tcgen05_cluster_m", 1)
    if cluster_m == 4:
        return reason + "tcgen05_cluster_m in (1, 2)"
    if cluster_m == 2 and not facts._config_is_two_cta_mma(
        state, config, bm=bm, cluster_m=cluster_m
    ):
        # The clustered one-CTA family runs no role-local pipeline.
        return reason + "one CTA per tile or the CtaGroup.TWO pair"
    if bm > 128 * (2 if cluster_m == 2 else 1):
        # An M-paired tile (``tcgen05_m_subtile_count`` 2: block_m 512 on the
        # pair) drains two accumulators per unit; the exchange covers one.
        return reason + "one accumulator per tile (block_m at most 128 per CTA)"
    return None


def _split_k_refusal(
    state: CuteTcgen05Config, config: dict[str, object], split: int
) -> str | None:
    """Why ``tcgen05_split_k=split`` cannot render, judged from the config
    keys and bind-time facts the split-K pipeline reads, or ``None``."""
    if config.get("pid_type", "flat") != "flat":
        return _persistent_split_k_refusal(state, config, split)
    if split & (split - 1):
        # The flat exchange's ever-growing counters take power-of-two splits.
        return (
            f"{TCGEN05_SPLIT_K_CONFIG_KEY}={split} on pid_type='flat' needs a "
            "power-of-two split"
        )
    k_tiles = split
    view = facts._matmul_config_view(state, config)
    extents = state.matmul_compile_time_static_extents
    if (
        view is not None
        and extents is not None
        and config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) is None
    ):
        blocks, m_index, n_index, k_index = view
        bm, bn, bk = blocks[m_index], blocks[n_index], blocks[k_index]
        k = cast("tuple[int, int, int]", extents)[2]
        if type(bk) is int and bk > 0 and isinstance(k, int) and k > 0:
            k_tiles = -(-k // bk)
        if (
            type(bm) is int
            and type(bn) is int
            and type(bk) is int
            and not surface.split_k_tiles_supported(state, bm=bm, bn=bn, bk=bk)
        ):
            return (
                f"{TCGEN05_SPLIT_K_CONFIG_KEY}={split} splits whole tiles only "
                "without the flat-edge TMA path (cute_flat_edge_tma), which "
                "stores the partial tiles' K tails and edges"
            )
    if (
        config.get("pid_type", "flat") == "flat"
        and state.split_k_plain_body
        # a batched GEMM (a batch of one too) leaves the search's choices,
        # except dual-B which sizes its split-K output tiles by batch * M * N
        and (not state.matmul_has_leading_passthrough or state.dual_b_count > 1)
        and k_tiles >= split
    ):
        return None
    return (
        f"{TCGEN05_SPLIT_K_CONFIG_KEY}={split} requires the flat "
        "one-CTA tcgen05 TMA pipeline over a plain rank-2 GEMM (pid_type='flat', "
        "tcgen05_cluster_m=1, tcgen05_cluster_n=1, one epilogue warp group) "
        f"with at least {split} K tiles"
    )


def _fix_split_k_workspace_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """With the workspace schedule off, its stage and partition knobs are
    inert: a sample reads their defaults so the search does not compile
    one plain kernel per inert value."""
    if config.get(WORKSPACE_KEY):
        return
    if STAGES_KEY in config:
        config[STAGES_KEY] = 2
    if PARTITIONS_KEY in config:
        config[PARTITIONS_KEY] = 1


def _fix_split_k_workspace_geometry_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """A workspace sample runs the tile the projections leave it, which they
    may have rewritten (``_fix_cluster_m2_search_config`` puts a sampled
    ``tcgen05_cluster_m=2`` on the 256x256 pair tile): keep it on what the
    schedule's partition producer runs (``repair_workspace_geometry``)."""
    spec = state.config_spec
    geometry = cast("WorkspaceGeometry | None", spec.cute_split_k_workspace_geometry)
    if geometry is not None:
        repair_workspace_geometry(
            config, functools.partial(geometry.max_stages, spec.block_sizes)
        )


def _two_cta_block_n_cap(state: CuteTcgen05Config) -> int:
    cap = TCGEN05_TWO_CTA_BLOCK_N // state.dual_b_count
    if state.dual_b_count > 1:
        fragments = facts._matmul_block_fragments(state)
        if fragments is not None and fragments[1].high < cap:
            cap = fragments[1].high
    return cap


def _dense_swap_ab_m64_two_cta_admissible(state: CuteTcgen05Config) -> bool:
    """Whether ``state`` is a wide-N 16-bit M=64 GEMM eligible for swapped
    2-CTA ``128x64x{128,64}`` under ``tcgen05_swap_ab=True``."""
    extents = state.matmul_compile_time_static_extents
    return (
        surface.dense_swap_ab_search_enabled(state)
        and state.matmul_input_dtype in (torch.float16, torch.bfloat16)
        and extents is not None
        and isinstance(extents[0], int)
        and isinstance(extents[1], int)
        and extents[0] == TCGEN05_ONE_CTA_MIN_BLOCK_M
        and extents[1] >= TCGEN05_SWAP_AB_M64_MIN_N
        and extents[1] % 64 == 0
    )


def _fix_cluster_m2_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    if not (state.search_enabled and config.get("tcgen05_cluster_m") == 2):
        return
    if _clipped_pair_supported(state, config):
        # (no store of a pair is split into subtiles, see below)
        config.pop("epilogue_subtile", None)
        return
    if config.get(SWAP_AB_KEY) is True and _dense_swap_ab_m64_two_cta_admissible(state):
        return
    if n_edge_cluster_schedule_config_supported(state, config):
        return
    if state.full_tile_added_pairing and _full_tile_schedule_config_supported(
        state, config
    ):
        config["pid_type"] = "persistent_interleaved"
        config.pop("epilogue_subtile", None)
        return
    if _fanout_pair_search_config_supported(state, config):
        # A sampled CTA pair carrying the proved shared fanout keeps the
        # pair geometry its budgets admit (a 16-bit pair N tile, two C
        # stages, role-local monolithic SIMT aux loads; see
        # ``_pair_fanout_refusal``). The projections below
        # -- the canonical 256x256 tile and the aux-TMA producer regime --
        # are calibrated for the single-output residual family and would
        # drop the fanout, so a two-output kernel's pair recipe was never
        # measured by the search.
        config.pop("epilogue_subtile", None)
        return
    config_view = facts._matmul_config_view(state, config, writable=True)
    if config_view is None:
        is_clc = (
            (state.tile_factor is not None or state.prologue_active)
            and config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
            == Tcgen05PersistenceModel.CLC_PERSISTENT.value
            and surface._clc_persistence_search_enabled(state)
        )
        if (
            (
                (state.tile_factor is not None or state.staged_epilogue)
                and config.get(TCGEN05_CTA_GROUP_CONFIG_KEY) == "two"
                and surface.paired_pipeline_search_enabled(state)
            )
            or (state.prologue_active and state.prologue_fixed_k)
            or is_clc
        ):
            ro_view = facts._matmul_config_view(state, config)
            specs = facts._matmul_axis_specs(state)
            raw_blocks = config.get("block_sizes")
            if (
                ro_view is not None
                and specs is not None
                and isinstance(raw_blocks, list)
            ):
                v_blocks, mi, ni, ki = ro_view
                bm_cur = v_blocks[mi]
                bn_cur = v_blocks[ni]
                bk_cur = v_blocks[ki]
                tf = state.tile_factor
                if specs[0][0] is not None:
                    bm_cur = 256 if bm_cur == 256 else 128
                    raw_blocks[specs[0][0]] = bm_cur
                elif tf is not None and tf.axis == "m" and bm_cur not in (128, 256):
                    unit_m = tf.logical_size * tf.paired_scale
                    valid_mf = [
                        f for f in tf.allowed_factors if unit_m * f in (128, 256)
                    ]
                    if valid_mf:
                        f_pick = max(valid_mf)
                        config[TCGEN05_TILE_FACTOR_CONFIG_KEY] = f_pick
                        bm_cur = unit_m * f_pick
                        if tf.secondary_block_id is not None:
                            bn_cur = tf.secondary_logical_size * f_pick
                if specs[1][0] is not None:
                    if bn_cur not in (64, 128, 256):
                        bn_cur = 128
                        raw_blocks[specs[1][0]] = bn_cur
                elif tf is not None and tf.axis == "n" and bn_cur not in (64, 128, 256):
                    unit_n = tf.logical_size * tf.paired_scale
                    valid_nf = [
                        f for f in tf.allowed_factors if unit_n * f in (64, 128, 256)
                    ]
                    if valid_nf:
                        f_pick = max(valid_nf)
                        config[TCGEN05_TILE_FACTOR_CONFIG_KEY] = f_pick
                        bn_cur = unit_n * f_pick
                if specs[2][0] is not None and bk_cur not in (64, 128, 256):
                    bk_cur = 64
                    raw_blocks[specs[2][0]] = bk_cur
                if (
                    bm_cur in (128, 256)
                    and bn_cur in (64, 128, 256)
                    and bk_cur in (64, 128, 256)
                    and (
                        config.get(TCGEN05_CTA_GROUP_CONFIG_KEY) == "two"
                        or (
                            bm_cur == TCGEN05_TWO_CTA_BLOCK_M
                            and (
                                bn_cur == TCGEN05_TWO_CTA_BLOCK_N
                                or state.prologue_active
                            )
                        )
                    )
                ):
                    if (
                        config.get("tcgen05_cluster_n", 1) == 2
                        and not state.matmul_has_leading_passthrough
                        and not _one_wave_cluster_n2_is_valid(state, bn_cur)
                        and tcgen05_cluster_split_k(config) == 1
                    ):
                        config["tcgen05_cluster_n"] = 1
                    if not is_clc:
                        config["pid_type"] = "persistent_blocked"
                    else:
                        config["pid_type"] = TCGEN05_TWO_CTA_SEED_PID_TYPE
                    config.pop("epilogue_subtile", None)
                    return
        config["tcgen05_cluster_m"] = 1
        return
    block_sizes, m_index, n_index, k_index = config_view
    if _prologue_wide_n_allowed(
        state,
        config,
        bm=block_sizes[m_index],
        bn=block_sizes[n_index],
        bk=(64 if config.get("tcgen05_cluster_n", 1) == 2 else block_sizes[k_index]),
    ):
        if config.get("tcgen05_cluster_n", 1) == 2 or block_sizes[k_index] not in (
            64,
            128,
        ):
            block_sizes[k_index] = 64
        config["tcgen05_acc_stages"] = 2
        config["pid_type"] = "persistent_blocked"
        config.pop("epilogue_subtile", None)
        return
    if config.get(
        TCGEN05_CTA_GROUP_CONFIG_KEY
    ) == "two" and surface.paired_pipeline_search_enabled(state):
        # This family uses the sampled MMA geometry rather than the
        # historical automatic 256x256 cluster projection.
        block_sizes[m_index] = 256 if block_sizes[m_index] == 256 else 128
        if block_sizes[n_index] not in (64, 128, 256):
            block_sizes[n_index] = 128
        if block_sizes[k_index] not in (64, 128, 256):
            block_sizes[k_index] = 64
        whole_n = batched_pair128_whole_n_tile(state)
        if whole_n is not None and block_sizes[m_index] == 128:
            # A batched matrix's N runs on one pair tile, over k-blocks of
            # ``batched_pair128_block_k`` with the sampled ring's bytes, and
            # a matrix of one such tile over K <= 128 beside a four-stage C
            # ring (``batched_pair128_c_stages``); the AB ring is refitted
            # below (``_validate_direct_entry_ab_stage_envelope``).
            block_sizes[n_index] = whole_n
            c_stages = batched_pair128_c_stages(state)
            if c_stages is not None:
                config["tcgen05_c_stages"] = c_stages
            # (the k-block is 64, 128 or 256 from the clamp above)
            sampled_k = cast("int", block_sizes[k_index])
            block_k = batched_pair128_block_k(state, sampled_k)
            ab_stages = config.get("tcgen05_ab_stages")
            if block_k != sampled_k and type(ab_stages) is int:
                config["tcgen05_ab_stages"] = ab_stages * sampled_k // block_k
            block_sizes[k_index] = block_k
        # A sampled 2x2 multicast cluster stays where the projected pair
        # tile pairs whole N tiles (the config layer refuses an odd count;
        # a batched sample is projected by
        # ``_fix_batched_cluster_n2_search_config``).
        if (
            config.get("tcgen05_cluster_n", 1) == 2
            and not state.matmul_has_leading_passthrough
            and not _one_wave_cluster_n2_is_valid(state, block_sizes[n_index])
            # (a K-split cluster covers one N tile, any N tile count:
            # ``tcgen05_cluster_split_k``)
            and tcgen05_cluster_split_k(config) == 1
        ):
            config["tcgen05_cluster_n"] = 1
        config["pid_type"] = "persistent_blocked"
        config.pop("epilogue_subtile", None)
        return

    def is_grouped_worklist_two_cta() -> bool:
        return (
            config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
            == TCGEN05_GROUPED_MODE_WORKLIST_NM
            and (
                config.get("tcgen05_cluster_n", 1) == 1
                # (the 4-CTA cluster with its pair fallback: judged by
                # ``_normalize_fallback_cluster`` once the tile is final)
                or tcgen05_fallback_cluster_shape(config) is not None
                or (
                    config.get("tcgen05_cluster_n", 1) == 2
                    and config.get("tcgen05_grouped_worklist_orientation", "nm") == "mn"
                    and state.grouped_device_worklist_supported
                    and resolve_tcgen05_grouped_worklist_mma_profile(
                        config, block_k=block_sizes[k_index]
                    )
                    is not None
                )
            )
            and block_sizes[m_index] == state.grouped_carrier_bm
            and block_sizes[n_index] in (state.grouped_carrier_bn, 128)
            and block_sizes[k_index] in TCGEN05_GROUPED_WORKLIST_BLOCK_K_CHOICES
            and config.get(
                TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY,
                TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT,
            )
            in TCGEN05_GROUPED_WORKLIST_TWO_CTA_SOURCE_M_TILE_CHOICES
        )

    constraints = state.cluster_m2_search_constraints
    if is_grouped_worklist_two_cta():
        # The selected worklist source-M family owns the validated physical
        # 256x32/128/224/256 MMA profile and its K envelope independently of
        # the generic cluster-M2 policy. Compiler seeds widen the
        # otherwise-narrow pid fragment, so keep this exact family even
        # when generic constraints reject it or are absent.
        config["pid_type"] = TCGEN05_TWO_CTA_SEED_PID_TYPE
        config.pop("epilogue_subtile", None)
        return
    if constraints is None:
        config["tcgen05_cluster_m"] = 1
        return
    if TCGEN05_TWO_CTA_SEED_PID_TYPE not in state.allowed_pid_types:
        config["tcgen05_cluster_m"] = 1
        return
    if constraints.clips and _keep_clipped_pair(state, config):
        return
    if constraints.allow_single_k_tile:
        # Single partial K tile (32 < K < 64) on a persistent CtaGroup.TWO
        # 256x64 2x1 schedule: project onto the single 64-deep K box and
        # 256x64 pair tile so both seeds and sampled cluster_m=2 candidates
        # survive canonicalization.
        block_sizes[m_index] = TCGEN05_TWO_CTA_BLOCK_M
        block_sizes[n_index] = 64
        block_sizes[k_index] = TCGEN05_WHOLE_K_TILE_MIN
        config["tcgen05_cluster_n"] = 1
        config["pid_type"] = TCGEN05_TWO_CTA_SEED_PID_TYPE
        config.pop("epilogue_subtile", None)
        return
    edge_k_tail_family = constraints.allow_edge_k_tail_family
    is_narrow_clc_aux_tma = _is_clc_aux_tma_narrow_n_request(state, config)
    # The aux-TMA producer pair on the family's 256-wide tile
    # (``_aux_tma_edge_pair_request``).
    aux_tma_pair = (
        edge_k_tail_family
        and not is_narrow_clc_aux_tma
        and _aux_tma_edge_pair_request(state, config)
    )
    if edge_k_tail_family:
        # Plain (no-aux) kernels may keep a sampled deep-AB bk (the
        # bk=64/ab=5 family, see _plain_edge_deep_ab_stages), and so may
        # the aux-TMA producer pair (``_AUX_TMA_EDGE_PAIR_BLOCK_KS``); the
        # other aux kernels stay projected onto their validated bk=128/256
        # regimes.
        sampled_bk = block_sizes[k_index]
        if not (
            (
                not state.aux_kernel_detected
                or (aux_tma_pair and sampled_bk in _AUX_TMA_EDGE_PAIR_BLOCK_KS)
                # (a row-vector epilogue's explicit 128-row pair:
                # ``edge_pair128_rowvec_aux``, projected below)
                or (
                    config.get(TCGEN05_CTA_GROUP_CONFIG_KEY) == "two"
                    and plain_pair128_admitted(state)
                )
            )
            and isinstance(sampled_bk, int)
            and not isinstance(sampled_bk, bool)
            and cluster_m2_bk_is_valid(sampled_bk, constraints)
        ):
            fallback_bk = (
                TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_K
                if is_narrow_clc_aux_tma
                else TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K
            )
            if _k_tile_outside_kernel_bounds(state, fallback_bk):
                # A kernel whose K bounds leave out the family's K tile
                # (hl.register_block_size(32, 32) against 128) keeps the
                # one-CTA tile: the pair would run a K tile the kernel never
                # allowed (block_sizes [128, 256, 256] for a [32, 32] K).
                config["tcgen05_cluster_m"] = 1
                return
            block_sizes[k_index] = fallback_bk
    bk = block_sizes[k_index]
    if not isinstance(bk, int) or isinstance(bk, bool):
        config["tcgen05_cluster_m"] = 1
        return
    if constraints.whole_k and bk < constraints.static_k:
        # A sampled pair over a split one-K-tile K keeps the pair on K in
        # one k-block (``Tcgen05ClusterM2SearchConstraints.whole_k``).
        block_sizes[k_index] = bk = constraints.static_k
    if not cluster_m2_bk_is_valid(bk, constraints):
        config["tcgen05_cluster_m"] = 1
        return
    config["pid_type"] = TCGEN05_TWO_CTA_SEED_PID_TYPE
    # The tcgen05 CtaGroup.TWO MMA path does not emit the per-block-id
    # indices/masks that a fused epilogue subtile needs, so a sampled
    # ``epilogue_subtile`` on a cluster_m=2 candidate raises
    # ``BackendUnsupported`` at codegen. Drop it here (rather than letting
    # the candidate fail to compile and waste autotune budget) -- every
    # cluster_m=2 search candidate that survives to this point is committed
    # to the 2-CTA path. The edge-family prefixes below also pop it for
    # their sub-paths; doing it once here covers the full-tile and
    # small-grid paths too.
    config.pop("epilogue_subtile", None)
    if state.dual_b_count > 1:
        fragments = facts._matmul_block_fragments(state)
        bm_high = (
            fragments[0].high if fragments is not None else TCGEN05_TWO_CTA_BLOCK_M
        )
        if bm_high < TCGEN05_TWO_CTA_BLOCK_M:
            n_cap = _two_cta_block_n_cap(state)
            allowed_ns = tuple(
                bn
                for bn in (32, 64, 128)
                if bn <= n_cap and _block_admits(state, 1, bn)
            )
            allowed_ks = tuple(
                bk
                for bk in _pair128_block_ks(state, (64, 128))
                if not _k_tile_outside_kernel_bounds(state, bk)
            )
            if not _block_admits(state, 0, 128) or not allowed_ns or not allowed_ks:
                config["tcgen05_cluster_m"] = 1
                return
            config[TCGEN05_CTA_GROUP_CONFIG_KEY] = "two"
            block_sizes[m_index] = 128
            if block_sizes[n_index] not in allowed_ns:
                block_sizes[n_index] = 64 if 64 in allowed_ns else allowed_ns[-1]
            if block_sizes[k_index] not in allowed_ks:
                block_sizes[k_index] = allowed_ks[0]
            _fix_batched_cluster_n2_search_config(state, config, block_sizes[n_index])
            return
    if config.get(TCGEN05_CTA_GROUP_CONFIG_KEY) == "two" and (
        _project_pair128_search_config(state, config)
    ):
        # 128-row pairs (the edge and one-wave families of a plain 16-bit
        # GEMM, ``plain_pair128_widths``): the sampled explicit pair keeps
        # its 128-row tile at a width the family runs instead of the
        # 256-row projections below (the one-wave tiles, the 256x256 pair).
        return
    if constraints.edge_pair128_only:
        # The edge family's 64-wide pairs are the only two-CTA geometry
        # admitted on this shape (its 128x128 and 256x256 grids would idle
        # most SMs); any other sample keeps its tile on one CTA.
        config["tcgen05_cluster_m"] = 1
        return
    # fp8 small-grid family: a sampled bm<=128 routes to the fp8-validated
    # per-CTA 64xbn 2-CTA tile (bm=128/bn=128) instead of the bm=256 full
    # tile, which underfills the device on small/wave-limited fp8 GEMMs. The
    # bm=256 full tile is still reachable from a sampled bm>128. The codegen
    # + runtime own this tile via ``_tcgen05_use_2cta_instrs``
    # (``bm == 128 and is_fp8``). Edge+K-tail candidates keep the bm=256
    # double-edge family unconditionally.
    sampled_bm = block_sizes[m_index]
    if (
        constraints.allow_fp8_small_grid
        and not constraints.one_wave_only
        and not edge_k_tail_family
        and isinstance(sampled_bm, int)
        and not isinstance(sampled_bm, bool)
        and sampled_bm <= TCGEN05_TWO_CTA_FP8_SMALL_GRID_BLOCK_M
    ):
        block_sizes[m_index] = TCGEN05_TWO_CTA_FP8_SMALL_GRID_BLOCK_M
        block_sizes[n_index] = TCGEN05_TWO_CTA_FP8_SMALL_GRID_BLOCK_N
        return
    if (
        constraints.allow_one_wave_tiles
        and not edge_k_tail_family
        and not is_narrow_clc_aux_tma
        # Exact-shape (source-C) epilogues keep the validated 256x256
        # aux-TMA regime (``_fix_aux_tma_full_tile_search_config``: the
        # TMA aux producer and its C-input warp); a sample on the SIMT aux
        # load without that warp reads its tile per subtile from global
        # memory and takes the narrow tiles like any other epilogue.
        and (
            not state.exact_shape_aux_kernel_detected
            or (
                config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY, TCGEN05_AUX_LOAD_MODE_SIMT)
                == TCGEN05_AUX_LOAD_MODE_SIMT
                and config.get(TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY, 0) == 0
            )
        )
        and _one_wave_two_cta_tile_is_valid(
            state, block_sizes[m_index], block_sizes[n_index]
        )
    ):
        # One-wave family: a sampled 256 x {128, 64} CtaGroup.TWO tile
        # keeps its narrow N (the 256x256 projection would leave most SMs
        # idle on these shapes).  cluster_n=2 needs an even N tile count.
        if (
            config.get("tcgen05_cluster_n", 1) == 2
            and not _one_wave_cluster_n2_is_valid(state, block_sizes[n_index])
            and tcgen05_cluster_split_k(config) == 1
        ):
            config["tcgen05_cluster_n"] = 1
        return
    if constraints.one_wave_only:
        # The one-wave tiles are the only two-CTA geometry admitted on
        # this shape (its 256x256 grid would idle most SMs); any other
        # sample keeps its tile on one CTA.
        config["tcgen05_cluster_m"] = 1
        return
    if (
        not edge_k_tail_family
        and not is_narrow_clc_aux_tma
        and facts.narrow_n_pair_gemm(state)
    ):
        # A GEMM one narrow N tile wide runs every two-CTA sample on the
        # 256 x N pair: the 256x256 projection would run half of every
        # MMA past N (30000x128x4096 + residual: the 256x128 pair 0.86 of
        # the ATen GEMM, 256x256 samples 10-40% slower and their aux-TMA
        # ones refused).
        block_sizes[m_index] = TCGEN05_TWO_CTA_BLOCK_M
        block_sizes[n_index] = TCGEN05_TWO_CTA_NARROW_BLOCK_N
        return
    sampled_m_pair = block_sizes[m_index] == 2 * TCGEN05_TWO_CTA_BLOCK_M
    multi_output_without_shared_fanout = (
        state.rowvec_aux_facts is not None
        and state.rowvec_aux_facts.output_count > 1
        and config.get(FANOUT_CONFIG_KEY, "off") != "shared"
    )
    m_paired = (
        sampled_m_pair
        and _m_pair_block_m_is_valid(state)
        and not multi_output_without_shared_fanout
        and config.get(TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY, 0) == 0
        and config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY, "simt")
        != TCGEN05_AUX_LOAD_MODE_TMA
    )
    if m_paired:
        # Keep the sampled block_m=512 (M-paired tiles) and pin the knob
        # its codegen envelope requires: both TMEM acc stages repurposed
        # as the pair's accumulators. cluster_n stays searchable in
        # {1, 2} (the 2x2 super-tile).
        config["tcgen05_acc_stages"] = 2
    else:
        block_sizes[m_index] = TCGEN05_TWO_CTA_BLOCK_M
    # Only the fully validated narrow-N CLC+aux-TMA seed may keep
    # block_n=128; other candidates use the canonical block_n=256.
    if is_narrow_clc_aux_tma:
        block_sizes[n_index] = TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_N
    elif state.member_count > 1 and not state.member_major:
        # A members loop's pair stacks the members' tiles into its 256
        # columns: the canonical member tile is the widest that fits.
        member_cap = 1 << (
            (TCGEN05_TWO_CTA_BLOCK_N // state.member_count).bit_length() - 1
        )
        member_bn = block_sizes[n_index]
        if not (isinstance(member_bn, int) and 64 <= member_bn <= member_cap):
            block_sizes[n_index] = member_cap
    else:
        block_sizes[n_index] = _two_cta_block_n_cap(state)
    _fix_batched_cluster_n2_search_config(state, config, block_sizes[n_index])
    # The edge family's pins below are the 256-row pair's. An M-paired
    # tile keeps its sampled rings, tile order (``l2_groupings``, L2
    # swizzle) and acc-wait / C-acquire placements, as over a whole K: on
    # 2048x4096x50264 the pair's ``tcgen05_acc_stages=1`` would turn the
    # 512x256x128 seeds into "block_m=512 (tcgen05 M-paired tiles)
    # requires ... tcgen05_acc_stages=2", and its five-stage deep ring,
    # sized for 256 A rows, would replace the 512x256x64 seeds' three
    # 48 KiB stages.
    if edge_k_tail_family and not m_paired:
        if (
            not state.aux_kernel_detected
            and not is_narrow_clc_aux_tma
            and bk == TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K
        ):
            # Plain deep-AB edge family (bk=64): pin the AB depth to the
            # deepest stage count that still fits next to the TMA-store
            # epilogue's C ring (the measured winner; bf16 5000^3 runs
            # 948 TFLOP/s at ab=5 vs 815 for the legacy bk=128/ab=2
            # projection below). When a ``tma_shifted`` prologue narrows the
            # epilogue subtile to (128, 32) at c_stages == 2, keep its deeper
            # ring (up to 6, bounded by K tiles).
            ab_cur = config.get("tcgen05_ab_stages")
            ext_e = state.matmul_compile_time_static_extents
            k_tiles_e = (
                -(-ext_e[2] // bk)
                if ext_e is not None and type(ext_e[2]) is int and ext_e[2] > 0
                else 6
            )
            if not (
                surface._tma_shifted_prologue(state)
                and _is_explicit_epi_tile_128x32(config)
                and config.get("tcgen05_c_stages", 2) == 2
                and type(ab_cur) is int
                and 2 <= ab_cur <= min(6, max(2, k_tiles_e))
            ):
                config["tcgen05_ab_stages"] = seeds._plain_edge_deep_ab_stages(
                    state, bk
                )
            return
        # This family is pinned to measured production stage/pipeline
        # values after search projection.
        # Placement keys remain available for non-edge diagnostic/search
        # paths, but edge+K-tail candidates do not explore partially
        # mutated placement variants.
        sampled_l2_groupings = config.get("l2_groupings")
        config.update(tcgen05_two_cta_edge_k_tail_seed_overrides())
        if (
            config.get(TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY)
            == TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
        ):
            # The family's accumulator wait sits before the subtile loop,
            # which per-subtile loads cannot precede (strict normalization
            # refuses the pair: ``normalize_pre_pid_type``).
            config[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = (
                TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT
            )
        if state.aux_kernel_detected and facts._has_any_matmul_fact_edge_tile(
            state, config
        ):
            _set_aux_edge_cluster_m2_prefix(config)
        if aux_tma_pair and _is_with_scheduler_c_input_config(config):
            # The producer pair's ring is as deep as fits beside its aux
            # rings (two 128-deep stages, the family's point, or five
            # 64-deep ones on a 16-bit GEMM with one residual).
            ab_stages = aux_tma_edge_pair_ab_stages(state, config)
            if ab_stages is not None:
                config["tcgen05_ab_stages"] = ab_stages
        if _is_clc_aux_tma_config(state, config):
            seeds._set_clc_aux_tma_edge_perf_knobs(state, config)
            if aux_tma_pair and isinstance(sampled_l2_groupings, list):
                # The tile order is the sample's: the walk that suits the
                # shallow ring (groups of eight M tiles) is not the deep
                # ring's (GB300, the GEMM above at four 64-deep stages,
                # groups of 1 / 2 / 4 / 8 / 16: 216.2 / 224.1 / 224.7 /
                # 237.2 / 242.6 us).
                config["l2_groupings"] = list(sampled_l2_groupings)
        if is_narrow_clc_aux_tma:
            config["tcgen05_acc_stages"] = TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_ACC_STAGES
            config["l2_groupings"] = [TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_L2_GROUPING]


def _fix_batched_cluster_n2_search_config(
    state: CuteTcgen05Config, config: dict[str, object], bn: object
) -> None:
    """Project a batched cluster_n=2 sample onto what its codegen admits.

    The batched cluster_n=2 kernel pairs N tiles on the scheduler's
    swapped dim 1 (``program_id``), so it needs whole N-tile pairs and
    the plain raster: the L2-grouped and L2-swizzled pid decodes pair the
    cluster lanes on the first two grid dims, which are (batch, m) on a
    batched grid, and an odd M-tile count under ``l2_groupings > 1``
    hangs the multicast peers (``cute_mma`` rejects both). Odd N-tile
    counts fall back to cluster_n=1; the other samples keep cluster_n=2
    with ``l2_groupings`` of 1 and no L2 swizzle.
    """
    if not (
        state.matmul_has_leading_passthrough and config.get("tcgen05_cluster_n", 1) == 2
    ):
        return
    extents = state.matmul_compile_time_static_extents
    n = extents[1] if extents is not None else None
    if not (
        type(bn) is int
        and isinstance(n, int)
        and bn > 0
        and n % bn == 0
        and (n // bn) % 2 == 0
    ):
        config["tcgen05_cluster_n"] = 1
        return
    groupings = config.get("l2_groupings")
    if isinstance(groupings, list) and any(g != 1 for g in groupings):
        config["l2_groupings"] = [1] * len(groupings)
    if config.get(TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY, 1) != 1:
        config[TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY] = 1


# The logical N tile of a device worklist: the search's projection makes it
# the N block size, and the persistent scheduler's cluster grid counts it.
_GROUPED_WORKLIST_BLOCK_N = 128


def _fix_grouped_program_tile_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """Move a sampled worklist of a program onto a tile whose lanes hold it.

    A program is planned for the tiles in which a lane holds what each of
    its outputs reads (``grouped_worklist_program_tiles``).  Its seeds are of
    those tiles, and codegen refuses a worklist of any other (the program
    has no register plan there), which cost a search the candidate after its
    render.  An M,N sample is of a width some seed has, which is one of the
    tiles.  An N,M sample is not held to the seeds: the search offers both
    orientations wherever the bind has an M,N seed, and either row cluster.
    Such a sample of a tile outside the program's takes the row cluster and
    the row tile of the first seed of an N,M tile inside them; where no
    seed is an N,M worklist it crosses over to M,N, and the M,N projection
    gives it a width and a row tile that a seed has.  A bind without a seed
    to move to keeps the sample, and explicit configs keep the refusal.
    """
    tiles = state.grouped_worklist_program_tiles
    tile = tcgen05_worklist_program_tile(config)
    if not tile[0] or tile in tiles:
        return
    seeds = [
        seed
        for seed in state.config_spec.compiler_seed_configs
        if seed.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) == TCGEN05_GROUPED_MODE_WORKLIST_NM
    ]
    row_key = TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY
    for seed in seeds:
        seeded = tcgen05_worklist_program_tile(seed)
        if seeded[0] and seeded in tiles:
            config["tcgen05_cluster_m"] = seed.get("tcgen05_cluster_m", 1)
            if row_key in seed:
                config[row_key] = seed[row_key]
            else:
                config.pop(row_key, None)
            return
    if any(not tcgen05_worklist_program_tile(seed)[0] for seed in seeds):
        config["tcgen05_grouped_worklist_orientation"] = "mn"
        # (the N,M orientation's inactive width: the projection takes one a
        # seed has)
        config[TCGEN05_GROUPED_WORKLIST_MMA_N_CONFIG_KEY] = None


def _fix_grouped_mn_worklist_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """Project a sampled M,N worklist onto a physical M,N profile.

    Both worklist orientations share the flat search coordinates, so a
    neighbor that crosses over from N,M can carry that orientation's fused K
    tile, its row tile, its single CTA or its inactive ``None`` width, and a
    sampled second N peer need not divide N. Codegen refuses each of them
    (``resolve_tcgen05_grouped_worklist_mma_profile``, the fused-K proof, the
    worklist's complete-N-cluster check and the persistent scheduler's grid
    of whole clusters), which cost such a search the candidate after its
    render. Explicit configs keep the strict refusals.

    A worklist whose rows are placed through a table renders in the M,N
    orientation alone (``grouped_row_placement``): a sample of it in N,M
    crosses over here, and keeps the one output ring depth a placed store,
    which has no ring, is seeded with. A worklist that stores a program of
    its accumulator (``grouped_worklist_program``) has no ring in either
    orientation and keeps that depth too; an N,M sample of it whose lanes do
    not hold the program crosses over as well
    (``_fix_grouped_program_tile_search_config``).

    A panel is rastered inside the index domain of its tile at the binding's
    rows and columns (``grouped_device_panel_index_domain``), which the rows
    of a worklist that places its rows are bounded by nothing else to stay
    in. A sample whose profile leaves it walks the worklist's own order; the
    mixed row order of its panel then goes with the panel
    (``_normalize_grouped_mixed_rows``).
    """
    if (
        not state.search_enabled
        or config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
        != TCGEN05_GROUPED_MODE_WORKLIST_NM
    ):
        return
    if state.grouped_row_placement:
        config["tcgen05_grouped_worklist_orientation"] = "mn"
        config["tcgen05_c_stages"] = 2
    if state.grouped_worklist_program:
        config["tcgen05_c_stages"] = 2
        _fix_grouped_program_tile_search_config(state, config)
    if config.get("tcgen05_grouped_worklist_orientation", "nm") != "mn":
        return
    # Only N,M fuses two logical K tiles into one operand tile.
    config.pop(TCGEN05_GROUPED_AB_TILE_K_CONFIG_KEY, None)
    row_key = TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY
    row = config.get(row_key)
    if type(row) is int and row not in (
        TCGEN05_GROUPED_MN_WORKLIST_SOURCE_M_TILE_CHOICES
    ):
        # The nearest row tile of an M,N worklist the compiler seeded here
        # (a seed without the key issues the M,N default of 128 rows).
        rows = {
            value
            for seed in state.config_spec.compiler_seed_configs
            if seed.get("tcgen05_grouped_worklist_orientation") == "mn"
            and (value := seed.get(row_key, 128))
            in TCGEN05_GROUPED_MN_WORKLIST_SOURCE_M_TILE_CHOICES
        }
        if rows:
            config[row_key] = min(rows, key=lambda value: (abs(value - row), value))
    width_key = TCGEN05_GROUPED_WORKLIST_MMA_N_CONFIG_KEY
    raw_width = config.get(width_key, 256)
    if width_key in config and config[width_key] is None:
        seeded_widths = surface.grouped_mn_search_widths(state)
        effective_width = max(seeded_widths) if seeded_widths else 256
    else:
        effective_width = raw_width
    one_cta_mn = (
        config.get("tcgen05_cluster_m") == 1
        and config.get(row_key, 128)
        in (
            TCGEN05_GROUPED_WORKLIST_WIDE_SOURCE_M_TILE,
            TCGEN05_GROUPED_WORKLIST_MEDIUM_SOURCE_M_TILE,
        )
        and effective_width in (128, 256)
    )
    if one_cta_mn:
        config["tcgen05_cluster_m"] = 1
        config["tcgen05_cluster_n"] = 1
    else:
        config["tcgen05_cluster_m"] = 2
        if config.get(row_key) == TCGEN05_GROUPED_WORKLIST_WIDE_SOURCE_M_TILE:
            config[row_key] = TCGEN05_GROUPED_WORKLIST_MEDIUM_SOURCE_M_TILE
    view = facts._matmul_config_view(state, config)
    if view is None:
        return
    static_ns = [
        fact.static_n
        for fact in state.config_spec.matmul_facts
        if facts._config_block_index(state, fact.n_block_id) == view[2]
    ]

    def pairs(width: object) -> bool:
        # Two N peers walk complete clusters of the physical width, over an
        # even count of the worklist's logical 128-column tiles; cooperative
        # ldst A-sharing (2-CTA M=256, K=64, mma_n in (256, 512)) additionally
        # allows partial final N tiles whenever the physical tile count is even.
        if not (
            type(width) is int
            and width in TCGEN05_GROUPED_MN_WORKLIST_MMA_N_CHOICES
            and bool(static_ns)
        ):
            return False
        bk_raw = view[0][view[3]]
        bk_val = bk_raw if type(bk_raw) is int else 0
        row_val = config.get(row_key, 128)
        return all(
            n is not None
            and (
                mn_worklist_n_pair_is_whole(n, width, _GROUPED_WORKLIST_BLOCK_N)
                or (
                    type(row_val) is int
                    and _grouped_mn_ldst_coop_pairs_n(
                        state,
                        config,
                        n=n,
                        mma_n=width,
                        cluster_m=2,
                        mma_m=row_val,
                        bk=bk_val,
                    )
                )
            )
            for n in static_ns
        )

    if width_key in config and config[width_key] is None:
        # ``None`` is the N,M orientation's inactive width. Take a width the
        # compiler seeded here, one that keeps a sampled N pair if any does.
        widths = surface.grouped_mn_search_widths(state)
        if config.get("tcgen05_cluster_n", 1) == 2:
            widths = tuple(n for n in widths if pairs(n)) or widths
        if widths:
            config[width_key] = max(widths)
        else:
            config.pop(width_key)
    if config.get("tcgen05_cluster_n", 1) == 2 and not pairs(
        config.get(width_key, 256)
    ):
        config["tcgen05_cluster_n"] = 1
    # The panel's index domain, on the profile the sample ends on: after the
    # row tile, the width and the N cluster above.
    extents = state.grouped_panel_extents
    swizzle = config.get(TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY, 1)
    if (
        extents is not None
        and (
            (type(swizzle) is int and swizzle > 1)
            or config.get(GROUPED_PANEL_ALTERNATE_KEY) is not None
        )
        and not grouped_device_panel_index_domain(
            *extents,
            *(
                value if type(value) is int else 0
                for value in (
                    config.get(row_key, 128),
                    config.get(width_key, 256),
                    config.get("tcgen05_cluster_n", 1),
                )
            ),
        )
    ):
        config[TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY] = 1
        config.pop(GROUPED_PANEL_ALTERNATE_KEY, None)
        config.pop(GROUPED_PANEL_RATIO_KEY, None)


def _fix_grouped_nm_weight_descriptor_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """Keep a sampled N,M worklist on the mutable weight descriptor where the
    immutable one cannot map the weights.

    In N,M orientation physical A is the grouped weight. Its immutable
    descriptor (``tcgen05_grouped_full_allocation_a``) needs compact
    ``[group * N, K]`` rows, which a transposed (N-major) view has not, over
    whole physical M tiles of the output features (256 on a CTA pair, 128 or
    64 on one CTA). Codegen refuses the others; the sample keeps its schedule
    and the dynamic descriptor. M,N swaps the operand roles, and explicit
    configs keep the full codegen proof.
    """
    key = TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY
    if (
        config.get(key) is not True
        or config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
        != TCGEN05_GROUPED_MODE_WORKLIST_NM
        or config.get("tcgen05_grouped_worklist_orientation", "nm") != "nm"
    ):
        return
    if state.grouped_device_rhs_n_major:
        config.pop(key)
        return
    view = facts._matmul_config_view(state, config)
    if view is None:
        return
    # (No profile yet: the worklist projection settles the tile, the block
    # K and the cluster, and judges the descriptor again;
    # ``prepare_normalization`` asks ``_grouped_worklist_search_projection``
    # for that answer before the options that depend on it.)
    profile = resolve_tcgen05_grouped_worklist_mma_profile(
        config, block_k=view[0][view[3]]
    )
    if profile is not None and any(
        fact.static_n is not None and fact.static_n % profile.mma_m != 0
        for fact in state.config_spec.matmul_facts
        if facts._config_block_index(state, fact.n_block_id) == view[2]
    ):
        config.pop(key)


def _fix_grouped_worklist_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """Project worklist search neighbors onto the validated logical tile."""
    if not state.search_enabled:
        return
    if config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) != TCGEN05_GROUPED_MODE_WORKLIST_NM:
        return
    source_m_tile = config.get(
        TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY,
        TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT,
    )
    if (
        type(source_m_tile) is not int
        or source_m_tile not in TCGEN05_GROUPED_WORKLIST_DEVICE_SOURCE_M_TILE_CHOICES
    ):
        return
    config_view = facts._matmul_config_view(state, config, writable=True)
    if config_view is None:
        return
    block_sizes, m_index, n_index, k_index = config_view
    block_sizes[m_index] = state.grouped_carrier_bm
    block_sizes[n_index] = state.grouped_carrier_bn
    sampled_bk = block_sizes[k_index]
    block_k_choices = (
        (128,)
        if source_m_tile == TCGEN05_GROUPED_WORKLIST_WIDE_SOURCE_M_TILE
        and config.get("tcgen05_grouped_worklist_orientation", "nm") != "mn"
        else TCGEN05_GROUPED_WORKLIST_BLOCK_K_CHOICES
    )
    known_static_ks = {
        fact.static_k
        for fact in state.config_spec.matmul_facts
        if facts._config_block_index(state, fact.k_block_id) == k_index
        and fact.static_k is not None
    }
    constraints = state.cluster_m2_search_constraints
    if constraints is not None:
        known_static_ks.add(constraints.static_k)
    if known_static_ks:
        # Worklists require exact K divisibility but own an independent
        # stage/tile-count envelope from generic cluster-M2 search. Filter
        # only by that shared structural requirement: importing generic
        # max-tile or edge-tail policy would rewrite valid worklist BKs.
        constrained_choices = tuple(
            block_k
            for block_k in block_k_choices
            if all(static_k % block_k == 0 for static_k in known_static_ks)
        )
        if not constrained_choices:
            static_k_values = tuple(sorted(known_static_ks))
            raise InvalidConfig(
                f"{TCGEN05_GROUPED_MODE_CONFIG_KEY}="
                f"{TCGEN05_GROUPED_MODE_WORKLIST_NM!r} has no supported "
                f"block_k in {TCGEN05_GROUPED_WORKLIST_BLOCK_K_CHOICES} "
                f"that divides every known static K in {static_k_values}"
            )
        block_k_choices = constrained_choices
    block_sizes[k_index] = (
        min(
            block_k_choices,
            key=lambda block_k: (abs(block_k - sampled_bk), block_k),
        )
        if type(sampled_bk) is int
        else block_k_choices[0]
    )
    if source_m_tile == TCGEN05_GROUPED_WORKLIST_WIDE_SOURCE_M_TILE:
        config["tcgen05_cluster_m"] = 1
    elif source_m_tile not in TCGEN05_GROUPED_WORKLIST_ONE_CTA_SOURCE_M_TILE_CHOICES:
        # The established compact source-32 profile also supports CtaGroup.ONE. The
        # reviewed source-224/256 profiles are CtaGroup.TWO even when a
        # pattern neighbor independently mutates the cluster fragment.
        config["tcgen05_cluster_m"] = 2
    # The physical M tile of the weights follows the projected cluster. A
    # descriptor that goes here takes the output shift with it, because
    # codegen requires the descriptor for the shift: the checks ahead of
    # this projection judged both on a profile that any key normalization
    # repairs behind them can hide (a row tile or an MMA height that names
    # no profile). The epilogue rounds and the ring, which read the shift,
    # are judged behind this pass (``_fix_search_config_body``).
    immutable = config.get(TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY) is True
    _fix_grouped_nm_weight_descriptor_search_config(state, config)
    if immutable and TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY not in config:
        config.pop(TCGEN05_GROUPED_D_SHIFT_CONFIG_KEY, None)
    # The projections of this pass read the cluster as well; an M,N sample
    # keeps its CTA pair and complete N clusters through all of them.
    _fix_grouped_mn_worklist_search_config(state, config)
    # Worklist schedules require acc_stages == 2 (smem.py) and only admit a
    # scheduler warp under CLC persistence (clearing stale scheduler-warp state
    # when search mutates persistence_model back to static_persistent).
    if config.get("tcgen05_acc_stages", 2) != 2:
        config["tcgen05_acc_stages"] = 2
    if (
        config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
        != Tcgen05PersistenceModel.CLC_PERSISTENT.value
        and config.get(TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY, 0) == 0
        and config.get(TCGEN05_WARP_SPEC_STORE_WARPS_KEY, 0) == 0
        and (
            config.get(TCGEN05_STRATEGY_CONFIG_KEY)
            == Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
            or config.get(TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY, 0) != 0
        )
    ):
        config[TCGEN05_STRATEGY_CONFIG_KEY] = (
            Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value
        )
        config[TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY] = 0


def _grouped_worklist_search_projection(
    state: CuteTcgen05Config, config: dict[str, object]
) -> dict[str, object]:
    """``config`` as the search's worklist projection leaves it
    (``_fix_grouped_worklist_search_config``), without moving ``config``:
    what a pass that runs before that projection judges a sampled worklist
    on."""
    projected = dict(config)
    block_sizes = config.get("block_sizes")
    if isinstance(block_sizes, list):
        projected["block_sizes"] = [*block_sizes]
    _fix_grouped_worklist_search_config(state, projected)
    return projected


def grouped_worklist_search_uses_two_ctas(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    """Whether a sampled worklist will issue its weights through a CTA-pair copy."""
    normalized = dict(config)
    # Pins reach this proof before ConfigSpec normalizes the per-block
    # sequence. Interpret every supported nesting the same way here.
    if "block_sizes" in normalized:
        normalized["block_sizes"] = flattened_entries(normalized["block_sizes"])
    # Flat search spells the default source tile as None. Normalize the
    # dual-B orientation, cluster and source tile before projecting its carrier.
    key = TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY
    if normalized.get(key) is None:
        normalized.pop(key, None)
    _normalize_grouped_dual_b(state, normalized, fix_invalid=True)
    projected = _grouped_worklist_search_projection(state, normalized)
    view = facts._matmul_config_view(state, projected)
    cluster = projected.get("tcgen05_cluster_m", 1)
    if view is None or not isinstance(cluster, int):
        return False
    sizes, m_axis, _, _ = view
    bm = sizes[m_axis]
    return isinstance(bm, int) and facts._config_is_two_cta_mma(
        state, projected, bm=bm, cluster_m=cluster
    )


def _is_grouped_clc_config(config: dict[str, object]) -> bool:
    return (
        config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) in TCGEN05_GROUPED_MODES
        and config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
        == Tcgen05PersistenceModel.CLC_PERSISTENT.value
    )


def _is_grouped_runtime_direct_clc_config(config: dict[str, object]) -> bool:
    return (
        _is_grouped_clc_config(config)
        and config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
        == TCGEN05_GROUPED_MODE_WORKLIST_NM
        and config.get(TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY) is True
        and TCGEN05_GROUPED_STATIC_PROBLEM_SIGNATURE_CONFIG_KEY not in config
    )


def _is_grouped_mailbox_clc_config(config: dict[str, object]) -> bool:
    return (
        _is_grouped_clc_config(config)
        and config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
        == TCGEN05_GROUPED_MODE_WORKLIST_NM
        and config.get(TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY) is not True
        and TCGEN05_GROUPED_STATIC_PROBLEM_SIGNATURE_CONFIG_KEY not in config
    )


def _normalize_grouped_full_coverage(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    fix_invalid: bool,
    validate_schedule: bool = False,
) -> None:
    key = TCGEN05_GROUPED_FULL_COVERAGE_CONFIG_KEY
    value = config.get(key, TCGEN05_GROUPED_FULL_COVERAGE_OFF)
    source_m_tile = config.get(TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY)
    if (
        source_m_tile == TCGEN05_GROUPED_WORKLIST_WIDE_SOURCE_M_TILE
        and config.get("tcgen05_grouped_worklist_orientation", "nm") != "mn"
        and value != TCGEN05_GROUPED_FULL_COVERAGE_DENSE_LOCAL
    ):
        raise InvalidConfig("source64 requires the proved grouped dense-local profile")
    if value == TCGEN05_GROUPED_FULL_COVERAGE_OFF:
        config.pop(key, None)
        return
    valid = (
        type(value) is str
        and value
        in (
            TCGEN05_GROUPED_FULL_COVERAGE_DENSE,
            TCGEN05_GROUPED_FULL_COVERAGE_DENSE_LOCAL,
        )
        and state.grouped_full_coverage_supported
    )
    if valid and validate_schedule:
        blocks = config.get("block_sizes")
        indices = facts._matmul_block_indices(state)
        valid = (
            isinstance(blocks, list)
            and indices is not None
            and max(indices) < len(blocks)
            and full_coverage_pipeline_supported(
                blocks[indices[2]],
                config.get("tcgen05_ab_stages", 2),
                # (an omitted budget is the one codegen compiles)
                config.get(
                    TCGEN05_CONSUMER_REGS_CONFIG_KEY,
                    _consumer_regs_default(config),
                ),
                source_m_tile=source_m_tile,
            )
            and config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
            == TCGEN05_GROUPED_MODE_WORKLIST_NM
            and source_m_tile in TCGEN05_GROUPED_WORKLIST_ONE_CTA_SOURCE_M_TILE_CHOICES
            and config.get(TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY, False) is False
            and config.get(TCGEN05_GROUPED_EXTERNAL_DIRECT_POINTERS_CONFIG_KEY, False)
            is False
            and config.get(TCGEN05_GROUPED_EXTERNAL_DIRECT_STRIDES_CONFIG_KEY, False)
            is False
            and config.get(TCGEN05_GROUPED_STATIC_PROBLEM_SIGNATURE_CONFIG_KEY) is None
            and not _is_grouped_clc_config(config)
            and config.get(TCGEN05_CTA_GROUP_CONFIG_KEY, "auto") in ("auto", "one")
            and config.get("tcgen05_cluster_m", 1) == 1
            and config.get("tcgen05_cluster_n", 1) == 1
            and config.get("tcgen05_acc_stages", 2) == 2
            and config.get("tcgen05_c_stages", 2) == 2
            and config.get("tcgen05_num_epi_warps", 4) == 4
            and config.get(TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY, 1) == 1
            and config.get(TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY, 1) == 1
            and config.get(TCGEN05_WARP_SPEC_STORE_WARPS_KEY, 0) == 0
            and config.get(TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY, 0) == 0
            and config.get(TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY, 0) == 0
            and config.get(TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY, "default") == "default"
            and all(config.get(key) is None for key in TCGEN05_LAYOUT_OVERRIDES_KEYS)
            and config.get(TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY, False) is False
            and config.get(TCGEN05_DIAGNOSTIC_INVALID_OUTPUT_CONFIG_KEY, False) is False
            and all(
                config.get(key, "normal") == "normal"
                for key in (
                    TCGEN05_C_STORE_MODE_CONFIG_KEY,
                    TCGEN05_EPILOGUE_LAYOUT_CONFIG_KEY,
                    TCGEN05_SCHED_CONSUMER_WAIT_MODE_CONFIG_KEY,
                )
            )
        )
        if valid and config.get("tcgen05_ab_stages", 2) == 4:
            worklist_facts = state.grouped_worklist_smem_facts
            constraints = state.ab_stages_three_search_constraints
            if worklist_facts is not None and constraints is not None:
                valid = full_coverage_smem_upper_bound(
                    worklist_facts.group_count,
                    128,
                    4,
                    source_m_tile=cast("int", source_m_tile),
                ) <= (
                    constraints.per_cta_smem_budget_bytes
                    + TCGEN05_AB_STAGES_THREE_RESERVED_SMEM_BYTES
                )
    if valid:
        return
    if fix_invalid and (
        source_m_tile != TCGEN05_GROUPED_WORKLIST_WIDE_SOURCE_M_TILE
        or config.get("tcgen05_grouped_worklist_orientation", "nm") == "mn"
    ):
        config.pop(key, None)
    else:
        raise InvalidConfig(
            f"{key}={value!r} requires a proved pure shared-RHS BF16 "
            "Int32-offset worklist with ONE/source32, BK64/AB2/regs240 or "
            "BK128/AB4/regs256 (also ONE/source64 dense-local), ACC2/C2, four epilogue warps, one scheduler "
            "stage and sufficient per-CTA shared memory"
        )


def _normalize_grouped_row_union(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    fix_invalid: bool,
    validate_schedule: bool = False,
) -> None:
    value = config.get(GROUPED_ROW_UNION_KEY, False)
    schedule = config.get(GROUPED_ROW_UNION_SCHEDULE_KEY, LEGACY_SCHEDULE)
    if schedule == LEGACY_SCHEDULE:
        config.pop(GROUPED_ROW_UNION_SCHEDULE_KEY, None)
    elif not (
        isinstance(schedule, str)
        and facts.row_union_profile_supported(state, schedule)
        and value is True
    ):
        if not fix_invalid:
            raise InvalidConfig(
                "row-union physical schedule requires its typed BF16 shared-RHS proof"
            )
        config.pop(GROUPED_ROW_UNION_SCHEDULE_KEY, None)
        schedule = LEGACY_SCHEDULE
    stages = config.get(GROUPED_ROW_UNION_AB_STAGES_KEY)
    base_profile = (
        row_union_schedule_by_name(schedule)
        if schedule != LEGACY_SCHEDULE and value is True
        else None
    )
    if stages is None:
        config.pop(GROUPED_ROW_UNION_AB_STAGES_KEY, None)
    elif base_profile is None or not row_union_ab_stages_supported(
        base_profile, stages
    ):
        if not fix_invalid:
            raise InvalidConfig(
                f"{GROUPED_ROW_UNION_AB_STAGES_KEY}={stages!r} requires a "
                "physical row-union schedule and a ring depth between "
                f"{AB_STAGES_MIN} and the profile's own"
            )
        config.pop(GROUPED_ROW_UNION_AB_STAGES_KEY, None)
    rounds = config.get(TCGEN05_EPI_ROUND_SUBTILES_CONFIG_KEY, 1)
    if value is True and rounds != 1:
        # A physical profile sizes its C ring from the round
        # (``with_round_subtiles``): the round must be one of the choices,
        # the profile must store through the plain tail (the transposed
        # one) and the wider ring must fit beside the physical AB ring;
        # the legacy one-CTA schedule keeps the per-subtile loop.
        if base_profile is None or not row_union_round_subtiles_supported(
            base_profile,
            rounds,
            config.get(GROUPED_ROW_UNION_AB_STAGES_KEY),
        ):
            if not fix_invalid:
                raise InvalidConfig(
                    f"{TCGEN05_EPI_ROUND_SUBTILES_CONFIG_KEY}={rounds!r} needs the "
                    "transposed row-union profile and a C ring that fits "
                    "beside its AB ring"
                )
            config.pop(TCGEN05_EPI_ROUND_SUBTILES_CONFIG_KEY, None)
    prefill = config.get(STARTUP_PREFILL_KEY, False)
    if prefill is False:
        config.pop(STARTUP_PREFILL_KEY, None)
    elif not (
        prefill is True
        and value is True
        and schedule == PAIRED_CLC_SCHEDULE
        and state.grouped_row_union_paired_clc_supported
    ):
        if not fix_invalid:
            raise InvalidConfig(
                "AB startup prefill requires the proved linear-record paired CLC profile"
            )
        config.pop(STARTUP_PREFILL_KEY, None)
    ctas = config.get(GROUPED_RESIDENT_CTAS_KEY, 1)
    valid_ctas = type(ctas) is int and (
        ctas == 1
        or (
            ctas == 2
            and value is True
            and state.grouped_row_union_multi_resident_supported
        )
    )
    if not valid_ctas:
        if not fix_invalid:
            raise InvalidConfig(
                f"{GROUPED_RESIDENT_CTAS_KEY}={ctas!r} requires the proved "
                "single-CTA row-union resource domain"
            )
        ctas = 1
    if ctas == 1:
        config.pop(GROUPED_RESIDENT_CTAS_KEY, None)
    if value is False:
        config.pop(GROUPED_ROW_UNION_KEY, None)
        return
    valid = value is True and (
        state.grouped_row_union_supported
        if schedule == LEGACY_SCHEDULE
        else facts.row_union_profile_supported(state, cast("str", schedule))
    )
    if valid and validate_schedule:
        indices = facts._matmul_block_indices(state)
        blocks = config.get("block_sizes")
        valid = (
            indices is not None
            and isinstance(blocks, list)
            and max(indices) < len(blocks)
            and row_union_schedule_supported(
                config, tuple(blocks[index] for index in indices)
            )
        )
    if valid:
        return
    if fix_invalid:
        config.pop(GROUPED_ROW_UNION_KEY, None)
        config.pop(STARTUP_PREFILL_KEY, None)
        config.pop(GROUPED_ROW_UNION_SCHEDULE_KEY, None)
        config.pop(GROUPED_ROW_UNION_AB_STAGES_KEY, None)
        config.pop(GROUPED_RESIDENT_CTAS_KEY, None)
    else:
        raise InvalidConfig(
            f"{GROUPED_ROW_UNION_KEY}={value!r} requires a proved pure "
            "shared-RHS BF16 Int32-offset union, a contiguous output that is "
            "proved fresh or guarded at the launch, full 128x64x128 tiles and "
            "the ordinary single-CTA AB2/ACC2 role-local dense pipeline"
        )


def _fanout_pair_search_config_supported(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    """A cluster_m=2 search sample whose proved shared fanout admits its tile."""
    return (
        bool(state.epilogue_fanout_plans)
        and config.get("tcgen05_cluster_m") == 2
        and config.get(FANOUT_CONFIG_KEY) == "shared"
        and epilogue_fanout_config_supported(state, config)
    )


def epilogue_fanout_config_supported(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    return epilogue_fanout_refusal(state, config) is None


def epilogue_fanout_refusal(
    state: CuteTcgen05Config, config: dict[str, object]
) -> str | None:
    """Why ``tcgen05_epilogue_fanout='shared'`` is refused; None if admitted.

    One CTA takes any whole tile of the fanout's outputs (requiring
    ``bm >= 128`` when output dtypes differ so every output shares the 32dp
    T2R register layout). The CTA pair (``tcgen05_cluster_m=2``) is admitted
    by budget rather than at one fixed geometry (``_pair_fanout_refusal``): it
    must store outputs of at most 16 bits on the 256- or 512-row pair tile
    (the codegen store protocol's fact) at one of the backend's pair N tiles
    and leave room for one AB stage next to the single shared C ring in the
    static arena; the ring depth itself is judged by ``_normalize_c_rings``.
    """
    if not state.epilogue_fanout_plans or not fanout_schedule_supported(
        config, allow_extra_schedules=True
    ):
        return "the fanout needs the standard role-local TMA epilogue schedule"
    if state.materialized_matmul_block_ids and config.get("tcgen05_cluster_n", 1) != 1:
        # The materialized-operand pipeline's consumer-wait proof keeps the
        # paired TWO family at cluster_n=1 (materialized_fission_codegen).
        return (
            "the materialized-operand pipeline's consumer-wait proof keeps "
            "the pair at tcgen05_cluster_n=1"
        )
    blocks = config.get("block_sizes")
    if not isinstance(blocks, list):
        return "the fanout needs the kernel's block sizes"
    aligned_plan = facts._dense_aligned_n_plan(state, config)
    for plan in state.epilogue_fanout_plans:
        for axis_pos, (block_id, extent) in enumerate(
            zip(plan.block_ids, plan.shape, strict=True)
        ):
            index = facts._config_block_index(state, block_id)
            if index is None or index >= len(blocks):
                return "the fanout needs a block size per output axis"
            block = blocks[index]
            if type(block) is not int or block <= 0:
                return (
                    f"the fanout stores whole tiles: {block!r} does not "
                    f"divide the output extent {extent}"
                )
            # An aligned-N plan stores through the physical N width (clipping
            # any partial last N tile in the TMA store), not the public carrier.
            if aligned_plan is not None and axis_pos == 1:
                continue
            if extent % block:
                return (
                    f"the fanout stores whole tiles: {block!r} does not "
                    f"divide the output extent {extent}"
                )
        m_index = facts._config_block_index(state, plan.block_ids[0])
        assert m_index is not None
        bm = blocks[m_index]
        assert type(bm) is int
        if len(set(plan.output_dtypes)) > 1 and bm < 128:
            return (
                "mixed-dtype shared fanout requires at least 128 M rows per CTA "
                f"(got bm={bm}; 64-row epilogues pick dtype-dependent 16dp T2R atoms)"
            )
        if config.get("tcgen05_cluster_m", 1) == 2:
            reason = _pair_fanout_refusal(state, config, plan, blocks)
            if reason is not None:
                return reason
        if config.get("tcgen05_aux_load_placement") == "pre_acc_wait":
            if not plan.pre_wait_aux_safe:
                return (
                    "pre_acc_wait needs the pair's auxiliary reads proved safe "
                    "ahead of the accumulator wait"
                )
            # The splice declines SMEM-staged row-vector leaves under
            # fan-out (per-store stage and barrier); decide it here so
            # the config is invalid rather than a codegen failure.
            m_index = facts._config_block_index(state, plan.block_ids[0])
            n_index = facts._config_block_index(state, plan.block_ids[1])
            assert m_index is not None and n_index is not None
            epi_warps = config.get("tcgen05_num_epi_warps", 4)
            if type(epi_warps) is not int or fanout_pre_wait_stages_rowvec_aux(
                plan.chains,
                bm=blocks[m_index],
                bn=blocks[n_index],
                epi_warp_count=epi_warps,
            ):
                return (
                    "pre_acc_wait under the shared fanout cannot stage "
                    "SMEM row-vector auxiliary leaves"
                )
    return None


def _pair_fanout_refusal(
    state: CuteTcgen05Config,
    config: dict[str, object],
    plan: PairedFanoutPlan,
    blocks: list[object],
) -> str | None:
    """Budget admission of the shared fanout on a tcgen05 CTA pair.

    The pair's epilogue stores the fanout outputs of each CTA's 128-row
    half of the ``TCGEN05_TWO_CTA_BLOCK_M``-row (or M-paired 512-row) pair
    tile through the standard role-local TMA protocol at whatever N tile the
    pair MMA runs (``TCGEN05_TWO_CTA_PAIR_BLOCK_NS``), so the geometry is
    admitted when its budgets hold rather than at one validated shape: the M
    tile must be a 256- or 512-row pair tile (the fact the codegen gate
    ``epilogue_fanout.store_protocol_supported`` demands of a two-CTA
    store; a 128-row tile under ``tcgen05_cluster_m=2`` -- the clustered
    one-CTA family, or the pair MMA under ``tcgen05_cta_group='two'`` /
    the fp8 small grid -- has no such epilogue), and one AB stage must
    fit next to the single shared C ring and the fixed allocations in the
    per-CTA SMEM arena (``default_layout_smem_fits(..., shared_fanout=True)``).
    The accumulator stages of a clustered fanout are
    pinned to two by ``fanout_schedule_supported`` and ``bn <= 256`` by
    the pair N tiles, so the 512 TMEM columns always hold them.  Fails
    closed without a recorded SMEM budget.
    """
    m_index = facts._config_block_index(state, plan.block_ids[0])
    n_index = facts._config_block_index(state, plan.block_ids[1])
    assert m_index is not None and n_index is not None
    bm = blocks[m_index]
    bn = blocks[n_index]
    assert type(bm) is int and type(bn) is int
    if bm not in (TCGEN05_TWO_CTA_BLOCK_M, 2 * TCGEN05_TWO_CTA_BLOCK_M):
        return (
            "a clustered fanout's role-local TMA-store epilogue stores each "
            f"CTA's {TCGEN05_TWO_CTA_BLOCK_M // 2}-row half of the "
            f"{TCGEN05_TWO_CTA_BLOCK_M}-row tcgen05 pair tile (or two subtiles "
            f"of a {2 * TCGEN05_TWO_CTA_BLOCK_M}-row M-paired tile); a {bm}-row "
            f"tile under tcgen05_cluster_m=2 (the clustered one-CTA family, "
            f"or the pair MMA under {TCGEN05_CTA_GROUP_CONFIG_KEY}='two') "
            "has no such epilogue"
        )
    if plan.max_output_itemsize != 2:
        return "the CTA-pair fanout stores 16-bit (or 16-bit + bool) outputs"
    if bn not in TCGEN05_TWO_CTA_PAIR_BLOCK_NS:
        return (
            f"the CTA pair runs its MMA at N tiles "
            f"{sorted(TCGEN05_TWO_CTA_PAIR_BLOCK_NS)}, not {bn}"
        )
    aligned_plan = facts._dense_aligned_n_plan(state, config)
    if aligned_plan is not None:
        # ``dense_aligned_n_plan`` already validated the physical N width,
        # cluster N pairing, and complete per-CTA SMEM budget for the shared
        # C ring.
        return None
    if config.get("tcgen05_cluster_n", 1) == 2 and (plan.shape[1] // bn) % 2:
        # The N-pair multicast walks whole clusters of two N tiles; the
        # persistent scheduler would pad an odd count with a tile that does
        # not exist (``cute_mma`` refuses the render).
        return (
            f"the 2x2 cluster pairs N tiles, but {plan.shape[1]} // {bn} = "
            f"{plan.shape[1] // bn} tiles is odd"
        )
    if state.materialized_matmul_block_ids:
        # A fission plan or barrier chain budgets each GEMM launch from
        # its typed pair proof (``_materialized_paired_stage_limits``).
        return None
    view = facts._matmul_config_view(state, config)
    if view is None:
        return "the CTA-pair fanout needs the matmul's K block"
    block_sizes, _m, _n, k_index = view
    bk = block_sizes[k_index]
    if type(bk) is not int or bk <= 0:
        return "the CTA-pair fanout needs a positive K block"
    c_stages = config.get("tcgen05_c_stages", 2)
    assert type(c_stages) is int
    rowvec_facts = state.rowvec_aux_facts
    outputs = rowvec_facts.output_count if rowvec_facts is not None else 1
    if not smem.default_layout_smem_fits(
        state,
        bm=bm,
        bn=bn,
        bk=bk,
        cluster_m=2,
        ab_stages=1,
        c_stages=c_stages,
        stage_rows=smem._store_lowering_stages_rows(config),
        epi_warps=epi_warps_knob(config),
        acc_stages=acc_stages_knob(config),
        epi_subtile_n=epi_subtile_n_knob(config),
        epi_warp_groups=epi_warp_groups_knob(config),
        epilogue_layout=epilogue_layout_knob(config),
        shared_fanout=True,
    ):
        return (
            f"a {bm}x{bn}x{bk} CTA-pair tile leaves no room for one AB "
            f"stage next to the {outputs} outputs' {c_stages}-stage C rings "
            "in the per-CTA SMEM arena"
        )
    return None


def _normalize_epilogue_fanout(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    fix_invalid: bool,
    validate_schedule: bool = False,
) -> None:
    for key, domain in (
        ("tcgen05_region_ab_stages", range(17)),
        ("tcgen05_region_c_stages", (0, 2, 4)),
    ):
        if key not in config:
            continue
        stages = config[key]
        valid = (
            isinstance(stages, list)
            and len(stages) == len(state.materialized_matmul_block_ids)
            and len(stages) >= 1
            and all(type(stage) is int and stage in domain for stage in stages)
        )
        if not valid:
            if not fix_invalid:
                raise InvalidConfig(
                    f"{key} requires one valid stage count per materialized MMA region"
                )
            config.pop(key)
        elif not any(stages):
            config.pop(key)
    if "tcgen05_materialized_pdl" in config:
        value = config["tcgen05_materialized_pdl"]
        if type(value) is not bool or (
            (
                len(state.materialized_matmul_block_ids) < 2
                or state.region_pid_type_search_enabled
            )
            and state.materialized_operand_pdl_roots is None
        ):
            if not fix_invalid:
                raise InvalidConfig(
                    "tcgen05_materialized_pdl requires a proved materialized producer/consumer edge"
                )
            config.pop("tcgen05_materialized_pdl")
        elif not value:
            config.pop("tcgen05_materialized_pdl")
    region_keys = (
        "tcgen05_region_ab_stages",
        "tcgen05_region_c_stages",
        *(
            ("tcgen05_materialized_pdl",)
            if len(state.materialized_matmul_block_ids) >= 2
            and not state.region_pid_type_search_enabled
            else ()
        ),
    )
    if validate_schedule and any(key in config for key in region_keys):
        if (
            smem._materialized_paired_stage_limits(state, config) is None
            and smem._materialized_one_cta_stage_limits(state, config) is None
        ):
            if not fix_invalid:
                raise InvalidConfig(
                    "per-region pipelines and PDL require the complete typed paired materialized fanout schedule"
                    " (or, for an ordered chain's per-region pipelines, its one-CTA region schedule)"
                )
            for key in region_keys:
                config.pop(key, None)
    if (
        validate_schedule
        and len(state.materialized_matmul_block_ids) < 2
        and config.get("tcgen05_materialized_pdl")
    ):
        supported = facts.materialized_operand_pdl_supported(state, config)
        if not supported:
            if not fix_invalid:
                raise InvalidConfig(
                    "tcgen05_materialized_pdl requires a proved materialized "
                    "dependency and its native TMA dependency-wait schedule"
                )
            config.pop("tcgen05_materialized_pdl")
    if config.get(TCGEN05_C_ACQUIRE_PLACEMENT_CONFIG_KEY) == "pre_loop":
        # Keep the inert default implicit in both fanout controls so carriers
        # also round-trip when fanout search and its coordinate are disabled.
        config.pop(TCGEN05_C_ACQUIRE_PLACEMENT_CONFIG_KEY)
    value = config.get(FANOUT_CONFIG_KEY, "off")
    if type(value) is str and value == "off":
        if config.get(TCGEN05_C_ACQUIRE_PLACEMENT_CONFIG_KEY) == "before_store":
            if not fix_invalid:
                raise InvalidConfig("before_store requires a proved shared fanout")
            config.pop(TCGEN05_C_ACQUIRE_PLACEMENT_CONFIG_KEY)
        config.pop(FANOUT_CONFIG_KEY, None)
        return
    if (
        type(value) is str
        and value == "shared"
        and state.epilogue_fanout_plans
        and (not validate_schedule or epilogue_fanout_config_supported(state, config))
    ):
        return
    if fix_invalid:
        config.pop(FANOUT_CONFIG_KEY, None)
        # The repaired config has to be a fixed point of strict
        # normalization: ``before_store`` is legal only beside the shared
        # fanout just dropped, so it leaves with it (the autotuner's
        # neighbour canonicalization repairs once, then validates).
        if config.get(TCGEN05_C_ACQUIRE_PLACEMENT_CONFIG_KEY) == "before_store":
            config.pop(TCGEN05_C_ACQUIRE_PLACEMENT_CONFIG_KEY)
        # Likewise ``pre_acc_wait`` where only the fanout admitted it (an
        # aux-free store), and the fragment hoist that needs the
        # placement: a hoist witness whose neighbour moved to a schedule
        # the fanout refuses otherwise reaches the render worker and is
        # refused there.
        if config.get(
            TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY
        ) == TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT and not pre_acc_wait_admissible(
            state, config
        ):
            config[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = (
                TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT
            )
        if config.get(
            TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY
        ) is True and not aux_fragment_hoist_admissible(state, config):
            config[TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY] = False
        # Unshared multi-output fanout cannot render M-paired block_m=512
        # subtiles (store_epilogue.py requires shared fanout for m_subtile_count > 1);
        # demote to block_m=256 when shared fanout is dropped.
        if (
            state.rowvec_aux_facts is not None
            and state.rowvec_aux_facts.output_count > 1
        ):
            view = facts._matmul_config_view(state, config)
            if view is not None and view[0][view[1]] == 2 * TCGEN05_TWO_CTA_BLOCK_M:
                repaired_blocks = list(view[0])
                repaired_blocks[view[1]] = TCGEN05_TWO_CTA_BLOCK_M
                config["block_sizes"] = repaired_blocks
    else:
        reason = (
            epilogue_fanout_refusal(state, config)
            if type(value) is str
            and value == "shared"
            and state.epilogue_fanout_plans
            and validate_schedule
            else None
        )
        raise InvalidConfig(
            f"{FANOUT_CONFIG_KEY}={value!r} requires a proved equal-layout "
            "fresh-output fanout and a static-full standard "
            "role-local TMA epilogue" + (f": {reason}" if reason else "")
        )


def _normalize_batch_raster(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``tcgen05_batch_raster`` names a walk over a batched grid only.

    Plain grids raster through ``loop_orders``; a raster carried onto a
    plain bind (config reuse across kernels) is dropped by the fix pass
    and rejected by validation.  Batched binds validate the value through
    the optional fragment.
    """
    if TCGEN05_BATCH_RASTER_CONFIG_KEY not in config:
        return
    if state.matmul_has_leading_passthrough:
        return
    if fix_invalid:
        config.pop(TCGEN05_BATCH_RASTER_CONFIG_KEY, None)
    else:
        raise InvalidConfig(
            f"{TCGEN05_BATCH_RASTER_CONFIG_KEY} requires a batched "
            "(leading passthrough) tcgen05 GEMM"
        )


def _normalize_operand_l2_policy(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``tcgen05_l2_policy_a`` / ``_b`` name a policy on a dense GEMM only
    (``surface.operand_l2_policy_admitted``, which also refuses a kernel
    with an operand prologue; a config with a grouped mode
    runs a grouped schedule on a kernel without the worklist facts). A
    rank-3 operand tiled by a per-tile group coordinate without a grouped
    mode runs the dense pipeline on one TensorMap and takes a policy. So
    does a batched GEMM, whose TMA copies also take the hint that
    ``load_eviction_policies`` names (``surface.batched_tma_hints``): one
    copy takes one ``cache_policy``, so its config names a policy or such
    a hint, not both (the register-MMA family issues no TMA copy, and its
    packets take the policy alone).

    A policy carried onto a grouped bind, beside a grouped mode or beside
    a batch's hint (config reuse across kernels) is reset by the fix pass
    and rejected by validation; the optional fragments validate the value
    itself. Three
    stagings issue no copy that carries the word, and the policy is inert
    there (such configs render one source): an operand a scalar producer
    stages, the epilogue warps' ``cp.async`` A, and the split-K workspace
    schedule, which builds its producer's config itself.
    """
    if not state.search_enabled:
        return
    if not (
        surface.operand_l2_policy_admitted(state)
        and config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) is None
    ):
        reason = "requires a dense (not grouped) GEMM without an operand prologue"
    elif (
        surface.batched_tma_hints(state)
        and config.get(WARP_MMA_FAMILY_KEY) != MATMUL_FAMILY_WARP_MMA
        and _names_staged_load_hint(config)
    ):
        reason = (
            "stands beside a load_eviction_policies hint that the TMA copies "
            "of a batched GEMM take: one copy takes one cache policy"
        )
    else:
        return
    for key in TCGEN05_L2_POLICY_CONFIG_KEYS:
        if config.get(key, TCGEN05_L2_POLICY_NONE) == TCGEN05_L2_POLICY_NONE:
            continue
        if not fix_invalid:
            raise InvalidConfig(f"{key}={config[key]!r} {reason}")
        config[key] = TCGEN05_L2_POLICY_NONE


def _names_staged_load_hint(config: dict[str, object]) -> bool:
    """Whether ``load_eviction_policies`` names a hint that a TMA copy
    takes (``STAGED_LOAD_L2_HINTS``), in any slot: the rule does not ask
    which slots are a GEMM's operands (``MemoryOpFact.matmul_operand``
    tags them), so a hint in another load's slot counts as well."""
    policies = config.get("load_eviction_policies")
    if isinstance(policies, str):
        policies = (policies,)
    return isinstance(policies, (list, tuple)) and any(
        isinstance(policy, str) and policy in STAGED_LOAD_L2_HINTS
        for policy in policies
    )


def _normalize_persistent_grid_cap(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``tcgen05_persistent_grid_cap`` only matters on a plain cluster_n=2 grid.

    The knob chooses between the SM-pair cap and the resident-cluster cap
    of a static-persistent launch (``program_id``).  Both caps agree on
    ``cluster_n=1`` grids and batched grids already take the
    resident-cluster cap, so the knob is inert there: an explicit default
    is dropped (fragment validation refills it), and a non-default value
    on an inert bind is dropped by the fix pass and rejected by validation.
    """
    if TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY not in config:
        return
    value = config[TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY]
    if value == TCGEN05_PERSISTENT_GRID_CAP_DEFAULT:
        config.pop(TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY)
        return
    pid_type = config.get("pid_type")
    live = (
        not state.matmul_has_leading_passthrough
        and config.get("tcgen05_cluster_n", 1) == 2
        # (a K-split cluster launches one cluster per tile, whatever the cap)
        and tcgen05_cluster_split_k(config) == 1
        and pid_type in ("persistent_blocked", "persistent_interleaved")
        and config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
        != Tcgen05PersistenceModel.CLC_PERSISTENT.value
    )
    if live:
        return
    if fix_invalid:
        config.pop(TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY, None)
    else:
        raise InvalidConfig(
            f"{TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY}={value!r} requires a "
            "plain (non-batched) static-persistent tcgen05 GEMM with "
            "tcgen05_cluster_n=2 whose two CTA pairs are not split over K "
            "(tcgen05_split_k=1)"
        )


def _persistent_grid_rounds_live(
    state: CuteTcgen05Config, config: Mapping[str, object]
) -> bool:
    """Whether ``config`` launches a dense GEMM's static-persistent grid,
    the one ``tcgen05_persistent_grid_rounds`` sizes
    (``program_id``'s ``_tcgen05_grid_work_clusters_expr``). A CLC launch
    takes a cluster per tile, a K-split cluster runs one tile, and a grouped
    schedule sizes its grid from its own facts. A persistent K split's
    units are a tile's splits, a 4x1 cluster's cap is the co-resident whole
    clusters, and a merged launch's grid is rewritten over every root's
    tiles: each keeps the cap grid
    (``Tcgen05PersistentProgramIDs.tcgen05_launches_even_grid``). A kernel
    with an operand prologue, a TMEM-A ring or a side K-reduction
    (``prologue_active``) keeps the cap grid as well: its persistent launch
    was never run on another. (A launch with a fallback cluster keeps the
    cap grid too; the fallback is a knob of its own, which the callers judge
    where it has been settled.)"""
    return (
        state.grouped_worklist_smem_facts is None
        and not state.prologue_active
        and config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) is None
        and config.get(WARP_MMA_FAMILY_KEY, MATMUL_FAMILY_TCGEN05)
        == MATMUL_FAMILY_TCGEN05
        and tcgen05_cluster_split_k(config) == 1
        and config.get(TCGEN05_SPLIT_K_CONFIG_KEY, 1) in (None, 1)
        and config.get("tcgen05_cluster_m", 1) in (1, 2)
        and config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is not True
        and config.get("pid_type") in ("persistent_blocked", "persistent_interleaved")
        and config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
        != Tcgen05PersistenceModel.CLC_PERSISTENT.value
    )


def even_grid_differs(
    state: CuteTcgen05Config, config: Mapping[str, object]
) -> bool | None:
    """Whether ``tcgen05_persistent_grid_rounds="even"`` launches another
    grid than ``"cap"`` for ``config``
    (``TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY``), as the config counts
    it: True, False, or None where it cannot count.

    False: the config launches no such grid
    (``_persistent_grid_rounds_live``: a persistent K split, a 4x1 cluster
    and a merged launch among them; a fallback cluster), its L2 swizzle
    pads the schedule (the launch keeps the cap grid:
    ``Tcgen05PersistentProgramIDs.tcgen05_launches_even_grid``), or both
    grids hold the same clusters (a launch of one round, and one whose tiles
    fill the cap's rounds: 152 pair tiles on 76 pairs). Counted from the
    static extents, the tile, the cluster and the launch's cap.

    The cap of a ``cluster_n=2`` launch on the device's co-resident clusters
    (``tcgen05_persistent_grid_cap="resident_clusters"``, and every batched
    grid) is the driver's count, which the config bounds by four SMs a
    cluster (GB300: 37 of 38; B200: 33 of 37) and counts with that bound,
    whatever ``num_sm_multiplier`` (the driver's count is not scaled by the
    CTAs an SM holds; a cap of single CTAs or pairs is). So
    the answer is the bound's there, and the device's can be another: 74
    clusters are two rounds on 37 of the bound's 38 clusters (True) and on
    GB300 two full rounds of its 37 (the same grid). And every count above
    the device's and up to the bound is one round of the bound (False) and
    two on the device, where the grids differ and a search is not offered
    the even one: 38 clusters on GB300 (37 against 19), 34 to 37 on B200
    (33 against 17 to 19). The other answer there, None for every launch of
    at most the bound's clusters, would keep "even" as a second identity of
    every one-round launch that is one kernel under both.

    None where the count is not the config's to make:

    - extents that are not static, a batched grid's leading extent among
      them;
    - a members loop or a second B (``member_count``, ``dual_b_count``),
      whose launch units this model of one GEMM's (batch, M, N) tiles has
      not been checked against;
    - a swizzle that divides some and not all of the tile counts that the
      walk can carry on its dim 1, where this model does not place that dim:
      a batched grid (the batch, M or N, by its raster and loop order), a
      plain grid under a reordered loop (M or N) and a swapped tile
      (``tcgen05_swap_ab``, whose M and N tiles are counted on the kernel's
      axes);
    - tiles that fill the rounds of the co-resident bound: 76 clusters are
      two full rounds of 38 and three rounds of GB300's 37, on 26 clusters
      with ``"even"``.
    """
    if (
        not _persistent_grid_rounds_live(state, config)
        or config.get(TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY) is True
    ):
        return False
    view = facts._matmul_config_view(state, dict(config))
    extents = state.matmul_compile_time_static_extents
    cluster_m = config.get("tcgen05_cluster_m", 1)
    cluster_n = config.get("tcgen05_cluster_n", 1)
    multiplier = config.get("num_sm_multiplier", 1)
    swizzle = config.get(TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY) or 1
    if (
        not state.search_enabled
        or view is None
        or extents is None
        or any(type(value) is not int or value <= 0 for value in extents)
        # (a batch that is not static: its tiles are not counted)
        or not state.matmul_leading_extent_static
        or state.member_count > 1
        or state.dual_b_count > 1
        or state.device_sm_count <= 0
        or any(
            type(value) is not int or value <= 0
            for value in (cluster_m, cluster_n, multiplier, swizzle)
        )
    ):
        return None
    block_sizes, m_index, n_index, _ = view
    m, n, _ = cast("tuple[int, int, int]", extents)
    swapped = config.get(SWAP_AB_KEY) is True
    if swapped:
        # (the launch's M and N are the kernel's, as
        # ``one_tile_ab_stage_cap`` reads a swapped config: the aligned
        # width tiles the program's M)
        m_index, n_index = n_index, m_index
        m, n = n, m
    bm, bn = block_sizes[m_index], block_sizes[n_index]
    width = config.get(TILE_N_KEY) or bn
    if any(type(value) is not int or value <= 0 for value in (bm, width)):
        return None
    cluster_m, cluster_n = cast("int", cluster_m), cast("int", cluster_n)
    swizzle = cast("int", swizzle)
    m_tiles = -(-m // cast("int", bm))
    n_tiles = -(-n // cast("int", width))
    n_clusters = -(-n_tiles // cluster_n)
    # A padding slot on the scheduler's dim 1
    # (``Tcgen05PersistentProgramIDs.tcgen05_swizzle_pads_dim1``). A plain
    # grid tiled (m, n) and walked in that order carries its N clusters
    # there; any other walk carries one of its axes (the batch of a batched
    # grid among them) by its raster and loop order.
    default_loop_orders = [
        spec._fill_missing() for spec in state.config_spec.loop_orders
    ]
    batched = state.matmul_has_leading_passthrough
    n_on_dim1 = (
        not batched
        # (a swapped walk's dim 1 is not placed by this model)
        and not swapped
        and m_index < n_index
        and config.get("loop_orders", default_loop_orders) == default_loop_orders
    )
    dim1_counts = (
        (n_clusters,)
        if n_on_dim1
        else (
            *((state.matmul_leading_work_multiplier,) if batched else ()),
            m_tiles,
            n_clusters,
        )
    )
    pads = [count % swizzle != 0 for count in dim1_counts]
    if all(pads):
        return False
    known = not any(pads)
    clusters = state.matmul_leading_work_multiplier * m_tiles * n_clusters
    sms = state.device_sm_count - state.persistent_reserved_sms
    whole_clusters = cluster_n > 1 and (
        state.matmul_has_leading_passthrough
        or config.get(TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY)
        == TCGEN05_PERSISTENT_GRID_CAP_RESIDENT_CLUSTERS
    )
    cluster_size = cluster_m * cluster_n if whole_clusters else cluster_m
    if cluster_size <= 2:
        # (``num_sm_multiplier`` CTAs an SM; the co-resident clusters of
        # more than a pair are the driver's count, which the launch does
        # not scale: ``_tcgen05_whole_cluster_capacity_expr``)
        sms *= cast("int", multiplier)
    cap = max(1, sms // cluster_size)
    if clusters <= cap:
        return False
    if even_round_grid(clusters, cap) != cap:
        return True if known else None
    # the tiles fill the cap's rounds: the same grid under an exact cap
    return None if whole_clusters else False


def _normalize_persistent_grid_rounds(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``tcgen05_persistent_grid_rounds`` sizes a dense GEMM's
    static-persistent launch (``TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY``).

    An explicit default is dropped (fragment validation refills it). The
    other value is inert where both grids are the same (a launch of one
    round) and where the launch keeps the cap grid (an L2 swizzle that pads
    the schedule), and is kept there; on a config that launches no such grid
    (``_persistent_grid_rounds_live``) it is dropped by the fix pass and
    rejected by validation. Beside a fallback cluster, whose launch keeps
    the cap grid, validation rejects it; the fix pass leaves it for
    ``_fix_persistent_grid_rounds_search_config``, which runs once the
    fallback itself has been settled (a sample's fallback that its cluster
    cannot take is dropped first, and its grid is then the config's to
    choose).
    """
    if TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY not in config:
        return
    value = config[TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY]
    if value == TCGEN05_PERSISTENT_GRID_ROUNDS_DEFAULT:
        config.pop(TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY)
        return
    live = _persistent_grid_rounds_live(state, config)
    if live and (
        fix_invalid or config.get(TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY) is not True
    ):
        return
    if fix_invalid:
        config.pop(TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY, None)
    else:
        raise InvalidConfig(
            f"{TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY}={value!r} requires a "
            "dense (not grouped) static-persistent tcgen05 GEMM that is not "
            "split over K (tcgen05_split_k=1), on one CTA or CTA pairs "
            "(tcgen05_cluster_m of 1 or 2), in a launch of its own (no "
            "tcgen05_merge_roots), without a fallback cluster or an operand "
            "prologue"
        )


def _grouped_grid_multiplier_supported(config: dict[str, object]) -> bool:
    """Admit a second independent persistent worker per physical SM.

    Each worker strides by the actual grid size and owns its flattened
    tensor-map workspace row. The launch multiplier describes the grid;
    CUDA still schedules workers within the compiled resource limits.
    Cluster cooperation and fixed execution signatures retain their
    existing one-worker contract.
    """
    multiplier = config.get("num_sm_multiplier", 1)
    if type(multiplier) is int and multiplier == 1:
        return True
    return (
        type(multiplier) is int
        and multiplier == 2
        and config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
        == TCGEN05_GROUPED_MODE_WORKLIST_NM
        and config.get("tcgen05_cluster_m", 1) == 1
        and config.get("tcgen05_cluster_n", 1) == 1
        and not _is_grouped_clc_config(config)
        and config.get(TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY, False) is False
        and config.get(TCGEN05_GROUPED_STATIC_PROBLEM_SIGNATURE_CONFIG_KEY) is None
        and config.get(TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY, 0) == 0
    )


def _normalize_grouped_grid_multiplier(
    config: dict[str, object], *, fix_invalid: bool
) -> None:
    if config.get(
        TCGEN05_GROUPED_MODE_CONFIG_KEY
    ) not in TCGEN05_GROUPED_MODES or _grouped_grid_multiplier_supported(config):
        return
    if fix_invalid:
        config.pop("num_sm_multiplier", None)
        return
    raise InvalidConfig(
        "tcgen05 grouped grid multipliers require an independent "
        "single-CTA N,M worklist without a static execution signature"
    )


def _grouped_static_registers_supported(config: dict[str, object]) -> bool:
    return (
        _grouped_grid_multiplier_supported({**config, "num_sm_multiplier": 2})
        and config.get(TCGEN05_GROUPED_WORKLIST_MMA_M_CONFIG_KEY) in (None, 128)
        and config.get(
            TCGEN05_GROUPED_FULL_COVERAGE_CONFIG_KEY,
            TCGEN05_GROUPED_FULL_COVERAGE_OFF,
        )
        == TCGEN05_GROUPED_FULL_COVERAGE_OFF
        and physical_schedule(config) is None
    )


def _row_union_register_reallocation_optional(config: dict[str, object]) -> bool:
    """The transposed row-union profile launches six warps at one CTA per
    SM, so every warp can hold the consumer register budget from launch
    and the ``setmaxnreg`` pair only lengthens the TMA-load warp's
    prologue (``_tcgen05_prologue_runtime``): the search may drop it.
    The paired profile owns its static register protocol instead."""
    profile = physical_schedule(config)
    return profile is not None and profile.paired_protocol is None


def _consumer_regs_default(config: Mapping[str, object]) -> int:
    """The consumer register budget of a config that omits the key, as
    codegen (``cute_mma._tcgen05_consumer_regs_from_config``) and the flat
    encoding (``surface.flatten_missing_field_default``) read it."""
    if config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) in TCGEN05_GROUPED_MODES:
        return TCGEN05_GROUPED_CONSUMER_REGS_DEFAULT
    return TCGEN05_CONSUMER_REGS_DEFAULT


def _fix_grouped_worklist_warp_choices(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """The native worklist owns the contraction's launch, unlike its flat alternative."""
    if (
        not state.grouped_warp_mma_search_supported
        or config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
        != TCGEN05_GROUPED_MODE_WORKLIST_NM
        or state.matmul_block_ids is None
    ):
        return
    config["cute_collective_mma"] = False
    config.pop("cute_collective_static_layouts", None)
    threads = config.get("num_threads")
    if not isinstance(threads, list):
        return
    spec = state.config_spec
    native_axes = set(state.matmul_block_ids) - spec.cute_pointwise_region_block_ids
    # Thread slots are in their own block-ID order, and a slot can be shared
    # by several blocks. Leave a slot with any other owner untouched.
    layout = [
        0 if native_axes.issuperset(slot.block_ids) else n
        for n, slot in zip(threads, spec.num_threads, strict=True)
    ]
    if any(layout):
        config["num_threads"] = layout
    else:
        config.pop("num_threads", None)


def _normalize_warp_register_reallocation(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    key = TCGEN05_WARP_REGISTER_REALLOCATION_CONFIG_KEY
    if key not in config:
        return
    value = config[key]
    if value is True:
        config.pop(key)
        return
    if (
        value is not False
        or not state.search_enabled
        or not (
            _grouped_static_registers_supported(config)
            or _row_union_register_reallocation_optional(config)
        )
    ):
        if fix_invalid:
            config.pop(key)
            return
        raise InvalidConfig(
            f"{key}=False requires an independent single-CTA N,M worklist "
            "with the default physical M128 register profile, or the "
            "transposed row-union profile"
        )
    if TCGEN05_CONSUMER_REGS_CONFIG_KEY in config:
        if (
            config[TCGEN05_CONSUMER_REGS_CONFIG_KEY]
            in (TCGEN05_CONSUMER_REGS_DEFAULT, _consumer_regs_default(config))
            or fix_invalid
        ):
            # The default consumer budget is inert without the pair (a
            # full config materializes it: the grouped default for a
            # grouped mode, where configs flattened by older versions
            # carry the dense one); an explicit other value asks for a
            # reallocation that is not emitted.
            config.pop(TCGEN05_CONSUMER_REGS_CONFIG_KEY)
        else:
            raise InvalidConfig(
                f"{TCGEN05_CONSUMER_REGS_CONFIG_KEY} requires warp register "
                "reallocation"
            )


def _allowed_swap_ab_block_ms(
    extents: tuple[object, object, object] | None, *, is_fp8: bool
) -> tuple[int, ...]:
    """Legal logical ``bm`` choices for dense ``tcgen05_swap_ab=True``.

    When ``M`` fits inside the minimum hardware swapped-N tile (``8`` for
    16-bit, ``16`` for FP8), larger ``bm`` values only pad empty rows into
    wider SMEM/TMEM tiles (e.g. ``1x6144x4096`` bf16 slows +1.27 us at
    ``bm=16`` vs ``bm=8``), so cap ``bm`` to ``swap_ms[0]``.
    """
    swap_ms = tcgen05_swap_ab_block_ms(is_fp8)
    if (
        extents is not None
        and isinstance(extents[0], int)
        and not isinstance(extents[0], bool)
        and extents[0] <= swap_ms[0]
    ):
        return (swap_ms[0],)
    return swap_ms


def dense_swap_ab_refusal(
    state: CuteTcgen05Config, config: dict[str, object]
) -> str | None:
    """Why skinny-M (``1 <= M < 64`` one-CTA, or wide-N 16-bit ``M == 64``
    2-CTA ``128x64``) ``tcgen05_swap_ab=True`` cannot run on ``config``, or
    ``None``."""
    if not surface.dense_swap_ab_search_enabled(state):
        return (
            "an eligible skinny-M (1 <= M < 64, or wide-N 16-bit M=64 with "
            f"N >= {TCGEN05_SWAP_AB_M64_MIN_N}) 16-bit or FP8 e4m3 rank-2 "
            "dense matmul"
        )
    if config.get(WARP_MMA_FAMILY_KEY, MATMUL_FAMILY_TCGEN05) != MATMUL_FAMILY_TCGEN05:
        return "the tcgen05 matmul family"
    cm = config.get("tcgen05_cluster_m", 1)
    cn = config.get("tcgen05_cluster_n", 1)
    if cm not in (1, 2) or cn != 1:
        return "cluster geometry (cluster_m in {1, 2}, cluster_n=1)"
    if config.get(TCGEN05_SPLIT_K_CONFIG_KEY, 1) != 1:
        return "tcgen05_split_k=1"
    if config.get(WORKSPACE_KEY) is True:
        return "tcgen05_split_k_workspace=False"
    if config.get(TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY) is True:
        return "tcgen05_fallback_cluster=False"
    if config.get(TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY) is True:
        return "tcgen05_flat_role_coordinates=False"
    if config.get(TCGEN05_CTA_GROUP_CONFIG_KEY, "auto") != "auto":
        return "tcgen05_cta_group='auto'"
    if config.get(TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY, 1) != 1:
        return "one epilogue warp group"
    if config.get(TCGEN05_EPI_SUBTILE_N_CONFIG_KEY) is not None:
        return "tcgen05_epi_subtile_n=None"
    if config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY, TCGEN05_AUX_LOAD_MODE_SIMT) != (
        TCGEN05_AUX_LOAD_MODE_SIMT
    ):
        return "tcgen05_aux_load_mode='simt'"
    if (
        config.get(
            TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY,
            TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT,
        )
        != TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT
    ):
        return "tcgen05_aux_load_placement='post_acc_wait'"
    if config.get(TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY) is True:
        return "tcgen05_aux_fragment_hoist=False"
    if config.get(TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY, 0) != 0:
        return "tcgen05_aux_prefetch_subtiles=0"
    if config.get(FANOUT_CONFIG_KEY, "separate") != "separate":
        return "tcgen05_epilogue_fanout='separate'"
    if config.get(TILE_N_KEY, 0) != 0:
        return "no dense aligned-N projection"
    if (
        config.get(
            TCGEN05_STRATEGY_CONFIG_KEY, Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value
        )
        != Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value
    ):
        return "tcgen05_strategy='role_local_monolithic'"
    if config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY, "static_persistent") not in (
        "static_persistent",
        "non_persistent",
    ):
        return "static_persistent or non_persistent schedule"
    if (
        config.get(TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY, 1) != 1
        or config.get(TCGEN05_WARP_SPEC_MMA_WARPS_KEY, 1) != 1
        or any(
            config.get(key, 0) != 0
            for key in (
                TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY,
                TCGEN05_WARP_SPEC_EPI_LOAD_WARPS_KEY,
                TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY,
                TCGEN05_WARP_SPEC_STORE_WARPS_KEY,
            )
        )
    ):
        return "default one-CTA warp specialization counts"
    if config.get(
        TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY, Tcgen05LayoutStrategy.DEFAULT.value
    ) != Tcgen05LayoutStrategy.DEFAULT.value or any(
        config.get(key) is not None for key in TCGEN05_LAYOUT_OVERRIDES_KEYS
    ):
        return "the default epilogue layout"
    view = facts._matmul_config_view(state, config)
    extents = state.matmul_compile_time_static_extents
    if view is None or extents is None:
        return "the tcgen05 matmul block view and static extents"
    blocks, mi, ni, ki = view
    bm, bn, bk = blocks[mi], blocks[ni], blocks[ki]
    is_fp8 = state.matmul_input_dtype == torch.float8_e4m3fn
    swap_ms = _allowed_swap_ab_block_ms(extents, is_fp8=is_fp8)
    swap_ks = tcgen05_swap_ab_block_ks(is_fp8)
    m_is_64 = isinstance(extents[0], int) and extents[0] == TCGEN05_ONE_CTA_MIN_BLOCK_M
    two_cta_m64 = (
        cm == 2
        and m_is_64
        and not is_fp8
        and bm == TCGEN05_ONE_CTA_MIN_BLOCK_M
        and bn == 128
        and isinstance(extents[1], int)
        and extents[1] >= TCGEN05_SWAP_AB_M64_MIN_N
    )
    if (
        bm not in swap_ms
        or bn not in TCGEN05_SWAP_AB_BLOCK_NKS
        or bk not in swap_ks
        or not isinstance(extents[0], int)
        or not isinstance(extents[1], int)
        or not isinstance(extents[2], int)
        or (extents[1] % 64 != 0 if two_cta_m64 else extents[1] % bn != 0)
        or extents[2] % bk != 0
    ):
        return (
            f"block sizes bm in {set(swap_ms)}, bn in {{64, 128}} dividing N, "
            f"bk in {set(swap_ks)} dividing K"
        )
    pid_type = config.get("pid_type", "flat")
    if pid_type not in ("flat", "persistent_interleaved", "persistent_blocked"):
        return "pid_type in {'flat', 'persistent_interleaved', 'persistent_blocked'}"
    if m_is_64:
        if (
            not two_cta_m64
            or pid_type == "flat"
            or config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY, "static_persistent")
            != "static_persistent"
        ):
            return (
                "16-bit persistent 2-CTA bm=64, bn=128 (swapped 128x64) with "
                f"N >= {TCGEN05_SWAP_AB_M64_MIN_N} for M=64 tcgen05_swap_ab=True"
            )
    elif cm != 1:
        return "one-CTA cluster geometry (cluster_m=1, cluster_n=1) for M < 64"
    if pid_type == "flat" and extents[0] % bm != 0 and not state.flat_edge_tma:
        return "cute_flat_edge_tma=True for flat partial-M tiles"
    return None


def _swapped_tile(
    state: CuteTcgen05Config, config: dict[str, object], *, pair: bool
) -> tuple[int, int, int] | None:
    """The M, N and K of the swapped tile that a sample gets, the ones it has if they are
    those of such a tile."""
    view = facts._matmul_config_view(state, config)
    if view is None:
        return None
    blocks, mi, ni, ki = view
    bm, bn, bk = blocks[mi], blocks[ni], blocks[ki]
    extents = state.matmul_compile_time_static_extents
    is_fp8 = state.matmul_input_dtype == torch.float8_e4m3fn
    swap_ms = _allowed_swap_ab_block_ms(extents, is_fp8=is_fp8)
    swap_ks = tcgen05_swap_ab_block_ks(is_fp8)
    if (
        not isinstance(bk, int)
        or bk not in swap_ks
        or (
            extents is not None and isinstance(extents[2], int) and extents[2] % bk != 0
        )
    ):
        bk = swap_ks[0]
    if pair:
        return TCGEN05_ONE_CTA_MIN_BLOCK_M, 128, bk
    if (
        not isinstance(bn, int)
        or bn not in TCGEN05_SWAP_AB_BLOCK_NKS
        or (
            extents is not None and isinstance(extents[1], int) and extents[1] % bn != 0
        )
    ):
        bn = 64
    return bm if isinstance(bm, int) and bm in swap_ms else swap_ms[0], bn, bk


def _registered_ranges_hold(
    state: CuteTcgen05Config, tile: tuple[int, int, int]
) -> bool:
    """Whether the sizes that the kernel registers for M, N and K
    (``hl.register_block_size``), if any, include those of ``tile``."""
    indices = facts._matmul_block_indices(state)
    if indices is None:
        return True
    ranges = [state.config_spec.block_sizes[i].registered_bounds for i in indices]
    return all(
        bounds is None or bounds[0] <= size <= bounds[1]
        for bounds, size in zip(ranges, tile, strict=True)
    )


def _normalize_skinny_swap_ab(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """Keep skinny-M (``1 <= M < 64`` one-CTA, or wide-N 16-bit ``M == 64``
    2-CTA swapped ``128x64``) ``tcgen05_swap_ab=True`` within its validated
    N,M envelope, and keep non-swapped tcgen05 configs at
    ``bm >= state.tcgen05_min_search_m``, but for provided ones of a small matrix."""
    if config.get(SWAP_AB_KEY) is not True:
        if (
            state.dense_swap_ab_eligible
            and (fix_invalid or not state.matmul_is_small)
            and config.get(WARP_MMA_FAMILY_KEY, MATMUL_FAMILY_TCGEN05)
            == MATMUL_FAMILY_TCGEN05
        ):
            view = facts._matmul_config_view(state, config)
            if view is not None:
                blocks, mi, _ni, _ki = view
                bm = blocks[mi]
                if type(bm) is int and bm < state.tcgen05_min_search_m:
                    blocks = list(blocks)
                    blocks[mi] = state.tcgen05_min_search_m
                    config["block_sizes"] = blocks
        return
    if fix_invalid and surface.dense_swap_ab_search_enabled(state):
        if (
            config.get(WARP_MMA_FAMILY_KEY, MATMUL_FAMILY_TCGEN05)
            != MATMUL_FAMILY_TCGEN05
        ):
            config[SWAP_AB_KEY] = False
            return
        want_two_cta = _dense_swap_ab_m64_two_cta_admissible(state)
        tile = _swapped_tile(state, config, pair=want_two_cta)
        if tile is not None and not _registered_ranges_hold(state, tile):
            config[SWAP_AB_KEY] = False
            _normalize_skinny_swap_ab(state, config, fix_invalid=fix_invalid)
            return
        if "tcgen05_cluster_m" in config:
            config["tcgen05_cluster_m"] = 2 if want_two_cta else 1
        if "tcgen05_cluster_n" in config:
            config["tcgen05_cluster_n"] = 1
        if TCGEN05_SPLIT_K_CONFIG_KEY in config:
            config[TCGEN05_SPLIT_K_CONFIG_KEY] = 1
        if WORKSPACE_KEY in config:
            config[WORKSPACE_KEY] = False
        if TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY in config:
            config[TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY] = False
        if TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY in config:
            config[TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY] = False
        if TCGEN05_CTA_GROUP_CONFIG_KEY in config:
            config[TCGEN05_CTA_GROUP_CONFIG_KEY] = "auto"
        if TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY in config:
            config[TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY] = 1
        if TCGEN05_EPI_SUBTILE_N_CONFIG_KEY in config:
            config[TCGEN05_EPI_SUBTILE_N_CONFIG_KEY] = None
        if TCGEN05_AUX_LOAD_MODE_CONFIG_KEY in config:
            config[TCGEN05_AUX_LOAD_MODE_CONFIG_KEY] = TCGEN05_AUX_LOAD_MODE_SIMT
        if TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY in config:
            config[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = (
                TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT
            )
        if TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY in config:
            config[TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY] = False
        if TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY in config:
            config[TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY] = 0
        if FANOUT_CONFIG_KEY in config:
            config[FANOUT_CONFIG_KEY] = "separate"
        if TILE_N_KEY in config:
            config[TILE_N_KEY] = 0
        if TCGEN05_STRATEGY_CONFIG_KEY in config:
            config[TCGEN05_STRATEGY_CONFIG_KEY] = (
                Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value
            )
        if TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY in config:
            config[TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY] = 1
        if TCGEN05_WARP_SPEC_MMA_WARPS_KEY in config:
            config[TCGEN05_WARP_SPEC_MMA_WARPS_KEY] = 1
        for key in (
            TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY,
            TCGEN05_WARP_SPEC_EPI_LOAD_WARPS_KEY,
            TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY,
            TCGEN05_WARP_SPEC_STORE_WARPS_KEY,
        ):
            if key in config:
                config[key] = 0
        if config.get("pid_type") not in (
            ("persistent_interleaved", "persistent_blocked")
            if want_two_cta
            else ("flat", "persistent_interleaved", "persistent_blocked")
        ):
            config["pid_type"] = "persistent_interleaved"
        view = facts._matmul_config_view(state, config)
        extents = state.matmul_compile_time_static_extents
        if view is not None:
            raw_blocks, mi, ni, ki = view
            blocks = list(raw_blocks)
            config["block_sizes"] = blocks
            assert tile is not None
            blocks[mi], blocks[ni], blocks[ki] = tile
            bm_val = blocks[mi]
            if (
                config.get("pid_type") == "flat"
                and not state.flat_edge_tma
                and extents is not None
                and isinstance(extents[0], int)
                and isinstance(bm_val, int)
                and extents[0] % bm_val != 0
            ):
                config["pid_type"] = "persistent_interleaved"
            ab_stages = config.get("tcgen05_ab_stages")
            if isinstance(ab_stages, int) and not isinstance(ab_stages, bool):
                fit_max = smem.max_ab_stages_that_fit(
                    state,
                    bm=cast("int", blocks[ni]),
                    bn=cast("int", blocks[mi]),
                    bk=cast("int", blocks[ki]),
                    cluster_m=2 if want_two_cta else 1,
                )
                if fit_max > 0 and ab_stages > fit_max:
                    config["tcgen05_ab_stages"] = fit_max
        if TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY in config and config[
            TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY
        ] not in ("static_persistent", "non_persistent"):
            config[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY] = (
                "non_persistent"
                if config.get("pid_type") == "flat"
                else "static_persistent"
            )
        elif (
            config.get("pid_type") != "flat"
            and config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY) == "non_persistent"
        ):
            config[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY] = "static_persistent"
    refusal = dense_swap_ab_refusal(state, config)
    if refusal is None:
        return
    if not fix_invalid:
        raise InvalidConfig(f"{SWAP_AB_KEY}=True needs {refusal}")
    if surface.dense_swap_ab_search_enabled(state):
        config[SWAP_AB_KEY] = False
    else:
        config.pop(SWAP_AB_KEY, None)


def _normalize_swap_ab_knob(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """Validate or repair the unified per-config ``tcgen05_swap_ab`` knob.

    Dispatches cleanly between the two disjoint regimes backed by
    ``cute_mma._tcgen05_swapped_candidate``:
    - Skinny-M (``1 <= M < 64`` one-CTA, or wide-N 16-bit ``M == 64`` 2-CTA
      ``128x64``, ``state.dense_swap_ab_eligible``):
      swapped N,M tiles with ``bm in {8, 16, 32, 64}`` and ``bk in {64, 128}``
      (16-bit) or ``bm in {16, 32, 64}`` and ``bk in {128}`` (FP8 e4m3),
      ``bn in {64, 128}``, direct SIMT or hoisted-bias TMA epilogue stores, and
      transposed aux views.
    - CTA-pair aligned-N (``M >= 128``, ``state.swapped_dense_gemm_facts``):
      aligned-N / M-paired / N-paired / 1-D bias CTA pairs
      (``tcgen05_tile_n > 0``, ``tcgen05_cluster_n=1``).
    """
    if state.dense_swap_ab_eligible:
        _normalize_skinny_swap_ab(state, config, fix_invalid=fix_invalid)
        return
    if config.get(SWAP_AB_KEY) is True:
        if (
            state.swapped_dense_gemm_facts is None
            or config.get(TILE_N_KEY, 0) == 0
            or one_cta_aligned_n_config(config)
        ):
            if fix_invalid:
                config[SWAP_AB_KEY] = False
            else:
                raise InvalidConfig(
                    "tcgen05_swap_ab=True requires a proved swappable dense "
                    "GEMM with a CTA-pair tcgen05_tile_n (or eligible skinny-M "
                    "one-CTA GEMM)"
                )
        elif config.get("tcgen05_cluster_n", 1) != 1:
            if fix_invalid:
                config["tcgen05_cluster_n"] = 1
            else:
                raise InvalidConfig(
                    "tcgen05_swap_ab=True runs no N cluster (tcgen05_cluster_n=1)"
                )
    if config.get(SWAP_AB_KEY) is not True:
        view = facts._matmul_config_view(state, config)
        if view is not None:
            block_m = view[0][view[1]]
            block_n = view[0][view[2]]
            tile_n = config.get(TILE_N_KEY, 0)
            cn_swap = config.get("tcgen05_cluster_n", 1)
            bk_swap = view[0][view[3]]
            prologue_wide_n_ok = _prologue_wide_n_allowed(
                state,
                config,
                bm=block_m,
                bn=block_n,
                bk=(64 if (fix_invalid and cn_swap == 2) else bk_swap),
            )
            if (
                fix_invalid
                and prologue_wide_n_ok
                and cn_swap == 2
                and bk_swap != 64
                and not state.prologue_fixed_k
            ):
                blocks_k = list(view[0])
                blocks_k[view[3]] = 64
                config["block_sizes"] = blocks_k
            n_paired_explicit = (
                block_m == TCGEN05_TWO_CTA_BLOCK_M
                and block_n == 2 * TCGEN05_TWO_CTA_BLOCK_N
                and config.get("tcgen05_cluster_m", 2) == 2
                and (
                    config.get("tcgen05_cluster_n", 1) == 1
                    or (prologue_wide_n_ok and config.get("tcgen05_cluster_n", 1) == 2)
                )
                and config.get("tcgen05_acc_stages", 2) == 2
                and config.get("pid_type")
                in ("persistent_blocked", "persistent_interleaved")
                and config.get(
                    TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY, "static_persistent"
                )
                == "static_persistent"
                and (
                    tile_n in N_PAIRED_ALIGNED_N_CHOICES
                    or ((not fix_invalid or prologue_wide_n_ok) and tile_n in (0, None))
                )
            )
            if (
                config.get(WARP_MMA_FAMILY_KEY, MATMUL_FAMILY_TCGEN05)
                == MATMUL_FAMILY_TCGEN05
                and isinstance(block_n, int)
                and not isinstance(block_n, bool)
                and block_n > TCGEN05_TWO_CTA_BLOCK_N
                and not n_paired_explicit
            ):
                if fix_invalid:
                    blocks = list(view[0])
                    blocks[view[2]] = TCGEN05_TWO_CTA_BLOCK_N
                    config["block_sizes"] = blocks
                elif state.swapped_dense_gemm_facts is not None:
                    raise InvalidConfig(
                        f"block_n={block_n} > {TCGEN05_TWO_CTA_BLOCK_N} "
                        "requires tcgen05_swap_ab=True (swapped M-paired tiles)"
                    )


def _normalize_dense_aligned_n(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    fix_invalid: bool,
    _allow_swap_flip: bool = True,
) -> None:
    _normalize_swap_ab_knob(state, config, fix_invalid=fix_invalid)
    width = config.get(TILE_N_KEY, 0)
    if type(width) is int and width == 0:
        return
    if type(width) is not int or width not in ALL_ALIGNED_N_CHOICES:
        raise InvalidConfig(
            "tcgen05_tile_n requires an aligned non-power-of-two N width"
        )
    n_paired_width = width in N_PAIRED_ALIGNED_N_CHOICES
    swapped = (
        config.get(SWAP_AB_KEY) is True and state.swapped_dense_gemm_facts is not None
    )
    if (
        fix_invalid
        and not swapped
        and not n_paired_width
        and facts._one_cta_aligned_n_block_m(state) is not None
        and (
            one_cta_aligned_n_config(config)
            or not facts._dense_aligned_n_block_ms(state)
        )
    ):
        # A sample of one CTA per cluster where the search runs the
        # single-CTA tile (``facts._one_cta_aligned_n_block_m``) keeps it,
        # and so does a CTA-pair sample where no pair M fits the M bounds
        # (a 64-row M).
        _fix_one_cta_aligned_n(state, config, width)
    elif fix_invalid:
        view = facts._matmul_config_view(state, config, writable=True)
        block_ms = (
            facts._swapped_dense_aligned_n_block_ms(state)
            if swapped
            else facts._dense_aligned_n_block_ms(state)
        )
        block_m = (
            (block_ms[0] if block_ms else None)
            if swapped
            else facts._dense_aligned_n_block_m(state)
        )
        m_paired = False
        if view is not None and block_m is not None:
            blocks, mi, ni, ki = view
            if swapped:
                mi, ni = ni, mi
            blocks = list(blocks)
            if n_paired_width:
                # N-paired aligned-N tiles pair along N only (block_m=256).
                blocks[mi] = TCGEN05_TWO_CTA_BLOCK_M
            elif blocks[mi] not in block_ms:
                # a sampled pair M the family runs stays (the 128-row pair where
                # ``dense_aligned_n_block_ms`` admits it, the M-paired tile), any
                # other takes the default
                blocks[mi] = block_m
            m_paired = blocks[mi] == 2 * TCGEN05_TWO_CTA_BLOCK_M
            blocks[ni] = carrier_n(width)
            if swapped or n_paired_width or facts._dense_aligned_n_sixteen_bit(state):
                blocks[ki] = DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K
            elif blocks[ki] not in (64, 128):
                blocks[ki] = 64
            config["block_sizes"] = blocks
        acc_stages = config.get("tcgen05_acc_stages", 2)
        # (M- or N-paired tiles hold one subtile in each accumulator stage)
        if (
            type(acc_stages) is not int
            or acc_stages not in (1, 2)
            or m_paired
            or n_paired_width
        ):
            acc_stages = 2
        store_mode = config.get("tcgen05_c_store_mode", "normal")
        dense = state.swapped_dense_gemm_facts if swapped else state.dense_gemm_facts
        if (
            n_paired_width
            or store_mode not in ("normal", "direct")
            or (
                store_mode == "direct"
                and dense is not None
                and (
                    (
                        dense.output_column_major
                        and (swapped or facts._dense_aligned_n_sixteen_bit(state))
                    )
                    or dense.extended_epilogue
                )
            )
        ):
            # (a 16-bit column-major output, an N-paired tile, and an epilogue
            # that adds an auxiliary operand or applies an elementwise op store
            # through the D ring only, dense_aligned_n_plan)
            store_mode = "normal"
        if n_paired_width:
            config["tcgen05_c_stages"] = 2
        # The 16-bit pair admits its own L2 grouping, N pairing, and M pairing
        # (cluster_m=4 B-multicast); keep a sampled value the plan accepts
        # instead of the family default.
        sampled = {
            key: config[key]
            for key in (
                ("l2_groupings",)
                if n_paired_width
                else ("tcgen05_cluster_m", "l2_groupings")
                if swapped
                else ("tcgen05_cluster_m", "tcgen05_cluster_n", "l2_groupings")
            )
            if key in config
        }
        # ... and the epilogue-issued residual ring with its depth, where the
        # plan prices it (``dense_aligned_n_plan``'s staged aux rings); the
        # family's default is the register reads.
        sampled_aux = (
            {}
            if swapped or n_paired_width
            else {
                key: config[key]
                for key in (
                    TCGEN05_AUX_LOAD_MODE_CONFIG_KEY,
                    TCGEN05_AUX_STAGES_CONFIG_KEY,
                )
                if key in config
            }
        )
        sampled_placement = (
            config.get(TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY)
            if not swapped and not n_paired_width
            else None
        )
        sampled_fanout = (
            config.get(FANOUT_CONFIG_KEY)
            if not swapped and not n_paired_width
            else None
        )
        sampled_clc = (
            {}
            if swapped or n_paired_width
            else {
                key: config[key]
                for key in (
                    TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY,
                    TCGEN05_STRATEGY_CONFIG_KEY,
                    TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY,
                )
                if key in config
            }
        )
        # The family's producer runs one or two A/B-load warps (the plan
        # does not pin them, ``dense_aligned_n_plan``); the sample's count
        # stays, which ``_fix_ab_load_warps_search_config`` checks last.
        load_warps = config.get(TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY)
        surface = facts._dense_aligned_n_surface(
            state, acc_stages=acc_stages, store_mode=cast("str", store_mode)
        )
        config.update(surface)
        if config.get("cute_split_k_schedule") == "legacy":
            config.pop("cute_split_k_schedule", None)
        if load_warps is not None:
            config[TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY] = load_warps
        facts._drop_inactive_direct_entry_controls(state, config)
        if config.get("pid_type") not in state.allowed_pid_types or config.get(
            "pid_type"
        ) not in ("persistent_interleaved", "persistent_blocked"):
            config["pid_type"] = facts._preferred_persistent_pid_type(state)
        if (
            swapped
            or facts._dense_aligned_n_sixteen_bit(state)
            or facts._dense_aligned_n_fp8_general_pair256(state)
        ):
            # A configured subtile that does not partition the physical
            # width (or sits on a non-256-row pair tile) is dropped rather
            # than leaving the family.
            subtile = config.get(TCGEN05_EPI_SUBTILE_N_CONFIG_KEY)
            cur_view = facts._matmul_config_view(state, config)
            bm_cur = cur_view[0][cur_view[1]] if cur_view is not None else None
            if (
                type(subtile) is int
                and subtile > 0
                and (width % subtile or bm_cur != TCGEN05_TWO_CTA_BLOCK_M)
            ):
                config[TCGEN05_EPI_SUBTILE_N_CONFIG_KEY] = None
            if (
                bm_cur != TCGEN05_TWO_CTA_BLOCK_M
                and config.get(TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY, 1) != 1
            ):
                config[TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY] = 1
            for key, value in sampled.items():
                trial = {**config, key: value}
                if facts._dense_aligned_n_plan(state, trial) is not None:
                    config[key] = value
            if (
                sampled_clc.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
                == Tcgen05PersistenceModel.CLC_PERSISTENT.value
                and facts._dense_aligned_n_plan(state, {**config, **sampled_clc})
                is not None
            ):
                config.update(sampled_clc)
            if (
                sampled_aux.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY)
                == TCGEN05_AUX_LOAD_MODE_EPI_TMA
                and facts._dense_aligned_n_plan(state, {**config, **sampled_aux})
                is not None
            ):
                config.update(sampled_aux)
            if (
                sampled_placement in ("post_acc_wait", "pre_acc_wait")
                and facts._dense_aligned_n_plan(
                    state,
                    {
                        **config,
                        TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY: sampled_placement,
                    },
                )
                is not None
            ):
                config[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = sampled_placement
            if sampled_fanout == "shared" or (
                dense is not None and dense.output_count > 1
            ):
                fanout_trial = {
                    **config,
                    FANOUT_CONFIG_KEY: "shared",
                    TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY: 1,
                }
                if fanout_trial.get("tcgen05_cluster_m", 1) == 2:
                    fanout_trial["tcgen05_acc_stages"] = 2
                if fanout_trial.get("tcgen05_c_acquire_placement", "pre_loop") not in (
                    "pre_loop",
                    "before_store",
                ):
                    fanout_trial.pop("tcgen05_c_acquire_placement", None)
                if (
                    facts._dense_aligned_n_plan(state, fanout_trial) is not None
                    and epilogue_fanout_refusal(state, fanout_trial) is None
                ):
                    config.clear()
                    config.update(fanout_trial)
    plan = facts._dense_aligned_n_plan(state, config)
    if plan is None and fix_invalid:
        # Try relaxing optional epilogue/ring knobs before leaving the family
        # (e.g. a 4-stage C ring or 2 epilogue warp groups that overflows SMEM
        # beside an M-paired tile or shared fanout).
        for reset in (
            {TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY: 1},
            {TCGEN05_EPI_SUBTILE_N_CONFIG_KEY: None},
            {"tcgen05_c_stages": 2},
        ):
            trial = {**config, **reset}
            if facts._dense_aligned_n_plan(state, trial) is not None:
                config.update(reset)
                plan = facts._dense_aligned_n_plan(state, config)
                break
        if plan is None:
            trial = {
                **config,
                TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY: 1,
                TCGEN05_EPI_SUBTILE_N_CONFIG_KEY: None,
                "tcgen05_c_stages": 2,
            }
            if facts._dense_aligned_n_plan(state, trial) is not None:
                config.update(
                    {
                        TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY: 1,
                        TCGEN05_EPI_SUBTILE_N_CONFIG_KEY: None,
                        "tcgen05_c_stages": 2,
                    }
                )
                plan = facts._dense_aligned_n_plan(state, config)
    if plan is None and fix_invalid and state.swapped_dense_gemm_facts is not None:
        if _allow_swap_flip:
            config[SWAP_AB_KEY] = not swapped
            _normalize_dense_aligned_n(
                state, config, fix_invalid=True, _allow_swap_flip=False
            )
            return
        config[TILE_N_KEY] = 0
        config[SWAP_AB_KEY] = False
        return
    if plan is None and fix_invalid:
        config[TILE_N_KEY] = 0
        return
    if plan is None:
        raise InvalidConfig(
            "tcgen05_tile_n requires a proved dense paired GEMM (dense_aligned_n_plan): "
            "unchanged tile bounds; for FP8 whole M and N tiles; for 16-bit "
            "whole K tiles under a partial last M tile, a width that is "
            "a multiple of 32 over an N-major B, the normal (TMA) store and "
            "one N tile per cluster for a column-major output, the normal (TMA) "
            "store for an epilogue that adds an operand (a residual, a bias row; "
            "its epi_tma ring on the 256-row pair at 2-4 stages) or applies an "
            "elementwise op to the accumulator, for the "
            "M-paired tile (block_m=512) whole 512-row M tiles of a 16-bit "
            "GEMM and both accumulator stages (with epi_tma also admitted on "
            "256- or 512-row pairs), for an N-paired tile "
            "(288..480) block_m=256, bk=64, K-major B, plain epilogue, "
            "acc_stages=2, c_stages=2, normal store, whole M/K, and "
            "N % width == 0 or > width // 2, an "
            "epilogue subtile that divides the physical width, and a "
            "persistent pid type (FP32 outputs with a partial last K tile "
            "have none); or, with tcgen05_cluster_m=1, the single-CTA tile "
            "(one_cta_aligned_n_plan): a 16-bit plain or non-2-D-aux fused "
            "single-output GEMM over whole 64- or "
            "128-row M tiles and whole K tiles of 64 or 128, N at least one "
            "tile wide, the default epilogue tile and a persistent pid type; "
            "either tile with each row-reduction sink's partial buffer "
            "holding one column per physical N tile"
        )
    surface = (
        facts._one_cta_aligned_n_surface
        if one_cta_aligned_n_config(config)
        else facts._dense_aligned_n_surface
    )
    for key, value in surface(
        state,
        acc_stages=cast("int", config.get("tcgen05_acc_stages", 2)),
        store_mode=cast("str", config.get("tcgen05_c_store_mode", "normal")),
    ).items():
        config.setdefault(key, value)
    depth = config.setdefault("tcgen05_ab_stages", 2)
    if type(depth) is int and 1 <= depth <= plan.max_ab_stages:
        return
    if not fix_invalid:
        raise InvalidConfig(
            f"tcgen05_tile_n complete SMEM budget permits AB stages 1..{plan.max_ab_stages}"
        )
    config["tcgen05_ab_stages"] = (
        max(1, min(depth, plan.max_ab_stages)) if type(depth) is int else 1
    )


def _fix_one_cta_aligned_n(
    state: CuteTcgen05Config, config: dict[str, object], width: int
) -> None:
    """Project a sample of one CTA per cluster at a physical N width onto the
    single-CTA aligned-N tile (``one_cta_aligned_n_plan``): the family's
    height and the width's carrier, a K packet that tiles K whole, its
    pinned schedule and a persistent pid type; the AB depth is clamped by
    the caller."""
    dense = state.dense_gemm_facts
    view = facts._matmul_config_view(state, config, writable=True)
    block_m = facts._one_cta_aligned_n_block_m(state)
    bounds = facts._dense_aligned_n_bounds(state)
    if view is not None and block_m is not None and dense is not None and bounds:
        blocks, mi, ni, ki = view
        blocks = list(blocks)
        blocks[mi] = block_m
        blocks[ni] = carrier_n(width)
        k = dense.shape[2]
        k_low, k_high = bounds[2]
        packets = [
            bk
            for bk in ONE_CTA_ALIGNED_N_BLOCK_KS
            if k % bk == 0 and k_low <= bk <= k_high
        ]
        if packets and blocks[ki] not in packets:
            # (the widest K packet that tiles K whole)
            blocks[ki] = packets[-1]
        config["block_sizes"] = blocks
    acc_stages = config.get("tcgen05_acc_stages", 2)
    if type(acc_stages) is not int or acc_stages not in (1, 2):
        acc_stages = 2
    store_mode = config.get("tcgen05_c_store_mode", "normal")
    if store_mode not in ("normal", "direct") or (
        store_mode == "direct"
        and dense is not None
        and (dense.output_column_major or dense.extended_epilogue)
    ):
        store_mode = "normal"
    if config.get("tcgen05_c_stages") not in (2, 4):
        config["tcgen05_c_stages"] = 2
    saved_aux_placement = config.get(TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY)
    config.update(
        facts._one_cta_aligned_n_surface(
            state, acc_stages=acc_stages, store_mode=cast("str", store_mode)
        )
    )
    if (
        dense is not None
        and not dense.plain_epilogue
        and block_m == TCGEN05_ONE_CTA_MIN_BLOCK_M
        and width <= 128
        and saved_aux_placement == TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
    ):
        config[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = saved_aux_placement
    if config.get("pid_type") not in state.allowed_pid_types or config.get(
        "pid_type"
    ) not in ("persistent_interleaved", "persistent_blocked"):
        config["pid_type"] = facts._preferred_persistent_pid_type(state)
    # (the default epilogue tile, one epilogue warp group, no K split)
    for key, value in (
        (TCGEN05_EPI_SUBTILE_N_CONFIG_KEY, None),
        (TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY, 1),
        ("tcgen05_split_k", 1),
    ):
        if key in config:
            config[key] = value


def _normalize_grouped_panel_adaptation(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    alternate = config.get(GROUPED_PANEL_ALTERNATE_KEY)
    ratio = config.get(GROUPED_PANEL_RATIO_KEY)
    if alternate is None and ratio is None:
        config.pop(GROUPED_PANEL_ALTERNATE_KEY, None)
        config.pop(GROUPED_PANEL_RATIO_KEY, None)
        return
    valid = (
        type(alternate) is int
        and alternate in TCGEN05_LEGAL_L2_SWIZZLE_SIZES
        and type(ratio) is int
        and ratio in GROUPED_PANEL_RATIO_CHOICES
        and state.grouped_device_mn_swizzle_supported
        and config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
        == TCGEN05_GROUPED_MODE_WORKLIST_NM
        and config.get("tcgen05_grouped_worklist_orientation", "nm") == "mn"
        and config.get(TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY, False) is False
    )
    if valid:
        return
    if fix_invalid:
        config.pop(GROUPED_PANEL_ALTERNATE_KEY, None)
        config.pop(GROUPED_PANEL_RATIO_KEY, None)
        return
    raise InvalidConfig(
        "adaptive panel widths require paired alternate/positive integer "
        "M/N ratio knobs and the proved typed-offset MN worklist"
    )


def _normalize_grouped_mixed_rows(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``tcgen05_grouped_mixed_rows`` reorders the row tiles a named panel of
    an M,N device worklist walks, so it takes what the panel takes and stays
    with a config that names one (a panel width above one, or the adaptive
    pair). Absent means False, and False is stored as absent.

    A config of another lowering than the device worklist has no panel, and
    loses the order as it loses the panel width: a search that states the
    order for every candidate (``autotune_config_overrides``: one device does
    not see what the order of a row placement's rows changes) then still
    decodes the kernel's other lowerings, its fragment default among them.
    A worklist that names the order without a panel is refused.

    The prefix-adaptive recipes (``tcgen05_grouped_prefix_adaptive_n``) decode
    a group's tiles themselves, in the panel's own row order: a recipe that
    names the mixed order is refused, and a repair keeps the recipe and drops
    the order (the recipe is judged before this runs).

    The order is added to the panels a bind had: it is refused, and a
    repair drops it and keeps the panel, in a kernel without static shapes
    and at a bind that is not held (a tensor not proven within the reach
    of its row indices, or host code or a caller that the bind's key does
    not hold)."""
    key = GROUPED_MIXED_ROWS_KEY
    value = config.get(key, False)
    if value is False or value is None:
        config.pop(key, None)
        return
    if value is not True:
        if fix_invalid:
            config.pop(key)
            return
        raise InvalidConfig(f"{key} must be a boolean, got {value!r}")
    if config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) != TCGEN05_GROUPED_MODE_WORKLIST_NM:
        config.pop(key)
        return
    if not state.grouped_worklist_traced_strides_hold:
        # A kernel without static shapes names the panels it had, in the
        # order they had.
        if fix_invalid:
            config.pop(key)
            return
        raise InvalidConfig(
            f"{key}=True is refused in a kernel without static shapes, which "
            "keeps the worklist configs it had"
        )
    if not state.grouped_worklist_index_reach_proven:
        # A bind that is not held names the panels it had, in the order
        # they had.
        if fix_invalid:
            config.pop(key)
            return
        raise InvalidConfig(
            f"{key}=True is refused where a tensor of the kernel is not proven "
            "to lie within the reach of its row indices"
        )
    swizzle = config.get(TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY, 1)
    valid = (
        (
            state.grouped_device_mn_swizzle_supported
            or state.grouped_program_mn_panel_supported
            or state.grouped_named_mn_panel_supported
        )
        and config.get("tcgen05_grouped_worklist_orientation", "nm") == "mn"
        and config.get(TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY, False) is False
        and (
            (type(swizzle) is int and swizzle > 1)
            or config.get(GROUPED_PANEL_ALTERNATE_KEY) is not None
        )
    )
    recipe = config.get(TCGEN05_GROUPED_PREFIX_ADAPTIVE_N_CONFIG_KEY, False) is True
    if valid and not recipe:
        return
    if fix_invalid:
        config.pop(key, None)
        return
    if valid:
        raise InvalidConfig(
            f"{key}=True is not taken beside "
            f"{TCGEN05_GROUPED_PREFIX_ADAPTIVE_N_CONFIG_KEY}=True: the recipe "
            "decodes a panel's rows in the panel's own order"
        )
    raise InvalidConfig(
        f"{key}=True requires an M,N device worklist whose config names a "
        f"panel ({TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY} above 1 or "
        f"{GROUPED_PANEL_ALTERNATE_KEY})"
    )


def _normalize_grouped_d_shift(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    fix_invalid: bool,
    sampled: bool = False,
) -> None:
    """``sampled``: judge a search sample on the tile the search projects it
    onto (``_grouped_worklist_search_projection``) instead of the tile it was
    sampled with. The neighbour generators move a block size in every
    proposal, and this pass runs before that projection: judged on the moved
    size, no neighbour of a D-shift worklist kept its D shift.
    ``fix_search_config`` judges the sample again on the tile it ends on."""
    key = TCGEN05_GROUPED_D_SHIFT_CONFIG_KEY
    value = config.get(key, False)
    if value is False or value is None:
        config.pop(key, None)
        return
    if value is True and state.grouped_operand_row_view:
        # A kernel that reads its weights through a view of their rows had
        # no worklist to shift: the shift stays with the stored order.
        if fix_invalid:
            config.pop(key, None)
            return
        raise InvalidConfig(
            f"{key}=True is refused for a worklist that reads its weights "
            "through a view of their rows: the bounded output shift is taken "
            "by a worklist over the stored order alone"
        )
    view = facts._matmul_config_view(
        state,
        _grouped_worklist_search_projection(state, config) if sampled else config,
    )
    valid = (
        value is True
        and state.grouped_d_shift_supported
        and view is not None
        and view[0][view[1]] == 256
        and view[0][view[2]] == 128
        and view[0][view[3]] in (64, 128)
        and config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
        == TCGEN05_GROUPED_MODE_WORKLIST_NM
        and config.get(TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY) is True
        and not _is_grouped_clc_config(config)
        and config.get(TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY, False) is False
        and config.get(GROUPED_ROW_UNION_KEY, False) is False
        and config.get(
            TCGEN05_GROUPED_FULL_COVERAGE_CONFIG_KEY,
            TCGEN05_GROUPED_FULL_COVERAGE_OFF,
        )
        == TCGEN05_GROUPED_FULL_COVERAGE_OFF
    )
    if valid:
        return
    if fix_invalid:
        config.pop(key, None)
        return
    raise InvalidConfig(
        f"{key}=True requires a proved pure fresh-output device worklist "
        "with immutable full-allocation inputs"
    )


def _normalize_grouped_balanced_workers(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    fix_invalid: bool,
    sampled: bool = False,
) -> None:
    """``sampled``: as for ``_normalize_grouped_d_shift``, a search sample is
    judged on the worklist the search projects it onto (its tile, CTA pair
    and N cluster) and again, by ``fix_search_config``, on the one it ends
    on."""
    key = TCGEN05_GROUPED_BALANCED_WORKERS_CONFIG_KEY
    value = config.get(key, False)
    if value is False or value is None:
        config.pop(key, None)
        return
    judged = _grouped_worklist_search_projection(state, config) if sampled else config
    view = facts._matmul_config_view(state, judged)
    valid = (
        (
            (
                value is True
                and state.grouped_balanced_workers_supported
                and judged.get("tcgen05_grouped_worklist_orientation", "nm") == "mn"
            )
            or (
                value == "retire_idle"
                and not judged.get(TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY)
                and not judged.get(TCGEN05_GROUPED_D_SHIFT_CONFIG_KEY)
                and state.grouped_retire_idle_supported
                and judged.get("tcgen05_grouped_worklist_orientation", "nm") == "nm"
                and judged.get("tcgen05_cluster_n", 1) == 1
                and judged.get("tcgen05_l2_swizzle_size", 1) == 1
            )
        )
        and view is not None
        and view[0][view[1]] == 256
        and view[0][view[2]] == 128
        and view[0][view[3]] in (64, 128)
        and judged.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
        == TCGEN05_GROUPED_MODE_WORKLIST_NM
        and judged.get("tcgen05_cluster_m", 1) == 2
        and judged.get("tcgen05_cluster_n", 1) in (1, 2)
        and judged.get("num_sm_multiplier", 1) == 1
        and not _is_grouped_clc_config(judged)
        and judged.get(TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY, False) is False
        and judged.get(GROUPED_ROW_UNION_KEY, False) is False
        and judged.get(
            TCGEN05_GROUPED_FULL_COVERAGE_CONFIG_KEY,
            TCGEN05_GROUPED_FULL_COVERAGE_OFF,
        )
        == TCGEN05_GROUPED_FULL_COVERAGE_OFF
    )
    if valid:
        return
    if fix_invalid:
        config.pop(key, None)
        return
    raise InvalidConfig(
        f"{key} requires a pure fresh-output M,N balanced worklist or a "
        "disjoint caller-output N,M offset worklist for retire_idle; both "
        "require one persistent cluster per hardware slot"
    )


def _normalize_grouped_prefix_adaptive_n(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    fix_invalid: bool,
    sampled: bool = False,
) -> None:
    """``sampled``: as for ``_normalize_grouped_d_shift``, a search sample is
    judged on the worklist the search projects it onto and again, by
    ``fix_search_config``, on the one it ends on."""
    key = TCGEN05_GROUPED_PREFIX_ADAPTIVE_N_CONFIG_KEY
    value = config.get(key, False)
    if value is False:
        config.pop(key, None)
        return
    judged = _grouped_worklist_search_projection(state, config) if sampled else config
    view = facts._matmul_config_view(state, judged)
    profile = facts.get_grouped_prefix_adaptive_n_profile(state, judged)
    panel_supported = profile is not None and (
        profile.row_tile == 128
        and judged.get(GROUPED_PANEL_ALTERNATE_KEY) is None
        and judged.get(GROUPED_PANEL_RATIO_KEY) is None
        or profile.row_tile == 256
        and judged.get(GROUPED_PANEL_ALTERNATE_KEY) == 4
        and judged.get(GROUPED_PANEL_RATIO_KEY) == 1
    )
    valid = (
        value is True
        and state.grouped_prefix_adaptive_n_supported
        and profile is not None
        and view is not None
        and view[0][view[1]] == 256
        and view[0][view[2]] == 128
        and view[0][view[3]] == 64
        and judged.get(TCGEN05_GROUPED_AB_TILE_K_CONFIG_KEY) is None
        and judged.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
        == TCGEN05_GROUPED_MODE_WORKLIST_NM
        and judged.get("tcgen05_grouped_worklist_orientation", "nm") == "mn"
        and judged.get(TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY)
        == profile.row_tile
        and judged.get(TCGEN05_GROUPED_WORKLIST_MMA_N_CONFIG_KEY) == profile.primary.n
        and judged.get("tcgen05_cluster_m", 1) == 2
        and judged.get("tcgen05_cluster_n", 1) == 1
        and judged.get(TCGEN05_CTA_GROUP_CONFIG_KEY, "auto") in ("auto", "two")
        and judged.get("cute_min_blocks_per_mp", 0) == 1
        and judged.get("tcgen05_ab_stages") == profile.primary.ab_stages
        and judged.get("tcgen05_c_stages") == profile.primary.c_stages
        and judged.get("tcgen05_acc_stages", 2) == 2
        and judged.get("tcgen05_num_epi_warps", 4) == 4
        and judged.get(TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY) is True
        and judged.get(TCGEN05_GROUPED_D_SHIFT_CONFIG_KEY) is True
        and type(judged.get(TCGEN05_GROUPED_BALANCED_WORKERS_CONFIG_KEY, False)) is bool
        and judged.get(TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY, 1) == 8
        and panel_supported
        and judged.get(TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY, "default") == "default"
        and all(judged.get(key) is None for key in TCGEN05_LAYOUT_OVERRIDES_KEYS)
        and judged.get(TCGEN05_C_STORE_MODE_CONFIG_KEY, TCGEN05_C_STORE_MODE_NORMAL)
        == TCGEN05_C_STORE_MODE_NORMAL
        and judged.get("pid_type") in ("persistent_interleaved", "persistent_blocked")
        and judged.get("num_sm_multiplier", 1) == 1
        and judged.get("tcgen05_warp_spec_c_input_warps", 0) == 0
        and judged.get("tcgen05_warp_spec_mma_warps", 1) == 1
        and judged.get("tcgen05_warp_spec_ab_load_warps", 1) == 1
        and judged.get("tcgen05_warp_spec_scheduler_warps", 0) == 0
        and judged.get("tcgen05_warp_spec_epi_load_warps", 0) == 0
        and judged.get("tcgen05_warp_spec_store_warps", 0) == 0
        # The recipes name the dense budget; a config that omits the key
        # compiles with the grouped default, which its flat transfer names.
        and judged.get(TCGEN05_CONSUMER_REGS_CONFIG_KEY, _consumer_regs_default(judged))
        in (TCGEN05_CONSUMER_REGS_DEFAULT, _consumer_regs_default(judged))
        and not _is_grouped_clc_config(judged)
        and judged.get(TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY, False) is False
        and judged.get(GROUPED_ROW_UNION_KEY, False) is False
        and judged.get(
            TCGEN05_GROUPED_FULL_COVERAGE_CONFIG_KEY,
            TCGEN05_GROUPED_FULL_COVERAGE_OFF,
        )
        == TCGEN05_GROUPED_FULL_COVERAGE_OFF
    )
    if valid:
        return
    if fix_invalid:
        config.pop(key, None)
        return
    raise InvalidConfig(
        f"{key}=True requires a proved fresh immutable paired MN prefix "
        "K64 recipe with coherent source tile, panel policy and output rings"
    )


def _normalize_grouped_dual_b(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    fix_invalid: bool,
) -> None:
    """Validate and repair grouped dual-B shared-A worklist configs."""
    if not state.grouped_dual_b:
        return
    if config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) != TCGEN05_GROUPED_MODE_WORKLIST_NM:
        return
    if config.get("tcgen05_grouped_worklist_orientation", "nm") != "mn":
        if fix_invalid:
            config["tcgen05_grouped_worklist_orientation"] = "mn"
        else:
            raise InvalidConfig(
                "grouped dual-B worklist requires "
                "tcgen05_grouped_worklist_orientation='mn'"
            )
    cluster_m = config.get("tcgen05_cluster_m", 1)
    smt = config.get(TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY, 128)
    mma_n = config.get(TCGEN05_GROUPED_WORKLIST_MMA_N_CONFIG_KEY, 256)
    mma_m = config.get(TCGEN05_GROUPED_WORKLIST_MMA_M_CONFIG_KEY)
    block_sizes: list[object] | None = None
    k_index: int | None = None
    config_view = facts._matmul_config_view(state, config)
    if config_view is not None:
        block_sizes, _m_idx, _n_idx, k_index = config_view
    else:
        raw_bs = config.get("block_sizes")
        if (
            state.matmul_block_ids is None
            and isinstance(raw_bs, list)
            and len(raw_bs) == 3
        ):
            block_sizes = raw_bs
            k_index = 2
    block_k = (
        block_sizes[k_index]
        if block_sizes is not None
        and k_index is not None
        and isinstance(block_sizes[k_index], int)
        else 64
    )
    valid_tile = (
        block_k == 64
        and mma_n in (128, 256)
        and mma_m in (None, smt)
        and (
            (cluster_m == 2 and smt == 256)
            or (
                cluster_m == 1
                and smt
                in (
                    TCGEN05_GROUPED_WORKLIST_WIDE_SOURCE_M_TILE,
                    TCGEN05_GROUPED_WORKLIST_MEDIUM_SOURCE_M_TILE,
                )
                and config.get("tcgen05_cluster_n", 1) == 1
            )
        )
    )
    if valid_tile:
        if fix_invalid:
            # The generic worklist defaults an omitted tile to 224 rows and
            # promotes it to a CTA pair. Keep the dual-B default of 128 for
            # the one-CTA sample the validation above admitted.
            config.setdefault(TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY, smt)
        return
    if not fix_invalid:
        raise InvalidConfig(
            "grouped dual-B worklist requires (cluster_m=2, source_m=256) "
            "or (cluster_m=1, cluster_n=1, source_m in (64, 128)) with mma_n in "
            "(128, 256), mma_m in (None, source_m), and block_k=64"
        )
    if cluster_m == 1:
        config["tcgen05_cluster_m"] = 1
        config["tcgen05_cluster_n"] = 1
        target_smt = (
            TCGEN05_GROUPED_WORKLIST_WIDE_SOURCE_M_TILE
            if smt == TCGEN05_GROUPED_WORKLIST_WIDE_SOURCE_M_TILE
            else TCGEN05_GROUPED_WORKLIST_MEDIUM_SOURCE_M_TILE
        )
        config[TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY] = target_smt
    else:
        config["tcgen05_cluster_m"] = 2
        config[TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY] = 256
        target_smt = 256
    if mma_n not in (128, 256):
        config[TCGEN05_GROUPED_WORKLIST_MMA_N_CONFIG_KEY] = 256
    if mma_m not in (None, target_smt):
        config.pop(TCGEN05_GROUPED_WORKLIST_MMA_M_CONFIG_KEY, None)
    if block_k != 64 and block_sizes is not None and k_index is not None:
        repaired_bs = list(block_sizes)
        repaired_bs[k_index] = 64
        config["block_sizes"] = repaired_bs


def _normalize_grouped_a_producer(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    fix_invalid: bool,
) -> None:
    """Validate and repair grouped gathered-A / pointwise-prologue producer knobs
    and enforce wide-N (``mma_n=512``) admission."""
    prod_key = TCGEN05_GROUPED_A_PRODUCER_CONFIG_KEY
    warps_key = TCGEN05_GROUPED_A_WARPS_CONFIG_KEY
    prod = config.get(prod_key)
    warps = config.get(warps_key, 0)
    is_worklist = (
        config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) == TCGEN05_GROUPED_MODE_WORKLIST_NM
    )
    needs_prologue = state.grouped_a_prologue_required
    needs_gather = state.grouped_a_gather_required or needs_prologue
    config_view = facts._matmul_config_view(state, config)
    if config_view is not None:
        bs_view, _m_idx, _n_idx, k_idx = config_view
        block_k = bs_view[k_idx] if isinstance(bs_view[k_idx], int) else 64
    else:
        raw_bs = config.get("block_sizes")
        block_k = (
            raw_bs[2]
            if state.matmul_block_ids is None
            and isinstance(raw_bs, list)
            and len(raw_bs) == 3
            and isinstance(raw_bs[2], int)
            else 64
        )
    if config.get(TCGEN05_GROUPED_WORKLIST_MMA_N_CONFIG_KEY) == 512 and not (
        is_worklist
        and needs_gather
        and prod
        in (
            TCGEN05_GROUPED_A_PRODUCER_LDST,
            TCGEN05_GROUPED_A_PRODUCER_CPASYNC,
        )
        and config.get("tcgen05_grouped_worklist_orientation") == "mn"
        and config.get("tcgen05_cluster_m", 1) == 2
        and config.get(TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY) == 256
        and block_k == 64
        and not state.grouped_dual_b
        and not state.grouped_scatter_add
    ):
        if fix_invalid:
            config[TCGEN05_GROUPED_WORKLIST_MMA_N_CONFIG_KEY] = 256
        else:
            raise InvalidConfig(
                "tcgen05_grouped_worklist_mma_n=512 (wide-N) requires an M,N "
                "2-CTA source_m_tile=256 block_k=64 ldst/cpasync grouped "
                "gather/prologue worklist (non-dual-B, non-scatter-add)"
            )
    # 1-CTA M,N source_m_tile=64 uses 16x256b T2R where lanes do not own
    # single rows, so grouped pointwise/scatter epilogues (and dual-B epilogues
    # with aux loads, which assert ``lanes_own_rows``) require bm >= 128.
    if (
        is_worklist
        and state.grouped_epilogue
        and (not state.grouped_dual_b or state.grouped_epilogue_has_aux)
        and config.get("tcgen05_grouped_worklist_orientation") == "mn"
        and config.get("tcgen05_cluster_m", 1) == 1
        and config.get(TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY) == 64
    ):
        if fix_invalid:
            config[TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY] = 128
            config.pop(TCGEN05_GROUPED_WORKLIST_MMA_M_CONFIG_KEY, None)
        else:
            raise InvalidConfig(
                "grouped epilogue / scatter-add in 1-CTA M,N orientation "
                "requires tcgen05_grouped_worklist_source_m_tile=128"
            )
    if not needs_gather:
        if prod is None and (warps == 0 or warps is None):
            config.pop(prod_key, None)
            config.pop(warps_key, None)
            return
        if fix_invalid:
            config.pop(prod_key, None)
            config.pop(warps_key, None)
            return
        raise InvalidConfig(
            f"{prod_key}/{warps_key} require a gathered-A or pointwise-prologue "
            "grouped worklist bind"
        )
    if not is_worklist:
        config.pop(prod_key, None)
        config.pop(warps_key, None)
        return
    allowed_kinds: tuple[object, ...] = (
        (TCGEN05_GROUPED_A_PRODUCER_LDST,)
        if needs_prologue
        else (TCGEN05_GROUPED_A_PRODUCER_CPASYNC, TCGEN05_GROUPED_A_PRODUCER_GATHER4)
    )
    if prod not in allowed_kinds:
        if fix_invalid:
            prod = (
                TCGEN05_GROUPED_A_PRODUCER_LDST
                if needs_prologue
                else TCGEN05_GROUPED_A_PRODUCER_CPASYNC
            )
            config[prod_key] = prod
        else:
            raise InvalidConfig(
                f"{prod_key} must be one of {allowed_kinds} (got {prod!r})"
            )
    if prod == TCGEN05_GROUPED_A_PRODUCER_GATHER4:
        is_1cta_nm = (
            config.get("tcgen05_grouped_worklist_orientation", "nm") == "nm"
            and config.get("tcgen05_cluster_m", 1) == 1
        )
        if not is_1cta_nm:
            if fix_invalid:
                config[prod_key] = TCGEN05_GROUPED_A_PRODUCER_CPASYNC
                config[warps_key] = 8 if config.get("tcgen05_cluster_m", 1) == 2 else 4
                return
            raise InvalidConfig(
                f"{prod_key}='gather4' requires 1-CTA N,M orientation "
                "(tcgen05_grouped_worklist_orientation='nm', tcgen05_cluster_m=1)"
            )
        if warps in (0, None):
            config.pop(warps_key, None)
            return
        if fix_invalid:
            config.pop(warps_key, None)
            return
        raise InvalidConfig(f"{prod_key}='gather4' requires {warps_key}=0")
    if prod in (
        TCGEN05_GROUPED_A_PRODUCER_CPASYNC,
        TCGEN05_GROUPED_A_PRODUCER_LDST,
    ):
        mma_n = config.get("tcgen05_grouped_worklist_mma_n")
        mn_wide_n = (
            config.get("tcgen05_grouped_worklist_orientation") == "mn"
            and isinstance(mma_n, int)
            and mma_n >= 192
        )
        if warps not in TCGEN05_GROUPED_A_WARP_CHOICES or warps == 0:
            if fix_invalid:
                config[warps_key] = 8 if config.get("tcgen05_cluster_m", 1) == 2 else 4
                return
            raise InvalidConfig(
                f"{prod_key}={prod!r} requires {warps_key} in (4, 8, 16)"
            )
        if (
            mn_wide_n
            and warps == 16
            and config.get(TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY)
            != TCGEN05_GROUPED_WORKLIST_WIDE_SOURCE_M_TILE
        ):
            if fix_invalid:
                config[warps_key] = 8
                return
            raise InvalidConfig(
                f"{prod_key}={prod!r} with M,N orientation and mma_n={mma_n} "
                f"requires {warps_key} <= 8 (24-warp blocks exceed register ceiling)"
            )


def _normalize_grouped_ab_tile_k(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    fix_invalid: bool,
    sampled: bool = False,
) -> None:
    """``sampled``: as for ``_normalize_grouped_d_shift``, a search sample is
    judged on the worklist the search projects it onto (the tile and the CTA
    group its ring is sized for) and again, by ``fix_search_config``, on the
    one it ends on."""
    key = TCGEN05_GROUPED_AB_TILE_K_CONFIG_KEY
    requested = config.get(key)
    if requested is None:
        config.pop(key, None)
        return
    judged = _grouped_worklist_search_projection(state, config) if sampled else config
    view = facts._matmul_config_view(state, judged)
    profile = resolve_tcgen05_grouped_worklist_mma_profile(judged, block_k=128)
    valid = (
        type(requested) is int
        and requested == 128
        and state.grouped_ab_k_fusion_supported
        # M,N issues every logical K tile on its own (``cute_mma`` refuses
        # the fused tile on any other schedule than N,M).
        and judged.get("tcgen05_grouped_worklist_orientation", "nm") == "nm"
        and view is not None
        and view[0][view[1]] == state.grouped_carrier_bm
        and view[0][view[2]] in (state.grouped_carrier_bn, 128)
        and view[0][view[3]] == 64
        and profile is not None
        and judged.get("tcgen05_cluster_n", 1) == 1
        and judged.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
        == TCGEN05_GROUPED_MODE_WORKLIST_NM
        and judged.get(
            TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY,
            TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT,
        )
        != TCGEN05_GROUPED_WORKLIST_WIDE_SOURCE_M_TILE
        and judged.get(
            TCGEN05_GROUPED_FULL_COVERAGE_CONFIG_KEY,
            TCGEN05_GROUPED_FULL_COVERAGE_OFF,
        )
        == TCGEN05_GROUPED_FULL_COVERAGE_OFF
        and judged.get(GROUPED_ROW_UNION_KEY, False) is False
    )
    if not valid:
        if fix_invalid:
            config.pop(key, None)
            return
        raise InvalidConfig(
            f"{key}=128 requires an N,M worklist with a proved pure direct-load "
            "grouped K64 addmm recurrence with a zero FP32 carry and K "
            "divisible by 128"
        )
    worklist_facts = state.grouped_worklist_smem_facts
    constraints = state.ab_stages_three_search_constraints
    if worklist_facts is None or constraints is None:
        return
    assert profile is not None
    stages = config.get("tcgen05_ab_stages", 2)
    acc_stages = config.get("tcgen05_acc_stages", 2)
    c_stages = config.get("tcgen05_c_stages", 2)
    if any(
        type(value) is not int or value <= 0 for value in (stages, acc_stages, c_stages)
    ):
        return
    capacity = (
        constraints.per_cta_smem_budget_bytes
        + TCGEN05_AB_STAGES_THREE_RESERVED_SMEM_BYTES
    )
    assert type(stages) is int
    assert type(acc_stages) is int
    assert type(c_stages) is int
    immutable_tensormaps = smem._grouped_worklist_immutable_smem(state, config)
    overrides = layout_overrides_from_config(config)
    epi_tile_shape = (
        (overrides.epi_tile_m, overrides.epi_tile_n)
        if overrides.epi_tile_m is not None and overrides.epi_tile_n is not None
        else None
    )

    def footprint(depth: int) -> int:
        return tcgen05_grouped_worklist_smem_bytes(
            group_count=worklist_facts.group_count,
            device_split_sizes=worklist_facts.device_split_sizes,
            sched_stage_count=cast(
                "int", config.get(TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY, 1)
            ),
            bm=profile.mma_m,
            bn=profile.mma_n,
            bk=128,
            dtype_bytes=constraints.dtype_bytes,
            output_dtype_bytes=worklist_facts.output_dtype_bytes,
            ab_stages=depth,
            acc_stages=acc_stages,
            c_stages=c_stages,
            cluster_m=profile.cluster_m,
            # (N,M, the default orientation: no other fuses K tiles)
            epi_tile_shape=epi_tile_shape,
            immutable_ab_tensormaps=immutable_tensormaps,
            immutable_d_tensormap=immutable_tensormaps,
            output_staging=worklist_facts.output_staging,
        )

    required = footprint(stages)
    if required <= capacity:
        return
    if not fix_invalid:
        raise InvalidConfig(
            f"physical grouped K128 stages require {required} bytes of "
            f"per-CTA SMEM, exceeding {capacity} bytes"
        )
    while stages > 1 and footprint(stages) > capacity:
        stages -= 1
    if footprint(stages) > capacity:
        raise InvalidConfig("physical grouped K128 stage does not fit per-CTA SMEM")
    config["tcgen05_ab_stages"] = stages


def _uses_grouped_static_reserved_sms(config: dict[str, object]) -> bool:
    return (
        config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) in TCGEN05_GROUPED_DYNAMIC_MODES
        and config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
        == Tcgen05PersistenceModel.STATIC_PERSISTENT.value
    )


def _normalize_grouped_static_reserved_sms(
    state: CuteTcgen05Config,
    config: dict[str, object],
) -> None:
    reserved_sms_key = TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY
    if reserved_sms_key not in config:
        return
    if not _uses_grouped_static_reserved_sms(config):
        config.pop(reserved_sms_key, None)


def _dual_b_deep_c_stages_supported(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    """Whether ``tcgen05_c_stages == 4`` fits on a dual-B kernel."""
    if state.dual_b_has_preact or state.swap_ab:
        return False
    config_view = facts._matmul_config_view(state, config)
    if config_view is None:
        return False
    block_sizes, m_index, n_index, k_index = config_view
    cluster_m = cast("int", config.get("tcgen05_cluster_m", 1))
    bm = cast("int", block_sizes[m_index])
    bn = cast("int", block_sizes[n_index])
    bk = cast("int", block_sizes[k_index])
    if bm < 128 or (cluster_m == 2 and bm == 128):
        return False
    ab_stages = _projected_ab_stages(
        state, config, bm=bm, bn=bn, bk=bk, cluster_m=cluster_m
    )
    return smem.c_stages_fits(
        state,
        bm=bm,
        bn=bn,
        bk=bk,
        cluster_m=cluster_m,
        ab_stages=ab_stages,
        c_stages=TCGEN05_RESIDUAL_FULL_TILE_DEEP_C_STAGES,
        has_source_c=False,
    )


def _fix_c_stages_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    # Invariant: a config carrying ``tcgen05_c_stages=4`` from any source (the
    # knob is an ``EnumFragment((2, 4))``, so the search samples it
    # independently of every projection) keeps it only when ``c_stages_fits``
    # admits AB + C; otherwise it is demoted to 2, as
    # ``_fix_ab_stages_three_search_config`` demotes AB.  A 256x256
    # cluster_m=2 ab=3 + c=4 config past this gate fails in ptxas with a raw
    # ``too much shared`` error.  One exception: a batched CLC candidate of
    # the plain family whose C subtile the arena model prices is judged by
    # that model instead (``smem.default_layout_smem_fits`` with the
    # four-record mailbox; the branch below), which holds a C ring that
    # ``c_stages_fits`` refuses.
    #
    # Scope: the canonical full-tile 256x256 DEFAULT-layout path, which is
    # exactly where the AB+C arithmetic is calibrated (the validated
    # CtaGroup.TWO cosize shapes) and where the role-local C ring lives,
    # plus the one-CTA bm=128 tiles (``_fix_one_cta_c_stages_search_config``).
    # The narrow-N / bm=128 edge family (``_fix_aux_edge_search_config`` sets
    # its own validated c=4 at a different cosize that the analytic model
    # would mis-judge) and the EXPLICIT_EPI_TILE direct-entry seeds (separate
    # (128, 32) tile + own admission) keep their c=4 untouched.
    if not state.search_enabled:
        return
    if config.get("tcgen05_c_stages") != TCGEN05_RESIDUAL_FULL_TILE_DEEP_C_STAGES:
        return
    if state.dual_b_count > 1:
        # Dual-B with pre-activation stores budgets two C stages across
        # sD / sPre / sPre1; pure-combined dual-B keeps c_stages=4 when the
        # SMEM model proves it fits beside the projected AB ring.
        if not _dual_b_deep_c_stages_supported(state, config):
            config["tcgen05_c_stages"] = 2
        return
    if _fix_m_pair_column_major_c_stages_search_config(state, config):
        return
    if not facts._is_default_layout_full_tile_config(state, config):
        _fix_one_cta_c_stages_search_config(state, config)
        return
    # Fail CLOSED: the ``(2, 4)`` c-stages fragment is offered on every
    # device, but with no SMEM budget recorded (non-B200 / CPU host) we
    # cannot prove c=4 fits — demote rather than leave the ptxas-overflow
    # window open. ``c_stages_fits`` itself returns False when constraints
    # are absent, so a single ``not c_stages_fits`` check covers both the
    # over-budget and the no-budget arms.
    config_view = facts._matmul_config_view(state, config)
    if config_view is None:
        config["tcgen05_c_stages"] = 2
        return
    block_sizes, m_index, n_index, k_index = config_view
    cluster_m = cast("int", config.get("tcgen05_cluster_m", 1))
    bm = cast("int", block_sizes[m_index])
    bn = cast("int", block_sizes[n_index])
    bk = cast("int", block_sizes[k_index])
    # Judge at the depth the AB envelope leaves, like the one-CTA branch
    # and the row-stage gate: a sampled ab=12 reaches codegen at the
    # deepest AB-only fit, and that is the ring the C ring shares SMEM
    # with.
    ab_stages = _projected_ab_stages(
        state, config, bm=bm, bn=bn, bk=bk, cluster_m=cluster_m
    )
    if (
        state.matmul_has_leading_passthrough
        and surface._plain_clc_persistence_search_enabled(state)
        and config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
        == Tcgen05PersistenceModel.CLC_PERSISTENT.value
        and _is_validated_clc_persistence_search_candidate(state, config)
        and smem.batched_clc_c_ring_priced(state, bk=bk)
    ):
        # A batched CLC candidate (plain or ``c_input_warps=0`` aux over whole
        # pair tiles) whose C subtile the arena model prices
        # (``smem.batched_clc_c_ring_priced``: a row-major output over whole
        # K tiles) keeps its four-deep C ring wherever the arena holds it
        # beside the AB ring, any staged aux/row rings, and the four-record
        # mailbox (``seeds._batched_clc_seed_config``,
        # ``seeds._batched_aux_clc_seed_configs``). ``c_stages_fits`` charges
        # the C ring against the AB-gate budget, which already holds back
        # room for it, and would drop the ring the CLC schedule needs: the
        # 256x256 pair at six 32 KiB AB stages renders
        #
        #     tcgen05_sD_layout = cutlass.utils.blackwell_helpers.make_smem_layout_epi(
        #         cutlass.BFloat16, cutlass.utils.layout.LayoutEnum.ROW_MAJOR,
        #         tcgen05_store_epi_tile, 4)
        #
        # four (128, 32) subtiles, 32 KiB beside the 192 KiB AB ring: 229 740 B
        # of the 232 448 B opt-in with the barriers and the mailbox, which
        # ``c_stages_fits`` refuses (224 KiB against its 199 KiB).
        # bf16 32 x 4096x4096x128 on that pair under CLC with four records,
        # GB300, of QuACK in one process: two C stages 0.980 / 0.961, four
        # 1.006 / 0.994 (burst / sustained).
        if not smem.default_layout_smem_fits(
            state,
            bm=bm,
            bn=bn,
            bk=bk,
            cluster_m=cluster_m,
            ab_stages=ab_stages,
            c_stages=TCGEN05_RESIDUAL_FULL_TILE_DEEP_C_STAGES,
            stage_rows=smem._store_lowering_stages_rows(config),
            aux_load_mode=aux_load_mode_knob(config),
            aux_stages=aux_stages_knob(config),
            sched_stage_count=(
                1
                if epi_subtile_n_knob(config) == 16
                else TCGEN05_CLC_SEARCH_SCHED_STAGE_COUNT
            ),
            epi_subtile_n=epi_subtile_n_knob(config),
        ):
            config["tcgen05_c_stages"] = 2
        return
    if not smem.c_stages_fits(
        state,
        bm=bm,
        bn=bn,
        bk=bk,
        cluster_m=cluster_m,
        ab_stages=ab_stages,
        c_stages=TCGEN05_RESIDUAL_FULL_TILE_DEEP_C_STAGES,
        has_source_c=state.aux_kernel_detected,
        shared_fanout=bool(state.epilogue_fanout_plans)
        and config.get(FANOUT_CONFIG_KEY, "off") == "shared",
    ):
        config["tcgen05_c_stages"] = 2


def _fix_m_pair_column_major_c_stages_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    """Demote a four-deep C ring of an M-paired (block_m=512) sample over a
    column-major output to two where AB + C do not fit; ``True`` where the
    sample is such a tile (judged here), ``False`` otherwise.

    An M-paired sample keeps its sampled rings (``_fix_cluster_m2_search_config``),
    and the AB gate admits four 48 KiB stages at bk=64 against the budget
    that holds back room for a row-major tile's (128, 32) C ring. A
    column-major output keeps CuTe's (128, 64) subtile (``c_stages_fits``),
    so 401408x512x128 as its transpose at 512x256x64, four AB stages and
    four C stages renders a 192 KiB AB ring and a 64 KiB C ring, and libNVVM
    fails with an empty log; at two C stages (32 KiB) it compiles. A
    row-major M-paired sample keeps its sampled C ring as before.
    """
    pipeline_facts = state.pipeline_smem_facts
    if pipeline_facts is None or not pipeline_facts.output_column_major:
        return False
    layout = config.get(
        TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY, Tcgen05LayoutStrategy.DEFAULT.value
    )
    config_view = facts._matmul_config_view(state, config)
    if layout != Tcgen05LayoutStrategy.DEFAULT.value or config_view is None:
        return False
    block_sizes, m_index, n_index, k_index = config_view
    if (
        block_sizes[m_index] != 2 * TCGEN05_TWO_CTA_BLOCK_M
        or block_sizes[n_index] != TCGEN05_TWO_CTA_BLOCK_N
        or config.get("tcgen05_cluster_m") != 2
    ):
        return False
    ab_stages = config.get("tcgen05_ab_stages")
    if type(ab_stages) is not int or not smem.c_stages_fits(
        state,
        bm=2 * TCGEN05_TWO_CTA_BLOCK_M,
        bn=TCGEN05_TWO_CTA_BLOCK_N,
        bk=cast("int", block_sizes[k_index]),
        cluster_m=2,
        ab_stages=ab_stages,
        c_stages=TCGEN05_RESIDUAL_FULL_TILE_DEEP_C_STAGES,
        has_source_c=state.aux_kernel_detected,
    ):
        config["tcgen05_c_stages"] = 2
    return True


def _fix_one_cta_c_stages_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """Demote a sampled c=4 that overflows SMEM on a one-CTA bm=128 tile.

    The 256x256 gate never sees the one-CTA ``[128, 256, bk]`` tiles that
    the persistent bm clamp (``_fix_cluster_m1_persistent_search_config``)
    and the one-wave-only fallback land samples on, while the AB envelope
    fills their budget on its own (128x256x64 ab=4 and 128x256x128 ab=2
    are 192 KiB) and a 4-stage (128, 64) 16-bit C ring adds 64 KiB: NVVM
    rejected 2 of the 308 configs projected from an fp16 1024^3 sweep
    (the c=2 twins and ab<=3 compile). Judge the tile with the measured
    DEFAULT-layout arena model at the depth the envelope leaves, counting
    the row stages a kept ``pre_acc_wait`` adds: 128x128x64 ab=6 keeps
    c=4 with a 2 KiB fp32 row stage (231 588 B of 232 448), 128x256x64
    ab=4 does not. Grouped kernels keep their own stage admission, and
    the aux output-edge family keeps its validated c=4
    (``_fix_aux_edge_search_config``).
    """
    if (
        config.get(
            TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY,
            Tcgen05LayoutStrategy.DEFAULT.value,
        )
        != Tcgen05LayoutStrategy.DEFAULT.value
        or config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
        or config.get("tcgen05_cluster_m", 1) != 1
    ):
        return
    config_view = facts._matmul_config_view(state, config)
    if config_view is None:
        return
    block_sizes, m_index, n_index, k_index = config_view
    bm = block_sizes[m_index]
    bn = block_sizes[n_index]
    bk = block_sizes[k_index]
    if not (
        isinstance(bm, int)
        and isinstance(bn, int)
        and isinstance(bk, int)
        and bm == TCGEN05_ONE_CTA_MAX_BLOCK_M
    ):
        return
    if state.aux_kernel_detected and facts._has_any_matmul_fact_edge_tile(
        state, config
    ):
        return
    if not smem.default_layout_smem_fits(
        state,
        bm=bm,
        bn=bn,
        bk=bk,
        cluster_m=1,
        ab_stages=_projected_ab_stages(state, config, bm=bm, bn=bn, bk=bk, cluster_m=1),
        c_stages=TCGEN05_RESIDUAL_FULL_TILE_DEEP_C_STAGES,
        stage_rows=smem._store_lowering_stages_rows(config),
        epi_warps=epi_warps_knob(config),
        acc_stages=acc_stages_knob(config),
        epilogue_layout=epilogue_layout_knob(config),
        shared_fanout=bool(state.epilogue_fanout_plans)
        and config.get(FANOUT_CONFIG_KEY, "off") == "shared",
    ):
        config["tcgen05_c_stages"] = 2


def pre_acc_wait_admissible(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    """Whether the store lowering renders ``pre_acc_wait`` for ``config``.

    Mirrors ``memory_ops``: the placement needs per-subtile auxiliary
    loads at every store it reaches -- every analyzed store chain loads
    an auxiliary operand (``aux_loads_on_every_store``), or the shared
    fanout epilogue (``tcgen05_epilogue_fanout='shared'``) merges each
    proved pair into one chain that does, with the pair's reads provably
    safe ahead of the accumulator wait (``pre_wait_aux_safe``). A 128-row
    CTA pair beside a column-major output renders none
    (``pre_acc_wait_column_major_half_pair``).
    """
    if pre_acc_wait_column_major_half_pair(state, config):
        return False
    if state.aux_loads_on_every_store:
        return True
    return config.get(
        FANOUT_CONFIG_KEY, "off"
    ) == "shared" and pre_acc_wait_admissible_via_fanout(state)


def pre_acc_wait_column_major_half_pair(
    state: CuteTcgen05Config, config: Mapping[str, object]
) -> bool:
    """Whether ``config`` runs a 128-row CTA pair (64 rows per CTA) beside
    a column-major output: there the rows loaded before the accumulator
    wait take a register profile the column-major store's partition does
    not match (CuTe: ``profile of input tuples doesn't match: ((2, 2, 2),
    8)``), while the 256-row pairs render the placement."""
    pipeline_facts = state.pipeline_smem_facts
    if pipeline_facts is None or not pipeline_facts.output_column_major:
        return False
    view = facts._matmul_config_view(state, dict(config))
    if view is None:
        return False
    blocks, m_index, _, _ = view
    cluster_m = config.get("tcgen05_cluster_m", 1)
    return (
        blocks[m_index] == 128
        and type(cluster_m) is int
        and facts._config_is_two_cta_mma(
            state, dict(config), bm=128, cluster_m=cluster_m
        )
    )


def pre_acc_wait_admissible_via_fanout(state: CuteTcgen05Config) -> bool:
    """Whether the shared fanout epilogue would legalize ``pre_acc_wait``.

    Every proved pair must merge into a chain with auxiliary loads whose
    reads are safe ahead of the accumulator wait.
    """
    plans = state.epilogue_fanout_plans
    return bool(plans) and all(
        plan.pre_wait_aux_safe
        and any(chain.auxiliary_tensor_loads for chain in plan.chains)
        for plan in plans
    )


def aux_fragment_hoist_admissible(
    state: CuteTcgen05Config, config: dict[str, object], *, region: int | None = None
) -> bool:
    """Whether ``tcgen05_aux_fragment_hoist=True`` is legal for ``config``.

    The hoist reads an exact-shape auxiliary tile into registers before
    the accumulator wait, so it needs such an operand
    (``exact_shape_aux_kernel_detected``: exact output shape or
    batch-broadcast trailing matrix),
    the ``pre_acc_wait`` placement, the SIMT aux load path and
    the normal TMA-store epilogue, and a per-thread fragment within
    ``TCGEN05_AUX_FRAGMENT_HOIST_MAX_BYTES_PER_THREAD`` (a CTA pair's
    epilogue owns half of the pair tile's rows per CTA).

    The store lowering renders the hoist only on the static-full
    TMA-store epilogue; this mirrors that from the config (the plan's
    TMA-store fact also needs the output's TMA legality, and the hoisting
    store must read the exact-shape operand itself; the lowering checks
    both). The tile must divide the compile-time static extents
    (``_static_full_tiles``: the edge-tile TMA-store families and the
    predicated SIMT store take no hoist), and a clustered config must run
    the tcgen05 CTA pair (``_config_is_two_cta_mma``): the clustered
    single-CTA family (16-bit ``bm=128`` with ``tcgen05_cluster_m=2``)
    has no role-local TMA-store epilogue. A fragment whose thread spans
    several rows (an epilogue tile narrower than the 128-lane TMEM
    datapath, e.g. ``bm=64``) is legal: the lowering re-lays each
    subtile's slice onto the accumulator carrier's profile.

    On a materialized chain the hoist renders on every GEMM launch with
    an exact-shape auxiliary operand (``chain_launches``); each is judged
    as the renderer sees it (``region``).
    """
    rowvec_facts = state.rowvec_aux_facts
    if (
        not state.search_enabled
        or not state.exact_shape_aux_kernel_detected
        or rowvec_facts is None
    ):
        return False
    if region is None and state.materialized_matmul_block_ids:
        launches = facts.chain_launches(state, config, aux_only=True)
        return bool(launches) and all(
            aux_fragment_hoist_admissible(state, launch, region=launch_region)
            for launch_region, launch in launches
        )
    if (
        config.get(TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY)
        != TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
        or config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY, TCGEN05_AUX_LOAD_MODE_SIMT)
        != TCGEN05_AUX_LOAD_MODE_SIMT
        or config.get(TCGEN05_C_STORE_MODE_CONFIG_KEY, TCGEN05_C_STORE_MODE_NORMAL)
        != TCGEN05_C_STORE_MODE_NORMAL
        or config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
    ):
        return False
    config_view = facts._matmul_config_view(state, config, region=region)
    if config_view is None:
        return False
    block_sizes, m_index, n_index, k_index = config_view
    bm = block_sizes[m_index]
    bn = block_sizes[n_index]
    bk = block_sizes[k_index]
    cluster_m = config.get("tcgen05_cluster_m", 1)
    if not (
        isinstance(bm, int)
        and isinstance(bn, int)
        and isinstance(bk, int)
        and bm > 0
        and bn > 0
        and bk > 0
        and cluster_m in (1, 2)
    ):
        return False
    if not facts._static_full_tiles(
        state, bm=bm, bn=_stored_block_n(config, bn), bk=bk, region=region
    ):
        return False
    if region is not None and (
        # The one-shot flat launch of a chain has no whole-fragment hoist
        # (``memory_ops`` renders it on the role-local persistent
        # schedule only).
        config.get("pid_type") == "flat"
        or _chain_launch_arena_refusal(
            state, config, region=region, bm=bm, bn=bn, bk=bk
        )
    ):
        return False
    is_two_cta = facts._config_is_two_cta_mma(state, config, bm=bm, cluster_m=cluster_m)
    if cluster_m == 2 and not is_two_cta:
        return False
    rows = bm // 2 if is_two_cta else bm
    if rows <= 0:
        return False
    groups = epi_warp_groups_knob(config)
    if groups > 1:
        # Each epilogue warp group hoists the fragments of its own
        # subtiles through the auxiliary ring, ``ceil(count / G)`` of
        # them (the long groups of a ragged split; the store lowering's
        # ring budget prices the same count), not the average share.
        count = smem.epilogue_subtile_count(state, config, region=region)
        if count is None:
            return False
        epi_tile_m, epi_tile_n = smem.epilogue_subtile(
            state,
            bm=bm,
            bn=bn,
            cluster_m=cluster_m,
            stage_rows=smem._store_lowering_stages_rows(config),
            epi_subtile_n=epi_subtile_n_knob(config),
            c_stages=non_bool_int_knob(config, "tcgen05_c_stages", 2),
            aux_load_mode=aux_load_mode_knob(config),
        )
        return (
            tcgen05_aux_prefetch_bytes_per_thread(
                epi_tile_m=epi_tile_m,
                epi_tile_n=epi_tile_n,
                itemsize=smem.aux_fragment_itemsize(rowvec_facts),
                depth=-(-count // groups) - 1,
            )
            <= TCGEN05_AUX_FRAGMENT_HOIST_MAX_BYTES_PER_THREAD
        )
    return (
        tcgen05_aux_fragment_bytes_per_thread(
            bm=rows,
            bn=bn,
            itemsize=smem.aux_fragment_itemsize(rowvec_facts),
            epi_warps=epi_warps_knob(config),
        )
        <= TCGEN05_AUX_FRAGMENT_HOIST_MAX_BYTES_PER_THREAD
    )


def _standard_tma_epilogue_schedule_refusal(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    region: int | None = None,
    partial_output_tiles: bool = False,
    allow_epi_tma: bool = False,
    allow_batched: bool = False,
    allow_clc: bool = False,
) -> str | None:
    """Why ``config`` is not the standard role-local TMA-store epilogue.

    The epilogue subtile knob, the epilogue warp groups and the auxiliary
    prefetch ring render on the one schedule the store lowering's default
    subtile loop owns: the monolithic role-local strategy with four
    epilogue warps, the default layout without overrides, the normal
    TMA store, register (SIMT) auxiliary reads, static full tiles of a
    rank-2 row-major output and -- clustered -- the 256-row CtaGroup.TWO
    pair. Every other family (grouped, store or C-input warps, the
    diagnostic layouts) keeps its own epilogue. ``partial_output_tiles``
    also admits the partial tiles of an output-edge GEMM's plain identity
    store on the persistent 256-row 2x1 pair, which stores every tile
    through the clipping TMA store (``_partial_output_pair_tiles``).  A
    materialized chain's
    GEMM launches run this schedule each (``region``: the launch judged,
    as ``region_launch_config`` projects it); judged on the whole-kernel
    config of a chain (``region`` None) the knobs are refused, as the
    callers that have no launch in hand expect.
    """
    is_clc = (
        allow_clc
        and config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
        == Tcgen05PersistenceModel.CLC_PERSISTENT.value
    )
    expected: dict[str, object] = {
        TCGEN05_STRATEGY_CONFIG_KEY: (
            Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
            if is_clc
            else Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value
        ),
        TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY: Tcgen05LayoutStrategy.DEFAULT.value,
        TCGEN05_EPILOGUE_LAYOUT_CONFIG_KEY: "normal",
        TCGEN05_C_STORE_MODE_CONFIG_KEY: TCGEN05_C_STORE_MODE_NORMAL,
        "tcgen05_num_epi_warps": TCGEN05_EPI_WARPS_PER_GROUP,
        TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY: 1 if is_clc else 0,
        TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY: 0,
        TCGEN05_WARP_SPEC_STORE_WARPS_KEY: 0,
    }
    for key, default in expected.items():
        value = config.get(key, default)
        if type(value) is not type(default) or value != default:
            return f"requires {key}={default!r}"
    aux_mode = config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY, TCGEN05_AUX_LOAD_MODE_SIMT)
    allowed_aux_modes = (
        (TCGEN05_AUX_LOAD_MODE_SIMT, TCGEN05_AUX_LOAD_MODE_EPI_TMA)
        if allow_epi_tma
        else (TCGEN05_AUX_LOAD_MODE_SIMT,)
    )
    if aux_mode not in allowed_aux_modes:
        return "requires the register (simt) auxiliary load mode"
    if config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) is not None:
        return "is not available for grouped matmuls"
    if config.get(TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY):
        return "requires the launch-axis role coordinates"
    if config.get(TCGEN05_DIAGNOSTIC_INVALID_OUTPUT_CONFIG_KEY):
        return "is not available with the diagnostic invalid output"
    if any(config.get(key) is not None for key in TCGEN05_LAYOUT_OVERRIDES_KEYS):
        return "requires no explicit layout overrides"
    if (
        not is_clc
        and config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
        == Tcgen05PersistenceModel.CLC_PERSISTENT.value
    ):
        return "is not validated with CLC persistence"
    if region is None and state.materialized_matmul_block_ids:
        return "is judged per GEMM launch on a materialized fission chain"
    if state.matmul_has_leading_passthrough and not allow_batched:
        return "requires a rank-2 matmul"
    pipeline_facts = facts._launch_pipeline_facts(state, region)
    if pipeline_facts is not None and pipeline_facts.output_column_major:
        return "requires a row-major output"
    cluster_m = config.get("tcgen05_cluster_m", 1)
    if type(cluster_m) is not int or cluster_m not in (1, 2):
        return "requires tcgen05_cluster_m in (1, 2)"
    view = facts._matmul_config_view(state, config, region=region)
    if view is None:
        return "requires the tcgen05 matmul block view"
    blocks, mi, ni, ki = view
    bm, bn, bk = blocks[mi], blocks[ni], blocks[ki]
    if not all(type(value) is int and value > 0 for value in (bm, bn, bk)):
        return "requires integer tcgen05 block sizes"
    bm, bn, bk = cast("int", bm), cast("int", bn), cast("int", bk)
    if not facts._static_full_tiles(
        state, bm=bm, bn=_stored_block_n(config, bn), bk=bk, region=region
    ) and not (
        partial_output_tiles
        and region is None
        and _partial_output_pair_tiles(state, config, bm=bm, bk=bk)
    ):
        return "requires static full output tiles"
    if cluster_m == 2 and not (
        facts._config_is_two_cta_mma(state, config, bm=bm, cluster_m=2)
        and bm == TCGEN05_TWO_CTA_BLOCK_M
    ):
        return (
            f"requires the {TCGEN05_TWO_CTA_BLOCK_M}-row CtaGroup.TWO pair "
            "tile when tcgen05_cluster_m=2"
        )
    if region is not None:
        if config.get("pid_type") == "flat":
            # The one-shot flat launch of a chain (a GEMM left
            # ``inherit``) is not the role-local persistent schedule the
            # subtile loop rewrites render on (``memory_ops`` refuses
            # them there).
            return (
                "renders on the persistent GEMM launches of a materialized "
                "chain (a launch left flat keeps the per-subtile register reads)"
            )
        return _chain_launch_arena_refusal(
            state, config, region=region, bm=bm, bn=bn, bk=bk
        )
    return None


def _partial_output_pair_tiles(
    state: CuteTcgen05Config, config: dict[str, object], *, bm: int, bk: int
) -> bool:
    """Whether every tile of ``config``, partial ones included, stores through
    the TMA store of the persistent 256-row 2x1 CTA pair: an output-edge
    GEMM (a ragged M or N over whole K tiles, ``output_edge_persistent_admitted``)
    whose epilogue is the plain identity store (``facts.plain_identity_store``),
    on that pair and a persistent pid type. The pair's partial-output store
    (``cute_mma``'s ``tcgen05_partial_output_tma_store``) clips each
    subtile's box at M and N, as it does on its default subtile. Other
    epilogues (several stores, a chain) and the 2x2 cluster are not
    measured on edge tiles with a configured subtile and stay refused."""
    extents = state.matmul_compile_time_static_extents
    pid_type = config.get("pid_type", "flat")
    return (
        state.output_edge_persistent_admitted
        and facts.plain_identity_store(state)
        and extents is not None
        and isinstance(extents[2], int)
        and extents[2] % bk == 0
        and config.get("tcgen05_cluster_m", 1) == 2
        and config.get("tcgen05_cluster_n", 1) == 1
        and bm == TCGEN05_TWO_CTA_BLOCK_M
        and isinstance(pid_type, str)
        and pid_type.startswith("persistent")
    )


def _chain_launch_arena_refusal(
    state: CuteTcgen05Config,
    launch: dict[str, object],
    *,
    region: int,
    bm: int,
    bn: int,
    bk: int,
) -> str | None:
    """Why a chain's GEMM launch cannot price its epilogue rings.

    The launch's AB ring is bounded by its region's allocation proof
    (``_materialized_paired_stage_limits`` for a persistent two-CTA
    launch, ``_materialized_one_cta_stage_limits`` for a persistent
    one-CTA one, ``_flat_region_ab_stage_limits`` for a flat one): the rings
    the epilogue knobs add are charged there, so a launch the proofs do
    not cover (no facts; a flat launch outside the one-CTA model's tiles)
    cannot take them.  Fails closed.
    """
    launch_facts = facts.region_launch_facts(state, region)
    if launch_facts is None:
        return "needs the GEMM launch's allocation proof"
    if launch.get("tcgen05_cluster_m", 1) == 1:
        c_stages = launch.get("tcgen05_c_stages", 2)
        acc_stages = launch.get("tcgen05_acc_stages", 2)
        if not (
            type(c_stages) is int
            and type(acc_stages) is int
            and one_cta_pipeline_tile_modeled(
                bm=bm, bn=bn, bk=bk, c_stages=c_stages, acc_stages=acc_stages
            )
        ):
            return (
                "needs the one-CTA allocation model of the chain's flat "
                "launch for its epilogue rings"
            )
    return None


def _producer_pair_subtile_refusal(
    state: CuteTcgen05Config, config: dict[str, object]
) -> str | None:
    """Why ``config`` is not the producer warp's CTA pair, the second
    schedule that renders ``tcgen05_epi_subtile_n``; None if it is.

    The C-input warp of the scheduler strategy stages the exact-shape
    operands through TensorMaps (``tcgen05_aux_load_mode='tma'``) into a
    ring the plan's epilogue tile cuts, as it cuts the C ring
    (``producer_ring_epi_subtile_n``): at (128, 32) the two rings of a
    16-bit GEMM with one residual take 32 KiB instead of 64, which is one
    more 64-deep AB stage on the 256x256 pair. Static or CLC persistent,
    whole or partial output tiles (the partial-output TMA store; the store
    lowering refuses a full/edge split, whose fringe tiles store through
    SIMT). The register-read (SIMT) producer and the epilogue-issued ring
    keep CuTe's with-source subtile; a kernel without staged operands
    takes the plan's own narrow subtile where it pays (``cute_mma``'s
    ``tcgen05_plain_narrow_subtile``).
    """
    # The producer's own knobs must be set; the rest default to the value
    # the schedule needs.
    producer: dict[str, object] = {
        TCGEN05_STRATEGY_CONFIG_KEY: Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value,
        TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY: 1,
        TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY: 1,
        TCGEN05_AUX_LOAD_MODE_CONFIG_KEY: TCGEN05_AUX_LOAD_MODE_TMA,
        "tcgen05_cluster_m": 2,
    }
    defaults: dict[str, object] = {
        TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY: Tcgen05LayoutStrategy.DEFAULT.value,
        TCGEN05_EPILOGUE_LAYOUT_CONFIG_KEY: "normal",
        TCGEN05_C_STORE_MODE_CONFIG_KEY: TCGEN05_C_STORE_MODE_NORMAL,
        "tcgen05_num_epi_warps": TCGEN05_EPI_WARPS_PER_GROUP,
        TCGEN05_WARP_SPEC_STORE_WARPS_KEY: 0,
    }
    for key, wanted in producer.items():
        value = config.get(key)
        if type(value) is not type(wanted) or value != wanted:
            return f"requires {key}={wanted!r}"
    for key, wanted in defaults.items():
        value = config.get(key, wanted)
        if type(value) is not type(wanted) or value != wanted:
            return f"requires {key}={wanted!r}"
    if not (state.exact_shape_aux_kernel_detected and state.exact_aux_tma_provable):
        return "requires exact-shape operands a TensorMap may address"
    if config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) is not None:
        return "is not available for grouped matmuls"
    if config.get(TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY):
        return "requires the launch-axis role coordinates"
    if config.get(TCGEN05_DIAGNOSTIC_INVALID_OUTPUT_CONFIG_KEY):
        return "is not available with the diagnostic invalid output"
    if any(config.get(key) is not None for key in TCGEN05_LAYOUT_OVERRIDES_KEYS):
        return "requires no explicit layout overrides"
    if epi_warp_groups_knob(config) != 1:
        return "requires one epilogue warp group"
    if state.materialized_matmul_block_ids or state.matmul_has_leading_passthrough:
        return "requires a rank-2 matmul outside a materialized chain"
    pipeline_facts = state.pipeline_smem_facts
    if pipeline_facts is not None and pipeline_facts.output_column_major:
        return "requires a row-major output"
    view = facts._matmul_config_view(state, config)
    if view is None:
        return "requires the tcgen05 matmul block view"
    blocks, mi, _ni, _ki = view
    bm = blocks[mi]
    if not (
        type(bm) is int
        and bm == TCGEN05_TWO_CTA_BLOCK_M
        and facts._config_is_two_cta_mma(state, config, bm=bm, cluster_m=2)
    ):
        return f"requires the {TCGEN05_TWO_CTA_BLOCK_M}-row CtaGroup.TWO pair tile"
    return None


def epi_subtile_refusal(
    state: CuteTcgen05Config, config: dict[str, object], *, region: int | None = None
) -> str | None:
    """Why ``tcgen05_epi_subtile_n`` is refused for ``config``; None if admitted.

    The configured subtile is ``(per-CTA M, n)`` with ``n`` as the TMA
    store box width (``tcgen05_explicit_epilogue_tile_supported``):

    - ``n in (32, 64)`` on 16-bit outputs (and 8-bit block-quantized outputs,
      or 32-bit outputs under ``epi_tma``), with CLC admitted for ``n=32``,
      of the standard role-local TMA-store epilogue or of the producer
      warp's pair (``_producer_pair_subtile_refusal``);
    - ``n=16`` on 32-bit outputs (64B TMA box width), including batched and
      CLC schedules.

    On a materialized chain every GEMM launch renders it (``chain_launches``).
    """
    value = config.get(TCGEN05_EPI_SUBTILE_N_CONFIG_KEY)
    if value is None:
        return None
    if type(value) is not int or value not in TCGEN05_EPI_SUBTILE_N_CHOICES:
        return f"must be one of {TCGEN05_EPI_SUBTILE_N_CHOICES!r}"
    if region is None and state.materialized_matmul_block_ids:
        return facts._chain_launch_refusal(
            state,
            config,
            lambda launch, launch_region: epi_subtile_refusal(
                state, launch, region=launch_region
            ),
            aux_only=False,
        )
    aux_mode = config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY, TCGEN05_AUX_LOAD_MODE_SIMT)
    reason = _standard_tma_epilogue_schedule_refusal(
        state,
        config,
        region=region,
        partial_output_tiles=True,
        allow_epi_tma=True,
        allow_batched=(aux_mode == TCGEN05_AUX_LOAD_MODE_EPI_TMA or value == 16),
        allow_clc=value in (16, 32),
    )
    if reason is not None and (
        region is not None
        # (the producer warp's ring was run at the 16-bit outputs' subtiles
        # alone: no 64-byte box of a 32-bit output)
        or value == 16
        or _producer_pair_subtile_refusal(state, config) is not None
    ):
        return f"the configured epilogue subtile {reason}"
    rowvec_facts = state.rowvec_aux_facts
    allowed_itemsizes = (2,)
    if value == 16:
        if rowvec_facts is None or rowvec_facts.output_itemsize != 4:
            return "tcgen05_epi_subtile_n=16 needs 32-bit outputs"
    elif rowvec_facts is None or (
        rowvec_facts.output_itemsize not in allowed_itemsizes
        and not (
            aux_mode == TCGEN05_AUX_LOAD_MODE_EPI_TMA
            and rowvec_facts.output_itemsize == 4
        )
    ):
        return "the configured epilogue subtile needs 16-bit outputs"
    view = facts._matmul_config_view(state, config, region=region)
    assert view is not None
    blocks, mi, ni, _ki = view
    bm = cast("int", blocks[mi])
    bn = cast("int", blocks[ni])
    is_two_cta = config.get("tcgen05_cluster_m", 1) == 2
    epi_tile_m = tcgen05_epilogue_subtile_m(bm=bm, is_two_cta=is_two_cta)
    if not tcgen05_explicit_epilogue_tile_supported(
        is_two_cta=is_two_cta,
        bm=bm,
        bn=bn,
        tile_shape=(epi_tile_m, value, value),
    ):
        return (
            f"a ({epi_tile_m}, {value}) epilogue subtile does not partition "
            f"the {bm}x{bn} tile into whole TMA store boxes"
        )
    return None


def epi_round_subtiles_refusal(
    config: dict[str, object], *, mn_worklists: bool = True
) -> str | None:
    """Why ``tcgen05_epi_round_subtiles`` is refused for ``config``; None if
    admitted.  The round must be a choice; outside the grouped row-union
    profiles (whose normalizer sizes the C ring from it) it must divide
    ``tcgen05_c_stages``, the subtile buffers the bulk-group pipeline is
    cut into rounds of.  A grouped worklist, in either orientation, bounds
    the rows of each segment in its store, which is not the plain store the
    rounds render, unless its output shift (``tcgen05_grouped_d_shift``)
    stores whole tiles.  (The M,N worklist of transposed weights has no
    such shift: rounds beside it are refused here, and dropped by a
    repair.)  ``mn_worklists`` says the M,N worklist is judged here too: it
    is in a kernel with static shapes where every tensor of the kernel is
    proven within the reach of its row indices, and elsewhere the store
    lowering refuses it when it renders, as it did before.  The store lowering refuses the remaining
    shapes (fan-out, auxiliary chains, store warps, paired tails) when it
    renders (``tcgen05_epilogue_rounds``)."""
    value = config.get(TCGEN05_EPI_ROUND_SUBTILES_CONFIG_KEY, 1)
    if type(value) is not int or value not in TCGEN05_EPI_ROUND_SUBTILES_CHOICES:
        return f"must be one of {TCGEN05_EPI_ROUND_SUBTILES_CHOICES!r}"
    if value == 1 or config.get(GROUPED_ROW_UNION_KEY, False) is True:
        return None
    if (
        config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) == TCGEN05_GROUPED_MODE_WORKLIST_NM
        and config.get(TCGEN05_GROUPED_D_SHIFT_CONFIG_KEY) is not True
    ):
        orientation = config.get("tcgen05_grouped_worklist_orientation", "nm")
        if orientation == "nm":
            return (
                "an N,M grouped worklist stores in rounds only with "
                f"{TCGEN05_GROUPED_D_SHIFT_CONFIG_KEY}=True"
            )
        if mn_worklists:
            return (
                "an M,N grouped worklist stores in rounds only with "
                f"{TCGEN05_GROUPED_D_SHIFT_CONFIG_KEY}=True"
            )
    c_stages = config.get("tcgen05_c_stages", 2)
    if type(c_stages) is not int or c_stages % value != 0:
        return f"must divide tcgen05_c_stages={c_stages!r}"
    return None


def epi_subtile_loop_refusal(config: dict[str, object]) -> str | None:
    """Why ``tcgen05_epi_subtile_loop`` is refused for ``config``; None if
    admitted.  The rolled loop is the store lowering's default per-subtile
    loop of the TMA-store epilogue compiled as one runtime body; the loops
    that walk their subtiles at trace time (the epilogue warp groups and
    the auxiliary prefetch ring index ring buffers by the subtile; a store
    round spans several) and the diagnostic layouts' own loops have no
    rolled form, and a register-direct or skipped store has no such loop;
    nor has the loop of a TMEM-A operand ring (``tcgen05_a_source='tmem'``),
    which the store lowering writes unrolled where the ring overlaps the
    accumulator's columns (its ``acc_overlap_active`` header picks the
    subtiles' order by the accumulator's phase), so the knob refuses the
    ring whole.  The stores the config does not name (the SIMT store of a partial tile,
    a fragment or exchange epilogue) keep their own loops: the knob is
    inert there.  ``auto``, the default, and ``unrolled`` are admitted
    everywhere: the store lowering's own rule
    (``cute_epilogue.epilogue_chain_prefers_rolled_subtile_loop``) rolls
    the default per-subtile loop alone."""
    value = config.get(
        TCGEN05_EPI_SUBTILE_LOOP_CONFIG_KEY, TCGEN05_EPI_SUBTILE_LOOP_AUTO
    )
    if value not in TCGEN05_EPI_SUBTILE_LOOPS:
        return f"must be one of {TCGEN05_EPI_SUBTILE_LOOPS!r}"
    if value != TCGEN05_EPI_SUBTILE_LOOP_ROLLED:
        return None
    if epi_warp_groups_knob(config) > 1:
        return (
            "the rolled loop needs one epilogue warp group "
            f"({TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY}=1): the groups walk "
            "their subtiles at trace time"
        )
    if config.get(TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY, 0) != 0:
        return (
            "the rolled loop needs no auxiliary prefetch ring "
            f"({TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY}=0): the ring "
            "indexes its register buffers by the subtile at trace time"
        )
    if config.get(TCGEN05_EPI_ROUND_SUBTILES_CONFIG_KEY, 1) != 1:
        return (
            "the rolled loop needs the per-subtile store "
            f"({TCGEN05_EPI_ROUND_SUBTILES_CONFIG_KEY}=1)"
        )
    if config.get(TCGEN05_EPILOGUE_LAYOUT_CONFIG_KEY, "normal") != "normal":
        return (
            "the rolled loop needs the normal epilogue layout "
            f"({TCGEN05_EPILOGUE_LAYOUT_CONFIG_KEY}='normal')"
        )
    if (
        config.get(TCGEN05_C_STORE_MODE_CONFIG_KEY, TCGEN05_C_STORE_MODE_NORMAL)
        != TCGEN05_C_STORE_MODE_NORMAL
    ):
        return (
            "the rolled loop needs the TMA store "
            f"({TCGEN05_C_STORE_MODE_CONFIG_KEY}={TCGEN05_C_STORE_MODE_NORMAL!r})"
        )
    if config.get(TCGEN05_A_SOURCE_CONFIG_KEY) == TCGEN05_A_SOURCE_TMEM:
        return (
            "the rolled loop needs operand A's ring in shared memory "
            f"({TCGEN05_A_SOURCE_CONFIG_KEY}={TCGEN05_A_SOURCE_SMEM!r}): a "
            "TMEM-A ring that overlaps the accumulator walks the subtiles in "
            "an order it picks at run time"
        )
    return None


def epi_subtile_loop_math_bound(state: CuteTcgen05Config) -> bool:
    """Whether the default per-subtile loop of the kernel's store computes a
    transcendental op of the chain that reads the accumulator, the body a
    seed rolls (``seeds.autotune_seed_configs``): an op that the row-vector
    hoist leaves to every element (``hoisted_transcendental_ops``).  A chain
    whose transcendental ops are all row-vector expressions
    (``c * sigmoid(gate[n])``) is no such body on any tile, whether the
    store lowering hoists them there (128 rows or more per CTA) or the loop
    computes them: fp16 1024x1024x4096 on GB300, the rolled loop against the
    unrolled one, 10.71 against 10.18 us on the 128x128 pair of
    ``c * sigmoid(gate[n])`` (the loop computes the sigmoid), 10.84 against
    10.54 for ``c + exp(bias[n])``, 23.46 against 23.21 on a flat 64-row
    tile and level on a 256-row pair, where the hoist runs."""
    pipeline = state.pipeline_smem_facts
    rowvec = state.rowvec_aux_facts
    return (pipeline is not None and pipeline.epilogue_loop_transcendental) or (
        rowvec is not None
        and rowvec.transcendental_ops > rowvec.hoisted_transcendental_ops
    )


def epi_subtile_loop_trips(
    state: CuteTcgen05Config, config: dict[str, object]
) -> int | None:
    """Subtiles the default per-subtile loop of ``config``'s store walks on
    one CTA: ``smem.epilogue_subtile_count`` and, on the 128-row
    CtaGroup.TWO pair, whose N-permuted per-CTA tile that count leaves out,
    the count the store lowering takes for its own choice of the loop's
    form (CuTe's tile of the 64-row half,
    ``pipeline_smem.tcgen05_priced_epilogue_tile``: one (64, 64) subtile on
    the 64-wide pair, two on the 128-wide, four on the 256-wide).  None
    where neither counts: no block view, a four-CTA cluster, that pair
    without the paired pipeline's facts."""
    count = smem.epilogue_subtile_count(state, config)
    if count is not None:
        return count
    pipeline = state.pipeline_smem_facts
    view = facts._matmul_config_view(state, config)
    if pipeline is None or view is None:
        return None
    blocks, mi, ni, _ki = view
    bm, bn = blocks[mi], blocks[ni]
    cluster_m = config.get("tcgen05_cluster_m", 1)
    if not (
        type(bm) is int
        and type(bn) is int
        and type(cluster_m) is int
        and tcgen05_is_two_cta_m128(
            is_two_cta=facts._config_is_two_cta_mma(
                state, config, bm=bm, cluster_m=cluster_m
            ),
            bm=bm,
        )
    ):
        return None
    epi_m, epi_n = tcgen05_priced_epilogue_tile(
        bm=bm,
        bn=bn,
        output_dtype_bytes=pipeline.output_dtype_bytes,
        output_column_major=pipeline.output_column_major,
    )
    rows = bm // 2
    if rows % epi_m or bn % epi_n:
        return None
    return (rows // epi_m) * (bn // epi_n)


def epi_subtile_loop_rows(
    state: CuteTcgen05Config, config: dict[str, object]
) -> int | None:
    """Rows of ``config``'s M tile that one CTA's epilogue stores: a CTA
    pair's CTA owns half of the pair's tile.  None without a block view."""
    view = facts._matmul_config_view(state, config)
    if view is None:
        return None
    blocks, mi, _ni, _ki = view
    bm = blocks[mi]
    cluster_m = config.get("tcgen05_cluster_m", 1)
    if not (type(bm) is int and type(cluster_m) is int):
        return None
    two_cta = facts._config_is_two_cta_mma(state, config, bm=bm, cluster_m=cluster_m)
    return bm // 2 if two_cta else bm


def rolled_subtile_loop_seeded(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    """Whether a seed of a math-bound kernel asks for the rolled subtile
    loop (``seeds.autotune_seed_configs``): where its schedule has the loop
    (``epi_subtile_loop_refusal``), one CTA stores 128 rows or more of the
    tile (``epi_subtile_loop_rows``), and it does not walk just one or two
    subtiles (``epi_subtile_loop_trips``; a tile whose count is not known,
    the four-CTA cluster's, asks for it), the bound the store lowering has
    for the loop it rolls by itself (a heavy chain's: two copies fit the
    instruction cache, and the second subtile's math overlaps the first
    one's store).

    One body for one or two subtiles never read faster, and on two it read
    slower.  GB300, fp16 and bf16, one transcendental op (SiLU, ``sigmoid(acc
    + bias[n])``), the same config rolled against unrolled, interleaved in
    one process, us per call at steady state:

        subtiles  tile, shape                            rolled  unrolled
        1         128x64 pair, 128x4096x4096 (SiLU)       11.10    11.07
        2         128x128 pair, 1024x1024x4096 (sigmoid)  10.90    10.56
        2         128x128 pair, 1024x1024x1024 (SiLU)      5.89     5.69
        2         256x64 pair, 1024x1024x1024 (SiLU)      11.05    10.82
        4         flat 64x128 tile, 1024x1024x4096 (SiLU) 22.95    22.27
        8         256x256 pair, 5000x4096x1024 (SiLU)     31.27    32.96
        8         256x256 pair, 1000x4096x4096 (SiLU)     25.57    25.97

    Seven configs of one subtile read within 0.3% and eight of two subtiles
    level to 3.5% slower.  The tuned 256x256 pair of SiLU 4096x11008x4096
    read level at steady state and 3 to 4% faster on the autotuner's
    cold-L2 timer.

    A tile of 64 rows per CTA (the 128-row CtaGroup.TWO pair, a 64-row
    tile) keeps the unrolled loop over four subtiles too.  The 128x256
    pair, fp16 2048x1024x1024, rolled and unrolled:

        sigmoid(acc)                               7.56    7.43
        sigmoid(acc + residual[m, n])             10.17   10.11
        sigmoid(acc + bias[n])                     8.59    7.51
        silu(acc + bias[n])                        9.19    8.63
        tanh(acc + bias[n])                        8.85    8.72
        SiLU (examples/matmul.py's epilogue)       8.03    8.26
        tanh(acc)                                  7.88    8.46

    A row vector's ``pre_acc_wait`` copy lives in registers on these tiles
    (the store lowering's ``aux_rmem_full``), and the loop reads its slice
    by the subtile's index: one runtime body gives up what that copy buys
    (the sigmoid row with ``post_acc_wait``, which loads each slice in the
    loop: 8.63 against 8.55; 512x4096x4096: 19.58 against 17.48 with the
    copy, 18.57 against 18.56 without).  Without an operand beside it the
    op decides: the sigmoid reads 2% slower from one body, the SiLU 1 to 3%
    faster (eight readings) and the tanh 7% faster, and the stamp does not
    tell one op from another, so these tiles go without it: a default no
    slower than the unrolled one for every kernel, at the price of the
    SiLU's and the tanh's gain there.  The 128-row pairs are the small-grid
    default, which promotes a seed with what it asks for
    (``_small_grid_pair_default``), so the default of a 128-row pair is the
    unrolled loop.

    Four subtiles of 128 rows read either way and keep the stamp (the
    search flips the knob): the ragged shapes' 256x256 pair with a row
    vector (four (128, 64) subtiles, the row staged in shared memory) 5 to
    6% faster for ``tanh`` and ``silu(acc + bias[n])`` and from 4.5% faster
    to 2.7% slower over eleven shapes of ``sigmoid(acc + bias[n])``."""
    requested = {
        **config,
        TCGEN05_EPI_SUBTILE_LOOP_CONFIG_KEY: TCGEN05_EPI_SUBTILE_LOOP_ROLLED,
    }
    if epi_subtile_loop_refusal(requested) is not None:
        return False
    rows = epi_subtile_loop_rows(state, config)
    if rows is not None and rows < 128:
        return False
    trips = epi_subtile_loop_trips(state, config)
    return trips is None or trips > 2


def grouped_worklist_epilogue_subtiles(
    state: CuteTcgen05Config, config: dict[str, object]
) -> int | None:
    """The epilogue subtiles a CTA of a device worklist's tile walks.

    None where the config names no worklist profile or the bind recorded no
    worklist facts (codegen then counts them on the kernel it builds).
    """
    view = facts._matmul_config_view(state, config)
    worklist_facts = state.grouped_worklist_smem_facts
    if view is None or worklist_facts is None:
        return None
    blocks, _mi, _ni, ki = view
    block_k = config.get(TCGEN05_GROUPED_AB_TILE_K_CONFIG_KEY)
    profile = resolve_tcgen05_grouped_worklist_mma_profile(
        config, block_k=blocks[ki] if block_k is None else block_k
    )
    if profile is None:
        return None
    overrides = layout_overrides_from_config(config)
    epi_tile_m, epi_tile_n = tcgen05_grouped_worklist_epilogue_shape(
        bm=profile.mma_m,
        bn=profile.mma_n,
        cluster_m=profile.cluster_m,
        output_dtype_bytes=worklist_facts.output_dtype_bytes,
        orientation=str(config.get("tcgen05_grouped_worklist_orientation", "nm")),
        explicit_shape=(
            (overrides.epi_tile_m, overrides.epi_tile_n)
            if overrides.epi_tile_m is not None and overrides.epi_tile_n is not None
            else None
        ),
    )
    return (
        (profile.mma_m // profile.cluster_m)
        * profile.mma_n
        // (epi_tile_m * epi_tile_n)
    )


def _grouped_epi_warp_groups_refusal(
    state: CuteTcgen05Config, config: dict[str, object], groups: int
) -> str | None:
    """Why a grouped config does not take ``groups`` epilogue warp groups.

    The epilogue lanes of a device worklist that stores a program of its
    accumulator (``grouped_worklist_program``) share nothing: no C ring, no
    barrier, no TMA store. A group is then four more warps that compute
    every ``groups``-th epilogue subtile from the registers they load
    (``worklist_program_store``), and each needs a subtile of its own. Every
    other grouped kernel keeps one group: the warps of a TMA-store worklist
    meet at one C ring and its barrier, and placed rows stage one subtile
    for all four.
    """
    if (
        config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) != TCGEN05_GROUPED_MODE_WORKLIST_NM
        or not state.grouped_worklist_program
    ):
        return (
            "epilogue warp groups run on a grouped matmul only where the "
            "epilogue lanes of its device worklist store a program of the "
            "accumulator"
        )
    expected: dict[str, object] = {
        "tcgen05_num_epi_warps": TCGEN05_EPI_WARPS_PER_GROUP,
        TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY: 0,
        TCGEN05_WARP_SPEC_STORE_WARPS_KEY: 0,
    }
    for key, default in expected.items():
        value = config.get(key, default)
        if type(value) is not type(default) or value != default:
            return (
                f"epilogue warp groups of a worklist program require {key}={default!r}"
            )
    subtiles = grouped_worklist_epilogue_subtiles(state, config)
    if subtiles is not None and subtiles < groups:
        return (
            f"{groups} epilogue warp groups need a subtile each; a CTA of this "
            f"worklist tile has {subtiles}"
        )
    return None


def worklist_program_subtiles_refusal(
    state: CuteTcgen05Config, config: dict[str, object]
) -> str | None:
    """Why ``tcgen05_worklist_program_subtiles`` is refused; None if admitted.

    The key names the form of the subtile loop of the epilogue lanes that
    store a program of a device worklist's accumulator
    (``worklist_program_store``): no other kernel has that loop.
    """
    value = config.get(TCGEN05_WORKLIST_PROGRAM_SUBTILES_CONFIG_KEY)
    if value is None:
        return None
    if value not in TCGEN05_WORKLIST_PROGRAM_SUBTILES_CHOICES:
        return f"must be one of {TCGEN05_WORKLIST_PROGRAM_SUBTILES_CHOICES!r}"
    if (
        config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) != TCGEN05_GROUPED_MODE_WORKLIST_NM
        or not state.grouped_worklist_program
    ):
        return (
            "the form of the subtile loop is named only where the epilogue "
            "lanes of a device worklist store a program of the accumulator"
        )
    return None


def epi_warp_groups_refusal(
    state: CuteTcgen05Config, config: dict[str, object], *, region: int | None = None
) -> str | None:
    """Validate the schedule and the reduction walk of each launch."""
    reason = epi_warp_groups_schedule_refusal(state, config, region=region)
    if reason is not None or config.get(TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY, 1) == 1:
        return reason
    if config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) is not None or (
        region is None and state.materialized_matmul_block_ids
    ):
        # Grouped stores and the individual launches were checked above.
        return None
    # The store walk for out = acc, partial = acc.sum(0) (or sum(1))
    # needs one warp group. The launch records the column exchange or
    # the row hand-off even for atomic sinks with no dense GEMM proof.
    pipeline = facts._launch_pipeline_facts(state, region)
    if pipeline is not None and (pipeline.has_col_exchange or pipeline.exchange_bytes):
        return "a reduction epilogue requires one group of four warps"
    return None


def epi_warp_groups_schedule_refusal(
    state: CuteTcgen05Config, config: dict[str, object], *, region: int | None = None
) -> str | None:
    """Whether the store schedule itself can split across groups.

    Mirrors the store lowering's gate (``memory_ops``, which fails closed
    on the same facts): the standard role-local TMA-store epilogue with
    the pre-loop or before-store C acquire, the accumulator wait inside
    the subtile loop (the groups move it ahead of their own loop), no
    staged row-vector operands (the row stages are sized per warp), shared
    fanout on a kernel with several output stores (each group
    must walk both outputs' subtiles together) and a known subtile count.
    On a materialized chain every GEMM launch renders the groups
    (``chain_launches``). A grouped matmul takes the groups where its
    device worklist stores a program (``_grouped_epi_warp_groups_refusal``).
    """
    groups = config.get(TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY, 1)
    if type(groups) is int and groups == 1:
        return None
    if type(groups) is not int or groups not in TCGEN05_EPI_WARP_GROUP_CHOICES:
        return f"must be one of {TCGEN05_EPI_WARP_GROUP_CHOICES!r}"
    if state.staged_epilogue:
        return "is not supported for tcgen05 staged epilogues"
    if config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) is not None:
        return _grouped_epi_warp_groups_refusal(state, config, groups)
    if config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True and state.region_phase_deps:
        return (
            "epilogue warp groups are not supported on dependent merged "
            "barrier launches (producer completion waits on single-group "
            "epilogue warps)"
        )
    if region is None and state.materialized_matmul_block_ids:
        return facts._chain_launch_refusal(
            state,
            config,
            lambda launch, launch_region: epi_warp_groups_refusal(
                state, launch, region=launch_region
            ),
            aux_only=False,
        )
    if (
        config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
        == Tcgen05PersistenceModel.CLC_PERSISTENT.value
    ):
        return (
            "epilogue warp groups have no place for the scheduler warp of a CLC launch"
        )
    reason = _standard_tma_epilogue_schedule_refusal(state, config, region=region)
    if reason is not None:
        return f"epilogue warp groups {reason}"
    pid_type = config.get("pid_type", "flat")
    if not (isinstance(pid_type, str) and pid_type.startswith("persistent")):
        # Codegen runs the groups on the role-local epilogue, which only a
        # persistent kernel's role launch has (``tcgen05_use_role_local_epi``):
        # a flat tile (the small-grid default's one-CTA 64x64 tile, split K
        # included) keeps one group.
        return (
            "epilogue warp groups require a persistent pid type (the "
            "role-local epilogue)"
        )
    if config.get(
        TCGEN05_C_ACQUIRE_PLACEMENT_CONFIG_KEY, TCGEN05_C_ACQUIRE_PLACEMENT_PRE_LOOP
    ) not in (
        TCGEN05_C_ACQUIRE_PLACEMENT_PRE_LOOP,
        TCGEN05_C_ACQUIRE_PLACEMENT_BEFORE_STORE,
    ):
        return (
            "epilogue warp groups require the pre_loop or before_store C "
            "acquire placement"
        )
    if (
        config.get(
            TCGEN05_ACC_WAIT_PLACEMENT_CONFIG_KEY,
            TCGEN05_ACC_WAIT_PLACEMENT_SUBTILE_LOOP,
        )
        != TCGEN05_ACC_WAIT_PLACEMENT_SUBTILE_LOOP
    ):
        return (
            "epilogue warp groups wait for the accumulator ahead of their own "
            f"subtile loop; they require {TCGEN05_ACC_WAIT_PLACEMENT_CONFIG_KEY}="
            f"{TCGEN05_ACC_WAIT_PLACEMENT_SUBTILE_LOOP!r}"
        )
    rowvec_facts = state.rowvec_aux_facts
    if (
        rowvec_facts is not None
        and rowvec_facts.rows
        and config.get(TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY)
        == TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
    ):
        return (
            "epilogue warp groups do not stage row-vector operands "
            f"({TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY}="
            f"{TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT!r} with a row-vector "
            "auxiliary)"
        )
    if (
        rowvec_facts is not None
        and rowvec_facts.output_count >= 2
        and config.get(FANOUT_CONFIG_KEY, "off") != "shared"
    ):
        return (
            "epilogue warp groups on a kernel with several output stores need "
            f"the shared fanout epilogue ({FANOUT_CONFIG_KEY}='shared')"
        )
    if smem.epilogue_subtile_count(state, config, region=region) is None:
        return "epilogue warp groups need a known epilogue subtile count"
    view = facts._matmul_config_view(state, config, region=region)
    assert view is not None
    blocks, _mi, ni, _ki = view
    bn = cast("int", blocks[ni])
    if bn < tcgen05_role_launch_n_width(groups):
        # The role launch's N width (a power of two covering the ``4G +
        # 2`` warps) has to divide the N tile.
        return (
            f"{groups} epilogue warp groups launch "
            f"{tcgen05_role_launch_n_width(groups)} warp rows, more than the "
            f"{bn}-wide N tile has columns"
        )
    return None


def aux_prefetch_refusal(
    state: CuteTcgen05Config, config: dict[str, object], *, region: int | None = None
) -> str | None:
    """Why ``tcgen05_aux_prefetch_subtiles`` is refused; None if admitted.

    The ring needs the exact-shape auxiliary operand and the
    ``pre_acc_wait`` placement the hoist needs, the standard role-local
    TMA-store epilogue, no whole-fragment hoist (which supersedes it),
    and a depth within ``aux_prefetch_depth_limit``.  On a materialized
    chain it renders on every GEMM launch with an exact-shape auxiliary
    operand (``chain_launches``).
    """
    depth = config.get(TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY, 0)
    if type(depth) is int and depth == 0:
        return None
    if type(depth) is not int or depth < 0 or depth > TCGEN05_AUX_PREFETCH_MAX_SUBTILES:
        return f"must be an integer in [0, {TCGEN05_AUX_PREFETCH_MAX_SUBTILES}]"
    if not state.exact_shape_aux_kernel_detected:
        return (
            "the auxiliary prefetch ring needs an exact-shape rank-2 "
            "auxiliary operand in the epilogue chain"
        )
    if region is None and state.materialized_matmul_block_ids:
        return facts._chain_launch_refusal(
            state,
            config,
            lambda launch, launch_region: aux_prefetch_refusal(
                state, launch, region=launch_region
            ),
            aux_only=True,
        )
    if (
        config.get(TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY)
        != TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
    ):
        return (
            "the auxiliary prefetch ring needs "
            f"{TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY}="
            f"{TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT!r}"
        )
    reason = _standard_tma_epilogue_schedule_refusal(state, config, region=region)
    if reason is not None:
        return f"the auxiliary prefetch ring {reason}"
    if config.get(TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY) is True:
        return (
            "the auxiliary prefetch ring is superseded by the whole-fragment "
            f"hoist ({TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY}=True)"
        )
    limit = smem.aux_prefetch_depth_limit(state, config, region=region)
    if limit is None:
        return "the auxiliary prefetch ring needs a known epilogue subtile"
    if depth > limit:
        return (
            f"a {depth}-deep auxiliary prefetch ring holds more than "
            f"{TCGEN05_AUX_FRAGMENT_HOIST_MAX_BYTES_PER_THREAD} bytes per "
            f"epilogue thread at this subtile, or reaches the group's last "
            f"subtile (deepest fitting depth {limit})"
        )
    return None


def _normalize_epilogue_groups(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """Judge the epilogue subtile, warp groups and auxiliary prefetch ring.

    In order of dependence: the subtile (the groups' subtile count and
    the ring's budget read it), the groups (one C stage per group is
    legal only with two or more), the hoist at the final group count
    (its budget is the per-group share), then the ring (superseded by an
    admitted hoist, clamped to the deepest fitting depth in search), and
    last the subtile loop's form, which has no rolled form beside the
    groups, the ring or a store round (``epi_subtile_loop_refusal``).
    Explicit configs are refused with the reason.
    """
    if not state.search_enabled:
        return
    reason = epi_subtile_refusal(state, config)
    if reason is not None:
        if fix_invalid:
            config[TCGEN05_EPI_SUBTILE_N_CONFIG_KEY] = None
        else:
            raise InvalidConfig(
                f"{TCGEN05_EPI_SUBTILE_N_CONFIG_KEY}="
                f"{config.get(TCGEN05_EPI_SUBTILE_N_CONFIG_KEY)!r}: {reason}"
            )
    reason = epi_round_subtiles_refusal(
        config,
        mn_worklists=state.grouped_worklist_traced_strides_hold
        and state.grouped_worklist_index_reach_proven,
    )
    if reason is not None:
        if fix_invalid:
            config.pop(TCGEN05_EPI_ROUND_SUBTILES_CONFIG_KEY, None)
        else:
            raise InvalidConfig(
                f"{TCGEN05_EPI_ROUND_SUBTILES_CONFIG_KEY}="
                f"{config.get(TCGEN05_EPI_ROUND_SUBTILES_CONFIG_KEY)!r}: {reason}"
            )
    elif config.get(TCGEN05_EPI_ROUND_SUBTILES_CONFIG_KEY) == 1:
        config.pop(TCGEN05_EPI_ROUND_SUBTILES_CONFIG_KEY, None)
    reason = epi_warp_groups_refusal(state, config)
    if reason is not None:
        if fix_invalid:
            config[TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY] = 1
        else:
            raise InvalidConfig(
                f"{TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY}="
                f"{config.get(TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY)!r}: {reason}"
            )
    reason = worklist_program_subtiles_refusal(state, config)
    if reason is not None:
        if fix_invalid:
            config.pop(TCGEN05_WORKLIST_PROGRAM_SUBTILES_CONFIG_KEY, None)
        else:
            raise InvalidConfig(
                f"{TCGEN05_WORKLIST_PROGRAM_SUBTILES_CONFIG_KEY}="
                f"{config.get(TCGEN05_WORKLIST_PROGRAM_SUBTILES_CONFIG_KEY)!r}: "
                f"{reason}"
            )
    groups = epi_warp_groups_knob(config)
    single_group_one_c_stage = (
        not state.epilogue_fanout_plans
        and config.get(TCGEN05_WARP_SPEC_STORE_WARPS_KEY, 0) == 0
        and config.get(TCGEN05_C_STORE_MODE_CONFIG_KEY, "normal") == "normal"
        and config.get(TCGEN05_EPI_ROUND_SUBTILES_CONFIG_KEY, 1) in (1, None)
        and config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) is None
    )
    if (
        config.get("tcgen05_c_stages", 2) == 1
        and groups == 1
        and not single_group_one_c_stage
    ):
        if fix_invalid:
            config["tcgen05_c_stages"] = 2
        else:
            raise InvalidConfig(
                "tcgen05_c_stages=1 needs two or more epilogue warp groups "
                f"({TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY} >= 2): each group owns "
                "one stage of the C ring"
            )
    if config.get(
        TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY
    ) is True and not aux_fragment_hoist_admissible(state, config):
        if fix_invalid:
            config[TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY] = False
        else:
            raise InvalidConfig(
                f"{TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY}=True holds more than "
                f"{TCGEN05_AUX_FRAGMENT_HOIST_MAX_BYTES_PER_THREAD} bytes of "
                "auxiliary tile per epilogue thread at this group count"
            )
    reason = aux_prefetch_refusal(state, config)
    if reason is not None:
        if not fix_invalid:
            raise InvalidConfig(
                f"{TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY}="
                f"{config.get(TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY)!r}: "
                f"{reason}"
            )
        # A ring the budget alone refuses keeps its deepest fitting depth;
        # one the schedule refuses collapses to the per-subtile read.
        probe = dict(config)
        probe[TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY] = 1
        limit = smem.aux_prefetch_depth_limit(state, config)
        config[TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY] = (
            limit
            if limit is not None
            and (limit == 0 or aux_prefetch_refusal(state, probe) is None)
            else 0
        )
    # Last: the loop form reads the final groups, ring and rounds.
    reason = epi_subtile_loop_refusal(config)
    if reason is not None:
        if not fix_invalid:
            raise InvalidConfig(
                f"{TCGEN05_EPI_SUBTILE_LOOP_CONFIG_KEY}="
                f"{config.get(TCGEN05_EPI_SUBTILE_LOOP_CONFIG_KEY)!r}: {reason}"
            )
        # (the other named form, which a search draws beside ``rolled``:
        # the loops without a rolled form render alike under it and ``auto``)
        config[TCGEN05_EPI_SUBTILE_LOOP_CONFIG_KEY] = TCGEN05_EPI_SUBTILE_LOOP_UNROLLED


def _fix_c_ring_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """Shallow the rings of a sample with several C rings (outputs or
    epilogue warp groups) to the whole static arena."""
    _normalize_c_rings(state, config, fix_invalid=True)


def _normalize_c_rings(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """Judge the rings of a config with several C rings against the whole
    static arena.

    The single-output gates above calibrate AB + one C ring; a kernel
    with several output stores allocates one C ring per output when fanout is
    off (``Tcgen05RowvecAuxFacts.output_count``) or one shared C ring when
    ``tcgen05_epilogue_fanout='shared'``, and each epilogue warp group keeps
    its own ``c_stages`` stages, so a config they admit can still
    overflow (128x128x64 fp16 with two unshared outputs: ab=6 + c=4 is
    192 KiB + 64 KiB; 128x128x128 ab=3 + c=4 is 192 KiB + 64 KiB too; the
    one-CTA 128x256x64 tile at ab=4 beside two groups' (128, 64) rings is
    262 KB of 232) and die in the NVVM backend. Judge the final rings with
    ``default_layout_smem_fits`` (which charges every ring): a sample
    (``fix_invalid``) takes the deepest AB ring that fits, at the sampled
    C depth first and at the shallow C ring otherwise; an explicit config
    is refused with the overflow. Without a recorded SMEM budget nothing
    is proved and the config is left alone.
    """
    rowvec_facts = state.rowvec_aux_facts
    groups = epi_warp_groups_knob(config)
    if (
        not state.search_enabled
        or state.ab_stages_three_search_constraints is None
        or rowvec_facts is None
        or (rowvec_facts.output_count < 2 and groups < 2)
    ):
        return
    if (
        config.get(
            TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY,
            Tcgen05LayoutStrategy.DEFAULT.value,
        )
        != Tcgen05LayoutStrategy.DEFAULT.value
        or config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
        # The aligned-N plan prices a single output's (or shared fanout's
        # multi-output C rings) groups and subtile at the physical width
        # (``dense_aligned_n``); the public carrier tile would overcharge it.
        or (
            config.get(TILE_N_KEY)
            and (
                rowvec_facts.output_count < 2
                or config.get(FANOUT_CONFIG_KEY) == "shared"
            )
        )
    ):
        return
    config_view = facts._matmul_config_view(state, config)
    if config_view is None:
        return
    block_sizes, m_index, n_index, k_index = config_view
    bm = block_sizes[m_index]
    bn = block_sizes[n_index]
    bk = block_sizes[k_index]
    cluster_m = config.get("tcgen05_cluster_m", 1)
    ab_stages = config.get("tcgen05_ab_stages", 2)
    c_stages = config.get("tcgen05_c_stages", 2)
    if not all(
        isinstance(value, int) and value > 0
        for value in (bm, bn, bk, cluster_m, ab_stages, c_stages)
    ) or cluster_m not in (1, 2):
        return

    def fits(ab: int, c: int) -> bool:
        return smem._config_arena_fits(
            state,
            config,
            bm=cast("int", bm),
            bn=cast("int", bn),
            bk=cast("int", bk),
            cluster_m=cast("int", cluster_m),
            ab_stages=ab,
            c_stages=c,
            epi_subtile_n=epi_subtile_n_knob(config),
        )

    if fits(cast("int", ab_stages), cast("int", c_stages)):
        return
    if not fix_invalid:
        shared_fanout = config.get(FANOUT_CONFIG_KEY) == "shared"
        ring_outputs = 1 if shared_fanout else rowvec_facts.output_count
        ring_desc = (
            f"shared C ring across {groups} epilogue warp group(s)"
            if shared_fanout
            else f"one per output store and epilogue warp group: "
            f"{rowvec_facts.output_count} x {groups}"
        )
        raise InvalidConfig(
            f"tcgen05_ab_stages={ab_stages} with tcgen05_c_stages={c_stages} "
            f"overflows the per-CTA SMEM budget at a {bm}x{bn}x{bk} tile beside "
            f"{ring_outputs * groups} C rings ({ring_desc})"
        )
    for c in dict.fromkeys((cast("int", c_stages), 2)):
        for ab in range(cast("int", ab_stages), 0, -1):
            if fits(ab, c):
                config["tcgen05_ab_stages"] = ab
                config["tcgen05_c_stages"] = c
                return
    # The epilogue warp groups' rings (``G x c_stages`` stages per output)
    # fit at no AB depth: one stage per group, then one group.
    if epi_warp_groups_knob(config) > 1:
        for groups, c in ((epi_warp_groups_knob(config), 1), (1, 2)):
            config[TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY] = groups
            for ab in range(cast("int", ab_stages), 0, -1):
                if fits(ab, c):
                    config["tcgen05_ab_stages"] = ab
                    config["tcgen05_c_stages"] = c
                    return


def _fix_rowvec_stage_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """Demote a sampled ``pre_acc_wait`` whose row stages overflow SMEM.

    ``tcgen05_aux_load_placement`` is a search fragment on every
    row-vector kernel, so a sample reaches codegen with the placement on
    whatever rings it carries: the seed builders apply
    ``rowvec_aux_stage_fits`` but the projection did not, and the fp16
    2048x4096x2048 GEMM with a 32-bit row died in NVVM on the 256x256
    deep rings (bk=64 ab=6 and bk=128 ab=3, cluster_n 1 and 2: 4 dead
    configs of 326 projected) once the 4 KiB warp-private stage joined
    them. Judge the final rings (after the c-stages gate) at the depth
    the AB envelope leaves, with the measured arena model: the 2 KiB
    stage of a 128-wide tile fits next to a 192 KiB ring and a 32 KiB
    c=4 ring (256x128x64 ab=8, 256x128x128 ab=4, one-CTA 128x128x{32,
    64, 128} at ab 12/6/3: 231 596-231 716 B of 232 448), the 4 KiB
    stage of a 256-wide tile does not. A row that takes no stage keeps
    the placement, the C-input strategy renders no stage
    (``_store_lowering_stages_rows``) and non-DEFAULT layouts keep their
    own admission.
    """
    if not state.search_enabled:
        return
    rowvec_facts = state.rowvec_aux_facts
    if (
        rowvec_facts is None
        or not rowvec_facts.rows
        or not smem._store_lowering_stages_rows(config)
        or config.get(
            TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY,
            Tcgen05LayoutStrategy.DEFAULT.value,
        )
        != Tcgen05LayoutStrategy.DEFAULT.value
    ):
        return
    config_view = facts._matmul_config_view(state, config)
    if config_view is None:
        return
    block_sizes, m_index, n_index, k_index = config_view
    bm = block_sizes[m_index]
    bn = block_sizes[n_index]
    bk = block_sizes[k_index]
    if not (isinstance(bm, int) and isinstance(bn, int) and isinstance(bk, int)):
        return
    epi_warps = epi_warps_knob(config)
    if (
        tcgen05_rowvec_stage_smem_bytes(
            rows=rowvec_facts.rows, bn=bn, epi_warps=epi_warps
        )
        == 0
    ):
        return
    cluster_m = config.get("tcgen05_cluster_m", 1)
    c_stages = config.get("tcgen05_c_stages", 2)
    if not (isinstance(cluster_m, int) and isinstance(c_stages, int)):
        return
    if not smem.rowvec_aux_stage_fits(
        state,
        bm=bm,
        bn=bn,
        bk=bk,
        cluster_m=cluster_m,
        ab_stages=_projected_ab_stages(
            state, config, bm=bm, bn=bn, bk=bk, cluster_m=cluster_m
        ),
        c_stages=c_stages,
        epi_warps=epi_warps,
        acc_stages=acc_stages_knob(config),
        epilogue_layout=epilogue_layout_knob(config),
    ):
        config[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = (
            TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT
        )


def _prologue_split_k_cluster_splits(
    state: CuteTcgen05Config, config: Mapping[str, object]
) -> int:
    """Cluster split-K factor to deduct from ``max_ab_stages_that_fit`` for
    prologue configs (plain non-prologue cluster split-K prices its DSMEM
    exchange separately in ``_one_cta_pipeline_stage_limit``)."""
    splits = config.get(TCGEN05_SPLIT_K_CONFIG_KEY, 1)
    if (
        state.prologue_active
        and config.get(TCGEN05_SPLIT_K_CLUSTER_CONFIG_KEY) is True
        and isinstance(splits, int)
        and not isinstance(splits, bool)
    ):
        return splits
    return 1


def _projected_ab_stages(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    bm: int,
    bn: int,
    bk: int,
    cluster_m: int,
) -> int:
    """The AB depth the search's final envelope leaves on ``config``.

    ``_validate_direct_entry_ab_stage_envelope`` runs after every family
    fixup and clamps a sampled depth above 3 on a DEFAULT-layout tile to
    the deepest fit (``smem.config_ab_stage_fit``: the AB-only fit, or the
    ring the modelled arena holds beside a plain kernel's C ring), so the
    ring gates that run before it judge a sampled ab=12 at the depth
    codegen will see instead of demoting a knob the clamp was about to
    rescue.
    """
    ab_stages = config.get("tcgen05_ab_stages", 2)
    if not isinstance(ab_stages, int) or ab_stages <= 0:
        return 2
    if ab_stages <= 3:
        return ab_stages
    cluster_n = cast("int", config.get("tcgen05_cluster_n", 1))
    fit_max = smem.config_ab_stage_fit(
        state,
        config,
        bm=bm,
        bn=bn,
        bk=bk,
        cluster_m=cluster_m,
        cluster_n=cluster_n,
        a_source_tmem=(
            config.get(TCGEN05_A_SOURCE_CONFIG_KEY) == TCGEN05_A_SOURCE_TMEM
        ),
        split_k_cluster_splits=_prologue_split_k_cluster_splits(state, config),
    )
    return min(ab_stages, fit_max) if fit_max > 0 else 3


def _fix_ab_stages_three_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    if state.ab_stages_three_search_constraints is None:
        return
    if not state.search_enabled:
        return
    if config.get("tcgen05_ab_stages") != 3:
        return
    config_view = facts._matmul_config_view(state, config)
    if config_view is None:
        config["tcgen05_ab_stages"] = 2
        return
    block_sizes, m_index, n_index, k_index = config_view
    cluster_m = cast("int", config.get("tcgen05_cluster_m", 1))
    if not smem.ab_stages_three_fits(
        state,
        bm=cast("int", block_sizes[m_index]),
        bn=cast("int", block_sizes[n_index]),
        bk=cast("int", block_sizes[k_index]),
        cluster_m=cluster_m,
    ):
        config["tcgen05_ab_stages"] = 2


def _fix_ab_stages_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    # Budget-aware ab=3 admission for the lifted ``for_search`` cap (see
    # ``optional_fragments`` and cute_plan.md §4.5 for the empirical narrative).
    # Mirror ``_fix_c_stages_search_config`` (fail-CLOSED, cast-based): on the
    # canonical 256x256 DEFAULT-layout role-local path, demote a directly-sampled
    # ab=3 to 2 when it does not fit the per-CTA SMEM budget. The invariant — the
    # new dimension over the bare-AB ``_fix_ab_stages_three_search_config`` gate —
    # is REAL source-C presence, keyed on the PRECISE
    # ``exact_shape_aux_kernel_detected`` (rank-2 exact-shape residual_add), NOT
    # the broad ``aux_kernel_detected`` (also True for a rowvec broadcast bias
    # that has no source-C ring): a real source-C materializes the larger
    # (128, 64) C ring, so AB(ab=3) + C overflows the cap even at c=2 and MUST
    # demote, while the plain / rowvec-bias family (no source-C ring) keeps the
    # bare-AB calibration so its ab=3 winner stays searchable. The exact-shape
    # residual cluster_m=2 full-tile candidates that ask for the producer
    # warp's ring are completed into its regime first
    # (``_fix_aux_tma_full_tile_search_config``); this gate's source-C
    # branch judges every other exact-shape residual ab=3 (register reads,
    # the epilogue-issued ring, cluster_m=1). The EXPLICIT_EPI_TILE
    # direct-entry (TVM-FFI) seeds use a separate (128, 32) tile + own admission
    # and are out of the DEFAULT-layout scope, so their seeded ab=3/ab=6 is
    # untouched.
    if not state.search_enabled:
        return
    if config.get("tcgen05_ab_stages") != 3:
        return
    if not facts._is_default_layout_full_tile_config(state, config):
        return
    config_view = facts._matmul_config_view(state, config)
    if config_view is None:
        config["tcgen05_ab_stages"] = 2
        return
    block_sizes, m_index, n_index, k_index = config_view
    cluster_m = cast("int", config.get("tcgen05_cluster_m", 1))
    if state.exact_shape_aux_kernel_detected:
        # Real source-C present: require AB(ab=3) + the (128, 64) C ring to fit
        # together. ``c_stages_fits`` fails CLOSED when no SMEM budget is
        # recorded (non-B200 / CPU host), so the over-budget and no-budget
        # arms are both covered by a single ``not c_stages_fits`` check.
        c_stages = cast("int", config.get("tcgen05_c_stages", 2))
        fits = smem.c_stages_fits(
            state,
            bm=cast("int", block_sizes[m_index]),
            bn=cast("int", block_sizes[n_index]),
            bk=cast("int", block_sizes[k_index]),
            cluster_m=cluster_m,
            ab_stages=3,
            c_stages=c_stages,
            has_source_c=True,
        )
    else:
        # Plain / rowvec-bias store (no source-C ring): the bare-AB gate is the
        # calibrated admission — the small no-source-C epilogue D ring rides the
        # non-AB reservation. ``ab_stages_three_fits`` returns False with no
        # budget recorded, so this also fails CLOSED.
        fits = smem.ab_stages_three_fits(
            state,
            bm=cast("int", block_sizes[m_index]),
            bn=cast("int", block_sizes[n_index]),
            bk=cast("int", block_sizes[k_index]),
            cluster_m=cluster_m,
        )
    if not fits:
        config["tcgen05_ab_stages"] = 2


def _fix_with_scheduler_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    if not (
        state.search_enabled
        and (
            state.aux_kernel_detected
            or surface._plain_clc_persistence_search_enabled(state)
        )
    ):
        return
    strategy = config.get(TCGEN05_STRATEGY_CONFIG_KEY)
    scheduler_warps = config.get(TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY)
    c_input_warps = config.get(TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY)
    ab_stages = config.get("tcgen05_ab_stages")
    if strategy == Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value:
        if scheduler_warps != 0:
            config[TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY] = 0
        if c_input_warps != 0:
            config[TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY] = 0
    elif strategy == Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value:
        if scheduler_warps != 1:
            config[TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY] = 1
    # A productive C-input warp stages the exact-shape aux ring next to
    # the AB ring; codegen rejects rings that overflow beside it
    # (``aux_producer_ring_fits``, ``cute_mma``), so deeper samples keep
    # the AB ring depth: they take a two-stage aux ring where that fits,
    # else drop the producer warp.
    if (
        type(ab_stages) is int
        and config.get(TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY) == 1
        and not _aux_producer_config_fits(state, config, ab_stages)
    ):
        fitted = _take_two_stage_aux_ring(state, config, ab_stages)
        if not fitted:
            config[TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY] = 0


def _take_two_stage_aux_ring(
    state: CuteTcgen05Config, config: dict[str, object], ab_stages: int
) -> bool:
    """Whether a two-stage aux ring lets ``config``'s producer warp fit
    (and sets it): the edge family's narrow CLC seed searches two and three
    aux stages, and only two fit beside its 256-deep AB ring."""
    aux_stages = config.get(TCGEN05_AUX_STAGES_CONFIG_KEY)
    if type(aux_stages) is not int or aux_stages <= 2:
        return False
    shallower = {**config, TCGEN05_AUX_STAGES_CONFIG_KEY: 2}
    if not _aux_producer_config_fits(state, shallower, ab_stages):
        return False
    config[TCGEN05_AUX_STAGES_CONFIG_KEY] = 2
    return True


def aux_producer_ring_smem(
    state: CuteTcgen05Config,
    config: Mapping[str, object],
    *,
    bm: int,
    bn: int,
    bk: int,
    cluster_m: int,
    ab_stages: int,
    c_stages: int,
) -> tuple[int, int] | None:
    """``(arena bytes, capacity)`` per CTA of ``ab_stages`` AB and
    ``c_stages`` C stages beside an aux producer warp's SMEM rings (the
    C-input warp's, or the merged store warp's ``tma`` ring), or ``None``
    without the budget or the store facts that price the rings.

    The arena model prices one ``tcgen05_aux_stages``-deep ring of the
    with-source epilogue subtile per operand the ring carries
    (``default_layout_smem_bytes`` under a staged mode, plus the small
    allocations' allowance): two 128-deep stages of the BF16 256x256 pair
    beside one BF16 residual's ring and four C stages fit, three
    overshoot the 232 KB B200 cap (263 KB measured), and so do two stages
    beside two residuals' rings and four C stages, while four 64-deep or
    eight 32-deep stages fit beside one ring. ``cluster_m`` is the MMA's:
    2 for the CtaGroup.TWO pair. A direct store
    (``tcgen05_c_store_mode="direct"``) allocates no C ring and is priced
    without one (BF16 256x256x128 at two AB stages fits beside three
    residuals' rings only without it)."""
    if not _aux_producer_rings_modeled(state):
        return None
    modeled = {
        **config,
        TCGEN05_AUX_LOAD_MODE_CONFIG_KEY: TCGEN05_AUX_LOAD_MODE_TMA,
    }
    if config.get(TCGEN05_C_STORE_MODE_CONFIG_KEY) == TCGEN05_C_STORE_MODE_DIRECT:
        c_stages = 0
    arena_bytes = smem.default_layout_smem_bytes(
        state,
        bm=bm,
        bn=bn,
        bk=bk,
        cluster_m=cluster_m,
        ab_stages=ab_stages,
        c_stages=c_stages,
        stage_rows=smem._store_lowering_stages_rows(modeled),
        epi_warps=epi_warps_knob(modeled),
        acc_stages=acc_stages_knob(modeled),
        aux_load_mode=TCGEN05_AUX_LOAD_MODE_TMA,
        aux_stages=aux_stages_knob(modeled),
        # (a configured subtile narrows the producer's rings and the C
        # ring alike: ``producer_ring_epi_subtile_n``)
        epi_subtile_n=epi_subtile_n_knob(modeled),
        epi_warp_groups=epi_warp_groups_knob(modeled),
        epilogue_layout=epilogue_layout_knob(modeled),
    )
    if arena_bytes is None:
        return None
    return (
        arena_bytes + TCGEN05_SMEM_SMALL_ALLOCATION_ALLOWANCE_BYTES,
        smem._arena_capacity_bytes(state),
    )


def aux_producer_ring_fits(
    state: CuteTcgen05Config,
    config: Mapping[str, object],
    *,
    bm: int,
    bn: int,
    bk: int,
    cluster_m: int,
    ab_stages: int,
    c_stages: int,
) -> bool:
    """Whether the rings ``aux_producer_ring_smem`` prices fit the
    capacity; where it prices none, the producer's measured depth: two
    AB stages."""
    priced = aux_producer_ring_smem(
        state,
        config,
        bm=bm,
        bn=bn,
        bk=bk,
        cluster_m=cluster_m,
        ab_stages=ab_stages,
        c_stages=c_stages,
    )
    if priced is None:
        return ab_stages <= TCGEN05_AUX_PRODUCER_UNMODELED_AB_STAGES
    arena_bytes, capacity = priced
    return arena_bytes <= capacity


def _aux_producer_config_fits(
    state: CuteTcgen05Config, config: dict[str, object], ab_stages: int
) -> bool:
    """``aux_producer_ring_fits`` on ``config``'s tile and C ring; two AB
    stages where it has no integer block sizes."""
    view = facts._matmul_config_view(state, config)
    if view is None:
        return ab_stages <= TCGEN05_AUX_PRODUCER_UNMODELED_AB_STAGES
    blocks, m_index, n_index, k_index = view
    bm, bn, bk = blocks[m_index], blocks[n_index], blocks[k_index]
    c_stages = config.get("tcgen05_c_stages", 2)
    if not all(type(value) is int for value in (bm, bn, bk, c_stages)):
        return ab_stages <= TCGEN05_AUX_PRODUCER_UNMODELED_AB_STAGES
    bm, bn, bk = cast("int", bm), cast("int", bn), cast("int", bk)
    two_cta = facts._config_is_two_cta_mma(
        state, config, bm=bm, cluster_m=cast("int", config.get("tcgen05_cluster_m", 1))
    )
    return aux_producer_ring_fits(
        state,
        config,
        bm=bm,
        bn=bn,
        bk=bk,
        cluster_m=2 if two_cta else 1,
        ab_stages=ab_stages,
        c_stages=cast("int", c_stages),
    )


def _is_batched_clc_tma_candidate(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    return (
        surface._batched_aux_tma_search_enabled(state)
        and config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
        == Tcgen05PersistenceModel.CLC_PERSISTENT.value
    )


def _fix_aux_tma_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    if config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY) != TCGEN05_AUX_LOAD_MODE_TMA:
        return
    if not surface._aux_tma_search_enabled(state) or (
        state.matmul_has_leading_passthrough
        and not _is_batched_clc_tma_candidate(state, config)
    ):
        config[TCGEN05_AUX_LOAD_MODE_CONFIG_KEY] = TCGEN05_AUX_LOAD_MODE_SIMT
        _reset_epi_tma_aux_stages(state, config)
        return
    # Aux-TMA is kept when the projected cluster_m=2 candidate matches either
    # the validated edge+K-tail shape or the validated full-tile shape
    # (``_is_validated_cluster_m2_*_search_candidate``), and the strategy is
    # the ROLE_LOCAL_WITH_SCHEDULER + c-input warp combination the aux-TMA
    # producer warp requires.
    if not _is_with_scheduler_c_input_config(config):
        config[TCGEN05_AUX_LOAD_MODE_CONFIG_KEY] = TCGEN05_AUX_LOAD_MODE_SIMT
        _reset_epi_tma_aux_stages(state, config)
        return
    if not (
        _is_validated_cluster_m2_edge_search_candidate(state, config)
        or _is_validated_cluster_m2_full_tile_search_candidate(state, config)
    ):
        config[TCGEN05_AUX_LOAD_MODE_CONFIG_KEY] = TCGEN05_AUX_LOAD_MODE_SIMT
        _reset_epi_tma_aux_stages(state, config)


def _fix_aux_tma_full_tile_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    # Cycle 88 (Workstream B): on the residual full-tile cluster_m=2
    # family (T20/T14/T25/T28 — exact-shape-gated by
    # ``_aux_tma_full_tile_search_enabled``), complete every cluster_m=2
    # candidate that asks for ``aux_load_mode=tma`` into the validated
    # aux-TMA producer regime
    # (role_local_with_scheduler + scheduler/c-input warp + the AB ring
    # the producer's ring leaves). On B200, clean force-config
    # measurements showed aux-TMA ahead of the same-config SIMT
    # control on this family (T20
    # 962.6 vs 844.0 TF = +14%; T25 730.8 vs 324.7 TF = +125%) and
    # of the autotuner's default monolithic-ab=3 SIMT pick (T20 ~915
    # TF); a ``tma`` sample left on its sampled strategy is demoted to
    # register reads (``_fix_aux_tma_search_config``), so without the
    # completion the search measures the producer regime at its seeds only.
    # This is the aux-TMA analogue of the FFI direct-entry search
    # projection (``_fix_target1_tvm_ffi_search_config``). Tightly bounded:
    # cluster_m=1 candidates are left untouched (search still explores
    # them), the edge+K-tail T12 family keeps its own
    # ``_aux_tma_edge_search_enabled`` CLC path, and the gate fires only
    # when ``exact_shape_aux_kernel_detected`` is True (residual subset
    # only — no non-residual target is perturbed).
    if not state.search_enabled:
        return
    if not surface._aux_tma_full_tile_search_enabled(state):
        return
    if config.get("tcgen05_cluster_m") != 2:
        return
    if config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY) != TCGEN05_AUX_LOAD_MODE_TMA:
        # Only a candidate that asks for the producer warp's ring is
        # completed into its regime.  The epilogue-issued ring keeps its
        # sampled depth (the SMEM model, ``_normalize_epi_tma``, judges it),
        # and the register reads keep their schedule: the epilogue subtile
        # and the epilogue warp groups render on it alone, and on GB300 it
        # is the family that wins the heavy epilogues (cold full searches
        # of bias + residual + GELU with every pair projected onto the
        # producer warp against the register reads: fp32 4096^3 190.8 us
        # against 185.9, Quack 185.8; fp16 6144^3 334.9 against 331.5,
        # Quack 329.2).  The seeds carry the producer regime, so the search
        # measures both, and a default that wants it asks for it
        # (``CuteTcgen05DefaultTileHeuristic._pair_m_edge_candidate``).
        return
    if not _is_validated_cluster_m2_full_tile_search_candidate(state, config):
        return
    if _fanout_pair_search_config_supported(state, config):
        # A CTA pair carrying the proved shared fanout is its own regime
        # (role-local monolithic SIMT aux loads, two C stages); the search
        # measures it as sampled, as ``_fix_cluster_m2_search_config`` does.
        return
    config_view = facts._matmul_config_view(state, config)
    if config_view is None:
        return
    block_sizes, m_index, n_index, k_index = config_view
    bm = cast("int", block_sizes[m_index])
    bn = cast("int", block_sizes[n_index])
    bk = cast("int", block_sizes[k_index])
    if bm != TCGEN05_TWO_CTA_BLOCK_M:
        return
    producer = {
        **config,
        TCGEN05_STRATEGY_CONFIG_KEY: Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value,
        TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY: 1,
        TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY: 1,
        TCGEN05_AUX_LOAD_MODE_CONFIG_KEY: TCGEN05_AUX_LOAD_MODE_TMA,
    }
    if (
        producer.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
        == Tcgen05PersistenceModel.NON_PERSISTENT.value
    ):
        producer[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY] = (
            Tcgen05PersistenceModel.STATIC_PERSISTENT.value
        )
    _reset_epi_tma_aux_stages(state, producer)
    # The deepest AB ring beside the producer's aux ring, with the deep
    # C ring where it still fits (cycle 90: the foundation for the
    # store-warp split, where the store warp drains tile N's TMA-D while
    # the epilogue warps run tile N+1's T2R; perf-neutral standalone,
    # T20 c=2 942.2 TF vs c=4 936.1 TF), else two C stages. Shallower
    # k-blocks hold the same bytes in more stages and keep more loads in
    # flight (bf16 1000x4096x4096 + residual: 0.79 of the ATen GEMM at
    # bk=128, ab=2; 0.91 at bk=64, ab=4; 0.93 at bk=32, ab=8). Without
    # the facts that price the aux rings, the producer's measured regime:
    # two AB stages (the cycle-86/88 measurements), the deep C ring where
    # ``c_stages_fits`` admits it.
    if not _aux_producer_rings_modeled(state):
        ab_stages = TCGEN05_AUX_PRODUCER_UNMODELED_AB_STAGES
        c_stages = (
            TCGEN05_RESIDUAL_FULL_TILE_DEEP_C_STAGES
            if smem.c_stages_fits(
                state,
                bm=bm,
                bn=bn,
                bk=bk,
                cluster_m=2,
                ab_stages=ab_stages,
                c_stages=TCGEN05_RESIDUAL_FULL_TILE_DEEP_C_STAGES,
                has_source_c=True,
            )
            else config.get("tcgen05_c_stages", 2)
        )
    else:
        # The deepest AB ring first, then the deep C ring where it costs
        # no AB stage: beside two or more residuals' rings the AB depth
        # decides (B200, bf16 1000x4096x4096 at bk=32, four C stages ->
        # two: one residual ab 8 -> 10, 28.7 us both; two 6 -> 8, 32.2 ->
        # 31.3 us; three 4 -> 6, 48.3 -> 41.3 us; four 2 -> 4, 84.0 ->
        # 55.0 us).
        fit = next(
            (
                (ab_stages, c_stages)
                for ab_stages in range(TCGEN05_SMEM_AWARE_MAX_AB_STAGES, 1, -1)
                for c_stages in (TCGEN05_RESIDUAL_FULL_TILE_DEEP_C_STAGES, 2)
                if aux_producer_ring_fits(
                    state,
                    producer,
                    bm=bm,
                    bn=bn,
                    bk=bk,
                    cluster_m=2,
                    ab_stages=ab_stages,
                    c_stages=c_stages,
                )
            ),
            None,
        )
        if fit is None:
            # Not even two AB stages fit beside the producer's rings (many
            # residuals): the sample keeps its register loads.
            return
        ab_stages, c_stages = fit
    config.update(producer)
    config["tcgen05_ab_stages"] = ab_stages
    config["tcgen05_c_stages"] = c_stages


def _aux_producer_rings_modeled(state: CuteTcgen05Config) -> bool:
    """Whether the arena model prices the aux producer's rings
    (``aux_producer_ring_fits``)."""
    rowvec_facts = state.rowvec_aux_facts
    return (
        state.ab_stages_three_search_constraints is not None
        and rowvec_facts is not None
        and bool(rowvec_facts.producer_ring_aux_itemsizes)
    )


def _is_with_scheduler_c_input_config(config: dict[str, object]) -> bool:
    return (
        config.get(TCGEN05_STRATEGY_CONFIG_KEY)
        == Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
        and config.get(TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY) == 1
        and config.get(TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY) == 1
    )


def _is_clc_aux_tma_request(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    return (
        config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY) == TCGEN05_AUX_LOAD_MODE_TMA
        and config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
        == Tcgen05PersistenceModel.CLC_PERSISTENT.value
        and surface._clc_persistence_search_enabled(state)
    )


# K tiles of the edge family's 256x256 pair whose producer warp stages the
# exact-shape operands through TensorMaps: the family's 128 and its
# half-depth tile, which holds the same bytes in twice the stages.
_AUX_TMA_EDGE_PAIR_BLOCK_KS = (
    TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K,
    TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K,
)


def _aux_tma_edge_pair_request(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    """Whether a sample asks for the edge + K-tail family's aux-TMA producer
    pair: an exact-shape operand a TensorMap may address
    (``_aux_tma_edge_search_enabled``), staged by the C-input warp of the
    scheduler strategy.  Static or CLC persistent; the tile and the rings
    are the caller's to judge."""
    return (
        surface._aux_tma_edge_search_enabled(state)
        and config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY) == TCGEN05_AUX_LOAD_MODE_TMA
        and config.get(TCGEN05_STRATEGY_CONFIG_KEY)
        == Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
    )


def aux_tma_edge_pair_ab_stages(
    state: CuteTcgen05Config, config: dict[str, object]
) -> int | None:
    """The deepest AB ring that fits beside the producer warp's rings on
    ``config``'s tile (``aux_producer_ring_fits``), at least the family's
    two stages; None where not even those fit.

    The ring depth is the family's main lever once the operands are staged
    (GB300, bf16 5000x5000x5000 bias + residual + GELU, 256x256x64 pairs in
    2x2 CLC clusters: three stages 246.7 us, four 216.2, five 214.0; the
    128-deep tile holds two stages, 249.6).
    """
    for ab_stages in range(
        TCGEN05_SMEM_AWARE_MAX_AB_STAGES, TCGEN05_TWO_CTA_EDGE_K_TAIL_AB_STAGES - 1, -1
    ):
        if _aux_producer_config_fits(state, config, ab_stages):
            return ab_stages
    return None


def _is_clc_aux_tma_config(state: CuteTcgen05Config, config: dict[str, object]) -> bool:
    return _is_clc_aux_tma_request(
        state, config
    ) and _is_validated_clc_persistence_search_candidate(state, config)


def _is_clc_aux_tma_narrow_n_request(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    view = facts._matmul_config_view(state, config, writable=True)
    if view is None:
        return False
    block_sizes, m_index, n_index, k_index = view
    if not (
        block_sizes[n_index] == TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_N
        and _is_clc_aux_tma_request(state, config)
    ):
        return False
    projected_config = dict(config)
    projected_block_sizes = list(block_sizes)
    projected_config["block_sizes"] = projected_block_sizes
    projected_config["pid_type"] = TCGEN05_TWO_CTA_SEED_PID_TYPE
    projected_block_sizes[m_index] = TCGEN05_TWO_CTA_BLOCK_M
    projected_block_sizes[k_index] = TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_K
    if (
        state.aux_kernel_detected
        and facts._has_any_matmul_fact_edge_tile(state, projected_config)
        and projected_config.get(TCGEN05_STRATEGY_CONFIG_KEY)
        == Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
    ):
        projected_config[TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY] = 1
        projected_config[TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY] = 1
    return _is_validated_clc_persistence_search_candidate(state, projected_config)


def _validate_direct_entry_ab_stage_envelope(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    if facts._dense_aligned_n_plan(state, config) is not None:
        _normalize_dense_aligned_n(state, config, fix_invalid=fix_invalid)
        return
    ab_stages = config.get("tcgen05_ab_stages")
    one_cta_limit = smem._one_cta_pipeline_stage_limit(state, config)
    if fix_invalid and one_cta_limit == 0 and tcgen05_cluster_split_k_one_cta(config):
        # A one-CTA K-split cluster whose receive buffer leaves no room for
        # one AB stage drops the cluster, as ``_normalize_split_k_cluster``
        # does where the buffer does not fit, and the tile's ring is judged
        # without the buffer. This check can run first
        # (``normalize_pre_pid_type``, and the one-CTA pipeline's early
        # return in ``_fix_search_config_body``): without it, fp8
        # 512x512x16384 sampled on a 128x256x256 tile split over 8 CTAs (a
        # 96 KB AB stage beside a 112 KB receive buffer) raised
        #     InvalidConfig: one-CTA FP8 pipeline and output store ring
        #     exceed per-CTA shared memory (maximum AB stages: 0)
        # from the fix pass, and the search's draw failed.
        _drop_split_k_cluster(state, config)
        one_cta_limit = smem._one_cta_pipeline_stage_limit(state, config)
    if one_cta_limit is not None and type(ab_stages) is int:
        if 0 < ab_stages <= one_cta_limit:
            return
        if fix_invalid and one_cta_limit > 0:
            config["tcgen05_ab_stages"] = one_cta_limit
            return
        raise InvalidConfig(
            "one-CTA FP8 pipeline and output store ring exceed per-CTA "
            f"shared memory (maximum AB stages: {one_cta_limit})"
        )
    if config.get(TCGEN05_CTA_GROUP_CONFIG_KEY) == "two":
        fit_max = smem._paired_pipeline_stage_limit(state, config)
        if fit_max is not None and type(ab_stages) is int:
            if ab_stages <= fit_max:
                return
            if fix_invalid and fit_max > 0:
                config["tcgen05_ab_stages"] = fit_max
                return
            raise InvalidConfig(
                "tcgen05 AB pipeline and output store ring exceed "
                f"per-CTA shared memory (maximum AB stages: {fit_max})"
            )
    if type(ab_stages) is not int or ab_stages <= 3:
        return
    flat_limits = (
        smem._flat_region_ab_stage_limits(state, config)
        if config.get("pid_type") == "flat"
        else None
    )
    if flat_limits is not None:
        # The flat GEMM launches of an ordered chain that keep the
        # kernel's ring share the knob; the shallowest admission among
        # them bounds it.  Where none reads it (every GEMM launch is
        # persistent or carries its own region entry) the knob is dead
        # for the chain's launches and any value is harmless.  A tile
        # that fits no ring at all falls through to the standalone
        # surface's handling below.
        readers = facts._shared_ring_flat_launches(state, config)
        if not readers:
            return
        limit = min(flat_limits[region] for region in readers)
        if limit > 0:
            if ab_stages <= limit:
                return
            if fix_invalid:
                config["tcgen05_ab_stages"] = limit
                return
            raise InvalidConfig(
                "the flat GEMM launches of the ordered hl.barrier() chain "
                f"exceed per-CTA shared memory (maximum AB stages: {limit})"
            )
    if smem._grouped_dynamic_deep_config_matches(config):
        return
    # A sampled neighbour is judged on the tile the search projects it onto
    # (``_fix_grouped_worklist_search_config``, which runs after this pass).
    # The neighbour generators move a block size in every proposal; judged
    # on the moved size, no worklist ring matched, so each neighbour of a
    # deep-ring worklist came back as that worklist on its logical tile with
    # a three-stage ring (and a fused K tile, which only a K64 tile stages,
    # has no ring to judge on a moved K at all).
    judged = (
        _grouped_worklist_search_projection(state, config) if fix_invalid else config
    )
    if smem._grouped_worklist_nm_ab_config_matches(state, judged, ab_stages):
        return
    if config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) == TCGEN05_GROUPED_MODE_WORKLIST_NM:
        # The worklist scheduler's records and mailboxes are not in the
        # plain-GEMM SMEM model below, which admits 16-bit rings up to the
        # budget (source-256/BK64/AB7 fits that model at 8 but exceeds the
        # exact worklist footprint).  A worklist ring the exact footprint
        # rejects clamps to the deepest depth it admits, or is rejected;
        # a config outside the worklist shape (cluster_n=2, other stage
        # counts) is rejected for its shape, not its footprint.
        if fix_invalid:
            config["tcgen05_ab_stages"] = smem.grouped_worklist_nm_repaired_ring(
                state, judged, ab_stages
            )
            return
        mismatch = smem._grouped_worklist_nm_ab_config_mismatch(
            state, config, ab_stages
        )
        assert mismatch is not None
        raise InvalidConfig(f"tcgen05_ab_stages={ab_stages} {mismatch}")
    # After the grouped dynamic/worklist exceptions above, ab>3 is only valid
    # on the TVM-FFI direct-entry path and for its accepted (bk, ab, c) tuples
    # (bk=64 admits (ab=6, c=2) and (ab=6, c=4)). Everything else clamps or
    # rejects to ab=3.
    block_sizes = config.get("block_sizes")
    k_block_index = facts._direct_entry_k_block_index(state)
    bk = (
        block_sizes[k_block_index]
        if isinstance(block_sizes, list)
        and k_block_index is not None
        and k_block_index < len(block_sizes)
        else None
    )
    c_stages = config.get("tcgen05_c_stages")
    if (
        config.get(TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY) is True
        and isinstance(bk, int)
        and not isinstance(bk, bool)
        and type(c_stages) is int
        and tcgen05_direct_entry_stage_tuple_allowed(
            bk=bk, ab_stage_count=ab_stages, c_stage_count=c_stages
        )
    ):
        return
    # Operands whose AB SMEM fits the per-CTA budget can run a deeper AB
    # pipeline than the historical bk=128-tuned cap of 3: fp8 (1-byte)
    # always could, and 16-bit operands fit 4-5 stages at bk=64 (worth
    # ~5-25% on edge shapes where the K-tail already forces bk=64/128).
    # This lets Helion emit the same deeply-pipelined CtaGroup.TWO kernel
    # CUTLASS uses for compute-bound GEMMs. A plain kernel's ring may be
    # deeper than the AB-only fit where its own C ring leaves the room
    # (``smem.config_ab_stage_fit``).
    constraints = state.ab_stages_three_search_constraints
    if constraints is not None:
        config_view = facts._matmul_config_view(state, config)
        cluster_m = cast("int", config.get("tcgen05_cluster_m", 1))
        cluster_n = cast("int", config.get("tcgen05_cluster_n", 1))
        if config_view is not None:
            block_sizes, m_index, n_index, k_index = config_view
            fit_max = smem.config_ab_stage_fit(
                state,
                config,
                bm=cast("int", block_sizes[m_index]),
                bn=cast("int", block_sizes[n_index]),
                bk=cast("int", block_sizes[k_index]),
                cluster_m=cluster_m,
                cluster_n=cluster_n,
                a_source_tmem=(
                    config.get(TCGEN05_A_SOURCE_CONFIG_KEY) == TCGEN05_A_SOURCE_TMEM
                ),
                split_k_cluster_splits=_prologue_split_k_cluster_splits(state, config),
            )
            if fit_max > 0 and ab_stages <= fit_max:
                return
            if fix_invalid and fit_max > 0:
                config["tcgen05_ab_stages"] = fit_max
                return
    if fix_invalid:
        config["tcgen05_ab_stages"] = 3
        return
    raise InvalidConfig(
        "tcgen05_ab_stages > 3 is only supported by the validated "
        "TVM-FFI direct-entry path, the grouped N,M worklist "
        "path within the SMEM budget, or fp8 within the SMEM budget"
    )


def _is_validated_clc_persistence_search_candidate(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    if not surface._clc_persistence_search_enabled(state):
        return False
    if surface._plain_clc_persistence_search_enabled(state):
        # Plain / batched-aux families: scheduler warp only, with c_input_warps=0
        # unless short-K batched producer-warp ``tma`` aux is active. Accept the
        # full-tile candidate shape or the edge family's projected
        # cluster_m=2 shape (bm/bn are forced to the 256x256 tile and bk
        # to a valid edge bk by _fix_cluster_m2_search_config).
        if not (
            _is_validated_cluster_m2_full_tile_search_candidate(
                state, config, allow_cluster_n2=True
            )
            or _is_validated_cluster_m2_edge_search_candidate(state, config)
        ):
            return False
        if config.get("pid_type") != TCGEN05_TWO_CTA_SEED_PID_TYPE:
            return False
        # cluster_n=2 rides the generalized 4-CTA CLC leader broadcast
        # (Quack's dynamic-persistent 2x2 topology); a batched GEMM keeps
        # the 2x1 pair, the CLC schedule its GPU runs measured.
        if config.get("tcgen05_cluster_n", 1) not in (
            (1,) if state.matmul_has_leading_passthrough else (1, 2)
        ):
            return False
        c_in = config.get(TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY, 0)
        allow_batched_tma_c_in = (
            c_in == 1
            and surface._batched_aux_tma_search_enabled(state)
            and config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY)
            == TCGEN05_AUX_LOAD_MODE_TMA
        )
        if (
            config.get(TCGEN05_STRATEGY_CONFIG_KEY)
            != Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
            or config.get(TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY) != 1
            or (c_in != 0 and not allow_batched_tma_c_in)
        ):
            return False
        # Operand prologues use pointer indexing rather than
        # ``tensor_descriptor``.
        if (
            state.config_spec.supports_config_key("indexing")
            and not state.prologue_active
        ):
            indexing = config.get("indexing")
            if (
                not isinstance(indexing, list)
                or indexing != ["tensor_descriptor"] * state.config_spec.indexing.length
            ):
                return False
        return True
    if not _is_validated_cluster_m2_edge_search_candidate(state, config):
        return False
    if config.get("pid_type") != TCGEN05_TWO_CTA_SEED_PID_TYPE:
        return False
    if not _is_with_scheduler_c_input_config(config):
        return False
    view = facts._matmul_config_view(state, config)
    if view is None:
        return False
    block_sizes, m_index, n_index, k_index = view
    if block_sizes[m_index] != TCGEN05_TWO_CTA_BLOCK_M:
        return False
    if block_sizes[n_index] not in (
        TCGEN05_TWO_CTA_BLOCK_N,
        TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_N,
    ):
        return False
    is_narrow_n = block_sizes[n_index] == TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_N
    # The 256x256 pair whose producer warp stages the operands through
    # TensorMaps (``_aux_tma_edge_pair_request``) also runs the 2x2 cluster
    # (A multicast across the two pairs, the CLC leader broadcast of the
    # plain family) and the half-depth K tile.
    staged_pair = not is_narrow_n and (
        config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY) == TCGEN05_AUX_LOAD_MODE_TMA
    )
    if config.get("tcgen05_cluster_n", 1) not in ((1, 2) if staged_pair else (1,)):
        return False
    if is_narrow_n:
        if not facts._has_any_matmul_fact_n_edge_for_block_n(
            state, TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_N
        ):
            return False
        if config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY) != TCGEN05_AUX_LOAD_MODE_TMA:
            return False
        if block_sizes[k_index] not in (
            TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K,
            TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_K,
        ):
            return False
    elif block_sizes[k_index] not in (
        _AUX_TMA_EDGE_PAIR_BLOCK_KS
        if staged_pair
        else (TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K,)
    ):
        return False
    if state.config_spec.supports_config_key("indexing"):
        indexing = config.get("indexing")
        if (
            not isinstance(indexing, list)
            or indexing != ["tensor_descriptor"] * state.config_spec.indexing.length
        ):
            return False
    return True


def _fix_clc_persistence_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    if (
        config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
        != Tcgen05PersistenceModel.CLC_PERSISTENT.value
    ):
        return
    if _is_grouped_runtime_direct_clc_config(config):
        return
    if (
        _is_grouped_mailbox_clc_config(config)
        and state.grouped_device_worklist_supported
    ):
        # Grouped mailbox CLC seeds and search mutations omit sched_stage_count
        # on the flat search surface; without a multi-stage mailbox (2 stages
        # for 1-CTA, TCGEN05_CLC_SEARCH_SCHED_STAGE_COUNT=4 for 2-CTA matching
        # batched CLC below) every cluster stalls synchronously at each tile
        # boundary.
        if (
            TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY not in config
            and config.get("tcgen05_cluster_n", 1) == 1
            and config.get("tcgen05_cluster_m", 1) in (1, 2)
        ):
            candidates = (
                (2,)
                if config.get("tcgen05_cluster_m", 1) == 1
                else (TCGEN05_CLC_SEARCH_SCHED_STAGE_COUNT, 2)
            )
            for cand_sched in candidates:
                probe = dict(config)
                probe[TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY] = cand_sched
                if not smem.grouped_worklist_nm_ring_exceeds_footprint(state, probe):
                    config[TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY] = cand_sched
                    break
        return
    if _is_validated_clc_persistence_search_candidate(state, config):
        if (
            state.matmul_has_leading_passthrough
            and surface._plain_clc_persistence_search_enabled(state)
        ):
            # A batched candidate publishes its tiles through the staged
            # mailbox (``TCGEN05_CLC_SEARCH_SCHED_STAGE_COUNT``): its K loops
            # are a few k-blocks deep, so a single record holds the TMA-load
            # warp to the epilogue's tile. Narrow 16-col FP32 subtiles
            # (16 subtiles/tile) already keep the epilogue long enough that a
            # single scheduler stage avoids mailbox overhead (GB300 32x4096^2
            # x128 fp32 prepass: 340.3 us at 1 stage vs 352.6 us at 4).
            config[TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY] = (
                1
                if config.get(TCGEN05_EPI_SUBTILE_N_CONFIG_KEY) == 16
                else TCGEN05_CLC_SEARCH_SCHED_STAGE_COUNT
            )
        return
    config[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY] = (
        surface.persistence_model_default_from_config(state, config).value
    )


def _config_uses_clc_scheduler(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    """Whether ``config`` runs a scheduler warp that issues CLC queries:
    the explicit CLC persistence model, the grouped runtime-direct CLC
    worklist, or the paired row-union profile (its codegen values set the
    CLC model)."""
    if (
        config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
        == Tcgen05PersistenceModel.CLC_PERSISTENT.value
    ):
        return True
    if _is_grouped_runtime_direct_clc_config(config):
        return True
    return (
        config.get(GROUPED_ROW_UNION_KEY) is True
        and config.get(GROUPED_ROW_UNION_SCHEDULE_KEY) == PAIRED_CLC_SCHEDULE
    )


def _validate_clc_query_pacing_config(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    _validate_enum_config(
        state,
        config,
        TCGEN05_CLC_QUERY_PACING_CONFIG_KEY,
        TCGEN05_CLC_QUERY_PACINGS,
        fix_invalid=fix_invalid,
    )
    if TCGEN05_CLC_QUERY_PACING_CONFIG_KEY not in config:
        return
    # The default pacing is implied: a normalized config never carries it,
    # so configs that differ only in whether a seed, a flattened search
    # point or a coverage witness spelled it out read alike (the same
    # convention as the startup prefill's default).  The non-default
    # pacing stays only where a CLC scheduler reads it; elsewhere it is
    # a contradiction the search repairs and a user config may not make.
    if config[TCGEN05_CLC_QUERY_PACING_CONFIG_KEY] == TCGEN05_CLC_QUERY_PACING_TILE:
        config.pop(TCGEN05_CLC_QUERY_PACING_CONFIG_KEY, None)
    elif not _config_uses_clc_scheduler(state, config):
        if fix_invalid:
            config.pop(TCGEN05_CLC_QUERY_PACING_CONFIG_KEY, None)
        else:
            raise InvalidConfig(
                f"{TCGEN05_CLC_QUERY_PACING_CONFIG_KEY} requires a kernel whose "
                "scheduler warp issues CLC queries ("
                f"{TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY}="
                f"{Tcgen05PersistenceModel.CLC_PERSISTENT.value!r} or the "
                f"{PAIRED_CLC_SCHEDULE!r} row-union profile)"
            )


def _validate_sched_stage_count_config(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    _validate_int_enum_config(
        state,
        config,
        TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY,
        TCGEN05_SCHED_STAGE_COUNTS,
        fix_invalid=fix_invalid,
    )
    tiles = facts._matmul_config_tiles(state, config)
    # The staged mailbox rides the role-local CLC schedule of a 256-row CTA
    # pair on a 2x1 cluster (its leader publishes to both peers) or of one
    # CTA (its scheduler warp publishes locally), batched or not.
    is_staged_mailbox_clc_shape = (
        tiles is not None
        and config.get("pid_type") == TCGEN05_TWO_CTA_SEED_PID_TYPE
        and config.get("tcgen05_cluster_n", 1) == 1
        and (
            config.get("tcgen05_cluster_m", 1) == 1
            or (
                config.get("tcgen05_cluster_m", 1) == 2
                and tiles[0] == TCGEN05_TWO_CTA_BLOCK_M
            )
        )
    )
    # The single-CTA N,M grouped worklist publishes per-stage mailboxes,
    # so its TMA producer can fetch work tiles ahead of the epilogue; its
    # runtime tests cover one and two stages.
    is_grouped_worklist_nm_one_cta = (
        config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) == TCGEN05_GROUPED_MODE_WORKLIST_NM
        and config.get("tcgen05_cluster_m", 1) == 1
        and config.get("tcgen05_cluster_n", 1) == 1
        and config.get(TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY, False) is False
    )
    if (
        _is_grouped_mailbox_clc_config(config)
        and state.grouped_device_worklist_supported
        and config.get("tcgen05_cluster_n", 1) == 1
        and config.get("tcgen05_cluster_m", 1) in (1, 2)
    ):
        is_staged_mailbox_clc_shape = True
    if is_grouped_worklist_nm_one_cta and config.get(
        TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY, 1
    ) not in (1, 2):
        if fix_invalid:
            config.pop(TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY, None)
        else:
            raise InvalidConfig(
                f"{TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY} > 2 is not supported by "
                "the grouped N,M worklist"
            )
    if (
        TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY in config
        and config.get(TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY) != 1
        and not is_grouped_worklist_nm_one_cta
        and (
            config.get(TCGEN05_STRATEGY_CONFIG_KEY)
            != Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
            or config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
            != Tcgen05PersistenceModel.CLC_PERSISTENT.value
            or config.get(TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY, 0) == 0
            or not is_staged_mailbox_clc_shape
        )
    ):
        if fix_invalid:
            config.pop(TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY, None)
        else:
            raise InvalidConfig(
                f"{TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY} > 1 is only supported "
                "with "
                f"{TCGEN05_STRATEGY_CONFIG_KEY}="
                f"{Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value!r}, "
                f"{TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY}="
                f"{Tcgen05PersistenceModel.CLC_PERSISTENT.value!r}, "
                f"{TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY} > 0 and the "
                "omitted shared-loop role-local schedule of one CTA or of a "
                "CtaGroup.TWO pair: pid_type='persistent_interleaved', "
                "tcgen05_cluster_n=1, and tcgen05_cluster_m=1 or "
                "tcgen05_cluster_m=2 with block_m=256"
            )


def _fix_aux_edge_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    if n_edge_cluster_schedule_config_supported(state, config):
        return
    if not (state.search_enabled and state.aux_kernel_detected):
        return
    if state.member_count > 1:
        # ``_normalize_member_group`` chooses the schedule of several products.
        # The one below suits one product. A CTA pair of two products and a
        # bias, FP16 1488 x 1560 x 64, keeps its six AB stages beside
        #     tcgen05_c_stages=2
        # With 4 it allocates 262,540 bytes, more than the 232,448 of GB300.
        return
    if not facts._has_any_matmul_fact_edge_tile(state, config):
        return

    if _is_validated_cluster_m2_edge_search_candidate(state, config):
        _set_aux_edge_cluster_m2_prefix(config)
        return

    _set_aux_edge_monolithic_prefix(
        config, single_k_block=_single_k_block(state, config)
    )
    config["tcgen05_acc_stages"] = 2
    config["tcgen05_c_stages"] = 4
    # The tile order (``l2_groupings``, ``tcgen05_l2_swizzle_size``) is
    # left to the sample (``_fix_edge_swizzle_search_config`` drops the
    # swizzle where it is inert or refused once the walk is final).
    if isinstance(config.get("indexing"), list):
        indexing = cast("list[object]", config["indexing"])
        for i in range(len(indexing)):
            indexing[i] = "pointer"
    block_sizes = config.get("block_sizes")
    if not isinstance(block_sizes, list):
        return
    for fact in state.config_spec.matmul_facts:
        if fact.static_m is not None and fact.m_block_id is not None:
            try:
                m_idx = state.config_spec.block_sizes.block_id_to_index(fact.m_block_id)
            except KeyError:
                m_idx = -1
            if 0 <= m_idx < len(block_sizes):
                bm = block_sizes[m_idx]
                if (
                    isinstance(bm, int)
                    and not isinstance(bm, bool)
                    and bm > 128
                    and fact.static_m % bm != 0
                    and not (
                        state.cp_async_a_provable
                        and cp_async_a_config_ok(state, config)
                    )
                    and not _narrow_n_pair_config(state, config)
                ):
                    block_sizes[m_idx] = 128


def cp_async_a_paired_rows_allowed(state: CuteTcgen05Config) -> bool:
    """Whether the cp.async producer's 256-row tile (two 128-row
    subtiles) can store its output: the output fanout of several stores
    has no paired M subtiles (``memory_ops``), so a kernel with more than
    one output store keeps the 128-row tile."""
    facts = state.rowvec_aux_facts
    return facts is not None and facts.output_count < 2


def cp_async_a_config_ok(
    state: CuteTcgen05Config, config: Mapping[str, object]
) -> bool:
    """Whether ``config`` runs the flat one-CTA kernel whose epilogue warps
    copy A with ``cp.async`` (``cute_mma``'s ``tcgen05_cp_async_a``): one
    CTA per 128-row tile, or per 256-row tile of two 128-row subtiles (in
    the two accumulator stages, beside a single output store), by 16-, 32-
    or 64-deep k-blocks (``TCGEN05_CP_ASYNC_A_BLOCK_KS``, from the A layout's
    shallowest, ``cp_async_a_min_block_k``; past the first one when K ends in
    a tail), no cluster, no split K, the default SW128 A
    stage the copies' views address, and the shared K loop whose epilogue
    warps issue the refills (a persistent kernel's separate TMA-load role
    does not)."""
    view = facts._matmul_config_view(state, dict(config))
    if view is None:
        return False
    blocks, m_index, _n_index, k_index = view
    rows = (TCGEN05_CP_ASYNC_A_TILE_M, 2 * TCGEN05_CP_ASYNC_A_TILE_M)
    bk = blocks[k_index]
    extents = state.matmul_compile_time_static_extents
    k = extents[2] if extents is not None else None
    return (
        config.get("tcgen05_cluster_m", 1) == 1
        and config.get("tcgen05_cluster_n", 1) == 1
        and config.get("pid_type", "flat") == "flat"
        and blocks[m_index]
        in (rows if cp_async_a_paired_rows_allowed(state) else rows[:1])
        # the 256-row tile's subtiles hold both accumulator stages
        and (
            blocks[m_index] == TCGEN05_CP_ASYNC_A_TILE_M
            or config.get("tcgen05_acc_stages") in (None, 2)
        )
        and bk in TCGEN05_CP_ASYNC_A_BLOCK_KS
        and bk >= state.cp_async_a_min_block_k
        and isinstance(k, int)
        and (k % bk == 0 or k > bk)
        and config.get(TCGEN05_SPLIT_K_CONFIG_KEY) in (None, 1)
        and config.get(TCGEN05_LAYOUT_OVERRIDES_SWIZZLE_A_KEY) is None
    )


def validate_cp_async_a_config(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """Keep a kernel whose A only the cp.async producer loads (the
    staging pass left it in place, ``cp_async_a_provable``) inside that
    producer's envelope (``cp_async_a_config_ok``): any other config
    loads both operands with the scalar producers, ~18x slower
    (30522x128x4096 with ``x.T`` as A at [128, 128, 128]: 5.83 ms, 0.32 ms
    on the staged copy). A sample is projected onto the envelope; an
    explicit config outside it is refused."""
    if not state.cp_async_a_provable or cp_async_a_config_ok(state, config):
        return
    if fix_invalid:
        _fix_cp_async_a_search_config(state, config)
        return
    if not state.cp_async_a_unstaged:
        # An A the staging pass would not have padded either (a small
        # operand, staging off) keeps the scalar producers it ran on.
        return
    raise InvalidConfig(
        "the kernel's A operand loads through the epilogue warps' cp.async "
        "producer (no TensorMap addresses it; the host left it unstaged), "
        "which runs the flat one-CTA kernel on 128-row tiles (256-row with "
        "two accumulator stages and one output store) by 16-, 32- or 64-deep "
        "k-blocks, without split K, an A swizzle override or a separate TMA "
        "producer"
    )


def _fix_cp_async_a_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """Project a sample of a kernel whose A only the cp.async producer
    loads onto that producer's envelope (``cp_async_a_config_ok``): any
    other config loads both operands with scalar producers (the staging
    pass left A in place), a kernel ~18x slower."""
    if not state.cp_async_a_provable or cp_async_a_config_ok(state, config):
        return
    view = facts._matmul_config_view(state, config, writable=True)
    if view is None:
        return
    blocks, m_index, _n_index, k_index = view
    bm = blocks[m_index]
    blocks[m_index] = (
        2 * TCGEN05_CP_ASYNC_A_TILE_M
        if isinstance(bm, int)
        and bm >= 2 * TCGEN05_CP_ASYNC_A_TILE_M
        and cp_async_a_paired_rows_allowed(state)
        else TCGEN05_CP_ASYNC_A_TILE_M
    )
    # the deepest k-block the producer copies within the sampled one
    # (shallow k-blocks win on short K loops, ``TCGEN05_CP_ASYNC_A_BLOCK_KS``)
    # that K admits
    bk = blocks[k_index]
    extents = state.matmul_compile_time_static_extents
    k = extents[2] if extents is not None else None
    depths = [
        depth
        for depth in TCGEN05_CP_ASYNC_A_BLOCK_KS
        if depth >= state.cp_async_a_min_block_k
        and isinstance(k, int)
        and (k % depth == 0 or k > depth)
    ]
    if depths and bk not in depths:
        within = [depth for depth in depths if isinstance(bk, int) and depth <= bk]
        blocks[k_index] = max(within) if within else min(depths)
    if blocks[m_index] == 2 * TCGEN05_CP_ASYNC_A_TILE_M:
        config["tcgen05_acc_stages"] = 2
    config["pid_type"] = "flat"
    config["tcgen05_cluster_m"] = 1
    config["tcgen05_cluster_n"] = 1
    config.pop(TCGEN05_SPLIT_K_CONFIG_KEY, None)
    config.pop(TCGEN05_LAYOUT_OVERRIDES_SWIZZLE_A_KEY, None)


def _single_k_block(state: CuteTcgen05Config, config: dict[str, object]) -> bool:
    """Whether ``config`` runs one k-block per flat CTA (its AB ring's
    second stage would stay empty; a persistent CTA's holds the next
    tile's k-block)."""
    if config.get("pid_type", "flat") != "flat":
        return False
    view = facts._matmul_config_view(state, config)
    extents = state.matmul_compile_time_static_extents
    if view is None or extents is None:
        return False
    blocks, _m_index, _n_index, k_index = view
    bk, k = blocks[k_index], extents[2]
    return isinstance(bk, int) and isinstance(k, int) and 0 < k <= bk


def _set_aux_edge_monolithic_prefix(
    config: dict[str, object], *, single_k_block: bool = False
) -> None:
    config[TCGEN05_STRATEGY_CONFIG_KEY] = Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value
    config[TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY] = 0
    config[TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY] = 0
    # One AB stage only where the K loop has one k-block to stage.
    if config.get("tcgen05_ab_stages") == 1 and not single_k_block:
        config["tcgen05_ab_stages"] = 2
    config.pop("epilogue_subtile", None)


def _set_aux_edge_cluster_m2_prefix(config: dict[str, object]) -> None:
    if (
        config.get(TCGEN05_STRATEGY_CONFIG_KEY)
        == Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
    ):
        config[TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY] = 1
        config[TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY] = 1
        config[TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY] = (
            TCGEN05_TWO_CTA_EDGE_K_TAIL_SCHEDULER_L2_SWIZZLE_SIZE
        )
    else:
        _set_aux_edge_monolithic_prefix(config)
        return
    if config.get("tcgen05_ab_stages") == 1:
        config["tcgen05_ab_stages"] = 2
    config.pop("epilogue_subtile", None)


def _is_validated_cluster_m2_edge_search_candidate(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    if config.get("tcgen05_cluster_m") != 2:
        return False
    constraints = state.cluster_m2_search_constraints
    if constraints is None or not constraints.allow_edge_k_tail_family:
        return False
    # The M-paired 512-row 2x2 tile keeps its static projection over a K
    # tail (bf16 4096x2048x50264 RR transposed: CLC 2x2 measured 0.963 of
    # cuBLAS vs static 2x2's 0.996) and without fallback clusters; with a
    # fallback cluster over whole K (e.g. M-edge 1000x28672x4096), CLC adds
    # a dynamic-scheduling candidate alongside static (GB300: 123.52/146.10
    # vs static 123.26/146.36 us).
    config_view = facts._matmul_config_view(state, config)
    if (
        config.get("tcgen05_cluster_n", 1) == 2
        and config_view is not None
        and config_view[0][config_view[1]] == 2 * TCGEN05_TWO_CTA_BLOCK_M
    ):
        bk = config_view[0][config_view[3]]
        extents = state.matmul_compile_time_static_extents
        return (
            config.get(TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY) is True
            and type(bk) is int
            and extents is not None
            and isinstance(extents[2], int)
            and extents[2] % bk == 0
        )
    return True


def _is_validated_cluster_m2_full_tile_search_candidate(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    allow_cluster_n2: bool = False,
) -> bool:
    # Cycle 46: full-tile cluster_m=2 candidate gate for aux-TMA admission.
    # After ``_fix_cluster_m2_search_config`` projects a full-tile sample to
    # the canonical 256x256x bk shape with ``persistent_interleaved`` pid,
    # this returns True so aux-TMA stays during the search-time fixup.
    # bk validity is already enforced by ``_fix_cluster_m2_search_config``;
    # we re-check it here so a stale/unprojected config cannot slip through.
    # The aux-TMA admission is a 2x1 family; the CLC search
    # (``_is_validated_clc_persistence_search_candidate``) also takes the
    # 4-CTA cluster of 256-row pairs (``allow_cluster_n2``), whose CLC seed
    # this gate otherwise projected onto the static schedule.  The M-paired
    # 512-row 2x2 tile keeps its static projection without a fallback cluster
    # (and over a K tail, ``_is_validated_cluster_m2_edge_search_candidate``),
    # while admitting CLC with ``tcgen05_fallback_cluster=True`` over whole K.
    if config.get("tcgen05_cluster_m") != 2:
        return False
    constraints = state.cluster_m2_search_constraints
    if (
        constraints is None
        or constraints.allow_edge_k_tail_family
        or constraints.one_wave_only
    ):
        return False
    if config.get("pid_type") != TCGEN05_TWO_CTA_SEED_PID_TYPE:
        return False
    if config.get("tcgen05_cluster_n", 1) not in ((1, 2) if allow_cluster_n2 else (1,)):
        return False
    config_view = facts._matmul_config_view(state, config)
    if config_view is None:
        return False
    block_sizes, m_index, n_index, k_index = config_view
    if block_sizes[m_index] not in (
        TCGEN05_TWO_CTA_BLOCK_M,
        # M-paired tiles: two 256-row subtiles per work tile.
        2 * TCGEN05_TWO_CTA_BLOCK_M,
    ):
        return False
    if (
        config.get("tcgen05_cluster_n", 1) == 2
        and block_sizes[m_index] != TCGEN05_TWO_CTA_BLOCK_M
        and config.get(TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY) is not True
    ):
        return False
    if block_sizes[n_index] != _two_cta_block_n_cap(state):
        return False
    bk = block_sizes[k_index]
    if not isinstance(bk, int) or isinstance(bk, bool):
        return False
    return cluster_m2_bk_is_valid(bk, constraints)


def _fix_staged_one_cta_m(state: CuteTcgen05Config, config: dict[str, object]) -> None:
    # With b[t, :], N is fixed and the full (M, N, K) view is read-only.
    # M can still be tuned. A one-CTA [512, 64] sample takes a scalar
    # dot_product_0 loop over K instead of the [128, 64] tile's cute.gemm.
    if not state.staged_epilogue or state.cp_async_a_provable:
        return
    specs = facts._matmul_axis_specs(state)
    blocks = config.get("block_sizes")
    if specs is None or not isinstance(blocks, list):
        return
    mi = specs[0][0]
    if mi is None or mi >= len(blocks):
        return
    bm = blocks[mi]
    limit = TCGEN05_ONE_CTA_MAX_BLOCK_M
    if type(bm) is int and bm > limit and _block_index_admits(state, mi, limit):
        blocks[mi] = limit


def _partial_m_needs_flat(state: CuteTcgen05Config, bm: int) -> bool:
    """Whether a persistent single-CTA tile of `bm` rows would leave rows of
    the last M tile, which such a tile cannot clip."""
    extents = state.matmul_compile_time_static_extents
    return (
        extents is not None
        and type(extents[0]) is int
        and extents[0] % bm != 0
        and not state.matmul_has_leading_passthrough
        and state.grouped_worklist_smem_facts is None
        and state.member_count <= 1
    )


def _fix_cluster_m1_persistent_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    if not (
        state.search_enabled
        and config.get("tcgen05_cluster_m", 1) == 1
        and config.get("pid_type") in {"persistent_blocked", "persistent_interleaved"}
        # (the split-K workspace schedule's own CTA pair takes 256-row
        # tiles: ``_fix_cluster_m1_flat_block_m_search_config``)
        and config.get(WORKSPACE_KEY) is not True
    ):
        return
    config_view = facts._matmul_config_view(state, config, writable=True)
    if config_view is None:
        _fix_staged_one_cta_m(state, config)
        # A fixed N (block_size=[None, 128]) leaves the tile read-only.
        # Check M after clamping. At M=144 the last 16 rows would hit
        # "if _helion_tcgen05_persistent_total_tiles > 1: raise ...".
        if state.staged_epilogue and "flat" in state.allowed_pid_types:
            tiles = facts._matmul_config_view(state, config)
            if tiles is not None:
                blocks, mi, _, _ = tiles
                bm = blocks[mi]
                if type(bm) is int and bm > 0 and _partial_m_needs_flat(state, bm):
                    config["pid_type"] = "flat"
        return
    block_sizes, m_index, n_index, k_index = config_view
    if (
        config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) == TCGEN05_GROUPED_MODE_WORKLIST_NM
        and config.get("tcgen05_cluster_n", 1) == 1
        and block_sizes[m_index] == TCGEN05_TWO_CTA_BLOCK_M
        and block_sizes[n_index] == 128
        and block_sizes[k_index] in TCGEN05_GROUPED_WORKLIST_BLOCK_K_CHOICES
        and config.get(TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY)
        in TCGEN05_GROUPED_WORKLIST_ONE_CTA_SOURCE_M_TILE_CHOICES
    ):
        # The logical DSL tile remains 256x128 while the N,M-oriented
        # collective resolves to a physical 128x32/64 CtaGroup.ONE MMA.
        return
    constraints = state.cluster_m2_search_constraints
    if (
        constraints is not None
        and constraints.allow_edge_k_tail_family
        and "flat" in state.allowed_pid_types
        and not facts.one_cta_clips(state)
    ):
        # persistent_interleaved stays in the flat enum so cluster_m=2
        # edge-family samples can encode; cluster_m=1 samples from the
        # same surface must use the validated flat edge fallback.
        config["pid_type"] = "flat"
        return
    bm = block_sizes[m_index]
    if (
        isinstance(bm, int)
        and not isinstance(bm, bool)
        and _block_admits(state, 0, TCGEN05_ONE_CTA_MAX_BLOCK_M)
    ):
        # (a kernel whose M range leaves out 128 rows keeps its sampled M)
        block_sizes[m_index] = bm = min(bm, TCGEN05_ONE_CTA_MAX_BLOCK_M)
    k_tail_n = state.k_tail_persistent_n
    bn = block_sizes[n_index]
    if k_tail_n is not None and type(bn) is int and bn > k_tail_n:
        # A K tail admitted to the persistent schedule over N tiles narrower
        # than the search's widest (``search_plan``'s
        # ``allow_k_tail_persistent_pid_types``) runs whole tiles only: bf16
        # 16384x384x54 sampled at 256 columns leaves a partial last N tile,
        # on which the K tail drops TMA for the shared scalar body, whose
        # host guard refuses the launch:
        #     if _helion_tcgen05_persistent_total_tiles > 1:
        #         raise RuntimeError('Helion CuTe persistent + tcgen05 currently supports ...')
        # Narrowed to 128 columns, the sample runs the TMA K-tail kernel.
        block_sizes[n_index] = k_tail_n
    bn, bk = block_sizes[n_index], block_sizes[k_index]
    if (
        type(bm) is not int
        or type(bn) is not int
        or type(bk) is not int
        or min(bm, bn, bk) <= 0
    ):
        # Seed transfer can reach this projection before validation.
        return
    extents = state.matmul_compile_time_static_extents
    if facts.one_cta_clips(state) and config.get("tcgen05_cluster_n", 1) == 1:
        loaded_by_tma = (
            state.matmul_inputs_tma_provable
            or config.get(TCGEN05_PROLOGUE_PRECOPY_CONFIG_KEY) is True
        )
        k = extents[2] if extents is not None else None
        if loaded_by_tma and not (type(k) is int and k < bk):
            return
        # A persistent CTA cannot run this tile.
        if "flat" in state.allowed_pid_types:
            config["pid_type"] = "flat"
            return
        # A kernel that has to stay persistent takes the deepest K tile that K fills, if
        # its range has one.  Otherwise it is repaired as below, like all others.
        for size in (64, 32, 16) if loaded_by_tma else ():
            if size <= cast("int", k) and _block_admits(state, 2, size):
                block_sizes[k_index] = size
                return
    batched_one_cta_ragged_ok = (
        state.batched_one_cta_ragged_persistent
        and not state.aux_kernel_detected
        and state.matmul_radix_store is None
        and config.get("tcgen05_cluster_n", 1) == 1
        and config.get(TCGEN05_CTA_GROUP_CONFIG_KEY, "auto") != "two"
        and config.get(TCGEN05_STRATEGY_CONFIG_KEY, "role_local_monolithic")
        in ("role_local_monolithic", "role_local_with_scheduler")
        and extents is not None
        and type(extents[0]) is int
        and type(extents[1]) is int
        and type(extents[2]) is int
        and bm == TCGEN05_ONE_CTA_MAX_BLOCK_M
        and bn >= 64
        and extents[1] % bn == 0
        and (extents[2] % bk == 0 or extents[2] > bk)
    )
    if (
        extents is not None
        and type(extents[0]) is int
        and extents[0] > 0
        and type(extents[1]) is int
        and extents[1] > 0
        and type(extents[2]) is int
        and extents[2] > 0
        and not batched_one_cta_ragged_ok
        # The shifted prologue masks its partial K tile and retains TMA
        # on clipped output tiles. Flattening it drops the prologue.
        and not surface._tma_shifted_prologue(state)
        and (
            extents[2] < bk
            or (extents[2] % bk != 0 and (extents[0] % bm != 0 or extents[1] % bn != 0))
            # (one CTA has no persistent program for the K tail of an fp32 product:
            # ``cute_mma``'s ``tcgen05_preserve_tma_for_one_cta_k_tail``)
            or (extents[2] % bk != 0 and state.matmul_input_dtype is torch.float32)
            or _partial_m_needs_flat(state, bm)
            or (
                state.batched_one_cta_ragged_persistent
                and not facts._static_full_tiles(state, bm=bm, bn=bn, bk=bk)
            )
        )
    ):
        # Outside the batched and shifted prologue cases covered by
        # ``tcgen05_one_cta_ragged``, 1-CTA persistent TMA requires whole
        # M tiles and, on unbatched K tails, whole output tiles with K > bk
        # (``tcgen05_preserve_tma_for_one_cta_k_tail``); single-K-tile (K < bk)
        # or unproved ragged samples drop TMA and hit the host guard, so
        # flatten them to the flat edge path.
        if not state.prologue_active or "flat" in state.allowed_pid_types:
            config["pid_type"] = "flat"
        return
    skinny_lt64_swap = (
        state.dense_swap_ab_eligible
        and state.matmul_compile_time_static_extents is not None
        and isinstance(state.matmul_compile_time_static_extents[0], int)
        and state.matmul_compile_time_static_extents[0] < TCGEN05_ONE_CTA_MIN_BLOCK_M
    )
    if (
        (state.output_edge_persistent_admitted or skinny_lt64_swap)
        and not facts._static_full_tiles(state, bm=bm, bn=bn, bk=bk)
        and not smem.one_cta_n_edge_shape(state, bm=bm, bn=bn, bk=bk)
        and not smem.one_cta_small_grid_n_edge_shape(state, bm=bm, bn=bn, bk=bk)
        and not smem.one_cta_odd_row_bulk_shape(state, bm=bm, bn=bn, bk=bk)
        and not _small_n_persistent_zero_fill_sample(state, config, bm=bm, bn=bn)
        and not (state.dense_swap_ab_eligible and config.get(SWAP_AB_KEY) is True)
        # Swapped, silu(x @ g) * (x @ u) runs on persistent CTAs only
        # (_dual_b_config_supported), and its epilogue skips the rows of the last tile
        # that x does not have: 16 of [32, 128, 64] for 48 rows.
        and not (state.dual_b_count > 1 and state.swap_ab)
        and not (
            state.prologue_active
            and state.swap_ab
            and state.matmul_compile_time_static_extents is not None
            and all(type(v) is int for v in state.matmul_compile_time_static_extents)
            and tcgen05_swapped_prologue_padded_n(
                is_swapped_prologue=True,
                is_two_cta=False,
                m=cast("int", state.matmul_compile_time_static_extents[0]),
                n=cast("int", state.matmul_compile_time_static_extents[1]),
                k=cast("int", state.matmul_compile_time_static_extents[2]),
                bm=bm,
                bn=bn,
                bk=bk,
            )
        )
        and not (
            state.prologue_active
            and state.prologue_is_batched
            and state.prologue_side == "A"
            and not state.swap_ab
            and bm == TCGEN05_ONE_CTA_MAX_BLOCK_M
            and bn >= 64
            and state.matmul_compile_time_static_extents is not None
            and all(type(v) is int for v in state.matmul_compile_time_static_extents)
            and cast("int", state.matmul_compile_time_static_extents[0]) % bm == 0
            and cast("int", state.matmul_compile_time_static_extents[1]) > 0
            and cast("int", state.matmul_compile_time_static_extents[1]) % 16 == 0
            and cast("int", state.matmul_compile_time_static_extents[2]) % bk == 0
        )
    ):
        # The output-edge admission's persistent schedules belong to its
        # CtaGroup.TWO pairs; one CTA runs persistent partial tiles only
        # where they are N-edge tiles on the partial-output TMA store,
        # whose epilogue and rings ``fix_search_config`` judges after the
        # later fixups (``_fix_one_cta_n_edge_rings_search_config``), or a
        # small grid's 64-row N-edge tiles on the predicated SIMT store
        # (``smem.one_cta_small_grid_n_edge_shape``: bf16 64x4096 into 8200
        # on 64x64x64 tiles at 12 AB stages, persistent 12.53 us, flat 13.25),
        # or a tile one N tile across rows no TMA store addresses, on the
        # staged bulk store (``smem.one_cta_odd_row_bulk_shape``).
        if "flat" in state.allowed_pid_types:
            config["pid_type"] = "flat"


def _small_n_persistent_zero_fill_sample(
    state: CuteTcgen05Config, config: dict[str, object], *, bm: int, bn: int
) -> bool:
    """Whether a persistent one-CTA sample runs a small N's zero-filled
    8-column tile as measured (``facts.small_n_persistent_zero_fill_tile``):
    64- or 128-row tiles stored from registers. bf16 4096x1x4096 (a decode
    GEMV computed transposed) on 64 CTAs of [64, 8, 128] with eleven AB
    stages and the register-direct store: persistent 8.23 us, flat 9.63
    (GB300, CUDA graphs, burst; cuBLASLt 8.43); 4096x1x14336 21.21 against
    24.16 (21.11). The output-edge admission's flattening below took it too."""
    return (
        facts.small_n_persistent_zero_fill_tile(state)
        and bn == facts._tcgen05_min_block_n(state)
        and bm in (TCGEN05_ONE_CTA_MIN_BLOCK_M, TCGEN05_ONE_CTA_MAX_BLOCK_M)
        and config.get(TCGEN05_C_STORE_MODE_CONFIG_KEY) == TCGEN05_C_STORE_MODE_DIRECT
    )


def _fix_cluster_m1_flat_block_m_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """Keep a flat one-CTA sample's M tile within one CTA's MMA (128 rows).

    Two 128-row M subtiles per CTA (``tcgen05_m_subtile_count``) run only on
    the CtaGroup.TWO pairs or the cp.async-A kernel; a flat one-CTA sample of
    256 rows takes neither, and renders the SIMT fallback with no MMA::

        _launcher(_helion_plain_mm, (72,), a, b, out, block=(16, 16, 1))

    (bf16 1000x2304x2048 sampled ``block_sizes=[256, ...]``, ``pid_type=
    'flat'``, ``tcgen05_cluster_m=1``: 107 of 200 random samples while its
    search covered the flat pipeline only). Projected to 128 rows, the
    sample keeps the flat one-CTA tcgen05 pipeline. A kernel whose M block
    size range leaves out 128 rows (``hl.register_block_size(256, 256)``)
    keeps its sampled M.
    """
    if not (
        state.search_enabled
        and not state.cp_async_a_provable
        and config.get("tcgen05_cluster_m", 1) == 1
        and config.get("pid_type") == "flat"
        and _block_admits(state, 0, TCGEN05_ONE_CTA_MAX_BLOCK_M)
        # The split-K workspace schedule runs its partitions on a CTA pair of
        # its own, whose tile the block sizes name (``split_k_workspace.
        # workspace_tile_max_stages``: 128 or 256 rows); the pid type and
        # cluster are inert there. Projected to 128 rows, a 256x256 seed ran
        # 128x256 partitions: bf16 2048x768x20008 in three partitions, 54.7
        # against 45.7 us per call (GB300, one CUDA graph over cold inputs,
        # both in one process).
        and config.get(WORKSPACE_KEY) is not True
    ):
        return
    view = facts._matmul_config_view(state, config, writable=True)
    if view is None:
        _fix_staged_one_cta_m(state, config)
        return
    block_sizes, m_index, _n_index, _k_index = view
    bm = block_sizes[m_index]
    if type(bm) is int and bm > TCGEN05_ONE_CTA_MAX_BLOCK_M:
        block_sizes[m_index] = TCGEN05_ONE_CTA_MAX_BLOCK_M


def _fix_radix_store_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """Move a sample to a tile that stores through the product's view/permute.

    A head split writes a [512, 768] product as 512-row runs of 64 columns::

        out0[64 * (y % 512) + 32768 * (x // 64) + x % 64] = acc

    Its TMA store takes (128, 32) boxes that must not leave a run. The base
    16-column tile holds none, and a 128-row CTA pair keeps 64 rows on each
    CTA, which no explicit subtile names. The store refused both, the base
    tile also as the tuner's reference::

        InvalidConfig: Autotuning reference config failed while computing baseline

    Such a sample takes the widest one-CTA tile inside its own that stores
    through the layout, else the narrowest one, on k-blocks that divide K.
    """
    if (
        state.matmul_radix_store is None
        or config.get(WARP_MMA_FAMILY_KEY, MATMUL_FAMILY_TCGEN05)
        != MATMUL_FAMILY_TCGEN05
        or facts.radix_store_renders(state, config)
        or (view := facts._matmul_config_view(state, config, writable=True)) is None
    ):
        return
    layout, element_bytes = state.matmul_radix_store
    extents = state.matmul_compile_time_static_extents
    assert extents is not None and type(extents[2]) is int
    blocks, mi, ni, ki = view
    bm, bn, bk = (cast("int", blocks[index]) for index in (mi, ni, ki))
    tiles = layout.one_cta_tiles(element_bytes)
    blocks[mi], blocks[ni] = next(
        ((rows, cols) for rows, cols in tiles if rows <= bm and cols <= bn),
        tiles[-1],
    )
    if extents[2] % bk:
        blocks[ki] = next(size for size in (64, 32, 16) if extents[2] % size == 0)
    config["tcgen05_cluster_m"] = config["tcgen05_cluster_n"] = 1
    config[TCGEN05_CTA_GROUP_CONFIG_KEY] = "auto"
    config[TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY] = Tcgen05LayoutStrategy.DEFAULT.value
    for key in (
        *TCGEN05_LAYOUT_OVERRIDES_KEYS,
        TCGEN05_EPI_SUBTILE_N_CONFIG_KEY,
        TILE_N_KEY,
    ):
        if key in config:
            config[key] = None


def _is_explicit_epi_tile_128x32(config: Mapping[str, object]) -> bool:
    """Whether ``config`` selects the ``(128, 32)`` explicit epilogue subtile."""
    return (
        config.get(TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY)
        == Tcgen05LayoutStrategy.EXPLICIT_EPI_TILE.value
        and config.get(TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_M_KEY) == 128
        and config.get(TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_N_KEY) == 32
        and config.get(TCGEN05_LAYOUT_OVERRIDES_D_STORE_BOX_N_KEY) == 32
    )


def _fix_target1_tvm_ffi_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    # The generalized direct-entry seed projects FFI-requesting search
    # candidates onto the validated CtaGroup.TWO envelope for ANY eligible
    # shape (returns None for ineligible shapes, in which case the
    # promotion surface is stripped back to the DEFAULT layout below, except
    # for validated ``tma_shifted`` (128, 32) explicit epilogue subtile seeds).
    seed = seeds.full_tile_direct_entry_seed_config(
        state, l2_groupings=cast("list[object] | None", config.get("l2_groupings"))
    )
    if not surface._target1_tvm_ffi_promotion_requested(config):
        return
    if (
        config.get(TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY) is not True
        and config.get(TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY) is not True
        and surface.is_grouped_epi32_tile(config)
    ):
        return
    # Preserve validated 2-CTA 256x256x64 ``tma_shifted`` (128, 32) explicit
    # epilogue subtile configs (no FFI/flat-role requested).
    if (
        surface._tma_shifted_prologue(state)
        and config.get(TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY) is not True
        and config.get(TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY) is not True
        and config.get("tcgen05_cluster_m") == 2
        and config.get("tcgen05_cluster_n", 1) == 1
        and _is_explicit_epi_tile_128x32(config)
    ):
        view_ts = facts._matmul_config_view(state, config)
        if view_ts is not None:
            bs_ts, mi_ts, ni_ts, ki_ts = view_ts
            if (
                bs_ts[mi_ts] == TCGEN05_TWO_CTA_BLOCK_M
                and bs_ts[ni_ts] == TCGEN05_TWO_CTA_BLOCK_N
                and bs_ts[ki_ts] == 64
            ):
                return
    if seed is None:
        config[TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY] = False
        config[TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY] = False
        if (
            config.get(TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY)
            == Tcgen05LayoutStrategy.EXPLICIT_EPI_TILE.value
        ):
            config[TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY] = (
                Tcgen05LayoutStrategy.DEFAULT.value
            )
        for key in (
            TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_M_KEY,
            TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_N_KEY,
            TCGEN05_LAYOUT_OVERRIDES_D_STORE_BOX_N_KEY,
        ):
            config[key] = None
        return
    placement = config.get(TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY)
    raster = config.get(TCGEN05_BATCH_RASTER_CONFIG_KEY)
    l2_policies = {
        key: config[key] for key in TCGEN05_L2_POLICY_CONFIG_KEYS if key in config
    }
    launch_choices = {
        key: config[key]
        for key in (TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY,)
        if key in config
    }
    surface._clear_target1_tvm_ffi_promotion_surface(config)
    config.update(seed.config)
    # The direct entry issues its operand copies as every pipeline does: a
    # sample keeps the L2 policies it drew for them.
    config.update(l2_policies)
    # It launches the static-persistent grid as every role-local kernel
    # does: a sample keeps its grid's rounds
    # (``_fix_persistent_grid_rounds_search_config`` judges them on the
    # projected tile).
    config.update(launch_choices)
    if (
        placement == TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
        and direct_entry_row_stage_fits(state)
    ):
        # The staged promoted bias row rides the direct entry's own rings
        # (``CuteTcgen05DefaultTileHeuristic._direct_entry_staged_row``).
        config[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = placement
    if raster is not None and state.matmul_has_leading_passthrough:
        # A batched direct entry keeps its walk order (the defaults walk
        # batches slowest, ``_batch_slowest``), ungrouped there.
        config[TCGEN05_BATCH_RASTER_CONFIG_KEY] = raster
        if raster == TCGEN05_BATCH_RASTER_SLOWEST:
            surface.ungroup_batch_slowest_walk(state, config)


def promoted_row_epilogue(state: CuteTcgen05Config) -> bool:
    """Whether every row-vector operand is a promoted 16-bit row (staged
    as an FP32 row by the store lowering) beside a row-major output: the
    epilogues whose rows the defaults stage (``pre_acc_wait``)."""
    facts = state.pipeline_smem_facts
    return (
        facts is not None
        and bool(facts.rows)
        and all(row.promoted for row in facts.rows)
        and not facts.output_column_major
    )


def direct_entry_row_stage_fits(state: CuteTcgen05Config) -> bool:
    """Whether the direct-entry pair stages its promoted rows.

    ``pre_acc_wait`` stages a promoted row once per tile; the defaults
    stage only promoted rows (``promoted_row_epilogue``, the measured
    case), judged here at the seed's own rings and (128, 32) subtile.
    """
    pipeline = seeds.full_tile_direct_entry_seed_pipeline(state)
    if pipeline is None or not promoted_row_epilogue(state):
        return False
    bk, ab_stages, c_stages = pipeline
    return bool(
        smem.default_layout_smem_fits(
            state,
            bm=TCGEN05_TWO_CTA_BLOCK_M,
            bn=TCGEN05_TWO_CTA_BLOCK_N,
            bk=bk,
            cluster_m=2,
            ab_stages=ab_stages,
            c_stages=c_stages,
            stage_rows=True,
            epi_subtile_n=32,
        )
    )


def epi_tma_refusal(
    state: CuteTcgen05Config, config: dict[str, object], *, region: int | None = None
) -> str | None:
    """Why ``config`` cannot take the epilogue-issued aux ring, or ``None``.

    Mirrors the codegen gate in ``cute_mma`` (which fails closed on the
    same facts) so a sample is repaired and an explicit config refused
    before a compile: an exact-shape auxiliary operand, static full tiles
    of the config's blocks (an aligned-N width's clipped last N tile over
    whole carrier tiles included), the default-layout normal TMA-store
    epilogue, no producer warp, the CtaGroup.TWO pair for a clustered
    config (not its ``bm=128`` tile) and the plain K loop. Column-major
    outputs require a matching residual on the paired aligned-N tile.
    On a materialized chain the ring renders on every GEMM launch with an
    operand it carries (``chain_launches``), each judged as
    ``region_launch_config`` projects it; its AB ring is priced beside
    the aux rings by the region budgets.
    """
    if state.member_count > 1:
        return "requires a single-member matmul"
    if not state.exact_shape_aux_kernel_detected:
        return "requires an exact-shape auxiliary operand in the epilogue chain"
    dense = state.dense_gemm_facts
    column_major = facts.column_major_epi_tma(state)
    if not (state.exact_aux_tma_provable or column_major):
        if (
            state.column_major_aux_dtype is not None
            and dense is not None
            and dense.output_column_major
            and not dense.single_residual
        ):
            return "requires the column-major residual to be the only epilogue step"
        return TCGEN05_AUX_TMA_ILLEGAL_TENSOR_REASON
    if region is None and state.materialized_matmul_block_ids:
        # The ring renders on the launches with an operand it carries; a
        # mask-only launch takes the register reads
        # (``region_launch_config``).
        return facts._chain_launch_refusal(
            state,
            config,
            lambda launch, launch_region: epi_tma_refusal(
                state, launch, region=launch_region
            ),
            aux_only=True,
            ring_only=True,
        )
    # A chain's launch reaches here only with an operand the ring carries
    # (``chain_launches(ring_only=True)`` above).
    if region is None and facts.exact_aux_mask_only(state):
        # Every exact-shape operand was excluded from ``stages_through_epi_tma_ring``
        # (for example an unaligned-stride rank-2 boolean mask): codegen finds nothing to stage.
        return (
            "requires an exact-shape operand the epi_tma ring carries "
            "(an unaligned boolean mask stays on the direct read)"
        )
    view = facts._matmul_config_view(state, config, region=region)
    if view is None:
        return "requires the tcgen05 matmul block view"
    blocks, mi, ni, ki = view
    bm, bn, bk = blocks[mi], blocks[ni], blocks[ki]
    if not all(type(value) is int and value > 0 for value in (bm, bn, bk)):
        return "requires integer tcgen05 block sizes"
    bm, bn, bk = cast("int", bm), cast("int", bn), cast("int", bk)
    stored_bn = _stored_block_n(config, bn)
    clipped = not facts._static_full_tiles(
        state, bm=bm, bn=stored_bn, bk=bk, region=region
    )
    if clipped:
        # An aligned-N width over whole carrier tiles clips only the last N
        # tile (4096 = 18 x 224 + 64): every tile takes the clipping TMA
        # store (``cute_mma``'s ``tcgen05_partial_output_tma_store``) and
        # the ring's bulk loads zero-fill the columns past N. A carrier that
        # does not divide the problem leaves edge tiles of the program's own
        # (masked loads and the output-edge store families), which the ring
        # does not render.
        if stored_bn == bn:
            return "requires static full output tiles"
        if region is not None or not facts._static_full_tiles(
            state, bm=bm, bn=bn, bk=bk
        ):
            return (
                "requires static full output tiles (an aligned-N width "
                "clips only the last N tile of whole carrier tiles)"
            )
    if config.get(
        TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY, Tcgen05LayoutStrategy.DEFAULT.value
    ) != Tcgen05LayoutStrategy.DEFAULT.value or any(
        config.get(key) is not None for key in TCGEN05_LAYOUT_OVERRIDES_KEYS
    ):
        return "requires the default epilogue layout"
    if (
        config.get(TCGEN05_C_STORE_MODE_CONFIG_KEY, TCGEN05_C_STORE_MODE_NORMAL)
        != TCGEN05_C_STORE_MODE_NORMAL
        or config.get(TCGEN05_EPILOGUE_LAYOUT_CONFIG_KEY, "normal") != "normal"
    ):
        return "requires the normal TMA-store epilogue"
    if config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) is not None:
        return "is not available for grouped matmuls"
    if config.get(
        TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY
    ) == Tcgen05PersistenceModel.CLC_PERSISTENT.value and not (
        config.get("tcgen05_cluster_m", 1) == 2
        and config.get("tcgen05_cluster_n", 1)
        in ((1,) if state.matmul_has_leading_passthrough else (1, 2))
        and bm in (TCGEN05_TWO_CTA_BLOCK_M, 2 * TCGEN05_TWO_CTA_BLOCK_M)
        and (
            bn == TCGEN05_TWO_CTA_BLOCK_N
            or config.get(TILE_N_KEY, 0) in ALL_PAIR_ALIGNED_N_CHOICES
        )
    ):
        return "is not validated with CLC persistence"
    if any(
        config.get(key, 0) != 0
        for key in (
            TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY,
            TCGEN05_WARP_SPEC_STORE_WARPS_KEY,
        )
    ):
        return (
            "replaces the aux producer warp: requires "
            "tcgen05_warp_spec_c_input_warps=0 and tcgen05_warp_spec_store_warps=0"
        )
    cluster_m = config.get("tcgen05_cluster_m", 1)
    if cluster_m == 4:
        return "is not validated with tcgen05_cluster_m=4"
    if cluster_m == 2:
        if not facts._config_is_two_cta_mma(state, config, bm=bm, cluster_m=2):
            return "requires the CtaGroup.TWO pair when tcgen05_cluster_m=2"
        if bm not in (TCGEN05_TWO_CTA_BLOCK_M, 2 * TCGEN05_TWO_CTA_BLOCK_M):
            return "is not validated on the bm=128 CtaGroup.TWO epilogue tile"
    pipeline_facts = facts._launch_pipeline_facts(state, region)
    if column_major:
        if not (
            cluster_m == 2
            and bm == TCGEN05_TWO_CTA_BLOCK_M
            and config.get("tcgen05_cluster_n", 1) == 1
            and stored_bn != bn
        ):
            return "column-major auxiliary loads require a paired aligned-N tile"
    elif pipeline_facts is not None and pipeline_facts.output_column_major:
        return "requires a row-major output"
    # The partial-output TMA store refuses reads before the accumulator
    # wait. A separate edge body permits those reads. Column-major
    # staging has only been validated after the wait, even for whole tiles.
    partial_store = (
        clipped and pipeline_facts is not None and pipeline_facts.epi_tma_can_clip
    )
    if (partial_store or column_major) and config.get(
        TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY
    ) == TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT:
        return "requires post_acc_wait for a partial-output or column-major TMA store"
    if (
        config.get(FANOUT_CONFIG_KEY, "off") not in ("off", "shared")
        or config.get("cute_materialized_operand_schedule", "off") != "off"
        or config.get("cute_materialized_schedule", "off") != "off"
        or config.get("cute_split_k_workspace")
        or config.get("cute_split_k_schedule", "legacy") != "legacy"
    ):
        return "requires the plain K loop of one native GEMM"
    if region is not None:
        return _chain_launch_arena_refusal(
            state, config, region=region, bm=bm, bn=bn, bk=bk
        )
    return None


def _normalize_epi_tma(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``tcgen05_aux_load_mode="epi_tma"`` renders only inside its envelope.

    A sample outside it (``fix_invalid``) falls back to the register
    (SIMT) aux reads; one whose AB ring does not fit beside the aux rings
    keeps the mode at the deepest fitting ring depth; one carrying a
    C-input or store warp beside the ring keeps the ring and drops the
    warp (the ring replaces the producer warp). An explicit config is
    refused with the reason.

    Runs from ``normalize_pre_pid_type``, ahead of ``fix_search_config``,
    so that its projections judge the sample without the dropped warp. It
    runs again at the end of each ``_fix_search_config_body`` pass, judging
    the repaired tile; a late ``simt`` fallback there keeps its register
    reads in the next pass (the aux-TMA full-tile projection,
    ``_fix_aux_tma_full_tile_search_config``, completes only a sample that
    asks for ``tma``).
    """
    if (
        state.materialized_matmul_block_ids
        and config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY) == TCGEN05_AUX_LOAD_MODE_TMA
    ):
        # The producer-warp ring needs the scheduler / C-input warps,
        # which no launch of a materialized chain runs; the chain's
        # staged aux reads are the epilogue-issued ring.
        if fix_invalid:
            config[TCGEN05_AUX_LOAD_MODE_CONFIG_KEY] = TCGEN05_AUX_LOAD_MODE_SIMT
            _reset_epi_tma_aux_stages(state, config)
            return
        raise InvalidConfig(
            f"{TCGEN05_AUX_LOAD_MODE_CONFIG_KEY}={TCGEN05_AUX_LOAD_MODE_TMA!r} "
            "(the producer-warp auxiliary ring) is not available on a "
            f"materialized fission chain; use {TCGEN05_AUX_LOAD_MODE_EPI_TMA!r}"
        )
    if config.get(
        TCGEN05_AUX_LOAD_MODE_CONFIG_KEY
    ) == TCGEN05_AUX_LOAD_MODE_TMA and facts.producer_ring_aux_mask_only(state):
        # A boolean mask stays on the direct read
        # (``stages_through_smem_ring``), and so does an operand that several
        # stores read (``one_store_reads``): the producer's ring would stage
        # nothing, which codegen refuses.
        if fix_invalid:
            config[TCGEN05_AUX_LOAD_MODE_CONFIG_KEY] = TCGEN05_AUX_LOAD_MODE_SIMT
            _reset_epi_tma_aux_stages(state, config)
            return
        raise InvalidConfig(
            f"{TCGEN05_AUX_LOAD_MODE_CONFIG_KEY}={TCGEN05_AUX_LOAD_MODE_TMA!r} "
            "requires an exact-shape operand that the producer's ring carries "
            "(a boolean mask, or an operand that several stores read, stays on "
            "the direct read)"
        )
    if config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY) != TCGEN05_AUX_LOAD_MODE_EPI_TMA:
        return
    if fix_invalid:
        for key in (
            TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY,
            TCGEN05_WARP_SPEC_STORE_WARPS_KEY,
        ):
            if config.get(key, 0) != 0:
                config[key] = 0
    reason = epi_tma_refusal(state, config)
    if (
        fix_invalid
        and reason is not None
        and config.get(TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY)
        == TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
    ):
        # Keep a sampled ring when placement alone prevents it.
        after_wait = {
            TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY: TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT
        }
        if epi_tma_refusal(state, {**config, **after_wait}) is None:
            config.update(after_wait)
            reason = None
    if reason is None:
        limit = smem.epi_tma_ab_stage_limit(state, config)
        ab_stages = config.get("tcgen05_ab_stages", 2)
        if limit is None or (type(ab_stages) is int and 0 < ab_stages <= limit):
            return
        if limit > 0 and fix_invalid:
            config["tcgen05_ab_stages"] = limit
            return
        reason = (
            f"needs tcgen05_ab_stages={ab_stages} beside its auxiliary rings, "
            f"but at most {limit} AB stages fit the per-CTA SMEM budget"
        )
    if fix_invalid:
        config[TCGEN05_AUX_LOAD_MODE_CONFIG_KEY] = TCGEN05_AUX_LOAD_MODE_SIMT
        _reset_epi_tma_aux_stages(state, config)
        return
    raise InvalidConfig(
        f"{TCGEN05_AUX_LOAD_MODE_CONFIG_KEY}={TCGEN05_AUX_LOAD_MODE_EPI_TMA!r} {reason}"
    )


def _producer_aux_stage_count(state: CuteTcgen05Config) -> int:
    """The depth an epilogue-issued ring's count past the producer ring's
    choices repairs to off ``epi_tma``: the deepest choice where the edge
    family searches the producer ring's depths, the default elsewhere."""
    return (
        max(TCGEN05_AUX_STAGE_COUNT_CHOICES)
        if surface._aux_tma_edge_search_enabled(state)
        else TCGEN05_AUX_STAGE_COUNT_DEFAULT
    )


def _reset_epi_tma_aux_stages(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """Repair an auxiliary ring's depth past ``TCGEN05_AUX_STAGE_COUNT_CHOICES``
    once a repair moves the config off ``epi_tma`` or short-K batched CLC
    ``tma``: the depth check ran while that mode was still active, so the
    deeper count would otherwise survive this pass and be refused by the next."""
    if config.get(TCGEN05_AUX_STAGES_CONFIG_KEY) not in (
        None,
        *TCGEN05_AUX_STAGE_COUNT_CHOICES,
    ):
        config[TCGEN05_AUX_STAGES_CONFIG_KEY] = _producer_aux_stage_count(state)


def _normalize_grouped_static_signature_raster(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """A static grouped execution signature walks the plain raster.

    The static grouped scheduler has no L2 swizzle or L2 grouping decode;
    the ``cute_mma`` pipeline reads both knobs from the config, so they
    are judged here: a sample (``fix_invalid``) is reset to the plain
    raster, an explicit config is refused.
    """
    if config.get(TCGEN05_GROUPED_STATIC_PROBLEM_SIGNATURE_CONFIG_KEY) is None:
        return
    if config.get(TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY, 1) != 1:
        if not fix_invalid:
            raise InvalidConfig(
                f"{TCGEN05_GROUPED_STATIC_PROBLEM_SIGNATURE_CONFIG_KEY} requires "
                "tcgen05_l2_swizzle_size=1"
            )
        config[TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY] = 1
    groupings = config.get("l2_groupings")
    if isinstance(groupings, list) and any(g != 1 for g in groupings):
        if not fix_invalid:
            raise InvalidConfig(
                f"{TCGEN05_GROUPED_STATIC_PROBLEM_SIGNATURE_CONFIG_KEY} requires "
                "l2_groupings entries to all equal 1"
            )
        config["l2_groupings"] = [1] * len(groupings)


def _normalize_aux_producer_ab_stages(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """A productive aux producer warp keeps its AB and C rings beside its
    auxiliary rings in the per-CTA SMEM (``aux_producer_ring_fits``).

    The exact-shape auxiliary rings the producer warp (the C-input warp, or
    the store warp under ``tcgen05_aux_load_mode="tma"``) stages next to
    the AB ring are priced by the arena model; without the store facts that
    price them, the producer's measured two AB stages. Judged from the
    config keys and the bind-time exact-shape auxiliary fact the
    ``cute_mma`` gate reads: a sample (``fix_invalid``) first takes a
    two-stage aux ring, then drops the producer warp
    (``_fix_with_scheduler_search_config``'s rule); an explicit config is
    refused.  The pipeline's gate prices the same bind-time facts
    (``aux_producer_ring_smem``), and also keeps the descriptors that fact
    does not count (a producer without an exact-shape auxiliary fact keeps
    its two measured AB stages there).
    """
    ab_stages = config.get("tcgen05_ab_stages")
    c_input_warp = config.get(TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY, 0) == 1
    store_warp_aux_tma = (
        config.get(TCGEN05_WARP_SPEC_STORE_WARPS_KEY, 0) == 1
        and config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY) == TCGEN05_AUX_LOAD_MODE_TMA
    )
    if not (
        state.exact_shape_aux_kernel_detected
        and (
            state.rowvec_aux_facts is None
            or bool(state.rowvec_aux_facts.producer_ring_aux_itemsizes)
        )
        # a mask-only kernel's producer stages nothing (codegen counts the
        # ring descriptors, and a mask has none): any AB depth renders
        and not facts.producer_ring_aux_mask_only(state)
        and type(ab_stages) is int
        and (c_input_warp or store_warp_aux_tma)
        and not _aux_producer_config_fits(state, config, ab_stages)
    ):
        return
    if fix_invalid:
        if _take_two_stage_aux_ring(state, config, ab_stages):
            return
        config[TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY] = 0
        if store_warp_aux_tma:
            config[TCGEN05_AUX_LOAD_MODE_CONFIG_KEY] = TCGEN05_AUX_LOAD_MODE_SIMT
        return
    raise InvalidConfig(
        f"tcgen05 ``tcgen05_ab_stages={ab_stages}`` is incompatible "
        "with a productive aux producer warp "
        "(``tcgen05_warp_spec_c_input_warps=1``, or the "
        "cycle-94 store-warp merge "
        "``tcgen05_warp_spec_store_warps=1`` + "
        "``tcgen05_aux_load_mode=tma``, + "
        "non-empty aux tensors from the epilogue chain): "
        "the aux SMEM rings + AB and C rings together "
        "overshoot the per-CTA SMEM cap (the arena model "
        "``aux_producer_ring_fits``; three 128-deep stages of the "
        "``(bm=bn=256, bk=128, cluster_m=2)`` pair use "
        "263 KB vs the 232 KB B200 cap). Shorten the AB "
        "or C ring, or drop the aux producer warp. See "
        "``cute_plan.md`` §1.3 / §7.5.3.2."
    )


def validate_strategy_invariants(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    fix_invalid: bool,
) -> None:
    strategy = Tcgen05Strategy(config[TCGEN05_STRATEGY_CONFIG_KEY])
    persistence_model = Tcgen05PersistenceModel(
        config[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY]
    )
    layout_strategy = Tcgen05LayoutStrategy(config[TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY])
    warp_spec = warp_spec_from_config(config)
    layout_overrides = layout_overrides_from_config(config)

    cluster_m_raw = config.get("tcgen05_cluster_m", 1)
    cluster_m = int(cluster_m_raw) if isinstance(cluster_m_raw, int) else 1
    cluster_n_raw = config.get("tcgen05_cluster_n", 1)
    cluster_n = int(cluster_n_raw) if isinstance(cluster_n_raw, int) else 1
    capability = state.config_spec.target_device_capability
    arch_major = capability[0] if capability is not None else None
    errors = validate_tcgen05_strategy_invariants(
        strategy=strategy,
        persistence_model=persistence_model,
        layout_strategy=layout_strategy,
        warp_spec=warp_spec,
        layout_overrides=layout_overrides,
        pid_type=config.get("pid_type"),
        cluster_m=cluster_m,
        cluster_n=cluster_n,
        arch_major=arch_major,
    )
    if not errors:
        return
    if fix_invalid:
        pid_type = config.get("pid_type")
        for key in TCGEN05_STRATEGY_CONFIG_KEYS:
            if key in TCGEN05_LAYOUT_OVERRIDES_KEYS:
                config[key] = None
            else:
                config[key] = surface.strategy_field_default(key, pid_type=pid_type)
        return
    message = "; ".join(errors)
    raise InvalidConfig(f"tcgen05 strategy invariants violated: {message}")


def _clamp_l2_swizzle_size_to_shape(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    if TCGEN05_GROUPED_STATIC_PROBLEM_SIGNATURE_CONFIG_KEY in config:
        # A grouped signature has no single N extent to clamp against.
        # Preserve the requested value so lowering can reject swizzling
        # that the static grouped scheduler does not support.
        return
    if config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) == TCGEN05_GROUPED_MODE_WORKLIST_NM:
        # Runtime-direct grouped N,M builds the panel raster from each
        # group's host-visible tile count, so there is no single static
        # shape to clamp against here. ``prepare_normalization`` already
        # forces the legacy device-search scheduler to use swizzle 1.
        return
    # CuTe layout construction assumes the L2 swizzle does not exceed the
    # number of N tile-clusters; clamp before layout objects are built.
    swizzle_value = config.get(TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY)
    if swizzle_value is None or swizzle_value == 1:
        return
    indices = facts._matmul_block_indices(state)
    if indices is not None:
        n_axes = [(indices[1], state.config_spec.block_sizes[indices[1]].size_hint)]
    elif (
        state.region_pid_type_search_enabled
        and state.materialized_matmul_block_ids
        and any(
            pid_type != "flat" for pid_type in surface._region_pid_types(state, config)
        )
    ):
        # The persistent GEMM launches of an ordered chain raster under
        # the shared swizzle as the standalone persistent pipeline does;
        # the narrowest launch bounds it.  A flat launch has no tile
        # scheduler to swizzle, so a chain whose GEMM launches are all
        # flat keeps swizzle 1, as does a fission plan.
        n_axes = []
        for axes, shape in zip(
            state.materialized_matmul_block_ids,
            state.materialized_matmul_shapes,
            strict=True,
        ):
            n_block_index = facts._config_block_index(state, axes[1])
            if n_block_index is None:
                config[TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY] = 1
                return
            n_axes.append((n_block_index, shape[1]))
    else:
        config[TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY] = 1
        return
    block_sizes = config.get("block_sizes")
    if not isinstance(block_sizes, list):
        return
    cluster_n_raw = config.get("tcgen05_cluster_n", 1)
    cluster_n = (
        cluster_n_raw
        if isinstance(cluster_n_raw, int) and not isinstance(cluster_n_raw, bool)
        else 1
    )
    cluster_n = max(cluster_n, 1)
    ncluster_n: int | None = None
    for n_block_index, n_hint in n_axes:
        if n_block_index >= len(block_sizes):
            return
        bn = block_sizes[n_block_index]
        if not isinstance(bn, int) or isinstance(bn, bool) or bn <= 0:
            return
        if n_hint <= 0:
            return
        clusters = max(((n_hint + bn - 1) // bn) // cluster_n, 1)
        ncluster_n = clusters if ncluster_n is None else min(ncluster_n, clusters)
    assert ncluster_n is not None
    if not isinstance(swizzle_value, int) or isinstance(swizzle_value, bool):
        return
    if swizzle_value <= ncluster_n:
        return
    clamped = max(
        (v for v in TCGEN05_LEGAL_L2_SWIZZLE_SIZES if v <= ncluster_n),
        default=1,
    )
    config[TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY] = clamped


def _normalize_swap_ab_clusters(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """Keep a swapped GEMM (``CuteTcgen05Config.swap_ab_nodes``) off the
    clusters whose CTAs share an operand tile. Its root grid walks the
    program's (M, N), the MMA's (N, M), so the scheduler's cluster M peers
    (PID axis 0) hold different tokens' tiles, the MMA's B, and its N peers
    different weights' tiles, its A: the CtaGroup.ONE cluster's B multicast
    across the M peers and an N cluster's A multicast across the N peers
    would load another tile's operand. The CTA pair (CtaGroup.TWO), whose
    two CTAs compute one tile, runs. Search samples are repaired; explicit
    configs are told."""
    if not state.swap_ab:
        return
    fixes: dict[str, object] = {}
    if config.get("tcgen05_cluster_n", 1) != 1:
        fixes["tcgen05_cluster_n"] = 1
    view = facts._matmul_config_view(state, config)
    mma_bm = view[0][view[1]] if view is not None else None
    if state.dual_b_count > 1:
        # Swapped dual-B decode runs 1-CTA only (two A rings per CTA, no
        # two-CTA cluster): keep cluster_m=1 and reset cta_group="two" to "auto".
        if config.get("tcgen05_cluster_m", 1) != 1:
            fixes["tcgen05_cluster_m"] = 1
        if config.get(TCGEN05_CTA_GROUP_CONFIG_KEY) == "two":
            fixes[TCGEN05_CTA_GROUP_CONFIG_KEY] = "auto"
    elif config.get("tcgen05_cluster_m", 1) != 1 and not (
        config.get(TCGEN05_CTA_GROUP_CONFIG_KEY) == "two"
        or mma_bm in (TCGEN05_TWO_CTA_BLOCK_M, 2 * TCGEN05_TWO_CTA_BLOCK_M)
    ):
        fixes["tcgen05_cluster_m"] = 1
    if not fixes:
        return
    if not fix_invalid:
        if state.dual_b_count > 1:
            raise InvalidConfig(
                "a swapped dual-B GEMM runs 1-CTA only (two A rings per CTA): "
                "tcgen05_cluster_m=1, tcgen05_cluster_n=1, and "
                "tcgen05_cta_group!='two'; "
                f"the config differs in {sorted(fixes)}"
            )
        raise InvalidConfig(
            "a swapped GEMM (its few rows of A on the MMA's N side) runs no "
            "cluster whose CTAs share an operand tile: tcgen05_cluster_n=1, "
            "and tcgen05_cluster_m in (2, 4) only on the CTA pair (a 256- or "
            f"512-row MMA tile); the config differs in {sorted(fixes)}"
        )
    config.update(fixes)


def _normalize_member_group(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """Keep a members loop's config on the schedule its lowering renders
    (``cute_mma._mma_member_chains``): the members' stacked B tiles in one
    MMA of at most 256 columns, or member-major tiles (one member's tile
    each, ``CuteTcgen05Config.member_major``); one 256-row tile at most (no
    M-paired subtile; a CTA pair runs the 256-row tile), the monolithic
    role-local producer with its static persistent schedule (the member
    loads hoist their partitions there), one N cluster, no split-K, and one
    epilogue warp group (the member stores share one C ring). Search
    samples are repaired; explicit configs are told."""
    members = state.member_count
    if (
        config.get(TCGEN05_MEMBER_MAJOR_CONFIG_KEY) is True
        and not state.member_major_offered
        and not state.member_major
    ):
        # The knob picks member-major tiles for a members loop that may run
        # either form (``CuteTcgen05Config.member_major_offered``).
        if not fix_invalid:
            raise InvalidConfig(
                f"{TCGEN05_MEMBER_MAJOR_CONFIG_KEY}=True runs a members loop on "
                "member-major tiles; this kernel has no members loop that may "
                "run them (disjoint fresh outputs, a grid over the MMA's (m, n))"
            )
        config[TCGEN05_MEMBER_MAJOR_CONFIG_KEY] = False
    # A forced universal or warp MMA, and a flat launch (the only pid type
    # where K tails keep the search off the persistent pipeline), lower the
    # loop as it was lowered before members loops were admitted.
    if (
        members <= 1
        or not _tcgen05_mma_impl_allowed()
        or config.get("pid_type") == "flat"
    ):
        return
    member_major = state.member_major_tiles(config)
    fixes: dict[str, object] = {}
    view = facts._matmul_config_view(state, config)
    # (a members loop's block sizes are static ints)
    if view is not None and all(isinstance(size, int) for size in view[0]):
        blocks, m_index, n_index, k_index = view
        block_sizes = cast("list[int]", list(blocks))
        # member-major tiles are one member's (``CuteTcgen05Config.member_major``)
        cap = (
            TCGEN05_TWO_CTA_BLOCK_N
            if state.member_major
            else 1 << ((TCGEN05_TWO_CTA_BLOCK_N // members).bit_length() - 1)
        )
        if isinstance(block_sizes[n_index], int) and block_sizes[n_index] > cap:
            block_sizes[n_index] = cap
        if isinstance(block_sizes[m_index], int) and (
            block_sizes[m_index] > TCGEN05_TWO_CTA_BLOCK_M
            # the pair runs the 256-row tile (no 128-row pair)
            or config.get("tcgen05_cluster_m", 1) == 2
        ):
            block_sizes[m_index] = TCGEN05_TWO_CTA_BLOCK_M
        if (
            not state.member_major
            and not state.member_b_k_major
            and config.get("tcgen05_cluster_m", 1) == 2
            and isinstance(block_sizes[n_index], int)
            and block_sizes[n_index] < 128
        ):
            # a pair's N-major member shares are whole 64-column atoms
            if cap >= 128:
                block_sizes[n_index] = 128
            else:
                fixes["tcgen05_cluster_m"] = 1
                fixes[TCGEN05_CTA_GROUP_CONFIG_KEY] = "auto"
                block_sizes[m_index] = min(
                    cast("int", block_sizes[m_index]), TCGEN05_ONE_CTA_MAX_BLOCK_M
                )
        extents = state.matmul_compile_time_static_extents
        if (
            extents is not None
            and config.get("tcgen05_cluster_m", 1) == 1
            and not fixes.get("tcgen05_cluster_m")
            and isinstance(block_sizes[m_index], int)
            and isinstance(block_sizes[n_index], int)
            and any(
                isinstance(extent, int) and extent % block != 0
                for extent, block in (
                    (extents[0], block_sizes[m_index]),
                    (extents[1], block_sizes[n_index]),
                )
            )
        ):
            # The one-CTA persistent launch runs whole tiles only.
            whole = list(block_sizes)
            # the MMA's narrowest N: tf32 32, fp8 16, 16-bit types 8
            # (``cute_mma._mma_impl_matches_problem_shape``)
            n_floor = {torch.float32: 32, torch.float8_e4m3fn: 16}.get(
                cast("torch.dtype", state.matmul_input_dtype), 8
            )
            # and no narrower than the search's bounds, which the block
            # sizes' own normalization keeps (an 8000-row loop's 64-row tile
            # would go back to 128 rows, the M bound)
            bounds = facts._matmul_search_bounds(state)
            m_floor = 64 if bounds is None else max(64, bounds[0][0])
            if bounds is not None:
                n_floor = max(n_floor, bounds[1][0])
            for index, extent, floor in (
                (m_index, extents[0], m_floor),
                (n_index, extents[1], n_floor),
            ):
                while (
                    isinstance(extent, int)
                    and whole[index] > floor
                    and extent % whole[index]
                ):
                    whole[index] //= 2
            if member_major and all(
                not isinstance(extent, int) or extent % block == 0
                for extent, block in (
                    (extents[0], whole[m_index]),
                    (extents[1], whole[n_index]),
                )
            ):
                # member-major tiles are plain GEMM tiles: narrow them to
                # whole tiles (a decode's 32 tokens take 32 columns)
                block_sizes = whole
            else:
                # An output edge runs on the pair, whose TMA stores clip it.
                fixes["tcgen05_cluster_m"] = 2
                block_sizes[m_index] = TCGEN05_TWO_CTA_BLOCK_M
                # a cluster runs the default loop orders
                default_loop_orders = [
                    spec._fill_missing() for spec in state.config_spec.loop_orders
                ]
                if (
                    config.get("loop_orders", default_loop_orders)
                    != default_loop_orders
                ):
                    fixes["loop_orders"] = default_loop_orders
                if (
                    not state.member_major
                    and not state.member_b_k_major
                    and block_sizes[n_index] < 128 <= cap
                ):
                    block_sizes[n_index] = 128
        # CuTe refuses an 8-column K-major B stage of 32-byte K rows
        # (``cute_mma``: "tcgen05 K-major B TMA with block_n=8 needs
        # block_k * itemsize >= 64"): a narrow whole-tile repair (e.g. 24
        # rows narrowed from 16 to 8) or a small-N default keeps bk >= 32
        # for 16-bit operands.
        if (
            state.member_b_k_major
            and block_sizes[n_index] == 8
            and isinstance(state.matmul_input_dtype, torch.dtype)
        ):
            min_bk = TCGEN05_SMALL_N_MIN_K_BYTES // state.matmul_input_dtype.itemsize
            k_bounds = facts._matmul_search_bounds(state)
            if block_sizes[k_index] < min_bk and (
                k_bounds is None or min_bk <= k_bounds[2][1]
            ):
                block_sizes[k_index] = min_bk
        if block_sizes != list(blocks):
            fixes["block_sizes"] = block_sizes
    # (a config without one takes the default, a persistent pid type: flat
    # and xyz are disallowed for members)
    if "pid_type" in config and config["pid_type"] not in (
        "persistent_blocked",
        "persistent_interleaved",
    ):
        fixes["pid_type"] = "persistent_interleaved"
    required: dict[str, object] = {
        TCGEN05_STRATEGY_CONFIG_KEY: "role_local_monolithic",
        TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: "static_persistent",
        TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY: 0,
        TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY: 0,
        TCGEN05_AUX_LOAD_MODE_CONFIG_KEY: "simt",
        "tcgen05_cluster_n": 1,
        TCGEN05_SPLIT_K_CONFIG_KEY: 1,
        TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY: 1,
        # the member views and atoms take the default layouts
        # (``cute_mma._tcgen05_member_group_refusal``)
        "tcgen05_layout_strategy": "default",
        # (the TVM-FFI launch and its flat role coordinates are a plain
        # GEMM's default, ``seeds``)
        "tcgen05_tvm_ffi_launch": False,
        "tcgen05_flat_role_coordinates": False,
        "tcgen05_layout_overrides_epi_tile_m": None,
        "tcgen05_layout_overrides_epi_tile_n": None,
        "tcgen05_layout_overrides_smem_swizzle_a": None,
        "tcgen05_layout_overrides_smem_swizzle_b": None,
        "tcgen05_layout_overrides_d_store_box_n": None,
    }
    fixes.update(
        {
            key: value
            for key, value in required.items()
            if key in config and config[key] != value
        }
    )
    if not fixes:
        return
    if not fix_invalid:
        raise InvalidConfig(
            (
                f"a members loop runs its {members} members on member-major whole tiles"
                if member_major
                else f"a members loop stacks its {members} members' B tiles into "
                "one MMA of at most 256 columns"
            )
            + " on the monolithic role-local persistent pipeline; the config "
            f"differs in {sorted(fixes)}"
        )
    config.update(fixes)


def _normalize_col_reduction_sink(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """Enforce 128-row-per-CTA geometry for column-reduction sinks.

    Axis=0 column reductions reduce 128 rows across the 4 epilogue warps of
    each CTA (``_ownership == "thread"``): ``cluster_m=1`` requires ``bm=128``
    and ``cluster_m=2`` requires ``bm=256`` (combining CTA 0 and CTA 1 via
    DSMEM or writing per-CTA 128-row strips directly). ``cluster_n=2`` (2x2)
    is valid with ``cluster_m=2`` when static ``N`` has an even number of N
    tiles; ``cluster_m=1`` pins ``cluster_n=1``.
    """
    if not state.has_col_reduction_sink or not state.search_enabled:
        return
    cluster_m = config.get("tcgen05_cluster_m", 1)
    if cluster_m not in (1, 2):
        if fix_invalid:
            cluster_m = 1
            config["tcgen05_cluster_m"] = 1
        else:
            raise InvalidConfig(
                "tcgen05 column-reduction sinks require tcgen05_cluster_m in (1, 2)"
            )
    m_fixed_raw = state.matmul_fixed_block_sizes[0]
    m_fixed = (
        facts._widened_fixed_tile(state, config, 0, m_fixed_raw)
        if isinstance(m_fixed_raw, int)
        else m_fixed_raw
    )
    m_index: int | None = None
    m_frag: object = None
    if state.matmul_block_ids is not None:
        m_index = facts._config_block_index(state, state.matmul_block_ids[0])
        if m_index is not None:
            m_frag = state.config_spec.block_sizes[m_index]._fragment(state.config_spec)
    if cluster_m == 2 and (
        m_fixed == TCGEN05_ONE_CTA_MAX_BLOCK_M
        or (
            isinstance(m_frag, PowerOfTwoFragment)
            and not (m_frag.low <= TCGEN05_TWO_CTA_BLOCK_M <= m_frag.high)
        )
    ):
        if fix_invalid:
            cluster_m = 1
            config["tcgen05_cluster_m"] = 1
        else:
            raise InvalidConfig(
                "tcgen05 column-reduction sinks with cluster_m=2 require "
                f"bm={TCGEN05_TWO_CTA_BLOCK_M}"
            )
    if cluster_m == 1 and m_fixed == TCGEN05_TWO_CTA_BLOCK_M:
        if fix_invalid:
            cluster_m = 2
            config["tcgen05_cluster_m"] = 2
        else:
            raise InvalidConfig(
                "tcgen05 column-reduction sinks with fixed "
                f"bm={TCGEN05_TWO_CTA_BLOCK_M} require tcgen05_cluster_m=2"
            )
    cluster_n = config.get("tcgen05_cluster_n", 1)
    cluster_n_bad = cluster_n not in (1, 2) or (cluster_m == 1 and cluster_n != 1)
    if not cluster_n_bad and cluster_n == 2:
        if state.matmul_has_leading_passthrough:
            cluster_n_bad = True
        else:
            view = facts._matmul_config_view(state, config)
            extents = state.matmul_compile_time_static_extents
            if (
                view is None
                or extents is None
                or extents[1] is None
                or not isinstance(view[0][view[2]], int)
                or extents[1] % (2 * cast("int", view[0][view[2]])) != 0
            ):
                cluster_n_bad = True
    if cluster_n_bad:
        if fix_invalid:
            config["tcgen05_cluster_n"] = 1
        else:
            raise InvalidConfig(
                "tcgen05 column-reduction sinks require tcgen05_cluster_n=1 "
                "(or 2 with cluster_m=2 and even N tile count)"
            )
    if cluster_m == 1 and config.get(TCGEN05_CTA_GROUP_CONFIG_KEY) == "two":
        if fix_invalid:
            config[TCGEN05_CTA_GROUP_CONFIG_KEY] = "auto"
        else:
            raise InvalidConfig(
                "tcgen05 column-reduction sinks with cluster_m=1 require "
                "tcgen05_cta_group != 'two'"
            )
    expected_bm = (
        TCGEN05_TWO_CTA_BLOCK_M if cluster_m == 2 else TCGEN05_ONE_CTA_MAX_BLOCK_M
    )
    block_sizes = config.get("block_sizes")
    if (
        m_index is not None
        and isinstance(block_sizes, list)
        and m_index < len(block_sizes)
    ):
        bm = block_sizes[m_index]
        if type(bm) is int and bm != expected_bm:
            if (
                fix_invalid
                and isinstance(m_frag, PowerOfTwoFragment)
                and m_frag.low <= expected_bm <= m_frag.high
            ):
                block_sizes[m_index] = expected_bm
            elif not fix_invalid:
                raise InvalidConfig(
                    "tcgen05 column-reduction sinks with "
                    f"cluster_m={cluster_m} require bm={expected_bm}, got {bm}"
                )
    elif m_fixed is not None and m_fixed != expected_bm and not fix_invalid:
        raise InvalidConfig(
            "tcgen05 column-reduction sinks with "
            f"cluster_m={cluster_m} require bm={expected_bm}, got {m_fixed}"
        )


def _normalize_k_parts(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """Repair search samples for a sequential K-parts accumulation chain
    (``tcgen05/k_parts.py``) onto the persistent single-load-warp role-local
    TMA pipeline (no split-K, no cp.async A).

    Explicit configs (``fix_invalid=False``) and forced non-tcgen05 MMA
    implementations are left untouched so kernels that compiled before
    sequential K-parts admission keep compiling via the pre-existing per-loop
    lowering when ``_tcgen05_k_parts_planned`` declines.
    """
    if state.k_parts_count <= 1 or not fix_invalid or not _tcgen05_mma_impl_allowed():
        return
    fixes: dict[str, object] = {}
    if "pid_type" in config and config["pid_type"] not in (
        "persistent_blocked",
        "persistent_interleaved",
    ):
        fixes["pid_type"] = "persistent_interleaved"
    if config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY) == "non_persistent":
        fixes[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY] = "static_persistent"
    fixes.update(
        {
            key: required_val
            for key, required_val in TCGEN05_K_PARTS_FIXED_COORDS
            if key in config and config[key] != required_val
        }
    )
    if fixes:
        config.update(fixes)


def _prologue_wide_n_allowed(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    bm: object,
    bn: object,
    bk: object,
) -> bool:
    """Whether ``config`` admits a 2-CTA side-A ``wide_n=2`` (``block_n=512``)
    operand-prologue tile: either ``cluster_n=1`` (whole or partial trailing
    256-column subtile) or ``cluster_n=2`` cooperative A-sharing (``w2c2``,
    whole 1024-column N clusters at effective ``bk=64``)."""
    ext = state.matmul_compile_time_static_extents
    cn = config.get("tcgen05_cluster_n", 1)
    if not (
        state.prologue_active
        and state.prologue_side == "A"
        and state.prologue_raw_mode != "row_gather"
        and not state.prologue_is_batched
        and not state.a_side_k_reduction
        and not state.aux_kernel_detected
        and bm == TCGEN05_TWO_CTA_BLOCK_M
        and bn == 2 * TCGEN05_TWO_CTA_BLOCK_N
        and config.get("tcgen05_cluster_m", 1) == 2
        and cn in (1, 2)
        and ext is not None
        and isinstance(ext[0], int)
        and isinstance(ext[1], int)
        and isinstance(ext[2], int)
        and ext[0] % TCGEN05_TWO_CTA_BLOCK_M == 0
        and (state.prologue_raw_mode == "tma_shifted" or ext[2] % 64 == 0)
    ):
        return False
    if cn == 2:
        eff_bk = 64 if state.prologue_fixed_k else bk
        return tcgen05_prologue_w2c2_admitted(
            can_coop_n2=state.prologue_can_coop_n2,
            side=state.prologue_side,
            has_secondary=False,
            is_two_cta=True,
            cluster_m=2,
            cluster_n=2,
            bm=bm,
            bn=bn,
            eff_bk=eff_bk,
            m_size=ext[0],
            n_size=ext[1],
            k_size=ext[2],
        )
    return (
        ext[1] >= 2 * TCGEN05_TWO_CTA_BLOCK_N and ext[1] % TCGEN05_TWO_CTA_BLOCK_N == 0
    )


def _tmem_a_admitted_for_state(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    a_source: object,
    bm: int,
    bn: int,
    bk: int,
    cm: int,
    cn: int,
) -> bool:
    """Check TMEM-A admission against ``state`` and ``config`` for one tile."""
    ext = state.matmul_compile_time_static_extents
    m_dim = ext[0] if ext is not None else None
    n_dim = ext[1] if ext is not None else None
    k_dim = ext[2] if ext is not None else None
    acc = config.get("tcgen05_acc_stages", 2)
    aux_pf = config.get("tcgen05_aux_prefetch_subtiles", 0)
    if (
        state.matmul_input_dtype is None
        or not isinstance(acc, int)
        or not isinstance(aux_pf, int)
    ):
        return False
    m_edge_tmem_ok = (
        state.output_edge_persistent_admitted
        and isinstance(k_dim, int)
        and k_dim % bk == 0
        and k_dim >= bk
        and (
            not state.aux_kernel_detected
            or config.get(TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY)
            != TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
        )
    )
    ok = tcgen05_tmem_a_admitted(
        a_source=a_source,
        bm=bm,
        bn=bn,
        bk=bk,
        cluster_m=cm,
        cluster_n=cn,
        input_dtype_bytes=state.matmul_input_dtype.itemsize,
        m_size=m_dim if isinstance(m_dim, int) else None,
        n_size=n_dim if isinstance(n_dim, int) else None,
        k_size=k_dim if isinstance(k_dim, int) else None,
        acc_stages=acc,
        prologue_side=state.prologue_side,
        prologue_raw_mode=state.prologue_raw_mode,
        prologue_raw_itemsize=state.prologue_raw_itemsize,
        prologue_is_mn_major=state.prologue_is_mn_major,
        has_side_2d=bool(state.prologue_side_2d_modes),
        prologue_is_batched=state.prologue_is_batched,
        has_group_vecs=state.prologue_has_group_vecs,
        has_compact_side_2d=any(m != "sw128" for m in state.prologue_side_2d_modes),
        has_side_store=state.prologue_has_side_store,
        is_packed_int4=state.prologue_is_packed_int4,
        primary_tma_aligned=state.prologue_primary_tma_aligned,
        input_is_bf16=state.matmul_input_dtype is torch.bfloat16,
        has_k_vecs=state.prologue_has_k_vecs,
        c_store_mode=config.get(
            TCGEN05_C_STORE_MODE_CONFIG_KEY, TCGEN05_C_STORE_MODE_NORMAL
        ),
        epilogue_layout=config.get("tcgen05_epilogue_layout", "normal"),
        aux_prefetch_subtiles=aux_pf,
        use_tma_store_epilogue=state.prologue_tma_store_available,
        static_full_tiles=(
            (isinstance(m_dim, int) and m_dim % bm == 0) or m_edge_tmem_ok
        ),
        swapped_prologue=state.swap_ab,
        cluster_split_k=bool(config.get(TCGEN05_SPLIT_K_CLUSTER_CONFIG_KEY)),
    )
    if (
        ok
        and isinstance(m_dim, int)
        and m_dim % bm != 0
        and cn == 2
        and config.get("tcgen05_l2_swizzle_size", 1) != 1
    ):
        return False
    return ok


def _normalize_prologue_config(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    fix_invalid: bool,
) -> None:
    """Enforce the persistent warp-specialized envelope for unified operand
    prologues (A or B).

    Explicit non-persistent (``pid_type`` in ``('flat', 'xyz')``) configs in
    strict mode are left alone so shapes that allow non-persistent grids or
    callers opting into the non-persistent fallback keep working; explicit
    ``tcgen05_a_source='tmem'`` is still rejected whenever no persistent
    operand-A prologue runs. When ``simt_gemv`` keeps ``flat`` in
    ``allowed_pid_types``, omitted ``pid_type`` defaults to persistent and
    ``fix_invalid`` repairs sampled ``tcgen05`` ``flat`` configs to persistent
    so the search stays off slow scalar fallbacks.
    """

    def _reject_stats_cache() -> None:
        if config.get(TCGEN05_A_SIDE_K_STATS_CACHE_CONFIG_KEY) is True:
            if fix_invalid:
                config[TCGEN05_A_SIDE_K_STATS_CACHE_CONFIG_KEY] = False
            else:
                raise InvalidConfig(
                    f"{TCGEN05_A_SIDE_K_STATS_CACHE_CONFIG_KEY}=True requires a "
                    "persistent read-only SMEM side K-reduction"
                )

    def _reject_non_persistent_tmem_a() -> None:
        raw_a_src = config.get(TCGEN05_A_SOURCE_CONFIG_KEY)
        if raw_a_src is not None and raw_a_src != TCGEN05_A_SOURCE_SMEM:
            if fix_invalid:
                config[TCGEN05_A_SOURCE_CONFIG_KEY] = TCGEN05_A_SOURCE_SMEM
            else:
                raise InvalidConfig(
                    "tcgen05_a_source='tmem' requires a persistent operand-A prologue"
                )
        _reject_stats_cache()

    if (
        not state.prologue_active
        or config.get(WARP_MMA_FAMILY_KEY) == MATMUL_FAMILY_WARP_MMA
    ):
        _reject_non_persistent_tmem_a()
        return
    if (
        state.simt_gemv_admitted
        and config.get(WARP_MMA_FAMILY_KEY, MATMUL_FAMILY_TCGEN05)
        == MATMUL_FAMILY_SIMT_GEMV
    ):
        _reject_non_persistent_tmem_a()
        return
    pid_omitted = "pid_type" not in config
    effective_pid = config.get("pid_type", state.allowed_pid_types[0])
    if effective_pid == "xyz":
        _reject_non_persistent_tmem_a()
        return
    if effective_pid == "flat":
        if (
            (fix_invalid or pid_omitted)
            and state.simt_gemv_admitted
            and facts.prologue_tile_bounds_admit_persistent(state)
        ):
            pers_pid = next(
                (p for p in state.allowed_pid_types if p.startswith("persistent")),
                None,
            )
            if pers_pid is not None:
                config["pid_type"] = pers_pid
            else:
                _reject_non_persistent_tmem_a()
                return
        else:
            _reject_non_persistent_tmem_a()
            return

    view = facts._matmul_config_view(state, config)
    specs = facts._matmul_axis_specs(state)
    # When simt_gemv widened the M/N block floors, restore tcgen05's floors
    # before prologue tile and SMEM-stage checks run so random tcgen05 samples
    # never pass SMEM checks with sub-tcgen05 tile extents.
    if state.simt_gemv_admitted and view is not None:
        raw_bs_floor = config.get("block_sizes")
        if isinstance(raw_bs_floor, list):
            _, m_idx_f, n_idx_f, _ = view
            bs_floor = list(raw_bs_floor)
            changed_floor = False
            for idx_f, floor_f in (
                (m_idx_f, state.tcgen05_min_search_m),
                (n_idx_f, state.tcgen05_min_search_n),
            ):
                if idx_f < len(bs_floor):
                    val_f = bs_floor[idx_f]
                    if type(val_f) is int and val_f < floor_f:
                        bs_floor[idx_f] = floor_f
                        changed_floor = True
            if changed_floor:
                config["block_sizes"] = bs_floor
                view = facts._matmul_config_view(state, config)

    def _axis_tunable(axis_pos: int) -> bool:
        raw_bs = config.get("block_sizes")
        return (
            specs is not None
            and specs[axis_pos][0] is not None
            and isinstance(raw_bs, list)
            and cast("int", specs[axis_pos][0]) < len(raw_bs)
        )

    def _set_block(axis_pos: int, val: int) -> bool:
        if specs is None or state.matmul_block_ids is None:
            return False
        raw_idx = specs[axis_pos][0]
        raw_bs = config.get("block_sizes")
        if raw_idx is None or not isinstance(raw_bs, list) or raw_idx >= len(raw_bs):
            return False
        try:
            blk_spec = state.config_spec.block_sizes.block_id_lookup(
                state.matmul_block_ids[axis_pos]
            )
            if not (blk_spec.min_size <= val <= blk_spec.max_size):
                return False
        except KeyError:
            return False
        bs_new = list(cast("list[object]", raw_bs))
        bs_new[raw_idx] = val
        config["block_sizes"] = bs_new
        return True

    def _demote_to_one_cta() -> None:
        config["tcgen05_cluster_m"] = 1
        if "tcgen05_cluster_n" in config:
            config["tcgen05_cluster_n"] = 1
        if config.get(TCGEN05_CTA_GROUP_CONFIG_KEY) == "two":
            config[TCGEN05_CTA_GROUP_CONFIG_KEY] = "auto"

    def _fallback_to_flat() -> None:
        config["pid_type"] = "flat"
        _demote_to_one_cta()
        if TCGEN05_A_SOURCE_CONFIG_KEY in config:
            config[TCGEN05_A_SOURCE_CONFIG_KEY] = TCGEN05_A_SOURCE_SMEM

    # Enforce the operand-prologue tile and cluster envelope up front (before
    # TMEM-A admission, wide-N checks, and SMEM stage budgeting) so sampled
    # tiles outside ``_tcgen05_operand_prologue_planned`` (``bm=512``,
    # ``bk in (16, 32)``, ``bm=256`` with ``cluster_m=1``, etc.) repair cleanly
    # instead of falling back to scalar SIMT loops.
    if view is not None:
        v_blocks, v_mi, v_ni, v_ki = view
        v_bm, v_bn, v_bk = v_blocks[v_mi], v_blocks[v_ni], v_blocks[v_ki]
        v_cm = config.get("tcgen05_cluster_m", 1)
        v_cn = config.get("tcgen05_cluster_n", 1)
        v_ext = state.matmul_compile_time_static_extents
        v_k_dim = (
            v_ext[2] if (v_ext is not None and isinstance(v_ext[2], int)) else None
        )
        if (
            isinstance(v_bm, int)
            and isinstance(v_bn, int)
            and isinstance(v_bk, int)
            and isinstance(v_cm, int)
            and isinstance(v_cn, int)
        ):
            if v_bm not in (64, 128, 256):
                if fix_invalid:
                    want_bms = (
                        (256, 128, 64)
                        if v_bm > 256 and v_cm == 2
                        else (128, 64, 256)
                        if v_bm >= 128
                        else (64, 128, 256)
                    )
                    for cand_bm in want_bms:
                        if _set_block(0, cand_bm):
                            v_bm = cand_bm
                            break
                elif _axis_tunable(0):
                    raise InvalidConfig(
                        f"operand prologues require block_m in (64, 128, 256) (got {v_bm})"
                    )
            if v_cm not in (1, 2):
                if fix_invalid:
                    config["tcgen05_cluster_m"] = 2 if v_bm == 256 else 1
                    v_cm = cast("int", config["tcgen05_cluster_m"])
                    if v_cm == 1:
                        config["tcgen05_cluster_n"] = 1
                        v_cn = 1
                else:
                    raise InvalidConfig(
                        f"operand prologues require tcgen05_cluster_m in (1, 2) (got {v_cm})"
                    )
            v_cta_group = config.get(TCGEN05_CTA_GROUP_CONFIG_KEY, "auto")
            v_is_two_cta = facts._config_is_two_cta_mma(
                state, config, bm=v_bm, cluster_m=v_cm
            )
            if not state.a_side_k_reduction:
                if v_bm == 256 and not v_is_two_cta:
                    if fix_invalid:
                        if _set_block(0, 128):
                            v_bm = 128
                        elif (
                            state.cluster_m_search_choices is None
                            or 2 in state.cluster_m_search_choices
                        ):
                            config["tcgen05_cluster_m"] = 2
                            v_cm = 2
                            v_is_two_cta = True
                    else:
                        raise InvalidConfig(
                            "operand prologues with block_m=256 require tcgen05_cluster_m=2"
                        )
                if (v_bm == 64 and v_cm == 2) or (v_cm == 2 and not v_is_two_cta):
                    if fix_invalid:
                        _demote_to_one_cta()
                        v_cm = 1
                        v_cn = 1
                        v_is_two_cta = False
                    else:
                        raise InvalidConfig(
                            f"operand prologues with block_m={v_bm} and "
                            f"tcgen05_cta_group={v_cta_group!r} require tcgen05_cluster_m=1"
                        )
            if v_cn != 1 and (
                v_cm == 1
                or state.prologue_side == "AB"
                or state.prologue_paired_k
                or (
                    state.prologue_raw_mode == "row_gather"
                    and bool(state.prologue_side_2d_modes)
                )
            ):
                if fix_invalid:
                    config["tcgen05_cluster_n"] = 1
                    v_cn = 1
                else:
                    raise InvalidConfig(
                        f"operand prologue forbids tcgen05_cluster_n={v_cn} for "
                        f"cluster_m={v_cm} (side={state.prologue_side!r}, "
                        f"paired_k={state.prologue_paired_k}, "
                        f"raw_mode={state.prologue_raw_mode!r})"
                    )
            if v_is_two_cta and v_bn not in (64, 128, 256, 512):
                if fix_invalid:
                    repaired_bn = False
                    for cand_bn in (64, 128, 256):
                        if _set_block(1, cand_bn):
                            v_bn = cand_bn
                            repaired_bn = True
                            break
                    if not repaired_bn:
                        _demote_to_one_cta()
                        v_cm = 1
                        v_cn = 1
                        v_is_two_cta = False
                        if v_bm == 256 and _set_block(0, 128):
                            v_bm = 128
                elif _axis_tunable(1):
                    raise InvalidConfig(
                        f"2-CTA operand prologues require block_n in (64, 128, 256, 512) (got {v_bn})"
                    )
            if not v_is_two_cta and v_bn not in (8, 16, 32, 64, 128, 256, 512):
                if fix_invalid:
                    for cand_bn in (
                        (256, 128, 64, 32, 16, 8)
                        if v_bn > 256
                        else (8, 16, 32, 64, 128, 256)
                    ):
                        if _set_block(1, cand_bn):
                            v_bn = cand_bn
                            break
                elif _axis_tunable(1):
                    raise InvalidConfig(
                        f"1-CTA operand prologues require block_n in (8, 16, 32, 64, 128, 256) (got {v_bn})"
                    )
            if (
                state.prologue_raw_mode == "compact_tma"
                and state.prologue_is_mn_major
                and state.prologue_raw_itemsize == 1
            ):
                v_mma_bn = 256 if (v_bn == 512 and v_is_two_cta) else v_bn
                side_axis = 0 if state.prologue_side == "A" else 1
                side_dim = v_bm if side_axis == 0 else v_mma_bn
                cta_mn = side_dim // (2 if v_is_two_cta else 1)
                if cta_mn % 16 != 0:
                    want_side = 16 * (2 if v_is_two_cta else 1)
                    if fix_invalid:
                        if _set_block(side_axis, want_side):
                            if side_axis == 0:
                                v_bm = want_side
                            else:
                                v_bn = want_side
                    elif _axis_tunable(side_axis):
                        raise InvalidConfig(
                            "1-byte MN-major compact_tma operand prologue requires "
                            f"per-CTA tile extent divisible by 16 (got {cta_mn})"
                        )
            if not state.prologue_fixed_k and not state.prologue_paired_k:
                k_div_ok = (
                    state.prologue_raw_mode == "tma_shifted"
                    or v_k_dim is None
                    or v_k_dim % v_bk == 0
                )
                if v_bk not in (64, 128) or not k_div_ok:
                    if fix_invalid:
                        cand_bks = (64, 128) if v_bk <= 64 else (128, 64)
                        repaired_bk = False
                        for cand_bk in cand_bks:
                            if (
                                state.prologue_raw_mode != "tma_shifted"
                                and v_k_dim is not None
                                and v_k_dim % cand_bk != 0
                            ):
                                continue
                            if _set_block(2, cand_bk):
                                v_bk = cand_bk
                                repaired_bk = True
                                break
                        if not repaired_bk:
                            if "flat" in state.allowed_pid_types:
                                _fallback_to_flat()
                                return
                            raise InvalidConfig(
                                f"operand prologues require block_k in (64, 128) (got {v_bk})"
                            )
                    elif _axis_tunable(2):
                        raise InvalidConfig(
                            f"operand prologues require block_k in (64, 128) dividing K (got block_k={v_bk}, K={v_k_dim})"
                        )
        view = facts._matmul_config_view(state, config)

    raw_a_source = config.get(TCGEN05_A_SOURCE_CONFIG_KEY)
    use_tmem_a = False
    if raw_a_source == TCGEN05_A_SOURCE_TMEM:
        bm_t: object = None
        bn_t: object = None
        bk_t: object = None
        cm_t: object = None
        cn_t: object = None
        if view is not None and state.matmul_input_dtype is not None:
            blocks_t, mi_t, ni_t, ki_t = view
            bm_t, bn_t, bk_t = blocks_t[mi_t], blocks_t[ni_t], blocks_t[ki_t]
            cm_t = config.get("tcgen05_cluster_m", 1)
            cn_t = config.get("tcgen05_cluster_n", 1)
            if (
                isinstance(bm_t, int)
                and isinstance(bn_t, int)
                and isinstance(bk_t, int)
                and isinstance(cm_t, int)
                and isinstance(cn_t, int)
            ):
                if cm_t == 1 and bm_t == 128 and cn_t != 1 and fix_invalid:
                    cn_t = 1
                    if "tcgen05_cluster_n" in config:
                        config["tcgen05_cluster_n"] = 1
                use_tmem_a = _tmem_a_admitted_for_state(
                    state,
                    config,
                    a_source=raw_a_source,
                    bm=bm_t,
                    bn=bn_t,
                    bk=bk_t,
                    cm=cm_t,
                    cn=cn_t,
                )
        if not use_tmem_a:
            if fix_invalid:
                config[TCGEN05_A_SOURCE_CONFIG_KEY] = TCGEN05_A_SOURCE_SMEM
                if config.get("cute_min_blocks_per_mp") == 2:
                    config["cute_min_blocks_per_mp"] = 0
            else:
                raise InvalidConfig(
                    "tcgen05_a_source='tmem' is not admitted for this shape/config"
                )
        elif (
            not (
                (
                    state.prologue_raw_mode == "compact_tma"
                    and state.prologue_is_mn_major
                    and state.prologue_raw_itemsize == 1
                    and not state.prologue_is_packed_int4
                )
                or state.is_i4_tmem_compact
            )
            and TCGEN05_PROLOGUE_XFORM_WARPS_CONFIG_KEY in config
            and config[TCGEN05_PROLOGUE_XFORM_WARPS_CONFIG_KEY] != 4
        ):
            if fix_invalid:
                config[TCGEN05_PROLOGUE_XFORM_WARPS_CONFIG_KEY] = 4
            else:
                raise InvalidConfig(
                    "tcgen05_a_source='tmem' requires tcgen05_prologue_xform_warps=4"
                )
        if config.get("cute_min_blocks_per_mp") == 2:
            ab_req = config.get("tcgen05_ab_stages")
            xw_req = config.get(TCGEN05_PROLOGUE_XFORM_WARPS_CONFIG_KEY, 4)
            sp_2cta = config.get(TCGEN05_SPLIT_K_CONFIG_KEY, 1)
            acc_2cta = config.get("tcgen05_acc_stages", 2)
            ab_2cta_cap = (
                smem.max_ab_stages_that_fit(
                    state,
                    bm=bm_t,
                    bn=bn_t,
                    bk=bk_t,
                    cluster_m=cm_t,
                    a_source_tmem=True,
                    c_stages=(
                        c_st
                        if isinstance(c_st := config.get("tcgen05_c_stages", 2), int)
                        else 2
                    ),
                    ctas_per_sm=2,
                )
                if (
                    view is not None
                    and isinstance(bm_t, int)
                    and isinstance(bn_t, int)
                    and isinstance(bk_t, int)
                    and isinstance(cm_t, int)
                )
                else 0
            )
            two_cta_ok = (
                view is not None
                and state.matmul_input_dtype is not None
                and isinstance(cm_t, int)
                and isinstance(cn_t, int)
                and isinstance(bk_t, int)
                and isinstance(bn_t, int)
                and isinstance(xw_req, int)
                and isinstance(acc_2cta, int)
                and isinstance(sp_2cta, int)
                and isinstance(ab_req, int)
                and tcgen05_tmem_a_two_cta_per_sm_admitted(
                    a_source_tmem=True,
                    cluster_m=cm_t,
                    cluster_n=cn_t,
                    xform_warps=xw_req,
                    bk=bk_t,
                    bn=bn_t,
                    acc_stages=acc_2cta,
                    input_dtype_bytes=state.matmul_input_dtype.itemsize,
                    split_k=sp_2cta,
                    ab_stages=ab_req,
                    ab_stages_2cta_cap=ab_2cta_cap,
                )
            )
            if not two_cta_ok:
                if fix_invalid:
                    repaired_acc = (
                        1
                        if (
                            isinstance(bn_t, int)
                            and isinstance(acc_2cta, int)
                            and acc_2cta * bn_t > TCGEN05_TMEM_A_TWO_CTA_ACC_COLS
                            and bn_t <= TCGEN05_TMEM_A_TWO_CTA_ACC_COLS
                        )
                        else acc_2cta
                    )
                    repaired_ab = (
                        min(ab_req, ab_2cta_cap)
                        if isinstance(ab_req, int)
                        else ab_2cta_cap
                    )
                    acc1_tmem_ok = True
                    if (
                        repaired_acc != acc_2cta
                        and isinstance(bm_t, int)
                        and isinstance(bn_t, int)
                        and isinstance(bk_t, int)
                        and isinstance(cm_t, int)
                        and isinstance(cn_t, int)
                    ):
                        cfg_acc1 = dict(config, tcgen05_acc_stages=repaired_acc)
                        acc1_tmem_ok = _tmem_a_admitted_for_state(
                            state,
                            cfg_acc1,
                            a_source=raw_a_source,
                            bm=bm_t,
                            bn=bn_t,
                            bk=bk_t,
                            cm=cm_t,
                            cn=cn_t,
                        )
                    can_repair_2cta = (
                        acc1_tmem_ok
                        and view is not None
                        and isinstance(cm_t, int)
                        and isinstance(cn_t, int)
                        and isinstance(bk_t, int)
                        and isinstance(bn_t, int)
                        and isinstance(repaired_acc, int)
                        and isinstance(sp_2cta, int)
                        and state.matmul_input_dtype is not None
                        and tcgen05_tmem_a_two_cta_per_sm_admitted(
                            a_source_tmem=True,
                            cluster_m=cm_t,
                            cluster_n=cn_t,
                            xform_warps=4,
                            bk=bk_t,
                            bn=bn_t,
                            acc_stages=repaired_acc,
                            input_dtype_bytes=state.matmul_input_dtype.itemsize,
                            split_k=sp_2cta,
                            ab_stages=repaired_ab,
                            ab_stages_2cta_cap=ab_2cta_cap,
                        )
                    )
                    if can_repair_2cta:
                        config[TCGEN05_PROLOGUE_XFORM_WARPS_CONFIG_KEY] = 4
                        if repaired_acc != acc_2cta:
                            config["tcgen05_acc_stages"] = repaired_acc
                        if isinstance(ab_req, int) and ab_req > ab_2cta_cap:
                            config["tcgen05_ab_stages"] = ab_2cta_cap
                    else:
                        config["cute_min_blocks_per_mp"] = 0
                else:
                    raise InvalidConfig(
                        "cute_min_blocks_per_mp=2 on TMEM-A requires cluster_m=1, "
                        "cluster_n=1, split_k=1, xform_warps=4, "
                        f"acc_stages*bn<={TCGEN05_TMEM_A_TWO_CTA_ACC_COLS}, "
                        "and ab_stages fitting half SMEM capacity"
                    )
    elif raw_a_source is not None and raw_a_source not in TCGEN05_A_SOURCE_CHOICES:
        if fix_invalid:
            config[TCGEN05_A_SOURCE_CONFIG_KEY] = TCGEN05_A_SOURCE_SMEM
        else:
            raise InvalidConfig(
                f"{TCGEN05_A_SOURCE_CONFIG_KEY} must be in "
                f"{TCGEN05_A_SOURCE_CHOICES} (got {raw_a_source!r})"
            )
    if (
        config.get("cute_min_blocks_per_mp") == 2
        and config.get(TCGEN05_A_SOURCE_CONFIG_KEY) != TCGEN05_A_SOURCE_TMEM
    ):
        if fix_invalid:
            config["cute_min_blocks_per_mp"] = 0
        else:
            raise InvalidConfig(
                "cute_min_blocks_per_mp=2 on operand prologues requires "
                "tcgen05_a_source='tmem'"
            )

    fixed_knobs: list[tuple[str, object]] = [
        ("tcgen05_epi_warp_groups", 1),
        ("tcgen05_warp_spec_store_warps", 0),
        ("tcgen05_warp_spec_c_input_warps", 0),
        ("tcgen05_warp_spec_epi_load_warps", 0),
        ("tcgen05_warp_spec_ab_load_warps", 1),
        ("tcgen05_flat_role_coordinates", False),
        ("tcgen05_ab_startup_prefill", False),
        (TCGEN05_C_STORE_MODE_CONFIG_KEY, TCGEN05_C_STORE_MODE_NORMAL),
        (TILE_N_KEY, 0),
    ]
    is_mn8_tmem_a = (
        use_tmem_a
        and state.prologue_raw_mode == "compact_tma"
        and state.prologue_is_mn_major
        and state.prologue_raw_itemsize == 1
        and not state.prologue_is_packed_int4
    )
    tmem_a_cluster_split_k = (
        use_tmem_a
        and state.swap_ab
        and config.get("tcgen05_cluster_m", 1) == 1
        and tcgen05_cluster_split_k_one_cta(config)
    )
    two_cta_split_k_ok = False
    if (
        config.get("tcgen05_cluster_m", 1) == 2
        and not use_tmem_a
        and config.get(TCGEN05_SPLIT_K_CLUSTER_CONFIG_KEY) is not True
        and not state.prologue_paired_k
        and state.prologue_raw_mode not in ("row_gather", "tma_shifted")
        and view is not None
        and state.matmul_compile_time_static_extents is not None
    ):
        blocks_sk, mi_sk, ni_sk, _ = view
        bm_sk, bn_sk = blocks_sk[mi_sk], blocks_sk[ni_sk]
        m_ext_sk, n_ext_sk = (
            state.matmul_compile_time_static_extents[0],
            state.matmul_compile_time_static_extents[1],
        )
        two_cta_split_k_ok = (
            isinstance(bm_sk, int)
            and isinstance(bn_sk, int)
            and isinstance(m_ext_sk, int)
            and isinstance(n_ext_sk, int)
            and bm_sk > 0
            and bn_sk > 0
            and bn_sk != 512
            and m_ext_sk % bm_sk == 0
            and n_ext_sk % bn_sk == 0
        )
    if (
        state.prologue_is_batched
        or state.a_side_k_reduction
        or (
            use_tmem_a
            and not tmem_a_cluster_split_k
            and not (is_mn8_tmem_a and tcgen05_cluster_split_k_one_cta(config))
        )
        or (config.get("tcgen05_cluster_m", 1) != 1 and not two_cta_split_k_ok)
        or config.get("tcgen05_cluster_n", 1) != 1
        or config.get("tcgen05_strategy", "role_local_monolithic")
        != "role_local_monolithic"
    ):
        fixed_knobs.append((TCGEN05_SPLIT_K_CONFIG_KEY, 1))
    if not (state.a_side_k_reduction and not use_tmem_a):
        fixed_knobs.append(("tcgen05_fallback_cluster", False))
    if state.a_side_k_reduction:
        if use_tmem_a or not state.a_side_k_reduction_with_prologue:
            fixed_knobs.append((TCGEN05_PROLOGUE_XFORM_WARPS_CONFIG_KEY, 4))
        epi_m_ov = config.get("tcgen05_layout_overrides_epi_tile_m")
        if epi_m_ov not in (None, 128):
            if fix_invalid:
                config["tcgen05_layout_overrides_epi_tile_m"] = None
            else:
                raise InvalidConfig(
                    f"side K-reduction requires tcgen05_layout_overrides_epi_tile_m in (None, 128) (got {epi_m_ov!r})"
                )
    for k, want in fixed_knobs:
        cur = config.get(k)
        if cur is not None and cur != want:
            if fix_invalid:
                config[k] = want
            else:
                raise InvalidConfig(
                    f"operand prologues require {k}={want!r} (got {cur!r})"
                )
    if config.get(TCGEN05_A_SIDE_K_STATS_CACHE_CONFIG_KEY) is True:
        ext_sc = state.matmul_compile_time_static_extents
        n_ext_sc = (
            ext_sc[1] if ext_sc is not None and isinstance(ext_sc[1], int) else None
        )
        bm_sc = (
            cast("int", view[0][view[1]])
            if view is not None and isinstance(view[0][view[1]], int)
            else None
        )
        bn_sc = (
            cast("int", view[0][view[2]])
            if view is not None and isinstance(view[0][view[2]], int)
            else None
        )
        cm_sc = config.get("tcgen05_cluster_m", 1)
        mma_bm_sc = 256 if cm_sc == 2 else 128
        stats_cache_ok = (
            surface.side_k_stats_cache_search_enabled(state)
            and not use_tmem_a
            and config.get(TCGEN05_PROLOGUE_XFORM_WARPS_CONFIG_KEY, 4) == 4
            and config.get(TCGEN05_SPLIT_K_CONFIG_KEY, 1) == 1
            and config.get("tcgen05_cluster_n", 1) in (1, 2)
            and bm_sc == mma_bm_sc
            and bn_sc is not None
            and n_ext_sc is not None
            and n_ext_sc > bn_sc
        )
        if not stats_cache_ok:
            if fix_invalid:
                config[TCGEN05_A_SIDE_K_STATS_CACHE_CONFIG_KEY] = False
            else:
                raise InvalidConfig(
                    f"{TCGEN05_A_SIDE_K_STATS_CACHE_CONFIG_KEY}=True requires a "
                    "read-only SMEM side K-reduction with 4 transform warps, "
                    "no split-K, and multiple N tiles"
                )
    xw_choices = (
        (4,)
        if state.prologue_raw_mode in ("row_gather", "tma_shifted")
        else TCGEN05_PROLOGUE_XFORM_WARPS_CHOICES
    )
    xw = config.get(TCGEN05_PROLOGUE_XFORM_WARPS_CONFIG_KEY)
    if xw is None:
        if fix_invalid:
            config[TCGEN05_PROLOGUE_XFORM_WARPS_CONFIG_KEY] = 4
    elif xw not in xw_choices:
        if fix_invalid:
            config[TCGEN05_PROLOGUE_XFORM_WARPS_CONFIG_KEY] = 4
        else:
            raise InvalidConfig(
                f"{TCGEN05_PROLOGUE_XFORM_WARPS_CONFIG_KEY} must be in "
                f"{xw_choices} (got {xw!r})"
            )
    if view is not None:
        blocks, mi, ni, ki = view
        bm, bn, bk = blocks[mi], blocks[ni], blocks[ki]
        cm = config.get("tcgen05_cluster_m", 1)
        cn = config.get("tcgen05_cluster_n", 1)
        if state.a_side_k_reduction and isinstance(bm, int) and isinstance(cm, int):
            raw_bs = config.get("block_sizes")
            m_tunable = isinstance(raw_bs, list) and mi < len(raw_bs)
            ext_sk = state.matmul_compile_time_static_extents
            m_dim_sk = (
                ext_sk[0]
                if (ext_sk is not None and isinstance(ext_sk[0], int))
                else None
            )
            # Match ``_tcgen05_side_k_reduction_planned``: side-K requires
            # ``(cluster_m=2, bm=256)`` or ``(cluster_m=1, bm=128)``.
            # Partial-M / non-128-multiple M shapes require 2-CTA ``bm=256``
            # (``tcgen05_role_local_m_edge_tma`` + clipped TMA store); only
            # exact ``m_dim == 128`` demotes to 1-CTA ``bm=128``.
            m_needs_two_cta_edge = m_dim_sk is not None and m_dim_sk % 128 != 0
            if m_needs_two_cta_edge and cm != 2:
                if fix_invalid:
                    config["tcgen05_cluster_m"] = 2
                    cm = 2
                elif m_tunable:
                    raise InvalidConfig(
                        "side K-reduction on non-128-multiple M requires tcgen05_cluster_m=2 and block_m=256"
                    )
            elif (
                not m_needs_two_cta_edge
                and cm == 2
                and ((m_dim_sk is not None and m_dim_sk < 256) or bm == 128)
            ):
                if fix_invalid:
                    config["tcgen05_cluster_m"] = 1
                    cm = 1
                    if config.get("tcgen05_cta_group") == "two":
                        config["tcgen05_cta_group"] = "auto"
                    if config.get("tcgen05_cluster_n", 1) != 1:
                        config["tcgen05_cluster_n"] = 1
                        cn = 1
                elif m_tunable:
                    raise InvalidConfig(
                        f"side K-reduction at cluster_m=2 requires block_m=256 (got {bm})"
                    )
            elif cm == 1 and bm == 256 and (m_dim_sk is None or m_dim_sk >= 256):
                if fix_invalid:
                    config["tcgen05_cluster_m"] = 2
                    cm = 2
                elif m_tunable:
                    raise InvalidConfig(
                        f"side K-reduction at cluster_m=1 requires block_m=128 (got {bm})"
                    )
            want_bm = 256 if cm == 2 else 128
            if bm != want_bm and m_tunable:
                if fix_invalid and isinstance(raw_bs, list):
                    bs = list(cast("list[object]", raw_bs))
                    bs[mi] = want_bm
                    config["block_sizes"] = bs
                    bm = want_bm
                else:
                    raise InvalidConfig(
                        f"side K-reduction requires block_m={want_bm} at cluster_m={cm} (got {bm})"
                    )
            if not use_tmem_a and cn != 1:
                n_dim_sk = (
                    ext_sk[1]
                    if (ext_sk is not None and isinstance(ext_sk[1], int))
                    else None
                )
                smem_cn2_ok = (
                    cm == 2
                    and cn == 2
                    and isinstance(bn, int)
                    and m_dim_sk is not None
                    and n_dim_sk is not None
                    and m_dim_sk % bm == 0
                    and n_dim_sk % (bn * cn) == 0
                    and not state.prologue_paired_k
                    and state.prologue_side != "AB"
                    and (
                        not state.a_side_k_reduction_with_prologue
                        or (
                            state.prologue_side == "A"
                            and state.prologue_raw_mode == "inplace"
                            and not state.prologue_is_packed_int4
                            and all(m == "sw128" for m in state.prologue_side_2d_modes)
                        )
                    )
                )
                if not smem_cn2_ok:
                    if fix_invalid:
                        config["tcgen05_cluster_n"] = 1
                        cn = 1
                        if config.get(TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY) is True:
                            config[TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY] = False
                    else:
                        raise InvalidConfig(
                            f"SMEM side K-reduction at cluster_n={cn!r} requires "
                            "cluster_m=2, cluster_n=2, whole M tiles, and even "
                            "N-tile pairs"
                        )
            if m_dim_sk is not None and m_dim_sk % bm != 0:
                if (
                    config.get(TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY)
                    == TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
                ):
                    if fix_invalid:
                        config[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = (
                            TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT
                        )
                    else:
                        raise InvalidConfig(
                            "side K-reduction with partial-M tiles requires "
                            f"{TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY}="
                            f"{TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT!r}"
                        )
                if cn == 2 and config.get("tcgen05_l2_swizzle_size", 1) != 1:
                    if fix_invalid:
                        config["tcgen05_l2_swizzle_size"] = 1
                    else:
                        raise InvalidConfig(
                            "side K-reduction with partial-M tiles and tcgen05_cluster_n=2 requires tcgen05_l2_swizzle_size=1"
                        )
        if isinstance(bn, int) and bn == 512:
            allow_bn512 = _prologue_wide_n_allowed(state, config, bm=bm, bn=bn, bk=bk)
            if allow_bn512:
                if "tcgen05_acc_stages" in config and config["tcgen05_acc_stages"] != 2:
                    if fix_invalid:
                        config["tcgen05_acc_stages"] = 2
                    else:
                        raise InvalidConfig(
                            "wide_n=2 (block_n=512) operand prologue requires tcgen05_acc_stages=2"
                        )
            elif fix_invalid:
                if _set_block(1, 256):
                    bn = 256
            else:
                raise InvalidConfig(
                    "block_n=512 operand prologue requires 2-CTA side-A with cluster_n=1 (N >= 512 divisible by 256) or cooperative cluster_n=2 (bk=64, N >= 1024 divisible by 1024)"
                )
        ab = config.get("tcgen05_ab_stages")
        if (
            isinstance(bm, int)
            and isinstance(bn, int)
            and isinstance(bk, int)
            and isinstance(cm, int)
            and isinstance(cn, int)
            and isinstance(ab, int)
        ):
            raw_cs = config.get("tcgen05_c_stages")
            cs = (
                raw_cs
                if (
                    isinstance(raw_cs, int)
                    and not isinstance(raw_cs, bool)
                    and raw_cs > 0
                )
                else 2
            )
            raw_epi_n = config.get(TCGEN05_EPI_SUBTILE_N_CONFIG_KEY)
            configured_epi_n = (
                raw_epi_n
                if (isinstance(raw_epi_n, int) and not isinstance(raw_epi_n, bool))
                else None
            )
            epi_layout_override = config.get(
                TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY,
                Tcgen05LayoutStrategy.DEFAULT.value,
            ) != Tcgen05LayoutStrategy.DEFAULT.value or any(
                config.get(k) is not None for k in TCGEN05_LAYOUT_OVERRIDES_KEYS
            )

            def _stage_cap(
                cur_bm: int,
                cur_bn: int,
                cur_bk: int,
                cur_cm: int,
                cur_cn: int,
                cur_cs: int = cs,
            ) -> int:
                eff_bk = cur_bk * 2 if state.prologue_paired_k else cur_bk
                return smem.max_ab_stages_that_fit(
                    state,
                    bm=cur_bm,
                    bn=cur_bn,
                    bk=eff_bk,
                    cluster_m=cur_cm,
                    cluster_n=cur_cn,
                    split_k_cluster_splits=_prologue_split_k_cluster_splits(
                        state, config
                    ),
                    a_source_tmem=use_tmem_a,
                    c_stages=cur_cs,
                    configured_epi_subtile_n=configured_epi_n,
                    epi_layout_override=epi_layout_override,
                )

            cur_bm = bm
            orig_bn = bn
            orig_bk = bk
            cur_cm = cm
            cur_cn = cn
            cap = _stage_cap(cur_bm, bn, bk, cur_cm, cur_cn)
            if cap < 2 and fix_invalid:
                if isinstance(config.get("block_sizes"), list):
                    if bn == 512 and _set_block(1, 256):
                        bn = 256
                        cap = _stage_cap(cur_bm, bn, bk, cur_cm, cur_cn)
                    if (
                        cap < 2
                        and bk > 64
                        and not state.prologue_fixed_k
                        and not state.prologue_paired_k
                        and _set_block(2, 64)
                    ):
                        bk = 64
                        cap = _stage_cap(cur_bm, bn, bk, cur_cm, cur_cn)
                    if cap < 2 and bn > 128 and _set_block(1, 128):
                        bn = 128
                        cap = _stage_cap(cur_bm, bn, bk, cur_cm, cur_cn)
                    if cap < 2 and cur_bm == 256 and _set_block(0, 128):
                        cur_bm = 128
                        _demote_to_one_cta()
                        cur_cm = 1
                        cur_cn = 1
                        cap = _stage_cap(cur_bm, bn, bk, cur_cm, cur_cn)
                # Re-verify TMEM-A if tile shrink changed bm/bn/bk/cluster so
                # repair never leaves a TMEM-A SMEM budget on a tile codegen refuses.
                if use_tmem_a and (
                    cur_bm != bm
                    or bn != orig_bn
                    or bk != orig_bk
                    or cur_cm != cm
                    or cur_cn != cn
                ):
                    if not _tmem_a_admitted_for_state(
                        state,
                        config,
                        a_source=TCGEN05_A_SOURCE_TMEM,
                        bm=cur_bm,
                        bn=bn,
                        bk=bk,
                        cm=cur_cm,
                        cn=cur_cn,
                    ):
                        use_tmem_a = False
                        config[TCGEN05_A_SOURCE_CONFIG_KEY] = TCGEN05_A_SOURCE_SMEM
                        cap = _stage_cap(cur_bm, bn, bk, cur_cm, cur_cn)
                if cap < 2:
                    if "flat" in state.allowed_pid_types:
                        _fallback_to_flat()
                        return
                    raise InvalidConfig(
                        f"operand prologues require tcgen05_ab_stages >= 2 (SMEM fits only {cap})"
                    )
            if ab < 2:
                if fix_invalid:
                    config["tcgen05_ab_stages"] = 2
                    ab = 2
                else:
                    raise InvalidConfig(
                        f"operand prologues require tcgen05_ab_stages >= 2 (got {ab})"
                    )
            if cap < 2:
                raise InvalidConfig(
                    f"operand prologues require tcgen05_ab_stages >= 2 (SMEM fits only {cap})"
                )
            if ab > cap:
                if fix_invalid:
                    # Prefer demoting c_stages (3 or 4) -> 2 when that frees the
                    # extra SMEM needed to keep the deeper AB ring (e.g.
                    # 256x256 residual prologues fit ab=4, c=2 at 219 KiB but
                    # overflow SMEM at ab=4, c=3/4).
                    if cs > 2:
                        cap_c2 = _stage_cap(cur_bm, bn, bk, cur_cm, cur_cn, cur_cs=2)
                        if cap_c2 > cap:
                            config["tcgen05_c_stages"] = 2
                            cap = cap_c2
                    if ab > cap:
                        config["tcgen05_ab_stages"] = cap
                else:
                    raise InvalidConfig(
                        f"tcgen05_ab_stages={ab} exceeds prologue SMEM cap {cap}"
                    )


def normalize_pre_pid_type(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    reserved_sms_key = TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY
    if reserved_sms_key in config and not state.search_enabled:
        if fix_invalid:
            config.pop(reserved_sms_key, None)
        else:
            raise InvalidConfig(
                f"{reserved_sms_key} is only supported for tcgen05-enabled "
                "CuTe matmul kernels" + state.epilogue_decline_note()
            )
    optional_fragments = surface.optional_fragments(state)
    optional_search_fragments = surface.optional_fragments(state, for_search=True)
    if state.search_enabled:
        _normalize_member_group(state, config, fix_invalid=fix_invalid)
        _normalize_k_parts(state, config, fix_invalid=fix_invalid)
        _normalize_swap_ab_clusters(state, config, fix_invalid=fix_invalid)
        _normalize_swap_ab_knob(state, config, fix_invalid=fix_invalid)
        for key, fragment in optional_fragments.items():
            if key in config:
                if key == "tcgen05_ab_stages" and (
                    smem._grouped_dynamic_deep_config_matches(config)
                    or smem._grouped_worklist_nm_ab_config_matches(
                        state,
                        # A sampled neighbour is judged on the tile the
                        # search projects it onto, as its ring is below
                        # (``_validate_direct_entry_ab_stage_envelope``): a
                        # ring deeper than the sampled range (a compiler
                        # seed's) otherwise made every neighbour of its
                        # worklist an invalid config.
                        _grouped_worklist_search_projection(state, config)
                        if fix_invalid
                        else config,
                        config[key],
                    )
                ):
                    config[key] = int(cast("Any", config[key]))
                else:
                    value = config[key]
                    if (
                        fix_invalid
                        and key == "tcgen05_ab_stages"
                        and isinstance(fragment, IntegerFragment)
                        and type(value) is int
                        and value > fragment.high
                    ):
                        # A compiler seed's ring, deeper than the sampled
                        # range, on a neighbour that moved a knob the depth
                        # depends on (the width, the C ring, the
                        # descriptors, the orientation): its worklist no
                        # longer admits the depth. The deepest sampled ring
                        # instead, which the envelope below clamps to what
                        # the moved worklist fits; as an invalid config the
                        # search dropped the neighbour.
                        value = fragment.high
                    config[key] = surface._validate_optional_fragment_value(
                        key, fragment, value
                    )
            elif key in optional_search_fragments:
                if key == TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY:
                    # An omitted user-config means "no FFI promotion
                    # requested" — fill from the validation surface
                    # so the non-seed envelope and promotion gates
                    # that key off ``config.get(...) is True`` stay
                    # consistent.
                    config[key] = optional_fragments[key].default()
                else:
                    config[key] = optional_search_fragments[key].default()
        _normalize_grouped_ab_tile_k(
            state, config, fix_invalid=fix_invalid, sampled=fix_invalid
        )
        _normalize_grouped_d_shift(
            state, config, fix_invalid=fix_invalid, sampled=fix_invalid
        )
        _normalize_grouped_balanced_workers(
            state, config, fix_invalid=fix_invalid, sampled=fix_invalid
        )
        _normalize_grouped_prefix_adaptive_n(
            state, config, fix_invalid=fix_invalid, sampled=fix_invalid
        )
        _normalize_grouped_panel_adaptation(state, config, fix_invalid=fix_invalid)
        _clamp_l2_swizzle_size_to_shape(state, config)
        _normalize_grouped_mixed_rows(state, config, fix_invalid=fix_invalid)
        _normalize_region_merge(state, config, fix_invalid=fix_invalid)
        _normalize_region_aligned_n(state, config, fix_invalid=fix_invalid)
        _normalize_region_m_pair(state, config, fix_invalid=fix_invalid)
        _validate_cta_group_config(state, config, fix_invalid=fix_invalid)
        _normalize_prologue_config(state, config, fix_invalid=fix_invalid)
        # Search-only repair matching ``cute_mma.py``: an 8-column K-major B
        # TMA stage of 32-byte rows cannot fold into a single TMA box, so widen
        # ``bk`` (or ``bn``) during ``fix_invalid=True`` repair while leaving
        # explicit ``fix_invalid=False`` configs to ``cute_mma.py``'s exact
        # TMA-B admission and refusal check (so scalar/universal configs keep
        # compiling unchanged).
        if (
            fix_invalid
            and config.get(WARP_MMA_FAMILY_KEY) != MATMUL_FAMILY_WARP_MMA
            and state.matmul_input_dtype is not None
            and (
                state.matmul_input_dtype is not torch.float32
                or config.get("epilogue_subtile") in (None, 1)
            )
            and state.matmul_rhs_k_major_tma_b
            and state.matmul_block_ids is not None
        ):
            raw_blocks = config.get("block_sizes")
            if isinstance(raw_blocks, list):
                _m_bid, n_bid, k_bid = state.matmul_block_ids
                _m_fixed, n_fixed, k_fixed = state.matmul_fixed_block_sizes
                n_idx = facts._config_block_index(state, n_bid)
                k_idx = facts._config_block_index(state, k_bid)
                bn_val = (
                    raw_blocks[n_idx]
                    if n_idx is not None and n_idx < len(raw_blocks)
                    else n_fixed
                )
                bk_val = (
                    raw_blocks[k_idx]
                    if k_idx is not None and k_idx < len(raw_blocks)
                    else k_fixed
                )
                if (
                    type(bn_val) is int
                    and bn_val == 8
                    and type(bk_val) is int
                    and bk_val * state.matmul_input_dtype.itemsize == 32
                ):
                    min_bk = 64 // state.matmul_input_dtype.itemsize
                    specs = state.config_spec.block_sizes
                    if (
                        k_idx is not None
                        and k_idx < len(raw_blocks)
                        and min_bk <= specs[k_idx].max_size
                    ):
                        raw_blocks[k_idx] = min_bk
                    elif (
                        n_idx is not None
                        and n_idx < len(raw_blocks)
                        and specs[n_idx].max_size >= 16
                    ):
                        raw_blocks[n_idx] = 16
        if state.dual_b_count > 1:
            c_stages_val = config.get("tcgen05_c_stages")
            if type(c_stages_val) is int and c_stages_val > 2:
                if (
                    c_stages_val != TCGEN05_RESIDUAL_FULL_TILE_DEEP_C_STAGES
                    or not _dual_b_deep_c_stages_supported(state, config)
                ):
                    if fix_invalid:
                        config["tcgen05_c_stages"] = 2
                    else:
                        raise InvalidConfig(
                            "tcgen05_c_stages > 2 is not supported for this dual-B "
                            "config (pre-activation stores, swap_ab, bm < 128, "
                            "2-CTA bm=128, or exceeding the SMEM budget)"
                        )
        _normalize_region_launches(state, config, fix_invalid=fix_invalid)
        _check_region_merge(state, config, fix_invalid=fix_invalid)
        _normalize_region_split_k(state, config, fix_invalid=fix_invalid)
        if (
            state.materialized_matmul_block_ids
            and config.get(TILE_N_KEY, 0) != 0
            and config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is not True
        ):
            # The repairs above turned the merged launch off: its aligned
            # width goes with it, and the launches' rings are judged again
            # on the power-of-two tile (a strict pass raised instead).
            config[TILE_N_KEY] = 0
            _validate_cta_group_config(state, config, fix_invalid=True)
            _normalize_region_launches(state, config, fix_invalid=True)
        _clamp_flat_region_overshoot(state, config, fix_invalid=fix_invalid)
        _validate_direct_entry_ab_stage_envelope(state, config, fix_invalid=fix_invalid)
    else:
        _normalize_region_launches(state, config, fix_invalid=fix_invalid)
        for key, fragment in optional_fragments.items():
            if key not in config:
                continue
            # Cross-shape config reuse (``Kernel.configs`` pinning, the
            # autotune cache) legitimately carries default-valued tcgen05
            # keys tuned on a tcgen05-capable bind onto binds that are not
            # (e.g. a unit-sized M); inert defaults are dropped. Values
            # that encode a real tcgen05 strategy still fail loudly — the
            # config cannot be honored and silently changing strategy
            # could mask a miscompute.
            if fix_invalid or config[key] == fragment.default():
                config.pop(key, None)
            else:
                raise InvalidConfig(
                    f"{key} is only supported for tcgen05-enabled CuTe matmul kernels"
                    + state.epilogue_decline_note()
                )

    strategy_validation_fragments = surface.strategy_validation_fragments(state)
    if not state.search_enabled:
        for key in (
            *strategy_validation_fragments.keys(),
            *TCGEN05_LAYOUT_OVERRIDES_KEYS,
        ):
            if key not in config:
                continue
            strategy_fragment = strategy_validation_fragments.get(key)
            default_value: object = (
                strategy_fragment.default()
                if strategy_fragment is not None
                # The layout-override keys have no fragment here; ``None``
                # is their inert value.
                else None
            )
            if (
                key == TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY
                and mma_support.get_cute_mma_support().tcgen05_f16bf16
            ):
                # Inert: what the schedule implies. The default of another shape
                # names it. A target without the tensor cores refuses it: the
                # ahead-of-time config of a GPU that has them gives way there.
                default_value = surface.strategy_field_default(
                    key, pid_type=config.get("pid_type")
                )
            if fix_invalid or config[key] == default_value:
                config.pop(key, None)
            else:
                raise InvalidConfig(
                    f"{key} is only supported for tcgen05-enabled CuTe matmul kernels"
                    + state.epilogue_decline_note()
                )

    _validate_enum_config(
        state,
        config,
        TCGEN05_C_ACQUIRE_PLACEMENT_CONFIG_KEY,
        TCGEN05_C_ACQUIRE_PLACEMENTS,
        fix_invalid=fix_invalid,
    )
    _validate_enum_config(
        state,
        config,
        TCGEN05_ACC_WAIT_PLACEMENT_CONFIG_KEY,
        TCGEN05_ACC_WAIT_PLACEMENTS,
        fix_invalid=fix_invalid,
    )
    _validate_enum_config(
        state,
        config,
        TCGEN05_EPI_SUBTILE_LOOP_CONFIG_KEY,
        TCGEN05_EPI_SUBTILE_LOOPS,
        fix_invalid=fix_invalid,
    )
    _validate_enum_config(
        state,
        config,
        TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY,
        TCGEN05_AUX_LOAD_PLACEMENTS,
        fix_invalid=fix_invalid,
    )
    aux_load_placement = config.get(TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY)
    if (
        aux_load_placement == TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
        and not state.aux_kernel_detected
    ):
        # No auxiliary loads anywhere: the placement is never offered to
        # this kernel's search (``optional_fragments``), so an explicit or
        # recorded ``pre_acc_wait`` is a config error under both
        # normalization modes, not a sample to repair.
        raise InvalidConfig(
            f"invalid {TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY}="
            f"{TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT!r}: the kernel has "
            "no per-subtile auxiliary loads to place"
        )
    if (
        aux_load_placement == TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
        and not pre_acc_wait_admissible(state, config)
    ):
        # Some store chain has no per-subtile auxiliary loads and no
        # shared fanout merges it with one that has: the store lowering
        # refuses the placement at that store. The search offers the
        # placement here (the fanout can admit it), so a sampled one is
        # repaired to the default; an explicit one is refused here rather
        # than after a compile.
        if fix_invalid:
            config[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = (
                TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT
            )
            aux_load_placement = TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT
        else:
            raise InvalidConfig(
                f"invalid {TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY}="
                f"{TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT!r}: "
                + (
                    "a 128-row CTA pair beside a column-major output loads "
                    "its rows after the accumulator wait"
                    if pre_acc_wait_column_major_half_pair(state, config)
                    else "a store of the kernel has no per-subtile auxiliary "
                    "loads to place (every store chain must load an "
                    f"auxiliary operand, or {FANOUT_CONFIG_KEY}='shared' "
                    "must merge the chains)"
                )
            )
    hoist = config.get(TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY, False)
    if hoist is not False and hoist is not True:
        if fix_invalid:
            config[TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY] = False
        else:
            raise InvalidConfig(
                f"{TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY} must be a boolean, "
                f"got {hoist!r}"
            )
    elif hoist and not aux_fragment_hoist_admissible(state, config):
        if fix_invalid:
            config[TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY] = False
        else:
            raise InvalidConfig(
                f"{TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY}=True requires an "
                "exact-shape auxiliary operand, "
                f"{TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY}="
                f"{TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT!r}, the SIMT aux "
                "load mode, the normal TMA store and a tile fragment of at "
                f"most {TCGEN05_AUX_FRAGMENT_HOIST_MAX_BYTES_PER_THREAD} "
                "bytes per epilogue thread (per epilogue warp group)"
            )
    _normalize_epilogue_groups(state, config, fix_invalid=fix_invalid)
    if (
        aux_load_placement == TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
        and config.get(
            TCGEN05_ACC_WAIT_PLACEMENT_CONFIG_KEY,
            TCGEN05_ACC_WAIT_PLACEMENT_SUBTILE_LOOP,
        )
        == TCGEN05_ACC_WAIT_PLACEMENT_BEFORE_SUBTILE_LOOP
    ):
        raise InvalidConfig(
            f"invalid {TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY}="
            f"{TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT!r}: requires "
            f"{TCGEN05_ACC_WAIT_PLACEMENT_CONFIG_KEY}="
            f"{TCGEN05_ACC_WAIT_PLACEMENT_SUBTILE_LOOP!r}; per-subtile "
            "auxiliary loads cannot precede an accumulator wait emitted "
            "before the subtile loop"
        )
    _validate_enum_config(
        state,
        config,
        TCGEN05_AUX_LOAD_MODE_CONFIG_KEY,
        TCGEN05_AUX_LOAD_MODES,
        fix_invalid=fix_invalid,
    )
    _validate_int_enum_config(
        state,
        config,
        TCGEN05_AUX_STAGES_CONFIG_KEY,
        TCGEN05_AUX_STAGE_COUNT_VALIDATION_CHOICES,
        fix_invalid=fix_invalid,
    )
    # ``epi_tma`` and short-K batched CLC producer-warp ``tma`` rings may use
    # deeper aux stage counts when SMEM fits; all other modes keep the default
    # choices.
    aux_stages = config.get(TCGEN05_AUX_STAGES_CONFIG_KEY)
    aux_mode = config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY)
    allow_batched_tma_deep = aux_mode == TCGEN05_AUX_LOAD_MODE_TMA and (
        _is_batched_clc_tma_candidate(state, config)
    )
    if (
        type(aux_stages) is int
        and aux_stages not in TCGEN05_AUX_STAGE_COUNT_CHOICES
        and aux_mode != TCGEN05_AUX_LOAD_MODE_EPI_TMA
        and not allow_batched_tma_deep
    ):
        if fix_invalid:
            # Only the edge family searches the producer ring's depths;
            # elsewhere it keeps the default (a search move off a promoted
            # ``epi_tma`` or short-K batched CLC ``tma`` four-stage depth).
            config[TCGEN05_AUX_STAGES_CONFIG_KEY] = _producer_aux_stage_count(state)
        else:
            raise InvalidConfig(
                f"{TCGEN05_AUX_STAGES_CONFIG_KEY}={aux_stages} is only "
                f"available with {TCGEN05_AUX_LOAD_MODE_CONFIG_KEY}="
                f"{TCGEN05_AUX_LOAD_MODE_EPI_TMA!r} or short-K batched CLC "
                f"{TCGEN05_AUX_LOAD_MODE_TMA!r}; other modes "
                f"take {TCGEN05_AUX_STAGE_COUNT_CHOICES!r}"
            )
    if (
        type(aux_stages) is int
        and aux_stages not in TCGEN05_AUX_STAGE_COUNT_CHOICES
        and allow_batched_tma_deep
    ):
        view = facts._matmul_config_view(state, config)
        if view is not None:
            blocks, mi, ni, ki = view
            bm_v, bn_v, bk_v = blocks[mi], blocks[ni], blocks[ki]
            cm_v = config.get("tcgen05_cluster_m", 1)
            ab_v = config.get("tcgen05_ab_stages", 2)
            cs_v = config.get("tcgen05_c_stages", 2)
            sched_raw = config.get(TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY, 1)
            sched_v = sched_raw if type(sched_raw) is int and sched_raw > 0 else 1
            is_direct_store = (
                config.get(TCGEN05_C_STORE_MODE_CONFIG_KEY, TCGEN05_C_STORE_MODE_NORMAL)
                == TCGEN05_C_STORE_MODE_DIRECT
            )
            priced_c_stages = 0 if is_direct_store else cast("int", cs_v)
            if (
                all(
                    type(v) is int and v > 0
                    for v in (bm_v, bn_v, bk_v, cm_v, ab_v, cs_v)
                )
                and cm_v in (1, 2)
                and not smem.default_layout_smem_fits(
                    state,
                    bm=cast("int", bm_v),
                    bn=cast("int", bn_v),
                    bk=cast("int", bk_v),
                    cluster_m=cast("int", cm_v),
                    ab_stages=cast("int", ab_v),
                    c_stages=priced_c_stages,
                    stage_rows=smem._store_lowering_stages_rows(config),
                    epi_warps=epi_warps_knob(config),
                    acc_stages=acc_stages_knob(config),
                    aux_load_mode=TCGEN05_AUX_LOAD_MODE_TMA,
                    aux_stages=aux_stages,
                    epi_subtile_n=epi_subtile_n_knob(config),
                    epi_warp_groups=epi_warp_groups_knob(config),
                    sched_stage_count=sched_v,
                )
            ):
                if fix_invalid:
                    config[TCGEN05_AUX_STAGES_CONFIG_KEY] = _producer_aux_stage_count(
                        state
                    )
                else:
                    raise InvalidConfig(
                        f"{TCGEN05_AUX_STAGES_CONFIG_KEY}={aux_stages} with "
                        f"{TCGEN05_AUX_LOAD_MODE_CONFIG_KEY}={TCGEN05_AUX_LOAD_MODE_TMA!r} "
                        "exceeds per-CTA shared memory"
                    )
    _normalize_epi_tma(state, config, fix_invalid=fix_invalid)
    _normalize_col_reduction_sink(state, config, fix_invalid=fix_invalid)
    _validate_int_enum_config(
        state,
        config,
        TCGEN05_CONSUMER_REGS_CONFIG_KEY,
        TCGEN05_CONSUMER_REGS_CHOICES,
        fix_invalid=fix_invalid,
    )
    _validate_bool_config(
        state,
        config,
        TCGEN05_DIAGNOSTIC_INVALID_OUTPUT_CONFIG_KEY,
        fix_invalid=fix_invalid,
    )

    _validate_diagnostic_mode(
        state,
        config,
        TCGEN05_C_STORE_MODE_CONFIG_KEY,
        TCGEN05_C_STORE_MODES,
        # The register-direct store is an exact alternative body, not a
        # diagnostic: it needs no invalid-output opt-in.
        (TCGEN05_C_STORE_MODE_NORMAL, TCGEN05_C_STORE_MODE_DIRECT),
        fix_invalid=fix_invalid,
    )

    _validate_bool_config(
        state, config, TCGEN05_CUBIN_LINEINFO_CONFIG_KEY, fix_invalid=fix_invalid
    )
    _validate_bool_config(
        state, config, TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY, fix_invalid=fix_invalid
    )
    _validate_bool_config(
        state, config, TCGEN05_LARGE_BN_PROOF_CONFIG_KEY, fix_invalid=fix_invalid
    )
    _validate_bool_config(
        state,
        config,
        TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY,
        fix_invalid=fix_invalid,
    )
    if config.get(TCGEN05_LARGE_BN_PROOF_CONFIG_KEY) is True:
        block_sizes = config.get("block_sizes", [])
        proof_envelope_matches = (
            # A plain GEMM: its only block sizes are the M, N and K tiles.
            isinstance(block_sizes, list)
            and len(block_sizes) == len(TCGEN05_LARGE_BN_PROOF_BLOCK_SIZES)
            and facts._matmul_config_tiles(state, config)
            == TCGEN05_LARGE_BN_PROOF_BLOCK_SIZES
            and config.get("tcgen05_cluster_m", 1) == TCGEN05_LARGE_BN_PROOF_CLUSTER_M
            and config.get("pid_type", "flat") == TCGEN05_LARGE_BN_PROOF_PID_TYPE
            and all(
                config.get(key) == expected
                for key, expected in TCGEN05_LARGE_BN_PROOF_STAGE_CONFIGS
            )
        )
        if not proof_envelope_matches:
            if fix_invalid:
                config.pop(TCGEN05_LARGE_BN_PROOF_CONFIG_KEY, None)
            else:
                bm, bn, bk = TCGEN05_LARGE_BN_PROOF_BLOCK_SIZES
                raise InvalidConfig(
                    f"{TCGEN05_LARGE_BN_PROOF_CONFIG_KEY}=True requires "
                    f"the block sizes bm={bm}, bn={bn}, bk={bk} and no other, "
                    f"tcgen05_cluster_m={TCGEN05_LARGE_BN_PROOF_CLUSTER_M}, "
                    f"pid_type={TCGEN05_LARGE_BN_PROOF_PID_TYPE!r}, "
                    "tcgen05_ab_stages=2, tcgen05_acc_stages=1, "
                    "and tcgen05_c_stages=2"
                )
    _validate_enum_config(
        state,
        config,
        TCGEN05_EPILOGUE_LAYOUT_CONFIG_KEY,
        TCGEN05_EPILOGUE_LAYOUTS,
        fix_invalid=fix_invalid,
    )
    # The split / module-helper layouts rearrange the role-local
    # TMA-store epilogue (T2R halves, store tails); the register-direct
    # store renders none of it and codegen rejects the pair.  Repaired
    # (search) configs fall back to the normal layout instead of burning
    # a compile failure on the combination; explicit configs are told.
    if (
        config.get(TCGEN05_C_STORE_MODE_CONFIG_KEY) == TCGEN05_C_STORE_MODE_DIRECT
        and config.get(
            TCGEN05_EPILOGUE_LAYOUT_CONFIG_KEY, TCGEN05_EPILOGUE_LAYOUT_NORMAL
        )
        != TCGEN05_EPILOGUE_LAYOUT_NORMAL
    ):
        if fix_invalid:
            config[TCGEN05_EPILOGUE_LAYOUT_CONFIG_KEY] = TCGEN05_EPILOGUE_LAYOUT_NORMAL
        else:
            raise InvalidConfig(
                f"{TCGEN05_EPILOGUE_LAYOUT_CONFIG_KEY}="
                f"{config[TCGEN05_EPILOGUE_LAYOUT_CONFIG_KEY]!r} splits the "
                "TMA-store epilogue; the register-direct "
                f"{TCGEN05_C_STORE_MODE_CONFIG_KEY}="
                f"{TCGEN05_C_STORE_MODE_DIRECT!r} renders no TMA store"
            )
    # The register-direct store is the plain role-local store protocol.
    # The fan-out epilogue owns the C ring and the grouped / row-union
    # families keep their own store protocols, so ``direct`` paired with
    # one of them in a config changes nothing of the kernel.  Repaired
    # (search) configs keep the protocol and fall back to the TMA store;
    # explicit configs are told.
    if config.get(TCGEN05_C_STORE_MODE_CONFIG_KEY) == TCGEN05_C_STORE_MODE_DIRECT:
        other_protocol = None
        if config.get(FANOUT_CONFIG_KEY, FANOUT_MODES[0]) != FANOUT_MODES[0]:
            other_protocol = f"{FANOUT_CONFIG_KEY}={config[FANOUT_CONFIG_KEY]!r}"
        elif config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) in TCGEN05_GROUPED_MODES:
            other_protocol = (
                f"{TCGEN05_GROUPED_MODE_CONFIG_KEY}="
                f"{config[TCGEN05_GROUPED_MODE_CONFIG_KEY]!r}"
            )
        elif config.get(GROUPED_ROW_UNION_KEY, False) is not False:
            other_protocol = (
                f"{GROUPED_ROW_UNION_KEY}={config[GROUPED_ROW_UNION_KEY]!r}"
            )
        elif state.member_count > 1:
            other_protocol = "a members loop (stores sharing one C ring)"
        elif state.row_reduction_aux_rides_required:
            other_protocol = "an embedded row-reduction rider with auxiliary loads"
        elif state.matmul_radix_store is not None:
            other_protocol = "a view/permute of the product (its TMA store)"
        if other_protocol is not None:
            if fix_invalid:
                config[TCGEN05_C_STORE_MODE_CONFIG_KEY] = TCGEN05_C_STORE_MODE_NORMAL
            else:
                raise InvalidConfig(
                    f"{other_protocol} owns the output store; the register-direct "
                    f"{TCGEN05_C_STORE_MODE_CONFIG_KEY}="
                    f"{TCGEN05_C_STORE_MODE_DIRECT!r} is the plain store protocol"
                )
    _validate_enum_config(
        state,
        config,
        TCGEN05_SCHED_CONSUMER_WAIT_MODE_CONFIG_KEY,
        TCGEN05_SCHED_CONSUMER_WAIT_MODES,
        fix_invalid=fix_invalid,
    )
    if (
        TCGEN05_SCHED_CONSUMER_WAIT_MODE_CONFIG_KEY in config
        and config.get(TCGEN05_SCHED_CONSUMER_WAIT_MODE_CONFIG_KEY)
        != TCGEN05_SCHED_CONSUMER_WAIT_MODE_NORMAL
        and config.get(TCGEN05_STRATEGY_CONFIG_KEY)
        != Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
    ):
        if fix_invalid:
            config.pop(TCGEN05_SCHED_CONSUMER_WAIT_MODE_CONFIG_KEY, None)
        else:
            raise InvalidConfig(
                f"{TCGEN05_SCHED_CONSUMER_WAIT_MODE_CONFIG_KEY} is only "
                "supported with "
                f"{TCGEN05_STRATEGY_CONFIG_KEY}="
                f"{Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value!r}"
            )
    _validate_sched_stage_count_config(state, config, fix_invalid=fix_invalid)
    _validate_clc_query_pacing_config(state, config, fix_invalid=fix_invalid)


def _reject_config_key(
    config: dict[str, object], key: str, message: str, *, fix_invalid: bool
) -> None:
    """Drop ``key`` under ``fix_invalid``; otherwise refuse the config."""
    if fix_invalid:
        config.pop(key, None)
        return
    raise InvalidConfig(message)


def _validate_enum_config(
    state: CuteTcgen05Config,
    config: dict[str, object],
    key: str,
    choices: tuple[str, ...],
    *,
    fix_invalid: bool,
) -> None:
    if not surface._tcgen05_knob_set(state, config, key, fix_invalid=fix_invalid):
        return
    if config[key] not in choices:
        _reject_config_key(
            config,
            key,
            f"{key} must be one of {choices!r}, got {config[key]!r}",
            fix_invalid=fix_invalid,
        )


def _validate_int_enum_config(
    state: CuteTcgen05Config,
    config: dict[str, object],
    key: str,
    choices: tuple[int, ...],
    *,
    fix_invalid: bool,
) -> None:
    if not surface._tcgen05_knob_set(state, config, key, fix_invalid=fix_invalid):
        return
    value = config[key]
    # ``bool`` is an ``int`` subclass, but it is not a valid stage count.
    if type(value) is not int or value not in choices:
        _reject_config_key(
            config,
            key,
            f"{key} must be one of {choices!r}, got {value!r}",
            fix_invalid=fix_invalid,
        )


def _validate_bool_config(
    state: CuteTcgen05Config,
    config: dict[str, object],
    key: str,
    *,
    fix_invalid: bool,
) -> None:
    if not surface._tcgen05_knob_set(state, config, key, fix_invalid=fix_invalid):
        return
    if not isinstance(config[key], bool):
        _reject_config_key(
            config, key, f"{key} must be a boolean", fix_invalid=fix_invalid
        )


def _validate_diagnostic_mode(
    state: CuteTcgen05Config,
    config: dict[str, object],
    key: str,
    modes: tuple[str, ...],
    exact_modes: tuple[str, ...],
    *,
    fix_invalid: bool,
) -> None:
    """Validate a mode knob; ``exact_modes`` lists the non-diagnostic values."""
    if not surface._tcgen05_knob_set(state, config, key, fix_invalid=fix_invalid):
        return
    if config[key] not in modes:
        _reject_config_key(
            config,
            key,
            f"{key} must be one of {modes!r}, got {config[key]!r}",
            fix_invalid=fix_invalid,
        )
        return
    if (
        config[key] not in exact_modes
        and config.get(TCGEN05_DIAGNOSTIC_INVALID_OUTPUT_CONFIG_KEY) is not True
    ):
        _reject_config_key(
            config,
            key,
            f"{key}={config[key]!r} changes output correctness; set "
            f"{TCGEN05_DIAGNOSTIC_INVALID_OUTPUT_CONFIG_KEY}=True "
            "only for diagnostic invalid-output runs",
            fix_invalid=fix_invalid,
        )


# Passes of the search projections before a sample settles (two moves are
# the longest chain seen: an ``epi_tma`` fallback, then its producer warp).
_FIX_SEARCH_CONFIG_PASSES = 3


def _container_snapshot(value: object) -> object:
    """``value`` with its list and dict containers copied, other values shared."""
    if isinstance(value, list):
        return [_container_snapshot(item) for item in value]
    if isinstance(value, dict):
        return {key: _container_snapshot(item) for key, item in value.items()}
    return value


def fix_search_config(state: CuteTcgen05Config, config: dict[str, object]) -> None:
    # The projections run until the sample stops moving: a late re-judgment
    # can move it into a family an earlier projection judges (the
    # epilogue-issued ring re-judged on the final tile falls back to SIMT
    # reads, which that pass's earlier projections saw as the ring), and
    # the repaired config must be a fixed point, or a search neighbour's
    # flat encoding decodes to another kernel than the one benchmarked.
    for _ in range(_FIX_SEARCH_CONFIG_PASSES):
        # The projections assign into ``block_sizes`` in place, so the
        # snapshot copies the list and dict containers; it does not deepcopy
        # their values, which may be opaque user tunable choices that must
        # keep their identity (``test_search_field_views_preserve_opaque_enum_values``).
        before = _container_snapshot(config)
        _fix_search_config_body(state, config)
        if smem._fix_one_cta_n_edge_rings_search_config(state, config):
            # flattened: project it again as a flat sample
            _fix_search_config_body(state, config)
        _fix_radix_store_search_config(state, config)
        _drop_unproved_n_edge_cluster_n(state, config)
        _drop_single_edge_k_tail_cluster_n(state, config)
        # (a workspace sample the producer cannot run on its projected tile
        # turns into the plain kernel, which the next pass projects)
        _fix_split_k_workspace_geometry_search_config(state, config)
        _fix_dual_b_stage_width(state, config)
        if config == before:
            break
    # These repairs read the repaired pid type, cluster and tile, so they
    # run last, on every path of the body (its early returns included:
    # the one-CTA pipeline, the dense-N tile, the materialized chains
    # and the explicit pair): an edge or K-tail sample's swizzle is inert
    # on a flat walk and refused under two N clusters, the split-K knobs
    # apply on flat one-CTA, CtaGroup.TWO 4-CTA K-split clusters, and
    # persistent split-K, and the persistent grid cap
    # is inert once a projection drops the cluster to one N tile, splits
    # its K or launches it with a fallback (judged after both knobs).
    _fix_edge_swizzle_search_config(state, config)
    # A sampled fused K tile, D shift, worker balance and prefix-adaptive N
    # were admitted on the worklist the body projects the sample onto
    # (``sampled`` in their passes); a sample another family of the body
    # claimed drops them here, in the order the passes judge each other's
    # knobs.
    _normalize_grouped_ab_tile_k(state, config, fix_invalid=True)
    _normalize_grouped_d_shift(state, config, fix_invalid=True)
    _normalize_grouped_balanced_workers(state, config, fix_invalid=True)
    _normalize_grouped_prefix_adaptive_n(state, config, fix_invalid=True)
    # A wide grouped row tile can promote a sampled single CTA to a pair.
    # A register policy or a grid multiplier valid on the original CTA may
    # be illegal on that pair.
    _normalize_warp_register_reallocation(state, config, fix_invalid=True)
    _normalize_grouped_grid_multiplier(config, fix_invalid=True)
    _normalize_split_k_cluster(state, config, fix_invalid=True)
    _normalize_split_k(state, config, fix_invalid=True)
    _normalize_split_k_exchange(state, config, fix_invalid=True)
    _normalize_fallback_cluster(state, config, fix_invalid=True)
    _fix_grouped_worklist_cluster_n(state, config)
    _normalize_swap_ab_knob(state, config, fix_invalid=True)
    _fix_persistent_grid_cap_search_config(state, config)
    _fix_split_k_workspace_search_config(state, config)
    # The L2 swizzle was clamped in ``normalize_pre_pid_type`` against the
    # sampled tile; the projections above may have widened the N tile or
    # dropped the N cluster (the canonical 256x256 pair, the explicit
    # pair's 128-wide tile), leaving a swizzle wider than the projected
    # N tile-cluster count.  Strict normalization clamps it again on
    # entry, so the repaired config has to carry the clamped value to be
    # a fixed point of ``normalize(fix_invalid=False)``.
    _clamp_l2_swizzle_size_to_shape(state, config)
    # (after the clamp and the edge fix: the mixed rows of a panel that a
    # projection dropped go with it)
    _normalize_grouped_mixed_rows(state, config, fix_invalid=True)
    # (after the clamp: whether the schedule pads is the final swizzle's,
    # and after the fallback above, which keeps the cap grid)
    _fix_persistent_grid_rounds_search_config(state, config)
    # (after the swap knob is settled)
    _fix_single_row_policy_a_search_config(state, config)
    # (after the clamp: the one-tile test reads the final swizzle)
    _fix_one_tile_ab_stages_search_config(state, config)
    # (after the one-tile clamp: the load warps need the final ring)
    _fix_ab_load_warps_search_config(state, config)
    # (after the load warps: a ring per operand needs a warp per ring)
    _fix_ab_ring_shift_search_config(state, config)


def _fix_dual_b_stage_width(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    # A CTA pair can become one CTA during search. The new sB0 and sB1
    # divide one stage along N, so K must fit in one swizzle atom. E.g.
    # [128, 64, 128] on bf16 emits two scalar dot_acc loops instead of
    # cute.gemm(..., [tcgen05_tCrB[...]], ...) after that projection.
    if (
        state.dual_b_count <= 1
        or state.swap_ab
        or state.grouped_dual_b
        or state.matmul_input_dtype is None
        or config.get("tcgen05_cluster_m", 1) != 1
    ):
        return
    view = facts._matmul_config_view(state, config, writable=True)
    if view is None:
        return
    blocks, _, _, k = view
    width = max(TCGEN05_LEGAL_SMEM_SWIZZLE_BYTES) // state.matmul_input_dtype.itemsize
    bk = blocks[k]
    if isinstance(bk, int) and bk > width and _block_index_admits(state, k, width):
        blocks[k] = width


def _fix_ab_load_warps_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """Two A/B-load warps share the role-local TMA producer of a persistent
    monolithic GEMM on one MMA subtile per tile
    (``cute_mma._build_shared_ring_producer``); a sample outside it runs one,
    as does a batched one-tile matrix's pair over a short K loop
    (``_batched_pair128_short_k_loop``)."""
    if config.get(TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY, 1) == 1:
        return
    view = facts._matmul_config_view(state, config)
    if not (
        surface.shared_ring_producer_search_enabled(state)
        and config.get(WARP_MMA_FAMILY_KEY, MATMUL_FAMILY_TCGEN05)
        == MATMUL_FAMILY_TCGEN05
        and config.get("pid_type") in ("persistent_blocked", "persistent_interleaved")
        and config.get(
            TCGEN05_STRATEGY_CONFIG_KEY, Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value
        )
        == Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value
        and config.get(TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY, 0) == 0
        and config.get(TCGEN05_SPLIT_K_CONFIG_KEY, 1) == 1
        and not config.get("cute_split_k_workspace")
        and config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) is None
        # the flat 8-warp role layout keeps one A/B-load warp
        and config.get(TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY) is not True
        # codegen admits the shared producer on one MMA subtile per tile
        # (``cute_mma``'s admission): a 512-row M-paired tile or N-paired tile
        # runs two subtiles
        and view is not None
        and view[0][view[2] if config.get(SWAP_AB_KEY) is True else view[1]]
        != 2 * TCGEN05_TWO_CTA_BLOCK_M
        and view[0][view[1] if config.get(SWAP_AB_KEY) is True else view[2]]
        != 2 * TCGEN05_TWO_CTA_BLOCK_N
        and config.get(TILE_N_KEY, 0) not in N_PAIRED_ALIGNED_N_CHOICES
        # each warp's waits are ``load_warps`` ring slots apart, which the
        # ring must cover (``cute_mma``'s admission)
        and type(config.get("tcgen05_ab_stages")) is int
        and cast("int", config.get("tcgen05_ab_stages"))
        >= cast("int", config.get(TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY))
        and not _batched_pair128_short_k_loop(state, config)
    ):
        config[TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY] = 1


def ab_ring_shift_admitted(state: CuteTcgen05Config) -> bool:
    """Whether some config of this kernel may run a ring per operand
    (``ab_ring_shift_split``): a GEMM whose stages hold one copy of each
    operand over one K range. A members loop and a second B issue several
    copies a stage, K parts walk several ranges, and an operand prologue, a
    TMEM-A ring or a side K-reduction (``prologue_active``) stages its
    operand through producers and barriers of its own (``cute_mma``'s
    ``tcgen05_split_ring_needs`` refuses the shift beside them)."""
    return (
        state.member_count <= 1
        and state.dual_b_count <= 1
        and state.k_parts_count <= 1
        and not state.prologue_active
    )


def ab_ring_shift_split(
    state: CuteTcgen05Config, config: dict[str, object]
) -> tuple[int, int] | None:
    """The (A, B) ring depths ``config``'s ``tcgen05_ab_ring_shift`` names
    (``TCGEN05_AB_RING_SHIFT_CONFIG_KEY``), or None where the config runs
    one ring: no shift, or one the kernel cannot take.

    A ring per operand needs a TMA-load warp per ring: the shared producer
    of two A/B-load warps (``_fix_ab_load_warps_search_config`` has the
    kernels that run it), on a tile of one MMA subtile in a launch of its
    own (``ab_ring_shift_admitted``; no M- or N-paired tile, no
    ``tcgen05_merge_roots``, no ``tcgen05_swap_ab``, no 4x1 cluster). The
    depths are ``tcgen05_split_ring_depths``'s on
    the config's tile, at least two stages each. The split ring holds no
    more operand bytes than the one ring, and a second pipeline's barriers
    (16 bytes a stage): admitted where the DEFAULT-layout model prices the
    whole arena from the config (``smem._arena_prices_plain_config``) and
    holds them beside it.
    """
    shift = config.get(TCGEN05_AB_RING_SHIFT_CONFIG_KEY, 0)
    ab_stages = config.get("tcgen05_ab_stages")
    c_stages = config.get("tcgen05_c_stages", 2)
    view = facts._matmul_config_view(state, config)
    if (
        type(shift) is not int
        or shift == 0
        or type(ab_stages) is not int
        or type(c_stages) is not int
        or view is None
        or config.get(TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY, 1) != 2
        or not smem._arena_prices_plain_config(state, config)
        # (``cute_mma``'s ``tcgen05_split_ring_needs``: each ring's barrier
        # expects one copy of its operand a stage, of one K range, in a
        # launch of its own)
        or not ab_ring_shift_admitted(state)
        or config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True
        or config.get(TILE_N_KEY, 0) in N_PAIRED_ALIGNED_N_CHOICES
        # (the depths and the arena below are counted on the tile as the
        # program names it, the pair's or one CTA's; the operands' roles
        # under ``tcgen05_swap_ab`` and the 4x1 cluster's half stages are
        # not theirs)
        or config.get(SWAP_AB_KEY) is True
        or config.get("tcgen05_cluster_m", 1) not in (1, 2)
    ):
        return None
    block_sizes, m_index, n_index, k_index = view
    bm = cast("int", block_sizes[m_index])
    bn = cast("int", block_sizes[n_index])
    if bm > TCGEN05_TWO_CTA_BLOCK_M or bn > TCGEN05_TWO_CTA_BLOCK_N:
        # (M-paired or N-paired subtiles: two copies of an operand a stage)
        return None
    depths = tcgen05_split_ring_depths(ab_stages, shift, bm=bm, bn=bn)
    if depths is None:
        return None
    if not smem._config_arena_fits(
        state,
        config,
        bm=bm,
        bn=bn,
        bk=cast("int", block_sizes[k_index]),
        cluster_m=cast("int", config.get("tcgen05_cluster_m", 1)),
        ab_stages=ab_stages,
        c_stages=c_stages,
        epi_subtile_n=epi_subtile_n_knob(config),
        extra_stage_bytes=16 * (sum(depths) - ab_stages),
    ):
        return None
    return depths


def normalize_ab_ring_shift(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """A ``tcgen05_ab_ring_shift`` the kernel cannot take
    (``ab_ring_shift_split``) runs the one ring under the fix pass and is
    refused by validation. Runs after every rule that settles the A/B-load
    warps, the tile and the rings it reads."""
    if (
        not state.search_enabled
        or config.get(TCGEN05_AB_RING_SHIFT_CONFIG_KEY, 0) == 0
        or ab_ring_shift_split(state, config) is not None
    ):
        return
    if not fix_invalid:
        raise InvalidConfig(
            f"{TCGEN05_AB_RING_SHIFT_CONFIG_KEY}="
            f"{config[TCGEN05_AB_RING_SHIFT_CONFIG_KEY]!r} names no split of "
            f"{config.get('tcgen05_ab_stages')!r} tcgen05_ab_stages that this "
            f"kernel runs: a ring per operand takes "
            f"{TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY}=2 on a plain dense GEMM, at "
            "least two stages a ring, and shared memory for both"
        )
    config[TCGEN05_AB_RING_SHIFT_CONFIG_KEY] = 0


def _fix_ab_ring_shift_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """A sampled ``tcgen05_ab_ring_shift`` the kernel cannot take runs the
    one ring (``normalize_ab_ring_shift``, which the strategy's
    normalization runs again once it has settled the load warps)."""
    normalize_ab_ring_shift(state, config, fix_invalid=True)


def _batched_pair128_short_k_loop(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    """Whether ``config`` is a 128-row CTA pair over a batched matrix whose N
    one pair tile covers (``batched_pair128_whole_n_tile``) with a K loop of
    at most three k-blocks a tile, which runs one A/B-load warp: the second
    warp's alternating ring slots have no K loop to share there and cost a
    branch per k-block, which the final selection's per-call timing does not
    see (every pair below reads the same per call either way). GB300, CUDA
    graphs over cold inputs, of cuBLAS, one load warp / two (b K-major, four
    C stages, batch-major):

        512 x [128, 128] @ [128, 128]  [1, 128, 128, 128] ab 5   0.991 / 0.983
        512 x [128, 80] @ [80, 128]    [1, 128, 128, 64]  ab 12  1.032 / 1.014
        512 x [128, 128] @ [128, 80]   [1, 128, 128, 128] ab 5   1.023 / 1.011
        1024 x [128, 128] @ [128, 64]  [1, 128, 64, 128]  ab 8   1.200 / 1.190
                                       [1, 128, 64, 64]   ab 16  1.204 / 1.197
        192 x [128, 128] @ [128, 64]   [1, 128, 64, 64]   ab 16  1.017 / 0.987

    (The shared producer's own measurements: three k-blocks a tile, bf16
    1500x384x384 on 128x64 pairs, 0.953 -> 0.900; twelve 128-deep ones
    neutral; 45 64-deep ones 0.83 -> 0.999.)"""
    view = facts._matmul_config_view(state, config)
    if (
        batched_pair128_whole_n_tile(state) is None
        or view is None
        or config.get("tcgen05_cluster_m") != 2
        or config.get(TCGEN05_CTA_GROUP_CONFIG_KEY) != "two"
    ):
        return False
    # (``batched_pair128_whole_n_tile`` proved the extents static ints)
    k = cast("tuple[int, int, int]", state.matmul_compile_time_static_extents)[2]
    block_sizes, m_index, _n_index, k_index = view
    bk = block_sizes[k_index]
    return (
        block_sizes[m_index] == TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK
        and type(bk) is int
        and bk > 0
        and -(-k // bk) <= 3
    )


def one_tile_ab_stage_cap(
    state: CuteTcgen05Config, config: Mapping[str, object]
) -> int | None:
    """The AB depth ``config`` keeps when every CTA runs one output tile:
    the K loop's tile count (at least two), or None where the sampled ring
    is not deeper than that or a CTA may run more tiles.

    A CTA that runs a single output tile fills at most ``ceil(K / bk)`` AB
    stages; the ones past that are SMEM it allocates and never writes. They
    cost the next launch its overlap: a dependent launch (PDL) places the
    next kernel's CTAs on SMs the current ones still occupy only where both
    fit beside each other, and there they run their prologue (barrier init,
    TMEM allocation) before the current kernel ends. bf16 1500x384x384 on
    72 pairs of 128x64x128 (three k-blocks), GB300, CUDA graphs over cold
    inputs: seven AB stages (168 KB, one CTA per SM) 2.80 us, three (72 KB)
    2.71 us; cuBLAS 2.60. Two configs that differ only past the K loop are
    also the same kernel twice. A walk with more tiles than CTAs (a
    persistent grid that loops, a split K, a grouped schedule) keeps its
    ring: the producer runs ahead into the next tile's K loop. So does a
    persistent grid whose L2 swizzle pads the scheduler's layout: the
    scheduler rounds its dim-1 cluster extent (N, or M on a batch-fastest
    grid) up to the swizzle and skips the padding slots, while the grid
    launches one cluster per logical tile, so some clusters walk to a
    second tile (bf16 1500x384x384 on 128x64 pairs at swizzle 4: six N
    tiles padded to eight, 96 slots for 72 clusters, 12 of them running
    two tiles).
    """
    stages = config.get("tcgen05_ab_stages")
    view = facts._matmul_config_view(state, dict(config))
    extents = state.matmul_compile_time_static_extents
    if (
        not state.search_enabled
        or type(stages) is not int
        or view is None
        or extents is None
        or any(type(value) is not int or value <= 0 for value in extents)
        or state.device_sm_count <= 0
        or config.get(WARP_MMA_FAMILY_KEY, MATMUL_FAMILY_TCGEN05)
        != MATMUL_FAMILY_TCGEN05
        or config.get(TCGEN05_SPLIT_K_CONFIG_KEY, 1) != 1
        or config.get("cute_split_k_workspace")
        or config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) is not None
    ):
        return None
    block_sizes, m_index, n_index, k_index = view
    m, n, k = cast("tuple[int, int, int]", extents)
    if config.get(SWAP_AB_KEY) is True:
        m_index, n_index = n_index, m_index
        m, n = n, m
    bm, bn, bk = block_sizes[m_index], block_sizes[n_index], block_sizes[k_index]
    width = config.get(TILE_N_KEY) or bn
    if any(type(value) is not int or value <= 0 for value in (bm, width, bk)):
        return None
    cap = max(2, -(-k // cast("int", bk)))
    if stages <= cap:
        return None
    pid_type = config.get("pid_type")
    cluster_m = config.get("tcgen05_cluster_m", 1)
    swizzle = config.get(TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY) or 1
    m_tiles = -(-m // cast("int", bm))
    n_tiles = -(-n // cast("int", width))
    tiles = state.matmul_leading_work_multiplier * m_tiles * n_tiles
    if pid_type in ("flat", "xyz") or (
        pid_type in ("persistent_blocked", "persistent_interleaved")
        and config.get("tcgen05_cluster_n", 1) == 1
        and type(cluster_m) is int
        # the SMs the persistent launch keeps (``reserved_sms``)
        and tiles * cluster_m <= state.device_sm_count - state.persistent_reserved_sms
        # no swizzle padding slot on the scheduler's dim 1, whichever of
        # the M and N tiles it carries (one tile per cluster on either)
        and type(swizzle) is int
        and m_tiles % swizzle == 0
        and n_tiles % swizzle == 0
    ):
        return cap
    return None


def _fix_one_tile_ab_stages_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """Clamp a sampled AB ring to a one-tile CTA's K loop
    (``one_tile_ab_stage_cap``)."""
    cap = one_tile_ab_stage_cap(state, config)
    if cap is not None:
        config["tcgen05_ab_stages"] = cap


# The pair tile width of the 2x2 cluster that splits a one-tile N
# (``split_n_cluster_c_stages``), and its C stages: two tiles of its CTAs' two
# (128, 32) subtiles.
TCGEN05_SPLIT_N_CLUSTER_BLOCK_N = 64
TCGEN05_SPLIT_N_CLUSTER_C_STAGES = 4


def split_n_cluster_c_stages(state: CuteTcgen05Config) -> int | None:
    """The C ring of a 16-bit tall product whose N is one 128-wide tile,
    run as a 2x2 cluster of 256x64 CTA pairs: the cluster's two pairs split
    N, each A tile multicast to both, and each CTA stores a 128x64 tile in
    two (128, 32) subtiles. The seeds give that cluster's bk=64 ring
    ``TCGEN05_SPLIT_N_CLUSTER_C_STAGES`` (two tiles' subtiles) beside the
    deepest A/B ring that fits, where the walk runs at least
    ``TCGEN05_EPILOGUE_BOUND_MIN_WAVES`` waves of 256x64 pair tiles and the
    epilogue plain; None where the product is not such a product.

    bf16 401408x128x128 (3136 pair tiles, 41 waves, an output as large as
    A): the 2x2 twin the paired pipeline seeds keeps two C stages and ten
    A/B stages, so each tile's first subtile waits until the previous tile's
    first subtile's TMA store has left shared memory; with four, the
    epilogue stages the next tile's subtiles at once:

        tcgen05_ab_pipeline = _helion_tc_pro.make_tma_umma_pipeline(num_stages=9, ...)
        tcgen05_sD_layout = cutlass.utils.blackwell_helpers.make_smem_layout_epi(
            cutlass.BFloat16, cutlass.utils.layout.LayoutEnum.ROW_MAJOR,
            tcgen05_store_epi_tile, 4)  # two C stages before

    GB300, of cuBLAS (CUDA graphs over cold inputs, each mode in its own
    blocks): nine A/B and four C stages 0.992-0.995, ten and two
    0.985-0.986, eight and two 0.972, six and two 0.905; the 256x128 pair
    0.971-0.979. The final selection's own timer ranks it ahead too: each
    call after an L2 flush reads it in 33.97-34.02 us, the two-stage twin in
    34.53-34.66 and the 256x128 pair in 34.26-34.88, so a seed is enough to
    bring it within the search's reach. Where N spans more 64-wide
    tiles the cluster re-reads A for every pair of N tiles and loses whatever
    its C ring (401408x384x128: 0.65-0.92 against the pick's 0.997;
    401408x512x128: 0.62-0.87 against 0.984), so the rule takes N of one
    128-wide tile only; 32768x128x128 (256 pair tiles, 3.4 waves) keeps its
    seeds.
    """
    pipeline_facts = state.pipeline_smem_facts
    extents = state.matmul_compile_time_static_extents
    if (
        not state.search_enabled
        or pipeline_facts is None
        or pipeline_facts.input_dtype_bytes != 2
        or pipeline_facts.has_auxiliary_loads
        or state.aux_kernel_detected
        or state.matmul_has_leading_passthrough
        or extents is None
        or any(type(value) is not int or value <= 0 for value in extents)
        or state.device_sm_count <= 0
    ):
        return None
    m, n, _k = cast("tuple[int, int, int]", extents)
    if n != 2 * TCGEN05_SPLIT_N_CLUSTER_BLOCK_N:
        return None
    tiles = 2 * -(-m // TCGEN05_TWO_CTA_BLOCK_M)
    pairs = (state.device_sm_count - state.persistent_reserved_sms) // 2
    if tiles < TCGEN05_EPILOGUE_BOUND_MIN_WAVES * pairs:
        return None
    return TCGEN05_SPLIT_N_CLUSTER_C_STAGES


def _apply_paired_pipeline_surface(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """The canonical knobs of a sampled explicit CTA pair: the role-local
    static-persistent pipeline on the default layout with the
    direct-entry controls off (in the search schema's representation, so
    inactive controls cannot survive only one side of flatten) and no
    scheduler / C-input / store warps."""
    config["tcgen05_cluster_m"] = 2
    config[TCGEN05_STRATEGY_CONFIG_KEY] = Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value
    config[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY] = (
        Tcgen05PersistenceModel.STATIC_PERSISTENT.value
    )
    config[TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY] = Tcgen05LayoutStrategy.DEFAULT.value
    search_fields = surface.optional_fragments(state, for_search=True)
    for key in (
        TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY,
        TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY,
    ):
        if key in search_fields:
            config[key] = False
        else:
            config.pop(key, None)
    for key in TCGEN05_LAYOUT_OVERRIDES_KEYS:
        config[key] = None
    for key in (
        TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY,
        TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY,
        TCGEN05_WARP_SPEC_STORE_WARPS_KEY,
    ):
        config[key] = 0


def _fix_search_config_body(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    _normalize_col_reduction_sink(state, config, fix_invalid=True)
    _fix_cp_async_a_search_config(state, config)
    # (independent GEMM roots: ``_normalize_region_aligned_n``)
    if config.get(TILE_N_KEY, 0) != 0 and not state.materialized_matmul_block_ids:
        _normalize_dense_aligned_n(state, config, fix_invalid=True)
        config.pop("epilogue_subtile", None)
        return
    _fix_n_edge_cluster_schedule_search_config(state, config)
    _fix_full_tile_schedule_search_config(state, config)
    if seeds._one_cta_pipeline_parameters(state, config) is not None:
        config.pop("epilogue_subtile", None)
        _validate_direct_entry_ab_stage_envelope(state, config, fix_invalid=True)
        return
    if smem._materialized_paired_stage_limits(state, config) is not None:
        # Each launch has its own proved axes and budget. The single-matrix
        # projection below cannot choose geometry for this complete recipe.
        _validate_cta_group_config(state, config, fix_invalid=True)
        return
    if smem._materialized_one_cta_stage_limits(state, config) is not None:
        # The one-CTA region schedule, likewise: ``_normalize_region_launches``
        # bounds its rings per launch.
        return
    if (
        config.get(TCGEN05_CTA_GROUP_CONFIG_KEY) != "two"
        and not state.prologue_active
        and batched_pair128_one_tile_matrices(state)
    ):
        _project_one_cta_sample_onto_batched_pair128(state, config)
    if config.get(TCGEN05_CTA_GROUP_CONFIG_KEY) == "two":
        explicit_pair = surface.paired_pipeline_search_enabled(state)
        if not explicit_pair and plain_pair128_admitted(state):
            # The explicit pair of the edge and one-wave families is the
            # 128-row tile only; a sampled "two" on a wider tile is reset
            # to ``auto`` and repaired by the body as before (their
            # 256-row pairs are the families' own ``auto`` encoding).
            view = facts._matmul_config_view(state, config)
            explicit_pair = view is not None and view[0][view[1]] == 128
        if explicit_pair or _clipped_pair_supported(state, config):
            _apply_paired_pipeline_surface(state, config)
            _fix_cluster_m2_search_config(state, config)
            _clamp_l2_swizzle_size_to_shape(state, config)
            _validate_cta_group_config(state, config, fix_invalid=True)
            _validate_direct_entry_ab_stage_envelope(state, config, fix_invalid=True)
            return
        config[TCGEN05_CTA_GROUP_CONFIG_KEY] = "auto"
    _fix_grouped_worklist_search_config(state, config)
    _fix_aux_edge_search_config(state, config)
    _fix_cluster_m2_search_config(state, config)
    if (
        state.tile_factor is not None
        and state.tile_factor.mode in ("per_cta_128", "per_cta_and_strip_128")
        and config.get(TCGEN05_TILE_FACTOR_CONFIG_KEY, 1) == 2
        and config.get("tcgen05_cluster_m", 1) != 2
    ):
        config[TCGEN05_TILE_FACTOR_CONFIG_KEY] = 1
    # Pair repair can return a tile to one CTA. A copied A now uses
    # the ordinary flat kernel, including when both output axes clip.
    if (
        state.prologue_active
        and config.get(TCGEN05_PROLOGUE_PRECOPY_CONFIG_KEY) is True
        and config.get("tcgen05_cluster_m", 1) == 1
    ):
        config["pid_type"] = "flat"
        config[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY] = "non_persistent"
    _fix_cluster_m1_persistent_search_config(state, config)
    _fix_cluster_m1_flat_block_m_search_config(state, config)
    if (
        state.search_enabled
        and state.matmul_input_dtype is not None
        and state.matmul_input_dtype.itemsize <= 2
        # A 16-bit MMA fed by a cast from a non-native load (bf16 x int16)
        # takes the non-tcgen05 fallback and keeps the knob; fp8 operands
        # trip the same flag but run on tcgen05.
        and not (
            state.matmul_has_non_tcgen05_operand
            and state.matmul_input_dtype.itemsize == 2
        )
    ):
        # The tcgen05 store splice emits one store per output tile, so a
        # sampled ``epilogue_subtile`` only makes a 16-bit / fp8 candidate
        # fail at codegen (the cluster_m=2 projection already drops it; on
        # one CTA it cost 16 of the 165 compiles of the fp8 512x1024x512
        # cold autotune). fp32 keeps the knob, which there selects the
        # exact SIMT lowering.
        config.pop("epilogue_subtile", None)
    if (
        state.search_enabled
        and config.get("tcgen05_cluster_m", 1) == 1
        and config.get("tcgen05_cluster_n", 1) == 2
    ):
        # The validated N multicast needs the two-CTA M family. A
        # one-CTA sample must retain its geometry with no N multicast;
        # explicit configurations still go through the unchanged guard.
        config["tcgen05_cluster_n"] = 1
    _fix_ab_stages_three_search_config(state, config)
    _fix_target1_tvm_ffi_search_config(state, config)
    _fix_aux_tma_full_tile_search_config(state, config)
    _fix_with_scheduler_search_config(state, config)
    _fix_aux_tma_search_config(state, config)
    # Cycle 97: budget-aware ab-stages admission for the lifted for_search
    # cap. Runs after the family projections (FFI / gelu / aux-TMA full-tile)
    # have set their validated stage tuple, so a directly-SAMPLED ab=3 that no
    # projection claimed — and that does not fit (residual/source-C ring
    # overflow, or cluster_m=1 256x256 bare-AB overflow) — is demoted to 2 on
    # the DEFAULT-layout full-tile path before codegen. The plain silu/gelu
    # ab=3 winner (no source-C, cluster_m=2) is preserved.
    _fix_ab_stages_search_config(state, config)
    # Final c-stages admission: demote a directly-sampled (or any unclaimed)
    # deeper C ring on the canonical 256x256 DEFAULT-layout path that does
    # not fit AB+C under the B200 cap. Runs after the family fixups so their
    # validated c=4 (residual producer projection above; edge/seed families,
    # which this gate's scope excludes) is set first.
    _fix_c_stages_search_config(state, config)
    # A sampled ``pre_acc_wait`` stages its rows next to the final rings;
    # demote it where the stage does not fit (the seeds' gate, applied to
    # the projection).
    _fix_rowvec_stage_search_config(state, config)
    # The epilogue subtile, warp groups and auxiliary prefetch ring are
    # re-judged on the projected geometry ahead of the ring pricing they
    # feed (a (128, 32) subtile halves each ring; a second group doubles
    # the stages).
    _normalize_epilogue_groups(state, config, fix_invalid=True)
    # A kernel with several output stores keeps one C ring per output,
    # each epilogue warp group its own stages; judge the final rings
    # against the whole arena and shallow them where the extra rings
    # overflow.
    _fix_c_ring_search_config(state, config)
    # The epilogue-issued ring was judged before the projections above
    # moved the tile (a C-input warp's neighbour of the ``epi_tma``
    # default widens the pair to ``cta_group="auto"``); re-judge its AB
    # stages on the final geometry.
    _normalize_epi_tma(state, config, fix_invalid=True)
    _normalize_col_reduction_sink(state, config, fix_invalid=True)
    # Re-enforce the operand-prologue envelope after post-pid-type family
    # projections (e.g. cluster_m=2 demotion or stage clamps) so no sampled
    # prologue config exits normalization with an invalid tile/cluster/stage
    # combination that silently falls back to a scalar SIMT loop.
    _normalize_prologue_config(state, config, fix_invalid=True)
    # CLC admission depends on the projected cluster/pid/strategy tuple
    # above, including the scheduler/c-input warp fix-ups.
    _fix_clc_persistence_search_config(state, config)
    _validate_sched_stage_count_config(state, config, fix_invalid=True)
    _validate_clc_query_pacing_config(state, config, fix_invalid=True)
    _validate_cta_group_config(state, config, fix_invalid=True)
    _validate_direct_entry_ab_stage_envelope(state, config, fix_invalid=True)


def _clustered_launch_loop_order_entries(
    state: CuteTcgen05Config, config: dict[str, object]
) -> list[int] | None:
    """``loop_orders`` entry of each clustered GEMM launch of a chain.

    ``LoopOrderSpec`` entries exist only for tile loops over two or more
    block ids (a 1-D phase owns none), so a launch's entry is never its
    root position: it is the spec over exactly the launch's (m, n) grid
    block ids.  ``None`` when some clustered launch has no unique such
    entry; the caller then binds the whole config's raster.
    """
    specs = state.config_spec.loop_orders
    entries: list[int] = []
    for (m_block_id, n_block_id, _k_block_id), pid_type in zip(
        state.materialized_matmul_block_ids,
        surface._region_pid_types(state, config),
        strict=True,
    ):
        if pid_type == "flat":
            continue
        matches = [
            index
            for index, spec in enumerate(specs)
            if set(spec.block_ids) == {m_block_id, n_block_id}
        ]
        if len(matches) != 1:
            return None
        entries.append(matches[0])
    return entries


def _grouped_mn_pair_on_m_fringe(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    """Whether a two-peer M,N worklist runs the M-edge scheduler.

    Two N peers walk complete physical N clusters and K tiles
    (``_fix_grouped_mn_worklist_search_config``), which leaves the M-only
    fringe: ``cute_mma`` judges it on the logical tile, rows that do not
    fill the M tile over columns that fill the N tile.
    """
    if (
        config.get("tcgen05_cluster_n", 1) != 2
        or config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
        != TCGEN05_GROUPED_MODE_WORKLIST_NM
        or config.get("tcgen05_grouped_worklist_orientation", "nm") != "mn"
    ):
        return False
    view = facts._matmul_config_view(state, config)
    if view is None:
        return False
    block_sizes, m_index, n_index, _ = view
    bm, bn = block_sizes[m_index], block_sizes[n_index]
    return (
        type(bm) is int
        and type(bn) is int
        and any(
            facts._config_block_index(state, fact.m_block_id) == m_index
            and facts._config_block_index(state, fact.n_block_id) == n_index
            and fact.static_m is not None
            and fact.static_n is not None
            and fact.static_m % bm != 0
            and fact.static_n % bn == 0
            for fact in state.config_spec.matmul_facts
        )
    )


def _fix_edge_swizzle_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """Return an edge or K-tail sample's swizzle to 1 where nothing runs it.

    Only a persistent walk's tile scheduler reads
    ``tcgen05_l2_swizzle_size``: a flat kernel is the same code at any
    value, and two samples differing only in it would be the same kernel
    twice. Under ``tcgen05_cluster_n=2`` the edge and K-tail families
    refuse any swizzle (``cute_mma``: their split full/fringe scheduler
    does not compose with it), the adaptive panel raster of a grouped M,N
    worklist included. Runs after the body, whose projections may still
    change the pid type and the cluster.
    """
    if not state.search_enabled:
        return
    if GROUPED_PANEL_ALTERNATE_KEY in config and _grouped_mn_pair_on_m_fringe(
        state, config
    ):
        # The second panel width is a swizzle of its own, refused like the
        # primary one below; without it the ratio has nothing to alternate.
        config.pop(GROUPED_PANEL_ALTERNATE_KEY)
        config.pop(GROUPED_PANEL_RATIO_KEY, None)
    if config.get(TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY, 1) == 1:
        return
    if not facts._has_any_matmul_fact_edge_tile(state, config):
        return
    persistent = ("persistent_blocked", "persistent_interleaved")
    # A flat ordered chain whose GEMM launches run persistent
    # (``tcgen05_region_pid_types``) shares the swizzle with them.
    walks_persistent = config.get("pid_type") in persistent or any(
        pid_type in persistent for pid_type in surface._region_pid_types(state, config)
    )
    if walks_persistent and config.get("tcgen05_cluster_n", 1) == 1:
        return
    config[TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY] = 1


def _fix_persistent_grid_cap_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """Return the grid cap to its default where the projected tuple makes it inert.

    The projections above may reset ``tcgen05_cluster_n`` to 1 (one-CTA
    samples, odd N tile counts) or leave a non-persistent walk; the knob
    then has no effect, and two samples differing only in it would be the
    same kernel twice. Keep the search schema's canonical representation.
    A fallback-cluster launch (``tcgen05_fallback_cluster``) takes a slot
    per four SMs whatever the cap; strict normalization still accepts an
    explicit cap beside it.
    """
    if TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY not in config:
        return
    live = (
        config.get("tcgen05_cluster_n", 1) == 2
        and tcgen05_cluster_split_k(config) == 1
        and config.get("pid_type") in ("persistent_blocked", "persistent_interleaved")
        and config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
        != Tcgen05PersistenceModel.CLC_PERSISTENT.value
        and config.get(TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY) is not True
    )
    if live:
        return
    if TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY in surface.optional_fragments(
        state, for_search=True
    ):
        config[TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY] = (
            TCGEN05_PERSISTENT_GRID_CAP_DEFAULT
        )
    else:
        config.pop(TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY, None)


def _fix_single_row_policy_a_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """Return ``tcgen05_l2_policy_a`` to ``none`` on a config of a one-row
    GEMM (``single_row_gemm``) that is not the swapped tcgen05 tile. The
    policy is a coordinate of such a search for that tile, whose A is the
    weight it streams (``surface.operand_l2_policy_search_keys``); the
    unswapped tile's A is the one row, where the policy has not been run,
    and the register-MMA family takes none on A
    (``_pin_warp_mma_inert_knobs``)."""
    if (
        state.single_row_gemm
        and config.get(SWAP_AB_KEY) is not True
        and config.get(TCGEN05_L2_POLICY_A_CONFIG_KEY, TCGEN05_L2_POLICY_NONE)
        != TCGEN05_L2_POLICY_NONE
    ):
        config[TCGEN05_L2_POLICY_A_CONFIG_KEY] = TCGEN05_L2_POLICY_NONE


def _fix_persistent_grid_rounds_search_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """Return ``tcgen05_persistent_grid_rounds`` to its default where the
    projected tuple makes it inert (``even_grid_differs`` is False): a
    launch that is not a dense GEMM's static-persistent grid, one with a
    fallback cluster, one whose L2 swizzle pads the schedule, and one for
    which both values launch the same clusters. Two samples differing only
    in an inert value would be the same kernel twice. A launch whose grids
    the config cannot count keeps its value."""
    if TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY not in config:
        return
    if even_grid_differs(state, config) is not False:
        return
    if TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY in surface.optional_fragments(
        state, for_search=True
    ):
        config[TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY] = (
            TCGEN05_PERSISTENT_GRID_ROUNDS_DEFAULT
        )
    else:
        config.pop(TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY, None)


def normalize_strategy(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    if not state.search_enabled:
        return
    default_loop_orders = [
        spec._fill_missing() for spec in state.config_spec.loop_orders
    ]
    loop_orders = config.get("loop_orders", default_loop_orders)
    cluster_shape = (
        config.get("tcgen05_cluster_m", 1),
        config.get("tcgen05_cluster_n", 1),
    )
    # A shared-RHS pair walks [N, M] in the program. A multicast cluster
    # must vary physical N, so its peers share the same A (= B.T) tile.
    if (
        state.dual_b_shared_rhs
        and not state.swap_ab
        and cluster_shape[1] != 1
        and config.get("l2_groupings", [1]) != [1]
    ):
        # The grouped decoder forms N peers on its second PID axis.
        # Our second axis is M, so leave the physical cluster walk alone.
        if not fix_invalid:
            raise InvalidConfig("shared-RHS multicast requires l2_groupings=[1]")
        config["l2_groupings"] = [1]
    # The clustered scheduler binds physical M/N dimensions to work-tile
    # coordinates 0/1. Reordering is safe for a single CTA, but clustered
    # scheduling must become block-ID-aware before those coordinates move.
    # A (2, 1) merged-roots launch is exempt: ``merged_roots`` pairs CTA 0/1
    # via ``tcgen05_merged_tile = tile_idx[0] >> 1`` before decoding each
    # root's 1-D ``virtual_pid`` through that root's own ``loop_orders``.
    # Only the clustered launches are bound: an ordered chain's flat
    # launches (its SIMT phases, a GEMM left ``inherit``) keep their
    # raster.  Each clustered launch's entry is found by its (m, n) block
    # ids; a chain whose clustered launches do not all own such an entry
    # falls back to the whole-config rule below.
    exempt_merged_pair = cluster_shape == (2, 1) and bool(
        config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY)
    )
    if (
        cluster_shape != (1, 1)
        and not exempt_merged_pair
        and state.region_pid_type_search_enabled
        and isinstance(loop_orders, list)
        and len(loop_orders) == len(default_loop_orders)
        and (entries := _clustered_launch_loop_order_entries(state, config)) is not None
    ):
        if any(loop_orders[entry] != default_loop_orders[entry] for entry in entries):
            if fix_invalid:
                repaired = list(loop_orders)
                for entry in entries:
                    repaired[entry] = default_loop_orders[entry]
                config["loop_orders"] = repaired
            else:
                raise InvalidConfig(
                    "non-default loop_orders of a clustered GEMM launch "
                    "require tcgen05 cluster shape (1, 1)"
                )
    elif (
        cluster_shape != (1, 1)
        and not exempt_merged_pair
        and loop_orders != default_loop_orders
    ):
        if fix_invalid:
            config["loop_orders"] = default_loop_orders
        else:
            raise InvalidConfig(
                "non-default loop_orders require tcgen05 cluster shape (1, 1)"
            )
    if cluster_shape[0] == 4:
        # 4x1 B-multicast clusters pair two consecutive M tiles in scheduler
        # order (using vertical raster_along_m=False inside the scheduler);
        # non-trivial L2 grouping or swizzling can split a pair across N tiles.
        l2_groupings = config.get("l2_groupings")
        if (
            isinstance(l2_groupings, list)
            and l2_groupings
            and any(g != 1 for g in l2_groupings)
        ):
            if fix_invalid:
                config["l2_groupings"] = [1] * len(l2_groupings)
            else:
                raise InvalidConfig(
                    "tcgen05_cluster_m=4 requires l2_groupings=[1] (vertical "
                    "raster runs inside the cluster scheduler)"
                )
        if config.get(TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY, 1) != 1:
            if fix_invalid:
                config[TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY] = 1
            else:
                raise InvalidConfig(
                    "tcgen05_cluster_m=4 requires tcgen05_l2_swizzle_size=1"
                )
    pid_type_for_default = config.get("pid_type")
    strategy_validation_fragments = surface.strategy_validation_fragments(state)
    for key, fragment in strategy_validation_fragments.items():
        if key in config:
            config[key] = surface._validate_optional_fragment_value(
                key, fragment, config[key]
            )
        else:
            config[key] = surface.strategy_field_default(
                key, pid_type=pid_type_for_default
            )
    swizzle_keys = {
        TCGEN05_LAYOUT_OVERRIDES_SWIZZLE_A_KEY,
        TCGEN05_LAYOUT_OVERRIDES_SWIZZLE_B_KEY,
    }
    for key in TCGEN05_LAYOUT_OVERRIDES_KEYS:
        if key in config:
            value = config[key]
            if value is None:
                continue
            if key in swizzle_keys:
                if (
                    type(value) is not int
                    or value not in TCGEN05_LEGAL_SMEM_SWIZZLE_BYTES
                ):
                    if fix_invalid:
                        config[key] = None
                    else:
                        raise InvalidConfig(
                            f"{key} must be one of "
                            f"{TCGEN05_LEGAL_SMEM_SWIZZLE_BYTES!r} "
                            f"or None, got {value!r}"
                        )
            elif not (type(value) is int and value > 0):
                if fix_invalid:
                    config[key] = None
                else:
                    raise InvalidConfig(
                        f"{key} must be a positive integer or None, got {value!r}"
                    )
        else:
            config[key] = None
    validate_strategy_invariants(state, config, fix_invalid=fix_invalid)
    if fix_invalid:
        # Strategy validation can reset scheduler/c-input fields for
        # inconsistent user configs. Revalidate aux-TMA after that reset so
        # TMA aux loads do not outlive their producer warp. CLC does not
        # need a matching second pass because the reset path never produces
        # a CLC persistence model.
        _fix_aux_tma_search_config(state, config)
    # The producer warp's AB depth is judged on the final strategy tuple:
    # the invariants above may have reset the warp fields.
    _normalize_aux_producer_ab_stages(state, config, fix_invalid=fix_invalid)
    _normalize_grouped_static_signature_raster(state, config, fix_invalid=fix_invalid)
    _normalize_grouped_static_reserved_sms(state, config)
    _normalize_grouped_full_coverage(
        state, config, fix_invalid=fix_invalid, validate_schedule=True
    )
    _normalize_grouped_row_union(
        state, config, fix_invalid=fix_invalid, validate_schedule=True
    )
    if fix_invalid:
        # The flat warp controls are independent sampling coordinates; they
        # do not select a different native worklist. Explicit config
        # validation keeps its own thread-layout and collective contracts.
        _fix_grouped_worklist_warp_choices(state, config)
    # Every 2x2 cluster family walks whole pairs of N tiles; judged here
    # on the final tile (the search projections above may have moved
    # block_n), ahead of the fanout so a repaired cluster keeps its
    # fanout.
    _validate_cluster_n_pairs_n_tiles(state, config, fix_invalid=fix_invalid)
    _normalize_epilogue_fanout(
        state, config, fix_invalid=fix_invalid, validate_schedule=True
    )
    # The epilogue warp groups of a two-output kernel ride on the shared
    # fanout; re-judged after the fanout's own admission and ahead of the
    # ring pricing (a dropped second group halves the C rings, a lone
    # group's one-stage ring deepens to two).
    _normalize_epilogue_groups(state, config, fix_invalid=fix_invalid)
    # A kernel with several output stores keeps one C ring per output,
    # each epilogue warp group its own stages; the search's fix pass
    # shallowed its samples above, so this refuses only an explicit config
    # whose rings provably overflow the arena.
    _normalize_c_rings(state, config, fix_invalid=fix_invalid)
    if (
        fix_invalid
        and config.get(TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY) is True
        and not aux_fragment_hoist_admissible(state, config)
    ):
        # ``normalize_pre_pid_type`` judged the hoist on the sampled tile
        # and recipe; the search's geometry projections (the canonical
        # 256x256 pair of ``_fix_cluster_m2_search_config``, the aux-TMA
        # full-tile regime) ran after it, so the hoist's fragment budget,
        # placement and load mode are re-judged on the final config for
        # every kernel: the repaired config has to be a fixed point of
        # strict normalization (the autotuner compiled such neighbours of
        # the 256x128 hoist witness and lost them to the strict refusal).
        config[TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY] = False
    # ``fix_search_config`` judged a sampled split on the repaired tuple;
    # the strict pass judges an explicit one here, on the same facts.
    _normalize_split_k_cluster(state, config, fix_invalid=fix_invalid)
    _normalize_split_k(state, config, fix_invalid=fix_invalid)
    _normalize_split_k_exchange(state, config, fix_invalid=fix_invalid)
    _normalize_standalone_clc_grid_z(state, config, fix_invalid=fix_invalid)
    _normalize_fallback_cluster(state, config, fix_invalid=fix_invalid)
    if fix_invalid:
        _fix_grouped_worklist_cluster_n(state, config)
        # ``_validate_cluster_n_pairs_n_tiles`` above may have dropped a
        # sampled N cluster whose tile count is odd; the persistent grid
        # cap ``fix_search_config`` judged live on that cluster is inert
        # on the final tuple and strict normalization refuses it, so it
        # is re-judged here, after the split and the fallback it reads
        # (same fixed-point rule as the hoist above).
        _fix_persistent_grid_cap_search_config(state, config)
    # A merged launch's root decodes are judged on the final tuple: the
    # search's projections above may have moved a block size, and a
    # clustered launch takes the default loop orders, which choose the axis
    # a decode groups.
    _normalize_merged_root_rasters(state, config, fix_invalid=fix_invalid)
    # the repairs above may move a members loop's or a swapped GEMM's
    # config off its schedule
    _normalize_member_group(state, config, fix_invalid=fix_invalid)
    _normalize_k_parts(state, config, fix_invalid=fix_invalid)
    _normalize_swap_ab_clusters(state, config, fix_invalid=fix_invalid)
    _normalize_swap_ab_knob(state, config, fix_invalid=fix_invalid)
    if fix_invalid:
        # (last: whether the launch takes more than one round, and which
        # grid it keeps, is the final tuple's, which the repairs above may
        # still move; same fixed-point rule as the grid cap)
        _fix_persistent_grid_rounds_search_config(state, config)
        _fix_single_row_policy_a_search_config(state, config)
