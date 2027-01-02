"""The CuTe backend's ``BackendSearchSurface``: keys, fields, normalization, seeds.

``CuteSearchSurface`` is what ``CuteBackend.config_spec_extension()`` returns:
the stateless object ``ConfigSpec`` calls at the fixed positions of its flat
field table and its ``normalize`` pipeline (see
``helion/autotuner/search_surface.py`` for the phase order).  The functions
below are the former CuTe methods of ``ConfigSpec``, taking the spec they used
to be bound to; the flash and mma_dag families live in ``flash_surface`` and
``mma_dag_surface``, the key tables in ``config_keys``."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
import itertools
import logging
import math
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import NamedTuple
from typing import cast

import torch

from .... import _compat
from ...._utils import next_power_of_2
from ...._utils import prev_power_of_2
from ...._utils import widest_halvable
from ....autotuner.benchmarking import times_replay_bursts
from ....autotuner.block_id_sequence import flattened_entries
from ....autotuner.compiler_refinement import compiler_refinement_policy
from ....autotuner.config_fragment import BooleanFragment
from ....autotuner.config_fragment import ConfigSpecFragment
from ....autotuner.config_fragment import EnumFragment
from ....autotuner.config_spec import _CUTE_LANE_UNROLL_CHOICES
from ....autotuner.config_spec import ReductionLoopSpec
from ....autotuner.config_spec import _as_sequence
from ....autotuner.config_spec import fit_thread_count
from ....autotuner.config_spec import generic_block_size_default
from ....autotuner.search_surface import BackendSearchSurface
from ....exc import InvalidConfig
from ...per_thread_planning import fit_reduction_threads
from ...per_thread_planning import fit_rolled_threads
from ..affine_vector_io import PACKET_DTYPES
from ..affine_vector_io import REALIGNED_PACKET_BYTES
from ..bf16_kv_attention_config import BF16_KV_ATTENTION_CHOICES
from ..bf16_kv_attention_config import normalize_bf16_kv_attention_config
from ..block_scaled_config import ACCUMULATOR_STAGES
from ..block_scaled_config import GATED_LANE_PAIRS_KEY
from ..block_scaled_config import RETAIN_RHS_KEY
from ..block_scaled_config import ROW_SCALE_REUSE_KEY
from ..block_scaled_config import batched_block_scaled_grid
from ..block_scaled_config import block_scaled_choices
from ..block_scaled_config import check_sm120_scaled_mma
from ..block_scaled_config import default_scaled_mma
from ..block_scaled_config import normalize_block_scaled_config
from ..block_scaled_config import possible_row_placement
from ..block_scaled_config import sm120_block_scaled_choices
from ..block_scaled_config import sm120_native_only_pid_type
from ..block_scaled_config import sm120_search_choices
from ..cache_hint_forms import L2_POLICY_FORMS
from ..cache_hint_forms import STAGED_LOAD_L2_HINTS
from ..cache_hint_forms import GroupedTmaPolicySlot
from ..cache_hint_forms import uniform_staged_load_policy
from ..companion_config import companion_search_fields
from ..companion_config import companion_state_of
from ..companion_config import enter_companion_config
from ..companion_config import finalize_companion_config
from ..companion_config import normalize_companion_config
from ..companion_config import override_companion_roots
from ..cooperative_grid_init import grid_init_carrier
from ..cooperative_grid_init import grid_init_surface
from ..cute_flash import FLASH_KV_STAGE_KEY
from ..cute_flash import FLASH_PIPELINE_FAMILY_KEY
from ..cute_flash_bwd_row_mma import FLASH_BWD_FA4_FAMILY
from ..cute_flash_bwd_row_mma import FLASH_BWD_FAMILIES
from ..cute_flash_bwd_row_mma import FLASH_BWD_FAMILY_KEY
from ..cute_flash_bwd_row_mma import FLASH_BWD_ROW_KV_CHOICES
from ..cute_flash_bwd_row_mma import FLASH_BWD_ROW_KV_KEY
from ..cute_flash_bwd_row_mma import FLASH_BWD_ROW_Q_CHUNK_CHOICES
from ..cute_flash_bwd_row_mma import FLASH_BWD_ROW_Q_CHUNK_KEY
from ..cute_flash_bwd_row_mma import FLASH_BWD_ROW_Q_SPLIT_CHOICES
from ..cute_flash_bwd_row_mma import FLASH_BWD_ROW_Q_SPLIT_KEY
from ..cute_flash_bwd_row_mma import flash_bwd_row_search_grid
from ..cute_mma_dag import MMA_DAG_AUX_KEY
from ..cute_mma_dag import MMA_DAG_BOUNDARY_PREFETCH_AHEAD_KEY
from ..cute_mma_dag import MMA_DAG_BOUNDARY_PREFETCH_COLD_KEY
from ..cute_mma_dag import MMA_DAG_BOUNDARY_PREFETCH_KEY
from ..cute_mma_dag import MMA_DAG_CHAIN_GROUPS_KEY
from ..cute_mma_dag import MMA_DAG_CLUSTER_KEY
from ..cute_mma_dag import MMA_DAG_DERIVED_KEY
from ..cute_mma_dag import MMA_DAG_EARLY_TMEM_RETIREMENT_KEY
from ..cute_mma_dag import MMA_DAG_EPILOGUE_KEY
from ..cute_mma_dag import MMA_DAG_EXCHANGE_KEY
from ..cute_mma_dag import MMA_DAG_FIXUP_SETTLE_KEY
from ..cute_mma_dag import MMA_DAG_KEY
from ..cute_mma_dag import MMA_DAG_KEY_CLIP_KEY
from ..cute_mma_dag import MMA_DAG_KEYS
from ..cute_mma_dag import MMA_DAG_LOADS_KEY
from ..cute_mma_dag import MMA_DAG_LOOKAHEAD_KEY
from ..cute_mma_dag import MMA_DAG_PARTITION_ITEM
from ..cute_mma_dag import MMA_DAG_PARTITION_KEY
from ..cute_mma_dag import MMA_DAG_PARTITION_SKEW_KEY
from ..cute_mma_dag import MMA_DAG_PASS_WARPS_KEY
from ..cute_mma_dag import MMA_DAG_PERSISTENT_KEY
from ..cute_mma_dag import MMA_DAG_PROBABILITY_SCHEDULE_KEY
from ..cute_mma_dag import MMA_DAG_QUERY_TMA_KEY
from ..cute_mma_dag import MMA_DAG_RELEASE_LEAD_KEY
from ..cute_mma_dag import MMA_DAG_RING_PREFETCH_KEY
from ..cute_mma_dag import MMA_DAG_SIDE_KEY
from ..cute_mma_dag import MMA_DAG_SLEEP_WAITS_KEY
from ..cute_mma_dag import MMA_DAG_SLOT_RELEASE_KEY
from ..cute_mma_dag import MMA_DAG_SPLIT_KEY
from ..cute_mma_dag import MMA_DAG_STAGES_KEY
from ..cute_mma_dag import MMA_DAG_STORE_KEY
from ..cute_mma_dag import MMA_DAG_UNROLL_KEY
from ..cute_mma_dag import MMA_DAG_V_LAG_KEY
from ..cute_mma_dag import MMA_DAG_VALUE_METADATA_READ_OVERLAP_KEY
from ..cute_mma_dag import MMA_DAG_VALUE_METADATA_SKIP_KEY
from ..cute_mma_dag import MMA_DAG_WARPS_KEY
from ..cute_mma_dag import paged_attention_boundary_prefetch_ahead_choices
from ..cute_mma_dag import paged_attention_boundary_prefetch_choices
from ..cute_mma_dag import paged_attention_boundary_prefetch_cold_choices
from ..cute_mma_dag import paged_attention_early_retirement_default
from ..cute_mma_dag import paged_attention_page_order_choices
from ..cute_mma_dag import paged_attention_partition_look_choices
from ..cute_mma_dag import paged_attention_value_ring_choices
from ..cute_mma_dag import paged_attention_value_ring_tiles_choices
from ..cute_mma_dag import paired_output_stores
from ..cute_register_subblocks import COLSIDE_KEY as RSB_COLSIDE_KEY
from ..cute_register_subblocks import KEY as RSB_KEY
from ..cute_register_subblocks import KEYS as RSB_KEYS
from ..cute_register_subblocks import MASK_KEY as RSB_MASK_KEY
from ..cute_register_subblocks import PREFETCH_KEY as RSB_PREFETCH_KEY
from ..cute_register_subblocks import ROLL_KEY as RSB_ROLL_KEY
from ..cute_register_subblocks import WARPS_KEY as RSB_WARPS_KEY
from ..cute_warp_mma_gemm import MATMUL_FAMILY_TCGEN05
from ..cute_warp_mma_gemm import MATMUL_FAMILY_WARP_MMA
from ..cute_warp_mma_gemm import WARP_MMA_FAMILY_KEY
from ..cutedsl_compat import fixed_l2_evict_last_store_policy_supported
from ..cutedsl_compat import hinted_cp_async_available
from ..cutedsl_compat import readonly_packet_load_supported
from ..direct_affine_plan import DIRECT_AFFINE_ORDINARY_SCHEDULE
from ..direct_affine_plan import direct_affine_schedule_choices
from ..emitters.lane_packets import _CUTE_BYTE_PACKET_WIDTHS
from ..fragment_launch import fragment_option_fits_shared_block
from ..fragment_mma_dot import FRAGMENT_MMA_K_THREADS
from ..fragment_mma_dot import FRAGMENT_MMA_KEY
from ..fragment_mma_dot import FRAGMENT_MMA_ROW_THREADS
from ..fragment_mma_dot import byte_row_conversion_capability
from ..gathered_launch import GATHERED_SEED_THREADS
from ..gathered_launch import gathered_launch_compatible
from ..gathered_panel_layout import RING_STAGES
from ..gathered_panel_layout import STAGED_VALUE_WIDTHS
from ..loop_launch_config import CONFIGS_KEY as LOOP_CONFIGS_KEY
from ..loop_launch_config import enter_loop_configs
from ..loop_launch_config import loop_config_fields
from ..loop_launch_config import separate_config
from ..nested_reductions import keep_nested_reductions_whole
from ..nested_reductions import keeps_nested_reduction_whole
from ..nvfp4_attention_config import NVFP4_ATTENTION_CHOICES
from ..nvfp4_attention_config import normalize_nvfp4_attention_config
from ..packet_scans import plan_packet_scan
from ..packet_store_policy import store_policy_reaches_a_packet
from ..paged_attention_page_order import MMA_DAG_CLIPPED_PAGE_LEAD_KEY
from ..paged_attention_page_order import MMA_DAG_PAGE_ORDER_KEY
from ..paged_attention_page_order import MMA_DAG_PAGE_ORDER_SOURCE
from ..paged_attention_prefetch import BOUNDARY_PREFETCH_SIBLING
from ..paged_attention_registers import MMA_DAG_REGISTER_QUOTAS_KEY
from ..paged_attention_release import MMA_DAG_RELEASE_LEAD_DEFAULT
from ..paged_attention_shared_memory import MMA_DAG_PARTITION_LOOK_GROUP
from ..paged_attention_shared_memory import MMA_DAG_PARTITION_LOOK_KEY
from ..paged_attention_shared_memory import MMA_DAG_VALUE_RING_KEY
from ..paged_attention_shared_memory import MMA_DAG_VALUE_RING_TILES_KEY
from ..paged_attention_shared_memory import PAIRED_DEFAULT_VALUE_RING
from ..pdl_release import CUTE_PDL_CAPTURE_DEFAULT
from ..pdl_release import CUTE_PDL_CAPTURE_OVERLAP_KEY
from ..pdl_release import CUTE_PDL_DEFER_WAIT_KEY
from ..pdl_release import CUTE_PDL_DETACH_KEY
from ..pdl_release import CUTE_PDL_RELEASE_CHOICES
from ..pdl_release import CUTE_PDL_RELEASE_DEFAULT
from ..pdl_release import CUTE_PDL_SPREAD_KEY
from ..pdl_release import capture_policy_available
from ..ragged_k_gemm_config import RAGGED_K_CONFIG_KEYS
from ..ragged_k_gemm_config import RAGGED_K_KEY
from ..ragged_k_gemm_config import RAGGED_K_SM100_CONFIG_KEYS
from ..ragged_k_gemm_config import RAGGED_K_SM100_MODE_KEY
from ..ragged_k_gemm_config import finalize_ragged_k_config
from ..ragged_k_gemm_config import normalize_ragged_k_config
from ..ragged_k_gemm_config import normalize_ragged_k_sm100_config
from ..ragged_k_gemm_config import ragged_k_facts_of
from ..ragged_k_gemm_config import ragged_k_search_fields
from ..ragged_k_gemm_config import ragged_k_sm100_facts_of
from ..ragged_k_gemm_config import ragged_k_sm100_search_fields
from ..reduction_lanes import THREADED_SEQUENCES
from ..reduction_lanes import WARP_THREADS
from ..reduction_lanes import fits_row_packets
from ..reduction_lanes import looped_reduction_lanes
from ..reduction_lanes import requested_lane_unroll
from ..reduction_lanes import sequence_tile_holds_warp_lanes
from ..reduction_lanes import slice_packet_rounds
from ..reduction_lanes import synthetic_reduction_lanes
from ..reduction_lanes import takes_slice_packets
from ..reduction_lanes import tiled_row_threads
from ..reduction_lanes import unrolled_masked_row_lanes
from ..reduction_lanes import whole_vector_lanes
from ..ring_mma_dot import RING_DEFAULT_SPLIT
from ..ring_mma_dot import RING_DEFAULT_STAGES
from ..ring_mma_dot import RING_MMA_KEY
from ..ring_mma_dot import RING_SPLIT_CHOICES
from ..ring_mma_dot import RING_SPLIT_KEY
from ..ring_mma_dot import RING_STAGE_CHOICES
from ..ring_mma_dot import RING_STAGES_KEY
from ..ring_mma_dot import ring_mma_geometry_reason
from ..ring_mma_dot import ring_mma_smem_budget
from ..row_carry_stripes import stripe_tiles
from ..row_carry_terms import can_unroll_carry
from ..row_lookahead_config import ROW_LOOKAHEAD_STAGES
from ..row_lookahead_config import row_lookahead_config_refusal
from ..scalar_store_policy import DESCRIPTOR_POLICIES as SCALAR_DESCRIPTOR_POLICIES
from ..scalar_store_policy import SCALAR_STORE_POLICIES
from ..scalar_store_policy import SCALAR_STORE_POLICY_KEY
from ..selection.ordered_selection import FULL_PRECISION_DTYPES
from ..selection.ordered_selection import INTEGER_SELECTION_DTYPES
from ..selection.radix_selection_config import ALGORITHM_KEY as RADIX_ALGORITHM_KEY
from ..selection.radix_selection_config import ALGORITHMS as RADIX_ALGORITHMS
from ..selection.radix_selection_config import BOOLEAN_KEYS as RADIX_BOOLEAN_KEYS
from ..selection.radix_selection_config import CONFIG_KEYS as RADIX_CONFIG_KEYS
from ..selection.radix_selection_config import (
    GEOMETRY_CHOICES as RADIX_GEOMETRY_CHOICES,
)
from ..selection.radix_selection_config import HISTOGRAM_KEY as RADIX_HISTOGRAM_KEY
from ..selection.radix_selection_config import HISTOGRAM_MODES as RADIX_HISTOGRAM_MODES
from ..selection.radix_selection_config import (
    PIPELINE_CHOICES as RADIX_PIPELINE_CHOICES,
)
from ..selection.radix_selection_config import normalize_radix_selection
from ..split_k_cluster import validate_cluster_config
from ..split_k_cluster_config import FINALIZER_KEY as SPLIT_K_FINALIZER_KEY
from ..split_k_cluster_config import FINALIZER_WARPS
from ..split_k_cluster_config import SCHEDULE_KEY as SPLIT_K_SCHEDULE_KEY
from ..split_k_cluster_config import SCHEDULES as SPLIT_K_SCHEDULES
from ..split_k_cluster_config import normalize_cluster_finalizer
from ..split_k_cluster_config import normalize_cluster_schedule
from ..split_k_workspace_config import (
    ATOMIC_EPILOGUE_KEY as SPLIT_K_ATOMIC_EPILOGUE_KEY,
)
from ..split_k_workspace_config import PARTIALS_KEY as SPLIT_K_PARTIALS_KEY
from ..split_k_workspace_config import PARTITIONS_KEY as SPLIT_K_PARTITIONS_KEY
from ..split_k_workspace_config import STAGES_KEY as SPLIT_K_STAGES_KEY
from ..split_k_workspace_config import WORKSPACE_KEY as SPLIT_K_WORKSPACE_KEY
from ..split_k_workspace_config import normalize_workspace_config
from ..split_k_workspace_config import workspace_search_fields
from ..split_k_workspace_config import workspace_tile_n_choices_of
from ..strategies import TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY
from ..target_facts import widest_packet_bytes
from ..tcgen05_config import CuteTcgen05Config
from ..tcgen05_config import repair
from ..tcgen05_config import seeds
from ..tcgen05_config import surface
from ..tcgen05_config.knobs import GROUPED_SPECIALIZED_INT
from ..tcgen05_constants import TCGEN05_GROUPED_MODE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_MODE_WORKLIST_NM
from ..tcgen05_constants import TCGEN05_L2_POLICY_CONFIG_KEYS
from ..tcgen05_constants import TCGEN05_L2_POLICY_NONE
from ..tcgen05_constants import TCGEN05_PROLOGUE_PRECOPY_CONFIG_KEY
from ..tcgen05_flat_grouped_config import CONVERTER_WARPS as GROUPED_RNA_WARPS
from ..tcgen05_flat_grouped_config import K_KEY as GROUPED_RNA_K_KEY
from ..tcgen05_flat_grouped_config import PREFIX_SCAN_KEY as GROUPED_PREFIX_SCAN_KEY
from ..tcgen05_flat_grouped_config import PREFIX_SCANS as GROUPED_PREFIX_SCANS
from ..tcgen05_flat_grouped_config import (
    RESIDENT_CTAS_KEY as GROUPED_RNA_RESIDENT_CTAS_KEY,
)
from ..tcgen05_flat_grouped_config import STAGES_KEY as GROUPED_RNA_STAGES_KEY
from ..tcgen05_flat_grouped_config import WARPS_KEY as GROUPED_RNA_WARPS_KEY
from ..tcgen05_flat_grouped_config import normalize_grouped_rna_config
from ..tcgen05_grouped_descriptors import DESCRIPTOR_KEY
from ..tcgen05_grouped_descriptors import DYNAMIC
from ..tcgen05_grouped_descriptors import WRAPPED
from ..tcgen05_tma_rn import AUTO as CUTE_MMA_F32_AUTO
from ..tcgen05_tma_rn import CONVERSION_KEY as CUTE_MMA_F32_CONVERSION_KEY
from ..tcgen05_tma_rn import TMA_RN as CUTE_MMA_F32_TMA_RN
from ..tcgen05_tma_rn import WARP_RAW as CUTE_MMA_F32_WARP_RAW
from ..thread_budget import CUTE_REGISTER_TILE_MAX_ELEMENTS
from ..thread_budget import MAX_THREAD_BLOCK_DIMS
from ..tile_packing import TILES_PER_BLOCK_CHOICES
from ..tile_packing import packed_grid_block
from ..unpadded_rows import unpadded_row_layout
from ..warp_carry_packet import has_carry_packet
from ..warp_carry_packet import uses_warp_carry
from ..warp_carry_packet import warp_carry_tile
from ..warp_row_dot_spec import row_dot_geometry
from ..warp_row_unroll import unrolled_row_geometry
from .config_generation_ext import CuteConfigGenerationExtension
from .config_generation_ext import launch_release_measured
from .config_keys import ATOMIC_ADD_SLOTS_CHOICES
from .config_keys import ATOMIC_ADD_SLOTS_KEY
from .config_keys import COMPACT_ROWS_KEY
from .config_keys import CUTE_AFFINE_SCAN_SCHEDULE_KEY
from .config_keys import CUTE_ASM_PACKETS_KEY
from .config_keys import CUTE_CHUNK_PREPARE_SCHEDULE_KEY
from .config_keys import CUTE_CHUNK_RECURRENCE_DV_PARTITIONS_KEY
from .config_keys import CUTE_CHUNK_RECURRENCE_REGISTER_CAP_KEY
from .config_keys import CUTE_COMPILER_PIPELINE_CHOICES
from .config_keys import CUTE_COMPILER_PIPELINE_KEY
from .config_keys import CUTE_CONFIG_KEYS
from .config_keys import CUTE_DEBUG_KEYS
from .config_keys import CUTE_FRAGMENT_KEYS
from .config_keys import CUTE_GDN_RECURRENCE_EPILOGUE_WARPS_KEY
from .config_keys import CUTE_GDN_RECURRENCE_MMA_M_KEY
from .config_keys import CUTE_GDN_RECURRENCE_STAGES_KEY
from .config_keys import CUTE_GDN_RECURRENCE_TOKEN_GROUPS_KEY
from .config_keys import CUTE_IMPLICIT_DEFAULT_KEYS
from .config_keys import CUTE_LOAD_HINT_FORM_KEYS
from .config_keys import CUTE_MASKED_PACKETS_KEY
from .config_keys import CUTE_MIXED_TILE_ORDER_KEY
from .config_keys import CUTE_POINTER_PACKETS_KEY
from .config_keys import CUTE_SCAN_WARP_TOTALS_KEY
from .config_keys import CUTE_TOPK_CHOICES
from .config_keys import DIRECT_INDEXED_PACKETS_KEY
from .config_keys import EARLY_INDEXED_INPUT_KEY
from .config_keys import GRID_INIT_KEY
from .config_keys import INDEXED_ROW_EPILOGUE_KEY
from .config_keys import ORDERED_COLUMN_PAIRS_KEY
from .config_keys import PHASE_PARTICIPATION_KEY
from .config_keys import PIPELINE_ROW_PACKET_CHOICES
from .config_keys import PIPELINE_ROW_PACKETS_KEY
from .config_keys import REUSE_INDEXED_INPUT_KEY
from .config_keys import ROW_DOT_KEY
from .config_keys import ROW_LOOKAHEAD_KEY
from .config_keys import SELECTION_HANDOFF_KEY
from .config_keys import SPARE_ROW_PREFETCH_KEY
from .config_keys import STAGED_GRID_KEY
from .config_keys import STAGED_INDEXED_ROWS_KEY
from .config_keys import UNROLL_WARP_ROWS_KEY
from .config_keys import VALID_CUTE_CHUNK_PREPARE_SCHEDULES
from .config_keys import VALID_CUTE_CHUNK_RECURRENCE_REGISTER_CAPS
from .config_keys import _cute_chunk_recurrence_config_is_safe
from .flash_surface import _cute_flash_autotune_fragments
from .flash_surface import _normalize_cute_flash
from .flash_surface import _normalize_cute_flash_bwd
from .flash_surface import _normalize_cute_flash_gated
from .flash_surface import _pre_normalize_cute_flash_block_sizes
from .flash_surface import _resolve_cute_flash_config
from .flash_surface import cute_flash_bwd_seed_configs
from .flash_surface import cute_flash_gated_seed_configs
from .flash_surface import cute_flash_seed_configs
from .flash_surface import fingerprint_extra
from .flash_surface import pdl_searched
from .flash_surface import prepare_config_generation_overrides
from .flash_surface import prepare_override_normalization
from .heuristic_search_policy import cute_heuristic_policy
from .heuristics.cute_fragment_register_lanes import AUTO as AUTOMATIC_LANES
from .heuristics.cute_fragment_register_lanes import CHOICES as REGISTER_LANE_CHOICES
from .heuristics.cute_fragment_topk_network import active_network_roots
from .indexed_row_epilogue import reusable_row_axes
from .indexed_row_epilogue import supports_row_epilogue
from .loop_axes import cute_loop_axes
from .mma_dag_surface import CAPTURE_POLICY
from .mma_dag_surface import CAPTURE_POLICY_REQUIREMENTS
from .mma_dag_surface import PAIRED_CAPTURE_SCHEDULE
from .mma_dag_surface import PAIRED_NEED_DEFAULTS
from .mma_dag_surface import _normalize_cute_mma_dag
from .mma_dag_surface import _normalize_cute_register_subblocks
from .mma_dag_surface import boundary_prefetch_ahead_needs
from .mma_dag_surface import boundary_prefetch_cold_needs
from .mma_dag_surface import boundary_prefetch_needs
from .mma_dag_surface import capture_overlap_eligible
from .mma_dag_surface import carried_capture_policies
from .mma_dag_surface import carries_capture_overlap
from .mma_dag_surface import drop_paired_knob_pins
from .mma_dag_surface import kept_capture_policy
from .mma_dag_surface import key_clip_choices
from .mma_dag_surface import mma_dag_owner_reference
from .mma_dag_surface import normalize_value_metadata_options
from .mma_dag_surface import page_order_needs
from .mma_dag_surface import paired_capture_schedule
from .mma_dag_surface import partition_look_needs
from .mma_dag_surface import rederive_overridden_key_clip
from .mma_dag_surface import take_overridden_partition_transport
from .mma_dag_surface import value_ring_needs
from .mma_dag_surface import value_ring_tiles_needs
from .split_merge import split_merge_admitted

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from torch.fx import Node

    from ....autotuner.block_id_sequence import BlockIdSequence
    from ....autotuner.config_generation import ConfigGeneration
    from ....autotuner.config_generation import FlatConfig
    from ....autotuner.config_spec import BlockSizeSpec
    from ....autotuner.config_spec import ConfigSpec
    from ....autotuner.config_spec import MatmulFact
    from ....autotuner.config_spec import MemoryOpFact
    from ....autotuner.heuristic_policy import HeuristicPolicy
    from ....runtime.config import Config
    from ...device_ir import DeviceIR
    from ..loop_nesting import TileLoopPath


log = logging.getLogger(__name__)


def _search_produced() -> bool:
    """Whether the config being normalized is the autotuner's: one it
    compiles to measure (``benchmark_provider._SEARCHING_CANDIDATES``) or
    the shared winner ``autotune_multi`` installs on every case
    (``_INSTALLING_SHARED_WINNER``).  Bound at call time: the benchmark
    provider imports the backends this module belongs to."""
    from ....autotuner.benchmark_provider import _INSTALLING_SHARED_WINNER
    from ....autotuner.benchmark_provider import _SEARCHING_CANDIDATES

    return _SEARCHING_CANDIDATES.get() or _INSTALLING_SHARED_WINNER.get()


# How an fp32 quotient by a loop-invariant divisor, an elementwise fp32
# quotient and an fp32 square root are lowered
# (``_normalize_cute_exact_div_form``); ``guard`` was retired (a per-element
# branch whose code shape changed ptxas's contraction of the surrounding fp32
# chains, so it was not bit identical to ``plain``).
CUTE_EXACT_DIV_FORMS: tuple[str, ...] = ("redo", "plain")
_CUTE_EXACT_DIV_FORM_RETIRED: frozenset[str] = frozenset({"guard"})

# Schedule knobs of the CuTe register tile (``RegisterTileOptions``); dropped
# from a config that forms no register tile.
_CUTE_REGISTER_TILE_KNOBS: tuple[str, ...] = (
    "cute_register_tile_warp_fold",
    "cute_register_tile_cooperative_fold",
    "cute_register_tile_store_first",
)

# A proved complete MXFP8 root is replaced by one native scaled contraction.
# These coordinates describe the displaced SIMT/collective lowering and cannot
# change that contraction. Keep the native geometry and every user tunable.
_CUTE_MXFP8_ROOT_LOWERING_KEYS = frozenset(
    {
        "block_sizes",
        "num_threads",
        "loop_orders",
        "l2_groupings",
        "flatten_loops",
        "indexing",
        "load_eviction_policies",
        "load_cache_modifiers",
        "store_cache_modifiers",
        "cute_vector_widths",
        "cute_lane_layouts",
        "cute_reduction_reloads",
        "cute_collective_mma",
        "cute_collective_static_layouts",
        "cute_collective_compute",
        "cute_collective_native_seeded",
        "cute_collective_tmem_seed",
        "cute_collective_tmem_a",
        "cute_collective_stages",
        "cute_collective_copy",
        "cute_collective_recipe",
        "cute_collective_operand_packets",
        "cute_collective_epilogue",
        "cute_gathered_mma_n",
        "cute_gathered_mma_stages",
        "cute_register_chain",
        "cute_simt_mma",
        "cute_simt_mma_k_groups",
        "cute_simt_mma_layout",
        FRAGMENT_MMA_KEY,
        RING_MMA_KEY,
        RING_STAGES_KEY,
        RING_SPLIT_KEY,
        "cute_pdl",
        "cute_pdl_capture_overlap",
        "cute_pdl_release",
        "cute_pdl_spread",
        "cute_pdl_defer_wait",
        "cute_pdl_detach",
        "cute_min_blocks_per_mp",
        "cute_tiles_per_block",
        "cute_end_idle_blocks",
        "epilogue_subtile",
    }
)
# A proved KV-cache attention plan (``nvfp4_attention_sm120``, ``bf16_kv_attention``) replaces its whole root
# with one launch of a standalone runtime, which only its plan's ``cute_*_attn_*`` knobs (and the compile options)
# change: the coordinates of the displaced lowering, its store policy included, cannot.
_KV_ATTENTION_ROOT_LOWERING_KEYS = _CUTE_MXFP8_ROOT_LOWERING_KEYS | {
    "cute_store_policy",
    SCALAR_STORE_POLICY_KEY,
}


_COMPILER_PIPELINE_FRAGMENT = EnumFragment(choices=CUTE_COMPILER_PIPELINE_CHOICES)


def _fragment_threads(config: Mapping[str, object]) -> int:
    return cast("int", config.get("cute_fragment_threads", 128))


def _active_warp_scan_roots(
    config_spec: ConfigSpec, config: Mapping[str, object]
) -> frozenset[int]:
    from .heuristics.cute_fragment_warp_scan import spec_active_warp_scan_roots

    return spec_active_warp_scan_roots(config_spec, config)


class _FragmentOption(NamedTuple):
    """An independent computed-fragment mode: what admits it, its requirement and choices.

    ``admitted`` reads the spec facts (roots, availability, thread floors) and
    the config's prerequisite keys; any set key in ``excludes`` disables the
    mode; ``rejection`` formats the ``InvalidConfig`` text.
    """

    admitted: Callable[[ConfigSpec, Mapping[str, object]], object]
    requirement: str
    choices: tuple[bool | int | str, ...] = (False, True)
    excludes: tuple[str, ...] = ("cute_collective_mma", "cute_register_chain")
    rejection: str = "{key}={value!r} requires {requirement}"


# The rejection of the modes that name the key alone.
_KEY_ONLY_REJECTION = "{key} requires {requirement}"

# The fragment modes normalized by ``_normalize_cute_fragment_option`` alone,
# keyed by config key: what admits the mode, the requirement named by the
# rejection and the typed choices (the first is the default).
_FRAGMENT_OPTIONS: dict[str, _FragmentOption] = {
    "cute_fragment_published_scalars": _FragmentOption(
        lambda spec, config: spec.cute_fragment_published_scalar_root_ids,
        "a complete fragment with published scalar candidates",
    ),
    "cute_fragment_skip_zero_atomics": _FragmentOption(
        lambda spec, config: spec.cute_fragment_skip_zero_atomics_root_ids,
        "a proved unused or dead-zero-result relaxed CTA-local Int32 atomic add",
    ),
    "cute_fragment_private_scalar_loops": _FragmentOption(
        lambda spec, config: spec.cute_fragment_private_scalar_loop_root_ids,
        "a proved read-only scalar finalizer loop",
    ),
    "cute_fragment_producer_cache": _FragmentOption(
        lambda spec, config: spec.cute_fragment_producer_cache_root_ids,
        "a costly pure value that several consumers or many elements read",
    ),
    "cute_parallel_split_merge": _FragmentOption(
        split_merge_admitted,
        "a bounded, aligned split reduction and complete four-warp output tiles",
    ),
    "cute_fragment_topk_network": _FragmentOption(
        active_network_roots,
        "a supported complete fragment top-k",
    ),
    "cute_fragment_atomic_aggregation": _FragmentOption(
        lambda spec, config: spec.cute_fragment_atomic_aggregation_root_ids,
        "proved CTA-private Int32 relaxed unused atomic updates",
    ),
    "cute_fragment_atomic_consumer_fusion": _FragmentOption(
        lambda spec, config: spec.cute_fragment_atomic_consumer_fusion_root_ids,
        "a proved same-coordinate local Int32 atomic consumer region",
    ),
    "cute_fragment_pure_producer_regions": _FragmentOption(
        lambda spec, config: spec.cute_fragment_pure_producer_regions_root_ids,
        "a proved same-owner pure producer publication region",
    ),
    "cute_fragment_integer_atomic_epochs": _FragmentOption(
        lambda spec, config: spec.cute_fragment_integer_atomic_epochs_root_ids,
        "proved CTA-private Int32 relaxed unused loop updates",
    ),
    "cute_fragment_packet_loads": _FragmentOption(
        lambda spec, config: spec.cute_fragment_packet_load_root_ids,
        "a complete fragment root with readonly Float32, Float16, BFloat16, Int8 or Uint8 host loads",
    ),
    "cute_fragment_padded_rows": _FragmentOption(
        lambda spec, config: spec.cute_fragment_padded_rows_root_ids,
        "a complete fragment root staging a tile whose rows are a multiple of 128 bytes",
    ),
    "cute_fragment_unrolled_loops": _FragmentOption(
        lambda spec, config: (
            spec.cute_fragment_unrolled_loops_root_ids
            or (
                spec.cute_fragment_row_carry_root_ids
                if uses_warp_carry(spec, config)
                else frozenset()
            )
        ),
        "a complete fragment root",
    ),
    "cute_fragment_vector_io": _FragmentOption(
        lambda spec, config: (
            spec.cute_fragment_vector_io_root_ids
            or (
                spec.cute_fragment_row_carry_root_ids
                if has_carry_packet(spec, config)
                else frozenset()
            )
        ),
        "a complete fragment root or shared warp row carry moving a 16-byte-packetizable host window",
    ),
    "cute_fragment_batched_loads": _FragmentOption(
        lambda spec, config: spec.cute_fragment_batched_loads_root_ids,
        "a complete fragment root with two or more host loads",
    ),
    "cute_fragment_slab_loads": _FragmentOption(
        lambda spec, config: spec.cute_fragment_slab_loads_root_ids,
        "a complete fragment root with repeated static windows of one tensor",
    ),
    "cute_fragment_row_carry": _FragmentOption(
        lambda spec, config: spec.cute_fragment_row_carry_root_ids,
        "a pure FP32 row carry consumed by a trailing-axis sum",
    ),
    "cute_fragment_register_lanes": _FragmentOption(
        lambda spec, config: spec.cute_fragment_register_lanes_root_ids,
        "a complete fragment root of pointwise operations and reductions",
        REGISTER_LANE_CHOICES,
    ),
    "cute_fragment_register_warp_sums": _FragmentOption(
        lambda spec, config: config.get("cute_fragment_register_lanes", 0) != 0,
        "values held in registers (cute_fragment_register_lanes)",
        excludes=(),
    ),
    "cute_fragment_register_loads": _FragmentOption(
        lambda spec, config: spec.cute_fragment_register_load_root_ids,
        "a supported lane-private fragment load",
    ),
    "cute_fragment_reduction": _FragmentOption(
        lambda spec, config: (
            spec.cute_fragment_reduction_root_ids
            or (
                spec.cute_fragment_row_carry_root_ids
                if uses_warp_carry(spec, config)
                else frozenset()
            )
        ),
        "a supported computed scalar reduction or a shared row carry using warp reduction",
        ("serial", "warp", "cta", "cta_unroll"),
    ),
    "cute_fp32_dot": _FragmentOption(
        lambda spec, config: spec.cute_fp32_dot_root_ids,
        "an fp32 hl.dot in a computed fragment under tf32 dot precision",
        ("simt", "tf32_mma"),
    ),
    "cute_gathered_page_direct_store": _FragmentOption(
        lambda spec, config: (
            config.get("cute_gathered_page_pipeline") is True
            and any(
                c.get("cute_gathered_page_direct_store")
                for c in spec.cute_gathered_phase_carriers
            )
        ),
        "a single-page gathered numerator with a proved normalized FP32 destination",
    ),
    "cute_gathered_page_stages": _FragmentOption(
        lambda spec, config: config.get("cute_gathered_page_pipeline") is True,
        "a 16-byte-aligned asynchronous gathered page",
        RING_STAGES,
    ),
    "cute_gathered_page_pipeline": _FragmentOption(
        lambda spec, config: (
            config.get("cute_fragment_half_mma") is True
            and (bid := spec.cute_gathered_page_value_bid) is not None
            and isinstance(sizes := config.get("block_sizes"), (list, tuple))
            and (width := spec.block_sizes.config_get(list(sizes), bid))
            in STAGED_VALUE_WIDTHS
            # A gathered streaming carrier proves this value axis has static
            # extent. The staged producer requires complete output panels.
            and spec.block_sizes.block_id_lookup(bid).size_hint % width == 0
            and gathered_launch_compatible(
                config,
                actual_threads=_fragment_threads(config),
                required_threads=GATHERED_SEED_THREADS,
            )
        ),
        "a certified, 16-byte aligned gathered BF16 page and its four-warp panel geometry",
    ),
    "cute_fragment_half_mma": _FragmentOption(
        lambda spec, config: spec.cute_fragment_half_mma_root_ids,
        "an FP16/BF16 hl.dot with FP32 accumulation in a computed fragment on SM80+",
    ),
    "cute_fragment_scan": _FragmentOption(
        lambda spec, config: spec.cute_fragment_scan_root_ids,
        "a supported computed additive scan",
        ("serial", "cooperative"),
    ),
    "cute_fragment_cta_topk": _FragmentOption(
        lambda spec, config: spec.cute_fragment_cta_topk_root_ids,
        "a supported complete Int64 value-only selection with its own CTA",
    ),
    "cute_fragment_split_k": _FragmentOption(
        lambda spec, config: spec.cute_fragment_split_k_root_ids,
        "a complete fragment root with a tf32-eligible fp32 hl.dot",
    ),
    "cute_fragment_mma_rows": _FragmentOption(
        lambda spec, config: spec.cute_fragment_mma_rows_root_ids,
        "a complete fragment root with a tf32-eligible fp32 hl.dot",
    ),
    "cute_fragment_warp_scan": _FragmentOption(
        _active_warp_scan_roots, "a supported bounded warp-prefix scan"
    ),
    "cute_fragment_local_atomic_registers": _FragmentOption(
        lambda spec, config: (
            spec.cute_fragment_local_atomic_registers_root_ids
            and _fragment_threads(config)
            >= spec.cute_fragment_local_atomic_register_min_threads
        ),
        "proved same-coordinate local Int32 atomic return consumers",
    ),
    "cute_integer_loop_reduction": _FragmentOption(
        lambda spec, config: spec.cute_integer_loop_reduction_available,
        "a pure single integer min/max loop recurrence",
        excludes=(),
        rejection=_KEY_ONLY_REJECTION,
    ),
    "cute_fragment_bounded_gather": _FragmentOption(
        lambda spec, config: spec.cute_fragment_bounded_gather_root_ids,
        "a proved bounded last-axis gather",
        rejection=_KEY_ONLY_REJECTION,
    ),
    "cute_fragment_warp_producer_regions": _FragmentOption(
        lambda spec, config: (
            spec.cute_fragment_warp_producer_regions_root_ids
            and config.get("cute_fragment_warp_scan") is True
            and config.get("cute_fragment_reduction") == "warp"
        ),
        "a proved scalar-frontier warp producer prefix",
        excludes=(
            "cute_collective_mma",
            "cute_register_chain",
            "cute_fragment_register_snapshots",
            "cute_fragment_register_loads",
            "cute_fragment_register_producers",
            "cute_fragment_warp_results",
            "cute_fragment_scan_exports",
            "reduction_loops",
        ),
        rejection=_KEY_ONLY_REJECTION,
    ),
    "cute_fragment_scan_exports": _FragmentOption(
        lambda spec, config: (
            spec.cute_fragment_scan_exports_root_ids
            and config.get("cute_fragment_warp_scan") is True
        ),
        "shared producers and a proved terminal warp-scan interval",
        excludes=(
            "cute_collective_mma",
            "cute_register_chain",
            "cute_fragment_register_snapshots",
            "cute_fragment_register_loads",
            "cute_fragment_register_producers",
            "cute_fragment_warp_results",
            "cute_fragment_pure_producer_regions",
        ),
        rejection=_KEY_ONLY_REJECTION,
    ),
    "cute_fragment_register_producers": _FragmentOption(
        lambda spec, config: (
            spec.cute_fragment_register_producer_root_ids
            and config.get("cute_fragment_register_snapshots") is True
        ),
        "bounded readonly snapshots and repeated pure producers",
    ),
    "cute_fragment_register_snapshots": _FragmentOption(
        lambda spec, config: (
            spec.cute_fragment_register_snapshots_root_ids
            and _fragment_threads(config)
            >= spec.cute_fragment_register_snapshot_min_threads
            and (
                not spec.cute_fragment_register_snapshot_while_root_ids
                or config.get("cute_fragment_bounded_gather", False) is True
            )
        ),
        "proved bounded readonly rank-one snapshots with exact integer reductions",
    ),
    "cute_fragment_warp_results": _FragmentOption(
        lambda spec, config: (
            spec.cute_fragment_warp_result_root_ids
            and _fragment_threads(config) >= spec.cute_fragment_warp_result_min_threads
        ),
        "a supported warp-owned reduction/atomic value chain",
    ),
    "cute_materialized_operand_schedule": _FragmentOption(
        lambda spec, config: spec.cute_materialized_operand_schedule_available,
        "a proved packed byte operand",
        ("off", "warp_narrow4"),
        excludes=(),
    ),
}


def _normalize_cute_fragment_option(
    config_spec: ConfigSpec,
    config: dict[str, object],
    key: str,
    option: _FragmentOption,
    *,
    fix_invalid: bool,
) -> None:
    """Normalize an independent mode without weakening its typed default.

    The default (``choices[0]``) is dropped; another choice stays when the
    option admits it under this config and none of its excluded keys is set;
    anything else is repaired away or rejected.
    """
    default = option.choices[0]
    value = config.get(key, default)
    if type(value) is type(default):
        if value == default:
            config.pop(key, None)
            return
        if (
            value in option.choices
            and option.admitted(config_spec, config)
            and (
                _fragment_cta_owner(config_spec, config)
                or fragment_option_fits_shared_block(key, value, spec=config_spec)
            )
            and not any(config.get(other) for other in option.excludes)
        ):
            return
    if fix_invalid:
        config.pop(key, None)
        return
    raise InvalidConfig(
        option.rejection.format(key=key, value=value, requirement=option.requirement)
    )


def _fragment_cta_owner(spec: ConfigSpec, config: Mapping[str, object]) -> bool:
    return not spec.cute_fragment_cta_requires_flat or (
        config.get("pid_type", spec.allowed_pid_types[0]) == "flat"
    )


def _normalize_fragment_option(
    config_spec: ConfigSpec, config: dict[str, object], key: str, *, fix_invalid: bool
) -> None:
    """Normalize one ``_FRAGMENT_OPTIONS`` mode."""
    option = _FRAGMENT_OPTIONS[key]
    if key == "cute_fragment_reduction" and (
        config_spec.cute_fragment_reduction_shared
        or not _fragment_cta_owner(config_spec, config)
    ):
        option = option._replace(choices=option.choices[:2])
    _normalize_cute_fragment_option(
        config_spec, config, key, option, fix_invalid=fix_invalid
    )


def enable_cute_chunk_recurrence_search(
    config_spec: ConfigSpec, *, preferred_partitions: int
) -> None:
    """Expose the exact BT16 recurrence schedule as CuTe search knobs."""

    if preferred_partitions not in (2, 4):
        raise ValueError(
            f"unsupported chunk-recurrence DV partition count: {preferred_partitions}"
        )
    alternate = 4 if preferred_partitions == 2 else 2
    config_spec.cute_chunk_recurrence_dv_partitions = EnumFragment(
        choices=(preferred_partitions, alternate)
    )
    config_spec.cute_chunk_recurrence_register_cap = EnumFragment(
        choices=VALID_CUTE_CHUNK_RECURRENCE_REGISTER_CAPS
    )


def enable_cute_gdn_recurrence_search(
    config_spec: ConfigSpec,
    *,
    value_block_id: int,
    stage_choices_by_tile: Mapping[tuple[int, int], Sequence[int]],
    epilogue_warp_choices: Sequence[int],
    mma_m_choices_by_tile: Mapping[tuple[int, int], Sequence[int]],
    token_group_choices_by_tile: Mapping[tuple[int, int, int], Sequence[int]],
) -> None:
    """Expose the gdn recurrence TMA ring depth, epilogue warp count,
    tcgen05 M and token group count.

    ``mma_m_choices_by_tile`` maps every (dstate tile, epilogue warps)
    pair the planner lowers (the candidate tiles first, then the wider
    admitted tiles the ``block_sizes`` search reaches for a
    non-power-of-two dstate) to its legal MMA heights, preferred first;
    ``stage_choices_by_tile`` maps every (tile, M) pair to its legal ring
    depths and ``token_group_choices_by_tile`` every (tile, warps, M)
    triple to its pipelined token groups.  Each search domain is the
    union of its map's values so each per-tile seed is legal as written,
    and :meth:`normalize` re-validates the values against the selected
    tile: a defaulted value follows the tile, an explicit value the tile
    cannot take is rejected.
    """

    mma_m_choices: list[int] = []
    for choices in mma_m_choices_by_tile.values():
        for mma_m in choices:
            if mma_m not in mma_m_choices:
                mma_m_choices.append(mma_m)
    stage_choices: list[int] = []
    for choices in stage_choices_by_tile.values():
        for stages in choices:
            if stages not in stage_choices:
                stage_choices.append(stages)
    group_choices: list[int] = []
    for choices in token_group_choices_by_tile.values():
        for groups in choices:
            if groups not in group_choices:
                group_choices.append(groups)
    if (
        not stage_choices
        or not epilogue_warp_choices
        or not mma_m_choices
        or not group_choices
    ):
        raise ValueError("gdn recurrence search requires at least one choice")
    config_spec.cute_gdn_recurrence_value_block_id = value_block_id
    config_spec.cute_gdn_recurrence_mma_m_choices_by_tile = {
        tile: tuple(choices) for tile, choices in mma_m_choices_by_tile.items()
    }
    # The full 128-row tile leads the domain: it is legal for every
    # tile, so a config that leaves the knob out keeps the full MMA.
    config_spec.cute_gdn_recurrence_mma_m = EnumFragment(
        choices=tuple(sorted(mma_m_choices, reverse=True))
    )
    config_spec.cute_gdn_recurrence_stage_choices_by_tile = {
        tile: tuple(choices) for tile, choices in stage_choices_by_tile.items()
    }
    config_spec.cute_gdn_recurrence_stages = EnumFragment(choices=tuple(stage_choices))
    config_spec.cute_gdn_recurrence_epilogue_warps = EnumFragment(
        choices=tuple(epilogue_warp_choices)
    )
    config_spec.cute_gdn_recurrence_token_group_choices_by_tile = {
        tile: tuple(choices) for tile, choices in token_group_choices_by_tile.items()
    }
    config_spec.cute_gdn_recurrence_token_groups = EnumFragment(
        choices=tuple(group_choices)
    )


def _cute_gdn_recurrence_tile_of(
    config_spec: ConfigSpec, config: dict[str, object]
) -> int | None:
    """The dstate tile ``config`` selects, or ``None`` when the gdn knobs
    are off or ``config`` carries no dstate tile."""

    block_id = config_spec.cute_gdn_recurrence_value_block_id
    if config_spec.cute_gdn_recurrence_stages is None or block_id is None:
        return None
    block_sizes = config.get("block_sizes")
    if not isinstance(block_sizes, list):
        return None
    return config_spec.block_sizes.config_get(cast("list[int]", block_sizes), block_id)


def _cute_gdn_recurrence_mma_m_choices_for(
    config_spec: ConfigSpec, config: dict[str, object]
) -> tuple[int, ...] | None:
    """Legal gdn tcgen05 M values for the dstate tile and epilogue warp
    count ``config`` selects; ``None`` when the knob is off or the pair
    is one the planner declines (the kernel then takes the SIMT lowering
    and the knob is inert)."""

    block_size = _cute_gdn_recurrence_tile_of(config_spec, config)
    warps = config.get(CUTE_GDN_RECURRENCE_EPILOGUE_WARPS_KEY)
    if block_size is None or type(warps) is not int:
        return None
    return config_spec.cute_gdn_recurrence_mma_m_choices_by_tile.get(
        (block_size, warps)
    )


def _cute_gdn_recurrence_stage_choices_for(
    config_spec: ConfigSpec, config: dict[str, object]
) -> tuple[int, ...] | None:
    """Legal gdn ring depths for the dstate tile and tcgen05 M ``config``
    selects; ``None`` when the knob is off or the pair is one the planner
    declines.  Every pair the planner lowers has an entry, so a depth
    accepted here never fails at codegen."""

    block_size = _cute_gdn_recurrence_tile_of(config_spec, config)
    mma_m = config.get(CUTE_GDN_RECURRENCE_MMA_M_KEY)
    if block_size is None or type(mma_m) is not int:
        return None
    return config_spec.cute_gdn_recurrence_stage_choices_by_tile.get(
        (block_size, mma_m)
    )


def _cute_gdn_recurrence_token_group_choices_for(
    config_spec: ConfigSpec, config: dict[str, object]
) -> tuple[int, ...] | None:
    """Legal gdn token groups for the dstate tile, epilogue warp count and
    tcgen05 M ``config`` selects; ``None`` when the knob is off or the
    triple is one the planner declines."""

    block_size = _cute_gdn_recurrence_tile_of(config_spec, config)
    warps = config.get(CUTE_GDN_RECURRENCE_EPILOGUE_WARPS_KEY)
    mma_m = config.get(CUTE_GDN_RECURRENCE_MMA_M_KEY)
    if block_size is None or type(warps) is not int or type(mma_m) is not int:
        return None
    return config_spec.cute_gdn_recurrence_token_group_choices_by_tile.get(
        (block_size, warps, mma_m)
    )


def enable_cute_chunk_prepare_schedule_search(
    config_spec: ConfigSpec, *, preferred_schedule: str
) -> None:
    """Expose the exact BT16 prepare shared-memory schedule knob."""

    if not config_spec.supports_config_key(CUTE_CHUNK_PREPARE_SCHEDULE_KEY):
        raise InvalidConfig(
            f"{CUTE_CHUNK_PREPARE_SCHEDULE_KEY} is not supported by backend "
            f"{config_spec.backend_name!r}"
        )
    if preferred_schedule not in VALID_CUTE_CHUNK_PREPARE_SCHEDULES:
        raise ValueError(f"unsupported chunk-prepare schedule: {preferred_schedule!r}")
    config_spec.cute_chunk_prepare_schedule = EnumFragment(
        choices=(
            preferred_schedule,
            *(
                schedule
                for schedule in VALID_CUTE_CHUNK_PREPARE_SCHEDULES
                if schedule != preferred_schedule
            ),
        )
    )


def enable_cute_affine_scan_search(
    config_spec: ConfigSpec, *, step_count: int | None
) -> None:
    """Expose measured direct-affine schedules for a compatible CuTe scan."""

    from ..scalar_fragment_assertion import requires_assertion_owner

    if config_spec.backend_name != "cute":
        raise InvalidConfig("direct affine scan configuration requires CuTe")
    config_spec.cute_affine_scan_schedule = EnumFragment(
        choices=direct_affine_schedule_choices(step_count),
        search_choices=(DIRECT_AFFINE_ORDINARY_SCHEDULE,)
        if requires_assertion_owner(config_spec)
        else None,
    )


def enable_cute_topk_search(
    config_spec: ConfigSpec, selection_dtype: torch.dtype | None = None
) -> None:
    """Expose the independent row, lane, and vector geometry of top-k."""
    config_spec.cute_topk_search_enabled = True
    if selection_dtype in FULL_PRECISION_DTYPES:
        # A full 32-bit value plus an index cannot fit any 32-bit key.
        # The 16-bit packed encoders are not legal for this representation.
        config_spec.cute_topk_choices = {
            **CUTE_TOPK_CHOICES,
            "cute_topk_key_dtype": ("int64",),
            "cute_topk_key_encoder": ("dsl",),
            "cute_topk_defer_value_gathers": (False,),
        }
    if selection_dtype in INTEGER_SELECTION_DTYPES:
        # The key is the value itself: no rank orders it, and nothing is read again.
        config_spec.cute_topk_choices.update(
            cute_topk_value_mode=("decode",), cute_topk_rank_mode=("signed",)
        )
    # The root emitter supplies its own tiling. Ordinary block sizes do
    # not change its code; retain valid defaults for shared compiler
    # bookkeeping without searching duplicate generated kernels.
    for spec in config_spec.block_sizes:
        target = spec._fragment(config_spec).default_val
        spec.autotuner_min = target
        spec.max_size = target


def enable_cute_async_load_pipeline(config_spec: ConfigSpec) -> None:
    """Expose the narrow CuTe async state-load search dimensions."""
    if config_spec.backend_name != "cute":
        raise InvalidConfig("async state-load pipelining requires CuTe")
    config_spec.cute_async_load_pipeline_enabled = True


def enable_cute_bf16x2_recurrence(config_spec: ConfigSpec) -> None:
    """Expose native packed-BF16 recurrence lowering to the tuner."""
    if config_spec.backend_name != "cute":
        raise InvalidConfig("packed BF16 recurrence lowering requires CuTe")
    config_spec.cute_bf16x2_recurrence_enabled = True


def enable_cute_proven_bounds(config_spec: ConfigSpec) -> None:
    """Expose proof-driven CuTe bounds cleanup to the tuner."""
    if config_spec.backend_name != "cute":
        raise InvalidConfig("proven bounds cleanup requires CuTe")
    config_spec.cute_proven_bounds_enabled = True


def enable_cute_packet_prefetch(config_spec: ConfigSpec) -> None:
    """Expose independent packet staging to the pointwise tuner."""
    if config_spec.backend_name != "cute":
        raise InvalidConfig("packet prefetch requires CuTe")
    config_spec.cute_packet_prefetch_enabled = True


def _cute_config_forms_one_vector_lane(
    config_spec: ConfigSpec,
    config: dict[str, object],
    rl_spec: ReductionLoopSpec,
    available: int,
) -> bool:
    """Whether ``config`` spells out one vector per thread for the
    persistent reduction ``rl_spec``: an explicit thread count that fits
    the remaining budget and a vector width whose product is the extent
    (``PersistentReductionStrategy`` keeps a V-wide fragment per thread
    exactly then).  That lane is the requested geometry (a pointwise
    kernel's stride-1 slice, rope's half head dim), not a thread count the
    budget shrank, so it stays persistent beside wide tile axes.
    """
    nt_list = cast("list[int]", config.get("num_threads", []) or [])
    vec_list = cast("list[int]", config.get("cute_vector_widths", []) or [])
    requested = config_spec.num_threads.config_get(nt_list, rl_spec.block_id, 0)
    if (
        not isinstance(requested, int)
        or requested <= 0
        or requested > available
        or rl_spec.size_hint % requested
    ):
        return False
    if rl_spec.block_id not in config_spec.cute_vector_widths.valid_block_ids():
        return False
    vec = config_spec.cute_vector_widths.config_get(vec_list, rl_spec.block_id, 1)
    return isinstance(vec, int) and vec > 1 and rl_spec.size_hint // requested == vec


def _cute_config_forms_lane_unrolled_row(
    config_spec: ConfigSpec,
    config: dict[str, object],
    rl_spec: ReductionLoopSpec,
    available: int,
) -> bool:
    """Whether ``config`` spells out a lane-unrolled row for the persistent
    reduction ``rl_spec``: ``cute_lane_unroll`` above 1 and an explicit
    thread count that fits the remaining budget, walks the static extent in
    whole lanes (it divides it) and is the count the row runs on.  Like the
    one-vector lane, that is the requested geometry, not a thread count the
    budget shrank: the threads keep the row in registers across its sweeps,
    several rows to a CTA, where rolling it would re-read every operand the
    roll does not prefetch.  A one-warp row beside one row per CTA leaves an
    SM at 32 warps (its CTA limit); four such rows per CTA read 1.5-2%
    faster on a 768-wide fp32 LayerNorm with a stride-2 operand (B200, hand
    edit of the same code).

    The persistent row must form the lane loop the unroll takes
    (``_cute_reduction_plans``: a masked row walking its live lanes on one
    warp, an even number of them) on exactly the requested threads: a count
    the plan lowers (a lane-loop row runs on one warp at most) would render
    the code of the lower count, so it rolls as before and each admitted
    count is a kernel of its own.  ``cute_vloop_sink``
    excludes it (its row loop takes the unroll instead), and so does a row
    whose extent is not static: only a hint says a symbolic row is walked
    in whole lanes.  So does a kernel whose memory accesses may need an
    order across threads (``ConfigSpec.cute_register_lane_rows``: it reads
    back storage it stores, touches a tensor it stores into a second time,
    or writes a tensor that may share an element with another it accesses): a
    row held in registers on lanes has a
    place for few thread barriers, the flag fails closed, and the
    rolled row the config meant before this rule compiles.
    ``_normalize_cute_lane_knobs`` keeps the knob for an
    admitted row, so the normalized config names it and normalizes to
    itself; any other row (a power-of-two row whose lanes are a vector's
    elements) rolls as before.

    A config without the knob keeps the looped reduction a shrunk thread
    count always meant.  So does a normalized config saved before this rule,
    with or without the knob (a rolled row's lane loops take the unroll
    too): where normalization rolled the row it wrote the chunk into
    ``reduction_loops``, and only a row the config leaves persistent is
    asked here.
    """
    unroll = config.get("cute_lane_unroll", 1)
    if (
        not isinstance(unroll, int)
        or isinstance(unroll, bool)
        or unroll <= 1
        # Under ``cute_vloop_sink`` the unroll belongs to the sunk nest's
        # row loop, whatever the reduction forms.
        or config.get("cute_vloop_sink")
        # Accesses that need an order across threads take a barrier, which
        # the lane loop of a row held in registers has no place for.
        or not config_spec.cute_register_lane_rows
    ):
        return False
    nt_list = cast("list[int]", config.get("num_threads", []) or [])
    requested = config_spec.num_threads.config_get(nt_list, rl_spec.block_id, 0)
    extent = config_spec.cute_static_reduction_extents.get(rl_spec.block_id)
    if (
        not isinstance(requested, int)
        or not 0 < requested <= available
        or extent is None
        or extent % requested
    ):
        return False
    return any(
        plan.block_id == rl_spec.block_id
        and plan.lane_loop
        and plan.threads == requested
        for plan in _cute_reduction_plans(config_spec, config)
    )


def _tile_axes_walk_lanes(
    config_spec: ConfigSpec, config: Mapping[str, object]
) -> bool:
    """Whether a tile axis of ``config`` has fewer threads than elements in
    its block, so that each thread walks several in a lane loop."""
    block_sizes = cast("list[int]", config.get("block_sizes", []) or [])
    num_threads = cast("list[int]", config.get("num_threads", []) or [])
    reduction_block_ids = _reduction_axis_block_ids(config_spec)
    for nt_spec in config_spec.num_threads:
        if nt_spec.block_id in reduction_block_ids:
            continue
        threads = config_spec.num_threads.config_get(num_threads, nt_spec.block_id, 0)
        size = config_spec.block_sizes.config_get(block_sizes, nt_spec.block_id, 1)
        if type(threads) is int and type(size) is int and 0 < threads < size:
            return True
    return False


def _threads_left_by_tiles(
    config_spec: ConfigSpec, config: Mapping[str, object]
) -> int:
    """The threads of a CTA that the tile axes of ``config`` leave to a reduction."""
    others = _thread_count(
        _tile_axis_threads(config_spec, config, _reduction_axis_block_ids(config_spec))
    )
    return cast("int", config_spec.max_reduction_threads) // others


def _row_keeps_requested_threads(
    config_spec: ConfigSpec,
    config: Mapping[str, object],
    block_id: int,
    requested: int,
    available: int | None,
) -> bool:
    """The gates the persistent rows past one warp share
    (``cute_config_forms_unrolled_masked_row``,
    ``cute_config_forms_wide_vector_row``): whether the row over
    ``block_id`` may keep the ``requested`` threads of ``config``.  An
    argmin/argmax, a row an ``hl.reduce`` reduces and a scanned row keep
    their layouts, as in the emitter, and so does a resident row: the block
    of a coarse root loop over a serial row loop that the resident family
    plans (``cute_resident_reduction_blocks``) under a config that names a
    resident ``cute_reduction_schedule``, whose row the emitter lays out in
    the resident layout when it runs (``supports_resident_threads``); the
    config keeps the form it had before these rules.  So does a row whose
    threads do not fit those the tile axes leave (``available``; computed
    when None), a row of a kernel of several root loops, whose launch the
    roots share (``shared_launch_reduction_threads``), and a row whose
    config names ``cute_lane_unroll``: the lane-unrolled row it meant
    (``_cute_config_forms_lane_unrolled_row``).  So does a row of a kernel
    whose accesses may need an order across threads
    (``ConfigSpec.cute_register_lane_rows``: a BatchNorm's running
    statistics, read by every thread and written back in place) beside a
    tile axis that walks lanes: the CTA barrier that orders them has its
    place in the kernel body only when every tile element has its own
    thread (``insert_deferred_barriers``), and the rolled row such a config
    meant before these rules compiles."""
    if (
        block_id in config_spec.cute_indexed_reduction_block_ids
        or block_id in config_spec.cute_user_reduce_block_ids
        or block_id in config_spec.cute_scanned_block_ids
        or (
            block_id in config_spec.cute_resident_reduction_blocks
            and config.get("cute_reduction_schedule", "scalar") != "scalar"
        )
    ):
        return False
    if available is None:
        available = _threads_left_by_tiles(config_spec, config)
    if requested > available:
        return False
    if not config_spec.cute_register_lane_rows and _tile_axes_walk_lanes(
        config_spec, config
    ):
        return False
    grid = config_spec.kernel_grid_fact
    return (
        grid is not None and len(grid.roots) == 1 and requested_lane_unroll(config) <= 1
    )


def cute_config_forms_unrolled_masked_row(
    config_spec: ConfigSpec,
    config: Mapping[str, object],
    block_id: int,
    available: int | None = None,
) -> bool:
    """Whether ``config`` keeps the persistent reduction over ``block_id`` on
    its requested threads past one warp: a padded row of static extent whose
    explicit ``num_threads`` entry fits the threads the tile axes leave
    (``available``; computed when None) and, with its ``cute_vector_widths``
    entry, takes the layout of ``unrolled_masked_row_lanes``: each thread
    holds a few vectors in registers, the lanes at most
    ``MAX_VECTOR_ROW_LANES``.  The emitter plans the row so
    (``CutePersistentReductionEmitter._plan_unrolled_masked_row``), and
    such a row stays persistent past the reduction thread cap
    (``keeps_wide_persistent_reduction``), where normalization and the
    strategy dispatch roll a row that neither this rule nor
    ``cute_config_forms_wide_vector_row`` admits: 3136 elements on 256
    threads hold 16 per thread, where the rolled form re-reads the row in
    every sweep.  A config whose row the backend then refuses renders
    rolled, as before this layout (``BoundKernel.render_rolled_fallback``,
    which normalizes it with ``_wide_persistent_rows`` False).  An unpadded
    row (``cute_unpadded_rows``) keeps its layout, as in the emitter, and so
    do the rows ``_row_keeps_requested_threads`` declines."""
    nt_list = cast("list[int]", config.get("num_threads", []) or [])
    vw_list = cast("list[int]", config.get("cute_vector_widths", []) or [])
    if block_id not in config_spec.num_threads.valid_block_ids():
        return False
    requested = config_spec.num_threads.config_get(nt_list, block_id, 0)
    extent = config_spec.cute_static_reduction_extents.get(block_id)
    if extent is None or type(requested) is not int:
        return False
    vec = (
        config_spec.cute_vector_widths.config_get(vw_list, block_id, 1)
        if block_id in config_spec.cute_vector_widths.valid_block_ids()
        else 1
    )
    if type(vec) is not int:
        return False
    if config.get("cute_unpadded_rows") is True and unpadded_row_layout(
        requested, vec, extent
    ):
        return False
    if not _row_keeps_requested_threads(
        config_spec, config, block_id, requested, available
    ):
        return False
    return unrolled_masked_row_lanes(extent, requested, vec) is not None and (
        vec == 1
        or fits_row_packets(
            config_spec.cute_row_itemsizes.get(block_id),
            vec,
            config_spec.target_device_capability,
        )
    )


def cute_config_forms_wide_vector_row(
    config_spec: ConfigSpec, config: Mapping[str, object], block_id: int
) -> bool:
    """Whether ``config`` keeps the persistent reduction over ``block_id`` as
    one vector per thread past the reduction thread cap: a power-of-two row
    of static extent whose explicit ``num_threads`` entry, whole warps that
    fit the threads the tile axes leave, times its ``cute_vector_widths``
    entry is the extent (``unpadded_row_layout``), each vector one packet
    (``fits_row_packets``).  The emitter keeps such a row on its requested
    threads (``plan_synthetic_lanes``' multi-warp vector row): each thread
    holds its vector in registers across the row's sweeps and the threads
    combine with the cross-warp two-stage shared reduce, the layout a
    factory-sized row (``hl.zeros([tile, 2048]).size(1)``, which has no
    ``reduction_loops`` slot) takes at any width.  Normalization and the
    strategy dispatch rolled every power-of-two row past the cap
    (``keeps_wide_persistent_reduction`` admitted only the padded rows of
    ``cute_config_forms_unrolled_masked_row``), so a row an operand sizes
    (``x[:].size(0)``) could not take it: 2048 bf16 elements on 256 threads
    of one 16-byte packet each, where the rolled form re-reads the row in
    every sweep.  The rows ``_row_keeps_requested_threads`` declines keep
    rolling: the emitter lays them out otherwise, and a config naming
    ``cute_lane_unroll`` meant the rolled row, whose lane loop takes it (no
    lane loop of this layout does)."""
    if (
        block_id not in config_spec.num_threads.valid_block_ids()
        or block_id not in config_spec.cute_vector_widths.valid_block_ids()
    ):
        return False
    extent = config_spec.cute_static_reduction_extents.get(block_id)
    if extent is None or extent & (extent - 1):
        return False
    nt_list = cast("list[int]", config.get("num_threads", []) or [])
    vw_list = cast("list[int]", config.get("cute_vector_widths", []) or [])
    requested = config_spec.num_threads.config_get(nt_list, block_id, 0)
    vec = config_spec.cute_vector_widths.config_get(vw_list, block_id, 1)
    if not unpadded_row_layout(requested, vec, extent):
        return False
    if not _row_keeps_requested_threads(
        config_spec, config, block_id, cast("int", requested), None
    ):
        return False
    return fits_row_packets(
        config_spec.cute_row_itemsizes.get(block_id),
        cast("int", vec),
        config_spec.target_device_capability,
    )


def cute_config_forms_slice_packets(
    config_spec: ConfigSpec,
    config: Mapping[str, object],
    block_id: int,
    available: int | None = None,
) -> bool:
    """Whether ``config`` gives the full slice over ``block_id``, one that packets can
    move (``takes_slice_packets``), to its explicit ``num_threads`` in packets
    (``slice_packet_rounds``), and the threads fit those the tile axes leave
    (``available``; computed when None).  The emitter walks such a slice whole
    (``_plan_slice_packets``), so it stays persistent past the reduction thread cap,
    where every other slice is rolled into chunks."""
    extent = config_spec.cute_static_reduction_extents.get(block_id)
    if (
        extent is None
        or not takes_slice_packets(config_spec, block_id)
        or block_id not in config_spec.num_threads.valid_block_ids()
        or block_id not in config_spec.cute_vector_widths.valid_block_ids()
    ):
        return False
    threads = config_spec.num_threads.config_get(
        cast("list[int]", config.get("num_threads", []) or []), block_id, 0
    )
    width = config_spec.cute_vector_widths.config_get(
        cast("list[int]", config.get("cute_vector_widths", []) or []), block_id, 1
    )
    if type(threads) is not int or type(width) is not int:
        return False
    if available is None:
        available = _threads_left_by_tiles(config_spec, config)
    return (
        threads <= available
        and slice_packet_rounds(
            extent,
            threads,
            width,
            config_spec.cute_row_itemsizes.get(block_id),
            config_spec.target_device_capability,
        )
        is not None
    )


def cute_config_forms_register_tile(
    config_spec: ConfigSpec,
    config: dict[str, object],
    rl_spec: ReductionLoopSpec,
    available: int,
) -> bool:
    """Whether ``config`` spells out a per-thread register tile for the
    persistent reduction ``rl_spec`` (see
    ``DeviceGridState.nest_reduction_lane_outside_vector_tiles``).

    The reduction block must admit the register tile (a static extent and
    a body the two-pass schedule can lower,
    ``cute_register_tile_reduction_blocks``); the reduction thread count
    must be explicit, divide the extent and fit the remaining budget; every
    lane-looped tile block must hold exactly one vector per thread
    (elements per thread == its ``cute_vector_widths`` entry > 1), at least
    one such block must exist, and the unrolled per-thread element count
    stays within ``CUTE_REGISTER_TILE_MAX_ELEMENTS``.  Anything else keeps
    the looped reduction a shrunk thread count always meant.
    """
    if rl_spec.block_id not in config_spec.cute_register_tile_reduction_blocks:
        return False
    nt_list = cast("list[int]", config.get("num_threads", []) or [])
    bs_list = cast("list[int]", config.get("block_sizes", []) or [])
    vec_list = cast("list[int]", config.get("cute_vector_widths", []) or [])
    requested = config_spec.num_threads.config_get(nt_list, rl_spec.block_id, 0)
    if (
        not isinstance(requested, int)
        or requested <= 0
        or requested > available
        or rl_spec.size_hint % requested
    ):
        return False
    unrolled = rl_spec.size_hint // requested
    reduction_block_ids = config_spec.reduction_block_ids | {
        spec.block_id for spec in config_spec.reduction_loops
    }
    vector_block_ids = config_spec.cute_vector_widths.valid_block_ids()
    vector_blocks = 0
    for nt_spec in config_spec.num_threads:
        block_id = nt_spec.block_id
        if block_id in reduction_block_ids:
            continue
        nt = config_spec.num_threads.config_get(nt_list, block_id, 0)
        bs = config_spec.block_sizes.config_get(bs_list, block_id, 1)
        if not isinstance(nt, int) or not isinstance(bs, int) or nt <= 0 or nt >= bs:
            # No lane loop on this block.
            continue
        vec = (
            config_spec.cute_vector_widths.config_get(vec_list, block_id, 1)
            if block_id in vector_block_ids
            else 1
        )
        if bs % nt or not isinstance(vec, int) or vec <= 1 or bs // nt != vec:
            return False
        unrolled *= vec
        vector_blocks += 1
    return vector_blocks > 0 and unrolled <= CUTE_REGISTER_TILE_MAX_ELEMENTS


def _normalize_cute_pointwise_pid_type(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    key = "cute_pointwise_pid_type"
    value = config.get(key, "inherit")
    if type(value) is str and value == "inherit":
        config.pop(key, None)
        return
    if (
        type(value) is str
        and value == "flat"
        and config_spec.cute_pointwise_region_block_ids
    ):
        return
    if fix_invalid:
        config.pop(key, None)
        return
    raise InvalidConfig(f"{key}={value!r} requires a proved pointwise region")


def _normalize_cute_fragment_cta_topk(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    key = "cute_fragment_cta_topk"
    _normalize_fragment_option(config_spec, config, key, fix_invalid=fix_invalid)
    if config.get(key) and config.get("cute_fragment_topk_network") is not True:
        if fix_invalid:
            config.pop(key, None)
        else:
            raise InvalidConfig(
                "CTA selection requires cute_fragment_topk_network=True"
            )


def _normalize_cute_fragment_split_k(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    # The split rides the tf32 mma phase: without it the knob is inert.
    if config.get("cute_fragment_split_k") and (
        config.get("cute_fp32_dot", "simt") != "tf32_mma"
    ):
        if not fix_invalid:
            raise InvalidConfig(
                "cute_fragment_split_k=True requires cute_fp32_dot='tf32_mma'"
            )
        config.pop("cute_fragment_split_k", None)
    _normalize_fragment_option(
        config_spec, config, "cute_fragment_split_k", fix_invalid=fix_invalid
    )


def _normalize_cute_fragment_mma_rows(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    # The row walk is a form of the tf32 mma phase: inert without it.
    if config.get("cute_fragment_mma_rows") and (
        config.get("cute_fp32_dot", "simt") != "tf32_mma"
    ):
        if not fix_invalid:
            raise InvalidConfig(
                "cute_fragment_mma_rows=True requires cute_fp32_dot='tf32_mma'"
            )
        config.pop("cute_fragment_mma_rows", None)
    _normalize_fragment_option(
        config_spec, config, "cute_fragment_mma_rows", fix_invalid=fix_invalid
    )


def _normalize_cute_fragment_register_lanes(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """A register layout has none of the phases that the other modes configure."""
    key = "cute_fragment_register_lanes"
    _normalize_fragment_option(config_spec, config, key, fix_invalid=fix_invalid)
    sums = "cute_fragment_register_warp_sums"
    _normalize_fragment_option(config_spec, config, sums, fix_invalid=fix_invalid)
    if key not in config:
        return
    others = {
        other: config[other] != option.choices[0]
        for other, option in _FRAGMENT_OPTIONS.items()
        if other in CUTE_FRAGMENT_KEYS and other in config and other not in (key, sums)
    }
    if config[key] == AUTOMATIC_LANES and (
        any(others.values())
        or config.get("cute_reduction_schedule", "scalar") != "scalar"
        or config.get(CUTE_AFFINE_SCAN_SCHEDULE_KEY, DIRECT_AFFINE_ORDINARY_SCHEDULE)
        != DIRECT_AFFINE_ORDINARY_SCHEDULE
    ):
        # The layout is left to the compiler, which takes the one that the config names.
        config.pop(key)
        config.pop(sums, None)
        return
    for other, chosen in others.items():
        if chosen and not fix_invalid:
            raise InvalidConfig(f"{key} replaces the phases of {other}")
        config.pop(other)
    if config[key] == AUTOMATIC_LANES:
        # (The cost model decides on the warps as well.)
        config.pop(sums, None)


def _normalize_cute_fragment_threads(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    from .heuristics.cute_fragment_threads import THREADS

    _normalize_cute_fragment_option(
        config_spec,
        config,
        "cute_fragment_threads",
        _FragmentOption(
            # (A root that only the register layout takes from its lanes has this block
            # with it.)
            lambda spec, config: (
                spec.cute_fragment_thread_root_ids
                or config.get("cute_fragment_register_lanes", 0) != 0
            ),
            "a supported computed fragment root",
            (128, *(count for count in THREADS if count != 128)),
        ),
        fix_invalid=fix_invalid,
    )


def _normalize_cute_materialized_schedule(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    _normalize_cute_fragment_option(
        config_spec,
        config,
        "cute_materialized_schedule",
        _FragmentOption(
            lambda spec, _: spec.cute_materialized_schedule_available,
            "a proved compact row-resident pair",
            config_spec.cute_materialized_schedule_choices,
            excludes=(),
        ),
        fix_invalid=fix_invalid,
    )


def _normalize_cute_host_paired_sum(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    # (Imported here: the module is part of an import cycle with this one.)
    from ..host_sum_site import PAIRED_SUM_CHOICES

    key = "cute_host_paired_sum"
    value = config.get(key, "off")
    choices = host_sum_choices(config_spec)
    if value != "off" and value not in choices:
        if not fix_invalid:
            if value == "epilogue":
                raise InvalidConfig(
                    "the epilogue sum requires a sum(0) of a fresh FP32 tensor "
                    "of static row length that the kernel stores and the host "
                    "only sums"
                )
            if value in PAIRED_SUM_CHOICES or not choices:
                raise InvalidConfig(
                    "host sums require a typed independent pair, terminal "
                    "sum/cast or a 1-D sum/mean after the launch"
                )
            raise InvalidConfig(f"unsupported paired host sum layout: {value!r}")
        value = "off"
    if not choices:
        config.pop(key, None)
        return
    config[key] = value


def host_sum_choices(config_spec: ConfigSpec) -> tuple[str, ...]:
    """The choices of ``cute_host_paired_sum`` for this kernel: the helper
    layouts where a helper tail is proved, ``"epilogue"`` where the kernel can
    compute a ``sum(0)`` itself; empty when the knob does not apply."""
    # (Imported here: the module is part of an import cycle with this one.)
    from ..host_sum_site import PAIRED_SUM_CHOICES

    choices: tuple[str, ...] = ()
    if config_spec.cute_host_paired_sum_available:
        choices += PAIRED_SUM_CHOICES[1:]
    if config_spec.cute_host_partial_sum_available:
        choices += ("epilogue",)
    return (PAIRED_SUM_CHOICES[0], *choices) if choices else ()


def _normalize_cute_reduction_sequence(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    key = "cute_reduction_sequence"
    if not config_spec.cute_sequence_reduction_blocks:
        if key in config and not fix_invalid:
            raise InvalidConfig(
                "resident sequences require a device-tile reduction chain"
            )
        config.pop(key, None)
        return
    value = config.setdefault(key, "scalar")
    if value not in ("scalar", "reload", "resident", "bounded", "bounded_layout"):
        if fix_invalid:
            config[key] = "scalar"
        else:
            raise InvalidConfig(f"unsupported CuTe reduction sequence: {value!r}")


def _normalize_cute_reduction_local_tree(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    key = "cute_reduction_local_tree"
    value = config.get(key, False)
    if value is False:
        config.pop(key, None)
        return
    if (
        value is True
        and config_spec.cute_resident_reduction_blocks
        and config.get("cute_reduction_schedule") in ("resident", "pipelined")
    ):
        return
    if fix_invalid:
        config.pop(key, None)
    else:
        raise InvalidConfig(
            "cute_reduction_local_tree requires a resident FP32 sum schedule"
        )


def _normalize_cute_reduction_row_output(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    row_key = "cute_reduction_row_schedule"
    pack_key = "cute_reduction_pack_output"
    row = config.get(row_key, "batched")
    resident = bool(config_spec.cute_resident_reduction_blocks) and config.get(
        "cute_reduction_schedule"
    ) in ("resident", "pipelined")
    if row == "batched":
        config.pop(row_key, None)
    elif (
        type(row) is str
        and row in ("serial", "serial_deferred")
        and resident
        and (
            row != "serial_deferred"
            or (
                config.get("cute_reduction_schedule") == "pipelined"
                and config.get("cute_reduction_pipeline_depth", 2) == 2
            )
        )
    ):
        pass
    elif fix_invalid:
        config.pop(row_key, None)
    else:
        raise InvalidConfig(
            f"{row_key} requires a resident schedule; deferred retirement requires a two-slot pipeline"
        )
    pack = config.get(pack_key, False)
    if pack is False:
        config.pop(pack_key, None)
    elif (
        pack is True
        and resident
        and config_spec.target_device_capability is not None
        and config_spec.target_device_capability[0] == 10
    ):
        pass
    elif fix_invalid:
        config.pop(pack_key, None)
    else:
        raise InvalidConfig(
            f"{pack_key} requires a Boolean and a resident FP32 output product on SM100"
        )


def _normalize_cute_reduction_schedule(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    key = "cute_reduction_schedule"
    group_key = "cute_reduction_group_rows"
    depth_key = "cute_reduction_pipeline_depth"
    values_key = "cute_reduction_row_values"
    loads_key = "cute_reduction_repeated_loads"
    if not config_spec.cute_resident_reduction_blocks:
        keys = (key, group_key, depth_key, values_key, loads_key)
        if any(k in config for k in keys) and not fix_invalid:
            raise InvalidConfig(
                "resident CuTe reductions require static serial-row sums"
            )
        config.pop(key, None)
        config.pop(group_key, None)
        config.pop(depth_key, None)
        config.pop(values_key, None)
        config.pop(loads_key, None)
        return
    value = config.setdefault(key, "scalar")
    if value not in ("scalar", "resident", "pipelined"):
        if fix_invalid:
            config[key] = "scalar"
        else:
            raise InvalidConfig(f"unsupported CuTe reduction schedule: {value!r}")
    group = config.setdefault(group_key, 1)
    if type(group) is not int or group not in (1, 2, 3, 4):
        if fix_invalid:
            config[group_key] = 1
        else:
            raise InvalidConfig(f"unsupported CuTe reduction group size: {group!r}")
    if config[key] == "scalar":
        config[group_key] = 1
    # An omitted depth must not add a key to old normalized configs or
    # generated-source headers. The search fragment still defaults to 2.
    depth = config.get(depth_key, 2)
    if type(depth) is not int or depth not in (2, 4):
        if fix_invalid:
            config[depth_key] = 2
        else:
            raise InvalidConfig(f"unsupported CuTe reduction pipeline depth: {depth!r}")
    if config[key] != "pipelined" and config.get(depth_key, 2) != 2:
        if fix_invalid:
            config[depth_key] = 2
        else:
            raise InvalidConfig(
                "CuTe reduction pipeline depth 4 requires the pipelined schedule"
            )
    # (an omitted one, the stage, adds no key either)
    values = config.get(values_key, "stage")
    if values_key in config and not config_spec.cute_resident_row_values:
        if not fix_invalid:
            raise InvalidConfig(
                "cute_reduction_row_values requires a row loop that loads a "
                "value of the row's own"
            )
        config.pop(values_key)
    elif values not in ("stage", "register"):
        if fix_invalid:
            config.pop(values_key)
        else:
            raise InvalidConfig(f"unsupported CuTe reduction row values: {values!r}")
    elif values == "register" and config[key] != "pipelined":
        if fix_invalid:
            config.pop(values_key)
        else:
            raise InvalidConfig(
                "CuTe reduction row values in registers require the pipelined schedule"
            )
    loads = config.get(loads_key, "row")
    if loads_key in config and not config_spec.cute_resident_repeated_loads:
        if not fix_invalid:
            raise InvalidConfig(
                "cute_reduction_repeated_loads requires a row loop that loads "
                "something for each row alike"
            )
        config.pop(loads_key)
    elif loads not in ("row", "block"):
        if fix_invalid:
            config.pop(loads_key)
        else:
            raise InvalidConfig(f"unsupported CuTe reduction repeated loads: {loads!r}")
    elif loads == "block" and config[key] == "scalar":
        if fix_invalid:
            config.pop(loads_key)
        else:
            raise InvalidConfig(
                "CuTe reduction repeated loads once per block require a resident "
                "or pipelined schedule"
            )


def cute_store_policy_choices(config_spec: ConfigSpec) -> tuple[str, ...]:
    """The store policies some config of the kernel can keep.

    ``l2_evict_last`` on the packet flushes is a fixed descriptor validated
    for one target (``cute_l2_evict_last_store_policy_supported``). The
    paired attention schedule's output stores make their policy word at run
    time instead (``createpolicy``), on every device the schedule runs on,
    so a kernel with that schedule (``paired_output_stores``) is offered the
    choice without the descriptor: ``_normalize_paired_store_policy`` keeps
    it for the configs on that schedule."""
    if config_spec.cute_l2_evict_last_store_policy_supported or paired_output_stores(
        config_spec.cute_mma_dag_facts
    ):
        return ("default", "streaming", "l2_evict_last")
    return ("default", "streaming")


def _normalize_cute_store_policy(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    key = "cute_store_policy"
    if key not in config:
        return
    value = config[key]
    names = ("default", "streaming", "l2_evict_last")
    if value not in names:
        if not fix_invalid:
            raise InvalidConfig(
                f"{key} must be one of ('default', 'streaming', 'l2_evict_last'), "
                f"got {value!r}"
            )
        config[key] = "default"
    else:
        # The policy's name, whatever compared equal to it (a member of a
        # ``StrEnum`` or of a ``str`` enum, whose repr is not that name):
        # code generation renders the normalized value.
        config[key] = names[names.index(value)]
    if config[key] == "l2_evict_last" and "l2_evict_last" not in (
        cute_store_policy_choices(config_spec)
    ):
        config[key] = "default"


def _normalize_paired_store_policy(
    config_spec: ConfigSpec, config: dict[str, object]
) -> None:
    """Keep ``cute_store_policy="l2_evict_last"`` without the packet
    flushes' fixed descriptor only on the paired attention schedule.

    Runs behind the MMA-DAG normalization, which settles the schedule: a
    config of a kernel with the paired schedule that selects another body
    has only the packet flushes to apply the policy to, and takes the
    default as it does on a kernel without the schedule
    (``_normalize_cute_store_policy``)."""
    if (
        config.get("cute_store_policy") == "l2_evict_last"
        and not config_spec.cute_l2_evict_last_store_policy_supported
        and any(
            config.get(name) != value for name, value in PAIRED_CAPTURE_SCHEDULE.items()
        )
    ):
        config["cute_store_policy"] = "default"


def _normalize_cute_scalar_store_policy(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``cute_scalar_store_policy`` (``scalar_store_policy``) is one of its
    names, absent meaning ``default``.  It is no field of the flat search
    layout: no search samples it, and the search space and config-spec
    fingerprint of a kernel are what they were before the key existed.  A
    config names it, and ``autotune_config_overrides`` lays it over every
    candidate of a search.

    It reads as ``default`` where it changes no store: the descriptor
    policies on a target where their fixed descriptor is not validated
    (``streaming`` needs none, as for ``cute_store_policy``), and every
    policy in a kernel whose memory-op facts hold no store to a global
    tensor, a kernel whose only memory operations are atomics among them
    (the facts leave atomics out, so its list is empty).  A spec that no
    kernel filled in (no ``kernel_grid_fact``, no memory-op facts) keeps
    it.  Whether a store of a kernel with global stores renders as an
    element store or in a packet depends on the config and the lane passes,
    so a config whose stores all go in packets keeps the policy and renders
    as the default: harmless, since no search samples it."""
    key = SCALAR_STORE_POLICY_KEY
    if key not in config:
        return
    value = config[key]
    if value not in SCALAR_STORE_POLICIES:
        if not fix_invalid:
            raise InvalidConfig(
                f"{key} must be one of {SCALAR_STORE_POLICIES!r}, got {value!r}"
            )
        config[key] = "default"
        return
    # The policy's name, whatever compared equal to it (a member of a
    # ``StrEnum``): code generation renders the normalized value.
    policy = SCALAR_STORE_POLICIES[SCALAR_STORE_POLICIES.index(value)]
    facts = config_spec.memory_op_facts
    # The analysis that records the facts records the grid as well.
    filled = bool(facts) or config_spec.kernel_grid_fact is not None
    if (
        policy in SCALAR_DESCRIPTOR_POLICIES
        and not config_spec.cute_l2_evict_last_store_policy_supported
    ) or (
        filled
        and not any(fact.kind == "store" and fact.dtype is not None for fact in facts)
    ):
        policy = "default"
    config[key] = policy


def _normalize_cute_exact_div_form(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``cute_exact_div_form`` picks how an fp32 division by a
    loop-invariant divisor is lowered on CuTe under
    ``Settings.cute_exact_division`` (both forms give the IEEE quotient bit
    for bit): ``redo`` speculates the Markstein sequence over the loop and
    re-runs the loop on a hard case, ``plain`` keeps ``div.rn`` per
    element.  A recorded config carrying the retired
    ``guard`` form is repaired to ``plain`` (fail closed: the plain
    division is what every form must equal), as is any unknown value
    under ``fix_invalid``.  A kernel without such a division has nothing
    for the knob to choose; it is dropped.  The gate
    (``has_hoistable_fp32_divisions``) is a graph-level necessary
    condition: a kernel whose divisions the AST pass then declines keeps
    the knob, with both forms rendering identically."""
    key = "cute_exact_div_form"
    if key not in config:
        return
    value = config[key]
    if value in _CUTE_EXACT_DIV_FORM_RETIRED:
        config[key] = value = "plain"
    if value not in CUTE_EXACT_DIV_FORMS:
        if not fix_invalid:
            raise InvalidConfig(
                f"{key} must be one of {CUTE_EXACT_DIV_FORMS}, got {value!r}"
            )
        config[key] = "plain"
    if not config_spec.cute_exact_division_sites or config_spec.matmul_facts:
        config.pop(key, None)


def _normalize_cute_pipeline_row_packets(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``cute_pipeline_row_packets`` is ``False`` (a looped sweep's first row
    packet alone rides the load pipeline), ``True`` (every packet), or the
    registers per thread ptxas then caps the kernel at (any count from 2 to
    255, not 1, which equals ``True`` and hashes as it; the search offers
    ``PIPELINE_ROW_PACKET_CHOICES``).  A kernel
    without a looped sweep of two or more tensors
    (``cute_pipeline_row_packet_sites``) has no other packets: there an
    explicit ``False`` is dropped, as is anything else under
    ``fix_invalid``, and any other value is an error.  An absent knob stays
    absent (``False``), so compiler seeds normalize to themselves."""
    key = PIPELINE_ROW_PACKETS_KEY
    if key not in config:
        return
    value = config[key]
    if not (type(value) is bool or (type(value) is int and 2 <= value <= 255)):
        if not fix_invalid:
            raise InvalidConfig(
                f"{key} must be a boolean or a register count from 2 to 255, "
                f"got {value!r}"
            )
        config[key] = value = False
    if not config_spec.cute_pipeline_row_packet_sites:
        if value is not False and not fix_invalid:
            raise InvalidConfig(
                f"{key} requires a looped sweep reading two or more tensors"
            )
        config.pop(key)


def _normalize_cute_row_lookahead_stages(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``cute_row_lookahead_stages`` (``row_lookahead``) is 0 or 1, absent
    meaning 0.  It is no field of the flat search layout: no search samples
    it, and the search space and config-spec fingerprint of a kernel are what
    they were before the key existed.  A config names it, and
    ``autotune_config_overrides`` lays it over every candidate of a search.
    An explicit 0 is dropped: it renders as the key's absence.

    1 needs what the config and the spec can show
    (``row_lookahead_config_refusal``: a target with ``cp.async``, no
    matmul, ``pid_type='flat'``, no explicit ``hl.pdl_*`` marker, and
    ``cute_min_blocks_per_mp`` of at least 2); a config that lacks it is
    refused, as is any other value (``fix_invalid`` drops the key).  The
    loop's own conditions are checked when the kernel renders, which refuses
    a kernel without such a loop."""
    key = ROW_LOOKAHEAD_KEY
    if key not in config:
        return
    value = config[key]
    if type(value) is not int or value not in ROW_LOOKAHEAD_STAGES:
        if not fix_invalid:
            raise InvalidConfig(
                f"{key} must be one of {ROW_LOOKAHEAD_STAGES!r}, got {value!r}"
            )
        config.pop(key)
        return
    if value == 0:
        config.pop(key)
        return
    reason = row_lookahead_config_refusal(config_spec, config)
    if reason is not None:
        if not fix_invalid:
            raise InvalidConfig(f"{key}=1 requires {reason}")
        config.pop(key)


def _normalize_cute_async_load_pipeline(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    keys = (
        "cute_async_load_stages",
        "cute_async_load_lookahead",
        "cute_async_load_group_rows",
        "cute_async_load_cache",
        "cute_async_store_policy",
    )
    if not config_spec.cute_async_load_pipeline_enabled:
        supplied = [key for key in keys if key in config]
        if supplied and not fix_invalid:
            raise InvalidConfig(
                "CuTe async state-load knobs require a compatible in-place "
                "vector state update"
            )
        for key in supplied:
            config.pop(key, None)
        return

    defaults: dict[str, object] = {
        "cute_async_load_stages": 0,
        "cute_async_load_lookahead": 4,
        "cute_async_load_group_rows": 2,
        "cute_async_load_cache": "cg",
        "cute_async_store_policy": "default",
    }
    choices: dict[str, tuple[object, ...]] = {
        "cute_async_load_stages": (0, 3, 4, 5),
        "cute_async_load_lookahead": (2, 3, 4),
        "cute_async_load_group_rows": (2, 4),
        "cute_async_load_cache": ("cg", "ca"),
        "cute_async_store_policy": ("default", "l2_evict_last"),
    }
    integer_keys = frozenset(
        {
            "cute_async_load_stages",
            "cute_async_load_lookahead",
            "cute_async_load_group_rows",
        }
    )
    lookahead_was_supplied = "cute_async_load_lookahead" in config
    for key in keys:
        value = config.setdefault(key, defaults[key])
        if value not in choices[key] or (
            key in integer_keys and type(value) is not int
        ):
            if fix_invalid:
                config[key] = defaults[key]
            else:
                raise InvalidConfig(
                    f"{key} must be one of {choices[key]!r}, got {value!r}"
                )
    if (
        config["cute_async_store_policy"] == "l2_evict_last"
        and not config_spec.cute_l2_evict_last_store_policy_supported
    ):
        # Old pinned configs remain loadable on other targets/toolchains,
        # where the transform has always failed closed to the default path.
        config["cute_async_store_policy"] = "default"
    stages = cast("int", config["cute_async_load_stages"])
    if stages > 0 and not lookahead_was_supplied:
        config["cute_async_load_lookahead"] = min(
            cast("int", defaults["cute_async_load_lookahead"]), stages - 1
        )
    lookahead = cast("int", config["cute_async_load_lookahead"])
    if stages == 0:
        for key in keys[1:]:
            config[key] = defaults[key]
    elif lookahead >= stages:
        if fix_invalid:
            config["cute_async_load_lookahead"] = stages - 1
        else:
            raise InvalidConfig(
                "cute_async_load_lookahead must be smaller than cute_async_load_stages"
            )


def _normalize_cute_signed_bitfield_bf16(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    key = "cute_signed_bitfield_bf16"
    value = config.get(key, False)
    if type(value) is bool and (
        not value or config_spec.cute_signed_bitfield_bf16_available
    ):
        if not value:
            config.pop(key, None)
        return
    if fix_invalid:
        config.pop(key, None)
        return
    raise InvalidConfig(
        f"{key}={value!r} requires a Boolean and a signed-byte BF16 candidate on sm_100a or sm_107a"
    )


def _normalize_cute_bf16x2_recurrence(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    key = "cute_bf16x2_recurrence"
    if not config_spec.cute_bf16x2_recurrence_enabled:
        if key in config and not fix_invalid:
            raise InvalidConfig(
                "cute_bf16x2_recurrence requires a compatible BF16 recurrence"
            )
        config.pop(key, None)
        return
    value = config.setdefault(key, False)
    if not isinstance(value, bool):
        if fix_invalid:
            config[key] = False
        else:
            raise InvalidConfig(f"{key} must be a boolean, got {value!r}")
    elif config.get("cute_async_load_stages", 0) == 0:
        config[key] = False


def _normalize_cute_vector_reductions(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    for key in (
        "cute_independent_reduction",
        "cute_cluster_warp_online",
        "cute_register_row",
        "cute_register_row_tensor_copy",
        "cute_scalar_epilogue",
        "cute_scalar_epilogue_keep_inputs",
        "cute_scalar_epilogue_owner_fold",
        "cute_warp_fp32_redux",
        "cute_register_tile_warp_fold",
        "cute_register_tile_cooperative_fold",
        "cute_register_tile_store_first",
        "cute_replicated_reduction",
        "cute_vector_packet_unroll",
        "cute_grid_lane_jam",
        "cute_scratch_forwarding",
        "cute_uniform_lane_compares",
    ):
        if key in config and type(config[key]) is not bool:
            if fix_invalid:
                config[key] = False
            else:
                raise InvalidConfig(f"{key} must be a boolean")
    key = "cute_scalar_epilogue_owner_fold"
    if config.get(key) and not config.get("cute_scalar_epilogue"):
        if fix_invalid:
            config[key] = False
        else:
            raise InvalidConfig(f"{key} requires cute_scalar_epilogue")
    key = "cute_register_row_tensor_copy"
    if config.get(key) and not config.get("cute_register_row"):
        if fix_invalid:
            config[key] = False
        else:
            raise InvalidConfig(f"{key} requires cute_register_row")


def predicated_element_loads_offered(config_spec: ConfigSpec) -> bool:
    """Whether ``cute_predicated_element_loads`` is offered: a pointwise
    kernel with a load under an ``extra_mask`` that gathers single elements
    along its tensor's last dim at every config, through a scaled or loaded
    coordinate (``predicated_element_loads.has_masked_gather_sites``), or
    a kernel with a reduction and no matmul that loads one tensor at
    subscripts a constant apart, the taps of a window
    (``cute_window_tap_sites``; a pointwise kernel keeps the offer #4613
    measured), or that is offered ``cute_early_sweep_loads`` and loads
    through a gathered or computed coordinate or under an ``extra_mask``
    (``cute_guarded_lane_sites``).  Structure only."""
    if config_spec.pointwise_facts:
        return config_spec.cute_masked_gather_sites
    reductions = config_spec.reduction_kernel_fact
    return (
        (
            config_spec.cute_window_tap_sites
            # The element loads the early sweep loads issue beside the
            # reductions' own, masked where the reduction pads.
            or (
                early_sweep_loads_offered(config_spec)
                and config_spec.cute_guarded_lane_sites
            )
        )
        and reductions is not None
        and bool(reductions.reductions)
        and not config_spec.matmul_facts
    )


def early_sweep_loads_offered(config_spec: ConfigSpec) -> bool:
    """Whether ``cute_early_sweep_loads`` is offered: a kernel with a
    reduction and no matmul that loads a tensor no reduction reads, indexed
    by the reduction dimension and every dimension of the grid
    (``early_sweep_loads.has_late_read_operands``).  Structure only."""
    reductions = config_spec.reduction_kernel_fact
    return (
        config_spec.cute_late_read_sites
        and reductions is not None
        and bool(reductions.reductions)
        and not config_spec.matmul_facts
    )


def cached_gathers_offered(config_spec: ConfigSpec) -> bool:
    """Whether ``cute_cached_gathers`` is offered: a kernel with a reduction
    and no matmul that loads through a value it loads
    (``cached_gathers.has_loaded_index_gathers``).  Structure only."""
    reductions = config_spec.reduction_kernel_fact
    return (
        config_spec.cute_loaded_index_gather_sites
        and reductions is not None
        and bool(reductions.reductions)
        and not config_spec.matmul_facts
    )


def guarded_lanes_offered(config_spec: ConfigSpec) -> bool:
    """Whether ``cute_guarded_lanes`` is offered: a kernel with a load whose
    mask is more than its tiles' own
    (``guarded_lanes.has_guarded_lane_sites``) and without a matmul, whose
    operands are re-materialized under index overrides that the bound proof
    of the gathered coordinates does not read (``gathered_bounds``).
    Structure only, and not by what else the kernel does: beside a loop of
    such loads and the stores they feed, it may reduce or accumulate (a
    row's sum beside a store of the row and the next one, whose padded load
    of the next row the knob moves under the store's guard).  Where the
    loads take the flat NCHW form of a channel's elements (a BatchNorm's
    channel pass), the knob renders the knob-off code."""
    return config_spec.cute_guarded_lane_sites and not config_spec.matmul_facts


def unrolled_lane_packets_offered(config_spec: ConfigSpec) -> bool:
    """Whether ``cute_unrolled_lane_packets`` is offered: a kernel that
    loads a bf16 or 32-bit tensor through a computed or gathered coordinate
    or under an ``extra_mask``
    (``unrolled_lane_packets.has_unrolled_lane_packet_sites``) and holds no
    matmul, whose lowerings take the kernel's loads themselves (as for
    ``guarded_lanes_offered``).  Structure only."""
    return config_spec.cute_unrolled_lane_packet_sites and not config_spec.matmul_facts


def pointwise_guarded_lane_sites(config_spec: ConfigSpec) -> bool:
    """A pointwise kernel (no reduction, matmul or atomic) with a load whose
    mask is more than its tiles' own or whose coordinate is computed or
    gathered (``guarded_lanes.has_guarded_lane_sites``): kernels whose
    search opens ``cute_lane_unroll`` on such a site (the others are those
    of ``reducing_gathered_store_sites``).  The site is a structural proxy for
    lanes of element loads, not their only cause: such a load is an element
    load wherever its mask or coordinate varies along the lane, and, like
    any load, wherever its rows take no packets (an unaligned row length).
    A kernel of plain tile loads forms the same lane loops in the second
    case and takes the unroll there, but its search stays closed: the
    unroll was measured on kernels with these sites, and opening it there
    would add the field to the search of every pointwise kernel.  Narrower
    than ``guarded_lanes_offered``, the offer of the ``cute_guarded_lanes``
    knob, which also takes a kernel that reduces or accumulates beside such
    loads: there the unroll was measured where the kernel also stores
    through such a coordinate (``reducing_gathered_store_sites``), and the
    lane loops of a reduction have openers of their own besides (a strided
    reduction, a lone or a carried row).  Structure only."""
    return config_spec.cute_guarded_lane_sites and bool(config_spec.pointwise_facts)


def reducing_gathered_store_sites(config_spec: ConfigSpec) -> bool:
    """A kernel that is not pointwise (it reduces, accumulates, scans or
    updates atomically) and stores through a computed or gathered
    coordinate (``guarded_lanes.has_gathered_store_sites``) beside a load
    with a guarded-lane site (``guarded_lanes_offered``: the store alone
    opens nothing): with the pointwise kernels of
    ``pointwise_guarded_lane_sites``, the kernels whose search opens
    ``cute_lane_unroll`` on such a site.  A BatchNorm that takes a channel's
    statistics and normalizes it in one kernel walks the channel's flat NCHW
    elements twice (``x_flat[n * C * HW + c * HW + hw]``): the sweep that
    stores takes a thread's lanes as packets under their bound, one lane a
    trip, each behind the store of the lane before it, where the unroll
    issues the packets of all of them first (63.5 to 58.3 us on a GB300 for
    [128, 1024, 14, 14] bf16 with two packets a thread).  A reduction that
    only loads through such a site (a row sum over a padded load) has no
    sweep of that kind, and keeps the knob closed unless an opener of its
    own applies (a strided reduction, a lone or a carried row).  Structure
    only."""
    return (
        config_spec.cute_gathered_store_sites
        and guarded_lanes_offered(config_spec)
        and not config_spec.pointwise_facts
    )


def fmnmx_extrema_offered(config_spec: ConfigSpec) -> bool:
    """Whether ``cute_fmnmx_extrema`` is offered: a pointwise kernel with an
    fp32 maximum or minimum of two tensors
    (``handler_ops.has_fp32_extrema``).  Structure only."""
    return config_spec.cute_fmnmx_extrema_sites and bool(config_spec.pointwise_facts)


def _reads_along(access: MemoryOpFact, block: int) -> list[bool]:
    """The subscripts of a load that run along ``block``'s axis, in order:
    True for the block's tile itself at the load's stride-1 position, False
    for one that gathers along the axis (a scaled coordinate, or the tile
    on another dim than the stride-1 one).  One load can have both
    (``x[tile, tile]`` over a square): ``_reads_packets`` takes it for a
    gather, ``loads_gather_along`` for a direct load."""
    return [
        tile == block and stride == 1 and scale == 1
        for tile, affine, stride, scale in zip(
            access.subscript_block_ids,
            access.subscript_affine_block_ids,
            access.subscript_strides,
            access.subscript_index_scales,
            strict=False,
        )
        if block in (tile, affine)
    ]


def _reads_packets(access: MemoryOpFact, packet_block: int) -> bool | None:
    """How a load reads ``packet_block``'s axis: True for the block's tile
    itself at the load's stride-1 position (the threads of a vector lane
    there load packets), False for a load that does not index the axis, and
    None for one that gathers along it (a window over the contiguous dim, a
    scaled coordinate), which reads scalars, one per lane."""
    direct = False
    for itself in _reads_along(access, packet_block):
        if not itself:
            return None
        direct = True
    return direct


def loads_take_packets(config_spec: ConfigSpec, packet_block: int) -> bool:
    """Whether the loads along ``packet_block`` read its tile itself at their
    stride-1 position, so the threads of a vector lane there load packets: a
    load that gathers along the axis (a window over the contiguous dim, a
    scaled coordinate) reads scalars, one per lane."""
    direct = False
    for access in config_spec.memory_op_facts:
        if access.kind != "load":
            continue
        reads = _reads_packets(access, packet_block)
        if reads is None:
            return False
        direct = direct or reads
    return direct


def extremum_packet_loads(device_ir: DeviceIR, packet_block: int) -> int:
    """The most packet loads along ``packet_block`` (``loads_take_packets``)
    that one fp32 extremum fold joins: a tree of ``torch.maximum`` /
    ``minimum`` whose leaves are the loads themselves, through dtype casts at
    most (the nine taps of a 3x3 max pooling: 9).  A load whose value
    reaches an extremum through other arithmetic is not one of its packets:
    the taps an average pooling adds up before a leaky ReLU count 0.
    Structure only, no extents."""
    from ....language.memory_ops import load as language_load
    from ...device_ir import MEMORY_OP_FACT_META
    from ..handler_ops import is_fp32_extremum

    cast_target = torch.ops.prims.convert_element_type.default
    most = 0
    for info in device_ir.graphs:
        # Per node, the packet loads it is an extremum fold (or a cast) of.
        folded: dict[Node, frozenset[Node]] = {}
        for node in info.graph.nodes:
            if node.op != "call_function":
                continue
            if node.target is language_load:
                if any(
                    _reads_packets(fact, packet_block)
                    for fact in node.meta.get(MEMORY_OP_FACT_META, ())
                ):
                    folded[node] = frozenset((node,))
            elif node.target is cast_target:
                if (source := node.args[0]) in folded:
                    folded[node] = folded[source]
            elif is_fp32_extremum(node):
                folded[node] = frozenset().union(
                    *(folded.get(operand, ()) for operand in node.all_input_nodes)
                )
                most = max(most, len(folded[node]))
    return most


def packet_tile_storage_order(
    config_spec: ConfigSpec,
    blocks: Sequence[int],
    packet_block: int,
    *,
    layout_changing_gathers: bool = False,
) -> list[int] | None:
    """The tile ``blocks`` from the stride-1 axis outward, as every store
    that indexes all of them lays them out (by ascending stride); None
    without such a store, or when two disagree or ``packet_block`` is not the
    stride-1 axis of one.

    ``layout_changing_gathers`` also orders the tiles of stores that agree
    on a layout with another tile at stride 1, where the loads gather for
    them (``gathers_for_stores``: the taps of a pooling window over a
    channels-last activation, stored channel-first) and do not feed a copy.
    The order is then ``packet_block`` followed by the other tiles as the
    stores lay them out."""
    found: list[int] | None = None
    for access in config_spec.memory_op_facts:
        indexed = access.subscript_block_ids
        if (
            access.kind != "store"
            or len(indexed) != len(blocks)
            or set(indexed) != set(blocks)
            or len(access.subscript_strides) != len(indexed)
        ):
            continue
        by_stride = sorted(zip(access.subscript_strides, indexed, strict=True))
        strides = [stride for stride, _ in by_stride]
        order = [cast("int", block) for _, block in by_stride]
        if (
            strides[0] != 1
            or len(set(strides)) != len(strides)
            or (found is not None and found != order)
        ):
            return None
        found = order
    if found is None or found[0] == packet_block:
        return found
    if not layout_changing_gathers or not gathers_for_stores(config_spec, found):
        return None
    return [packet_block, *(block for block in found if block != packet_block)]


def gathers_for_stores(config_spec: ConfigSpec, order: Sequence[int]) -> bool:
    """Whether the loads of a kernel gather for its stores, which lay the
    tiles out as ``order`` (``packet_tile_storage_order``), where a copy has
    one load per store.  Loads and stores are counted on one measure: those
    that run along every tile of ``order``, each through the tile itself or
    through a coordinate computed from the tile's index (an affine block in
    the fact).  A bias along the channels and a mask of the rows do not,
    and neither does a load or a store through an index tensor that is
    itself loaded, which has no affine block.  Either makes the loads a
    gather:

    - one of them reaches a tile through a computed coordinate, an affine
      block without a tile of its own in its fact: the taps of a strided
      window, a subsample, and a lone such load too, a copy through a
      shifted or reshaped tile index.  The seeds that serve copies
      (``CuteTransposedStoreSeedsHeuristic``) read the tiles of a load and
      have none to read there.  Which coordinates keep their tile is the
      fact's to say and not this test's: today a tile's index plus a
      constant does (``add_tile_with_offset_metadata``), and
      ``2 * tile.index + j``, ``tile.index - 1`` and ``tile.index[:, None]``
      do not;
    - there are more of them than stores, counted over the kernel and not
      per stored element: the taps of a window with fewer outputs than
      taps, the operands of a sum.  A window that stores as many outputs as
      it has taps (the maximum and the minimum of a pair, to a buffer each)
      has a copy's loads per store and is left to the copies' seeds, as two
      copies in one kernel are, also where one of them is stored through a
      coordinate computed from a tile's index.

    False as well where a store through such a coordinate lays the tiles
    out in another order than ``order``: the stores then have no one layout
    for the threads to follow.

    A known over-seed: a copy stored through a loaded index
    (``out[rows[tile], ...]``) beside another copy.  That store is not
    counted and its load is, two loads for one store, so the kernel reads
    as a gather and is seeded.  Structure only, no extents."""
    along = [
        access
        for access in config_spec.memory_op_facts
        if set(access.subscript_affine_block_ids) == set(order)
    ]
    taps = [access for access in along if access.kind == "load"]
    stores = [access for access in along if access.kind == "store"]
    for access in stores:
        # Every block here is one of ``order``'s: none is None.
        by_stride = sorted(
            zip(
                access.subscript_strides,
                access.subscript_affine_block_ids,
                strict=False,
            )
        )
        if [block for _, block in by_stride] != list(order):
            return False
    return len(taps) > len(stores) or any(
        None in access.subscript_block_ids for access in taps
    )


def loads_gather_along(config_spec: ConfigSpec, block: int) -> bool:
    """Whether every load that runs along ``block`` gathers there (a scaled
    or offset coordinate of the tile, or the tile on a dim that is not the
    load's stride-1 one) and at least one does: none reads the tile itself
    at its stride-1 position, the direct loads of ``loads_take_packets``.
    A kernel with one direct load of the tile beside its gathers (a padded
    copy next to a gathered operand) streams that load in packets and is
    not such a kernel."""
    gathers = False
    for access in config_spec.memory_op_facts:
        if access.kind != "load":
            continue
        for itself in _reads_along(access, block):
            if itself:
                return False
            gathers = True
    return gathers


def _normalize_gated_boolean(
    config: dict[str, object],
    key: str,
    *,
    enabled: bool,
    requirement: str,
    fix_invalid: bool,
    fill: bool = True,
    default: bool = False,
) -> None:
    """A boolean knob the search surface offers only when ``enabled``, and
    otherwise absent.  Where it is not offered, an explicit value other than
    ``default`` or ``False`` is an error (``"{key} requires {requirement}"``)
    unless ``fix_invalid``; ``False`` and ``default``, the values that the
    configs a search produces spell out, are dropped: a tuned config stays
    valid where its kernel no longer offers the knob (a larger target,
    aliased arguments).  ``fill=False`` leaves an absent knob absent, its
    default implied as the plain lowering booleans leave theirs, so a config
    without it (a compiler seed) normalizes to itself.  ``default`` says no
    more than which value is dropped: where the knob is offered, ``fill``
    and ``fix_invalid`` still write ``False``."""
    if not enabled:
        value = config.get(key, False)
        if value is not False and value is not default and not fix_invalid:
            raise InvalidConfig(f"{key} requires {requirement}")
        config.pop(key, None)
        return
    if not fill and key not in config:
        return
    value = config.setdefault(key, False)
    if type(value) is not bool:
        if fix_invalid:
            config[key] = False
        else:
            raise InvalidConfig(f"{key} must be a boolean, got {value!r}")


# The options that state a dependent-launch policy, read off the one table
# of them (``mma_dag_surface.CAPTURE_POLICY``). A proved paired kernel takes
# its guarded default only from a config that names none of them.
_CUTE_PDL_POLICY_KEYS = tuple(CAPTURE_POLICY)


def _names_cute_pdl_policy(config: Mapping[str, object]) -> bool:
    return any(key in config for key in _CUTE_PDL_POLICY_KEYS)


def sinks_vector_packets(config: Mapping[str, object]) -> bool:
    """Whether ``config`` sinks a vector loop of packets: ``cute_vloop_sink``
    with a vector width of two or more, the form ``cute_accumulate_stores``
    takes effect in (``_normalize_accumulate_stores_sink``) and the seeds its
    coverage witnesses carry it on (``register_accumulate_stores_coverage``)."""
    widths = config.get("cute_vector_widths")
    return (
        config.get("cute_vloop_sink") is True
        and isinstance(widths, list)
        and any(isinstance(width, int) and width >= 2 for width in widths)
    )


def _normalize_accumulate_stores_sink(
    config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``cute_accumulate_stores`` takes effect only with the vector-loop sink
    (``cute_vloop_sink`` with a vector width of two or more), whose packets
    the unrolled lanes load ahead of the stores the knob moves; without
    them it loses (``register_accumulate_stores_coverage``).  In G02's
    searches every winner with the knob on had the sink (35 of 50 kernels
    that offer the knob); knob-on rows without it are candidates the search
    spends to learn nothing, so they normalize to the knob-off code they
    lose to, and an explicit request is an error unless ``fix_invalid``."""
    if config.get("cute_accumulate_stores") is not True or sinks_vector_packets(config):
        return
    if not fix_invalid:
        raise InvalidConfig(
            "cute_accumulate_stores requires cute_vloop_sink with a vector "
            "width of two or more"
        )
    config["cute_accumulate_stores"] = False


def _normalize_cute_pdl(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``cute_pdl`` is a boolean (programmatic dependent launch);
    ``cute_pdl_release`` names where the kernel releases its dependents
    (``auto`` unless given: ``entry`` or ``none`` by the grid, resolved at
    codegen so a flat configuration, which always carries the value, and
    a dict without the key render alike) and only acts when ``cute_pdl``
    is on; ``cute_pdl_spread`` (a boolean) pads the kernel's shared
    memory to one wave's density and rides on ``cute_pdl`` the same way,
    as does ``cute_pdl_defer_wait`` (a boolean: the wait deferred to the
    kernel's first written tensor where a captured launch proves that
    safe, ``pdl_defer_wait``), on which ``cute_pdl_detach`` rides in turn
    (a boolean: a captured launch leaves the launches it is independent
    of).
    With the knob off a non-default placement stays in the config
    (inert, like every other knob the kernel does not read) so a flat
    configuration survives the unflatten/flatten round trip the search
    relies on; the default placement is dropped there, so the default
    config and every knob-off config without a placement read alike.
    Config identity is therefore not canonical for this key: a knob-off
    config with ``none`` and one without the key, or a knob-on config
    with ``auto`` and one without the key, hash and compare as different
    configs while generating the same code.

    A kernel with the capture-time dependency proof resolves an absent
    ``cute_pdl`` to its guarded default only when the config names none of
    the dependent-launch options (``_normalize_cute_pdl_capture_overlap``),
    so a config that names another of them records ``cute_pdl=False`` here,
    before an inert default it wrote out is dropped."""
    if (
        "cute_pdl" not in config
        and capture_policy_available(config_spec)
        and _names_cute_pdl_policy(config)
    ):
        config["cute_pdl"] = False
    pdl = config.get("cute_pdl", False)
    if type(pdl) is not bool:
        if not fix_invalid:
            raise InvalidConfig("cute_pdl must be a boolean")
        pdl = False
    if "cute_pdl" in config or pdl:
        config["cute_pdl"] = pdl
    release = config.get("cute_pdl_release", CUTE_PDL_RELEASE_DEFAULT)
    if release not in CUTE_PDL_RELEASE_CHOICES:
        if not fix_invalid:
            raise InvalidConfig(
                f"cute_pdl_release must be one of {CUTE_PDL_RELEASE_CHOICES!r}, "
                f"got {release!r}"
            )
        release = CUTE_PDL_RELEASE_DEFAULT
    if not pdl and release == CUTE_PDL_RELEASE_DEFAULT:
        config.pop("cute_pdl_release", None)
    elif "cute_pdl_release" in config:
        config["cute_pdl_release"] = release
    spread = config.get(CUTE_PDL_SPREAD_KEY, False)
    if type(spread) is not bool:
        if not fix_invalid:
            raise InvalidConfig(f"{CUTE_PDL_SPREAD_KEY} must be a boolean")
        spread = False
    if not pdl and spread is False:
        config.pop(CUTE_PDL_SPREAD_KEY, None)
    elif CUTE_PDL_SPREAD_KEY in config:
        config[CUTE_PDL_SPREAD_KEY] = spread
    # ``cute_pdl_defer_wait`` (a boolean) rides on ``cute_pdl`` like the
    # pad. It is in no search layout (a kernel's isolated timing cannot see
    # where the kernel waits), so only a config that names it holds it.
    defer = config.get(CUTE_PDL_DEFER_WAIT_KEY, False)
    if type(defer) is not bool:
        if not fix_invalid:
            raise InvalidConfig(f"{CUTE_PDL_DEFER_WAIT_KEY} must be a boolean")
        defer = False
    if not pdl and defer is False:
        config.pop(CUTE_PDL_DEFER_WAIT_KEY, None)
    elif CUTE_PDL_DEFER_WAIT_KEY in config:
        config[CUTE_PDL_DEFER_WAIT_KEY] = defer
    # ``cute_pdl_detach`` (a boolean) rides on the deferred wait, whose
    # contract it extends, and is in no search layout either.
    detach = config.get(CUTE_PDL_DETACH_KEY, False)
    if type(detach) is not bool:
        if not fix_invalid:
            raise InvalidConfig(f"{CUTE_PDL_DETACH_KEY} must be a boolean")
        detach = False
    if not (pdl and defer) and detach is False:
        config.pop(CUTE_PDL_DETACH_KEY, None)
    elif CUTE_PDL_DETACH_KEY in config:
        config[CUTE_PDL_DETACH_KEY] = detach
    if config_spec.has_explicit_pdl:
        # Explicit markers own the wait/release; canonicalize all automatic
        # policies to one identity so search does not retime identical code.
        config["cute_pdl"] = False
        config.pop("cute_pdl_release", None)
        config.pop(CUTE_PDL_SPREAD_KEY, None)
        config.pop(CUTE_PDL_DEFER_WAIT_KEY, None)
        config.pop(CUTE_PDL_DETACH_KEY, None)


def _takes_capture_default(available: bool, config: Mapping[str, object]) -> bool:
    """Whether ``config`` gets the proved paired kernel's guarded
    dependent-launch policy (``CUTE_PDL_CAPTURE_DEFAULT``) on a kernel whose
    ``capture_policy_available`` is ``available``
    (``mma_dag_surface.paired_capture_schedule``): it selects that schedule
    and names no dependent-launch option.  Normalization and the default of
    a config flattened before it is normalized share this rule."""
    paired = paired_capture_schedule(available, config)
    return paired and not _names_cute_pdl_policy(config)


def _normalize_cute_pdl_capture_overlap(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    key = CUTE_PDL_CAPTURE_OVERLAP_KEY
    available = capture_policy_available(config_spec)
    if _takes_capture_default(available, config):
        # A config that names no dependent-launch option takes the guarded
        # policy of the proved paired schedule. Naming any of them keeps
        # exactly what the config says, with an absent ``cute_pdl`` off as
        # everywhere else (flat search configs always name it, so the search
        # domain is unchanged): ``_normalize_cute_pdl``, which runs first,
        # recorded that as ``cute_pdl=False``, so such a config stays
        # declined when it is normalized again.
        config.update(CUTE_PDL_CAPTURE_DEFAULT)
    value = config.get(key, False)
    if type(value) is not bool:
        if not fix_invalid:
            raise InvalidConfig(f"{key} must be a boolean")
        value = False
    eligible = capture_overlap_eligible(available, config)
    if value and not eligible and not fix_invalid:
        raise InvalidConfig(
            f"{key}=True requires a supported paired attention kernel, "
            "cute_pdl=True, cute_pdl_spread=False and automatic, entry, "
            "loader-tail or last-wave release"
        )
    if config.get("cute_pdl_release") == "loader_tail" and not (eligible and value):
        if not fix_invalid:
            raise InvalidConfig(
                "cute_pdl_release='loader_tail' requires eligible "
                "cute_pdl_capture_overlap=True"
            )
        if config.get("cute_pdl") is True:
            config["cute_pdl_release"] = CUTE_PDL_RELEASE_DEFAULT
        else:
            config.pop("cute_pdl_release", None)
    if not eligible:
        # Unsupported families keep their prior config/search identity; an
        # explicit unused default must not leak into strict downstream plans.
        config.pop(key, None)
        return
    if key in config or value:
        config[key] = value


def boundary_prefetch_policy_reason(
    config_spec: ConfigSpec, config: Mapping[str, object]
) -> str | None:
    """Why ``config``, its schedule admitted and its dependent-launch policy
    resolved, still cannot run the boundary prefetch it names.

    Both forms assume the grid of a kernel whose only root is the proved
    paired schedule. On a grid of fewer units than SMs the CTAs that
    prefetch are those that start on the SMs the previous launch left idle,
    while the others wait for its SMs: only a launch with the capture
    contract overlaps its predecessor at all, and only a predecessor that
    releases from its loader's tail is still running when they start.
    """
    facts = config_spec.cute_mma_dag_facts
    if (
        facts is None
        or facts.attention is None
        or not config_spec.cute_pdl_capture_overlap_available
    ):
        return (
            f"{MMA_DAG_BOUNDARY_PREFETCH_KEY} needs a kernel whose only root "
            "runs the paired attention schedule"
        )
    if facts.attention.boundary_prefetch_form == BOUNDARY_PREFETCH_SIBLING and not (
        carries_capture_overlap(capture_policy_available(config_spec), config)
        and config.get("cute_pdl_release") == "loader_tail"
    ):
        return (
            f"{MMA_DAG_BOUNDARY_PREFETCH_KEY} on a grid of fewer units than SMs "
            "serves the units that wait for the previous launch's SMs: it needs "
            "cute_pdl=True, cute_pdl_capture_overlap=True and "
            "cute_pdl_release='loader_tail'"
        )
    return None


def _normalize_boundary_prefetch_policy(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """Repair a boundary prefetch that the kernel or the config's resolved
    dependent-launch policy cannot run to none, the missing key
    (``boundary_prefetch_policy_reason``). The schedule's own rules ran
    before the policy was resolved (``mma_dag_surface._normalize_partition``)."""
    pages = config.get(MMA_DAG_BOUNDARY_PREFETCH_KEY, 0)
    if type(pages) is int and pages == 0:
        return
    reason = boundary_prefetch_policy_reason(config_spec, config)
    if reason is None:
        return
    if not fix_invalid:
        raise InvalidConfig(reason)
    config.pop(MMA_DAG_BOUNDARY_PREFETCH_KEY)
    # And the depth it would have had in a cold launch.
    config.pop(MMA_DAG_BOUNDARY_PREFETCH_COLD_KEY, None)


def reconcile_overridden_boundary_prefetch(
    config_spec: ConfigSpec,
    config: dict[str, object],
    overrides: Mapping[str, object],
) -> None:
    """Keep a paired candidate legal where ``overrides``, already layered
    over it, name a boundary prefetch or take away what the candidate's own
    prefetch needs.

    The role needs the paired schedule's one-unit CTAs without the
    value-metadata transport and, on a grid of fewer units than SMs, the
    guarded capture policy with the release from the loader's tail
    (``paged_attention_boundary_prefetch_reason``,
    ``boundary_prefetch_policy_reason``). A search steps onto a prefetch
    together with those
    (``CuteConfigGenerationExtension._prefetch_neighbor_updates``); a fixed
    override is no step, and the seeds that prefetch spell them out:

    - An override that names pages is layered over complete candidates.
      Every candidate on the paired schedule takes what the step takes,
      wherever no override says otherwise, as under an overridden partition
      (``take_overridden_partition_transport``).
    - An override that contradicts one of those options (another schedule,
      the value-metadata transport, a partition, either opt-out of the
      capture policy, another release, spread padding) would leave a
      candidate's own pages behind for strict normalization to reject. The
      candidate becomes the one it is without them.

    An overridden option is never changed, and a candidate whose own options
    cannot run its prefetch without any override is left for validation to
    reject (``_reconcile_overridden_paired_knob``). This runs ahead of
    ``_decline_overridden_capture_policy``, which removes what is left of a
    contradicted policy. A config the kernel selects without a search loses
    its pages with a declined policy the same way
    (``_decline_boundary_prefetch_without_search``)."""
    facts = config_spec.cute_mma_dag_facts
    if facts is None or facts.attention is None:
        return
    needs = boundary_prefetch_needs(facts.attention.boundary_prefetch_form)
    _reconcile_overridden_paired_knob(
        config, overrides, MMA_DAG_BOUNDARY_PREFETCH_KEY, 0, needs
    )
    # The depth of a cold launch is the sibling prefetch's: it needs what
    # the pages need and the pages themselves. A candidate that names a
    # depth keeps the pages it has; one without pages takes the first of
    # the seeded counts under an override that names a depth, as a search's
    # step onto a depth does
    # (``CuteConfigGenerationExtension._prefetch_neighbor_updates``), and
    # loses its own depth under an override that takes the pages away.
    _reconcile_overridden_paired_knob(
        config,
        overrides,
        MMA_DAG_BOUNDARY_PREFETCH_COLD_KEY,
        0,
        boundary_prefetch_cold_needs(
            facts.attention.boundary_prefetch_form,
            config.get(MMA_DAG_BOUNDARY_PREFETCH_KEY, 0),
        ),
    )


def boundary_prefetch_ahead_policy_reason(config_spec: ConfigSpec) -> str | None:
    """Why the kernel cannot run the range-ahead prefetch a config names,
    its schedule admitted.

    The role assumes the grid of a kernel whose only root is the proved
    paired schedule, as the boundary prefetches of one unit per CTA do
    (``boundary_prefetch_policy_reason``). It needs no dependent-launch
    policy: every CTA of a persistent launch starts with the launch.
    """
    facts = config_spec.cute_mma_dag_facts
    if (
        facts is None
        or facts.attention is None
        or not config_spec.cute_pdl_capture_overlap_available
    ):
        return (
            f"{MMA_DAG_BOUNDARY_PREFETCH_AHEAD_KEY} needs a kernel whose only "
            "root runs the paired attention schedule"
        )
    return None


def _normalize_boundary_prefetch_ahead_policy(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """Repair a range-ahead distance that the kernel cannot run to none,
    the missing key (``boundary_prefetch_ahead_policy_reason``). The
    schedule's own rules ran before
    (``mma_dag_surface._normalize_partition``)."""
    distance = config.get(MMA_DAG_BOUNDARY_PREFETCH_AHEAD_KEY, 0)
    if type(distance) is int and distance == 0:
        return
    reason = boundary_prefetch_ahead_policy_reason(config_spec)
    if reason is None:
        return
    if not fix_invalid:
        raise InvalidConfig(reason)
    config.pop(MMA_DAG_BOUNDARY_PREFETCH_AHEAD_KEY)


def reconcile_overridden_boundary_prefetch_ahead(
    config_spec: ConfigSpec,
    config: dict[str, object],
    overrides: Mapping[str, object],
) -> None:
    """Keep a paired candidate legal where ``overrides``, already layered
    over it, name a distance of the range-ahead prefetch or take away what
    the candidate's own distance needs
    (``_reconcile_overridden_paired_knob``).

    The role is the balanced partition's, with that partition's transport
    (``mma_dag_surface.boundary_prefetch_ahead_needs``). A search steps
    onto a distance together with those
    (``CuteConfigGenerationExtension._prefetch_ahead_neighbor_updates``).
    Under an override that names a distance every paired candidate takes
    them, and under one that contradicts them (another partition, the
    value-metadata transport, no query TMA, another schedule) a candidate
    loses its own distance and stays in the search. What such a move
    leaves without its partition, pages of one unit per CTA among it,
    ``drop_displaced_stream_knobs`` takes behind this."""
    facts = config_spec.cute_mma_dag_facts
    if facts is None or facts.attention is None:
        return
    _reconcile_overridden_paired_knob(
        config,
        overrides,
        MMA_DAG_BOUNDARY_PREFETCH_AHEAD_KEY,
        0,
        boundary_prefetch_ahead_needs(),
    )


def release_lead_policy_reason(config: Mapping[str, object]) -> str | None:
    """Why ``config``, its schedule admitted and its dependent-launch policy
    resolved, still cannot release with the lead it names.

    The lead is that of the paired loader's tail release, which a config
    has only with the guarded capture policy: a normalized config names
    ``cute_pdl_release="loader_tail"`` exactly where that policy holds
    (``_normalize_cute_pdl_capture_overlap``). Every other placement
    releases at a point of its own, and a lead named beside it would be a
    second spelling of the same kernel.

    Past one wave, or on a grid the host sizes at runtime, a ``loader_tail``
    config renders the automatic release (``passes.pdl.
    loader_tail_release_applies``): the lead is kept there and renders
    nothing, as the release it belongs to keeps its name.
    """
    if config.get("cute_pdl_release") != "loader_tail":
        return (
            f"{MMA_DAG_RELEASE_LEAD_KEY} is the lead of the paired loader's tail "
            "release: it needs cute_pdl=True, cute_pdl_capture_overlap=True and "
            "cute_pdl_release='loader_tail'"
        )
    return None


def _normalize_release_lead_policy(
    config: dict[str, object], *, fix_invalid: bool
) -> None:
    """Repair a lead of the tail release that the config's resolved
    dependent-launch policy does not have to the release's own, the missing
    key (``release_lead_policy_reason``). The schedule's own rule ran before
    the policy was resolved (``mma_dag_surface._normalize_partition``)."""
    lead = config.get(MMA_DAG_RELEASE_LEAD_KEY, MMA_DAG_RELEASE_LEAD_DEFAULT)
    if type(lead) is int and lead == MMA_DAG_RELEASE_LEAD_DEFAULT:
        return
    reason = release_lead_policy_reason(config)
    if reason is None:
        return
    if not fix_invalid:
        raise InvalidConfig(reason)
    config.pop(MMA_DAG_RELEASE_LEAD_KEY)


def _reconcile_overridden_paired_knob(
    config: dict[str, object],
    overrides: Mapping[str, object],
    key: str,
    default: object,
    needed: Mapping[str, object],
) -> None:
    """Keep a paired candidate legal where ``overrides``, already layered
    over it, name the paired schedule's knob ``key`` or take away what the
    candidate's own value of it needs.

    ``needed`` are the options a value other than ``default`` needs of a
    config on the paired schedule, each with its value. A search steps onto
    such a value together with them; a fixed override is no step:

    - An override that names the knob is layered over complete candidates.
      Every candidate on the paired schedule takes what the step takes,
      wherever no override says otherwise. A candidate that does not name
      one of those options has the option's default
      (``mma_dag_surface.PAIRED_NEED_DEFAULTS``), which is not always the
      value the knob needs: a depth of the cold prefetch needs pages.
    - An override that contradicts one of those options, or selects another
      schedule, would leave a candidate's own value behind for strict
      normalization to reject. The candidate becomes the one it is without
      it.

    An overridden option is never changed, and a candidate whose own options
    cannot hold its value without any override is left for validation to
    reject."""
    own = config.get(key, default)
    if type(own) is type(default) and own == default:
        return
    if any(
        config.get(name) != value for name, value in PAIRED_CAPTURE_SCHEDULE.items()
    ):
        # Another body: its rule pins the knob, unless the override names it.
        if key not in overrides and any(
            name in overrides for name in PAIRED_CAPTURE_SCHEDULE
        ):
            config.pop(key)
        return
    if key not in overrides:
        if any(
            name in overrides and overrides[name] != value
            for name, value in needed.items()
        ):
            config.pop(key)
        return
    # The capture policy is three options that hold only together, so a
    # candidate gets each of them by name; any other option only where the
    # candidate's value, or the option's default for one it does not name,
    # differs.
    config.update(
        {
            name: value
            for name, value in needed.items()
            if name not in overrides
            and (
                name in CUTE_PDL_CAPTURE_DEFAULT
                or config.get(name, PAIRED_NEED_DEFAULTS[name]) != value
            )
        }
    )


def reconcile_overridden_release_lead(
    config_spec: ConfigSpec,
    config: dict[str, object],
    overrides: Mapping[str, object],
) -> None:
    """Keep a paired candidate legal where ``overrides``, already layered
    over it, name a lead of the tail release or take away the release the
    candidate's own lead belongs to (``_reconcile_overridden_paired_knob``).

    A lead needs the guarded capture policy with the release from the
    loader's tail (``release_lead_policy_reason``). A search steps onto a
    lead together with that policy
    (``CuteConfigGenerationExtension._release_lead_neighbor_updates``).
    Under an override that names a lead every paired candidate takes the
    policy, and under one that contradicts the policy (either opt-out of it,
    another release, spread padding, another schedule) a candidate loses its
    own lead and stays in the search.

    This runs ahead of ``_decline_overridden_capture_policy``, which removes
    what is left of a contradicted policy. A config the kernel selects
    without a search loses its lead with a declined policy the same way
    (``_decline_release_lead_without_search``)."""
    if not capture_policy_available(config_spec):
        return
    _reconcile_overridden_paired_knob(
        config,
        overrides,
        MMA_DAG_RELEASE_LEAD_KEY,
        MMA_DAG_RELEASE_LEAD_DEFAULT,
        CAPTURE_POLICY,
    )


def reconcile_overridden_value_ring(
    config_spec: ConfigSpec,
    config: dict[str, object],
    overrides: Mapping[str, object],
) -> None:
    """Keep a paired candidate legal where ``overrides``, already layered
    over it, name a depth of the raw V ring or take away what the
    candidate's own depth needs (``_reconcile_overridden_paired_knob``).

    A depth beyond the default's needs the paired schedule without the
    value-metadata transport and a partition whose CTA holds it in the
    device's shared memory (``mma_dag_surface.value_ring_needs``). A search
    steps onto a depth together with those
    (``CuteConfigGenerationExtension._value_ring_neighbor_updates``). Under
    an override that names a depth every paired candidate takes them, and
    under one that contradicts them (the value-metadata transport, a
    partition that cannot hold the depth, another schedule) a candidate
    loses its own depth and stays in the search."""
    facts = config_spec.cute_mma_dag_facts
    if facts is None or facts.attention is None:
        return
    _reconcile_overridden_paired_knob(
        config,
        overrides,
        MMA_DAG_VALUE_RING_KEY,
        PAIRED_DEFAULT_VALUE_RING,
        value_ring_needs(
            facts.attention,
            config.get(MMA_DAG_VALUE_RING_KEY),
            config.get(MMA_DAG_PARTITION_KEY, MMA_DAG_PARTITION_ITEM),
        ),
    )


def reconcile_overridden_value_ring_tiles(
    config_spec: ConfigSpec,
    config: dict[str, object],
    overrides: Mapping[str, object],
) -> None:
    """Keep a paired candidate legal where ``overrides``, already layered
    over it, name a raw V ring counted in tiles or take away what the
    candidate's own count needs (``_reconcile_overridden_paired_knob``).

    Such a ring needs the paired schedule without the value-metadata
    transport, the default depth in pages and a persistent partition whose
    CTA holds it (``mma_dag_surface.value_ring_tiles_needs``). A search
    steps onto a count together with those
    (``CuteConfigGenerationExtension._value_ring_tiles_neighbor_updates``).
    Under an override that names a count every paired candidate takes
    them, and under one that contradicts them (one unit per CTA, a depth
    in pages, the value-metadata transport, another schedule) a candidate
    loses its own count and stays in the search. What the move onto a
    persistent partition leaves without its partition (pages of one unit
    per CTA, a page order that partition does not run),
    ``drop_displaced_stream_knobs`` takes behind this."""
    facts = config_spec.cute_mma_dag_facts
    if facts is None or facts.attention is None:
        return
    _reconcile_overridden_paired_knob(
        config,
        overrides,
        MMA_DAG_VALUE_RING_TILES_KEY,
        0,
        value_ring_tiles_needs(
            facts.attention,
            config.get(MMA_DAG_VALUE_RING_TILES_KEY),
            config.get(MMA_DAG_PARTITION_KEY, MMA_DAG_PARTITION_ITEM),
        ),
    )


def reconcile_overridden_partition_look(
    config_spec: ConfigSpec,
    config: dict[str, object],
    overrides: Mapping[str, object],
) -> None:
    """Keep a paired candidate legal where ``overrides``, already layered
    over it, name the spare warp's look for a unit's lowest part or take
    away what the candidate's own needs
    (``_reconcile_overridden_paired_knob``).

    That look needs the paired schedule on the balanced partition with its
    transport (``mma_dag_surface.partition_look_needs``). A search steps
    onto it together with those
    (``CuteConfigGenerationExtension._partition_look_neighbor_updates``).
    Under an override that names it every paired candidate takes them, and
    under one that contradicts them (another partition, the value-metadata
    transport, another schedule) a candidate loses its own look and stays
    in the search. A candidate keeps its other options through the move:
    what the balanced partition does not hold of them is dropped behind
    this (``drop_displaced_stream_knobs``). So is a candidate's own look
    where an overridden raw V ring leaves its stage no room; under an
    override that names the look such a candidate is left for validation
    to reject."""
    facts = config_spec.cute_mma_dag_facts
    if facts is None or facts.attention is None:
        return
    _reconcile_overridden_paired_knob(
        config,
        overrides,
        MMA_DAG_PARTITION_LOOK_KEY,
        MMA_DAG_PARTITION_LOOK_GROUP,
        partition_look_needs(),
    )


def drop_displaced_stream_knobs(
    config_spec: ConfigSpec,
    config: dict[str, object],
    overrides: Mapping[str, object],
) -> None:
    """Drop a paired candidate's own page order, ring depth, boundary
    prefetch, cold depth, range-ahead distance, ring counted in tiles or
    spare warp's look where what the reconciliations ahead of this gave
    the candidate no longer runs or holds it.

    Each of those takes, for an override that names a knob, what the knob
    needs of the candidate, and that can be another partition than the one
    a second knob of the same candidate stands on: a fixed page count moves
    a balanced seed to one unit per CTA, where its ring counted in tiles,
    its range-ahead distance and its spare warp's look name nothing; a
    fixed tile count or distance moves a seed that prefetches pages onto
    the balanced partition, which also does not run every page order (the
    bucketed one, and the reversed walk on a grid of one wave) and whose
    CTA may not hold a deeper ring in pages; a fixed depth of the raw V
    ring can leave the stage of a spare warp's look no room. The candidate
    becomes the one it is without the displaced knob, as it does under an
    override that contradicts the knob directly
    (``_reconcile_overridden_paired_knob``), and as a search's step onto
    the overridden knob leaves it: the step takes the partition and
    normalization repairs what the partition does not run. An overridden
    option is never changed, and without overrides nothing is: a candidate
    is legal as the planner seeded it."""
    facts = config_spec.cute_mma_dag_facts
    if not overrides or facts is None or facts.attention is None:
        return
    attention = facts.attention
    pass_warps = config.get(MMA_DAG_PASS_WARPS_KEY)
    skip = config.get(MMA_DAG_VALUE_METADATA_SKIP_KEY, False)
    partition = config.get(MMA_DAG_PARTITION_KEY, MMA_DAG_PARTITION_ITEM)
    order = config.get(MMA_DAG_PAGE_ORDER_KEY, MMA_DAG_PAGE_ORDER_SOURCE)
    if (
        MMA_DAG_PAGE_ORDER_KEY not in overrides
        and order != MMA_DAG_PAGE_ORDER_SOURCE
        and order
        not in paged_attention_page_order_choices(
            attention, pass_warps, skip, partition
        )
    ):
        # With it goes its lead of the clipped page, which names nothing
        # beside the source's order (``_normalize_partition``).
        config.pop(MMA_DAG_PAGE_ORDER_KEY)
    ring = config.get(MMA_DAG_VALUE_RING_KEY, PAIRED_DEFAULT_VALUE_RING)
    if (
        MMA_DAG_VALUE_RING_KEY not in overrides
        and ring != PAIRED_DEFAULT_VALUE_RING
        and ring
        not in paged_attention_value_ring_choices(
            attention, pass_warps, skip, partition
        )
    ):
        config.pop(MMA_DAG_VALUE_RING_KEY)
        ring = PAIRED_DEFAULT_VALUE_RING
    pages = config.get(MMA_DAG_BOUNDARY_PREFETCH_KEY, 0)
    if (
        MMA_DAG_BOUNDARY_PREFETCH_KEY not in overrides
        and pages != 0
        and pages
        not in paged_attention_boundary_prefetch_choices(
            attention, pass_warps, skip, partition
        )
    ):
        config.pop(MMA_DAG_BOUNDARY_PREFETCH_KEY)
        pages = 0
    cold = config.get(MMA_DAG_BOUNDARY_PREFETCH_COLD_KEY, 0)
    if (
        MMA_DAG_BOUNDARY_PREFETCH_COLD_KEY not in overrides
        and cold != 0
        and cold
        not in paged_attention_boundary_prefetch_cold_choices(
            attention, pass_warps, skip, partition, pages
        )
    ):
        config.pop(MMA_DAG_BOUNDARY_PREFETCH_COLD_KEY)
    distance = config.get(MMA_DAG_BOUNDARY_PREFETCH_AHEAD_KEY, 0)
    if (
        MMA_DAG_BOUNDARY_PREFETCH_AHEAD_KEY not in overrides
        and distance != 0
        and distance
        not in paged_attention_boundary_prefetch_ahead_choices(
            attention, pass_warps, skip, partition
        )
    ):
        config.pop(MMA_DAG_BOUNDARY_PREFETCH_AHEAD_KEY)
    tiles = config.get(MMA_DAG_VALUE_RING_TILES_KEY, 0)
    if (
        MMA_DAG_VALUE_RING_TILES_KEY not in overrides
        and tiles != 0
        and tiles
        not in paged_attention_value_ring_tiles_choices(
            attention, pass_warps, skip, partition, ring
        )
    ):
        config.pop(MMA_DAG_VALUE_RING_TILES_KEY)
    look = config.get(MMA_DAG_PARTITION_LOOK_KEY, MMA_DAG_PARTITION_LOOK_GROUP)
    if (
        MMA_DAG_PARTITION_LOOK_KEY not in overrides
        and look != MMA_DAG_PARTITION_LOOK_GROUP
        and look
        not in paged_attention_partition_look_choices(
            attention,
            pass_warps,
            skip,
            partition,
            config.get(MMA_DAG_VALUE_RING_KEY, PAIRED_DEFAULT_VALUE_RING),
            config.get(MMA_DAG_VALUE_RING_TILES_KEY, 0),
        )
    ):
        # Another partition, or a raw V ring that leaves the look's stage
        # no room in the device's shared memory.
        config.pop(MMA_DAG_PARTITION_LOOK_KEY)


def reconcile_overridden_page_order(
    config_spec: ConfigSpec,
    config: dict[str, object],
    overrides: Mapping[str, object],
) -> None:
    """Keep a paired candidate legal where ``overrides``, already layered
    over it, name a page order or take away what the candidate's own order
    needs (``_reconcile_overridden_paired_knob``).

    The bucketed order and the reversed walk need the paired schedule
    without the value-metadata transport, and one unit per CTA unless the
    bind runs the order on every partition, as it runs the reversed walk
    on a grid of more units than SMs
    (``mma_dag_surface.page_order_needs``). A search steps onto either
    together with those
    (``CuteConfigGenerationExtension._page_order_neighbor_updates``). Under
    an override that names such an order every paired candidate takes
    them, and under one that contradicts them (the value-metadata
    transport, a partition that does not run the order, another schedule)
    a candidate loses its own order and stays in the search.

    A lead of the clipped page needs nothing of its own here: it is the
    reversed walk's, and beside any other order normalization drops it
    (``paged_attention_clipped_page_lead_applies``). So a candidate that
    loses its reversed order loses its lead with it, and an override that
    names a lead and no order applies to the candidates in reversed order
    and names nothing for the others."""
    facts = config_spec.cute_mma_dag_facts
    _reconcile_overridden_paired_knob(
        config,
        overrides,
        MMA_DAG_PAGE_ORDER_KEY,
        MMA_DAG_PAGE_ORDER_SOURCE,
        page_order_needs(
            None if facts is None else facts.attention,
            config.get(MMA_DAG_PAGE_ORDER_KEY),
        ),
    )


def _decline_overridden_capture_policy(
    available: bool, config: dict[str, object], overrides: Mapping[str, object]
) -> None:
    """Decline the guarded capture policy of a candidate where ``overrides``,
    already layered over it, contradict that policy, on a kernel whose
    ``capture_policy_available`` is ``available``
    (``mma_dag_surface.paired_capture_schedule``).

    Every paired compiler seed spells out the proved paired kernel's guarded
    default (``CUTE_PDL_CAPTURE_DEFAULT``), and a user seed or stored config
    may carry capture overlap too. Capture overlap and the tail release are
    legal only together, under ``cute_pdl``, without spread padding, with a
    release a capture launch can use and on the paired schedule. An override
    that takes one of those away (``cute_pdl=False`` or
    ``cute_pdl_capture_overlap=False``, the documented opt-outs; spread
    padding; an ``exit`` release; another schedule) would leave the rest
    of the policy behind for strict normalization to reject, and seed
    transfer would drop every paired seed from the search.

    Such an override declines the policy the way a config that names the
    option does: unless overridden themselves, the candidate's ``cute_pdl``
    goes off and its capture overlap, release and spread padding are
    dropped, so normalization resolves them from the overrides alone. A
    compiler seed thereby becomes the same seed without the policy.

    So does a user seed or stored config that names ``cute_pdl=True`` with
    the overlap and the tail release. Flattened, it is the default policy
    spelled out: option for option what a compiler seed holds here, and
    what a config that names none of the options holds, so this hook cannot
    tell a ``cute_pdl`` its author asked for from the default's, and it
    keeps no ordinary dependent launch for such a seed. A candidate with
    the overlap on another release (``entry``, ``last_wave``, automatic) is
    not that default: under ``cute_pdl_capture_overlap=False`` it keeps its
    ``cute_pdl`` and its release, which hold without the overlap.
    Overriding ``cute_pdl=True`` beside the opt-out keeps ordinary
    dependent launch for every candidate.

    The hook acts on a candidate that still shows the policy under the
    overrides: the overlap on, or the tail release, which is legal with the
    overlap alone. A candidate that shows neither has nothing left for
    normalization to reject and keeps the ``cute_pdl`` it has. Overrides
    that name the release beside ``cute_pdl_capture_overlap=False`` (an
    ``auto``, ``entry`` or ``last_wave`` release) therefore keep ordinary
    dependent launch on that release, in a compiler seed too. Nothing of
    the seed's default is left to see there, so the seed reads like any
    candidate that names ``cute_pdl=True``, a random draw or a mutation
    among them. Reading the overridden release as the tail release at this
    point would turn ``cute_pdl`` off in each of them and take ordinary
    dependent launch out of the search.

    Nothing else changes. Overrides the policy can keep (``cute_pdl=True``,
    an ``entry``, ``last_wave`` or automatic release) leave it in place, and
    an overridden option is never dropped. A candidate that never held the policy
    together is left for validation to reject where the options at fault
    are its own: capture overlap forced by an override over a candidate
    without ``cute_pdl``, an explicit config inconsistent in options the
    overrides do not name. Whether a candidate that still shows the policy
    carried it is decided on its own options. Where an override names the
    option at fault, the candidate's own value is gone by the time this
    hook runs, and the option is read as the value the policy needs: a
    config that names ``cute_pdl=False`` beside capture overlap, an error
    on its own, is declined under the override ``cute_pdl=False`` like a
    seed that carried the policy.

    The rule reads that one fact of a binding and nothing else, so it can
    be asked what overrides do to a policy on a kernel with the proof
    (``_capture_policy_left``)."""
    key = CUTE_PDL_CAPTURE_OVERLAP_KEY
    if config.get(key) is not True and config.get("cute_pdl_release") != "loader_tail":
        # Nothing of the policy shows: neither the overlap nor the release
        # that needs it.
        return
    if carries_capture_overlap(available, config):
        return
    # The candidate as it was where an override now sits: it carried the
    # policy only if its own options satisfy what the policy needs.
    carried = {
        **config,
        **{
            name: value
            for name, value in CAPTURE_POLICY_REQUIREMENTS.items()
            if name in overrides
        },
    }
    if not carries_capture_overlap(available, carried):
        return
    if "cute_pdl" not in overrides:
        # Named and off, as in every flat config that never had the policy.
        config["cute_pdl"] = False
    for name in (key, "cute_pdl_release", CUTE_PDL_SPREAD_KEY):
        if name not in overrides:
            config.pop(name, None)


def _keep_overridden_capture_policy(
    config_spec: ConfigSpec,
    config: dict[str, object],
    overrides: Mapping[str, object],
) -> None:
    """Give a candidate that ``overrides``, already layered over it, put on
    the proved paired schedule the dependent-launch policy its search keeps
    (``kept_capture_policy``).

    A search that does not sample the policy keeps it in every flat config
    of the paired schedule (``CuteConfigGenerationExtension.
    repair_flat_config``). That repair reads the row's own schedule, and a
    row is repaired and decoded before the overrides are layered over it.
    Under an override that selects the schedule, a row can therefore become
    a paired candidate after the repair: its own schedule slot holds another
    value (any random draw, and every row mutated from one, since a
    mutation leaves an overridden slot as drawn), or decoding moved a row
    the attention schedule rejects to another schedule and fixed its knobs
    before the override put it back. Either way the decoded config has no
    capture policy left, so the kept options are written here. A proposal
    from outside the flat fields that the override puts on the schedule
    gets them here as well: its search layers the overrides over it as
    over a candidate (``ConfigGeneration.layer_overrides``).

    Nothing is written where no override names the schedule: the candidate
    is then on the schedule its row decoded to, which the flat repair
    covered, and a proposal on the schedule its reply names, which
    ``_hold_proposed_capture_policy`` covered."""
    if not any(key in overrides for key in PAIRED_CAPTURE_SCHEDULE):
        return
    kept = kept_capture_policy(config_spec, overrides)
    if kept is not None and paired_capture_schedule(
        capture_policy_available(config_spec), config
    ):
        config.update(kept)


def _stated_cute_pdl_policy(config: Mapping[str, object]) -> tuple[object, ...]:
    """The dependent-launch policy a normalized ``config`` states, option by
    option (``_CUTE_PDL_POLICY_KEYS``). An option it does not name is one
    normalization left out: off, or the automatic release."""
    return tuple(
        config.get(
            key, CUTE_PDL_RELEASE_DEFAULT if key == "cute_pdl_release" else False
        )
        for key in _CUTE_PDL_POLICY_KEYS
    )


def _hold_proposed_capture_policy(
    config_spec: ConfigSpec,
    config: dict[str, object],
    overrides: Mapping[str, object],
) -> tuple[str, ...]:
    """Give ``config``, a normalized proposal that reaches a search under
    ``overrides`` from outside its flat fields
    (``ConfigSpec.search_proposal``), the capture policy that search keeps,
    in place, and name the options this changed.

    A candidate comes by its policy in two steps. It is decoded from a flat
    config, in which a search that does not sample the policy keeps it on
    the paired schedule (``CuteConfigGenerationExtension.
    repair_flat_config``), and the overrides are layered over it, where one
    that contradicts the policy declines it
    (``_decline_overridden_capture_policy``). A proposal is decoded from no
    flat config. The reply of an LLM-guided search is merged over the
    reference config, which names ``cute_pdl=False``, and normalization
    keeps what a config names: on the paired schedule the proposal has the
    policy off unless the reply spells one out, and then it has that one.

    The first step is applied here, to a proposal on the proved paired
    schedule. Where the search keeps a policy (``kept_capture_policy``,
    which reads the overrides for that), the proposal gets the kept
    options, as a seed or a cached config that names another policy does:
    eager timing cannot rank what it states against them. The second step
    is the search's, which layers its overrides over each proposal it
    admitted as over every candidate (``ConfigGeneration.layer_overrides``):
    that runs the decline, and gives a proposal the overrides put on the
    paired schedule the kept policy (``_keep_overridden_capture_policy``).
    So nothing changes here where the search keeps no policy (it samples
    the policy over input banks, or its overrides decline the policy or
    select another schedule) or the proposal is on another schedule."""
    available = capture_policy_available(config_spec)
    if not paired_capture_schedule(available, config):
        return ()
    kept = kept_capture_policy(config_spec, overrides)
    if kept is None:
        return ()
    before = _stated_cute_pdl_policy(config)
    config.update(kept)
    return tuple(
        key
        for key, was, now in zip(
            _CUTE_PDL_POLICY_KEYS,
            before,
            _stated_cute_pdl_policy(config),
            strict=True,
        )
        if was != now
    )


# Options that a config may name and that no search proposes: no flat field
# carries them, no compiler seed names them, and the configs a search decodes
# leave them out.  ``cute_scalar_store_policy`` (``scalar_store_policy``),
# ``cute_narrow_load_hints``, whose hinted 2-byte load measured slower than
# the plain one, ``cute_row_lookahead_stages`` (``row_lookahead``), which
# refuses every kernel without a row loop of its form and is pinned where
# one has it, ``cute_pdl_defer_wait`` (``pdl_defer_wait``), whose
# effect, running ahead of a predecessor that writes none of the kernel's
# operands, a kernel's isolated timing cannot see, and ``cute_pdl_detach``,
# which rides on it and acts on a captured launch among the launches ahead
# of it, where that timing sees it as little; ``Config`` says that the
# autotuner searches none of them.
UNSEARCHED_PROPOSAL_KEYS: tuple[str, ...] = (
    SCALAR_STORE_POLICY_KEY,
    "cute_narrow_load_hints",
    ROW_LOOKAHEAD_KEY,
    CUTE_PDL_DEFER_WAIT_KEY,
    CUTE_PDL_DETACH_KEY,
)


def _hold_unsearched_options(
    config: dict[str, object], overrides: Mapping[str, object]
) -> tuple[str, ...]:
    """Take out of ``config``, a proposal that reaches a search from outside
    its flat fields (``ConfigSpec.search_proposal``: the configs of an LLM's
    reply, which may name whatever normalization accepts), the options of
    ``UNSEARCHED_PROPOSAL_KEYS`` that ``overrides``, the search's
    ``autotune_config_overrides``, do not name, and name them.

    A candidate the search decodes holds none of them, so a proposal is held
    to the same: what is left is the config without the option, as the
    search would have drawn it.  An option the overrides name stays as the
    reply has it: the search layers the overrides over the proposal after
    this hook (``ConfigGeneration.layer_overrides``), as over every
    candidate."""
    returned = tuple(
        key
        for key in UNSEARCHED_PROPOSAL_KEYS
        if key in config and key not in overrides
    )
    for key in returned:
        del config[key]
    return returned


def _hold_proposed_launch_release(
    config_spec: ConfigSpec,
    config: dict[str, object],
    overrides: Mapping[str, object],
) -> tuple[str, ...]:
    """Give ``config``, a normalized proposal that reaches a search under
    ``overrides`` from outside its flat fields
    (``ConfigSpec.search_proposal``), the release placement that search
    keeps, in place, and name the option if this changed it.

    A candidate decoded from a flat config reads ``launch`` as ``auto`` in
    a search that cannot rank it (``launch_release_measured``,
    ``CuteConfigGenerationExtension.repair_flat_config``).  A proposal, the
    configs of an LLM's reply, is decoded from no flat config, so the same
    step is applied here.  An override of ``cute_pdl_release`` is left to
    the search, which layers it over the proposal afterwards, as over every
    candidate."""
    if (
        config.get("cute_pdl_release") != "launch"
        or "cute_pdl_release" in overrides
        or launch_release_measured(config_spec)
    ):
        return ()
    config["cute_pdl_release"] = CUTE_PDL_RELEASE_DEFAULT
    return ("cute_pdl_release",)


def _capture_policy_overrides(overrides: Mapping[str, object]) -> dict[str, object]:
    """The entries of ``overrides`` that decide whether the guarded capture
    policy of a config no search produced is declined: the policy's own
    options as named. ``_decline_capture_policy_without_search`` reads the
    overrides through these alone.

    An override of the schedule is not among them. It moves the candidates
    of a search, and a candidate it takes off the paired schedule has no
    policy left to keep (``_decline_overridden_capture_policy``). A config
    no search produced keeps the schedule it selects, on which its policy
    holds, and a schedule override does not say that the application edits
    its captured graphs. Declining there would compile a paired config
    without the overlap: not the config its search selected, and not what
    an override to another schedule does to a search either, whose
    candidates all leave the paired schedule."""
    return {
        name: overrides[name] for name in _CUTE_PDL_POLICY_KEYS if name in overrides
    }


def _held_capture_overrides(overrides: Mapping[str, object]) -> dict[str, object]:
    """``_capture_policy_overrides`` as the identity of what a kernel
    generates from a config no search produced: the policy's own options as
    named; nothing where the overrides decline the policy of no config.

    Those are the overrides the decline never acts on: the ones the policy
    keeps (``cute_pdl=True``, a release a capture launch can use, the
    default restated) and the ones that leave the overlap in every config
    (``cute_pdl`` without a value). A kernel under them generates what a
    kernel without overrides generates, and shares its export. Which
    overrides those are is asked of the decline's own rule
    (``_capture_policy_left``), for every policy a config can carry
    (``carried_capture_policies``) on a kernel that has the proof (the rule
    takes that fact as a value, not a binding): where it leaves each of
    them the overlap, no config of any binding is declined.

    The entries are read off the overrides and nothing else. The capture
    proof belongs to a binding (two heads per request have it, one head has
    not), while the entries identify what a kernel generates across its
    bindings: an AOT standalone export keeps the variants of every shape
    the kernel was called with in the entry of what the kernel holds, so an
    answer that followed the proof would split them over two entries, which
    no file holds together. The price is paid by kernels that never have
    the proof, a plain matmul among them: an override that declines the
    policy is held for them as well, though they have no policy to decline,
    and a kernel under such an override and one without it export from two
    entries. Only the binding's proof tells the two kinds of kernel apart."""
    named = _capture_policy_overrides(overrides)
    if all(
        _capture_policy_left(True, policy, named) is None
        for policy in carried_capture_policies()
    ):
        return {}
    return named


def _capture_policy_left(
    available: bool,
    resolved: Mapping[str, object],
    named: Mapping[str, object],
) -> dict[str, object] | None:
    """The dependent-launch options that ``named``
    (``_capture_policy_overrides``) leave ``resolved``, a normalized config
    that launches with the overlap; ``None`` where they leave it the
    overlap. The rule of ``_decline_capture_policy_without_search``, which
    says why.

    ``available`` is ``capture_policy_available`` of the kernel the rule is
    asked for. The rule reads nothing else of a binding, so the identity of
    the held overrides asks it for a kernel with the proof without one
    (``_held_capture_overrides``)."""
    candidate = {**resolved, **named}
    _decline_overridden_capture_policy(available, candidate, named)
    # The policy the config states afterwards. An option without a value is
    # an absent one: ``Config`` drops it before normalization.
    stated = {
        name: candidate[name]
        for name in _CUTE_PDL_POLICY_KEYS
        if candidate.get(name) is not None
    }
    # What the kernel would compile: the config's own schedule under that
    # policy, or under the default again where no option of it is left.
    compiled = {
        name: value
        for name, value in resolved.items()
        if name not in _CUTE_PDL_POLICY_KEYS
    }
    compiled.update(stated)
    if _takes_capture_default(available, compiled) or carries_capture_overlap(
        available, compiled
    ):
        return None
    return stated


def _decline_capture_policy_without_search(
    config_spec: ConfigSpec,
    config: Mapping[str, object],
    overrides: Mapping[str, object],
) -> dict[str, object] | None:
    """``config`` with the guarded capture policy declined, where
    ``overrides`` decline that policy and no search under them produced
    ``config``; ``None`` where the config stands as it is.

    Overrides act on a search, and ``_decline_overridden_capture_policy``
    declines the policy for every candidate of one. The kernel also selects
    configs without a search: an autotune cache hit (the cache identity
    does not hold the overrides, so the hit may come from a search without
    them), AOT tuning data, the promoted default of a kernel that does not
    autotune. Capture overlap has a condition the compiler cannot check,
    that the application leaves its captured graphs as captured, and the
    overrides are how an application that edits them says so; a selected
    config that kept the overlap would read its inputs ahead of a
    predecessor on such a graph. So the overrides of the policy's own
    options that decline it for a search decline it here, by the same rule
    (``_capture_policy_overrides``): they are layered over the normalized
    config, the search's hook declines, and the config's four
    dependent-launch options become what that leaves the candidate. For
    the default policy that is the overridden options as overridden,
    ``cute_pdl`` off unless overridden and the others dropped;
    the overlap on an ``entry``, ``last_wave`` or automatic release keeps
    ``cute_pdl`` and that release under ``cute_pdl_capture_overlap=False``,
    which hold without the overlap, and so does any config under overrides
    that name such a release beside that opt-out: dependent launch on the
    release they name. An override set that is inconsistent in itself (a
    ``loader_tail`` release beside an opt-out) is left to validation,
    which rejects the config as it rejects that candidate.

    Nothing else is applied. A config without the overlap, overrides that
    name none of those options (an override of the schedule among them:
    the config keeps the schedule it selects, and its policy with it) and
    overrides the policy keeps (``cute_pdl=True``, an ``entry``,
    ``last_wave`` or automatic release, the default restated) return
    ``None``: like every other override they act on a search only, also
    for the options named here.

    The config the kernel would compile decides: it keeps its schedule and
    names an option only where it gives a value. Overrides that leave the
    overlap in that config declined nothing, and return ``None`` as well:
    an override of ``None`` for ``cute_pdl``, after which the config names
    no dependent-launch option and takes the default policy back."""
    available = capture_policy_available(config_spec)
    if not available:
        # A binding without the proof has no policy to decline, and never
        # normalizes for this.
        return None
    named = _capture_policy_overrides(overrides)
    if not named:
        return None
    resolved = config_spec.normalized_config(config).config
    if not carries_capture_overlap(available, resolved):
        return None
    stated = _capture_policy_left(available, resolved, named)
    if stated is None:
        return None
    declined = {
        name: value
        for name, value in config.items()
        if name not in _CUTE_PDL_POLICY_KEYS
    }
    declined.update(stated)
    return declined


def _decline_boundary_prefetch_without_search(
    config_spec: ConfigSpec, declined: dict[str, object] | None
) -> dict[str, object] | None:
    """``declined``, a config whose guarded capture policy overrides declined
    without a search (``_decline_capture_policy_without_search``), without
    the boundary prefetch that needed the policy; ``None`` stays ``None``.

    On a grid of fewer units than SMs the pages serve the units that wait
    for the previous launch's SMs, which takes the capture contract with the
    release from the loader's tail (``boundary_prefetch_policy_reason``). A
    selected config that names pages there, a cached search result, and
    lost that policy would be left for validation to reject. It becomes the
    config it is without them, as a search candidate under the same
    overrides does (``reconcile_overridden_boundary_prefetch``). Past one
    wave the role needs no dependent launch, and the pages stay."""
    facts = config_spec.cute_mma_dag_facts
    if (
        declined is not None
        and facts is not None
        and facts.attention is not None
        and facts.attention.boundary_prefetch_form == BOUNDARY_PREFETCH_SIBLING
    ):
        declined.pop(MMA_DAG_BOUNDARY_PREFETCH_KEY, None)
        declined.pop(MMA_DAG_BOUNDARY_PREFETCH_COLD_KEY, None)
    return declined


def _decline_release_lead_without_search(
    declined: dict[str, object] | None,
) -> dict[str, object] | None:
    """``declined``, a config whose guarded capture policy overrides declined
    without a search (``_decline_capture_policy_without_search``), without
    the lead of the tail release that policy had; ``None`` stays ``None``.

    The declined config no longer releases from its loader's tail, so a
    lead it names, in a cached search result, would be left for validation
    to reject (``release_lead_policy_reason``). It becomes the config it is
    without the lead, as a search candidate under the same overrides does
    (``reconcile_overridden_release_lead``)."""
    if declined is not None:
        declined.pop(MMA_DAG_RELEASE_LEAD_KEY, None)
    return declined


def _normalize_cute_tiles_per_block(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``cute_tiles_per_block`` packs that many one-element grid tiles per
    CTA as thread sub-groups: a flat pid type, no CTA cluster split, no L2
    grouping (its pid decode has no pack term), and a packable root-grid
    axis whose static tile count it divides.  Tiles of more elements along
    that axis are not packed.  Reads the flat block sizes and groupings, so it
    runs behind the normalization of the sequences."""
    from ..scalar_fragment_assertion import requires_assertion_owner

    pack = config.get("cute_tiles_per_block", 1)
    if type(pack) is not int or pack not in TILES_PER_BLOCK_CHOICES:
        if not fix_invalid:
            raise InvalidConfig(
                f"cute_tiles_per_block must be one of {TILES_PER_BLOCK_CHOICES}"
            )
        pack = 1
    packed = packed_grid_block(config_spec, config)
    if pack > 1 and packed is None:
        if not fix_invalid:
            raise InvalidConfig(
                "cute_tiles_per_block needs a flat pid type, no cluster split, "
                "no L2 grouping and a one-element grid axis whose tile count "
                "it divides"
            )
        pack = 1
    if packed is not None:
        # A packed tile stores one element along that axis.  A config from elsewhere
        # can name 4 for a block with the range (1, 1), as for an argument n of 1 in
        #     for tile in hl.tile(64, block_size=hl.register_block_size(n, n)):
        #         out[tile] = x[tile, :].sum(-1)
        # and only the first sum of each tile would be stored.  Such tiles run in
        # blocks of their own.
        sizes = cast("list[int]", config["block_sizes"])
        if config_spec.block_sizes.config_get(sizes, packed[0], 1) > 1:
            pack = 1
    if pack > 1 and requires_assertion_owner(config_spec):
        if not fix_invalid:
            raise InvalidConfig(
                f"torch._assert_async cannot use cute_tiles_per_block={pack}"
            )
        pack = 1
    if "cute_tiles_per_block" in config or pack != 1:
        config["cute_tiles_per_block"] = pack


# The ``load_eviction_policies`` values ``cute_wide_packet_hints`` carries
# onto 32-byte packets and ``cute_scalar_load_hints`` onto element loads:
# the L2 families but the read-only one, a packet form at every width.
_CUTE_L2_HELPER_POLICIES = frozenset(L2_POLICY_FORMS) - {"nc_l2_first"}
# The values an element load can carry: those, and the L1 priorities and the
# streaming operator, whose masked loads ``cute_scalar_load_hints`` predicates.
_CUTE_ELEMENT_HINT_POLICIES = _CUTE_L2_HELPER_POLICIES | {"first", "last", "streaming"}
# The load-form knobs the search sets on the configs it decodes
# (``open_load_hint_forms``), each with the policies that need its form.
_CUTE_SEARCHED_LOAD_HINT_FORMS: dict[str, frozenset[str]] = {
    "cute_wide_packet_hints": _CUTE_L2_HELPER_POLICIES,
    "cute_scalar_load_hints": _CUTE_ELEMENT_HINT_POLICIES,
}


def _normalize_cute_load_hint_forms(
    config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``CUTE_LOAD_HINT_FORM_KEYS`` are booleans, absent meaning False: a
    config saved before a knob existed renders the loads it was tuned with.
    ``cute_wide_packet_hints`` takes the SM100 ``_32b`` helpers (only on a
    toolchain with the 256-bit hinted load, which codegen checks the way it
    does for ``nc_l2_first``); ``cute_scalar_load_hints`` the L2 policies
    and the predicated form of the element loads.  Neither is in the flat
    search layout: a config with a knob off renders what the same config
    without the policy renders (the scalar knob: with the older conditional
    form of a masked hinted element), so a searched boolean would mostly
    repeat code.  ``open_load_hint_forms`` sets both on the configs the
    search decodes.  ``cute_narrow_load_hints`` (every policy on the 2-byte
    element loads) is set by hand only: see the knob in ``Config``."""
    for key in CUTE_LOAD_HINT_FORM_KEYS:
        if key not in config:
            continue
        value = config[key]
        if type(value) is not bool:
            if not fix_invalid:
                raise InvalidConfig(f"{key} must be a boolean")
            value = False
        config[key] = value


def open_load_hint_forms(config: dict[str, object]) -> None:
    """Give a config decoded from the flat search layout the load forms
    that carry its ``load_eviction_policies``: ``cute_wide_packet_hints``
    when they name an L2 policy, ``cute_scalar_load_hints`` when they name
    any policy an element load takes.

    With the wide-packet knob off, an L2 policy on a 32-byte packet renders
    the plain load, losing the ``nc_l2_first`` the load had too, so from a
    32-byte incumbent the hinted family was two coordinated changes away,
    one of them in no search layout.  With the scalar knob off an L2 policy
    on an element load renders nothing, and an L1 priority on a masked one
    renders inline PTX under a branch.  Every search-side config takes the
    hinted forms instead, and a policy change is one coordinate from any
    layout.  Neither knob changes which loads are packets: the wide-packet
    knob picks the helper of a packet that is a packet either way, and the
    scalar knob rewrites the element loads that remain after every pass has
    run (``hint_element_loads``).  Only decoded configs are touched: a
    config given to ``normalize`` (a saved or pinned one) keeps the forms it
    names, so it renders the code it was tuned with.

    ``cute_narrow_load_hints`` is not opened: the hinted 2-byte element
    load measured slower than the plain one where it was tried (the value
    arrives through a 32-bit register and an L2 policy rebuilds its
    descriptor for every second load)."""
    policies = config.get("load_eviction_policies")
    if isinstance(policies, str):
        policies = [policies]
    if not isinstance(policies, (list, tuple)):
        return
    for key, needed in _CUTE_SEARCHED_LOAD_HINT_FORMS.items():
        if any(isinstance(policy, str) and policy in needed for policy in policies):
            config[key] = True


def _normalize_boolean_knob(
    config: dict[str, object], key: str, *, fix_invalid: bool
) -> None:
    """A knob that is a boolean where a config names it and is left out
    where it does not: any other value is refused, or repaired to False."""
    if key not in config:
        return
    value = config[key]
    if type(value) is not bool:
        if not fix_invalid:
            raise InvalidConfig(f"{key} must be a boolean")
        value = False
    config[key] = value


def _normalize_cute_pointer_packets(
    config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``cute_pointer_packets`` is a boolean, absent meaning False: a config
    saved before the knob existed renders the element loads and stores of a
    stack tensor it was tuned with.  It is not in the flat search layout: a
    config with the knob off renders the scalar loop inside the same lanes,
    which the packets replace wherever they apply, so a searched boolean
    would only repeat slower code.  ``open_pointer_packets`` sets it on the
    configs the search decodes."""
    _normalize_boolean_knob(config, CUTE_POINTER_PACKETS_KEY, fix_invalid=fix_invalid)


def has_vector_lanes(config: Mapping[str, object]) -> bool:
    """Whether ``config`` gives a lane loop more than one element: an entry
    above 1 among its ``cute_vector_widths``.

    The entries are read as ``normalize`` flattens them
    (``flattened_entries``), because a decoded config can hold them in any
    spelling ``normalize`` takes: an override (``autotune_config_overrides``)
    is laid over the config as its author wrote it, before ``normalize``
    runs.  A scalar, a tuple and a nested list that name the same widths
    are the same lanes, so the knobs that follow the lanes
    (``open_pointer_packets``) come out the same for each.  An entry counts
    as the lane loops read it: any ``int`` above 1."""
    return any(
        isinstance(width, int) and width > 1
        for width in flattened_entries(config.get("cute_vector_widths"))
    )


def open_pointer_packets(config_spec: ConfigSpec, config: dict[str, object]) -> None:
    """Give a config decoded from the flat search layout the packet form of
    its stack tensor accesses (``cute_pointer_packets``) when the kernel has
    such an access (``ConfigSpec.cute_pointer_packet_sites``: a kernel with
    static shapes, ``index_dtype=torch.int32`` and no matmul) and the config
    has vector lanes to move it with.

    With the knob off the lanes of a stack tensor are single elements at
    every ``cute_vector_widths``, so a search over the lane layout of a
    gather or scatter through device addresses timed one element per
    transaction whatever it chose.  The knob picks no layout of its own: the
    lanes, their threads and their tiles are the config's, and a packet is
    taken only where its address checks pass at run time.  Only decoded
    configs acquire the knob. Normalizing an existing config preserves its
    generated code; a true knob with no remaining lanes is redundant."""
    if config_spec.cute_pointer_packet_sites and has_vector_lanes(config):
        config[CUTE_POINTER_PACKETS_KEY] = True


def _normalize_cute_asm_packets(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``cute_asm_packets`` is a boolean, absent meaning False: a config
    saved before the knob existed renders the element loads and stores a
    lane loop with inline assembly was tuned with.  Like
    ``cute_pointer_packets`` it is not in the flat search layout (with the
    knob off the same lanes move the same values one element at a time):
    ``open_asm_packets`` sets it on the configs the search decodes.  On a
    lane-loop kernel without such assembly it says nothing and renders
    nothing, so a config that turns it on there normalizes to the one that does
    not: the config of a kernel whose assembly depends on its arguments is
    then the search's own candidate for every one of them.  (A kernel with a
    matmul has no such sites whatever its assembly, so there a config keeps
    what it names.)"""
    if CUTE_ASM_PACKETS_KEY not in config:
        return
    value = config[CUTE_ASM_PACKETS_KEY]
    if type(value) is not bool:
        if not fix_invalid:
            raise InvalidConfig(f"{CUTE_ASM_PACKETS_KEY} must be a boolean")
        value = False
    if value and not config_spec.cute_asm_packet_sites and not config_spec.matmul_facts:
        del config[CUTE_ASM_PACKETS_KEY]
        return
    config[CUTE_ASM_PACKETS_KEY] = value


def open_asm_packets(config_spec: ConfigSpec, config: dict[str, object]) -> None:
    """Give a config decoded from the flat search layout the packets of its
    lane loops with inline assembly (``cute_asm_packets``) when the kernel
    has assembly that is proven scalar arithmetic and the config has vector
    lanes.

    With the knob off such a loop loads and stores single elements at every
    ``cute_vector_widths`` wherever the plain packet staging does not take
    it first (rows of a stack tensor, a packed call, two lanes, a kernel
    without pointwise facts, among the loops it declines), so a search over
    the lanes of such a kernel timed one element per transaction whatever
    widths it chose.  The
    lanes are read as ``open_pointer_packets`` reads them
    (``has_vector_lanes``: the widths in any spelling ``normalize`` takes),
    and only decoded configs acquire the knob. Normalizing a saved or
    pinned config preserves the generated code. An enabled knob left with
    scalar lanes is redundant (``settle_packet_knobs``)."""
    if config_spec.cute_asm_packet_sites and has_vector_lanes(config):
        config[CUTE_ASM_PACKETS_KEY] = True


def settle_packet_knobs(config_spec: ConfigSpec, config: dict[str, object]) -> None:
    """Drop enabled packet knobs on eligible kernels left without vector lanes.

    A one-thread register run can remove a width that was present at decode.
    On a kernel whose decoded configs take the knob, the resulting scalar
    config must equal the one obtained by decoding its own flat layout.
    """
    for sites, key in (
        (config_spec.cute_asm_packet_sites, CUTE_ASM_PACKETS_KEY),
        (config_spec.cute_pointer_packet_sites, CUTE_POINTER_PACKETS_KEY),
    ):
        if sites and config.get(key) is True and not has_vector_lanes(config):
            del config[key]


def reopen_asm_packets(
    config_spec: ConfigSpec,
    config: dict[str, object],
    overrides: Mapping[str, object],
) -> None:
    """``open_asm_packets`` again for a decoded config whose
    ``cute_vector_widths`` an override (``autotune_config_overrides``)
    replaced: the knob follows the lanes the config runs with, not the
    sampled ones the override threw away, so the candidates of a search with
    fixed lanes render the same loads and stores and one with none carries no
    knob.  A knob the overrides name themselves stays as they set it."""
    if "cute_vector_widths" not in overrides or CUTE_ASM_PACKETS_KEY in overrides:
        return
    config.pop(CUTE_ASM_PACKETS_KEY, None)
    open_asm_packets(config_spec, config)


def _normalize_cute_scan_warp_totals(
    config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``cute_scan_warp_totals`` is a boolean.  A config that does not name
    it leaves the choice to the scan (``scan_ops.emit_cross_warp``): the warp
    scan of the warp totals for a scan that computes in integers, where it
    gives the fold's bits and is what the default config and the configs the
    search decodes name, and the per-thread fold for a scan with a
    floating-point value, whose rounding a config saved before the knob
    existed was tuned with.  A value that is no boolean, fixed, is dropped
    for the same choice.
    The knob is not in the flat search layout: the warp scan does the fold's
    work in fewer steps wherever a scan spans several warps and changes
    nothing elsewhere, so a searched boolean would only repeat slower code.
    ``open_scan_warp_totals`` names it on the configs the search decodes."""
    if CUTE_SCAN_WARP_TOTALS_KEY not in config:
        return
    if type(config[CUTE_SCAN_WARP_TOTALS_KEY]) is not bool:
        if not fix_invalid:
            raise InvalidConfig(f"{CUTE_SCAN_WARP_TOTALS_KEY} must be a boolean")
        del config[CUTE_SCAN_WARP_TOTALS_KEY]


def open_scan_warp_totals(config_spec: ConfigSpec, config: dict[str, object]) -> None:
    """Name the warp scan of a scan's warp totals (``cute_scan_warp_totals``)
    on a config decoded from the flat search layout when the kernel has a
    scan.

    With the knob off every thread of a scan over ``W`` warps folds the
    ``W`` warp totals itself, so a search over the threads of a scan timed
    work that grows with the square of what it chose.  The knob picks no
    layout of its own and a scan inside one warp renders the same code with
    it.  A config that does not name the knob renders the same warp scan
    for a scan that computes in integers and the fold for one with a
    floating-point value (``_normalize_cute_scan_warp_totals``); the decoded
    configs name it, so that a saved search result says which scan it timed.
    Only decoded configs are touched: a config given to ``normalize`` (a
    saved or pinned one) keeps what it names.  A kernel with a matmul has no
    scan sites (``ConfigSpec.cute_scan_sites``): its configs keep the choice
    of a config without the knob.  A kernel without static shapes has none
    either, and its scans fold (``scan_ops.emit_cross_warp``)."""
    if config_spec.cute_scan_sites:
        config[CUTE_SCAN_WARP_TOTALS_KEY] = True


def _normalize_cute_mixed_tile_order(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``cute_mixed_tile_order`` is a boolean, absent meaning False: a config
    saved before the knob existed runs its tiles in the linear order it was
    tuned with.  It orders the tiles of a flat grid, so another ``pid_type``
    cannot carry it, nor can an L2 grouping (``l2_groupings`` above 1), which
    is an order of the grid of its own.  It is not in the flat search layout
    and no decoded config gets it: on one device the order of independent
    tiles moves no time a search could tell from noise, and what it is for
    (tiles that live on another device) a search on one device does not see.
    A config names it.  The groupings are read as ``normalize`` flattens them
    (``flattened_entries``): this runs ahead of the sequences' own
    normalization, on whatever spelling the config came in."""
    if CUTE_MIXED_TILE_ORDER_KEY not in config:
        return
    value = config[CUTE_MIXED_TILE_ORDER_KEY]
    if type(value) is not bool:
        if not fix_invalid:
            raise InvalidConfig(f"{CUTE_MIXED_TILE_ORDER_KEY} must be a boolean")
        value = False
    if value and (
        config.get("pid_type", config_spec.allowed_pid_types[0]) != "flat"
        or any(
            isinstance(group, int) and not isinstance(group, bool) and group > 1
            for group in flattened_entries(config.get("l2_groupings"))
        )
    ):
        if not fix_invalid:
            raise InvalidConfig(
                f"{CUTE_MIXED_TILE_ORDER_KEY} requires pid_type='flat' without an "
                "L2 grouping: it orders the tiles of a flat grid"
            )
        value = False
    config[CUTE_MIXED_TILE_ORDER_KEY] = value


def _normalize_cute_masked_packets(
    config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``cute_masked_packets`` is a boolean, absent meaning False: a config
    saved before the knob existed sends a fragment with a false mask through
    the element loop it was tuned with.  It picks no layout of its own; what
    it changes is the time of the fragments a mask turns off, which a search
    sees where the operands it times have such fragments.  It is a field of
    the search where a kernel with static shapes and no matmul has a masked
    access through a device pointer (``ConfigSpec.cute_masked_packet_sites``),
    off unless a seed or a draw sets it.  Where the kernel's index type
    gives those accesses no packets (any but ``torch.int32``) the search
    leaves the field at its default (``close_masked_packets``).  A config
    names the knob for any kernel, and a named value is kept."""
    _normalize_boolean_knob(config, CUTE_MASKED_PACKETS_KEY, fix_invalid=fix_invalid)


def close_masked_packets(config_spec: ConfigSpec, config: dict[str, object]) -> None:
    """Leave ``cute_masked_packets`` at its default in a config decoded
    from the flat search layout where the kernel's masked accesses through
    device pointers take no packets (``ConfigSpec.cute_masked_packet_sites``
    without ``cute_pointer_packet_sites``: an index type other than
    ``torch.int32``).

    The field is in the flat layout of such a kernel all the same.  A kernel
    that leaves its index type automatic takes it from the shapes it is
    bound with, and ``autotune_multi`` asks one layout of all its bindings
    (``ConfigSpec.structural_fingerprint``): a field that came and went with
    the index type would refuse two shapes of one kernel.  The search draws
    the option only for bindings whose device pointers take packets; for
    every other binding it leaves the field off.  Only decoded configs are
    touched: a config given to ``normalize`` (a saved or pinned one, a
    kernel's ``autotune_config_overrides``) keeps what it names."""
    if (
        config_spec.cute_masked_packet_sites
        and not config_spec.cute_pointer_packet_sites
    ):
        config[CUTE_MASKED_PACKETS_KEY] = False


def reopen_load_hint_forms(
    config: dict[str, object],
    overrides: Mapping[str, object],
    *,
    policies_changed: bool = False,
) -> None:
    """``open_load_hint_forms`` again for a decoded config whose
    ``load_eviction_policies`` an override (``autotune_config_overrides``)
    replaced: the forms follow the policies the config runs with, not the
    sampled ones the override threw away, so every candidate of a search
    with fixed policies renders them the same way and one with none carries
    no form.  A form the overrides name themselves stays as they set it."""
    if not policies_changed and "load_eviction_policies" not in overrides:
        return
    forms: dict[str, object] = {
        "load_eviction_policies": config.get("load_eviction_policies")
    }
    open_load_hint_forms(forms)
    for key in _CUTE_SEARCHED_LOAD_HINT_FORMS:
        if key in overrides:
            continue
        if key in forms:
            config[key] = True
        else:
            config.pop(key, None)


def reopen_pointer_packets(
    config_spec: ConfigSpec,
    config: dict[str, object],
    overrides: Mapping[str, object],
) -> None:
    """``open_pointer_packets`` again for a decoded config whose
    ``cute_vector_widths`` an override (``autotune_config_overrides``)
    replaced: the knob follows the lanes the config runs with, not the
    sampled ones the override threw away, so every candidate of a search
    with fixed widths moves a stack tensor's rows the same way (the default
    candidate, sampled without lanes, included).  A knob the overrides name
    themselves stays as they set it."""
    if "cute_vector_widths" not in overrides or CUTE_POINTER_PACKETS_KEY in overrides:
        return
    config.pop(CUTE_POINTER_PACKETS_KEY, None)
    open_pointer_packets(config_spec, config)


def _normalize_cute_bool_byte_packets(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``cute_bool_byte_packets`` is a boolean, absent meaning False, that the
    search surface offers only where a reduction ``reduction_loops`` may
    roll, or a persistent row without a slot there, reads a bool tensor
    along its dim (``cute_bool_byte_packet_blocks``); elsewhere an explicit
    False (a config tuned for another binding) is dropped and True is an
    error unless ``fix_invalid``.  An absent knob stays absent, so a config
    without it (a compiler seed) normalizes to itself.
    ``_normalize_cute_lane_knobs`` turns the knob off in a config that runs
    none of those reductions at a byte packet's width."""
    key = "cute_bool_byte_packets"
    if key not in config:
        return
    if not config_spec.cute_bool_byte_packet_blocks:
        if config[key] is not False and not fix_invalid:
            raise InvalidConfig(
                f"{key} requires a rollable reduction, or a persistent row of "
                "vectors, reading a bool tensor along its dim"
            )
        del config[key]
        return
    if type(config[key]) is not bool:
        if not fix_invalid:
            raise InvalidConfig(f"{key} must be a boolean, got {config[key]!r}")
        config[key] = False


def cute_fragment_mma_fact(config_spec: ConfigSpec) -> MatmulFact | None:
    """The contraction ``cute_dot_fragment_mma`` may lower: one dot with a
    static N of 1 (a GEMV), fp16 or bf16 operands of one dtype and tunable
    M and K blocks (``cute/fragment_mma_dot.py``)."""
    for fact in config_spec.matmul_facts:
        if (
            fact.static_n == 1
            and fact.lhs_dtype == fact.rhs_dtype
            and fact.lhs_dtype in (torch.float16, torch.bfloat16)
            and fact.m_block_id is not None
            and fact.k_block_id is not None
        ):
            return fact
    return None


def cute_dot_row_dtype(config_spec: ConfigSpec, fact: MatmulFact) -> torch.dtype:
    """The dtype of the dot's row operand in memory: that of the tensor its
    ``lhs`` load reads (signed bytes for rows that the kernel converts to
    the vector's dtype, ``w[m, k].to(x.dtype)``), and the operand's dtype
    where the loads do not agree on one."""
    dtypes = {
        memory_fact.dtype
        for memory_fact in config_spec.memory_op_facts
        if memory_fact.kind == "load"
        and memory_fact.matmul_operand == "lhs"
        and memory_fact.dtype is not None
    }
    if len(dtypes) == 1:
        return dtypes.pop()
    return fact.lhs_dtype


_UNVERSIONED_BYTE_ROWS_REASON = (
    "an unversioned AOT bundle keeps no alignment class for the "
    "16-byte reads of signed byte rows"
)


def _cute_dot_row_reason(config_spec: ConfigSpec, fact: MatmulFact) -> str | None:
    """Why the MMA lowerings of the GEMV dot cannot read its row operand on
    the target (None: they can): rows of the vector's own dtype, or signed
    bytes converted to it, which have the exact packed conversion where the
    device has its instructions (``cute/fragment_mma_dot.py``).

    Signed byte rows keep the scalar dot in a binding whose code an
    unversioned AOT bundle may hold: both lowerings read the rows 16 bytes
    at aligned addresses, the bundle launches a binding's code for inputs
    at any base residue, and its configs ran the scalar dot of such rows,
    at any address, before these lowerings took them.  This reason reads
    what the binding knew when it was made
    (``ConfigSpec.unversioned_aot_bundle``): the knobs that are offered
    rest on it, and a search lays them out once.  A cache that takes the
    binding afterwards is each config's to answer for
    (``_cute_dot_row_config_reason``)."""
    row_dtype = cute_dot_row_dtype(config_spec, fact)
    if row_dtype == fact.lhs_dtype:
        return None
    if row_dtype != torch.int8:
        return "a converted row operand must be signed bytes"
    if config_spec.unversioned_aot_bundle:
        return _UNVERSIONED_BYTE_ROWS_REASON
    minimum = byte_row_conversion_capability(fact.lhs_dtype)
    capability = config_spec.target_device_capability
    if capability is None or capability < minimum:
        return (
            "the packed conversion of signed byte rows needs compute capability "
            f">= {minimum[0]}.{minimum[1]}"
        )
    return None


def _cute_dot_row_config_reason(
    config_spec: ConfigSpec, fact: MatmulFact
) -> str | None:
    """``_cute_dot_row_reason`` as a config meets it: also where an AOT
    cache without a structural policy took the binding after it was made
    (``ConfigSpec.unversioned_aot_owner``).  The knobs stay in the search
    surface then, as the searches that exist laid it out, and a config that
    turns one on for signed byte rows normalizes it to off."""
    reason = _cute_dot_row_reason(config_spec, fact)
    if (
        reason is None
        and config_spec.unversioned_aot_owner
        and cute_dot_row_dtype(config_spec, fact) != fact.lhs_dtype
    ):
        return _UNVERSIONED_BYTE_ROWS_REASON
    return reason


def _cute_fragment_mma_valid(config_spec: ConfigSpec) -> bool:
    """Whether a config may turn the fragment-MMA knob on: a GEMV dot on a
    device with ``mma.sync`` (compute capability 8.0 and up).  Elsewhere True
    is an error; here a config that cannot take the fragments normalizes the
    knob to False (``_cute_dot_fragment_mma_reason``)."""
    capability = config_spec.target_device_capability
    return (
        config_spec.supports_config_key(FRAGMENT_MMA_KEY)
        and cute_fragment_mma_fact(config_spec) is not None
        and capability is not None
        and capability >= (8, 0)
    )


def _cute_fragment_k_widths(
    config_spec: ConfigSpec, fact: MatmulFact
) -> tuple[int, ...]:
    """The K vector widths at which the fragment rewrite reads the dot's
    operands on the target: 16- or 32-byte packets of the 16-bit vector (8
    or 16 elements) that a tile lane of the device loads
    (``widest_packet_bytes``).  A row of one-byte elements needs 16 of
    them, its packet of four words."""
    widest = widest_packet_bytes(config_spec.target_device_capability)
    widths = (16,) if cute_dot_row_dtype(config_spec, fact).itemsize == 1 else (8, 16)
    return tuple(width for width in widths if width * fact.rhs_dtype.itemsize <= widest)


def _cute_fragment_mma_searchable(config_spec: ConfigSpec) -> bool:
    """Whether the fragment-MMA knob is offered to the search and seeded:
    where some config takes the fragments, that is where the knob is valid,
    the rewrite reads the row operand on the target (``_cute_dot_row_reason``)
    and the device loads a K packet of a width the rewrite takes."""
    fact = cute_fragment_mma_fact(config_spec)
    return (
        fact is not None
        and _cute_fragment_mma_valid(config_spec)
        and _cute_dot_row_reason(config_spec, fact) is None
        and bool(_cute_fragment_k_widths(config_spec, fact))
    )


def _cute_dot_fragment_mma_reason(
    config_spec: ConfigSpec, config: dict[str, object]
) -> str | None:
    """Why ``config`` cannot run the GEMV dot on MMA fragments (None: it can).

    The rewrite permutes the lanes of one warp into the ``m16n8k16``
    fragment layout, so it needs exactly eight threads on the dot's M
    block and four on its K block, and 16- or 32-byte K packets.  Rows the
    kernel converts to the vector's dtype must be signed bytes, in 16-byte
    packets (``_cute_dot_row_config_reason``).
    """
    fact = cute_fragment_mma_fact(config_spec)
    if fact is None or fact.m_block_id is None or fact.k_block_id is None:
        return "needs a dot with fp16/bf16 operands and a static N of 1"
    capability = config_spec.target_device_capability
    if capability is None or capability < (8, 0):
        return "needs mma.sync (compute capability >= 8.0)"
    threads = _as_sequence(config.get("num_threads"))
    m_threads = config_spec.num_threads.config_get(threads, fact.m_block_id, 0)
    k_threads = config_spec.num_threads.config_get(threads, fact.k_block_id, 0)
    if (m_threads, k_threads) != (FRAGMENT_MMA_ROW_THREADS, FRAGMENT_MMA_K_THREADS):
        return (
            f"needs num_threads of {FRAGMENT_MMA_ROW_THREADS} on the dot's M "
            f"block and {FRAGMENT_MMA_K_THREADS} on its K block"
        )
    widths = _as_sequence(config.get("cute_vector_widths"))
    k_width = config_spec.cute_vector_widths.config_get(widths, fact.k_block_id, 1)
    if k_width not in (8, 16):
        return "needs 16- or 32-byte K packets (cute_vector_widths 8 or 16)"
    if cute_dot_row_dtype(config_spec, fact).itemsize == 1 and k_width != 16:
        return "needs 16-byte K packets of one-byte rows (cute_vector_widths 16)"
    if k_width not in _cute_fragment_k_widths(config_spec, fact):
        return (
            f"needs K packets of {k_width} vector elements, which a tile lane "
            "of this device does not load"
        )
    return _cute_dot_row_config_reason(config_spec, fact)


def _normalize_cute_dot_fragment_mma(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``cute_dot_fragment_mma`` is a boolean; True only where the dot's
    thread layout fits the fragment rewrite (``_cute_dot_fragment_mma_reason``)."""
    if FRAGMENT_MMA_KEY not in config:
        return
    value = config[FRAGMENT_MMA_KEY]
    if type(value) is not bool:
        if not fix_invalid:
            raise InvalidConfig(f"{FRAGMENT_MMA_KEY} must be a boolean")
        config[FRAGMENT_MMA_KEY] = False
        return
    if not value:
        return
    if not _cute_fragment_mma_valid(config_spec):
        # No dot the rewrite could take: the knob is invalid for the kernel.
        if not fix_invalid:
            raise InvalidConfig(
                f"{FRAGMENT_MMA_KEY}=True "
                f"{_cute_dot_fragment_mma_reason(config_spec, config)}"
            )
        config[FRAGMENT_MMA_KEY] = False
        return
    if _cute_dot_fragment_mma_reason(config_spec, config) is not None:
        # The thread layout cannot take the fragments: the knob is inert
        # for this config (like ``cute_lane_unroll`` without a lane loop).
        config[FRAGMENT_MMA_KEY] = False


def _cute_dot_ring_valid(config_spec: ConfigSpec) -> bool:
    """Whether a config may turn the ring-MMA knob on: the GEMV dot of
    ``cute_fragment_mma_fact`` with a static K on a device with
    ``mma.sync`` and ``cp.async`` (compute capability 8.0 and up).
    Elsewhere True is an error; here a config that cannot run the ring
    normalizes the knob to False (``_cute_dot_ring_mma_reason``)."""
    fact = cute_fragment_mma_fact(config_spec)
    return (
        config_spec.supports_config_key(RING_MMA_KEY)
        and fact is not None
        and fact.static_k is not None
        and _cute_fragment_mma_valid(config_spec)
    )


def _cute_dot_ring_searchable(config_spec: ConfigSpec) -> bool:
    """Whether the ring-MMA knobs (``cute_dot_ring_mma`` and its stage and
    split knobs) are offered to the search and seeded: where the knob is
    valid and the ring streams the row operand on the target
    (``_cute_dot_row_reason``)."""
    fact = cute_fragment_mma_fact(config_spec)
    return (
        fact is not None
        and _cute_dot_ring_valid(config_spec)
        and _cute_dot_row_reason(config_spec, fact) is None
    )


def _cute_dot_ring_mma_reason(
    config_spec: ConfigSpec, config: dict[str, object]
) -> str | None:
    """Why ``config`` cannot run the GEMV dot through the cp.async ring
    (None: it can): the rows must be a rolled lane loop (one thread on the
    dot's M block) of the vector's dtype or of signed bytes converted to it
    (``_cute_dot_row_config_reason``), the K threads whole warps with a K packet
    the device loads, and the geometry ``ring_mma_geometry_reason`` accepts
    for the size of a row element (``cute/ring_mma_dot.py``)."""
    fact = cute_fragment_mma_fact(config_spec)
    if (
        fact is None
        or fact.m_block_id is None
        or fact.k_block_id is None
        or fact.static_k is None
    ):
        return "needs a dot with fp16/bf16 operands, a static N of 1 and a static K"
    capability = config_spec.target_device_capability
    if capability is None or capability < (8, 0):
        return "needs mma.sync and cp.async (compute capability >= 8.0)"
    row_reason = _cute_dot_row_config_reason(config_spec, fact)
    if row_reason is not None:
        return row_reason
    threads = _as_sequence(config.get("num_threads"))
    m_threads = config_spec.num_threads.config_get(threads, fact.m_block_id, 0)
    k_threads = config_spec.num_threads.config_get(threads, fact.k_block_id, 0)
    if m_threads != 1:
        return "needs one thread on the dot's M block (the rows are a rolled lane loop)"
    sizes = _as_sequence(config.get("block_sizes"))
    rows = config_spec.block_sizes.config_get(sizes, fact.m_block_id, None)
    chunk = config_spec.block_sizes.config_get(sizes, fact.k_block_id, None)
    if not isinstance(rows, int) or not isinstance(chunk, int):
        return "needs static M and K blocks"
    widths = _as_sequence(config.get("cute_vector_widths"))
    k_width = config_spec.cute_vector_widths.config_get(widths, fact.k_block_id, 1)
    if int(cast("int", k_width)) * fact.rhs_dtype.itemsize > widest_packet_bytes(
        capability
    ):
        # The matcher rewrites tile packets of the two operands: 16 elements
        # of the vector are 32 bytes, which a lane loads from sm_100 on.
        return (
            f"needs K packets of {k_width} vector elements, which a tile lane "
            "of this device does not load"
        )
    stages = config.get(RING_STAGES_KEY, RING_DEFAULT_STAGES)
    split = config.get(RING_SPLIT_KEY, RING_DEFAULT_SPLIT)
    return ring_mma_geometry_reason(
        rows=rows,
        chunk=chunk,
        threads=int(cast("int", k_threads)),
        stages=cast("int", stages),
        split=cast("str", split),
        elem_bytes=cute_dot_row_dtype(config_spec, fact).itemsize,
        k_width=int(cast("int", k_width)),
        smem_budget=ring_mma_smem_budget(config_spec.device, capability),
    )


def _normalize_cute_dot_ring_mma(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``cute_dot_ring_mma`` is a boolean; True only where the dot's thread
    layout and geometry fit the ring (``_cute_dot_ring_mma_reason``); the
    stage and split knobs are repaired to a fitting value when the ring is
    on and pinned to their defaults (inert) when it is off; under the ring
    ``cute_pdl_release`` is pinned to its default (the ring's own
    placement, after the last MMA, overrides it)."""
    if not any(
        key in config for key in (RING_MMA_KEY, RING_STAGES_KEY, RING_SPLIT_KEY)
    ):
        return
    value = config.get(RING_MMA_KEY, False)
    if type(value) is not bool:
        if not fix_invalid:
            raise InvalidConfig(f"{RING_MMA_KEY} must be a boolean")
        value = False
    stages = config.get(RING_STAGES_KEY, RING_DEFAULT_STAGES)
    if type(stages) is not int or stages not in RING_STAGE_CHOICES:
        if not fix_invalid:
            raise InvalidConfig(
                f"{RING_STAGES_KEY} must be one of {RING_STAGE_CHOICES}"
            )
        stages = RING_DEFAULT_STAGES
    split = config.get(RING_SPLIT_KEY, RING_DEFAULT_SPLIT)
    if split not in RING_SPLIT_CHOICES:
        if not fix_invalid:
            raise InvalidConfig(f"{RING_SPLIT_KEY} must be one of {RING_SPLIT_CHOICES}")
        split = RING_DEFAULT_SPLIT
    if value and not _cute_dot_ring_valid(config_spec):
        if not fix_invalid:
            raise InvalidConfig(
                f"{RING_MMA_KEY}=True {_cute_dot_ring_mma_reason(config_spec, config)}"
            )
        value = False
    if value:
        # The first fitting (split, stages) pair, the requested one first
        # (fewer stages when the ring would not fit in shared memory, the
        # other split when the warps cannot divide the requested one);
        # a layout no pair fits makes the knob inert (like
        # ``cute_lane_unroll`` without a lane loop).
        fits = False
        for candidate_split in (split, *(s for s in RING_SPLIT_CHOICES if s != split)):
            for candidate_stages in (
                stages,
                *sorted((s for s in RING_STAGE_CHOICES if s < stages), reverse=True),
            ):
                config[RING_STAGES_KEY] = candidate_stages
                config[RING_SPLIT_KEY] = candidate_split
                if _cute_dot_ring_mma_reason(config_spec, config) is None:
                    fits = True
                    break
            if fits:
                break
        if not fits:
            value = False
    config[RING_MMA_KEY] = value
    if not value:
        config[RING_STAGES_KEY] = RING_DEFAULT_STAGES
        config[RING_SPLIT_KEY] = RING_DEFAULT_SPLIT
    elif "cute_pdl_release" in config:
        # The ring releases its dependents after its last MMA whatever the
        # placement says (``cute/ring_mma_dot.py``): the key is inert.
        config["cute_pdl_release"] = CUTE_PDL_RELEASE_DEFAULT


def _normalize_cute_vloop_sink(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``cute_vloop_sink`` is a boolean and ``cute_lane_unroll`` one of its
    choices; whether a loop takes the unroll is decided once the reduction
    loops and threads are final (``_normalize_cute_lane_knobs``)."""
    sink = config.get("cute_vloop_sink", False)
    if type(sink) is not bool:
        if not fix_invalid:
            raise InvalidConfig("cute_vloop_sink must be a boolean")
        sink = False
    if "cute_vloop_sink" in config or sink:
        config["cute_vloop_sink"] = sink
    unroll = config.get("cute_lane_unroll", 1)
    if type(unroll) is not int or unroll not in _CUTE_LANE_UNROLL_CHOICES:
        if not fix_invalid:
            raise InvalidConfig(
                f"cute_lane_unroll must be one of {_CUTE_LANE_UNROLL_CHOICES}"
            )
        unroll = 1
    if "cute_lane_unroll" in config or unroll != 1:
        config["cute_lane_unroll"] = unroll


def cute_lone_row_reduction(
    config_spec: ConfigSpec,
    *reduction_sequences: BlockIdSequence,
    rollable: bool = False,
) -> tuple[int, int] | None:
    """``(row_block_id, reduction_block_id)`` of a kernel with no matmul, one
    tile axis (one block-size spec over one block) and one reduction that no
    ``reduction_loops`` slot may roll, so it always runs persistent (with
    ``rollable``: whose one unpinned slot may roll it or leave it persistent),
    when both blocks have a ``num_threads`` entry and the reduction one in each
    of ``reduction_sequences``; else None.

    Only the kernel's structure decides, never its extents: the knobs opened
    on it keep the search space (``structural_fingerprint``) the same across
    shapes, which ``autotune_multi`` requires.
    """
    if (
        config_spec.matmul_facts
        or len(config_spec.block_sizes) != 1
        or len(config_spec.reduction_block_ids) != 1
    ):
        return None
    if not rollable:
        if config_spec.reduction_loops:
            return None
    elif len(config_spec.reduction_loops) != 1 or (
        config_spec.reduction_loops[0].pinned
        or list(config_spec.reduction_block_ids)
        != [config_spec.reduction_loops[0].block_id]
    ):
        return None
    row_spec = config_spec.block_sizes[0]
    if len(row_spec.block_ids) != 1:
        return None
    (reduction_block_id,) = config_spec.reduction_block_ids
    required = (
        (config_spec.num_threads, row_spec.block_id),
        (config_spec.num_threads, reduction_block_id),
        *((sequence, reduction_block_id) for sequence in reduction_sequences),
    )
    if any(
        block_id not in sequence.valid_block_ids() for sequence, block_id in required
    ):
        return None
    return row_spec.block_id, reduction_block_id


def cute_lane_carry_row(config_spec: ConfigSpec) -> tuple[tuple[int, ...], int] | None:
    """``(tile_block_ids, reduction_block_id)`` of a kernel with no matmul
    whose one reduction runs along a row of static length that no
    ``reduction_loops`` slot may roll (it always runs persistent) under two or
    more tile axes, one block each, nested in one loop path (the tile blocks
    outermost first), and is reduced inside the path's innermost loop
    (``cute_innermost_loop_reduction_blocks``): the structure of a row
    reduced inside a device loop, as where per-column partials are carried
    over the loop's rows (a mix-order reduction).  Every block has a
    ``num_threads`` entry and the row a ``cute_vector_widths`` one, and no
    ``hl.reduce`` reduces it; else None.  A kernel of the same blocks that
    reduces the row only behind its device loop (values carried over the
    loop, summed after it) does not match: its row's lanes sit around no
    row loop.  Whether the loop carries a value is not part of the
    structure: a loop that only reduces and stores its rows matches too,
    though the lowering this structure is searched for
    (``lane_loops/split.py``, ``_lane_carry_nest``) takes lanes that carry
    one.

    Only the kernel's structure decides (and whether its shapes are static),
    never its extents: the knobs opened on it keep the search space
    (``structural_fingerprint``) the same across shapes, which
    ``autotune_multi`` requires.
    """
    if (
        config_spec.matmul_facts
        or config_spec.reduction_loops
        or len(config_spec.block_sizes) < 2
        or len(config_spec.reduction_block_ids) != 1
        or any(len(item.block_ids) != 1 for item in config_spec.block_sizes)
        or len(config_spec.cute_tile_loop_paths) != 1
    ):
        return None
    (reduction_block_id,) = config_spec.reduction_block_ids
    (path,) = config_spec.cute_tile_loop_paths
    tile_block_ids = tuple(block_id for level in path for block_id in level)
    threaded = config_spec.num_threads.valid_block_ids()
    if (
        any(len(level) != 1 for level in path)
        or sorted(tile_block_ids)
        != sorted(item.block_id for item in config_spec.block_sizes)
        or reduction_block_id not in config_spec.cute_innermost_loop_reduction_blocks
        or reduction_block_id not in config_spec.cute_static_reduction_extents
        or reduction_block_id not in threaded
        or reduction_block_id not in config_spec.cute_vector_widths.valid_block_ids()
        or reduction_block_id in config_spec.cute_user_reduce_block_ids
        or any(block_id not in threaded for block_id in tile_block_ids)
    ):
        return None
    return tile_block_ids, reduction_block_id


def _normalize_cute_lane_knobs(
    config_spec: ConfigSpec, config: dict[str, object]
) -> None:
    """Reset the knobs whose effect depends on the config's lane layout where
    nothing takes them: ``cute_unpadded_rows`` applies to a persistent row it
    runs unpadded, ``cute_lane_unroll`` to the lane loops of a sunk vector
    nest or, without sinking, to the lane loops the config forms
    (``cute/unroll_lane_loads.py``), ``cute_bool_byte_packets`` to a bool
    row a looped reduction, or a persistent vector row without a
    ``reduction_loops`` slot, loads at a byte packet's width
    (``_rolls_a_byte_packet_row``), ``cute_store_packet_tiers`` to a
    device loop that stores along its tile in lanes wide enough to split
    (``_stores_a_splittable_packet``) and ``cute_store_policy`` to the stores
    with 16 bytes of vector lanes or more
    (``packet_store_policy.store_policy_reaches_a_packet``); each is off, or
    the default policy, when the config has none.  A search then no longer
    carries a policy through the configs it changes nothing in, to meet it
    on the first packet store a mutation forms.
    A threaded ``cute_reduction_sequence`` (``reload``, ``resident``) runs
    ``scalar`` where no tile of the config can hold its lanes
    (``_cute_sequence_tile_holds_warp_lanes``).  On a row under a device
    loop the loop's one-thread tile loses its vector width under a vector
    row (``_normalize_cute_carry_row_tile_vector``) and
    ``cute_lane_unroll`` the values past what the tiles' lane loops take
    (``_cute_carry_row_lane_unroll``).

    They follow the reduction loops and threads, which ``ConfigSpec.normalize``
    settles before this runs (the sequences and their defaults, the
    reduction-loop cap, the persistent reductions it rolls,
    ``normalize_reduction_threads``), so the decisions read the final config
    and a normalized config normalizes to itself.  The rows decided first
    keep no lane loop when unpadded."""
    if config.get("cute_unpadded_rows"):
        plans = _cute_reduction_plans(config_spec, config)
        if any(plan.trimmed for plan in plans) or not any(
            plan.unpadded for plan in plans
        ):
            config["cute_unpadded_rows"] = False
    _normalize_cute_register_runs(config_spec, config)
    _normalize_cute_carry_row_tile_vector(config_spec, config)
    unroll = config.get("cute_lane_unroll", 1)
    if _normalize_cute_packet_scan(config_spec, config):
        pass
    elif unroll != 1 and not config.get("cute_vloop_sink"):
        if not _cute_config_forms_lane_loop(config_spec, config):
            config["cute_lane_unroll"] = 1
        elif type(unroll) is int:
            config["cute_lane_unroll"] = _cute_carry_row_lane_unroll(
                config_spec, config, unroll
            )
    if config.get("cute_bool_byte_packets") and not _rolls_a_byte_packet_row(
        config_spec, config
    ):
        config["cute_bool_byte_packets"] = False
    if config.get(
        "cute_reduction_sequence"
    ) in THREADED_SEQUENCES and not _cute_sequence_tile_holds_warp_lanes(
        config_spec, config
    ):
        config["cute_reduction_sequence"] = "scalar"
    if config.get(
        "cute_store_packet_tiers"
    ) is True and not _stores_a_splittable_packet(config_spec, config):
        config["cute_store_packet_tiers"] = False
    if config.get(
        "cute_store_policy", "default"
    ) != "default" and not store_policy_reaches_a_packet(
        config_spec, _as_sequence(config.get("cute_vector_widths"))
    ):
        config["cute_store_policy"] = "default"


def _normalize_cute_packet_scan(
    config_spec: ConfigSpec, config: dict[str, object]
) -> bool:
    """Whether the config scans a row in packets (``cute/packet_scans.py``).  It then
    names the packet as the row's vector width, and the packets that a thread takes in a
    round as ``cute_lane_unroll``.  (The threads stay: where the lowering refuses the
    layout, the lanes of the other scans run on all of them.)"""
    if not config_spec.cute_packet_scan_block_ids:
        return False
    widths = config_spec.cute_vector_widths
    for plan in _cute_reduction_plans(config_spec, config):
        if plan.scan_packets:
            vectors = _as_sequence(config.get("cute_vector_widths"))
            vectors[widths.block_id_to_index(plan.block_id)] = plan.row_width
            config["cute_vector_widths"] = vectors
            config["cute_lane_unroll"] = plan.scan_packets
            return True
    return False


def _normalize_cute_register_runs(
    config_spec: ConfigSpec, config: dict[str, object]
) -> None:
    """A tile axis of ``ConfigSpec.cute_register_run_blocks`` on one thread
    (its ``num_threads`` slot 1) holds its runs in registers: the lane loops
    unroll the runs into the body (``lane_loops/run_lanes.py``), which takes
    no vector lane of the axis, so the axis's vector width is dropped."""
    num_threads = config.get("num_threads")
    if not isinstance(num_threads, list):
        return
    widths = _as_sequence(config.get("cute_vector_widths"))
    for block_id in config_spec.cute_register_run_blocks:
        if (
            config_spec.num_threads.config_get(num_threads, block_id) == 1
            and config_spec.cute_vector_widths.config_get(widths, block_id, 1) != 1
        ):
            widths[config_spec.cute_vector_widths.block_id_to_index(block_id)] = 1
            config["cute_vector_widths"] = widths


def _normalize_cute_carry_row_tile_vector(
    config_spec: ConfigSpec, config: dict[str, object]
) -> None:
    """Drop the vector width of the device loop's tile under a vector row
    (``cute_lane_carry_row``) where the tile runs on one thread.

    The tile's rows are then a lane loop of the one thread, which runs as a
    serial loop of rows under the row's vector lanes
    (``lane_loops/tile_trips.py``).  A vector width that divides the tile
    makes its lanes a trace-time loop of rows instead, which no pass runs
    under them ("reduction marker is nested in a different lane owner"),
    and any other width changes nothing: the config compiles what the width
    1 does, or nothing.  The row's lanes are whole vectors
    (``_CuteReductionPlan.row_width``) once the unpadded layout is decided;
    scalar lanes or a thread per element keep the tile's width, which a
    vector of rows under them may take.
    """
    blocks = cute_lane_carry_row(config_spec)
    if blocks is None:
        return
    tiles, reduction_block_id = blocks
    tile_block_id = tiles[-1]
    widths = config.get("cute_vector_widths")
    if (
        not isinstance(widths, list)
        or tile_block_id not in config_spec.cute_vector_widths.valid_block_ids()
    ):
        return
    index = config_spec.cute_vector_widths.block_id_to_index(tile_block_id)
    threads = config_spec.num_threads.config_get(
        cast("list[int]", config.get("num_threads", []) or []), tile_block_id, 0
    )
    if (
        widths[index] != 1
        and threads == 1
        and any(
            plan.block_id == reduction_block_id and plan.row_width > 1
            for plan in _cute_reduction_plans(config_spec, config)
        )
    ):
        config["cute_vector_widths"] = [
            1 if position == index else width for position, width in enumerate(widths)
        ]


def _cute_sequence_tile_holds_warp_lanes(
    config_spec: ConfigSpec, config: Mapping[str, object]
) -> bool:
    """Whether some tile a reduction sequence runs on
    (``cute_sequence_reduction_blocks``) is large enough for the threaded
    sequences at the block sizes of the normalized ``config``
    (``sequence_tile_holds_warp_lanes``); a block without a block size of
    its own counts as large enough."""
    bs_list = cast("list[int]", config.get("block_sizes", []) or [])
    sized = config_spec.block_sizes.valid_block_ids()
    return sequence_tile_holds_warp_lanes(
        config_spec.block_sizes.config_get(bs_list, block_id, 1)
        if block_id in sized
        else None
        for block_id in config_spec.cute_sequence_reduction_blocks
    )


# The narrowest packet ``affine_vector_io`` stores holds two elements
# (``_Vectorizer._tiers``), so lanes of fewer than four have no tier below
# their own packet.
_CUTE_STORE_TIER_MIN_LANES = 4


def _cute_tile_vector_lanes(
    config_spec: ConfigSpec, config: Mapping[str, object], block_id: int
) -> int:
    """The elements per vector lane the tile axis ``block_id`` runs with
    under the normalized ``config``: its ``cute_vector_widths`` entry where
    the axis has a per-thread lane loop (``_cute_tile_lane_loop``) whose
    elements per thread the width divides, the condition the tile strategy
    builds a V-loop on; otherwise 1, the scalar lanes it falls back to."""
    lanes = _cute_tile_lane_loop(config_spec, config, block_id)
    width = config_spec.cute_vector_widths.config_get(
        _as_sequence(config.get("cute_vector_widths")), block_id, 1
    )
    if lanes and isinstance(width, int) and lanes % width == 0:
        return width
    return 1


def _splittable_store_tier_blocks(
    config_spec: ConfigSpec, config: Mapping[str, object]
) -> list[int]:
    """The blocks of the device loops that store along their tile
    (``cute_store_tier_blocks``) to which ``config`` gives vector lanes of
    at least ``_CUTE_STORE_TIER_MIN_LANES`` elements that their stores take
    as packets under a guard: where ``cute_store_packet_tiers`` has a
    narrower packet to fall back to.

    The lanes are the ones the config forms (``_cute_tile_vector_lanes``),
    not the requested ``cute_vector_widths`` entry: a tile without a lane
    loop, or with a width that does not divide each thread's elements, runs
    scalar lanes and stores no packet.  The stored tensors' layout bounds
    them (``cute_store_tier_packet_lanes``): an output view whose last
    dimension is not unit-stride, or whose base is off the packet's
    boundary, stores scalars at every width, with or without the knob.
    And lanes that every row is aligned to
    (``cute_store_tier_row_multiples``: a row stride that is a multiple of
    them) store their whole packet unguarded: ``affine_vector_io`` emits
    no guard to hang a tier on."""
    limits = config_spec.cute_store_tier_packet_lanes
    multiples = config_spec.cute_store_tier_row_multiples
    blocks = []
    for block_id in sorted(config_spec.cute_store_tier_blocks):
        lanes = _cute_tile_vector_lanes(config_spec, config, block_id)
        if (
            _CUTE_STORE_TIER_MIN_LANES <= lanes <= limits.get(block_id, 0)
            and multiples.get(block_id, 1) % lanes != 0
        ):
            blocks.append(block_id)
    return blocks


def _row_loads(config_spec: ConfigSpec) -> Iterator[tuple[MemoryOpFact, int]]:
    """``(load, block)`` of each load of a float16, bfloat16, float32, int32
    or uint32 tensor of two or more dimensions that a tile which can have
    vector lanes subscripts: a row prefix that the lanes' packets depend
    on.  Only of a pointwise kernel (no reduction, matmul or atomic: the
    kernels the knob was measured on).  Structure only."""
    if not config_spec.pointwise_facts:
        return
    lane_blocks = set(config_spec.cute_vector_widths.valid_block_ids())
    for access in config_spec.memory_op_facts:
        if access.kind == "load" and access.dtype in PACKET_DTYPES and access.ndim >= 2:
            for block in lane_blocks.intersection(access.subscript_block_ids):
                yield access, block


def realign_packet_loads_offered(config_spec: ConfigSpec) -> bool:
    """Whether ``cute_realign_packet_loads`` is offered: a pointwise kernel
    that loads a row of a packet dtype along a tile (``_row_loads``).
    Structure only, so the knob is offered at every shape of such a kernel.
    Whether a row stride leaves a tile's lanes unaligned is a fact of the
    layout and the config: where every row stride is a multiple of the
    lanes, or the lanes are narrower than the packets the knob realigns,
    the knob leaves the code as it is and the search drops the candidate
    as a duplicate source; so it does in a kernel with a stored tensor
    that is not proven disjoint from every other tensor
    (``lane_memory_order.MemoryFacts.proven_apart``) and in one with a
    tensor that a launch may have with another layout than the trace
    (``promote_output_axis.launches_traced_tensors``), which this predicate
    and ``_realigns_a_packet_load`` do not ask.  The coverage witnesses
    ride on the seeds it changes (``_realigns_a_packet_load``).
    """
    return any(True for _load in _row_loads(config_spec))


def _flat_row_loads(config_spec: ConfigSpec) -> Iterator[tuple[MemoryOpFact, int]]:
    """``(load, block)`` of each row load of a pointwise kernel
    (``_row_loads``) whose last subscript is the last block of a tile loop
    over two or more blocks that can flatten: the block a flattened tile's
    vector lanes run along.  Structure only."""
    last_blocks = {
        spec.block_ids[-1]
        for spec in config_spec.flatten_loops
        if len(spec.block_ids) >= 2 and not spec.pinned
    }
    for access, block in _row_loads(config_spec):
        if block in last_blocks and access.subscript_block_ids[-1] == block:
            yield access, block


def merged_flat_packets_offered(config_spec: ConfigSpec) -> bool:
    """Whether ``cute_merged_flat_packets`` is offered: a pointwise kernel
    whose tile loop over two or more blocks can flatten and loads a row of
    a packet dtype along its last block (``_flat_row_loads``).  Structure
    only, so the knob is offered at every shape of such a kernel.  Whether
    a packet of a flattened tile crosses a row, and whether a tensor is
    contiguous across its rows, are facts of the layout and the config:
    where the knob joins no coordinates and proves no pointer prefix an
    integer that was not one as written (``affine_vector_io``: a flat
    tile's store into an output it does not cover) the code is the
    config's without it, and the search drops the candidate as a duplicate
    source.  (So it is in every loop with a tensor that the kernel's
    wrapper may have moved, ``affine_vector_io``, and in every kernel with
    a tensor that not every launch has with the layout of the trace,
    ``promote_output_axis.launches_traced_tensors``.)
    The coverage witnesses ride on the seeds whose packets cross
    the rows of a tensor that is contiguous across them
    (``_flattens_a_row_load``): where the loads can change, not everywhere
    the code can.
    """
    return any(True for _load in _flat_row_loads(config_spec))


def _flattens_a_row_load(config_spec: ConfigSpec, config: Mapping[str, object]) -> bool:
    """Whether ``config`` flattens some tile loop that loads rows along its
    last block (``_flat_row_loads``) with vector lanes that the block's
    static extent is no multiple of, from a tensor whose static strides say
    that its rows follow one another without a gap (the stride of the
    subscript before the last is the extent times the last one's): where
    ``cute_merged_flat_packets`` can join the coordinates of a load, and so
    where its witnesses are planted.  A kernel or a loop that the knob
    leaves alone there keeps its code (``merged_flat_packets_offered``),
    and the knob can change a config beyond these (the packed store)."""
    flatten = _as_sequence(config.get("flatten_loops"))
    widths = _as_sequence(config.get("cute_vector_widths"))
    sized = set(config_spec.block_sizes.valid_block_ids())
    for access, block in _flat_row_loads(config_spec):
        strides = access.subscript_strides
        if (
            block not in sized
            or len(strides) < 2
            or not all(type(stride) is int for stride in strides)
        ):
            continue
        extent = config_spec.block_sizes.block_id_lookup(block).size_hint
        width = config_spec.cute_vector_widths.config_get(widths, block, 1)
        spec = next(
            spec for spec in config_spec.flatten_loops if spec.block_ids[-1] == block
        )
        if (
            config_spec.flatten_loops.config_get(flatten, spec.block_id, False) is True
            and isinstance(width, int)
            and width >= 2
            and type(extent) is int
            and extent % width
            and strides[-2] == extent * strides[-1]
        ):
            return True
    return False


def realigned_load_lanes(config_spec: ConfigSpec) -> dict[int, int]:
    """For each block whose tile loads rows that start off a full packet's
    boundary, the fewest vector lanes the packet helper shifts: the tile
    is the subscript of a row load (``_row_loads``) along the stride-1
    dimension of a tensor whose strides are static and not all a multiple
    of the sixteen-byte packet.  The lanes are those of the eight-byte
    packet, the narrowest ``realigned_packet_load`` shifts (rows that all
    start on a boundary of those lanes are realigned from wider ones on).
    This is where the seed of the full packet is placed; the knob also
    acts on rows that start on a packet boundary and off a boundary of
    wider lanes (``_realigns_a_packet_load``).
    """
    lanes: dict[int, int] = {}
    for access, block in _row_loads(config_spec):
        strides = access.subscript_strides
        dtype = access.dtype
        assert dtype is not None
        packet = REALIGNED_PACKET_BYTES[-1] // dtype.itemsize
        if (
            all(type(stride) is int for stride in strides)
            and any(stride % packet for stride in strides if stride != 1)
            and _reads_along(access, block) == [True]
        ):
            least = REALIGNED_PACKET_BYTES[0] // dtype.itemsize
            lanes[block] = min(least, lanes.get(block, least))
    return lanes


def _realigns_a_packet_load(
    config_spec: ConfigSpec, config: Mapping[str, object]
) -> bool:
    """Whether ``config`` gives some tile that loads rows (``_row_loads``,
    along the stride-1 dimension of a tensor with static strides) vector
    lanes of a packet ``cute_realign_packet_loads`` realigns that some row
    stride is no multiple of: where the knob changes the code of a tile's
    rows (a copied row's loads are realigned too and are not counted
    here).  The lane
    loop guards a fragment's alignment by its lanes, so sixteen bf16 lanes
    (two packets) also leave rows 1016 elements apart to the knob, which
    start on a packet boundary and not on the lanes'."""
    for access, block in _row_loads(config_spec):
        strides = access.subscript_strides
        dtype = access.dtype
        assert dtype is not None
        lanes = _cute_tile_vector_lanes(config_spec, config, block)
        if (
            lanes >= REALIGNED_PACKET_BYTES[0] // dtype.itemsize
            and all(type(stride) is int for stride in strides)
            and any(stride % lanes for stride in strides if stride != 1)
            and _reads_along(access, block) == [True]
        ):
            return True
    return False


def _stores_a_splittable_packet(
    config_spec: ConfigSpec, config: Mapping[str, object]
) -> bool:
    """Whether ``config`` gives some device loop lanes whose store packets
    ``cute_store_packet_tiers`` can split
    (``_splittable_store_tier_blocks``); the knob reads off otherwise."""
    return bool(_splittable_store_tier_blocks(config_spec, config))


def _rolls_a_byte_packet_row(
    config_spec: ConfigSpec, config: Mapping[str, object]
) -> bool:
    """Whether ``config`` runs one of the reductions along a bool row
    (``cute_bool_byte_packet_blocks``) in lanes of a width one packed integer
    holds (``_CUTE_BYTE_PACKET_WIDTHS``): where ``cute_bool_byte_packets``
    takes effect.  The width is the one the lanes take with the fitted
    threads (``_CuteReductionPlan.rolled_width`` of a looped reduction,
    ``row_width`` of a persistent row without a ``reduction_loops`` slot),
    not the requested ``cute_vector_widths`` entry: lanes of one element,
    where the threads cover the chunk or the width does not divide each
    thread's elements, load no packet."""
    blocks = config_spec.cute_bool_byte_packet_blocks
    return any(
        plan.block_id in blocks
        and (
            plan.rolled_width in _CUTE_BYTE_PACKET_WIDTHS
            or plan.row_width in _CUTE_BYTE_PACKET_WIDTHS
        )
        for plan in _cute_reduction_plans(config_spec, config)
    )


def _cute_tile_lane_loop(
    config_spec: ConfigSpec, config: Mapping[str, object], block_id: int
) -> int:
    """The lanes per thread of the per-thread lane loop the tile axis
    ``block_id`` gets under the normalized ``config``, 0 where it gets none:
    an explicit thread count below its static block size that divides it
    (the condition ``PerThreadNDTileStrategy`` allocates a lane variable on)
    walks ``block size / threads`` lanes per thread."""
    nt = config_spec.num_threads.config_get(
        cast("list[int]", config.get("num_threads", []) or []), block_id, 0
    )
    bs = config_spec.block_sizes.config_get(
        cast("list[int]", config.get("block_sizes", []) or []), block_id, 1
    )
    if isinstance(nt, int) and isinstance(bs, int) and 0 < nt < bs and bs % nt == 0:
        return bs // nt
    return 0


def _cute_tile_lane_loops(
    config_spec: ConfigSpec, config: Mapping[str, object]
) -> list[int]:
    """The lanes of each per-thread lane loop the tile axes of the normalized
    ``config`` get (``_cute_tile_lane_loop``), of the grid or of a device
    loop."""
    return [
        lanes
        for block_id in config_spec.num_threads.valid_block_ids()
        if (lanes := _cute_tile_lane_loop(config_spec, config, block_id))
    ]


def _cute_config_forms_lane_loop(
    config_spec: ConfigSpec, config: Mapping[str, object]
) -> bool:
    """Whether some axis of the normalized ``config`` gets a per-thread
    lane loop the unroll may take: a tile axis (``_cute_tile_lane_loops``)
    or a reduction (``_cute_reduction_plans``)."""
    return bool(_cute_tile_lane_loops(config_spec, config)) or any(
        plan.lane_loop for plan in _cute_reduction_plans(config_spec, config)
    )


def _cute_carry_row_lane_unroll(
    config_spec: ConfigSpec, config: Mapping[str, object], unroll: int
) -> int:
    """The ``cute_lane_unroll`` value that compiles what ``unroll`` does on
    a row under a device loop (``cute_lane_carry_row``) whose reduction
    forms no lane loop of its own in the normalized ``config`` (a vector
    row, a thread per element); ``unroll`` anywhere else.

    The lane loops are then those of the tile axes
    (``_cute_tile_lane_loops``): the rows of the device loop's tile on one
    thread (``lane_loops/tile_trips.py``), the grid tile's.  The unroll
    takes, per loop, the largest factor within the knob that divides the
    loop's lanes (``unroll_lane_loads._unroll_factor``), so a larger value
    compiles the same code: 16 on a tile of two rows is 2.  The structure
    that opens the knob to the search at every extent
    (``cute_flat_fields``) would otherwise time those duplicates.
    """
    lanes = _cute_tile_lane_loops(config_spec, config)
    if (
        not lanes
        or cute_lane_carry_row(config_spec) is None
        or any(plan.lane_loop for plan in _cute_reduction_plans(config_spec, config))
    ):
        return unroll
    return max(
        choice
        for choice in _CUTE_LANE_UNROLL_CHOICES
        if choice <= unroll and any(count % choice == 0 for count in lanes)
    )


class _CuteReductionPlan(NamedTuple):
    """How one reduction of a normalized config runs (``_cute_reduction_plans``)."""

    block_id: int
    # A persistent row ``cute_unpadded_rows`` runs unpadded.
    unpadded: bool
    # A row of that layout whose threads the fit trimmed, which the emitter
    # refuses (``_unpadded_lanes``).
    trimmed: bool
    # A lane loop some ``cute_lane_unroll`` factor unrolls.
    lane_loop: bool
    # The vector width of a looped reduction's lanes (``looped_reduction_lanes``),
    # 1 for a persistent row.
    rolled_width: int
    # The threads the reduction runs on: the requested count once the budget,
    # the lane tiling and the one-warp rule of a lane-loop row have lowered it.
    threads: int
    # The vector width of a persistent row without a ``reduction_loops`` slot
    # whose lanes are whole vectors (a constexpr loop: one vector per thread,
    # unpadded or not, or several), 1 for scalar lanes and for a row with a
    # slot, rolled or not.
    row_width: int
    # The packets that a thread takes in a round of a row that is scanned in packets
    # (``plan_packet_scan``), 0 for every other reduction.
    scan_packets: int


def _cute_reduction_plans(
    config_spec: ConfigSpec, config: Mapping[str, object]
) -> list[_CuteReductionPlan]:
    """The reductions of the normalized ``config`` that have a
    ``num_threads`` entry, in block order, as their strategies plan them.

    * Threads: a thread per element (of the loop chunk when rolled) in a
      power of two, at most the CTA's budget and a warp for argmin/argmax,
      or the config's smaller ``num_threads`` entry; then halved to fit
      beside the tile axes' threads and the reductions before it
      (``fit_reduction_threads``, and ``fit_rolled_threads`` for a rolled row
      that a reduction reduces).
    * Unpadded: under ``cute_unpadded_rows``, a persistent row whose static
      extent (``cute_static_reduction_extents``) is not a power of two and
      that no ``hl.reduce`` reduces (``cute_user_reduce_block_ids``), when
      the requested threads, kept whole by the fit, cover it in whole warps
      of one vector each (``unpadded_row_layout``; ``plan_unpadded_extent``
      and ``_unpadded_lanes`` check the same).  Its lanes are the vector's
      elements, a constexpr loop.  The emitter takes a row of that layout
      unpadded before the fit and refuses it when the fit trimmed its
      threads; such a row is ``trimmed``, and normalization turns the knob
      off (``_normalize_cute_lane_knobs``).
    * Lane loop: a looped reduction walks ``looped_reduction_lanes``; a
      persistent row its threads do not cover walks its padded extent in
      synthetic lanes (``synthetic_reduction_lanes``; a masked row only the
      lanes that hold an element, which the knob rounds up to its multiple),
      on one warp unless one vector per thread covers the row, whose lanes are
      then the vector's elements, or its threads hold the row as several
      whole vectors that one warp would not (a constexpr loop).  It counts only with an even number of
      lanes, the ones an unroll factor divides (``_unrollable_lanes``).

    The fit multiplies the threads of every tile and reduction, where the
    code generator leaves out reductions in exclusive branches and gives a
    kernel of several roots the per-axis maximum of their launches; there
    the model can count lanes the code does not form, and the knob is kept
    where no loop takes it (the knob-off code is then generated,
    ``LaneUnrollNotApplied``).  A full slice that runs on another block's
    threads (``plan_axis_partner``) is modeled on its own threads, which can
    miss its lanes: the emitter refuses an unpadded row there
    (``_unpadded_lanes``).  The search never meets it, as it opens
    ``cute_unpadded_rows`` only on a lone row, persistent or rollable
    (``cute_lone_row_reduction``), and on the one row under a device loop
    (``cute_lane_carry_row``), which have no other block to run on.  Nor
    does the model know a resident reduction (``supports_resident_threads``),
    whose row the emitter runs unpadded on the threads that tile it in whole
    lanes, with the knob or without (``plan_unpadded_extent``,
    ``resident_row_layout``).
    """
    nt_list = cast("list[int]", config.get("num_threads", []) or [])
    rl_list = cast("list[int | None]", config.get("reduction_loops", []) or [])
    vw_list = cast("list[int]", config.get("cute_vector_widths", []) or [])
    unpadded_rows = config.get("cute_unpadded_rows") is True
    # The budget is CuTe's (``CuteBackend.max_reduction_threads``): never None.
    budget = cast("int", config_spec.max_reduction_threads)
    others = _thread_count(
        _tile_axis_threads(config_spec, config, _reduction_axis_block_ids(config_spec))
    )
    rolled = config_spec.reduction_loops.valid_block_ids()
    reduced = config_spec.reduced_block_ids()
    plans: list[_CuteReductionPlan] = []
    for block_id in sorted(config_spec.reduction_block_ids):
        if block_id not in config_spec.num_threads.valid_block_ids():
            continue
        size = config_spec.num_threads.block_id_lookup(block_id).size_hint
        chunk = (
            config_spec.reduction_loops.config_get(rl_list, block_id, None)
            if block_id in rolled
            else None
        )
        limit = (
            WARP_THREADS
            if block_id in config_spec.cute_indexed_reduction_block_ids
            else budget
        )
        threads = next_power_of_2(min(size if chunk is None else chunk, limit))
        requested = config_spec.num_threads.config_get(nt_list, block_id, 0)
        if isinstance(requested, int) and 0 < requested < threads:
            threads = requested
        fit = functools.partial(fit_reduction_threads, other_threads=others)
        threads = (
            fit(threads)
            if chunk is None or block_id not in reduced
            else fit_rolled_threads(threads, fit)
        )
        vec = config_spec.cute_vector_widths.config_get(vw_list, block_id, 1)
        vec = vec if isinstance(vec, int) else 1
        masked = size & (size - 1) != 0
        extent = config_spec.cute_static_reduction_extents.get(block_id)
        exact = (
            unpadded_rows
            and chunk is None
            and extent is not None
            and extent & (extent - 1) != 0
            and block_id not in config_spec.cute_user_reduce_block_ids
            and unpadded_row_layout(requested, vec, extent)
        )
        unpadded = exact and threads == requested
        lane_loop = False
        rolled_width = 1
        row_width = vec if unpadded else 1
        scan_packets = 0
        packets = config.get("cute_lane_unroll", 1)
        if chunk is not None:
            lanes, rolled_width = looped_reduction_lanes(chunk, threads, vec)
            lane_loop = _unrollable_lanes(lanes)
        elif not unpadded and (
            scan := plan_packet_scan(
                config_spec, block_id, threads, vec, cast("int", packets)
            )
        ):
            threads, row_width, scan_packets, _rounds = scan
        elif (
            not unpadded
            and threads == requested
            and (
                cute_config_forms_unrolled_masked_row(
                    config_spec, config, block_id, budget // others
                )
                or cute_config_forms_slice_packets(
                    config_spec, config, block_id, budget // others
                )
            )
        ):
            # Its requested threads hold their lanes in one constexpr loop
            # (``cute_config_forms_unrolled_masked_row``), vectors at V > 1,
            # or the packets of a slice (``cute_config_forms_slice_packets``).
            row_width = vec
        elif (
            not unpadded
            and (lanes := synthetic_reduction_lanes(threads, size)) is not None
        ):
            # A power-of-two row is unmasked: one vector per thread covers
            # it when its lanes are the vector's elements.
            vector = vec > 1 and not masked
            # The rules ``plan_synthetic_lanes`` applies to such a row,
            # through the helpers it calls: threads whose lanes do not tile
            # the padded row drop to a power of two (``tiled_row_threads``);
            # the row then runs on one warp unless one vector per thread
            # covers it or its threads hold it as several whole vectors that
            # one warp would not; lanes that are whole vectors form a constexpr loop
            # (``whole_vector_lanes``); and a masked row walks only its live
            # lanes, unless the knob rounds them up to its multiple
            # (``masked_row_lanes``).  The code also keeps every lane of a
            # resident row and of a row an ``hl.reduce`` reduces (whose
            # ``other`` fills the padded slots), keeps a multi-warp register
            # tile's or a partner's threads, walks the row of a scan
            # (``_block_is_scanned``; ``cute_scanned_block_ids`` records it),
            # of a register tile or of a partner in scalar lanes rather than
            # several vectors per thread, and walks a symbolic row whole.  No
            # config records the others, so there the knob can be kept
            # without a loop that takes it (``LaneUnrollNotApplied``), or
            # reset: the scalar lanes of a resident row, a register tile's
            # row or a partner's at such a V then run without it, as at V = 1
            # without the knob.  Several vectors per thread hold packets only
            # where every value on the row fits one (``fits_row_packets``),
            # and at most ``MAX_VECTOR_ROW_LANES`` lanes of them
            # (``whole_vector_lanes``); a row they do not fit keeps its scalar
            # lanes, which the knob takes.
            if (tiled := tiled_row_threads(threads, size)) != threads:
                threads = tiled
                lanes = cast("int", synthetic_reduction_lanes(threads, size))
            if not (vector and lanes == vec):
                if threads > WARP_THREADS and not (
                    # Several whole vectors a thread keep their warps where
                    # one warp would not hold the row as whole vectors
                    # (``multiwarp_chunked_row``).
                    vector
                    and threads % WARP_THREADS == 0
                    and whole_vector_lanes(lanes, vec)
                    and not whole_vector_lanes(
                        synthetic_reduction_lanes(WARP_THREADS, size), vec
                    )
                    and block_id not in config_spec.cute_scanned_block_ids
                    and fits_row_packets(
                        config_spec.cute_row_itemsizes.get(block_id),
                        vec,
                        config_spec.target_device_capability,
                    )
                ):
                    threads = WARP_THREADS
                    lanes = cast("int", synthetic_reduction_lanes(threads, size))
                if not (
                    vector
                    and whole_vector_lanes(lanes, vec)
                    and (
                        lanes == vec
                        or block_id not in config_spec.cute_scanned_block_ids
                        and fits_row_packets(
                            config_spec.cute_row_itemsizes.get(block_id),
                            vec,
                            config_spec.target_device_capability,
                        )
                    )
                ):
                    # A masked row walks fewer lanes (``masked_row_lanes``),
                    # but only a knob's lane loop is read here, and under the
                    # knob that count is even, as the padded one is: both
                    # form a lane loop.
                    lane_loop = _unrollable_lanes(lanes)
                else:
                    row_width = vec
            else:
                row_width = vec
        plans.append(
            _CuteReductionPlan(
                block_id,
                unpadded,
                exact and not unpadded,
                lane_loop,
                rolled_width,
                threads,
                1 if block_id in rolled else row_width,
                scan_packets,
            )
        )
        others *= threads
    return plans


def _unrollable_lanes(lanes: int) -> bool:
    """Whether some ``cute_lane_unroll`` factor unrolls a loop of ``lanes``
    lanes: the factors are powers of two that divide the lane count
    (``unroll_lane_loads._unroll_factor``), so an odd count takes none."""
    return lanes > 1 and lanes % 2 == 0


def _normalize_cute_unpadded_rows(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """``cute_unpadded_rows`` is a boolean; whether some row runs unpadded is
    decided once the reduction loops and threads are final
    (``_normalize_cute_lane_knobs``)."""
    key = "cute_unpadded_rows"
    if key not in config:
        return
    if type(config[key]) is not bool:
        if not fix_invalid:
            raise InvalidConfig(f"{key} must be a boolean")
        config[key] = False


def _normalize_cute_register_chain(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    key = "cute_register_chain"
    if key not in config:
        return
    value = config[key]
    supported = (
        bool(config_spec.matmul_facts)
        and config_spec.target_device_capability is not None
        and config_spec.target_device_capability[0] >= 8
    )
    if type(value) is not bool or (value and not supported):
        if fix_invalid:
            config[key] = False
        else:
            raise InvalidConfig(
                "cute_register_chain requires a boolean, matrix contractions, "
                "and CUDA compute capability >= 8.0"
            )


def _normalize_cute_simt_mma(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    from ..simt_gemm import SIMT_MMA_K_GROUPS
    from ..simt_gemm import SIMT_MMA_K_GROUPS_KEY
    from ..simt_gemm import simt_mma_layouts

    key = "cute_simt_mma"
    if key in config:
        value = config[key]
        if type(value) is not bool or (value and not config_spec.cute_simt_mma_enabled):
            if fix_invalid:
                config[key] = False
            else:
                raise InvalidConfig(
                    "cute_simt_mma requires a boolean and an fp32 matrix contraction"
                )
    # The layout is inert while the GEMM is off (a flat field keeps its
    # default there, and the strict coverage round trip must stay the
    # identity); only an unknown value is invalid.
    for option, choices in (
        (
            "cute_simt_mma_layout",
            simt_mma_layouts(config_spec.target_device_capability),
        ),
        (SIMT_MMA_K_GROUPS_KEY, SIMT_MMA_K_GROUPS),
    ):
        # (By type as well: 2.0 and True are equal to choices.)
        value = config.get(option, choices[0])
        if type(value) is not type(choices[0]) or value not in choices:
            if not fix_invalid:
                raise InvalidConfig(f"{option} must be one of {choices}")
            config[option] = choices[0]


def _normalize_cute_proven_bounds(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    key = "cute_proven_bounds"
    if not config_spec.cute_proven_bounds_enabled:
        if key in config and not fix_invalid:
            raise InvalidConfig(
                "cute_proven_bounds requires exact CuTe launch and tensor facts"
            )
        config.pop(key, None)
        return
    value = config.setdefault(key, False)
    if not isinstance(value, bool):
        if fix_invalid:
            config[key] = False
        else:
            raise InvalidConfig(f"{key} must be a boolean, got {value!r}")


def _normalize_cute_affine_scan(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    fragment = config_spec.cute_affine_scan_schedule
    if fragment is None:
        if CUTE_AFFINE_SCAN_SCHEDULE_KEY in config and not fix_invalid:
            raise InvalidConfig(
                "CuTe affine scan schedule requires a compatible affine scan"
            )
        config.pop(CUTE_AFFINE_SCAN_SCHEDULE_KEY, None)
        return

    value = config.setdefault(CUTE_AFFINE_SCAN_SCHEDULE_KEY, fragment.default())
    if type(value) is not str or value not in fragment.choices:
        if fix_invalid:
            config[CUTE_AFFINE_SCAN_SCHEDULE_KEY] = fragment.default()
        else:
            raise InvalidConfig(
                f"{CUTE_AFFINE_SCAN_SCHEDULE_KEY} must be one of "
                f"{fragment.choices!r}, got {value!r}"
            )


def _normalize_cute_rng_packet(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    key = "cute_rng_packet"
    value = config.get(key, False)
    if not config_spec.cute_rng_packet_enabled or type(value) is not bool:
        if key in config and not fix_invalid:
            raise InvalidConfig(
                "cute_rng_packet requires the philox4 stream and a boolean"
            )
        config.pop(key, None)
        return
    config.setdefault(key, False)


def _normalize_cute_atomic_add_slots(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    key = ATOMIC_ADD_SLOTS_KEY
    value = config.get(key, 0)
    problem = None
    if type(value) is not int or value not in ATOMIC_ADD_SLOTS_CHOICES:
        problem = f"{key} must be 0, 2, 4 or 8, got {value!r}"
    elif value and not config_spec.cute_atomic_add_slots_enabled:
        problem = (
            f"{key} requires a tensor, not of fp16, that the kernel only updates "
            "with relaxed atomic adds, at loaded indices that can repeat, and that is "
            "proven not to alias the kernel's other tensors, in a kernel without a "
            "matmul, hl.barrier(), an atomic "
            "that is not relaxed, asm not declared pure, an access through a stack "
            "tensor or a remote copy or barrier"
        )
    if problem is not None and not fix_invalid:
        raise InvalidConfig(problem)
    if problem is not None or value == 0:
        config.pop(key, None)


def _normalize_cute_packet_prefetch(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    key = "cute_packet_prefetch"
    value = config.get(key, 0)
    if type(value) is not int or value not in (0, 2, 4, 8):
        if not fix_invalid:
            raise InvalidConfig(f"{key} must be 0, 2, 4, or 8, got {value!r}")
        config.pop(key, None)
        return
    if value == 0:
        config.pop(key, None)
        return
    if (
        not config_spec.cute_packet_prefetch_enabled
        or not config_spec.cute_proven_bounds_enabled
        or config.get("cute_proven_bounds") is not True
    ):
        if not fix_invalid:
            raise InvalidConfig(
                "cute_packet_prefetch requires pointwise facts and cute_proven_bounds"
            )
        config.pop(key, None)


def _normalize_cute_topk(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    for key, choices in config_spec.cute_topk_choices.items():
        if not config_spec.cute_topk_search_enabled:
            if key in config and not fix_invalid:
                raise InvalidConfig(f"{key} requires a compatible top-k root")
            config.pop(key, None)
            continue
        value = config.setdefault(key, choices[0])
        if type(value) is not type(choices[0]) or value not in choices:
            if fix_invalid:
                config[key] = choices[0]
            else:
                raise InvalidConfig(f"{key} must be one of {choices!r}, got {value!r}")
    if config_spec.cute_topk_search_enabled:
        lanes = cast("int", config["cute_topk_lanes_per_row"])
        rows = cast("int", config["cute_topk_rows_per_block"])
        if lanes * rows > 1024:
            if fix_invalid:
                config["cute_topk_rows_per_block"] = 1024 // lanes
            else:
                raise InvalidConfig(
                    "cute_topk_lanes_per_row * cute_topk_rows_per_block "
                    "must not exceed 1024 threads"
                )

    key = "cute_topk_coarse_keys"
    value = config.get(key, False)
    if value is False:
        config.pop(key, None)
    elif not (
        value is True
        and config_spec.cute_topk_search_enabled
        and config_spec.cute_topk_coarse_keys_available
        and config.get("cute_topk_selection_layout") == "distributed"
        and config.get("cute_topk_key_dtype") == "int64"
    ):
        if fix_invalid:
            config.pop(key, None)
        else:
            raise InvalidConfig(
                f"{key} requires a complete FP32 distributed Int64-key selection"
            )

    key = "cute_topk_key_recovery"
    value = config.get(key, "direct")
    if value == "direct":
        config.pop(key, None)
    elif value != "packed" or config.get("cute_topk_coarse_keys") is not True:
        if fix_invalid:
            config.pop(key, None)
        else:
            raise InvalidConfig(
                f"{key} requires an enabled coarse-key selection and direct/packed mode"
            )


def _normalize_cute_mxfp8_root_lowering(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    """Collapse source-only choices for the proved complete native root.

    This proof covers every operation in the root. The native planner
    (SM100 ``plan_mxfp8``, or an SM120 plan whose proof set
    ``cute_sm120_block_scaled_available``) either replaces it completely or
    rejects compilation; it never falls back to the displaced lowering when
    cute_scaled_mma is selected. Scalar configurations retain their entire
    independent search space.
    """
    capability = config_spec.target_device_capability
    sm120_available = config_spec.cute_sm120_block_scaled_available
    # A native-only SM120 kernel's pid_type is repaired to flat (or rejected), and an explicit cute_scaled_mma
    # checked, first, so that the knobs collapse in the same pass and a second normalization changes nothing.
    pid_type = sm120_native_only_pid_type(
        config,
        cast("str", config.get("pid_type", config_spec.allowed_pid_types[0])),
        capability=capability,
        sm120_available=sm120_available,
        sm120_native_only=config_spec.cute_sm120_block_scaled_native_only,
        fix_invalid=fix_invalid,
    )
    check_sm120_scaled_mma(
        config,
        pid_type,
        capability=capability,
        sm120_available=sm120_available,
        sm120_native_only=config_spec.cute_sm120_block_scaled_native_only,
        fix_invalid=fix_invalid,
    )
    if (
        capability is None
        or not (
            (capability[0] == 10 and config_spec.cute_mxfp8_mma_available)
            or (capability[0] == 12 and sm120_available)
        )
        # An omitted key takes the normalized default (``default_scaled_mma``).
        or config.get(
            "cute_scaled_mma",
            default_scaled_mma(capability, sm120_available, pid_type),
        )
        is not True
        or pid_type != "flat"
    ):
        return
    key = config_spec.cute_mxfp8_partition_key
    if key is not None and (type(config.get(key)) is not int or config.get(key) != 1):
        raise InvalidConfig(f"native complete MXFP8 reduction requires {key}=1")
    # ``cute_pdl`` is not source-only for the SM120 W4A8 plan: it launches the plan's GEMM as a programmatic
    # dependent of its pre-pass (``w4a8_sm120.plan_w4a8_sm120``).
    kept = (
        {"cute_pdl"}
        if capability[0] == 12 and config_spec.cute_sm120_w4a8_shape is not None
        else set()
    )
    _collapse_to_defaults(
        config_spec, config, _CUTE_MXFP8_ROOT_LOWERING_KEYS.intersection(config) - kept
    )


def _normalize_kv_attention_root_lowering(
    config_spec: ConfigSpec, config: dict[str, object]
) -> None:
    """Collapse the displaced lowering's choices for a proved KV-cache attention root: the plan replaces the
    whole root (``plan_nvfp4_attention_sm120``, ``plan_bf16_kv_attention``), so they would only multiply
    configs that run one kernel."""
    if (
        config_spec.cute_nvfp4_attention_available
        or config_spec.cute_bf16_kv_attention_available
    ):
        _collapse_to_defaults(
            config_spec,
            config,
            _KV_ATTENTION_ROOT_LOWERING_KEYS.intersection(config),
        )


def _collapse_to_defaults(
    config_spec: ConfigSpec, config: dict[str, object], keys: Iterable[str]
) -> None:
    """Set ``keys`` of ``config`` to their defaults (drop those without a field); user tunables stay."""
    fields = config_spec._flat_fields()
    for key in keys:
        if key in config_spec.user_defined_tunables:
            continue
        field = fields.get(key)
        if field is None:
            config.pop(key)
        else:
            config[key] = field._flat_config(
                config_spec, lambda fragment: fragment.default()
            )


def _drop_inert_workspace_knobs(config: Config) -> None:
    """The split-K workspace schedule is a seeded search alternative; the
    public default is the plain kernel, without the schedule's inert
    stage and partition knobs (flat search still represents them), so a
    GEMM's default does not depend on whether its operands admit the
    schedule's proof."""
    if config.config.get(SPLIT_K_WORKSPACE_KEY, False) is False:
        for key in (
            SPLIT_K_WORKSPACE_KEY,
            SPLIT_K_STAGES_KEY,
            SPLIT_K_PARTITIONS_KEY,
            SPLIT_K_ATOMIC_EPILOGUE_KEY,
            SPLIT_K_PARTIALS_KEY,
        ):
            config.config.pop(key, None)
    # Likewise the ragged-K grouped GEMM: seeded, never the plain default.
    if config.config.get(RAGGED_K_KEY, False) is False:
        for key in RAGGED_K_CONFIG_KEYS:
            config.config.pop(key, None)
    if config.config.get(RAGGED_K_SM100_MODE_KEY, "off") == "off":
        for key in RAGGED_K_SM100_CONFIG_KEYS:
            config.config.pop(key, None)


def normalize_entry(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    enter_loop_configs(config_spec, config, fix_invalid=fix_invalid)
    if config.get(LOOP_CONFIGS_KEY) is not None:
        return
    _normalize_cute_mxfp8_root_lowering(config_spec, config, fix_invalid=fix_invalid)
    _normalize_kv_attention_root_lowering(config_spec, config)
    enter_companion_config(config_spec, config)
    if CUTE_COMPILER_PIPELINE_KEY in config:
        _normalize_enum_fragment(
            config,
            CUTE_COMPILER_PIPELINE_KEY,
            _COMPILER_PIPELINE_FRAGMENT,
            fix_invalid=fix_invalid,
        )

    if config.get("cute_fragment_producer_cache") is True and (
        config.get("cute_fragment_register_loads") is True
        or config.get("cute_fragment_warp_results") is True
    ):
        raise InvalidConfig(
            "shared producer caching cannot consume lane-private fragment storage"
        )
    if (
        config.get("cute_fragment_warp_results") is True
        and config.get("cute_fragment_register_loads") is True
    ):
        # These modes assign different physical owners to the same logical
        # element. Even repair-mode search must reject, not silently pick
        # one storage policy and benchmark a different configuration.
        raise InvalidConfig(
            "cute_fragment_warp_results and cute_fragment_register_loads "
            "have incompatible physical ownership"
        )


def _require_family_enabled(
    config_spec: ConfigSpec,
    config: dict[str, object],
    keys: Sequence[str],
    enabled: bool,
    reason: str,
    *,
    fix_invalid: bool,
) -> None:
    """Drop (repair) or reject a family's keys when its emitter is not admitted."""
    for key in keys:
        if key in config and not enabled and config_spec.supports_config_key(key):
            if fix_invalid:
                config.pop(key)
            else:
                raise InvalidConfig(f"{key} is available only for {reason}")


def normalize_family_gates(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    # Row and selection families need the inferred pipeline before the generic
    # defaults pass. The legacy spelling has already been translated here.
    if (pipeline := config_spec.cross_loop_pipeline) is not None:
        config.setdefault("cross_loop_pipeline", pipeline.default())
    normalize_value_metadata_options(config_spec, config, fix_invalid=fix_invalid)
    for keys, enabled, reason in (
        (
            (CUTE_CHUNK_RECURRENCE_DV_PARTITIONS_KEY,),
            config_spec.cute_chunk_recurrence_dv_partitions is not None,
            "matched BT16 chunk-recurrence kernels",
        ),
        (
            (CUTE_CHUNK_RECURRENCE_REGISTER_CAP_KEY,),
            config_spec.cute_chunk_recurrence_register_cap is not None,
            "matched BT16 chunk-recurrence kernels",
        ),
        (
            (CUTE_GDN_RECURRENCE_STAGES_KEY,),
            config_spec.cute_gdn_recurrence_stages is not None,
            "matched gated-delta-rule chunk-recurrence kernels",
        ),
        (
            (CUTE_GDN_RECURRENCE_EPILOGUE_WARPS_KEY,),
            config_spec.cute_gdn_recurrence_epilogue_warps is not None,
            "matched gated-delta-rule chunk-recurrence kernels",
        ),
        (
            (CUTE_GDN_RECURRENCE_TOKEN_GROUPS_KEY,),
            config_spec.cute_gdn_recurrence_token_groups is not None,
            "matched gated-delta-rule chunk-recurrence kernels",
        ),
        (
            (CUTE_GDN_RECURRENCE_MMA_M_KEY,),
            config_spec.cute_gdn_recurrence_mma_m is not None,
            "matched gated-delta-rule chunk-recurrence kernels",
        ),
        (
            RSB_KEYS,
            config_spec.cute_register_subblocks is not None,
            "roots the register sub-block family admits",
        ),
        (
            MMA_DAG_KEYS,
            config_spec.cute_mma_dag is not None,
            "matched warp-MMA state recurrence kernels",
        ),
        (
            (CUTE_CHUNK_PREPARE_SCHEDULE_KEY,),
            config_spec.cute_chunk_prepare_schedule is not None,
            "matched BT16 chunk-prepare kernels",
        ),
    ):
        _require_family_enabled(
            config_spec, config, keys, enabled, reason, fix_invalid=fix_invalid
        )

    if (
        FLASH_KV_STAGE_KEY in config
        and not config_spec.cute_flash_search_enabled
        and not config_spec.cute_flash_gated_search_enabled
        and config_spec.supports_config_key(FLASH_KV_STAGE_KEY)
    ):
        # The KV ring depth has no consumer on the scalar path. A config
        # pinned from a flash autotune must still run when the surface is
        # off (another sequence length, ``HELION_CUTE_FLASH=0``, a GPU
        # without tcgen05), so the key is dropped rather than rejected;
        # the flash surfaces validate their own values.
        config.pop(FLASH_KV_STAGE_KEY)
    from ..cute_flash_gated import FLASH_GATE_WARPGROUPS_KEY

    if (
        FLASH_GATE_WARPGROUPS_KEY in config
        and not config_spec.cute_flash_gated_search_enabled
    ):
        # Same rule for the gate warpgroup count: only the gated body reads it.
        config.pop(FLASH_GATE_WARPGROUPS_KEY)
    if (
        "cute_flash_gated_row_warps" in config
        and not config_spec.cute_flash_gated_search_enabled
    ):
        # ... and for the gated row programs' warp count.
        config.pop("cute_flash_gated_row_warps")


def normalize_knobs(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    from ..selection_handoff import normalize as normalize_selection_handoff

    normalize_cluster_schedule(
        config,
        available=config_spec.cute_split_k_cluster_facts is not None,
        fix_invalid=fix_invalid,
    )
    validate_cluster_config(config_spec, config, fix_invalid=fix_invalid)
    normalize_cluster_finalizer(
        config,
        available=config_spec.cute_split_k_cluster_facts is not None,
        fix_invalid=fix_invalid,
    )
    normalize_workspace_config(
        config,
        available=config_spec.cute_split_k_workspace_available,
        fix_invalid=fix_invalid,
        partition_choices=config_spec.cute_split_k_partition_choices,
        atomic_epilogue_available=config_spec.cute_split_k_atomic_epilogue_available,
        partials_available=config_spec.cute_split_k_partials_available,
        tile_n_choices=workspace_tile_n_choices_of(config_spec),
    )
    normalize_ragged_k_config(
        config,
        facts=ragged_k_facts_of(config_spec),
        fix_invalid=fix_invalid,
        refusal=config_spec.cute_ragged_k_gemm_refusal,
    )
    normalize_companion_config(
        config,
        state=companion_state_of(config_spec),
        fix_invalid=fix_invalid,
    )
    normalize_grouped_rna_config(
        config,
        available_k=config_spec.cute_grouped_rna_k_choices,
        rn_two_stage_ctas=config_spec.cute_grouped_rn_two_stage_ctas,
        block_prefix_recipes=config_spec.cute_grouped_block_prefix_recipes,
        warp_raw_available=config_spec.cute_grouped_warp_tf32_available,
        wrapped_descriptors_available=config_spec.cute_grouped_wrapped_descriptors_available,
        fix_invalid=fix_invalid,
    )
    surface.prepare_normalization(config_spec.tcgen05, config, fix_invalid=fix_invalid)
    _normalize_cute_reduction_schedule(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_reduction_local_tree(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_reduction_row_output(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_reduction_sequence(config_spec, config, fix_invalid=fix_invalid)
    _normalize_gated_boolean(
        config,
        "cute_warp_row_reductions",
        enabled=bool(config_spec.cute_warp_row_reduction_roots),
        requirement="a pure sum over the contiguous row axis of a multiroot program",
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        "cute_single_row_publication",
        enabled=bool(config_spec.cute_single_row_publication_roots),
        requirement="a full row sum followed by a single complete output sweep",
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        ORDERED_COLUMN_PAIRS_KEY,
        enabled=bool(config_spec.cute_ordered_column_sum_roots),
        requirement="a contiguous BF16 output with an ordered short FP32 slot reduction",
        fix_invalid=fix_invalid,
        fill=False,
    )
    if config.get(ORDERED_COLUMN_PAIRS_KEY) is False:
        config.pop(ORDERED_COLUMN_PAIRS_KEY)
    if config.get("cute_single_row_publication") is False:
        config.pop("cute_single_row_publication")
    _normalize_gated_boolean(
        config,
        "cute_parallel_row_sum",
        enabled=bool(config_spec.cute_single_row_publication_roots)
        and config.get("cute_single_row_publication") is True,
        requirement="a proved single-writer row publication",
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        "cute_packed_row_publication",
        enabled=config_spec.cute_packed_publication_pattern
        and bool(config_spec.cute_single_row_publication_roots)
        and config.get("cute_parallel_row_sum") is True
        and config_spec.target_device_capability is not None
        and config_spec.target_device_capability[0] == 10,
        requirement=(
            "a full-CTA BF16 row square-sum on SM100 and Settings.fp_contraction"
        ),
        fix_invalid=fix_invalid,
        fill=False,
    )
    if config.get("cute_packed_row_publication") is False:
        config.pop("cute_packed_row_publication")
    if config.get("cute_parallel_row_sum") is False:
        config.pop("cute_parallel_row_sum")
    _normalize_cute_host_paired_sum(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_fragment_register_lanes(
        config_spec, config, fix_invalid=fix_invalid
    )
    _normalize_fragment_option(
        config_spec, config, "cute_fragment_scan", fix_invalid=fix_invalid
    )
    _normalize_fragment_option(
        config_spec, config, "cute_fragment_reduction", fix_invalid=fix_invalid
    )
    _normalize_fragment_option(
        config_spec, config, "cute_fp32_dot", fix_invalid=fix_invalid
    )
    _normalize_fragment_option(
        config_spec, config, "cute_fragment_half_mma", fix_invalid=fix_invalid
    )
    if (
        config.get("cute_fragment_half_mma")
        and config_spec.cute_gathered_phase_search_lanes
    ):
        # Arbitrary ordinary launch layouts are still validated by codegen for
        # an explicit config. The search uses a witnessed common lane map and
        # varies its block extents; otherwise it spends compile time rejecting
        # nonuniform barriers and launches that drop some of a warp.
        lanes = config.get("num_threads")
        eligible = gathered_launch_compatible(config)
        if not eligible:
            if not fix_invalid:
                raise InvalidConfig(
                    "gathered fragment MMA requires an ordinary persistent barrier launch"
                )
            config.pop("cute_fragment_half_mma", None)
        elif fix_invalid and (
            not isinstance(lanes, (list, tuple))
            or tuple(lanes) not in config_spec.cute_gathered_phase_search_lanes
            or not gathered_launch_compatible(
                config,
                actual_threads=_fragment_threads(config),
                required_threads=GATHERED_SEED_THREADS,
            )
        ):
            config.pop("cute_fragment_half_mma", None)
    _normalize_fragment_option(
        config_spec, config, "cute_gathered_page_pipeline", fix_invalid=fix_invalid
    )
    _normalize_fragment_option(
        config_spec, config, "cute_gathered_page_stages", fix_invalid=fix_invalid
    )
    _normalize_fragment_option(
        config_spec, config, "cute_gathered_page_direct_store", fix_invalid=fix_invalid
    )
    _normalize_cute_fragment_threads(config_spec, config, fix_invalid=fix_invalid)
    _normalize_fragment_option(
        config_spec, config, "cute_fragment_producer_cache", fix_invalid=fix_invalid
    )
    _normalize_fragment_option(
        config_spec, config, "cute_fragment_warp_scan", fix_invalid=fix_invalid
    )
    _normalize_fragment_option(
        config_spec, config, "cute_fragment_topk_network", fix_invalid=fix_invalid
    )
    _normalize_fragment_option(
        config_spec, config, "cute_parallel_split_merge", fix_invalid=fix_invalid
    )
    _normalize_cute_fragment_cta_topk(config_spec, config, fix_invalid=fix_invalid)
    normalize_selection_handoff(config_spec, config, fix_invalid=fix_invalid)
    _normalize_fragment_option(
        config_spec, config, "cute_fragment_atomic_aggregation", fix_invalid=fix_invalid
    )
    _normalize_fragment_option(
        config_spec,
        config,
        "cute_fragment_integer_atomic_epochs",
        fix_invalid=fix_invalid,
    )
    _normalize_fragment_option(
        config_spec,
        config,
        "cute_fragment_local_atomic_registers",
        fix_invalid=fix_invalid,
    )
    _normalize_fragment_option(
        config_spec, config, "cute_integer_loop_reduction", fix_invalid=fix_invalid
    )
    _normalize_fragment_option(
        config_spec, config, "cute_fragment_register_snapshots", fix_invalid=fix_invalid
    )
    _normalize_fragment_option(
        config_spec,
        config,
        "cute_fragment_atomic_consumer_fusion",
        fix_invalid=fix_invalid,
    )
    _normalize_fragment_option(
        config_spec,
        config,
        "cute_fragment_pure_producer_regions",
        fix_invalid=fix_invalid,
    )
    _normalize_fragment_option(
        config_spec, config, "cute_fragment_packet_loads", fix_invalid=fix_invalid
    )
    _normalize_fragment_option(
        config_spec, config, "cute_fragment_padded_rows", fix_invalid=fix_invalid
    )
    _normalize_fragment_option(
        config_spec, config, "cute_fragment_unrolled_loops", fix_invalid=fix_invalid
    )
    _normalize_fragment_option(
        config_spec, config, "cute_fragment_vector_io", fix_invalid=fix_invalid
    )
    _normalize_fragment_option(
        config_spec, config, "cute_fragment_batched_loads", fix_invalid=fix_invalid
    )
    _normalize_cute_fragment_split_k(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_fragment_mma_rows(config_spec, config, fix_invalid=fix_invalid)
    _normalize_fragment_option(
        config_spec, config, "cute_fragment_slab_loads", fix_invalid=fix_invalid
    )
    _normalize_fragment_option(
        config_spec, config, "cute_fragment_row_carry", fix_invalid=fix_invalid
    )

    _normalize_fragment_option(
        config_spec, config, "cute_fragment_register_loads", fix_invalid=fix_invalid
    )
    _normalize_fragment_option(
        config_spec, config, "cute_fragment_warp_results", fix_invalid=fix_invalid
    )
    _normalize_fragment_option(
        config_spec,
        config,
        "cute_fragment_private_scalar_loops",
        fix_invalid=fix_invalid,
    )
    _normalize_fragment_option(
        config_spec, config, "cute_fragment_published_scalars", fix_invalid=fix_invalid
    )
    _normalize_fragment_option(
        config_spec, config, "cute_fragment_skip_zero_atomics", fix_invalid=fix_invalid
    )
    _normalize_fragment_option(
        config_spec, config, "cute_fragment_bounded_gather", fix_invalid=fix_invalid
    )
    _normalize_fragment_option(
        config_spec, config, "cute_fragment_register_producers", fix_invalid=fix_invalid
    )
    _normalize_fragment_option(
        config_spec, config, "cute_fragment_scan_exports", fix_invalid=fix_invalid
    )
    _normalize_fragment_option(
        config_spec,
        config,
        "cute_fragment_warp_producer_regions",
        fix_invalid=fix_invalid,
    )
    _normalize_cute_materialized_schedule(config_spec, config, fix_invalid=fix_invalid)
    _normalize_fragment_option(
        config_spec,
        config,
        "cute_materialized_operand_schedule",
        fix_invalid=fix_invalid,
    )
    _normalize_cute_pointwise_pid_type(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_async_load_pipeline(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_store_policy(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_scalar_store_policy(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_exact_div_form(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_bf16x2_recurrence(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_signed_bitfield_bf16(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_proven_bounds(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_affine_scan(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_topk(config_spec, config, fix_invalid=fix_invalid)
    normalize_radix_selection(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_rng_packet(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_vector_reductions(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_pipeline_row_packets(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_row_lookahead_stages(config_spec, config, fix_invalid=fix_invalid)
    _normalize_gated_boolean(
        config,
        "cute_pair_lane_math",
        enabled=config_spec.cute_pair_lane_math_sites,
        requirement=(
            "an exp, sigmoid, erf, log1p or tanh below fp64, a true division under "
            "cute_exact_division, fp32 arithmetic, or a bf16/f16 max or min "
            "reduction, on sm_100 without fast_math, in a kernel without a matmul"
        ),
        fix_invalid=fix_invalid,
        fill=False,
        # On where a config leaves it out (the lowering reads the offer).
        default=True,
    )
    _normalize_gated_boolean(
        config,
        "cute_end_idle_blocks",
        enabled=config_spec.cute_idle_block_sites,
        requirement=(
            "a loop with stores alone, all of them under masks that a block can "
            "tell to be false for its whole tile"
        ),
        fix_invalid=fix_invalid,
        fill=False,
        # On where a config leaves it out (``idle_blocks.may_end_idle_blocks``).
        default=True,
    )
    _normalize_gated_boolean(
        config,
        "cute_fixed_point_sums",
        enabled=config_spec.cute_fixed_point_sum_sites,
        requirement="an fp64 sum in a kernel that holds a bf16, fp16 or fp32 tensor",
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        "cute_fixed_point_fold",
        # The fold is of the limb sums: without them it has nothing to
        # take, and a config that names it would be another config of the
        # same code.
        enabled=config_spec.cute_fixed_point_fold_sites
        and config.get("cute_fixed_point_sums") is True,
        requirement="cute_fixed_point_sums",
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        "cute_compensated_sums",
        enabled=config_spec.cute_compensated_sum_sites,
        requirement="an fp64 sum of widened fp32 or 16-bit terms",
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        "cute_unswitch_selects",
        enabled=config_spec.cute_invariant_select_sites,
        requirement="a select, inside a loop, on a condition from around the loop",
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        "cute_realign_reduction_rows",
        enabled=bool(config_spec.cute_off_grid_reduction_row_blocks),
        requirement=(
            "a reduction that may roll along rows that can start off a "
            "16-byte packet boundary"
        ),
        fix_invalid=fix_invalid,
        fill=False,
        # The gate is the binding's layout, not the kernel's structure: a
        # config tuned at rows off the grid stays valid at a shape whose
        # rows start on it, where the knob reads as off.
        default=True,
    )
    _normalize_gated_boolean(
        config,
        "cute_lane_quotients",
        enabled=config_spec.cute_lane_quotient_sites,
        requirement="two fp64 divisions",
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        "cute_owner_epilogue",
        enabled=config_spec.cute_owner_epilogue_sites,
        requirement="an fp64 sum or mean",
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        "cute_unrolled_lane_packets",
        enabled=unrolled_lane_packets_offered(config_spec),
        requirement=(
            "a load of a bf16 or 32-bit tensor through a computed or gathered "
            "coordinate or with an extra_mask, in a kernel without a matmul"
        ),
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        "cute_share_invariant_operands",
        enabled=config_spec.cute_share_invariant_operand_sites,
        requirement=(
            "a row reduction that loads an operand indexed by the reduction "
            "dimension alone"
        ),
        fix_invalid=fix_invalid,
        fill=False,
    )
    if (
        config.get("cute_share_invariant_operands") is True
        and config_spec.cute_share_invariant_operand_fires is not True
    ):
        # The knob is live only where ``record_share_invariant_operand_fires``
        # found its seeded layout (``cute_shared_operand_rows``' docstring);
        # anywhere else it is pinned off.  A searched config normalizes to
        # its knob-off twin, which the search does not time again; a provided
        # one (strict normalization) warns once per binding, with the reason,
        # but not the search's candidates and installed winner of
        # ``autotune_multi``, which normalize strictly too
        # (``_search_produced``).
        if (
            not fix_invalid
            and not config_spec.cute_share_invariant_operand_pin_warned
            and not _search_produced()
        ):
            config_spec.cute_share_invariant_operand_pin_warned = True
            log.warning(
                "cute_share_invariant_operands=True in the provided config is "
                "normalized off: the knob is live only at shapes that hold the "
                "persistent row on 2 or 4 one-warp rows a CTA at the row's "
                "16-byte packet, whose row-invariant operands carry at least the "
                "bytes each row streams in and where the staging holds on that "
                "layout, and at this shape %s",
                config_spec.cute_share_invariant_operand_pin_reason
                or "that layout has not been recorded",
            )
        config["cute_share_invariant_operands"] = False
    _normalize_gated_boolean(
        config,
        "cute_warp_aggregated_atomics",
        enabled=config_spec.cute_warp_aggregated_atomics_enabled,
        requirement="relaxed Int32 tickets",
        fix_invalid=fix_invalid,
    )
    _normalize_gated_boolean(
        config,
        "cute_privatize_atomics",
        enabled=config_spec.cute_privatize_atomics_enabled,
        requirement=(
            "a small fp32 or int32 tensor of static shape and rank at least 1 "
            "the kernel only updates with relaxed atomic adds, through views of "
            "one dtype, proven not to alias its other tensors, in a kernel "
            "without a matmul, hl.barrier(), an atomic that is not relaxed, asm "
            "not declared pure, an access through a stack tensor or a remote "
            "copy or barrier"
        ),
        fix_invalid=fix_invalid,
    )
    _normalize_cute_vloop_sink(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_unpadded_rows(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_bool_byte_packets(config_spec, config, fix_invalid=fix_invalid)
    _normalize_gated_boolean(
        config,
        "cute_tail_peel",
        enabled=bool(config_spec.cute_tail_peel_blocks),
        requirement=(
            "an hl.tile loop over a static extent that loads a float tensor "
            "along its tile, in a kernel without a matmul"
        ),
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        "cute_fold_valid_groups",
        enabled=bool(config_spec.cute_carried_fold_block_ids),
        requirement=(
            "a tile loop that folds its tiles' hl.reduce into loop-carried "
            "values with the reduction's own combine function"
        ),
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        "cute_staged_load",
        enabled=config_spec.cute_staged_load_accepted,
        requirement="a kernel with static shapes and without a matmul",
        fix_invalid=fix_invalid,
        fill=False,
    )
    # A binding that has no use for the option takes the config of another binding of
    # its kernel (``autotune_multi``) without it.
    if "cute_staged_load" in config and not staged_load_offered(config_spec):
        del config["cute_staged_load"]
    _normalize_gated_boolean(
        config,
        "cute_staged_store",
        enabled=config_spec.cute_lane_gather_store_sites
        or config_spec.cute_staged_batched_store_sites,
        requirement=(
            "a flattened gather along one hl.tile (index = row + tile.index) "
            "stored along another, or a pointwise kernel that stores only "
            "tensors of rank 3 or more (every dim an hl.tile's, no stored "
            "tensor loaded) beside a load over the same tiles, the stored "
            "tensors bf16, fp16, fp32, int16 or int32, in a kernel with "
            "static shapes and without a matmul"
        ),
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        "cute_guarded_lanes",
        enabled=guarded_lanes_offered(config_spec),
        requirement=(
            "a load through a computed or gathered coordinate or with an "
            "extra_mask, in a kernel without a matmul"
        ),
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        "cute_indexed_packets",
        # Structure only: whether an index steps by one over a vector's lanes
        # depends on the config's widths.
        enabled=config_spec.cute_indexed_row_sites,
        requirement=(
            "a load along a reduced or copied row through an index tensor or, "
            "in a row that reduction_loops can roll, with an extra_mask"
        ),
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        "cute_fmnmx_extrema",
        enabled=fmnmx_extrema_offered(config_spec),
        requirement=(
            "an fp32 torch.maximum or torch.minimum of two tensors, in a "
            "pointwise kernel (no reduction, matmul or atomic)"
        ),
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        "cute_early_sweep_loads",
        enabled=early_sweep_loads_offered(config_spec),
        requirement=(
            "a kernel with a reduction and no matmul that loads a tensor no "
            "reduction reads, indexed by the reduction dimension and every grid "
            "dimension"
        ),
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        "cute_cached_gathers",
        enabled=cached_gathers_offered(config_spec),
        requirement=(
            "a kernel with a reduction and no matmul that loads through a value "
            "it loads"
        ),
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        "cute_predicated_element_loads",
        enabled=predicated_element_loads_offered(config_spec),
        requirement=(
            "an hl.load under an extra_mask whose last subscript is a scaled "
            "or gathered coordinate (not a tile or a tile shifted by a "
            "constant, nor a row offset plus a tile's index into a tensor "
            "that vector lanes load in packets), in a pointwise kernel (no "
            "reduction, matmul or atomic), or, in a kernel with a reduction "
            "and no matmul, loads of one tensor at subscripts a constant "
            "apart (the taps of a window) or, where cute_early_sweep_loads is "
            "offered, a load through a gathered or computed coordinate or "
            "under an extra_mask"
        ),
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        "cute_realign_packet_loads",
        enabled=realign_packet_loads_offered(config_spec),
        requirement=(
            "an hl.tile loop that loads along its tile from a float16, "
            "bfloat16, float32, int32 or uint32 tensor of two or more "
            "dimensions, in a pointwise kernel (no reduction, matmul or atomic)"
        ),
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        "cute_merged_flat_packets",
        enabled=merged_flat_packets_offered(config_spec),
        requirement=(
            "an hl.tile loop over two or more dimensions that can flatten "
            "and loads along its last dimension from a float16, bfloat16, "
            "float32, int32 or uint32 tensor of two or more dimensions, in a "
            "pointwise kernel (no reduction, matmul or atomic)"
        ),
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        "cute_store_packet_tiers",
        enabled=bool(config_spec.cute_store_tier_blocks),
        requirement=(
            "a one-axis hl.tile loop inside the kernel's outer hl.tile loop "
            "that stores along its tile into the last dimension of a "
            "float16, bfloat16, float32, int32 or uint32 tensor of two or "
            "more dimensions, in a kernel without a matmul"
        ),
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        "cute_defer_tile_reduce",
        enabled=bool(config_spec.cute_carried_tile_sum_blocks),
        requirement=(
            "an hl.tile loop whose reductions over its tile are fp32 or fp64 "
            "sums, each added to a value of its dtype that the loop carries "
            "and reads nowhere else, in a kernel without a matmul"
        ),
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        "cute_accumulate_stores",
        enabled=config_spec.cute_accumulate_store_sites,
        requirement=(
            "an hl.tile loop body that reduces and stores a value that reads "
            "none of its reductions, in a kernel without a matmul"
        ),
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_accumulate_stores_sink(config, fix_invalid=fix_invalid)
    _normalize_cute_load_hint_forms(config, fix_invalid=fix_invalid)
    _normalize_cute_pointer_packets(config, fix_invalid=fix_invalid)
    _normalize_cute_asm_packets(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_scan_warp_totals(config, fix_invalid=fix_invalid)
    _normalize_cute_mixed_tile_order(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_masked_packets(config, fix_invalid=fix_invalid)
    _normalize_cute_pdl(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_dot_fragment_mma(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_dot_ring_mma(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_packet_prefetch(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_atomic_add_slots(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_register_chain(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_simt_mma(config_spec, config, fix_invalid=fix_invalid)
    if config_spec.matmul_facts:
        value = config.setdefault("cute_collective_mma", False)
        if not isinstance(value, bool):
            if fix_invalid:
                config["cute_collective_mma"] = False
            else:
                raise InvalidConfig("cute_collective_mma must be a boolean")
        for key in (
            "cute_collective_native_seeded",
            "cute_collective_tmem_seed",
            "cute_collective_tmem_a",
        ):
            seeded = config.setdefault(key, False)
            if not isinstance(seeded, bool):
                if fix_invalid:
                    config[key] = False
                else:
                    raise InvalidConfig(f"{key} must be a boolean")
            if seeded is True and (
                config_spec.target_device_capability is None
                or config_spec.target_device_capability[0] != 10
            ):
                if fix_invalid:
                    config[key] = False
                else:
                    raise InvalidConfig(f"{key} requires SM100-family hardware")
        packet_key = "cute_collective_operand_packets"
        if not isinstance(config.get(packet_key, False), bool):
            if fix_invalid:
                config[packet_key] = False
            else:
                raise InvalidConfig(f"{packet_key} must be a boolean")
        copy = config.setdefault("cute_collective_copy", "scalar")
        if copy not in ("scalar", "async", "async_cached"):
            if fix_invalid:
                config["cute_collective_copy"] = "scalar"
            else:
                raise InvalidConfig(
                    "cute_collective_copy must be scalar, async, or async_cached"
                )
        for key in ("cute_collective_recipe", "cute_collective_epilogue"):
            recipe = config.get(key, "scalar")
            if recipe not in ("scalar", "vector", "vector_unrolled"):
                if fix_invalid:
                    config[key] = "scalar"
                else:
                    raise InvalidConfig(
                        f"{key} must be scalar, vector, or vector_unrolled"
                    )
        compute = config.setdefault("cute_collective_compute", "warp")
        if compute not in ("warp", "tcgen05", "tma_gather"):
            if fix_invalid:
                config["cute_collective_compute"] = "warp"
            else:
                raise InvalidConfig(
                    "cute_collective_compute must be warp, tcgen05, or tma_gather"
                )
        if compute in ("tcgen05", "tma_gather") and (
            config_spec.target_device_capability is None
            or config_spec.target_device_capability[0] != 10
        ):
            if fix_invalid:
                config["cute_collective_compute"] = "warp"
            else:
                raise InvalidConfig(
                    "native collective compute requires SM100-family hardware"
                )
        for key, choices, default in (
            ("cute_collective_stages", (1, 2, 3, 4), 1),
            ("cute_gathered_mma_n", (128, 256, 512), 256),
            ("cute_gathered_mma_stages", (2, 3, 4), 3),
        ):
            if key in config and (
                type(config[key]) is not int or config[key] not in choices
            ):
                if fix_invalid:
                    config[key] = default
                else:
                    raise InvalidConfig(f"{key} must be one of {choices}")
        if compute == "tma_gather":
            n = config.setdefault("cute_gathered_mma_n", 256)
            stages = config.setdefault("cute_gathered_mma_stages", 3)
            if n == 512 and stages != 2:
                if fix_invalid:
                    config["cute_gathered_mma_stages"] = 2
                else:
                    raise InvalidConfig("512-column gathered MMA requires two stages")
    elif any(
        key in config
        for key in (
            "cute_collective_mma",
            "cute_collective_copy",
            "cute_collective_recipe",
            "cute_collective_operand_packets",
            "cute_collective_epilogue",
            "cute_collective_stages",
            "cute_collective_compute",
            "cute_collective_native_seeded",
            "cute_collective_tmem_seed",
            "cute_collective_tmem_a",
            "cute_gathered_mma_n",
            "cute_gathered_mma_stages",
        )
    ):
        if not fix_invalid:
            raise InvalidConfig("cute_collective_mma requires a matrix contraction")
        config.pop("cute_collective_mma", None)
        config.pop("cute_collective_copy", None)
        config.pop("cute_collective_recipe", None)
        config.pop("cute_collective_operand_packets", None)
        config.pop("cute_collective_epilogue", None)
        config.pop("cute_collective_stages", None)
        config.pop("cute_collective_compute", None)
        config.pop("cute_collective_native_seeded", None)
        config.pop("cute_collective_tmem_seed", None)
        config.pop("cute_collective_tmem_a", None)
        config.pop("cute_gathered_mma_n", None)
        config.pop("cute_gathered_mma_stages", None)

    key = "cute_collective_static_layouts"
    value = config.get(key, False)
    if value is False:
        config.pop(key, None)
    elif (
        value is True
        and config_spec.matmul_facts
        and config.get("cute_collective_mma")
        and config.get("cute_collective_compute", "warp") == "warp"
    ):
        pass
    elif fix_invalid:
        config.pop(key, None)
    else:
        raise InvalidConfig(
            "cute_collective_static_layouts requires warp collective MMA"
        )


def normalize_before_sequences(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    if fix_invalid:
        _pre_normalize_cute_flash_block_sizes(config_spec, config)


def normalize_after_sequences(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    _normalize_cute_tiles_per_block(config_spec, config, fix_invalid=fix_invalid)
    # Config accepts nested per-loop block sizes; inspect the flattened tiles.
    blocks = config.get("block_sizes")
    if (lanes := config.get("cute_fragment_register_lanes")) and isinstance(
        blocks, list
    ):
        from ..fragment_registers import a_lane_may_hold

        if not a_lane_may_hold(
            config_spec.cute_fragment_register_values,
            lambda axis: config_spec.block_sizes.config_get(blocks, axis),
            cast("int", config.get("cute_fragment_threads", 128)),
        ):
            # (A layout that is left to the compiler stages what no lane can hold.)
            if not fix_invalid and lanes != AUTOMATIC_LANES:
                raise InvalidConfig("a lane has no registers for its share of a value")
            config.pop("cute_fragment_register_lanes")
            config.pop("cute_fragment_register_warp_sums", None)
            if (
                lanes == AUTOMATIC_LANES
                or not config_spec.cute_fragment_thread_root_ids
            ):
                # The block of the staged form (``register_layout_off_config``).
                config.pop("cute_fragment_threads", None)

    if config.get("cute_fragment_row_carry"):
        if isinstance(blocks, list) and any(
            isinstance(tile := config_spec.block_sizes.config_get(blocks, axis), int)
            and (tile <= 0 or extent % tile)
            for axis, extent in config_spec.cute_fragment_row_carry_contractions
        ):
            if fix_invalid:
                config.pop("cute_fragment_row_carry")
            else:
                raise InvalidConfig("row carry needs whole contraction tiles")

    if uses_warp_carry(config_spec, config) and isinstance(blocks, list):
        from ..fragment_context import UNROLLED_SLOTS

        tiles = {
            axis: config_spec.block_sizes.config_get(blocks, axis)
            for axis, _ in config_spec.cute_fragment_row_carry_contractions
        }
        warp_tiles = {
            axis: tile
            for axis, tile in tiles.items()
            if isinstance(tile, int) and warp_carry_tile(tile)
        }
        if not config_spec.cute_fragment_reduction_root_ids and not warp_tiles:
            if not fix_invalid:
                raise InvalidConfig(
                    f"warp row carry needs between 1 and {UNROLLED_SLOTS} whole warps of columns"
                )
            config.pop("cute_fragment_reduction")
        if (
            config.get("cute_fragment_unrolled_loops")
            and not config_spec.cute_fragment_unrolled_loops_root_ids
            and not any(
                axis in warp_tiles and can_unroll_carry(extent // warp_tiles[axis])
                for axis, extent in config_spec.cute_fragment_row_carry_contractions
            )
        ):
            if not fix_invalid:
                raise InvalidConfig("row carry unrolling needs a short warp K loop")
            config.pop("cute_fragment_unrolled_loops")
        if (
            config.get("cute_fragment_vector_io")
            and not config_spec.cute_fragment_vector_io_root_ids
            and not any(
                tiles.get(axis) == width
                for axis, width in config_spec.cute_fragment_row_carry_packet_tiles
            )
        ):
            if not fix_invalid:
                raise InvalidConfig("warp row carry needs one complete packet per lane")
            config.pop("cute_fragment_vector_io")
    # Sequence normalization can retire the only owner of a dependent mode.
    if fix_invalid:
        for key in (
            "cute_fragment_reduction",
            "cute_fragment_vector_io",
            "cute_fragment_unrolled_loops",
        ):
            if key in config:
                _normalize_fragment_option(config_spec, config, key, fix_invalid=True)

    _normalize_gated_boolean(
        config,
        STAGED_INDEXED_ROWS_KEY,
        enabled=bool(config_spec.cute_staged_indexed_row_axes)
        and config.get("cross_loop_pipeline") == "barrier"
        and config.get("cute_defer_tile_reduce") is True,
        requirement="a local phased row projection with deferred tile sums",
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        DIRECT_INDEXED_PACKETS_KEY,
        enabled=config.get(STAGED_INDEXED_ROWS_KEY) is True,
        requirement="a staged indexed BF16 row projection",
        fix_invalid=fix_invalid,
        fill=False,
    )
    if config.get(DIRECT_INDEXED_PACKETS_KEY) is False:
        config.pop(DIRECT_INDEXED_PACKETS_KEY)
    _normalize_gated_boolean(
        config,
        UNROLL_WARP_ROWS_KEY,
        enabled=unrolled_row_geometry(config_spec, config),
        requirement="a bounded complete scalar warp row",
        fix_invalid=fix_invalid,
        fill=False,
    )
    if SPARE_ROW_PREFETCH_KEY in config:
        from ..spare_row_prefetch import logical_geometry as spare_row_geometry

        _normalize_gated_boolean(
            config,
            SPARE_ROW_PREFETCH_KEY,
            enabled=spare_row_geometry(config_spec, config),
            requirement="a complete immutable BF16 matrix row reduced by one warp",
            fix_invalid=fix_invalid,
            fill=False,
        )
        if config.get(SPARE_ROW_PREFETCH_KEY) is False:
            config.pop(SPARE_ROW_PREFETCH_KEY)
    if config.get(UNROLL_WARP_ROWS_KEY) is False:
        config.pop(UNROLL_WARP_ROWS_KEY)

    from .staged_projection_grid import normalize_staged_grid

    normalize_staged_grid(config_spec, config, fix_invalid=fix_invalid)
    from ..cooperative_row_normalization import can_offer as can_normalize_cooperatively

    _normalize_gated_boolean(
        config,
        "cute_cooperative_row_norm",
        enabled=can_normalize_cooperatively(config_spec, config),
        requirement="a checked complete column-pair producer and adjacent packed RMS",
        fix_invalid=fix_invalid,
        fill=False,
    )
    if config.get("cute_cooperative_row_norm") is False:
        config.pop("cute_cooperative_row_norm")
    _normalize_gated_boolean(
        config,
        INDEXED_ROW_EPILOGUE_KEY,
        enabled=supports_row_epilogue(config_spec, config),
        requirement="a staged BF16 paired projection followed by an independent pointwise consumer",
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        REUSE_INDEXED_INPUT_KEY,
        enabled=bool(reusable_row_axes(config_spec, config)),
        requirement="a staged singleton input shared by multiple row tiles per block",
        fix_invalid=fix_invalid,
        fill=False,
    )
    if config.get(REUSE_INDEXED_INPUT_KEY) is False:
        config.pop(REUSE_INDEXED_INPUT_KEY)
    from ..early_indexed_input import eligible as eligible_early_input

    _normalize_gated_boolean(
        config,
        EARLY_INDEXED_INPUT_KEY,
        enabled=eligible_early_input(config_spec, config),
        requirement="a checked local grid and an immutable reused indexed row",
        fix_invalid=fix_invalid,
        fill=False,
    )
    if config.get(EARLY_INDEXED_INPUT_KEY) is False:
        config.pop(EARLY_INDEXED_INPUT_KEY)
    # Explicit off retains the existing configuration, including cache identity.
    if config.get(INDEXED_ROW_EPILOGUE_KEY) is False:
        config.pop(INDEXED_ROW_EPILOGUE_KEY)
    _normalize_gated_boolean(
        config,
        ROW_DOT_KEY,
        enabled=row_dot_geometry(config_spec, config),
        requirement="a vectorized SM80-or-later warp row carry of an admitted BF16 dot, "
        "256 K columns and a positive multiple of 16 output rows",
        fix_invalid=fix_invalid,
        fill=False,
    )
    _normalize_gated_boolean(
        config,
        COMPACT_ROWS_KEY,
        enabled=bool(stripe_tiles(config_spec, config)),
        requirement="a shared warp row carry with complete three-quarter row stripes "
        "and one explicit thread on the row axis",
        fix_invalid=fix_invalid,
        fill=False,
    )

    # A persistent reduction with exactly one vector fragment per
    # thread has only one physical assignment, so blocked/strided are
    # identical.  Canonicalize the inactive choice to avoid duplicate
    # autotuner candidates.  Looped reductions retain both layouts.
    lane_layouts = config.get("cute_lane_layouts")
    reduction_loops = cast("list[int | None]", config.get("reduction_loops", []) or [])
    if isinstance(lane_layouts, list):
        canonical_layouts = list(lane_layouts)
        for index, layout_spec in enumerate(config_spec.cute_lane_layouts):
            block_id = layout_spec.block_id
            if (
                block_id in config_spec.reduction_block_ids
                and config_spec.reduction_loops.config_get(
                    reduction_loops, block_id, None
                )
                is None
            ):
                canonical_layouts[index] = "blocked"
        config["cute_lane_layouts"] = canonical_layouts
    if fix_invalid:
        _lead_threads_with_the_packet_axis(config_spec, config)


def _lead_threads_with_the_packet_axis(
    config_spec: ConfigSpec, config: dict[str, object]
) -> None:
    """Under ``cute_guarded_lanes``, keep the packet threads of an N-D packet
    tile on thread x in the configs the search generates.  Flattened loop
    groups (``flatten_loops``) are skipped: flattened decoding takes the last
    entry of ``loop_orders`` as the stride-1 inner axis, so moving the packet
    block ahead of earlier threaded blocks would take it out of that position
    and break flattened vectorization.

    A tile's threaded blocks take the thread axes in loop order
    (``_thread_axis_map``).  Once the lanes run under their stores' guard a
    pointwise packet tile is bound by its loads, and with another axis on
    thread x each warp's packets touch a fraction of many rows of the
    stride-1 axis, every row fetched by several warps: the same code ran
    2.7x slower on a channels-last pooling window (198 against 72 us on
    B200; measured on that one kernel).  Two thirds of the loop orders of a
    tile with three threaded axes are that layout, so a generated config
    that has it moves the packet block ahead of the first threaded block of
    its loop order; the other blocks keep their order.  The move shifts the
    threaded blocks it passes one thread axis up, so a config keeps its
    order where one of them would then exceed its axis' limit (a block of
    more than 64 threads on z, ``MAX_THREAD_BLOCK_DIMS``): the launch would
    be refused, and the config as generated may be launchable.

    The rule covers the tiles the N-D packet tile seeds lay out in storage
    order (``CutePointwiseVecHeuristic._packet_tile_seeds``): the loads
    along the packet block take packets (``loads_take_packets``) and a store
    lays out the loop's blocks with the packet block at stride 1
    (``packet_tile_storage_order``).  Any other kernel the knob is offered
    to keeps its loop orders, and so the search's whole range of thread
    layouts under the knob: a transposed store, and a window that changes
    the layout, whose packet tile the seeds plant with the packet threads on
    thread x (two searches of such a pooling from those seeds, one of them
    with this rule extended to it, ended on the same time).  A config a
    user or a saved search pinned is left as it is (``fix_invalid`` only),
    and so is a config without the knob, whose compute-bound code preferred
    the other layouts.
    """
    if (
        config.get("cute_guarded_lanes") is not True
        or not guarded_lanes_offered(config_spec)
        # The N-D packet tile is a pointwise kernel's.
        or not config_spec.pointwise_facts
    ):
        return
    loop_orders = config.get("loop_orders")
    vector_widths = config.get("cute_vector_widths")
    if not isinstance(loop_orders, list) or not isinstance(vector_widths, list):
        return
    flatten_loops = config.get("flatten_loops")
    flattened_block_ids: set[int] = set()
    if isinstance(flatten_loops, list):
        for flag, fspec in zip(flatten_loops, config_spec.flatten_loops, strict=False):
            if flag:
                flattened_block_ids.update(fspec.block_ids)
    contiguous = set(config_spec.pointwise_facts[0].contig_block_ids)
    threaded = _tile_axis_threads(
        config_spec, config, _reduction_axis_block_ids(config_spec)
    )
    for index, order_spec in enumerate(config_spec.loop_orders):
        # A flattened loop group uses a 1-D thread index and decodes the LAST
        # entry of ``loop_orders`` as the stride-1 inner axis; moving the
        # packet block ahead of earlier threaded blocks would take it out of
        # that position and break flattened inner-row vectorization.
        if any(block_id in flattened_block_ids for block_id in order_spec.block_ids):
            continue
        order = loop_orders[index]
        if not isinstance(order, list):
            continue
        blocks = [order_spec.block_ids[position] for position in order]
        leading = [block_id for block_id in blocks if block_id in threaded]
        packets = [
            block_id
            for block_id in leading
            if block_id in contiguous
            and cast(
                "int",
                config_spec.cute_vector_widths.config_get(vector_widths, block_id, 1),
            )
            > 1
        ]
        if (
            len(packets) != 1
            or len(leading) < 2
            or leading[0] == packets[0]
            or not loads_take_packets(config_spec, packets[0])
            or packet_tile_storage_order(config_spec, order_spec.block_ids, packets[0])
            is None
        ):
            continue
        moved_threads = [
            threaded[block_id][1]
            for block_id in (
                packets[0],
                *(block_id for block_id in leading if block_id != packets[0]),
            )
        ]
        if any(
            threads > limit
            for threads, limit in zip(
                moved_threads, MAX_THREAD_BLOCK_DIMS, strict=False
            )
        ):
            continue
        entry = order[blocks.index(packets[0])]
        moved = [position for position in order if position != entry]
        moved.insert(blocks.index(leading[0]), entry)
        loop_orders[index] = moved


# A persistent reduction nested in a tile keeps at least a warp of the
# thread budget when config generation repairs the tile.
_NESTED_REDUCTION_THREAD_FLOOR = 32


def _reduction_axis_block_ids(config_spec: ConfigSpec) -> set[int]:
    return config_spec.reduction_block_ids | {
        spec.block_id for spec in config_spec.reduction_loops
    }


def _tile_axis_threads(
    config_spec: ConfigSpec,
    config: Mapping[str, object],
    reduction_block_ids: set[int],
) -> dict[int, tuple[str, int]]:
    """``{block_id: (source, threads)}`` of every non-reduction tile axis
    of ``config`` that takes more than one thread; ``source`` names the
    config sequence the count comes from (``num_threads`` when set, else
    ``block_sizes``).

    ``num_threads`` also carries per-rolled-rdim slots (the reduction's own
    thread count), plus static persistent-rdim slots that have no
    ``reduction_loops`` entry.  Only NON-reduction tile axes consume the
    budget the reduction competes for.  Values are resolved by block id
    because the two sequences need not share an order.
    """
    block_sizes = cast("list[int]", config.get("block_sizes", []) or [])
    num_threads = cast("list[int]", config.get("num_threads", []) or [])
    axes: dict[int, tuple[str, int]] = {}
    for nt_spec in config_spec.num_threads:
        if nt_spec.block_id in reduction_block_ids:
            continue
        nt = config_spec.num_threads.config_get(num_threads, nt_spec.block_id, 0)
        source = "num_threads"
        if not isinstance(nt, int) or nt <= 0:
            bs = config_spec.block_sizes.config_get(block_sizes, nt_spec.block_id, 1)
            nt = bs if isinstance(bs, int) and bs > 1 else 1
            source = "block_sizes"
        if nt > 1:
            axes[nt_spec.block_id] = (source, nt)
    return axes


def _thread_count(axes: Mapping[int, tuple[str, int]]) -> int:
    """The threads the tile axes of ``_tile_axis_threads`` take together."""
    count = 1
    for _, threads in axes.values():
        count *= threads
    return count


def _bounded_blocks(config_spec: ConfigSpec) -> dict[int, list[BlockSizeSpec]]:
    """The block size specs each block bounds (``bounded_by_block_id``),
    keyed by that block's id."""
    bounded: dict[int, list[BlockSizeSpec]] = {}
    for spec in config_spec.block_sizes:
        if spec.bounded_by_block_id is not None:
            bounded.setdefault(spec.bounded_by_block_id, []).append(spec)
    return bounded


def _halving_clamps_bounded_block(
    config_spec: ConfigSpec,
    bounded: Mapping[int, list[BlockSizeSpec]],
    block_sizes: list[int],
    block_id: int,
) -> bool:
    """Whether halving block ``block_id`` clamps a block it bounds
    (``ConfigSpec.clamp_bounded_block_sizes``), which then loses threads
    too.  ``bounded`` is ``_bounded_blocks(config_spec)``."""
    half = config_spec.block_sizes.config_get(block_sizes, block_id, 1) // 2
    return any(
        config_spec.block_sizes.config_get(block_sizes, spec.block_id, 1) > half
        for spec in bounded.get(block_id, ())
    )


def _bounded_block_stays_wider(
    config_spec: ConfigSpec,
    bounded: Mapping[int, list[BlockSizeSpec]],
    block_sizes: list[int],
    block_id: int,
    size: int,
) -> bool:
    """Whether a block that ``block_id`` bounds (or one those bound) is wider
    than ``size`` and cannot shrink to it: clamping it to an outer block of
    ``size`` keeps it at its minimum or structural pin
    (``ConfigSpec.clamp_bounded_block_sizes``), wider than its extent.
    ``bounded`` is ``_bounded_blocks(config_spec)``."""
    for spec in bounded.get(block_id, ()):
        if config_spec.block_sizes.config_get(block_sizes, spec.block_id, 1) <= size:
            continue
        minimum = spec.shrink_minimum
        if (
            minimum is None
            or size < minimum
            or _bounded_block_stays_wider(
                config_spec, bounded, block_sizes, spec.block_id, size
            )
        ):
            return True
    return False


def _tile_axis_shrink_minimum(
    config_spec: ConfigSpec,
    bounded: Mapping[int, list[BlockSizeSpec]],
    block_sizes: list[int],
    block_id: int,
    source: str,
    threads: int,
) -> int | None:
    """The smallest count the repair may halve a tile axis to, or ``None``
    when it may not halve (``widest_halvable``): a ``num_threads`` entry
    halves down to one thread; a block size stops at its minimum, a
    structurally pinned one never shrinks, and neither does an outer block
    whose halving leaves a block it bounds wider than its extent, which
    would idle that block's threads."""
    if source == "num_threads":
        return 1
    if _bounded_block_stays_wider(
        config_spec, bounded, block_sizes, block_id, threads // 2
    ):
        return None
    return config_spec.block_sizes.block_id_lookup(block_id).shrink_minimum


def _shrink_tile_for_nested_reduction(
    config_spec: ConfigSpec,
    config: dict[str, object],
    reduction_block_ids: set[int],
    max_threads: int,
) -> int:
    """Repair a generated config whose tile leaves its persistent reductions
    no thread budget: halve the widest tile axis until the tile takes at
    most ``max_threads`` threads (or no axis can shrink further).  Returns
    the threads the tile then takes.

    The default config can need this: ``block_sizes=[32, 32]`` around a
    persistent reduction of a middle dim (BatchNorm's split-reduction
    partials) gives the tile all 1024 threads.  ``normalize_reduction_threads``
    calls it for the ``fix_invalid`` configs (the default config and search
    candidates) it would otherwise reject.  By then the sequences are
    normalized, the bounded blocks clamped and the reductions past their
    thread threshold rolled; the repair applies the clamp again after each
    halving, and no other step in between reads the sizes it halves.
    """
    # Root loops run one at a time and the launch takes the per-axis maximum
    # of their tiles; the codegen gives a reduction what that shared launch
    # leaves it (``TileStrategyDispatch.shared_launch_reduction_threads``).
    # The budget multiplies the tile axes of every root instead, a
    # conservative bound on that maximum, and the repair shrinks against the
    # product too: it never sizes chunks for threads the reduction does not
    # get, though it can shrink a tile the launch had room for.  It only
    # turns a rejected config into one that renders, so a multi-root kernel
    # keeps a valid default.
    num_threads = cast("list[int] | None", config.get("num_threads"))
    values = {
        "block_sizes": list(cast("list[int]", config["block_sizes"])),
        "num_threads": list(num_threads or []),
    }
    sequences = {
        "block_sizes": config_spec.block_sizes,
        "num_threads": config_spec.num_threads,
    }
    bounded = _bounded_blocks(config_spec)
    while True:
        axes = _tile_axis_threads(config_spec, values, reduction_block_ids)
        tile_threads = _thread_count(axes)
        if tile_threads <= max_threads:
            break
        # Of equally wide axes, one whose halving clamps no block it bounds
        # goes first (an inner block before its outer one), so a bounded pair
        # gives up half its threads per step, not three quarters.
        candidates = sorted(
            axes.items(),
            key=lambda item: (
                item[1][0] == "block_sizes"
                and _halving_clamps_bounded_block(
                    config_spec, bounded, values["block_sizes"], item[0]
                )
            ),
        )
        widest = widest_halvable(
            (
                block_id,
                threads,
                _tile_axis_shrink_minimum(
                    config_spec,
                    bounded,
                    values["block_sizes"],
                    block_id,
                    source,
                    threads,
                ),
            )
            for block_id, (source, threads) in candidates
        )
        if widest is None:
            break
        source, threads = axes[widest]
        # The largest power of two below the count: half of a power of two,
        # and 64 of a 96-thread slot, which divides the block size as a power
        # of two does.
        values[source][sequences[source].block_id_to_index(widest)] = prev_power_of_2(
            threads - 1
        )
        # Halving an outer block clamps the blocks it bounds.
        config_spec.clamp_bounded_block_sizes(values)
    config["block_sizes"] = values["block_sizes"]
    if num_threads is not None:
        config["num_threads"] = values["num_threads"]
    return tile_threads


# The longest row an ``hl.reduce`` with a combine function of the user's own
# reduces persistent: one element per thread of a warp.
_CUSTOM_REDUCE_PERSISTENT_EXTENT = 32


def _reset_persistent_custom_reduce_threads(
    config_spec: ConfigSpec, config: dict[str, object]
) -> None:
    """Give every persistent reduction of a custom combine its default
    thread count where the config names fewer threads than the row's padded
    extent.

    That fold has one form, an element per thread
    (``reduce_ops._fold_custom_reduce``): fewer threads would split the row
    across per-thread lanes, which the lowering refuses.  Every such block
    with a ``num_threads`` entry is visited, whether or not it has a
    ``reduction_loops`` slot (an ``hl.arange``-indexed row has none)."""
    threads = config.get("num_threads")
    if not isinstance(threads, list) or not config_spec.cute_custom_reduce_block_ids:
        return
    loops = config.get("reduction_loops")
    rolled = {
        spec.block_id
        for spec, loop in zip(
            config_spec.reduction_loops,
            loops if isinstance(loops, list) else [],
            strict=False,
        )
        if loop is not None
    }
    valid = config_spec.num_threads.valid_block_ids()
    for block_id in config_spec.cute_custom_reduce_block_ids:
        if block_id in rolled or block_id not in valid:
            continue
        index = config_spec.num_threads.block_id_to_index(block_id)
        extent = config_spec.num_threads.block_id_lookup(block_id).size_hint
        if (
            index < len(threads)
            and isinstance(requested := threads[index], int)
            and 0 < requested < next_power_of_2(extent)
        ):
            threads[index] = 0


def _normalize_carried_folds(
    config_spec: ConfigSpec, config: dict[str, object]
) -> None:
    """The layouts a carried fold takes (``carried_fold_lowering``).

    One thread on the fold's tile folds alone, wherever its loop stands and
    whatever else the launch holds.  Several threads join behind the loop,
    which takes a thread group that the lowering can prove: the tile among
    the blocks whose threads may join
    (``ConfigSpec.cute_carried_fold_joining_block_ids``), every other tile
    with one cell a thread (no lane loop around the collective), and the
    tile's threads with the threads of the other tiles below them either
    powers of two within one warp or, with no thread below, whole warps of
    the CTA.  Any other config folds on one thread: the tile keeps its size,
    whose elements are then the thread's lanes.

    The fold's lanes are lanes of the tile's own loop (packets of vector
    lanes where the tile takes a vector width), so the knobs that move
    another block's lanes into the loop (``cute_grid_lane_jam``,
    ``cute_vloop_sink``), split the loop (``cute_tail_peel``) or cut the
    tile across a cluster are off.  So is ``cute_accumulate_stores``, which
    asks for the sink (``normalize_knobs`` checked that ahead of this) and
    goes with it, as in ``vloop_sink_off_config``.  Where a fold's tile
    keeps several threads, ``cute_tiles_per_block`` is off too: a pack puts
    the tiles of a one-element grid axis on a thread axis that no config
    sequence counts, below the threads that join.
    """
    folds = config_spec.cute_carried_fold_block_ids
    if not folds:
        return
    axes = _tile_axis_threads(
        config_spec, config, _reduction_axis_block_ids(config_spec)
    )
    block_sizes = cast("list[int]", config.get("block_sizes", []) or [])
    joins = False
    for block_id in folds:
        threads = axes.get(block_id, ("", 1))[1]
        if threads <= 1:
            continue
        below = 1
        cells_on_threads = True
        for spec in config_spec.block_sizes:
            if spec.block_id == block_id:
                continue
            other = axes.get(spec.block_id, ("", 1))[1]
            below *= other
            size = config_spec.block_sizes.config_get(block_sizes, spec.block_id, 1)
            cells_on_threads &= not isinstance(size, int) or size <= other
        if (
            block_id in config_spec.cute_carried_fold_joining_block_ids
            and cells_on_threads
            and not threads & (threads - 1)
            and not below & (below - 1)
            and (below * threads <= 32 or (below == 1 and threads % 32 == 0))
        ):
            joins = True
            continue
        num_threads = config.get("num_threads")
        if not isinstance(num_threads, list):
            num_threads = [0] * len(config_spec.num_threads)
            config["num_threads"] = num_threads
        if block_id in config_spec.num_threads.valid_block_ids():
            num_threads[config_spec.num_threads.block_id_to_index(block_id)] = 1
    for key in (
        "cute_grid_lane_jam",
        "cute_vloop_sink",
        "cute_accumulate_stores",
        "cute_tail_peel",
    ):
        if config.get(key):
            config[key] = False
    if config.get("cute_cluster_n", 1) != 1:
        config["cute_cluster_n"] = 1
    if config.get("cute_cluster_warp_online"):
        config["cute_cluster_warp_online"] = False
    if joins and config.get("cute_tiles_per_block", 1) != 1:
        config["cute_tiles_per_block"] = 1


def _normalize_fold_valid_groups(
    config_spec: ConfigSpec, config: dict[str, object]
) -> None:
    """``cute_fold_valid_groups`` is off where no carried fold has a group
    of trace-time lanes to copy: ``cute_lane_unroll`` at 1 (or reset) and no
    packet of vector lanes on a fold's tile."""
    if not config.get("cute_fold_valid_groups"):
        return
    folds = config_spec.cute_carried_fold_block_ids
    widths = config.get("cute_vector_widths")
    packets = isinstance(widths, list) and any(
        isinstance(width, int) and width > 1
        for block_id in folds
        if block_id in config_spec.cute_vector_widths.valid_block_ids()
        and (index := config_spec.cute_vector_widths.block_id_to_index(block_id))
        < len(widths)
        for width in (widths[index],)
    )
    if not folds or (config.get("cute_lane_unroll", 1) == 1 and not packets):
        config["cute_fold_valid_groups"] = False


def normalize_reduction_threads(
    config_spec: ConfigSpec,
    config: dict[str, object],
    *,
    fix_invalid: bool,
    register_tiles: bool,
    override_persistence: bool,
    wide_persistent_rows: bool,
    rows_inside_lanes: bool,
) -> None:
    register_tile = False
    budget = config_spec.max_reduction_threads
    if (
        budget is not None
        and config_spec.reduction_loops
        # The register layout spreads the axes of a root over its own block, and
        # no loop of ``reduction_loops`` reaches its code. The other roots of
        # the kernel miss this pass too: codegen fits their threads
        # (``_fit_reduction_thread_count``).
        and not config.get("cute_fragment_register_lanes")
    ):
        reduction_block_ids = _reduction_axis_block_ids(config_spec)
        # Under row_stats_fission, Stage 0's full-row reduction runs in its own
        # flat 1-D launch separate from Stage 1's tcgen05 GEMM launch, so Stage 1's
        # matmul block axes do not consume Stage 0's CTA thread budget.
        excluded_block_ids = set(reduction_block_ids)
        tc_state = config_spec._cute_tcgen05_config
        if tc_state.row_stats_reduction_seed is not None and tc_state.matmul_block_ids:
            excluded_block_ids.update(tc_state.matmul_block_ids)
        other_threads = _thread_count(
            _tile_axis_threads(config_spec, config, excluded_block_ids)
        )
        available = max(1, budget // other_threads)
        reduction_loops = config.get("reduction_loops", [])
        if isinstance(reduction_loops, list):
            # The persistent reductions of more than one element, which the
            # loop below rejects when the tile leaves them under two threads.
            # The reduction-loop cap in ``ConfigSpec.normalize`` already
            # rolled the ones past their thread threshold, but those the
            # override keeps persistent (``override_persistent``), the
            # unrolled masked rows and the wide vector rows
            # (``keeps_wide_persistent_reduction``), and a rolled reduction
            # is never rejected: its threads scale down to what the tile
            # leaves.  Nor is a pinned one, which stays persistent.
            # An epilogue colvec_row_reduce block pinned persistent for tcgen05
            # skips the thread-budget check only when this config can take
            # tcgen05; configs routed away from tcgen05 (non-tcgen05 family, or
            # fp32 with epilogue_subtile not in (None, 1)) lower the reduction
            # on generic threads and keep thread-budget enforcement (remaining
            # persistent since the pinned spec has no rolled reduction graph).
            epi_subtile = config.get("epilogue_subtile")
            epilogue_rr_not_absorbed = config.get("cute_matmul_family") not in (
                None,
                "auto",
                "tcgen05",
            ) or (
                config_spec._cute_tcgen05_config.matmul_input_dtype == torch.float32
                and (isinstance(epi_subtile, bool) or epi_subtile not in (None, 1))
            )

            def _skip_inactive_epilogue_rr(spec: ReductionLoopSpec) -> bool:
                if spec.persistent_reason == "tcgen05 epilogue row reduction":
                    return not epilogue_rr_not_absorbed
                return (
                    spec.persistent_reason is not None
                    or spec.block_id in config_spec.cute_inactive_tile_block_ids
                )

            persistent = [
                spec.size_hint
                for spec, loop in zip(
                    config_spec.reduction_loops, reduction_loops, strict=False
                )
                if loop is None
                and spec.size_hint > 1
                and (
                    not spec.pinned
                    or (
                        epilogue_rr_not_absorbed
                        and spec.persistent_reason == "tcgen05 epilogue row reduction"
                    )
                )
                and not _skip_inactive_epilogue_rr(spec)
            ]
            if fix_invalid and available < 2 and persistent:
                # Leave each a warp, or its extent if smaller.
                other_threads = _shrink_tile_for_nested_reduction(
                    config_spec,
                    config,
                    reduction_block_ids,
                    budget // min(max(persistent), _NESTED_REDUCTION_THREAD_FLOOR),
                )
                available = max(1, budget // other_threads)
            nt_list = cast("list[int]", config.get("num_threads", []) or [])
            # Only on render_rolled_fallback's retry, when the single row
            # would otherwise stay persistent. A fixed tile has no block_sizes
            # entry: beside hl.tile(m, block_size=4), a 384-wide sum and a
            # 128-wide slice can give `for lane_sum: for lane_slice: reduce()`.
            # The inner lane is not the sum's owner. Counting the four rows
            # gives `for roffset in range(0, 384, 256)` as for a tuned tile.
            # An explicit thread count already replaced the tile size above.
            if (
                not wide_persistent_rows
                and len(reduction_loops) == 1
                and persistent
                and persistent[0] <= available
            ):
                # Count only roots running this reduction, not a sibling
                # grid's tile or an inner hl.grid step. A scalar root's
                # recorded width is one regardless of its step.
                row = config_spec.reduction_loops[0].block_id
                fixed = config_spec.cute_tile_fixed_block_sizes
                fixed_threads = 1
                for path, rows in config_spec.cute_tile_loop_path_reductions.items():
                    if row not in rows:
                        continue
                    threads = math.prod(
                        fixed[bid]
                        for bid in path[0]
                        if fixed.get(bid, 1) > 1
                        and bid not in excluded_block_ids
                        and bid not in config_spec.cute_inactive_tile_block_ids
                        and not config_spec.num_threads.config_get(nt_list, bid, 0)
                    )
                    fixed_threads = max(fixed_threads, threads)
                if available // fixed_threads >= 2:
                    available //= fixed_threads

            def chunk_of(spec: ReductionLoopSpec, custom: bool) -> int:
                chunk = min(spec.size_hint, available)
                if custom:
                    chunk = min(chunk, _CUSTOM_REDUCE_PERSISTENT_EXTENT)
                if config_spec.max_reduction_loop is not None:
                    chunk = min(chunk, config_spec.max_reduction_loop)
                # The chunk the flat search space holds for it, so that a
                # config the autotuner records flattens back to the one
                # it benchmarks: a power of two from the fragment's 8,
                # past the threads left where the extent allows (a rolled
                # reduction's threads scale down to them).  An extent of
                # at most 8 has no such chunk.
                flat = explicit_reduction_chunk(config_spec, spec, chunk)
                return (
                    flat if isinstance(flat, int) and flat < spec.size_hint else chunk
                )

            # On the retry of a config refused for it (``RowInsideLanes``), every
            # row that is not pinned, whatever layout its threads hold it in: the
            # lanes of another slice enclosed the row's combine.  A loop of chunks,
            # of one trip where the threads hold the row, stands beside them.  A row
            # below the fragment's 8 has no chunk that a recorded config keeps.
            enclosed = not rows_inside_lanes and available >= 2
            new_loops = list(reduction_loops)
            changed = False
            for i, spec in enumerate(config_spec.reduction_loops):
                if i >= len(new_loops):
                    break
                if _skip_inactive_epilogue_rr(spec):
                    continue
                # A combine function of the user's own joins the threads of
                # one warp (``reduce_ops._fold_custom_reduce``), one element
                # each when persistent: a longer row rolls.
                custom = (
                    spec.block_id in config_spec.cute_custom_reduce_block_ids
                    and spec.size_hint > _CUSTOM_REDUCE_PERSISTENT_EXTENT
                )
                if (
                    enclosed
                    and new_loops[i] is None
                    and not spec.pinned
                    and spec.size_hint >= 8
                    and not keeps_nested_reduction_whole(
                        config_spec, config, spec.block_id
                    )
                ):
                    new_loops[i] = chunk_of(spec, custom)
                    changed = True
                elif new_loops[i] is None and (spec.size_hint > available or custom):
                    # When other_threads consumes the entire CuTe 1024 thread
                    # budget there is no thread budget left for the reduction
                    # axis. A chunk of 1 is invalid (LoopedReductionStrategy
                    # requires block_size > 1) and a persistent reduction
                    # could not place a single reduction thread.  Generated
                    # configs were repaired above; reject an explicit config,
                    # or one whose tile could not shrink far enough, so the
                    # autotuner skips it.
                    if available < 2:
                        # A tcgen05 config on a kernel the thread-local
                        # epilogue planner declined is judged as a generic
                        # one, and ends here when its tile is a GEMM tile:
                        # say why it is not a tcgen05 config.
                        raise InvalidConfig(
                            f"cute backend: reduction axis {i} has no thread "
                            f"budget left (non-reduction axes use "
                            f"{other_threads} of {budget} threads)."
                            + config_spec.tcgen05.epilogue_decline_note(config)
                        )
                    # A pinned epilogue-row-reduce spec has no rolled reduction
                    # graph (``DeviceIR._rolled_reduction_block_ids`` skips
                    # pinned specs), so once ``available >= 2`` it stays
                    # persistent rather than writing a rolled chunk.
                    if spec.pinned:
                        continue
                    forms_register_tile = (
                        register_tiles
                        and not custom
                        and cute_config_forms_register_tile(
                            config_spec, config, spec, available
                        )
                    )
                    if not custom and (
                        forms_register_tile
                        or _cute_config_forms_one_vector_lane(
                            config_spec, config, spec, available
                        )
                        or _cute_config_forms_lane_unrolled_row(
                            config_spec, config, spec, available
                        )
                        or keeps_nested_reduction_whole(
                            config_spec, config, spec.block_id
                        )
                        or (
                            # Withheld, the unrolled masked row rolls as it
                            # did before that layout
                            # (``BoundKernel.render_rolled_fallback``).
                            wide_persistent_rows
                            and (
                                cute_config_forms_unrolled_masked_row(
                                    config_spec, config, spec.block_id, available
                                )
                                or cute_config_forms_slice_packets(
                                    config_spec, config, spec.block_id, available
                                )
                            )
                        )
                    ):
                        # Only the register tile honours the schedule
                        # knobs; a one-vector lane, a lane-unrolled row or
                        # one of two nested reductions that is not one
                        # keeps its lane loop but drops them below.
                        register_tile = register_tile or forms_register_tile
                        continue
                    if override_persistence and spec.override_persistent:
                        if custom:
                            # Lanes would split the row a custom combine
                            # joins one element a thread, so the override's
                            # None is refused: ``ConfigSpec.normalize``
                            # rolls the row as without it, with a warning.
                            raise InvalidConfig(
                                f"cute backend: reduction_loops[{i}]=None keeps "
                                f"{spec.size_hint} elements persistent, more "
                                f"than the {_CUSTOM_REDUCE_PERSISTENT_EXTENT} "
                                "an hl.reduce with a custom combine function "
                                "joins on one warp"
                            )
                        # The override's None holds: the threads left walk
                        # the row in lanes rather than in a loop of chunks.
                        continue
                    new_loops[i] = chunk_of(spec, custom)
                    changed = True
                elif (
                    new_loops[i] is None
                    and register_tiles
                    and isinstance(
                        requested := config_spec.num_threads.config_get(
                            nt_list, spec.block_id, 0
                        ),
                        int,
                    )
                    and 0 < requested < spec.size_hint
                    and cute_config_forms_register_tile(
                        config_spec, config, spec, available
                    )
                ):
                    # An explicit reduction thread count below the extent
                    # within the budget (a lane loop of >= 2 rows per
                    # thread): the register tile forms here too.
                    register_tile = True
            if changed:
                config["reduction_loops"] = new_loops
    _reset_persistent_custom_reduce_threads(config_spec, config)
    if not register_tile:
        # The register-tile schedule knobs mean nothing without the tile
        # (a one-vector persistent lane over an admitted reduction block);
        # dropping them keeps the proven schedule and a byte-identical
        # render, also on the ``register_tiles=False`` retry.
        for key in _CUTE_REGISTER_TILE_KNOBS:
            if config.get(key):
                config[key] = False
    elif config.get("cute_register_tile_cooperative_fold") is True and config.get(
        "cute_register_tile_warp_fold"
    ):
        # The cooperative fold fits every group the warp fold fits and wins
        # there (``RegisterTileOptions``), so beside it the warp fold renders
        # nothing; dropping it keeps one config per render.
        config["cute_register_tile_warp_fold"] = False


def normalize_after_defaults(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    normalize_nvfp4_attention_config(
        config,
        available=config_spec.cute_nvfp4_attention_available,
        fix_invalid=fix_invalid,
    )
    normalize_bf16_kv_attention_config(
        config,
        available=config_spec.cute_bf16_kv_attention_available,
        fix_invalid=fix_invalid,
        kv_format=config_spec.cute_bf16_kv_attention_kv_format,
    )
    normalize_ragged_k_sm100_config(
        config,
        facts=ragged_k_sm100_facts_of(config_spec),
        fix_invalid=fix_invalid,
        refusal=config_spec.cute_ragged_k_sm100_refusal,
    )
    normalize_block_scaled_config(
        config,
        available=config_spec.cute_scaled_mma_available,
        capability=config_spec.target_device_capability,
        fix_invalid=fix_invalid,
        mxfp8=config_spec.cute_mxfp8_mma_available,
        batched=batched_block_scaled_grid(config_spec),
        gated_lane_pairs=config_spec.tcgen05.gated_lane_pairs_available,
        placement=possible_row_placement(config_spec),
        owned_rows=config_spec.cute_scaled_owned_rows,
        owned_row_extents=(
            config_spec.cute_scaled_owned_row_extents
            if (config_spec.num_sm or 1) >= 2
            else None
        ),
        single_output=len(config_spec.store_indices) == 1,
        fused_scales_available=config_spec.cute_mxfp8_fused_scales_available,
        sf_tma_available=config_spec.cute_mxfp8_sf_tma_available,
        tma_output_available=config_spec.cute_mxfp8_tma_output_available,
        sm120_available=config_spec.cute_sm120_block_scaled_available,
        sm120_native_only=config_spec.cute_sm120_block_scaled_native_only,
        sm120_tile_k=config_spec.cute_sm120_block_scaled_tile_k,
        sm120_w4a8_shape=config_spec.cute_sm120_w4a8_shape,
        sm120_w4a8_predecoded=config_spec.cute_sm120_w4a8_predecoded,
        num_sm=config_spec.num_sm,
        # ``pid_type`` is filled after this phase: an omitted one is the first allowed choice.
        pid_type=cast("str", config.get("pid_type", config_spec.allowed_pid_types[0])),
        batched_mxfp8=config_spec.tcgen05.batched_mxfp8_available,
        k_prefix_block=config_spec.tcgen05.batched_mxfp8_k_block,
        gate_window=config_spec.tcgen05.gate_window,
        flat_store=config_spec.tcgen05.batched_mxfp8_flat_store,
        direct_2d=config_spec.tcgen05.direct_2d_scaled_offered,
        direct_2d_dot=config_spec.tcgen05.direct_2d_dot_format,
        dual_b=config_spec.tcgen05.direct_2d_dual_b,
    )
    if (
        config_spec.tcgen05.gate_window
        and config.get("cute_scaled_mma") is True
        and config.get("reduction_loops")
    ):
        # The native contraction replays the window's reduction on the
        # registers of the lane that owns the row
        # (``block_scaled_window_program``): no loop of it exists to roll,
        # whatever chunk its extent's hint would give the generic lowering.
        config["reduction_loops"] = [None] * len(config_spec.reduction_loops)


def _normalize_enum_fragment(
    config: dict[str, object],
    key: str,
    fragment: EnumFragment,
    *,
    fix_invalid: bool,
    guard: Literal["any", "int", "int_or_none"] = "any",
) -> object:
    """Default ``key`` from ``fragment`` and validate (or repair) its value.

    ``guard`` names the type check in front of the membership test: ``"int"``
    rejects non-integers, ``"int_or_none"`` admits None beside integers and
    ``"any"`` only tests membership.
    """
    value = config.setdefault(key, fragment.default())
    if guard == "int":
        invalid = type(value) is not int or value not in fragment.choices
    elif guard == "int_or_none":
        invalid = (
            value is not None and type(value) is not int
        ) or value not in fragment.choices
    else:
        invalid = value not in fragment.choices
    if invalid:
        if fix_invalid:
            config[key] = fragment.default()
        else:
            raise InvalidConfig(
                f"{key} must be one of {fragment.choices!r}, got {value!r}"
            )
    return config[key]


def normalize_recurrence_families(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    recurrence_dv_fragment = config_spec.cute_chunk_recurrence_dv_partitions
    if recurrence_dv_fragment is not None:
        _normalize_enum_fragment(
            config,
            CUTE_CHUNK_RECURRENCE_DV_PARTITIONS_KEY,
            recurrence_dv_fragment,
            fix_invalid=fix_invalid,
            guard="int",
        )
    recurrence_register_cap_fragment = config_spec.cute_chunk_recurrence_register_cap
    if recurrence_register_cap_fragment is not None:
        _normalize_enum_fragment(
            config,
            CUTE_CHUNK_RECURRENCE_REGISTER_CAP_KEY,
            recurrence_register_cap_fragment,
            fix_invalid=fix_invalid,
            guard="int_or_none",
        )
        if recurrence_dv_fragment is not None and not (
            _cute_chunk_recurrence_config_is_safe(
                config[CUTE_CHUNK_RECURRENCE_DV_PARTITIONS_KEY],
                config[CUTE_CHUNK_RECURRENCE_REGISTER_CAP_KEY],
            )
        ):
            if fix_invalid:
                config[CUTE_CHUNK_RECURRENCE_REGISTER_CAP_KEY] = None
            else:
                raise InvalidConfig(
                    f"{CUTE_CHUNK_RECURRENCE_REGISTER_CAP_KEY} must be None for "
                    f"{CUTE_CHUNK_RECURRENCE_DV_PARTITIONS_KEY}=2 because the "
                    "TMEM schedule dynamically reallocates registers"
                )
    gdn_stages_supplied = CUTE_GDN_RECURRENCE_STAGES_KEY in config
    gdn_groups_supplied = CUTE_GDN_RECURRENCE_TOKEN_GROUPS_KEY in config
    gdn_mma_m_supplied = CUTE_GDN_RECURRENCE_MMA_M_KEY in config
    for gdn_key, gdn_fragment in (
        (CUTE_GDN_RECURRENCE_STAGES_KEY, config_spec.cute_gdn_recurrence_stages),
        (
            CUTE_GDN_RECURRENCE_EPILOGUE_WARPS_KEY,
            config_spec.cute_gdn_recurrence_epilogue_warps,
        ),
        (
            CUTE_GDN_RECURRENCE_TOKEN_GROUPS_KEY,
            config_spec.cute_gdn_recurrence_token_groups,
        ),
        (CUTE_GDN_RECURRENCE_MMA_M_KEY, config_spec.cute_gdn_recurrence_mma_m),
    ):
        if gdn_fragment is not None:
            _normalize_enum_fragment(
                config, gdn_key, gdn_fragment, fix_invalid=fix_invalid, guard="int"
            )
    # The tcgen05 M follows the tile and warps, the ring depth the tile
    # and M, the token groups all three: validate in that order.
    gdn_tile_mma_m_choices = _cute_gdn_recurrence_mma_m_choices_for(config_spec, config)
    if gdn_tile_mma_m_choices is not None:
        gdn_mma_m = config[CUTE_GDN_RECURRENCE_MMA_M_KEY]
        if gdn_mma_m not in gdn_tile_mma_m_choices:
            # A defaulted MMA height follows the selected tile and warps;
            # only an explicit height they cannot take is an error.
            if fix_invalid or not gdn_mma_m_supplied:
                config[CUTE_GDN_RECURRENCE_MMA_M_KEY] = gdn_tile_mma_m_choices[0]
            else:
                raise InvalidConfig(
                    f"{CUTE_GDN_RECURRENCE_MMA_M_KEY} must be one of "
                    f"{gdn_tile_mma_m_choices!r} for the selected dstate "
                    f"tile and epilogue warps, got {gdn_mma_m!r}"
                )
    gdn_tile_stage_choices = _cute_gdn_recurrence_stage_choices_for(config_spec, config)
    if gdn_tile_stage_choices is not None:
        gdn_stages = config[CUTE_GDN_RECURRENCE_STAGES_KEY]
        if gdn_stages not in gdn_tile_stage_choices:
            # A depth left to the default follows the selected tile; only
            # an explicit depth the tile cannot hold is an error.
            if fix_invalid or not gdn_stages_supplied:
                config[CUTE_GDN_RECURRENCE_STAGES_KEY] = gdn_tile_stage_choices[0]
            else:
                raise InvalidConfig(
                    f"{CUTE_GDN_RECURRENCE_STAGES_KEY} must be one of "
                    f"{gdn_tile_stage_choices!r} for the selected dstate "
                    f"tile, got {gdn_stages!r}"
                )
    gdn_tile_group_choices = _cute_gdn_recurrence_token_group_choices_for(
        config_spec, config
    )
    if gdn_tile_group_choices is not None:
        gdn_groups = config[CUTE_GDN_RECURRENCE_TOKEN_GROUPS_KEY]
        if gdn_groups not in gdn_tile_group_choices:
            # A defaulted group count follows the selected tile and warps;
            # only an explicit count they cannot split is an error.
            if fix_invalid or not gdn_groups_supplied:
                config[CUTE_GDN_RECURRENCE_TOKEN_GROUPS_KEY] = gdn_tile_group_choices[0]
            else:
                raise InvalidConfig(
                    f"{CUTE_GDN_RECURRENCE_TOKEN_GROUPS_KEY} must be one of "
                    f"{gdn_tile_group_choices!r} for the selected dstate "
                    f"tile and epilogue warps, got {gdn_groups!r}"
                )
    if config_spec.cute_mma_dag is not None:
        _normalize_cute_mma_dag(config_spec, config, fix_invalid=fix_invalid)
    _normalize_paired_store_policy(config_spec, config)
    _normalize_cute_pdl_capture_overlap(config_spec, config, fix_invalid=fix_invalid)
    _normalize_boundary_prefetch_policy(config_spec, config, fix_invalid=fix_invalid)
    _normalize_boundary_prefetch_ahead_policy(
        config_spec, config, fix_invalid=fix_invalid
    )
    _normalize_release_lead_policy(config, fix_invalid=fix_invalid)
    if config_spec.cute_register_subblocks is not None:
        _normalize_cute_register_subblocks(config_spec, config, fix_invalid=fix_invalid)
    prepare_schedule_fragment = config_spec.cute_chunk_prepare_schedule
    if prepare_schedule_fragment is not None:
        _normalize_enum_fragment(
            config,
            CUTE_CHUNK_PREPARE_SCHEDULE_KEY,
            prepare_schedule_fragment,
            fix_invalid=fix_invalid,
        )


def _prefers_precopy(config_spec: ConfigSpec, config: Mapping[str, object]) -> bool:
    # A persistent shifted kernel can realign A in the producer. A flat
    # tile (e.g. a registered 16-wide K tile) needs the copy for TMA.
    family = config.get(WARP_MMA_FAMILY_KEY, MATMUL_FAMILY_TCGEN05)
    return family == MATMUL_FAMILY_TCGEN05 and (
        not config_spec.tcgen05.prologue_active or config.get("pid_type") == "flat"
    )


def normalize_pre_pid_type(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    precopy = surface.prologue_precopy_enabled(config_spec.tcgen05)
    if precopy and _prefers_precopy(config_spec, config):
        config.setdefault(TCGEN05_PROLOGUE_PRECOPY_CONFIG_KEY, True)
    _normalize_gated_boolean(
        config,
        TCGEN05_PROLOGUE_PRECOPY_CONFIG_KEY,
        enabled=precopy,
        requirement="a GEMM operand that can be staged on the host",
        fix_invalid=fix_invalid,
        # A plain GEMM saved on unaligned rows spells out True. Its
        # tile can still run without a copy on aligned or aliased inputs.
        default=(
            surface.plain_gemm_precopy_supported(config_spec.tcgen05)
            and not config_spec.has_explicit_pdl
            and config.get(WARP_MMA_FAMILY_KEY, MATMUL_FAMILY_TCGEN05)
            == MATMUL_FAMILY_TCGEN05
        ),
    )
    if (
        config_spec.tcgen05.prologue_active
        and config.get(TCGEN05_PROLOGUE_PRECOPY_CONFIG_KEY) is True
        and "pid_type" not in config
    ):
        config["pid_type"] = "flat"
        config[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY] = "non_persistent"
    repair.normalize_pre_pid_type(
        config_spec.tcgen05,
        config,
        fix_invalid=fix_invalid,
    )


def normalize_strategy(
    config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
) -> None:
    if fix_invalid:
        repair.fix_search_config(config_spec.tcgen05, config)
        # (after the family is settled)
        _fix_batched_operand_policy_search_config(config_spec, config, {})

    repair.normalize_strategy(
        config_spec.tcgen05,
        config,
        fix_invalid=fix_invalid,
    )
    if fix_invalid:
        # ``normalize_strategy`` may clamp ``tcgen05_ab_stages`` below
        # ``tcgen05_warp_spec_ab_load_warps``; re-check so repair is a fixed point.
        repair._fix_ab_load_warps_search_config(config_spec.tcgen05, config)
    repair.validate_cp_async_a_config(
        config_spec.tcgen05, config, fix_invalid=fix_invalid
    )
    # (after the strategy's rules: they settle the A/B-load warps that a
    # ring per operand runs on)
    repair.normalize_ab_ring_shift(config_spec.tcgen05, config, fix_invalid=fix_invalid)
    _normalize_cute_flash(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_flash_gated(config_spec, config, fix_invalid=fix_invalid)
    _normalize_cute_flash_bwd(config_spec, config)

    if config_spec.multi_phase and config.get("num_sm_multiplier", 1) != 1:
        # A grid barrier waits for every CTA. A cooperative launch can
        # reject an oversized grid, but the search has no per-function
        # proof that additional blocks can reside on each SM.
        if fix_invalid:
            config.pop("num_sm_multiplier", None)
        else:
            raise InvalidConfig(
                "CuTe multi-phase kernels (hl.barrier() or a cross-loop "
                "dependency) require num_sm_multiplier=1: their grid "
                "barrier needs every CTA resident at once"
            )


def normalize_finalize(
    config_spec: ConfigSpec,
    config: dict[str, object],
    *,
    fix_invalid: bool,
    provided_keys: set[str],
) -> None:
    if fix_invalid:
        # Worklist repair can turn a sampled M128 into a logical M256.
        # Mark the selection after that repair. A user's config compiled as
        # written passes strict normalization and keeps its legacy contract.
        surface.mark_scalar_offset_pair(config_spec.tcgen05, config)
    if GROUPED_SPECIALIZED_INT in config:
        checked = config[GROUPED_SPECIALIZED_INT]
        if checked is False or checked is None:
            config.pop(GROUPED_SPECIALIZED_INT)
        elif checked is not True or not surface.scalar_offset_pair_config(
            config_spec.tcgen05, config
        ):
            if not fix_invalid:
                raise InvalidConfig(
                    f"{GROUPED_SPECIALIZED_INT} requires the keyed 256-row grouped offsets worklist"
                )
            config.pop(GROUPED_SPECIALIZED_INT)
    if GRID_INIT_KEY in config:
        _normalize_gated_boolean(
            config,
            GRID_INIT_KEY,
            enabled=grid_init_carrier(config_spec, config),
            requirement="a local cooperative barrier schedule and CUDA grid-group support",
            fix_invalid=fix_invalid,
            fill=False,
        )
    preserve_keys = surface.implicit_default_keys_to_preserve(
        config_spec.tcgen05, config
    )
    if config_spec.allowed_pid_types[0] != "flat" or (
        isinstance(config.get("pid_type"), str) and config["pid_type"] != "flat"
    ):
        # ``Config.pid_type`` falls back to ``flat`` for a missing key,
        # so a persistent choice is not an implicit default (including one
        # filled for a tcgen05 prologue when simt_gemv keeps ``flat`` allowed).
        preserve_keys = {*preserve_keys, "pid_type"}
    if config.get(MMA_DAG_PERSISTENT_KEY):
        # The persistent dag launch's program ids (set by its knob).
        preserve_keys = {*preserve_keys, "pid_type", "num_sm_multiplier"}
    if paired_capture_schedule(capture_policy_available(config_spec), config):
        # An absent ``cute_pdl`` selects this schedule's guarded default
        # (``_normalize_cute_pdl_capture_overlap``), so the normalized config
        # names the policy it resolved to, whichever way.
        preserve_keys = {*preserve_keys, "cute_pdl"}
        if config.get(CUTE_PDL_CAPTURE_OVERLAP_KEY) is True:
            preserve_keys = {*preserve_keys, *CUTE_PDL_CAPTURE_DEFAULT}
    for key in CUTE_IMPLICIT_DEFAULT_KEYS - provided_keys - preserve_keys:
        config.pop(key, None)

    finalize_ragged_k_config(
        config,
        facts=ragged_k_facts_of(config_spec),
        fix_invalid=fix_invalid,
    )
    finalize_companion_config(config)
    validate_cluster_config(config_spec, config, fix_invalid=fix_invalid)
    normalize_cluster_finalizer(
        config,
        available=config_spec.cute_split_k_cluster_facts is not None,
        fix_invalid=fix_invalid,
    )


def launch_release_observed(config_spec: ConfigSpec) -> bool:
    """Whether the kernel's searches time their candidates in back-to-back
    cycles behind a benchmark prelude, the only benchmark that sees what
    ``cute_pdl_release="launch"`` changes (``pdl_fields``): the kernel's
    settings name that regime, which the sequence harnesses give a kernel
    they mean to time behind its predecessor
    (``ConfigSpec.timed_in_sequence_cycles``); a search of it that runs
    with no prelude reads ``launch`` as ``auto``
    (``config_generation_ext.launch_release_measured``).
    The question is answered at bind, so the search space is the one the
    bind's compiler coverage groups recorded
    (``ConfigSpec.register_compiler_coverage_group``)."""
    return config_spec.timed_in_sequence_cycles


def pdl_fields(
    config_spec: ConfigSpec,
    fields: dict[str, BlockIdSequence[Any] | ConfigSpecFragment],
) -> None:
    """Add the generic dependent-launch knobs: ``cute_pdl`` (a launch
    attribute plus one wait ahead of the body's first global access,
    searched where ``griddepcontrol`` exists, sm_90 and up) and
    ``cute_pdl_release``.

    Where a ``cute_pdl`` kernel releases its own dependents: ``auto``
    (the default) resolves at codegen to ``entry`` while the launch grid
    fits in one wave of resident CTAs and to ``last_wave`` past it (to
    ``entry`` again for one paired attention unit per CTA),
    ``entry`` right after the wait, so the dependents launch while this
    kernel runs (their CTAs sit resident at their own wait), ``exit``
    after the body's last statement, ``none`` leaves the implicit trigger
    at grid completion, ``last_wave`` releases at entry in the last wave's
    CTAs only (plain entry for a one-wave grid), ``launch`` right ahead of
    the wait (``passes.pdl._pdl_release_placement``).  Inert when
    ``cute_pdl`` is off (the default value is then normalized away).  The
    search leaves the placement at ``auto``: a kernel whose back-to-back
    calls are separated by a plain launch (the zero fill of an output)
    cannot observe its own placement in isolation, so a searched placement
    is a coin flip there, while the kernel's dependent in the real call
    sequence pays for a non-releasing pick (mamba2_ssd backward: dqkg
    alone reads 3.66 us under every placement; the sequence reads 11.2 us
    per call with dqkg at ``none`` and 10.3 at ``entry``).  The explicit
    values stay valid for pins, seeds and users.

    The exception is ``launch`` for a kernel whose searches time their
    candidates behind a prelude in back-to-back cycles of the prelude's
    work and the candidate (``autotune_prelude_regime="cycle"``, which the
    sequence harnesses give a kernel they mean to time behind its
    predecessor; ``launch_release_observed``).  There the next cycle's work launches
    behind the candidate as the sequence's next kernel does, so the search
    reads what ``launch`` changes: the work's launch and prologue overlap
    the candidate's predecessor instead of waiting for it (a 64-CTA row-max
    fold behind a 4096 x 128256 x 4096 GEMM: 2126 us a call against 2166
    at ``entry``), and a chain of releases ahead of their waits parks the
    CTAs of every later kernel (32 back-to-back 128-CTA row sums: 3.21 us
    a call against 2.05 at ``entry``).  Every other search leaves
    ``launch`` out, which no isolated timing can rank: a kernel such a
    harness gives the setting but then tunes alone (no prelude could be
    built, or the provider refused it) reads ``launch`` as ``auto`` in its
    candidates and in the proposals it admits
    (``config_generation_ext.launch_release_measured``).

    The dependent-launch policy of a proved paired kernel (the capture
    contract: ``cute_pdl``, capture overlap and its ``loader_tail`` release)
    comes from the kernel's default (``_normalize_cute_pdl_capture_overlap``),
    the compiler's paired seeds or an explicit config; its storage proof
    assumes captured topology and parameter addresses stay immutable. A
    search that times eager launches cannot observe a capture-only overlap
    and samples neither the overlap nor its release.

    The policy is searched where the benchmark can observe it
    (``ConfigSpec.cute_pdl_capture_overlap_searched``): rotating input banks
    time the kernel's calls back to back inside one captured graph, where a
    call overlaps its predecessor exactly as in an application's graph. The
    search then samples the overlap and both releases its guard admits
    without an explicit placement, ``auto`` and ``loader_tail``, and the
    seeds cover the diagonal off / overlap with ``auto`` / overlap with
    ``loader_tail`` (``MmaDagSeedPlanner.configs``). The benchmark graph is
    captured once and only replayed, and every bank's call is a node of its
    own with that bank's addresses, so the storage proof's premise holds
    for the graphs the search times.

    Every other benchmark times eager launches, or captured launches that a
    flush or an event separates, where the guard grants nothing: the policy
    reads as a tie there, or as a loss by the capture test's host time on a
    host-bound kernel. Those searches leave it alone: every searched config
    of the paired schedule carries the default policy
    (``CuteConfigGenerationExtension.repair_flat_config``), one transferred
    from a user seed or a cached config that names another policy included,
    so only ``autotune_config_overrides`` opts such a search out; the
    fragments keep the off values for the other schedules.
    """
    if not config_spec.supports_config_key("cute_pdl"):
        return
    searched = pdl_searched(config_spec)
    observed = config_spec.cute_pdl_capture_overlap_searched
    fields["cute_pdl"] = EnumFragment(
        (False, True), search_choices=(False, True) if searched else (False,)
    )
    if config_spec.cute_pdl_capture_overlap_available:
        fields["cute_pdl_capture_overlap"] = EnumFragment(
            (False, True), search_choices=(False, True) if observed else (False,)
        )
    release_choices: tuple[object, ...] = (CUTE_PDL_RELEASE_DEFAULT,)
    if observed:
        release_choices = (
            CUTE_PDL_RELEASE_DEFAULT,
            CUTE_PDL_CAPTURE_DEFAULT["cute_pdl_release"],
        )
    elif searched and launch_release_observed(config_spec):
        release_choices = (CUTE_PDL_RELEASE_DEFAULT, "launch")
    fields["cute_pdl_release"] = EnumFragment(
        CUTE_PDL_RELEASE_CHOICES, search_choices=release_choices
    )
    # Pad the kernel's shared memory to one wave's density so an early
    # launch cannot pack its CTAs onto the SMs its primary left idle
    # (``pdl_release.spread_pad_bytes``).  Searched with the knob: the
    # pad is a tie in the kernel's isolated timing (the dispatcher
    # spreads a fresh grid the same way) and the final selection prefers
    # it among ties (``CuteBackend.finalist_preference``), while a kernel
    # the pad slows (less L1 behind a larger carveout) keeps the knob
    # without it.
    fields[CUTE_PDL_SPREAD_KEY] = EnumFragment(
        (False, True), search_choices=(False, True) if searched else (False,)
    )


def _fragment_register_fields(config_spec: ConfigSpec) -> dict[str, ConfigSpecFragment]:
    fields: dict[str, ConfigSpecFragment] = {}
    if config_spec.cute_fragment_register_lanes_search_enabled:
        fields["cute_fragment_register_lanes"] = EnumFragment(REGISTER_LANE_CHOICES)
    if config_spec.cute_fragment_register_warp_sums_search_enabled:
        fields["cute_fragment_register_warp_sums"] = BooleanFragment()
    return fields


def staged_load_offered(spec: ConfigSpec) -> bool:
    """Whether a tensor is contiguous along another axis than what the kernel stores
    or sums with it. The strides decide, and bindings of one kernel can differ
    (``CuteSearchSurface.multi_shape_optional_fields``)."""
    return spec.cute_transposed_load_sites or spec.cute_transposed_sum_sites


def cute_flat_fields(
    config_spec: ConfigSpec, flash_pipeline_family: str | None
) -> dict[str, BlockIdSequence[Any] | ConfigSpecFragment]:
    from ..scalar_fragment_assertion import requires_assertion_owner

    assertion = requires_assertion_owner(config_spec)
    explicit_pdl_or_assertion = config_spec.has_explicit_pdl or assertion
    fields: dict[str, BlockIdSequence[Any] | ConfigSpecFragment] = {
        "block_sizes": config_spec.block_sizes,
    }

    if grid_init_surface(config_spec):
        fields[GRID_INIT_KEY] = BooleanFragment()
    if config_spec.cute_signed_bitfield_bf16_available:
        fields["cute_signed_bitfield_bf16"] = BooleanFragment()
    if choices := host_sum_choices(config_spec):
        fields["cute_host_paired_sum"] = EnumFragment(choices=choices)
    if config_spec.cute_materialized_schedule_search_enabled:
        fields["cute_materialized_schedule"] = EnumFragment(
            choices=config_spec.cute_materialized_schedule_choices,
            search_choices=("off",) if explicit_pdl_or_assertion else None,
        )
    if config_spec.cute_materialized_operand_schedule_search_enabled:
        fields["cute_materialized_operand_schedule"] = EnumFragment(
            choices=("off", "warp_narrow4"),
            search_choices=("off",) if explicit_pdl_or_assertion else None,
        )
    if config_spec.cute_fragment_private_scalar_loops_search_enabled:
        fields["cute_fragment_private_scalar_loops"] = BooleanFragment()
    if config_spec.cute_fragment_producer_cache_search_enabled:
        fields["cute_fragment_producer_cache"] = BooleanFragment()
    if config_spec.cute_fragment_warp_results_search_enabled:
        fields["cute_fragment_warp_results"] = BooleanFragment()
    if config_spec.cute_topk_coarse_keys_search_enabled:
        fields["cute_topk_coarse_keys"] = BooleanFragment()
    if config_spec.cute_topk_key_recovery_search_enabled:
        fields["cute_topk_key_recovery"] = EnumFragment(choices=("direct", "packed"))
    if config_spec.cute_fragment_atomic_aggregation_search_enabled:
        fields["cute_fragment_atomic_aggregation"] = BooleanFragment()
    if config_spec.cute_fragment_integer_atomic_epochs_search_enabled:
        fields["cute_fragment_integer_atomic_epochs"] = BooleanFragment()
    if config_spec.cute_fragment_packet_loads_search_enabled:
        fields["cute_fragment_packet_loads"] = BooleanFragment()
    if config_spec.cute_fragment_padded_rows_search_enabled:
        fields["cute_fragment_padded_rows"] = BooleanFragment()
    if (
        config_spec.cute_fragment_unrolled_loops_search_enabled
        or config_spec.cute_shared_row_carry_structure
    ):
        fields["cute_fragment_unrolled_loops"] = BooleanFragment()
    # Fragment MMA and tile transport booleans (one statement: this sits at a
    # size past which pyrefly drops its narrowing of the fields below).
    fields.update(
        {
            key: BooleanFragment()
            for enabled, key in (
                (
                    config_spec.cute_row_publication_structure,
                    "cute_single_row_publication",
                ),
                (config_spec.cute_selection_handoff_structure, SELECTION_HANDOFF_KEY),
                (
                    config_spec.cute_row_prefetch_structure,
                    SPARE_ROW_PREFETCH_KEY,
                ),
                (
                    config_spec.cute_column_sum_structure,
                    ORDERED_COLUMN_PAIRS_KEY,
                ),
                (
                    config_spec.cute_row_publication_structure,
                    "cute_parallel_row_sum",
                ),
                (
                    config_spec.cute_row_reduction_structure,
                    "cute_warp_row_reductions",
                ),
                (
                    config_spec.cute_row_reduction_structure,
                    UNROLL_WARP_ROWS_KEY,
                ),
                (
                    config_spec.cute_fragment_vector_io_search_enabled
                    or config_spec.cute_shared_row_carry_structure,
                    "cute_fragment_vector_io",
                ),
                (
                    config_spec.cute_fragment_batched_loads_search_enabled,
                    "cute_fragment_batched_loads",
                ),
                (
                    config_spec.cute_fragment_split_k_search_enabled,
                    "cute_fragment_split_k",
                ),
                (
                    config_spec.cute_fragment_mma_rows_search_enabled,
                    "cute_fragment_mma_rows",
                ),
                (
                    config_spec.cute_fragment_slab_loads_search_enabled,
                    "cute_fragment_slab_loads",
                ),
                (
                    config_spec.cute_fragment_half_mma_search_enabled,
                    "cute_fragment_half_mma",
                ),
            )
            if enabled
        }
    )
    if any(
        c.get("cute_gathered_page_pipeline")
        for c in config_spec.cute_gathered_phase_carriers
    ):
        fields["cute_gathered_page_pipeline"] = BooleanFragment()
        if any(
            c.get("cute_gathered_page_direct_store")
            for c in config_spec.cute_gathered_phase_carriers
        ):
            fields["cute_gathered_page_direct_store"] = BooleanFragment()
        fields["cute_gathered_page_stages"] = EnumFragment(choices=RING_STAGES)
    if config_spec.cute_parallel_split_merge_axes is not None:
        fields["cute_parallel_split_merge"] = BooleanFragment()
    if config_spec.cute_fragment_warp_scan_search_enabled:
        fields["cute_fragment_warp_scan"] = BooleanFragment()
    if config_spec.cute_fragment_topk_network_search_enabled:
        fields["cute_fragment_topk_network"] = BooleanFragment()
    if config_spec.cute_fragment_cta_topk_search_enabled:
        fields["cute_fragment_cta_topk"] = BooleanFragment()
    if config_spec.cute_fragment_local_atomic_registers_search_enabled:
        fields["cute_fragment_local_atomic_registers"] = BooleanFragment()
    if config_spec.cute_integer_loop_reduction_search_enabled:
        fields["cute_integer_loop_reduction"] = BooleanFragment()
    if config_spec.cute_fragment_register_snapshots_search_enabled:
        fields["cute_fragment_register_snapshots"] = BooleanFragment()
    if config_spec.cute_fragment_bounded_gather_search_enabled:
        fields["cute_fragment_bounded_gather"] = BooleanFragment()
    if config_spec.cute_fragment_register_producers_search_enabled:
        fields["cute_fragment_register_producers"] = BooleanFragment()
    if config_spec.cute_fragment_warp_producer_regions_search_enabled:
        fields["cute_fragment_warp_producer_regions"] = BooleanFragment()
    if config_spec.cute_fragment_scan_exports_search_enabled:
        fields["cute_fragment_scan_exports"] = BooleanFragment()
    if config_spec.cute_fragment_published_scalars_search_enabled:
        fields["cute_fragment_published_scalars"] = BooleanFragment()
    if config_spec.cute_fragment_skip_zero_atomics_search_enabled:
        fields["cute_fragment_skip_zero_atomics"] = BooleanFragment()
    if config_spec.cute_fragment_atomic_consumer_fusion_search_enabled:
        fields["cute_fragment_atomic_consumer_fusion"] = BooleanFragment()
    if config_spec.cute_fragment_pure_producer_regions_search_enabled:
        fields["cute_fragment_pure_producer_regions"] = BooleanFragment()
    if (
        config_spec.cute_fragment_row_carry_search_enabled
        or config_spec.cute_shared_row_carry_structure
    ):
        fields["cute_fragment_row_carry"] = BooleanFragment()
    if config_spec.cute_staged_grid_structure:
        fields[STAGED_GRID_KEY] = EnumFragment(choices=(1, 2, 3))
        fields[PHASE_PARTICIPATION_KEY] = BooleanFragment()
    if (
        config_spec.cute_packed_publication_pattern
        and config_spec.target_device_capability is not None
        and config_spec.target_device_capability[0] == 10
    ):
        fields["cute_packed_row_publication"] = BooleanFragment()
        if config_spec.cute_column_sum_structure:
            fields["cute_cooperative_row_norm"] = BooleanFragment()
    if config_spec.cute_indexed_row_structure:
        fields[STAGED_INDEXED_ROWS_KEY] = BooleanFragment()
        fields[DIRECT_INDEXED_PACKETS_KEY] = BooleanFragment()
        fields[REUSE_INDEXED_INPUT_KEY] = BooleanFragment()
        fields[EARLY_INDEXED_INPUT_KEY] = BooleanFragment()
    if config_spec.cute_row_epilogue_structure:
        fields[INDEXED_ROW_EPILOGUE_KEY] = BooleanFragment()
    if config_spec.cute_warp_row_dot_structure:
        fields[ROW_DOT_KEY] = BooleanFragment()
    if config_spec.cute_shared_row_carry_structure:
        fields[COMPACT_ROWS_KEY] = (
            EnumFragment((False, True), search_choices=(False,))
            if explicit_pdl_or_assertion
            else BooleanFragment()
        )
    if config_spec.cute_fragment_register_loads_search_enabled:
        fields["cute_fragment_register_loads"] = BooleanFragment()
    fields.update(_fragment_register_fields(config_spec))
    if config_spec.cute_fragment_threads_search_enabled or (
        # (No group of its own: the field is there before those of the coverage.)
        config_spec.cute_fragment_register_lanes_root_ids
        and not config_spec.cute_fragment_thread_root_ids
    ):
        from .heuristics.cute_fragment_threads import THREADS

        fields["cute_fragment_threads"] = EnumFragment(choices=THREADS)
    if config_spec.cute_fragment_scan_search_enabled:
        fields["cute_fragment_scan"] = EnumFragment(choices=("serial", "cooperative"))
    if config_spec.cute_fragment_reduction_search_enabled:
        from .heuristics.cute_fragment_reduction import reduction_modes

        fields["cute_fragment_reduction"] = EnumFragment(
            choices=reduction_modes(config_spec)
        )
    elif config_spec.cute_shared_row_carry_structure:
        # Flattening compiler seeds drops fields absent from the flat space.
        # Only these two modes have an owner on a row-only shared launch.
        fields["cute_fragment_reduction"] = EnumFragment(choices=("serial", "warp"))
    if config_spec.cute_fp32_dot_search_enabled:
        fields["cute_fp32_dot"] = EnumFragment(choices=("simt", "tf32_mma"))
    if config_spec.cute_pointwise_region_block_ids and any(
        pid_type != "flat" for pid_type in config_spec.allowed_pid_types
    ):
        # The pointwise launch may go flat while the native launch
        # stays persistent; when every launch is flat already (ordered
        # barrier phases) the knob is inert and stays off the surface.
        fields["cute_pointwise_pid_type"] = EnumFragment(choices=("inherit", "flat"))
    if config_spec.cute_topk_search_enabled:
        fields.update(
            (key, EnumFragment(choices=choices))
            for key, choices in config_spec.cute_topk_choices.items()
        )
    elif config_spec.tcgen05.search_enabled:
        fields.update(surface.flat_fields(config_spec.tcgen05))
        sites = _searched_grouped_tma_slots(config_spec)
        if sites:
            # Scalar header and index loads keep their defaults. Represent each
            # distinct TMA priority once per independently numbered operand.
            policy_choices: list[object] = [[]]
            for selection in itertools.product(
                ("", "streaming", "l2_last"), repeat=len(sites)
            ):
                if not any(selection):
                    continue
                policies = config_spec.load_eviction_policies.default()
                for slot, policy in zip(sites, selection, strict=True):
                    policies[slot] = policy
                policy_choices.append(policies)
            fields["load_eviction_policies"] = EnumFragment(tuple(policy_choices))
        elif _batched_tma_slots(config_spec):
            # Keep the same per-load domain for bindings that read the
            # residual at different times. _prepare_tma_policies projects
            # each proposal onto the two matrix inputs of this binding.
            empty = config_spec.load_eviction_policies.default()
            batched: list[object] = [[]]
            for mask in range(1, 1 << len(empty)):
                batched.append(
                    ["streaming" if mask & (1 << i) else "" for i in range(len(empty))]
                )
            # A proposal can repeat the normalized default. Sample it once.
            fields["load_eviction_policies"] = EnumFragment(
                (*batched, empty), search_choices=tuple(batched)
            )
            # The operand policies would put the same word on the same
            # copies (``surface.batched_tma_hints``): one coordinate, this
            # one. They stay beside it where the search also draws the
            # register-MMA family, whose packets carry a policy and take no
            # hint (``_fix_batched_operand_policy_search_config``).
            if not _register_rows_carry_operand_policies(config_spec):
                for key in TCGEN05_L2_POLICY_CONFIG_KEYS:
                    fields.pop(key, None)
        if config_spec.tcgen05.grouped_warp_mma_search_supported:
            # A grouped worklist search also measures flat warp alternatives.
            # Preserve their physical thread layout across flatten/unflatten;
            # all-zero thread counts keep legacy configs on the auto layout.
            fields["num_threads"] = config_spec.num_threads
            # A warp launch needs a coherent tile, thread layout and flat PID.
            # Admit authored and compiler warp starts without mixing these
            # coordinates independently into random native or SIMT programs.
            fields["cute_collective_mma"] = EnumFragment(
                (False, True), search_choices=(False,)
            )
            fields["cute_collective_static_layouts"] = BooleanFragment()
        if config_spec.cute_pointwise_region_block_ids:
            fields["num_threads"] = config_spec.num_threads
            fields["cute_vector_widths"] = config_spec.cute_vector_widths
            fields["cute_lane_layouts"] = config_spec.cute_lane_layouts
    elif config_spec.cute_flash_search_enabled:
        fields.update(
            _cute_flash_autotune_fragments(
                config_spec,
                pipeline_family_override=flash_pipeline_family,
            )
        )
    elif config_spec.cute_flash_gated_search_enabled:
        from ..cute_flash_gated import FLASH_GATE_WARPGROUPS_KEY

        default = config_spec._cute_flash_gated_kv_stage_default
        fields[FLASH_KV_STAGE_KEY] = EnumFragment(
            choices=(
                default,
                *(
                    choice
                    for choice in config_spec._cute_flash_gated_kv_stage_choices
                    if choice != default
                ),
            )
        )
        wg_default = config_spec._cute_flash_gated_gate_warpgroup_default
        fields[FLASH_GATE_WARPGROUPS_KEY] = EnumFragment(
            choices=(
                wg_default,
                *(
                    choice
                    for choice in config_spec._cute_flash_gated_gate_warpgroup_choices
                    if choice != wg_default
                ),
            )
        )
        if config_spec._cute_flash_gated_row_warp_choices_by_tile:
            from ..cute_flash_gated_row_mma import GATED_ROW_WARPS_KEY
            from ..cute_flash_gated_row_mma import gated_row_warps_default

            row_warps = tuple(
                sorted(
                    {
                        w
                        for warps in config_spec._cute_flash_gated_row_warp_choices_by_tile.values()
                        for w in warps
                    }
                )
            )
            row_default = gated_row_warps_default(row_warps)
            fields[GATED_ROW_WARPS_KEY] = EnumFragment(
                choices=(row_default, *(w for w in row_warps if w != row_default))
            )
    elif config_spec.cute_flash_bwd_search_enabled:
        fields["cute_flash_bwd_persistent"] = EnumFragment(
            choices=(0, 1) if config_spec._cute_flash_bwd_persistent_allowed else (0,)
        )
        fields["cute_flash_bwd_two_cta"] = EnumFragment(
            choices=(0, 1) if config_spec._cute_flash_bwd_two_cta_allowed else (0,)
        )
        # The first choice is the default config's: the f32 exp2 pair
        # measured 2-5% faster on the flex walks (and causal / d64 dense),
        # the packed f16x2 pair on the dense d128 non-causal shapes.
        fields["cute_flash_bwd_exp2_f32"] = EnumFragment(
            choices=(1, 0) if config_spec._cute_flash_bwd_flex else (0, 1)
        )
        row_facts = config_spec._cute_flash_bwd_row_facts
        if (
            not config_spec._cute_flash_bwd_flex
            and row_facts is not None
            and row_facts.admitted
        ):
            # The register-MMA row programs (cute_flash_bwd_row_mma):
            # searched beside the tcgen05 family where its grid is
            # small, legal everywhere the knobs divide the shape.
            row_search = flash_bwd_row_search_grid(row_facts)
            fields[FLASH_BWD_FAMILY_KEY] = EnumFragment(
                choices=FLASH_BWD_FAMILIES,
                search_choices=(
                    FLASH_BWD_FAMILIES if row_search else (FLASH_BWD_FA4_FAMILY,)
                ),
            )
            for key, choices in (
                (FLASH_BWD_ROW_KV_KEY, FLASH_BWD_ROW_KV_CHOICES),
                (FLASH_BWD_ROW_Q_SPLIT_KEY, FLASH_BWD_ROW_Q_SPLIT_CHOICES),
                (FLASH_BWD_ROW_Q_CHUNK_KEY, FLASH_BWD_ROW_Q_CHUNK_CHOICES),
            ):
                fields[key] = EnumFragment(
                    choices=choices,
                    search_choices=choices if row_search else choices[:1],
                )
        if config_spec._cute_flash_bwd_flex:
            if config_spec._cute_flash_bwd_has_mask:
                # How the mask_mod predicate reaches the -inf select of
                # the flex backward's P pass (see flash_score_mod).
                fields["cute_flash_bwd_mask_form"] = EnumFragment(
                    choices=("bitmask", "element")
                )
            from ..cute_flash_bwd_flex import FBWD_REG_SPLITS

            # Register budget per warp role (reduce / compute / other).
            fields["cute_flash_bwd_regs"] = EnumFragment(choices=FBWD_REG_SPLITS)
            if config_spec._cute_flash_bwd_has_hook:
                # Lanes per hook + exp2 group of the P pass (live-range control).
                fields["cute_flash_bwd_hook_cols"] = EnumFragment(choices=(32, 16, 8))
                # Order the hook coordinate math after the S wait (see fbwd_pin_i32).
                fields["cute_flash_bwd_hook_pin"] = EnumFragment(choices=(1, 0))
            if config_spec._cute_flash_bwd_additive_bias:
                # Fold an additive score bias into the LSE term (see additive_bias_region).
                fields["cute_flash_bwd_bias_fold"] = EnumFragment(choices=(1, 0))
            # Block-index -> (batch-head, KV tile) walk: heaviest-first
            # inside L2-sized batch-head groups (see fbwd_tile_group_choices).
            fields["cute_flash_bwd_tile_group"] = EnumFragment(
                choices=config_spec._cute_flash_bwd_tile_groups
            )
            if config_spec._cute_flash_bwd_stats_mma_allowed:
                # Per-column LSE / delta terms through K-slice MMAs
                # instead of broadcast smem loads in the compute passes
                # (see _fit_smem_budget; not on the 2-CTA pair plan).
                fields["cute_flash_bwd_stats_mma"] = EnumFragment(choices=(0, 1))
            if config_spec._cute_flash_bwd_s_first_allowed:
                # The tile's first S MMA ahead of the dO / V waits and
                # the first dO load ahead of the stats gather (the plain
                # TMEM plans; see emit_flash_bwd_flex_device_body).
                # "auto" follows the form (on for the persistent walk,
                # off for a one-tile CTA); the search spells it out.
                fields["cute_flash_bwd_s_first"] = EnumFragment(
                    choices=("auto", 0, 1), search_choices=(0, 1)
                )
            if config_spec._cute_flash_bwd_kv_stage_allowed:
                # Two K / V ring slots on the persistent walk: the next
                # tile's K / V load while the current tile computes
                # (one slot beside the Q / dO rings otherwise; see
                # _fit_smem_budget).
                fields["cute_flash_bwd_kv_stage"] = EnumFragment(choices=(1, 2))
            from ..cute_flash import flash_flex_aux_smem_choices

            aux_choices = flash_flex_aux_smem_choices(
                config_spec._cute_flash_bwd_aux_smem_candidates
            )
            if len(aux_choices) > 1:
                # Byte budget of the hook's gathered aux tables staged in
                # shared memory (0 = global gathers; see fbwd_aux_smem_layout).
                fields["cute_flash_bwd_aux_smem"] = EnumFragment(choices=aux_choices)
            if config_spec._cute_flash_bwd_ds_tmem_allowed:
                # The dK MMA's dS^T operand from TMEM (TS mode) instead
                # of the smem dS staging (head dim 64).
                fields["cute_flash_bwd_ds_tmem"] = EnumFragment(choices=(0, 1))
            if len(config_spec._cute_flash_bwd_table_step_choices) > 1:
                # Steps per step-table buffer, i.e. per chunk of a KV
                # tile's walk (0 = automatic: the whole walk when it fits,
                # else the largest table that does); see
                # cute_flash_bwd_flex.fbwd_table_step_choices.
                fields["cute_flash_bwd_table_steps"] = EnumFragment(
                    choices=config_spec._cute_flash_bwd_table_step_choices
                )
            if config_spec._cute_flash_bwd_fast_math:
                # Elements of every 16 sent to the polynomial exp2 on the
                # FMA pipe (an approximation: fast_math kernels only).
                fields["cute_flash_bwd_exp2_emu"] = EnumFragment(choices=(0, 8, 4))
        # The fused backward bodies (the tcgen05 families and the
        # register-MMA rows) take the generic dependent launch: the
        # wait lands ahead of the body's first global access and the
        # release follows the grid rule, as in any generic kernel.
        # On the small grids the row family serves, the backward is
        # one kernel of a chain (a preprocess kernel ahead of it), and
        # the overlapped launch is worth a few hundred nanoseconds of
        # a ~6 us kernel.
        pdl_fields(config_spec, fields)
    elif config_spec.supports_config_key("num_threads"):
        fields["num_threads"] = config_spec.num_threads
        # Loop flattening is a real codegen choice on the SIMT path
        # (flattened multi-dim tiles vectorize odd-row-length
        # pointwise kernels via flat base pointers).  Without this
        # entry the flat form was unreachable: seeds carrying
        # ``flatten_loops=[True]`` silently lost the flag in the
        # flat-config round trip and were benchmarked as their
        # (much slower) N-D counterparts.
        if (
            config_spec.supports_config_key("flatten_loops")
            and len(config_spec.flatten_loops) > 0
        ):
            fields["flatten_loops"] = config_spec.flatten_loops
        # Rolled-reduction loop chunks are tunable on the SIMT path
        # (LoopedReductionStrategy lane lattices).  Without this
        # entry the chunk silently pins to its default and neither
        # the seeds nor the search can change it.
        if (
            config_spec.supports_config_key("reduction_loops")
            and len(config_spec.reduction_loops) > 0
        ):
            fields["reduction_loops"] = config_spec.reduction_loops
        # Per-load-site L1 eviction hints (streamed rows want
        # evict_first; re-read rows want evict_last until the
        # final sweep).
        if (
            config_spec.supports_config_key("load_eviction_policies")
            and config_spec.load_eviction_policies.length > 0
        ):
            fields["load_eviction_policies"] = config_spec.load_eviction_policies
        # Universal pid emission honors ``loop_orders`` and the
        # better order is shape-dependent. tcgen05 exposes the same
        # field from tcgen05_config.surface.flat_fields().
        if (
            config_spec.supports_config_key("loop_orders")
            and len(config_spec.loop_orders) > 0
        ):
            fields["loop_orders"] = config_spec.loop_orders
        # Expose ``cute_vector_widths`` per-block so the
        # autotuner can vary V in {1, 2, 4, 8} for lane-loop
        # vec loads (and for ``LoopedReductionStrategy`` rolled
        # reductions).  Without this entry, ``flatten`` strips V
        # back to the default of 1, defeating the seed
        # heuristics that try to bias toward LDG.128 lattices.
        if (
            config_spec.supports_config_key("cute_vector_widths")
            and len(config_spec.cute_vector_widths) > 0
        ):
            fields["cute_vector_widths"] = config_spec.cute_vector_widths
        # Per-block lane layout (blocked vs strided per-thread
        # element assignment) for lane loops with more than one
        # iteration; strided gives fully coalesced warp accesses.
        if (
            config_spec.supports_config_key("cute_lane_layouts")
            and len(config_spec.cute_lane_layouts) > 0
        ):
            fields["cute_lane_layouts"] = config_spec.cute_lane_layouts
        # Where multi-sweep rolled reductions keep re-read values
        # (register fragment vs gmem/L2 reload); see
        # ``CuteReductionReloadSpec``.
        if (
            config_spec.supports_config_key("cute_reduction_reloads")
            and len(config_spec.cute_reduction_reloads) > 0
        ):
            fields["cute_reduction_reloads"] = config_spec.cute_reduction_reloads
        if config_spec.cute_sequence_reduction_blocks:
            fields["cute_reduction_sequence"] = EnumFragment(
                choices=(
                    "scalar",
                    "reload",
                    "resident",
                    "bounded",
                    "bounded_layout",
                ),
                search_choices=("scalar", "reload", "resident")
                if explicit_pdl_or_assertion
                else None,
            )
        if config_spec.cute_resident_reduction_blocks:
            fields["cute_reduction_local_tree"] = BooleanFragment()
            fields["cute_reduction_schedule"] = EnumFragment(
                choices=("scalar", "resident", "pipelined"),
                search_choices=("scalar",) if assertion else None,
            )
            fields["cute_reduction_group_rows"] = EnumFragment(choices=(1, 2, 4, 3))
            fields["cute_reduction_row_schedule"] = EnumFragment(
                choices=("batched", "serial", "serial_deferred")
            )
            if (
                config_spec.target_device_capability is not None
                and config_spec.target_device_capability[0] == 10
            ):
                fields["cute_reduction_pack_output"] = BooleanFragment()
            fields["cute_reduction_pipeline_depth"] = EnumFragment(choices=(2, 4))
            if config_spec.cute_resident_row_values:
                fields["cute_reduction_row_values"] = EnumFragment(
                    choices=("stage", "register")
                )
            if config_spec.cute_resident_repeated_loads:
                fields["cute_reduction_repeated_loads"] = EnumFragment(
                    choices=("row", "block")
                )
        # Cache policy of the full 16-byte global packet flushes:
        # ``streaming`` (``st.global.cs``, evict-first) keeps an
        # output written once from displacing re-read inputs;
        # ``l2_evict_last`` needs the validated SM103 descriptor.
        # The paired attention schedule's own output stores take both
        # (``paged_attention_codegen``), ``l2_evict_last`` without that
        # descriptor (``cute_store_policy_choices``).
        fields["cute_store_policy"] = EnumFragment(
            choices=cute_store_policy_choices(config_spec)
        )
        if config_spec.cute_bool_byte_packet_blocks:
            # A looped reduction's bool rows as byte packets; bitwise
            # identical, fewer loads against the L2 reuse of a later sweep
            # that reloads the row.
            fields["cute_bool_byte_packets"] = BooleanFragment()
        if config_spec.cute_tail_peel_blocks:
            # A device loop's complete tiles apart from its partial last tile,
            # their lanes loaded in packets (a sunk nest's predicated packets
            # unpredicated); bitwise identical but for FMA contraction.  Where
            # the shape or the config leaves nothing to gain (no aligned
            # packet and no proven predicate, a shared-memory reduce in a loop
            # with a partial tile) the loop stays whole (``peel_vector_tails``).
            fields["cute_tail_peel"] = BooleanFragment()
        if config_spec.cute_carried_fold_block_ids:
            # A carried fold's groups of trace-time lanes in two copies: one
            # for a group whose index conditions all hold, its selects
            # resolved and its constants folded through the combine, and the
            # general one (``carried_fold_lowering``).
            fields["cute_fold_valid_groups"] = BooleanFragment()
        if staged_load_offered(config_spec):
            # A CTA's loads of one tensor read from a shared-memory image of
            # its footprint, which the CTA fills with 16-byte packets; the
            # values loaded are unchanged.  Offered where a load runs along
            # another tile than a store (``transposed_load_sites``), the
            # layouts where packet stores leave the loads scattered, or along
            # another dim than another tensor of a reduction
            # (``transposed_sum_sites``), in a kernel with static shapes.
            # Where the generated kernel is not proven to read a box of rows
            # per block (a masked load, a gather), a block whose loads overlap
            # stages the span they read (a window's taps:
            # ``staged_span_loads``), and otherwise the code stays as it is
            # (``staged_loads``).
            fields["cute_staged_load"] = BooleanFragment()
        if (
            config_spec.cute_lane_gather_store_sites
            or config_spec.cute_staged_batched_store_sites
        ):
            # A CTA's scalar stores staged in shared memory and flushed as
            # 16-byte packets, each warp writing 32 consecutive ones; the
            # values and elements written are unchanged.  Offered where a
            # flattened gather runs along one tile and its store along
            # another (``lane_gather_stores``) and on the structure of a
            # batched layout change, which loads along one tile and stores
            # along another (``staged_batched_store_sites``: read without a
            # stride, so the kernels of that structure that keep their
            # layout have the knob too), the layouts where packet loads
            # leave the stores scattered, in a kernel with static shapes.
            # Where the generated kernel is not proven to write one
            # aligned span per block (several tiles on the stored tensor's
            # last dimension, an unaligned output view) the code stays as it
            # is (``staged_stores``).
            fields["cute_staged_store"] = BooleanFragment()
        if guarded_lanes_offered(config_spec):
            # A tile's loads and lane arithmetic under the guard of the
            # stores they feed, the selects that guard implies dropped and
            # padded packets loaded predicated; the same values but for FMA
            # contraction and the sign and payload bits of a NaN.  Where no
            # store of the config's code is guarded (every tile divides its
            # extent) the pass leaves the code as it is (``guard_lanes``);
            # a padded packet still loads predicated.
            fields["cute_guarded_lanes"] = BooleanFragment()
        if config_spec.cute_indexed_row_sites:
            # Packets through an index, or under a mask, that is proven one
            # packet's; the same elements and values.
            fields["cute_indexed_packets"] = BooleanFragment()
        if fmnmx_extrema_offered(config_spec):
            # An fp32 maximum / minimum as one FMNMX.NaN instead of two
            # compares and a select; the same values but for the sign of a
            # zero where zeros of both signs meet.
            fields["cute_fmnmx_extrema"] = BooleanFragment()
        if predicated_element_loads_offered(config_spec):
            # A masked element load as one predicated instruction instead of
            # a load inside a conditional, with the constant of the select
            # it feeds as its masked-off value where that is proven; the
            # same values but for the sign and payload bits of a NaN.  A
            # config whose masked loads are all packets renders its code
            # without the knob.
            fields["cute_predicated_element_loads"] = BooleanFragment()
        if early_sweep_loads_offered(config_spec):
            # A later sweep's load of an operand no reduction reads, issued
            # in the first sweep and held in registers; the same elements
            # and values.  A config whose register cache does not take the
            # load renders its code without the knob (``early_sweep_loads``).
            fields["cute_early_sweep_loads"] = BooleanFragment()
        if cached_gathers_offered(config_spec):
            # A later sweep's gather through a cached index read from the
            # first sweep's cache; the same elements and values.  A config
            # whose register cache does not take the gather renders its code
            # without the knob (``fuse_two_pass_loads``).
            fields["cute_cached_gathers"] = BooleanFragment()
        if realign_packet_loads_offered(config_spec):
            # A lane loop's loads as two aligned packets shifted into place
            # where a row starts off a boundary of the lanes, instead of
            # the scalar loop; bitwise identical.  A config whose lanes are
            # narrower than an eight-byte packet, or whose loaded rows all
            # start on a boundary of its lanes, renders its code without
            # the knob (``affine_vector_io``).  Its
            # coverage group (``register_realign_packet_loads_coverage``)
            # keeps it off in the random initial population.
            fields["cute_realign_packet_loads"] = BooleanFragment()
        if merged_flat_packets_offered(config_spec):
            # A flattened tile's loads in packets where a packet crosses the
            # tile's innermost dim and the tensor is contiguous across it
            # (a part of a concatenation): addressed by the remainder of the
            # flat offset; the same values.  A config that joins no
            # coordinates and packs no store by the prefix rule renders its
            # code without the knob (``merged_flat_packets_offered``).  Its
            # coverage group
            # (``register_merged_flat_packets_coverage``) keeps it off in
            # the random initial population.
            fields["cute_merged_flat_packets"] = BooleanFragment()
        if config_spec.cute_store_tier_blocks:
            # A lane loop's stores in narrower packets where a row fails the
            # full packet's alignment guard, instead of the scalar loop;
            # bitwise identical.  A config whose lanes are too narrow to
            # split, whose stored tensors take no packet of them or whose
            # rows are all aligned to them reads the knob off
            # (``_normalize_cute_lane_knobs``); where the lowering proves
            # every store's alignment some other way the code is unchanged
            # (``affine_vector_io``).  Its coverage group
            # (``register_store_packet_tiers_coverage``) keeps it off in the
            # random initial population and on in witnesses it changes.
            fields["cute_store_packet_tiers"] = BooleanFragment()
        if config_spec.cute_carried_tile_sum_blocks:
            # A carried tile sum's threads combined once after the device
            # loop instead of once per tile; changes the summation order
            # (off by default).  Offered where the pass can move every tile
            # reduction of a loop (``carried_tile_sum_blocks``; none in a
            # kernel with a matmul).  Where the config gives the pass nothing
            # to move (one thread on the tile, one element of it per thread,
            # vector lanes along it) the code stays as it is
            # (``defer_tile_reductions``).
            fields["cute_defer_tile_reduce"] = BooleanFragment()
        if config_spec.cute_accumulate_store_sites:
            # The stores that read no reduction result run in the lane
            # split's accumulate pass (``_accumulate_pass_stores``); off by
            # default and in the random initial population, on in its
            # coverage witnesses (``register_accumulate_stores_coverage``).
            fields["cute_accumulate_stores"] = BooleanFragment()
        if config_spec.cute_exact_division_sites and not config_spec.matmul_facts:
            # How fp32 quotients and square roots are lowered; bitwise
            # identical forms, see ``_normalize_cute_exact_div_form``.
            fields["cute_exact_div_form"] = EnumFragment(choices=CUTE_EXACT_DIV_FORMS)
        if config_spec.cute_pair_lane_math_sites:
            # Packed fp32 math calls, exact divisions and arithmetic over vector
            # lanes; each rounded as its scalar form, fewer instructions against more
            # registers. On unless a config says otherwise, also where it
            # leaves the knob out (``register_pair_lane_math_coverage`` has
            # the measurements).
            fields["cute_pair_lane_math"] = EnumFragment(choices=(True, False))
        if config_spec.cute_idle_block_sites:
            # A block past the end of its list ends at once, for a wait on the
            # list's length in every block that has work. On unless a config says
            # otherwise (``register_idle_blocks_coverage`` has the measurements).
            fields["cute_end_idle_blocks"] = EnumFragment(choices=(True, False))
        if config_spec.cute_fixed_point_sum_sites:
            # The fp64 sums of 16-bit floats' deviations and of their
            # squares in integers; each sum the kernel's own with part of
            # it exact, a few integer instructions an element for four
            # fp64 ones.
            fields["cute_fixed_point_sums"] = BooleanFragment()
        if config_spec.cute_fixed_point_fold_sites:
            # The fold of the limb sums of fp32 values over a cell's warps
            # in integers, one conversion a cell; the cell's sum with more
            # of it exact, a few ``redux.sync`` a warp for its conversions
            # and the fp64 adds of its two butterflies.
            fields["cute_fixed_point_fold"] = BooleanFragment()
        if config_spec.cute_compensated_sum_sites:
            # The fp64 sums of fp32 terms in three fp32 registers a thread:
            # thirteen fp32 instructions a term for two fp64 ones.  The
            # worst-case bound of a window of 1024 terms is fp64's, and
            # there are inputs on which the fp64 statements are exact and
            # the registers are not (``compensated_sums.py``).
            fields["cute_compensated_sums"] = BooleanFragment()
        if config_spec.cute_invariant_select_sites:
            # A loop copied under a condition it does not change, each copy
            # with the loads and the arithmetic of the side it takes.
            fields["cute_unswitch_selects"] = BooleanFragment()
        if config_spec.cute_rolled_reduction_row_blocks:
            # A rolled reduction's row loop on the packets' grid of its row:
            # whole packets for rows that start off a packet boundary, the
            # row's first and last chunks by element.  Offered by structure
            # (a reduction that may roll along a tensor's rows: the search
            # space is the same at every shape); the normalization reads it
            # off where every such row starts on the grid
            # (``cute_off_grid_reduction_row_blocks``), and its coverage
            # group (``register_realign_reduction_rows_coverage``) keeps it
            # off in the random rows.
            fields["cute_realign_reduction_rows"] = BooleanFragment()
        if config_spec.cute_lane_quotient_sites:
            # Two fp64 quotients of a reduction's thread group by one
            # division, in the two halves of the group's lanes; the same
            # bits, one division's fp64 instructions less a warp.
            fields["cute_lane_quotients"] = BooleanFragment()
        if config_spec.cute_owner_epilogue_sites:
            # The statements behind a cross-warp fold on the fold's owner
            # lanes; the same stores, and the warps without an owner lane
            # skip the epilogue (its fp64 instructions among it).
            fields["cute_owner_epilogue"] = BooleanFragment()
        if unrolled_lane_packets_offered(config_spec):
            # The lanes that ``cute_lane_unroll`` issues first as packets,
            # where a thread's lanes are neighbours in memory (a gathered
            # flat tile over an NCHW channel, a masked load along a
            # contiguous dim); the same values, one load a run.  It acts on
            # the unroll's load phase alone: its coverage group keeps it off
            # in the random configs, on in witnesses that unroll.
            fields["cute_unrolled_lane_packets"] = BooleanFragment()
        if config_spec.cute_pipeline_row_packet_sites:
            # A looped sweep's other row packets issued a trip ahead beside
            # its first (``pipeline_inner_loads._other_packets``); bitwise
            # identical, no trip waiting on a load against a register buffer
            # a packet, which the register counts win back as CTAs an SM.
            # One knob, so that pipelining under a cap is one move from a
            # config without it: neither half alone gained (the cap alone
            # 8.22 us against 8.26 on the add + LayerNorm of
            # ``PIPELINE_ROW_PACKET_CHOICES``).
            fields[PIPELINE_ROW_PACKETS_KEY] = EnumFragment(
                choices=PIPELINE_ROW_PACKET_CHOICES
            )
        if config_spec.cute_share_invariant_operand_sites:
            # An operand indexed by the reduction dimension alone, loaded
            # once per CTA of several rows into shared memory; bitwise
            # identical, the groups' loads against a barrier.  Offered at
            # every extent (one structural fingerprint for every shape, which
            # ``autotune_multi`` needs), live and seeded only where
            # ``record_share_invariant_operand_fires`` finds its layout.
            fields["cute_share_invariant_operands"] = BooleanFragment()
        if config_spec.cute_async_load_pipeline_enabled:
            fields["cute_async_load_stages"] = EnumFragment(choices=(0, 3, 4, 5))
            fields["cute_async_load_lookahead"] = EnumFragment(choices=(4, 2, 3))
            fields["cute_async_load_group_rows"] = EnumFragment(choices=(2, 4))
            fields["cute_async_load_cache"] = EnumFragment(choices=("cg", "ca"))
            fields["cute_async_store_policy"] = EnumFragment(
                choices=(
                    ("default", "l2_evict_last")
                    if config_spec.cute_l2_evict_last_store_policy_supported
                    else ("default",)
                )
            )
        if config_spec.cute_bf16x2_recurrence_enabled:
            fields["cute_bf16x2_recurrence"] = BooleanFragment()
        # The split-K workspace proof holds for the atomic example and
        # for plain tcgen05 GEMM stores alike; the latter has no
        # collective ``matmul_facts``, so the knobs live outside them.
        fields.update(workspace_search_fields(config_spec))
        if ragged_k_facts_of(config_spec) is not None:
            fields.update(ragged_k_search_fields())
        sm100_ragged_facts = ragged_k_sm100_facts_of(config_spec)
        if sm100_ragged_facts is not None:
            fields.update(
                ragged_k_sm100_search_fields(
                    sm100_ragged_facts,
                    lock_active=ragged_k_facts_of(config_spec) is None,
                )
            )
        if config_spec.matmul_facts:
            if (
                config_spec.cute_grouped_rna_k_choices
                or config_spec.cute_grouped_warp_tf32_available
            ):
                fields[CUTE_MMA_F32_CONVERSION_KEY] = EnumFragment(
                    choices=(CUTE_MMA_F32_AUTO,)
                    + (
                        (CUTE_MMA_F32_TMA_RN,)
                        if config_spec.cute_grouped_rna_k_choices
                        else ()
                    )
                    + (
                        (CUTE_MMA_F32_WARP_RAW,)
                        if config_spec.cute_grouped_warp_tf32_available
                        else ()
                    ),
                    search_choices=(CUTE_MMA_F32_AUTO,)
                    if explicit_pdl_or_assertion
                    else None,
                )
            if config_spec.cute_grouped_rna_k_choices:
                fields[GROUPED_RNA_WARPS_KEY] = EnumFragment(
                    choices=GROUPED_RNA_WARPS,
                    search_choices=(0,) if explicit_pdl_or_assertion else None,
                )
                fields[GROUPED_RNA_K_KEY] = EnumFragment(
                    choices=config_spec.cute_grouped_rna_k_choices
                )
                if config_spec.cute_grouped_rn_two_stage_ctas:
                    fields[GROUPED_RNA_STAGES_KEY] = EnumFragment(choices=(0, 2))
                    fields[GROUPED_RNA_RESIDENT_CTAS_KEY] = EnumFragment(
                        choices=config_spec.cute_grouped_rn_two_stage_ctas
                    )
                if config_spec.cute_grouped_wrapped_descriptors_available:
                    fields[DESCRIPTOR_KEY] = EnumFragment(choices=(DYNAMIC, WRAPPED))
                if config_spec.cute_grouped_block_prefix_recipes:
                    fields[GROUPED_PREFIX_SCAN_KEY] = EnumFragment(
                        choices=GROUPED_PREFIX_SCANS
                    )
            if config_spec.cute_split_k_cluster_facts is not None:
                fields[SPLIT_K_SCHEDULE_KEY] = EnumFragment(
                    SPLIT_K_SCHEDULES,
                    search_choices=("legacy",) if explicit_pdl_or_assertion else None,
                )
                fields[SPLIT_K_FINALIZER_KEY] = EnumFragment(FINALIZER_WARPS)
            if config_spec.cute_collective_knobs_enabled:
                fields["cute_collective_mma"] = (
                    EnumFragment((False, True), search_choices=(False,))
                    if assertion
                    else BooleanFragment()
                )
                fields["cute_collective_static_layouts"] = BooleanFragment()
                capability = config_spec.target_device_capability
                native_collective = capability is not None and capability[0] == 10
                # The gathered pipeline's knobs open where the compiler
                # seeded it, also on a binding whose gathered seeds were
                # withheld for its operand layouts
                # (``cute_gathered_mma_seeded``): knobs that only the kept
                # seeds opened would change the search space
                # (``structural_fingerprint``) with the operands' sizes and
                # alignment.
                gathered_collective = (
                    native_collective and config_spec.cute_gathered_mma_seeded
                )
                fields["cute_collective_compute"] = EnumFragment(
                    choices=("warp", "tcgen05", "tma_gather")
                    if native_collective
                    else ("warp",),
                    search_choices=("warp", "tcgen05", "tma_gather")
                    if gathered_collective
                    else ("warp", "tcgen05")
                    if native_collective
                    else ("warp",),
                )
                fields["cute_collective_native_seeded"] = (
                    BooleanFragment()
                    if native_collective
                    else EnumFragment(choices=(False,))
                )
                fields["cute_collective_tmem_seed"] = (
                    BooleanFragment()
                    if native_collective
                    else EnumFragment(choices=(False,))
                )
                fields["cute_collective_tmem_a"] = (
                    BooleanFragment()
                    if native_collective
                    else EnumFragment(choices=(False,))
                )
                fields["cute_collective_stages"] = EnumFragment(choices=(1, 2, 3, 4))
                fields["cute_collective_copy"] = EnumFragment(
                    choices=("scalar", "async", "async_cached")
                )
                fields["cute_collective_recipe"] = EnumFragment(
                    choices=("scalar", "vector", "vector_unrolled")
                )
                fields["cute_collective_operand_packets"] = EnumFragment(
                    choices=(False, True),
                    search_choices=(False, True)
                    if any(
                        fact.lhs_dtype == torch.float32
                        for fact in config_spec.matmul_facts
                    )
                    else (False,),
                )
                fields["cute_collective_epilogue"] = EnumFragment(
                    choices=("scalar", "vector", "vector_unrolled")
                )
                fields["cute_gathered_mma_n"] = EnumFragment(
                    choices=(256, 128, 512),
                    search_choices=(256, 128, 512) if gathered_collective else (256,),
                )
                fields["cute_gathered_mma_stages"] = EnumFragment(
                    choices=(3, 2, 4),
                    search_choices=(3, 2, 4) if gathered_collective else (3,),
                )
        if config_spec.cute_proven_bounds_enabled:
            fields["cute_proven_bounds"] = BooleanFragment()
        if config_spec.cute_masked_packet_sites:
            # The kernel's structure opens it: a masked access through a
            # device pointer, whatever index type the binding resolved (the
            # bindings of one ``autotune_multi`` call share this layout).
            # Off in a config that does not name it.
            fields[CUTE_MASKED_PACKETS_KEY] = BooleanFragment()
        if config_spec.cute_warp_aggregated_atomics_enabled:
            fields["cute_warp_aggregated_atomics"] = BooleanFragment()
        if config_spec.cute_privatize_atomics_enabled:
            fields["cute_privatize_atomics"] = BooleanFragment()
        if config_spec.cute_atomic_add_slots_enabled:
            fields[ATOMIC_ADD_SLOTS_KEY] = EnumFragment(
                choices=ATOMIC_ADD_SLOTS_CHOICES
            )
        carry_row = cute_lane_carry_row(config_spec) is not None
        if len(config_spec.cute_lane_layouts) > 0 and not config_spec.matmul_facts:
            # The kernel's structure opens it, not its seeds: a max, a min or
            # an ``any`` the knob reduces natively (``cute_native_redux_sites``),
            # which its seeds (the masked rolled cluster's and the one-warp
            # persistent row's) require too.  A search space that followed
            # the seeds would depend on the extent and break
            # ``autotune_multi``, which shares configs across the shapes of
            # one structural fingerprint.
            fields["cute_warp_fp32_redux"] = EnumFragment(
                (False, True),
                search_choices=(
                    (False, True) if config_spec.cute_native_redux_sites else (False,)
                ),
            )
            for key in (
                "cute_independent_reduction",
                "cute_cluster_warp_online",
                "cute_register_row",
                "cute_register_row_tensor_copy",
                "cute_scalar_epilogue",
                "cute_scalar_epilogue_keep_inputs",
                "cute_scalar_epilogue_owner_fold",
                "cute_register_tile_warp_fold",
                "cute_register_tile_cooperative_fold",
                "cute_register_tile_store_first",
                "cute_replicated_reduction",
                "cute_vector_packet_unroll",
                "cute_unpadded_rows",
                "cute_grid_lane_jam",
                "cute_scratch_forwarding",
            ):
                # A workspace a later sweep reads back beside the lane jam's
                # operand opens ``cute_scratch_forwarding``: the kernel's
                # structure, so the search space is the same at every extent
                # (its twin seeds it only where the jam seed's reloads stay
                # in registers).
                seeded = any(
                    seed.config.get(key) is True
                    for seed in config_spec.compiler_seed_configs
                ) or (
                    key == "cute_scratch_forwarding"
                    and config_spec.cute_scratch_forwarding_sites
                )
                fields[key] = EnumFragment(
                    (False, True),
                    search_choices=(False, True) if seeded else (False,),
                )
            if (
                cute_lone_row_reduction(config_spec, config_spec.cute_vector_widths)
                is not None
                or cute_lone_row_reduction(
                    config_spec,
                    config_spec.cute_reduction_reloads,
                    config_spec.cute_vector_widths,
                    rollable=True,
                )
                is not None
                or carry_row
            ):
                # Its seeds plant only where whole warps cover the row; the
                # kernel's structure opens it, as for ``cute_lane_unroll``,
                # so the search space is the same at every extent: a lone
                # row, or a row under a device loop whose lanes carry values
                # through it (``cute_lane_carry_row``; the vector row of
                # ``CuteLaneCarryRowHeuristic``).  A row one
                # ``reduction_loops`` slot may roll is seeded persistent too
                # (``CutePersistentUnpaddedRowsHeuristic``), so its structure
                # opens the knob as well.
                fields["cute_unpadded_rows"] = EnumFragment(
                    (False, True), search_choices=(False, True)
                )
            # One compare per vector where a lane index meets a bound that
            # is a multiple of the vector width; its only numeric effect is
            # FMA contraction.  Searched on every such kernel, with knob-on
            # witnesses on the first vector seeds (``register_coverage_groups``).
            fields["cute_uniform_lane_compares"] = BooleanFragment()
        if _cute_fragment_mma_searchable(config_spec):
            # The GEMV dot on mma.sync fragments; configs whose thread
            # layout cannot take it normalize to False.
            fields[FRAGMENT_MMA_KEY] = EnumFragment((False, True))
        if _cute_dot_ring_searchable(config_spec):
            # The GEMV dot through a cp.async ring on mma.sync; the
            # normalizer repairs the stage / split knobs to a fitting
            # pair and makes the knob inert where the layout cannot
            # take the ring.
            fields[RING_MMA_KEY] = EnumFragment((False, True))
            fields[RING_STAGES_KEY] = EnumFragment(RING_STAGE_CHOICES)
            fields[RING_SPLIT_KEY] = EnumFragment(RING_SPLIT_CHOICES)
        if len(config_spec.cute_lane_layouts) > 0 and (
            not config_spec.matmul_facts or _cute_fragment_mma_valid(config_spec)
        ):
            # The seeds that sink a reduction of integers open neither knob
            # (``cute_strided_integer_sites``).  Such a kernel can have two more
            # kinds of sunk seeds, the staged ones and those by the strides below,
            # which open none either: the others are for kernels with a serial loop
            # or without a reduction.
            integers = config_spec.cute_strided_integer_sites
            # A batched layout change whose stores can be staged sinks on the
            # kernel's structure (below): its staged seed opens no knob by
            # being planted, and not the unroll that a sunk seed brings. Nor
            # does a layout by the strides (``cute_tile_packets``).
            sink_seeded = not integers and any(
                seed.config.get("cute_vloop_sink") is True
                and seed not in config_spec.cute_tile_packet_seeds
                and not (
                    config_spec.cute_staged_batched_store_sites
                    and seed.config.get("cute_staged_store") is True
                )
                for seed in config_spec.compiler_seed_configs
            )
            unroll_seeded = any(
                cast("int", seed.config.get("cute_lane_unroll", 1)) > 1
                and not (integers and seed.config.get("cute_vloop_sink"))
                # A seed of ``cute_loads_first_seeds`` opens nothing, and neither
                # does a copy of one with a further setting
                # (``add_signed_bitfield_seeds``).
                and not any(
                    first.config.items() <= seed.config.items()
                    for first in config_spec.cute_loads_first_seeds
                )
                for seed in config_spec.compiler_seed_configs
            )
            # A reduction over a strided full slice opens both knobs at every
            # extent: the strided seeds that sink it fit only some extents,
            # and a knob only they opened would change the search space
            # (``structural_fingerprint``) between shapes.
            # So does a flattened gather along one tile stored along another
            # (its register-tile seeds fit only some aligned shapes).
            sink_open = (
                sink_seeded
                or config_spec.cute_strided_reduction_sites
                or config_spec.cute_lane_gather_store_sites
            )
            # The structure of a batched layout change whose stores can be
            # staged (``staged_batched_store_sites``) opens the sink at
            # every shape as well, and that alone: under the lanes of the
            # store's tile the sunk V-loop gives a thread one packet of the
            # load's tile per lane, the layout the staged store is for, and
            # a seed of that layout fits only some shapes.
            fields["cute_vloop_sink"] = EnumFragment(
                (False, True),
                search_choices=(False, True)
                if sink_open or config_spec.cute_staged_batched_store_sites
                else (False,),
            )
            # A lone persistent row walks synthetic lanes at many extents
            # and threads (``CutePersistentLaneUnrollHeuristic`` seeds the
            # masked ones): its kernel structure opens the knob, so the
            # search space is the same at every extent.  So does a row under
            # a device loop (``cute_lane_carry_row``): a tile of the loop on
            # one thread is a lane loop of rows, whose loads the unroll
            # issues ahead of the first row's reductions
            # (``lane_loops/tile_trips.py``).  And so does a pointwise
            # kernel with a guarded-lane site
            # (``pointwise_guarded_lane_sites``: a load under an
            # ``extra_mask`` or through a computed or gathered coordinate),
            # a structural proxy for lanes of element loads: such a load is
            # an element load wherever its mask or coordinate varies along
            # the lane or its rows take no packets, so a thread with several
            # lanes loads, computes and stores them one after the other, and
            # the unroll issues every lane's loads first.  (Plain tile loads
            # on rows without packets form the same lane loops; the
            # predicate says why their search stays closed.)  And so does a
            # row scanned in packets: the knob is the packets of a round
            # (``cute/packet_scans.py``), at the extents without a packet too.
            # And so does a
            # kernel that reduces beside a store through such a coordinate
            # (``reducing_gathered_store_sites``): the sweep that stores
            # along the tile it gathers takes the lanes of a thread as
            # packets under a guard, one after the other, and the unroll
            # issues those packets first too (``unroll_lane_loads``: the
            # packets that lead a guarded branch).
            # And so does an atomic add with slots, whose seed unrolls the rows
            # but fits only some lengths of them (``CuteAtomicAddSlotsHeuristic``).
            fields["cute_lane_unroll"] = EnumFragment(
                _CUTE_LANE_UNROLL_CHOICES,
                search_choices=_CUTE_LANE_UNROLL_CHOICES
                if sink_open
                or unroll_seeded
                or cute_lone_row_reduction(config_spec) is not None
                or carry_row
                or pointwise_guarded_lane_sites(config_spec)
                or config_spec.cute_packet_scan_block_ids
                or reducing_gathered_store_sites(config_spec)
                or config_spec.cute_atomic_add_slots_enabled
                else (1,),
            )
        # A launch attribute plus one wait, live on every kernel of
        # this branch (the tcgen05 family, whose own waits and plans
        # leave it inert, builds its fields above; the fused flash
        # backward adds the same two fields to its own branch).
        pdl_fields(config_spec, fields)
        if config_spec.cute_rng_packet_enabled:
            fields["cute_rng_packet"] = BooleanFragment()
        if config_spec.cute_packet_prefetch_enabled:
            fields["cute_packet_prefetch"] = EnumFragment(choices=(0, 2, 4, 8))
        capability = config_spec.target_device_capability
        if config_spec.matmul_facts and capability is not None and capability[0] >= 8:
            chain_seeded = any(
                seed.config.get("cute_register_chain") is True
                for seed in config_spec.compiler_seed_configs
            )
            fields["cute_register_chain"] = EnumFragment(
                (False, True),
                search_choices=(False, True)
                if chain_seeded and not assertion
                else (False,),
            )
        if config_spec.cute_simt_mma_enabled:
            from ..simt_gemm import SIMT_MMA_K_GROUPS
            from ..simt_gemm import SIMT_MMA_K_GROUPS_KEY
            from ..simt_gemm import SIMT_MMA_PACKED
            from ..simt_gemm import simt_mma_layouts

            layouts = simt_mma_layouts(capability)
            fields["cute_simt_mma"] = EnumFragment((False, True))
            fields["cute_simt_mma_layout"] = EnumFragment(layouts)
            if SIMT_MMA_PACKED in layouts:
                fields[SIMT_MMA_K_GROUPS_KEY] = EnumFragment(SIMT_MMA_K_GROUPS)
        # CuTe's SIMT search normally has no pid_type coordinate.  A
        # metadata-specialized compiler seed may nevertheless prove one
        # exact 3-D ``xyz`` launch safe after the earlier, deliberately
        # conservative grid-size gate rejected it.  Preserve that seed
        # through flatten/unflatten while keeping ``xyz`` out of random
        # search when it is absent from ``allowed_pid_types``.
        if config_spec.supports_config_key("pid_type") and any(
            seed.config.get("pid_type") == "xyz"
            for seed in config_spec.compiler_seed_configs
        ):
            searchable_pid_types = tuple(
                pid_type
                for pid_type in config_spec.allowed_pid_types
                if pid_type in ("flat", "xyz")
            )
            if searchable_pid_types:
                choices = tuple(dict.fromkeys((*searchable_pid_types, "xyz")))
                fields["pid_type"] = EnumFragment(
                    choices,
                    search_choices=searchable_pid_types,
                )
        # Thread-block cluster width for SIMT reduction kernels:
        # splits a whole-extent lane-looped axis across cluster
        # CTAs (register-resident slices) with a DSM cluster
        # reduce.  Ignored (cluster 1) when the config shape
        # doesn't qualify — see
        # ``cute/lane_cluster_split.py::apply_cluster_split``.
        if (
            config_spec.supports_config_key("cute_cluster_n")
            and len(config_spec.cute_lane_layouts) > 0
            and not config_spec.matmul_facts
        ):
            fields["cute_cluster_n"] = EnumFragment(choices=(1, 2, 4, 8, 16))
        # Minimum resident CTAs per SM (ptxas ``minnctapersm``):
        # caps registers per thread so more CTAs fit, trading
        # spills for occupancy.  0 leaves ptxas free.  6 caps
        # 128-thread CTAs at 80 registers (24 warps/SM); measured
        # on B200 softmax rows, one extra resident CTA beats ~10
        # spilled registers.  8 and 10 cap them at 64 and 48
        # registers (32 and 40 warps/SM): a latency-bound
        # pointwise chain that ptxas leaves at 60 registers
        # (better-benchmark's gsw_dHdT, one element per thread)
        # measured faster at 48.  5 and 7 are those caps for
        # 256-thread CTAs (51 and 36 registers): a row held in
        # registers at 32 bf16 elements a thread, which ptxas
        # leaves at 64 registers (4 CTAs per SM), ran 4% faster
        # at 5 (48 registers, nothing spilled) and 11% and 72%
        # slower at 6 and 7, which spill (RMSNorm bf16
        # [32768, 8192] on GB300: 162.5, 155.7, 180.3 and 280.1 us
        # per call).  The count that helps is the one just short
        # of spilling, so every count a CTA size can reach is a
        # choice.  A count the block cannot reach (more than 2048
        # threads per SM) is ignored by ptxas, as 6 already is for
        # 512 threads.  A count is also a grant: at 0 ptxas holds the
        # registers under occupancy thresholds of its own, issuing some
        # of a block's loads behind the arithmetic on the first ones,
        # and under a count it can take registers up to the cap to
        # issue them ahead of their uses.  A kernel that needs fewer
        # than the cap can so end with more registers, and fewer
        # resident CTAs, than at 0; many assemble to the same code
        # (``CuteLaneCarryOneWaveHeuristic`` and
        # ``CuteStridedLaunchBoundHeuristic`` have the measurements).
        # 32 is the count for a CTA of one warp, which the counts up to
        # 10 leave more than 200 registers: an SM holds 32 CTAs at most
        # (``MAX_RESIDENT_CTAS_PER_SM``), and 32 one-warp CTAs fit when a
        # thread has 64 registers.  The row partials of a split BatchNorm
        # over [401408, 144] bf16 (better-benchmark's
        # var_mean_mean_e790938418f4: 8 channels by 4 row threads a CTA,
        # 16 loads a trip ahead of their sums), which ptxas leaves at 77
        # registers and 26 CTAs an SM, read 53.4 to 55.3 us under the
        # counts from 0 to 28 and 51.9 to 52.3 under 32 on a GB300 (L2
        # flushed before every call), the same results.  Five more
        # one-warp statistics kernels of that suite read from 0.5 us less
        # to 1.0 us more under it (of 28 and of 43 us): a choice, not a
        # default.  It caps a two-warp CTA at 32 registers, which spills
        # (two kernels: 7 us to 23, 28 to 55), and ptxas ignores it for
        # larger ones.
        if (
            config_spec.supports_config_key("cute_min_blocks_per_mp")
            and len(config_spec.cute_lane_layouts) > 0
            and not config_spec.matmul_facts
        ):
            fields["cute_min_blocks_per_mp"] = EnumFragment(
                choices=(0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 32)
            )
        # Several one-element grid tiles per CTA (thread sub-groups):
        # tiny-tile kernels are CTA-dispatch bound.
        if (
            config_spec.supports_config_key("cute_tiles_per_block")
            and config_spec.cute_tile_pack_counts
            and not config_spec.matmul_facts
        ):
            fields["cute_tiles_per_block"] = EnumFragment(
                choices=TILES_PER_BLOCK_CHOICES,
                search_choices=(1,) if assertion else None,
            )
    # The fused flash bodies (forward and backward) emit their own
    # epilogues; the subtiled store split rewrites the graphs the
    # attention matchers read, so the knob leaves the search space.
    if (
        not config_spec.cute_flash_search_enabled
        and not config_spec.cute_flash_bwd_search_enabled
        and config_spec.epilogue_subtile_autotune_choices is not None
    ):
        fields["epilogue_subtile"] = EnumFragment(
            choices=config_spec.epilogue_subtile_autotune_choices
        )
    if config_spec.cute_chunk_recurrence_dv_partitions is not None:
        fields[CUTE_CHUNK_RECURRENCE_DV_PARTITIONS_KEY] = (
            config_spec.cute_chunk_recurrence_dv_partitions
        )
    if config_spec.cute_chunk_recurrence_register_cap is not None:
        fields[CUTE_CHUNK_RECURRENCE_REGISTER_CAP_KEY] = (
            config_spec.cute_chunk_recurrence_register_cap
        )
    if config_spec.cute_gdn_recurrence_stages is not None:
        fields[CUTE_GDN_RECURRENCE_STAGES_KEY] = config_spec.cute_gdn_recurrence_stages
    if config_spec.cute_gdn_recurrence_epilogue_warps is not None:
        fields[CUTE_GDN_RECURRENCE_EPILOGUE_WARPS_KEY] = (
            config_spec.cute_gdn_recurrence_epilogue_warps
        )
    if config_spec.cute_gdn_recurrence_token_groups is not None:
        fields[CUTE_GDN_RECURRENCE_TOKEN_GROUPS_KEY] = (
            config_spec.cute_gdn_recurrence_token_groups
        )
    if config_spec.cute_gdn_recurrence_mma_m is not None:
        fields[CUTE_GDN_RECURRENCE_MMA_M_KEY] = config_spec.cute_gdn_recurrence_mma_m
    if config_spec.cute_mma_dag is not None:
        fields[MMA_DAG_KEY] = config_spec.cute_mma_dag
        assert config_spec.cute_mma_dag_warps is not None
        assert config_spec.cute_mma_dag_stages is not None
        assert config_spec.cute_mma_dag_store is not None
        assert config_spec.cute_mma_dag_exchange is not None
        pass_warps_fragment = config_spec.cute_mma_dag_pass_warps
        assert pass_warps_fragment is not None
        loads_fragment = config_spec.cute_mma_dag_loads
        assert loads_fragment is not None
        derived_fragment = config_spec.cute_mma_dag_derived
        assert derived_fragment is not None
        epilogue_fragment = config_spec.cute_mma_dag_epilogue
        assert epilogue_fragment is not None
        lookahead_fragment = config_spec.cute_mma_dag_lookahead
        assert lookahead_fragment is not None
        chain_groups_fragment = config_spec.cute_mma_dag_chain_groups
        if chain_groups_fragment is not None:
            fields[MMA_DAG_CHAIN_GROUPS_KEY] = chain_groups_fragment
        fields[MMA_DAG_WARPS_KEY] = config_spec.cute_mma_dag_warps
        fields[MMA_DAG_STAGES_KEY] = config_spec.cute_mma_dag_stages
        fields[MMA_DAG_STORE_KEY] = config_spec.cute_mma_dag_store
        fields[MMA_DAG_EXCHANGE_KEY] = config_spec.cute_mma_dag_exchange
        fields[MMA_DAG_PASS_WARPS_KEY] = pass_warps_fragment
        v_lag_fragment = config_spec.cute_mma_dag_v_lag
        if v_lag_fragment is not None:
            fields[MMA_DAG_V_LAG_KEY] = v_lag_fragment
        sleep_fragment = config_spec.cute_mma_dag_sleep_waits
        if sleep_fragment is not None:
            fields[MMA_DAG_SLEEP_WAITS_KEY] = sleep_fragment
        retirement_fragment = config_spec.cute_mma_dag_early_tmem_retirement
        if retirement_fragment is not None:
            fields[MMA_DAG_EARLY_TMEM_RETIREMENT_KEY] = retirement_fragment
        query_fragment = config_spec.cute_mma_dag_query_tma
        if query_fragment is not None:
            fields[MMA_DAG_QUERY_TMA_KEY] = query_fragment
        metadata_fragment = config_spec.cute_mma_dag_value_metadata_skip
        if metadata_fragment is not None:
            fields[MMA_DAG_VALUE_METADATA_SKIP_KEY] = metadata_fragment
        overlap_fragment = config_spec.cute_mma_dag_value_metadata_read_overlap
        if overlap_fragment is not None:
            fields[MMA_DAG_VALUE_METADATA_READ_OVERLAP_KEY] = overlap_fragment
        probability_fragment = config_spec.cute_mma_dag_probability_schedule
        if probability_fragment is not None:
            fields[MMA_DAG_PROBABILITY_SCHEDULE_KEY] = probability_fragment
        key_clip_fragment = config_spec.cute_mma_dag_key_clip
        if key_clip_fragment is not None:
            fields[MMA_DAG_KEY_CLIP_KEY] = key_clip_fragment
        # A config without these keys runs one unit per CTA and equal shares,
        # the fragments' defaults (``_normalize_partition`` drops both).
        partition_fragment = config_spec.cute_mma_dag_partition
        if partition_fragment is not None:
            fields[MMA_DAG_PARTITION_KEY] = partition_fragment
        skew_fragment = config_spec.cute_mma_dag_partition_skew
        if skew_fragment is not None:
            fields[MMA_DAG_PARTITION_SKEW_KEY] = skew_fragment
        quotas_fragment = config_spec.cute_mma_dag_register_quotas
        if quotas_fragment is not None:
            fields[MMA_DAG_REGISTER_QUOTAS_KEY] = quotas_fragment
        # A config without the key has no boundary prefetch, the fragment's
        # default, which normalization drops again.
        prefetch_fragment = config_spec.cute_mma_dag_boundary_prefetch
        if prefetch_fragment is not None:
            fields[MMA_DAG_BOUNDARY_PREFETCH_KEY] = prefetch_fragment
        # Nor a depth of it in a cold launch.
        cold_fragment = config_spec.cute_mma_dag_boundary_prefetch_cold
        if cold_fragment is not None:
            fields[MMA_DAG_BOUNDARY_PREFETCH_COLD_KEY] = cold_fragment
        # Nor a distance of the balanced partition's range-ahead prefetch.
        ahead_fragment = config_spec.cute_mma_dag_boundary_prefetch_ahead
        if ahead_fragment is not None:
            fields[MMA_DAG_BOUNDARY_PREFETCH_AHEAD_KEY] = ahead_fragment
        # Likewise the tail release's own lead of four pages.
        lead_fragment = config_spec.cute_mma_dag_release_lead
        if lead_fragment is not None:
            fields[MMA_DAG_RELEASE_LEAD_KEY] = lead_fragment
        # And the raw V ring's own depth of two pages.
        ring_fragment = config_spec.cute_mma_dag_value_ring
        if ring_fragment is not None:
            fields[MMA_DAG_VALUE_RING_KEY] = ring_fragment
        # Counted in pages, not in tiles.
        ring_tiles_fragment = config_spec.cute_mma_dag_value_ring_tiles
        if ring_tiles_fragment is not None:
            fields[MMA_DAG_VALUE_RING_TILES_KEY] = ring_tiles_fragment
        # And the source's own page order.
        order_fragment = config_spec.cute_mma_dag_page_order
        if order_fragment is not None:
            fields[MMA_DAG_PAGE_ORDER_KEY] = order_fragment
        # And the reversed walk's own place for its clipped page.
        clipped_lead_fragment = config_spec.cute_mma_dag_clipped_page_lead
        if clipped_lead_fragment is not None:
            fields[MMA_DAG_CLIPPED_PAGE_LEAD_KEY] = clipped_lead_fragment
        # Who looks for the other parts of a split unit when a CTA runs its
        # lowest part: the compute group, which a config without the key
        # has, or the CTA's spare warp.
        look_fragment = config_spec.cute_mma_dag_partition_look
        if look_fragment is not None:
            fields[MMA_DAG_PARTITION_LOOK_KEY] = look_fragment
        fields[MMA_DAG_LOADS_KEY] = loads_fragment
        slot_release_fragment = config_spec.cute_mma_dag_slot_release
        if slot_release_fragment is not None:
            fields[MMA_DAG_SLOT_RELEASE_KEY] = slot_release_fragment
        unroll_fragment = config_spec.cute_mma_dag_unroll
        if unroll_fragment is not None:
            fields[MMA_DAG_UNROLL_KEY] = unroll_fragment
        # (Locals: the type checker's attribute narrowing does not
        # reach this far into the function.)
        aux_fragment = config_spec.cute_mma_dag_aux
        if aux_fragment is not None:
            fields[MMA_DAG_AUX_KEY] = aux_fragment
        fields[MMA_DAG_DERIVED_KEY] = derived_fragment
        fields[MMA_DAG_EPILOGUE_KEY] = epilogue_fragment
        fields[MMA_DAG_LOOKAHEAD_KEY] = lookahead_fragment
        persistent_fragment = config_spec.cute_mma_dag_persistent
        if persistent_fragment is not None:
            fields[MMA_DAG_PERSISTENT_KEY] = persistent_fragment
        prefetch_fragment = config_spec.cute_mma_dag_ring_prefetch
        if prefetch_fragment is not None:
            fields[MMA_DAG_RING_PREFETCH_KEY] = prefetch_fragment
        settle_fragment = config_spec.cute_mma_dag_fixup_settle
        if settle_fragment is not None:
            fields[MMA_DAG_FIXUP_SETTLE_KEY] = settle_fragment
        side_fragment = config_spec.cute_mma_dag_side
        if side_fragment is not None:
            fields[MMA_DAG_SIDE_KEY] = side_fragment
        cluster_fragment = config_spec.cute_mma_dag_cluster
        if cluster_fragment is not None:
            fields[MMA_DAG_CLUSTER_KEY] = cluster_fragment
        split_fragment = config_spec.cute_mma_dag_split
        if split_fragment is not None:
            fields[MMA_DAG_SPLIT_KEY] = split_fragment
    rsb_fragment = config_spec.cute_register_subblocks
    if rsb_fragment is not None:
        fields[RSB_KEY] = rsb_fragment
        fields.update(
            (rsb_key, rsb_knob)
            for rsb_key, rsb_knob in (
                (RSB_WARPS_KEY, config_spec.cute_register_subblocks_warps),
                (RSB_PREFETCH_KEY, config_spec.cute_register_subblocks_prefetch),
                (RSB_MASK_KEY, config_spec.cute_register_subblocks_mask),
                (RSB_COLSIDE_KEY, config_spec.cute_register_subblocks_colside),
                (RSB_ROLL_KEY, config_spec.cute_register_subblocks_roll),
            )
            if rsb_knob is not None
        )
    if config_spec.cute_chunk_prepare_schedule is not None:
        fields[CUTE_CHUNK_PREPARE_SCHEDULE_KEY] = (
            config_spec.cute_chunk_prepare_schedule
        )
    if config_spec.cute_affine_scan_schedule is not None:
        fields[CUTE_AFFINE_SCAN_SCHEDULE_KEY] = config_spec.cute_affine_scan_schedule
    if (
        config_spec.cute_scaled_mma_available
        and config_spec.target_device_capability is not None
        and config_spec.target_device_capability[0] == 10
    ):
        fields.update(
            (
                key,
                EnumFragment(
                    choices=(False,)
                    if key == "cute_scaled_fused_scales"
                    and not config_spec.cute_mxfp8_fused_scales_available
                    # The reduced scale team is a search choice of the batched
                    # grid only; elsewhere it stays an explicit request.
                    else tuple(v for v in choices if v != "fused_active")
                    if key == "cute_scaled_prepare"
                    and not batched_block_scaled_grid(config_spec)
                    else (False,)
                    if key in ("cute_scaled_sf_tma", "cute_scaled_sf_inplace")
                    and not config_spec.cute_mxfp8_sf_tma_available
                    else ("default",)
                    if key == "cute_scaled_epilogue_mode"
                    and not config_spec.cute_mxfp8_tma_output_available
                    else tuple(value for value in choices if value != 64)
                    if config_spec.cute_mxfp8_mma_available
                    and key == "cute_scaled_tile_k"
                    else choices
                ),
            )
            for key, choices in block_scaled_choices(
                mxfp8=config_spec.cute_mxfp8_mma_available,
                batched=batched_block_scaled_grid(config_spec),
                gated_lane_pairs=config_spec.tcgen05.gated_lane_pairs_available,
                placement=possible_row_placement(config_spec),
                single_output=len(config_spec.store_indices) == 1,
                batched_mxfp8=config_spec.tcgen05.batched_mxfp8_available,
                k_prefix_block=config_spec.tcgen05.batched_mxfp8_k_block,
                gate_window=config_spec.tcgen05.gate_window,
                flat_store=config_spec.tcgen05.batched_mxfp8_flat_store,
                direct_2d=config_spec.tcgen05.direct_2d_scaled_offered,
                direct_2d_dot=config_spec.tcgen05.direct_2d_dot_format,
                dual_b=config_spec.tcgen05.direct_2d_dual_b,
            ).items()
        )
    elif (
        config_spec.cute_sm120_block_scaled_available
        and config_spec.target_device_capability is not None
        and config_spec.target_device_capability[0] == 12
    ):
        # SM120 native block-scaled plans (``sm120_block_scaled_plan``): their own knobs, native first.
        search = sm120_search_choices(
            config_spec.cute_sm120_w4a8_shape,
            config_spec.num_sm,
            w4a8_predecoded=config_spec.cute_sm120_w4a8_predecoded,
        )
        fields.update(
            (key, EnumFragment(choices=choices, search_choices=search.get(key)))
            for key, choices in sm120_block_scaled_choices(
                config_spec.cute_sm120_block_scaled_tile_k,
                config_spec.cute_sm120_w4a8_shape,
                native_only=config_spec.cute_sm120_block_scaled_native_only,
            ).items()
        )
    if config_spec.cute_nvfp4_attention_available:
        # SM120 NVFP4-KV prefill attention (``nvfp4_attention_sm120``)
        fields.update(
            (key, EnumFragment(choices=choices))
            for key, choices in NVFP4_ATTENTION_CHOICES.items()
        )
    if config_spec.cute_bf16_kv_attention_available:
        # BF16-KV pool prefill attention (``bf16_kv_attention``)
        fields.update(
            (key, EnumFragment(choices=choices))
            for key, choices in BF16_KV_ATTENTION_CHOICES.items()
        )
    if (
        config_spec.supports_config_key("cute_min_blocks_per_mp")
        and config_spec.tcgen05.search_enabled
        and config_spec.tcgen05.prologue_active
        and config_spec.tcgen05.swap_ab
        and surface.tmem_a_state_eligible(config_spec.tcgen05)
    ):
        fields["cute_min_blocks_per_mp"] = EnumFragment(choices=(0, 1, 2))
    elif config_spec.cute_matmul_min_blocks_search_enabled:
        fields["cute_min_blocks_per_mp"] = EnumFragment(choices=(0, 1))
    if (
        config_spec.supports_config_key("pid_type")
        and "pid_type" not in fields
        and (
            config_spec.allowed_pid_types[0] != "flat"
            or (
                config_spec.cute_ordered_phase_pid_search
                and len(config_spec.allowed_pid_types) > 1
            )
        )
    ):
        # SIMT normally omits this coordinate and defaults to flat.
        # Non-ordered barriers can disallow flat. Ordered barriers keep this
        # coordinate even when captured reductions or CTA-local atomics need
        # flat launches for the conservative reference.
        fields["pid_type"] = EnumFragment(config_spec.allowed_pid_types)
    if (cross_loop := config_spec.cross_loop_pipeline) is not None:
        fields["cross_loop_pipeline"] = cross_loop
        companion = companion_state_of(config_spec)
        if companion is not None and companion.roots is not None:
            fields.update(companion_search_fields(companion))
    fields.update(loop_config_fields(config_spec))
    fields.update(config_spec.user_defined_tunables)
    if (radix := config_spec.cute_radix_selection_graph) is not None:
        fields[RADIX_ALGORITHM_KEY] = EnumFragment(choices=RADIX_ALGORITHMS)
        fields.update(
            (key, EnumFragment(choices=choices))
            for key, choices in RADIX_GEOMETRY_CHOICES.items()
        )
        fields[RADIX_HISTOGRAM_KEY] = EnumFragment(choices=RADIX_HISTOGRAM_MODES)
        fields.update(
            (key, BooleanFragment())
            for key in RADIX_BOOLEAN_KEYS
            if key != "cute_radix_valid_domain" or radix.largest
        )
        fields.update(
            (key, EnumFragment(choices=choices))
            for key, choices in RADIX_PIPELINE_CHOICES.items()
        )
    fields[CUTE_COMPILER_PIPELINE_KEY] = _COMPILER_PIPELINE_FRAGMENT
    return fields


def flatten_missing_field_default(
    config_spec: ConfigSpec, key: str, config: dict[str, object]
) -> tuple[bool, object]:
    if key == CUTE_COMPILER_PIPELINE_KEY:
        return True, CUTE_COMPILER_PIPELINE_CHOICES[0]
    if key == ACCUMULATOR_STAGES:
        return True, 1
    if key == RADIX_ALGORITHM_KEY:
        return True, "legacy"
    if key == RADIX_HISTOGRAM_KEY:
        return True, RADIX_HISTOGRAM_MODES[0]
    if key in RADIX_GEOMETRY_CHOICES:
        return True, RADIX_GEOMETRY_CHOICES[key][0]
    if key == CUTE_MASKED_PACKETS_KEY:
        return True, False
    if key == "cute_materialized_schedule":
        return True, "off"
    if key == "cute_materialized_operand_schedule":
        return True, "off"
    if key == "cute_gathered_page_stages":
        return True, 2
    if key == PHASE_PARTICIPATION_KEY:
        return True, False
    if key == STAGED_GRID_KEY:
        return True, 1
    if key in (
        GATED_LANE_PAIRS_KEY,
        RETAIN_RHS_KEY,
        ROW_SCALE_REUSE_KEY,
        "cute_fragment_private_scalar_loops",
        GRID_INIT_KEY,
        "cute_warp_row_reductions",
        UNROLL_WARP_ROWS_KEY,
        SELECTION_HANDOFF_KEY,
        SPARE_ROW_PREFETCH_KEY,
        "cute_single_row_publication",
        "cute_parallel_row_sum",
        ORDERED_COLUMN_PAIRS_KEY,
        "cute_packed_row_publication",
        "cute_cooperative_row_norm",
        EARLY_INDEXED_INPUT_KEY,
        INDEXED_ROW_EPILOGUE_KEY,
        REUSE_INDEXED_INPUT_KEY,
        DIRECT_INDEXED_PACKETS_KEY,
        STAGED_INDEXED_ROWS_KEY,
        ROW_DOT_KEY,
        COMPACT_ROWS_KEY,
    ):
        return True, False
    if key == "cute_fragment_producer_cache":
        return True, False
    if key == "cute_fragment_warp_results":
        return True, False
    if key in (
        "cute_fragment_register_loads",
        "cute_fragment_row_carry",
        "cute_fragment_half_mma",
        "cute_gathered_page_pipeline",
        "cute_gathered_page_direct_store",
        "cute_parallel_split_merge",
        "cute_fragment_warp_scan",
        "cute_fragment_topk_network",
        "cute_fragment_cta_topk",
        "cute_fragment_atomic_aggregation",
        "cute_fragment_integer_atomic_epochs",
        "cute_topk_coarse_keys",
        "cute_fragment_local_atomic_registers",
        "cute_fragment_register_snapshots",
        "cute_fragment_register_producers",
        "cute_fragment_register_warp_sums",
        "cute_fragment_scan_exports",
        "cute_fragment_warp_producer_regions",
        "cute_fragment_bounded_gather",
        "cute_fragment_published_scalars",
        "cute_fragment_skip_zero_atomics",
        "cute_fragment_atomic_consumer_fusion",
        "cute_fragment_pure_producer_regions",
        "cute_integer_loop_reduction",
        "cute_fragment_packet_loads",
        "cute_fragment_padded_rows",
        "cute_fragment_unrolled_loops",
        "cute_fragment_vector_io",
        "cute_fragment_batched_loads",
        "cute_fragment_split_k",
        "cute_fragment_mma_rows",
        "cute_fragment_slab_loads",
    ):
        return True, False
    if key == "cute_topk_key_recovery":
        return True, "direct"
    if key == "cute_fragment_threads":
        return True, 128
    if key == "cute_fragment_register_lanes":
        return True, 0
    if key in ("cute_fragment_scan", "cute_fragment_reduction"):
        return True, "serial"
    if key == "cute_fp32_dot":
        return True, "simt"
    if key == "cute_signed_bitfield_bf16":
        return True, False
    if key == "cute_exact_div_form":
        return True, CUTE_EXACT_DIV_FORMS[0]
    # The defaults normalization derives from a config's other options, each
    # from the helper normalization itself asks, so a config flattened before
    # it is normalized keeps the same meaning.
    if key == MMA_DAG_EARLY_TMEM_RETIREMENT_KEY:
        return True, paged_attention_early_retirement_default(
            config.get(MMA_DAG_PASS_WARPS_KEY)
        )
    if key in CUTE_PDL_CAPTURE_DEFAULT and _takes_capture_default(
        capture_policy_available(config_spec), config
    ):
        return True, CUTE_PDL_CAPTURE_DEFAULT[key]
    if key == MMA_DAG_KEY_CLIP_KEY and config_spec.cute_mma_dag_key_clip is not None:
        # Whole tiles under value metadata, where the fragment's own default
        # is the windowed kernel's leading clip.
        return True, key_clip_choices(config_spec, config)[0]
    if config_spec.cute_flash_search_enabled and key == FLASH_PIPELINE_FAMILY_KEY:
        return True, _resolve_cute_flash_config(config_spec, config).pipeline_family
    return surface.flatten_missing_field_default(config_spec.tcgen05, key, config)


def trim_reference_config(config_spec: ConfigSpec, config: Config) -> None:
    if surface.prologue_precopy_enabled(config_spec.tcgen05) and _prefers_precopy(
        config_spec, config.config
    ):
        config.config[TCGEN05_PROLOGUE_PRECOPY_CONFIG_KEY] = True
    # The additive finalizer choice must not change existing seed configs.
    config.config.pop(SPLIT_K_FINALIZER_KEY, None)
    if config.get(RADIX_ALGORITHM_KEY, "legacy") == "legacy":
        # Optional radix coverage represents these defaults in flat space.
        # Keep the ordinary public default and seed payloads unchanged.
        for key in RADIX_CONFIG_KEYS:
            config.config.pop(key, None)
    if (
        config_spec.cute_matmul_min_blocks_search_enabled
        or (
            config_spec.tcgen05.search_enabled
            and config_spec.tcgen05.prologue_active
            and config_spec.tcgen05.swap_ab
        )
    ) and config.get("cute_min_blocks_per_mp", 0) == 0:
        # This optional matmul coordinate has no old default Config key.
        # Keep the public default exact; flat search still represents zero.
        config.config.pop("cute_min_blocks_per_mp", None)
    _drop_inert_workspace_knobs(config)
    mma_dag_owner_reference(config_spec, config)


def seed_configs(config_spec: ConfigSpec) -> list[Config]:
    seed_configs = seeds.even_round_seed_configs(
        config_spec.tcgen05,
        seeds.ring_shift_seed_configs(
            config_spec.tcgen05,
            seeds.streamed_operand_seed_configs(
                config_spec.tcgen05, seeds.autotune_seed_configs(config_spec.tcgen05)
            ),
        ),
    )
    if config_spec.cute_flash_search_enabled:
        seed_configs.extend(cute_flash_seed_configs(config_spec))
    if config_spec.cute_flash_gated_search_enabled:
        seed_configs.extend(cute_flash_gated_seed_configs(config_spec))
    seed_configs.extend(cute_flash_bwd_seed_configs(config_spec))
    return seed_configs


def _batched_tma_slots(spec: ConfigSpec) -> tuple[int, ...]:
    # Use the batch raster's structural condition. A zero batch stride
    # removes the dense cost model, but must not split autotune_multi.
    if not (
        spec.tcgen05.search_enabled
        and spec.tcgen05.matmul_has_leading_passthrough
        and not spec.tcgen05.matmul_rhs_is_grouped
        and not spec.cute_topk_search_enabled
        and spec.supports_config_key("load_eviction_policies")
    ):
        return ()
    count = spec.load_eviction_policies.length
    if count != 2 and not (count == 3 and spec.tcgen05.exact_shape_aux_kernel_detected):
        return ()
    # A shared rank-2 input bypasses the batched TMA hint path. An
    # explicit eviction policy leaves no slot for that matrix.
    operands = {
        op.eviction_index: op.matmul_operand
        for op in spec.memory_op_facts
        if op.ndim == 3 and op.eviction_index is not None and op.matmul_operand
    }
    if len(operands) != 2 or set(operands.values()) != {"lhs", "rhs"}:
        return ()
    return tuple(operands)


def _register_rows_carry_operand_policies(spec: ConfigSpec) -> bool:
    """Whether a search of this kernel draws the register-MMA family where
    its packets carry the operand L2 policies (hinted ``cp.async``:
    ``repair._pin_warp_mma_inert_knobs``). Beside a batch's hints
    (``_batched_tma_slots``) the policies are then coordinates
    of the search, for that family's rows."""
    return spec.tcgen05.warp_mma_admitted and hinted_cp_async_available()


def _fix_batched_operand_policy_search_config(
    spec: ConfigSpec, config: dict[str, object], overrides: Mapping[str, object]
) -> tuple[str, ...]:
    """Return the operand L2 policies to ``none`` on a row of a batch's
    search that is not the register-MMA family's, where the search draws
    the policies beside the hints (``cute_flat_fields``), and name the keys
    returned. The TMA copies of such a row take the hint, and a policy
    without one is the hint's word on the same copies under a second name;
    the family's row takes no hint (``_prepare_tma_policies``). So each row
    has one coordinate for one word. The family is the one the overrides
    name, where they name one: they are layered over the row behind the fix
    pass (``_reconcile_overridden_cache_policies`` runs this again there).
    A policy the overrides name stays, and a config outside a search may
    name one on the copies (``repair._normalize_operand_l2_policy``)."""
    family = overrides.get(WARP_MMA_FAMILY_KEY, config.get(WARP_MMA_FAMILY_KEY))
    if not (
        _batched_tma_slots(spec)
        and _register_rows_carry_operand_policies(spec)
        and family != MATMUL_FAMILY_WARP_MMA
    ):
        return ()
    returned = tuple(
        key
        for key in TCGEN05_L2_POLICY_CONFIG_KEYS
        if key not in overrides
        and config.get(key, TCGEN05_L2_POLICY_NONE) != TCGEN05_L2_POLICY_NONE
    )
    for key in returned:
        config[key] = TCGEN05_L2_POLICY_NONE
    return returned


def _reconcile_overridden_cache_policies(
    spec: ConfigSpec, config: dict[str, object], overrides: Mapping[str, object]
) -> None:
    """Fit a decoded row to overrides (``autotune_config_overrides``) that
    name a cache policy for the TMA copies of a batch
    (``surface.batched_tma_hints``). One copy takes one, and a row that
    drew the other spelling beside the override's would be refused
    (``repair._normalize_operand_l2_policy``): an operand policy the
    overrides name takes the row's hints off the copies, and a hint they
    name returns the row's operand policies to ``none``. Overrides that
    name both are refused, as any config that does. Overrides that name
    the family settle it behind the fix pass, which judged the row by the
    family it drew: the row is held to its family's word once more."""
    _fix_batched_operand_policy_search_config(spec, config, overrides)
    state = spec.tcgen05
    if (
        not state.search_enabled
        or not surface.batched_tma_hints(state)
        or config.get(WARP_MMA_FAMILY_KEY) == MATMUL_FAMILY_WARP_MMA
    ):
        return
    policy = any(
        overrides.get(key, TCGEN05_L2_POLICY_NONE) != TCGEN05_L2_POLICY_NONE
        for key in TCGEN05_L2_POLICY_CONFIG_KEYS
    )
    hint = repair._names_staged_load_hint(dict(overrides))
    if policy and not hint:
        policies = config.get("load_eviction_policies")
        if isinstance(policies, str):
            # One hint for every load, as a config from outside the flat
            # fields may spell it.
            if policies in STAGED_LOAD_L2_HINTS:
                del config["load_eviction_policies"]
        elif isinstance(policies, (list, tuple)):
            config["load_eviction_policies"] = [
                "" if value in STAGED_LOAD_L2_HINTS else value for value in policies
            ]
    elif hint and not policy:
        for key in TCGEN05_L2_POLICY_CONFIG_KEYS:
            if key in config and key not in overrides:
                config[key] = TCGEN05_L2_POLICY_NONE


def _searched_grouped_tma_slots(spec: ConfigSpec) -> tuple[int, ...]:
    """The grouped operand coordinates this binding offers to a search."""
    state = spec.tcgen05
    if (
        not state.grouped_tma_policy_sites
        or surface.sm107_grouped_seeds_only(state)
        or not state.search_enabled
        or spec.cute_topk_search_enabled
        or not spec.supports_config_key("load_eviction_policies")
        or not any(
            seed.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
            == TCGEN05_GROUPED_MODE_WORKLIST_NM
            for seed in spec.compiler_seed_configs
        )
    ):
        return ()
    # The worklist mode is offered by flat_fields for these compiler seeds.
    return tuple(
        dict.fromkeys(
            site.index
            for site in state.grouped_tma_policy_sites
            if site is not None and site.stable
        )
    )


def _prepare_tma_policies(state: CuteTcgen05Config, config: dict[str, object]) -> None:
    """Project searched cache priorities onto the copies this schedule can issue."""
    sites = state.grouped_tma_policy_sites
    if sites and TCGEN05_GROUPED_MODE_CONFIG_KEY in config:
        if config[TCGEN05_GROUPED_MODE_CONFIG_KEY] != TCGEN05_GROUPED_MODE_WORKLIST_NM:
            config.pop("load_eviction_policies", None)
            return
    else:
        slots = _batched_tma_slots(state.config_spec)
        if not slots:
            return
        if config.get(WARP_MMA_FAMILY_KEY) == MATMUL_FAMILY_WARP_MMA:
            # The register-MMA family issues no TMA copy, and its packets take
            # no hint: they carry the operand policies.
            config.pop("load_eviction_policies", None)
            return
        values = config.get("load_eviction_policies")
        if isinstance(values, (list, tuple)) and len(values) == 3:
            config["load_eviction_policies"] = [
                value if i in slots else "" for i, value in enumerate(values)
            ]
    policies = config.get("load_eviction_policies")
    if isinstance(policies, (list, tuple)) and all(policy == "" for policy in policies):
        config.pop("load_eviction_policies")
        return
    if (
        len(sites) != 3
        or not isinstance(policies, (list, tuple))
        or not repair.grouped_worklist_search_uses_two_ctas(state, config)
    ):
        return

    def hint(site: GroupedTmaPolicySlot | None) -> str | None:
        if site is None:
            return None
        if site.stable:
            value = policies[site.index] if site.index < len(policies) else None
        else:
            # A configurable load may move past a folded branch. Its slot's
            # value is still proved by a complete uniform vector.
            value = uniform_staged_load_policy(
                policies, state.config_spec.load_eviction_policies.length
            )
        return STAGED_LOAD_L2_HINTS.get(value) if isinstance(value, str) else None

    # Like _tma_cache_keywords, the two-CTA plan selects its weight
    # descriptor with one encoded copy.
    # Different effective priorities render the same code as no hint on either.
    first, second = sites[1:]
    if hint(first) != hint(second):
        values = list(policies)
        for site in (first, second):
            if site is not None and site.stable and site.index < len(values):
                values[site.index] = ""
        if any(values):
            config["load_eviction_policies"] = values
        else:
            config.pop("load_eviction_policies")


def _repair_tma_search_policies(
    spec: ConfigSpec, config: dict[str, object], overrides: Mapping[str, object]
) -> tuple[str, ...]:
    """Give sparse and overridden proposals the cache policy fields of the flat search."""
    key = "load_eviction_policies"
    keys = (key, *_CUTE_SEARCHED_LOAD_HINT_FORMS)
    if not any(k in config or k in overrides for k in keys):
        return ()
    # A sparse proposal drops its None group mode during normalization.
    # Use the same structural sites that expose the enum; an ordinary SIMT
    # surface keeps its independent load choices.
    if not (_batched_tma_slots(spec) or _searched_grouped_tma_slots(spec)):
        return ()
    effective = config | dict(overrides)
    effective.setdefault(TCGEN05_GROUPED_MODE_CONFIG_KEY, None)
    if key not in overrides:
        _prepare_tma_policies(spec.tcgen05, effective)
    reopen_load_hint_forms(effective, overrides, policies_changed=True)
    changed = tuple(
        k for k in keys if k not in overrides and effective.get(k) != config.get(k)
    )
    for k in changed:
        if k in effective:
            config[k] = effective[k]
        else:
            config.pop(k, None)
    return changed


def prepare_flat_config(
    config_spec: ConfigSpec,
    config: dict[str, object],
) -> None:
    _prepare_tma_policies(config_spec.tcgen05, config)
    # None is the flat representation of these absent grouped overrides.
    # Preserve that absence before strict validation, which intentionally
    # rejects an explicitly supplied None for either option.
    for key in (
        "tcgen05_grouped_mode",
        "tcgen05_grouped_worklist_source_m_tile",
    ):
        if config.get(key) is None:
            config.pop(key, None)
    surface.mark_scalar_offset_pair(config_spec.tcgen05, config)
    open_load_hint_forms(config)
    open_pointer_packets(config_spec, config)
    open_asm_packets(config_spec, config)
    open_scan_warp_totals(config_spec, config)
    close_masked_packets(config_spec, config)


# ``load_eviction_policies`` values of the CuTe loads.  "first"/"last" lower to
# ld.global L1 eviction hints (level1_eviction_priority=evict_first/evict_last)
# on the vectorized load sites.  Pays off for reload-from-gmem sweeps (keep
# re-read rows resident, evict on the final pass).  "streaming" lowers to the
# ld.global.cs cache operator (evict-first at BOTH L1 and L2): single-use
# streaming reads stop displacing useful/dirty L2 lines, which is worth ~20% on
# row reductions whose footprint is within ~2x of L2 (measured 57.3us -> 47.1us
# on cross-entropy 32768x2048 fp32 on B200 under do_bench's dirty-L2 flush;
# triton's evict_first hints L2 too, so this closes a structural gap vs the
# triton backend).  "l2_last" emits createpolicy.fractional.L2::evict_last +
# ld.global.L2::cache_hint (inline PTX) on 16-byte hoisted vec loads only --
# triton's evict_last equivalent, which keeps up to ~L2-size of a streaming
# input resident across other traffic (+1.7% on fp32 elementwise mul on B200).
# Matching explicit L1/L2 priorities preserve a packet for later row passes or
# evict it after its final use.  Both reach 16-, 8- and 4-byte packets; the
# unpredicated 32-byte packet (SM100+) only under the cute_wide_packet_hints
# knob, while the predicated packets of a masked row strip carry them at every
# width up to 64 bytes.  An element load (a gather, a strided or unaligned
# lane) takes the L1 priorities and the streaming operator at 4 and 8 bytes
# and, under the cute_scalar_load_hints knob, the L2 policies at those sizes
# (per tensor: ``hint_element_loads``).  The search sets both knobs on the
# configs it decodes (``open_load_hint_forms``).  A 2-byte element takes a
# policy only under the cute_narrow_load_hints knob, which the search leaves
# alone.
CUTE_EVICTION_POLICIES: tuple[str, ...] = (
    "",
    "first",
    "last",
    "streaming",
    "l2_last",
    "l1_l2_first",
    "l1_l2_last",
    "nc_l2_first",
)


def reduction_loop_limits(
    config_spec: ConfigSpec,
    block_id: int,
    threshold: int | None,
    max_chunk: int | None,
) -> tuple[int | None, int | None]:
    """Clamp an indexed reduction's loop limits to the warp reduction."""
    if block_id in config_spec.cute_indexed_reduction_block_ids:
        # CuTe argmin/argmax uses warp_reduction (threads_in_group <= 32).
        threshold = 32 if threshold is None else min(threshold, 32)
        max_chunk = 32 if max_chunk is None else min(max_chunk, 32)
    return threshold, max_chunk


def explicit_reduction_chunk(
    config_spec: ConfigSpec, loop: ReductionLoopSpec, value: object
) -> object:
    """Repair a ``reduction_loops`` entry to the search/cache/seed budget
    before it is flattened: a chunk at or past the extent that is not the
    explicit full-extent (or exact non-power-of-two) chunk is the persistent
    ``None``; any other chunk is a power of two within ``max_chunk``."""
    if type(value) is not int or value <= 0:
        return value
    _, max_chunk = loop._limits(config_spec)
    explicit_chunk = value == loop._full_extent_chunk() or (
        loop.allow_non_power_of_two
        and 8 <= value <= loop.size_hint
        and loop.size_hint % value == 0
        and value & (value - 1) != 0
    )
    if value >= loop.size_hint and not explicit_chunk:
        return None
    if not explicit_chunk or (max_chunk is not None and value > max_chunk):
        return max(
            loop._flat_fragment(config_spec).low, prev_power_of_2(value, max_chunk)
        )
    return value


def block_size_default(
    config_spec: ConfigSpec, block: BlockSizeSpec, default: int
) -> int:
    """The default size of ``block``: an inner tile loop's share of the
    threads where a wide reduction collapsed the defaults to 1.

    The collapse is meant for the grid tiles (one row per CTA, so a wide
    reduction gets the thread budget); an inner tile loop left at block size
    1 would walk its whole extent one element at a time in every thread.  It
    gets instead the share that balances its serial steps against those of
    the reduction loops on its paths (``cute_tile_loop_path_reductions``:
    the ones its root runs before or after the loop or inside it, in the same
    CTA for the same rows): ``sqrt(threads * extent / reduction_numel)``
    rounded down to a power of two, where ``threads`` is the reduction thread
    budget over the threads of the blocks outside the loop, ``extent`` the
    product of the loop's padded block extents and ``reduction_numel`` that
    of those reduction loops.  A loop as wide as the reduction gets 32 of the
    1024 threads, one the reduction dwarfs keeps 1, and no share passes
    ``threads`` or, per block, the default of a kernel without reduction
    loops.  A multi-dimensional ``hl.tile`` splits its share evenly over its
    blocks, rounding in favour of the outer ones.

    The blocks outside the loop are its root's grid tiles and the loops
    enclosing it, each at its fixed size where ``block_size=`` gives one
    (``cute_tile_fixed_block_sizes``).  Each takes a thread axis of its own,
    so nested loops are sized from the outside in, each against the threads
    its enclosing loops leave.

    The reduction gets the threads the tile loops and grids leave it
    (``CuteBackend.adjust_reduction_thread_count``), so the shares are then
    halved, the widest first, until it keeps 16 threads (half a warp), or
    until each is back at its collapsed default where the other blocks leave
    it fewer: with fewer threads the reduction sums a wide row serially and
    loses fp32 accuracy, and more would only take threads from the loops.

    A loop keeps the collapsed default when no reduction loop of its own
    root is on its paths (another root's reductions run on that root's grid
    for other rows), when a reduction off its paths (another root's over
    another extent, one in a sibling loop) takes threads of the launch
    beside its own, which the shares do not count, when loops at another
    depth or in the other nesting order share its block size, or when it
    surrounds such a block of more than one thread (``_inner_loop_shares``).
    A loop bounded by an outer block (``hl.tile(tile_m.begin, tile_m.end)``)
    counts at most that block's size.  Every loop keeps it
    when a fixed block size on the paths is not a static int
    (``cute_tile_symbolic_fixed_blocks``: an expression of tunables, a
    dynamic size or an int argument): its threads are not known here.
    """
    if default > 1 or block.block_id in config_spec.grid_block_ids:
        return default
    return _inner_loop_shares(config_spec, default).get(block.block_id, default)


def _inner_loop_shares(config_spec: ConfigSpec, default: int) -> dict[int, int]:
    """The ``block_size_default`` shares of the inner tile loop blocks that
    get one, by block id.

    Only a block that every path reaches through the same loops (the same
    levels above it and the same level) gets one: the launch gives a block a
    single thread axis, the one its level has on the first path through it
    (``TileStrategyDispatch.thread_axis_for_strategy``), which the body only
    agrees with when the loops around the block do.  So loops that share a
    block size (``hl.register_block_size``) at different depths or in both
    nesting orders keep the collapsed default, which takes no axis where it
    is 1.  Where it is more (``hl.register_block_size(2, n)``), the block
    still takes an axis after those of the blocks around and before it in
    each place, so none of those gets a share either.
    """
    if (
        config_spec.cute_tile_symbolic_fixed_blocks
        or any(size < 1 for size in config_spec.cute_tile_fixed_block_sizes.values())
        or any(
            step is None or step <= 0
            for block_id, step in config_spec.literal_root_grid_steps.items()
            if block_id in config_spec.cute_tile_fixed_block_sizes
        )
    ):
        # A symbolic tile width cannot be counted as one thread. Descending
        # or live scalar grid strides keep the conservative reduction default,
        # but must never themselves be counted as physical thread widths.
        return {}
    # The budget is CuTe's (``CuteBackend.max_reduction_threads``): never None.
    budget = cast("int", config_spec.max_reduction_threads)
    paths = config_spec.cute_tile_loop_paths
    specs = {spec.block_id: spec for spec in config_spec.block_sizes}
    cap = generic_block_size_default(len(config_spec.block_sizes), 1)
    # Where the paths through each loop block reach it, at every depth it
    # takes on each: the levels up to its own, and its index in that level.
    places: dict[int, set[tuple[TileLoopPath, int]]] = {}
    for path in paths:
        for depth in range(1, len(path)):
            for index, block_id in enumerate(path[depth]):
                places.setdefault(block_id, set()).add((path[: depth + 1], index))
    # The threads of each block: its fixed size, or its default.
    collapsed = {
        **config_spec.cute_tile_fixed_block_sizes,
        **{
            block_id: spec._fragment_with_default(config_spec, default).default()
            for block_id, spec in specs.items()
        },
    }
    # A block in several places keeps its collapsed default, and one of more
    # than one thread still takes an axis, counted after those of the blocks
    # around it and before it: a share for any of them would move its axis on
    # some paths only.
    pinned = {
        other
        for block_id, place in places.items()
        if len(place) > 1 and collapsed.get(block_id, 1) > 1
        for prefix, index in place
        for other in (*(b for level in prefix[:-1] for b in level), *prefix[-1][:index])
    }
    # The blocks that get a share, by the levels up to their loop's, from the
    # outside in.
    loops: dict[TileLoopPath, list[int]] = {}
    for _, _, block_id, prefix in sorted(
        (len(prefix), index, block_id, prefix)
        for block_id, place in places.items()
        if block_id in specs and block_id not in config_spec.grid_block_ids
        if len(place) == 1 and block_id not in pinned
        for prefix, index in place
    ):
        loops.setdefault(prefix, []).append(block_id)
    sized = dict(collapsed)
    shares: dict[int, int] = {}
    for prefix, blocks in loops.items():
        on = [path for path in paths if path[: len(prefix)] == prefix]
        beside = {
            reduction
            for path in on
            for reduction in config_spec.cute_tile_loop_path_reductions.get(path, ())
        }
        if not beside >= config_spec.reduction_block_ids or len(beside) > 1:
            # A reduction off the loop's paths (another root's, or one in a
            # sibling loop) takes threads of the shared launch too
            # (``CuteBackend.adjust_reduction_thread_count``), which the
            # launch model below does not count.  So does a second reduction
            # block on them, as when two roots share the loop's blocks
            # (``hl.register_block_size``) and reduce over different extents.
            continue
        extents = [
            next_power_of_2(loop.size_hint)
            for loop in config_spec.reduction_loops
            if loop.block_id in beside
        ]
        if not extents:
            continue
        threads = budget
        for other in {b for level in prefix for b in level}.difference(blocks):
            threads //= sized.get(other, 1)
        # A loop bounded by an outer block (``hl.tile(tile_m.begin,
        # tile_m.end)``) spans at most that block, to which the config's
        # normalization clamps it (``ConfigSpec.clamp_bounded_block_sizes``).
        widths = {
            b: next_power_of_2(specs[b].size_hint)
            if (outer := specs[b].bounded_by_block_id) is None
            else min(next_power_of_2(specs[b].size_hint), sized.get(outer, 1))
            for b in blocks
        }
        extent = math.prod(widths.values())
        share = prev_power_of_2(
            math.isqrt(threads * extent // math.prod(extents)),
            min(threads, cap ** len(blocks)),
        )
        bits = share.bit_length() - 1
        for position, block_id in enumerate(blocks):
            want = 1 << -(-bits // (len(blocks) - position))
            sized[block_id] = shares[block_id] = (
                specs[block_id]
                ._fragment_with_default(config_spec, min(want, cap, widths[block_id]))
                .default()
            )
            bits = max(0, bits - (shares[block_id].bit_length() - 1))

    def launch_threads(sizes: dict[int, int]) -> int:
        """What a reduction's threads are divided by: the threads of every
        tile loop and grid at ``sizes``.  Other roots' count too, as the
        reduction shares their launch
        (``TileStrategyDispatch.shared_launch_reduction_threads``) when the
        roots reduce over one block; roots that reduce over different
        extents get no shares.  A block of one thread takes no axis, and
        each block runs as many threads as the widest block on its axis
        (``TileStrategyDispatch._normalize_shared_tile_thread_extents``).

        Defaults are computed before any tile strategy exists, so this models
        ``CuteBackend.adjust_reduction_thread_count`` instead of calling it,
        sibling loops included: they multiply, although they take turns on
        one axis.  Change them together.
        """
        axes: list[int] = []
        axis_threads: dict[int, int] = {}
        for path in config_spec.cute_tile_strategy_paths:
            axis = sum(sizes.get(b, 1) > 1 for level in path[:-1] for b in level)
            for block_id in path[-1]:
                if (size := sizes.get(block_id, 1)) > 1:
                    axis_threads[axis] = max(axis_threads.get(axis, 1), size)
                    axes.append(axis)
                    axis += 1
        return math.prod(axis_threads[axis] for axis in axes)

    # The reduction keeps half a warp, or what the collapsed defaults and
    # fixed sizes leave it where that is less.
    limit = budget // max(1, min(16, budget // launch_threads(collapsed)))
    while launch_threads(sized) > limit:
        halved = widest_halvable(
            (block_id, share, collapsed[block_id]) for block_id, share in shares.items()
        )
        if halved is None:
            break
        sized[halved] = shares[halved] = (
            specs[halved]
            ._fragment_with_default(config_spec, shares[halved] // 2)
            .default()
        )
    return shares


def reconcile_overridden_num_threads(
    config_spec: ConfigSpec,
    config: dict[str, object],
    overrides: Mapping[str, object],
) -> None:
    """Fit non-overridden ``num_threads`` entries to overridden ``block_sizes``."""
    if "block_sizes" not in overrides or "num_threads" in overrides:
        return
    raw_block_sizes = config.get("block_sizes")
    raw_num_threads = config.get("num_threads")
    if raw_block_sizes is None or raw_num_threads is None:
        return
    block_sizes = flattened_entries(raw_block_sizes)
    fitted = flattened_entries(raw_num_threads)
    if not block_sizes or not fitted:
        return
    from ..search_surface import RegisterRunThreadsSpec

    block_size_by_id: dict[int, int] = {}
    for i, spec in enumerate(config_spec.block_sizes):
        if i >= len(block_sizes):
            break
        size = block_sizes[i]
        if type(size) is int and size > 0:
            block_size_by_id[spec.block_id] = size
    changed = False
    for i, spec in enumerate(config_spec.num_threads):
        if i >= len(fitted):
            break
        if isinstance(spec, RegisterRunThreadsSpec):
            continue
        nt = fitted[i]
        bs = block_size_by_id.get(spec.block_id)
        if type(nt) is int and nt > 0 and bs is not None:
            new_nt = fit_thread_count(nt, bs)
            if new_nt != nt:
                fitted[i] = new_nt
                changed = True
    if changed:
        config["num_threads"] = fitted


# A compiled seed may fit one row count or stride pattern alone. The
# choices its presence opens are legal at the other shapes as well.
_JOINT_LANE_FIELDS = ("cute_vloop_sink", "cute_lane_unroll", "cute_grid_lane_jam")
_JOINT_CHOICES: contextvars.ContextVar[
    tuple[Sequence[ConfigSpec], dict[str, tuple[object, ...]]] | None
] = contextvars.ContextVar("cute_joint_choices", default=None)


class CuteSearchSurface(BackendSearchSurface):
    """The CuTe backend's search surface (``CuteBackend.config_spec_extension``).

    Stateless: every hook takes the ``ConfigSpec`` it acts on and delegates to
    the module functions above, which are the former CuTe methods of
    ``ConfigSpec`` (``flash_surface`` / ``mma_dag_surface`` for those
    families).  The normalization phases run in the order documented on
    :class:`BackendSearchSurface`.
    """

    config_keys = CUTE_CONFIG_KEYS
    debug_keys = CUTE_DEBUG_KEYS
    implicit_default_keys = CUTE_IMPLICIT_DEFAULT_KEYS
    # Retirement and V lookbehind change the lifetime seen by the compiler
    # pipeline. Their joint choices can win when individual changes lose;
    # strict decoding keeps these coordinates active only on paired schedules.
    # A kernel's host tail (``cute_host_paired_sum``) does not depend on its
    # structure, and the search visits few structures under every tail: the
    # structures it ends with are tried under each.
    compiler_refinement_keys = (
        CUTE_COMPILER_PIPELINE_KEY,
        MMA_DAG_EARLY_TMEM_RETIREMENT_KEY,
        MMA_DAG_V_LAG_KEY,
        "cute_host_paired_sum",
    )

    def explain_unavailable_key(self, key: str, config_spec: ConfigSpec) -> str | None:
        if key == "num_threads" and not config_spec.target_device_capability:
            return "CuTe requires CUDA target"
        return None

    def heuristic_search_policy(self, config_spec: ConfigSpec) -> HeuristicPolicy:
        # The measured policy, with this kernel's loops for the geometry
        # steps and what its own seeds need changed together.
        from .heuristics.cute_transposed_sum_seeds import sums_without_an_image

        policy = cute_heuristic_policy(bursts=times_replay_bursts())
        return dataclasses.replace(
            policy,
            axes=cute_loop_axes(config_spec),
            bundles=(*sums_without_an_image(config_spec), *policy.bundles),
        )

    def eviction_policy_search_choices(
        self, config_spec: ConfigSpec, choices: Sequence[str]
    ) -> tuple[str, ...] | None:
        if "nc_l2_first" in choices and not readonly_packet_load_supported(
            config_spec.target_device_capability, torch.version.cuda
        ):
            # Read-only packets lower to the ordinary load on this target, so
            # searching them would only repeat "".  Explicit configs stay valid.
            return tuple(choice for choice in choices if choice != "nc_l2_first")
        return None

    def default_target_device_capability(self) -> tuple[int, int] | None:
        # Direct CuTe specs use the current CUDA device so validation still
        # enforces the arch gates.
        return _compat.target_device_capability()

    def default_target_device_capability_for(
        self, device: torch.device
    ) -> tuple[int, int] | None:
        # A specialization may supply its own target instead of a hardware
        # query. Its existing no-argument override remains authoritative.
        legacy = self.default_target_device_capability
        if getattr(legacy, "__func__", None) is not _BUILTIN_CURRENT_CAPABILITY:
            return legacy()
        return _compat.config_device_capability(device)

    def fields(
        self, config_spec: ConfigSpec, *, flash_pipeline_family: str | None = None
    ) -> dict[str, BlockIdSequence[Any] | ConfigSpecFragment] | None:
        fields = cute_flat_fields(config_spec, flash_pipeline_family)
        joint = _JOINT_CHOICES.get()
        if joint is not None and any(spec is config_spec for spec in joint[0]):
            for key, choices in joint[1].items():
                field = fields.get(key)
                if isinstance(field, EnumFragment):
                    fields[key] = dataclasses.replace(field, search_choices=choices)
        return fields

    @contextlib.contextmanager
    def multi_shape_search(self, specs: Sequence[ConfigSpec]) -> Iterator[None]:
        """Let either layout propose a lane choice legal for all layouts.

        The anchor generates candidates and computes its cache fingerprint
        within this scope. Keep each binding's seeds and single-shape search
        unchanged, even across concurrent searches.
        """
        joint: dict[str, tuple[object, ...]] = {}
        if len(specs) > 1:
            tables = [cute_flat_fields(spec, None) for spec in specs]
            for key in _JOINT_LANE_FIELDS:
                fields = [table.get(key) for table in tables]
                first = fields[0]
                if not isinstance(first, EnumFragment):
                    continue
                offered = set()
                for field in fields:
                    if (
                        not isinstance(field, EnumFragment)
                        or field.choices != first.choices
                        or field.coverage_choices is not None
                    ):
                        break
                    offered.update(field.search_values() or ())
                else:
                    if any(field != first for field in fields):
                        joint[key] = tuple(
                            choice for choice in first.choices if choice in offered
                        )
        token = _JOINT_CHOICES.set((specs, joint) if joint else None)
        try:
            yield
        finally:
            _JOINT_CHOICES.reset(token)

    def multi_shape_optional_fields(self, config_spec: ConfigSpec) -> frozenset[str]:
        # Only some bindings can copy an unaligned operand, or have a tensor that
        # is contiguous along another axis. The others drop the choice from the
        # config of the anchor.
        fields: set[str] = set()
        if surface.prologue_precopy_enabled(config_spec.tcgen05):
            fields.add(TCGEN05_PROLOGUE_PRECOPY_CONFIG_KEY)
        if config_spec.cute_staged_load_accepted:
            fields.add("cute_staged_load")
        if config_spec.cute_atomic_add_slots_enabled:
            # Another binding may have no table that can have slots: one that shares its
            # memory with another tensor, say. Then its search need not unroll lanes
            # either. It takes each config that names no slots.
            fields |= {ATOMIC_ADD_SLOTS_KEY, "cute_lane_unroll"}
        return frozenset(fields)

    def normalize_entry(
        self, config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
    ) -> None:
        normalize_entry(config_spec, config, fix_invalid=fix_invalid)

    def other_reference_config(self, config_spec: ConfigSpec) -> Config | None:
        # The defaults of two loops need not fit one block.
        return separate_config(config_spec)

    def is_normal(self, config_spec: ConfigSpec, config: Mapping[str, object]) -> bool:
        # The loops' configs are, each as a config of its own kernel.
        return config.get(LOOP_CONFIGS_KEY) is not None

    def normalize_family_gates(
        self, config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
    ) -> None:
        normalize_family_gates(config_spec, config, fix_invalid=fix_invalid)

    def normalize_knobs(
        self, config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
    ) -> None:
        normalize_knobs(config_spec, config, fix_invalid=fix_invalid)

    def normalize_before_sequences(
        self, config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
    ) -> None:
        normalize_before_sequences(config_spec, config, fix_invalid=fix_invalid)

    def normalize_after_sequences(
        self, config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
    ) -> None:
        normalize_after_sequences(config_spec, config, fix_invalid=fix_invalid)
        keep_nested_reductions_whole(config_spec, config, fix_invalid=fix_invalid)

    def reduction_loop_chunk_cap(
        self, config_spec: ConfigSpec, max_chunk: int, block_threshold: int
    ) -> int:
        return prev_power_of_2(max_chunk)

    def keeps_wide_persistent_reduction(
        self, config_spec: ConfigSpec, config: Mapping[str, object], block_id: int
    ) -> bool:
        # The unrolled masked row walks its lanes on its requested threads,
        # and the wide vector row holds a vector of lanes on each thread: a
        # backend that withholds the lane walk of a row wider than its
        # threads (``Backend.walks_wide_persistent_reductions``) keeps neither.
        return config_spec.backend.walks_wide_persistent_reductions and (
            cute_config_forms_unrolled_masked_row(config_spec, config, block_id)
            or cute_config_forms_wide_vector_row(config_spec, config, block_id)
            or cute_config_forms_slice_packets(config_spec, config, block_id)
            or keeps_nested_reduction_whole(config_spec, config, block_id)
        )

    def normalize_reduction_threads(
        self,
        config_spec: ConfigSpec,
        config: dict[str, object],
        *,
        fix_invalid: bool,
        register_tiles: bool,
        override_persistence: bool,
        wide_persistent_rows: bool,
        rows_inside_lanes: bool,
    ) -> None:
        normalize_reduction_threads(
            config_spec,
            config,
            fix_invalid=fix_invalid,
            register_tiles=register_tiles,
            override_persistence=override_persistence,
            wide_persistent_rows=wide_persistent_rows,
            rows_inside_lanes=rows_inside_lanes,
        )
        _normalize_carried_folds(config_spec, config)
        _normalize_cute_lane_knobs(config_spec, config)
        _normalize_fold_valid_groups(config_spec, config)

    def normalize_after_defaults(
        self, config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
    ) -> None:
        normalize_after_defaults(config_spec, config, fix_invalid=fix_invalid)
        settle_packet_knobs(config_spec, config)

    def normalize_recurrence_families(
        self, config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
    ) -> None:
        normalize_recurrence_families(config_spec, config, fix_invalid=fix_invalid)

    def normalize_pre_pid_type(
        self, config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
    ) -> None:
        normalize_pre_pid_type(config_spec, config, fix_invalid=fix_invalid)

    def normalize_strategy(
        self, config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
    ) -> None:
        normalize_strategy(config_spec, config, fix_invalid=fix_invalid)

    def normalize_finalize(
        self,
        config_spec: ConfigSpec,
        config: dict[str, object],
        *,
        fix_invalid: bool,
        provided_keys: set[str],
    ) -> None:
        normalize_finalize(
            config_spec, config, fix_invalid=fix_invalid, provided_keys=provided_keys
        )

    def seed_configs(self, config_spec: ConfigSpec) -> list[Config]:
        return seed_configs(config_spec)

    def repair_search_proposal(
        self,
        config_spec: ConfigSpec,
        config: dict[str, object],
        overrides: Mapping[str, object],
    ) -> tuple[str, ...]:
        returned = surface.repair_search_proposal(
            config_spec.tcgen05, config, overrides
        )
        returned += _fix_batched_operand_policy_search_config(
            config_spec, config, overrides
        )
        returned += _repair_tma_search_policies(config_spec, config, overrides)
        return (
            returned
            + surface.mark_scalar_offset_pair(
                config_spec.tcgen05, config, repair_worklist=True
            )
            + _hold_proposed_capture_policy(config_spec, config, overrides)
            + _hold_proposed_launch_release(config_spec, config, overrides)
            + _hold_unsearched_options(config, overrides)
        )

    def prepare_config_generation_overrides(
        self, config_spec: ConfigSpec, overrides: Mapping[str, object] | None
    ) -> tuple[dict[str, object] | None, str | None]:
        return prepare_config_generation_overrides(config_spec, overrides)

    def flatten_missing_field_default(
        self, config_spec: ConfigSpec, key: str, config: dict[str, object]
    ) -> tuple[bool, object]:
        return flatten_missing_field_default(config_spec, key, config)

    def prepare_override_normalization(
        self,
        config_spec: ConfigSpec,
        config: dict[str, object],
        overrides: Mapping[str, object],
    ) -> None:
        prepare_override_normalization(config_spec, config, overrides)
        override_companion_roots(config_spec, config, overrides)
        if (
            GROUPED_SPECIALIZED_INT in overrides
            and overrides[GROUPED_SPECIALIZED_INT] is not True
            and surface.scalar_offset_pair_config(config_spec.tcgen05, config)
        ):
            raise InvalidConfig(
                f"a search of this scalar-keyed worklist requires {GROUPED_SPECIALIZED_INT}=True"
            )
        surface.mark_scalar_offset_pair(config_spec.tcgen05, config)
        _reconcile_overridden_cache_policies(config_spec, config, overrides)
        _repair_tma_search_policies(config_spec, config, overrides)
        reopen_load_hint_forms(config, overrides)
        reopen_pointer_packets(config_spec, config, overrides)
        reopen_asm_packets(config_spec, config, overrides)
        # The partition, then a page order, which the partition must
        # run, then a depth of the raw V ring, which the partition's CTA
        # must hold, and its count in tiles, then the spare warp's look,
        # the balanced partition's, then a prefetch, which has a role only
        # with one unit per CTA and may need the capture policy, and the
        # balanced partition's range-ahead prefetch, then a lead of the
        # tail release, which needs that policy, then the policy itself.
        take_overridden_partition_transport(config_spec, config, overrides)
        reconcile_overridden_page_order(config_spec, config, overrides)
        reconcile_overridden_value_ring(config_spec, config, overrides)
        reconcile_overridden_value_ring_tiles(config_spec, config, overrides)
        reconcile_overridden_partition_look(config_spec, config, overrides)
        reconcile_overridden_boundary_prefetch(config_spec, config, overrides)
        reconcile_overridden_boundary_prefetch_ahead(config_spec, config, overrides)
        # A knob may have moved the candidate off what another of its own
        # knobs stands on.
        drop_displaced_stream_knobs(config_spec, config, overrides)
        reconcile_overridden_release_lead(config_spec, config, overrides)
        _decline_overridden_capture_policy(
            capture_policy_available(config_spec), config, overrides
        )
        _keep_overridden_capture_policy(config_spec, config, overrides)
        rederive_overridden_key_clip(config_spec, config, overrides)
        reconcile_overridden_num_threads(config_spec, config, overrides)

    def overrides_without_search(
        self,
        config_spec: ConfigSpec,
        config: Mapping[str, object],
        overrides: Mapping[str, object],
    ) -> dict[str, object] | None:
        declined = _decline_capture_policy_without_search(
            config_spec, config, overrides
        )
        return _decline_release_lead_without_search(
            _decline_boundary_prefetch_without_search(config_spec, declined)
        )

    def overrides_held_without_search(
        self, overrides: Mapping[str, object]
    ) -> dict[str, object]:
        return _held_capture_overrides(overrides)

    def trim_reference_config(self, config_spec: ConfigSpec, config: Config) -> None:
        trim_reference_config(config_spec, config)

    def trim_default_config(self, config_spec: ConfigSpec, config: Config) -> None:
        _drop_inert_workspace_knobs(config)

    def overlay_promoted_default(
        self,
        config_spec: ConfigSpec,
        base: dict[str, object],
        promoted: Mapping[str, object],
    ) -> None:
        # A promoted ``pid_type`` re-derives the tcgen05 persistence model.
        surface.drop_stale_persistence_model(config_spec.tcgen05, base, promoted)
        # A promoted paired schedule re-derives the knobs the base pinned.
        drop_paired_knob_pins(base, promoted)

    def prepare_flat_config(
        self, config_spec: ConfigSpec, config: dict[str, object]
    ) -> None:
        prepare_flat_config(config_spec, config)

    def prepare_decoded_overrides(
        self, generation: ConfigGeneration, config: Config, flat_values: FlatConfig
    ) -> None:
        # A two-CTA grouped copy shares one priority between two weights. If
        # a pin selects independent copies instead, recover the original pair.
        key = "load_eviction_policies"
        spec = generation.config_spec
        held = generation._override_values
        if not spec.tcgen05.grouped_tma_policy_sites or key in held:
            return
        coordinate = generation._key_to_flat_indices.get(key)
        if coordinate is None or coordinate[1] or len(coordinate[0]) != 1:
            return
        effective = config.config | held
        if (
            effective.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
            != TCGEN05_GROUPED_MODE_WORKLIST_NM
        ):
            return
        raw = flat_values[coordinate[0][0]]
        if not raw or raw == config.get(key):
            return
        if (
            config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
            == TCGEN05_GROUPED_MODE_WORKLIST_NM
            and repair.grouped_worklist_search_uses_two_ctas(
                spec.tcgen05, config.config
            )
            == repair.grouped_worklist_search_uses_two_ctas(spec.tcgen05, effective)
        ):
            return
        config.config[key] = raw

    def fingerprint_extra(self, config_spec: ConfigSpec) -> object | None:
        return {
            "target_policy": fingerprint_extra(config_spec),
            "compiler_refinement": compiler_refinement_policy(
                self.compiler_refinement_keys
            ),
        }

    def l2_evict_last_store_policy_supported(self, config_spec: ConfigSpec) -> bool:
        return fixed_l2_evict_last_store_policy_supported(
            config_spec.target_device_capability,
            torch.version.cuda,
        )

    def new_spec_state(self, config_spec: ConfigSpec) -> CuteTcgen05Config:
        return CuteTcgen05Config(config_spec)

    def pins_thread_knobs(self, config_spec: ConfigSpec, block_id: int) -> bool:
        # The grouped warp field table carries explicit layouts through
        # transfer. Keep the previous auto-only sampler for axes added solely
        # for warp seeds; pointwise regions retain their own thread search.
        return (
            config_spec.tcgen05.search_enabled
            and bool(
                config_spec.cute_pointwise_region_block_ids
                or config_spec.tcgen05.grouped_warp_mma_search_supported
            )
            and block_id not in config_spec.cute_pointwise_region_block_ids
        )

    def min_search_threads(self, config_spec: ConfigSpec, block_id: int) -> int:
        from ..search_surface import single_axis_pure_pointwise_warp_block

        block = single_axis_pure_pointwise_warp_block(config_spec)
        if block is not None and block.block_id == block_id:
            return WARP_THREADS
        return 1

    def eviction_policies(self) -> tuple[str, ...]:
        return CUTE_EVICTION_POLICIES

    def reduction_loop_limits(
        self,
        config_spec: ConfigSpec,
        block_id: int,
        threshold: int | None,
        max_chunk: int | None,
    ) -> tuple[int | None, int | None]:
        return reduction_loop_limits(config_spec, block_id, threshold, max_chunk)

    def explicit_reduction_chunk(
        self, config_spec: ConfigSpec, loop: ReductionLoopSpec, value: object
    ) -> object:
        return explicit_reduction_chunk(config_spec, loop, value)

    def block_size_default(
        self, config_spec: ConfigSpec, block: BlockSizeSpec, default: int
    ) -> int:
        return block_size_default(config_spec, block, default)

    def family_fragments(
        self, config_spec: ConfigSpec, family: str
    ) -> Mapping[str, ConfigSpecFragment]:
        return _cute_flash_autotune_fragments(config_spec, None, family)

    def config_generation_extension(
        self, generation: ConfigGeneration
    ) -> CuteConfigGenerationExtension:
        return CuteConfigGenerationExtension(generation)


_BUILTIN_CURRENT_CAPABILITY = CuteSearchSurface.default_target_device_capability
CUTE_SEARCH_SURFACE = CuteSearchSurface()
