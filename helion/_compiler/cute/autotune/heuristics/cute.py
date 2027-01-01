"""The CuTe backend's general seed heuristics (the family-specific ones sit beside them).

Role: heuristic.  Each ``Cute*Heuristic`` class proposes seed configs for one
kernel shape of the SIMT lowering -- reduction tiles
(``CuteReductionTileHeuristic``), explicit tile loops (``CuteTileVecHeuristic``),
scans (``CuteScanTileHeuristic``), collective operand staging
(``CuteCollectiveMatmulHeuristic``), resident and sibling rows, column
reductions, the rank-1 and affine-scan recurrences -- from the device IR and
the config spec.  ``autotune/heuristics/__init__.py`` ranks them by
``priority`` into ``CUTE_HEURISTICS``; the family-specific heuristics
(tcgen05 schedule, mma_dag, fragments, split-K, ...) are the sibling
``cute_*.py`` modules of this package.
"""

from __future__ import annotations

import collections
import contextlib
from copy import deepcopy
from functools import partial
from itertools import combinations
from itertools import zip_longest
import logging
import math
import operator
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import NamedTuple
from typing import cast

import sympy
import torch
from torch._inductor.runtime.runtime_utils import next_power_of_2
from torch._inductor.runtime.triton_heuristics import (
    get_max_y_grid,  # type: ignore[import-untyped]
)
from torch.fx import Node

from ....._utils import cdiv
from ....._utils import prev_power_of_2
from .....autotuner.config_spec import _CUTE_LANE_UNROLL_CHOICES
from .....autotuner.config_spec import _CUTE_VECTOR_WIDTH_CHOICES
from .....autotuner.config_spec import SIZED_REDUCTION_CATEGORIES
from .....autotuner.config_spec import get_valid_eviction_policies
from .....exc import InvalidConfig
from .....language._gelu_tanh_approx import _gelu_erf
from .....language._gelu_tanh_approx import _gelu_tanh_approx
from .....language._tracing_ops import _get_symnode
from .....language._tracing_ops import _host_tensor
from .....language.inline_asm_ops import inline_asm_elementwise
from .....language.memory_ops import load as language_load
from .....language.memory_ops import store as language_store
from .....language.scan_ops import _associative_scan
from .....runtime.config import Config
from ....autotuner_heuristics.common import dedupe_configs
from ....autotuner_heuristics.common import is_canonical_row_reduction
from ....autotuner_heuristics.common import op_name_parts
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ....compile_environment import CompileEnvironment
from ....compile_environment import ConfigValueExpression
from ....compile_environment import FixedBlockSizeSource
from ....compile_environment import _symint_sympy_expr
from ....compile_environment import _to_sympy
from ....loop_dependency_checker import _storage_ids
from ....loop_dependency_checker import graph_memory_access_storage_ids
from ....loop_dependency_checker import intra_loop_raw_reread_block_ids
from ....loop_dependency_checker import memory_write_target
from ....loop_dependency_checker import opaque_access_target
from ....loop_dependency_checker import reaches_through_pointers
from ....per_thread_planning import fit_reduction_threads
from ....runtime_tensor_guards import tensor_pairs_with_proven_disjoint_storage
from ....utils import compute_slice_size
from ....utils import normalize_slice
from ... import flat_gather_lane
from ... import jam_grid_lanes
from ... import target_facts
from ...affine_vector_io import PACKET_DTYPES
from ...analysis.elementwise_kernel import computes_each_element
from ...analysis.match_common import node_tensor
from ...compile_options import CUTE_COMPILER_PIPELINE_KEY
from ...cutedsl_compat import cp_async_supported
from ...cutedsl_compat import tcgen05_runtime_n_ptx_compatible
from ...cutedsl_compat import warn_tcgen05_runtime_n_ptx_fallback
from ...emitters.lane_packets import _CUTE_BYTE_PACKET_WIDTHS
from ...emitters.lane_packets import _CUTE_VECTOR_MAX_BYTES
from ...emitters.lane_packets import _CUTE_VECTOR_UNROLL_DTYPES
from ...emitters.lane_packets import _FLAT_GATHER_SINK_MAX_BYTES
from ...flat_gather_lane import _packet_layout_aligned
from ...flat_gather_lane import _tile_index_block
from ...flat_gather_lane import row_is_multiple_of
from ...fuse_two_pass_loads import FORWARDED_DTYPES
from ...grouped_ab_k import physical_grouped_ab_k
from ...grouped_d_shift import d_shift_searched
from ...grouped_full_coverage import FULL_COVERAGE_PIPELINES
from ...grouped_full_coverage import full_coverage_index_domain
from ...grouped_full_coverage import full_coverage_pipeline_supported
from ...grouped_full_coverage import full_coverage_smem_upper_bound
from ...grouped_panel_raster import GROUPED_MIXED_ROWS_KEY
from ...grouped_panel_raster import GROUPED_PANEL_ALTERNATE_KEY
from ...grouped_panel_raster import GROUPED_PANEL_RATIO_KEY
from ...grouped_panel_raster import grouped_device_panel_index_domain
from ...grouped_row_union import PAIRED_CLC
from ...grouped_row_union import PAIRED_CLC_SCHEDULE
from ...grouped_row_union import SCHEDULE_KEY as GROUPED_ROW_UNION_SCHEDULE_KEY
from ...grouped_row_union import TRANSPOSED
from ...grouped_row_union import TRANSPOSED_SCHEDULE
from ...grouped_row_union import index_domain as row_union_index_domain
from ...grouped_row_union import resident_ctas_supported
from ...grouped_worklist_policy import GroupedBMajor
from ...grouped_worklist_policy import GroupedWorklistHardwareIdentity
from ...grouped_worklist_policy import get_grouped_worklist_target_policy
from ...grouped_worklist_policy import grouped_worklist_target_identities
from ...indexing import cute_lane_remainder_terms
from ...indexing import match_cute_lane_remainder
from ...indexing import match_cute_shifted_tile_index
from ...loop_nesting import constexpr_live_graph_ids
from ...loop_nesting import innermost_loop_reduction_blocks
from ...loop_nesting import sibling_row_loop_blocks
from ...loop_nesting import tile_loop_paths
from ...matmul_utils import cute_matmul_root_placements
from ...memory_ops import cute_first_unit_stride_dim
from ...memory_ops import cute_reduction_vector_layout_aligned
from ...memory_ops import cute_vector_strides_aligned
from ...mma_support import cute_fp32_dot_uses_tf32
from ...packed_matmul import contraction_axis_for_fact
from ...pair_lane_math import has_pairable_calls
from ...pdl_release import CUTE_PDL_SPREAD_KEY
from ...pdl_release import resident_ctas_per_sm
from ...persistent_branch_vec import ROW_PACKET_DTYPES
from ...ragged_k_gemm_config import ragged_k_facts_of
from ...ragged_k_gemm_config import ragged_k_sm100_facts_of
from ...reduction_lanes import MAX_VECTOR_ROW_LANES
from ...reduction_lanes import THREADED_SEQUENCES
from ...reduction_lanes import WARP_THREADS
from ...reduction_lanes import slice_packet_rounds
from ...reduction_lanes import takes_slice_packets
from ...reduction_lanes import walks_live_lanes
from ...register_tile_admission import register_tile_reduction_levels
from ...selection.ordered_selection import FULL_PRECISION_DTYPES
from ...selection.ordered_selection import INTEGER_SELECTION_DTYPES
from ...selection.ordered_selection import integer_selection_fits
from ...staged_stores import INDEX_LIMIT
from ...staged_stores import PACKET_BYTES
from ...state import cute_env_state
from ...strategies import TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY
from ...strategies import TCGEN05_LAYOUT_OVERRIDES_D_STORE_BOX_N_KEY
from ...strategies import TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_M_KEY
from ...strategies import TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_N_KEY
from ...strategies import TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY
from ...strategies import TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY
from ...strategies import TCGEN05_STRATEGY_CONFIG_KEY
from ...strategies import TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY
from ...strategies import Tcgen05LayoutStrategy
from ...strategies import Tcgen05PersistenceModel
from ...strategies import Tcgen05Strategy
from ...sweep_values import _TRANSCENDENTAL_COST
from ...sweep_values import MIN_SAVED_COST
from ...sweep_values import _pure_asm_instructions
from ...tcgen05_config import TCGEN05_GROUPED_DYNAMIC_AB4_STAGE
from ...tcgen05_config import CuteTcgen05Config
from ...tcgen05_config import _tcgen05_mma_impl_allowed
from ...tcgen05_config import facts
from ...tcgen05_config import repair
from ...tcgen05_config import seeds
from ...tcgen05_config import smem
from ...tcgen05_constants import COLLECTIVE_SEED_TILES
from ...tcgen05_constants import TCGEN05_C_STORE_MODE_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_C_STORE_MODE_DIRECT
from ...tcgen05_constants import TCGEN05_CLC_SEARCH_SCHED_STAGE_COUNT
from ...tcgen05_constants import TCGEN05_CONSUMER_REGS_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_CONSUMER_REGS_DEFAULT
from ...tcgen05_constants import TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_GROUPED_A_PRODUCER_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_GROUPED_A_PRODUCER_CPASYNC
from ...tcgen05_constants import TCGEN05_GROUPED_A_PRODUCER_GATHER4
from ...tcgen05_constants import TCGEN05_GROUPED_A_PRODUCER_LDST
from ...tcgen05_constants import TCGEN05_GROUPED_A_WARPS_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_GROUPED_AB_TILE_K_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_GROUPED_BALANCED_WORKERS_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_GROUPED_D_SHIFT_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_GROUPED_FULL_COVERAGE_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_GROUPED_FULL_COVERAGE_DENSE
from ...tcgen05_constants import TCGEN05_GROUPED_FULL_COVERAGE_DENSE_LOCAL
from ...tcgen05_constants import TCGEN05_GROUPED_MIXED_ROWS_SEED_ROW_TILES
from ...tcgen05_constants import TCGEN05_GROUPED_MODE_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_GROUPED_MODE_DYNAMIC
from ...tcgen05_constants import TCGEN05_GROUPED_MODE_STATIC
from ...tcgen05_constants import TCGEN05_GROUPED_MODE_WORKLIST_NM
from ...tcgen05_constants import TCGEN05_GROUPED_NM_SEED_SMEM_HEADROOM
from ...tcgen05_constants import TCGEN05_GROUPED_OUTPUT_RING
from ...tcgen05_constants import TCGEN05_GROUPED_OUTPUT_STAGED_SUBTILE
from ...tcgen05_constants import TCGEN05_GROUPED_PREFIX_ADAPTIVE_N_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_GROUPED_RUNTIME_DIRECT_CLC_MAX_CLUSTERS
from ...tcgen05_constants import TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_GROUPED_STATIC_COMMON_K_BLOCK_PAIRS
from ...tcgen05_constants import TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_GROUPED_STATIC_RESERVED_SMS_MAX
from ...tcgen05_constants import TCGEN05_GROUPED_SUPPORTED_CAPABILITIES
from ...tcgen05_constants import TCGEN05_GROUPED_WORKLIST_BLOCK_K_CHOICES
from ...tcgen05_constants import TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE
from ...tcgen05_constants import TCGEN05_GROUPED_WORKLIST_MAX_AB_STAGES
from ...tcgen05_constants import TCGEN05_GROUPED_WORKLIST_MEDIUM_SOURCE_M_TILE
from ...tcgen05_constants import TCGEN05_GROUPED_WORKLIST_MMA_M_TILE
from ...tcgen05_constants import TCGEN05_GROUPED_WORKLIST_MMA_N_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_GROUPED_WORKLIST_NM_BESIDE_MAX_AB_STAGES
from ...tcgen05_constants import TCGEN05_GROUPED_WORKLIST_ONE_CTA_SOURCE_M_TILE_CHOICES
from ...tcgen05_constants import TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE
from ...tcgen05_constants import TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CHOICES
from ...tcgen05_constants import TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT
from ...tcgen05_constants import TCGEN05_ONE_CTA_MAX_BLOCK_M
from ...tcgen05_constants import TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_M
from ...tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_N
from ...tcgen05_constants import TCGEN05_TWO_CTA_FP8_SMALL_GRID_BLOCK_M
from ...tcgen05_constants import TCGEN05_TWO_CTA_FP8_SMALL_GRID_BLOCK_N
from ...tcgen05_constants import TCGEN05_TWO_CTA_SEED_L2_GROUPING
from ...tcgen05_constants import TCGEN05_TWO_CTA_SEED_PID_TYPE
from ...tcgen05_constants import TCGEN05_WARP_REGISTER_REALLOCATION_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_WORKLIST_PROGRAM_BOTH_FORMS_INSTRUCTIONS
from ...tcgen05_constants import TCGEN05_WORKLIST_PROGRAM_EXPENSIVE_LIBRARY_CALLS
from ...tcgen05_constants import TCGEN05_WORKLIST_PROGRAM_SUBTILES_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_WORKLIST_PROGRAM_SUBTILES_LOOPED
from ...tcgen05_constants import TCGEN05_WORKLIST_PROGRAM_SUBTILES_UNROLLED
from ...tcgen05_constants import resolve_tcgen05_grouped_worklist_mma_profile
from ...tcgen05_constants import tcgen05_grouped_mn_bind_unseeded
from ...tcgen05_constants import tcgen05_grouped_mn_seed_smem_bytes
from ...tcgen05_constants import tcgen05_grouped_mn_tile_unseeded
from ...tcgen05_constants import tcgen05_grouped_nm_seed_smem_bytes
from ...tcgen05_constants import tcgen05_grouped_worklist_block_sizes
from ...tcgen05_constants import tcgen05_grouped_worklist_epilogue_shape
from ...tcgen05_constants import tcgen05_grouped_worklist_smem_bytes
from ...tcgen05_constants import tcgen05_two_cta_edge_k_tail_seed_overrides
from ...tcgen05_constants import tcgen05_worklist_program_tile
from ...thread_budget import CUTE_REGISTER_TILE_MAX_ELEMENTS
from ...thread_budget import MAX_THREADS_PER_BLOCK
from ...tile_packing import TILES_PER_BLOCK_CHOICES
from ...transposed_stores import stride_one_dims
from ...unpadded_rows import unpadded_row_layout
from ..config_keys import CUTE_AFFINE_SCAN_SCHEDULE_KEY
from ..config_keys import CUTE_CHUNK_PREPARE_SCHEDULE_KEY
from ..config_keys import CUTE_CHUNK_RECURRENCE_DV_PARTITIONS_KEY
from ..config_keys import CUTE_CHUNK_RECURRENCE_REGISTER_CAP_KEY
from ..config_keys import CUTE_GDN_RECURRENCE_EPILOGUE_WARPS_KEY
from ..config_keys import CUTE_GDN_RECURRENCE_MMA_M_KEY
from ..config_keys import CUTE_GDN_RECURRENCE_STAGES_KEY
from ..config_keys import CUTE_GDN_RECURRENCE_TOKEN_GROUPS_KEY
from ..config_keys import CUTE_MASKED_PACKETS_KEY
from ..config_keys import _cute_chunk_recurrence_config_is_safe
from ..flash_surface import cute_flash_gated_seed_configs
from ..flash_surface import cute_flash_seed_configs
from ..flash_surface import pdl_searched
from ..search_surface import _cute_tile_vector_lanes
from ..search_surface import _thread_count
from ..search_surface import _tile_axis_threads
from ..search_surface import cute_lane_carry_row
from ..search_surface import cute_lone_row_reduction
from ..search_surface import enable_cute_affine_scan_search
from ..search_surface import enable_cute_async_load_pipeline
from ..search_surface import enable_cute_bf16x2_recurrence
from ..search_surface import enable_cute_chunk_prepare_schedule_search
from ..search_surface import enable_cute_chunk_recurrence_search
from ..search_surface import enable_cute_gdn_recurrence_search
from ..search_surface import enable_cute_packet_prefetch
from ..search_surface import enable_cute_proven_bounds
from ..search_surface import enable_cute_topk_search
from ..search_surface import extremum_packet_loads
from ..search_surface import fmnmx_extrema_offered
from ..search_surface import guarded_lanes_offered
from ..search_surface import loads_gather_along
from ..search_surface import loads_take_packets
from ..search_surface import packet_tile_storage_order
from ..search_surface import predicated_element_loads_offered
from ..search_surface import realigned_load_lanes
from .cute_launch_bounds import POINTWISE_DEFAULT_CAPABILITIES
from .cute_launch_bounds import POINTWISE_DEFAULT_ELEMENTS
from .cute_launch_bounds import divides_an_index
from .cute_launch_bounds import loads_addresses
from .cute_launch_bounds import same_in_any_tile
from .cute_launch_bounds import tile_is_modelled
from .cute_nest_storage import accesses_traced_tensors
from .cute_nest_storage import addresses_are_traced
from .cute_nest_storage import host_tensor_accesses
from .cute_nest_storage import lanes_may_meet
from .cute_nest_storage import proven_apart

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from .....autotuner.config_fragment import BlockSizeFragment
    from .....autotuner.config_spec import ConfigSpec
    from .....autotuner.config_spec import LoopOrderSpec
    from .....autotuner.config_spec import MatmulFact
    from .....autotuner.config_spec import MemoryOpFact
    from .....autotuner.config_spec import PointwiseElementwiseFact
    from .....autotuner.config_spec import ReductionLoopSpec
    from ....autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ....device_ir import DeviceIR
    from ...cute_mma import Tcgen05GroupedWorklistAnalysis
    from ...gdn_recurrence import GdnRecurrenceGeometry
    from ...grouped_worklist_policy import GroupedWorklistTargetPolicy
    from ...selection.topk import CuteTopKPlan


def _seq_config_list(
    seq: Any,  # noqa: ANN401 - BlockIdSequence of any spec type
    overrides: Mapping[int, object],
) -> list[object]:
    """Build a full-length config list for a BlockIdSequence, filling
    non-overridden slots with each spec's default. Slot order varies
    (e.g. ``num_threads`` registers tile slots first
    while ``cute_vector_widths`` keeps the rdim slot at index 0), so build
    by block id instead of by position."""
    return [
        overrides[item.block_id] if item.block_id in overrides else item._fill_missing()
        for item in seq
    ]


def _has_async_state_load_candidate(env: CompileEnvironment) -> bool:
    """Cheap device-IR gate for the stricter generated-AST matcher.

    This intentionally admits an input-layout-independent superset: a 16-bit
    tensor that is both read and written in one graph. The late AST pass proves
    the exact vector width, row/thread coverage, address equality, and alias
    facts from cache-specialized metadata.
    """
    by_tensor_graph: dict[tuple[str, int], list[MemoryOpFact]] = {}
    for fact in env.config_spec.memory_op_facts:
        if (
            fact.tensor_name is None
            or fact.dtype not in (torch.float16, torch.bfloat16)
            or fact.ndim < 2
        ):
            continue
        by_tensor_graph.setdefault((fact.tensor_name, fact.graph_id), []).append(fact)
    return any(
        any(fact.kind == "load" for fact in tensor_facts)
        and any(fact.kind == "store" for fact in tensor_facts)
        for tensor_facts in by_tensor_graph.values()
    )


class CutePackedSingleTokenRank1Heuristic(AutotunerHeuristic):
    """Seed packed one-warp single-token rank-1 recurrences.

    This is deliberately a cheap structural superset of the fail-closed FX
    matcher.  It never keys on a function or tensor name: the late matcher
    remains responsible for proving the complete recurrence and its layouts.
    """

    name = "cute_packed_single_token_rank1"
    backend = "cute"
    priority = 12
    CACHE_SPECIALIZATION_FACTS = frozenset({"input_tensor_metadata"})

    @classmethod
    def _value_block_id(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> int | None:
        spec = env.config_spec
        grid_fact = spec.kernel_grid_fact
        if (
            spec.matmul_facts
            or len(spec.block_sizes) != 1
            or grid_fact is None
            or len(grid_fact.roots) != 1
        ):
            return None
        (root,) = grid_fact.roots
        if len(root.block_ids) != 3:
            return None
        value_spec = cast("Any", spec.block_sizes[0])
        if value_spec.block_id != root.block_ids[-1] or not any(
            value_spec.min_size <= tile <= value_spec.max_size for tile in (8, 16)
        ):
            return None

        reduction_blocks = [block for block in env.block_sizes if block.reduction]
        if len(reduction_blocks) != 1:
            return None
        try:
            reduction_size = int(reduction_blocks[0].numel)
        except (TypeError, ValueError):
            return None
        if reduction_size != 128:
            return None

        facts = [fact for fact in spec.memory_op_facts if fact.tensor_name is not None]
        root_index_loads = [
            fact
            for fact in facts
            if fact.graph_id == root.root_graph_id
            and fact.kind == "load"
            and fact.ndim == 1
            and fact.dtype in (torch.int32, torch.int64)
        ]
        if len(root_index_loads) != 1:
            return None

        by_tensor_graph: dict[tuple[str, int], list[MemoryOpFact]] = {}
        by_tensor: dict[str, list[MemoryOpFact]] = {}
        for fact in facts:
            assert fact.tensor_name is not None
            by_tensor_graph.setdefault((fact.tensor_name, fact.graph_id), []).append(
                fact
            )
            by_tensor.setdefault(fact.tensor_name, []).append(fact)
        state_candidates = [
            (name, graph_id)
            for (name, graph_id), tensor_facts in by_tensor_graph.items()
            if tensor_facts[0].dtype is torch.bfloat16
            and tensor_facts[0].ndim == 4
            and sum(fact.kind == "load" for fact in tensor_facts) == 1
            and sum(fact.kind == "store" for fact in tensor_facts) == 1
        ]
        if len(state_candidates) != 1:
            return None
        _, recurrence_graph_id = state_candidates[0]
        has_packed_input = any(
            tensor_facts[0].dtype is torch.bfloat16
            and tensor_facts[0].ndim == 2
            and sum(
                fact.kind == "load" and fact.graph_id == recurrence_graph_id
                for fact in tensor_facts
            )
            >= 3
            for tensor_facts in by_tensor.values()
        )
        has_branched_output = any(
            tensor_facts[0].dtype is torch.bfloat16
            and tensor_facts[0].ndim == 4
            and all(fact.kind == "store" for fact in tensor_facts)
            and any(fact.graph_id == recurrence_graph_id for fact in tensor_facts)
            and any(fact.graph_id != recurrence_graph_id for fact in tensor_facts)
            for tensor_facts in by_tensor.values()
        )
        return value_spec.block_id if has_packed_input and has_branched_output else None

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return cls._value_block_id(env, device_ir) is not None

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        return (
            cls.CACHE_SPECIALIZATION_FACTS
            if cls._value_block_id(env, device_ir) is not None
            else frozenset()
        )

    @classmethod
    def _seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        value_block_id = cls._value_block_id(env, device_ir)
        if value_block_id is None:
            return []
        spec = env.config_spec
        value_spec = cast("Any", spec.block_sizes[0])
        reduction_blocks = [block for block in env.block_sizes if block.reduction]
        if len(reduction_blocks) != 1:
            return []
        reduction_block_id = reduction_blocks[0].block_id
        if not {value_block_id, reduction_block_id}.issubset(
            spec.num_threads.valid_block_ids()
        ):
            return []

        def make_seed(tile_rows: int, num_warps: int) -> Config:
            num_threads = (
                _seq_config_list(
                    spec.num_threads,
                    {
                        value_block_id: 1,
                        reduction_block_id: 32,
                    },
                )
                if num_warps == 1
                else _seq_config_list(spec.num_threads, {})
            )
            return Config(
                block_sizes=cast(
                    "list[int]",
                    _seq_config_list(
                        spec.block_sizes,
                        {value_block_id: tile_rows},
                    ),
                ),
                # CuTe SIMT autotuning represents launch topology with
                # per-axis ``num_threads``.  Keep ``num_warps`` as the direct,
                # pinned-config compatibility signal, but encode one value-row
                # thread by 32 reduction threads so flatten/unflatten preserves
                # the one-warp seed.
                num_threads=cast("list[int]", num_threads),
                loop_orders=[[2, 1, 0]],
                num_warps=num_warps,
                num_stages=1,
                indexing="pointer",
                pid_type="flat",
            )

        seeds = [
            make_seed(tile_rows, 1)
            for tile_rows in (16, 8)
            if value_spec.min_size <= tile_rows <= value_spec.max_size
        ]
        if value_spec.min_size <= 16 <= value_spec.max_size:
            # Preserve an explicit path to the existing 256-thread B1 body.
            seeds.append(make_seed(16, 8))
        return seeds

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls._seed_configs(env, device_ir)
        return seeds[0] if seeds else None

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config] | None:
        seeds = cls._seed_configs(env, device_ir)
        return seeds or None


class CuteFixedTokenRank1Heuristic(AutotunerHeuristic):
    """Seed the grouped fixed-token rank-1 recurrence schedule.

    The seed is intentionally selected from device-IR structure rather than a
    function or benchmark name.  The late fixed-token matcher remains the
    authority and fails closed unless it proves the complete recurrence.
    """

    name = "cute_fixed_token_rank1"
    backend = "cute"
    priority = 13
    CACHE_SPECIALIZATION_FACTS = frozenset({"input_tensor_metadata"})

    @classmethod
    def _value_block_id(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> int | None:
        spec = env.config_spec
        grid_fact = spec.kernel_grid_fact
        if (
            spec.matmul_facts
            or len(spec.block_sizes) != 1
            or grid_fact is None
            or len(grid_fact.roots) != 1
        ):
            return None
        (root,) = grid_fact.roots
        if len(root.block_ids) != 3:
            return None
        value_spec = cast("Any", spec.block_sizes[0])
        if (
            value_spec.block_id != root.block_ids[-1]
            or not value_spec.min_size <= 32 <= value_spec.max_size
        ):
            return None

        reduction_blocks = [block for block in env.block_sizes if block.reduction]
        if len(reduction_blocks) != 1:
            return None
        try:
            reduction_size = int(reduction_blocks[0].numel)
        except (TypeError, ValueError):
            return None
        if reduction_size != 128:
            return None

        by_tensor_graph: dict[tuple[str, int], list[MemoryOpFact]] = {}
        for fact in spec.memory_op_facts:
            if (
                fact.tensor_name is not None
                and fact.graph_id == root.root_graph_id
                and fact.dtype is torch.bfloat16
            ):
                by_tensor_graph.setdefault(
                    (fact.tensor_name, fact.graph_id), []
                ).append(fact)
        state_store_counts = [
            sum(fact.kind == "store" for fact in tensor_facts)
            for tensor_facts in by_tensor_graph.values()
            if tensor_facts[0].ndim == 4
            and sum(fact.kind == "load" for fact in tensor_facts) == 1
        ]
        if (
            len(state_store_counts) != 1
            or not 2 <= state_store_counts[0] <= 6
            or sum(
                fact.kind == "store" and fact.ndim == 3
                for fact in spec.memory_op_facts
                if fact.graph_id == root.root_graph_id
            )
            != state_store_counts[0]
        ):
            return None
        return value_spec.block_id

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return cls._value_block_id(env, device_ir) is not None

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        return (
            cls.CACHE_SPECIALIZATION_FACTS
            if cls._value_block_id(env, device_ir) is not None
            else frozenset()
        )

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        value_block_id = cls._value_block_id(env, device_ir)
        if value_block_id is None:
            return None
        return Config(
            block_sizes=cast(
                "list[int]",
                _seq_config_list(
                    env.config_spec.block_sizes,
                    {value_block_id: 32},
                ),
            ),
            num_warps=4,
            num_stages=1,
            indexing="pointer",
            pid_type="flat",
        )


def _affine_scan_search_context(
    env: CompileEnvironment, *, require_supported_extent: bool
) -> tuple[int, int, int, dict[tuple[str, int], list[MemoryOpFact]]] | None:
    spec = env.config_spec
    grid_fact = spec.kernel_grid_fact
    if (
        spec.matmul_facts
        or len(spec.block_sizes) != 1
        or grid_fact is None
        or len(grid_fact.roots) != 1
    ):
        return None
    (root,) = grid_fact.roots
    row_spec = cast("Any", spec.block_sizes[0])
    row_block_id = row_spec.block_id
    if row_block_id not in root.block_ids:
        return None

    reduction_blocks = [block for block in env.block_sizes if block.reduction]
    if len(reduction_blocks) != 1:
        return None
    reduction = reduction_blocks[0]
    try:
        feature_extent = int(reduction.numel)
    except (TypeError, ValueError):
        return None
    if require_supported_extent and feature_extent != 128:
        return None

    by_tensor: dict[tuple[str, int], list[MemoryOpFact]] = {}
    for fact in spec.memory_op_facts:
        if fact.tensor_name is not None and fact.graph_id == root.root_graph_id:
            by_tensor.setdefault((fact.tensor_name, fact.graph_id), []).append(fact)
    return row_block_id, reduction.block_id, len(root.block_ids), by_tensor


def _affine_scan_search_geometry(
    env: CompileEnvironment,
) -> tuple[int, int, int, int] | None:
    """Infer an unambiguous seed from a possible affine-scan region.

    This is deliberately a structural superset of the semantic matcher.  The
    late lowering remains authoritative for the recurrence, accesses, aliases,
    and generated thread coordinates.
    """

    context = _affine_scan_search_context(env, require_supported_extent=True)
    if context is None:
        return None
    row_block_id, feature_block_id, root_rank, by_tensor = context
    possible_step_counts: set[int] = set()
    for state_key, tensor_facts in by_tensor.items():
        if (
            tensor_facts[0].dtype is not torch.bfloat16
            or tensor_facts[0].ndim < 2
            or not any(fact.kind == "load" for fact in tensor_facts)
        ):
            continue
        step_count = sum(fact.kind == "store" for fact in tensor_facts)
        if not 2 <= step_count <= 8:
            continue
        non_state_stores = sum(
            fact.kind == "store" and fact.dtype is torch.bfloat16
            for key, other_facts in by_tensor.items()
            if key != state_key
            for fact in other_facts
        )
        if non_state_stores >= step_count:
            possible_step_counts.add(step_count)
    if len(possible_step_counts) != 1:
        return None
    (step_count,) = possible_step_counts
    return row_block_id, feature_block_id, step_count, root_rank


def _may_have_affine_scan(
    env: CompileEnvironment, *, require_supported_extent: bool
) -> bool:
    """Cheap superset used to expose direct choices without seed assumptions."""

    context = _affine_scan_search_context(
        env, require_supported_extent=require_supported_extent
    )
    if context is None:
        return False
    by_tensor = context[3]
    return any(
        tensor_facts[0].dtype is torch.bfloat16
        and tensor_facts[0].ndim >= 2
        and any(fact.kind == "load" for fact in tensor_facts)
        and sum(fact.kind == "store" for fact in tensor_facts) >= 2
        and sum(
            fact.kind == "store" and fact.dtype is torch.bfloat16
            for other_name, other_facts in by_tensor.items()
            if other_name != name
            for fact in other_facts
        )
        >= 2
        for name, tensor_facts in by_tensor.items()
    )


class CuteAffineScanHeuristic(AutotunerHeuristic):
    """Expose the generic direct-affine schedule behind a structural gate."""

    name = "cute_affine_scan"
    backend = "cute"
    priority = 8
    CACHE_SPECIALIZATION_FACTS = frozenset({"input_tensor_metadata"})

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        capability = env.config_spec.target_device_capability
        if capability is None or capability < (8, 0) or not env.settings.fast_math:
            return frozenset()
        if not _may_have_affine_scan(env, require_supported_extent=False):
            return frozenset()
        if not _may_have_affine_scan(env, require_supported_extent=True):
            return cls.CACHE_SPECIALIZATION_FACTS
        geometry = _affine_scan_search_geometry(env)
        enable_cute_affine_scan_search(
            env.config_spec, step_count=None if geometry is None else geometry[2]
        )
        # The geometry predicate consumes runtime tensor extents.  Keep the
        # negative binding specialized too, so a later dynamic-shape call that
        # does match cannot reuse a ConfigSpec where the choices stayed hidden.
        return cls.CACHE_SPECIALIZATION_FACTS

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return env.config_spec.cute_affine_scan_schedule is not None

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config] | None:
        geometry = _affine_scan_search_geometry(env)
        if geometry is None or env.config_spec.cute_affine_scan_schedule is None:
            return None
        row_block_id, feature_block_id, step_count, root_rank = geometry
        from ...direct_affine_plan import DirectAffineMma
        from ...direct_affine_plan import decode_direct_affine_schedule
        from ...direct_affine_plan import select_direct_affine_schedule

        schedule_name = select_direct_affine_schedule(step_count)
        schedule = decode_direct_affine_schedule(schedule_name)
        if schedule is None:
            return None
        row_extent = 64 if schedule.mma is DirectAffineMma.M16N8 else 128
        row_spec = cast("Any", env.config_spec.block_sizes[0])
        if not row_spec.min_size <= row_extent <= row_spec.max_size or not {
            row_block_id,
            feature_block_id,
        }.issubset(env.config_spec.num_threads.valid_block_ids()):
            return None
        values = {
            "block_sizes": cast(
                "list[int]",
                _seq_config_list(
                    env.config_spec.block_sizes,
                    {row_block_id: row_extent},
                ),
            ),
            "num_threads": cast(
                "list[int]",
                _seq_config_list(
                    env.config_spec.num_threads,
                    {row_block_id: row_extent // 16, feature_block_id: 32},
                ),
            ),
            "loop_orders": [list(reversed(range(root_rank)))],
            "num_warps": row_extent // 16,
            "num_stages": 1,
            "indexing": "pointer",
            "pid_type": "flat",
            CUTE_AFFINE_SCAN_SCHEDULE_KEY: schedule_name,
        }
        return [Config.from_dict(values)]

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None


class CuteAsyncStateLoadHeuristic(AutotunerHeuristic):
    """Seed the proven shared-memory ring for in-place vector state updates.

    Eligibility is deliberately broader than codegen matching so it can be
    derived from stable device-IR facts. The AST pass is fail-closed and emits
    no shared allocation unless one exact disjoint row/vector region matches.
    """

    name = "cute_async_state_load"
    backend = "cute"
    priority = 1

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        if cp_async_supported(
            env.config_spec.target_device_capability
        ) and _has_async_state_load_candidate(env):
            enable_cute_async_load_pipeline(env.config_spec)
            enable_cute_bf16x2_recurrence(env.config_spec)
            enable_cute_proven_bounds(env.config_spec)
            # Generated scheduling consumes exact tensor extents and strides.
            # Make those values part of the bound-kernel cache key so a later
            # dynamic-shape/layout call cannot reuse an incompatible ring.
            return frozenset({"input_tensor_metadata"})
        return frozenset()

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return (
            cp_async_supported(env.config_spec.target_device_capability)
            and env.config_spec.cute_async_load_pipeline_enabled
        )

    @staticmethod
    def _seed_overrides() -> dict[str, object]:
        return {
            "cute_async_load_stages": 5,
            "cute_async_load_lookahead": 4,
            "cute_async_load_group_rows": 2,
            "cute_async_load_cache": "cg",
            "cute_proven_bounds": False,
        }

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        if not cls.is_eligible(env, device_ir):
            return None
        values = dict(env.config_spec.autotune_reference_config().config)
        values.update(cls._seed_overrides())
        return Config.from_dict(values)


def _loads_32_byte_packets(spec: ConfigSpec) -> bool:
    """Whether the target loads a 32-byte packet in one instruction (sm_100
    and later); an unknown target does not."""
    return (spec.target_device_capability or (0, 0)) >= (10, 0)


def _cute_static_block_extent(env: CompileEnvironment, block_id: int) -> int | None:
    size = env.block_sizes[block_id].size
    if not isinstance(size, (int, torch.SymInt)):
        return None
    extent = env.specialize_expr(env.shape_env.replace(_to_sympy(size)))
    return int(extent) if extent.is_Integer else None


def _cute_seed_vec_width(
    env: CompileEnvironment,
    rl_spec: ReductionLoopSpec,
    device_ir: DeviceIR,
) -> int:
    """Pick a default vector width for the cute_vector_widths seed.

    Returns 1 (scalar) when the kernel has no plausible LDG.128 win, or
    the dtype is not supported by the vector load helper. For supported
    dtypes, prefer 4 (fp32) / 8 (fp16/bf16) when the reduction is wide
    enough that a vec-load actually halves the number of inner-loop
    iters.  For fp16/bf16 the V=8 seed is sampled even when the picked
    tile doesn't exactly match the seed size_hint — the per-block
    strategy at construction time validates ``EPT % V == 0`` and falls
    back to V=1 if the chosen lattice can't fit V=8, so over-seeding is
    safe and lets the hill-climber discover the V>1 lattices that lift
    softmax-style reductions from scalar LDG to LDG.64/LDG.128.
    """
    spec = env.config_spec
    if not spec.cute_vector_widths.valid_block_ids():
        return 1
    if rl_spec.size_hint < (spec.max_reduction_threads or 1024):
        # Reduction extent barely fits in one wide chunk; vec wouldn't
        # remove enough loop iters to matter.
        return 1
    return _cute_tile_seed_vec_width_for_dtype(
        _cute_tile_inner_block_dtype(
            env, device_ir, rl_spec.block_id, allow_symbolic=True
        )
    )


def _has_one_sized_reduction_loop(spec: ConfigSpec) -> bool:
    """One reduction loop that carries a sized reduction, and no matmul.

    The loop must carry a reduction: a pointwise kernel's rollable full
    slice (rope's half dim) registers a reduction loop too, and one row per
    CTA is the wrong family for it."""
    if len(spec.reduction_loops) != 1 or spec.matmul_facts:
        return False
    fact = spec.reduction_kernel_fact
    return fact is not None and any(
        descriptor.category in SIZED_REDUCTION_CATEGORIES
        for descriptor in fact.reductions
    )


def _is_row_reduction_over_tiles(env: CompileEnvironment) -> bool:
    """A row reduction whose rows are indexed by several tile axes.

    ``is_canonical_row_reduction`` admits one tile axis; a batched softmax
    (``hl.tile([b, m])`` with the row as a full slice) has two.  Every tile
    axis must accept block size 1 so the seeds spell one row per CTA; the
    single reduction loop and the absence of matmul facts are as for the
    canonical form.  CuTe-only: the Triton heuristics keep the shared gate.
    """
    spec = env.config_spec
    if len(spec.block_sizes) < 2 or not _has_one_sized_reduction_loop(spec):
        return False
    return all(
        max(bs_spec.min_size, bs_spec.autotuner_min) <= 1
        for bs_spec in spec.block_sizes
    )


def _rows_beside(
    env: CompileEnvironment, device_ir: DeviceIR, row: int
) -> list[int] | None:
    """The other blocks that the kernel reduces, when each can run on the threads of
    ``row`` (a half row ``x[tile, :half]`` beside the whole row, the rows of a second
    tensor of another width), else ``None``.

    The emitter decides it for each config
    (``CutePersistentReductionEmitter._reduction_axis_partner``); this is what it asks
    of the kernel: torch reductions of one root loop, outside of branches, of which no
    value carries two of the blocks, one over ``row`` among them, and none an argmin or
    argmax."""
    spec = env.config_spec
    fact = spec.reduction_kernel_fact
    reductions = fact.reductions if fact is not None else ()
    reduced = {descriptor.block_id for descriptor in reductions}
    others = sorted(reduced - {row})
    if not others:
        return others
    # Imported here: device_ir imports the backends while it is initialized.
    from ....device_ir import IfGraphInfo

    if (
        row not in reduced
        or len(device_ir.grid_block_ids) != 1
        or spec.matmul_facts
        or spec.cute_user_reduce_block_ids
        or spec.cute_scanned_block_ids
        or spec.cute_indexed_reduction_block_ids
        or any(isinstance(graph, IfGraphInfo) for graph in device_ir.graphs)
    ):
        return None
    # The lowering imports the language, which imports the heuristics.
    from ...reduction_emitter import _cute_blocks_share_a_value

    host_function = device_ir.host_function
    assert host_function is not None
    # Its check reads the host function's symbol origins, which codegen has current and
    # the seed hooks do not.
    with host_function:
        if any(
            _cute_blocks_share_a_value(env, first, second)
            for first, second in combinations([row, *others], 2)
        ):
            return None
    return others


def with_packets_beside(
    env: CompileEnvironment, device_ir: DeviceIR, seeds: Sequence[Config]
) -> list[Config]:
    """``seeds``, those that give the row of the kernel's reduction loop packets with
    packets as wide for the rows reduced on its threads (``_rows_beside``), up to 16
    bytes of the type loaded along each.

    The row families spell the packets of the one row they lay out.  The other walked
    its elements one at a time beside it: an RMSNorm over 4096 bf16 elements and one
    over their first half took 17.0 us in the best seed, and 11.5 with packets of 8 on
    both (4096 rows, GB300)."""
    spec = env.config_spec
    widths = spec.cute_vector_widths
    if len(spec.reduction_loops) != 1:
        return list(seeds)
    row = spec.reduction_loops[0].block_id
    beside = {
        block_id: _cute_tile_seed_vec_width_for_dtype(
            _cute_tile_inner_block_dtype(env, device_ir, block_id)
        )
        for block_id in _rows_beside(env, device_ir, row) or ()
        if block_id in widths.valid_block_ids()
    }
    if not beside or row not in widths.valid_block_ids():
        return list(seeds)

    def widened(seed: Config) -> Config:
        listed = seed.config.get("cute_vector_widths")
        if not isinstance(listed, list) or len(listed) != len(widths):
            return seed
        packet = listed[widths.block_id_to_index(row)]
        if not isinstance(packet, int) or packet <= 1:
            return seed
        new = list(listed)
        for block_id, widest in beside.items():
            index = widths.block_id_to_index(block_id)
            choices = widths[index]._fragment(spec).choices
            width = min(packet, widest)
            if new[index] in (1, None) and width in choices:
                new[index] = width
        return Config.from_dict(deepcopy(seed.config) | {"cute_vector_widths": new})

    return [widened(seed) for seed in seeds]


def _row_tile_groups(
    env: CompileEnvironment, device_ir: DeviceIR, row: int | None = None
) -> list[list[int]] | None:
    """The block sizes that tile the rows of the kernel's reduction loop, or
    ``None`` when the row heuristics' layouts do not fit the kernel.  One
    list per root loop over the rows (one for loops that share their block
    sizes), as block ids from the outermost tile axis to the innermost.

    The row heuristics seed layouts of one row: rows per CTA on the block
    sizes, and threads, packets and loop trips on the loop's block.
    ``is_canonical_row_reduction`` and ``_is_row_reduction_over_tiles`` count
    block sizes and reduction loops, which two kinds of kernel pass whose
    rows the layouts do not fit:

    * A kernel that reduces a second block which cannot run on the threads of
      the row (``_rows_beside``): in a root loop of its own, in a branch,
      over an argmax.  A graph rolls one reduction dim
      (``DeviceIR.register_rollable_reductions``), so the second block has no
      loop and stays persistent beside the row.  On an axis of its own it
      gets the threads that the row's layout leaves it, often one, which
      every thread of the row repeats.
    * A kernel with a block size that is no tile axis of the rows: an
      ``hl.tile`` device loop nested in the row loop, the tile of a root
      loop that neither reduces nor sweeps the rows, a registered block size
      that a second loop uses over another extent.  The seeds set every
      block size to one "row" per CTA.  So every block size is a tile axis
      of a root loop over the rows, one that reduces rows of that width or
      sweeps them (the graphs that roll the row's block:
      ``DeviceIR.rolled_reductions``), and two such loops share no block
      size unless they have the same ones in the same order.  A loop over
      the rows may have none (an ``hl.grid`` loop, whose rows no block size
      counts), and several may each have their own (a q and a k
      normalization in two root loops: one row per CTA is one row of
      either).

    A list comes in its root loop's order, which is not the order the block
    sizes were registered in: ``hl.tile([b, m], block_size=[None, size])``
    registers the inner axis' block size first.
    """
    spec = env.config_spec
    grid = spec.kernel_grid_fact
    fact = spec.reduction_kernel_fact
    reductions = fact.reductions if fact is not None else ()
    if row is None:
        row = spec.reduction_loops[0].block_id
    if grid is None or _rows_beside(env, device_ir, row) is None:
        return None
    block_sizes = spec.block_sizes.valid_block_ids()
    if any(
        not isinstance(env.block_sizes[block_id].size, (int, torch.SymInt))
        for block_id in block_sizes
    ):
        return None
    # The root loops over the rows: those that reduce them and those that
    # sweep them.
    row_roots = {
        grid.root_id_for_graph(descriptor.graph_id) for descriptor in reductions
    } | {
        grid.root_id_for_graph(rolled.original_graph_id)
        for rolled in device_ir.rolled_reductions
        if rolled.used_rdim and row in rolled.rolled_block_ids
    }
    # The block sizes among the axes of each, in loop order: one list for
    # loops that have the same ones.
    groups: list[list[int]] = []
    for root in grid.roots:
        axes = [block_id for block_id in root.block_ids if block_id in block_sizes]
        if root.root_graph_id in row_roots and axes and axes not in groups:
            groups.append(axes)
    # Every block size once: lists that share one without being equal
    # repeat it.  A graph outside every root loop has no axes to read.
    if not row_roots <= {root.root_graph_id for root in grid.roots} or sorted(
        block_id for axes in groups for block_id in axes
    ) != sorted(block_sizes):
        return None
    return groups


def _row_tile_axes(
    env: CompileEnvironment, device_ir: DeviceIR, row: int | None = None
) -> list[int] | None:
    """The tile axes of the rows, outermost first, when the row loops that
    have block sizes all have the same ones (``_row_tile_groups``), else
    ``None``.  The layouts that put several rows in a CTA read it: they give
    the innermost of these axes their rows, which is one axis only here.
    ``row``: the reduced block, when the kernel has no reduction loop."""
    groups = _row_tile_groups(env, device_ir, row)
    return groups[0] if groups is not None and len(groups) == 1 else None


def _is_sole_row_reduction(env: CompileEnvironment, device_ir: DeviceIR) -> bool:
    """Whether the kernel's reduction loop walks rows that every block size
    tiles, and no other reduction needs threads of its own
    (``_row_tile_groups``)."""
    return _row_tile_groups(env, device_ir) is not None


def _is_canonical_sole_row_reduction(
    env: CompileEnvironment, device_ir: DeviceIR
) -> bool:
    """``is_canonical_row_reduction`` on a kernel whose rows the row layouts
    fit (``_is_sole_row_reduction``)."""
    return is_canonical_row_reduction(env) and _is_sole_row_reduction(env, device_ir)


class CuteReductionTileHeuristic(AutotunerHeuristic):
    """Seed config for canonical reduction kernels (RMS norm, softmax, etc.).

    Seeds the "narrow chunk" config: bs=1, nt=1, reduction_loops=[None] for
    N<=max_threads (single-pass persistent reduction) or
    reduction_loops=[max_threads] for N>max_threads (one element per
    thread per iter, no lane loop). This config keeps the M-axis at one
    row per block so the reduction recruits all available threads, and
    the two-pass load fusion (helion/_compiler/cute/fuse_two_pass_loads.py)
    eliminates the redundant gmem reload of x in the post-reduction sweep.

    A persistent row whose static extent is a power of two additionally
    seeds the one-vector-per-thread layout: ``N / V`` threads (a multiple of
    32) each own one 16-byte fragment and the per-thread V-folds are combined
    once with the cross-warp two-stage shared reduce.  For a 1024-wide bf16
    row that is a 128-thread CTA issuing one LDG.128 per thread (the Triton
    kernel's shape) instead of 1024 threads loading one scalar each.

    The row seeds (not the narrow chunk) also pin the reduction reload mode
    to ``register_prefetch``: the per-thread slice is one or two packets, so
    the consume sweeps of a softmax-style kernel re-read registers instead of
    gmem.  Under the default ``auto`` mode the same geometries re-load the row
    (batch_softmax: 3.06 vs 2.68 us at 8x256x1024 fp16, 30.8 vs 24.8 us at
    16x512x4096, against quack's 2.68 / 24.9).
    """

    name = "cute_reduction_tile"
    backend = "cute"
    priority = 29

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return (
            is_canonical_row_reduction(env) or _is_row_reduction_over_tiles(env)
        ) and _is_sole_row_reduction(env, device_ir)

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        spec = env.config_spec
        rl_spec = cast("ReductionLoopSpec", spec.reduction_loops[0])
        max_threads = spec.max_reduction_threads or 1024
        size_hint = rl_spec.size_hint
        if size_hint <= max_threads:
            # Persistent reduction (no roll). The normalize step will keep
            # reduction_loops[0]=None when the M-axis allows it.
            reduction_loops: list[int | None] = [None]
        else:
            reduction_loops = [max_threads]
        seed: dict[str, Any] = {
            "block_sizes": [1] * len(spec.block_sizes),
            "num_threads": _seq_config_list(spec.num_threads, {}),
            "reduction_loops": reduction_loops,
        }
        vec = 1
        if (
            reduction_loops[0] is not None
            or _cute_static_block_extent(env, rl_spec.block_id) is not None
        ):
            vec = _cute_seed_vec_width(env, rl_spec, device_ir)
        if vec > 1:
            seed["cute_vector_widths"] = _seq_config_list(
                spec.cute_vector_widths, {rl_spec.block_id: vec}
            )
        return Config(**seed)

    @classmethod
    def multiwarp_vector_row_seed_config(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        *,
        packet_bytes: int = 16,
        block_id: int | None = None,
    ) -> Config | None:
        """One ``packet_bytes`` vector per thread across a warp-aligned CTA.

        ``PersistentReductionStrategy`` applies ``cute_vector_widths`` only when
        V exactly covers each thread's slice, so the layout needs
        ``num_threads = N / V`` on the reduction block.  Requires a persistent
        (unrolled) static power-of-two extent -- a dynamic extent is masked and
        never vectorized, whatever its size hint -- and whole warps of threads,
        at least one and at most the reduction thread cap: the threads, not
        the extent, meet the cap.  ``packet_bytes=32`` seeds the SM100 32-byte
        packet (half the threads, one LDG.256 per thread: batch_softmax's
        1024-wide fp16 rows run at quack's speed with 64 threads x V16 where
        128 x V8 is 5% and the rolled forms 10-25% slower).

        ``block_id`` is the reduced row, by default the block of the kernel's
        reduction loop.  A row with a loop is left persistent (``None`` in
        its ``reduction_loops`` slot); past the cap it takes the layout where
        the normalized seed stays persistent and gets no seed where it rolls
        (``two_packet_rolled_row_seed_config`` seeds the rolled form).  It
        stays persistent where ``cute_config_forms_wide_vector_row`` keeps it
        so (2048 bf16 elements on 256 threads of one 16-byte packet), and
        where the row's ``reduction_loops`` slot is pinned
        (``persistent_reason``), which normalization never rolls.  A row
        without one (``CuteLooplessVectorRowHeuristic``) is persistent at any
        width, so only its ``N / V`` threads must fit the budget, and the
        seed names no loop.
        """
        spec = env.config_spec
        max_threads = spec.max_reduction_threads or 1024
        if block_id is None:
            block_id = cast("ReductionLoopSpec", spec.reduction_loops[0]).block_id
        looped = block_id in spec.reduction_loops.valid_block_ids()
        extent = _cute_static_block_extent(env, block_id)
        if extent is None:
            return None
        if (
            extent & (extent - 1)
            or block_id not in spec.num_threads.valid_block_ids()
            or block_id not in spec.cute_vector_widths.valid_block_ids()
        ):
            return None
        dtype = _cute_tile_inner_block_dtype(env, device_ir, block_id)
        vec = _cute_tile_seed_vec_width_for_dtype(dtype)
        if vec <= 1:
            return None
        vec = vec * packet_bytes // 16
        choices = (
            spec.cute_vector_widths.block_id_lookup(block_id)._fragment(spec).choices
        )
        if vec not in choices or extent % vec:
            return None
        threads = extent // vec
        if threads < 32 or threads % 32 or threads > max_threads:
            return None
        seed: dict[str, Any] = {
            "block_sizes": [1] * len(spec.block_sizes),
            "num_threads": _seq_config_list(spec.num_threads, {block_id: threads}),
        }
        if looped:
            seed["reduction_loops"] = _seq_config_list(
                spec.reduction_loops, {block_id: None}
            )
        seed["cute_vector_widths"] = _seq_config_list(
            spec.cute_vector_widths, {block_id: vec}
        )
        seed.update(cls._row_reload_entries(spec, block_id))
        config = Config(**seed)
        if looped and extent > max_threads:
            # Past the cap, normalization rolls a row that
            # ``cute_config_forms_wide_vector_row`` declines (an argmax's, a
            # kernel of several roots'): without this check 64 x 2048 bf16
            # argmax rows get two more seeds that normalize to its loop of 32,
            # and two root loops of 2048-wide sums two that normalize to a
            # loop of 1024.  No train or carried kernel has one;
            # test_a_row_past_the_cap_that_rolls_takes_no_one_vector_seed
            # pins the argmax rows.
            try:
                normalized = spec.normalized_config(config)
            except InvalidConfig:
                return None
            if (
                spec.reduction_loops.config_get(normalized.reduction_loops, block_id, 0)
                is not None
                or spec.num_threads.config_get(normalized.num_threads, block_id, 0)
                != threads
            ):
                return None
        return config

    @classmethod
    def past_cap_vector_row_seeds(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        """The one-vector rows ``get_seed_configs`` plants for a row whose
        reduction loop slot is past the reduction thread cap
        (``multiwarp_vector_row_seed_config``: the 16-byte packet and, on
        SM100, the 32-byte one), none for a row within the cap.
        ``postprocess_seed_configs`` drops them where the seeds before them
        take row-stream retention twins."""
        spec = env.config_spec
        if not spec.reduction_loops:
            return []
        block_id = cast("ReductionLoopSpec", spec.reduction_loops[0]).block_id
        extent = _cute_static_block_extent(env, block_id)
        if extent is None or extent <= (spec.max_reduction_threads or 1024):
            return []
        return cls.vector_row_seed_configs(env, device_ir)

    @classmethod
    def vector_row_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR, block_id: int | None = None
    ) -> list[Config]:
        """The one-vector rows of ``multiwarp_vector_row_seed_config`` over
        ``block_id``, in the order ``get_seed_configs`` plants them: the
        16-byte packet, then, where the target loads them, the 32-byte one
        (twice the vector width, so never the same seed)."""
        seeds = [
            cls.multiwarp_vector_row_seed_config(
                env, device_ir, packet_bytes=packet_bytes, block_id=block_id
            )
            for packet_bytes in (16, 32)
            if packet_bytes == 16 or _loads_32_byte_packets(env.config_spec)
        ]
        return [seed for seed in seeds if seed is not None]

    ROLLED_ROW_PACKETS_PER_THREAD = 2

    @classmethod
    def two_packet_rolled_row_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        """Two 16-byte packets per thread per trip over the narrow chunk.

        The rolled counterpart of the one-vector rows for rows wider than the
        thread budget (and the two-packet form of rows that fit it): the chunk
        is the narrow chunk's (the extent when it fits ``max_threads``, else
        the budget) and ``chunk / (2 V)`` threads each load two packets per
        trip.  Requires a static extent that is a whole number of chunks and
        at least one full warp of threads.  batch_softmax's 4096-wide fp16
        rows (64 threads x V8, four trips) run at quack's speed in this form
        (24.8 vs 24.9 us) where the persistent one-vector layouts of that
        width are 30-65% slower and the narrow chunk 20%.
        """
        spec = env.config_spec
        rl_spec = cast("ReductionLoopSpec", spec.reduction_loops[0])
        max_threads = spec.max_reduction_threads or 1024
        block_id = rl_spec.block_id
        extent = _cute_static_block_extent(env, block_id)
        if extent is None:
            return None
        chunk = min(extent, max_threads)
        if spec.max_reduction_loop is not None:
            chunk = min(chunk, spec.max_reduction_loop)
        if (
            chunk < 2
            or extent % chunk
            or block_id not in spec.num_threads.valid_block_ids()
            or block_id not in spec.cute_vector_widths.valid_block_ids()
        ):
            return None
        dtype = _cute_tile_inner_block_dtype(env, device_ir, block_id)
        vec = _cute_tile_seed_vec_width_for_dtype(dtype)
        if vec <= 1:
            return None
        choices = (
            spec.cute_vector_widths.block_id_lookup(block_id)._fragment(spec).choices
        )
        per_thread = vec * cls.ROLLED_ROW_PACKETS_PER_THREAD
        if vec not in choices or chunk % per_thread:
            return None
        threads = chunk // per_thread
        if threads < 32 or threads % 32 or threads > max_threads:
            return None
        seed: dict[str, Any] = {
            "block_sizes": [1] * len(spec.block_sizes),
            "num_threads": _seq_config_list(spec.num_threads, {block_id: threads}),
            "reduction_loops": [chunk],
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths, {block_id: vec}
            ),
            **cls._row_reload_entries(spec, block_id),
        }
        return Config(**seed)

    @classmethod
    def two_packet_persistent_row_seed_config(
        cls, env: CompileEnvironment, rolled: Config
    ) -> Config | None:
        """The two-packet row of one warp held in registers.

        When ``rolled``, the two-packet rolled row
        (``two_packet_rolled_row_seed_config``), is one trip of a single warp,
        the persistent row keeps its layout -- each thread holds two V-wide
        packets ``32 * V`` elements apart (``PersistentReductionStrategy``'s
        chunked lanes, which stay within one warp) -- and every sweep reads
        registers.  The rolled trip re-reads, in each later sweep, the scalar
        loads of a tensor whose rows are not packet aligned; the one-vector
        row of 16 elements per thread spreads those scalar loads over the
        whole row per warp instruction where the two packets span half of it.
        XLNet's relative-shift softmax (bf16 rows of 512 beside a position row
        shifted by one element per row) runs faster in this form, with the
        native warp reductions (``get_seed_configs``), than in the one-vector
        row.  It fires only where the rolled seed's block is that one warp, a
        ``64 * V``-wide row (512 bf16 or f16 elements, 256 fp32): wider rows,
        whose rolled seed takes more warps, get no one-warp row holding more
        packets per thread, a layout not measured here.
        """
        spec = env.config_spec
        block_id = cast("ReductionLoopSpec", spec.reduction_loops[0]).block_id
        threads = spec.num_threads.config_get(
            cast("list[int]", rolled.config["num_threads"]), block_id, 0
        )
        # The rolled row's chunk is the static extent when it fits the
        # thread budget: one trip.
        if threads != 32 or rolled.config["reduction_loops"] != [
            _cute_static_block_extent(env, block_id)
        ]:
            return None
        return Config.from_dict(deepcopy(rolled.config) | {"reduction_loops": [None]})

    @classmethod
    def one_packet_rolled_row_seed_config(
        cls, env: CompileEnvironment, rolled: Config
    ) -> Config | None:
        """The rolled row with one 32-byte packet per thread instead of two
        16-byte ones.

        ``rolled``, the two-packet rolled row
        (``two_packet_rolled_row_seed_config``), keeps its threads, chunk and
        register reloads; the vector width doubles where the target loads 32
        bytes (sm_100).  That moves elements between threads: a thread of
        the two-packet row loads two V-wide packets ``threads * V`` elements
        apart, one in each half of the trip, and here it loads the ``2 * V``
        adjacent elements of one packet, so the threads cover the trip in a
        single run.  The search rarely takes that step itself:
        the two-packet row ties or loses to the scalar narrow chunk, so its
        path ends before the width is drawn.  A pooled LayerNorm over fp32
        rows of 768 (96 threads, one trip) read 2.62 us in this form against
        2.78 for the two-packet row and 2.72-2.75 for the scalar picks of
        three cold searches (B200, kernel alone with a cold L2).
        """
        spec = env.config_spec
        if not _loads_32_byte_packets(spec):
            return None
        block_id = cast("ReductionLoopSpec", spec.reduction_loops[0]).block_id
        vec = cls.ROLLED_ROW_PACKETS_PER_THREAD * spec.cute_vector_widths.config_get(
            cast("list[int]", rolled.config["cute_vector_widths"]), block_id, 1
        )
        return Config.from_dict(
            deepcopy(rolled.config)
            | {
                "cute_vector_widths": _seq_config_list(
                    spec.cute_vector_widths, {block_id: vec}
                )
            }
        )

    WARP_ROWS_PER_CTA = (2, 4)
    WARP_ROWS_MAX_EXTENT = 4096

    @classmethod
    def warp_rows_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        """One warp per row, several rows per CTA.

        Short rows (up to ``WARP_ROWS_MAX_EXTENT`` elements) are latency and
        launch bound; the one-row seeds spend a 32-thread CTA per row (2048
        CTAs for 8 x 256 rows of 1024 fp16) where quack packs four rows into a
        128-thread CTA.  Seeds the innermost tile axis at 2 and 4 rows with as
        many threads on it, 32 threads on the row, 16-byte packets, the row as
        one rolled trip, strided lanes and register-prefetch reloads: the form
        measured at 2.24 us against quack's 2.28 on batch_softmax's 1024-wide
        rows (B200), where the one-row winner reads 2.36.
        """
        spec = env.config_spec
        rl_spec = cast("ReductionLoopSpec", spec.reduction_loops[0])
        block_id = rl_spec.block_id
        extent = _cute_static_block_extent(env, block_id)
        axes = _row_tile_axes(env, device_ir)
        if extent is None or not axes:
            return []
        # The innermost tile axis of the rows, which need not be the last
        # block size registered.
        row_block = axes[-1]
        row_index = spec.block_sizes.block_id_to_index(row_block)
        if (
            extent > cls.WARP_ROWS_MAX_EXTENT
            or block_id not in spec.num_threads.valid_block_ids()
            or row_block not in spec.num_threads.valid_block_ids()
            or block_id not in spec.cute_vector_widths.valid_block_ids()
        ):
            return []
        dtype = _cute_tile_inner_block_dtype(env, device_ir, block_id)
        vec = _cute_tile_seed_vec_width_for_dtype(dtype)
        if vec <= 1 or extent % (32 * vec):
            return []
        choices = (
            spec.cute_vector_widths.block_id_lookup(block_id)._fragment(spec).choices
        )
        if vec not in choices:
            return []
        max_loop = spec.max_reduction_loop
        if max_loop is not None and extent > max_loop:
            return []
        seeds: list[Config] = []
        for rows in cls.WARP_ROWS_PER_CTA:
            if not _block_size_value_reachable(spec, row_index, rows):
                continue
            seed = cls.rolled_rows_seed(
                spec,
                row_index=row_index,
                block_id=block_id,
                extent=extent,
                rows=rows,
                threads=32,
                vec=vec,
            )
            try:
                seeds.append(Config(**seed))
            except Exception:
                continue
        return seeds

    @classmethod
    def rolled_rows_seed(
        cls,
        spec: ConfigSpec,
        *,
        row_index: int,
        block_id: int,
        extent: int,
        rows: int,
        threads: int,
        vec: int,
        slice_threads: Mapping[int, int] | None = None,
        slice_widths: Mapping[int, int] | None = None,
        outer_blocks: Mapping[int, int] | None = None,
    ) -> dict[str, Any]:
        """The config values of the warp rows' form: ``rows`` rows per CTA on
        the tile axis ``row_index`` with as many threads on it, ``threads``
        threads and ``vec``-wide packets on the reduced row ``block_id``, the
        row of ``extent`` elements one rolled trip, strided lanes and
        register-prefetch reloads.  ``slice_threads`` and ``slice_widths`` add
        thread counts and vector widths for other blocks.  ``outer_blocks``
        gives other tile axes, by their index among the block sizes, a block
        above one with as many threads."""
        block_sizes = [1] * len(spec.block_sizes)
        block_sizes[row_index] = rows
        row_block = spec.block_sizes[row_index].block_id
        outer_threads: dict[int, int] = {}
        for index, size in (outer_blocks or {}).items():
            block_sizes[index] = size
            outer_threads[spec.block_sizes[index].block_id] = size
        seed: dict[str, Any] = {
            "block_sizes": block_sizes,
            "num_threads": _seq_config_list(
                spec.num_threads,
                {
                    row_block: rows,
                    block_id: threads,
                    **outer_threads,
                    **(slice_threads or {}),
                },
            ),
            "reduction_loops": [extent],
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths, {block_id: vec, **(slice_widths or {})}
            ),
            **cls._row_reload_entries(spec, block_id),
        }
        if block_id in spec.cute_lane_layouts.valid_block_ids():
            seed["cute_lane_layouts"] = _seq_config_list(
                spec.cute_lane_layouts, {block_id: "strided"}
            )
        return seed

    @classmethod
    def _row_reload_entries(cls, spec: ConfigSpec, block_id: int) -> dict[str, Any]:
        """``register_prefetch`` reloads on the row's reduction block."""
        if block_id not in spec.cute_reduction_reloads.valid_block_ids():
            return {}
        return {
            "cute_reduction_reloads": _seq_config_list(
                spec.cute_reduction_reloads, {block_id: "register_prefetch"}
            )
        }

    SUBWARP_ROWS_MAX_EXTENT = 64

    @classmethod
    def subwarp_rows_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        """Multi-row multi-warp seeds for short static rows (``extent <= 64``,
        such as folding GEMM row-reduction partials ``[L, M, N // 128]``).

        When a row takes fewer than 32 threads (``threads = extent // vec < 32``),
        ``warp_rows_seed_configs`` cannot fire and single-row / small-block seeds
        launch thousands of underfilled CTAs. Packing ``256 // threads`` (e.g.
        64 rows x 4 threads/row = 256 threads/CTA, 32-byte packets on SM100)
        reaches full HBM bandwidth (e.g. 32x4096x32 fold: 11.85 -> 3.35 us on GB300).
        """
        spec = env.config_spec
        rl_spec = cast("ReductionLoopSpec", spec.reduction_loops[0])
        block_id = rl_spec.block_id
        extent = _cute_static_block_extent(env, block_id)
        axes = _row_tile_axes(env, device_ir)
        if (
            extent is None
            or extent < 8
            or extent > cls.SUBWARP_ROWS_MAX_EXTENT
            or extent & (extent - 1)
            or not axes
        ):
            return []
        row_block = axes[-1]
        row_index = spec.block_sizes.block_id_to_index(row_block)
        if (
            block_id not in spec.num_threads.valid_block_ids()
            or row_block not in spec.num_threads.valid_block_ids()
            or block_id not in spec.cute_vector_widths.valid_block_ids()
        ):
            return []
        max_loop = spec.max_reduction_loop
        if max_loop is not None and extent > max_loop:
            return []
        dtype = _cute_tile_inner_block_dtype(env, device_ir, block_id)
        base_vec = _cute_tile_seed_vec_width_for_dtype(dtype)
        if base_vec <= 1:
            return []
        choices = (
            spec.cute_vector_widths.block_id_lookup(block_id)._fragment(spec).choices
        )
        vecs = [base_vec]
        if _loads_32_byte_packets(spec) and base_vec * 2 in choices:
            vecs.insert(0, base_vec * 2)
        seeds: list[Config] = []
        for vec in vecs:
            if vec not in choices or extent % vec:
                continue
            threads = extent // vec
            if threads < 2 or threads >= 32 or threads & (threads - 1):
                continue
            for cta_threads in (256, 128):
                rows = cta_threads // threads
                if not _block_size_value_reachable(spec, row_index, rows):
                    continue
                seed = cls.rolled_rows_seed(
                    spec,
                    row_index=row_index,
                    block_id=block_id,
                    extent=extent,
                    rows=rows,
                    threads=threads,
                    vec=vec,
                )
                # Sub-warp short rows (e.g. 32 floats across 4 threads x V=8)
                # want contiguous blocked packets (LDG.256), not strided scalar
                # loads: 32x4096x32 fold runs 3.35 us blocked vs 7.71 us strided.
                if block_id in spec.cute_lane_layouts.valid_block_ids():
                    seed["cute_lane_layouts"] = _seq_config_list(
                        spec.cute_lane_layouts, {block_id: "blocked"}
                    )
                try:
                    cfg = Config(**seed)
                    spec.normalized_config(cfg)
                except InvalidConfig:
                    continue
                if cfg not in seeds:
                    seeds.append(cfg)
        return seeds

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config] | None:
        primary = cls.get_seed_config(env, device_ir)
        if primary is None:
            return None
        seeds = [primary]
        for alternate in cls.vector_row_seed_configs(env, device_ir):
            if alternate not in seeds:
                seeds.append(alternate)
        rolled = cls.two_packet_rolled_row_seed_config(env, device_ir)
        if rolled is not None and rolled not in seeds:
            seeds.append(rolled)
        persistent = (
            None
            if rolled is None
            else cls.two_packet_persistent_row_seed_config(env, rolled)
        )
        if persistent is not None:
            if env.config_spec.cute_native_redux_sites:
                # The row's max, min or ``any`` takes one ``redux.sync`` per
                # warp; the kernel's structure opens the knob at every shape
                # (``cute_native_redux_sites``).
                persistent = Config.from_dict(
                    deepcopy(persistent.config) | {"cute_warp_fp32_redux": True}
                )
            if persistent not in seeds:
                seeds.append(persistent)
        one_packet = (
            None
            if rolled is None
            else cls.one_packet_rolled_row_seed_config(env, rolled)
        )
        if one_packet is not None and one_packet not in seeds:
            seeds.append(one_packet)
        for warp_rows in cls.warp_rows_seed_configs(env, device_ir):
            if warp_rows not in seeds:
                seeds.append(warp_rows)
        for subwarp_rows in cls.subwarp_rows_seed_configs(env, device_ir):
            if subwarp_rows not in seeds:
                seeds.append(subwarp_rows)
        return seeds


def _access_spans_block(
    env: CompileEnvironment, node: torch.fx.Node, block_id: int
) -> bool:
    """Whether a load / store indexes the whole extent of ``block_id`` on some
    dimension: a slice of the block's size, or the block's tile symbol."""
    tensor = node.args[0] if node.args else None
    fake = tensor.meta.get("val") if isinstance(tensor, torch.fx.Node) else None
    indices = node.args[1] if len(node.args) > 1 else None
    block = env.block_sizes[block_id]
    if (
        not isinstance(fake, torch.Tensor)
        or not isinstance(indices, (list, tuple))
        or not isinstance(block.size, (int, torch.SymInt))
    ):
        return False
    symbol = _symint_sympy_expr(block.var)
    dim = 0
    for item in indices:
        if item is None:
            continue
        if isinstance(item, slice):
            if dim < fake.ndim and env.known_equal(
                compute_slice_size(item, fake.shape[dim]), block.size
            ):
                return True
        else:
            value = item.meta.get("val") if isinstance(item, torch.fx.Node) else item
            if isinstance(value, torch.SymInt) and _symint_sympy_expr(value) == symbol:
                return True
        dim += 1
    return False


def _register_tile_lane_split_orders_memory(
    env: CompileEnvironment, device_ir: DeviceIR, reduction_block_id: int
) -> bool:
    """Whether the body's memory accesses need an order across threads.

    The register tile's lane split orders nothing: a thread barrier has no
    place in a body a later pass rewrites (the lane-reduce placeholder), the
    RAW barrier the IR marks cannot be predicated into an owner thread, and
    no lane's load may move above another lane's store.  Two shapes need such
    an order: a store the same loop region reads back (``out[tile] = ...;
    other[tile] = out[tile] * 2``), and a tensor both loaded and stored
    through an access that does not span the reduction block -- replicated
    on every reduction thread, so one thread's store races another's load
    (``out[tile] += x[:, tile].sum(0)``).  A read-modify-write whose every
    access spans the reduction block keeps each element in one thread (the
    in-place recurrent step) and needs none.
    """
    graphs = device_ir.graphs
    host_function = device_ir.host_function
    assert host_function is not None
    # The walks below tell the ops whose inputs name the kernel's memory by
    # those inputs' host origins (``opaque_access_target``).
    with host_function:
        if intra_loop_raw_reread_block_ids(
            graphs, device_ir.root_ids, device_ir.grid_block_ids, env.backend
        ):
            return True
        shared: set[int] = set()
        for root_id in device_ir.root_ids:
            reads, writes = graph_memory_access_storage_ids(graphs, root_id)
            shared |= reads & writes
    if not shared:
        return False
    for info in graphs:
        for node in info.graph.nodes:
            if node.op != "call_function" or node.target not in (
                language_load,
                language_store,
            ):
                continue
            if _storage_ids(graphs, info.graph_id, node.args[0]) & shared and not (
                _access_spans_block(env, node, reduction_block_id)
            ):
                return True
    return False


def lane_rows_stay_in_registers(
    env: CompileEnvironment, device_ir: DeviceIR, *, views: bool
) -> bool:
    """Whether no two memory accesses of the kernel can need an order across
    the threads of a row held in registers on vector lanes
    (``ConfigSpec.cute_register_lane_rows``).

    Such a row's lane loop is split into passes around the reduction, and a
    thread barrier has no place between the per-lane statements of a pass
    (``cute/lane_loops/split.py`` and ``cute/lane_loops/barriers.py`` refuse
    it), so a kernel that needs one is refused in that layout where its
    rolled rows, which walk the row trip by trip, compile.  The barrier
    analysis reads the generated statements; this reads the device IR and
    fails closed: the one barrier the lane split does place, between its
    passes, for a stored row that reads no reduction and is read back
    (``_stores_for_accumulate_pass``), is not told apart here, and such a
    kernel keeps its rows rolled although that layout compiles.  It holds
    when the kernel has a rollable reduction, every
    storage the kernel writes is touched by atomics alone (the barrier
    analysis orders no two atomics) or by one store of the grid body and
    nothing else, and every tensor the kernel writes is proven apart from
    every other tensor its device code names
    (``tensor_pairs_with_proven_disjoint_storage``, the proof the lane split
    asks: it orders no read and write of tensors that may alias).

    Anything else keeps the row rolled: an atomic beside another kind of
    access of its tensor, an op that may reach memory through its arguments
    (``opaque_access_target``), a stack tensor, a store under a device loop
    or a branch (a loop repeats it, a branch hides it), a second access of a
    stored tensor (a workspace row written before the reduction and read
    back after it; ``out[tile, 0] = s`` beside ``out[tile, :] = ...``, whose
    threads race on one element; also a row read and written in place,
    which the barrier analysis proves to stay in its thread for some forms
    of the load only: not for one with a cache hint), and a written tensor
    beside another that may share its memory: a view of it (``out =
    x.view_as(x)``) or a second argument that has elements of it (``x =
    buffer[:n]`` and ``out = buffer[n - 1:]``; two arguments are apart by the
    storage spans of the inputs the kernel is bound with, or with ``views`` by
    their elements, read here from the example inputs because the binding has not
    recorded its facts yet).  The graphs of the rolled reductions repeat the grid
    body's statements for the rolled form and are not read.
    """
    # Imported here: device_ir imports the backends while it is initialized.
    from ....device_ir import ReductionLoopGraphInfo
    from ....host_function import HostFunction

    spec = env.config_spec
    graphs = device_ir.graphs
    if not spec.reduction_loops:
        return False
    roots = set(device_ir.root_ids)
    origins = HostFunction.current().tensor_to_origin
    # Storage -> its loads and stores, each with whether it is in a grid body.
    accesses: dict[int, list[tuple[torch.fx.Node, bool]]] = {}
    stored: set[int] = set()
    atomic: set[int] = set()
    # The host tensors the device code names, and those a memory op writes.
    tensors: dict[int, torch.Tensor] = {}
    written: set[int] = set()
    for info in graphs:
        if isinstance(info, ReductionLoopGraphInfo):
            continue
        for node in info.graph.nodes:
            named = node_tensor(node)
            if named is not None and named in origins:
                tensors[id(named)] = named
            if node.op != "call_function":
                continue
            if opaque_access_target(node) is not None:
                return False
            if node.target is language_load:
                target = node.args[0]
            elif (target := memory_write_target(node)) is None:
                continue
            if reaches_through_pointers(target):
                return False
            if node.target is not language_load:
                tensor = node_tensor(target)
                if tensor not in origins:
                    # No proof for a write to something the host function
                    # does not know as a tensor.
                    return False
                written.add(id(tensor))
            storages = _storage_ids(graphs, info.graph_id, target)
            if node.target not in (language_load, language_store):
                atomic |= storages
                continue
            for storage in storages:
                accesses.setdefault(storage, []).append((node, info.graph_id in roots))
            if node.target is language_store:
                stored |= storages
    if not atomic.isdisjoint(accesses):
        return False
    # One store of the grid body and nothing else.
    for storage in stored:
        if [in_grid_body for _node, in_grid_body in accesses[storage]] != [True]:
            return False
    # Two arguments can be views of one buffer, which no storage id shows.
    apart = tensor_pairs_with_proven_disjoint_storage(
        env, tensors, allow_unbound=True, views_of=device_ir if views else None
    )
    return all(
        frozenset((write, other)) in apart
        for write in written
        for other in tensors
        if other != write
    )


class CuteRegisterTileHeuristic(AutotunerHeuristic):
    """Seed a per-thread register tile for a reduction over a vectorized tile.

    Kernels that reduce a 2-D tile along its strided axis while the stride-1
    axis stays a free tile (the fused linear-attention state update,
    ``sum(q[:, None] * state, 0)``) get one 16-byte fragment of the stride-1
    axis per thread and a trace-time reduction lane loop outside that vector
    loop (``cute/register_tile_reductions.py``): eight vector threads cover a
    128-byte row segment per warp row, every lane's packet load issues before
    the first store, and each tile column is combined once with the
    shared-memory column reduce.  The seed sizes the reduction thread count so
    the unrolled register tile holds ``CUTE_REGISTER_TILE_MAX_ELEMENTS`` per
    thread, divided by the number of chained reduction levels
    (``register_tile_reduction_levels``): a body whose second reduction reads
    the first one's result (the delta-rule recurrent step) stashes more of the
    tile between its combines.

    Disjoint from ``CuteColumnReductionHeuristic``, which seeds the reduction
    over a serial device-loop axis of a kernel without reduction loops (for
    ``cute_vloop_sink``): this seed needs exactly one reduction loop, so no
    kernel is eligible for both and the seeds need no precedence.

    The seed is also the autotune-off default: it is the SIMT reduction layout
    read off the operand strides (the stride-1 axis on the vectorized lanes,
    the reduction axis on the remaining threads), whereas the base default
    walks the strided axis with the fastest thread index -- a warp reading
    fp32 words 512 B apart, 8-13x slower on the fused linear-attention step
    (124 us vs 14.5 us at [512, 128, 128]) and the same on every
    ``x[i, :, tile].sum(0)``-shaped kernel. The lowering keeps it safe: a body
    the two-pass schedule cannot place regenerates with the rolled lane
    nesting (``RegisterTileUnsupported``), and a lane axis that is not the
    tensor's stride-1 dim loads scalars.  A body whose memory accesses the
    lane split would have to order across threads (a store the loop reads
    back, or a tensor loaded and stored through an access replicated on the
    reduction threads) gets no seed at all: no pass can place that order
    next to the lane-reduce placeholder, so the seed would not compile as
    the default either (``_register_tile_lane_split_orders_memory``).
    """

    name = "cute_register_tile"
    backend = "cute"
    priority = 30
    promote_seed_to_default = True
    # The narrower tile of a short grid depends on the SM count
    # (_short_grid_tile).
    CACHE_SPECIALIZATION_FACTS = frozenset({"device_num_sm"})
    VECTOR_THREADS = 8

    @classmethod
    def _geometry(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, int, int, int, int, int] | None:
        """``(tile_block_id, tile_block, tile_threads, reduction_block_id,
        reduction_threads, vec)``, or ``None`` when the kernel lacks the shape."""
        spec = env.config_spec
        if spec.matmul_facts or len(spec.reduction_loops) != 1:
            return None
        rl_spec = cast("ReductionLoopSpec", spec.reduction_loops[0])
        if rl_spec.block_id not in spec.cute_register_tile_reduction_blocks:
            return None
        if _register_tile_lane_split_orders_memory(env, device_ir, rl_spec.block_id):
            return None
        max_threads = spec.max_reduction_threads
        size_hint = rl_spec.size_hint
        if max_threads is None or size_hint > max_threads or size_hint < 2:
            return None
        tile_block_ids = [
            block_id
            for block_id in spec.block_sizes.valid_block_ids()
            if block_id in spec.cute_vector_widths.valid_block_ids()
            and block_id in spec.num_threads.valid_block_ids()
        ]
        if len(tile_block_ids) != 1:
            return None
        (tile_block_id,) = tile_block_ids
        if rl_spec.block_id not in spec.num_threads.valid_block_ids():
            return None
        numel = env.block_sizes[tile_block_id].numel
        if not isinstance(numel, (int, sympy.Integer)):
            return None
        vec = _cute_tile_seed_vec_width_for_dtype(
            _cute_tile_inner_block_dtype(env, device_ir, tile_block_id)
        )
        if vec <= 1:
            return None
        tile_block = min(int(numel), cls.VECTOR_THREADS * vec)
        if tile_block == int(numel):
            # An extent of fewer than VECTOR_THREADS vectors is tiled by the
            # widest power of two that divides it, as block sizes are powers of
            # two: a column sum over 48 bf16 columns takes 16 (three tiles of
            # two vector threads). The extent itself, block_sizes=[48], is no
            # block size; as the promoted default it failed every config
            # before the first ran ("config[block_sizes][0] must be a power
            # of two, got 48").
            tile_block = prev_power_of_2(tile_block)
            while tile_block > vec and int(numel) % tile_block:
                tile_block //= 2
        if tile_block % vec or (int(numel) % tile_block):
            return None
        tile_threads = tile_block // vec
        # Every accumulate nest after the first keeps more of the tile stashed
        # (the delta-rule step holds the decayed tile, two per-row products
        # and the corrected tile across its two combines), so a chained body
        # takes proportionally fewer lanes per thread to stay inside the
        # live-value budget.
        levels = register_tile_reduction_levels(device_ir.graphs)
        lanes = max(1, CUTE_REGISTER_TILE_MAX_ELEMENTS // vec // levels)
        reduction_threads = next_power_of_2(max(1, -(-size_hint // lanes)))
        if size_hint % reduction_threads or tile_threads * reduction_threads > (
            spec.max_reduction_threads or 1024
        ):
            return None
        if size_hint // reduction_threads < 2:
            # One row per thread needs no lane loop; the persistent
            # one-vector layouts cover that shape.
            return None
        return (
            tile_block_id,
            tile_block,
            tile_threads,
            rl_spec.block_id,
            reduction_threads,
            vec,
        )

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return cls._geometry(env, device_ir) is not None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        geometry = cls._geometry(env, device_ir)
        if geometry is None:
            return None
        (
            tile_block_id,
            tile_block,
            tile_threads,
            reduction_block_id,
            reduction_threads,
            vec,
        ) = geometry
        spec = env.config_spec
        seed: dict[str, Any] = {
            "block_sizes": [
                tile_block if block_id == tile_block_id else 1
                for block_id in spec.block_sizes.valid_block_ids()
            ],
            "num_threads": _seq_config_list(
                spec.num_threads,
                {tile_block_id: tile_threads, reduction_block_id: reduction_threads},
            ),
            "reduction_loops": [None],
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths, {tile_block_id: vec}
            ),
        }
        return Config(**seed)

    # The schedule knobs of ``RegisterTileOptions``: the warp fold of the
    # multi-warp column reduce and the consume nest ahead of the combines.
    SCHEDULE_KNOBS: ClassVar[dict[str, bool]] = {
        "cute_register_tile_warp_fold": True,
        "cute_register_tile_store_first": True,
    }

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config] | None:
        """``[primary, primary + schedule knobs, finer tile + schedule knobs,
        narrower tile + schedule knobs]`` (``_short_grid_tile``: for a grid of
        fewer CTAs than half the SMs).

        The primary stays the autotune-off default.  The alternates make the
        schedule knobs searchable (``_flat_fields`` offers a knob only when a
        compiler seed sets it) and point the search at the finer register
        tile: half the lanes per thread on twice the reduction threads keeps
        more CTAs per SM (fewer live registers each) and shorter CTAs, while
        the column reduce then spans more warps, where the serial
        ``pre > 1`` form reads ``group_span // pre`` partials per column and
        the warp fold does not (fused linear-attention step at
        [512, 128, 128] fp32, L2-warm: 8.4 us -> 8.2 us; the knob-free finer
        tile was 10.0 us).  The cooperative fold, which reads fewer still,
        is not seeded (``RegisterTileOptions``).
        """
        primary = cls.get_seed_config(env, device_ir)
        if primary is None:
            return None
        geometry = cls._geometry(env, device_ir)
        assert geometry is not None
        (
            tile_block_id,
            _tile_block,
            tile_threads,
            reduction_block_id,
            reduction_threads,
            _vec,
        ) = geometry
        spec = env.config_spec
        alternates = [Config.from_dict(deepcopy(primary.config) | cls.SCHEDULE_KNOBS)]
        size_hint = cast("ReductionLoopSpec", spec.reduction_loops[0]).size_hint
        finer = reduction_threads * 2
        if (
            size_hint % finer == 0
            and size_hint // finer >= 2
            and tile_threads * finer <= (spec.max_reduction_threads or 1024)
        ):
            finer_seed = deepcopy(primary.config) | cls.SCHEDULE_KNOBS
            finer_seed["num_threads"] = _seq_config_list(
                spec.num_threads,
                {tile_block_id: tile_threads, reduction_block_id: finer},
            )
            alternates.append(Config.from_dict(finer_seed))
        narrow = cls._short_grid_tile(env, device_ir, geometry)
        if narrow is not None:
            narrow_block, narrow_vec = narrow
            narrow_seed = deepcopy(primary.config) | cls.SCHEDULE_KNOBS
            narrow_seed["block_sizes"] = [
                narrow_block if block_id == tile_block_id else 1
                for block_id in spec.block_sizes.valid_block_ids()
            ]
            narrow_seed["cute_vector_widths"] = _seq_config_list(
                spec.cute_vector_widths, {tile_block_id: narrow_vec}
            )
            alternates.append(Config.from_dict(narrow_seed))
        return [primary, *alternates]

    @classmethod
    def _short_grid_tile(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        geometry: tuple[int, int, int, int, int, int],
    ) -> tuple[int, int] | None:
        """``(tile block, vector width)`` of a narrower register tile for a
        grid of fewer CTAs than half the SMs (the tiles of the vectorized
        block times the CTAs of the grid's other blocks,
        ``_other_block_ctas()``): the tile and its vectors halved together,
        the same vector and reduction threads taking half the columns each,
        while the grid stays that short and the vectors keep two elements or
        more; None when the tile already fills that many CTAs. The primary's
        eight vector threads of 16-byte vectors leave a column sum over a few
        hundred columns a dozen CTAs, too few to fill the GPU."""
        tile_block_id, tile_block, _tile_threads, _reduction, _threads, vec = geometry
        num_sm = _device_num_sm(env)
        if num_sm is None:
            return None
        numel = int(env.block_sizes[tile_block_id].numel)
        other_ctas = _other_block_ctas(env, device_ir, tile_block_id)
        if other_ctas is None:
            return None
        # The primary's tile divides the extent, and so does each half of it:
        # the tile is its vector threads' packets, of 4 elements or more.
        block, width = tile_block, vec
        while numel // block * other_ctas < num_sm // 2 and width > 2:
            block //= 2
            width //= 2
        if block == tile_block:
            return None
        return block, width


def _device_num_sm(env: CompileEnvironment) -> int | None:
    """The SM count of the kernel's device, or None where the device has
    none to report (a CPU bind, a mocked host)."""
    from .....runtime import get_num_sm

    try:
        return get_num_sm(env.device)
    except (AssertionError, NotImplementedError):
        return None


def _other_block_ctas(
    env: CompileEnvironment, device_ir: DeviceIR, block_id: int
) -> int | None:
    """The CTAs of the grid's blocks other than ``block_id``: one per element
    of each tunable block, as the seeds that tile one block give the others,
    and one per tile of a block of fixed size (``hl.tile(n, block_size=1)``,
    which has no autotuner block size). None for a kernel of several root
    loops, whose launch adds the roots' grids (``ForEachProgramID``)."""
    if len(device_ir.grid_block_ids) != 1:
        return None
    tunable = {item.block_id: item.size_hint for item in env.config_spec.block_sizes}
    ctas = 1
    for other in device_ir.grid_block_ids[0]:
        if other == block_id:
            continue
        if other in tunable:
            ctas *= tunable[other]
            continue
        info = env.block_sizes[other]
        if not isinstance(info.size, (int, torch.SymInt)):
            continue
        extent = env.size_hint(info.size)
        source = info.block_size_source
        block = (
            env.size_hint(source.value)
            if isinstance(source, FixedBlockSizeSource)
            else 1
        )
        ctas *= -(-extent // max(block, 1))
    return ctas


def _cute_tile_seed_vec_width_for_dtype(dtype: torch.dtype | None) -> int:
    """V seed for ``PerThreadNDTileStrategy`` lane-loop vec on a given dtype.

    Seeds a full 16-byte LDG.128 per thread per outer iter: V=4 for fp32,
    V=8 for fp16/bf16 (a single ``cute.arch.load(..., V=8)``; the old 4+4
    split workaround for the ``nvvm.load.ext`` ICE is gone as of cutlass
    4.7).
    """
    if dtype is torch.float32:
        return 4
    if dtype in (torch.float16, torch.bfloat16):
        return 8
    return 1


def _cute_reduction_dtype(
    device_ir: DeviceIR, reduction_size: int
) -> torch.dtype | None:
    """The loaded dtype of a row ``reduction_size`` long that takes the
    widest vector (``_cute_tile_seed_vec_width_for_dtype``), or None."""
    # Ignore the integer FakeTensor produced by ``hl.arange`` itself and
    # find a vector-loadable tensor value using that trailing dimension.
    best_dtype: torch.dtype | None = None
    best_width = 1
    for graph_info in device_ir.graphs:
        for node in graph_info.graph.nodes:
            value = node.meta.get("val")
            target_name = getattr(node.target, "__name__", "")
            if (
                isinstance(value, torch.Tensor)
                and value.ndim >= 1
                and isinstance(value.shape[-1], int)
                and value.shape[-1] == reduction_size
                and target_name in ("_host_tensor", "load")
            ):
                width = _cute_tile_seed_vec_width_for_dtype(value.dtype)
                if width > best_width:
                    best_dtype = value.dtype
                    best_width = width
    return best_dtype


def _row_starts_aligned(
    env: CompileEnvironment, tensor: torch.Tensor, dim: int, start: object, vec: int
) -> bool:
    """Whether every row of ``tensor`` walked along ``dim`` from ``start``
    keeps a ``vec``-wide packet at a multiple of ``vec`` aligned, relative to
    the tensor's base: ``start`` and the strides of the other dims (a static
    size-1 dim aside, which never moves an address) are multiples of
    ``vec``.  Decided by ``specialized_multiple``, which guards no shape."""
    return env.specialized_multiple(start, vec) and all(
        env.specialized_multiple(tensor.stride(other), vec)
        for other in range(tensor.ndim)
        if other != dim
        and not (isinstance(tensor.shape[other], int) and tensor.shape[other] == 1)
    )


def _cute_tile_row_blocks(env: CompileEnvironment) -> tuple[int, int] | None:
    """Find row/inner axes in loop order, independent of registration order."""
    blocks = env.config_spec.block_sizes
    if len(blocks) != 2:
        return None
    paths = env.config_spec.cute_tile_loop_paths
    if len(paths) != 1 or not paths[0][0]:
        return None
    block_ids = blocks.valid_block_ids()
    axes = tuple(bid for level in paths[0] for bid in level if bid in block_ids)
    if len(axes) != 2 or set(axes) != set(block_ids):
        return None
    return axes[0], axes[1]


def _cute_tile_inner_block_dtype(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    block_id: int,
    *,
    allow_symbolic: bool = False,
) -> torch.dtype | None:
    """Find ordinary vector-load payloads on the block's innermost axis.

    Prefer floating memory payloads over masks and indices, then indexed loads
    over raw host buffer sizes to identify the axis precisely. Derived values
    remain a fallback for jagged axes. Within a source category choose a width
    fitting every dtype. Conversions alone cannot establish a memory dtype.
    Rolled reductions opt into unresolved extents; other callers stay static.
    """
    bs = env.block_sizes[block_id]
    jagged = env.is_jagged_tile(block_id)
    tile_extent = _to_sympy(bs.var)
    extent = env.specialize_expr(
        env.shape_env.replace(tile_extent if jagged else bs.numel)
    )
    if not jagged and not allow_symbolic and not extent.is_Integer:
        return None
    best_dtype = None
    best_priority = (False, False, False, -1, 0)
    for graph_info in device_ir.graphs:
        for node in graph_info.graph.nodes:
            if node.target is language_load:
                source_priority = 2
            elif node.target is _host_tensor:
                source_priority = 1
            elif jagged:
                source_priority = 0
            else:
                continue
            val = node.meta.get("val")
            if not isinstance(val, torch.Tensor) or val.ndim < 1:
                continue
            width = _cute_tile_seed_vec_width_for_dtype(val.dtype)
            if source_priority == 0 and width <= 1:
                continue
            last = _to_sympy(val.shape[-1])
            same_axis = last == tile_extent
            # Memory > derived values; exact axis > coincidental buffer size;
            # floating payload > mask/index; indexed load > raw buffer;
            # FP32's V4 also fits FP16/BF16.
            priority = (
                source_priority > 0,
                same_axis,
                width > 1,
                source_priority,
                -width,
            )
            if priority <= best_priority:
                continue
            if (
                not same_axis
                and env.specialize_expr(env.shape_env.replace(last)) != extent
            ):
                continue
            best_dtype, best_priority = val.dtype, priority
    return best_dtype


def _cute_tile_widest_seed_vec(
    env: CompileEnvironment, device_ir: DeviceIR, block_id: int
) -> int:
    """The widest seed vector (``_cute_tile_seed_vec_width_for_dtype``) of
    the tensors loaded along ``block_id``'s tile: the lanes that give the
    narrowest loaded element a full 16-byte packet.  ``_cute_tile_vector_axis``
    names the narrowest of them (fp32's four lanes beside bf16's eight),
    with which a wider element's loads are one packet too; with these lanes
    it takes several, and the narrowest element's packet is whole."""
    tile_extent = _to_sympy(env.block_sizes[block_id].var)
    widest = 1
    for graph_info in device_ir.graphs:
        for node in graph_info.graph.nodes:
            value = node.meta.get("val")
            if (
                node.target is language_load
                and isinstance(value, torch.Tensor)
                and value.ndim >= 1
                and _to_sympy(value.shape[-1]) == tile_extent
            ):
                widest = max(widest, _cute_tile_seed_vec_width_for_dtype(value.dtype))
    return widest


def _cute_tile_vector_axis(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    *,
    require_lane_layout: bool = False,
) -> tuple[int, int, int, int | None] | None:
    """Row/inner axes, vector width and static extent (absent for jagged)."""
    spec = env.config_spec
    if (
        spec.matmul_facts
        or len(spec.block_sizes) != 2
        or spec.reduction_loops
        or (spec.kernel_grid_fact is not None and len(spec.kernel_grid_fact.roots) > 1)
    ):
        return None
    blocks = _cute_tile_row_blocks(env)
    if blocks is None:
        return None
    outer_block_id, block_id = blocks
    if block_id not in spec.cute_vector_widths.valid_block_ids() or (
        require_lane_layout and block_id not in spec.cute_lane_layouts.valid_block_ids()
    ):
        return None
    extent = _cute_static_block_extent(env, block_id)
    if extent is None and not env.is_jagged_tile(block_id):
        return None
    vec = _cute_tile_seed_vec_width_for_dtype(
        _cute_tile_inner_block_dtype(env, device_ir, block_id)
    )
    return (outer_block_id, block_id, vec, extent) if vec > 1 else None


def _only_addresses(node: Node) -> bool:
    """Whether the value of the load ``node`` is used in the subscripts of other loads
    and stores alone, as ``ids[r]`` is in ``table[ids[r], :]``."""
    return bool(node.users) and all(
        user.target in (language_load, language_store)
        and node in cast("list[object]", user.args[1])
        and node not in user.args[2:]
        for user in node.users
    )


def _memory_accesses(
    device_ir: DeviceIR,
    targets: tuple[object, ...] = (language_load, language_store),
    *,
    indices: bool = True,
) -> Iterator[tuple[torch.Tensor, list[object]] | None]:
    """Each load and store of ``device_ir`` (of ``targets``) as ``(tensor, the
    subscripts of its dims)``, ``None`` for one whose tensor or indices are not
    plain.  Without ``indices`` the loads that only give an address are left out
    (``_only_addresses``), and those of what the kernel computes, such as the places of
    its elements in ``row.index[:, None]``."""
    for graph_info in device_ir.graphs:
        for node in graph_info.graph.nodes:
            if node.op != "call_function" or node.target not in targets:
                continue
            if not indices and node.target is language_load and _only_addresses(node):
                continue
            tensor_node = node.args[0] if node.args else None
            if (
                not indices
                and isinstance(tensor_node, torch.fx.Node)
                and tensor_node.op == "call_function"
                and tensor_node.target is not _host_tensor
            ):
                continue
            fake = (
                tensor_node.meta.get("val")
                if isinstance(tensor_node, torch.fx.Node)
                else None
            )
            index_list = node.args[1] if len(node.args) >= 2 else None
            if not isinstance(fake, torch.Tensor) or not isinstance(
                index_list, (list, tuple)
            ):
                yield None
                continue
            yield fake, [idx for idx in index_list if idx is not None]


def _stride_one_accesses(
    device_ir: DeviceIR, *, indices: bool = True
) -> Iterator[tuple[torch.Tensor, int, list[object]] | None]:
    """Each load and store of ``device_ir`` (``_memory_accesses``) as
    ``(tensor, its stride-1 dim, the subscripts of its dims)``, ``None`` for
    one whose tensor or indices are not plain.  An operand with no stride-1
    dim (a broadcast, stride 0 everywhere) sets no lane axis and is
    skipped."""
    for access in _memory_accesses(device_ir, indices=indices):
        if access is None:
            yield None
            continue
        fake, subscripts = access
        stride1 = next(
            (
                dim
                for dim in range(fake.ndim)
                if isinstance(fake.stride(dim), int) and fake.stride(dim) == 1
            ),
            None,
        )
        if stride1 is not None:
            yield fake, stride1, subscripts


def _reduction_blocks_of_extent(
    env: CompileEnvironment, size: int | torch.SymInt
) -> list[int]:
    """The reduction blocks whose one extent is ``size``."""
    return [
        info.block_id
        for info in env.block_sizes
        if info.reduction
        and isinstance(info.size, (int, torch.SymInt))
        and env.known_equal(info.size, size)
    ]


def _slice_reduction_blocks(
    env: CompileEnvironment, fake: torch.Tensor, dim: int, subscript: object
) -> tuple[object, list[int]] | None:
    """``(extent, reduction blocks of that extent)`` of ``subscript``, a
    unit-step slice of ``fake``'s ``dim``; ``None`` for any other subscript and
    for a bound that the kernel computes."""
    if (
        not isinstance(subscript, slice)
        or subscript.step not in (None, 1)
        or isinstance(subscript.start, torch.fx.Node)
        or isinstance(subscript.stop, torch.fx.Node)
    ):
        return None
    size = compute_slice_size(subscript, fake.shape[dim])
    return size, _reduction_blocks_of_extent(env, size)


def _cute_persistent_contiguous_block(
    env: CompileEnvironment, device_ir: DeviceIR
) -> tuple[int, torch.dtype, int] | None:
    """The persistent block every load and store addresses at its tensor's
    stride-1 dim through a unit-step slice, with the widest storage dtype
    and the block's static extent.

    ``None`` when some access addresses that dim with a tile, a gather or a
    strided slice, when the slices resolve to different blocks, or when the
    extent is not static.  What a row has one of does not count: the index in
    ``table[ids[r], :]``, and the scale in ``x[r, :] * scale[r, None]``.
    """
    block_id: int | None = None
    dtype: torch.dtype | None = None
    for access in _stride_one_accesses(device_ir, indices=False):
        if access is None:
            return None
        fake, stride1, subscripts = access
        if not any(isinstance(subscript, slice) for subscript in subscripts):
            continue
        subscript = subscripts[stride1] if stride1 < len(subscripts) else None
        sliced = _slice_reduction_blocks(env, fake, stride1, subscript)
        if sliced is None:
            return None
        _, matches = sliced
        if len(matches) != 1 or (block_id is not None and block_id != matches[0]):
            return None
        block_id = matches[0]
        if dtype is None or fake.dtype.itemsize > dtype.itemsize:
            dtype = fake.dtype
    if block_id is None or dtype is None:
        return None
    numel = env.block_sizes[block_id].numel
    if not isinstance(numel, (int, sympy.Integer)):
        return None
    return block_id, dtype, int(numel)


def _flattens_in_memory_order(spec: ConfigSpec, seed: Config) -> bool:
    """Whether the axes of every tile that ``seed`` flattens go from the largest stride to
    the smallest in all loads and stores.  In ``for j, i, k in hl.tile(...)`` with
    ``x[i, j, k]`` a flat offset is no place in memory, and the code has no packets."""
    flattened = cast("list[bool]", seed.config.get("flatten_loops") or [])
    for group, flat in zip(spec.flatten_loops, flattened, strict=False):
        for fact in spec.memory_op_facts if flat else ():
            stride = dict(
                zip(fact.subscript_block_ids, fact.subscript_strides, strict=True)
            )
            # (An element that repeats along an axis is at every place of it.)
            strides = [stride[b] for b in group.block_ids if stride.get(b)]
            if strides != sorted(strides, reverse=True):
                return False
    return True


# The elements of other slices that a thread may walk with its packets of one.
_WALKED_ELEMENTS = 128


def _block_work(
    env: CompileEnvironment, device_ir: DeviceIR, seed: Config
) -> tuple[int, float]:
    """The threads of a block in ``seed`` for a pointwise kernel that have elements of an
    access to move, and the elements of slices that one of them walks beside its packets:
    the most of any access.

    With packets along a tile it walks every slice, for each of them.  In ``out[i, :] =
    x[i, :] * scale[i, None]`` that is a whole row of ``x`` for a packet of ``scale``.  In
    ``out[:, i] = x[:, i] * 2`` the loop over the rows leaves no packet, and few tiles of
    many columns leave most of the device idle.  With packets along a slice it walks the
    others, such as the heads in ``q[b, :, t, :half]``, and those that an index names, in
    ``x[i, ids[:], :]``.  The slices of different accesses share their threads.  A slice of
    one element that the tensor repeats is none."""
    spec = env.config_spec
    widths = cast("list[int]", seed.config.get("cute_vector_widths") or [])
    counts = cast("list[int]", seed.config.get("num_threads") or [])
    sizes = cast("list[int]", seed.config.get("block_sizes") or [])
    tiles = [block.block_id for block in spec.block_sizes]
    tile_threads = math.prod(
        spec.num_threads.config_get(counts, block_id, 0)
        or spec.block_sizes.config_get(sizes, block_id, 1)
        for block_id in tiles
    )
    in_tile = {_symint_sympy_expr(env.block_sizes[block_id].var) for block_id in tiles}
    tiled = any(
        spec.cute_vector_widths.config_get(widths, block_id, 1) != 1
        for block_id in tiles
    )
    threads, walked = tile_threads, 1.0
    for access in _memory_accesses(device_ir, indices=False):
        if access is None:
            return threads, math.inf
        fake, subscripts = access
        busy, steps = tile_threads, 1
        for dim in range(fake.ndim):
            stride = fake.stride(dim)
            if isinstance(stride, int) and stride == 0:
                continue
            index = subscripts[dim] if dim < len(subscripts) else slice(None)
            if isinstance(index, slice):
                sliced = _slice_reduction_blocks(env, fake, dim, index)
                parts = [(None, [])] if sliced is None else [sliced]
            else:
                value = index.meta.get("val") if isinstance(index, Node) else index
                shape = value.shape if isinstance(value, torch.Tensor) else ()
                parts = [
                    (size, _reduction_blocks_of_extent(env, size))
                    for size in shape
                    if not isinstance(size, torch.SymInt)
                    or _symint_sympy_expr(size) not in in_tile
                ]
            for size, blocks in parts:
                if not blocks or not isinstance(size, (int, torch.SymInt)):
                    return threads, math.inf
                own = max(
                    spec.num_threads.config_get(counts, block_id, 1) or 1
                    for block_id in blocks
                )
                busy *= own
                along_packets = (
                    not tiled
                    and isinstance(index, slice)
                    and isinstance(stride, int)
                    and stride == 1
                )
                if not along_packets:
                    steps *= cdiv(env.size_hint(size), own)
        threads = max(threads, busy)
        walked = max(walked, math.inf if tiled and steps > 1 else steps)
    return threads, walked


class RowSlice(NamedTuple):
    """A slice of a row that a kernel moves (``_row_slices``)."""

    # Its static extent, and the itemsize of its widest access.
    size: int
    itemsize: int
    # What the first element of every row's slice is a multiple of, counted in elements
    # from the start of its tensor, in every load and in every store (0: of any number).
    loads: int = 0
    stores: int = 0


def _reads_a_slice(node: Node) -> bool:
    """Whether ``node`` is computed from a load of a slice."""
    pending, seen = [node], {node}
    while pending:
        node = pending.pop()
        if node.target is language_load and any(
            isinstance(index, slice) for index in cast("list[object]", node.args[1])
        ):
            return True
        pending += {*node.all_input_nodes} - seen
        seen.update(node.all_input_nodes)
    return False


def _row_slices(
    env: CompileEnvironment, device_ir: DeviceIR
) -> dict[int, RowSlice] | None:
    """The slices of a row that a kernel moves along the stride-1 dims of its tensors, by
    block, where they are several blocks: the parts that a concatenation joins or a
    split gives.

    Beside them a row may read single elements (the slot it is written to), if those
    are few bytes.  None for any other kernel: one that takes a second slice of a
    tensor needs threads for it too, and so does one whose indices span a slice."""
    if not computes_each_element(device_ir):
        return None
    slices: dict[int, RowSlice] = {}
    single = moved = 0
    accesses = (
        (target is language_store, access)
        for target in (language_load, language_store)
        for access in _memory_accesses(device_ir, (target,))
    )
    for stored, access in accesses:
        if access is None:
            return None
        fake, subscripts = access
        if len(subscripts) != fake.ndim or any(
            isinstance(index, Node) and _reads_a_slice(index) for index in subscripts
        ):
            return None
        itemsize = fake.dtype.itemsize
        dims = [dim for dim, index in enumerate(subscripts) if isinstance(index, slice)]
        if not dims:
            single += itemsize
            continue
        dim = dims[0]
        stride = fake.stride(dim)
        if len(dims) > 1 or not isinstance(stride, int) or stride > 1:
            return None
        if stride == 0:
            # One element for the whole slice.
            continue
        sliced = _slice_reduction_blocks(env, fake, dim, subscripts[dim])
        if sliced is None or len(sliced[1]) != 1:
            return None
        (block_id,) = sliced[1]
        numel = env.block_sizes[block_id].numel
        if not isinstance(numel, (int, sympy.Integer)):
            return None
        starts = [cast("slice", subscripts[dim]).start or 0]
        starts += [fake.stride(other) for other in range(fake.ndim) if other != dim]
        aligned = math.gcd(*(at if isinstance(at, int) else 1 for at in starts))
        known = slices.get(block_id, RowSlice(int(numel), 0))
        slices[block_id] = RowSlice(
            int(numel),
            max(itemsize, known.itemsize),
            known.loads if stored else math.gcd(known.loads, aligned),
            math.gcd(known.stores, aligned) if stored else known.stores,
        )
        moved += int(numel) * itemsize
    return slices if len(slices) > 1 and single * 16 <= moved else None


def _wide_rows_outweigh_tile(
    env: CompileEnvironment, device_ir: DeviceIR, tile_block: int, width: int
) -> bool:
    """Whether a load or store moves a row wider than ``width`` along its
    tensor's stride-1 dim through a whole-dim slice (a 30522-wide row beside
    its label in a folded cross-entropy backward) while no access that
    ``tile_block`` tiles along its stride-1 dim spans such a row too (a
    transpose's ``out[:, tile]`` stores its wide dim along the tile)."""

    def wide(fake: torch.Tensor, dim: int, subscript: object) -> bool:
        sliced = _slice_reduction_blocks(env, fake, dim, subscript)
        if sliced is None:
            return False
        size, blocks = sliced
        return (
            bool(blocks)
            and isinstance(size, (int, torch.SymInt))
            and env.size_hint(size) > width
        )

    tile_var = _symint_sympy_expr(env.block_sizes[tile_block].var)
    wide_row = False
    for access in _stride_one_accesses(device_ir):
        if access is None:
            continue
        fake, stride1, subscripts = access
        if len(subscripts) != fake.ndim:
            continue
        subscript = subscripts[stride1]
        tile = (
            subscript.meta.get("val")
            if isinstance(subscript, torch.fx.Node)
            else subscript
        )
        if wide(fake, stride1, subscript):
            wide_row = True
        elif (
            isinstance(tile, torch.SymInt)
            and _symint_sympy_expr(tile) == tile_var
            and any(
                wide(fake, dim, other)
                for dim, other in enumerate(subscripts)
                if dim != stride1
            )
        ):
            return False
    return wide_row


class CutePersistentSubwarpRowsHeuristic(AutotunerHeuristic):
    """Seed a row-tiled, one-vector persistent reduction.

    This targets the general shape of a small row tile sharing a short static
    reduction: eight row threads, one 16-byte reduction fragment per thread,
    and register reloads across repeated reduction sweeps.  It is deliberately
    an autotuning seed only; no architecture has promoted it to the default.
    """

    name = "cute_persistent_subwarp_rows"
    backend = "cute"
    priority = 34
    CACHE_SPECIALIZATION_FACTS = frozenset({"input_tensor_metadata"})
    FULL_ROW_BLOCK_SIZE = 128
    RECURRENT_STYLE_REDUCTION_SIZE = 128
    RECURRENT_STYLE_REDUCTION_THREADS = 32
    RECURRENT_STYLE_ROW_THREADS = 1
    RECURRENT_STYLE_VECTOR_WIDTH = 4

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        # The lane-splitting legality proof consumes exact runtime strides.
        # Register this independently of seed generation so explicitly pinned
        # configs and autotuner-disabled compilation remain cache-safe.
        if cls._plan(env, device_ir) is None:
            return frozenset()
        # Exact thread dimensions and the static reduction extent suffice for
        # the late integer interval proof; ``cute_proven_bounds`` stays an
        # opt-in search knob (off by default).
        enable_cute_proven_bounds(env.config_spec)
        return cls.CACHE_SPECIALIZATION_FACTS

    @classmethod
    def _plan(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, int, int] | None:
        spec = env.config_spec
        blocks = cute_lone_row_reduction(
            spec,
            spec.cute_vector_widths,
            spec.cute_lane_layouts,
            spec.cute_reduction_reloads,
        )
        if blocks is None:
            return None
        row_block_id, reduction_block_id = blocks
        try:
            reduction_size = int(env.block_sizes[reduction_block_id].numel)
        except (TypeError, ValueError):
            return None
        vec = _cute_tile_seed_vec_width_for_dtype(
            _cute_reduction_dtype(device_ir, reduction_size)
        )
        if vec <= 1 or not 32 <= reduction_size <= 256:
            return None
        if reduction_size % vec:
            return None
        reduction_threads = reduction_size // vec
        if reduction_threads not in (4, 8, 16, 32):
            return None
        row_spec = cast("Any", spec.block_sizes[0])
        if not row_spec.min_size <= 16 <= row_spec.max_size:
            return None
        return row_block_id, reduction_block_id, reduction_threads

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return cls._plan(env, device_ir) is not None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        plan = cls._plan(env, device_ir)
        if plan is None:
            return None
        row_block_id, reduction_block_id, reduction_threads = plan
        return cls._seed_config(
            env,
            row_block_id,
            reduction_block_id,
            reduction_threads,
            row_block_size=16,
        )

    @classmethod
    def _seed_config(
        cls,
        env: CompileEnvironment,
        row_block_id: int,
        reduction_block_id: int,
        reduction_threads: int,
        *,
        row_block_size: int,
        row_threads: int = 8,
    ) -> Config:
        reduction_size = int(env.block_sizes[reduction_block_id].numel)
        vec = reduction_size // reduction_threads
        seed: dict[str, Any] = {
            "block_sizes": _seq_config_list(
                env.config_spec.block_sizes, {row_block_id: row_block_size}
            ),
            "num_threads": _seq_config_list(
                env.config_spec.num_threads,
                {row_block_id: row_threads, reduction_block_id: reduction_threads},
            ),
            "cute_vector_widths": _seq_config_list(
                env.config_spec.cute_vector_widths, {reduction_block_id: vec}
            ),
            "cute_lane_layouts": _seq_config_list(
                env.config_spec.cute_lane_layouts, {reduction_block_id: "blocked"}
            ),
            "cute_reduction_reloads": _seq_config_list(
                env.config_spec.cute_reduction_reloads,
                {reduction_block_id: "register"},
            ),
            "num_warps": max(1, row_threads * reduction_threads // 32),
            "num_stages": 1,
            "pid_type": "flat",
        }
        return Config(**seed)

    @classmethod
    def _recurrent_style_seed_config(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        row_block_id: int,
        reduction_block_id: int,
    ) -> Config | None:
        reduction_size = int(env.block_sizes[reduction_block_id].numel)
        if reduction_size != cls.RECURRENT_STYLE_REDUCTION_SIZE:
            return None
        dtype_vec = _cute_tile_seed_vec_width_for_dtype(
            _cute_reduction_dtype(device_ir, reduction_size)
        )
        if dtype_vec < cls.RECURRENT_STYLE_VECTOR_WIDTH:
            return None
        if reduction_size % cls.RECURRENT_STYLE_VECTOR_WIDTH:
            return None
        reduction_threads = reduction_size // cls.RECURRENT_STYLE_VECTOR_WIDTH
        if reduction_threads != cls.RECURRENT_STYLE_REDUCTION_THREADS:
            return None
        return cls._seed_config(
            env,
            row_block_id,
            reduction_block_id,
            reduction_threads,
            row_block_size=16,
            row_threads=cls.RECURRENT_STYLE_ROW_THREADS,
        )

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config] | None:
        """Add recurrent-style, row-one, one-warp, and full-row schedules.

        The recurrent-style sibling maps one row thread and 32 reduction
        threads into a single-warp CTA with V=4 for K=128 updates.  The row-one
        sibling maps all 16 rows onto independent 16-thread groups in an
        eight-warp CTA.  This exposes enough resident warps to hide the
        state-load latency of short recurrent updates.  A 128-row tile instead
        maps eight groups across a short row loop, which amortizes invariant
        setup, while a 32-row one-warp sibling targets latency-sensitive
        workloads.  Reductions of at most 64 elements also get full 512-thread
        CTAs at the planned group size and, on SM100+, at half of it (one
        32-byte packet per thread), plus, where the fixed L2 store policy is
        valid, 64- and 128-row CTAs that request read-only input packets
        (``nc_l2_first``) and L2-retained output packets (``l2_evict_last``).
        The existing 16-row seed stays rank zero and therefore preserves the
        no-autotune/default behavior.
        """
        plan = cls._plan(env, device_ir)
        if plan is None:
            return None
        row_block_id, reduction_block_id, reduction_threads = plan
        primary = cls._seed_config(
            env,
            row_block_id,
            reduction_block_id,
            reduction_threads,
            row_block_size=16,
        )
        row_spec = cast("Any", env.config_spec.block_sizes[0])
        seeds = [primary]
        recurrent_style = cls._recurrent_style_seed_config(
            env,
            device_ir,
            row_block_id,
            reduction_block_id,
        )
        if recurrent_style is not None:
            seeds.append(recurrent_style)
        if reduction_threads == 16:
            seeds.append(
                cls._seed_config(
                    env,
                    row_block_id,
                    reduction_block_id,
                    reduction_threads,
                    row_block_size=16,
                    row_threads=16,
                )
            )
        one_warp_row_threads = max(1, 32 // reduction_threads)
        if row_spec.max_size >= 32:
            seeds.append(
                cls._seed_config(
                    env,
                    row_block_id,
                    reduction_block_id,
                    reduction_threads,
                    row_block_size=32,
                    row_threads=one_warp_row_threads,
                )
            )
        if row_spec.max_size >= cls.FULL_ROW_BLOCK_SIZE:
            seeds.append(
                cls._seed_config(
                    env,
                    row_block_id,
                    reduction_block_id,
                    reduction_threads,
                    row_block_size=cls.FULL_ROW_BLOCK_SIZE,
                )
            )
        if int(env.block_sizes[reduction_block_id].numel) <= 64:
            # Short independent reductions can fit several groups in a warp.
            # Cover full CTAs as well as the latency-oriented small row tiles.
            # Halving the group threads doubles each fragment to one 32-byte
            # packet, which only SM100+ loads and stores as one vector.
            capability = env.config_spec.target_device_capability
            wide_packets = capability is not None and capability >= (10, 0)
            if env.config_spec.cute_l2_evict_last_store_policy_supported:
                # Small CTAs can hide launch/tail latency.  Request read-only
                # input packets and L2-retained output packets; the memory
                # proofs keep ordinary accesses wherever they do not apply.
                for row_block_size in (64, 128):
                    if row_block_size > row_spec.max_size:
                        continue
                    cache_seed = cls._seed_config(
                        env,
                        row_block_id,
                        reduction_block_id,
                        reduction_threads // 2,
                        row_block_size=row_block_size,
                        row_threads=row_block_size,
                    )
                    cache_seed.config["load_eviction_policies"] = "nc_l2_first"
                    cache_seed.config["cute_store_policy"] = "l2_evict_last"
                    seeds.append(cache_seed)
            group_sizes = (
                (reduction_threads, reduction_threads // 2)
                if wide_packets
                else (reduction_threads,)
            )
            for group_threads in group_sizes:
                row_threads = min(row_spec.max_size, 512 // group_threads)
                seeds.append(
                    cls._seed_config(
                        env,
                        row_block_id,
                        reduction_block_id,
                        group_threads,
                        row_block_size=row_threads,
                        row_threads=row_threads,
                    )
                )
        return seeds


class CuteAsyncPersistentSubwarpRowsHeuristic(AutotunerHeuristic):
    """Compose the full-row reduction and async state-load schedules.

    The component heuristics deliberately remain useful independently.  This
    seed joins their measured settings only when the kernel has one 3-D root
    whose innermost axis is the row tile.  No tensor names or model shapes are
    part of the match.

    ``xyz`` is included only when exact, metadata-specialized root extents prove
    that every axis fits the CUDA y/z limit even at a one-element block.  That
    stronger proof keeps every nearby block-size/loop-order candidate safe; the
    global conservative ``allowed_pid_types`` restriction remains untouched.
    """

    name = "cute_async_persistent_subwarp_rows"
    backend = "cute"
    priority = 35
    CACHE_SPECIALIZATION_FACTS = frozenset({"input_tensor_metadata"})

    @classmethod
    def _plan(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, int, int, int] | None:
        if not CuteAsyncStateLoadHeuristic.is_eligible(env, device_ir):
            return None
        persistent_plan = CutePersistentSubwarpRowsHeuristic._plan(env, device_ir)
        if persistent_plan is None:
            return None
        row_block_id, reduction_block_id, reduction_threads = persistent_plan
        row_spec = cast("Any", env.config_spec.block_sizes[0])
        full_row_size = CutePersistentSubwarpRowsHeuristic.FULL_ROW_BLOCK_SIZE
        row_size = env.block_sizes[row_block_id].size
        if (
            row_spec.max_size < full_row_size
            or not isinstance(row_size, (int, torch.SymInt))
            or not isinstance(
                row_extent := env.try_concretize_symint(row_size),
                int,
            )
            or not 0 <= row_extent <= full_row_size
        ):
            return None

        grid_fact = env.config_spec.kernel_grid_fact
        if grid_fact is None or len(grid_fact.roots) != 1:
            return None
        (root,) = grid_fact.roots
        if len(root.block_ids) != 3 or root.block_ids[-1] != row_block_id:
            return None
        matching_loop_orders = [
            spec
            for spec in env.config_spec.loop_orders
            if tuple(spec.block_ids) == root.block_ids
        ]
        if len(matching_loop_orders) != 1:
            return None
        return (
            row_block_id,
            reduction_block_id,
            reduction_threads,
            matching_loop_orders[0].block_id,
        )

    @staticmethod
    def _metadata_specialized_xyz_is_safe(env: CompileEnvironment) -> bool:
        """Prove every searchable 3-D launch stays within y/z limits.

        Each program count is at most its full axis extent because every legal
        block size is positive.  Requiring all three exact extents below the
        y/z limit therefore remains valid if the tuner changes either the block
        size or loop order around this seed.  ``try_concretize_symint`` accepts
        backed input-shape symbols; ``CACHE_SPECIALIZATION_FACTS`` makes those
        exact runtime shapes part of the bound-kernel cache key.
        """

        spec = env.config_spec
        grid_fact = spec.kernel_grid_fact
        if (
            grid_fact is None
            or len(grid_fact.roots) != 1
            or "flat" not in spec.allowed_pid_types
            or "input_tensor_metadata" not in env.compiler_fact_specialization_facts
        ):
            return False
        (root,) = grid_fact.roots
        if len(root.block_ids) != 3:
            return False
        if "xyz" not in spec.allowed_pid_types:
            reason = spec.disallowed_pid_type_reasons.get("xyz", "")
            if not reason.startswith("grid does not fit the y/z launch grid"):
                return False

        limit = get_max_y_grid()
        for block_id in root.block_ids:
            if not 0 <= block_id < len(env.block_sizes):
                return False
            block = env.block_sizes[block_id]
            if block.reduction or not isinstance(block.size, (int, torch.SymInt)):
                return False
            extent = env.try_concretize_symint(block.size)
            if not isinstance(extent, int) or not 0 <= extent < limit:
                return False
        return True

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        # Async registration runs earlier in the CuTe registry.  Keep the exact
        # input metadata in the cache key for both the async matcher and the
        # optional backed-SymInt xyz proof.
        return (
            cls.CACHE_SPECIALIZATION_FACTS if cls._plan(env, device_ir) else frozenset()
        )

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return cls._plan(env, device_ir) is not None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        plan = cls._plan(env, device_ir)
        if plan is None:
            return None
        (
            row_block_id,
            reduction_block_id,
            reduction_threads,
            loop_order_block_id,
        ) = plan
        values = dict(
            CutePersistentSubwarpRowsHeuristic._seed_config(
                env,
                row_block_id,
                reduction_block_id,
                reduction_threads,
                row_block_size=CutePersistentSubwarpRowsHeuristic.FULL_ROW_BLOCK_SIZE,
            ).config
        )
        values.update(
            {
                "loop_orders": _seq_config_list(
                    env.config_spec.loop_orders,
                    {loop_order_block_id: [1, 0, 2]},
                ),
            }
        )
        values.update(CuteAsyncStateLoadHeuristic._seed_overrides())
        from ...cutedsl_compat import fixed_l2_evict_last_store_policy_supported

        values.update(
            {
                "cute_async_store_policy": (
                    "l2_evict_last"
                    if fixed_l2_evict_last_store_policy_supported(
                        env.config_spec.target_device_capability,
                        torch.version.cuda,
                    )
                    else "default"
                ),
                "cute_bf16x2_recurrence": True,
            }
        )
        if cls._metadata_specialized_xyz_is_safe(env):
            values["pid_type"] = "xyz"
        return Config.from_dict(values)


class CutePersistentLaneUnrollHeuristic(AutotunerHeuristic):
    """Seed a masked persistent row whose lanes issue their loads first.

    A persistent row whose length is not a power of two pads to the next one
    and is masked, which keeps it off the vector-row and register-tile paths:
    one warp walks it in rolled scalar lanes, each lane loading right before
    its arithmetic, so a latency-bound row keeps one load in flight per
    thread (better-benchmark's dual_dropout_residual_layernorm: two Philox
    draws and a LayerNorm over 768 columns).
    ``cute_lane_unroll`` issues the loads of that many lanes before any of
    them computes.  The seed runs eight rows of one warp each, with register
    reloads and eight lanes per load phase.  The knob's search choices open
    on the kernel's structure (``cute_lone_row_reduction``), whatever its
    extents, not on this seed.  It only seeds: a knob-on config may contract
    a multiply-add the knob-off code keeps separate (see
    ``cute_lane_unroll`` in ``Config``).
    """

    name = "cute_persistent_lane_unroll"
    backend = "cute"
    priority = 95
    ROW_BLOCK_SIZE = 8
    LANE_UNROLL = 8

    @classmethod
    def _plan(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, int] | None:
        if not env.config_spec.supports_config_key("cute_lane_unroll"):
            return None
        row = _masked_persistent_row(env, cls.ROW_BLOCK_SIZE)
        # The seed's one warp walks the row's live lanes; an odd count takes
        # no unroll factor, so the knob would walk them rounded up to its
        # multiple (``masked_row_lanes``), which the seed does not offer:
        # whether those beat the rolled live lanes is the search's to find.
        if row is None or not walks_live_lanes(
            row[2], WARP_THREADS, proven_bounds=False, unroll=cls.LANE_UNROLL
        ):
            return None
        return row[:2]

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return cls.get_seed_config(env, device_ir) is not None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        plan = cls._plan(env, device_ir)
        if plan is None:
            return None
        row_block_id, reduction_block_id = plan
        spec = env.config_spec
        seed: dict[str, Any] = {
            "block_sizes": _seq_config_list(
                spec.block_sizes, {row_block_id: cls.ROW_BLOCK_SIZE}
            ),
            "num_threads": _seq_config_list(
                spec.num_threads,
                {row_block_id: cls.ROW_BLOCK_SIZE, reduction_block_id: 32},
            ),
            "cute_reduction_reloads": _seq_config_list(
                spec.cute_reduction_reloads, {reduction_block_id: "register"}
            ),
            "cute_lane_unroll": cls.LANE_UNROLL,
        }
        config = Config(**seed)
        # Where normalization resets the knob, no lane loop of this layout
        # takes it (``_cute_config_forms_lane_loop``), and the seed would be
        # a plain layout.
        if spec.normalized_config(config).config.get("cute_lane_unroll", 1) == 1:
            return None
        return config


def _masked_persistent_row(
    env: CompileEnvironment, row_block_size: int, *, rollable: bool = False
) -> tuple[int, int, int] | None:
    """The row and reduction block ids and the row's length, for a kernel
    whose one reduction runs persistent (no ``reduction_loops`` slot may roll
    it, ``cute_lone_row_reduction``) over a static, masked row longer than a
    warp, beside one tile axis whose block may be ``row_block_size``.  With
    ``rollable``, also a row whose one ``reduction_loops`` slot may roll it,
    which a seed then leaves persistent (``reduction_loops`` None)."""
    spec = env.config_spec
    blocks = cute_lone_row_reduction(spec, spec.cute_reduction_reloads)
    rolled = False
    if blocks is None and rollable:
        blocks = cute_lone_row_reduction(
            spec,
            spec.cute_reduction_reloads,
            spec.cute_vector_widths,
            rollable=True,
        )
        rolled = True
    if blocks is None:
        return None
    row_block_id, reduction_block_id = blocks
    numel = env.specialize_expr(env.block_sizes[reduction_block_id].numel)
    if not isinstance(numel, (int, sympy.Integer)):
        return None
    size = int(numel)
    if size <= 32 or size & (size - 1) == 0:
        return None
    row_spec = cast("Any", spec.block_sizes[0])
    if not row_spec.min_size <= row_block_size <= row_spec.max_size:
        return None
    # A row matched as rollable may take fewer rows per CTA than the
    # search's floor (25216 rows of 192 exceed the grid budget at one row
    # per CTA); a persistent row keeps its seeds below it, as before.
    if rolled and row_block_size < row_spec.autotuner_min:
        return None
    return row_block_id, reduction_block_id, size


class CutePersistentUnpaddedRowsHeuristic(AutotunerHeuristic):
    """Seed a masked persistent row unpadded across several warps.

    The row ``CutePersistentLaneUnrollHeuristic`` seeds walks its live lanes
    on one warp.  ``cute_unpadded_rows`` instead runs it unpadded when
    a whole number of warps, one vector per thread, covers it exactly: the
    multi-warp vector row, whose packets load before the arithmetic and whose
    sums combine across warps through shared memory, like Inductor's four
    warps per 768-wide row.  The primary seed takes the widest vector the
    row's narrowest loaded element allows (8 for bf16: 96 threads for 768
    columns) that leaves whole warps, the alternate the next narrower one
    (4: 192 threads); both run one row per CTA with register reloads.  A row
    one ``reduction_loops`` slot may roll is seeded too, persistent
    (``reduction_loops`` None), where normalization keeps it so (a row within
    ``reduction_loop_limits``: 1024 elements, 32 for an arg reduction): a
    LayerNorm over 768 columns with two dropout masks (better-benchmark's
    mean_var_236af) as one row of 96 threads (three warps) per CTA takes
    10.9 us against 12.2 us for the one-trip loop over the row the search
    settled on, which the search's power-of-two thread counts never reach.
    No row an ``hl.reduce`` reduces is seeded, which keeps its padding
    (``cute_user_reduce_block_ids``).  The knob's search choices open on the
    kernel's structure, not on these seeds.  They only seed: the unpadded row
    sums in another order and contracts its multiply-adds differently (see
    ``cute_unpadded_rows`` in ``Config``).
    """

    name = "cute_persistent_unpadded_rows"
    backend = "cute"
    priority = 96
    ROW_BLOCK_SIZE = 1
    # The primary layout and one alternate.
    LAYOUTS = 2

    @classmethod
    def _plan(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, int, list[tuple[int, int]]] | None:
        """The row and reduction block ids and the exact ``(threads, vec)``
        layouts, widest vector first."""
        spec = env.config_spec
        if not spec.supports_config_key("cute_unpadded_rows"):
            return None
        row = _masked_persistent_row(env, cls.ROW_BLOCK_SIZE, rollable=True)
        if row is None:
            return None
        row_block_id, reduction_block_id, size = row
        if (
            reduction_block_id not in spec.cute_vector_widths.valid_block_ids()
            or reduction_block_id in spec.cute_user_reduce_block_ids
        ):
            return None
        vec = _cute_tile_seed_vec_width_for_dtype(
            _cute_reduction_dtype(device_ir, size)
        )
        layouts: list[tuple[int, int]] = []
        while vec > 1 and len(layouts) < cls.LAYOUTS:
            threads = size // vec
            if (
                unpadded_row_layout(threads, vec, size)
                and threads * cls.ROW_BLOCK_SIZE <= MAX_THREADS_PER_BLOCK
            ):
                layouts.append((threads, vec))
            vec //= 2
        if not layouts:
            return None
        return row_block_id, reduction_block_id, layouts

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return cls._plan(env, device_ir) is not None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config] | None:
        plan = cls._plan(env, device_ir)
        if plan is None:
            return None
        row_block_id, reduction_block_id, layouts = plan
        spec = env.config_spec
        seeds: list[Config] = []
        for threads, vec in layouts:
            seed: dict[str, Any] = {
                "block_sizes": _seq_config_list(
                    spec.block_sizes, {row_block_id: cls.ROW_BLOCK_SIZE}
                ),
                "num_threads": _seq_config_list(
                    spec.num_threads,
                    {row_block_id: cls.ROW_BLOCK_SIZE, reduction_block_id: threads},
                ),
                "cute_vector_widths": _seq_config_list(
                    spec.cute_vector_widths, {reduction_block_id: vec}
                ),
                "cute_reduction_reloads": _seq_config_list(
                    spec.cute_reduction_reloads, {reduction_block_id: "register"}
                ),
                "cute_unpadded_rows": True,
            }
            if spec.reduction_loops:
                seed["reduction_loops"] = [None]
            config = Config(**seed)
            # Normalization rolls a persistent slot past its limit
            # (reduction_loop_limits: 1024 elements on CuTe, 32 for an arg
            # reduction), and turns the knob off for the loop it makes: the
            # seed would be a padded loop the search reaches anyway.
            normalized = spec.normalized_config(config).config
            if normalized.get("cute_unpadded_rows") is not True:
                continue
            seeds.append(config)
        # Possibly none (a row past the limit): an empty list seeds nothing,
        # where None would send the framework to get_seed_config(), which
        # plans the seeds again.
        return seeds


def _row_lanes_hold_tile(spec: ConfigSpec, tile_threads: int) -> bool:
    """Whether a persistent row under a device loop (``cute_lane_carry_row``)
    would walk synthetic lanes beside ``tile_threads`` threads on the loop's
    tile: a thread per element of its padded extent does not fit the CTA
    with them.  The row's lane loop then sits around the device loop and the
    tile's own lane loop, where the owner validation refuses the row's
    reductions ("reduction marker is nested in a different lane owner"), so
    a seed that puts a vector of the tile on several threads never compiles
    there."""
    blocks = cute_lane_carry_row(spec)
    if blocks is None:
        return False
    padded = next_power_of_2(spec.cute_static_reduction_extents[blocks[1]])
    budget = cast("int", spec.max_reduction_threads)
    return fit_reduction_threads(min(padded, budget), tile_threads) < padded


def _row_refuses_tile_threads(
    env: CompileEnvironment, device_ir: DeviceIR, seed: Config
) -> bool:
    """Whether the backend refuses ``seed`` for the threads that it puts on a
    device loop's tile, because the loop also reduces a persistent row
    (``cute_lane_carry_row``).

    It does where the loop reduces its own tile as well, however short the
    row, as in a mix-order reduction::

        for tile_x in hl.tile(128):
            tmp0 = in0[tile_y, tile_x, :]
            out0[tile_y, tile_x] = torch.sum(tmp0, -1)
            part0 = part0 + torch.sum(tmp0, 1)

    Four rows on each of 32 threads, and a thread per element of a row of
    eight, would run::

        for vec_lane in cutlass.range_constexpr(4):
            v = ...  # the row at the thread's base + vec_lane
            row_sum = cute.arch.warp_reduction_sum(v, threads_in_group=8)
            part0 = part0 + _cute_grouped_reduce_shared_two_stage(v, ...)

    The sum of each row keeps the one over the rows inside the lane loop,
    where it adds one row of each thread: a partial of the program's sum,
    which the lowering refuses ("reduction over a vector lane loop's own
    block left in the loop").  A threaded ``cute_reduction_sequence`` needs
    the tile's threads side by side, and the row's stand between them
    ("sequence reduction needs consecutive CTA-local groups").

    A loop that only stores the sum of a row takes the tile's threads where
    the row keeps a thread per element beside them
    (``_row_lanes_hold_tile``), and so does any loop whose threads take the
    rows one at a time and no threaded sequence.

    The normalized config decides, as that is the one that runs: a tile can
    have more rows than ``seed`` asks for, and a test of its size such as
    ``if tile_x.block_size == 1:`` leaves one side out of the code, with the
    reductions there.  ``autotune_config_overrides``, which a search lays over
    a seed, do not count."""
    spec = env.config_spec
    blocks = cute_lane_carry_row(spec)
    if blocks is None:
        return False
    tiles, row = blocks
    try:
        normalized = spec.normalized_config(seed)
    except InvalidConfig:
        # No answer: a search repairs such a seed or skips it.
        return False
    host_function = device_ir.host_function
    assert host_function is not None
    with host_function:
        try:
            live = constexpr_live_graph_ids(device_ir, device_ir.graphs, normalized)
        except (ArithmeticError, ValueError):
            # A test can be undefined at this tile size alone.
            return True
    reduced = innermost_loop_reduction_blocks(device_ir, device_ir.graphs, live)
    if row not in reduced:
        return False
    config = normalized.config
    threads = _tile_axis_threads(spec, config, spec.reduction_block_ids)
    if (
        tiles[-1] in reduced
        and tiles[-1] in threads
        and (
            _cute_tile_vector_lanes(spec, config, tiles[-1]) > 1
            or config.get("cute_reduction_sequence") in THREADED_SEQUENCES
        )
    ):
        return True
    return _row_lanes_hold_tile(spec, _thread_count(threads))


class CuteTileVecHeuristic(AutotunerHeuristic):
    """Seed config for canonical tile kernels (softmax_two_pass etc.)
    that drive their own explicit tile loop over the reduction axis.

    Seeds the "wide reduction + per-thread vec" config: block_size=
    [1, R] on the M and reduction axes (1 row per grid block), num_threads
    sized so each thread owns one V-wide vector per trip (lane_extent = V),
    cute_vector_widths=[1, V].  This lets the strategy hoist a single
    LDG.64 / LDG.128 per outer-tile iter, lifting the kernel from scalar
    LDG bandwidth.  Beside it, when the tile admits it and
    ``cute_lane_layouts`` covers the tile, comes Helion-Triton's block:
    2048 elements over 64 threads, so several vectors per thread, strided by
    the thread count (``cute_lane_layouts`` ``strided``) so that a warp's
    load reads adjacent vectors.  Blocked lanes would put a thread's own
    vectors side by side and neighbouring threads a whole thread's span
    apart (64 bytes for four 16-byte vectors), four times the L1 wavefronts
    per load.

    The heuristic fires when:
    * The kernel has exactly 2 tile blocks (one outer row tile + one
      inner reduction tile), no matmul facts, no rolled reductions.
    * The inner tile has a stride-1 fp16/bf16/fp32 source tensor.
    """

    name = "cute_tile_vec"
    backend = "cute"
    priority = 40
    # Helion-Triton's tile for these rows: two warps walk a 2048-element
    # block, 32 elements per thread, which leaves the block's reductions a
    # quarter as often as one vector per thread does.  Its lanes load each
    # element once, since a later pass reuses the earlier one's loads
    # (``cute/stash_lane_loads.py``).
    WIDE_BLOCK = 2048
    WIDE_THREADS = 64

    @classmethod
    def _is_light_nested_indirect_reduction(
        cls, env: CompileEnvironment, device_ir: DeviceIR, inner_block_id: int
    ) -> bool:
        """Whether ``inner_block_id`` is a static-shape nested tile loop with
        at most two graph placeholders in a kernel that has an indirect flat
        load.

        Heavy multi-accumulator loops (e.g. 5-state Welford ``var_mean``)
        keep their default bounds behavior because forcing
        ``cute_proven_bounds`` there regressed Welford kernel time on GB300.
        """
        from ....device_ir import ForLoopGraphInfo

        if not env.settings.static_shapes:
            return False
        if not CuteSiblingRowHeuristic._has_indirect_row_load(env.config_spec):
            return False
        loops = [
            g
            for g in device_ir.graphs
            if isinstance(g, ForLoopGraphInfo) and g.block_ids == [inner_block_id]
        ]
        return bool(loops) and all(
            len(g.graph.find_nodes(op="placeholder")) <= 2 for g in loops
        )

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        # Light indirect flat-indexed nested tile reductions (e.g. NCHW
        # channels-last sums indexing through // and % inside an explicit inner
        # tile loop) benefit from eliminating signed Python div/mod helpers via
        # cute_proven_bounds; dynamic-shape bindings, pointwise 2D grids, and
        # >2-placeholder loops stay unchanged.
        spec = env.config_spec
        axis = _cute_tile_vector_axis(env, device_ir)
        if axis is not None and cls._is_light_nested_indirect_reduction(
            env, device_ir, axis[1]
        ):
            enable_cute_proven_bounds(spec)
            return frozenset({"input_tensor_metadata"})
        return frozenset()

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return _cute_tile_vector_axis(env, device_ir) is not None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        # The lane-carry family imports this module.
        from .cute_lane_carry_rows import CuteLaneCarryRowHeuristic

        axis = _cute_tile_vector_axis(env, device_ir)
        if axis is None or CuteLaneCarryRowHeuristic.is_eligible(env, device_ir):
            # The inner tile is a device loop of rows that carries values
            # beside a row's reduction: the lane-carry family seeds that
            # nest, several rows per thread included, in the form its
            # lowering proves.  A vector of the rows on one thread is
            # proven for some row bodies only ("vector lane reduction has
            # no complete scalar ownership proof" for the others), and
            # on several threads for none (``_row_refuses_tile_threads``).
            return []
        outer_block_id, inner_block_id, vec, _extent = axis
        spec = env.config_spec
        # Pick a reasonable inner block_size: prefer 1024 (matches
        # SM100 warp + L2 hit cadence) when reachable, else cap at the
        # inner tile's fragment.high.  ``num_threads`` is sized so the
        # lane_extent equals V (one vec load per thread per outer iter).
        bn_high = spec.block_sizes.block_id_lookup(inner_block_id)._fragment(spec).high
        block_n = 1024 if bn_high >= 1024 else max(bn_high, vec)
        shapes = [(block_n, max(1, block_n // vec))]
        if (
            bn_high >= cls.WIDE_BLOCK
            # Its lanes need the strided layout (see the class docstring).
            and inner_block_id in spec.cute_lane_layouts.valid_block_ids()
        ):
            shapes.append((cls.WIDE_BLOCK, cls.WIDE_THREADS))
        seed_proven_bounds = spec.supports_config_key(
            "cute_proven_bounds"
        ) and cls._is_light_nested_indirect_reduction(env, device_ir, inner_block_id)
        seeds: list[Config] = []
        for block, threads in shapes:
            seed: dict[str, Any] = {
                "block_sizes": _seq_config_list(
                    spec.block_sizes, {outer_block_id: 1, inner_block_id: block}
                ),
                "num_threads": _seq_config_list(
                    spec.num_threads, {inner_block_id: threads}
                ),
                "cute_vector_widths": _seq_config_list(
                    spec.cute_vector_widths, {inner_block_id: vec}
                ),
            }
            if block > threads * vec:
                # Several V-wide chunks per thread: strided lanes give a
                # warp's threads adjacent chunks.
                seed["cute_lane_layouts"] = _seq_config_list(
                    spec.cute_lane_layouts, {inner_block_id: "strided"}
                )
            if seed_proven_bounds:
                seed["cute_proven_bounds"] = True
            config = Config(**seed)
            if not _row_refuses_tile_threads(env, device_ir, config):
                seeds.append(config)
        return seeds


class CuteScanTileHeuristic(AutotunerHeuristic):
    """Seed for a 2-D grid tile scanned along one axis.

    ``hl.associative_scan(fn, x[tile_rows, tile_cols], dim=0)`` (a segmented
    reduction, a per-column prefix over a row tile) puts the scan on the
    dependence-carrying axis and leaves the other axis embarrassingly
    parallel.  The autotuner's natural winners split the scan axis over
    threads, paying a shuffle scan per row and one scalar load per element.
    Seed the layout that needs neither: one thread per V-wide strip of the
    contiguous axis owning the whole scan axis (a carried in-register prefix,
    no cross-thread traffic), 16-byte vector loads and, for atomic outputs,
    16-byte vector atomics along the strip, and the scan lane loop unrolled
    loads-first (``cute_lane_unroll``) so every row's loads are in flight
    before the first row computes.  The unroll depth becomes a searchable
    knob once seeded.  Seeds only layouts the vector protocol realises: the
    strip is the innermost grid block and its extent is a multiple of the
    vector width.
    """

    name = "cute_scan_tile"
    backend = "cute"
    priority = 39
    SCAN_ROWS = 16
    ALTERNATE_SCAN_ROWS = 32
    # Column strips per CTA (one warp of 16-byte strips).
    STRIP_THREADS = 32
    # Shrink the row tile of a small problem until the grid holds at least
    # this many CTAs per SM (a 2000-row input at 16 rows is 125 CTAs).
    MIN_CTAS_PER_SM = 2

    @classmethod
    def _match(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, int, torch.dtype] | None:
        """``(scan_block_id, strip_block_id, dtype)`` when the kernel is a
        single 2-D grid tile whose body scans a ``[scan, strip]``-shaped tile
        along ``scan`` and loads such a tile from a 16/32-bit tensor
        contiguous along ``strip``."""
        spec = env.config_spec
        if spec.matmul_facts or spec.reduction_loops:
            return None
        if len(spec.block_sizes) != 2 or any(
            len(item.block_ids) != 1 for item in spec.block_sizes
        ):
            return None
        if spec.kernel_grid_fact is not None and len(spec.kernel_grid_fact.roots) > 1:
            return None
        block_ids = [item.block_ids[0] for item in spec.block_sizes]
        if set(block_ids) != set(spec.grid_block_ids):
            return None
        for sequence in (
            spec.num_threads,
            spec.cute_vector_widths,
            spec.cute_lane_layouts,
        ):
            if not set(block_ids).issubset(sequence.valid_block_ids()):
                return None
        symbols = {
            block_id: _symint_sympy_expr(env.block_sizes[block_id].var)
            for block_id in block_ids
        }

        def block_of(size: object) -> int | None:
            if not isinstance(size, torch.SymInt):
                return None
            expr = _symint_sympy_expr(size)
            return next((b for b in block_ids if symbols[b] == expr), None)

        for graph_info in device_ir.graphs:
            for node in graph_info.graph.nodes:
                if node.op != "call_function" or node.target is not _associative_scan:
                    continue
                inputs = node.args[1]
                dim = node.args[2]
                first = (
                    inputs[0]
                    if isinstance(inputs, (tuple, list)) and inputs
                    else inputs
                )
                value = (
                    first.meta.get("val") if isinstance(first, torch.fx.Node) else None
                )
                if (
                    not isinstance(value, torch.Tensor)
                    or value.ndim != 2
                    or not isinstance(dim, int)
                    or dim not in (-2, -1, 0, 1)
                ):
                    continue
                dim %= 2
                scan_block = block_of(value.shape[dim])
                strip_block = block_of(value.shape[1 - dim])
                if (
                    scan_block is None
                    or strip_block is None
                    or scan_block == strip_block
                ):
                    continue
                dtype = cls._strip_load_dtype(
                    device_ir, scan_block, strip_block, symbols
                )
                if dtype is not None:
                    return scan_block, strip_block, dtype
        return None

    @classmethod
    def _strip_load_dtype(
        cls,
        device_ir: DeviceIR,
        scan_block: int,
        strip_block: int,
        symbols: dict[int, sympy.Expr],
    ) -> torch.dtype | None:
        """dtype of a ``[scan, strip]`` (or transposed) tile load whose source
        tensor is contiguous along the strip axis."""
        for graph_info in device_ir.graphs:
            for node in graph_info.graph.nodes:
                if node.op != "call_function" or node.target is not language_load:
                    continue
                loaded = node.meta.get("val")
                tensor_node = node.args[0] if node.args else None
                tensor = (
                    tensor_node.meta.get("val")
                    if isinstance(tensor_node, torch.fx.Node)
                    else None
                )
                if (
                    not isinstance(loaded, torch.Tensor)
                    or loaded.ndim != 2
                    or loaded.dtype
                    not in (torch.float16, torch.bfloat16, torch.float32)
                    or not isinstance(tensor, torch.Tensor)
                    or tensor.ndim != 2
                ):
                    continue
                shape = [
                    _symint_sympy_expr(size) if isinstance(size, torch.SymInt) else None
                    for size in loaded.shape
                ]
                for strip_dim in (0, 1):
                    if (
                        shape[strip_dim] == symbols[strip_block]
                        and shape[1 - strip_dim] == symbols[scan_block]
                        and tensor.stride(strip_dim) == 1
                    ):
                        return loaded.dtype
        return None

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return cls.get_seed_config(env, device_ir) is not None

    @classmethod
    def _seed(
        cls, env: CompileEnvironment, device_ir: DeviceIR, rows: int
    ) -> Config | None:
        match = cls._match(env, device_ir)
        if match is None:
            return None
        scan_block, strip_block, dtype = match
        spec = env.config_spec
        vec = _cute_tile_seed_vec_width_for_dtype(dtype)
        if vec <= 1:
            return None
        strip_spec = spec.block_sizes.block_id_lookup(strip_block)
        scan_spec = spec.block_sizes.block_id_lookup(scan_block)
        # The tile vector protocol (16-byte packets, the vector atomic flush)
        # runs on the innermost grid block and needs the strip extent to be a
        # multiple of the vector width; a strip elsewhere (a column-major
        # input) or of another width (98 columns) would seed scalar code.
        if strip_block != device_ir.grid_block_ids[0][-1] or strip_spec.size_hint % vec:
            return None
        strip = min(strip_spec.max_size, cls.STRIP_THREADS * vec)
        rows = min(rows, scan_spec.max_size)
        if strip % vec or strip < vec or rows < 2:
            return None
        ctas_wanted = cls.MIN_CTAS_PER_SM * max(spec.num_sm, 1)
        strips = -(-max(strip_spec.size_hint, 1) // strip)
        while (
            rows > 2 and -(-max(scan_spec.size_hint, 1) // rows) * strips < ctas_wanted
        ):
            rows //= 2
        unroll = max(
            choice
            for choice in _CUTE_LANE_UNROLL_CHOICES
            if choice <= rows and rows % choice == 0
        )
        sizes = {scan_block: rows, strip_block: strip}
        seed: dict[str, Any] = {
            "block_sizes": [sizes[item.block_ids[0]] for item in spec.block_sizes],
            "num_threads": _seq_config_list(
                spec.num_threads, {scan_block: 1, strip_block: strip // vec}
            ),
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths, {strip_block: vec}
            ),
            "cute_lane_unroll": unroll,
        }
        try:
            return Config(**seed)
        except Exception:
            return None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        return cls._seed(env, device_ir, cls.SCAN_ROWS)

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config] | None:
        primary = cls.get_seed_config(env, device_ir)
        if primary is None:
            return None
        alternate = cls._seed(env, device_ir, cls.ALTERNATE_SCAN_ROWS)
        if alternate is None or alternate.config == primary.config:
            return [primary]
        return [primary, alternate]


class CuteTileVecWarpReduceHeuristic(AutotunerHeuristic):
    """Sibling seed for ``CuteTileVecHeuristic`` favouring a warp-sized
    thread block over the wider 1024-thread lattice.

    For tile kernels that reduce across the inner axis per outer-tile
    iter (softmax_two_pass, RMS norm, etc.), the cross-thread combine
    is the dominant cost. With ``num_threads <= 32`` the reduction
    strategy lowers to ``cute.arch.warp_reduction`` (one warp-shuffle,
    no shared memory, no CTA-wide barrier); with ``num_threads > 32``
    it lowers to ``_cute_grouped_reduce_shared_two_stage`` which costs
    two ``sync_threads`` per reduction. For wide reduction axes the
    larger number of outer iters is more than offset by the per-iter
    savings.

    Seeds ``block_sizes=[1, V * 32]``, ``num_threads=[0, 32]``,
    ``cute_vector_widths=[1, V]`` so each thread owns V contiguous
    elements (one vec load per outer iter) and the cross-thread
    reduction stays inside a single warp. Applies only when the
    reduction extent is large enough to amortise the launch cost of
    many CTAs (each row is a CTA) and the dtype admits a vec >= 2.

    Where the tile loads elements of several sizes (bf16 rows beside an
    fp32 bias), ``V`` is the widest element's packet, half a packet of the
    narrowest.  A second seed then gives the narrowest element its whole
    packet (``_cute_tile_widest_seed_vec``; the wider element loads two):
    twice the elements a thread and a warp's load, and half the trips and
    the cross-thread combines.  It is two moves from the first seed (the
    tile and the lanes), and either one alone compiles to element loads or
    not at all.  Where the loop also stores along its tile, the seed turns
    ``cute_store_packet_tiers`` on: those lanes are packets on a row that
    is off their boundary only in tiers, and the knob reads off where the
    rows are aligned.
    """

    name = "cute_tile_vec_warp_reduce"
    backend = "cute"
    priority = 41

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        axis = _cute_tile_vector_axis(env, device_ir)
        if axis is None:
            return False
        _, inner_block_id, vec, _extent = axis
        spec = env.config_spec
        # Only worth it when the reduction extent is wide enough that
        # the warp-only reduction's many outer iters still amortise
        # against the launch cost (and an autotuner-picked warp lattice
        # can hold the row).  We use the inner block fragment's high
        # bound as a proxy for the reduction extent.
        bn_high = spec.block_sizes.block_id_lookup(inner_block_id)._fragment(spec).high
        return bn_high >= vec * 32

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        axis = _cute_tile_vector_axis(env, device_ir)
        if axis is None:
            return None
        outer_block_id, inner_block_id, vec, _extent = axis
        return cls._seed(env, device_ir, outer_block_id, inner_block_id, vec)

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config] | None:
        primary = cls.get_seed_config(env, device_ir)
        axis = _cute_tile_vector_axis(env, device_ir)
        if primary is None or axis is None:
            return None
        outer_block_id, inner_block_id, vec, _extent = axis
        widest = _cute_tile_widest_seed_vec(env, device_ir, inner_block_id)
        if widest <= vec:
            return [primary]
        wide = cls._seed(
            env,
            device_ir,
            outer_block_id,
            inner_block_id,
            widest,
            store_tiers=inner_block_id in env.config_spec.cute_store_tier_blocks,
        )
        return [primary] if wide is None else [primary, wide]

    @staticmethod
    def _seed(
        env: CompileEnvironment,
        device_ir: DeviceIR,
        outer_block_id: int,
        inner_block_id: int,
        vec: int,
        *,
        store_tiers: bool = False,
    ) -> Config | None:
        spec = env.config_spec
        # Each thread owns V contiguous elements; one warp = 32 threads
        # = 32 * V elements per outer-tile iter. Cap by the fragment's
        # high bound so the seed is reachable for short reduction axes.
        bn_high = spec.block_sizes.block_id_lookup(inner_block_id)._fragment(spec).high
        block_n = vec * 32
        if bn_high < block_n:
            return None
        seed: dict[str, Any] = {
            "block_sizes": _seq_config_list(
                spec.block_sizes, {outer_block_id: 1, inner_block_id: block_n}
            ),
            "num_threads": _seq_config_list(spec.num_threads, {inner_block_id: 32}),
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths, {inner_block_id: vec}
            ),
        }
        if store_tiers:
            seed["cute_store_packet_tiers"] = True
        try:
            config = Config(**seed)
        except Exception:
            return None
        return None if _row_refuses_tile_threads(env, device_ir, config) else config


class CuteCollectiveMatmulHeuristic(AutotunerHeuristic):
    """Seed collective operand staging for independent contractions."""

    name = "cute_collective_matmul"
    backend = "cute"
    priority = 15
    promote_seed_to_default = True
    # The seeds serve other GPUs too, but only these were measured as a default.
    PROMOTE_TARGETS = (("cuda", "sm100"), ("cuda", "sm103"))
    CACHE_SPECIALIZATION_FACTS = frozenset({"input_tensor_metadata"})

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        # Copy legality needs guarded strides even when heuristic seeds are
        # disabled and the caller explicitly selects a collective config.
        if not cls._axes(env, device_ir):
            return frozenset()
        enable_cute_proven_bounds(env.config_spec)
        facts = cls.CACHE_SPECIALIZATION_FACTS
        if any(f.lhs_dtype == torch.float32 for f in env.config_spec.matmul_facts):
            # The number of SMs decides the default (should_promote).
            sm_count: frozenset[CompilerHeuristicSpecializationFact] = frozenset(
                {"device_num_sm"}
            )
            facts = facts | sm_count
        return facts

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        # SM100-only ragged-K binds (where the legacy template ragged-K
        # lowering does not apply, e.g. direct per-group ``hl.tile(start, end)``
        # MoE wgrad, allocated outputs, or unpadded offsets) are seeded by
        # ``CuteRaggedKGemmHeuristic``; emitting 100+ slow scalar collective
        # seeds at higher priority would bury the SM100 seeds past the
        # autotuner's initial population cap.
        if (
            ragged_k_sm100_facts_of(env.config_spec) is not None
            and ragged_k_facts_of(env.config_spec) is None
        ):
            return False
        # Eligibility is cheap; get_seed_configs performs the placement and
        # lowering proofs once when the registry requests the candidates.
        return bool(env.config_spec.matmul_facts)

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None

    @classmethod
    def should_promote(cls, env: CompileEnvironment) -> bool:
        # TMA loads the operands of a TF32 product for the tensor cores, but not
        # the first of a[:, ::2] @ b. Its ordinary default would multiply in tiles of
        # 16 rows without tensor cores:
        #     dot_acc = dot_acc + dot_product_0
        # The first seed copies tiles of 64 x 32 to shared memory instead:
        #     cute.gemm(collective_mma, acc, a_smem, b_smem, acc)
        # On a small grid such as [96, 968] it reaches 62 of the 152 SMs of
        # a GB300. The scalar tiles fill them all and take less time.
        # A K block of 128 starts from tiles of 128 x 64, which reach fewer.
        # Under dot_precision="ieee" these tiles would have no MMA either.
        spec = env.config_spec
        seed = cute_env_state(env).collective_seed
        if (
            seed is None
            or not super().should_promote(env)
            or not cute_fp32_dot_uses_tf32()
            or spec.tcgen05.search_enabled
            or spec.seeds.compiler_default_config is not None
        ):
            return False
        tiles = 0
        for fact in spec.matmul_facts:
            m, n = fact.static_m, fact.static_n
            if fact.lhs_dtype != torch.float32 or fact.lhs_ndim != 2 or not (m and n):
                return False
            blocks = fact.m_block_id, fact.n_block_id
            bm, bn = (
                None if b is None else env.block_sizes[b].from_config(seed)
                for b in blocks
            )
            if not (isinstance(bm, int) and isinstance(bn, int)):
                return False
            tiles += -(-m // bm) * -(-n // bn)
        num_sm = _device_num_sm(env)
        return num_sm is not None and tiles >= num_sm

    @staticmethod
    def _axes(
        env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[tuple[int, int, int, int], ...]:
        """The consistent (m, n, k, factor) geometry of the placed contractions.

        This is the geometry alone: it registers the proven-bounds knob and
        the stride facts an explicit collective config relies on, whether or
        not any site passes the structural proofs that gate the seeds.
        """
        return CuteCollectiveMatmulHeuristic._placements(env, device_ir)[0]

    @staticmethod
    def _placements(
        env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[
        tuple[tuple[int, int, int, int], ...],
        tuple[tuple[MatmulFact, tuple[int, ...], int, int], ...],
    ]:
        """Geometry axes with each placed fact's root, K block and packing."""
        placements = cute_matmul_root_placements(env, device_ir)
        if not placements:
            return (), ()
        axes = []
        sites: list[tuple[MatmulFact, tuple[int, ...], int, int]] = []
        occupied: dict[int, tuple[int, ...]] = {}
        roots: dict[tuple[int, ...], tuple[int, int]] = {}
        factors: dict[int, int] = {}
        block_specs = {
            block_id: item
            for item in env.config_spec.block_sizes
            for block_id in item.block_ids
        }
        for fact, root in placements:
            m, n = fact.m_block_id, fact.n_block_id
            axis = contraction_axis_for_fact(env, device_ir, fact)
            k, factor = (None, 1) if axis is None else (axis.block_id, axis.factor)
            if (
                m is None
                or n is None
                or k is None
                or len({m, n, k}) != 3
                or fact.lhs_ndim not in (2, 3)
                or fact.rhs_ndim != fact.lhs_ndim
                or fact.lhs_dtype not in (torch.float16, torch.bfloat16, torch.float32)
                or fact.rhs_dtype != fact.lhs_dtype
                or fact.lhs_dtype == torch.float32
                and (
                    not cute_fp32_dot_uses_tf32()
                    or env.config_spec.target_device_capability is None
                    or env.config_spec.target_device_capability[0] < 8
                )
                or fact.lhs_ndim == 3
                and not all(
                    (item := block_specs.get(block_id)) is not None
                    and item.max_size == 1
                    for block_id in root
                    if block_id not in (m, n)
                )
                or n not in root
                or k in root
                or root in roots
                and roots[root] != (m, n)
                or any(
                    block_id in occupied and occupied[block_id] != root
                    for block_id in (m, n, k)
                )
                or k in factors
                and factors[k] != factor
            ):
                return (), ()
            if (m, n, k, factor) not in axes:
                axes.append((m, n, k, factor))
            sites.append((fact, root, k, factor))
            roots[root] = (m, n)
            occupied.update(dict.fromkeys((m, n, k), root))
            factors[k] = factor
        return tuple(axes), tuple(sites)

    @staticmethod
    def _gathered_candidate(
        env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
        """A cheap structural superset of the late gathered-row proof: the
        operands A and B and the output of a kernel that passes it, else None.

        This only seeds direct rank-2 gathered A and rank-3 group-indexed B.
        The output is the tensor of the kernel's one store, None with another
        number of stores. Complete effects, masks, alignment, zero seed and
        scatter equivalence are proved by generated-AST admission before this
        schedule can run; the operands' layout facts are also read before the
        seeds are kept (``withhold_unproved_gathered_seeds``).
        """
        placements = cute_matmul_root_placements(env, device_ir)
        if len(placements) != 1:
            return None
        fact, root = placements[0]
        if fact.m_block_id in root or len(root) != 2:
            return None
        contractions = [
            node
            for graph in device_ir.graphs
            for node in graph.graph.nodes
            if node.op == "call_function"
            and node.target is torch.ops.aten.addmm.default
        ]
        if len(contractions) != 1:
            return None
        node = contractions[0]
        operands = node.args[1:3]
        if any(
            not isinstance(operand, torch.fx.Node)
            or operand.target is not language_load
            or not isinstance(operand.args[0], torch.fx.Node)
            for operand in operands
        ):
            return None
        lhs, rhs = cast("tuple[torch.fx.Node, torch.fx.Node]", operands)
        lhs_base, rhs_base = lhs.args[0], rhs.args[0]
        assert isinstance(lhs_base, torch.fx.Node) and isinstance(
            rhs_base, torch.fx.Node
        )
        lhs_tensor, rhs_tensor = lhs_base.meta.get("val"), rhs_base.meta.get("val")
        indices = lhs.args[1]
        if (
            not isinstance(lhs_tensor, torch.Tensor)
            or not isinstance(rhs_tensor, torch.Tensor)
            or (lhs_tensor.ndim, rhs_tensor.ndim) != (2, 3)
            or not isinstance(indices, (tuple, list))
            or len(indices) != 2
            or not isinstance(indices[0], torch.fx.Node)
        ):
            return None
        gathered_rows = indices[0].meta.get("val")
        if (
            not isinstance(gathered_rows, torch.Tensor)
            or gathered_rows.ndim != 1
            or gathered_rows.dtype != torch.int32
        ):
            return None
        stores = [
            node_tensor(store.args[0])
            for graph in device_ir.graphs
            for store in graph.graph.nodes
            if store.op == "call_function" and store.target is language_store
        ]
        # The pipeline scatters into one output; with another number of
        # stores the late proof decides alone.
        return lhs_tensor, rhs_tensor, stores[0] if len(stores) == 1 else None

    @classmethod
    def withhold_unproved_gathered_seeds(
        cls, env: CompileEnvironment, device_ir: DeviceIR, configs: list[Config]
    ) -> list[Config]:
        """Drop the gathered-pipeline seeds of a binding whose operands the
        pipeline's proof refuses, from the complete seed list ``configs``.

        The proof's operand facts (``gathered_operands_seedable``: dtype,
        exact sizes and strides, base alignment) hold for every config of a
        binding or for none, so where they fail each gathered seed would be a
        refused trial. The search space does not follow them: that the list
        held gathered seeds is recorded first
        (``ConfigSpec.cute_gathered_mma_seeded``) and opens the pipeline's
        knobs as the seeds themselves did. So whether a binding passes the
        facts does not change its ``structural_fingerprint``, which
        ``autotune_multi`` requires to be equal for the bindings it tunes
        together.
        """
        # The lowering imports the device function, which imports the runtime
        # kernel while this registry is being initialized.
        from ...gathered_mma_lowering import gathered_operands_seedable

        def gathered(config: Config) -> bool:
            return config.config.get("cute_collective_compute") == "tma_gather"

        seeded = any(map(gathered, configs))
        env.config_spec.cute_gathered_mma_seeded = seeded
        if not seeded:
            return configs
        operands = cls._gathered_candidate(env, device_ir)
        host = device_ir.host_function
        if (
            operands is not None
            and host is not None
            and gathered_operands_seedable(env, host, *operands)
        ):
            return configs
        return [config for config in configs if not gathered(config)]

    @staticmethod
    def _bounded_k_seeds(
        env: CompileEnvironment,
        device_ir: DeviceIR,
        axes: tuple[tuple[int, int, int, int], ...],
        seeds: list[Config],
    ) -> tuple[list[Config], tuple[str, ...]]:
        """Explore config-owned outer chunks together with the MMA geometry.

        A collective seed at the default outer chunk may launch only a few
        CTAs. Mutating the chunk after the search has selected a scalar tile
        does not recover the collective's coordinated M/N/thread settings.
        Follow the compiler's config-expression provenance, independent of
        user parameter names, to seed both choices together.
        """

        def keys(expression: ConfigValueExpression) -> set[str]:
            result: set[str] = set()
            for argument in expression.arguments:
                if isinstance(argument, str):
                    result.add(argument)
                elif isinstance(argument, ConfigValueExpression):
                    result.update(keys(argument))
            return result

        spec = env.config_spec
        blocks = {
            item.block_id: item for item in spec.block_sizes if len(item.block_ids) == 1
        }
        root_ids = {block_id for root in device_ir.grid_block_ids for block_id in root}
        default = spec._base_default_config()
        result = []
        parameters: list[str] = []
        for _m, _n, k, _factor in axes:
            if k not in blocks:
                continue
            bound_id = blocks[k].bounded_by_block_id
            if bound_id is None or bound_id not in root_ids:
                continue
            source = env.block_sizes[bound_id].block_size_source
            if not isinstance(source, FixedBlockSizeSource) or not isinstance(
                source.value, torch.SymInt
            ):
                continue
            expression = env.config_value_expressions.get(
                _symint_sympy_expr(source.value)
            )
            if expression is None:
                continue
            parameter_keys = keys(expression)
            if len(parameter_keys) != 1:
                continue
            parameter = next(iter(parameter_keys))
            fragment = spec.user_defined_tunables[parameter]
            values = fragment.search_values(limit=32)
            if values is None:
                continue
            for seed in seeds:
                if seed.get("cute_collective_copy") == "scalar":
                    continue
                inner = spec.block_sizes.config_get(seed.block_sizes, k)
                assert isinstance(inner, int)
                for value in values:
                    if (
                        type(value) is not int
                        or value <= 0
                        or value == default[parameter]
                    ):
                        continue
                    candidate = Config.from_dict(
                        default.config | seed.config | {parameter: value}
                    )
                    if expression.evaluate(candidate) >= inner:
                        result.append(
                            Config.from_dict(seed.config | {parameter: value})
                        )
                        if parameter not in parameters:
                            parameters.append(parameter)
        return result, tuple(parameters)

    @staticmethod
    def _interleave_bounded_k_seeds(
        spec: ConfigSpec,
        seeds: list[Config],
        parameters: tuple[str, ...],
    ) -> list[Config]:
        """Expose compound schedules before the initial-population cutoff.

        The seed generator nests geometries, pipelines, and then config-owned
        K chunks. Taking its prefix can test every pipelined geometry only at
        the default chunk, even though all the coupled choices exist later.
        Register-produced A can additionally require native seed reuse,
        vector recipes, cooperative epilogues, and proved bounds together.
        FP32 native MMA can instead convert vector register loads directly,
        avoiding an asynchronous copy's raw shared-memory staging. Rotate its
        paired copy/recipe choices before repeating geometries. When the TMEM
        storage alternative is present, rotate through complete
        schedules as well as compute/copy/depth/chunk groups, retaining the
        ranked geometry order within each. This only reorders existing seeds;
        the first seed, default promotion, other heuristics, and search budget
        stay unchanged. Unrelated user knobs never supply a grouping dimension.
        """
        tmem_operand_schedules = any(
            seed.get("cute_collective_tmem_a", False) for seed in seeds
        )
        register_recipe_schedules = any(
            seed.get("cute_collective_compute") == "tcgen05"
            and seed.get("cute_collective_copy") == "scalar"
            and seed.get("cute_collective_recipe") in ("vector", "vector_unrolled")
            for seed in seeds
        )
        packet_schedules = any(
            seed.get("cute_collective_operand_packets", False) for seed in seeds
        )
        if (
            not parameters
            and not tmem_operand_schedules
            and not register_recipe_schedules
            and not packet_schedules
        ):
            return seeds
        default = spec._base_default_config()
        groups: dict[tuple[object, ...], list[Config]] = {}
        for seed in seeds:
            key = (
                seed.get("cute_collective_compute", "warp"),
                seed.get("cute_collective_copy", "scalar"),
                seed.get("cute_collective_stages", 1),
                *(seed.get(parameter, default[parameter]) for parameter in parameters),
            )
            if tmem_operand_schedules:
                key += (
                    seed.get("cute_collective_native_seeded", False),
                    seed.get("cute_collective_recipe", "scalar"),
                    seed.get("cute_collective_epilogue", "scalar"),
                    seed.get("cute_collective_tmem_seed", False),
                    seed.get("cute_proven_bounds", False),
                    seed.get("cute_collective_tmem_a", False),
                )
            elif register_recipe_schedules:
                key += (seed.get("cute_collective_recipe", "scalar"),)
            if packet_schedules:
                key += (seed.get("cute_collective_operand_packets", False),)
            groups.setdefault(key, []).append(seed)
        return [
            seed
            for row in zip_longest(*groups.values())
            for seed in row
            if seed is not None
        ]

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        # The collective proof imports DeviceIR, which imports the runtime
        # kernel while this registry is being initialized.
        from ...collective_matmul import fact_admits_collective_site
        from ...collective_matmul import has_collective_native_seed_candidate
        from ...collective_matmul import has_collective_tmem_operand_candidate

        spec = env.config_spec
        # These families own their seed policies. The grouped worklist may
        # add flat warp seeds for its own proved contraction; the generic
        # collective recipes below need not survive its search surface.
        if spec.tcgen05.search_enabled or spec.cute_flash_search_enabled:
            return []
        axes, sites = cls._placements(env, device_ir)
        if not axes:
            return []
        # A consistent geometry does not make a seed useful: when no placed
        # contraction passes the lowering's structural proofs (for example a
        # full-slice K accumulating a serial loop's carry, or operands indexed
        # by that loop), every seed would fail at code generation. Only the
        # seeds are withheld; ``register_facts`` keeps the geometry's knob and
        # cache facts for explicit configs.
        if not any(
            fact_admits_collective_site(
                env, device_ir, fact, root=root, k_block_id=k, k_factor=factor
            )
            for fact, root, k, factor in sites
        ):
            return []
        blocks = {
            item.block_id: item for item in spec.block_sizes if len(item.block_ids) == 1
        }
        axis_ids = {block_id for m, n, k, _ in axes for block_id in (m, n, k)}
        non_matmul_axes = blocks.keys() - axis_ids
        matmul_roots = {root for _, root, _, _ in sites}
        # A sibling reduction can claim an extra CUDA thread axis. Preserve
        # existing epilogue admission within the matmul's own root.
        reduction = spec.reduction_kernel_fact
        grid = spec.kernel_grid_fact
        if reduction is not None and grid is not None:
            for item in reduction.reductions:
                root = grid.group_for_graph(item.graph_id)
                if root not in matmul_roots:
                    log.debug(
                        "Withholding collective seeds: reduction graph %s has %s",
                        item.graph_id,
                        f"sibling root {root}" if root else "no attributed root",
                    )
                    return []
        # Only separate roots may retain ordinary tile defaults. A non-MMA
        # axis nested under a matmul still shares its collective thread layout.
        singleton_axes = {
            block_id
            for path in spec.cute_tile_loop_paths
            if path[0] in matmul_roots
            for level in path
            for block_id in level
            if block_id in non_matmul_axes
        }
        if any(blocks[block_id].max_size != 1 for block_id in singleton_axes):
            return []
        fp32_inputs = any(
            fact.lhs_dtype == torch.float32 for fact, _root, _, _ in sites
        )
        fixed_k = axis_ids - set(blocks)
        if any(
            block_id not in {k for _, _, k, _ in axes}
            or not env.block_sizes[block_id].reduction
            or not env.block_sizes[block_id].numel.is_Integer
            or not 1 < int(env.block_sizes[block_id].numel) <= 128
            for block_id in fixed_k
        ):
            return []
        fragments = {
            block_id: item._fragment(spec) for block_id, item in blocks.items()
        }
        seeded_native = has_collective_native_seed_candidate(env, device_ir)
        result = []
        non_matmul_defaults = {
            block_id: fragments[block_id].default() for block_id in non_matmul_axes
        }
        for bm, bn, bk in COLLECTIVE_SEED_TILES:
            if any(bk % factor for _, _, _, factor in axes):
                continue
            values = {
                block_id: value
                for m, n, k, factor in axes
                for block_id, value in zip(
                    (m, n, k), (bm, bn, bk // factor), strict=True
                )
                if block_id in blocks
            }
            threads = {
                block_id: value
                for m, n, k, _ in axes
                for block_id, value in zip((m, n, k), (128 // bn, bn, 1), strict=True)
            }
            values.update(non_matmul_defaults)
            if not all(
                fragments[block_id].low <= value <= fragments[block_id].high
                for block_id, value in values.items()
            ):
                continue
            copy_modes = (
                ("scalar",)
                if any(factor > 1 for _, _, _, factor in axes)
                else ("scalar", "async", "async_cached")
            )
            for copy in copy_modes:
                seed = Config.from_dict(
                    {
                        "block_sizes": _seq_config_list(spec.block_sizes, values),
                        "num_threads": _seq_config_list(spec.num_threads, threads),
                        "cute_vector_widths": _seq_config_list(
                            spec.cute_vector_widths,
                            dict.fromkeys(axis_ids | singleton_axes, 1),
                        ),
                        "cute_lane_layouts": _seq_config_list(
                            spec.cute_lane_layouts,
                            dict.fromkeys(axis_ids | singleton_axes, "blocked"),
                        ),
                        "cute_collective_mma": True,
                        "cute_collective_copy": copy,
                    }
                )
                if (
                    fp32_inputs
                    and bm in (64, 128)
                    and spec.target_device_capability is not None
                    and spec.target_device_capability[0] == 10
                ):
                    # Retain the established native candidates and ordering;
                    # the warp alternative also admits a smaller M32 tile.
                    result.append(
                        Config.from_dict(
                            seed.config | {"cute_collective_compute": "tcgen05"}
                        )
                    )
                result.append(seed)
            if (
                bm in (64, 128)
                and spec.target_device_capability is not None
                and spec.target_device_capability[0] == 10
            ):
                # Native MMA consumes the same generic shared recipes, including
                # the scalar fallback for transformed or unaligned operands.
                native_seed = Config.from_dict(
                    result[-1].config | {"cute_collective_compute": "tcgen05"}
                )
                if not fp32_inputs:
                    result.append(native_seed)
                if seeded_native:
                    result.append(
                        Config.from_dict(
                            native_seed.config | {"cute_collective_native_seeded": True}
                        )
                    )
        if (
            len(axes) == 1
            and axes[0][3] == 1
            and spec.target_device_capability is not None
            and spec.target_device_capability[0] == 10
            and cls._gathered_candidate(env, device_ir) is not None
        ):
            m, n, k, _factor = axes[0]
            base = next(
                (
                    seed
                    for seed in result
                    if spec.block_sizes.config_get(seed.block_sizes, m) == 128
                    and spec.block_sizes.config_get(seed.block_sizes, n) == 32
                    and spec.block_sizes.config_get(seed.block_sizes, k) == 64
                ),
                None,
            )
            if base is not None:
                result.extend(
                    Config.from_dict(
                        base.config
                        | {
                            "cute_collective_compute": "tma_gather",
                            "cute_gathered_mma_n": columns,
                            "cute_gathered_mma_stages": stages,
                        }
                    )
                    for columns in (128, 256, 512)
                    for stages in (2, 3, 4)
                    if columns != 512 or stages == 2
                )
        result.extend(
            [
                Config.from_dict(seed.config | {"cute_collective_stages": stages})
                for seed in result
                if seed.get("cute_collective_compute", "warp") == "warp"
                and seed.get("cute_collective_copy") == "async_cached"
                for stages in (2, 4)
            ]
        )
        bounded_seeds, bounded_parameters = cls._bounded_k_seeds(
            env, device_ir, axes, result
        )
        result.extend(bounded_seeds)
        # Keep register-vector recipe traversal paired with a complete MMA
        # geometry. Unrolling is a separate search choice because its register
        # pressure can outweigh the saved loop and address instructions.
        result.extend(
            [
                Config.from_dict(seed.config | {"cute_collective_recipe": recipe})
                for seed in result
                if (
                    seed.get("cute_collective_copy") == "async_cached"
                    or (
                        fp32_inputs
                        and seed.get("cute_collective_compute") == "tcgen05"
                        and seed.get("cute_collective_copy") == "scalar"
                    )
                )
                and seed.get("cute_collective_compute", "warp") != "tma_gather"
                and seed.get("cute_collective_stages", 1) == 1
                for recipe in ("vector", "vector_unrolled")
            ]
        )
        # Pair cooperative epilogues with complete copy/compute geometries.
        # Keep scalar epilogues available when repartitioning increases register
        # pressure or the output's stride/mask proof cannot vectorize stores.
        result.extend(
            [
                Config.from_dict(seed.config | {"cute_collective_epilogue": epilogue})
                for seed in result
                if seed.get("cute_collective_recipe") == "vector_unrolled"
                for epilogue in ("vector", "vector_unrolled")
            ]
        )
        # A dependent native contraction can carry its FP32 seed directly
        # through TMEM. Keep the shared route available as a search alternative.
        result.extend(
            [
                Config.from_dict(seed.config | {"cute_collective_tmem_seed": True})
                for seed in result
                if seed.get("cute_collective_compute") == "tcgen05"
                and seed.get("cute_collective_native_seeded", False)
                and seed.get("cute_collective_recipe") == "vector_unrolled"
                and seed.get("cute_collective_epilogue") == "vector_unrolled"
            ]
        )
        if spec.cute_proven_bounds_enabled:
            result.extend(
                [
                    Config.from_dict(seed.config | {"cute_proven_bounds": True})
                    for seed in result
                    if seed.get("cute_collective_recipe") == "vector_unrolled"
                    and seed.get("cute_collective_epilogue") == "vector_unrolled"
                ]
            )
        if (
            not fp32_inputs
            and all(factor == 1 for _m, _n, _k, factor in axes)
            and has_collective_tmem_operand_candidate(device_ir.graphs)
        ):
            # TMEM A changes register ownership as well as storage. Couple it
            # to complete native/vector geometries, retaining seed reuse and
            # proven bounds when available, rather than waiting for unrelated
            # coordinate mutations to discover the full schedule.
            result.extend(
                [
                    Config.from_dict(seed.config | {"cute_collective_tmem_a": True})
                    for seed in result
                    if seed.get("cute_collective_compute") == "tcgen05"
                    and seed.get("cute_collective_recipe") == "vector_unrolled"
                    and seed.get("cute_collective_epilogue") == "vector_unrolled"
                ]
            )
        if fp32_inputs:
            # Store four already-rounded operand words together. This can save
            # shared instructions/bank conflicts, but changes register lifetime;
            # retain the scalar stores and both recipe loop schedules.
            result.extend(
                [
                    Config.from_dict(
                        deepcopy(seed.config)
                        | {"cute_collective_operand_packets": True}
                    )
                    for seed in result
                    if seed.get("cute_collective_recipe")
                    in ("vector", "vector_unrolled")
                    and seed.get("cute_collective_copy") == "scalar"
                    and seed.get("cute_collective_stages", 1) == 1
                    and seed.get("cute_collective_compute", "warp") != "tma_gather"
                ]
            )
        if _half_atomic_output(device_ir):
            # A half output written by atomic adds has no native scalar
            # atomic on sm_100 (``atom.add.noftz.f16`` is a compare-and-swap
            # loop there); only the vector epilogue's packed ``f16x2`` /
            # ``bf16x2`` reductions run at speed, so every warp seed with a
            # scalar epilogue also carries a vector twin.
            result.extend(
                [
                    Config.from_dict(
                        seed.config | {"cute_collective_epilogue": epilogue}
                    )
                    for seed in result
                    if seed.get("cute_collective_epilogue", "scalar") == "scalar"
                    and seed.get("cute_collective_compute", "warp") == "warp"
                    for epilogue in ("vector_unrolled", "vector")
                ]
            )
        seeds = cls._interleave_bounded_k_seeds(
            spec, dedupe_configs(result), bounded_parameters
        )
        # Seeds may be refused in a search, a default may not.
        cute_env_state(env).collective_seed = (
            seeds[0] if seeds and _takes_collective_mma(device_ir) else None
        )
        return seeds


def _takes_collective_mma(device_ir: DeviceIR) -> bool:
    """Whether the collective MMA can compute the products of a kernel.

    It stages their operands across the computation of the outputs, so it
    refuses threads that wait for each other there, as for
        even, odd = hl.split(acc.view(tile_m.block_size, tile_n.block_size // 2, 2))
        acc - acc.sum(-1, keepdim=True)
    or for a tile that reads what it stored:
        h[tile_m, tile_n] = acc
        out[tile_m, tile_n] = h[tile_m, tile_n] * 2
    with "unclassified effects in the row-loop region". Loops on both sides of
    an hl.barrier() run under conditions that it cannot prove uniform."""
    # (the heuristics register while helion is still importing)
    from .....language import _tracing_ops
    from .....language import creation_ops
    from .....language import memory_ops
    from .....language import tile_ops
    from ....device_ir import RootGraphInfo
    from ...cute_mma_dag import _is_pointwise
    from ...cute_mma_dag import added_dims

    others = (
        operator.getitem,
        _tracing_ops._for_loop,
        _tracing_ops._get_symnode,
        _tracing_ops._host_tensor,
        _tracing_ops._mask_to,
        _tracing_ops._new_var,
        _tracing_ops._phi,
        creation_ops.full,
        memory_ops.load,
        memory_ops.store,
        tile_ops.tile_index,
        torch.ops.aten.expand.default,
        torch.ops.aten.permute.default,
    )
    return (
        len(device_ir.phases) == 1
        and all(
            node.op != "call_function"
            or node.target in others
            or _is_pointwise(node)
            or added_dims(node) is not None
            for info in device_ir.graphs
            if isinstance(info, RootGraphInfo)
            for node in info.graph.nodes
        )
        and not _loads_what_it_stored(device_ir)
    )


def _loads_what_it_stored(device_ir: DeviceIR) -> bool:
    """Whether a tile loads a tensor again after a store to it."""
    from .....language import memory_ops
    from ....device_ir import RootGraphInfo

    graphs = device_ir.graphs
    stored: set[int] = set()
    # The graphs of its loops come before that of the tile.
    for info in reversed(graphs):
        for node in info.graph.nodes:
            if node.target is memory_ops.load:
                if stored & _storage_ids(graphs, info.graph_id, node.args[0]):
                    return True
            elif node.target is memory_ops.store and isinstance(info, RootGraphInfo):
                stored |= _storage_ids(graphs, info.graph_id, node.args[0])
    return False


def _half_atomic_output(device_ir: DeviceIR) -> bool:
    """Whether a device atomic add updates a float16 / bfloat16 tensor (one
    the fp32 output promotion did not widen)."""
    from .....language import atomic_add

    for info in device_ir.graphs:
        for node in info.graph.nodes:
            if node.op != "call_function" or node.target is not atomic_add:
                continue
            target = node.args[0]
            value = target.meta.get("val") if isinstance(target, Node) else None
            if isinstance(value, torch.Tensor) and value.dtype in (
                torch.float16,
                torch.bfloat16,
            ):
                return True
    return False


def _seed_memory_op_facts(
    device_ir: DeviceIR, config: Config
) -> list[MemoryOpFact] | None:
    """Live memory ops for a candidate, or None if the config is invalid.

    A reached branch may need a value a partial seed omits, or have an
    undefined condition at these block sizes. Skip only that candidate.
    """
    try:
        return device_ir.config_memory_op_facts(config)
    except InvalidConfig:
        return None


def _has_branch(device_ir: DeviceIR) -> bool:
    from ....device_ir import IfGraphInfo

    return any(isinstance(graph, IfGraphInfo) for graph in device_ir.graphs)


def _seed_load_policies(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    choose: Callable[[list[MemoryOpFact]], list[str] | None],
) -> Callable[[Config | Mapping[str, object]], list[str] | None]:
    """Choose policies once when all seeds use the same slots, otherwise
    from the live loads of each normalized seed. A dead load must not count
    toward a tensor's reuse or the budget for keeping inputs in cache."""
    # These families seed persistent rows or explicit tile loops. Keep the
    # original vectors (including unused slots for rolled copies) when no
    # branch can move a slot.
    spec = env.config_spec
    if not _has_branch(device_ir):
        policies = choose(spec.memory_op_facts)
        return lambda seed: policies

    def for_seed(seed: Config | Mapping[str, object]) -> list[str] | None:
        with contextlib.nullcontext() if env.has_current() else env:
            try:
                config = spec.normalized_config(seed)
            except InvalidConfig:
                return None
            facts = _seed_memory_op_facts(device_ir, config)
            return choose(facts) if facts is not None else None

    return for_seed


def _cute_reread_cache_policies(
    spec: ConfigSpec, inner_block_ids: tuple[int, ...], facts: list[MemoryOpFact]
) -> list[str]:
    # A repeated input benefits from retention on the earlier passes and
    # eviction on the last. Seed this alongside ordinary cache policies;
    # the compiler never infers a cache choice from a kernel name or size.
    cache_policies = [""] * spec.load_eviction_policies.length
    tensor_passes: dict[str, list[tuple[int, int]]] = {}
    for fact in facts:
        axes = set(fact.subscript_block_ids).intersection(inner_block_ids)
        if (
            fact.kind == "load"
            and fact.eviction_index is not None
            and fact.tensor_name is not None
            and len(axes) == 1
        ):
            pass_index = inner_block_ids.index(next(iter(axes)))
            tensor_passes.setdefault(fact.tensor_name, []).append(
                (pass_index, fact.eviction_index)
            )
    for accesses in tensor_passes.values():
        passes = {pass_index for pass_index, _ in accesses}
        if len(passes) > 1:
            last_pass = max(passes)
            for pass_index, eviction_index in accesses:
                cache_policies[eviction_index] = (
                    "l1_l2_first" if pass_index == last_pass else "l1_l2_last"
                )
    return cache_policies


def _cute_streaming_input_cache_policies(
    spec: ConfigSpec,
    device_ir: DeviceIR,
    config: Config,
    reduction_block_id: int,
    tile_block_id: int,
    row_elements: int,
    line_bytes: int,
) -> list[str]:
    """``l1_l2_first`` on the load slots of ``config`` that stream an input
    through once, "" on the others.  Such a load feeds the
    ``reduction_block_id`` reduction once, addresses every grid axis with no
    axis broadcast (a zero stride), and is the code's only load of its
    tensor, so each CTA reads its own slice of the input, once; and the
    CTA's rows of ``row_elements`` contiguous elements, the
    ``tile_block_id`` tile along the tensor's stride-1 dim, own the L2 lines
    (``line_bytes``) they read (``_rows_own_their_lines``), so no
    neighboring CTA reads them.  A tile wider than that dim counts at its
    full width, though its CTA reads rows of the dim's extent that can share
    lines with the neighboring CTAs: the policy still ran the wide seeds of
    a [64, 784, 4, 40] float32 grouped mean (64-column tiles, 160-byte rows
    640 bytes apart) 4-5% faster on B200 with a cold L2.  (An input whose
    stride-1 dim another axis indexes gets no policy: its CTA reads one
    element per line, or the whole reduced extent, which the seed does not
    size.)  The slots are numbered as the code for ``config`` lowers the
    loads (``DeviceIR.config_memory_op_facts``): a reduction
    rolled in several passes loads its input again in each,
    rolling lowers a per-channel weight, which every CTA of a channel tile
    shares, ahead of the loop, and of an ``if`` that the config's block
    sizes decide only the branch taken is lowered, so the loads behind it
    take the slots that follow the live branch. An invalid seed gets no
    policy.
    Two views keep the policy where neighbors
    read lines marked evict-first again from DRAM: one whose CTAs read the
    same elements (an ``as_strided`` batch stride below the rows inside it;
    the strides are not checked for overlap), and one whose storage offset
    starts its rows inside a line (the line check reads the strides, since
    the binding does not key on the offset, and a check of the example's
    offset could leave a stale hint).  The policy is a cache hint, so that
    costs bandwidth, never a value.

    Under a cold-L2 timer the flush leaves L2 full of dirty lines; a stream
    whose lines are not evict-first evicts them, so their write-back runs
    inside the kernel: 27.7 against 24.0 us for a channels-last spatial mean
    over 127 MB of bf16 on B200, where the evict-first stream writes back
    4-9 MB instead of 45-49 MB (ncu)."""
    grid_block_ids = {item.block_id for item in spec.block_sizes}
    policies = [""] * spec.load_eviction_policies.length
    try:
        normalized = spec.normalized_config(config)
    except InvalidConfig:
        return policies
    facts = _seed_memory_op_facts(device_ir, normalized)
    if facts is None:
        return policies
    loads = collections.Counter(
        fact.tensor_name for fact in facts if fact.kind == "load"
    )
    for fact in facts:
        if (
            fact.eviction_index is not None
            and fact.tensor_name is not None
            and loads[fact.tensor_name] == 1
            and dict(fact.reductions_fed).get(reduction_block_id) == 1
            and grid_block_ids <= set(fact.subscript_block_ids)
            and 0 not in fact.subscript_strides
            and _contiguous_block_id(fact) == tile_block_id
            and _rows_own_their_lines(fact, row_elements, line_bytes)
        ):
            policies[fact.eviction_index] = "l1_l2_first"
    return policies


def _contiguous_block_id(fact: MemoryOpFact) -> int | None:
    """The block of ``fact``'s subscript at its tensor's stride-1 dim, or None
    without exactly one such dim."""
    positions = [
        position
        for position, stride in enumerate(fact.subscript_strides)
        if stride == 1
    ]
    if len(positions) != 1 or positions[0] >= len(fact.subscript_block_ids):
        return None
    return fact.subscript_block_ids[positions[0]]


def _rows_own_their_lines(
    fact: MemoryOpFact, row_elements: int, line_bytes: int
) -> bool:
    """Whether CTA rows of ``row_elements`` contiguous elements of ``fact``'s
    tensor own the L2 lines (``line_bytes``) they read: rows of at least two
    lines (only the lines at the ends may be shared), or whole lines that
    start on line boundaries (the row and every stride but the contiguous
    one a multiple of the line in bytes; a narrower row shares its lines with
    the neighboring CTA, an unaligned one straddles two).  The tensor's
    storage offset is taken as line-aligned."""
    if fact.dtype is None:
        return False
    itemsize = fact.dtype.itemsize
    row_bytes = row_elements * itemsize
    if row_bytes >= 2 * line_bytes:
        return True
    return row_bytes % line_bytes == 0 and all(
        stride == 1 or stride * itemsize % line_bytes == 0
        for stride in fact.subscript_strides
    )


class CuteSiblingRowHeuristic(AutotunerHeuristic):
    """Coherent vector/thread seeds for distinct sibling row-tile passes.

    Independent tile IDs make it unlikely for an ordinary coordinate search
    to discover a common layout for the reduction and consume passes. Seed
    warp-sized chunks and whole-row tiles with the same configuration for
    every pass, including a multi-row warp layout for short rows.
    """

    name = "cute_sibling_row"
    backend = "cute"
    priority = 47
    CACHE_SPECIALIZATION_FACTS = frozenset({"input_tensor_metadata"})

    @classmethod
    def _has_indirect_row_load(cls, spec: ConfigSpec) -> bool:
        """Whether a load in the kernel uses a computed/indirect index (such as
        a flattened NCHW index expression) that emits a tensor-size guard."""
        return any(
            fact.kind == "load" and None in fact.subscript_block_ids
            for fact in spec.memory_op_facts
        )

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        spec = env.config_spec
        if (
            not env.settings.static_shapes
            or spec.matmul_facts
            or spec.reduction_loops
            or not cls._has_indirect_row_load(spec)
        ):
            return frozenset()
        plan = sibling_row_loop_blocks(env, device_ir, device_ir.graphs)
        if plan is None or len(plan[1]) < 2:
            return frozenset()
        row_block_id, inner_block_ids = plan
        block_ids = {row_block_id, *inner_block_ids}
        if len(spec.block_sizes) != len(block_ids) or any(
            len(item.block_ids) != 1 for item in spec.block_sizes
        ):
            return frozenset()
        if {item.block_id for item in spec.block_sizes} != block_ids:
            return frozenset()
        enable_cute_proven_bounds(spec)
        return cls.CACHE_SPECIALIZATION_FACTS

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return bool(cls.get_seed_configs(env, device_ir))

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        spec = env.config_spec
        if spec.matmul_facts or spec.reduction_loops:
            return []
        plan = sibling_row_loop_blocks(env, device_ir, device_ir.graphs)
        jagged = False
        if plan is None:
            # Dynamic row lengths have no host-side bound to equate. Seeds
            # may still configure sibling passes coherently; the compiler
            # retains each pass's own bound and masks.
            paths = tile_loop_paths(device_ir, device_ir.graphs)
            if (
                len(paths) >= 2
                and all(
                    len(path) == 2 and all(len(axis) == 1 for axis in path)
                    for path in paths
                )
                and len({path[0][0] for path in paths}) == 1
                and all(env.is_jagged_tile(path[1][0]) for path in paths)
            ):
                plan = (
                    paths[0][0][0],
                    tuple(dict.fromkeys(path[1][0] for path in paths)),
                )
                jagged = True
        if plan is None or len(plan[1]) < 2:
            return []
        row_block_id, inner_block_ids = plan
        block_ids = {row_block_id, *inner_block_ids}
        if len(spec.block_sizes) != len(block_ids) or any(
            len(item.block_ids) != 1 for item in spec.block_sizes
        ):
            return []
        block_specs = {item.block_id: item for item in spec.block_sizes}
        if set(block_specs) != block_ids:
            return []
        for sequence in (
            spec.num_threads,
            spec.cute_vector_widths,
            spec.cute_lane_layouts,
        ):
            if not set(inner_block_ids).issubset(sequence.valid_block_ids()):
                return []
        vec = min(
            _cute_tile_seed_vec_width_for_dtype(
                _cute_tile_inner_block_dtype(env, device_ir, block_id)
            )
            for block_id in inner_block_ids
        )
        if vec <= 1:
            return []
        row_fragment = block_specs[row_block_id]._fragment(spec)
        inner_fragments = [
            block_specs[block_id]._fragment(spec) for block_id in inner_block_ids
        ]
        low = max(fragment.low for fragment in inner_fragments)
        high = min(fragment.high for fragment in inner_fragments)
        row_extent = (
            1 << (max(1, block_specs[inner_block_ids[0]].size_hint) - 1).bit_length()
        )
        candidates: list[tuple[int, int, int]] = []
        if jagged:
            # Size hints cannot describe device-resident row lengths. Offer
            # several register footprints so a cold search can discover wide,
            # vectorized sweeps without synchronizing many independent knobs.
            candidates.extend(
                (1, threads * elements_per_thread, threads)
                for threads in (128, 256, 512)
                for elements_per_thread in (32, 64)
            )
        for threads in (256, 128, 512):
            if row_extent % (threads * vec) == 0 and row_extent // threads <= 64:
                candidates.append((1, row_extent, threads))
        # 1024 threads hold a row of 8192 bf16 elements (4096 float32) as one
        # packet each. Fewer threads fold several packets per thread, which
        # the CuTe backend refuses where the row's tail is masked ("cross-lane
        # reduction fold"): a BatchNorm over 6144 elements per channel that
        # updates its running statistics in place behind the reduction
        # (better-benchmark's var_mean_0c1c9fc832f4_2a5a9625) renders only
        # the three narrow seeds below, 11.9-35.4 us on GB300, and the 1024
        # thread seed, 5.1 us (its best searched config: 5.0 us). Only that
        # row, one packet per thread, takes it, after the seeds above.
        if row_extent == 1024 * vec:
            candidates.append((1, row_extent, 1024))
        if row_extent <= 2048 and row_extent % (32 * vec) == 0:
            candidates.append((4, row_extent, 32))
        wide_chunk = min(1024, high)
        if wide_chunk >= vec:
            candidates.append((1, wide_chunk, wide_chunk // vec))
        candidates.extend(((1, 32 * vec, 32), (4, 32 * vec, 32)))

        reread = _seed_load_policies(
            env, device_ir, partial(_cute_reread_cache_policies, spec, inner_block_ids)
        )

        seeds: list[Config] = []
        proven_bounds = spec.cute_proven_bounds_enabled and not jagged
        for rows, columns, threads in candidates:
            if not (
                row_fragment.low <= rows <= row_fragment.high and low <= columns <= high
            ):
                continue
            seed_dict: dict[str, object] = {
                "block_sizes": _seq_config_list(
                    spec.block_sizes,
                    {
                        row_block_id: rows,
                        **dict.fromkeys(inner_block_ids, columns),
                    },
                ),
                "num_threads": _seq_config_list(
                    spec.num_threads,
                    {
                        row_block_id: rows,
                        **dict.fromkeys(inner_block_ids, threads),
                    },
                ),
                "cute_vector_widths": _seq_config_list(
                    spec.cute_vector_widths, dict.fromkeys(inner_block_ids, vec)
                ),
                "cute_lane_layouts": _seq_config_list(
                    spec.cute_lane_layouts,
                    dict.fromkeys(inner_block_ids, "strided"),
                ),
            }
            if proven_bounds and rows == 1 and columns == row_extent:
                seed_dict["cute_proven_bounds"] = True
            seed = Config.from_dict(seed_dict)
            cache_policies = reread(seed)
            if cache_policies is None:
                continue
            seeds.append(seed)
            if any(cache_policies):
                seeds.append(
                    Config.from_dict(
                        {**seed.config, "load_eviction_policies": list(cache_policies)}
                    )
                )
        packet_seeds: list[Config] = []
        for seed in seeds:
            block_sizes = seed.block_sizes
            thread_counts = seed.num_threads
            if block_sizes[
                spec.block_sizes.block_id_to_index(row_block_id)
            ] != 1 or not all(
                block_sizes[spec.block_sizes.block_id_to_index(block_id)] == row_extent
                for block_id in inner_block_ids
            ):
                continue
            for packet_width in dict.fromkeys((vec, max(2, vec // 2))):
                if not all(
                    row_extent
                    % (
                        thread_counts[spec.num_threads.block_id_to_index(block_id)]
                        * packet_width
                    )
                    == 0
                    for block_id in inner_block_ids
                ):
                    continue
                packet_seeds.append(
                    Config.from_dict(
                        deepcopy(seed.config)
                        | {
                            "cute_vector_widths": _seq_config_list(
                                spec.cute_vector_widths,
                                dict.fromkeys(inner_block_ids, packet_width),
                            ),
                            "cute_independent_reduction": True,
                            "cute_replicated_reduction": True,
                            "cute_vector_packet_unroll": True,
                        }
                    )
                )
        return dedupe_configs([*seeds, *packet_seeds])


class _SeedListHeuristic(AutotunerHeuristic):
    """A heuristic whose seed is the first of its ``get_seed_configs``,
    eligible where it plants any."""

    backend = "cute"

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return bool(cls.get_seed_configs(env, device_ir))

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None


def _strided_row_seed(
    spec: ConfigSpec,
    grid_ids: Collection[int],
    rows: Collection[int],
    threads: int,
    vec: int,
    **values: object,
) -> Config:
    """One row per CTA: one thread on each grid block of ``grid_ids`` with a
    thread slot, and ``threads`` threads of ``vec``-element packets on
    strided lanes along each block of ``rows``; ``values`` hold the block
    sizes and loops."""
    thread_ids = spec.num_threads.valid_block_ids()
    return Config.from_dict(
        {
            **values,
            "num_threads": _seq_config_list(
                spec.num_threads,
                {
                    **{b: 1 for b in grid_ids if b in thread_ids},
                    **dict.fromkeys(rows, threads),
                },
            ),
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths, dict.fromkeys(rows, vec)
            ),
            "cute_lane_layouts": _seq_config_list(
                spec.cute_lane_layouts, dict.fromkeys(rows, "strided")
            ),
        }
    )


class CuteSegmentRootRowHeuristic(_SeedListHeuristic):
    """Row seeds for a kernel of several roots, each a row grid whose tile
    loops pass over rows of one extent.

    helion.inductor emits a reduction over a cat's parts along a pointwise
    axis as one root per part (segment loops), as DenseNet's BatchNorm
    over a cat of 64 + 5 * 32 channels. The roots' grid and loop blocks are
    config entries of their own, shared by the roots over parts of one
    length (that kernel's six roots have 6 block sizes, 3 for the part of 64
    and 3 for the five of 32): few random configs give all six roots
    layouts that compile together (1 of 20 random configs of that kernel
    rendered, measured before the roots of one length shared their blocks),
    and no other heuristic seeds the kernel. Every root gets the
    same row config instead: one row per CTA (a grid tile of 1 on every grid
    axis) and the rounded row as one chunk or two, a packet per thread,
    strided lanes. That kernel runs 4.33 us at the two-chunk seed, where
    the cat's one root with a masked load per part runs 8.06 us at its best
    searched config (GB300)."""

    name = "cute_segment_root_rows"
    priority = 108
    CACHE_SPECIALIZATION_FACTS = frozenset({"input_tensor_metadata"})

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        spec = env.config_spec
        roots = [tuple(ids) for ids in device_ir.grid_block_ids]
        if spec.matmul_facts or spec.reduction_loops or len(roots) < 2:
            return []
        paths = tile_loop_paths(device_ir, device_ir.graphs)
        if not paths or any(len(path) != 2 or len(path[1]) != 1 for path in paths):
            return []
        # Every root a row grid with tile loops of their own, one block each.
        if {path[0] for path in paths} != set(roots):
            return []
        grid_ids = tuple(dict.fromkeys(b for ids in roots for b in ids))
        inner_ids = tuple(dict.fromkeys(path[1][0] for path in paths))
        if set(grid_ids) & set(inner_ids):
            return []
        block_specs = {item.block_id: item for item in spec.block_sizes}
        if set(block_specs) != {*grid_ids, *inner_ids} or any(
            len(item.block_ids) != 1 for item in spec.block_sizes
        ):
            return []
        hints = {block_specs[block_id].size_hint for block_id in inner_ids}
        if len(hints) != 1 or not _CuteColumnSeedHeuristic._lane_knobs(spec, inner_ids):
            return []
        vec = min(
            _cute_tile_seed_vec_width_for_dtype(
                _cute_tile_inner_block_dtype(env, device_ir, block_id)
            )
            for block_id in inner_ids
        )
        if vec <= 1:
            return []
        if any(
            not (fragment.low <= 1 <= fragment.high)
            for fragment in (block_specs[b]._fragment(spec) for b in grid_ids)
        ):
            return []
        inner_fragments = [block_specs[b]._fragment(spec) for b in inner_ids]
        low = max(fragment.low for fragment in inner_fragments)
        high = min(fragment.high for fragment in inner_fragments)
        (hint,) = hints
        row_extent = 1 << (max(1, hint) - 1).bit_length()
        return [
            _strided_row_seed(
                spec,
                grid_ids,
                inner_ids,
                chunk // vec,
                vec,
                block_sizes=_seq_config_list(
                    spec.block_sizes,
                    {**dict.fromkeys(grid_ids, 1), **dict.fromkeys(inner_ids, chunk)},
                ),
            )
            for chunk in dict.fromkeys((row_extent // 2, row_extent))
            if 32 <= chunk // vec <= 1024 and low <= chunk <= high
        ]


def _row_runs(device_ir: DeviceIR) -> int:
    """The most runs of one tensor that a kernel's loads read side by side:
    loads in one graph of one tensor, with a full slice, whose subscripts
    agree but for one integer index, as ``x[tile, 0, :]`` through
    ``x[tile, 15, :]`` read 16 runs.  1 when no two loads do."""
    runs: dict[tuple[object, ...], set[int]] = collections.defaultdict(set)
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            if node.op != "call_function" or node.target is not language_load:
                continue
            tensor, subscript = node.args[0], node.args[1]
            if not isinstance(subscript, (list, tuple)):
                continue
            ints = [i for i, entry in enumerate(subscript) if type(entry) is int]
            if len(ints) != 1 or not any(isinstance(e, slice) for e in subscript):
                continue
            # Slices are unhashable before Python 3.12.
            key = (
                info.graph_id,
                tensor,
                *(
                    None
                    if i == ints[0]
                    else str(entry)
                    if isinstance(entry, slice)
                    else entry
                    for i, entry in enumerate(subscript)
                ),
            )
            runs[key].add(subscript[ints[0]])
    return max((len(found) for found in runs.values()), default=1)


class CuteRowRunsHeuristic(_SeedListHeuristic):
    """Packet seeds for a persistent row that loads several runs of one
    tensor.

    helion.inductor reads a BatchNorm's rdim, N runs of H * W contiguous
    elements per channel that split 16-byte packets, as one load per run
    over a persistent run, ``x[tile, 0, :]`` through ``x[tile, N - 1, :]``,
    and adds the runs' values before each reduction (its unrolled runs).
    The default persistent row (``reduction_loops`` None) of a run that is
    no power of two renders as one warp of scalar lanes, and no other
    heuristic seeds a vector layout for it.  One loop chunk of the run's
    power of two with a packet per thread reads every run in vector loads
    instead, and the runs stay in registers through the statistics.  The
    unrolled runs of
    better-benchmark's var_mean_0c1c9fc832f4_f584d38d (training BatchNorm
    over an NCHW [16, 128, 28, 28] bf16, 16 runs of 784 per channel,
    in-place running statistics; helion.inductor now reads such runs of
    whole packets flat) ran best with a chunk of 1024 over 256 threads of 4
    elements, and those of 0c1c9fc832f4_56f0f473 (8 runs of 784 over 512
    channels) over 128 threads of 8: which packet wins depends on the runs
    and the channels, so every packet width is a seed.

    Seeds: a grid tile of 1 on every grid axis (one row per CTA), the run's
    power of two as one chunk, a thread per packet for packets of 16 bytes
    and narrower down to 2 elements, from 32 to the reduction's most
    threads, and strided lanes.
    """

    name = "cute_row_runs"
    priority = 109
    CACHE_SPECIALIZATION_FACTS = frozenset({"input_tensor_metadata"})

    @staticmethod
    def packet_layouts(
        spec: ConfigSpec, chunk: int, widest: int
    ) -> list[tuple[int, int]]:
        """``(threads, vector width)`` of a chunk of ``chunk`` elements on a
        thread per packet, for packets of ``widest`` elements and its halves
        down to 2, from a warp to the reduction's most threads."""
        max_threads = spec.max_reduction_threads or 1024
        return [
            (chunk // vec, vec)
            for vec in (widest >> shift for shift in range(widest.bit_length()))
            if vec >= 2 and 32 <= chunk // vec <= max_threads
        ]

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        spec = env.config_spec
        if not _has_one_sized_reduction_loop(spec) or _row_runs(device_ir) < 2:
            return []
        rl_spec = cast("ReductionLoopSpec", spec.reduction_loops[0])
        if rl_spec.pinned:
            return []
        rdim = rl_spec.block_id
        grid_ids = {b for ids in device_ir.grid_block_ids for b in ids}
        # Every block a grid block that takes one row per CTA.
        if {item.block_id for item in spec.block_sizes} != grid_ids or any(
            not (item._fragment(spec).low <= 1 <= item._fragment(spec).high)
            for item in spec.block_sizes
        ):
            return []
        if not _CuteColumnSeedHeuristic._lane_knobs(spec, (rdim,)):
            return []
        widest = _cute_tile_seed_vec_width_for_dtype(
            _cute_tile_inner_block_dtype(env, device_ir, rdim)
        )
        chunk = next_power_of_2(rl_spec.size_hint)
        fragment = rl_spec._fragment(spec)
        if widest <= 1 or not fragment.low <= chunk <= fragment.high:
            return []
        return [
            _strided_row_seed(
                spec,
                grid_ids,
                (rdim,),
                threads,
                vec,
                block_sizes=[1] * len(spec.block_sizes),
                reduction_loops=[chunk],
            )
            for threads, vec in cls.packet_layouts(spec, chunk, widest)
        ]


def _dependent_launch(spec: ConfigSpec) -> dict[str, bool]:
    """``cute_pdl`` (released at entry, spread to one wave's density) for the
    nested-row seeds where ``griddepcontrol`` exists.

    These kernels run a few microseconds per call in back-to-back streams;
    launching each as a programmatic dependent of the previous kernel overlaps
    its launch and prologue (offsets loads, lane index arithmetic) with that
    kernel's tail: jagged_layer_norm on 16 rows x 32 features went from 2.17
    to 2.05 us per call (Triton's default 2.05) with nothing else changed.
    The kernel waits (``griddepcontrol.wait``) ahead of its first global
    access, so the result is unchanged.  The kernel also releases its own
    dependents (``cute_pdl_release``, left to its grid-aware default here:
    right after the wait while the grid fits in one wave, from the last
    wave's CTAs past it), which
    is what lets the NEXT kernel of a sequence launch early too; a dependent
    of a kernel that never releases starts later than a plain stream edge
    would have launched it (mamba2_ssd s0 forward, 64-call graph: 9.92 us
    per call unreleased, 9.50 without the knob, 9.37 released at entry).
    ``cute_pdl_spread`` pads the kernel's shared memory to one wave's density
    so its early launch never packs its CTAs onto the SMs its primary left
    idle (vanilla linear attention forward: 7.45 us per call packed, 4.1
    spread); a tie in isolation, it is searched and preferred among ties.
    """
    if pdl_searched(spec):
        return {"cute_pdl": True, CUTE_PDL_SPREAD_KEY: True}
    return {}


class CuteNestedRowHeuristic(AutotunerHeuristic):
    """Seed matching layouts for sibling passes over nested row tiles.

    A coalesced outer feature axis can own the threads while an inner
    jagged axis accumulates serially. Configuring each sibling independently
    makes this layout difficult to discover through individual mutations.

    The primary seed is also the autotune-off default. The generic default
    threads only the root tile, so one thread walks every feature and jagged
    element of its row serially: 7.4 ms against 0.059 ms for this seed on
    256 rows of up to 256 x 128 fp32 elements (B200).

    When the inner passes gather rows of a flattened tensor
    (``x_flat[(start + tile_k.index) * M + tile_m.index]``: jagged softmax,
    sum, layer norm) the feature axis is also vectorized: V contiguous
    features per thread (one 16-byte packet), ``block_m / V`` threads along
    the features and the rest of the block along the jagged axis, with
    ``cute_vloop_sink`` so one vector load serves every lane of a row and
    ``cute_lane_unroll`` so a thread's rows load before any is consumed.
    These seeds lead the list (and so become the default) only when every
    gather of the kernel is proven sinkable (``flat_gather_sink_vec_width``): an
    unsunk V-loop wraps the whole body and multiplies the serial work by V.
    0.0245 ms against 0.0428 ms for the threaded seed on the softmax above.
    """

    name = "cute_nested_row"
    backend = "cute"
    priority = 48
    CACHE_SPECIALIZATION_FACTS = frozenset({"input_tensor_metadata"})
    promote_seed_to_default = True

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return bool(cls.get_seed_configs(env, device_ir))

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        spec = env.config_spec
        if spec.matmul_facts or spec.reduction_loops:
            return []
        from ...flat_gather_lane import flat_gather_row_width_hint

        paths = tile_loop_paths(device_ir, device_ir.graphs)
        # One root tile over the rows; under it one or more feature tiles,
        # each with one or more jagged passes (sibling passes may share a
        # feature tile: softmax's two sweeps, or a single sum).
        if not paths or any(
            len(path) != 3 or any(len(axis) != 1 for axis in path) for path in paths
        ):
            return []
        roots = {path[0][0] for path in paths}
        outer = {path[1][0] for path in paths}
        inner = {path[2][0] for path in paths}
        if (
            len(roots) != 1
            or len(inner) != len(paths)
            or roots & (outer | inner)
            or outer & inner
            or not all(env.is_jagged_tile(block_id) for block_id in inner)
        ):
            return []
        # A jagged feature tile (``hl.jagged_tile(feature_counts)``) has no
        # static extent to thread; only the vectorized family, whose chunks
        # may straddle the extent, seeds it.
        jagged_outer = any(env.is_jagged_tile(block_id) for block_id in outer)
        axes = roots | outer | inner
        if any(len(item.block_ids) != 1 for item in spec.block_sizes):
            return []
        blocks = {item.block_id: item for item in spec.block_sizes}
        if set(blocks) != axes or any(
            not axes.issubset(sequence.valid_block_ids())
            for sequence in (
                spec.num_threads,
                spec.cute_vector_widths,
                spec.cute_lane_layouts,
            )
        ):
            return []
        fragments = {bid: block._fragment(spec) for bid, block in blocks.items()}
        if jagged_outer:
            # Size the feature tile by the gathered rows' width (the hint
            # of ``M`` in ``(start + k) * M + tile_m.index``).
            width = flat_gather_row_width_hint(env, device_ir, outer, outer | inner)
            columns = 1 << (max(1, width or 128) - 1).bit_length()
            return cls._sunk_vector_seeds(
                env, device_ir, spec, roots, outer, inner, None, columns, fragments
            )
        extents = {blocks[block_id].size_hint for block_id in outer}
        if len(extents) != 1:
            return []
        (extent,) = extents
        columns = 1 << (max(1, extent) - 1).bit_length()
        sunk = cls._sunk_vector_seeds(
            env, device_ir, spec, roots, outer, inner, extent, columns, fragments
        )
        seeds = list(sunk)
        for column_tile in dict.fromkeys((columns, min(columns, 128))):
            for reduction_tile in (32, 128, 256):
                values = {
                    **dict.fromkeys(roots, 1),
                    **dict.fromkeys(outer, column_tile),
                    **dict.fromkeys(inner, reduction_tile),
                }
                if not all(
                    fragments[bid].low <= value <= fragments[bid].high
                    for bid, value in values.items()
                ):
                    continue
                threads = {
                    **dict.fromkeys(roots | inner, 1),
                    **dict.fromkeys(outer, min(column_tile, 256)),
                }
                seeds.append(
                    Config.from_dict(
                        {
                            "block_sizes": _seq_config_list(spec.block_sizes, values),
                            "num_threads": _seq_config_list(spec.num_threads, threads),
                            "cute_vector_widths": _seq_config_list(
                                spec.cute_vector_widths, dict.fromkeys(axes, 1)
                            ),
                            "cute_lane_layouts": _seq_config_list(
                                spec.cute_lane_layouts, dict.fromkeys(axes, "strided")
                            ),
                            **_dependent_launch(spec),
                        }
                    )
                )
        return dedupe_configs(seeds)

    @classmethod
    def _sunk_vector_seeds(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        spec: ConfigSpec,
        roots: set[int],
        outer: set[int],
        inner: set[int],
        extent: int | None,
        columns: int,
        fragments: dict[int, Any],
    ) -> list[Config]:
        """Seeds vectorizing the feature axis with the V-loop sunk (see class).

        ``extent`` is the static feature extent, or None for a jagged feature
        tile (its chunks may straddle the extent; the sink loads them under
        the mask of their first lane)."""
        from ...flat_gather_lane import flat_gather_rows_hint
        from ...flat_gather_lane import flat_gather_sink_vec_width

        if not all(
            spec.supports_config_key(key)
            for key in ("cute_vloop_sink", "cute_lane_unroll", "cute_min_blocks_per_mp")
        ):
            return []
        vec = flat_gather_sink_vec_width(env, device_ir, outer, outer | inner)
        # The chunk base is V-aligned from the zero origin and no chunk
        # straddles the extent only when the extent is a multiple of V.
        if (
            vec is None
            or vec <= 1
            or (extent is not None and extent % vec)
            or columns % vec
        ):
            return []
        # Size the jagged thread count by the binding's average row count:
        # a 512-thread block with 64 jagged threads over 16-row sequences
        # spends its time in the cross-thread reduces (0.0036 vs 0.0028 ms
        # per call against Triton on 16 rows of up to 32 x 32 fp32), while
        # 256-row sequences want every thread the block can hold.
        blocks = {item.block_id: item for item in spec.block_sizes}
        rows_hint = flat_gather_rows_hint(
            env,
            device_ir,
            outer,
            outer | inner,
            extent if extent is not None else columns,
            max(1, min(blocks[block_id].size_hint for block_id in roots)),
        )
        seeds: list[Config] = []
        for column_tile in dict.fromkeys((min(columns, 128), min(columns, 64))):
            feature_threads = column_tile // vec
            if feature_threads < 1:
                continue
            block_choices: list[int] = []
            if rows_hint is not None:
                # The largest power of two not above the average row count:
                # more jagged threads than rows idle in the reduces.
                preferred = feature_threads * max(
                    2, min(32, 1 << (max(1, rows_hint).bit_length() - 1))
                )
                block_choices.append(max(128, min(512, preferred)))
            block_choices.extend((512, 256))
            for block_threads in dict.fromkeys(block_choices):
                jagged_threads = block_threads // feature_threads
                if jagged_threads < 1:
                    continue
                tile_choices: list[int] = []
                if rows_hint is not None:
                    # One row tile covers an average sequence twice over.
                    tile_choices.append(
                        max(
                            32,
                            min(256, 1 << ((2 * max(1, rows_hint)).bit_length() - 1)),
                        )
                    )
                tile_choices.extend((128, 256))
                for reduction_tile in dict.fromkeys(tile_choices):
                    # At least two rows per thread per tile: one row per
                    # thread leaves nothing to unroll and the sink declines
                    # the degenerate lane loop.
                    rows_per_thread = reduction_tile // jagged_threads
                    if rows_per_thread < 2 or rows_per_thread > 32:
                        continue
                    values = {
                        **dict.fromkeys(roots, 1),
                        **dict.fromkeys(outer, column_tile),
                        **dict.fromkeys(inner, reduction_tile),
                    }
                    if not all(
                        fragments[bid].low <= value <= fragments[bid].high
                        for bid, value in values.items()
                    ):
                        continue
                    unroll = max(
                        choice
                        for choice in _CUTE_LANE_UNROLL_CHOICES
                        if choice <= min(rows_per_thread, 8)
                    )
                    threads = {
                        **dict.fromkeys(roots, 1),
                        **dict.fromkeys(outer, feature_threads),
                        **dict.fromkeys(inner, jagged_threads),
                    }
                    widths = {
                        **dict.fromkeys(roots | inner, 1),
                        **dict.fromkeys(outer, vec),
                    }
                    layouts = {
                        **dict.fromkeys(roots | inner, "strided"),
                        **dict.fromkeys(outer, "blocked"),
                    }
                    seeds.append(
                        Config.from_dict(
                            {
                                "block_sizes": _seq_config_list(
                                    spec.block_sizes, values
                                ),
                                "num_threads": _seq_config_list(
                                    spec.num_threads, threads
                                ),
                                "cute_vector_widths": _seq_config_list(
                                    spec.cute_vector_widths, widths
                                ),
                                "cute_lane_layouts": _seq_config_list(
                                    spec.cute_lane_layouts, layouts
                                ),
                                "cute_vloop_sink": True,
                                "cute_lane_unroll": unroll,
                                # Let ptxas keep a thread's rows in flight
                                # (the default register cap targets full
                                # occupancy and serializes the loads).
                                "cute_min_blocks_per_mp": 1,
                                **_dependent_launch(spec),
                            }
                        )
                    )
        return seeds


class CuteResidentRowHeuristic(AutotunerHeuristic):
    """Register-resident whole-row seed for softmax-shaped tile kernels.

    Seeds ``block_sizes=[1, N]`` (the whole reduction axis as one tile) with
    a multi-warp thread block, V=8 vec loads/stores, and the strided
    (coalesced) lane layout.  With the single-trip tile loop the cross-sweep
    load fuser caches the row in a register fragment (one gmem read for the
    whole kernel), the lane-reduce collapse runs ONE grouped reduction per
    sweep, and the vec-store flush writes 128-bit stores.  Measured ~2x over
    the warp-reduce family on (32768, 4096..16384) bf16 rows on B200.
    """

    name = "cute_resident_row"
    backend = "cute"
    priority = 49

    @classmethod
    def _plan(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, int, int, int] | None:
        """Return ``(row_extent, num_threads, vec, cluster_n)`` or None."""
        spec = env.config_spec
        axis = _cute_tile_vector_axis(env, device_ir, require_lane_layout=True)
        if axis is None:
            return None
        _, inner_block_id, vec, n = axis
        if n is None:
            return None
        inner = spec.block_sizes.block_id_lookup(inner_block_id)
        # The whole-row block must be a reachable block size (power of 2)
        # and fit the per-thread register budget at some thread count.
        if n & (n - 1) or n <= 0:
            return None
        bn_fragment = inner._fragment(spec)
        bn_high = getattr(bn_fragment, "high", None)
        if not isinstance(bn_high, int) or bn_high < n:
            return None
        # Prefer <=64 elements per thread (no spills) at 256 threads, using
        # the smallest cluster that fits — a 256-thread CTA with a wider
        # cluster measures well ahead of a 512-thread CTA at the same
        # per-thread footprint (5090 vs 3374 GB/s on 32768x32768 bf16).
        # Each cluster CTA owns a contiguous register-resident slice; one
        # DSM cluster reduce per sweep.
        for threads in (256, 512, 128):
            for cluster_n in (1, 2, 4, 8, 16):
                per_cta = n // cluster_n
                if (
                    per_cta > 0
                    and per_cta % (threads * vec) == 0
                    and per_cta // threads <= 64
                ):
                    return n, threads, vec, cluster_n
        return None

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return cls._plan(env, device_ir) is not None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        plan = cls._plan(env, device_ir)
        if plan is None:
            return None
        n, threads, vec, cluster_n = plan
        spec = env.config_spec
        blocks = _cute_tile_row_blocks(env)
        if blocks is None:
            return None
        outer_block_id, inner_block_id = blocks
        seed: dict[str, Any] = {
            "block_sizes": _seq_config_list(
                spec.block_sizes, {outer_block_id: 1, inner_block_id: n}
            ),
            "num_threads": _seq_config_list(
                spec.num_threads, {inner_block_id: threads}
            ),
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths, {inner_block_id: vec}
            ),
            "cute_lane_layouts": _seq_config_list(
                spec.cute_lane_layouts, {inner_block_id: "strided"}
            ),
        }
        if cluster_n > 1:
            seed["cute_cluster_n"] = cluster_n
        if cluster_n >= 4:
            # Wide clusters need occupancy over registers (measured +9-27%
            # at cluster 4-16 on B200).
            seed["cute_min_blocks_per_mp"] = 3
        try:
            config = Config(**seed)
        except Exception:
            return None
        return None if _row_refuses_tile_threads(env, device_ir, config) else config


class CuteResidentRowWideClusterHeuristic(AutotunerHeuristic):
    """Wide-cluster occupancy-squeeze variant of ``CuteResidentRowHeuristic``.

    With the cluster online-pair rewrite (one packed DSM exchange per row
    instead of two) wide clusters of small CTAs win big rows.  The best
    measured family keeps 64 elements per thread (the fused u16 x-cache +
    f32 exp-cache footprint that fits ~80-95 registers) and squeezes
    ptxas to ~24 warps/SM via ``min_blocks_per_mp = 768 // threads``: on
    B200 the extra resident CTA outweighs ~10 spilled registers
    (65536: T128/CL8/mb6 4861 vs mb2 4712 GB/s; 131072: T128/CL16/mb6
    4821 vs quack 4614; 262144: T256/CL16/mb3 4304 vs quack 4284).
    Rows that cannot hit 64/thread at any cluster width (e.g. odd-multiple
    rows whose per-CTA slice divides 128 lanes but not 256) fall back to
    the 128-elements/thread register-capped family at ``mb=3``; power-of-2
    rows too big even for that leave the heuristic ineligible.
    """

    # minnctapersm target: ~24 warps/SM measured best for the
    # 64-element/thread family on B200 (see class docstring).
    _TARGET_THREADS_PER_SM = 768

    name = "cute_resident_row_wide_cluster"
    backend = "cute"
    priority = 50

    @classmethod
    def _plan(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, int, int, int, int] | None:
        base = CuteResidentRowHeuristic._plan(env, device_ir)
        if base is None:
            return None
        n, _threads, vec, _cluster_n = base
        for max_per_thread, threads in ((64, 128), (64, 256), (128, 128)):
            for cluster_n in (2, 4, 8, 16):
                per_cta = n // cluster_n
                if (
                    per_cta % (threads * vec) == 0
                    and per_cta // threads <= max_per_thread
                ):
                    return n, threads, vec, cluster_n, max_per_thread
        return None

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return cls._plan(env, device_ir) is not None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        plan = cls._plan(env, device_ir)
        if plan is None:
            return None
        n, threads, vec, cluster_n, max_per_thread = plan
        spec = env.config_spec
        blocks = _cute_tile_row_blocks(env)
        if blocks is None:
            return None
        outer_block_id, inner_block_id = blocks
        seed: dict[str, Any] = {
            "block_sizes": _seq_config_list(
                spec.block_sizes, {outer_block_id: 1, inner_block_id: n}
            ),
            "num_threads": _seq_config_list(
                spec.num_threads, {inner_block_id: threads}
            ),
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths, {inner_block_id: vec}
            ),
            "cute_lane_layouts": _seq_config_list(
                spec.cute_lane_layouts, {inner_block_id: "strided"}
            ),
            "cute_cluster_n": cluster_n,
        }
        if max_per_thread > 64:
            # 128 elements/thread: the exp/load caches alone need ~128
            # registers, so cap the budget for 3 CTAs/SM.
            seed["cute_min_blocks_per_mp"] = 3
        else:
            # 64/thread: squeeze to ~24 warps/SM (an 80-register cap at 128
            # threads); a handful of spills costs less than the lost CTA.
            seed["cute_min_blocks_per_mp"] = cls._TARGET_THREADS_PER_SM // threads
        try:
            config = Config(**seed)
        except Exception:
            return None
        return None if _row_refuses_tile_threads(env, device_ir, config) else config


class CuteResidentMultiRowHeuristic(AutotunerHeuristic):
    """Multi-row variant of ``CuteResidentRowHeuristic`` for short rows.

    A short reduction axis (N <= 2048) leaves a whole-row CTA with too few
    threads/CTAs doing too little work each; packing several rows per CTA
    with one warp per row keeps the reduction a pure warp shuffle (no
    shared memory) while restoring the CTA size.
    """

    name = "cute_resident_multi_row"
    backend = "cute"
    priority = 51

    _ROWS_PER_CTA = 4
    _THREADS_PER_ROW = 32
    _MAX_ROW_EXTENT = 2048

    @classmethod
    def _plan(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, int] | None:
        spec = env.config_spec
        axis = _cute_tile_vector_axis(env, device_ir, require_lane_layout=True)
        if axis is None:
            return None
        _, inner_block_id, vec, n = axis
        if n is None:
            return None
        inner = spec.block_sizes.block_id_lookup(inner_block_id)
        if n & (n - 1) or n <= 0 or n > cls._MAX_ROW_EXTENT:
            return None
        if n % (cls._THREADS_PER_ROW * vec) != 0:
            return None
        bn_fragment = inner._fragment(spec)
        bn_high = getattr(bn_fragment, "high", None)
        if not isinstance(bn_high, int) or bn_high < n:
            return None
        return n, vec

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return cls._plan(env, device_ir) is not None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        plan = cls._plan(env, device_ir)
        if plan is None:
            return None
        n, vec = plan
        spec = env.config_spec
        blocks = _cute_tile_row_blocks(env)
        if blocks is None:
            return None
        outer_block_id, inner_block_id = blocks
        seed: dict[str, Any] = {
            "block_sizes": _seq_config_list(
                spec.block_sizes, {outer_block_id: cls._ROWS_PER_CTA, inner_block_id: n}
            ),
            "num_threads": _seq_config_list(
                spec.num_threads,
                {
                    outer_block_id: cls._ROWS_PER_CTA,
                    inner_block_id: cls._THREADS_PER_ROW,
                },
            ),
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths, {inner_block_id: vec}
            ),
            "cute_lane_layouts": _seq_config_list(
                spec.cute_lane_layouts, {inner_block_id: "strided"}
            ),
        }
        try:
            config = Config(**seed)
        except Exception:
            return None
        return None if _row_refuses_tile_threads(env, device_ir, config) else config


class CuteTileVecWarpPerRowHeuristic(AutotunerHeuristic):
    """P15: warp-per-row layout for softmax-shaped tile kernels.

    Sibling seed for ``CuteTileVecWarpReduceHeuristic`` that puts MORE
    than one row per CTA — each warp owns one row. The warp-per-row
    plan in ``execution_plans.py`` swaps the thread-axis assignment
    so:

    * N (reduction axis) lands on ``thread_idx[0]`` (32 contiguous
      threads = one warp per row)
    * M (outer grid row axis) lands on ``thread_idx[1]`` (warp index =
      row index)

    The strided reduction dispatcher then picks the direct
    ``cute.arch.warp_reduction_*`` path with ``threads_in_group=32``
    (group_span == 32, one warp per group), avoiding the
    cross-warp shared-memory two-stage reduce that would dominate when
    rows are spread across threads.

    Seeds ``block_sizes=[2, V * 32]``, ``num_threads=[0, 32]``,
    ``cute_vector_widths=[1, V]`` so each row stays inside a single
    warp and 2 rows fit in one CTA (giving 64 threads = 2 warps per
    CTA -> higher occupancy on softmax-shaped reductions).

    Eligible whenever ``CuteTileVecWarpReduceHeuristic`` is eligible
    and the outer tile fragment admits M >= 2.
    """

    name = "cute_tile_vec_warp_per_row"
    backend = "cute"
    priority = 42

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        axis = _cute_tile_vector_axis(env, device_ir)
        if axis is None:
            return False
        outer_block_id, inner_block_id, vec, _extent = axis
        spec = env.config_spec
        bn_high = spec.block_sizes.block_id_lookup(inner_block_id)._fragment(spec).high
        if bn_high < vec * 32:
            return False
        # Outer (M) fragment must admit M=2 (warp-per-row launches 2
        # warps per CTA so each row is one warp).
        bm_fragment = spec.block_sizes.block_id_lookup(outer_block_id)._fragment(spec)
        return bm_fragment.low <= 2 <= bm_fragment.high

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        axis = _cute_tile_vector_axis(env, device_ir)
        if axis is None:
            return None
        outer_block_id, inner_block_id, vec, _extent = axis
        spec = env.config_spec
        bn_high = spec.block_sizes.block_id_lookup(inner_block_id)._fragment(spec).high
        block_n = vec * 32
        if bn_high < block_n:
            return None
        seed: dict[str, Any] = {
            "block_sizes": _seq_config_list(
                spec.block_sizes, {outer_block_id: 2, inner_block_id: block_n}
            ),
            "num_threads": _seq_config_list(spec.num_threads, {inner_block_id: 32}),
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths, {inner_block_id: vec}
            ),
        }
        try:
            config = Config(**seed)
        except Exception:
            return None
        return None if _row_refuses_tile_threads(env, device_ir, config) else config


# The reductions the column and de-linearized row heuristics seed.
_REDUCTION_NAMES = ("sum", "amax", "amin", "prod", "mean")


def _device_loop_reduction(
    env: CompileEnvironment, device_ir: DeviceIR
) -> tuple[tuple[int, ...], int, list[Node]] | None:
    """``(grid_blocks, reduced_block_id, calls)`` when the kernel's single
    grid loop, over ``grid_blocks``, holds a single device loop over one
    block, ``reduced_block_id``, no matmul or reduction loop shapes the
    tiles, and ``block_sizes`` has one entry per block of the two loops.
    ``calls`` are the ``call_function`` nodes of the device loop."""
    from ....device_ir import ForLoopGraphInfo

    spec = env.config_spec
    if spec.matmul_facts or spec.reduction_loops:
        return None
    paths = tile_loop_paths(device_ir, device_ir.graphs)
    if len(paths) != 1 or len(paths[0]) != 2 or len(paths[0][1]) != 1:
        return None
    grid_blocks = paths[0][0]
    (reduced_block_id,) = paths[0][1]
    if len(spec.block_sizes) != len(grid_blocks) + 1 or any(
        len(item.block_ids) != 1 for item in spec.block_sizes
    ):
        return None
    calls = [
        node
        for graph_info in device_ir.graphs
        if isinstance(graph_info, ForLoopGraphInfo)
        and list(graph_info.block_ids) == [reduced_block_id]
        for node in graph_info.graph.nodes
        if node.op == "call_function"
    ]
    return grid_blocks, reduced_block_id, calls


def _shape_exprs(value: object) -> list[object] | None:
    """The sizes of the tensor ``value``, symbolic ones as sympy expressions
    (None when ``value`` is no tensor)."""
    if not isinstance(value, torch.Tensor):
        return None
    return [
        _symint_sympy_expr(size) if isinstance(size, torch.SymInt) else size
        for size in value.shape
    ]


def _reduced_sizes(node: Node, reduced_symbol: sympy.Expr) -> list[object] | None:
    """The sizes of the value ``node`` reduces, symbolic ones as sympy
    expressions, when ``node`` is a ``_REDUCTION_NAMES`` reduction over one
    dim of extent ``reduced_symbol``."""
    if getattr(node.target, "__name__", "").split(".")[0] not in _REDUCTION_NAMES:
        return None
    dims = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
    if isinstance(dims, int):
        dims = [dims]
    value = (
        node.args[0].meta.get("val")
        if node.args and isinstance(node.args[0], Node)
        else None
    )
    if not (
        isinstance(dims, (list, tuple))
        and len(dims) == 1
        and isinstance(dims[0], int)
        and isinstance(value, torch.Tensor)
        and -value.ndim <= dims[0] < value.ndim
    ):
        return None
    sizes = _shape_exprs(value)
    assert sizes is not None
    return sizes if sizes[dims[0]] == reduced_symbol else None


def _column_row_threads(row_threads: int, rows: int) -> int:
    """``row_threads`` halved, down to one warp, until each thread takes at
    least four of a chunk's ``rows``."""
    while row_threads > 32 and rows // row_threads < 4:
        row_threads //= 2
    return row_threads


def _load_operands(node: Node) -> tuple[torch.Tensor | None, object]:
    """The tensor a load node reads (its first operand's value; None when
    that is no tensor) and its subscript (the second operand, if any)."""
    tensor_node = node.args[0] if node.args else None
    tensor = tensor_node.meta.get("val") if isinstance(tensor_node, Node) else None
    subscript = node.args[1] if len(node.args) > 1 else None
    return (tensor if isinstance(tensor, torch.Tensor) else None), subscript


class _CuteColumnSeedHeuristic(AutotunerHeuristic):
    """What the column-sum seed heuristics share: ``_match`` finds
    ``(column_block_id, reduced_block_id, source)`` when the kernel reduces
    rows of a ``source`` whose last dim is the zero-origin column tile,
    independently of the binding's extents and strides, and
    ``get_seed_configs`` builds the seeds where the packets of that match
    align for this binding (``_packets_align``; ``_plan`` is the two
    together)."""

    backend = "cute"
    # Vector loads over a dynamic extent need the exact input metadata: the
    # extent and the row strides must be proven multiples of the vector width.
    # ``register_facts`` asks for it for every dynamic-shape binding that
    # ``_match`` accepts, even where ``_plan`` then declines or autotuner
    # heuristics are disabled, so such a ``static_shapes=False`` kernel binds,
    # and may autotune, once per input shape and stride tuple.
    CACHE_SPECIALIZATION_FACTS = frozenset({"input_tensor_metadata"})
    # The input dtypes the seeds load as one 16-byte vector per thread.
    SEED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
    # The rows of a thread that a pass over the row lanes unrolls.
    LANE_UNROLL = 8

    @classmethod
    def _shape_seeds(
        cls,
        spec: ConfigSpec,
        plan: tuple[int, int, torch.Tensor],
        shapes: tuple[tuple[int, int | None, int | None], ...],
        vec: int | None = None,
        blocks: Mapping[int, int] | None = None,
        **knobs: object,
    ) -> list[Config]:
        """A seed of ``plan``'s column and reduced tiles for each shape
        ``(column threads, row threads, rows per chunk)`` the tiles'
        fragments hold, every other block one split (or its size in
        ``blocks``) on one thread: the column tile that many packets wide,
        the whole loop's rows per chunk for None rows, and
        ``_column_row_threads`` row threads for None threads.  Packets are 16
        bytes unless ``vec`` gives their width in elements; ``knobs`` go into
        every seed."""
        column_block_id, reduced_block_id, source = plan
        if vec is None:
            vec = _cute_tile_seed_vec_width_for_dtype(source.dtype)
        block_specs = {item.block_id: item for item in spec.block_sizes}
        column_fragment = block_specs[column_block_id]._fragment(spec)
        reduced_fragment = block_specs[reduced_block_id]._fragment(spec)
        column_extent = next_power_of_2(max(1, block_specs[column_block_id].size_hint))
        whole = next_power_of_2(max(1, block_specs[reduced_block_id].size_hint))
        splits = {
            item.block_id: 1
            for item in spec.block_sizes
            if item.block_id not in (column_block_id, reduced_block_id)
        }
        seeds: list[Config] = []
        for column_threads, fixed_threads, chunk_rows in shapes:
            columns = column_threads * vec
            rows = min(chunk_rows or whole, whole, reduced_fragment.high)
            row_threads = (
                _column_row_threads(min(128, 512 // column_threads), rows)
                if fixed_threads is None
                else fixed_threads
            )
            if not (
                columns <= column_extent
                and column_fragment.low <= columns <= column_fragment.high
                and reduced_fragment.low <= rows
                and rows >= row_threads
            ):
                continue
            seeds.append(
                cls._seed(
                    spec,
                    column_block_id,
                    reduced_block_id,
                    vec,
                    {
                        **splits,
                        **(blocks or {}),
                        column_block_id: columns,
                        reduced_block_id: rows,
                    },
                    {
                        **splits,
                        column_block_id: column_threads,
                        reduced_block_id: row_threads,
                    },
                    **knobs,
                )
            )
        return seeds

    @classmethod
    def _match(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, int, torch.Tensor] | None:
        raise NotImplementedError

    @staticmethod
    def _lane_knobs(spec: ConfigSpec, block_ids: Sequence[int]) -> bool:
        """Every block of ``block_ids`` has threads, a vector width and a lane
        layout the seeds can set."""
        return all(
            set(block_ids).issubset(sequence.valid_block_ids())
            for sequence in (
                spec.num_threads,
                spec.cute_vector_widths,
                spec.cute_lane_layouts,
            )
        )

    @classmethod
    def _seed_vec(
        cls, env: CompileEnvironment, column_block_id: int, source: torch.Tensor
    ) -> int | None:
        """Widest power-of-two vector width (at least 2, up to 16 bytes) that
        divides both the column tile's extent and ``source``'s non-last strides;
        None when no aligned vector width of 2 or more divides them."""
        vec = _cute_tile_seed_vec_width_for_dtype(source.dtype)
        while vec >= 2:
            if env.specialized_multiple(
                env.block_sizes[column_block_id].numel, vec
            ) and all(
                env.specialized_multiple(source.stride(dim), vec)
                for dim in range(source.ndim - 1)
            ):
                return vec
            vec //= 2
        return None

    @classmethod
    def _plan(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, int, torch.Tensor] | None:
        """The match when sinking can fire for this binding
        (``_packets_align``)."""
        match = cls._match(env, device_ir)
        if match is None:
            return None
        column_block_id, _reduced_block_id, source = match
        aligned = cls._packets_align(env, device_ir, column_block_id, source)
        return match if aligned else None

    @classmethod
    def _packets_align(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        column_block_id: int,
        source: torch.Tensor,
    ) -> bool:
        """Whether the column tile's extent and ``source``'s other strides
        are multiples of an aligned vector width of at least two elements
        (``_seed_vec``) that the seeds take: 16 bytes, or a narrower one
        where the kernel's loops are light."""
        full_vec = _cute_tile_seed_vec_width_for_dtype(source.dtype)
        vec = cls._seed_vec(env, column_block_id, source)
        if vec is None:
            return False
        # Sub-16B seeds multiply column threads and divide row threads by
        # full_vec // vec under cute_vloop_sink=True.  Multi-accumulator
        # carried reductions (e.g. 5-state Welford var_mean) suffer higher
        # register and combine pressure under that narrower row layout, so
        # keep sub-16B seeds for light (<= 2 carried state) reduction loops.
        return not (
            vec < full_vec
            and max(
                (
                    len(graph_info.graph.find_nodes(op="placeholder"))
                    for graph_info in device_ir.graphs
                ),
                default=0,
            )
            > 2
        )

    @staticmethod
    def _seed(
        spec: ConfigSpec,
        column_block_id: int,
        reduced_block_id: int,
        vec: int,
        block_sizes: dict[int, int],
        num_threads: dict[int, int],
        **knobs: object,
    ) -> Config:
        """A coalesced seed: ``block_sizes`` and ``num_threads`` by block id,
        the vector width ``vec`` on the column block, a strided lane layout on
        the reduced one, ``cute_vloop_sink`` and the row lane loop unrolled
        ``LANE_UNROLL`` deep, and the other ``knobs``."""
        return Config.from_dict(
            {
                "block_sizes": _seq_config_list(spec.block_sizes, block_sizes),
                "num_threads": _seq_config_list(spec.num_threads, num_threads),
                "cute_vector_widths": _seq_config_list(
                    spec.cute_vector_widths, {column_block_id: vec}
                ),
                "cute_lane_layouts": _seq_config_list(
                    spec.cute_lane_layouts, {reduced_block_id: "strided"}
                ),
                "cute_vloop_sink": True,
                "cute_lane_unroll": _CuteColumnSeedHeuristic.LANE_UNROLL,
                **knobs,
            }
        )

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        match = cls._match(env, device_ir)
        if match is None:
            # Nothing this binding's metadata could add would let a seed fire,
            # so this hook adds no facts.  Other heuristics (the resident
            # sequence and bounded loop cache seeds) may still key the same
            # binding on its exact input metadata.
            return frozenset()
        column_block_id, _reduced_block_id, source = match
        # Static extents and strides prove the vector layout by themselves;
        # only dynamic ones need this binding's exact metadata.
        if isinstance(env.block_sizes[column_block_id].size, torch.SymInt) or any(
            isinstance(source.stride(dim), torch.SymInt) for dim in range(source.ndim)
        ):
            return frozenset({"input_tensor_metadata"})
        return frozenset()

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return bool(cls.get_seed_configs(env, device_ir))

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None


class CuteColumnReductionHeuristic(_CuteColumnSeedHeuristic):
    """Coalesced seeds for a reduction over a serial tile axis whose other
    axis is the grid (a column sum: ``acc += sum(x[tile_m, tile_n], dim=0)``).

    The autotuner's natural winner for this shape puts the threads along the
    reduced rows (uncoalesced 2-byte loads), and the coalesced layouts that
    exist in the space (lanes and the vector along the contiguous grid axis)
    only pay off together with ``cute_vloop_sink``, which interchanges the
    grid axis' constexpr vector loop into the row loops so each thread issues
    one 8- or 16-byte vector load per row.  Seed that layout: a few threads
    along the contiguous grid axis owning one vector each (32-64 contiguous
    bytes per row per CTA for wide grids, plus 16- and 8-byte tiles when the
    narrowest 2 * vec tile under-fills the device's SMs), the remaining
    threads along the reduced axis with a strided lane layout, the whole
    reduced extent per CTA, sinking on and the row lane loop unrolled.
    Sinking and the unroll depth become searchable knobs once seeded.
    """

    name = "cute_column_reduction"
    priority = 46
    CACHE_SPECIALIZATION_FACTS: ClassVar[
        frozenset[CompilerHeuristicSpecializationFact]
    ] = frozenset({"device_num_sm", "input_tensor_metadata"})

    @classmethod
    def _match(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, int, torch.Tensor] | None:
        """``(grid_block_id, reduced_block_id, source)`` when the kernel's
        single grid loop tiles one zero-origin axis, its single device loop
        reduces ``[reduced, grid]`` tiles, and that loop loads a rank >= 2
        16/32-bit input ``source`` (preferring the reduction's direct 2-D
        source modulo casts, then falling back to the first qualifying stride-1
        rank >= 2 load for transformed or higher-rank inputs): what sinking
        needs independently of this binding's extents and strides (``_plan``
        checks those)."""
        spec = env.config_spec
        nest = _device_loop_reduction(env, device_ir)
        if nest is None or len(nest[0]) != 1:
            return None
        (grid_block_id,), reduced_block_id, calls = nest
        if grid_block_id in device_ir.noncanonical_task_origin_block_ids:
            # ``hl.tile(8, n)``: the chunks are not V-aligned and the column
            # mask differs per element, so no load can be widened.
            return None
        if not cls._lane_knobs(spec, (grid_block_id, reduced_block_id)):
            return None
        grid_symbol = _symint_sympy_expr(env.block_sizes[grid_block_id].var)
        reduced_symbol = _symint_sympy_expr(env.block_sizes[reduced_block_id].var)
        reduces_rows = False
        fallback: tuple[int, int, torch.Tensor] | None = None
        for node in calls:
            if node.target is language_load:
                if fallback is not None:
                    continue
                tensor, subscript = _load_operands(node)
                loaded = _shape_exprs(node.meta.get("val"))
                if not (
                    tensor is not None
                    and tensor.ndim >= 2
                    and tensor.dtype in cls.SEED_DTYPES
                    and isinstance(subscript, (list, tuple))
                    and len(subscript) == tensor.ndim
                    and isinstance(subscript[-1], torch.fx.Node)
                    and loaded is not None
                    and reduced_symbol in loaded
                ):
                    continue
                column = subscript[-1].meta.get("val")
                stride = tensor.stride(-1)
                if (
                    isinstance(column, torch.SymInt)
                    and isinstance(stride, int)
                    and stride == 1
                    and _symint_sympy_expr(column) == grid_symbol
                ):
                    fallback = (grid_block_id, reduced_block_id, tensor)
                continue
            # The sum over the ``[reduced, grid]`` tile's rows.
            if _reduced_sizes(node, reduced_symbol) != [reduced_symbol, grid_symbol]:
                continue
            reduces_rows = True
            source = cast("Node", node.args[0])
            while (
                source.op == "call_function"
                and getattr(source.target, "__name__", "").startswith(
                    "convert_element_type"
                )
                and isinstance(source.args[0], torch.fx.Node)
            ):
                source = source.args[0]
            loaded_val = source.meta.get("val")
            direct_tensor, _ = _load_operands(source)
            if (
                source.target is language_load
                and isinstance(loaded_val, torch.Tensor)
                and loaded_val.dtype in cls.SEED_DTYPES
                and direct_tensor is not None
                and direct_tensor.ndim == 2
                and isinstance(direct_tensor.stride(1), int)
                and direct_tensor.stride(1) == 1
            ):
                return grid_block_id, reduced_block_id, direct_tensor
        return fallback if reduces_rows else None

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        """The shared hook's facts and, for every kernel ``_match`` takes,
        the SM count.

        The count adds the 16- and 8-byte tiles (``get_seed_configs``), and
        ``CACHE_SPECIALIZATION_FACTS`` keys only a binding the heuristic
        fired for.  Where none of the four measured shapes fits (a column
        block capped below their columns), the count decides whether the
        heuristic fires at all: 1920 bf16 columns under blocks of at most 8
        get the 8-column tile on 132 SMs, which their 120 tiles of 16
        columns would leave idle, and no seed on 114.  A binding made where
        it did not fire would otherwise serve a device of the same
        capability where it does.

        So this returns the count wherever the kernel has the structure,
        for more kernels than the count decides for.  The seeds' own gates
        are not asked: ``_plan``'s alignment of a dynamic extent is proven
        only once the metadata fact this hook returns is registered.  With
        the heuristics disabled nothing seeds, and the count is not
        returned.
        """
        facts = super().register_facts(env, device_ir)
        if (
            env.settings.disable_autotuner_heuristics
            or cls._match(env, device_ir) is None
        ):
            return facts
        sm_count: frozenset[CompilerHeuristicSpecializationFact] = frozenset(
            {"device_num_sm"}
        )
        return facts | sm_count

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        plan = cls._plan(env, device_ir)
        if plan is None:
            return []
        grid_block_id, reduced_block_id, source = plan
        spec = env.config_spec
        full_vec = _cute_tile_seed_vec_width_for_dtype(source.dtype)
        vec = cls._seed_vec(env, grid_block_id, source)
        if vec is None:
            return []
        scale = full_vec // vec
        block_specs = {item.block_id: item for item in spec.block_sizes}
        grid_fragment = block_specs[grid_block_id]._fragment(spec)
        reduced_fragment = block_specs[reduced_block_id]._fragment(spec)
        grid_hint = max(1, block_specs[grid_block_id].size_hint)
        reduced_hint = max(1, block_specs[reduced_block_id].size_hint)
        # The whole reduced extent per CTA (one serial trip), capped by the
        # fragment so the seed stays reachable for very tall inputs.
        rows = min(1 << (reduced_hint - 1).bit_length(), reduced_fragment.high)
        seeds: list[Config] = []
        # (threads along the grid axis, CTA threads, vector divisor): 2 x V
        # elements per row per CTA is one 32-byte sector for a 16-byte
        # vector.  The half-width vector (four grid threads owning 8-byte
        # vectors, 128 row threads) keeps that sector with twice the rows in
        # flight per CTA and was the measured best at 1024^2 and 4096^2.
        shapes: list[tuple[int, int, int]] = [
            (2, 512, 1),
            (4, 512, 1),
            (2, 256, 1),
            (4, 512, 2),
        ]
        # When the narrowest 2 * vec column tile leaves SMs idle (e.g. a 256-
        # or 512-column float32 sum on a 152-SM GPU gives 32 or 64 CTAs at 8
        # columns per CTA), also seed one-packet (2 x vec/2) and half-packet
        # (1 x vec/2) column tiles so CTAs fill the GPU with 8-byte vectors.
        num_sm = _device_num_sm(env)
        if num_sm is not None and num_sm > 0 and grid_hint // (2 * full_vec) < num_sm:
            shapes.append((2, 256, 2))
            if grid_hint // full_vec < num_sm:
                shapes.append((1, 256, 2))
        for base_grid_threads, cta_threads, vec_divisor in shapes:
            seed_vec = vec // vec_divisor
            if seed_vec < 2:
                continue
            grid_threads = base_grid_threads * scale
            columns = grid_threads * seed_vec
            row_threads = _column_row_threads(cta_threads // grid_threads, rows)
            while row_threads > rows and row_threads > 1:
                row_threads //= 2
            if not (
                grid_fragment.low <= columns <= grid_fragment.high
                and reduced_fragment.low <= rows <= reduced_fragment.high
                and row_threads >= 1
                and rows % row_threads == 0
                and grid_threads * row_threads >= 32
            ):
                continue
            seeds.append(
                cls._seed(
                    spec,
                    grid_block_id,
                    reduced_block_id,
                    seed_vec,
                    {reduced_block_id: rows, grid_block_id: columns},
                    {reduced_block_id: row_threads, grid_block_id: grid_threads},
                    # The launch overlaps the output's zero fill (and the
                    # default release lets the next kernel launch early).
                    cute_pdl=True,
                    **{CUTE_PDL_SPREAD_KEY: True},
                )
            )
        return dedupe_configs(seeds)


class _SplitColumnLoad(NamedTuple):
    """What ``CuteSplitColumnReductionHeuristic`` reads off a row loop: its
    ``_match`` triple, whether the other grid axes select the rows the
    matched load reads (``_column_load``), and whether the loop loads an fp64
    tensor, which no packet load takes, by the column tile."""

    column_block_id: int
    reduced_block_id: int
    source: torch.Tensor
    rows_of_their_own: bool
    fp64_columns: bool = False


class CuteSplitColumnReductionHeuristic(_CuteColumnSeedHeuristic):
    """Coalesced seeds for a split column reduction: a grid of split blocks
    and a contiguous column tile whose serial device loop walks each split's
    rows of a ``[rows, C]`` input (Inductor's looped split reductions, the
    BatchNorm backward sums and Welford partials of channels-last
    activations)::

        for tile_s, tile_c in hl.tile([splits, C]):
            for tile_r in hl.tile(rows_per_split):
                row = tile_s.index[:, None] * rows_per_split + tile_r.index[None, :]
                acc = acc + torch.sum(f(hl.load(x, [row, tile_c])), dim=1)

    The column sum of ``CuteColumnReductionHeuristic`` (which takes only a
    one-axis grid) with split axes beside the column tile.  Without a seed
    the search starts from scalar layouts (a 2-byte load per element), and
    the coalesced one needs the column tile's vector width, its threads on
    the lowest lanes, the rest along the rows and ``cute_vloop_sink``
    together.  Seed it with one split per CTA: warp-sized CTAs that walk the
    split in chunks, and the column heuristic's whole split per chunk (one
    cross-warp combine per CTA).  The match takes any such loop nest, so
    batched column sums (``x[tile_b, tile_r, tile_c]`` summed over the rows)
    and broadcast-sum contractions (``torch.sum(a[tm, tk][:, :, None] *
    b[tk, tn][None, :, :], dim=1)``) get these seeds too; seeds only add
    configs.
    More seeds follow those three where their own gates fire: two splits
    per thread on a grid that keeps ``TWO_SPLIT_MIN_CTAS`` CTAs
    (``get_seed_configs``); for a loop that evaluates erf or tanh (a GELU
    backward fused into the split's first kernel), half-width packets with
    packed fp32 math (``_polynomial_seed``); and for a loop with a tensor along
    another grid axis than the columns, threads on that axis too
    (``_transposed_seeds``), its own grid order, and one sum over the row
    threads behind the loop wherever it carries a tile sum.  The paragraphs
    below are about the first three.
    The next two keep the forms they were measured in (on
    GB300): the default grid order, their packets, and for the combine the
    two-split seed's per chunk (its CTA is two warps) and the polynomial
    seed's own ``cute_defer_tile_reduce``, which it sets wherever the row
    loop carries a tile sum.  None of the conversions below was measured on
    either.  Nor was any on the three as a column tile one packet wide takes
    them, which holds none of them as they stand: their column threads
    folded into the row threads (``_folded_shapes``, measured on GB300 with
    the combine per chunk and the packets); nor on the three at packets
    narrower than 16 bytes, which a light loop takes where no wider vector
    divides its column extent and row strides (``_seed_vec``), on two or
    four times the column threads: a chunked shape's row threads are
    divided by as much, and the whole-split shape's are counted again for
    its column threads (``_shape_seeds``: 512 threads a CTA at most, and a
    warp of row threads at least, so a short split can keep the count it
    has at 16-byte packets).  Those seeds stay in those forms, and the
    conversions below are of the three unfolded, at 16-byte packets.

    A chunked seed reduces every carried sum across its warp after each
    chunk, once per vector lane of the column tile: a split of 2384 rows
    with two sums over 8 lanes runs 304 shuffle reductions where the 16
    after the row loop give the same sums in another order.  So the first
    chunked seed combines once, after the loop (``cute_defer_tile_reduce``),
    where the pass can move the loop's reductions (carried fp32 or fp64
    sums, ``cute_carried_tile_sum_blocks``), has combines to save
    (``walks_a_deferrable_tile_sum``: several chunks, several row threads
    with several rows of a chunk each) and the split's extent is static;
    other row loops keep the shuffle combine per chunk.  A split of a
    runtime extent (dynamic rows, a bound passed in) is among them for want
    of a measurement, not of a pass that defers it: its row loop can run no
    chunk, and the pass keeps that loop's carry by a test of the bounds
    ahead of the loop and a select on each carried add
    (``defer_tile_reductions``), code that the static splits measured below
    do not have.  The deferred form is a candidate there all the same.  A
    pattern search (the default search is one) times the knob's witnesses
    in its first population; they read a runtime extent as several chunks,
    the reading the gate could take once such a split is measured.
    ``HeuristicSearch`` starts from the seeds alone and comes to the form
    only where its budget reaches its walk of the knob.

    Measured on B200, the seed beside its per-chunk form in one process
    (us): the BatchNorm backward sums of 2384-row splits
    (sum_sum_643db2887a01) 131.1 -> 114.7, the fp64 Welford partials of
    680-row splits (var_mean_mean_e790938418f4) 78.3 -> 73.1, and the two
    column sums of 886-row splits over 768 columns
    (sum_sum_sum_db49054473fe), whose readings repeat to 4%, 231 -> 219 and
    68.4 -> 63.6.

    The 4 x 8 thread seed keeps its combine per chunk, though the deferred
    one is as fast or faster there too (209.9 -> 180.3, 90.1 -> 71.5, 183
    -> 180 and 55.2 -> 54.5 us on the same kernels).  Deferred, it reads
    level with the first seed on the Welford partials (71.5 against 73.1
    us), a staged search then starts from it, and with 100 configs that
    search ended at 62.7 and 54.5 us where the one that starts from the
    first seed ended at 48.6: the column-first grid order that took the
    first seed's 16-column tiles from 63.5 to 57.3 us left the 32-column
    ones at 63.5.  The whole-split seed combines once per CTA as it is;
    where its chunk is clamped below the split its row tile spans several
    warps, whose combine is a round through shared memory, and it stays per
    chunk (not measured).

    A grid of more CTAs than the device holds at once is worked through in
    the order of its CTA index, so the grid order says which CTAs run
    together.  In the default order (the split axis fastest) they are the
    same column windows of every split (8 of the 9 on the Welford partials'
    first seed, 24 of the 96 on the 768-column sums'): the launch walks the
    whole input once per group of windows, a slice of every row at a time.
    With the column tile fastest they are every column tile of a contiguous
    range of splits, whole rows of one stretch of the input.  A seed takes
    that order (``loop_orders``) where its grid outnumbers the CTAs the SMs
    hold by their thread and CTA limits (``_outnumbers_resident_ctas``), a
    row spans several of its column tiles and the splits read rows of their
    own (``_column_load``).

    Measured on B200 (148 SMs, which hold 4736 one-warp CTAs by those
    limits and 592 of the whole-split seed's 512 threads), a seed beside its
    default order in one process (us; the warp counts are grids of one-warp
    CTAs): the Welford partials (591 splits of 144 columns) 73.4 -> 63.6 on
    the first seed's 5319 warps and 135.5 -> 119.2 on the whole-split
    seed's 2955 CTAs; the two column sums over 768 columns (198 splits)
    242.5 -> 181.3, 174.9 -> 159.4 and 186.2 -> 146.0 on the three seeds of
    one, 74.4 -> 53.2, 61.6 -> 53.2 and 64.5 -> 51.6 on those of the
    other.  Below the limits the order changes nothing: 71.6
    and 71.6 on the Welford partials' 2955 warps of 32 columns (deferred),
    115.6 and 114.8 on the BatchNorm backward sums' 2384 warps (two tiles a
    row).  Just above them the whole gain is there: the 64.5 -> 51.6 above
    is a grid of 4752 warps, and 8-column tiles, which make the BatchNorm
    backward sums 4768 warps, go from 189.5 to 132.0.  The limits are an
    upper bound on what is resident (registers can leave an SM fewer CTAs),
    and the 16 or 32 CTAs they leave outside a first wave do not account
    for 20 to 30%: the gate is the measured boundary, and what the order
    saves (DRAM pages, TLB reach, L2 residency) was not isolated.  The 90
    CTAs of the second-level Welford combine (five splits) read 5.2 in the
    default order and 6.2 column first; a row of one column tile maps CTAs
    to tiles the same way in both orders.

    On a grid of fewer CTAs than SMs the time follows the CTA count.  That
    second-level combine (144 columns, 119 rows a split: three fp64
    partials and their fp32 weights) loads every value alone, since no
    packet load takes fp64 and its fp64 pivot keeps the sink from firing: a
    thread walks its rows once per lane.  Measured on B200 in one process
    (us; it reads the first seed at 5.7 where the one above read 5.2): that
    seed's warp (2 column threads over 16 row threads) on 8, 4 and 2
    columns, which is 90, 180 and 360 CTAs, reads 5.7, 4.4 and 3.5, where
    a full search's config reads 2.7.  The lanes are not what costs: at one
    CTA count, a warp with column threads in their place (and that many
    fewer row threads) reads 8.9 against 5.7 at 90 CTAs and 6.9 against 4.4
    at 180.  So where the row loop loads an fp64 tensor by the column tile
    (``fp64_columns``) and a seed's grid leaves SMs idle, the seed keeps
    its thread layout with one column per column thread, up to the packet
    width times the CTAs (a last, partial column tile adds fewer): 5.7 ->
    3.5, 6.5 -> 5.2 and 13.2 -> 6.9 on that kernel's seeds (90 -> 360, 45
    -> 180 and 45 -> 180 CTAs).  With the lanes sunk (the pivot's fragment
    typed, which is not in the tree) the first seed read 7.5 against 3.2
    for its one-column form.  A grid that fills the SMs keeps its packets,
    and so does a row loop without an fp64 load, whose sunk lanes are
    16-byte loads the trade would give up: the one-column form was
    measured on neither, nor beside a load of another dtype that takes no
    packet (int64).

    A one-column seed keeps ``cute_vloop_sink`` on, as every seed here
    does.  It has no vector loop for the knob to sink, and the knob alone
    never changes the code (``VloopSinkNotApplied``), but on these kernels
    the search opens the knob where a compiler seed sets it: seeds that
    turned it off would close it at the extents where the SM count
    converts every seed, and the search space (``structural_fingerprint``)
    would differ from that of an extent where one seed keeps its packets.
    """

    name = "cute_split_column_reduction"
    priority = 99
    # The fewest CTAs a grid of two splits per CTA keeps for the two-split
    # seed: several per SM of a B200 or GB300.
    TWO_SPLIT_MIN_CTAS = 1024
    # The seeds' grid order (``_outnumbers_resident_ctas``) and whether a
    # seed's grid leaves SMs idle depend on the SM count as well.
    CACHE_SPECIALIZATION_FACTS = frozenset({"input_tensor_metadata", "device_num_sm"})

    @staticmethod
    def _folded_shapes(
        spec: ConfigSpec,
        plan: tuple[int, int, torch.Tensor],
        shapes: tuple[tuple[int, int | None, int | None], ...],
        vec: int | None = None,
    ) -> tuple[tuple[int, int | None, int | None], ...]:
        """``shapes`` for ``_shape_seeds`` with, where ``plan``'s column tile
        is narrower than every shape's packets but a packet wide or
        more, the column threads each shape has no columns for folded into
        its row threads: a fixed row thread count multiplied by the fold,
        which keeps the CTA's threads, and a computed one (None) left to be
        computed for the folded shape.  The channels-last BatchNorm backward
        sums of GhostNet over 8 bf16 channels, one 16-byte packet per row,
        whose first kernel otherwise starts its search from no seed.  On GB300
        (``[16384, 392, 8]`` splits, trace timer), its search picked 8 x 8 x 8
        threads over 4- and 2-element packets, 82.4 us; folded, ``(2, 16,
        128)`` becomes one column thread over 32 row threads, 63.7 us, and
        ``(4, None, None)`` one over 128 row threads, 70.8 us (stock
        Inductor's kernel, 60.1 us warm)."""
        column_block_id, _, source = plan
        if vec is None:
            vec = _cute_tile_seed_vec_width_for_dtype(source.dtype)
        column = spec.block_sizes.block_id_lookup(column_block_id)
        fit = next_power_of_2(max(1, column.size_hint)) // vec
        if not fit or any(threads <= fit for threads, _, _ in shapes):
            return shapes
        return tuple(
            (fit, None if row_threads is None else row_threads * (threads // fit), rows)
            for threads, row_threads, rows in shapes
        )

    @classmethod
    def _match(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, int, torch.Tensor] | None:
        """``(column_block_id, reduced_block_id, source)`` when the kernel's
        single grid loop tiles two or more axes, its single device loop
        reduces the rows of tiles that span every grid axis, and that loop
        loads the 16/32-bit input ``source`` with the zero-origin column tile
        as the last, stride-1 index."""
        load = cls._column_load(env, device_ir)
        return None if load is None else load[:3]

    @classmethod
    def _column_load(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> _SplitColumnLoad | None:
        """``_match``'s triple and whether the other grid axes select the
        rows the matched load reads (``rows_of_their_own``): an index before
        the column tile is the tile of another grid axis (``x[tile_b,
        tile_r, tile_c]``) or a tensor computed from one (``row =
        tile_s.index[:, None] * rows_per_split + tile_r.index[None, :]``),
        on a dim of ``source`` that is not expanded: every index of a
        stride-0 dim reads the same rows.  The ``b[tk, tn]`` of a
        broadcast-sum contraction reads the same rows in every CTA of a
        column tile.  ``fp64_columns`` says that a load of the loop, which
        is never the matched one, reads an fp64 tensor with the column tile
        among its indices."""
        spec = env.config_spec
        nest = _device_loop_reduction(env, device_ir)
        if nest is None or len(nest[0]) < 2:
            return None
        grid_blocks, reduced_block_id, calls = nest
        if not cls._lane_knobs(spec, (*grid_blocks, reduced_block_id)):
            return None
        grid_symbols = {
            _symint_sympy_expr(env.block_sizes[block_id].var): block_id
            for block_id in grid_blocks
        }
        reduced_symbol = _symint_sympy_expr(env.block_sizes[reduced_block_id].var)
        reduces_rows = False
        match: _SplitColumnLoad | None = None
        # The tiles that index an fp64 tensor, which no packet load takes.
        fp64_tiles: set[sympy.Expr] = set()
        for node in calls:
            if node.target is language_load:
                tensor, subscript = _load_operands(node)
                if (
                    tensor is not None
                    and tensor.dtype == torch.float64
                    and isinstance(subscript, (list, tuple))
                ):
                    fp64_tiles.update(
                        _symint_sympy_expr(value)
                        for index in subscript
                        if isinstance(index, Node)
                        and isinstance(value := index.meta.get("val"), torch.SymInt)
                    )
                # The first such load sets the seeds' vector width and the
                # strides ``_plan`` checks, whether or not it feeds the row
                # reduction directly: the reduction may see the loaded rows
                # through any ``f(...)`` (a mask, a convert, a product with
                # another load).  A kernel that mixes load dtypes is seeded for
                # the first; seeds only add configs.
                if match is not None:
                    continue
                loaded = _shape_exprs(node.meta.get("val"))
                if not (
                    tensor is not None
                    and tensor.ndim >= 2
                    and tensor.dtype in cls.SEED_DTYPES
                    and isinstance(subscript, (list, tuple))
                    and len(subscript) == tensor.ndim
                    and isinstance(subscript[-1], torch.fx.Node)
                    and loaded is not None
                    and reduced_symbol in loaded
                ):
                    continue
                column = subscript[-1].meta.get("val")
                stride = tensor.stride(-1)
                if not (
                    isinstance(column, torch.SymInt)
                    and isinstance(stride, int)
                    and stride == 1
                ):
                    continue
                column_block_id = grid_symbols.get(_symint_sympy_expr(column))
                if (
                    column_block_id is not None
                    and column_block_id
                    not in device_ir.noncanonical_task_origin_block_ids
                ):
                    splits = {
                        symbol
                        for symbol, block_id in grid_symbols.items()
                        if block_id != column_block_id
                    }
                    rows = [
                        index.meta.get("val")
                        for index, stride in zip(
                            subscript[:-1], tensor.stride()[:-1], strict=True
                        )
                        if isinstance(index, torch.fx.Node)
                        and not (isinstance(stride, int) and stride == 0)
                    ]
                    match = _SplitColumnLoad(
                        column_block_id,
                        reduced_block_id,
                        tensor,
                        any(
                            _symint_sympy_expr(row) in splits
                            if isinstance(row, torch.SymInt)
                            else not splits.isdisjoint(_shape_exprs(row) or ())
                            for row in rows
                        ),
                    )
                continue
            sizes = _reduced_sizes(node, reduced_symbol)
            if (
                sizes is not None
                and len(sizes) == len(grid_blocks) + 1
                and set(sizes) - {reduced_symbol} == set(grid_symbols)
            ):
                reduces_rows = True
        if match is None or not reduces_rows:
            return None
        column_symbol = _symint_sympy_expr(env.block_sizes[match.column_block_id].var)
        return match._replace(fp64_columns=column_symbol in fp64_tiles)

    @staticmethod
    def _column_first_orders(
        env: CompileEnvironment, column_block_id: int
    ) -> list[object] | None:
        """``loop_orders`` with the column tile the fastest axis of its
        grid: consecutive CTAs are a split's column tiles, where the default
        runs through the splits of one column tile.  The other axes follow
        from the last to the first, the order of a row-major input whose
        subscript lists them as the grid does (``x[tile_b, tile_s, tile_r,
        tile_c]``): the CTAs of one batch stay together."""
        spec = env.config_spec
        if not spec.supports_config_key("loop_orders"):
            return None
        for item in spec.loop_orders:
            if column_block_id in item.block_ids and len(item.block_ids) > 1:
                column = item.block_ids.index(column_block_id)
                order = [
                    column,
                    *(
                        axis
                        for axis in reversed(range(len(item.block_ids)))
                        if axis != column
                    ),
                ]
                return _seq_config_list(spec.loop_orders, {item.block_id: order})
        return None

    @staticmethod
    def _outnumbers_resident_ctas(num_sm: int, ctas: int, threads: int) -> bool:
        """Whether a grid of ``ctas`` CTAs of ``threads`` threads is more
        than ``num_sm`` SMs hold at once by ``resident_ctas_per_sm``: 32
        CTAs and 2048 threads an SM, the limits of the sm_90 and sm_100
        parts as constants (not read from the device, which the bound
        kernel's key names by its SM count alone).  That is an upper bound
        on what is resident: sm_120 parts hold 24 CTAs and 1536 threads an
        SM, and registers and shared memory can leave fewer.  False where
        the SM count is unknown (0)."""
        return 0 < num_sm * resident_ctas_per_sm(threads, 0) < ctas

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        load = cls._column_load(env, device_ir)
        if load is None or not cls._packets_align(
            env, device_ir, load.column_block_id, load.source
        ):
            return []
        # The triple ``_plan`` returns: the match, whose packets align.
        plan = load[:3]
        column_block_id, reduced_block_id, source = plan
        spec = env.config_spec
        full_vec = _cute_tile_seed_vec_width_for_dtype(source.dtype)
        vec = cls._seed_vec(env, column_block_id, source)
        if vec is None:
            return []
        scale = full_vec // vec
        # 0 where the device has no SM count: no gate below fires.
        num_sm = _device_num_sm(env) or 0
        block_specs = {item.block_id: item for item in spec.block_sizes}
        column_fragment = block_specs[column_block_id]._fragment(spec)
        reduced_fragment = block_specs[reduced_block_id]._fragment(spec)
        column_hint = max(1, block_specs[column_block_id].size_hint)
        column_extent = next_power_of_2(column_hint)
        whole = next_power_of_2(max(1, block_specs[reduced_block_id].size_hint))
        splits = {
            item.block_id: 1
            for item in spec.block_sizes
            if item.block_id not in (column_block_id, reduced_block_id)
        }
        # The seeds' grids: one CTA per split tile and column tile.  A split
        # tile is one split, or the larger minimum the kernel registered for
        # its block size, which normalization raises the seeds' 1 to.
        split_ctas = math.prod(
            -(-max(1, item.size_hint) // item.min_size)
            for item in (block_specs[block_id] for block_id in splits)
        )
        column_first = (
            cls._column_first_orders(env, column_block_id)
            if load.rows_of_their_own
            else None
        )
        # (column threads, row threads, rows per chunk, whether a chunked
        # seed combines once after the row loop), measured on B200 for
        # the bf16 BatchNorm backward sums of 2384-row splits over 32 channels
        # (sum_sum_643db2887a01) and the Welford partials of 680-row splits
        # over 144 channels (var_mean_mean_e790938418f4).  A warp per CTA, two
        # column threads over 16 row threads taking 8 rows each per chunk, was
        # best on both (129 and 63 us, against 71 us for Helion-Triton on the
        # second); the column heuristic's whole split per chunk with 4 x 128
        # threads came second on the first (139 us) and 4 x 8 threads with 16
        # rows each on the second (65 us).  ``None`` is that whole split per
        # chunk, its 128 row threads halved (``_column_row_threads``) for the
        # rows the chunk gets once clamped.  (Those readings are of the
        # per-chunk combine; the class docstring has the deferred ones.)
        shapes: tuple[tuple[int, int | None, int | None, bool], ...] = (
            (2, 16, 128, True),
            (4, None, None, False),
            (4, 8, 128, False),
        )
        extent = env.block_sizes[reduced_block_id].size
        seeds: list[Config] = []
        # When the column extent or stride only divides a narrower vector
        # width (``vec < full_vec``), column threads scale up and row threads
        # scale down to keep 32-64 contiguous bytes per row per CTA.  A
        # column tile one packet wide holds none of the three and takes
        # them with their column threads folded into the row threads
        # (``_folded_shapes``).  ``_shape_seeds`` builds both, the folded
        # shapes as that form was measured and the narrower packets as the
        # rule above scales them: the loop below, whose conversions were
        # measured on no narrower packet and on no folded shape, then has no
        # shape to build (class docstring).
        unfolded = tuple(
            (
                column_threads * scale,
                None if fixed_threads is None else max(1, fixed_threads // scale),
                chunk_rows,
            )
            for column_threads, fixed_threads, chunk_rows, _deferred in shapes
        )
        folded = cls._folded_shapes(spec, plan, unfolded, vec=vec)
        if scale > 1 or folded != unfolded:
            seeds = cls._shape_seeds(spec, plan, folded, vec=vec)
            shapes = ()
        for column_threads, fixed_threads, chunk_rows, deferred in shapes:
            lanes = vec
            columns = column_threads * lanes
            rows = min(chunk_rows or whole, whole, reduced_fragment.high)
            row_threads = (
                _column_row_threads(128, rows)
                if fixed_threads is None
                else fixed_threads
            )
            if not (
                columns <= column_extent
                and column_fragment.low <= columns <= column_fragment.high
                and reduced_fragment.low <= rows
                and rows >= row_threads
            ):
                continue
            # A packet seed whose grid leaves SMs idle, beside an fp64 load:
            # the same threads on one column each, up to ``vec`` times the
            # CTAs.  It keeps ``cute_vloop_sink``, which sinks nothing
            # there, so that the knob is open to the search whichever
            # seeds are converted (class docstring).
            if (
                load.fp64_columns
                and column_threads >= column_fragment.low
                and split_ctas * -(-column_hint // columns) < num_sm
            ):
                lanes, columns = 1, column_threads
            # One warp that walks a split of static extent in several chunks:
            # its carried sums combine once, after the row loop.  A split of
            # a runtime extent keeps the combine per chunk, its deferred code
            # (which tests the loop's bounds, to keep the carry of a loop
            # that runs no chunk) not measured as a seed (class docstring).
            defers = (
                deferred
                and reduced_block_id in spec.cute_carried_tile_sum_blocks
                and column_threads * row_threads <= 32
                and 1 < row_threads < rows
                and isinstance(extent, int)
                and rows < extent
            )
            knobs: dict[str, object] = {}
            if defers:
                knobs["cute_defer_tile_reduce"] = True
            # More CTAs than are resident at once, and rows that span several
            # column tiles: the CTAs that run together take whole rows of
            # some splits (class docstring).
            column_tiles = -(-column_hint // columns)
            if (
                column_first is not None
                and column_tiles > 1
                and cls._outnumbers_resident_ctas(
                    num_sm, split_ctas * column_tiles, column_threads * row_threads
                )
            ):
                knobs["loop_orders"] = column_first
            seeds.append(
                cls._seed(
                    spec,
                    column_block_id,
                    reduced_block_id,
                    lanes,
                    {**splits, column_block_id: columns, reduced_block_id: rows},
                    {
                        **splits,
                        column_block_id: column_threads,
                        reduced_block_id: row_threads,
                    },
                    **knobs,
                )
            )
        # The two seeds below are measured forms of their own, in the default
        # grid order and with their packets: neither takes the conversions
        # of the three shapes above (class docstring).  Nor do the ones
        # behind them, one for each axis that a tensor lies along, which run
        # the CTAs in the memory order of the tensors.
        # Two splits per thread: the split axis the loop nest tiles last
        # (Inductor's split of the rows, beside the column tile) at a block
        # of 2 held as a vector of two, so that each thread walks two
        # splits' rows at once, over the 4 x 16 threads of chunks of 64
        # rows, where the grid keeps TWO_SPLIT_MIN_CTAS CTAs or more.
        # Measured on GB300 (trace timer) for the fused add, two stores and
        # channel sum of better-benchmark's sum_66751dee67d6 ([128, 8, 392,
        # 80] fp32 split sums of an H/W-swapped channels-last pair, kernel
        # 0; 2560 CTAs): 70.1 us with cute_accumulate_stores (its coverage
        # witness), 68.4 with deferred tile reduce too, where the shapes
        # above read 109.7-152.3 us with the knob and the best search
        # configs 64.3-66.0; one split per thread at the same threads 89.9
        # us, two splits at 8 row threads x 128 rows 80.9 us.  On bf16
        # split sums of 1024-3072 such CTAs it ranks second or third among
        # the seeds (sum_3a6aa9bca77f, sum_652074457206, sum_2f4a2365eba8),
        # on smaller grids it halves an already short grid (sum_4a4493837e6e's
        # 49 splits x 12 column tiles: 10.4 us, the best seed 4.8 us).
        if splits:
            inner_split = max(splits)
            ctas = math.prod(
                -(-block_specs[block_id].size_hint // tile)
                for block_id, tile in (
                    *((b, 2 if b == inner_split else 1) for b in splits),
                    (column_block_id, 4 * full_vec),
                )
            )
            split_fragment = block_specs[inner_split]._fragment(spec)
            if (
                ctas >= cls.TWO_SPLIT_MIN_CTAS
                and split_fragment.low <= 2 <= split_fragment.high
            ):
                seeds += cls._shape_seeds(
                    spec,
                    plan,
                    ((4 * scale, max(1, 16 // scale), 64),),
                    vec=vec,
                    blocks={inner_split: 2},
                    cute_vector_widths=_seq_config_list(
                        spec.cute_vector_widths,
                        {column_block_id: vec, inner_split: 2},
                    ),
                )
        polynomial = cls._polynomial_seed(env, device_ir, plan, vec=vec)
        if polynomial is not None:
            seeds.append(polynomial)
        # Behind the others, whose places in a search stay the same.
        seeds += cls._transposed_seeds(env, device_ir, plan, vec)
        return dedupe_configs(seeds)

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        """The shared hook's facts and, where a transposed tensor may give the kernel a
        seed, the SM count.  It can be the only seed of a loop of few rows, and it needs
        CTAs that fill the SMs: ``CACHE_SPECIALIZATION_FACTS`` does not reach a binding
        without a seed, which would serve a device of fewer SMs too."""
        facts = super().register_facts(env, device_ir)
        load = cls._column_load(env, device_ir)
        if (
            env.settings.disable_autotuner_heuristics
            or load is None
            or not cls._transposed_axes(env, device_ir, load.column_block_id)[0]
        ):
            return facts
        sm_count: frozenset[CompilerHeuristicSpecializationFact] = frozenset(
            {"device_num_sm"}
        )
        return facts | sm_count

    # A CTA of ``_transposed_seeds``: neighbours of the transposed tensor (of an axis with
    # the least values, or more), packets of the columns, rows of a thread, and threads at
    # most.
    TRANSPOSED_LEAST = 4
    # Loops of so many rows get one whatever the layouts are (``_transposed_axes``).
    TRANSPOSED_LOOPS = range(5, 65)
    TRANSPOSED_VALUES = 8
    TRANSPOSED_PACKETS = 4
    TRANSPOSED_ROWS = 4
    TRANSPOSED_THREADS = 256

    @staticmethod
    def _tiles_of(
        subscript: Iterable[object], rows: sympy.Expr | None = None
    ) -> list[sympy.Expr | None]:
        """The size symbol of each index of ``subscript`` that is a tile, None for a
        computed index.  An index with a value for each of ``rows`` stands for them, as
        in ``x[tile_z, tile_y, order[tile_r], tile_c]``."""

        def tile(index: object) -> sympy.Expr | None:
            value = index.meta.get("val") if isinstance(index, Node) else None
            if isinstance(value, torch.SymInt):
                return _symint_sympy_expr(value)
            return rows if rows in (_shape_exprs(value) or ()) else None

        return [tile(index) for index in subscript]

    @classmethod
    def _transposed_axes(
        cls, env: CompileEnvironment, device_ir: DeviceIR, column_block_id: int
    ) -> tuple[list[int], list[int]]:
        """The blocks of the grid axes other than the columns along which the row loop
        reads or writes consecutive elements of a tensor for each row and column
        (``x[tile_z, tile_y, tile_r, tile_c]`` of a layout with y last in memory), and
        all blocks of the grid in memory order: the one that lies innermost on average
        over the bytes of such tensors first.

        For up to 4 or over 64 rows y counts only where z lies outside of the rows, y and
        the columns in every tensor.  In ``[r, z, y, c]`` a CTA wants several values of z
        too.  With few rows, searches end there, and with many at the columns alone.  One
        that starts from the seed stays at y: over 47 random loops 1.05x, with 13 slower
        and 15 faster by over 10%.

        No axis counts where the rows or an axis have no single length: those of
        ``hl.tile(count[0])``, or of two loops of different lengths over one block."""
        nest = _device_loop_reduction(env, device_ir)
        if nest is None:
            return [], []
        grid_blocks, reduced_block_id, calls = nest
        lengths = {
            block_id: env.size_hint(size)
            for block_id in (*grid_blocks, reduced_block_id)
            if isinstance(size := env.block_sizes[block_id].size, (int, torch.SymInt))
        }
        if len(lengths) <= len(grid_blocks):
            return [], []
        grid = {
            _symint_sympy_expr(env.block_sizes[block_id].var): block_id
            for block_id in grid_blocks
        }
        rows = _symint_sympy_expr(env.block_sizes[reduced_block_id].var)
        axes: set[int] = set()
        # The axes that have another one inside of them, the rows or the columns somewhere.
        beside_inner: set[int] = set()
        # (equal ones as in ``_column_first_orders``: the columns, then the others from the
        # last to the first.  With dynamic shapes no stride is known, and all are equal.)
        depths = dict.fromkeys((column_block_id, *reversed(grid_blocks)), 0)
        for node in calls:
            if node.target not in (language_load, language_store):
                continue
            tensor, subscript = _load_operands(node)
            if (
                tensor is None
                or not isinstance(subscript, (list, tuple))
                # (``tile_s.index[:, None]`` has more)
                or len(subscript) != tensor.ndim
            ):
                continue
            # (comparing a symbolic stride would add a guard to the trace)
            strides = {
                tile: stride if isinstance(stride, int) else None
                for tile, stride in zip(
                    cls._tiles_of(subscript, rows), tensor.stride(), strict=True
                )
            }
            blocks = {block_id: strides.get(tile, 0) for tile, block_id in grid.items()}
            # A tensor without the rows or the columns (``w[tile_y]``), or one that is
            # expanded along them, is little to read.
            if 0 in (strides.get(rows, 0), blocks[column_block_id]):
                continue
            axes.update(
                block_id
                for block_id, stride in blocks.items()
                if block_id != column_block_id
                # (two or three values are few neighbours for a CTA to read)
                and lengths[block_id] >= cls.TRANSPOSED_LEAST
                and stride == 1
            )
            for axis in grid_blocks:
                outer = [
                    stride
                    for block_id, stride in blocks.items()
                    if block_id not in (axis, column_block_id)
                    and stride != 0
                    and lengths[block_id] > 1
                ]
                inner = [strides[rows], blocks[column_block_id], blocks[axis]]
                if outer and (
                    None in (*outer, *inner)
                    or min(cast("list[int]", outer)) < max(cast("list[int]", inner))
                ):
                    beside_inner.add(axis)
            # (one that lacks an axis has no place for it)
            if all(blocks.values()):
                inside_out = sorted(blocks, key=lambda block_id: blocks[block_id] or 0)
                for depth, block_id in enumerate(inside_out):
                    depths[block_id] += depth * tensor.dtype.itemsize
        if lengths[reduced_block_id] not in cls.TRANSPOSED_LOOPS:
            axes -= beside_inner
        return (
            [block_id for block_id in grid_blocks if block_id in axes],
            sorted(depths, key=lambda block_id: depths[block_id]),
        )

    @classmethod
    def _rows_may_meet(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        """Whether the row loop may write memory for two rows in an order that counts, or
        memory that another access of it reaches for this row or another one.  A thread
        runs several rows in passes, and the backend refuses that there.  It takes an update
        in place, ``x[tile] = x[tile] + 1``, a store some rows away, and one at loaded rows
        that the program does not order.  Other computed rows and atomics count as any
        row, and so does what a branch or a loop inside writes."""
        from ....device_ir import ForLoopGraphInfo
        from ....device_ir import control_flow_child_graph_ids
        from ...store_order import unordered_stores

        nest = _device_loop_reduction(env, device_ir)
        if nest is None:
            return True
        _grid_blocks, reduced_block_id, calls = nest
        row = _symint_sympy_expr(env.block_sizes[reduced_block_id].var)
        tensors: dict[str, torch.Tensor] = {}
        # The memory that writes at a loaded index reach, by the graph of their loop.  (Two
        # loops over one registered block are two graphs.)
        placed: dict[torch.fx.Graph, set[int]] = {}

        def nested(nodes: Iterable[Node]) -> Iterator[Node]:
            """``nodes``, and those of the branches and loops that they run."""
            for node in nodes:
                yield node
                for graph_id in control_flow_child_graph_ids(node):
                    yield from nested(device_ir.graphs[graph_id].graph.nodes)

        def unshifted(index: object) -> object:
            """The tile of ``tile.index + 1``, else ``index``."""
            shifted = match_cute_shifted_tile_index(index)
            return index if shifted is None else shifted[0].args[0]

        # Whether each access writes, its tensor, and its subscript where it meets each row
        # once.  (``tile_r.index % 2`` can meet one twice, and a tensor that is expanded
        # along the rows has one for all.)
        accesses: list[tuple[bool, str, object]] = []
        # Whether a load reads what the pointers of a stack tensor point to: any tensor.
        anywhere = False
        loops = {node.graph for node in calls}
        for node in nested(calls):
            write = memory_write_target(node) is not None
            if not write and node.target is not language_load:
                continue
            tensor, subscript = node.args[:2]
            if not isinstance(tensor, Node) or tensor.target is not _host_tensor:
                if write:
                    return True
                # (``tile_r.index[None, :]`` is a load too, but reads no memory)
                anywhere |= reaches_through_pointers(tensor)
                continue
            if write and node.graph not in loops:
                return True
            name = cast("str", tensor.args[0])
            tensors[name] = tensor.meta["val"]
            # (a None in a subscript stands for no dim; a missing row counts as one for all)
            dims = [
                unshifted(at)
                for at in cast("list[object]", subscript)
                if at is not None
            ]
            strides = zip(cls._tiles_of(dims), tensors[name].stride(), strict=False)
            stride = dict(strides).get(row, 0)
            # (comparing a symbolic stride would add a guard to the trace)
            once = node.target in (language_load, language_store) and not (
                isinstance(stride, int) and stride == 0
            )
            if write and not once:
                if not any(
                    isinstance(at, Node) and at.target is language_load
                    for at in cast("list[object]", subscript)
                ):
                    return True
                storage = tensors[name].untyped_storage()._cdata
                placed.setdefault(node.graph, set()).add(storage)
            accesses.append((write, name, subscript if once else None))
        # ``out[tile_z, order[tile_r]] = row``: two rows of ``order`` can be equal.  Which of
        # the two stays counts where a row is made from what the loop has stored before, and
        # for an atomic.
        for loop in device_ir.graphs:
            if isinstance(loop, ForLoopGraphInfo) and loop.graph in placed:
                host_function = device_ir.host_function
                assert host_function is not None
                with host_function:
                    free = unordered_stores(loop, device_ir.graphs, [reduced_block_id])
                if not placed[loop.graph] <= free:
                    return True
        if anywhere and any(write for write, _name, _at in accesses):
            return True
        apart = proven_apart(env, device_ir, tensors) or set()
        for later, (write, name, at) in enumerate(accesses):
            for before, other, place in accesses[:later]:
                if not write and not before or frozenset((other, name)) in apart:
                    continue
                if not write or at is None or (other, place) != (name, at):
                    return True
        return False

    @staticmethod
    def _reduces_more(
        env: CompileEnvironment, device_ir: DeviceIR, reduced_block_id: int
    ) -> bool:
        """Whether the kernel holds a reduction that is not over the rows in their loop.
        One over another dim takes threads of its own (``torch.softmax(u[tile_r, :], -1)``).
        Beside threads on three axes a CTA has too few left for it, and the backend refuses
        most of these loops.  So it does with a sum of the rows in a branch."""
        from ....inductor_lowering import ReductionLowering

        nest = _device_loop_reduction(env, device_ir)
        loops = {node.graph for node in nest[2]} if nest else set()
        for graph_info in device_ir.graphs:
            for node in graph_info.graph.nodes:
                lowering = node.meta.get("lowering")
                if isinstance(lowering, ReductionLowering) and (
                    node.graph not in loops
                    or env.canonical_block_id(lowering.block_index) != reduced_block_id
                ):
                    return True
        return False

    @classmethod
    def _transposed_seeds(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        plan: tuple[int, int, torch.Tensor],
        vec: int,
    ) -> list[Config]:
        """Seeds with threads on three axes for a loop that also reads or writes a tensor
        along another grid axis than the columns, one for each such axis::

            for tile_z, tile_y, tile_c in hl.tile([11, 88, 104]):
                for tile_r in hl.tile(90):
                    # a is [z, r, y, c] in memory, b is [z, r, c, y]
                    v = a[tile_z, tile_y, tile_r, tile_c] + b[...]
                    out[tile_z, tile_y, tile_r, tile_c] = v
                    acc = acc + torch.sum(v, -2)

        The other seeds give all threads to the columns and the rows.  A CTA has one y,
        and the elements of ``b`` that it reads lie 88 elements apart::

            # block (2, 16, 1): 2 packets of 8 columns, 16 rows
            indices_1 = tile_offset_1
            (b.iterator + ... + indices_2 * 88 + indices_1).load()

        With 8 threads along y the CTA reads 8 neighbours of each::

            # block (4, 8, 8): 4 packets of 8 columns, 8 of y, 8 of the rows
            indices_1 = tile_offset_1 + thread_idx[1]

        A thread has four rows, or more where a CTA would have over 256 threads.  The CTAs
        run along the grid's axes in memory order, so that neighbouring ones read
        neighbouring lines (``_transposed_axes``)::

            # z lies outside of y and the columns in both: its CTAs come last
            tile_offset_0 = block_idx // 44

        None where that makes fewer CTAs than the device has SMs (44 with z of 1).  The
        other seeds have smaller tiles, which keep more SMs busy."""
        spec = env.config_spec
        column_block_id, reduced_block_id, _source = plan
        axes, inside_out = cls._transposed_axes(env, device_ir, column_block_id)
        if (
            not axes
            or cls._reduces_more(env, device_ir, reduced_block_id)
            or cls._rows_may_meet(env, device_ir)
        ):
            return []
        blocks = {item.block_id: item for item in spec.block_sizes}
        # (a grid of many tiles has larger least ones)
        tiles = {block_id: item._fragment(spec) for block_id, item in blocks.items()}
        rows = next_power_of_2(max(1, blocks[reduced_block_id].size_hint))
        packets = next_power_of_2(max(1, blocks[column_block_id].size_hint)) // vec
        column_threads = max(
            tiles[column_block_id].low // vec, min(packets, cls.TRANSPOSED_PACKETS)
        )
        # (0 where the device has no SM count)
        num_sm = _device_num_sm(env) or 0
        seeds: list[Config] = []
        for axis in axes:
            others = next_power_of_2(blocks[axis].size_hint)
            other_threads = max(tiles[axis].low, min(others, cls.TRANSPOSED_VALUES))
            row_threads = min(
                max(1, rows // cls.TRANSPOSED_ROWS),
                cls.TRANSPOSED_THREADS // (other_threads * column_threads),
            )
            sizes = {
                axis: other_threads,
                column_block_id: column_threads * vec,
                reduced_block_id: min(rows, cls.TRANSPOSED_ROWS * row_threads),
            }
            # (the other grid axes have the tile of 1 below, or the least one that the
            # kernel registers)
            ctas = math.prod(
                -(-max(1, item.size_hint) // sizes.get(block_id, item.min_size))
                for block_id, item in blocks.items()
                if block_id != reduced_block_id
            )
            # (rows without a thread have a tile of 0)
            if ctas < num_sm or any(
                not tiles[block_id].low <= size <= tiles[block_id].high
                for block_id, size in sizes.items()
            ):
                continue
            knobs: dict[str, object] = {
                "cute_lane_unroll": min(cls.TRANSPOSED_ROWS, rows // row_threads),
                "cute_min_blocks_per_mp": 1,
                "loop_orders": _seq_config_list(
                    spec.loop_orders,
                    {
                        item.block_id: [item.block_ids.index(b) for b in inside_out]
                        for item in spec.loop_orders
                    },
                ),
            }
            if reduced_block_id in spec.cute_carried_tile_sum_blocks:
                knobs["cute_defer_tile_reduce"] = True
            if spec.cute_accumulate_store_sites:
                knobs["cute_accumulate_stores"] = True
            ones = dict.fromkeys(blocks, 1)
            threads = {
                axis: other_threads,
                column_block_id: column_threads,
                reduced_block_id: row_threads,
            }
            seeds.append(
                cls._seed(
                    spec,
                    column_block_id,
                    reduced_block_id,
                    vec,
                    ones | sizes,
                    ones | threads,
                    **knobs,
                )
            )
        return seeds

    # The device-loop targets whose fp32 forms are polynomial evaluations of
    # a dozen or more instructions per element (``cute.math.erf``,
    # ``cute.math.tanh``): the aten ops and the single nodes ``F.gelu``
    # becomes in device code (``helion/language/_gelu_tanh_approx.py``).
    _POLYNOMIAL_MATH: ClassVar[tuple[object, ...]] = (
        torch.ops.aten.erf.default,
        torch.ops.aten.tanh.default,
        _gelu_erf,
        _gelu_tanh_approx,
    )

    @classmethod
    def _polynomial_seed(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        plan: tuple[int, int, torch.Tensor],
        *,
        vec: int | None = None,
    ) -> Config | None:
        """A seed of half-width packets when the split's loop evaluates erf or
        tanh, as a GELU backward fused into the split's first kernel does::

            for tile_s, tile_c in hl.tile([splits, C]):
                acc = hl.zeros([tile_s, tile_c], dtype=torch.float32)
                for tile_r in hl.tile(rows):
                    x = x_in[tile_s, tile_r, tile_c].to(torch.float32)
                    y = g[tile_s, tile_r, tile_c] * (
                        0.5 * (1 + torch.erf(x * 0.7071)) + x * pdf(x)
                    )
                    y_out[tile_s, tile_r, tile_c] = y.to(torch.bfloat16)
                    acc = acc + torch.sum(y, -2)

        Those polynomials, not memory, bound the kernel, and a 16-byte packet
        holds twice the values each thread keeps live through them.  So: 8-byte
        packets on 4 column threads, 8 row threads over chunks of 64 rows (a
        warp per CTA), the column vector sunk and its row loop unrolled 8 deep,
        and, where the kernel offers them, packed fp32 pairs
        (``cute_pair_lane_math``), the tile sum combined once
        (``cute_defer_tile_reduce``) and the stores in the accumulating pass
        (``cute_accumulate_stores``).

        Measured on GB300 (trace timer, one process), it beats the searched
        config of five better-benchmark split sums over 128-row splits (the
        commit that added it has the table): sum_139a3020e8bf_58ff2bc5
        ([64, 128, 3072] bf16, the case above) 33.4 us against 34.6, where
        16-byte packets read 37.4 us, and the shape without packed pairs
        38.3, without the single combine 37.5.  Over splits of 256-512 rows,
        and for sigmoid or exp loops, it loses (by 9-130%) to configs the
        search finds itself; seeds only add configs.  Under ``fast_math`` erf
        and tanh take their approximate forms (and packed pairs are not
        offered), so the 16-byte seeds stand alone.
        """
        if env.settings.fast_math:
            return None
        nest = _device_loop_reduction(env, device_ir)
        if nest is None or not any(
            node.target in cls._POLYNOMIAL_MATH for node in nest[2]
        ):
            return None
        _column_block_id, reduced_block_id, source = plan
        spec = env.config_spec
        knobs: dict[str, object] = {}
        if spec.cute_pair_lane_math_sites:
            knobs["cute_pair_lane_math"] = True
        if reduced_block_id in spec.cute_carried_tile_sum_blocks:
            knobs["cute_defer_tile_reduce"] = True
        if spec.cute_accumulate_store_sites:
            knobs["cute_accumulate_stores"] = True
        # SEED_DTYPES are 16- and 32-bit: a half packet holds 4 or 2.
        full_vec = _cute_tile_seed_vec_width_for_dtype(source.dtype)
        half = (full_vec if vec is None else vec) // 2
        if half < 2:
            return None
        scale = (full_vec // 2) // half
        seeds = cls._shape_seeds(
            spec,
            plan,
            ((4 * scale, max(1, 8 // scale), 64),),
            vec=half,
            blocks=None,
            **knobs,
        )
        return seeds[0] if seeds else None


class CuteGatheredSplitColumnHeuristic(_CuteColumnSeedHeuristic):
    """Seed a split column reduction whose loop reads its columns through a
    flat gather contiguous along the column tile (cute/flat_gather_lane.py),
    which ``cute_vloop_sink`` loads in 16-byte packets as it does a tile: the
    first kernel of a split sum that helion.inductor reindexes a copy onto,
    storing every element it gathers. The heads merge of an attention output
    beside its sum over the rows (better-benchmark's sum_2f4a2365eba8 and
    sum_76fb9946e296, kernel 0 of [256, 512, 64] bf16)::

        for tile_z, tile_y, tile_x in hl.tile([256, 4, 64]):
            acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
            for tile_r in hl.tile(128):
                tmp0 = in0[
                    (
                        64
                        * (
                            (
                                tile_r.index.reshape([tile_r, 1])
                                + 128 * tile_z.index.reshape([tile_z, 1, 1, 1])
                            )
                            % 512
                        )
                        + 32768 * tile_y.index.reshape([tile_y, 1, 1])
                        + 131072 * (tile_z.index.reshape([tile_z, 1, 1, 1]) // 4)
                    )
                    + tile_x.index
                ].to(torch.float32)
                tmp2 = tmp0 * tmp1
                out0[tile_z, tile_y, tile_r, tile_x] = tmp2.to(torch.bfloat16)
                acc = acc + torch.sum(tmp2, -2)
            out1[tile_z, tile_y, tile_x] = acc

    ``CuteSplitColumnReductionHeuristic`` takes tile loads only, and without
    a seed the search is a draw: on GB300 two of eight cold searches of the
    2f4a2365eba8 kernel above ended at 8.0 and 11.1 us, against 5.3-6.9 for
    the others, all on scalar lanes (the search floors the split axis at 4
    splits per CTA, ``raise_grid_block_minimums``).

    Seed one split and one row of the other grid axes per CTA, sinking on, and
    let the extents and the device size the rest:

    - the column tile is a cache line of packets, a thread each, or the columns
      where they are fewer, and halves while the grid leaves SMs idle;
    - the row threads, a strided lane layout, are as many as the rows feed while
      every CTA of the grid is resident at once: more leave CTAs to a second
      wave;
    - a chunk is the rows that the lane loop unrolls, ``LANE_UNROLL`` for each
      row thread, and the carried sum combines once, after the row loop.
    """

    name = "cute_gathered_split_column"
    # After the others (a seed only).
    priority = 107
    # The row threads follow from the SM count.
    CACHE_SPECIALIZATION_FACTS = frozenset({"input_tensor_metadata", "device_num_sm"})

    @classmethod
    def _match(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, int, torch.Tensor] | None:
        """``(column_block_id, reduced_block_id, source)`` when the kernel's
        single grid loop tiles two or more axes, its single device loop
        reduces the rows of tiles that span every grid axis, no load of it
        is the split column heuristic's, and it loads the 16/32-bit
        ``source`` through one gathered index ``row + tile.index`` of a grid
        tile, the column, on a stride-1 dim."""
        if CuteSplitColumnReductionHeuristic._match(env, device_ir) is not None:
            return None
        nest = _device_loop_reduction(env, device_ir)
        if nest is None or len(nest[0]) < 2:
            return None
        grid_blocks, reduced_block_id, calls = nest
        if not cls._lane_knobs(env.config_spec, (*grid_blocks, reduced_block_id)):
            return None
        grid_symbols = {
            _symint_sympy_expr(env.block_sizes[block_id].var)
            for block_id in grid_blocks
        }
        reduced_symbol = _symint_sympy_expr(env.block_sizes[reduced_block_id].var)
        match: tuple[int, int, torch.Tensor] | None = None
        reduces_rows = False
        for node in calls:
            if node.target is language_load:
                tensor, subscript = _load_operands(node)
                if (
                    match is not None
                    or tensor is None
                    or tensor.dtype not in cls.SEED_DTYPES
                    or not isinstance(subscript, (list, tuple))
                    or len(subscript) != tensor.ndim
                ):
                    continue
                gathers = [
                    (dim, index)
                    for dim, index in enumerate(subscript)
                    if isinstance(index, Node)
                    and isinstance(index.meta.get("val"), torch.Tensor)
                ]
                if len(gathers) != 1:
                    continue
                ((dim, index),) = gathers
                stride = tensor.stride(dim)
                if not (isinstance(stride, int) and stride == 1):
                    continue
                split = flat_gather_lane.match_flat_gather_lane(index, env)
                if (
                    split is not None
                    and split.lane_block_id in grid_blocks
                    and split.lane_block_id
                    not in device_ir.noncanonical_task_origin_block_ids
                ):
                    match = (split.lane_block_id, reduced_block_id, tensor)
                continue
            sizes = _reduced_sizes(node, reduced_symbol)
            if (
                sizes is not None
                and len(sizes) == len(grid_blocks) + 1
                and set(sizes) - {reduced_symbol} == grid_symbols
            ):
                reduces_rows = True
        return match if reduces_rows else None

    @classmethod
    def _plan(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, int, torch.Tensor] | None:
        """The match when sinking can load the gather in packets of the
        seed's width for this binding (``flat_gather_sink_vec_width``: rows of
        whole packets, an aligned base, the same width for every gather of the
        loop) and the column tile's extent is a multiple of the packet: an
        unsunk V-loop wraps the whole body and repeats its serial work per
        lane."""
        match = cls._match(env, device_ir)
        if match is None:
            return None
        column_block_id, reduced_block_id, source = match
        vec = _cute_tile_seed_vec_width_for_dtype(source.dtype)
        sunk = flat_gather_lane.flat_gather_sink_vec_width(
            env,
            device_ir,
            {column_block_id},
            {reduced_block_id},
            lane_invariant_loads=True,
        )
        # The sink proves one packet width for every gather of the loop (16
        # bytes of the widest dtype): a seed of other packets would not sink.
        if sunk != vec or not env.specialized_multiple(
            env.block_sizes[column_block_id].numel, vec
        ):
            return None
        return match

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        """The shared hook's facts and, for every kernel ``_match`` takes, the SM
        count, which can decide whether the heuristic fires at all: 128 CTAs of 64
        bf16 columns, under blocks of at most 32, get no seed on 114 SMs, and one
        of 32 columns on 132.  ``CACHE_SPECIALIZATION_FACTS`` does not key a
        binding that the heuristic did not fire for."""
        facts = super().register_facts(env, device_ir)
        if (
            env.settings.disable_autotuner_heuristics
            or cls._match(env, device_ir) is None
        ):
            return facts
        sm_count: frozenset[CompilerHeuristicSpecializationFact] = frozenset(
            {"device_num_sm"}
        )
        return facts | sm_count

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        plan = cls._plan(env, device_ir)
        if plan is None:
            return []
        spec = env.config_spec
        column_block_id, reduced_block_id, source = plan
        blocks = {item.block_id: item for item in spec.block_sizes}
        vec = _cute_tile_seed_vec_width_for_dtype(source.dtype)
        columns = max(1, blocks[column_block_id].size_hint)
        rows = next_power_of_2(max(1, blocks[reduced_block_id].size_hint))
        others = math.prod(
            -(-max(1, item.size_hint) // item.min_size)
            for item in spec.block_sizes
            if item.block_id not in (column_block_id, reduced_block_id)
        )
        num_sm = _device_num_sm(env)
        # (The column tile rounds up: 48 columns of bf16 hold a tile of 64.)
        line = CuteStridedReductionHeuristic.STREAM_LINE_BYTES // PACKET_BYTES
        column_threads = max(1, min(line, next_power_of_2(columns) // vec))
        ctas = others * -(-columns // (column_threads * vec))
        while num_sm is not None and ctas < num_sm and column_threads > 1:
            column_threads //= 2
            ctas = others * -(-columns // (column_threads * vec))
        threads = column_threads * max(1, rows // cls.LANE_UNROLL)
        while threads > column_threads and (
            threads > MAX_THREADS_PER_BLOCK
            or num_sm is not None
            and num_sm * resident_ctas_per_sm(threads, 0) < ctas
            and resident_ctas_per_sm(threads // 2, 0) > resident_ctas_per_sm(threads, 0)
        ):
            threads //= 2
        row_threads = threads // column_threads
        knobs: dict[str, object] = {}
        if reduced_block_id in spec.cute_carried_tile_sum_blocks:
            knobs["cute_defer_tile_reduce"] = True
        return cls._shape_seeds(
            spec,
            plan,
            ((column_threads, row_threads, row_threads * cls.LANE_UNROLL),),
            vec=vec,
            blocks=None,
            **knobs,
        )


class CuteDelinearizedRowReductionHeuristic(AutotunerHeuristic):
    """Seed a device-loop reduction whose loop walks contiguous rows through
    a de-linearized index: the split Welford partials of an NCHW BatchNorm,
    which read the input as ``[N, H*W, C]``::

        for tile_s, tile_c in hl.tile([splits, C]):
            for tile_r in hl.tile(rows_per_split):
                r = tile_s.index[:, None] * rows_per_split + tile_r.index[None, :]
                values = hl.load(x, [r // hw, r % hw, tile_c])
                ... torch.sum(values, dim=1) ...

    The loop's tile reaches the stride-1 ``H*W`` axis through ``r % hw``, so
    the column heuristics (the column tile on the stride-1 axis) and the
    row ones (a reduction dimension) do not take the kernel, and without a
    seed the search neither leaves short chunks nor reaches
    ``cute_lane_unroll``.  Seed one (split, channel) per CTA whose 128
    threads walk the rows in chunks of two 32-byte vectors per thread, with
    ``cute_uniform_lane_compares``: the masks of the chunk (its tile mask,
    ``r < total``, the bounds of ``r // hw`` and ``r % hw``) then cost one
    compare per vector instead of one per element.  Measured on B200 (cold
    L2) for better-benchmark's bn_welford_partials
    (var_mean_var_mean_5cc92f5d49c1: [32, 256, 56, 56] bf16, 4 splits of
    25088 rows): 17.0 us, against 32.3 us for the autotuned config
    (512-element chunks of 64 threads) and 22.5 us for Helion-Triton.
    Other chunks with the knob measured slower: 2048 elements 18.5 us (128
    threads, one vector each) and 22.2 us (64 threads, two), 4096 elements
    19.3 us (64 threads, four) and 19.8 us (256 threads, one), 8192
    elements 21.5 us (128 threads, four) and 19.8 us (256 threads, two),
    and 16-byte vectors 20.5 us (2048 elements) and 23.9 us (4096).

    A vector is one packet only where it stays in one row, ``hw`` and the
    other terms of ``r`` (the split offsets) multiples of its width, where
    the loop's extent is a multiple of it, and where it starts on a multiple
    of its width in memory, the input's base address and other strides
    multiples of it too (a static size-1 dim exempt): the seed halves the
    vector until they provably are, down to one-element lanes (``hw = 49``;
    a padded plane; a view one element into its storage; a dynamic shape,
    whose extents nothing proves), and takes one-element lanes for a loop
    that does not start at 0, whose lane bases are no multiples of a width.
    Before SM100 a 32-byte vector is two 16-byte accesses, and the seed
    starts from 16-byte vectors there (not measured).
    """

    name = "cute_delinearized_row_reduction"
    backend = "cute"
    priority = 102
    THREADS = 128
    UNROLL = 2
    # The input dtypes the seed loads in packets of 32 bytes (16 before SM100).
    SEED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

    @classmethod
    def _match(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, torch.Tensor, Node, int] | None:
        """``(reduced_block_id, source, index, dim)`` when the kernel's single
        grid loop holds a single device loop that reduces over its own tile
        and loads the 16/32-bit float ``source`` with the remainder ``index``,
        ``e % d``, on its stride-1 dim ``dim``, ``e`` adding the loop tile's
        index."""
        nest = _device_loop_reduction(env, device_ir)
        if nest is None:
            return None
        _grid_blocks, reduced_block_id, calls = nest
        spec = env.config_spec
        # The seed sets the loop tile's threads and vector width (and one
        # block and thread per grid tile, where those have slots).
        if not all(
            reduced_block_id in sequence.valid_block_ids()
            for sequence in (spec.num_threads, spec.cute_vector_widths)
        ):
            return None
        reduced_symbol = _symint_sympy_expr(env.block_sizes[reduced_block_id].var)

        def walks_rows(index: object) -> bool:
            return any(
                _tile_index_block(tile, env) == reduced_block_id
                for tile in match_cute_lane_remainder(index) or ()
            )

        match: tuple[int, torch.Tensor, Node, int] | None = None
        reduces = False
        for node in calls:
            if node.target is language_load:
                tensor, subscript = _load_operands(node)
                if not (
                    match is None
                    and tensor is not None
                    and tensor.dtype in cls.SEED_DTYPES
                    and isinstance(subscript, (list, tuple))
                    and len(subscript) == tensor.ndim
                ):
                    continue
                for dim, index in enumerate(subscript):
                    stride = tensor.stride(dim)
                    if (
                        isinstance(stride, int)
                        and stride == 1
                        and isinstance(index, Node)
                        and walks_rows(index)
                    ):
                        match = (reduced_block_id, tensor, index, dim)
                        break
                continue
            if _reduced_sizes(node, reduced_symbol) is not None:
                reduces = True
        return match if reduces else None

    @staticmethod
    def _packet_width(
        env: CompileEnvironment,
        index: Node,
        reduced_block_id: int,
        widest: int,
        source: torch.Tensor,
        dim: int,
    ) -> int:
        """The widest power of two up to ``widest`` whose aligned packets the
        remainder ``index``, ``e % d``, keeps in one row: ``e`` adds the loop
        tile's index once, and ``d`` and the other terms of ``e`` are static
        multiples of it, which is what the lowering proves on the generated
        expression (``_cute_lane_contiguous``: a kernel argument's factors
        are unknown there, even where ``input_tensor_metadata`` pins them),
        as is the loop's extent (the lowering's ``known_multiple``), and
        ``source``'s base address and the strides of its dims other than
        ``dim`` are multiples of it (``cute_reduction_vector_layout_aligned``
        in the lowering, read here from the example input's base residue,
        ``_packet_layout_aligned``), so that each packet starts on a multiple
        of its width in memory.  1 when no width is."""
        parts = cute_lane_remainder_terms(index)
        if parts is None:
            return 1
        divisor, terms = parts
        lanes = [
            position
            for position, (term, sign) in enumerate(terms)
            if sign > 0 and _tile_index_block(term, env) == reduced_block_id
        ]
        if len(lanes) != 1:
            return 1
        others = [
            term for position, (term, _) in enumerate(terms) if position != lanes[0]
        ]
        vec = widest
        while vec > 1 and not (
            env.known_multiple(_to_sympy(divisor), vec)
            and all(row_is_multiple_of(term, vec, env, static=True) for term in others)
            and env.block_sizes[reduced_block_id].known_multiple(vec)
            and _packet_layout_aligned(env, source, dim, vec)
        ):
            vec //= 2
        return vec

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return cls._match(env, device_ir) is not None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        match = cls._match(env, device_ir)
        if match is None:
            return None
        reduced_block_id, source, index, dim = match
        spec = env.config_spec
        # A 32-byte vector is one load on SM100+, two 16-byte ones before.
        packet_bytes = target_facts.widest_packet_bytes(spec.target_device_capability)
        # A loop that does not start at 0 (``hl.tile(3, rows)``) loads no
        # aligned packet: the lowering needs the lane base a multiple of V.
        vec = (
            1
            if reduced_block_id in device_ir.noncanonical_task_origin_block_ids
            else cls._packet_width(
                env,
                index,
                reduced_block_id,
                max(1, packet_bytes // source.dtype.itemsize),
                source,
                dim,
            )
        )
        # The chunk shrinks with a loop shorter than it, threads first and
        # then the vector, but the seed keeps the lane unroll and the knob,
        # one-element lanes included: whether they are searchable must not
        # depend on the shape (``autotune_multi``).
        fragment = spec.block_sizes.block_id_lookup(reduced_block_id)._fragment(spec)
        chunk = max(fragment.low, min(cls.THREADS * vec * cls.UNROLL, fragment.high))
        vec = max(1, min(vec, chunk // cls.UNROLL))
        threads = max(1, min(cls.THREADS, chunk // (vec * cls.UNROLL)))
        others = {
            item.block_id: 1
            for item in spec.block_sizes
            if item.block_id != reduced_block_id
        }
        config = Config.from_dict(
            {
                "block_sizes": _seq_config_list(
                    spec.block_sizes, {**others, reduced_block_id: chunk}
                ),
                "num_threads": _seq_config_list(
                    spec.num_threads, {**others, reduced_block_id: threads}
                ),
                "cute_vector_widths": _seq_config_list(
                    spec.cute_vector_widths, {reduced_block_id: vec}
                ),
                "cute_lane_unroll": cls.UNROLL,
                "cute_uniform_lane_compares": True,
            }
        )
        # The backend can refuse the seed beside a row that the loop reduces.
        # The row's structure keeps ``cute_lane_unroll`` searchable.
        return None if _row_refuses_tile_threads(env, device_ir, config) else config


class CuteTransposedColumnReductionHeuristic(AutotunerHeuristic):
    """Seed a device-loop column sum whose input is contiguous along the
    reduced rows: the copy of a permuted tensor and its sums over the
    permuted dim, which helion.inductor emits for ``x.permute(...)``'s clone
    and the sum that follows it::

        for tile_y, tile_x in hl.tile([Y, X]):
            acc = hl.zeros([tile_y, tile_x], dtype=torch.float32)
            for tile_r in hl.tile(R):
                v = x[tile_y, tile_r, tile_x].to(torch.float32)  # x: r stride 1
                out[tile_y, tile_r, tile_x] = v.to(torch.bfloat16)  # out: x stride 1
                acc = acc + torch.sum(v, -2)
            sums[tile_y, tile_x] = acc

    The column heuristics put the column tile on the input's stride-1 dim,
    which here is the reduced one, so none seeds the kernel, and its fast
    layout is a narrow corner of the space: a register transpose that reads
    whole sectors along ``r`` and writes whole sectors along ``x``.  Seed it:
    ``ROW_THREADS`` threads along the loop tile, each loading one packet of
    it (32 bytes on SM100+, ``target_facts.widest_packet_bytes``), and
    ``COLUMN_THREADS`` threads along the column tile, one column each, so a
    warp's store of a row writes 16 consecutive columns; one element of every
    other grid axis per CTA.  Measured on GB300 (trace timer) on the first
    kernels of better-benchmark's sum_3759dcabdc6f_687c0b28 ([32, 128, 1024]
    bf16, r contiguous) and sum_35b8acdece58_1e7ad64a: 5.22 and 3.71 us,
    against 6.4-7.3 and 3.5-4.4 us for the configs unseeded searches ended
    on; its neighbors lose (64-row tiles 8.96 / 5.60 us, 32 columns 8.42 /
    6.30, 8 columns 6.53 / 4.00, 16-byte packets 9.41 / 5.47).

    The packet halves until the loop's extent, the input's base address and
    its other strides are multiples of it (``_packet_layout_aligned``), down
    to one-element lanes, which a loop that does not start at 0 also takes.
    The tiles clamp to short extents (a power of two that the extent holds).
    Any reduction of the loop's tile matches (an ``amax`` as well as a sum):
    the layout is the loads' and the stores', whatever combines the values.
    """

    name = "cute_transposed_column_reduction"
    backend = "cute"
    priority = 106
    ROW_THREADS = 2
    COLUMN_THREADS = 16
    SEED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

    @classmethod
    def _match(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, int, torch.Tensor, int] | None:
        """``(column_block_id, reduced_block_id, source, dim)`` when the
        kernel's single grid loop holds a single device loop that loads the
        16/32-bit float ``source`` with the loop's tile on its stride-1 dim
        ``dim`` and a grid tile, the column, on another dim (the grid tile on
        the smallest of those strides), and reduces values over the loop's
        tile that keep the column innermost.  A row sum over the loop's tile (the
        reduced tile innermost, as in ``x[tile_m, tile_r].sum(-1)``) reads
        rows already contiguous and is the row heuristics' case."""
        nest = _device_loop_reduction(env, device_ir)
        if nest is None:
            return None
        grid_blocks, reduced_block_id, calls = nest
        spec = env.config_spec
        if not all(
            {*grid_blocks, reduced_block_id}.issubset(sequence.valid_block_ids())
            for sequence in (spec.num_threads, spec.cute_vector_widths)
        ):
            return None
        reduced_symbol = _symint_sympy_expr(env.block_sizes[reduced_block_id].var)
        grid_symbols = {
            _symint_sympy_expr(env.block_sizes[block_id].var): block_id
            for block_id in grid_blocks
        }

        def tile_block(index: object) -> int | None:
            if not isinstance(index, Node):
                return None
            value = index.meta.get("val")
            if not isinstance(value, torch.SymInt):
                return None
            symbol = _symint_sympy_expr(value)
            if symbol == reduced_symbol:
                return reduced_block_id
            return grid_symbols.get(symbol)

        match: tuple[int, int, torch.Tensor, int] | None = None
        # The innermost dims of the values the loop reduces over its tile:
        # a column sum keeps a grid tile innermost (``torch.sum(v, -2)`` of a
        # ``[tile_y, tile_r, tile_x]`` value), a row sum the reduced tile.
        innermost: set[object] = set()
        for node in calls:
            if node.target is language_load:
                tensor, subscript = _load_operands(node)
                if not (
                    match is None
                    and tensor is not None
                    and tensor.dtype in cls.SEED_DTYPES
                    and isinstance(subscript, (list, tuple))
                    and len(subscript) == tensor.ndim
                ):
                    continue
                blocks = [tile_block(index) for index in subscript]
                strides = [tensor.stride(dim) for dim in range(tensor.ndim)]
                if not all(isinstance(stride, int) for stride in strides):
                    continue
                lane_dims = [
                    dim
                    for dim in range(tensor.ndim)
                    if blocks[dim] == reduced_block_id and strides[dim] == 1
                ]
                columns = sorted(
                    (cast("int", strides[dim]), cast("int", blocks[dim]))
                    for dim in range(tensor.ndim)
                    if blocks[dim] in grid_blocks and cast("int", strides[dim]) > 1
                )
                if len(lane_dims) == 1 and columns:
                    match = (columns[0][1], reduced_block_id, tensor, lane_dims[0])
                continue
            sizes = _reduced_sizes(node, reduced_symbol)
            if sizes:
                innermost.add(sizes[-1])
        if match is None:
            return None
        column_symbol = _symint_sympy_expr(env.block_sizes[match[0]].var)
        return match if column_symbol in innermost else None

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return cls.get_seed_config(env, device_ir) is not None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        match = cls._match(env, device_ir)
        if match is None:
            return None
        column_block_id, reduced_block_id, source, dim = match
        spec = env.config_spec
        packet_bytes = target_facts.widest_packet_bytes(spec.target_device_capability)
        vec = max(1, packet_bytes // source.dtype.itemsize)
        if reduced_block_id in device_ir.noncanonical_task_origin_block_ids:
            # (``hl.tile(3, rows)``: no lane base is a multiple of a width)
            vec = 1
        while vec > 1 and not (
            env.block_sizes[reduced_block_id].known_multiple(vec)
            and _packet_layout_aligned(env, source, dim, vec)
        ):
            vec //= 2
        row_fragment = spec.block_sizes.block_id_lookup(reduced_block_id)._fragment(
            spec
        )
        column_fragment = spec.block_sizes.block_id_lookup(column_block_id)._fragment(
            spec
        )
        rows = max(row_fragment.low, min(cls.ROW_THREADS * vec, row_fragment.high))
        columns = max(
            column_fragment.low, min(cls.COLUMN_THREADS, column_fragment.high)
        )
        vec = max(1, min(vec, rows))
        others = {
            item.block_id: 1
            for item in spec.block_sizes
            if item.block_id not in (column_block_id, reduced_block_id)
        }
        return Config.from_dict(
            {
                "block_sizes": _seq_config_list(
                    spec.block_sizes,
                    {**others, column_block_id: columns, reduced_block_id: rows},
                ),
                "num_threads": _seq_config_list(
                    spec.num_threads,
                    {
                        **others,
                        column_block_id: columns,
                        reduced_block_id: max(1, rows // vec),
                    },
                ),
                "cute_vector_widths": _seq_config_list(
                    spec.cute_vector_widths, {reduced_block_id: vec}
                ),
            }
        )


class CuteStridedReductionHeuristic(AutotunerHeuristic):
    """Coalesced seeds for a reduction over a strided full slice beside a
    contiguous grid tile (a channels-last spatial mean or BatchNorm-ReLU pool:
    ``x[tile_n, :, tile_c]`` reduced over the middle dim).

    The reduction threads take ``thread_idx[0]`` by default, so a warp's
    lanes read rows ``C`` elements apart, one element each.  With
    ``cute_vloop_sink`` the contiguous tile's vectors take the lowest thread
    axes instead (``_plan_vloop_sink_reduction_execution``): each lane loads
    one vector per row, a 16-byte chunk where the rows are 16-byte aligned
    (else the widest aligned power of two, down to two elements: 4 bytes for
    16-bit types), and the reduction combines across the interleaved tile
    threads in shared memory.  A seed is emitted where codegen takes a load
    of the tile's columns as packets of the seed's width
    (``_loads_packets``).
    The autotuner rarely draws that combination (the tile's vector width,
    sinking and a deep lane unroll together), so seed it: 16 or 32 vector
    threads along the contiguous tile (2 or 4 times as many for an 8- or
    4-byte vector, the wider tile first), 8 or 16 reduction threads over 64-
    to 128-row chunks with the row lane loop unrolled, and one element of
    every other grid axis per CTA.  A reduction of at most
    ``WHOLE_CHUNK_ROWS`` rows also gets a seed that covers it in one chunk,
    and a seed whose chunk is longer than the reduction runs it in one pass
    of a clamped chunk; a grid of too few CTAs gets a narrower tile with up
    to 1024 threads per CTA (``_narrow_tile_shape``), a twin of it with
    fewer reduction threads where that tile's grid has more CTAs than the
    target (``_narrow_device_threads_shape``), and one of about a CTA for
    each SM (``_wide_block_shapes``).  A 16-bit input whose
    rows start on L2 lines also gets line-per-warp twins: a warp along the
    tile at the packet that makes it read one line of a row
    (``_line_warp_shapes``).  The input is the matched load's
    (``strided_reduction``): the first of a float, where a kernel reduces several.

    Disjoint from ``CuteColumnReductionHeuristic`` (a serial device-loop
    reduction, no reduction loops) and from ``CuteRegisterTileHeuristic``:
    this one seeds the rolled chunks of a reduction the register tile does
    not take and leaves a reduction the register tile seeds to it (its
    persistent layout beat these seeds 1.6-3.9x on B200 column sums of 128
    to 1024 bf16 rows).  Past ``CHUNK_ROWS`` rows such a reduction gets some
    shapes here too: those of a grid of too few CTAs, and on a grid of enough
    the one of ``FULL_GRID_CHUNK``.  A narrow fp32 column sum of either one
    also gets the one-CTA-per-SM seeds of ``CuteColumnPerSmHeuristic``,
    appended after every other seed.  A reduction whose body stores its slab transposed
    (``copy_t[tile, :]``, which the packets of these seeds store an element
    at a time) also gets the thread-per-column seed of
    ``CuteTransposedSlabReductionHeuristic``, where a warp of columns per
    CTA fills the device.  This heuristic specializes on no input shape: a
    binding whose extent or strides are not already proven multiples of a
    two-element vector (a dynamic shape) gets no seed rather than
    recompiling per input shape.
    """

    name = "cute_strided_reduction"
    backend = "cute"
    priority = 92
    # The narrow seed (``_narrow_tile_shape``) depends on the SM count.
    CACHE_SPECIALIZATION_FACTS = frozenset({"device_num_sm"})

    # CTAs per SM the seeded grid keeps at least before the narrow seed
    # (``_narrow_tile_shape``) joins the others.
    NARROW_MIN_CTAS_PER_SM = 4
    NARROW_CTA_THREADS = 128
    NARROW_UNROLL = 8
    # The threads of the CTAs of ``_wide_block_shapes``, and the most columns of one.
    WIDE_BLOCK_THREADS = (1024, 512)
    WIDE_BLOCK_COLUMNS = 128
    # The longest chunk of the measured shapes.  A reduction that it covers gets no
    # wide block and no shape beside the register tile's: no such one was measured
    # ahead (an fp32 sum of 128 rows and 65536 columns: 7.4 us against 6.9).
    CHUNK_ROWS = 128
    # (Reduction threads, rows per chunk, lane unroll) of the one shape beside the
    # seeds of ``CuteRegisterTileHeuristic`` on a grid that fills the device.  fp32
    # sums of 65536 columns on a GB300 (us, a graph of 8 launches), against the best
    # seed of the persistent layout and torch.compile: 11.5, 12.0 and 12.2 over 256
    # rows, 20.7, 22.5 and 20.9 over 512, 39.2, 44.6 and 39.9 over 1024.
    FULL_GRID_CHUNK = (16, CHUNK_ROWS, 8)
    # A reduction longer than the first seed's chunk and at most this many
    # rows also gets a seed that covers it in one chunk with the deepest lane
    # unroll.
    WHOLE_CHUNK_ROWS = 256
    WHOLE_CHUNK_UNROLL = 16
    # An L2 line: an input whose CTA rows are narrower in its dtype, or one
    # line wide off the line boundaries, shares its lines with the
    # neighboring CTAs, so it keeps the default policy
    # (``_rows_own_their_lines``).
    STREAM_LINE_BYTES = 128
    # A reduction of at most this many rows also gets a line-per-warp twin
    # with one reduction thread, which walks every row of its columns in
    # lanes of ``SINGLE_THREAD_ROW_LANES`` rows (``_line_warp_shapes``).
    SINGLE_THREAD_ROWS = 64
    SINGLE_THREAD_ROW_LANES = 8

    @classmethod
    def _narrow_tile_shape(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        tile_block_id: int,
        vec: int,
        tile_threads: int,
        rows: int,
    ) -> tuple[int, int, int, int] | None:
        """A narrower contiguous tile when the seeds launch too few CTAs.

        Every other grid axis keeps one element per CTA, so the grid is their
        extents times the tiles of the contiguous axis.  A pool of 128 images
        over 144 channels ([128, 3136, 144] bf16) gets 256 CTAs from
        128-column tiles, each walking 3136 rows with 8 reduction threads:
        637 us on B200, against 98 us for 16-column tiles (1152 CTAs) whose
        64 reduction threads keep 128 threads per CTA.  The narrow tile is the
        widest power of two that gives ``NARROW_MIN_CTAS_PER_SM`` CTAs per SM,
        with ``NARROW_CTA_THREADS`` threads per CTA (more reduction threads
        when even one vector per CTA cannot reach that many CTAs, as long as
        a chunk stays shorter than the ``rows`` reduced);
        ``(tile threads, reduction threads, rows per chunk, lane unroll)``.

        None where the SM count is unknown, for a kernel of several root
        loops (``_other_block_ctas``), where the first seed's tile already
        launches the target's CTAs or the widest power of two that does (one
        vector at least) is no narrower, and where a size hint is zero: sized
        by its hints, such a grid launches no CTA at any tile width.  Every
        extent here is its size hint, so an empty axis under a registered
        block size, which keeps its hint, counts as that hint.
        """
        num_sm = _device_num_sm(env)
        if num_sm is None:
            return None
        spec = env.config_spec
        extent = spec.block_sizes.block_id_lookup(tile_block_id).size_hint
        other_ctas = _other_block_ctas(env, device_ir, tile_block_id)
        if other_ctas is None:
            return None
        target = cls.NARROW_MIN_CTAS_PER_SM * num_sm
        default_columns = tile_threads * vec
        if num_sm <= 0 or other_ctas * -(-extent // default_columns) >= target:
            return None
        columns = max(vec, prev_power_of_2(extent * other_ctas // target))
        if columns >= default_columns:
            return None
        narrow_threads = columns // vec
        # One vector per CTA can still leave the grid short of the target
        # (512 fp32 columns over a lone grid axis: 128 CTAs of 4 columns):
        # each CTA then takes the reduction threads of the CTAs it lacks, up to
        # a full CTA, so as many loads stay in flight from a cold L2 (that
        # column sum: 66 us at 128 threads, 28 us at 512, B200), as long as
        # their chunk (``NARROW_UNROLL`` rows a thread) stays shorter than
        # the reduction: 2048 to 4096 rows keep 128 or 256 threads.  The
        # ``NARROW_CTA_THREADS`` floor alone can make the chunk longer (1024
        # rows for one vector per CTA), and the seed then runs the reduction
        # in one pass of a clamped chunk.
        ctas = other_ctas * -(-extent // columns)
        # An empty grid (a size of 0 on another grid dim) launches no CTA,
        # and the reduction threads divide by the CTAs.
        if ctas == 0:
            return None
        reduction_threads = max(
            cls.NARROW_CTA_THREADS // narrow_threads,
            prev_power_of_2(
                cls.NARROW_CTA_THREADS * target // (ctas * narrow_threads),
                min(
                    MAX_THREADS_PER_BLOCK // narrow_threads,
                    (rows - 1) // cls.NARROW_UNROLL,
                ),
            ),
        )
        return (
            narrow_threads,
            reduction_threads,
            reduction_threads * cls.NARROW_UNROLL,
            cls.NARROW_UNROLL,
        )

    @classmethod
    def _narrow_device_threads_shape(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        tile_block_id: int,
        vec: int,
        narrow: tuple[int, int, int, int],
    ) -> tuple[int, int, int, int] | None:
        """A twin of the narrow seed (``_narrow_tile_shape``'s ``narrow``)
        whose reduction threads keep the target's threads on the device.

        The narrow tile is a power of two, and the axis is cut into whole
        tiles, so its grid can hold more CTAs than the target (under three
        times as many), and the ``NARROW_CTA_THREADS`` each of them keeps
        are then as many times the threads that the target stands for
        (``NARROW_CTA_THREADS`` on each of its CTAs).  The pool of
        ``_narrow_tile_shape`` gets 1152 CTAs
        of 16 columns for a target of 608 (152 SMs), and its 64 reduction
        threads put 970 threads on an SM.  The twin takes the reduction
        threads that the narrow seed takes where its grid is short of the
        target: those of the target's threads over the grid's CTAs, here 32.
        Measured on GB300 behind the statistics kernels of its port (a
        BatchNorm-SiLU pool of better-benchmark, the L2 flushed before every
        call, before any search), reduction threads against vector threads
        along the tile:

        ====== ===== ===== ===== ===== =====
        tile     8    16    32    64   128
        ====== ===== ===== ===== ===== =====
        1      157.6  91.5 103.5 136.4 159.9
        2      113.7  68.1  49.7  63.2  83.9
        4      114.7  74.0  79.7  79.0  95.0
        8      122.3  76.1  91.6  85.6 163.8
        ====== ===== ===== ===== ===== =====

        (us; the narrow seed is 2 by 64, the twin 2 by 32, and the count of
        this rule is the fastest of its row for 2, 4 and 8 vector threads).
        Five of six cold searches of that kernel without the twin ended two
        images a CTA wide at 51.2 to 52.0 us, four settings from the twin's
        layout with every step between them slower, and one found it (47.8
        us).  A BatchNorm-ReLU pool over [512, 784, 120] read 33.3 us at its
        twin (8 by 8) for the narrow seed's 54.6, behind the measured shapes'
        29.2.

        None where the narrow seed's reduction threads are already that
        count or fewer: a grid no larger than the target, which keeps the
        threads of the CTAs it lacks.
        """
        narrow_threads, reduction_threads, _, unroll = narrow
        num_sm = _device_num_sm(env)
        other_ctas = _other_block_ctas(env, device_ir, tile_block_id)
        # (the narrow seed exists, so the device and the grid are known)
        assert num_sm is not None and other_ctas is not None
        extent = env.config_spec.block_sizes.block_id_lookup(tile_block_id).size_hint
        ctas = other_ctas * -(-extent // (narrow_threads * vec))
        device_threads = prev_power_of_2(
            cls.NARROW_CTA_THREADS
            * cls.NARROW_MIN_CTAS_PER_SM
            * num_sm
            // (ctas * narrow_threads)
        )
        if device_threads >= reduction_threads:
            return None
        return (narrow_threads, device_threads, device_threads * unroll, unroll)

    @classmethod
    def _wide_block_shapes(
        cls, num_sm: int, other_ctas: int, extent: int, vec: int, rows: int
    ) -> list[tuple[int, int, int, int]]:
        """Shapes, as those of ``_narrow_tile_shape``, for a grid that has about one CTA
        for each SM: blocks of ``WIDE_BLOCK_THREADS``, each on half the columns of the
        one before it.  ``extent`` columns, ``other_ctas`` CTAs on every tile of them.

        The narrow tile's many small CTAs load a few columns each, and every CTA beside
        them loads the same L2 lines for its own.  A CTA of 32 or 16 columns with the
        threads of eight or four of them has as many loads in flight and a quarter or
        half a line to itself.  Measured on a GB300 on fp32 columns (us, a graph of 8
        launches; the best of a sweep of 33 tiles and thread counts is one of these two):

            4096 x 4096        1024 threads   512 threads   narrow tile   torch.compile
            sum                        11.8          11.8          17.7            13.0
            amax                       12.0          11.9          17.5            12.9
            log_softmax                32.2          36.3          81.0            43.9
            (x - mean) / std           30.2          34.3          81.3            53.1
        """
        # (A fifth of the SMs may go without a CTA for a tile of a power of two.)
        columns = min(
            prev_power_of_2(max(vec, extent * other_ctas * 5 // (4 * num_sm))),
            cls.WIDE_BLOCK_COLUMNS,
        )
        shapes = []
        for threads in cls.WIDE_BLOCK_THREADS:
            tile_threads = columns // vec
            if not tile_threads:
                break
            reduction_threads = min(
                threads // tile_threads, prev_power_of_2(rows // cls.NARROW_UNROLL)
            )
            if reduction_threads * tile_threads >= WARP_THREADS:
                chunk = reduction_threads * cls.NARROW_UNROLL
                shapes.append(
                    (tile_threads, reduction_threads, chunk, cls.NARROW_UNROLL)
                )
            columns //= 2
        return shapes

    @classmethod
    def _shapes_by_the_grid(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        tile_block_id: int,
        vec: int,
        base: tuple[int, int, int, int],
        narrow: tuple[int, int, int, int] | None,
        register_tile: bool,
    ) -> list[tuple[int, int, int, int]]:
        """More shapes for a reduction longer than the chunks of the measured ones
        (``base``, the one of 128-row chunks): for a grid of too few CTAs, which has a
        ``narrow`` tile, those of ``_wide_block_shapes``.  A kernel whose reduction
        ``CuteRegisterTileHeuristic`` seeds has none of the others: it gets the narrow
        tile too, and for a grid of enough CTAs the one of ``FULL_GRID_CHUNK``.  None
        where the grid's size or the SM count is not known, and none where a launch may
        have a tensor at another address than the trace (``addresses_are_traced``: one
        that the wrapper places, an unversioned AOT bundle): codegen's proof of a packet's
        base does not hold there, and the kernel may have no other seed with packets."""
        spec = env.config_spec
        rows = cast("ReductionLoopSpec", spec.reduction_loops[0]).size_hint
        num_sm = _device_num_sm(env)
        other_ctas = _other_block_ctas(env, device_ir, tile_block_id)
        if not num_sm or not other_ctas or rows <= cls.CHUNK_ROWS:
            return []
        host_function = device_ir.host_function
        assert host_function is not None
        with host_function:
            if not addresses_are_traced(env, device_ir):
                return []
        extent = spec.block_sizes.block_id_lookup(tile_block_id).size_hint
        ctas = other_ctas * -(-extent // (base[0] * vec))
        shapes: list[tuple[int, int, int, int]] = []
        if narrow is not None:
            shapes = cls._wide_block_shapes(num_sm, other_ctas, extent, vec, rows)
            if register_tile:
                shapes.insert(0, narrow)
        elif register_tile and ctas >= cls.NARROW_MIN_CTAS_PER_SM * num_sm:
            shapes = [(base[0], *cls.FULL_GRID_CHUNK)]
        if shapes:
            spec.seeds_rest_on_addresses = True
        return shapes

    @staticmethod
    def _strides_multiple_of(
        env: CompileEnvironment, source: torch.Tensor, elements: int
    ) -> bool:
        """Whether every dimension of ``source`` steps by one element or by
        a whole number of ``elements``."""
        return all(
            source.stride(dim) == 1
            or env.specialized_multiple(source.stride(dim), elements)
            for dim in range(source.ndim)
        )

    @classmethod
    def _line_warp_shapes(
        cls,
        env: CompileEnvironment,
        source: torch.Tensor,
        vec: int,
        rows: tuple[int, int, int],
        one_chunk: tuple[int, int, int] | None,
        whole: int,
        row_lane_choices: Collection[object],
    ) -> list[tuple[int, int, int, int, int, int]]:
        """Twins of the 16-byte shapes with one L2 line of a row per warp.

        The packet is the line's share of a warp's thread
        (``STREAM_LINE_BYTES / WARP_THREADS``: 4 bytes, two elements of a
        16-bit input) and the tile is that warp, so the block width scales
        with the packet (64 columns) and every warp instruction reads exactly
        one line of one row.  The rows keep the geometry of the 16-byte shapes
        with 16 reduction threads: ``rows`` (the measured 16-thread
        shape's reduction threads, chunk and unroll) and ``one_chunk`` (the
        one-chunk seed's, when the reduction has it), so the lane trips follow
        from the reduction's length as theirs do.  TorchInductor lays out its
        looped reduction of such an input the same way (two elements a thread,
        a warp a row's line).  ``(tile threads, reduction threads, rows per
        chunk, lane unroll, vector width, row lanes)`` (row lanes 1 but for
        the one-thread twin below), none when

        - the line's share is no narrower than ``vec`` or under two elements
          (fp32: one element, which nothing sinks); or
        - the rows of ``source`` start inside a line (a stride that is not a
          whole number of lines): a warp's 128 bytes then straddle two lines,
          each shared with the neighboring CTA's warp, which is not the
          layout above.  A rule from that geometry, not a measured loss: no
          such input was timed with a twin.

        Both read ``source`` alone, the input of the one load the reduction
        matches (``strided_reduction``), as the seeds' packet width does
        (``_plan``).  So the order of a kernel's loads of floats counts, and
        that of integers where no float matches: one that streams a second
        input whose rows start inside a line keeps its twins, without a hint
        on that input (below), and gets none when that input's load comes
        first.

        A reduction too short for a 16-thread twin's rows gets none of those:
        ``whole``, the power of two the chunk is clamped to, holds fewer rows
        than the twin's reduction threads times its unroll (under 33 rows
        for the 16-thread shape), so what would run is not the twin's shape
        but a narrower packet of a clamped seed already listed.  (The
        one-thread twin below is for exactly such reductions.)  The caller drops
        a twin wider than the tile's block sizes reach.  The eviction hints
        are the policy helper's at the twin's own block width: a streamed
        input whose one-line rows do not own their line
        (``_rows_own_their_lines``) or that is loaded twice gets none, and
        the twin is seeded without it.

        Measured on B200 with a cold L2 on bf16 [128, 196, 768] token sums
        (two streamed inputs): 15.2-15.7 us with 16 reduction threads at
        every chunk from 16 to 256 rows, against 16.4 us for the 16-byte
        configs three cold searches ended on and 15.9-16.2 us for Inductor's
        kernel; 18.5 to 19.4 us with 8 reduction threads, 18.3 without the
        evict-first policy.  A search that starts from the 16-byte seeds
        rarely gets there: from its 16.9 us incumbent of 8 reduction threads,
        one such search read 23.9 us with the packet alone narrowed to 8
        bytes and 37.0 us at 4, since the block width (and there the
        reduction threads) have to change with it.  A twin seeded without a
        hint can win too: a cold search of the per-chunk Welford partials of
        a bf16 BatchNorm input, which load their input twice, ended in this
        layout (3.04 us in its final selection against 3.46 us for the
        16-byte pick of a search without the twin).

        A reduction of at most ``SINGLE_THREAD_ROWS`` rows (one chunk) also
        gets a twin with one reduction thread: each thread walks every row of
        its two columns in lanes of ``SINGLE_THREAD_ROW_LANES`` rows, so the
        CTA combines nothing across threads.  Over such short rows that
        combine costs more than the reduction threads gain.  Measured on
        GB300 with the L2 flushed before every call, before any search, on
        channels-last BatchNorm + activation means of better-benchmark:
        12.1 us over 49 rows of 960 channels ([512, 49, 960] bf16) against
        16.9 us for the first 16-byte seed and 21.0 us for the 16-thread
        twin; 6.1 against 8.7 and 9.5 us over 49 rows of 1280 channels
        ([128, 49, 1280]); 14.9 against 12.9 and 17.9 us over 49 rows of
        2304 channels, where the 16-byte seed stays ahead.  Over 81 rows
        ([128, 81, 2304]) it took 27.7 against 25.6 and 23.3 us, and over
        196 rows ([128, 196, 1536]) 18.5 against 17.8 and 18.2, so longer
        reductions do not get it.  The row lanes' width (4, 8 or 16 rows),
        lane layout, unroll and CTA order changed those times by under 2%;
        32 or 128 columns per CTA instead of a warp's 64 cost 15-30%.  Of
        two full searches of the first kernel without the twin, one ended in
        its layout (10.9 us) and the other at 13.5 us; stock Inductor takes
        12.3 us.
        """
        itemsize = source.dtype.itemsize
        line_vec = cls.STREAM_LINE_BYTES // (WARP_THREADS * itemsize)
        line_elements = cls.STREAM_LINE_BYTES // itemsize
        if not (
            2 <= line_vec < vec and cls._strides_multiple_of(env, source, line_elements)
        ):
            return []
        shapes = [
            (WARP_THREADS, reduction_threads, chunk, unroll, line_vec, 1)
            for reduction_threads, chunk, unroll in filter(None, (rows, one_chunk))
            if min(chunk, whole) >= reduction_threads * unroll
        ]
        if (
            whole <= cls.SINGLE_THREAD_ROWS
            and cls.SINGLE_THREAD_ROW_LANES in row_lane_choices
        ):
            shapes.append(
                (WARP_THREADS, 1, whole, 1, line_vec, cls.SINGLE_THREAD_ROW_LANES)
            )
        return shapes

    @classmethod
    def _match(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, int, torch.Tensor] | None:
        """``strided_reduction`` of a kernel whose reduction the register tile
        does not take."""
        match = cls.strided_reduction(env, device_ir)
        if match is None or CuteRegisterTileHeuristic.is_eligible(env, device_ir):
            return None
        return match

    @classmethod
    def strided_reduction(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, int, torch.Tensor] | None:
        """``(tile_block_id, reduction_block_id, source)`` when a load of the
        16/32-bit input ``source`` addresses its stride-1 dim with a
        zero-origin tile of the kernel's single grid loop and a strided dim
        with the full slice the kernel's one reduction loop reduces: the first
        such load of a float, else the first of an integer, which may be an
        index or a mask beside a float.

        For a float the kernel's structure decides, never its extents:
        ``cute_vloop_sink`` and ``cute_lane_unroll`` open on it
        (``cute_strided_reduction_sites``), so the search space is the same at
        every extent, though the seeds fit only some.  An integer counts only
        where every launch has the tensors of the kernel with the layout and
        the type of the trace (``accesses_traced_tensors``): the seeds can load,
        store and update any of them in packets, which are wrong for another
        type or at another address.  It opens no knob
        (``cute_strided_integer_sites``)."""
        spec = env.config_spec
        if spec.matmul_facts or len(spec.reduction_loops) != 1:
            return None
        rl_spec = cast("ReductionLoopSpec", spec.reduction_loops[0])
        paths = tile_loop_paths(device_ir, device_ir.graphs)
        if len(paths) != 1 or len(paths[0]) != 1:
            return None
        grid_blocks = set(paths[0][0])
        grid_symbols = {
            _symint_sympy_expr(env.block_sizes[block_id].var): block_id
            for block_id in grid_blocks
        }
        reduction_extent = env.block_sizes[rl_spec.block_id].numel
        integer: tuple[int, int, torch.Tensor] | None = None
        for sequence in (spec.num_threads, spec.cute_vector_widths):
            if not (grid_blocks | {rl_spec.block_id}) <= set(
                sequence.valid_block_ids()
            ):
                return None
        for graph_info in device_ir.graphs:
            for node in graph_info.graph.nodes:
                if node.op != "call_function" or node.target is not language_load:
                    continue
                tensor, subscript = _load_operands(node)
                if not (
                    tensor is not None
                    and isinstance(subscript, (list, tuple))
                    and tensor.dtype in _CUTE_VECTOR_UNROLL_DTYPES
                ):
                    continue
                # Only static strides and structural extent matches: comparing
                # a dynamic size or stride would guard (specialize) it.
                contiguous: int | None = None
                strided_slices = 0
                dim = 0
                for index in subscript:
                    if isinstance(index, torch.fx.Node):
                        index = index.meta.get("val")
                    if index is None:
                        continue
                    if dim >= tensor.ndim:
                        break
                    stride = tensor.stride(dim)
                    if isinstance(index, slice):
                        if not (
                            index == slice(None)
                            and isinstance(stride, int)
                            and stride != 1
                        ):
                            strided_slices = -1
                            break
                        size = tensor.size(dim)
                        if (
                            size if isinstance(size, int) else _symint_sympy_expr(size)
                        ) == reduction_extent:
                            strided_slices += 1
                    elif (
                        isinstance(index, torch.SymInt)
                        and isinstance(stride, int)
                        and stride == 1
                    ):
                        contiguous = grid_symbols.get(_symint_sympy_expr(index))
                    dim += 1
                if (
                    strided_slices == 1
                    and contiguous in grid_blocks
                    and contiguous not in device_ir.noncanonical_task_origin_block_ids
                ):
                    found = cast("int", contiguous), rl_spec.block_id, tensor
                    if tensor.dtype.is_floating_point:
                        return found
                    integer = integer or found
        if integer is None:
            return None
        host_function = device_ir.host_function
        assert host_function is not None
        with host_function:
            return integer if accesses_traced_tensors(device_ir) else None

    @staticmethod
    def _tile_slab_loads(
        env: CompileEnvironment, device_ir: DeviceIR, tile_block_id: int
    ) -> list[tuple[torch.Tensor, int]] | None:
        """The loads that can sink the tile's vector loop, as far as their
        subscripts say: each load that the tile indexes exactly once
        (codegen takes no packet of a load that it indexes twice) and that
        has a slice, which puts the load in a loop under the tile's (a load
        outside every such loop sinks nothing).  A slice that is one
        element by its literal bounds and a static extent is no loop; one
        with a traced or symbolic bound is taken for one.  Its tensor and
        the dim of it that the tile indexes.

        None where the walk cannot read a load's subscript (a tensor index,
        say: codegen takes a gather along the tile as packets by proofs of
        its own, ``_cute_flat_gather_sink_pointer``) or the load is of no
        tensor."""
        tile = _symint_sympy_expr(env.block_sizes[tile_block_id].var)
        loads = []
        for graph_info in device_ir.graphs:
            for node in graph_info.graph.nodes:
                if node.op != "call_function" or node.target is not language_load:
                    continue
                tensor, subscript = _load_operands(node)
                if tensor is None or not isinstance(subscript, (list, tuple)):
                    return None
                sliced = False
                tile_dims = []
                dim = 0
                for index in subscript:
                    if isinstance(index, torch.fx.Node):
                        index = index.meta.get("val")
                    if index is None:
                        continue
                    if dim >= tensor.ndim:
                        return None
                    if isinstance(index, slice):
                        size = tensor.shape[dim]
                        sliced |= not (
                            isinstance(size, int)
                            and all(
                                bound is None or isinstance(bound, int)
                                for bound in (index.start, index.stop, index.step)
                            )
                            and compute_slice_size(index, size) == 1
                        )
                    elif isinstance(index, torch.SymInt):
                        if _symint_sympy_expr(index) == tile:
                            tile_dims.append(dim)
                    elif not isinstance(index, int):
                        return None
                    dim += 1
                if sliced and len(tile_dims) == 1:
                    loads.append((tensor, tile_dims[0]))
        return loads

    @staticmethod
    def _loads_packets(
        env: CompileEnvironment, tensor: torch.Tensor, tile_dim: int, vec: int
    ) -> bool:
        """Whether codegen records a load of ``tensor``, which the tile
        indexes at ``tile_dim``, as a load of ``vec``-element packets for
        the sink pass, by what it asks of a tile access
        (``_cute_sinkable_tile_wrapper``):

        - a dtype with a packet load, and a packet within the byte cap.  A
          bool load is one: its ``vec`` bytes load as one packed integer of
          2, 4 or 8 bytes (``_CUTE_BYTE_PACKET_WIDTHS``);
        - the tile on the tensor's first dim of unit stride, which is
          codegen's own pick (``cute_first_unit_stride_dim``): ``x[:, 0,
          tile]`` of strides ``(columns, 1, 1)`` is not on it.  That dim
          holds more than one element: the tile's index into a dim of one
          is rendered as 0, which is no packet's;
        - the layout that codegen proves of a packet
          (``cute_reduction_vector_layout_aligned``).  Every other stride is
          a whole number of ``vec`` elements, a static dim of one element
          exempt.  A second dim of unit stride is not exempt: a fixed index
          into it (``x[:, tile, 1]`` of two-element unfold windows, whose
          strides end in ``(1, 1)``) moves the loads by one element.  And
          the base pointer is a multiple of the packet's bytes: a view that
          starts at an odd column of fp32 rows takes no packet.  The proof
          reads the residues of the inputs' pointers, sizes and strides that
          every binding is keyed on
          (``register_persistent_vec_alignment_specializations``), a
          symbolic stride's among them.  The binding records them after
          its seeds are made: where none is recorded yet, the example
          inputs are classified for the proof as the binding will classify
          them, and the earlier state is put back (as for a roll,
          ``DeviceIR.config_codegen_graphs``).

        The caller has the host function current, where the proof looks a
        tensor that is no kernel argument up.

        That is the layout of one load.  What the sink pass asks of the
        body beyond it is not asked here: under an ``extra_mask`` that
        differs between the lanes of a packet the load stays scalar, as a
        bool load does under any mask (its packed integer has no predicated
        load), and another operand of the tile's columns that is no packet
        load (an fp64 operand multiplied in as loaded) keeps the tile's
        vector loop where it is.
        """
        size = tensor.shape[tile_dim]
        if not (
            (
                tensor.dtype in _CUTE_VECTOR_UNROLL_DTYPES
                or (tensor.dtype is torch.bool and vec in _CUTE_BYTE_PACKET_WIDTHS)
            )
            and vec * tensor.dtype.itemsize <= _FLAT_GATHER_SINK_MAX_BYTES
            and tile_dim == cute_first_unit_stride_dim(tensor)
            and not (isinstance(size, int) and size == 1)
        ):
            return False
        residues = env.bound_runtime_input_specialization_results
        try:
            if not residues and env.runtime_arg_values_by_name:
                env.snapshot_runtime_input_specialization_results(
                    env.runtime_arg_values_by_name
                )
            return cute_reduction_vector_layout_aligned(env, tensor, tile_dim, vec)
        finally:
            env.bound_runtime_input_specialization_results = residues

    @classmethod
    def _plan(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, int, torch.Tensor, int, int] | None:
        """The match, the seed vector width and the dtype's 16-byte vector
        width when sinking can fire for this binding: the seed width is the
        widest power of two up to the 16-byte vector that divides the
        contiguous tile's extent and every other stride of ``source`` (rows
        of 30522 bf16 elements are only 4-byte aligned: two elements).
        Whether codegen loads packets of a seed's width is asked of each
        seed (``get_seed_configs``, ``_loads_packets``)."""
        match = cls.strided_reduction(env, device_ir)
        if match is None:
            return None
        tile_block_id, _reduction_block_id, source = match
        tile = env.block_sizes[tile_block_id]
        if not isinstance(tile.size, (int, torch.SymInt)):
            # Grid loops of different lengths on one registered block size.
            return None
        full = _CUTE_VECTOR_MAX_BYTES // source.dtype.itemsize
        vec = full
        while vec >= 2 and not (
            env.specialized_multiple(tile.numel, vec)
            and cls._strides_multiple_of(env, source, vec)
        ):
            vec //= 2
        if vec < 2:
            return None
        return (*match, vec, full)

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        """The SM count, for every kernel with the reduction these seeds lay
        out.

        The count sizes the narrow seed (``_narrow_tile_shape``), and
        ``CACHE_SPECIALIZATION_FACTS`` keys only a binding the heuristic
        fired for.  Where no other seed fits (a tile whose block sizes stop
        below the measured shapes' columns), the count decides whether the
        heuristic fires at all: 8192 fp32 columns under blocks of at most 8
        get the narrow seed on 132 SMs, at 8 columns, and none on 114, at
        16.  A binding made where it did not fire would otherwise serve a
        device of the same capability where it does.

        So this returns the count wherever the kernel has the structure
        (``cute_strided_reduction_sites`` or ``cute_strided_integer_sites``,
        which the search surface records), for more kernels than the count
        decides for: the seeds' own gates are not asked, since a gate that
        raised here would fail the bind where the ranked pass skips the
        heuristic.  It is the one fact this heuristic registers; no input
        shape is specialized.  With the heuristics disabled nothing seeds,
        and nothing is returned.
        """
        spec = env.config_spec
        if env.settings.disable_autotuner_heuristics or not (
            spec.cute_strided_reduction_sites or spec.cute_strided_integer_sites
        ):
            return frozenset()
        return frozenset({"device_num_sm"})

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return bool(cls.get_seed_configs(env, device_ir))

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        plan = cls._plan(env, device_ir)
        if plan is None:
            return []
        tile_block_id, reduction_block_id, source, vec, full = plan
        spec = env.config_spec
        integers = not source.dtype.is_floating_point
        if integers and cute_env_state(env).joint_search:
            return []
        block_specs = {item.block_id: item for item in spec.block_sizes}
        tile_fragment = block_specs[tile_block_id]._fragment(spec)
        rl_spec = cast("ReductionLoopSpec", spec.reduction_loops[0])
        chunk_fragment = rl_spec._flat_fragment(spec)
        tile_extent = next_power_of_2(max(1, block_specs[tile_block_id].size_hint))
        others = {
            item.block_id: 1
            for item in spec.block_sizes
            if item.block_id != tile_block_id
        }
        seeds: list[Config] = []
        # A vector narrower than 16 bytes (rows only 4- or 8-byte aligned)
        # takes as many more threads along the tile: each CTA row keeps the
        # bytes, and each CTA the bytes in flight, of the measured shapes.
        widen = full // vec
        # (vector threads along the tile, reduction threads, rows per chunk,
        # lane unroll): measured on B200 for bf16 [512, 784, 120] and
        # [128, 324, 1536] (channels-last BatchNorm-ReLU pool and spatial
        # mean), where 8 reduction threads with an 8-deep unroll keep the
        # most 16-byte loads in flight per thread.
        # The last one's rows (16 reduction threads, 128-row chunks, a
        # 4-deep unroll) are also the line-per-warp twins'.
        sixteen_thread_rows = (16, 128, 4)
        measured = [(16, 8, 128, 8), (32, 8, 64, 8), (16, *sixteen_thread_rows)]
        # The 128-row-chunk shape the one-chunk seed extends.
        base_index = 0
        if widen > 1:
            # A narrow vector seeds the wider tile first: 256 columns per CTA
            # beat 128 on the BERT vocabulary gradient ([16384, 30522] bf16,
            # rows 4-byte aligned; 174.0 against 182.2 us, B200 with a cold
            # L2, Helion-Triton 174.1 us).  8-byte rows take the same order
            # without a measurement.
            measured[0], measured[1] = measured[1], measured[0]
            base_index = 1
        shapes = [
            (
                max(
                    1,
                    min(
                        tile_threads * widen,
                        tile_extent // vec,
                        MAX_THREADS_PER_BLOCK // reduction_threads,
                    ),
                ),
                reduction_threads,
                chunk,
                unroll,
            )
            for tile_threads, reduction_threads, chunk, unroll in measured
        ]
        # The narrow seed joins when the first seed launches too few CTAs;
        # the one-chunk seed extends the 128-row-chunk shape.
        narrow = cls._narrow_tile_shape(
            env, device_ir, tile_block_id, vec, shapes[0][0], rl_spec.size_hint
        )
        if narrow is not None:
            shapes.append(narrow)
            device_threads = cls._narrow_device_threads_shape(
                env, device_ir, tile_block_id, vec, narrow
            )
            if device_threads is not None:
                shapes.append(device_threads)
        base = shapes[base_index]
        whole = next_power_of_2(max(1, rl_spec.size_hint))
        # A reduction short enough for one chunk, past the base shape's
        # 128-row chunks: each reduction thread walks its rows in one fully
        # unrolled pass, every load in flight at once (bf16 [128, 196, 768]
        # token sums: 25.4 us with 16 reduction threads, 26.4 with 8, against
        # 30.9 us for the first seed's 128-row chunks, on B200 with a cold
        # L2).  The unroll sets the thread count: 16 rows a thread.
        one_chunk = (
            (whole // cls.WHOLE_CHUNK_UNROLL, whole, cls.WHOLE_CHUNK_UNROLL)
            if base[2] < whole <= cls.WHOLE_CHUNK_ROWS
            else None
        )
        if one_chunk is not None:
            shapes.append((base[0], *one_chunk))
        if register_tile := CuteRegisterTileHeuristic.is_eligible(env, device_ir):
            # Its persistent layout beats every shape above.
            shapes = []
        shapes += cls._shapes_by_the_grid(
            env, device_ir, tile_block_id, vec, base, narrow, register_tile
        )
        row_lane_choices = (
            spec.cute_vector_widths.block_id_lookup(reduction_block_id)
            ._fragment(spec)
            .choices
        )
        packet_shapes = [(*shape, vec, 1) for shape in shapes]
        if not register_tile:
            packet_shapes += cls._line_warp_shapes(
                env,
                source,
                vec,
                sixteen_thread_rows,
                one_chunk,
                whole,
                row_lane_choices,
            )
        # When even the narrow 1-thread-per-column seed maxes out threads per
        # CTA (MAX_THREADS_PER_BLOCK) and still underfills half the device's
        # SMs (e.g. C=116 bf16 at vec=4 -> 29 CTAs of 1024 threads on 152 SMs),
        # add a half-packet twin (vec // 2) to double grid concurrency.
        if (
            narrow is not None
            and narrow[0] == 1
            and narrow[1] == MAX_THREADS_PER_BLOCK
            and vec >= 4
        ):
            num_sm = _device_num_sm(env)
            extent = spec.block_sizes.block_id_lookup(tile_block_id).size_hint
            other_ctas = _other_block_ctas(env, device_ir, tile_block_id)
            if (
                num_sm is not None
                and num_sm > 0
                and other_ctas is not None
                and other_ctas * -(-extent // vec) < num_sm // 2
            ):
                packet_shapes.append((*narrow, vec // 2, 1))
        # The seeds' packets, the 16-byte shapes' and the twins', that
        # codegen loads: a seed of any other renders the code of its config
        # without ``cute_vloop_sink``.  Every packet stays where a load's
        # subscript is not read, and none where no load can sink the tile's
        # loop (``_tile_slab_loads``).  The layout's proof looks a tensor
        # that is no kernel argument up in the host function, which codegen
        # has current and the seed heuristics do not.
        host_function = device_ir.host_function
        assert host_function is not None
        tile_loads = cls._tile_slab_loads(env, device_ir, tile_block_id)
        with host_function:
            loaded_packets = {
                packet
                for packet in {shape[4] for shape in packet_shapes}
                if tile_loads is None
                or any(
                    cls._loads_packets(env, tensor, tile_dim, packet)
                    for tensor, tile_dim in tile_loads
                )
            }
        hint_streams = spec.supports_config_key("load_eviction_policies")
        for (
            tile_threads,
            reduction_threads,
            chunk,
            unroll,
            packet,
            row_lanes,
        ) in packet_shapes:
            if packet not in loaded_packets:
                continue
            columns = tile_threads * packet
            # A chunk that reaches the reduction's length (a measured shape's
            # over at most 128 rows, the narrow seed's over up to 1024) is
            # clamped to the reduction's power of two: the seed runs the
            # reduction in one pass, where that pass stays a rolled loop
            # (``_full_extent_chunk``: from 8 rows; a shorter reduction runs
            # persistent and nothing sinks).  These seeds give short
            # reductions the sunk, unrolled layouts, and better-benchmark's
            # channels-last BatchNorm chain (var_mean_var_mean_mean_0efb69a14422:
            # 128-row partials, a 49-row combine and spatial mean) ran in 25.3 us
            # at the configs autotuned with them, against 32.3 us without
            # (B200, L2 cleared before every call).
            chunk = min(chunk, whole)
            if not (
                tile_fragment.low <= columns <= tile_fragment.high
                and chunk_fragment.low <= chunk <= chunk_fragment.high
                and (chunk < rl_spec.size_hint or chunk == rl_spec._full_extent_chunk())
            ):
                continue
            # A clamped chunk can hold fewer rows than the shape's threads
            # walk: the seed records what runs, at most one reduction thread
            # a row and a lane unroll no deeper than each thread's rows.
            reduction_threads = min(reduction_threads, chunk)
            unroll = min(unroll, chunk // reduction_threads)
            values: dict[str, object] = {
                "block_sizes": _seq_config_list(
                    spec.block_sizes, {**others, tile_block_id: columns}
                ),
                "num_threads": _seq_config_list(
                    spec.num_threads,
                    {
                        **others,
                        tile_block_id: tile_threads,
                        reduction_block_id: reduction_threads,
                    },
                ),
                "cute_vector_widths": _seq_config_list(
                    spec.cute_vector_widths,
                    {tile_block_id: packet, reduction_block_id: row_lanes},
                ),
                "reduction_loops": [chunk],
                "cute_vloop_sink": True,
                "cute_lane_unroll": unroll,
            }
            if hint_streams:
                # The strided input is streamed through once: its lines go
                # evict-first so the seed keeps the L2 lines it does not own.
                policies = _cute_streaming_input_cache_policies(
                    spec,
                    device_ir,
                    Config.from_dict(values),
                    reduction_block_id,
                    tile_block_id,
                    columns,
                    cls.STREAM_LINE_BYTES,
                )
                if any(policies):
                    values["load_eviction_policies"] = policies
            seeds.append(Config.from_dict(values))
        if seeds and integers:
            spec.seeds_rest_on_addresses = True
        return dedupe_configs(seeds)


def _reduction_chunk_size(size_hint: int, max_chunk: int | None) -> int:
    return prev_power_of_2(size_hint // 2, max_chunk)


class CuteReductionWideChunkHeuristic(AutotunerHeuristic):
    """Seed prev_power_of_2(min(size_hint // 2, max_reduction_loop)).

    For large N this lattice (few outer iters, large lane_extent) tends to
    schedule better than the narrow-chunk lattice (many outer iters,
    lane_extent=1) on B200 — the SASS is dominated by per-iter scheduling
    bubbles in the narrow case, while the wide case lets the compiler
    overlap the load/compute/store traffic across the unrolled lane
    iterations. Only applies when the rounded chunk exceeds max_threads.
    """

    name = "cute_reduction_wide_chunk"
    backend = "cute"
    priority = 31

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        if not _is_canonical_sole_row_reduction(env, device_ir):
            return False
        spec = env.config_spec
        rl_spec = cast("ReductionLoopSpec", spec.reduction_loops[0])
        max_threads = spec.max_reduction_threads or 1024
        return (
            _reduction_chunk_size(rl_spec.size_hint, spec.max_reduction_loop)
            > max_threads
        )

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        spec = env.config_spec
        rl_spec = cast("ReductionLoopSpec", spec.reduction_loops[0])
        size_hint = rl_spec.size_hint
        chunk = _reduction_chunk_size(size_hint, spec.max_reduction_loop)
        seed: dict[str, Any] = {
            "block_sizes": [1],
            "num_threads": _seq_config_list(spec.num_threads, {}),
            "reduction_loops": [chunk],
        }
        vec = _cute_seed_vec_width(env, rl_spec, device_ir)
        if vec > 1:
            seed["cute_vector_widths"] = _seq_config_list(
                spec.cute_vector_widths, {rl_spec.block_id: vec}
            )
        return Config(**seed)


class CuteRolledRowLadderHeuristic(AutotunerHeuristic):
    """Quack-style ladder seed for rolled row reductions (layernorm /
    rmsnorm family): moderate threads-per-row that grow with the row width,
    128-bit vectorized strided lanes, and a wide loop chunk.

    Measured on B200 bf16 rows (see benchmarks/cute/layernorm_plan.md):
    threads-per-row 32 @ N<=2k, 128 @ <=8k, 256 @ <=32k, 512 @ <=64k, and
    the chunk-derived maximum beyond; rows-per-CTA fills the CTA to >=128
    threads for narrow rows.  The reload choice is left at "auto" (register
    fragment up to 64 elements/thread, gmem/L2 reload beyond), which
    matched the hand-tuned best at every measured width.
    """

    name = "cute_rolled_row_ladder"
    backend = "cute"
    priority = 36
    MAX_CHUNK = 65536

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return _is_canonical_sole_row_reduction(env, device_ir)

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        spec = env.config_spec
        rl_spec = cast("ReductionLoopSpec", spec.reduction_loops[0])
        size_hint = rl_spec.size_hint
        vec = _cute_seed_vec_width(env, rl_spec, device_ir)
        if size_hint <= 2048:
            threads_per_row = 32
        elif size_hint <= 8192:
            threads_per_row = 128
        elif size_hint <= 32768:
            threads_per_row = 256
        elif size_hint <= 65536:
            threads_per_row = 512
        else:
            threads_per_row = 0  # auto: chunk-derived (1024)
        rows_per_cta = max(1, 128 // threads_per_row) if threads_per_row else 1
        if rows_per_cta > 1 and not _block_size_value_reachable(spec, 0, rows_per_cta):
            rows_per_cta = 1
        max_chunk = cls.MAX_CHUNK
        if spec.max_reduction_loop is not None:
            max_chunk = min(max_chunk, spec.max_reduction_loop)
        chunk = _reduction_chunk_size(size_hint, max_chunk)
        chunk = max(chunk, max(threads_per_row, 1) * max(vec, 1))
        if chunk < 2 or chunk >= size_hint or chunk > max_chunk:
            return None
        rdim_id = rl_spec.block_id
        tile_id = spec.block_sizes[0].block_id
        nt_overrides: dict[int, object] = {tile_id: rows_per_cta}
        if threads_per_row:
            nt_overrides[rdim_id] = threads_per_row
        seed: dict[str, Any] = {
            "block_sizes": [rows_per_cta],
            "num_threads": _seq_config_list(spec.num_threads, nt_overrides),
            "reduction_loops": [chunk],
            "cute_lane_layouts": _seq_config_list(
                spec.cute_lane_layouts, {rdim_id: "strided"}
            ),
        }
        if vec > 1:
            seed["cute_vector_widths"] = _seq_config_list(
                spec.cute_vector_widths, {rdim_id: vec}
            )
        return Config(**seed)


class CuteRolledRowLoadsFirstHeuristic(AutotunerHeuristic):
    """Seed Triton's rolled-row shape for row kernels that store a row.

    A row-store sweep (a cross-entropy backward, softmax's normalize) is
    bound by its loads in flight: 64 threads walk a 2048-element chunk, and
    the loads-first lane unroll (``cute_lane_unroll``) issues 16 lanes' loads
    before any store, Helion-Triton's 2-warp, 32-elements-per-thread block.
    The lanes are as wide as every row the sweeps load or store along the
    reduced dim is aligned for, at most two elements (``_lane_vector``): a
    vector lane walks a row whose start the packet cannot reach
    element by element at the vector's stride, 8x the L1 wavefronts at
    16-byte packets.  Measured on B200 (cold L2): better-benchmark's BART
    cross-entropy backward (``[8192, 50265]`` bf16 rows at odd offsets)
    672 us with unvectorized lanes, 1206 us at 128 threads and 16-byte
    packets (Helion-Triton 733); BERT's masked-LM backward (rows of 30522
    elements, 4-byte aligned) 724 us with two-wide lanes (Helion-Triton 733).
    """

    name = "cute_rolled_row_loads_first"
    backend = "cute"
    priority = 94
    CHUNK = 2048
    THREADS = 64
    UNROLL = 16
    # Wider lanes have not measured better on these sweeps.
    MAX_LANE_VECTOR = 2

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        # Structure only: the seed makes ``cute_lane_unroll`` searchable, and
        # the search space must not change with the shape.  A row shorter
        # than the chunk normalizes the seed to a persistent row, which keeps
        # the lane vector, and the unroll only where normalization finds a
        # lane loop that takes it (``_cute_config_forms_lane_loop``): one
        # more candidate.  No reduction is required: a row-store sweep
        # without one (a cross-entropy backward whose one-hot sum is folded
        # away, ``out[tile, :] = f(x[tile, :])``) is the same loads-bound
        # walk.  For the same reason a kernel whose rows the layout does not
        # fit (``_row_tile_groups``) stays eligible, for the knob alone
        # (``get_seed_config``).
        if not is_canonical_row_reduction(env):
            return False
        spec = env.config_spec
        rl_spec = cast("ReductionLoopSpec", spec.reduction_loops[0])
        return rl_spec.block_id in spec.num_threads.valid_block_ids() and any(
            "store" in ops for ops in _rolled_row_sweeps(device_ir)
        )

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        if not _is_sole_row_reduction(env, device_ir):
            # The lowering refuses the row layout beside a second reduced
            # block, and a block size off the row tiles is no row axis.  The
            # seed keeps the knob on the default layout: the search surface
            # opens ``cute_lane_unroll`` on a seed that sets it
            # (``cute_flat_fields``), so declining would close the knob on
            # these kernels.  Where the default layout forms no lane loop
            # that takes the unroll, normalization sets it back to 1 and the
            # candidate is the default config.
            return Config(cute_lane_unroll=cls.UNROLL)
        spec = env.config_spec
        rl_spec = cast("ReductionLoopSpec", spec.reduction_loops[0])
        rdim_id = rl_spec.block_id
        tile_id = spec.block_sizes[0].block_id
        chunk = cls.CHUNK
        if spec.max_reduction_loop is not None:
            chunk = min(chunk, spec.max_reduction_loop)
        seed: dict[str, Any] = {
            "block_sizes": [1],
            "num_threads": _seq_config_list(
                spec.num_threads, {tile_id: 1, rdim_id: cls.THREADS}
            ),
            "reduction_loops": [chunk],
            "cute_lane_unroll": cls.UNROLL,
        }
        vec = cls._lane_vector(env, device_ir, rdim_id)
        if vec > 1 and rdim_id in spec.cute_vector_widths.valid_block_ids():
            seed["cute_vector_widths"] = _seq_config_list(
                spec.cute_vector_widths, {rdim_id: vec}
            )
        return Config(**seed)

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        """The seed, and when the chunk leaves a partial last one, the seed
        under ``cute_proven_bounds``: its complete chunks then run apart and
        lose their bounds predicates (``peel_partial_chunks``), 21.25 instead
        of 24.6 instructions per element in BERT's folded cross-entropy
        backward (30522 = 14 * 2048 + 1850).

        A row shorter than the chunk also gets the seed with the chunk of the
        row's own power of two, one trip of the rolled loop, which the seed
        cannot express: its chunk normalizes such a row to a persistent one.
        Both forms render beside a buffer the kernel updates in place behind
        its reduction (a BatchNorm's running statistics), the persistent
        row's write-back behind a CTA barrier (``insert_deferred_barriers``).
        A BatchNorm over an NCHW [8, 2048, 7, 7] bf16 image (rows of 392
        elements, better-benchmark's var_mean_0c1c9fc832f4_c99f0cec) runs
        the one-trip seed in 4.13 us on GB300, where its other seeds take
        8.5-10.2 us and two full searches ended at 3.90 and 4.86."""
        seed = cls.get_seed_config(env, device_ir)
        if seed is None:
            return []
        if not _is_sole_row_reduction(env, device_ir):
            # The knob alone: no chunk to peel.
            return [seed]
        spec = env.config_spec
        rl_spec = cast("ReductionLoopSpec", spec.reduction_loops[0])
        extent = env.specialize_expr(env.block_sizes[rl_spec.block_id].numel)
        chunk = cast("list[int]", seed.config["reduction_loops"])[0]
        if not isinstance(extent, (int, sympy.Integer)):
            return [seed]
        if int(extent) < chunk:
            trip = next_power_of_2(int(extent))
            if trip == chunk:
                return [seed]
            return [seed, Config.from_dict({**seed.config, "reduction_loops": [trip]})]
        if (
            not spec.cute_proven_bounds_enabled
            or int(extent) == chunk
            or int(extent) % chunk == 0
        ):
            return [seed]
        return [seed, Config.from_dict({**seed.config, "cute_proven_bounds": True})]

    @classmethod
    def _lane_vector(
        cls, env: CompileEnvironment, device_ir: DeviceIR, rdim_id: int
    ) -> int:
        """The seed's lane vector (see the class docstring): a row is a load
        or store whose unit-stride dim is indexed by a slice spanning the
        reduced extent, aligned for the vector when the slice's start and the
        tensor's other strides are multiples of it (``_row_starts_aligned``).
        A dynamic stride counts only when the bound kernel is keyed on exact
        input metadata (``input_tensor_metadata``, which this seed does not
        request; another heuristic may): otherwise the lanes stay
        unvectorized.  The base pointer is not read: the bind records the
        inputs' base residues only after the seeds, so a view whose rows
        start off a packet boundary at a storage offset still gets the
        vector, and its lanes then load element by element.  A performance
        seed only: the generated code proves its own packets."""
        from ....device_ir import ReductionLoopGraphInfo

        extent = env.block_sizes[rdim_id].size
        if not isinstance(extent, (int, torch.SymInt)):
            return 1
        rows: list[tuple[torch.Tensor, int, object]] = []
        for graph_info in device_ir.graphs:
            if not isinstance(graph_info, ReductionLoopGraphInfo):
                continue
            for node in graph_info.graph.nodes:
                if (
                    node.op != "call_function"
                    or node.target not in (language_load, language_store)
                    or len(node.args) < 2
                    or not isinstance(node.args[0], torch.fx.Node)
                    or not isinstance(node.args[1], (list, tuple))
                ):
                    continue
                tensor = node.args[0].meta.get("val")
                indices = [index for index in node.args[1] if index is not None]
                if not isinstance(tensor, torch.Tensor) or len(indices) != tensor.ndim:
                    continue
                for dim, index in enumerate(indices):
                    stride = tensor.stride(dim)
                    if (
                        isinstance(index, slice)
                        and index.step in (None, 1)
                        and isinstance(stride, int)
                        and stride == 1
                        and env.known_equal(
                            compute_slice_size(index, tensor.shape[dim]), extent
                        )
                    ):
                        start = normalize_slice(index, tensor.shape[dim]).start
                        rows.append((tensor, dim, 0 if start is None else start))
        if not rows:
            return 1
        vec = min(
            cls.MAX_LANE_VECTOR,
            *(
                _cute_tile_seed_vec_width_for_dtype(tensor.dtype)
                for tensor, _, _ in rows
            ),
        )
        # Two elements at most: aligned for two, or unvectorized.
        if vec > 1 and not all(
            _row_starts_aligned(env, tensor, dim, start, vec)
            for tensor, dim, start in rows
        ):
            vec = 1
        return vec


def _stride_one_loads(
    graph: torch.fx.Graph,
    among: Collection[torch.fx.Node] | None = None,
    *,
    stores: bool = False,
) -> list[tuple[torch.Tensor, list[sympy.Expr | None], int]]:
    """``(tensor, sizes, unit_dim)`` for each load in ``graph`` of a tensor
    (each of ``among`` only, when given; each store instead with
    ``stores``) and each dimension ``unit_dim`` that may be its stride-1
    dimension (``stride_one_dims``).  ``sizes`` are the loaded (stored)
    value's sizes as sympy expressions per dimension of the tensor
    (``None`` where static, or where a scalar index drops the dimension), so
    a tile's symbol names the dimension it walks.  The subscripts align
    them: a scalar index (``bias[0, ...]``) takes no dimension of the value,
    a ``None`` axis one of the tensor."""
    loads = []
    for node in graph.nodes:
        if (
            node.op != "call_function"
            or node.target is not (language_store if stores else language_load)
            or (among is not None and node not in among)
            or len(node.args) < (3 if stores else 2)
            or not isinstance(node.args[0], torch.fx.Node)
            or not isinstance(node.args[1], (list, tuple))
        ):
            continue
        stored = node.args[2] if stores else node
        tensor = node.args[0].meta.get("val")
        value = stored.meta.get("val") if isinstance(stored, torch.fx.Node) else None
        if not (isinstance(tensor, torch.Tensor) and isinstance(value, torch.Tensor)):
            continue
        sizes: list[sympy.Expr | None] = []
        position = 0
        for index in node.args[1]:
            if index is None:
                position += 1
                continue
            val = index.meta.get("val") if isinstance(index, torch.fx.Node) else index
            size = value.shape[position] if position < value.ndim else None
            if isinstance(val, int) or (
                isinstance(val, torch.SymInt)
                and not (
                    isinstance(size, torch.SymInt)
                    and _symint_sympy_expr(size) == _symint_sympy_expr(val)
                )
            ):
                # A scalar index, not a tile: the value has no such dimension.
                sizes.append(None)
                continue
            if isinstance(val, torch.Tensor) and val.ndim != 1:
                break
            position += 1
            sizes.append(
                _symint_sympy_expr(size) if isinstance(size, torch.SymInt) else None
            )
        else:
            if position == value.ndim and len(sizes) == tensor.ndim:
                loads.extend((tensor, sizes, unit) for unit in stride_one_dims(tensor))
    return loads


def _packet_lanes(
    env: CompileEnvironment, tensor: torch.Tensor, unit: int, lane_block: int
) -> int | None:
    """The lanes of one ``cute_grid_lane_jam`` packet of ``tensor``, tiled by
    ``lane_block``: the elements of the widest vector load
    (``_CUTE_VECTOR_MAX_BYTES``), halved until they divide the lane block's
    extent (the jam's lane index is then unmasked) and ``tensor``'s stride-1
    extent (the lanes' elements are then one packet: 12 bf16 heads take 4
    lanes, not 8), and until its other strides are multiples of them, as the
    jam checks (``cute_vector_strides_aligned``; the base pointer is the
    bound kernel's, which the jam checks itself).  None when either extent is
    symbolic: the jam proves the lanes unmasked on static values only and
    leaves the lane loop of a dynamic shape rolled.  One lane (an odd head
    count) still counts, so that the knob the seed makes searchable is
    searchable at every static shape (``autotune_multi`` needs one search
    space)."""
    extents = [env.block_sizes[lane_block].numel, tensor.shape[unit]]
    if not all(isinstance(extent, (int, sympy.Integer)) for extent in extents):
        return None
    lanes = max(1, _CUTE_VECTOR_MAX_BYTES // tensor.dtype.itemsize)
    while lanes > 1 and (
        any(int(extent) % lanes for extent in extents)
        or not cute_vector_strides_aligned(env, tensor, unit, lanes)
    ):
        lanes //= 2
    return lanes


# The keys of a jammed tile, at most.
_KEY_CHUNK = 1024


def _key_chunk(keys: int, vec: int) -> int:
    """The tile of an axis of ``keys`` elements that ``cute_grid_lane_jam``
    reads in ``vec``-wide packets (a device loop's keys, or the privatized
    scatter's grid tile, ``CutePrivatizeAtomicsHeuristic._jam_seed``): up to
    ``_KEY_CHUNK``, the largest power of two that divides ``keys`` while it
    still gives the tile a warp of packets (768 keys take 256), so that the
    tile is unmasked, which the jam needs; else the next power of two, whose
    masked tile the jam leaves rolled."""
    chunk = min(_KEY_CHUNK, next_power_of_2(keys))
    divisor = chunk
    while keys % divisor:
        divisor //= 2
    return divisor if divisor == chunk or divisor >= 32 * vec else chunk


class CuteGridLaneJamHeuristic(AutotunerHeuristic):
    """Seed the rows of a row-innermost operand as one thread's jammed lanes.

    T5's relative-position softmax adds a ``[batch, q, k, heads]`` bias, viewed
    ``[batch, heads, q, k]``, to the scores in device loops over the keys.  A
    head per thread gathers its head of each key two bytes at a 16-byte
    stride, and the kernel is bound by L1 wavefronts.  This seed tiles as many
    heads as one 16-byte packet of that operand holds per CTA, as one thread's
    lane loop (``num_threads`` 1 on the head axis), puts the keys of each
    device loop on threads of 16-byte packets and turns on
    ``cute_grid_lane_jam``, which loads the heads of one key in a single
    vector and reduces the heads together.
    """

    name = "cute_grid_lane_jam"
    backend = "cute"
    priority = 97

    @classmethod
    def _plan(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, int, dict[int, int]] | None:
        """``(grid_block_id, lanes, widths)``: a tensor some device loop
        loads with its stride-1 dimension tiled by the root grid axis
        ``grid_block_id`` (in ``lanes`` lanes of one packet,
        ``_packet_lanes``), beside a load of a tensor whose stride-1
        dimension that loop walks, and the vector width of each device loop
        (``widths``): one packet of the tensors it walks, the scores rather
        than the bias.  Every device loop must be a single tile directly in
        the root that walks some tensor: the seed puts each loop's chunk on
        threads of its own, which a nested loop would multiply, and a loop
        over strided elements takes no packets.  A dynamic shape, whose
        packet the jam cannot prove, gets no seed (``_packet_lanes``)."""
        from ....device_ir import ForLoopGraphInfo
        from ....device_ir import ReductionLoopGraphInfo

        spec = env.config_spec
        if (
            spec.matmul_facts
            or spec.reduction_loops
            or len(device_ir.grid_block_ids) != 1
        ):
            return None
        grid = device_ir.grid_block_ids[0]
        paths = tile_loop_paths(device_ir, device_ir.graphs)
        if not paths or any(len(path) != 2 or len(path[1]) != 1 for path in paths):
            return None
        symbols = {
            _symint_sympy_expr(env.block_sizes[block_id].var): block_id
            for block_id in grid
        }
        operand: tuple[int, torch.Tensor, int] | None = None
        walked: dict[int, list[tuple[torch.Tensor, int]]] = {}
        for graph in device_ir.graphs:
            if (
                not isinstance(graph, ForLoopGraphInfo)
                or isinstance(graph, ReductionLoopGraphInfo)
                or len(graph.block_ids) != 1
            ):
                continue
            loop_block = graph.block_ids[0]
            loop_symbol = _symint_sympy_expr(env.block_sizes[loop_block].var)
            lane_operands: list[tuple[int, torch.Tensor, int]] = []
            for tensor, sizes, unit in _stride_one_loads(graph.graph):
                symbol = sizes[unit]
                if symbol == loop_symbol:
                    walked.setdefault(loop_block, []).append((tensor, unit))
                elif symbol is not None and symbol in symbols:
                    lane_operands.append((symbols[symbol], tensor, unit))
            if operand is None and loop_block in walked and lane_operands:
                # A tensor the loop walks along another of its candidate
                # dimensions (the scores at one query and one key) only when
                # no other tensor is a lane operand.
                walking = {id(tensor) for tensor, _ in walked[loop_block]}
                operand = min(lane_operands, key=lambda lane: id(lane[1]) in walking)
        loops = {item.block_id for item in spec.block_sizes} - set(grid)
        if operand is None or not loops <= walked.keys():
            return None
        lane_block, tensor, unit = operand
        lanes = _packet_lanes(env, tensor, unit, lane_block)
        if lanes is None:
            return None
        widths = {
            block_id: max(
                1,
                min(
                    _CUTE_VECTOR_MAX_BYTES // walk.dtype.itemsize
                    for walk, _ in walked[block_id]
                ),
            )
            for block_id in loops
        }
        return lane_block, lanes, widths

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        spec = env.config_spec
        return cls._plan(env, device_ir) is not None and all(
            item.block_id in sequence.valid_block_ids()
            for sequence in (spec.num_threads, spec.cute_vector_widths)
            for item in spec.block_sizes
        )

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        plan = cls._plan(env, device_ir)
        if plan is None:
            return None
        lane_block, lanes, vectors = plan
        spec = env.config_spec
        blocks: dict[int, int] = {}
        threads: dict[int, int] = {}
        widths: dict[int, int] = {}
        for item in spec.block_sizes:
            block_id = item.block_id
            if block_id == lane_block:
                blocks[block_id] = lanes
                threads[block_id] = 1
            elif block_id not in vectors:
                blocks[block_id] = 1
                threads[block_id] = 1
            else:
                vec = vectors[block_id]
                chunk = _key_chunk(item.size_hint, vec)
                blocks[block_id] = chunk
                threads[block_id] = max(1, chunk // vec)
                widths[block_id] = min(vec, chunk)
        seed: dict[str, Any] = {
            "block_sizes": [blocks[item.block_id] for item in spec.block_sizes],
            "num_threads": _seq_config_list(spec.num_threads, threads),
            "cute_vector_widths": _seq_config_list(spec.cute_vector_widths, widths),
            "cute_grid_lane_jam": True,
        }
        return Config(**seed)


# Threads along the lane axis of a ``CuteJammedColumnStoreHeuristic`` seed,
# each with one packet's lanes: 8 and 4 (x tiles of 64 and 32 bf16 columns),
# then the fallbacks that keep a seed at every static shape.
_COLUMN_STORE_THREADS = (8, 4)
_COLUMN_STORE_FALLBACK_THREADS = (2, 1)
# The CTA a ``CuteJammedColumnStoreHeuristic`` seed may ask for.
_COLUMN_STORE_MAX_THREADS = 1024


class CuteJammedColumnStoreHeuristic(_SeedListHeuristic):
    """Seed jammed lanes where a device loop loads along its own axis and
    stores along a grid axis.

    better-benchmark's 471fe712 (``out0[y, r, x] = in0[y, r, x] * c`` and the
    sum over r) reads ``in0`` contiguous along r and writes ``out0``
    contiguous along x.  Its searched configs put one x per thread and r on
    32-byte packets: every ``out0`` store is 2 bytes, the warp's store
    requests outnumber its loads by 16 to 1 and it stalls on the store queue
    (ncu: lg_throttle 3083 cycles per warp against Triton's 86).  This seed
    gives each thread one packet's x as blocked grid lanes (8 bf16), puts the
    loop's chunk on threads of 32-byte packets along r and turns on
    ``cute_grid_lane_jam``: the lanes' loads of one x stay 32-byte packets
    along r, and the lanes' stores of one r become one 16-byte packet along
    x (``jam_grid_lanes._vectorize_stores``), a transpose in registers.  On a
    GB300 that took 471fe712's kernel from 16.2-17.4 us to 14.3 (64 columns
    on 8 threads) and G02's 687c0b28 from 4.98 to 4.58 (32 on 4); two seeds
    give both tiles.  It plants where a tile loop directly in the root loads
    a tensor whose stride-1 dimension the loop walks and stores a tensor
    whose stride-1 dimension a grid axis tiles (``_plan``), at every static
    shape: the tiles that divide the lane axis, else the widest of
    ``_COLUMN_STORE_FALLBACK_THREADS`` that does (one thread of
    ``_packet_lanes`` lanes always does), so that the knob is searchable at
    every shape (``autotune_multi`` needs one search space).  The loop's
    packets are the widest the target moves (32 bytes from sm_100, 16
    before), and a seed's CTA stays within ``_COLUMN_STORE_MAX_THREADS``.
    The jam proves the rest and leaves anything else rolled."""

    name = "cute_jammed_column_store"
    priority = 110

    @classmethod
    def _plan(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, int, int, int] | None:
        """``(lane_block, lanes, loop_block, width)``: the grid axis whose
        tile a device loop's store has on its tensor's stride-1 dimension,
        the lanes of one packet of that tensor along it, the loop's block and
        the loop's vector width (the target's widest packet of the tensors it
        loads along its own axis, within the vector width choices).  One
        root, one device loop directly in it, both a walked load and such a
        store in the loop, static lanes; None else."""
        from ....device_ir import ForLoopGraphInfo
        from ....device_ir import ReductionLoopGraphInfo

        spec = env.config_spec
        if (
            spec.matmul_facts
            or spec.reduction_loops
            or len(device_ir.grid_block_ids) != 1
        ):
            return None
        grid = device_ir.grid_block_ids[0]
        paths = tile_loop_paths(device_ir, device_ir.graphs)
        if not paths or any(len(path) != 2 or len(path[1]) != 1 for path in paths):
            return None
        symbols = {
            _symint_sympy_expr(env.block_sizes[block_id].var): block_id
            for block_id in grid
        }
        loops = [
            graph
            for graph in device_ir.graphs
            if isinstance(graph, ForLoopGraphInfo)
            and not isinstance(graph, ReductionLoopGraphInfo)
            and len(graph.block_ids) == 1
        ]
        if len(loops) != 1:
            return None
        (loop,) = loops
        loop_block = loop.block_ids[0]
        loop_symbol = _symint_sympy_expr(env.block_sizes[loop_block].var)
        walked = [
            tensor
            for tensor, sizes, unit in _stride_one_loads(loop.graph)
            if sizes[unit] == loop_symbol
        ]
        stored: list[tuple[int, torch.Tensor, int]] = []
        for tensor, sizes, unit in _stride_one_loads(loop.graph, stores=True):
            symbol = sizes[unit]
            if symbol is not None and symbol in symbols:
                stored.append((symbols[symbol], tensor, unit))
        if not walked or not stored:
            return None
        lane_block, tensor, unit = stored[0]
        lanes = _packet_lanes(env, tensor, unit, lane_block)
        if lanes is None:
            return None
        # One packet of the widest the target moves (32 bytes from sm_100,
        # 16 before) per lane of the loop, within the vector width choices.
        packet_bytes = target_facts.widest_packet_bytes(spec.target_device_capability)
        width = max(
            1,
            min(
                max(_CUTE_VECTOR_WIDTH_CHOICES),
                *(packet_bytes // walk.dtype.itemsize for walk in walked),
            ),
        )
        return lane_block, lanes, loop_block, width

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        spec = env.config_spec
        return cls._plan(env, device_ir) is not None and all(
            item.block_id in sequence.valid_block_ids()
            for sequence in (spec.num_threads, spec.cute_vector_widths)
            for item in spec.block_sizes
        )

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config] | None:
        plan = cls._plan(env, device_ir)
        if plan is None:
            return None
        lane_block, lanes, loop_block, width = plan
        spec = env.config_spec
        extents = {item.block_id: item.size_hint for item in spec.block_sizes}
        chunk = _key_chunk(extents[loop_block], width)
        loop_threads = max(1, chunk // width)

        def fits(lane_threads: int) -> bool:
            # The jam needs the lane axis unmasked (a tile that divides it),
            # and the CTA no more than its thread limit.
            return (
                extents[lane_block] % (lanes * lane_threads) == 0
                and lane_threads * loop_threads <= _COLUMN_STORE_MAX_THREADS
            )

        choices = [t for t in _COLUMN_STORE_THREADS if fits(t)]
        if not choices:
            # A seed at every static shape keeps the knob searchable there
            # (``autotune_multi`` needs one search space): the widest
            # fallback the lane axis takes unmasked (one thread of
            # ``lanes``, which divide it, always does).
            choices = [next(t for t in _COLUMN_STORE_FALLBACK_THREADS if fits(t))]
        seeds: list[Config] = []
        for lane_threads in choices:
            tile = lanes * lane_threads
            blocks: dict[int, int] = {}
            threads: dict[int, int] = {}
            widths: dict[int, int] = {}
            layouts: dict[int, str] = {}
            for item in spec.block_sizes:
                block_id = item.block_id
                layouts[block_id] = "blocked"
                if block_id == lane_block:
                    blocks[block_id] = tile
                    threads[block_id] = lane_threads
                elif block_id == loop_block:
                    blocks[block_id] = chunk
                    threads[block_id] = loop_threads
                    widths[block_id] = min(width, chunk)
                else:
                    blocks[block_id] = 1
                    threads[block_id] = 1
            seed: dict[str, Any] = {
                "block_sizes": [blocks[item.block_id] for item in spec.block_sizes],
                "num_threads": _seq_config_list(spec.num_threads, threads),
                "cute_vector_widths": _seq_config_list(spec.cute_vector_widths, widths),
                "cute_lane_layouts": _seq_config_list(spec.cute_lane_layouts, layouts),
                "cute_grid_lane_jam": True,
            }
            seeds.append(Config(**seed))
        return seeds


# The operations whose results ``fuse_two_pass_loads`` carries from a looped
# reduction's sweep to the later ones under ``register`` reloads, as aten ops
# (``sweep_values.TRANSCENDENTALS``; sigmoid lowers through exp), besides pure
# scalar inline asm (``_sweep_cost``).
_SWEEP_CARRIED_OPS = frozenset(
    (
        torch.ops.aten.exp.default,
        torch.ops.aten.exp2.default,
        torch.ops.aten.log.default,
        torch.ops.aten.log2.default,
        torch.ops.aten.tanh.default,
        torch.ops.aten.erf.default,
        torch.ops.aten.sigmoid.default,
    )
)


def _sweep_cost(node: torch.fx.Node) -> int:
    """The instructions ``fuse_two_pass_loads`` counts for ``node`` when it
    weighs carrying a value built from it to a later sweep
    (``sweep_values.heavy_cost``): a transcendental's, or a pure scalar inline
    asm's own count (the Philox chain of a word0 ``hl.rand`` draw), else 0."""
    if node.target in _SWEEP_CARRIED_OPS:
        return _TRANSCENDENTAL_COST
    if node.target is inline_asm_elementwise and len(node.args) == 6:
        asm, constraints, _, _, pure, pack = node.args
        if (
            pack == 1
            and isinstance(asm, str)
            and isinstance(constraints, str)
            and isinstance(pure, bool)
        ):
            return _pure_asm_instructions(asm, constraints, pure) or 0
    return 0


def _sweep_value_key(
    node: torch.fx.Node, memo: dict[torch.fx.Node, int], table: dict[object, int]
) -> int:
    """``node``'s value number in a sweep's graph, comparable across the
    sweeps of one looped reduction that share ``table``: a load by its
    tensor and subscript, an input by its name, any other node by its target
    and its operands, nodes by their numbers also inside lists (a subscript,
    an asm's operands).  Numbers rather than nested keys, so that comparing
    two values costs one comparison per operand however many paths reach a
    shared one.  Callers number a graph's nodes in order, so that each call
    finds its operands numbered."""

    def operand(arg: object) -> object:
        if isinstance(arg, torch.fx.Node):
            return _sweep_value_key(arg, memo, table)
        if isinstance(arg, (list, tuple)):
            return tuple(map(operand, arg))
        return repr(arg)

    if node not in memo:
        key: object
        if node.op == "placeholder":
            key = ("input", node.name)
        elif node.target is language_load and isinstance(node.args[0], torch.fx.Node):
            key = ("load", id(node.args[0].meta.get("val")), operand(node.args[1]))
        else:
            key = (
                str(node.target),
                tuple(map(operand, node.args)),
                repr(sorted(node.kwargs.items())),
            )
        memo[node] = table.setdefault(key, len(table))
    return memo[node]


def _cached_sweep_values(device_ir: DeviceIR, block_id: int) -> int:
    """The values each lane's sweeps of the looped reduction over
    ``block_id`` cache for the later ones under ``register`` reloads
    (``fuse_two_pass_loads``, where a sweep reads what any earlier sweep
    cached).  A later sweep reads a value an earlier sweep computes from
    the same operands from a cache instead of computing it again when the
    transcendentals and pure scalar inline asm its computation includes
    cost at least ``MIN_SAVED_COST`` instructions, as
    ``sweep_values.SweepValues.cacheable`` weighs them (three exponentials
    of one row are three caches: a softmax's output sweep reads the
    exponentials of its sum sweep; ``e + 1``, ``e + 2`` and ``e + 3`` of
    one ``e = exp(v)`` are three caches, as ``sweep_values.plan_cut``
    cuts them; a one-instruction asm is computed again), and so every
    load of an earlier sweep it still needs besides those: a load it reads
    only to compute a cached value is not cached.  One cache may hold an
    expression of several loads, so the count may err high.
    """
    return len(_cached_sweep_nodes(device_ir, block_id))


def _cached_sweep_nodes(device_ir: DeviceIR, block_id: int) -> list[torch.fx.Node]:
    """A node of a later sweep for each value ``_cached_sweep_values``
    counts."""
    from ....device_ir import ReductionLoopGraphInfo

    sweeps = [
        graph.graph
        for graph in device_ir.graphs
        if isinstance(graph, ReductionLoopGraphInfo)
        and list(graph.block_ids) == [block_id]
    ]
    if not sweeps:
        return []
    table: dict[object, int] = {}
    memo: dict[torch.fx.Node, int] = {}
    earlier = {_sweep_value_key(node, memo, table) for node in sweeps[0].nodes}
    cached: dict[int, torch.fx.Node] = {}
    for graph in sweeps[1:]:
        memo = {}
        keys = {node: _sweep_value_key(node, memo, table) for node in graph.nodes}
        # The values the sweeps carry: those whose computation includes
        # carried operations worth ``MIN_SAVED_COST`` instructions.
        carried: dict[torch.fx.Node, frozenset[torch.fx.Node]] = {}
        for node in graph.nodes:
            own = frozenset((node,)) if _sweep_cost(node) else frozenset()
            carried[node] = own.union(
                *(carried.get(arg, frozenset()) for arg in node.all_input_nodes)
            )
        heavy = {
            node
            for node, ops in carried.items()
            if sum(map(_sweep_cost, ops)) >= MIN_SAVED_COST
        }
        # From the sweep's results and stores back to its inputs.
        pending = [node for node in graph.nodes if not node.users]
        seen: set[torch.fx.Node] = set()
        while pending:
            node = pending.pop()
            if node in seen:
                continue
            seen.add(node)
            if node.op == "call_function" and (
                node in heavy
                or (
                    node.target is language_load
                    and isinstance(node.args[0], torch.fx.Node)
                )
            ):
                key = keys[node]
                if key in earlier:
                    cached.setdefault(key, node)
                    if node in heavy:
                        # Read from the cache: its operands are not needed.
                        continue
            pending.extend(node.all_input_nodes)
        earlier |= set(keys.values())
    return list(cached.values())


class CuteReductionLaneJamHeuristic(AutotunerHeuristic):
    """Seed the rows of a row-gathered operand as one thread's jammed lanes
    around a looped row reduction.

    T5's softmax-dropout backward reduces each ``(batch * head, query)`` row
    over its keys and adds the head's bias row, ``bias[bh % heads, q, :]``,
    a ``[heads, q, k]`` view of a ``[q, k, heads]`` fp32 tensor.  A row per
    CTA gathers four bytes of each key at a 32-byte stride, and the kernel is
    bound by L1 sectors.  This seed tiles as many rows as one 16-byte packet
    of that operand holds per CTA, as one thread's lane loop (``num_threads``
    1 on that axis), keeps each row's keys on 128 threads in a looped
    reduction of at most 1024 keys a chunk whose first sweep caches its values
    in registers (``cute_reduction_reloads`` ``register``), and turns on
    ``cute_grid_lane_jam``: the rows' bias elements of one key are one packet,
    each row keeps its own workspace row and register cache, and the rows'
    reduces run together.  Measured on B200 (cold L2), better-benchmark's T5
    backward at ``[64, 1024, 1024]``: the encoder's kernel runs in 210 us at
    the seed (263 us at the best CuTe config the autotuner found, 321 us at
    the seed without the jam; Helion-Triton 220 us), the decoder's causal
    kernel in 241 us (292 us; Helion-Triton 188 us).

    The best vector width along the reduced dimension differs per kernel
    (packets of the keys against the registers each row keeps live): four
    keys per thread won the causal kernel (224.8 us against 235.5 at one),
    eight the encoder's (205.2 us against 209.8).  So the seed comes at one,
    four and eight elements per thread (``get_seed_configs``; the primary is
    the first), where the target loads every row's packets whole, and the
    autotuner picks.
    """

    name = "cute_reduction_lane_jam"
    backend = "cute"
    priority = 100
    REDUCTION_THREADS = 128
    REDUCTION_CHUNK = 1024
    # The seed's widths along the reduced dim beside the primary's one.
    ALTERNATE_VECTOR_WIDTHS = (4, 8)

    @classmethod
    def _lane_operand(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, torch.Tensor, int, int] | None:
        """``(grid_block_id, tensor, unit_dim, row_itemsize)``: a tensor the
        tile body loads along the reduced dimension with its stride-1
        dimension ``unit_dim`` tiled by a root grid axis (a gathered row),
        beside loads whose stride-1 dimension is the reduced one (the rows),
        the widest of which has elements of ``row_itemsize`` bytes (loads
        only: a row only stored is not counted).  Per-row
        scalars (a row's max, a query's position) do not span the reduced
        dimension and are no lane operands.  Structure only (the seed makes
        ``cute_grid_lane_jam`` searchable): the layout, not the extents."""
        from ....device_ir import RootGraphInfo

        spec = env.config_spec
        if (
            spec.matmul_facts
            or len(spec.reduction_loops) != 1
            or spec.reduction_loops[0].pinned
            or len(device_ir.grid_block_ids) != 1
        ):
            return None
        grid = device_ir.grid_block_ids[0]
        symbols = {
            _symint_sympy_expr(env.block_sizes[block_id].var): block_id
            for block_id in grid
        }
        reduced = _symint_sympy_expr(
            env.block_sizes[spec.reduction_loops[0].block_id].var
        )
        lane_operands: list[tuple[int, torch.Tensor, int]] = []
        row_itemsize = 0
        for graph in device_ir.graphs:
            if not isinstance(graph, RootGraphInfo):
                continue
            for tensor, sizes, unit in _stride_one_loads(graph.graph):
                symbol = sizes[unit]
                if symbol == reduced:
                    row_itemsize = max(row_itemsize, tensor.dtype.itemsize)
                elif symbol is not None and symbol in symbols and reduced in sizes:
                    lane_operands.append((symbols[symbol], tensor, unit))
        if row_itemsize and lane_operands:
            return (*lane_operands[0], row_itemsize)
        return None

    @classmethod
    def _forwarded_caches(cls, env: CompileEnvironment, device_ir: DeviceIR) -> int:
        """The caches the seed's ``cute_scratch_forwarding`` adds: a forwarded
        store's values are cached like a load's.  None here."""
        return 0

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        """Also requires a packet the jam can prove (``_packet_lanes``: a
        dynamic shape leaves the lane loop rolled, and the seed's knob would
        change nothing), an N-D grid tile (where this seed is measured: a
        one-axis tile lays out flattened unless the planner keeps it N-D,
        ``cute_nd_tile_loops``, and its lanes, which index through a copy of
        the flattened offset, jam when the knob is set
        (``_read_lane_index_copies``), as CutePrivatizeAtomicsHeuristic's jam
        seed sets it on a one-axis grid tile), every block
        size to tile a root grid axis (the seed tiles
        them by its lanes or by 1, which would leave a device loop's block
        one element on one thread) and every block the seed sets to have its
        slots: threads for all, a reload mode for the reduction.  Nor may a
        value span the reduced dimension and another reduction dim
        (``_spans_another_reduction``)."""
        spec = env.config_spec
        match = cls._lane_operand(env, device_ir)
        if match is None:
            return False
        lane_block, tensor, unit, _ = match
        if _packet_lanes(env, tensor, unit, lane_block) is None:
            return False
        level = tuple(device_ir.grid_block_ids[0])
        if len(level) == 1 and level not in spec.cute_nd_tile_loops:
            return False
        grid = set(level)
        blocks = [item.block_id for item in spec.block_sizes]
        loop = spec.reduction_loops[0].block_id
        threaded = spec.num_threads.valid_block_ids()
        return (
            all(block_id in grid for block_id in blocks)
            and all(block_id in threaded for block_id in (*blocks, loop))
            and loop in spec.cute_reduction_reloads.valid_block_ids()
            and not cls._spans_another_reduction(env, device_ir)
        )

    @staticmethod
    def _spans_another_reduction(env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        """Whether a value spans the looped reduction's dimension and another
        reduction dim.  The seed runs every other reduction dim on one thread
        (``get_seed_config``), which lowers for a narrow sum of its own beside
        the looped one, but not for the heads of ``exp(x[tb, tm, :, :])``
        summed over its keys and then over its heads: "reduction marker is
        nested in a different lane owner"."""
        spec = env.config_spec
        loop = spec.reduction_loops[0].block_id
        grid = set(device_ir.grid_block_ids[0])
        others = {
            _symint_sympy_expr(env.block_sizes[block_id].var)
            for block_id in spec.num_threads.valid_block_ids()
            if block_id not in grid and block_id != loop
        }
        if not others:
            return False
        looped = _symint_sympy_expr(env.block_sizes[loop].var)
        for graph in device_ir.graphs:
            for node in graph.graph.nodes:
                value = node.meta.get("val")
                if not isinstance(value, torch.Tensor):
                    continue
                dims = {
                    _symint_sympy_expr(size)
                    for size in value.shape
                    if isinstance(size, torch.SymInt)
                }
                if looped in dims and not others.isdisjoint(dims):
                    return True
        return False

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        match = cls._lane_operand(env, device_ir)
        if match is None:
            return None
        lane_block, tensor, unit, _ = match
        spec = env.config_spec
        lanes = _packet_lanes(env, tensor, unit, lane_block)
        if lanes is None:
            return None
        blocks: dict[int, int] = {}
        threads: dict[int, int] = {}
        for item in spec.block_sizes:
            blocks[item.block_id] = lanes if item.block_id == lane_block else 1
            threads[item.block_id] = 1
        # A second reduction dim (a row's narrow sum beside the looped one)
        # runs on one thread: an automatic count gives it a thread axis that
        # the rows' stores do not address but their values vary along, which
        # does not lower.
        for block_id in spec.num_threads.valid_block_ids():
            threads.setdefault(block_id, 1)
        loop = spec.reduction_loops[0]
        chunk, threads[loop.block_id] = cls._reduction_chunk(loop.size_hint)
        # Each lane caches its row's values of the reduction's first sweep
        # for the later ones, and those of each later sweep for the sweeps
        # after it: past the register budget the caches would spill, so the
        # later sweeps reload from memory instead.  The lanes' copies of the
        # caches share the jam's budget (one thread's under ``"auto"``), and
        # so do those of the stores the seed forwards.
        cached = max(
            1,
            _cached_sweep_values(device_ir, loop.block_id)
            + cls._forwarded_caches(env, device_ir),
        )
        # A cache holds a thread's elements of every chunk, a masked last
        # chunk's padding too: 600 keys in a 1024-key chunk on 128 threads
        # take eight per value, not five.
        trips = -(-loop.size_hint // chunk)
        per_thread = lanes * cached * trips * (chunk // threads[loop.block_id])
        reload = (
            "register"
            if per_thread <= jam_grid_lanes.MAX_PRIVATE_CACHE_ELEMENTS
            else "gmem"
        )
        seed: dict[str, Any] = {
            "block_sizes": [blocks[item.block_id] for item in spec.block_sizes],
            "num_threads": _seq_config_list(spec.num_threads, threads),
            "reduction_loops": [chunk],
            "cute_reduction_reloads": _seq_config_list(
                spec.cute_reduction_reloads, {loop.block_id: reload}
            ),
            "cute_grid_lane_jam": True,
        }
        return Config(**seed)

    @classmethod
    def _reduction_chunk(cls, size_hint: int) -> tuple[int, int]:
        """The seed's reduction chunk for rows of ``size_hint`` elements and
        the threads that share it: up to ``REDUCTION_CHUNK``, the largest
        power of two that divides the row while it still gives each thread
        two keys (768 keys take 256, 1536 take 512), so that no chunk is
        masked, which would keep each lane's gathered loads scalar; else the
        next power of two, masked (2176 keys, 17 chunks of 128 otherwise,
        take 1024)."""
        chunk = min(cls.REDUCTION_CHUNK, next_power_of_2(size_hint))
        divisor = chunk
        while size_hint % divisor:
            divisor //= 2
        if divisor >= 2 * cls.REDUCTION_THREADS:
            chunk = divisor
        return chunk, min(cls.REDUCTION_THREADS, chunk)

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config] | None:
        primary = cls.get_seed_config(env, device_ir)
        match = cls._lane_operand(env, device_ir)
        if primary is None or match is None:
            return None
        *_, row_itemsize = match
        spec = env.config_spec
        loop = spec.reduction_loops[0]
        # The primary's chunk and its threads.
        (chunk,) = cast("list[int]", primary.config["reduction_loops"])
        threads = cast("list[int]", primary.config["num_threads"])[
            [item.block_id for item in spec.num_threads].index(loop.block_id)
        ]
        # A width must divide the row, or its packets would not tile it (its
        # loads would stay scalar, at a stride), and give every thread keys
        # of a full chunk, or of the whole row when that is shorter (a longer
        # row's last chunk may leave some threads idle).
        keys = min(chunk, loop.size_hint)
        # Nor may a packet of the widest row operand loaded (a workspace read
        # back counts; a row only stored does not) be wider than a lane loads
        # whole, twice
        # ``_CUTE_VECTOR_MAX_BYTES`` from sm_100 on: its loads would stay
        # scalar.
        packet_bytes = target_facts.widest_packet_bytes(spec.target_device_capability)
        seeds = [primary]
        for width in cls.ALTERNATE_VECTOR_WIDTHS:
            if (
                loop.size_hint % width
                or threads * width > keys
                or width * row_itemsize > packet_bytes
            ):
                continue
            values: dict[str, Any] = {
                **primary.config,
                "cute_vector_widths": _seq_config_list(
                    spec.cute_vector_widths, {loop.block_id: width}
                ),
            }
            seeds.append(Config(**values))
        return seeds


class CuteSharedLoadLaneJamHeuristic(AutotunerHeuristic):
    """Seed the rows that share a row operand as one thread's jammed lanes
    around a row reduction.

    Swin's window softmax adds to each ``(batch, head, query)`` row of scores
    a relative-position bias gathered through a loaded position index,
    ``table[index[q, k], h]``: the index and the bias of a row are those of
    its head and query, the same for every batch.  A thread group per row
    loads the index and gathers the bias again for every batch, a third of
    the kernel's instructions.  This seed gives each thread several
    rows along the grid axis whose rows share such operands, as a lane loop
    (fewer threads than elements on that axis), keeps each row's sweeps'
    values in registers (``cute_reduction_reloads`` ``register``) and turns
    on ``cute_grid_lane_jam``: the jam runs the loads the lanes share once,
    keeps their register caches one cache
    (``jam_grid_lanes._Jam._filled_alike``) and gives each lane copies of
    the caches of its own values.

    The layout of a short row: ``LANES`` rows a thread, each row on the
    fewest threads (a power of two, at most a warp: the rows reduce by
    shuffles) that walk it in ``ROW_TRIPS`` trips or fewer, and in few
    enough that the lanes' own register caches fit the jam's budget
    (``MAX_PRIVATE_CACHE_ELEMENTS``: a lane holds the values the later
    sweeps read that differ along the lane axis, ``_own_cached_values``, for
    every trip); the lane axis takes the threads that fill ``CTA_THREADS``
    beside a row's.  A second seed has twice the lanes
    (``get_seed_configs``): more rows share each load, and the budget leaves
    each fewer trips.  Measured on a GB300 (better-benchmark's
    amax_sum_ac4bab3e35d2, bf16 ``[512, 16, 49, 49]``, the softmax kernel's
    device time): 44.0 us at the first seed (four lanes, 16 threads a row,
    four trips; 71.5 us with that seed's lane loop rolled) and 50.2 us at
    the second (eight lanes, 32 threads, two trips) as planted, where the
    config a cold search without the seeds ended on takes 55.9 us (no lanes
    along the batch).  A cold search from the seeds ended on eight lanes a
    thread, at 41.4 us.

    A row that a warp does not walk in those trips takes
    ``cute_reduction_lane_jam``'s chunk and threads instead, reloading from
    memory where the lanes' caches would not fit, and an axis whose extent
    takes no two lanes whole takes one: unmeasured layouts, planted so that
    the knob the seed makes searchable is searchable at every static shape
    (``autotune_multi`` needs one search space).

    The lane axis is the grid axis along which the most row operands are
    shared (the batch above: the index and the bias; along the heads the
    index and the shift mask are), the longer axis on a tie.  Kernels whose
    operand is laid out lane-innermost keep ``cute_reduction_lane_jam``'s
    seed.
    """

    name = "cute_shared_load_lane_jam"
    backend = "cute"
    priority = 121
    # Rows a thread: the first seed's, and the second's.
    LANES = 4
    ALTERNATE_LANES = 8
    # Trips of a row's threads over the row, at most.
    ROW_TRIPS = 4
    # Threads of a CTA: a row's times those on the lane axis.
    CTA_THREADS = 128
    WARP = 32

    @classmethod
    def _plan(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, int] | None:
        """``(lane_block_id, own_cached)``: the grid axis whose rows share
        the most loads along the reduced dimension (``_row_loads``), beside
        a load they do not share, and the values each of its lanes caches
        for itself (``_own_cached_values``).  Only an axis of static extent
        with a block size and a thread count to set is a candidate; the
        extents rank the candidates and decide nothing else."""
        spec = env.config_spec
        if (
            spec.matmul_facts
            or len(spec.reduction_loops) != 1
            or spec.reduction_loops[0].pinned
            or len(device_ir.grid_block_ids) != 1
            or len(device_ir.grid_block_ids[0]) < 2
        ):
            return None
        if CuteReductionLaneJamHeuristic._lane_operand(env, device_ir) is not None:
            return None
        loop = spec.reduction_loops[0].block_id
        loads = cls._row_loads(env, device_ir, loop)
        tiled = {item.block_id for item in spec.block_sizes}
        threaded = spec.num_threads.valid_block_ids()
        best: tuple[int, int, int] | None = None
        for block_id in device_ir.grid_block_ids[0]:
            # A tile whose end is a tensor has no size to ask the extent of.
            if (
                block_id not in tiled
                or block_id not in threaded
                or not isinstance(env.block_sizes[block_id].size, (int, torch.SymInt))
            ):
                continue
            extent = env.block_sizes[block_id].numel
            if not isinstance(extent, (int, sympy.Integer)):
                continue
            symbol = _symint_sympy_expr(env.block_sizes[block_id].var)
            shared = sum(symbol not in dims for dims in loads)
            if not shared or shared == len(loads):
                continue
            rank = (shared, int(extent), block_id)
            if best is None or rank[:2] > best[:2]:
                best = rank
        if best is None:
            return None
        lane_block = best[2]
        return lane_block, cls._own_cached_values(env, device_ir, loop, lane_block)

    @staticmethod
    def _row_loads(
        env: CompileEnvironment, device_ir: DeviceIR, loop: int
    ) -> list[set[sympy.Expr]]:
        """The tile symbols of each value the tile body loads along the
        reduced dimension of ``loop`` (a row operand: the scores, a bias
        gathered through an index, the index itself)."""
        from ....device_ir import RootGraphInfo

        reduced = _symint_sympy_expr(env.block_sizes[loop].var)
        loads = []
        for graph in device_ir.graphs:
            if not isinstance(graph, RootGraphInfo):
                continue
            for node in graph.graph.nodes:
                value = node.meta.get("val")
                if (
                    node.op != "call_function"
                    or node.target is not language_load
                    or not isinstance(value, torch.Tensor)
                ):
                    continue
                dims = {
                    _symint_sympy_expr(size)
                    for size in value.shape
                    if isinstance(size, torch.SymInt)
                }
                if reduced in dims:
                    loads.append(dims)
        return loads

    @staticmethod
    def _own_cached_values(
        env: CompileEnvironment, device_ir: DeviceIR, loop: int, lane_block: int
    ) -> int:
        """The values a lane's sweeps cache under ``register`` reloads
        (``_cached_sweep_nodes``) that differ along
        ``lane_block``: the jam copies their caches per lane, and keeps one
        cache of each of the others.  That count takes a value an earlier
        sweep computed for cached whatever it was computed from, and the
        sweeps load an operand that is gathered through a loaded index again
        and compute again what they derive from it: for such a row the count
        errs high (Swin's softmax: its exponentials are counted and not
        cached), and the seed takes no more trips than the budget allows."""
        symbol = _symint_sympy_expr(env.block_sizes[lane_block].var)
        own = 0
        for node in _cached_sweep_nodes(device_ir, loop):
            value = node.meta.get("val")
            own += not isinstance(value, torch.Tensor) or any(
                isinstance(size, torch.SymInt) and _symint_sympy_expr(size) == symbol
                for size in value.shape
            )
        return own

    @classmethod
    def _layout(
        cls, env: CompileEnvironment, lane_block: int, own_cached: int, lanes: int
    ) -> tuple[int, int, int, int | None, str]:
        """``(lanes, lane_threads, row_threads, chunk, reload)`` for up to
        ``lanes`` rows a thread: the lanes halved until the lane axis's
        extent takes them whole (the jam needs its lane index unmasked;
        down to one), and the lane axis on the threads that fill the CTA
        beside a row's, halved likewise.

        A short row runs on the fewest threads, the search's smallest chunk
        at least, that walk it in ``ROW_TRIPS`` trips or fewer and whose
        trips let the lanes' own caches fit the jam's budget, one element a
        thread and trip, its values in registers; a row those threads cover
        in one trip is persistent (``chunk`` None).  A row a warp does not
        walk so takes ``cute_reduction_lane_jam``'s chunk and threads
        (``_reduction_chunk``; persistent where that chunk covers the row and
        is not the search's full-extent chunk) and reloads from memory where
        the lanes' caches would not fit."""
        spec = env.config_spec
        loop = spec.reduction_loops[0]
        extent = int(env.block_sizes[lane_block].numel)
        while lanes > 1 and extent % lanes:
            lanes //= 2
        budget = jam_grid_lanes.MAX_PRIVATE_CACHE_ELEMENTS
        cached = lanes * max(1, own_cached)
        row = loop.size_hint
        trips = min(cls.ROW_TRIPS, budget // cached)
        row_threads = next_power_of_2(-(-row // trips)) if trips else cls.WARP + 1
        chunk: int | None
        if row_threads <= cls.WARP:
            row_threads = max(row_threads, loop._flat_fragment(spec).low)
            chunk = row_threads if row_threads < row else None
            reload = "register"
        else:
            chunk, row_threads = CuteReductionLaneJamHeuristic._reduction_chunk(row)
            held = cached * -(-row // chunk) * (chunk // row_threads)
            reload = "register" if held <= budget else "gmem"
            if chunk >= row and chunk != loop._full_extent_chunk():
                # No rolled chunk covers such a row: the search reads the
                # chunk as the persistent row it is.
                chunk = None
        lane_threads = max(1, cls.CTA_THREADS // row_threads)
        while lane_threads > 1 and extent % (lanes * lane_threads):
            lane_threads //= 2
        return lanes, lane_threads, row_threads, chunk, reload

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        """Also requires every block size to tile a root grid axis and every
        block the seed sets to have its slots (as ``cute_reduction_lane_jam``
        does), and no value spanning the reduced dimension and another
        reduction dim.  Structure only: which seeds come out depends on the
        extents (``_layout``), that some seed does not."""
        spec = env.config_spec
        if cls._plan(env, device_ir) is None:
            return False
        grid = set(device_ir.grid_block_ids[0])
        blocks = [item.block_id for item in spec.block_sizes]
        loop = spec.reduction_loops[0].block_id
        threaded = spec.num_threads.valid_block_ids()
        return (
            all(block_id in grid for block_id in blocks)
            and all(block_id in threaded for block_id in (*blocks, loop))
            and loop in spec.cute_reduction_reloads.valid_block_ids()
            and not CuteReductionLaneJamHeuristic._spans_another_reduction(
                env, device_ir
            )
        )

    @classmethod
    def _seed(
        cls, env: CompileEnvironment, plan: tuple[int, int], lanes: int
    ) -> Config:
        lane_block, own_cached = plan
        lanes, lane_threads, row_threads, chunk, reload = cls._layout(
            env, lane_block, own_cached, lanes
        )
        spec = env.config_spec
        blocks = {item.block_id: 1 for item in spec.block_sizes}
        blocks[lane_block] = lanes * lane_threads
        # Every other thread axis runs on one thread, a second reduction dim
        # included (``CuteReductionLaneJamHeuristic.get_seed_config``).
        threads = dict.fromkeys(spec.num_threads.valid_block_ids(), 1)
        threads[lane_block] = lane_threads
        loop = spec.reduction_loops[0]
        threads[loop.block_id] = row_threads
        seed: dict[str, Any] = {
            "block_sizes": [blocks[item.block_id] for item in spec.block_sizes],
            "num_threads": _seq_config_list(spec.num_threads, threads),
            "reduction_loops": [chunk],
            "cute_reduction_reloads": _seq_config_list(
                spec.cute_reduction_reloads, {loop.block_id: reload}
            ),
            "cute_grid_lane_jam": True,
        }
        return Config(**seed)

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        plan = cls._plan(env, device_ir)
        return None if plan is None else cls._seed(env, plan, cls.LANES)

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config] | None:
        plan = cls._plan(env, device_ir)
        if plan is None:
            return None
        seeds = [cls._seed(env, plan, cls.LANES)]
        alternate = cls._seed(env, plan, cls.ALTERNATE_LANES)
        if alternate.config != seeds[0].config:
            seeds.append(alternate)
        return seeds


class CuteReductionLaneJamForwardingHeuristic(CuteReductionLaneJamHeuristic):
    """``cute_reduction_lane_jam``'s seed with ``cute_scratch_forwarding``.

    Those kernels keep each row in a kernel-local workspace between the
    sweeps (T5's softmax-dropout backward stores its probabilities or
    products, then reads them back).  Forwarding the stored values from
    registers saves the workspace's reloads (and, once no load reads them,
    its stores) but keeps the values live across the sweeps, in registers
    that may cost occupancy.  The knob is searchable wherever this heuristic
    is eligible (``ConfigSpec.cute_scratch_forwarding_sites``), whatever the
    extent, and both seeds start the search, so the autotuner picks per
    kernel.
    """

    name = "cute_reduction_lane_jam_forwarding"
    priority = 101

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return super().is_eligible(env, device_ir) and _reloads_scratch(env, device_ir)

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seed = super().get_seed_config(env, device_ir)
        if seed is None:
            return None
        # Nothing is forwarded under gmem reloads (the forwarded stores'
        # caches past the jam's budget too: ``_forwarded_caches``), nor when
        # the chunk does not divide the row (its stores are masked): the twin
        # would compile and time the jam seed's code again.
        (chunk,) = cast("list[int]", seed.config["reduction_loops"])
        if (
            "gmem" in cast("list[str]", seed.config["cute_reduction_reloads"])
            or env.config_spec.reduction_loops[0].size_hint % chunk
        ):
            return None
        forwarding: dict[str, Any] = {**seed.config, "cute_scratch_forwarding": True}
        return Config(**forwarding)

    @classmethod
    def _forwarded_caches(cls, env: CompileEnvironment, device_ir: DeviceIR) -> int:
        """One for each workspace a later sweep reads back
        (``_reloaded_scratch``)."""
        return len(_reloaded_scratch(env, device_ir))


def _reloads_scratch(env: CompileEnvironment, device_ir: DeviceIR) -> bool:
    """Whether the tile body loads a kernel-local scratch tensor after it
    stores to it (``_reloaded_scratch``)."""
    return bool(_reloaded_scratch(env, device_ir))


def _reloaded_scratch(env: CompileEnvironment, device_ir: DeviceIR) -> set[int]:
    """The storages of the kernel-local scratch tensors the tile body loads
    after it stores to them (``scratch_tensors``): workspaces a later sweep
    reads back, of a dtype the forwarding moves (``FORWARDED_DTYPES``: not
    bytes, bools or unsigned integers).  A load before the only store
    (``ws[t] += x``) reads nothing forwarded."""
    from ....device_ir import RootGraphInfo
    from ....scratch_tensors import kernel_local_scratch

    if device_ir.host_function is None:
        return set()
    scratch = kernel_local_scratch(device_ir.host_function)
    reloaded: set[int] = set()
    for graph in device_ir.graphs:
        if not isinstance(graph, RootGraphInfo):
            continue
        stored: set[int] = set()
        for node in graph.graph.nodes:
            if (
                node.op != "call_function"
                or node.target not in (language_load, language_store)
                or not node.args
                or not isinstance(node.args[0], torch.fx.Node)
            ):
                continue
            tensor = node.args[0].meta.get("val")
            if (
                isinstance(tensor, torch.Tensor)
                and scratch.holds(tensor)
                and env.backend.dtype_str(tensor.dtype) in FORWARDED_DTYPES
            ):
                storage = id(tensor.untyped_storage())
                if node.target is language_store:
                    stored.add(storage)
                elif storage in stored:
                    reloaded.add(storage)
    return reloaded


class CuteRolledClusterLadderHeuristic(AutotunerHeuristic):
    """Cluster row-split seed for very wide rolled row reductions: split
    each row across a thread-block cluster so every CTA rolls a ~16k-element
    slice (one DSM exchange combines the partials; every CTA gets the full
    result and consumes only its slice).

    Below the cluster the single-CTA rolled form must reload the whole row
    for the consume sweep from gmem — at multi-hundred-KB rows that second
    read misses L2 and costs ~1.5x DRAM traffic.  The 16k-element slice
    target matches both the Quack rmsnorm heuristic (cluster_n =
    N/16384 capped at 16) and the B200 hand-transplant measurements
    (see benchmarks/cute/compare_rmsnorm_backends.py): 128 threads/CTA,
    single roll trip over the slice.
    """

    name = "cute_rolled_cluster_ladder"
    backend = "cute"
    priority = 37

    _SLICE_TARGET = 16384
    _MAX_CLUSTER = 16
    _THREADS_PER_ROW = 128

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        if not _is_canonical_sole_row_reduction(env, device_ir):
            return False
        spec = env.config_spec
        rl_spec = cast("ReductionLoopSpec", spec.reduction_loops[0])
        return (
            rl_spec.size_hint >= 4 * cls._SLICE_TARGET
            and _cluster_takes_the_rows_beside(env, device_ir, rl_spec.block_id)
        )

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        spec = env.config_spec
        rl_spec = cast("ReductionLoopSpec", spec.reduction_loops[0])
        size_hint = rl_spec.size_hint
        vec = _cute_seed_vec_width(env, rl_spec, device_ir)
        # Power of two only: the cute_cluster_n EnumFragment enumerates
        # {1,2,4,8,16}, and an off-surface value would one-hot encode as
        # all zeros in the search surrogate.
        cluster_n = 1 << (
            min(cls._MAX_CLUSTER, size_hint // cls._SLICE_TARGET).bit_length() - 1
        )
        threads_per_row = cls._THREADS_PER_ROW
        # The rolled cluster split requires every CTA to roll whole chunks
        # of its own contiguous slice (see LoopedReductionStrategy).
        while cluster_n > 1 and size_hint % (cluster_n * threads_per_row * max(vec, 1)):
            cluster_n //= 2
        if cluster_n <= 1:
            return None
        # A chunk a few trips smaller than the slice schedules better than
        # one whole-slice trip (measured on B200 at N=262144: 4616 vs
        # 4350 GB/s) — the shorter unrolled body overlaps its loads across
        # roll iterations instead of one long dependency chain.
        slice_len = size_hint // cluster_n
        chunk = prev_power_of_2(min(4096, slice_len), spec.max_reduction_loop)
        while slice_len % chunk:
            chunk //= 2
        if chunk < threads_per_row * max(vec, 1):
            return None
        rdim_id = rl_spec.block_id
        tile_id = spec.block_sizes[0].block_id
        seed: dict[str, Any] = {
            "block_sizes": [1],
            "num_threads": _seq_config_list(
                spec.num_threads, {tile_id: 1, rdim_id: threads_per_row}
            ),
            "reduction_loops": [chunk],
            "cute_cluster_n": cluster_n,
            "cute_lane_layouts": _seq_config_list(
                spec.cute_lane_layouts, {rdim_id: "strided"}
            ),
        }
        if vec > 1:
            seed["cute_vector_widths"] = _seq_config_list(
                spec.cute_vector_widths, {rdim_id: vec}
            )
        try:
            return Config(**seed)
        except Exception:
            return None


def _rolled_row_sweeps(device_ir: DeviceIR) -> list[frozenset[str]]:
    """Op-name parts of every reduction-loop sweep over the row, in order.

    A ``reduction_loops`` row kernel lowers to one sweep per reduction plus
    one for a row-shaped consumer (softmax's normalize-and-store sweep), so
    the sweep list is the kernel's structure as the rolled lowering passes
    see it: which collectives exist and whether a row sweep follows them.
    """
    from ....device_ir import ReductionLoopGraphInfo

    return [
        frozenset().union(
            *(
                op_name_parts(node.target)
                for node in graph_info.graph.nodes
                if node.op == "call_function"
            )
        )
        for graph_info in device_ir.graphs
        if isinstance(graph_info, ReductionLoopGraphInfo)
    ]


def _rolled_scalar_row_output(sweeps: list[frozenset[str]]) -> bool:
    """No sweep stores a row: every row output is a scalar epilogue value.

    ``cute_scalar_epilogue`` (one owner for the scalar epilogue) and
    ``cute_register_row`` (whose lowering declines when a later sweep reads
    the register cache) only act on this shape; seeding them elsewhere only
    duplicates configs.
    """
    return bool(sweeps) and not any("store" in ops for ops in sweeps)


def _rolled_online_pair_seedable(
    env: CompileEnvironment, sweeps: list[frozenset[str]]
) -> bool:
    """Whether ``cute_cluster_warp_online`` can pay off on this kernel.

    The rolled pair needs a max sweep followed by a sweep summing the
    exponential of ``x - max``.  Under exact numerics that sum sweep must
    also be the last one: a later sweep recomputing ``exp2`` in the global
    frame (softmax's normalize) shares sweep B's exponentials in the
    two-exchange form (same expression, same frame), and the single
    exchange would un-share them -- one extra ``MUFU.EX2`` per element for
    one saved cluster round trip, measured at -26% on a 4096x32768 fp16
    softmax (B200).  Under fast_math the pair caches sweep B's exponentials
    and the later sweep reuses them, so every shape qualifies.
    """
    for index, ops in enumerate(sweeps):
        if "amax" not in ops:
            continue
        for later in range(index + 1, len(sweeps)):
            if "sum" in sweeps[later] and {"exp", "exp2"} & sweeps[later]:
                return env.settings.fast_math or later == len(sweeps) - 1
    return False


def _cluster_takes_the_rows_beside(
    env: CompileEnvironment, device_ir: DeviceIR, row: int
) -> bool:
    """Whether a kernel that splits ``row`` over a cluster can reduce the rows beside it
    (``_rows_beside``).  A row that is not stored has one CTA of its cluster write its
    result.  A second row's result would be one CTA's to write too, which the lowering
    refuses."""
    return not _rolled_scalar_row_output(
        _rolled_row_sweeps(device_ir)
    ) or not _rows_beside(env, device_ir, row)


class CuteMaskedRolledClusterHeuristic(AutotunerHeuristic):
    """Vectorized cluster seeds for static row reductions with a padded tail.

    The rolled cluster lowering gives each CTA disjoint whole chunks and
    retains the original row bound on its loads and reduction inputs. Seed
    both one wide chunk and several short chunks at the same register
    footprint so the search can compare load scheduling and occupancy.

    Those seeds cache each thread's slice in registers for the later sweeps
    (``cute_reduction_reloads`` ``register``), so they size the cluster for
    ``REGISTER_TARGET_ELEMENTS`` elements of the row per thread and drop a
    seed above ``REGISTER_MAX_ELEMENTS``: a wide row takes a large cluster.
    Each thread count is also seeded with the later sweeps reading the CTA's
    slice again from global memory (``gmem``; it is still in L2), with no
    cache to hold, at ``GMEM_ELEMENTS`` elements per thread, twice the
    register target and so half the cluster up to the cap of 16 (both are
    16 at 262144 bf16 columns and 128 threads), in chunks of
    ``GMEM_PACKETS_PER_CHUNK`` packets per thread of the widest vector load,
    at ``GMEM_THREADS_PER_SM`` resident threads per SM.  The search cannot
    reach that point from a register seed one knob at a time: each knob
    alone is slower.  Measured on B200 (750 W) at better-benchmark's softmax
    ``amax_sum_7079`` (bf16 ``[8192, 262144]``) in the final selection's
    steady windows, against the 256-thread register seed's best config
    (cluster 16, one 16384-element chunk, three blocks per SM):

        + gmem reloads                                  +7.5%
        + 128 threads                                   +2.5%
        + eight blocks per SM                           +0.1%
        + 16-element vectors                            -3.3%
        256-thread gmem seed (cluster 8, chunks of 8192,
        four blocks per SM, 16-element vectors), tuned  -6.2%

    That gmem config is slower again with cluster 16 (+19%), with 128 threads
    and eight blocks per SM (+21%), with 8-element vectors (+4%) or with
    three blocks per SM (+7%); its 128 elements per thread spill under
    register reloads (+190%).

    A kernel whose later sweep reads the row again is also seeded with the
    CTA's slice staged in shared memory (``smem_prefetch``,
    ``stage_sweep_packets``): the slice is read from global memory once, by
    ``cp.async`` copies that are all in flight before the first use, and the
    later sweep's other packets (a normalization's weight) are loaded into
    registers meanwhile.  Those seeds give each thread at most
    ``STAGED_ELEMENTS`` elements in 16-byte packets (fewer where the row is
    short of that in a cluster of one: 64 on 256 threads at 16384 columns),
    the most whose side packets the pass keeps
    in registers, on 128 and on 256 threads (a cluster half the size), with
    one chunk per slice and no block count for ptxas to meet, where the row
    is whole slices.  Measured on GB300 (sm_103, 1200 W), RMSNorm bf16
    ``[16384, 131072]``, interleaved with the handwritten Quack kernel at
    its best config (1.197 ms): the gmem seed's tuned config 1.252 ms; 128
    threads in a cluster of 8 staged 1.200 ms, and the same without the side
    packets in registers (``smem``) 1.307, with one or two blocks per SM
    asked for 1.335, with 16-element vectors 1.236.
    """

    # A register seed's elements of the row per thread: what its cluster is
    # sized for, and the most a seed keeps.
    REGISTER_TARGET_ELEMENTS = 64
    REGISTER_MAX_ELEMENTS = 128
    # A gmem seed's elements of the row per thread, its chunk's packets per
    # thread, and its resident threads per SM.
    GMEM_ELEMENTS = 128
    GMEM_PACKETS_PER_CHUNK = 2
    GMEM_THREADS_PER_SM = 1024
    # A staged seed's elements of the row per thread, at the most: what the
    # staging pass keeps of a later sweep's side packets in registers
    # (``stage_sweep_packets._PREFETCH_SLOTS``).
    STAGED_ELEMENTS = 128

    name = "cute_masked_rolled_cluster"
    backend = "cute"
    priority = 38

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return bool(cls.get_seed_configs(env, device_ir))

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        if not _is_canonical_sole_row_reduction(env, device_ir):
            return []
        spec = env.config_spec
        reduction = cast("ReductionLoopSpec", spec.reduction_loops[0])
        capability = spec.target_device_capability
        if capability is None or capability < (9, 0):
            return []
        numel = env.specialize_expr(env.block_sizes[reduction.block_id].numel)
        if not isinstance(numel, sympy.Integer):
            return []
        extent = int(numel)
        if extent < 16384:
            return []
        dtype = _cute_tile_inner_block_dtype(env, device_ir, reduction.block_id)
        vec = _cute_tile_seed_vec_width_for_dtype(dtype)
        if dtype is None or vec <= 1 or extent % vec:
            return []
        row_block = spec.block_sizes[0].block_id
        sweeps = _rolled_row_sweeps(device_ir)
        scalar_row = _rolled_scalar_row_output(sweeps)
        if not _cluster_takes_the_rows_beside(env, device_ir, reduction.block_id):
            return []
        online_pair = _rolled_online_pair_seedable(env, sweeps)

        def make_seed(
            threads: int,
            chunk: int,
            cluster: int,
            width: int,
            reload: str,
            min_blocks: int,
        ) -> Config:
            return Config.from_dict(
                {
                    "block_sizes": [1],
                    "num_threads": _seq_config_list(
                        spec.num_threads,
                        {row_block: 1, reduction.block_id: threads},
                    ),
                    "reduction_loops": [chunk],
                    "cute_vector_widths": _seq_config_list(
                        spec.cute_vector_widths, {reduction.block_id: width}
                    ),
                    "cute_lane_layouts": _seq_config_list(
                        spec.cute_lane_layouts,
                        {reduction.block_id: "strided"},
                    ),
                    # One entry per block with a reload slot: a slice swept
                    # beside the row has one too.
                    "cute_reduction_reloads": _seq_config_list(
                        spec.cute_reduction_reloads,
                        {reduction.block_id: reload},
                    ),
                    "cute_cluster_n": cluster,
                    "cute_cluster_warp_online": online_pair,
                    "cute_scalar_epilogue": scalar_row,
                    "cute_min_blocks_per_mp": min_blocks,
                }
            )

        def cluster_for(threads: int, elements: int) -> int:
            return min(16, max(2, next_power_of_2(-(-extent // (threads * elements)))))

        register_seeds: list[Config] = []
        for threads in (256, 128, 512):
            cluster = cluster_for(threads, cls.REGISTER_TARGET_ELEMENTS)
            wide_chunk = next_power_of_2(extent) // cluster
            for chunk in dict.fromkeys((wide_chunk, min(wide_chunk, 4096))):
                if chunk < threads * vec or (
                    spec.max_reduction_loop is not None
                    and chunk > spec.max_reduction_loop
                ):
                    continue
                slice_len = -(-extent // (cluster * chunk)) * chunk
                elements = slice_len // threads
                if elements > cls.REGISTER_MAX_ELEMENTS:
                    continue
                register_seeds.append(
                    make_seed(
                        threads,
                        chunk,
                        cluster,
                        vec,
                        "register",
                        3 if elements > 64 else max(1, 768 // threads),
                    )
                )
        # At 262144 bf16 columns: 256 threads in a cluster of 8 with chunks of
        # 8192 and four blocks per SM, 128 threads in a cluster of 16 with
        # chunks of 4096 and eight, 512 threads in a cluster of 4 with chunks
        # of 16384 and two.
        gmem_seeds: list[Config] = []
        wide = target_facts.widest_packet_bytes(capability) // dtype.itemsize
        if extent % wide == 0:
            for threads in (256, 128, 512):
                cluster = cluster_for(threads, cls.GMEM_ELEMENTS)
                chunk = threads * wide * cls.GMEM_PACKETS_PER_CHUNK
                if chunk * cluster > next_power_of_2(extent) or (
                    spec.max_reduction_loop is not None
                    and chunk > spec.max_reduction_loop
                ):
                    continue
                gmem_seeds.append(
                    make_seed(
                        threads,
                        chunk,
                        cluster,
                        wide,
                        "gmem",
                        max(1, cls.GMEM_THREADS_PER_SM // threads),
                    )
                )
        # At 131072 bf16 columns: 128 threads in a cluster of 8 and 256 in a
        # cluster of 4, one 16384- or 32768-element chunk each.
        staged_seeds: list[Config] = []
        if len(sweeps) >= 2 and not scalar_row:
            for threads in (128, 256):
                cluster = min(
                    16, next_power_of_2(-(-extent // (threads * cls.STAGED_ELEMENTS)))
                )
                chunk = extent // cluster
                # Rows that whole packets tile only: the seed's geometry
                # was measured on those.  (The pass stages a padded slice
                # too where a search names the mode: its packets past the
                # row copy the anchor packet the sweeps load.)
                if (
                    extent % (cluster * threads * vec)
                    or chunk // threads > cls.STAGED_ELEMENTS
                    or (
                        spec.max_reduction_loop is not None
                        and chunk > spec.max_reduction_loop
                    )
                ):
                    continue
                staged_seeds.append(
                    make_seed(threads, chunk, cluster, vec, "smem_prefetch", 0)
                )
        seeds = [*register_seeds, *gmem_seeds, *staged_seeds]
        independent = [
            Config.from_dict(
                deepcopy(seed.config) | {"cute_independent_reduction": True}
            )
            for seed in seeds
        ]
        # The register-row lowering (and the scalar epilogue's kept inputs)
        # only act when no later sweep consumes the row; elsewhere these
        # copies would render the very same kernel as their parents.  Nor do
        # they act on a row reloaded from gmem.
        register_rows = (
            [
                Config.from_dict(deepcopy(seed.config) | {"cute_register_row": True})
                for seed in register_seeds
            ]
            if scalar_row
            else []
        )
        kept_inputs = [
            Config.from_dict(
                deepcopy(seed.config) | {"cute_scalar_epilogue_keep_inputs": True}
            )
            for seed in register_rows
        ]
        from ...native_warp_reduction import has_native_redux_reduction

        # The cluster's grouped reduce helpers take only a max or a min
        # natively under the knob (an ``any`` keeps their shuffle
        # reduction); elsewhere these copies would render their parents.
        native_redux = (
            [
                Config.from_dict(deepcopy(seed.config) | {"cute_warp_fp32_redux": True})
                for seed in (
                    [*register_rows, *kept_inputs, *gmem_seeds]
                    if register_rows
                    else seeds
                )
            ]
            if has_native_redux_reduction(device_ir, capability, with_any=False)
            else []
        )
        return dedupe_configs(
            [*seeds, *independent, *register_rows, *kept_inputs, *native_redux]
        )


def _block_size_value_reachable(
    spec: ConfigSpec,
    block_index: int,
    value: int,
) -> bool:
    if block_index < 0 or block_index >= len(spec.block_sizes):
        return False
    fragment = spec.block_sizes[block_index]._fragment(spec)
    return fragment.low <= value <= fragment.high


def _tcgen05_grouped_worklist_carrier_bm(
    spec: ConfigSpec, *, allow_narrow: bool = True
) -> int | None:
    """Logical M carrier tile for grouped worklist configs (256 by default;
    narrower only when ``allow_narrow`` holds and axis 0 was explicitly capped
    below 256 via ``hl.register_block_size(...)``).

    Narrow carriers stay within the authored ceiling (never reopening
    ``axis.max_size`` past ``registered_bounds[1]``) consistently across all
    row counts when ``static_shapes`` and ``owns_every_write`` hold."""
    if _block_size_value_reachable(spec, 0, TCGEN05_TWO_CTA_BLOCK_M):
        return TCGEN05_TWO_CTA_BLOCK_M
    if (
        allow_narrow
        and spec.block_sizes
        and spec.block_sizes[0].registered_bounds is not None
        and spec.block_sizes[0].registered_bounds[1] < TCGEN05_TWO_CTA_BLOCK_M
    ):
        for candidate in (TCGEN05_ONE_CTA_MAX_BLOCK_M, 64, 32):
            if _block_size_value_reachable(spec, 0, candidate):
                return candidate
    return None


def _tcgen05_grouped_worklist_carrier_bn(
    spec: ConfigSpec, *, allow_narrow: bool = True
) -> int | None:
    """Logical N carrier tile for grouped worklist configs (128, or 64 when
    ``allow_narrow`` holds, axis 0 was explicitly capped below 256, and axis 1
    was explicitly registered with 128 unreachable, e.g. N=2880)."""
    if _block_size_value_reachable(spec, 1, 128):
        return 128
    if (
        allow_narrow
        and len(spec.block_sizes) >= 2
        and spec.block_sizes[0].registered_bounds is not None
        and spec.block_sizes[0].registered_bounds[1] < TCGEN05_TWO_CTA_BLOCK_M
        and spec.block_sizes[1].registered_bounds is not None
        and _block_size_value_reachable(spec, 1, 64)
    ):
        return 64
    return None


def _with_grouped_worklist_carrier_bm(
    configs: Sequence[Config],
    carrier_bm: int,
    carrier_bn: int = 128,
) -> list[Config]:
    """Rewrite ``block_sizes[0:2]`` on grouped worklist configs to the
    reachable carrier tile ``(carrier_bm, carrier_bn)``."""
    if carrier_bm == TCGEN05_TWO_CTA_BLOCK_M and carrier_bn == 128:
        return list(configs)
    rewritten: list[Config] = []
    for config in configs:
        if (
            config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
            != TCGEN05_GROUPED_MODE_WORKLIST_NM
        ):
            rewritten.append(config)
            continue
        block_sizes = config.config.get("block_sizes")
        if (
            isinstance(block_sizes, list)
            and len(block_sizes) >= 2
            and (block_sizes[0] != carrier_bm or block_sizes[1] != carrier_bn)
        ):
            updated = deepcopy(config)
            bs = cast("list[int]", updated.config["block_sizes"])
            bs[0] = carrier_bm
            bs[1] = carrier_bn
            rewritten.append(updated)
        else:
            rewritten.append(config)
    return rewritten


def _tcgen05_grouped_dual_b_seeds(
    spec: ConfigSpec,
    analysis: Tcgen05GroupedWorklistAnalysis,
    *,
    capacity_bytes: int,
) -> list[Config]:
    """Table-driven M,N worklist seeds for grouped dual-B shared-A kernels."""
    hints = analysis.seed_facts
    carrier_bm = spec._cute_tcgen05_config.grouped_carrier_bm
    carrier_bn = spec._cute_tcgen05_config.grouped_carrier_bn
    if not all(
        _block_size_value_reachable(spec, index, size)
        for index, size in enumerate((carrier_bm, carrier_bn, 64))
    ):
        return []
    output_dtype_bytes = (
        analysis.output_dtype.itemsize if analysis.output_dtype is not None else 2
    )
    groups = max(hints.groups_hint, 1)
    avg_rows = hints.packed_m_hint / groups
    # Table entries: (cluster_m, cluster_n, source_m, mma_n, c_stages)
    # 1-CTA M,N source_m=64 uses 16x256b T2R where lanes do not own single
    # rows, so dual-B epilogues with aux loads omit smt=64.
    one_cta_entries: tuple[tuple[int, int, int, int, int], ...] = (
        (
            (1, 1, 128, 256, 2),
            (1, 1, 128, 128, 2),
        )
        if analysis.grouped_epilogue_has_aux
        else (
            (1, 1, 64, 128, 2),
            (1, 1, 64, 256, 2),
            (1, 1, 128, 256, 2),
            (1, 1, 128, 128, 2),
        )
    )
    two_cta_entries: tuple[tuple[int, int, int, int, int], ...] = (
        (2, 1, 256, 256, 2),
        (2, 2, 256, 256, 2),
        (2, 1, 256, 128, 2),
        (2, 2, 256, 128, 2),
    )
    ordered = (
        (*one_cta_entries, *two_cta_entries)
        if avg_rows <= 160.0
        else (*two_cta_entries, *one_cta_entries)
    )
    out: list[Config] = []
    for cm, cn, smt, mma_n, c_stages in ordered:
        if cn == 2 and hints.n_hint % (mma_n * 2) != 0:
            continue
        stages = TCGEN05_GROUPED_WORKLIST_MAX_AB_STAGES
        while stages >= 2 and (
            tcgen05_grouped_worklist_smem_bytes(
                group_count=groups,
                device_split_sizes=True,
                sched_stage_count=2,
                bm=smt,
                bn=mma_n,
                bk=64,
                dtype_bytes=2,
                ab_stages=stages,
                acc_stages=2,
                c_stages=c_stages,
                cluster_m=cm,
                output_dtype_bytes=output_dtype_bytes,
                orientation="mn",
                output_staging=analysis.output_staging,
                grouped_dual_b=True,
                a_alignment=1024 if analysis.a_gather_required else 128,
            )
            > capacity_bytes
        ):
            stages -= 1
        if stages < 2:
            continue
        cfg: dict[str, object] = {
            "block_sizes": [carrier_bm, carrier_bn, 64],
            "pid_type": TCGEN05_TWO_CTA_SEED_PID_TYPE,
            TCGEN05_GROUPED_MODE_CONFIG_KEY: TCGEN05_GROUPED_MODE_WORKLIST_NM,
            "tcgen05_grouped_worklist_orientation": "mn",
            TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY: smt,
            TCGEN05_GROUPED_WORKLIST_MMA_N_CONFIG_KEY: mma_n,
            "tcgen05_cluster_m": cm,
            "tcgen05_cluster_n": cn,
            "tcgen05_ab_stages": stages,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": c_stages,
            TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY: 2 if cm == 1 else 1,
        }
        if cm == 1:
            cfg[TCGEN05_WARP_REGISTER_REALLOCATION_CONFIG_KEY] = False
        out.append(Config(**cast("Any", cfg)))
    return dedupe_configs(out)


_TCGEN05_GROUPED_SMALL_GROUP_AVG_ROWS = 160.0


def _emit_one_cta_mn_gather_seeds(
    base_cfg: Config,
    tile_warps: Sequence[tuple[int, Sequence[int]]],
    *,
    groups_hint: int,
    capacity_bytes: int,
) -> list[Config]:
    """Emit compact 1-CTA M,N ``mma_n=256`` seeds for gathered/prologued A."""
    emitted: list[Config] = []
    for d_smt, d_warps_list in tile_warps:
        d_ab = 6
        if capacity_bytes > 0:
            while d_ab >= 2 and (
                tcgen05_grouped_worklist_smem_bytes(
                    group_count=max(groups_hint, 1),
                    device_split_sizes=True,
                    sched_stage_count=2,
                    bm=d_smt,
                    bn=256,
                    bk=64,
                    dtype_bytes=2,
                    ab_stages=d_ab,
                    acc_stages=2,
                    c_stages=2,
                    cluster_m=1,
                    orientation="mn",
                    a_alignment=1024,
                )
                > capacity_bytes
            ):
                d_ab -= 1
        if d_ab < 2:
            continue
        for d_w in d_warps_list:
            dc = deepcopy(base_cfg)
            dc.config.update(
                {
                    "tcgen05_cluster_m": 1,
                    "tcgen05_cluster_n": 1,
                    TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY: d_smt,
                    "tcgen05_grouped_worklist_mma_n": 256,
                    "tcgen05_ab_stages": d_ab,
                    "tcgen05_acc_stages": 2,
                    "tcgen05_c_stages": 2,
                    TCGEN05_GROUPED_A_WARPS_CONFIG_KEY: d_w,
                    TCGEN05_WARP_REGISTER_REALLOCATION_CONFIG_KEY: False,
                }
            )
            dc.config.pop(TCGEN05_CONSUMER_REGS_CONFIG_KEY, None)
            dc.config.pop(TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY, None)
            emitted.append(dc)
            if d_w == d_warps_list[0]:
                emitted.append(_make_grouped_mailbox_clc_seed(dc))
    return emitted


def _emit_one_cta_bk128_decode_seeds(
    copy_cfg: Config,
    *,
    state: CuteTcgen05Config | None,
    a_warps: int,
    avg_rows: float,
    b_major: str,
    k_hint: int,
    n_hint: int,
    groups_hint: int,
    capacity_bytes: int,
    mn_full_allocation_supported: bool,
) -> list[Config]:
    """Emit compact 1-CTA M,N 64x128 BK=128 decode seeds (static + CLC) when
    ``block_k`` admits 128 on deep-K K-major binds."""
    if (
        avg_rows > 64.0
        or b_major != "k"
        or k_hint < 128
        or k_hint % 128 != 0
        or (n_hint > 0 and n_hint % 128 != 0)
        or state is None
    ):
        return []
    k_idx = facts._direct_entry_k_block_index(state)
    if k_idx is None:
        return []
    k_frag = cast(
        "BlockSizeFragment",
        state.config_spec.block_sizes[k_idx]._fragment(state.config_spec),
    )
    base_bs = copy_cfg.config.get("block_sizes")
    if (
        not isinstance(base_bs, list)
        or k_idx >= len(base_bs)
        or not (k_frag.low <= 128 <= k_frag.high)
    ):
        return []
    bk128_ab = 4
    if capacity_bytes > 0:
        while bk128_ab >= 2 and (
            tcgen05_grouped_worklist_smem_bytes(
                group_count=max(groups_hint, 1),
                device_split_sizes=True,
                sched_stage_count=2,
                bm=64,
                bn=128,
                bk=128,
                dtype_bytes=2,
                ab_stages=bk128_ab,
                acc_stages=2,
                c_stages=2,
                cluster_m=1,
                orientation="mn",
                a_alignment=1024,
            )
            > capacity_bytes
        ):
            bk128_ab -= 1
    if bk128_ab < 2:
        return []
    bk128_cfg = deepcopy(copy_cfg)
    bk128_bs = list(base_bs)
    bk128_bs[k_idx] = 128
    bk128_cfg.config.update(
        {
            "block_sizes": bk128_bs,
            "tcgen05_cluster_m": 1,
            "tcgen05_cluster_n": 1,
            TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY: 64,
            "tcgen05_grouped_worklist_mma_n": 128,
            "tcgen05_ab_stages": bk128_ab,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
            TCGEN05_GROUPED_A_WARPS_CONFIG_KEY: a_warps,
            TCGEN05_WARP_REGISTER_REALLOCATION_CONFIG_KEY: False,
        }
    )
    bk128_cfg.config.pop(TCGEN05_CONSUMER_REGS_CONFIG_KEY, None)
    if mn_full_allocation_supported:
        bk128_cfg.config[TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY] = True
    else:
        bk128_cfg.config.pop(TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY, None)
    return [bk128_cfg, _make_grouped_mailbox_clc_seed(bk128_cfg)]


def _tcgen05_grouped_a_gather_seeds(
    seeds: Sequence[Config],
    *,
    has_prologue: bool = False,
    is_dual_b: bool = False,
    b_major: str = "k",
    n_hint: int = 0,
    k_hint: int = 0,
    groups_hint: int = 1,
    packed_m_hint: int = 0,
    capacity_bytes: int = 0,
    nm_deep_ring_allowed: bool = True,
    mn_full_allocation_supported: bool = False,
    device_mn_swizzle_supported: bool = False,
    state: CuteTcgen05Config | None = None,
) -> list[Config]:
    """Attach gathered-A / pointwise-prologue producer knobs (``cpasync`` /
    ``gather4`` / ``ldst``), wide-N (``mma_n=512``), cooperative N-cluster
    (``cluster_n=2``), and compact 1-CTA M,N gather seeds."""
    from ...cute_mma import _tcgen05_full_allocation_b_index_domain
    from ...device_state import Tcgen05Orientation
    from ...tcgen05.grouped_a_producer import grouped_a_producer_kind_supported

    out: list[Config] = []
    wide_priority: list[Config] = []
    decode_priority: list[Config] = []
    decode_1cta_emitted = False
    avg_rows = (
        packed_m_hint / groups_hint if groups_hint > 0 and packed_m_hint > 0 else 256.0
    )
    decode_regime = avg_rows <= 64.0
    forbid_wide_n = bool(state is not None and state.grouped_scatter_add)
    forbid_one_cta_m64 = bool(
        state is not None
        and state.grouped_epilogue
        and (not state.grouped_dual_b or state.grouped_epilogue_has_aux)
    )
    # ``mn_full_allocation_supported`` verifies the shared purity/contiguous-A
    # preconditions; add the 1-CTA N,M K-major W domain and divisibility checks
    # matching ``cute_mma``'s ``tcgen05_grouped_full_allocation_a`` proof.
    nm_1cta_imm_w = (
        not has_prologue
        and not is_dual_b
        and b_major == "k"
        and mn_full_allocation_supported
        and n_hint > 0
        and n_hint % 128 == 0
        and k_hint > 0
        and _tcgen05_full_allocation_b_index_domain(
            max(groups_hint, 1) * n_hint, k_hint, 128
        )
    )

    def _fit_ab(
        *,
        bm: int,
        bn: int,
        n_subtiles: int,
        coop: bool,
        epi_tile: tuple[int, int] | None = None,
        cluster_m: int = 2,
        cluster_n: int = 1,
        c_stages: int = 2,
        sched_stage_count: int = 1,
        candidates: Sequence[int] = (4, 3, 2),
    ) -> int | None:
        if capacity_bytes <= 0:
            return candidates[0]
        decoupled_a = (
            (not has_prologue) and cluster_m == 2 and cluster_n == 1 and not coop
        )
        cta_rows = bm // cluster_m
        pre_rows_cta = (
            cta_rows
            if (decoupled_a and sched_stage_count >= 2 and cta_rows % 32 == 0)
            else 0
        )
        for ab in candidates:
            if (
                tcgen05_grouped_worklist_smem_bytes(
                    group_count=max(groups_hint, 1),
                    device_split_sizes=True,
                    sched_stage_count=sched_stage_count,
                    bm=bm,
                    bn=bn,
                    bk=64,
                    dtype_bytes=2,
                    ab_stages=ab,
                    acc_stages=2,
                    c_stages=c_stages,
                    cluster_m=cluster_m,
                    orientation="mn",
                    epi_tile_shape=epi_tile,
                    n_subtile_count=n_subtiles,
                    grouped_a_coop=coop,
                    decoupled_a_pipeline=decoupled_a,
                    pre_rows_cta_rows=pre_rows_cta,
                    a_alignment=1024,
                )
                <= capacity_bytes
            ):
                return ab
        return None

    def _make_wide_seed(
        base_cfg: Config, *, cn: int, ab_st: int, epi32: bool
    ) -> Config:
        cand = deepcopy(base_cfg)
        cand.config.update(
            {
                "tcgen05_grouped_worklist_mma_n": 512,
                "tcgen05_cluster_n": cn,
                "tcgen05_ab_stages": ab_st,
                "tcgen05_acc_stages": 2,
                "tcgen05_c_stages": 2,
            }
        )
        if epi32:
            cand.config.update(
                {
                    TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY: Tcgen05LayoutStrategy.EXPLICIT_EPI_TILE.value,
                    TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_M_KEY: 128,
                    TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_N_KEY: 32,
                    TCGEN05_LAYOUT_OVERRIDES_D_STORE_BOX_N_KEY: 32,
                }
            )
        return cand

    def _append_wide_clc(
        bucket: list[Config], base_cfg: Config, ab_val: int, *, epi32: bool
    ) -> None:
        w_clc = _make_grouped_mailbox_clc_seed(
            _make_wide_seed(base_cfg, cn=1, ab_st=ab_val, epi32=epi32)
        )
        bucket.append(w_clc)
        if device_mn_swizzle_supported:
            w_clc_swz = deepcopy(w_clc)
            w_clc_swz.config[TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY] = 8
            bucket.append(w_clc_swz)

    for seed in seeds:
        cfg = seed.config
        if cfg.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) != TCGEN05_GROUPED_MODE_WORKLIST_NM:
            continue
        if any(
            cfg.get(k)
            for k in (
                TCGEN05_GROUPED_D_SHIFT_CONFIG_KEY,
                TCGEN05_GROUPED_BALANCED_WORKERS_CONFIG_KEY,
                TCGEN05_GROUPED_AB_TILE_K_CONFIG_KEY,
                TCGEN05_GROUPED_PREFIX_ADAPTIVE_N_CONFIG_KEY,
                TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY,
            )
        ):
            continue
        orient_raw = cfg.get("tcgen05_grouped_worklist_orientation", "nm")
        orientation = (
            Tcgen05Orientation.MN if orient_raw == "mn" else Tcgen05Orientation.NM
        )
        smt = cfg.get(TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY, 224)
        cluster_m = cfg.get("tcgen05_cluster_m", 1)
        block_sizes = cfg.get("block_sizes")
        if (
            not isinstance(smt, int)
            or not isinstance(cluster_m, int)
            or not isinstance(block_sizes, list)
            or len(block_sizes) < 3
            or not isinstance(block_sizes[2], int)
        ):
            continue
        bk = block_sizes[2]
        mma_n = cfg.get("tcgen05_grouped_worklist_mma_n")
        mn_wide_n = (
            orientation is Tcgen05Orientation.MN
            and isinstance(mma_n, int)
            and mma_n >= 192
        )
        if has_prologue:
            warp_list = (8, 4) if (cluster_m != 2 or mn_wide_n) else (16, 8, 4)
            variants: list[tuple[str, int]] = [
                (TCGEN05_GROUPED_A_PRODUCER_LDST, w) for w in warp_list
            ]
        elif orientation is Tcgen05Orientation.NM and cluster_m == 1 and smt <= 64:
            variants = [
                (TCGEN05_GROUPED_A_PRODUCER_GATHER4, 0),
                (TCGEN05_GROUPED_A_PRODUCER_CPASYNC, 4),
            ]
        elif cluster_m == 2:
            variants = [
                (TCGEN05_GROUPED_A_PRODUCER_CPASYNC, 8),
                (TCGEN05_GROUPED_A_PRODUCER_CPASYNC, 4),
                *(
                    [(TCGEN05_GROUPED_A_PRODUCER_CPASYNC, 16)]
                    if smt in (128, 256) and not mn_wide_n
                    else []
                ),
            ]
        else:
            variants = [
                (TCGEN05_GROUPED_A_PRODUCER_CPASYNC, 4),
                *(
                    [(TCGEN05_GROUPED_A_PRODUCER_GATHER4, 0)]
                    if orientation is Tcgen05Orientation.NM
                    else []
                ),
            ]

        for kind, warps in variants:
            if not grouped_a_producer_kind_supported(
                kind,
                orientation=orientation,
                source_m_tile=smt,
                cluster_m=cluster_m,
                bk=bk,
                num_a_warps=warps,
                has_prologue=has_prologue,
            ):
                continue
            copy_cfg = deepcopy(seed)
            copy_cfg.config[TCGEN05_GROUPED_A_PRODUCER_CONFIG_KEY] = kind
            if warps:
                copy_cfg.config[TCGEN05_GROUPED_A_WARPS_CONFIG_KEY] = warps
            else:
                copy_cfg.config.pop(TCGEN05_GROUPED_A_WARPS_CONFIG_KEY, None)
            if orientation is Tcgen05Orientation.NM:
                if cluster_m == 1 and nm_1cta_imm_w:
                    copy_cfg.config[TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY] = True
                else:
                    copy_cfg.config.pop(
                        TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY, None
                    )
            ab_st = copy_cfg.config.get("tcgen05_ab_stages")
            if (
                orientation is Tcgen05Orientation.NM
                and cluster_m == 1
                and kind == TCGEN05_GROUPED_A_PRODUCER_GATHER4
                and nm_deep_ring_allowed
                and smt <= 32
                and isinstance(ab_st, int)
                and ab_st < 8
            ):
                # Validate against normalization's exact footprint check (which
                # includes output_dtype_bytes, sched_stage_count, and alignment)
                # so an FP32 output or high group count never exceeds SMEM.
                probe_cfg = dict(copy_cfg.config)
                probe_cfg["tcgen05_ab_stages"] = 8
                fits_8 = (
                    not smem.grouped_worklist_nm_ring_exceeds_footprint(
                        state, probe_cfg
                    )
                    if state is not None
                    else (
                        capacity_bytes <= 0
                        or tcgen05_grouped_worklist_smem_bytes(
                            group_count=max(groups_hint, 1),
                            device_split_sizes=True,
                            sched_stage_count=1,
                            bm=128,
                            bn=smt,
                            bk=bk,
                            dtype_bytes=2,
                            ab_stages=8,
                            acc_stages=2,
                            c_stages=2,
                            cluster_m=1,
                            orientation="nm",
                            b_alignment=1024,
                        )
                        <= capacity_bytes
                    )
                )
                if fits_8:
                    ab_st = 8
                    copy_cfg.config["tcgen05_ab_stages"] = ab_st
            if has_prologue and isinstance(ab_st, int) and ab_st > 4 and smt >= 128:
                ab_st -= 1
                copy_cfg.config["tcgen05_ab_stages"] = ab_st
            elif (
                not has_prologue
                and isinstance(ab_st, int)
                and ab_st > 2
                and orientation is Tcgen05Orientation.MN
                and isinstance(mma_n, int)
                and capacity_bytes > 0
            ):
                # Gathered-A aligns sA to 1024 B (SW128); clamp ab_stages to
                # the deepest ring that fits the exact per-CTA SMEM budget.
                raw_c_st = copy_cfg.config.get("tcgen05_c_stages", 2)
                seed_c_st = (
                    raw_c_st if isinstance(raw_c_st, int) and raw_c_st > 0 else 2
                )
                raw_sched_st = copy_cfg.config.get("tcgen05_sched_stage_count")
                seed_sched_st = (
                    raw_sched_st
                    if isinstance(raw_sched_st, int) and raw_sched_st > 0
                    else (2 if cluster_m == 1 else 1)
                )
                fitted_ab = _fit_ab(
                    bm=smt,
                    bn=mma_n,
                    n_subtiles=1,
                    coop=False,
                    cluster_m=cluster_m,
                    c_stages=seed_c_st,
                    sched_stage_count=seed_sched_st,
                    candidates=range(ab_st, 1, -1),
                )
                if fitted_ab is not None and fitted_ab < ab_st:
                    ab_st = fitted_ab
                    copy_cfg.config["tcgen05_ab_stages"] = ab_st
            if (
                orientation is Tcgen05Orientation.NM
                and not nm_deep_ring_allowed
                and isinstance(ab_st, int)
                and ab_st > TCGEN05_GROUPED_WORKLIST_NM_BESIDE_MAX_AB_STAGES
            ):
                copy_cfg.config["tcgen05_ab_stages"] = (
                    TCGEN05_GROUPED_WORKLIST_NM_BESIDE_MAX_AB_STAGES
                )
            cn_cur = copy_cfg.config.get("tcgen05_cluster_n", 1)
            is_mn_2cta_256 = (
                orientation is Tcgen05Orientation.MN
                and cluster_m == 2
                and smt == 256
                and bk == 64
                and mma_n == 256
            )
            cpasync_mn_2cta_256 = (
                not has_prologue
                and not is_dual_b
                and kind == TCGEN05_GROUPED_A_PRODUCER_CPASYNC
                and is_mn_2cta_256
                and cn_cur == 1
                and warps in (8, 4)
            )
            if cpasync_mn_2cta_256 and mn_full_allocation_supported:
                copy_cfg.config[TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY] = True
            out.append(copy_cfg)

            if cpasync_mn_2cta_256:
                clc_256 = _make_grouped_mailbox_clc_seed(copy_cfg)
                clc_sched_st = TCGEN05_CLC_SEARCH_SCHED_STAGE_COUNT
                if isinstance(ab_st, int) and ab_st > 2 and capacity_bytes > 0:
                    raw_clc_c = clc_256.config.get("tcgen05_c_stages", 2)
                    clc_c_st = (
                        raw_clc_c if isinstance(raw_clc_c, int) and raw_clc_c > 0 else 2
                    )
                    fitted_clc = _fit_ab(
                        bm=smt,
                        bn=256,
                        n_subtiles=1,
                        coop=False,
                        cluster_m=cluster_m,
                        c_stages=clc_c_st,
                        sched_stage_count=clc_sched_st,
                        candidates=range(ab_st, 1, -1),
                    )
                    if fitted_clc is not None and fitted_clc < ab_st:
                        clc_256.config["tcgen05_ab_stages"] = fitted_clc
                out.append(clc_256)
                # Whenever the default (128, 64) C-ring forces 256x256 static or
                # 4-stage CLC below ab_stages=6 (e.g. E>=32 under 4-stage CLC),
                # narrowing epi_tile to (128, 32) saves 16 KiB and recovers
                # ab_stages=6 with 4-stage CLC (and c_stages=3 for short K).
                clc_ab_st = clc_256.config.get("tcgen05_ab_stages", ab_st)
                if (
                    isinstance(clc_ab_st, int)
                    and clc_ab_st < 6
                    and capacity_bytes > 0
                    and warps == 8
                ):
                    ab_e32_256 = _fit_ab(
                        bm=smt,
                        bn=256,
                        n_subtiles=1,
                        coop=False,
                        epi_tile=(128, 32),
                        cluster_m=cluster_m,
                        c_stages=2,
                        sched_stage_count=clc_sched_st,
                        candidates=range(6, clc_ab_st, -1),
                    )
                    if ab_e32_256 is not None:
                        e32_256 = deepcopy(copy_cfg)
                        e32_256.config.update(
                            {
                                "tcgen05_ab_stages": ab_e32_256,
                                "tcgen05_c_stages": 2,
                                TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY: (
                                    Tcgen05LayoutStrategy.EXPLICIT_EPI_TILE.value
                                ),
                                TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_M_KEY: 128,
                                TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_N_KEY: 32,
                                TCGEN05_LAYOUT_OVERRIDES_D_STORE_BOX_N_KEY: 32,
                            }
                        )
                        out.append(e32_256)
                        e32_256_clc = _make_grouped_mailbox_clc_seed(e32_256)
                        out.append(e32_256_clc)
                        if device_mn_swizzle_supported:
                            e32_256_clc_swz = deepcopy(e32_256_clc)
                            e32_256_clc_swz.config[
                                TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY
                            ] = 8
                            out.append(e32_256_clc_swz)
                        if (
                            0 < k_hint <= 512
                            and _fit_ab(
                                bm=smt,
                                bn=256,
                                n_subtiles=1,
                                coop=False,
                                epi_tile=(128, 32),
                                cluster_m=cluster_m,
                                c_stages=3,
                                sched_stage_count=clc_sched_st,
                                candidates=(ab_e32_256,),
                            )
                            is not None
                        ):
                            e32_256_c3 = deepcopy(e32_256_clc)
                            e32_256_c3.config["tcgen05_c_stages"] = 3
                            if device_mn_swizzle_supported:
                                e32_256_c3.config[
                                    TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY
                                ] = 8
                            out.append(e32_256_c3)
                            e32_256_c3_aw4 = deepcopy(e32_256_c3)
                            e32_256_c3_aw4.config[
                                TCGEN05_GROUPED_A_WARPS_CONFIG_KEY
                            ] = 4
                            out.append(e32_256_c3_aw4)
                if not forbid_wide_n and (n_hint <= 0 or n_hint >= 512):
                    ab_std = _fit_ab(bm=256, bn=256, n_subtiles=2, coop=False)
                    ab_e32 = _fit_ab(
                        bm=256,
                        bn=256,
                        n_subtiles=2,
                        coop=False,
                        epi_tile=(128, 32),
                    )
                    ab_std_clc = _fit_ab(
                        bm=256,
                        bn=256,
                        n_subtiles=2,
                        coop=False,
                        sched_stage_count=clc_sched_st,
                    )
                    ab_e32_clc = _fit_ab(
                        bm=256,
                        bn=256,
                        n_subtiles=2,
                        coop=False,
                        epi_tile=(128, 32),
                        sched_stage_count=clc_sched_st,
                    )
                    target_bucket = wide_priority if warps == 8 else out

                    if ab_e32 is not None and (ab_std is None or ab_e32 > ab_std):
                        target_bucket.append(
                            _make_wide_seed(copy_cfg, cn=1, ab_st=ab_e32, epi32=True)
                        )
                    if ab_e32_clc is not None and (
                        ab_std_clc is None or ab_e32_clc > ab_std_clc
                    ):
                        _append_wide_clc(
                            target_bucket, copy_cfg, ab_e32_clc, epi32=True
                        )
                    if ab_std is not None:
                        target_bucket.append(
                            _make_wide_seed(copy_cfg, cn=1, ab_st=ab_std, epi32=False)
                        )
                    if ab_std_clc is not None:
                        _append_wide_clc(
                            target_bucket, copy_cfg, ab_std_clc, epi32=False
                        )
            if (
                not has_prologue
                and not is_dual_b
                and not decode_1cta_emitted
                and kind == TCGEN05_GROUPED_A_PRODUCER_CPASYNC
                and is_mn_2cta_256
                and warps == 8
                and cn_cur == 1
            ):
                decode_1cta_emitted = True
                cpasync_1cta_tiles = (
                    ((128, (8, 4)),)
                    if forbid_one_cta_m64
                    else ((128, (8, 4)), (64, (8, 4)))
                )
                decode_priority.extend(
                    _emit_one_cta_mn_gather_seeds(
                        copy_cfg,
                        cpasync_1cta_tiles,
                        groups_hint=groups_hint,
                        capacity_bytes=capacity_bytes,
                    )
                )
                # Deep-K decode regimes (small avg rows per group with K divisible
                # by 128) benefit from a compact 1-CTA 64x128 BK=128 tile
                # (cpasync aw=4, ldst prologue aw=16) that halves K-loop steps
                # and matches 1-CTA [64, 128, 128] library schedules.
                if not forbid_one_cta_m64:
                    decode_priority.extend(
                        _emit_one_cta_bk128_decode_seeds(
                            copy_cfg,
                            state=state,
                            a_warps=4,
                            avg_rows=avg_rows,
                            b_major=b_major,
                            k_hint=k_hint,
                            n_hint=n_hint,
                            groups_hint=groups_hint,
                            capacity_bytes=capacity_bytes,
                            mn_full_allocation_supported=mn_full_allocation_supported,
                        )
                    )
            if (
                has_prologue
                and not is_dual_b
                and kind == TCGEN05_GROUPED_A_PRODUCER_LDST
                and is_mn_2cta_256
                and warps in (8, 4)
            ):
                if cn_cur == 1 and (n_hint <= 0 or -(-n_hint // 256) % 2 == 0):
                    base_ab = int(
                        cast("int", copy_cfg.config.get("tcgen05_ab_stages", 4))
                    )
                    coop_ab = _fit_ab(
                        bm=256,
                        bn=256,
                        n_subtiles=1,
                        coop=True,
                        candidates=range(base_ab, 1, -1),
                    )
                    if coop_ab is not None:
                        coop_256 = deepcopy(copy_cfg)
                        coop_256.config.update(
                            {
                                "tcgen05_cluster_n": 2,
                                "tcgen05_c_stages": 2,
                                "tcgen05_ab_stages": coop_ab,
                            }
                        )
                        out.append(coop_256)
                if not forbid_wide_n and (n_hint <= 0 or n_hint >= 512):
                    target_bucket = wide_priority if warps == 8 else out
                    cn_modes: list[tuple[int, bool]] = []
                    if cn_cur == 1:
                        cn_modes.append((1, False))
                    if n_hint <= 0 or -(-n_hint // 512) % 2 == 0:
                        cn_modes.append((2, True))
                    for cn_val, is_coop in cn_modes:
                        ab_std = _fit_ab(
                            bm=256,
                            bn=256,
                            n_subtiles=2,
                            coop=is_coop,
                            cluster_n=cn_val,
                        )
                        ab_e32 = _fit_ab(
                            bm=256,
                            bn=256,
                            n_subtiles=2,
                            coop=is_coop,
                            epi_tile=(128, 32),
                            cluster_n=cn_val,
                        )
                        if ab_e32 is not None and (ab_std is None or ab_e32 > ab_std):
                            target_bucket.append(
                                _make_wide_seed(
                                    copy_cfg, cn=cn_val, ab_st=ab_e32, epi32=True
                                )
                            )
                        if ab_std is not None:
                            target_bucket.append(
                                _make_wide_seed(
                                    copy_cfg, cn=cn_val, ab_st=ab_std, epi32=False
                                )
                            )
                if not decode_1cta_emitted and cn_cur == 1 and warps == 8:
                    decode_1cta_emitted = True
                    ldst_1cta_tiles = (
                        ((128, (8,)),)
                        if forbid_one_cta_m64
                        else ((64, (16, 8)), (128, (8,)))
                    )
                    decode_priority.extend(
                        _emit_one_cta_mn_gather_seeds(
                            copy_cfg,
                            ldst_1cta_tiles,
                            groups_hint=groups_hint,
                            capacity_bytes=capacity_bytes,
                        )
                    )
                    if not forbid_one_cta_m64:
                        decode_priority.extend(
                            _emit_one_cta_bk128_decode_seeds(
                                copy_cfg,
                                state=state,
                                a_warps=16,
                                avg_rows=avg_rows,
                                b_major=b_major,
                                k_hint=k_hint,
                                n_hint=n_hint,
                                groups_hint=groups_hint,
                                capacity_bytes=capacity_bytes,
                                mn_full_allocation_supported=mn_full_allocation_supported,
                            )
                        )

    if decode_regime or (
        not has_prologue and avg_rows <= _TCGEN05_GROUPED_SMALL_GROUP_AVG_ROWS
    ):
        ordered = [*decode_priority, *out, *wide_priority]
    else:
        ordered = [*wide_priority, *out, *decode_priority]
    return dedupe_configs(ordered)


def _make_grouped_mailbox_clc_seed(seed: Config) -> Config:
    """Return a ``GROUPED_MAILBOX`` dynamic CLC twin of a device-offset grouped seed."""
    clc = deepcopy(seed)
    sched_stages = (
        2
        if seed.config.get("tcgen05_cluster_m", 1) == 1
        else TCGEN05_CLC_SEARCH_SCHED_STAGE_COUNT
    )
    clc.config.update(
        {
            TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: (
                Tcgen05PersistenceModel.CLC_PERSISTENT.value
            ),
            TCGEN05_STRATEGY_CONFIG_KEY: (
                Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
            ),
            TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY: 1,
            TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY: sched_stages,
            "cute_pdl": True,
        }
    )
    clc.config.pop(TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY, None)
    clc.config.pop(TCGEN05_WARP_REGISTER_REALLOCATION_CONFIG_KEY, None)
    return clc


def _tcgen05_grouped_epilogue_mn_seeds(
    seeds: Sequence[Config],
    *,
    group_count: int,
    packed_m_hint: int,
    n_hint: int,
    dtype_bytes: int,
    output_dtype_bytes: int,
    capacity_bytes: int,
    output_staging: str,
    mn_full_allocation_supported: bool = False,
) -> list[Config]:
    """Emit 1-CTA M,N (``128x128`` / ``128x256``), immutable-B, and
    ``GROUPED_MAILBOX`` CLC seeds for grouped pointwise epilogue and
    scatter-add worklists."""
    extra: list[Config] = []
    clc_seen: set[tuple[int, int, int]] = set()
    mn_template: Config | None = None
    for seed in seeds:
        cfg = seed.config
        if (
            cfg.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) != TCGEN05_GROUPED_MODE_WORKLIST_NM
            or cfg.get("tcgen05_grouped_worklist_orientation", "nm") != "mn"
            or cfg.get("tcgen05_cluster_n", 1) != 1
        ):
            continue
        if mn_template is None:
            mn_template = seed
        cm = cfg.get("tcgen05_cluster_m", 1)
        smt = cfg.get(TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY)
        mma_n = cfg.get(TCGEN05_GROUPED_WORKLIST_MMA_N_CONFIG_KEY)
        if (
            isinstance(cm, int)
            and isinstance(smt, int)
            and isinstance(mma_n, int)
            and (cm, smt, mma_n) not in clc_seen
        ):
            clc_seen.add((cm, smt, mma_n))
            base = deepcopy(seed)
            if mn_full_allocation_supported:
                base.config[TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY] = True
                extra.append(base)
            extra.append(_make_grouped_mailbox_clc_seed(base))
    if mn_template is None:
        return extra
    avg_rows = (
        packed_m_hint / group_count if packed_m_hint > 0 and group_count > 0 else 0.0
    )
    if packed_m_hint > 0 and avg_rows > 128.0:
        return extra
    for mma_n in (128, 256):
        if n_hint > 0 and n_hint < mma_n:
            continue
        c_st = 2
        best_ab: int | None = None
        for cand_ab in range(8, 1, -1):
            if (
                capacity_bytes <= 0
                or tcgen05_grouped_worklist_smem_bytes(
                    group_count=max(group_count, 1),
                    device_split_sizes=True,
                    sched_stage_count=2,
                    bm=128,
                    bn=mma_n,
                    bk=64,
                    dtype_bytes=dtype_bytes,
                    output_dtype_bytes=output_dtype_bytes,
                    ab_stages=cand_ab,
                    acc_stages=2,
                    c_stages=c_st,
                    cluster_m=1,
                    orientation="mn",
                    output_staging=output_staging,
                )
                <= capacity_bytes
            ):
                best_ab = cand_ab
                break
        if best_ab is None:
            continue
        one_cta = deepcopy(mn_template)
        one_cta.config.update(
            {
                "tcgen05_cluster_m": 1,
                "tcgen05_cluster_n": 1,
                TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY: 128,
                TCGEN05_GROUPED_WORKLIST_MMA_N_CONFIG_KEY: mma_n,
                "tcgen05_ab_stages": best_ab,
                "tcgen05_c_stages": 2,
                TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: (
                    Tcgen05PersistenceModel.STATIC_PERSISTENT.value
                ),
                TCGEN05_STRATEGY_CONFIG_KEY: Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value,
                TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY: 0,
                "cute_pdl": True,
            }
        )
        if mn_full_allocation_supported:
            one_cta.config[TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY] = True
        one_cta.config.pop(TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY, None)
        one_cta.config.pop(TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY, None)
        extra.extend((one_cta, _make_grouped_mailbox_clc_seed(one_cta)))
    return extra


def _tcgen05_grouped_epi32_seeds(
    seeds: Sequence[Config],
    *,
    group_count: int,
    dtype_bytes: int,
    output_dtype_bytes: int,
    capacity_bytes: int,
    output_staging: str,
) -> list[Config]:
    """Add compact ``(128, 32)`` explicit-epilogue-tile variants of the leading
    M,N 2-CTA ``source_m_tile=256, mma_n=256`` seed for grouped pointwise
    epilogues."""
    extra: list[Config] = []
    for seed in seeds:
        cfg = seed.config
        blocks = cfg.get("block_sizes")
        ab_st = cfg.get("tcgen05_ab_stages")
        if (
            cfg.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) != TCGEN05_GROUPED_MODE_WORKLIST_NM
            or cfg.get("tcgen05_grouped_worklist_orientation", "nm") != "mn"
            or cfg.get("tcgen05_cluster_m", 1) != 2
            or cfg.get("tcgen05_cluster_n", 1) != 1
            or cfg.get("tcgen05_grouped_worklist_mma_n") != 256
            or cfg.get("tcgen05_grouped_worklist_source_m_tile") != 256
            or not isinstance(blocks, (list, tuple))
            or len(blocks) < 3
            or blocks[2] != 64
            or not isinstance(ab_st, int)
            or ab_st < 2
        ):
            continue
        sched_st = cfg.get("tcgen05_sched_stage_count", 1)
        sched_stages = sched_st if isinstance(sched_st, int) and sched_st > 0 else 1
        for c_stages in (2, 4):
            if capacity_bytes > 0 and (
                tcgen05_grouped_worklist_smem_bytes(
                    group_count=max(group_count, 1),
                    device_split_sizes=True,
                    sched_stage_count=sched_stages,
                    bm=256,
                    bn=256,
                    bk=64,
                    dtype_bytes=dtype_bytes,
                    output_dtype_bytes=output_dtype_bytes,
                    ab_stages=ab_st,
                    acc_stages=2,
                    c_stages=c_stages,
                    cluster_m=2,
                    orientation="mn",
                    epi_tile_shape=(128, 32),
                    output_staging=output_staging,
                )
                > capacity_bytes
            ):
                continue
            cand = deepcopy(seed)
            cand.config.update(
                {
                    "tcgen05_c_stages": c_stages,
                    TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY: Tcgen05LayoutStrategy.EXPLICIT_EPI_TILE.value,
                    TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_M_KEY: 128,
                    TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_N_KEY: 32,
                    TCGEN05_LAYOUT_OVERRIDES_D_STORE_BOX_N_KEY: 32,
                }
            )
            extra.append(cand)
        break
    return extra


def _tcgen05_grouped_mn_epi32_ab6_clc_seeds(
    seeds: Sequence[Config],
    *,
    group_count: int,
    dtype_bytes: int,
    output_dtype_bytes: int,
    capacity_bytes: int,
    output_staging: str,
    mn_full_allocation_supported: bool,
    device_mn_swizzle_supported: bool,
) -> list[Config]:
    """Emit explicit ``(128, 32)`` epilogue-tile ``256x256`` ``ab_stages=6``
    4-stage ``GROUPED_MAILBOX`` CLC seeds for M,N device-offset worklists when
    the default ``(128, 64)`` C-ring pushes 4-stage CLC below ``ab_stages=6``."""
    extra: list[Config] = []
    if group_count < 32:
        return extra
    clc_sched_st = TCGEN05_CLC_SEARCH_SCHED_STAGE_COUNT
    if any(
        s.config.get("tcgen05_grouped_worklist_orientation", "nm") == "mn"
        and s.config.get("tcgen05_cluster_m", 1) == 2
        and s.config.get("tcgen05_cluster_n", 1) == 1
        and s.config.get("tcgen05_grouped_worklist_mma_n") == 256
        and s.config.get("tcgen05_grouped_worklist_source_m_tile") == 256
        and s.config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
        == Tcgen05PersistenceModel.CLC_PERSISTENT.value
        and isinstance(s.config.get("tcgen05_ab_stages"), int)
        and cast("int", s.config.get("tcgen05_ab_stages")) >= 6
        for s in seeds
    ):
        return extra
    for seed in seeds:
        cfg = seed.config
        blocks = cfg.get("block_sizes")
        if (
            cfg.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) != TCGEN05_GROUPED_MODE_WORKLIST_NM
            or cfg.get("tcgen05_grouped_worklist_orientation", "nm") != "mn"
            or cfg.get("tcgen05_cluster_m", 1) != 2
            or cfg.get("tcgen05_cluster_n", 1) != 1
            or cfg.get("tcgen05_grouped_worklist_mma_n") != 256
            or cfg.get("tcgen05_grouped_worklist_source_m_tile") != 256
            or any(
                cfg.get(k)
                for k in (
                    TCGEN05_GROUPED_BALANCED_WORKERS_CONFIG_KEY,
                    TCGEN05_GROUPED_AB_TILE_K_CONFIG_KEY,
                    TCGEN05_GROUPED_PREFIX_ADAPTIVE_N_CONFIG_KEY,
                    TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY,
                )
            )
            or not isinstance(blocks, (list, tuple))
            or len(blocks) < 3
            or blocks[2] != 64
        ):
            continue
        if capacity_bytes > 0 and (
            tcgen05_grouped_worklist_smem_bytes(
                group_count=max(group_count, 1),
                device_split_sizes=True,
                sched_stage_count=clc_sched_st,
                bm=256,
                bn=256,
                bk=64,
                dtype_bytes=dtype_bytes,
                output_dtype_bytes=output_dtype_bytes,
                ab_stages=6,
                acc_stages=2,
                c_stages=2,
                cluster_m=2,
                orientation="mn",
                epi_tile_shape=(128, 32),
                immutable_ab_tensormaps=mn_full_allocation_supported,
                output_staging=output_staging,
            )
            > capacity_bytes
        ):
            break
        cand = _make_grouped_mailbox_clc_seed(seed)
        cand.config.pop(TCGEN05_GROUPED_D_SHIFT_CONFIG_KEY, None)
        cand.config.update(
            {
                "tcgen05_ab_stages": 6,
                "tcgen05_c_stages": 2,
                TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY: Tcgen05LayoutStrategy.EXPLICIT_EPI_TILE.value,
                TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_M_KEY: 128,
                TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_N_KEY: 32,
                TCGEN05_LAYOUT_OVERRIDES_D_STORE_BOX_N_KEY: 32,
            }
        )
        if mn_full_allocation_supported:
            cand.config[TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY] = True
        extra.append(cand)
        if device_mn_swizzle_supported:
            swz = deepcopy(cand)
            swz.config[TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY] = 8
            extra.append(swz)
        break
    return extra


def _filter_reachable_block_size_configs(
    spec: ConfigSpec,
    configs: Sequence[Config],
) -> list[Config]:
    """Keep seeds whose block sizes are reachable in the live config spec."""
    result: list[Config] = []
    for config in configs:
        block_sizes = config.config.get("block_sizes")
        if not isinstance(block_sizes, list) or len(block_sizes) != len(
            spec.block_sizes
        ):
            continue
        if all(
            type(value) is int and _block_size_value_reachable(spec, index, value)
            for index, value in enumerate(block_sizes)
        ):
            result.append(config)
    return result


def _tcgen05_grouped_fact(env: CompileEnvironment) -> MatmulFact | None:
    spec = env.config_spec
    if (
        not spec.tcgen05.search_enabled
        or len(spec.matmul_facts) != 1
        or len(spec.block_sizes) != 3
    ):
        return None
    fact = _tcgen05_fact_with_static_provenance(spec, spec.matmul_facts[0])
    if fact.lhs_dtype is not fact.rhs_dtype or fact.lhs_dtype not in (
        torch.float16,
        torch.bfloat16,
    ):
        return None
    if (
        fact.m_block_id is None
        or fact.n_block_id is None
        or fact.k_block_id is None
        or fact.static_m is None
        or fact.static_n is None
        or fact.static_k is None
    ):
        return None
    try:
        block_indices = (
            spec.block_sizes.block_id_to_index(fact.m_block_id),
            spec.block_sizes.block_id_to_index(fact.n_block_id),
            spec.block_sizes.block_id_to_index(fact.k_block_id),
        )
    except KeyError:
        return None
    if block_indices != (0, 1, 2):
        return None
    if fact.static_m % 128 != 0 or fact.static_n % 64 != 0:
        return None
    return fact


def _tcgen05_fact_with_static_provenance(
    spec: ConfigSpec,
    fact: MatmulFact,
) -> MatmulFact:
    static_extents = spec.tcgen05.matmul_compile_time_static_extents
    if static_extents is None:
        return fact
    return fact._replace(
        static_m=static_extents[0],
        static_n=static_extents[1],
        static_k=static_extents[2],
    )


def _tcgen05_grouped_worklist_structural_fact(
    env: CompileEnvironment,
) -> MatmulFact | None:
    """Return structural grouped facts before dynamic shape hints are frozen."""
    spec = env.config_spec
    if len(spec.matmul_facts) not in (1, 2) or len(spec.block_sizes) != 3:
        return None
    if len(spec.matmul_facts) == 2:
        f0 = _tcgen05_fact_with_static_provenance(spec, spec.matmul_facts[0])
        f1 = _tcgen05_fact_with_static_provenance(spec, spec.matmul_facts[1])
        if (
            f0.lhs_ndim != f1.lhs_ndim
            or f0.rhs_ndim != f1.rhs_ndim
            or f0.m_block_id != f1.m_block_id
            or f0.n_block_id != f1.n_block_id
            or f0.k_block_id != f1.k_block_id
            or f0.static_m != f1.static_m
            or f0.static_n != f1.static_n
            or f0.static_k != f1.static_k
            or f0.lhs_dtype != f1.lhs_dtype
            or f0.rhs_dtype != f1.rhs_dtype
        ):
            return None
        fact = f0
    else:
        fact = _tcgen05_fact_with_static_provenance(spec, spec.matmul_facts[0])
    if (
        fact.lhs_dtype not in (torch.float16, torch.bfloat16)
        or fact.rhs_dtype != fact.lhs_dtype
    ):
        return None
    if (
        fact.m_block_id is None
        or (fact.k_block_id is None and fact.static_k != 0)
        or (fact.n_block_id is None and fact.static_n != 0)
    ):
        return None
    if fact.k_block_id is None:
        # A statically empty reduction erases the K block association from the
        # matmul fact, but the registered third block axis remains its source.
        # Recover it so the full grouped-worklist proof below can decide whether
        # this kernel needs input-metadata specialization.
        fact = fact._replace(k_block_id=spec.block_sizes[2].block_id)
    try:
        assert fact.m_block_id is not None
        assert fact.k_block_id is not None
        m_index = spec.block_sizes.block_id_to_index(fact.m_block_id)
        k_index = spec.block_sizes.block_id_to_index(fact.k_block_id)
        n_index = (
            None
            if fact.n_block_id is None
            else spec.block_sizes.block_id_to_index(fact.n_block_id)
        )
    except KeyError:
        return None
    return fact if (m_index, n_index, k_index) in ((0, 1, 2), (0, None, 2)) else None


def _tcgen05_grouped_worklist_fact(
    env: CompileEnvironment,
) -> MatmulFact | None:
    if not env.config_spec.tcgen05.search_enabled:
        return None
    return _tcgen05_grouped_worklist_structural_fact(env)


def _tcgen05_grouped_dynamic_bk64_fact(env: CompileEnvironment) -> MatmulFact | None:
    fact = _tcgen05_grouped_fact(env)
    if fact is None or cast("int", fact.static_k) % 64 != 0:
        return None
    spec = env.config_spec
    if not (
        _block_size_value_reachable(spec, 0, 128)
        and _block_size_value_reachable(spec, 1, 64)
        and _block_size_value_reachable(spec, 2, 64)
    ):
        return None
    if not smem.grouped_dynamic_stages_fit_for_target(
        spec.tcgen05,
        dtype_bytes=fact.lhs_dtype.itemsize,
        output_dtype_bytes=fact.lhs_dtype.itemsize,
        device=env.device,
        bm=128,
        bn=64,
        bk=64,
        cluster_m=1,
        ab_stages=TCGEN05_GROUPED_DYNAMIC_AB4_STAGE,
        c_stages=2,
    ):
        return None
    return fact


def _tcgen05_grouped_seed_grid_is_valid(device_ir: DeviceIR, fact: MatmulFact) -> bool:
    return (
        len(device_ir.root_ids) == 1
        and len(device_ir.grid_block_ids) == 1
        and device_ir.grid_block_ids[0] == [fact.m_block_id, fact.n_block_id]
    )


def _tcgen05_grouped_static_common_k_block_k(static_k: int) -> int | None:
    return next(
        (bk for k, bk in TCGEN05_GROUPED_STATIC_COMMON_K_BLOCK_PAIRS if static_k == k),
        None,
    )


def _tcgen05_grouped_static_common_k_fact(env: CompileEnvironment) -> MatmulFact | None:
    fact = _tcgen05_grouped_fact(env)
    if fact is None:
        return None
    bk = _tcgen05_grouped_static_common_k_block_k(cast("int", fact.static_k))
    if bk is None:
        return None
    spec = env.config_spec
    if not (
        _block_size_value_reachable(spec, 0, 128)
        and _block_size_value_reachable(spec, 1, 64)
        and _block_size_value_reachable(spec, 2, bk)
    ):
        return None
    return fact


def _tcgen05_grouped_seed_config(bk: int) -> Config:
    config = Config(
        block_sizes=[128, 64, bk],
        l2_groupings=[1],
        loop_orders=[[0, 1]],
        num_stages=2,
        num_warps=8,
        pid_type=TCGEN05_TWO_CTA_SEED_PID_TYPE,
        tcgen05_cluster_m=1,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=2,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
        tcgen05_num_epi_warps=4,
    )
    config.config[TCGEN05_GROUPED_MODE_CONFIG_KEY] = TCGEN05_GROUPED_MODE_STATIC
    config.config[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY] = (
        Tcgen05PersistenceModel.STATIC_PERSISTENT.value
    )
    return config


# These B200 values shape generic reservation seeds only. Their SM reservations
# scale proportionally on other devices; exact measured policy overrides remain
# restricted to the product and SM count recorded in their workload envelope.
_TCGEN05_GROUPED_B200_REFERENCE_NUM_SMS = 148
_TCGEN05_GROUPED_B200_LOW_RESERVED_SMS = 32
_TCGEN05_GROUPED_B200_HIGH_RESERVED_SMS = 52
_TCGEN05_GROUPED_B200_PANEL_RESERVED_SMS = 20
# Grouped tcgen05 lowering is supported on both Blackwell compute capabilities;
# target-specific seed ranking remains separate from this architecture gate.
_TCGEN05_GROUPED_SUPPORTED_CAPABILITIES = TCGEN05_GROUPED_SUPPORTED_CAPABILITIES
# The bound-kernel key already carries device kind and capability. Registering
# every policy identity as a named promotion target adds the exact product name,
# so two products on the same architecture cannot reuse different ranked seeds.
_TCGEN05_GROUPED_TARGET_IDENTITIES = grouped_worklist_target_identities()
assert {
    capability for _kind, _name, capability in _TCGEN05_GROUPED_TARGET_IDENTITIES
} <= _TCGEN05_GROUPED_SUPPORTED_CAPABILITIES

# The AB ring and the consumer register ceiling of the N,M worklist's direct
# seed (the K64 ``direct`` entry of ``_tcgen05_grouped_worklist_seed_family``).
# The ``retire_idle`` seed of ``_tcgen05_grouped_device_tile_seeds`` takes
# both: a launch whose workers all have work runs as the direct seed does.
_TCGEN05_GROUPED_WORKLIST_DIRECT_AB_STAGES = 7
_TCGEN05_GROUPED_WORKLIST_DIRECT_CONSUMER_REGS = 240


def _tcgen05_grouped_worklist_config(
    source_m_tile: int,
    block_k: int,
    ab_stages: int,
    consumer_regs: int,
    *,
    runtime_direct: bool = True,
    l2_swizzle_size: int | None = None,
    reserved_sms: int | None = None,
    clc: bool = False,
) -> Config:
    if clc and not runtime_direct:
        raise ValueError("grouped worklist CLC requires runtime_direct=True")
    cluster_m = (
        1
        if source_m_tile in TCGEN05_GROUPED_WORKLIST_ONE_CTA_SOURCE_M_TILE_CHOICES
        else 2
    )
    values: dict[str, object] = {
        "block_sizes": tcgen05_grouped_worklist_block_sizes(block_k),
        "l2_groupings": [1],
        "loop_orders": [[0, 1, 2]],
        "num_stages": 7,
        "num_warps": 8,
        "pid_type": "persistent_interleaved",
        "tcgen05_cluster_m": cluster_m,
        "tcgen05_cluster_n": 1,
        "tcgen05_ab_stages": ab_stages,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
        "tcgen05_num_epi_warps": 4,
        TCGEN05_CONSUMER_REGS_CONFIG_KEY: consumer_regs,
        TCGEN05_GROUPED_MODE_CONFIG_KEY: TCGEN05_GROUPED_MODE_WORKLIST_NM,
        TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY: source_m_tile,
    }
    if runtime_direct:
        values[TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY] = True
    if l2_swizzle_size is not None:
        values[TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY] = l2_swizzle_size
    if reserved_sms is not None:
        values[TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY] = reserved_sms
    if clc:
        values.update(
            {
                TCGEN05_STRATEGY_CONFIG_KEY: (
                    Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
                ),
                TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY: 1,
                TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: (
                    Tcgen05PersistenceModel.CLC_PERSISTENT.value
                ),
            }
        )
    return Config.from_dict(values)


def _tcgen05_grouped_worklist_target_seed(
    *,
    groups: int,
    n: int,
    k: int,
    b_major: GroupedBMajor,
    source_m_tile: int,
    source_tiles: int,
    num_sm: int,
    target_policy: GroupedWorklistTargetPolicy,
    worklist_rows: tuple[tuple[int, int, int, int], ...] | None,
) -> Config | None:
    tuning = target_policy.tuning_for(
        groups=groups,
        n=n,
        k=k,
        b_major=b_major,
        source_m_tile=source_m_tile,
        source_tiles=source_tiles,
        num_sm=num_sm,
        worklist_rows=worklist_rows,
    )
    if tuning is None:
        return None
    return _tcgen05_grouped_worklist_config(
        source_m_tile,
        tuning.block_k,
        tuning.ab_stages,
        tuning.consumer_regs,
        runtime_direct=tuning.runtime_direct,
        l2_swizzle_size=tuning.l2_swizzle_size,
        reserved_sms=tuning.reserved_sms,
        clc=tuning.clc,
    )


def _tcgen05_grouped_scaled_reserved_sms(
    num_sm: int,
    b200_reserved_sms: int,
) -> int:
    value = round(num_sm * b200_reserved_sms / _TCGEN05_GROUPED_B200_REFERENCE_NUM_SMS)
    # The reviewed B200 occupancy splits were selected on a two-SM reservation
    # lattice.  Preserve that lattice after proportional scaling; an odd rounded
    # value moves up so the seed never reserves less than the scaled reference.
    value += value % 2
    return min(
        max(value, 0),
        max(num_sm - 2, 0),
        TCGEN05_GROUPED_STATIC_RESERVED_SMS_MAX,
    )


def _tcgen05_grouped_small_m_reserved_sms(
    *,
    groups: int,
    work_clusters: int,
    num_sm: int,
) -> tuple[int, int]:
    """Rank low/high reserved-SM seeds scaled from B200 occupancy splits."""
    low = _tcgen05_grouped_scaled_reserved_sms(
        num_sm,
        _TCGEN05_GROUPED_B200_LOW_RESERVED_SMS,
    )
    high = _tcgen05_grouped_scaled_reserved_sms(
        num_sm,
        _TCGEN05_GROUPED_B200_HIGH_RESERVED_SMS,
    )
    active_high = num_sm - high
    high_first = (
        groups <= 8
        and work_clusters > num_sm
        and active_high > 0
        and work_clusters % active_high == 0
    )
    return (high, low) if high_first else (low, high)


def _tcgen05_grouped_worklist_seed_family(
    *,
    groups: int,
    packed_m: int,
    n: int,
    k: int,
    b_major: GroupedBMajor,
    source_m_tile: int,
    num_sm: int,
    target_policy: GroupedWorklistTargetPolicy,
    worklist_rows: tuple[tuple[int, int, int, int], ...] | None = None,
) -> tuple[list[Config], Config | None]:
    """Build one ranked family and return its exact target seed, if any."""
    if any(
        type(value) is not int or value <= 0
        for value in (groups, packed_m, n, k, num_sm)
    ):
        raise ValueError("grouped seed dimensions and num_sm must be positive integers")
    if b_major not in ("k", "n"):
        raise ValueError(f"unsupported grouped B major {b_major!r}")
    if source_m_tile not in TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CHOICES:
        raise ValueError(f"unsupported grouped source M tile {source_m_tile!r}")
    if packed_m % source_m_tile != 0:
        raise ValueError("packed M extent must be divisible by source_m_tile")

    source_tiles = packed_m // source_m_tile
    logical_n_per_cluster = (
        128 if source_m_tile == TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE else 256
    )
    work_clusters = source_tiles * (
        (n + logical_n_per_cluster - 1) // logical_n_per_cluster
    )
    target_seed = _tcgen05_grouped_worklist_target_seed(
        groups=groups,
        n=n,
        k=k,
        b_major=b_major,
        source_m_tile=source_m_tile,
        source_tiles=source_tiles,
        num_sm=num_sm,
        target_policy=target_policy,
        worklist_rows=worklist_rows,
    )

    if source_m_tile == TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE:
        preferred_reservation, alternate_reservation = (
            _tcgen05_grouped_small_m_reserved_sms(
                groups=groups,
                work_clusters=work_clusters,
                num_sm=num_sm,
            )
        )
        high_reservation = _tcgen05_grouped_scaled_reserved_sms(
            num_sm,
            _TCGEN05_GROUPED_B200_HIGH_RESERVED_SMS,
        )
        panel_reservation = _tcgen05_grouped_scaled_reserved_sms(
            num_sm,
            _TCGEN05_GROUPED_B200_PANEL_RESERVED_SMS,
        )
        bk128 = {
            "preferred_reserved": _tcgen05_grouped_worklist_config(
                source_m_tile,
                128,
                5,
                256,
                reserved_sms=preferred_reservation,
            ),
            "alternate_reserved": _tcgen05_grouped_worklist_config(
                source_m_tile,
                128,
                5,
                256,
                reserved_sms=alternate_reservation,
            ),
            "unreserved": _tcgen05_grouped_worklist_config(source_m_tile, 128, 5, 256),
        }
        bk64 = {
            "high_reserved": _tcgen05_grouped_worklist_config(
                source_m_tile, 64, 7, 240, reserved_sms=high_reservation
            ),
            "direct": _tcgen05_grouped_worklist_config(
                source_m_tile,
                64,
                _TCGEN05_GROUPED_WORKLIST_DIRECT_AB_STAGES,
                _TCGEN05_GROUPED_WORKLIST_DIRECT_CONSUMER_REGS,
            ),
            "panel4": _tcgen05_grouped_worklist_config(
                source_m_tile,
                64,
                7,
                240,
                l2_swizzle_size=4,
                reserved_sms=panel_reservation,
            ),
            "panel8": _tcgen05_grouped_worklist_config(
                source_m_tile,
                64,
                7,
                240,
                l2_swizzle_size=8,
                reserved_sms=panel_reservation,
            ),
            "mailbox": _tcgen05_grouped_worklist_config(
                source_m_tile, 64, 7, 240, runtime_direct=False
            ),
        }
        if groups >= 16:
            if n > k:
                generic_primary = bk64["panel8"]
            elif n < k:
                generic_primary = bk64["panel4"]
            else:
                generic_primary = bk64["direct"]
        elif n >= 9 * k // 4:
            generic_primary = bk128["alternate_reserved"]
        elif n >= 2 * k:
            generic_primary = bk64["high_reserved"]
        elif k > n:
            generic_primary = bk64["direct"]
        else:
            generic_primary = bk128["preferred_reserved"]
        primary = generic_primary if target_seed is None else target_seed
        return (
            dedupe_configs([primary, generic_primary, *bk128.values(), *bk64.values()]),
            target_seed,
        )

    if source_m_tile == TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT:
        # Source-224 normally keeps the reviewed panel-8 direct config as its
        # deterministic primary; target policy may replace it only for an
        # exact measured workload.
        panel8_direct = _tcgen05_grouped_worklist_config(
            source_m_tile,
            64,
            7,
            256,
            l2_swizzle_size=8,
        )
        mailbox_by_ab_stages = {
            ab_stages: _tcgen05_grouped_worklist_config(
                source_m_tile, 64, ab_stages, 240, runtime_direct=False
            )
            for ab_stages in range(7, 3, -1)
        }
        bk128_direct = _tcgen05_grouped_worklist_config(source_m_tile, 128, 3, 240)
        primary = panel8_direct if target_seed is None else target_seed
        return (
            dedupe_configs(
                [
                    primary,
                    panel8_direct,
                    *mailbox_by_ab_stages.values(),
                    bk128_direct,
                ]
            ),
            target_seed,
        )

    bk128 = {
        "mailbox": _tcgen05_grouped_worklist_config(
            source_m_tile, 128, 3, 240, runtime_direct=False
        ),
        "direct": _tcgen05_grouped_worklist_config(source_m_tile, 128, 3, 240),
        "panel8": _tcgen05_grouped_worklist_config(
            source_m_tile, 128, 3, 240, l2_swizzle_size=8
        ),
    }
    bk64 = {
        "mailbox_regs224": _tcgen05_grouped_worklist_config(
            source_m_tile, 64, 6, 224, runtime_direct=False
        ),
        "mailbox_regs240": _tcgen05_grouped_worklist_config(
            source_m_tile, 64, 6, 240, runtime_direct=False
        ),
        "direct_regs240": _tcgen05_grouped_worklist_config(source_m_tile, 64, 6, 240),
        "panel16_regs224": _tcgen05_grouped_worklist_config(
            source_m_tile, 64, 6, 224, l2_swizzle_size=16
        ),
        "panel8_stage5_regs224": _tcgen05_grouped_worklist_config(
            source_m_tile, 64, 5, 224, l2_swizzle_size=8
        ),
    }
    # Runtime CLC uses fixed full-allocation TensorMaps.  In N,M orientation,
    # logical N is the physical MMA-M dimension, so the immutable descriptor
    # path requires a whole 256-row physical tile.  Keep tail-N shapes on the
    # dynamic-TensorMap runtime-direct or mailbox families.
    clc_by_consumer_regs = (
        {
            consumer_regs: _tcgen05_grouped_worklist_config(
                source_m_tile,
                64,
                6,
                consumer_regs,
                l2_swizzle_size=8,
                clc=True,
            )
            for consumer_regs in (240, 256)
        }
        if (
            n % logical_n_per_cluster == 0
            and work_clusters <= TCGEN05_GROUPED_RUNTIME_DIRECT_CLC_MAX_CLUSTERS
        )
        else {}
    )
    clc_configs = list(clc_by_consumer_regs.values())
    # Ranking-only splits fitted from the reviewed B200 source-256 cases:
    # 16 groups marks high fan-out, N/K=2 and 9/4 are aspect buckets, and
    # 8/24 tiles per group separate short, medium, and long expert waves.
    tiles_per_group = source_tiles // groups
    clc_ready = bool(clc_configs) and work_clusters >= num_sm
    if groups >= 16:
        if k > n or n >= 9 * k // 4:
            generic_primary = bk128["mailbox"]
        elif n >= 2 * k:
            generic_primary = bk64["direct_regs240"]
        else:
            generic_primary = bk64["mailbox_regs224"]
    elif tiles_per_group >= 8:
        if k > n and clc_ready:
            preferred_clc_consumer_regs = 256 if groups <= 4 else 240
            generic_primary = clc_by_consumer_regs[preferred_clc_consumer_regs]
        elif n >= 9 * k // 4:
            generic_primary = (
                bk64["panel16_regs224"] if b_major == "n" else bk128["panel8"]
            )
        elif n >= 2 * k:
            generic_primary = (
                clc_by_consumer_regs[240]
                if b_major == "n" and clc_ready
                else bk64["direct_regs240"]
            )
        elif n == k:
            generic_primary = (
                bk128["direct"]
                if tiles_per_group >= 24
                else bk64["panel8_stage5_regs224"]
            )
        else:
            generic_primary = bk64["mailbox_regs240"]
    elif b_major == "n" and n >= 2 * k:
        generic_primary = bk64["direct_regs240"]
    else:
        generic_primary = bk64["mailbox_regs240"]
    primary = generic_primary if target_seed is None else target_seed
    return (
        dedupe_configs(
            [primary, generic_primary, *clc_configs, *bk64.values(), *bk128.values()]
        ),
        target_seed,
    )


def _tcgen05_grouped_worklist_source_analysis(
    env: CompileEnvironment,
    analysis: Tcgen05GroupedWorklistAnalysis,
) -> tuple[
    tuple[int, ...],
    tuple[tuple[int, int, int, int], ...] | None,
]:
    """Return legal source-M families and any exact reviewed row signature."""
    if analysis.input_kind == "device_split_sizes":
        # Compact A has no physical source-tile constraint. Source-32 uses the
        # one-CTA mailbox path with the same device-derived interval metadata.
        return (
            (
                TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT,
                TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE,
                TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE,
            ),
            None,
        )

    facts = analysis.seed_facts
    from ...grouped_worklist import has_tcgen05_grouped_worklist_runtime_specialization
    from ...grouped_worklist import tcgen05_grouped_worklist_rows

    reviewed_rows = _tcgen05_grouped_worklist_reviewed_rows(env)
    if not has_tcgen05_grouped_worklist_runtime_specialization(
        env, analysis.metadata_tensor
    ):
        return (), None
    worklist = env.runtime_value_for_tensor(analysis.metadata_tensor)
    if not isinstance(worklist, torch.Tensor):
        return (), None
    from ...grouped_worklist import tcgen05_grouped_worklist_compatible_source_m_tiles
    from ...grouped_worklist import (
        tcgen05_grouped_worklist_source_m_tiles_by_preference,
    )

    rows = tcgen05_grouped_worklist_rows(worklist)
    if rows is None:
        return (), None
    compatible = tcgen05_grouped_worklist_compatible_source_m_tiles(
        rows,
        group_count=facts.groups_hint,
        packed_m=facts.packed_m_hint,
    )
    return (
        tcgen05_grouped_worklist_source_m_tiles_by_preference(compatible),
        rows if rows in reviewed_rows else None,
    )


_TCGEN05_GROUPED_WORKLIST_AUTOMATIC_SEED_LIMIT = 8
# Seed ranking leaves room for CuTe pipeline bookkeeping beyond the explicit
# shared arena. Final codegen/resource validation still decides admissibility.
_TCGEN05_GROUPED_OUTPUT_RING_SMEM_HEADROOM = TCGEN05_GROUPED_NM_SEED_SMEM_HEADROOM


def _grouped_worklist_families_within_footprint(
    spec: ConfigSpec,
    families: Sequence[Sequence[Config]],
    preferred: Config | None,
) -> tuple[list[list[Config]], Config | None]:
    """``families`` without the candidates whose N,M ring takes more than
    its per-CTA footprint (``grouped_worklist_nm_ring_exceeds_footprint``),
    and the preferred seed of their ranking.

    A family is ranked for the operands; the footprint also counts the
    bind's destination and its device group tables, so an FP32 output of
    16-bit operands holds one stage less than the family's deepest candidate
    asks for, at every row count. Such a candidate was a seed that
    normalization refused, and it is not listed: the family's next
    candidates take its place in the ranking.

    The seed that leads the ranking (``preferred``, or the first candidate
    of the first family) is the one a bind's default is promoted from, and
    normalization repairs a default: where that seed is refused, the default
    was the same config at the ring normalization gives it
    (``grouped_worklist_nm_repaired_ring``). The seed is listed that way, in
    its place, so the default does not move. Where even that ring is past
    the footprint (normalization gives three stages to a config it admits
    no ring of, without judging them, and the code generator refused the
    default), the leading seed has no ring to be listed at and is dropped
    like any other: a bind none of whose candidates fits is left without a
    worklist seed and with the default it has without one."""
    state = spec._cute_tcgen05_config

    def refused(config: Config) -> bool:
        return smem.grouped_worklist_nm_ring_exceeds_footprint(state, config.config)

    lead = (
        preferred
        if preferred is not None
        else next((family[0] for family in families if family), None)
    )
    # What the leading seed is listed as: itself, itself at its repaired
    # ring, or nothing.
    listed_lead = lead
    if lead is not None and refused(lead):
        listed_lead = Config.from_dict(
            {
                **lead.config,
                "tcgen05_ab_stages": smem.grouped_worklist_nm_repaired_ring(
                    state, lead.config, cast("int", lead.config["tcgen05_ab_stages"])
                ),
            }
        )
        if refused(listed_lead):
            listed_lead = None
    kept = [
        dedupe_configs(
            [
                listed
                for config in family
                for listed in (
                    listed_lead
                    if config == lead
                    else (None if refused(config) else config),
                )
                if listed is not None
            ]
        )
        for family in families
    ]
    return kept, (listed_lead if preferred is not None else None)


def _bounded_grouped_worklist_seed_families(
    families: Sequence[Sequence[Config]],
    *,
    preferred_config: Config | None = None,
) -> list[Config]:
    """Keep every legal family represented without expanding tuning startup."""
    nonempty = [family for family in families if family]
    if preferred_config is not None and not any(
        preferred_config in family for family in nonempty
    ):
        raise ValueError("preferred_config must belong to a nonempty seed family")
    if not nonempty:
        return []
    ranked = [] if preferred_config is None else [preferred_config]
    ranked.extend(
        family[index]
        for index in range(max(map(len, nonempty)))
        for family in nonempty
        if index < len(family)
    )
    return dedupe_configs(ranked)[:_TCGEN05_GROUPED_WORKLIST_AUTOMATIC_SEED_LIMIT]


def _tcgen05_grouped_output_ring_seeds(
    seeds: Sequence[Config],
    *,
    group_count: int,
    dtype_bytes: int,
    capacity_bytes: int,
    output_dtype_bytes: int | None = None,
    output_staging: str = TCGEN05_GROUPED_OUTPUT_RING,
) -> list[Config]:
    """Cover the alternate output ring for device-metadata mailbox schedules.

    Grouped mode and its source-M tile are seed-only search coordinates. Their
    existing seeds all use C2, so random configurations cannot sample a complete
    C4 schedule. Add one C4/default-register witness per existing two-CTA
    source-M/BK geometry, retaining the original seed prefix at the caller.

    A witness is priced beside its ring and beside what the bind's own store
    keeps in shared memory (``output_staging``), whichever takes more: a
    worklist whose lanes store its values keeps no ring, and its witness
    runs on the operand ring that fits beside what it does keep.
    """
    budget = capacity_bytes - _TCGEN05_GROUPED_OUTPUT_RING_SMEM_HEADROOM
    if group_count <= 0 or dtype_bytes != 2 or budget <= 0:
        return []
    seen: set[tuple[int, int]] = set()
    result: list[Config] = []
    for seed in seeds:
        block_k = cast("list[int]", seed.config["block_sizes"])[2]
        profile = resolve_tcgen05_grouped_worklist_mma_profile(
            seed.config, block_k=block_k
        )
        if profile is None or profile.cluster_m != 2:
            continue
        key = (profile.source_m_tile, block_k)
        if key in seen:
            continue
        seen.add(key)
        # The existing grouped C4 envelope admits at most three AB stages.
        # Select the deepest inherited stage count that fits the physical
        # worklist tile, which differs from the logical [256, 128] config tile.
        ab_stages = min(cast("int", seed.config["tcgen05_ab_stages"]), 3)
        while ab_stages > 0:
            required = max(
                tcgen05_grouped_worklist_smem_bytes(
                    group_count=group_count,
                    device_split_sizes=True,
                    sched_stage_count=cast(
                        "int", seed.config.get(TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY, 1)
                    ),
                    bm=profile.mma_m,
                    bn=profile.mma_n,
                    bk=block_k,
                    dtype_bytes=dtype_bytes,
                    output_dtype_bytes=output_dtype_bytes,
                    ab_stages=ab_stages,
                    acc_stages=cast("int", seed.config["tcgen05_acc_stages"]),
                    c_stages=4,
                    cluster_m=profile.cluster_m,
                    output_staging=staging,
                )
                for staging in {TCGEN05_GROUPED_OUTPUT_RING, output_staging}
            )
            if required <= budget:
                values = dict(seed.config)
                values["tcgen05_ab_stages"] = ab_stages
                values["tcgen05_c_stages"] = 4
                values[TCGEN05_CONSUMER_REGS_CONFIG_KEY] = TCGEN05_CONSUMER_REGS_DEFAULT
                values.pop(TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY, None)
                result.append(Config.from_dict(values))
                break
            ab_stages -= 1
    return dedupe_configs(result)


def _tcgen05_grouped_deep_ring_seeds(
    seeds: Sequence[Config],
    *,
    group_count: int,
    k: int,
    dtype_bytes: int,
    output_dtype_bytes: int,
    capacity_bytes: int,
    output_staging: str = TCGEN05_GROUPED_OUTPUT_RING,
) -> list[Config]:
    """One deepest-ring witness per N,M device profile among ``seeds``.

    The N,M profiles are seeded at up to seven AB stages, the depth the
    worklist admitted before its exact footprint bounded the ring. A
    weight-streaming contraction gains from every further stage, so each
    physical profile (CTA group, row tile, MMA M, operand K tile and the
    weights' descriptor kind) gets one more seed: its deepest existing one,
    at the deepest ring that fits the device and that the reduction can
    fill. A profile already seeded at that depth adds nothing. The ring is
    priced beside an output ring and beside what the bind's own store keeps
    in shared memory (``output_staging``), whichever takes more.
    """
    budget = capacity_bytes - _TCGEN05_GROUPED_OUTPUT_RING_SMEM_HEADROOM
    if min(group_count, k, dtype_bytes, output_dtype_bytes) <= 0 or budget <= 0:
        return []
    deepest: dict[tuple[int, int, int, int, bool], Config] = {}
    for seed in seeds:
        values = seed.config
        block_sizes = values.get("block_sizes")
        ab_stages = values.get("tcgen05_ab_stages")
        if (
            values.get("tcgen05_grouped_worklist_orientation", "nm") != "nm"
            or not isinstance(block_sizes, list)
            or len(block_sizes) != 3
            or type(ab_stages) is not int
            or values.get("tcgen05_c_stages", 2) != 2
            or values.get("tcgen05_acc_stages", 2) != 2
            # Two resident CTAs per SM share the capacity one ring is sized to.
            or values.get("num_sm_multiplier", 1) != 1
        ):
            continue
        block_k = physical_grouped_ab_k(values, block_sizes[2])
        profile = resolve_tcgen05_grouped_worklist_mma_profile(values, block_k=block_k)
        if profile is None:
            continue
        key = (
            profile.cluster_m,
            profile.source_m_tile,
            profile.mma_m,
            block_k,
            values.get(TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY) is True,
        )
        held = deepest.get(key)
        if held is None or ab_stages > cast("int", held.config["tcgen05_ab_stages"]):
            deepest[key] = seed
    result: list[Config] = []
    for (cluster_m, source_m_tile, mma_m, block_k, _), seed in deepest.items():
        ab_stages = min(TCGEN05_GROUPED_WORKLIST_MAX_AB_STAGES, k // block_k)
        while ab_stages > cast("int", seed.config["tcgen05_ab_stages"]) and (
            max(
                tcgen05_grouped_worklist_smem_bytes(
                    group_count=group_count,
                    device_split_sizes=True,
                    sched_stage_count=cast(
                        "int", seed.config.get(TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY, 1)
                    ),
                    bm=mma_m,
                    bn=source_m_tile,
                    bk=block_k,
                    dtype_bytes=dtype_bytes,
                    output_dtype_bytes=output_dtype_bytes,
                    ab_stages=ab_stages,
                    acc_stages=2,
                    c_stages=2,
                    cluster_m=cluster_m,
                    output_staging=staging,
                )
                for staging in {TCGEN05_GROUPED_OUTPUT_RING, output_staging}
            )
            > budget
        ):
            ab_stages -= 1
        # The worklist ring starts at four stages; shallower depths are the
        # plain pipeline's, which the profile's own seeds cover.
        if ab_stages < 4 or ab_stages <= cast("int", seed.config["tcgen05_ab_stages"]):
            continue
        deep = deepcopy(seed)
        deep.config["tcgen05_ab_stages"] = ab_stages
        result.append(deep)
    return dedupe_configs(result)


def _tcgen05_grouped_device_tile_seeds(
    spec: ConfigSpec,
    *,
    groups: int,
    n: int,
    k: int,
    b_major: GroupedBMajor,
    dtype_bytes: int,
    output_dtype_bytes: int,
    capacity_bytes: int,
    source_m_tile: int,
    physical_k: int | None = None,
    output_staging: str = TCGEN05_GROUPED_OUTPUT_RING,
) -> list[Config]:
    """Seed complete device pipelines using their physical allocation sizes.

    Physical rows and the CTA group determine each ring's actual footprint.
    Cover both a deep ring and an independent ONE ring that can occupy two
    CTAs per SM; kernel names and routing-vector contents are irrelevant.

    A ring is priced beside an output ring and beside what the bind's own
    store keeps in shared memory (``output_staging``), whichever takes more
    (``tcgen05_grouped_nm_seed_smem_bytes``): no seed is deeper than the
    footprint its render is held to.
    """
    if (
        min(groups, n, k, dtype_bytes, output_dtype_bytes) <= 0
        or n % 32
        or capacity_bytes <= _TCGEN05_GROUPED_OUTPUT_RING_SMEM_HEADROOM
    ):
        return []
    result: list[Config] = []
    budget = capacity_bytes - _TCGEN05_GROUPED_OUTPUT_RING_SMEM_HEADROOM
    logical_choices = (
        (64,) if physical_k is not None else TCGEN05_GROUPED_WORKLIST_BLOCK_K_CHOICES
    )
    for block_k in logical_choices:
        effective_k = physical_k if physical_k is not None else block_k
        if k % effective_k or not _block_size_value_reachable(spec, 2, block_k):
            continue
        for cluster_m in (1, 2):
            config = _tcgen05_grouped_worklist_config(
                source_m_tile,
                block_k,
                1,
                TCGEN05_CONSUMER_REGS_DEFAULT,
                runtime_direct=False,
            )
            config.config["tcgen05_cluster_m"] = cluster_m
            if physical_k is not None:
                config.config[TCGEN05_GROUPED_AB_TILE_K_CONFIG_KEY] = physical_k
            if cluster_m == 1:
                config.config.pop(TCGEN05_CONSUMER_REGS_CONFIG_KEY)
                config.config[TCGEN05_WARP_REGISTER_REALLOCATION_CONFIG_KEY] = False
            profile = resolve_tcgen05_grouped_worklist_mma_profile(
                config.config, block_k=effective_k
            )
            if profile is None:
                continue

            # The price that a proof ahead of the seeds asks of the row
            # clusters it needs (``tcgen05_grouped_nm_tile_unseeded``: a
            # program's admission), so that the two cannot part.
            footprint = partial(
                tcgen05_grouped_nm_seed_smem_bytes,
                groups=groups,
                source_m_tile=source_m_tile,
                block_k=effective_k,
                cluster_m=cluster_m,
                dtype_bytes=dtype_bytes,
                output_dtype_bytes=output_dtype_bytes,
                output_staging=output_staging,
            )

            max_stages = min(7, k // effective_k)
            while max_stages > 0 and footprint(ab_stages=max_stages) > budget:
                max_stages -= 1
            if max_stages == 0:
                continue
            config.config["tcgen05_ab_stages"] = max_stages
            result.append(config)
            if (
                spec._cute_tcgen05_config.grouped_retire_idle_supported
                and cluster_m == 2
                and block_k == 64
                and physical_k is None
                and source_m_tile == TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT
            ):
                idle = deepcopy(config)
                idle.config[TCGEN05_GROUPED_BALANCED_WORKERS_CONFIG_KEY] = "retire_idle"
                result.append(idle)
                # ... and on the ring and the register ceiling of the
                # worklist's direct seed, where the budget of this family's
                # physical sizes stops a stage short of it: a launch whose
                # workers all have work contracts as that seed does, and the
                # ring is what it gives up (two contractions of 24,576 rows
                # and their movers in a complete step on GB300: 4,307 us on
                # seven stages, 4,347 on six).
                direct_stages = min(
                    _TCGEN05_GROUPED_WORKLIST_DIRECT_AB_STAGES, k // effective_k
                )
                if (
                    direct_stages > max_stages
                    # (the stage takes the budget's headroom, not more than
                    # the device has: past it the config is refused)
                    and footprint(ab_stages=direct_stages) <= capacity_bytes
                ):
                    direct = deepcopy(idle)
                    direct.config["tcgen05_ab_stages"] = direct_stages
                    direct.config[TCGEN05_CONSUMER_REGS_CONFIG_KEY] = (
                        _TCGEN05_GROUPED_WORKLIST_DIRECT_CONSUMER_REGS
                    )
                    result.append(direct)
            immutable_supported = (
                b_major == "k"
                and n % profile.mma_m == 0
                and groups * n * k <= (1 << 31) - 1
            )
            if immutable_supported:
                immutable = deepcopy(config)
                immutable.config[TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY] = True
                result.append(immutable)
            if cluster_m != 1:
                continue
            resident_stages = min(2, max_stages)
            while (
                resident_stages > 0
                and 2 * footprint(ab_stages=resident_stages) > budget
            ):
                resident_stages -= 1
            if resident_stages:
                resident = deepcopy(config)
                resident.config["tcgen05_ab_stages"] = resident_stages
                resident.config["num_sm_multiplier"] = 2
                result.append(resident)
                if immutable_supported:
                    resident_immutable = deepcopy(resident)
                    resident_immutable.config[
                        TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY
                    ] = True
                    result.append(resident_immutable)
    carrier_bm = spec._cute_tcgen05_config.grouped_carrier_bm
    carrier_bn = spec._cute_tcgen05_config.grouped_carrier_bn
    if not (
        _block_size_value_reachable(spec, 0, carrier_bm)
        and _block_size_value_reachable(spec, 1, carrier_bn)
    ):
        return []
    return _filter_reachable_block_size_configs(
        spec,
        dedupe_configs(
            _with_grouped_worklist_carrier_bm(result, carrier_bm, carrier_bn)
        ),
    )


def _tcgen05_grouped_mn_device_tile_seeds(
    spec: ConfigSpec,
    *,
    groups: int,
    n: int,
    k: int,
    b_major: str,
    dtype_bytes: int,
    output_dtype_bytes: int,
    capacity_bytes: int,
    output_staging: str = TCGEN05_GROUPED_OUTPUT_RING,
    rows: int | None = 0,
    established: bool = False,
) -> list[Config]:
    """Seed resource-checked physical M,N tiles on typed device worklists.

    These are additive proposals. Row geometry, output buffering, and optional
    worker balancing remain choices measured by the autotuner. The plain seed
    of each tile comes first, then every tile's variants.

    ``rows`` is the binding's row count, a ranking hint (0: unknown). Where
    the groups average a 256-row tile or more, the plain seeds lead with the
    256-row tiles, the tile whose ring holds the most operand columns first;
    otherwise they come in tile order. A worklist that places its rows
    (``output_staging``: a staged subtile) ranks the tiles of one height by
    the run of a row a lane stores at a time, then by ring depth, and leads
    the 256-row tiles at the ring its staged subtile admits. None, for a
    kernel without static shapes, leaves the seeds in the order they had:
    no plain seed leads.

    Every tile takes the deepest operand ring that fits beside an output ring.
    A worklist whose lanes store its values keeps less than that ring in
    shared memory (``output_staging``: one staged subtile for placed rows,
    nothing for a program), and where that admits a deeper operand ring the
    tile gets a second seed with it: both depths are measured.  One staging
    can take more than the ring: a program that stores into rows of a flat
    buffer keeps the source's first row of every group, eight bytes a group,
    which is more than a tile's ring of two stages and its TensorMap from
    1,041 groups on with a 16-bit output (the 128x224 tile; most tiles from
    2,065) and from 2,065 with a 32-bit one (most tiles from 4,113).  A
    tile's seeds then stop at the ring that fits beside that table, so that
    no seed is deeper than the footprint its config is held to
    (``_grouped_worklist_nm_ab_config_mismatch``), and a tile without two
    operand stages beside the table has no seed
    (``tcgen05_grouped_mn_tile_unseeded``, which a proof ahead of the seeds
    asks of the tiles it needs).

    Full-allocation A needs the pure worklist proof on a fresh output, or on
    a caller's output behind the launch alias guard. A worklist with neither
    runs the same physical tiles on the worklist's mutable descriptors, so
    its seeds leave the option out instead of leaving M,N out: the
    orientation, its widths and its deep rings stay in the search. A
    worklist whose lanes store its values themselves (placed rows, a
    program) has no output descriptor: under its proof the seeds keep
    full-allocation A.

    Weights that are the transposed view of stored ones (``b_major == "n"``,
    the worklist's MN-major B: an input gradient) take the same tiles on the
    mutable descriptors, at a bind that is offered the M,N worklist on them
    (``grouped_device_mn_major_b_offered``: static shapes, compact operands,
    every tensor proven within the reach of the row indices, a destination
    whose base is proved and whose last row is known to fit the index type,
    and no statement of the kernel's own beside the worklist) and none
    elsewhere: plain M,N seeds here keep the per-group descriptors, while
    explicit immutable M,N configs and grouped epilogue / gathered-A seeds
    compile immutable MN-major weights via rank-3 B when proved.
    A stage of those weights is a column tile to a row of shared memory, so
    only the column tiles that are whole 128-byte swizzle units are seeded
    (a condition of ``tcgen05_grouped_mn_tile_unseeded``, which the proofs
    ahead of the seeds ask too):
    a 224-column tile of 2-byte elements reads at a fraction of the
    bandwidth (the input gradient of 24,576 rows by 6,144 columns on a
    GB300: 632 us for 539 under 256 columns).

    Their tiles are independent, so a config may name a panel of column
    tiles for them (``grouped_named_mn_panel_supported``); the panel policies
    are searched on K-major weights only. Every tile of transposed weights
    therefore also gets one seed in panels of eight column tiles: in its own
    order the worklist walks a group's row tiles fast, and each wave reads
    all of the group's rows again, which the wide rows of an input gradient
    do not leave in the L2 (the same contraction: 547 us in the worklist's
    order, 513 to 516 in panels of 8 to 32).

    ``established`` asks for the list as a bind had it before the plain seeds
    led and before an edge shape lost the variants of its two N peers: the
    same seeds in the same order, for a bind that keeps the worklist plan it
    had (one that is not proven,
    ``Tcgen05GroupedWorklistAnalysis.index_reach_proven``).

    A tile carries the bounded D shift, and is sized for its fixed
    descriptors, only where a search proposes the shift on a fresh output
    (``grouped_d_shift_search_enabled``: the fresh-output proof and
    ``grouped_d_shift.d_shift_searched``); the guard admits no shift into a
    caller's output. Otherwise it is the same tile sized with its three
    mutable descriptors, and it stores through its group's own descriptor,
    based on the group's first row inside the output.
    """
    shifted = spec._cute_tcgen05_config.grouped_d_shift_search_enabled
    transposed = b_major == "n"
    immutable = not transposed and (
        spec._cute_tcgen05_config.grouped_d_shift_supported
        or spec._cute_tcgen05_config.grouped_guarded_d_shift_supported
    )
    # A worklist whose lanes store its values (placed rows, a program) has no
    # output descriptor: under its proof it keeps the immutable inputs alone.
    inputs_immutable = (
        not transposed
        and spec._cute_tcgen05_config.grouped_mn_full_allocation_supported
    )
    named_panels = (
        transposed and spec._cute_tcgen05_config.grouped_named_mn_panel_supported
    )
    # A placed worklist stores a group's rows in runs of one destination
    # (the rows that stay, then the rows that leave), and a launch works on a
    # window of neighbouring tiles. Where a group is many row tiles tall its
    # own order (a group's row tiles fast) reads all of the group's rows
    # again in every wave, and a panel runs the rows of one destination
    # after those of the other: the stores of a destination behind a link
    # then fill whole rounds, with nothing cheaper under them. Each 256-row
    # tile of such a worklist gets one seed in panels of eight column tiles
    # whose rows come from the two halves of a group in turn
    # (``GROUPED_MIXED_ROWS_KEY``), at the ring of the tile's leader.
    # Measured inside a two-rank training step of 24,576 rows whose second
    # destination is the peer's memory (GB300, microseconds of the kernel).
    # Stored weights, 256x224, 14 column tiles: with four groups of 6,144
    # rows 257 to 260 in the worklist's order, 285 to 291 in panels of eight
    # and 256 to 266 with the mixed rows; with all rows in two of the groups
    # 284 to 288, 291 to 301 and 256 to 263. Transposed weights, 256x256 in
    # panels of eight: 509 to 511 and, with the mixed rows, 503 to 505; two
    # groups, 515 to 519 and 495 to 505. One device alone does not see the
    # difference (the rows it waits for are stored at the other one), so a
    # search of one device keeps the order only where the kernel states it.
    mixed_panels = (
        output_staging == TCGEN05_GROUPED_OUTPUT_STAGED_SUBTILE
        and spec._cute_tcgen05_config.grouped_named_mn_panel_supported
        and rows is not None
        and rows >= TCGEN05_GROUPED_MIXED_ROWS_SEED_ROW_TILES * 256 * groups
    )
    # (the M,N worklist on weights stored along N: where the bind is offered it)
    mn_major_b_offered = spec._cute_tcgen05_config.grouped_device_mn_major_b_offered
    carrier_bm = spec._cute_tcgen05_config.grouped_carrier_bm
    carrier_bn = spec._cute_tcgen05_config.grouped_carrier_bn
    if (
        not spec._cute_tcgen05_config.grouped_device_worklist_supported
        or not (
            spec._cute_tcgen05_config.matmul_operands_tma_provable
            or (
                (
                    spec._cute_tcgen05_config.grouped_a_gather_required
                    or spec._cute_tcgen05_config.grouped_a_prologue_required
                )
                and spec._cute_tcgen05_config.grouped_device_worklist_tma_provable
            )
        )
        or tcgen05_grouped_mn_bind_unseeded(
            groups=groups,
            n=n,
            k=k,
            b_major=b_major,
            dtype_bytes=dtype_bytes,
            output_dtype_bytes=output_dtype_bytes,
            capacity_bytes=capacity_bytes,
            mn_major_b_offered=mn_major_b_offered,
        )
        is not None
        or not all(
            _block_size_value_reachable(spec, index, size)
            for index, size in enumerate((carrier_bm, carrier_bn, 64))
        )
    ):
        return []

    def panel_admitted(row_tile: int, column_tile: int, cluster_n: int) -> bool:
        """Whether the lowering takes a panel of this tile: the index domain
        of its raster at the binding's rows. The pure worklist's proof bounds
        its output, and with it the domain; a worklist that places its rows
        has destinations of their own row count, which bound nothing here.
        Unknown rows (0, or None for a kernel without static shapes) exclude
        no seed: such a bind keeps the panel seeds it had, and so does one
        that keeps the list it had (``established``)."""
        if established or rows is None or rows <= 0:
            return True
        return grouped_device_panel_index_domain(
            groups, rows, n, row_tile, column_tile, cluster_n
        )

    def deepest_ring(
        row_tile: int, column_tile: int, c_stages: int, staging: str
    ) -> int:
        """The deepest operand ring of a tile that fits beside ``staging``."""
        stages = TCGEN05_GROUPED_WORKLIST_MAX_AB_STAGES
        while stages >= 2 and (
            tcgen05_grouped_mn_seed_smem_bytes(
                groups=groups,
                row_tile=row_tile,
                column_tile=column_tile,
                dtype_bytes=dtype_bytes,
                output_dtype_bytes=output_dtype_bytes,
                ab_stages=stages,
                c_stages=c_stages,
                immutable=shifted,
                output_staging=staging,
            )
            > capacity_bytes
        ):
            stages -= 1
        return stages

    seeds: list[Config] = []
    # The first seed of every tile, in tile order.
    leaders: list[Config] = []
    # Per tile: the bytes of a row one lane stores at a time (the width of an
    # epilogue subtile), and the tile's first seed at the deeper ring the
    # kernel's own staging admits, where it admits one.
    row_runs: dict[tuple[int, int], int] = {}
    deep_leaders: dict[tuple[int, int], Config] = {}
    for row_tile in (128, 256):
        for column_tile in (128, 192, 224, 256):
            # A tile has seeds where two operand stages of it fit beside an
            # output ring and beside the bind's own staging.  The proofs
            # ahead of the seeds ask this function of the tiles they need (a
            # program's admission, placed rows), so the seeds ask it too:
            # the depths below give the same answer at two C stages, and the
            # two cannot part.
            if (
                tcgen05_grouped_mn_tile_unseeded(
                    groups=groups,
                    n=n,
                    k=k,
                    b_major=b_major,
                    dtype_bytes=dtype_bytes,
                    output_dtype_bytes=output_dtype_bytes,
                    capacity_bytes=capacity_bytes,
                    row_tile=row_tile,
                    column_tile=column_tile,
                    immutable=shifted,
                    output_staging=output_staging,
                    mn_major_b_offered=mn_major_b_offered,
                )
                is not None
            ):
                continue
            led = False
            epi_m, epi_n = tcgen05_grouped_worklist_epilogue_shape(
                bm=row_tile,
                bn=column_tile,
                cluster_m=2,
                output_dtype_bytes=output_dtype_bytes,
                orientation="mn",
            )
            row_runs[row_tile, column_tile] = epi_n * output_dtype_bytes
            subtiles = (row_tile // 2 // epi_m) * (column_tile // epi_n)
            preferred_c_stages = max(
                value for value in (2, 3, 4) if value == 2 or subtiles % value == 0
            )
            for cluster_n in (1, 2):
                # Two N peers only where codegen runs them: whole clusters of
                # two physical tiles over an even count of the seed's logical
                # 128-column tiles. The repair gives any other pair one peer,
                # the seed above, but the seeds are also read as they are:
                # the search takes its choices of N peers from them.
                if cluster_n == 2 and not repair.mn_worklist_n_pair_is_whole(
                    n, column_tile, 128
                ):
                    continue
                for c_stages in (2, 3, 4):
                    if c_stages != 2 and subtiles % c_stages:
                        continue
                    # (beside the bind's own staging, and no deeper than
                    # beside an output ring)
                    staged = deepest_ring(
                        row_tile, column_tile, c_stages, output_staging
                    )
                    ab_stages = min(
                        staged,
                        deepest_ring(
                            row_tile, column_tile, c_stages, TCGEN05_GROUPED_OUTPUT_RING
                        ),
                    )
                    if ab_stages < 2:
                        continue
                    candidate = _tcgen05_grouped_worklist_config(
                        row_tile, 64, ab_stages, 256, runtime_direct=False
                    )
                    candidate.config.update(
                        {
                            "tcgen05_cluster_m": 2,
                            "tcgen05_cluster_n": cluster_n,
                            "tcgen05_c_stages": c_stages,
                            "cute_min_blocks_per_mp": 1,
                            "tcgen05_grouped_worklist_orientation": "mn",
                            "tcgen05_grouped_worklist_mma_n": column_tile,
                        }
                    )
                    if immutable:
                        candidate.config[
                            TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY
                        ] = True
                        if shifted:
                            candidate.config[TCGEN05_GROUPED_D_SHIFT_CONFIG_KEY] = True
                    elif inputs_immutable:
                        candidate.config[
                            TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY
                        ] = True
                    leads = not led
                    if leads:
                        leaders.append(candidate)
                        led = True
                    variants = [candidate]
                    if spec._cute_tcgen05_config.grouped_balanced_workers_supported:
                        balanced = deepcopy(candidate)
                        balanced.config[TCGEN05_GROUPED_BALANCED_WORKERS_CONFIG_KEY] = (
                            True
                        )
                        variants.append(balanced)
                    seeds.extend(variants)
                    # (the staging of a lane store does not depend on the
                    # output ring's depth: one deeper seed a tile and cluster)
                    if c_stages == 2 and staged > ab_stages:
                        deep = deepcopy(candidate)
                        deep.config["tcgen05_ab_stages"] = staged
                        seeds.append(deep)
                        if leads:
                            deep_leaders[row_tile, column_tile] = deep
                    # Two N peers on an edge shape (rows that do not fill the
                    # logical M tile: a 128-row buffer) run the split
                    # full/fringe scheduler, which takes no L2 swizzle and no
                    # second panel width: codegen refuses both, and the
                    # repair returns such a sample to the plain seed above.
                    edge_pair = (
                        not established
                        and cluster_n == 2
                        and facts._has_any_matmul_fact_edge_tile(
                            spec._cute_tcgen05_config, candidate.config
                        )
                    )
                    paneled = panel_admitted(row_tile, column_tile, cluster_n)
                    if paneled and named_panels and cluster_n == 1 and c_stages == 2:
                        panel = deepcopy(candidate)
                        panel.config[TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY] = 8
                        seeds.append(panel)
                    if (
                        paneled
                        and mixed_panels
                        and row_tile == 256
                        and cluster_n == 1
                        and c_stages == 2
                    ):
                        mixed = deepcopy(
                            deep_leaders.get((row_tile, column_tile), candidate)
                        )
                        mixed.config.update(
                            {
                                TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY: 8,
                                GROUPED_MIXED_ROWS_KEY: True,
                            }
                        )
                        seeds.append(mixed)
                    if (
                        paneled
                        and spec._cute_tcgen05_config.grouped_device_mn_swizzle_supported
                        and c_stages == preferred_c_stages
                        and not edge_pair
                    ):
                        for variant in variants:
                            for swizzle in (4, 8):
                                panel = deepcopy(variant)
                                panel.config[TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY] = (
                                    swizzle
                                )
                                seeds.append(panel)
                            for alternate in (2, 4):
                                adaptive = deepcopy(variant)
                                adaptive.config.update(
                                    {
                                        TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY: 8,
                                        GROUPED_PANEL_ALTERNATE_KEY: alternate,
                                        GROUPED_PANEL_RATIO_KEY: 1,
                                    }
                                )
                                seeds.append(adaptive)
    # One seed of every tile leads the list. A search that measures only its
    # head (a time budget, a population smaller than the seeds) then reads
    # each tile shape before the variants of any, and a reader of the first
    # seed alone (a pipeline that joins this worklist with its producer)
    # takes that tile. On a contraction whose groups fill 256-row tiles those
    # tiles are the fastest: half the tiles for the same rows, and the column
    # operand loaded once for twice the rows. Among tiles of one height the
    # ring that holds the most operand columns (stages times the column tile)
    # leads: 224 columns at seven stages ahead of 256 at six. Measured on
    # 2,048 rows of four groups with a placed store, microseconds a launch:
    # 256x192 37.6, 256x224 37.7, 256x128 38.1, 128x192 39.6, 128x224 39.9.
    #
    # A placed store is ranked by what its lanes store instead. A lane holds
    # one row of a staged subtile and stores it as one run: of the 256-row
    # tiles of BF16, 128 bytes at 192 and 256 columns (64-column subtiles)
    # and 64 bytes at 128 and 224 columns. A destination behind a link
    # takes the longer runs faster, and one in local memory takes both
    # alike, so the tiles with the longest runs lead, the deepest ring
    # first, and the 256-row ones at the ring their staged subtile leaves
    # room for (a stage more than beside an output ring was faster on
    # every tile). Measured inside a two-rank call of 512-row groups whose
    # second destination is the peer's memory, 256x192 at seven stages
    # against 256x224 at seven: 50.1 against 56.4 microseconds of the
    # kernel, 4.5% of the call; 256x192 at six stages gave 3% of it back.
    # The 128-row tiles keep their seeds: the first of them is such a
    # worklist's default.
    if rows is None or established:
        return dedupe_configs(seeds)
    if rows >= 256 * groups:

        def tile(seed: Config) -> tuple[int, int]:
            return (
                cast("int", seed[TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY]),
                cast("int", seed[TCGEN05_GROUPED_WORKLIST_MMA_N_CONFIG_KEY]),
            )

        if output_staging == TCGEN05_GROUPED_OUTPUT_STAGED_SUBTILE:
            leaders = [
                deep_leaders.get(tile(seed), seed) if tile(seed)[0] == 256 else seed
                for seed in leaders
            ]
            leaders.sort(
                key=lambda seed: (
                    -tile(seed)[0],
                    -row_runs[tile(seed)],
                    -cast("int", seed["tcgen05_ab_stages"]),
                )
            )
        else:
            leaders.sort(
                key=lambda seed: (
                    -tile(seed)[0],
                    -cast("int", seed["tcgen05_ab_stages"]) * tile(seed)[1],
                )
            )
    return dedupe_configs([*leaders, *seeds])


def _tcgen05_grouped_placed_row_seeds(seeds: list[Config]) -> list[Config]:
    """The seeds of a worklist whose rows are placed through a table.

    Such a worklist's lanes store its rows themselves
    (``grouped_row_placement``), which only the M,N orientation renders: each
    of its lanes holds one row. The N,M worklists are left out, and so are
    the M,N seeds that differ in the depth of the output ring alone, which a
    placed store does not have.

    Where the M,N seeds hold the 192-column tile on 128 rows it leads,
    whatever the rows of a group: the M,N tile the searches of plain
    worklists settle on. The seeds behind it keep the order of the M,N
    seeds, which puts the 256-row tiles first where the groups average 256
    rows or more (``_tcgen05_grouped_mn_device_tile_seeds``). That order was
    measured with a placed store, so on such a shape the leading seed is
    not the tile it prefers: 39.6 us against 37.6 for 256x192 on 2,048 rows
    of four groups. The 256-row tiles are the seeds a search reads next.

    The M,N seeds hold the tiles that fit the shared memory beside the
    groups' layout, each sized on its own: where the 192-column tile does
    not fit, the seeds keep their order and a narrower tile leads. The seed
    that leads is the bind's default where the heuristic promotes one
    (``should_promote``). It promotes none where the families that it ranks
    have no ring beside the group tables of some thousands of groups: such
    a bind has these seeds and the plain default of the search surface.

    A placed bind has M,N seeds. One this heuristic would leave without
    (896 rows, whose row block cannot be 256; operands no TensorMap
    addresses; M,N tiles that ``_tcgen05_grouped_mn_device_tile_seeds``
    leaves out) is not placed: the store proof declines it
    (``cute_mma._placed_rows_bind_is_seeded``), and the kernel keeps its
    generic lowering with that lowering's seeds and default. That proof runs
    ahead of the search surface and restates what this heuristic and the
    planner ask of a bind, so a change of what gets an M,N seed here goes
    with one there: the test of the two together is
    ``test_the_seeding_proof_declines_what_gets_no_worklist_seed``
    (``test/test_cute_grouped_row_placement.py``).
    """
    placed = [
        seed
        for seed in seeds
        if seed.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) != TCGEN05_GROUPED_MODE_WORKLIST_NM
        or (
            seed.get("tcgen05_grouped_worklist_orientation") == "mn"
            and seed.get("tcgen05_c_stages", 2) == 2
        )
    ]

    def leads(seed: Config) -> bool:
        return (
            seed.get("tcgen05_grouped_worklist_orientation") == "mn"
            and seed.get(TCGEN05_GROUPED_WORKLIST_MMA_N_CONFIG_KEY) == 192
            and seed.get(TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY, 128) == 128
            and seed.get("tcgen05_cluster_n", 1) == 1
        )

    return sorted(placed, key=lambda seed: not leads(seed))


def _tcgen05_grouped_program_seeds(
    seeds: list[Config],
    tiles: frozenset[tuple[bool, int]],
    *,
    library_calls: int = 0,
    instructions: int = 0,
    exclusive: bool = True,
) -> list[Config]:
    """The seeds of a worklist that stores a program of its accumulator.

    Its epilogue lanes compute and store the program themselves
    (``grouped_worklist_program``), so the kernel has no output ring: every
    worklist seed takes the one ring depth, and seeds that differed in it
    alone are one seed. ``tiles`` are the (N,M orientation, physical column
    tile) pairs whose lanes hold what each output of the program reads; a
    worklist of another tile is left out.

    ``exclusive`` says the program is its root's one effect, a store into an
    output that is fresh or behind the launch guard
    (``Tcgen05GroupedWorklistAnalysis.program_exclusive``). The worklist's
    seeds are listed by sizes and prices; a one-CTA worklist and immutable
    weights (``tcgen05_grouped_full_allocation_a``) also need that proof
    when they are rendered, so without it (a program of several stores)
    those seeds are left out.

    ``library_calls`` are the math library calls an output of the program
    pays (``program_library_calls``). From
    ``TCGEN05_WORKLIST_PROGRAM_EXPENSIVE_LIBRARY_CALLS`` of them on, one pass of four
    epilogue warps over a tile outlasts the tile's matmul, which runs one
    tile ahead of them at most: the first seed of every M,N tile then gets a
    twin whose program runs on two groups of epilogue warps
    (``tcgen05_epi_warp_groups``). The twins follow the last of those first
    seeds, so the seeds of one group keep their order and the default.

    ``instructions`` are what an output of the program is estimated to pay
    (``program_instructions``). From
    ``TCGEN05_WORKLIST_PROGRAM_BOTH_FORMS_INSTRUCTIONS`` on, the lanes'
    unrolled code is near the size where a kernel stops keeping it at hand
    (``tcgen05_worklist_program_subtiles``): the same first seeds then get a
    twin that names the looped form, and their twins on two groups one for
    each form, behind the twins of the groups. One group is not seeded in
    the unrolled form: a program of this size walks every subtile of its
    tile there, and that form won nowhere it was measured (the constant's
    comment).
    """
    programs: list[Config] = []
    for seed in seeds:
        # A seed of another mode (the flat collective seeds of a small bind)
        # does not execute the grouped program.
        if (
            seed.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
            != TCGEN05_GROUPED_MODE_WORKLIST_NM
        ):
            continue
        if tcgen05_worklist_program_tile(seed) not in tiles:
            continue
        if not exclusive and (
            seed.get("tcgen05_cluster_m", 1) == 1
            or seed.get(TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY) is True
        ):
            continue
        if seed.get("tcgen05_c_stages", 2) != 2:
            seed = Config.from_dict({**seed.config, "tcgen05_c_stages": 2})
        programs.append(seed)
    programs = dedupe_configs(programs)
    groups = library_calls >= TCGEN05_WORKLIST_PROGRAM_EXPENSIVE_LIBRARY_CALLS
    forms = instructions >= TCGEN05_WORKLIST_PROGRAM_BOTH_FORMS_INSTRUCTIONS
    if not groups and not forms:
        return programs
    # The first seed of every M,N tile, by its position.
    leaders: dict[tuple[object, object], int] = {}
    for index, seed in enumerate(programs):
        if (
            seed.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
            == TCGEN05_GROUPED_MODE_WORKLIST_NM
            and seed.get("tcgen05_grouped_worklist_orientation") == "mn"
        ):
            leaders.setdefault(
                (
                    seed.get(TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY),
                    seed.get(TCGEN05_GROUPED_WORKLIST_MMA_N_CONFIG_KEY),
                ),
                index,
            )
    if not leaders:
        return programs
    cut = max(leaders.values()) + 1
    twins = [
        Config.from_dict(
            {**programs[index].config, TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY: 2}
        )
        for index in leaders.values()
        if groups
    ]
    if forms:
        looped = (TCGEN05_WORKLIST_PROGRAM_SUBTILES_LOOPED,)
        both = (*looped, TCGEN05_WORKLIST_PROGRAM_SUBTILES_UNROLLED)
        twins += [
            Config.from_dict(
                {**seed.config, TCGEN05_WORKLIST_PROGRAM_SUBTILES_CONFIG_KEY: form}
            )
            for seed, named in (
                *((programs[index], looped) for index in leaders.values()),
                *((twin, both) for twin in twins),
            )
            for form in named
        ]
    return dedupe_configs([*programs[:cut], *twins, *programs[cut:]])


def _tcgen05_grouped_column_lane_seeds(
    spec: ConfigSpec, seeds: list[Config]
) -> list[Config]:
    """Every CTA-pair worklist seed again with two pairs per cluster: the
    4-CTA cluster over two output column tiles, launched with the pair as
    its fallback (``tcgen05_cluster_n=2`` with ``tcgen05_fallback_cluster``).
    The pairs share their source-row tile's packed rows by multicast, a
    quarter of the operand traffic; whether that beats the pairs alone is
    measured (it does where the packed rows stream from DRAM)."""
    model = spec._cute_tcgen05_config
    if not model.grouped_column_lanes_supported:
        return []
    result = []
    for seed in seeds:
        candidate = deepcopy(seed)
        candidate.config["tcgen05_cluster_n"] = 2
        candidate.config[TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY] = True
        if repair.grouped_worklist_fallback_cluster_admitted(model, candidate.config):
            result.append(candidate)
    return result


def _tcgen05_grouped_prefix_adaptive_n_m128_seeds(spec: ConfigSpec) -> list[Config]:
    """Append both worker policies for one resource-derived paired recipe."""
    model = spec._cute_tcgen05_config
    profile = model.grouped_prefix_adaptive_n_profile
    if (
        not model.grouped_prefix_adaptive_n_search_enabled
        or profile is None
        or not all(
            _block_size_value_reachable(spec, index, size)
            for index, size in enumerate((256, 128, 64))
        )
    ):
        return []
    seed = _tcgen05_grouped_worklist_config(
        profile.row_tile,
        profile.block_k,
        profile.primary.ab_stages,
        TCGEN05_CONSUMER_REGS_DEFAULT,
        runtime_direct=False,
        l2_swizzle_size=8,
    )
    seed.config.update(
        {
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": profile.primary.c_stages,
            "tcgen05_num_epi_warps": 4,
            "cute_min_blocks_per_mp": 1,
            "tcgen05_grouped_worklist_orientation": "mn",
            "tcgen05_grouped_worklist_mma_n": profile.primary.n,
            TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY: True,
            TCGEN05_GROUPED_D_SHIFT_CONFIG_KEY: True,
            TCGEN05_GROUPED_BALANCED_WORKERS_CONFIG_KEY: True,
            TCGEN05_GROUPED_PREFIX_ADAPTIVE_N_CONFIG_KEY: True,
        }
    )
    # Explicit native roles/rings replace the generic warp and stage aliases.
    seed.config.pop("num_stages")
    seed.config.pop("num_warps")
    static = deepcopy(seed)
    static.config[TCGEN05_GROUPED_BALANCED_WORKERS_CONFIG_KEY] = False
    result = [seed, static]
    cluster_size = cast("int", static["tcgen05_cluster_m"]) * cast(
        "int", static["tcgen05_cluster_n"]
    )
    reserved_sms = round(spec.num_sm / (16 * cluster_size)) * cluster_size
    if (
        0 < reserved_sms < spec.num_sm
        and reserved_sms <= TCGEN05_GROUPED_STATIC_RESERVED_SMS_MAX
    ):
        reserved = deepcopy(static)
        reserved.config[TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY] = reserved_sms
        result.append(reserved)
    return result


def _tcgen05_grouped_prefix_adaptive_n_m256_seeds(spec: ConfigSpec) -> list[Config]:
    """Offer the native M256 pair after the existing compiler seed palette."""
    model = spec._cute_tcgen05_config
    profile = facts.get_grouped_prefix_adaptive_n_profile(
        model, {"tcgen05_grouped_worklist_source_m_tile": 256}
    )
    if (
        not model.grouped_prefix_adaptive_n_search_enabled
        or profile is None
        or not all(
            _block_size_value_reachable(spec, index, size)
            for index, size in enumerate((256, 128, 64))
        )
    ):
        return []
    seed = _tcgen05_grouped_worklist_config(
        profile.row_tile,
        profile.block_k,
        profile.primary.ab_stages,
        TCGEN05_CONSUMER_REGS_DEFAULT,
        runtime_direct=False,
        l2_swizzle_size=8,
    )
    seed.config.update(
        {
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": profile.primary.c_stages,
            "tcgen05_num_epi_warps": 4,
            "cute_min_blocks_per_mp": 1,
            "tcgen05_grouped_worklist_orientation": "mn",
            "tcgen05_grouped_worklist_mma_n": profile.primary.n,
            TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY: True,
            TCGEN05_GROUPED_D_SHIFT_CONFIG_KEY: True,
            TCGEN05_GROUPED_BALANCED_WORKERS_CONFIG_KEY: False,
            TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY: 0,
            TCGEN05_GROUPED_PREFIX_ADAPTIVE_N_CONFIG_KEY: True,
            GROUPED_PANEL_ALTERNATE_KEY: 4,
            GROUPED_PANEL_RATIO_KEY: 1,
        }
    )
    seed.config.pop("num_stages")
    seed.config.pop("num_warps")
    balanced = deepcopy(seed)
    balanced.config[TCGEN05_GROUPED_BALANCED_WORKERS_CONFIG_KEY] = True
    return [seed, balanced]


def _tcgen05_grouped_prefix_adaptive_n_seeds(spec: ConfigSpec) -> list[Config]:
    """Preserve M128 recipes, then append the M256 worker policies."""
    if not spec._cute_tcgen05_config.grouped_d_shift_search_enabled:
        # Every recipe stores through the bounded D shift.
        return []
    return [
        *_tcgen05_grouped_prefix_adaptive_n_m128_seeds(spec),
        *_tcgen05_grouped_prefix_adaptive_n_m256_seeds(spec),
    ]


def _tcgen05_grouped_source128_seeds(
    spec: ConfigSpec,
    *,
    groups: int,
    n: int,
    k: int,
    b_major: GroupedBMajor,
    dtype_bytes: int,
    output_dtype_bytes: int,
    capacity_bytes: int,
    output_staging: str = TCGEN05_GROUPED_OUTPUT_RING,
) -> list[Config]:
    return _tcgen05_grouped_device_tile_seeds(
        spec,
        groups=groups,
        n=n,
        k=k,
        b_major=b_major,
        dtype_bytes=dtype_bytes,
        output_dtype_bytes=output_dtype_bytes,
        capacity_bytes=capacity_bytes,
        source_m_tile=TCGEN05_GROUPED_WORKLIST_MEDIUM_SOURCE_M_TILE,
        output_staging=output_staging,
    )


def _tcgen05_grouped_physical_k_seeds(
    spec: ConfigSpec,
    *,
    groups: int,
    n: int,
    k: int,
    b_major: GroupedBMajor,
    dtype_bytes: int,
    output_dtype_bytes: int,
    capacity_bytes: int,
    output_staging: str = TCGEN05_GROUPED_OUTPUT_RING,
) -> list[Config]:
    if not spec._cute_tcgen05_config.grouped_ab_k_fusion_supported:
        return []
    return dedupe_configs(
        [
            config
            for source_m_tile in (
                TCGEN05_GROUPED_WORKLIST_MEDIUM_SOURCE_M_TILE,
                TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT,
                TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE,
                TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE,
            )
            for config in _tcgen05_grouped_device_tile_seeds(
                spec,
                groups=groups,
                n=n,
                k=k,
                b_major=b_major,
                dtype_bytes=dtype_bytes,
                output_dtype_bytes=output_dtype_bytes,
                capacity_bytes=capacity_bytes,
                source_m_tile=source_m_tile,
                physical_k=128,
                output_staging=output_staging,
            )
        ]
    )


def _tcgen05_grouped_worklist_hardware_identity(
    env: CompileEnvironment,
) -> GroupedWorklistHardwareIdentity | None:
    """Resolve the exact policy identity, failing closed on inconsistent data."""
    from ....._argument_device import _canonicalize_argument_device
    from ....._hardware import get_hardware_info

    try:
        hardware = get_hardware_info(_canonicalize_argument_device(env.device))
    except RuntimeError:
        return None
    capability = env.config_spec.target_device_capability
    if (
        capability is None
        or hardware.compute_capability != f"sm{capability[0]}{capability[1]}"
    ):
        return None
    return (
        hardware.device_kind,
        hardware.hardware_name,
        hardware.compute_capability,
    )


def _tcgen05_grouped_worklist_reviewed_rows(
    env: CompileEnvironment,
) -> frozenset[tuple[tuple[int, int, int, int], ...]]:
    """Return exact worklist signatures eligible for a target-specific override."""
    if env.settings.disable_autotuner_heuristics:
        return frozenset()
    policy = get_grouped_worklist_target_policy(
        _tcgen05_grouped_worklist_hardware_identity(env)
    )
    return policy.reviewed_worklist_rows()


def _host_seed_takes_fixed_descriptor(seed: Config, *, n: int, k: int) -> bool:
    """Whether a host worklist seed runs on the fixed full-allocation
    descriptors: N a whole number of the seed's physical MMA M tiles and K
    of its K tiles (the planner's ``tcgen05_grouped_fixed_tensormaps``). A
    seed whose profile does not resolve counts as one."""
    values = seed.config
    block_sizes = values.get("block_sizes")
    if not isinstance(block_sizes, list) or len(block_sizes) != 3:
        return True
    block_k = physical_grouped_ab_k(values, block_sizes[2])
    profile = resolve_tcgen05_grouped_worklist_mma_profile(values, block_k=block_k)
    return profile is None or (n % profile.mma_m == 0 and k % block_k == 0)


def _nm_seed_immutable_input_tile(seed: Config) -> int | None:
    """The physical tile along the packed rows of an N,M device worklist
    seed that runs on an immutable input descriptor: full-allocation A, or a
    one-CTA worklist, whose packed input has one (the planner's
    ``grouped_worklist_one_cta``). None for any other seed."""
    values = seed.config
    if values.get("tcgen05_grouped_worklist_orientation", "nm") != "nm":
        return None
    block_sizes = values.get("block_sizes")
    if not isinstance(block_sizes, list) or len(block_sizes) != 3:
        return None
    block_k = physical_grouped_ab_k(values, block_sizes[2])
    profile = resolve_tcgen05_grouped_worklist_mma_profile(values, block_k=block_k)
    if profile is None or not (
        profile.cluster_m == 1
        or values.get(TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY) is True
    ):
        return None
    return profile.mma_n


def _nm_seeds_on_admitted_inputs(
    seeds: Sequence[Config], analysis: Tcgen05GroupedWorklistAnalysis
) -> list[Config]:
    """``seeds`` without the N,M device worklist seeds whose immutable input
    descriptor the planner refuses for this bind.

    The planner gives an N,M device worklist an immutable input descriptor
    only where the root loop holds the contraction and its store alone and
    the output is fresh or guarded (``immutable_inputs_proved``), and for a
    packed input inside its signed index domain
    (``grouped_packed_input_in_index_domain``). Beside a statement, into any
    other output (a view of an input; a caller's output of a kernel without
    static shapes, which the launch guard does not cover), or over a larger
    input, every compile of such a seed is refused. Full-allocation A puts
    the weights on an immutable descriptor as well, which the planner builds
    over grouped weights alone: for a matrix that the groups share
    (``shared_rhs``) every compile of a full-allocation-A seed is refused,
    whatever the output. The bind is given none of them: not the ones that
    the families list for every bind, and no deeper copy.
    """
    from ...cute_mma import grouped_packed_input_in_index_domain

    def refused(seed: Config) -> bool:
        tile = _nm_seed_immutable_input_tile(seed)
        if tile is None:
            return False
        if (
            analysis.shared_rhs
            and seed.config.get(TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY) is True
        ):
            return True
        return not (
            analysis.immutable_inputs_proved
            and grouped_packed_input_in_index_domain(analysis, tile)
        )

    return [seed for seed in seeds if not refused(seed)]


def _grouped_warp_mma_search_supported(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    analysis: Tcgen05GroupedWorklistAnalysis,
) -> bool:
    """Admit flat warp knobs independently of ranking and heuristic settings."""
    from ...collective_matmul import fact_admits_collective_site

    if not (
        env.config_spec.cute_collective_knobs_enabled
        and analysis.device_layout_kind == "offsets"
        and analysis.seed_facts.b_major == "k"
    ):
        return False
    # The grouped proof requires exactly one half-precision matmul: ask the
    # site the collective heuristic placed for it.
    _, sites = CuteCollectiveMatmulHeuristic._placements(env, device_ir)
    return any(
        fact_admits_collective_site(
            env, device_ir, site, root=root, k_block_id=k, k_factor=factor
        )
        for site, root, k, factor in sites
    )


def _small_grouped_warp_seeds(
    spec: ConfigSpec,
    analysis: Tcgen05GroupedWorklistAnalysis,
) -> list[Config]:
    """Add bounded seeds; structural eligibility alone exposes their knobs."""
    hints = analysis.seed_facts
    if not (
        spec.tcgen05.grouped_warp_mma_search_supported
        and 0 < hints.packed_m_hint <= 256
        and 32 <= hints.k_hint <= 1024
        and 32 <= hints.n_hint <= 1024
    ):
        return []
    return _filter_reachable_block_size_configs(
        spec,
        [
            Config(
                block_sizes=[64, n, 32],
                num_threads=[128 // n, n, 1],
                loop_orders=[[0, 1, 2]],
                pid_type="flat",
                cute_collective_mma=True,
            )
            for n in (32, 64)
        ],
    )


class CuteTcgen05GroupedWorklistHeuristic(AutotunerHeuristic):
    """Rank grouped-worklist configs for validated Blackwell products.

    B200 uses the generic structural ranking. GB300 prepends a target-specific
    primary only for an exact measured worklist; other rows retain the generic
    rank-0 while live autotuning receives the complete legal seed set.
    """

    name = "cute_tcgen05_grouped_worklist"
    backend = "cute"
    priority = 25
    promote_seed_to_default = True
    PROMOTE_TARGETS = (("cuda", "sm100"), ("cuda", "sm103"))
    CACHE_NAMED_TARGETS = _TCGEN05_GROUPED_TARGET_IDENTITIES
    CACHE_SPECIALIZATION_FACTS = frozenset({"config_num_sm", "input_tensor_metadata"})

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        """Record grouped SMEM facts independently of seed generation.

        Grouped semantics are discovered from DeviceIR rather than a user
        annotation. Publish seed specialization even when an empty first
        binding cannot emit seeds, and input specialization when heuristics are
        disabled but correctness facts still depend on runtime metadata.
        """
        spec = env.config_spec
        fact = _tcgen05_grouped_worklist_structural_fact(env)
        if fact is None:
            return frozenset()
        from ...cute_mma import analyze_tcgen05_grouped_worklist
        from ...cute_mma import worklist_schedule_reads_layout

        analysis = analyze_tcgen05_grouped_worklist(
            env,
            device_ir,
            fact,
        )
        if analysis is None:
            return frozenset()
        # Explicit configs may compile outside the ordinary sampler's block
        # domains. Keep their semantic/codegen support separate from whether
        # this binding can declare an automatic coverage carrier.
        spec._cute_tcgen05_config.grouped_full_coverage_supported = (
            analysis.full_coverage_supported
            and spec.target_device_capability == (10, 0)
        )
        spec._cute_tcgen05_config.grouped_row_union_supported = (
            analysis.dense_row_union_supported
            and spec.target_device_capability == (10, 0)
        )
        spec._cute_tcgen05_config.grouped_row_union_cluster4_supported = (
            analysis.dense_row_union_cluster4_supported
            and spec.target_device_capability == (10, 0)
            and target_facts.per_cta_smem_capacity_bytes(env.device)
            >= TRANSPOSED.shared_upper_bound
        )
        spec._cute_tcgen05_config.grouped_row_union_paired_clc_supported = (
            analysis.dense_row_union_paired_clc_supported
            and spec.target_device_capability == (10, 0)
            and target_facts.per_cta_smem_capacity_bytes(env.device)
            >= PAIRED_CLC.shared_upper_bound
        )
        spec._cute_tcgen05_config.grouped_row_union_multi_resident_supported = (
            spec._cute_tcgen05_config.grouped_row_union_supported
            and resident_ctas_supported(
                2, target_facts.per_cta_smem_capacity_bytes(env.device)
            )
        )
        seed_facts = analysis.seed_facts
        # The register-MMA family on the dense row union (one CTA per tile of
        # the packed rows, membership-predicated stores): admitted on the
        # first binding's hints, specialized under guards at codegen.
        facts.register_grouped_row_union_warp_mma(
            spec._cute_tcgen05_config,
            env,
            groups=seed_facts.groups_hint,
            m=seed_facts.packed_m_hint,
            n=seed_facts.n_hint,
            k=seed_facts.k_hint,
            dtype=fact.lhs_dtype,
            b_major="row" if seed_facts.b_major == "n" else "col",
            row_union_proved=analysis.dense_row_union_supported,
        )
        # The footprint of a ring counts the bind's device group tables and
        # the dtype of its output, which these facts hold. They are
        # registered ahead of every reader below: the ranking that decides
        # whether the row pair is offered asks the footprint.
        if seed_facts.groups_hint > 0:
            facts.register_grouped_worklist_smem_facts(
                spec.tcgen05,
                group_count=seed_facts.groups_hint,
                device_split_sizes=seed_facts.device_split_sizes,
                output_dtype_bytes=(analysis.output_dtype or fact.lhs_dtype).itemsize,
                output_staging=analysis.output_staging,
            )
        spec._cute_tcgen05_config.grouped_device_worklist_supported = (
            seed_facts.device_split_sizes
        )
        spec._cute_tcgen05_config.grouped_device_rhs_n_major = (
            seed_facts.device_split_sizes and seed_facts.b_major == "n"
        )
        spec._cute_tcgen05_config.grouped_device_mn_major_b_offered = (
            seed_facts.device_split_sizes and analysis.mn_major_b_offered
        )
        # A worklist, of the device or of the host, loads A and the weights
        # and stores its output through TensorMaps only: where this bind
        # gives one of the three a layout no TensorMap addresses, the planner
        # refuses each of its configs. Such a bind keeps the tiles, the seeds
        # and the no-autotuning default it has without the worklist. The
        # inputs carry the operand proof alone
        # (``matmul_inputs_tma_provable``): ``matmul_operands_tma_provable``
        # also asks the dense kernels' store proof of the output, which a
        # worklist does not need (its store is judged by
        # ``store_tma_addressable``) and which a segmented schedule's output
        # fails while its worklist renders.
        spec._cute_tcgen05_config.grouped_device_worklist_tma_provable = (
            spec._cute_tcgen05_config.matmul_inputs_tma_provable
            or (
                (analysis.a_gather_required or analysis.a_prologue_required)
                and analysis.gathered_operands_aligned
            )
        ) and analysis.store_tma_addressable
        # A kernel that is not proven (a tensor of it out of the reach of
        # its row indices, a size or stride that the bind holds as a
        # symbol, any kernel without static shapes; under either index
        # type, host code that its key does not hold; under 64-bit row
        # indices every kernel, since no key holds the caller there) keeps
        # the worklist plan it had: its seeds, its promoted default and its
        # prefix-adaptive recipes, without what is withheld from a bind's
        # layouts below and in ``_eligible_inputs``. The default such a bind
        # has without its worklist seeds is the generic lowering's, which
        # compiles and addresses a tensor out of reach outside its storage;
        # with them the default compiles or is refused as it was. Nothing
        # that is added here is offered to it.
        keeps_plan = not analysis.index_reach_proven
        # What a bind's layouts must give before anything is added to its
        # worklist: the planner takes them, which ``_eligible_inputs`` asks
        # of a bind of proven reach as well, and the worklist's schedule
        # reads the layout in the type of the row indices, a rule asked of
        # the function that owns it (a bind whose layout no schedule reads
        # keeps the seeds it had, each refused where it is compiled). The
        # reach of the block sizes, which ``_eligible_inputs`` asks too, is
        # not read here: the pair below opens it, and a bind whose author
        # keeps the worklist's tile out of reach gets no seed, so that the
        # flat warp fields it is given below stay at their defaults.
        seeded = (
            not keeps_plan
            and spec._cute_tcgen05_config.grouped_device_worklist_tma_provable
            and analysis.operands_compact
            and worklist_schedule_reads_layout(
                env,
                analysis.metadata_tensor.dtype,
                host_worklist=not seed_facts.device_split_sizes,
            )
        )
        # The collective path runs a statement beside the contraction once a
        # thread (it refuses a per-element store under every worklist config
        # and refuses a print of a per-element load), and no proof of the worklist
        # looks at one. A bind with one keeps the worklist configs it had:
        # normalization reads this for the N,M ring, and the guarded-output
        # proof behind ``guarded_d_shift_supported`` and
        # ``retire_idle_supported`` asks the same of the graphs.
        spec._cute_tcgen05_config.grouped_worklist_owns_every_write = (
            analysis.owns_every_write
        )
        # A kernel without static shapes keeps the worklist configs it had
        # in the same way: the Inductor lowering binds it at placeholder
        # strides and may render its code for a graph that keeps a stride
        # of the destination symbolic, while the worklist's store needs
        # contiguous columns and rows a multiple of 16 bytes apart. The
        # bind cannot see that; with static shapes no such render exists.
        # Such a kernel is offered nothing that is added here: no flat warp
        # field, no reopened tile, no guarded output.
        spec._cute_tcgen05_config.grouped_worklist_traced_strides_hold = (
            env.settings.static_shapes
        )
        # A kernel one of whose tensors is not proven to lie within the reach
        # of its row indices, known to lie out of it or not, or whose bind
        # is not held: the bind keeps the worklist configs it had and is
        # offered nothing that is added here (``keeps_plan``). The rows and
        # the base of a held bind's destination are held by the same proof
        # (``cute_mma._held_bind_proven``).
        spec._cute_tcgen05_config.grouped_worklist_index_reach_proven = (
            analysis.index_reach_proven
        )
        # A worklist over a table of records whose store has the mask of its
        # loads stores zero into rows that the source does not store, at
        # every N,M depth it had: normalization gives it no depth beyond
        # them. (Nothing else that is added here reaches such a kernel: the
        # seeds below and the guarded output ask a device layout.)
        spec._cute_tcgen05_config.grouped_worklist_stores_unloaded_rows = (
            analysis.stores_unloaded_rows
        )
        added = (
            analysis.owns_every_write and env.settings.static_shapes and not keeps_plan
        )
        spec._cute_tcgen05_config.grouped_tma_policy_sites = (
            analysis.tma_policy_sites if seeded and added else ()
        )
        spec._cute_tcgen05_config.grouped_warp_mma_search_supported = (
            seeded
            and added
            and _grouped_warp_mma_search_supported(env, device_ir, analysis)
        )
        spec._cute_tcgen05_config.grouped_ab_k_fusion_supported = (
            analysis.ab_k_fusion_supported
        )
        spec._cute_tcgen05_config.grouped_d_shift_supported = analysis.d_shift_supported
        spec._cute_tcgen05_config.grouped_a_gather_required = analysis.a_gather_required
        spec._cute_tcgen05_config.grouped_a_prologue_required = (
            analysis.a_prologue_required
        )
        spec._cute_tcgen05_config.grouped_epilogue = analysis.grouped_epilogue
        spec._cute_tcgen05_config.grouped_epilogue_has_aux = (
            analysis.grouped_epilogue_has_aux
        )
        spec._cute_tcgen05_config.grouped_scatter_add = analysis.scatter_add
        spec._cute_tcgen05_config.grouped_dual_b = analysis.dual_b
        narrow_ok = env.settings.static_shapes and analysis.owns_every_write
        carrier_bm = _tcgen05_grouped_worklist_carrier_bm(spec, allow_narrow=narrow_ok)
        carrier_bn = _tcgen05_grouped_worklist_carrier_bn(spec, allow_narrow=narrow_ok)
        # Keep narrow-carrier admission on plain/dual-B binds unchanged;
        # require a held bind on gathered-A and pointwise-prologue binds so
        # unheld host clones are declined.
        narrow_carrier_held = not (
            analysis.a_gather_required or analysis.a_prologue_required
        ) or (
            (analysis.index_reach_proven or analysis.prologue_view_held)
            and env.settings.static_shapes
            and analysis.owns_every_write
            and analysis.operands_compact
        )
        if carrier_bm is not None and narrow_carrier_held:
            spec._cute_tcgen05_config.grouped_carrier_bm = carrier_bm
        if carrier_bn is not None and narrow_carrier_held:
            spec._cute_tcgen05_config.grouped_carrier_bn = carrier_bn
        # Two CTA pairs per cluster (``tcgen05_cluster_n=2`` with
        # ``tcgen05_fallback_cluster``) are offered to the worklist they have
        # been run on (``cute_mma._grouped_worklist_runs_column_lanes``): the
        # device table's, over one weight matrix that every group shares and
        # an even count of its 256-column tiles, on the 256x128 carrier,
        # with a root loop that holds the contraction and its store alone.
        # The other worklists have not run them: two weight matrices,
        # weights read through a view of their rows, a gathered or prologued
        # A, placed rows, a program, a grouped epilogue (a scatter-add sink
        # is one), offsets without their leading zero. A bind of proven
        # reach is offered them where its worklist
        # is seeded. A bind that keeps its plan is offered them too, unlike
        # the seeds and fields above: the kernels they were built and timed
        # on have no static shapes (``examples/grouped_gemm.py``), and a
        # twin stands behind the seeds the bind had, whose order and
        # default it leaves alone.
        spec._cute_tcgen05_config.grouped_column_lanes_supported = (
            seed_facts.device_split_sizes
            and analysis.shared_rhs
            and seed_facts.n_hint > 0
            and -(-seed_facts.n_hint // TCGEN05_GROUPED_WORKLIST_MMA_M_TILE) % 2 == 0
            # (the carrier the state holds: the two helpers give None, and
            # no narrow tile, where 256 rows are outside the sampler's
            # domain, and an explicit config's support is apart from that)
            and spec._cute_tcgen05_config.grouped_carrier_bm == TCGEN05_TWO_CTA_BLOCK_M
            and spec._cute_tcgen05_config.grouped_carrier_bn == 128
            and analysis.owns_every_write
            and not (
                analysis.dual_b
                or analysis.operand_row_view
                or analysis.a_gather_required
                or analysis.a_prologue_required
                or analysis.row_placement
                or analysis.program
                or analysis.grouped_epilogue
                or analysis.offsets_implicit_zero
            )
            and (keeps_plan or seeded)
        )
        spec._cute_tcgen05_config.grouped_operand_row_view = analysis.operand_row_view
        spec._cute_tcgen05_config.grouped_d_shift_search_enabled = (
            analysis.d_shift_supported
            and not analysis.operand_row_view
            and d_shift_searched()
        )
        spec._cute_tcgen05_config.grouped_guarded_d_shift_supported = (
            seeded and analysis.guarded_d_shift_supported
        )
        spec._cute_tcgen05_config.grouped_row_placement = analysis.row_placement
        spec._cute_tcgen05_config.grouped_worklist_program = analysis.program
        spec._cute_tcgen05_config.grouped_worklist_program_tiles = (
            analysis.program_tiles
        )
        spec._cute_tcgen05_config.grouped_mn_full_allocation_supported = (
            analysis.mn_full_allocation_supported
        )
        # The pure typed device-worklist palette can exceed the nominal search
        # population as physical layouts/panel policies compose. Keep its legal
        # normalized seeds after that unchanged prefix; no sampler budget grows.
        spec.compiler_seed_overflow_requested = (
            spec.compiler_seed_overflow_requested
            or (
                analysis.d_shift_supported
                and seed_facts.device_split_sizes
                and analysis.device_layout_kind == "offsets"
                and seed_facts.b_major == "k"
            )
        )
        # The same native K64 proof supplies closed work ownership, a fresh
        # output, live compact metadata, and signed input/output allocations.
        spec._cute_tcgen05_config.grouped_retire_idle_supported = (
            seeded and analysis.retire_idle_supported
        )
        spec._cute_tcgen05_config.grouped_balanced_workers_supported = (
            analysis.d_shift_supported
        )
        spec._cute_tcgen05_config.grouped_device_mn_swizzle_supported = (
            analysis.d_shift_supported
            and analysis.device_layout_kind == "offsets"
            and seed_facts.device_split_sizes
            and seed_facts.b_major == "k"
        )
        # (the panels below are added to a kernel with static shapes whose
        # reach is proven; any other bind names the pure worklist's panels
        # alone)
        panels_added = env.settings.static_shapes and analysis.index_reach_proven
        spec._cute_tcgen05_config.grouped_program_mn_panel_supported = (
            panels_added
            and analysis.program_k64_supported
            and analysis.device_layout_kind == "offsets"
            and seed_facts.device_split_sizes
            and seed_facts.b_major == "k"
        )
        # A config may also name the panel where the proof holds behind the
        # launch guard, on transposed weights (MN-major B), or on full-
        # allocation gathered-A / epilogue worklists: the order of the tiles
        # reads neither operand's layout. Plain panel policies stay those of
        # the pure worklist on K-major weights; gathered-A wide-N CLC seeds
        # also use this flag to offer swizzle-8 panel rastering.
        spec._cute_tcgen05_config.grouped_named_mn_panel_supported = (
            panels_added
            and (
                analysis.guarded_k64_supported
                or analysis.d_shift_supported
                or analysis.program_k64_supported
                or analysis.mn_full_allocation_supported
            )
            and analysis.device_layout_kind == "offsets"
            and seed_facts.device_split_sizes
        )
        # The extents the panel seeds below are admitted at
        # (``panel_admitted``); a sample's panel is judged at the same ones.
        # A bind the panels are not added to has none: its panel seeds and
        # its samples stay the ones it had.
        extents = (seed_facts.groups_hint, seed_facts.packed_m_hint, seed_facts.n_hint)
        spec._cute_tcgen05_config.grouped_panel_extents = (
            extents if panels_added and min(extents) > 0 else None
        )
        if (
            seed_facts.device_split_sizes
            and analysis.device_layout_kind == "offsets"
            # (a bind that gets no worklist seed keeps its tile)
            and (
                seeded
                and added
                or (
                    analysis.scalar_offset_pair
                    and spec._cute_tcgen05_config.grouped_device_worklist_tma_provable
                    and analysis.operands_compact
                    and worklist_schedule_reads_layout(
                        env, analysis.metadata_tensor.dtype, host_worklist=False
                    )
                )
            )
            # The pair is a worklist that the bind's seeds did not reach. It
            # is offered to a search, and the bind's default stays the tile
            # it has (``should_promote``): only where every effect in the
            # worklist's root loop is the worklist's own store, where the
            # kernel has static shapes, and either an ordinary hold or the
            # separately keyed integer and checked config protects the launch.
        ):
            from ...tcgen05_config.surface import expose_grouped_offset_m_pair

            # The offer stands where the bind's families then rank a seed,
            # which the facts above cannot say: a candidate is ranked only
            # within its footprint, and the device group tables of a bind
            # of some thousands of groups leave its families no ring
            # (``_grouped_worklist_families_within_footprint``). The
            # footprint reads the facts registered above, so this is asked
            # after them.
            expose_grouped_offset_m_pair(
                spec._cute_tcgen05_config,
                seeded=partial(cls._ranks_a_seed, env, device_ir),
            )
            if (
                analysis.scalar_offset_pair
                and spec.tcgen05.grouped_offset_m_pair_reopened
            ):
                spec.tcgen05.grouped_scalar_offset_pair_reopened = True
        from ...grouped_prefix_adaptive_n import (
            grouped_prefix_adaptive_n_analysis_eligible,
        )
        from ...grouped_prefix_adaptive_n import (
            resolve_grouped_prefix_adaptive_n_profile,
        )

        model = spec._cute_tcgen05_config
        prefix_profiles = {}
        if model.search_enabled and facts._matmul_block_indices(model) is not None:
            for source_m in (128, 256):
                if not grouped_prefix_adaptive_n_analysis_eligible(
                    analysis,
                    matmul_operands_tma_provable=model.matmul_operands_tma_provable,
                    source_m_tile=source_m,
                ):
                    continue
                prefix_profile = resolve_grouped_prefix_adaptive_n_profile(
                    int(analysis.grouped_tensor.shape[0]),
                    analysis.packed_tensor.dtype.itemsize,
                    (analysis.output_dtype or analysis.packed_tensor.dtype).itemsize,
                    target_facts.per_cta_smem_capacity_bytes(env.device),
                    source_m_tile=source_m,
                )
                if prefix_profile is not None:
                    prefix_profiles[source_m] = prefix_profile
        model.grouped_prefix_adaptive_n_profiles = prefix_profiles
        model.grouped_prefix_adaptive_n_profile = prefix_profiles.get(128)
        model.grouped_prefix_adaptive_n_supported = bool(prefix_profiles)
        # True does not mean that a search proposes the recipes: they store
        # through the bounded D shift, so ``is_eligible``,
        # ``_tcgen05_grouped_prefix_adaptive_n_seeds`` and
        # ``surface.flat_fields`` also ask ``grouped_d_shift_search_enabled``.
        model.grouped_prefix_adaptive_n_search_enabled = (
            bool(prefix_profiles)
            # (the recipes are device worklists, which the planner refuses on
            # a bind whose store no TensorMap addresses and on one whose A or
            # weights are not compact: neither proof of theirs above reads
            # where the output starts in its storage, and their layout test
            # passes any stride of a dimension of one element)
            and (
                keeps_plan
                or (analysis.store_tma_addressable and analysis.operands_compact)
            )
            and all(
                _block_size_value_reachable(spec, index, size)
                for index, size in enumerate((256, 128, 64))
            )
        )
        if analysis.input_kind == "external_worklist":
            from ...grouped_worklist import (
                register_tcgen05_grouped_worklist_runtime_specialization,
            )

            register_tcgen05_grouped_worklist_runtime_specialization(
                env,
                analysis.metadata_tensor,
                grouped_tensor=analysis.grouped_tensor,
                packed_tensor=analysis.packed_tensor,
                reviewed_rows=_tcgen05_grouped_worklist_reviewed_rows(env),
            )
        # A coordinate without any carrier would perturb the old random domain
        # even when additive coverage has no declaration. Share the complete
        # proposal predicate with the declaration builder, including live block
        # domains. Final lowering independently checks guarded runtime metadata.
        spec._cute_tcgen05_config.grouped_full_coverage_eligible = (
            _grouped_full_coverage_carrier(env, device_ir) is not None
            or _grouped_full_coverage_carrier(env, device_ir, block_k=128) is not None
        )
        spec._cute_tcgen05_config.grouped_row_union_eligible = (
            grouped_row_union_carrier(env, device_ir) is not None
        )
        spec._cute_tcgen05_config.grouped_row_union_cluster4_eligible = (
            grouped_row_union_cluster4_carrier(env, device_ir) is not None
        )
        spec._cute_tcgen05_config.grouped_row_union_paired_clc_eligible = (
            grouped_row_union_paired_clc_carrier(env, device_ir) is not None
        )
        if env.settings.disable_autotuner_heuristics:
            return frozenset({"input_tensor_metadata"})
        return cls.CACHE_SPECIALIZATION_FACTS

    @classmethod
    def _ranks_a_seed(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        """Whether the bind's families rank a seed (``_ranked_seeds``), the
        one its default is promoted from, as ``register_facts`` asks with the
        256-row pair on offer (``expose_grouped_offset_m_pair``).

        The registry generates seeds under a guard: a seed builder that
        raises is logged, and the bind is left without this heuristic's
        seeds and compiles. This question runs the family builders outside
        that guard and is answered the same way: a bind whose seeds cannot
        be ranked has none."""
        try:
            eligible = cls._eligible_inputs(env, device_ir)
            if eligible is None:
                return False
            _, analysis = eligible
            source_m_tiles, reviewed_rows = _tcgen05_grouped_worklist_source_analysis(
                env, analysis
            )
            return bool(source_m_tiles) and bool(
                cls._ranked_seeds(
                    env,
                    analysis,
                    source_m_tiles,
                    reviewed_rows,
                    offering_offset_pair=True,
                )[0]
            )
        except Exception as error:
            log.debug(
                "Autotuner heuristic %s failed while ranking the seeds of an "
                "offered row pair: %s",
                cls.name,
                error,
                exc_info=True,
            )
            return False

    @classmethod
    def _eligible_inputs(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
    ) -> tuple[MatmulFact, Tcgen05GroupedWorklistAnalysis] | None:
        spec = env.config_spec
        fact = _tcgen05_grouped_worklist_fact(env)
        carrier_bm = _tcgen05_grouped_worklist_carrier_bm(spec)
        carrier_bn = _tcgen05_grouped_worklist_carrier_bn(spec)
        if (
            fact is None
            or (fact.static_n is not None and fact.static_n % 32 != 0)
            or spec.target_device_capability is None
            or f"sm{spec.target_device_capability[0]}{spec.target_device_capability[1]}"
            not in _TCGEN05_GROUPED_SUPPORTED_CAPABILITIES
            or carrier_bm is None
            or carrier_bn is None
            or not any(
                _block_size_value_reachable(spec, 2, block_k)
                for block_k in TCGEN05_GROUPED_WORKLIST_BLOCK_K_CHOICES
            )
        ):
            return None
        from ...cute_mma import analyze_tcgen05_grouped_worklist

        analysis = analyze_tcgen05_grouped_worklist(env, device_ir, fact)
        if (
            analysis is None
            or min(
                analysis.seed_facts.groups_hint,
                analysis.seed_facts.packed_m_hint,
                analysis.seed_facts.n_hint,
                analysis.seed_facts.k_hint,
            )
            <= 0
            or analysis.seed_facts.n_hint % 32 != 0
            or (
                (carrier_bm != TCGEN05_TWO_CTA_BLOCK_M or carrier_bn != 128)
                and (analysis.a_gather_required or analysis.a_prologue_required)
                and not (
                    (analysis.index_reach_proven or analysis.prologue_view_held)
                    and env.settings.static_shapes
                    and analysis.owns_every_write
                    and analysis.operands_compact
                )
            )
            # (``register_facts``: no worklist config of this bind renders,
            # so none is seeded and none becomes the default; the planner
            # refuses each worklist config, of either worklist kind, of a
            # bind whose A or weights are not compact. A kernel whose reach
            # is not proven keeps its seeds all the same (as does one that
            # is not held, ``_held_bind_proven``), and with them the
            # refusal of its default: the default it has without them is the
            # generic lowering's, which compiles and addresses a tensor out
            # of reach outside its storage)
            or not (
                (
                    not analysis.index_reach_proven
                    and not analysis.a_gather_required
                    and not analysis.a_prologue_required
                )
                or (
                    spec._cute_tcgen05_config.grouped_device_worklist_tma_provable
                    and analysis.operands_compact
                )
            )
        ):
            return None
        if (carrier_bm < TCGEN05_TWO_CTA_BLOCK_M or carrier_bn < 128) and not (
            env.settings.static_shapes and analysis.owns_every_write
        ):
            # Narrow carriers are admitted only when
            # ``analyze_tcgen05_grouped_worklist`` evaluates side-statement
            # branches at the narrow carrier tile (``static_shapes`` and
            # ``owns_every_write``).
            return None
        if (
            not tcgen05_runtime_n_ptx_compatible()
            and not analysis.seed_facts.device_split_sizes
        ):
            warn_tcgen05_runtime_n_ptx_fallback()
            return None
        return fact, analysis

    @staticmethod
    def _at_a_k_block_that_stands(
        analysis: Tcgen05GroupedWorklistAnalysis, configs: Iterable[Config]
    ) -> list[Config]:
        """The seeds of ``configs`` without those of a K block under
        which a statement beside the product runs for every row or
        column of a root tile: code generation refuses a worklist with
        such a K block, so no seed has one, in whichever list builds
        it. A kernel whose every K block that a worklist of it can
        have (in its K block size's reach, dividing its K extent) is
        such a one has no analysis
        (``analyze_tcgen05_grouped_worklist``), and is not seeded here."""
        return [
            config
            for config in configs
            if cast("list[int]", config.config["block_sizes"])[2]
            not in analysis.seed_facts.per_element_block_k
        ]

    @classmethod
    def _ranked_seeds(
        cls,
        env: CompileEnvironment,
        analysis: Tcgen05GroupedWorklistAnalysis,
        source_m_tiles: Sequence[int],
        reviewed_rows: tuple[tuple[int, int, int, int], ...] | None,
        *,
        offering_offset_pair: bool = False,
    ) -> tuple[list[Config], list[list[Config]]]:
        """The seeds that the families of ``source_m_tiles`` rank for the
        bind, and the families as they are ranked for its operands.

        The first of the ranked seeds is the one the bind's default is
        promoted from. A proven bind whose layout a worklist schedule reads
        (``worklist_schedule_reads_layout``) is ranked no candidate
        past its footprint (``_grouped_worklist_families_within_footprint``),
        so its ranking may be empty: the device group tables of a bind of
        some thousands of groups leave its families no ring."""
        from ...cute_mma import worklist_schedule_reads_layout

        spec = env.config_spec
        seed_facts = analysis.seed_facts
        at_a_k_block_that_stands = partial(cls._at_a_k_block_that_stands, analysis)
        reopened_scalar_pair = analysis.scalar_offset_pair and (
            offering_offset_pair or spec.tcgen05.grouped_offset_m_pair_reopened
        )
        keeps_plan = not (analysis.index_reach_proven or reopened_scalar_pair)
        reads_layout = worklist_schedule_reads_layout(
            env,
            analysis.metadata_tensor.dtype,
            host_worklist=not seed_facts.device_split_sizes,
        )
        families: list[list[Config]] = []
        target_policy = get_grouped_worklist_target_policy(
            None
            if seed_facts.device_split_sizes
            else _tcgen05_grouped_worklist_hardware_identity(env)
        )
        preferred_target_seed: Config | None = None
        for source_m_tile in source_m_tiles:
            # ``packed_m_hint`` remains the exact compiler fact. Seed selection
            # only needs a tile-wave estimate, so round this local ranking input
            # upward. Runtime/codegen validation never consumes the rounded value.
            ranking_quantum = (
                seed_facts.groups_hint * source_m_tile
                if seed_facts.device_split_sizes
                else source_m_tile
            )
            ranking_packed_m = (
                (seed_facts.packed_m_hint + ranking_quantum - 1) // ranking_quantum
            ) * ranking_quantum
            family, family_target_seed = _tcgen05_grouped_worklist_seed_family(
                groups=seed_facts.groups_hint,
                packed_m=ranking_packed_m,
                n=seed_facts.n_hint,
                k=seed_facts.k_hint,
                b_major=seed_facts.b_major,
                source_m_tile=source_m_tile,
                num_sm=spec.num_sm,
                target_policy=target_policy,
                worklist_rows=reviewed_rows,
            )
            if seed_facts.device_split_sizes:
                # Device split-size kernels derive group rows on device and are
                # supported only by the scheduler-mailbox family. Convert direct
                # seeds rather than dropping useful BK/reservation variants;
                # panel swizzles and CLC have no mailbox equivalent.
                mailbox_family: list[Config] = []
                for config in family:
                    values = dict(config.config)
                    l2_swizzle_size = values.get(
                        TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY,
                        1,
                    )
                    if values.get(
                        TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY
                    ) == Tcgen05PersistenceModel.CLC_PERSISTENT.value or (
                        type(l2_swizzle_size) is int and l2_swizzle_size > 1
                    ):
                        continue
                    values.pop(TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY, None)
                    mailbox_family.append(Config.from_dict(values))
                if source_m_tile == TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE:
                    # Consumer registers are seed-only. Keep the existing BK64
                    # mailbox witness inside the bounded family interleave.
                    mailbox_family.insert(
                        0,
                        _tcgen05_grouped_worklist_config(
                            source_m_tile, 64, 7, 240, runtime_direct=False
                        ),
                    )
                family = dedupe_configs(mailbox_family)
            # A K block that does not divide the K extent has no seed, and
            # neither has one under which a statement beside the product runs
            # for every row or column of a root tile: a family's bound is
            # spent on the seeds that stay.
            family = at_a_k_block_that_stands(
                config
                for config in family
                if seed_facts.k_hint
                % cast("list[int]", config.config["block_sizes"])[2]
                == 0
            )
            carrier_bm = spec._cute_tcgen05_config.grouped_carrier_bm
            carrier_bn = spec._cute_tcgen05_config.grouped_carrier_bn
            family = _with_grouped_worklist_carrier_bm(family, carrier_bm, carrier_bn)
            family = _filter_reachable_block_size_configs(spec, family)
            if family_target_seed is not None:
                family_target_seed = _with_grouped_worklist_carrier_bm(
                    [family_target_seed], carrier_bm, carrier_bn
                )[0]
            if (
                preferred_target_seed is None
                and family_target_seed is not None
                and family_target_seed in family
            ):
                preferred_target_seed = family_target_seed
            families.append(family)
        # No candidate is ranked whose ring needs more memory than the
        # device has beside this bind's destination and group tables. (The
        # seed builders of ``_seed_configs`` are given the capacity
        # themselves and read the families as they were; a kernel that
        # is not proven keeps the ranking it had, and so does a bind
        # whose layout no worklist schedule reads.)
        ranked_families: Sequence[Sequence[Config]] = families
        if not keeps_plan and reads_layout:
            ranked_families, preferred_target_seed = (
                _grouped_worklist_families_within_footprint(
                    spec, families, preferred_target_seed
                )
            )
        seeds = _bounded_grouped_worklist_seed_families(
            ranked_families,
            preferred_config=preferred_target_seed,
        )
        return seeds, families

    @classmethod
    def _seed_configs(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
    ) -> list[Config]:
        eligible = cls._eligible_inputs(env, device_ir)
        if eligible is None:
            return _tcgen05_grouped_prefix_adaptive_n_seeds(env.config_spec)
        fact, analysis = eligible
        spec = env.config_spec
        seed_facts = analysis.seed_facts
        carrier_bm = spec._cute_tcgen05_config.grouped_carrier_bm
        carrier_bn = spec._cute_tcgen05_config.grouped_carrier_bn
        at_a_k_block_that_stands = partial(cls._at_a_k_block_that_stands, analysis)
        if analysis.dual_b:
            from ...cute_mma import worklist_schedule_reads_layout

            dual_b_reads_layout = worklist_schedule_reads_layout(
                env,
                analysis.metadata_tensor.dtype,
                host_worklist=not seed_facts.device_split_sizes,
            )
            if not (
                dual_b_reads_layout
                and env.settings.static_shapes
                and analysis.owns_every_write
            ):
                spec._cute_tcgen05_config.grouped_worklist_seed_ranked = False
                return []
            dual_seeds = at_a_k_block_that_stands(
                _tcgen05_grouped_dual_b_seeds(
                    spec,
                    analysis,
                    capacity_bytes=target_facts.per_cta_smem_capacity_bytes(env.device),
                )
            )
            spec._cute_tcgen05_config.grouped_worklist_seed_ranked = bool(dual_seeds)
            return dual_seeds
        source_m_tiles, reviewed_rows = _tcgen05_grouped_worklist_source_analysis(
            env, analysis
        )
        if not source_m_tiles:
            return _tcgen05_grouped_prefix_adaptive_n_seeds(spec)
        # A bind whose root loop holds an effect beside the worklist's store
        # keeps the seeds it had and gets none of the families added below
        # them (the deepest rings, the plain M,N seeds, the flat warp seeds;
        # ``retire_idle`` needs the guarded-output proof, which such a bind
        # has not). The collective path decides about such a statement when
        # it generates the code: it keeps one over values uniform across the
        # tile and refuses one that reads per-element coordinates, under
        # every worklist config. The proofs here do not look at it, so what
        # is new is offered only where the worklist owns every effect of
        # its root loop and only to a kernel with static shapes
        # (``grouped_worklist_traced_strides_hold``).
        # A kernel that is not proven keeps the worklist plan it had
        # (``register_facts``): the seeds as they were listed for it, in
        # their order, with none withheld and none added, so that its
        # default and what compiling it gives stay what they were.
        # A bind whose layout no worklist schedule reads in the type of its
        # row indices (``worklist_schedule_reads_layout``: any layout under
        # unsigned row indices, for one) keeps the seeds it had as well,
        # each refused where it is compiled: a seed that is added below
        # would be refused the same way, so none is listed for it, and its
        # M,N seeds stay in the order they had.
        from ...cute_mma import _worklist_counts_fit_int32
        from ...cute_mma import worklist_schedule_reads_layout

        # A newly opened scalar-keyed pair is subject to the same operand
        # and footprint filters; the general proof still owns other additions.
        scalar_pair = (
            analysis.scalar_offset_pair and spec.tcgen05.grouped_offset_m_pair_reopened
        )
        keeps_plan = not (analysis.index_reach_proven or scalar_pair)
        a_producer_int32_layout_under_int64 = (
            (analysis.a_gather_required or analysis.a_prologue_required)
            and seed_facts.device_split_sizes
            and analysis.stores_own_tensor_apart_from_layout
            and _worklist_counts_fit_int32(
                seed_facts.groups_hint,
                seed_facts.packed_m_hint,
                seed_facts.n_hint,
                row_tile=128,
                column_tile=128,
            )
        )
        reads_layout = worklist_schedule_reads_layout(
            env,
            analysis.metadata_tensor.dtype,
            host_worklist=not seed_facts.device_split_sizes,
            stores_own_tensor=a_producer_int32_layout_under_int64,
            counts_fit_int32=a_producer_int32_layout_under_int64,
        )
        added = (
            analysis.owns_every_write
            and env.settings.static_shapes
            and analysis.index_reach_proven
            and reads_layout
        )
        seeds, families = cls._ranked_seeds(
            env, analysis, source_m_tiles, reviewed_rows
        )
        # (``should_promote``: the default is promoted from the seed that
        # leads this ranking, and from no seed of the builders below)
        spec._cute_tcgen05_config.grouped_worklist_seed_ranked = bool(seeds) or not any(
            families
        )
        # (where that displaces a default that would have been promoted,
        # ``should_promote`` says so, and the kernels of the bind state the
        # reach of its row indices: ``cute_mma.launch_index_reach``)
        spec._cute_tcgen05_config.grouped_worklist_default_refused = (
            analysis.sink_can_be_read
        )
        if seed_facts.device_split_sizes:
            seeds = dedupe_configs(
                [
                    *seeds,
                    *_tcgen05_grouped_output_ring_seeds(
                        [
                            *seeds,
                            *(config for family in families for config in family),
                        ],
                        group_count=seed_facts.groups_hint,
                        dtype_bytes=fact.lhs_dtype.itemsize,
                        output_dtype_bytes=(
                            analysis.output_dtype or fact.lhs_dtype
                        ).itemsize,
                        capacity_bytes=target_facts.per_cta_smem_capacity_bytes(
                            env.device
                        ),
                        output_staging=analysis.output_staging,
                    ),
                ]
            )
            # (the search choices that these seeds open go with the seeds that
            # stay)
            source128_seeds = at_a_k_block_that_stands(
                _tcgen05_grouped_source128_seeds(
                    spec,
                    groups=seed_facts.groups_hint,
                    n=seed_facts.n_hint,
                    k=seed_facts.k_hint,
                    b_major=seed_facts.b_major,
                    dtype_bytes=fact.lhs_dtype.itemsize,
                    output_dtype_bytes=(
                        analysis.output_dtype or fact.lhs_dtype
                    ).itemsize,
                    capacity_bytes=target_facts.per_cta_smem_capacity_bytes(env.device),
                    output_staging=analysis.output_staging,
                )
            )
            spec._cute_tcgen05_config.grouped_source128_search_enabled = bool(
                source128_seeds
            )
            seeds = dedupe_configs([*seeds, *source128_seeds])
            seeds = dedupe_configs(
                [
                    *seeds,
                    *_tcgen05_grouped_physical_k_seeds(
                        spec,
                        groups=seed_facts.groups_hint,
                        n=seed_facts.n_hint,
                        k=seed_facts.k_hint,
                        b_major=seed_facts.b_major,
                        dtype_bytes=fact.lhs_dtype.itemsize,
                        output_dtype_bytes=(
                            analysis.output_dtype or fact.lhs_dtype
                        ).itemsize,
                        capacity_bytes=target_facts.per_cta_smem_capacity_bytes(
                            env.device
                        ),
                        output_staging=analysis.output_staging,
                    ),
                ]
            )
            # Larger routed-row profiles need the same resource-checked
            # device pipelines as source128, including immutable K-major
            # weights. Append them after the established seed/default prefix.
            # Small-group MoE decode workloads (>= 16 experts, avg <= 16
            # rows/group) also seed compact 1-CTA source-16 and source-8
            # profiles to avoid padding short expert groups to 32 rows.
            device_tile_sources: list[int] = [
                TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT,
                TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE,
            ]
            if (
                not analysis.program
                and seed_facts.groups_hint >= 16
                and seed_facts.packed_m_hint <= seed_facts.groups_hint * 16
            ):
                device_tile_sources.extend((16, 8))
            for source_m_tile in device_tile_sources:
                seeds = dedupe_configs(
                    [
                        *seeds,
                        *_tcgen05_grouped_device_tile_seeds(
                            spec,
                            groups=seed_facts.groups_hint,
                            n=seed_facts.n_hint,
                            k=seed_facts.k_hint,
                            b_major=seed_facts.b_major,
                            dtype_bytes=fact.lhs_dtype.itemsize,
                            output_dtype_bytes=(
                                analysis.output_dtype or fact.lhs_dtype
                            ).itemsize,
                            capacity_bytes=target_facts.per_cta_smem_capacity_bytes(
                                env.device
                            ),
                            source_m_tile=source_m_tile,
                            output_staging=analysis.output_staging,
                        ),
                    ]
                )
        if (
            not seed_facts.device_split_sizes
            and not analysis.store_fits_fixed_descriptor
            and not keeps_plan
            and reads_layout
        ):
            # The fixed full-allocation descriptor of a host worklist maps a
            # compact D[M, N] of the operands' dtype, and the launcher
            # refuses any other at every launch: a bind whose destination is
            # known not to be one gets no seed that takes that descriptor
            # (and so no such default). A kernel that is not proven
            # keeps them: they compile as they did, the launcher refuses the
            # destination, and the default the kernel has without them is
            # the generic lowering's. A bind whose rows no worklist schedule
            # reads keeps them as well: no worklist config of it compiles,
            # on that descriptor or off it.
            seeds = [
                seed
                for seed in seeds
                if not _host_seed_takes_fixed_descriptor(
                    seed, n=seed_facts.n_hint, k=seed_facts.k_hint
                )
            ]
        if seed_facts.device_split_sizes and not keeps_plan and reads_layout:
            # A profile on an immutable input descriptor compiles for a
            # fresh or a guarded output alone, over a packed input inside
            # the planner's index domain: for any other bind its seeds are
            # refused at every compile, and are not listed. (A kernel that
            # is not proven keeps its list, and so does a bind whose layout
            # no worklist schedule reads: those seeds are refused where
            # they are compiled.)
            seeds = _nm_seeds_on_admitted_inputs(seeds, analysis)
        if seed_facts.device_split_sizes and added:
            # Appended after every established N,M seed, whose order and
            # default are unchanged: one deeper copy of each profile that
            # the bind is left with.
            seeds = dedupe_configs(
                [
                    *seeds,
                    *_tcgen05_grouped_deep_ring_seeds(
                        seeds,
                        group_count=seed_facts.groups_hint,
                        k=seed_facts.k_hint,
                        dtype_bytes=fact.lhs_dtype.itemsize,
                        output_dtype_bytes=(
                            analysis.output_dtype or fact.lhs_dtype
                        ).itemsize,
                        capacity_bytes=target_facts.per_cta_smem_capacity_bytes(
                            env.device
                        ),
                        output_staging=analysis.output_staging,
                    ),
                ]
            )
        if spec._cute_tcgen05_config.grouped_d_shift_search_enabled:
            shifted = []
            for seed in seeds:
                if seed.get(TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY) is True:
                    candidate = deepcopy(seed)
                    candidate.config[TCGEN05_GROUPED_D_SHIFT_CONFIG_KEY] = True
                    shifted.append(candidate)
            seeds = dedupe_configs([*seeds, *shifted])
        # (the launcher's host wrapper runs a matrix that the groups share on
        # the N,M route only: it refuses each M,N tile after its render; a
        # bind with an effect beside the worklist keeps the M,N seeds of the
        # fresh-output proof, the ones it had)
        if (
            seed_facts.device_split_sizes
            and (keeps_plan or not analysis.shared_rhs)
            and (added or spec._cute_tcgen05_config.grouped_d_shift_supported)
        ):
            seeds = dedupe_configs(
                [
                    *seeds,
                    *_tcgen05_grouped_mn_device_tile_seeds(
                        spec,
                        groups=seed_facts.groups_hint,
                        n=seed_facts.n_hint,
                        k=seed_facts.k_hint,
                        b_major=seed_facts.b_major,
                        dtype_bytes=fact.lhs_dtype.itemsize,
                        output_dtype_bytes=(
                            analysis.output_dtype or fact.lhs_dtype
                        ).itemsize,
                        capacity_bytes=target_facts.per_cta_smem_capacity_bytes(
                            env.device
                        ),
                        output_staging=analysis.output_staging,
                        # (a kernel without static shapes keeps the list
                        # it had, in its order)
                        rows=(
                            seed_facts.packed_m_hint
                            if env.settings.static_shapes
                            else None
                        ),
                        established=keeps_plan or not reads_layout,
                    ),
                ]
            )
        # Every list above builds its seeds from the K block choices: the
        # device-split lists, the shifted copies and the prefix recipes are
        # held here to what the families were held to. (The flat seeds
        # below are no worklists and are not asked.)
        seeds = at_a_k_block_that_stands(seeds)
        if seeds and added:
            # Keep the primary worklist schedule; add the inexpensive flat
            # alternatives before the larger native scheduling portfolio.
            seeds[1:1] = _small_grouped_warp_seeds(spec, analysis)
        seeds = dedupe_configs(
            [
                *seeds,
                *at_a_k_block_that_stands(
                    _tcgen05_grouped_prefix_adaptive_n_seeds(spec)
                ),
            ]
        )
        if analysis.row_placement:
            seeds = _tcgen05_grouped_placed_row_seeds(seeds)
        if analysis.program:
            seeds = _tcgen05_grouped_program_seeds(
                seeds,
                analysis.program_tiles,
                library_calls=analysis.program_library_calls,
                instructions=analysis.program_instructions,
                exclusive=analysis.program_exclusive,
            )
            # A program's seeds are the ones of the tiles its lanes hold,
            # whichever builder listed them. Its first fitting worklist stays
            # the promoted default even when a scalar config can exchange
            # the program's paired panels.
            state = spec._cute_tcgen05_config
            if keeps_plan:
                # A bind that keeps its plan lists the candidates of its
                # N,M families without judging their rings, ahead of the
                # device tiles that were priced. A candidate whose ring
                # takes more than its footprint is refused where it is
                # normalized or rendered, and would be the default: the
                # seeds within the footprint go first, in their order.
                seeds = sorted(
                    seeds,
                    key=lambda seed: smem.grouped_worklist_nm_ring_exceeds_footprint(
                        state, seed.config
                    ),
                )
            state.grouped_worklist_seed_ranked = bool(seeds)
        if analysis.a_gather_required or analysis.a_prologue_required:
            seeds = _tcgen05_grouped_a_gather_seeds(
                seeds,
                has_prologue=analysis.a_prologue_required,
                is_dual_b=analysis.dual_b,
                b_major=seed_facts.b_major,
                n_hint=seed_facts.n_hint,
                k_hint=seed_facts.k_hint,
                groups_hint=seed_facts.groups_hint,
                packed_m_hint=seed_facts.packed_m_hint,
                capacity_bytes=target_facts.per_cta_smem_capacity_bytes(env.device),
                nm_deep_ring_allowed=(
                    analysis.index_reach_proven
                    and analysis.owns_every_write
                    and env.settings.static_shapes
                    and not analysis.stores_unloaded_rows
                ),
                mn_full_allocation_supported=analysis.mn_full_allocation_supported,
                device_mn_swizzle_supported=(
                    spec._cute_tcgen05_config.grouped_device_mn_swizzle_supported
                    or spec._cute_tcgen05_config.grouped_program_mn_panel_supported
                    or spec._cute_tcgen05_config.grouped_named_mn_panel_supported
                ),
                state=spec._cute_tcgen05_config,
            )
        if (
            analysis.grouped_epilogue
            and not analysis.dual_b
            and not analysis.a_gather_required
            and not analysis.a_prologue_required
        ):
            cap_bytes = target_facts.per_cta_smem_capacity_bytes(env.device)
            out_bytes = (analysis.output_dtype or fact.lhs_dtype).itemsize
            epilogue_extra: list[Config] = []
            if not analysis.scatter_add:
                epilogue_extra.extend(
                    _tcgen05_grouped_epi32_seeds(
                        seeds,
                        group_count=seed_facts.groups_hint,
                        dtype_bytes=fact.lhs_dtype.itemsize,
                        output_dtype_bytes=out_bytes,
                        capacity_bytes=cap_bytes,
                        output_staging=analysis.output_staging,
                    )
                )
            epilogue_extra.extend(
                _tcgen05_grouped_epilogue_mn_seeds(
                    seeds,
                    group_count=seed_facts.groups_hint,
                    packed_m_hint=seed_facts.packed_m_hint,
                    n_hint=seed_facts.n_hint,
                    dtype_bytes=fact.lhs_dtype.itemsize,
                    output_dtype_bytes=out_bytes,
                    capacity_bytes=cap_bytes,
                    output_staging=analysis.output_staging,
                    mn_full_allocation_supported=analysis.mn_full_allocation_supported,
                )
            )
            seeds = dedupe_configs([*seeds, *epilogue_extra])
        if (
            seed_facts.device_split_sizes
            and not analysis.dual_b
            and not analysis.a_gather_required
            and not analysis.a_prologue_required
            and not analysis.scatter_add
        ):
            cap_bytes = target_facts.per_cta_smem_capacity_bytes(env.device)
            out_bytes = (analysis.output_dtype or fact.lhs_dtype).itemsize
            mn_clc_extra = _tcgen05_grouped_mn_epi32_ab6_clc_seeds(
                seeds,
                group_count=seed_facts.groups_hint,
                dtype_bytes=fact.lhs_dtype.itemsize,
                output_dtype_bytes=out_bytes,
                capacity_bytes=cap_bytes,
                output_staging=analysis.output_staging,
                mn_full_allocation_supported=analysis.mn_full_allocation_supported,
                device_mn_swizzle_supported=(
                    spec._cute_tcgen05_config.grouped_device_mn_swizzle_supported
                    or spec._cute_tcgen05_config.grouped_program_mn_panel_supported
                    or spec._cute_tcgen05_config.grouped_named_mn_panel_supported
                ),
            )
            if mn_clc_extra:
                seeds = (
                    dedupe_configs([seeds[0], *mn_clc_extra, *seeds[1:]])
                    if seeds
                    else dedupe_configs(mn_clc_extra)
                )
        # Behind the whole palette, every CTA-pair seed of it that admits two
        # pairs per cluster once more as that cluster (none where
        # ``grouped_column_lanes_supported`` is False, which holds the
        # carrier to 256x128): the seeds above keep their places and none
        # of them is built from a twin.
        column_lanes = _tcgen05_grouped_column_lane_seeds(spec, seeds)
        if column_lanes:
            seeds = dedupe_configs([*seeds, *column_lanes])
        return _with_grouped_worklist_carrier_bm(seeds, carrier_bm, carrier_bn)

    @classmethod
    def should_promote(cls, env: CompileEnvironment) -> bool:
        fact = _tcgen05_grouped_worklist_fact(env)
        state = env.config_spec._cute_tcgen05_config
        promoted = (
            (
                tcgen05_runtime_n_ptx_compatible()
                or state.grouped_device_worklist_supported
            )
            and fact is not None
            and fact.static_k is not None
            # The default is the seed that leads the ranking of the bind's
            # families. Where they rank none (each candidate is past its
            # footprint), the first seed listed is another builder's
            # witness, which was never a default: the bind keeps the one it
            # has without the worklist.
            and state.grouped_worklist_seed_ranked
            # A 128-row buffer whose row tile was reopened to the CTA pair
            # (``expose_grouped_offset_m_pair``) has the pair among its
            # seeds and keeps the default it has without them: a call
            # without autotuning runs the tile it ran, and a search reaches
            # the pair through its seeds.
            and not state.grouped_offset_m_pair_reopened
            and super().should_promote(env)
        )
        # A bind every grouped schedule of which is refused where it is
        # compiled (something is known against the output of a matrix
        # that its groups share) keeps the default it has without the
        # worklist, which compiles: a call without autotuning runs. Where
        # that takes the place of a worklist that would have been promoted,
        # the bind's launches are held to the reach of its row indices
        # (``cute_mma.launch_index_reach``); a bind for which no worklist
        # would have been promoted anyway (one of the conditions above
        # fails for it: a K extent that the fact holds as no number, say)
        # is launched as it was. The static-shapes setting does not decide
        # it: a kernel without static shapes that meets the conditions is
        # held as one with them is.
        state.grouped_worklist_default_displaced = bool(
            promoted and state.grouped_worklist_default_refused
        )
        return bool(promoted and not state.grouped_worklist_default_refused)

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        model = env.config_spec._cute_tcgen05_config
        return cls._eligible_inputs(env, device_ir) is not None or (
            model.grouped_prefix_adaptive_n_search_enabled
            # The recipes are proposed only with the bounded D shift.
            and model.grouped_d_shift_search_enabled
        )

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        configs = cls._seed_configs(env, device_ir)
        # The optional recipe adds live-search candidates, while the existing
        # promotion/default path keeps its established source and first seed.
        return next(
            (
                config
                for config in configs
                if config.get(TCGEN05_GROUPED_PREFIX_ADAPTIVE_N_CONFIG_KEY) is not True
            ),
            None,
        )

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config] | None:
        return cls._seed_configs(env, device_ir)


def sm107_grouped_offsets_seeds(
    env: CompileEnvironment, device_ir: DeviceIR
) -> list[Config]:
    """Rank one-CTA N,M worklists for plain BF16 GEMMs over device offsets.

    A rectangular grid visits every packed row for every group, including
    the masked-out rows. Use the device scheduler to walk just the active
    tiles. Do not read the offsets here: the same launch must handle a new
    distribution, including empty groups, on every graph replay.

    The physical K128 proof requires a fresh output and a closed, zero-seeded
    addmm loop over direct loads. Keep that eligibility proof for all
    schedules, including those that issue each K64 step separately.
    The first seed is the default when autotuning is off.
    """
    spec = env.config_spec
    state = spec.tcgen05
    if (
        spec.target_device_capability != (10, 7)
        # The planner refuses physical K128 under a forced universal or
        # warp MMA, where the generic default compiles.
        or not _tcgen05_mma_impl_allowed()
        or not state.grouped_ab_k_fusion_supported
        or not state.grouped_device_worklist_tma_provable
        or not state.grouped_device_worklist_supported
        or not state.grouped_worklist_index_reach_proven
        or not state.grouped_worklist_owns_every_write
        or state.grouped_offset_m_pair_reopened
        or not env.settings.static_shapes
        or env.settings.autotune_config_overrides
        or len(spec.matmul_facts) != 1
        or len(device_ir.root_ids) != 1
    ):
        return []
    fact = _tcgen05_grouped_worklist_fact(env)
    if (
        fact is None
        or fact.lhs_dtype != torch.bfloat16
        or fact.static_m is None
        or fact.static_m < 256
        or fact.static_n is None
        or fact.static_n <= 0
        or fact.static_n % 128
        or fact.static_k is None
        or fact.static_k <= 0
        or fact.static_k % 128
        or not all(
            _block_size_value_reachable(spec, i, n)
            for i, n in enumerate((256, 128, 64))
        )
    ):
        return []
    from ...cute_mma import _row_view_tensors_on_one_device
    from ...cute_mma import _worklist_counts_fit_int32
    from ...cute_mma import analyze_tcgen05_grouped_worklist
    from ...cute_mma import worklist_schedule_reads_layout

    analysis = analyze_tcgen05_grouped_worklist(env, device_ir, fact)
    if (
        analysis is None
        or analysis.device_layout_kind != "offsets"
        or analysis.metadata_tensor.dtype != torch.int32
        # The launch refuses a tensor on another device than the offsets,
        # the output included.
        or not _row_view_tensors_on_one_device(env, device_ir.host_function)
        or not analysis.metadata_tensor.is_contiguous()
        or analysis.metadata_tensor.numel() != analysis.seed_facts.groups_hint + 1
        or not worklist_schedule_reads_layout(env, analysis.metadata_tensor.dtype)
        or analysis.output_dtype != torch.bfloat16
        or not analysis.operands_compact
        or not analysis.immutable_inputs_proved
        or not analysis.stores_own_tensor_apart_from_layout
        or analysis.shared_rhs
        or analysis.operand_row_view
        or analysis.program
        or analysis.grouped_epilogue
        or analysis.a_gather_required
        or analysis.a_prologue_required
        or analysis.dual_b
        or analysis.row_placement
        or analysis.scatter_add
    ):
        return []
    hints = analysis.seed_facts
    if (
        hints.b_major != "k"
        or hints.groups_hint < 2
        or 64 in hints.per_element_block_k
        or not _worklist_counts_fit_int32(
            hints.groups_hint,
            fact.static_m,
            fact.static_n,
            row_tile=128,
            column_tile=128,
        )
    ):
        return []
    # At 16 or more K64 steps, prefer a deeper operand pipeline. Six
    # stages won across K=1024 to 8192 with both balanced and skewed
    # groups. Keep four stages when the deeper ring does not fit. At
    # K=512 there was no consistent gain over the fused pair.
    schedules = ((64, 6), (64, 4), (128, 2)) if fact.static_k >= 1024 else ((128, 2),)
    capacity = target_facts.per_cta_smem_capacity_bytes(env.device)
    seeds = []
    for block_k, stages in schedules:
        footprint = tcgen05_grouped_nm_seed_smem_bytes(
            groups=hints.groups_hint,
            source_m_tile=128,
            block_k=block_k,
            cluster_m=1,
            dtype_bytes=2,
            output_dtype_bytes=2,
            ab_stages=stages,
            output_staging=analysis.output_staging,
        )
        if footprint + TCGEN05_GROUPED_NM_SEED_SMEM_HEADROOM > capacity:
            continue
        seed = Config(
            block_sizes=[256, 128, 64],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=stages,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_num_epi_warps=4,
            tcgen05_grouped_mode="worklist_nm",
            tcgen05_grouped_worklist_source_m_tile=128,
        )
        if block_k == 128:
            seed.config[TCGEN05_GROUPED_AB_TILE_K_CONFIG_KEY] = block_k
        seeds.append(seed)
    return seeds


def grouped_row_union_carrier(
    env: CompileEnvironment, device_ir: DeviceIR
) -> Config | None:
    """One ordinary dense carrier, without grouped scheduler requirements.

    Input metadata only proposes the seed. Codegen repeats the complete
    semantic, allocation, typed-index and layout proof under shape guards.
    """
    spec = env.config_spec
    if not spec._cute_tcgen05_config.grouped_row_union_supported:
        return None
    fact = _tcgen05_grouped_worklist_structural_fact(env)
    if fact is None:
        return None
    from ...cute_mma import analyze_tcgen05_grouped_worklist

    analysis = analyze_tcgen05_grouped_worklist(env, device_ir, fact)
    if analysis is None or not analysis.dense_row_union_supported:
        return None
    hints = analysis.seed_facts
    if not row_union_index_domain(
        hints.groups_hint, hints.packed_m_hint, hints.n_hint, hints.k_hint
    ):
        return None
    blocks = facts._matmul_seed_block_sizes(spec.tcgen05, bm=128, bn=64, bk=128)
    if blocks is None:
        return None
    # The existing per-CTA budget excludes pipeline/barrier overhead. Only the
    # two ordinary BF16 A/B rings occupy bulk SMEM; output uses SIMT stores.
    if target_facts.per_cta_smem_budget_bytes(env.device) < 2 * (128 + 64) * 128 * 2:
        return None
    carrier = Config.from_dict(
        {
            "block_sizes": blocks,
            "loop_orders": _seq_config_list(spec.loop_orders, {}),
            "l2_groupings": _seq_config_list(
                spec.l2_groupings, {item.block_id: 1 for item in spec.l2_groupings}
            ),
            "pid_type": "persistent_interleaved",
            "tcgen05_cluster_m": 1,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 2,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
            "tcgen05_num_epi_warps": 4,
            "tcgen05_strategy": "role_local_monolithic",
            "tcgen05_persistence_model": "static_persistent",
        }
    )
    return carrier if _filter_reachable_block_size_configs(spec, [carrier]) else None


def grouped_row_union_cluster4_carrier(
    env: CompileEnvironment, device_ir: DeviceIR
) -> Config | None:
    """A coherent physical schedule, appended after the existing carriers."""
    return _grouped_row_union_physical_carrier(env, TRANSPOSED_SCHEDULE)


def grouped_row_union_paired_clc_carrier(
    env: CompileEnvironment, device_ir: DeviceIR
) -> Config | None:
    return _grouped_row_union_physical_carrier(env, PAIRED_CLC_SCHEDULE)


def _grouped_row_union_physical_carrier(
    env: CompileEnvironment, schedule: str
) -> Config | None:
    spec = env.config_spec
    if not facts.row_union_profile_supported(spec._cute_tcgen05_config, schedule):
        return None
    blocks = facts._matmul_seed_block_sizes(spec.tcgen05, bm=128, bn=64, bk=128)
    if blocks is None:
        return None
    carrier = Config.from_dict(
        {
            "block_sizes": blocks,
            "loop_orders": _seq_config_list(spec.loop_orders, {}),
            "l2_groupings": _seq_config_list(
                spec.l2_groupings, {item.block_id: 1 for item in spec.l2_groupings}
            ),
            "pid_type": "persistent_interleaved",
            "tcgen05_cluster_m": 1,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 2,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
            "tcgen05_num_epi_warps": 4,
            "tcgen05_strategy": "role_local_monolithic",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_grouped_dense_row_union": True,
            GROUPED_ROW_UNION_SCHEDULE_KEY: schedule,
        }
    )
    return carrier if _filter_reachable_block_size_configs(spec, [carrier]) else None


def _grouped_full_coverage_carrier(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    *,
    block_k: int = 64,
    source_m_tile: int = 32,
) -> Config | None:
    """One shared predicate for the optional domain and its coverage carrier."""
    spec = env.config_spec
    profile = next(
        (profile for profile in FULL_COVERAGE_PIPELINES if profile[0] == block_k), None
    )
    if profile is None:
        return None
    _, ab_stages, consumer_regs = profile
    if not full_coverage_pipeline_supported(
        block_k, ab_stages, consumer_regs, source_m_tile=source_m_tile
    ):
        return None
    if spec.target_device_capability != (10, 0):
        return None
    eligible = CuteTcgen05GroupedWorklistHeuristic._eligible_inputs(env, device_ir)
    if eligible is None:
        return None
    _fact, analysis = eligible
    hints = analysis.seed_facts
    if not analysis.full_coverage_supported or not full_coverage_index_domain(
        hints.groups_hint,
        hints.packed_m_hint,
        hints.n_hint,
        hints.k_hint,
        source_m_tile,
        128,
        block_k,
    ):
        return None
    if block_k == 128 and full_coverage_smem_upper_bound(
        hints.groups_hint, block_k, ab_stages, source_m_tile=source_m_tile
    ) > target_facts.per_cta_smem_capacity_bytes(env.device):
        return None
    carrier = _tcgen05_grouped_worklist_config(
        source_m_tile,
        block_k,
        ab_stages,
        consumer_regs,
        runtime_direct=False,
        l2_swizzle_size=1,
    )
    if block_k == 128:
        # Reuse the ordinary general worklist reservation lattice. This is a
        # coherent pipeline carrier, not a shape-specific scheduler selection.
        carrier.config[TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY] = (
            _tcgen05_grouped_scaled_reserved_sms(spec.num_sm, 32)
        )
    if not _filter_reachable_block_size_configs(spec, [carrier]):
        return None
    # TCGen role and AB-stage fields fully specify this carrier. The generic
    # warp/stage aliases are absent from its flat serializer; omit only those
    # redundant aliases from this new declaration, leaving legacy seeds intact.
    carrier.config.pop("num_stages")
    carrier.config.pop("num_warps")
    return carrier


def grouped_full_coverage_configs(
    env: CompileEnvironment, device_ir: DeviceIR, *, block_k: int = 64
) -> list[Config]:
    """Return independent carrier/witness configs for additive compiler coverage.

    The generic coverage facility owns population assembly and explicit override
    handling. These records never enter the capped legacy seed family. Hints
    restrict proposal generation only; final lowering rechecks guarded metadata.
    """
    if not env.config_spec._cute_tcgen05_config.grouped_full_coverage_eligible:
        return []
    carrier = _grouped_full_coverage_carrier(env, device_ir, block_k=block_k)
    if carrier is None:
        return []
    dense = Config.from_dict(
        deepcopy(carrier.config)
        | {
            TCGEN05_GROUPED_FULL_COVERAGE_CONFIG_KEY: TCGEN05_GROUPED_FULL_COVERAGE_DENSE
        }
    )
    return [carrier, dense]


class CuteTcgen05GroupedSource64Heuristic(AutotunerHeuristic):
    """Add one larger ONE tile without replacing existing grouped seeds."""

    name = "cute_tcgen05_grouped_source64"
    backend = "cute"
    priority = 57
    CACHE_SPECIALIZATION_FACTS = frozenset({"config_num_sm", "input_tensor_metadata"})

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return cls.get_seed_config(env, device_ir) is not None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        carrier = _grouped_full_coverage_carrier(
            env, device_ir, block_k=128, source_m_tile=64
        )
        if carrier is not None:
            carrier.config[TCGEN05_GROUPED_FULL_COVERAGE_CONFIG_KEY] = (
                TCGEN05_GROUPED_FULL_COVERAGE_DENSE_LOCAL
            )
        return carrier


class CuteTcgen05GroupedStaticCommonKHeuristic(AutotunerHeuristic):
    """Seed grouped-static configs for common K tails without partial TMA."""

    name = "cute_tcgen05_grouped_static_common_k"
    backend = "cute"
    priority = 26

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        from ...cute_mma import tcgen05_grouped_static_seed_has_common_k_proof

        fact = _tcgen05_grouped_static_common_k_fact(env)
        return (
            fact is not None
            and _tcgen05_grouped_seed_grid_is_valid(device_ir, fact)
            and tcgen05_grouped_static_seed_has_common_k_proof(env, device_ir, fact)
        )

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        fact = _tcgen05_grouped_static_common_k_fact(env)
        if fact is None:
            return None
        static_k = cast("int", fact.static_k)
        bk = _tcgen05_grouped_static_common_k_block_k(static_k)
        if bk is None:
            return None
        config = _tcgen05_grouped_seed_config(bk)
        if (
            static_k >= 3 * bk
            and static_k % bk == 0
            and smem.ab_stages_three_fits(
                env.config_spec.tcgen05,
                bm=128,
                bn=64,
                bk=bk,
                cluster_m=1,
            )
        ):
            config.config["tcgen05_ab_stages"] = 3
        return config


class CuteTcgen05GroupedDynamicBk64Heuristic(AutotunerHeuristic):
    """Seed the proven BK64 dynamic TensorMap grouped-static config.

    This is intentionally narrow: it only fires for one tcgen05 FP16/BF16
    rank-3 RHS grouped-NT matmul whose graph proves the exact per-group
    ``k_sizes[safe_group]`` mask on both A and grouped B operands. The dynamic
    TensorMap flag stays seed-only and is not exposed as a broad random-search
    knob.
    """

    name = "cute_tcgen05_grouped_dynamic_bk64"
    backend = "cute"
    priority = 27

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        from ...cute_mma import tcgen05_grouped_dynamic_bk64_seed_has_exact_k_proof

        fact = _tcgen05_grouped_dynamic_bk64_fact(env)
        return (
            fact is not None
            and _tcgen05_grouped_seed_grid_is_valid(device_ir, fact)
            and tcgen05_grouped_dynamic_bk64_seed_has_exact_k_proof(
                env,
                device_ir,
                fact,
            )
        )

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        fact = _tcgen05_grouped_dynamic_bk64_fact(env)
        if fact is None:
            return None
        config = _tcgen05_grouped_seed_config(64)
        config.config[TCGEN05_GROUPED_MODE_CONFIG_KEY] = TCGEN05_GROUPED_MODE_DYNAMIC
        config.config[TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY] = 3
        config.config["tcgen05_ab_stages"] = TCGEN05_GROUPED_DYNAMIC_AB4_STAGE
        return config


class CuteChunkRecurrenceHeuristic(AutotunerHeuristic):
    """Expose legal BT16 recurrence schedules and register caps."""

    name = "cute_chunk_recurrence"
    backend = "cute"
    priority = 3
    promote_seed_to_default = True
    PROMOTE_TARGETS = (("cuda", "sm100"), ("cuda", "sm103"))
    CACHE_SPECIALIZATION_FACTS = frozenset({"config_num_sm", "input_tensor_metadata"})

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        from ...chunk_recurrence import _select_sm100_dv_partitions
        from ...chunk_recurrence import detect_chunk_recurrence_search_geometry

        geometry = detect_chunk_recurrence_search_geometry(device_ir.graphs)
        capability = env.config_spec.target_device_capability
        if geometry is None or capability is None or capability[0] != 10:
            return frozenset()
        preferred = _select_sm100_dv_partitions(
            total_chunks=geometry.total_chunks,
            sequences=geometry.sequences,
            heads=geometry.heads,
            num_sm=env.config_spec.num_sm,
        )
        enable_cute_chunk_recurrence_search(
            env.config_spec, preferred_partitions=preferred
        )
        return cls.CACHE_SPECIALIZATION_FACTS

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return (
            env.config_spec.cute_chunk_recurrence_dv_partitions is not None
            and env.config_spec.cute_chunk_recurrence_register_cap is not None
        )

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config] | None:
        fragment = env.config_spec.cute_chunk_recurrence_dv_partitions
        register_cap_fragment = env.config_spec.cute_chunk_recurrence_register_cap
        if fragment is None or register_cap_fragment is None:
            return None
        register_caps = (
            72,
            *(
                cap
                for cap in register_cap_fragment.choices
                if cap is not None and cap != 72
            ),
            *((None,) if None in register_cap_fragment.choices else ()),
        )
        return [
            Config.from_dict(
                {
                    CUTE_CHUNK_RECURRENCE_DV_PARTITIONS_KEY: partitions,
                    CUTE_CHUNK_RECURRENCE_REGISTER_CAP_KEY: register_cap,
                }
            )
            for partitions in fragment.choices
            for register_cap in register_caps
            if _cute_chunk_recurrence_config_is_safe(partitions, register_cap)
        ]

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None


class CuteGdnRecurrenceHeuristic(AutotunerHeuristic):
    """Seed the tcgen05 schedule of the gated-delta-rule chunk recurrence.

    The whole-root ``gdn_recurrence`` planner fires only for the dstate tiles
    its geometry admits (a 128-row TMEM tile, replicated for narrower tiles),
    so the seeds pin
    ``block_sizes`` to the preferred tile and its half to make sure the
    autotuner measures the tensor-core path.  The TMA ring depth and the
    epilogue warp count are real trade-offs and stay searchable knobs: the
    depth domain is the union over every tile the planner lowers, including
    the wider tiles the ``block_sizes`` search reaches for a non-power-of-two
    dstate, and ``normalize`` re-validates it per tile.  Every seed is legal
    as written, and no searched config reaches codegen with a depth its tile
    cannot hold.  The dstate tile's own floor is raised to the smallest
    admitted tile: the SM100 dot minimum leaves it at one row, and no lowering
    of this kernel compiles a narrower tile, so the autotuner must not sample
    one.
    """

    name = "cute_gdn_recurrence"
    backend = "cute"
    priority = 4
    promote_seed_to_default = True
    PROMOTE_TARGETS = (("cuda", "sm100"), ("cuda", "sm103"))
    CACHE_SPECIALIZATION_FACTS = frozenset({"input_tensor_metadata"})

    @classmethod
    def _geometry(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> GdnRecurrenceGeometry | None:
        from ...gdn_recurrence import detect_gdn_recurrence_search_geometry

        host_function = device_ir.host_function
        if host_function is None:
            return None
        with host_function:
            return detect_gdn_recurrence_search_geometry(
                device_ir.graphs, env.config_spec.target_device_capability
            )

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        from ...gdn_recurrence import gdn_recurrence_mma_m_choices_by_tile
        from ...gdn_recurrence import gdn_recurrence_stage_choices_by_tile
        from ...gdn_recurrence import gdn_recurrence_token_group_choices_by_tile
        from ...gdn_recurrence_geometry import GDN_ADMITTED_BLOCK_V
        from ...gdn_recurrence_geometry import gdn_epilogue_warp_choices

        geometry = cls._geometry(env, device_ir)
        if geometry is None:
            return frozenset()
        # Both dots of this kernel need a 16-row dstate tile in every lowering
        # (tensor-core or SIMT), but the SM100 dot minimum leaves the tile's
        # spec at one row: raise the hard floor so no sampled config can fail.
        env.config_spec.block_sizes.block_id_lookup(geometry.value_block_id).update_min(
            GDN_ADMITTED_BLOCK_V[-1]
        )
        enable_cute_gdn_recurrence_search(
            env.config_spec,
            value_block_id=geometry.value_block_id,
            stage_choices_by_tile=gdn_recurrence_stage_choices_by_tile(geometry),
            epilogue_warp_choices=gdn_epilogue_warp_choices(
                geometry.chunk, geometry.dhead
            ),
            mma_m_choices_by_tile=gdn_recurrence_mma_m_choices_by_tile(geometry),
            token_group_choices_by_tile=gdn_recurrence_token_group_choices_by_tile(
                geometry
            ),
        )
        return cls.CACHE_SPECIALIZATION_FACTS

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return (
            env.config_spec.cute_gdn_recurrence_stages is not None
            and env.config_spec.cute_gdn_recurrence_epilogue_warps is not None
            and env.config_spec.cute_gdn_recurrence_token_groups is not None
            and env.config_spec.cute_gdn_recurrence_mma_m is not None
        )

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config] | None:
        from ...gdn_recurrence import gdn_recurrence_warp_choices
        from ...gdn_recurrence import gdn_seed_block_sizes
        from ...gdn_recurrence_geometry import gdn_mma_m_choices
        from ...gdn_recurrence_geometry import gdn_stage_choices
        from ...gdn_recurrence_geometry import gdn_token_group_choices

        spec = env.config_spec
        if (
            spec.cute_gdn_recurrence_stages is None
            or spec.cute_gdn_recurrence_epilogue_warps is None
            or spec.cute_gdn_recurrence_token_groups is None
            or spec.cute_gdn_recurrence_mma_m is None
        ):
            return None
        geometry = cls._geometry(env, device_ir)
        if geometry is None:
            return None
        # The seed pins the whole block_sizes list, so it is only sound when
        # the dstate tile is the sole tunable tile of the kernel.
        if spec.block_sizes.valid_block_ids() != [geometry.value_block_id]:
            return None
        seeds: list[Config] = []
        # Seed the preferred dstate tile and its half; the remaining admitted
        # tiles stay reachable through the ordinary block_sizes search.  Each
        # seed carries the preferred tcgen05 M of its tile and warps (M = 64
        # for tiles of at most 64 rows) and that M's preferred depths.
        for block_v in gdn_seed_block_sizes(geometry):
            for warps in gdn_recurrence_warp_choices(geometry, block_v):
                mma_m = gdn_mma_m_choices(
                    geometry.chunk, geometry.dhead, block_v, warps
                )[0]
                stage_choices = gdn_stage_choices(
                    geometry.chunk, geometry.dhead, block_v, mma_m
                )
                for stages in stage_choices[:2]:
                    seeds.append(
                        Config.from_dict(
                            {
                                "block_sizes": [block_v],
                                CUTE_GDN_RECURRENCE_STAGES_KEY: stages,
                                CUTE_GDN_RECURRENCE_EPILOGUE_WARPS_KEY: warps,
                                CUTE_GDN_RECURRENCE_TOKEN_GROUPS_KEY: (
                                    gdn_token_group_choices(
                                        geometry.chunk, block_v, warps, mma_m
                                    )[0]
                                ),
                                CUTE_GDN_RECURRENCE_MMA_M_KEY: mma_m,
                            }
                        )
                    )
        return seeds or None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None


class CuteTopKHeuristic(AutotunerHeuristic):
    """Seed subgroup geometry from bounded per-lane selection fragments."""

    name = "cute_topk"
    backend = "cute"
    priority = 9

    @staticmethod
    def _supports_float32_bit_keys(dtype: torch.dtype, n: int) -> bool:
        if dtype not in (torch.float16, torch.bfloat16):
            return False
        index_bits = (n - 1).bit_length()
        index_mask = (1 << index_bits) - 1
        min_key = -(32767 << index_bits)
        max_key = (32767 << index_bits) | index_mask
        # Match the emitter's biased-key proof: real keys are positive normal
        # finite Float32 values, leaving zero below every real key for padding.
        return 0x40000000 + min_key >= 0x00800000 and 0x40000000 + max_key <= 0x7F7FFFFF

    @staticmethod
    def _is_of_integers(plan: CuteTopKPlan) -> bool:
        """Whether ``integer_selection_fits`` bounded the match."""
        dtypes = {plan.selection_dtype, plan.x.dtype}
        return not dtypes.isdisjoint(INTEGER_SELECTION_DTYPES)

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        from ....runtime_tensor_guards import register_tensor_alias_specializations
        from ...selection.topk import match_topk_root
        from ...selection.topk import topk_tensors_are_proven_disjoint

        host_function = device_ir.host_function
        if host_function is None or len(device_ir.root_ids) != 1:
            return frozenset()
        with host_function:
            plan = match_topk_root(
                device_ir.graphs,
                noncanonical_block_ids=device_ir.noncanonical_task_origin_block_ids,
            )
            # The structural match precedes real-argument availability. Wait
            # until binding can prove disjoint storage before freezing generic
            # tiling; the registered alias classifier guards bound-cache reuse.
            if plan is not None:
                # Singleton top-k has no reduction dimension, so the reduction
                # registration pass may not have installed its alias facts.
                register_tensor_alias_specializations(env)
                if topk_tensors_are_proven_disjoint(plan, env, allow_unbound=True):
                    enable_cute_topk_search(env.config_spec, plan.selection_dtype)
                    if cls._is_of_integers(plan):
                        # The bound of the match, which is for the default count.
                        choices = env.config_spec.cute_topk_choices
                        lanes = tuple(
                            count
                            for count in choices["cute_topk_lanes_per_row"]
                            if integer_selection_fits(
                                plan.n, plan.k, cast("int", count)
                            )
                        )
                        env.config_spec.cute_topk_choices = {
                            **choices,
                            "cute_topk_lanes_per_row": lanes,
                        }
                    env.config_spec.cute_topk_coarse_keys_available = (
                        plan.selection_dtype == torch.float32
                        and 1 < plan.n <= (1 << 23)
                        and (1 << (plan.k - 1).bit_length()) <= plan.n
                    )
        return frozenset()

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return env.config_spec.cute_topk_search_enabled

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config] | None:
        from ...selection.topk import match_topk_root
        from ...selection.topk import topk_tensors_are_proven_disjoint

        host_function = device_ir.host_function
        if host_function is None or len(device_ir.root_ids) != 1:
            return None
        with host_function:
            plan = match_topk_root(
                device_ir.graphs,
                noncanonical_block_ids=device_ir.noncanonical_task_origin_block_ids,
            )
            # A structural candidate can still fail the final runtime alias
            # proof. Do not seed its specialized schedule without that proof.
            # (The seeds are made before the facts of the arguments are bound.  For
            # the rows whose counts of lanes are limited, the live storage says the
            # same, as in ``register_facts``.)
            if plan is None or not topk_tensors_are_proven_disjoint(
                plan, env, allow_unbound=cls._is_of_integers(plan)
            ):
                return None
        full_precision = plan.selection_dtype in FULL_PRECISION_DTYPES
        integer_key = "int64" if full_precision else "int32"
        padded_k = 1 << (plan.k - 1).bit_length()
        lane_choices = [
            cast("int", count)
            for count in env.config_spec.cute_topk_choices["cute_topk_lanes_per_row"]
        ]

        def offered(configs: list[Config]) -> list[Config]:
            """``configs`` with the next count of lanes that the search has."""
            for config in configs:
                lanes = cast("int", config.config["cute_topk_lanes_per_row"])
                fitted = min(count for count in lane_choices if count >= lanes)
                rows = cast("int", config.config["cute_topk_rows_per_block"])
                config.config.update(
                    cute_topk_lanes_per_row=fitted,
                    cute_topk_rows_per_block=max(1, rows * lanes // fitted),
                )
            return configs

        seeds = []
        small_row_seed = None
        per_warp_lane = (plan.n + 31) // 32
        if (
            env.block_sizes[plan.row_block_id].size_hint() <= 8
            and plan.n >= 32
            and per_warp_lane <= 32
        ):
            # A warp per row exposes parallelism when only a few rows exist.
            # Bound the per-lane register footprint and append this hint after
            # every existing family; ordinary defaults and their order stay put.
            small_row_seed = env.config_spec.default_config()
            small_row_seed.config.update(
                cute_topk_lanes_per_row=32,
                cute_topk_rows_per_block=1,
                cute_topk_vector_width=min(4, 1 << (per_warp_lane.bit_length() - 1)),
                cute_topk_output_vector_width=1,
                cute_topk_value_mode="decode",
                cute_topk_key_dtype=integer_key,
                cute_topk_rank_mode="ordinal",
                cute_topk_selection_layout="distributed",
                cute_topk_sort_network="compact_pruned",
                cute_topk_merge_schedule="balanced",
            )
        # Retain the original register-pressure and occupancy candidates. All
        # seeds are search hints, not promoted defaults.
        for target, threads, value_mode, rank_mode, layout in (
            (32, 128, "decode", "ordinal", "replicated"),
            (64, 128, "decode", "signed", "replicated"),
            (128, 64, "gather", "signed", "replicated"),
            (32, 64, "decode", "ordinal", "distributed"),
        ):
            elements_per_lane = max(padded_k, target)
            required_lanes = (plan.n + elements_per_lane - 1) // elements_per_lane
            lanes = min(32, padded_k, 1 << (required_lanes - 1).bit_length())
            config = env.config_spec.default_config()
            config.config.update(
                cute_topk_lanes_per_row=lanes,
                cute_topk_rows_per_block=threads // lanes,
                cute_topk_vector_width=8,
                cute_topk_output_vector_width=4,
                cute_topk_value_mode=value_mode,
                cute_topk_key_dtype=integer_key,
                cute_topk_rank_mode=rank_mode,
                cute_topk_selection_layout=layout,
            )
            seeds.append(config)

        # Growing distributed fragments need not contain K keys in every lane.
        # Native floating-point comparisons provide a complementary replicated
        # schedule; their precision guard can fall back to integer keys.
        for target, layout, key_dtype in (
            (8, "distributed", "int32"),
            (16, "distributed", "int32"),
            (32, "replicated", "float32_native"),
            (64, "replicated", "float32_native"),
        ):
            distributed = layout == "distributed"
            elements_per_lane = target if distributed else max(padded_k, target)
            required_lanes = (plan.n + elements_per_lane - 1) // elements_per_lane
            lanes = min(
                32,
                32 if distributed else padded_k,
                1 << (required_lanes - 1).bit_length(),
            )
            per_lane = (plan.n + lanes - 1) // lanes
            input_vector = min(8, 1 << (per_lane.bit_length() - 1))
            config = env.config_spec.default_config()
            config.config.update(
                cute_topk_lanes_per_row=lanes,
                cute_topk_rows_per_block=128 // lanes,
                cute_topk_vector_width=input_vector,
                cute_topk_output_vector_width=4,
                cute_topk_value_mode="decode",
                cute_topk_key_dtype=integer_key if full_precision else key_dtype,
                cute_topk_rank_mode="ordinal",
                cute_topk_selection_layout=layout,
                cute_topk_sort_network="compact_pruned",
            )
            seeds.append(config)
        if full_precision:
            # Couple exact coarse-key recovery with value gathering at two bounded
            # register budgets. The existing full-precision seeds stay first.
            if env.config_spec.cute_topk_coarse_keys_available:
                for register_target in (16, 32):
                    required_lanes = (plan.n + register_target - 1) // register_target
                    lanes = min(32, 1 << (required_lanes - 1).bit_length())
                    per_lane = (plan.n + lanes - 1) // lanes
                    rows = 64 // lanes
                    if per_lane > register_target or (
                        rows
                        not in env.config_spec.cute_topk_choices[
                            "cute_topk_rows_per_block"
                        ]
                    ):
                        continue
                    config = env.config_spec.default_config()
                    config.config.update(
                        cute_topk_lanes_per_row=lanes,
                        cute_topk_rows_per_block=rows,
                        cute_topk_vector_width=min(8, 1 << (per_lane.bit_length() - 1)),
                        cute_topk_output_vector_width=1,
                        cute_topk_value_mode="gather",
                        cute_topk_key_dtype="int64",
                        cute_topk_rank_mode="ordinal",
                        cute_topk_selection_layout="distributed",
                        cute_topk_sort_network="compact_pruned",
                        cute_topk_key_encoder="dsl",
                        cute_topk_defer_value_gathers=False,
                        cute_topk_merge_schedule="sequential",
                        cute_topk_coarse_keys=True,
                        cute_topk_key_recovery="packed",
                    )
                    seeds.append(config)
            if small_row_seed is not None:
                seeds.append(small_row_seed)
            if plan.selection_dtype in INTEGER_SELECTION_DTYPES:
                for config in seeds:
                    # One form of the choices that a rank decides.
                    config.config.update(
                        (key, values[0])
                        for key, values in env.config_spec.cute_topk_choices.items()
                        if len(values) == 1
                    )
            return dedupe_configs(offered(seeds))
        # Replicated ordinal decoding can avoid irregular value gathers. Add
        # all encoder implementations at two bounded register-fragment sizes;
        # these remain unpromoted search hints with the ordinary merge default.
        for target in (32, 64):
            elements_per_lane = max(padded_k, target)
            required_lanes = (plan.n + elements_per_lane - 1) // elements_per_lane
            lanes = min(32, padded_k, 1 << (required_lanes - 1).bit_length())
            for encoder in ("dsl", "asm", "paired"):
                config = env.config_spec.default_config()
                config.config.update(
                    cute_topk_lanes_per_row=lanes,
                    cute_topk_rows_per_block=128 // lanes,
                    cute_topk_vector_width=8,
                    cute_topk_output_vector_width=4,
                    cute_topk_value_mode="decode",
                    cute_topk_key_dtype=integer_key,
                    cute_topk_rank_mode="ordinal",
                    cute_topk_selection_layout="replicated",
                    cute_topk_sort_network="compact_pruned",
                    cute_topk_key_encoder=encoder,
                    cute_topk_defer_value_gathers=True,
                )
                seeds.append(config)
        # Complement the existing integer/replicated hints with a bounded
        # distributed floating-key family at two occupancy budgets. Keep the
        # original seed order and promoted/default configuration unchanged.
        if cls._supports_float32_bit_keys(plan.selection_dtype, plan.n):
            for register_target in (32, 64):
                required_lanes = (plan.n + register_target - 1) // register_target
                lanes = min(32, 1 << (required_lanes - 1).bit_length())
                per_lane = (plan.n + lanes - 1) // lanes
                if per_lane > register_target:
                    continue
                input_vector = min(4, 1 << (per_lane.bit_length() - 1))
                output_vector = min(4, max(1, padded_k // lanes))
                for threads in (128, 256):
                    rows = threads // lanes
                    if (
                        rows
                        not in env.config_spec.cute_topk_choices[
                            "cute_topk_rows_per_block"
                        ]
                    ):
                        continue
                    config = env.config_spec.default_config()
                    config.config.update(
                        cute_topk_lanes_per_row=lanes,
                        cute_topk_rows_per_block=rows,
                        cute_topk_vector_width=input_vector,
                        cute_topk_output_vector_width=output_vector,
                        cute_topk_value_mode="decode",
                        cute_topk_key_dtype="float32_bits",
                        cute_topk_rank_mode="ordinal",
                        cute_topk_selection_layout="distributed",
                        cute_topk_sort_network="batcher",
                        cute_topk_key_encoder="paired",
                        cute_topk_defer_value_gathers=False,
                        cute_topk_merge_schedule="sequential",
                    )
                    seeds.append(config)
        # Keep scalar single-warp hints before paired-store two-warp hints.
        if plan.selection_dtype in (torch.float16, torch.bfloat16):
            for threads, output_width in ((32, 1), (64, 2)):
                for register_target in (32, 64):
                    required_lanes = (plan.n + register_target - 1) // register_target
                    lanes = min(32, 1 << (required_lanes - 1).bit_length())
                    per_lane = (plan.n + lanes - 1) // lanes
                    if per_lane > register_target:
                        continue
                    rows = threads // lanes
                    if (
                        rows
                        not in env.config_spec.cute_topk_choices[
                            "cute_topk_rows_per_block"
                        ]
                    ):
                        continue
                    config = env.config_spec.default_config()
                    config.config.update(
                        cute_topk_lanes_per_row=lanes,
                        cute_topk_rows_per_block=rows,
                        cute_topk_vector_width=min(8, 1 << (per_lane.bit_length() - 1)),
                        cute_topk_output_vector_width=min(
                            output_width, max(1, padded_k // lanes)
                        ),
                        cute_topk_value_mode="decode",
                        cute_topk_key_dtype="int32",
                        cute_topk_rank_mode="ordinal",
                        cute_topk_selection_layout="distributed",
                        cute_topk_sort_network="compact_pruned",
                        cute_topk_key_encoder="paired",
                        cute_topk_defer_value_gathers=False,
                        cute_topk_merge_schedule="balanced",
                    )
                    seeds.append(config)
            # Scalar stores complement the vector-output hints at the existing
            # register budgets and multi-warp occupancies. Keep these integer
            # schedules after the original seeds; they do not change defaults.
            for register_target in (32, 64):
                required_lanes = (plan.n + register_target - 1) // register_target
                lanes = min(32, 1 << (required_lanes - 1).bit_length())
                per_lane = (plan.n + lanes - 1) // lanes
                if per_lane > register_target:
                    continue
                for threads in (128, 256):
                    rows = threads // lanes
                    if (
                        rows
                        not in env.config_spec.cute_topk_choices[
                            "cute_topk_rows_per_block"
                        ]
                    ):
                        continue
                    config = env.config_spec.default_config()
                    config.config.update(
                        cute_topk_lanes_per_row=lanes,
                        cute_topk_rows_per_block=rows,
                        cute_topk_vector_width=min(4, 1 << (per_lane.bit_length() - 1)),
                        cute_topk_output_vector_width=1,
                        cute_topk_value_mode="decode",
                        cute_topk_key_dtype="int32",
                        cute_topk_rank_mode="ordinal",
                        cute_topk_selection_layout="distributed",
                        cute_topk_sort_network="batcher",
                        cute_topk_key_encoder="paired",
                        cute_topk_defer_value_gathers=False,
                        cute_topk_merge_schedule="sequential",
                    )
                    seeds.append(config)
            # Couple a larger distributed fragment with scalar output and the
            # compact balanced network. Keep all earlier search hints first.
            register_target = 128
            required_lanes = (plan.n + register_target - 1) // register_target
            lanes = min(32, 1 << (required_lanes - 1).bit_length())
            per_lane = (plan.n + lanes - 1) // lanes
            rows = 128 // lanes
            if 64 < per_lane <= register_target and (
                rows in env.config_spec.cute_topk_choices["cute_topk_rows_per_block"]
            ):
                config = env.config_spec.default_config()
                config.config.update(
                    cute_topk_lanes_per_row=lanes,
                    cute_topk_rows_per_block=rows,
                    cute_topk_vector_width=8,
                    cute_topk_output_vector_width=1,
                    cute_topk_value_mode="decode",
                    cute_topk_key_dtype="int32",
                    cute_topk_rank_mode="ordinal",
                    cute_topk_selection_layout="distributed",
                    cute_topk_sort_network="compact_pruned",
                    cute_topk_key_encoder="paired",
                    cute_topk_defer_value_gathers=False,
                    cute_topk_merge_schedule="balanced",
                )
                seeds.append(config)
        if small_row_seed is not None:
            seeds.append(small_row_seed)
        return dedupe_configs(offered(seeds))

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None


class CuteChunkPrepareHeuristic(AutotunerHeuristic):
    """Expose exact BT16 prepare schedules with a geometry-derived seed."""

    name = "cute_chunk_prepare"
    backend = "cute"
    priority = 7
    promote_seed_to_default = True
    PROMOTE_TARGETS = (("cuda", "sm100"), ("cuda", "sm103"))
    CACHE_SPECIALIZATION_FACTS = frozenset({"config_num_sm", "input_tensor_metadata"})

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        from ...chunk_prepare import preferred_chunk_prepare_schedule

        capability = env.config_spec.target_device_capability
        host_function = device_ir.host_function
        if capability is None or capability[0] != 10 or host_function is None:
            return frozenset()
        with host_function:
            preferred_schedule = preferred_chunk_prepare_schedule(
                device_ir.graphs,
                env=env,
                num_sm=env.config_spec.num_sm,
            )
        if preferred_schedule is None:
            return frozenset()
        enable_cute_chunk_prepare_schedule_search(
            env.config_spec, preferred_schedule=preferred_schedule
        )
        return cls.CACHE_SPECIALIZATION_FACTS

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return env.config_spec.cute_chunk_prepare_schedule is not None

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config] | None:
        fragment = env.config_spec.cute_chunk_prepare_schedule
        if fragment is None:
            return None
        return [
            Config.from_dict({CUTE_CHUNK_PREPARE_SCHEDULE_KEY: schedule})
            for schedule in fragment.choices
        ]

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None


class CuteFlashAttentionHeuristic(AutotunerHeuristic):
    """Seed ``block_sizes=[1, 128, 128]`` for detected flash attention.

    When ``HELION_CUTE_FLASH`` is on (the default), a dense online-softmax
    attention kernel at [tile_b=1, tile_m=128, tile_n=128], FP16/BF16, head_dim
    in {64, 128} lowers to the fused tcgen05 flash path
    (``cute_flash.codegen_attention_flash``) -- orders of magnitude faster than
    the scalar fallback. The flash detector fires at EXACTLY 128x128 tiles, so
    unless that config is in the autotuner population the fast path is never
    measured. This seed puts it in generation 0; the search still owns every
    other knob and benchmarks the seed against the rest, dropping it if the
    accuracy/compile check ever fails.
    """

    name = "cute_flash_attention"
    backend = "cute"
    priority = 10

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return env.config_spec.cute_flash_search_enabled

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config] | None:
        spec = env.config_spec
        if not spec.cute_flash_search_enabled:
            return None
        # The spec owns the one seed builder; this ranked list must equal the
        # flash part of ``spec.autotune_seed_configs()`` fact for fact.
        seeds = cute_flash_seed_configs(spec)
        if seeds:
            # Slow but valid flash seeds can exceed the normal subprocess
            # timing window. Retry once with three measured launches so a
            # transient timeout does not remove a structural family.
            spec.compiler_seed_timeout_retry_repetitions = 3
        return seeds

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None


class CuteFlashGatedAttentionHeuristic(AutotunerHeuristic):
    """Seed the fused tile shape for detected gated (softmax-free) attention.

    The gated tcgen05 body (``cute_flash_gated``) fires only at 128x128 tiles,
    which ``enable_cute_flash_gated_search`` pins; the seeds put every legal
    K/V TMA ring depth into generation zero so the fused family is measured
    against the rest of the search.
    """

    name = "cute_flash_gated_attention"
    backend = "cute"
    priority = 11

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return env.config_spec.cute_flash_gated_search_enabled

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config] | None:
        seeds = cute_flash_gated_seed_configs(env.config_spec)
        return seeds or None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None


class CuteTcgen05ThreadLocalEpilogueHeuristic(AutotunerHeuristic):
    """Seed the one-CTA tile used by tcgen05 thread-local epilogues.

    The structural region analysis only decides whether this seed is useful.
    The exhaustive, per-config ownership proof remains authoritative for
    codegen, so planting the seed does not widen the accepted kernel surface.
    """

    name = "cute_tcgen05_thread_local_epilogue"
    backend = "cute"
    priority = 28
    promote_seed_to_default = True

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        seed = cls.get_seed_config(env, device_ir)
        if seed is None:
            return []
        return [seed]

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        from ...cute_mma import tcgen05_fragment_epilogue_has_unique_anchor
        from ...cute_mma import tcgen05_fragment_epilogue_present

        spec = env.config_spec
        return (
            spec.tcgen05.search_enabled
            and TCGEN05_TWO_CTA_SEED_PID_TYPE in spec.allowed_pid_types
            and tcgen05_fragment_epilogue_present(device_ir.graphs)
            and tcgen05_fragment_epilogue_has_unique_anchor(
                device_ir.graphs,
                device_ir=device_ir,
            )
        )

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        spec = env.config_spec
        fragments = facts._matmul_block_fragments(spec.tcgen05)
        if fragments is None:
            return None
        bm_fragment, bn_fragment, bk_fragment = fragments

        def select(fragment: BlockSizeFragment, choices: tuple[int, ...]) -> int | None:
            return next(
                (value for value in choices if fragment.low <= value <= fragment.high),
                None,
            )

        bm = select(bm_fragment, (128,))
        bn = select(bn_fragment, (128, 64))
        bk = select(bk_fragment, (128, 64, 32, 16))
        if bm is None or bn is None or bk is None:
            return None
        block_sizes = facts._matmul_seed_block_sizes(
            spec.tcgen05,
            bm=bm,
            bn=bn,
            bk=bk,
        )
        if block_sizes is None:
            return None
        from ...cute_mma import tcgen05_fragment_epilogue_masked

        seed = Config(
            block_sizes=block_sizes,
            num_stages=2,
            num_warps=8,
            pid_type=TCGEN05_TWO_CTA_SEED_PID_TYPE,
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=2,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_num_epi_warps=4,
        )
        if tcgen05_fragment_epilogue_masked(device_ir.graphs):
            # A row-masked store is predicated per lane, which only the
            # register-direct store does: the TMA store is refused for it.
            seed.config[TCGEN05_C_STORE_MODE_CONFIG_KEY] = TCGEN05_C_STORE_MODE_DIRECT
        return seed


class CuteTcgen05ClusterM2Heuristic(AutotunerHeuristic):
    name = "cute_tcgen05_cluster_m2"
    backend = "cute"
    priority = 23
    CACHE_SPECIALIZATION_FACTS = frozenset({"device_num_sm"})

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        spec = env.config_spec
        if spec.tcgen05.dual_b_count > 1:
            return False
        constraints = spec.tcgen05.cluster_m2_search_constraints
        if spec.tcgen05.prologue_active:
            # Operand prologues emit their own normalized schedules via
            # ``_prologue_seed_configs`` and forbid flat role coordinates.
            return False
        if constraints is None or constraints.one_wave_only:
            # One-wave-only shapes seed their narrow tiles from the config
            # spec; the 256x256 two-CTA seed would idle most SMs there.
            return False
        if TCGEN05_TWO_CTA_SEED_PID_TYPE not in spec.allowed_pid_types:
            return False
        fragments = facts._matmul_block_fragments(spec.tcgen05)
        if fragments is None:
            return False
        bm_fragment, bn_fragment, _ = fragments
        edge_k_tail_family = constraints.allow_edge_k_tail_family
        m_tile_reachable = (
            bm_fragment.low <= TCGEN05_TWO_CTA_BLOCK_M <= bm_fragment.high
            # The edge+K-tail surface keeps the flat M search capped below 256,
            # then normalization projects cluster_m=2 candidates to 256.
            or (edge_k_tail_family and bm_fragment.low <= TCGEN05_TWO_CTA_BLOCK_M)
        )
        n_tile_reachable = (
            bn_fragment.low <= TCGEN05_TWO_CTA_BLOCK_N <= bn_fragment.high
            or (edge_k_tail_family and bn_fragment.low <= TCGEN05_TWO_CTA_BLOCK_N)
        )
        full_tile_reachable = m_tile_reachable and n_tile_reachable
        # The fp8 small-grid family seeds the bm=128/bn=128 tile, which is
        # reachable on shapes (small M/N) where the bm=256 full tile is not.
        small_grid_reachable = (
            constraints.allow_fp8_small_grid
            and not edge_k_tail_family
            and cls._small_grid_tile_reachable(spec)
        )
        return (full_tile_reachable or small_grid_reachable) and cls._select_bk(
            env
        ) is not None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        bk = cls._select_bk(env)
        if bk is None:
            raise AssertionError(f"{cls.name} get_seed_config called while ineligible")
        seed = cls._seed_config_for_bk(env, bk)
        if seed is None:
            return None
        return seeds.size_row_stats_seeds(env.config_spec._cute_tcgen05_config, [seed])[
            0
        ]

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config] | None:
        out = [
            seed
            for bk in seeds.cluster_m2_seed_bk_choices(
                env.config_spec._cute_tcgen05_config
            )
            if (seed := cls._seed_config_for_bk(env, bk)) is not None
        ]
        return seeds.size_row_stats_seeds(env.config_spec._cute_tcgen05_config, out)

    @classmethod
    def _seed_config_for_bk(cls, env: CompileEnvironment, bk: int) -> Config | None:
        spec = env.config_spec

        constraints = spec.tcgen05.cluster_m2_search_constraints
        edge_k_tail_family = (
            constraints is not None and constraints.allow_edge_k_tail_family
        )
        fp8_small_grid_family = (
            constraints is not None
            and constraints.allow_fp8_small_grid
            and not edge_k_tail_family
            and cls._small_grid_tile_reachable(spec)
        )
        if fp8_small_grid_family:
            # Seed the bm=128 small-grid tile only while it is the right tile
            # for the shape: it wins on B200 cold-L2 while its 128x128 cluster
            # grid fits in ~one wave (1.00-1.17x at <=72 clusters / <=0.97
            # waves) but loses from 80 clusters / 1.08 waves up (0.84-0.94x),
            # where the larger bm=256 full tile is the better seed. Above the
            # one-wave ceiling fall through to the full-tile seed -- but only
            # when that tile is actually reachable; otherwise (e.g. M not a
            # multiple of 256) keep the small-grid seed, which is still the only
            # validated cluster_m=2 starting point. The bm=128 search candidates
            # stay reachable regardless (the search-admission gate is unchanged);
            # this only chooses the heuristic's starting point.
            if cls._small_grid_within_one_wave(env) or not cls._full_tile_reachable(
                spec
            ):
                return cls._fp8_small_grid_seed_config(env, bk)
        # Generalized known-good CtaGroup.TWO template (the DEFAULT-layout,
        # non-FFI config family that the hand-pinned per-shape seeds shared).
        # Pinning the full perf-critical knob set — not just the tile + cluster
        # — gives the autotuner a strong, complete starting point for ANY
        # 2-CTA-eligible matmul shape instead of relying on the search to
        # rediscover num_warps/num_stages/staging from a partial seed.
        # ``tcgen05_strategy`` (ROLE_LOCAL_MONOLITHIC) is the default, so it is
        # left implicit; the search still owns every one of these knobs.
        block_sizes = facts._matmul_seed_block_sizes(
            spec.tcgen05,
            bm=TCGEN05_TWO_CTA_BLOCK_M,
            bn=TCGEN05_TWO_CTA_BLOCK_N,
            bk=bk,
        )
        if block_sizes is None:
            return None
        seed: dict[str, Any] = {
            "block_sizes": block_sizes,
            "num_warps": 8,
            "num_stages": 4,
            "pid_type": TCGEN05_TWO_CTA_SEED_PID_TYPE,
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_acc_stages": 2,
            # Matches the validated tcgen05 search restriction.
            "tcgen05_num_epi_warps": 4,
            TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: (
                Tcgen05PersistenceModel.STATIC_PERSISTENT.value
            ),
        }
        if edge_k_tail_family:
            seed.update(tcgen05_two_cta_edge_k_tail_seed_overrides())
        else:
            seed["l2_groupings"] = [TCGEN05_TWO_CTA_SEED_L2_GROUPING]
            seed["tcgen05_c_stages"] = 2
            # When the SMEM-budget gate admits ``ab=3`` for this seed tile
            # shape, seed the canonical fast config family directly so it
            # reaches the autotuner's initial population without depending on a
            # search-stage mutation.
            if smem.ab_stages_three_fits(
                spec.tcgen05,
                bm=TCGEN05_TWO_CTA_BLOCK_M,
                bn=TCGEN05_TWO_CTA_BLOCK_N,
                bk=bk,
                cluster_m=2,
            ):
                seed["tcgen05_ab_stages"] = 3
        if spec.indexing.length == 3:
            # Pure matmul has exactly the A/B/C indexing slots. Fused epilogues
            # add more memory ops, so leave those seeds to the spec default
            # rather than constructing a partial list.
            seed["indexing"] = [
                "tensor_descriptor",
                "tensor_descriptor",
                "tensor_descriptor",
            ]
        elif edge_k_tail_family:
            seed["indexing"] = ["tensor_descriptor"] * spec.indexing.length
        return Config(**seed)

    @staticmethod
    def _select_bk(env: CompileEnvironment) -> int | None:
        choices = seeds.cluster_m2_seed_bk_choices(env.config_spec._cute_tcgen05_config)
        return choices[0] if choices else None

    @staticmethod
    def _small_grid_tile_reachable(spec: ConfigSpec) -> bool:
        """True when the fp8 small-grid 2-CTA tile (bm=128/bn=128) is in range."""
        fragments = facts._matmul_block_fragments(spec.tcgen05)
        if fragments is None:
            return False
        bm_fragment, bn_fragment, _ = fragments
        return (
            bm_fragment.low
            <= TCGEN05_TWO_CTA_FP8_SMALL_GRID_BLOCK_M
            <= bm_fragment.high
            and bn_fragment.low
            <= TCGEN05_TWO_CTA_FP8_SMALL_GRID_BLOCK_N
            <= bn_fragment.high
        )

    @staticmethod
    def _full_tile_reachable(spec: ConfigSpec) -> bool:
        """True when the bm=256/bn=256 full-tile cluster_m=2 tile is in range."""
        fragments = facts._matmul_block_fragments(spec.tcgen05)
        if fragments is None:
            return False
        bm_fragment, bn_fragment, _ = fragments
        return (
            bm_fragment.low <= TCGEN05_TWO_CTA_BLOCK_M <= bm_fragment.high
            and bn_fragment.low <= TCGEN05_TWO_CTA_BLOCK_N <= bn_fragment.high
        )

    @staticmethod
    def _small_grid_within_one_wave(env: CompileEnvironment) -> bool:
        """True when the bm=128 small-grid cluster grid fits in ~one wave.

        Each 128x128 cluster spans 2 CTAs, so the grid fills the device once at
        ``clusters * 2 == num_sms``; the small-grid tile is the right *seed*
        only at or below that point (B200 cold-L2: 1.00-1.17x at <=72 clusters,
        0.84-0.94x from 80 clusters up). Mirrors the ``num_sms // 2`` ceiling
        rationale; uses static M/N from the single matmul fact. A non-CUDA /
        unknown SM count (0) keeps the small-grid seed (search still owns the
        final choice), matching the wave-quantization gate's mocked-host policy.
        """
        facts = env.config_spec.matmul_facts
        if len(facts) != 1:
            return True
        fact = facts[0]
        if fact.static_m is None or fact.static_n is None:
            return True
        num_sm = _device_num_sm(env)
        if num_sm is None or num_sm <= 0:
            return True
        clusters = (fact.static_m // TCGEN05_TWO_CTA_FP8_SMALL_GRID_BLOCK_M) * (
            fact.static_n // TCGEN05_TWO_CTA_FP8_SMALL_GRID_BLOCK_N
        )
        return clusters <= num_sm // 2

    @classmethod
    def _fp8_small_grid_seed_config(cls, env: CompileEnvironment, bk: int) -> Config:
        """Seed the fp8 small-grid 2-CTA family (per-CTA 64xbn, bm=128/bn=128).

        Pins the small-grid tile plus the deep-prefetch pipeline the cold-L2
        sweeps found optimal on the small/wave-limited fp8 serving GEMMs:
        ``ab_stages=12`` (max A/B prefetch to hide the cold DRAM read),
        ``acc_stages=1`` and ``c_stages=2`` (lean accumulator + C ring),
        ``l2_groupings=1`` (no scheduler swizzle). Measured cold-L2 vs
        torch._scaled_mm on B200: 512x2048x4096 1.14x and 512x2048x2048 1.01x,
        both ahead of the shallower ab=8/acc=2/c=4/l2=4 seed (1.02x / 0.88x).
        The bm=256 full-tile seed underfills this regime (16 clusters), so this
        small-grid seed is the strong starting point the autotuner needs.

        ``ab_stages=12`` is the validator max and sits near the B200 SMEM optin
        budget; on a lower-SMEM Blackwell SKU it is dropped gracefully by the
        seed transfer (``seed_flat_config_pairs`` catches ``InvalidConfig``) and
        the search falls back to shallower samples, so seeding the max is safe.
        """
        spec = env.config_spec
        block_sizes = facts._matmul_seed_block_sizes(
            spec.tcgen05,
            bm=TCGEN05_TWO_CTA_FP8_SMALL_GRID_BLOCK_M,
            bn=TCGEN05_TWO_CTA_FP8_SMALL_GRID_BLOCK_N,
            bk=bk,
        )
        if block_sizes is None:
            raise AssertionError("fp8 small-grid seed requested without matmul axes")
        seed: dict[str, Any] = {
            "block_sizes": block_sizes,
            "num_warps": 8,
            "num_stages": 4,
            "pid_type": TCGEN05_TWO_CTA_SEED_PID_TYPE,
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_acc_stages": 1,
            "tcgen05_c_stages": 2,
            "tcgen05_ab_stages": 12,
            "tcgen05_num_epi_warps": 4,
            "l2_groupings": [1],
            TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: (
                Tcgen05PersistenceModel.STATIC_PERSISTENT.value
            ),
        }
        if spec.indexing.length == 3:
            seed["indexing"] = [
                "tensor_descriptor",
                "tensor_descriptor",
                "tensor_descriptor",
            ]
        return Config(**seed)


def _device_l2_bytes(env: CompileEnvironment) -> int:
    return target_facts.l2_bytes(env.device)


def _resident_input_eviction_policies(
    env: CompileEnvironment, facts: list[MemoryOpFact]
) -> list[str] | None:
    """``l2_last`` on the loads of inputs that fit in L2, default on the big streams.

    Back-to-back calls of a bandwidth-bound kernel re-read the same inputs; an
    input whose distinct bytes (``accessed_numel`` x itemsize) fit in a quarter
    of L2 stays resident across calls when its loads carry L2::evict_last while
    the large streams keep the default policy (rope backward s2: the 17 MB
    key-gradient and the 2 MB cos/sin tables resident, the 67 MB query
    gradient streaming, 29.5 -> 28.0 us per call; evict_last on every load
    reads 29.8). Resident inputs are admitted smallest first up to half of L2.
    ``None`` when no load qualifies or the policy is unavailable.
    """
    spec = env.config_spec
    if not spec.supports_config_key("load_eviction_policies"):
        return None
    if "l2_last" not in get_valid_eviction_policies(env.backend):
        return None
    length = spec.load_eviction_policies.length
    if length <= 0:
        return None
    l2_bytes = _device_l2_bytes(env)
    by_tensor: dict[str, tuple[int, list[int]]] = {}
    for fact in facts:
        if (
            fact.kind != "load"
            or fact.eviction_index is None
            or not 0 <= fact.eviction_index < length
            or fact.dtype is None
            or fact.accessed_numel <= 0
        ):
            continue
        key = fact.tensor_name or f"#{fact.eviction_index}"
        size, slots = by_tensor.setdefault(
            key, (fact.accessed_numel * fact.dtype.itemsize, [])
        )
        slots.append(fact.eviction_index)
    resident: list[int] = []
    budget = l2_bytes // 2
    for size, slots in sorted(by_tensor.values(), key=operator.itemgetter(0)):
        if size > l2_bytes // 4 or size > budget:
            break
        budget -= size
        resident.extend(slots)
    if not resident or len(resident) == sum(len(s) for _, s in by_tensor.values()):
        # Nothing to keep, or nothing streams past it: the all-``l2_last``
        # and plain seeds already cover those programs.
        return None
    policies = [""] * length
    for slot in resident:
        policies[slot] = "l2_last"
    return policies


def _reversed_root_loop_orders(env: CompileEnvironment) -> list[object] | None:
    """The last grid axis as the fastest CTA axis, for every multi-axis root.

    Row-major tiles make the last tile axis the one with the smallest stride;
    walking it fastest keeps consecutive CTAs on nearby DRAM pages (rope
    backward s2: 29.5 -> 29.0 us per call).
    """
    spec = env.config_spec
    if not spec.supports_config_key("loop_orders"):
        return None
    overrides = {
        item.block_id: list(reversed(range(len(item.block_ids))))
        for item in spec.loop_orders
        if len(item.block_ids) > 1
    }
    if not overrides:
        return None
    return _seq_config_list(spec.loop_orders, overrides)


def _tile_layout(seed: Config) -> tuple[str, ...]:
    """The keys of a pointwise seed that fix its tile's layout: its tiles,
    threads, loop order and flattening."""
    return tuple(
        repr(seed.config.get(key))
        for key in ("block_sizes", "num_threads", "loop_orders", "flatten_loops")
    )


def _packs_an_uneven_tile(
    env: CompileEnvironment, device_ir: DeviceIR, block_ids: Sequence[int]
) -> bool:
    """Whether a tile over ``block_ids``, flattened if they are several, takes packets
    although its lanes do not divide its elements.  ``vectorize_affine_tile_lanes``
    makes them, at Int32 offsets.  It leaves a loop alone that accesses a tensor of any
    other dtype, such as ``torch.int64``, or one that a launch may have at another
    address, and packs all of its stores or nothing.  A store has a packet if it steps
    by one from lane to lane: over several axes one into the whole of a dense tensor,
    not into the rows of ``out[:, :1021]``.  (Nor has one into a tensor that begins
    between two packets, such as ``out[1:]``.  This does not look at the address, as no
    start config of an even length does.)"""
    from ...promote_output_axis import traced_tensor_test

    accesses = host_tensor_accesses(device_ir)
    if (
        accesses is None
        or device_ir.host_function is None
        or env.index_dtype is not torch.int32
    ):
        return False
    spec = env.config_spec
    extents = tuple(
        spec.block_sizes.block_id_lookup(block_id).size_hint for block_id in block_ids
    )
    dense = [
        (block_id, math.prod(extents[axis + 1 :]))
        for axis, block_id in enumerate(block_ids)
    ]
    stores = [fact for fact in spec.memory_op_facts if fact.kind == "store"]
    accessed = collections.Counter(fact.tensor_name for fact in spec.memory_op_facts)

    def steps_by_one(fact: MemoryOpFact) -> bool:
        steps = [*zip(fact.subscript_block_ids, fact.subscript_strides, strict=True)]
        if len(dense) == 1:
            return dense[0] in steps
        return steps == dense and fact.ndim == len(dense)

    with device_ir.host_function:
        return (
            # (The last offset fits an Int32.)
            math.prod(extents) < 1 << 31
            and all(
                tensor.dtype in PACKET_DTYPES for tensor in accesses.tensors.values()
            )
            and all(map(traced_tensor_test(), accesses.tensors.values()))
            and bool(stores)
            and all(map(steps_by_one, stores))
            # (``x[i, j] = x[i, j] + 1`` over ``[1, 75]`` is refused if it is flattened.
            # The address has no index of the first axis, ``offsets % 75`` alone, so
            # the lanes at 0 and at 75 seem to update one element.)
            and not (
                extents[0] == 1
                and any(accessed[store.tensor_name] > 1 for store in stores)
            )
            # (The flat offset takes fixed strides.  ``hl.specialize(x.shape)`` fixes the
            # sizes of an argument alone: a later call can have other strides.)
            and (
                len(dense) == 1
                or all(
                    isinstance(tensor.stride(dim), int)
                    or env.known_stride(tensor, dim) is not None
                    for tensor in accesses.tensors.values()
                    for dim in range(tensor.ndim)
                )
            )
        )


class CutePointwiseVecHeuristic(AutotunerHeuristic):
    """Seed configs for PURE pointwise kernels (add, gelu, cast, ...), of which the first
    is what most of them run without a search (``should_promote``).

    The reference config maps one thread per element with scalar loads (~5% of
    HBM on B200). Seed ``NT * V * UNROLL`` elements across ``NT`` threads,
    with ``V`` sized to a 16-byte load (8 for 16-bit dtypes, 4 for fp32).
    A stride-one axis too small for ``NT * V`` elements shares the tile
    and threads with its flatten group, distributed from the innermost
    axis outward. Odd inner extents also flatten, and an odd total extent
    leaves its last elements out of the packets. Both flattened and N-D grids
    use the tile_unroll vec-hoist protocol.

    Fires on the presence of ``PointwiseElementwiseFact`` (built only in
    the absence of reduction/matmul/accumulator facts, so it never claws a
    reducing kernel into this track).

    Where the stride-1 dim is a full or bounded slice held by a persistent block
    (rope's ``q[tile_b, :, tile_t, :half]``), ``_persistent_seed_configs`` seeds the
    one-vector persistent lane with ``cute_vloop_sink`` instead of the tile hoist.
    What each row has one of, an index (``table[ids[r], :]``) or a scale, may be
    contiguous along the tile.

    A kernel that moves several slices of each row, such as a concatenation, has
    the seeds of ``_row_slice_seed_configs`` alone: every slice on the threads of
    the row.
    """

    name = "cute_pointwise_vec"
    backend = "cute"
    priority = 52
    promote_seed_to_default = True
    PROMOTE_TARGETS = (("cuda", "sm100"), ("cuda", "sm103"))

    NT = 256  # threads per CTA
    MASKED_FLAT_THREADS = 128  # full-CTA thread target for flattened seeds
    UNROLL = 2  # vectors per thread (outer lane iters)
    # The first seed is the default of a kernel with this many elements.
    DEFAULT_ELEMENTS = POINTWISE_DEFAULT_ELEMENTS

    @classmethod
    def should_promote(cls, env: CompileEnvironment) -> bool:
        """The default of one loop over all tiles that computes the same in any of them
        (``pointwise_tile_is_default``).  A loop with a load that waits for its address
        has its own (``unsearched_gather_default``)."""
        spec = env.config_spec
        blocks = tuple(block.block_id for block in spec.block_sizes)
        elements = sum(
            fact.total_numel * max(1, fact.untiled_contig_run)
            for fact in spec.pointwise_facts
        )
        if not (
            super().should_promote(env)
            # (the chip that the kernel is compiled for, which a CPU bind models)
            and spec.target_device_capability in POINTWISE_DEFAULT_CAPABILITIES
            and spec.cute_tile_loop_paths == ((blocks,),)
            and not loads_addresses(spec)
            and elements >= cls.DEFAULT_ELEMENTS
            and cute_env_state(env).pointwise_tile_is_default
        ):
            return False
        # An unversioned AOT bundle launches its code for inputs at any address, and keeps
        # the default that loads single elements.
        spec.seeds_rest_on_addresses = True
        return not spec.unversioned_aot_code

    @staticmethod
    def tiles_are_free(
        env: CompileEnvironment, device_ir: DeviceIR, *, turned: bool = False
    ) -> bool:
        """Whether a kernel that nobody tunes may run with a seed.  A search compares the
        results of each seed with those of the reference config; without one nothing does.

        - Another tile computes the same (``same_in_any_tile``, which has ``turned``): not
          ``torch.gather(x[i, j], 0, k)``, which counts ``k`` from the start of the tile.
          Nor is it ``x[t] + (t.block_size > 64)``, of which the trace keeps the 0 of its
          own tile and no operation (``CuteEnvState.tiles_held_by_tracing``).
        - It divides no index (``divides_an_index``), which a loop over the elements of a
          thread gets wrong below zero.
        - No element of the tile reads or writes what another one writes: in
          ``x[i, j] = x[i, j] + x[0, j]`` a tile of all rows loads the first one before it
          stores it, and a tile of one row may load it after.
        - The packets are where the trace has them (``addresses_are_traced``), so not in
          ``x.as_strided(size, stride, 5)`` of an argument that starts at any address, and
          as far apart (``accesses_traced_tensors``), so not in the rows of
          ``x.new_zeros((32, 2048 + (n > 64)))``: the key of the binding has no ``n``."""
        host = device_ir.host_function
        grid = env.config_spec.kernel_grid_fact
        if (
            host is None
            or grid is None
            or len(grid.roots) != 1
            or cute_env_state(env).tiles_held_by_tracing
        ):
            return False
        # (The seeds of a bound kernel can be asked for outside its bind.)
        with contextlib.nullcontext() if env.has_current() else env, host:
            return (
                same_in_any_tile(env, device_ir, host, turned=turned)
                and not divides_an_index(device_ir)
                and not lanes_may_meet(env, device_ir, grid)
                and addresses_are_traced(env, device_ir, views=True)
                and accesses_traced_tensors(device_ir)
            )

    @staticmethod
    def _tile_has_work(
        env: CompileEnvironment, device_ir: DeviceIR, seed: Config
    ) -> bool:
        """Whether ``seed`` is a good default.

        - Half of the threads of a block or more have work.  The packets of one axis may be
          few, where the loops are in an order that joins no other axis to it (``for j, i in
          hl.tile([64, 262144])`` with ``x[i, j]``), or the kernel uses their indices.
          Where the order joins others than those next to it in memory, there are none
          (``_flattens_in_memory_order``).  Rows that are joined from parts of different
          lengths have ``ROW_SLICE_CTA_THREADS``: 5.5 us for 14563 rows of 512 and 64
          columns of bf16, instead of 163.
        - No thread walks more than ``_WALKED_ELEMENTS`` elements of slices beside its
          packets (``_block_work``), as in the seeds for columns, for rows of every other
          element, and for rows of which only the launch has the length.  Matrices of 128
          rows took 65 to 80 us instead of 186 to 7557 on GB300, and those of 512 rows 239
          to 300 instead of 78 to 829."""
        host = device_ir.host_function
        assert host is not None
        with contextlib.nullcontext() if env.has_current() else env, host:
            threads, walked = _block_work(env, device_ir, seed)
            vec = CutePointwiseVecHeuristic
            least = (
                vec.ROW_SLICE_CTA_THREADS
                if _row_slices(env, device_ir)
                else vec.NT // 2
            )
            return (
                threads >= least
                and walked <= _WALKED_ELEMENTS
                and _flattens_in_memory_order(env.config_spec, seed)
            )

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        if env.config_spec.pointwise_facts:
            # Admission uses the actual launch's tensor metadata behind a
            # guard; no example size or new binding specialization is needed.
            enable_cute_proven_bounds(env.config_spec)
            enable_cute_packet_prefetch(env.config_spec)
        return frozenset()

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return bool(env.config_spec.pointwise_facts)

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        # The contiguous-axis family, complete and in its order, then the
        # component-packet seeds (whether or not that family has any: its
        # tiles follow the contiguous axis, which a component axis of two
        # elements cannot fill).  A kernel of several root grids has its
        # multi-root seeds alone.  Last come the flattened tiles under
        # proven bounds of a group that kept its tile seeds
        # (``_proven_flat_tile_seeds``), behind every family that was there
        # before them: a search that takes only the first seeds loses none.
        proven_flat: list[Config] = []
        seeds = cls._contiguous_axis_seed_configs(env, device_ir, proven_flat)
        seeds.extend(
            seed
            for seed in cls._component_packet_seeds(env, device_ir)
            if seed not in seeds
        )
        seeds.extend(
            seed
            for seed in proven_flat
            if all(seed.config != previous.config for previous in seeds)
        )
        state = cute_env_state(env)
        free = bool(seeds) and cls.tiles_are_free(env, device_ir)
        state.pointwise_tile_is_default = free and cls._tile_has_work(
            env, device_ir, seeds[0]
        )
        state.pointwise_tiles_are_free = tile_is_modelled(env) and (
            free or cls.tiles_are_free(env, device_ir, turned=True)
        )
        return seeds

    @classmethod
    def _contiguous_axis_seed_configs(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        proven_flat: list[Config] | None = None,
    ) -> list[Config]:
        spec = env.config_spec
        if spec.kernel_grid_fact is not None and len(spec.kernel_grid_fact.roots) > 1:
            return cls._multi_root_seed_configs(env)
        # The tile seeds keep their order; a gather stored along another
        # tile adds its register tiles after them, and a kernel whose loads
        # all gather along its stride-1 axis its one-element tiles: those
        # take no packets, so they are planted whether or not the tile
        # family, whose packets need a store that steps by one, has any seed.
        seeds = cls._tile_seed_configs(env, device_ir, proven_flat)
        for family in (
            cls._lane_gather_seed_configs(env, device_ir),
            cls._gather_tile_seed_configs(env),
        ):
            seeds.extend(
                seed
                for seed in family
                if all(seed.config != previous.config for previous in seeds)
            )
        return seeds

    # The register tile of a flattened gather stored along another tile: the
    # threads per CTA of its seeds (its packets are the staged store's,
    # ``PACKET_BYTES``).  The CTA's shared-memory image and its barrier grow
    # with the threads, and with few threads a store instruction flushes few
    # packets: on the ConvBert unfold (bf16, 9 slots) 64 and 128 threads
    # measured fastest, 32 slightly and 256 clearly behind.
    LANE_GATHER_THREADS = (64, 128)

    @classmethod
    def _lane_gather_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        """Register tiles for a flattened gather along one tile stored along
        another (``lane_gather_stores``: ``out[tile_n, tile_k] = x_flat[tile_n
        .index[:, None] + C * tile_k.index[None, :]]``, an unfold).

        A thread takes one packet of ``V`` consecutive lane elements for
        every element of the other tiles: ``num_threads`` ``NT`` on the lane
        tile with a block of ``V * NT``, and one tile on each other block,
        walked as lane loops the thread unrolls.  With ``cute_vloop_sink``
        each gather is then one predicated 16-byte packet load
        (``uniform_load_predicates`` proves a window mask one value per
        packet).  The thread's stores are ``V`` scalars a row apart per
        packet, though, 16 times the L2 traffic of the scalar layout, so the
        seed always carries ``cute_staged_store``, which flushes the CTA's
        contiguous tile in packets (never plant the layout without it: with
        direct stores it is the slowest form of the kernel, several times
        slower than the scalar layout).

        Planted only where the lowering proves the packets and the staged
        store from static facts: static extents; for every flattened gather
        along the lane tile, the row offset a static multiple of ``V`` and
        the gathered tensor's base aligned for the packet; the lane tile's
        extent a multiple of ``V``; a contiguous output with an aligned base
        (an argument's is read from the example input, as a gathered
        tensor's is) that no load of the kernel may alias and that is the
        only tensor the kernel stores into (a kernel with an atomic never
        gets here: it has no pointwise fact, so this heuristic does not
        run); the lane tile on the output's first dimension; every tensor
        below 2**31 elements (the staged store's proof holds every index to
        32 bits); and an image within the static shared-memory budget.  Not
        where every other extent of the output is 1: its stores are then
        contiguous along the lane tile, and the tile seeds write them as
        packets.  The knobs it sets are open on the kernel's structure
        (``cute_lane_gather_store_sites``), so the search space does not
        follow these conditions.
        """
        spec = env.config_spec
        sites = (
            flat_gather_lane.lane_gather_stores(env, device_ir)
            if spec.cute_lane_gather_store_sites
            else []
        )
        stores = {id(site.store) for site in sites}
        lanes = {site.split.lane_block_id for site in sites}
        if len(stores) != 1 or len(lanes) != 1:
            return []
        # One store and one lane tile, a site per flattened gather along it.
        store_blocks = sites[0].store_blocks
        blocks = [block_id for block_id in store_blocks if block_id is not None]
        (lane,) = lanes
        output = node_tensor(sites[0].store.args[0])
        sources = [
            source
            for site in sites
            if (source := node_tensor(site.gather.args[0])) is not None
        ]
        # Whether a block can stage another output, too, shows only once the
        # config is rendered, and without the staged store this layout is the
        # slowest: no seed for a kernel that stores into anything but the one
        # output.
        if any(
            node.op == "call_function"
            and node.target is language_store
            and node_tensor(node.args[0]) is not output
            for graph_info in device_ir.graphs
            for node in graph_info.graph.nodes
        ):
            return []
        valid = set(spec.num_threads.valid_block_ids()) & set(
            spec.cute_vector_widths.valid_block_ids()
        )
        if (
            output is None
            or len(sources) != len(sites)
            or len(blocks) != len(store_blocks)
            or blocks[0] != lane
            or len(set(blocks)) != len(blocks)
            or len(blocks) != output.ndim
            or {spec_item.block_id for spec_item in spec.block_sizes} != set(blocks)
            or not set(blocks) <= valid
            or not all(isinstance(size, int) for size in output.shape)
            or not output.is_contiguous()
            or all(size == 1 for size in output.shape[1:])
            or any(output.dtype.itemsize != source.dtype.itemsize for source in sources)
            # The staged store's proof holds every index to 32 bits.
            or max(output.numel(), *(source.numel() for source in sources))
            >= INDEX_LIMIT
        ):
            return []
        # The sites' dtypes have 2- or 4-byte elements (``lane_gather_stores``),
        # every gathered tensor's those of the output.
        vec = PACKET_BYTES // output.dtype.itemsize
        fragments = {item.block_id: item._fragment(spec) for item in spec.block_sizes}
        extents = [cast("int", size) for size in output.shape]
        # One tile on every other block: the smallest block its extent fits.
        inner = {
            block_id: 1 << (extent - 1).bit_length()
            for block_id, extent in zip(blocks[1:], extents[1:], strict=True)
        }
        host_function = device_ir.host_function
        if (
            host_function is None
            or vec <= 1
            or vec
            not in spec.cute_vector_widths.block_id_lookup(lane)._fragment(spec).choices
            or extents[0] % vec
            or not all(
                fragments[block_id].low <= size <= fragments[block_id].high
                for block_id, size in inner.items()
            )
        ):
            return []
        environment = (
            contextlib.nullcontext() if CompileEnvironment.has_current() else env
        )
        with environment, host_function:
            # The packets of every gather, not only the first one's.
            if not (
                all(
                    row_is_multiple_of(site.split.row, vec, env, static=True)
                    and _packet_layout_aligned(env, source, site.gather_dim, vec)
                    for site, source in zip(sites, sources, strict=True)
                )
                and flat_gather_lane.base_aligned_for_seed(env, output, PACKET_BYTES)
            ):
                return []
            # The staged store waits for the end of the CTA, so it declines
            # unless every tensor the kernel loads is proven apart from the
            # output; the seed needs the same proof, from the example inputs.
            loaded = {
                id(tensor): tensor
                for graph_info in device_ir.graphs
                for node in graph_info.graph.nodes
                if node.op == "call_function"
                and node.target is language_load
                and (tensor := node_tensor(node.args[0])) is not None
                and tensor in host_function.tensor_to_origin
            }
            apart = tensor_pairs_with_proven_disjoint_storage(
                env,
                {id(output): output, **loaded},
                allow_unbound=True,
                views_of=device_ir,
            )
            if id(output) in loaded or any(
                frozenset((id(output), other)) not in apart for other in loaded
            ):
                return []
        row_bytes = math.prod(extents[1:]) * output.dtype.itemsize
        seeds: list[Config] = []
        for threads in cls.LANE_GATHER_THREADS:
            block = vec * threads
            if (
                not fragments[lane].low <= block <= fragments[lane].high
                or block > extents[0]
                or block * row_bytes > target_facts.static_smem_budget()
            ):
                continue
            seed: dict[str, Any] = {
                "block_sizes": _seq_config_list(
                    spec.block_sizes, {lane: block, **inner}
                ),
                "num_threads": _seq_config_list(
                    spec.num_threads, {lane: threads, **dict.fromkeys(inner, 1)}
                ),
                "cute_vector_widths": _seq_config_list(
                    spec.cute_vector_widths, {lane: vec}
                ),
                "cute_vloop_sink": True,
                "cute_lane_unroll": _CUTE_LANE_UNROLL_CHOICES[-1],
                "cute_staged_store": True,
            }
            if spec.cute_proven_bounds_enabled:
                seed["cute_proven_bounds"] = True
            seeds.append(Config.from_dict(seed))
        return seeds

    # N-D gather tile seed: the threads per CTA, and the most of them along
    # the stride-1 axis (two warps).
    GATHER_TILE_THREADS = 256
    GATHER_TILE_ROW_THREADS = 64

    @classmethod
    def _gather_tile_seed_configs(cls, env: CompileEnvironment) -> list[Config]:
        """One element per thread, a run of the stride-1 axis per warp.

        A kernel whose loads gather along the stride-1 axis of its store (a
        strided or padded window over an NCHW image: ``x[tile_p, 2 * h - 1 +
        i, 2 * w - 1 + j]``) loads single elements whatever its vector
        widths, so the primary's packets per thread only buy scalar loads
        that are several elements apart: a warp's load instruction then
        spans that many times the sectors, and on the pool below the load
        unit, not the instruction count, bounds the kernel.  Here every
        thread takes one output element, the threads of thread x walk the
        stride-1 axis (the smallest power of two that covers the row, at
        most ``GATHER_TILE_ROW_THREADS``, so a warp's loads of one tap are
        one contiguous run of a row), and the rest of the CTA's
        ``GATHER_TILE_THREADS`` threads take one element each of the
        outermost storage axis (independent streams); the axes between keep
        a tile of one and the loop order is the storage order.  The sibling
        halves the run and doubles the streams.

        The seeds carry ``cute_predicated_element_loads``, and
        ``cute_guarded_lanes`` and ``cute_fmnmx_extrema`` where the kernel
        is offered them: with one element per thread the masked taps are the
        whole cost of a thread, and the family is seeded where their
        predicated form applies (``predicated_element_loads_offered``).
        Planted where every load along the stride-1 axis gathers there
        (``loads_gather_along``; a kernel with a direct load of the row
        streams it in packets and keeps its packet seeds) and one store lays
        out all the tiles, at every extent of that axis: a thread takes one
        element, so nothing has to divide the row.

        ResNet's padded 3x3 stride-2 max pooling over ``[512, 112, 112]``
        bf16 (better-benchmark's pointwise_ef561a2def29), kernel time in its
        port behind the BatchNorm kernel that writes its input, interleaved
        on B200: 6.8 to 6.9 us at tiles of ``[4, 1, 64]`` with these knobs
        and 8.0 to 8.5 us at the same tiles without them, against 7.2 us at
        the best tiles without the predicated loads (four elements per
        thread, guarded lanes and fmnmx extrema on).  Alone with its input
        flushed from L2, which is how a search times a kernel, tiles of two
        rows and two columns per thread read lower with the same knobs (8.1
        against 9.5 us), so a search explores from these seeds rather than
        keeping them.
        """
        spec = env.config_spec
        candidates = [block.block_id for block in spec.block_sizes]
        if not predicated_element_loads_offered(spec):
            return []
        # The tiles from the stride-1 axis outward, as the stores lay them
        # out: the order with one of them as that axis.
        storage = next(
            (
                order
                for block in candidates
                if (order := packet_tile_storage_order(spec, candidates, block))
                is not None
            ),
            None,
        )
        if (
            storage is None
            or len(spec.loop_orders) != 1
            or not loads_gather_along(spec, storage[0])
        ):
            return []
        vec_block = storage[0]
        order_spec = spec.loop_orders[0]
        threaded = set(spec.num_threads.valid_block_ids())
        if (
            set(order_spec.block_ids) != set(candidates)
            or not {
                storage[0],
                storage[-1],
            }
            <= threaded
        ):
            return []
        fragments = {item.block_id: item._fragment(spec) for item in spec.block_sizes}
        extent = spec.block_sizes.block_id_lookup(vec_block).size_hint
        run = min(cls.GATHER_TILE_ROW_THREADS, 1 << max(extent - 1, 0).bit_length())
        ids = list(order_spec.block_ids)
        knobs: dict[str, Any] = {"cute_predicated_element_loads": True}
        if guarded_lanes_offered(spec):
            knobs["cute_guarded_lanes"] = True
        if fmnmx_extrema_offered(spec):
            knobs["cute_fmnmx_extrema"] = True
        seeds: list[Config] = []
        for row in dict.fromkeys((run, max(run // 2, 1))):
            streams = min(cls.GATHER_TILE_THREADS // row, fragments[storage[-1]].high)
            if not fragments[vec_block].low <= row <= fragments[vec_block].high:
                continue
            threads = {vec_block: row, storage[-1]: streams}
            seeds.append(
                Config.from_dict(
                    {
                        "block_sizes": _seq_config_list(
                            spec.block_sizes,
                            {**dict.fromkeys(candidates, 1), **threads},
                        ),
                        "num_threads": _seq_config_list(spec.num_threads, threads),
                        "cute_vector_widths": _seq_config_list(
                            spec.cute_vector_widths, {}
                        ),
                        "loop_orders": [[ids.index(block_id) for block_id in storage]],
                        **knobs,
                    }
                )
            )
        return seeds

    # Elements a thread of the scalar-lane tile of a kernel whose loads take
    # no packets.  Four cold searches of a ReLU and 3x3 stride-2 max pooling
    # (bf16, 27x27 outputs) on a GB300: the three that reached two elements
    # a thread on 128 or 256 threads ended at 22.8 to 23.5 us, the fourth,
    # which kept two-element packets, at 25.3 us; the best compiler seed
    # read 31.7 us or more in all four.  Two more searches from the seed
    # without the extremum knob read it 29.0 and 29.7 us and ended at 22.7
    # and 23.4 us, both with ``cute_fmnmx_extrema`` and on 128 threads.
    SCALAR_TILE_LANES = 2

    # Threads per CTA of a realigned row tile (``_realigned_row_seeds``), one
    # packet a thread.  Two cold searches of a concatenation of bf16 rows of
    # 3025 elements on a GB300 ended on such tiles at 128 and at 32 threads
    # (4.5 us, where the flattened seeds' family ends at 7.3 us).
    REALIGNED_ROW_THREADS = 128

    @classmethod
    def _realigned_row_seeds(
        cls,
        env: CompileEnvironment,
        candidates: list[int],
        vec_block: int,
        full_vec: int,
        primary: Config,
    ) -> list[Config]:
        """Row tiles in realigned packets for a kernel that loads rows off a
        packet boundary along ``vec_block`` (``realigned_load_lanes``): one
        tile on every other axis, ``REALIGNED_ROW_THREADS`` threads with one
        full packet each along the row, and ``cute_realign_packet_loads``.

        An extent that no packet divides flattens the grid.  A flattened
        tile packs the rows of a dense tensor across their ends
        (``CuteLaneState.uneven_tiles``), but not those of a tensor with
        gaps between its rows (the padded output of a concatenation), and
        it has no lane loop of rows for the knob to rewrite: the knob has no
        seed to ride on there (``register_realign_packet_loads_coverage``),
        and a search reaches the layout only by flipping the knob on a tile
        of full packets it mutated to.  Before the uneven tiles, two of four
        cold searches of that concatenation did (4.5 us) and two did not
        (7.3 us).  The seed is that layout, one row a tile with realigned
        loads, with the primary seed's cache policies and without them.
        """
        spec = env.config_spec
        least = realigned_load_lanes(spec).get(vec_block)
        fragment = spec.block_sizes.block_id_lookup(vec_block)._fragment(spec)
        threads = cls.REALIGNED_ROW_THREADS
        block = threads * full_vec
        if (
            least is None
            or full_vec < least
            or not fragment.low <= block <= fragment.high
        ):
            return []
        seed: dict[str, Any] = deepcopy(primary.config)
        seed.pop("flatten_loops", None)
        seed["block_sizes"] = _seq_config_list(
            spec.block_sizes, dict.fromkeys(candidates, 1) | {vec_block: block}
        )
        seed["num_threads"] = _seq_config_list(spec.num_threads, {vec_block: threads})
        seed["cute_vector_widths"] = _seq_config_list(
            spec.cute_vector_widths, {vec_block: full_vec}
        )
        seed["cute_realign_packet_loads"] = True
        seeds = [Config.from_dict(seed)]
        if "load_eviction_policies" in seed:
            plain = {k: v for k, v in seed.items() if k != "load_eviction_policies"}
            seeds.append(Config.from_dict(plain))
        return seeds

    @classmethod
    def _tile_seed_configs(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        proven_flat: list[Config] | None = None,
    ) -> list[Config]:
        """The tile seeds.  ``proven_flat`` takes the flattened tiles under
        proven bounds of a group that keeps its tile seeds
        (``_proven_flat_tile_seeds``), which the caller plants behind every
        other family."""
        spec = env.config_spec
        if not spec.pointwise_facts:
            return []
        fact = spec.pointwise_facts[0]
        if spec.cute_pointer_packet_sites:
            # Rows at device addresses are no tensors of the kernel, so the
            # fact has not seen their elements, and beside them it takes a
            # table of one address a row for an operand of the tile: a kernel
            # that moves nothing else would size its packets by a one-byte
            # element, and one with more rows than columns by the 8-byte
            # addresses. The packet's element is the widest among those rows
            # and the tensors indexed along a contiguous block.
            along = [
                memory_fact.dtype.itemsize
                for memory_fact in spec.memory_op_facts
                if memory_fact.dtype is not None
                and any(
                    block_id in fact.contig_block_ids
                    for block_id in memory_fact.subscript_block_ids
                )
            ]
            fact = fact._replace(
                storage_itemsize=max([spec.cute_pointer_packet_itemsize, *along])
            )
        if not spec.block_sizes:
            return []
        slices = _row_slices(env, device_ir)
        if slices and (seeds := cls._row_slice_seed_configs(env, slices)):
            return seeds
        # No tiled axis is contiguous: the stride-1 dim is a full or
        # bounded slice (rope's ``q[tile_b, :, tile_t, :half]``) held by
        # a persistent block, which vectorizes through the one-vector
        # persistent lane and the sunk V-loop instead of the tile hoist.
        # (Where only an index table is contiguous along the tile, packets of
        # rows would have every thread walk whole rows.)
        persistent = _cute_persistent_contiguous_block(env, device_ir)
        if persistent is not None:
            return cls._persistent_seed_configs(env, device_ir, *persistent)
        candidates = [s.block_id for s in spec.block_sizes]
        vec_block = next(
            (
                bid
                for bid in reversed(candidates)
                if bid in fact.contig_block_ids
                and spec.block_sizes.block_id_lookup(bid).size_hint > 1
            ),
            candidates[-1],
        )
        if vec_block not in spec.cute_vector_widths.valid_block_ids():
            return []
        if vec_block not in spec.num_threads.valid_block_ids():
            return []
        extent = spec.block_sizes.block_id_lookup(vec_block).size_hint
        choices = (
            spec.cute_vector_widths.block_id_lookup(vec_block)._fragment(spec).choices
        )
        full_vec = max(
            cast("int", value)
            for value in choices
            if cast("int", value) <= 16 // max(1, fact.storage_itemsize)
        )
        # Where a one-hot sum folded away, a row wider than a CTA of packets
        # carries the traffic along its stride-1 dim (a 30522-wide row beside
        # its label in a cross-entropy backward): tile vectors would run
        # across the rows, one CTA per 1024 rows with every thread walking
        # whole rows.  Other kernels keep the tile seeds, untimed there.
        if device_ir.folded_one_hot_sums and _wide_rows_outweigh_tile(
            env, device_ir, vec_block, cls.NT * full_vec
        ):
            return []
        # A packet that divides the extent.  Where none does, see ``uneven`` below.
        vec = math.gcd(full_vec, extent)
        flatten_group = next(
            (
                f
                for f in spec.flatten_loops
                if f.block_ids[-1] == vec_block and not f.pinned
            ),
            None,
        )
        fragments = {s.block_id: s._fragment(spec) for s in spec.block_sizes}
        # A group whose tile.index the kernel reads (helion.inductor's pads
        # and cats: ``tmp0 = (tile_x.index).to(torch.int64)``) keeps its N-D
        # tile seed as primary (never replacing it with a flattened primary,
        # which previously regressed GhostNet's [128, 64, 384] cat from 4.6 us
        # to 7.0 us when flat loads were scalar and no tile seed remained).
        # When the inner extent is non-power-of-two and the kernel has an
        # explicit ``extra_mask`` load (so inner-row packet loads vectorize
        # under ``flatten_loops=[True]`` + ``cute_guarded_lanes=True`` and
        # avoid N-D tile padding waste, e.g. [64, 160, 784]), guarded flattened
        # seeds are appended alongside the primary tile seeds below.
        index_group = flatten_group is not None and spec.reads_tile_index(flatten_group)
        # Flatten when one axis cannot supply a full CTA of vector packets.
        narrow = fragments[vec_block].high < cls.NT * full_vec
        flatten = vec <= 1 or (flatten_group is not None and narrow and not index_group)
        uneven = False
        tile_ids = [vec_block]
        if flatten:
            if flatten_group is not None:
                extent = math.prod(
                    spec.block_sizes.block_id_lookup(bid).size_hint
                    for bid in flatten_group.block_ids
                )
                vec = math.gcd(full_vec, extent)
                if vec <= 1 and any(
                    _cute_static_block_extent(env, bid) is None
                    for bid in flatten_group.block_ids
                ):
                    # The flat offset below takes static sizes.
                    return []
                if narrow:
                    tile_ids = list(flatten_group.block_ids)
            elif len(candidates) > 1:
                return []
            if vec <= 1:
                # No packet divides an odd number of elements.  The tile stores
                # whole packets and its last elements one by one
                # (``CuteLaneState.uneven_tiles``).
                uneven = _packs_an_uneven_tile(
                    env,
                    device_ir,
                    [vec_block] if flatten_group is None else flatten_group.block_ids,
                )
                if not uneven:
                    return []
                spec.seeds_rest_on_addresses = True
                vec = full_vec
            if vec <= 1:
                return []
        bs_high = math.prod(fragments[bid].high for bid in tile_ids)
        nt, unroll = cls.NT, cls.UNROLL
        while nt * vec * unroll > bs_high and unroll > 1:
            unroll //= 2
        while nt * vec * unroll > bs_high and nt > 1:
            nt //= 2
        block = nt * vec * unroll
        if block > bs_high or nt <= 1:
            return []

        def tile_config(
            block: int, nt: int, ids: list[int] | None = None
        ) -> dict[str, Any] | None:
            """``block`` elements on ``nt`` threads over the tiles ``ids``
            (the seeds' ``tile_ids`` unless given), filled from the
            innermost axis outward."""
            ids = tile_ids if ids is None else ids
            low = math.prod(fragments[bid].low for bid in ids)
            high = math.prod(fragments[bid].high for bid in ids)
            if not low <= block <= high:
                return None
            blocks = dict.fromkeys(candidates, 1)
            threads = {}
            outer_min = low
            for block_id in reversed(ids):
                fragment = fragments[block_id]
                outer_min //= fragment.low
                # Reserve each outer axis's minimum before filling this axis.
                size = min(block // outer_min, fragment.high)
                blocks[block_id] = size
                threads[block_id] = min(nt, size)
                block //= size
                nt //= threads[block_id]
            return {
                "block_sizes": _seq_config_list(spec.block_sizes, blocks),
                "num_threads": _seq_config_list(spec.num_threads, threads),
            }

        seed = tile_config(block, nt)
        if seed is None:
            return []
        seed["cute_vector_widths"] = _seq_config_list(
            spec.cute_vector_widths, {vec_block: vec}
        )
        if flatten:
            seed["flatten_loops"] = [
                group is flatten_group for group in spec.flatten_loops
            ]
        # Streamed-once pointwise inputs benefit from L2::evict_last on the
        # hoisted vec loads (triton's pointwise winners routinely carry
        # evict_last; measured +1.7% on fp32 mul under do_bench's flush).
        # A plain-policy alternate is planted alongside.
        # Sized from the live spec, not memory_op_facts: loads carrying an
        # explicit ``hl.load(..., eviction_policy=...)`` get no config slot,
        # so the fact count can exceed the list the search space expects.
        n_evict = (
            spec.load_eviction_policies.length
            if spec.supports_config_key("load_eviction_policies")
            else 0
        )
        if n_evict and "l2_last" in get_valid_eviction_policies(env.backend):
            seed["load_eviction_policies"] = ["l2_last"] * n_evict
        try:
            primary = Config(**seed)
        except Exception:
            return []
        seeds = [primary]
        base_variants: list[dict[str, Any]] = [primary.config]
        has_masked_load = False
        if (
            not flatten
            and index_group
            and len(spec.block_sizes) > 1
            and flatten_group is not None
            and extent & (extent - 1) != 0
            and block > extent
        ):
            # Require every extra_mask load to be multi-dim (len(index) >= 2)
            # so ``flat_inner_base`` actually vectorizes all of them under
            # ``flatten_loops=[True]``, and require ``block > extent`` so the
            # primary N-D tile genuinely pads idle threads on the inner axis.
            masked_loads = [
                node
                for info in device_ir.graphs
                for node in info.graph.nodes
                if node.op == "call_function"
                and node.target is language_load
                and len(node.args) > 2
                and node.args[2] is not None
            ]
            has_masked_load = bool(masked_loads) and all(
                isinstance(node.args[1], (list, tuple)) and len(node.args[1]) >= 2
                for node in masked_loads
            )

        def _append_flat_seeds(
            base_template: dict[str, Any],
            flat_vec: int,
            packets_choices: tuple[int, ...],
            *,
            set_flatten_loops: bool,
            strided_from: int,
        ) -> None:
            assert flatten_group is not None
            flat_ids = list(flatten_group.block_ids)
            flat_bs_low = math.prod(fragments[bid].low for bid in flat_ids)
            flat_bs_high = math.prod(fragments[bid].high for bid in flat_ids)
            flat_nt = cls.MASKED_FLAT_THREADS
            while flat_nt * flat_vec > flat_bs_high and flat_nt > WARP_THREADS:
                flat_nt //= 2
            if flat_nt < WARP_THREADS or flat_nt * flat_vec > flat_bs_high:
                return
            for packets_per_thread in packets_choices:
                target_block = flat_nt * flat_vec * packets_per_thread
                if not flat_bs_low <= target_block <= flat_bs_high:
                    continue
                fblocks = dict.fromkeys(candidates, 1)
                fthreads: dict[int, int] = {}
                rem_b = target_block
                rem_t = flat_nt
                outer_min = flat_bs_low
                for bid in reversed(flat_ids):
                    frag = fragments[bid]
                    outer_min //= frag.low
                    size = min(rem_b // outer_min, frag.high)
                    fblocks[bid] = size
                    fthreads[bid] = min(rem_t, size)
                    rem_b //= size
                    rem_t //= fthreads[bid]
                if rem_b != 1 or rem_t != 1:
                    continue
                fseed: dict[str, Any] = deepcopy(base_template)
                if set_flatten_loops:
                    fseed["flatten_loops"] = [
                        group is flatten_group for group in spec.flatten_loops
                    ]
                fseed["block_sizes"] = _seq_config_list(spec.block_sizes, fblocks)
                fseed["num_threads"] = _seq_config_list(spec.num_threads, fthreads)
                fseed["cute_vector_widths"] = _seq_config_list(
                    spec.cute_vector_widths, {vec_block: flat_vec}
                )
                if vec_block in spec.cute_lane_layouts.valid_block_ids():
                    layout = (
                        "strided" if packets_per_thread >= strided_from else "blocked"
                    )
                    fseed["cute_lane_layouts"] = _seq_config_list(
                        spec.cute_lane_layouts, {vec_block: layout}
                    )
                if spec.supports_config_key("loop_orders"):
                    fseed["loop_orders"] = [
                        list(range(len(item.block_ids))) for item in spec.loop_orders
                    ]
                cfg = Config(**fseed)
                if all(cfg.config != prev.config for prev in seeds):
                    seeds.append(cfg)

        if (
            not flatten
            and len(spec.block_sizes) > 1
            and flatten_group is not None
            and (not index_group or has_masked_load)
        ):
            flat_seed: dict[str, Any] = deepcopy(primary.config)
            flat_seed["flatten_loops"] = [
                group is flatten_group for group in spec.flatten_loops
            ]
            if has_masked_load and guarded_lanes_offered(spec):
                flat_seed["cute_guarded_lanes"] = True
            with contextlib.suppress(Exception):
                seeds.append(Config(**flat_seed))
                base_variants.append(flat_seed)
            # When a masked non-power-of-two inner dim filled single-unroll
            # (``unroll == 1``), also plant a 2-packet-per-thread flat seed by
            # doubling an outer axis of ``flatten_group`` so strided + prefetch
            # variants can compete with the padded N-D tile seeds.
            if has_masked_load and unroll == 1:
                for outer_bid in reversed(flatten_group.block_ids[:-1]):
                    outer_frag = fragments[outer_bid]
                    if outer_frag.high >= 2:
                        flat_seed2: dict[str, Any] = deepcopy(flat_seed)
                        bs_list = list(flat_seed2["block_sizes"])
                        outer_idx = spec.block_sizes.block_id_to_index(outer_bid)
                        bs_list[outer_idx] = bs_list[outer_idx] * 2
                        flat_seed2["block_sizes"] = bs_list
                        with contextlib.suppress(Exception):
                            seeds.append(Config(**flat_seed2))
                            base_variants.append(flat_seed2)
                        wide_vec = 2 * vec
                        max_packet_bytes = target_facts.widest_packet_bytes(
                            spec.target_device_capability
                        )
                        if (
                            wide_vec in choices
                            and extent % wide_vec == 0
                            and wide_vec * max(1, fact.storage_itemsize)
                            <= max_packet_bytes
                        ):
                            flat_seed2_wide: dict[str, Any] = deepcopy(flat_seed2)
                            flat_seed2_wide["cute_vector_widths"] = _seq_config_list(
                                spec.cute_vector_widths, {vec_block: wide_vec}
                            )
                            with contextlib.suppress(Exception):
                                seeds.append(Config(**flat_seed2_wide))
                                base_variants.append(flat_seed2_wide)
                        break
            # When the primary N-D tile's narrow non-power-of-two inner axis
            # left an under-filled CTA (nt < cls.NT) or a multi-dim masked load
            # aligns only to a narrower power-of-two width (e.g. stride/extent
            # 36 -> width 4 inside an output width 40 -> 8), plant full-CTA
            # flattened guarded seeds across ``flatten_group`` so both the
            # predicated vector loads and vector stores coalesce at full warp
            # occupancy.
            if has_masked_load:
                mask_vec = vec
                for op in spec.memory_op_facts:
                    if (
                        op.kind != "load"
                        or op.ndim < 2
                        or vec_block not in op.subscript_block_ids
                    ):
                        continue
                    pos = op.subscript_block_ids.index(vec_block)
                    if (
                        pos >= len(op.subscript_strides)
                        or op.subscript_strides[pos] != 1
                    ):
                        continue
                    if pos < len(op.subscript_extents):
                        axis_extent = op.subscript_extents[pos]
                        if isinstance(axis_extent, int) and axis_extent > 0:
                            mask_vec = math.gcd(mask_vec, axis_extent)
                    for dim_i, stride in enumerate(op.subscript_strides):
                        if dim_i != pos and isinstance(stride, int) and stride > 0:
                            mask_vec = math.gcd(mask_vec, stride)
                flat_vec = (
                    mask_vec if 1 < mask_vec < vec and mask_vec in choices else vec
                )
                if nt < cls.MASKED_FLAT_THREADS or flat_vec != vec:
                    _append_flat_seeds(
                        flat_seed,
                        flat_vec,
                        (2, 4),
                        set_flatten_loops=False,
                        strided_from=1,
                    )
        # When an index-reading group's non-power-of-two inner axis both
        # narrows vectorization (vec < full_vec) and leaves a strictly sub-warp
        # primary N-D CTA (nt < WARP_THREADS, e.g. vec=2, 8 threads on
        # [16384, 14, 14] or vec=4, 8 threads on [8192, 28, 28] with
        # per-channel affine weights indexing tile_z), append full-CTA
        # flattened seeds alongside the N-D primary so the search does not
        # start trapped in padded sub-warp CTAs. When an outer axis reads
        # ``tile.index``, restrict ``flat_vec`` to ``gcd(full_vec, inner_prod)``
        # below the innermost indexed outer axis (e.g. ``gcd(8, 14*14) = 4``)
        # so the outer-axis division stays hoisted out of the vector loop;
        # declining unhoisted widths avoids regressing kernels whose outer
        # index arithmetic would otherwise be recomputed per lane (e.g.
        # ``[4096, 128, 6]`` indexing ``tile_y`` where ``gcd(8, 6) = 2 = vec``).
        if (
            not flatten
            and index_group
            and not has_masked_load
            and len(spec.block_sizes) > 1
            and flatten_group is not None
            and extent & (extent - 1) != 0
            and block > extent
            and vec < full_vec
            and nt < WARP_THREADS
        ):
            flat_ids = list(flatten_group.block_ids)
            flat_extents = [
                spec.block_sizes.block_id_lookup(bid).size_hint for bid in flat_ids
            ]
            indexed_outer = [
                i
                for i, bid in enumerate(flat_ids[:-1])
                if bid in spec.cute_tile_index_block_ids
            ]
            if indexed_outer:
                inner_prod = math.prod(flat_extents[indexed_outer[-1] + 1 :])
                flat_vec = math.gcd(full_vec, inner_prod)
            else:
                flat_vec = math.gcd(full_vec, math.prod(flat_extents))
            if flat_vec > vec and flat_vec in choices:
                _append_flat_seeds(
                    primary.config,
                    flat_vec,
                    (1, 2),
                    set_flatten_loops=True,
                    strided_from=2,
                )
        # Plain-eviction alternate of the primary (which seeds l2_last on
        # every load): keeps a no-hint starting point in the population for
        # regimes where the L2 policy is a wash.
        if primary.config.get("load_eviction_policies"):
            plain_seed: dict[str, Any] = deepcopy(primary.config)
            plain_seed.pop("load_eviction_policies", None)
            with contextlib.suppress(Exception):
                seeds.append(Config(**plain_seed))
        # Streaming-store alternate: a pointwise output is written once, so
        # evict-first packet stores (``cute_store_policy="streaming"``,
        # ``st.global.cs``) keep a fresh output from displacing the inputs a
        # back-to-back call re-reads (4096x4096 bf16 add with a new output
        # per call: 16.5 -> 14.9 us on B200; the default store reads the
        # same with one reused buffer).  Seed-only alternate.
        if spec.supports_config_key("cute_store_policy"):
            streaming_seed: dict[str, Any] = deepcopy(primary.config)
            streaming_seed["cute_store_policy"] = "streaming"
            with contextlib.suppress(Exception):
                seeds.append(Config(**streaming_seed))
        # Resident-input alternate: l2_last only on the inputs that fit in L2
        # (a quarter each, half in total), default on the large streams.
        resident = _seed_load_policies(
            env, device_ir, partial(_resident_input_eviction_policies, env)
        )(primary)
        if resident is not None and resident != primary.config.get(
            "load_eviction_policies"
        ):
            resident_seed: dict[str, Any] = deepcopy(primary.config)
            resident_seed["load_eviction_policies"] = list(resident)
            with contextlib.suppress(Exception):
                seeds.append(Config(**resident_seed))
        # Wide-thread sibling (NT*2, one vector per thread): kernels whose
        # per-element pipeline is ALU-heavier (e.g. a broadcast gather's
        # per-element div/mod) prefer more threads over per-thread unroll
        # (bias_add 4096x50257: 3.0 -> 4.9 TB/s on B200).
        nt2 = nt * 2
        if nt2 <= 1024 and block % (nt2 * vec) == 0:
            wide_tile = tile_config(block, nt2)
            if wide_tile is not None:
                for base in base_variants:
                    seeds.append(Config.from_dict(deepcopy(base | wide_tile)))
        # Independent scalar chains can use one small packet per thread:
        # vector loads precede the packet's arithmetic and stores follow
        # it. Only 1-D tiles split FP32 width eight into two 128-bit transfers.
        # Keep wide/unrolled seeds as alternatives for bandwidth work.
        plain_packets: list[dict[str, Any]] = []
        for threads in (128, 256):
            for packet_width in (4, 8):
                if (extent % packet_width and not uneven) or (
                    len(candidates) > 1 and packet_width > full_vec
                ):
                    continue
                packet_tile = tile_config(threads * packet_width, threads)
                if packet_tile is None:
                    continue
                packet = deepcopy(primary.config) | packet_tile
                packet["cute_vector_widths"] = _seq_config_list(
                    spec.cute_vector_widths, {vec_block: packet_width}
                )
                seeds.append(Config.from_dict(packet))
                # Rows at device addresses are another launch's operands: the
                # kernel cannot tell who reads them next, and the hints the
                # primary's plain alternate drops are as much a guess on
                # these tiles.  Their full-width packets also come without
                # hints.  A gate over 2,048 rows of 6,144 bf16 columns at
                # device addresses, in a complete step on GB300: 459 us a
                # step at one packet a thread on 1,024 columns without
                # hints, 495 with them, 463 on the primary's two packets a
                # thread; over 24,576 rows 3,016, 3,501 and 3,080.
                if spec.cute_pointer_packet_sites and packet_width == full_vec:
                    plain_packet = deepcopy(packet)
                    # A kernel whose loads all name their policy has no hint
                    # to drop: the tile above is the plain one already.
                    if plain_packet.pop("load_eviction_policies", None):
                        seeds.append(Config.from_dict(plain_packet))
                    plain_packets.append(plain_packet)
        seeds.extend(cls._wide_row_packet_seeds(env, fact, candidates, vec_block))
        seeds.extend(
            cls._broadcast_hoist_seeds(env, device_ir, fact, candidates, vec_block)
        )
        seeds.extend(
            cls._realigned_row_seeds(env, candidates, vec_block, full_vec, primary)
        )
        if flatten and loads_gather_along(spec, vec_block):
            # A flattened tile of ``SCALAR_TILE_LANES`` elements a thread, one
            # at a time.  No load of such a kernel reads the tile at its
            # stride-1 position (a pooling window at a stride), so vector
            # lanes give the loads no packets: they pack the stores alone
            # and put every load under a select of its lane's mask.
            # On ``NT`` and half as many threads, with the hardware
            # extremum where the kernel folds one (the taps of a max
            # pooling): every search that ended on such a tile had it.
            extrema = (
                {"cute_fmnmx_extrema": True} if fmnmx_extrema_offered(spec) else {}
            )
            for threads in (cls.NT, cls.NT // 2):
                scalar_tile = tile_config(threads * cls.SCALAR_TILE_LANES, threads)
                if scalar_tile is None:
                    continue
                scalar = deepcopy(primary.config) | scalar_tile | extrema
                scalar["cute_vector_widths"] = _seq_config_list(
                    spec.cute_vector_widths, {vec_block: 1}
                )
                seeds.append(Config.from_dict(scalar))
        packet_tiles = cls._packet_tile_seeds(
            env, device_ir, fact, candidates, vec_block
        )
        if narrow:
            row_tiles = cls._row_tile_seeds(
                env, fact, candidates, vec_block, primary, flattened=flatten
            )
            if not flatten:
                # A packet tile below with the same layout already holds the
                # tile (with a y of 8, its rows on y walked in the same order).
                layouts = {_tile_layout(seed) for seed in packet_tiles}
                row_tiles = [
                    seed for seed in row_tiles if _tile_layout(seed) not in layouts
                ]
            seeds.extend(row_tiles)
        if spec.cute_proven_bounds_enabled:
            # Keep the complete existing family and its order. Add independent
            # true counterparts so ordinary cold search can compare the proof
            # with its original fallback, without changing the default config.
            seeds.extend(
                Config.from_dict(deepcopy(seed.config) | {"cute_proven_bounds": True})
                for seed in list(seeds)
                if not seed.config.get("cute_proven_bounds", False)
            )
        if (
            spec.cute_packet_prefetch_enabled
            and fact.storage_itemsize in (2, 4)
            and vec_block in spec.cute_lane_layouts.valid_block_ids()
        ):
            # Preserve the complete existing prefix, including its paired
            # bounds variants. Only add strided off/on siblings of existing
            # multi-packet tiles; do not invent new geometries or defaults.
            vector_pos = spec.cute_vector_widths.block_id_to_index(vec_block)
            for base in list(seeds):
                # A sunk vector loop's prefetch twin renders the same source
                # as its proven-bounds seed: it would only time a duplicate.
                if base.config.get("cute_proven_bounds") is not True or (
                    base.config.get("cute_vloop_sink")
                ):
                    continue
                block = math.prod(base.block_sizes)
                threads = math.prod(max(1, n) for n in base.num_threads)
                widths = base.config["cute_vector_widths"]
                assert isinstance(widths, list)
                width = widths[vector_pos]
                packet = threads * width
                if (
                    width not in (2, 4, 8)
                    or packet <= 0
                    or block < 2 * packet
                    or block % (2 * packet)
                ):
                    continue
                control = deepcopy(base.config)
                control["cute_lane_layouts"] = _seq_config_list(
                    spec.cute_lane_layouts, {vec_block: "strided"}
                )
                for values in (
                    control,
                    deepcopy(control) | {"cute_packet_prefetch": 2},
                ):
                    if all(values != previous.config for previous in seeds):
                        seeds.append(Config.from_dict(values))
        if spec.cute_rng_packet_enabled:
            # Keep the complete existing family in order. Explicit-uniform RNG
            # may reuse one Philox invocation across a vector packet; seed that
            # choice alongside the scalar path without changing stream policy
            # or relying on a later Boolean mutation to discover it.
            seeds.extend(
                Config.from_dict(deepcopy(seed.config) | {"cute_rng_packet": True})
                for seed in list(seeds)
                if not seed.config.get("cute_rng_packet", False)
            )
        # Last, so the families above keep their seeds and their order.
        seeds.extend(packet_tiles)
        seeds.extend(
            seed
            for seed in cls._masked_row_seeds(
                env, candidates, vec_block, primary, plain_packets
            )
            if all(seed.config != previous.config for previous in seeds)
        )
        if (
            proven_flat is not None
            and not flatten
            and narrow
            and index_group
            and vec == full_vec
            and spec.cute_proven_bounds_enabled
        ):
            assert flatten_group is not None
            proven_flat.extend(
                cls._proven_flat_tile_seeds(
                    env, flatten_group, vec_block, vec, tile_config
                )
            )
        return seeds

    @classmethod
    def _proven_flat_tile_seeds(
        cls,
        env: CompileEnvironment,
        flatten_group: Any,  # noqa: ANN401 - the FlattenLoopSpec of the group
        vec_block: int,
        vec: int,
        tile_config: Any,  # noqa: ANN401 - _tile_seed_configs' tile builder
    ) -> list[Config]:
        """The flattened tile of a group whose ``tile.index`` the kernel
        reads, under ``cute_proven_bounds``: one full packet of ``vec``
        lanes a thread on ``NT`` threads, with the default store policy and
        with streaming stores.

        Such a group keeps its tile seeds where its narrow stride-1 axis
        takes packets (``index_group`` in ``_tile_seed_configs``), and those
        are all the seeds it has: a row of 56 elements gives tiles of 64
        elements on 8 threads, one row a CTA.  With the bounds proven, a
        flattened packet takes its indices once at its base (the quotients,
        and the column as the base's remainder plus the lane), and the
        flattened tile is where cold searches of such a kernel end when they
        reach it.  Swin's padding of bf16 ``[8192, 49, 49]`` probabilities to
        ``[8192, 56, 56]`` (better-benchmark's amax_sum_821fb95bd167 and
        amax_sum_ac4bab3e35d2 on a GB300, the kernel behind the softmax that
        writes its input): twelve of fourteen cold searches ended on
        flattened tiles of 2048 or 4096 elements with proven bounds, at 13.5
        to 14.4 us whatever their shape, and two, whose first generations
        held no good member of that family, on row tiles at 15.0 and 16.1
        us; the tile seeds read 34.8 us or more.  As planted the seed reads
        14.4 us (2048 elements, one packet a thread; with two packets a
        thread 16.0 us).

        Planted for a row that takes full packets (``vec`` divides the
        stride-1 axis, so no packet crosses a row and the column is the
        base's remainder plus the lane; the caller checks that it is the
        dtype's full packet), a group whose every tile has a block size to
        set, and a tile the planner flattens (not one it keeps N-D whatever
        its ``flatten_loops`` entry, ``cute_nd_tile_loops``).  The tile
        seeds stay; the caller plants these behind every other family."""
        spec = env.config_spec
        group = list(flatten_group.block_ids)
        tiled = {item.block_id for item in spec.block_sizes}
        if not set(group) <= tiled or tuple(group) in spec.cute_nd_tile_loops:
            return []
        high = math.prod(
            spec.block_sizes.block_id_lookup(block_id)._fragment(spec).high
            for block_id in group
        )
        nt = cls.NT
        while nt * vec > high and nt > 1:
            nt //= 2
        if nt <= 1:
            return []
        tile = tile_config(nt * vec, nt, group)
        if tile is None:
            return []
        flat: dict[str, Any] = {
            **tile,
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths, {vec_block: vec}
            ),
            "flatten_loops": [item is flatten_group for item in spec.flatten_loops],
            "cute_proven_bounds": True,
        }
        seeds = [Config.from_dict(flat)]
        if spec.supports_config_key("cute_store_policy"):
            seeds.append(Config.from_dict(flat | {"cute_store_policy": "streaming"}))
        return seeds

    # The threads a row takes in a launch whose rows may all be off.
    MASKED_ROW_THREADS = 32

    @classmethod
    def _masked_row_seeds(
        cls,
        env: CompileEnvironment,
        candidates: list[int],
        vec_block: int,
        primary: Config,
        plain_packets: list[dict[str, Any]],
    ) -> list[Config]:
        """The tiles of a kernel whose packets through device pointers are
        masked (``cute_masked_packet_sites`` where those accesses take
        packets, ``cute_pointer_packet_sites``), with
        ``cute_masked_packets``.

        The knob puts each packet under the mask of its own access: a row
        whose masks are off moves nothing and runs nothing, where without it
        one false mask sends the row's fragment through the element loop.
        It is a field of such a kernel's search, off in every other seed;
        these name it.  A kernel whose index type gives its device pointers
        no packets has the field and none of these seeds.

        * The primary's tile without eviction hints, its bounds proven, its
          lanes strided where a thread has several packets: rows that move
          under masks of their own (a store only some launches need, a row
          gathered under one count and rewritten under another).
        * That tile on half the threads, where half is still a warp: a
          launch whose rows are off in most calls and compute when they are
          on.  A launch whose rows are all off pays for the blocks it starts
          and for their threads, not for bytes.
        * The one-packet tiles without hints (``plain_packets``): rows that
          compute under their masks in every call (a gate that renews one
          row of four in most epochs: 9.2 us a step over 2,048 rows of 6,144
          bf16 columns on 1,024 columns a block, 11.4 on the primary's
          tile).
        * Where the tile is the kernel's one free block and the rows are a
          grid axis of one row a tile, the tile on a warp a row with as many
          rows a CTA as divide the row count (``cute_tiles_per_block``): the
          cheapest launch of rows that are off, for rows that only move
          bytes when they are on.

        24,576 rows of 3,072 bf16 columns on GB300.  A gather in a complete
        call, nothing moving: 34 us at a block of 256 threads a row and 40
        more in the element loops under their false masks, 4 us a warp a
        row.  A gate of two such rows alone on a device, nothing moving and
        every row computing: 22.0 and 143.3 us at 128 threads a row, 17.7 and
        247.9 a warp a row with eight rows a CTA.
        """
        spec = env.config_spec
        if (
            not spec.cute_masked_packet_sites
            or not spec.cute_pointer_packet_sites
            or primary.config.get("flatten_loops")
            or vec_block not in spec.num_threads.valid_block_ids()
        ):
            return []
        base: dict[str, Any] = deepcopy(primary.config)
        base.pop("load_eviction_policies", None)
        if spec.cute_proven_bounds_enabled:
            base["cute_proven_bounds"] = True
        base[CUTE_MASKED_PACKETS_KEY] = True
        block = math.prod(primary.block_sizes)
        width = cast("list[int]", base["cute_vector_widths"])[
            spec.cute_vector_widths.block_id_to_index(vec_block)
        ]

        def tile(threads: int) -> dict[str, Any]:
            values = deepcopy(base)
            values["num_threads"] = _seq_config_list(
                spec.num_threads, {vec_block: threads}
            )
            if (
                block >= 2 * threads * width
                and vec_block in spec.cute_lane_layouts.valid_block_ids()
            ):
                values["cute_lane_layouts"] = _seq_config_list(
                    spec.cute_lane_layouts, {vec_block: "strided"}
                )
            return values

        threads = math.prod(max(1, count) for count in primary.num_threads)
        seeds = [Config.from_dict(tile(threads))]
        if threads >= 2 * cls.MASKED_ROW_THREADS:
            seeds.append(Config.from_dict(tile(threads // 2)))
        for packet in plain_packets:
            masked = deepcopy(packet)
            if spec.cute_proven_bounds_enabled:
                masked["cute_proven_bounds"] = True
            masked[CUTE_MASKED_PACKETS_KEY] = True
            seeds.append(Config.from_dict(masked))
        counts = spec.cute_tile_pack_counts
        if (
            len(candidates) == 1
            and counts
            and spec.supports_config_key("cute_tiles_per_block")
        ):
            packed = tile(min(cls.MASKED_ROW_THREADS, threads))
            pack = max(
                choice
                for choice in TILES_PER_BLOCK_CHOICES
                if all(count % choice == 0 for count in counts.values())
            )
            if pack > 1:
                packed["cute_tiles_per_block"] = pack
            seeds.append(Config.from_dict(packed))
        return seeds

    # N-D packet tile seed: the bytes of a lane's packet and the threads per
    # CTA and per warp; the CTAs-per-SM minimum of the twin, and the packets
    # an extremum has to fold for it (``_packet_tile_seeds``).
    PACKET_TILE_PACKET_BYTES = 16
    PACKET_TILE_THREADS = 128
    PACKET_TILE_WARP = 32
    PACKET_TILE_MIN_CTAS_PER_SM = 1
    PACKET_TILE_MIN_CTAS_LOADS = 8

    @classmethod
    def _packet_tile_seeds(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        fact: PointwiseElementwiseFact,
        candidates: list[int],
        vec_block: int,
    ) -> list[Config]:
        """A CTA of packets across several tile axes, threads in storage order.

        A kernel that gathers its loads through computed coordinates (a
        pooling window, a stencil) cannot flatten its tile axes, and its
        stride-1 axis is often too short for a CTA of packets (64 channels
        of a channels-last activation are eight 16-byte packets).  The
        primary then seeds one row of packets per CTA: eight threads each.
        Here the tile holds the largest power-of-two run of the row that
        divides it, one packet per thread, and the rest of the CTA's
        ``PACKET_TILE_THREADS`` threads take one element each of the next
        storage axes, the first of them filling the warp: a warp then loads
        whole runs of the stride-1 axis, the other axes keep a tile of one
        (no serial loop), and the loop order is the storage order, so the
        packet threads are thread x and the CTAs walk memory in order.  With
        the packet threads on another thread axis each warp's loads touch a
        fraction of many rows and every row is fetched by several warps
        (2.7x slower on the pool below).  The sibling puts every remaining
        thread on the next storage axis.

        The seeds carry ``cute_guarded_lanes`` (and ``cute_fmnmx_extrema``
        where the kernel has an fp32 extremum): one packet per thread only
        pays once a thread that the tile masks turn off skips its loads and
        the lanes carry no selects, so the family is seeded where that
        lowering applies (``guarded_lanes_offered``).  Like the other
        pointwise seeds they also set ``cute_proven_bounds`` where the
        kernel is offered it.  Inception-v3's 3x3
        max pooling over ``[128, 147, 147, 64]`` bf16
        (better-benchmark's pointwise_b0a24575ebc9), timed interleaved on
        B200: 72 us at tiles of ``[1, 4, 4, 64]`` with these knobs, 118 at
        the best config a search of 701 found without them, and 198 with
        the same tiles and W on thread x.  These tiles lie below the floor
        ``raise_grid_block_minimums`` puts under the search's block sizes
        where the grid is large, so the search reaches them through the
        seeds.

        Where one fp32 extremum folds ``PACKET_TILE_MIN_CTAS_LOADS`` packets
        of a lane or more (``extremum_packet_loads``: the nine taps of that
        pool) the first shape is seeded once more with
        ``cute_min_blocks_per_mp`` named, as the wide-row and broadcast-hoist
        seeds name it.  The taps are independent loads, and whether a lane
        has them all in flight is ptxas's choice.  Compiled for sm_100a at
        these tiles (bf16, fp16 and fp32 lanes; windows of one, two and
        three rows; 24, 64 and 192 channels):

        - up to five packet loads, the minimum changes nothing: the kernel's
          code is the seed's, byte for byte;
        - six and seven are issued together with or without it;
        - from eight on, ptxas left without a minimum issues five to seven
          of the loads, folds them and issues the rest (31 to 40 registers);
          with a minimum of 1 it issues them all before the first extremum
          (40 registers at eight loads, 44 to 48 at nine, 56 at twelve), and
          on that pool it does the same at 2, 3 and 4.

        So the twin is another kernel from eight packets on, and below that
        a duplicate of the seed, which is not seeded.  The extrema of
        widened half lanes assemble to packed half-precision instructions, a
        few per tap, so such a lane does little besides wait for its loads:
        that pool, flushed per call and without load hints, runs 2.0 us of
        70 faster with the minimum at equal tiles.  It is seeded because a
        search that meets these tiles only without a minimum may find one
        by mutating another tile and stay there.

        A window may also change the layout: the taps of a pooling window
        over a channels-last activation, stored into a channel-first buffer
        whose stride-1 axis is the image row.  The loads still take their
        packets along the channels, so a lane's values are stored one
        element each whatever the tiles, and which elements one store
        instruction of a warp writes is the thread layout's to choose.
        Where the stores agree on such a layout and the loads gather for
        them (``packet_tile_storage_order`` with
        ``layout_changing_gathers``), the same shapes are seeded with the
        packet threads on thread x and the other tiles behind them in the
        stores' order: the threads that fill the warp then run along the
        stores' stride-1 axis, and a store instruction writes one run of
        consecutive elements per packet thread (four runs of eight at four
        packet threads) where a warp filled along another axis writes 32
        elements on as many lines.  A 3x3 stride-2 max pooling of
        ``[128, 35, 35, 288]`` bf16 into 288 of the channels of a
        ``[128, 768, 17, 17]`` buffer (better-benchmark's
        pointwise_06377502b8f5), kernel time in its port on B200: 27 to 30
        us at tiles of ``[1, 1, 32, 32]`` (the image row on thread y)
        against 48 to 51 us at the pick of a search of 577 configs, which
        timed the packet threads on thread x in 23 of them and never under
        ``cute_guarded_lanes``.

        The loads gather (``gathers_for_stores``) where more of them run
        along the tiles than the kernel has stores of the tiles, the taps of
        a window with fewer outputs than taps however their coordinates are
        written, or where one of them reaches a tile through a computed
        coordinate (a strided window, a subsample, a copy through a view of
        a tile's index).  Stores through computed coordinates count as
        stores.  What is left has one load of the tiles themselves per
        store, a copy, and it is not seeded here:
        ``CuteTransposedStoreSeedsHeuristic`` reads the tiles of such a load
        and seeds the layouts that pack the stores, and one packet load per
        eight stored elements does not pay for scalar stores.  Timed on
        B200s with 288 bf16 channels into channel-first ``[288, 8960, 17]``
        buffers (one input set, two processes per GPU), these seeds against
        the best other compiler seed of the kernel:

        - a 3x3 stride-1 max window written ``tile.index + i``: 99 to 113
          us against 291, a transposed-store seed (that family reads the
          tile of ``tile.index + i`` and takes the window for a copy);
        - the maxima of every two image rows, ``x[2h]`` and ``x[2h + 1]``,
          a window along H alone (W, the stores' stride-1 tile, is read
          through its tile): 94 to 98 us against 406 to 422;
        - the sum of two activations under a row mask: 94 to 100 us against
          285 to 295;
        - every other image row, one load: 82 to 84 us against 379 to 394;
        - two or three taps written ``tile.index + i``, which the
          transposed-store family seeds too: two and three along the image
          row 85 to 88 and 88 to 91 us, behind that family's 60 to 62 and
          76 to 78, and an image row and the next 84 to 88 behind 60 to 62,
          so such a search starts from both families;
        - one load of the tiles per store, seeded for the measurement only:
          a copy one column over (``tile.index + 1``) 84 to 86 us against
          the 50 to 52 of its transposed-store seed, two such copies in one
          kernel 162 to 173 against 95 to 100, and the maximum and the
          minimum of two neighbors, to a buffer each, 160 to 168 against
          132 to 138.

        The minimum is a twin's, not the seed's own, and only the packets an
        extremum folds itself count: a lane whose packets reach the extremum
        through other arithmetic, or that has no extremum (an average
        pooling's sum), gets no twin, because there the split is often the
        faster code: the 3x3 average pooling of pointwise_2fd75199c31d (nine
        masked taps, a sum and a count division per lane) runs 33.5 us
        without a minimum (40 registers, 12 CTAs per SM) and 35.4 with one
        (48 registers, 10 CTAs).
        """
        spec = env.config_spec
        if not guarded_lanes_offered(spec) or len(candidates) < 2:
            return []
        layout = cls._packet_layout(
            env,
            fact,
            candidates,
            vec_block,
            cls.PACKET_TILE_PACKET_BYTES,
            cls.PACKET_TILE_THREADS,
        )
        # The packet block, then the other tiles as the stores lay them out:
        # the storage order where the packets are the stores' stride-1 axis.
        storage = packet_tile_storage_order(
            spec, candidates, vec_block, layout_changing_gathers=True
        )
        if (
            layout is None
            or storage is None
            or len(spec.loop_orders) != 1
            or not loads_take_packets(spec, vec_block)
        ):
            return []
        order_spec = spec.loop_orders[0]
        if set(order_spec.block_ids) != set(candidates):
            return []
        vec, inner, _, fragments = layout
        # The largest power-of-two tile that divides the row: no thread of
        # the packet axis is masked off.
        tile = min(inner & -inner, cls.PACKET_TILE_THREADS * vec)
        lanes = tile // vec
        if not fragments[vec_block].low <= tile <= fragments[vec_block].high:
            return []
        rest = cls.PACKET_TILE_THREADS // lanes
        fill = min(rest, max(1, cls.PACKET_TILE_WARP // lanes))
        shapes = [(fill, rest // fill), (rest, 1)] if len(storage) > 2 else [(rest, 1)]
        ids = list(order_spec.block_ids)
        knobs: dict[str, Any] = {"cute_guarded_lanes": True}
        if fmnmx_extrema_offered(spec):
            knobs["cute_fmnmx_extrema"] = True
        if spec.cute_proven_bounds_enabled:
            knobs["cute_proven_bounds"] = True
        n_evict = (
            spec.load_eviction_policies.length
            if spec.supports_config_key("load_eviction_policies")
            else 0
        )
        hinted = bool(n_evict) and "l2_last" in get_valid_eviction_policies(env.backend)
        seeds: list[Config] = []
        for index, shape in enumerate(dict.fromkeys(shapes)):
            threads = {vec_block: lanes}
            for axis, count in zip(storage[1:], shape, strict=False):
                threads[axis] = min(count, fragments[axis].high)
            values: dict[str, Any] = {
                "block_sizes": _seq_config_list(
                    spec.block_sizes,
                    {**dict.fromkeys(candidates, 1), **threads, vec_block: tile},
                ),
                "num_threads": _seq_config_list(spec.num_threads, threads),
                "cute_vector_widths": _seq_config_list(
                    spec.cute_vector_widths, {vec_block: vec}
                ),
                "loop_orders": [[ids.index(block_id) for block_id in storage]],
                **knobs,
            }
            seeds.append(Config.from_dict(values))
            if index == 0 and hinted:
                # The first shape's hinted twin, as the primary seeds it.
                seeds.append(
                    Config.from_dict(
                        deepcopy(values)
                        | {"load_eviction_policies": ["l2_last"] * n_evict}
                    )
                )
        folded = extremum_packet_loads(device_ir, vec_block)
        if folded >= cls.PACKET_TILE_MIN_CTAS_LOADS and spec.supports_config_key(
            "cute_min_blocks_per_mp"
        ):
            # An extremum of enough packets that ptxas splits their loads:
            # the first shape again with the register budget to issue them
            # together (docstring).  Last, so the seeds above keep their
            # places.
            seeds.append(
                Config.from_dict(
                    deepcopy(seeds[0].config)
                    | {"cute_min_blocks_per_mp": cls.PACKET_TILE_MIN_CTAS_PER_SM}
                )
            )
        return seeds

    # Component-packet seeds: the threads per CTA of each.  Their dtypes are
    # the lowering's own list (``target_facts.COMPONENT_PACKET_DTYPES``).
    COMPONENT_PACKET_THREADS = (128, 256)

    @classmethod
    def _component_packet_seeds(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        """One component packet per thread for a store that a tile's last two
        axes index along a lane dim and its components.

        ``out[tile_e, tile_c]`` on a tensor with K contiguous elements per
        element of ``tile_e``'s dim (``select_scatter`` into the real parts of
        ``[elements, 2]`` pairs) stores scalars however the components are
        laid out on threads, and a vector loop over the K components stores
        one small packet per element.  The lowering stores one packet per V
        elements when a thread walks all K components of its V-wide lanes
        (``cute/memory_ops._cute_component_store_ctx``), a layout the
        contiguous-axis seeds above never take: they tile and thread the
        component axis.  These seeds give each of
        ``COMPONENT_PACKET_THREADS`` threads one packet of the device's
        widest store (V elements of K components), the component tile whole
        on the thread and innermost in the loop order.  On B200 that layout
        beat the best one a search found without the packet on
        better-benchmark's sum_sum_sum_907cbb3d9f19 (12.6M fp32 pairs, timed
        in its graph); that study's hand kernels read no better at 8
        elements per thread and worse at 32 threads per CTA.

        Under a third axis the lane follows it in one seed and comes first in
        another, which lets neighboring threads store packets of one row.  A
        third axis with a fixed block size gets the first of the two alone.

        The store's layout decides: its last two subscripts are distinct
        tiles of one loop order, the last on a unit-stride dim that its
        largest block covers, the lane's stride that dim's extent, and the
        components of one element fewer than a 16-byte packet (eight bf16
        heads fill one: a vector loop over them already stores and loads
        whole packets, which this layout would trade for scalar loads).

        A seed is planted only where the store itself fits the packet: its
        dtype is one the lowering packs (fp16, bf16, fp32), its subscript
        has no new axis (``out[None, tile_e, tile_c]`` keeps scalar stores),
        and the lane's extent is a known multiple of the seed's vector
        width, the proof the lowering asks of a chunk that must not straddle
        the extent (``BlockSizeInfo.known_multiple``: a run-time extent
        proves nothing).
        What the lowering proves on the kernel around the store is not
        checked here.  A lane body that also reads the tensor
        (``x[tile_e, tile_c] = x[tile_e, tile_c] * 2``) and a caller's view
        whose base or rows are not aligned to the packet keep their scalar
        stores (``component_group_refusal``, ``_cute_component_store_ctx``):
        such a kernel's seeds are this thread layout with scalar stores.
        The seeds set no key whose search choices follow from a seed, so the
        structural fingerprint is the same with and without them.

        A kernel of several root grids gets none: a seed sizes the store's
        tile alone and would leave every other root at its default blocks,
        where the multi-root seeds (``_multi_root_seed_configs``) size each
        root.
        """
        spec = env.config_spec
        if spec.matmul_facts or len(device_ir.phases) > 1:
            return []
        if spec.kernel_grid_fact is not None and len(spec.kernel_grid_fact.roots) > 1:
            return []
        tiled = (
            set(spec.block_sizes.valid_block_ids())
            & set(spec.num_threads.valid_block_ids())
            & set(spec.cute_vector_widths.valid_block_ids())
        )
        # The lowering's limit on a component packet
        # (``_cute_component_store_ctx``).
        max_bytes = target_facts.widest_packet_bytes(spec.target_device_capability)
        seeds: list[Config] = []
        for fact in spec.memory_op_facts:
            blocks = fact.subscript_block_ids
            if (
                fact.kind != "store"
                or fact.dtype is None
                or fact.dtype not in target_facts.COMPONENT_PACKET_DTYPES
                or fact.ndim < 2
                or len(blocks) != fact.ndim
                or len(fact.subscript_strides) != fact.ndim
                or len(fact.subscript_extents) != fact.ndim
                # The lowering takes no component packet under a new axis
                # (``_cute_component_store_ctx``).
                or fact.new_axes
            ):
                continue
            lane, component = blocks[-2], blocks[-1]
            components = fact.subscript_extents[-1]
            if (
                lane is None
                or component is None
                or lane == component
                or not {lane, component} <= tiled
                or fact.subscript_strides[-1] != 1
                or fact.subscript_strides[-2] != components
                or components < 2
                or components * fact.dtype.itemsize >= 16
            ):
                continue
            order = next(
                (
                    item
                    for item in spec.loop_orders
                    if {lane, component} <= set(item.block_ids)
                ),
                None,
            )
            component_sizes = spec.block_sizes.block_id_lookup(component)._fragment(
                spec
            )
            lane_sizes = spec.block_sizes.block_id_lookup(lane)._fragment(spec)
            width = max_bytes // (components * fact.dtype.itemsize)
            choices = cast(
                "tuple[int, ...]",
                spec.cute_vector_widths.block_id_lookup(lane)._fragment(spec).choices,
            )
            lane_extent = env.block_sizes[lane].size
            if (
                order is None
                or component_sizes.high != components
                or width < 2
                or width not in choices
                # ``BlockSizeInfo.known_multiple``'s proof, asked of the
                # environment the heuristic was given: the seeds are also
                # read from a bound kernel, where no environment is current.
                or not isinstance(lane_extent, (int, torch.SymInt))
                or not env.known_multiple(_to_sympy(lane_extent), width)
            ):
                continue
            # Lane and components innermost, in that order; the other axes
            # of the tile keep their places. The second seed of each thread
            # count has them between the two.
            positions = [
                index
                for index, block_id in enumerate(order.block_ids)
                if block_id not in (lane, component)
            ]
            inner = [order.block_ids.index(lane), order.block_ids.index(component)]
            for threads in cls.COMPONENT_PACKET_THREADS:
                block = max(lane_sizes.low, min(lane_sizes.high, threads * width))
                block = 1 << (block.bit_length() - 1)
                if block % width or block // width < 2:
                    continue
                threads = min(threads, block // width)
                sizes = {
                    block_id: cast(
                        "int",
                        spec.block_sizes.block_id_lookup(block_id)
                        ._fragment(spec)
                        .default(),
                    )
                    for block_id in spec.block_sizes.valid_block_ids()
                }
                sizes.update({lane: block, component: components})
                seeds.append(
                    cls._component_packet_seed(
                        spec, order, [*positions, *inner], sizes, lane, threads, width
                    )
                )
                rows = [order.block_ids[position] for position in positions]
                if not set(rows) <= sizes.keys():
                    # (rows of a fixed block size cannot get a thread each)
                    continue
                # Neighboring threads take the first loop. In [rows, lane, components]
                # a warp stores a column of 32 rows, and in [lane, rows, components] the
                # packets of one row side by side:
                #
                #     # out[tile_z, tile_y, tile_x], [131072, 64, 2] on 16 x 64 x 2
                #     indices_0 = tile_offset_0 + thread_idx()[0]        [0, 1, 2]
                #     lane_base_1 = tile_offset_1 + thread_idx()[0] * 8  [1, 0, 2]
                #
                # Each row needs a thread there, as a loop over rows inside the one over
                # the lane stores the elements one by one.
                left = MAX_THREADS_PER_BLOCK // threads
                for block_id in reversed(rows):
                    sizes[block_id] = min(sizes[block_id], left)
                    left //= sizes[block_id]
                turned = [inner[0], *positions, inner[1]]
                seeds.append(
                    cls._component_packet_seed(
                        spec, order, turned, sizes, lane, threads, width
                    )
                )
        return dedupe_configs(seeds)

    @staticmethod
    def _component_packet_seed(
        spec: ConfigSpec,
        order: LoopOrderSpec,
        positions: list[int],
        sizes: dict[int, int],
        lane: int,
        threads: int,
        width: int,
    ) -> Config:
        component = order.block_ids[positions[-1]]
        return Config.from_dict(
            {
                "block_sizes": _seq_config_list(spec.block_sizes, sizes),
                "num_threads": _seq_config_list(
                    spec.num_threads, {lane: threads, component: 1}
                ),
                "cute_vector_widths": _seq_config_list(
                    spec.cute_vector_widths, {lane: width, component: 1}
                ),
                "loop_orders": _seq_config_list(
                    spec.loop_orders, {order.block_id: positions}
                ),
            }
        )

    # Row-tile seed: the bytes of a lane's packet, the fewest lanes a row
    # spans, the most of the row's tile that may be masked off, and the
    # threads per CTA.
    ROW_TILE_PACKET_BYTES = 16
    ROW_TILE_MIN_LANES = 32
    ROW_TILE_MASKED_FRACTION = 1 / 8
    ROW_TILE_THREADS = 128

    @classmethod
    def _row_tile_seeds(
        cls,
        env: CompileEnvironment,
        fact: PointwiseElementwiseFact,
        candidates: list[int],
        vec_block: int,
        primary: Config,
        *,
        flattened: bool,
    ) -> list[Config]:
        """One tile per row of a contiguous axis too narrow for the CTA.

        The primary flattens the tile axes into one when the contiguous axis
        cannot supply a CTA of packets.  Each element of a flattened tile
        then takes its indices from a division and a remainder of its offset
        by the row length, a multiply-high sequence for a length that is no
        power of two, and loads an operand broadcast over an outer axis as
        one scalar per lane, which also keeps ``cute_pair_lane_math`` from
        pairing the lanes.  Here a tile holds a whole row instead (its length
        rounded up to a power of two, with at most
        ``ROW_TILE_MASKED_FRACTION`` of the tile masked off), one packet per
        thread across it, and the rest of the CTA's ``ROW_TILE_THREADS``
        threads take one row each of the innermost outer axis long enough
        for them, the other axes a tile of one: the indices are the
        threads', operands indexed by the rows load once per row and the
        broadcast ones as packets, and the seed pairs the lanes' fp32 math.
        gpt-oss's sink-softmax normalize over ``[64, 1000, 1000]`` bf16
        (better-benchmark's max_amax_sum_66e6dc6d2131), timed interleaved
        on B200: 70 us at this seed (a row per 128-thread CTA; 72 at two rows
        per 256-thread CTA, 78 of them without the pairing), 94-138 at the
        flattened seeds and 94 at the run6 sweep's config.  These tiles lie
        below the floor that ``raise_grid_block_minimums`` puts under the
        search's block sizes (its CTAs exceed the grid budget), so the
        search reaches them only through this seed; its tiles of 16 rows
        ran 100-123 us.

        A primary that keeps the tile axes (``flattened`` False: the group
        reads its tile indices, or has no flatten group) tiles the contiguous
        axis alone, so a narrow axis leaves its CTA a few threads: a Swin
        window shift over ``[57344, 7, 128]`` bf16 (better-benchmark's
        var_mean_a4aad49412c5_2038fe94) got CTAs of 16 threads, one packet
        each.  There the row tile fills the CTA from the outer axes for a row
        whose tile takes fewer packets than a warp has threads, the rows the
        primary's CTA leaves part of its warp idle on: no flat offset is
        decoded, so a
        power-of-two row and a row of fewer than ``ROW_TILE_MIN_LANES`` lanes
        take it too, and the rows go to the innermost outer axis whose
        extent they divide (a 7-wide one would leave an eighth of the CTA
        masked off), else to the one the flattened case takes, and the tile
        walks its contiguous axis fastest (its lanes on thread x).  A row
        whose tile takes a warp of packets or more gets none: the primary's
        CTA fills its
        warps, and its rows per CTA are the search's to tune: planted there
        anyway, the 128-thread tile pulled searches into slower landings (the
        same window shift at 256 channels, 32 packets a row, and kernels of
        32 to 64 packets a row such as better-benchmark's
        sum_20ba1158c4b0_ee4b9eab and var_mean_5ec2187b5869_3b387564).
        ``_tile_seed_configs`` plants no row tile a packet tile of the same
        layout holds.
        """
        spec = env.config_spec
        layout = cls._packet_layout(
            env, fact, candidates, vec_block, cls.ROW_TILE_PACKET_BYTES, cls.NT
        )
        if layout is None or len(candidates) < 2:
            return []
        vec, inner, _, fragments = layout
        row_tile = next_power_of_2(inner)
        lanes = row_tile // vec
        if (
            # A power-of-two row splits a flat offset with shifts and masks.
            (flattened and row_tile == inner)
            or row_tile - inner > row_tile * cls.ROW_TILE_MASKED_FRACTION
            or (flattened and lanes < cls.ROW_TILE_MIN_LANES)
            or not fragments[vec_block].low <= row_tile <= fragments[vec_block].high
        ):
            return []
        if not flattened and lanes >= WARP_THREADS:
            # A row whose tile takes a warp of packets or more: the primary's
            # CTA fills its warps.
            return []
        # A row narrower than the primary's CTA of packets spans fewer than
        # ``NT`` lanes, a power of two: at most ``ROW_TILE_THREADS``.
        rows = cls.ROW_TILE_THREADS // lanes
        fitting = [
            axis for axis in reversed(candidates[:-1]) if rows <= fragments[axis].high
        ]
        outer = next(
            (
                axis
                for axis in fitting
                if not flattened
                and spec.block_sizes.block_id_lookup(axis).size_hint % rows == 0
            ),
            fitting[0] if fitting else None,
        )
        if outer is None:
            return []
        tiles = dict.fromkeys(candidates, 1)
        values: dict[str, Any] = {
            "block_sizes": _seq_config_list(
                spec.block_sizes, {**tiles, outer: rows, vec_block: row_tile}
            ),
            "num_threads": _seq_config_list(
                spec.num_threads, {**tiles, outer: rows, vec_block: lanes}
            ),
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths, {vec_block: vec}
            ),
        }
        evictions = primary.config.get("load_eviction_policies")
        if evictions:
            # The seed owns its list (seeds must not alias each other).
            values["load_eviction_policies"] = deepcopy(evictions)
        if spec.cute_pair_lane_math_sites:
            values["cute_pair_lane_math"] = True
        if not flattened and (orders := _reversed_root_loop_orders(env)) is not None:
            # Several rows share the CTA: walk the contiguous axis fastest, so
            # that its lanes are thread x and a warp reads whole rows (the
            # identity order puts the rows on thread x: a warp then reads 64
            # bytes of each of 8 rows), as the packet tiles above do.
            values["loop_orders"] = orders
        seeds = [Config(**values)]
        shared = cls._row_tile_shared_axis(spec, candidates, vec_block, outer, rows)
        if (
            # (the tile of a flattened primary, which the second seed was
            # timed on: a primary that keeps its tile axes has the one seed)
            flattened
            and shared is not None
            and fragments[shared].high >= cls.ROW_TILE_SHARED_ROWS
            and spec.supports_config_key(CUTE_COMPILER_PIPELINE_KEY)
        ):
            # Each thread walks ``ROW_TILE_SHARED_ROWS`` rows of an axis that
            # a packet operand does not index, at its packet position: that
            # operand's packets come from L1 after the first row and a CTA
            # launch covers the rows.  Under the default pipeline the load of
            # an operand indexed by the rows is issued where its value is
            # first used, a row's divisor in the middle of the lanes, and
            # every row of the thread waits for it there; opt2 keeps the
            # loads ahead of the arithmetic.  The gain needs both, and either
            # alone reads level with the seed above, so a search that starts
            # there finds the pair only by chance: of three cold searches of
            # gpt-oss's sink-softmax normalize one left for tiles of 16 rows
            # of the other outer axis (better-benchmark's
            # max_amax_sum_bbcd2529e855, ``[64, 1000, 1000]`` bf16, in its
            # port on a GB300: 50.0 us at the seed above, 49.3 with four
            # shared rows, 50.0 with opt2, 44.3 with both; 46.3 at 16 rows of
            # the other axis).
            shared_values = deepcopy(values)
            shared_values["block_sizes"] = _seq_config_list(
                spec.block_sizes,
                {
                    **tiles,
                    outer: rows,
                    shared: cls.ROW_TILE_SHARED_ROWS,
                    vec_block: row_tile,
                },
            )
            shared_values[CUTE_COMPILER_PIPELINE_KEY] = "opt2"
            seeds.append(Config(**shared_values))
        return seeds

    # Rows of the shared axis a thread walks in the second row-tile seed.
    ROW_TILE_SHARED_ROWS = 4

    @staticmethod
    def _row_tile_shared_axis(
        spec: ConfigSpec, candidates: list[int], vec_block: int, outer: int, rows: int
    ) -> int | None:
        """The outer axis of a row tile whose rows share a packet operand: one
        that a load along the vector axis does not index (and that gathers
        nothing), the axis the fewest loads index first, the outermost on a
        tie.  None when there is no such axis, or it is the axis that already
        holds the CTA's rows."""
        loads = [
            set(op.subscript_block_ids)
            for op in spec.memory_op_facts
            if op.kind == "load"
        ]
        axes = candidates[:-1]
        for axis in sorted(
            axes, key=lambda bid: (sum(bid in ids for ids in loads), axes.index(bid))
        ):
            if any(
                vec_block in ids and axis not in ids and None not in ids
                for ids in loads
            ):
                return None if axis == outer and rows > 1 else axis
        return None

    # Wide row packets: bytes per lane load, lanes across the contiguous axis,
    # packet loads hoisted per thread, and the CTA's thread budget.
    WIDE_PACKET_BYTES = 32
    WIDE_PACKET_LANES = 8
    WIDE_PACKET_LOADS = 4
    WIDE_PACKET_THREADS = 256

    @classmethod
    def streamed_binary_default(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        """Four 16-byte packets per thread for two streamed bf16 operands.

        The scalar tile walks the rows on thread x, so each lane reads a
        separate sector. Put eight lanes across each row: 128 contiguous
        bytes per row per load, with half the load payload per thread of the
        32-byte packets seeded for gathers. Keep the ordinary default for
        partial tiles, broadcasts, gathers and inputs that fit in L2.
        """
        spec = env.config_spec
        if (
            spec.target_device_capability != (10, 7)
            or not env.settings.static_shapes
            or env.settings.autotune_config_overrides
            or len(spec.pointwise_facts) != 1
            or len(spec.block_sizes) != 2
            or len(device_ir.graphs) != 1
            or device_ir.host_function is None
            or len(spec.memory_op_facts) != 3
            or spec.load_eviction_policies.length != 2
        ):
            return None
        axes = tuple(item.block_id for item in spec.block_sizes)
        row, col = axes
        m = _cute_static_block_extent(env, row)
        n = _cute_static_block_extent(env, col)
        if (
            m is None
            or n is None
            or m * n * torch.bfloat16.itemsize <= _device_l2_bytes(env)
            or spec.cute_tile_loop_paths != ((axes,),)
            or any(
                op.dtype != torch.bfloat16
                or op.subscript_block_ids != axes
                or op.subscript_extents != (m, n)
                or op.subscript_strides != (n, 1)
                for op in spec.memory_op_facts
            )
        ):
            return None
        # Only two direct, unmasked loads, a binary operation, and its store.
        body = [
            node
            for node in device_ir.graphs[0].graph.nodes
            if node.op != "output" and node.target not in (_host_tensor, _get_symnode)
        ]
        if len(body) != 4:
            return None
        x, y, op, store = body
        if (
            x.target is not language_load
            or y.target is not language_load
            or store.target is not language_store
            or op.target
            not in (
                torch.ops.aten.add.Tensor,
                torch.ops.aten.sub.Tensor,
                torch.ops.aten.mul.Tensor,
            )
            or op.args != (x, y)
            or store.args[2] is not op
            or any(v is not None for v in (*x.args[2:], *y.args[2:], *store.args[3:]))
        ):
            return None
        # Import here because the column seeds use the tile helpers above.
        from .cute_column_per_sm import _reads_own_base

        with device_ir.host_function:
            for access in (x, y, store):
                operand = node_tensor(access.args[0])
                if (
                    operand is None
                    or not _reads_own_base(env, operand)
                    or not flat_gather_lane.base_aligned_for_seed(env, operand, 16)
                ):
                    return None
        packets = cls._wide_row_packet_seeds(
            env, spec.pointwise_facts[0], list(axes), col, packet_bytes=16
        )
        if not packets or packets[0].block_sizes != [32, 256] or m % 32 or n % 256:
            return None
        return Config.from_dict(
            packets[0].config | {"load_eviction_policies": ["l1_l2_last"] * 2}
        )

    @classmethod
    def _wide_row_packet_seeds(
        cls,
        env: CompileEnvironment,
        fact: PointwiseElementwiseFact,
        candidates: list[int],
        vec_block: int,
        *,
        packet_bytes: int = WIDE_PACKET_BYTES,
    ) -> list[Config]:
        """Rows of packets with the register budget to keep them in flight.

        A two-axis pointwise kernel whose rows are gathered or streamed
        (embedding: ``weight[idx, tile_e]``) is bandwidth-bound on the row
        reads. Eight lanes cover 256 bytes of a gathered row with 32-byte
        packets or 128 bytes of an SM107 binary row with 16-byte packets.
        Each thread hoists four loads, with 32 rows per CTA at eight lanes.
        The seed carries ``cute_min_blocks_per_mp=1`` so ptxas keeps
        the four packets in registers instead of capping them for occupancy
        (embedding s1 on B200: 4.44 us with the hint, 5.51 without), and a
        ``cute_pdl`` twin (another 0.2 us back to back).
        """
        spec = env.config_spec
        if len(candidates) != 2:
            return []
        layout = cls._packet_layout(
            env,
            fact,
            candidates,
            vec_block,
            packet_bytes,
            cls.WIDE_PACKET_LANES,
        )
        if layout is None or not spec.supports_config_key("cute_min_blocks_per_mp"):
            return []
        outer_block = candidates[0]
        vec, inner, lanes, fragments = layout
        # Block sizes and thread counts must be powers of two. Rounding down
        # keeps the caps (no more lanes than the row has packets, no tile wider
        # than the row), so only a row's last tile is ragged; the search times
        # this seed beside the others, and the doubled tile is one neighbor
        # step from it.
        inner_tile = prev_power_of_2(inner, lanes * vec * cls.WIDE_PACKET_LOADS)
        rows = cls.WIDE_PACKET_THREADS // lanes
        rows = max(fragments[outer_block].low, min(rows, fragments[outer_block].high))
        if not fragments[vec_block].low <= inner_tile <= fragments[vec_block].high:
            return []
        base: dict[str, Any] = {
            "block_sizes": _seq_config_list(
                spec.block_sizes, {outer_block: rows, vec_block: inner_tile}
            ),
            "num_threads": _seq_config_list(
                spec.num_threads, {outer_block: rows, vec_block: lanes}
            ),
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths, {vec_block: vec}
            ),
            "cute_min_blocks_per_mp": 1,
        }
        if vec_block in spec.cute_lane_layouts.valid_block_ids():
            base["cute_lane_layouts"] = _seq_config_list(
                spec.cute_lane_layouts, {vec_block: "strided"}
            )
        # Rows in memory order: the contiguous axis is the fastest CTA axis
        # (embedding s1: 5.7 us with the default order, 4.5 reversed).
        reversed_orders = _reversed_root_loop_orders(env)
        if reversed_orders is not None:
            base["loop_orders"] = reversed_orders
        variants = [base]
        dependent = _dependent_launch(spec)
        if dependent:
            # The twin owns its lists (seeds must not alias each other).
            variants.append(deepcopy(base) | dependent)
        return [Config(**values) for values in variants]

    @classmethod
    def _packet_layout(
        cls,
        env: CompileEnvironment,
        fact: PointwiseElementwiseFact,
        candidates: list[int],
        vec_block: int,
        packet_bytes: int,
        lanes_cap: int,
    ) -> tuple[int, int, int, dict[int, BlockSizeFragment]] | None:
        """The packet layout along the contiguous axis: the vector width of
        a ``packet_bytes`` packet, the axis's extent, the lanes across it (a
        power of two, at most ``lanes_cap`` and the packets a row holds) and
        every axis's block-size fragment; None unless the contiguous axis is
        the inner of the threaded axes and its extent takes whole packets."""
        spec = env.config_spec
        if (
            vec_block != candidates[-1]
            or fact.storage_itemsize <= 0
            or vec_block not in spec.cute_vector_widths.valid_block_ids()
            or not set(spec.num_threads.valid_block_ids()).issuperset(candidates)
        ):
            return None
        vec = packet_bytes // fact.storage_itemsize
        choices = {
            cast("int", value)
            for value in spec.cute_vector_widths.block_id_lookup(vec_block)
            ._fragment(spec)
            .choices
        }
        inner = spec.block_sizes.block_id_lookup(vec_block).size_hint
        if vec not in choices or inner % vec:
            return None
        fragments = {
            bid: spec.block_sizes.block_id_lookup(bid)._fragment(spec)
            for bid in candidates
        }
        lanes = prev_power_of_2(inner // vec, lanes_cap)
        return vec, inner, lanes, fragments

    # Broadcast-hoist seed: rows per thread, the CTAs-per-SM hint, the
    # lane-unroll block the rows load in, bytes per lane load, lanes across the
    # contiguous axis and threads per CTA.
    HOIST_ROWS_PER_THREAD = 8
    HOIST_CTAS_PER_SM = 3
    HOIST_LANE_UNROLL = HOIST_ROWS_PER_THREAD
    HOIST_PACKET_BYTES = 16
    HOIST_LANES = 16
    HOIST_THREADS = 128

    @classmethod
    def _broadcast_hoist_seeds(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        fact: PointwiseElementwiseFact,
        candidates: list[int],
        vec_block: int,
    ) -> list[Config]:
        """Several rows per thread, so operands that do not vary over the rows
        load once per thread.

        A pointwise kernel that reads operands indexed by the contiguous axis
        but not by its rows (a BatchNorm epilogue's ``mean[tile_c]``,
        ``weight[tile_c]``, ...) reloads them for every row under the
        one-row-per-thread seeds above. Here each thread owns one 16-byte
        packet column over several rows: ``cute_vloop_sink`` hoists those
        loads and their arithmetic out of the row loop into fragments, and
        ``cute_lane_unroll`` issues the rows' loads before any is consumed.
        The rows are the outer axis the fewest loads index (the innermost on
        a tie); another outer axis takes its smallest tile, a thread per
        element: ConvNeXt-V2's GELU + GRN apply over ``[n, hw, c]`` reads
        ``gx[tile_n, tile_c] / denom[tile_n]``, ``beta[tile_c]`` and
        ``gamma[tile_c]``, none of them per spatial row, so the rows are
        ``hw`` and ``n`` takes its smallest tile.  That smallest tile grows
        with the grid (16 images of a 512-image batch), so where the other
        axes leave the rows no thread, or the rows do not fit their axis,
        the next outer axis in that order takes the rows instead.  On a 3-D
        tile where no outer axis fits with the search floors
        ``fragments[other].low``, the innermost outer axis ``outer[-1]``
        (consecutive rows right above ``vec_block``) is retried with the outer
        batch axis at its true ``min_size`` (e.g. one image per CTA), provided
        ``HOIST_ROWS_PER_THREAD`` rows per thread fit on ``outer[-1]``; on
        512x196x256 bf16 GRN apply, that ``[1, 64, 128]`` seed runs 1.99x
        faster than the flattened seed on H100 (45.4 vs 90.4 us).  Where none
        fits there is no seed: a thread walking the other axes' smallest tiles
        instead holds 1024 elements (16 query rows of gpt-oss's sink softmax
        under 8 heads), and that softmax's normalize ran 5.7x slower than its
        autotuned config.  The seed is the layout and CTAs-per-SM hint that
        cold full autotunes of repvgg's BatchNorm epilogue converged on.  When
        the kernel also has pairable fp32 calls or division math on
        SM100+ (``spec.cute_pair_lane_math_sites`` and
        ``has_pairable_calls``), a second sibling seed is appended
        with ``cute_pair_lane_math=True``, half the per-thread row unroll, and
        uncapped ``cute_min_blocks_per_mp`` so live fp32 intermediates do not
        spill; the first seed then sets ``cute_pair_lane_math=False``, since
        the knob is on where a config leaves it out and that seed's unroll
        and hint are the scalar lanes'.
        """
        spec = env.config_spec
        # One axis leaves no outer axis to hold the rows: no layout to search.
        # An axis an inner device loop tiles leaves the sinking pass, which
        # sinks the vector loop of a grid tile, nothing to sink.
        if (
            len(candidates) < 2
            or not set(candidates) <= set(spec.grid_block_ids)
            or not spec.supports_config_key("cute_vloop_sink")
            or not spec.supports_config_key("cute_lane_unroll")
        ):
            return []
        layout = cls._packet_layout(
            env, fact, candidates, vec_block, cls.HOIST_PACKET_BYTES, cls.HOIST_LANES
        )
        if layout is None:
            return []
        vec, _, lanes, fragments = layout
        if lanes < 2:
            # A row of one packet leaves the sinking pass no vector loop to
            # sink, and the seed would run the knob-off scalar code.
            return []
        if not fragments[vec_block].low <= lanes * vec <= fragments[vec_block].high:
            return []
        outer = candidates[:-1]
        loads = [
            set(op.subscript_block_ids)
            for op in spec.memory_op_facts
            if op.kind == "load"
        ]
        # The fewest loads first, the innermost axis first on a tie.
        order = sorted(
            outer,
            key=lambda bid: (sum(bid in ids for ids in loads), -outer.index(bid)),
        )
        row_bound_low = 1
        for row in order:
            # A load along the vector axis that does not vary over the rows
            # and indexes no gathered position (``weight[idx[tile_b], tile_e]``
            # is ``(None, vec_block)``): the sinking pass leaves a gather
            # unsunk.
            if not any(
                vec_block in ids and row not in ids and None not in ids for ids in loads
            ):
                continue
            # A thread per element of the other axes' smallest tiles.
            others = {bid: fragments[bid].low for bid in outer if bid != row}
            row_threads = cls.HOIST_THREADS // (lanes * math.prod(others.values()))
            rows = row_threads * cls.HOIST_ROWS_PER_THREAD
            # A CTA has three thread axes: a fourth axis of several threads
            # would run as a serial lane loop, which the lane unroll takes.
            threaded = sum(t > 1 for t in (*others.values(), row_threads, lanes))
            if (
                row_threads >= 1
                and fragments[row].low <= rows <= fragments[row].high
                and threaded <= 3
            ):
                row_bound_low = fragments[row].low
                break
        else:
            # On a 3-D tile where the search floor ``fragments[other].low``
            # (e.g. 16 on a 512-image batch) left no room for the rows, retry
            # the innermost outer axis ``outer[-1]`` (consecutive rows right
            # above ``vec_block``) with the single batch axis at its true
            # ``min_size`` (e.g. 1 image per CTA).
            if len(candidates) != 3:
                return []
            row = outer[-1]
            if not any(
                vec_block in ids and row not in ids and None not in ids for ids in loads
            ):
                return []
            batch_bid = outer[0]
            batch_size = next_power_of_2(
                max(1, spec.block_sizes.block_id_lookup(batch_bid).min_size)
            )
            if batch_size > fragments[batch_bid].high:
                return []
            others = {batch_bid: batch_size}
            row_threads = cls.HOIST_THREADS // (lanes * batch_size)
            row_min = next_power_of_2(
                max(1, spec.block_sizes.block_id_lookup(row).min_size)
            )
            rows = row_threads * cls.HOIST_ROWS_PER_THREAD
            if row_threads < 1 or not row_min <= rows <= fragments[row].high:
                return []
            row_bound_low = row_min
        layouts = {
            bid: kind
            for bid, kind in ((row, "blocked"), (vec_block, "strided"))
            if bid in spec.cute_lane_layouts.valid_block_ids()
        }
        values: dict[str, Any] = {
            "block_sizes": _seq_config_list(
                spec.block_sizes, {**others, row: rows, vec_block: lanes * vec}
            ),
            "num_threads": _seq_config_list(
                spec.num_threads, {**others, row: row_threads, vec_block: lanes}
            ),
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths, {vec_block: vec}
            ),
            "cute_vloop_sink": True,
            "cute_lane_unroll": cls.HOIST_LANE_UNROLL,
        }
        if spec.supports_config_key("cute_min_blocks_per_mp"):
            values["cute_min_blocks_per_mp"] = cls.HOIST_CTAS_PER_SM
        if layouts:
            values["cute_lane_layouts"] = _seq_config_list(
                spec.cute_lane_layouts, layouts
            )
        loop_orders = _reversed_root_loop_orders(env)
        if loop_orders is not None:
            values["loop_orders"] = loop_orders
        seeds = [Config(**values)]
        if spec.cute_pair_lane_math_sites and has_pairable_calls(
            device_ir, exact_division=env.settings.cute_exact_division
        ):
            # The seed above is the scalar-lane layout, so here it says so:
            # a config that leaves ``cute_pair_lane_math`` out renders the
            # pairs, and the layout for them is the sibling below.  The
            # kernel offers the knob (its ``cute_pair_lane_math_sites``), so
            # the seed keeps the key.
            seeds = [Config(**values, cute_pair_lane_math=False)]
            # Paired fp32 calls or division math (e.g. BN + SiLU/GELU)
            # holds more live fp32 intermediates in the unrolled inner loop;
            # halving the per-thread row unroll from 8 to 4 and dropping the
            # forced min_blocks_per_mp cap avoids register spills while keeping
            # all broadcast operands and rsqrt hoisted in fragments.
            half_rows_per_thread = max(1, cls.HOIST_ROWS_PER_THREAD // 2)
            half_rows = row_threads * half_rows_per_thread
            if half_rows >= row_bound_low:
                paired_rows, paired_row_threads = half_rows, row_threads
            else:
                paired_rows, paired_row_threads = rows, row_threads * 2
            paired_unroll = paired_rows // paired_row_threads
            paired = deepcopy(values)
            paired["block_sizes"] = _seq_config_list(
                spec.block_sizes,
                {**others, row: paired_rows, vec_block: lanes * vec},
            )
            paired["num_threads"] = _seq_config_list(
                spec.num_threads,
                {**others, row: paired_row_threads, vec_block: lanes},
            )
            paired["cute_lane_unroll"] = paired_unroll
            paired["cute_pair_lane_math"] = True
            paired.pop("cute_min_blocks_per_mp", None)
            seeds.append(Config(**paired))
        return seeds

    # Per-CTA thread budgets and thread counts on the widest other full-slice
    # axis the persistent family seeds (``_persistent_seed_configs``), and the
    # CTAs per SM a seeded grid keeps at least (a small problem would
    # otherwise fill 32 CTAs of 1024 threads and leave the GPU mostly idle).
    PERSISTENT_THREAD_BUDGETS = (1024, 512, 256)
    PERSISTENT_SLICE_THREADS = (1, 2, 4, 8)
    PERSISTENT_MIN_CTAS_PER_SM = 2
    # A seeded CTA keeps at least four warps: the grid cap above would
    # otherwise shrink a small problem's tile to one or two rows and leave
    # 32-thread CTAs (rope s1: 3.7 us against 2.7 us with four rows per CTA).
    PERSISTENT_MIN_THREADS = 128
    # What a thread of ``_row_packet_seed`` moves of a row, how many share one, and how
    # many share a long one at most.
    ROW_PACKETS_PER_THREAD = 4
    ROW_THREADS = 128
    MOST_ROW_THREADS = 512

    # The threads that the slices of a row share, and how many of these counts are
    # seeded (``_row_slice_seed_configs``).
    ROW_SLICE_THREADS = (32, 16, 64, 8, 4)
    ROW_SLICE_SEEDS = 3
    # The threads of a CTA that moves them in packets (``_row_slice_packet_seeds``).
    ROW_SLICE_CTA_THREADS = 64

    @classmethod
    def _row_slice_seed_configs(
        cls, env: CompileEnvironment, slices: Mapping[int, RowSlice]
    ) -> list[Config]:
        """Rows whose slices (``_row_slices``) share the threads of the row.

        Slices that spell one thread count walk their lanes on one thread axis
        (``plan_axis_partner``).  With an axis each, every thread of one repeats the
        loads and stores of the others.  A kernel that takes them in packets of any
        round has the seeds of ``_row_slice_packet_seeds``.  Else each seed asks for
        packets as wide as a thread's share of a slice allows (a slice that the threads
        walk whole on another's axis is loaded in packets only where one packet is the
        share), and for the rows that fill the CTA."""
        spec = env.config_spec
        widths = spec.cute_vector_widths
        if not set(slices) <= {*spec.num_threads.valid_block_ids()} & {
            *widths.valid_block_ids()
        }:
            return []
        choices = {
            block_id: cast(
                "tuple[int, ...]",
                widths.block_id_lookup(block_id)._fragment(spec).choices,
            )
            for block_id in slices
        }
        blocks = map(env.canonical_block_id, slices)
        if all(takes_slice_packets(spec, block_id) for block_id in blocks):
            return cls._row_slice_packet_seeds(spec, slices, choices)
        seeds: list[Config] = []
        for threads in cls.ROW_SLICE_THREADS:
            rows = cls._rows_per_cta(spec, threads, cls.NT)
            if rows is None or any(part.size % threads for part in slices.values()):
                continue
            packets = {
                block_id: max(
                    width
                    for width in choices[block_id]
                    if width * part.itemsize <= PACKET_BYTES
                    and part.size // threads % width == 0
                )
                for block_id, part in slices.items()
            }
            seed = cls._row_slice_layout(spec, rows, threads, packets)
            if spec.supports_config_key("cute_lane_unroll"):
                seed["cute_lane_unroll"] = 4
            seeds.append(Config(**seed))
        return seeds[: cls.ROW_SLICE_SEEDS]

    @staticmethod
    def _row_slice_layout(
        spec: ConfigSpec, rows: int, threads: int, packets: Mapping[int, int]
    ) -> dict[str, Any]:
        """``rows`` rows to a CTA, with ``threads`` threads for the slices of each and
        the packet width of each slice."""
        row = spec.block_sizes[-1].block_id
        return {
            "block_sizes": _seq_config_list(
                spec.block_sizes,
                {**{item.block_id: 1 for item in spec.block_sizes}, row: rows},
            ),
            "num_threads": _seq_config_list(
                spec.num_threads, {row: rows, **dict.fromkeys(packets, threads)}
            ),
            "cute_vector_widths": _seq_config_list(spec.cute_vector_widths, packets),
        }

    @classmethod
    def _row_slice_packet_seeds(
        cls,
        spec: ConfigSpec,
        slices: Mapping[int, RowSlice],
        choices: Mapping[int, tuple[int, ...]],
    ) -> list[Config]:
        """Rows whose slices share threads that each move up to
        ``MAX_VECTOR_ROW_LANES`` elements of a slice, in packets as wide as its accesses
        are aligned to (``slice_packet_rounds``).

        The threads are the smallest power of two that holds the widest slice so, or
        twice that, once with the default stores and once with stores that stay in the
        L2 cache.  A slice too wide for the threads of a CTA is rolled, with as many
        elements to a thread in each chunk."""
        widest = max(part.size for part in slices.values())
        fewest = min(next_power_of_2(-(-widest // MAX_VECTOR_ROW_LANES)), cls.NT)
        # The elements that the threads hold at once, of the slices with more.
        chunk = fewest * MAX_VECTOR_ROW_LANES
        loops = [
            chunk
            if item.block_id in slices and slices[item.block_id].size > chunk
            else None
            for item in spec.reduction_loops
        ]

        def packet(part: RowSlice, threads: int, width: int) -> bool:
            """Whether ``threads`` threads take ``part`` in packets of ``width``."""
            if width == 1:
                return True
            loads, stores = part.loads % width == 0, part.stores % width == 0
            whole = part.size <= threads * MAX_VECTOR_ROW_LANES
            size = width * part.itemsize
            if not stores:
                # They go out an element at a time.  A warp's elements stay close
                # together where a thread has few in a row.
                fits = loads and size <= PACKET_BYTES // 2
            else:
                fits = size <= PACKET_BYTES or (loads and whole)
            if not whole:
                return fits and part.size % (threads * width) == 0
            capability = spec.target_device_capability
            rounds = slice_packet_rounds(
                part.size, threads, width, part.itemsize, capability
            )
            return fits and rounds is not None

        seeds: list[Config] = []
        for threads in (fewest, 2 * fewest):
            budget = max(cls.ROW_SLICE_CTA_THREADS, threads)
            rows = (
                cls._rows_per_cta(spec, threads, budget) if budget <= cls.NT else None
            )
            if rows is None:
                continue
            packets = {
                block_id: max(
                    width for width in choices[block_id] if packet(part, threads, width)
                )
                for block_id, part in slices.items()
            }
            seed = cls._row_slice_layout(spec, rows, threads, packets)
            seed["reduction_loops"] = list(loops)
            if any(loops) and spec.supports_config_key("cute_lane_unroll"):
                seed["cute_lane_unroll"] = 4
            seeds.append(Config(**seed))
            if spec.supports_config_key("cute_store_policy"):
                seeds.append(Config(**seed, cute_store_policy="l2_evict_last"))
        return [deepcopy(config) for config in seeds]

    @classmethod
    def _rows_per_cta(cls, spec: ConfigSpec, threads: int, budget: int) -> int | None:
        """The elements of the innermost tile that ``budget`` threads hold with
        ``threads`` on each, fewer where the grid would not fill the GPU, and at least
        the tile's lowest size: a power of two, as every block size.  None where
        ``threads`` pass the budget or that size passes the highest one."""
        fragment = spec.block_sizes[-1]._fragment(spec)
        tile = budget // threads
        if tile < 1:
            return None
        # The grid holds ``prod(extents) / tile`` CTAs: cap the inner tile so
        # at least ``PERSISTENT_MIN_CTAS_PER_SM`` CTAs per SM remain.
        grid_elements = math.prod(item.size_hint for item in spec.block_sizes)
        ctas_wanted = cls.PERSISTENT_MIN_CTAS_PER_SM * max(spec.num_sm, 1)
        tile_cap = max(1, 1 << max(0, (grid_elements // ctas_wanted).bit_length() - 1))
        min_tile = -(-cls.PERSISTENT_MIN_THREADS // threads)
        tile = max(min(tile, fragment.high, max(tile_cap, min_tile)), fragment.low)
        tile = 1 << (tile.bit_length() - 1)
        return tile if tile <= fragment.high else None

    @staticmethod
    def _row_packet_width(device_ir: DeviceIR, dtype: torch.dtype, extent: int) -> int:
        """The elements of a packet, 16 bytes of ``dtype`` at most, of which every row of
        the tensors starts with a whole number: 8 for rows of 1000 columns of bf16, 4 for
        500, and 1 for 37."""
        width = PACKET_BYTES // dtype.itemsize
        for access in _stride_one_accesses(device_ir, indices=False):
            assert access is not None
            tensor, contiguous, subscripts = access
            if not any(isinstance(subscript, slice) for subscript in subscripts):
                continue
            itemsize = tensor.dtype.itemsize
            for dim, stride in enumerate(tensor.stride()):
                if dim != contiguous:
                    # (A stride that the launch has yet to tell is that of whole rows.)
                    row = (stride if isinstance(stride, int) else extent) * itemsize
                    width = min(width, math.gcd(PACKET_BYTES, row) // itemsize)
        return max(1, width)

    @staticmethod
    def _loads_of_a_row(device_ir: DeviceIR) -> int:
        """How many slices of a row of one tensor a kernel loads: 2 for the halves of a
        rotary embedding."""
        most = 1
        for graph in device_ir.graphs:
            loads = collections.Counter(
                node_tensor(node.args[0])
                for node in graph.graph.nodes
                if node.op == "call_function" and node.target is language_load
            )
            most = max(most, max(loads.values(), default=0))
        return most

    @classmethod
    def _row_threads(cls, packets: int, extent: int, loads: int) -> int:
        """How many threads share ``extent`` elements of a row in so many packets, where a
        kernel loads ``loads`` such slices of it."""
        # (With one packet of 16 bytes for each, or all of a short row for one, a warp asks
        # for more cache lines at a time: 15.2 us and 16.9 to look up rows of 32 columns of
        # bf16, and 12.8 with two packets for each of two threads.)
        least = prev_power_of_2(min(4, max(2, packets * loads // 2), packets))
        threads = max(least, next_power_of_2(cdiv(packets, cls.ROW_PACKETS_PER_THREAD)))
        # A thread holds up to 32 elements of a longer row at once, and those of the next
        # row do not wait for them: 21.4 us for rows of 5000 columns of fp32, and 24.6 where
        # 128 threads took them in several rounds.
        rounds = next_power_of_2(cdiv(extent, MAX_VECTOR_ROW_LANES))
        return min(threads, max(cls.ROW_THREADS, rounds), cls.MOST_ROW_THREADS)

    @classmethod
    def _row_packet_seed(
        cls, spec: ConfigSpec, vec_block: int, vec: int, extent: int, loads: int
    ) -> dict[str, Any] | None:
        """Rows for ``NT`` threads, with about ``ROW_PACKETS_PER_THREAD`` packets of a row
        for each, in rows of any length.

        More CTAs share an SM than with a thread for each packet, and while the rows of one
        arrive, the others wait for theirs.  GB300, 16M elements, in us, against the seeds
        of 512 or 1024 threads: 10.7 and 14.4 to look up rows of 4096 columns of bf16, 10.8
        and 15.4 for 256 columns, 11.8 and 12.8 to copy them.  Rows of 1000 columns, for
        which there is no such seed, took 60.6 and take 10.9."""
        if vec == 1 or extent < vec:
            return None
        threads = cls._row_threads(cdiv(extent, vec), extent, loads)
        rows = cls._rows_per_cta(spec, threads, max(cls.NT, threads))
        if rows is None:
            return None
        blocks = dict.fromkeys((block.block_id for block in spec.block_sizes), 1)
        blocks[spec.block_sizes[-1].block_id] = rows
        seed: dict[str, Any] = {
            "block_sizes": _seq_config_list(spec.block_sizes, blocks),
            "num_threads": _seq_config_list(spec.num_threads, {vec_block: threads}),
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths, {vec_block: vec}
            ),
            "cute_vloop_sink": True,
        }
        if vec_block in {item.block_id for item in spec.reduction_loops}:
            # One packet at a time for each thread of a row that is too long to be held, or
            # that no thread holds whole (``takes_slice_packets``: a gelu).  In chunks of
            # any other length that one has no packets: 36.4 us instead of 13.0 for 2048
            # rows of 8192 columns of bf16.
            chunk = None
            if extent > threads * vec and (
                extent > threads * MAX_VECTOR_ROW_LANES
                or not takes_slice_packets(spec, vec_block)
            ):
                chunk = threads * vec
            seed["reduction_loops"] = _seq_config_list(
                spec.reduction_loops, {vec_block: chunk}
            )
        return seed

    @classmethod
    def _persistent_seed_configs(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        vec_block: int,
        dtype: torch.dtype,
        extent: int,
    ) -> list[Config]:
        """Seed one 16-byte packet per thread on a persistent stride-1 block.

        A pointwise kernel whose stride-1 dim is a full or bounded slice (the
        two halves of rope's head dim) addresses it with a persistent
        reduction block, not a tile.  ``PersistentReductionStrategy`` keeps
        one V-wide fragment per thread only when ``num_threads = extent / V``
        on that block; its other full-slice axes (the heads) become per-thread
        lane loops, and ``cute_vloop_sink`` interchanges the V-loop into them
        so every load and store inside is one packet.  The innermost tiled
        axis takes the remaining threads of the CTA budget, one element per
        thread; the widest other slice axis takes ``PERSISTENT_SLICE_THREADS``
        threads so the search starts from several per-thread work splits.
        """
        spec = env.config_spec
        vec = _cute_tile_seed_vec_width_for_dtype(dtype)
        if (
            dtype not in ROW_PACKET_DTYPES
            or vec_block not in spec.num_threads.valid_block_ids()
            or vec_block not in spec.cute_vector_widths.valid_block_ids()
            or not spec.supports_config_key("cute_vloop_sink")
        ):
            return []
        others = sorted(
            (
                (item.block_id, item.size_hint)
                for item in spec.num_threads
                if item.block_id != vec_block
                and env.block_sizes[item.block_id].reduction
            ),
            key=lambda pair: -pair[1],
        )
        tiled = [item.block_id for item in spec.block_sizes]
        inner = tiled[-1]
        reduction_loops = (
            _seq_config_list(spec.reduction_loops, {vec_block: None})
            if vec_block in {item.block_id for item in spec.reduction_loops}
            else None
        )
        # Siblings of every geometry: the inputs that fit in L2 kept resident
        # with l2_last, and that plus the last grid axis as the fastest CTA
        # axis. Back-to-back calls re-read the small inputs from L2 and the
        # large streams walk DRAM in memory order (rope backward s2: 29.5 ->
        # 27.1 us per call against 28.3 for the Triton winner).
        resident_policies = _seed_load_policies(
            env, device_ir, partial(_resident_input_eviction_policies, env)
        )
        reversed_orders = _reversed_root_loop_orders(env)
        seeds: list[Config] = []
        if not others:
            width = cls._row_packet_width(device_ir, dtype, extent)
            loads = cls._loads_of_a_row(device_ir)
            row = cls._row_packet_seed(spec, vec_block, width, extent, loads)
            if row is not None:
                seeds.append(Config(**row))
        vec_threads = extent // vec
        if (
            vec == 1
            or extent % vec
            or (vec_threads % 32 and vec_threads & (vec_threads - 1))
        ):
            # No packet of the row, or no thread count of the config (``NumThreadsSpec``:
            # 625 for 5000 columns of bf16), for each thread.
            return seeds
        for budget in cls.PERSISTENT_THREAD_BUDGETS:
            for slice_threads in cls.PERSISTENT_SLICE_THREADS:
                if others:
                    wide_extent = others[0][1]
                    if slice_threads > wide_extent or wide_extent % slice_threads:
                        continue
                elif slice_threads != 1:
                    continue
                tile = cls._rows_per_cta(spec, vec_threads * slice_threads, budget)
                if tile is None:
                    continue
                blocks = dict.fromkeys(tiled, 1)
                blocks[inner] = tile
                # Every other slice axis the count divides shares one thread
                # axis (``plan_axis_partner``); the rest walk their whole
                # extent per thread.
                threads: dict[int, int] = {vec_block: vec_threads}
                for block_id, size in others:
                    threads[block_id] = (
                        slice_threads
                        if slice_threads <= size and size % slice_threads == 0
                        else 1
                    )
                seed: dict[str, Any] = {
                    "block_sizes": _seq_config_list(spec.block_sizes, blocks),
                    "num_threads": _seq_config_list(spec.num_threads, threads),
                    "cute_vector_widths": _seq_config_list(
                        spec.cute_vector_widths, {vec_block: vec}
                    ),
                    "cute_vloop_sink": True,
                }
                if reduction_loops is not None:
                    seed["reduction_loops"] = reduction_loops
                # Every sibling owns its lists: the search mutates configs in
                # place, so seeds must not alias each other's values.
                variants: list[dict[str, Any]] = [seed]
                resident = resident_policies(seed)
                if resident is not None:
                    with_resident = deepcopy(seed)
                    with_resident["load_eviction_policies"] = list(resident)
                    variants.append(with_resident)
                    if reversed_orders is not None:
                        variants.append(
                            deepcopy(with_resident)
                            | {"loop_orders": deepcopy(reversed_orders)}
                        )
                for values in variants:
                    try:
                        config = Config(**values)
                    except Exception:
                        continue
                    if config not in seeds:
                        seeds.append(config)
        return seeds

    @classmethod
    def _multi_root_seed_configs(cls, env: CompileEnvironment) -> list[Config]:
        """Seed each independent pointwise grid from its own storage accesses.

        Whole-kernel pointwise facts multiply extents across roots, so they
        cannot size individual roots' vector traffic. Use direct stride-one
        memory facts here, with scalar siblings for gather-heavy grids. This
        only seeds a bounded family; codegen remains the vector-eligibility and
        combined physical-thread-budget authority.
        """
        spec = env.config_spec
        topology = spec.kernel_grid_fact
        assert topology is not None
        axes: list[tuple[int, int]] = []
        for root in topology.roots:
            candidates = [
                item.block_id
                for item in spec.block_sizes
                if item.block_id in root.block_ids
                and item.block_id in spec.num_threads.valid_block_ids()
                and item.block_id in spec.cute_vector_widths.valid_block_ids()
            ]
            if not candidates:
                return []
            widths: dict[int, int] = {}
            for block_id in candidates:
                dtypes = [
                    fact.dtype
                    for fact in spec.memory_op_facts
                    if fact.dtype is not None
                    and any(
                        bid == block_id and stride == 1
                        for bid, stride in zip(
                            fact.subscript_block_ids,
                            fact.subscript_strides,
                            strict=True,
                        )
                    )
                ]
                if dtypes:
                    width = min(
                        _cute_tile_seed_vec_width_for_dtype(dtype) for dtype in dtypes
                    )
                    choices = (
                        spec.cute_vector_widths.block_id_lookup(block_id)
                        ._fragment(spec)
                        .choices
                    )
                    widths[block_id] = max(
                        cast("int", value)
                        for value in choices
                        if cast("int", value) <= width
                    )
            axis = next(
                (bid for bid in reversed(candidates) if bid in widths), candidates[-1]
            )
            axes.append((axis, widths.get(axis, 1)))
        # Limit family growth independently of a kernel's number of roots.
        scalar_choices = [set(), {axis for axis, _ in axes}]
        scalar_choices.extend({axis} for axis, width in axes[:4] if width > 1)
        seeds: list[Config] = []
        for threads in (128, cls.NT):
            for unroll in (1, cls.UNROLL):
                for scalar_axes in scalar_choices:
                    blocks: dict[int, object] = {
                        item.block_id: item.min_size for item in spec.block_sizes
                    }
                    thread_values: dict[int, object] = {}
                    vector_values: dict[int, object] = {}
                    for axis, width in axes:
                        width = 1 if axis in scalar_axes else width
                        fragment = spec.block_sizes.block_id_lookup(axis)._fragment(
                            spec
                        )
                        block = min(threads * width * unroll, fragment.high)
                        if block < fragment.low or block < width:
                            break
                        blocks[axis] = block
                        thread_values[axis] = min(threads, block // width)
                        vector_values[axis] = width
                    else:
                        seeds.append(
                            Config(
                                block_sizes=cast(
                                    "list[int]",
                                    _seq_config_list(spec.block_sizes, blocks),
                                ),
                                num_threads=cast(
                                    "list[int]",
                                    _seq_config_list(spec.num_threads, thread_values),
                                ),
                                cute_vector_widths=cast(
                                    "list[int]",
                                    _seq_config_list(
                                        spec.cute_vector_widths, vector_values
                                    ),
                                ),
                                cute_lane_layouts=cast(
                                    "list[str]",
                                    _seq_config_list(spec.cute_lane_layouts, {}),
                                ),
                            )
                        )
        return list(dict.fromkeys(seeds))


class CuteFp8GemmSkinnyMHeuristic(AutotunerHeuristic):
    """Seed config for skinny-M FP8 GEMM kernels.

    For small M (1-16), seed a small outer tile and a wide inner tile.
    With M untiled, this means one N column per grid block with a 256-element
    K tile, 32 K threads, and wide FP8 vector loads.
    Seeding this anchors the autotuner in the valid small-tile region instead
    of letting the random population burn its budget on configs like
    ``block_sizes=[4096, 2048]`` or
    1024-thread launches that are structurally wrong for a 1-row problem (and
    frequently overflow shared memory).

    A/B benchmark (helion benchmarks/run.py, fp8_gemm, CuTe, 120s budget):
    on M=1 shapes the search locks onto this seed and produces a 1.8-2.0x
    faster kernel than with heuristics disabled, with ~25% fewer wasted
    compile failures.

    Of the two tunable axes in M/N/K order, the first gets block size 1,
    automatic threads (0), and vector width 4; the second gets block size
    256, 32 threads, and vector width 8. This is the autotune-winning N/K
    config for M=1, K=4096, N=4096.
    """

    name = "cute_fp8_gemm_skinny_m"
    backend = "cute"
    priority = 2

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        spec = env.config_spec
        # Needs to be a matmul with FP8 inputs
        if not spec.matmul_facts or len(spec.matmul_facts) != 1:
            return False
        fact = spec.matmul_facts[0]
        # Check for FP8 dtypes
        is_fp8 = fact.lhs_dtype in (
            torch.float8_e4m3fn,
            torch.float8_e5m2,
        ) and fact.rhs_dtype in (
            torch.float8_e4m3fn,
            torch.float8_e5m2,
        )
        if not is_fp8:
            return False
        block_ids = spec.block_sizes.valid_block_ids()
        axes = tuple(
            block_id
            for block_id in (fact.m_block_id, fact.n_block_id, fact.k_block_id)
            if block_id in block_ids
        )
        # Check for skinny M (small batch / decode scenario):
        # M <= 16 is the skinny-M case.
        return (
            fact.static_m is not None
            and fact.static_m <= 16
            and len(axes) == 2
            and set(axes) == set(block_ids)
        )

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        if not cls.is_eligible(env, device_ir):
            return None
        spec = env.config_spec
        fact = spec.matmul_facts[0]
        block_ids = spec.block_sizes.valid_block_ids()
        first, second = (
            block_id
            for block_id in (fact.m_block_id, fact.n_block_id, fact.k_block_id)
            if block_id in block_ids
        )
        assert first is not None and second is not None
        # Best config from autotune benchmarks for M=1, K=4096, N=4096
        # (1.5x speedup over baseline; the M=1 search reliably converges here).
        seed: dict[str, Any] = {
            "block_sizes": _seq_config_list(spec.block_sizes, {first: 1, second: 256}),
            "num_threads": _seq_config_list(spec.num_threads, {first: 0, second: 32}),
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths, {first: 4, second: 8}
            ),
        }
        try:
            return Config(**seed)
        except Exception:
            return None


class CuteTcgen05ClusterM2FfiHeuristic(CuteTcgen05ClusterM2Heuristic):
    """Generalized TVM-FFI seed for full-tile CtaGroup.TWO 16-bit GEMMs.

    The generic ``--enable-tvm-ffi`` launcher builds its A/B/D TMA descriptors
    from the runtime tensor shapes, so the fast launch path is shape-GENERAL:
    the only real constraints are structural (256x256 CTA tile, cluster_m=2, a
    bk in the direct-entry stage-tuple table, bf16/fp16 operands, the 128x32
    explicit epilogue subtile). This heuristic emits that full
    ``explicit_epi_tile`` + flat-role + ``tvm_ffi_launch`` config for ANY
    eligible shape, replacing the bank of hand-pinned per-shape seeds.

    The DEFAULT-layout sibling (``CuteTcgen05ClusterM2Heuristic``) still seeds
    the non-FFI config, so the autotuner benchmarks both and keeps whichever
    wins: full-autotune A/B measured the FFI direct entry ~7-21% faster on
    smaller / square GEMMs (1024x4096x1024, 2048^3) where launch + epilogue
    overhead dominates, and tied on large compute-bound shapes
    (8192x1024x1024, 8192x2048x2048). An FFI config that fails to compile or
    the accuracy check for a given shape is dropped by the autotuner,
    degrading gracefully to the DEFAULT seed.
    """

    name = "cute_tcgen05_cluster_m2_ffi"
    backend = "cute"
    priority = 21

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        # The flat-role / FFI direct-entry seed hard-requires the TMA A/B
        # pipeline and the TMA store epilogue, which codegen enables only when
        # both matmul operands and the output destination pass the TensorMap
        # alignment proof; an unaligned input keeps the scalar SMEM producers,
        # an under-aligned or N-major output takes the SIMT store body, and
        # either way the seed config fails to compile. Decide that here,
        # before any seed or the search surface consults
        # ``full_tile_direct_entry_seed_eligible``, and even when heuristic
        # seeds are disabled, because the default projection reads it too.
        host_function = device_ir.host_function
        if host_function is None or not env.config_spec.tcgen05.search_enabled:
            return frozenset()
        from ...cute_mma import host_function_cp_async_a_layouts
        from ...cute_mma import host_function_exact_aux_tma_proof_status
        from ...cute_mma import host_function_matmul_operands_tma_provable
        from ...cute_mma import host_function_matmul_output_matches_extents
        from ...cute_mma import host_function_matmul_output_staging
        from ...cute_mma import host_function_matmul_stores_tiles
        from ...cute_mma import host_function_outputs_end_in_packets
        from ...cute_mma import host_function_prologue_tma_store_provable

        # Codegen proves a pointer-preserving host view operand through its
        # input's exact metadata (``input_view_copy_facts``), which this hook
        # therefore requests (the static-shapes bind key already carries it);
        # evaluate the proof under that registration so the bind-time and
        # codegen answers agree.
        facts: frozenset[CompilerHeuristicSpecializationFact] = (
            frozenset({"input_tensor_metadata"})
            if env.settings.static_shapes
            else frozenset()
        )
        saved = env.compiler_fact_specialization_facts
        env.compiler_fact_specialization_facts = saved | facts
        try:
            provable = host_function_matmul_operands_tma_provable(env, host_function)
            inputs_provable = provable or host_function_matmul_operands_tma_provable(
                env, host_function, outputs=False
            )
            output_matches = host_function_matmul_output_matches_extents(
                env, host_function
            )
            output_staging = host_function_matmul_output_staging(env, host_function)
            whole_packets = host_function_outputs_end_in_packets(env, host_function)
            # Both producers need the row-major proof. The epilogue can
            # also load a column-major residual into a matching layout.
            # An operand that the epilogue callable captures (a lambda over a
            # residual) is no input source: the trace keyed its pointer and
            # stride residues
            # (``search_surface.register_captured_tma_operand_specializations``),
            # so the proof reads them as it reads an argument's.
            aux = host_function_exact_aux_tma_proof_status(env, host_function)
            cp_async_a_layouts = (
                None
                if provable
                else host_function_cp_async_a_layouts(env, host_function)
            )
            cp_async_a = cp_async_a_layouts is not None
            prologue_tma_store = (
                host_function_prologue_tma_store_provable(env, host_function)
                if env.config_spec.tcgen05.prologue_active
                else True
            )
        finally:
            env.compiler_fact_specialization_facts = saved
        tcgen05_state = env.config_spec.tcgen05
        tcgen05_state.matmul_operands_tma_provable = provable
        tcgen05_state.matmul_inputs_tma_provable = inputs_provable
        tcgen05_state.outputs_end_in_packets = whole_packets
        if tcgen05_state.prologue_active:
            tcgen05_state.prologue_tma_store_available = prologue_tma_store
            tcgen05_state.matmul_stores_tiles = host_function_matmul_stores_tiles(
                env, host_function
            )
            if inputs_provable and "flat" in tcgen05_state.allowed_pid_types:
                from ...runtime_hooks import _narrow_prologue_pid_types

                _narrow_prologue_pid_types(
                    host_function, env.config_spec, inputs_aligned=True
                )
        if tcgen05_state.unbatched_pair128_m_edge and not provable:
            # The bound base-pointer proof declined TMA (e.g. a zero-offset
            # tensor whose data_ptr() is not 16-byte aligned). Restore the
            # flat surface (effective pre-cap K ceiling and disallowed
            # persistent pid_types) as if the unbatched 128-row pair M-edge
            # admission had not fired.
            tcgen05_state.unbatched_pair128_m_edge = False
            tcgen05_state.output_edge_persistent_admitted = False
            flat_k = tcgen05_state.unbatched_pair128_m_edge_flat_max_k
            if flat_k is not None and tcgen05_state.matmul_block_ids is not None:
                with contextlib.suppress(KeyError):
                    k_id = tcgen05_state.matmul_block_ids[2]
                    k_spec = env.config_spec.block_sizes.block_id_lookup(k_id)
                    k_spec.max_size = flat_k
            if any(
                pid not in ("persistent_blocked", "persistent_interleaved")
                for pid in env.config_spec.allowed_pid_types
            ):
                for persistent_pid in ("persistent_blocked", "persistent_interleaved"):
                    env.config_spec.disallow_pid_type(
                        persistent_pid,
                        reason="unbatched pair128 M-edge requires TMA-aligned operands",
                    )
        env.config_spec.tcgen05.cp_async_a_provable = cp_async_a
        if cp_async_a_layouts is not None:
            env.config_spec.tcgen05.cp_async_a_min_block_k = max(
                layout.min_block_k for layout in cp_async_a_layouts
            )
        env.config_spec.tcgen05.exact_aux_tma_provable = aux.row_major
        env.config_spec.tcgen05.column_major_aux_dtype = aux.column_major_dtype
        env.config_spec.tcgen05.exact_aux_tma_failure_is_rank2_bool_only = (
            aux.failed_only_on_rank2_masks
        )
        env.config_spec.tcgen05.matmul_output_matches_extents = output_matches
        env.config_spec.tcgen05.matmul_output_staging = output_staging
        return facts

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        if env.config_spec.tcgen05.dual_b_count > 1:
            return False
        return seeds.full_tile_direct_entry_seed_eligible(env.config_spec.tcgen05)

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        # Single source of truth lives on the ConfigSpec/CuteTcgen05Config so the
        # search-projection (``_fix_target1_tvm_ffi_search_config``) and this
        # population seed emit the identical FFI envelope.
        seed = seeds.full_tile_direct_entry_seed_config(env.config_spec.tcgen05)
        if seed is None:
            return None
        return seeds.size_row_stats_seeds(env.config_spec._cute_tcgen05_config, [seed])[
            0
        ]

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config] | None:
        # The direct-entry family owns its exact K/stage tuple separately from
        # the ordinary multi-seed family above.
        return None
