"""The tcgen05 search surface: fragments, flat fields and search toggles.

Module functions over the ``CuteTcgen05Config`` state object that decide
which knobs are searched and validated (``optional_fragments``,
``flat_fields``, the ``*_autotune_fragments`` builders), which search arms
are enabled (``allow_*`` / ``restrict_*`` / ``*_search_enabled``) and the
flatten / default projections the autotuner's persistence model needs.
``optional_fragments`` and ``flat_fields`` insertion order is the
``ConfigGeneration.flat_spec`` order and feeds the structural fingerprint:
it is part of the surface identity.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import torch

from ....autotuner.config_fragment import BooleanFragment
from ....autotuner.config_fragment import ConfigSpecFragment
from ....autotuner.config_fragment import EnumFragment
from ....autotuner.config_fragment import IntegerFragment
from ....autotuner.config_fragment import ListOf
from ....exc import InvalidConfig
from ...compile_environment import FixedBlockSizeSource
from .. import target_facts
from ..cute_warp_mma_gemm import MATMUL_FAMILIES
from ..cute_warp_mma_gemm import MATMUL_FAMILY_SIMT_GEMV
from ..cute_warp_mma_gemm import MATMUL_FAMILY_TCGEN05
from ..cute_warp_mma_gemm import MATMUL_FAMILY_WARP_MMA
from ..cute_warp_mma_gemm import WARP_MMA_AUX_LOAD_KEY
from ..cute_warp_mma_gemm import WARP_MMA_AUX_LOADS
from ..cute_warp_mma_gemm import WARP_MMA_DEFAULT_STAGES
from ..cute_warp_mma_gemm import WARP_MMA_FAMILY_KEY
from ..cute_warp_mma_gemm import WARP_MMA_K_SPLIT_CHOICES
from ..cute_warp_mma_gemm import WARP_MMA_K_SPLIT_KEY
from ..cute_warp_mma_gemm import WARP_MMA_STAGE_CHOICES
from ..cute_warp_mma_gemm import WARP_MMA_STAGES_KEY
from ..cute_warp_mma_gemm import WARP_MMA_WARP_CHOICES
from ..cute_warp_mma_gemm import WARP_MMA_WARPS_KEY
from ..dense_aligned_n import ALL_ALIGNED_N_CHOICES
from ..dense_aligned_n import SWAP_AB_KEY
from ..dense_aligned_n import TILE_N_KEY
from ..epilogue_fanout import FANOUT_CONFIG_KEY
from ..epilogue_fanout import FANOUT_MODES
from ..grouped_panel_raster import GROUPED_MIXED_ROWS_KEY
from ..grouped_panel_raster import GROUPED_PANEL_ALTERNATE_KEY
from ..grouped_panel_raster import GROUPED_PANEL_RATIO_CHOICES
from ..grouped_panel_raster import GROUPED_PANEL_RATIO_KEY
from ..grouped_row_union import AB_STAGES_CHOICES as GROUPED_ROW_UNION_AB_STAGES_CHOICES
from ..grouped_row_union import AB_STAGES_KEY as GROUPED_ROW_UNION_AB_STAGES_KEY
from ..grouped_row_union import CONFIG_KEY as GROUPED_ROW_UNION_KEY
from ..grouped_row_union import LEGACY_SCHEDULE
from ..grouped_row_union import PAIRED_CLC_SCHEDULE
from ..grouped_row_union import RESIDENT_CTAS_KEY as GROUPED_RESIDENT_CTAS_KEY
from ..grouped_row_union import SCHEDULE_KEY as GROUPED_ROW_UNION_SCHEDULE_KEY
from ..grouped_row_union import STARTUP_PREFILL_KEY
from ..grouped_row_union import TRANSPOSED_SCHEDULE
from ..grouped_row_union import physical_schedule
from ..pipeline_smem import TCGEN05_CTA_GROUP_CHOICES
from ..pipeline_smem import TCGEN05_CTA_GROUP_CONFIG_KEY
from ..pipeline_smem import TCGEN05_SMEM_AWARE_MAX_AB_STAGES
from ..pipeline_smem import max_pipeline_ab_stages
from ..pipeline_smem import paired_pipeline_max_ab_stages
from ..split_k_workspace_config import workspace_search_fields
from ..strategies import ROLE_LOCAL_MONOLITHIC_DEFAULT_WARP_SPEC
from ..strategies import TCGEN05_BATCH_RASTER_CHOICES
from ..strategies import TCGEN05_BATCH_RASTER_CONFIG_KEY
from ..strategies import TCGEN05_BATCH_RASTER_DEFAULT
from ..strategies import TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY
from ..strategies import TCGEN05_LAYOUT_OVERRIDES_D_STORE_BOX_N_KEY
from ..strategies import TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_M_KEY
from ..strategies import TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_N_KEY
from ..strategies import TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY
from ..strategies import TCGEN05_LEGAL_L2_SWIZZLE_SIZES
from ..strategies import TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY
from ..strategies import TCGEN05_PERSISTENCE_MODEL_PID_TYPES
from ..strategies import TCGEN05_PERSISTENT_GRID_CAP_CHOICES
from ..strategies import TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY
from ..strategies import TCGEN05_PERSISTENT_GRID_ROUNDS_CHOICES
from ..strategies import TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY
from ..strategies import TCGEN05_STRATEGY_CONFIG_KEY
from ..strategies import TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY
from ..strategies import TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY
from ..strategies import TCGEN05_WARP_SPEC_DEFAULTS_BY_KEY
from ..strategies import TCGEN05_WARP_SPEC_EPI_LOAD_WARPS_KEY
from ..strategies import TCGEN05_WARP_SPEC_MMA_WARPS_KEY
from ..strategies import TCGEN05_WARP_SPEC_REGISTER_DECREASE_KEY
from ..strategies import TCGEN05_WARP_SPEC_REGISTER_INCREASE_KEY
from ..strategies import TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY
from ..strategies import TCGEN05_WARP_SPEC_STORE_WARPS_KEY
from ..strategies import Tcgen05LayoutStrategy
from ..strategies import Tcgen05PersistenceModel
from ..strategies import Tcgen05Strategy
from ..strategies import derive_persistence_model_from_pid_type
from ..tcgen05.tmem_a_xform import tmem_a_prologue_eligible
from ..tcgen05_constants import TCGEN05_A_SIDE_K_STATS_CACHE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_A_SOURCE_CHOICES
from ..tcgen05_constants import TCGEN05_A_SOURCE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_AB_RING_SHIFT_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_AB_RING_SHIFT_SEARCH_CHOICES
from ..tcgen05_constants import TCGEN05_AB_RING_SHIFTS
from ..tcgen05_constants import TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_AUX_LOAD_MODE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_AUX_LOAD_MODE_EPI_TMA
from ..tcgen05_constants import TCGEN05_AUX_LOAD_MODE_SIMT
from ..tcgen05_constants import TCGEN05_AUX_LOAD_MODE_TMA
from ..tcgen05_constants import TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT
from ..tcgen05_constants import TCGEN05_AUX_LOAD_PLACEMENTS
from ..tcgen05_constants import TCGEN05_AUX_PREFETCH_MAX_SUBTILES
from ..tcgen05_constants import TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_AUX_STAGE_COUNT_CHOICES
from ..tcgen05_constants import TCGEN05_AUX_STAGE_COUNT_DEFAULT
from ..tcgen05_constants import TCGEN05_AUX_STAGE_COUNT_VALIDATION_CHOICES
from ..tcgen05_constants import TCGEN05_AUX_STAGES_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_C_ACQUIRE_PLACEMENT_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_C_ACQUIRE_PLACEMENTS
from ..tcgen05_constants import TCGEN05_C_STORE_MODE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_C_STORE_MODE_DIRECT
from ..tcgen05_constants import TCGEN05_C_STORE_MODE_NORMAL
from ..tcgen05_constants import TCGEN05_C_STORE_MODES
from ..tcgen05_constants import TCGEN05_CLC_QUERY_PACING_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_CLC_QUERY_PACINGS
from ..tcgen05_constants import TCGEN05_CONSUMER_REGS_CHOICES
from ..tcgen05_constants import TCGEN05_CONSUMER_REGS_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_CONSUMER_REGS_DEFAULT
from ..tcgen05_constants import TCGEN05_EPI_ROUND_SUBTILES_CHOICES
from ..tcgen05_constants import TCGEN05_EPI_ROUND_SUBTILES_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_EPI_SUBTILE_LOOP_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_EPI_SUBTILE_LOOP_SEARCH_CHOICES
from ..tcgen05_constants import TCGEN05_EPI_SUBTILE_LOOPS
from ..tcgen05_constants import TCGEN05_EPI_SUBTILE_N_CHOICES
from ..tcgen05_constants import TCGEN05_EPI_SUBTILE_N_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_EPI_WARP_GROUP_CHOICES
from ..tcgen05_constants import TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_A_PRODUCER_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_A_PRODUCER_MODES
from ..tcgen05_constants import TCGEN05_GROUPED_A_WARP_CHOICES
from ..tcgen05_constants import TCGEN05_GROUPED_A_WARPS_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_AB_TILE_K_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_BALANCED_WORKERS_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_CONSUMER_REGS_DEFAULT
from ..tcgen05_constants import TCGEN05_GROUPED_D_SHIFT_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_DYNAMIC_MODES
from ..tcgen05_constants import TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_FULL_COVERAGE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_FULL_COVERAGE_MODES
from ..tcgen05_constants import TCGEN05_GROUPED_FULL_COVERAGE_OFF
from ..tcgen05_constants import TCGEN05_GROUPED_MN_WORKLIST_MMA_N_CHOICES
from ..tcgen05_constants import TCGEN05_GROUPED_MODE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_MODE_DIRECT
from ..tcgen05_constants import TCGEN05_GROUPED_MODE_DYNAMIC
from ..tcgen05_constants import TCGEN05_GROUPED_MODE_STATIC
from ..tcgen05_constants import TCGEN05_GROUPED_MODE_WORKLIST_NM
from ..tcgen05_constants import TCGEN05_GROUPED_MODES
from ..tcgen05_constants import TCGEN05_GROUPED_PREFIX_ADAPTIVE_N_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_STATIC_PROBLEM_SIGNATURE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_STATIC_RESERVED_SMS_MAX
from ..tcgen05_constants import TCGEN05_GROUPED_STATIC_RESERVED_SMS_SEARCH_CHOICES
from ..tcgen05_constants import TCGEN05_GROUPED_WORKLIST_DEVICE_SOURCE_M_TILE_CHOICES
from ..tcgen05_constants import TCGEN05_GROUPED_WORKLIST_MEDIUM_SOURCE_M_TILE
from ..tcgen05_constants import TCGEN05_GROUPED_WORKLIST_MMA_M_CHOICES
from ..tcgen05_constants import TCGEN05_GROUPED_WORKLIST_MMA_M_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_WORKLIST_MMA_N_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT
from ..tcgen05_constants import TCGEN05_L2_POLICIES
from ..tcgen05_constants import TCGEN05_L2_POLICY_B_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_L2_POLICY_CONFIG_KEYS
from ..tcgen05_constants import TCGEN05_L2_POLICY_NONE
from ..tcgen05_constants import TCGEN05_L2_POLICY_SEARCH_CHOICES
from ..tcgen05_constants import TCGEN05_MEMBER_MAJOR_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_MERGE_ROOTS_CONFIG_KEY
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
from ..tcgen05_constants import TCGEN05_SPLIT_K_CLUSTER_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_SPLIT_K_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_SPLIT_K_EXCHANGE_CHOICES
from ..tcgen05_constants import TCGEN05_SPLIT_K_EXCHANGE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_SPLIT_K_SEARCH_CHOICES
from ..tcgen05_constants import TCGEN05_TILE_FACTOR_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_M
from ..tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_N
from ..tcgen05_constants import TCGEN05_TWO_CTA_MAX_K_TILES
from ..tcgen05_constants import TCGEN05_TWO_CTA_SEED_PID_TYPE
from ..tcgen05_constants import TCGEN05_WARP_REGISTER_REALLOCATION_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_WORKLIST_PROGRAM_SUBTILES_CHOICES
from ..tcgen05_constants import TCGEN05_WORKLIST_PROGRAM_SUBTILES_CONFIG_KEY
from ..tcgen05_constants import tcgen05_fallback_cluster_shape
from ..tcgen05_schedule_facts import Tcgen05FullTileScheduleFacts
from ..tcgen05_schedule_facts import native_tma_schedule_supported
from . import facts
from . import repair
from . import seeds
from . import smem

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping

    from ....autotuner.block_id_sequence import BlockIdSequence
    from ....runtime.config import Config
    from ....runtime.config import PidTypeLiteral
    from ...compile_environment import BlockSizeInfo
    from ...compile_environment import CompileEnvironment


from .knobs import _TWO_CTA_PERSISTENT_PID_VETO
from .knobs import CUTE_TCGEN05_OPTION_KEYS
from .knobs import GROUPED_SPECIALIZED_INT
from .knobs import TCGEN05_C_STAGES_CHOICES
from .knobs import TCGEN05_C_STAGES_SEARCH_CHOICES
from .knobs import TCGEN05_L2_SWIZZLE_SEARCH_SIZES
from .knobs import TCGEN05_NUM_EPI_WARPS_SEARCH_CHOICES
from .knobs import Tcgen05AbStagesThreeSearchConstraints
from .knobs import Tcgen05ClusterM2SearchConstraints
from .knobs import _compiler_seed_values
from .knobs import _enum_fragment_with_seed_values
from .knobs import _integer_fragment_with_seed_values
from .knobs import _tile_in_fragments
from .knobs import parse_tcgen05_grouped_static_problem_signature

if TYPE_CHECKING:
    from . import CuteTcgen05Config


def cap_m_search(state: CuteTcgen05Config, block: BlockSizeInfo, maximum: int) -> None:
    """Remember a native M128 cap only when the author's bounds admitted a paired M256 tile."""
    try:
        spec = state.config_spec.block_sizes.block_id_lookup(block.block_id)
    except KeyError:
        block.update_max_block(maximum)
        return
    prior = spec.declared_max_size
    candidate = (
        maximum == spec.size_hint == spec.max_size == 128
        and (prior is None or prior >= 256)
        and spec.structural_pin is None
        and spec.bounded_by_block_id is None
    )
    block.update_max_block(maximum)
    if candidate and spec.max_size == 128:
        state._native_m_search_cap = (spec.max_size_revision, spec, prior)


def scalar_offset_pair_config(
    state: CuteTcgen05Config, config: Mapping[str, object]
) -> bool:
    blocks = config.get("block_sizes")
    # expose_grouped_offset_m_pair checks that the first logical block is M.
    return (
        state.grouped_scalar_offset_pair_reopened
        and config.get("tcgen05_grouped_mode") == "worklist_nm"
        and isinstance(blocks, (list, tuple))
        and bool(blocks)
        and blocks[0] == 256
    )


def mark_scalar_offset_pair(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    repair_worklist: bool = False,
) -> tuple[str, ...]:
    # An outside proposal requests normalization only when a feature
    # returns a changed key. Its worklist repair chooses the logical M256.
    will_repair = (
        repair_worklist
        and state.grouped_scalar_offset_pair_reopened
        and config.get("tcgen05_grouped_mode") == "worklist_nm"
    )
    if (
        will_repair
        and config.get(GROUPED_SPECIALIZED_INT) is True
        and not scalar_offset_pair_config(state, config)
    ):
        # The marker is already present, but the outside proposal still needs
        # normalization to repair its logical row tile.
        return ("block_sizes",)
    if (will_repair or scalar_offset_pair_config(state, config)) and config.get(
        GROUPED_SPECIALIZED_INT
    ) is not True:
        config[GROUPED_SPECIALIZED_INT] = True
        return (GROUPED_SPECIALIZED_INT,)
    return ()


def expose_grouped_offset_m_pair(
    state: CuteTcgen05Config, *, seeded: Callable[[], bool]
) -> None:
    """Offer a 256-row CTA pair on a proved 128-row masked offset worklist.

    The flat block-size default keeps the dense planner's tile, and so does
    the bind's default: the grouped worklist seeds become reachable, and a
    search runs them, but none is promoted
    (``CuteTcgen05GroupedWorklistHeuristic.should_promote``). A call without
    autotuning runs the scalar tile that it ran.

    ``seeded`` is asked with the pair on offer and says whether the worklist
    heuristic then ranks a seed for the bind. A bind for which it ranks none
    (its device group tables leave the candidates no ring within the
    device's shared memory) keeps its tile: the offer is taken back, and the
    row tile's range and default are what they were.
    """
    cap = state._native_m_search_cap
    if cap is None:
        return
    revision, block, prior = cap
    if (
        state.config_spec.block_sizes[0] is not block
        or block.max_size_revision != revision
        or block.max_size != 128
        or block.structural_pin is not None
        or block.bounded_by_block_id is not None
    ):
        return
    capped = (block.declared_max_size, block.max_size, block.default_size)
    prior_default = block._fragment(state.config_spec).default()
    block.declared_max_size = prior
    block.allow_overshoot(256)
    block.default_size = prior_default
    if seeded():
        state.grouped_offset_m_pair_reopened = True
        return
    block.declared_max_size, block.max_size, block.default_size = capped


def cap_k_search(state: CuteTcgen05Config, block: BlockSizeInfo, maximum: int) -> None:
    """Apply the native K search ceiling, remembering a K128 cap it owns.

    MMA analysis registers once per kernel, so this runs at most once.
    """
    try:
        spec = state.config_spec.block_sizes.block_id_lookup(block.block_id)
    except KeyError:
        return
    previous_max = spec.max_size
    block.update_max_block(maximum)
    # Own the cap only when it lowered a wider K search range.
    if maximum == spec.max_size == 128 and previous_max >= 256:
        state._native_k_search_cap = (
            block.block_id,
            spec.max_size_revision,
            spec,
        )


def widen_one_cta_pipeline_k_search(
    state: CuteTcgen05Config, env: CompileEnvironment
) -> bool:
    """Replace an owned K128 cap only after the complete native proof."""
    pipeline_facts = state.one_cta_pipeline_facts
    cap = state._native_k_search_cap
    fragments = facts._matmul_block_fragments(state)
    if (
        pipeline_facts is None
        or cap is None
        or fragments is None
        or cap[0] != pipeline_facts.schedule.block_ids[2]
        or pipeline_facts.schedule.shape[2] % 256 != 0
        or isinstance(env.block_sizes[cap[0]].block_size_source, FixedBlockSizeSource)
    ):
        return False
    block = state.config_spec.block_sizes.block_id_lookup(cap[0])
    if (
        block is not cap[2]
        or block.bounded_by_block_id is not None
        or block.max_size != 128
        or block.max_size_revision != cap[1]
        or block.dim_max_size < 256
    ):
        return False
    pid = facts._preferred_persistent_pid_type(state)
    if pid is None:
        return False
    for bm in (64, 128):
        for bn in (16, 32, 64, 128, 256):
            if not _tile_in_fragments(fragments[:2], (bm, bn)):
                continue
            sizes = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=256)
            assert sizes is not None
            config: dict[str, object] = {
                "block_sizes": sizes,
                "pid_type": pid,
                "tcgen05_aux_load_placement": "post_acc_wait",
            }
            limit = smem._one_cta_pipeline_stage_limit(state, config)
            if limit is None or limit < 2:
                continue
            old_default = block._fragment(state.config_spec).default()
            block.max_size = 256
            block.default_size = old_default
            state._native_k_widened_block = block
            return True
    return False


def widen_swapped_m_pair_n_search(state: CuteTcgen05Config) -> bool:
    """Widen program N's block-size upper bound from 256 to 512 when
    ``tcgen05_swap_ab=True`` proves an M-paired (``block_m'=512``) swapped
    aligned-N tile (``facts._swapped_dense_aligned_n_m_paired``). Respects any
    user ``hl.register_block_size`` bound or structural pin; non-swapped
    configs demote ``block_n > 256`` back to 256 in
    ``repair._normalize_swap_ab_knob``."""
    dense = state.swapped_dense_gemm_facts
    pair_bm = 2 * TCGEN05_TWO_CTA_BLOCK_M
    if dense is None or not facts._swapped_dense_aligned_n_m_paired(state):
        return False
    block = state.config_spec.block_sizes.block_id_lookup(dense.block_ids[0])
    if (
        block.registered_bounds is not None
        or block.structural_pin is not None
        or block.bounded_by_block_id is not None
        or block.max_size != TCGEN05_TWO_CTA_BLOCK_N
        or block.dim_max_size < pair_bm
    ):
        return False
    old_default = block._fragment(state.config_spec).default()
    block.max_size = pair_bm
    block.default_size = old_default
    return True


def widen_prologue_n_pair_search(state: CuteTcgen05Config) -> bool:
    """Widen program N's block-size upper bound from 256 to 512 on plain-epilogue
    operand-A pointwise prologue kernels whose static extents admit N-paired
    (``wide_n=2``, ``block_n=512``) two-CTA tiles (whole or partial trailing
    256-column subtile)."""
    pair_bn = 2 * TCGEN05_TWO_CTA_BLOCK_N
    ext = state.matmul_compile_time_static_extents
    mb = state.matmul_block_ids
    if (
        not state.prologue_active
        or state.prologue_side != "A"
        or state.prologue_raw_mode == "row_gather"
        or state.prologue_is_batched
        or state.a_side_k_reduction
        or state.aux_kernel_detected
        or mb is None
        or ext is None
        or not isinstance(ext[0], int)
        or not isinstance(ext[1], int)
        or not isinstance(ext[2], int)
        or ext[0] % TCGEN05_TWO_CTA_BLOCK_M != 0
        or ext[1] < pair_bn
        or ext[1] % TCGEN05_TWO_CTA_BLOCK_N != 0
        or (state.prologue_raw_mode != "tma_shifted" and ext[2] % 64 != 0)
    ):
        return False
    if facts._config_block_index(state, mb[1]) is None:
        return False
    block = state.config_spec.block_sizes.block_id_lookup(mb[1])
    if (
        block.registered_bounds is not None
        or block.structural_pin is not None
        or block.bounded_by_block_id is not None
        or block.max_size != TCGEN05_TWO_CTA_BLOCK_N
        or block.dim_max_size < pair_bn
    ):
        return False
    old_default = block._fragment(state.config_spec).default()
    block.max_size = pair_bn
    block.default_size = old_default
    return True


def widen_swapped_n_pair_m_search(state: CuteTcgen05Config) -> bool:
    """Widen program M's block-size upper bound from 256 to 512 when
    ``tcgen05_swap_ab=True`` admits a one-wave N-paired aligned-N tile
    (carrier 512 along swapped N' = program M, e.g. ``256x352 = 2x176``).
    Respects any user ``hl.register_block_size`` bound or structural pin."""
    dense = state.swapped_dense_gemm_facts
    pair_bn = 2 * TCGEN05_TWO_CTA_BLOCK_N
    if dense is None or not facts._swapped_dense_aligned_n_n_paired_one_wave_widths(
        state
    ):
        return False
    block = state.config_spec.block_sizes.block_id_lookup(dense.block_ids[1])
    if (
        block.registered_bounds is not None
        or block.structural_pin is not None
        or block.bounded_by_block_id is not None
        or block.max_size != TCGEN05_TWO_CTA_BLOCK_N
        or block.dim_max_size < pair_bn
    ):
        return False
    old_default = block._fragment(state.config_spec).default()
    block.max_size = pair_bn
    block.default_size = old_default
    return True


def widen_paired_pipeline_k_search(
    state: CuteTcgen05Config, env: CompileEnvironment
) -> bool:
    """Replace only our K128 cap for a proved physical paired FP8 tile."""
    dense_facts = state.dense_gemm_facts
    allocations = state.pipeline_smem_facts
    cap = state._native_k_search_cap
    fragments = facts._matmul_block_fragments(state)
    tile = (128, 64, 256)
    if (
        dense_facts is None
        or allocations is None
        or not dense_facts.output_column_major
        or not allocations.output_column_major
        or dense_facts.input_dtype != torch.float8_e4m3fn
        or cap is None
        or fragments is None
        or cap[0] != dense_facts.block_ids[2]
        or not _tile_in_fragments(fragments[:2], tile[:2])
        or facts._preferred_persistent_pid_type(state) is None
        or not native_tma_schedule_supported(
            Tcgen05FullTileScheduleFacts(
                dense_facts.block_ids,
                dense_facts.shape,
                dense_facts.input_dtype,
                rhs_k_major=True,
            ),
            tile,
            cluster_m=2,
            cluster_n=1,
        )
        or isinstance(env.block_sizes[cap[0]].block_size_source, FixedBlockSizeSource)
    ):
        return False
    block = state.config_spec.block_sizes.block_id_lookup(cap[0])
    if (
        block is not cap[2]
        or block.bounded_by_block_id is not None
        or block.max_size != 128
        or block.max_size_revision != cap[1]
        or block.dim_max_size < 256
        or max_pipeline_ab_stages(
            allocations, bm=128, bn=64, bk=256, c_stages=2, acc_stages=2
        )
        < 2
    ):
        return False
    old_default = block._fragment(state.config_spec).default()
    block.max_size = 256
    block.default_size = old_default
    state._native_k_widened_block = block
    return True


def unbatched_pair128_m_edge_admitted(state: CuteTcgen05Config) -> bool:
    """Whether ``unbatched_pair128_m_edge`` is admitted on the paired pipeline:
    the planner proved the 128x64 M-edge shape and TMA alignment, and the
    heuristic's later TMA/aux fact pass agrees."""
    return (
        state.unbatched_pair128_m_edge
        and state.matmul_operands_tma_provable
        and not state.aux_kernel_detected
    )


def paired_pipeline_search_enabled(state: CuteTcgen05Config) -> bool:
    pipeline_facts = state.pipeline_smem_facts
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    if (
        not state.search_enabled
        or pipeline_facts is None
        or extents is None
        or fragments is None
        or any(value is None or value <= 0 for value in extents)
    ):
        return False
    if pipeline_facts.input_dtype_bytes == 1:
        return (
            "persistent_blocked" in state.allowed_pid_types
            and facts._fp8_paired_pipeline_tile_supported(state, 128, 128, 64)
            and _tile_in_fragments(fragments, (128, 128, 64))
        )
    m, n, k = cast("tuple[int, int, int]", extents)

    def _tile_ok() -> bool:
        if _tile_in_fragments(fragments, (128, 64, 64)):
            return True
        tf = state.tile_factor
        if tf is None and not state.staged_epilogue:
            return False

        def _axis_reaches(axis: int, value: int) -> bool:
            frag = fragments[axis]
            if frag.low <= value <= frag.high:
                return True
            if tf is not None and (
                (axis == 0 and tf.axis == "m") or (axis == 1 and tf.axis == "n")
            ):
                unit = tf.logical_size * tf.paired_scale
                return any(unit * f == value for f in tf.allowed_factors)
            if tf is not None and axis == 1 and tf.secondary_block_id is not None:
                return any(
                    tf.secondary_logical_size * f == value for f in tf.allowed_factors
                )
            return False

        return (
            (_axis_reaches(0, 128) or _axis_reaches(0, 256))
            and any(_axis_reaches(1, bn) for bn in (64, 128, 256))
            and _axis_reaches(2, 64)
        )

    return (
        # a batch of matrices over an M edge, an N edge or a K tail, which the
        # batched pair's TMA loads zero-fill and its 3-D TMA store clips
        # (``search_plan.batched_pair128_matrix``), or an unbatched plain
        # 16-bit GEMM whose M ends in a partial 128-row tile with a TMA-valid
        # output (``unbatched_pair128_m_edge``)
        (
            state.batched_pair128_matrix
            or unbatched_pair128_m_edge_admitted(state)
            or (m % 128 == 0 and n % 64 == 0 and k % 64 == 0)
        )
        and _tile_ok()
    )


def region_pid_type_choices(state: CuteTcgen05Config) -> tuple[str, ...] | None:
    """Pid types the GEMM launches of an ordered barrier chain may take.

    ``None`` where ``tcgen05_region_pid_types`` has no subject: a kernel
    that is not an ordered barrier chain, a fission plan (its persistent
    pid types already apply to every launch), or a chain some region of
    which lacks the complete single-output allocation facts the two-CTA
    budget is proved from.  A chain with one GEMM launch beside plain
    phases has one entry.
    """
    if (
        not state.region_pid_type_search_enabled
        or not state.materialized_matmul_block_ids
        or "flat" not in state.allowed_pid_types
        or len(state.materialized_pipeline_facts)
        != len(state.materialized_matmul_block_ids)
        or any(
            pipeline_facts is None
            for pipeline_facts in state.materialized_pipeline_facts
        )
    ):
        return None
    if region_clc_plain(state):
        return TCGEN05_REGION_PID_TYPE_CHOICES
    return tuple(
        choice
        for choice in TCGEN05_REGION_PID_TYPE_CHOICES
        if choice != TCGEN05_REGION_PID_TYPE_CLC
    )


def region_clc_plain(state: CuteTcgen05Config) -> bool:
    """Whether every GEMM launch of a materialized chain is a plain GEMM the
    CLC region schedule (``persistent_clc``) may deal: its complete
    allocation facts, no auxiliary epilogue operand, no batch, as the plain
    CLC search takes single GEMMs (``_plain_clc_persistence_search_enabled``).
    The schedule also needs the two-CTA region schedule
    (``repair._region_clc_supported``)."""
    return bool(state.materialized_pipeline_facts) and (
        all(batch == 1 for batch in state.materialized_matmul_batches)
        and all(
            pipeline_facts is not None
            and not pipeline_facts.has_auxiliary_loads
            and not pipeline_facts.rows
            and not pipeline_facts.exact_aux_itemsizes
            for pipeline_facts in state.materialized_pipeline_facts
        )
    )


def _region_pid_types(
    state: CuteTcgen05Config, config: dict[str, object]
) -> tuple[object, ...]:
    """The pid type each GEMM launch runs under, by region position.

    A flat ordered chain with a well-formed ``tcgen05_region_pid_types``
    runs each GEMM launch under its entry (``inherit`` keeps the flat
    launch; ``_stage_config`` projects the persistent ones); everywhere
    else every launch takes the kernel's ``pid_type``.
    """
    pid_type = config.get("pid_type")
    count = len(state.materialized_matmul_block_ids)
    values = config.get(TCGEN05_REGION_PID_TYPES_CONFIG_KEY)
    if (
        pid_type == "flat"
        and region_pid_type_choices(state) is not None
        and isinstance(values, list)
        and len(values) == count
        and all(value in TCGEN05_REGION_PID_TYPE_CHOICES for value in values)
    ):
        return tuple(
            pid_type if value == TCGEN05_REGION_PID_TYPE_INHERIT else value
            for value in values
        )
    return (pid_type,) * count


def _validate_optional_fragment_value(
    name: str, fragment: ConfigSpecFragment, value: object
) -> object:
    if isinstance(fragment, BooleanFragment):
        if type(value) is not bool:
            raise InvalidConfig(f"{name} must be a boolean, got {value!r}")
        return value
    if isinstance(fragment, EnumFragment):
        if value not in fragment.choices:
            raise InvalidConfig(
                f"{name} must be one of {fragment.choices!r}, got {value!r}"
            )
        return value
    if isinstance(fragment, IntegerFragment):
        if type(value) is not int:
            raise InvalidConfig(f"{name} must be an integer, got {value!r}")
        if value < fragment.low or value > fragment.high:
            raise InvalidConfig(
                f"{name} must be in [{fragment.low}, {fragment.high}], got {value!r}"
            )
        return value
    if isinstance(fragment, ListOf):
        if not isinstance(value, list) or len(value) != fragment.length:
            raise InvalidConfig(f"{name} requires a list of length {fragment.length}")
        return [
            _validate_optional_fragment_value(f"{name}[{index}]", fragment.inner, item)
            for index, item in enumerate(value)
        ]
    raise InvalidConfig(f"Unsupported optional fragment type for {name}")


def restrict_cluster_m_search(
    state: CuteTcgen05Config, choices: tuple[int, ...]
) -> None:
    assert choices, "tcgen05_cluster_m search must allow at least one value"
    if state.config_spec.has_explicit_pdl:
        choices = (1,)
    state.cluster_m_search_choices = choices
    if 2 not in choices:
        # Also disables clustered heuristic/FFI seeds after an allow request.
        state.cluster_m2_search_constraints = None


def allow_cluster_m2_search(
    state: CuteTcgen05Config,
    *,
    static_k: int,
    max_k_tiles: int = TCGEN05_TWO_CTA_MAX_K_TILES,
    allow_edge_k_tail_family: bool = False,
    allow_single_k_tile: bool = False,
    allow_fp8_small_grid: bool = False,
    allow_one_wave_tiles: bool = False,
    one_wave_only: bool = False,
    edge_pair128_only: bool = False,
    whole_k: bool = False,
    k_tail: bool = False,
    clips: bool = False,
) -> None:
    if (
        state.has_col_reduction_sink
        and state.matmul_fixed_block_sizes[0] == TCGEN05_ONE_CTA_MAX_BLOCK_M
    ):
        return
    assert static_k > 0, "static_k is required for cluster_m=2 K-cap checks"
    assert max_k_tiles > 0, "cluster_m=2 max K tiles must be positive"
    assert allow_one_wave_tiles or not one_wave_only
    assert allow_edge_k_tail_family or not edge_pair128_only
    assert not (k_tail and (whole_k or allow_edge_k_tail_family))
    state.cluster_m2_search_constraints = Tcgen05ClusterM2SearchConstraints(
        static_k=static_k,
        max_k_tiles=max_k_tiles,
        allow_edge_k_tail_family=allow_edge_k_tail_family,
        allow_single_k_tile=allow_single_k_tile,
        allow_fp8_small_grid=allow_fp8_small_grid,
        allow_one_wave_tiles=allow_one_wave_tiles,
        one_wave_only=one_wave_only,
        edge_pair128_only=edge_pair128_only,
        whole_k=whole_k,
        k_tail=k_tail,
        clips=clips,
    )
    restrict_cluster_m_search(state, (1, 2))


def _aux_tma_edge_search_enabled(state: CuteTcgen05Config) -> bool:
    # The TMA aux producer's original admission: the validated Target8-style
    # double-edge + K-tail family with ``cluster_m=2``. The CLC-persistent
    # variants and edge-perf knobs remain pinned to this slice.
    constraints = state.cluster_m2_search_constraints
    return (
        state.exact_shape_aux_kernel_detected
        and state.exact_aux_tma_provable
        and not state.matmul_has_leading_passthrough
        # an operand the producer's ring carries (not only a boolean mask)
        and not facts.producer_ring_aux_mask_only(state)
        and constraints is not None
        and constraints.allow_edge_k_tail_family
    )


def _aux_tma_full_tile_search_enabled(state: CuteTcgen05Config) -> bool:
    # Cycle 46: also admit aux-TMA on full-tile cluster_m=2 problems
    # (T14/T20/T25/T28 residual_add family). The codegen-side gate at
    # ``cute_mma.py`` ``tcgen05_static_output_tiles`` already accepts
    # full-tile shapes; only the search-space gate was excluding them.
    # Edge-perf knobs (``_set_clc_aux_tma_edge_perf_knobs``) and
    # CLC-persistent variants stay pinned to ``_aux_tma_edge_search_enabled``
    # so this widening does not perturb the 5000³ T12 family.
    constraints = state.cluster_m2_search_constraints
    return (
        state.exact_shape_aux_kernel_detected
        and state.exact_aux_tma_provable
        and not state.matmul_has_leading_passthrough
        # an operand the producer's ring carries (not only a boolean mask)
        and not facts.producer_ring_aux_mask_only(state)
        and constraints is not None
        and not constraints.allow_edge_k_tail_family
        and not constraints.one_wave_only
    )


def _batched_aux_tma_search_enabled(state: CuteTcgen05Config) -> bool:
    """Short-K batched exact-shape aux kernels (e.g. attention scores with
    K <= 256 and a rank-2 producer-ring aux operand) may use the dedicated
    producer-warp ``tma`` ring alongside CLC."""
    constraints = state.cluster_m2_search_constraints
    extents = state.matmul_compile_time_static_extents
    k = extents[2] if extents is not None and len(extents) == 3 else None
    rowvec_facts = state.rowvec_aux_facts
    return (
        state.matmul_has_leading_passthrough
        and state.exact_shape_aux_kernel_detected
        and state.exact_aux_tma_provable
        and not facts.exact_aux_mask_only(state)
        and rowvec_facts is not None
        and bool(rowvec_facts.producer_ring_aux_itemsizes)
        and constraints is not None
        and not constraints.allow_edge_k_tail_family
        and not constraints.one_wave_only
        and isinstance(k, int)
        and 0 < k <= 256
    )


def _aux_tma_search_enabled(state: CuteTcgen05Config) -> bool:
    # Members loops keep C-input aux staging disabled (one C ring shared across members).
    return state.member_count <= 1 and (
        _aux_tma_edge_search_enabled(state)
        or _aux_tma_full_tile_search_enabled(state)
        or _batched_aux_tma_search_enabled(state)
    )


def _pdl_searched(state: CuteTcgen05Config) -> bool:
    """Whether this kernel's tcgen05 surface launches as a dependent by default.

    sm_90+ targets with the knob (``griddepcontrol`` exists there): the
    fragment defaults to True and the search keeps it there
    (``optional_fragments``).  Fission bundles are excluded: their stages
    carry the materialized-operand protocol.
    """
    from ..autotune.flash_surface import pdl_searched

    return pdl_searched(state.config_spec) and not state.fission_bundle


def split_k_search_choices(state: CuteTcgen05Config) -> tuple[int, ...]:
    """The ``tcgen05_split_k`` values the search, the seeds and the defaults
    offer: ``split_k_admissible_choices``, or none under
    ``split_k_reduction="none"`` (torch's reduced-precision split-K flag off,
    through helion.inductor) or for D-less row-scatter sinks
    (``no_output_ring``), where every K loop runs unsplit."""
    if state.split_k_reduction == "none" or (
        state.pipeline_smem_facts is not None
        and state.pipeline_smem_facts.no_output_ring
    ):
        return ()
    return split_k_admissible_choices(state)


def region_split_k_choices(state: CuteTcgen05Config) -> tuple[int, ...]:
    """The ``tcgen05_region_split_k`` entries the GEMM launches of
    independent roots offer (``TCGEN05_SPLIT_K_SEARCH_CHOICES``, 1 first):
    none under ``split_k_reduction="none"``, which keeps every K loop
    unsplit, nor for a chain of dependent phases, whose launches read one
    another's outputs.  ``repair._region_split_k_refusal`` judges each
    launch's entry."""
    if (
        state.split_k_reduction == "none"
        or not state.region_merge_search_enabled
        or len(state.materialized_matmul_block_ids) < 2
    ):
        return ()
    return TCGEN05_SPLIT_K_SEARCH_CHOICES


def split_k_exchange_admitted(state: CuteTcgen05Config) -> bool:
    """Whether a K-split cluster (``tcgen05_cluster_split_k``) may exchange
    its partials rounded to the output dtype
    (``tcgen05_split_k_exchange="output"``): ``split_k_reduction="output"``
    (torch's default reduced-precision flags, through helion.inductor) and a
    16-bit output."""
    facts = state.pipeline_smem_facts
    return (
        state.split_k_reduction == "output"
        and facts is not None
        and facts.output_dtype_bytes == 2
    )


def split_k_exchange_search_enabled(state: CuteTcgen05Config) -> bool:
    """``tcgen05_split_k_exchange`` on the search surface: admitted, and the
    cluster's two-way split searched."""
    return split_k_exchange_admitted(state) and 2 in split_k_search_choices(state)


def dense_swap_ab_search_enabled(state: CuteTcgen05Config) -> bool:
    """Whether skinny-M ``tcgen05_swap_ab=True`` (one-CTA ``1 <= M < 64``, or
    wide-N 16-bit ``M == 64`` 2-CTA ``128x64``) is exposed on the search
    surface."""
    return (
        state.search_enabled
        and state.dense_swap_ab_eligible
        and not state.swap_ab
        and state.swapped_dense_gemm_facts is None
        and len(state.config_spec.matmul_facts) == 1
        and state.matmul_inputs_tma_provable
        and not state.matmul_has_leading_passthrough
        and not state.kernel_has_atomics
        and not state.materialized_matmul_block_ids
        and state.grouped_worklist_smem_facts is None
        and not state.grouped_row_union_eligible
    )


def side_k_stats_cache_search_enabled(state: CuteTcgen05Config) -> bool:
    """Whether ``tcgen05_a_side_k_stats_cache`` is offered on the search surface:
    an unbatched, non-grouped read-only SMEM side K-reduction with static N
    spanning multiple N tiles (at least 2 tiles of the narrowest 128-col MMA)."""
    if (
        not state.a_side_k_reduction
        or state.a_side_k_reduction_with_prologue
        or state.prologue_is_batched
        or state.matmul_has_leading_passthrough
        or state.matmul_rhs_is_grouped
        or state.grouped_worklist_smem_facts is not None
    ):
        return False
    ext = state.matmul_compile_time_static_extents
    return ext is not None and isinstance(ext[1], int) and ext[1] > 128


def fallback_cluster_search_enabled(state: CuteTcgen05Config) -> bool:
    """``tcgen05_fallback_cluster`` on the search surface (beside a
    searched ``tcgen05_cluster_n=2``): an unbatched GEMM without an operand
    prologue — or an SMEM side K-reduction (``a_side_k_reduction``, excluding
    paired-K and dual-AB prologues) — whose analyzed stores (adopted aux-only
    stores included) load no non-broadcast auxiliary tensor (plain epilogue,
    or 1-D broadcast SIMT auxiliary loads such as bias/scale);
    ``repair._normalize_fallback_cluster`` keeps it on the 4-CTA pair cluster
    of the persistent pipelines only."""
    return (
        not state.matmul_has_leading_passthrough
        and (
            not state.prologue_active
            or (
                state.a_side_k_reduction
                and not state.prologue_paired_k
                and state.prologue_side != "AB"
            )
        )
        and state.grouped_worklist_smem_facts is None
        and (
            not state.non_broadcast_aux_kernel_detected
            or (
                state.exact_shape_aux_kernel_detected
                and (
                    state.exact_aux_tma_provable
                    or state.exact_aux_tma_failure_is_rank2_bool_only
                )
            )
        )
    )


def fallback_cluster_searched(state: CuteTcgen05Config) -> bool:
    """Whether a search carries ``tcgen05_fallback_cluster``: the plain
    GEMM's gate (``fallback_cluster_search_enabled``), or a grouped worklist
    whose pairs can run two to a cluster
    (``grouped_column_lanes_supported``)."""
    return (
        fallback_cluster_search_enabled(state) or state.grouped_column_lanes_supported
    )


def batched_tma_hints(state: CuteTcgen05Config) -> bool:
    """Whether a ``load_eviction_policies`` hint can reach the TMA copies of
    a GEMM of this kernel (``cute_mma._tma_cache_keywords``): a batched GEMM
    that is not grouped, the kernel's own or one of its launches
    (``materialized_matmul_has_leading_passthrough``), whose operands both
    carry the batch dim. A batch with one shared matrix takes no hint. The
    rule counts loads by rank: two loads of rank 3 or more stand for the
    two operands, so a third tensor of that rank beside a shared matrix
    counts as well. The facts tag a GEMM's operand loads
    (``MemoryOpFact.matmul_operand``, which
    ``search_surface._batched_tma_slots`` reads); this rule was checked
    over the test kernels without the tag and is left that wide, and which
    copies a config's lowering issues is not the facts' to say. One copy
    takes one ``cache_policy``: a config of such a kernel names an operand
    policy or a hint, not both (``repair._normalize_operand_l2_policy``;
    the lowering refuses the pair by the copies' own condition, behind
    ``cute_mma._tma_cache_keywords``)."""
    return (
        (state.matmul_has_leading_passthrough and not state.matmul_rhs_is_grouped)
        or any(state.materialized_matmul_has_leading_passthrough)
    ) and sum(
        op.ndim >= 3 and op.eviction_index is not None
        for op in state.config_spec.memory_op_facts
    ) >= 2


def operand_l2_policy_admitted(state: CuteTcgen05Config) -> bool:
    """Whether a config of this kernel may name an L2 cache policy for an
    operand's TMA loads (``TCGEN05_L2_POLICY_A_CONFIG_KEY``): a dense GEMM,
    whose AB pipeline issues the copies that carry it. The grouped
    schedules reuse one descriptor per group and take their hint from
    ``load_eviction_policies`` (``cute_mma._tma_cache_keywords``; a
    batch's copies take either, ``batched_tma_hints``); a
    kernel with an operand prologue, a TMEM-A ring or a side K-reduction
    (``prologue_active``) issues its raw stages through copies of its own
    (``cute_mma._tma_copy_prologue_src``; the TMEM-A ring's take
    ``tmem_a_evict_first``) and has not been run with a policy. One copy
    takes one ``cache_policy``."""
    return (
        state.search_enabled
        and state.grouped_worklist_smem_facts is None
        and not state.prologue_active
    )


def operand_l2_policy_search_enabled(state: CuteTcgen05Config) -> bool:
    """Whether the two policies are coordinates of the search: where they
    are admitted, the tcgen05 family runs the GEMM (a search of the
    register-MMA family alone for a cast operand has no such coordinates:
    ``repair._pin_warp_mma_inert_knobs``) and both operands pass the
    TensorMap proof, so that some config loads them through TMA. A GEMM of
    one row that the register-MMA family is offered
    (``single_row_gemm``) has operands read as loaded: the family's hinted
    packets carry B's policy as they do beside the tcgen05 family on any
    other GEMM (bf16 1x4096x4096 on GB300, the family's two-warp 16x32 tile
    on a 12-chunk ring: 9.4 us without a policy, 8.8 to 9.1 with
    ``evict_first`` on B), and not A's (``operand_l2_policy_search_keys``).
    ``flat_fields`` takes them out again where the seeds name a grouped
    mode, and ``search_surface.cute_flat_fields`` where the search draws
    the hints of a batch's TMA copies (``batched_tma_hints``) and not the
    register-MMA family."""
    return (
        operand_l2_policy_admitted(state)
        and state.tcgen05_family_admitted
        and state.matmul_inputs_tma_provable
    )


def operand_l2_policy_search_keys(state: CuteTcgen05Config) -> tuple[str, ...]:
    """The operand policies that are coordinates of the search: both where
    ``operand_l2_policy_search_enabled``, and B's alone for a GEMM of one
    row that the register-MMA family is offered (``single_row_gemm``). The
    family's A packets of its one row inside M are predicated per lane,
    and the launcher's SASS check refuses every hinted ``cp.async`` of
    that form (``cute_mma_dag.MMA_DAG_HINTED_CP_ASYNC_CHECK``: it keeps a
    uniform register in its shared address), so a policy on A there is a
    kernel that does not launch: every one of the 82 configs with one in
    two cold searches of bf16 1x4096x4096 on GB300. A config of the family
    that names it runs A's packets plain
    (``repair._pin_warp_mma_inert_knobs``). The tcgen05 family's
    zero-filled tile of the same search (``tcgen05_shape_rejected``) reads
    its one row of A once and streams B, the operand the policy is for; A's
    policy has not been run on that tile and is no coordinate there
    either. Where the search also draws the swapped tcgen05 tile
    (``dense_swap_ab_search_enabled``) both are coordinates: a swapped
    kernel's A is the GEMM's B, the operand it streams, and its B is the one
    row that every tile reads again. A's policy is then the swapped
    config's alone (``repair._fix_single_row_policy_a_search_config``)."""
    if not operand_l2_policy_search_enabled(state):
        return ()
    if state.single_row_gemm and not dense_swap_ab_search_enabled(state):
        return (TCGEN05_L2_POLICY_B_CONFIG_KEY,)
    return TCGEN05_L2_POLICY_CONFIG_KEYS


def persistent_grid_rounds_search_enabled(state: CuteTcgen05Config) -> bool:
    """Whether ``tcgen05_persistent_grid_rounds`` is a coordinate of the
    search (``TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY``): on the dense
    GEMMs whose operands the tcgen05 family loads through TMA
    (``operand_l2_policy_search_enabled``, which leaves out a kernel with
    an operand prologue, a TMEM-A ring or a side K-reduction: such a launch
    keeps the cap grid, ``repair._persistent_grid_rounds_live``), whose
    static-persistent launches walk their tiles in rounds. A sample whose
    launch takes one round, or keeps the cap grid whatever the knob, keeps
    the default (``repair._fix_persistent_grid_rounds_search_config``)."""
    return operand_l2_policy_search_enabled(state)


def ab_ring_shift_search_enabled(state: CuteTcgen05Config) -> bool:
    """Whether ``tcgen05_ab_ring_shift`` is a coordinate of the search
    (``TCGEN05_AB_RING_SHIFT_CONFIG_KEY``): where the tcgen05 family runs a
    dense GEMM and the search samples the two-warp producer that a ring per
    operand runs on (``shared_ring_producer_search_enabled``). A grouped
    schedule's configs never take the shift, and neither do the kernels
    whose stages hold more than one copy of an operand or walk more than
    one K range (``repair.ab_ring_shift_admitted``,
    ``repair.ab_ring_shift_split``)."""
    return (
        state.tcgen05_family_admitted
        and state.grouped_worklist_smem_facts is None
        and shared_ring_producer_search_enabled(state)
        and repair.ab_ring_shift_admitted(state)
    )


def split_k_admissible_choices(state: CuteTcgen05Config) -> tuple[int, ...]:
    """The ``tcgen05_split_k`` values the GEMM can take: splits no deeper than
    the K loop of the smallest K tile the search admits, for a static-shape
    unbatched GEMM (or batched dual-B, whose wave count is scaled by the
    leading batch multiplier) whose 128x128 output tiles make less than one
    and a half waves.  The flat one-CTA pipeline takes the powers of two, the
    persistent role-local pipeline every value (``repair._normalize_split_k``)."""
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    if (
        not state.search_enabled
        # A tile body with an atomic, an extra store or a branch would
        # run that effect once per split.
        or not state.split_k_plain_body
        or extents is None
        or fragments is None
        or (state.matmul_leading_work_multiplier != 1 and state.dual_b_count == 1)
        # a batch of one: codegen splits no leading passthrough axis except dual-B
        or (state.matmul_has_leading_passthrough and state.dual_b_count == 1)
        or state.grouped_worklist_smem_facts is not None
        or any(value is None or value <= 0 for value in extents)
    ):
        return ()
    m, n, k = cast("tuple[int, int, int]", extents)
    batch_mult = max(1, state.matmul_leading_work_multiplier)
    if (
        state.device_sm_count > 0
        and 2 * batch_mult * -(-m // 128) * -(-n // 128) >= 3 * state.device_sm_count
    ):
        # At least one and a half waves of 128x128 output tiles: their
        # quantization costs at most a third of a wave, which splitting
        # would trade for the partial exchange. Fewer tiles leave a
        # fractional wave that the (tile, split) units of a persistent
        # pid type can fill. Without an SM count (hosts without a device)
        # the knob stays searchable and so do its seeds.
        return ()
    k_tiles = -(-k // fragments[2].low)
    return tuple(
        split for split in TCGEN05_SPLIT_K_SEARCH_CHOICES if 1 < split <= k_tiles
    )


def split_k_tiles_supported(
    state: CuteTcgen05Config, *, bm: int, bn: int, bk: int
) -> bool:
    """Whether split-K runs ``bm x bn x bk`` tiles: whole tiles, or any on
    the flat-edge TMA path (``split_k_flat_edge_tma``, recorded at bind:
    the partial tiles' K tails and edges store through it)."""
    return state.split_k_flat_edge_tma or facts._static_full_tiles(
        state, bm=bm, bn=bn, bk=bk
    )


def _grouped_worklist_search_pid(state: CuteTcgen05Config) -> str | None:
    """The persistent pid type a sampled grouped worklist runs under.

    The kernel's preferred persistent pid type. Where its own pid types leave
    the persistent ones out (the two-CTA launch-grid contract of a dense
    schedule, which a worklist does not run), the pid type its compiler
    worklist seeds carry: the pid fragment encodes that one as a seed value.
    """
    pid = facts._preferred_persistent_pid_type(state)
    if pid is not None:
        return pid
    for seed in state.config_spec.compiler_seed_configs:
        pid = seed.get("pid_type")
        if (
            seed.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
            == TCGEN05_GROUPED_MODE_WORKLIST_NM
            and isinstance(pid, str)
            and pid.startswith("persistent_")
        ):
            return pid
    return None


def _is_grouped_mailbox_clc_admitted(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    """Whether ``config`` is an admitted device-offsets ``GROUPED_MAILBOX`` CLC
    schedule (M,N orientation or full-allocation A, single-cluster along N)."""
    return (
        repair._is_grouped_mailbox_clc_config(config)
        and state.grouped_device_worklist_supported
        and config.get("tcgen05_cluster_n", 1) == 1
        and (
            config.get(TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY) is True
            or config.get("tcgen05_grouped_worklist_orientation") == "mn"
        )
    )


def prepare_normalization(
    state: CuteTcgen05Config, config: dict[str, object], *, fix_invalid: bool
) -> None:
    if state.unsigned_segment_fallback is not None and not state.search_enabled:
        # The old default carried the batch raster even when it ran the
        # generic kernel. It has no effect on that kernel.
        if config.get(TCGEN05_BATCH_RASTER_CONFIG_KEY) == TCGEN05_BATCH_RASTER_DEFAULT:
            config.pop(TCGEN05_BATCH_RASTER_CONFIG_KEY)
        if state.unsigned_segment_fallback == "grouped" and (
            config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
            == TCGEN05_GROUPED_MODE_WORKLIST_NM
            or config.get(GROUPED_ROW_UNION_KEY) is True
            or config.get(WARP_MMA_FAMILY_KEY) == MATMUL_FAMILY_WARP_MMA
        ):
            # A saved grouped schedule can have come from the old one-
            # interval rewrite, e.g. uint16 rows with a 65535-lane source
            # block. Preserve its tile sizes and grid for the generic loop.
            if not fix_invalid:
                logging.getLogger(__name__).warning(
                    "Unsigned arange padding can wrap. Using the generic "
                    "segmented GEMM because a grouped schedule cannot "
                    "represent two row intervals per group."
                )
            for key in CUTE_TCGEN05_OPTION_KEYS.intersection(config):
                config.pop(key)
            for key in (
                WARP_MMA_FAMILY_KEY,
                WARP_MMA_WARPS_KEY,
                WARP_MMA_STAGES_KEY,
                WARP_MMA_K_SPLIT_KEY,
                WARP_MMA_AUX_LOAD_KEY,
            ):
                config.pop(key, None)

    # Grouped worklists enumerate device-provided tiles in a persistent
    # worker. A sampled flat grid has no worker body: codegen refuses it
    # (``persistent_pid``). The sample keeps its worklist and MMA choices
    # under the persistent pid type its family runs under. A neighbor that
    # moved only the pid type of a static-persistent worklist keeps its
    # model, and a sample without a persistent model takes the
    # static-persistent one.
    device_worklist_sample = (
        fix_invalid
        and state.search_enabled
        and state.grouped_device_worklist_supported
        and config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
        == TCGEN05_GROUPED_MODE_WORKLIST_NM
    )
    if (
        device_worklist_sample
        and config.get("pid_type") == "flat"
        and (pid := _grouped_worklist_search_pid(state)) is not None
    ):
        config["pid_type"] = pid
        if config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY) in (
            None,
            Tcgen05PersistenceModel.NON_PERSISTENT.value,
        ):
            config[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY] = (
                Tcgen05PersistenceModel.STATIC_PERSISTENT.value
            )
    # Device-worklist samples drop runtime-direct (the host tile table is
    # unavailable when split sizes live on device) and demote CLC to
    # static-persistent except on admitted GROUPED_MAILBOX CLC shapes (M,N or
    # full-allocation A with cluster_n=1).
    if device_worklist_sample:
        if config.get(TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY) is True:
            config.pop(TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY)
        if repair._is_grouped_clc_config(
            config
        ) and not _is_grouped_mailbox_clc_admitted(state, config):
            # (the scheduler role goes with the model, as in the grouped CLC
            # check below)
            config[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY] = (
                Tcgen05PersistenceModel.STATIC_PERSISTENT.value
            )
            config[TCGEN05_STRATEGY_CONFIG_KEY] = (
                Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value
            )
            config[TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY] = 0
    # Normalize grouped dual-B before the M,N projection and full-allocation
    # checks below: dual-B rewrites sampled N,M configs onto M,N, and those
    # checks must see the final orientation so normalization is idempotent.
    repair._normalize_grouped_dual_b(state, config, fix_invalid=fix_invalid)
    # A sampled M,N worklist is projected onto its physical profile first:
    # the full-allocation, ring and panel options below are judged on the
    # CTA pair, row tile and width that codegen will see.
    if fix_invalid:
        repair._fix_grouped_mn_worklist_search_config(state, config)
        # A row tile that names no device row tile (``None``, the default of
        # the row-tile fragment, or a value outside the choices) goes here
        # and not in the row-tile check below: the worklist runs on the
        # default row tile, and the passes in between judge it on that tile
        # (the worklist projection reads no profile off the unknown one).
        row_tile_key = TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY
        row_tile = config.get(row_tile_key)
        if row_tile_key in config and (
            type(row_tile) is not int
            or row_tile not in TCGEN05_GROUPED_WORKLIST_DEVICE_SOURCE_M_TILE_CHOICES
        ):
            config.pop(row_tile_key)
    # Only an M,N worklist can multicast across N. Repair the sampled cluster
    # before judging its full-allocation and pipeline options. Otherwise the
    # dense-cluster projection later widens the worklist's logical N to 256.
    if (
        fix_invalid
        and state.search_enabled
        and config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
        == TCGEN05_GROUPED_MODE_WORKLIST_NM
        and config.get("tcgen05_grouped_worklist_orientation", "nm") == "nm"
        and config.get("tcgen05_cluster_n", 1) == 2
        # (two column tiles per cluster of an N,M worklist launched with its
        # pair as the fallback, ``grouped_column_lanes_supported``: the
        # cluster multicasts the packed rows across the physical M axis and
        # keeps the worklist's logical tile; judged by
        # ``repair._normalize_fallback_cluster`` once the tile is final)
        and not (
            state.grouped_column_lanes_supported
            and tcgen05_fallback_cluster_shape(config) is not None
        )
    ):
        config["tcgen05_cluster_n"] = 1
    if not state.materialized_matmul_block_ids:
        # (independent GEMM roots: ``repair._normalize_region_aligned_n``,
        # once their merged launch has tied the roots' tiles)
        repair._normalize_dense_aligned_n(state, config, fix_invalid=fix_invalid)
    repair._normalize_warp_mma_family(state, config, fix_invalid=fix_invalid)
    repair._normalize_batch_raster(state, config, fix_invalid=fix_invalid)
    repair._normalize_operand_l2_policy(state, config, fix_invalid=fix_invalid)
    repair._normalize_persistent_grid_cap(state, config, fix_invalid=fix_invalid)
    repair._normalize_persistent_grid_rounds(state, config, fix_invalid=fix_invalid)
    # An explicit physical schedule owns its projection.  Validate the
    # requested carrier before generic block normalization can repair it.
    repair._normalize_grouped_row_union(
        state,
        config,
        fix_invalid=fix_invalid,
        validate_schedule=physical_schedule(config) is not None,
    )
    repair._normalize_grouped_full_coverage(state, config, fix_invalid=fix_invalid)
    repair._normalize_grouped_ab_tile_k(
        state, config, fix_invalid=fix_invalid, sampled=fix_invalid
    )
    # In N,M orientation physical A is the grouped weight. The typed
    # contraction can disprove the mapping of its immutable descriptor,
    # independently of output aliasing: the sample keeps its schedule and
    # the dynamic descriptor before the options below are judged. It is
    # judged on the tile, block K and cluster the search's worklist
    # projection will give the sample (a one-CTA sample on a 224 or 256 row
    # tile runs on the pair, whose physical M tile is 256): the output shift,
    # the ring and the epilogue rounds below depend on the descriptor the
    # sample ends on.
    if fix_invalid:
        repair._fix_grouped_nm_weight_descriptor_search_config(state, config)
        if (
            config.get(TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY) is True
            and TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY
            not in repair._grouped_worklist_search_projection(state, config)
        ):
            config.pop(TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY)
    # In M,N orientation transposed weights are the worklist's MN-major B,
    # which supports immutable descriptors only via rank-3 B when
    # ``grouped_mn_full_allocation_supported`` holds (contiguous MN-major
    # weights within the rank-3 index domain and pure output proof). Where that
    # proof does not hold, a sampled M,N worklist falls back to the mutable
    # per-group descriptors.
    if (
        fix_invalid
        and state.grouped_device_mn_major_b_offered
        and not state.grouped_mn_full_allocation_supported
        and config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
        == TCGEN05_GROUPED_MODE_WORKLIST_NM
        and config.get("tcgen05_grouped_worklist_orientation", "nm") == "mn"
        and config.get(TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY) is True
    ):
        config.pop(TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY)
    # In M,N orientation the immutable input descriptors (full-allocation A)
    # need the pure worklist proof, on a fresh output or on a caller's
    # output behind the launch guard (for a worklist without an output
    # descriptor: the proof of its immutable inputs). Where the binding has
    # neither, the compiler's own M,N seeds leave the option out
    # (``_tcgen05_grouped_mn_device_tile_seeds`` reads these facts), and a
    # sampled M,N worklist keeps its tiles on the mutable descriptors with
    # them: codegen would refuse every such sample after its render.
    # Explicit requests still go through the full codegen proof.
    if (
        fix_invalid
        and state.search_enabled
        and not state.grouped_d_shift_supported
        and not state.grouped_guarded_d_shift_supported
        and not state.grouped_mn_full_allocation_supported
        and config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
        == TCGEN05_GROUPED_MODE_WORKLIST_NM
        and config.get("tcgen05_grouped_worklist_orientation", "nm") == "mn"
        and config.get(TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY) is True
    ):
        config.pop(TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY)
    repair._normalize_grouped_d_shift(
        state, config, fix_invalid=fix_invalid, sampled=fix_invalid
    )
    repair._normalize_grouped_a_producer(state, config, fix_invalid=fix_invalid)
    repair._normalize_grouped_balanced_workers(
        state, config, fix_invalid=fix_invalid, sampled=fix_invalid
    )
    repair._normalize_grouped_prefix_adaptive_n(
        state, config, fix_invalid=fix_invalid, sampled=fix_invalid
    )
    repair._normalize_grouped_panel_adaptation(state, config, fix_invalid=fix_invalid)
    # A 2x2 cluster on an odd N tile count is repaired to the pair before
    # the fanout is judged, so the sample keeps its fanout and its pair
    # (judged again on the final tile in ``normalize_strategy``).
    repair._validate_cluster_n_pairs_n_tiles(state, config, fix_invalid=fix_invalid)
    repair._normalize_epilogue_fanout(state, config, fix_invalid=fix_invalid)
    repair._normalize_warp_register_reallocation(state, config, fix_invalid=fix_invalid)
    full_a_key = TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY
    if full_a_key in config:
        if config[full_a_key] is False:
            config.pop(full_a_key)
        elif config[full_a_key] is not True or not (
            state.search_enabled
            and (
                repair._grouped_grid_multiplier_supported(
                    {**config, "num_sm_multiplier": 2}
                )
                or (
                    state.grouped_device_worklist_supported
                    and config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
                    == TCGEN05_GROUPED_MODE_WORKLIST_NM
                    and config.get("tcgen05_cluster_m", 1) in (1, 2)
                    and config.get("tcgen05_cluster_n", 1)
                    in (
                        (1, 2)
                        if config.get("tcgen05_grouped_worklist_orientation", "nm")
                        == "mn"
                        and config.get("tcgen05_cluster_m", 1) == 2
                        else (1,)
                    )
                    and config.get("num_sm_multiplier", 1) == 1
                    and not repair._is_grouped_runtime_direct_clc_config(config)
                    and config.get(TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY, False)
                    is False
                    and config.get(TCGEN05_GROUPED_STATIC_PROBLEM_SIGNATURE_CONFIG_KEY)
                    is None
                )
            )
            and config.get(
                TCGEN05_GROUPED_FULL_COVERAGE_CONFIG_KEY,
                TCGEN05_GROUPED_FULL_COVERAGE_OFF,
            )
            == TCGEN05_GROUPED_FULL_COVERAGE_OFF
            and physical_schedule(config) is None
        ):
            if fix_invalid:
                config.pop(full_a_key)
            else:
                raise InvalidConfig(
                    f"{full_a_key}=True requires an independent device N,M worklist"
                )
    repair._normalize_grouped_grid_multiplier(config, fix_invalid=fix_invalid)
    grouped_mode = config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
    grouped_clc = repair._is_grouped_clc_config(config)
    grouped_mailbox_clc = _is_grouped_mailbox_clc_admitted(state, config)
    if grouped_clc and not (
        repair._is_grouped_runtime_direct_clc_config(config) or grouped_mailbox_clc
    ):
        if fix_invalid:
            config.pop(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY, None)
            config[TCGEN05_STRATEGY_CONFIG_KEY] = (
                Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value
            )
            config[TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY] = 0
        else:
            raise InvalidConfig(
                "tcgen05 grouped CLC persistence requires "
                f"{TCGEN05_GROUPED_MODE_CONFIG_KEY}="
                f"{TCGEN05_GROUPED_MODE_WORKLIST_NM!r}, "
                f"{TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY}=True, and no "
                f"{TCGEN05_GROUPED_STATIC_PROBLEM_SIGNATURE_CONFIG_KEY}; the "
                "launcher must build an exact one-record-per-cluster tile table"
            )
    grouped_clc = repair._is_grouped_clc_config(config)
    if grouped_clc and (
        config.get(TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY, 0) != 0
    ):
        if fix_invalid:
            config.pop(TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY, None)
        else:
            raise InvalidConfig(
                "tcgen05 grouped CLC launches its exact full tile-record grid; "
                "reserved_sms cannot limit that grid"
            )
    source_m_tile_key = TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY
    source_m_tile = config.get(source_m_tile_key)
    if source_m_tile_key in config and (
        type(source_m_tile) is not int
        or source_m_tile not in TCGEN05_GROUPED_WORKLIST_DEVICE_SOURCE_M_TILE_CHOICES
        or config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
        != TCGEN05_GROUPED_MODE_WORKLIST_NM
    ):
        if fix_invalid:
            config.pop(source_m_tile_key)
        else:
            raise InvalidConfig(
                f"{source_m_tile_key} requires "
                f"{TCGEN05_GROUPED_MODE_CONFIG_KEY}="
                f"{TCGEN05_GROUPED_MODE_WORKLIST_NM!r} and one of "
                f"{TCGEN05_GROUPED_WORKLIST_DEVICE_SOURCE_M_TILE_CHOICES}, got "
                f"{source_m_tile!r}"
            )
    mma_m = config.get(TCGEN05_GROUPED_WORKLIST_MMA_M_CONFIG_KEY)
    if mma_m is not None and (
        type(mma_m) is not int
        or mma_m not in (64, 128, 256)
        or grouped_mode != TCGEN05_GROUPED_MODE_WORKLIST_NM
    ):
        if fix_invalid:
            config.pop(TCGEN05_GROUPED_WORKLIST_MMA_M_CONFIG_KEY)
        else:
            raise InvalidConfig(
                f"{TCGEN05_GROUPED_WORKLIST_MMA_M_CONFIG_KEY} requires "
                f"{TCGEN05_GROUPED_MODE_CONFIG_KEY}="
                f"{TCGEN05_GROUPED_MODE_WORKLIST_NM!r} and a physical M "
                "dimension in (64, 128, 256)"
            )
    signature_key = TCGEN05_GROUPED_STATIC_PROBLEM_SIGNATURE_CONFIG_KEY
    runtime_direct_key = TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY
    if config.get(runtime_direct_key) is True and (
        grouped_mode != TCGEN05_GROUPED_MODE_WORKLIST_NM or signature_key in config
    ):
        if fix_invalid:
            config.pop(runtime_direct_key)
        else:
            raise InvalidConfig(
                f"{runtime_direct_key}=True requires "
                f"{TCGEN05_GROUPED_MODE_CONFIG_KEY}="
                f"{TCGEN05_GROUPED_MODE_WORKLIST_NM!r} and no "
                f"{signature_key}; unsupported requests must not silently "
                "fall back to the legacy grouped scheduler"
            )
    l2_swizzle_size = config.get(TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY, 1)
    device_mn_swizzle = (
        state.grouped_device_mn_swizzle_supported
        or state.grouped_program_mn_panel_supported
        or state.grouped_named_mn_panel_supported
    ) and config.get("tcgen05_grouped_worklist_orientation", "nm") == "mn"
    if (
        grouped_mode == TCGEN05_GROUPED_MODE_WORKLIST_NM
        and type(l2_swizzle_size) is int
        and l2_swizzle_size > 1
        and config.get(runtime_direct_key) is not True
        and not device_mn_swizzle
    ):
        if fix_invalid:
            config[TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY] = 1
        else:
            raise InvalidConfig(
                f"{TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY}>1 for "
                f"{TCGEN05_GROUPED_MODE_CONFIG_KEY}="
                f"{TCGEN05_GROUPED_MODE_WORKLIST_NM!r} requires "
                f"{runtime_direct_key}=True so the host runtime tile table "
                "owns panel rastering"
            )
    # (after the panel width is final: the mixed rows are a named panel's)
    repair._normalize_grouped_mixed_rows(state, config, fix_invalid=fix_invalid)
    if signature_key in config:
        try:
            parse_tcgen05_grouped_static_problem_signature(config[signature_key])
        except InvalidConfig:
            if fix_invalid:
                config.pop(signature_key)
            else:
                raise
        else:
            if config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) not in (
                TCGEN05_GROUPED_MODE_STATIC,
                TCGEN05_GROUPED_MODE_DIRECT,
                TCGEN05_GROUPED_MODE_DYNAMIC,
            ):
                if fix_invalid:
                    config.pop(signature_key)
                else:
                    raise InvalidConfig(
                        f"{signature_key} requires "
                        f"{TCGEN05_GROUPED_MODE_CONFIG_KEY} to be "
                        f"{TCGEN05_GROUPED_MODE_STATIC!r}, "
                        f"{TCGEN05_GROUPED_MODE_DIRECT!r} or "
                        f"{TCGEN05_GROUPED_MODE_DYNAMIC!r}"
                    )
    reserved_sms_key = TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY
    reserved_sms = config.get(reserved_sms_key)
    if reserved_sms_key in config and (
        type(reserved_sms) is not int
        or reserved_sms < 0
        or reserved_sms > TCGEN05_GROUPED_STATIC_RESERVED_SMS_MAX
    ):
        if fix_invalid:
            config.pop(reserved_sms_key)
        else:
            raise InvalidConfig(
                f"{reserved_sms_key} must be an "
                f"integer in [0, {TCGEN05_GROUPED_STATIC_RESERVED_SMS_MAX}], "
                f"got {reserved_sms!r}"
            )
    if reserved_sms == 0:
        config.pop(reserved_sms_key, None)
    if (
        fix_invalid
        and config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) not in TCGEN05_GROUPED_MODES
    ):
        config.pop(TCGEN05_GROUPED_MODE_CONFIG_KEY, None)


def allow_ab_stages_three_search(
    state: CuteTcgen05Config,
    *,
    dtype_bytes: int,
    device: torch.device,
    output_dtype_bytes: int | None = None,
    output_stores: int = 1,
) -> None:
    assert dtype_bytes > 0, "dtype_bytes must be positive"
    if facts._matmul_axis_specs(state) is None:
        state.ab_stages_three_search_constraints = None
        return
    budget_bytes = target_facts.per_cta_ab_smem_budget_bytes(device)
    if budget_bytes <= 0:
        state.ab_stages_three_search_constraints = None
        return
    state.ab_stages_three_search_constraints = Tcgen05AbStagesThreeSearchConstraints(
        dtype_bytes=dtype_bytes,
        per_cta_smem_budget_bytes=budget_bytes,
        output_dtype_bytes=(
            output_dtype_bytes if output_dtype_bytes in (1, 2, 4) else None
        ),
        output_stores=max(1, output_stores),
    )


def allow_deep_direct_entry_validation(
    state: CuteTcgen05Config, *, device: torch.device
) -> None:
    state.deep_direct_entry_validation_enabled = (
        facts._direct_entry_k_block_index(state) is not None
        and target_facts.per_cta_ab_smem_budget_bytes(device) > 0
    )


def epilogue_group_search_enabled(state: CuteTcgen05Config) -> bool:
    """Whether the epilogue subtile and warp-group knobs are searched.

    Both act on a heavy epilogue -- several output stores, an exact-shape
    auxiliary read or a transcendental op (whose default runs two groups,
    three over a CTA pair's short K loop,
    ``CuteTcgen05DefaultTileHeuristic._multi_group_epilogue_values``)
    -- whose per-subtile chain a one-tile per-CTA grid leaves exposed; a
    plain store's search keeps its surface (an explicit config is
    validated everywhere).
    """
    facts = state.rowvec_aux_facts
    pipeline = state.pipeline_smem_facts
    return state.search_enabled and (
        state.exact_shape_aux_kernel_detected
        or (facts is not None and facts.output_count >= 2)
        or (pipeline is not None and pipeline.epilogue_transcendental)
    )


def epilogue_subtile_loop_search_enabled(state: CuteTcgen05Config) -> bool:
    """Whether ``tcgen05_epi_subtile_loop`` is searched: on a kernel whose
    epilogue chain has a transcendental op, the body the rolled loop keeps
    one copy of. A plain, row-bias or residual store runs fastest unrolled
    (``TCGEN05_EPI_SUBTILE_LOOP_CONFIG_KEY``), so its search keeps its
    surface; an explicit config is validated everywhere. The paired
    pipeline's facts name the op for 16-bit and FP8 operands, the store
    chains' facts for every tcgen05 kernel (a tf32 GEMM's GELU).

    The op has to be one the loop's body computes. A staged epilogue has
    no per-subtile loop of the store lowering (every form of the knob
    renders one kernel there), so it is not searched; nor is a kernel
    that stores no tile (``no_output_ring``: the row-scatter sinks walk
    their rows from registers, ``tcgen05.row_scatter_epilogue``), whose
    seeds would otherwise carry a stamp that changes nothing. An op that the
    row-vector hoist computes once per column of a tile
    (``c * sigmoid(gate[n])``) leaves the body a row-bias store's, but
    only on the tiles where the hoist runs (128 rows or more per CTA): a
    64-row tile and a 128-row CTA pair compute it per element. The hoist
    is a config's, so such a kernel keeps the knob on its surface; none
    of its seeds asks for the rolled loop
    (``repair.epi_subtile_loop_math_bound``).
    """
    pipeline = state.pipeline_smem_facts
    rowvec = state.rowvec_aux_facts
    return (
        state.search_enabled
        and not state.staged_epilogue
        and not (pipeline is not None and pipeline.no_output_ring)
        and (
            (pipeline is not None and pipeline.epilogue_transcendental)
            or (rowvec is not None and rowvec.transcendental_ops > 0)
        )
    )


def _clc_persistence_search_enabled(state: CuteTcgen05Config) -> bool:
    """CLC (hardware tile-scheduler) persistence search gate, sm100+ only.

    Two validated families: the aux-TMA edge+K-tail family (its original
    scope) and the full-tile cluster_m=2 family without a producer warp
    (see ``_plain_clc_persistence_search_enabled``).
    """
    capability = state.config_spec.target_device_capability
    if capability is None:
        return False
    if capability[0] < 10 or (
        "flat" not in state.allowed_pid_types
        and state.config_spec.disallowed_pid_type_reasons.get("flat")
        != facts.PROLOGUE_PERSISTENT_PID_REASON
    ):
        return False
    return _aux_tma_edge_search_enabled(state) or _plain_clc_persistence_search_enabled(
        state
    )


def _plain_clc_persistence_search_enabled(state: CuteTcgen05Config) -> bool:
    """Full-tile cluster_m=2 CLC for plain matmuls and batched aux epilogues
    over whole pair tiles (``c_input_warps=0``).

    The CLC scheduler warp replaces the static tile sweep with the
    hardware tile scheduler, which keeps CTAs fed as tiles finish at
    uneven rates. On B200 this wins across full-tile shapes (fp16
    16384^3: 890 vs 738 TFLOP/s; bf16 8192x28672x8192: 956 vs 906; fp16
    2048x128256x4096: 914 vs 878; fp16 4096^3: 1038 vs 981 — same-GPU
    probe pairs) and on the deep-AB edge family (bf16 5000^3: 883 vs 859),
    matching quack's is_dynamic_persistent=True default. Rank-2 aux kernels
    without dedicated C-input producer warps (``epi_tma`` or SIMT/rowvec aux)
    outside the edge + K-tail family (``not constraints.allow_edge_k_tail_family``)
    also take plain CLC persistence so 2x2 fallback clusters and 512-row
    M-paired tiles can run dynamic CLC; dedicated C-input-warp and edge-K-tail
    aux regimes keep their own aux-TMA/CLC path. A row bias and a relu
    behind the accumulator change nothing about the schedule (GB300, bf16
    8192^3, of Quack's dynamic-persistent GEMM, interleaved: the best static
    pair schedule 0.985, the CLC pairs two cold searches selected 0.987 and
    0.997; Quack's own static schedule is 2 to 3% behind its dynamic one).

    Batched GEMMs (a leading batch axis that only offsets each tile's TMA
    source) over whole 256x256 pair tiles take it too — both plain and
    aux-fused with ``c_input_warps=0`` (``epi_tma`` or rowvec) — with a staged
    work-tile mailbox (``TCGEN05_CLC_SEARCH_SCHED_STAGE_COUNT``): their
    output-bound tiles finish at uneven rates as well (GB300, of QuACK in
    one process: bf16 32 x 4096x4096x128 on the 256x256 pair 1.006 / 0.994
    burst / sustained against the static schedule's 0.993 / 0.975; 384 x
    512x512x64 0.984-0.988 against the static pick's 0.970-0.972).  Other
    batched shapes, whose pair tiles the CLC candidates
    (``repair._is_validated_clc_persistence_search_candidate``) do not run,
    keep their static search, and a grouped GEMM's passthrough is its group
    loop, scheduled by its own families. So do the pairs of a batch over a
    K that ends in a partial k-block (``constraints.k_tail``): the pair
    whose producer zero-fills that k-block was run on the static schedules
    alone, and the batched CLC pairs on whole k-blocks alone.
    """
    constraints = state.cluster_m2_search_constraints
    rank2_aux_clc = (
        not state.matmul_has_leading_passthrough
        and not state.materialized_matmul_block_ids
        and constraints is not None
        and not constraints.allow_edge_k_tail_family
    )
    batched_aux_clc = (
        state.matmul_has_leading_passthrough
        and _batched_whole_pair_tiles(state)
        and not state.materialized_matmul_block_ids
    )
    return (
        (not state.aux_kernel_detected or rank2_aux_clc or batched_aux_clc)
        and (
            not state.matmul_has_leading_passthrough or _batched_whole_pair_tiles(state)
        )
        and constraints is not None
        and not constraints.one_wave_only
        and not constraints.k_tail
    )


def _batched_whole_pair_tiles(state: CuteTcgen05Config) -> bool:
    """A batched (not grouped) GEMM whose matrices are whole 256x256 CTA-pair
    tiles."""
    extents = state.matmul_compile_time_static_extents
    if state.grouped_worklist_smem_facts is not None or extents is None:
        return False
    m, n, _k = extents
    return (
        isinstance(m, int)
        and isinstance(n, int)
        and m > 0
        and n > 0
        and m % TCGEN05_TWO_CTA_BLOCK_M == 0
        and n % TCGEN05_TWO_CTA_BLOCK_N == 0
    )


def _offers_pdl_fragment(state: CuteTcgen05Config) -> bool:
    """Whether ``optional_fragments`` carries the ``cute_pdl`` knob."""
    return (
        state.search_enabled
        and state.config_spec.supports_config_key("cute_pdl")
        and not state.fission_bundle
    )


def implicit_default_keys_to_preserve(
    state: CuteTcgen05Config, config: dict[str, object]
) -> set[str]:
    preserve_keys: set[str] = set()
    if _offers_pdl_fragment(state):
        # The dependent-launch knob is one of this kernel's optional
        # tcgen05 fields: a normalized config carries its default like the
        # other optional knobs, so a flat transfer round-trips exactly.
        preserve_keys.add("cute_pdl")
    if not repair._is_clc_aux_tma_config(state, config):
        return preserve_keys
    preserve_keys.add("l2_groupings")
    if seeds._clc_aux_tma_matmul_k_range_index(state) is not None:
        preserve_keys.update(
            {
                "range_flattens",
                "range_multi_buffers",
                "range_warp_specializes",
            }
        )
    return preserve_keys


def prepare_override_normalization(
    state: CuteTcgen05Config,
    config: dict[str, object],
    overrides: Mapping[str, object],
) -> None:
    if "block_sizes" in overrides:
        if overrides.get(TILE_N_KEY, 0) != 0:
            raise InvalidConfig(
                "fixed block_sizes overrides cannot select a different physical N tile"
            )
        config[TILE_N_KEY] = 0
        if SWAP_AB_KEY in config:
            config[SWAP_AB_KEY] = False
    drop_stale_persistence_model(state, config, overrides)


def drop_stale_persistence_model(
    state: CuteTcgen05Config,
    config: dict[str, object],
    overrides: Mapping[str, object],
) -> None:
    """Drop ``config``'s persistence model where a ``pid_type`` layered
    from ``overrides`` contradicts it, so normalization derives it from
    that ``pid_type`` (``ConfigSpec.promoted_default_values`` layers a
    compiler default over the base default the same way).

    A flat base's ``non_persistent`` beside a promoted persistent
    ``pid_type`` made strategy validation reset the promoted strategy
    fields, which dropped a residual pair's aux-TMA producer but kept the
    producer's two-stage AB ring on the SIMT loads (B200, bf16
    1000x4096x4096 + residual: 0.61 of the ATen GEMM, 0.79 on the
    producer)."""
    if "pid_type" not in overrides:
        return
    if TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY in overrides:
        return
    persistence_value = config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
    if persistence_value is None:
        return
    try:
        persistence_model = Tcgen05PersistenceModel(persistence_value)
    except ValueError:
        return
    pid_type = overrides["pid_type"]
    if pid_type not in state.allowed_pid_types:
        return
    derived = derive_persistence_model_from_pid_type(pid_type)
    compatible = persistence_model is derived or (
        persistence_model is Tcgen05PersistenceModel.CLC_PERSISTENT
        and derived is Tcgen05PersistenceModel.STATIC_PERSISTENT
    )
    if not compatible:
        config.pop(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY, None)


def persistence_model_default_from_config(
    state: CuteTcgen05Config,
    config: dict[str, object],
) -> Tcgen05PersistenceModel:
    """Derive default persistence from pid_type."""
    pid_type = config.get("pid_type", state.allowed_pid_types[0])
    if pid_type not in state.allowed_pid_types:
        pid_type = state.allowed_pid_types[0]
    return derive_persistence_model_from_pid_type(pid_type)


def flatten_missing_field_default(
    state: CuteTcgen05Config,
    key: str,
    config: dict[str, object],
) -> tuple[bool, object]:
    if (
        key == TCGEN05_CONSUMER_REGS_CONFIG_KEY
        and config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) in TCGEN05_GROUPED_MODES
    ):
        # The grouped lowering reserves a different register budget than dense.
        return True, TCGEN05_GROUPED_CONSUMER_REGS_DEFAULT
    if key in (TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY, TILE_N_KEY):
        return True, 0
    if key == SWAP_AB_KEY:
        return True, False
    if key == TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY:
        # The autotuner search surface for this key is the collapsed
        # ``EnumFragment((True,))``; autotuner-generated configs always
        # set it via ``default_flat()`` mutation. ``flatten`` only hits
        # this branch on user-supplied configs that omit the key, where
        # absence means "no FFI promotion requested" — matches the
        # validation-view default and the special case at
        # ``normalize_pre_pid_type``.
        return True, False
    if key != TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY:
        return False, None
    projected_config = {
        config_key: [*value] if isinstance(value, list) else value
        for config_key, value in config.items()
    }
    repair.fix_search_config(state, projected_config)
    return True, persistence_model_default_from_config(state, projected_config).value


def restrict_num_epi_warps_search(
    state: CuteTcgen05Config, choices: tuple[int, ...]
) -> None:
    assert choices, "tcgen05_num_epi_warps search must allow at least one value"
    state.num_epi_warps_search_choices = choices


def restrict_num_epi_warps_validation(
    state: CuteTcgen05Config, choices: tuple[int, ...]
) -> None:
    assert choices, "tcgen05_num_epi_warps validation must allow at least one value"
    state.num_epi_warps_validation_choices = choices


def narrow_autotune_to_validated_configs(
    state: CuteTcgen05Config,
    *,
    allow_persistent_pid_types: bool = False,
    enable_cluster_m2_search: bool = False,
    cluster_m2_static_k: int | None = None,
    cluster_m2_max_k_tiles: int = TCGEN05_TWO_CTA_MAX_K_TILES,
    allow_cluster_m2_edge_k_tail_family: bool = False,
    allow_cluster_m2_single_k_tile: bool = False,
    allow_cluster_m2_fp8_small_grid: bool = False,
    allow_cluster_m2_one_wave_tiles: bool = False,
    cluster_m2_one_wave_only: bool = False,
    cluster_m2_edge_pair128_only: bool = False,
    cluster_m2_whole_k: bool = False,
    cluster_m2_k_tail: bool = False,
    cluster_m2_clips: bool = False,
    ab_stages_three_dtype_bytes: int | None = None,
    ab_stages_three_device: torch.device | None = None,
    ab_stages_three_output_dtype_bytes: int | None = None,
    ab_stages_three_output_stores: int = 1,
    reason: str | None = None,
) -> None:
    # Keep the default tcgen05 surface to combinations with runtime
    # coverage. Some unvalidated combinations fail loudly at CuTe
    # construction/launch, while diagnostic pipeline modes can compile and
    # intentionally produce wrong output.
    if allow_cluster_m2_edge_k_tail_family:
        assert enable_cluster_m2_search, (
            "cluster_m=2 edge/K-tail admission requires cluster_m=2 search"
        )
    if allow_cluster_m2_fp8_small_grid:
        assert enable_cluster_m2_search, (
            "cluster_m=2 fp8 small-grid admission requires cluster_m=2 search"
        )
    cluster_m2_static_k_int: int | None = None
    if enable_cluster_m2_search:
        assert allow_persistent_pid_types or allow_cluster_m2_edge_k_tail_family, (
            "cluster_m=2 search requires persistent pid types or the "
            "validated output-edge + K-tail admission"
        )
        if cluster_m2_static_k is None:
            raise AssertionError("cluster_m=2 search requires a static K extent")
        cluster_m2_static_k_int = cluster_m2_static_k
    if allow_cluster_m2_edge_k_tail_family and (
        TCGEN05_TWO_CTA_SEED_PID_TYPE not in state.allowed_pid_types
    ):
        state.allowed_pid_types = (
            *state.allowed_pid_types,
            cast("PidTypeLiteral", TCGEN05_TWO_CTA_SEED_PID_TYPE),
        )
    if not allow_persistent_pid_types:
        state.config_spec.disallow_pid_type(
            "persistent_blocked",
            reason=_TWO_CTA_PERSISTENT_PID_VETO,
        )
        if not allow_cluster_m2_edge_k_tail_family:
            state.config_spec.disallow_pid_type(
                "persistent_interleaved",
                reason=_TWO_CTA_PERSISTENT_PID_VETO,
            )
    if enable_cluster_m2_search:
        assert cluster_m2_static_k_int is not None
        allow_cluster_m2_search(
            state,
            static_k=cluster_m2_static_k_int,
            max_k_tiles=cluster_m2_max_k_tiles,
            allow_edge_k_tail_family=allow_cluster_m2_edge_k_tail_family,
            allow_single_k_tile=allow_cluster_m2_single_k_tile,
            allow_fp8_small_grid=allow_cluster_m2_fp8_small_grid,
            allow_one_wave_tiles=allow_cluster_m2_one_wave_tiles,
            one_wave_only=cluster_m2_one_wave_only,
            edge_pair128_only=cluster_m2_edge_pair128_only,
            whole_k=cluster_m2_whole_k,
            k_tail=cluster_m2_k_tail,
            clips=cluster_m2_clips,
        )
    else:
        restrict_cluster_m_search(state, (1,))
    restrict_num_epi_warps_search(state, TCGEN05_NUM_EPI_WARPS_SEARCH_CHOICES)
    restrict_num_epi_warps_validation(state, TCGEN05_NUM_EPI_WARPS_SEARCH_CHOICES)
    if ab_stages_three_dtype_bytes is not None:
        assert ab_stages_three_device is not None, (
            "ab_stages_three_dtype_bytes requires ab_stages_three_device "
            "so the SMEM-budget gate consults the operand's device, not "
            "the host's current CUDA device"
        )
        allow_deep_direct_entry_validation(state, device=ab_stages_three_device)
        allow_ab_stages_three_search(
            state,
            dtype_bytes=ab_stages_three_dtype_bytes,
            device=ab_stages_three_device,
            output_dtype_bytes=ab_stages_three_output_dtype_bytes,
            output_stores=ab_stages_three_output_stores,
        )
    state.config_spec.record_restriction(
        "tcgen05 search narrowed to validated configs", reason
    )


def tmem_a_state_eligible(state: CuteTcgen05Config) -> bool:
    """Whether ``state``'s prologue shape/layout properties can use Blackwell TMEM-A."""
    return tmem_a_prologue_eligible(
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
    )


def _tma_shifted_prologue(state: CuteTcgen05Config) -> bool:
    """Whether ``state`` is a ``tma_shifted`` unaligned-A operand prologue."""
    return state.prologue_active and state.prologue_raw_mode == "tma_shifted"


def plain_gemm_precopy_supported(state: CuteTcgen05Config) -> bool:
    return (
        state.search_enabled
        and not state.prologue_active
        and not state.multi_root_kernel
    )


def prologue_precopy_enabled(state: CuteTcgen05Config) -> bool:
    return (
        bool(state.precopies)
        and not state.config_spec.has_explicit_pdl
        and (_tma_shifted_prologue(state) or plain_gemm_precopy_supported(state))
    )


def ragged_pair_searched(state: CuteTcgen05Config) -> bool:
    """Whether a search samples CTA pairs of a 16-bit product because its extents may
    have a partial tile (``repair._clipped_pair_supported``).

    The extents are no part of it, as ``autotune_multi`` takes only bindings with the
    same choices. The other searches with pairs have them on the tiles of their
    families, but for the one whose pairs take any extents (``clips``): it has them on
    256 rows, and the pairs of 128 rows come from here.

    Pairs launch persistent. A search of one CTA leaves that out where the extents have
    a partial tile, but a product in a loop of the tile loop, say, cannot run so."""
    extents = state.matmul_compile_time_static_extents
    constraints = state.cluster_m2_search_constraints
    return (
        state.matmul_input_dtype in (torch.float16, torch.bfloat16)
        and extents is not None
        and None not in extents
        and TCGEN05_TWO_CTA_SEED_PID_TYPE
        in (
            *state.allowed_pid_types,
            *facts._two_cta_restorable_persistent_pids(state),
        )
        and state.matmul_operands_tma_provable
        and not state.matmul_has_leading_passthrough
        and not state.prologue_active
        and not state.has_reduction_sink
        # Both CTAs of a pair run a tile's epilogue, and would add twice.
        and not state.kernel_has_atomics
        and not state.contraction_under_device_if
        and state.member_count == 1
        and (constraints is None or constraints.clips)
        and not state.full_tile_added_pairing
        and state.n_edge_cluster_schedule_facts is None
        and not paired_pipeline_search_enabled(state)
        and not state.config_spec.has_explicit_pdl
    )


def optional_fragments(
    state: CuteTcgen05Config, *, for_search: bool = False
) -> dict[str, ConfigSpecFragment]:
    if for_search and state.cluster_m_search_choices is not None:
        cluster_m_choices = state.cluster_m_search_choices
    elif for_search:
        cluster_m_choices = (1, 2)
    else:
        cluster_m_choices = (1, 2, 4)
    paired_search = paired_pipeline_search_enabled(state) or bool(
        state.materialized_matmul_block_ids
    )
    # Clustered and two-CTA tcgen05 codegen run under a persistent launch
    # (``tcgen05_cluster_m > 1`` is refused for ``pid_type="flat"``).  On
    # a flat-only surface -- ordered barrier phases, a fission plan whose
    # shapes vetoed the persistent walks -- those coordinates, and the
    # per-region pipeline knobs whose schedule requires them, would only
    # be sampled to fail, so the search surface withholds them.
    flat_only = for_search and all(
        pid_type == "flat" for pid_type in state.allowed_pid_types
    )
    # An ordered barrier chain is flat-only, but ``tcgen05_region_pid_types``
    # runs its GEMM launches persistent, so the two-CTA coordinates and
    # the per-region ring depths are live there.
    region_chain = region_pid_type_choices(state) is not None
    two_cta_regions = (not flat_only or region_chain) and not (
        for_search and state.config_spec.has_explicit_pdl
    )
    # (its samples set their own pid type)
    ragged_pair = for_search and ragged_pair_searched(state)
    dense_swap_ab_two_cta = (
        dense_swap_ab_search_enabled(state)
        and state.matmul_input_dtype in (torch.float16, torch.bfloat16)
        and state.matmul_compile_time_static_extents is not None
        and state.matmul_compile_time_static_extents[0] == TCGEN05_ONE_CTA_MIN_BLOCK_M
    )
    if ragged_pair or (
        (
            paired_search
            or state.full_tile_added_pairing
            or state.n_edge_cluster_schedule_facts is not None
            or dense_swap_ab_two_cta
        )
        and two_cta_regions
    ):
        cluster_m_choices = tuple(dict.fromkeys((*cluster_m_choices, 2)))
    # cluster_n=2 (the Quack-canonical 4-CTA cluster: A multicast across
    # its two CTA pairs, B staying inside each pair) is searchable on every
    # cluster_m=2 family — it wins big on K-dominated problems (fp16
    # 4096x4096x32768: 911 vs 824 TFLOP/s; cuBLAS's nvjet picks 2x2
    # clusters for the same shape) and, with the generalized 4-CTA CLC
    # broadcast, closes the edge-family gap too (bf16 5000^3: 907 vs 852
    # TFLOP/s, matching quack's dynamic-persistent 2x2 within 1%).
    region_cn2_searchable = (
        region_chain
        and two_cta_regions
        and all(b == 1 for b in state.materialized_matmul_batches)
        and not any(state.materialized_matmul_has_leading_passthrough)
        and all(state.materialized_output_tma_legal)
        and all(
            pf is not None
            and not pf.has_auxiliary_loads
            and not pf.rows
            and not pf.exact_aux_itemsizes
            for pf in state.materialized_pipeline_facts
        )
    )
    cluster_n_searchable = (
        state.cluster_m2_search_constraints is not None
        or state.n_edge_cluster_schedule_facts is not None
        or region_cn2_searchable
    )
    # (a grouped worklist's two column tiles per cluster:
    # ``grouped_column_lanes_supported``)
    cluster_n_choices: tuple[int, ...] = (
        (1, 2)
        if not for_search
        or cluster_n_searchable
        or state.grouped_column_lanes_supported
        else (1,)
    )
    if for_search and state.has_col_reduction_sink:
        # Column-reduction sinks run 128-row-per-CTA tiles (cluster_m=1 with
        # bm=128, or cluster_m=2 with bm=256 when M is not fixed to 128 and
        # already permitted by cluster_m_search_choices).  2-CTA schedules pair
        # each CTA with its M-peer (cta_rank ^ 1), so cluster_n=2 (2x2) is
        # valid whenever cluster_m=2 is permitted.
        if state.matmul_fixed_block_sizes[0] == TCGEN05_ONE_CTA_MAX_BLOCK_M:
            cluster_m_choices = (1,)
            cluster_n_choices = (1,)
        elif 2 not in cluster_m_choices:
            cluster_n_choices = (1,)
    if for_search and state.config_spec.has_explicit_pdl:
        # Pin unrestricted defaults and N-edge cluster facts as well as
        # heuristic-restricted choices: explicit markers own one launch.
        cluster_m_choices = cluster_n_choices = (1,)
    if for_search:
        # Pinned (``TCGEN05_NUM_EPI_WARPS_SEARCH_CHOICES``) unless the
        # ``restrict_num_epi_warps_search`` seam lifts the gate.
        search_choices = state.num_epi_warps_search_choices
        num_epi_warps_fragment: ConfigSpecFragment = EnumFragment(
            TCGEN05_NUM_EPI_WARPS_SEARCH_CHOICES
            if search_choices is None
            else search_choices
        )
    elif state.num_epi_warps_validation_choices is not None:
        num_epi_warps_fragment = EnumFragment(state.num_epi_warps_validation_choices)
    else:
        num_epi_warps_fragment = IntegerFragment(1, 4, 4)
    if not for_search:
        # Validation admits what the direct-entry codegen supports: bk=64
        # accepts the deep (ab=6, c=2) and (ab=6, c=4) tuples (see
        # ``TCGEN05_DIRECT_ENTRY_STAGE_TUPLES_BY_BK``), so the validation
        # surface lifts the AB cap to 6 for structurally identified 16-bit
        # direct-entry matmuls. The actual (bk, ab, c) tuple is gated by
        # ``_validate_direct_entry_ab_stage_envelope``. The generalized seed
        # runs the deep (6, 2) tuple where K takes 64-deep tiles and FFI
        # search samples project onto it.
        ab_stages_max = 6 if state.deep_direct_entry_validation_enabled else 3
        # Operands whose AB SMEM fits the per-CTA budget run the dtype's
        # deep AB pipeline (12 stages for fp8 and 16-bit operands): small
        # tiles such as the 256x64x64 two-CTA GEMM fit 9 stages, which is
        # what hides the TMA latency of a 16-step K loop on one-wave
        # shapes (fp16 1024^3: cuBLAS's 64x10 ring).
        # ``_validate_direct_entry_ab_stage_envelope`` clamps the depth
        # to the actual per-CTA SMEM budget for the chosen block sizes.
        constraints = state.ab_stages_three_search_constraints
        if constraints is not None:
            ab_stages_max = max(
                ab_stages_max,
                smem._get_dtype_ab_stages_hard_cap(constraints.dtype_bytes),
            )
    elif state.ab_stages_three_search_constraints is not None:
        # Cycle 97: make ab=3 BUDGET-AWARE-SEARCHABLE. Where the device/dtype
        # admits ab=3 at all (the SMEM-budget constraints were recorded by
        # ``allow_ab_stages_three_search`` at bind time — B200-class optin cap,
        # bf16/fp16), lift the ``for_search`` cap to 3 so the autotuner can
        # SAMPLE ab=3 directly instead of reaching it only through the per-shape
        # FFI / gelu seeds. ``_fix_ab_stages_search_config`` then demotes any
        # sampled ab=3 that does not fit (the residual/source-C ring overflows;
        # cluster_m=1 256x256 overflows bare-AB) before codegen, so admission is
        # free but an overflowing kernel is never generated.
        # Search up to the dtype's hardware-validated stage cap (6 for
        # 16-bit, 12 for fp8): smaller K tiles (bk=64) fit deep AB
        # pipelines that win on edge shapes (bf16 5000^3: ab=5/bk=64 at
        # 948 TFLOP/s vs the ab=2/bk=128 seed's 815), and the
        # budget-aware ``_validate_direct_entry_ab_stage_envelope``
        # fix-invalid pass clamps any sampled depth to the per-CTA SMEM
        # fit for the chosen block sizes, so over-deep samples degrade to
        # the old behavior instead of overflowing.
        constraints = state.ab_stages_three_search_constraints
        assert constraints is not None
        ab_stages_max = smem._get_dtype_ab_stages_hard_cap(constraints.dtype_bytes)
    else:
        ab_stages_max = 2
    # Physical N widths the search samples (the seeded ones and the
    # search's own; computed once).
    aligned_widths = facts._dense_aligned_n_widths(state)
    swapped_aligned_widths = facts._swapped_dense_aligned_n_widths(state)
    all_aligned_widths = tuple(
        dict.fromkeys((*aligned_widths, *swapped_aligned_widths))
    )
    if state.pipeline_smem_facts is not None and (
        not for_search or paired_search or ragged_pair
    ):
        ab_stages_max = max(
            ab_stages_max, paired_pipeline_max_ab_stages(state.pipeline_smem_facts)
        )
    if all_aligned_widths:
        ab_stages_max = max(
            ab_stages_max,
            TCGEN05_SMEM_AWARE_MAX_AB_STAGES
            if state.pipeline_smem_facts is None
            else paired_pipeline_max_ab_stages(state.pipeline_smem_facts),
        )
    if state.one_cta_pipeline_facts is not None and (
        not for_search or facts._preferred_persistent_pid_type(state) is not None
    ):
        ab_stages_max = max(ab_stages_max, TCGEN05_SMEM_AWARE_MAX_AB_STAGES)
    if region_chain:
        # The flat GEMM launches of an ordered chain search the depth the
        # standalone surface searches; each launch's tile is clamped to
        # the ring that surface admits for it, tightened by the one-CTA
        # model (``_validate_direct_entry_ab_stage_envelope``).
        ab_stages_max = max(ab_stages_max, smem._flat_region_ab_stage_cap(state))
    l2_swizzle_choices = (
        TCGEN05_L2_SWIZZLE_SEARCH_SIZES
        if for_search
        else TCGEN05_LEGAL_L2_SWIZZLE_SIZES
    )
    fragments: dict[str, ConfigSpecFragment] = {
        TCGEN05_CTA_GROUP_CONFIG_KEY: EnumFragment(
            TCGEN05_CTA_GROUP_CHOICES
            if not for_search
            or ragged_pair
            or (paired_search and two_cta_regions)
            # The 128-row pairs of the edge and one-wave families run the
            # 2-CTA MMA only when asked for explicitly (``auto`` keeps bf16
            # bm=128 + cluster_m=2 on the CtaGroup.ONE bridge, which the
            # edge epilogues refuse); let the search ask
            # (``plain_pair128_admitted``).
            or (two_cta_regions and repair.plain_pair128_admitted(state))
            or (two_cta_regions and state.dual_b_count > 1)
            else ("auto",)
        ),
        "tcgen05_cluster_m": EnumFragment(cluster_m_choices),
        "tcgen05_cluster_n": EnumFragment(cluster_n_choices),
        "tcgen05_ab_stages": IntegerFragment(1, ab_stages_max, 2),
        "tcgen05_acc_stages": IntegerFragment(1, 2, 2),
        # One stage per epilogue warp group is enough with two or more groups,
        # and single-output normal-TMA kernels without store warps also admit
        # ``c_stages=1`` with one group (``_normalize_epilogue_groups``); see
        # ``TCGEN05_C_STAGES_SEARCH_CHOICES``.
        "tcgen05_c_stages": EnumFragment(
            TCGEN05_C_STAGES_CHOICES, search_choices=TCGEN05_C_STAGES_SEARCH_CHOICES
        ),
        "tcgen05_num_epi_warps": num_epi_warps_fragment,
        TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY: EnumFragment(l2_swizzle_choices),
    }
    if state.tile_factor is not None:
        fragments[TCGEN05_TILE_FACTOR_CONFIG_KEY] = EnumFragment(
            state.tile_factor.allowed_factors
        )
    split_k_choices = split_k_search_choices(state)
    if not for_search or split_k_choices:
        # Run each output tile's K loop on this many CTAs (the flat
        # one-CTA grid) or scheduler units (a persistent pid type) and
        # reduce the partials (``_normalize_split_k`` keeps the knob at 1
        # off those families). Searched only where the output tiles
        # cannot fill the machine; otherwise the knob stays off the
        # surface (explicit configs may still set it).
        fragments[TCGEN05_SPLIT_K_CONFIG_KEY] = EnumFragment(
            TCGEN05_SPLIT_K_SEARCH_CHOICES
        )
        # A one-CTA tile's split on the CTAs of a ``(1, S, 1)`` cluster,
        # reduced through DSMEM, instead of the flat grid's
        # (``tcgen05_cluster_split_k_one_cta``).
        fragments[TCGEN05_SPLIT_K_CLUSTER_CONFIG_KEY] = BooleanFragment()
    if not for_search or prologue_precopy_enabled(state):
        fragments[TCGEN05_PROLOGUE_PRECOPY_CONFIG_KEY] = BooleanFragment()
    if not for_search or state.prologue_active:
        xw_search_choices = (
            (4,)
            if for_search and state.prologue_raw_mode in ("row_gather", "tma_shifted")
            else None
        )
        fragments[TCGEN05_PROLOGUE_XFORM_WARPS_CONFIG_KEY] = EnumFragment(
            TCGEN05_PROLOGUE_XFORM_WARPS_CHOICES,
            search_choices=xw_search_choices,
        )
        tmem_a_surface = not for_search or (
            tmem_a_state_eligible(state)
            and (state.prologue_tma_store_available or state.swap_ab)
        )
        if tmem_a_surface:
            fragments[TCGEN05_A_SOURCE_CONFIG_KEY] = EnumFragment(
                TCGEN05_A_SOURCE_CHOICES
            )
    if not for_search or side_k_stats_cache_search_enabled(state):
        fragments[TCGEN05_A_SIDE_K_STATS_CACHE_CONFIG_KEY] = BooleanFragment()
    if not for_search or state.member_major_offered:
        # A members loop that stacks its members into one MMA may run
        # member-major tiles instead (``CuteTcgen05Config.member_major_tiles``).
        fragments[TCGEN05_MEMBER_MAJOR_CONFIG_KEY] = BooleanFragment()
    if not for_search or split_k_exchange_search_enabled(state):
        # The K-split cluster's partials in fp32 or rounded to the 16-bit
        # output (``_normalize_split_k_exchange`` keeps "output" on a
        # cluster split under ``split_k_reduction="output"`` only).
        fragments[TCGEN05_SPLIT_K_EXCHANGE_CONFIG_KEY] = EnumFragment(
            TCGEN05_SPLIT_K_EXCHANGE_CHOICES
        )
    if not for_search or state.grouped_ab_k_fusion_supported:
        fragments[TCGEN05_GROUPED_AB_TILE_K_CONFIG_KEY] = EnumFragment((None, 128))
    if (
        not for_search
        or state.grouped_a_gather_required
        or state.grouped_a_prologue_required
    ):
        fragments[TCGEN05_GROUPED_A_PRODUCER_CONFIG_KEY] = EnumFragment(
            TCGEN05_GROUPED_A_PRODUCER_MODES
        )
        fragments[TCGEN05_GROUPED_A_WARPS_CONFIG_KEY] = EnumFragment(
            TCGEN05_GROUPED_A_WARP_CHOICES
        )
    if not for_search or (
        state.grouped_d_shift_supported and not state.grouped_operand_row_view
    ):
        fragments[TCGEN05_GROUPED_D_SHIFT_CONFIG_KEY] = BooleanFragment()
    if not for_search or state.grouped_retire_idle_supported:
        worker_choices: tuple[object, ...] = (False, True, "retire_idle")
        if for_search and not state.grouped_balanced_workers_supported:
            worker_choices = (False, "retire_idle")
        fragments[TCGEN05_GROUPED_BALANCED_WORKERS_CONFIG_KEY] = EnumFragment(
            worker_choices
        )
    elif state.grouped_balanced_workers_supported:
        fragments[TCGEN05_GROUPED_BALANCED_WORKERS_CONFIG_KEY] = BooleanFragment()
    if not for_search or state.grouped_prefix_adaptive_n_search_enabled:
        fragments[TCGEN05_GROUPED_PREFIX_ADAPTIVE_N_CONFIG_KEY] = (
            EnumFragment((False, True), search_choices=(False,))
            if for_search and state.config_spec.has_explicit_pdl
            else BooleanFragment()
        )
    if not for_search or state.grouped_device_mn_swizzle_supported:
        fragments[GROUPED_PANEL_ALTERNATE_KEY] = EnumFragment(
            (None, *TCGEN05_LEGAL_L2_SWIZZLE_SIZES),
            search_choices=(None, 1, 2, 4, 8),
        )
        fragments[GROUPED_PANEL_RATIO_KEY] = EnumFragment(
            GROUPED_PANEL_RATIO_CHOICES,
            search_choices=(None, 1, 2, 4),
        )
    if not for_search or (
        state.grouped_row_placement and state.grouped_named_mn_panel_supported
    ):
        # The row tiles of a panel from the two halves of a group in turn
        # (``GROUPED_MIXED_ROWS_KEY``). Searched where the rows have
        # destinations: a placement stores a group's rows in runs of one
        # destination, which is what the order is for.
        fragments[GROUPED_MIXED_ROWS_KEY] = BooleanFragment()
    if state.matmul_has_leading_passthrough:
        # The persistent walk over a batched grid (see
        # ``TCGEN05_BATCH_RASTER_CONFIG_KEY``); plain grids raster through
        # ``loop_orders`` and do not carry the knob.
        fragments[TCGEN05_BATCH_RASTER_CONFIG_KEY] = EnumFragment(
            TCGEN05_BATCH_RASTER_CHOICES
        )
    if not state.matmul_has_leading_passthrough and (
        not for_search
        or (
            2 in cluster_n_choices
            # (a grouped worklist carries ``tcgen05_cluster_n`` for its pair
            # fallback's sake alone: ``grouped_column_lanes_supported``)
            and cluster_n_searchable
            and not state.materialized_matmul_block_ids
        )
    ):
        # How a plain static-persistent ``cluster_n=2`` grid caps its
        # launch (see ``TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY``); batched
        # grids always use the resident-cluster cap and ``cluster_n=1``
        # grids are unaffected, so neither carries the knob.
        fragments[TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY] = EnumFragment(
            TCGEN05_PERSISTENT_GRID_CAP_CHOICES
        )
    if not for_search or persistent_grid_rounds_search_enabled(state):
        # How many of its cap's clusters a static-persistent launch of
        # several rounds takes (see
        # ``TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY``).
        fragments[TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY] = EnumFragment(
            TCGEN05_PERSISTENT_GRID_ROUNDS_CHOICES
        )
    # The L2 cache policy of each operand's TMA loads (see
    # ``TCGEN05_L2_POLICY_A_CONFIG_KEY``). The search draws no
    # ``evict_last``: its lines survive the timers' L2 flush.
    for key in (
        operand_l2_policy_search_keys(state)
        if for_search
        else TCGEN05_L2_POLICY_CONFIG_KEYS
    ):
        fragments[key] = EnumFragment(
            TCGEN05_L2_POLICIES,
            search_choices=TCGEN05_L2_POLICY_SEARCH_CHOICES,
        )
    if not for_search or ab_ring_shift_search_enabled(state):
        # Stages moved between the operands' rings (see
        # ``TCGEN05_AB_RING_SHIFT_CONFIG_KEY``).
        fragments[TCGEN05_AB_RING_SHIFT_CONFIG_KEY] = EnumFragment(
            TCGEN05_AB_RING_SHIFTS,
            search_choices=TCGEN05_AB_RING_SHIFT_SEARCH_CHOICES,
        )
    if not for_search or (2 in cluster_n_choices and fallback_cluster_searched(state)):
        # The 4-CTA pair cluster launched with its pair as the fallback,
        # filling the SMs its clusters leave over (see
        # ``TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY``).
        fragments[TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY] = BooleanFragment()
    if not for_search or state.grouped_full_coverage_eligible:
        fragments[TCGEN05_GROUPED_FULL_COVERAGE_CONFIG_KEY] = EnumFragment(
            TCGEN05_GROUPED_FULL_COVERAGE_MODES
        )
    if (
        not for_search
        or state.grouped_row_union_eligible
        or state.grouped_row_union_cluster4_eligible
        or state.grouped_row_union_paired_clc_eligible
    ):
        fragments[GROUPED_ROW_UNION_KEY] = BooleanFragment()
    if (
        not for_search
        or state.grouped_row_union_cluster4_eligible
        or state.grouped_row_union_paired_clc_eligible
    ):
        choices = [LEGACY_SCHEDULE]
        if not for_search or state.grouped_row_union_cluster4_eligible:
            choices.append(TRANSPOSED_SCHEDULE)
        if not for_search or state.grouped_row_union_paired_clc_eligible:
            choices.append(PAIRED_CLC_SCHEDULE)
        fragments[GROUPED_ROW_UNION_SCHEDULE_KEY] = EnumFragment(tuple(choices))
        # The physical ring depth of the selected profile (``None`` = its
        # deepest fitting ring); values a profile cannot take are repaired
        # to ``None`` by normalization.
        fragments[GROUPED_ROW_UNION_AB_STAGES_KEY] = EnumFragment(
            GROUPED_ROW_UNION_AB_STAGES_CHOICES
        )
    if not for_search or state.grouped_row_union_cluster4_eligible:
        # Subtiles per TMA-store epilogue round (``tcgen05_epilogue_rounds``);
        # searched where the transposed row-union profile is reachable, an
        # explicit value is validated on every tcgen05 TMA-store epilogue
        # (``epi_round_subtiles_refusal``).
        fragments[TCGEN05_EPI_ROUND_SUBTILES_CONFIG_KEY] = EnumFragment(
            TCGEN05_EPI_ROUND_SUBTILES_CHOICES
        )
    elif seed_rounds := _compiler_seed_values(
        state.config_spec.compiler_seed_configs,
        TCGEN05_EPI_ROUND_SUBTILES_CONFIG_KEY,
        int,
        lambda value: value in TCGEN05_EPI_ROUND_SUBTILES_CHOICES,
    ):
        # A compiler seed may carry rounds of several subtiles (the plain
        # pair's twins over straddled output rows,
        # ``seeds.straddled_row_store_seed_configs``): the knob encodes the
        # seeds' values, search-only where they widen it, so the seeds
        # survive the flat round trip.
        fragments[TCGEN05_EPI_ROUND_SUBTILES_CONFIG_KEY] = (
            _enum_fragment_with_seed_values(
                (1,), seed_rounds, search_choices=(1,), search_only_if_widened=True
            )
        )
    if not for_search or state.grouped_row_union_paired_clc_eligible:
        fragments[STARTUP_PREFILL_KEY] = BooleanFragment()
    if (
        not for_search
        or state.grouped_row_union_paired_clc_eligible
        or _clc_persistence_search_enabled(state)
    ):
        # How the scheduler warp paces its CLC queries (see
        # ``TCGEN05_CLC_QUERY_PACING_CONFIG_KEY``); normalization drops the
        # knob from configs without a CLC scheduler.
        fragments[TCGEN05_CLC_QUERY_PACING_CONFIG_KEY] = EnumFragment(
            TCGEN05_CLC_QUERY_PACINGS
        )
    if not for_search or (
        state.grouped_row_union_eligible
        and state.grouped_row_union_multi_resident_supported
    ):
        fragments[GROUPED_RESIDENT_CTAS_KEY] = EnumFragment((1, 2))
    if not for_search or state.epilogue_fanout_search_enabled:
        fragments[FANOUT_CONFIG_KEY] = EnumFragment(FANOUT_MODES)
        fragments[TCGEN05_C_ACQUIRE_PLACEMENT_CONFIG_KEY] = EnumFragment(
            TCGEN05_C_ACQUIRE_PLACEMENTS
        )
    # The register-direct output store (``tcgen05_c_store_mode="direct"``)
    # is an exact alternative to the SMEM-staged TMA store: no C ring, no
    # epilogue named barriers, no async-proxy fence, no bulk-store drain.
    # It wins when a CTA's whole epilogue is exposed (one or two tiles per
    # CTA) and loses to the TMA store's coalescing once the store drain
    # overlaps the next tile, so it is searched rather than decided.  The
    # field is on the search surface of every tcgen05 kernel: the family
    # flags below are set by later heuristics (the fan-out and grouped
    # registrations), and a field that came and went with them left the
    # coverage carriers normalized before the flip carrying a key the flat
    # schema no longer had.  Where the knob is inert -- the fan-out
    # epilogue owns the C ring, the grouped / row-union families keep
    # their own store protocols -- only the TMA store is sampled, and
    # ``normalize_pre_pid_type`` repairs a ``direct`` that a config pairs
    # with one of those protocols.  Explicit configs may always name the
    # mode on the plain protocol.
    direct_store_inert = (
        state.epilogue_fanout_search_enabled
        # a members loop's stores share one TMA-store C ring
        or state.member_count > 1
        or state.grouped_full_coverage_eligible
        or state.grouped_row_union_eligible
        or state.grouped_row_union_cluster4_eligible
        or state.grouped_row_union_paired_clc_eligible
        or state.dual_b_count > 1
        or state.row_reduction_aux_rides_required
        # only the TMA store addresses a view/permute
        or state.matmul_radix_store is not None
    )
    fragments[TCGEN05_C_STORE_MODE_CONFIG_KEY] = EnumFragment(
        (TCGEN05_C_STORE_MODE_NORMAL, TCGEN05_C_STORE_MODE_DIRECT)
        if for_search
        else TCGEN05_C_STORE_MODES,
        search_choices=(TCGEN05_C_STORE_MODE_NORMAL,)
        if for_search and direct_store_inert
        else None,
    )
    # Validation admits every aligned width. On SM107 the wave model may
    # seed different widths or no swap at all as M changes. Keep both
    # coordinates in the same autotune_multi layout across shapes, even
    # where the dense proof declines. Only seeds propose the aligned pair;
    # _normalize_dense_aligned_n checks it against each binding's facts.
    if not for_search:
        fragments[TILE_N_KEY] = EnumFragment((0, *ALL_ALIGNED_N_CHOICES))
        fragments[SWAP_AB_KEY] = EnumFragment((False, True))
    elif state.config_spec.target_device_capability == (10, 7):
        fragments[TILE_N_KEY] = EnumFragment(
            (0, *ALL_ALIGNED_N_CHOICES), search_choices=(0,)
        )
        fragments[SWAP_AB_KEY] = EnumFragment(
            (False, True),
            search_choices=None if dense_swap_ab_search_enabled(state) else (False,),
        )
    else:
        if all_aligned_widths or (
            all_aligned_widths := facts.region_all_aligned_n_widths(state)
        ):
            # A merged launch of independent roots reads its ring depth from
            # ``tcgen05_region_ab_stages``, which its widths leave alone.
            fragments[TILE_N_KEY] = EnumFragment((0, *all_aligned_widths))
        if swapped_aligned_widths or dense_swap_ab_search_enabled(state):
            fragments[SWAP_AB_KEY] = EnumFragment((False, True))
    # The register-MMA GEMM family and its warp count are searched only
    # where the plan admitted the family (``warp_mma_admitted``); every
    # tcgen05-enabled kernel validates the keys so an explicit request on
    # a non-admitted problem is refused with the reason.
    if _offers_pdl_fragment(state):
        # Programmatic dependent launch of the tcgen05 kernel
        # (``cute_mma``'s ``tcgen05_pdl_launch``) and of the
        # register-MMA family: the next kernel in the stream launches
        # and runs its prologue while this one drains.
        # ``griddepcontrol`` needs sm_90; the CLC and
        # materialized-operand kernels place their own waits and leave
        # the knob inert, and a fission bundle's stages carry their own
        # dependent-launch protocol (the knob is dropped from the stage
        # that releases its dependents at entry), so it is not offered
        # there.  Normalization fills the default like every other
        # optional knob, so a flat transfer carries the field.  Only the
        # tcgen05 search surface owns the knob here: every other CuTe
        # kernel keeps the generic ``cute_pdl`` boolean of its own
        # branch (``ConfigSpec._flat_fields``), untouched.
        #
        # On sm_90+ the knob defaults to True and the search does not
        # flip it.  A tcgen05 kernel releases its dependents only after
        # its MMA warp's last MMA, when every CTA of the grid is resident,
        # and waits late (the TMA-load warp ahead of its first load, the
        # epilogue warps ahead of their first global read), so the knob
        # costs nothing in isolation and gains the dependent's prologue
        # and operand prefetch (measured 0.8-0.9 us per tcgen05 edge of
        # the squeeze_and_excitation_net backward chain, 47.07 -> 45.02 us
        # on its one-call graph).  The autotuner cannot rank it: its
        # per-call-flushed regime times ``[L2 flush memset; kernel]``
        # graphs, where a memset predecessor gives the kernel a full
        # dependency whatever its launch attribute says, so the two values
        # read alike and the final pick was a coin flip (campaign winners
        # carried True 5x, False 7x).  A knob the search cannot see and
        # whose chain effect is one-signed is a default, not a sample.
        # Both values stay valid: a pinned ``cute_pdl=False`` (older
        # records) still generates the knob-off code.
        pdl_searched = _pdl_searched(state)
        fragments["cute_pdl"] = EnumFragment(
            (True, False) if pdl_searched else (False, True),
            search_choices=(True,) if pdl_searched else (False,),
        )
    if not for_search or state.warp_mma_admitted or state.simt_gemv_admitted:
        # Validation accepts all spellings (normalization refuses any family
        # that is not admitted); search draws only from the admitted families.
        if not for_search:
            families = MATMUL_FAMILIES
        else:
            admitted_fams: list[str] = []
            if state.tcgen05_family_admitted:
                admitted_fams.append(MATMUL_FAMILY_TCGEN05)
            if state.warp_mma_admitted:
                admitted_fams.append(MATMUL_FAMILY_WARP_MMA)
            if state.simt_gemv_admitted:
                admitted_fams.append(MATMUL_FAMILY_SIMT_GEMV)
            families = tuple(admitted_fams)
        fragments[WARP_MMA_FAMILY_KEY] = EnumFragment(families)
        if not for_search or state.warp_mma_admitted:
            fragments[WARP_MMA_WARPS_KEY] = EnumFragment(WARP_MMA_WARP_CHOICES)
            # (a cast operand is staged over the whole K: where the family
            # runs it the ring is no coordinate of the search)
            fragments[WARP_MMA_STAGES_KEY] = EnumFragment(
                WARP_MMA_STAGE_CHOICES
                if not for_search or not facts._warp_mma_whole_k(state)
                else (WARP_MMA_DEFAULT_STAGES,)
            )
            if not for_search or state.aux_kernel_detected:
                # How the family loads epilogue aux operands: a coordinate
                # of the search only where the kernel has one.
                fragments[WARP_MMA_AUX_LOAD_KEY] = EnumFragment(WARP_MMA_AUX_LOADS)
            if not for_search or not facts._warp_mma_whole_m_at_bind(state):
                # The warps that share each atom's K steps: a coordinate of
                # the search where the body runs them (a cast operand and
                # the grouped row union keep one warp an atom). Decided by
                # what the binding knew when it was made: a cache that
                # takes it afterwards leaves the field where the searches
                # that exist laid it out (``facts._warp_mma_whole_m``).
                fragments[WARP_MMA_K_SPLIT_KEY] = EnumFragment(WARP_MMA_K_SPLIT_CHOICES)
    region_launches = bool(state.materialized_matmul_block_ids) and two_cta_regions
    if region_launches:
        fragments["tcgen05_region_ab_stages"] = ListOf(
            IntegerFragment(0, 16, 0), len(state.materialized_matmul_block_ids)
        )
        fragments["tcgen05_region_c_stages"] = ListOf(
            EnumFragment((0, 2, 4)), len(state.materialized_matmul_block_ids)
        )
        if region_split_k_choices(state):
            fragments[TCGEN05_REGION_SPLIT_K_CONFIG_KEY] = ListOf(
                EnumFragment(region_split_k_choices(state)),
                len(state.materialized_matmul_block_ids),
            )
    if region_chain:
        fragments[TCGEN05_REGION_PID_TYPES_CONFIG_KEY] = ListOf(
            EnumFragment(cast("tuple[str, ...]", region_pid_type_choices(state))),
            len(state.materialized_matmul_block_ids),
        )
        if (
            state.region_merge_search_enabled
            and len(state.materialized_matmul_block_ids) > 1
        ):
            fragments[TCGEN05_MERGE_ROOTS_CONFIG_KEY] = BooleanFragment()
    # The materialized-operand PDL edge belongs to fission plans; an
    # ordered chain's launches already order through ``cute_pdl``.
    if (
        region_launches and not state.region_pid_type_search_enabled
    ) or state.materialized_operand_pdl_roots is not None:
        fragments["tcgen05_materialized_pdl"] = BooleanFragment()
    # Every aux kernel's surface carries the placement key, so a supplied
    # ``post_acc_wait`` survives the flat round trip of a coverage
    # transfer (the carriers of other coverage groups are normalized
    # configs and always hold it). ``pre_acc_wait`` is sampled only where
    # some config can render it: every store chain loads an auxiliary
    # operand, or the shared fanout epilogue (searched) merges an
    # aux-free chain with one that does. An aux kernel whose first output
    # is aux-free and has no fanout surface would only sample the
    # placement into a repair, so its coordinate collapses to the
    # default rather than leaving the surface.
    if state.aux_kernel_detected or not for_search:
        pre_acc_wait_sampled = (
            state.aux_loads_on_every_store
            or (
                state.epilogue_fanout_search_enabled
                and repair.pre_acc_wait_admissible_via_fanout(state)
            )
            or not for_search
        )
        fragments[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = EnumFragment(
            TCGEN05_AUX_LOAD_PLACEMENTS
            if pre_acc_wait_sampled
            else (TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT,)
        )
    # The whole-fragment register hoist of an exact-shape auxiliary tile
    # exists only on kernels with such an operand (validation and search
    # surface alike: other kernels' configs keep their keys); its
    # per-config legality (placement, store protocol, register budget) is
    # the strict normalizer's (``aux_fragment_hoist_admissible``).
    if state.exact_shape_aux_kernel_detected:
        fragments[TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY] = BooleanFragment()
        # The register prefetch ring of the same fragment, by subtile
        # distance (``aux_prefetch_refusal``: budget per depth).
        fragments[TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY] = IntegerFragment(
            0, TCGEN05_AUX_PREFETCH_MAX_SUBTILES, 0
        )
    if not for_search or epilogue_group_search_enabled(state):
        # The epilogue subtile width and the epilogue warp groups of the
        # role-local TMA-store epilogue: searched on kernels whose
        # epilogue is heavy (two outputs, an exact-shape auxiliary read or
        # a transcendental step), validated everywhere. Plain enum fields:
        # the coverage group ``cute.epi_warp_groups`` owns the groups
        # coordinate.
        fragments[TCGEN05_EPI_SUBTILE_N_CONFIG_KEY] = EnumFragment(
            TCGEN05_EPI_SUBTILE_N_CHOICES
        )
        fragments[TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY] = EnumFragment(
            TCGEN05_EPI_WARP_GROUP_CHOICES
        )
    elif seed_subtiles := _compiler_seed_values(
        state.config_spec.compiler_seed_configs,
        TCGEN05_EPI_SUBTILE_N_CONFIG_KEY,
        int,
        lambda value: value in TCGEN05_EPI_SUBTILE_N_CHOICES,
    ):
        # Likewise a seed's configured subtile (the same twins) survives the
        # flat round trip.
        fragments[TCGEN05_EPI_SUBTILE_N_CONFIG_KEY] = _enum_fragment_with_seed_values(
            (None,), seed_subtiles, search_choices=(None,), search_only_if_widened=True
        )
    if not for_search or epilogue_subtile_loop_search_enabled(state):
        # The per-subtile loop of the same epilogue as one runtime body or
        # one copy per subtile (``TCGEN05_EPI_SUBTILE_LOOP_CONFIG_KEY``):
        # the named forms are searched where the body is math-bound (a
        # transcendental step), every form is validated everywhere, and a
        # config without the key leaves the form to the store lowering
        # (``auto``).
        fragments[TCGEN05_EPI_SUBTILE_LOOP_CONFIG_KEY] = EnumFragment(
            TCGEN05_EPI_SUBTILE_LOOPS,
            search_choices=TCGEN05_EPI_SUBTILE_LOOP_SEARCH_CHOICES,
        )
    if not for_search:
        # The form of a worklist program's subtile loop: validated here
        # (``worklist_program_subtiles_refusal``), searched where the
        # compiler seeded the forms (``flat_fields``).
        fragments[TCGEN05_WORKLIST_PROGRAM_SUBTILES_CONFIG_KEY] = EnumFragment(
            TCGEN05_WORKLIST_PROGRAM_SUBTILES_CHOICES
        )
        fragments["tcgen05_grouped_worklist_orientation"] = EnumFragment(("nm", "mn"))
        fragments[TCGEN05_GROUPED_WORKLIST_MMA_N_CONFIG_KEY] = EnumFragment(
            (None, *TCGEN05_GROUPED_MN_WORKLIST_MMA_N_CHOICES)
        )
        fragments[TCGEN05_GROUPED_MODE_CONFIG_KEY] = EnumFragment(TCGEN05_GROUPED_MODES)
        fragments[TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY] = BooleanFragment()
        fragments[TCGEN05_GROUPED_WORKLIST_MMA_M_CONFIG_KEY] = EnumFragment(
            TCGEN05_GROUPED_WORKLIST_MMA_M_CHOICES
        )
        fragments[TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY] = EnumFragment(
            (
                TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT,
                *(
                    choice
                    for choice in TCGEN05_GROUPED_WORKLIST_DEVICE_SOURCE_M_TILE_CHOICES
                    if choice != TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT
                ),
            )
        )
    direct_entry_seed_eligible = seeds.full_tile_direct_entry_seed_eligible(state)
    if direct_entry_seed_eligible or (
        not for_search and facts._direct_entry_k_block_index(state) is not None
    ):
        # Validation exposes the two direct-entry controls for explicit
        # configs. Layout overrides already have a generic validation path
        # below; only the seed/search surface narrows them to its fixed tile.
        # The FFI arm projects to one validated seed. Keep it as the
        # default and as an explicit/seed value, while random exploration
        # samples the ordinary arm. Sampling the seed's redundant role
        # and layout payload independently would request FFI promotion
        # again and erase the sampled geometry and pipeline choices.
        tvm_ffi_launch_fragment: ConfigSpecFragment = (
            EnumFragment((True, False), search_choices=(False,))
            if for_search
            else BooleanFragment()
        )
        flat_role_fragment: ConfigSpecFragment = (
            EnumFragment((False, True), search_choices=(False,))
            if for_search
            else BooleanFragment()
        )
        fragments.update(
            {
                TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY: flat_role_fragment,
                TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY: tvm_ffi_launch_fragment,
            }
        )
        if direct_entry_seed_eligible:
            fragments.update(
                {
                    TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_M_KEY: EnumFragment(
                        (None, 128), search_choices=(None,) if for_search else None
                    ),
                    TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_N_KEY: EnumFragment(
                        (None, 32), search_choices=(None,) if for_search else None
                    ),
                    TCGEN05_LAYOUT_OVERRIDES_D_STORE_BOX_N_KEY: EnumFragment(
                        (None, 32), search_choices=(None,) if for_search else None
                    ),
                }
            )
    elif for_search and (
        _grouped_epi32_seed_eligible(state) or _tma_shifted_prologue(state)
    ):
        fragments.update(
            {
                TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_M_KEY: EnumFragment(
                    (None, 128), search_choices=(None,)
                ),
                TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_N_KEY: EnumFragment(
                    (None, 32), search_choices=(None,)
                ),
                TCGEN05_LAYOUT_OVERRIDES_D_STORE_BOX_N_KEY: EnumFragment(
                    (None, 32), search_choices=(None,)
                ),
            }
        )
    return fragments


def is_grouped_epi32_tile(config: Mapping[str, object]) -> bool:
    """Whether ``config`` selects the compact ``(128, 32)`` explicit epilogue
    tile on an M,N 2-CTA ``source_m_tile=256`` grouped worklist (with
    ``mma_n`` in ``(256, 512)`` and matching ``d_store_box_n=32``)."""
    return (
        config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) == TCGEN05_GROUPED_MODE_WORKLIST_NM
        and config.get(TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY)
        == Tcgen05LayoutStrategy.EXPLICIT_EPI_TILE.value
        and config.get("tcgen05_grouped_worklist_orientation", "nm") == "mn"
        and config.get("tcgen05_cluster_m", 1) == 2
        and config.get(TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY) == 256
        and config.get(TCGEN05_GROUPED_WORKLIST_MMA_N_CONFIG_KEY) in (256, 512)
        and config.get(TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_M_KEY) == 128
        and config.get(TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_N_KEY) == 32
        and config.get(TCGEN05_LAYOUT_OVERRIDES_D_STORE_BOX_N_KEY) == 32
    )


def _grouped_epi32_seed_eligible(state: CuteTcgen05Config) -> bool:
    return any(
        is_grouped_epi32_tile(seed.config)
        for seed in state.config_spec.compiler_seed_configs
    )


def _target1_tvm_ffi_promotion_requested(config: dict[str, object]) -> bool:
    return (
        config.get(TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY) is True
        or config.get(TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY) is True
        or config.get(TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY)
        == Tcgen05LayoutStrategy.EXPLICIT_EPI_TILE.value
        or config.get(TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_M_KEY) is not None
        or config.get(TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_N_KEY) is not None
        or config.get(TCGEN05_LAYOUT_OVERRIDES_D_STORE_BOX_N_KEY) is not None
    )


def _clear_target1_tvm_ffi_promotion_surface(config: dict[str, object]) -> None:
    # The pipeline's options, not every key of their prefix: a kernel's own
    # tunable may be named ``tcgen05_...``.
    for key in list(config):
        if key in CUTE_TCGEN05_OPTION_KEYS or key == "epilogue_subtile":
            config.pop(key, None)


def ungroup_batch_slowest_walk(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """Walk a batch-slowest grid ungrouped: on a batched grid the matmul's
    L2 grouping groups the batch with the M tiles, so a grouping above 1
    interleaves two batches' tiles into the walk ``batch_slowest`` orders
    by batch, as its seeds' ungrouped walk does not (B200, the direct
    entry over 256 x 512x1024x64 and 512 x 512x512x64: within 2% of the
    grouping by 2)."""
    assert state.matmul_block_ids is not None
    groupings = config.get("l2_groupings")
    if not isinstance(groupings, list):
        # A pair seed carries no grouping: the base default's (the
        # direct entry's 2) would apply under it.
        groupings = [item._fill_missing() for item in state.config_spec.l2_groupings]
    index = state.config_spec.l2_groupings.block_id_to_index(state.matmul_block_ids[0])
    config["l2_groupings"] = [
        1 if position == index else value for position, value in enumerate(groupings)
    ]


def aux_load_mode_autotune_fragments(
    state: CuteTcgen05Config,
) -> dict[str, ConfigSpecFragment]:
    choices = [TCGEN05_AUX_LOAD_MODE_SIMT]
    if _aux_tma_search_enabled(state):
        choices.append(TCGEN05_AUX_LOAD_MODE_TMA)
    if epi_tma_search_enabled(state):
        choices.append(TCGEN05_AUX_LOAD_MODE_EPI_TMA)
    if len(choices) == 1:
        return {}
    return {TCGEN05_AUX_LOAD_MODE_CONFIG_KEY: EnumFragment(tuple(choices))}


def epi_tma_search_enabled(state: CuteTcgen05Config) -> bool:
    """Whether ``tcgen05_aux_load_mode="epi_tma"`` is on the search surface.

    The epilogue-issued aux ring needs an exact-shape rank-2 or rank-3
    auxiliary operand (including rank-3 boolean masks, staged as 1-byte
    ``Uint8``; sole row-aligned rank-2 boolean masks also stage as ``Uint8``);
    every per-config condition (static full tiles, the standard TMA-store
    epilogue, the SMEM budget) is judged by ``_normalize_epi_tma`` on the
    sample.
    """
    return (
        state.search_enabled
        and state.member_count <= 1
        and state.exact_shape_aux_kernel_detected
        and (state.exact_aux_tma_provable or facts.column_major_epi_tma(state))
        # an operand the epi_tma ring carries (not only an excluded mask)
        and not facts.exact_aux_mask_only(state)
    )


def aux_stages_autotune_fragments(
    state: CuteTcgen05Config,
) -> dict[str, ConfigSpecFragment]:
    """Per-config aux-pipeline stage-count knob.

    Searched only under ``_aux_tma_edge_search_enabled``, which pins the
    surface to the validated edge+K-tail family with ``cluster_m=2``
    and the c-input warp + aux-TMA combination. Outside that gate the
    knob encodes only the compiler seeds' depths other than the default
    of 2 (search-only, so the search itself keeps 2), and is absent
    where no seed carries one.

    Cycle 46 intentionally keeps the search scoped to the edge+K-tail
    gate even though ``_aux_tma_search_enabled`` was widened to admit the
    full-tile cluster_m=2 family. The stage-count choices were tuned
    on the T8/CLC edge rows; exposing them to T14/T20/T25/T28 would
    let autotune sample stage counts on shapes they were not measured
    on.
    """
    if not _aux_tma_edge_search_enabled(state):
        # A promoted compiler default may carry a deeper epilogue-issued
        # ring (the short-K ``epi_tma`` default of
        # ``CuteTcgen05DefaultTileHeuristic``): the knob encodes the
        # seeds' depths, search-only where they widen it, so the default
        # survives the flat round trip.
        seed_choices = _compiler_seed_values(
            state.config_spec.compiler_seed_configs,
            TCGEN05_AUX_STAGES_CONFIG_KEY,
            int,
            lambda value: value in TCGEN05_AUX_STAGE_COUNT_VALIDATION_CHOICES,
        )
        if not any(
            choice != TCGEN05_AUX_STAGE_COUNT_DEFAULT for choice in seed_choices
        ):
            return {}
        return {
            TCGEN05_AUX_STAGES_CONFIG_KEY: _enum_fragment_with_seed_values(
                (TCGEN05_AUX_STAGE_COUNT_DEFAULT,),
                seed_choices,
                search_choices=(TCGEN05_AUX_STAGE_COUNT_DEFAULT,),
                search_only_if_widened=True,
            )
        }
    return {
        TCGEN05_AUX_STAGES_CONFIG_KEY: EnumFragment(TCGEN05_AUX_STAGE_COUNT_CHOICES)
    }


def consumer_regs_autotune_fragments(
    state: CuteTcgen05Config,
) -> dict[str, ConfigSpecFragment]:
    """Per-config consumer-warp ``setmaxregister_increase`` ceiling knob.

    Admission mirrors ``aux_stages_autotune_fragments``: the
    ``_aux_tma_edge_search_enabled`` gate pins the search to the
    validated wide-N CLC + aux-TMA seed family with the c-input warp +
    aux-TMA combination. Configs outside that gate never see the
    knob. The default value (256) is included in
    ``TCGEN05_CONSUMER_REGS_CHOICES`` so default-with-knob emits the
    same code as default-without-knob.

    Cycle 46 intentionally keeps this scoped to the edge+K-tail gate
    even though ``_aux_tma_search_enabled`` was widened (see
    ``aux_stages_autotune_fragments``).
    """
    seed_choices = _compiler_seed_values(
        state.config_spec.compiler_seed_configs,
        TCGEN05_CONSUMER_REGS_CONFIG_KEY,
        int,
        lambda value: value in TCGEN05_CONSUMER_REGS_CHOICES,
    )
    if not _aux_tma_edge_search_enabled(state):
        if not any(choice != TCGEN05_CONSUMER_REGS_DEFAULT for choice in seed_choices):
            return {}
        if any(
            seed.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) in TCGEN05_GROUPED_MODES
            for seed in state.config_spec.compiler_seed_configs
        ):
            seed_choices = (*seed_choices, TCGEN05_GROUPED_CONSUMER_REGS_DEFAULT)
        return {
            TCGEN05_CONSUMER_REGS_CONFIG_KEY: _enum_fragment_with_seed_values(
                (TCGEN05_CONSUMER_REGS_DEFAULT,),
                seed_choices,
                search_choices=(TCGEN05_CONSUMER_REGS_DEFAULT,),
                search_only_if_widened=True,
            )
        }
    return {
        TCGEN05_CONSUMER_REGS_CONFIG_KEY: EnumFragment(TCGEN05_CONSUMER_REGS_CHOICES)
    }


def persistence_model_autotune_fragments(
    state: CuteTcgen05Config,
) -> dict[str, ConfigSpecFragment]:
    pid_default_models = tuple(
        dict.fromkeys(
            derive_persistence_model_from_pid_type(pid_type).value
            for pid_type in state.allowed_pid_types
        )
    )
    seed_pid_types = _compiler_seed_values(
        state.config_spec.compiler_seed_configs,
        "pid_type",
        str,
        lambda pid_type: pid_type in TCGEN05_PERSISTENCE_MODEL_PID_TYPES,
        exact_type=False,
    )
    seed_pid_default_models = tuple(
        dict.fromkeys(
            derive_persistence_model_from_pid_type(pid_type).value
            for pid_type in seed_pid_types
        )
    )

    def seed_default_model(seed: Config) -> str:
        pid_type = seed.config.get("pid_type")
        if (
            isinstance(pid_type, str)
            and pid_type in TCGEN05_PERSISTENCE_MODEL_PID_TYPES
        ):
            return derive_persistence_model_from_pid_type(pid_type).value
        return persistence_model_default_from_config(state, seed.config).value

    seed_override_models = _compiler_seed_values(
        state.config_spec.compiler_seed_configs,
        TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY,
        str,
        lambda model: model in {item.value for item in Tcgen05PersistenceModel},
        exact_type=False,
        is_valid_for_seed=lambda seed, model: model != seed_default_model(seed),
    )
    if not _clc_persistence_search_enabled(state):
        seed_pid_defaults_widen_domain = any(
            model not in pid_default_models for model in seed_pid_default_models
        )
        if not seed_override_models and not seed_pid_defaults_widen_domain:
            return {}
        return {
            TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: _enum_fragment_with_seed_values(
                pid_default_models,
                (*seed_pid_default_models, *seed_override_models),
                search_choices=pid_default_models,
                search_only_if_widened=True,
            )
        }
    choices = tuple(
        dict.fromkeys(
            (
                *pid_default_models,
                Tcgen05PersistenceModel.NON_PERSISTENT.value,
                Tcgen05PersistenceModel.STATIC_PERSISTENT.value,
                Tcgen05PersistenceModel.CLC_PERSISTENT.value,
            )
        )
    )
    return {TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: EnumFragment(choices)}


def shared_ring_producer_search_enabled(state: CuteTcgen05Config) -> bool:
    """Whether the search samples two A/B-load warps
    (``tcgen05_warp_spec_ab_load_warps``; ``cute_mma._build_shared_ring_producer``).

    A plain GEMM over static extents whose operands TMA loads: the second
    warp halves the serial issue chain per AB stage, which paces the K loop
    where a stage carries little data (bf16 1000x512x2880, 128x64 CTA pair:
    0.855 -> 0.999 of cuBLAS) and costs a warp where the data rate already
    paces it (1500x384x1536 at 128-wide K steps: 0.953 -> 0.950), so the
    search decides. Aux epilogues keep their own producer-warp families.
    """
    return (
        state.search_enabled
        and not state.aux_kernel_detected
        and state.matmul_operands_tma_provable
        and state.matmul_compile_time_static_extents is not None
        and not state.materialized_matmul_block_ids
    )


def strategy_autotune_fragments(
    state: CuteTcgen05Config,
) -> dict[str, ConfigSpecFragment]:
    # Aux kernels are the only current trigger for scheduler/c_input warp
    # search. The surface is derived from aux_kernel_detected so repeated
    # detection or repeated fragment construction stays idempotent.
    direct_entry_seed_eligible = seeds.full_tile_direct_entry_seed_eligible(state)
    if state.aux_kernel_detected:
        strategy_choices: tuple[str, ...] = (
            Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value,
            Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value,
        )
        scheduler_warps_choices: tuple[int, ...] = (0, 1)
        c_input_warps_choices: tuple[int, ...] = (0, 1)
    elif _plain_clc_persistence_search_enabled(state):
        # Plain full-tile cluster_m=2 matmuls search the scheduler-warp
        # strategy too (its CLC dynamic persistence wins on large grids;
        # see _plain_clc_persistence_search_enabled). No C-input warp:
        # there is no aux/source-C producer to host.
        strategy_choices = (
            Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value,
            Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value,
        )
        scheduler_warps_choices = (0, 1)
        c_input_warps_choices = (0,)
    else:
        strategy_choices = (Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value,)
        scheduler_warps_choices = (0,)
        c_input_warps_choices = (0,)
    strategy_seed_choices = _compiler_seed_values(
        state.config_spec.compiler_seed_configs,
        TCGEN05_STRATEGY_CONFIG_KEY,
        str,
        lambda strategy: strategy in {item.value for item in Tcgen05Strategy},
        exact_type=False,
    )
    scheduler_seed_choices = _compiler_seed_values(
        state.config_spec.compiler_seed_configs,
        TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY,
        int,
        lambda scheduler_warps: scheduler_warps in (0, 1),
    )
    # The store-warp slot stays narrowed to ``0`` in the autotune surface —
    # only an explicit ``helion.Config(tcgen05_warp_spec_store_warps=1)``
    # activates it. Cycle 93 (Workstream A Stage 4) landed the productive
    # decouple body (the C-store edge + tail split, +1.1 % on T20), but the
    # autotune surface stays at ``0`` until Stage 5 wires store=1 into the
    # residual family's production config + runs the full regression sweep,
    # so no passing target can pick it before it is characterized per-family.
    store_warps_choices: tuple[int, ...] = (0,)
    explicit_epi_seed_eligible = (
        direct_entry_seed_eligible
        or _grouped_epi32_seed_eligible(state)
        or _tma_shifted_prologue(state)
    )
    if explicit_epi_seed_eligible:
        layout_choices = (
            Tcgen05LayoutStrategy.DEFAULT.value,
            Tcgen05LayoutStrategy.EXPLICIT_EPI_TILE.value,
        )
    else:
        layout_choices = (Tcgen05LayoutStrategy.DEFAULT.value,)
    return {
        TCGEN05_STRATEGY_CONFIG_KEY: _enum_fragment_with_seed_values(
            strategy_choices,
            strategy_seed_choices,
            search_choices=strategy_choices,
            search_only_if_widened=True,
        ),
        TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY: EnumFragment(
            layout_choices,
            search_choices=(Tcgen05LayoutStrategy.DEFAULT.value,)
            if explicit_epi_seed_eligible
            else None,
        ),
        TCGEN05_WARP_SPEC_MMA_WARPS_KEY: EnumFragment((1,)),
        TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY: EnumFragment(
            (1, 2) if shared_ring_producer_search_enabled(state) else (1,)
        ),
        TCGEN05_WARP_SPEC_EPI_LOAD_WARPS_KEY: EnumFragment((0,)),
        TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY: _enum_fragment_with_seed_values(
            scheduler_warps_choices,
            scheduler_seed_choices,
            search_choices=scheduler_warps_choices,
            search_only_if_widened=True,
        ),
        TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY: EnumFragment(c_input_warps_choices),
        TCGEN05_WARP_SPEC_STORE_WARPS_KEY: EnumFragment(store_warps_choices),
        TCGEN05_WARP_SPEC_REGISTER_DECREASE_KEY: EnumFragment(
            (ROLE_LOCAL_MONOLITHIC_DEFAULT_WARP_SPEC.register_split[0],)
        ),
        TCGEN05_WARP_SPEC_REGISTER_INCREASE_KEY: EnumFragment(
            (ROLE_LOCAL_MONOLITHIC_DEFAULT_WARP_SPEC.register_split[1],)
        ),
    }


def strategy_validation_fragments(
    state: CuteTcgen05Config,
) -> dict[str, ConfigSpecFragment]:
    fragments = strategy_autotune_fragments(state)
    fragments[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY] = EnumFragment(
        (
            Tcgen05PersistenceModel.NON_PERSISTENT.value,
            Tcgen05PersistenceModel.STATIC_PERSISTENT.value,
            Tcgen05PersistenceModel.CLC_PERSISTENT.value,
        )
    )
    fragments[TCGEN05_STRATEGY_CONFIG_KEY] = EnumFragment(
        (
            Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value,
            Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value,
        )
    )
    fragments[TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY] = EnumFragment(
        (
            Tcgen05LayoutStrategy.DEFAULT.value,
            Tcgen05LayoutStrategy.EXPLICIT_EPI_TILE.value,
        )
    )
    fragments[TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY] = EnumFragment((0, 1))
    fragments[TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY] = EnumFragment((1, 2))
    fragments[TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY] = EnumFragment((0, 1))
    # Cycle 91 (Workstream A Stage 3): the user-config validation surface
    # accepts ``{0, 1}`` so an explicit ``store_warps=1`` round-trips; the
    # per-strategy accept set in ``_STRATEGY_SUPPORTED_STORE_WARPS`` still
    # pins it to ``{0}`` outside ROLE_LOCAL_WITH_SCHEDULER.
    fragments[TCGEN05_WARP_SPEC_STORE_WARPS_KEY] = EnumFragment((0, 1))
    return fragments


def strategy_field_default(key: str, *, pid_type: object = None) -> object:
    if key == TCGEN05_STRATEGY_CONFIG_KEY:
        return Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value
    if key == TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY:
        return derive_persistence_model_from_pid_type(pid_type).value
    if key == TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY:
        return Tcgen05LayoutStrategy.DEFAULT.value
    if key in TCGEN05_WARP_SPEC_DEFAULTS_BY_KEY:
        return TCGEN05_WARP_SPEC_DEFAULTS_BY_KEY[key]
    raise KeyError(f"Unknown tcgen05 strategy field: {key!r}")


def _tcgen05_knob_set(
    state: CuteTcgen05Config, config: dict[str, object], key: str, *, fix_invalid: bool
) -> bool:
    """Whether ``key`` is set on a tcgen05-enabled surface.

    Off a tcgen05 surface a set knob is dropped (``fix_invalid``) or refused.
    """
    if key not in config:
        return False
    if not state.search_enabled:
        repair._reject_config_key(
            config,
            key,
            f"{key} is only supported for tcgen05-enabled CuTe matmul kernels"
            + state.epilogue_decline_note(),
            fix_invalid=fix_invalid,
        )
        return False
    return True


# The two options the gate of the bounded D shift keeps out of a search
# (``grouped_d_shift.d_shift_searched``): the shift, and the knob of the
# paired prefix recipes, which is legal only with the shift. ``flat_fields``
# leaves them out while the gate is closed and ``repair_search_proposal``
# takes them out of a proposal, but for one the search's overrides name.
# Every other grouped option stays a coordinate, the M,N orientation among
# them: an M,N worklist without the shift stores through its group's own
# descriptor, as an N,M one does.
D_SHIFT_PROPOSAL_KEYS: tuple[str, ...] = (
    TCGEN05_GROUPED_D_SHIFT_CONFIG_KEY,
    TCGEN05_GROUPED_PREFIX_ADAPTIVE_N_CONFIG_KEY,
)


def repair_search_proposal(
    state: CuteTcgen05Config,
    config: dict[str, object],
    overrides: Mapping[str, object],
) -> tuple[str, ...]:
    """Take out of ``config``, a proposal from outside a search's flat
    fields (``ConfigSpec.search_proposal``), the options of
    ``D_SHIFT_PROPOSAL_KEYS`` that are no coordinates of this kernel's
    search and that ``overrides``, the search's
    ``autotune_config_overrides``, do not name, and name them.

    A draw or a mutation cannot name such an option, a seed or a cached
    config that seeds a search comes to it on the flat fields, without the
    option, and an LLM's reply, which may name whatever normalization
    accepts, is held to the same here: what is left is the same worklist on
    the descriptors every candidate of the search stores through. So no
    candidate stores through the bounded D shift unless the search proposes
    the shift or its overrides name it. Where the options are coordinates
    (the gate lifted) a reply may name them as a draw may.

    The operand L2 policies (``TCGEN05_L2_POLICY_CONFIG_KEYS``) are held to
    the values a draw can take in the same way: a policy on a kernel whose
    search has no such coordinate, and ``evict_last`` on any kernel, go
    back to ``none`` and the key is named among the returned options,
    unless the overrides name it.

    An option the overrides name is the user's, for every candidate of the
    search: the overrides are layered over each decoded candidate, and over
    a proposal after this hook (``ConfigGeneration.layer_overrides``). Its
    value is theirs to set, so it stays in ``config`` as the reply has it.
    Taking it out would report a change the overrides undo, and would
    normalize the proposal without an option it is benchmarked with."""
    fields = state.config_spec._flat_fields()
    returned = tuple(
        key
        for key in D_SHIFT_PROPOSAL_KEYS
        if key in config and key not in fields and key not in overrides
    )
    for key in returned:
        del config[key]
    # An operand policy goes back to the plain loads where this kernel's
    # search has no such coordinate (operands without the TensorMap proof,
    # a grouped mode among the seeds, the register-MMA family alone), and
    # ``evict_last`` everywhere: a legal value that no search draws
    # (``TCGEN05_L2_POLICY_A_CONFIG_KEY``: its lines survive the timers'
    # L2 flush).
    unsearched = tuple(
        key
        for key in TCGEN05_L2_POLICY_CONFIG_KEYS
        if key not in overrides
        and config.get(key, TCGEN05_L2_POLICY_NONE) != TCGEN05_L2_POLICY_NONE
        and (key not in fields or config[key] not in TCGEN05_L2_POLICY_SEARCH_CHOICES)
    )
    for key in unsearched:
        config[key] = TCGEN05_L2_POLICY_NONE
    return returned + unsearched


def grouped_mn_search_widths(state: CuteTcgen05Config) -> tuple[int, ...]:
    """The M,N worklist widths the compiler seeded on this bind."""
    return _compiler_seed_values(
        state.config_spec.compiler_seed_configs,
        TCGEN05_GROUPED_WORKLIST_MMA_N_CONFIG_KEY,
        int,
        lambda value: value in TCGEN05_GROUPED_MN_WORKLIST_MMA_N_CHOICES,
    )


def sm107_grouped_seeds_only(state: CuteTcgen05Config) -> bool:
    """SM107 offers grouped seeds without opening a worklist search.

    Use the same gate as the physical K field. A different stride of the
    live offsets can cost a bind its seed without changing the fields that
    autotune_multi needs to exchange between binds.
    """
    return (
        state.config_spec.target_device_capability == (10, 7)
        and state.grouped_ab_k_fusion_supported
    )


def flat_fields(
    state: CuteTcgen05Config,
) -> dict[str, BlockIdSequence[Any] | ConfigSpecFragment]:
    fields: dict[str, BlockIdSequence[Any] | ConfigSpecFragment] = {
        "l2_groupings": state.config_spec.l2_groupings,
    }
    if (
        state.config_spec.supports_config_key("loop_orders")
        and len(state.config_spec.loop_orders) > 0
    ):
        fields["loop_orders"] = state.config_spec.loop_orders
    fields.update(optional_fragments(state, for_search=True))
    if not state.grouped_d_shift_search_enabled:
        # Validated wherever a config names them, and no coordinates of a
        # search: the bounded D shift and the paired prefix recipes, which
        # run on it (``grouped_d_shift.d_shift_searched``). A config that
        # reaches a search with them is transferred without them.
        for key in D_SHIFT_PROPOSAL_KEYS:
            fields.pop(key, None)
    fields.update(workspace_search_fields(state.config_spec))
    seeds = state.config_spec.compiler_seed_configs
    if isinstance(fragment := fields.get("tcgen05_ab_stages"), IntegerFragment):
        fields["tcgen05_ab_stages"] = _integer_fragment_with_seed_values(
            fragment,
            _compiler_seed_values(
                seeds, "tcgen05_ab_stages", int, lambda value: value > 0
            ),
        )
    l2_key = TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY
    if isinstance(fragment := fields.get(l2_key), EnumFragment):
        fields[l2_key] = _enum_fragment_with_seed_values(
            fragment.choices,
            _compiler_seed_values(
                seeds,
                l2_key,
                int,
                lambda value: value in TCGEN05_LEGAL_L2_SWIZZLE_SIZES,
            ),
            search_choices=fragment.search_choices or fragment.choices,
            original=fragment,
        )
    grouped_seeds = seeds
    if sm107_grouped_seeds_only(state):
        grouped_seeds = []
        fields[TCGEN05_GROUPED_MODE_CONFIG_KEY] = EnumFragment(
            (None, TCGEN05_GROUPED_MODE_WORKLIST_NM), search_choices=(None,)
        )
        fields[TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY] = EnumFragment(
            (None, TCGEN05_GROUPED_WORKLIST_MEDIUM_SOURCE_M_TILE),
            search_choices=(None,),
        )
    modes = _compiler_seed_values(
        grouped_seeds,
        TCGEN05_GROUPED_MODE_CONFIG_KEY,
        str,
        lambda value: value in TCGEN05_GROUPED_MODES,
        exact_type=False,
    )
    if any(mode in TCGEN05_GROUPED_DYNAMIC_MODES for mode in modes):
        choices = TCGEN05_GROUPED_STATIC_RESERVED_SMS_SEARCH_CHOICES
        fields[TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY] = (
            _enum_fragment_with_seed_values(
                choices,
                _compiler_seed_values(
                    seeds,
                    TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY,
                    int,
                    lambda value: 0 <= value <= TCGEN05_GROUPED_STATIC_RESERVED_SMS_MAX,
                ),
                search_choices=choices,
            )
        )
    if modes:
        # A grouped mode takes no operand policy
        # (``repair._normalize_operand_l2_policy``).
        for key in TCGEN05_L2_POLICY_CONFIG_KEYS:
            fields.pop(key, None)
        # A grouped mode sizes its launch from its own facts
        # (``repair._normalize_persistent_grid_rounds``).
        fields.pop(TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY, None)
        # A worklist whose lanes store its values (placed rows, a program) is
        # searched as a worklist. The kernel's generic lowering is no
        # candidate beside it: it runs orders of magnitude slower, or cannot
        # render the tiles a sample gives it, and each such member costs the
        # search a compile and its timings. Explicit configs may still name it.
        lane_store = (
            state.grouped_row_placement
            or state.grouped_worklist_program
            or state.grouped_a_gather_required
            or state.grouped_a_prologue_required
            or state.grouped_dual_b
            or state.grouped_epilogue
            or (
                state.grouped_device_worklist_supported
                and (state.grouped_carrier_bm < 256 or state.grouped_carrier_bn < 128)
            )
        ) and TCGEN05_GROUPED_MODE_WORKLIST_NM in modes
        fields[TCGEN05_GROUPED_MODE_CONFIG_KEY] = _enum_fragment_with_seed_values(
            (None,),
            modes,
            search_choices=(TCGEN05_GROUPED_MODE_WORKLIST_NM,)
            if lane_store
            else (None, TCGEN05_GROUPED_MODE_WORKLIST_NM)
            if state.grouped_source128_search_enabled
            else (None,),
        )
    if (
        TCGEN05_GROUPED_MODE_WORKLIST_NM in modes
        or state.grouped_row_union_cluster4_eligible
    ):
        # Searched on the worklist N,M mode (its static register protocol)
        # and where the transposed row-union profile is reachable
        # (``_row_union_register_reallocation_optional``).
        fields[TCGEN05_WARP_REGISTER_REALLOCATION_CONFIG_KEY] = EnumFragment(
            (True, False)
        )
    if TCGEN05_GROUPED_MODE_WORKLIST_NM in modes:
        fields[TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY] = EnumFragment(
            (False, True)
        )
        mn_orientations = _compiler_seed_values(
            seeds,
            "tcgen05_grouped_worklist_orientation",
            str,
            lambda value: value == "mn",
        )
        if mn_orientations:
            fields["tcgen05_grouped_worklist_orientation"] = (
                _enum_fragment_with_seed_values(
                    ("nm",), mn_orientations, search_choices=("nm", "mn")
                )
            )
            widths = grouped_mn_search_widths(state)
            fields[TCGEN05_GROUPED_WORKLIST_MMA_N_CONFIG_KEY] = (
                _enum_fragment_with_seed_values(
                    (None,), widths, search_choices=(None, *widths)
                )
            )
            cluster_n = fields["tcgen05_cluster_n"]
            assert isinstance(cluster_n, EnumFragment)
            fields["tcgen05_cluster_n"] = _enum_fragment_with_seed_values(
                cluster_n.choices,
                _compiler_seed_values(
                    seeds, "tcgen05_cluster_n", int, lambda value: value in (1, 2)
                ),
                search_choices=(1, 2),
                original=cluster_n,
            )
        program_groups = _compiler_seed_values(
            seeds,
            TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY,
            int,
            lambda value: value in TCGEN05_EPI_WARP_GROUP_CHOICES and value != 1,
        )
        if (
            state.grouped_worklist_program
            and program_groups
            and TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY not in fields
        ):
            # The epilogue warp groups of a worklist whose lanes store a
            # program: searched where the compiler seeded them (a program
            # expensive enough to keep four warps behind the tile's matmul,
            # ``_tcgen05_grouped_program_seeds``), over one group and the
            # seeded counts. Other worklists keep their surface; an explicit
            # config is validated everywhere.
            fields[TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY] = (
                _enum_fragment_with_seed_values(
                    (1,), program_groups, search_choices=(1, *program_groups)
                )
            )
        program_forms = _compiler_seed_values(
            seeds,
            TCGEN05_WORKLIST_PROGRAM_SUBTILES_CONFIG_KEY,
            str,
            lambda value: value in TCGEN05_WORKLIST_PROGRAM_SUBTILES_CHOICES,
        )
        if (
            state.grouped_worklist_program
            and program_forms
            and TCGEN05_WORKLIST_PROGRAM_SUBTILES_CONFIG_KEY not in fields
        ):
            # The form of the lanes' subtile loop: searched where the
            # compiler seeded the forms (a program whose unrolled lanes are
            # near the size a kernel keeps at hand,
            # ``_tcgen05_grouped_program_seeds``), over the rule's choice
            # (no name) and the names the seeds carry.
            fields[TCGEN05_WORKLIST_PROGRAM_SUBTILES_CONFIG_KEY] = (
                _enum_fragment_with_seed_values(
                    (None,), program_forms, search_choices=(None, *program_forms)
                )
            )
    runtime_direct = _compiler_seed_values(
        seeds,
        TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY,
        bool,
        lambda value: value is True,
    )
    if runtime_direct:
        fields[TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY] = (
            _enum_fragment_with_seed_values(
                (False,), runtime_direct, search_choices=(False,)
            )
        )
    source_m_tiles = _compiler_seed_values(
        grouped_seeds,
        TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY,
        int,
        lambda value: value in TCGEN05_GROUPED_WORKLIST_DEVICE_SOURCE_M_TILE_CHOICES,
    )
    if source_m_tiles:
        fields[TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY] = (
            _enum_fragment_with_seed_values(
                (None,),
                source_m_tiles,
                search_choices=(None, TCGEN05_GROUPED_WORKLIST_MEDIUM_SOURCE_M_TILE)
                if state.grouped_source128_search_enabled
                else (None,),
            )
        )
    mma_m_values = _compiler_seed_values(
        seeds,
        TCGEN05_GROUPED_WORKLIST_MMA_M_CONFIG_KEY,
        int,
        lambda value: value in (64, 128, 256),
    )
    if mma_m_values:
        fields[TCGEN05_GROUPED_WORKLIST_MMA_M_CONFIG_KEY] = (
            _enum_fragment_with_seed_values(
                (None,), mma_m_values, search_choices=(None,)
            )
        )
    fields.update(strategy_autotune_fragments(state))
    fields.update(aux_load_mode_autotune_fragments(state))
    fields.update(aux_stages_autotune_fragments(state))
    fields.update(consumer_regs_autotune_fragments(state))
    fields.update(persistence_model_autotune_fragments(state))
    if state.config_spec.supports_config_key("pid_type"):
        pid_types = _compiler_seed_values(
            seeds, "pid_type", str, lambda _value: True, exact_type=False
        )
        if _tma_shifted_prologue(state):
            # The seed that copies A runs a flat grid. Have the same choices
            # where A cannot be copied, as autotune_multi requires.
            pid_types = (*pid_types, "flat")
        fields["pid_type"] = _enum_fragment_with_seed_values(
            state.allowed_pid_types,
            pid_types,
            search_choices=state.allowed_pid_types,
            search_only_if_widened=True,
        )
    if (
        state.config_spec.supports_config_key("indexing")
        and state.config_spec.indexing.length > 0
    ):
        fields["indexing"] = state.config_spec.indexing
    return fields
