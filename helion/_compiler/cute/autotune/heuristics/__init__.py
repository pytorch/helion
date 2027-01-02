"""Knob/heuristic registry of the CuTe backend's autotuner surface.

The ordered heuristic tuple, the seed post-processing that runs after every
heuristic and the compiler coverage registrars. ``CuteBackend`` exposes these
through the ``Backend`` autotuner hooks; the core package
``helion._compiler.autotuner_heuristics`` runs them by backend name.

Order is part of a seed list's identity (prefix contracts, promoted defaults
and the autotune cache fingerprint depend on it): every registered heuristic
carries the ``priority`` the sort below honours, and the registrars run in the
fixed sequence of :func:`register_coverage_groups`.

Role: heuristic (section 6 of ``../../README.md``).
"""

from __future__ import annotations

from copy import deepcopy
import functools
import math
import operator
from typing import TYPE_CHECKING

from .....autotuner.compiler_coverage import MAX_COMPILER_COVERAGE_CONFIGS
from .....autotuner.compiler_coverage import CompilerCoverageGroup
from .....autotuner.compiler_coverage import CoverageDependency
from .....autotuner.compiler_coverage import CoverageWitness
from .....autotuner.compiler_coverage import same_value
from .....autotuner.config_spec import _CUTE_LANE_UNROLL_CHOICES
from .....exc import InvalidConfig
from .....runtime.config import Config
from ....autotuner_heuristics.common import dedupe_configs
from ...companion_config import PIPELINE as COMPANION
from ...companion_config import PIPELINE_KEY
from ...cooperative_grid_init import grid_init_carrier
from ...fixed_point_sums import fixed_point_sums_follow_a_store
from ...grouped_row_union import AB_STAGES_KEY as GROUPED_ROW_UNION_AB_STAGES_KEY
from ...grouped_row_union import CONFIG_KEY as GROUPED_ROW_UNION_KEY
from ...grouped_row_union import LEGACY_SCHEDULE
from ...grouped_row_union import PAIRED_CLC_SCHEDULE
from ...grouped_row_union import RESIDENT_CTAS_KEY as GROUPED_RESIDENT_CTAS_KEY
from ...grouped_row_union import (
    ROUND_SUBTILES_KEY as GROUPED_ROW_UNION_ROUND_SUBTILES_KEY,
)
from ...grouped_row_union import SCHEDULE_KEY as GROUPED_ROW_UNION_SCHEDULE_KEY
from ...grouped_row_union import STARTUP_PREFILL_KEY
from ...grouped_row_union import TRANSPOSED_SCHEDULE
from ...ragged_k_gemm_config import RAGGED_K_SM100_MODE_KEY
from ...ragged_k_gemm_config import ragged_k_facts_of
from ...ragged_k_gemm_config import ragged_k_sm100_facts_of
from ...split_k_cluster_config import FINALIZER_KEY
from ...tcgen05_config.seeds import even_round_seed_configs
from ...tcgen05_config.seeds import ring_shift_seed_configs
from ...tcgen05_config.seeds import streamed_operand_seed_configs
from ...tcgen05_config.seeds import wide_step_seed_configs
from ...tcgen05_config.surface import narrow_steps_of_heads
from ...tcgen05_constants import TCGEN05_CONSUMER_REGS_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_GROUPED_MODE_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_GROUPED_MODE_WORKLIST_NM
from ...tcgen05_constants import TCGEN05_WARP_REGISTER_REALLOCATION_CONFIG_KEY
from ..config_keys import GRID_INIT_KEY
from ..config_keys import INDEXED_ROW_EPILOGUE_KEY
from ..config_keys import REUSE_INDEXED_INPUT_KEY
from ..flash_surface import sm107_flash_kv_lead
from ..flash_surface import sm107_flash_leads
from ..fragment_knobs import CuteFragmentAtomicAggregationHeuristic
from ..fragment_knobs import CuteFragmentAtomicConsumerFusionHeuristic
from ..fragment_knobs import CuteFragmentBatchedLoadsHeuristic
from ..fragment_knobs import CuteFragmentBoundedGatherHeuristic
from ..fragment_knobs import CuteFragmentHalfMmaHeuristic
from ..fragment_knobs import CuteFragmentIntegerAtomicEpochsHeuristic
from ..fragment_knobs import CuteFragmentLocalAtomicRegistersHeuristic
from ..fragment_knobs import CuteFragmentMmaRowsHeuristic
from ..fragment_knobs import CuteFragmentPacketLoadsHeuristic
from ..fragment_knobs import CuteFragmentPaddedRowsHeuristic
from ..fragment_knobs import CuteFragmentPrivateScalarLoopsHeuristic
from ..fragment_knobs import CuteFragmentProducerCacheHeuristic
from ..fragment_knobs import CuteFragmentPublishedScalarsHeuristic
from ..fragment_knobs import CuteFragmentPureProducerRegionsHeuristic
from ..fragment_knobs import CuteFragmentReductionHeuristic
from ..fragment_knobs import CuteFragmentRegisterLanesHeuristic
from ..fragment_knobs import CuteFragmentRegisterLoadsHeuristic
from ..fragment_knobs import CuteFragmentRegisterProducersHeuristic
from ..fragment_knobs import CuteFragmentRegisterSnapshotsHeuristic
from ..fragment_knobs import CuteFragmentRegisterWarpSumsHeuristic
from ..fragment_knobs import CuteFragmentRowCarryHeuristic
from ..fragment_knobs import CuteFragmentScanExportsHeuristic
from ..fragment_knobs import CuteFragmentScanHeuristic
from ..fragment_knobs import CuteFragmentSkipZeroAtomicsHeuristic
from ..fragment_knobs import CuteFragmentSlabLoadsHeuristic
from ..fragment_knobs import CuteFragmentSplitKHeuristic
from ..fragment_knobs import CuteFragmentTopKNetworkHeuristic
from ..fragment_knobs import CuteFragmentUnrolledLoopsHeuristic
from ..fragment_knobs import CuteFragmentVectorIoHeuristic
from ..fragment_knobs import CuteFragmentWarpProducerRegionsHeuristic
from ..fragment_knobs import CuteFragmentWarpResultsHeuristic
from ..fragment_knobs import CuteFragmentWarpScanHeuristic
from ..fragment_knobs import register_fragment_atomic_aggregation_coverage
from ..fragment_knobs import register_fragment_atomic_consumer_fusion_coverage
from ..fragment_knobs import register_fragment_batched_loads_coverage
from ..fragment_knobs import register_fragment_bounded_gather_coverage
from ..fragment_knobs import register_fragment_cta_topk_coverage
from ..fragment_knobs import register_fragment_half_mma_coverage
from ..fragment_knobs import register_fragment_integer_atomic_epochs_coverage
from ..fragment_knobs import register_fragment_local_atomic_registers_coverage
from ..fragment_knobs import register_fragment_mma_rows_coverage
from ..fragment_knobs import register_fragment_packet_loads_coverage
from ..fragment_knobs import register_fragment_padded_rows_coverage
from ..fragment_knobs import register_fragment_private_scalar_loops_coverage
from ..fragment_knobs import register_fragment_producer_cache_coverage
from ..fragment_knobs import register_fragment_published_scalars_coverage
from ..fragment_knobs import register_fragment_pure_producer_regions_coverage
from ..fragment_knobs import register_fragment_reduction_coverage
from ..fragment_knobs import register_fragment_register_lanes_coverage
from ..fragment_knobs import register_fragment_register_loads_coverage
from ..fragment_knobs import register_fragment_register_producers_coverage
from ..fragment_knobs import register_fragment_register_snapshots_coverage
from ..fragment_knobs import register_fragment_register_warp_sums_coverage
from ..fragment_knobs import register_fragment_row_carry_coverage
from ..fragment_knobs import register_fragment_scan_coverage
from ..fragment_knobs import register_fragment_scan_exports_coverage
from ..fragment_knobs import register_fragment_skip_zero_atomics_coverage
from ..fragment_knobs import register_fragment_slab_loads_coverage
from ..fragment_knobs import register_fragment_split_k_coverage
from ..fragment_knobs import register_fragment_topk_network_coverage
from ..fragment_knobs import register_fragment_unrolled_loops_coverage
from ..fragment_knobs import register_fragment_vector_io_coverage
from ..fragment_knobs import register_fragment_warp_producer_regions_coverage
from ..fragment_knobs import register_fragment_warp_results_coverage
from ..fragment_knobs import register_fragment_warp_scan_coverage
from ..search_surface import _cute_reduction_plans
from ..search_surface import _flattens_a_row_load
from ..search_surface import _realigns_a_packet_load
from ..search_surface import _rolls_a_byte_packet_row
from ..search_surface import _splittable_store_tier_blocks
from ..search_surface import sinks_vector_packets
from .coalesced_transpose_copy import CuteCoalescedTransposeCopyHeuristic
from .cute import CuteAffineScanHeuristic
from .cute import CuteAsyncPersistentSubwarpRowsHeuristic
from .cute import CuteAsyncStateLoadHeuristic
from .cute import CuteChunkPrepareHeuristic
from .cute import CuteChunkRecurrenceHeuristic
from .cute import CuteCollectiveMatmulHeuristic
from .cute import CuteColumnReductionHeuristic
from .cute import CuteDelinearizedRowReductionHeuristic
from .cute import CuteFixedTokenRank1Heuristic
from .cute import CuteFlashAttentionHeuristic
from .cute import CuteFlashGatedAttentionHeuristic
from .cute import CuteFp8GemmSkinnyMHeuristic
from .cute import CuteGatheredSplitColumnHeuristic
from .cute import CuteGdnRecurrenceHeuristic
from .cute import CuteGridLaneJamHeuristic
from .cute import CuteJammedColumnStoreHeuristic
from .cute import CuteMaskedRolledClusterHeuristic
from .cute import CuteNestedRowHeuristic
from .cute import CutePackedSingleTokenRank1Heuristic
from .cute import CutePersistentLaneUnrollHeuristic
from .cute import CutePersistentSubwarpRowsHeuristic
from .cute import CutePersistentUnpaddedRowsHeuristic
from .cute import CutePointwiseVecHeuristic
from .cute import CuteReductionLaneJamForwardingHeuristic
from .cute import CuteReductionLaneJamHeuristic
from .cute import CuteReductionTileHeuristic
from .cute import CuteReductionWideChunkHeuristic
from .cute import CuteRegisterTileHeuristic
from .cute import CuteResidentMultiRowHeuristic
from .cute import CuteResidentRowHeuristic
from .cute import CuteResidentRowWideClusterHeuristic
from .cute import CuteRolledClusterLadderHeuristic
from .cute import CuteRolledRowLadderHeuristic
from .cute import CuteRolledRowLoadsFirstHeuristic
from .cute import CuteRowRunsHeuristic
from .cute import CuteScanTileHeuristic
from .cute import CuteSegmentRootRowHeuristic
from .cute import CuteSharedLoadLaneJamHeuristic
from .cute import CuteSiblingRowHeuristic
from .cute import CuteSplitColumnReductionHeuristic
from .cute import CuteStridedReductionHeuristic
from .cute import CuteTcgen05ClusterM2FfiHeuristic
from .cute import CuteTcgen05ClusterM2Heuristic
from .cute import CuteTcgen05GroupedDynamicBk64Heuristic
from .cute import CuteTcgen05GroupedSource64Heuristic
from .cute import CuteTcgen05GroupedStaticCommonKHeuristic
from .cute import CuteTcgen05GroupedWorklistHeuristic
from .cute import CuteTcgen05ThreadLocalEpilogueHeuristic
from .cute import CuteTileVecHeuristic
from .cute import CuteTileVecWarpPerRowHeuristic
from .cute import CuteTileVecWarpReduceHeuristic
from .cute import CuteTopKHeuristic
from .cute import CuteTransposedColumnReductionHeuristic
from .cute import grouped_full_coverage_configs
from .cute import grouped_row_union_carrier
from .cute import grouped_row_union_cluster4_carrier
from .cute import grouped_row_union_paired_clc_carrier
from .cute import sm107_grouped_offsets_seeds
from .cute import with_packets_beside
from .cute_atomic_add_slots import CuteAtomicAddSlotsHeuristic
from .cute_block_scaled import CuteBlockScaledMmaHeuristic
from .cute_bounded_loop_cache import CuteBoundedLoopCacheHeuristic
from .cute_carried_fold import CuteCarriedFoldHeuristic
from .cute_column_per_sm import CuteColumnPerSmHeuristic
from .cute_companion_pipeline import CuteCompanionPipelineHeuristic
from .cute_dot_row_reduction import CuteDotRowReductionHeuristic
from .cute_epilogue_fanout import register_aux_fragment_hoist_coverage
from .cute_epilogue_fanout import register_epi_warp_groups_coverage
from .cute_epilogue_fanout import register_epilogue_fanout_coverage
from .cute_fallback_tile import CuteFallbackTileHeuristic
from .cute_fp32_dot import CuteFp32DotHeuristic
from .cute_fp32_dot import register_fp32_dot_coverage
from .cute_fragment_register_seeds import CuteFragmentRegistersHeuristic
from .cute_fragment_resources import fragment_resource_carrier
from .cute_fragment_threads import CuteFragmentThreadsHeuristic
from .cute_fragment_threads import register_fragment_threads_coverage
from .cute_fragment_warp_scan import register_gather_warp_scan_coverage
from .cute_fragment_wide_cta import CuteFragmentWideCtaHeuristic
from .cute_full_chunk_row import CuteFullChunkRowHeuristic
from .cute_gathered_bf16_mma import CuteGatheredBf16MmaSeed
from .cute_gathered_sweeps import CuteGatheredSweepHeuristic
from .cute_gemv_fragment_mma import CuteGemvFragmentMmaHeuristic
from .cute_gemv_ring_mma import CuteGemvRingMmaHeuristic
from .cute_grouped_rna import CuteGroupedRnaHeuristic
from .cute_grouped_rna import interleave_grouped_rna_seeds
from .cute_host_paired_sum import CuteHostPairedSumHeuristic
from .cute_host_paired_sum import add_host_sum_seeds
from .cute_indexed_row_packets import CuteIndexedRowPacketsHeuristic
from .cute_indexed_row_packets import indexed_row_packet_seed_configs
from .cute_integer_loop_reduction import CuteIntegerLoopReductionHeuristic
from .cute_integer_loop_reduction import register_integer_loop_reduction_coverage
from .cute_l2_row_swizzle import register_l2_row_swizzle_coverage
from .cute_lane_carry_rows import CuteLaneCarryOneWaveHeuristic
from .cute_lane_carry_rows import CuteLaneCarryRowHeuristic
from .cute_lane_unrolled_warp_rows import CuteLaneUnrolledWarpRowsHeuristic
from .cute_lane_unrolled_warp_rows import lane_unrolled_warp_rows_seed_configs
from .cute_launch_bounds import CutePointwiseMinBlocksHeuristic
from .cute_launch_bounds import pointwise_min_blocks_seeds
from .cute_launch_bounds import register_matmul_min_blocks_coverage
from .cute_low_grid_cluster import CuteLowGridClusterHeuristic
from .cute_low_grid_cluster import low_grid_cluster_seed_configs
from .cute_masked_element_columns import CuteMaskedElementColumnsHeuristic
from .cute_masked_element_columns import masked_element_columns_seed_configs
from .cute_masked_row_packets import CuteMaskedRowPacketsHeuristic
from .cute_masked_row_packets import masked_row_packet_seed_configs
from .cute_materialized import CuteMaterializedMmaHeuristic
from .cute_materialized_operand import CuteMaterializedOperandHeuristic
from .cute_materialized_pdl import register_materialized_pdl_coverage
from .cute_mma_dag import CuteMmaDagHeuristic
from .cute_mxfp8_epilogue_coverage import register_mxfp8_epilogue_coverage
from .cute_nvfp4_attention import CuteNvfp4AttentionHeuristic
from .cute_packed_operand import register_packed_operand_coverage
from .cute_packed_register_row import CutePackedRegisterRowHeuristic
from .cute_packed_register_row import packed_register_row_seed_configs
from .cute_packet_scans import CutePacketScanHeuristic
from .cute_privatize_atomics import CutePrivatizeAtomicsHeuristic
from .cute_product_tile import CuteProductTileHeuristic
from .cute_radix_selection import CuteRadixSelectionHeuristic
from .cute_radix_selection import register_radix_selection_coverage
from .cute_ragged_k_gemm import CuteRaggedKGemmHeuristic
from .cute_ragged_k_gemm import register_ragged_k_coverage
from .cute_register_chain import CuteRegisterChainHeuristic
from .cute_register_runs import CuteRegisterRunsHeuristic
from .cute_register_runs import register_run_seed_configs
from .cute_register_subblocks import CuteRegisterSubblocksHeuristic
from .cute_repeated_rows import CuteRepeatedRowsHeuristic
from .cute_resident_reductions import CuteResidentReductionHeuristic
from .cute_resident_sequence import CuteResidentSequenceHeuristic
from .cute_rolled_cluster_packet import CuteRolledClusterPacketHeuristic
from .cute_row_packets import CuteEvictFirstRowsHeuristic
from .cute_row_packets import CuteFlooredPacketRowHeuristic
from .cute_row_packets import CuteLaneSplitCtaRowHeuristic
from .cute_row_packets import CuteLaneSplitRowHeuristic
from .cute_row_packets import CuteLooplessVectorRowHeuristic
from .cute_row_packets import CuteWideRowReloadHeuristic
from .cute_row_packets import row_packet_seed_configs
from .cute_row_packets import streamed_row_default
from .cute_row_resident import register_row_resident_coverage
from .cute_row_stream_retention import CuteRowStreamRetentionHeuristic
from .cute_row_stream_retention import row_stream_retention_seed_configs
from .cute_shared_operand_rows import CuteSharedOperandRowsHeuristic
from .cute_shared_operand_rows import record_share_invariant_operand_fires
from .cute_shared_operand_rows import shared_operand_row_seed_configs
from .cute_signed_bitfield import add_signed_bitfield_seeds
from .cute_simt_mma import CuteSimtMmaHeuristic
from .cute_split_k_cluster import CuteSplitKClusterHeuristic
from .cute_split_k_cluster import cluster_carrier
from .cute_split_k_cluster import register_cluster_coverage
from .cute_split_k_workspace import CuteSplitKWorkspaceHeuristic
from .cute_strided_launch_bound import CuteStridedLaunchBoundHeuristic
from .cute_tcgen05_default import CuteTcgen05DefaultTileHeuristic
from .cute_tcgen05_schedule import CuteTcgen05ScheduleHeuristic
from .cute_thread_tiles import CuteThreadTileHeuristic
from .cute_tile_packets import CuteTilePacketsHeuristic
from .cute_tile_packing import CuteTilePackWarpPerRowHeuristic
from .cute_tile_vec_stored import CuteTileVecStoredHeuristic
from .cute_tile_vec_stored import stored_tile_warp_seeds
from .cute_tile_vec_unmasked import CuteTileVecUnmaskedHeuristic
from .cute_tile_vec_unmasked import unmasked_warp_tile_seeds
from .cute_topk_coarse_keys import register_topk_coarse_keys_coverage
from .cute_topk_coarse_keys import register_topk_key_recovery_coverage
from .cute_transposed_slab_reduction import CuteTransposedSlabReductionHeuristic
from .cute_transposed_store_seeds import CuteTransposedStoreSeedsHeuristic
from .cute_transposed_sum_seeds import CuteTransposedSumSeedsHeuristic
from .cute_unrolled_masked_rows import CuteUnrolledMaskedRowHeuristic
from .cute_unrolled_masked_rows import unrolled_masked_row_seed_configs
from .cute_warp_atomic import CuteWarpAtomicHeuristic
from .cute_window_span_seeds import CuteWindowSpanSeedsHeuristic

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence

    from .....autotuner.config_spec import ConfigSpec
    from ....autotuner_heuristics.registry import AutotunerHeuristicType
    from ....autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR

# The inventory; the order is the ``priority`` sort below.
_CUTE_HEURISTIC_CLASSES: tuple[AutotunerHeuristicType, ...] = (
    # Lowest priority: its promoted default yields to any later promoted
    # family (flash, collective GEMM) that claims the same kernel.
    CuteDotRowReductionHeuristic,
    CuteAsyncStateLoadHeuristic,
    CuteFp8GemmSkinnyMHeuristic,
    CuteChunkRecurrenceHeuristic,
    CuteGdnRecurrenceHeuristic,
    CuteMmaDagHeuristic,
    CuteRegisterSubblocksHeuristic,
    CuteChunkPrepareHeuristic,
    CuteAffineScanHeuristic,
    CuteTopKHeuristic,
    CuteFlashAttentionHeuristic,
    CuteFlashGatedAttentionHeuristic,
    CutePackedSingleTokenRank1Heuristic,
    CuteFixedTokenRank1Heuristic,
    CuteSplitKWorkspaceHeuristic,
    CuteCollectiveMatmulHeuristic,
    CuteSimtMmaHeuristic,
    CuteGroupedRnaHeuristic,
    CuteBlockScaledMmaHeuristic,
    CuteNvfp4AttentionHeuristic,
    CuteMaterializedMmaHeuristic,
    CuteMaterializedOperandHeuristic,
    CuteTcgen05ClusterM2FfiHeuristic,
    CuteTcgen05ScheduleHeuristic,
    CuteTcgen05ClusterM2Heuristic,
    CuteTcgen05DefaultTileHeuristic,
    CuteTcgen05GroupedWorklistHeuristic,
    CuteTcgen05GroupedStaticCommonKHeuristic,
    CuteTcgen05GroupedDynamicBk64Heuristic,
    CuteTcgen05ThreadLocalEpilogueHeuristic,
    CuteReductionTileHeuristic,
    CuteRegisterTileHeuristic,
    CuteReductionWideChunkHeuristic,
    CuteResidentReductionHeuristic,
    CuteResidentSequenceHeuristic,
    CutePersistentSubwarpRowsHeuristic,
    CuteAsyncPersistentSubwarpRowsHeuristic,
    CutePersistentLaneUnrollHeuristic,
    CutePersistentUnpaddedRowsHeuristic,
    CuteRolledRowLadderHeuristic,
    CuteRolledRowLoadsFirstHeuristic,
    CuteGridLaneJamHeuristic,
    CuteJammedColumnStoreHeuristic,
    CuteReductionLaneJamHeuristic,
    CuteReductionLaneJamForwardingHeuristic,
    CuteSharedLoadLaneJamHeuristic,
    CuteRolledClusterLadderHeuristic,
    CuteMaskedRolledClusterHeuristic,
    CuteScanTileHeuristic,
    CutePacketScanHeuristic,
    CuteTileVecHeuristic,
    CuteTileVecWarpReduceHeuristic,
    CuteTileVecWarpPerRowHeuristic,
    CuteTilePackWarpPerRowHeuristic,
    CuteGatheredBf16MmaSeed,
    CuteGemvFragmentMmaHeuristic,
    CuteGemvRingMmaHeuristic,
    CuteColumnReductionHeuristic,
    CuteSplitColumnReductionHeuristic,
    CuteGatheredSplitColumnHeuristic,
    CuteDelinearizedRowReductionHeuristic,
    CuteTransposedColumnReductionHeuristic,
    CuteSiblingRowHeuristic,
    CuteNestedRowHeuristic,
    CuteResidentRowHeuristic,
    CuteResidentRowWideClusterHeuristic,
    CuteResidentMultiRowHeuristic,
    CutePointwiseVecHeuristic,
    CuteWarpAtomicHeuristic,
    CuteRegisterChainHeuristic,
    CuteBoundedLoopCacheHeuristic,
    CuteHostPairedSumHeuristic,
    CuteTcgen05GroupedSource64Heuristic,
    CuteSplitKClusterHeuristic,
    CuteFragmentScanHeuristic,
    CuteFragmentReductionHeuristic,
    CuteFp32DotHeuristic,
    CuteFragmentThreadsHeuristic,
    CuteFragmentPrivateScalarLoopsHeuristic,
    CuteFragmentRegisterLoadsHeuristic,
    CuteFragmentRowCarryHeuristic,
    CuteFragmentWarpResultsHeuristic,
    CuteFragmentProducerCacheHeuristic,
    CuteFragmentWarpScanHeuristic,
    CuteFragmentTopKNetworkHeuristic,
    CuteFragmentAtomicAggregationHeuristic,
    CuteFragmentLocalAtomicRegistersHeuristic,
    CuteFragmentRegisterSnapshotsHeuristic,
    CuteFragmentPublishedScalarsHeuristic,
    CuteFragmentSkipZeroAtomicsHeuristic,
    CuteFragmentAtomicConsumerFusionHeuristic,
    CuteIntegerLoopReductionHeuristic,
    CuteFragmentIntegerAtomicEpochsHeuristic,
    CuteFragmentPacketLoadsHeuristic,
    CuteFragmentPaddedRowsHeuristic,
    CuteFragmentUnrolledLoopsHeuristic,
    CuteFragmentVectorIoHeuristic,
    CuteFragmentBatchedLoadsHeuristic,
    CuteFragmentSplitKHeuristic,
    CuteFragmentMmaRowsHeuristic,
    CuteFragmentSlabLoadsHeuristic,
    CuteFragmentRegisterProducersHeuristic,
    CuteFragmentScanExportsHeuristic,
    CuteFragmentWarpProducerRegionsHeuristic,
    CuteFragmentBoundedGatherHeuristic,
    CuteFragmentPureProducerRegionsHeuristic,
    CuteFragmentRegisterLanesHeuristic,
    CuteFragmentRegisterWarpSumsHeuristic,
    CuteRadixSelectionHeuristic,
    CuteFragmentHalfMmaHeuristic,
    CuteStridedReductionHeuristic,
    CutePrivatizeAtomicsHeuristic,
    CuteTransposedStoreSeedsHeuristic,
    CuteTransposedSumSeedsHeuristic,
    CuteLaneCarryRowHeuristic,
    CuteSegmentRootRowHeuristic,
    CuteRowRunsHeuristic,
    CuteRaggedKGemmHeuristic,
    CuteCompanionPipelineHeuristic,
    CuteCoalescedTransposeCopyHeuristic,
    CuteFragmentWideCtaHeuristic,
    CuteCarriedFoldHeuristic,
    CuteWindowSpanSeedsHeuristic,
    CuteProductTileHeuristic,
    CuteFragmentRegistersHeuristic,
)


def _ranked(
    classes: tuple[AutotunerHeuristicType, ...],
) -> tuple[AutotunerHeuristicType, ...]:
    """``classes`` sorted by ``priority``, the one source of the order.

    Every class declares its own ``priority`` (the base class's 0 would sort
    an undeclared one first without a word) and no two share one, so the sort
    is total.
    """
    undeclared = [cls.__name__ for cls in classes if "priority" not in vars(cls)]
    if undeclared:
        raise TypeError(f"CuTe heuristics without a priority: {undeclared}")
    by_priority: dict[int, str] = {}
    for cls in classes:
        if cls.priority in by_priority:
            raise TypeError(
                f"CuTe heuristics {by_priority[cls.priority]} and {cls.__name__} "
                f"share priority {cls.priority}"
            )
        by_priority[cls.priority] = cls.__name__
    return tuple(sorted(classes, key=operator.attrgetter("priority")))


# The ranked registry.
CUTE_HEURISTICS: tuple[AutotunerHeuristicType, ...] = _ranked(_CUTE_HEURISTIC_CLASSES)

# Heuristics deliberately outside the ranked tuple whose seeds
# :func:`postprocess_seed_configs` appends last; a fired one still owns its
# cache specialization facts.
CUTE_SEED_FACT_HEURISTICS: tuple[AutotunerHeuristicType, ...] = (
    CuteRolledClusterPacketHeuristic,
    CutePointwiseMinBlocksHeuristic,
    CuteLaneSplitCtaRowHeuristic,
    CuteColumnPerSmHeuristic,
    CuteFlooredPacketRowHeuristic,
    CuteTileVecUnmaskedHeuristic,
    CuteLowGridClusterHeuristic,
    CuteTileVecStoredHeuristic,
    CuteTransposedSlabReductionHeuristic,
    CuteLaneCarryOneWaveHeuristic,
    CuteStridedLaunchBoundHeuristic,
)


def register_seed_facts(
    env: CompileEnvironment, device_ir: DeviceIR
) -> frozenset[CompilerHeuristicSpecializationFact]:
    """Backend-wide correctness facts registered before any seed is built."""
    # Imported here: computed_fragment reaches device_ir, which needs the
    # ``helion`` package this registry is imported while initializing.
    from ...analysis.indexed_row_epilogue import indexed_row_epilogue
    from ...analysis.indexed_row_phases import indexed_row_phases
    from ...computed_fragment import computed_fragment_specialization_facts

    # The appended families outside the ranked tuple register their facts
    # here, the ranked ones through their own ``register_facts``.
    from ...ordered_column_sum import column_sum_roots
    from ...ordered_column_sum import has_column_sum_structure
    from ...single_row_publication import publication_roots
    from ...warp_row_partition import row_sum_roots

    narrow_steps_of_heads(env.config_spec.tcgen05)
    if (
        env.config_spec.cute_staged_indexed_row_axes
        and device_ir.host_function is not None
    ):
        with device_ir.host_function:
            sites = indexed_row_phases(env, device_ir)
            env.config_spec.cute_reusable_row_inputs = {
                site.row_axis: site.invariant_rows
                for site in sites
                if site.invariant_rows
            }
            from ...early_indexed_input import immutable_input

            early = [
                s.row_axis
                for s in sites
                if immutable_input(env, device_ir, s, allow_unbound=True)
            ]
            env.config_spec.cute_early_indexed_axis = (
                early[0] if len(early) == 1 else None
            )
            env.config_spec.cute_indexed_row_epilogue_axes = tuple(
                (
                    site.row_axis,
                    *device_ir.task_families[
                        device_ir.root_ids.index(pair.consumer)
                    ].logical_axis_order,
                )
                for site in sites
                if (pair := indexed_row_epilogue(env, device_ir, site)) is not None
            )
    env.config_spec.cute_column_sum_structure = has_column_sum_structure(env, device_ir)
    env.config_spec.cute_ordered_column_sum_roots = column_sum_roots(env, device_ir)
    from ...analysis.selection_handoff import match_selection_handoff
    from ...analysis.selection_handoff import selection_structure
    from ...packed_row_publication import possible_row_rms

    env.config_spec.cute_selection_handoff_structure = selection_structure(
        env, device_ir
    )
    if (
        env.config_spec.cute_selection_handoff_structure
        and device_ir.host_function is not None
    ):
        with device_ir.host_function:
            pair = match_selection_handoff(env, device_ir)
            if pair is not None:
                env.config_spec.cute_selection_handoff_roots = (
                    pair.producer,
                    pair.consumer,
                )
    # The paired square sum contracts the scalar path's
    # acc + cutlass.Float32(load * load) into
    # cute.arch.fma_packed_f32x2((lo, hi), (lo, hi), (sq0, sq1)): not offered
    # without Settings.fp_contraction.
    env.config_spec.cute_packed_publication_pattern = (
        possible_row_rms(device_ir) and env.settings.fp_contraction
    )
    env.config_spec.cute_single_row_publication_roots = publication_roots(
        env, device_ir
    )
    env.config_spec.cute_warp_row_reduction_roots = {
        root: (fact.row_id, fact.k_id, fact.length, fact.reductions)
        for root, fact in row_sum_roots(env, device_ir).items()
    }
    from ...spare_row_prefetch import matrix_for_row

    witnessed = [
        root
        for root in env.config_spec.cute_warp_row_reduction_roots
        if matrix_for_row(env, device_ir, root, allow_unbound=True) is not None
    ]
    env.config_spec.cute_spare_row_prefetch_root = (
        witnessed[0] if len(witnessed) == 1 else None
    )
    from ...cooperative_row_normalization import terminal_column

    env.config_spec.cute_normalizable_column = terminal_column(
        env.config_spec, device_ir
    )
    return (
        computed_fragment_specialization_facts(env, device_ir)
        | CuteRolledClusterPacketHeuristic.register_facts(env, device_ir)
        | CutePointwiseMinBlocksHeuristic.register_facts(env, device_ir)
        | CuteLaneSplitCtaRowHeuristic.register_facts(env, device_ir)
        | CuteTileVecUnmaskedHeuristic.register_facts(env, device_ir)
        | CuteLowGridClusterHeuristic.register_facts(env, device_ir)
        | CuteTileVecStoredHeuristic.register_facts(env, device_ir)
        | CuteLaneCarryOneWaveHeuristic.register_facts(env, device_ir)
        # The SM count decides whether these three seed: each keys the
        # kernels its other gates take, with or without a seed.
        | CuteColumnPerSmHeuristic.register_facts(env, device_ir)
        | CuteFlooredPacketRowHeuristic.register_facts(env, device_ir)
        | CuteTransposedSlabReductionHeuristic.register_facts(env, device_ir)
        | CuteAtomicAddSlotsHeuristic.register_facts(env, device_ir)
    )


def postprocess_seed_configs(
    env: CompileEnvironment, device_ir: DeviceIR, configs: list[Config]
) -> list[Config]:
    """Build and order the final seeds after every heuristic has run.

    Each step derives carriers and seeds from the preceding choices. Once
    every seed is sized, lower the search floors for staged stores, drop
    unsupported schedules, run the tcgen05 twin passes over the whole list
    (``streamed_operand_seed_configs``, ``ring_shift_seed_configs``,
    ``even_round_seed_configs``: they size no seed), and move eligible
    companion worklists up in the initial population while keeping the first
    seed in place.
    """
    from ...blocked_scan import add_blocked_scan_seeds
    from ..indexed_row_epilogue import pointwise_epilogue_carrier
    from ..indexed_row_epilogue import reusable_row_axes
    from ..indexed_row_epilogue import supports_row_epilogue
    from .cute_fragment_topk_network import KEY as NETWORK_KEY
    from .cute_fragment_topk_network import active_network_roots
    from .cute_row_publication import add_publication_seeds
    from .cute_staged_indexed_rows import add_direct_packet_seed
    from .cute_staged_indexed_rows import add_indexed_row_seed
    from .cute_warp_row_partition import add_singleton_row_seed
    from .cute_warp_row_partition import insert_warp_row_seed

    configs = add_blocked_scan_seeds(env, device_ir, configs)
    configs = insert_warp_row_seed(env, device_ir, configs)
    configs = add_indexed_row_seed(env, configs)
    configs = add_host_sum_seeds(env, configs)
    configs = add_signed_bitfield_seeds(env, configs)
    configs = interleave_grouped_rna_seeds(dedupe_configs(configs))
    short_rows = CuteLaneCarryRowHeuristic.short_row_seed_configs(env, device_ir)
    if short_rows:
        configs.extend(short_rows)
        env.config_spec.autotuner_heuristics.append(CuteLaneCarryRowHeuristic.name)
    serial_rows = CuteResidentReductionHeuristic.serial_row_seed_configs(env, device_ir)
    if serial_rows:
        configs.extend(serial_rows)
        if (
            CuteResidentReductionHeuristic.name
            not in env.config_spec.autotuner_heuristics
        ):
            env.config_spec.autotuner_heuristics.append(
                CuteResidentReductionHeuristic.name
            )
    configs.extend(
        CuteResidentReductionHeuristic.pipeline_depth_seed_configs(env, device_ir)
    )
    if env.config_spec.cute_resident_reduction_blocks:
        # Keep every existing witness in order and expose both summation trees
        # on the same general resident schedules, where the tree is complete.
        for seed in CuteResidentReductionHeuristic.local_tree_seeds(
            env, device_ir, tuple(configs)
        ):
            values = deepcopy(seed.config)
            values["cute_reduction_local_tree"] = True
            configs.append(Config.from_dict(values))
    # Preserve the complete old prefix. A declared coverage witness below
    # admits the static-layout policy without displacing coupled schedules
    # from a bounded initial population.
    for seed in tuple(configs):
        if (
            seed.config.get("cute_collective_mma", False)
            and seed.config.get("cute_collective_compute", "warp") == "warp"
        ):
            values = deepcopy(seed.config)
            values["cute_collective_static_layouts"] = True
            configs.append(Config.from_dict(values))
    carrier = grouped_row_union_cluster4_carrier(env, device_ir)
    if carrier is not None:
        configs.append(carrier)
        # The measured best of the transposed profile on a one-wave
        # grouped GEMM (2560x512x512 bf16, 8 groups): a 6-stage AB ring
        # with the epilogue stored in rounds of two subtiles
        # (``tcgen05_epilogue_rounds``), 3.25 -> 3.03 us per call against
        # cuBLAS's 2.97 in the catalogue's back-to-back graph.
        configs.append(
            Config.from_dict(
                carrier.config
                | {
                    GROUPED_ROW_UNION_AB_STAGES_KEY: 6,
                    GROUPED_ROW_UNION_ROUND_SUBTILES_KEY: 2,
                }
            )
        )
        # The same twin without the ``setmaxnreg`` pair: at one CTA per SM
        # the six warps hold their registers from launch and the pair
        # only lengthens the TMA-load warp's prologue (the critical path
        # of the CTAs dispatched after the dependent-launch release;
        # ``_tcgen05_prologue_runtime``).  Drops the consumer-register
        # pin the knob forbids.
        no_reallocation = {
            key: value
            for key, value in carrier.config.items()
            if key != TCGEN05_CONSUMER_REGS_CONFIG_KEY
        }
        configs.append(
            Config.from_dict(
                no_reallocation
                | {
                    GROUPED_ROW_UNION_AB_STAGES_KEY: 6,
                    GROUPED_ROW_UNION_ROUND_SUBTILES_KEY: 2,
                    TCGEN05_WARP_REGISTER_REALLOCATION_CONFIG_KEY: False,
                }
            )
        )
    cluster = cluster_carrier(env, device_ir)
    if cluster is not None:
        configs.append(cluster)
        # Append the dependent finalizer after the complete legacy prefix.
        configs.append(Config.from_dict(cluster.config | {FINALIZER_KEY: 4}))
    serial_output = CuteResidentReductionHeuristic.serial_output_carrier(env, device_ir)
    if serial_output is not None:
        for row_schedule, packed in CuteResidentReductionHeuristic.serial_output_modes(
            env, device_ir
        ):
            values = deepcopy(serial_output.config) | {
                "cute_reduction_row_schedule": row_schedule
            }
            if packed:
                values["cute_reduction_pack_output"] = True
            configs.append(Config.from_dict(values))
    paired = grouped_row_union_paired_clc_carrier(env, device_ir)
    if paired is not None:
        configs.append(paired)
        configs.append(Config.from_dict(paired.config | {STARTUP_PREFILL_KEY: True}))
    # Add these last, after every legacy postprocessor and carrier. Existing
    # seed prefixes and promoted defaults must remain unchanged.
    full_chunks = CuteFullChunkRowHeuristic.get_seed_configs(env, device_ir)
    if full_chunks:
        configs.extend(full_chunks)
        env.config_spec.autotuner_heuristics.append(CuteFullChunkRowHeuristic.name)
    cluster_packets = CuteRolledClusterPacketHeuristic.get_seed_configs(env, device_ir)
    if cluster_packets:
        configs.extend(cluster_packets)
        env.config_spec.autotuner_heuristics.append(
            CuteRolledClusterPacketHeuristic.name
        )
    pointwise = pointwise_min_blocks_seeds(env)
    if pointwise:
        configs.extend(pointwise)
        env.config_spec.autotuner_heuristics.append(
            CutePointwiseMinBlocksHeuristic.name
        )
    # The row-packet families, after every older family: none without a
    # row plan, one entry per family with one.
    row_families = row_packet_seed_configs(env, device_ir)
    for family, row_seeds in row_families:
        if row_seeds:
            configs.extend(row_seeds)
            env.config_spec.autotuner_heuristics.append(family)
            if family == CuteFlooredPacketRowHeuristic.name:
                # The compiler's pick for the rows of a floored grid, also
                # where the 16-byte warp rows precede it: a search of a few
                # configs times it first.
                env.config_spec.autotuner_lead_seeds.extend(row_seeds)
    lane_split_rows = CuteLaneSplitRowHeuristic.get_seed_configs(env, device_ir)
    if lane_split_rows:
        configs.extend(lane_split_rows)
        env.config_spec.autotuner_heuristics.append(CuteLaneSplitRowHeuristic.name)
    # The lane-unrolled row at several one-warp rows per CTA.
    warp_rows = lane_unrolled_warp_rows_seed_configs(env, device_ir, configs)
    if warp_rows:
        configs.extend(warp_rows)
        env.config_spec.autotuner_heuristics.append(
            CuteLaneUnrolledWarpRowsHeuristic.name
        )
    # Twins of the row seeds above with one input stream kept in L2.  Where
    # the seeds before them take twins (a row over two input streams whose
    # older seeds name no load policy), the one-vector rows of a row past
    # the thread cap stay out: the kernel keeps the seeds and twins it had
    # without them.  The rows are the reduction tile family's own: where it
    # planted no seed, none is held.
    held = (
        [
            seed
            for seed in CuteReductionTileHeuristic.past_cap_vector_row_seeds(
                env, device_ir
            )
            if seed in configs
        ]
        if CuteReductionTileHeuristic.name in env.config_spec.autotuner_heuristics
        else []
    )
    older = [seed for seed in configs if seed not in held]
    # (the row-packet families' plan stands in for the reduction tile family
    # on a grid above one row per CTA, where that family plants no seed and
    # so holds none)
    row_plan = bool(row_families)
    retention = (
        row_stream_retention_seed_configs(env, device_ir, older, row_plan=row_plan)
        if held
        else []
    )
    if not retention:
        older = configs
        retention = row_stream_retention_seed_configs(
            env, device_ir, configs, row_plan=row_plan
        )
    configs = [*older, *retention]
    if retention:
        env.config_spec.autotuner_heuristics.append(
            CuteRowStreamRetentionHeuristic.name
        )
    # Twins of the register-row seeds above under a launch bound that packs
    # their 16-bit values: taken from the row seeds here, appended behind
    # every seed below, so none of those is derived from a twin.
    packed_rows = packed_register_row_seed_configs(env, device_ir, configs)
    grid_carrier = next(
        (seed for seed in configs if grid_init_carrier(env.config_spec, seed.config)),
        None,
    )
    configs = add_publication_seeds(env, device_ir, configs)
    # Append one twin. Prefer the fully parallel carrier when present and
    # retain every older ordinary seed, including the independent publisher.
    derived_epilogue: Config | None = None
    if env.config_spec.cute_indexed_row_epilogue_axes:
        candidates = sorted(configs, key=lambda c: bool(c.get("cute_parallel_row_sum")))
        for seed in reversed(candidates):
            if supports_row_epilogue(env.config_spec, seed):
                configs.append(
                    Config.from_dict(seed.config | {INDEXED_ROW_EPILOGUE_KEY: True})
                )
                break
        else:
            # A model ending after its down projection has no later RMS root
            # from which to inherit the scalar consumer geometry.
            for seed in reversed(candidates):
                carrier = pointwise_epilogue_carrier(env.config_spec, seed)
                if carrier is not None:
                    derived_epilogue = Config.from_dict(
                        carrier | {INDEXED_ROW_EPILOGUE_KEY: True}
                    )
                    break
    configs = add_singleton_row_seed(env, device_ir, configs)
    if env.config_spec.cute_reusable_row_inputs:
        for seed in reversed(configs):
            if reusable_row_axes(env.config_spec, seed):
                reused = Config.from_dict(seed.config | {REUSE_INDEXED_INPUT_KEY: True})
                configs.append(reused)
                # A deferred top-k witness can land on an older scalar carrier.
                # Offer the shared selection on the same tiled projection, so
                # both sides of the scheduling tradeoff enter the population.
                if not reused.get(NETWORK_KEY) and (
                    active_network_roots(env.config_spec, reused)
                    & env.config_spec.cute_shared_selection_network_root_ids
                ):
                    configs.append(
                        Config.from_dict(reused.config | {NETWORK_KEY: True})
                    )
                break
    if derived_epilogue is not None:
        # Keep this independently derived choice after the pre-existing
        # producer/reuse seeds. Its addition must not silently change their
        # carriers or introduce a top-k dependency into tail-peel coverage.
        configs.append(derived_epilogue)
    from ...cooperative_row_normalization import add_seed as add_normalization_seed
    from ...early_indexed_input import add_seed as add_early_input_seed
    from ...ordered_column_sum import add_column_seed
    from ...selection_handoff import add_seed as add_selection_seed
    from ...warp_row_unroll import add_unrolled_row_seed
    from ..staged_projection_grid import add_staged_grid_seeds

    staged = add_column_seed(
        env, device_ir, add_staged_grid_seeds(env.config_spec, configs)
    )
    if (
        env.config_spec.target_device_capability is not None
        and env.config_spec.target_device_capability[0] == 10
        and env.config_spec.cute_packed_publication_pattern
        and env.config_spec.cute_single_row_publication_roots
    ):
        for c in reversed(staged):
            if c.get("cute_parallel_row_sum"):
                staged = add_normalization_seed(
                    env.config_spec,
                    [
                        *staged,
                        Config.from_dict(
                            c.config | {"cute_packed_row_publication": True}
                        ),
                    ],
                )
                break
    staged = add_early_input_seed(env.config_spec, staged)
    staged = add_unrolled_row_seed(env.config_spec, staged)
    staged = add_direct_packet_seed(staged)
    from ...spare_row_prefetch import add_seed as add_spare_row_seed

    configs = add_spare_row_seed(
        env, device_ir, add_selection_seed(env, device_ir, staged)
    )
    if grid_carrier is not None:
        configs.append(
            Config.from_dict(deepcopy(grid_carrier.config) | {GRID_INIT_KEY: True})
        )
        env.config_spec.autotuner_heuristics.append("in_kernel_grid_init")
    # A padded persistent row unrolled on whole warps, after every older
    # family.
    unrolled_rows = unrolled_masked_row_seed_configs(env, device_ir, configs)
    if unrolled_rows:
        configs.extend(unrolled_rows)
        env.config_spec.autotuner_heuristics.append(CuteUnrolledMaskedRowHeuristic.name)
    # The one-vector rows of a row that no reduction loop rolls, after every
    # older family.
    loopless_rows = CuteLooplessVectorRowHeuristic.get_seed_configs(env, device_ir)
    if loopless_rows:
        configs.extend(loopless_rows)
        env.config_spec.autotuner_heuristics.append(CuteLooplessVectorRowHeuristic.name)
    # A lane-split row past one warp, one row per CTA in registers, after
    # every older family.
    cta_rows = CuteLaneSplitCtaRowHeuristic.get_seed_configs(env, device_ir)
    if cta_rows:
        configs.extend(cta_rows)
        env.config_spec.autotuner_heuristics.append(CuteLaneSplitCtaRowHeuristic.name)
    # The persistent rows a row-invariant operand's staging changes, after
    # every older family: where the knob is live, each with the knob on and
    # then off (the search times the staging against its twin); elsewhere
    # without it.
    shared_rows = shared_operand_row_seed_configs(env, device_ir)
    if shared_rows:
        configs.extend(shared_rows)
        env.config_spec.autotuner_heuristics.append(CuteSharedOperandRowsHeuristic.name)
    # A tile axis's runs held in registers over a persistent row, after every
    # older family.
    runs = register_run_seed_configs(env, device_ir, configs)
    if runs:
        configs.extend(runs)
        env.config_spec.autotuner_heuristics.append(CuteRegisterRunsHeuristic.name)
    # A bounded population may fill up with the earlier collective seeds.
    # Add this alternative after those seeds, retaining their priority.
    gated = CuteBlockScaledMmaHeuristic.gated_accumulator_seed(env, device_ir, configs)
    if gated is not None:
        configs.append(gated)
    # A narrow column sum's tile at one CTA per SM, after every seed and
    # carrier above (none of them derives a twin from these); the first is
    # the compiler's pick.
    column_per_sm = CuteColumnPerSmHeuristic.get_seed_configs(env, device_ir)
    if column_per_sm:
        configs.extend(column_per_sm)
        env.config_spec.autotuner_heuristics.append(CuteColumnPerSmHeuristic.name)
        env.config_spec.autotuner_lead_seeds.append(column_per_sm[0])
    # A column reduction that stores its slab transposed: a thread per
    # column with the transposed rows' packets, after every seed above, and
    # the compiler's pick.  (``CuteColumnPerSmHeuristic`` takes no kernel
    # that stores its slab, so the two never seed one kernel.)
    transposed_slab = CuteTransposedSlabReductionHeuristic.get_seed_configs(
        env, device_ir
    )
    if transposed_slab:
        configs.extend(transposed_slab)
        env.config_spec.autotuner_heuristics.append(
            CuteTransposedSlabReductionHeuristic.name
        )
        env.config_spec.autotuner_lead_seeds.extend(transposed_slab)
    # Beside the FFI direct-entry default the tcgen05 default-tile heuristic
    # keeps: its role-local pair on two epilogue warp groups, which the
    # search times right after the default.
    exposed = CuteTcgen05DefaultTileHeuristic.exposed_epilogue_seed_configs(env)
    if exposed:
        configs.extend(exposed)
        env.config_spec.autotuner_lead_seeds.extend(exposed)
        if (
            CuteTcgen05DefaultTileHeuristic.name
            not in env.config_spec.autotuner_heuristics
        ):
            env.config_spec.autotuner_heuristics.append(
                CuteTcgen05DefaultTileHeuristic.name
            )
    # A row grid's wide tile on one warp with its mask removed: behind every
    # other seed, and the compiler's pick among them.
    unmasked = unmasked_warp_tile_seeds(env, device_ir)
    if unmasked:
        configs.extend(unmasked)
        env.config_spec.autotuner_lead_seeds.extend(unmasked)
        env.config_spec.autotuner_heuristics.append(CuteTileVecUnmaskedHeuristic.name)
    # After everything above, so that no step reads it as a carrier.  It is
    # the compiler's pick for a kernel whose loads are masked along the row.
    masked_rows = masked_row_packet_seed_configs(env, device_ir, configs)
    if masked_rows:
        configs.extend(masked_rows)
        env.config_spec.autotuner_heuristics.append(CuteMaskedRowPacketsHeuristic.name)
        env.config_spec.autotuner_lead_seeds.extend(masked_rows)
    # The rows of a grid smaller than the machine split across a cluster,
    # where no seed above splits them: the compiler's pick for such a row.
    low_grid = low_grid_cluster_seed_configs(env, device_ir, configs)
    if low_grid:
        configs.extend(low_grid)
        env.config_spec.autotuner_heuristics.append(CuteLowGridClusterHeuristic.name)
        env.config_spec.autotuner_lead_seeds.extend(low_grid)
    # A row grid's stored online fold on one warp of scalar strided lanes:
    # behind every other seed, and the compiler's pick among them.
    stored = stored_tile_warp_seeds(env, device_ir)
    if stored:
        configs.extend(stored)
        env.config_spec.autotuner_lead_seeds.extend(stored)
        env.config_spec.autotuner_heuristics.append(CuteTileVecStoredHeuristic.name)
    # One element per thread where the stride-1 axis takes no packet, after
    # every seed and carrier above: the compiler's pick for such a kernel,
    # beside a seed among them that unrolls lanes.
    element_columns = masked_element_columns_seed_configs(env, device_ir, configs)
    if element_columns:
        configs.extend(element_columns)
        env.config_spec.autotuner_heuristics.append(
            CuteMaskedElementColumnsHeuristic.name
        )
        env.config_spec.autotuner_lead_seeds.extend(element_columns)
    # A carry row whose grid runs in one wave, with the grid's CTAs per SM
    # declared and, where its row operands exceed L2, their packets loaded
    # evict-first: after every seed above (none of them derives a twin from
    # it), and the compiler's pick where it was timed.
    one_wave = CuteLaneCarryOneWaveHeuristic.planted(env, device_ir)
    if one_wave is not None:
        seed, leads = one_wave
        configs.append(seed)
        env.config_spec.autotuner_heuristics.append(CuteLaneCarryOneWaveHeuristic.name)
        if leads:
            env.config_spec.autotuner_lead_seeds.append(seed)
    # The first strided-reduction seeds again under the launch bound that
    # keeps their grid resident, after every seed above (the seeds they
    # bound included); both are the compiler's pick.
    launch_bound = CuteStridedLaunchBoundHeuristic.get_seed_configs(env, device_ir)
    if launch_bound:
        configs.extend(launch_bound)
        env.config_spec.autotuner_heuristics.append(
            CuteStridedLaunchBoundHeuristic.name
        )
        env.config_spec.autotuner_lead_seeds.extend(launch_bound)
    if not configs:
        # No heuristic or carrier above seeded the kernel: a search would
        # start from the default config alone.  The generic layout of a
        # nest of tile loops, the one seed and so the compiler's pick.
        fallback = CuteFallbackTileHeuristic.get_seed_configs(env, device_ir)
        if fallback:
            configs.extend(fallback)
            env.config_spec.autotuner_heuristics.append(CuteFallbackTileHeuristic.name)
            env.config_spec.autotuner_lead_seeds.extend(fallback)
    if not configs:
        # Nor is it one nest of tiles: the sweeps of a grid cell that reduce
        # beside a store through a gathered coordinate, each on four warps.
        sweeps = CuteGatheredSweepHeuristic.get_seed_configs(env, device_ir)
        if sweeps:
            configs.extend(sweeps)
            env.config_spec.autotuner_heuristics.append(CuteGatheredSweepHeuristic.name)
            env.config_spec.autotuner_lead_seeds.extend(sweeps)
    # One element per thread for a kernel whose lanes cannot be ordered,
    # after every other family: the seeds a kernel had keep their positions.
    thread_tiles = [
        seed
        for seed in CuteThreadTileHeuristic.get_seed_configs(env, device_ir)
        if seed not in configs
    ]
    if thread_tiles:
        configs.extend(thread_tiles)
        env.config_spec.autotuner_heuristics.append(CuteThreadTileHeuristic.name)
    # Keep the existing seed prefix intact for searches with a small budget.
    streamed = CuteEvictFirstRowsHeuristic.get_seed_config(env, device_ir)
    if streamed is not None:
        configs.append(streamed)
        env.config_spec.autotuner_heuristics.append(CuteEvictFirstRowsHeuristic.name)
    # The reload seed reuses the rolled layout of the reduction tile family.
    reload_seed = None
    if CuteReductionTileHeuristic.name in env.config_spec.autotuner_heuristics:
        reload_seed = CuteWideRowReloadHeuristic.get_seed_config(env, device_ir)
        if reload_seed is not None:
            configs.append(reload_seed)
            env.config_spec.autotuner_heuristics.append(CuteWideRowReloadHeuristic.name)
    # The seeds that roll a row read through an index or under a mask, again with
    # its loads as packets under a predicate, after every family that rolls one.
    indexed_rows = indexed_row_packet_seed_configs(env, device_ir, configs)
    if indexed_rows:
        configs.extend(indexed_rows)
        env.config_spec.autotuner_heuristics.append(CuteIndexedRowPacketsHeuristic.name)
    # More tiles and register transposes for some layout changes, behind every seed but
    # those of plain tiles and repeated rows below, the fallback's too.  They lead the
    # search behind the leads that the kernel had.
    later = env.config_spec.seeds.later_seeds
    layout_changes = [seed for seed in later if seed not in configs]
    if layout_changes:
        configs.extend(layout_changes)
        env.config_spec.seeds_rest_on_addresses = True
        leads = env.config_spec.autotuner_lead_seeds
        leads.extend(seed for seed in later if seed not in leads)
        heuristics = env.config_spec.autotuner_heuristics
        if CuteTransposedStoreSeedsHeuristic.name not in heuristics:
            heuristics.append(CuteTransposedStoreSeedsHeuristic.name)
    # The layouts of a kernel of plain tiles by the strides of its accesses, behind
    # the seeds that know more of it, where those are few.
    env.config_spec.cute_tile_packet_seeds = []
    if len(configs) < CuteTilePacketsHeuristic.ENOUGH_SEEDS:
        packets = [
            seed
            for seed in CuteTilePacketsHeuristic.get_seed_configs(env, device_ir)
            if seed not in configs
        ]
        env.config_spec.cute_tile_packet_seeds = packets
        if packets:
            configs.extend(packets)
            env.config_spec.autotuner_heuristics.append(CuteTilePacketsHeuristic.name)
    # Threads that store several copies of a row: behind the seeds above (the rule
    # above counts those ahead of it), and the compiler's pick for such a kernel.  A
    # kernel without a seed starts from its default config, and keeps doing so.
    repeated_rows = (
        CuteRepeatedRowsHeuristic.get_seed_config(env, device_ir) if configs else None
    )
    if repeated_rows is not None:
        configs.append(repeated_rows)
        env.config_spec.autotuner_heuristics.append(CuteRepeatedRowsHeuristic.name)
        env.config_spec.autotuner_lead_seeds.append(repeated_rows)
        # Also what the kernel runs without a search, if elementwise kernels like it run
        # their first seed then: 38.9 us instead of 214 for 24 copies of 12288 rows.
        if CutePointwiseVecHeuristic.should_promote(env):
            env.config_spec.compiler_default_config = repeated_rows
    # Rows whose atomic adds a thread adds up first: behind every seed above, and not
    # among the leads, so that the config a search times first stays the same.  A time
    # budget can end the search behind that one, and the accuracy check can refuse this
    # seed (``CuteAtomicAddSlotsHeuristic``).  A kernel without a seed starts from its
    # default config, and keeps doing so.
    slots = (
        CuteAtomicAddSlotsHeuristic.get_seed_config(env, device_ir) if configs else None
    )
    if slots is not None:
        configs.append(slots)
        env.config_spec.autotuner_heuristics.append(CuteAtomicAddSlotsHeuristic.name)
    CuteTransposedStoreSeedsHeuristic.lower_staged_floors(env, device_ir, configs)
    # On dual-B, gathered-A, pointwise A-prologue, and grouped-epilogue binds
    # where at least one worklist seed survived, ``surface.py`` locks
    # ``tcgen05_grouped_mode`` to ``worklist_nm``. Drop all non-worklist seeds
    # so ``ConfigGeneration`` does not place a non-worklist seed at index 0.
    if env.config_spec.tcgen05.has_worklist_only_grouped_feature and any(
        seed.config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
        == TCGEN05_GROUPED_MODE_WORKLIST_NM
        for seed in configs
    ):
        configs = [
            seed
            for seed in configs
            if seed.config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
            == TCGEN05_GROUPED_MODE_WORKLIST_NM
        ]
    # On SM100 persistent ragged-K binds without the legacy template path,
    # drop non-SM100 fallback seeds once SM100 seeds exist so seed 0 and the
    # initial population stay on the SM100 persistent lowering.
    if (
        ragged_k_sm100_facts_of(env.config_spec) is not None
        and ragged_k_facts_of(env.config_spec) is None
        and any(
            seed.config.get(RAGGED_K_SM100_MODE_KEY, "off") != "off" for seed in configs
        )
    ):
        configs = [
            seed
            for seed in configs
            if seed.config.get(RAGGED_K_SM100_MODE_KEY, "off") != "off"
        ]
    # The steps of a K loop over heads that the default does not take.
    state = env.config_spec._cute_tcgen05_config
    configs = wide_step_seed_configs(state, configs)
    # Last, over every seed that is left: the L2 policy of an operand a
    # tcgen05 seed's launch reads as a stream. The promoted default was taken
    # before this hook and keeps its plain loads; it stays a seed beside its
    # twin. (A twin keeps its seed's grouped and ragged-K modes, so the two
    # filters above would keep or drop it with its seed.)
    default = env.config_spec.compiler_default_config
    configs = streamed_operand_seed_configs(state, configs, default=default)
    # A lead seed is named by value (``ConfigSpec.autotuner_lead_seeds``):
    # one the pass replaced leads as its twin, which took its place.
    leads = env.config_spec.autotuner_lead_seeds
    leads[:] = dict.fromkeys(
        streamed_operand_seed_configs(state, [lead], default=default)[0]
        for lead in leads
    )
    # And behind each seed its twin with a ring per operand, where that puts
    # the larger operand's whole tile in flight.
    configs = ring_shift_seed_configs(state, configs)
    # Last, the even grid on every seed whose static-persistent launch walks
    # its tiles in several rounds; the promoted default keeps its grid. (A
    # lead seed the pass replaced leads as its twin, as above.)
    configs = even_round_seed_configs(state, configs, default=default)
    leads[:] = dict.fromkeys(
        even_round_seed_configs(state, [lead], default=default)[0] for lead in leads
    )
    # A collective matmul can fill the initial population with barrier
    # schedules. Some epilogues (a split of a reshaped tile, for example)
    # lower only in the joined worklist. Keep the first seed and put the
    # companion tiles next, in their own order, so they fit in the first batch.
    if (
        CuteCompanionPipelineHeuristic.name in env.config_spec.autotuner_heuristics
        and PIPELINE_KEY not in (env.settings.autotune_config_overrides or {})
    ):
        configs[1:] = sorted(
            configs[1:], key=lambda seed: seed.config.get(PIPELINE_KEY) != COMPANION
        )
    if CuteFlashAttentionHeuristic.name in env.config_spec.autotuner_heuristics:
        flash_leads = sm107_flash_leads(env.config_spec, configs)
        # Keep the three-stage parents available to longer searches.
        configs.extend(flash_leads)
        for lead in flash_leads:
            ranked = sm107_flash_kv_lead(env.config_spec, lead)
            if ranked is not lead:
                configs.append(ranked)
            env.config_spec.autotuner_lead_seeds.append(ranked)
    if env.config_spec.compiler_default_config is None:
        promoted = CutePointwiseVecHeuristic.streamed_binary_default(env, device_ir)
        if promoted is None:
            promoted = streamed_row_default(env, device_ir, full_chunks, reload_seed)
        if promoted is not None:
            configs.append(promoted)
            env.config_spec.compiler_default_config = promoted
        elif grouped := sm107_grouped_offsets_seeds(env, device_ir):
            configs.extend(grouped)
            env.config_spec.compiler_default_config = grouped[0]
    # The launch-bound twins taken from the row seeds above, behind every
    # family and the promoted default: the seeds a kernel had keep their
    # positions, and no seed above was derived from a twin.
    if packed_rows:
        configs.extend(packed_rows)
        env.config_spec.autotuner_heuristics.append(CutePackedRegisterRowHeuristic.name)
    # The seeds of a row beside others reduced on its threads.
    lead = env.config_spec.autotuner_lead_seeds
    lead[:] = with_packets_beside(env, device_ir, lead)
    return with_packets_beside(env, device_ir, configs)


def _carrier_seeds(env: CompileEnvironment, seeds: Sequence[Config]) -> list[Config]:
    """``seeds``, the compiler seeds as the search canonicalizes them, as
    the candidates for a covered knob's witnesses.  A carrier holds every
    covered knob at its default (``append_compiler_coverage``), and some
    seeds of the split column reduction set ``cute_defer_tile_reduce``
    themselves, its first chunked seed, its polynomial seed and its
    transposed ones: such a seed carries witnesses in the form that does not
    defer.  The witness of that knob is then the seed itself, and the
    witnesses of the other knobs are the ones the seed carried before it
    deferred.  All but the first can set ``cute_accumulate_stores`` as well,
    another covered knob, which their forms here keep:
    ``append_compiler_coverage`` then turns their witnesses away, as it does
    those of the seeds as they are."""
    key = "cute_defer_tile_reduce"
    if CuteSplitColumnReductionHeuristic.name not in (
        env.config_spec.autotuner_heuristics
    ):
        return list(seeds)
    carriers: list[Config] = []
    for seed in seeds:
        if seed.config.get(key) is True:
            seed = Config.from_dict(seed.config | {key: False})
        if seed not in carriers:
            carriers.append(seed)
    return carriers


def _has_vector_lanes(seed: Config) -> bool:
    """Whether ``seed`` gives some reduction or tile vector lanes."""
    widths = seed.config.get("cute_vector_widths")
    return isinstance(widths, (list, tuple)) and any(
        isinstance(width, int) and width >= 2 for width in widths
    )


def _register_knob_witnesses(
    env: CompileEnvironment,
    *,
    key: str,
    mechanism: str,
    carries: Callable[[Config], bool] = lambda seed: True,
    candidates: Sequence[Config] | None = None,
    dependencies: tuple[CoverageDependency, ...] = (),
    own_without_witnesses: bool = False,
    witness: bool = True,
) -> bool:
    """Cover the boolean knob ``key``, off by default, with a knob-on witness
    (``witness=False``: a knob that is on by default, with a knob-off one)
    for each of the first ``candidates`` that ``carries`` admits, at most
    ``MAX_COMPILER_COVERAGE_CONFIGS``, and say whether any was registered.
    The candidates are the compiler seeds as the search canonicalizes them
    (``_carrier_seeds``) unless given (carriers that hold the values
    ``dependencies`` names, of groups registered earlier); each is kept only
    when its witness transfers strictly.  ``own_without_witnesses`` registers
    the group with no witness too: the knob then keeps its default in the
    random initial population (a group owns its field), for a knob
    normalization reads off in most random rows.
    """
    spec = env.config_spec
    # A knob the search surface does not offer here (``cute_flat_fields``)
    # takes no witnesses: none would transfer.
    if key not in spec._flat_fields():
        return False
    generation = spec.create_config_generation()
    if candidates is None:
        candidates = _carrier_seeds(
            env, [seed for _flat, seed in generation.seed_flat_config_pairs()]
        )
    # A group with dependencies holds its carriers to the legacy mode of every
    # field another group owns but the ones it depends on, and of its own
    # (CompilerCoverageGroup.validate_dependencies()). A compiler seed may hold
    # another mode of such a field (cute_uniform_lane_compares on in a row
    # seed): it carries no witness of this group, instead of failing the
    # kernel's binding.
    declared = {entry.key for entry in dependencies}
    legacy_modes = (
        [
            (group.key, group.legacy)
            for group in spec.compiler_coverage_groups
            if group.key not in declared
        ]
        + [(key, not witness)]
        if dependencies
        else []
    )
    carriers: list[Config] = []
    for seed in candidates:
        if not carries(seed) or any(
            not same_value(seed.config.get(field, legacy), legacy)
            for field, legacy in legacy_modes
        ):
            continue
        try:
            generation.strict_config_pair(
                Config.from_dict(deepcopy(seed.config) | {key: witness})
            )
        except InvalidConfig:
            continue
        carriers.append(seed)
        if len(carriers) == MAX_COMPILER_COVERAGE_CONFIGS:
            break
    if carriers or own_without_witnesses:
        spec.register_compiler_coverage_group(
            CompilerCoverageGroup(
                mechanism=mechanism,
                version=1,
                key=key,
                # (the field's own order: its default, the legacy mode, first)
                domain=(not witness, witness),
                legacy=not witness,
                witnesses=tuple(CoverageWitness(seed, witness) for seed in carriers),
                dependencies=dependencies,
            )
        )
    return bool(carriers)


def _has_lanes_to_pair(seed: Config) -> bool:
    """Whether ``seed`` asks for the lanes ``cute_pair_lane_math`` pairs:
    vector lanes (a ``cute_vector_widths`` entry above 1) or unrolled ones
    (``cute_lane_unroll``).  A seed that asks for neither carries no witness,
    though a lowering may unroll scalar lanes of its own (a padded persistent
    row on whole warps), and one under ``cute_guarded_lanes`` keeps its lanes
    scalar (the pairing does not run there)."""
    if seed.config.get("cute_guarded_lanes") is True:
        return False
    unroll = seed.config.get("cute_lane_unroll")
    return _has_vector_lanes(seed) or (isinstance(unroll, int) and unroll >= 2)


def register_pair_lane_math_coverage(env: CompileEnvironment) -> None:
    """Cover ``cute_pair_lane_math``, on by default, on the first compiler
    seeds that have vector lanes to pair, with the knob off.

    Each packed operation rounds as its scalar form does (what the compiler
    fuses beside it may change: ``pair_lane_math``), in fewer
    instructions and more registers.  Where the knob is live it pays
    more often than not, and turning it on where a tuned config has it off
    costs little (the one-knob sweeps of the better-benchmark kernels,
    ``benchmarks/cute/autotune_study``), so the seeds, and the config a
    kernel runs untuned, have it on.  The witnesses are the controls,
    measured like any other candidate: the one of a seed the packed lanes
    slow down (a memory-bound kernel losing occupancy to the registers they
    hold) wins over it.  A seed that asks for neither vector lanes nor
    unrolled lanes carries no witness (``_has_lanes_to_pair``).
    """
    spec = env.config_spec
    if not spec.cute_pair_lane_math_sites:
        return

    _register_knob_witnesses(
        env,
        key="cute_pair_lane_math",
        mechanism="cute.pair_lane_math",
        carries=_has_lanes_to_pair,
        witness=False,
    )


def register_idle_blocks_coverage(env: CompileEnvironment) -> None:
    """Cover ``cute_end_idle_blocks``, on by default, on the first compiler
    seeds whose launches take it, with the knob off.

    How many blocks are idle is a matter of the data.  Ending them pays where
    lists are shorter than the tiles allow for: on a GB300 SGLang's prefill
    router, which has tiles over the queries of all eight requests for each of
    them, went from 21.0 to 9.3 us, and FlashLib's scan of 4,096 lists from
    116.4 to 66.3.  A block that has work waits for its list's length first;
    four launches whose lists fill their blocks kept their time within 0.5%.
    The witnesses are for a launch where that wait costs more.
    """
    if env.config_spec.cute_idle_block_sites:
        from ...idle_blocks import may_end_idle_blocks

        _register_knob_witnesses(
            env,
            key="cute_end_idle_blocks",
            mechanism="cute.end_idle_blocks",
            carries=lambda seed: may_end_idle_blocks(seed.config),
            witness=False,
        )


# The lanes a thread takes of an inner tile loop in the twin carriers of
# ``cute_fixed_point_sums``: one group, unrolled.
_FIXED_POINT_GROUP_LANES = 8
# The lanes a thread takes of the tile loop in the packet twin: two groups.
_FIXED_POINT_PACKET_LANES = 2 * _FIXED_POINT_GROUP_LANES
# The lanes of a reduction that a thread unrolls a block in the sweep twin:
# two groups.
_FIXED_POINT_SWEEP_LANES = 2 * _FIXED_POINT_GROUP_LANES


def _fixed_point_packet_twin(
    spec: ConfigSpec,
    grid: set[int],
    widths: object,
    scalar: dict[str, object],
) -> dict[str, object] | None:
    """The packet twin of a scalar carrier of ``cute_fixed_point_sums``
    (``register_fixed_point_sums_coverage``), or None where the seed has
    none: ``widths`` are the seed's ``cute_vector_widths``, ``scalar`` the
    carrier's config.

    The seed's threads load the innermost grid dim that has packets
    ``width`` cells at a time; the twin's CTA is one such packet, a thread
    a cell, and the CTA's other threads go along the one tile loop inside
    the grid, ``_FIXED_POINT_PACKET_LANES`` lanes each a trip.  None where
    no grid dim is loaded in packets, where the kernel has no such tile
    loop or several, where a thread count is left to the lowering, or
    where the packet's cells do not divide the CTA's threads."""
    twin = deepcopy(scalar)
    sizes = twin.get("block_sizes")
    threads = twin.get("num_threads")
    if not (
        "cute_lane_unroll" in spec._flat_fields()
        and isinstance(widths, list)
        and isinstance(sizes, list)
        and isinstance(threads, list)
    ):
        return None
    counts = [
        spec.num_threads.config_get(list(threads), item.block_id, 0)
        for item in spec.block_sizes
    ]
    if not all(isinstance(count, int) and count >= 1 for count in counts):
        return None
    packets = [
        spec.cute_vector_widths.config_get(list(widths), item.block_id, 1)
        if item.block_id in grid
        else 1
        for item in spec.block_sizes
    ]
    cells = [
        index
        for index, width in enumerate(packets)
        if isinstance(width, int) and width > 1
    ]
    tiles = [
        index
        for index, item in enumerate(spec.block_sizes)
        if item.block_id not in grid and sizes[index] > counts[index]
    ]
    if not cells or len(tiles) != 1:
        return None
    cell, tile = cells[-1], tiles[0]
    width = packets[cell]
    others = math.prod(counts) // (counts[cell] * counts[tile])
    along, rest = divmod(math.prod(counts), width * others)
    if along < 1 or rest:
        return None
    sizes[cell] = width
    threads[spec.num_threads.block_id_to_index(spec.block_sizes[cell].block_id)] = width
    threads[spec.num_threads.block_id_to_index(spec.block_sizes[tile].block_id)] = along
    sizes[tile] = along * _FIXED_POINT_PACKET_LANES
    twin["cute_lane_unroll"] = _FIXED_POINT_GROUP_LANES
    return twin


def _fixed_point_sweep_twin(
    spec: ConfigSpec,
    grid: set[int],
    widths: object,
    scalar: dict[str, object],
) -> dict[str, object] | None:
    """The sweep twin of a scalar carrier of ``cute_fixed_point_sums``
    (``register_fixed_point_sums_coverage``), or None where the seed has
    none: ``widths`` are the seed's ``cute_vector_widths``, ``scalar`` the
    carrier's config.

    The twin is the carrier with the seed's packets back and the lanes a
    thread walks of a reduction unrolled ``_FIXED_POINT_SWEEP_LANES`` a
    block.  None where the seed loads no packets (the carrier is that
    seed), where a grid dim's thread count is left to the lowering, or
    where no reduction gives its threads several lanes a trip."""
    twin = deepcopy(scalar)
    threads = twin.get("num_threads")
    trips = twin.get("reduction_loops")
    if not (
        "cute_lane_unroll" in spec._flat_fields()
        and isinstance(widths, list)
        and any(width != 1 for width in widths)
        and isinstance(threads, list)
        and isinstance(trips, list)
    ):
        return None

    def count(block_id: int) -> int:
        along = spec.num_threads.config_get(list(threads), block_id, 0)
        # (0 where the count is left to the lowering)
        return along if isinstance(along, int) else 0

    if any(
        count(item.block_id) < 1 for item in spec.block_sizes if item.block_id in grid
    ):
        return None
    walked = False
    for item in spec.reduction_loops:
        along = count(item.block_id)
        trip = spec.reduction_loops.config_get(list(trips), item.block_id, None)
        if along >= 1 and isinstance(trip, int) and trip >= 2 * along:
            walked = True
    if not walked:
        return None
    twin["cute_vector_widths"] = list(widths)
    twin["cute_lane_unroll"] = _FIXED_POINT_SWEEP_LANES
    return twin


def register_fixed_point_sums_coverage(
    env: CompileEnvironment, device_ir: DeviceIR
) -> None:
    """Cover ``cute_fixed_point_sums`` on the first compiler seeds, each
    thread on one cell of the grid.

    The knob is off by default, so every seed renders as before.  The pass
    takes the fp64 sums a thread keeps in scalar accumulators, a group of
    lanes at a time.  A seed that gives a thread several cells of the grid
    keeps them on vector lanes with an accumulator per lane in a register
    fragment (which the pass leaves alone), or walks them one after the
    other with one load in flight.  So each carrier is a compiler seed with
    ``cute_vector_widths`` of one and, on every grid dim, a tile of as many
    cells as the dim has threads: the same threads, one cell each, the
    lanes they unroll along the reduction one group; a tile loop's sums are
    combined once, after it (``cute_defer_tile_reduce``, where offered).  Its
    witness takes that cell's sums in integers.  A witness is an extra
    candidate, measured like any other: it loses where the fp64 unit is as
    fast as the integer ones.

    A carrier whose reduction has several threads a cell is followed by a
    single twin: the same CTA with those threads moved onto the innermost
    grid dim, one thread a cell.  A thread converts its integer sums to
    fp64 once and the cell's threads fold them in fp64, so a cell on one
    thread takes one conversion and no fold, and a warp's fp64 instructions
    serve 32 cells; the seeds' reductions have 8 to 32 threads a cell, and a
    search does not always walk down to one (a GB300, three cold searches
    of one statistics kernel: two ended on one thread a cell, the later one
    at 10.05 us in its own timer, and one on two threads at 10.78 us
    without having timed the other).

    A carrier whose threads walk several lanes of a tile loop inside the
    grid (a tile of more elements than it has threads) is followed by a twin
    whose tile gives each thread ``_FIXED_POINT_GROUP_LANES`` lanes, all
    unrolled (``cute_lane_unroll``).  The integer sums pay a branch and a
    window test a group of lanes, and a thread's lanes in one unrolled block
    are one group whose index math and masks are the block's, not each
    lane's; a search does not always walk from the seed's tile to that one
    (a GB300: 68 us for the carrier's witness, 31 us for its twin's, and of
    two cold searches of that kernel one ended at 31 us and one at 33 us).

    The first carrier of a seed whose threads load a grid dim in packets,
    around a tile loop, is followed by a packet twin
    (``_fixed_point_packet_twin``), one a kernel.  Such a seed's thread
    takes a packet's cells, so its carrier, a cell a thread, keeps an
    eighth of the seed's cells a CTA (two or four columns of a split column
    reduction's sixteen or thirty-two) on eight times the CTAs.  The twin's
    warp is one packet's cells side by side, each on the threads the CTA has
    left along the tile loop, with two groups of lanes a trip.  On a GB300,
    the row partials of two split BatchNorms over [401408, 144] and
    [524288, 256] bf16, the kernel alone at each witness: 52.9 and 104.1 us
    at the twin's, 64.8 to 680 and 165.7 to 1219 at the other three (and
    60.8 at the twin's layout with one group of lanes a trip, at the
    first).  A search does not always walk there: of three cold searches of
    the first kernel two ended on the twin's layout, at 48.8 and 51.7 us in
    the port's bench, and one on a carrier's, at 58.5.  The twin takes the
    place of the last of the kernel's ``MAX_COMPILER_COVERAGE_CONFIGS``
    carriers.

    In a kernel whose sums follow a sweep that stores
    (``fixed_point_sums_follow_a_store``: a residual add ahead of a
    normalization's moments), the first carrier whose threads walk several
    lanes of a reduction a trip, with a thread count on every grid dim, and
    whose seed loads packets has a sweep twin
    (``_fixed_point_sweep_twin``), one a kernel: the seed's packets back,
    and those lanes unrolled two groups a block.  A carrier's vector widths
    are one because a thread's vector lanes keep an accumulator a lane,
    which the pass leaves alone.  In such a kernel the first sweep loads
    and keeps the elements and the sums run on the kept ones, scalar lanes
    whatever the first sweep loaded: the carrier gives up the packets of
    the stored sweep and of the reload for nothing, and its rolled lanes
    keep the kept elements in local memory.  The twin takes the place of
    the last of the kernel's carriers as well.
    """
    spec = env.config_spec
    key = "cute_fixed_point_sums"
    if not spec.cute_fixed_point_sum_sites or key not in spec._flat_fields():
        return
    grid = {block for blocks in device_ir.grid_block_ids for block in blocks}
    generation = spec.create_config_generation()
    carriers: list[Config] = []
    seen: set[str] = set()
    packet_twin = False
    sweep_twin: Config | None = None
    sweeps = fixed_point_sums_follow_a_store(device_ir)
    for _flat, seed in generation.seed_flat_config_pairs():
        values = deepcopy(seed.config)
        widths = values.get("cute_vector_widths")
        if isinstance(widths, list):
            values["cute_vector_widths"] = [1] * len(widths)
        sizes = values.get("block_sizes")
        threads = values.get("num_threads")
        if not (isinstance(sizes, list) and isinstance(threads, list)):
            # A seed that leaves the threads to the launch: nothing to place.
            continue
        for index, item in enumerate(spec.block_sizes):
            count = spec.num_threads.config_get(list(threads), item.block_id, 0)
            if item.block_id in grid and isinstance(count, int) and count >= 1:
                sizes[index] = count
        if "cute_defer_tile_reduce" in spec._flat_fields():
            # A tile loop's sums combined once, after it: one conversion
            # and one fp64 fold a thread instead of one a tile.
            values["cute_defer_tile_reduce"] = True
        try:
            _scalar_flat, scalar = generation.canonicalize_flat(
                generation.flatten(Config.from_dict(values))
            )
        except InvalidConfig:
            continue
        identity = repr(sorted(scalar.config.items()))
        if identity not in seen:
            seen.add(identity)
            carriers.append(scalar)
        # The packet twin, once a kernel: one of the seed's packets as the
        # CTA's cells, its other threads along the tile loop.
        packet = (
            None
            if packet_twin
            else _fixed_point_packet_twin(spec, grid, widths, scalar.config)
        )
        if packet is not None:
            try:
                _packet_flat, cells = generation.canonicalize_flat(
                    generation.flatten(Config.from_dict(packet))
                )
            except InvalidConfig:
                cells = None
            if cells is not None:
                packet_twin = True
                identity = repr(sorted(cells.config.items()))
                if identity not in seen:
                    seen.add(identity)
                    carriers.append(cells)
        # The sweep twin, once a kernel: the seed's packets back, the lanes
        # of its reduction unrolled.
        sweep = (
            _fixed_point_sweep_twin(spec, grid, widths, scalar.config)
            if sweeps and sweep_twin is None
            else None
        )
        if sweep is not None:
            try:
                _sweep_flat, sweep_twin = generation.canonicalize_flat(
                    generation.flatten(Config.from_dict(sweep))
                )
            except InvalidConfig:
                sweep_twin = None
        # The single twin: the reduction's threads moved onto the grid, one
        # thread a cell of as many cells a CTA as it had threads.
        single = deepcopy(scalar.config)
        single_sizes = single.get("block_sizes")
        single_threads = single.get("num_threads")
        if isinstance(single_sizes, list) and isinstance(single_threads, list):
            factor = 1
            for item in spec.reduction_loops:
                if item.block_id not in spec.num_threads.valid_block_ids():
                    continue
                index = spec.num_threads.block_id_to_index(item.block_id)
                count = single_threads[index] if index < len(single_threads) else 0
                if isinstance(count, int) and count > 1:
                    factor *= count
                    single_threads[index] = 1
            cells = [
                index
                for index, item in enumerate(spec.block_sizes)
                if item.block_id in grid
                and isinstance(
                    spec.num_threads.config_get(list(single_threads), item.block_id, 0),
                    int,
                )
                and spec.num_threads.config_get(list(single_threads), item.block_id, 0)
                >= 1
            ]
            if factor > 1 and cells:
                # The innermost grid dim takes them: its cells are the ones
                # a warp's lanes load side by side.
                index = cells[-1]
                block_id = spec.block_sizes[index].block_id
                single_sizes[index] *= factor
                single_threads[spec.num_threads.block_id_to_index(block_id)] *= factor
                try:
                    _single_flat, alone = generation.canonicalize_flat(
                        generation.flatten(Config.from_dict(single))
                    )
                except InvalidConfig:
                    alone = None
                if alone is not None:
                    identity = repr(sorted(alone.config.items()))
                    if identity not in seen:
                        seen.add(identity)
                        carriers.append(alone)
        # The twin: each thread's lanes of an inner tile loop in one
        # unrolled block.
        twin = deepcopy(scalar.config)
        twin_sizes = twin.get("block_sizes")
        twin_threads = twin.get("num_threads")
        if not (
            "cute_lane_unroll" in spec._flat_fields()
            and isinstance(twin_sizes, list)
            and isinstance(twin_threads, list)
        ):
            continue
        walked = False
        for index, item in enumerate(spec.block_sizes):
            count = spec.num_threads.config_get(list(twin_threads), item.block_id, 0)
            if (
                item.block_id not in grid
                and isinstance(count, int)
                and count >= 1
                and twin_sizes[index] > count
            ):
                twin_sizes[index] = count * _FIXED_POINT_GROUP_LANES
                walked = True
        if not walked:
            continue
        twin["cute_lane_unroll"] = _FIXED_POINT_GROUP_LANES
        try:
            _twin_flat, block = generation.canonicalize_flat(
                generation.flatten(Config.from_dict(twin))
            )
        except InvalidConfig:
            continue
        identity = repr(sorted(block.config.items()))
        if identity not in seen:
            seen.add(identity)
            carriers.append(block)
    if sweep_twin is not None:
        identity = repr(sorted(sweep_twin.config.items()))
        if identity not in seen:
            # (in the place of the last carrier that takes a witness)
            carriers.insert(
                min(len(carriers), MAX_COMPILER_COVERAGE_CONFIGS - 1), sweep_twin
            )
    # The carriers set ``cute_defer_tile_reduce`` where the kernel offers it.
    # Where that knob has a coverage group of its own, a carrier that holds
    # another mode of it than its default is no carrier
    # (``append_compiler_coverage``) unless this group names the mode as a
    # dependency, which takes that group ahead of this one.
    deferred = next(
        (
            group
            for group in spec.compiler_coverage_groups
            if group.key == "cute_defer_tile_reduce"
        ),
        None,
    )
    _register_knob_witnesses(
        env,
        key=key,
        mechanism="cute.fixed_point_sums",
        candidates=carriers,
        dependencies=()
        if deferred is None
        else (CoverageDependency(deferred.mechanism, deferred.key, True),),
    )


def register_compensated_sums_coverage(env: CompileEnvironment) -> None:
    """Cover ``cute_compensated_sums`` on the first compiler seeds.

    The knob is off by default, so every seed renders as before.  The pass
    takes the fp64 sums of fp32 terms that a thread keeps in scalar
    accumulators through a loop, in three fp32 registers each, whatever the
    lanes the thread walks a trip, so every seed with such a loop carries a
    witness.  A witness is an extra candidate, measured like any other: it
    loses where the fp64 unit takes two instructions a term in less time
    than the fp32 units take thirteen.
    """
    if not env.config_spec.cute_compensated_sum_sites:
        return
    _register_knob_witnesses(
        env, key="cute_compensated_sums", mechanism="cute.compensated_sums"
    )


def register_unswitch_selects_coverage(env: CompileEnvironment) -> None:
    """Cover ``cute_unswitch_selects`` on the first compiler seeds.

    The knob is off by default, so every seed renders as before.  The pass
    copies a loop under a condition the loop does not change, whatever the
    lanes a thread walks a trip, so every seed of a kernel with such a
    select carries a witness.  A witness is an extra candidate, measured
    like any other, and the seed's own code where the pass takes no loop (a
    loop that holds a cross-thread reduce keeps its form).
    """
    if not env.config_spec.cute_invariant_select_sites:
        return
    _register_knob_witnesses(
        env, key="cute_unswitch_selects", mechanism="cute.unswitch_selects"
    )


def register_realign_reduction_rows_coverage(env: CompileEnvironment) -> None:
    """Cover ``cute_realign_reduction_rows`` on the first compiler seeds
    that roll a reduction along rows that can start off a 16-byte packet
    boundary (``cute_off_grid_reduction_row_blocks``).

    The knob is off by default, so every seed renders as before.  A witness
    runs the rolled row loop on the packets' grid of its row: whole packets
    where the seed's lanes load single elements, the same elements through
    the same arithmetic, an extra candidate measured like any other.

    The shifted loop needs lanes of the vector width, which a rolled
    reduction's lanes take only where the width divides a thread's elements
    of a chunk (``looped_reduction_lanes``).  A seed of such a kernel rarely
    asks for that: without the shift its rows load no packet, whatever the
    lanes.  So a carrier is the seed with each such chunk at one vector a
    thread (its threads times the width it asks for), where the seed's own
    chunk gives its lanes no width.  A seed that asks for no width along
    such a row carries no witness: its lanes are single elements with the
    knob as well, and the witness would render the seed's own code.

    The group is registered where no seed carries a witness too.  A group
    owns its field, so the random initial population keeps the knob off, as
    before the knob existed; the search flips it from the seeds.
    """
    spec = env.config_spec
    key = "cute_realign_reduction_rows"
    blocks = spec.cute_off_grid_reduction_row_blocks
    if key not in spec._flat_fields():
        return
    seeds = _carrier_seeds(
        env,
        [
            seed
            for _flat, seed in spec.create_config_generation().seed_flat_config_pairs()
        ],
    )

    def carrier(seed: Config) -> Config | None:
        """``seed`` with every rolled chunk along off-grid rows at one
        vector a thread; None where no such row's lanes take a width."""
        loops = seed.config.get("reduction_loops")
        widths = seed.config.get("cute_vector_widths")
        if not isinstance(loops, list):
            return None
        loops = list(loops)
        widths = list(widths) if isinstance(widths, list) else None
        shifted = False
        for plan in _cute_reduction_plans(spec, seed.config):
            if plan.block_id not in blocks:
                continue
            slot = spec.reduction_loops.block_id_to_index(plan.block_id)
            if loops[slot] is None:
                continue
            if plan.rolled_width > 1:
                shifted = True
                continue
            width = (
                spec.cute_vector_widths.config_get(widths, plan.block_id, 1)
                if widths is not None
                else 1
            )
            if width <= 1:
                continue
            shifted = True
            loops[slot] = plan.threads * width
        if not shifted:
            return None
        return Config.from_dict(deepcopy(seed.config) | {"reduction_loops": loops})

    candidates: list[Config] = []
    for seed in seeds:
        candidate = carrier(seed)
        if candidate is not None and candidate not in candidates:
            candidates.append(candidate)
    _register_knob_witnesses(
        env,
        key=key,
        mechanism="cute.realign_reduction_rows",
        carries=lambda seed: seed.config.get(key) is not True,
        candidates=candidates,
        own_without_witnesses=True,
    )


def register_owner_epilogue_coverage(env: CompileEnvironment) -> None:
    """Cover ``cute_owner_epilogue`` on the first compiler seeds whose
    thread block may span more than one warp.

    The knob is off by default, so every seed renders as before.  The pass
    puts the statements behind a fold across a thread group of several
    warps under the fold's owner test, so that the warps without an owner
    lane skip them: a seed whose block is one warp has no such warp, and
    its witness would render as its carrier.  (So does the witness of a
    larger block whose folds stay within a warp.)  A witness is an extra
    candidate, measured like any other.
    """
    spec = env.config_spec
    if not spec.cute_owner_epilogue_sites:
        return

    def carries(seed: Config) -> bool:
        threads = seed.config.get("num_threads")
        if not isinstance(threads, list):
            return False
        counts = [count for count in threads if isinstance(count, int)]
        # 0 leaves an axis's thread count to the lowering.
        return 0 in counts or math.prod(counts) > 32

    _register_knob_witnesses(
        env, key="cute_owner_epilogue", mechanism="cute.owner_epilogue", carries=carries
    )


def register_fixed_point_fold_coverage(env: CompileEnvironment) -> None:
    """Cover ``cute_fixed_point_fold`` on the carriers of
    ``cute_fixed_point_sums``, with their sums in integers.

    The knob is off by default, and it acts on the limb sums alone, so its
    carriers are that group's with its knob on (a dependency: the random
    configs of the initial population keep the fold off, and a search
    reaches it by its steps from a config that has the sums).  The pass
    folds the limb sums of a cell's warps in integers, so a carrier whose
    cells are no whole warps (the twins of that group, on one thread a cell)
    or whose sums are of 16-bit elements has nothing to fold and its witness
    renders as its carrier; the others pay a conversion and two fp64
    butterflies a warp without it.  A witness is an extra candidate,
    measured like any other.
    """
    spec = env.config_spec
    key = "cute_fixed_point_fold"
    if key not in spec._flat_fields():
        return
    sums = next(
        (
            group
            for group in spec.compiler_coverage_groups
            if group.key == "cute_fixed_point_sums"
        ),
        None,
    )
    if sums is None:
        return
    _register_knob_witnesses(
        env,
        key=key,
        mechanism="cute.fixed_point_fold",
        candidates=dedupe_configs(
            [
                Config.from_dict(deepcopy(witness.carrier.config) | {sums.key: True})
                for witness in sums.witnesses
            ]
        ),
        dependencies=(
            CoverageDependency(sums.mechanism, sums.key, True),
            *sums.dependencies,
        ),
    )


def register_unrolled_lane_packets_coverage(env: CompileEnvironment) -> None:
    """Cover ``cute_unrolled_lane_packets`` on the first carriers whose lanes
    the lane unroll issues first, each thread on a run of neighbours.

    The knob is off by default, so every seed renders as before.  The pass
    packs the element loads of a load phase of ``cute_lane_unroll`` where a
    thread's lanes lie one element apart, so a carrier names an unroll above
    one and ``blocked`` lanes on every tile (strided lanes lie a thread
    count apart); a witness whose lanes are still no neighbours in memory (a
    tile along a dim that is not the tensor's contiguous one) renders as
    its carrier.  The carriers are those of ``cute_fixed_point_sums`` with
    their sums in integers where that knob has them (its twin gives a
    thread one unrolled block of lanes, the layout the integer sums are fast
    in, and the packets are timed where the search will use them), and the
    compiler seeds otherwise.  A witness is an extra candidate, measured
    like any other.  A seed that holds the knob itself
    (``CuteGatheredSweepHeuristic``'s) carries none: a carrier holds every
    covered knob at its default (``append_compiler_coverage``), and the seed
    is timed with the knob on as it is.  Without a carrier the group is
    registered all the same: the knob does nothing in a config that unrolls
    no lanes, so the random configs of the initial population keep it off,
    and the search flips it from a row that unrolls.  A search has such
    rows where a witness or a seed unrolls or the kernel's structure opens
    ``cute_lane_unroll`` to it (``cute_flat_fields``: a pointwise kernel
    with such a load and a kernel that reduces beside a gathered store
    among them); where the search holds the unroll at one, the knob acts
    in a config that names the unroll itself.
    """
    spec = env.config_spec
    key = "cute_unrolled_lane_packets"
    if key not in spec._flat_fields():
        return

    def unrolls(seed: Config) -> bool:
        unroll = seed.config.get("cute_lane_unroll", 1)
        return isinstance(unroll, int) and unroll > 1

    def blocked(seed: Config, **knobs: object) -> Config:
        values = deepcopy(seed.config) | knobs
        layouts = values.get("cute_lane_layouts")
        if isinstance(layouts, list):
            values["cute_lane_layouts"] = ["blocked"] * len(layouts)
        return Config.from_dict(values)

    sums = next(
        (
            group
            for group in spec.compiler_coverage_groups
            if group.key == "cute_fixed_point_sums"
        ),
        None,
    )
    if sums is not None:
        candidates = dedupe_configs(
            [
                blocked(witness.carrier, **{sums.key: True})
                for witness in sums.witnesses
                if unrolls(witness.carrier)
            ]
        )
        if candidates and _register_knob_witnesses(
            env,
            key=key,
            mechanism="cute.unrolled_lane_packets",
            candidates=candidates,
            dependencies=(
                CoverageDependency(sums.mechanism, sums.key, True),
                *sums.dependencies,
            ),
        ):
            return
    generation = spec.create_config_generation()
    seeds = _carrier_seeds(
        env, [seed for _flat, seed in generation.seed_flat_config_pairs()]
    )
    _register_knob_witnesses(
        env,
        key=key,
        mechanism="cute.unrolled_lane_packets",
        carries=lambda seed: seed.config.get(key) is not True,
        candidates=dedupe_configs([blocked(seed) for seed in seeds if unrolls(seed)]),
        own_without_witnesses=True,
    )


def register_lane_quotients_coverage(env: CompileEnvironment) -> None:
    """Cover ``cute_lane_quotients`` on the first compiler seeds that fold
    every reduction across a thread group of one warp.

    The knob is off by default, so every seed renders as before.  The pass
    pairs two fp64 quotients of sums that a thread group folded with warp
    shuffles: the group's lanes then hold the same sums, and its two halves
    can divide different operands.  A seed with one thread a reduction has
    no second lane, and one whose group is larger than a warp folds through
    shared memory, which the pass does not read; neither carries a witness.
    (A group of fewer threads that are no run of lanes folds that way too:
    its witness renders as its carrier.)  A witness is an extra candidate,
    measured like any other: it loses where a division's fp64 instructions
    cost less than the shuffle and selects that replace them.
    """
    spec = env.config_spec
    if not spec.cute_lane_quotient_sites:
        return
    reductions = [item.block_id for item in spec.reduction_loops]

    def carries(seed: Config) -> bool:
        threads = seed.config.get("num_threads")
        if not isinstance(threads, list) or not reductions:
            return False
        counts = [
            spec.num_threads.config_get(list(threads), block_id, 0)
            for block_id in reductions
        ]
        return all(isinstance(count, int) and 2 <= count <= 32 for count in counts)

    _register_knob_witnesses(
        env, key="cute_lane_quotients", mechanism="cute.lane_quotients", carries=carries
    )


def register_uniform_lane_compares_coverage(env: CompileEnvironment) -> None:
    """Cover ``cute_uniform_lane_compares`` on the first compiler seeds that
    have vector lanes.

    The knob is off by default, so every seed renders as before.  A witness
    compares each vector's lane base once where a lane index meets a bound
    that is a multiple of the vector width; its only numeric effect is FMA
    contraction where per-lane selects kept products unfused.  It is an
    extra candidate, measured like any other.  A seed whose lanes are all
    one wide (``cute_vector_widths`` of 1) has no vector loop to compare in,
    and one that sets the knob itself (the de-linearized row reduction's)
    needs no witness.
    """
    spec = env.config_spec
    if spec.matmul_facts or len(spec.cute_lane_layouts) == 0:
        return

    def carries(seed: Config) -> bool:
        knob = seed.config.get("cute_uniform_lane_compares")
        return knob is not True and _has_vector_lanes(seed)

    _register_knob_witnesses(
        env,
        key="cute_uniform_lane_compares",
        mechanism="cute.uniform_lane_compares",
        carries=carries,
    )


def register_guarded_lanes_coverage(env: CompileEnvironment) -> None:
    """Cover ``cute_guarded_lanes`` and ``cute_fmnmx_extrema`` on the first
    compiler seeds that do not set them and that they change.

    Both knobs are off by default, so every seed renders as before; each
    witness is an extra candidate, measured like any other.  Under
    ``cute_fmnmx_extrema`` a seed's fp32 maxima and minima are single
    instructions, whatever its tiles.  Under ``cute_guarded_lanes`` a seed's
    lanes run under their stores' guard, so a carrier has a store to guard:
    a tile that does not divide its extent (a seed whose tiles all divide
    theirs masks nothing, and most such seeds render the same code with the
    knob; the search still samples it there).  Whether the knob changes a
    carrier's code beyond that is decided load by load in the lowering (a
    packet that loads predicated, a bound the tile masks imply, a store
    whose guard is known ahead of its lanes), not by the seed's shape: a
    witness that renders its carrier's code is a source alias, which the
    search drops once it is rendered, ahead of the DSL compile and the
    timing.  The N-D packet tile seeds set both knobs themselves
    (``CutePointwiseVecHeuristic._packet_tile_seeds``) and need no witness.
    Neither knob is offered to a kernel without its sites
    (``cute_flat_fields``), where nothing is registered.
    """
    spec = env.config_spec
    blocks = [block.block_id for block in spec.block_sizes]

    def has_partial_tile(seed: Config) -> bool:
        return any(
            isinstance(extent, int) and isinstance(tile, int) and extent % tile != 0
            for extent, tile, _threads, _width in _block_layouts(env, seed, blocks)
        )

    def has_uniform_partial_vector_tile(seed: Config) -> bool:
        return any(
            isinstance(extent, int)
            and isinstance(tile, int)
            and isinstance(width, int)
            and width >= 2
            and extent % tile != 0
            and extent % width == 0
            for extent, tile, _threads, width in _block_layouts(env, seed, blocks)
        )

    # On vectorized partial tiles whose extent is a multiple of the vector width
    # (e.g. N=768 with tile=1024, vw=8), cute_guarded_lanes can only guard the
    # lane body once cute_uniform_lane_compares folds the vector mask to one
    # scalar boolean; neither knob alone moves off the unguarded plateau.
    uniform = next(
        (
            group
            for group in spec.compiler_coverage_groups
            if group.key == "cute_uniform_lane_compares"
        ),
        None,
    )
    uniform_registered = False
    if uniform is not None:
        seeds = _carrier_seeds(
            env,
            [
                seed
                for _flat, seed in spec.create_config_generation().seed_flat_config_pairs()
            ],
        )
        uniform_candidates = [
            Config.from_dict(deepcopy(seed.config) | {uniform.key: True})
            for seed in seeds
            if seed.config.get("cute_guarded_lanes") is not True
            and has_uniform_partial_vector_tile(seed)
        ]
        if uniform_candidates:
            uniform_registered = _register_knob_witnesses(
                env,
                key="cute_guarded_lanes",
                mechanism="cute.guarded_lanes",
                candidates=uniform_candidates,
                dependencies=(
                    CoverageDependency(uniform.mechanism, uniform.key, True),
                ),
            )
    if not uniform_registered:
        _register_knob_witnesses(
            env,
            key="cute_guarded_lanes",
            mechanism="cute.guarded_lanes",
            carries=lambda seed: (
                seed.config.get("cute_guarded_lanes") is not True
                and has_partial_tile(seed)
            ),
        )
    _register_knob_witnesses(
        env,
        key="cute_fmnmx_extrema",
        mechanism="cute.fmnmx_extrema",
        carries=lambda seed: seed.config.get("cute_fmnmx_extrema") is not True,
    )


def register_indexed_packets_coverage(env: CompileEnvironment) -> None:
    """Cover ``cute_indexed_packets`` on the first compiler seeds that have
    vector lanes.

    The knob is off by default, so every seed renders as before.  It acts on
    kernels with vector lanes, and a load becomes a packet only where its
    index and mask are proven one's at the seed's widths: a witness that
    renders its carrier's code is a source alias, which the search drops
    ahead of the timing.  Not offered to a kernel without such a load
    (``cute_flat_fields``), where nothing is registered.
    """
    key = "cute_indexed_packets"
    _register_knob_witnesses(
        env,
        key=key,
        mechanism="cute.indexed_packets",
        carries=lambda seed: (
            seed.config.get(key) is not True and _has_vector_lanes(seed)
        ),
    )


def register_predicated_element_loads_coverage(env: CompileEnvironment) -> None:
    """Cover ``cute_predicated_element_loads``: by the compiler seeds that
    set it, or else on the first seeds that do not.

    The knob is off by default, so every seed renders as before.  On a
    pointwise kernel it is offered where a load under an ``extra_mask``
    gathers single elements along its tensor's last dim at every config
    (``predicated_element_loads_offered``), so whatever a seed's tiles, the
    knob loads those elements predicated and changes its code (but for a
    seed whose masked loads all carry a cache policy and take no fill, and
    from whose masks the knob drops no bound: ``hint_element_loads``
    predicates those with or without the knob.  Where such a load's mask
    states its gather's bound and ``cute_guarded_lanes`` has not left that
    term out already, the knob does, so the witness is code of its own).
    On a reduction kernel it is offered for the taps of a window
    (``cute_window_tap_sites``), which are masked where their tile pads, and
    where ``cute_early_sweep_loads`` is offered for loads through a gathered
    or computed coordinate (``cute_guarded_lane_sites``): a witness at a
    seed whose tiles divide every extent renders the seed's code, an extra
    candidate that the search times once.

    The N-D gather tile seeds set the knob themselves
    (``CutePointwiseVecHeuristic._gather_tile_seed_configs``), at tiles
    where the masked taps are a thread's whole cost.  Where a kernel has
    them the group takes no witness: the tile family's own seeds of such a
    kernel walk whole rows per thread and read several times slower than
    the gather tiles (22.6 against 9.5 us on the padded max pooling the
    seeds were measured on), so a witness there would time the knob where
    it cannot win.  The group still owns the knob, which keeps it off in
    the random part of the initial population; the search flips it from the
    seeds.  A kernel offered the knob without gather tiles (a direct load of
    the row beside the gather) gets a witness on each of its first seeds,
    an extra candidate measured like any other.  Not offered to a kernel
    without such a load (``cute_flat_fields``), where nothing is
    registered.
    """
    key = "cute_predicated_element_loads"
    spec = env.config_spec
    if key not in spec._flat_fields():
        return
    # The canonical seeds, once: to see whether one carries the knob, and
    # as the witnesses' candidates (the helper's default would canonicalize
    # them a second time).
    seeds = _carrier_seeds(
        env,
        [
            seed
            for _flat, seed in spec.create_config_generation().seed_flat_config_pairs()
        ],
    )
    seeded = any(seed.config.get(key) is True for seed in seeds)
    _register_knob_witnesses(
        env,
        key=key,
        mechanism="cute.predicated_element_loads",
        candidates=[] if seeded else seeds,
        own_without_witnesses=seeded,
    )


def register_coverage_groups(env: CompileEnvironment, device_ir: DeviceIR) -> None:
    """Declare independent coverage after every ordinary field is finalized.

    Sampling and explicit-override policy belong to the generic autotuner.
    Keep declarations present when automatic heuristics are disabled.
    """
    register_cluster_coverage(env, device_ir)
    register_epilogue_fanout_coverage(env, device_ir)
    register_aux_fragment_hoist_coverage(env, device_ir)
    register_epi_warp_groups_coverage(env, device_ir)
    register_l2_row_swizzle_coverage(env, device_ir)
    register_materialized_pdl_coverage(env, device_ir)
    register_ragged_k_coverage(env, device_ir)
    configs = grouped_full_coverage_configs(env, device_ir)
    deep_configs = grouped_full_coverage_configs(env, device_ir, block_k=128)
    if not configs:
        configs, deep_configs = deep_configs, []
    if configs:
        witnesses = [
            CoverageWitness(configs[0], "off"),
            CoverageWitness(configs[0], "fixed_tma_dense"),
        ]
        if deep_configs:
            # Append one independently validated dense pipeline. Its ordinary
            # carrier is checked by strict admission without adding a duplicate
            # control seed or changing any existing initial-population row.
            witnesses.append(CoverageWitness(deep_configs[0], "fixed_tma_dense"))
        witnesses.append(
            CoverageWitness(
                deep_configs[0] if deep_configs else configs[0],
                "fixed_tma_dense_local",
            )
        )
        env.config_spec.register_compiler_coverage_group(
            CompilerCoverageGroup(
                mechanism="cute.grouped_full_coverage",
                version=2,
                key="tcgen05_grouped_full_coverage",
                domain=("off", "fixed_tma_dense", "fixed_tma_dense_local"),
                legacy="off",
                witnesses=tuple(witnesses),
            )
        )
    row_union = grouped_row_union_carrier(env, device_ir)
    row_union_cluster4 = grouped_row_union_cluster4_carrier(env, device_ir)
    row_union_paired = grouped_row_union_paired_clc_carrier(env, device_ir)
    if row_union is not None:
        env.config_spec.register_compiler_coverage_group(
            CompilerCoverageGroup(
                mechanism="cute.grouped_dense_row_union",
                version=1,
                key=GROUPED_ROW_UNION_KEY,
                domain=(False, True),
                legacy=False,
                witnesses=(CoverageWitness(row_union, True),),
            )
        )
        if env.config_spec._cute_tcgen05_config.grouped_row_union_multi_resident_supported:
            carrier = Config.from_dict(
                deepcopy(row_union.config) | {GROUPED_ROW_UNION_KEY: True}
            )
            env.config_spec.register_compiler_coverage_group(
                CompilerCoverageGroup(
                    mechanism="cute.grouped_resident_ctas",
                    version=1,
                    key=GROUPED_RESIDENT_CTAS_KEY,
                    domain=(1, 2),
                    legacy=1,
                    witnesses=(CoverageWitness(carrier, 2),),
                    dependencies=(
                        CoverageDependency(
                            "cute.grouped_dense_row_union", GROUPED_ROW_UNION_KEY, True
                        ),
                    ),
                )
            )
    physical_carriers = [
        (name, carrier)
        for name, carrier in (
            (TRANSPOSED_SCHEDULE, row_union_cluster4),
            (PAIRED_CLC_SCHEDULE, row_union_paired),
        )
        if carrier is not None
    ]
    if physical_carriers:
        witnesses = []
        for name, carrier in physical_carriers:
            schedule_carrier = Config.from_dict(dict(carrier.config))
            schedule_carrier.config.pop(GROUPED_ROW_UNION_SCHEDULE_KEY)
            witnesses.append(CoverageWitness(schedule_carrier, name))
        env.config_spec.register_compiler_coverage_group(
            CompilerCoverageGroup(
                mechanism="cute.grouped_row_union_schedule",
                version=1,
                key=GROUPED_ROW_UNION_SCHEDULE_KEY,
                domain=(LEGACY_SCHEDULE, *(name for name, _ in physical_carriers)),
                legacy=LEGACY_SCHEDULE,
                witnesses=tuple(witnesses),
                dependencies=(
                    CoverageDependency(
                        "cute.grouped_dense_row_union", GROUPED_ROW_UNION_KEY, True
                    ),
                ),
            )
        )
    if row_union_paired is not None:
        env.config_spec.register_compiler_coverage_group(
            CompilerCoverageGroup(
                mechanism="cute.ab_startup_prefill",
                version=1,
                key=STARTUP_PREFILL_KEY,
                domain=(False, True),
                legacy=False,
                witnesses=(CoverageWitness(row_union_paired, True),),
                dependencies=(
                    CoverageDependency(
                        "cute.grouped_dense_row_union", GROUPED_ROW_UNION_KEY, True
                    ),
                    CoverageDependency(
                        "cute.grouped_row_union_schedule",
                        GROUPED_ROW_UNION_SCHEDULE_KEY,
                        PAIRED_CLC_SCHEDULE,
                    ),
                ),
            )
        )
    register_matmul_min_blocks_coverage(env, device_ir)
    register_pair_lane_math_coverage(env)
    register_idle_blocks_coverage(env)
    # The carriers of the fixed-point sums set ``cute_defer_tile_reduce``
    # where the kernel carries a tile sum, and name that knob's group as
    # their dependency: an earlier group, so theirs follows it further down
    # then.  Elsewhere the groups keep this place, and the later groups the
    # rows their populations had.
    sums_follow_deferred = bool(
        env.config_spec.cute_fixed_point_sum_sites
        and env.config_spec.cute_carried_tile_sum_blocks
    )
    if not sums_follow_deferred:
        register_fixed_point_sums_coverage(env, device_ir)
        register_fixed_point_fold_coverage(env)
    register_compensated_sums_coverage(env)
    register_unswitch_selects_coverage(env)
    register_realign_reduction_rows_coverage(env)
    if not sums_follow_deferred:
        register_unrolled_lane_packets_coverage(env)
    register_lane_quotients_coverage(env)
    register_owner_epilogue_coverage(env)
    register_uniform_lane_compares_coverage(env)
    if env.config_spec.cute_share_invariant_operand_fires is None:
        # Automatic seeds are off: the shape's layout, its bytes and the
        # pass's declines still decide whether the knob changes code
        # (``ConfigSpec.cute_share_invariant_operand_fires``).
        record_share_invariant_operand_fires(env, device_ir)
    serial_output = CuteResidentReductionHeuristic.serial_output_carrier(env, device_ir)
    if serial_output is not None:
        # Both groups own their knob also where no seed shows it: the random configs that
        # a search starts from keep its default then.  A packed output, say, compiles in
        # no config of a row that does not end in a product.
        modes = CuteResidentReductionHeuristic.serial_output_modes(env, device_ir)
        env.config_spec.register_compiler_coverage_group(
            CompilerCoverageGroup(
                mechanism="cute.resident_row_consumption",
                version=1,
                key="cute_reduction_row_schedule",
                domain=("batched", "serial", "serial_deferred"),
                legacy="batched",
                witnesses=tuple(
                    CoverageWitness(serial_output, mode)
                    for mode, packed in modes
                    if not packed
                ),
            )
        )
        deferred = Config.from_dict(
            deepcopy(serial_output.config)
            | {"cute_reduction_row_schedule": "serial_deferred"}
        )
        env.config_spec.register_compiler_coverage_group(
            CompilerCoverageGroup(
                mechanism="cute.resident_terminal_product",
                version=1,
                key="cute_reduction_pack_output",
                domain=(False, True),
                legacy=False,
                witnesses=tuple(
                    CoverageWitness(deferred, True) for _mode, packed in modes if packed
                ),
                dependencies=(
                    CoverageDependency(
                        "cute.resident_row_consumption",
                        "cute_reduction_row_schedule",
                        "serial_deferred",
                    ),
                ),
            )
        )
    register_row_resident_coverage(env, device_ir)
    register_packed_operand_coverage(env, device_ir)
    carriers = env.config_spec.compiler_seed_configs
    if not carriers:
        # Declarations remain available when automatic seed use is disabled.
        # Reuse the same typed layout proof without promoting a default/seed.
        carriers = CuteCollectiveMatmulHeuristic.get_seed_configs(env, device_ir)
    for seed in carriers:
        if (
            seed.config.get("cute_collective_mma", False)
            and seed.config.get("cute_collective_compute", "warp") == "warp"
            and not seed.config.get("cute_collective_static_layouts", False)
        ):
            env.config_spec.register_compiler_coverage_group(
                CompilerCoverageGroup(
                    mechanism="cute.collective_static_layouts",
                    version=1,
                    key="cute_collective_static_layouts",
                    domain=(False, True),
                    legacy=False,
                    witnesses=(CoverageWitness(seed, True),),
                )
            )
            break
    resource_carrier = fragment_resource_carrier(env, device_ir)
    register_fragment_scan_coverage(env, device_ir, resource_carrier=resource_carrier)
    register_fragment_reduction_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_fp32_dot_coverage(env, device_ir, supplemental_carrier=resource_carrier)
    # The tile-staging knobs lead the deferred tier: their witnesses precede
    # every other fragment group's rows, so the populations the older groups'
    # prefix contracts compare keep their relative order.
    register_fragment_padded_rows_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_fragment_unrolled_loops_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_fragment_vector_io_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_fragment_batched_loads_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_fragment_split_k_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_fragment_mma_rows_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_fragment_slab_loads_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_fragment_threads_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_fragment_row_carry_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_fragment_register_loads_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_fragment_warp_results_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_fragment_private_scalar_loops_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_fragment_producer_cache_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_fragment_warp_scan_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_fragment_atomic_aggregation_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_topk_coarse_keys_coverage(env)
    register_topk_key_recovery_coverage(env)
    register_fragment_topk_network_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_fragment_cta_topk_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_fragment_local_atomic_registers_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    if not env.config_spec.cute_fragment_register_snapshot_while_root_ids:
        register_fragment_register_snapshots_coverage(
            env, device_ir, resource_carrier=resource_carrier
        )
    register_fragment_published_scalars_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_fragment_skip_zero_atomics_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_fragment_atomic_consumer_fusion_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_integer_loop_reduction_coverage(env, device_ir)
    register_fragment_integer_atomic_epochs_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_fragment_packet_loads_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_fragment_register_producers_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_fragment_bounded_gather_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    if env.config_spec.cute_fragment_register_snapshot_while_root_ids:
        # This new capture case depends on the existing uniform-while owner.
        # Preserve the registration order of all pre-existing snapshot roots.
        register_fragment_register_snapshots_coverage(
            env, device_ir, resource_carrier=resource_carrier
        )
    register_gather_warp_scan_coverage(env, device_ir)
    register_fragment_atomic_consumer_fusion_coverage(
        env, device_ir, resource_carrier=resource_carrier, extended_only=True
    )
    register_fragment_pure_producer_regions_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_fragment_scan_exports_coverage(env, device_ir)
    register_fragment_warp_producer_regions_coverage(env, device_ir)
    register_fragment_half_mma_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_radix_selection_coverage(env, device_ir)

    register_mxfp8_epilogue_coverage(env)
    register_bool_byte_packets_coverage(env)
    # Before the tail peel's: its witnesses of sunk nests ride on these.
    register_defer_tile_reduce_coverage(env)
    if sums_follow_deferred:
        # Behind the deferred combine's, which their carriers set.
        register_fixed_point_sums_coverage(env, device_ir)
        register_fixed_point_fold_coverage(env)
        register_unrolled_lane_packets_coverage(env)
    register_tail_peel_coverage(env)
    register_guarded_lanes_coverage(env)
    register_indexed_packets_coverage(env)
    register_predicated_element_loads_coverage(env)
    register_early_sweep_loads_coverage(env)
    register_cached_gathers_coverage(env)
    register_store_packet_tiers_coverage(env)
    register_accumulate_stores_coverage(env)
    register_fragment_register_lanes_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_fragment_register_warp_sums_coverage(
        env, device_ir, resource_carrier=resource_carrier
    )
    register_realign_packet_loads_coverage(env)
    register_merged_flat_packets_coverage(env)


def register_early_sweep_loads_coverage(env: CompileEnvironment) -> None:
    """Cover ``cute_early_sweep_loads`` with a knob-on witness on the
    compiler seeds whose rows the register cache holds.

    The knob is off by default, so every seed renders as before.  It is
    offered where a reduction kernel loads an operand none of its
    reductions reads (``early_sweep_loads_offered``).  The copies it puts in
    the first sweep are cached only where that sweep's values stay in
    registers (a persistent row, ``reduction_loops`` None, with
    ``"register"`` or ``"register_prefetch"`` reloads), and they overlap the
    reductions' loads only where the lane loop's loads issue ahead of their
    uses (``cute_lane_unroll``), predicated where the row pads
    (``cute_predicated_element_loads``, where offered).  So a witness rides
    on such a seed with those two knobs set as well: a residual BatchNorm
    over [96, 160, 7, 7] bf16 rows on H100 took 6.77 us looped, 10.6 us at a
    256-thread register row with or without the copies, 8.22 us at that row
    with its lanes unrolled, 4.86 us with the copies too and 4.72 us with
    the predicated loads as well (4.82 and 4.22 us on GB300 against stock
    Inductor's 4.54).  The other seeds follow as they are, where a witness
    renders the seed's code if the cache does not take the copy, an extra
    candidate the search times once.  Where
    ``register_predicated_element_loads_coverage`` owns the predicated loads,
    the group declares them on as a dependency and every carrier sets them.
    Not offered to a kernel without such a load (``cute_flat_fields``),
    where nothing is registered.
    """
    key = "cute_early_sweep_loads"
    spec = env.config_spec
    flat = spec._flat_fields()
    if key not in flat:
        return
    seeds = _carrier_seeds(
        env,
        [
            seed
            for _flat, seed in spec.create_config_generation().seed_flat_config_pairs()
        ],
    )

    def holds_row(seed: Config) -> bool:
        loops = seed.config.get("reduction_loops") or []
        reloads = seed.config.get("cute_reduction_reloads") or []
        assert isinstance(loops, list) and isinstance(reloads, list)
        return all(loop is None for loop in loops) and any(
            mode in ("register", "register_prefetch") for mode in reloads
        )

    # Where register_predicated_element_loads_coverage() owns the predicated
    # loads, a carrier holds another mode of them only as a declared
    # dependency, which every carrier of the group then matches.
    predicated = "cute_predicated_element_loads"
    owned = any(group.key == predicated for group in spec.compiler_coverage_groups)
    dependencies = (
        (CoverageDependency("cute.predicated_element_loads", predicated, True),)
        if owned
        else ()
    )

    def carrier(seed: Config) -> Config:
        extra: dict[str, object] = {}
        row = holds_row(seed)
        if (
            row
            and "cute_lane_unroll" in flat
            and seed.config.get("cute_lane_unroll", 1) == 1
        ):
            extra["cute_lane_unroll"] = max(_CUTE_LANE_UNROLL_CHOICES)
        if predicated in flat and (row or owned):
            extra[predicated] = True
        return Config.from_dict(deepcopy(seed.config) | extra)

    _register_knob_witnesses(
        env,
        key=key,
        mechanism="cute.early_sweep_loads",
        carries=lambda seed: seed.config.get(key) is not True,
        candidates=[carrier(seed) for seed in seeds if holds_row(seed)]
        + [carrier(seed) for seed in seeds if not holds_row(seed)],
        dependencies=dependencies,
    )


def register_cached_gathers_coverage(env: CompileEnvironment) -> None:
    """Cover ``cute_cached_gathers`` with a knob-on witness on the compiler
    seeds, rolled register rows first.

    The knob is off by default, so every seed renders as before.  It is
    offered where a reduction kernel loads through a value it loads
    (``cached_gathers_offered``).  The fuser caches a gather where a sweep's
    loads are held in registers for the later sweeps (``"register"``,
    ``"register_prefetch"`` or ``"auto"`` reloads), rolled or persistent.
    The witnesses ride on rolled register rows first, where Swin's measured
    pick is: its softmax with the relative-position bias, a loop over rows
    of 56 in chunks of 8 with register reloads, ran 230.3 us on GB300 with
    the gather reloaded in each sweep and 174.6 us with it cached.  The other
    seeds follow as they are, persistent register rows among them; a witness
    renders the seed's code where the cache does not take the gather, an
    extra candidate the search times once.  Not offered to a kernel without
    such a gather (``cute_flat_fields``), where nothing is registered.
    """
    key = "cute_cached_gathers"
    spec = env.config_spec
    if key not in spec._flat_fields():
        return
    seeds = _carrier_seeds(
        env,
        [
            seed
            for _flat, seed in spec.create_config_generation().seed_flat_config_pairs()
        ],
    )

    def rolls_into_registers(seed: Config) -> bool:
        loops = seed.config.get("reduction_loops") or []
        reloads = seed.config.get("cute_reduction_reloads") or []
        assert isinstance(loops, list) and isinstance(reloads, list)
        return any(loop is not None for loop in loops) and any(
            mode in ("register", "register_prefetch", "auto") for mode in reloads
        )

    _register_knob_witnesses(
        env,
        key=key,
        mechanism="cute.cached_gathers",
        carries=lambda seed: seed.config.get(key) is not True,
        candidates=[seed for seed in seeds if rolls_into_registers(seed)]
        + [seed for seed in seeds if not rolls_into_registers(seed)],
    )


def register_accumulate_stores_coverage(env: CompileEnvironment) -> None:
    """Cover ``cute_accumulate_stores`` on the first compiler seeds that sink
    a vector loop of packets (``cute_vloop_sink`` with a vector width of two
    or more), where the kernel stores a value of a reducing loop body that
    reads none of its reductions (``cute_accumulate_store_sites``).

    The knob is off by default, so every seed renders as before.  A witness
    runs the stores in the lane split's accumulate pass: each stored value is
    computed once instead of again in the consume pass, and the sunk packets
    of the unrolled lanes are still loaded ahead of their stores (a GELU
    backward's store and channel sum, [128, 256, 24, 24] channels-last bf16,
    on the column reduction's second seed: 52.7 -> 28.7 us on GB300).  A seed
    of scalar lanes carries none: there a store between one lane's loads and
    the next one's keeps one load in flight per lane (34.3 -> 55.4 us on the
    same kernel).  The group owns its field even without a witness, so the
    random initial population keeps the knob off: drawn at random it would be
    on in scalar rows, where it loses.
    """
    if not env.config_spec.cute_accumulate_store_sites:
        return
    _register_knob_witnesses(
        env,
        key="cute_accumulate_stores",
        mechanism="cute.accumulate_stores",
        carries=lambda seed: sinks_vector_packets(seed.config),
        own_without_witnesses=True,
    )


def register_realign_packet_loads_coverage(env: CompileEnvironment) -> None:
    """Cover ``cute_realign_packet_loads`` on the first compiler seeds that
    give a tile loading rows vector lanes of a packet the knob realigns
    that some row stride is no multiple of (``_realigns_a_packet_load``).

    The knob is off by default, so every seed renders as before.  A witness
    loads the rows that fail the lanes' alignment guard as two aligned
    packets shifted into place, instead of scalars: the same values, an
    extra candidate measured like any other.  A seed whose lanes are
    narrower than an eight-byte packet, or whose loaded rows all start on
    a boundary of its lanes, has nothing to realign: its witness would
    render the seed's code again.  A seed that already
    sets the knob is its own witness.

    The group is registered where no seed carries a witness too.  A group
    owns its field, so the random initial population keeps the knob off, as
    before the knob existed; the search flips it from the seeds.
    """
    spec = env.config_spec
    key = "cute_realign_packet_loads"
    _register_knob_witnesses(
        env,
        key=key,
        mechanism="cute.realign_packet_loads",
        carries=lambda seed: (
            seed.config.get(key) is not True
            and _realigns_a_packet_load(spec, seed.config)
        ),
        own_without_witnesses=True,
    )


def register_merged_flat_packets_coverage(env: CompileEnvironment) -> None:
    """Cover ``cute_merged_flat_packets`` on the first compiler seeds that
    flatten a tile loading rows along its last block with vector lanes that
    cross the rows of a tensor which is contiguous across them
    (``_flattens_a_row_load``).

    The knob is off by default, so every seed renders as before.  A witness
    loads a tensor that is contiguous across the dims a packet crosses (a
    part of a concatenation whose rows are no multiple of the packet) in
    packets, instead of single elements behind a division and a remainder:
    the same values, an extra candidate measured like any other.  Where the
    knob leaves the kernel or the loop alone (a tensor that the wrapper may
    have moved, or that not every launch has with the layout of the trace)
    a witness renders its seed's code, and the search drops it.  A seed
    that does not flatten, or whose packets cross no dim, has no coordinates
    to join, and no witness is planted on it: the knob changes its code
    only where a flat tile stores into an output it does not cover (the
    packed store, ``search_surface.merged_flat_packets_offered``), which the
    search reaches by flipping the knob.  A seed that already sets the knob
    is its own witness.

    The group is registered where no seed carries a witness too.  A group
    owns its field, so the random initial population keeps the knob off, as
    before the knob existed; the search flips it from the seeds.
    """
    spec = env.config_spec
    key = "cute_merged_flat_packets"
    _register_knob_witnesses(
        env,
        key=key,
        mechanism="cute.merged_flat_packets",
        carries=lambda seed: (
            seed.config.get(key) is not True and _flattens_a_row_load(spec, seed.config)
        ),
        own_without_witnesses=True,
    )


def register_bool_byte_packets_coverage(env: CompileEnvironment) -> None:
    """Cover ``cute_bool_byte_packets`` on the first compiler seeds whose
    looped reductions or persistent vector rows can take a bool row's byte
    packets.

    The knob is off by default, so every seed renders as before.  The
    witnesses are extra candidates, measured like any other: the packets win
    where no later sweep reloads the row from memory (a single sweep, or
    register reloads) and can lose where one reloads it from L2 (the cheaper
    first sweep leaves less of the row there).  A carrier runs a reduction
    along the bool row at a vector width one packed integer holds
    (``_rolls_a_byte_packet_row``).
    """
    spec = env.config_spec
    if not spec.cute_bool_byte_packet_blocks:
        return
    _register_knob_witnesses(
        env,
        key="cute_bool_byte_packets",
        mechanism="cute.bool_byte_packets",
        carries=lambda seed: _rolls_a_byte_packet_row(spec, seed.config),
    )


def _block_layouts(
    env: CompileEnvironment, config: Config, blocks: Iterable[int]
) -> Iterator[tuple[object, object, object, object]]:
    """``(extent, tile, thread count, vector width)`` of each of ``blocks``
    under ``config``, as the witness rules of the knobs below read a device
    loop's layout; nothing for a config without per-block lists of the three.
    An entry the config does not hold is ``None`` for the tile, 0 for the
    count and 1 for the width."""
    spec = env.config_spec
    sizes = config.config.get("block_sizes")
    threads = config.config.get("num_threads")
    widths = config.config.get("cute_vector_widths")
    if not (
        isinstance(sizes, (list, tuple))
        and isinstance(threads, (list, tuple))
        and isinstance(widths, (list, tuple))
    ):
        return
    for block_id in blocks:
        yield (
            env.block_sizes[block_id].size,
            spec.block_sizes.config_get(list(sizes), block_id, None),
            spec.num_threads.config_get(list(threads), block_id, 0),
            spec.cute_vector_widths.config_get(list(widths), block_id, 1),
        )


def register_tail_peel_coverage(env: CompileEnvironment) -> None:
    """Cover ``cute_tail_peel`` on the first compiler seeds that run a device
    loop the pass may split (``cute_tail_peel_blocks``) over several tiles, the
    last one partial, with vector lanes on one warp's threads.

    The knob is off by default, so every seed renders as before.  A witness
    runs the loop's complete tiles apart from its partial last tile, their
    lanes in packets: bitwise identical but for FMA contraction, and the
    seed's own code where the rows do not align to a packet.  It is an extra
    candidate, measured like any other.  A seed whose tile covers the loop's
    extent or divides it has no partial tile to split off, one whose lanes
    there are one wide has no packet to load, and one that spreads the tile
    over more than a warp reduces it through shared memory, which keeps the
    loop whole; none of them carries a witness, and a seed that sets the knob
    itself (the unmasked wide tile's) needs none.  Nor does a seed take one
    that sets ``cute_uniform_lane_compares`` where that knob is covered (the
    unmasked wide tile's again, at an extent a packet divides, and the
    de-linearized row reduction's): a carrier holds every other covered
    knob at its default, so ``append_compiler_coverage`` would reject the
    witness.

    Where ``cute_defer_tile_reduce`` has witnesses (a loop that adds its
    tile's sum to a carried value), the knob is covered on those instead, the
    deferred combine on: the split column reduction's sunk nests load every
    lane in predicated packets, which the complete tiles then load
    unpredicated, with no reduce left in the loop to keep it whole.  A field
    has one coverage group and a group's carriers share its dependencies, so
    such a kernel's one-warp seeds carry no witness of their own; they carry
    them again where none of the deferred witnesses takes the knob.
    """
    spec = env.config_spec
    blocks = spec.cute_tail_peel_blocks
    if not blocks:
        return
    deferred = next(
        (
            group
            for group in spec.compiler_coverage_groups
            if group.key == "cute_defer_tile_reduce"
        ),
        None,
    )
    if deferred is not None and _register_knob_witnesses(
        env,
        key="cute_tail_peel",
        mechanism="cute.tail_peel",
        candidates=[
            Config.from_dict(witness.carrier.config | {deferred.key: True})
            for witness in deferred.witnesses
        ],
        dependencies=(CoverageDependency(deferred.mechanism, deferred.key, True),),
    ):
        return

    uniform_compares_covered = any(
        group.key == "cute_uniform_lane_compares"
        for group in spec.compiler_coverage_groups
    )

    def carries(seed: Config) -> bool:
        if seed.config.get("cute_tail_peel") is True or (
            uniform_compares_covered
            and seed.config.get("cute_uniform_lane_compares") is True
        ):
            return False
        return any(
            isinstance(width, int)
            and width >= 2
            and isinstance(count, int)
            and 0 < count <= 32
            and isinstance(extent, int)
            and isinstance(tile, int)
            and tile < extent
            and extent % tile != 0
            for extent, tile, count, width in _block_layouts(env, seed, blocks)
        )

    _register_knob_witnesses(
        env, key="cute_tail_peel", mechanism="cute.tail_peel", carries=carries
    )


def register_store_packet_tiers_coverage(env: CompileEnvironment) -> None:
    """Cover ``cute_store_packet_tiers`` on the first compiler seeds that give
    a device loop storing along its tile (``cute_store_tier_blocks``) lanes
    whose store packets the knob can split.

    The knob is off by default, so every seed renders as before.  A witness
    stores narrower packets where a row fails the lanes' alignment guard,
    instead of scalars: the same values, an extra candidate measured like any
    other.  A seed that gives the loop no such lanes (fewer than four
    elements, lanes its stored tensors take no packet of, or lanes every row
    is aligned to) has no packet to split or no guard to fail: the config
    normalization reads the knob off there, by the same test
    (``_splittable_store_tier_blocks``), and the witness would be the seed
    again.  A seed that already sets the knob is its own witness.

    The test reads the stored tensors only.  A load along the tile steps
    through the tiers as the stores do, so a loop that loads from rows at
    the stored rows' phase (``out = f(x)`` over two tensors of one row
    stride) runs its narrower arms on the rows that fail the whole packet's
    guard.  A loop whose loaded rows alone are off the packet (a contiguous
    input beside a padded output) has no store to split: the knob reads off
    there and those rows run the scalar loop, with or without it.

    The seeds that run the loop over several tiles come first, and a seed
    whose tile covers the loop's extent carries a witness only where none of
    those does.  The witnesses are a sample of at most
    ``MAX_COMPILER_COVERAGE_CONFIGS`` seeds in seed order, and the whole-row
    seeds lead that order: on a loop that also reduces over its tile they
    are the resident and reload row sequences, which do not compile beside a
    per-element store, and they would take every witness.

    The group is registered where no seed carries a witness too.  A group
    owns its field, so the random initial population keeps the knob off, as
    before the knob existed: drawn at random it would be on in rows whose
    lanes are too narrow for it, which normalization would have to rewrite.
    """
    spec = env.config_spec
    if not spec.cute_store_tier_blocks:
        return
    key = "cute_store_packet_tiers"

    def carries(seed: Config, *, several_tiles: bool) -> bool:
        if seed.config.get(key) is True:
            return False
        blocks = _splittable_store_tier_blocks(spec, seed.config)
        if not several_tiles:
            return bool(blocks)
        return any(
            isinstance(extent, int) and isinstance(tile, int) and tile < extent
            for extent, tile, _count, _width in _block_layouts(env, seed, blocks)
        )

    if not _register_knob_witnesses(
        env,
        key=key,
        mechanism="cute.store_packet_tiers",
        carries=functools.partial(carries, several_tiles=True),
    ):
        _register_knob_witnesses(
            env,
            key=key,
            mechanism="cute.store_packet_tiers",
            carries=functools.partial(carries, several_tiles=False),
            own_without_witnesses=True,
        )


def walks_a_deferrable_tile_sum(env: CompileEnvironment, config: Config) -> bool:
    """Whether ``config`` runs a device loop that adds a sum over its tile to
    a carried value (``cute_carried_tile_sum_blocks``) over several tiles,
    with several threads on the tile, each with several of its elements, and
    scalar lanes along it: where ``cute_defer_tile_reduce`` saves
    cross-thread combines.  A tile that covers the loop's extent combines
    once already.  The knob leaves the code as it is for a single thread on
    the tile, which has nothing to combine, for a thread with one element of
    the tile, which has no lane loop for the split to record, and for vector
    lanes along the tile, which a lane split the pass does not read folds
    (``defer_tile_reductions``)."""
    return any(
        isinstance(count, int)
        and count > 1
        and isinstance(tile, int)
        and tile > count
        and not (isinstance(extent, int) and tile >= extent)
        and width == 1
        for extent, tile, count, width in _block_layouts(
            env, config, env.config_spec.cute_carried_tile_sum_blocks
        )
    )


def register_defer_tile_reduce_coverage(env: CompileEnvironment) -> None:
    """Cover ``cute_defer_tile_reduce`` on the first compiler seeds that walk
    a deferrable tile sum (``walks_a_deferrable_tile_sum``).

    The knob is off by default.  A witness keeps each thread's partial sum
    through the loop and combines the threads once after it instead of once
    per tile (a change of summation order); it is an extra candidate,
    measured like any other.  The split column reduction's first chunked
    seed, its polynomial seed and its transposed ones set the knob themselves
    (``CuteSplitColumnReductionHeuristic``): the form that does not is the
    carrier (``_carrier_seeds``), so such a seed's witness is that seed
    again.
    """
    if not env.config_spec.cute_carried_tile_sum_blocks:
        return
    _register_knob_witnesses(
        env,
        key="cute_defer_tile_reduce",
        mechanism="cute.defer_tile_reduce",
        carries=lambda seed: walks_a_deferrable_tile_sum(env, seed),
    )
