from __future__ import annotations

from contextlib import ExitStack
from contextlib import contextmanager
import dataclasses
import functools
import itertools
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
from typing import Any
from typing import Callable
from typing import Iterator
from typing import cast
from unittest.mock import MagicMock
from unittest.mock import call
from unittest.mock import patch

import pytest
import torch

from test._cute_kernels import cute_matmul_bias
from test._cute_kernels import cute_matmul_bias_residual_gelu
from test._cute_kernels import cute_matmul_mma
from test._cute_kernels import fresh

import helion
from helion import exc
from helion._argument_device import _ArgumentDeviceResolver as _DeviceResolver
from helion._compiler.autotuner_heuristics import HEURISTICS_BY_BACKEND
from helion._compiler.autotuner_heuristics import _registered_backend
from helion._compiler.autotuner_heuristics import compiler_promotion_specialization_key
from helion._compiler.autotuner_heuristics import compiler_seed_configs
from helion._compiler.autotuner_heuristics import compiler_seed_specialization_facts
from helion._compiler.autotuner_heuristics import get_heuristics
from helion._compiler.autotuner_heuristics.registry import AutotunerHeuristic
from helion._compiler.autotuner_heuristics.registry import (
    CompilerHeuristicSpecializationFact,
)
from helion._compiler.autotuner_heuristics.triton import (
    TritonH100FormulaMatmulHeuristic,
)
from helion._compiler.autotuner_heuristics.triton import TritonH100MatmulHeuristic
from helion._compiler.autotuner_heuristics.triton import TritonH100MultiMatmulHeuristic
from helion._compiler.autotuner_heuristics.triton import TritonNarrowReductionHeuristic
from helion._compiler.autotuner_heuristics.triton import TritonPointwiseSeedHeuristic
from helion._compiler.autotuner_heuristics.triton import TritonReductionHeuristic
from helion._compiler.autotuner_heuristics.triton import TritonSkinnyGemmHeuristic
from helion._compiler.autotuner_heuristics.triton import _h100_matmul_tile
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.compile_environment import _symint_free_symbols
from helion._compiler.cute import cute_flash
from helion._compiler.cute import target_facts
from helion._compiler.cute.autotune.flash_surface import (
    _legalize_cute_flash_compiler_seeds,
)
from helion._compiler.cute.autotune.flash_surface import _resolve_cute_flash_config
from helion._compiler.cute.autotune.flash_surface import enable_cute_flash_search
from helion._compiler.cute.autotune.heuristics import CUTE_HEURISTICS
from helion._compiler.cute.autotune.heuristics import CUTE_SEED_FACT_HEURISTICS
from helion._compiler.cute.autotune.heuristics import CuteAtomicAddSlotsHeuristic
from helion._compiler.cute.autotune.heuristics.cute import (
    _TCGEN05_GROUPED_SUPPORTED_CAPABILITIES,
)
from helion._compiler.cute.autotune.heuristics.cute import (
    _TCGEN05_GROUPED_WORKLIST_AUTOMATIC_SEED_LIMIT,
)
from helion._compiler.cute.autotune.heuristics.cute import CuteFlashAttentionHeuristic
from helion._compiler.cute.autotune.heuristics.cute import CuteFp8GemmSkinnyMHeuristic
from helion._compiler.cute.autotune.heuristics.cute import CutePointwiseVecHeuristic
from helion._compiler.cute.autotune.heuristics.cute import CuteResidentMultiRowHeuristic
from helion._compiler.cute.autotune.heuristics.cute import CuteResidentRowHeuristic
from helion._compiler.cute.autotune.heuristics.cute import (
    CuteResidentRowWideClusterHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute import CuteStridedReductionHeuristic
from helion._compiler.cute.autotune.heuristics.cute import CuteTcgen05ClusterM2Heuristic
from helion._compiler.cute.autotune.heuristics.cute import (
    CuteTcgen05GroupedWorklistHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute import CuteTileVecHeuristic
from helion._compiler.cute.autotune.heuristics.cute import (
    CuteTileVecWarpPerRowHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute import (
    CuteTileVecWarpReduceHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute import (
    _bounded_grouped_worklist_seed_families,
)
from helion._compiler.cute.autotune.heuristics.cute import (
    _filter_reachable_block_size_configs,
)
from helion._compiler.cute.autotune.heuristics.cute import _tcgen05_grouped_fact
from helion._compiler.cute.autotune.heuristics.cute import (
    _tcgen05_grouped_worklist_fact,
)
from helion._compiler.cute.autotune.heuristics.cute import (
    _tcgen05_grouped_worklist_seed_family,
)
from helion._compiler.cute.autotune.heuristics.cute_column_per_sm import (
    CuteColumnPerSmHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_fallback_tile import (
    CuteFallbackTileHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_full_chunk_row import (
    CuteFullChunkRowHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_lane_carry_rows import (
    CuteLaneCarryOneWaveHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_launch_bounds import (
    CutePointwiseMinBlocksHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_low_grid_cluster import (
    CuteLowGridClusterHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_rolled_cluster_packet import (
    CuteRolledClusterPacketHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_row_packets import (
    CuteEvictFirstRowsHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_row_packets import (
    CuteFlooredPacketRowHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_row_packets import (
    CuteLaneSplitCtaRowHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_strided_launch_bound import (
    CuteStridedLaunchBoundHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_tile_vec_stored import (
    CuteTileVecStoredHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_tile_vec_unmasked import (
    CuteTileVecUnmaskedHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_transposed_slab_reduction import (
    CuteTransposedSlabReductionHeuristic,
)
from helion._compiler.cute.backend import CuteBackend
from helion._compiler.cute.cute_flash import FLASH_CAUSAL_KV_ORDER_KEY
from helion._compiler.cute.cute_flash import FLASH_CAUSAL_LOOP_SPLIT_KEY
from helion._compiler.cute.cute_flash import FLASH_CAUSAL_LPT_L2_SHIFT_KEY
from helion._compiler.cute.cute_flash import FLASH_CAUSAL_LPT_SWIZZLE_KEY
from helion._compiler.cute.cute_flash import FLASH_CAUSAL_SKIP_DEAD_TILE_KEY
from helion._compiler.cute.cute_flash import FLASH_CAUSAL_STAGGER_KEY
from helion._compiler.cute.cute_flash import FLASH_CGA2_LOCAL_KEY
from helion._compiler.cute.cute_flash import FLASH_CLC_HEADS_PER_BATCH_KEY
from helion._compiler.cute.cute_flash import FLASH_CLC_KEY
from helion._compiler.cute.cute_flash import FLASH_CLC_PDL_KEY
from helion._compiler.cute.cute_flash import FLASH_CLC_STAGES_KEY
from helion._compiler.cute.cute_flash import FLASH_CONFIG_KEYS
from helion._compiler.cute.cute_flash import FLASH_CORR_REGS_KEY
from helion._compiler.cute.cute_flash import FLASH_CORR_TILE_SIZE_KEY
from helion._compiler.cute.cute_flash import FLASH_DERIVED_CONFIG_KEYS
from helion._compiler.cute.cute_flash import FLASH_DISC_PIPE_KEY
from helion._compiler.cute.cute_flash import FLASH_E2E_OFFSET0_KEY
from helion._compiler.cute.cute_flash import FLASH_E2E_OFFSET_KEY
from helion._compiler.cute.cute_flash import FLASH_E2E_SCHEDULE_KEY
from helion._compiler.cute.cute_flash import FLASH_EARLY_PROLOGUE_LOADS_KEY
from helion._compiler.cute.cute_flash import FLASH_EPI_STG_GMEM_KEY
from helion._compiler.cute.cute_flash import FLASH_EPI_STG_KEY
from helion._compiler.cute.cute_flash import FLASH_EPI_STG_STORE_KEY
from helion._compiler.cute.cute_flash import FLASH_EPI_TMA_KEY
from helion._compiler.cute.cute_flash import FLASH_EXP2_PACKET_KEY
from helion._compiler.cute.cute_flash import FLASH_FIRST_LOAD_ORDER_KEY
from helion._compiler.cute.cute_flash import FLASH_KV_ORDER_KEY
from helion._compiler.cute.cute_flash import FLASH_KV_STAGE_KEY
from helion._compiler.cute.cute_flash import FLASH_LEGACY_STRUCTURAL_CONFIG_KEYS
from helion._compiler.cute.cute_flash import FLASH_LOCAL_TMA_PARTITION_KEY
from helion._compiler.cute.cute_flash import FLASH_MASKED_E2E_SCHEDULE_KEY
from helion._compiler.cute.cute_flash import FLASH_MMA_INTERLEAVE_KEY
from helion._compiler.cute.cute_flash import FLASH_OTHER_REGS_KEY
from helion._compiler.cute.cute_flash import FLASH_P_STORE_REP_KEY
from helion._compiler.cute.cute_flash import FLASH_PACKED_REDUCE_KEY
from helion._compiler.cute.cute_flash import FLASH_PERSISTENT_CTAS_PER_SM_KEY
from helion._compiler.cute.cute_flash import FLASH_PERSISTENT_KEY
from helion._compiler.cute.cute_flash import FLASH_PERSISTENT_LOOP_KEY
from helion._compiler.cute.cute_flash import FLASH_PIPELINE_FAMILY_KEY
from helion._compiler.cute.cute_flash import FLASH_PRECOMPUTE_QK_DESC_KEY
from helion._compiler.cute.cute_flash import FLASH_Q_TILE_COUNT_KEY
from helion._compiler.cute.cute_flash import FLASH_RECOMPUTE_TILE_COORDS_KEY
from helion._compiler.cute.cute_flash import FLASH_RESCALE_CHUNK_COLS_KEY
from helion._compiler.cute.cute_flash import FLASH_RESCALE_THRESHOLD_KEY
from helion._compiler.cute.cute_flash import FLASH_ROLE_MAP_KEY
from helion._compiler.cute.cute_flash import FLASH_S_LOAD_REP_KEY
from helion._compiler.cute.cute_flash import FLASH_S_STAGE_KEY
from helion._compiler.cute.cute_flash import FLASH_SKIP_RESCALE_STATS_KEY
from helion._compiler.cute.cute_flash import FLASH_SMALL_BIASED_KEY
from helion._compiler.cute.cute_flash import FLASH_SOFTMAX_DISC_KEY
from helion._compiler.cute.cute_flash import FLASH_SOFTMAX_REGS_KEY
from helion._compiler.cute.cute_flash import FLASH_SPLIT_P_ARRIVE_KEY
from helion._compiler.cute.cute_flash import FLASH_STAT_TRANSPORT_KEY
from helion._compiler.cute.cute_flash import FLASH_TENSOR_4D_TMA_KEY
from helion._compiler.cute.cute_flash import FLASH_TOPOLOGY_KEY
from helion._compiler.cute.cute_flash import FLASH_USE_2CTA_KEY
from helion._compiler.cute.cute_flash import FLASH_WAIT_HINT_KEY
from helion._compiler.cute.cute_flash import _flash_values_tensor_4d_batch_heads
from helion._compiler.cute.cute_flash import flash_attention_seed_config
from helion._compiler.cute.cute_flash import flash_attention_seed_configs
from helion._compiler.cute.cute_flash import flash_autotune_fragments
from helion._compiler.cute.cute_flash import flash_effective_config_values
from helion._compiler.cute.cute_flash import flash_exp2_packet_is_compound
from helion._compiler.cute.cute_flash import resolve_flash_config
from helion._compiler.cute.flash_knobs import FLASH_AUTOTUNE_CONFIG_KEYS
from helion._compiler.cute.flash_knobs import FLASH_LEGACY_CONFIG_KEYS
from helion._compiler.cute.flash_knobs import FLASH_PIPELINE_FAMILIES
from helion._compiler.cute.flash_policy import get_flash_target_policy
from helion._compiler.cute.flash_tuning import FlashCausalTuningPolicy
from helion._compiler.cute.flash_tuning import FlashDenseTuningPolicy
from helion._compiler.cute.flash_tuning import FlashSoftmaxLowering
from helion._compiler.cute.grouped_worklist import (
    tcgen05_grouped_worklist_compatible_source_m_tiles,
)
from helion._compiler.cute.grouped_worklist_policy import GroupedWorklistTargetPolicy
from helion._compiler.cute.grouped_worklist_policy import GroupedWorklistTuning
from helion._compiler.cute.grouped_worklist_policy import GroupedWorklistWorkload
from helion._compiler.cute.grouped_worklist_policy import (
    get_grouped_worklist_target_policy,
)
from helion._compiler.cute.grouped_worklist_policy import (
    grouped_worklist_target_identities,
)
from helion._compiler.cute.memory_ops import (
    _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY,
)
from helion._compiler.cute.pipeline_smem import TCGEN05_PAIRED_MAX_AB_STAGES
from helion._compiler.cute.pipeline_smem import TCGEN05_SMEM_AWARE_MAX_AB_STAGES
from helion._compiler.cute.pipeline_smem import paired_pipeline_max_ab_stages
from helion._compiler.cute.pipeline_smem import pipeline_smem_bytes
from helion._compiler.cute.strategies import TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY
from helion._compiler.cute.strategies import TCGEN05_LAYOUT_OVERRIDES_D_STORE_BOX_N_KEY
from helion._compiler.cute.strategies import TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_M_KEY
from helion._compiler.cute.strategies import TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_N_KEY
from helion._compiler.cute.strategies import TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY
from helion._compiler.cute.strategies import TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY
from helion._compiler.cute.strategies import TCGEN05_STRATEGY_CONFIG_KEY
from helion._compiler.cute.strategies import TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY
from helion._compiler.cute.strategies import TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY
from helion._compiler.cute.strategies import Tcgen05LayoutStrategy
from helion._compiler.cute.strategies import Tcgen05PersistenceModel
from helion._compiler.cute.strategies import Tcgen05Strategy
from helion._compiler.cute.tcgen05_config import CuteTcgen05Config
from helion._compiler.cute.tcgen05_config import Tcgen05ClusterM2SearchConstraints
from helion._compiler.cute.tcgen05_config import Tcgen05GroupedWorklistSmemFacts
from helion._compiler.cute.tcgen05_config import facts
from helion._compiler.cute.tcgen05_config import repair
from helion._compiler.cute.tcgen05_config import seeds
from helion._compiler.cute.tcgen05_config import smem
from helion._compiler.cute.tcgen05_config import surface
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_ACC_WAIT_PLACEMENT_BEFORE_SUBTILE_LOOP,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_ACC_WAIT_PLACEMENT_CONFIG_KEY,
)
from helion._compiler.cute.tcgen05_constants import TCGEN05_AUX_LOAD_MODE_CONFIG_KEY
from helion._compiler.cute.tcgen05_constants import TCGEN05_AUX_LOAD_MODE_TMA
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_C_ACQUIRE_PLACEMENT_CONFIG_KEY,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_C_ACQUIRE_PLACEMENT_FIRST_IN_LOOP,
)
from helion._compiler.cute.tcgen05_constants import TCGEN05_CLUSTER_N2_SEED_L2_GROUPING
from helion._compiler.cute.tcgen05_constants import TCGEN05_CONSUMER_REGS_CONFIG_KEY
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY,
)
from helion._compiler.cute.tcgen05_constants import TCGEN05_GROUPED_MODE_CONFIG_KEY
from helion._compiler.cute.tcgen05_constants import TCGEN05_GROUPED_MODE_WORKLIST_NM
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_RUNTIME_DIRECT_CLC_MAX_CLUSTERS,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_STATIC_RESERVED_SMS_SEARCH_CHOICES,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT,
)
from helion._compiler.cute.tcgen05_constants import TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY
from helion._compiler.cute.tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_M
from helion._compiler.cute.tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_N
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_TWO_CTA_EDGE_K_TAIL_AB_STAGES,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_TWO_CTA_EDGE_K_TAIL_ACC_STAGES,
)
from helion._compiler.cute.tcgen05_constants import TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K
from helion._compiler.cute.tcgen05_constants import TCGEN05_TWO_CTA_EDGE_K_TAIL_C_STAGES
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_ACC_STAGES,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_K_RANGE_FLATTEN,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_K_RANGE_MULTI_BUFFER,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_K_RANGE_WARP_SPECIALIZE,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_L2_GROUPING,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_TWO_CTA_EDGE_K_TAIL_L2_GROUPING,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_TWO_CTA_EDGE_K_TAIL_L2_SWIZZLE_SIZE,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_ACC_STAGES,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_K,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_N,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_L2_GROUPING,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_TWO_CTA_EDGE_K_TAIL_SCHEDULER_L2_SWIZZLE_SIZE,
)
from helion._compiler.cute.tcgen05_constants import TCGEN05_TWO_CTA_MAX_K_TILES
from helion._compiler.cute.tcgen05_constants import TCGEN05_TWO_CTA_SEED_L2_GROUPING
from helion._compiler.cute.tcgen05_constants import tcgen05_default_epilogue_tile_size
from helion._compiler.device_ir_analysis import _extra_mask_keeps_vectors
from helion._compiler.metal.backend import MetalBackend
from helion._compiler.pallas.backend import PallasBackend
from helion._compiler.triton.backend import TileIRBackend
from helion._compiler.triton.backend import TritonBackend
from helion._hardware import HardwareInfo
from helion._testing import DEVICE
from helion._testing import HALF_DTYPE
from helion._testing import TestCase
from helion._testing import cpu_render_target
from helion._testing import default_cute_mma_support
from helion._testing import import_example
from helion._testing import onlyBackends
from helion._testing import patch_cute_mma_support
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfRefEager
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_native_compile
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_flash import memoized_flash_fragments
from helion.autotuner import IntegerFragment
from helion.autotuner import PowerOfTwoFragment
from helion.autotuner.base_cache import BoundKernelInMemoryCacheKey
from helion.autotuner.base_cache import LooseAutotuneCacheKey
from helion.autotuner.base_cache import StrictAutotuneCacheKey
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_generation import ConfigGeneration
from helion.autotuner.config_spec import BlockSizeSpec
from helion.autotuner.config_spec import CompilerSeeds
from helion.autotuner.config_spec import ConfigSpec
from helion.autotuner.config_spec import CuteVectorWidthSpec
from helion.autotuner.config_spec import DotAxes
from helion.autotuner.config_spec import DotAxisKind
from helion.autotuner.config_spec import DotSite
from helion.autotuner.config_spec import KernelMatmulFact
from helion.autotuner.config_spec import LiveTile
from helion.autotuner.config_spec import MatmulFact
from helion.autotuner.config_spec import NumThreadsSpec
from helion.autotuner.config_spec import ReductionCategory
from helion.autotuner.config_spec import ReductionDescriptor
from helion.autotuner.config_spec import ReductionKernelFact
from helion.autotuner.config_spec import ReductionLoopSpec
from helion.autotuner.config_spec import ResolvedMatmulFact
from helion.autotuner.effort_profile import get_effort_profile
from helion.autotuner.pattern_search import InitialPopulationStrategy
from helion.autotuner.pattern_search import PatternSearch
import helion.language as hl
from helion.runtime.cute.launcher import _Tcgen05GroupedWorklistCompatibilityClassifier
from helion.runtime.kernel import BoundKernel
from helion.runtime.kernel import _find_device as runtime_find_device
from helion.runtime.kernel import _input_tensor_metadata
from helion.runtime.settings import Settings
from helion.runtime.settings import _get_backend

HOPPER_HARDWARE = HardwareInfo(
    device_kind="cuda",
    hardware_name="NVIDIA H100",
    runtime_version="12.8",
    compute_capability="sm90",
)
MI350_HARDWARE = HardwareInfo(
    device_kind="rocm",
    hardware_name="AMD MI350",
    runtime_version="7.0",
    compute_capability="gfx950",
)
BLACKWELL_HARDWARE = HardwareInfo(
    device_kind="cuda",
    hardware_name="NVIDIA B200",
    runtime_version="12.8",
    compute_capability="sm100",
)
GB300_HARDWARE = HardwareInfo(
    device_kind="cuda",
    hardware_name="NVIDIA GB300",
    runtime_version="12.8",
    compute_capability="sm103",
)
A100_HARDWARE = HardwareInfo(
    device_kind="cuda",
    hardware_name="NVIDIA A100",
    runtime_version="12.8",
    compute_capability="sm80",
)
A10G_HARDWARE = HardwareInfo(
    device_kind="cuda",
    hardware_name="NVIDIA A10G",
    runtime_version="12.8",
    compute_capability="sm86",
)
RTX5080_HARDWARE = HardwareInfo(
    device_kind="cuda",
    hardware_name="NVIDIA GeForce RTX 5080",
    runtime_version="13.0",
    compute_capability="sm120",
)


def _grouped_worklist_with_viewed_inputs(
    a_storage: torch.Tensor,
    b_storage: torch.Tensor,
    worklist: torch.Tensor,
) -> torch.Tensor:
    a_packed = a_storage.view(-1, a_storage.size(2))
    b_grouped = b_storage.view(-1, b_storage.size(2), b_storage.size(3))
    m_total, k = a_packed.shape
    _groups, n, k2 = b_grouped.shape
    assert k == k2
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64, 128)
    out = torch.empty([m_total, n], dtype=a_packed.dtype, device=a_packed.device)
    for work_tile, tile_m, tile_n in hl.tile(
        [worklist.size(0), 256, n],
        block_size=[1, block_m, block_n],
    ):
        work_id = work_tile.begin
        group_id = worklist[work_id, 0]
        start = worklist[work_id, 1]
        valid_m = worklist[work_id, 2]
        store_m = worklist[work_id, 3]
        local_m = tile_m.index
        row = start + local_m
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            a_block = hl.load(
                a_packed,
                [row, tile_k],
                extra_mask=(local_m < valid_m)[:, None],  # pyrefly: ignore[bad-index]
            )
            acc = torch.addmm(
                acc,
                a_block,
                b_grouped[group_id, tile_n, tile_k].T,
            )
        hl.store(
            out,
            [row, tile_n],
            acc.to(out.dtype),
            extra_mask=(local_m < store_m)[:, None],  # pyrefly: ignore[bad-index]
        )
    return out


def _grouped_worklist_kernel_body(
    a_packed: torch.Tensor,
    b_grouped: torch.Tensor,
    worklist: torch.Tensor,
) -> torch.Tensor:
    """Plain grouped-GEMM body used by compiler-discovery tests."""
    m_total, k = a_packed.shape
    _groups, n, k2 = b_grouped.shape
    assert k == k2
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64, 128)
    out = torch.empty([m_total, n], dtype=a_packed.dtype, device=a_packed.device)
    for work_tile, tile_m, tile_n in hl.tile(
        [worklist.size(0), 256, n],
        block_size=[1, block_m, block_n],
    ):
        work_id = work_tile.begin
        group_id = worklist[work_id, 0]
        start = worklist[work_id, 1]
        valid_m = worklist[work_id, 2]
        store_m = worklist[work_id, 3]
        local_m = tile_m.index
        row = start + local_m
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            a_block = hl.load(
                a_packed,
                [row, tile_k],
                extra_mask=(local_m < valid_m)[:, None],  # pyrefly: ignore[bad-index]
            )
            acc = torch.addmm(
                acc,
                a_block,
                b_grouped[group_id, tile_n, tile_k].T,
            )
        hl.store(
            out,
            [row, tile_n],
            acc.to(out.dtype),
            extra_mask=(local_m < store_m)[:, None],  # pyrefly: ignore[bad-index]
        )
    return out


def _dynamic_grouped_worklist_kernel_body(
    a_packed: torch.Tensor,
    b_grouped: torch.Tensor,
    worklist: torch.Tensor,
) -> torch.Tensor:
    """Grouped worklist whose M tile follows the dynamic packed extent."""
    m_total, k = a_packed.shape
    _groups, n, k2 = b_grouped.shape
    assert k == k2
    block_m = hl.register_block_size(32, m_total)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64, 128)
    out = torch.empty((m_total, n), dtype=a_packed.dtype, device=a_packed.device)
    for work_tile, tile_m, tile_n in hl.tile(
        [worklist.size(0), m_total, n],
        block_size=[1, block_m, block_n],
    ):
        work_id = work_tile.begin
        group_id = worklist[work_id, 0]
        start = worklist[work_id, 1]
        valid_m = worklist[work_id, 2]
        store_m = worklist[work_id, 3]
        local_m = tile_m.index
        row = start + local_m
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            a_block = hl.load(
                a_packed,
                [row, tile_k],
                extra_mask=(local_m < valid_m)[:, None],  # pyrefly: ignore[bad-index]
            )
            acc = torch.addmm(
                acc,
                a_block,
                b_grouped[group_id, tile_n, tile_k].T,
            )
        hl.store(
            out,
            [row, tile_n],
            acc.to(out.dtype),
            extra_mask=(local_m < store_m)[:, None],  # pyrefly: ignore[bad-index]
        )
    return out


def _grouped_worklist_args(
    *,
    groups: int = 6,
    n: int = 256,
    k: int = 128,
    row_extent: int = 32,
    b_major: str = "k",
    packed_m: int | None = None,
    extents: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    custom_extents = extents is not None
    if extents is None:
        extents = (row_extent,) * groups
    assert len(extents) == groups
    assert all(extent % 32 == 0 for extent in extents)
    total_m = sum(extents) if packed_m is None else packed_m
    if custom_extents:
        assert total_m == groups * row_extent

    if b_major == "k":
        b_grouped = torch.empty(
            [groups, n, k],
            device=DEVICE,
            dtype=torch.bfloat16,
        )
    else:
        assert b_major == "n"
        b_grouped = torch.empty(
            [groups, k, n],
            device=DEVICE,
            dtype=torch.bfloat16,
        ).transpose(1, 2)

    rows = []
    start = 0
    for group, extent in enumerate(extents):
        rows.append([group, start, extent, extent])
        start += extent
    return (
        torch.empty([total_m, k], device=DEVICE, dtype=torch.bfloat16),
        b_grouped,
        torch.tensor(rows, device=DEVICE, dtype=torch.int32),
    )


@contextmanager
def _grouped_worklist_bind_patches(
    hardware: HardwareInfo = BLACKWELL_HARDWARE,
    *,
    runtime_n_ptx: bool | None = True,
    analysis_runtime_n_ptx: bool = False,
) -> Iterator[None]:
    with ExitStack() as stack:
        stack.enter_context(patch_cute_mma_support())
        stack.enter_context(
            patch(
                "helion._compiler.cute.cutedsl_compat.check_cute_backend_requirements"
            )
        )
        stack.enter_context(
            patch("helion._hardware.get_hardware_info", return_value=hardware)
        )
        if runtime_n_ptx is not None:
            stack.enter_context(
                patch(
                    "helion._compiler.cute.autotune.heuristics.cute."
                    "tcgen05_runtime_n_ptx_compatible",
                    return_value=runtime_n_ptx,
                )
            )
        if analysis_runtime_n_ptx:
            stack.enter_context(
                patch(
                    "helion._compiler.cute.cute_mma.tcgen05_runtime_n_ptx_compatible",
                    return_value=True,
                )
            )
        yield


@functools.cache
def _dense_fp16_hd64_bh64_flash_generation() -> ConfigGeneration:
    """Shared generation for the num_kv=48, num_bh=64 dense fp16 surface.

    The structural coverage design cached on the returned ``ConfigGeneration``
    is expensive and independent of compiler seeds, so tests exercising the
    same surface share one instance. Callers must set
    ``config_spec.compiler_seed_configs`` before using seed-dependent APIs.
    """
    spec = ConfigSpec(backend=CuteBackend())
    for block_id, target in enumerate((1, 128, 128)):
        spec.block_sizes.append(BlockSizeSpec(block_id=block_id, size_hint=target))
    enable_cute_flash_search(
        spec,
        head_dim=64,
        num_kv=48,
        num_bh=64,
        dtype=torch.float16,
        block_size_targets={0: 1, 1: 128, 2: 128},
        standard_dense_output=True,
    )
    return ConfigGeneration(spec)


class TestAutotunerHeuristic(TestCase):
    @staticmethod
    def _heuristic(name: str, **attributes: object) -> type[AutotunerHeuristic]:
        return type(
            f"_{name.title().replace('_', '')}",
            (AutotunerHeuristic,),
            {"name": name, "backend": "triton", **attributes},
        )

    @staticmethod
    def _grouped_worklist_seed_families() -> dict[str, list[helion.Config]]:
        def seeds(
            groups: int, n: int, k: int, b_major: str, source_m_tile: int
        ) -> list[helion.Config]:
            return _tcgen05_grouped_worklist_seed_family(
                groups=groups,
                packed_m=groups * (32 if source_m_tile == 32 else 4096),
                n=n,
                k=k,
                b_major=cast("Any", b_major),
                source_m_tile=source_m_tile,
                num_sm=148,
                target_policy=get_grouped_worklist_target_policy(None),
            )[0]

        return {
            "small_k": seeds(6, 4096, 4096, "k", 32),
            "small_n": seeds(6, 4096, 4096, "n", 32),
            "source224": _tcgen05_grouped_worklist_seed_family(
                groups=6,
                packed_m=6 * 224,
                n=7168,
                k=3072,
                b_major="k",
                source_m_tile=224,
                num_sm=148,
                target_policy=get_grouped_worklist_target_policy(None),
            )[0],
            "source256_k": seeds(8, 4096, 2048, "k", 256),
            "source256_n": seeds(8, 4096, 2048, "n", 256),
        }

    @staticmethod
    def _expected_grouped_worklist_clc_config(
        consumer_regs: int,
        l2_swizzle_size: int,
    ) -> dict[str, object]:
        """Independent literal contract for GB300 rank-zero CLC seeds."""
        return {
            "block_sizes": [256, 128, 64],
            "l2_groupings": [1],
            "loop_orders": [[0, 1, 2]],
            "num_stages": 7,
            "num_warps": 8,
            "pid_type": "persistent_interleaved",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 6,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
            "tcgen05_num_epi_warps": 4,
            "tcgen05_consumer_regs": consumer_regs,
            "tcgen05_grouped_mode": "worklist_nm",
            "tcgen05_grouped_worklist_source_m_tile": 256,
            "tcgen05_grouped_runtime_direct": True,
            "tcgen05_l2_swizzle_size": l2_swizzle_size,
            "tcgen05_strategy": "role_local_with_scheduler",
            "tcgen05_warp_spec_scheduler_warps": 1,
            "tcgen05_persistence_model": "clc_persistent",
        }

    @staticmethod
    def _grouped_worklist_configs_from_arguments(
        arguments: dict[str, Any],
        target_hardware_identity: tuple[str, str, str] | None = None,
        worklist_rows: tuple[tuple[int, int, int, int], ...] | None = None,
    ) -> list[helion.Config]:
        return _tcgen05_grouped_worklist_seed_family(
            groups=cast("int", arguments["groups"]),
            packed_m=cast("int", arguments["packed_m"]),
            n=cast("int", arguments["n"]),
            k=cast("int", arguments["k"]),
            b_major=cast("Any", arguments["b_major"]),
            source_m_tile=cast("int", arguments["source_m_tile"]),
            num_sm=cast("int", arguments["num_sm"]),
            target_policy=get_grouped_worklist_target_policy(target_hardware_identity),
            worklist_rows=worklist_rows,
        )[0]

    def test_disable_autotuner_heuristics_setting_env(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HELION_DISABLE_AUTOTUNER_HEURISTICS", None)
            self.assertFalse(Settings().disable_autotuner_heuristics)

        with patch.dict(
            os.environ,
            {"HELION_DISABLE_AUTOTUNER_HEURISTICS": "1"},
        ):
            self.assertTrue(Settings().disable_autotuner_heuristics)

    def test_compiler_seed_configs_handles_failed_optional_and_duplicate_seeds(
        self,
    ) -> None:
        class FailingAutotunerHeuristic(AutotunerHeuristic):
            name = "failing_autotuner_heuristic"
            backend = "triton"

            @classmethod
            def is_eligible(cls, env: object, device_ir: object) -> bool:
                return True

            @classmethod
            def get_seed_config(cls, env: object, device_ir: object) -> helion.Config:
                raise RuntimeError("synthetic compiler seed failure")

        class NoSeedAutotunerHeuristic(AutotunerHeuristic):
            name = "no_seed_autotuner_heuristic"
            backend = "triton"

            @classmethod
            def is_eligible(cls, env: object, device_ir: object) -> bool:
                return True

        class ValidAutotunerHeuristic(AutotunerHeuristic):
            name = "valid_autotuner_heuristic"
            backend = "triton"
            promote_seed_to_default = True

            @classmethod
            def is_eligible(cls, env: object, device_ir: object) -> bool:
                return True

            @classmethod
            def get_seed_config(cls, env: object, device_ir: object) -> helion.Config:
                return helion.Config(block_sizes=[64])

        class DuplicateAutotunerHeuristic(ValidAutotunerHeuristic):
            name = "duplicate_autotuner_heuristic"

        env = MagicMock()
        env.backend_name = "triton"
        env.backend = TritonBackend()
        env.config_spec = MagicMock()
        env.config_spec.seeds = seeds = CompilerSeeds()
        env.settings = Settings()
        heuristics = (
            FailingAutotunerHeuristic,
            NoSeedAutotunerHeuristic,
            ValidAutotunerHeuristic,
            DuplicateAutotunerHeuristic,
        )

        with (
            self.assertLogs(
                "helion._compiler.autotuner_heuristics", level="DEBUG"
            ) as logs,
            patch(
                "helion._compiler.autotuner_heuristics.HEURISTICS_BY_BACKEND",
                {"triton": heuristics},
            ),
        ):
            configs = compiler_seed_configs(env, MagicMock())

        self.assertEqual([config.config for config in configs], [{"block_sizes": [64]}])
        self.assertEqual(seeds.compiler_default_config, configs[0])
        self.assertEqual(
            seeds.autotuner_heuristics,
            [ValidAutotunerHeuristic.name, DuplicateAutotunerHeuristic.name],
        )
        self.assertIn(FailingAutotunerHeuristic.name, "\n".join(logs.output))
        self.assertIn("synthetic compiler seed failure", "\n".join(logs.output))

    def test_compiler_seed_configs_respects_disable_setting(self) -> None:
        class EnabledAutotunerHeuristic(AutotunerHeuristic):
            name = "enabled_autotuner_heuristic"
            backend = "triton"

            @classmethod
            def is_eligible(cls, env: object, device_ir: object) -> bool:
                raise AssertionError("disabled heuristics should not be queried")

        env = MagicMock()
        env.backend_name = "triton"
        env.backend = TritonBackend()
        env.config_spec = MagicMock()
        env.config_spec.seeds = seeds = CompilerSeeds(
            compiler_seed_timeout_retry_repetitions=3,
            autotuner_heuristics=["stale"],
            autotuner_lead_seeds=[helion.Config(block_sizes=[64])],
        )
        env.settings = Settings(disable_autotuner_heuristics=True)

        with patch(
            "helion._compiler.autotuner_heuristics.HEURISTICS_BY_BACKEND",
            {"triton": (EnabledAutotunerHeuristic,)},
        ):
            configs = compiler_seed_configs(env, MagicMock())

        self.assertEqual(configs, [])
        self.assertEqual(seeds.autotuner_heuristics, [])
        self.assertEqual(seeds.autotuner_lead_seeds, [])
        self.assertIsNone(seeds.compiler_seed_timeout_retry_repetitions)

    def test_compiler_fact_hook_runs_once_before_disabled_return(self) -> None:
        fact_calls: list[tuple[object, object]] = []

        class FactOwningHeuristic(AutotunerHeuristic):
            name = "fact_owning_heuristic"
            backend = "synthetic"

            @classmethod
            def register_facts(
                cls, env: object, device_ir: object
            ) -> frozenset[CompilerHeuristicSpecializationFact]:
                fact_calls.append((env, device_ir))
                return frozenset({"input_tensor_metadata"})

            @classmethod
            def is_eligible(cls, env: object, device_ir: object) -> bool:
                raise AssertionError("disabled heuristics should not be queried")

        class PassiveHeuristic(AutotunerHeuristic):
            name = "passive_heuristic"
            backend = "synthetic"

            @classmethod
            def is_eligible(cls, env: object, device_ir: object) -> bool:
                raise AssertionError("disabled heuristics should not be queried")

        env = MagicMock()
        env.backend_name = "synthetic"
        # Hook-free backend; the synthetic registry is planted below.
        env.backend = TritonBackend()
        env.config_spec = MagicMock()
        env.settings = Settings(disable_autotuner_heuristics=True)
        device_ir = MagicMock()

        with patch(
            "helion._compiler.autotuner_heuristics.HEURISTICS_BY_BACKEND",
            {"synthetic": (FactOwningHeuristic, PassiveHeuristic)},
        ):
            self.assertEqual(compiler_seed_configs(env, device_ir), [])

        self.assertEqual(fact_calls, [(env, device_ir)])
        self.assertEqual(
            env.compiler_fact_specialization_facts,
            frozenset({"input_tensor_metadata"}),
        )

    def test_compiler_fact_hook_failure_propagates(self) -> None:
        class FailingFactHeuristic(AutotunerHeuristic):
            name = "failing_fact_heuristic"
            backend = "synthetic"

            @classmethod
            def register_facts(
                cls, env: object, device_ir: object
            ) -> frozenset[CompilerHeuristicSpecializationFact]:
                raise RuntimeError("synthetic correctness-fact failure")

            @classmethod
            def is_eligible(cls, env: object, device_ir: object) -> bool:
                raise AssertionError("fact registration must fail first")

        env = MagicMock()
        env.backend_name = "synthetic"
        # Hook-free backend; the synthetic registry is planted below.
        env.backend = TritonBackend()
        env.config_spec = MagicMock()
        env.settings = Settings(disable_autotuner_heuristics=True)

        with (
            patch(
                "helion._compiler.autotuner_heuristics.HEURISTICS_BY_BACKEND",
                {"synthetic": (FailingFactHeuristic,)},
            ),
            self.assertRaisesRegex(
                RuntimeError,
                "synthetic correctness-fact failure",
            ),
        ):
            compiler_seed_configs(env, MagicMock())

    @memoized_flash_fragments()
    def test_cute_flash_heuristic_returns_all_legal_seeds(self) -> None:
        spec = ConfigSpec(backend=CuteBackend())
        for block_id, size_hint in enumerate((1, 128, 128)):
            spec.block_sizes.append(
                BlockSizeSpec(block_id=block_id, size_hint=size_hint)
            )
        enable_cute_flash_search(
            spec,
            head_dim=64,
            num_kv=64,
            block_size_targets={0: 1, 1: 128, 2: 128},
        )
        env = MagicMock()
        env.config_spec = spec

        seeds = CuteFlashAttentionHeuristic.get_seed_configs(env, MagicMock())

        assert seeds is not None
        self.assertEqual(spec.compiler_seed_timeout_retry_repetitions, 3)
        candidates = _legalize_cute_flash_compiler_seeds(
            spec, flash_attention_seed_configs(64, 64)
        )
        self.assertGreater(len(seeds), 2)
        self.assertEqual(seeds, candidates)
        self.assertEqual(
            CuteFlashAttentionHeuristic.get_seed_config(env, MagicMock()),
            seeds[0],
        )
        spec.compiler_seed_configs = list(seeds)
        config_gen = spec.create_config_generation()
        quick = config_gen.random_population(30)
        full = config_gen.random_population(100)
        normalized_seeds = {
            config_gen.canonicalize_flat(config_gen.flatten(seed))[1] for seed in seeds
        }
        self.assertEqual(len(quick), 30)
        self.assertEqual(len(full), 100)
        self.assertLessEqual(normalized_seeds, set(full))

    def test_cute_flash_heuristic_respects_tensor_4d_tma_capability(self) -> None:
        spec = ConfigSpec(backend=CuteBackend())
        for block_id, size_hint in enumerate((1, 128, 128)):
            spec.block_sizes.append(
                BlockSizeSpec(block_id=block_id, size_hint=size_hint)
            )
        enable_cute_flash_search(
            spec,
            head_dim=64,
            num_kv=64,
            block_size_targets={0: 1, 1: 128, 2: 128},
            supports_tensor_4d_tma=False,
        )
        env = MagicMock(config_spec=spec)

        seeds = CuteFlashAttentionHeuristic.get_seed_configs(env, MagicMock())
        expected = _legalize_cute_flash_compiler_seeds(
            spec, flash_attention_seed_configs(64, 64, supports_tensor_4d_tma=False)
        )

        self.assertEqual(seeds, expected)
        self.assertEqual(spec.compiler_seed_timeout_retry_repetitions, 3)

    def test_cute_flash_heuristic_seeds_equal_spec_seeds_on_gqa_mla_flex(
        self,
    ) -> None:
        # The heuristic and the spec once built their flash seed lists from
        # different fact subsets (the spec dropped ``kv_group``; the heuristic
        # dropped ``head_dim_v``, ``q_seq`` and the flex hook facts), so GQA,
        # MLA and flex surfaces merged two different lists at bind. Both now
        # come from ``flash_surface.cute_flash_seed_configs``; these three
        # surfaces are the ones that exposed the divergence.
        def attention_spec(
            head_dim: int, *, head_dim_v: int | None = None, kv_group: int = 1
        ) -> ConfigSpec:
            spec = ConfigSpec(
                backend=CuteBackend(), target_device_capability=(10, 0), num_sm=148
            )
            for block_id, target in enumerate((1, 128, 128)):
                spec.block_sizes.append(
                    BlockSizeSpec(block_id=block_id, size_hint=target)
                )
            enable_cute_flash_search(
                spec,
                head_dim=head_dim,
                head_dim_v=head_dim_v,
                num_kv=32,
                num_bh=64,
                dtype=torch.bfloat16,
                block_size_targets={0: 1, 1: 128, 2: 128},
                is_causal=True,
                standard_causal_output=True,
                causal_resident_compatible=True,
                device_sm_count=148,
                kv_group=kv_group,
                fast_math=True,
            )
            return spec

        def flex_spec() -> ConfigSpec:
            spec = ConfigSpec(
                backend=CuteBackend(), target_device_capability=(10, 0), num_sm=148
            )
            for block_id in (0, 1):
                spec.block_sizes.append(BlockSizeSpec(block_id=block_id, size_hint=128))
            # A list walk whose pair grid cannot fill the device (seeds the
            # split-KV knob from ``q_seq``) with a hook large enough to roll
            # and staging candidates that fit (the fact-based flex defaults).
            enable_cute_flash_search(
                spec,
                head_dim=128,
                num_kv=8,
                num_bh=4,
                tensor_4d_heads=4,
                dtype=torch.bfloat16,
                block_size_targets={0: 128, 1: 128},
                tmem_rowmax_compatible=False,
                supports_tensor_4d_tma=False,
                plain_row_body=False,
                has_score_modifiers=True,
                score_modifier_kinds=("flex",),
                device_sm_count=148,
                fast_math=True,
                has_list_walk=True,
                flex_has_score_region=True,
                flex_has_mask_region=True,
                q_seq=1024,
                kv_seq=1024,
                flex_aux_smem_candidates=(16384, 32768),
                flex_prefetch_regs=(1, 2),
                flex_coalesce_steps=(1, 2),
                flex_hook_ops=16,
            )
            return spec

        surfaces = (
            ("mla_192_128_causal", attention_spec(192, head_dim_v=128)),
            ("gqa4_causal_hd128", attention_spec(128, kv_group=4)),
            ("flex_score_walk", flex_spec()),
        )
        for label, spec in surfaces:
            with self.subTest(label):
                env = MagicMock(config_spec=spec)
                heuristic_seeds = CuteFlashAttentionHeuristic.get_seed_configs(
                    env, MagicMock()
                )
                self.assertTrue(heuristic_seeds)
                self.assertEqual(heuristic_seeds, spec.autotune_seed_configs())
                self.assertEqual(spec.compiler_seed_timeout_retry_repetitions, 3)

    def test_cute_flash_normalization_uses_structural_schedule_defaults(self) -> None:
        cases = (
            (64, False, "16/4", 2),
            (64, True, "16/4", 2),
            (128, False, "8/2", 0),
            (128, True, "8/2", 0),
        )
        for head_dim, is_causal, schedule, offset in cases:
            normalized: list[tuple[object, object, object]] = []
            for num_kv in (32, 48, 384):
                spec = ConfigSpec(backend=CuteBackend())
                for block_id, target in enumerate((1, 128, 128)):
                    spec.block_sizes.append(
                        BlockSizeSpec(block_id=block_id, size_hint=target)
                    )
                enable_cute_flash_search(
                    spec,
                    head_dim=head_dim,
                    num_kv=num_kv,
                    block_size_targets={0: 1, 1: 128, 2: 128},
                    dtype=torch.float16,
                    is_causal=is_causal,
                    standard_dense_output=not is_causal,
                    standard_causal_output=is_causal,
                )
                config = helion.Config(block_sizes=[1, 128, 128])
                spec.normalize(config)
                normalized.append(
                    (
                        config.config[FLASH_E2E_SCHEDULE_KEY],
                        config.config[FLASH_E2E_OFFSET_KEY],
                        config.config[FLASH_E2E_OFFSET0_KEY],
                    )
                )
            self.assertEqual(normalized, [(schedule, offset, 0)] * 3)

    def test_seed_flat_config_pairs_skips_invalid_compiler_seed(self) -> None:
        spec = ConfigSpec(backend=TritonBackend())
        spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=1024))
        spec.compiler_seed_configs = [
            helion.Config(block_sizes=["invalid"]),
            helion.Config(block_sizes=[64]),
        ]
        config_gen = spec.create_config_generation()
        messages: list[str] = []

        pairs = config_gen.seed_flat_config_pairs(messages.append)

        self.assertEqual(
            [config.config["block_sizes"] for _flat, config in pairs],
            [[64]],
        )
        self.assertEqual(len(messages), 1)
        self.assertIn("Failed to transfer compiler seed config 1", messages[0])

    @pytest.mark.cpu_only
    def test_compiler_and_user_seeds_share_one_transfer(self) -> None:
        spec = ConfigSpec(backend=TritonBackend())
        spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=1024))
        good = helion.Config(block_sizes=[64])
        # A value normalization rejects, and the structure of another layout
        # with more per-block values than can fit the live layout.
        bad = [
            helion.Config(block_sizes=["invalid"]),
            helion.Config(block_sizes=[8, 8]),
        ]
        spec.compiler_seed_configs = [*bad, good]
        config_gen = spec.create_config_generation()
        for seed in bad:
            self.assertIsNone(config_gen.transfer_seed(seed))
        messages: list[str] = []
        pairs = config_gen.seed_flat_config_pairs(messages.append)
        self.assertEqual(pairs, [config_gen.transfer_seed(good)])
        self.assertEqual(
            [message.split(":")[0] for message in messages],
            [f"Failed to transfer compiler seed config {i}" for i in (1, 2)],
        )
        # A user's seeds take the same transfer.
        messages.clear()
        user_pairs = config_gen.user_seed_flat_config_pairs(
            [*bad, good], messages.append
        )
        self.assertEqual(user_pairs, pairs)
        self.assertEqual(
            [message.split(":")[0] for message in messages],
            [f"Failed to transfer autotune seed config {i}" for i in (1, 2)],
        )
        # Whatever else the transfer raises for a seed skips that seed too,
        # as both lists always did.
        for error in (KeyError("slot"), TypeError("slot"), ValueError("slot")):
            messages.clear()
            with patch.object(config_gen, "flatten", side_effect=error):
                self.assertEqual(config_gen.seed_flat_config_pairs(messages.append), [])
                self.assertEqual(
                    config_gen.user_seed_flat_config_pairs([good], messages.append), []
                )
            self.assertEqual(len(messages), 4)

    def test_execution_default_is_separate_from_autotune_reference(self) -> None:
        spec = ConfigSpec(backend=TritonBackend())
        spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=1024))
        spec.compiler_default_config = helion.Config(
            block_sizes=[64], num_warps=8, num_stages=2
        )

        execution_default = spec.default_config()
        reference = spec.autotune_reference_config()
        config_gen = spec.create_config_generation()
        generated_reference = config_gen.unflatten(config_gen.default_flat())

        self.assertEqual(execution_default.config["block_sizes"], [64])
        self.assertEqual(execution_default.config["num_warps"], 8)
        self.assertEqual(execution_default.config["num_stages"], 2)
        self.assertNotEqual(execution_default, reference)
        self.assertEqual(generated_reference, reference)

    def test_accuracy_baseline_runs_the_execution_default(self) -> None:
        # The autotuning reference produces the baseline only while it is what
        # the kernel runs by default; a promoted execution default (whose
        # arithmetic the fast candidates share) takes over as soon as it
        # differs from the reference -- which then runs as well, to agree
        # with it (``_compute_reference_baseline``).
        reference = helion.Config(block_sizes=[32])
        execution_default = helion.Config(block_sizes=[128])
        for default in (reference, execution_default):
            with self.subTest(default=default):
                provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
                provider.args = ()
                # No precompile pool: the baseline compiles in-process only.
                provider.settings = MagicMock(
                    autotune_baseline_fn=None, autotune_precompile=None
                )
                provider.config_spec = MagicMock()
                provider.config_spec.autotune_reference_config.return_value = reference
                provider.config_spec.default_config.return_value = default
                provider.kernel = MagicMock()
                provider.kernel.env.process_group_name = None
                provider.kernel.compile_config.return_value = lambda: "baseline"

                with patch("helion.autotuner.benchmark_provider.synchronize_device"):
                    output, mutated, post_args = provider._compute_baseline()

                self.assertEqual(output, "baseline")
                self.assertEqual(mutated, [])
                self.assertEqual(post_args, ())
                compiled = [default] if default is reference else [default, reference]
                self.assertEqual(
                    provider.kernel.compile_config.call_args_list,
                    [call(config, allow_print=False) for config in compiled],
                )

    @staticmethod
    def _add_refusing_promoted_default(
        error: Exception,
    ) -> tuple[Any, tuple[torch.Tensor, torch.Tensor], helion.Config]:
        """An untuned ``add`` whose promoted default fails to compile with
        ``error``; returns the bound kernel, its arguments and the autotuning
        reference config."""

        @helion.kernel(autotune_effort="none")
        def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(a)
            for tile in hl.tile(out.size()):
                out[tile] = a[tile] + b[tile]
            return out

        args = (torch.randn([1024], device=DEVICE), torch.randn([1024], device=DEVICE))
        bound = add.bind(args)
        reference = bound.config_spec.autotune_reference_config()
        block = reference.block_sizes[0]
        bound.config_spec.compiler_default_config = helion.Config(
            block_sizes=[block * 2 if block < 512 else 64]
        )
        promoted = bound._unsearched_default_config()
        assert promoted.block_sizes != reference.block_sizes
        compile_config = bound.compile_config

        def refuse_promoted(config: helion.Config, **kwargs: object) -> object:
            if config.block_sizes == promoted.block_sizes:
                raise error
            return compile_config(config, **kwargs)  # pyrefly: ignore[bad-argument-type]

        bound.compile_config = refuse_promoted  # pyrefly: ignore[bad-assignment]
        return bound, args, reference

    @skipIfRefEager("Ref eager mode compiles no config")
    def test_refused_promoted_default_falls_back_to_reference(self) -> None:
        bound, args, reference = self._add_refusing_promoted_default(
            exc.BackendUnsupported("test", "layout")
        )
        backend = type(bound.env.backend)
        with patch.object(backend, "falls_back_from_refused_default", True):
            torch.testing.assert_close(bound(*args), args[0] + args[1])
        self.assertEqual(bound._config.block_sizes, reference.block_sizes)

    @skipIfRefEager("Ref eager mode compiles no config")
    def test_promoted_default_errors_raise_without_fallback(self) -> None:
        bound, args, _ = self._add_refusing_promoted_default(
            exc.BackendUnsupported("test", "layout")
        )
        backend = type(bound.env.backend)
        with (
            patch.object(backend, "falls_back_from_refused_default", False),
            self.assertRaises(exc.BackendUnsupported),
        ):
            bound(*args)
        # An error other than a refusal raises on an opted-in backend too.
        bound, args, _ = self._add_refusing_promoted_default(RuntimeError("bug"))
        with (
            patch.object(backend, "falls_back_from_refused_default", True),
            self.assertRaisesRegex(RuntimeError, "bug"),
        ):
            bound(*args)

    @pytest.mark.cpu_only
    @onlyBackends(["cute"])
    def test_cute_falls_back_from_a_refused_default(self) -> None:
        """An untuned call runs the reference config where CuTe refuses the seed
        that a heuristic promoted, and logs the refusal."""

        @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
        def row_sums(x: torch.Tensor, out: torch.Tensor) -> None:
            for tile in hl.tile(x.size(0)):
                out[tile] = torch.sum(x[tile, :], -1)

        with cpu_render_target():
            bound = cpu_bind(row_sums, (torch.empty(512, 768), torch.empty(512)))
            reference = bound.config_spec.autotune_reference_config()
            (block,) = reference.block_sizes
            bound.config_spec.compiler_default_config = helion.Config(
                block_sizes=[2 * block]
            )
            default = bound._unsearched_default_config()
            self.assertEqual(default.block_sizes, [2 * block])

            def compile_config(config: helion.Config) -> MagicMock:
                if config.block_sizes == default.block_sizes:
                    raise exc.BackendUnsupported("cute", "a layout")
                bound.to_code(config)
                return MagicMock()

            with (
                patch.object(bound, "compile_config", compile_config),
                self.assertLogs("helion.runtime.kernel", "WARNING") as logs,
            ):
                bound.ensure_config_exists(())
        self.assertEqual(bound._config, reference)
        self.assertIn("default config failed to compile", logs.output[0])
        self.assertIn("a layout", logs.output[0])

    def test_should_promote_gate(self) -> None:
        # should_promote() gates a seed's PROMOTION (becoming the autotune-off
        # default) on PROMOTE_TARGETS, independently of where the seed fires.
        env = MagicMock()
        env.device = "cuda"
        all_arches = self._heuristic("all_arches", promote_seed_to_default=True)
        sm90_only = self._heuristic(
            "sm90_only",
            promote_seed_to_default=True,
            PROMOTE_TARGETS=(("cuda", "sm90"),),
        )
        not_promoting = self._heuristic(
            "not_promoting",
            promote_seed_to_default=False,
            PROMOTE_TARGETS=(("cuda", "sm90"),),
        )
        b200_only = self._heuristic(
            "b200_only",
            promote_seed_to_default=True,
            PROMOTE_NAMED_TARGETS=frozenset({("cuda", "NVIDIA B200", "sm100")}),
        )

        # PROMOTE_TARGETS=None promotes without consulting hardware.
        self.assertTrue(all_arches.should_promote(env))
        for name, heuristic, hardware, expected in (
            ("matching arch", sm90_only, HOPPER_HARDWARE, True),
            ("off-target arch", sm90_only, BLACKWELL_HARDWARE, False),
            ("promotion disabled", not_promoting, HOPPER_HARDWARE, False),
            ("matching hardware", b200_only, BLACKWELL_HARDWARE, True),
            (
                "different hardware",
                b200_only,
                dataclasses.replace(GB300_HARDWARE, compute_capability="sm100"),
                False,
            ),
        ):
            with (
                self.subTest(name=name),
                patch("helion._hardware.get_hardware_info", return_value=hardware),
            ):
                self.assertIs(heuristic.should_promote(env), expected)

    def test_should_promote_declines_on_unclassifiable_device(self) -> None:
        # On a device Helion cannot classify (e.g. MTIA), get_hardware_info raises
        # RuntimeError. should_promote must degrade to "do not promote" rather than
        # letting the exception escape and crash compilation.
        env = MagicMock()
        env.device = "mtia"

        sm90_only = self._heuristic(
            "sm90_only",
            promote_seed_to_default=True,
            PROMOTE_TARGETS=(("cuda", "sm90"),),
        )

        with patch(
            "helion._hardware.get_hardware_info",
            side_effect=RuntimeError(
                "No supported GPU or TPU device found. "
                "Helion requires CUDA, ROCm, XPU, or TPU."
            ),
        ):
            self.assertFalse(sm90_only.should_promote(env))

    def test_promotion_specialization_key_tracks_only_exact_name_gates(self) -> None:
        arch_only = self._heuristic(
            "arch_only",
            promote_seed_to_default=True,
            PROMOTE_TARGETS=(("cuda", "sm100"),),
        )
        b200_only = self._heuristic(
            "b200_only",
            promote_seed_to_default=True,
            PROMOTE_NAMED_TARGETS=frozenset({("cuda", "NVIDIA B200", "sm100")}),
        )

        device = torch.device("cuda:0")
        with (
            patch(
                "helion._compiler.autotuner_heuristics.HEURISTICS_BY_BACKEND",
                {"triton": (arch_only,)},
            ),
            patch("helion._hardware.get_hardware_info") as hardware_info,
        ):
            self.assertEqual(
                compiler_promotion_specialization_key("triton", device), ()
            )
            hardware_info.assert_not_called()

        with (
            patch(
                "helion._compiler.autotuner_heuristics.HEURISTICS_BY_BACKEND",
                {"triton": (arch_only, b200_only)},
            ),
            patch(
                "helion._hardware.get_hardware_info",
                side_effect=(
                    BLACKWELL_HARDWARE,
                    GB300_HARDWARE,
                    BLACKWELL_HARDWARE,
                ),
            ) as hardware_info,
        ):
            b200_key = compiler_promotion_specialization_key("triton", device)
            gb300_key = compiler_promotion_specialization_key("triton", device)
            b200_key_again = compiler_promotion_specialization_key("triton", device)
            self.assertEqual(hardware_info.call_count, 3)

        self.assertEqual(b200_key, (("b200_only", "NVIDIA B200"),))
        self.assertEqual(gb300_key, (("b200_only", None),))
        self.assertEqual(b200_key_again, b200_key)

    def test_promotion_key_canonicalizes_indexless_current_device(self) -> None:
        b200_only = self._heuristic(
            "b200_only",
            promote_seed_to_default=True,
            PROMOTE_NAMED_TARGETS=frozenset({("cuda", "NVIDIA B200", "sm100")}),
        )

        devices = (torch.device("cuda:0"), torch.device("cuda:1"))
        hardware_by_device = {
            devices[0]: BLACKWELL_HARDWARE,
            devices[1]: GB300_HARDWARE,
        }
        observed_devices: list[torch.device] = []

        def get_hardware_info(device: torch.device) -> HardwareInfo:
            observed_devices.append(device)
            return hardware_by_device[device]

        with (
            patch(
                "helion._compiler.autotuner_heuristics.HEURISTICS_BY_BACKEND",
                {"triton": (b200_only,)},
            ),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.current_device", side_effect=(0, 1)),
            patch(
                "helion._hardware.get_hardware_info",
                side_effect=get_hardware_info,
            ),
        ):
            indexless = torch.device("cuda")
            b200_key = compiler_promotion_specialization_key("triton", indexless)
            gb300_key = compiler_promotion_specialization_key("triton", indexless)

        self.assertEqual(b200_key, (("b200_only", "NVIDIA B200"),))
        self.assertEqual(gb300_key, (("b200_only", None),))
        self.assertEqual(observed_devices, list(devices))

    def test_promotion_key_cache_tracks_mutated_registry_policy(self) -> None:
        mutable_promotion = self._heuristic(
            "mutable_promotion",
            promote_seed_to_default=True,
            PROMOTE_NAMED_TARGETS=frozenset({("cuda", "NVIDIA B200", "sm100")}),
        )

        device = torch.device("cuda:0")
        with (
            patch(
                "helion._compiler.autotuner_heuristics.HEURISTICS_BY_BACKEND",
                {"triton": (mutable_promotion,)},
            ),
            patch(
                "helion._hardware.get_hardware_info",
                side_effect=(
                    BLACKWELL_HARDWARE,
                    BLACKWELL_HARDWARE,
                    GB300_HARDWARE,
                    GB300_HARDWARE,
                ),
            ) as hardware_info,
        ):
            self.assertEqual(
                compiler_promotion_specialization_key("triton", device),
                (("mutable_promotion", "NVIDIA B200"),),
            )
            mutable_promotion.PROMOTE_NAMED_TARGETS = frozenset(
                {("cuda", "NVIDIA B200", "sm103")}
            )
            self.assertEqual(
                compiler_promotion_specialization_key("triton", device),
                (("mutable_promotion", None),),
            )
            mutable_promotion.PROMOTE_NAMED_TARGETS = frozenset(
                {("cuda", "NVIDIA GB300", "sm100")}
            )
            self.assertEqual(
                compiler_promotion_specialization_key("triton", device),
                (("mutable_promotion", None),),
            )
            mutable_promotion.PROMOTE_NAMED_TARGETS = frozenset(
                {("cuda", "NVIDIA GB300", "sm103")}
            )
            self.assertEqual(
                compiler_promotion_specialization_key("triton", device),
                (("mutable_promotion", "NVIDIA GB300"),),
            )
            mutable_promotion.promote_seed_to_default = False
            self.assertEqual(
                compiler_promotion_specialization_key("triton", device), ()
            )
            self.assertEqual(hardware_info.call_count, 4)

    # Drives the backend-independent rebinding through a kernel pinned to
    # backend="triton", so a cute run would only repeat the Triton job.
    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler seed specialization is not used in ref eager mode")
    def test_compiler_seed_specialization_rebinds_only_eligible_kernels(
        self,
    ) -> None:
        device_num_sm_sensitive = self._heuristic(
            "device_num_sm_sensitive",
            CACHE_SPECIALIZATION_FACTS=frozenset({"device_num_sm"}),
        )
        config_num_sm_sensitive = self._heuristic(
            "config_num_sm_sensitive",
            CACHE_SPECIALIZATION_FACTS=frozenset({"config_num_sm"}),
        )
        input_metadata_sensitive = self._heuristic(
            "input_tensor_metadata_sensitive",
            CACHE_SPECIALIZATION_FACTS=frozenset({"input_tensor_metadata"}),
        )
        unrelated = self._heuristic("unrelated")

        self.assertEqual(
            CuteTcgen05GroupedWorklistHeuristic.CACHE_SPECIALIZATION_FACTS,
            frozenset({"config_num_sm", "input_tensor_metadata"}),
        )
        for heuristic in (
            CuteStridedReductionHeuristic,
            CuteTcgen05ClusterM2Heuristic,
            TritonH100FormulaMatmulHeuristic,
            TritonH100MultiMatmulHeuristic,
            TritonPointwiseSeedHeuristic,
            TritonReductionHeuristic,
        ):
            self.assertEqual(
                heuristic.CACHE_SPECIALIZATION_FACTS,
                frozenset({"device_num_sm"}),
            )

        heuristics = (
            device_num_sm_sensitive,
            config_num_sm_sensitive,
            input_metadata_sensitive,
            unrelated,
        )
        with patch(
            "helion._compiler.autotuner_heuristics.HEURISTICS_BY_BACKEND",
            {"triton": heuristics},
        ):
            for heuristic in heuristics:
                self.assertEqual(
                    compiler_seed_specialization_facts("triton", [heuristic.name]),
                    heuristic.CACHE_SPECIALIZATION_FACTS,
                )

        current_num_sm = 148

        def get_num_sm(
            _device: torch.device,
            *,
            reserved_sms: int = 0,
        ) -> int:
            return max(current_num_sm - reserved_sms, 1)

        x = torch.empty([8], device=DEVICE)
        wider_x = torch.empty([16], device=DEVICE)

        def bind_kernel(
            heuristic_name: str,
            cases: tuple[tuple[tuple[torch.Tensor, ...], int], ...],
            *,
            persistent_reserved_sms: int = 0,
            static_shapes: bool = True,
        ) -> tuple[helion.Kernel, list[Any]]:
            nonlocal current_num_sm

            @helion.kernel(
                backend="triton",
                persistent_reserved_sms=persistent_reserved_sms,
                static_shapes=static_shapes,
            )
            def identity(x: torch.Tensor) -> torch.Tensor:
                out = torch.empty_like(x)
                for tile in hl.tile(x.shape):
                    out[tile] = x[tile]
                return out

            # A binding that ranks its seeds when they are asked for keys the
            # facts of the heuristics eligible for it; one that ranks them at
            # bind (exact input metadata under dynamic shapes) keys those that
            # fired.  Here only ``heuristic_name`` is eligible, and it fires.
            def eligible(
                heuristic: type[AutotunerHeuristic], _env: object, _device_ir: object
            ) -> bool:
                return heuristic.name == heuristic_name

            def seed_configs(env: MagicMock, _device_ir: object) -> list[helion.Config]:
                env.config_spec.autotuner_heuristics = [heuristic_name]
                return []

            bounds = []
            with ExitStack() as stack:
                stack.enter_context(
                    patch(
                        "helion.runtime.kernel.compiler_seed_configs",
                        side_effect=seed_configs,
                    )
                )
                for heuristic in heuristics:
                    stack.enter_context(
                        patch.object(heuristic, "is_eligible", classmethod(eligible))
                    )
                for args, num_sm in cases:
                    current_num_sm = num_sm
                    bounds.append(identity.bind(args))
            return identity, bounds

        def specialization_values(kernel: helion.Kernel, fact: str) -> set[object]:
            results = [
                dict(
                    cast(
                        "tuple[tuple[str, object], ...]",
                        key.compiler_seed_results,
                    )
                )
                for key in kernel._bound_kernels
            ]
            self.assertTrue(all(set(result) == {fact} for result in results))
            return {result[fact] for result in results}

        def assert_bind_case(
            heuristic_name: str,
            cases: tuple[tuple[tuple[torch.Tensor, ...], int], ...],
            *,
            same: tuple[tuple[int, int], ...] = (),
            different: tuple[tuple[int, int], ...] = (),
            fact: str | None = None,
            expected_values: set[object] | None = None,
            persistent_reserved_sms: int = 0,
            static_shapes: bool = True,
        ) -> tuple[helion.Kernel, list[Any]]:
            kernel, bounds = bind_kernel(
                heuristic_name,
                cases,
                persistent_reserved_sms=persistent_reserved_sms,
                static_shapes=static_shapes,
            )
            for first_index, second_index in same:
                self.assertIs(bounds[first_index], bounds[second_index])
            for first_index, second_index in different:
                self.assertIsNot(bounds[first_index], bounds[second_index])
            if fact is None:
                self.assertFalse(
                    any(key.compiler_seed_results for key in kernel._bound_kernels)
                )
            else:
                self.assertEqual(specialization_values(kernel, fact), expected_values)
            return kernel, bounds

        with (
            patch(
                "helion._compiler.autotuner_heuristics.HEURISTICS_BY_BACKEND",
                {"triton": heuristics},
            ),
            patch(
                "helion.runtime.get_num_sm", side_effect=get_num_sm
            ) as get_num_sm_mock,
        ):
            sensitive, (first, second, rebound) = bind_kernel(
                device_num_sm_sensitive.name,
                (((x,), 148), ((x,), 132), ((x,), 148)),
            )

            self.assertIsNot(first, second)
            self.assertIs(rebound, first)
            self.assertEqual(len(sensitive._bound_kernels), 2)
            self.assertEqual(
                specialization_values(sensitive, "device_num_sm"),
                {132, 148},
            )
            self.assertTrue(
                all(not key.extra_results for key in sensitive._bound_kernels)
            )
            first._run = lambda value: value
            second._run = lambda value: value
            current_num_sm = 148
            get_num_sm_calls = get_num_sm_mock.call_count
            with (
                patch.object(sensitive, "bind", wraps=sensitive.bind) as bind,
                patch(
                    "helion.runtime.kernel._find_device",
                    wraps=runtime_find_device,
                ) as find_device,
            ):
                self.assertIs(first(x), x)
                self.assertIs(first(x), x)
            self.assertEqual(bind.call_count, 0)
            self.assertEqual(find_device.call_count, 0)
            self.assertEqual(get_num_sm_mock.call_count, get_num_sm_calls)

            current_num_sm = 132
            different_device = torch.device("cuda", (x.device.index or 0) + 1)
            first._compiler_seed_device_resolver = MagicMock(
                return_value=different_device
            )
            with patch.object(sensitive, "bind", return_value=second) as bind:
                self.assertIs(first(x), x)
            bind.assert_called_once_with((x,))
            self.assertEqual(get_num_sm_mock.call_count, get_num_sm_calls + 1)

            current_num_sm = 148
            same_num_sm_device = torch.device("cuda", (x.device.index or 0) + 2)
            first._compiler_seed_device_resolver = MagicMock(
                return_value=same_num_sm_device
            )
            same_num_sm_calls = get_num_sm_mock.call_count
            with patch.object(sensitive, "bind", wraps=sensitive.bind) as bind:
                self.assertIs(first(x), x)
                calls_after_new_device = get_num_sm_mock.call_count
                self.assertIs(first(x), x)
            bind.assert_called_once_with((x,))
            self.assertEqual(calls_after_new_device, same_num_sm_calls + 2)
            self.assertEqual(get_num_sm_mock.call_count, calls_after_new_device)

            assert_bind_case(
                config_num_sm_sensitive.name,
                (((x,), 148), ((x,), 132)),
                different=((0, 1),),
                fact="config_num_sm",
                expected_values={124, 140},
                persistent_reserved_sms=8,
            )

            _metadata_sensitive, metadata_bounds = assert_bind_case(
                input_metadata_sensitive.name,
                (
                    ((x,), 148),
                    ((wider_x,), 148),
                    ((torch.empty_like(x),), 148),
                ),
                same=((0, 2),),
                different=((0, 1),),
                fact="input_tensor_metadata",
                expected_values={
                    (((("sequence", tuple, 0),), (8,), (1,)),),
                    (((("sequence", tuple, 0),), (16,), (1,)),),
                },
                static_shapes=False,
            )
            first_metadata, second_metadata, _rebound_metadata = metadata_bounds
            first_metadata._run = lambda _value: x
            second_metadata._run = lambda _value: wider_x
            self.assertIs(first_metadata(wider_x), wider_x)

            assert_bind_case(
                input_metadata_sensitive.name,
                (((x,), 148), ((wider_x,), 148)),
                different=((0, 1),),
            )

            for static_shapes, cases in (
                (True, (((x,), 148), ((x,), 132))),
                (False, (((x,), 148), ((wider_x,), 148))),
            ):
                with self.subTest(unrelated_static_shapes=static_shapes):
                    kernel, _bounds = assert_bind_case(
                        unrelated.name,
                        cases,
                        same=((0, 1),),
                        static_shapes=static_shapes,
                    )
                    self.assertEqual(len(kernel._bound_kernels), 1)

    def test_argument_device_resolver_canonicalizes_indexless_cuda(self) -> None:
        resolver = _DeviceResolver.from_values((torch.device("cuda"),))

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.current_device", side_effect=(0, 1)) as current_device,
        ):
            self.assertEqual(
                resolver((torch.device("cuda"),)),
                torch.device("cuda", 0),
            )
            self.assertEqual(
                resolver((torch.device("cuda"),)),
                torch.device("cuda", 1),
            )

        self.assertEqual(current_device.call_count, 2)

    def test_argument_device_resolver_relearns_invalid_mapping_paths(self) -> None:
        cpu = torch.device("cpu")
        meta = torch.device("meta")
        resolver = _DeviceResolver.from_values(({"empty": None, "device": meta},))
        first_path = resolver.path

        self.assertEqual(resolver(({"empty": None, "device": meta},)), meta)
        self.assertEqual(resolver.path, first_path)

        # Moving the selected key invalidates its learned mapping position even
        # when the selected device is unchanged.
        self.assertEqual(resolver(({"device": meta, "empty": None},)), meta)
        reordered_path = resolver.path
        self.assertNotEqual(reordered_path, first_path)

        # A missing key and a changed container type both trigger discovery of
        # the first device under the new structure.
        self.assertEqual(resolver(({"replacement": cpu},)), cpu)
        self.assertEqual(resolver(([None, meta],)), meta)

    def test_input_tensor_metadata_tracks_roles_not_mapping_order(self) -> None:
        narrow = torch.empty_strided((8, 4), (4, 1))
        wide = torch.empty_strided((16, 4), (5, 1))
        original = _input_tensor_metadata(
            ({"lhs": narrow, "rhs": wide},),
        )
        reordered = _input_tensor_metadata(
            ({"rhs": wide, "lhs": narrow},),
        )
        swapped_roles = _input_tensor_metadata(
            ({"rhs": narrow, "lhs": wide},),
        )

        self.assertEqual(original, reordered)
        self.assertNotEqual(original, swapped_roles)
        self.assertEqual(
            {record[0][-1][-1] for record in original},
            {"lhs", "rhs"},
        )

    def test_input_tensor_metadata_tracks_dataclass_field_roles(self) -> None:
        @dataclasses.dataclass
        class Inputs:
            lhs: torch.Tensor
            rhs: torch.Tensor

        narrow = torch.empty_strided((8, 4), (4, 1))
        wide = torch.empty_strided((16, 4), (5, 1))
        original = _input_tensor_metadata((Inputs(narrow, wide),))
        swapped_roles = _input_tensor_metadata((Inputs(wide, narrow),))

        self.assertNotEqual(original, swapped_roles)
        self.assertEqual(
            {record[0][-1][-1] for record in original},
            {"lhs", "rhs"},
        )

    def test_compiler_seed_specialization_is_in_cache_hash(self) -> None:
        bound_keys = [
            BoundKernelInMemoryCacheKey(
                (),
                (),
                compiler_seed_results=(("config_num_sm", num_sm),),
            )
            for num_sm in (132, 148)
        ]

        self.assertNotEqual(bound_keys[0].stable_hash(), bound_keys[1].stable_hash())
        self.assertIn("compiler_seed_results", repr(bound_keys[0]))
        self.assertEqual(
            repr(BoundKernelInMemoryCacheKey((), ())),
            "BoundKernelInMemoryCacheKey(specialization_key=(), extra_results=())",
        )

        common = {
            "specialization_key": (),
            "extra_results": (),
            "kernel_source_hash": "source",
            "hardware": "NVIDIA B200",
            "runtime_name": "13.0",
            "backend": "cute",
        }
        keys = [
            LooseAutotuneCacheKey(
                **common,
                compiler_seed_results=(
                    ("config_num_sm", 148),
                    (
                        "input_tensor_metadata",
                        (((("sequence", tuple, 0),), (size,), (1,)),),
                    ),
                ),
            )
            for size in (8, 16)
        ]

        self.assertNotEqual(keys[0].stable_hash(), keys[1].stable_hash())
        self.assertIn("compiler_seed_results", repr(keys[0]))

        strict_keys = [
            StrictAutotuneCacheKey(
                **common,
                compiler_seed_results=(("config_num_sm", num_sm),),
                helion_key="helion",
                torch_key="torch",
                triton_key="triton",
            )
            for num_sm in (132, 148)
        ]
        self.assertNotEqual(
            strict_keys[0].stable_hash(),
            strict_keys[1].stable_hash(),
        )
        self.assertIn("compiler_seed_results", repr(strict_keys[0]))

    def test_grouped_worklist_compatible_source_tiles_validate_rows(self) -> None:
        valid_cases = (
            (
                [[0, 0, 17, 32], [1, 32, 11, 32]],
                64,
                (TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE,),
            ),
            (
                [[0, 0, 17, 224], [1, 224, 11, 224]],
                448,
                (
                    TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE,
                    TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT,
                ),
            ),
            (
                [[0, 0, 17, 256], [1, 256, 11, 256]],
                512,
                (
                    TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE,
                    TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE,
                ),
            ),
        )
        for rows, packed_m, expected in valid_cases:
            with self.subTest(rows=rows):
                self.assertEqual(
                    tcgen05_grouped_worklist_compatible_source_m_tiles(
                        rows,
                        group_count=2,
                        packed_m=packed_m,
                    ),
                    expected,
                )

        invalid_cases = (
            ("row_count", [[0, 0, 17, 32]], 64),
            ("row_width", [[0, 0, 17], [1, 32, 11, 32]], 64),
            ("non_integer", [[0, 0, object(), 32], [1, 32, 11, 32]], 64),
            ("row_hole", [[0, 0, 17, 32], [1, 64, 11, 32]], 96),
            ("row_overlap", [[0, 0, 17, 64], [1, 32, 11, 64]], 96),
        )
        for name, rows, packed_m in invalid_cases:
            with self.subTest(name=name):
                self.assertEqual(
                    tcgen05_grouped_worklist_compatible_source_m_tiles(
                        rows,
                        group_count=2,
                        packed_m=packed_m,
                    ),
                    (),
                )

    def test_grouped_worklist_reviewed_signature_classifier_is_coarse(self) -> None:
        policy = get_grouped_worklist_target_policy(("cuda", "NVIDIA GB300", "sm103"))
        signatures = policy.reviewed_worklist_rows()
        exact = next(
            rows for rows in signatures if len(rows) == 4 and rows[0][2] == 9884
        )
        packed_m = sum(row[3] for row in exact)
        classifier = _Tcgen05GroupedWorklistCompatibilityClassifier(
            static_group_count=4,
            static_packed_m=packed_m,
            reviewed_rows=signatures,
        )
        worklist = torch.tensor(exact, dtype=torch.int32)
        compatible = tcgen05_grouped_worklist_compatible_source_m_tiles(
            exact,
            group_count=4,
            packed_m=packed_m,
        )

        self.assertEqual(classifier((worklist,)), (compatible, exact))

        def rows_for_tile_counts(
            tile_counts: tuple[int, ...],
        ) -> tuple[tuple[int, int, int, int], ...]:
            rows = []
            start = 0
            for group, count in enumerate(tile_counts):
                stored_m = count * 256
                rows.append((group, start, stored_m, stored_m))
                start += stored_m
            return tuple(rows)

        skew_rows = rows_for_tile_counts((34, 34, 34, 33))
        worklist.copy_(torch.tensor(skew_rows, dtype=torch.int32))
        self.assertEqual(classifier((worklist,)), (compatible, None))

        other_unseen = rows_for_tile_counts((33, 34, 34, 34))
        self.assertEqual(
            classifier((torch.tensor(other_unseen, dtype=torch.int32),)),
            (compatible, None),
        )

        inference_classifier = _Tcgen05GroupedWorklistCompatibilityClassifier(
            static_group_count=4,
            static_packed_m=packed_m,
            reviewed_rows=signatures,
        )
        with torch.inference_mode():
            inference_worklist = torch.tensor(exact, dtype=torch.int32)
        flattened = tuple(value for row in exact for value in row)
        with patch(
            "helion.runtime.cute.launcher._tcgen05_grouped_tensor_mutation_key",
            return_value=("values", flattened),
        ) as mutation_key:
            self.assertEqual(
                inference_classifier((inference_worklist,)),
                (compatible, exact),
            )
        mutation_key.assert_called_once_with(inference_worklist)

    def test_grouped_worklist_seeds_are_packing_compatible_and_ranked(self) -> None:
        spec = ConfigSpec(backend=CuteBackend())
        spec.tcgen05.search_enabled = True
        for block_id, size_hint in enumerate((256, 4096, 4096)):
            spec.block_sizes.append(
                BlockSizeSpec(block_id=block_id, size_hint=size_hint)
            )
        fact = MatmulFact(
            lhs_ndim=2,
            rhs_ndim=3,
            m_block_id=0,
            n_block_id=1,
            k_block_id=2,
            static_m=256,
            static_n=4096,
            static_k=4096,
            lhs_dtype=torch.bfloat16,
            rhs_dtype=torch.bfloat16,
        )
        spec.matmul_facts = [fact]
        env = MagicMock(config_spec=spec)
        self.assertIs(_tcgen05_grouped_fact(env), fact)
        self.assertIs(_tcgen05_grouped_worklist_fact(env), fact)
        dynamic_fact = fact._replace(static_n=None, static_k=None)
        spec.matmul_facts = [dynamic_fact]
        self.assertIsNone(_tcgen05_grouped_fact(env))
        self.assertIs(_tcgen05_grouped_worklist_fact(env), dynamic_fact)
        fp16_fact = fact._replace(
            lhs_dtype=torch.float16,
            rhs_dtype=torch.float16,
        )
        spec.matmul_facts = [fp16_fact]
        self.assertIs(_tcgen05_grouped_fact(env), fp16_fact)
        self.assertIs(_tcgen05_grouped_worklist_fact(env), fp16_fact)
        for lhs_dtype, rhs_dtype in (
            (torch.float32, torch.float32),
            (torch.float16, torch.bfloat16),
        ):
            with self.subTest(lhs_dtype=lhs_dtype, rhs_dtype=rhs_dtype):
                spec.matmul_facts = [
                    fact._replace(lhs_dtype=lhs_dtype, rhs_dtype=rhs_dtype)
                ]
                self.assertIsNone(_tcgen05_grouped_fact(env))
                self.assertIsNone(_tcgen05_grouped_worklist_fact(env))

        families = self._grouped_worklist_seed_families()
        small = families["small_k"]
        k_major = families["source256_k"]
        legacy = families["source224"]
        n_major = families["source256_n"]

        for configs, key, expected in (
            (small, TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY, 52),
            (k_major, TCGEN05_CONSUMER_REGS_CONFIG_KEY, 240),
            (n_major, TCGEN05_CONSUMER_REGS_CONFIG_KEY, 240),
            (legacy, TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY, 8),
            (legacy, TCGEN05_CONSUMER_REGS_CONFIG_KEY, 256),
        ):
            self.assertEqual(configs[0].config[key], expected)
        self.assertNotIn(
            TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY,
            k_major[0].config,
        )
        self.assertEqual(
            n_major[0].config[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY],
            Tcgen05PersistenceModel.CLC_PERSISTENT.value,
        )
        for source_m_tile, configs in (
            (32, small),
            (224, legacy),
            (256, k_major),
            (256, n_major),
        ):
            self.assertTrue(configs)
            self.assertTrue(
                all(
                    config.config[TCGEN05_GROUPED_MODE_CONFIG_KEY]
                    == TCGEN05_GROUPED_MODE_WORKLIST_NM
                    and config.config[TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY]
                    == source_m_tile
                    for config in configs
                )
            )

    def test_grouped_worklist_seed_family_covers_reviewed_variants(self) -> None:
        def block_k(values: dict[str, object]) -> int:
            return cast("list[int]", values["block_sizes"])[2]

        families = self._grouped_worklist_seed_families()
        small = families["small_n"]
        source224 = families["source224"]
        source256 = families["source256_n"]

        small_values = [config.config for config in small]
        self.assertTrue(
            {32, 52}.issubset(
                {
                    values.get(TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY)
                    for values in small_values
                    if block_k(values) == 128
                }
            )
        )
        self.assertTrue(
            any(
                block_k(values) == 128
                and TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY not in values
                for values in small_values
            )
        )
        self.assertTrue(
            {4, 8}.issubset(
                {
                    values.get(TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY)
                    for values in small_values
                    if values.get(TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY) == 20
                }
            )
        )
        self.assertTrue(
            any(
                block_k(values) == 64
                and values.get(TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY) is True
                and TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY not in values
                for values in small_values
            )
        )
        self.assertTrue(
            any(
                values.get(TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY) is not True
                for values in small_values
            )
        )

        source224_values = [config.config for config in source224]
        self.assertEqual(
            {
                values["tcgen05_ab_stages"]
                for values in source224_values
                if values.get(TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY) is not True
            },
            {4, 5, 6, 7},
        )
        self.assertTrue(
            any(
                values.get(TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY) == 8
                and values.get(TCGEN05_CONSUMER_REGS_CONFIG_KEY) == 256
                for values in source224_values
            )
        )
        self.assertTrue(any(block_k(values) == 128 for values in source224_values))

        source256_values = [config.config for config in source256]
        self.assertEqual(
            {
                (block_k(values), values["tcgen05_ab_stages"])
                for values in source256_values
            },
            {(64, 5), (64, 6), (128, 3)},
        )
        self.assertTrue(
            {224, 240, 256}.issubset(
                {
                    values.get(TCGEN05_CONSUMER_REGS_CONFIG_KEY)
                    for values in source256_values
                }
            )
        )
        self.assertTrue(
            {8, 16}.issubset(
                {
                    values.get(TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY)
                    for values in source256_values
                }
            )
        )
        self.assertTrue(
            any(
                values.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
                == Tcgen05PersistenceModel.CLC_PERSISTENT.value
                for values in source256_values
            )
        )

    def test_grouped_worklist_automatic_seed_cap_round_robins_families(self) -> None:
        families = [
            [helion.Config(block_sizes=[family, index]) for index in range(length)]
            for family, length in ((1, 6), (2, 4), (3, 3))
        ]

        configs = _bounded_grouped_worklist_seed_families(families)
        self.assertEqual(len(configs), _TCGEN05_GROUPED_WORKLIST_AUTOMATIC_SEED_LIMIT)
        self.assertEqual(
            configs,
            [
                families[0][0],
                families[1][0],
                families[2][0],
                families[0][1],
                families[1][1],
                families[2][1],
                families[0][2],
                families[1][2],
            ],
        )
        preferred = families[1][3]
        self.assertEqual(
            _bounded_grouped_worklist_seed_families(
                families,
                preferred_config=preferred,
            )[0],
            preferred,
        )
        missing = helion.Config(block_sizes=[4, 0])
        for candidate_families in (families, [[], []]):
            with self.assertRaisesRegex(ValueError, "preferred_config"):
                _bounded_grouped_worklist_seed_families(
                    candidate_families,
                    preferred_config=missing,
                )

    def test_grouped_worklist_clc_requires_full_physical_n_tile(self) -> None:
        configs = _tcgen05_grouped_worklist_seed_family(
            groups=8,
            packed_m=20_480,
            n=416,
            k=192,
            b_major="n",
            source_m_tile=256,
            num_sm=148,
            target_policy=get_grouped_worklist_target_policy(None),
        )[0]

        self.assertTrue(configs)
        self.assertTrue(
            all(
                config.config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
                != Tcgen05PersistenceModel.CLC_PERSISTENT.value
                for config in configs
            )
        )
        self.assertNotEqual(
            configs[0].config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY),
            Tcgen05PersistenceModel.CLC_PERSISTENT.value,
        )

    def test_grouped_worklist_clc_respects_cuda_grid_z_limit(self) -> None:
        for m_tiles, n_tiles, expect_clc in (
            (257, 255, True),
            (258, 255, False),
        ):
            with self.subTest(
                m_tiles=m_tiles,
                n_tiles=n_tiles,
                expect_clc=expect_clc,
            ):
                configs = _tcgen05_grouped_worklist_seed_family(
                    groups=1,
                    packed_m=m_tiles * 256,
                    n=n_tiles * 256,
                    k=65_536,
                    b_major="n",
                    source_m_tile=256,
                    num_sm=148,
                    target_policy=get_grouped_worklist_target_policy(None),
                )[0]
                clc_configs = [
                    config
                    for config in configs
                    if config.config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
                    == Tcgen05PersistenceModel.CLC_PERSISTENT.value
                ]

                self.assertEqual(bool(clc_configs), expect_clc)
                self.assertEqual(
                    m_tiles * n_tiles
                    <= TCGEN05_GROUPED_RUNTIME_DIRECT_CLC_MAX_CLUSTERS,
                    expect_clc,
                )
                if expect_clc:
                    self.assertEqual(
                        configs[0].config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY),
                        Tcgen05PersistenceModel.CLC_PERSISTENT.value,
                    )
                else:
                    self.assertNotEqual(
                        configs[0].config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY),
                        Tcgen05PersistenceModel.CLC_PERSISTENT.value,
                    )

    def test_grouped_worklist_sm103_target_policy_is_exact(self) -> None:
        gb300_identity = ("cuda", "NVIDIA GB300", "sm103")
        policy = get_grouped_worklist_target_policy(gb300_identity)
        expected_tunings = {
            (4, 6144, 7168, "k", 256, 135, 135, 152): (256, 8),
            (4, 7168, 3072, "n", 256, 131, 131, 152): (256, 32),
            (4, 7168, 3072, "k", 256, 131, 131, 152): (232, 32),
            (8, 7168, 3072, "k", 256, 140, 140, 152): (240, 8),
            (4, 4096, 4096, "k", 256, 139, 139, 152): (224, 16),
            (4, 4096, 2048, "k", 256, 128, 128, 152): (240, 1),
            (8, 6144, 7168, "k", 256, 152, 152, 152): (240, 8),
            (8, 4096, 4096, "k", 256, 135, 135, 152): (256, 32),
            (8, 4096, 2048, "k", 256, 127, 129, 152): (256, 1),
        }
        self.assertEqual(
            {
                (
                    tuning.workload.groups,
                    tuning.workload.n,
                    tuning.workload.k,
                    tuning.workload.b_major,
                    tuning.workload.source_m_tile,
                    tuning.workload.source_tiles_min,
                    tuning.workload.source_tiles_max,
                    tuning.workload.num_sm,
                ): (
                    tuning.consumer_regs,
                    tuning.l2_swizzle_size,
                )
                for tuning in policy.tunings
            },
            expected_tunings,
        )
        reviewed_rows = policy.reviewed_worklist_rows()
        self.assertEqual(len(reviewed_rows), 8)
        self.assertIn(
            (
                (0, 0, 9884, 9984),
                (1, 9984, 9459, 9472),
                (2, 19456, 7801, 7936),
                (3, 27392, 7007, 7168),
            ),
            reviewed_rows,
        )
        self.assertIn(
            (
                (0, 0, 5102, 5120),
                (1, 5120, 5282, 5376),
                (2, 10496, 4858, 4864),
                (3, 15360, 5084, 5120),
                (4, 20480, 3629, 3840),
                (5, 24320, 4660, 4864),
                (6, 29184, 5076, 5120),
                (7, 34304, 4548, 4608),
            ),
            reviewed_rows,
        )
        self.assertEqual(
            grouped_worklist_target_identities(),
            frozenset(
                {
                    ("cuda", "NVIDIA B200", "sm100"),
                    gb300_identity,
                }
            ),
        )
        self.assertEqual(
            _TCGEN05_GROUPED_SUPPORTED_CAPABILITIES,
            frozenset({"sm100", "sm103"}),
        )
        self.assertFalse(
            get_grouped_worklist_target_policy(("cuda", "NVIDIA B200", "sm100")).tunings
        )
        for mismatched_identity in (
            ("rocm", "NVIDIA GB300", "sm103"),
            ("cuda", "NVIDIA GB300 NVL72", "sm103"),
            ("cuda", "NVIDIA GB300", "sm100"),
            None,
        ):
            self.assertFalse(
                get_grouped_worklist_target_policy(mismatched_identity).tunings
            )

        tuning_by_key = {
            (
                tuning.workload.groups,
                tuning.workload.n,
                tuning.workload.k,
                tuning.workload.b_major,
                tuning.workload.source_m_tile,
                tuning.workload.source_tiles_min,
                tuning.workload.source_tiles_max,
                tuning.workload.num_sm,
            ): tuning
            for tuning in policy.tunings
        }
        for workload_key, (consumer_regs, l2_swizzle_size) in expected_tunings.items():
            groups, n, k, b_major, source_m_tile, source_tiles_min, _, num_sm = (
                workload_key
            )
            with self.subTest(workload=workload_key):
                selected = _tcgen05_grouped_worklist_seed_family(
                    groups=groups,
                    packed_m=source_tiles_min * source_m_tile,
                    n=n,
                    k=k,
                    b_major=cast("Any", b_major),
                    source_m_tile=source_m_tile,
                    num_sm=num_sm,
                    target_policy=policy,
                    worklist_rows=tuning_by_key[
                        workload_key
                    ].workload.reviewed_worklist_rows,
                )[0][0].config
                self.assertEqual(
                    selected,
                    self._expected_grouped_worklist_clc_config(
                        consumer_regs,
                        l2_swizzle_size,
                    ),
                )

    def test_grouped_worklist_target_envelopes_fall_back_exactly(self) -> None:
        gb300_identity = ("cuda", "NVIDIA GB300", "sm103")
        row3_rows = next(
            tuning.workload.reviewed_worklist_rows
            for tuning in get_grouped_worklist_target_policy(gb300_identity).tunings
            if tuning.workload.groups == 4
            and tuning.workload.n == 4096
            and tuning.workload.k == 2048
        )
        row3: dict[str, Any] = {
            "groups": 4,
            "packed_m": 128 * 256,
            "n": 4096,
            "k": 2048,
            "b_major": "k",
            "source_m_tile": 256,
            "num_sm": 152,
        }
        perturbations = (
            {"groups": 5},
            {"n": 4352},
            {"k": 2112},
            {"b_major": "n"},
            {"source_m_tile": 224, "packed_m": 128 * 224},
            {"packed_m": 127 * 256},
            {"num_sm": 151},
        )
        for perturbation in perturbations:
            arguments = {**row3, **perturbation}
            with self.subTest(perturbation=perturbation):
                generic = self._grouped_worklist_configs_from_arguments(arguments)
                off_profile = self._grouped_worklist_configs_from_arguments(
                    arguments,
                    gb300_identity,
                    row3_rows,
                )
                self.assertEqual(off_profile, generic)

        for mismatched_identity in (
            ("rocm", "NVIDIA GB300", "sm103"),
            ("cuda", "NVIDIA GB300 NVL72", "sm103"),
            ("cuda", "NVIDIA GB300", "sm100"),
        ):
            with self.subTest(hardware_identity=mismatched_identity):
                self.assertEqual(
                    self._grouped_worklist_configs_from_arguments(
                        row3,
                        mismatched_identity,
                        row3_rows,
                    ),
                    self._grouped_worklist_configs_from_arguments(row3),
                )

    def test_grouped_worklist_target_policy_rejects_malformed_tuning(self) -> None:
        valid_workload: dict[str, Any] = {
            "groups": 4,
            "n": 4096,
            "k": 4096,
            "b_major": "k",
            "source_m_tile": 256,
            "source_tiles_min": 128,
            "source_tiles_max": 128,
            "num_sm": 152,
        }
        for override, message in (
            ({"groups": 0}, "positive integers"),
            ({"b_major": "x"}, "B major"),
            ({"source_m_tile": 16}, "source M tile"),
            ({"n": 33}, "N must be divisible by 32"),
            ({"source_tiles_min": 0}, "positive integers"),
            (
                {"source_tiles_min": 129, "source_tiles_max": 128},
                "ordered and inclusive",
            ),
        ):
            with (
                self.subTest(override=override),
                self.assertRaisesRegex(ValueError, message),
            ):
                GroupedWorklistWorkload(**cast("Any", {**valid_workload, **override}))

        workload = GroupedWorklistWorkload(**cast("Any", valid_workload))
        valid_tuning: dict[str, Any] = {
            "workload": workload,
            "consumer_regs": 240,
            "l2_swizzle_size": 1,
            "clc": False,
        }
        for override, message in (
            ({"block_k": 32}, "block K"),
            ({"consumer_regs": 128}, "consumer register"),
            ({"l2_swizzle_size": 3}, "L2 swizzle"),
            ({"ab_stages": 0}, "AB stages"),
            ({"ab_stages": 8}, "AB stages"),
            ({"runtime_direct": 1}, "scheduler flags"),
            ({"clc": 1}, "scheduler flags"),
            ({"reserved_sms": 0}, "reserved SM count"),
            ({"reserved_sms": 151}, "reserved SM count"),
            ({"reserved_sms": 10_000}, "reserved SM count"),
            (
                {"runtime_direct": False, "l2_swizzle_size": 8},
                "panel swizzles require",
            ),
            (
                {
                    "workload": dataclasses.replace(workload, k=96),
                    "block_k": 64,
                },
                "must divide workload K",
            ),
        ):
            with (
                self.subTest(override=override),
                self.assertRaisesRegex(ValueError, message),
            ):
                GroupedWorklistTuning(**cast("Any", {**valid_tuning, **override}))

        valid_clc = {**valid_tuning, "clc": True}
        for override, message in (
            ({"runtime_direct": False}, "requires runtime_direct"),
            ({"reserved_sms": 1}, "cannot reserve SMs"),
            (
                {
                    "workload": dataclasses.replace(
                        workload,
                        source_m_tile=32,
                    )
                },
                "two-CTA source M tile",
            ),
            (
                {"workload": dataclasses.replace(workload, n=4032)},
                "N divisible by 256",
            ),
            (
                {
                    "workload": dataclasses.replace(
                        workload,
                        source_tiles_min=1,
                        source_tiles_max=1,
                    )
                },
                "at least one device wave",
            ),
            (
                {
                    "workload": dataclasses.replace(
                        workload,
                        n=256,
                        source_tiles_min=152,
                        source_tiles_max=65_536,
                    )
                },
                "runtime grid limit",
            ),
        ):
            with (
                self.subTest(override=override),
                self.assertRaisesRegex(ValueError, message),
            ):
                GroupedWorklistTuning(**cast("Any", {**valid_clc, **override}))

    def test_grouped_worklist_target_policy_rejects_overlapping_envelopes(
        self,
    ) -> None:
        base = GroupedWorklistWorkload(
            groups=8,
            n=4096,
            k=2048,
            b_major="k",
            source_m_tile=256,
            source_tiles_min=127,
            source_tiles_max=129,
            num_sm=152,
        )

        def tuning(workload: GroupedWorklistWorkload) -> GroupedWorklistTuning:
            return GroupedWorklistTuning(
                workload=workload,
                consumer_regs=240,
                l2_swizzle_size=1,
                clc=False,
            )

        with self.assertRaisesRegex(ValueError, "immutable tuple"):
            GroupedWorklistTargetPolicy(tunings=cast("Any", [tuning(base)]))
        with self.assertRaisesRegex(ValueError, "must not overlap"):
            GroupedWorklistTargetPolicy(
                tunings=(
                    tuning(base),
                    tuning(
                        dataclasses.replace(
                            base,
                            source_tiles_min=129,
                            source_tiles_max=131,
                        )
                    ),
                )
            )
        GroupedWorklistTargetPolicy(
            tunings=(
                tuning(base),
                tuning(
                    dataclasses.replace(
                        base,
                        source_tiles_min=130,
                        source_tiles_max=131,
                    )
                ),
            )
        )
        exact_rows = tuple((group, group * 4096, 4096, 4096) for group in range(8))
        different_rows = (
            (0, 0, 3840, 3840),
            *(
                tuple((group, 3840 + (group - 1) * 4096, 4096, 4096))
                for group in range(1, 7)
            ),
            (7, 28416, 4352, 4352),
        )
        GroupedWorklistTargetPolicy(
            tunings=(
                tuning(dataclasses.replace(base, reviewed_worklist_rows=exact_rows)),
                tuning(
                    dataclasses.replace(
                        base,
                        reviewed_worklist_rows=different_rows,
                    )
                ),
            )
        )

    def test_grouped_worklist_exact_target_seed_precedes_generic_branches(self) -> None:
        rows = tuple((group, group * 256, 256, 256) for group in range(16))
        tuning = GroupedWorklistTuning(
            workload=GroupedWorklistWorkload(
                groups=16,
                n=256,
                k=256,
                b_major="k",
                source_m_tile=256,
                source_tiles_min=16,
                source_tiles_max=16,
                num_sm=8,
                reviewed_worklist_rows=rows,
            ),
            consumer_regs=256,
            l2_swizzle_size=4,
        )

        selected = _tcgen05_grouped_worklist_seed_family(
            groups=16,
            packed_m=16 * 256,
            n=256,
            k=256,
            b_major="k",
            source_m_tile=256,
            num_sm=8,
            target_policy=GroupedWorklistTargetPolicy(tunings=(tuning,)),
            worklist_rows=rows,
        )[0][0].config

        self.assertEqual(
            selected,
            self._expected_grouped_worklist_clc_config(256, 4),
        )

    def test_grouped_worklist_seed_configs_forward_exact_hardware_identity(
        self,
    ) -> None:
        from helion._compiler.cute.cute_mma import Tcgen05GroupedWorklistAnalysis
        from helion._compiler.cute.cute_mma import Tcgen05GroupedWorklistSeedFacts

        spec = ConfigSpec(
            backend=CuteBackend(),
            target_device_capability=(10, 3),
            num_sm=152,
        )
        for block_id, size_hint, min_size, max_size in (
            (0, 256, 256, 256),
            (1, 4096, 128, 128),
            (2, 2048, 64, 128),
        ):
            spec.block_sizes.append(
                BlockSizeSpec(
                    block_id=block_id,
                    size_hint=size_hint,
                    min_size=min_size,
                    max_size=max_size,
                )
            )
        fact = MatmulFact(
            lhs_ndim=2,
            rhs_ndim=3,
            m_block_id=0,
            n_block_id=1,
            k_block_id=2,
            static_m=256,
            static_n=4096,
            static_k=2048,
            lhs_dtype=torch.bfloat16,
            rhs_dtype=torch.bfloat16,
        )
        seed_facts = Tcgen05GroupedWorklistSeedFacts(
            groups_hint=8,
            packed_m_hint=128 * 256,
            n_hint=4096,
            k_hint=2048,
            b_major="k",
            device_split_sizes=False,
        )
        analysis = Tcgen05GroupedWorklistAnalysis(
            seed_facts=seed_facts,
            metadata_tensor=MagicMock(),
            packed_tensor=MagicMock(),
            grouped_tensor=MagicMock(),
        )
        env = MagicMock(device=torch.device("cuda:0"), config_spec=spec)
        device_ir = MagicMock()
        reviewed_rows = next(
            tuning.workload.reviewed_worklist_rows
            for tuning in get_grouped_worklist_target_policy(
                ("cuda", "NVIDIA GB300", "sm103")
            ).tunings
            if tuning.workload.groups == 8
            and tuning.workload.n == 4096
            and tuning.workload.k == 2048
        )
        assert reviewed_rows is not None

        with (
            patch.object(
                CuteTcgen05GroupedWorklistHeuristic,
                "_eligible_inputs",
                return_value=(fact, analysis),
            ),
            patch(
                "helion._compiler.cute.autotune.heuristics.cute."
                "_tcgen05_grouped_worklist_source_analysis",
                return_value=((256,), reviewed_rows),
            ),
            patch(
                "helion._hardware.get_hardware_info",
                return_value=GB300_HARDWARE,
            ) as hardware_info,
            patch(
                "helion._compiler.cute.autotune.heuristics.cute."
                "get_grouped_worklist_target_policy",
                wraps=get_grouped_worklist_target_policy,
            ) as policy_lookup,
        ):
            configs = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                env,
                device_ir,
            )

        hardware_info.assert_called_once_with(torch.device("cuda:0"))
        policy_lookup.assert_called_once_with(("cuda", "NVIDIA GB300", "sm103"))
        self.assertEqual(
            configs[0].config,
            self._expected_grouped_worklist_clc_config(256, 1),
        )

        with (
            patch.object(
                CuteTcgen05GroupedWorklistHeuristic,
                "_eligible_inputs",
                return_value=(fact, analysis),
            ),
            patch(
                "helion._compiler.cute.autotune.heuristics.cute."
                "_tcgen05_grouped_worklist_source_analysis",
                return_value=((256,), None),
            ),
            patch(
                "helion._hardware.get_hardware_info",
                side_effect=RuntimeError("unclassified device"),
            ),
        ):
            unclassified = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                env,
                device_ir,
            )
        self.assertEqual(
            unclassified,
            _tcgen05_grouped_worklist_seed_family(
                groups=8,
                packed_m=128 * 256,
                n=4096,
                k=2048,
                b_major="k",
                source_m_tile=256,
                num_sm=152,
                target_policy=get_grouped_worklist_target_policy(None),
            )[0][:_TCGEN05_GROUPED_WORKLIST_AUTOMATIC_SEED_LIMIT],
        )

        same_arch_unknown_product = dataclasses.replace(
            GB300_HARDWARE,
            hardware_name="NVIDIA future sm103",
        )
        device_split_analysis = dataclasses.replace(
            analysis,
            seed_facts=seed_facts._replace(device_split_sizes=True),
        )
        with (
            patch.object(
                CuteTcgen05GroupedWorklistHeuristic,
                "_eligible_inputs",
                return_value=(fact, device_split_analysis),
            ),
            patch(
                "helion._compiler.cute.autotune.heuristics.cute."
                "_tcgen05_grouped_worklist_source_analysis",
                return_value=((224, 256), None),
            ),
            patch(
                "helion._hardware.get_hardware_info",
                return_value=GB300_HARDWARE,
            ) as device_split_hardware_info,
            patch(
                "helion._compiler.cute.autotune.heuristics.cute."
                "get_grouped_worklist_target_policy",
                wraps=get_grouped_worklist_target_policy,
            ) as device_split_policy_lookup,
        ):
            device_split_configs = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                env,
                device_ir,
            )
        device_split_hardware_info.assert_not_called()
        device_split_policy_lookup.assert_called_once_with(None)
        self.assertEqual(
            device_split_configs[1].config[
                TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY
            ],
            256,
        )
        self.assertEqual(
            device_split_configs[1].config[TCGEN05_CONSUMER_REGS_CONFIG_KEY],
            240,
        )
        self.assertTrue(
            all(
                config.config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
                != Tcgen05PersistenceModel.CLC_PERSISTENT.value
                for config in device_split_configs
            )
        )

        with patch(
            "helion._hardware.get_hardware_info",
            side_effect=(GB300_HARDWARE, same_arch_unknown_product),
        ):
            gb300_cache_key = compiler_promotion_specialization_key(
                "cute",
                torch.device("cuda:0"),
            )
            unknown_cache_key = compiler_promotion_specialization_key(
                "cute",
                torch.device("cuda:0"),
            )
        self.assertEqual(
            gb300_cache_key,
            ((CuteTcgen05GroupedWorklistHeuristic.name, "NVIDIA GB300"),),
        )
        self.assertEqual(
            unknown_cache_key,
            ((CuteTcgen05GroupedWorklistHeuristic.name, None),),
        )

    def test_grouped_worklist_seeds_filter_unreachable_block_k(self) -> None:
        configs = _tcgen05_grouped_worklist_seed_family(
            groups=8,
            packed_m=8 * 4096,
            n=4096,
            k=2048,
            b_major="n",
            source_m_tile=256,
            num_sm=148,
            target_policy=get_grouped_worklist_target_policy(None),
        )[0]

        for block_k in (64, 128):
            spec = ConfigSpec(backend=CuteBackend())
            for block_id, value in enumerate((256, 128, block_k)):
                spec.block_sizes.append(
                    BlockSizeSpec(
                        block_id=block_id,
                        size_hint=value,
                        min_size=value,
                        max_size=value,
                    )
                )
            reachable = _filter_reachable_block_size_configs(spec, configs)
            self.assertTrue(reachable)
            self.assertTrue(
                all(
                    cast("list[int]", config.config["block_sizes"])[2] == block_k
                    for config in reachable
                )
            )
        bk128_only = ConfigSpec(
            backend=CuteBackend(),
            target_device_capability=(10, 0),
        )
        bk128_only.tcgen05.search_enabled = True
        for block_id, value in enumerate((256, 128, 128)):
            bk128_only.block_sizes.append(
                BlockSizeSpec(
                    block_id=block_id,
                    size_hint=value,
                    min_size=value,
                    max_size=value,
                )
            )
        bk128_only.matmul_facts = [
            MatmulFact(
                lhs_ndim=2,
                rhs_ndim=3,
                m_block_id=0,
                n_block_id=1,
                k_block_id=2,
                static_m=256,
                static_n=None,
                static_k=None,
                lhs_dtype=torch.bfloat16,
                rhs_dtype=torch.bfloat16,
            )
        ]
        env = MagicMock(config_spec=bk128_only)
        analysis = MagicMock()
        analysis.seed_facts.groups_hint = 1
        analysis.seed_facts.packed_m_hint = 256
        analysis.seed_facts.n_hint = 128
        analysis.seed_facts.k_hint = 128
        with (
            patch(
                "helion._compiler.cute.autotune.heuristics.cute."
                "tcgen05_runtime_n_ptx_compatible",
                return_value=True,
            ),
            patch(
                "helion._compiler.cute.cute_mma.analyze_tcgen05_grouped_worklist",
                return_value=analysis,
            ),
        ):
            self.assertEqual(
                CuteTcgen05GroupedWorklistHeuristic._eligible_inputs(env, MagicMock()),
                (bk128_only.matmul_facts[0], analysis),
            )
            bk128_only.target_device_capability = (10, 3)
            self.assertEqual(
                CuteTcgen05GroupedWorklistHeuristic._eligible_inputs(env, MagicMock()),
                (bk128_only.matmul_facts[0], analysis),
            )
            bk128_only.target_device_capability = (10, 4)
            self.assertIsNone(
                CuteTcgen05GroupedWorklistHeuristic._eligible_inputs(env, MagicMock())
            )
            bk128_only.target_device_capability = (10, 3)
            bk128_only.matmul_facts = [bk128_only.matmul_facts[0]._replace(static_n=33)]
            self.assertIsNone(
                CuteTcgen05GroupedWorklistHeuristic._eligible_inputs(env, MagicMock())
            )
            bk128_only.matmul_facts = [
                bk128_only.matmul_facts[0]._replace(static_n=None)
            ]
            self.assertEqual(
                CuteTcgen05GroupedWorklistHeuristic._eligible_inputs(env, MagicMock()),
                (bk128_only.matmul_facts[0], analysis),
            )

    def test_grouped_worklist_seed_only_controls_survive_flattening(self) -> None:
        spec = ConfigSpec(backend=CuteBackend())
        spec.tcgen05.search_enabled = True
        spec.allowed_pid_types = ("flat",)
        families = self._grouped_worklist_seed_families()
        spec.compiler_seed_configs = [
            *families["small_k"],
            *families["source256_n"],
            *families["source256_k"],
        ]
        fields = surface.flat_fields(spec._cute_tcgen05_config)

        def enum(key: str) -> EnumFragment:
            fragment = fields[key]
            self.assertIsInstance(fragment, EnumFragment)
            return cast("EnumFragment", fragment)

        ab_stages = cast("IntegerFragment", fields["tcgen05_ab_stages"])
        self.assertIsInstance(ab_stages, IntegerFragment)
        grouped_mode = enum(TCGEN05_GROUPED_MODE_CONFIG_KEY)
        runtime_direct = enum(TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY)
        reserved = enum(TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY)
        consumer_regs = enum(TCGEN05_CONSUMER_REGS_CONFIG_KEY)
        strategy = enum(TCGEN05_STRATEGY_CONFIG_KEY)
        persistence = enum(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
        scheduler_warps = enum(TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY)
        source_m_tile = enum(TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY)
        l2_swizzle = enum(TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY)
        pid_type = enum("pid_type")
        seed_ab_stages = max(
            cast("int", seed.config["tcgen05_ab_stages"])
            for seed in spec.compiler_seed_configs
        )
        self.assertGreater(seed_ab_stages, ab_stages.high)
        self.assertEqual(ab_stages.default(), 2)
        self.assertEqual(ab_stages.cardinality(), 2)
        self.assertEqual(ab_stages.search_values(), [1, 2])
        self.assertEqual(ab_stages.dim(), 1)
        self.assertEqual(ab_stages.encode(seed_ab_stages), [float(seed_ab_stages)])
        self.assertEqual(ab_stages.pattern_neighbors(seed_ab_stages), [2, 1])
        self.assertEqual(
            ab_stages.differential_mutation(seed_ab_stages, 1, 1),
            seed_ab_stages,
        )
        self.assertEqual(ab_stages.differential_mutation(seed_ab_stages, 1, 2), 2)
        self.assertEqual(ab_stages.differential_mutation(seed_ab_stages, 2, 1), 2)
        self.assertTrue(all(ab_stages.random() in (1, 2) for _ in range(32)))
        self.assertEqual(grouped_mode.search_choices, (None,))
        self.assertEqual(runtime_direct.search_choices, (False,))
        self.assertIn(52, reserved.choices)
        self.assertEqual(
            reserved.search_choices,
            TCGEN05_GROUPED_STATIC_RESERVED_SMS_SEARCH_CHOICES,
        )
        self.assertEqual(consumer_regs.search_choices, (256,))
        self.assertEqual(
            strategy.search_choices,
            (Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value,),
        )
        self.assertIn(Tcgen05PersistenceModel.CLC_PERSISTENT.value, persistence.choices)
        self.assertEqual(
            scheduler_warps.search_choices,
            (0,),
        )
        self.assertEqual(set(source_m_tile.choices), {None, 32, 256})
        self.assertEqual(source_m_tile.search_choices, (None,))
        self.assertIn(16, l2_swizzle.choices)
        self.assertEqual(l2_swizzle.search_choices, (1, 2, 4, 8))
        self.assertEqual(pid_type.search_choices, ("flat",))

    def test_grouped_worklist_primary_promotes_on_supported_blackwell_arches(
        self,
    ) -> None:
        spec = ConfigSpec(backend=CuteBackend())
        spec.tcgen05.search_enabled = True
        for block_id, size_hint in enumerate((256, 256, 128)):
            spec.block_sizes.append(
                BlockSizeSpec(block_id=block_id, size_hint=size_hint)
            )
        static_fact = MatmulFact(
            lhs_ndim=2,
            rhs_ndim=2,
            m_block_id=0,
            n_block_id=1,
            k_block_id=2,
            static_m=256,
            static_n=256,
            static_k=128,
            lhs_dtype=torch.bfloat16,
            rhs_dtype=torch.bfloat16,
        )
        spec.matmul_facts = [static_fact]
        env = MagicMock(device=DEVICE, config_spec=spec)
        for hardware in (BLACKWELL_HARDWARE, GB300_HARDWARE):
            with (
                self.subTest(compute_capability=hardware.compute_capability),
                patch(
                    "helion._compiler.cute.autotune.heuristics.cute."
                    "tcgen05_runtime_n_ptx_compatible",
                    return_value=True,
                ),
                patch("helion._hardware.get_hardware_info", return_value=hardware),
            ):
                for dtype in (torch.bfloat16, torch.float16):
                    with self.subTest(dtype=dtype):
                        spec.matmul_facts = [
                            static_fact._replace(lhs_dtype=dtype, rhs_dtype=dtype)
                        ]
                        self.assertTrue(
                            CuteTcgen05GroupedWorklistHeuristic.should_promote(env)
                        )
                        spec.matmul_facts = [
                            spec.matmul_facts[0]._replace(static_k=None)
                        ]
                        self.assertFalse(
                            CuteTcgen05GroupedWorklistHeuristic.should_promote(env)
                        )
                for lhs_dtype, rhs_dtype in (
                    (torch.float32, torch.float32),
                    (torch.float16, torch.bfloat16),
                ):
                    with self.subTest(lhs_dtype=lhs_dtype, rhs_dtype=rhs_dtype):
                        spec.matmul_facts = [
                            static_fact._replace(
                                lhs_dtype=lhs_dtype, rhs_dtype=rhs_dtype
                            )
                        ]
                        self.assertFalse(
                            CuteTcgen05GroupedWorklistHeuristic.should_promote(env)
                        )

    def test_grouped_worklist_gb300_target_override_requires_exact_rows(self) -> None:
        gb300_identity = ("cuda", "NVIDIA GB300", "sm103")
        exact_rows = (
            (0, 0, 2870, 3072),
            (1, 3072, 4080, 4096),
            (2, 7168, 4999, 5120),
            (3, 12288, 3466, 3584),
            (4, 15872, 3666, 3840),
            (5, 19712, 5006, 5120),
            (6, 24832, 3336, 3584),
            (7, 28416, 4261, 4352),
        )
        balanced_rows = tuple((group, group * 4096, 4096, 4096) for group in range(8))
        kwargs = {
            "groups": 8,
            "packed_m": 128 * 256,
            "n": 4096,
            "k": 2048,
            "b_major": "k",
            "source_m_tile": 256,
            "num_sm": 152,
        }
        exact_ranked = self._grouped_worklist_configs_from_arguments(
            kwargs,
            gb300_identity,
            exact_rows,
        )
        same_total_ranked = self._grouped_worklist_configs_from_arguments(
            kwargs,
            gb300_identity,
            balanced_rows,
        )
        generic_ranked = self._grouped_worklist_configs_from_arguments(kwargs)

        self.assertNotEqual(exact_ranked[0], generic_ranked[0])
        self.assertEqual(same_total_ranked, generic_ranked)

    @onlyBackends(["cute"])
    def test_grouped_worklist_gb300_reviewed_signature_rebinds(self) -> None:
        def rows_for_tile_counts(
            tile_counts: tuple[int, ...],
        ) -> tuple[tuple[int, int, int, int], ...]:
            rows = []
            start = 0
            for group, count in enumerate(tile_counts):
                stored_m = count * 256
                rows.append((group, start, stored_m, stored_m))
                start += stored_m
            return tuple(rows)

        exact_rows = rows_for_tile_counts((1, 2, 2, 3))
        skew_rows = rows_for_tile_counts((3, 2, 2, 1))
        policy = GroupedWorklistTargetPolicy(
            tunings=(
                GroupedWorklistTuning(
                    workload=GroupedWorklistWorkload(
                        groups=4,
                        n=256,
                        k=128,
                        b_major="k",
                        source_m_tile=256,
                        source_tiles_min=8,
                        source_tiles_max=8,
                        num_sm=152,
                        reviewed_worklist_rows=exact_rows,
                    ),
                    consumer_regs=256,
                    l2_swizzle_size=1,
                    clc=False,
                ),
            )
        )
        a = torch.empty((8 * 256, 128), device=DEVICE, dtype=torch.bfloat16)
        b = torch.empty((4, 256, 128), device=DEVICE, dtype=torch.bfloat16)
        worklist = torch.tensor(exact_rows, device=DEVICE, dtype=torch.int32)
        args = (a, b, worklist)
        kernel = helion.kernel(
            _grouped_worklist_kernel_body,
            backend="cute",
            static_shapes=True,
        )

        with (
            patch_cute_mma_support(),
            patch(
                "helion._compiler.cute.autotune.heuristics.cute."
                "tcgen05_runtime_n_ptx_compatible",
                return_value=True,
            ),
            patch(
                "helion._compiler.cute.cutedsl_compat.check_cute_backend_requirements"
            ),
            patch("helion._hardware.get_hardware_info", return_value=GB300_HARDWARE),
            patch(
                "helion._compiler.cute.autotune.heuristics.cute."
                "get_grouped_worklist_target_policy",
                return_value=policy,
            ),
            patch("helion.runtime.get_num_sm", return_value=152),
        ):
            exact_bound = kernel.bind(args)
            exact_default = exact_bound.config_spec.compiler_default_config
            self.assertIsNotNone(exact_default)
            assert exact_default is not None
            exact_seeds = [
                config
                for config in exact_bound.config_spec.compiler_seed_configs
                if config.config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
                == TCGEN05_GROUPED_MODE_WORKLIST_NM
            ]
            self.assertEqual(exact_default, exact_seeds[0])

            worklist.copy_(torch.tensor(skew_rows, device=DEVICE, dtype=torch.int32))
            skew_bound = kernel.bind(args)
            self.assertIsNot(skew_bound, exact_bound)
            skew_default = skew_bound.config_spec.compiler_default_config
            self.assertIsNotNone(skew_default)
            assert skew_default is not None
            skew_seeds = [
                config
                for config in skew_bound.config_spec.compiler_seed_configs
                if config.config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
                == TCGEN05_GROUPED_MODE_WORKLIST_NM
            ]
            self.assertEqual(skew_default, skew_seeds[0])
            self.assertNotEqual(skew_default, exact_default)

            exact_output = torch.empty((), device=DEVICE)
            skew_output = torch.empty((), device=DEVICE)
            exact_bound._run = lambda *_args: exact_output
            skew_bound._run = lambda *_args: skew_output
            self.assertIs(exact_bound(*args), skew_output)

            worklist.copy_(torch.tensor(exact_rows, device=DEVICE, dtype=torch.int32))
            self.assertIs(kernel.bind(args), exact_bound)
            self.assertIs(exact_bound(*args), exact_output)

    def test_grouped_worklist_seeds_require_validated_runtime_n_ptx(self) -> None:
        spec = ConfigSpec(
            backend=CuteBackend(),
            target_device_capability=(10, 0),
            num_sm=148,
        )
        spec.tcgen05.search_enabled = True
        for block_id, size_hint in enumerate((256, 256, 128)):
            spec.block_sizes.append(
                BlockSizeSpec(block_id=block_id, size_hint=size_hint)
            )
        spec.matmul_facts = [
            MatmulFact(
                lhs_ndim=2,
                rhs_ndim=3,
                m_block_id=0,
                n_block_id=1,
                k_block_id=2,
                static_m=256,
                static_n=256,
                static_k=128,
                lhs_dtype=torch.bfloat16,
                rhs_dtype=torch.bfloat16,
            )
        ]
        env = MagicMock(device=DEVICE, config_spec=spec)
        device_ir = MagicMock()
        grouped_fact = spec.matmul_facts[0]
        worklist_analysis = MagicMock()
        # This fixture represents the external worklist, whose N is opaque.
        # Device split-size layouts have their own validated static-N path.
        worklist_analysis.seed_facts.device_split_sizes = False
        worklist_analysis.seed_facts.groups_hint = 1
        worklist_analysis.seed_facts.packed_m_hint = 256
        worklist_analysis.seed_facts.n_hint = 256
        worklist_analysis.seed_facts.k_hint = 128

        with (
            patch(
                "helion._compiler.cute.autotune.heuristics.cute."
                "tcgen05_runtime_n_ptx_compatible",
                return_value=False,
            ),
            patch(
                "helion._compiler.cute.autotune.heuristics.cute."
                "warn_tcgen05_runtime_n_ptx_fallback"
            ) as warn_fallback,
            patch(
                "helion._compiler.cute.cute_mma.analyze_tcgen05_grouped_worklist"
            ) as analyze_worklist,
            patch(
                "helion._hardware.get_hardware_info",
                return_value=BLACKWELL_HARDWARE,
            ),
        ):
            spec.matmul_facts = []
            self.assertFalse(
                CuteTcgen05GroupedWorklistHeuristic.is_eligible(env, device_ir)
            )
            warn_fallback.assert_not_called()

            spec.matmul_facts = [grouped_fact]
            analyze_worklist.return_value = None
            self.assertFalse(
                CuteTcgen05GroupedWorklistHeuristic.is_eligible(env, device_ir)
            )
            warn_fallback.assert_not_called()

            analyze_worklist.return_value = worklist_analysis
            self.assertFalse(
                CuteTcgen05GroupedWorklistHeuristic.is_eligible(env, device_ir)
            )
            warn_fallback.assert_called_once_with()
            self.assertIsNone(
                CuteTcgen05GroupedWorklistHeuristic.get_seed_config(env, device_ir)
            )
            self.assertEqual(
                CuteTcgen05GroupedWorklistHeuristic.get_seed_configs(env, device_ir),
                [],
            )
            self.assertFalse(CuteTcgen05GroupedWorklistHeuristic.should_promote(env))

    @onlyBackends(["cute"])
    def test_grouped_worklist_dynamic_hints_do_not_narrow_search(self) -> None:
        from helion._compiler.cute.tcgen05.search_plan import (
            _plan_cute_tcgen05_search_candidate,
        )

        kernel = helion.kernel(
            _grouped_worklist_kernel_body,
            backend="cute",
            static_shapes=False,
        )
        planning_results = []

        def capture_plan(
            lhs: torch.Tensor,
            rhs: torch.Tensor,
            **kwargs: Any,
        ):
            result = _plan_cute_tcgen05_search_candidate(lhs, rhs, **kwargs)
            if result.plan is not None:
                planning_results.append(result)
            return result

        first_args = _grouped_worklist_args(row_extent=32)
        rebound_args = _grouped_worklist_args(row_extent=64)

        with (
            _grouped_worklist_bind_patches(),
            patch(
                "helion._compiler.cute.tcgen05.search_plan._plan_cute_tcgen05_search_candidate",
                side_effect=capture_plan,
            ),
        ):
            first = kernel.bind(first_args)
            rebound = kernel.bind(rebound_args)
            first._run = lambda *_args: cast("torch.Tensor", first_args[0])
            rebound._run = lambda *_args: cast("torch.Tensor", rebound_args[0])
            self.assertIs(first(*rebound_args), rebound_args[0])

        self.assertIsNot(rebound, first)
        self.assertEqual(len(planning_results), 2)
        for bound, planning_result in zip(
            (first, rebound), planning_results, strict=True
        ):
            fact = bound.config_spec.matmul_facts[0]
            expected_axis_symbols = set()
            for block_id in (fact.m_block_id, fact.n_block_id, fact.k_block_id):
                if block_id is None:
                    continue
                block_size = bound.env.block_sizes[block_id].size
                if isinstance(block_size, torch.SymInt):
                    expected_axis_symbols.update(_symint_free_symbols(block_size))
            self.assertEqual(
                set(planning_result.required_specialized_vars),
                expected_axis_symbols,
            )
            self.assertEqual(bound.env.specialized_vars, expected_axis_symbols)
            grouped_fact = _tcgen05_grouped_worklist_fact(bound.env)
            assert grouped_fact is not None
            self.assertEqual(
                (grouped_fact.static_m, grouped_fact.static_n, grouped_fact.static_k),
                (256, None, None),
            )
            kernel_fact = bound.config_spec.kernel_matmul_fact
            assert kernel_fact is not None
            resolved_fact = kernel_fact.matmuls[0].fact
            self.assertEqual(
                (
                    resolved_fact.static_m,
                    resolved_fact.static_n,
                    resolved_fact.static_k,
                ),
                (256, 256, 128),
            )
            self.assertEqual(fact, resolved_fact)
        for planning_result in planning_results:
            plan = planning_result.plan
            assert plan is not None
            self.assertEqual(
                (plan.static_m, plan.static_n, plan.static_k),
                (256, None, None),
            )
        self.assertEqual(first.config_spec.allowed_pid_types, ("flat",))
        self.assertEqual(first.config_spec.tcgen05.cluster_m_search_choices, (1,))
        self.assertIsNone(first.config_spec.tcgen05.cluster_m2_search_constraints)
        self.assertIsNone(first.config_spec.compiler_default_config)
        # The worklist's group/start/extent loads feed scheduling, indices, and
        # masks rather than the matmul's store value. They must not be mistaken
        # for per-subtile epilogue aux loads, which would expose a
        # ``pre_acc_wait`` search point that every identity-store config rejects.
        self.assertFalse(first.config_spec.tcgen05.aux_kernel_detected)
        self.assertNotIn(
            TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY,
            first.config_spec._flat_fields(),
        )
        transfer_errors: list[str] = []
        generation = first.config_spec.create_config_generation()
        seed_pairs = generation.seed_flat_config_pairs(transfer_errors.append)
        self.assertFalse(transfer_errors)
        self.assertTrue(seed_pairs)
        for flat, normalized in seed_pairs:
            self.assertEqual(generation.unflatten([*flat]), normalized)

    @onlyBackends(["cute"])
    def test_rejected_dynamic_tcgen05_candidate_rebinds_when_m_grows(self) -> None:
        kernel = helion.kernel(
            _dynamic_grouped_worklist_kernel_body,
            backend="cute",
            static_shapes=False,
        )

        def make_args(m: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return (
                torch.empty((m, 128), device=DEVICE, dtype=torch.bfloat16),
                torch.empty((1, 128, 128), device=DEVICE, dtype=torch.bfloat16),
                torch.tensor([[0, 0, m, m]], device=DEVICE, dtype=torch.int32),
            )

        small_args = make_args(32)
        large_args = make_args(256)
        with _grouped_worklist_bind_patches():
            small = kernel.bind(small_args)
            large = kernel.bind(large_args)

        self.assertFalse(small.config_spec.tcgen05.search_enabled)
        small_fact = small.config_spec.matmul_facts[0]
        assert small_fact.m_block_id is not None
        small_m = small.env.block_sizes[small_fact.m_block_id].size
        assert isinstance(small_m, torch.SymInt)
        self.assertTrue(_symint_free_symbols(small_m))
        self.assertLessEqual(
            _symint_free_symbols(small_m),
            small.env.specialized_vars,
        )
        self.assertTrue(large.config_spec.tcgen05.search_enabled)
        self.assertIsNot(large, small)

    @onlyBackends(["cute"])
    def test_grouped_worklist_dynamic_inputs_rebind_without_promotion(self) -> None:
        kernel = helion.kernel(
            _grouped_worklist_kernel_body,
            backend="cute",
            static_shapes=False,
        )
        current_num_sm = 148

        def get_num_sm(
            _device: torch.device,
            *,
            reserved_sms: int = 0,
        ) -> int:
            return max(current_num_sm - reserved_sms, 1)

        zero_k_args = _grouped_worklist_args(k=0)
        first_args = _grouped_worklist_args()
        different_k_args = _grouped_worklist_args(k=192)
        different_n_args = _grouped_worklist_args(n=240, k=256)
        different_layout_args = _grouped_worklist_args(k=256, b_major="n")
        source224_args = _grouped_worklist_args(row_extent=224)
        # Reuse one dynamic schema across packed shapes, then change only the
        # worklist values while keeping the larger tensor metadata unchanged.
        shape_kernel = helion.kernel(
            _grouped_worklist_kernel_body,
            backend="cute",
            static_shapes=False,
        )

        with (
            _grouped_worklist_bind_patches(),
            patch("helion.runtime.get_num_sm", side_effect=get_num_sm),
        ):
            zero_k = kernel.bind(zero_k_args)
            first = kernel.bind(first_args)
            different_k = kernel.bind(different_k_args)
            different_n = kernel.bind(different_n_args)
            different_layout = kernel.bind(different_layout_args)
            shape_source32 = shape_kernel.bind(first_args)
            shape_source224 = shape_kernel.bind(source224_args)

            compact_extents = (32, 32, 32, 32, 32, 1184)
            compact_rows = []
            start = 0
            for group, extent in enumerate(compact_extents):
                compact_rows.append([group, start, extent, extent])
                start += extent
            cast("torch.Tensor", source224_args[2]).copy_(
                cast("torch.Tensor", source224_args[2]).new_tensor(compact_rows)
            )
            shape_compact = shape_kernel.bind(source224_args)

            first_output = cast("torch.Tensor", first_args[0])
            different_k_output = cast("torch.Tensor", different_k_args[0])
            different_n_output = cast("torch.Tensor", different_n_args[0])
            different_layout_output = cast("torch.Tensor", different_layout_args[0])
            first._run = lambda *_args: first_output
            different_k._run = lambda *_args: different_k_output
            different_n._run = lambda *_args: different_n_output
            different_layout._run = lambda *_args: different_layout_output
            self.assertIs(zero_k(*first_args), first_output)
            self.assertIs(first(*different_k_args), different_k_output)
            self.assertIs(first(*different_n_args), different_n_output)
            self.assertIs(first(*different_layout_args), different_layout_output)

            current_num_sm = 132
            smaller_sm = kernel.bind(different_k_args)

        self.assertIsNot(zero_k, first)
        self.assertIsNot(different_k, first)
        self.assertIsNot(different_n, first)
        self.assertIsNot(different_layout, first)
        self.assertIsNot(smaller_sm, first)
        self.assertIsNot(smaller_sm, different_k)
        self.assertEqual(len(kernel._bound_kernels), 6)
        self.assertIsNot(shape_source224, shape_source32)
        self.assertTrue(
            any(
                config.config.get(TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY)
                == 224
                for config in shape_source224.config_spec.compiler_seed_configs
            )
        )
        self.assertIsNot(shape_compact, shape_source224)
        self.assertEqual(
            {
                config.config[TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY]
                for config in shape_compact.config_spec.compiler_seed_configs
                if config.config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
                == TCGEN05_GROUPED_MODE_WORKLIST_NM
            },
            {32},
        )

        def specialization_results(bound: object) -> dict[str, object]:
            matches = [
                dict(
                    cast(
                        "tuple[tuple[str, object], ...]",
                        key.compiler_seed_results,
                    )
                )
                for key, candidate in kernel._bound_kernels.items()
                if candidate is bound
            ]
            self.assertEqual(len(matches), 1)
            return matches[0]

        zero_k_results = specialization_results(zero_k)
        first_results = specialization_results(first)
        different_k_results = specialization_results(different_k)
        different_n_results = specialization_results(different_n)
        different_layout_results = specialization_results(different_layout)
        smaller_sm_results = specialization_results(smaller_sm)
        self.assertEqual(
            set(zero_k_results),
            {"config_num_sm", "input_tensor_metadata"},
        )
        self.assertEqual(first_results["config_num_sm"], 148)
        self.assertEqual(different_k_results["config_num_sm"], 148)
        self.assertEqual(different_n_results["config_num_sm"], 148)
        self.assertEqual(different_layout_results["config_num_sm"], 148)
        self.assertEqual(smaller_sm_results["config_num_sm"], 132)
        first_metadata = first_results["input_tensor_metadata"]
        self.assertNotEqual(
            different_k_results["input_tensor_metadata"], first_metadata
        )
        self.assertNotEqual(
            different_n_results["input_tensor_metadata"], first_metadata
        )
        self.assertNotEqual(
            different_layout_results["input_tensor_metadata"], first_metadata
        )
        self.assertEqual(
            smaller_sm_results["input_tensor_metadata"],
            different_k_results["input_tensor_metadata"],
        )
        grouped_fact = _tcgen05_grouped_worklist_fact(first.env)
        assert grouped_fact is not None
        self.assertIsNone(grouped_fact.static_k)
        self.assertNotIn(
            CuteTcgen05GroupedWorklistHeuristic.name,
            zero_k.config_spec.autotuner_heuristics,
        )
        self.assertIn(
            CuteTcgen05GroupedWorklistHeuristic.name,
            first.config_spec.autotuner_heuristics,
        )
        self.assertIsNone(first.config_spec.compiler_default_config)
        self.assertEqual(
            {
                cast("list[int]", config.config["block_sizes"])[2]
                for config in first.config_spec.compiler_seed_configs
                if config.config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
                == TCGEN05_GROUPED_MODE_WORKLIST_NM
            },
            {64, 128},
        )
        self.assertEqual(
            {
                cast("list[int]", config.config["block_sizes"])[2]
                for config in different_k.config_spec.compiler_seed_configs
                if config.config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
                == TCGEN05_GROUPED_MODE_WORKLIST_NM
            },
            {64},
        )
        self.assertFalse(
            any(
                config.config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
                == TCGEN05_GROUPED_MODE_WORKLIST_NM
                for config in different_n.config_spec.compiler_seed_configs
            )
        )

    @onlyBackends(["cute"])
    def test_grouped_worklist_view_dimension_guard_fallback(self) -> None:
        groups = 6
        source_m_tile = 224
        n = 256
        k = 128
        static_viewed_inputs = helion.kernel(
            _grouped_worklist_with_viewed_inputs,
            backend="cute",
            static_shapes=True,
        )
        dynamic_viewed_inputs = helion.kernel(
            _grouped_worklist_with_viewed_inputs,
            backend="cute",
            static_shapes=False,
        )

        args = (
            torch.empty(
                [groups, source_m_tile, k],
                device=DEVICE,
                dtype=torch.bfloat16,
            ),
            torch.empty([1, groups, n, k], device=DEVICE, dtype=torch.bfloat16),
            torch.tensor(
                [
                    [
                        group,
                        group * source_m_tile,
                        source_m_tile,
                        source_m_tile,
                    ]
                    for group in range(groups)
                ],
                device=DEVICE,
                dtype=torch.int32,
            ),
        )

        with _grouped_worklist_bind_patches():
            static_bound = static_viewed_inputs.bind(args)
            dynamic_bound = dynamic_viewed_inputs.bind(args)

        self.assertTrue(
            any(
                key.startswith("cute_tcgen05_grouped_worklist:")
                for key in static_bound.env.runtime_input_specializations
            )
        )
        self.assertTrue(
            any(
                config.config.get(TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY)
                == source_m_tile
                for config in static_bound.config_spec.compiler_seed_configs
            )
        )
        # Generic copy alignment/alias guards are independent of the guarded
        # worklist dimensions that this viewed input cannot prove.
        self.assertFalse(
            any(
                key.startswith("cute_tcgen05_grouped_worklist:")
                for key in dynamic_bound.env.runtime_input_specializations
            )
        )
        self.assertFalse(
            any(
                config.config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
                == TCGEN05_GROUPED_MODE_WORKLIST_NM
                for config in dynamic_bound.config_spec.compiler_seed_configs
            )
        )

    @onlyBackends(["cute"])
    def test_grouped_worklist_smem_facts_register_with_heuristics_disabled(
        self,
    ) -> None:
        source_m_tile = 224
        k = 128

        groups = 6
        empty_args = _grouped_worklist_args(
            groups=groups,
            n=0,
            row_extent=source_m_tile,
        )
        args = _grouped_worklist_args(
            groups=groups,
            row_extent=source_m_tile,
        )
        compact_args = _grouped_worklist_args(
            groups=groups,
            row_extent=source_m_tile,
            extents=(32, 32, 32, 32, 32, groups * source_m_tile - 5 * 32),
        )
        different_groups = 7
        different_args = _grouped_worklist_args(
            groups=different_groups,
            row_extent=source_m_tile,
        )
        explicit_configs = [
            _tcgen05_grouped_worklist_seed_family(
                groups=groups,
                packed_m=groups * source_m_tile,
                n=256,
                k=k,
                b_major="k",
                source_m_tile=tile,
                num_sm=148,
                target_policy=get_grouped_worklist_target_policy(None),
            )[0][0]
            for tile in (source_m_tile, 32)
        ]
        kernel = helion.kernel(
            _grouped_worklist_kernel_body,
            backend="cute",
            static_shapes=False,
            disable_autotuner_heuristics=True,
            configs=explicit_configs,
        )
        with _grouped_worklist_bind_patches(runtime_n_ptx=None):
            empty_bound = kernel.bind(empty_args)
            bound = kernel.bind(args)
            compact_bound = kernel.bind(compact_args)
            rebound = kernel.bind(different_args)

        self.assertEqual(
            empty_bound.config_spec._cute_tcgen05_config.grouped_worklist_smem_facts,
            Tcgen05GroupedWorklistSmemFacts(groups, False, output_dtype_bytes=2),
        )
        self.assertIsNot(bound, empty_bound)
        self.assertEqual(bound.config_spec.compiler_seed_configs, [])
        self.assertEqual(bound.config_spec.autotuner_heuristics, [])
        self.assertIsNone(bound.config_spec.compiler_default_config)
        self.assertTrue(bound.env.runtime_input_specializations)
        self.assertIsNot(compact_bound, bound)
        self.assertEqual(compact_bound.config_spec.compiler_seed_configs, [])
        self.assertEqual(compact_bound.config_spec.autotuner_heuristics, [])
        self.assertTrue(compact_bound.env.runtime_input_specializations)
        self.assertEqual(
            compiler_seed_configs(bound.env, bound.host_function.device_ir),
            [],
        )
        self.assertEqual(
            bound.config_spec._cute_tcgen05_config.grouped_worklist_smem_facts,
            Tcgen05GroupedWorklistSmemFacts(groups, False, output_dtype_bytes=2),
        )
        self.assertIsNot(rebound, bound)
        self.assertEqual(
            rebound.config_spec._cute_tcgen05_config.grouped_worklist_smem_facts,
            Tcgen05GroupedWorklistSmemFacts(
                different_groups, False, output_dtype_bytes=2
            ),
        )
        self.assertEqual(
            [
                extractor.fact
                for extractor in empty_bound._compiler_seed_specialization_extractors
            ],
            ["input_tensor_metadata"],
        )
        bound_output = cast("torch.Tensor", args[0])
        bound._run = lambda *_args: bound_output
        self.assertIs(empty_bound(*args), bound_output)
        rebound_output = cast("torch.Tensor", different_args[0])
        rebound._run = lambda *_args: rebound_output
        self.assertIs(bound(*different_args), rebound_output)

    @onlyBackends(["cute"])
    def test_grouped_worklist_fact_registration_ignores_plain_matmul(self) -> None:
        @helion.kernel(
            backend="cute",
            static_shapes=False,
            disable_autotuner_heuristics=True,
        )
        def plain_matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            _k, n = y.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(
                        acc,
                        x[tile_m, tile_k],
                        y[tile_k, tile_n],
                    )
                out[tile_m, tile_n] = acc.to(x.dtype)
            return out

        def make_args(size: int, k: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                torch.empty(
                    [size, k],
                    device=DEVICE,
                    dtype=torch.bfloat16,
                ),
                torch.empty(
                    [k, size],
                    device=DEVICE,
                    dtype=torch.bfloat16,
                ),
            )

        with _grouped_worklist_bind_patches(runtime_n_ptx=None):
            zero = plain_matmul.bind(make_args(128, 0))
            first = plain_matmul.bind(make_args(128))
            rebound = plain_matmul.bind(make_args(256))
            storage = torch.empty([128 * 128 + 1], device=DEVICE, dtype=torch.bfloat16)
            unaligned = plain_matmul.bind(
                (storage[1:].view(128, 128), make_args(128)[1])
            )
            revisited = plain_matmul.bind(make_args(128))

        self.assertIsNot(first, zero)
        self.assertIsNot(rebound, first)
        self.assertIs(revisited, first)
        # CuTe binds specialize every kernel on its vector-alignment facts, so
        # an unaligned operand is a distinct bound kernel. Nothing else may
        # differ: grouped-worklist facts still ignore a plain matmul.
        self.assertIsNot(unaligned, first)
        self.assertEqual(len(plain_matmul._bound_kernels), 4)
        self.assertEqual(
            set(unaligned.env.runtime_input_specializations),
            set(first.env.runtime_input_specializations),
        )
        self.assertEqual(
            {
                key
                for key in first.env.runtime_input_specializations
                if first.env.bound_runtime_input_specialization_results[key]
                != unaligned.env.bound_runtime_input_specialization_results[key]
            },
            {_PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY},
        )
        # Explicit collective configs need metadata guards even with seeds
        # disabled. They must not register grouped-worklist facts or policies.
        for bound in (zero, first, rebound, unaligned):
            self.assertEqual(
                [
                    extractor.fact
                    for extractor in bound._compiler_seed_specialization_extractors
                ],
                ["input_tensor_metadata"],
            )
            self.assertIsNone(
                bound.config_spec._cute_tcgen05_config.grouped_worklist_smem_facts
            )
            self.assertFalse(
                any(
                    key.startswith("cute_tcgen05_grouped_worklist:")
                    for key in bound.env.runtime_input_specializations
                )
            )
            self.assertEqual(bound.config_spec.compiler_seed_configs, [])

    @onlyBackends(["cute"])
    def test_grouped_worklist_unannotated_prepacked_seeds_and_rebind(self) -> None:
        from helion._compiler.cute.cute_mma import analyze_tcgen05_grouped_worklist

        @helion.kernel(backend="cute", static_shapes=True)
        def unannotated_packing_kernel(
            a_packed: torch.Tensor,
            b_grouped: torch.Tensor,
            worklist: torch.Tensor,
            unused: torch.Tensor,
        ) -> torch.Tensor:
            m_total, k = a_packed.shape
            _groups, n, k2 = b_grouped.shape
            assert k == k2
            block_m = hl.register_block_size(256)
            block_n = hl.register_block_size(128)
            block_k = hl.register_block_size(64, 128)
            out = torch.empty(
                [m_total, n], dtype=a_packed.dtype, device=a_packed.device
            )
            for work_tile, tile_m, tile_n in hl.tile(
                [worklist.size(0), 256, n],
                block_size=[1, block_m, block_n],
            ):
                work_id = work_tile.begin
                group_id = worklist[work_id, 0]
                start = worklist[work_id, 1]
                valid_m = worklist[work_id, 2]
                store_m = worklist[work_id, 3]
                local_m = tile_m.index
                row = start + local_m
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k, block_size=block_k):
                    a_block = hl.load(
                        a_packed,
                        [row, tile_k],
                        extra_mask=(local_m < valid_m)[:, None],  # pyrefly: ignore[bad-index]
                    )
                    acc = torch.addmm(
                        acc,
                        a_block,
                        b_grouped[group_id, tile_n, tile_k].T,
                    )
                hl.store(
                    out,
                    [row, tile_n],
                    acc.to(out.dtype),
                    extra_mask=(local_m < store_m)[:, None],  # pyrefly: ignore[bad-index]
                )
            return out

        def make_args(
            source_m_tile: int,
            b_major: str,
            k: int = 128,
            packed_m: int | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            args = _grouped_worklist_args(
                row_extent=source_m_tile,
                b_major=b_major,
                k=k,
                packed_m=packed_m,
            )
            return (*args, torch.empty([1], device=DEVICE, dtype=torch.bfloat16))

        def grouped_seeds(spec: ConfigSpec, source_m_tile: int) -> list[helion.Config]:
            return [
                config
                for config in spec.compiler_seed_configs
                if config.config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
                == TCGEN05_GROUPED_MODE_WORKLIST_NM
                and config.config.get(TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY)
                == source_m_tile
            ]

        def seed_pipeline(
            bound: Any,
            source_m_tile: int,
            compatible_source_m_tiles: set[int],
            *,
            clear_cluster_constraints: bool = False,
            expected_block_k: int | None = None,
            compile_default: bool = False,
        ) -> tuple[ConfigSpec, list[helion.Config], helion.Config, helion.Config]:
            spec = bound.config_spec
            self.assertTrue(spec.tcgen05.search_enabled)
            grouped = [
                config
                for config in spec.compiler_seed_configs
                if config.config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
                == TCGEN05_GROUPED_MODE_WORKLIST_NM
            ]
            self.assertLessEqual(
                len(grouped),
                _TCGEN05_GROUPED_WORKLIST_AUTOMATIC_SEED_LIMIT,
            )
            self.assertEqual(
                {
                    config.config[TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY]
                    for config in grouped
                },
                compatible_source_m_tiles,
            )
            self.assertIn(
                CuteTcgen05GroupedWorklistHeuristic.name,
                spec.autotuner_heuristics,
            )
            seeds = grouped_seeds(spec, source_m_tile)
            self.assertTrue(seeds)
            if expected_block_k is not None:
                self.assertTrue(
                    all(
                        cast("list[int]", seed.config["block_sizes"])[2]
                        == expected_block_k
                        for seed in seeds
                    )
                )
            if clear_cluster_constraints:
                spec._cute_tcgen05_config.cluster_m2_search_constraints = None
            promoted = spec.compiler_default_config
            self.assertIsNotNone(promoted)
            assert promoted is not None
            self.assertEqual(promoted, seeds[0])
            effective = spec.default_config()
            self.assertEqual(
                effective.config["block_sizes"], promoted.config["block_sizes"]
            )
            if compile_default:
                self.assertTrue(
                    callable(bound.compile_config(effective, allow_print=False))
                )
            return spec, seeds, promoted, effective

        compatible_source_m_tiles = {
            32: {32},
            224: {32, 224},
            256: {32, 256},
        }
        bounds = []
        with _grouped_worklist_bind_patches(analysis_runtime_n_ptx=True):
            for source_m_tile, b_major in (
                (32, "k"),
                (32, "n"),
                (224, "k"),
                (224, "n"),
                (256, "k"),
                (256, "n"),
            ):
                with self.subTest(source_m_tile=source_m_tile, b_major=b_major):
                    bound = unannotated_packing_kernel.bind(
                        make_args(source_m_tile, b_major)
                    )
                    bounds.append(bound)
                    expect_cluster2 = source_m_tile in (224, 256)
                    spec, _seeds, promoted, effective = seed_pipeline(
                        bound,
                        source_m_tile,
                        compatible_source_m_tiles[source_m_tile],
                        clear_cluster_constraints=expect_cluster2,
                        compile_default=True,
                    )
                    self.assertIsNot(effective, promoted)
                    self.assertGreater(len(effective.config), len(promoted.config))
                    self.assertEqual(
                        effective.config[
                            TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY
                        ],
                        source_m_tile,
                    )
                    self.assertEqual(
                        effective.config["block_sizes"],
                        promoted.config["block_sizes"],
                    )
                    self.assertEqual(
                        cast("list[int]", effective.config["block_sizes"])[:2],
                        [256, 128],
                    )
                    if expect_cluster2:
                        self.assertIsNone(
                            spec._cute_tcgen05_config.cluster_m2_search_constraints
                        )
                        self.assertEqual(promoted.config["tcgen05_cluster_m"], 2)
                        self.assertEqual(effective.config["tcgen05_cluster_m"], 2)

            mutable_args = make_args(224, "k")
            original_worklist = mutable_args[2].clone()
            original_bound = unannotated_packing_kernel.bind(mutable_args)
            self.assertIs(original_bound, bounds[2])
            compact_extents = (32, 32, 32, 32, 32, 1184)
            compact_rows = []
            start = 0
            for group, extent in enumerate(compact_extents):
                compact_rows.append([group, start, extent, extent])
                start += extent
            mutable_args[2].copy_(mutable_args[2].new_tensor(compact_rows))
            compact_bound = unannotated_packing_kernel.bind(mutable_args)
            self.assertIsNot(compact_bound, original_bound)
            seed_pipeline(compact_bound, 32, {32})
            selected = helion.Config(block_sizes=[256, 128, 64])
            with patch.object(
                compact_bound,
                "autotune",
                return_value=selected,
            ) as rebound_autotune:
                self.assertIs(
                    original_bound.autotune(mutable_args, force=False),
                    selected,
                )
            rebound_autotune.assert_called_once_with(
                mutable_args,
                force=False,
            )
            original_output = mutable_args[0]
            compact_output = mutable_args[1]
            original_bound._run = lambda *_args: original_output
            compact_bound._run = lambda *_args: compact_output
            self.assertIs(original_bound(*mutable_args), compact_output)
            mutable_args[2].copy_(original_worklist)
            self.assertIs(
                unannotated_packing_kernel.bind(mutable_args),
                original_bound,
            )
            self.assertIs(compact_bound(*mutable_args), original_output)

            dynamic_kernel = helion.kernel(
                unannotated_packing_kernel.fn,
                backend="cute",
                static_shapes=False,
            )
            aliased_args = make_args(224, "k")
            aliased_worklist = aliased_args[2]
            aliased_args = (*aliased_args[:3], aliased_worklist)
            aliased_bound = dynamic_kernel.bind(aliased_args)
            self.assertEqual(
                grouped_seeds(aliased_bound.config_spec, 224),
                [],
            )
            compact_worklist = cast("torch.Tensor", aliased_worklist).new_tensor(
                compact_rows
            )
            dealiased_args = (
                aliased_args[0],
                aliased_args[1],
                compact_worklist,
                aliased_worklist,
            )
            dealiased_bound = dynamic_kernel.bind(dealiased_args)
            self.assertIsNot(dealiased_bound, aliased_bound)
            self.assertTrue(grouped_seeds(dealiased_bound.config_spec, 32))
            restored_args = (
                aliased_args[0],
                aliased_args[1],
                aliased_worklist.clone(),
                aliased_worklist,
            )
            restored_bound = dynamic_kernel.bind(restored_args)
            self.assertIsNot(restored_bound, dealiased_bound)
            self.assertTrue(grouped_seeds(restored_bound.config_spec, 224))
            aliased_output = aliased_args[0]
            dealiased_output = dealiased_args[1]
            restored_output = restored_args[2]
            aliased_bound._run = lambda *_args: aliased_output
            dealiased_bound._run = lambda *_args: dealiased_output
            restored_bound._run = lambda *_args: restored_output
            self.assertIs(dynamic_kernel(*aliased_args), aliased_output)
            self.assertIsNotNone(dynamic_kernel._prepared_call)
            self.assertEqual(len(dynamic_kernel._dispatch_cache), 1)
            self.assertIs(dynamic_kernel(*dealiased_args), dealiased_output)
            self.assertIsNotNone(dynamic_kernel._prepared_call)
            self.assertEqual(len(dynamic_kernel._dispatch_cache), 2)
            self.assertIs(dynamic_kernel(*restored_args), restored_output)
            self.assertIsNotNone(dynamic_kernel._prepared_call)
            self.assertEqual(len(dynamic_kernel._dispatch_cache), 3)

            renamed_args = make_args(224, "n")
            plain_kernel = helion.kernel(
                _grouped_worklist_kernel_body,
                backend="cute",
                static_shapes=False,
            )
            plain_bound = plain_kernel.bind(renamed_args[:3])
            self.assertIsNone(plain_bound.config_spec.compiler_default_config)
            self.assertEqual(
                grouped_seeds(plain_bound.config_spec, 224),
                grouped_seeds(bounds[3].config_spec, 224),
            )
            b200_256_bound = bounds[-1]
            self.assertIsNotNone(b200_256_bound.config_spec.compiler_default_config)

            for source_m_tile in (32, 256):
                with self.subTest(source_m_tile=source_m_tile, k=192):
                    bound = unannotated_packing_kernel.bind(
                        make_args(source_m_tile, "n", k=192)
                    )
                    seed_pipeline(
                        bound,
                        source_m_tile,
                        compatible_source_m_tiles[source_m_tile],
                        expected_block_k=64,
                        compile_default=True,
                    )

            for source_m_tile in (224, 256):
                with self.subTest(
                    source_m_tile=source_m_tile,
                    packed_m="non_aligned",
                ):
                    exact_packed_m = 6 * source_m_tile + 1
                    bound = unannotated_packing_kernel.bind(
                        make_args(
                            source_m_tile,
                            "n",
                            packed_m=exact_packed_m,
                        )
                    )
                    self.assertEqual(
                        [
                            config
                            for config in bound.config_spec.compiler_seed_configs
                            if config.config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
                            == TCGEN05_GROUPED_MODE_WORKLIST_NM
                        ],
                        [],
                    )
                    host_function = bound.host_function
                    self.assertIsNotNone(host_function)
                    assert host_function is not None
                    analysis = analyze_tcgen05_grouped_worklist(
                        bound.env,
                        host_function.device_ir,
                        bound.config_spec.matmul_facts[0],
                    )
                    self.assertIsNotNone(analysis)
                    assert analysis is not None
                    self.assertEqual(
                        analysis.seed_facts.packed_m_hint,
                        exact_packed_m,
                    )

        source32_host = bounds[0].host_function
        self.assertIsNotNone(source32_host)
        assert source32_host is not None
        source32_analysis = analyze_tcgen05_grouped_worklist(
            bounds[0].env,
            source32_host.device_ir,
            bounds[0].config_spec.matmul_facts[0],
        )
        self.assertIsNotNone(source32_analysis)
        assert source32_analysis is not None
        self.assertEqual(source32_analysis.seed_facts.packed_m_hint, 6 * 32)
        with (
            bounds[1].env,
            self.assertRaisesRegex(
                AssertionError,
                "must use the provided compile environment",
            ),
        ):
            analyze_tcgen05_grouped_worklist(
                bounds[0].env,
                source32_host.device_ir,
                bounds[0].config_spec.matmul_facts[0],
            )
        with _grouped_worklist_bind_patches(GB300_HARDWARE):
            gb300_bound = unannotated_packing_kernel.bind(make_args(256, "n"))
        self.assertIsNot(gb300_bound, b200_256_bound)
        gb300_seeds = grouped_seeds(gb300_bound.config_spec, 256)
        self.assertTrue(gb300_seeds)
        self.assertEqual(
            gb300_bound.config_spec.compiler_default_config,
            gb300_seeds[0],
        )
        unannotated_packing_kernel.reset()
        with (
            torch.inference_mode(),
            _grouped_worklist_bind_patches(),
        ):
            inference_args = make_args(224, "k")
            inference_bound = unannotated_packing_kernel.bind(inference_args)
            seed_pipeline(inference_bound, 224, {32, 224})
            self.assertIs(
                unannotated_packing_kernel.bind(inference_args),
                inference_bound,
            )
            inference_output = inference_args[0]
            inference_bound._run = lambda *_args: inference_output
            self.assertIs(
                unannotated_packing_kernel(*inference_args),
                inference_output,
            )
            inference_args[2].copy_(inference_args[2].new_tensor(compact_rows))
            compact_inference_bound = unannotated_packing_kernel.bind(inference_args)
            self.assertIsNot(compact_inference_bound, inference_bound)
            seed_pipeline(compact_inference_bound, 32, {32})
            self.assertIs(
                unannotated_packing_kernel.bind(inference_args),
                compact_inference_bound,
            )
            compact_inference_output = inference_args[1]
            compact_inference_bound._run = lambda *_args: compact_inference_output
            self.assertIs(
                unannotated_packing_kernel(*inference_args),
                compact_inference_output,
            )
            with (
                patch(
                    "helion.runtime.cute.launcher._cuda_stream_capture_context",
                    return_value=(123, 456),
                ),
                self.assertRaisesRegex(
                    helion.exc.BackendUnsupported,
                    "inference tensor grouped metadata.*capture",
                ),
            ):
                unannotated_packing_kernel.bind(inference_args)

    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler pointwise facts are not collected in ref eager mode")
    def test_pointwise_seed_promotes_only_on_target_arch(self) -> None:
        # The pointwise seed fires arch-agnostically but its PROMOTION to the
        # autotune-off default is gated to PROMOTE_TARGETS. On a target arch the
        # promoted seed replaces the base default; off-target it is still
        # offered as a search candidate but the base default is kept.
        def make_add() -> object:
            @helion.kernel(backend="triton")
            def triton_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                out = torch.empty_like(x)
                for tile in hl.tile(x.shape):
                    out[tile] = x[tile] + y[tile]
                return out

            return triton_add

        x = torch.empty([1024, 1024], device=DEVICE, dtype=torch.float32)
        y = torch.empty([1024, 1024], device=DEVICE, dtype=torch.float32)

        # A fresh kernel object per arch: bind() caches by args, so reusing one
        # kernel would return the first arch's config on the second bind.
        for name, hardware, promotes in (
            ("sm90", HOPPER_HARDWARE, True),
            ("sm100", BLACKWELL_HARDWARE, True),
            ("sm120", RTX5080_HARDWARE, True),
            ("sm103", GB300_HARDWARE, False),
            ("sm80", A100_HARDWARE, False),
            ("gfx950", MI350_HARDWARE, False),
        ):
            with (
                self.subTest(arch=name),
                patch("helion._hardware.get_hardware_info", return_value=hardware),
            ):
                bound = make_add().bind((x, y))
                spec = bound.config_spec
                # The seed fires and is offered as a search candidate on every arch.
                self.assertEqual(spec.autotuner_heuristics, ["triton_pointwise"])
                self.assertEqual(len(spec.compiler_seed_configs), 1)
                seed = spec.compiler_seed_configs[0]
                if promotes:
                    self.assertEqual(spec.compiler_default_config, seed)
                    self.assertEqual(
                        spec.default_config().config["block_sizes"],
                        seed.config["block_sizes"],
                    )
                else:
                    self.assertIsNone(spec.compiler_default_config)
                    self.assertNotEqual(
                        spec.default_config().config["block_sizes"],
                        seed.config["block_sizes"],
                    )


# Matmul and pointwise facts come from backend-independent device IR analysis:
# collect them with CuTe under HELION_BACKEND=cute and with Triton otherwise
# (incl. tileir).
_FACTS_BACKEND = "cute" if _get_backend() == "cute" else "triton"


# The ranked cute registry as of the move into the cute package. Order is
# part of every cute seed list's identity (prefix contracts, promoted defaults,
# the autotune cache fingerprint), so a change here is a deliberate decision.
_CUTE_HEURISTIC_ORDER = (
    "cute_dot_row_reduction",
    "cute_async_state_load",
    "cute_fp8_gemm_skinny_m",
    "cute_chunk_recurrence",
    "cute_gdn_recurrence",
    "cute_mma_dag",
    "cute_register_subblocks",
    "cute_chunk_prepare",
    "cute_affine_scan",
    "cute_topk",
    "cute_flash_attention",
    "cute_flash_gated_attention",
    "cute_packed_single_token_rank1",
    "cute_fixed_token_rank1",
    "cute_split_k_workspace",
    "cute_collective_matmul",
    "cute_simt_mma",
    "cute_grouped_rna",
    "cute_block_scaled_mma",
    "cute_materialized_mma",
    "cute_materialized_operand",
    "cute_tcgen05_cluster_m2_ffi",
    "cute_tcgen05_dense_schedules",
    "cute_tcgen05_cluster_m2",
    "cute_tcgen05_default_tile",
    "cute_tcgen05_grouped_worklist",
    "cute_tcgen05_grouped_static_common_k",
    "cute_tcgen05_grouped_dynamic_bk64",
    "cute_tcgen05_thread_local_epilogue",
    "cute_reduction_tile",
    "cute_register_tile",
    "cute_reduction_wide_chunk",
    "cute_resident_reduction",
    "cute_resident_sequence",
    "cute_persistent_subwarp_rows",
    "cute_async_persistent_subwarp_rows",
    "cute_rolled_row_ladder",
    "cute_rolled_cluster_ladder",
    "cute_masked_rolled_cluster",
    "cute_scan_tile",
    "cute_tile_vec",
    "cute_tile_vec_warp_reduce",
    "cute_tile_vec_warp_per_row",
    "cute_tile_pack_warp_per_row",
    "cute_gemv_fragment_mma",
    "cute_gemv_ring_mma",
    "cute_column_reduction",
    "cute_sibling_row",
    "cute_nested_row",
    "cute_resident_row",
    "cute_resident_row_wide_cluster",
    "cute_resident_multi_row",
    "cute_pointwise_vec",
    "cute_warp_atomic",
    "cute_register_chain",
    "cute_bounded_loop_cache",
    "cute_host_paired_sum",
    "cute_tcgen05_grouped_source64",
    "cute_split_k_cluster",
    "cute_fragment_scan",
    "cute_fragment_reduction",
    "cute_fp32_dot",
    "cute_fragment_threads",
    "cute_fragment_private_scalar_loops",
    "cute_fragment_register_loads",
    "cute_fragment_warp_results",
    "cute_fragment_producer_cache",
    "cute_fragment_warp_scan",
    "cute_fragment_topk_network",
    "cute_fragment_atomic_aggregation",
    "cute_fragment_local_atomic_registers",
    "cute_fragment_register_snapshots",
    "cute_fragment_published_scalars",
    "cute_fragment_skip_zero_atomics",
    "cute_fragment_atomic_consumer_fusion",
    "cute_integer_loop_reduction",
    "cute_fragment_integer_atomic_epochs",
    "cute_fragment_packet_loads",
    "cute_fragment_padded_rows",
    "cute_fragment_unrolled_loops",
    "cute_fragment_vector_io",
    "cute_fragment_batched_loads",
    "cute_fragment_split_k",
    "cute_fragment_mma_rows",
    "cute_fragment_slab_loads",
    "cute_fragment_register_producers",
    "cute_fragment_scan_exports",
    "cute_fragment_warp_producer_regions",
    "cute_fragment_bounded_gather",
    "cute_fragment_pure_producer_regions",
    "cute_radix_selection",
    "cute_fragment_half_mma",
    "cute_strided_reduction",
    "cute_privatize_atomics",
    "cute_rolled_row_loads_first",
    "cute_persistent_lane_unroll",
    "cute_persistent_unpadded_rows",
    "cute_grid_lane_jam",
    "cute_transposed_store_seeds",
    "cute_split_column_reduction",
    "cute_reduction_lane_jam",
    "cute_reduction_lane_jam_forwarding",
    "cute_delinearized_row_reduction",
    "cute_lane_carry_row",
    "cute_gathered_bf16_mma",
    "cute_fragment_row_carry",
    "cute_transposed_column_reduction",
    "cute_gathered_split_column",
    "cute_segment_root_rows",
    "cute_row_runs",
    "cute_jammed_column_store",
    "cute_nvfp4_attention_sm120",
    "cute_ragged_k_gemm",
    "cute_companion_pipeline",
    "cute_coalesced_transpose_copy",
    "cute_fragment_register_lanes",
    "cute_fragment_register_warp_sums",
    "cute_fragment_wide_cta",
    "cute_packet_scan",
    "cute_transposed_sum",
    "cute_carried_fold",
    "cute_shared_load_lane_jam",
    "cute_window_span_seeds",
    "cute_product_tile",
    "cute_fragment_registers",
)


class TestHeuristicRegistry(TestCase):
    @pytest.mark.cpu_only
    @onlyBackends(["cute"])
    def test_cute_registry_order_and_priorities_are_pinned(self) -> None:
        names = [heuristic.name for heuristic in get_heuristics("cute")]
        self.assertEqual(names, list(_CUTE_HEURISTIC_ORDER))
        self.assertEqual(
            [heuristic.priority for heuristic in CUTE_HEURISTICS],
            list(range(len(_CUTE_HEURISTIC_ORDER))),
        )
        # Every entry declares its own priority (none inherits a parent's).
        for heuristic in CUTE_HEURISTICS:
            self.assertIn("priority", vars(heuristic), heuristic.name)
        self.assertEqual(HEURISTICS_BY_BACKEND["cute"], CUTE_HEURISTICS)
        self.assertEqual(CuteBackend().autotuner_heuristics(), CUTE_HEURISTICS)

    @pytest.mark.cpu_only
    @onlyBackends(["cute"])
    def test_cute_appended_families_stay_outside_the_ranked_tuple(self) -> None:
        # They are planted after every post-processing step, never ranked.
        self.assertNotIn(CuteFullChunkRowHeuristic, CUTE_HEURISTICS)
        self.assertNotIn(CuteRolledClusterPacketHeuristic, CUTE_HEURISTICS)
        self.assertNotIn(CutePointwiseMinBlocksHeuristic, CUTE_HEURISTICS)
        self.assertNotIn(CuteLaneSplitCtaRowHeuristic, CUTE_HEURISTICS)
        self.assertNotIn(CuteColumnPerSmHeuristic, CUTE_HEURISTICS)
        self.assertNotIn(CuteFlooredPacketRowHeuristic, CUTE_HEURISTICS)
        self.assertNotIn(CuteEvictFirstRowsHeuristic, CUTE_HEURISTICS)
        self.assertNotIn(CuteTileVecUnmaskedHeuristic, CUTE_HEURISTICS)
        self.assertNotIn(CuteLowGridClusterHeuristic, CUTE_HEURISTICS)
        self.assertNotIn(CuteTileVecStoredHeuristic, CUTE_HEURISTICS)
        self.assertNotIn(CuteTransposedSlabReductionHeuristic, CUTE_HEURISTICS)
        self.assertNotIn(CuteLaneCarryOneWaveHeuristic, CUTE_HEURISTICS)
        self.assertNotIn(CuteStridedLaunchBoundHeuristic, CUTE_HEURISTICS)
        self.assertNotIn(CuteFallbackTileHeuristic, CUTE_HEURISTICS)
        self.assertNotIn(CuteAtomicAddSlotsHeuristic, CUTE_HEURISTICS)
        self.assertEqual(
            CUTE_SEED_FACT_HEURISTICS,
            (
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
            ),
        )
        self.assertEqual(
            CuteBackend().seed_fact_heuristics(), CUTE_SEED_FACT_HEURISTICS
        )
        for heuristic in CUTE_SEED_FACT_HEURISTICS:
            self.assertEqual(
                compiler_seed_specialization_facts("cute", (heuristic.name,)),
                heuristic.CACHE_SPECIALIZATION_FACTS,
            )

    def test_other_backend_registries_are_pinned(self) -> None:
        expected = {
            "triton": (
                "triton_h100_formula_matmul",
                "triton_h100_multi_matmul",
                "triton_skinny_gemm",
                "triton_amd_cdna_matmul",
                "triton_b200_packed_mxfp8",
                "triton_b200_formula_matmul",
                "triton_b200_multi_matmul",
                "triton_matmul_reduction_epilogue",
                "triton_reduction",
                "triton_reduction_narrow",
                "triton_reduction_split",
                "triton_pointwise",
            ),
            "tileir": (
                "tileir_matmul",
                "tileir_row_reduction",
                "tileir_small_reduction",
                "tileir_chunk_reduction",
            ),
            "pallas": (
                "pallas_matmul_no_tiling_seed",
                "pallas_matmul_f32_no_tiling_seed",
            ),
            "metal": (
                "metal_pointwise",
                "metal_nd_pointwise",
                "metal_strided_reduction",
                "metal_strict_row_scan",
                "metal_output_row_stream",
                "metal_grid_row_reduction",
                "metal_row_reduction",
                "metal_reread_row",
                "metal_counted_row_scan",
                "metal_streaming_reduction",
                "metal_mpp_stage_nibbles",
                "metal_staged_matmul",
                "metal_fragment_matmul",
                "metal_nax_matmul",
                "metal_share_matmul",
                "metal_mpp_matmul",
                "metal_mpp_chain",
                "metal_split_reduction",
                "metal_slice_epilogue",
                "metal_threaded_partial_reduction",
                "metal_row_carry",
                "metal_merge_rows",
            ),
        }
        for backend, names in expected.items():
            with self.subTest(backend):
                self.assertEqual(
                    tuple(heuristic.name for heuristic in get_heuristics(backend)),
                    names,
                )
        for backend in (
            TritonBackend(),
            TileIRBackend(),
            PallasBackend(),
            MetalBackend(),
        ):
            self.assertEqual(
                backend.autotuner_heuristics(), HEURISTICS_BY_BACKEND[backend.name]
            )
        self.assertEqual(get_heuristics("synthetic"), ())

    def test_backend_hook_defaults_are_no_ops(self) -> None:
        env = MagicMock()
        device_ir = MagicMock()
        configs = [MagicMock()]
        for backend in (MetalBackend(), TritonBackend()):
            with self.subTest(backend.name):
                self.assertEqual(backend.seed_fact_heuristics(), ())
                self.assertEqual(
                    backend.register_seed_facts(env, device_ir), frozenset()
                )
                self.assertIs(
                    backend.postprocess_seed_configs(env, device_ir, configs), configs
                )
                self.assertIsNone(backend.register_coverage_groups(env, device_ir))
        self.assertIsNone(_registered_backend("synthetic"))
        self.assertIsInstance(_registered_backend("cute"), CuteBackend)


class TestMatmulFacts(TestCase):
    def test_rank_reduction_scaled_accumulator_fact(self) -> None:
        from operator import eq
        from types import SimpleNamespace

        from helion._compiler.device_ir_analysis import (
            _rank_reduction_scaled_baddbmm_batch_block_id,
        )
        from helion._compiler.inductor_lowering import ReductionLowering

        graph = torch.fx.Graph()

        def tensor(result: torch.fx.Node, shape: tuple[int, ...]) -> torch.fx.Node:
            result.meta["val"] = torch.empty(shape)
            return result

        acc = tensor(graph.placeholder("acc"), (1, 64, 64))
        scores = tensor(graph.call_function(torch.ops.aten.bmm.default), (1, 64, 32))
        reduction = tensor(
            graph.call_function(torch.ops.aten.sum.dim_IntList, (scores, [-1])),
            (1, 64),
        )
        reduction.meta["lowering"] = object.__new__(ReductionLowering)
        scaled = tensor(
            graph.call_function(torch.ops.aten.mul.Tensor, (acc, reduction)),
            (1, 64, 64),
        )
        output = tensor(
            graph.call_function(
                torch.ops.aten.baddbmm.default, (scaled, scores, scores)
            ),
            (1, 64, 64),
        )
        env = SimpleNamespace(known_equal=eq, get_block_id=lambda _: 0)

        self.assertEqual(_rank_reduction_scaled_baddbmm_batch_block_id(output, env), 0)
        reduction.meta["val"] = torch.empty(1, 64, 1)
        self.assertIsNone(_rank_reduction_scaled_baddbmm_batch_block_id(output, env))

    @pytest.mark.usefixtures("seeds_by_structure")
    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("Compiler matmul facts are not collected in ref eager mode")
    def test_matmul_facts_record_kernel_structure(self) -> None:
        @helion.kernel(backend=_FACTS_BACKEND)
        def matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = acc.to(x.dtype)
            return out

        @helion.kernel(backend=_FACTS_BACKEND)
        def matmul_epilogue(
            x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = (acc + bias[tile_n]).to(x.dtype)
            return out

        @helion.kernel(backend=_FACTS_BACKEND)
        def two_matmuls(
            x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc0 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc0 = torch.addmm(acc0, x[tile_m, tile_k], y[tile_k, tile_n])
                    acc1 = torch.addmm(acc1, x[tile_m, tile_k], z[tile_k, tile_n])
                out[tile_m, tile_n] = (acc0 + acc1).to(x.dtype)
            return out

        @helion.kernel(backend=_FACTS_BACKEND)
        def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m = x.size(0)
            out = torch.empty_like(x)
            for tile_m in hl.tile(m):
                out[tile_m] = x[tile_m] + y[tile_m]
            return out

        x = torch.empty([1024, 4096], device=DEVICE, dtype=HALF_DTYPE)
        y = torch.empty([4096, 8192], device=DEVICE, dtype=HALF_DTYPE)
        z = torch.empty([4096, 8192], device=DEVICE, dtype=HALF_DTYPE)
        bias = torch.empty([8192], device=DEVICE, dtype=HALF_DTYPE)
        add_x = torch.empty([1024], device=DEVICE, dtype=HALF_DTYPE)
        add_y = torch.empty([1024], device=DEVICE, dtype=HALF_DTYPE)

        cases = (
            ("gemm", matmul, (x, y), 1),
            ("gemm_epilogue", matmul_epilogue, (x, y, bias), 1),
            ("gemm_gemm", two_matmuls, (x, y, z), 2),
            ("add", add, (add_x, add_y), 0),
        )

        for name, kernel, args, expected_facts in cases:
            with (
                self.subTest(name=name),
                patch(
                    "helion._hardware.get_hardware_info",
                    return_value=HOPPER_HARDWARE,
                ),
            ):
                bound = kernel.bind(args)

            self.assertEqual(len(bound.config_spec.matmul_facts), expected_facts)
            if expected_facts == 0:
                # No matmul fact: a pure-pointwise kernel (add) is instead seeded by
                # the backend's pointwise heuristic. Assert it routes there (and is
                # seeded), not the pre-pointwise-heuristic expectation of no seed at all.
                pointwise_heuristic = {
                    "triton": "triton_pointwise",
                    "cute": "cute_pointwise_vec",
                }[_FACTS_BACKEND]
                self.assertEqual(
                    bound.config_spec.autotuner_heuristics, [pointwise_heuristic]
                )
                if _FACTS_BACKEND == "triton":
                    self.assertEqual(len(bound.config_spec.compiler_seed_configs), 1)
                else:
                    # cute_pointwise_vec seeds several layout variants.
                    self.assertTrue(bound.config_spec.compiler_seed_configs)
            for fact in bound.config_spec.matmul_facts:
                self.assertEqual(fact.lhs_ndim, 2)
                self.assertEqual(fact.rhs_ndim, 2)
                self.assertEqual(
                    (fact.static_m, fact.static_n, fact.static_k),
                    (1024, 8192, 4096),
                )
                self.assertIsNotNone(fact.m_block_id)
                self.assertIsNotNone(fact.n_block_id)
                self.assertIsNotNone(fact.k_block_id)
                self.assertEqual(fact.lhs_dtype, HALF_DTYPE)
                self.assertEqual(fact.rhs_dtype, HALF_DTYPE)

    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("Compiler matmul facts are not collected in ref eager mode")
    def test_matmul_fact_identity_does_not_depend_on_graph_walk_order(self) -> None:
        from helion._compiler.device_ir_analysis import DeviceIRAnalysis

        @helion.kernel(backend=_FACTS_BACKEND, static_shapes=True)
        def two_matmuls(
            x0: torch.Tensor,
            y0: torch.Tensor,
            x1: torch.Tensor,
            y1: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m0, k0 = x0.shape
            _, n0 = y0.shape
            out0 = torch.empty([m0, n0], device=x0.device, dtype=x0.dtype)
            m1, k1 = x1.shape
            _, n1 = y1.shape
            out1 = torch.empty([m1, n1], device=x1.device, dtype=x1.dtype)
            for tile_m0, tile_n0 in hl.tile([m0, n0]):
                out0[tile_m0, tile_n0] = hl.dot(
                    x0[tile_m0, :],
                    y0[:, tile_n0],
                )

            for tile_m1, tile_n1 in hl.tile([m1, n1]):
                out1[tile_m1, tile_n1] = hl.dot(
                    x1[tile_m1, :],
                    y1[:, tile_n1],
                )
            return out0, out1

        args = (
            torch.empty([64, 32], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([32, 96], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([128, 64], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([64, 160], device=DEVICE, dtype=HALF_DTYPE),
        )
        original = DeviceIRAnalysis.kernel_matmul_fact

        def reverse_walk_order(
            analysis: DeviceIRAnalysis,
            *method_args: object,
            **method_kwargs: object,
        ) -> object:
            analysis.dot_nodes = analysis.dot_nodes[::-1]
            return original(analysis, *method_args, **method_kwargs)

        with patch.object(DeviceIRAnalysis, "kernel_matmul_fact", reverse_walk_order):
            spec = two_matmuls.bind(args).config_spec

        fact = spec.kernel_matmul_fact
        assert fact is not None
        self.assertTrue(fact.attribution_complete)
        self.assertEqual(
            [
                (resolved.fact.static_m, resolved.fact.static_n)
                for resolved in fact.matmuls
            ],
            [(64, 96), (128, 160)],
        )

    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("Compiler matmul facts are not collected in ref eager mode")
    def test_bmm_dtype_and_nested_loop_ancestry(self) -> None:
        @helion.kernel(backend=_FACTS_BACKEND, static_shapes=True)
        def nested_attention(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
        ) -> torch.Tensor:
            batches = q.size(0)
            heads = hl.specialize(q.size(1))
            queries = q.size(2)
            keys = k.size(2)
            dim = hl.specialize(q.size(3))
            out = torch.empty_like(q)
            for batch in hl.grid(batches):
                for tile_q in hl.tile(queries):
                    query = q[batch, :, tile_q, :]
                    acc = hl.zeros([heads, tile_q, dim], dtype=torch.float32)
                    for tile_kv in hl.tile(keys):
                        key = k[batch, :, tile_kv, :]
                        value = v[batch, :, tile_kv, :]
                        scores = torch.bmm(
                            query,
                            key.transpose(-2, -1),
                            torch.float32,
                        )
                        acc = acc + torch.bmm(scores.to(value.dtype), value)
                    out[batch, :, tile_q, :] = acc.to(out.dtype)
            return out

        args = tuple(
            torch.empty([2, 4, 128, 64], device=DEVICE, dtype=HALF_DTYPE)
            for _ in range(3)
        )
        spec = nested_attention.bind(args).config_spec
        fact = spec.kernel_matmul_fact
        assert fact is not None
        self.assertEqual(len(spec.matmul_facts), 2)
        self.assertTrue(fact.attribution_complete)

        query_block_id = spec.matmul_facts[0].m_block_id
        key_block_id = spec.matmul_facts[0].n_block_id
        assert query_block_id is not None
        assert key_block_id is not None
        qk, pv = fact.matmuls
        self.assertEqual(
            (
                qk.fact.m_block_id,
                qk.fact.static_m,
                qk.fact.n_block_id,
                qk.fact.static_n,
                qk.fact.k_block_id,
                qk.fact.static_k,
            ),
            (query_block_id, 128, key_block_id, 128, None, 64),
        )
        self.assertEqual(
            (
                pv.fact.m_block_id,
                pv.fact.static_m,
                pv.fact.n_block_id,
                pv.fact.static_n,
                pv.fact.k_block_id,
                pv.fact.static_k,
            ),
            (query_block_id, 128, None, 64, key_block_id, 128),
        )
        nested_axes = [
            {axis.block_id for axis in region.loop_axes}
            for region in fact.pipelined_regions
        ]
        # ``out[batch, :, tile_q, :]`` partitions the fresh output by the
        # query tile, so the CuTe backend promotes that tile into the launch
        # grid (promote_partitioned_output_axis); the key loop then nests
        # directly under the grid.  Triton keeps both as nested loop axes.
        if query_block_id in spec.grid_block_ids:
            self.assertTrue(any(key_block_id in axes for axes in nested_axes))
        else:
            self.assertTrue(
                any(
                    {query_block_id, key_block_id}.issubset(axes)
                    for axes in nested_axes
                )
            )

    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("Compiler matmul facts are not collected in ref eager mode")
    def test_symbolic_loop_bound_retains_expression_and_origins(self) -> None:
        @helion.kernel(backend=_FACTS_BACKEND, static_shapes=True)
        def prefix_matmul(
            lhs: torch.Tensor,
            rhs: torch.Tensor,
        ) -> torch.Tensor:
            rows, _ = lhs.shape
            cols = hl.specialize(rhs.size(1))
            block_m = hl.register_block_size(rows)
            block_k = hl.register_block_size(64, 64)
            out = torch.empty([rows, cols], device=lhs.device, dtype=lhs.dtype)
            for tile_m in hl.tile(rows, block_size=block_m):
                acc = hl.zeros([tile_m, cols], dtype=torch.float32)
                for tile_k in hl.tile(
                    (tile_m.id + 2) * block_m,
                    block_size=block_k,
                ):
                    acc = hl.dot(
                        lhs[tile_m, tile_k],
                        rhs[tile_k, :],
                        acc=acc,
                    )
                out[tile_m, :] = acc.to(out.dtype)
            return out

        args = (
            torch.empty([256, 512], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([512, 64], device=DEVICE, dtype=HALF_DTYPE),
        )
        spec = prefix_matmul.bind(args).config_spec
        fact = spec.kernel_matmul_fact
        assert fact is not None
        resolved = fact.matmuls[0]
        inner_block_id = resolved.fact.k_block_id
        outer_block_id = resolved.fact.m_block_id
        assert inner_block_id is not None
        assert outer_block_id is not None
        axis = next(
            axis for axis in resolved.site.loop_axes if axis.block_id == inner_block_id
        )
        self.assertIsNone(axis.extent)
        bound = axis.symbolic_bound
        assert bound is not None
        self.assertEqual(
            {block_id for _symbol, block_id in bound.block_size_symbols},
            {outer_block_id},
        )
        self.assertEqual(
            {block_id for _symbol, block_id in bound.tile_id_symbols},
            {outer_block_id},
        )
        recorded_symbols = {
            symbol
            for symbol, _block_id in (
                *bound.block_size_symbols,
                *bound.tile_id_symbols,
            )
        }
        self.assertEqual(bound.expression.free_symbols, recorded_symbols)


class TestTritonSkinnyGemmHeuristic(TestCase):
    def _make_triton_env_with_block_sizes(
        self,
        m_max: int = 8192,
        n_max: int = 8192,
        k_max: int = 8192,
    ) -> MagicMock:
        spec = ConfigSpec(backend=TritonBackend())
        spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=m_max))
        spec.block_sizes.append(BlockSizeSpec(block_id=1, size_hint=n_max))
        spec.block_sizes.append(BlockSizeSpec(block_id=2, size_hint=k_max))
        env = MagicMock()
        env.backend_name = "triton"
        env.backend = TritonBackend()
        env.config_spec = spec
        env.device = DEVICE
        env.settings = Settings()
        return env

    def _matmul_fact(
        self,
        static_m: int = 1024,
        static_n: int = 8192,
        static_k: int = 4096,
        *,
        lhs_ndim: int = 2,
        rhs_ndim: int = 2,
        m_block_id: int | None = 0,
        n_block_id: int | None = 1,
        k_block_id: int | None = 2,
        dtype: torch.dtype = HALF_DTYPE,
    ) -> MatmulFact:
        return MatmulFact(
            lhs_ndim=lhs_ndim,
            rhs_ndim=rhs_ndim,
            m_block_id=m_block_id,
            n_block_id=n_block_id,
            k_block_id=k_block_id,
            static_m=static_m,
            static_n=static_n,
            static_k=static_k,
            lhs_dtype=dtype,
            rhs_dtype=dtype,
        )

    def test_triton_skinny_gemm_seed_eligibility_and_config(
        self,
    ) -> None:
        # The dense TritonH100FormulaMatmulHeuristic ALSO fires on every clean 2-D static matmul on
        # sm90 (by design — it is the H100 dense seed). So this test checks the SKINNY
        # heuristic's OWN contribution (its name + [64,64,256] config present-or-absent),
        # robust to the H100 seeds co-existing in the list. expected_skinny = the skinny config
        # when the skinny rule fires, else None.
        cases = (
            ("hopper", HOPPER_HARDWARE, [self._matmul_fact()], [64, 64, 256]),
            ("mi350", MI350_HARDWARE, [self._matmul_fact()], [64, 64, 256]),
            ("blackwell", BLACKWELL_HARDWARE, [self._matmul_fact()], None),
            (
                "balanced_shape",
                HOPPER_HARDWARE,
                [self._matmul_fact(static_m=4096, static_n=4096)],
                None,
            ),
            (
                "multiple_matmuls",
                HOPPER_HARDWARE,
                [self._matmul_fact(), self._matmul_fact()],
                None,
            ),
        )
        for name, hardware, case_facts, expected_skinny in cases:
            env = self._make_triton_env_with_block_sizes()
            env.config_spec.matmul_facts.extend(case_facts)
            with (
                self.subTest(name=name),
                patch(
                    "helion._hardware.get_hardware_info",
                    return_value=hardware,
                ),
            ):
                configs = compiler_seed_configs(env, MagicMock())

            block_size_lists = [config.config["block_sizes"] for config in configs]
            if expected_skinny is not None:
                self.assertIn(
                    TritonSkinnyGemmHeuristic.name,
                    env.config_spec.autotuner_heuristics,
                )
                self.assertIn(expected_skinny, block_size_lists)
            else:
                self.assertNotIn(
                    TritonSkinnyGemmHeuristic.name,
                    env.config_spec.autotuner_heuristics,
                )

    def test_triton_skinny_gemm_seed_clamps_to_static_dims(self) -> None:
        env = self._make_triton_env_with_block_sizes(
            m_max=16,
            n_max=8192,
            k_max=128,
        )
        env.config_spec.matmul_facts.append(
            self._matmul_fact(static_m=16, static_n=8192, static_k=128)
        )

        config = TritonSkinnyGemmHeuristic.get_seed_config(env, MagicMock())

        assert config is not None
        self.assertEqual(config.config["block_sizes"], [16, 64, 128])

    def test_triton_skinny_gemm_seed_follows_the_block_slots(self) -> None:
        # An [n, m] tile loop: block id 0 (the helper's first slot) is N, of
        # 8192, and block id 1 is M, of 16.
        env = self._make_triton_env_with_block_sizes(m_max=8192, n_max=16, k_max=128)
        env.config_spec.matmul_facts.append(
            self._matmul_fact(
                static_m=16,
                static_n=8192,
                static_k=128,
                m_block_id=1,
                n_block_id=0,
            )
        )

        with patch("helion._hardware.get_hardware_info", return_value=MI350_HARDWARE):
            self.assertTrue(TritonSkinnyGemmHeuristic.is_eligible(env, MagicMock()))
        config = TritonSkinnyGemmHeuristic.get_seed_config(env, MagicMock())

        assert config is not None
        self.assertEqual(config.config["block_sizes"], [64, 16, 128])
        # A config of the spec: the search takes it as it is.
        env.config_spec.compiler_seed_configs = [config]
        generation = env.config_spec.create_config_generation()
        ((_, transferred),) = generation.seed_flat_config_pairs()
        self.assertEqual(transferred.config["block_sizes"], [64, 16, 128])

    def test_triton_skinny_gemm_seed_declines_other_slots(self) -> None:
        # A fourth tunable axis, which the seed would not size, and M and K
        # in one slot (of the two the spec has), which would take one of
        # their sizes only.
        extra = self._make_triton_env_with_block_sizes()
        extra.config_spec.block_sizes.append(BlockSizeSpec(block_id=3, size_hint=64))
        extra.config_spec.matmul_facts.append(self._matmul_fact())
        shared = self._make_triton_env_with_block_sizes()
        shared.config_spec.block_sizes.disable_block_id(2)
        shared.config_spec.matmul_facts.append(self._matmul_fact(k_block_id=0))
        for name, env in {"fourth axis": extra, "M and K shared": shared}.items():
            with (
                self.subTest(name=name),
                patch(
                    "helion._hardware.get_hardware_info",
                    return_value=MI350_HARDWARE,
                ),
            ):
                self.assertFalse(
                    TritonSkinnyGemmHeuristic.is_eligible(env, MagicMock())
                )

    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler seed configs are not generated in ref eager mode")
    def test_triton_skinny_gemm_seed_in_initial_population(self) -> None:
        @helion.kernel(backend="triton")
        def triton_matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = acc.to(x.dtype)
            return out

        @helion.kernel(backend="triton")
        def triton_matmul_epilogue(
            x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = (acc + bias[tile_n]).to(x.dtype)
            return out

        @helion.kernel(backend="triton")
        def triton_two_matmuls(
            x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc0 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc0 = torch.addmm(acc0, x[tile_m, tile_k], y[tile_k, tile_n])
                    acc1 = torch.addmm(acc1, x[tile_m, tile_k], z[tile_k, tile_n])
                out[tile_m, tile_n] = (acc0 + acc1).to(x.dtype)
            return out

        x = torch.empty([1024, 4096], device=DEVICE, dtype=HALF_DTYPE)
        y = torch.empty([4096, 8192], device=DEVICE, dtype=HALF_DTYPE)
        z = torch.empty([4096, 8192], device=DEVICE, dtype=HALF_DTYPE)
        bias = torch.empty([8192], device=DEVICE, dtype=HALF_DTYPE)
        cases = (
            ("gemm", triton_matmul, (x, y), True),
            ("gemm_epilogue", triton_matmul_epilogue, (x, y, bias), True),
            ("gemm_gemm", triton_two_matmuls, (x, y, z), False),
        )
        seed_block_sizes = [64, 64, 256]

        def assert_skinny_gemm_seeded(configs: list[helion.Config]) -> None:
            self.assertIn(
                seed_block_sizes,
                [config.config["block_sizes"] for config in configs],
            )

        for name, kernel, args, expect_seed in cases:
            with (
                self.subTest(name=name),
                patch(
                    "helion._hardware.get_hardware_info",
                    return_value=HOPPER_HARDWARE,
                ),
            ):
                bound = kernel.bind(args)
                heuristic = TritonSkinnyGemmHeuristic

                config_gen = bound.config_spec.create_config_generation()
                compiler_seed_block_sizes = [
                    config.config["block_sizes"]
                    for config in bound.config_spec.compiler_seed_configs
                ]

                if expect_seed:
                    self.assertIn(
                        TritonSkinnyGemmHeuristic.name,
                        bound.config_spec.autotuner_heuristics,
                    )
                    self.assertTrue(
                        heuristic.is_eligible(bound.env, bound.host_function.device_ir)
                    )
                    seed_config = heuristic.get_seed_config(
                        bound.env, bound.host_function.device_ir
                    )
                    assert seed_config is not None
                    self.assertEqual(
                        seed_config.config["block_sizes"],
                        seed_block_sizes,
                    )
                    self.assertIn(seed_block_sizes, compiler_seed_block_sizes)
                    # The initial population includes every compiler seed; the dense
                    # H100 heuristic now plants its own seeds alongside skinny's, so ask
                    # for a population large enough to contain all seeds (not just 2).
                    assert_skinny_gemm_seeded(
                        config_gen.random_population(len(compiler_seed_block_sizes) + 2)
                    )
                else:
                    self.assertFalse(
                        heuristic.is_eligible(bound.env, bound.host_function.device_ir)
                    )
                    self.assertNotIn(
                        TritonSkinnyGemmHeuristic.name,
                        bound.config_spec.autotuner_heuristics,
                    )


class TestTritonH100MatmulHeuristic(TestCase):
    """The H100 (sm90) dense-matmul budget-formula seed heuristic."""

    def _matmul_fact(
        self,
        static_m: int = 4096,
        static_n: int = 4096,
        static_k: int = 4096,
        *,
        lhs_ndim: int = 2,
        rhs_ndim: int = 2,
        dtype: torch.dtype = torch.bfloat16,
    ) -> MatmulFact:
        return MatmulFact(
            lhs_ndim=lhs_ndim,
            rhs_ndim=rhs_ndim,
            m_block_id=0,
            n_block_id=1,
            k_block_id=2,
            static_m=static_m,
            static_n=static_n,
            static_k=static_k,
            lhs_dtype=dtype,
            rhs_dtype=dtype,
        )

    def _make_env(self) -> MagicMock:
        spec = ConfigSpec(backend=TritonBackend())
        for bid in range(3):
            spec.block_sizes.append(BlockSizeSpec(block_id=bid, size_hint=8192))
        env = MagicMock()
        env.backend_name = "triton"
        env.backend = TritonBackend()
        env.config_spec = spec
        env.device = DEVICE
        env.settings = Settings()
        return env

    def _attach_matmul(self, env: MagicMock, fact: MatmulFact) -> None:
        env.config_spec.matmul_facts.append(fact)
        kinds = tuple(
            (DotAxisKind.TUNABLE_TILED if extent is not None else DotAxisKind.UNKNOWN)
            for extent in (fact.static_m, fact.static_n, fact.static_k)
        )
        axes = DotAxes(
            kinds[0],
            kinds[1],
            kinds[2],
            fact.static_m,
            fact.static_n,
            fact.static_k,
        )
        site = DotSite(graph_id=-1, updates_carry=False)
        env.config_spec.kernel_matmul_fact = KernelMatmulFact(
            matmuls=(ResolvedMatmulFact(fact, axes, site),),
            knob_users=(
                (fact.m_block_id, ((0, "m"),)),
                (fact.n_block_id, ((0, "n"),)),
                (fact.k_block_id, ((0, "k"),)),
            ),
            sequential_loop_trips=1,
            live_dot_outputs=(),
            live_promoted_lhs=(),
            live_tile_steps=(),
            pipelined_regions=(),
            resident_regions=(),
            attribution_complete=True,
        )

    def test_budget_formula_is_deterministic_per_regime(self) -> None:
        # Pure formula (fixed num_sm=132, H100), exercising every lever. Returns the tile
        # tuple (bm, bn, bk, num_warps, num_stages, l2_grouping).
        sm = 132
        # big compute-bound cube: wide-N [128,256], num_warps=8, num_stages=4; block_k scales
        # with operand WIDTH via SMEM (fp8 1B -> 128, bf16 2B -> 64, fp32 4B -> 32).
        self.assertEqual(
            _h100_matmul_tile(4096, 4096, 4096, 2, sm, 1), (128, 256, 64, 8, 4, 1)
        )
        self.assertEqual(
            _h100_matmul_tile(4096, 4096, 4096, 1, sm, 1), (128, 256, 128, 8, 4, 1)
        )
        self.assertEqual(
            _h100_matmul_tile(4096, 4096, 4096, 4, sm, 1), (128, 256, 32, 8, 4, 1)
        )
        # tall tile-grid (grid_m >> grid_n) -> l2_grouping=2.
        self.assertEqual(_h100_matmul_tile(16384, 512, 8192, 2, sm, 1)[5], 2)
        # deep-K small-MN -> deepen the pipeline (num_stages 6, SMEM-permitting).
        self.assertEqual(_h100_matmul_tile(256, 256, 12288, 2, sm, 1)[4], 6)
        # saturated fused batched dot (huge pinned grid): tile capped to <=[64,128] for
        # occupancy AND num_stages capped to 2 (deep pipeline is redundant when occupancy
        # already hides latency).
        bm, bn, _bk, _w, ns, _l2 = _h100_matmul_tile(64, 128, 256, 2, sm, 10240)
        self.assertLessEqual(bm, 64)
        self.assertLessEqual(bn, 128)
        self.assertEqual(ns, 2)
        # a bare GEMM (pinned_grid==1) at the SAME tile keeps the deep pipeline.
        self.assertGreater(_h100_matmul_tile(64, 128, 256, 2, sm, 1)[4], 2)

    def test_eligibility(self) -> None:
        cases = (
            ("hopper_single_static", HOPPER_HARDWARE, [self._matmul_fact()], True),
            ("blackwell_off", BLACKWELL_HARDWARE, [self._matmul_fact()], False),
            ("mi350_off", MI350_HARDWARE, [self._matmul_fact()], False),
            (
                "multiple_matmuls",
                HOPPER_HARDWARE,
                [self._matmul_fact(), self._matmul_fact()],
                False,
            ),
            (
                "non_static",
                HOPPER_HARDWARE,
                [self._matmul_fact(static_m=None)],
                False,
            ),
            # fp8 (both operands 1-byte float) is declined: the budget tile would trigger the
            # Triton fp8-accumulator bug (block_m>=64 -> never-promoted QGMMA accumulator). See
            # TritonH100FormulaMatmulHeuristic.is_eligible. bf16/fp16/fp32 stay eligible above.
            (
                "fp8_declined",
                HOPPER_HARDWARE,
                [self._matmul_fact(dtype=torch.float8_e4m3fn)],
                False,
            ),
        )
        for name, hardware, case_facts, eligible in cases:
            env = self._make_env()
            if len(case_facts) == 1:
                self._attach_matmul(env, case_facts[0])
            else:
                env.config_spec.matmul_facts.extend(case_facts)
            with (
                self.subTest(name=name),
                patch("helion._hardware.get_hardware_info", return_value=hardware),
            ):
                self.assertEqual(
                    TritonH100FormulaMatmulHeuristic.is_eligible(env, MagicMock()),
                    eligible,
                )

    def test_ranked_multi_seed_and_width_merge(self) -> None:
        with patch("helion._hardware.get_hardware_info", return_value=HOPPER_HARDWARE):
            # rank-0 (Product A) == get_seed_config; the ranked list has diverse alternates.
            env = self._make_env()
            self._attach_matmul(env, self._matmul_fact())
            ranked = TritonH100FormulaMatmulHeuristic.get_seed_configs(env, MagicMock())
            primary = TritonH100FormulaMatmulHeuristic.get_seed_config(env, MagicMock())
            assert ranked is not None and primary is not None
            self.assertGreater(len(ranked), 2)
            self.assertEqual(
                ranked[0].config["block_sizes"], primary.config["block_sizes"]
            )
            self.assertEqual(len(ranked), len({repr(dict(c)) for c in ranked}))

            # 16-bit merge: bf16 and fp16 produce the IDENTICAL seed (width key, not dtype kind).
            env_bf16 = self._make_env()
            self._attach_matmul(env_bf16, self._matmul_fact(dtype=torch.bfloat16))
            env_fp16 = self._make_env()
            self._attach_matmul(env_fp16, self._matmul_fact(dtype=torch.float16))
            bf16 = TritonH100FormulaMatmulHeuristic.get_seed_config(
                env_bf16, MagicMock()
            )
            fp16 = TritonH100FormulaMatmulHeuristic.get_seed_config(
                env_fp16, MagicMock()
            )
            assert bf16 is not None and fp16 is not None
            self.assertEqual(dict(bf16), dict(fp16))

    @onlyBackends(["triton"])
    @skipIfTileIR(
        "seed heuristics dispatch on backend_name, which is 'tileir' not 'triton'"
    )
    @skipIfRefEager("Compiler heuristics are not collected in ref eager mode")
    def test_fires_on_batched_dot_and_pins_batch_to_one(self) -> None:
        # A genuine BATCHED dot (bmm's baddbmm: 3-D operands + a tunable batch axis) fires, and
        # the seed pins every batch/outer axis to 1 (one CTA per batch — a no-reuse parallel axis)
        # while sizing only the dot's M/N/K by the budget. fp32 inputs keep this torch-version
        # independent (16-bit baddbmm needs torch>=2.8); the levers tested here are dtype-agnostic.
        bmm = import_example("bmm").bmm

        a = torch.randn(16, 512, 512, device=DEVICE, dtype=torch.float32)
        b = torch.randn(16, 512, 512, device=DEVICE, dtype=torch.float32)
        with patch("helion._hardware.get_hardware_info", return_value=HOPPER_HARDWARE):
            k = helion.kernel(bmm.fn, static_shapes=True)
            bound = k.bind(k.normalize_args(a, b))
            spec = bound.env.config_spec
            fact = spec.matmul_facts[0]
            self.assertGreaterEqual(fact.lhs_ndim, 3)  # a 3-D (batched) dot
            self.assertGreater(len(spec.block_sizes), 3)  # batch axis is tunable
            self.assertIn(
                TritonH100FormulaMatmulHeuristic.name, spec.autotuner_heuristics
            )
            seed = TritonH100FormulaMatmulHeuristic.get_seed_config(
                bound.env, bound.host_function.device_ir
            )
            assert seed is not None
            block_sizes = seed.config["block_sizes"]
            mnk = {fact.m_block_id, fact.n_block_id, fact.k_block_id}
            batch_axes = [
                i
                for i in range(len(spec.block_sizes))
                if spec.block_sizes[i].block_id not in mnk
            ]
            self.assertTrue(batch_axes)  # there is a batch/outer axis
            for i in batch_axes:
                self.assertEqual(block_sizes[i], 1)  # pinned to 1


class TestRopePointwiseSeed(TestCase):
    """Rope (split/join rotate) is handled by the pointwise seed: its heavy untiled
    [heads, head_dim] slab collapses the tunable tile, while a plain elementwise kernel
    of the same dtype gets a bandwidth-sized tile.
    """

    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler heuristics are not collected in ref eager mode")
    def test_rope_collapses_tile_elementwise_does_not(self) -> None:
        @helion.kernel(backend="triton")
        def rope_like(
            q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
        ) -> torch.Tensor:
            batch, heads, seq_len, head_dim = q.size()
            half_dim = head_dim // 2
            out = torch.empty_like(q)
            for tile_b, tile_t in hl.tile([batch, seq_len]):
                cos_pair = (
                    cos[tile_b, tile_t, :]
                    .to(torch.float32)
                    .reshape([tile_b, tile_t, 2, half_dim])
                    .permute(0, 1, 3, 2)
                )
                cos_first, cos_second = hl.split(cos_pair)
                q_pair = (
                    q[tile_b, :, tile_t, :]
                    .to(torch.float32)
                    .reshape([tile_b, heads, tile_t, 2, half_dim])
                    .permute(0, 1, 2, 4, 3)
                )
                q_first, q_second = hl.split(q_pair)
                out[tile_b, :, tile_t, :] = (
                    hl.join(
                        q_first * cos_first[:, None, :, :],
                        q_second * cos_second[:, None, :, :],
                    )
                    .permute(0, 1, 2, 4, 3)
                    .reshape([tile_b, heads, tile_t, head_dim])
                    .to(out.dtype)
                )
            return out

        @helion.kernel(backend="triton")
        def elementwise(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m, tile_n in hl.tile(x.size()):
                out[tile_m, tile_n] = x[tile_m, tile_n] * y[tile_m, tile_n]
            return out

        q = torch.randn(2, 8, 256, 64, device=DEVICE, dtype=HALF_DTYPE)
        angles = torch.randn(2, 256, 64, device=DEVICE, dtype=HALF_DTYPE)
        rope = rope_like.bind((q, torch.cos(angles), torch.sin(angles)))
        self.assertTrue(
            TritonPointwiseSeedHeuristic.is_eligible(
                rope.env, rope.host_function.device_ir
            )
        )
        with rope.env:
            rope_seed = TritonPointwiseSeedHeuristic.get_seed_config(
                rope.env, rope.host_function.device_ir
            )
        # Heavy untiled [heads, head_dim] slab → the tunable tile collapses (not tiled past ~1).
        self.assertLessEqual(math.prod(rope_seed.config["block_sizes"]), 8)

        xy = (
            torch.randn(512, 512, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(512, 512, device=DEVICE, dtype=HALF_DTYPE),
        )
        ew = elementwise.bind(xy)
        self.assertTrue(
            TritonPointwiseSeedHeuristic.is_eligible(ew.env, ew.host_function.device_ir)
        )
        with ew.env:
            ew_seed = TritonPointwiseSeedHeuristic.get_seed_config(
                ew.env, ew.host_function.device_ir
            )
        # Plain elementwise (no slab) → a bandwidth-sized tile, not collapsed.
        self.assertGreater(math.prod(ew_seed.config["block_sizes"]), 8)


class TestPointwiseComputeItemsize(TestCase):
    """``compute_itemsize`` measures DATA width, not index width.

    The fact walks only what reaches a load/store's data path, so int64 address
    arithmetic does not inflate it. The split is data-vs-address, not
    float-vs-integer -- both directions are asserted here.
    """

    @staticmethod
    def _fact(kernel: object, args: tuple[object, ...]) -> object:
        bound = kernel.bind(args)  # pyrefly: ignore [missing-attribute]
        facts = bound.config_spec.pointwise_facts
        assert len(facts) == 1, facts
        return facts[0]

    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("Compiler pointwise facts are not collected in ref eager mode")
    def test_int64_indexing_does_not_inflate_compute_itemsize(self) -> None:
        # int64-INDEXED but half-precision DATA (promoting to fp32 -> 4).
        # The SCALED subscript is load-bearing: a plain ``x[tile]`` lowers to a
        # ``_get_symnode`` with no tensor val, so no int64 node exists and the test
        # would pass even with the fix reverted.
        @helion.kernel(
            backend=_FACTS_BACKEND, index_dtype=torch.int64, static_shapes=False
        )
        def add_int64_index(x: torch.Tensor) -> torch.Tensor:
            m, n2 = x.shape
            n2 = hl.specialize(n2)
            n = n2 // 2
            out = x.new_empty(m, n)
            for tile_m, tile_n in hl.tile([m, n]):
                a = x[tile_m, 2 * tile_n.index].to(torch.float32)
                b = x[tile_m, 2 * tile_n.index + 1].to(torch.float32)
                out[tile_m, tile_n] = (a * b).to(out.dtype)
            return out

        x = torch.randn(256, 512, device=DEVICE, dtype=HALF_DTYPE)
        bound = add_int64_index.bind((x,))
        self.assertEqual(bound.env.index_dtype, torch.int64)
        # Guard the guard: an int64 tensor is actually present to be picked up.
        self.assertTrue(
            any(
                isinstance(node.meta.get("val"), torch.Tensor)
                and node.meta["val"].dtype == torch.int64
                for graph_info in bound.host_function.device_ir.graphs
                for node in graph_info.graph.nodes
            )
        )
        facts = bound.config_spec.pointwise_facts
        self.assertEqual(len(facts), 1)
        fact = facts[0]
        self.assertEqual(fact.storage_itemsize, 2)
        # 4 = the fp32 compute promotion, not 8 = the int64 index arithmetic.
        self.assertEqual(fact.compute_itemsize, 4)

    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("Compiler pointwise facts are not collected in ref eager mode")
    def test_integer_compute_kernel_reports_its_data_width(self) -> None:
        # Guards against filtering to float dtypes: this DATA is genuinely int64, so
        # 8 is correct and a float-only walk would report 1 and emit a spilling tile.
        @helion.kernel(backend=_FACTS_BACKEND)
        def add_int64_data(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + y[tile]
            return out

        x = torch.ones(256, 256, device=DEVICE, dtype=torch.int64)
        y = torch.ones(256, 256, device=DEVICE, dtype=torch.int64)
        fact = self._fact(add_int64_data, (x, y))
        self.assertEqual(fact.storage_itemsize, 8)
        self.assertEqual(fact.compute_itemsize, 8)

    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("Compiler pointwise facts are not collected in ref eager mode")
    def test_gather_index_tensor_does_not_inflate_compute_itemsize(self) -> None:
        # A gather whose index was itself loaded as int64: the cut at loads means the
        # walk never reaches it, so the data width stays half-precision.
        @helion.kernel(backend=_FACTS_BACKEND)
        def gather_rows(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m, tile_n in hl.tile(x.size()):
                out[tile_m, tile_n] = x[idx[tile_m], tile_n]
            return out

        x = torch.randn(256, 256, device=DEVICE, dtype=HALF_DTYPE)
        idx = torch.zeros(256, device=DEVICE, dtype=torch.int64)
        fact = self._fact(gather_rows, (x, idx))
        self.assertEqual(fact.compute_itemsize, 2)

    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("Compiler pointwise facts are not collected in ref eager mode")
    def test_intermediate_wider_than_every_buffer_is_counted(self) -> None:
        # Why the walk cannot just read buffer dtypes: every buffer is half-precision
        # but an fp64 intermediate is register-resident, and under-reporting it
        # over-estimates ``reg_cap``. ``storage_itemsize`` already covers buffers.
        @helion.kernel(backend=_FACTS_BACKEND)
        def fp64_intermediate(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                a = x[tile].to(torch.float64)
                b = y[tile].to(torch.float64)
                out[tile] = (a * b + a).to(out.dtype)
            return out

        x = torch.randn(256, 256, device=DEVICE, dtype=HALF_DTYPE)
        y = torch.randn(256, 256, device=DEVICE, dtype=HALF_DTYPE)
        fact = self._fact(fp64_intermediate, (x, y))
        self.assertEqual(fact.storage_itemsize, 2)
        self.assertEqual(fact.compute_itemsize, 8)


# Kernels of TestPointwiseGatheredSlab. Each indexes a tensor through an index
# tensor: a gather, or in ``_scatter_rows`` a scatter. Bound, never compiled.
@helion.kernel(backend="triton")
def _lookup(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for tile_t, tile_d in hl.tile([ids.size(0), table.size(1)]):
        out[tile_t, tile_d] = table[ids[tile_t], tile_d]
    return out


@helion.kernel(backend="triton")
def _lookup_scaled(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    scale = math.sqrt(table.size(1))
    for tile_t, tile_d in hl.tile([ids.size(0), table.size(1)]):
        out[tile_t, tile_d] = table[ids[tile_t], tile_d] * scale
    return out


@helion.kernel(backend="triton")
def _lookup_2d_ids(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    batch, seq = ids.size()
    out = table.new_empty([batch, seq, table.size(1)])
    for tile_b, tile_s, tile_d in hl.tile([batch, seq, table.size(1)]):
        out[tile_b, tile_s, tile_d] = table[ids[tile_b, tile_s], tile_d]
    return out


@helion.kernel(backend="triton")
def _lookup_plus_pos(
    ids: torch.Tensor, table: torch.Tensor, pos: torch.Tensor
) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for tile_t, tile_d in hl.tile([ids.size(0), table.size(1)]):
        out[tile_t, tile_d] = table[ids[tile_t], tile_d] + pos[tile_t, tile_d]
    return out


@helion.kernel(backend="triton")
def _lookup_to_fp32(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = torch.empty(
        [ids.size(0), table.size(1)], dtype=torch.float32, device=table.device
    )
    for tile_t, tile_d in hl.tile([ids.size(0), table.size(1)]):
        out[tile_t, tile_d] = table[ids[tile_t], tile_d].to(torch.float32)
    return out


@helion.kernel(backend="triton")
def _lookup_feature_first(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for tile_d, tile_t in hl.tile([table.size(1), ids.size(0)]):
        out[tile_t, tile_d] = table[ids[tile_t], tile_d]
    return out


@helion.kernel(backend="triton")
def _lookup_two_tables(
    ids: torch.Tensor, table: torch.Tensor, other: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = table.new_empty([ids.size(0), table.size(1)])
    out_other = other.new_empty([ids.size(0), other.size(1)])
    for tile_t, tile_d in hl.tile([ids.size(0), table.size(1)]):
        out[tile_t, tile_d] = table[ids[tile_t], tile_d]
        out_other[tile_t, tile_d] = other[ids[tile_t], tile_d]
    return out, out_other


@helion.kernel(backend="triton")
def _lookup_padded(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for tile_t, tile_d in hl.tile([ids.size(0), table.size(1)]):
        token = ids[tile_t]
        row = table[token, tile_d]
        out[tile_t, tile_d] = torch.where(
            (token == 0)[:, None], torch.zeros_like(row), row
        )
    return out


@helion.kernel(backend="triton")
def _lookup_computed_ids(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for tile_t, tile_d in hl.tile([ids.size(0), table.size(1)]):
        out[tile_t, tile_d] = table[ids[tile_t] // 2 + 1, tile_d]
    return out


@helion.kernel(backend="triton")
def _scatter_rows(
    ids: torch.Tensor, src: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile_t, tile_d in hl.tile([ids.size(0), src.size(1)]):
        out[ids[tile_t], tile_d] = src[tile_t, tile_d]
    return out


@helion.kernel(backend="triton")
def _lookup_flattened_ids(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    batch, seq = ids.size()
    out = table.new_empty([batch * seq, table.size(1)])
    for tile_b, tile_s, tile_d in hl.tile([batch, seq, table.size(1)]):
        flat = ids[tile_b, tile_s].reshape(-1)
        rows = (tile_b.index[:, None] * seq + tile_s.index[None, :]).reshape(-1)
        out[rows, tile_d] = table[flat, tile_d]
    return out


@helion.kernel(backend="triton")
def _lookup_two_ids_per_token(
    ids: torch.Tensor, more: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    tokens = ids.size(0)
    out = table.new_empty([2 * tokens, table.size(1)])
    for tile_t, tile_d in hl.tile([tokens, table.size(1)]):
        both = torch.stack([ids[tile_t], more[tile_t]], dim=1).reshape(-1)
        rows = torch.stack([tile_t.index, tile_t.index + tokens], dim=1).reshape(-1)
        out[rows, tile_d] = table[both, tile_d]
    return out


@helion.kernel(backend="triton")
def _lookup_new_axis(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for tile_t, tile_d in hl.tile([ids.size(0), table.size(1)]):
        out[tile_t, tile_d] = table[None, ids[tile_t], tile_d].squeeze(0)
    return out


@helion.kernel(backend="triton")
def _lookup_row_col_pairs(
    rows: torch.Tensor, cols: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    tokens, k = rows.size()
    out = x.new_empty([tokens, k])
    for tile_t in hl.tile(tokens):
        out[tile_t, :] = x[rows[tile_t, :], cols[tile_t, :]]
    return out


@helion.kernel(backend="triton")
def _lookup_cartesian(
    rows: torch.Tensor, cols: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    out = x.new_empty([x.size(0), rows.size(0), cols.size(0)])
    for tile_t in hl.tile(x.size(0)):
        out[tile_t, :, :] = x[tile_t, rows[:], cols[:]]
    return out


@helion.kernel(backend="triton")
def _lookup_bounded_slice(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = table.new_empty([ids.size(0), 1, table.size(2)])
    for tile_t, tile_d in hl.tile([ids.size(0), table.size(2)]):
        out[tile_t, :, tile_d] = table[ids[tile_t], :1, tile_d]
    return out


@helion.kernel(backend="triton")
def _lookup_scalar_position(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = table.new_empty([table.size(1), ids.size(0), table.size(2)])
    for k in hl.grid(table.size(1)):
        for tile_t, tile_d in hl.tile([ids.size(0), table.size(2)]):
            out[k, tile_t, tile_d] = table[ids[tile_t], k, tile_d]
    return out


@helion.kernel(backend="triton")
def _lookup_fixed_feature_block(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for tile_d in hl.tile(table.size(1), block_size=4):
        for tile_t in hl.tile(ids.size(0)):
            out[tile_t, tile_d] = table[ids[tile_t], tile_d]
    return out


@helion.kernel(backend="triton", static_shapes=False)
def _middle_column(x: torch.Tensor) -> torch.Tensor:
    out = x.new_empty([x.size(0)])
    for tile_m in hl.tile(x.size(0)):
        out[tile_m] = x[tile_m, x.size(1) // 2]
    return out


@helion.kernel(backend="triton", static_shapes=False)
def _lookup_dynamic(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for tile_t, tile_d in hl.tile([ids.size(0), table.size(1)]):
        out[tile_t, tile_d] = table[ids[tile_t], tile_d]
    return out


@helion.kernel(backend="triton", static_shapes=False)
def _lookup_whole_rows_dynamic(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for tile_t in hl.tile(ids.size(0)):
        out[tile_t, :] = table[ids[tile_t], :]
    return out


@helion.kernel(backend="triton")
def _lookup_tunable_window(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    width = hl.register_tunable("width", PowerOfTwoFragment(1, 64, 8))
    out = torch.zeros_like(table[: ids.size(0)])
    for tile_t in hl.tile(ids.size(0)):
        cols = hl.arange(width)
        out[tile_t.index[:, None], cols[None, :]] = table[
            ids[tile_t][:, None], cols[None, :]
        ]
    return out


@helion.kernel(backend="triton")
def _lookup_columns(x: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    out = x.new_empty([x.size(0), cols.size(0)])
    for tile_m, tile_n in hl.tile([x.size(0), cols.size(0)]):
        out[tile_m, tile_n] = x[tile_m, cols[tile_n]]
    return out


@helion.kernel(backend="triton")
def _lookup_one_position(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for tile_t, tile_d in hl.tile([ids.size(0), table.size(1)]):
        out[tile_t, tile_d] = table[ids[tile_t], tile_d, 3]
    return out


@helion.kernel(backend="triton")
def _lookup_every_other_column(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1) // 2])
    for tile_t, tile_d in hl.tile([ids.size(0), table.size(1) // 2]):
        out[tile_t, tile_d] = table[ids[tile_t], 2 * tile_d.index]
    return out


@helion.kernel(backend="triton")
def _lookup_stepped_rows(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1) // 2])
    for tile_t in hl.tile(ids.size(0)):
        out[tile_t, :] = table[ids[tile_t], ::2]
    return out


@helion.kernel(backend="triton")
def _lookup_shifted_columns(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1) - 1])
    for tile_t, tile_d in hl.tile([ids.size(0), table.size(1) - 1]):
        out[tile_t, tile_d] = table[ids[tile_t], tile_d.index + 1]
    return out


@helion.kernel(backend="triton")
def _lookup_trailing_new_axis(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for tile_t, tile_d in hl.tile([ids.size(0), table.size(1)]):
        out[tile_t, tile_d] = table[ids[tile_t], tile_d, None].squeeze(2)
    return out


@helion.kernel(backend="triton")
def _lookup_row_prefixes(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1) // 2])
    for tile_t in hl.tile(ids.size(0)):
        out[tile_t, :] = table[ids[tile_t], : table.size(1) // 2]
    return out


@helion.kernel(backend="triton")
def _lookup_window(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = table.new_empty([ids.size(0), 512])
    for tile_t in hl.tile(ids.size(0)):
        cols = hl.arange(512)
        out[tile_t.index[:, None], cols[None, :]] = table[
            ids[tile_t][:, None], cols[None, :]
        ]
    return out


@helion.kernel(backend="triton")
def _lookup_remapped(
    ids: torch.Tensor, remap: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for tile_t, tile_d in hl.tile([ids.size(0), table.size(1)]):
        out[tile_t, tile_d] = table[remap[ids[tile_t]], tile_d]
    return out


@helion.kernel(backend="triton")
def _lookup_scaled_rows(
    ids: torch.Tensor, scales: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for tile_t, tile_d in hl.tile([ids.size(0), table.size(1)]):
        rows = ids[tile_t]
        out[tile_t, tile_d] = table[rows, tile_d] * scales[rows[:, None]]
    return out


@helion.kernel(backend="triton")
def _lookup_rows_and_tunable_elements(
    ids: torch.Tensor, table: torch.Tensor, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    width = hl.register_tunable("width", PowerOfTwoFragment(1, 64, 8))
    out = table.new_empty([ids.size(0), table.size(1)])
    picked = x.new_zeros([ids.size(0), ids.size(1)])
    for tile_t in hl.tile(ids.size(0)):
        out[tile_t, :] = table[ids[tile_t, 0], :]
        picked[tile_t, :width] = x[ids[tile_t, :width]]
    return out, picked


@helion.kernel(backend="triton")
def _lookup_weighted_columns(
    ids: torch.Tensor, cols: torch.Tensor, w: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for tile_t, tile_d in hl.tile([ids.size(0), table.size(1)]):
        out[tile_t, tile_d] = table[ids[tile_t], tile_d] * w[cols[tile_d]][None, :]
    return out


@helion.kernel(backend="triton")
def _lookup_new_axis_weighted_columns(
    ids: torch.Tensor, cols: torch.Tensor, w: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for tile_t, tile_d in hl.tile([ids.size(0), table.size(1)]):
        rows = table[None, ids[tile_t], tile_d].squeeze(0)
        out[tile_t, tile_d] = rows * w[cols[tile_d]][None, :]
    return out


@helion.kernel(backend="triton")
def _lookup_by_index_weighted_columns(
    ids: torch.Tensor, cols: torch.Tensor, w: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for tile_t, tile_d in hl.tile([ids.size(0), table.size(1)]):
        rows = table[ids[tile_t][:, None], tile_d.index[None, :]]
        out[tile_t, tile_d] = rows * w[cols[tile_d]][None, :]
    return out


@helion.kernel(backend="triton")
def _lookup_weighted_columns_grid(
    ids: torch.Tensor, cols: torch.Tensor, w: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for i in hl.grid(ids.size(0)):
        for tile_d in hl.tile(table.size(1)):
            out[i, tile_d] = table[ids[i], tile_d] * w[cols[tile_d]]
    return out


@helion.kernel(backend="triton")
def _copy_by_tile_index(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_b, tile_s, tile_d in hl.tile(x.size()):
        out[tile_b, tile_s, tile_d] = x[
            tile_b.index[:, None], tile_s.index[None, :], tile_d
        ]
    return out


@helion.kernel(backend="triton")
def _lookup_weighted_by_tile_index(
    ids: torch.Tensor, w: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for tile_t, tile_d in hl.tile([ids.size(0), table.size(1)]):
        out[tile_t, tile_d] = table[ids[tile_t], tile_d] * w[tile_d.index[None, :]]
    return out


@helion.kernel(backend="triton")
def _copy_every_other_row(x: torch.Tensor) -> torch.Tensor:
    out = x.new_empty([x.size(0) // 2, x.size(1)])
    for tile_m in hl.tile(x.size(0) // 2):
        out[tile_m, :] = x[2 * tile_m.index, :]
    return out


@helion.kernel(backend="triton")
def _lookup_plus_every_other_row(
    ids: torch.Tensor, x: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for tile_t in hl.tile(ids.size(0)):
        out[tile_t, :] = x[2 * tile_t.index, :] + table[ids[tile_t], :]
    return out


@helion.kernel(backend="triton")
def _lookup_whole_rows_remapped(
    ids: torch.Tensor, remap: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for tile_t in hl.tile(ids.size(0)):
        out[tile_t, :] = table[remap[ids[tile_t]], :]
    return out


@helion.kernel(backend="triton")
def _lookup_whole_rows_scaled(
    ids: torch.Tensor, scales: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for tile_t in hl.tile(ids.size(0)):
        rows = ids[tile_t]
        out[tile_t, :] = table[rows, :] * scales[rows][:, None]
    return out


@helion.kernel(backend="triton")
def _scale_rows_in_nested_loops(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_t in hl.tile(x.size(0)):
        s = scale[tile_t]
        for tile_d in hl.tile(x.size(1)):
            out[tile_t, tile_d] = x[tile_t, tile_d] * s[:, None]
    return out


@helion.kernel(backend="triton")
def _lookup_transcendental(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for tile_t, tile_d in hl.tile([ids.size(0), table.size(1)]):
        out[tile_t, tile_d] = torch.sigmoid(
            torch.exp(torch.tanh(table[ids[tile_t], tile_d]))
        )
    return out


@helion.kernel(backend="triton")
def _copy_weighted_by_ids(
    x: torch.Tensor, ids: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.size()):
        out[tile_m, tile_n] = x[tile_m, tile_n] * w[ids[tile_n]][None, :]
    return out


@helion.kernel(backend="triton")
def _copy_scaled_by_position(
    x: torch.Tensor, ids: torch.Tensor, t: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.size()):
        out[tile_m, tile_n] = x[tile_m, tile_n] * t[ids[tile_m], 3][:, None]
    return out


@helion.kernel(backend="triton")
def _copy_row_band(x: torch.Tensor) -> torch.Tensor:
    out = x.new_empty([8, x.size(1)])
    for tile_d in hl.tile(x.size(1)):
        rows = hl.arange(8)
        out[:, tile_d] = x[rows, tile_d]
    return out


@helion.kernel(backend="triton")
def _lookup_rows_without_a_slice(
    ids: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for tile_t in hl.tile(ids.size(0)):
        out[tile_t, :] = table[ids[tile_t]]
    return out


@helion.kernel(backend="triton")
def _lookup_grid_position(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = table.new_empty([table.size(2), ids.size(0), table.size(1)])
    for k in hl.grid(table.size(2)):
        for tile_t, tile_d in hl.tile([ids.size(0), table.size(1)]):
            out[k, tile_t, tile_d] = table[ids[tile_t], tile_d, k]
    return out


@helion.kernel(backend="triton")
def _lookup_rows_and_columns(
    rows: torch.Tensor, cols: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    out = x.new_empty([rows.size(0), cols.size(0)])
    for tile_m, tile_n in hl.tile([rows.size(0), cols.size(0)]):
        out[tile_m, tile_n] = x[rows[tile_m], cols[tile_n]]
    return out


@helion.kernel(backend="triton")
def _lookup_rows_plus_columns(
    rows: torch.Tensor, cols: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    out = x.new_empty([rows.size(0), cols.size(0)])
    for tile_m, tile_n in hl.tile([rows.size(0), cols.size(0)]):
        out[tile_m, tile_n] = x[rows[tile_m], tile_n] + x[tile_m, cols[tile_n]]
    return out


@helion.kernel(backend="triton")
def _lookup_rows_and_paired_elements(
    ids: torch.Tensor, table: torch.Tensor, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = table.new_empty([ids.size(0), table.size(1)])
    picked = x.new_empty([ids.size(0)])
    for tile_t in hl.tile(ids.size(0)):
        out[tile_t, :] = table[ids[tile_t], :]
        picked[tile_t] = x[ids[tile_t].reshape(-1, 2)].reshape(-1)
    return out, picked


@helion.kernel(backend="triton")
def _copy_separated_indexers(
    plane: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    x: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    for tile_t in hl.tile(rows.size(0)):
        out[plane[0], rows[tile_t], 0, cols[:]] = x[plane[0], rows[tile_t], 0, cols[:]]
    return out


@helion.kernel(backend="triton")
def _copy_same_tile_product(
    rows: torch.Tensor, cols: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile_t in hl.tile(rows.size(0)):
        out[rows[tile_t], cols[tile_t]] = x[rows[tile_t], cols[tile_t]]
    return out


@helion.kernel(backend="triton")
def _lookup_halved_block(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    block = hl.register_block_size(2, 16)
    for tile_t in hl.tile(ids.size(0), block_size=block):
        pairs = ids[tile_t].reshape(-1, block // 2)
        out[tile_t, :] = table[pairs].reshape(-1, table.size(1))
    return out


@helion.kernel(backend="triton")
def _lookup_paired_ids(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for tile_t in hl.tile(ids.size(0)):
        pairs = ids[tile_t].reshape(-1, 2)
        out[tile_t, :] = table[pairs].reshape(-1, table.size(1))
    return out


@helion.kernel(backend="triton")
def _lookup_tunable_slice(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    width = hl.register_tunable("width", PowerOfTwoFragment(1, 64, 8))
    out = table.new_zeros([ids.size(0), ids.size(1), table.size(1)])
    for tile_t in hl.tile(ids.size(0)):
        out[tile_t, :width, :] = table[ids[tile_t, :width]]
    return out


@helion.kernel(backend="triton")
def _scatter_row_prefixes(
    ids: torch.Tensor, src: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile_t in hl.tile(ids.size(0)):
        out[ids[tile_t], :128] = src[tile_t, :128]
    return out


@helion.kernel(backend="triton")
def _scatter_row_col_pairs(
    rows: torch.Tensor, cols: torch.Tensor, vals: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile_t in hl.tile(rows.size(0)):
        out[rows[tile_t, :], cols[tile_t, :]] = vals[tile_t, :]
    return out


@helion.kernel(backend="triton")
def _scatter_new_axis(
    ids: torch.Tensor, src: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile_t, tile_d in hl.tile([ids.size(0), src.size(1)]):
        out[None, ids[tile_t], tile_d] = src[tile_t, tile_d][None, :, :]
    return out


@helion.kernel(backend="triton")
def _scatter_fixed_feature_block(
    ids: torch.Tensor, src: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile_d in hl.tile(src.size(1), block_size=4):
        for tile_t in hl.tile(ids.size(0)):
            out[ids[tile_t], tile_d] = src[tile_t, tile_d]
    return out


@helion.kernel(backend="triton")
def _scatter_scalar_position(
    ids: torch.Tensor, src: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for k in hl.grid(out.size(1)):
        for tile_t, tile_d in hl.tile([ids.size(0), src.size(1)]):
            out[ids[tile_t], k, tile_d] = src[tile_t, tile_d]
    return out


@helion.kernel(backend="triton")
def _lookup_k_rows(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    tokens, k = ids.size()
    out = table.new_empty([tokens, k, table.size(1)])
    for tile_t, tile_d in hl.tile([tokens, table.size(1)]):
        out[tile_t, :, tile_d] = table[ids[tile_t, :], tile_d]
    return out


@helion.kernel(backend="triton")
def _lookup_whole_rows(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for tile_t in hl.tile(ids.size(0)):
        out[tile_t, :] = table[ids[tile_t], :]
    return out


@helion.kernel(backend="triton")
def _lookup_fixed_token_block(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for tile_t in hl.tile(ids.size(0), block_size=4):
        for tile_d in hl.tile(table.size(1)):
            out[tile_t, tile_d] = table[ids[tile_t], tile_d]
    return out


@helion.kernel(backend="triton")
def _lookup_grid(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = table.new_empty([ids.size(0), table.size(1)])
    for i in hl.grid(ids.size(0)):
        for tile_d in hl.tile(table.size(1)):
            out[i, tile_d] = table[ids[i], tile_d]
    return out


@helion.kernel(backend="triton")
def _copy_registered_blocks(x: torch.Tensor) -> torch.Tensor:
    n = x.size(0)
    block = hl.register_block_size(4, 16)
    out = torch.zeros_like(x)
    for tile_id in hl.grid((n + block - 1) // block):
        idx = tile_id * block + hl.arange(block)
        mask = idx < n
        hl.store(out, [idx], hl.load(x, [idx], extra_mask=mask), extra_mask=mask)
    return out


@helion.kernel(backend="triton")
def _strided_columns(x: torch.Tensor) -> torch.Tensor:
    rows, cols = x.size()
    out = x.new_empty([rows, cols // 2])
    for tile_m, tile_n in hl.tile([rows, cols // 2]):
        out[tile_m, tile_n] = x[tile_m, 2 * tile_n.index]
    return out


@functools.cache
def _gather_case_tensors(
    tokens: int, features: int
) -> tuple[torch.Tensor, torch.Tensor]:
    ids = torch.zeros([tokens], device=DEVICE, dtype=torch.int32)
    table = torch.empty([2 * tokens, features], device=DEVICE, dtype=torch.bfloat16)
    return ids, table


@functools.cache
def _gather_case(name: str) -> BoundKernel:
    """One bound kernel per case, shared by the tests of TestPointwiseGatheredSlab.

    The arguments only carry shapes, dtypes and strides: 4096 tokens of an
    8192x1024 table, with views of that table standing in for further operands.
    """
    tokens, features = 4096, 1024
    ids, table = _gather_case_tensors(tokens, features)
    cases: dict[str, tuple[helion.Kernel, tuple[torch.Tensor, ...]]] = {
        "lookup": (_lookup, (ids, table)),
        "scaled": (_lookup_scaled, (ids, table)),
        "2-D ids": (_lookup_2d_ids, (ids.view(4, tokens // 4), table)),
        "flattened 2-D ids": (_lookup_flattened_ids, (ids.view(64, 64), table)),
        "new-axis subscript": (_lookup_new_axis, (ids, table)),
        "plus positions": (_lookup_plus_pos, (ids, table, table[:tokens])),
        "cast to fp32": (_lookup_to_fp32, (ids, table)),
        "feature-first tiles": (_lookup_feature_first, (ids, table)),
        "two tables": (_lookup_two_tables, (ids, table, table)),
        "padding mask": (_lookup_padded, (ids, table)),
        "computed ids": (_lookup_computed_ids, (ids, table)),
        "scatter": (_scatter_rows, (ids, table[:tokens], table)),
        "int16 ids": (_lookup, (ids.to(torch.int16), table)),
        "strided ids": (_lookup, (ids.repeat(2)[::2], table)),
        "column-sliced table": (_lookup, (ids, table[:, : features // 2])),
        "row-strided table": (_lookup, (ids, table[::2])),
    }
    kernel, args = cases[name]
    return kernel.bind(args)


def _pointwise_seed(
    bound: BoundKernel, hardware: HardwareInfo, num_sm: int
) -> tuple[list[int], int | None]:
    """The Triton pointwise seed's ``(block_sizes, num_warps)`` on ``hardware``."""
    heuristic = TritonPointwiseSeedHeuristic
    assert bound.host_function is not None
    with (
        bound.env,
        bound.host_function,
        patch("helion._hardware.get_hardware_info", return_value=hardware),
        patch("helion.runtime.get_num_sm", return_value=num_sm),
        patch.object(heuristic, "warp_slots_per_sm", return_value=64),
    ):
        seed = heuristic.get_seed_config(bound.env, bound.host_function.device_ir)
    return list(seed.block_sizes), seed.config.get("num_warps")


@onlyBackends(["triton"])
@skipIfRefEager("Compiler pointwise facts are not collected in ref eager mode")
class TestPointwiseGatheredSlab(TestCase):
    """A gathered op is charged the elements one tiled element reaches through the
    index tensor, not the gathered tensor's size.

    ``table[ids[tile], tile_d]`` reads one row per id however many rows the table
    has. Charging it ``rows / tokens`` elements per output element (2374 for 64
    tokens of a 151936-row table) collapsed the seed tile to ``[1, 8]`` or less.
    """

    # (slab_numel, max_op_slab_numel) and the B200 seed per kernel (a num_warps of
    # None is the default 4: only the scatter, which loads no rows through an
    # index tensor, is given 8 for its 4096-element tile). One case per
    # way a kernel can differ from the plain lookup without changing what a
    # gathered row costs: the dataflow around the gather (scaled, cast, masked,
    # computed ids), further operands (positions, a second table), the tile order
    # and rank, ids flattened from two tiles, a new-axis subscript before the
    # ids, a scatter instead of a gather, and the id and table layouts.
    CASES: tuple[tuple[str, tuple[int, int], tuple[list[int], int | None]], ...] = (
        ("lookup", (2, 1), ([4, 1024], None)),
        ("scaled", (2, 1), ([4, 1024], None)),
        ("2-D ids", (2, 1), ([1, 4, 1024], None)),
        ("flattened 2-D ids", (2, 1), ([1, 4, 1024], None)),
        ("new-axis subscript", (2, 1), ([4, 1024], None)),
        ("plus positions", (3, 1), ([2, 1024], None)),
        ("cast to fp32", (2, 1), ([2, 1024], None)),
        ("feature-first tiles", (2, 1), ([1024, 4], None)),
        ("two tables", (4, 1), ([2, 1024], None)),
        ("padding mask", (2, 1), ([4, 1024], None)),
        ("computed ids", (2, 1), ([4, 1024], None)),
        ("scatter", (2, 1), ([4, 1024], 8)),
        ("int16 ids", (2, 1), ([4, 1024], None)),
        ("strided ids", (2, 1), ([4, 1024], None)),
        ("column-sliced table", (2, 1), ([4, 512], None)),
        ("row-strided table", (2, 1), ([4, 1024], None)),
    )

    def test_gathered_op_counts_index_elements(self) -> None:
        for name, slabs, _seed in self.CASES:
            with self.subTest(case=name):
                (fact,) = _gather_case(name).config_spec.pointwise_facts
                self.assertEqual((fact.slab_numel, fact.max_op_slab_numel), slabs)

    def test_seed_is_not_collapsed(self) -> None:
        for name, _slabs, seed in self.CASES:
            with self.subTest(case=name):
                self.assertEqual(
                    _pointwise_seed(_gather_case(name), BLACKWELL_HARDWARE, 148), seed
                )

    def test_lookup_seed_by_shape_dtype_and_device(self) -> None:
        h100 = (HOPPER_HARDWARE, 132)
        b200 = (BLACKWELL_HARDWARE, 148)
        rtx5080 = (RTX5080_HARDWARE, 84)
        # Decode, a short and a long prompt, a large batch, then PyTorch's default
        # embedding dtype and a narrow one; each on the three promoted targets.
        for tokens, rows, features, dtype, expected in (
            (
                1,
                50257,
                768,
                torch.bfloat16,
                {
                    h100: ([1, 256], None),
                    b200: ([1, 256], None),
                    rtx5080: ([1, 256], None),
                },
            ),
            (
                64,
                50257,
                768,
                torch.bfloat16,
                {
                    h100: ([1, 256], None),
                    b200: ([1, 256], None),
                    rtx5080: ([1, 256], None),
                },
            ),
            (
                4096,
                50257,
                768,
                torch.bfloat16,
                {
                    h100: ([2, 1024], None),
                    b200: ([4, 1024], None),
                    rtx5080: ([2, 1024], None),
                },
            ),
            (
                8192,
                32000,
                512,
                torch.bfloat16,
                {
                    h100: ([4, 512], None),
                    b200: ([8, 512], None),
                    rtx5080: ([4, 512], None),
                },
            ),
            (
                4096,
                50257,
                768,
                torch.float32,
                {
                    h100: ([1, 1024], None),
                    b200: ([2, 1024], None),
                    rtx5080: ([1, 1024], None),
                },
            ),
            (
                4096,
                50257,
                768,
                torch.int8,
                {
                    h100: ([2, 1024], None),
                    b200: ([4, 1024], None),
                    rtx5080: ([4, 1024], None),
                },
            ),
        ):
            ids = torch.zeros([tokens], device=DEVICE, dtype=torch.int32)
            table = torch.empty([rows, features], device=DEVICE, dtype=dtype)
            bound = _lookup.bind((ids, table))
            for (hardware, num_sm), seed in expected.items():
                with self.subTest(
                    tokens=tokens,
                    rows=rows,
                    features=features,
                    dtype=dtype,
                    hardware=hardware.compute_capability,
                ):
                    self.assertEqual(_pointwise_seed(bound, hardware, num_sm), seed)

    def test_whole_rows_get_no_block_floor_on_the_row_axis(self) -> None:
        # The floor keeps a coalesced run on the stride-1 axis. When every op
        # that moves a slab reads its stride-1 dim through a slice of at least
        # the floor (``out[tile, :] = table[ids[tile], :]``), that run is
        # there already, and the floor on the row axis only cuts the grid: 16
        # ids over 768-wide rows got ``[8]``, two programs. Where the floor's
        # tile launches fewer programs than a quarter of the SMs it yields to
        # the grid cap; a larger grid keeps it. A slice shorter than the floor,
        # a stepped slice, rows read along a strided dim, a view of a tile's
        # values (which needs the tile to divide: tracing records it), tiled
        # columns or a flat copy keep it. An element gather beside the rows
        # moves one element a row and keeps nothing.
        def bf16(*shape: int) -> torch.Tensor:
            return torch.empty(shape, device=DEVICE, dtype=torch.bfloat16)

        def int8(*shape: int) -> torch.Tensor:
            return torch.empty(shape, device=DEVICE, dtype=torch.int8)

        @helion.kernel(backend="triton", static_shapes=True)
        def row_copy(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_t in hl.tile(x.size(0)):
                out[tile_t, :] = x[tile_t, :]
            return out

        @helion.kernel(backend="triton", static_shapes=True)
        def prefix_copy(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_t in hl.tile(x.size(0)):
                out[tile_t, :128] = x[tile_t, :128]
            return out

        @helion.kernel(backend="triton", static_shapes=True)
        def grid_copy(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for b in hl.grid(x.size(0)):
                for tile_t in hl.tile(x.size(1)):
                    out[b, tile_t, :] = x[b, tile_t, :]
            return out

        @helion.kernel(backend="triton", static_shapes=True)
        def nested_copy(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_b in hl.tile(x.size(0)):
                for tile_t in hl.tile(x.size(1)):
                    out[tile_b, tile_t, :] = x[tile_b, tile_t, :]
            return out

        @helion.kernel(backend="triton", static_shapes=True)
        def flat_copy(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile]
            return out

        def ids(n: int) -> torch.Tensor:
            return torch.zeros([n], device=DEVICE, dtype=torch.int32)

        # (case, kernel, args, H100 tile, B200 tile)
        cases = [
            ("lookup", _lookup_whole_rows, (ids(16), bf16(4096, 768)), [1], [1]),
            ("copy", row_copy, (bf16(16, 768),), [1], [1]),
            ("prefix", _lookup_row_prefixes, (ids(16), bf16(4096, 1024)), [1], [1]),
            # A row of the floor's 256 elements is that run; one of 255 is not.
            ("256-wide rows", _lookup_whole_rows, (ids(64), bf16(4096, 256)), [1], [1]),
            (
                "255-wide rows",
                _lookup_whole_rows,
                (ids(64), bf16(4096, 255)),
                [32],
                [32],
            ),
            # ``scales[rows]`` fetches one element a row.
            (
                "element gather beside the rows",
                _lookup_whole_rows_scaled,
                (ids(16), bf16(4096), bf16(4096, 768)),
                [1],
                [1],
            ),
            # The floor yields to the grid cap, not to one row: 2048 rows over
            # B200's 148 SMs in 4 waves leave 2 a program, where the floor's
            # [64] launched 32 programs; H100's 8 waves leave 1.
            ("grid cap of two rows", row_copy, (int8(2048, 256),), [1], [2]),
            (
                "256 ids, 32 programs",
                _lookup_whole_rows,
                (ids(256), bf16(4096, 768)),
                [1],
                [1],
            ),
            (
                "1024 ids, 128 programs",
                _lookup_whole_rows,
                (ids(1024), bf16(4096, 768)),
                [8],
                [8],
            ),
            # 33 programs at [8], one of them masked: H100's 132 // 4 keeps the
            # floor, B200's 148 // 4 does not.
            ("257 ids", _lookup_whole_rows, (ids(257), bf16(4096, 768)), [8], [1]),
            # The row tile of a loop inside the program: shrinking it adds
            # iterations, not programs.
            ("hl.grid copy", grid_copy, (bf16(4, 1024, 256),), [32], [32]),
            ("nested copy", nested_copy, (bf16(16, 64, 768),), [1, 8], [1, 8]),
            ("large grid", _lookup_whole_rows, (ids(65536), bf16(4096, 768)), [8], [8]),
            (
                "short prefix",
                _lookup_row_prefixes,
                (ids(64), bf16(4096, 256)),
                [32],
                [32],
            ),
            ("short slice of a wide row", prefix_copy, (bf16(64, 256),), [32], [32]),
            ("stepped", _lookup_stepped_rows, (ids(16), bf16(4096, 1024)), [8], [8]),
            # Dim 1 of a transposed tensor has stride 16: its slice reads no
            # run, and the tile's dim is the stride-1 one.
            ("strided rows", row_copy, (bf16(768, 16).T,), [8], [8]),
            ("paired ids", _lookup_paired_ids, (ids(512), bf16(1024, 256)), [16], [16]),
            ("tiled columns", _lookup, (ids(16), bf16(4096, 768)), [1, 256], [1, 256]),
            ("flat copy", flat_copy, (bf16(16 * 768),), [256], [256]),
        ]
        for name, kernel, args, h100, b200 in cases:
            bound = kernel.bind(args)
            for hardware, num_sm, block_sizes in (
                (HOPPER_HARDWARE, 132, h100),
                (BLACKWELL_HARDWARE, 148, b200),
            ):
                with self.subTest(case=name, hardware=hardware.compute_capability):
                    self.assertEqual(
                        _pointwise_seed(bound, hardware, num_sm)[0], block_sizes
                    )

    def test_whole_rows_keep_the_block_floor_where_the_launch_grid_is_not_counted(
        self,
    ) -> None:
        # The floor yields only to a small grid, and the seed of the call that
        # binds the kernel serves the later calls. An axis of the launch grid
        # with a symbolic extent (``static_shapes=False``, an int argument) is
        # as small as that at the first call alone: 16 rows seeded ``[1]`` for
        # a later call with 65536. A root ``hl.grid`` with a step has ``end -
        # begin`` for its extent, which is no program count, and a block size
        # that the kernel fixes at a symbolic value is none. Each keeps the
        # floor.
        def bf16(*shape: int) -> torch.Tensor:
            return torch.empty(shape, device=DEVICE, dtype=torch.bfloat16)

        # A kernel of this test alone: a binding with dynamic shapes keeps
        # the size hints of its first call.
        @helion.kernel(backend="triton", static_shapes=False)
        def dynamic_rows(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
            out = table.new_empty([ids.size(0), table.size(1)])
            for tile_t in hl.tile(ids.size(0)):
                out[tile_t, :] = table[ids[tile_t], :]
            return out

        @helion.kernel(backend="triton", static_shapes=True)
        def first_rows(x: torch.Tensor, n: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_t in hl.tile(n):
                out[tile_t, :] = x[tile_t, :]
            return out

        # The batch axis has a fixed block of one batch: it is no block size
        # of the config, and an axis of the launch grid all the same.
        @helion.kernel(backend="triton", static_shapes=True)
        def first_batches(x: torch.Tensor, n: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_b, tile_t in hl.tile([n, x.size(1)], block_size=[1, None]):
                out[tile_b, tile_t, :] = x[tile_b, tile_t, :]
            return out

        @helion.kernel(backend="triton", static_shapes=True)
        def batches(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_b, tile_t in hl.tile([x.size(0), x.size(1)], block_size=[1, None]):
                out[tile_b, tile_t, :] = x[tile_b, tile_t, :]
            return out

        # The first root launches 64 programs, which ``hl.grid(63, -1, -1)``
        # has counted as one; the floor gives the second root four.
        @helion.kernel(backend="triton", static_shapes=True)
        def rows_beside_a_grid_counted_down(
            x: torch.Tensor, y: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out_x = torch.empty_like(x)
            out_y = torch.empty_like(y)
            for i in hl.grid(x.size(0) - 1, -1, -1):
                out_x[i, :] = x[i, :]
            for tile_t in hl.tile(y.size(0)):
                out_y[tile_t, :] = y[tile_t, :]
            return out_x, out_y

        @helion.kernel(backend="triton", static_shapes=True)
        def rows_beside_a_grid(
            x: torch.Tensor, y: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out_x = torch.empty_like(x)
            out_y = torch.empty_like(y)
            for i in hl.grid(x.size(0)):
                out_x[i, :] = x[i, :]
            for tile_t in hl.tile(y.size(0)):
                out_y[tile_t, :] = y[tile_t, :]
            return out_x, out_y

        # A derived width can be resolved for the candidate but is
        # not fixed across configurations.
        @helion.kernel(backend="triton", static_shapes=True)
        def rows_in_half_a_registered_block(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            rows = hl.register_block_size(2, 16)
            for tile_t in hl.tile(x.size(0), block_size=rows // 2):
                out[tile_t, :] = x[tile_t, :]
            return out

        @helion.kernel(backend="triton", static_shapes=True)
        def rows_beside_blocks_of_an_int_argument(
            x: torch.Tensor, y: torch.Tensor, block: int
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out_x = torch.empty_like(x)
            out_y = torch.empty_like(y)
            for tile_b in hl.tile(x.size(0), block_size=block):
                out_x[tile_b, :] = x[tile_b, :]
            for tile_t in hl.tile(y.size(0)):
                out_y[tile_t, :] = y[tile_t, :]
            return out_x, out_y

        ids = torch.zeros([16], device=DEVICE, dtype=torch.int32)
        # (case, kernel, args, tile on H100 and on B200)
        cases = [
            ("dynamic shapes", dynamic_rows, (ids, bf16(4096, 768)), [8]),
            ("static shapes", _lookup_whole_rows, (ids, bf16(4096, 768)), [1]),
            ("rows of an int argument", first_rows, (bf16(16, 768), 16), [8]),
            ("batches of an int argument", first_batches, (bf16(2, 8, 768), 2), [4]),
            ("batches of a static extent", batches, (bf16(2, 8, 768),), [1]),
            (
                "a root grid counted down",
                rows_beside_a_grid_counted_down,
                (bf16(64, 256), bf16(16, 768)),
                [8],
            ),
            (
                "a root grid of 64",
                rows_beside_a_grid,
                (bf16(64, 256), bf16(16, 768)),
                [8],
            ),
            (
                "a root grid of 4",
                rows_beside_a_grid,
                (bf16(4, 256), bf16(16, 768)),
                [1],
            ),
            (
                "half a registered block",
                rows_in_half_a_registered_block,
                (bf16(16, 768),),
                [16],
            ),
            (
                "blocks of an int argument",
                rows_beside_blocks_of_an_int_argument,
                (bf16(16, 768), bf16(16, 768), 4),
                [4],
            ),
        ]
        for name, kernel, args, block_sizes in cases:
            bound = kernel.bind(args)
            for hardware, num_sm in ((HOPPER_HARDWARE, 132), (BLACKWELL_HARDWARE, 148)):
                with self.subTest(case=name, hardware=hardware.compute_capability):
                    self.assertEqual(
                        _pointwise_seed(bound, hardware, num_sm)[0], block_sizes
                    )

    def test_whole_rows_keep_a_block_that_the_kernel_may_rely_on(self) -> None:
        # A kernel can be the statement on whole tensors only while one block
        # holds its tile, and nothing checks that it is one at a smaller block
        # (KNOWN_GAPS.md: one-tiles-index-tensor-at-two-dims-indexes-by-block,
        # store-value-of-a-tiles-block-over-a-whole-dim, among others). The
        # floor's block holds a small tile, so the floor does not yield where
        # that splits such a tile, whatever the kernel does with it. A tile
        # that the floor's block splits already is split further, with two
        # exceptions. The kernel's code relies on the block: a scalar of the
        # tile places each program's block (``out[tile.id, :] = y[tile]`` is
        # right where the block is the row), a subscript pairs the block's
        # lanes with other lanes (the block at two entries, an index tensor
        # beside another), which reaches more of the statement at a larger
        # block, or a store's value or a mask has the block at a dim where
        # the subscript's region has a whole dim, or the other way round. Or
        # tracing holds the block size to something: a number or a
        # test taken at the block size's hint (KNOWN_GAPS.md:
        # python-number-taken-at-a-hint,
        # symbolic-bool-number-taken-at-a-hint), which the floor's block can
        # agree with, or the even block of a view of the tile's values in
        # pairs.
        def fp32(*shape: int) -> torch.Tensor:
            return torch.empty(shape, device=DEVICE, dtype=torch.float32)

        @helion.kernel(backend="triton", static_shapes=True)
        def row_copy(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_t in hl.tile(x.size(0)):
                out[tile_t, :] = x[tile_t, :]
            return out

        @helion.kernel(backend="triton", static_shapes=True)
        def rows_by_one_tile_twice(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            for tile_t in hl.tile(x.size(0)):
                out[tile_t, tile_t, :] = x[tile_t, tile_t, :]
            return out

        @helion.kernel(backend="triton", static_shapes=True)
        def a_tiles_block_over_a_row(
            y: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            for tile_t in hl.tile(y.size(0)):
                out[1, :] = y[tile_t]
            return out

        # The store is addressed by ``tile_r``; the block of ``tile_c`` is
        # stored over the whole row all the same.
        @helion.kernel(backend="triton", static_shapes=True)
        def a_tiles_block_over_another_tiles_rows(
            y: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            for tile_r, tile_c in hl.tile([y.size(0), y.size(1)]):
                out[tile_r, :] = y[tile_r, tile_c]
            return out

        # The second root's eight rows are one block: neither root's tile
        # changes.
        @helion.kernel(backend="triton", static_shapes=True)
        def rows_in_two_roots(
            x: torch.Tensor, y: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out_x = torch.empty_like(x)
            out_y = torch.empty_like(y)
            for tile_t in hl.tile(x.size(0)):
                out_x[tile_t, :] = x[tile_t, :]
            for tile_u in hl.tile(y.size(0)):
                out_y[tile_u, :] = y[tile_u, :]
            return out_x, out_y

        # Whole rows through a block: right in blocks of the eight rows of
        # ``x``, which main's default has.
        @helion.kernel(backend="triton", static_shapes=True)
        def whole_rows_through_a_block(
            x: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            for tile_t in hl.tile(out.size(0)):
                out[tile_t, :] = x[:, :]
            return out

        # A value dim of one element broadcasts over the block.
        @helion.kernel(backend="triton", static_shapes=True)
        def one_row_to_every_row(bias: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            for tile_t in hl.tile(out.size(0)):
                out[tile_t, :] = bias[None, :]
            return out

        # A mask is compared with the region as the stored value is: whole
        # rows of ``mask`` beside blocks of four rows, and a block of ``m``
        # over a whole row.
        @helion.kernel(backend="triton", static_shapes=True)
        def rows_under_a_whole_mask(
            x: torch.Tensor, mask: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            block = hl.register_block_size(1, 4)
            for tile_t in hl.tile(x.size(0), block_size=block):
                hl.store(
                    out, [tile_t, slice(None)], x[tile_t, :], extra_mask=mask[:, :]
                )
            return out

        @helion.kernel(backend="triton", static_shapes=True)
        def rows_loaded_under_a_whole_mask(
            x: torch.Tensor, mask: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty_like(x)
            block = hl.register_block_size(1, 4)
            for tile_t in hl.tile(x.size(0), block_size=block):
                out[tile_t, :] = hl.load(
                    x, [tile_t, slice(None)], extra_mask=mask[:, :]
                )
            return out

        @helion.kernel(backend="triton", static_shapes=True)
        def a_number_under_a_tiles_mask_over_a_row(
            m: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            for tile_t in hl.tile(m.size(0)):
                hl.store(out, [1, slice(None)], 1.0, extra_mask=m[tile_t] > 0)
            return out

        # One mask element a row broadcasts over the row.
        @helion.kernel(backend="triton", static_shapes=True)
        def rows_under_a_mask_of_rows(
            x: torch.Tensor, keep: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            for tile_t in hl.tile(x.size(0)):
                hl.store(
                    out,
                    [tile_t, slice(None)],
                    x[tile_t, :],
                    extra_mask=keep[tile_t][:, None],
                )
            return out

        # A new axis of the store's subscript is a dim of one element of its
        # region, as it is of the value.
        @helion.kernel(backend="triton", static_shapes=True)
        def rows_behind_new_axes(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_t in hl.tile(x.size(0)):
                out[None, tile_t, None, :] = x[None, tile_t, None, :]
            return out

        # Each program stores its block to the row of its ``tile.id``: two
        # programs of 256 for the two rows.
        @helion.kernel(backend="triton", static_shapes=True)
        def a_block_to_the_row_of_its_id(
            y: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            for tile_t in hl.tile(y.size(0)):
                out[tile_t.id, :] = y[tile_t]
            return out

        # Blocks of four rows are the planes of ``y``.
        @helion.kernel(backend="triton", static_shapes=True)
        def rows_to_the_plane_of_their_begin(
            x: torch.Tensor, y: torch.Tensor
        ) -> torch.Tensor:
            block = hl.register_block_size(1, 4)
            for tile_t in hl.tile(x.size(0), block_size=block):
                y[tile_t.begin // 4, :, :] = x[tile_t, :]
            return y

        @helion.kernel(backend="triton", static_shapes=True)
        def rows_from_the_plane_of_their_begin(
            x: torch.Tensor, y: torch.Tensor
        ) -> torch.Tensor:
            block = hl.register_block_size(1, 4)
            for tile_t in hl.tile(x.size(0), block_size=block):
                x[tile_t, :] = y[tile_t.begin // 4, :, :]
            return x

        @helion.kernel(backend="triton", static_shapes=True)
        def rows_by_an_index_beside_a_range(
            r: torch.Tensor, x: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            for tile_t in hl.tile(r.size(0)):
                a = hl.arange(r.size(0))
                out[r[tile_t], a, :] = x[r[tile_t], a, :]
            return out

        @helion.kernel(backend="triton", static_shapes=True)
        def rows_by_one_index(
            r: torch.Tensor, x: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            for tile_t in hl.tile(r.size(0)):
                out[r[tile_t], 0, :] = x[r[tile_t], 0, :]
            return out

        @helion.kernel(backend="triton", static_shapes=True)
        def ones_by_a_tile_and_its_computed_index(out: torch.Tensor) -> torch.Tensor:
            for tile_t in hl.tile(out.size(0)):
                i = tile_t.index
                out[tile_t, i + i, :] = 1.0
            return out

        @helion.kernel(backend="triton", static_shapes=True)
        def rows_plus_their_tiles_begin(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_t in hl.tile(x.size(0)):
                out[tile_t, :] = x[tile_t, :] + tile_t.begin
            return out

        @helion.kernel(backend="triton", static_shapes=True)
        def rows_plus_their_tiles_id(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_t in hl.tile(x.size(0)):
                out[tile_t, :] = x[tile_t, :] + tile_t.id
            return out

        @helion.kernel(backend="triton", static_shapes=True)
        def rows_plus_their_tiles_end(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_t in hl.tile(x.size(0)):
                out[tile_t, :] = x[tile_t, :] + tile_t.end
            return out

        @helion.kernel(backend="triton", static_shapes=True)
        def rows_plus_the_tile_count(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_t in hl.tile(x.size(0)):
                out[tile_t, :] = x[tile_t, :] + tile_t.count
            return out

        @helion.kernel(backend="triton", static_shapes=True)
        def rows_plus_a_block_size_number(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_t in hl.tile(x.size(0)):
                out[tile_t, :] = x[tile_t, :] + int(tile_t.block_size)
            return out

        # Zero in every program only at a block size of 64, the hint.
        @helion.kernel(backend="triton", static_shapes=True)
        def rows_plus_offsets_that_cancel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_t in hl.tile(x.size(0)):
                offset = tile_t.id * int(tile_t.block_size) - tile_t.begin
                out[tile_t, :] = x[tile_t, :] + offset
            return out

        @helion.kernel(backend="triton", static_shapes=True)
        def rows_plus_a_block_size_test(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_t in hl.tile(x.size(0)):
                out[tile_t, :] = x[tile_t, :] + ((tile_t.block_size > 64) + 1)
            return out

        # The test holds at every block size but one row, and torch's own
        # guards take a size to be at least 2.
        @helion.kernel(backend="triton", static_shapes=True)
        def rows_plus_a_test_of_one_row(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_t in hl.tile(x.size(0)):
                out[tile_t, :] = x[tile_t, :] + ((tile_t.block_size > 1) + 1)
            return out

        # An int argument is no size: nothing bounds it from below, and with
        # -2 the test holds at the floor's 4 rows and not at one.
        @helion.kernel(backend="triton", static_shapes=True)
        def rows_plus_a_test_beside_an_int_argument(
            x: torch.Tensor, n: int
        ) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_t in hl.tile(x.size(0)):
                out[tile_t, :] = x[tile_t, :] + ((tile_t.block_size + n > 1) + 1)
            return out

        # True at the floor's ``[1, 4]`` and not at ``[1, 1]``; ``tile_b``'s
        # block is 1 at both.
        @helion.kernel(backend="triton", static_shapes=True)
        def rows_plus_a_test_of_two_block_sizes(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_b, tile_t in hl.tile([x.size(0), x.size(1)]):
                big = tile_b.block_size + tile_t.block_size > 2
                out[tile_b, tile_t, :] = x[tile_b, tile_t, :] + (big + 1)
            return out

        # The number is of ``tile_b``'s block size, which is 1 with the
        # floor and without it.
        @helion.kernel(backend="triton", static_shapes=True)
        def rows_plus_another_tiles_block_size(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_b, tile_t in hl.tile([x.size(0), x.size(1)]):
                out[tile_b, tile_t, :] = x[tile_b, tile_t, :] + int(tile_b.block_size)
            return out

        @helion.kernel(backend="triton", static_shapes=True)
        def rows_plus_the_block_size(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_t in hl.tile(x.size(0)):
                out[tile_t, :] = x[tile_t, :] + tile_t.block_size
            return out

        def mask(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, device=DEVICE, dtype=torch.bool)

        cube = fp32(2, 2, 768)
        six = torch.zeros([6], device=DEVICE, dtype=torch.int32)
        # (case, kernel, args, tile on H100 and on B200)
        cases = [
            ("four rows in a block of 4", row_copy, (fp32(4, 768),), [4]),
            ("five rows in blocks of 4", row_copy, (fp32(5, 768),), [1]),
            ("one tile at two dims", rows_by_one_tile_twice, (cube, cube), [2]),
            (
                "a tile's block over a row",
                a_tiles_block_over_a_row,
                (fp32(256), fp32(3, 256)),
                [256],
            ),
            (
                "a tile's block over another tile's rows",
                a_tiles_block_over_another_tiles_rows,
                (fp32(2, 256), fp32(2, 256)),
                [1, 256],
            ),
            (
                "two roots, one in one block",
                rows_in_two_roots,
                (fp32(16, 768), fp32(8, 1024)),
                [1, 8],
            ),
            # A block and a whole dim at one dim of a store. Triton refuses
            # 512 elements in main's blocks of 256 and takes blocks of one;
            # 32 rows in main's blocks of 8 are the eight rows of ``x`` four
            # times.
            (
                "a tile's block over a row, split",
                a_tiles_block_over_a_row,
                (fp32(512), fp32(3, 512)),
                [256],
            ),
            (
                "whole rows through a block, split",
                whole_rows_through_a_block,
                (fp32(8, 768), fp32(32, 768)),
                [8],
            ),
            (
                "one row to every row",
                one_row_to_every_row,
                (fp32(768), fp32(16, 768)),
                [1],
            ),
            ("rows behind new axes", rows_behind_new_axes, (fp32(16, 768),), [1]),
            (
                "rows stored under a whole mask",
                rows_under_a_whole_mask,
                (fp32(8, 256), mask(4, 256), fp32(8, 256)),
                [4],
            ),
            (
                "rows loaded under a whole mask",
                rows_loaded_under_a_whole_mask,
                (fp32(8, 256), mask(4, 256)),
                [4],
            ),
            (
                "a number under a tile's mask over a row",
                a_number_under_a_tiles_mask_over_a_row,
                (fp32(512), fp32(3, 512)),
                [256],
            ),
            (
                "rows under a mask of rows",
                rows_under_a_mask_of_rows,
                (fp32(16, 768), mask(16), fp32(16, 768)),
                [1],
            ),
            # Six columns in main's blocks of 2: the pairs within a block.
            (
                "one tile at two dims, split",
                rows_by_one_tile_twice,
                (fp32(6, 6, 256), fp32(6, 6, 256)),
                [2],
            ),
            (
                "an index beside a range, split",
                rows_by_an_index_beside_a_range,
                (six, fp32(6, 6, 256), fp32(6, 6, 256)),
                [2],
            ),
            (
                "one index, split",
                rows_by_one_index,
                (six.repeat(8), fp32(48, 2, 256), fp32(48, 2, 256)),
                [1],
            ),
            (
                "a tile and its computed index, split",
                ones_by_a_tile_and_its_computed_index,
                (fp32(6, 12, 256),),
                [2],
            ),
            (
                "a block to the row of its id",
                a_block_to_the_row_of_its_id,
                (fp32(512), fp32(2, 256)),
                [256],
            ),
            (
                "rows to the plane of their begin",
                rows_to_the_plane_of_their_begin,
                (fp32(8, 256), fp32(2, 4, 256)),
                [4],
            ),
            (
                "rows from the plane of their begin",
                rows_from_the_plane_of_their_begin,
                (fp32(8, 256), fp32(2, 4, 256)),
                [4],
            ),
            ("a tile's begin", rows_plus_their_tiles_begin, (fp32(16, 768),), [4]),
            ("a tile's id", rows_plus_their_tiles_id, (fp32(16, 768),), [4]),
            ("a tile's end", rows_plus_their_tiles_end, (fp32(16, 768),), [4]),
            ("a tile's count", rows_plus_the_tile_count, (fp32(16, 768),), [4]),
            (
                "a block size as a number",
                rows_plus_a_block_size_number,
                (fp32(16, 768),),
                [4],
            ),
            (
                "offsets by a block size that cancel",
                rows_plus_offsets_that_cancel,
                (fp32(16, 768),),
                [4],
            ),
            (
                "a block size in a test",
                rows_plus_a_block_size_test,
                (fp32(16, 768),),
                [4],
            ),
            (
                "a block size in a test of one row",
                rows_plus_a_test_of_one_row,
                (fp32(16, 768),),
                [4],
            ),
            (
                "two block sizes in a test",
                rows_plus_a_test_of_two_block_sizes,
                (fp32(2, 16, 768),),
                [1, 4],
            ),
            (
                "a block size and an int argument in a test",
                rows_plus_a_test_beside_an_int_argument,
                (fp32(16, 768), -2),
                [4],
            ),
            ("a block size as a size", rows_plus_the_block_size, (fp32(16, 768),), [1]),
            (
                "another tile's block size as a number",
                rows_plus_another_tiles_block_size,
                (fp32(2, 16, 768),),
                [1, 1],
            ),
        ]
        for name, kernel, args, block_sizes in cases:
            bound = kernel.bind(args)
            for hardware, num_sm in ((HOPPER_HARDWARE, 132), (BLACKWELL_HARDWARE, 148)):
                with self.subTest(case=name, hardware=hardware.compute_capability):
                    self.assertEqual(
                        _pointwise_seed(bound, hardware, num_sm)[0], block_sizes
                    )

    def test_rows_behind_a_loaded_index_get_no_lane_warps_on_b200(self) -> None:
        # The address of ``table[ids[tile], ...]`` waits on the ids load, and
        # every warp of the program waits with it: on sm100 such a kernel gets
        # no warps beyond the default 4 from its tile's lanes. A grid too small
        # to fill the device still gets its residency warps, up to what its
        # lanes can use (512 ids leave most cases below at 8 or 16); "saturated
        # grid" and "few tokens" show both sides.
        def bf16(*shape: int) -> torch.Tensor:
            return torch.empty(shape, device=DEVICE, dtype=torch.bfloat16)

        ids = torch.zeros([512], device=DEVICE, dtype=torch.int32)
        many_ids = torch.zeros([4096], device=DEVICE, dtype=torch.int32)
        x = bf16(4096, 4096)
        cases = [
            # Rows of what the loaded index picks, however the row is written:
            # a tile, ``:`` (written or not, also before a new axis), a bounded
            # or stepped slice, ``hl.arange``, a shifted or scaled tile index,
            # one position of it (an int, a grid index).
            ("tile", _lookup, (ids, bf16(4096, 1536)), True, ([1, 1024], None)),
            (
                "whole rows",
                _lookup_whole_rows,
                (ids, bf16(4096, 512)),
                True,
                ([8], 16),
            ),
            (
                "rows without a slice",
                _lookup_rows_without_a_slice,
                (ids, bf16(4096, 512)),
                True,
                ([8], 16),
            ),
            (
                "trailing new axis",
                _lookup_trailing_new_axis,
                (ids, bf16(4096, 1536)),
                True,
                ([1, 1024], None),
            ),
            (
                "bounded slice",
                _lookup_row_prefixes,
                (ids, bf16(4096, 1024)),
                True,
                ([8], 16),
            ),
            (
                "stepped slice",
                _lookup_stepped_rows,
                (ids, bf16(4096, 1024)),
                True,
                ([8], 16),
            ),
            (
                "arange window",
                _lookup_window,
                (ids, bf16(4096, 512)),
                True,
                ([16], 16),
            ),
            (
                "shifted tile index",
                _lookup_shifted_columns,
                (ids, bf16(4096, 1537)),
                True,
                ([1, 1024], None),
            ),
            (
                "scaled tile index",
                _lookup_every_other_column,
                (ids, bf16(4096, 3072)),
                True,
                ([1, 1024], None),
            ),
            (
                "int on the last dim",
                _lookup_one_position,
                (ids, bf16(4096, 1536, 4)),
                True,
                ([1, 1024], None),
            ),
            (
                "grid index on the last dim",
                _lookup_grid_position,
                (ids, bf16(4096, 1536, 4)),
                True,
                ([1, 1024], 16),
            ),
            # Both sides of the cap. On a grid that fills the device the lanes of
            # a [1, 4096] tile ask for 8 warps, which a row lookup does not get
            # (the column gather below keeps them); 16 tokens of whole rows are
            # 16 programs, and the residency warps hide the ids load, up to the
            # 8 that a 768-element row has lanes for.
            ("saturated grid", _lookup, (many_ids, x), True, ([1, 4096], None)),
            (
                "few tokens",
                _lookup_whole_rows,
                (ids[:16], bf16(4096, 768)),
                True,
                ([1], 8),
            ),
            # The cap is on the warps a tile's lanes add: three transcendentals
            # still get their 8.
            (
                "transcendental rows",
                _lookup_transcendental,
                (many_ids, bf16(8192, 1024)),
                True,
                ([4, 1024], 8),
            ),
            # The layout decides, not the subscript's position: a row-strided or
            # column-strided table still gives up rows, while the rows of a
            # transposed one (or of a single column) are scattered elements.
            (
                "row-strided table",
                _lookup,
                (ids, bf16(8192, 1536)[::2]),
                True,
                ([1, 1024], None),
            ),
            (
                "column-strided table",
                _lookup,
                (ids, bf16(4096, 3072)[:, ::2]),
                True,
                ([1, 1024], None),
            ),
            (
                "transposed table",
                _lookup,
                (ids, bf16(1536, 4096).T),
                False,
                ([1, 1024], None),
            ),
            ("one-column table", _lookup, (ids, bf16(4096, 1)), False, ([64, 1], 1)),
            # One element per id is no row either, whatever the layout: one
            # column of a wider table, a position of each picked row, a strided
            # 1-D view. The last two keep the 8 warps of the plain stream they
            # scale, like the same kernel over a contiguous 1-D tensor.
            (
                "one column of a wider table",
                _lookup,
                (ids, bf16(4096, 512)[:, :1]),
                False,
                ([64, 1], 1),
            ),
            (
                "one position per picked row",
                _copy_scaled_by_position,
                (x, many_ids, bf16(8192, 8)),
                False,
                ([1, 4096], 8),
            ),
            (
                "one weight per column, strided weights",
                _copy_weighted_by_ids,
                (x, many_ids, bf16(8192, 8)[:, 0]),
                False,
                ([1, 4096], 8),
            ),
            (
                "one weight per column, contiguous weights",
                _copy_weighted_by_ids,
                (x, many_ids, bf16(8192)),
                False,
                ([1, 4096], 8),
            ),
            # A loaded index on the contiguous dim fetches element by element
            # and keeps its warps: alone, beside a row index in the same
            # subscript, or in a second load (whose byte budget stops at 2048
            # elements, which ask for 4 warps anyway).
            ("columns", _lookup_columns, (x, many_ids), False, ([1, 4096], 8)),
            (
                "rows and columns",
                _lookup_rows_and_columns,
                (many_ids, many_ids, x),
                False,
                ([1, 4096], 8),
            ),
            (
                "rows plus columns",
                _lookup_rows_plus_columns,
                (many_ids, many_ids, x),
                False,
                ([1, 2048], None),
            ),
            # Rows stay rows beside an element gather that fetches once per row
            # (along the tile the rows are picked along): an id remapped per
            # row, one scale per row, under a 2-D tile or one tile over the
            # tokens. Rows of a tunable width are rows too.
            (
                "remapped ids",
                _lookup_remapped,
                (ids, torch.zeros_like(many_ids), bf16(4096, 1536)),
                True,
                ([1, 1024], None),
            ),
            (
                "one scale per row",
                _lookup_scaled_rows,
                (ids, bf16(4096), bf16(4096, 1536)),
                True,
                ([1, 1024], None),
            ),
            (
                "whole rows, remapped ids",
                _lookup_whole_rows_remapped,
                (ids, torch.zeros_like(many_ids), bf16(4096, 512)),
                True,
                ([8], 16),
            ),
            (
                "whole rows, one scale per row",
                _lookup_whole_rows_scaled,
                (ids, bf16(4096), bf16(4096, 512)),
                True,
                ([8], 16),
            ),
            (
                "rows of a tunable width",
                _lookup_tunable_window,
                (torch.zeros([64], device=DEVICE, dtype=torch.int32), bf16(8192, 64)),
                True,
                ([2], 1),
            ),
            # An element gather that fetches along any other axis may fetch as
            # much as the rows move, and keeps the warps: one weight per column,
            # however the rows or the token loop are written; a tunable count;
            # ids paired over a 1-D tensor (which gather_numel cannot count).
            (
                "one weight per column",
                _lookup_weighted_columns,
                (
                    ids,
                    torch.zeros([1536], device=DEVICE, dtype=torch.int32),
                    bf16(4096),
                    bf16(4096, 1536),
                ),
                False,
                ([1, 1024], None),
            ),
            (
                "one weight per column, rows after a new axis",
                _lookup_new_axis_weighted_columns,
                (
                    ids,
                    torch.zeros([1536], device=DEVICE, dtype=torch.int32),
                    bf16(4096),
                    bf16(4096, 1536),
                ),
                False,
                ([1, 1024], None),
            ),
            (
                "one weight per column, rows by tile index",
                _lookup_by_index_weighted_columns,
                (
                    ids,
                    torch.zeros([1536], device=DEVICE, dtype=torch.int32),
                    bf16(4096),
                    bf16(4096, 1536),
                ),
                False,
                ([1, 1024], None),
            ),
            (
                "one weight per column under hl.grid",
                _lookup_weighted_columns_grid,
                (
                    ids,
                    torch.zeros([1536], device=DEVICE, dtype=torch.int32),
                    bf16(4096),
                    bf16(4096, 1536),
                ),
                False,
                ([256], None),
            ),
            (
                "rows and elements of a tunable count",
                _lookup_rows_and_tunable_elements,
                (
                    torch.zeros([512, 64], device=DEVICE, dtype=torch.int32),
                    bf16(4096, 512),
                    bf16(1 << 20),
                ),
                False,
                None,
            ),
            (
                "rows and an uncounted gather",
                _lookup_rows_and_paired_elements,
                (ids, bf16(4096, 512), bf16(1 << 20)),
                False,
                ([4], 16),
            ),
            # No index is loaded: a computed one (hl.arange, 2 * tile.index, a
            # subscripted tile.index, which is a load of the index and not of
            # memory) delays nothing, and beside the rows it changes nothing.
            ("arange rows", _copy_row_band, (bf16(64, 1 << 18),), False, None),
            (
                "scaled tile index alone",
                _strided_columns,
                (bf16(2048, 2048),),
                False,
                None,
            ),
            (
                "subscripted tile index alone",
                _copy_by_tile_index,
                (bf16(64, 64, 2048),),
                False,
                ([1, 2, 2048], 8),
            ),
            (
                "rows times a weight read by tile index",
                _lookup_weighted_by_tile_index,
                (ids, bf16(1536), bf16(4096, 1536)),
                True,
                ([1, 1024], None),
            ),
        ]
        for name, kernel, args, rows, seed in cases:
            with self.subTest(case=name):
                bound = kernel.bind(args)
                (fact,) = bound.config_spec.pointwise_facts
                self.assertEqual(fact.row_gather, rows)
                if seed is not None:
                    self.assertEqual(
                        _pointwise_seed(bound, BLACKWELL_HARDWARE, 148), seed
                    )
        bound = _lookup_rows_and_paired_elements.bind(
            (ids, bf16(4096, 512), bf16(1 << 20))
        )
        self.assertIn(
            (None, False),
            [
                (op.gather_numel, op.row_gather)
                for op in bound.config_spec.memory_op_facts
            ],
        )
        # A scatter loads nothing through an index.
        (fact,) = _gather_case("scatter").config_spec.pointwise_facts
        self.assertFalse(fact.row_gather)

    def test_size_of_a_loaded_tensor_is_not_a_loaded_index(self) -> None:
        # In the inner loop the outer tile arrives as the size of a value the
        # outer loop loaded: a shape, not something read from memory.
        x = torch.empty([512, 1536], device=DEVICE, dtype=torch.bfloat16)
        scale = torch.empty([512], device=DEVICE, dtype=torch.bfloat16)
        spec = _scale_rows_in_nested_loops.bind((x, scale)).config_spec
        self.assertEqual(
            [(op.gather_numel, op.row_gather) for op in spec.memory_op_facts],
            [(None, None)] * 3,
        )

    def test_rolled_copy_of_an_op_reads_its_index_in_the_enclosing_graph(self) -> None:
        # A kernel with a full slice lists each load and store twice, once in
        # the rolled graph of the slice's loop, where a subscript computed
        # outside it is a placeholder. The copy is what the op is: a row
        # lookup both times...
        ids = torch.zeros([512], device=DEVICE, dtype=torch.int32)
        table = torch.empty([4096, 512], device=DEVICE, dtype=torch.bfloat16)
        spec = _lookup_whole_rows.bind((ids, table)).config_spec
        self.assertEqual(
            [
                (op.gather_numel, op.row_gather)
                for op in spec.memory_op_facts
                if op.row_gather is not None
            ],
            [(512, True), (512, True)],
        )
        # ... and no gather for either copy of x[2 * tile.index, :].
        # Each configuration runs only one copy of the load and store.
        x = torch.empty([8192, 96], device=DEVICE, dtype=torch.bfloat16)
        bound = _copy_every_other_row.bind((x,))
        spec = bound.config_spec
        self.assertEqual({op.gather_numel for op in spec.memory_op_facts}, {None})
        (fact,) = spec.pointwise_facts
        self.assertEqual((fact.slab_numel, fact.max_op_slab_numel), (288, 96))
        self.assertEqual(_pointwise_seed(bound, BLACKWELL_HARDWARE, 148), ([32], 16))
        # Both copies see the same scaled row axis.
        self.assertEqual(
            [
                op.subscript_affine_block_ids
                for op in spec.memory_op_facts
                if op.kind == "load"
            ],
            [(0, None), (0, None)],
        )
        # Narrow rows: the copy would have charged the whole tensor (16384), and
        # lifted the starvation cap to 16 warps; two elements a row give 8.
        bound = _copy_every_other_row.bind(
            (torch.empty([8192, 2], device=DEVICE, dtype=torch.bfloat16),)
        )
        self.assertEqual(_pointwise_seed(bound, BLACKWELL_HARDWARE, 148), ([256], 8))
        # Beside a row lookup the copy would set the warps: two-element rows
        # give a [256] tile 8 warps, not the 16 its whole tensor would allow.
        ids = torch.zeros([1024], device=DEVICE, dtype=torch.int32)
        x = torch.empty([2048, 2], device=DEVICE, dtype=torch.bfloat16)
        table = torch.empty([1 << 22, 2], device=DEVICE, dtype=torch.bfloat16)
        bound = _lookup_plus_every_other_row.bind((ids, x, table))
        (fact,) = bound.config_spec.pointwise_facts
        self.assertEqual(fact.max_op_slab_numel, 2)
        self.assertEqual(_pointwise_seed(bound, BLACKWELL_HARDWARE, 148), ([256], 8))

    def test_slab_does_not_scale_with_table_rows(self) -> None:
        ids = torch.zeros([16], device=DEVICE, dtype=torch.int32)
        for rows in (16, 8192, 65536):
            with self.subTest(rows=rows):
                table = torch.empty([rows, 256], device=DEVICE, dtype=torch.bfloat16)
                spec = _lookup.bind((ids, table)).config_spec
                # The ids load, the table load and the store.
                self.assertEqual(
                    [op.gather_numel for op in spec.memory_op_facts], [None, 1, None]
                )
                (fact,) = spec.pointwise_facts
                self.assertEqual((fact.slab_numel, fact.max_op_slab_numel), (2, 1))

    def test_table_smaller_than_the_output_is_not_counted(self) -> None:
        # The broadcast-operand rule comes first, as before the gather accounting:
        # a tensor with fewer elements than the output is not counted, gathered
        # or not, so only the store counts.
        ids = torch.zeros([16], device=DEVICE, dtype=torch.int32)
        table = torch.empty([8, 256], device=DEVICE, dtype=torch.bfloat16)
        (fact,) = _lookup.bind((ids, table)).config_spec.pointwise_facts
        self.assertEqual((fact.slab_numel, fact.max_op_slab_numel), (1, 1))
        # It is a row lookup all the same: the B200 seed keeps the tile from
        # before the gather accounting, but not its 16 warps.
        ids = torch.zeros([8192], device=DEVICE, dtype=torch.int32)
        table = torch.empty([4096, 4096], device=DEVICE, dtype=torch.bfloat16)
        bound = _lookup.bind((ids, table))
        (fact,) = bound.config_spec.pointwise_facts
        self.assertEqual((fact.slab_numel, fact.row_gather), (1, True))
        self.assertEqual(
            _pointwise_seed(bound, BLACKWELL_HARDWARE, 148), ([2, 4096], None)
        )

    def test_region_beyond_the_tiles_fans_out(self) -> None:
        table = torch.empty([8192, 256], device=DEVICE, dtype=torch.bfloat16)
        ids = torch.zeros([16], device=DEVICE, dtype=torch.int32)
        ids_k = ids.view(4, 4).repeat(4, 1)
        four = torch.zeros([4], device=DEVICE, dtype=torch.int32)

        def table_numel(kernel: helion.Kernel, *args: object) -> int | None:
            spec = kernel.bind(args).config_spec
            (numel,) = {op.gather_numel for op in spec.memory_op_facts} - {None}
            (fact,) = spec.pointwise_facts
            # The gather is the kernel's widest op. (``slab_numel`` is not pinned
            # for these kernels: the rolled alternative of a full slice's loop
            # lists every op twice, which doubles it.)
            self.assertEqual(fact.max_op_slab_numel, numel)
            return numel

        # Four ids per token: four rows per tiled element.
        self.assertEqual(table_numel(_lookup_k_rows, ids_k, table), 4)
        # Row and column ids of one shape broadcast together: four elements per
        # token, not four rows times four columns.
        self.assertEqual(table_numel(_lookup_row_col_pairs, ids_k, ids_k, table), 4)
        # Two 1-D indexers form a Cartesian product: four rows times four columns.
        x = torch.empty([16, 32, 32], device=DEVICE, dtype=torch.bfloat16)
        self.assertEqual(table_numel(_lookup_cartesian, four, four, x), 16)
        # A full slice beside the gather: one whole 256-wide row per id.
        self.assertEqual(table_numel(_lookup_whole_rows, ids, table), 256)

        # Two id tensors stacked and flattened to ``2 * tile``: two rows per
        # token for the gather, and for the store through the same shape.
        spec = _lookup_two_ids_per_token.bind((ids, ids, table)).config_spec
        self.assertEqual([op.gather_numel for op in spec.memory_op_facts[-2:]], [2, 2])
        (fact,) = spec.pointwise_facts
        self.assertEqual((fact.slab_numel, fact.max_op_slab_numel), (4, 2))

        # An axis the autotuner does not tune counts whole, for the gather as
        # for the store beside it: 16 token rows each, not the table's 8192; or
        # 256 features each (plus the ids, as large as the one tuned axis).
        for kernel, numel, slab in (
            (_lookup_fixed_token_block, 16, 32),
            (_lookup_fixed_feature_block, 256, 513),
        ):
            with self.subTest(kernel=kernel.name):
                spec = kernel.bind((ids, table)).config_spec
                self.assertEqual(
                    {op.gather_numel for op in spec.memory_op_facts}, {None, numel}
                )
                (fact,) = spec.pointwise_facts
                self.assertEqual(
                    (fact.slab_numel, fact.max_op_slab_numel), (slab, numel)
                )

    def test_separated_index_tensors_address_their_own_dims(self) -> None:
        # A scalar between them keeps index tensors from being grouped: a row per
        # token times 32 column ids, for the load and for the store.
        rows = torch.zeros([64], device=DEVICE, dtype=torch.int32)
        x = torch.empty([4, 128, 3, 256], device=DEVICE, dtype=torch.bfloat16)
        args = (rows[:2], rows, rows[:32], x, x)
        spec = _copy_separated_indexers.bind(args).config_spec
        self.assertEqual(
            {(op.kind, op.gather_numel) for op in spec.memory_op_facts if op.ndim == 4},
            {("load", 32), ("store", 32)},
        )

    def test_region_that_grows_with_the_tile_is_not_counted(self) -> None:
        # Row and column ids over one tile form a tile-by-tile product: it has
        # no numel per tile element, so both ops keep the size ratio.
        rows = torch.zeros([64], device=DEVICE, dtype=torch.int32)
        x = torch.empty([4096, 4096], device=DEVICE, dtype=torch.bfloat16)
        spec = _copy_same_tile_product.bind((rows, rows, x, x)).config_spec
        self.assertEqual({op.gather_numel for op in spec.memory_op_facts}, {None})

    def test_scatter_counts_the_region_of_its_index_list(self) -> None:
        ids = torch.zeros([16], device=DEVICE, dtype=torch.int32)
        ids_k = ids.view(4, 4).repeat(4, 1)
        src = torch.empty([16, 256], device=DEVICE, dtype=torch.bfloat16)
        out = torch.empty([8192, 256], device=DEVICE, dtype=torch.bfloat16)
        # A bounded slice (128 of 256 columns per id); row and column ids that
        # broadcast (four per token); a new axis before the ids; a feature axis
        # with a fixed block size (whole: 256); a scalar position (one element).
        for kernel, args, numel in (
            (_scatter_row_prefixes, (ids, src, out), 128),
            (_scatter_row_col_pairs, (ids_k, ids_k, src[:, :4], out), 4),
            (_scatter_new_axis, (ids, src, out), 1),
            (_scatter_fixed_feature_block, (ids, src, out), 256),
            (_scatter_scalar_position, (ids, src, out.view(128, 64, 256)), 1),
        ):
            with self.subTest(kernel=kernel.name):
                (store,) = {
                    op.gather_numel
                    for op in kernel.bind(args).config_spec.memory_op_facts
                    if op.kind == "store"
                }
                self.assertEqual(store, numel)

    def test_size_that_is_not_polynomial_in_a_tile_is_not_counted(self) -> None:
        # ``tile // 2`` has no value at a tile of one element: the gather through
        # ``ids[tile].reshape(-1, 2)`` or ``.reshape(-1, block // 2)`` binds and
        # keeps the size ratio.
        ids = torch.zeros([64], device=DEVICE, dtype=torch.int32)
        table = torch.empty([8192, 256], device=DEVICE, dtype=torch.bfloat16)
        for kernel in (_lookup_paired_ids, _lookup_halved_block):
            with self.subTest(kernel=kernel.name):
                spec = kernel.bind((ids, table)).config_spec
                self.assertEqual(
                    {op.gather_numel for op in spec.memory_op_facts}, {None}
                )

    def test_slice_and_scalar_beside_a_gather_count_what_they_select(self) -> None:
        # ``table[ids[t], :1, d]`` and ``table[ids[t], k, d]`` read one element
        # per output element of a [8, 512, 256] table, not its 512-wide axis.
        ids = torch.zeros([4096], device=DEVICE, dtype=torch.int32)
        table = torch.empty([8, 512, 256], device=DEVICE, dtype=torch.bfloat16)
        (fact,) = _lookup_bounded_slice.bind((ids, table)).config_spec.pointwise_facts
        self.assertEqual((fact.slab_numel, fact.max_op_slab_numel), (2, 1))
        # ``k`` runs over ``hl.grid``, an axis the autotuner does not tune: the
        # store writes only the selected row per program.
        spec = _lookup_scalar_position.bind((ids, table)).config_spec
        self.assertEqual({op.gather_numel for op in spec.memory_op_facts}, {None, 1})

    def test_grid_broadcast_does_not_discount_the_slab_twice(self) -> None:
        @helion.kernel(backend="triton", static_shapes=True)
        def grid_copy(x: torch.Tensor, step: hl.constexpr) -> torch.Tensor:
            out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
            for batch in hl.grid(3, -1, step):
                for row in hl.tile(x.size(1)):
                    out[batch, row, :] = x[batch, row, :]
            return out

        x = torch.empty((1, 1024, 256), device=DEVICE).expand(4, -1, -1)
        for step, expected in ((-1, 4), (-2, 2)):
            with self.subTest(step=step):
                bound = grid_copy.bind((x, step))
                (fact,) = bound.config_spec.pointwise_facts
                self.assertEqual(fact.slab_numel, 512)
                assert bound.host_function is not None
                with bound.env, bound.host_function:
                    self.assertEqual(
                        TritonH100MatmulHeuristic._launch_grid(
                            bound.env, [32], count_grid_steps=True
                        ),
                        expected,
                    )

    def test_seed_footprint_counts_one_execution(self) -> None:
        @helion.kernel(backend="triton", static_shapes=True)
        def trig(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                (ids.size(0), table.size(1)), dtype=table.dtype, device=table.device
            )
            for row in hl.tile(ids.size(0)):
                out[row, :] = torch.cos(torch.sin(table[ids[row], :]))
            return out

        ids = torch.zeros(4096, dtype=torch.int32, device=DEVICE)
        table = torch.empty(4096, 512, dtype=torch.bfloat16, device=DEVICE)
        (fact,) = trig.bind((ids, table)).config_spec.pointwise_facts
        self.assertEqual((fact.sfu_ops, fact.slab_numel), (2, 1025))
        # A partial column tile needs a whole CTA, and the serial loop
        # under hl.grid contributes no additional launch parallelism.
        table = torch.empty(12288, 513, dtype=torch.bfloat16, device=DEVICE)
        indices = torch.zeros(6144, dtype=torch.int32, device=DEVICE)
        masked = _lookup.bind((indices, table))
        self.assertEqual(
            _pointwise_seed(masked, BLACKWELL_HARDWARE, 148), ([4, 1024], None)
        )
        grid = _lookup_grid.bind(
            (ids, torch.empty(32768, 1024, dtype=torch.bfloat16, device=DEVICE))
        )
        self.assertEqual(_pointwise_seed(grid, BLACKWELL_HARDWARE, 148), ([256], 1))

    def test_rank_with_a_block_derived_from_a_registration(self) -> None:
        @helion.kernel(backend="triton", static_shapes=True)
        def reduction(
            x: torch.Tensor, y: torch.Tensor, cols: torch.Tensor, dst: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            rows = hl.register_block_size(2, 4)
            out = torch.empty(x.size(0), dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile, :].sum(-1)
            for t in hl.tile(cols.size(0), block_size=rows // 2):
                c = cols[t]
                dst[c, c, :] = y[c, c, :] * 2
            return out, dst

        x = torch.randn(4, 128, device=DEVICE)
        y = torch.randn(2, 2, 9000, device=DEVICE)
        with (
            patch("helion._hardware.get_hardware_info", return_value=HOPPER_HARDWARE),
            patch("helion.runtime.get_num_sm", return_value=132),
        ):
            bound = reduction.bind(
                (x, y, torch.arange(2, device=DEVICE), torch.empty_like(y))
            )
            bound.config_spec.default_config()
            seeds = bound.config_spec.seeds.compiler_seed_configs
            self.assertTrue(seeds)
            self.assertEqual(list(seeds[0].block_sizes), [4, 4])
            self.assertEqual(seeds[0].config["reduction_loops"], [None, 4096])

    def test_scalar_index_tensor_is_one_element(self) -> None:
        # The grid assigns a single row to each program for both operations.
        ids = torch.zeros([16], device=DEVICE, dtype=torch.int32)
        table = torch.empty([8192, 256], device=DEVICE, dtype=torch.bfloat16)
        spec = _lookup_grid.bind((ids, table)).config_spec
        self.assertEqual(spec.memory_op_facts[1].gather_numel, 1)
        (fact,) = spec.pointwise_facts
        self.assertEqual((fact.slab_numel, fact.max_op_slab_numel), (2, 1))

    def test_dynamic_shapes(self) -> None:
        ids = torch.zeros([4096], device=DEVICE, dtype=torch.int32)
        table = torch.empty([8192, 256], device=DEVICE, dtype=torch.bfloat16)
        (fact,) = _lookup_dynamic.bind((ids, table)).config_spec.pointwise_facts
        self.assertEqual((fact.slab_numel, fact.max_op_slab_numel), (2, 1))
        # A full slice of a dynamic dim counts that dim's hint.
        spec = _lookup_whole_rows_dynamic.bind((ids, table)).config_spec
        (fact,) = spec.pointwise_facts
        self.assertEqual(fact.max_op_slab_numel, 256)

    def test_region_sized_by_a_tunable_uses_default_for_warps(self) -> None:
        # The register budget must still accommodate nondefault widths.
        ids = torch.zeros([64], device=DEVICE, dtype=torch.int32)
        table = torch.empty([8192, 256], device=DEVICE, dtype=torch.bfloat16)
        spec = _lookup_tunable_window.bind((ids, table)).config_spec
        self.assertEqual({op.gather_numel for op in spec.memory_op_facts}, {None})
        (fact,) = spec.pointwise_facts
        self.assertEqual(fact.max_op_slab_numel, 8)
        # The same width beside an untiled 256-element axis.
        spec = _lookup_tunable_slice.bind((ids.repeat(64, 1), table)).config_spec
        self.assertEqual({op.gather_numel for op in spec.memory_op_facts}, {None})
        self.assertEqual(spec.memory_op_facts[1].default_gather_numel, 8 * 256)

    def test_block_without_a_loop_extent(self) -> None:
        # A registered block size no ``hl.tile`` iterates has no axis extent; the
        # gather through ``hl.arange(block)`` still reads one element per element.
        x = torch.empty([37], device=DEVICE, dtype=torch.float32)
        spec = _copy_registered_blocks.bind((x,)).config_spec
        self.assertEqual([op.gather_numel for op in spec.memory_op_facts], [1, 1])

    def test_tile_subscripts_are_not_gathers(self) -> None:
        # ``2 * tile.index`` is an integer tensor too, but a tile axis resolves it:
        # the op keeps the tensor-size ratio (x is twice the output).
        x = torch.empty([64, 512], device=DEVICE, dtype=torch.bfloat16)
        spec = _strided_columns.bind((x,)).config_spec
        self.assertEqual([op.gather_numel for op in spec.memory_op_facts], [None, None])
        (fact,) = spec.pointwise_facts
        self.assertEqual((fact.slab_numel, fact.max_op_slab_numel), (3, 1))
        # Nor is a symbolic scalar: no index tensor, no gather.
        spec = _middle_column.bind((x,)).config_spec
        self.assertEqual({op.gather_numel for op in spec.memory_op_facts}, {None})


class TestPointwiseGatherStride(TestCase):
    """``gather_stride`` is the address-expression scale, not the layout stride.

    Two kernels can index one row-major tensor -- identical layout strides -- while
    reading it at different gather strides, and their optimal tiles then differ.
    """

    @staticmethod
    def _fact(kernel: object, args: tuple[object, ...]) -> object:
        bound = kernel.bind(args)  # pyrefly: ignore [missing-attribute]
        facts = bound.config_spec.pointwise_facts
        assert len(facts) == 1, facts
        return facts[0]

    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("Compiler pointwise facts are not collected in ref eager mode")
    def test_interleaved_and_contiguous_halves_differ(self) -> None:
        @helion.kernel(backend=_FACTS_BACKEND, static_shapes=False)
        def interleaved(x: torch.Tensor) -> torch.Tensor:
            m, n2 = x.shape
            n2 = hl.specialize(n2)
            n = n2 // 2
            out = x.new_empty(m, n)
            for tile_m, tile_n in hl.tile([m, n]):
                a = x[tile_m, 2 * tile_n.index]
                b = x[tile_m, 2 * tile_n.index + 1]
                out[tile_m, tile_n] = a * b
            return out

        @helion.kernel(backend=_FACTS_BACKEND, static_shapes=False)
        def halves(x: torch.Tensor) -> torch.Tensor:
            m, n2 = x.shape
            n2 = hl.specialize(n2)
            n = n2 // 2
            out = x.new_empty(m, n)
            for tile_m, tile_n in hl.tile([m, n]):
                a = x[tile_m, tile_n.index]
                b = x[tile_m, tile_n.index + n]
                out[tile_m, tile_n] = a * b
            return out

        x = torch.randn(256, 512, device=DEVICE, dtype=HALF_DTYPE)
        inter = self._fact(interleaved, (x,))
        contig = self._fact(halves, (x,))
        # The stride-2 gather is recognized...
        self.assertEqual(inter.gather_stride, 2)
        # ...and the stride-1 control is not penalized.
        self.assertEqual(contig.gather_stride, 1)
        # Layout stride is 1 for both, so ``subscript_strides`` cannot tell them apart.
        for fact_owner in (interleaved, halves):
            bound = fact_owner.bind((x,))
            inner = [
                m.subscript_strides[-1]
                for m in bound.config_spec.memory_op_facts
                if m.subscript_strides
            ]
            self.assertTrue(all(s == 1 for s in inner), inner)

    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("Compiler pointwise facts are not collected in ref eager mode")
    def test_plain_elementwise_is_stride_one(self) -> None:
        @helion.kernel(backend=_FACTS_BACKEND)
        def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + y[tile]
            return out

        x = torch.randn(256, 256, device=DEVICE, dtype=HALF_DTYPE)
        self.assertEqual(self._fact(add, (x, x)).gather_stride, 1)

    @onlyBackends(["triton"])
    def test_elems_per_thread_is_a_three_band_ladder(self) -> None:
        # Bands are 16 coalesced / 4 at strides 2-4 / 2 beyond. Guards two wrong
        # forms: saturate-at-2 (returns 4 past stride 4) and a continuous
        # ``16 // stride`` (returns 8 at stride 2).
        eps = TritonPointwiseSeedHeuristic._elems_per_thread
        self.assertEqual(eps(1), 16)
        for stride in (2, 3, 4):
            self.assertEqual(eps(stride), 4, f"stride {stride}")
        for stride in (8, 16, 32):
            self.assertEqual(eps(stride), 2, f"stride {stride}")
        # Monotonically non-increasing, and never below the wide-gather floor.
        values = [eps(s) for s in (1, 2, 4, 8, 16, 64, 1024)]
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertGreaterEqual(
            min(values), TritonPointwiseSeedHeuristic.ELEMS_PER_THREAD_WIDE_GATHER
        )
        # A degenerate/absent stride reads as coalesced rather than penalized.
        self.assertEqual(eps(0), 16)


class TestPointwiseArchConstants(TestCase):
    """The seed's byte constants are arch-keyed; unmeasured arches keep the sm90 path."""

    @onlyBackends(["triton"])
    def test_tile_bytes_and_waves_are_arch_keyed(self) -> None:
        env = MagicMock(spec=CompileEnvironment)
        env.device = torch.device(DEVICE)
        with patch("helion._hardware.get_hardware_info", return_value=HOPPER_HARDWARE):
            self.assertEqual(
                TritonPointwiseSeedHeuristic.tile_bytes_for(env),
                TritonPointwiseSeedHeuristic.TILE_BYTES,
            )
            self.assertEqual(
                TritonPointwiseSeedHeuristic.min_waves_for(env),
                TritonPointwiseSeedHeuristic.MIN_WAVES,
            )
        with patch(
            "helion._hardware.get_hardware_info", return_value=BLACKWELL_HARDWARE
        ):
            self.assertEqual(
                TritonPointwiseSeedHeuristic.tile_bytes_for(env),
                TritonPointwiseSeedHeuristic.TILE_BYTES_SM100,
            )
            self.assertEqual(
                TritonPointwiseSeedHeuristic.min_waves_for(env),
                TritonPointwiseSeedHeuristic.MIN_WAVES_SM100,
            )
        # An arch the seed FIRES on but was never tuned for keeps the conservative
        # sm90-calibrated values, not the B200 ones. Covers both directions of the
        # allow-list: an OLDER arch (sm80), and -- the case a ``>= sm100`` version
        # compare would get wrong -- a NEWER/adjacent one. sm120 (consumer Blackwell,
        # GB202) and a hypothetical future sm110 both sort above sm100 numerically
        # while having entirely different SM counts and HBM bandwidth, so neither may
        # inherit B200's fitted constants.
        for name, cc in (("sm80", "sm80"), ("sm120", "sm120"), ("sm110", "sm110")):
            hardware = HardwareInfo(
                device_kind="cuda",
                hardware_name=f"untuned-{name}",
                runtime_version="12.8",
                compute_capability=cc,
            )
            with (
                self.subTest(arch=name),
                patch("helion._hardware.get_hardware_info", return_value=hardware),
            ):
                self.assertEqual(
                    TritonPointwiseSeedHeuristic.tile_bytes_for(env),
                    TritonPointwiseSeedHeuristic.TILE_BYTES,
                )
                self.assertEqual(
                    TritonPointwiseSeedHeuristic.min_waves_for(env),
                    TritonPointwiseSeedHeuristic.MIN_WAVES,
                )


def _reduction_seed(
    bound: BoundKernel, hardware: HardwareInfo, num_sm: int, *, pack: bool = True
) -> tuple[list[int], int | None]:
    """The Triton reduction seed's ``(block_sizes, num_warps)`` on ``hardware``,
    with or without packing small-M reduction segments into one warp."""
    heuristic = TritonReductionHeuristic
    assert bound.host_function is not None
    with ExitStack() as stack:
        stack.enter_context(bound.env)
        stack.enter_context(
            patch("helion._hardware.get_hardware_info", return_value=hardware)
        )
        stack.enter_context(patch("helion.runtime.get_num_sm", return_value=num_sm))
        if not pack:
            stack.enter_context(
                patch.object(
                    heuristic,
                    "_pack_segments_into_warps",
                    classmethod(lambda cls, env, candidate, *args, **kwargs: candidate),
                )
            )
        seed = heuristic.get_seed_config(bound.env, bound.host_function.device_ir)
    assert seed is not None
    return list(seed.block_sizes), seed.config.get("num_warps")


@onlyBackends(["triton"])
@skipIfRefEager("Compiler seeds are not used in ref eager mode")
class TestSmallMReductionGrid(TestCase):
    """A reduction segment a small tile spreads over several warps pays a
    shared-memory round trip and a barrier per segment: the seed grows the grid
    tile until a segment fits in one warp, while each load that grows reads at
    most 32 bytes a thread.

    Sized for parallelism alone, a short row gets a one-row tile: ``rms_norm``
    over 96 columns spreads each row over 128 threads.
    """

    TARGETS = ((HOPPER_HARDWARE, 132), (BLACKWELL_HARDWARE, 148))

    def setUp(self) -> None:
        super().setUp()
        # Binding raises grid floors from the live device's SM count; pin it so
        # the unpacked seeds below do not depend on the GPU running the test.
        for probe in ("num_compute_units", "device_num_sm"):
            patcher = patch(f"helion.autotuner.config_spec.{probe}", return_value=132)
            patcher.start()
            self.addCleanup(patcher.stop)

    @staticmethod
    def _bind(body: Callable[..., torch.Tensor], *args: object) -> BoundKernel:
        return helion.kernel(body, backend="triton", static_shapes=True).bind(args)

    @staticmethod
    def _rms_norm(rows: int, cols: int, *, static_shapes: bool = True) -> BoundKernel:
        rms_norm_fwd = import_example("rms_norm").rms_norm_fwd
        kernel = helion.kernel(
            rms_norm_fwd.fn, backend="triton", static_shapes=static_shapes
        )
        x = torch.randn(rows, cols, device=DEVICE, dtype=torch.float16)
        w = torch.randn(cols, device=DEVICE, dtype=torch.float16)
        return kernel.bind((x, w, 1e-5))

    def assertPacks(self, bound: BoundKernel, packed: list[int]) -> None:
        for hardware, num_sm in self.TARGETS:
            with self.subTest(hardware=hardware.compute_capability):
                self.assertEqual(_reduction_seed(bound, hardware, num_sm), (packed, 4))
                self.assertEqual(
                    _reduction_seed(bound, hardware, num_sm, pack=False),
                    ([1] * len(packed), 4),
                )

    def assertUnchanged(self, bound: BoundKernel) -> None:
        for hardware, num_sm in self.TARGETS:
            with self.subTest(hardware=hardware.compute_capability):
                self.assertEqual(
                    _reduction_seed(bound, hardware, num_sm),
                    _reduction_seed(bound, hardware, num_sm, pack=False),
                )

    def test_short_rows_get_several_rows_per_program(self) -> None:
        sum_kernel = import_example("sum").sum_kernel
        sum_bound = helion.kernel(sum_kernel.fn, backend="triton").bind(
            (torch.randn(1024, 128, device=DEVICE, dtype=torch.float16),)
        )
        # 96 to 256 fp16 columns: four rows put a row in one warp (a 256-wide
        # row at eight elements, one 16-byte load, a thread; rms_norm's fp32
        # upcast lives in registers); without packing each program gets one row.
        for name, bound in (
            ("rms_norm 2048x96", self._rms_norm(2048, 96)),
            ("rms_norm 1024x128", self._rms_norm(1024, 128)),
            ("rms_norm 1024x256", self._rms_norm(1024, 256)),
            ("sum 1024x128", sum_bound),
        ):
            with self.subTest(case=name):
                self.assertPacks(bound, [4])

    def test_rows_that_cannot_fit_a_warp_keep_their_tile(self) -> None:
        # A 512-wide row spans two warps even at one vector per thread, and two
        # 128-wide rows are all there is: growing either tile keeps the
        # cross-warp reduction and costs parallelism, so the seed is unchanged.
        # A 4096-wide row over eight warps already has 16 elements a thread.
        for name, bound in (
            ("512 columns", self._rms_norm(1024, 512)),
            ("two rows", self._rms_norm(2, 128)),
            ("wide rows", self._rms_norm(8, 4096)),
        ):
            with self.subTest(case=name):
                self.assertUnchanged(bound)

    def test_rows_pack_only_past_one_element_a_lane(self) -> None:
        # 32 columns already fit one warp's lanes: no cross-warp reduction to
        # remove, so the grid keeps its programs. 64 columns, past one element
        # a lane, pack: the rule's lower edge from both sides.
        def row_sum(x: torch.Tensor) -> torch.Tensor:
            m, _ = x.shape
            out = torch.empty([m], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(m):
                out[tile_m] = x[tile_m, :].sum(-1)
            return out

        self.assertUnchanged(
            self._bind(row_sum, torch.randn(1024, 32, device=DEVICE, dtype=HALF_DTYPE))
        )
        self.assertPacks(
            self._bind(row_sum, torch.randn(1024, 64, device=DEVICE, dtype=HALF_DTYPE)),
            [4],
        )

    @staticmethod
    def _group_amax(tokens: int, hidden: int) -> BoundKernel:
        # vLLM's per_token_group_fp8_quant shape: the segment is one 128-element
        # group, and the tunable grid tile counts groups.
        @helion.kernel(backend="triton", static_shapes=True)
        def group_amax(x: torch.Tensor, group: int) -> torch.Tensor:
            m, n = x.shape
            hl.specialize(n)
            hl.specialize(group)
            x = x.view(m, -1, group)
            out = torch.empty([m, x.size(1)], device=x.device, dtype=torch.float32)
            for tile_m, tile_g, tile_n in hl.tile(
                [m, x.size(1), group], block_size=[1, None, group]
            ):
                out[tile_m, tile_g] = torch.amax(
                    torch.abs(x[tile_m, tile_g, tile_n]).to(torch.float32), dim=-1
                )
            return out

        x = torch.randn(tokens, hidden, device=DEVICE, dtype=torch.bfloat16)
        return group_amax.bind((x, 128))

    def test_quant_groups_fit_one_warp(self) -> None:
        # At 16 tokens, without packing, a program gets one group over 4 warps;
        # four groups put a group in one warp.
        self.assertPacks(self._group_amax(16, 5120), [4])

    def test_masks_constant_along_a_group_keep_packing(self) -> None:
        # vLLM's silu_and_mul_per_block_quant reads its second half with an
        # extra_mask over the group axis, broadcast along each 128-element
        # group: it does not split a group's vectors, so the seed packs four
        # groups as without the mask (sm89 TTGIR: warps [1, 4, 1]).
        @helion.kernel(backend="triton", static_shapes=True)
        def gated_group_amax(x: torch.Tensor, group: int) -> torch.Tensor:
            m, n = x.shape
            hl.specialize(n)
            hl.specialize(group)
            groups = n // (2 * group)
            hl.specialize(groups)
            x = x.view(m, -1, group)
            out = torch.empty([m, groups], device=x.device, dtype=torch.float32)
            for tile_m, tile_g, tile_n in hl.tile(
                [m, groups, group], block_size=[1, None, group]
            ):
                a = x[tile_m, tile_g, tile_n].to(torch.float32)
                b = hl.load(
                    x,
                    [tile_m, tile_g.index + groups, tile_n],
                    extra_mask=(tile_g.index + groups < 2 * groups)[None, :, None],
                ).to(torch.float32)
                out[tile_m, tile_g] = torch.amax(torch.abs(a * b), dim=-1)
            return out

        x = torch.randn(16, 10240, device=DEVICE, dtype=torch.bfloat16)
        self.assertPacks(gated_group_amax.bind((x, 128)), [4])

    def test_mask_check_leaves_the_shape_env_alone(self) -> None:
        # A mask's last extent hinted at 1 but not proven 1 (an unbacked size)
        # does not count as broadcast, and checking it adds no guard and
        # replaces nothing; a literal 1 does count.
        env = CompileEnvironment(torch.device("cpu"), helion.Settings(backend="triton"))
        with env:
            size = env.create_unbacked_symint(hint=1)
            symbolic = torch.empty([4, size], dtype=torch.bool)
            literal = torch.empty([4, 1], dtype=torch.bool)
            guards = len(env.shape_env.guards)
            replacements = dict(env.shape_env.replacements)
            self.assertFalse(_extra_mask_keeps_vectors(symbolic, env))
            self.assertTrue(_extra_mask_keeps_vectors(literal, env))
            self.assertEqual(len(env.shape_env.guards), guards)
            self.assertEqual(dict(env.shape_env.replacements), replacements)

    def test_fixed_rows_count_toward_the_warps(self) -> None:
        # A fixed 4-token block already holds four groups for four warps.
        def group_amax_4(x: torch.Tensor, group: int) -> torch.Tensor:
            m, n = x.shape
            hl.specialize(n)
            hl.specialize(group)
            x = x.view(m, -1, group)
            out = torch.empty([m, x.size(1)], device=x.device, dtype=torch.float32)
            for tile_m, tile_g, tile_n in hl.tile(
                [m, x.size(1), group], block_size=[4, None, group]
            ):
                out[tile_m, tile_g] = torch.amax(
                    torch.abs(x[tile_m, tile_g, tile_n]).to(torch.float32), dim=-1
                )
            return out

        x = torch.randn(16, 5120, device=DEVICE, dtype=torch.bfloat16)
        self.assertUnchanged(self._bind(group_amax_4, x, 128))

    def test_other_arches_keep_their_seed(self) -> None:
        # The user-tiled track also seeds older arches (A100 here); packing is
        # measured on sm90 and sm100 only.
        def tiled_sum(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                acc = hl.zeros([tile_m], dtype=torch.float32)
                for tile_n in hl.tile(n):
                    acc = acc + x[tile_m, tile_n].to(torch.float32).sum(-1)
                out[tile_m] = acc
            return out

        bound = self._bind(
            tiled_sum, torch.randn(1024, 128, device=DEVICE, dtype=HALF_DTYPE)
        )
        assert bound.host_function is not None
        with (
            bound.env,
            patch("helion._hardware.get_hardware_info", return_value=A100_HARDWARE),
            patch("helion.runtime.get_num_sm", return_value=108),
        ):
            self.assertTrue(
                TritonReductionHeuristic.is_eligible(
                    bound.env, bound.host_function.device_ir
                )
            )
        unpacked = _reduction_seed(bound, A100_HARDWARE, 108, pack=False)
        self.assertEqual(unpacked[0][0], 1)
        self.assertEqual(_reduction_seed(bound, A100_HARDWARE, 108), unpacked)

    def test_block_size_maximum_caps_growth(self) -> None:
        # hl.register_block_size(1, 2) caps the row tile below the four rows
        # that would put a row in one warp: the seed keeps its tile.
        def capped_sum(x: torch.Tensor) -> torch.Tensor:
            m, _ = x.shape
            block_m = hl.register_block_size(1, 2)
            out = torch.empty([m], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(m, block_size=block_m):
                out[tile_m] = x[tile_m, :].sum(-1)
            return out

        self.assertUnchanged(
            self._bind(
                capped_sum, torch.randn(1024, 128, device=DEVICE, dtype=HALF_DTYPE)
            )
        )

    def test_each_reduction_counts_its_own_graph(self) -> None:
        # The second root copies rows as wide as the first root's reduction, in
        # a row tile capped at two. Its full-row slice shares the reduction's
        # block id but is not reduced: it neither counts as a segment nor holds
        # the reduction back, so the reducing root packs four rows and the
        # copy keeps two.
        def sum_and_copy(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, _ = x.shape
            block_k = hl.register_block_size(1, 2)
            sums = torch.empty([m], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(m):
                sums[tile_m] = x[tile_m, :].sum(-1)
            for tile_k in hl.tile(y.size(0), block_size=block_k):
                y[tile_k, :] = y[tile_k, :] * 2
            return sums

        bound = self._bind(
            sum_and_copy,
            torch.randn(1024, 128, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(1024, 128, device=DEVICE, dtype=HALF_DTYPE),
        )
        for hardware, num_sm in self.TARGETS:
            with self.subTest(hardware=hardware.compute_capability):
                self.assertEqual(
                    _reduction_seed(bound, hardware, num_sm, pack=False),
                    ([2, 2], 4),
                )
                self.assertEqual(_reduction_seed(bound, hardware, num_sm), ([2, 4], 4))

    def test_each_reduction_reaches_the_warps_on_its_own(self) -> None:
        # Two reducing roots: the second's row tile is capped at two, below the
        # four rows that put a row in one warp. Rows are counted per reduction,
        # never multiplied across roots (2 x 2 would look like four), and the
        # capped root does not hold the other back: it packs four rows.
        def two_sums(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, _ = x.shape
            block_k = hl.register_block_size(1, 2)
            out = torch.empty([2, m], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(m):
                out[0, tile_m] = x[tile_m, :].sum(-1)
            for tile_k in hl.tile(m, block_size=block_k):
                out[1, tile_k] = y[tile_k, :].sum(-1)
            return out

        x = torch.randn(1024, 128, device=DEVICE, dtype=HALF_DTYPE)
        # The capped root's rows may also be read strided: that load never
        # grows, so it does not veto the other root either.
        strided = torch.randn(1024, 1024, device=DEVICE, dtype=HALF_DTYPE)[:, ::8]
        for name, y in (("contiguous", x), ("strided", strided)):
            bound = self._bind(two_sums, x, y)
            for hardware, num_sm in self.TARGETS:
                with self.subTest(y=name, hardware=hardware.compute_capability):
                    self.assertEqual(
                        _reduction_seed(bound, hardware, num_sm, pack=False),
                        ([2, 2], 4),
                    )
                    self.assertEqual(
                        _reduction_seed(bound, hardware, num_sm), ([2, 4], 4)
                    )

    def test_segment_is_what_the_reduction_reads(self) -> None:
        # x[tile_m, :, :] of a 16 x 16 row reduces 16 elements at a time, 16
        # segments a row: each fits one warp, whatever block id the two equal
        # dimensions resolve to.
        def square_rows(x: torch.Tensor) -> torch.Tensor:
            m, _, _ = x.shape
            out = torch.empty([m, 16], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(m):
                out[tile_m, :] = x[tile_m, :, :].sum(-1)
            return out

        self.assertUnchanged(
            self._bind(
                square_rows, torch.randn(1024, 16, 16, device=DEVICE, dtype=HALF_DTYPE)
            )
        )

    def test_merged_dimensions_are_not_guessed(self) -> None:
        # reshape(tile0, -1) merges two block dimensions into one whose extent
        # resolves to no block: the reduction is not recorded rather than read
        # at a generic size hint, and the seed is unchanged.
        def reshape_sum(x: torch.Tensor) -> torch.Tensor:
            out = x.new_empty([x.size(0)])
            for tile0 in hl.tile(x.size(0)):
                acc = hl.zeros([tile0], dtype=x.dtype)
                for tile1, tile2 in hl.tile([x.size(1), x.size(2)]):
                    acc += x[tile0, tile1, tile2].reshape(tile0, -1).sum(-1)
                out[tile0] = acc
            return out

        bound = self._bind(
            reshape_sum, torch.randn(1024, 4, 4, device=DEVICE, dtype=HALF_DTYPE)
        )
        kf = bound.config_spec.reduction_kernel_fact
        assert kf is not None
        self.assertEqual(kf.reduction_operands, ())
        self.assertUnchanged(bound)

    def test_loads_of_unknown_size_keep_their_tile(self) -> None:
        # A flat gather of 512 elements a row loads a tile whose extent
        # (512 * block) resolves to no block: the byte bound cannot size it,
        # so the row sum beside it keeps its tile.
        def sum_and_gather(
            x: torch.Tensor, src: torch.Tensor, dst: torch.Tensor
        ) -> torch.Tensor:
            m, _ = x.shape
            out = torch.empty([m], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(m):
                out[tile_m] = x[tile_m, :].sum(-1)
                idx = (tile_m.index[:, None] * 512 + hl.arange(512)[None, :]).reshape(
                    -1
                )
                dst[idx] = src[idx]
            return out

        bound = self._bind(
            sum_and_gather,
            torch.randn(1024, 128, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(1024 * 512, device=DEVICE, dtype=HALF_DTYPE),
            torch.empty(1024 * 512, device=DEVICE, dtype=HALF_DTYPE),
        )
        kf = bound.config_spec.reduction_kernel_fact
        assert kf is not None
        self.assertTrue(kf.has_unsized_value_or_access)
        self.assertUnchanged(bound)

    def test_quantized_loads_keep_their_tile(self) -> None:
        # hl.load_float4_e2m1fn_x16_to_float16 reads 8 bytes per group offset,
        # an access no tile records: the byte bound cannot size it, so the
        # row sum beside it keeps its tile.
        def fp4_and_sum(x: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
            m, _ = x.shape
            groups = packed.size(1) // 8
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                offsets = tile_m.index[:, None] * groups + hl.arange(groups)[None, :]
                lanes = hl.load_float4_e2m1fn_x16_to_float16(packed, offsets)
                out[tile_m] = x[tile_m, :].to(torch.float32).sum(-1) + lanes[0].to(
                    torch.float32
                ).sum(-1)
            return out

        bound = self._bind(
            fp4_and_sum,
            torch.randn(1024, 128, device=DEVICE, dtype=HALF_DTYPE),
            torch.randint(0, 256, (1024, 256), dtype=torch.uint8, device=DEVICE),
        )
        kf = bound.config_spec.reduction_kernel_fact
        assert kf is not None
        self.assertTrue(kf.has_unsized_value_or_access)
        self.assertUnchanged(bound)

    @pytest.mark.cpu_only
    def test_rows_pack_only_where_lanes_cover_a_segment(self) -> None:
        # Triton hands lanes, then warps, to the contiguous last dimension:
        # four rows get a warp each only when 32 lanes of one vector each cover
        # a row. Compiled on sm89 with four rows and four warps, a contiguous
        # 256 row reads [1, 8] a thread with warps [4, 1], and a 100 row (8-byte
        # aligned) [1, 4] with warps [4, 1]; x[:, ::8] passed in or written in
        # the kernel, and a transposed x, read [1, 1] with warps [1, 4], every
        # warp still on each row. The grid floor can still pack transposed
        # rows to vectorize across them, independently of warp packing.
        def row_sum(x: torch.Tensor) -> torch.Tensor:
            m, _ = x.shape
            out = torch.empty([m], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(m):
                out[tile_m] = x[tile_m, :].sum(-1)
            return out

        def stepped_sum(x: torch.Tensor) -> torch.Tensor:
            m, _ = x.shape
            out = torch.empty([m], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(m):
                out[tile_m] = x[tile_m, ::8].sum(-1)
            return out

        def half(*shape: int) -> torch.Tensor:
            return torch.empty(
                shape,
                device="meta",  # @ignore-device-lint
                dtype=HALF_DTYPE,
            )

        for name, bound in (
            ("contiguous 256", self._bind(row_sum, half(1024, 256))),
            ("aligned 100", self._bind(row_sum, half(1024, 100))),
        ):
            with self.subTest(case=name):
                self.assertPacks(bound, [4])

        def mixed(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty(x.size(0), device=x.device, dtype=x.dtype)
            for t in hl.tile(x.size(0)):
                out[t] = (x[t, :] + y[t, :]).sum(-1)
            return out

        def col_sum(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty(x.size(1), device=x.device, dtype=x.dtype)
            for t in hl.tile(x.size(1)):
                out[t] = x[:, t].sum(0)
            return out

        def scaled(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            for t in hl.tile(x.size(0)):
                out[t, :] = y[t, :] * x[t, :].sum(-1)[:, None]
            return out

        transposed = half(1024, 2048).t()
        contiguous = half(2048, 1024)
        per_row = half(2048, 1)
        for name, bound, rows in (
            ("strided view", self._bind(row_sum, half(1024, 2048)[:, ::8]), 1),
            ("stepped slice", self._bind(stepped_sum, half(1024, 2048)), 1),
            ("transposed", self._bind(row_sum, half(256, 1024).t()), 2),
            ("wide", self._bind(row_sum, contiguous), 1),
            ("wide transposed", self._bind(row_sum, transposed), 4),
            # One access of adjacent rows is enough: a load or a store, at
            # either subscript, with the reduced dim ``rows`` or more apart.
            ("mixed", self._bind(mixed, transposed, contiguous), 4),
            ("padded", self._bind(row_sum, half(1024, 2112).t()[:2048]), 4),
            ("columns", self._bind(col_sum, half(1024, 2048)), 4),
            ("beside a column", self._bind(mixed, transposed, per_row), 4),
            ("factor", self._bind(scaled, contiguous, transposed, half(2048, 1024)), 4),
            ("store", self._bind(scaled, contiguous, half(2048, 1024), transposed), 4),
            # Rows two elements apart, or a stepped slice of the reduced dim,
            # keep the usual floor.
            ("strided rows", self._bind(row_sum, half(1024, 4096)[:, ::2].t()), 1),
            ("stepped columns", self._bind(stepped_sum, half(8192, 2048).t()), 1),
            # An operand with one element a row says nothing about the layout.
            ("column operand", self._bind(mixed, contiguous, per_row), 1),
            (
                "expanded operand",
                self._bind(mixed, contiguous, per_row.expand(2048, 1024)),
                1,
            ),
        ):
            with self.subTest(case=name):
                for hardware, num_sm in self.TARGETS:
                    unpacked = _reduction_seed(bound, hardware, num_sm, pack=False)
                    self.assertEqual(unpacked[0], [rows])
                    self.assertEqual(_reduction_seed(bound, hardware, num_sm), unpacked)

        # Calls with other layouts share a dynamic binding.
        dynamic = helion.kernel(row_sum, backend="triton", static_shapes=False).bind(
            (transposed,)
        )
        for hardware, num_sm in self.TARGETS:
            self.assertEqual(
                _reduction_seed(dynamic, hardware, num_sm, pack=False)[0], [1]
            )

    @pytest.mark.cpu_only
    def test_transposed_row_floor_requires_one_independent_full_slice(self) -> None:
        # Growing the block changes the row read by t.begin and the region
        # written by a store that pairs the block with itself.
        def first_row(x: torch.Tensor) -> torch.Tensor:
            out = x.new_empty([x.size(0)])
            for t in hl.tile(x.size(0)):
                out[t] = x[t.begin, :].sum(-1)
            return out

        def paired(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            for t in hl.tile(x.size(0)):
                out[t, t] = x[t, :].sum(-1)[:, None]
            return out

        # Four rows give either store 2**21 addresses. A mask restricts
        # writes, but the whole index tensor still enters the address.
        def broadcast(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            for t in hl.tile(x.size(0)):
                hl.store(out, [t, slice(None)], x[t, :].sum(-1)[:, None])
            return out

        def indexed(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            for t in hl.tile(x.size(0)):
                i = hl.arange(2048)
                hl.store(
                    out,
                    [t, i % 2, slice(None)],
                    x[t, :].sum(-1)[:, None, None],
                    extra_mask=(i < 2)[None, :, None],
                )
            return out

        # A matching slice need not be the only reduction, or even the
        # reduction axis of a user-tiled sum.
        def two_sums(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = x.new_empty([x.size(0)])
            for t in hl.tile(x.size(0)):
                out[t] = x[t, :].sum(-1) + y[t, :].sum(-1)
            return out

        def tiled_sum(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                acc = hl.zeros([t], dtype=x.dtype)
                for r in hl.tile(x.size(1)):
                    acc += x[t, r].sum(-1)
                out[t, :] = acc[:, None] * x[t, :]
            return out

        with torch.device("meta"):
            x = torch.empty(1024, 2048).t()
            for bound in (
                self._bind(first_row, x),
                self._bind(paired, x, torch.empty(2048, 2048)),
                self._bind(broadcast, x, torch.empty(2048, 524288)),
                self._bind(indexed, x, torch.empty(2048, 2, 256)),
                self._bind(two_sums, torch.empty(128, 2048).t(), torch.empty(2048, 8)),
                self._bind(tiled_sum, x),
            ):
                blocks, _ = _reduction_seed(bound, BLACKWELL_HARDWARE, 148, pack=False)
                self.assertEqual(blocks[0], 1)

    @pytest.mark.cpu_only
    def test_row_packing_does_not_grow_a_prefetch(self) -> None:
        def row_sum(x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            out = torch.empty(x.size(0), device=x.device, dtype=x.dtype)
            for t in hl.tile(x.size(0)):
                hl.prefetch(z, [t, slice(None), slice(None, None, 2)])
                out[t] = x[t, :].sum(-1)
            return out

        # Both grid and warp packing would put the prefetch past 2**20 elements.
        with torch.device("meta"):
            for x in (torch.empty(1024, 2048).t(), torch.empty(1024, 128)):
                z = torch.empty(x.size(0), 512, 2048)
                bound = self._bind(row_sum, x, z)
                self.assertEqual(
                    _reduction_seed(bound, BLACKWELL_HARDWARE, 148)[0], [1]
                )

    def test_unprovable_vectors_keep_their_tile(self) -> None:
        # Packing needs a load's vector width proven at bind time. Each case
        # below is a one-row seed without packing and keeps it: an index
        # expression, a loop starting at column 1, an hl.grid index on the
        # stride-1 axis, a symbolic slice start, a 132-column slice or tile
        # loop (mask constancy 4), an extra_mask, a wrapper view displaced 8
        # bytes from its input, a loop extent that is an expression of a
        # launch argument, a runtime stride of 8 (not contiguous), runtime
        # strides of 264 and 200
        # (no divisibility by 16 for Triton),
        # strides Triton is told not to specialize, two reduced axes in one
        # load, and a row gather (Triton reads a 256-byte-aligned fp16 row
        # gather 8 bytes a lane). A runtime stride of 256 packs.
        def shifted_sum(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                acc = hl.zeros([tile_m], dtype=torch.float32)
                for tile_n in hl.tile(n - 8):
                    acc = acc + x[tile_m, tile_n.index + 1].to(torch.float32).sum(-1)
                out[tile_m] = acc
            return out

        def from_column_one(x: torch.Tensor) -> torch.Tensor:
            m, _ = x.shape
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                acc = hl.zeros([tile_m], dtype=torch.float32)
                for tile_c in hl.tile(1, 257, block_size=256):
                    acc = acc + x[tile_m, tile_c].to(torch.float32).sum(-1)
                out[tile_m] = acc
            return out

        def grid_sum(x: torch.Tensor) -> torch.Tensor:
            b, _, k = x.shape
            out = torch.empty([b, k], device=x.device, dtype=x.dtype)
            for tile_b in hl.tile(b):
                for col in hl.grid(k):
                    out[tile_b, col] = x[tile_b, :, col].sum(-1)
            return out

        def window_sum(x: torch.Tensor, start: int) -> torch.Tensor:
            m, _ = x.shape
            out = torch.empty([m], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(m):
                out[tile_m] = x[tile_m, start : start + 128].sum(-1)
            return out

        def head_sum(x: torch.Tensor) -> torch.Tensor:
            m, _ = x.shape
            out = torch.empty([m], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(m):
                out[tile_m] = x[tile_m, :132].sum(-1)
            return out

        def row_sum(x: torch.Tensor) -> torch.Tensor:
            m, _ = x.shape
            out = torch.empty([m], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(m):
                out[tile_m] = x[tile_m, :].sum(-1)
            return out

        def two_axis_sum(x: torch.Tensor) -> torch.Tensor:
            m, _, _ = x.shape
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                out[tile_m] = x[tile_m, :, :].to(torch.float32).sum(1).square().sum(-1)
            return out

        def gathered_sum(table: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
            m = ids.size(0)
            out = torch.empty([m], device=table.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                out[tile_m] = table[ids[tile_m], :].to(torch.float32).sum(-1)
            return out

        def half(*shape: int) -> torch.Tensor:
            return torch.randn(*shape, device=DEVICE, dtype=HALF_DTYPE)

        def dynamic(x: torch.Tensor, **settings: object) -> BoundKernel:
            return helion.kernel(
                row_sum, backend="triton", static_shapes=False, **settings
            ).bind((x,))

        def partial_tile_sum(x: torch.Tensor) -> torch.Tensor:
            m, _ = x.shape
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                acc = hl.zeros([tile_m], dtype=torch.float32)
                for tile_c in hl.tile(0, 132, block_size=256):
                    acc = acc + x[tile_m, tile_c].to(torch.float32).sum(-1)
                out[tile_m] = acc
            return out

        def masked_sum(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                acc = hl.zeros([tile_m], dtype=torch.float32)
                for tile_c in hl.tile(n, block_size=256):
                    v = hl.load(
                        x, [tile_m, tile_c], extra_mask=(tile_c.index % 2 == 0)[None, :]
                    )
                    acc = acc + v.to(torch.float32).sum(-1)
                out[tile_m] = acc
            return out

        def valid_sum(x: torch.Tensor, valid: int) -> torch.Tensor:
            m, _ = x.shape
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                acc = hl.zeros([tile_m], dtype=torch.float32)
                for tile_c in hl.tile(valid - 4, block_size=256):
                    acc = acc + x[tile_m, tile_c].to(torch.float32).sum(-1)
                out[tile_m] = acc
            return out

        def wrapper_view_sum(x: torch.Tensor) -> torch.Tensor:
            head = x[:, :128]
            m = head.size(0)
            out = torch.empty([m], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(m):
                out[tile_m] = head[tile_m, :].sum(-1)
            return out

        def as_strided_sum(x: torch.Tensor) -> torch.Tensor:
            head = torch.as_strided(x, (1024, 128), (x.stride(0), 1), 4)
            out = torch.empty([1024], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(1024):
                out[tile_m] = head[tile_m, :].sum(-1)
            return out

        rows_of_264 = torch.empty_strided(
            (1024, 256), (264, 1), device=DEVICE, dtype=HALF_DTYPE
        )
        ids = torch.randint(0, 5000, (1024,), device=DEVICE)
        for name, bound in (
            ("index expression", self._bind(shifted_sum, half(1024, 256))),
            ("loop from column one", self._bind(from_column_one, half(1024, 264))),
            ("grid index", self._bind(grid_sum, half(1024, 128, 8))),
            ("symbolic start", self._bind(window_sum, half(1024, 512), 8)),
            ("132-column slice", self._bind(head_sum, half(1024, 256))),
            (
                "tile loop over 132 of 256",
                self._bind(partial_tile_sum, half(1024, 256)),
            ),
            ("extra mask", self._bind(masked_sum, half(1024, 256))),
            ("loop extent expression", self._bind(valid_sum, half(1024, 256), 260)),
            (
                "absolute as_strided offset",
                self._bind(as_strided_sum, half(1024, 144)[:, 4:140]),
            ),
            ("runtime stride 8", dynamic(half(1024, 2048)[:, ::8])),
            ("runtime stride 264", dynamic(rows_of_264)),
            ("runtime rows of 200", dynamic(half(1024, 200))),
            (
                "unspecialized strides",
                dynamic(half(1024, 256), triton_do_not_specialize=True),
            ),
            ("two reduced axes", self._bind(two_axis_sum, half(1024, 128, 2))),
            ("row gather", self._bind(gathered_sum, half(5000, 128), ids)),
        ):
            with self.subTest(case=name):
                self.assertUnchanged(bound)
                self.assertEqual(
                    _reduction_seed(bound, HOPPER_HARDWARE, 132, pack=False)[0][0],
                    1,
                )
        with self.subTest(case="runtime stride 256"):
            self.assertPacks(dynamic(half(1024, 256)), [4])
        with self.subTest(case="input views, whatever their pointers"):
            # The binding is keyed on sizes and strides, not pointers, so the
            # seed assumes an aligned input base and reads no pointer: views
            # 16 and 2 bytes into their rows pack alike.
            for view in (half(1024, 264)[:, 8:264], half(1024, 264)[:, 1:257]):
                self.assertPacks(self._bind(row_sum, view), [4])
        with self.subTest(case="wrapper view of an input at its storage start"):
            self.assertPacks(self._bind(wrapper_view_sum, half(1024, 256)), [4])

    def test_reductions_need_a_load_reading_their_segments(self) -> None:
        # sin(x[tile_m][:, None] + w[None, :]).sum(-1) reads its 256-wide axis
        # only from w, broadcast across the rows: no load feeding the sum reads
        # its segments across the packed rows, so nothing shows each row would
        # get its own warp and the seed keeps its tile. A row copy beside it
        # reads 256-wide rows across the packed rows, but does not feed the
        # sum, so it is no evidence either; nor is a load feeding another sum
        # over the same axis, or one spanning a grid axis that did not grow.
        def broadcast_sum(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            m = x.size(0)
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                v = x[tile_m].to(torch.float32)[:, None] + w[None, :].to(torch.float32)
                out[tile_m] = torch.sin(v).sum(-1)
            return out

        def sum_beside_copy(
            x: torch.Tensor, w: torch.Tensor, src: torch.Tensor, dst: torch.Tensor
        ) -> torch.Tensor:
            m = x.size(0)
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                v = x[tile_m].to(torch.float32)[:, None] + w[None, :].to(torch.float32)
                out[tile_m] = torch.sin(v).sum(-1)
                dst[tile_m, :] = src[tile_m, :]
            return out

        def beside_another_sum(
            x: torch.Tensor, w: torch.Tensor, src: torch.Tensor, dst: torch.Tensor
        ) -> torch.Tensor:
            m = x.size(0)
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                v = x[tile_m].to(torch.float32)[:, None] + w[None, :].to(torch.float32)
                out[tile_m] = torch.sin(v).sum(-1)
                dst[tile_m] = src[tile_m, :].to(torch.float32).sum(-1)
            return out

        def two_axis_broadcast(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            a, b = x.size(0), w.size(0)
            out = torch.empty([a, b], device=x.device, dtype=torch.float32)
            for tile_a, tile_b in hl.tile([a, b]):
                v = (
                    x[tile_a].to(torch.float32)[:, None, None]
                    + w[tile_b, :].to(torch.float32)[None, :, :]
                )
                out[tile_a, tile_b] = torch.sin(v).sum(-1)
            return out

        def half(*shape: int) -> torch.Tensor:
            return torch.randn(*shape, device=DEVICE, dtype=HALF_DTYPE)

        for name, bound in (
            ("broadcast only", self._bind(broadcast_sum, half(1024), half(256))),
            (
                # src feeds the other sum over the same axis, not this one.
                "beside another sum",
                self._bind(
                    beside_another_sum,
                    half(1024),
                    half(256),
                    half(1024, 256),
                    torch.empty(1024, device=DEVICE),
                ),
            ),
            (
                # w[tile_b, :] feeds the sum but spans only tile_b, while the
                # rows packing adds are tile_a's.
                "reader beside the grown axis",
                self._bind(two_axis_broadcast, half(32), half(32, 256)),
            ),
            (
                "beside a row copy",
                self._bind(
                    sum_beside_copy,
                    half(1024),
                    half(256),
                    half(1024, 256),
                    half(1024, 256),
                ),
            ),
        ):
            with self.subTest(case=name):
                self.assertUnchanged(bound)
                unpacked, _ = _reduction_seed(bound, HOPPER_HARDWARE, 132, pack=False)
                self.assertEqual(set(unpacked), {1})

    def test_unowned_views_need_a_fresh_allocation(self) -> None:
        # With dynamic shapes a wrapper view of an input can have no owning
        # input; its traced storage offset says nothing of the input's own
        # storage, so it counts as unaligned (a fresh allocation would count).
        # A row view keeps a plain last extent, so only this rule decides: its
        # 8-row offset is 16-byte aligned and reads 8 without the rule.
        def head_sum(x: torch.Tensor) -> torch.Tensor:
            head = x[8:]
            m = head.size(0)
            out = torch.empty([m], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(m):
                out[tile_m] = head[tile_m, :].sum(-1)
            return out

        bound = helion.kernel(head_sum, backend="triton", static_shapes=False).bind(
            (torch.randn(1024, 256, device=DEVICE, dtype=HALF_DTYPE),)
        )
        kf = bound.config_spec.reduction_kernel_fact
        assert kf is not None
        self.assertEqual(
            [vector for _graph, _tile, vector, _fed in kf.load_vectors], [1]
        )

    def test_loads_beside_the_reduced_tile_do_not_block_packing(self) -> None:
        # rms_norm's fp32 weight[:] reads 4 elements a lane, too few for its
        # 256 columns, but spans no grid axis: packing does not grow it, and
        # the row load that does grow reads 8.
        rms_norm_fwd = import_example("rms_norm").rms_norm_fwd
        bound = helion.kernel(
            rms_norm_fwd.fn, backend="triton", static_shapes=True
        ).bind(
            (
                torch.randn(1024, 256, device=DEVICE, dtype=HALF_DTYPE),
                torch.randn(256, device=DEVICE),
                1e-5,
            )
        )
        self.assertPacks(bound, [4])

    def test_values_of_unknown_size_keep_their_tile(self) -> None:
        # hl.arange(16384 * block) grows with the row tile but resolves to no
        # block, so no live tile records it: the row sum beside it keeps its
        # tile rather than grow a value the live budget cannot see.
        def sum_and_fill(x: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
            m, _ = x.shape
            out = torch.empty([m], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(m):
                out[tile_m] = x[tile_m, :].sum(-1)
                i = hl.arange(16384 * tile_m.block_size)
                dst[tile_m.begin * 16384 + i] = torch.sin(i.to(torch.float32))
            return out

        bound = self._bind(
            sum_and_fill,
            torch.randn(1024, 128, device=DEVICE, dtype=HALF_DTYPE),
            torch.empty(1024 * 16384, device=DEVICE),
        )
        kf = bound.config_spec.reduction_kernel_fact
        assert kf is not None
        self.assertTrue(kf.has_unsized_value_or_access)
        self.assertUnchanged(bound)

    def test_packing_stays_within_the_live_budget(self) -> None:
        # The grown tile's live bytes must stay within the larger of the normal
        # budget and the unpacked tile's: rms_norm 1024x128, which packs to
        # [4], keeps [1] once the grown tile's estimate reads above both.
        heuristic = TritonReductionHeuristic
        bound = self._rms_norm(1024, 128)
        pack = heuristic._pack_segments_into_warps.__func__
        live_bytes = heuristic._reduction_peak_live_bytes.__func__
        packing = [False]
        calls = []

        def packing_seed(cls: type, *args: object, **kwargs: object) -> object:
            packing[0] = True
            try:
                return pack(cls, *args, **kwargs)
            finally:
                packing[0] = False

        def over_budget_when_grown(cls: type, env: object, candidate: object) -> int:
            value = live_bytes(cls, env, candidate)
            # Only the live check itself, not the estimates the spill check
            # makes through _reduction_resources.
            caller = sys._getframe(1).f_code.co_name
            if packing[0] and caller == "_pack_segments_into_warps":
                calls.append(value)
                if len(calls) == 1:  # the grown candidate's estimate
                    return heuristic.NORMAL_LIVE_BUDGET + 1
            return value

        self.assertEqual(_reduction_seed(bound, HOPPER_HARDWARE, 132), ([4], 4))
        with (
            patch.object(
                heuristic, "_pack_segments_into_warps", classmethod(packing_seed)
            ),
            patch.object(
                heuristic,
                "_reduction_peak_live_bytes",
                classmethod(over_budget_when_grown),
            ),
        ):
            self.assertEqual(_reduction_seed(bound, HOPPER_HARDWARE, 132), ([1], 4))
        # The live check read the grown tile, then the unpacked one, whose own
        # estimate is under the budget.
        self.assertEqual(len(calls), 2)
        self.assertLess(calls[1], heuristic.NORMAL_LIVE_BUDGET)

    def test_packing_does_not_spill_at_the_chosen_warps(self) -> None:
        # num_warps is chosen for the unpacked tile's registers. When the
        # spill estimate of the grown tile at that count passes the limit,
        # packing is declined: rms_norm 1024x128, which packs to [4], keeps [1]
        # once that one estimate reads above it.
        heuristic = TritonReductionHeuristic
        bound = self._rms_norm(1024, 128)
        pack = heuristic._pack_segments_into_warps.__func__
        spill_pressure = heuristic._reduction_spill_pressure.__func__
        estimates: list[Any] = []
        packing = [False]

        def packing_seed(cls: type, *args: object, **kwargs: object) -> object:
            packing[0] = True
            try:
                return pack(cls, *args, **kwargs)
            finally:
                packing[0] = False

        def spilling_when_grown(cls: type, resources: object) -> float:
            value = spill_pressure(cls, resources)
            if packing[0]:
                estimates.append(resources)
                if len(estimates) == 1:  # the grown candidate's estimate
                    return heuristic.SPILL_PRESSURE_THRESHOLD * 2
            return value

        self.assertEqual(_reduction_seed(bound, HOPPER_HARDWARE, 132), ([4], 4))
        with (
            patch.object(
                heuristic, "_pack_segments_into_warps", classmethod(packing_seed)
            ),
            patch.object(
                heuristic, "_reduction_spill_pressure", classmethod(spilling_when_grown)
            ),
        ):
            self.assertEqual(_reduction_seed(bound, HOPPER_HARDWARE, 132), ([1], 4))
        # Both estimates are at the chosen four warps, the grown tile's first.
        grown, unpacked = estimates
        self.assertEqual((grown.num_warps, unpacked.num_warps), (4, 4))
        self.assertGreater(grown.peak_live_bytes, unpacked.peak_live_bytes)

    def test_aliased_atomic_keeps_its_tile(self) -> None:
        # An atomic through a device-side alias of its tensor accesses global
        # memory no tile records: the row sum beside it keeps its tile.
        def sum_and_accumulate(x: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
            m, _ = x.shape
            out = torch.empty([m], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(m):
                out[tile_m] = x[tile_m, :].sum(-1)
                alias = counts
                hl.atomic_add(alias, [tile_m], x[tile_m, 0].to(torch.float32))
            return out

        bound = self._bind(
            sum_and_accumulate,
            torch.randn(1024, 128, device=DEVICE, dtype=HALF_DTYPE),
            torch.zeros(1024, device=DEVICE),
        )
        kf = bound.config_spec.reduction_kernel_fact
        assert kf is not None
        self.assertTrue(kf.has_unsized_value_or_access)
        self.assertUnchanged(bound)

    def test_inline_asm_keeps_its_tile(self) -> None:
        # Inline asm may read global memory through addresses it computes,
        # which no tile records: the row sum it feeds keeps its tile.
        def asm_sum(x: torch.Tensor) -> torch.Tensor:
            m, _ = x.shape
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                bits = x[tile_m, :].view(torch.int32)
                moved = hl.inline_asm_elementwise(
                    "mov.b32 $0, $1;",
                    "=r,r",
                    [bits],
                    dtype=torch.int32,
                    is_pure=False,
                    pack=1,
                )
                out[tile_m] = moved.view(torch.float32).sum(-1)
            return out

        bound = self._bind(asm_sum, torch.randn(1024, 128, device=DEVICE))
        kf = bound.config_spec.reduction_kernel_fact
        assert kf is not None
        self.assertTrue(kf.has_unsized_value_or_access)
        self.assertUnchanged(bound)

    def test_only_reduced_axes_grow(self) -> None:
        # s = x[b, :].sum(-1) is broadcast against y[a, :]: only b gives the
        # reduction its segments, so a keeps its tile.
        def broadcast_sum(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            a, b = y.size(0), x.size(0)
            z = torch.empty([a, b, 128], device=x.device, dtype=x.dtype)
            for tile_a, tile_b in hl.tile([a, b]):
                s = x[tile_b, :].sum(-1)
                z[tile_a, tile_b, :] = y[tile_a, :][:, None, :] + s[None, :, None]
            return z

        x = torch.randn(64, 128, device=DEVICE, dtype=HALF_DTYPE)
        bound = self._bind(broadcast_sum, x, x)
        for hardware, num_sm in self.TARGETS:
            with self.subTest(hardware=hardware.compute_capability):
                unpacked, _ = _reduction_seed(bound, hardware, num_sm, pack=False)
                packed, _ = _reduction_seed(bound, hardware, num_sm)
                self.assertLess(unpacked[0], 4)
                self.assertEqual(packed[0], unpacked[0])
                self.assertEqual(packed[1], 4)

    def test_each_reduced_axis_is_its_own_segment(self) -> None:
        # Two reductions over 16 and then 8 elements: each segment fits one
        # warp, so the 128 elements they cover together do not ask for packing.
        def nested_sum(x: torch.Tensor) -> torch.Tensor:
            m, _, _ = x.shape
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                out[tile_m] = x[tile_m, :, :].to(torch.float32).sum(-1).square().sum(-1)
            return out

        self.assertUnchanged(
            self._bind(
                nested_sum, torch.randn(1024, 8, 16, device=DEVICE, dtype=HALF_DTYPE)
            )
        )

    def test_shared_axis_grows_in_any_load_order(self) -> None:
        # x[a, b, :] and y[b, :] both reduce 128 columns: growing b alone puts
        # four segments of each in a program, whichever load comes first.
        def x_first(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            a, b, _ = x.shape
            out = torch.empty([a, b], device=x.device, dtype=torch.float32)
            for tile_a, tile_b in hl.tile([a, b]):
                xs = x[tile_a, tile_b, :].to(torch.float32).sum(-1)
                ys = y[tile_b, :].to(torch.float32).sum(-1)
                out[tile_a, tile_b] = xs + ys[None, :]
            return out

        def y_first(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            a, b, _ = x.shape
            out = torch.empty([a, b], device=x.device, dtype=torch.float32)
            for tile_a, tile_b in hl.tile([a, b]):
                ys = y[tile_b, :].to(torch.float32).sum(-1)
                xs = x[tile_a, tile_b, :].to(torch.float32).sum(-1)
                out[tile_a, tile_b] = xs + ys[None, :]
            return out

        x = torch.randn(32, 32, 128, device=DEVICE, dtype=HALF_DTYPE)
        y = torch.randn(32, 128, device=DEVICE, dtype=HALF_DTYPE)
        for body in (x_first, y_first):
            with self.subTest(order=body.__name__):
                self.assertPacks(self._bind(body, x, y), [1, 4])

    def test_bounded_slice_counts_the_slice(self) -> None:
        # x[tile_m, :128] of a 256-wide tensor reduces 128 elements a row, not
        # the tensor's 256: four rows put a row in one warp.
        def head_sum(x: torch.Tensor) -> torch.Tensor:
            m, _ = x.shape
            out = torch.empty([m], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(m):
                out[tile_m] = x[tile_m, :128].sum(-1)
            return out

        self.assertPacks(
            self._bind(
                head_sum, torch.randn(1024, 256, device=DEVICE, dtype=HALF_DTYPE)
            ),
            [4],
        )

    def test_widest_load_bounds_growth_in_any_load_order(self) -> None:
        # 32 lanes of one 4-element fp32 vector cover 128 columns: a 256-wide
        # row keeps warps on each segment, so the seed is unchanged whichever
        # load comes first. At 128 columns both orders pack four rows.
        def fp16_first(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            m, _ = a.shape
            out = torch.empty([m], device=a.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                x = a[tile_m, :].to(torch.float32)
                y = b[tile_m, :]
                out[tile_m] = (x * y).sum(-1)
            return out

        def fp32_first(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            m, _ = a.shape
            out = torch.empty([m], device=a.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                y = b[tile_m, :]
                x = a[tile_m, :].to(torch.float32)
                out[tile_m] = (x * y).sum(-1)
            return out

        for cols, packed in ((256, False), (128, True)):
            a = torch.randn(1024, cols, device=DEVICE, dtype=torch.float16)
            b = torch.randn(1024, cols, device=DEVICE, dtype=torch.float32)
            for body in (fp16_first, fp32_first):
                with self.subTest(cols=cols, order=body.__name__):
                    bound = self._bind(body, a, b)
                    if packed:
                        self.assertPacks(bound, [4])
                    else:
                        self.assertUnchanged(bound)
                        self.assertEqual(
                            _reduction_seed(bound, HOPPER_HARDWARE, 132, pack=False),
                            ([1], 4),
                        )

    def test_growing_loads_stay_within_the_byte_bound(self) -> None:
        # y[tile_m, :] grows with the rows and reads no reduced axis, so only the
        # byte bound holds it: four rows of a 512-wide fp16 y read 32 bytes a
        # thread and pack; of a 1024-wide one, 64 bytes, and keep one row.
        def scale_by_row_sum(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m = x.size(0)
            out = torch.empty_like(y)
            for tile_m in hl.tile(m):
                out[tile_m, :] = y[tile_m, :] * x[tile_m, :].sum(-1)[:, None]
            return out

        x = torch.randn(1024, 128, device=DEVICE, dtype=HALF_DTYPE)
        self.assertPacks(
            self._bind(
                scale_by_row_sum,
                x,
                torch.randn(1024, 512, device=DEVICE, dtype=HALF_DTYPE),
            ),
            [4],
        )
        wide = self._bind(
            scale_by_row_sum,
            x,
            torch.randn(1024, 1024, device=DEVICE, dtype=HALF_DTYPE),
        )
        self.assertUnchanged(wide)
        self.assertEqual(
            _reduction_seed(wide, HOPPER_HARDWARE, 132, pack=False), ([1], 4)
        )

    def test_each_vector_rule_decides_its_own_pair(self) -> None:
        # Each pair differs in the one property its rule reads; the first keeps
        # its one-row tile, the second packs.
        def row_sum(x: torch.Tensor) -> torch.Tensor:
            m = x.size(0)
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                out[tile_m] = x[tile_m, :].to(torch.float32).sum(-1)
            return out

        def slice4_sum(x: torch.Tensor) -> torch.Tensor:
            m = x.size(0)
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                out[tile_m] = x[tile_m, 4:260].to(torch.float32).sum(-1)
            return out

        def slice8_sum(x: torch.Tensor) -> torch.Tensor:
            m = x.size(0)
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                out[tile_m] = x[tile_m, 8:264].to(torch.float32).sum(-1)
            return out

        def unit_dim_sum(x: torch.Tensor) -> torch.Tensor:
            m = x.size(0)
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                out[tile_m] = x[tile_m, 0, :].to(torch.float32).sum(-1)
            return out

        def half(*shape: int) -> torch.Tensor:
            return torch.randn(*shape, device=DEVICE, dtype=HALF_DTYPE)

        def dynamic(x: torch.Tensor) -> BoundKernel:
            return helion.kernel(row_sum, backend="triton", static_shapes=False).bind(
                (x,)
            )

        for name, keeps, packs in (
            # A slice start moves the base: 8 bytes in, a vector of 4 covers 128
            # of the 256 columns; 16 bytes in, a vector of 8 covers them all.
            (
                "slice start",
                self._bind(slice4_sum, half(1024, 264)),
                self._bind(slice8_sum, half(1024, 264)),
            ),
            # A symbolic extent counts when its hint is a multiple of 16: 200
            # and 192 columns over rows 256 apart.
            (
                "symbolic extent",
                dynamic(half(1024, 256)[:, :200]),
                dynamic(half(1024, 256)[:, :192]),
            ),
        ):
            with self.subTest(case=name):
                self.assertUnchanged(keeps)
                self.assertEqual(
                    _reduction_seed(keeps, HOPPER_HARDWARE, 132, pack=False), ([1], 4)
                )
                self.assertPacks(packs, [4])
        with self.subTest(case="size-1 dim"):
            # A size-1 dim's stride is never stepped: an odd one does not count.
            odd = torch.empty_strided(
                (1024, 1, 256), (256, 3, 1), device=DEVICE, dtype=HALF_DTYPE
            )
            self.assertPacks(self._bind(unit_dim_sum, odd), [4])

    def test_vector_width_is_one_16_byte_access(self) -> None:
        # A lane reads one 16-byte vector: 8 fp16 or 4 fp32 elements.
        def row_sum(x: torch.Tensor) -> torch.Tensor:
            m = x.size(0)
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                out[tile_m] = x[tile_m, :].to(torch.float32).sum(-1)
            return out

        for dtype, vector in ((torch.float16, 8), (torch.float32, 4)):
            with self.subTest(dtype=dtype):
                kf = self._bind(
                    row_sum, torch.randn(1024, 128, device=DEVICE, dtype=dtype)
                ).config_spec.reduction_kernel_fact
                assert kf is not None
                self.assertEqual(
                    [width for _graph, _tile, width, _fed in kf.load_vectors],
                    [vector],
                )

    def test_a_view_of_a_fresh_allocation_counts_its_offset(self) -> None:
        # A wrapper-allocated buffer read through a view 8 bytes into each row
        # is not 16-byte aligned (a vector of 1); 16 bytes in, it is (8).
        def view_sum_at_4(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            buf = torch.empty([m, n + 8], device=x.device, dtype=x.dtype)
            view = buf[:, 4 : 4 + n]
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                view[tile_m, :] = x[tile_m, :]
            hl.barrier()
            for tile_m in hl.tile(m):
                out[tile_m] = view[tile_m, :].to(torch.float32).sum(-1)
            return out

        def view_sum_at_8(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            buf = torch.empty([m, n + 8], device=x.device, dtype=x.dtype)
            view = buf[:, 8 : 8 + n]
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                view[tile_m, :] = x[tile_m, :]
            hl.barrier()
            for tile_m in hl.tile(m):
                out[tile_m] = view[tile_m, :].to(torch.float32).sum(-1)
            return out

        x = torch.randn(1024, 128, device=DEVICE, dtype=HALF_DTYPE)
        for body, vector in ((view_sum_at_4, 1), (view_sum_at_8, 8)):
            with self.subTest(view=body.__name__):
                kf = self._bind(body, x).config_spec.reduction_kernel_fact
                assert kf is not None
                self.assertEqual(
                    [width for _graph, _tile, width, _fed in kf.load_vectors],
                    [8, vector],
                )

    def test_a_0d_extra_mask_keeps_vectors(self) -> None:
        # A 0-d mask is the same for the whole row: the load keeps its vector.
        def flag_masked_sum(x: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                on = flags[0] > 0
                acc = hl.zeros([tile_m], dtype=torch.float32)
                for tile_n in hl.tile(n, block_size=128):
                    v = hl.load(x, [tile_m, tile_n], extra_mask=on)
                    acc = acc + v.to(torch.float32).sum(-1)
                out[tile_m] = acc
            return out

        self.assertPacks(
            self._bind(
                flag_masked_sum,
                torch.randn(1024, 256, device=DEVICE, dtype=HALF_DTYPE),
                torch.ones(4, device=DEVICE, dtype=torch.int32),
            ),
            [4],
        )

    def test_readers_come_from_the_reductions_own_graph(self) -> None:
        # The root's sum reads only broadcasts (x by row, w by column), so it has
        # no load that reads its segments; the sum in the inner loop has one,
        # but in another graph. The seed keeps one row.
        def broadcast_and_inner_sum(
            x: torch.Tensor, w: torch.Tensor, y: torch.Tensor
        ) -> torch.Tensor:
            m = x.size(0)
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                acc = (x[tile_m][:, None] + w[None, :]).to(torch.float32).sum(-1)
                for _tile_k in hl.tile(4, block_size=1):
                    acc = acc + y[tile_m, :].to(torch.float32).sum(-1)
                out[tile_m] = acc
            return out

        bound = self._bind(
            broadcast_and_inner_sum,
            torch.randn(1024, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(128, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(1024, 128, device=DEVICE, dtype=HALF_DTYPE),
        )
        self.assertUnchanged(bound)
        self.assertEqual(
            _reduction_seed(bound, HOPPER_HARDWARE, 132, pack=False), ([1], 4)
        )

    def test_an_axis_bounding_an_inner_tile_does_not_grow(self) -> None:
        # tile_m bounds the inner hl.tile(tile_m.begin, tile_m.end): growing it
        # would also grow that tile, which the bounds cannot see, so the row
        # sum keeps its one-row tile.
        def bounded_rows_sum(
            x: torch.Tensor, y: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m = x.size(0)
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            out2 = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                out[tile_m] = x[tile_m, :].to(torch.float32).sum(-1)
                for tile_i in hl.tile(tile_m.begin, tile_m.end):
                    out2[tile_i] = y[tile_i].to(torch.float32) * 2
            return out, out2

        bound = self._bind(
            bounded_rows_sum,
            torch.randn(1024, 128, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(1024, device=DEVICE, dtype=HALF_DTYPE),
        )
        for hardware, num_sm in self.TARGETS:
            with self.subTest(hardware=hardware.compute_capability):
                self.assertEqual(_reduction_seed(bound, hardware, num_sm), ([1, 1], 4))
                self.assertEqual(
                    _reduction_seed(bound, hardware, num_sm, pack=False),
                    ([1, 1], 4),
                )

    def test_symbolic_slice_bounds_keep_their_tile(self) -> None:
        # A dynamic row read from column 8 has the extent n - 8, an expression
        # Triton does not specialize (its hint, 256, is a multiple of 16; the
        # rows are 272 apart). A slice stop that is a launch argument (:k) may
        # be clamped. Both read 1 element a lane and keep their tile.
        def from_column_8(x: torch.Tensor) -> torch.Tensor:
            m = x.size(0)
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                out[tile_m] = x[tile_m, 8:].to(torch.float32).sum(-1)
            return out

        def up_to_k(x: torch.Tensor, k: int) -> torch.Tensor:
            m = x.size(0)
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                out[tile_m] = x[tile_m, :k].to(torch.float32).sum(-1)
            return out

        half = functools.partial(torch.randn, device=DEVICE, dtype=HALF_DTYPE)
        for name, bound in (
            (
                "expression extent",
                helion.kernel(
                    from_column_8, backend="triton", static_shapes=False
                ).bind((half(1024, 272)[:, :264],)),
            ),
            ("symbolic stop", self._bind(up_to_k, half(1024, 256), 128)),
        ):
            with self.subTest(case=name):
                kf = bound.config_spec.reduction_kernel_fact
                assert kf is not None
                self.assertEqual(
                    [width for _graph, _tile, width, _fed in kf.load_vectors], [1]
                )
                self.assertUnchanged(bound)

    def test_dynamic_shapes_count_the_full_row(self) -> None:
        # With dynamic shapes the row is still a 96-element (128 padded)
        # segment: four rows, as with static shapes.
        self.assertPacks(self._rms_norm(2048, 96, static_shapes=False), [4])

    def test_stride_read_leaves_the_shape_env_alone(self) -> None:
        # A dynamic-shape kernel that specializes its strides: x.stride(0) is a
        # product of size symbols, and evaluating it to an int at bind would add
        # a guard and replace those symbols. The vector analysis reads such a
        # stride by its hint, so bind leaves the shape env as it does without it.
        def row_sums(x: torch.Tensor) -> torch.Tensor:
            hl.specialize(x.stride())
            m, n, _ = x.shape
            out = torch.empty([m, n], device=x.device, dtype=torch.float32)
            for tile_m, tile_n in hl.tile([m, n]):
                out[tile_m, tile_n] = x[tile_m, tile_n, :].to(torch.float32).sum(-1)
            return out

        x = torch.randn(64, 8, 128, device=DEVICE, dtype=HALF_DTYPE)
        states = []
        for analyzed in (True, False):
            with ExitStack() as stack:
                if not analyzed:
                    stack.enter_context(
                        patch(
                            "helion._compiler.device_ir_analysis._load_vector_elements",
                            return_value=1,
                        )
                    )
                bound = helion.kernel(
                    row_sums, backend="triton", static_shapes=False
                ).bind((x,))
            shape_env = bound.env.shape_env
            states.append((len(shape_env.guards), dict(shape_env.replacements)))
        self.assertEqual(states[0], states[1])

    @skipIfNotCUDA()
    def test_packed_rows_get_a_warp_each_in_ttgir(self) -> None:
        # The packing rule rests on Triton's layout: with the reduced axis
        # contiguous and covered by 32 lanes of one vector, four rows over four
        # warps give each row its own warp. Compile the packed seed and the
        # one-row seed and read the reduction operand's warpsPerCTA, so a
        # Triton release that hands out warps another way fails here.
        # Imported here: the module also runs where Triton is not installed.
        from triton.runtime.jit import JITFunction

        sum_kernel = import_example("sum").sum_kernel
        x = torch.randn(1024, 128, device=DEVICE, dtype=torch.float16)
        warps = {}
        for pack in (True, False):
            bound = helion.kernel(sum_kernel.fn, backend="triton").bind((x,))
            block_sizes, num_warps = _reduction_seed(
                bound, HOPPER_HARDWARE, 132, pack=pack
            )
            fn = bound.compile_config(
                helion.Config(block_sizes=block_sizes, num_warps=num_warps)
            )
            torch.testing.assert_close(fn(x), x.sum(-1), rtol=1e-2, atol=1e-1)
            jit = next(v for v in fn.__globals__.values() if isinstance(v, JITFunction))
            (compiled,) = jit.device_caches[x.device.index][0].values()
            ttgir = compiled.asm["ttgir"]
            layouts = dict(
                re.findall(
                    r"^(#\w+) = #ttg\.blocked<\{.*?warpsPerCTA = \[([^\]]*)\]",
                    ttgir,
                    re.MULTILINE,
                )
            )
            (operand,) = re.findall(
                r'"tt\.reduce"\(.*?\}\) : \(tensor<[^>]*?, (#\w+)>\)', ttgir, re.DOTALL
            )
            warps[pack] = (block_sizes, layouts[operand])
        self.assertEqual(warps[True], ([4], "4, 1"))
        self.assertEqual(warps[False], ([1], "1, 4"))


class TestTritonReductionHeuristicUnit(TestCase):
    """Triton reduction heuristic: sizes a unified live candidate,
    chooses warps from lane-parallel reduction width, seeds faithful per-slot load
    eviction, and preserves persistent sentinels through flatten/unflatten.
    """

    def _reduction_spec(
        self,
        *,
        reduction_size_hint: int,
        itemsize: int = 4,
        row_reread: bool = False,
    ) -> ConfigSpec:
        spec = ConfigSpec(backend=TritonBackend())
        spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=1024))
        spec.reduction_loops.append(
            ReductionLoopSpec(block_id=1, size_hint=reduction_size_hint)
        )
        desc = ReductionDescriptor(
            category=ReductionCategory.FULL_SLICE,
            block_id=1,
            graph_id=0,
            size_hint=reduction_size_hint,
            input_load_itemsize=itemsize,
            row_reread=row_reread,
        )
        spec.reduction_kernel_fact = ReductionKernelFact(
            reductions=(desc,),
            live_tile_steps=(
                (
                    LiveTile((0, 1), (None, None), itemsize, "other"),
                    LiveTile((0,), (None,), itemsize, "carry"),
                ),
            ),
            grid_axis_block_ids=(0,),
        )
        return spec

    def _reduction_env(self, spec: ConfigSpec) -> MagicMock:
        from types import SimpleNamespace

        env = MagicMock()
        env.backend_name = "triton"
        env.config_spec = spec
        env.device = DEVICE
        # Primary selection requires concrete sizes for reduction axes.
        sizes = {d.block_id: d.size_hint for d in spec.reduction_kernel_fact.reductions}
        env.block_sizes.__getitem__.side_effect = lambda bid: SimpleNamespace(
            size=sizes[bid] if bid in sizes else MagicMock()
        )
        return env

    def test_seed_is_persistent_with_reduction_warps(self) -> None:
        # The unified allocator may batch rows when live bytes and launch supply
        # permit it. The reduction remains persistent and its 1024-wide lane work
        # drafts four warps, then climbs to eight under the spill limit.
        env = self._reduction_env(self._reduction_spec(reduction_size_hint=1024))
        # The mock env has no real GPU device, so patch hardware info / SM count (this
        # heuristic only fires on GPU in production and the SM count is irrelevant here).
        with (
            patch("helion._hardware.get_hardware_info", return_value=HOPPER_HARDWARE),
            patch("helion.runtime.get_num_sm", return_value=132),
        ):
            seed = TritonReductionHeuristic.get_seed_config(env, MagicMock())
        self.assertEqual(len(seed.config["block_sizes"]), 1)
        self.assertGreaterEqual(seed.config["block_sizes"][0], 1)
        self.assertEqual(seed.config["reduction_loops"], [None])
        self.assertEqual(seed.config["num_warps"], 8)
        self.assertEqual(seed.config["num_stages"], 1)

    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler heuristics are not collected in ref eager mode")
    def test_lone_row_axis_packs_rows_until_the_grid_would_starve(self) -> None:
        @helion.kernel(backend="triton")
        def softmax(x: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty_like(x)
            for tile_m in hl.tile(m):
                row = x[tile_m, :]
                exp = torch.exp(row - torch.amax(row, dim=-1, keepdim=True))
                out[tile_m, :] = exp / torch.sum(exp, dim=-1, keepdim=True)
            return out

        def row_block(bound: BoundKernel, num_sm: int) -> int:
            with (
                patch(
                    "helion._hardware.get_hardware_info", return_value=HOPPER_HARDWARE
                ),
                patch("helion.runtime.get_num_sm", return_value=num_sm),
            ):
                seed = TritonReductionHeuristic.get_seed_config(
                    bound.env, bound.host_function.device_ir
                )
            return seed.config["block_sizes"][0]

        def bind(m: int, n: int) -> BoundKernel:
            return softmax.bind((torch.empty(m, n, device=DEVICE, dtype=HALF_DTYPE),))

        wide_m = bind(4096, 1024)
        self.assertEqual(row_block(wide_m, 114), 4)
        self.assertEqual(row_block(wide_m, 132), 2)
        self.assertEqual(row_block(bind(512, 1024), 114), 1)
        self.assertEqual(row_block(bind(4096, 8192), 114), 1)

    def test_user_tile_seed_respects_register_block_size_cap(self) -> None:
        spec = ConfigSpec(backend=TritonBackend())
        spec.block_sizes.append(
            BlockSizeSpec(
                block_id=0,
                size_hint=4096,
                min_size=32,
                max_size=512,
            )
        )
        spec.block_sizes.append(BlockSizeSpec(block_id=1, size_hint=4))
        desc = ReductionDescriptor(
            category=ReductionCategory.USER_TILE,
            block_id=0,
            graph_id=0,
            size_hint=4096,
            input_load_itemsize=4,
            row_reread=True,
        )
        spec.reduction_kernel_fact = ReductionKernelFact(
            reductions=(desc,),
            live_tile_steps=(
                (
                    LiveTile((1, 0), (None, None), 4, "load"),
                    LiveTile((1,), (None,), 4, "carry"),
                ),
            ),
            grid_axis_block_ids=(1,),
        )
        env = self._reduction_env(spec)
        with (
            patch("helion._hardware.get_hardware_info", return_value=HOPPER_HARDWARE),
            patch("helion.runtime.get_num_sm", return_value=132),
        ):
            seed = TritonReductionHeuristic.get_seed_config(env, MagicMock())
        self.assertEqual(seed.config["block_sizes"], [512, 4])

    def test_warp_selection_descends_when_resident_warps_are_retained(
        self,
    ) -> None:
        self.assertEqual(
            self._choose_warps_with_model(
                width=8192,
                peak_live_bytes=8 * 1024,
                warp_scores={1: 8.0, 2: 16.0, 4: 32.0, 16: 32.0},
            ),
            4,
        )

    def test_warp_selection_keeps_draft_when_launch_caps_lower_rungs(
        self,
    ) -> None:
        self.assertEqual(
            self._choose_warps_with_model(
                width=2048,
                peak_live_bytes=8 * 1024,
                warp_scores={1: 1.0, 2: 2.0, 4: 4.0, 8: 8.0},
            ),
            8,
        )

    def test_light_warp_selection_preserves_full_draft_score(self) -> None:
        self.assertEqual(
            self._choose_warps_with_model(
                width=2048,
                peak_live_bytes=4 * 1024,
                warp_scores={1: 8.0, 2: 16.0, 4: 32.0, 8: 64.0},
            ),
            8,
        )

    def test_high_warp_selection_uses_calibrated_residency(self) -> None:
        scores = {1: 2.0, 2: 4.0, 4: 8.0, 8: 16.0, 16: 32.0}
        self.assertEqual(
            self._choose_warps_with_model(
                width=8192,
                peak_live_bytes=64 * 1024,
                warp_scores=scores,
                calibrated_scores={**scores, 8: 32.0},
            ),
            8,
        )

    def test_high_spill_disables_calibrated_residency(self) -> None:
        scores = {1: 2.0, 2: 4.0, 4: 8.0, 8: 16.0, 16: 32.0}
        self.assertEqual(
            self._choose_warps_with_model(
                width=8192,
                peak_live_bytes=64 * 1024,
                warp_scores=scores,
                calibrated_scores={**scores, 8: 32.0},
                spill_pressures={8: 0.51},
            ),
            16,
        )

    def _choose_warps_with_model(
        self,
        *,
        width: int,
        peak_live_bytes: int,
        warp_scores: dict[int, float],
        calibrated_scores: dict[int, float] | None = None,
        spill_pressures: dict[int, float] | None = None,
    ) -> int:
        candidate = MagicMock(reduction_widths=((1, width),))
        pd = MagicMock(size_hint=width)
        calibrated_scores = calibrated_scores or warp_scores
        spill_pressures = spill_pressures or {}

        def score(resources: MagicMock, **kwargs: float) -> float:
            scores = (
                calibrated_scores
                if kwargs.get("register_estimate_scale", 1.0) < 1.0
                else warp_scores
            )
            return scores[resources.num_warps]

        with (
            patch.object(
                TritonReductionHeuristic,
                "_reduction_resources",
                side_effect=lambda _env, _candidate, warps, _num_sm: MagicMock(
                    num_warps=warps,
                    peak_live_bytes=peak_live_bytes,
                ),
            ),
            patch.object(
                TritonReductionHeuristic,
                "_reduction_spill_pressure",
                side_effect=lambda resources: spill_pressures.get(
                    resources.num_warps, 0.25
                ),
            ),
            patch.object(
                TritonReductionHeuristic,
                "_reduction_effective_warp_score",
                side_effect=score,
            ),
        ):
            return TritonReductionHeuristic._choose_reduction_num_warps(
                MagicMock(), candidate, pd, 132
            )

    def test_persistent_seed_round_trips_through_config_generation(self) -> None:
        # reduction_loops=[None] (persistent) MUST survive flatten/unflatten. For
        # a wide reduction (size_hint 32000) a sentinel < size_hint would decode
        # back to the SLOW looped family this heuristic exists to avoid; the
        # config_spec fix encodes None as the fragment's ``high`` (>= size_hint).
        # row_reread=True allows the late full-row persistence probe, so there
        # is a [None] sentinel to round-trip.
        from helion.autotuner.config_generation import ConfigGeneration

        spec = self._reduction_spec(reduction_size_hint=32000, row_reread=True)
        env = self._reduction_env(spec)
        # The mock env has no real GPU device, so patch hardware info / SM count (this
        # heuristic only fires on GPU in production and the SM count is irrelevant here).
        with (
            patch("helion._hardware.get_hardware_info", return_value=HOPPER_HARDWARE),
            patch("helion.runtime.get_num_sm", return_value=132),
        ):
            seed = TritonReductionHeuristic.get_seed_config(env, MagicMock())
        spec.compiler_seed_configs = [seed]
        pairs = ConfigGeneration(spec).seed_flat_config_pairs()
        self.assertEqual(len(pairs), 1)
        _flat, normalized = pairs[0]
        self.assertEqual(normalized.config["reduction_loops"], [None])

    def test_not_eligible_without_single_reduction_tile(self) -> None:
        env = MagicMock()
        # The structural gate runs before the hardware gate, so no hardware mock is needed.
        # No reduction loop -> not a reduction.
        spec = ConfigSpec(backend=TritonBackend())
        spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=1024))
        env.config_spec = spec
        self.assertFalse(TritonReductionHeuristic.is_eligible(env, MagicMock()))
        # A matmul fact disqualifies even a 1-tile/1-reduction shape.
        spec_mm = self._reduction_spec(reduction_size_hint=1024)
        spec_mm.matmul_facts = [MagicMock()]
        env.config_spec = spec_mm
        self.assertFalse(TritonReductionHeuristic.is_eligible(env, MagicMock()))

    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler heuristics are not collected in ref eager mode")
    def test_fires_for_reduction_not_matmul(self) -> None:
        @helion.kernel(backend="triton")
        def row_reduction(x: torch.Tensor) -> torch.Tensor:
            m, _ = x.size()
            out = torch.empty([m], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                row = x[tile_m, :]
                shifted = row - torch.amax(row, dim=-1, keepdim=True)
                out[tile_m] = torch.log(torch.sum(torch.exp(shifted), dim=-1))
            return out

        @helion.kernel(backend="triton")
        def matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = acc.to(x.dtype)
            return out

        red = row_reduction.bind(
            (torch.randn(1024, 1024, device=DEVICE, dtype=HALF_DTYPE),)
        )
        mm = matmul.bind(
            (
                torch.randn(256, 256, device=DEVICE, dtype=HALF_DTYPE),
                torch.randn(256, 256, device=DEVICE, dtype=HALF_DTYPE),
            )
        )
        # Pin a tuned target regardless of the CI runner's GPU. Other architectures route
        # standard reductions to the narrow fallback.
        with (
            patch("helion._hardware.get_hardware_info", return_value=HOPPER_HARDWARE),
            patch("helion.runtime.get_num_sm", return_value=132),
        ):
            self.assertTrue(
                TritonReductionHeuristic.is_eligible(
                    red.env, red.host_function.device_ir
                )
            )
            seed = TritonReductionHeuristic.get_seed_config(
                red.env, red.host_function.device_ir
            )
            # A matmul is not a reduction, so the reduction seed declines even on its own target.
            self.assertFalse(
                TritonReductionHeuristic.is_eligible(mm.env, mm.host_function.device_ir)
            )
        self.assertEqual(len(seed.config["block_sizes"]), 1)
        self.assertGreaterEqual(seed.config["block_sizes"][0], 1)
        self.assertEqual(seed.config["reduction_loops"], [None])

    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler heuristics are not collected in ref eager mode")
    def test_tuned_reduction_and_narrow_fallback_are_disjoint(self) -> None:
        # The unified tuned class owns sm90 and sm100. Other hardware uses the narrow
        # standard-reduction fallback, so exactly one class is eligible.
        @helion.kernel(backend="triton")
        def row_reduction(x: torch.Tensor) -> torch.Tensor:
            m, _ = x.size()
            out = torch.empty([m], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                row = x[tile_m, :]
                shifted = row - torch.amax(row, dim=-1, keepdim=True)
                out[tile_m] = torch.log(torch.sum(torch.exp(shifted), dim=-1))
            return out

        red = row_reduction.bind(
            (torch.randn(1024, 1024, device=DEVICE, dtype=HALF_DTYPE),)
        )
        env, device_ir = red.env, red.host_function.device_ir
        # (hardware, the one class expected to fire).
        cases = [
            (HOPPER_HARDWARE, TritonReductionHeuristic),
            (BLACKWELL_HARDWARE, TritonReductionHeuristic),
            (A10G_HARDWARE, TritonNarrowReductionHeuristic),
            (RTX5080_HARDWARE, TritonNarrowReductionHeuristic),
        ]
        tracks = [
            TritonReductionHeuristic,
            TritonNarrowReductionHeuristic,
        ]
        for hardware, expected in cases:
            with (
                patch("helion._hardware.get_hardware_info", return_value=hardware),
                patch("helion.runtime.get_num_sm", return_value=132),
            ):
                eligible = [t for t in tracks if t.is_eligible(env, device_ir)]
                self.assertEqual(
                    eligible,
                    [expected],
                    f"{hardware.compute_capability}: expected only {expected.__name__}",
                )
                # The eligible class always yields a real Config (never None-for-deferral).
                seed = expected.get_seed_config(env, device_ir)
                self.assertIsNotNone(seed)
                self.assertEqual(len(seed.config["block_sizes"]), 1)
                self.assertGreaterEqual(seed.config["block_sizes"][0], 1)
                # Only the tuned track becomes the autotune-off default. The
                # narrow fallback is never promoted, on any arch.
                self.assertIs(
                    expected.should_promote(env),
                    expected is TritonReductionHeuristic,
                )

    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler heuristics are not collected in ref eager mode")
    def test_user_tiled_reduction_seeds_off_target_without_promotion(self) -> None:
        # The narrow fallback claims only standard reductions, so the tuned class also seeds
        # a user-tiled reduction on other CUDA arches. It promotes only on its tuned targets.
        def two_pass_softmax(x: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty_like(x)
            block_m = hl.register_block_size(m)
            block_n = hl.register_block_size(n)
            for tile_m in hl.tile(m, block_size=block_m):
                mi = hl.full([tile_m], float("-inf"), dtype=torch.float32)
                di = hl.zeros([tile_m], dtype=torch.float32)
                for tile_n in hl.tile(n, block_size=block_n):
                    values = x[tile_m, tile_n]
                    mi_next = torch.maximum(mi, torch.amax(values, dim=1))
                    di = di * torch.exp(mi - mi_next) + torch.exp(
                        values - mi_next[:, None]
                    ).sum(dim=1)
                    mi = mi_next
                for tile_n in hl.tile(n, block_size=block_n):
                    values = x[tile_m, tile_n]
                    out[tile_m, tile_n] = torch.exp(values - mi[:, None]) / di[:, None]
            return out

        x = torch.randn(256, 8192, device=DEVICE, dtype=HALF_DTYPE)
        # (hardware, the seed becomes the autotune-off default).
        cases = [
            (HOPPER_HARDWARE, True),
            (RTX5080_HARDWARE, False),
            (A100_HARDWARE, False),
        ]
        for hardware, promoted in cases:
            with (
                self.subTest(arch=hardware.compute_capability),
                patch("helion._hardware.get_hardware_info", return_value=hardware),
                patch("helion.runtime.get_num_sm", return_value=132),
            ):
                bound = helion.kernel(two_pass_softmax, backend="triton").bind((x,))
                env, device_ir = bound.env, bound.host_function.device_ir
                spec = bound.config_spec
                self.assertFalse(
                    TritonNarrowReductionHeuristic.is_eligible(env, device_ir)
                )
                self.assertEqual(spec.autotuner_heuristics, ["triton_reduction"])
                self.assertEqual(len(spec.compiler_seed_configs), 1)
                seed = spec.compiler_seed_configs[0]
                # One row per program; the column tile covers the whole row.
                self.assertEqual(seed.config["block_sizes"], [1, 8192])
                self.assertEqual(seed.config["num_warps"], 16)
                self.assertIs(TritonReductionHeuristic.should_promote(env), promoted)
                self.assertIs(
                    spec.default_config() != spec.autotune_reference_config(),
                    promoted,
                )
        # ROCm gets no seed: the occupancy model counts 32-lane warps against CUDA limits.
        with patch("helion._hardware.get_hardware_info", return_value=MI350_HARDWARE):
            spec = (
                helion.kernel(two_pass_softmax, backend="triton").bind((x,)).config_spec
            )
            self.assertNotIn("triton_reduction", spec.autotuner_heuristics)
            self.assertEqual(spec.compiler_seed_configs, [])

    def test_occupancy_limits_follow_compute_capability(self) -> None:
        # Consumer arches hold fewer resident threads and CTAs per SM than sm90/sm100.
        env = MagicMock()
        env.device = "cuda"
        for hardware, limits in (
            (HOPPER_HARDWARE, (2048, 32)),
            (BLACKWELL_HARDWARE, (2048, 32)),
            (A100_HARDWARE, (2048, 32)),
            (A10G_HARDWARE, (1536, 16)),
            (RTX5080_HARDWARE, (1536, 24)),
        ):
            with (
                self.subTest(arch=hardware.compute_capability),
                patch("helion._hardware.get_hardware_info", return_value=hardware),
            ):
                self.assertEqual(
                    TritonReductionHeuristic.occupancy_limits_for(env), limits
                )


_FP8_SKINNY_M_SEED_BLOCK_SIZES = [1, 256]
_FP8_SKINNY_M_SEED_NUM_THREADS = [0, 32]
_FP8_SKINNY_M_SEED_VECTOR_WIDTHS = [4, 8]


@onlyBackends(["cute"])
class TestCuteFp8GemmSkinnyMHeuristic(TestCase):
    """Skinny-M FP8 GEMM heuristic: fires only for a single FP8 matmul with
    static M <= 16 and seeds the [1, 256] / nt=[0, 32] / vec=[4, 8] config that
    the full autotune converges to for the decode / small-batch regime.
    """

    def _make_cute_env(self) -> MagicMock:
        spec = ConfigSpec(backend=CuteBackend())
        for block_id in (0, 1):
            spec.block_sizes.append(BlockSizeSpec(block_id=block_id, size_hint=4096))
            spec.num_threads.append(NumThreadsSpec(block_id=block_id, size_hint=4096))
            spec.cute_vector_widths.append(
                CuteVectorWidthSpec(block_id=block_id, size_hint=4096)
            )
        env = MagicMock()
        env.backend_name = "cute"
        env.backend = CuteBackend()
        env.config_spec = spec
        env.device = DEVICE
        env.settings = Settings()
        return env

    def _matmul_fact(
        self,
        *,
        static_m: int = 1,
        static_n: int = 4096,
        static_k: int = 4096,
        lhs_dtype: torch.dtype = torch.float8_e4m3fn,
        rhs_dtype: torch.dtype = torch.float8_e4m3fn,
    ) -> MatmulFact:
        return MatmulFact(
            lhs_ndim=2,
            rhs_ndim=2,
            m_block_id=None,
            n_block_id=0,
            k_block_id=1,
            static_m=static_m,
            static_n=static_n,
            static_k=static_k,
            lhs_dtype=lhs_dtype,
            rhs_dtype=rhs_dtype,
        )

    def test_eligibility_cases(self) -> None:
        # (name, facts, expected_eligible)
        cases = (
            ("m1_fp8", [self._matmul_fact(static_m=1)], True),
            ("m16_fp8", [self._matmul_fact(static_m=16)], True),
            ("e5m2_fp8", [self._matmul_fact(lhs_dtype=torch.float8_e5m2)], True),
            ("m17_too_large", [self._matmul_fact(static_m=17)], False),
            ("m1024_gemm", [self._matmul_fact(static_m=1024)], False),
            (
                "bf16_not_fp8",
                [self._matmul_fact(lhs_dtype=torch.bfloat16, rhs_dtype=torch.bfloat16)],
                False,
            ),
            ("mixed_fp8_bf16", [self._matmul_fact(rhs_dtype=torch.bfloat16)], False),
            ("dynamic_m", [self._matmul_fact(static_m=None)], False),
            ("no_matmul", [], False),
            ("two_matmuls", [self._matmul_fact(), self._matmul_fact()], False),
        )
        for name, case_facts, expected in cases:
            env = self._make_cute_env()
            env.config_spec.matmul_facts.extend(case_facts)
            with self.subTest(name=name):
                self.assertEqual(
                    CuteFp8GemmSkinnyMHeuristic.is_eligible(env, MagicMock()),
                    expected,
                )

    def test_seed_config_contents(self) -> None:
        env = self._make_cute_env()
        env.config_spec.matmul_facts.append(self._matmul_fact(static_m=1))
        seed = CuteFp8GemmSkinnyMHeuristic.get_seed_config(env, MagicMock())
        assert seed is not None
        self.assertEqual(seed.config["block_sizes"], _FP8_SKINNY_M_SEED_BLOCK_SIZES)
        self.assertEqual(seed.config["num_threads"], _FP8_SKINNY_M_SEED_NUM_THREADS)
        self.assertEqual(
            seed.config["cute_vector_widths"], _FP8_SKINNY_M_SEED_VECTOR_WIDTHS
        )

    def test_seed_follows_axis_ids_in_each_config_sequence(self) -> None:
        fact = self._matmul_fact()
        for layout in (fact, fact._replace(m_block_id=0, n_block_id=1, k_block_id=2)):
            with self.subTest(fact=layout):
                env = self._make_cute_env()
                spec = env.config_spec
                spec.matmul_facts.append(layout)
                spec.block_sizes.reverse()
                spec.cute_vector_widths.reverse()
                seed = CuteFp8GemmSkinnyMHeuristic.get_seed_config(env, MagicMock())
                assert seed is not None
                self.assertEqual(seed.block_sizes, [256, 1])
                self.assertEqual(seed.config["num_threads"], [0, 32])
                self.assertEqual(seed.config["cute_vector_widths"], [8, 4])

    def test_seed_skips_unsupported_axis_layouts(self) -> None:
        fact = self._matmul_fact()
        for unsupported in (
            fact._replace(n_block_id=None),
            fact._replace(k_block_id=None),
            fact._replace(k_block_id=0),
            fact._replace(k_block_id=2),
        ):
            with self.subTest(fact=unsupported):
                env = self._make_cute_env()
                env.config_spec.matmul_facts.append(unsupported)
                self.assertFalse(
                    CuteFp8GemmSkinnyMHeuristic.is_eligible(env, MagicMock())
                )
                self.assertIsNone(
                    CuteFp8GemmSkinnyMHeuristic.get_seed_config(env, MagicMock())
                )

    @onlyBackends(["cute"])
    @skipIfRefEager("Compiler seed configs are not generated in ref eager mode")
    def test_seed_in_initial_population_for_skinny_m(self) -> None:
        @helion.kernel(backend="cute", static_shapes=True)
        def fp8_gemm_skinny_m(
            x: torch.Tensor,
            y: torch.Tensor,
            scale_a: torch.Tensor,
            scale_b: torch.Tensor,
            reverse: hl.constexpr,
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            if reverse:
                block_k = hl.register_block_size(k)
                block_n = hl.register_block_size(n)
            else:
                block_n = hl.register_block_size(n)
                block_k = hl.register_block_size(k)
            out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
            for tile_n in hl.tile(n, block_size=block_n):
                acc = hl.zeros([m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k, block_size=block_k):
                    acc = hl.dot(x[:, tile_k], y[tile_k, tile_n], acc=acc)
                acc = acc * scale_a[:, tile_n] * scale_b[tile_n]
                out[:, tile_n] = acc.to(torch.bfloat16)
            return out

        k, n = 4096, 4096
        y = torch.randn([k, n], device=DEVICE, dtype=torch.float32).to(
            torch.float8_e4m3fn
        )
        scale_b = torch.ones([n], device=DEVICE)

        for m, reverse in itertools.product((1, 16), (False, True)):
            x = torch.randn([m, k], device=DEVICE, dtype=torch.float32).to(
                torch.float8_e4m3fn
            )
            scale_a = torch.ones([m, n], device=DEVICE)
            with self.subTest(m=m, reverse=reverse), patch_cute_mma_support():
                bound = fp8_gemm_skinny_m.bind((x, y, scale_a, scale_b, reverse))
                device_ir = bound.host_function.device_ir
                self.assertTrue(
                    CuteFp8GemmSkinnyMHeuristic.is_eligible(bound.env, device_ir)
                )
                self.assertIn(
                    CuteFp8GemmSkinnyMHeuristic.name,
                    bound.config_spec.autotuner_heuristics,
                )
                seed = CuteFp8GemmSkinnyMHeuristic.get_seed_config(bound.env, device_ir)
                assert seed is not None
                expected = [256, 1] if reverse else _FP8_SKINNY_M_SEED_BLOCK_SIZES
                self.assertEqual(seed.block_sizes, expected)
                self.assertIn(
                    expected,
                    [
                        config.block_sizes
                        for config in bound.config_spec.compiler_seed_configs
                    ],
                )
                n_id, k_id = (1, 0) if reverse else (0, 1)
                spec = bound.config_spec
                self.assertEqual(len(seed.num_threads), len(spec.num_threads))
                self.assertEqual(
                    len(seed.config["cute_vector_widths"]), len(spec.cute_vector_widths)
                )
                self.assertEqual(
                    spec.num_threads.config_get(seed.num_threads, k_id), 32
                )
                self.assertEqual(
                    spec.cute_vector_widths.config_get(
                        seed.config["cute_vector_widths"], n_id
                    ),
                    4,
                )


@onlyBackends(["cute"])
class TestCuteTcgen05ClusterM2Heuristic(TestCase):
    # Structural-coverage enumeration keeps a few of these tests above the
    # suite's default 60s per-test timeout on slower CI runners, which kills
    # the xdist worker mid-test. Give them modest headroom.
    pytestmark = pytest.mark.timeout(120)

    def _assert_cute_tcgen05_cluster_m2_seeded(
        self,
        configs: list[helion.Config],
        *,
        expected_block_k: int,
        expected_indexing_length: int,
    ) -> dict[str, object]:
        seeded = [
            config.config
            for config in configs
            if config.config["tcgen05_cluster_m"] == 2
            and config.config.get("tcgen05_cta_group", "auto") == "auto"
        ]
        # FFI-eligible shapes have both DEFAULT-layout and direct-entry seeds.
        # Callers decide whether both are expected in the supplied population;
        # every automatic cluster_m=2 seed must match a legacy validated tile
        # envelopes: the canonical 256x256 tile, the M-paired block_m=512 tile
        # (two 256-row subtiles sharing B; baseline ab=2 at the expected K
        # step, or its 64-wide deep ring: ab=3 next to a four-deep C ring),
        # or the deep-staged bk=64 ab=6 pipeline, which the direct-entry seed
        # runs where K takes 64-deep tiles (it then counts as canonical, and
        # can be the first canonical seed returned). At least one
        # canonical-envelope seed must be present. Explicit paired-CTA seeds
        # have independent geometry and allocation checks below.
        self.assertGreaterEqual(len(seeded), 1)
        canonical: list[dict[str, object]] = []
        for seed in seeded:
            block_sizes = seed["block_sizes"][:3]
            if block_sizes[0] == 2 * TCGEN05_TWO_CTA_BLOCK_M:
                if block_sizes[2] == 64 and expected_block_k != 64:
                    self.assertEqual(
                        block_sizes,
                        [2 * TCGEN05_TWO_CTA_BLOCK_M, TCGEN05_TWO_CTA_BLOCK_N, 64],
                    )
                    self.assertIn(
                        (seed["tcgen05_ab_stages"], seed["tcgen05_c_stages"]),
                        {(3, 4), (4, 2)},
                    )
                    continue
                self.assertEqual(
                    block_sizes,
                    [
                        2 * TCGEN05_TWO_CTA_BLOCK_M,
                        TCGEN05_TWO_CTA_BLOCK_N,
                        expected_block_k,
                    ],
                )
                self.assertEqual(seed["tcgen05_ab_stages"], 2)
            elif seed.get("tcgen05_ab_stages") == 6:
                self.assertEqual(
                    block_sizes,
                    [TCGEN05_TWO_CTA_BLOCK_M, TCGEN05_TWO_CTA_BLOCK_N, 64],
                )
                if seed.get(TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY) is True:
                    # The direct-entry seed's deep pipeline (bk=64, ab=6) is
                    # its canonical envelope wherever K takes 64-deep tiles.
                    self.assertEqual(seed["tcgen05_c_stages"], 2)
                    canonical.append(seed)
            else:
                self.assertEqual(
                    block_sizes,
                    [
                        TCGEN05_TWO_CTA_BLOCK_M,
                        TCGEN05_TWO_CTA_BLOCK_N,
                        expected_block_k,
                    ],
                )
                canonical.append(seed)
            self.assertEqual(
                seed["indexing"],
                ["tensor_descriptor"] * expected_indexing_length,
            )
            self.assertEqual(seed["pid_type"], "persistent_interleaved")
            self.assertEqual(seed["tcgen05_num_epi_warps"], 4)
        self.assertGreaterEqual(len(canonical), 1)
        return canonical[0]

    def _assert_cute_tcgen05_edge_k_tail_seed_overrides(
        self,
        config: dict[str, object],
        *,
        expected_l2_grouping: int = TCGEN05_TWO_CTA_EDGE_K_TAIL_L2_GROUPING,
        expected_l2_swizzle_size: int = TCGEN05_TWO_CTA_EDGE_K_TAIL_L2_SWIZZLE_SIZE,
    ) -> None:
        self.assertEqual(
            config["tcgen05_ab_stages"],
            TCGEN05_TWO_CTA_EDGE_K_TAIL_AB_STAGES,
        )
        self.assertEqual(
            config["tcgen05_acc_stages"],
            TCGEN05_TWO_CTA_EDGE_K_TAIL_ACC_STAGES,
        )
        self.assertEqual(
            config["tcgen05_c_stages"],
            TCGEN05_TWO_CTA_EDGE_K_TAIL_C_STAGES,
        )
        self.assertEqual(
            config["l2_groupings"],
            [expected_l2_grouping],
        )
        self.assertEqual(
            config["tcgen05_l2_swizzle_size"],
            expected_l2_swizzle_size,
        )
        self.assertEqual(
            config[TCGEN05_ACC_WAIT_PLACEMENT_CONFIG_KEY],
            TCGEN05_ACC_WAIT_PLACEMENT_BEFORE_SUBTILE_LOOP,
        )
        self.assertEqual(
            config[TCGEN05_C_ACQUIRE_PLACEMENT_CONFIG_KEY],
            TCGEN05_C_ACQUIRE_PLACEMENT_FIRST_IN_LOOP,
        )

    def _expected_clc_aux_tma_range_knobs(
        self, spec: ConfigSpec
    ) -> tuple[list[bool | None], list[bool | None], list[bool | None]]:
        self.assertEqual(len(spec.matmul_facts), 1)
        k_block_id = spec.matmul_facts[0].k_block_id
        assert k_block_id is not None
        k_range_index = spec.range_flattens.block_id_to_index(k_block_id)
        self.assertEqual(
            k_range_index,
            spec.range_multi_buffers.block_id_to_index(k_block_id),
        )
        self.assertEqual(
            k_range_index,
            spec.range_warp_specialize.block_id_to_index(k_block_id),
        )
        range_flattens: list[bool | None] = [None for _ in spec.range_flattens]
        range_multi_buffers: list[bool | None] = [
            None for _ in spec.range_multi_buffers
        ]
        range_warp_specializes: list[bool | None] = [
            None for _ in spec.range_warp_specialize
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

    @onlyBackends(["cute"])
    def test_cute_tcgen05_cluster_m2_seed_heuristic(self) -> None:
        kernel = fresh(cute_matmul_mma)

        args = (
            torch.empty([4096, 4096], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([4096, 4096], device=DEVICE, dtype=HALF_DTYPE),
        )
        with patch_cute_mma_support():
            bound = kernel.bind(args)

            heuristic = CuteTcgen05ClusterM2Heuristic
            self.assertIn(
                CuteTcgen05ClusterM2Heuristic.name,
                bound.config_spec.autotuner_heuristics,
            )
            self.assertTrue(
                heuristic.is_eligible(bound.env, bound.host_function.device_ir)
            )
            seed_config = heuristic.get_seed_config(
                bound.env, bound.host_function.device_ir
            )
            assert seed_config is not None
            self._assert_cute_tcgen05_cluster_m2_seeded(
                [seed_config],
                expected_block_k=128,
                expected_indexing_length=3,
            )
            self.assertEqual(
                seed_config.config["l2_groupings"], [TCGEN05_TWO_CTA_SEED_L2_GROUPING]
            )

        with patch_cute_mma_support(default_cute_mma_support(tcgen05_f16bf16=False)):
            unsupported_args = (
                torch.empty([2048, 2048], device=DEVICE, dtype=HALF_DTYPE),
                torch.empty([2048, 2048], device=DEVICE, dtype=HALF_DTYPE),
            )
            unsupported_bound = kernel.bind(unsupported_args)
            self.assertFalse(
                heuristic.is_eligible(
                    unsupported_bound.env,
                    unsupported_bound.host_function.device_ir,
                )
            )
            self.assertNotIn(
                CuteTcgen05ClusterM2Heuristic.name,
                unsupported_bound.config_spec.autotuner_heuristics,
            )

    def test_cute_flash_accepts_extra_knobs(self) -> None:
        self.assertIn(FLASH_PIPELINE_FAMILY_KEY, FLASH_AUTOTUNE_CONFIG_KEYS)
        self.assertIn(FLASH_PIPELINE_FAMILY_KEY, FLASH_CONFIG_KEYS)
        # 18 with the single-tile cooperative pair (``ws_2cta``: two 128-row
        # query tiles of one batch head on a 2-CTA tcgen05 MMA, legal at the
        # head dims above 128 and on request on the flex list walk).
        self.assertEqual(len(FLASH_PIPELINE_FAMILIES), 18)
        self.assertEqual(
            set(FLASH_LEGACY_STRUCTURAL_CONFIG_KEYS),
            {
                FLASH_TOPOLOGY_KEY,
                FLASH_CGA2_LOCAL_KEY,
                FLASH_CLC_KEY,
                FLASH_LOCAL_TMA_PARTITION_KEY,
                FLASH_TENSOR_4D_TMA_KEY,
                FLASH_USE_2CTA_KEY,
            },
        )
        for legacy_key in FLASH_LEGACY_CONFIG_KEYS:
            self.assertIn(legacy_key, FLASH_CONFIG_KEYS)
            self.assertNotIn(legacy_key, FLASH_AUTOTUNE_CONFIG_KEYS)
        self.assertIn(FLASH_MMA_INTERLEAVE_KEY, FLASH_AUTOTUNE_CONFIG_KEYS)
        self.assertIn(FLASH_Q_TILE_COUNT_KEY, FLASH_DERIVED_CONFIG_KEYS)
        self.assertNotIn(FLASH_Q_TILE_COUNT_KEY, FLASH_AUTOTUNE_CONFIG_KEYS)
        self.assertNotIn(FLASH_Q_TILE_COUNT_KEY, FLASH_LEGACY_CONFIG_KEYS)
        self.assertIn(FLASH_WAIT_HINT_KEY, FLASH_AUTOTUNE_CONFIG_KEYS)
        self.assertIn(FLASH_EXP2_PACKET_KEY, FLASH_AUTOTUNE_CONFIG_KEYS)
        self.assertIn(FLASH_STAT_TRANSPORT_KEY, FLASH_AUTOTUNE_CONFIG_KEYS)
        self.assertIn(FLASH_PERSISTENT_CTAS_PER_SM_KEY, FLASH_CONFIG_KEYS)
        self.assertIn(FLASH_P_STORE_REP_KEY, FLASH_CONFIG_KEYS)
        self.assertIn(FLASH_S_LOAD_REP_KEY, FLASH_CONFIG_KEYS)
        self.assertIn(FLASH_PRECOMPUTE_QK_DESC_KEY, FLASH_CONFIG_KEYS)
        self.assertIn(FLASH_RECOMPUTE_TILE_COORDS_KEY, FLASH_CONFIG_KEYS)
        self.assertIn(FLASH_FIRST_LOAD_ORDER_KEY, FLASH_CONFIG_KEYS)
        self.assertIn(FLASH_KV_ORDER_KEY, FLASH_CONFIG_KEYS)
        self.assertIn(FLASH_SOFTMAX_DISC_KEY, FLASH_CONFIG_KEYS)
        self.assertIn(FLASH_EPI_STG_KEY, FLASH_CONFIG_KEYS)
        self.assertIn(FLASH_EPI_STG_STORE_KEY, FLASH_CONFIG_KEYS)
        self.assertIn(FLASH_EPI_STG_GMEM_KEY, FLASH_CONFIG_KEYS)
        self.assertIn(FLASH_CORR_TILE_SIZE_KEY, FLASH_CONFIG_KEYS)
        self.assertIn(FLASH_RESCALE_CHUNK_COLS_KEY, FLASH_CONFIG_KEYS)
        self.assertIn(FLASH_SKIP_RESCALE_STATS_KEY, FLASH_CONFIG_KEYS)
        self.assertIn(FLASH_CLC_KEY, FLASH_CONFIG_KEYS)
        self.assertIn(FLASH_CLC_HEADS_PER_BATCH_KEY, FLASH_CONFIG_KEYS)
        self.assertIn(FLASH_CLC_PDL_KEY, FLASH_CONFIG_KEYS)
        self.assertIn(FLASH_CLC_STAGES_KEY, FLASH_CONFIG_KEYS)
        self.assertIn(FLASH_LOCAL_TMA_PARTITION_KEY, FLASH_CONFIG_KEYS)
        self.assertIn(FLASH_TENSOR_4D_TMA_KEY, FLASH_CONFIG_KEYS)
        self.assertIn(FLASH_SOFTMAX_REGS_KEY, FLASH_CONFIG_KEYS)
        self.assertIn(FLASH_CORR_REGS_KEY, FLASH_CONFIG_KEYS)
        self.assertIn(FLASH_OTHER_REGS_KEY, FLASH_CONFIG_KEYS)
        self.assertIn(FLASH_MASKED_E2E_SCHEDULE_KEY, FLASH_CONFIG_KEYS)
        self.assertIn(FLASH_ROLE_MAP_KEY, FLASH_CONFIG_KEYS)
        self.assertIn(FLASH_SMALL_BIASED_KEY, FLASH_CONFIG_KEYS)

    def test_cute_flash_seed_helper_dense_hd64_families(self) -> None:
        configs: list[dict[str, object]] = []
        for num_kv in (16, 32, 64, 128, 256, 512, 1024, 2048):
            seed = flash_attention_seed_config(
                64,
                num_kv,
                dtype=torch.float16,
                standard_dense_output=True,
            )
            assert seed is not None
            config = seed.config
            self.assertEqual(config["block_sizes"], [1, 128, 128])
            self.assertEqual(config[FLASH_PIPELINE_FAMILY_KEY], "fa4")
            for legacy_key in FLASH_LEGACY_STRUCTURAL_CONFIG_KEYS:
                self.assertNotIn(legacy_key, config)
            resolved = resolve_flash_config(
                64,
                num_kv,
                config,
                dtype=torch.float16,
                standard_dense_output=True,
            )
            self.assertEqual(resolved.pipeline_family, "fa4")
            configs.append(config)
        self.assertTrue(all(config == configs[0] for config in configs[1:]))

        dense_sp_seed = flash_attention_seed_config(
            64,
            48,
            dtype=torch.float16,
            standard_dense_output=True,
            seed_kind="dense_sp",
        )
        assert dense_sp_seed is not None
        self.assertFalse(dense_sp_seed.config[FLASH_SOFTMAX_DISC_KEY])
        self.assertIsNone(
            flash_attention_seed_config(
                64,
                48,
                is_causal=True,
                standard_causal_output=True,
                seed_kind="dense_sp",
            )
        )

        sparse_seed = flash_attention_seed_config(
            64,
            64,
            has_kv_tile_pruning=True,
            requires_ws_overlap=True,
        )
        assert sparse_seed is not None
        self.assertEqual(sparse_seed.config[FLASH_PIPELINE_FAMILY_KEY], "ws_overlap")
        self.assertTrue(sparse_seed.config[FLASH_PACKED_REDUCE_KEY])

        small_seed = flash_attention_seed_config(
            64,
            1,
            small_biased_candidate=True,
        )
        assert small_seed is not None
        self.assertTrue(small_seed.config[FLASH_SMALL_BIASED_KEY])

    def test_cute_flash_seed_helper_causal_lpt_family(self) -> None:
        configs: list[dict[str, object]] = []
        for num_kv in (32, 48, 96, 128, 256, 512, 1024, 4096):
            seed = flash_attention_seed_config(
                64,
                num_kv,
                is_causal=True,
                standard_causal_output=True,
                seed_kind="causal_lpt",
            )
            assert seed is not None
            config = seed.config
            self.assertEqual(config["block_sizes"], [1, 128, 128])
            self.assertEqual(config[FLASH_PIPELINE_FAMILY_KEY], "fa4")
            self.assertEqual(config[FLASH_CAUSAL_LPT_SWIZZLE_KEY], 1)
            resolved = resolve_flash_config(
                64,
                num_kv,
                config,
                is_causal=True,
                standard_causal_output=True,
            )
            self.assertEqual(resolved.causal_lpt_swizzle, 1)
            configs.append(config)
        self.assertTrue(all(config == configs[0] for config in configs[1:]))

        self.assertIsNone(flash_attention_seed_config(64, 48, seed_kind="causal_lpt"))
        self.assertIsNone(
            flash_attention_seed_config(
                64,
                48,
                is_causal=True,
                requires_ws_overlap=True,
                seed_kind="causal_lpt",
            )
        )
        split_seed = flash_attention_seed_config(
            64,
            48,
            is_causal=True,
            standard_causal_output=True,
            seed_kind="causal_split",
        )
        assert split_seed is not None
        self.assertTrue(split_seed.config[FLASH_CAUSAL_LOOP_SPLIT_KEY])
        self.assertEqual(
            split_seed.config[FLASH_CAUSAL_KV_ORDER_KEY],
            "descending",
        )

    def test_cute_flash_family_seeds_cover_legal_search_surface(self) -> None:
        cases = (
            (64, 256, torch.float16, False, False, True),
            (64, 384, torch.float16, True, False, False),
            (128, 256, torch.bfloat16, False, False, True),
            (128, 384, torch.bfloat16, True, False, False),
            (64, 256, torch.float16, False, True, False),
        )
        for (
            head_dim,
            num_kv,
            dtype,
            is_causal,
            requires_ws_overlap,
            standard_dense_output,
        ) in cases:
            with self.subTest(
                head_dim=head_dim,
                num_kv=num_kv,
                dtype=str(dtype),
                is_causal=is_causal,
                requires_ws_overlap=requires_ws_overlap,
            ):
                options = {
                    "dtype": dtype,
                    "is_causal": is_causal,
                    "requires_ws_overlap": requires_ws_overlap,
                    "standard_dense_output": standard_dense_output,
                    "standard_causal_output": is_causal,
                }
                fragments = flash_autotune_fragments(head_dim, num_kv, **options)
                family_fragment = fragments[FLASH_PIPELINE_FAMILY_KEY]
                packet_fragment = fragments[FLASH_EXP2_PACKET_KEY]
                assert isinstance(family_fragment, EnumFragment)
                assert isinstance(packet_fragment, EnumFragment)
                legal_families = set(
                    family_fragment.choices
                    if family_fragment.search_choices is None
                    else family_fragment.search_choices
                )
                legal_packets = set(
                    packet_fragment.choices
                    if packet_fragment.search_choices is None
                    else packet_fragment.search_choices
                )
                seeds = list(flash_attention_seed_configs(head_dim, num_kv, **options))
                self.assertEqual(len(seeds), len(set(seeds)))
                self.assertLessEqual(
                    legal_families,
                    {seed.config.get(FLASH_PIPELINE_FAMILY_KEY) for seed in seeds},
                )
                self.assertLessEqual(
                    legal_packets,
                    {seed.config[FLASH_EXP2_PACKET_KEY] for seed in seeds},
                )

                spec = ConfigSpec(backend=CuteBackend())
                for block_id, target in enumerate((1, 128, 128)):
                    spec.block_sizes.append(
                        BlockSizeSpec(block_id=block_id, size_hint=target)
                    )
                enable_cute_flash_search(
                    spec,
                    head_dim=head_dim,
                    num_kv=num_kv,
                    block_size_targets={0: 1, 1: 128, 2: 128},
                    **options,
                )
                spec.compiler_seed_configs = seeds
                config_gen = ConfigGeneration(spec)
                normalized_seeds = [
                    config for _flat, config in config_gen.seed_flat_config_pairs()
                ]
                for seed in normalized_seeds:
                    canonical_flat, canonical = config_gen.canonicalize_flat(
                        config_gen.flatten(seed)
                    )
                    self.assertEqual(canonical, seed)
                    self.assertEqual(config_gen.unflatten(canonical_flat), seed)

    @memoized_flash_fragments()
    def test_cute_flash_full_population_covers_compound_schedule_dependencies(
        self,
    ) -> None:
        config_gen = _dense_fp16_hd64_bh64_flash_generation()
        spec = config_gen.config_spec
        heuristic_seeds = CuteFlashAttentionHeuristic.get_seed_configs(
            MagicMock(config_spec=spec),
            MagicMock(),
        )
        assert heuristic_seeds is not None
        candidates = spec.autotune_seed_configs()
        self.assertEqual(heuristic_seeds, candidates)
        spec.compiler_seed_configs = heuristic_seeds

        profile = get_effort_profile("full").lfbo_pattern_search
        assert profile is not None
        self.assertEqual(profile.initial_population, 100)
        population = config_gen.random_population(profile.initial_population)
        configs = [config.config for config in population]
        fragments = flash_autotune_fragments(
            64,
            48,
            num_bh=64,
            dtype=torch.float16,
            standard_dense_output=True,
        )
        for key in (FLASH_PIPELINE_FAMILY_KEY, FLASH_EXP2_PACKET_KEY):
            fragment = fragments[key]
            assert isinstance(fragment, EnumFragment)
            active = set(fragment.search_choices or fragment.choices)
            self.assertLessEqual(active, {config[key] for config in configs})
        self.assertTrue(
            any(
                config[FLASH_STAT_TRANSPORT_KEY] == "single_final" for config in configs
            )
        )

        clc_configs = [
            config
            for config in configs
            if str(config[FLASH_PIPELINE_FAMILY_KEY]).startswith("fa4_clc")
        ]
        self.assertGreaterEqual(
            {config[FLASH_CLC_PDL_KEY] for config in clc_configs},
            {False, True},
        )
        self.assertGreaterEqual(
            {config[FLASH_CLC_STAGES_KEY] for config in clc_configs},
            {2, 3},
        )

        staged_epilogues = {
            (config[FLASH_EPI_STG_STORE_KEY], config[FLASH_EPI_STG_GMEM_KEY])
            for config in configs
            if config[FLASH_EPI_STG_KEY]
        }
        self.assertGreaterEqual(
            staged_epilogues,
            {
                ("slice", "stage"),
                ("slice", "pair"),
                ("whole", "stage"),
                ("whole", "pair"),
            },
        )
        self.assertEqual(
            config_gen.extension.flash_structural_coverage_uncovered_interactions(),
            [],
        )

    @memoized_flash_fragments()
    def test_cute_flash_full_population_reserves_random_exploration(self) -> None:
        config_gen = _dense_fp16_hd64_bh64_flash_generation()
        spec = config_gen.config_spec
        spec.compiler_seed_configs = []
        coverage = config_gen.extension.deterministic_population_configs()

        random_state = random.getstate()
        try:
            random.seed(0)
            with patch.object(
                spec,
                "autotune_seed_configs",
                side_effect=AssertionError("coverage design should be cached"),
            ):
                population = config_gen.random_population(100)
        finally:
            random.setstate(random_state)

        self.assertEqual(len(population), 100)
        coverage_budget = config_gen.extension.structural_population_budget(100)
        injected_design = coverage[:coverage_budget]
        self.assertEqual(len(injected_design), len(coverage))
        self.assertLessEqual(set(injected_design), set(population))
        self.assertEqual(
            len(set(population) - set(injected_design)),
            100 - len(injected_design),
        )
        self.assertGreater(len(set(population) - set(injected_design)), 0)
        for (
            key,
            value,
        ) in config_gen.extension.flash_structural_coverage_active_values():
            self.assertTrue(
                any(config.config.get(key) == value for config in injected_design),
                (key, value),
            )
        self.assertLessEqual(
            config_gen.extension.structural_qualification_prefix_count(),
            coverage_budget,
        )
        self.assertEqual(
            config_gen.extension.flash_structural_coverage_underqualified_values(), []
        )
        fields = spec._flat_fields()
        family_fragment = fields[FLASH_PIPELINE_FAMILY_KEY]
        packet_fragment = fields[FLASH_EXP2_PACKET_KEY]
        assert isinstance(family_fragment, EnumFragment)
        assert isinstance(packet_fragment, EnumFragment)
        families = family_fragment.search_choices or family_fragment.choices
        all_packets = packet_fragment.search_choices or packet_fragment.choices
        packets = {
            packet for packet in all_packets if flash_exp2_packet_is_compound(packet)
        }

        def assert_qualified(configs: list[helion.Config]) -> None:
            for value in families:
                self.assertGreaterEqual(
                    sum(
                        config.config[FLASH_PIPELINE_FAMILY_KEY] == value
                        for config in configs
                    ),
                    2,
                )
            # Compound leaves start with one provenance row. Full tuning later
            # transfers and benchmarks the leading ordinary representatives.
            for value in packets:
                self.assertTrue(
                    any(
                        config.config[FLASH_EXP2_PACKET_KEY] == value
                        for config in configs
                    )
                )

        assert_qualified(population)

        # The quick effort's initial population covers this surface's parent
        # rows; wider surfaces are raised to their leaf count by the flash
        # population floor.
        quick_size = get_effort_profile("quick").pattern_search.initial_population
        assert quick_size is not None
        random_state = random.getstate()
        try:
            random.seed(1)
            quick_population = config_gen.random_population(quick_size)
        finally:
            random.setstate(random_state)
        for key, values in (
            (FLASH_PIPELINE_FAMILY_KEY, families),
            (FLASH_EXP2_PACKET_KEY, all_packets),
        ):
            for value in values:
                self.assertTrue(
                    any(config.config[key] == value for config in quick_population)
                )

        family_index = config_gen._key_to_flat_indices[FLASH_PIPELINE_FAMILY_KEY][0][0]
        biased_users: set[helion.Config] = set()
        random_state = random.getstate()
        try:
            random.seed(1)
            while len(biased_users) < 75:
                flat = config_gen.random_flat()
                flat[family_index] = "fa4"
                config = config_gen.unflatten(flat)
                if config.config[FLASH_PIPELINE_FAMILY_KEY] == "fa4":
                    biased_users.add(config)
            compiler_seed = next(
                config for config in coverage if config not in biased_users
            )
            spec.compiler_seed_configs = [compiler_seed]
            random.seed(2)
            seeded_population = config_gen.random_population(
                100, user_seed_configs=list(biased_users)
            )
        finally:
            random.setstate(random_state)
        assert_qualified(seeded_population)
        default_config = config_gen.unflatten(config_gen.default_flat())
        eligible_configs = {
            *biased_users,
            compiler_seed,
            default_config,
            *coverage[:coverage_budget],
        }
        self.assertGreater(len(eligible_configs), 100)
        self.assertGreaterEqual(len(seeded_population), 100)
        self.assertEqual(len(seeded_population), len(set(seeded_population)))
        self.assertLessEqual(set(seeded_population), eligible_configs)
        self.assertLessEqual({*biased_users, compiler_seed}, set(seeded_population))
        self.assertLessEqual(
            set(
                coverage[: config_gen.extension.structural_qualification_prefix_count()]
            ),
            set(seeded_population),
        )

        search = PatternSearch.__new__(PatternSearch)
        search.config_spec = spec
        search.config_gen = config_gen
        search.settings = Settings()
        search.log = MagicMock()
        search.initial_population_strategy = (
            InitialPopulationStrategy.FROM_BEST_AVAILABLE
        )
        search.best_available_pad_random = True
        search.initial_population = 100
        search._best_available_seed_configs = []
        search._pinned_finalist_configs = set()
        search._autotune_seed_configs = lambda: tuple(biased_users)
        search._find_similar_cached_configs = lambda _max_configs: []
        best_available_population = [
            config_gen.unflatten(flat)
            for flat in search._generate_initial_population_flat()
        ]
        self.assertGreaterEqual(len(best_available_population), 100)
        self.assertEqual(
            len(best_available_population), len(set(best_available_population))
        )
        self.assertLessEqual(biased_users, set(best_available_population))
        self.assertLessEqual(
            set(
                coverage[: config_gen.extension.structural_qualification_prefix_count()]
            ),
            set(best_available_population),
        )
        assert_qualified(best_available_population)

        search.best_available_pad_random = False
        search.initial_population = quick_size
        search._pinned_finalist_configs = set()
        search._autotune_seed_configs = lambda: ()
        quick_population = [
            config_gen.unflatten(flat)
            for flat in search._generate_initial_population_flat()
        ]
        expected_quick = {
            *coverage[: config_gen.extension.structural_population_budget(quick_size)],
            compiler_seed,
            default_config,
        }
        self.assertEqual(set(quick_population), expected_quick)
        parent_prefix_count = (
            config_gen.extension.flash_structural_parent_coverage_prefix_count()
        )
        self.assertLessEqual(parent_prefix_count, len(quick_population))
        for key, values in (
            (FLASH_PIPELINE_FAMILY_KEY, families),
            (FLASH_EXP2_PACKET_KEY, all_packets),
        ):
            for value in values:
                self.assertTrue(
                    any(config.config[key] == value for config in quick_population)
                )

        cached_configs: set[helion.Config] = set()
        random_state = random.getstate()
        try:
            random.seed(3)
            while len(cached_configs) < 30:
                # A random draw may combine a resident lowering with a family
                # the resolver rejects (about 2.5% of the draws on this
                # surface, on main as well); the population generators skip
                # such draws, so skip them here too.
                try:
                    cached_configs.add(config_gen.unflatten(config_gen.random_flat()))
                except helion.exc.InvalidConfig:
                    continue
        finally:
            random.setstate(random_state)
        search._generate_best_available_population_flat = lambda: [
            config_gen.flatten(config) for config in cached_configs
        ]
        cached_quick_population = {
            config_gen.unflatten(flat)
            for flat in search._generate_initial_population_flat()
        }
        self.assertEqual(len(cached_quick_population), search.initial_population)
        self.assertLessEqual(
            set(coverage[:parent_prefix_count]), cached_quick_population
        )

        search.best_available_pad_random = True
        search.initial_population = parent_prefix_count - 1
        partial_population = {
            config_gen.unflatten(flat)
            for flat in search._generate_initial_population_flat()
        }
        self.assertEqual(len(partial_population), search.initial_population)
        self.assertLessEqual(
            set(coverage[: search.initial_population]), partial_population
        )

    @memoized_flash_fragments()
    def test_cute_flash_large_bh_population_covers_structural_axes_and_random(
        self,
    ) -> None:
        spec = ConfigSpec(backend=CuteBackend())
        for block_id, target in enumerate((1, 128, 128)):
            spec.block_sizes.append(BlockSizeSpec(block_id=block_id, size_hint=target))
        enable_cute_flash_search(
            spec,
            head_dim=64,
            num_kv=48,
            num_bh=2520,
            dtype=torch.float16,
            block_size_targets={0: 1, 1: 128, 2: 128},
            standard_dense_output=True,
        )
        spec.compiler_seed_configs = []
        config_gen = ConfigGeneration(spec)
        coverage = config_gen.extension.deterministic_population_configs()
        coverage_set = set(coverage)
        coverage_budget = config_gen.extension.structural_population_budget(100)
        self.assertEqual(len(coverage_set), coverage_budget)
        self.assertLess(coverage_budget, 100)
        self.assertLessEqual(
            config_gen.extension.structural_qualification_prefix_count(),
            coverage_budget,
        )
        self.assertEqual(
            config_gen.extension.flash_structural_coverage_underqualified_values(), []
        )

        random_state = random.getstate()
        try:
            random.seed(0)
            population = config_gen.random_population(100)
        finally:
            random.setstate(random_state)

        fragments = spec._flat_fields()
        configs = [config.config for config in population]
        for key in (FLASH_PIPELINE_FAMILY_KEY, FLASH_EXP2_PACKET_KEY):
            fragment = fragments[key]
            assert isinstance(fragment, EnumFragment)
            active = set(fragment.search_choices or fragment.choices)
            self.assertLessEqual(active, {config[key] for config in configs})
            if key == FLASH_PIPELINE_FAMILY_KEY:
                for value in active:
                    self.assertGreaterEqual(
                        sum(config[key] == value for config in configs), 2
                    )
            else:
                for value in active:
                    if flash_exp2_packet_is_compound(value):
                        self.assertTrue(any(config[key] == value for config in configs))
        self.assertEqual(len(set(population)), 100)
        self.assertLessEqual(coverage_set, set(population))
        self.assertEqual(
            len(set(population) - coverage_set),
            100 - coverage_budget,
        )

    def test_cute_flash_sm103_template_seeds_and_rank0(self) -> None:
        sm103_policy = get_flash_target_policy((10, 3)).tuning
        dense_policies = {
            shape_policy.num_kv: shape_policy
            for shape_policy in sm103_policy.dense_policies
        }
        causal_policies = {
            shape_policy.num_kv: shape_policy
            for shape_policy in sm103_policy.causal_policies
        }
        cases = [(False, num_kv) for num_kv in dense_policies] + [
            (True, num_kv) for num_kv in causal_policies
        ]
        for is_causal, num_kv in cases:
            with self.subTest(is_causal=is_causal, num_kv=num_kv):
                seed_kwargs = {
                    "dtype": torch.float16,
                    "is_causal": is_causal,
                    "standard_dense_output": not is_causal,
                    "standard_causal_output": is_causal,
                    # The sm_103 tables are written against polynomial
                    # packets, which only the fast_math surface offers.
                    "fast_math": True,
                }
                ranked = flash_attention_seed_configs(
                    64,
                    num_kv,
                    target_device_capability=(10, 3),
                    **seed_kwargs,
                )
                resident_policy = (
                    causal_policies[num_kv] if is_causal else dense_policies[num_kv]
                )
                # Historical lengths no longer rank seeds. Every legal policy
                # template still contributes its exact schedule to the union.
                matching = [
                    candidate
                    for candidate in ranked
                    if candidate.config[FLASH_KV_STAGE_KEY] == resident_policy.kv_stage
                    and candidate.config[FLASH_E2E_OFFSET_KEY]
                    == resident_policy.e2e_offset
                    and candidate.config[FLASH_E2E_OFFSET0_KEY]
                    == resident_policy.e2e_offset0
                    and candidate.config[FLASH_SOFTMAX_REGS_KEY]
                    == resident_policy.softmax_regs
                    and candidate.config[FLASH_FIRST_LOAD_ORDER_KEY]
                    == resident_policy.first_load_order
                    and candidate.config[FLASH_ROLE_MAP_KEY] == resident_policy.role_map
                ]
                self.assertEqual(len(matching), 1)
                seed = matching[0]
                assert seed is not None

                self.assertEqual(seed.config[FLASH_P_STORE_REP_KEY], 16)
                self.assertEqual(seed.config[FLASH_S_LOAD_REP_KEY], 32)
                self.assertTrue(seed.config[FLASH_SPLIT_P_ARRIVE_KEY])
                self.assertEqual(seed.config[FLASH_RESCALE_THRESHOLD_KEY], 8.0)

                if is_causal:
                    resident_policy = causal_policies[num_kv]
                    self.assertEqual(seed.config[FLASH_PIPELINE_FAMILY_KEY], "fa4")
                    self.assertFalse(seed.config[FLASH_PERSISTENT_KEY])
                    self.assertEqual(seed.config[FLASH_E2E_SCHEDULE_KEY], "16/6")
                    self.assertEqual(seed.config[FLASH_MASKED_E2E_SCHEDULE_KEY], "16/6")
                    self.assertEqual(seed.config[FLASH_EXP2_PACKET_KEY], "deg2_16x6")
                    self.assertEqual(seed.config[FLASH_STAT_TRANSPORT_KEY], "ring2")
                    self.assertEqual(seed.config[FLASH_Q_TILE_COUNT_KEY], 2)
                    self.assertEqual(seed.config[FLASH_CORR_REGS_KEY], 64)
                    self.assertEqual(seed.config[FLASH_OTHER_REGS_KEY], 48)
                    self.assertEqual(
                        (
                            seed.config[FLASH_KV_STAGE_KEY],
                            seed.config[FLASH_E2E_OFFSET_KEY],
                            seed.config[FLASH_E2E_OFFSET0_KEY],
                            seed.config[FLASH_SOFTMAX_REGS_KEY],
                            seed.config[FLASH_FIRST_LOAD_ORDER_KEY],
                            seed.config[FLASH_ROLE_MAP_KEY],
                            seed.config[FLASH_EPI_TMA_KEY],
                        ),
                        (
                            resident_policy.kv_stage,
                            resident_policy.e2e_offset,
                            resident_policy.e2e_offset0,
                            resident_policy.softmax_regs,
                            resident_policy.first_load_order,
                            resident_policy.role_map,
                            resident_policy.epi_tma,
                        ),
                    )
                else:
                    resident_policy = dense_policies[num_kv]
                    expected_schedule = {
                        256: (0, 8, "helion", 200),
                        512: (4, 16, "fa4", 200),
                        1024: (0, 8, "helion", 200),
                        2048: (4, 8, "helion", 192),
                    }[num_kv]
                    self.assertEqual(
                        (
                            seed.config[FLASH_EXP2_PACKET_KEY],
                            seed.config[FLASH_E2E_SCHEDULE_KEY],
                            seed.config[FLASH_E2E_OFFSET_KEY],
                            seed.config[FLASH_E2E_OFFSET0_KEY],
                            seed.config[FLASH_STAT_TRANSPORT_KEY],
                            seed.config[FLASH_PIPELINE_FAMILY_KEY],
                            seed.config[FLASH_KV_STAGE_KEY],
                            seed.config[FLASH_PERSISTENT_KEY],
                            seed.config[FLASH_CORR_REGS_KEY],
                            seed.config[FLASH_OTHER_REGS_KEY],
                            seed.config[FLASH_EPI_TMA_KEY],
                            seed.config[FLASH_KV_ORDER_KEY],
                            seed.config[FLASH_PRECOMPUTE_QK_DESC_KEY],
                            seed.config[FLASH_RESCALE_CHUNK_COLS_KEY],
                            seed.config[FLASH_FIRST_LOAD_ORDER_KEY],
                            seed.config[FLASH_CORR_TILE_SIZE_KEY],
                            seed.config[FLASH_ROLE_MAP_KEY],
                            seed.config[FLASH_SOFTMAX_REGS_KEY],
                            seed.config[FLASH_SPLIT_P_ARRIVE_KEY],
                            seed.config[FLASH_SOFTMAX_DISC_KEY],
                            seed.config[FLASH_DISC_PIPE_KEY],
                        ),
                        (
                            resident_policy.exp2_packet,
                            resident_policy.e2e_schedule,
                            resident_policy.e2e_offset,
                            resident_policy.e2e_offset0,
                            resident_policy.stat_transport,
                            resident_policy.pipeline_family,
                            resident_policy.kv_stage,
                            resident_policy.persistent,
                            resident_policy.corr_regs,
                            resident_policy.other_regs,
                            True,
                            "descending",
                            True,
                            8,
                            *expected_schedule,
                            True,
                            False,
                            1,
                        ),
                    )
                self.assertEqual(seed.config[FLASH_Q_TILE_COUNT_KEY], 2)

                default = flash_attention_seed_config(
                    64,
                    num_kv,
                    target_device_capability=(10, 3),
                    **seed_kwargs,
                )
                self.assertEqual(ranked[0], default)
                if is_causal and num_kv == 1024:
                    self.assertEqual(
                        sum(
                            candidate.config.get(FLASH_EXP2_PACKET_KEY) == "deg2_16x6"
                            and candidate.config.get(FLASH_KV_STAGE_KEY) == 2
                            # (one item per CTA: the persistent pair's seed
                            # repeats the body under its loop form)
                            and not candidate.config.get(FLASH_PERSISTENT_KEY)
                            for candidate in ranked
                        ),
                        1,
                    )

                if (is_causal, num_kv) not in ((False, 512), (True, 512)):
                    continue

                spec = ConfigSpec(
                    backend=CuteBackend(),
                    target_device_capability=(10, 3),
                )
                for block_id, target in enumerate((1, 128, 128)):
                    spec.block_sizes.append(
                        BlockSizeSpec(block_id=block_id, size_hint=target)
                    )
                enable_cute_flash_search(
                    spec,
                    head_dim=64,
                    num_kv=num_kv,
                    block_size_targets={0: 1, 1: 128, 2: 128},
                    **seed_kwargs,
                )
                env = MagicMock()
                env.backend_name = "cute"
                env.backend = CuteBackend()
                env.config_spec = spec
                env.settings = Settings()
                with patch(
                    "helion._compiler.autotuner_heuristics.HEURISTICS_BY_BACKEND",
                    {"cute": (CuteFlashAttentionHeuristic,)},
                ):
                    compiler_seeds = compiler_seed_configs(env, MagicMock())
                self.assertEqual(compiler_seeds[0], default)
                self.assertIn(seed, compiler_seeds)
                self.assertIsNone(spec.compiler_default_config)
                self.assertEqual(spec.autotune_seed_configs()[0], default)

                spec.compiler_seed_configs = compiler_seeds
                config_gen = ConfigGeneration(spec)
                roundtrip = config_gen.unflatten(config_gen.flatten(seed))
                self.assertNotIn(cute_flash.FLASH_SOFTMAX_LOWERING_KEY, seed.config)
                self.assertNotIn(cute_flash.FLASH_ROW_SUM_SCHEDULE_KEY, seed.config)
                self.assertEqual(
                    roundtrip.config,
                    {
                        **seed.config,
                        "cute_compiler_pipeline": "default",
                        cute_flash.FLASH_SOFTMAX_LOWERING_KEY: "auto",
                        cute_flash.FLASH_ROW_SUM_SCHEDULE_KEY: "post_acquire",
                    },
                )
                self.assertEqual(
                    config_gen.unflatten(config_gen.flatten(roundtrip)), roundtrip
                )

    def test_cute_flash_sm103_seed_policy_changes_cache_identity(self) -> None:
        def make_spec(
            target: tuple[int, int], *, is_causal: bool = False
        ) -> ConfigSpec:
            spec = ConfigSpec(
                backend=CuteBackend(),
                target_device_capability=target,
            )
            for block_id, size_hint in enumerate((1, 128, 128)):
                spec.block_sizes.append(
                    BlockSizeSpec(block_id=block_id, size_hint=size_hint)
                )
            enable_cute_flash_search(
                spec,
                head_dim=64,
                num_kv=1024,
                block_size_targets={0: 1, 1: 128, 2: 128},
                dtype=torch.float16,
                is_causal=is_causal,
                standard_dense_output=not is_causal,
                standard_causal_output=is_causal,
            )
            spec.compiler_seed_configs = list(
                flash_attention_seed_configs(
                    64,
                    1024,
                    dtype=torch.float16,
                    is_causal=is_causal,
                    standard_dense_output=not is_causal,
                    standard_causal_output=is_causal,
                    target_device_capability=target,
                )
            )
            return spec

        sm100 = make_spec((10, 0))
        sm103 = make_spec((10, 3))

        rowmax_key = cute_flash.FLASH_ROWMAX_KEY
        self.assertEqual(
            tuple(
                row for row in sm100.structural_fingerprint() if row[0] != rowmax_key
            ),
            tuple(
                row for row in sm103.structural_fingerprint() if row[0] != rowmax_key
            ),
        )
        self.assertEqual(
            cast("EnumFragment", sm100._flat_fields()[rowmax_key])._active_choices(),
            ("software",),
        )
        self.assertEqual(
            cast("EnumFragment", sm103._flat_fields()[rowmax_key])._active_choices(),
            ("software", "tmem"),
        )
        self.assertNotEqual(
            sm100.compiler_seed_configs,
            sm103.compiler_seed_configs,
        )
        self.assertNotEqual(
            sm100.cache_fingerprint_hash(),
            sm103.cache_fingerprint_hash(),
        )

        original_hash = sm103.cache_fingerprint_hash()
        target_policy = get_flash_target_policy((10, 3))
        unrelated_tuning = dataclasses.replace(
            target_policy.tuning,
            dense_policies=tuple(
                dataclasses.replace(policy, e2e_offset=policy.e2e_offset + 1)
                if policy.num_kv == 256
                else policy
                for policy in target_policy.tuning.dense_policies
            ),
        )
        with patch(
            "helion._compiler.cute.flash_policy.get_flash_target_policy",
            return_value=dataclasses.replace(target_policy, tuning=unrelated_tuning),
        ):
            # A template at another historical length is part of this union.
            self.assertNotEqual(sm103.cache_fingerprint_hash(), original_hash)

        dense_policy = target_policy.tuning.dense_policy(1024)
        assert dense_policy is not None
        changed_tuning = dataclasses.replace(
            target_policy.tuning,
            dense_policies=tuple(
                dataclasses.replace(
                    policy,
                    softmax_lowering=FlashSoftmaxLowering.STANDARD,
                    probability_log2_shift=0,
                )
                if policy.num_kv == 1024
                else policy
                for policy in target_policy.tuning.dense_policies
            ),
        )
        with patch(
            "helion._compiler.cute.flash_policy.get_flash_target_policy",
            return_value=dataclasses.replace(target_policy, tuning=changed_tuning),
        ):
            self.assertNotEqual(sm103.cache_fingerprint_hash(), original_hash)

        causal_sm103 = make_spec((10, 3), is_causal=True)
        causal_original_hash = causal_sm103.cache_fingerprint_hash()
        with patch(
            "helion._compiler.cute.flash_policy.get_flash_target_policy",
            return_value=dataclasses.replace(target_policy, tuning=unrelated_tuning),
        ):
            self.assertEqual(
                causal_sm103.cache_fingerprint_hash(), causal_original_hash
            )

        changed_causal_tuning = dataclasses.replace(
            target_policy.tuning,
            causal_policies=tuple(
                dataclasses.replace(
                    policy,
                    softmax_lowering=FlashSoftmaxLowering.STANDARD,
                )
                if policy.num_kv == 1024
                else policy
                for policy in target_policy.tuning.causal_policies
            ),
        )
        with patch(
            "helion._compiler.cute.flash_policy.get_flash_target_policy",
            return_value=dataclasses.replace(
                target_policy, tuning=changed_causal_tuning
            ),
        ):
            self.assertNotEqual(
                causal_sm103.cache_fingerprint_hash(), causal_original_hash
            )

    def test_cute_flash_registered_causal_template_joins_seed_union(self) -> None:
        target_policy = get_flash_target_policy((10, 3))
        extra_policy = FlashCausalTuningPolicy(
            num_kv=768,
            kv_stage=4,
            e2e_offset=2,
            e2e_offset0=3,
            softmax_lowering=FlashSoftmaxLowering.RESIDENT_VALUE_GRAPH,
            softmax_regs=184,
        )
        extended_tuning = dataclasses.replace(
            target_policy.tuning,
            causal_policies=(*target_policy.tuning.causal_policies, extra_policy),
        )
        with patch(
            "helion._compiler.cute.cute_flash.get_flash_target_policy",
            return_value=dataclasses.replace(
                target_policy,
                tuning=extended_tuning,
            ),
        ):
            # The causal templates are written against the degree-2 packet,
            # which only the fast_math surface seeds as written.
            seeds = flash_attention_seed_configs(
                64,
                768,
                dtype=torch.float16,
                is_causal=True,
                standard_causal_output=True,
                target_device_capability=(10, 3),
                fast_math=True,
            )

        matching = [
            seed
            for seed in seeds
            if seed.config[FLASH_KV_STAGE_KEY] == 4
            and seed.config[FLASH_E2E_OFFSET_KEY] == 2
            and seed.config[FLASH_E2E_OFFSET0_KEY] == 3
        ]
        # The registered template, plus the staggered one-head walk seeded on
        # its knobs (``cute_flash_causal_stagger``; the hd64 stagger seed
        # shares the template's four-deep ring).
        template_matches = [
            seed for seed in matching if not seed.config[FLASH_CAUSAL_STAGGER_KEY]
        ]
        self.assertEqual(len(template_matches), 1)
        self.assertEqual(len(matching), 2)
        seed = template_matches[0]
        self.assertEqual(seed.config[FLASH_KV_STAGE_KEY], 4)
        self.assertEqual(seed.config[FLASH_E2E_OFFSET_KEY], 2)
        self.assertEqual(seed.config[FLASH_E2E_OFFSET0_KEY], 3)
        self.assertTrue(seed.config[FLASH_CAUSAL_LOOP_SPLIT_KEY])
        self.assertEqual(seed.config[FLASH_CAUSAL_KV_ORDER_KEY], "descending")

    def test_cute_flash_target_policy_seed_must_round_trip(self) -> None:
        target_policy = get_flash_target_policy((10, 3))
        invalid_dense_policy = FlashDenseTuningPolicy(
            num_kv=256,
            exp2_packet="deg1_16x8",
            e2e_schedule="8/2",
            e2e_offset=0,
            e2e_offset0=0,
            stat_transport="single",
        )
        invalid_tuning = dataclasses.replace(
            target_policy.tuning,
            dense_policies=(
                invalid_dense_policy,
                *target_policy.tuning.dense_policies[1:],
            ),
        )
        with patch(
            "helion._compiler.cute.cute_flash.get_flash_target_policy",
            return_value=dataclasses.replace(
                target_policy,
                tuning=invalid_tuning,
            ),
        ):
            seeds = flash_attention_seed_configs(
                64,
                256,
                dtype=torch.float16,
                standard_dense_output=True,
                target_device_capability=(10, 3),
                fast_math=True,
            )
        self.assertTrue(seeds)
        sibling = target_policy.tuning.dense_policies[1]
        self.assertTrue(
            any(
                candidate.config[FLASH_EXP2_PACKET_KEY] == sibling.exp2_packet
                and candidate.config[FLASH_E2E_SCHEDULE_KEY] == sibling.e2e_schedule
                and candidate.config[FLASH_E2E_OFFSET_KEY] == sibling.e2e_offset
                and candidate.config[FLASH_E2E_OFFSET0_KEY] == sibling.e2e_offset0
                and candidate.config[FLASH_FIRST_LOAD_ORDER_KEY]
                == sibling.first_load_order
                and candidate.config[FLASH_ROLE_MAP_KEY] == sibling.role_map
                for candidate in seeds
            )
        )
        self.assertFalse(
            any(
                seed.config[FLASH_EXP2_PACKET_KEY] == "deg1_16x8"
                and seed.config[FLASH_E2E_SCHEDULE_KEY] == "8/2"
                for seed in seeds
            )
        )
        # The aggregate excludes an invalid template while strict validation
        # continues rejecting its contradictory explicit packet/schedule pair.
        invalid_values = {
            **seeds[0].config,
            FLASH_EXP2_PACKET_KEY: "deg1_16x8",
            FLASH_E2E_SCHEDULE_KEY: "8/2",
        }
        with self.assertRaisesRegex(ValueError, "does not round-trip"):
            cute_flash._flash_validated_target_seed(
                head_dim=64,
                num_kv=256,
                dtype=torch.float16,
                num_bh=None,
                is_causal=False,
                standard_dense_output=True,
                standard_causal_output=False,
                tmem_rowmax_compatible=True,
                supports_tensor_4d_tma=True,
                target_device_capability=(10, 3),
                values=invalid_values,
                expected={
                    FLASH_EXP2_PACKET_KEY: "deg1_16x8",
                    FLASH_E2E_SCHEDULE_KEY: "8/2",
                },
            )

    def test_cute_flash_target_policy_preserves_non_rowmax_fragment_surface(
        self,
    ) -> None:
        def fragment_signature(
            target: tuple[int, int] | None, *, is_causal: bool
        ) -> tuple[tuple[object, ...], ...]:
            fragments = flash_autotune_fragments(
                64,
                512,
                dtype=torch.float16,
                is_causal=is_causal,
                standard_dense_output=not is_causal,
                standard_causal_output=is_causal,
                target_device_capability=target,
            )
            return tuple(
                (
                    key,
                    fragment.fingerprint(),
                    tuple(cast("EnumFragment", fragment).choices),
                    cast("EnumFragment", fragment).search_choices,
                )
                for key, fragment in fragments.items()
                if key != cute_flash.FLASH_ROWMAX_KEY
            )

        for is_causal in (False, True):
            baseline = fragment_signature(None, is_causal=is_causal)
            for target in ((10, 0), (10, 3), (999, 999)):
                self.assertEqual(
                    baseline,
                    fragment_signature(target, is_causal=is_causal),
                )
            for target in (None, (10, 0), (10, 3), (999, 999)):
                rowmax = flash_autotune_fragments(
                    64,
                    512,
                    dtype=torch.float16,
                    is_causal=is_causal,
                    standard_dense_output=not is_causal,
                    standard_causal_output=is_causal,
                    target_device_capability=target,
                )[cute_flash.FLASH_ROWMAX_KEY]
                assert isinstance(rowmax, EnumFragment)
                self.assertEqual(rowmax.choices, ("software", "tmem"))
                self.assertEqual(
                    rowmax._active_choices(),
                    ("software", "tmem") if target == (10, 3) else ("software",),
                )

    def test_cute_flash_non_sm103_seed_order_is_unchanged(self) -> None:
        targets = (None, (10, 0), (999, 999))
        cases = (
            {
                "num_kv": 1024,
                "is_causal": False,
                "standard_dense_output": True,
            },
            {
                "num_kv": 2048,
                "is_causal": True,
                "standard_causal_output": True,
            },
        )
        for case in cases:
            baseline = flash_attention_seed_configs(
                64,
                case["num_kv"],
                dtype=torch.float16,
                is_causal=case["is_causal"],
                standard_dense_output=case.get("standard_dense_output", False),
                standard_causal_output=case.get("standard_causal_output", False),
            )
            for target in targets:
                with self.subTest(case=case, target=target):
                    actual = flash_attention_seed_configs(
                        64,
                        case["num_kv"],
                        dtype=torch.float16,
                        is_causal=case["is_causal"],
                        standard_dense_output=case.get("standard_dense_output", False),
                        standard_causal_output=case.get(
                            "standard_causal_output", False
                        ),
                        target_device_capability=target,
                    )
                    self.assertEqual(actual, baseline)

    def test_cute_flash_sm103_seed_policy_gates(self) -> None:
        cases = (
            {"standard_dense_output": False},
            {"standard_causal_output": False, "is_causal": True, "num_kv": 512},
            {"standard_dense_output": True, "dtype": torch.bfloat16},
            {"standard_dense_output": True, "head_dim": 128},
            {"standard_dense_output": True, "has_kv_tile_pruning": True},
            {"standard_dense_output": True, "requires_ws_overlap": True},
            {"standard_dense_output": True, "small_biased_candidate": True},
            {
                "standard_dense_output": True,
                "block_size_targets": (1, 64, 128),
            },
        )
        for raw_case in cases:
            case = dict(raw_case)
            head_dim = int(case.pop("head_dim", 64))
            num_kv = int(case.pop("num_kv", 256))
            subtest_case = {
                key: str(value) if isinstance(value, torch.dtype) else value
                for key, value in raw_case.items()
            }
            with self.subTest(case=subtest_case):
                baseline = flash_attention_seed_config(
                    head_dim,
                    num_kv,
                    **case,
                )
                actual = flash_attention_seed_config(
                    head_dim,
                    num_kv,
                    target_device_capability=(10, 3),
                    **case,
                )
                self.assertEqual(actual, baseline)
        # Unregistered lengths share the complete legal template union.
        self.assertEqual(
            flash_attention_seed_configs(
                64, 768, standard_dense_output=True, target_device_capability=(10, 3)
            ),
            flash_attention_seed_configs(
                64, 256, standard_dense_output=True, target_device_capability=(10, 3)
            ),
        )

    def test_cute_flash_dense_degree2_seed_uses_validated_schedule(self) -> None:
        expected_configs: list[dict[str, object]] = []
        for num_kv in (
            252,
            256,
            258,
            260,
            512,
            516,
            768,
            1024,
            1536,
            2048,
            2052,
            4096,
        ):
            with self.subTest(num_kv=num_kv):
                seeds = flash_attention_seed_configs(
                    64,
                    num_kv,
                    dtype=torch.float16,
                    standard_dense_output=True,
                    fast_math=True,
                )
                polynomial = {
                    seed.config[FLASH_EXP2_PACKET_KEY]: seed
                    for seed in seeds
                    if seed.config[FLASH_EXP2_PACKET_KEY]
                    in {"deg2_16x6", "deg1_16x8", "deg1_8x2_corr10"}
                }
                if num_kv < 4 or num_kv % 4:
                    self.assertFalse(polynomial)
                    continue
                self.assertEqual(
                    set(polynomial),
                    {"deg2_16x6", "deg1_16x8", "deg1_8x2_corr10"},
                )
                degree2 = polynomial["deg2_16x6"]
                config = degree2.config
                self.assertEqual(
                    config[FLASH_PIPELINE_FAMILY_KEY],
                    "fa4_2cta",
                )
                self.assertEqual(config[FLASH_E2E_SCHEDULE_KEY], "16/6")
                resolved = resolve_flash_config(
                    64,
                    num_kv,
                    config,
                    dtype=torch.float16,
                    standard_dense_output=True,
                    fast_math=True,
                )
                self.assertEqual(resolved.pipeline_family, "fa4_2cta")
                self.assertEqual(resolved.exp2_packet, "deg2_16x6")
                self.assertEqual((resolved.e2e_freq, resolved.e2e_res), (16, 6))
                expected_configs.append(config)
        self.assertTrue(
            all(config == expected_configs[0] for config in expected_configs[1:])
        )

    def test_cute_flash_bf16_hd128_degree2_seed_uses_validated_schedule(
        self,
    ) -> None:
        configs: list[dict[str, object]] = []
        for num_kv in (64, 256, 384, 1536, 2048):
            seeds = flash_attention_seed_configs(
                128,
                num_kv,
                dtype=torch.bfloat16,
                standard_dense_output=True,
                fast_math=True,
            )
            degree2 = [
                seed
                for seed in seeds
                if seed.config[FLASH_EXP2_PACKET_KEY] == "deg2_16x6"
            ]
            self.assertEqual(len(degree2), 1)
            config = degree2[0].config
            self.assertEqual(config[FLASH_PIPELINE_FAMILY_KEY], "fa4_2cta")
            self.assertEqual(config[FLASH_E2E_SCHEDULE_KEY], "16/6")
            resolved = resolve_flash_config(
                128,
                num_kv,
                config,
                dtype=torch.bfloat16,
                standard_dense_output=True,
                fast_math=True,
            )
            self.assertEqual(resolved.pipeline_family, "fa4_2cta")
            self.assertEqual(resolved.exp2_packet, "deg2_16x6")
            self.assertEqual((resolved.e2e_freq, resolved.e2e_res), (16, 6))
            configs.append(config)
        self.assertTrue(all(config == configs[0] for config in configs[1:]))

    def test_cute_flash_bf16_hd128_causal_resident_seed_transfers_across_range(
        self,
    ) -> None:
        packet = "causal_hd128_resident3_013_prefetch2_deg2_early_acquire"
        for num_kv in (64, 1022, 1024, 1536, 2048, 3072, 4096, 8192):
            with self.subTest(num_kv=num_kv):
                seeds = flash_attention_seed_configs(
                    128,
                    num_kv,
                    dtype=torch.bfloat16,
                    is_causal=True,
                    standard_causal_output=True,
                    fast_math=True,
                )
                # The one-item body; the persistent pair's seed repeats it
                # under its loop form.
                resident = [
                    seed
                    for seed in seeds
                    if seed.config.get(FLASH_EXP2_PACKET_KEY) == packet
                    and not seed.config.get(FLASH_PERSISTENT_KEY)
                ]
                self.assertEqual(len(resident), 1)
                self.assertEqual(
                    sum(
                        seed.config.get(FLASH_EXP2_PACKET_KEY) == packet
                        and seed.config.get(FLASH_PERSISTENT_KEY) is True
                        for seed in seeds
                    ),
                    1,
                )
                fragments = flash_autotune_fragments(
                    128,
                    num_kv,
                    dtype=torch.bfloat16,
                    is_causal=True,
                    standard_causal_output=True,
                    pipeline_family_override="fa4",
                    fast_math=True,
                )
                packet_fragment = fragments[FLASH_EXP2_PACKET_KEY]
                self.assertIsInstance(packet_fragment, EnumFragment)
                assert isinstance(packet_fragment, EnumFragment)
                self.assertIn(packet, packet_fragment.search_choices or ())

        for num_kv in (63, 1025):
            with self.subTest(rejected_num_kv=num_kv):
                self.assertFalse(
                    any(
                        seed.config.get(FLASH_EXP2_PACKET_KEY) == packet
                        for seed in flash_attention_seed_configs(
                            128,
                            num_kv,
                            dtype=torch.bfloat16,
                            is_causal=True,
                            standard_causal_output=True,
                            fast_math=True,
                        )
                    )
                )

    @memoized_flash_fragments()
    def test_cute_flash_compound_families_reachable_without_compiler_seeds(
        self,
    ) -> None:
        resident = "causal_hd128_resident3_013_prefetch2_deg2_early_acquire"
        cases = (
            (
                128,
                torch.bfloat16,
                True,
                resident,
                "fa4",
                (16, 6),
                True,
                True,
                True,
            ),
            (
                64,
                torch.bfloat16,
                True,
                "hybrid_deg1_16x8",
                "fa4",
                (16, 8),
                True,
                True,
                True,
            ),
            (
                128,
                torch.bfloat16,
                False,
                "deg2_16x6",
                "fa4_2cta",
                (16, 6),
                True,
                None,
                False,
            ),
            (
                64,
                torch.bfloat16,
                False,
                "8x2",
                "fa4_2cta",
                None,
                None,
                None,
                False,
            ),
            (
                64,
                torch.float16,
                False,
                "deg2_16x6",
                "fa4_2cta",
                (16, 6),
                False,
                None,
                False,
            ),
            (
                64,
                torch.float16,
                True,
                "deg2_16x6",
                "fa4",
                (16, 6),
                True,
                None,
                True,
            ),
        )
        for (
            head_dim,
            dtype,
            is_causal,
            packet,
            family,
            cadence,
            softmax_disc,
            split_p_arrive,
            causal_loop_split,
        ) in cases:
            with self.subTest(
                head_dim=head_dim,
                dtype=str(dtype),
                is_causal=is_causal,
                packet=packet,
            ):
                options = {
                    "dtype": dtype,
                    "is_causal": is_causal,
                    "standard_dense_output": not is_causal,
                    "standard_causal_output": is_causal,
                    # The polynomial packets exist on the fast_math surface.
                    "fast_math": packet in cute_flash._FLASH_FAST_MATH_EXP2_PACKETS,
                }
                spec = ConfigSpec(backend=CuteBackend())
                for block_id, size_hint in enumerate((1, 128, 128)):
                    spec.block_sizes.append(
                        BlockSizeSpec(block_id=block_id, size_hint=size_hint)
                    )
                enable_cute_flash_search(
                    spec,
                    head_dim=head_dim,
                    num_kv=384,
                    num_bh=64,
                    block_size_targets={0: 1, 1: 128, 2: 128},
                    **options,
                )
                spec.compiler_seed_configs = []
                generation = ConfigGeneration(spec)
                self.assertEqual(generation.seed_flat_config_pairs(), [])
                matching = []
                structural_candidates = [
                    *generation.extension.deterministic_population_configs(),
                    *generation.extension.flash_low_confound_schedule_anchor_configs(),
                ]
                for candidate in structural_candidates:
                    resolved = _resolve_cute_flash_config(spec, candidate.config)
                    if (
                        resolved.pipeline_family == family
                        and resolved.exp2_packet == packet
                    ):
                        matching.append(resolved)
                self.assertTrue(matching)
                population = generation.random_population(100)
                measured_structural_candidates = [
                    *population,
                    *generation.extension.flash_low_confound_schedule_anchor_configs(),
                ]
                self.assertTrue(
                    any(
                        candidate.config[FLASH_PIPELINE_FAMILY_KEY] == family
                        and candidate.config[FLASH_EXP2_PACKET_KEY] == packet
                        for candidate in measured_structural_candidates
                    )
                )
                resolved = matching[0]
                self.assertEqual(resolved.pipeline_family, family)
                self.assertEqual(resolved.exp2_packet, packet)
                if cadence is not None:
                    self.assertEqual((resolved.e2e_freq, resolved.e2e_res), cadence)
                    self.assertEqual(resolved.q_tile_count, 2)
                    self.assertEqual(resolved.p_store_repetition, 16)
                    self.assertEqual(resolved.s_load_repetition, 32)
                    self.assertEqual(resolved.softmax_disc, softmax_disc)
                    if split_p_arrive is not None:
                        self.assertEqual(resolved.split_p_arrive, split_p_arrive)
                    if is_causal:
                        self.assertEqual(
                            (resolved.masked_e2e_freq, resolved.masked_e2e_res),
                            cadence,
                        )
                self.assertEqual(
                    resolved.causal_loop_split,
                    causal_loop_split,
                )
                if causal_loop_split:
                    self.assertEqual(
                        resolved.causal_kv_order,
                        "descending",
                    )

    @memoized_flash_fragments()
    def test_cute_flash_clc_head_search_uses_work_grid_divisors(self) -> None:
        fragments = flash_autotune_fragments(64, 1024, num_bh=6)
        heads = fragments[FLASH_CLC_HEADS_PER_BATCH_KEY]
        self.assertIsInstance(heads, EnumFragment)
        assert isinstance(heads, EnumFragment)
        self.assertEqual(set(heads.search_choices or heads.choices), {1, 2, 3, 6})
        self.assertIn(0, heads.choices)

        spec = ConfigSpec(backend=CuteBackend())
        for block_id, size_hint in enumerate((1, 128, 128)):
            spec.block_sizes.append(
                BlockSizeSpec(block_id=block_id, size_hint=size_hint)
            )
        enable_cute_flash_search(
            spec,
            head_dim=64,
            num_kv=1024,
            num_bh=6,
            dtype=torch.float16,
            block_size_targets={0: 1, 1: 128, 2: 128},
            standard_dense_output=True,
        )
        config_gen = ConfigGeneration(spec)
        for requested, expected in ((32, 1), (4, 1), (3, 3)):
            with self.subTest(requested=requested):
                raw = helion.Config.from_dict(
                    {
                        "block_sizes": [1, 128, 128],
                        FLASH_PIPELINE_FAMILY_KEY: "fa4_clc",
                        FLASH_CLC_HEADS_PER_BATCH_KEY: requested,
                        FLASH_PERSISTENT_CTAS_PER_SM_KEY: 4,
                    }
                )
                _flat, normalized = config_gen.canonicalize_flat(
                    config_gen.flatten(raw)
                )
                self.assertEqual(
                    normalized.config[FLASH_CLC_HEADS_PER_BATCH_KEY], expected
                )
                self.assertEqual(normalized.config[FLASH_PERSISTENT_CTAS_PER_SM_KEY], 1)

        structural_groups = {
            config.config[FLASH_CLC_HEADS_PER_BATCH_KEY]
            for config in (
                config_gen.unflatten(flat)
                for flat in config_gen.extension._flash_deterministic_coverage_flats()
            )
            if str(config.config[FLASH_PIPELINE_FAMILY_KEY]).startswith("fa4_clc")
        }
        self.assertEqual(structural_groups, {1, 2, 3, 6})

    @memoized_flash_fragments()
    def test_cute_flash_clc_head_search_preserves_tensor_head_geometry(
        self,
    ) -> None:
        def choices(
            num_bh: int, tensor_4d_heads: int
        ) -> tuple[tuple[int, ...], tuple[int, ...]]:
            fragments = flash_autotune_fragments(
                64,
                1024,
                num_bh=num_bh,
                tensor_4d_heads=tensor_4d_heads,
            )
            fragment = fragments[FLASH_CLC_HEADS_PER_BATCH_KEY]
            self.assertIsInstance(fragment, EnumFragment)
            assert isinstance(fragment, EnumFragment)
            return (
                fragment.search_choices or fragment.choices,
                fragment.coverage_choices or fragment.choices,
            )

        for num_bh, tensor_4d_heads in ((120, 40), (252, 36)):
            with self.subTest(num_bh=num_bh, tensor_4d_heads=tensor_4d_heads):
                search_choices, coverage_choices = choices(num_bh, tensor_4d_heads)
                self.assertEqual(
                    search_choices,
                    tuple(
                        divisor
                        for divisor in range(1, num_bh + 1)
                        if num_bh % divisor == 0
                    ),
                )
                self.assertLessEqual(len(coverage_choices), 8)
                self.assertLessEqual(
                    {1, num_bh, tensor_4d_heads, num_bh // tensor_4d_heads},
                    set(coverage_choices),
                )

        self.assertEqual(choices(251, 251), ((1, 251), (1, 251)))

        wide_search, wide_coverage = choices(4096, 64)
        self.assertEqual(wide_search, tuple(1 << power for power in range(13)))
        self.assertEqual(len(wide_coverage), 8)
        self.assertLessEqual({1, 64, 4096}, set(wide_coverage))
        self.assertLessEqual(
            max(upper / lower for lower, upper in itertools.pairwise(wide_coverage)),
            8,
        )

        spec = ConfigSpec(backend=CuteBackend())
        for block_id, size_hint in enumerate((1, 128, 128)):
            spec.block_sizes.append(
                BlockSizeSpec(block_id=block_id, size_hint=size_hint)
            )
        enable_cute_flash_search(
            spec,
            head_dim=64,
            num_kv=1024,
            num_bh=120,
            tensor_4d_heads=40,
            block_size_targets={0: 1, 1: 128, 2: 128},
            standard_dense_output=True,
        )
        generation = ConfigGeneration(spec)
        clc_index = generation._key_to_flat_indices[FLASH_CLC_HEADS_PER_BATCH_KEY][0][0]
        clc_fragment = generation.flat_spec[clc_index]
        self.assertIsInstance(clc_fragment, EnumFragment)
        assert isinstance(clc_fragment, EnumFragment)
        self.assertLessEqual(
            {1, 3, 40, 120},
            set(clc_fragment.search_choices or clc_fragment.choices),
        )
        structural_groups = {
            config.config[FLASH_CLC_HEADS_PER_BATCH_KEY]
            for config in (
                generation.unflatten(flat)
                for flat in generation.extension._flash_deterministic_coverage_flats()
            )
            if str(config.config[FLASH_PIPELINE_FAMILY_KEY]).startswith("fa4_clc")
        }
        self.assertLessEqual({1, 3, 40, 120}, structural_groups)

    def test_cute_flash_tensor_head_geometry_is_independent_of_tma_gates(
        self,
    ) -> None:
        q_base = torch.empty((3, 40, 2, 128), dtype=torch.bfloat16)
        k_base = torch.empty_like(q_base)
        v_base = torch.empty_like(q_base)
        values = tuple(value.flatten(0, 1) for value in (q_base, k_base, v_base))
        self.assertEqual(
            _flash_values_tensor_4d_batch_heads(
                *values,
                batch=120,
                seq=2,
                head_dim=128,
                dtype=torch.bfloat16,
            ),
            (3, 40),
        )

        mismatched_k = torch.empty((4, 30, 2, 128), dtype=torch.bfloat16).flatten(0, 1)
        self.assertIsNone(
            _flash_values_tensor_4d_batch_heads(
                values[0],
                mismatched_k,
                values[2],
                batch=120,
                seq=2,
                head_dim=128,
                dtype=torch.bfloat16,
            )
        )

    def test_cute_flash_causal_hd64_seeds_carry_measured_bodies(self) -> None:
        """The causal hd64 shapes are won by the paired 16-column score-load
        body with the 4x1 packet (s2048) and with the 8x2 packet at the 16/6
        cadence on a seven-stage K/V ring (s8192), and by the hybrid degree-1
        body with the two-deep chunked PASS2 (s4096); all three are seeded as
        measured so a cold search starts on them, and all three pin the
        dead-tile skip and the staggered walk off (the s8192 body's
        seven-stage ring would otherwise take the stagger's default)."""
        pair_body = {
            FLASH_PIPELINE_FAMILY_KEY: "fa4",
            FLASH_EXP2_PACKET_KEY: "4x1",
            FLASH_E2E_SCHEDULE_KEY: "8/2",
            FLASH_MASKED_E2E_SCHEDULE_KEY: "xu",
            FLASH_E2E_OFFSET_KEY: 4,
            FLASH_E2E_OFFSET0_KEY: 4,
            FLASH_S_LOAD_REP_KEY: 16,
            FLASH_DISC_PIPE_KEY: 1,
            FLASH_SOFTMAX_REGS_KEY: 168,
            FLASH_CORR_REGS_KEY: 104,
            FLASH_OTHER_REGS_KEY: 56,
            FLASH_RESCALE_THRESHOLD_KEY: 32.0,
            FLASH_RESCALE_CHUNK_COLS_KEY: 32,
            FLASH_FIRST_LOAD_ORDER_KEY: 2,
            FLASH_WAIT_HINT_KEY: 10000000,
            FLASH_EPI_TMA_KEY: True,
            FLASH_CAUSAL_KV_ORDER_KEY: "descending",
            FLASH_CAUSAL_LOOP_SPLIT_KEY: True,
            FLASH_CAUSAL_SKIP_DEAD_TILE_KEY: False,
            FLASH_CAUSAL_LPT_L2_SHIFT_KEY: 0,
            FLASH_CAUSAL_STAGGER_KEY: False,
            FLASH_EARLY_PROLOGUE_LOADS_KEY: True,
        }
        long_body = {
            FLASH_PIPELINE_FAMILY_KEY: "fa4",
            FLASH_EXP2_PACKET_KEY: "8x2",
            FLASH_E2E_SCHEDULE_KEY: "16/6",
            FLASH_MASKED_E2E_SCHEDULE_KEY: "xu",
            FLASH_E2E_OFFSET_KEY: 14,
            FLASH_E2E_OFFSET0_KEY: 2,
            FLASH_KV_STAGE_KEY: 7,
            FLASH_S_LOAD_REP_KEY: 16,
            FLASH_DISC_PIPE_KEY: 2,
            FLASH_SOFTMAX_REGS_KEY: 168,
            FLASH_CORR_REGS_KEY: 104,
            FLASH_OTHER_REGS_KEY: 56,
            FLASH_RESCALE_THRESHOLD_KEY: 16.0,
            FLASH_RESCALE_CHUNK_COLS_KEY: 16,
            FLASH_FIRST_LOAD_ORDER_KEY: 4,
            FLASH_WAIT_HINT_KEY: 0,
            FLASH_EPI_TMA_KEY: True,
            FLASH_CAUSAL_KV_ORDER_KEY: "descending",
            FLASH_CAUSAL_LOOP_SPLIT_KEY: True,
            FLASH_CAUSAL_SKIP_DEAD_TILE_KEY: False,
            FLASH_CAUSAL_STAGGER_KEY: False,
            FLASH_EARLY_PROLOGUE_LOADS_KEY: True,
        }
        hybrid_body = {
            FLASH_EXP2_PACKET_KEY: "hybrid_deg1_16x8",
            FLASH_PIPELINE_FAMILY_KEY: "fa4",
            FLASH_E2E_OFFSET_KEY: 0,
            FLASH_E2E_OFFSET0_KEY: 4,
            FLASH_SOFTMAX_REGS_KEY: 200,
            FLASH_CORR_REGS_KEY: 64,
            FLASH_OTHER_REGS_KEY: 48,
            FLASH_RESCALE_THRESHOLD_KEY: 8.0,
            FLASH_RESCALE_CHUNK_COLS_KEY: 8,
            FLASH_FIRST_LOAD_ORDER_KEY: 2,
            FLASH_PRECOMPUTE_QK_DESC_KEY: True,
            FLASH_EPI_TMA_KEY: True,
            FLASH_CAUSAL_KV_ORDER_KEY: "descending",
            FLASH_CAUSAL_LOOP_SPLIT_KEY: True,
            FLASH_CAUSAL_SKIP_DEAD_TILE_KEY: False,
            FLASH_CAUSAL_STAGGER_KEY: False,
            FLASH_EARLY_PROLOGUE_LOADS_KEY: True,
        }
        for num_kv in (16, 32, 64):
            with self.subTest(num_kv=num_kv):
                seeds = flash_attention_seed_configs(
                    64,
                    num_kv,
                    num_bh=64,
                    dtype=torch.bfloat16,
                    is_causal=True,
                    standard_causal_output=True,
                    # The hybrid body's packet is fast_math-only.
                    fast_math=True,
                )
                for body in (pair_body, long_body, hybrid_body):
                    matches = [
                        seed.config
                        for seed in seeds
                        if all(seed.config.get(k) == v for k, v in body.items())
                    ]
                    self.assertEqual(len(matches), 1, body)
                    resolved = resolve_flash_config(
                        64,
                        num_kv,
                        matches[0],
                        dtype=torch.bfloat16,
                        num_bh=64,
                        is_causal=True,
                        standard_causal_output=True,
                        fast_math=True,
                    )
                    self.assertEqual(resolved.pipeline_family, "fa4")
                    self.assertEqual(resolved.exp2_packet, body[FLASH_EXP2_PACKET_KEY])
                    self.assertEqual(
                        resolved.s_load_repetition,
                        body.get(FLASH_S_LOAD_REP_KEY, 32),
                    )
                    self.assertEqual(resolved.corr_regs, body[FLASH_CORR_REGS_KEY])
                    self.assertTrue(resolved.causal_loop_split)
                    self.assertFalse(resolved.causal_skip_dead_tile)
                    self.assertFalse(resolved.causal_stagger)

    def test_cute_flash_dense_hd64_seeds_carry_local_tma_packets(self) -> None:
        """The fa4_local_tma family wins the dense hd64 shapes with a wide exp2
        packet and the measured 16/4 / six-stage / direct-epilogue / FA4-role
        structure, which the family and packet loops alone never seed."""
        measured = {
            FLASH_PIPELINE_FAMILY_KEY: "fa4_local_tma",
            FLASH_E2E_SCHEDULE_KEY: "16/4",
            FLASH_KV_STAGE_KEY: 6,
            FLASH_EPI_TMA_KEY: False,
            FLASH_PERSISTENT_CTAS_PER_SM_KEY: 1,
            FLASH_PERSISTENT_LOOP_KEY: "counted",
            FLASH_ROLE_MAP_KEY: "fa4",
            FLASH_SOFTMAX_DISC_KEY: False,
            FLASH_SPLIT_P_ARRIVE_KEY: True,
            FLASH_DISC_PIPE_KEY: 1,
            FLASH_RESCALE_CHUNK_COLS_KEY: 16,
            FLASH_WAIT_HINT_KEY: 0,
            # The first loads go out ahead of the setup sync.
            FLASH_EARLY_PROLOGUE_LOADS_KEY: True,
        }
        # Threshold 16 where the dtype's largest pinned probability allows it.
        thresholds = {torch.bfloat16: 16.0, torch.float16: 12.0}
        for dtype in (torch.bfloat16, torch.float16):
            measured[FLASH_RESCALE_THRESHOLD_KEY] = thresholds[dtype]
            for num_kv in (16, 32, 64):
                with self.subTest(dtype=dtype, num_kv=num_kv):
                    seeds = flash_attention_seed_configs(
                        64,
                        num_kv,
                        num_bh=64,
                        dtype=dtype,
                        standard_dense_output=True,
                    )
                    local_tma = {
                        seed.config[FLASH_EXP2_PACKET_KEY]: seed.config
                        for seed in seeds
                        if seed.config.get(FLASH_PIPELINE_FAMILY_KEY) == "fa4_local_tma"
                    }
                    self.assertEqual(set(local_tma), {"1x1", "4x2", "8x2"})
                    for packet in ("4x2", "8x2"):
                        config = local_tma[packet]
                        for key, value in measured.items():
                            self.assertEqual(config[key], value, key)
                        resolved = resolve_flash_config(
                            64,
                            num_kv,
                            config,
                            dtype=dtype,
                            num_bh=64,
                            standard_dense_output=True,
                        )
                        self.assertEqual(resolved.pipeline_family, "fa4_local_tma")
                        self.assertEqual(resolved.exp2_packet, packet)
                        self.assertTrue(resolved.persistent)
                        self.assertTrue(resolved.early_prologue_loads)
                        # The seed resolves as written (no knob is coerced).
                        effective = flash_effective_config_values(resolved)
                        for key, value in measured.items():
                            self.assertEqual(effective[key], value, key)
        # The structure is measured on dense hd64 only: causal and hd128
        # lists keep their family seed alone.
        for head_dim, is_causal in ((64, True), (128, False)):
            with self.subTest(head_dim=head_dim, is_causal=is_causal):
                seeds = flash_attention_seed_configs(
                    head_dim,
                    16,
                    num_bh=64,
                    dtype=torch.bfloat16,
                    is_causal=is_causal,
                    standard_dense_output=not is_causal,
                    standard_causal_output=is_causal,
                )
                packets = {
                    seed.config[FLASH_EXP2_PACKET_KEY]
                    for seed in seeds
                    if seed.config.get(FLASH_PIPELINE_FAMILY_KEY) == "fa4_local_tma"
                }
                self.assertLessEqual(packets, {"1x1"})

    def test_cute_flash_bf16_hd64_2cta_seed_uses_validated_schedule(
        self,
    ) -> None:
        configs: list[dict[str, object]] = []
        for num_kv in (32, 256, 384, 2048, 6144):
            seeds = flash_attention_seed_configs(
                64,
                num_kv,
                dtype=torch.bfloat16,
                standard_dense_output=True,
            )
            anchors = [
                seed
                for seed in seeds
                if seed.config[FLASH_PIPELINE_FAMILY_KEY] == "fa4_2cta"
                and seed.config[FLASH_EXP2_PACKET_KEY] == "8x2"
            ]
            self.assertEqual(len(anchors), 1)
            resolved = resolve_flash_config(
                64,
                num_kv,
                anchors[0].config,
                dtype=torch.bfloat16,
                standard_dense_output=True,
            )
            self.assertEqual(resolved.pipeline_family, "fa4_2cta")
            self.assertEqual(resolved.exp2_packet, "8x2")
            configs.append(anchors[0].config)
        self.assertTrue(all(config == configs[0] for config in configs[1:]))

    @memoized_flash_fragments()
    def test_cute_flash_bf16_hd64_2cta_seed_transfers_to_2048(self) -> None:
        spec = ConfigSpec(backend=CuteBackend())
        for block_id, target in enumerate((1, 128, 128)):
            spec.block_sizes.append(BlockSizeSpec(block_id=block_id, size_hint=target))
        enable_cute_flash_search(
            spec,
            head_dim=64,
            num_kv=2048,
            block_size_targets={0: 1, 1: 128, 2: 128},
            dtype=torch.bfloat16,
            standard_dense_output=True,
        )
        spec.compiler_seed_configs = list(
            flash_attention_seed_configs(
                64,
                2048,
                dtype=torch.bfloat16,
                standard_dense_output=True,
            )
        )
        config_gen = ConfigGeneration(spec)
        anchors = [
            config
            for _flat, config in config_gen.seed_flat_config_pairs()
            if config.config[FLASH_PIPELINE_FAMILY_KEY] == "fa4_2cta"
            and config.config[FLASH_EXP2_PACKET_KEY] == "8x2"
        ]
        self.assertEqual(len(anchors), 1)
        anchor = anchors[0]
        canonical_flat, canonical = config_gen.canonicalize_flat(
            config_gen.flatten(anchor)
        )
        self.assertEqual(canonical, anchor)
        self.assertEqual(config_gen.unflatten(canonical_flat), anchor)
        profile = get_effort_profile("full").lfbo_pattern_search
        assert profile is not None
        population = config_gen.random_population(profile.initial_population)
        self.assertEqual(population.count(anchor), 1)
        normalized_seeds = {
            config for _flat, config in config_gen.seed_flat_config_pairs()
        }
        self.assertLessEqual(normalized_seeds, set(population))

    def test_cute_flash_single_kv_tile_excludes_dead_persistent_choice(self) -> None:
        persistent = flash_autotune_fragments(64, 1)[FLASH_PERSISTENT_KEY]
        self.assertIsInstance(persistent, EnumFragment)
        assert isinstance(persistent, EnumFragment)
        self.assertIn(True, persistent.choices)
        self.assertEqual(persistent.search_choices, (False,))

    def test_cute_flash_large_causal_compiler_seeds_project_to_tma(self) -> None:
        spec = ConfigSpec(backend=CuteBackend(), target_device_capability=(10, 3))
        for block_id, target in enumerate((1, 128, 128)):
            spec.block_sizes.append(BlockSizeSpec(block_id=block_id, size_hint=target))
        enable_cute_flash_search(
            spec,
            head_dim=64,
            num_kv=2048,
            block_size_targets={0: 1, 1: 128, 2: 128},
            dtype=torch.bfloat16,
            is_causal=True,
            standard_causal_output=True,
            output_requires_tma=True,
        )

        raw_seeds = flash_attention_seed_configs(
            64,
            2048,
            dtype=torch.bfloat16,
            is_causal=True,
            standard_causal_output=True,
            target_device_capability=spec.target_device_capability,
        )
        raw_snapshots = [dict(seed.config) for seed in raw_seeds]
        expected = _legalize_cute_flash_compiler_seeds(spec, raw_seeds)
        env = MagicMock(config_spec=spec)
        heuristic_seeds = CuteFlashAttentionHeuristic.get_seed_configs(
            env,
            MagicMock(),
        )
        assert heuristic_seeds is not None
        self.assertEqual(heuristic_seeds, expected)
        self.assertEqual([seed.config for seed in raw_seeds], raw_snapshots)

        autotune_seeds = spec.autotune_seed_configs()
        compiler_seeds = [*heuristic_seeds, *autotune_seeds]
        self.assertTrue(compiler_seeds)
        for seed in compiler_seeds:
            resolved = _resolve_cute_flash_config(spec, seed.config)
            self.assertEqual(resolved.pipeline_family, "fa4")
            self.assertTrue(resolved.epi_tma)
            self.assertFalse(resolved.epi_stg)

        spec.compiler_seed_configs = compiler_seeds
        config_gen = ConfigGeneration(spec)
        for _flat, seed in config_gen.seed_flat_config_pairs():
            canonical_flat, canonical = config_gen.canonicalize_flat(
                config_gen.flatten(seed)
            )
            self.assertEqual(canonical, seed)
            self.assertEqual(config_gen.unflatten(canonical_flat), seed)

    def test_cute_flash_bf16_hd64_causal_hybrid_seed_uses_validated_schedule(
        self,
    ) -> None:
        configs: list[dict[str, object]] = []
        for num_kv in (32, 48, 256, 384, 2048, 6144):
            seeds = flash_attention_seed_configs(
                64,
                num_kv,
                dtype=torch.bfloat16,
                is_causal=True,
                standard_causal_output=True,
                fast_math=True,
            )
            # (One item per CTA: the persistent pair's seeds repeat both
            # bodies under its loop form.)
            hybrid = [
                seed
                for seed in seeds
                if seed.config[FLASH_EXP2_PACKET_KEY] == "hybrid_deg1_16x8"
                and not seed.config.get(FLASH_PERSISTENT_KEY)
            ]
            # The packet-loop seed and the measured s4096 body (8-column
            # rescale chunks at threshold 8, TMA epilogue, K-then-V-then-Q
            # load order); both carry the 200/64/48 register split.
            self.assertEqual(len(hybrid), 2)
            self.assertEqual(
                sorted(seed.config[FLASH_RESCALE_CHUNK_COLS_KEY] for seed in hybrid),
                [8, 32],
            )
            self.assertEqual(
                [seed.config[FLASH_CORR_REGS_KEY] for seed in hybrid], [64, 64]
            )
            for seed in hybrid:
                resolved = resolve_flash_config(
                    64,
                    num_kv,
                    seed.config,
                    dtype=torch.bfloat16,
                    is_causal=True,
                    standard_causal_output=True,
                    fast_math=True,
                )
                self.assertEqual(resolved.pipeline_family, "fa4")
                self.assertEqual(resolved.exp2_packet, "hybrid_deg1_16x8")
                self.assertEqual((resolved.e2e_freq, resolved.e2e_res), (16, 8))
                self.assertTrue(resolved.causal_loop_split)
                self.assertEqual(resolved.causal_kv_order, "descending")
            configs.append(tuple(seed.config for seed in hybrid))
        self.assertTrue(all(config == configs[0] for config in configs[1:]))

    def test_cute_flash_dense_degree2_seed_gates(self) -> None:
        def has_degree2_seed(
            head_dim: int = 64,
            num_kv: int = 2048,
            **kwargs: object,
        ) -> bool:
            return any(
                seed.config.get(FLASH_EXP2_PACKET_KEY) == "deg2_16x6"
                for seed in flash_attention_seed_configs(
                    head_dim,
                    num_kv,
                    **kwargs,
                )
            )

        cases = (
            {"standard_dense_output": False},
            {"standard_dense_output": True, "is_causal": True},
            {"standard_dense_output": True, "dtype": torch.bfloat16},
            {"standard_dense_output": True, "head_dim": 128},
            {"standard_dense_output": True, "has_kv_tile_pruning": True},
            {"standard_dense_output": True, "requires_ws_overlap": True},
            {"standard_dense_output": True, "small_biased_candidate": True},
            {
                "standard_dense_output": True,
                "block_size_targets": (1, 64, 128),
            },
            {"standard_dense_output": True, "num_kv": 2},
            {"standard_dense_output": True, "num_kv": 258},
            {"standard_dense_output": True, "num_kv": 2050},
        )
        for case in cases:
            subtest_case = {
                key: str(value) if isinstance(value, torch.dtype) else value
                for key, value in case.items()
            }
            with self.subTest(case=subtest_case):
                case = dict(case)
                head_dim = int(case.pop("head_dim", 64))
                num_kv = int(case.pop("num_kv", 2048))
                # The other gates are tested on the fast_math surface, the only
                # one that offers the packet at all.
                self.assertFalse(
                    has_degree2_seed(head_dim, num_kv, fast_math=True, **case)
                )
        self.assertTrue(has_degree2_seed(standard_dense_output=True, fast_math=True))
        self.assertFalse(has_degree2_seed(standard_dense_output=True))

    def test_cute_flash_degree2_packet_search_is_eligibility_gated(self) -> None:
        def search_choices(
            head_dim: int = 64,
            num_kv: int = 260,
            **kwargs: object,
        ) -> tuple[object, ...]:
            fragment = flash_autotune_fragments(
                head_dim,
                num_kv,
                **kwargs,
            )[FLASH_EXP2_PACKET_KEY]
            self.assertIsInstance(fragment, EnumFragment)
            assert isinstance(fragment, EnumFragment)
            return fragment.search_choices or ()

        self.assertIn(
            "deg2_16x6",
            search_choices(
                dtype=torch.float16, standard_dense_output=True, fast_math=True
            ),
        )
        self.assertIn(
            "deg2_16x6",
            search_choices(
                num_kv=8192,
                dtype=torch.float16,
                is_causal=True,
                standard_causal_output=True,
                fast_math=True,
            ),
        )
        self.assertIn(
            "deg2_16x6",
            search_choices(
                num_kv=256,
                dtype=torch.float16,
                is_causal=True,
                standard_causal_output=True,
                fast_math=True,
            ),
        )
        excluded = (
            {"dtype": torch.float16, "standard_dense_output": False},
            {"dtype": torch.bfloat16, "standard_dense_output": True},
            {"head_dim": 128, "dtype": torch.float16, "standard_dense_output": True},
            {
                "num_kv": 2,
                "dtype": torch.float16,
                "standard_dense_output": True,
            },
            {
                "num_kv": 258,
                "dtype": torch.float16,
                "standard_dense_output": True,
            },
            {"num_kv": 768, "dtype": torch.float16, "is_causal": True},
            {"num_kv": 8192, "dtype": torch.float16, "is_causal": True},
            {
                "num_kv": 8192,
                "dtype": torch.float16,
                "is_causal": True,
                "standard_causal_output": True,
                "has_kv_tile_pruning": True,
            },
        )
        for case in excluded:
            subtest_case = {
                key: str(value) if isinstance(value, torch.dtype) else value
                for key, value in case.items()
            }
            with self.subTest(case=subtest_case):
                case = dict(case)
                head_dim = int(case.pop("head_dim", 64))
                num_kv = int(case.pop("num_kv", 260))
                self.assertNotIn(
                    "deg2_16x6",
                    search_choices(head_dim, num_kv, **{"fast_math": True, **case}),
                )
        # Without the fast_math setting the packet is withheld everywhere.
        self.assertNotIn(
            "deg2_16x6",
            search_choices(dtype=torch.float16, standard_dense_output=True),
        )
        self.assertNotIn(
            "deg2_16x6",
            search_choices(
                num_kv=8192,
                dtype=torch.float16,
                is_causal=True,
                standard_causal_output=True,
            ),
        )

    def test_cute_flash_odd_kv_search_excludes_fa4_only_aliases(self) -> None:
        fragments = flash_autotune_fragments(
            64,
            3,
            dtype=torch.float16,
            is_causal=True,
            standard_causal_output=True,
        )
        family = fragments[FLASH_PIPELINE_FAMILY_KEY]
        assert isinstance(family, EnumFragment)
        self.assertEqual(family.search_choices, ("ws_overlap",))

        for key in (
            FLASH_MASKED_E2E_SCHEDULE_KEY,
            FLASH_E2E_OFFSET_KEY,
            FLASH_E2E_OFFSET0_KEY,
            FLASH_PERSISTENT_KEY,
            FLASH_DISC_PIPE_KEY,
            FLASH_EPI_TMA_KEY,
            FLASH_RESCALE_CHUNK_COLS_KEY,
            FLASH_SOFTMAX_REGS_KEY,
            FLASH_CORR_REGS_KEY,
            FLASH_OTHER_REGS_KEY,
            FLASH_CORR_TILE_SIZE_KEY,
            FLASH_CAUSAL_LPT_SWIZZLE_KEY,
            FLASH_CAUSAL_KV_ORDER_KEY,
            FLASH_ROLE_MAP_KEY,
            FLASH_CAUSAL_LOOP_SPLIT_KEY,
            FLASH_EXP2_PACKET_KEY,
        ):
            with self.subTest(inactive_key=key):
                fragment = fragments[key]
                assert isinstance(fragment, EnumFragment)
                self.assertEqual(fragment.search_choices, (fragment.default(),))

        # The ws_overlap warpgroup body measures both O epilogues (staged
        # coalesced store vs direct per-thread STG) on its two-stage S ring.
        for key in (
            FLASH_S_STAGE_KEY,
            FLASH_KV_STAGE_KEY,
            FLASH_PACKED_REDUCE_KEY,
            FLASH_EPI_STG_KEY,
        ):
            with self.subTest(active_key=key):
                fragment = fragments[key]
                assert isinstance(fragment, EnumFragment)
                self.assertGreater(
                    len(fragment.search_choices or fragment.choices),
                    1,
                )

    @memoized_flash_fragments()
    def test_cute_flash_dense_degree2_seed_is_in_full_initial_population(
        self,
    ) -> None:
        checked_surfaces: set[tuple[object, ...]] = set()
        for num_kv in (48, 256, 260, 516, 768, 1536, 2052, 4096):
            with self.subTest(num_kv=num_kv):
                spec = ConfigSpec(backend=CuteBackend())
                for block_id, target in enumerate((1, 128, 128)):
                    spec.block_sizes.append(
                        BlockSizeSpec(block_id=block_id, size_hint=target)
                    )
                enable_cute_flash_search(
                    spec,
                    head_dim=64,
                    num_kv=num_kv,
                    block_size_targets={0: 1, 1: 128, 2: 128},
                    dtype=torch.float16,
                    standard_dense_output=True,
                    fast_math=True,
                )
                spec.compiler_seed_configs = list(
                    flash_attention_seed_configs(
                        64,
                        num_kv,
                        dtype=torch.float16,
                        standard_dense_output=True,
                        fast_math=True,
                    )
                )
                config_gen = ConfigGeneration(spec)
                seed_pairs = config_gen.seed_flat_config_pairs()
                expected = [
                    config
                    for _flat, config in seed_pairs
                    if config.config[FLASH_EXP2_PACKET_KEY] == "deg2_16x6"
                ]
                self.assertEqual(len(expected), 1)
                degree2 = expected[0]
                self.assertEqual(
                    degree2.config[FLASH_PIPELINE_FAMILY_KEY],
                    "fa4_2cta",
                )
                canonical_flat, canonical = config_gen.canonicalize_flat(
                    config_gen.flatten(degree2)
                )
                self.assertEqual(canonical, degree2)
                self.assertEqual(config_gen.unflatten(canonical_flat), degree2)

                # The flash surface is length-invariant within one legality
                # class: lengths whose flat fragments and normalized seeds are
                # identical yield the same deterministic population prefix, so
                # the expensive population check runs once per distinct
                # surface instead of once per length.
                surface_key = (
                    tuple(repr(fragment) for fragment in config_gen.flat_spec),
                    tuple(config for _flat, config in seed_pairs),
                )
                if surface_key in checked_surfaces:
                    continue
                checked_surfaces.add(surface_key)

                profile = get_effort_profile("full").lfbo_pattern_search
                assert profile is not None
                population = config_gen.random_population(profile.initial_population)
                seed_count = len(config_gen.seed_flat_config_pairs())
                self.assertEqual(population.count(degree2), 1)
                self.assertIn(degree2, population[:seed_count])

    def test_cute_flash_seeds_validated_fp16_causal_packets(
        self,
    ) -> None:
        for num_kv in (32, 256, 512, 768, 4096, 8192):
            with self.subTest(num_kv=num_kv):
                seeds = flash_attention_seed_configs(
                    64,
                    num_kv,
                    dtype=torch.float16,
                    is_causal=True,
                    standard_causal_output=True,
                    fast_math=True,
                )
                self.assertTrue(
                    any(
                        seed.config[FLASH_EXP2_PACKET_KEY] == "hybrid_deg1_16x8"
                        for seed in seeds
                    )
                )
                self.assertTrue(
                    any(
                        seed.config[FLASH_EXP2_PACKET_KEY] == "deg2_16x6"
                        for seed in seeds
                    )
                )

        spec = ConfigSpec(backend=CuteBackend())
        for block_id, target in enumerate((1, 128, 128)):
            spec.block_sizes.append(BlockSizeSpec(block_id=block_id, size_hint=target))
        enable_cute_flash_search(
            spec,
            head_dim=64,
            num_kv=8192,
            block_size_targets={0: 1, 1: 128, 2: 128},
            dtype=torch.float16,
            is_causal=True,
            standard_causal_output=True,
            fast_math=True,
        )
        spec.compiler_seed_configs = list(
            flash_attention_seed_configs(
                64,
                8192,
                dtype=torch.float16,
                is_causal=True,
                standard_causal_output=True,
                fast_math=True,
            )
        )
        normalized = [
            config for _flat, config in ConfigGeneration(spec).seed_flat_config_pairs()
        ]
        packet_families = {
            (
                config.config[FLASH_PIPELINE_FAMILY_KEY],
                config.config[FLASH_EXP2_PACKET_KEY],
            )
            for config in normalized
        }
        self.assertIn(("fa4", "deg2_16x6"), packet_families)
        self.assertIn(("fa4", "hybrid_deg1_16x8"), packet_families)
        self.assertIn(("ws_overlap", "1x1"), packet_families)

    def test_cute_flash_causal_degree2_seed_uses_validated_schedule(self) -> None:
        configs: list[dict[str, object]] = []
        for num_kv in (2, 32, 48, 256, 512, 768, 1536, 4096, 8192):
            with self.subTest(num_kv=num_kv):
                seeds = flash_attention_seed_configs(
                    64,
                    num_kv,
                    dtype=torch.float16,
                    is_causal=True,
                    standard_causal_output=True,
                    fast_math=True,
                )
                # (One item per CTA: the persistent pair's seed repeats the
                # body under its loop form.)
                degree2 = [
                    seed
                    for seed in seeds
                    if seed.config[FLASH_EXP2_PACKET_KEY] == "deg2_16x6"
                    and not seed.config.get(FLASH_PERSISTENT_KEY)
                ]
                self.assertEqual(len(degree2), 1)
                config = degree2[0].config
                self.assertEqual(config[FLASH_PIPELINE_FAMILY_KEY], "fa4")
                self.assertEqual(config[FLASH_E2E_SCHEDULE_KEY], "16/6")
                self.assertEqual(
                    config[FLASH_MASKED_E2E_SCHEDULE_KEY],
                    "16/6",
                )
                resolved = resolve_flash_config(
                    64,
                    num_kv,
                    config,
                    dtype=torch.float16,
                    is_causal=True,
                    standard_causal_output=True,
                    fast_math=True,
                )
                self.assertEqual(resolved.pipeline_family, "fa4")
                self.assertEqual(resolved.exp2_packet, "deg2_16x6")
                self.assertEqual((resolved.e2e_freq, resolved.e2e_res), (16, 6))
                self.assertEqual(
                    (resolved.masked_e2e_freq, resolved.masked_e2e_res),
                    (16, 6),
                )
                configs.append(config)
        self.assertTrue(all(config == configs[0] for config in configs[1:]))

    def test_cute_flash_causal_degree2_seed_gates(self) -> None:
        cases = (
            {},
            # Without the fast_math setting the packet is withheld everywhere.
            {"standard_causal_output": True, "fast_math": False},
            {"dtype": torch.bfloat16, "standard_causal_output": True},
            {"head_dim": 128, "standard_causal_output": True},
            {"has_kv_tile_pruning": True, "standard_causal_output": True},
            {"requires_ws_overlap": True, "standard_causal_output": True},
            {"small_biased_candidate": True, "standard_causal_output": True},
            {
                "block_size_targets": (1, 64, 128),
                "standard_causal_output": True,
            },
        )
        for case in cases:
            subtest_case = {
                key: str(value) if isinstance(value, torch.dtype) else value
                for key, value in case.items()
            }
            with self.subTest(case=subtest_case):
                case = dict(case)
                head_dim = int(case.pop("head_dim", 64))
                self.assertFalse(
                    any(
                        seed.config.get(FLASH_EXP2_PACKET_KEY) == "deg2_16x6"
                        for seed in flash_attention_seed_configs(
                            head_dim,
                            4096,
                            is_causal=True,
                            **{"fast_math": True, **case},
                        )
                    )
                )

    def test_cute_flash_short_causal_keeps_safe_generic_schedule(self) -> None:
        short = flash_autotune_fragments(
            64,
            2,
            dtype=torch.float16,
            is_causal=True,
            standard_causal_output=True,
            fast_math=True,
        )
        transferred = flash_autotune_fragments(
            64,
            48,
            dtype=torch.float16,
            is_causal=True,
            standard_causal_output=True,
            fast_math=True,
        )
        for key in (
            FLASH_CAUSAL_LOOP_SPLIT_KEY,
            FLASH_E2E_SCHEDULE_KEY,
            FLASH_MASKED_E2E_SCHEDULE_KEY,
            FLASH_EXP2_PACKET_KEY,
        ):
            with self.subTest(key=key):
                short_fragment = short[key]
                transferred_fragment = transferred[key]
                assert isinstance(short_fragment, EnumFragment)
                assert isinstance(transferred_fragment, EnumFragment)
                short_active = (
                    short_fragment.choices
                    if short_fragment.search_choices is None
                    else short_fragment.search_choices
                )
                transferred_active = (
                    transferred_fragment.choices
                    if transferred_fragment.search_choices is None
                    else transferred_fragment.search_choices
                )
                self.assertEqual(short_active, transferred_active)

        loop_split = short[FLASH_CAUSAL_LOOP_SPLIT_KEY]
        schedule = short[FLASH_E2E_SCHEDULE_KEY]
        packet = short[FLASH_EXP2_PACKET_KEY]
        assert isinstance(loop_split, EnumFragment)
        assert isinstance(schedule, EnumFragment)
        assert isinstance(packet, EnumFragment)
        self.assertEqual(set(loop_split.search_choices or ()), {False, True})
        self.assertEqual(
            set(schedule.search_choices or ()),
            {"8/2", "16/2", "16/4", "16/6", "16/8", "xu"},
        )
        self.assertIn("deg2_16x6", packet.search_choices or ())

    @memoized_flash_fragments()
    def test_cute_flash_causal_degree2_seed_is_in_full_initial_population(
        self,
    ) -> None:
        checked_surfaces: set[tuple[object, ...]] = set()
        for num_kv in (48, 768, 4096):
            with self.subTest(num_kv=num_kv):
                spec = ConfigSpec(backend=CuteBackend())
                for block_id, target in enumerate((1, 128, 128)):
                    spec.block_sizes.append(
                        BlockSizeSpec(block_id=block_id, size_hint=target)
                    )
                enable_cute_flash_search(
                    spec,
                    head_dim=64,
                    num_kv=num_kv,
                    block_size_targets={0: 1, 1: 128, 2: 128},
                    dtype=torch.float16,
                    is_causal=True,
                    standard_causal_output=True,
                    fast_math=True,
                )
                spec.compiler_seed_configs = list(
                    flash_attention_seed_configs(
                        64,
                        num_kv,
                        dtype=torch.float16,
                        is_causal=True,
                        standard_causal_output=True,
                        fast_math=True,
                    )
                )
                config_gen = ConfigGeneration(spec)
                seed_pairs = config_gen.seed_flat_config_pairs()
                degree2 = [
                    config
                    for _flat, config in seed_pairs
                    if config.config[FLASH_EXP2_PACKET_KEY] == "deg2_16x6"
                    and not config.config.get(FLASH_PERSISTENT_KEY)
                ]
                self.assertEqual(len(degree2), 1)
                expected = degree2[0]
                roundtrip = config_gen.unflatten(config_gen.flatten(expected))
                self.assertEqual(roundtrip, expected)

                # Same length-invariance dedup as the dense variant above: the
                # expensive population check runs once per distinct surface.
                surface_key = (
                    tuple(repr(fragment) for fragment in config_gen.flat_spec),
                    tuple(config for _flat, config in seed_pairs),
                )
                if surface_key in checked_surfaces:
                    continue
                checked_surfaces.add(surface_key)

                profile = get_effort_profile("full").lfbo_pattern_search
                assert profile is not None
                search = PatternSearch.__new__(PatternSearch)
                search.config_spec = spec
                search.config_gen = config_gen
                search.settings = Settings()
                search.log = MagicMock()
                search.initial_population_strategy = (
                    InitialPopulationStrategy.FROM_BEST_AVAILABLE
                )
                search.best_available_pad_random = True
                search.initial_population = profile.initial_population
                search._best_available_seed_configs = []
                search._pinned_finalist_configs = set()
                search._autotune_seed_configs = lambda: ()
                search._find_similar_cached_configs = lambda _max_configs: []
                population = [
                    config_gen.unflatten(flat)
                    for flat in search._generate_initial_population_flat()
                ]
                seed_configs = [
                    config for _flat, config in config_gen.seed_flat_config_pairs()
                ]
                self.assertEqual(population.count(expected), 1)
                self.assertLessEqual(set(seed_configs), set(population))
                self.assertGreaterEqual(len(population), profile.initial_population)
                self.assertEqual(len(set(population)), len(population))
                self.assertIn(expected, search._pinned_finalist_configs)

    @onlyBackends(["cute"])
    def test_cute_flash_attention_seed_heuristic(self) -> None:
        @helion.kernel(backend="cute", static_shapes=True)
        def flash_attn(
            q_in: torch.Tensor,
            k_in: torch.Tensor,
            v_in: torch.Tensor,
        ) -> torch.Tensor:
            m_dim = q_in.size(-2)
            n_dim = k_in.size(-2)
            head_dim = hl.specialize(q_in.size(-1))
            q_view = q_in.reshape([-1, m_dim, head_dim])
            v_view = v_in.reshape([-1, n_dim, head_dim])
            k_view = k_in.reshape([-1, n_dim, head_dim])
            out = torch.empty_like(q_view)
            qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
            for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
                m_i = hl.full(
                    [tile_b, tile_m],
                    float("-inf"),
                    dtype=torch.float32,
                )
                l_i = torch.full_like(m_i, 1.0)
                acc = hl.zeros(
                    [tile_b, tile_m, head_dim],
                    dtype=torch.float32,
                )
                qt = q_view[tile_b, tile_m, :]
                for tile_n in hl.tile(v_view.size(1)):
                    kt = k_view[tile_b, tile_n, :]
                    qk = torch.bmm(
                        qt * qk_scale,
                        kt.transpose(1, 2),
                        torch.float32,
                    )
                    m_ij = torch.maximum(m_i, torch.amax(qk, -1))
                    qk = qk - m_ij[:, :, None]
                    p = torch.exp2(qk)
                    l_ij = torch.sum(p, -1)
                    alpha = torch.exp2(m_i - m_ij)
                    l_i = l_i * alpha + l_ij
                    acc = acc * alpha[:, :, None]
                    vt = v_view[tile_b, tile_n, :]
                    acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
                    m_i = m_ij
                acc = acc / l_i[:, :, None]
                out[tile_b, tile_m, :] = acc.to(out.dtype)
            return out.view(q_in.size())

        @helion.kernel(backend="cute", static_shapes=True)
        def causal_flash_attn(
            q_in: torch.Tensor,
            k_in: torch.Tensor,
            v_in: torch.Tensor,
        ) -> torch.Tensor:
            m_dim = q_in.size(-2)
            n_dim = k_in.size(-2)
            head_dim = hl.specialize(q_in.size(-1))
            q_view = q_in.reshape([-1, m_dim, head_dim])
            v_view = v_in.reshape([-1, n_dim, head_dim])
            k_view = k_in.reshape([-1, n_dim, head_dim])
            out = torch.empty_like(q_view)
            qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
            for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
                m_i = hl.full(
                    [tile_b, tile_m],
                    float("-inf"),
                    dtype=torch.float32,
                )
                l_i = torch.full_like(m_i, 1.0)
                acc = hl.zeros(
                    [tile_b, tile_m, head_dim],
                    dtype=torch.float32,
                )
                qt = q_view[tile_b, tile_m, :]
                for tile_n in hl.tile(v_view.size(1)):
                    kt = k_view[tile_b, tile_n, :]
                    qk = torch.bmm(
                        qt * qk_scale,
                        kt.transpose(1, 2),
                        torch.float32,
                    )
                    qk = torch.where(
                        tile_m.index[None, :, None] >= tile_n.index[None, None, :],
                        qk,
                        float("-inf"),
                    )
                    m_ij_keepdim = torch.maximum(
                        m_i[:, :, None],
                        torch.amax(qk, -1, keepdim=True),
                    )
                    qk = qk - m_ij_keepdim
                    m_ij = m_ij_keepdim.squeeze(-1)
                    p = torch.exp2(qk)
                    l_ij = torch.sum(p, -1)
                    alpha = torch.exp2(m_i - m_ij)
                    l_i = l_i * alpha + l_ij
                    acc = acc * alpha[:, :, None]
                    vt = v_view[tile_b, tile_n, :]
                    acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
                    m_i = m_ij
                acc = acc / l_i[:, :, None]
                out[tile_b, tile_m, :] = acc.to(out.dtype)
            return out.view(q_in.size())

        heuristic = CuteFlashAttentionHeuristic

        def assert_all_legal_seeds(
            config_spec: ConfigSpec, ranked: list[helion.Config]
        ) -> None:
            self.assertEqual(ranked, config_spec.autotune_seed_configs())

        fp16_args = tuple(
            torch.randn(
                2,
                32,
                1024,
                64,
                dtype=torch.float16,
                device=DEVICE,
            )
            for _ in range(3)
        )
        bound = flash_attn.bind(fp16_args)
        self.assertIn(
            CuteFlashAttentionHeuristic.name,
            bound.config_spec.autotuner_heuristics,
        )
        self.assertTrue(
            heuristic.is_eligible(
                bound.env,
                bound.host_function.device_ir,
            )
        )
        ranked = heuristic.get_seed_configs(
            bound.env,
            bound.host_function.device_ir,
        )
        assert ranked
        assert_all_legal_seeds(bound.config_spec, ranked)
        self.assertEqual(
            heuristic.get_seed_config(
                bound.env,
                bound.host_function.device_ir,
            ),
            ranked[0],
        )
        self.assertEqual(ranked[0].config["block_sizes"], [1, 128, 128])
        self.assertEqual(bound.config_spec.compiler_seed_configs, ranked)
        self.assertIsNone(bound.config_spec.compiler_default_config)

        transferred_prefixes: list[list[helion.Config]] = []
        for seq_len in (49_152, 98_304):
            args = tuple(
                torch.empty(
                    1,
                    1,
                    seq_len,
                    64,
                    dtype=torch.bfloat16,
                    device=DEVICE,
                )
                for _ in range(3)
            )
            transferred = flash_attn.bind(args)
            transferred_ranked = heuristic.get_seed_configs(
                transferred.env,
                transferred.host_function.device_ir,
            )
            assert transferred_ranked
            assert_all_legal_seeds(transferred.config_spec, transferred_ranked)
            transferred_prefixes.append(transferred_ranked)
        self.assertEqual(transferred_prefixes[0], transferred_prefixes[1])

        causal_bound = causal_flash_attn.bind(fp16_args)
        causal_ranked = heuristic.get_seed_configs(
            causal_bound.env,
            causal_bound.host_function.device_ir,
        )
        assert causal_ranked
        assert_all_legal_seeds(causal_bound.config_spec, causal_ranked)
        self.assertIn(
            CuteFlashAttentionHeuristic.name,
            causal_bound.config_spec.autotuner_heuristics,
        )
        self.assertNotIn(
            "cute_flash_attention_causal_lpt",
            causal_bound.config_spec.autotuner_heuristics,
        )

        hd128_args = tuple(
            torch.empty(
                1,
                1,
                32_768,
                128,
                dtype=torch.bfloat16,
                device=DEVICE,
            )
            for _ in range(3)
        )
        for kernel in (flash_attn, causal_flash_attn):
            hd128_bound = kernel.bind(hd128_args)
            hd128_ranked = heuristic.get_seed_configs(
                hd128_bound.env,
                hd128_bound.host_function.device_ir,
            )
            assert hd128_ranked
            assert_all_legal_seeds(hd128_bound.config_spec, hd128_ranked)

        geometry_args = tuple(
            torch.empty(
                3,
                40,
                128,
                128,
                dtype=torch.bfloat16,
                device=DEVICE,
            )
            for _ in range(3)
        )
        geometry_bound = flash_attn.bind(geometry_args)
        self.assertEqual(geometry_bound.config_spec._cute_flash_num_bh, 120)
        self.assertEqual(geometry_bound.config_spec._cute_flash_tensor_4d_heads, 40)
        self.assertFalse(geometry_bound.config_spec._cute_flash_supports_tensor_4d_tma)

        clc_geometry_args = tuple(
            torch.empty(
                3,
                40,
                1024,
                64,
                dtype=torch.bfloat16,
                device=DEVICE,
            )
            for _ in range(3)
        )
        clc_geometry_bound = flash_attn.bind(clc_geometry_args)
        self.assertEqual(clc_geometry_bound.config_spec._cute_flash_num_bh, 120)
        self.assertEqual(clc_geometry_bound.config_spec._cute_flash_tensor_4d_heads, 40)
        self.assertFalse(
            clc_geometry_bound.config_spec._cute_flash_supports_tensor_4d_tma
        )
        geometry_generation = clc_geometry_bound.config_spec.create_config_generation()
        clc_index = geometry_generation._key_to_flat_indices[
            FLASH_CLC_HEADS_PER_BATCH_KEY
        ][0][0]
        clc_fragment = geometry_generation.flat_spec[clc_index]
        self.assertIsInstance(clc_fragment, EnumFragment)
        assert isinstance(clc_fragment, EnumFragment)
        self.assertLessEqual(
            {1, 3, 40, 120},
            set(clc_fragment.search_choices or clc_fragment.choices),
        )

        large_output_args = tuple(
            torch.empty(
                8,
                32,
                262_144,
                64,
                dtype=torch.bfloat16,
                device="meta",  # @ignore-device-lint
            )
            for _ in range(3)
        )
        for kernel in (flash_attn, causal_flash_attn):
            large_bound = kernel.bind(large_output_args)
            spec = large_bound.config_spec
            self.assertTrue(spec._cute_flash_output_requires_tma)
            large_ranked = heuristic.get_seed_configs(
                large_bound.env,
                large_bound.host_function.device_ir,
            )
            assert large_ranked
            assert_all_legal_seeds(spec, large_ranked)
            for seed in large_ranked:
                resolved = _resolve_cute_flash_config(spec, seed.config)
                self.assertIn(resolved.pipeline_family, ("fa4", "fa4_2cta"))
                self.assertTrue(resolved.epi_tma)
                self.assertFalse(resolved.epi_stg)

        fp32_args = tuple(
            torch.randn(
                2,
                32,
                1024,
                64,
                dtype=torch.float32,
                device=DEVICE,
            )
            for _ in range(3)
        )
        fp32_bound = flash_attn.bind(fp32_args)
        self.assertFalse(
            heuristic.is_eligible(
                fp32_bound.env,
                fp32_bound.host_function.device_ir,
            )
        )
        self.assertNotIn(
            CuteFlashAttentionHeuristic.name,
            fp32_bound.config_spec.autotuner_heuristics,
        )

        with patch_cute_mma_support(default_cute_mma_support(tcgen05_f16bf16=False)):
            unsupported_args = tuple(
                torch.randn(
                    1,
                    16,
                    512,
                    64,
                    dtype=torch.float16,
                    device=DEVICE,
                )
                for _ in range(3)
            )
            unsupported_bound = flash_attn.bind(unsupported_args)
            self.assertFalse(
                heuristic.is_eligible(
                    unsupported_bound.env,
                    unsupported_bound.host_function.device_ir,
                )
            )
            self.assertNotIn(
                CuteFlashAttentionHeuristic.name,
                unsupported_bound.config_spec.autotuner_heuristics,
            )

    @onlyBackends(["cute"])
    def test_cute_tcgen05_full_tile_ffi_seed_config(self) -> None:
        # The generalized FFI direct-entry seed drives ANY eligible bf16
        # full-tile CtaGroup.TWO matmul (it replaced the bank of per-shape
        # ``_target{N}`` seeds). The seed itself now lives on the
        # ConfigSpec/CuteTcgen05Config and is emitted into the autotuner
        # population by ``CuteTcgen05ClusterM2FfiHeuristic``; it is no longer
        # part of ``autotune_seed_configs()`` (that chain is now only the
        # c-input family). This asserts the eligibility gate + the generalized
        # seed envelope plus the surviving search projection behavior.
        kernel = fresh(cute_matmul_mma)

        args = (
            torch.empty([1024, 1024], device=DEVICE, dtype=torch.bfloat16),
            torch.empty([1024, 4096], device=DEVICE, dtype=torch.bfloat16),
        )
        with (
            patch_cute_mma_support(),
            patch(
                "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
                return_value=132,
            ),
            patch.object(
                target_facts, "per_cta_smem_capacity_bytes", return_value=232448
            ),
        ):
            bound = kernel.bind(args)
        spec = bound.config_spec
        self.assertTrue(seeds.full_tile_direct_entry_seed_eligible(spec.tcgen05))
        seed_config = seeds.full_tile_direct_entry_seed_config(spec.tcgen05)
        self.assertIsNotNone(seed_config)
        seed = seed_config.config
        self.assertIs(seed[TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY], True)
        self.assertEqual(
            seed[TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY],
            Tcgen05LayoutStrategy.EXPLICIT_EPI_TILE.value,
        )
        bk = seeds.full_tile_direct_entry_seed_bk(spec.tcgen05)
        self.assertEqual(bk, 128)
        # K=1024 also takes 64-deep tiles: the seed runs the same AB bytes as
        # six 64-deep stages (nvjet's 64x6 staging).
        self.assertEqual(
            seed["block_sizes"],
            [TCGEN05_TWO_CTA_BLOCK_M, TCGEN05_TWO_CTA_BLOCK_N, 64],
        )
        self.assertEqual(seed["tcgen05_ab_stages"], 6)
        self.assertEqual(seed["tcgen05_cluster_m"], 2)
        self.assertEqual(seed["tcgen05_cluster_n"], 1)
        self.assertEqual(seed["tcgen05_c_stages"], 2)
        self.assertEqual(seed["num_warps"], 8)
        self.assertEqual(seed["pid_type"], "persistent_interleaved")
        self.assertEqual(seed[TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_M_KEY], 128)
        self.assertEqual(seed[TCGEN05_LAYOUT_OVERRIDES_EPI_TILE_N_KEY], 32)
        self.assertEqual(seed[TCGEN05_LAYOUT_OVERRIDES_D_STORE_BOX_N_KEY], 32)
        self.assertIs(seed[TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY], True)

        # An ordinary cluster_m=2 candidate remains on the DEFAULT-layout path
        # so the autotuner can measure it independently from the FFI seed.
        default_cluster_m2_config = helion.Config(
            block_sizes=[256, 256, 128],
            indexing=["tensor_descriptor", "tensor_descriptor", "tensor_descriptor"],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
        )
        bound.config_spec.normalize(default_cluster_m2_config, _fix_invalid=True)
        self.assertIs(
            default_cluster_m2_config.config[TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY],
            False,
        )
        self.assertEqual(
            default_cluster_m2_config.config["block_sizes"],
            [TCGEN05_TWO_CTA_BLOCK_M, TCGEN05_TWO_CTA_BLOCK_N, bk],
        )

        # The clustered scheduler still assigns physical cluster M/N to work-tile
        # coordinates 0/1. Autotuning repairs an alternate loop order to the
        # default; an explicit user config gets a clear validation error.
        clustered_alt_order = helion.Config.from_dict(default_cluster_m2_config.config)
        clustered_alt_order.config["loop_orders"] = [[1, 0]]
        bound.config_spec.normalize(clustered_alt_order, _fix_invalid=True)
        self.assertEqual(clustered_alt_order.config["tcgen05_cluster_m"], 2)
        self.assertEqual(clustered_alt_order.loop_orders, [[0, 1]])

        clustered_alt_order.config["loop_orders"] = [[1, 0]]
        with self.assertRaisesRegex(
            helion.exc.InvalidConfig,
            r"non-default loop_orders require tcgen05 cluster shape \(1, 1\)",
        ):
            bound.config_spec.normalize(clustered_alt_order)

        # An explicit FFI request still projects onto the generalized seed.
        requested_ffi_config = helion.Config(
            block_sizes=[256, 256, 128],
            indexing=["tensor_descriptor", "tensor_descriptor", "tensor_descriptor"],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            **{TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY: True},
        )
        bound.config_spec.normalize(requested_ffi_config, _fix_invalid=True)
        self.assertIs(
            requested_ffi_config.config[TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY], True
        )
        self.assertEqual(
            requested_ffi_config.config["block_sizes"], seed["block_sizes"]
        )
        self.assertEqual(requested_ffi_config.config["tcgen05_ab_stages"], 6)

        # With the automatic CTA group, ab > 3 still requires the FFI stage
        # envelope. The explicit paired family must not relax these defaults:
        # search repair clamps them to 3, and explicit invalid configs reject.
        def _non_seed_stage_config(requested_ab_stages: int) -> helion.Config:
            return helion.Config(
                block_sizes=[256, 256, 64],
                indexing=[
                    "tensor_descriptor",
                    "tensor_descriptor",
                    "tensor_descriptor",
                ],
                pid_type="persistent_interleaved",
                tcgen05_cluster_m=1,
                tcgen05_cluster_n=1,
                tcgen05_ab_stages=requested_ab_stages,
            )

        for requested_ab_stages in (4, 5, 6):
            with self.subTest(requested_ab_stages=requested_ab_stages):
                fixed = _non_seed_stage_config(requested_ab_stages)
                bound.config_spec.normalize(fixed, _fix_invalid=True)
                self.assertEqual(fixed.config["tcgen05_ab_stages"], 3)

                with self.assertRaisesRegex(
                    helion.exc.InvalidConfig,
                    "tcgen05_ab_stages > 3 is only supported",
                ):
                    bound.config_spec.normalize(
                        _non_seed_stage_config(requested_ab_stages)
                    )

        # ab=6 IS accepted on the FFI direct-entry path at bk=64 with c=4: that
        # is the (ab=6, c=4) tuple ``TCGEN05_DIRECT_ENTRY_STAGE_TUPLES_BY_BK``
        # admits for bk=64. Plain normalize (no ``_fix_invalid``) leaves it at 6.
        ffi_direct_entry_ab6 = helion.Config(
            block_sizes=[256, 256, 64],
            indexing=["tensor_descriptor", "tensor_descriptor", "tensor_descriptor"],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=6,
            tcgen05_c_stages=4,
            **{TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY: True},
        )
        bound.config_spec.normalize(ffi_direct_entry_ab6)
        self.assertEqual(ffi_direct_entry_ab6.config["tcgen05_ab_stages"], 6)

        # ab=6 is rejected for bk=128 even on the FFI direct-entry path: bk=128
        # only admits the (ab=3, c=2) tuple.
        ffi_direct_entry_ab6_bk128 = helion.Config(
            block_sizes=[256, 256, 128],
            indexing=["tensor_descriptor", "tensor_descriptor", "tensor_descriptor"],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=6,
            tcgen05_c_stages=4,
            **{TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY: True},
        )
        with self.assertRaisesRegex(
            helion.exc.InvalidConfig, "tcgen05_ab_stages > 3 is only supported"
        ):
            bound.config_spec.normalize(ffi_direct_entry_ab6_bk128)

        search_ab_stages_fragment = surface.optional_fragments(
            bound.config_spec.tcgen05, for_search=True
        )["tcgen05_ab_stages"]
        self.assertIsInstance(search_ab_stages_fragment, IntegerFragment)
        # The global fragment also represents explicit paired-CTA pipelines.
        # Automatic and FFI configs still obey the rejection checks above.
        self.assertTrue(
            surface.paired_pipeline_search_enabled(spec._cute_tcgen05_config)
        )
        self.assertEqual(
            search_ab_stages_fragment.high,
            paired_pipeline_max_ab_stages(
                spec._cute_tcgen05_config.pipeline_smem_facts
            ),
        )

        @helion.kernel(backend="cute")
        def cute_matmul_mma_no_ab3_budget(
            x: torch.Tensor, y: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = acc.to(x.dtype)
            return out

        with (
            patch_cute_mma_support(),
            patch(
                "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
                return_value=132,
            ),
            patch.object(
                target_facts, "per_cta_smem_capacity_bytes", return_value=232448
            ),
            patch.object(
                target_facts,
                "per_cta_ab_smem_budget_bytes",
                return_value=0,
            ),
        ):
            no_ab3_budget_bound = cute_matmul_mma_no_ab3_budget.bind(args)
        # A missing legacy AB budget disables the generalized FFI seed. The
        # separate paired-CTA proof still has a known raw capacity here, so its
        # deeper choices remain represented by the shared search fragment.
        self.assertFalse(
            seeds.full_tile_direct_entry_seed_eligible(
                no_ab3_budget_bound.config_spec.tcgen05
            )
        )
        no_budget_ab_stages_fragment = surface.optional_fragments(
            no_ab3_budget_bound.config_spec.tcgen05, for_search=True
        )["tcgen05_ab_stages"]
        self.assertIsInstance(no_budget_ab_stages_fragment, IntegerFragment)
        self.assertTrue(
            surface.paired_pipeline_search_enabled(
                no_ab3_budget_bound.config_spec._cute_tcgen05_config
            )
        )
        self.assertEqual(
            no_budget_ab_stages_fragment.high,
            paired_pipeline_max_ab_stages(
                no_ab3_budget_bound.config_spec._cute_tcgen05_config.pipeline_smem_facts
            ),
        )

        # An fp16 matmul IS eligible for the FFI seed: the direct-entry TMA
        # descriptors / SMEM layout / epilogue tile are dtype-general for any
        # 16-bit operand, so fp16 (matching operand dtypes) at a structurally
        # valid shape is admitted exactly like bf16. Only fp32 stays excluded.
        fp16_args = (
            torch.empty([1024, 1024], device=DEVICE, dtype=torch.float16),
            torch.empty([1024, 4096], device=DEVICE, dtype=torch.float16),
        )
        with (
            patch_cute_mma_support(),
            patch(
                "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
                return_value=132,
            ),
            patch.object(
                target_facts, "per_cta_smem_capacity_bytes", return_value=232448
            ),
        ):
            fp16_bound = kernel.bind(fp16_args)
        self.assertTrue(
            seeds.full_tile_direct_entry_seed_eligible(fp16_bound.config_spec.tcgen05)
        )
        self.assertIsNotNone(
            seeds.full_tile_direct_entry_seed_config(fp16_bound.config_spec.tcgen05)
        )

    @onlyBackends(["cute"])
    def test_cute_tcgen05_full_tile_ffi_seed_rejects_structurally_invalid_shape(
        self,
    ) -> None:
        # The structural shape guard for the generalized FFI seed lives entirely
        # in ``tcgen05_config.seeds.full_tile_direct_entry_seed_eligible`` (the
        # per-shape TargetN codegen gate and the runtime direct-entry validator
        # were removed). A shape whose N is not a multiple of the 256
        # CtaGroup.TWO CTA tile is not a full-tile matmul, so the seed must be
        # ineligible and emit no config even though the dtype is a supported
        # 16-bit type.
        # N = 4080 is not divisible by the 256 CTA tile -> edge tile, not a
        # full-tile CtaGroup.TWO matmul.
        invalid_args = (
            torch.empty([4096, 4096], device=DEVICE, dtype=torch.bfloat16),
            torch.empty([4096, 4080], device=DEVICE, dtype=torch.bfloat16),
        )
        with (
            patch_cute_mma_support(),
            patch(
                "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
                return_value=132,
            ),
        ):
            invalid_bound = fresh(cute_matmul_mma).bind(invalid_args)
        spec = invalid_bound.config_spec
        self.assertFalse(seeds.full_tile_direct_entry_seed_eligible(spec.tcgen05))
        self.assertIsNone(seeds.full_tile_direct_entry_seed_config(spec.tcgen05))

    @onlyBackends(["cute"])
    def test_cute_tcgen05_cluster_m2_edge_k_tail_tiles(self) -> None:
        valid_tail = Tcgen05ClusterM2SearchConstraints(
            static_k=5000,
            max_k_tiles=TCGEN05_TWO_CTA_MAX_K_TILES,
            allow_edge_k_tail_family=True,
        )
        self.assertTrue(
            repair.cluster_m2_bk_is_valid(
                TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K,
                valid_tail,
            )
        )
        self.assertTrue(
            repair.cluster_m2_bk_is_valid(
                TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_K,
                valid_tail,
            )
        )
        # K = 192 is a tile of 128 and a tail, or three whole tiles of 64.
        for static_k, valid in ((64, ()), (128, (64,)), (192, (64, 128))):
            with self.subTest(static_k=static_k):
                constraints = Tcgen05ClusterM2SearchConstraints(
                    static_k=static_k,
                    max_k_tiles=TCGEN05_TWO_CTA_MAX_K_TILES,
                    allow_edge_k_tail_family=True,
                )
                tiles = tuple(
                    bk
                    for bk in (32, 64, 128, 256)
                    if repair.cluster_m2_bk_is_valid(bk, constraints)
                )
                self.assertEqual(tiles, valid)

        k_fragment = MagicMock()
        k_fragment.low = 16
        k_fragment.high = TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K
        state = CuteTcgen05Config(MagicMock())
        state.cluster_m2_search_constraints = Tcgen05ClusterM2SearchConstraints(
            static_k=128,
            max_k_tiles=TCGEN05_TWO_CTA_MAX_K_TILES,
            allow_edge_k_tail_family=True,
        )
        env = MagicMock()
        env.config_spec._cute_tcgen05_config = state
        with (
            patch.object(
                facts,
                "_matmul_block_fragments",
                return_value=(MagicMock(), MagicMock(), k_fragment),
            ),
            patch.object(facts, "_matmul_block_indices", return_value=(0, 1, 2)),
        ):
            self.assertEqual(seeds.cluster_m2_seed_bk_choices(state), ())
            self.assertIsNone(CuteTcgen05ClusterM2Heuristic._select_bk(env))

    @onlyBackends(["cute"])
    def test_cute_tcgen05_cluster_m2_seed_heuristic_for_edge_k_tail_family(
        self,
    ) -> None:
        # (the seeds' rings are priced on the device's shared memory: pinned
        # to a GB300's, as the capability is)
        smem = patch.object(
            target_facts, "per_cta_smem_capacity_bytes", return_value=232448
        )
        smem.start()
        self.addCleanup(smem.stop)
        args = (
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
        )
        with (
            patch_cute_mma_support(),
            patch(
                "helion.runtime.kernel.target_device_capability",
                return_value=(10, 0),
            ),
            patch(
                "helion._compiler.compile_environment.target_device_capability",
                return_value=(10, 0),
            ),
            patch("helion.language.loops.use_tileir_tunables", return_value=False),
            patch("helion.language.loops._supports_warp_specialize", return_value=True),
            patch("helion._compat._supports_tensor_descriptor", return_value=True),
        ):
            bound = fresh(cute_matmul_bias_residual_gelu).bind(args)

        spec = bound.config_spec
        (
            expected_clc_aux_tma_range_flattens,
            expected_clc_aux_tma_range_multi_buffers,
            expected_clc_aux_tma_range_warp_specializes,
        ) = self._expected_clc_aux_tma_range_knobs(spec)
        self.assertIn(CuteTcgen05ClusterM2Heuristic.name, spec.autotuner_heuristics)
        self.assertTrue(spec.tcgen05.exact_shape_aux_kernel_detected)
        constraints = spec.tcgen05.cluster_m2_search_constraints
        assert constraints is not None
        self.assertTrue(constraints.allow_edge_k_tail_family)
        self.assertIn("persistent_interleaved", spec.allowed_pid_types)
        flat_keys = {key for key, _count, _is_sequence in spec.flat_key_layout()}
        self.assertIn(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY, flat_keys)
        self.assertIn(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY, flat_keys)
        direct_seed = CuteTcgen05ClusterM2Heuristic.get_seed_config(
            bound.env, bound.host_function.device_ir
        ).config
        self._assert_cute_tcgen05_edge_k_tail_seed_overrides(direct_seed)
        raw_seeded = [
            config.config
            for config in spec.compiler_seed_configs
            if config.config.get("tcgen05_cluster_m") == 2
        ]
        self.assertEqual(len(raw_seeded), 9)
        raw_seed = next(
            config
            for config in raw_seeded
            if config.get("tcgen05_strategy")
            != Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
        )
        raw_scheduler_seed = next(
            config
            for config in raw_seeded
            if config.get("tcgen05_strategy")
            == Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
            and TCGEN05_AUX_LOAD_MODE_CONFIG_KEY not in config
        )
        raw_aux_tma_seed = next(
            config
            for config in raw_seeded
            if config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY) == TCGEN05_AUX_LOAD_MODE_TMA
        )
        raw_clc_seeds = [
            config
            for config in raw_seeded
            if config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
            == Tcgen05PersistenceModel.CLC_PERSISTENT.value
        ]
        self.assertEqual(len(raw_clc_seeds), 6)
        raw_wide_clc_aux_tma_seed = next(
            config
            for config in raw_clc_seeds
            if config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY) == TCGEN05_AUX_LOAD_MODE_TMA
            and config["block_sizes"][1] == TCGEN05_TWO_CTA_BLOCK_N
            and config["block_sizes"][2] == TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K
        )
        # The half-depth K tile twins of that seed: the ring as deep as fits
        # beside the producer warp's rings, the plain raster, on the 2x1 pair
        # and on the 2x2 cluster (5000 columns are an even 20 tiles of 256).
        # The 2x2 twin again at the (128, 32) subtile, which narrows the
        # producer's ring and the C ring and so holds one more AB stage.
        raw_half_depth_clc_seeds = [
            config
            for config in raw_clc_seeds
            if config["block_sizes"][2] == TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K
        ]
        raw_deep_clc_aux_tma_seeds = [
            config
            for config in raw_half_depth_clc_seeds
            if config.get("tcgen05_epi_subtile_n") is None
        ]
        self.assertEqual(
            [seed.get("tcgen05_cluster_n", 1) for seed in raw_deep_clc_aux_tma_seeds],
            [1, 2],
        )
        (raw_narrow_subtile_seed,) = (
            config
            for config in raw_half_depth_clc_seeds
            if config.get("tcgen05_epi_subtile_n") is not None
        )
        self.assertEqual(raw_narrow_subtile_seed["tcgen05_epi_subtile_n"], 32)
        self.assertEqual(raw_narrow_subtile_seed["tcgen05_cluster_n"], 2)
        deep_ab_stages = repair.aux_tma_edge_pair_ab_stages(
            spec._cute_tcgen05_config, dict(raw_deep_clc_aux_tma_seeds[0])
        )
        assert deep_ab_stages is not None
        self.assertGreater(deep_ab_stages, TCGEN05_TWO_CTA_EDGE_K_TAIL_AB_STAGES)
        self.assertEqual(
            raw_narrow_subtile_seed["tcgen05_ab_stages"], deep_ab_stages + 1
        )
        self.assertEqual(
            {
                key: value
                for key, value in raw_narrow_subtile_seed.items()
                if key not in ("tcgen05_epi_subtile_n", "tcgen05_ab_stages")
            },
            {
                key: value
                for key, value in raw_deep_clc_aux_tma_seeds[1].items()
                if key != "tcgen05_ab_stages"
            },
        )
        for deep_seed in raw_deep_clc_aux_tma_seeds:
            self.assertEqual(
                deep_seed["block_sizes"][:2],
                [TCGEN05_TWO_CTA_BLOCK_M, TCGEN05_TWO_CTA_BLOCK_N],
            )
            self.assertEqual(deep_seed["tcgen05_ab_stages"], deep_ab_stages)
            self.assertEqual(deep_seed["l2_groupings"], [1])
            self.assertEqual(
                deep_seed["tcgen05_acc_stages"],
                TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_ACC_STAGES,
            )
            self.assertEqual(
                deep_seed[TCGEN05_AUX_LOAD_MODE_CONFIG_KEY], TCGEN05_AUX_LOAD_MODE_TMA
            )
            self.assertEqual(
                deep_seed["range_flattens"], expected_clc_aux_tma_range_flattens
            )
        raw_narrow_clc_aux_tma_seed = next(
            config
            for config in raw_clc_seeds
            if config["block_sizes"][1] == TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_N
        )
        self.assertEqual(
            raw_seed["block_sizes"],
            [
                TCGEN05_TWO_CTA_BLOCK_M,
                TCGEN05_TWO_CTA_BLOCK_N,
                TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K,
            ],
        )
        self.assertEqual(raw_seed["pid_type"], "persistent_interleaved")
        self._assert_cute_tcgen05_edge_k_tail_seed_overrides(raw_seed)
        self.assertEqual(
            raw_seed["indexing"], ["tensor_descriptor"] * spec.indexing.length
        )
        self._assert_cute_tcgen05_edge_k_tail_seed_overrides(
            raw_scheduler_seed,
            expected_l2_swizzle_size=(
                TCGEN05_TWO_CTA_EDGE_K_TAIL_SCHEDULER_L2_SWIZZLE_SIZE
            ),
        )
        self.assertEqual(raw_scheduler_seed["tcgen05_warp_spec_scheduler_warps"], 1)
        self.assertEqual(raw_scheduler_seed["tcgen05_warp_spec_c_input_warps"], 1)
        self.assertEqual(
            raw_aux_tma_seed["tcgen05_strategy"],
            Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value,
        )
        self.assertEqual(raw_aux_tma_seed["tcgen05_warp_spec_scheduler_warps"], 1)
        self.assertEqual(raw_aux_tma_seed["tcgen05_warp_spec_c_input_warps"], 1)
        self.assertEqual(
            raw_aux_tma_seed[TCGEN05_AUX_LOAD_MODE_CONFIG_KEY],
            TCGEN05_AUX_LOAD_MODE_TMA,
        )

        c_input_seeds = [
            config.config
            for config in spec.autotune_seed_configs()
            if config.config.get("tcgen05_warp_spec_c_input_warps") == 1
        ]
        self.assertEqual(len(c_input_seeds), 8)
        c_input_seed = next(
            seed
            for seed in c_input_seeds
            if seed.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY) != TCGEN05_AUX_LOAD_MODE_TMA
        )
        aux_tma_seed = next(
            seed
            for seed in c_input_seeds
            if seed.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY) == TCGEN05_AUX_LOAD_MODE_TMA
        )
        self.assertEqual(
            c_input_seed["tcgen05_strategy"],
            Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value,
        )
        self.assertEqual(c_input_seed["tcgen05_warp_spec_scheduler_warps"], 1)
        self.assertEqual(c_input_seed["tcgen05_warp_spec_c_input_warps"], 1)
        self.assertEqual(
            c_input_seed["block_sizes"],
            [
                TCGEN05_TWO_CTA_BLOCK_M,
                TCGEN05_TWO_CTA_BLOCK_N,
                TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K,
            ],
        )
        self._assert_cute_tcgen05_edge_k_tail_seed_overrides(
            c_input_seed,
            expected_l2_swizzle_size=(
                TCGEN05_TWO_CTA_EDGE_K_TAIL_SCHEDULER_L2_SWIZZLE_SIZE
            ),
        )
        self.assertEqual(
            c_input_seed["indexing"], ["tensor_descriptor"] * spec.indexing.length
        )
        self.assertEqual(aux_tma_seed["block_sizes"], c_input_seed["block_sizes"])
        self.assertEqual(aux_tma_seed["pid_type"], c_input_seed["pid_type"])
        self.assertEqual(
            aux_tma_seed[TCGEN05_AUX_LOAD_MODE_CONFIG_KEY], TCGEN05_AUX_LOAD_MODE_TMA
        )
        self.assertEqual(
            raw_wide_clc_aux_tma_seed["l2_groupings"],
            [TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_L2_GROUPING],
        )
        self.assertEqual(
            raw_wide_clc_aux_tma_seed["tcgen05_acc_stages"],
            TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_ACC_STAGES,
        )
        self.assertEqual(
            raw_wide_clc_aux_tma_seed["range_flattens"],
            expected_clc_aux_tma_range_flattens,
        )
        self.assertEqual(
            raw_wide_clc_aux_tma_seed["range_multi_buffers"],
            expected_clc_aux_tma_range_multi_buffers,
        )
        self.assertEqual(
            raw_wide_clc_aux_tma_seed["range_warp_specializes"],
            expected_clc_aux_tma_range_warp_specializes,
        )
        self.assertEqual(
            raw_narrow_clc_aux_tma_seed["block_sizes"],
            [
                TCGEN05_TWO_CTA_BLOCK_M,
                TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_N,
                TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_K,
            ],
        )
        self.assertEqual(
            raw_narrow_clc_aux_tma_seed["l2_groupings"],
            [TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_L2_GROUPING],
        )
        self.assertEqual(
            raw_narrow_clc_aux_tma_seed["tcgen05_acc_stages"],
            TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_ACC_STAGES,
        )
        self.assertEqual(
            raw_narrow_clc_aux_tma_seed["range_flattens"],
            expected_clc_aux_tma_range_flattens,
        )
        self.assertEqual(
            raw_narrow_clc_aux_tma_seed["range_multi_buffers"],
            expected_clc_aux_tma_range_multi_buffers,
        )
        self.assertEqual(
            raw_narrow_clc_aux_tma_seed["range_warp_specializes"],
            expected_clc_aux_tma_range_warp_specializes,
        )
        self.assertEqual(
            raw_narrow_clc_aux_tma_seed[TCGEN05_AUX_LOAD_MODE_CONFIG_KEY],
            TCGEN05_AUX_LOAD_MODE_TMA,
        )
        self.assertEqual(
            {
                seed.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY, "simt")
                for seed in raw_clc_seeds
            },
            {"simt", TCGEN05_AUX_LOAD_MODE_TMA},
        )

        config_gen = spec.create_config_generation()
        seed_pairs = config_gen.seed_flat_config_pairs()
        self.assertEqual(len(seed_pairs), 9)
        normalized_seeds = [normalized.config for _flat, normalized in seed_pairs]
        normalized_seed = next(
            config
            for config in normalized_seeds
            if config["tcgen05_strategy"]
            != Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
        )
        normalized_scheduler_seed = next(
            config
            for config in normalized_seeds
            if config["tcgen05_strategy"]
            == Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
            and config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY)
            != TCGEN05_AUX_LOAD_MODE_TMA
        )
        normalized_aux_tma_seed = next(
            config
            for config in normalized_seeds
            if config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY) == TCGEN05_AUX_LOAD_MODE_TMA
        )
        normalized_clc_seeds = [
            config
            for config in normalized_seeds
            if config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
            == Tcgen05PersistenceModel.CLC_PERSISTENT.value
        ]
        self.assertEqual(len(normalized_clc_seeds), 6)
        normalized_wide_clc_aux_tma_seed = next(
            config
            for config in normalized_clc_seeds
            if config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY) == TCGEN05_AUX_LOAD_MODE_TMA
            and config["block_sizes"][1] == TCGEN05_TWO_CTA_BLOCK_N
            and config["block_sizes"][2] == TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K
        )
        # The deep twins, the narrow-subtile one among them, survive the
        # search's projection as seeded.
        for deep_seed in (*raw_deep_clc_aux_tma_seeds, raw_narrow_subtile_seed):
            normalized_deep = next(
                config
                for config in normalized_clc_seeds
                if config["block_sizes"][2] == TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K
                and config.get("tcgen05_cluster_n", 1)
                == deep_seed.get("tcgen05_cluster_n", 1)
                and config.get("tcgen05_epi_subtile_n")
                == deep_seed.get("tcgen05_epi_subtile_n")
            )
            for key in (
                "tcgen05_ab_stages",
                "tcgen05_acc_stages",
                "l2_groupings",
                TCGEN05_AUX_LOAD_MODE_CONFIG_KEY,
                TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY,
            ):
                self.assertEqual(normalized_deep[key], deep_seed[key], key)
        # A sample of the producer pair keeps its half-depth K tile, its 2x2
        # cluster and its tile order; its ring takes the deepest fit.
        projected_deep_config = dict(raw_wide_clc_aux_tma_seed)
        projected_deep_config["block_sizes"] = [
            128,
            64,
            TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K,
        ]
        projected_deep_config["tcgen05_cluster_n"] = 2
        projected_deep_config["tcgen05_ab_stages"] = 3
        projected_deep_config["l2_groupings"] = [4]
        repair.fix_search_config(spec._cute_tcgen05_config, projected_deep_config)
        self.assertEqual(
            projected_deep_config["block_sizes"][:3],
            [
                TCGEN05_TWO_CTA_BLOCK_M,
                TCGEN05_TWO_CTA_BLOCK_N,
                TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K,
            ],
        )
        self.assertEqual(projected_deep_config["tcgen05_cluster_n"], 2)
        self.assertEqual(projected_deep_config["tcgen05_ab_stages"], deep_ab_stages)
        self.assertEqual(projected_deep_config["l2_groupings"], [4])
        self.assertEqual(
            projected_deep_config[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY],
            Tcgen05PersistenceModel.CLC_PERSISTENT.value,
        )
        # Register (SIMT) reads keep the family's 128-deep point.
        projected_simt_config = dict(projected_deep_config)
        projected_simt_config["block_sizes"] = [
            128,
            64,
            TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K,
        ]
        projected_simt_config[TCGEN05_AUX_LOAD_MODE_CONFIG_KEY] = "simt"
        repair.fix_search_config(spec._cute_tcgen05_config, projected_simt_config)
        self.assertEqual(
            projected_simt_config["block_sizes"][2],
            TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K,
        )
        self.assertEqual(
            projected_simt_config["tcgen05_ab_stages"],
            TCGEN05_TWO_CTA_EDGE_K_TAIL_AB_STAGES,
        )
        projected_wide_clc_aux_tma_config = dict(raw_wide_clc_aux_tma_seed)
        projected_wide_clc_aux_tma_config["block_sizes"] = [
            128,
            64,
            TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K,
        ]
        projected_wide_clc_aux_tma_config["pid_type"] = "flat"
        projected_wide_clc_aux_tma_config["tcgen05_acc_stages"] = (
            TCGEN05_TWO_CTA_EDGE_K_TAIL_ACC_STAGES
        )
        projected_wide_clc_aux_tma_config["l2_groupings"] = [
            TCGEN05_TWO_CTA_EDGE_K_TAIL_L2_GROUPING
        ]
        projected_wide_clc_aux_tma_config[TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY] = 0
        for key in (
            "range_flattens",
            "range_multi_buffers",
            "range_warp_specializes",
        ):
            projected_wide_clc_aux_tma_config.pop(key, None)
        repair.fix_search_config(
            spec._cute_tcgen05_config, projected_wide_clc_aux_tma_config
        )
        self.assertEqual(
            projected_wide_clc_aux_tma_config["block_sizes"][:3],
            [
                TCGEN05_TWO_CTA_BLOCK_M,
                TCGEN05_TWO_CTA_BLOCK_N,
                TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K,
            ],
        )
        # (the tile order is the sample's)
        self.assertEqual(
            projected_wide_clc_aux_tma_config["l2_groupings"],
            [TCGEN05_TWO_CTA_EDGE_K_TAIL_L2_GROUPING],
        )
        self.assertEqual(
            projected_wide_clc_aux_tma_config["tcgen05_acc_stages"],
            TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_ACC_STAGES,
        )
        self.assertEqual(
            projected_wide_clc_aux_tma_config[TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY],
            1,
        )
        self.assertEqual(
            projected_wide_clc_aux_tma_config[TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY],
            1,
        )
        self.assertEqual(
            projected_wide_clc_aux_tma_config["range_flattens"],
            expected_clc_aux_tma_range_flattens,
        )
        self.assertEqual(
            projected_wide_clc_aux_tma_config["range_multi_buffers"],
            expected_clc_aux_tma_range_multi_buffers,
        )
        self.assertEqual(
            projected_wide_clc_aux_tma_config["range_warp_specializes"],
            expected_clc_aux_tma_range_warp_specializes,
        )
        for flat_seed, _normalized_seed in seed_pairs:
            config_gen.encode_config(flat_seed)
        persistence_indices, _ = config_gen._key_to_flat_indices[
            TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY
        ]
        legacy_scheduler_seed = dict(raw_scheduler_seed)
        legacy_scheduler_seed.pop(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY, None)
        legacy_flat = config_gen.flatten(helion.Config(**legacy_scheduler_seed))
        legacy_normalized = config_gen.unflatten([*legacy_flat]).config
        self.assertEqual(
            legacy_flat[persistence_indices[0]],
            Tcgen05PersistenceModel.STATIC_PERSISTENT.value,
        )
        self.assertEqual(
            legacy_normalized["tcgen05_strategy"],
            Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value,
        )
        self.assertEqual(legacy_normalized["tcgen05_warp_spec_scheduler_warps"], 1)
        self.assertEqual(legacy_normalized["tcgen05_warp_spec_c_input_warps"], 1)
        self.assertEqual(
            legacy_normalized[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY],
            Tcgen05PersistenceModel.STATIC_PERSISTENT.value,
        )
        legacy_minimal_scheduler_seed = dict(raw_scheduler_seed)
        legacy_minimal_scheduler_seed.pop("pid_type", None)
        legacy_minimal_scheduler_seed.pop(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY, None)
        legacy_minimal_flat = config_gen.flatten(
            helion.Config(**legacy_minimal_scheduler_seed)
        )
        legacy_minimal_normalized = config_gen.unflatten([*legacy_minimal_flat]).config
        self.assertEqual(
            legacy_minimal_flat[persistence_indices[0]],
            Tcgen05PersistenceModel.STATIC_PERSISTENT.value,
        )
        self.assertEqual(
            legacy_minimal_normalized["tcgen05_strategy"],
            Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value,
        )
        self.assertEqual(
            legacy_minimal_normalized["pid_type"], "persistent_interleaved"
        )
        self.assertEqual(
            legacy_minimal_normalized[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY],
            Tcgen05PersistenceModel.STATIC_PERSISTENT.value,
        )
        invalid_pid_seed_flat = config_gen.flatten(
            helion.Config(pid_type="not_a_valid_pid_type")
        )
        self.assertEqual(
            invalid_pid_seed_flat[persistence_indices[0]],
            Tcgen05PersistenceModel.NON_PERSISTENT.value,
        )
        pid_override_gen = spec.create_config_generation(
            overrides={"pid_type": "persistent_interleaved"}
        )
        pid_override_config = pid_override_gen.unflatten(
            pid_override_gen.default_flat()
        ).config
        self.assertEqual(pid_override_config["pid_type"], "persistent_interleaved")
        self.assertEqual(
            pid_override_config[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY],
            Tcgen05PersistenceModel.STATIC_PERSISTENT.value,
        )
        clc_flat_seed = next(
            flat
            for flat, normalized in seed_pairs
            if normalized.config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
            == Tcgen05PersistenceModel.CLC_PERSISTENT.value
        )
        pid_override_clc_config = pid_override_gen.unflatten([*clc_flat_seed]).config
        self.assertEqual(pid_override_clc_config["pid_type"], "persistent_interleaved")
        self.assertEqual(
            pid_override_clc_config[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY],
            Tcgen05PersistenceModel.CLC_PERSISTENT.value,
        )
        explicit_bad_override_gen = spec.create_config_generation(
            overrides={
                "pid_type": "persistent_interleaved",
                TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: (
                    Tcgen05PersistenceModel.NON_PERSISTENT.value
                ),
            }
        )
        with self.assertRaisesRegex(
            helion.exc.InvalidConfig,
            "contradicts pid_type='persistent_interleaved'",
        ):
            explicit_bad_override_gen.unflatten(
                explicit_bad_override_gen.default_flat()
            )
        self.assertEqual(normalized_seed["pid_type"], "persistent_interleaved")
        self.assertEqual(
            normalized_seed["block_sizes"][:3],
            [
                TCGEN05_TWO_CTA_BLOCK_M,
                TCGEN05_TWO_CTA_BLOCK_N,
                TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K,
            ],
        )
        self._assert_cute_tcgen05_edge_k_tail_seed_overrides(normalized_seed)
        self._assert_cute_tcgen05_edge_k_tail_seed_overrides(
            normalized_scheduler_seed,
            expected_l2_swizzle_size=(
                TCGEN05_TWO_CTA_EDGE_K_TAIL_SCHEDULER_L2_SWIZZLE_SIZE
            ),
        )
        self._assert_cute_tcgen05_edge_k_tail_seed_overrides(
            normalized_aux_tma_seed,
            expected_l2_swizzle_size=(
                TCGEN05_TWO_CTA_EDGE_K_TAIL_SCHEDULER_L2_SWIZZLE_SIZE
            ),
        )
        self.assertEqual(
            normalized_aux_tma_seed[TCGEN05_AUX_LOAD_MODE_CONFIG_KEY],
            TCGEN05_AUX_LOAD_MODE_TMA,
        )
        self.assertEqual(
            normalized_wide_clc_aux_tma_seed["l2_groupings"],
            [TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_L2_GROUPING],
        )
        self.assertEqual(
            normalized_wide_clc_aux_tma_seed["tcgen05_acc_stages"],
            TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_ACC_STAGES,
        )
        self.assertEqual(
            normalized_wide_clc_aux_tma_seed["range_flattens"],
            expected_clc_aux_tma_range_flattens,
        )
        self.assertEqual(
            normalized_wide_clc_aux_tma_seed["range_multi_buffers"],
            expected_clc_aux_tma_range_multi_buffers,
        )
        self.assertEqual(
            normalized_wide_clc_aux_tma_seed["range_warp_specializes"],
            expected_clc_aux_tma_range_warp_specializes,
        )
        normalized_narrow_clc_aux_tma_seed = next(
            config
            for config in normalized_clc_seeds
            if config["block_sizes"][1] == TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_N
        )
        self.assertEqual(
            normalized_narrow_clc_aux_tma_seed["block_sizes"][:3],
            [
                TCGEN05_TWO_CTA_BLOCK_M,
                TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_N,
                TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_K,
            ],
        )
        self.assertEqual(
            normalized_narrow_clc_aux_tma_seed["l2_groupings"],
            [TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_L2_GROUPING],
        )
        self.assertEqual(
            normalized_narrow_clc_aux_tma_seed["tcgen05_acc_stages"],
            TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_ACC_STAGES,
        )
        self.assertEqual(
            normalized_narrow_clc_aux_tma_seed["range_flattens"],
            expected_clc_aux_tma_range_flattens,
        )
        self.assertEqual(
            normalized_narrow_clc_aux_tma_seed["range_multi_buffers"],
            expected_clc_aux_tma_range_multi_buffers,
        )
        self.assertEqual(
            normalized_narrow_clc_aux_tma_seed["range_warp_specializes"],
            expected_clc_aux_tma_range_warp_specializes,
        )
        self.assertEqual(
            normalized_narrow_clc_aux_tma_seed[TCGEN05_AUX_LOAD_MODE_CONFIG_KEY],
            TCGEN05_AUX_LOAD_MODE_TMA,
        )
        self.assertEqual(
            {
                seed.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY, "simt")
                for seed in normalized_clc_seeds
            },
            {"simt", TCGEN05_AUX_LOAD_MODE_TMA},
        )
        for seed in normalized_clc_seeds:
            self.assertEqual(
                seed["tcgen05_strategy"],
                Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value,
            )
            self.assertEqual(seed["tcgen05_warp_spec_scheduler_warps"], 1)
            self.assertEqual(seed["tcgen05_warp_spec_c_input_warps"], 1)
            self.assertEqual(seed["tcgen05_cluster_m"], 2)
            self.assertEqual(
                seed["indexing"], ["tensor_descriptor"] * spec.indexing.length
            )
        # (the 2x2 cluster is the deep aux-TMA twins' alone: at the
        # with-source subtile and at the narrow one)
        self.assertEqual(
            [
                (seed["block_sizes"][2], seed["tcgen05_epi_subtile_n"])
                for seed in normalized_clc_seeds
                if seed["tcgen05_cluster_n"] == 2
            ],
            [
                (TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K, None),
                (TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K, 32),
            ],
        )
        # The deep twins come after the family's other seeds, the
        # narrow-subtile one last: a population of seven holds the default
        # and the six seeds the family had before them, the narrow-N seed
        # among them (asserted below), and one of ten holds every seed.
        self.assertEqual(
            [
                (seed["block_sizes"][2], seed["tcgen05_epi_subtile_n"])
                for seed in normalized_seeds[-3:]
            ],
            [
                (TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K, None),
                (TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K, None),
                (TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K, 32),
            ],
        )
        self.assertEqual(
            sum(
                config.config["tcgen05_cluster_m"] == 2
                for config in config_gen.random_population(10)
            ),
            9,
        )

        configs = config_gen.random_population(7)
        self.assertEqual(configs[0].config["tcgen05_cluster_m"], 1)
        cluster_m2_population = [
            config.config
            for config in configs
            if config.config["tcgen05_cluster_m"] == 2
        ]
        self.assertEqual(len(cluster_m2_population), 6)
        self.assertTrue(
            any(
                config["block_sizes"][1] == TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_N
                for config in cluster_m2_population
            )
        )
        population_seed = next(
            config
            for config in cluster_m2_population
            if config.get("tcgen05_strategy")
            != Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
        )
        self.assertEqual(
            population_seed["block_sizes"][:3],
            [
                TCGEN05_TWO_CTA_BLOCK_M,
                TCGEN05_TWO_CTA_BLOCK_N,
                TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K,
            ],
        )
        self.assertEqual(population_seed["pid_type"], "persistent_interleaved")
        self.assertEqual(population_seed["tcgen05_num_epi_warps"], 4)
        self.assertEqual(
            population_seed["indexing"],
            ["tensor_descriptor"] * spec.indexing.length,
        )
        self._assert_cute_tcgen05_edge_k_tail_seed_overrides(population_seed)
        self.assertTrue(
            any(
                config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
                == Tcgen05PersistenceModel.CLC_PERSISTENT.value
                for config in cluster_m2_population
            )
        )

    @onlyBackends(["cute"])
    def test_cute_tcgen05_clc_search_normalizes_valid_and_invalid_cases(
        self,
    ) -> None:
        # (the seeds' rings are priced on the device's shared memory: pinned
        # to a GB300's, as the capability is)
        smem = patch.object(
            target_facts, "per_cta_smem_capacity_bytes", return_value=232448
        )
        smem.start()
        self.addCleanup(smem.stop)
        kernel = fresh(cute_matmul_bias_residual_gelu)

        args = (
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
        )
        with (
            patch_cute_mma_support(),
            patch(
                "helion.runtime.kernel.target_device_capability",
                return_value=(10, 0),
            ),
            patch(
                "helion._compiler.compile_environment.target_device_capability",
                return_value=(10, 0),
            ),
            patch("helion.language.loops.use_tileir_tunables", return_value=False),
            patch("helion.language.loops._supports_warp_specialize", return_value=True),
            patch("helion._compat._supports_tensor_descriptor", return_value=True),
        ):
            bound = kernel.bind(args)
        with (
            patch_cute_mma_support(),
            patch(
                "helion.runtime.kernel.target_device_capability",
                return_value=(9, 0),
            ),
            patch(
                "helion._compiler.compile_environment.target_device_capability",
                return_value=(9, 0),
            ),
            patch("helion.language.loops.use_tileir_tunables", return_value=False),
            patch(
                "helion.language.loops._supports_warp_specialize",
                return_value=False,
            ),
            patch("helion._compat._supports_tensor_descriptor", return_value=True),
        ):
            sm90_bound = kernel.bind(args)
        self.assertIsNot(sm90_bound, bound)
        (
            expected_clc_aux_tma_range_flattens,
            expected_clc_aux_tma_range_multi_buffers,
            expected_clc_aux_tma_range_warp_specializes,
        ) = self._expected_clc_aux_tma_range_knobs(bound.config_spec)

        valid_config: dict[str, object] = {
            "block_sizes": [
                TCGEN05_TWO_CTA_BLOCK_M,
                TCGEN05_TWO_CTA_BLOCK_N,
                TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K,
            ],
            "indexing": ["tensor_descriptor"] * bound.config_spec.indexing.length,
            "pid_type": "persistent_interleaved",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_strategy": Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value,
            "tcgen05_warp_spec_scheduler_warps": 1,
            "tcgen05_warp_spec_c_input_warps": 1,
            TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: (
                Tcgen05PersistenceModel.CLC_PERSISTENT.value
            ),
        }
        bound.config_spec.normalize(valid_config, _fix_invalid=True)
        self.assertEqual(
            valid_config[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY],
            Tcgen05PersistenceModel.CLC_PERSISTENT.value,
        )

        def make_minimal_preprojection_clc_aux_tma_config() -> dict[str, object]:
            return {
                "block_sizes": [128, 64, 64],
                "indexing": ["tensor_descriptor"] * bound.config_spec.indexing.length,
                "pid_type": "flat",
                "tcgen05_cluster_m": 2,
                "tcgen05_cluster_n": 1,
                "tcgen05_strategy": Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value,
                TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY: 0,
                TCGEN05_AUX_LOAD_MODE_CONFIG_KEY: TCGEN05_AUX_LOAD_MODE_TMA,
                TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: (
                    Tcgen05PersistenceModel.CLC_PERSISTENT.value
                ),
            }

        minimal_preprojection_clc_aux_tma_config = (
            make_minimal_preprojection_clc_aux_tma_config()
        )
        bound.config_spec.normalize(
            minimal_preprojection_clc_aux_tma_config,
            _fix_invalid=True,
        )
        # The producer pair keeps the sample's half-depth K tile, with the
        # ring as deep as fits beside its aux rings, and the sample's tile
        # order (here the default raster).
        self.assertEqual(
            minimal_preprojection_clc_aux_tma_config["block_sizes"][:3],
            [
                TCGEN05_TWO_CTA_BLOCK_M,
                TCGEN05_TWO_CTA_BLOCK_N,
                TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K,
            ],
        )
        self.assertEqual(
            minimal_preprojection_clc_aux_tma_config["tcgen05_ab_stages"],
            repair.aux_tma_edge_pair_ab_stages(
                bound.config_spec._cute_tcgen05_config,
                dict(minimal_preprojection_clc_aux_tma_config),
            ),
        )
        self.assertGreater(
            minimal_preprojection_clc_aux_tma_config["tcgen05_ab_stages"],
            TCGEN05_TWO_CTA_EDGE_K_TAIL_AB_STAGES,
        )
        self.assertEqual(minimal_preprojection_clc_aux_tma_config["l2_groupings"], [1])
        self.assertEqual(
            minimal_preprojection_clc_aux_tma_config["range_flattens"],
            expected_clc_aux_tma_range_flattens,
        )
        self.assertEqual(
            minimal_preprojection_clc_aux_tma_config["range_multi_buffers"],
            expected_clc_aux_tma_range_multi_buffers,
        )
        self.assertEqual(
            minimal_preprojection_clc_aux_tma_config["range_warp_specializes"],
            expected_clc_aux_tma_range_warp_specializes,
        )
        unresolved_range_clc_aux_tma_config = (
            make_minimal_preprojection_clc_aux_tma_config()
        )
        with patch.object(
            seeds,
            "_clc_aux_tma_matmul_k_range_index",
            return_value=None,
        ):
            bound.config_spec.normalize(
                unresolved_range_clc_aux_tma_config,
                _fix_invalid=True,
            )
        self.assertEqual(unresolved_range_clc_aux_tma_config["l2_groupings"], [1])
        self.assertNotIn("range_flattens", unresolved_range_clc_aux_tma_config)
        self.assertNotIn("range_multi_buffers", unresolved_range_clc_aux_tma_config)
        self.assertNotIn("range_warp_specializes", unresolved_range_clc_aux_tma_config)

        invalid_cluster_n_config = dict(valid_config)
        invalid_cluster_n_config["tcgen05_cluster_n"] = 2
        bound.config_spec.normalize(invalid_cluster_n_config, _fix_invalid=True)
        self.assertEqual(
            invalid_cluster_n_config[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY],
            Tcgen05PersistenceModel.STATIC_PERSISTENT.value,
        )
        narrow_invalid_cluster_n_config = dict(valid_config)
        narrow_invalid_cluster_n_config["block_sizes"] = [
            TCGEN05_TWO_CTA_BLOCK_M,
            TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_N,
            TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K,
        ]
        narrow_invalid_cluster_n_config["tcgen05_cluster_n"] = 2
        narrow_invalid_cluster_n_config[TCGEN05_AUX_LOAD_MODE_CONFIG_KEY] = (
            TCGEN05_AUX_LOAD_MODE_TMA
        )
        bound.config_spec.normalize(narrow_invalid_cluster_n_config, _fix_invalid=True)
        # The narrow tile takes no 2x2 cluster: the sample widens to the
        # 256-wide producer pair, whose CLC schedule runs it (register reads,
        # ``invalid_cluster_n_config`` above, do not).
        self.assertEqual(
            narrow_invalid_cluster_n_config["block_sizes"][:3],
            [
                TCGEN05_TWO_CTA_BLOCK_M,
                TCGEN05_TWO_CTA_BLOCK_N,
                TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K,
            ],
        )
        self.assertEqual(narrow_invalid_cluster_n_config["tcgen05_cluster_n"], 2)
        self.assertEqual(
            narrow_invalid_cluster_n_config[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY],
            Tcgen05PersistenceModel.CLC_PERSISTENT.value,
        )
        reset_config = dict(valid_config)
        reset_config["pid_type"] = "flat"
        repair.normalize_strategy(
            bound.config_spec._cute_tcgen05_config,
            reset_config,
            fix_invalid=True,
        )
        self.assertEqual(
            reset_config[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY],
            Tcgen05PersistenceModel.NON_PERSISTENT.value,
        )

        sm90_config = dict(valid_config)
        sm90_config[TCGEN05_AUX_LOAD_MODE_CONFIG_KEY] = TCGEN05_AUX_LOAD_MODE_TMA
        sm90_bound.config_spec.normalize(sm90_config, _fix_invalid=True)
        self.assertEqual(
            sm90_config[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY],
            Tcgen05PersistenceModel.STATIC_PERSISTENT.value,
        )
        self.assertEqual(
            sm90_config[TCGEN05_AUX_LOAD_MODE_CONFIG_KEY],
            TCGEN05_AUX_LOAD_MODE_TMA,
        )
        sm90_flat_keys = {
            key
            for key, _count, _is_sequence in sm90_bound.config_spec.flat_key_layout()
        }
        sm90_seeds = sm90_bound.config_spec.autotune_seed_configs()
        self.assertNotIn(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY, sm90_flat_keys)
        self.assertFalse(
            any(
                seed.config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
                == Tcgen05PersistenceModel.CLC_PERSISTENT.value
                for seed in sm90_seeds
            )
        )

    @onlyBackends(["cute"])
    def test_cute_tcgen05_narrow_n_seed_requires_n_edge_at_128(self) -> None:
        # N=4224 is an edge for block_n=256 but a full tile for block_n=128.
        # Keep the narrow-N seed out of this family so aux-TMA never turns the
        # validated double-output-edge + K-tail split into M-edge + K-tail.
        args = (
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000, 4224], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([4224], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000, 4224], device=DEVICE, dtype=HALF_DTYPE),
        )
        with (
            patch_cute_mma_support(),
            patch(
                "helion.runtime.kernel.target_device_capability",
                return_value=(10, 0),
            ),
            patch(
                "helion._compiler.compile_environment.target_device_capability",
                return_value=(10, 0),
            ),
            patch("helion.language.loops.use_tileir_tunables", return_value=False),
            patch("helion.language.loops._supports_warp_specialize", return_value=True),
            patch("helion._compat._supports_tensor_descriptor", return_value=True),
        ):
            bound = fresh(cute_matmul_bias_residual_gelu).bind(args)

        spec = bound.config_spec
        self.assertTrue(spec.tcgen05.exact_shape_aux_kernel_detected)
        seed_block_sizes = [
            config.config.get("block_sizes") for config in spec.autotune_seed_configs()
        ]
        self.assertFalse(
            any(
                isinstance(block_sizes, list)
                and len(block_sizes) > 1
                and block_sizes[1] == TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_N
                for block_sizes in seed_block_sizes
            )
        )

        narrow_config: dict[str, object] = {
            "block_sizes": [
                TCGEN05_TWO_CTA_BLOCK_M,
                TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_N,
                TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K,
            ],
            "indexing": ["tensor_descriptor"] * spec.indexing.length,
            "pid_type": "persistent_interleaved",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_strategy": Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value,
            "tcgen05_warp_spec_scheduler_warps": 1,
            "tcgen05_warp_spec_c_input_warps": 1,
            TCGEN05_AUX_LOAD_MODE_CONFIG_KEY: TCGEN05_AUX_LOAD_MODE_TMA,
            TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: (
                Tcgen05PersistenceModel.CLC_PERSISTENT.value
            ),
        }
        spec.normalize(narrow_config, _fix_invalid=True)
        self.assertEqual(
            narrow_config["block_sizes"][:3],
            [
                TCGEN05_TWO_CTA_BLOCK_M,
                TCGEN05_TWO_CTA_BLOCK_N,
                TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K,
            ],
        )
        self.assertEqual(
            narrow_config[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY],
            Tcgen05PersistenceModel.CLC_PERSISTENT.value,
        )

    @onlyBackends(["cute"])
    def test_cute_tcgen05_clc_force_persistent_hides_persistence_flat_axis(
        self,
    ) -> None:
        @helion.kernel(backend="cute", autotune_force_persistent=True)
        def cute_matmul_bias_residual_gelu(
            x: torch.Tensor,
            y: torch.Tensor,
            bias: torch.Tensor,
            residual: torch.Tensor,
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = torch.nn.functional.gelu(
                    1.25 * acc + 0.5 * residual[tile_m, tile_n] + bias[tile_n],
                    approximate="tanh",
                ).to(x.dtype)
            return out

        args = (
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
        )
        with (
            patch_cute_mma_support(),
            patch(
                "helion.runtime.kernel.target_device_capability",
                return_value=(10, 0),
            ),
            patch(
                "helion._compiler.compile_environment.target_device_capability",
                return_value=(10, 0),
            ),
            patch("helion.language.loops.use_tileir_tunables", return_value=False),
            patch("helion.language.loops._supports_warp_specialize", return_value=True),
            patch("helion._compat._supports_tensor_descriptor", return_value=True),
        ):
            bound = cute_matmul_bias_residual_gelu.bind(args)

        spec = bound.config_spec
        self.assertEqual(spec.allowed_pid_types, ("persistent_interleaved",))
        flat_keys = {key for key, _count, _is_sequence in spec.flat_key_layout()}
        self.assertNotIn(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY, flat_keys)
        self.assertFalse(
            any(
                seed.config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
                == Tcgen05PersistenceModel.CLC_PERSISTENT.value
                for seed in spec.autotune_seed_configs()
            )
        )

        config_gen = spec.create_config_generation()
        default_flat = config_gen.default_flat()
        pid_indices, _ = config_gen._key_to_flat_indices["pid_type"]
        self.assertEqual(default_flat[pid_indices[0]], "persistent_interleaved")
        minimal_seed_flat = config_gen.flatten(helion.Config())
        self.assertEqual(minimal_seed_flat[pid_indices[0]], "persistent_interleaved")
        config = config_gen.unflatten([*default_flat])
        # Force-persistent removes "flat" from the pid fragment, so flattening
        # encodes persistent_interleaved. Unflatten normalization rewrites the
        # cluster_m=1 persistent pid back to flat, which derives NON_PERSISTENT.
        # The CLC persistence axis is hidden for this non-identity path.
        self.assertEqual(
            config.config["pid_type"],
            "flat",
        )
        self.assertEqual(
            config.config[TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY],
            Tcgen05PersistenceModel.NON_PERSISTENT.value,
        )

    @onlyBackends(["cute"])
    def test_cute_tcgen05_aux_tma_seed_requires_exact_shape_aux(self) -> None:
        args = (
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000], device=DEVICE, dtype=HALF_DTYPE),
        )
        with patch_cute_mma_support():
            bound = fresh(cute_matmul_bias).bind(args)

        spec = bound.config_spec
        self.assertTrue(spec.tcgen05.aux_kernel_detected)
        self.assertFalse(spec.tcgen05.exact_shape_aux_kernel_detected)
        flat_keys = {key for key, _count, _is_sequence in spec.flat_key_layout()}
        self.assertNotIn(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY, flat_keys)
        self.assertNotIn(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY, flat_keys)
        self.assertFalse(
            any(
                config.config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY)
                == TCGEN05_AUX_LOAD_MODE_TMA
                for config in spec.compiler_seed_configs
            )
        )
        self.assertFalse(
            any(
                config.config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
                == Tcgen05PersistenceModel.CLC_PERSISTENT.value
                for config in spec.compiler_seed_configs
            )
        )

    @onlyBackends(["cute"])
    def test_cute_tcgen05_aux_tma_seed_admits_mixed_exact_aux_dtype(self) -> None:
        """Each staged operand keeps its own dtype in its ring: a bf16 and an
        FP32 residual of a 16-bit output both take the aux-TMA seeds."""

        @helion.kernel(backend="cute")
        def cute_matmul_two_residuals(
            x: torch.Tensor,
            y: torch.Tensor,
            residual_bf16: torch.Tensor,
            residual_fp32: torch.Tensor,
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = (
                    acc + residual_bf16[tile_m, tile_n] + residual_fp32[tile_m, tile_n]
                ).to(x.dtype)
            return out

        args = (
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000, 5000], device=DEVICE, dtype=torch.float32),
        )
        with patch_cute_mma_support():
            bound = cute_matmul_two_residuals.bind(args)

        spec = bound.config_spec
        self.assertTrue(spec.tcgen05.aux_kernel_detected)
        self.assertTrue(spec.tcgen05.exact_shape_aux_kernel_detected)
        self.assertTrue(
            any(
                config.config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY)
                == TCGEN05_AUX_LOAD_MODE_TMA
                for config in spec.compiler_seed_configs
            )
        )

    @onlyBackends(["cute"])
    def test_cute_tcgen05_aux_tma_seed_skips_an_adopted_aux_only_store(
        self,
    ) -> None:
        @helion.kernel(backend="cute")
        def cute_matmul_and_elementwise_store(
            x: torch.Tensor,
            y: torch.Tensor,
            residual: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            aux_out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = acc.to(x.dtype)
                aux_out[tile_m, tile_n] = (residual[tile_m, tile_n] + 1).to(x.dtype)
            return out, aux_out

        args = (
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
        )
        with patch_cute_mma_support():
            bound = cute_matmul_and_elementwise_store.bind(args)

        spec = bound.config_spec
        # The matmul's epilogue adopts the store of the residual alone, so the
        # epilogue reads an aux operand (``aux_kernel_detected``); but the
        # residual reaches no accumulator chain, so no aux TMA seed stages it,
        # and no seed hoists aux loads ahead of the accumulator wait (``out``
        # has none to hoist).
        self.assertTrue(spec.tcgen05.aux_kernel_detected)
        self.assertFalse(spec.tcgen05.exact_shape_aux_kernel_detected)
        self.assertFalse(spec.tcgen05.aux_loads_on_every_store)
        self.assertFalse(
            any(
                config.config.get(TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY)
                == TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
                for config in spec.compiler_seed_configs
            )
        )
        self.assertFalse(
            any(
                config.config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY)
                == TCGEN05_AUX_LOAD_MODE_TMA
                for config in spec.compiler_seed_configs
            )
        )

    @onlyBackends(["cute"])
    def test_cute_tcgen05_aux_tma_seed_rejects_partial_rank2_aux_load(self) -> None:
        @helion.kernel(backend="cute")
        def cute_matmul_partial_residual(
            x: torch.Tensor,
            y: torch.Tensor,
            residual: torch.Tensor,
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = (acc + residual[tile_m, 0][:, None]).to(x.dtype)
            return out

        args = (
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
        )
        with patch_cute_mma_support():
            bound = cute_matmul_partial_residual.bind(args)

        spec = bound.config_spec
        # The partial rank-2 load is outside the accepted per-subtile epilogue
        # contract, so codegen cannot use the C-input or placement controls.
        self.assertFalse(spec.tcgen05.aux_kernel_detected)
        self.assertFalse(spec.tcgen05.exact_shape_aux_kernel_detected)
        self.assertNotIn(
            TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY,
            {key for key, _count, _is_sequence in spec.flat_key_layout()},
        )
        self.assertFalse(
            any(
                config.config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY)
                == TCGEN05_AUX_LOAD_MODE_TMA
                for config in spec.compiler_seed_configs
            )
        )

    @onlyBackends(["cute"])
    def test_cute_tcgen05_aux_tma_seed_rejects_scrambled_exact_aux_index(
        self,
    ) -> None:
        @helion.kernel(backend="cute")
        def cute_matmul_scrambled_residual(
            x: torch.Tensor,
            y: torch.Tensor,
            residual: torch.Tensor,
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = (acc + residual[tile_n, tile_m]).to(x.dtype)
            return out

        args = (
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
        )
        with patch_cute_mma_support():
            bound = cute_matmul_scrambled_residual.bind(args)

        spec = bound.config_spec
        # Reordered tile indices are rejected by the same chain analyzer used
        # at codegen, so they must not widen the aux search surface at bind.
        self.assertFalse(spec.tcgen05.aux_kernel_detected)
        self.assertFalse(spec.tcgen05.exact_shape_aux_kernel_detected)
        self.assertNotIn(
            TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY,
            {key for key, _count, _is_sequence in spec.flat_key_layout()},
        )
        self.assertFalse(
            any(
                config.config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY)
                == TCGEN05_AUX_LOAD_MODE_TMA
                for config in spec.compiler_seed_configs
            )
        )

    @onlyBackends(["cute"])
    def test_cute_tcgen05_aux_tma_seed_rejects_multi_store_exact_aux(self) -> None:
        @helion.kernel(backend="cute")
        def cute_matmul_residual_fanout(
            x: torch.Tensor,
            y: torch.Tensor,
            residual_a: torch.Tensor,
            residual_b: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m, k = x.size()
            _, n = y.size()
            out_a = torch.empty([m, n], dtype=x.dtype, device=x.device)
            out_b = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out_a[tile_m, tile_n] = (acc + residual_a[tile_m, tile_n]).to(x.dtype)
                out_b[tile_m, tile_n] = (acc + residual_b[tile_m, tile_n]).to(x.dtype)
            return out_a, out_b

        args = (
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
        )
        with patch_cute_mma_support():
            bound = cute_matmul_residual_fanout.bind(args)

        spec = bound.config_spec
        self.assertTrue(spec.tcgen05.aux_kernel_detected)
        self.assertFalse(spec.tcgen05.exact_shape_aux_kernel_detected)
        self.assertFalse(
            any(
                config.config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY)
                == TCGEN05_AUX_LOAD_MODE_TMA
                for config in spec.compiler_seed_configs
            )
        )

    @onlyBackends(["cute"])
    def test_cute_tcgen05_aux_tma_full_tile_search_projection(self) -> None:
        # Cycle 88 (Workstream B): on the residual full-tile cluster_m=2
        # family (T20-shape 6144³ bf16 residual_add), the search projection
        # ``_fix_aux_tma_full_tile_search_config`` completes a cluster_m=2
        # candidate that asks for the producer warp's ring into the validated
        # aux-TMA producer regime. A candidate on register reads keeps its
        # schedule, and cluster_m=1 candidates stay untouched.
        @helion.kernel(backend="cute")
        def cute_matmul_residual_add(
            x: torch.Tensor,
            y: torch.Tensor,
            residual: torch.Tensor,
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = (acc + residual[tile_m, tile_n]).to(x.dtype)
            return out

        args = (
            torch.empty([6144, 6144], device=DEVICE, dtype=torch.bfloat16),
            torch.empty([6144, 6144], device=DEVICE, dtype=torch.bfloat16),
            torch.empty([6144, 6144], device=DEVICE, dtype=torch.bfloat16),
        )
        # Mock the SMEM budget to the B200 value at bind time (when
        # ``allow_ab_stages_three_search`` records the budget into the
        # constraints) so the c=4 lift's ``c_stages_fits`` gate is deterministic
        # on any cute host (``@onlyBackends`` does not imply B200).
        b200_budget = 232448 - 28 * 1024
        with (
            patch_cute_mma_support(),
            patch(
                "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
                return_value=132,
            ),
            patch.object(
                target_facts,
                "per_cta_ab_smem_budget_bytes",
                return_value=b200_budget,
            ),
        ):
            bound = cute_matmul_residual_add.bind(args)
        spec = bound.config_spec
        self.assertTrue(spec.tcgen05.exact_shape_aux_kernel_detected)
        self.assertTrue(
            surface._aux_tma_full_tile_search_enabled(spec._cute_tcgen05_config)
        )
        # The aux-TMA seed is present in the compiler seed pool.
        self.assertTrue(
            any(
                config.config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY)
                == TCGEN05_AUX_LOAD_MODE_TMA
                for config in spec.autotune_seed_configs()
            )
        )
        # A cluster_m=2 monolithic ab=3 candidate that asks for the TMA aux
        # load is projected onto the aux-TMA regime (role_local_with_scheduler
        # + warps + ab=2).
        cm2_fields: dict[str, object] = {
            "block_sizes": [256, 256, 128],
            "indexing": ["tensor_descriptor", "tensor_descriptor", "tensor_descriptor"],
            "pid_type": "persistent_interleaved",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 3,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
            "tcgen05_strategy": Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value,
            "tcgen05_persistence_model": "static_persistent",
        }
        # The same candidate on register reads keeps them, and its schedule.
        cm2_simt = helion.Config.from_dict(cm2_fields)
        spec.normalize(cm2_simt, _fix_invalid=True)
        self.assertEqual(
            cm2_simt.config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY, "simt"), "simt"
        )
        self.assertEqual(
            cm2_simt.config["tcgen05_strategy"],
            Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value,
        )
        self.assertEqual(cm2_simt.config["tcgen05_cluster_m"], 2)
        self.assertEqual(cm2_simt.config.get(TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY, 0), 0)
        cm2 = helion.Config.from_dict(
            {**cm2_fields, TCGEN05_AUX_LOAD_MODE_CONFIG_KEY: TCGEN05_AUX_LOAD_MODE_TMA}
        )
        # The budget was recorded into the constraints at bind time (mocked to
        # B200 above), so ``c_stages_fits`` is deterministic here.
        spec.normalize(cm2, _fix_invalid=True)
        self.assertEqual(
            cm2.config[TCGEN05_AUX_LOAD_MODE_CONFIG_KEY], TCGEN05_AUX_LOAD_MODE_TMA
        )
        self.assertEqual(
            cm2.config["tcgen05_strategy"],
            Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value,
        )
        self.assertEqual(cm2.config["tcgen05_ab_stages"], 2)
        self.assertEqual(cm2.config[TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY], 1)
        self.assertEqual(cm2.config[TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY], 1)
        # Cycle 90 (Workstream A Stage 2): the same projection deepens the C
        # ring to 4 (foundation for the Stage-4 store-warp split). At ab=2 the
        # c=4 ring fits under the 232 KB B200 cap, so the budget gate admits it.
        self.assertEqual(cm2.config["tcgen05_c_stages"], 4)
        # A cluster_m=1 candidate is left in its own regime (not forced to TMA),
        # and the deeper C ring is NOT projected onto it.
        cm1 = helion.Config(
            block_sizes=[128, 256, 64],
            indexing=["pointer", "tensor_descriptor", "tensor_descriptor"],
            pid_type="flat",
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=2,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_strategy=Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value,
        )
        spec.normalize(cm1, _fix_invalid=True)
        self.assertEqual(cm1.config["tcgen05_cluster_m"], 1)
        self.assertNotEqual(
            cm1.config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY),
            TCGEN05_AUX_LOAD_MODE_TMA,
        )
        self.assertEqual(cm1.config["tcgen05_c_stages"], 2)

    @onlyBackends(["cute"])
    def test_cute_tcgen05_c_stages_budget_gate(self) -> None:
        # Cycle 90 (Workstream A Stage 2): the budget-aware ``c_stages_fits``
        # check sums AB + C SMEM against the same 232 KB B200 envelope as the
        # ab=3 gate, using the REAL DEFAULT epilogue tile — which depends on
        # source-C presence: 256x256 16-bit is (128, 64) WITH source C (residual
        # family, 16 KB/stage) but (128, 32) WITHOUT one (plain matmul, 8
        # KB/stage). At the canonical 256x256x128 cluster_m=2 tile: ab=2 + c=4
        # fits (the foundation depth); ab=3 + c=4 overflows (matching the
        # cycle-90 probe where a directly sampled 256x256 ab=3 + c=4 hit a raw
        # ``ptxas: too much shared`` error). Uses a plain (no-epilogue) matmul so
        # the residual aux-TMA projection (which sets the producer's ring) does
        # not claim the sampled candidate — the admission gate is the only
        # thing acting on c=4.
        # The SMEM budget is MOCKED to the B200 value so the gate is exercised
        # deterministically on any cute host (``@onlyBackends`` does not imply
        # B200).
        #
        # An fp16 (NOT bf16) matmul is used so the generalized TVM-FFI
        # direct-entry seed — which is bf16-only — is INELIGIBLE here. On a
        # bf16-eligible shape ``_fix_target1_tvm_ffi_search_config`` claims every
        # cluster_m=2 candidate and projects it onto the validated FFI envelope
        # (ab=3, c=2), which would shadow the c-stages gate before it could act.
        # fp16 still records the ab=3 SMEM-budget constraints (16-bit), so the
        # c-stages gate is exercised in isolation at the canonical cluster_m=2
        # 256x256x128 tile.
        b200_budget = 232448 - 28 * 1024  # optin cap - ab=3 reservation

        @helion.kernel(backend="cute")
        def cute_matmul_plain(
            x: torch.Tensor,
            y: torch.Tensor,
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = acc.to(x.dtype)
            return out

        args = (
            torch.empty([6144, 6144], device=DEVICE, dtype=torch.float16),
            torch.empty([6144, 6144], device=DEVICE, dtype=torch.float16),
        )
        with (
            patch_cute_mma_support(),
            patch(
                "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
                return_value=132,
            ),
            patch.object(
                target_facts,
                "per_cta_ab_smem_budget_bytes",
                return_value=b200_budget,
            ),
        ):
            bound = cute_matmul_plain.bind(args)
        spec = bound.config_spec
        tcfg = spec._cute_tcgen05_config
        # The DEFAULT epilogue tile for a 256x256 16-bit tile depends on
        # source-C presence (N shrinks when no C tile competes for SMEM).
        self.assertEqual(
            tcgen05_default_epilogue_tile_size(
                256, 256, elem_width_d=16, elem_width_c=16
            ),
            (128, 64),
        )
        self.assertEqual(
            tcgen05_default_epilogue_tile_size(
                256, 256, elem_width_d=16, elem_width_c=None
            ),
            (128, 32),
        )
        # With source-C (residual family, 16 KB/stage): ab=2 + c=4 = 192 KB fits;
        # ab=3 + c=4 = 256 KB overflows.
        self.assertTrue(
            smem.c_stages_fits(
                tcfg,
                bm=256,
                bn=256,
                bk=128,
                cluster_m=2,
                ab_stages=2,
                c_stages=4,
                has_source_c=True,
            )
        )
        self.assertFalse(
            smem.c_stages_fits(
                tcfg,
                bm=256,
                bn=256,
                bk=128,
                cluster_m=2,
                ab_stages=3,
                c_stages=4,
                has_source_c=True,
            )
        )
        # Without source-C (plain matmul, 8 KB/stage): ab=3 + c=4 = 224 KB still
        # overflows the conservative budget (the cycle-90 probe confirmed the
        # plain 256x256 ab=3 + c=4 hits raw ptxas ``too much shared``).
        self.assertFalse(
            smem.c_stages_fits(
                tcfg,
                bm=256,
                bn=256,
                bk=128,
                cluster_m=2,
                ab_stages=3,
                c_stages=4,
                has_source_c=False,
            )
        )
        # True admission gate: a DIRECTLY sampled 256x256 ab=3 + c=4 candidate
        # (no projection claims it — plain matmul, no aux) is demoted to c=2 so
        # tuning never reaches the raw ptxas overflow. ab=3 alone fits, so the
        # ab-stages gate keeps it — only c is demoted.
        #
        # Exercise the c-stages admission gate (``_fix_c_stages_search_config``)
        # DIRECTLY rather than through the full ``fix_search_config`` chain.
        # Since the generalized TVM-FFI direct-entry seed is now eligible for
        # ANY structurally-valid 16-bit shape (including fp16 6144³), the FFI
        # projection in ``fix_search_config`` would otherwise claim every
        # cluster_m=2 candidate and project it onto the validated (ab=3, c=2)
        # EXPLICIT_EPI_TILE envelope — shadowing the DEFAULT-layout c-stages
        # gate. Calling the gate directly keeps the test focused on the
        # c-stages budget demotion it is meant to validate.
        tcfg.search_enabled = True
        ab3_c4 = helion.Config(
            block_sizes=[256, 256, 128],
            indexing=["tensor_descriptor", "tensor_descriptor", "tensor_descriptor"],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=3,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=4,
            tcgen05_strategy=Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value,
            tcgen05_persistence_model="static_persistent",
        )
        # The budget is already recorded in the constraints from bind (mocked to
        # B200 above), so the gate is deterministic here.
        repair._fix_c_stages_search_config(tcfg, ab3_c4.config)
        self.assertEqual(ab3_c4.config["tcgen05_ab_stages"], 3)
        self.assertEqual(ab3_c4.config["tcgen05_c_stages"], 2)
        # ab=2 + c=4 (fits) is preserved by the gate.
        ab2_c4 = helion.Config(
            block_sizes=[256, 256, 128],
            indexing=["tensor_descriptor", "tensor_descriptor", "tensor_descriptor"],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=2,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=4,
            tcgen05_strategy=Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value,
            tcgen05_persistence_model="static_persistent",
        )
        repair._fix_c_stages_search_config(tcfg, ab2_c4.config)
        self.assertEqual(ab2_c4.config["tcgen05_c_stages"], 4)
        # Fail CLOSED: with no recorded SMEM budget (non-B200 / CPU host, where
        # ``ab_stages_three_search_constraints`` is None) a sampled c=4 cannot be
        # proven to fit, so it is demoted to 2 rather than left to overflow.
        tcfg.ab_stages_three_search_constraints = None
        ab2_c4_no_budget = helion.Config(
            block_sizes=[256, 256, 128],
            indexing=["tensor_descriptor", "tensor_descriptor", "tensor_descriptor"],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=2,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=4,
            tcgen05_strategy=Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value,
            tcgen05_persistence_model="static_persistent",
        )
        repair._fix_c_stages_search_config(tcfg, ab2_c4_no_budget.config)
        self.assertEqual(ab2_c4_no_budget.config["tcgen05_c_stages"], 2)

    @onlyBackends(["cute"])
    def test_cute_tcgen05_ab_stages_budget_gate(self) -> None:
        # Cycle 97: ab=3 is BUDGET-AWARE-SEARCHABLE. The for_search ab cap is
        # lifted to 3 wherever ab=3 is admissible (constraints recorded), and
        # ``_fix_ab_stages_search_config`` demotes a sampled ab=3 that does not fit
        # — fail-CLOSED, mirroring the c-stages budget gate. The new dimension over
        # the bare-AB gate is REAL source-C presence, keyed on the PRECISE
        # ``exact_shape_aux_kernel_detected`` (rank-2 exact-shape residual_add), NOT
        # the broad ``aux_kernel_detected`` (which is also True for a rowvec bias
        # that has no source-C ring). A real source-C kernel materializes the larger
        # (128, 64) C ring, so AB(ab=3) + C overflows the 232 KiB B200 cap even at
        # c=2 and MUST demote; the plain / rowvec-bias family (no source-C ring)
        # keeps the calibrated bare-AB admission so its ab=3 cluster_m=2 winner stays
        # searchable (cycle-97 force-config: bias 256x256x128 cluster_m=2 ab=3
        # compiles + runs, T16 639.7 / T2 460.1 TF). The SMEM budget is MOCKED to the
        # B200 value so the gate is deterministic on any cute host.
        b200_budget = 232448 - 28 * 1024  # optin cap - ab=3 reservation

        @helion.kernel(backend="cute")
        def cute_matmul_plain(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = acc.to(x.dtype)
            return out

        kernel = fresh(cute_matmul_bias)

        @helion.kernel(backend="cute")
        def cute_matmul_residual_add(
            x: torch.Tensor, y: torch.Tensor, residual: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = (acc + residual[tile_m, tile_n]).to(x.dtype)
            return out

        plain_args = (
            torch.empty([6144, 6144], device=DEVICE, dtype=torch.bfloat16),
            torch.empty([6144, 6144], device=DEVICE, dtype=torch.bfloat16),
        )
        bias_args = (
            torch.empty([1024, 4096], device=DEVICE, dtype=torch.bfloat16),
            torch.empty([4096, 1024], device=DEVICE, dtype=torch.bfloat16),
            torch.empty([1024], device=DEVICE, dtype=torch.bfloat16),
        )
        # T16 shape (4096x4096x512): K=512 -> bk=128 -> 4 divisible k-tiles, so
        # cluster_m=2 search IS admitted (passes ``cluster_m2_bk_is_valid``). Used
        # for the END-TO-END bias guard below — unlike the 1024x4096x1024 bias
        # above (cluster_m=2 search OFF -> reprojects to cluster_m=1).
        bias_t16_args = (
            torch.empty([4096, 512], device=DEVICE, dtype=torch.bfloat16),
            torch.empty([512, 4096], device=DEVICE, dtype=torch.bfloat16),
            torch.empty([4096], device=DEVICE, dtype=torch.bfloat16),
        )
        residual_args = (
            torch.empty([6144, 6144], device=DEVICE, dtype=torch.bfloat16),
            torch.empty([6144, 6144], device=DEVICE, dtype=torch.bfloat16),
            torch.empty([6144, 6144], device=DEVICE, dtype=torch.bfloat16),
        )
        with (
            patch_cute_mma_support(),
            patch(
                "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
                return_value=132,
            ),
            patch.object(
                target_facts, "per_cta_smem_capacity_bytes", return_value=232448
            ),
            patch.object(
                target_facts,
                "per_cta_ab_smem_budget_bytes",
                return_value=b200_budget,
            ),
        ):
            plain_bound = cute_matmul_plain.bind(plain_args)
            bias_bound = kernel.bind(bias_args)
            bias_t16_bound = kernel.bind(bias_t16_args)
            residual_bound = cute_matmul_residual_add.bind(residual_args)

        plain_tcfg = plain_bound.config_spec._cute_tcgen05_config
        bias_tcfg = bias_bound.config_spec._cute_tcgen05_config
        bias_t16_tcfg = bias_t16_bound.config_spec._cute_tcgen05_config
        residual_tcfg = residual_bound.config_spec._cute_tcgen05_config
        # Plain: no aux at all. Bias: broad aux True but NO source-C ring (rowvec).
        # Residual: real rank-2 exact-shape source-C.
        self.assertFalse(plain_tcfg.aux_kernel_detected)
        self.assertFalse(plain_tcfg.exact_shape_aux_kernel_detected)
        self.assertTrue(bias_tcfg.aux_kernel_detected)
        self.assertFalse(bias_tcfg.exact_shape_aux_kernel_detected)
        self.assertTrue(residual_tcfg.aux_kernel_detected)
        self.assertTrue(residual_tcfg.exact_shape_aux_kernel_detected)

        # The plain output has an exact allocation proof for deeper paired-CTA
        # pipelines, and so do the bias and residual epilogues below; the
        # separate AB/source-C budget checks below decide what fits.
        self.assertTrue(surface.paired_pipeline_search_enabled(plain_tcfg))
        # (the plain 16-bit pair's ring may take a 17th stage; the bias and
        # residual epilogues keep 16)
        self.assertEqual(
            surface.optional_fragments(plain_tcfg, for_search=True)[
                "tcgen05_ab_stages"
            ].high,
            TCGEN05_PAIRED_MAX_AB_STAGES,
        )
        # The broadcast (rowvec) bias records its row in the allocation proof
        # (a ``pre_acc_wait`` row stage the model charges) and takes the
        # budget-aware ring. An exact-shape 16-bit auxiliary load is a
        # register-resident SIMT load that takes no shared memory, so the
        # residual kernel keeps the complete allocation proof (facts that record
        # the auxiliary loads) and the same budget-aware ring as the plain GEMM.
        self.assertIsNotNone(bias_tcfg.pipeline_smem_facts)
        self.assertEqual(len(bias_tcfg.pipeline_smem_facts.rows), 1)
        self.assertEqual(
            surface.optional_fragments(bias_tcfg, for_search=True)[
                "tcgen05_ab_stages"
            ].high,
            TCGEN05_SMEM_AWARE_MAX_AB_STAGES,
        )
        self.assertIsNotNone(residual_tcfg.pipeline_smem_facts)
        self.assertTrue(residual_tcfg.pipeline_smem_facts.has_auxiliary_loads)
        self.assertEqual(
            surface.optional_fragments(residual_tcfg, for_search=True)[
                "tcgen05_ab_stages"
            ].high,
            TCGEN05_SMEM_AWARE_MAX_AB_STAGES,
        )

        def _ab3_config(cluster_m: int = 2) -> helion.Config:
            return helion.Config(
                block_sizes=[256, 256, 128],
                indexing=[
                    "tensor_descriptor",
                    "tensor_descriptor",
                    "tensor_descriptor",
                ],
                pid_type="persistent_interleaved",
                tcgen05_cluster_m=cluster_m,
                tcgen05_cluster_n=1,
                tcgen05_ab_stages=3,
                tcgen05_acc_stages=2,
                tcgen05_c_stages=2,
                tcgen05_strategy=Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value,
                tcgen05_persistence_model="static_persistent",
            )

        # PLAIN (no source-C): the bare AB pipeline (192 KiB at cluster_m=2) fits
        # the 199 KiB budget and the small no-source-C epilogue D ring rides the
        # non-AB reservation — the ab=3 winner is PRESERVED.
        plain_ab3 = _ab3_config()
        repair.fix_search_config(plain_tcfg, plain_ab3.config)
        self.assertEqual(plain_ab3.config["tcgen05_ab_stages"], 3)

        # BIAS (broad-aux True, source-C False): the rowvec bias has NO source-C
        # ring, so the gate's NON-source-C branch admits the same 192 KiB bare-AB
        # ab=3 at cluster_m=2. This is the case that exercises the precise-signal
        # fix — under the old broad ``aux_kernel_detected`` branch the gate would
        # have wrongly demoted it (cycle-97 force-config proved bias 256x256x128
        # cluster_m=2 ab=3 fits + runs). Call the gate in ISOLATION because the
        # full chain's cluster_m=2 projection (``_fix_cluster_m2_search_config``)
        # can reproject a bias candidate to cluster_m=1 for K-cap reasons unrelated
        # to this gate; the gate itself must KEEP the bias cluster_m=2 ab=3.
        bias_ab3 = _ab3_config()
        repair._fix_ab_stages_search_config(bias_tcfg, bias_ab3.config)
        self.assertEqual(bias_ab3.config["tcgen05_ab_stages"], 3)

        # BIAS END-TO-END (the P2 guard): on a bias shape where cluster_m=2 search
        # is genuinely admitted (T16 = 4096x4096x512, K=512 -> 4 divisible k-tiles),
        # the FULL ``fix_search_config`` chain must KEEP a cluster_m=2 256x256x128
        # ab=3 bias candidate at ab=3 cluster_m=2 — NOT reprojected to cluster_m=1
        # (the cluster_m=2 projection accepts it) and NOT demoted to ab=2 (no
        # source-C ring). This locks in the bias-family "now admits cluster_m=2 ab=3"
        # claim that GATE 2 confirmed empirically (T5/T9/T16), guarding it against a
        # future regression the way the plain/silu winner is already covered.
        self.assertTrue(bias_t16_tcfg.aux_kernel_detected)
        self.assertFalse(bias_t16_tcfg.exact_shape_aux_kernel_detected)
        self.assertIsNotNone(bias_t16_tcfg.cluster_m2_search_constraints)
        bias_t16_ab3 = _ab3_config()
        repair.fix_search_config(bias_t16_tcfg, bias_t16_ab3.config)
        self.assertEqual(bias_t16_ab3.config["tcgen05_ab_stages"], 3)
        self.assertEqual(bias_t16_ab3.config["tcgen05_cluster_m"], 2)
        self.assertEqual(bias_t16_ab3.config["block_sizes"][:3], [256, 256, 128])

        # RESIDUAL source-C branch, in ISOLATION. The exact-shape aux-TMA full-tile
        # projection forces ab=2 on a cluster_m=2 candidate BEFORE the gate runs, so
        # to exercise the gate's source-C branch directly we call it on a cluster_m=1
        # residual candidate (which no projection claims): AB(ab=3) + (128, 64) C
        # ring overflows even at cluster_m=1, so it DEMOTES to 2.
        residual_cm1_ab3 = _ab3_config(cluster_m=1)
        repair._fix_ab_stages_search_config(residual_tcfg, residual_cm1_ab3.config)
        self.assertEqual(residual_cm1_ab3.config["tcgen05_ab_stages"], 2)

        # And the same residual source-C branch demotes a cluster_m=2 candidate too
        # (independent of the aux-TMA projection): call the gate in isolation.
        residual_cm2_ab3 = _ab3_config(cluster_m=2)
        repair._fix_ab_stages_search_config(residual_tcfg, residual_cm2_ab3.config)
        self.assertEqual(residual_cm2_ab3.config["tcgen05_ab_stages"], 2)

        # Full chain on the cluster_m=2 residual: the aux-TMA projection forces ab=2
        # first, and the gate is consistent (still 2).
        residual_full = _ab3_config(cluster_m=2)
        repair.fix_search_config(residual_tcfg, residual_full.config)
        self.assertEqual(residual_full.config["tcgen05_ab_stages"], 2)

        # cluster_m=1 256x256 plain ab=3 overflows bare-AB (384 KiB > budget) and is
        # demoted even without a source-C.
        plain_cm1_ab3 = _ab3_config(cluster_m=1)
        repair.fix_search_config(plain_tcfg, plain_cm1_ab3.config)
        self.assertEqual(plain_cm1_ab3.config["tcgen05_ab_stages"], 2)

        # Fail CLOSED: with no recorded SMEM budget the sampled plain ab=3 cannot be
        # proven to fit, so it is demoted to 2 rather than left to overflow.
        plain_tcfg.ab_stages_three_search_constraints = None
        plain_ab3_no_budget = _ab3_config()
        repair.fix_search_config(plain_tcfg, plain_ab3_no_budget.config)
        self.assertEqual(plain_ab3_no_budget.config["tcgen05_ab_stages"], 2)

    @onlyBackends(["cute"])
    def test_cute_tcgen05_c_input_seed_respects_disable_heuristics(self) -> None:
        @helion.kernel(backend="cute", disable_autotuner_heuristics=True)
        def cute_matmul_bias_residual_gelu(
            x: torch.Tensor,
            y: torch.Tensor,
            bias: torch.Tensor,
            residual: torch.Tensor,
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = torch.nn.functional.gelu(
                    1.25 * acc + 0.5 * residual[tile_m, tile_n] + bias[tile_n],
                    approximate="tanh",
                ).to(x.dtype)
            return out

        args = (
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
        )
        with patch_cute_mma_support():
            bound = cute_matmul_bias_residual_gelu.bind(args)

        self.assertTrue(bound.config_spec.tcgen05.aux_kernel_detected)
        self.assertEqual(bound.config_spec.compiler_seed_configs, [])
        self.assertEqual(bound.config_spec.autotuner_heuristics, [])

    @onlyBackends(["cute"])
    def test_cute_tcgen05_cluster_m2_edge_ab2_seed_ignores_ab3_budget(
        self,
    ) -> None:
        args = (
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([5000, 5000], device=DEVICE, dtype=HALF_DTYPE),
        )
        with patch_cute_mma_support():
            bound = fresh(cute_matmul_bias_residual_gelu).bind(args)

        spec = bound.config_spec
        self.assertTrue(spec.tcgen05.search_enabled)
        self.assertTrue(spec.tcgen05.aux_kernel_detected)
        config_dict: dict[str, object] = {
            "block_sizes": [128, 128, 64],
            "indexing": ["tensor_descriptor"] * spec.indexing.length,
            "l2_groupings": [TCGEN05_TWO_CTA_SEED_L2_GROUPING],
            "pid_type": "flat",
            "tcgen05_cluster_m": 2,
            "tcgen05_ab_stages": TCGEN05_TWO_CTA_EDGE_K_TAIL_AB_STAGES,
            "tcgen05_acc_stages": TCGEN05_TWO_CTA_EDGE_K_TAIL_ACC_STAGES,
            "tcgen05_c_stages": TCGEN05_TWO_CTA_EDGE_K_TAIL_C_STAGES,
        }
        with patch.object(smem, "ab_stages_three_fits", return_value=False):
            repair.fix_search_config(spec._cute_tcgen05_config, config_dict)

        self.assertEqual(config_dict["tcgen05_cluster_m"], 2)
        self.assertEqual(config_dict["pid_type"], "persistent_interleaved")
        self.assertEqual(
            config_dict["block_sizes"][:3],
            [
                TCGEN05_TWO_CTA_BLOCK_M,
                TCGEN05_TWO_CTA_BLOCK_N,
                TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K,
            ],
        )
        self.assertEqual(
            config_dict["tcgen05_ab_stages"],
            TCGEN05_TWO_CTA_EDGE_K_TAIL_AB_STAGES,
        )
        self._assert_cute_tcgen05_edge_k_tail_seed_overrides(config_dict)

    @onlyBackends(["cute"])
    def test_cute_tcgen05_two_cta_seeded_in_initial_populations(self) -> None:
        args = (
            torch.empty([4096, 4096], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([4096, 4096], device=DEVICE, dtype=HALF_DTYPE),
        )
        with (
            patch_cute_mma_support(),
            patch.object(
                target_facts, "per_cta_smem_capacity_bytes", return_value=232448
            ),
        ):
            bound = fresh(cute_matmul_mma).bind(args)
        self.assertIn(
            CuteTcgen05ClusterM2Heuristic.name,
            bound.config_spec.autotuner_heuristics,
        )

        # fp16 4096³ is now FFI-eligible, so the leading compiler seed is the
        # generalized TVM-FFI direct-entry cluster_m=2 seed (previously fp16 was
        # bf16-only for the FFI seed, so the leading seed was the cluster_m=1
        # universal default). The DEFAULT-layout cluster_m=2 seed is also
        # emitted and remains distinct after normalization.
        config_gen = bound.config_spec.create_config_generation()
        zero_flat = config_gen.random_population_flat(0)
        self.assertEqual(len(zero_flat), 1)
        zero_config = config_gen.unflatten(zero_flat[0])
        self.assertEqual(zero_config.config["tcgen05_cluster_m"], 2)
        one_flat = config_gen.random_population_flat(1)
        self.assertEqual(len(one_flat), 1)
        one_config = config_gen.unflatten(one_flat[0])
        self.assertEqual(one_config.config["tcgen05_cluster_m"], 2)
        one_config_population = config_gen.random_population(1)
        self.assertEqual(len(one_config_population), 1)
        self.assertEqual(one_config_population[0].config["tcgen05_cluster_m"], 2)
        seeded_configs = config_gen.random_population(3)
        self._assert_cute_tcgen05_cluster_m2_seeded(
            seeded_configs,
            expected_block_k=128,
            expected_indexing_length=3,
        )
        expected_seed_modes = {
            (Tcgen05LayoutStrategy.DEFAULT.value, False),
            (Tcgen05LayoutStrategy.EXPLICIT_EPI_TILE.value, True),
        }
        seeded_modes = {
            (
                config.config.get("tcgen05_layout_strategy"),
                config.config.get(TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY) is True,
            )
            for config in seeded_configs
        }
        self.assertTrue(expected_seed_modes.issubset(seeded_modes))

        acf_config_gen = bound.config_spec.create_config_generation(
            advanced_controls_files=["/tmp/helion-test.acf"]
        )
        acf_configs = acf_config_gen.random_population(2)
        # Future heuristics may add more compiler seeds; this test only
        # requires the CuTe cluster-m2 seed to be present.
        self.assertGreaterEqual(len(acf_configs), 2)
        acf_seed_configs = [
            config
            for config in acf_configs
            if config.config["advanced_controls_file"] == "/tmp/helion-test.acf"
        ]
        self.assertGreaterEqual(len(acf_seed_configs), 1)
        self.assertLessEqual(
            {config.config["advanced_controls_file"] for config in acf_configs},
            {"", "/tmp/helion-test.acf"},
        )
        self._assert_cute_tcgen05_cluster_m2_seeded(
            acf_seed_configs,
            expected_block_k=128,
            expected_indexing_length=3,
        )

        with patch.object(
            PatternSearch, "_find_similar_cached_configs", return_value=[]
        ):
            search = PatternSearch(
                bound,
                args,
                initial_population=30,
                initial_population_strategy=InitialPopulationStrategy.FROM_BEST_AVAILABLE,
                best_available_pad_random=False,
            )
            configs = [
                search.config_gen.unflatten(flat)
                for flat in search._generate_initial_population_flat()
            ]
        # FROM_BEST_AVAILABLE must retain both compiler-owned strategies so the
        # autotuner measures the ordinary and direct-entry kernels.
        self.assertGreaterEqual(len(configs), 2)
        self._assert_cute_tcgen05_cluster_m2_seeded(
            configs,
            expected_block_k=128,
            expected_indexing_length=3,
        )
        best_available_modes = {
            (
                config.config.get("tcgen05_layout_strategy"),
                config.config.get(TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY) is True,
            )
            for config in configs
        }
        self.assertTrue(expected_seed_modes.issubset(best_available_modes))

        # The dense aligned-N family's search seed (the clipped width the
        # wave model ranks first, ``dense_aligned_n_search_seed_configs``:
        # 192-column pairs here) is a CTA pair of its own family, persistent
        # interleaved; the cluster-m2 heuristic's pairs are the rest.
        aligned_n_configs = [
            config
            for config in configs
            if config.get("tcgen05_cta_group") == "two"
            and config.get("tcgen05_tile_n", 0)
        ]
        for config in aligned_n_configs:
            self.assertEqual(config["pid_type"], "persistent_interleaved")
        paired_configs = [
            config
            for config in configs
            if config.get("tcgen05_cta_group") == "two"
            and not config.get("tcgen05_tile_n", 0)
        ]
        self.assertTrue(paired_configs)
        facts = bound.config_spec._cute_tcgen05_config.pipeline_smem_facts
        self.assertIsNotNone(facts)
        assert facts is not None
        # The paired seeds are CTA pairs (cluster_n=1); the deepest bk=64
        # SIMT ring of every 256-row pair tile with whole N-tile pairs also
        # carries 2x2 multicast-cluster twins (cluster_n=2) that differ from
        # their pair in nothing else but the raster (one ungrouped, one on
        # the grouped raster), and on moderate grids the canonical 256x256
        # tile also carries two static-persistent fallback-cluster twins
        # (``tcgen05_fallback_cluster=True``, default ``sm_pairs`` cap).
        paired_by_tile: dict[tuple[int, ...], list[helion.Config]] = {}
        for config in paired_configs:
            paired_by_tile.setdefault(tuple(config.block_sizes), []).append(config)
        non_fallback_c2 = [
            config
            for config in paired_configs
            if config["tcgen05_cluster_n"] == 2
            and not config.config.get("tcgen05_fallback_cluster")
        ]
        fallback_c2 = [
            config
            for config in paired_configs
            if config["tcgen05_cluster_n"] == 2
            and config.config.get("tcgen05_fallback_cluster") is True
        ]
        self.assertEqual(
            sorted(
                (tuple(config.block_sizes), config.get("l2_groupings", [1])[0])
                for config in non_fallback_c2
            ),
            [
                ((TCGEN05_TWO_CTA_BLOCK_M, bn, 64), grouping)
                for bn in (64, 128, 256)
                for grouping in (1, TCGEN05_CLUSTER_N2_SEED_L2_GROUPING)
            ],
        )
        self.assertEqual(
            sorted(
                (tuple(config.block_sizes), config.get("l2_groupings", [1])[0])
                for config in fallback_c2
            ),
            [
                ((TCGEN05_TWO_CTA_BLOCK_M, TCGEN05_TWO_CTA_BLOCK_N, 64), grouping)
                for grouping in (1, TCGEN05_CLUSTER_N2_SEED_L2_GROUPING)
            ],
        )
        for config in paired_configs:
            with self.subTest(paired_config=config):
                self.assertEqual(config["tcgen05_cluster_m"], 2)
                self.assertIn(config["tcgen05_cluster_n"], (1, 2))
                self.assertEqual(config["pid_type"], "persistent_blocked")
                self.assertEqual(config["tcgen05_c_stages"], 2)
                self.assertEqual(config["tcgen05_acc_stages"], 2)
                self.assertFalse(config[TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY])
                bm, bn, bk = config.block_sizes
                siblings = paired_by_tile[(bm, bn, bk)]
                deepest = max(
                    cast("int", sibling["tcgen05_ab_stages"]) for sibling in siblings
                )
                if config["tcgen05_cluster_n"] == 2:
                    # The twin sits on the 256-row pair tile at bk=64, at
                    # the tile's deepest ring, beside exactly one pair seed
                    # it matches in every other knob.
                    self.assertEqual(bm, TCGEN05_TWO_CTA_BLOCK_M)
                    self.assertEqual(bk, 64)
                    self.assertEqual(config["tcgen05_ab_stages"], deepest)
                    pairs = [
                        sibling
                        for sibling in siblings
                        if sibling["tcgen05_cluster_n"] == 1
                        and sibling["tcgen05_ab_stages"] == deepest
                    ]
                    self.assertEqual(len(pairs), 1)
                    # The non-fallback twin keeps its CTAs persistent over
                    # co-resident clusters; the moderate-grid fallback twin
                    # keeps the default cap (grid cap is inert under fallback).
                    is_fallback = config.config.get("tcgen05_fallback_cluster") is True
                    self.assertEqual(
                        config["tcgen05_persistent_grid_cap"],
                        "sm_pairs" if is_fallback else "resident_clusters",
                    )
                    base_view = {
                        **config.config,
                        "tcgen05_cluster_n": 1,
                        "tcgen05_persistent_grid_cap": "sm_pairs",
                        "l2_groupings": pairs[0].config.get("l2_groupings", [1]),
                    }
                    if is_fallback:
                        base_view["tcgen05_fallback_cluster"] = pairs[0].config.get(
                            "tcgen05_fallback_cluster", False
                        )
                        # (a fallback cluster launches no even grid,
                        # ``repair.even_grid_differs``: the pair's seed alone
                        # carries the even rounds)
                        rounds = "tcgen05_persistent_grid_rounds"
                        self.assertEqual(config[rounds], "cap")
                        base_view[rounds] = pairs[0].config[rounds]
                    self.assertEqual(
                        base_view,
                        {
                            **pairs[0].config,
                            "l2_groupings": pairs[0].config.get("l2_groupings", [1]),
                        },
                    )
                self.assertLessEqual(
                    pipeline_smem_bytes(
                        facts,
                        bm=bm,
                        bn=bn,
                        bk=bk,
                        ab_stages=cast("int", config["tcgen05_ab_stages"]),
                        c_stages=2,
                        acc_stages=2,
                    ),
                    facts.capacity_bytes,
                )
                self.assertEqual(
                    config_gen.unflatten(config_gen.flatten(config)), config
                )

    @onlyBackends(["cute"])
    def test_cute_tcgen05_two_cta_seed_indexing_matches_live_spec(self) -> None:
        @helion.kernel(backend="cute")
        def cute_matmul_mma_epilogue(
            x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = (acc + bias[tile_n]).to(x.dtype)
            return out

        args = (
            torch.empty([4096, 4096], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([4096, 4096], device=DEVICE, dtype=HALF_DTYPE),
            torch.empty([4096], device=DEVICE, dtype=HALF_DTYPE),
        )
        with patch_cute_mma_support():
            bound = cute_matmul_mma_epilogue.bind(args)
        self.assertGreater(bound.config_spec.indexing.length, 3)

        configs = bound.config_spec.create_config_generation().random_population(2)
        seeded = [
            config.config
            for config in configs
            if config.config["tcgen05_cluster_m"] == 2
        ]
        # The bias epilogue is an FFI-supported family, so both the DEFAULT and
        # the generalized TVM-FFI cluster_m=2 seeds are emitted; each must carry
        # an indexing list matching the live spec's (wider-than-3) length.
        self.assertGreaterEqual(len(seeded), 1)
        for seed in seeded:
            self.assertEqual(
                len(seed["indexing"]),
                bound.config_spec.indexing.length,
            )


def _paired_copy(
    x: torch.Tensor, y: torch.Tensor, cols: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A row sum, and a copy whose subscript holds the index tensor of one
    tile at two dims: each block of ``t`` is paired with itself."""
    sums = torch.empty([x.size(0)], device=x.device, dtype=x.dtype)
    dst = torch.zeros_like(y)
    for tile_m in hl.tile(x.size(0), block_size=4):
        sums[tile_m] = x[tile_m, :].sum(-1)
    for t in hl.tile(cols.size(0)):
        c = cols[t]
        dst[c, c, :] = y[c, c, :] * 2
    return sums, dst


def _paired_copy_of_planes(
    x: torch.Tensor, y: torch.Tensor, cols: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_paired_copy`` with a kept axis in the row sum and two copied axes."""
    sums = torch.empty([x.size(0), x.size(1)], device=x.device, dtype=x.dtype)
    dst = torch.zeros_like(y)
    for tile_m in hl.tile(x.size(0), block_size=4):
        sums[tile_m, :] = x[tile_m, :, :].sum(-1)
    for t in hl.tile(cols.size(0)):
        c = cols[t]
        dst[c, c, :, :] = y[c, c, :, :] * 2
    return sums, dst


def _paired_copy_of_derived_block(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, cols: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``_paired_copy`` with the block of ``t`` derived from a block size of
    the config, and a copy of the rows of ``z`` in a loop of that size."""
    sums = torch.empty([x.size(0)], device=x.device, dtype=x.dtype)
    dst = torch.zeros_like(y)
    other = torch.empty_like(z)
    rows = hl.register_block_size(2, 4)
    for tile_m in hl.tile(x.size(0), block_size=4):
        sums[tile_m] = x[tile_m, :].sum(-1)
    for t in hl.tile(cols.size(0), block_size=rows // 2):
        c = cols[t]
        dst[c, c, :] = y[c, c, :] * 2
    for tile_k in hl.tile(z.size(0), block_size=rows):
        other[tile_k, :] = z[tile_k, :] * 2
    return sums, dst, other


def _sum_and_copy(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A row sum, and a copy of the rows of ``y`` in a loop of its own."""
    sums = torch.empty([x.size(0)], device=x.device, dtype=x.dtype)
    dst = torch.empty_like(y)
    for tile_m in hl.tile(x.size(0)):
        sums[tile_m] = x[tile_m, :].sum(-1)
    for tile_k in hl.tile(y.size(0)):
        dst[tile_k, :] = y[tile_k, :] * 2
    return sums, dst


class TestTritonReductionHeuristic(TestCase):
    """Lock representative liveness-based reduction seed decisions on both tracks:

    - rms_norm wide (rnumel=16384): the standard path
      (``TritonReductionHeuristic``) seeds a persistent reduction
      (``reduction_loops=[None]``) with the rnumel-ramp warp count.
    - kl_div wide (rnumel=131072): the user-tiled path resolves the complete live
      timeline and caps R_BLOCK instead of going full-N, with M at floor 1.
    """

    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler reduction facts are not collected in ref eager mode")
    def test_rms_norm_wide_seeds_persistent_with_warps(self) -> None:
        rms_norm_fwd = import_example("rms_norm").rms_norm_fwd

        m, n = 2048, 16384
        args = (
            torch.randn([m, n], device=DEVICE, dtype=torch.float32),
            torch.randn([n], device=DEVICE, dtype=torch.float32),
            1e-5,
        )
        heuristic = TritonReductionHeuristic

        # Pin the kernel to the triton backend: autotuner_heuristics is keyed on
        # env.backend_name, and the tileir lane (where @onlyBackends(["triton"]) still
        # runs) has no registered heuristics, so an unpinned kernel yields [] and the
        # assertIn below fails. Pinning keeps backend_name "triton" on every lane.
        kernel = helion.kernel(rms_norm_fwd.fn, backend="triton")

        # Force a tuned target so the test exercises the unified H100/B200 seed on
        # any runner; other hardware uses the narrow standard-only fallback.
        with patch("helion._hardware.get_hardware_info", return_value=HOPPER_HARDWARE):
            bound = kernel.bind(args)

            # The reduction heuristic registered a single reduction descriptor and fired.
            kf = bound.config_spec.reduction_kernel_fact
            self.assertIsNotNone(kf)
            self.assertEqual(len(kf.reductions), 1)
            self.assertEqual(kf.reductions[0].size_hint, n)
            # rms_norm has no separate apply/normalize loop (its apply is over the full
            # row in the reduction scope), so no reduce-then-apply tile is captured.
            self.assertEqual(kf.non_reduction_loop_block_ids, ())
            self.assertIn(
                TritonReductionHeuristic.name,
                bound.config_spec.autotuner_heuristics,
            )
            self.assertTrue(
                heuristic.is_eligible(bound.env, bound.host_function.device_ir)
            )

            # Exactly one compiler seed, and it is the *persistent* standard config.
            seeds = compiler_seed_configs(bound.env, bound.host_function.device_ir)
        self.assertEqual(len(seeds), 1)
        seed = seeds[0].config
        # rnumel ramp: 16384 falls in the (4096, 16384] band -> 16 warps.
        self.assertEqual(seed["block_sizes"], [1])
        self.assertEqual(seed["reduction_loops"], [None])
        self.assertEqual(seed["num_warps"], 16)
        self.assertEqual(seed["num_stages"], 1)

    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler reduction facts are not collected in ref eager mode")
    def test_kl_div_wide_seeds_liveness_r_block_cap(self) -> None:
        kl_div_forward = import_example("kl_div").kl_div_forward

        m, n = 4096, 131072
        # Binding only inspects tensor metadata. Keep the wide, contiguous shape
        # without allocating several GiB of inputs or computing their values.
        log_q = torch.empty([m, n], device="meta")  # @ignore-device-lint
        p = torch.empty_like(log_q)
        args = (log_q, p)
        heuristic = TritonReductionHeuristic

        # Pin the kernel to the triton backend: autotuner_heuristics is keyed on
        # env.backend_name, and the tileir lane (where @onlyBackends(["triton"]) still
        # runs) has no registered heuristics, so an unpinned kernel yields [] and the
        # assertIn below fails. Pinning keeps backend_name "triton" on every lane.
        kernel = helion.kernel(kl_div_forward.fn, backend="triton")

        # Pin the Hopper target and SM count: meta inputs have no physical device.
        # The narrow fallback on other hardware covers only standard reductions.
        # Binding raises the grid floor from the live device's SM count, which a
        # small GPU would lift to two rows.
        with (
            patch("helion._hardware.get_hardware_info", return_value=HOPPER_HARDWARE),
            patch("helion.runtime.get_num_sm", return_value=132),
            patch("helion.autotuner.config_spec.num_compute_units", return_value=132),
        ):
            bound = kernel.bind(args)

            # The complete timeline captures the carried [M, R] state directly.
            kf = bound.config_spec.reduction_kernel_fact
            self.assertIsNotNone(kf)
            self.assertEqual(len(kf.reductions), 1)
            fact = kf.reductions[0]
            self.assertEqual(fact.size_hint, n)
            self.assertTrue(kf.live_tile_steps)
            self.assertTrue(
                any(
                    fact.block_id in tile.dim_block_ids and len(tile.dim_block_ids) >= 2
                    for step in kf.live_tile_steps
                    for tile in step
                    if tile.kind != "global"
                )
            )
            self.assertEqual(kf.non_reduction_loop_block_ids, ())
            self.assertIn(
                TritonReductionHeuristic.name,
                bound.config_spec.autotuner_heuristics,
            )
            self.assertTrue(
                heuristic.is_eligible(bound.env, bound.host_function.device_ir)
            )

            # Exactly one seed; the peak live timeline caps R_BLOCK well below the
            # full extent, and the grid (M) axis remains at its floor. The serial
            # occupancy exchange retains the 8192-wide chunk for this shape.
            seeds = compiler_seed_configs(bound.env, bound.host_function.device_ir)
        self.assertEqual(len(seeds), 1)
        seed = seeds[0].config
        r_block = seed["block_sizes"][0]
        self.assertEqual(seed["block_sizes"], [8192, 1])
        self.assertLess(r_block, n)
        # Warps follow the selected lane-parallel chunk, not the raw logical extent.
        self.assertEqual(seed["num_warps"], 32)
        self.assertEqual(seed["num_stages"], 1)
        # User-tiled reductions emit through block_sizes, never reduction_loops.
        self.assertNotIn("reduction_loops", seed)

    def _meta_seed(
        self,
        body: object,
        *shapes: tuple[int, ...],
        static_shapes: bool = True,
        int64_args: tuple[int, ...] = (),
        int8_args: tuple[int, ...] = (),
    ) -> dict[str, object]:
        """The Hopper reduction seed of ``body`` bound to meta tensors: fp32,
        or int64 and int8 at the positions ``int64_args`` and ``int8_args``."""
        dtypes = dict.fromkeys(int64_args, torch.int64) | dict.fromkeys(
            int8_args, torch.int8
        )
        args = tuple(
            torch.empty(
                shape,
                device="meta",  # @ignore-device-lint
                dtype=dtypes.get(position, torch.float32),
            )
            for position, shape in enumerate(shapes)
        )
        with (
            patch("helion._hardware.get_hardware_info", return_value=HOPPER_HARDWARE),
            patch("helion.runtime.get_num_sm", return_value=132),
            patch("helion.autotuner.config_spec.num_compute_units", return_value=132),
        ):
            bound = helion.kernel(
                body, backend="triton", static_shapes=static_shapes
            ).bind(args)
            assert bound.host_function is not None
            # The host function resolves a block that the kernel derives from
            # a block size of the config.
            with bound.env, bound.host_function:
                seed = TritonReductionHeuristic.get_seed_config(
                    bound.env, bound.host_function.device_ir
                )
        assert seed is not None
        return seed.config

    @pytest.mark.cpu_only
    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler reduction facts are not collected in ref eager mode")
    def test_copied_full_slice_keeps_the_seed(self) -> None:
        # The second root only copies 2**21-wide rows: its rollable axis is read
        # by no reduction. The seed is still produced, and the live budget
        # gives the copy a chunk rather than a persistent 8 MiB row.
        def sum_and_copy(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, _ = x.shape
            sums = torch.empty([m], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(m):
                sums[tile_m] = x[tile_m, :].sum(-1)
            for tile_k in hl.tile(y.size(0)):
                y[tile_k, :] = y[tile_k, :] * 2
            return sums

        seed = self._meta_seed(sum_and_copy, (1024, 128), (2, 2**21))
        self.assertEqual(seed["reduction_loops"], [None, 16384])

    @pytest.mark.cpu_only
    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler reduction facts are not collected in ref eager mode")
    def test_axis_a_reduction_keeps_is_rolled_within_the_live_budget(self) -> None:
        # The middle axis is a loop of the program that no reduction reads. Kept
        # whole, the tile of the first kernel holds 2**21 elements, which Triton
        # refuses to compile, and the softmax holds 2 MiB a program.
        def row_sums(x: torch.Tensor) -> torch.Tensor:
            a, b, _ = x.shape
            out = torch.empty([a, b], device=x.device, dtype=x.dtype)
            for tile in hl.tile(a):
                out[tile, :] = x[tile, :, :].sum(-1)
            return out

        def softmax(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                rows = x[tile, :, :]
                exps = torch.exp(rows - rows.amax(-1)[:, :, None])
                out[tile, :, :] = exps / exps.sum(-1)[:, :, None]
            return out

        seed = self._meta_seed(row_sums, (8, 512, 4096))
        self.assertEqual((seed["reduction_loops"], seed["num_warps"]), ([8], 32))
        seed = self._meta_seed(softmax, (16, 1024, 512))
        self.assertEqual((seed["reduction_loops"], seed["num_warps"]), ([32], 16))
        # An axis that fits the budget stays whole, and its 16 rows of 256 ask
        # for the warps of 4096 elements, not of 256.
        seed = self._meta_seed(softmax, (64, 16, 256))
        self.assertEqual((seed["reduction_loops"], seed["num_warps"]), ([None], 8))
        # Eight rows of 262144 are 2**21 elements, past the 2**20 of a Triton
        # tensor. The search offers no chunk below 8, but a config may hold one.
        seed = self._meta_seed(row_sums, (2, 16, 262144))
        self.assertEqual(seed["reduction_loops"], [4])
        seed = self._meta_seed(row_sums, (2, 16, 524288))
        self.assertEqual(seed["reduction_loops"], [2])
        # Two full slices of one extent share one reduction dim, which does not
        # roll: the seed has no chunk to choose and keeps the whole tile.
        seed = self._meta_seed(softmax, (16, 512, 512))
        self.assertNotIn("reduction_loops", seed)
        self.assertEqual((seed["block_sizes"], seed["num_warps"]), ([1], 32))

    @pytest.mark.cpu_only
    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler reduction facts are not collected in ref eager mode")
    def test_copied_axis_asks_for_no_warps(self) -> None:
        # ``y`` is 4096 wide, but the only reduction is 128 wide: four warps.
        def scale_rows(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(y)
            for tile in hl.tile(x.size(0)):
                out[tile, :] = y[tile, :] * x[tile, :].sum(-1)[:, None]
            return out

        seed = self._meta_seed(scale_rows, (1024, 128), (1024, 4096))
        self.assertEqual((seed["reduction_loops"], seed["num_warps"]), ([None], 4))

    @pytest.mark.cpu_only
    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler reduction facts are not collected in ref eager mode")
    def test_axis_outside_the_live_set_keeps_the_default_chunk(self) -> None:
        # A constant fill holds no tile, so no budget bounds its axis: whole, the
        # 2**21-wide row would pass the 2**20 elements a Triton tensor may have.
        def sum_and_fill(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            sums = torch.empty([x.size(0)], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(x.size(0)):
                sums[tile_m] = x[tile_m, :].sum(-1)
            for tile_k in hl.tile(y.size(0)):
                y[tile_k, :] = 1.0
            return sums

        seed = self._meta_seed(sum_and_fill, (1024, 128), (2, 2**21))
        self.assertEqual(seed["reduction_loops"], [None, 4096])

    @pytest.mark.cpu_only
    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler reduction facts are not collected in ref eager mode")
    def test_copied_axis_fits_the_budget_beside_a_root_past_it(self) -> None:
        # The first root's 65536-wide row sums hold 2 MiB whatever the chunks.
        # The second root's copy has to fit on its own rather than up to that
        # peak, which would keep its 2**21-wide row whole.
        def row_sums_and_copy(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            sums = torch.empty(x.shape[:2], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(x.size(0)):
                sums[tile_m, :] = x[tile_m, :, :].sum(-1)
            for tile_k in hl.tile(y.size(0)):
                y[tile_k, :] = y[tile_k, :] * 2
            return sums

        for rows in (2, 8):
            seed = self._meta_seed(row_sums_and_copy, (2, 8, 65536), (rows, 2**21))
            blocks, loops = seed["block_sizes"], seed["reduction_loops"]
            assert isinstance(blocks, list) and isinstance(loops, list)
            # Two fp32 tiles of one chunk for each row of the program.
            self.assertGreater(loops[1], 4096)
            self.assertLessEqual(
                2 * 4 * loops[1] * blocks[1],
                TritonReductionHeuristic.NORMAL_LIVE_BUDGET,
            )

    @pytest.mark.cpu_only
    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler reduction facts are not collected in ref eager mode")
    def test_kept_axis_fits_the_budget_beside_a_root_past_it(self) -> None:
        # The last root holds two tiles of 1 MiB whatever the chunks. The 512
        # kept rows of the copy are within their default chunk, the whole axis,
        # so nothing held them to the budget but the peak, which that root
        # sets: they grew to 2 MiB, and int8 rows to 2**21 elements a tile.
        def three_roots(
            x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            sums = torch.empty([x.size(0)], device=x.device, dtype=x.dtype)
            dst = torch.empty_like(y)
            other = torch.empty_like(z)
            for tile_m in hl.tile(x.size(0)):
                sums[tile_m] = x[tile_m, :].sum(-1)
            for tile_k in hl.tile(y.size(0), block_size=1):
                dst[tile_k, :, :] = y[tile_k, :, :]
            for tile_i, tile_j in hl.tile(
                [z.size(0), z.size(1)], block_size=[256, 1024]
            ):
                other[tile_i, tile_j] = z[tile_i, tile_j] * 2
            return sums, dst, other

        seed = self._meta_seed(three_roots, (1024, 128), (2, 512, 4096), (256, 1024))
        # One fp32 tile of 8 rows of 4096 is 128 KiB.
        self.assertEqual(seed["reduction_loops"], [None, 8])

    @pytest.mark.cpu_only
    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler reduction facts are not collected in ref eager mode")
    def test_copied_axis_beside_an_unseen_tile_keeps_the_default_chunk(self) -> None:
        # The copy shares the 32768-wide axis with an access over 128 rows that
        # no live tile shows: a constant fill, a broadcast store, a prefetch. The
        # budget allows a copy of one row at least 16384 elements, but 128 pass the
        # 2**20 elements a Triton tensor may have.
        def subscript_fill(
            x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
        ) -> torch.Tensor:
            sums = torch.empty([x.size(0)], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(x.size(0)):
                sums[tile_m] = x[tile_m, :].sum(-1)
            for tile_k in hl.tile(y.size(0)):
                y[tile_k, :] = y[tile_k, :] * 2
            for tile_z in hl.tile(z.size(0), block_size=128):
                z[tile_z, :] = 1.0
            return sums

        def call_fill(
            x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
        ) -> torch.Tensor:
            sums = torch.empty([x.size(0)], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(x.size(0)):
                sums[tile_m] = x[tile_m, :].sum(-1)
            for tile_k in hl.tile(y.size(0)):
                y[tile_k, :] = y[tile_k, :] * 2
            for tile_z in hl.tile(z.size(0), block_size=128):
                hl.store(z, [tile_z, slice(None)], 1.0)
            return sums

        def fixed_rows(
            x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
        ) -> torch.Tensor:
            # The budget alone would shrink a copy of 16 rows below the default.
            sums = torch.empty([x.size(0)], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(x.size(0)):
                sums[tile_m] = x[tile_m, :].sum(-1)
            for tile_k in hl.tile(y.size(0), block_size=16):
                y[tile_k, :] = y[tile_k, :] * 2
            for tile_z in hl.tile(z.size(0), block_size=128):
                hl.store(z, [tile_z, slice(None)], 1.0)
            return sums

        def broadcast(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            sums = torch.empty([x.size(0)], device=x.device, dtype=x.dtype)
            z = torch.empty([128, y.size(1)], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(x.size(0)):
                sums[tile_m] = x[tile_m, :].sum(-1)
            for one, rows in hl.tile([1, 128], block_size=[1, 128]):
                z[rows, :] = y[one, :]
            return sums

        def prefetched(
            x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
        ) -> torch.Tensor:
            sums = torch.empty([x.size(0)], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(x.size(0)):
                sums[tile_m] = x[tile_m, :].sum(-1)
            for tile_k in hl.tile(y.size(0)):
                y[tile_k, :] = y[tile_k, :] * 2
            for tile_z in hl.tile(z.size(0), block_size=128):
                hl.prefetch(z, [tile_z, slice(None, None, 2)])
            return sums

        for body, shapes in (
            (subscript_fill, ((2, 32768), (256, 32768))),
            (call_fill, ((2, 32768), (256, 32768))),
            (fixed_rows, ((16, 32768), (256, 32768))),
            (broadcast, ((2, 32768),)),
            (prefetched, ((2, 32768), (256, 65536))),
        ):
            with self.subTest(body.__name__):
                seed = self._meta_seed(body, (1024, 128), *shapes)
                self.assertEqual(seed["reduction_loops"], [None, 4096])

    @pytest.mark.cpu_only
    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler reduction facts are not collected in ref eager mode")
    def test_copy_between_arguments_keeps_the_default_chunk(self) -> None:
        # ``dst`` may be a view of ``y`` shifted along the row. Whole, the row is
        # read before any of it is stored; in chunks, a store would reach
        # elements that a later chunk reads. A fresh output cannot overlap ``y``.
        def into_argument(
            x: torch.Tensor, y: torch.Tensor, dst: torch.Tensor
        ) -> torch.Tensor:
            sums = torch.empty([x.size(0)], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(x.size(0)):
                sums[tile_m] = x[tile_m, :].sum(-1)
            for tile_k in hl.tile(y.size(0), block_size=16):
                dst[tile_k, :] = y[tile_k, :] * 2
            return sums

        def into_allocation(
            x: torch.Tensor, y: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            sums = torch.empty([x.size(0)], device=x.device, dtype=x.dtype)
            dst = torch.empty_like(y)
            for tile_m in hl.tile(x.size(0)):
                sums[tile_m] = x[tile_m, :].sum(-1)
            for tile_k in hl.tile(y.size(0), block_size=16):
                dst[tile_k, :] = y[tile_k, :] * 2
            return sums, dst

        def within_argument(x: torch.Tensor, buf: torch.Tensor) -> torch.Tensor:
            sums = torch.empty([x.size(0)], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(x.size(0)):
                sums[tile_m] = x[tile_m, :].sum(-1)
            for tile_k in hl.tile(buf.size(0), block_size=16):
                buf[tile_k, 2048:] = buf[tile_k, :4096] * 2
            return sums

        for static_shapes in (True, False):
            seed = self._meta_seed(
                into_argument,
                (1024, 128),
                (16, 4096),
                (16, 4096),
                static_shapes=static_shapes,
            )
            self.assertEqual(seed["reduction_loops"], [None, None])
            seed = self._meta_seed(
                within_argument, (1024, 128), (16, 6144), static_shapes=static_shapes
            )
            self.assertEqual(seed["reduction_loops"], [None, None])
            seed = self._meta_seed(
                into_allocation, (1024, 128), (16, 4096), static_shapes=static_shapes
            )
            self.assertEqual(seed["reduction_loops"], [None, 1024])

    @pytest.mark.cpu_only
    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler reduction facts are not collected in ref eager mode")
    def test_store_in_a_nested_loop_keeps_the_default_chunk(self) -> None:
        # Rolling the 4096-wide axis moves the ``i`` loop into each chunk. With
        # ``idx`` the identity and its reverse, the first pass of a later chunk
        # would overwrite what the second pass of an earlier chunk stored. On a
        # B200 half of ``dst`` then held the first plane of ``y``.
        def nested_store(
            x: torch.Tensor, y: torch.Tensor, idx: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            sums = torch.empty([x.size(0)], device=x.device, dtype=x.dtype)
            dst = torch.empty([y.size(0), y.size(2)], device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(x.size(0)):
                sums[tile_m] = x[tile_m, :].sum(-1)
            for tile_k in hl.tile(y.size(0), block_size=16):
                for i in hl.grid(2):
                    dst[tile_k, idx[i, :]] = y[tile_k, i, :]
            return sums, dst

        seed = self._meta_seed(
            nested_store, (1024, 128), (16, 2, 4096), (2, 4096), int64_args=(2,)
        )
        self.assertEqual(seed["reduction_loops"], [None, None])

    @pytest.mark.cpu_only
    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler reduction facts are not collected in ref eager mode")
    def test_tile_index_at_two_dims_keeps_its_block(self) -> None:
        # What ``_paired_copy`` reaches depends on the block of ``t``
        # (KNOWN_GAPS.md, one-tiles-index-tensor-at-two-dims-indexes-by-block).
        # Beside the default chunk the block holds both columns. Beside the
        # row of 9000 whole it was 1, a tile split that the seed held before:
        # the block stays, and the row is sized in what it leaves.
        def seed_of(
            body: object,
            *shapes: tuple[int, ...],
            cols: int = 2,
            static: bool = True,
            int8_args: tuple[int, ...] = (),
        ) -> tuple[object, object]:
            seed = self._meta_seed(
                body,
                *shapes,
                (cols,),
                static_shapes=static,
                int64_args=(len(shapes),),
                int8_args=int8_args,
            )
            return seed["block_sizes"], seed["reduction_loops"]

        self.assertEqual(
            seed_of(_paired_copy, (4, 128), (2, 2, 9000)), ([2], [None, 4096])
        )
        # So where the kernel derives the block of ``t`` from a block size of
        # the config: 4 beside the default chunk is a block of 2 for ``t``.
        # The rows of ``z`` are in no tile of the pair, and whole they would
        # leave the block size at 2 as well.
        self.assertEqual(
            seed_of(_paired_copy_of_derived_block, (4, 128), (2, 2, 9000), (4, 512)),
            ([4], [None, 4096, None]),
        )
        self.assertEqual(
            seed_of(_paired_copy_of_derived_block, (4, 128), (2, 2, 512), (4, 65536)),
            ([4], [None, None, 4096]),
        )
        # Here the planes of ``y`` in chunks of 16 leave room for both columns
        # under the peak that the rows of ``x`` set, and whole they do not:
        # the seed is as it was.
        self.assertEqual(
            seed_of(_paired_copy_of_planes, (4, 8, 8192), (2, 2, 64, 1024)),
            ([2], [None, 16]),
        )
        # Here it is the kept axis of ``x`` whose chunks of 8 lower the peak
        # under which both columns fit. The block of ``t`` stays at 2 and the
        # kept axis in its chunks, and the planes of ``y`` take chunks of 8.
        self.assertEqual(
            seed_of(_paired_copy_of_planes, (4, 32, 2048), (2, 2, 16, 1024)),
            ([2], [8, 8]),
        )
        # With dynamic shapes the seed serves later calls. Here a block of 256
        # for the columns raises the peak under which the planes of ``z`` take
        # a block of 4, which wider planes of a later call would take past
        # Triton's limit: the seed is as it was, and splits the columns.

        def planes_in_another_loop(
            x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, cols: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            sums = torch.empty([x.size(0), x.size(1)], device=x.device, dtype=x.dtype)
            dst = torch.zeros_like(y)
            other = torch.empty_like(z)
            for tile_m in hl.tile(x.size(0), block_size=4):
                sums[tile_m, :] = x[tile_m, :, :].sum(-1)
            for t in hl.tile(cols.size(0)):
                c = cols[t]
                dst[c, c] = y[c, c] * 2
            for s in hl.tile(z.size(0)):
                other[s, :, :] = z[s, :, :] * 2
            return sums, dst, other

        shapes = ((4, 128, 512), (256, 256), (4, 8, 2048))
        self.assertEqual(
            seed_of(planes_in_another_loop, *shapes, cols=256), ([256, 4], [16, None])
        )
        self.assertEqual(
            seed_of(planes_in_another_loop, *shapes, cols=256, static=False),
            ([128, 1], [16, None]),
        )

        # Whole, the kept axis of ``x`` is past Triton's limit (4 x 512 x
        # 1024 elements): it has no default chunk to go back to, and stays in
        # chunks of 8 beside the pair's block of 2.
        def kept_axis_beside(
            x: torch.Tensor, y: torch.Tensor, cols: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            sums = torch.empty([x.size(0), x.size(1)], device=x.device, dtype=x.dtype)
            dst = torch.zeros_like(y)
            for tile_m in hl.tile(x.size(0), block_size=4):
                sums[tile_m, :] = x[tile_m, :, :].sum(-1)
            for t in hl.tile(cols.size(0)):
                c = cols[t]
                dst[c, c, :] = y[c, c, :] * 2
            return sums, dst

        self.assertEqual(
            seed_of(kept_axis_beside, (4, 512, 1024), (2, 2, 9000)),
            ([2], [8, 4096]),
        )
        # Only the peak of that axis whole would let both columns of these
        # planes fit, and it is no seed that compiles: the block of 1 beside
        # the chunks of 8 stays as it was.
        self.assertEqual(
            seed_of(_paired_copy_of_planes, (4, 512, 1024), (2, 2, 16, 1024)),
            ([1], [8, None]),
        )

        # Two pairs: the rows of ``y`` whole split the first, and the planes
        # of ``z`` whole the second. Both blocks stay at 2.
        def two_pairs(
            x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, cols: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            sums = torch.empty([x.size(0), x.size(1)], device=x.device, dtype=x.dtype)
            dst = torch.zeros_like(y)
            other = torch.zeros_like(z)
            for tile_m in hl.tile(x.size(0), block_size=4):
                sums[tile_m, :] = x[tile_m, :, :].sum(-1)
            for t in hl.tile(cols.size(0)):
                c = cols[t]
                dst[c, c, :] = y[c, c, :] * 2
            for s in hl.tile(cols.size(0)):
                d = cols[s]
                other[d, d, :, :] = z[d, d, :, :] * 2
            return sums, dst, other

        self.assertEqual(
            seed_of(two_pairs, (4, 8, 8192), (2, 2, 9000), (2, 2, 64, 1024)),
            ([2, 2], [None, 4096, 8]),
        )

        # Two pairs in one grid: beside the default chunk of ``y`` the first
        # has a block of 2 and the second 1, and beside the row whole it is
        # the other way round. Each keeps the larger.
        def pairs_of_one_grid(
            x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, cols: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            sums = torch.empty([x.size(0)], device=x.device, dtype=x.dtype)
            dst = torch.zeros_like(y)
            other = torch.zeros_like(z)
            for tile_m in hl.tile(x.size(0), block_size=4):
                sums[tile_m] = x[tile_m, :].sum(-1)
            for t, s in hl.tile([cols.size(0), cols.size(0)]):
                c = cols[t]
                d = cols[s]
                dst[c, c, s, :] = y[c, c, s, :]
                other[t, d, d, :] = z[t, d, d, :] * 2
            return sums, dst, other

        self.assertEqual(
            seed_of(pairs_of_one_grid, (4, 128), (2, 2, 2, 9000), (2, 2, 2, 4096)),
            ([2, 2], [None, 4096]),
        )

        # With rows of 262144 the element limit cuts one of the two floors,
        # and beside the default chunks the second pair has 1: no seed holds
        # both at 2, and the first one stays.
        def one_grid_and_a_copy(
            x: torch.Tensor,
            y: torch.Tensor,
            z: torch.Tensor,
            w: torch.Tensor,
            cols: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            sums = torch.empty([x.size(0)], device=x.device, dtype=x.dtype)
            dst = torch.zeros_like(y)
            other = torch.zeros_like(z)
            plain = torch.empty_like(w)
            for tile_m in hl.tile(x.size(0), block_size=4):
                sums[tile_m] = x[tile_m, :].sum(-1)
            for t, s in hl.tile([cols.size(0), cols.size(0)]):
                c = cols[t]
                d = cols[s]
                dst[c, c, s, :] = y[c, c, s, :]
                other[t, d, d, :] = z[t, d, d, :] * 2
            for tile_k in hl.tile(w.size(0), block_size=2):
                plain[tile_k, :] = w[tile_k, :]
            return sums, dst, other, plain

        self.assertEqual(
            seed_of(
                one_grid_and_a_copy,
                (4, 128),
                (2, 2, 2, 262144),
                (2, 2, 2, 4096),
                (2, 262144),
            ),
            ([1, 2], [None, 16384]),
        )

        # The blocks compared are the seeds': beside the default chunk the
        # allocation has a block of 32 for these int8 rows, which the element
        # limit takes to 16, the block that the seed has beside the whole row.
        def plain_pair(
            x: torch.Tensor, y: torch.Tensor, cols: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            sums = torch.empty([x.size(0), x.size(1)], device=x.device, dtype=x.dtype)
            dst = torch.zeros_like(y)
            for tile_m in hl.tile(x.size(0), block_size=4):
                sums[tile_m, :] = x[tile_m, :, :].sum(-1)
            for t in hl.tile(cols.size(0)):
                c = cols[t]
                dst[c, c, :] = y[c, c, :]
            return sums, dst

        shapes = ((4, 8, 32768), (32, 32, 2048))
        self.assertEqual(
            seed_of(plain_pair, *shapes, cols=32, int8_args=(1,)),
            ([16], [None, None]),
        )

        # A block that the kernel derives has no such limit on its seed: the
        # one of the default chunks has 64, 32 for ``t``, and a tile of 2**21
        # elements. The first seed stays.
        def derived_plain_pair(
            x: torch.Tensor, y: torch.Tensor, cols: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            sums = torch.empty([x.size(0), x.size(1)], device=x.device, dtype=x.dtype)
            dst = torch.zeros_like(y)
            rows = hl.register_block_size(2, 64)
            for tile_m in hl.tile(x.size(0), block_size=4):
                sums[tile_m, :] = x[tile_m, :, :].sum(-1)
            for t in hl.tile(cols.size(0), block_size=rows // 2):
                c = cols[t]
                dst[c, c, :] = y[c, c, :]
            return sums, dst

        self.assertEqual(
            seed_of(derived_plain_pair, *shapes, cols=32, int8_args=(1,)),
            ([32], [None, None]),
        )

    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler reduction facts are not collected in ref eager mode")
    def test_tile_index_at_two_dims_reaches_every_pair_at_the_default(self) -> None:
        # ``_paired_copy`` at the autotune-off default: the block holds both
        # columns, so the copy reaches the four pairs of them. With the row of
        # ``y`` whole and a block of 1, a B200 wrote the two pairs
        # ``(c[i], c[i])`` and left the other half of ``dst`` zero.
        kernel = helion.kernel(_paired_copy, autotune_effort="none", static_shapes=True)
        x = torch.randn([4, 128], device=DEVICE)
        y = torch.randn([2, 2, 9000], device=DEVICE)
        cols = torch.tensor([0, 1], device=DEVICE)
        sums, dst = kernel(x, y, cols)
        torch.testing.assert_close(sums, x.sum(-1), rtol=1e-4, atol=1e-4)
        env = kernel.bind((x, y, cols)).env
        if env.backend_name != "triton" or not TritonReductionHeuristic.should_promote(
            env
        ):
            # The default config of another target or backend has a block of 1
            # for the two columns, and reaches the two pairs.
            self.skipTest("the reduction seed is not this target's default")
        self.assertIn(
            TritonReductionHeuristic.name, env.config_spec.seeds.autotuner_heuristics
        )
        torch.testing.assert_close(dst, y * 2)

    @pytest.mark.cpu_only
    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler reduction facts are not collected in ref eager mode")
    def test_symbolic_extent_holds_the_copied_chunk_to_its_default(self) -> None:
        # With dynamic shapes the seed of this call serves every later size, so
        # a chunk sized for this call's extents does not pass the default one.
        def into_allocation(
            x: torch.Tensor, y: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            sums = torch.empty([x.size(0)], device=x.device, dtype=x.dtype)
            dst = torch.empty_like(y)
            for tile_m in hl.tile(x.size(0)):
                sums[tile_m] = x[tile_m, :].sum(-1)
            for tile_k in hl.tile(y.size(0), block_size=2):
                dst[tile_k, :] = y[tile_k, :] * 2
            return sums, dst

        def row_sums(x: torch.Tensor) -> torch.Tensor:
            a, b, _ = x.shape
            out = torch.empty([a, b], device=x.device, dtype=x.dtype)
            for tile in hl.tile(a):
                out[tile, :] = x[tile, :, :].sum(-1)
            return out

        def scale_rows(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(y)
            for tile in hl.tile(x.size(0)):
                out[tile, :] = y[tile, :] * x[tile, :].sum(-1)[:, None]
            return out

        def weigh_rows(y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(y)
            for tile in hl.tile(y.size(0)):
                out[tile, :] = y[tile, :] * w[:].sum()
            return out

        def shared_block(
            x: torch.Tensor, y: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            sums = torch.empty([x.size(0)], device=x.device, dtype=x.dtype)
            dst = torch.empty_like(y)
            rows = hl.register_block_size(1, 2)
            for tile_m in hl.tile(x.size(0), block_size=rows):
                sums[tile_m] = x[tile_m, :].sum(-1)
            for tile_k in hl.tile(y.size(0), block_size=rows):
                dst[tile_k, :] = y[tile_k, :] * 2
            return sums, dst

        def seed_of(
            body: object, *shapes: tuple[int, ...], static: bool
        ) -> tuple[object, object, object]:
            seed = self._meta_seed(body, *shapes, static_shapes=static)
            return seed["block_sizes"], seed["reduction_loops"], seed["num_warps"]

        x = (1024, 128)
        # Two rows of 8192 fit the budget whole, and whole a row is as wide as
        # the call's: 2**21 elements of a later call would not compile.
        self.assertEqual(
            seed_of(into_allocation, x, (2, 8192), static=True),
            ([256], [None, None], 8),
        )
        self.assertEqual(
            seed_of(into_allocation, x, (2, 8192), static=False),
            ([256], [None, 4096], 8),
        )
        # 16384 rows of 2 elements fit the budget. A later call with rows of
        # 128 elements would load 2**21 at that chunk.
        self.assertEqual(
            seed_of(row_sums, (8, 32768, 2), static=True), ([1], [16384], 32)
        )
        self.assertEqual(
            seed_of(row_sums, (8, 32768, 2), static=False), ([1], [4096], 16)
        )
        # A chunk below the default is as safe at a later size.
        self.assertEqual(
            seed_of(row_sums, (8, 512, 4096), static=False), ([1], [8], 32)
        )
        # Held to its default chunk, the row of ``y`` leaves budget that the
        # block of its tiles takes, [64, 4] here: 16 programs for the 64 rows
        # of ``y``, and 3 times the time on a B200. That block is no larger
        # than the kernel takes beside the chunk of static shapes, whether
        # that is 16384 of the row or the row whole. The block of ``x``, which
        # a reduction reads, stays.
        for width, static_chunk in ((65536, 16384), (9000, None)):
            self.assertEqual(
                seed_of(_sum_and_copy, x, (64, width), static=True),
                ([16, 1], [None, static_chunk], 8),
            )
            self.assertEqual(
                seed_of(_sum_and_copy, x, (64, width), static=False),
                ([64, 1], [None, 4096], 8),
            )
        # Here the loop of the copy holds a reduction as well. The warps are
        # chosen for the segments of its programs, and a program of fewer rows
        # sums ``w`` more often: the block stays at 2, where static shapes take
        # 1, whether the reduction reads the rows of the block or not.
        self.assertEqual(
            seed_of(scale_rows, (4096, 64), (4096, 9000), static=True),
            ([1], [None], 8),
        )
        self.assertEqual(
            seed_of(scale_rows, (4096, 64), (4096, 9000), static=False),
            ([2], [4096], 4),
        )
        self.assertEqual(
            seed_of(weigh_rows, (4096, 9000), (16384,), static=True),
            ([1], [None], 16),
        )
        self.assertEqual(
            seed_of(weigh_rows, (4096, 9000), (16384,), static=False),
            ([2], [4096], 16),
        )
        # So does a block that pairs the columns of a tile
        # (``test_tile_index_at_two_dims_keeps_its_block``): beside the row of
        # ``y`` whole it would be 1, and split the tile.
        seed = self._meta_seed(
            _paired_copy,
            (4, 128),
            (2, 2, 9000),
            (2,),
            static_shapes=False,
            int64_args=(2,),
        )
        self.assertEqual(
            (seed["block_sizes"], seed["reduction_loops"], seed["num_warps"]),
            ([2], [None, 4096], 8),
        )

        # And the block of a copy from which the kernel derives a pair's
        # block: at 2 for the rows of ``z`` it would leave the pair 1.
        seed = self._meta_seed(
            _paired_copy_of_derived_block,
            (4, 128),
            (2, 2, 9000),
            (4, 65536),
            (2,),
            static_shapes=False,
            int64_args=(3,),
        )
        self.assertEqual(
            (seed["block_sizes"], seed["reduction_loops"], seed["num_warps"]),
            ([4], [None, 4096, 4096], 8),
        )

        # And a block that a reduction reads in another loop, here as the
        # inner tile of the loop that sums ``x``.
        def inner_tile(
            x: torch.Tensor, z: torch.Tensor, y: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            sums = torch.empty([x.size(0)], device=x.device, dtype=x.dtype)
            dst = torch.empty_like(y)
            rows = hl.register_block_size(1, 2)
            for tile_m in hl.tile(x.size(0)):
                acc = hl.zeros([tile_m], dtype=x.dtype)
                for tile_n in hl.tile(x.size(1), block_size=rows):
                    acc = acc + x[tile_m, tile_n].sum(-1)
                sums[tile_m] = acc + z[tile_m, :].sum(-1)
            for tile_k in hl.tile(y.size(0), block_size=rows):
                dst[tile_k, :] = y[tile_k, :] * 2
            return sums, dst

        self.assertEqual(
            seed_of(inner_tile, (64, 4096), (64, 128), (4096, 9000), static=False),
            ([2, 4], [None, 4096], 4),
        )

        # And the block of a reducing loop that the kernel derives from the
        # block of the copy. A block that would grow with the cap stays too,
        # here that of a second copy.
        def half_block(
            x: torch.Tensor, y: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            sums = torch.empty([x.size(0)], device=x.device, dtype=x.dtype)
            dst = torch.empty_like(y)
            rows = hl.register_block_size(2, 8)
            for tile_m in hl.tile(x.size(0), block_size=rows // 2):
                sums[tile_m] = x[tile_m, :].sum(-1)
            for tile_k in hl.tile(y.size(0), block_size=rows):
                dst[tile_k, :] = y[tile_k, :] * 2
            return sums, dst

        def inverse_block(
            x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            sums = torch.empty([x.size(0)], device=x.device, dtype=x.dtype)
            dst = torch.empty_like(y)
            other = torch.empty_like(z)
            rows = hl.register_block_size(2, 4)
            for tile_m in hl.tile(x.size(0), block_size=4):
                sums[tile_m] = x[tile_m, :].sum(-1)
            for tile_k in hl.tile(y.size(0), block_size=rows):
                dst[tile_k, :] = y[tile_k, :] * 2
            for tile_t in hl.tile(z.size(0), block_size=8 // rows):
                other[tile_t, :] = z[tile_t, :] * 2
            return sums, dst, other

        self.assertEqual(
            seed_of(half_block, (8192, 64), (8192, 9000), static=False),
            ([4], [None, 4096], 8),
        )
        self.assertEqual(
            seed_of(inverse_block, (4, 128), (4, 65536), (4, 512), static=False),
            ([4], [None, 4096, None], 8),
        )
        # And a block that the loop of the copy shares with a loop that holds
        # a reduction.
        self.assertEqual(
            seed_of(shared_block, (4096, 64), (4096, 9000), static=True),
            ([1], [None, None], 8),
        )
        self.assertEqual(
            seed_of(shared_block, (4096, 64), (4096, 9000), static=False),
            ([2], [None, 4096], 4),
        )

    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler reduction facts are not collected in ref eager mode")
    def test_dynamic_binding_serves_wider_and_narrower_calls(self) -> None:
        # The first call's seed serves the later ones: on the targets of the
        # reduction seed, one row of ``y`` a program in chunks of 4096. Static
        # shapes keep a row of 9000 whole, and whole a row of 2**21 would be
        # past Triton's element limit.
        kernel = helion.kernel(
            _sum_and_copy, autotune_effort="none", static_shapes=False
        )
        x = torch.randn([64, 32], device=DEVICE)
        for rows, width in ((64, 9000), (2, 2**21), (64, 100), (300, 3000)):
            y = torch.randn([rows, width], device=DEVICE)
            sums, dst = kernel(x, y)
            torch.testing.assert_close(sums, x.sum(-1), rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(dst, y * 2)
        self.assertEqual(len(kernel._bound_kernels), 1)

    @pytest.mark.cpu_only
    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler reduction facts are not collected in ref eager mode")
    def test_copied_axis_beside_tiles_past_the_budget_is_sized_by_its_own(
        self,
    ) -> None:
        # The 65536-wide row of ``x`` is 256 KiB, is not rolled, and is live
        # with the row of ``y``: the step is past the budget whatever the chunk
        # of ``y``, and every wider chunk raises its peak. Grown against the
        # step, the chunk stayed at its floor of 8: 512 trips for the copy, and
        # 18 times the time on a B200. The tiles of ``y`` alone fit the budget.
        def scale_rows(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(y)
            for tile in hl.tile(x.size(0)):
                out[tile, :] = y[tile, :] * x[tile, :].sum(-1)[:, None]
            return out

        def normalize_beside_copy(
            x: torch.Tensor, y: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out = torch.empty_like(x)
            dst = torch.empty_like(y)
            for tile in hl.tile(x.size(0)):
                wide = y[tile, :]
                row = x[tile, :]
                out[tile, :] = row / row.sum(-1)[:, None]
                dst[tile, :] = wide * 2
            return out, dst

        def row_sums_beside_a_row(x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            a, b, _ = x.shape
            out = torch.empty([a, b], device=x.device, dtype=x.dtype)
            for tile in hl.tile(a):
                rows = x[tile, :, :]
                wide = z[tile, :].sum(-1)
                out[tile, :] = rows.sum(-1) + wide[:, None]
            return out

        seed = self._meta_seed(scale_rows, (1024, 65536), (1024, 4096))
        self.assertEqual((seed["reduction_loops"], seed["num_warps"]), ([None], 32))
        # Such an axis does not pass its default chunk, here 4096 of 8192.
        seed = self._meta_seed(normalize_beside_copy, (64, 32768), (64, 8192))
        self.assertEqual((seed["reduction_loops"], seed["num_warps"]), ([4096], 32))
        # Its own tiles still bound it: whole, the 512 kept rows of 4096 would
        # be 2**21 elements, which Triton refuses.
        seed = self._meta_seed(row_sums_beside_a_row, (8, 512, 4096), (8, 65536))
        self.assertEqual(seed["reduction_loops"], [8])
        # A row of ``x`` within the budget leaves the copy its share of it.
        seed = self._meta_seed(scale_rows, (1024, 32768), (1024, 65536))
        self.assertEqual(seed["reduction_loops"], [16384])

    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler reduction facts are not collected in ref eager mode")
    def test_rolled_reduction_beside_a_fixed_tile_keeps_its_chunk(self) -> None:
        # A 262144-wide sum tiled by a fixed 128 is the primary; the 131072-wide
        # full-row sum beside it is rolled, and keeps the chunk the allocator
        # chose instead of becoming a persistent 512 KiB row.
        def two_sums(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m = x.size(0)
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                acc = hl.zeros([tile_m], dtype=torch.float32)
                for tile_n in hl.tile(x.size(1), block_size=128):
                    acc = acc + x[tile_m, tile_n].sum(-1)
                out[tile_m] = acc + y[tile_m, :].sum(-1)
            return out

        seed = self._meta_seed(two_sums, (64, 262144), (64, 131072))
        (chunk,) = cast("list[int | None]", seed["reduction_loops"])
        self.assertIsNotNone(chunk)
        assert chunk is not None
        self.assertLess(chunk, 131072)

    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler reduction facts are not collected in ref eager mode")
    def test_fixed_reduction_tile_is_distinct_from_full_slice(self) -> None:
        @helion.kernel(backend="triton")
        def fixed_tile_reduction(x: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty([m], dtype=torch.float32, device=x.device)
            for tile_m in hl.tile(m):
                acc = hl.zeros([tile_m], dtype=torch.float32)
                for tile_n in hl.tile(n, block_size=128):
                    acc = acc + x[tile_m, tile_n].to(torch.float32).sum(dim=-1)
                out[tile_m] = acc
            return out

        def descriptor(
            n: int,
        ) -> tuple[ReductionDescriptor, dict[str, Any], tuple[str, ...]]:
            fixed_tile_reduction.reset()
            with patch(
                "helion._hardware.get_hardware_info", return_value=HOPPER_HARDWARE
            ):
                bound = fixed_tile_reduction.bind(
                    (torch.randn([64, n], device=DEVICE),)
                )
                kf = bound.config_spec.reduction_kernel_fact
                self.assertIsNotNone(kf)
                self.assertEqual(len(kf.reductions), 1)
                fact = kf.reductions[0]
                self.assertNotIn(
                    fact.block_id,
                    bound.config_spec.block_sizes.valid_block_ids(),
                )
                seeds = compiler_seed_configs(bound.env, bound.host_function.device_ir)
            self.assertEqual(len(seeds), 1)
            return (
                fact,
                seeds[0].config,
                tuple(bound.config_spec.autotuner_heuristics),
            )

        partial, partial_seed, partial_heuristics = descriptor(1024)
        self.assertEqual(partial.category, ReductionCategory.FIXED_TILE)
        self.assertEqual(partial.size_hint, 1024)
        self.assertEqual(partial.fixed_tile_size_hint, 128)
        self.assertIn(
            TritonReductionHeuristic.name,
            partial_heuristics,
        )
        self.assertNotIn("reduction_loops", partial_seed)

        full, full_seed, full_heuristics = descriptor(128)
        self.assertEqual(full.category, ReductionCategory.FULL_SLICE)
        self.assertEqual(full.size_hint, 128)
        self.assertIsNone(full.fixed_tile_size_hint)
        self.assertIn(
            TritonReductionHeuristic.name,
            full_heuristics,
        )
        self.assertNotIn("reduction_loops", full_seed)

    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler reduction facts are not collected in ref eager mode")
    def test_t1_reduction_then_normalize_loop_widens_tile(self) -> None:
        # A standard rollable reduction (hl.sum over the full inner dim) IMMEDIATELY
        # followed by a SEPARATE non-reduction hl.tile(n) loop that normalizes the row.
        # No example kernel has this shape, so it pins the standard
        # non-reduction-loop path:
        # - the fact captures the normalize loop as non_reduction_loop_block_ids and
        #   keeps m_block_ids grid-only (the normalize tile is NOT a row axis), and
        # - the seed emits a full-length block_sizes with that tile widened (without it
        #   the standard seed would emit a wrong-length [grid_floor] and crash) — for
        #   BOTH the persistent and the looped (wide-N) reduction cases.
        # NOTE: this standard+normalize seed is NOT performance-validated (no oracle);
        # it is only a seed (worse tile => more autotuning, never wrong results), so the
        # test asserts only that the emitted config is well-formed in both regimes.
        @helion.kernel(backend="triton")
        def t1_then_normalize(x: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty_like(x)
            for tile_m in hl.tile(m):
                s = torch.sum(x[tile_m, :], dim=-1)
                for tile_n in hl.tile(n):
                    out[tile_m, tile_n] = x[tile_m, tile_n] / s[:, None]
            return out

        def check(m: int, n: int, expect_looped: bool) -> None:
            # Force the sm90 deep path so the standard+normalize seed is exercised on
            # any runner (off-sm90 the narrow fallback fires instead, which does not
            # widen the normalize tile).
            with patch(
                "helion._hardware.get_hardware_info", return_value=HOPPER_HARDWARE
            ):
                bound = t1_then_normalize.bind(
                    (torch.randn([m, n], device=DEVICE, dtype=torch.float32),)
                )
                # One reduction descriptor: reduction axis + grid-only row axis + the
                # normalize loop captured as a non-reduction loop tile (NOT a row axis).
                kf = bound.config_spec.reduction_kernel_fact
                self.assertIsNotNone(kf)
                self.assertEqual(len(kf.reductions), 1)
                fact = kf.reductions[0]
                self.assertEqual(fact.size_hint, n)
                self.assertEqual(kf.grid_axis_block_ids, (0,))
                self.assertEqual(len(kf.non_reduction_loop_block_ids), 1)
                self.assertNotIn(fact.block_id, kf.non_reduction_loop_block_ids)
                self.assertTrue(kf.live_tile_steps)
                self.assertIn(
                    TritonReductionHeuristic.name,
                    bound.config_spec.autotuner_heuristics,
                )
                # Exactly one seed; block_sizes has an entry per tiled dim (grid +
                # normalize loop), the grid axis at its floor and the normalize tile
                # widened (> 1), and it normalizes without error (the crux: a valid,
                # full-length config).
                seeds = compiler_seed_configs(bound.env, bound.host_function.device_ir)
            self.assertEqual(len(seeds), 1)
            seed = seeds[0].config
            self.assertEqual(
                len(seed["block_sizes"]), len(bound.config_spec.block_sizes)
            )
            norm_idx = bound.config_spec.block_sizes.block_id_to_index(
                kf.non_reduction_loop_block_ids[0]
            )
            self.assertGreater(seed["block_sizes"][norm_idx], 1)
            # A narrow row remains persistent. A wide row emits a finite chunk
            # selected from the same live-state model as the normalize tile.
            if expect_looped:
                chunk = seed["reduction_loops"][0]
                self.assertIsInstance(chunk, int)
                self.assertGreater(chunk, 1)
                self.assertLess(chunk, n)
                self.assertLess(seed["block_sizes"][norm_idx], n)
            else:
                self.assertEqual(seed["reduction_loops"], [None])
            # The emitted seed must round-trip through normalize() without raising.
            bound.config_spec.normalize(dict(seed))

        # 1024x4096: 16 KB/row < 240 KB byte cap -> persistent.
        check(1024, 4096, expect_looped=False)
        # 1024x131072: 512 KB/row > 240 KB byte cap -> looped (the case the old guard
        # wrongly declined into a wrong-length crash; now emits a widened looped seed).
        check(1024, 131072, expect_looped=True)

    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler reduction facts are not collected in ref eager mode")
    def test_padded_apply_loop_skips_padding_neutral_half(self) -> None:
        from pretuned_kernels.dynamic_per_token_scaled_fp8_quant.dynamic_per_token_scaled_fp8_quant import (
            dynamic_per_token_scaled_fp8_quant,
        )

        tokens, hidden = 64, 5120
        x = torch.randn(tokens, hidden, device=DEVICE, dtype=torch.bfloat16)
        result = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        scale = torch.empty(tokens, 1, device=DEVICE, dtype=torch.float32)
        kernel = helion.kernel(
            dynamic_per_token_scaled_fp8_quant.fn,
            backend="triton",
        )
        with patch("helion._hardware.get_hardware_info", return_value=HOPPER_HARDWARE):
            bound = kernel.bind((result, x, scale))
            kf = bound.config_spec.reduction_kernel_fact
            self.assertIsNotNone(kf)
            self.assertEqual(len(kf.non_reduction_loop_block_ids), 1)
            apply_idx = bound.config_spec.block_sizes.block_id_to_index(
                kf.non_reduction_loop_block_ids[0]
            )
            seeds = compiler_seed_configs(bound.env, bound.host_function.device_ir)

        self.assertEqual(len(seeds), 1)
        # 4096 still schedules 8192 elements, while 2048 schedules only 6144.
        self.assertEqual(seeds[0].config["block_sizes"][apply_idx], 2048)

    @onlyBackends(["triton"])
    @skipIfRefEager("Compiler reduction facts are not collected in ref eager mode")
    def test_independent_loop_gets_non_reduction_loop_policy(self) -> None:
        @helion.kernel(backend="triton")
        def reduction_with_independent_loop(
            x: torch.Tensor, values: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m, _ = x.size()
            _, k = values.size()
            sums = torch.empty([m], dtype=x.dtype, device=x.device)
            out = torch.empty_like(values)
            for tile_m in hl.tile(m):
                sums[tile_m] = torch.sum(x[tile_m, :], dim=-1)
                for tile_k in hl.tile(k):
                    out[tile_m, tile_k] = values[tile_m, tile_k] * 2
            return sums, out

        m, n, k = 64, 2048, 8192
        args = (
            torch.randn([m, n], device=DEVICE, dtype=torch.float32),
            torch.randn([m, k], device=DEVICE, dtype=torch.float32),
        )
        cases = (
            (
                HOPPER_HARDWARE,
                TritonReductionHeuristic,
                1024,
            ),
            (
                BLACKWELL_HARDWARE,
                TritonReductionHeuristic,
                1024,
            ),
        )
        for hardware, heuristic, expected_apply_block in cases:
            reduction_with_independent_loop.reset()
            with patch("helion._hardware.get_hardware_info", return_value=hardware):
                bound = reduction_with_independent_loop.bind(args)
                kf = bound.config_spec.reduction_kernel_fact
                self.assertIsNotNone(kf)
                self.assertEqual(len(kf.reductions), 1)
                reduction = kf.reductions[0]
                self.assertEqual(reduction.size_hint, n)
                self.assertEqual(len(kf.non_reduction_loop_block_ids), 1)
                apply_bid = kf.non_reduction_loop_block_ids[0]
                apply_idx = bound.config_spec.block_sizes.block_id_to_index(apply_bid)
                self.assertEqual(bound.config_spec.block_sizes[apply_idx].size_hint, k)
                self.assertNotEqual(
                    bound.config_spec.block_sizes[apply_idx].size_hint,
                    reduction.size_hint,
                )
                self.assertIn(
                    heuristic.name,
                    bound.config_spec.autotuner_heuristics,
                )
                seeds = compiler_seed_configs(bound.env, bound.host_function.device_ir)
            self.assertEqual(len(seeds), 1)
            seed = seeds[0].config
            self.assertEqual(seed["block_sizes"][apply_idx], expected_apply_block)
            # H100 and B200 share the candidate and warp policy.
            self.assertEqual(seed["num_warps"], 8)


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "width,strided",
    [
        (1, False),
        (3, False),
        (4, False),
        (8, False),
        (64, False),
        (128, False),
        (256, False),
        (512, False),
        (4, True),
    ],
)
def test_cute_narrow_pointwise_seeds_with_safe_loads(
    dtype: torch.dtype, width: int, strided: bool
) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for rows, columns in hl.tile(x.shape):
            out[rows, columns] = x[rows, columns] + y[rows, columns]
        return out

    def thread_count(config: helion.Config) -> int:
        return math.prod(max(1, n) for n in config.num_threads)

    x = torch.empty(16384, width * (2 if strided else 1), dtype=dtype)
    args = (x[:, ::2] if strided else x,) * 2
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(add, args)
        spec = bound.config_spec
        assert "cute_pointwise_vec" in spec.autotuner_heuristics
        if width <= 8:
            assert "cute_resident_row" not in spec.autotuner_heuristics
        failures: list[str] = []
        candidates = [
            config
            for _, config in ConfigGeneration(spec).seed_flat_config_pairs(
                failures.append
            )
            if any(config.config.get("flatten_loops", [])) == (width > 1)
            and math.prod(config.block_sizes) >= 512
            and thread_count(config) >= 128
        ]
        assert not failures
        assert candidates
        assert thread_count(candidates[0]) == 256
        assert any(thread_count(config) == 512 for config in candidates)
        vector = 16 // x.element_size()
        for threads in (128, 256):
            for packet_width in (4, 8):
                if packet_width > vector:
                    continue
                assert any(
                    math.prod(config.block_sizes) == threads * packet_width
                    and thread_count(config) == threads
                    and max(config["cute_vector_widths"]) == packet_width
                    for config in candidates
                )
        assert all(max(config["cute_vector_widths"]) <= vector for config in candidates)
        assert any(config.get("cute_packet_prefetch") == 2 for config in candidates)
        for config in candidates:
            code = bound.to_code(config)
            assert ("ir.VectorType.get([" in code) == (not strided)
        if not strided:
            assert f"ir.VectorType.get([{vector}]," in bound.to_code(candidates[0])
        assert bound.host_function is not None
        seeds = CutePointwiseVecHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
        lists = [
            id(value)
            for seed in seeds
            for value in seed.config.values()
            if isinstance(value, list)
        ]
        assert len(lists) == len(set(lists))


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("width", [4095, 4096])
def test_cute_pointwise_transposed_axis_does_not_flatten(width: int) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def add(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for rows, columns in hl.tile(x.shape):
            out[rows, columns] = x[rows, columns] + 1
        return out

    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(add, (torch.empty(8, width, dtype=torch.bfloat16).T,))
        assert bound.host_function is not None
        seeds = CutePointwiseVecHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
        if width % 2:
            assert seeds == []
        else:
            assert seeds
            assert all(not any(seed.get("flatten_loops", [])) for seed in seeds)
            assert seeds[0]["cute_vector_widths"] == [8, 1]
            assert "ir.VectorType.get([8]," in bound.to_code(seeds[0])
        failures: list[str] = []
        assert ConfigGeneration(bound.config_spec).seed_flat_config_pairs(
            failures.append
        )
        assert not failures
        bound.to_code(bound.config_spec.default_config())


def _cute_matmul_for_heuristics(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(a[tile_m, tile_k], b[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc.to(a.dtype)
    return out


def _bind_cute_matmul_without_cutlass() -> None:
    """Child-process body: every cute heuristic registers facts without cutlass."""
    assert sys.modules.get("cutlass", 0) is None
    with (
        _grouped_worklist_bind_patches(),
        mock_cuda_unavailable(),
        # This checks planning imports only; no CuTe source generation runs.
        patch("helion._compiler.cute.backend.CuteBackend.validate_environment"),
    ):
        kernel = helion.kernel(
            _cute_matmul_for_heuristics, backend="cute", static_shapes=True
        )
        bound = kernel._bind_isolated(
            (
                torch.empty(256, 128, dtype=torch.bfloat16),
                torch.empty(128, 256, dtype=torch.bfloat16),
            )
        )
    assert bound.host_function is not None


@skipUnlessBackends(["cute"])
def test_cute_heuristics_register_facts_without_cutlass() -> None:
    # Most CI runners lack the CuTe DSL, yet CPU binds still run every cute
    # heuristic's register_facts. Their planning imports must stay importable
    # without cutlass; only device helper modules may import it at module top.
    root = Path(__file__).resolve().parents[1]
    # The child needs the parent's import path too: a packaged test binary has
    # no site-packages for it to fall back on.
    environment = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PYTHONPATH=os.pathsep.join([str(root), *sys.path]),
    )
    environment.pop("HELION_BACKEND", None)
    environment.pop("HELION_AUTOTUNE_EFFORT", None)
    # Ref eager binding builds no device IR; the child always binds normally.
    environment.pop("HELION_INTERPRET", None)
    # CuTe refuses debug_dtype_asserts, which the dtype-asserts CI job exports.
    environment.pop("HELION_DEBUG_DTYPE_ASSERTS", None)
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys; sys.modules['cutlass'] = None; "
                "from test.test_autotuner_heuristics import "
                "_bind_cute_matmul_without_cutlass; "
                "_bind_cute_matmul_without_cutlass()"
            ),
        ],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


_CUTE_ROW_HEURISTICS = (
    CuteTileVecHeuristic,
    CuteTileVecWarpReduceHeuristic,
    CuteTileVecWarpPerRowHeuristic,
    CuteResidentRowHeuristic,
    CuteResidentRowWideClusterHeuristic,
    CuteResidentMultiRowHeuristic,
)


@skipUnlessBackends(["cute"])
@skipIfNotCUDA()
@pytest.mark.parametrize("reversed_registration", [False, True])
def test_cute_row_hints_follow_loop_axes_not_registration_order(
    reversed_registration: bool,
) -> None:
    pytest.importorskip("cutlass.cute")

    def rowsum(x: torch.Tensor, reverse: hl.constexpr) -> torch.Tensor:
        if reverse:
            columns = hl.register_block_size(x.size(1))
            rows = hl.register_block_size(x.size(0))
        else:
            rows = hl.register_block_size(x.size(0))
            columns = hl.register_block_size(x.size(1))
        out = torch.empty(x.size(0), device=x.device, dtype=x.dtype)
        for r in hl.tile(x.size(0), block_size=rows):
            acc = hl.zeros([r], dtype=torch.float32)
            for c in hl.tile(x.size(1), block_size=columns):
                acc += x[r, c].sum(dim=1)
            out[r] = acc
        return out

    args = (torch.randn(16, 2048, device=DEVICE), reversed_registration)
    bound = helion.kernel(rowsum, backend="cute", static_shapes=True).bind(args)
    outer, inner = (1, 0) if reversed_registration else (0, 1)
    spec = bound.config_spec
    for heuristic in _CUTE_ROW_HEURISTICS:
        with bound.env, bound.host_function:
            assert heuristic.is_eligible(bound.env, bound.host_function.device_ir)
            seed = heuristic.get_seed_config(bound.env, bound.host_function.device_ir)
        assert seed is not None, heuristic.name
        assert spec.block_sizes.config_get(seed.block_sizes, inner) > 1
        assert spec.block_sizes.config_get(seed.block_sizes, outer) <= 4
        assert (
            spec.cute_vector_widths.config_get(seed.config["cute_vector_widths"], inner)
            > 1
        )
        assert (
            spec.cute_vector_widths.config_get(seed.config["cute_vector_widths"], outer)
            == 1
        )
        if heuristic is CuteTileVecHeuristic:
            fn = bound.compile_config(seed, allow_print=False)
            torch.testing.assert_close(
                fn(*args), args[0].sum(dim=1), atol=1e-3, rtol=1e-3
            )


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("reversed_registration", [False, True])
def test_cute_row_hints_preserve_fixed_leading_axis(
    reversed_registration: bool,
) -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def copy(x: torch.Tensor, reverse: hl.constexpr) -> torch.Tensor:
        if reverse:
            columns = hl.register_block_size(x.size(2))
            rows = hl.register_block_size(x.size(1))
        else:
            rows = hl.register_block_size(x.size(1))
            columns = hl.register_block_size(x.size(2))
        out = torch.empty_like(x)
        for batch, row, col in hl.tile(x.shape, block_size=[1, rows, columns]):
            out[batch, row, col] = x[batch, row, col]
        return out

    with mock_cuda_unavailable(), patch_cute_mma_support():
        bound = cpu_bind(copy, (torch.empty(2, 16, 2048), reversed_registration))
    row, col = (1, 0) if reversed_registration else (0, 1)
    spec = bound.config_spec
    assert len(spec.block_sizes) == 2
    assert len(bound.host_function.device_ir.grid_block_ids[0]) == 3
    for heuristic in _CUTE_ROW_HEURISTICS:
        with bound.env, bound.host_function:
            assert heuristic.is_eligible(bound.env, bound.host_function.device_ir)
            seed = heuristic.get_seed_config(bound.env, bound.host_function.device_ir)
        assert seed is not None, heuristic.name
        assert spec.block_sizes.config_get(seed.block_sizes, row) <= 4
        assert spec.block_sizes.config_get(seed.block_sizes, col) > 1
        assert (
            spec.cute_vector_widths.config_get(seed.config["cute_vector_widths"], col)
            > 1
        )
        assert (
            spec.cute_vector_widths.config_get(seed.config["cute_vector_widths"], row)
            == 1
        )
