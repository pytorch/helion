"""Proof facts of the tcgen05 GEMM: what the analyses registered at bind time.

Module functions over the ``CuteTcgen05Config`` state object: the
``register_*`` entry points record the analyses' results (matmul block ids,
pipeline SMEM facts, full-tile / N-edge schedule facts, the grouped row-union
register-MMA admission) and the readers derive block indices, tiles and
launch facts from them.  Nothing here reads a config dict's tunable keys
except through ``_matmul_config_view``.
"""

from __future__ import annotations

import contextlib
import math
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import torch

from ....autotuner.config_fragment import BlockSizeFragment
from ....exc import InvalidConfig
from ....runtime.config import Config
from .. import target_facts
from ..cute_warp_mma_gemm import WARP_MMA_GROUPED_MAX_GROUPS
from ..cute_warp_mma_gemm import WARP_MMA_MIN_BM
from ..cute_warp_mma_gemm import WARP_MMA_MIN_BN
from ..cute_warp_mma_gemm import warp_mma_admission_reason
from ..dense_aligned_n import ALIGNED_N_CHOICES
from ..dense_aligned_n import DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K
from ..dense_aligned_n import N_PAIRED_ALIGNED_N_CHOICES
from ..dense_aligned_n import ONE_CTA_ALIGNED_N_BLOCK_KS
from ..dense_aligned_n import ONE_CTA_ALIGNED_N_BLOCK_MS
from ..dense_aligned_n import ONE_CTA_ALIGNED_N_CHOICES
from ..dense_aligned_n import SWAP_AB_KEY
from ..dense_aligned_n import TILE_N_KEY
from ..dense_aligned_n import DenseAlignedNPlan
from ..dense_aligned_n import batched_aligned_n_default_tile
from ..dense_aligned_n import batched_pair_tile_wave_cost
from ..dense_aligned_n import carrier_n
from ..dense_aligned_n import dense_aligned_n_block_m
from ..dense_aligned_n import dense_aligned_n_block_ms
from ..dense_aligned_n import dense_aligned_n_defaults
from ..dense_aligned_n import dense_aligned_n_fp8_general_pair256
from ..dense_aligned_n import dense_aligned_n_mn_b_width
from ..dense_aligned_n import dense_aligned_n_plan
from ..dense_aligned_n import dense_aligned_n_sixteen_bit
from ..dense_aligned_n import merged_one_cta_aligned_n_widths
from ..dense_aligned_n import one_cta_aligned_n_config
from ..dense_aligned_n import one_cta_aligned_n_defaults
from ..dense_aligned_n import one_cta_aligned_n_widths
from ..dense_aligned_n import pair_tile_wave_cost
from ..dense_aligned_n import transposed_pair_tile_orientation
from ..epilogue_fanout import FANOUT_CONFIG_KEY
from ..grouped_row_union import CONFIG_KEY as GROUPED_ROW_UNION_KEY
from ..grouped_row_union import PAIRED_CLC_SCHEDULE
from ..grouped_row_union import TRANSPOSED_SCHEDULE
from ..grouped_row_union import physical_schedule
from ..grouped_row_union import schedule_supported as row_union_schedule_supported
from ..pipeline_smem import TCGEN05_CTA_GROUP_CONFIG_KEY
from ..pipeline_smem import Tcgen05PipelineSmemFacts
from ..strategies import TCGEN05_BATCH_RASTER_CONFIG_KEY
from ..strategies import TCGEN05_BATCH_RASTER_SLOWEST
from ..strategies import TCGEN05_LAYOUT_OVERRIDES_KEYS
from ..strategies import TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY
from ..strategies import TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY
from ..strategies import TCGEN05_STRATEGY_CONFIG_KEY
from ..strategies import TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY
from ..strategies import TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY
from ..strategies import TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY
from ..strategies import TCGEN05_WARP_SPEC_STORE_WARPS_KEY
from ..strategies import Tcgen05LayoutStrategy
from ..strategies import Tcgen05PersistenceModel
from ..strategies import layout_overrides_from_config
from ..strategies import tcgen05_explicit_epilogue_tile_supported
from ..tcgen05.knobs import epi_subtile_n_knob
from ..tcgen05_constants import TCGEN05_ACC_WAIT_PLACEMENT_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_ACC_WAIT_PLACEMENT_SUBTILE_LOOP
from ..tcgen05_constants import TCGEN05_ALIGNED_N_CLIPPED_MIN_GAIN
from ..tcgen05_constants import TCGEN05_ALIGNED_N_CLIPPED_SEARCH_MIN_GAIN
from ..tcgen05_constants import TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_AUX_LOAD_MODE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_AUX_LOAD_MODE_EPI_TMA
from ..tcgen05_constants import TCGEN05_AUX_LOAD_MODE_SIMT
from ..tcgen05_constants import TCGEN05_AUX_LOAD_MODES_STAGED
from ..tcgen05_constants import TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT
from ..tcgen05_constants import TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_C_ACQUIRE_PLACEMENT_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_MODE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_GROUPED_MODE_WORKLIST_NM
from ..tcgen05_constants import TCGEN05_GROUPED_OUTPUT_RING
from ..tcgen05_constants import TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_K_PARTS_FIXED_COORDS
from ..tcgen05_constants import TCGEN05_LONG_N_SWEEP_MAX_L2_GROUPING
from ..tcgen05_constants import TCGEN05_LONG_N_SWEEP_MIN_TILES
from ..tcgen05_constants import TCGEN05_MERGE_ROOTS_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_ONE_CTA_MAX_BLOCK_M
from ..tcgen05_constants import TCGEN05_PAIR_TILE_FIXED_KBLOCKS
from ..tcgen05_constants import TCGEN05_PLAIN_NARROW_SUBTILE_BLOCK_NS
from ..tcgen05_constants import TCGEN05_PLAIN_NARROW_SUBTILE_N
from ..tcgen05_constants import TCGEN05_REGION_CLC_LAUNCH_PROJECTION
from ..tcgen05_constants import TCGEN05_REGION_PERSISTENT_LAUNCH_PROJECTION
from ..tcgen05_constants import TCGEN05_REGION_PID_TYPE_CHOICES
from ..tcgen05_constants import TCGEN05_REGION_PID_TYPE_CLC
from ..tcgen05_constants import TCGEN05_REGION_PID_TYPE_INHERIT
from ..tcgen05_constants import TCGEN05_REGION_PID_TYPE_PERSISTENT_BLOCKED
from ..tcgen05_constants import TCGEN05_REGION_PID_TYPES_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_REGION_SPLIT_K_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_SPLIT_K_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_TILE_FACTOR_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_M
from ..tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_N
from ..tcgen05_constants import TCGEN05_TWO_CTA_FP8_SMALL_GRID_BLOCK_M
from ..tcgen05_constants import TCGEN05_TWO_CTA_NARROW_BLOCK_N
from ..tcgen05_constants import TCGEN05_TWO_CTA_SEED_L2_GROUPING
from ..tcgen05_schedule_facts import Tcgen05FullTileScheduleFacts
from ..tcgen05_schedule_facts import n_edge_cluster_geometry_supported
from ..tcgen05_schedule_facts import native_tma_schedule_supported
from . import seeds
from . import smem
from . import surface

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ....runtime.config import PidTypeLiteral
    from ...compile_environment import CompileEnvironment
    from ...device_ir import GraphInfo
    from ..dense_gemm import DenseGemmFacts
    from ..grouped_prefix_adaptive_n import GroupedPrefixAdaptiveNProfile
    from ..tcgen05_schedule_facts import NativeGemm


from .knobs import _TWO_CTA_PERSISTENT_PID_VETO
from .knobs import Tcgen05GroupedWorklistSmemFacts
from .knobs import _tcgen05_mma_impl_allowed
from .knobs import _tile_in_fragments

if TYPE_CHECKING:
    from . import CuteTcgen05Config


def _preferred_persistent_pid_type(state: CuteTcgen05Config) -> PidTypeLiteral | None:
    return next(
        (
            pid
            for pid in ("persistent_interleaved", "persistent_blocked")
            if pid in state.allowed_pid_types
        ),
        None,
    )


def _two_cta_restorable_persistent_pids(
    state: CuteTcgen05Config,
) -> tuple[PidTypeLiteral, ...]:
    """Persistent pids whose only veto is the CuTe two-CTA contract."""
    reasons = state.config_spec.disallowed_pid_type_reasons
    causes = state.config_spec.disallowed_pid_type_causes
    return cast(
        "tuple[PidTypeLiteral, ...]",
        tuple(
            pid
            for pid in ("persistent_blocked", "persistent_interleaved")
            if pid not in state.allowed_pid_types
            and reasons.get(pid) == _TWO_CTA_PERSISTENT_PID_VETO
            and causes.get(pid) == {_TWO_CTA_PERSISTENT_PID_VETO}
        ),
    )


def _apply_restored_pid_types(
    state: CuteTcgen05Config, restored: tuple[PidTypeLiteral, ...]
) -> None:
    state.allowed_pid_types = (*state.allowed_pid_types, *restored)
    for pid in restored:
        state.config_spec.disallowed_pid_type_reasons.pop(pid)
        state.config_spec.disallowed_pid_type_causes.pop(pid)


def _config_block_index(state: CuteTcgen05Config, block_id: int | None) -> int | None:
    if (
        block_id is None
        or block_id not in state.config_spec.block_sizes.valid_block_ids()
    ):
        return None
    return state.config_spec.block_sizes.block_id_to_index(block_id)


def register_mma_analysis(
    state: CuteTcgen05Config,
    *,
    m_block_id: int,
    n_block_id: int,
    k_block_id: int,
    compile_time_static_extents: tuple[int | None, int | None, int | None],
    input_dtype: torch.dtype,
    has_leading_passthrough: bool,
    explicit_epi_tile_compatible: bool,
    leading_work_multiplier: int = 1,
    leading_extent_static: bool = True,
    fixed_block_sizes: tuple[int | None, int | None, int | None] = (None, None, None),
    fixed_n_width: int | None = None,
) -> None:
    """Record semantic axes from the structurally accepted MMA candidate."""
    assert state.matmul_block_ids is None, "tcgen05 MMA analysis registered twice"
    state.matmul_block_ids = (m_block_id, n_block_id, k_block_id)
    state.matmul_compile_time_static_extents = compile_time_static_extents
    if fixed_n_width is not None:
        m_f, _, k_f = fixed_block_sizes
        fixed_block_sizes = (m_f, fixed_n_width, k_f)
    state.matmul_fixed_block_sizes = fixed_block_sizes
    state.matmul_input_dtype = input_dtype
    state.matmul_has_leading_passthrough = has_leading_passthrough
    state.matmul_leading_work_multiplier = max(1, leading_work_multiplier)
    state.matmul_leading_extent_static = leading_extent_static
    state.matmul_explicit_epi_tile_compatible = explicit_epi_tile_compatible


def _matmul_axis_specs(
    state: CuteTcgen05Config,
) -> (
    tuple[
        tuple[int | None, int | None],
        tuple[int | None, int | None],
        tuple[int | None, int | None],
    ]
    | None
):
    """Per-axis ``(config_block_index, fixed_size)`` for ``(m, n, k)``."""
    if state.matmul_block_ids is None:
        return None
    specs: list[tuple[int | None, int | None]] = []
    for block_id, fixed in zip(
        state.matmul_block_ids, state.matmul_fixed_block_sizes, strict=True
    ):
        index = _config_block_index(state, block_id)
        if index is None and fixed is None:
            return None
        specs.append((index, fixed))
    return specs[0], specs[1], specs[2]


def _matmul_block_indices(state: CuteTcgen05Config) -> tuple[int, int, int] | None:
    if state.matmul_block_ids is None:
        return None
    indices = tuple(
        _config_block_index(state, block_id) for block_id in state.matmul_block_ids
    )
    if any(index is None for index in indices):
        return None
    return cast("tuple[int, int, int]", indices)


def row_union_profile_supported(state: CuteTcgen05Config, name: str) -> bool:
    if name == TRANSPOSED_SCHEDULE:
        return state.grouped_row_union_cluster4_supported
    if name == PAIRED_CLC_SCHEDULE:
        return state.grouped_row_union_paired_clc_supported
    return False


def project_row_union_codegen(state: CuteTcgen05Config, config: Config) -> Config:
    profile = physical_schedule(config)
    if profile is None:
        return config
    indices = _matmul_block_indices(state)
    if (
        not row_union_profile_supported(state, profile.name)
        or indices is None
        or config.get(GROUPED_ROW_UNION_KEY, False) is not True
        or not row_union_schedule_supported(
            config,
            cast(
                "tuple[int, int, int]",
                tuple(config.block_sizes[i] for i in indices),
            ),
        )
    ):
        raise InvalidConfig(
            "row-union physical codegen projection lacks its typed schedule proof"
        )
    blocks = list(config.block_sizes)
    for index, value in zip(indices, profile.source_tile, strict=True):
        blocks[index] = value
    return Config.from_dict(
        config.config | profile.codegen_values() | {"block_sizes": blocks}
    )


def register_pipeline_smem_facts(
    state: CuteTcgen05Config, facts: Tcgen05PipelineSmemFacts
) -> None:
    state.pipeline_smem_facts = facts
    if facts.input_dtype_bytes == 1:
        # Allocation knowledge alone must not resurrect FP8 schedules.
        # The native TMA/schedule registrar owns their PID restrictions.
        return
    if surface.paired_pipeline_search_enabled(state):
        # The explicit instruction family owns its own 128-row geometry.
        # It need not satisfy the older 256x256 search projection.
        for pid_type in ("persistent_blocked", "persistent_interleaved"):
            if pid_type not in state.allowed_pid_types:
                state.allowed_pid_types = (
                    *state.allowed_pid_types,
                    cast("PidTypeLiteral", pid_type),
                )


def _full_tile_schedule_tiles(
    state: CuteTcgen05Config, facts: Tcgen05FullTileScheduleFacts, *, cluster_m: int
) -> list[tuple[int, int, int]]:
    fragments = _matmul_block_fragments(state)
    if fragments is None:
        return []
    return [
        (bm, bn, bk)
        for bm in (64, 128, 256)
        for bn in (16, 32, 64, 128, 256)
        for bk in (32, 64, 128, 256)
        if native_tma_schedule_supported(
            facts, (bm, bn, bk), cluster_m=cluster_m, cluster_n=1
        )
        and _tile_in_fragments(fragments, (bm, bn, bk))
    ]


def register_full_tile_schedule_facts(
    state: CuteTcgen05Config, facts: Tcgen05FullTileScheduleFacts
) -> None:
    """Restore only CuTe-owned search restrictions with a new tile proof.

    The frontend's maximum tile can have a tail even when smaller legal
    tiles do not. Also, a quarter-wave preference does not change the
    correctness of an otherwise admitted paired-CTA instruction.
    """
    if state.full_tile_schedule_facts is not None:
        assert state.full_tile_schedule_facts == facts
        return
    if facts.block_ids != state.matmul_block_ids:
        return
    if not _full_tile_schedule_tiles(state, facts, cluster_m=1):
        return
    restored = _two_cta_restorable_persistent_pids(state)
    persistent = "persistent_interleaved" in (*state.allowed_pid_types, *restored)
    added_pairing = (
        persistent
        and state.cluster_m_search_choices is not None
        and 2 not in state.cluster_m_search_choices
        and bool(_full_tile_schedule_tiles(state, facts, cluster_m=2))
    )
    if not restored and not added_pairing:
        return
    state.full_tile_schedule_facts = facts
    state.full_tile_restored_pid_types = restored
    state.full_tile_added_pairing = added_pairing
    _apply_restored_pid_types(state, restored)


def _n_edge_cluster_schedule_tiles(
    state: CuteTcgen05Config, facts: Tcgen05FullTileScheduleFacts
) -> list[tuple[int, int, int]]:
    fragments = _matmul_block_fragments(state)
    if fragments is None:
        return []
    return [
        (256, bn, bk)
        for bn in (128, 256)
        for bk in (64, 128)
        if n_edge_cluster_geometry_supported(facts, (256, bn, bk))
        and _tile_in_fragments(fragments, (256, bn, bk))
    ]


def register_n_edge_cluster_schedule_facts(
    state: CuteTcgen05Config, facts: Tcgen05FullTileScheduleFacts
) -> None:
    """Admit one unsplit multicast family from the native graph proof."""
    if state.n_edge_cluster_schedule_facts is not None:
        assert state.n_edge_cluster_schedule_facts == facts
        return
    if facts.block_ids != state.matmul_block_ids or not (
        _n_edge_cluster_schedule_tiles(state, facts)
    ):
        return
    restored = _two_cta_restorable_persistent_pids(state)
    if "persistent_interleaved" not in (*state.allowed_pid_types, *restored):
        return
    state.n_edge_cluster_schedule_facts = facts
    state.n_edge_cluster_restored_pid_types = restored
    _apply_restored_pid_types(state, restored)


def _fp8_paired_pipeline_tile_supported(
    state: CuteTcgen05Config, bm: int, bn: int, bk: int
) -> bool:
    """Keep allocation accounting within proved native paired schedules."""
    shape = state.matmul_compile_time_static_extents
    axes = state.matmul_block_ids
    if (
        not state.matmul_operands_tma_provable
        or state.config_spec.target_device_capability not in ((10, 0), (10, 3))
        or state.materialized_matmul_block_ids
        or axes is None
        or shape is None
        or state.matmul_input_dtype != torch.float8_e4m3fn
        or any(type(extent) is not int or extent <= 0 for extent in shape)
    ):
        return False
    # K tails additionally need the RHS-major proof from native analysis.
    # Exact tiles retain the conservative fallback for already-admitted grids.
    facts = state.full_tile_schedule_facts or Tcgen05FullTileScheduleFacts(
        axes, cast("tuple[int, int, int]", shape), torch.float8_e4m3fn
    )
    return native_tma_schedule_supported(
        facts,
        (bm, bn, bk),
        cluster_m=2,
        cluster_n=1,
    )


def _shared_ring_flat_launches(
    state: CuteTcgen05Config, config: dict[str, object]
) -> list[int]:
    """Regions of a flat chain whose GEMM launch reads ``tcgen05_ab_stages``.

    A launch left flat (``inherit``) keeps the kernel's ring unless its
    ``tcgen05_region_ab_stages`` entry replaces it (``_stage_config``);
    the entries bind only with a complete region schedule, two-CTA or
    one-CTA (``_normalize_epilogue_fanout`` drops them otherwise), and a
    persistent launch's ring is validated per region
    (``_validate_cta_group_config``, ``_normalize_region_launches``).  Empty
    where no launch reads the kernel's knob.
    """
    if config.get("pid_type") != "flat":
        return []
    pid_types = surface._region_pid_types(state, config)
    counts = config.get("tcgen05_region_ab_stages")
    if (
        not isinstance(counts, list)
        or len(counts) != len(pid_types)
        or (
            smem._materialized_paired_stage_limits(state, config) is None
            and smem._materialized_one_cta_stage_limits(state, config) is None
        )
    ):
        counts = [0] * len(pid_types)
    return [
        region
        for region, (pid_type, count) in enumerate(zip(pid_types, counts, strict=True))
        if pid_type == "flat" and not count
    ]


def _region_two_cta_schedule_supported(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    """The standard role-local static persistent CtaGroup.TWO schedule.

    The keys the single-GEMM paired pipeline fixes
    (``_paired_pipeline_parameters``), judged on the whole-kernel config
    of a fission plan.  An ordered barrier chain's whole-kernel config
    keeps the flat recipe of its ``inherit`` launches; its persistent
    launches receive the paired recipe by projection
    (``TCGEN05_REGION_PERSISTENT_LAUNCH_PROJECTION``), so only the
    launch-independent coordinates are judged there.
    """
    if state.region_pid_type_search_enabled:
        return config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) is None and not config.get(
            "tcgen05_diagnostic_invalid_output"
        )
    pid_type = config.get("pid_type")
    expected_model = (
        Tcgen05PersistenceModel.STATIC_PERSISTENT.value
        if pid_type in ("persistent_blocked", "persistent_interleaved")
        else Tcgen05PersistenceModel.NON_PERSISTENT.value
    )
    return (
        config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) is None
        and not config.get(TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY)
        and config.get(TCGEN05_STRATEGY_CONFIG_KEY, "role_local_monolithic")
        == "role_local_monolithic"
        and config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY, expected_model)
        == expected_model
        and config.get(TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY, "default") == "default"
        and all(config.get(key) is None for key in TCGEN05_LAYOUT_OVERRIDES_KEYS)
        and all(
            config.get(key, 0) == 0
            for key in (
                TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY,
                TCGEN05_WARP_SPEC_C_INPUT_WARPS_KEY,
                TCGEN05_WARP_SPEC_STORE_WARPS_KEY,
            )
        )
        and config.get("tcgen05_num_epi_warps", 4) == 4
        # The register reads or the epilogue-issued ring, which the paired
        # pipeline renders without a producer warp; the producer-warp ring
        # (``tma``) is refused on chains (``_normalize_epi_tma``).
        and config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY, TCGEN05_AUX_LOAD_MODE_SIMT)
        in (TCGEN05_AUX_LOAD_MODE_SIMT, TCGEN05_AUX_LOAD_MODE_EPI_TMA)
        and config.get("tcgen05_c_store_mode", "normal") == "normal"
        and config.get(
            TCGEN05_ACC_WAIT_PLACEMENT_CONFIG_KEY,
            TCGEN05_ACC_WAIT_PLACEMENT_SUBTILE_LOOP,
        )
        == TCGEN05_ACC_WAIT_PLACEMENT_SUBTILE_LOOP
        and config.get("tcgen05_epilogue_layout", "normal") == "normal"
        and config.get("tcgen05_acc_stages", 2) == 2
        and not config.get("tcgen05_diagnostic_invalid_output")
    )


def _warp_mma_problem(
    state: CuteTcgen05Config,
) -> tuple[int, int, int, torch.dtype] | None:
    """``(m, n, k, dtype)`` of the admitted register-MMA GEMM, or None.

    Also None once an AOT cache without a structural policy took the binding
    (``_warp_mma_whole_m``) of a GEMM that only a kernel free of whole M
    tiles is admitted for: x[65536, 16] @ w[16, 16] ran the tcgen05 family's
    code there, which the bundle's export takes."""
    extents = state.matmul_compile_time_static_extents
    if extents is None or any(value is None for value in extents):
        extents = state.warp_mma_grouped_extents
    dtype = state.matmul_input_dtype
    if (
        not state.search_enabled
        or not state.warp_mma_admitted
        or (
            state.config_spec.unversioned_aot_owner
            and not state.warp_mma_admitted_whole_m
        )
        or extents is None
        or dtype is None
        or any(value is None or value <= 0 for value in extents)
    ):
        return None
    m, n, k = cast("tuple[int, int, int]", extents)
    return m, n, k, dtype


def _warp_mma_whole_k(state: CuteTcgen05Config) -> bool:
    """Whether the admitted register-MMA GEMM stages its whole K at entry
    whatever ``cute_warp_mma_stages`` says: the kernels with a cast operand
    (the ones the tcgen05 family cannot run: ``tcgen05_family_admitted``),
    whose packets wait in registers for their conversion
    (``warp_mma_tile_reason``). A GEMM of one row has none
    (``warp_mma_admission_reason`` refuses a partial M tile beside a cast)
    and streams K through the family's ring like any other GEMM."""
    return not state.tcgen05_family_admitted


def _warp_mma_whole_m_at_bind(state: CuteTcgen05Config) -> bool:
    """Whether the admitted register-MMA GEMM was bound to run whole M
    tiles alone (``warp_mma_tile_reason``'s ``whole_m``): the kernels with
    a cast operand, the grouped row union, and a kernel whose host code is
    not proven to change no tensor in place (``host_layouts_bound``, which
    is False as well in a binding made for an unversioned AOT bundle). Any
    other plain GEMM's last M tile may be partial. This is what the search
    surface reads: a search lays its fields out once."""
    return (
        _warp_mma_whole_k(state)
        or state.warp_mma_grouped_extents is not None
        or not state.host_layouts_bound
    )


def _warp_mma_whole_m(state: CuteTcgen05Config) -> bool:
    """``_warp_mma_whole_m_at_bind`` as a config meets it: also in a
    binding that an AOT cache without a structural policy took after it
    was made (``ConfigSpec.unversioned_aot_owner``). The bundle's export
    does not take the family's code, and the GEMMs of a partial tile ran
    the tcgen05 family's there. The K split's field stays in the search
    surface then, as the searches that exist laid it out, and a config
    with a partial M tile or a K split is refused or repaired."""
    return _warp_mma_whole_m_at_bind(state) or state.config_spec.unversioned_aot_owner


def register_grouped_row_union_warp_mma(
    state: CuteTcgen05Config,
    env: CompileEnvironment,
    *,
    groups: int,
    m: int,
    n: int,
    k: int,
    dtype: torch.dtype,
    b_major: str,
    row_union_proved: bool,
) -> None:
    """Admit the register-MMA family to the proved grouped row-union kernel.

    The shared-RHS grouped GEMM (``out[rows of group g] = A_packed[rows]
    @ B``) is one dense GEMM over the union of the group rows, with a
    per-row membership predicate on the stores; the family lowers it like
    a plain GEMM when the first binding's extents are in its latency-bound
    regime (``detect_warp_mma_gemm`` re-proves the semantics and
    specializes the extents at codegen).  Its 16x8 tiles widen the M / N
    search floors the way the static-shape admission does.

    ``row_union_proved`` is the semantic proof alone
    (``Tcgen05GroupedWorklistAnalysis.dense_row_union_supported``), not
    ``state.grouped_row_union_supported``: that flag also holds the device
    gate of the tcgen05 row-union carrier, whose schedules this family does
    not use.
    """
    if (
        not state.search_enabled
        or not row_union_proved
        or state.matmul_block_ids is None
        or state.matmul_input_dtype != dtype
        # The body's per-thread interval setup and membership chains
        # grow with the group count (``detect_warp_mma_grouped_gemm``
        # declines above the cap).
        or not 0 < groups <= WARP_MMA_GROUPED_MAX_GROUPS
    ):
        return
    reason = warp_mma_admission_reason(
        static_m=m,
        static_n=n,
        static_k=k,
        leading=1,
        dtype=dtype,
        lhs_major="row",
        rhs_major=b_major,
        num_sms=state.device_sm_count,
        lhs_strides=(k, 1),
        rhs_strides=(n, 1) if b_major == "row" else (1, k),
        whole_m=True,
    )
    if reason is not None:
        return
    state.warp_mma_admitted = state.warp_mma_admitted_whole_m = True
    state.warp_mma_grouped_extents = (m, n, k)
    m_block_id, n_block_id, _k_block_id = state.matmul_block_ids
    for block_id, min_size in (
        (m_block_id, WARP_MMA_MIN_BM),
        (n_block_id, WARP_MMA_MIN_BN),
    ):
        # The tcgen05 search already raised the block floor to its own
        # (``enable_cute_tcgen05_search`` ran before this heuristic);
        # lower it to the family's atom and keep the default
        # (non-autotuned) block where it was, as the static-shape
        # admission does -- tcgen05-family configs are clamped back to
        # ``tcgen05_min_search_m`` / ``_n`` by the family normalizer.
        with contextlib.suppress(KeyError):
            block_spec = state.config_spec.block_sizes.block_id_lookup(block_id)
            if min_size >= block_spec.min_size:
                continue
            if block_spec.default_size is None:
                block_spec.default_size = block_spec._fragment(
                    state.config_spec
                ).default()
            block_spec.min_size = min_size
            block_spec.autotuner_min = min(block_spec.autotuner_min, min_size)


def _warp_mma_largest_divisor(
    extent: int, requested: int, *, low: int, high: int
) -> int | None:
    """The largest power of two in ``[low, min(requested, high)]`` dividing ``extent``."""
    value = 1 << (max(min(requested, high), 1).bit_length() - 1)
    while value >= low:
        if extent % value == 0:
            return value
        value //= 2
    return None


def materialized_operand_pdl_supported(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    # The static persistent role-local schedules (the paired TWO family and
    # the plain one-CTA family) emit a TMA-role dependency wait before all
    # initial/refill operand reads. Alternative/fused schedules do not
    # inherit this proof or the separate producer launch.
    #
    # Three requests that the emitter refuses on those schedules are refused
    # here as well:
    # - the paired family's 2x2 cluster (``tcgen05_cluster_n`` 2). Its
    #   consumer keeps the separate launch and the role's wait, but
    #   ``materialized_fission_codegen`` accepts the dependent launch at
    #   ``cluster_n`` 1 only, which the one-CTA family's parameters require
    #   already;
    # - the paired family's 4x1 cluster (``tcgen05_cluster_m`` 4): that
    #   emitter accepts the pair's dependent launch at ``cluster_m`` 2 only
    #   (and the one-CTA family's at 1, which its parameters require);
    # - two A/B-load warps: ``cute_mma`` admits their shared-ring producer
    #   without ``tcgen05_materialized_pdl`` only.
    if (
        config.get("tcgen05_cluster_n", 1) != 1
        or config.get("tcgen05_cluster_m", 1) not in (1, 2)
        or config.get(TCGEN05_WARP_SPEC_AB_LOAD_WARPS_KEY, 1) != 1
    ):
        return False
    parameters = seeds._paired_pipeline_parameters(state, config)
    tiles = (
        parameters[:3]
        if parameters is not None
        else seeds._one_cta_persistent_parameters(state, config)
    )
    extents = state.matmul_compile_time_static_extents
    if (
        state.materialized_operand_pdl_roots is None
        or tiles is None
        or extents is None
        or any(
            extent is None or extent % tile != 0
            for extent, tile in zip(extents, tiles, strict=True)
        )
    ):
        return False
    if parameters is not None:
        limit = smem._paired_pipeline_stage_limit(state, config)
        if limit is None or limit <= 0:
            return False
    return (
        config.get(FANOUT_CONFIG_KEY, "off") == "off"
        and config.get("cute_materialized_operand_schedule", "off") == "off"
        and config.get("cute_materialized_schedule", "off") == "off"
        and not config.get("cute_split_k_workspace")
        and config.get("cute_split_k_schedule", "legacy") == "legacy"
    )


def _widened_fixed_tile(
    state: CuteTcgen05Config,
    config: dict[str, object],
    axis_pos: int,
    fixed: int,
) -> int:
    tf = state.tile_factor
    if tf is not None:
        factor = config.get(TCGEN05_TILE_FACTOR_CONFIG_KEY, 1)
        if isinstance(factor, int) and not isinstance(factor, bool) and factor > 1:
            if (axis_pos == 0 and tf.axis == "m") or (axis_pos == 1 and tf.axis == "n"):
                return tf.logical_size * tf.paired_scale * factor
            if axis_pos == 1 and tf.secondary_block_id is not None:
                return tf.secondary_logical_size * factor
    return fixed


def _matmul_config_view(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    region: int | None = None,
    writable: bool = False,
) -> tuple[list[object], int, int, int] | None:
    """``(block_sizes, m, n, k indices)`` of the GEMM ``config`` tiles.

    The standalone surface's matmul (``matmul_block_ids``), or -- with
    ``region`` -- that GEMM launch of a materialized chain
    (``materialized_matmul_block_ids``), whose epilogue knobs are judged
    per launch (``chain_launches``).

    When ``writable=False`` (the default, for read-only callers), axes pinned
    by ``block_size=`` (``matmul_fixed_block_sizes``) are appended to a shallow
    copy of ``block_sizes`` so callers read ``(bm, bn, bk)`` uniformly without
    mutating ``config['block_sizes']``. Callers that write back through the
    returned list pass ``writable=True`` and receive ``None`` if any matmul
    axis is fixed.
    """
    block_sizes = config.get("block_sizes")
    if not isinstance(block_sizes, list):
        return None
    indices: tuple[int, int, int] | None
    if region is not None:
        if region >= len(state.materialized_matmul_block_ids):
            return None
        region_indices = tuple(
            _config_block_index(state, axis)
            for axis in state.materialized_matmul_block_ids[region]
        )
        if any(index is None for index in region_indices):
            return None
        indices = cast("tuple[int, int, int]", region_indices)
    else:
        indices = _matmul_block_indices(state)
        if indices is None:
            if writable:
                return None
            specs = _matmul_axis_specs(state)
            if specs is None:
                return None
            view_blocks: list[object] = list(block_sizes)
            resolved: list[int] = []
            for axis_pos, (index, fixed) in enumerate(specs):
                if index is not None:
                    if index >= len(block_sizes):
                        return None
                    resolved.append(index)
                else:
                    assert fixed is not None
                    resolved.append(len(view_blocks))
                    view_blocks.append(
                        _widened_fixed_tile(state, config, axis_pos, fixed)
                    )
            return view_blocks, resolved[0], resolved[1], resolved[2]
    if indices is None:
        return None
    m_index, n_index, k_index = indices
    if max(indices) >= len(block_sizes):
        return None
    return block_sizes, m_index, n_index, k_index


def _matmul_config_tiles(
    state: CuteTcgen05Config, config: dict[str, object]
) -> tuple[object, object, object] | None:
    """``(bm, bn, bk)`` of ``config``, read at the matmul's block indices
    (or from ``matmul_fixed_block_sizes`` for axes pinned by ``block_size=``).
    A spec without the MMA analysis's block ids (one normalizing a saved config
    by itself) reads the leading three block sizes as the canonical ``[M, N, K]``
    triple."""
    block_sizes = config.get("block_sizes")
    specs = _matmul_axis_specs(state)
    if specs is not None and isinstance(block_sizes, list):
        tiles: list[object] = []
        for axis_pos, (index, fixed) in enumerate(specs):
            if index is not None:
                if index >= len(block_sizes):
                    return None
                tiles.append(block_sizes[index])
            else:
                assert fixed is not None
                tiles.append(_widened_fixed_tile(state, config, axis_pos, fixed))
        return tiles[0], tiles[1], tiles[2]
    if (
        state.matmul_block_ids is None
        and isinstance(block_sizes, list)
        and len(block_sizes) >= 3
    ):
        return block_sizes[0], block_sizes[1], block_sizes[2]
    return None


def l2_grouping(state: CuteTcgen05Config, *, bm: int, bn: int) -> int:
    """The M tiles that a group of the grouped raster walks.

    The generated raster takes a group along all of N before the next one:

        for first in range(0, num_m, group):
            for n in range(num_n):
                for m in range(first, first + group):
                    tile(m, n)

    A group reads each tile of B from memory once, so taller groups read B
    less often. It reads its rows of A once as long as they stay in L2 from
    one N tile to the next. The tiles that it stores for an N tile, and those
    that its epilogue loads, pass through L2 meanwhile (they count where the
    analysis of the epilogue names them, ``pipeline_smem_facts``). A group
    therefore takes as many M tiles as bring all of these to a quarter of L2
    (the nearest power of two, at most
    ``TCGEN05_LONG_N_SWEEP_MAX_L2_GROUPING``). bf16 on GB300
    (129 MiB of L2), 256x256x64 pairs, CUDA graphs over cold inputs, us by the
    M tiles of a group:

                                              4       8      16      32
        8192x16384x2048                   290.9   279.8   274.2   270.7
        8192x32768x4096                  1139.7  1093.6  1076.9  1168.9
        8192x8192x8192                    590.0   579.8   590.8   621.9
        16384x16384x16384, CLC           4528.7  4495.5  4758.5  5227.2
        8192x8192x2048, eleven residuals  623.9   617.2   619.1   636.1

    Over 55 GEMMs of 32 or more tiles of N (K = 768 to 16384, static and CLC
    schedules) this grouping runs at 0.99 to 1.00 of the speed of the best
    from 1 to 64, groups of 32 whatever K at 0.86 to 1.00, groups of 4 at
    0.92 to 1.00. Over 10 more that add one to eleven residuals it runs at
    0.96 to 1.00.

    Over fewer than ``TCGEN05_LONG_N_SWEEP_MIN_TILES`` tiles of N a group
    takes 4: over 16 GEMMs of 4 to 28 of them at 0.97 to 1.00 of the best
    from 1 to 16, where a raster without groups runs at 0.76 to 1.00.
    """
    assert state.matmul_compile_time_static_extents is not None
    _m, n, k = state.matmul_compile_time_static_extents
    if n is None or k is None or -(-n // bn) < TCGEN05_LONG_N_SWEEP_MIN_TILES:
        return TCGEN05_TWO_CTA_SEED_L2_GROUPING
    assert state.matmul_input_dtype is not None
    row_bytes = k * state.matmul_input_dtype.itemsize
    if (epilogue := state.pipeline_smem_facts) is not None:
        stored = epilogue.output_count * epilogue.output_dtype_bytes
        row_bytes += bn * (stored + sum(epilogue.exact_aux_itemsizes))
    fits = target_facts.l2_bytes(state.config_spec.device) / 4 / (bm * row_bytes)
    return min(
        TCGEN05_LONG_N_SWEEP_MAX_L2_GROUPING, 2 ** max(0, round(math.log2(fits)))
    )


def _region_output_facts(
    state: CuteTcgen05Config, region: int
) -> Tcgen05PipelineSmemFacts | None:
    """GEMM launch ``region``'s single-output allocation proof, if any."""
    if region < len(state.materialized_pipeline_facts):
        return state.materialized_pipeline_facts[region]
    return None


def region_launch_facts(
    state: CuteTcgen05Config, region: int
) -> Tcgen05PipelineSmemFacts | None:
    """Allocation facts of GEMM launch ``region``: the single-output proof,
    else the typed pair proof (two outputs the shared fanout merges)."""
    facts = _region_output_facts(state, region)
    if facts is None and region < len(state.materialized_pair_budget_facts):
        facts = state.materialized_pair_budget_facts[region]
    return facts


def region_has_exact_aux(state: CuteTcgen05Config, region: int) -> bool:
    """Whether GEMM launch ``region``'s epilogue reads an exact-shape
    auxiliary operand of any dtype (a boolean mask too, which the
    staged rings leave on the direct read: ``region_has_ring_aux``); False
    without the single-output allocation proof that records it."""
    facts = _region_output_facts(state, region)
    return facts is not None and bool(facts.exact_aux_itemsizes)


def region_has_ring_aux(state: CuteTcgen05Config, region: int) -> bool:
    """Whether GEMM launch ``region``'s epilogue reads an operand the
    epilogue-issued ``epi_tma`` aux ring carries: any exact-shape operand
    admitted by ``stages_through_epi_tma_ring`` (including rank-3 boolean
    masks and sole row-aligned rank-2 boolean masks staged as
    ``cutlass.Uint8``); False
    without the single-output allocation proof that records it."""
    facts = _region_output_facts(state, region)
    return facts is not None and bool(facts.ring_aux_itemsizes)


def producer_ring_aux_mask_only(state: CuteTcgen05Config) -> bool:
    """Whether the kernel's exact-shape operands are all excluded from the
    producer-warp ``tma`` ring (``stages_through_smem_ring``, which excludes
    boolean masks and rank-3 tensors even though ``epi_tma`` stages them, or
    ``aux_tensor.one_store_reads``)."""
    rowvec = state.rowvec_aux_facts
    return (
        rowvec is not None
        and bool(rowvec.exact_aux_itemsizes)
        and not rowvec.producer_ring_aux_itemsizes
    )


def column_major_epi_tma(state: CuteTcgen05Config) -> bool:
    """A single aligned residual with the same layout and type as the output."""
    dense = state.dense_gemm_facts
    pipeline = state.pipeline_smem_facts
    return (
        state.column_major_aux_dtype is not None
        and not state.materialized_matmul_block_ids
        and dense is not None
        and dense.batch is None
        and not dense.leading_batch
        and dense.output_column_major
        # A broadcast scale is read through the direct load path. On an
        # edge tile its register layout can differ from the accumulator's.
        and dense.single_residual
        and dense.input_dtype == dense.output_dtype == state.column_major_aux_dtype
        and not dense.row_reduction_partials
        and pipeline is not None
        and pipeline.output_column_major
        and not pipeline.rows
        and pipeline.exact_aux_itemsizes == pipeline.ring_aux_itemsizes == (2,)
    )


def exact_aux_mask_only(state: CuteTcgen05Config) -> bool:
    """Whether the kernel's exact-shape operands are all excluded from the
    epilogue-issued ``epi_tma`` ring (``stages_through_epi_tma_ring``, which
    stages rank-3 boolean masks and sole row-aligned rank-2 boolean masks as
    ``cutlass.Uint8`` while keeping unaligned-stride or companion rank-2 masks
    on direct register reads). The single-output allocation proof
    answers, else the row-vector store facts (computed for every analyzed store,
    a second output's too). False without facts, and without exact-shape
    operands -- so ``not exact_aux_mask_only()`` alone does not mean an
    operand rides the ring: each staged mode's gate also requires
    ``exact_shape_aux_kernel_detected``."""
    facts = state.pipeline_smem_facts
    if facts is not None:
        return bool(facts.exact_aux_itemsizes) and not facts.ring_aux_itemsizes
    rowvec = state.rowvec_aux_facts
    return (
        rowvec is not None
        and bool(rowvec.exact_aux_itemsizes)
        and not rowvec.ring_aux_itemsizes
    )


def _configured_region_pid_types(
    state: CuteTcgen05Config, config: dict[str, object]
) -> list[object] | None:
    """A flat ordered chain's well-formed ``tcgen05_region_pid_types``."""
    values = config.get(TCGEN05_REGION_PID_TYPES_CONFIG_KEY)
    if (
        config.get("pid_type") == "flat"
        and isinstance(values, list)
        and len(values) == len(state.materialized_matmul_block_ids)
        and all(value in TCGEN05_REGION_PID_TYPE_CHOICES for value in values)
    ):
        return list(values)
    return None


def region_launch_config(
    state: CuteTcgen05Config,
    config: dict[str, object],
    region: int,
    *,
    owns_fanout_pair: bool | None = None,
) -> dict[str, object]:
    """The config GEMM launch ``region`` of a materialized chain renders under.

    ``materialized_fission_codegen._stage_config`` renders exactly this
    (the normalizer judges what the renderer sees): under a flat ordered
    chain's ``tcgen05_region_pid_types`` a persistent launch takes its
    pid type and the persistent pipeline's fixed coordinates
    (``TCGEN05_REGION_PERSISTENT_LAUNCH_PROJECTION``; its CTA group and
    cluster stay the config's, two-CTA or one-CTA), a ``persistent_clc``
    launch the CLC pipeline's over them
    (``TCGEN05_REGION_CLC_LAUNCH_PROJECTION``), a sequential K-parts launch
    additionally pins ``TCGEN05_K_PARTS_FIXED_COORDS`` (no split-K, no
    cp.async A, single A/B-load warp), while an
    ``inherit`` launch sheds the cluster and any fallback cluster; a non-zero ``tcgen05_region_ab_stages`` /
    ``tcgen05_region_c_stages`` entry replaces the shared ring depth; a
    ``tcgen05_region_split_k`` entry above 1 becomes the launch's
    ``tcgen05_split_k`` (its persistent split units); a
    launch that does not own a shared-fanout pair drops the fanout and
    its placement; a launch with no operand a staged ring carries (none,
    or only a boolean mask) takes the register aux reads, and one without
    an exact-shape auxiliary operand also drops the prefetch ring and the
    hoist.  ``owns_fanout_pair`` defaults to the pair proof over the
    launch's (m, n) axes.
    """
    launch = dict(config)
    launch.pop(TCGEN05_REGION_PID_TYPES_CONFIG_KEY, None)
    pid_types = _configured_region_pid_types(state, config)
    if pid_types is not None:
        pid_type = pid_types[region]
        if pid_type != TCGEN05_REGION_PID_TYPE_INHERIT:
            launch["pid_type"] = pid_type
            launch.update(TCGEN05_REGION_PERSISTENT_LAUNCH_PROJECTION)
            if pid_type == TCGEN05_REGION_PID_TYPE_CLC:
                launch.update(TCGEN05_REGION_CLC_LAUNCH_PROJECTION)
            if state.region_is_k_parts(region):
                launch.update(TCGEN05_K_PARTS_FIXED_COORDS)
        else:
            launch["tcgen05_cluster_m"] = 1
            launch["tcgen05_cluster_n"] = 1
            launch[TCGEN05_CTA_GROUP_CONFIG_KEY] = "auto"
            if TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY in launch:
                launch[TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY] = False
    for kind in ("ab", "c"):
        stages = launch.pop(f"tcgen05_region_{kind}_stages", None)
        if isinstance(stages, list) and region < len(stages):
            count = stages[region]
            if type(count) is int and count:
                launch[f"tcgen05_{kind}_stages"] = count
    splits = launch.pop(TCGEN05_REGION_SPLIT_K_CONFIG_KEY, None)
    if isinstance(splits, list) and region < len(splits):
        split = splits[region]
        if type(split) is int and split > 1:
            # the launch's (tile, split) units (``CuteTcgen05MatmulPlan
            # .persistent_split_k``)
            launch[TCGEN05_SPLIT_K_CONFIG_KEY] = split
    if launch.get(FANOUT_CONFIG_KEY) == "shared":
        if owns_fanout_pair is None:
            axes = set(state.materialized_matmul_block_ids[region])
            owns_fanout_pair = any(
                set(pair.block_ids) <= axes for pair in state.epilogue_fanout_plans
            )
        if not owns_fanout_pair:
            launch.pop(FANOUT_CONFIG_KEY)
            launch.pop(TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY, None)
            if launch.get(TCGEN05_C_ACQUIRE_PLACEMENT_CONFIG_KEY) == "before_store":
                launch.pop(TCGEN05_C_ACQUIRE_PLACEMENT_CONFIG_KEY)
    if not region_has_ring_aux(state, region):
        # A launch whose operands no staged ring carries (none, or only a
        # boolean mask) takes the register reads.
        if launch.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY) in (
            TCGEN05_AUX_LOAD_MODES_STAGED
        ):
            launch[TCGEN05_AUX_LOAD_MODE_CONFIG_KEY] = TCGEN05_AUX_LOAD_MODE_SIMT
    if not region_has_exact_aux(state, region):
        if launch.get(TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY):
            launch[TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY] = 0
        if launch.get(TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY) is True:
            launch[TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY] = False
    return launch


def chain_launches(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    aux_only: bool = False,
    ring_only: bool = False,
) -> list[tuple[int, dict[str, object]]]:
    """``(region, launch config)`` of every GEMM launch of a materialized
    chain (``aux_only``: those with an exact-shape auxiliary operand;
    ``ring_only``: of those, the ones with an operand a staged ring
    carries)."""
    return [
        (region, region_launch_config(state, config, region))
        for region in range(len(state.materialized_matmul_block_ids))
        if (not aux_only or region_has_exact_aux(state, region))
        and (not ring_only or region_has_ring_aux(state, region))
    ]


def _chain_launch_refusal(
    state: CuteTcgen05Config,
    config: dict[str, object],
    judge: Callable[[dict[str, object], int], str | None],
    *,
    aux_only: bool,
    ring_only: bool = False,
) -> str | None:
    """``judge`` over the chain's GEMM launches; the first refusal, named
    by its launch, or the lack of a launch the knob could render on."""
    launches = chain_launches(state, config, aux_only=aux_only, ring_only=ring_only)
    if not launches:
        return (
            "needs a GEMM launch of the materialized chain with an exact-shape "
            "auxiliary operand"
            + (" a staged ring carries (not only a boolean mask)" if ring_only else "")
            + " and its single-output allocation proof"
        )
    for region, launch in launches:
        reason = judge(launch, region)
        if reason is not None:
            return f"{reason} (GEMM launch {region} of the materialized chain)"
    return None


def _launch_pipeline_facts(
    state: CuteTcgen05Config, region: int | None
) -> Tcgen05PipelineSmemFacts | None:
    """Allocation facts of the launch the epilogue knobs are judged on."""
    if region is None:
        return state.pipeline_smem_facts
    return region_launch_facts(state, region)


def _matmul_block_fragments(
    state: CuteTcgen05Config,
) -> tuple[BlockSizeFragment, BlockSizeFragment, BlockSizeFragment] | None:
    specs = _matmul_axis_specs(state)
    if specs is None:
        return None
    fragments: list[BlockSizeFragment] = []
    for index, fixed in specs:
        if index is not None:
            fragments.append(
                cast(
                    "BlockSizeFragment",
                    state.config_spec.block_sizes[index]._fragment(state.config_spec),
                )
            )
        else:
            assert fixed is not None
            fragments.append(
                BlockSizeFragment(low=fixed, high=fixed, default_val=fixed)
            )
    return fragments[0], fragments[1], fragments[2]


def small_n_persistent_zero_fill_tile(state: CuteTcgen05Config) -> bool:
    """Whether a small N's zero-filled 8-column tile (an N of one to four
    columns, ``search_plan``'s ``small_n_zero_fills``) runs on the persistent
    one-CTA schedule as measured: the planner admits that schedule
    (``allow_small_n_persistent_pid_types``: the role-local TMA of a K-major
    A and B over whole M and K tiles), TMA loads the bound operands
    (``matmul_operands_tma_provable``) and the epilogue stores the product
    alone (no auxiliary operand)."""
    return (
        state.small_n_persistent_zero_fill
        and state.matmul_operands_tma_provable
        and not state.aux_kernel_detected
    )


def narrow_n_pair_gemm(state: CuteTcgen05Config) -> bool:
    """A GEMM one narrow N tile wide (``TCGEN05_TWO_CTA_NARROW_BLOCK_N``),
    which runs the 256 x N CtaGroup.TWO pair; M may end in a partial pair
    tile, and N may end before the tile does (more than 64 columns), which
    the pair's TMA store clips. The fragment check below keeps that to the
    GEMMs the search gives a 128-wide N tile and a 256-row M tile, which
    under 128 columns only ``search_plan``'s tall narrow-N carrier does. A
    registered block size whose range leaves out the pair's tile
    (``hl.register_block_size(16, 64)`` for N) keeps its range."""
    extents = state.matmul_compile_time_static_extents
    if extents is None or not (
        isinstance(extents[1], int)
        and TCGEN05_TWO_CTA_NARROW_BLOCK_N // 2
        < extents[1]
        <= TCGEN05_TWO_CTA_NARROW_BLOCK_N
    ):
        return False
    fragments = _matmul_block_fragments(state)
    return fragments is None or (
        fragments[0].low <= TCGEN05_TWO_CTA_BLOCK_M <= fragments[0].high
        and fragments[1].low <= TCGEN05_TWO_CTA_NARROW_BLOCK_N <= fragments[1].high
    )


def _matmul_seed_block_sizes(
    state: CuteTcgen05Config, *, bm: int, bn: int, bk: int
) -> list[int] | None:
    specs = _matmul_axis_specs(state)
    if specs is None:
        return None
    block_sizes = [
        cast(
            "BlockSizeFragment",
            spec._fragment(state.config_spec),
        ).default()
        for spec in state.config_spec.block_sizes
    ]
    for requested, (index, fixed) in zip((bm, bn, bk), specs, strict=True):
        if index is not None:
            block_sizes[index] = requested
        elif fixed != requested:
            return None
    return block_sizes


def _direct_entry_k_block_index(state: CuteTcgen05Config) -> int | None:
    if state.matmul_has_non_tcgen05_operand or state.matmul_input_dtype not in (
        torch.bfloat16,
        torch.float16,
    ):
        return None
    specs = _matmul_axis_specs(state)
    return specs[2][0] if specs is not None else None


def _matmul_search_bounds(
    state: CuteTcgen05Config,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]] | None:
    """Live M/N/K tile ranges; None when an outer tile bounds an axis."""
    axes = state.matmul_block_ids
    fragments = _matmul_block_fragments(state)
    if axes is None or fragments is None:
        return None
    bounds = []
    for axis, fixed, fragment in zip(
        axes, state.matmul_fixed_block_sizes, fragments, strict=True
    ):
        if _config_block_index(state, axis) is None:
            assert fixed is not None
            tf = state.tile_factor
            if tf is not None and tf.block_id == axis and tf.allowed_factors:
                unit = tf.logical_size * tf.paired_scale
                bounds.append(
                    (
                        unit * min(tf.allowed_factors),
                        unit * max(tf.allowed_factors),
                    )
                )
            elif (
                tf is not None and tf.secondary_block_id == axis and tf.allowed_factors
            ):
                sec_unit = tf.secondary_logical_size
                bounds.append(
                    (
                        sec_unit * min(tf.allowed_factors),
                        sec_unit * max(tf.allowed_factors),
                    )
                )
            else:
                bounds.append((fixed, fixed))
            continue
        spec = state.config_spec.block_sizes.block_id_lookup(axis)
        if spec.bounded_by_block_id is not None:
            return None
        bounds.append(
            (max(spec.min_size, fragment.low), min(spec.max_size, fragment.high))
        )
    return cast(
        "tuple[tuple[int, int], tuple[int, int], tuple[int, int]]", tuple(bounds)
    )


def _dense_aligned_n_bounds(
    state: CuteTcgen05Config,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]] | None:
    bounds = _matmul_search_bounds(state)
    # A pinned N block is an exact tile, not a carrier that may shrink.
    if bounds is None or bounds[1][0] == bounds[1][1]:
        return None
    return bounds


def _dense_aligned_n_plan(
    state: CuteTcgen05Config,
    config: dict[str, object],
    *,
    partial_output_row_slots: int = 0,
    region: int | None = None,
) -> DenseAlignedNPlan | None:
    """The aligned-N plan of the GEMM ``config`` tiles: the standalone GEMM,
    or -- with ``region``, by default the launch being rendered
    (``CuteTcgen05Config.render_region``) -- that GEMM launch of independent
    roots (``_region_dense_aligned_n_plan``)."""
    if config.get(TILE_N_KEY, 0) == 0:
        return None
    if region is None:
        region = state.render_region
    if region is not None:
        return _region_dense_aligned_n_plan(
            state,
            config,
            region,
            partial_output_row_slots=partial_output_row_slots,
        )
    view = _matmul_config_view(state, config)
    bounds = _dense_aligned_n_bounds(state)
    swapped = config.get(SWAP_AB_KEY) is True
    facts = state.swapped_dense_gemm_facts if swapped else state.dense_gemm_facts
    expected_block_ids = (
        None
        if state.matmul_block_ids is None
        else (
            (
                state.matmul_block_ids[1],
                state.matmul_block_ids[0],
                state.matmul_block_ids[2],
            )
            if swapped
            else state.matmul_block_ids
        )
    )
    expected_shape = (
        None
        if state.matmul_compile_time_static_extents is None
        else (
            (
                state.matmul_compile_time_static_extents[1],
                state.matmul_compile_time_static_extents[0],
                state.matmul_compile_time_static_extents[2],
            )
            if swapped
            else state.matmul_compile_time_static_extents
        )
    )
    if (
        view is None
        or bounds is None
        or facts is None
        or facts.block_ids != expected_block_ids
        or facts.shape != expected_shape
        or facts.input_dtype != state.matmul_input_dtype
        or config.get("pid_type") not in state.allowed_pid_types
        or (
            swapped
            and (
                config.get("tcgen05_cluster_n", 1) != 1
                or one_cta_aligned_n_config(config)
            )
        )
    ):
        return None
    blocks, mi, ni, ki = view
    if swapped:
        mi, ni = ni, mi
        bounds = (bounds[1], bounds[0], bounds[2])
        m_paired = _swapped_dense_aligned_n_m_paired(state)
    else:
        m_paired = _dense_aligned_n_m_pair_envelope(state)
    if config.get(TILE_N_KEY, 0) in N_PAIRED_ALIGNED_N_CHOICES:
        # Explicit N-paired aligned-N configs (carrier 512) validate against
        # the physical dimension's unpinned extent even when the autotuner did
        # not widen the N search cap from 256 to 512; user-registered bounds
        # and structural pins still bind.
        n_block = state.config_spec.block_sizes.block_id_lookup(facts.block_ids[1])
        pair_bn = 2 * TCGEN05_TWO_CTA_BLOCK_N
        if (
            n_block.registered_bounds is None
            and n_block.structural_pin is None
            and n_block.bounded_by_block_id is None
            and n_block.dim_max_size >= pair_bn
            and bounds[1][1] < pair_bn
        ):
            bounds = (bounds[0], (bounds[1][0], pair_bn), bounds[2])
    rowvec_facts = None if swapped else state.rowvec_aux_facts
    return dense_aligned_n_plan(
        facts,
        config,
        cast("tuple[int, int, int]", (blocks[mi], blocks[ni], blocks[ki])),
        bounds=bounds,
        sm_pairs=_sm_pairs(state),
        m_paired=m_paired,
        sm_count=state.device_sm_count,
        batched_partial_tiles=False if swapped else state.flat_edge_tma,
        smem_facts=None if swapped else state.pipeline_smem_facts,
        rowvec_facts=rowvec_facts,
        row_stage_itemsizes=(
            ()
            if rowvec_facts is None
            else tuple(row.itemsize for row in rowvec_facts.rows)
        ),
        row_stage_promoted_count=(
            0
            if rowvec_facts is None
            else sum(row.promoted for row in rowvec_facts.rows)
        ),
        partial_output_row_slots=0 if swapped else partial_output_row_slots,
    )


def _region_dense_aligned_n_plan(
    state: CuteTcgen05Config,
    config: dict[str, object],
    region: int,
    *,
    partial_output_row_slots: int = 0,
) -> DenseAlignedNPlan | None:
    """``_dense_aligned_n_plan`` for GEMM launch ``region`` of independent
    roots: the launch's own dense facts
    (``CuteTcgen05Config.materialized_dense_gemm_facts``), tile bounds,
    pipeline SMEM facts and bias rows (``materialized_row_operands``), on
    the CTA pair's 256-row tile (no M-paired tile) or the single-CTA
    aligned-N tile (64 or 128 rows).  ``config`` is the
    launch's config (``region_launch_config``)."""
    if region >= len(state.materialized_dense_gemm_facts):
        return None
    dense = state.materialized_dense_gemm_facts[region]
    view = _matmul_config_view(state, config, region=region)
    if (
        dense is None
        or view is None
        or dense.block_ids != state.materialized_matmul_block_ids[region]
        or dense.shape != state.materialized_matmul_shapes[region]
        # The merged launch runs the family's 256-row CTA pair or its
        # one-CTA tile (64 or 128 rows); the 128-row pair prices whole
        # carrier tiles.
        or not (
            (
                config.get(TCGEN05_CTA_GROUP_CONFIG_KEY) == "two"
                and config.get("tcgen05_cluster_m") == 2
                and view[0][view[1]] == TCGEN05_TWO_CTA_BLOCK_M
            )
            or (
                config.get(TCGEN05_CTA_GROUP_CONFIG_KEY, "auto") != "two"
                and config.get("tcgen05_cluster_m", 1) == 1
                and view[0][view[1]] in ONE_CTA_ALIGNED_N_BLOCK_MS
            )
        )
    ):
        return None
    bounds = []
    for axis in dense.block_ids:
        spec = state.config_spec.block_sizes.block_id_lookup(axis)
        if spec.bounded_by_block_id is not None:
            return None
        fragment = cast("BlockSizeFragment", spec._fragment(state.config_spec))
        bounds.append(
            (max(spec.min_size, fragment.low), min(spec.max_size, fragment.high))
        )
    # A pinned N block is an exact tile, not a carrier that may shrink.
    if bounds[1][0] == bounds[1][1]:
        return None
    blocks, mi, ni, ki = view
    # The launch's own entries of the per-grid keys (one per root's grid),
    # which the family pins as a standalone GEMM's (``loop_orders``).
    spec = state.config_spec
    region_config = dict(config)
    for key, keyed in (
        ("loop_orders", spec.loop_orders),
        ("l2_groupings", spec.l2_groupings),
    ):
        values = config.get(key)
        if isinstance(values, list) and dense.block_ids[0] in keyed.valid_block_ids():
            index = keyed.block_id_to_index(dense.block_ids[0])
            if index < len(values):
                region_config[key] = [values[index]]
    return dense_aligned_n_plan(
        dense,
        region_config,
        cast("tuple[int, int, int]", (blocks[mi], blocks[ni], blocks[ki])),
        bounds=cast(
            "tuple[tuple[int, int], tuple[int, int], tuple[int, int]]", tuple(bounds)
        ),
        sm_pairs=_sm_pairs(state),
        sm_count=state.device_sm_count,
        batched_partial_tiles=state.flat_edge_tma,
        smem_facts=state.materialized_pipeline_facts[region],
        row_stage_itemsizes=tuple(
            dtype.itemsize for dtype, _extent in state.materialized_row_operands[region]
        ),
        partial_output_row_slots=partial_output_row_slots,
    )


def merged_aligned_n_config(
    state: CuteTcgen05Config, config: dict[str, object], width: int
) -> dict[str, object]:
    """``config``, a merged launch of independent roots
    (``tcgen05_merge_roots``), on the aligned-N family's tile at physical
    width ``width``: every root's 256-row CTA pair behind the power-of-two
    carrier ``carrier_n(width)`` with 64-deep K blocks (the 16-bit pair of
    ``dense_aligned_n_plan``), its auxiliary loads after the accumulator
    wait (the placement the family pins).  bf16 1000x2880 into N = 4096,
    512, 512 at width 144: 116 + 16 + 16 = 148 tiles of 256x144, 1.95
    waves of 76 pairs (the 256x256 pair: 80 tiles, 1.05 waves)."""
    values = dict(config)
    blocks = list(cast("list[object]", values["block_sizes"]))
    for axes in state.materialized_matmul_block_ids:
        for axis, size in zip(
            axes,
            (
                TCGEN05_TWO_CTA_BLOCK_M,
                carrier_n(width),
                DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K,
            ),
            strict=True,
        ):
            index = _config_block_index(state, axis)
            if index is not None and index < len(blocks):
                blocks[index] = size
    values["block_sizes"] = blocks
    values[TILE_N_KEY] = width
    values["tcgen05_cluster_m"] = 2
    values["tcgen05_cluster_n"] = 1
    values[TCGEN05_CTA_GROUP_CONFIG_KEY] = "two"
    # The values the family pins (``dense_aligned_n_defaults``) where the
    # config gives others: each root's grid order, the swizzle, the grid
    # multiplier, the layout overrides, the aux placement.
    orders = values.get("loop_orders")
    if isinstance(orders, list):
        orders = list(orders)
        keyed = state.config_spec.loop_orders
        for axes in state.materialized_matmul_block_ids:
            if axes[0] in keyed.valid_block_ids():
                index = keyed.block_id_to_index(axes[0])
                if index < len(orders) and isinstance(orders[index], list):
                    # the identity of the root's own grid (a batched root's
                    # leads with its batch axis)
                    orders[index] = list(range(len(orders[index])))
        values["loop_orders"] = orders
    for key, pinned in (
        ("tcgen05_l2_swizzle_size", 1),
        ("num_sm_multiplier", 1),
        (
            TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY,
            TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT,
        ),
        *((key, None) for key in TCGEN05_LAYOUT_OVERRIDES_KEYS),
    ):
        if key in values:
            values[key] = pinned
    return values


def merged_aligned_n_plans(
    state: CuteTcgen05Config, config: dict[str, object]
) -> list[DenseAlignedNPlan] | None:
    """Every root's aligned-N plan on its launch config
    (``region_launch_config``), or None when one root has none."""
    plans = []
    for region in range(len(state.materialized_matmul_block_ids)):
        plan = _dense_aligned_n_plan(
            state, region_launch_config(state, config, region), region=region
        )
        if plan is None:
            return None
        plans.append(plan)
    return plans


def merged_one_cta_aligned_n_config(
    state: CuteTcgen05Config,
    config: dict[str, object],
    width: int,
    *,
    block_m: int = 64,
    block_k: int = DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K,
) -> dict[str, object]:
    """``config``, a merged launch of independent roots, on the single-CTA
    aligned-N tile at physical width ``width`` behind ``carrier_n(width)``."""
    values = dict(config)
    blocks = list(cast("list[object]", values["block_sizes"]))
    for axes in state.materialized_matmul_block_ids:
        for axis, size in zip(axes, (block_m, carrier_n(width), block_k), strict=True):
            index = _config_block_index(state, axis)
            if index is not None and index < len(blocks):
                blocks[index] = size
    values["block_sizes"] = blocks
    values[TILE_N_KEY] = width
    values["tcgen05_cluster_m"] = 1
    values["tcgen05_cluster_n"] = 1
    values[TCGEN05_CTA_GROUP_CONFIG_KEY] = "auto"
    orders = values.get("loop_orders")
    if isinstance(orders, list):
        orders = list(orders)
        keyed = state.config_spec.loop_orders
        for axes in state.materialized_matmul_block_ids:
            if axes[0] in keyed.valid_block_ids():
                index = keyed.block_id_to_index(axes[0])
                if index < len(orders) and isinstance(orders[index], list):
                    orders[index] = list(range(len(orders[index])))
        values["loop_orders"] = orders
    for key, pinned in (
        ("tcgen05_l2_swizzle_size", 1),
        ("num_sm_multiplier", 1),
        *((key, None) for key in TCGEN05_LAYOUT_OVERRIDES_KEYS),
    ):
        if key in values:
            values[key] = pinned
    return values


def region_one_cta_aligned_n_widths(state: CuteTcgen05Config) -> tuple[int, ...]:
    """The single-CTA aligned widths a merged launch of 64-row plain K-major
    16-bit roots may take, ranked best first
    (``merged_one_cta_aligned_n_widths``): those whose roots end N uniformly
    and whose every root proves a single-CTA aligned-N plan at a K packet in
    ``ONE_CTA_ALIGNED_N_BLOCK_KS``."""
    cached = state.region_one_cta_aligned_n_widths_cache
    if cached is not None:
        return cached
    widths: tuple[int, ...] = ()
    count = len(state.materialized_matmul_block_ids)
    shapes = state.materialized_matmul_shapes
    if (
        state.region_merge_search_enabled
        and count >= 2
        and state.device_sm_count > 0
        and len(state.materialized_dense_gemm_facts) == count
        and all(
            dense is not None
            and dense.batch is None
            and dense.plain_epilogue
            and dense.rhs_k_major
            and dense.shape[0] == 64
            for dense in state.materialized_dense_gemm_facts
        )
        and all(
            batch == 1 for batch in (state.materialized_matmul_batches or (1,) * count)
        )
    ):
        base: dict[str, object] = {
            "block_sizes": [
                cast("BlockSizeFragment", item._fragment(state.config_spec)).default()
                for item in state.config_spec.block_sizes
            ],
            "pid_type": "flat",
            TCGEN05_MERGE_ROOTS_CONFIG_KEY: True,
            TCGEN05_REGION_PID_TYPES_CONFIG_KEY: [
                TCGEN05_REGION_PID_TYPE_PERSISTENT_BLOCKED
            ]
            * count,
            "tcgen05_region_ab_stages": [2] * count,
            "tcgen05_c_stages": 2,
        }
        widths = tuple(
            width
            for width in merged_one_cta_aligned_n_widths(
                shapes, block_m=64, sm_count=state.device_sm_count
            )
            if merged_root_edges_uniform(shapes, 64, width)
            and any(
                merged_aligned_n_plans(
                    state,
                    merged_one_cta_aligned_n_config(
                        state, base, width, block_m=64, block_k=bk
                    ),
                )
                is not None
                for bk in ONE_CTA_ALIGNED_N_BLOCK_KS
            )
        )
    state.region_one_cta_aligned_n_widths_cache = widths
    return widths


def region_all_aligned_n_widths(state: CuteTcgen05Config) -> tuple[int, ...]:
    """Every aligned physical width searchable on a merged launch: the CTA
    pair's (``region_aligned_n_widths``) and the single-CTA tile's
    (``region_one_cta_aligned_n_widths``)."""
    combined = set(region_aligned_n_widths(state)) | set(
        region_one_cta_aligned_n_widths(state)
    )
    return tuple(width for width in ONE_CTA_ALIGNED_N_CHOICES if width in combined)


def region_aligned_n_widths(state: CuteTcgen05Config) -> tuple[int, ...]:
    """The physical widths a merged launch of independent roots may take:
    those every root's aligned-N plan proves on the family's tile
    (``merged_aligned_n_config``) over the two-CTA region schedule.
    Computed once per problem."""
    cached = state.region_aligned_n_widths_cache
    if cached is not None:
        return cached
    widths: tuple[int, ...] = ()
    count = len(state.materialized_matmul_block_ids)
    if (
        state.region_merge_search_enabled
        and count >= 2
        and len(state.materialized_dense_gemm_facts) == count
        and all(
            dense is not None and dense_aligned_n_sixteen_bit(dense.input_dtype)
            for dense in state.materialized_dense_gemm_facts
        )
    ):
        spec = state.config_spec
        base: dict[str, object] = {
            "block_sizes": [
                cast("BlockSizeFragment", item._fragment(spec)).default()
                for item in spec.block_sizes
            ],
            "pid_type": "flat",
            TCGEN05_MERGE_ROOTS_CONFIG_KEY: True,
            TCGEN05_REGION_PID_TYPES_CONFIG_KEY: [
                TCGEN05_REGION_PID_TYPE_PERSISTENT_BLOCKED
            ]
            * count,
            "tcgen05_region_ab_stages": [2] * count,
            "tcgen05_c_stages": 2,
        }
        widths = tuple(
            width
            for width in ALIGNED_N_CHOICES
            # every root's last N tile partial on the width, or none's
            # (``merged_roots``' one kernel for every root)
            if merged_root_edges_uniform(
                state.materialized_matmul_shapes, TCGEN05_TWO_CTA_BLOCK_M, width
            )
            and smem._materialized_paired_stage_limits(
                state, merged_aligned_n_config(state, base, width)
            )
            is not None
        )
    state.region_aligned_n_widths_cache = widths
    return widths


def _dense_aligned_n_m_pair_envelope(state: CuteTcgen05Config) -> bool:
    """Whether the aligned-N plan (``dense_aligned_n_plan``) takes the M-paired
    tile (``block_m=512``) at all: ``cute_mma``'s M-paired envelope, whole
    512-row M tiles of a 2-D 16-bit GEMM (plain or fused epilogue; the plan
    checks the 16-bit operands and both accumulator stages). An explicit config
    is valid wherever the envelope holds; which grids the search samples and
    seeds it on is ``_dense_aligned_n_m_paired``'s."""
    facts = state.dense_gemm_facts
    return (
        facts is not None
        and not state.matmul_has_leading_passthrough
        and not state.has_reduction_sink
        and facts.shape[0] % (2 * TCGEN05_TWO_CTA_BLOCK_M) == 0
    )


TCGEN05_M_PAIR_ONE_WAVE_MIN_FILL_NUM = 7
TCGEN05_M_PAIR_ONE_WAVE_MIN_FILL_DEN = 8
TCGEN05_M_PAIR_ONE_WAVE_MIN_WIDTH = 192
# Minimum aligned width for 1-wave swapped M-paired grids with an even 512-row
# M' tile count (eligible for 4x1 B-multicast + hybrid (128,32)+(128,16),
# e.g. 512x144 on 1000x5120x2880 -> 10x7 = 70 pairs = 35 4x1 clusters).
TCGEN05_SWAPPED_M_PAIR_4X1_ONE_WAVE_MIN_WIDTH = 144


def m_pair_grid_outnumbers_pairs(state: CuteTcgen05Config, m: int, n: int) -> bool:
    """Whether an ``m x n`` grid of 512x256 M-paired tiles holds more tiles
    than one wave of CTA pairs (``_sm_pairs``)."""
    tiles = -(-m // (2 * TCGEN05_TWO_CTA_BLOCK_M)) * -(-n // TCGEN05_TWO_CTA_BLOCK_N)
    return tiles > _sm_pairs(state)


def _m_pair_aligned_n_one_wave_fits(
    state: CuteTcgen05Config,
    m: int,
    n: int,
    *,
    require_n_edge: bool,
    min_width: int = TCGEN05_M_PAIR_ONE_WAVE_MIN_WIDTH,
) -> bool:
    """Shared one-wave M-paired aligned-N fit check: ``m`` is divisible by 512,
    512x256 fits within one wave of ``_sm_pairs``, and some aligned width in
    ``[min_width, 256)`` runs within one wave filling at least 7/8 of
    ``_sm_pairs`` with at most ``TCGEN05_M_PAIR_N_EDGE_MAX_PAD_FRACTION``
    (1/16) padded N columns."""
    from . import repair

    pair_bm = 2 * TCGEN05_TWO_CTA_BLOCK_M
    sm_pairs = _sm_pairs(state)
    if m % pair_bm != 0 or n <= 0:
        return False
    if require_n_edge and n % TCGEN05_TWO_CTA_BLOCK_N == 0:
        return False
    m_tiles = m // pair_bm
    if m_tiles * -(-n // TCGEN05_TWO_CTA_BLOCK_N) > sm_pairs:
        return False
    for width in ALIGNED_N_CHOICES:
        if width < min_width or width >= TCGEN05_TWO_CTA_BLOCK_N or width > n:
            continue
        n_tiles = -(-n // width)
        tiles = m_tiles * n_tiles
        padded = n_tiles * width
        if (
            tiles <= sm_pairs
            and tiles * TCGEN05_M_PAIR_ONE_WAVE_MIN_FILL_DEN
            >= sm_pairs * TCGEN05_M_PAIR_ONE_WAVE_MIN_FILL_NUM
            and padded - n <= padded * repair.TCGEN05_M_PAIR_N_EDGE_MAX_PAD_FRACTION
        ):
            return True
    return False


def m_pair_aligned_n_one_wave_valid(state: CuteTcgen05Config, m: int, n: int) -> bool:
    """Whether a one-wave M-paired (block_m=512) aligned-N tile fits an N-edge
    ``m x n`` grid with high SM fill and low padding (``require_n_edge=True``).

    bf16 4096x2112x7168 on GB300 (76 SM pairs): 512x256 pads 192 of 2304
    columns (8.3%) across 72 pairs, while 512x240 runs the same 72 pairs
    (94.7% of one wave) with 48 padded columns (2.2%) and fits ab_stages=4
    (cold autotune: 65.77 burst / 76.86 sustained us vs cuBLASLt 68.09 / 79.24;
    same-process A/B: 66.07 / 77.10 vs cuBLASLt 68.28 / 78.79)."""
    return _m_pair_aligned_n_one_wave_fits(state, m, n, require_n_edge=True)


def _dense_aligned_n_m_paired(state: CuteTcgen05Config) -> bool:
    """Whether the aligned-N family's search samples and seeds the M-paired
    tile here (``dense_aligned_n_block_ms``): either the kernel admits
    ``block_m=512`` and its 512x256 tiles outnumber the CTA pairs so a narrower
    width can fill the last wave (bf16 512x30528: 120 tiles on 76 pairs), or
    the M-paired aligned-N envelope holds on a one-wave N-edge grid whose wide
    aligned width fills at least 7/8 of one wave with at most 1/16 padding
    (``m_pair_aligned_n_one_wave_valid``, e.g. bf16 4096x2112x7168 at 512x240,
    72 tiles on 76 pairs). Lower-fill one-wave grids keep the 256-row pairs'
    widths, where narrow M-paired tiles would re-read 512 rows of A per few
    columns of B (bf16 512x5632x2048: 22 tiles)."""
    from . import repair

    if not _dense_aligned_n_m_pair_envelope(state):
        return False
    facts = state.dense_gemm_facts
    assert facts is not None
    m, n, _k = facts.shape
    if repair._m_pair_block_m_is_valid(state) and m_pair_grid_outnumbers_pairs(
        state, m, n
    ):
        return True
    constraints = state.cluster_m2_search_constraints
    return (
        constraints is not None
        and not constraints.one_wave_only
        and m_pair_aligned_n_one_wave_valid(state, m, n)
    )


def _dense_aligned_n_block_m(state: CuteTcgen05Config) -> int | None:
    """Pair M of the aligned-N family for this kernel: its default
    (``dense_aligned_n_block_m``), or the next of ``dense_aligned_n_block_ms``
    (the plain 16-bit 128-row pair) where the search's M ceiling stops below
    the default. bf16 25216x192x768 searches M tiles of at most 128 rows (M
    is ragged for 256-row tiles and N for 128-wide ones), so its aligned
    width runs the 128-row pair:

        block_sizes [128, 256, 64], tcgen05_tile_n=192
        tiled_mma = make_trivial_tiled_mma(..., CtaGroup.TWO, (128, 192), ...)
    """
    facts = state.dense_gemm_facts
    if facts is None:
        return None
    block_ms = _dense_aligned_n_block_ms(state)
    if block_ms:
        return block_ms[0]
    admitted = dense_aligned_n_block_ms(
        facts.input_dtype,
        n=facts.shape[1],
        output_column_major=facts.output_column_major,
        plain_epilogue=facts.plain_epilogue,
        m_paired=_dense_aligned_n_m_paired(state),
    )
    return admitted[0] if admitted else dense_aligned_n_block_m(facts.input_dtype)


def _dense_aligned_n_fp8_general_pair256(state: CuteTcgen05Config) -> bool:
    """Whether ``state`` uses the FP8 general-epilogue 256-row aligned-N path."""
    facts = state.dense_gemm_facts
    return (
        facts is not None
        and dense_aligned_n_fp8_general_pair256(
            facts.input_dtype, extended_epilogue=facts.extended_epilogue
        )
        and TCGEN05_TWO_CTA_BLOCK_M in _dense_aligned_n_block_ms(state)
    )


def _dense_aligned_n_block_ms(state: CuteTcgen05Config) -> tuple[int, ...]:
    """The family's pair Ms (``dense_aligned_n_block_ms``) inside the search's
    M bounds, the default first: the pair Ms its search keeps when it samples
    them (``repair._normalize_dense_aligned_n``) and prices its clipped widths
    at (``_dense_aligned_n_clipped_widths``)."""
    facts = state.dense_gemm_facts
    bounds = _dense_aligned_n_bounds(state)
    if facts is None or bounds is None:
        return ()
    low, high = bounds[0]
    return tuple(
        bm
        for bm in dense_aligned_n_block_ms(
            facts.input_dtype,
            n=facts.shape[1],
            output_column_major=facts.output_column_major,
            plain_epilogue=facts.plain_epilogue,
            extended_epilogue=facts.extended_epilogue,
            m_paired=_dense_aligned_n_m_paired(state),
        )
        if low <= bm <= high
        and not (state.has_col_reduction_sink and bm != TCGEN05_TWO_CTA_BLOCK_M)
    )


def _dense_aligned_n_surface(
    state: CuteTcgen05Config, *, acc_stages: int = 2, store_mode: str = "normal"
) -> dict[str, object]:
    """The family's pinned values in the search schema's representation:
    an inactive direct-entry control is absent rather than pinned off
    (``_apply_paired_pipeline_surface``)."""
    dense = state.dense_gemm_facts
    values = dense_aligned_n_defaults(
        acc_stages=acc_stages,
        store_mode=store_mode,
        batched=dense is not None and dense.batch is not None,
    )
    _drop_inactive_direct_entry_controls(state, values)
    if values.get("cute_split_k_schedule") == "legacy":
        # ``split_k_cluster_config.normalize_cluster_schedule`` drops the
        # legacy default; keeping it here would break repair fixed-point when
        # an aligned-N trial falls back to ``tile_n=0``.
        values.pop("cute_split_k_schedule", None)
    if state.dense_gemm_facts is not None and state.dense_gemm_facts.leading_batch:
        # (``dense_aligned_n_plan``: a batch keeps its own grid order)
        values.pop("loop_orders")
    return values


def _one_cta_aligned_n_surface(
    state: CuteTcgen05Config, *, acc_stages: int = 2, store_mode: str = "normal"
) -> dict[str, object]:
    """The single-CTA aligned-N tile's pinned values in the search schema's
    representation (``_dense_aligned_n_surface`` for the pair)."""
    values = one_cta_aligned_n_defaults(acc_stages=acc_stages, store_mode=store_mode)
    _drop_inactive_direct_entry_controls(state, values)
    return values


def _one_cta_aligned_n_block_m(state: CuteTcgen05Config) -> int | None:
    """The single-CTA aligned-N tile's height where the search samples and
    seeds it (``dense_aligned_n.one_cta_aligned_n_plan``): a plain 16-bit
    GEMM whose M is one 64-row tile (a decode M as written, or the
    transposed product of a 64-column N), so that only its N side tiles and
    no CTA pair runs it. Its persistent grid is one row of N tiles, which a
    power-of-two width quantizes against the SMs and an aligned width fills:
    bf16 64x14336x4096 as written runs 150 tiles of 64x96 on 152 SMs.

    A 128-row M keeps the 128-row CTA pair, whose CTAs split each operand
    tile: the transposed bf16 32768x128x512 (out.T 128 x 32768) runs 256
    pairs of 128x128 in 7.68 us, its single-CTA 128x80 / 128x112 / 128x224
    tiles 7.73 / 7.77 / 7.98 us, each re-reading the whole 128x512 weight
    (GB300, one process). The plan still admits that tile for an explicit
    config, and so it does an N-major B (a [K, N] row-major weight) at the
    widths whose SMEM rows hold 64-byte swizzle atoms
    (``one_cta_aligned_n_mn_b_width``), which the search leaves out: only
    a K-major B was measured."""
    dense = state.dense_gemm_facts
    bounds = _dense_aligned_n_bounds(state)
    if (
        dense is None
        or bounds is None
        or not state.search_enabled
        or state.prologue_active
        or not dense_aligned_n_sixteen_bit(dense.input_dtype)
        or dense.output_dtype not in (torch.float16, torch.bfloat16)
        or dense.has_2d_aux
        or dense.output_count > 1
        or not dense.rhs_k_major
        # (``one_cta_aligned_n_plan``: rank-2 GEMMs only)
        or dense.batch is not None
        or _preferred_persistent_pid_type(state) is None
        or not _tcgen05_mma_impl_allowed()
    ):
        return None
    m = dense.shape[0]
    low, high = bounds[0]
    block_m = ONE_CTA_ALIGNED_N_BLOCK_MS[0]
    return block_m if m == block_m and low <= block_m <= high else None


def _one_cta_aligned_n_widths(state: CuteTcgen05Config) -> tuple[int, ...]:
    """The single-CTA aligned-N widths the search samples, best first: those
    whose grid the wave-quantized stream cost ranks ahead of every
    power-of-two one-CTA width (``one_cta_aligned_n_widths``) and that the
    plan proves at a K packet the search keeps."""
    block_m = _one_cta_aligned_n_block_m(state)
    dense = state.dense_gemm_facts
    if block_m is None or dense is None:
        return ()
    m, n, _k = dense.shape
    return tuple(
        width
        for width in one_cta_aligned_n_widths(
            m, n, block_m=block_m, sm_count=state.device_sm_count
        )
        if any(True for _ in _one_cta_aligned_n_proved_plans(state, width))
    )


def _one_cta_aligned_n_proved_plans(
    state: CuteTcgen05Config, width: int
) -> Iterator[tuple[dict[str, Any], DenseAlignedNPlan]]:
    """Seed values proved for one single-CTA aligned width, the deep ring
    first: each K packet that tiles K whole (64, then 128), on the normal
    store (the TMA store of whole tiles; a 64-row tile over a partial last
    N tile stores through the registers either way)."""
    block_m = _one_cta_aligned_n_block_m(state)
    dense = state.dense_gemm_facts
    pid = _preferred_persistent_pid_type(state)
    if block_m is None or dense is None or pid is None:
        return
    k = dense.shape[2]
    for bk in ONE_CTA_ALIGNED_N_BLOCK_KS:
        if k % bk:
            continue
        values: dict[str, Any] = {
            **_one_cta_aligned_n_surface(state),
            TILE_N_KEY: width,
            "block_sizes": _matmul_seed_block_sizes(
                state, bm=block_m, bn=carrier_n(width), bk=bk
            ),
            "pid_type": pid,
            "tcgen05_c_stages": 2,
        }
        plan = _dense_aligned_n_plan(state, values)
        if plan is not None:
            yield values, plan


def _drop_inactive_direct_entry_controls(
    state: CuteTcgen05Config, config: dict[str, object]
) -> None:
    """Remove the two direct-entry controls where the search schema does
    not carry them.  ``optional_fragments`` adds them exactly when the
    direct-entry seed is eligible; asking it directly would recurse
    through the aligned-N width fragment into the seeds."""
    if not seeds.full_tile_direct_entry_seed_eligible(state):
        config.pop(TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY, None)
        config.pop(TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY, None)


def _dense_aligned_n_sixteen_bit(state: CuteTcgen05Config) -> bool:
    """Whether the aligned-N family runs the 16-bit paired instructions."""
    facts = state.dense_gemm_facts
    return facts is not None and dense_aligned_n_sixteen_bit(facts.input_dtype)


def _dense_aligned_n_width_plans(
    state: CuteTcgen05Config, width: int, *, search: bool = False
) -> Iterator[tuple[dict[str, Any], DenseAlignedNPlan]]:
    """Normal-store seed values (in seed order) proved for one physical N.

    The seeds (and the autotune-off default that picks among them) keep the
    16-bit pair's widths that stage whole 16-row groups of B per CTA
    (multiples of 32), and take a width with a partial last N tile only where
    its wave fill pays for the clipped columns by
    ``TCGEN05_ALIGNED_N_CLIPPED_MIN_GAIN``. The search (``search=True``),
    which measures its samples, also tries the widths in between (144, 176:
    nvjet's 2-CTA tiles on GB300), every clipped width the model ranks ahead
    of the references (``TCGEN05_ALIGNED_N_CLIPPED_SEARCH_MIN_GAIN``), and
    the rounded-up width of a single-tile odd-16 N
    (``_dense_aligned_n_odd16_roundup``).
    """
    facts = state.dense_gemm_facts
    if not (search or _dense_aligned_n_seedable(state, width)):
        return
    if (
        facts is not None
        and facts.shape[1] % width
        and width not in _dense_aligned_n_clipped_widths(state, search=search)
        and not (search and width == _dense_aligned_n_odd16_roundup(state))
    ):
        return
    yield from _dense_aligned_n_proved_plans(state, width)
    if (
        search
        and _dense_aligned_n_fp8_general_pair256(state)
        and any(
            ranked == width
            for _cost, ranked in _dense_aligned_n_clipped_ranking(
                state, TCGEN05_TWO_CTA_BLOCK_M, search=True
            )
        )
    ):
        yield from _dense_aligned_n_proved_plans(
            state, width, block_m=TCGEN05_TWO_CTA_BLOCK_M
        )
    m_pair = 2 * TCGEN05_TWO_CTA_BLOCK_M
    if (
        search
        and m_pair in _dense_aligned_n_block_ms(state)
        and any(
            ranked == width
            for _cost, ranked in _dense_aligned_n_clipped_ranking(
                state, m_pair, search=True
            )
        )
    ):
        # The clipped widths the M-paired tile ranks ahead of its references
        # are the search's too, also where only that tile proves them (an
        # N-major B's 32-byte swizzle atoms, ``_dense_aligned_n_proved_plans``).
        yield from _dense_aligned_n_proved_plans(state, width, block_m=m_pair)


def _dense_aligned_n_seedable(state: CuteTcgen05Config, width: int) -> bool:
    """Whether a physical width may be seeded: the 16-bit pair seeds the
    widths that stage whole 16-row groups of B per CTA (multiples of 32)."""
    return width % 32 == 0 or not _dense_aligned_n_sixteen_bit(state)


def _dense_aligned_n_odd16_roundup(state: CuteTcgen05Config) -> int | None:
    """The next multiple of 32 above a single-tile odd-16 N width, when it is
    an aligned-N width the family proves: a plain row-major 16-bit rank-2
    GEMM whose N fits in one pair tile (64 < N < 256) and is divisible by
    neither 32 nor 48 (80, 176, 208 -> 96, 192, 224; 144 and 240 already get
    (128, 48) subtiles on 256-row pairs, and 144 -> 160 on 128-row pairs was
    not measured).

    At N = 176 (11 x 16), the exact-fit width forces CuTe's epilogue tile
    down to 16-column TMA subtiles (11 subtiles per tile), whereas rounding up
    to 192 (3 x 64) widens the subtiles to (128, 64) on 256-row pairs and
    (64, 64) on 128-row pairs (3 subtiles each), with the pair's TMA store
    clipping the 16 extra columns (``cute_mma``'s
    ``tcgen05_use_output_edge_tma_store_for_full_tiles``). GB300, bf16
    39200x176x192 (CUDA graphs over rotating inputs, burst / sustained,
    QuACK 7.27 / 6.65 us): 256x176 c2 ab8 7.59 / 7.07, 128x176 c2 ab8
    9.13 / 8.60, 128x192 c4 ab9 6.80 / 6.23 us.
    """
    dense = state.dense_gemm_facts
    if (
        dense is None
        or not _dense_aligned_n_sixteen_bit(state)
        or not dense.plain_epilogue
        or dense.batch is not None
        or dense.output_column_major
    ):
        return None
    n = dense.shape[1]
    if not (64 < n < TCGEN05_TWO_CTA_BLOCK_N and n % 32 == 16 and n % 48 != 0):
        return None
    rounded = n + 16
    if rounded not in ALIGNED_N_CHOICES:
        return None
    if not _dense_aligned_n_proved(state, rounded):
        return None
    return rounded


def _dense_aligned_n_proved_plans(
    state: CuteTcgen05Config,
    width: int,
    *,
    block_m: int | None = None,
    c_stages: int = 2,
) -> Iterator[tuple[dict[str, Any], DenseAlignedNPlan]]:
    """``_dense_aligned_n_width_plans`` without the clipped-width choice, on
    the family's default pair M or ``block_m``."""
    facts = state.dense_gemm_facts
    if block_m is None:
        block_m = _dense_aligned_n_block_m(state)
    sixteen_bit = _dense_aligned_n_sixteen_bit(state)
    fp8_pair256 = (
        facts is not None
        and dense_aligned_n_fp8_general_pair256(
            facts.input_dtype, extended_epilogue=facts.extended_epilogue
        )
        and block_m == TCGEN05_TWO_CTA_BLOCK_M
    )
    pair256_clipped_ok = sixteen_bit or fp8_pair256
    if (
        not state.search_enabled
        or facts is None
        or block_m is None
        # (an N-major B: whole 64-byte swizzle atoms per CTA half row, but
        # for the M-paired tile, whose two MMAs read each B stage; bf16
        # 512x30528x32768 with a [K, N] row-major b, of cuBLAS at the power
        # cap: 512x224, 32-byte atoms, 0.989-1.008 against 512x256, 128-byte
        # atoms, 0.973-0.983)
        or (
            not facts.rhs_k_major
            and block_m != 2 * TCGEN05_TWO_CTA_BLOCK_M
            and not dense_aligned_n_mn_b_width(width, facts.input_dtype.itemsize)
        )
        # dense_aligned_n_plan needs a physical width that divides N and
        # pair-M tiles that divide M (the 16-bit pair and FP8 256-row pair:
        # their TMA stores clip a partial last N tile, and 16-bit clips a
        # partial last M tile over whole K tiles); skip widths that cannot
        # qualify.
        or (
            facts.shape[0] % block_m
            and not (
                sixteen_bit
                and facts.shape[2] % DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K == 0
            )
        )
        or (facts.shape[1] % width and not pair256_clipped_ok)
        or not _tcgen05_mma_impl_allowed()
    ):
        return
    pid = _preferred_persistent_pid_type(state)
    if pid is None:
        return
    # The 16-bit pair's short-K families want the deep 64-wide ring with
    # both accumulators: one seed per width (plus an ``epi_tma`` twin when
    # exact-shape 2-D auxiliary operands can be bulk-staged in SMEM).
    aux_modes: tuple[str, ...] = (TCGEN05_AUX_LOAD_MODE_SIMT,)
    if (
        sixteen_bit
        and not facts.plain_epilogue
        and block_m in (TCGEN05_TWO_CTA_BLOCK_M, 2 * TCGEN05_TWO_CTA_BLOCK_M)
        and (
            state.exact_aux_tma_provable
            or (block_m == TCGEN05_TWO_CTA_BLOCK_M and column_major_epi_tma(state))
        )
        and state.pipeline_smem_facts is not None
        and bool(state.pipeline_smem_facts.ring_aux_itemsizes)
    ):
        aux_modes = (TCGEN05_AUX_LOAD_MODE_SIMT, TCGEN05_AUX_LOAD_MODE_EPI_TMA)
    bks = (
        (DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K,)
        if sixteen_bit
        else ((128,) if fp8_pair256 else (64, 128))
    )
    acc_choices = (2,) if pair256_clipped_ok else (2, 1)
    for bk in bks:
        for acc_stages in acc_choices:
            for aux_mode in aux_modes:
                values: dict[str, Any] = {
                    **_dense_aligned_n_surface(state, acc_stages=acc_stages),
                    TILE_N_KEY: width,
                    "block_sizes": _matmul_seed_block_sizes(
                        state, bm=block_m, bn=carrier_n(width), bk=bk
                    ),
                    "pid_type": pid,
                    "tcgen05_c_stages": c_stages,
                }
                if aux_mode != TCGEN05_AUX_LOAD_MODE_SIMT:
                    values[TCGEN05_AUX_LOAD_MODE_CONFIG_KEY] = aux_mode
                if facts.output_count > 1:
                    values["tcgen05_epilogue_fanout"] = "shared"
                if facts.batch is not None:
                    # A matrix's tiles run together, sharing its narrow
                    # operand's slab in L2 (``batched_pair_tile_wave_cost``).
                    values[TCGEN05_BATCH_RASTER_CONFIG_KEY] = (
                        TCGEN05_BATCH_RASTER_SLOWEST
                    )
                plan = _dense_aligned_n_plan(state, values)
                if plan is not None:
                    yield values, plan


def merged_root_edges_uniform(
    shapes: Sequence[tuple[int, int, int]], bm: int, bn: int
) -> bool:
    """Whether the roots of a merged launch (``tcgen05_merge_roots``) all end
    their M axis, and all end their N axis, the same way on a ``bm x bn``
    tile: each axis in a partial tile in every root, or in none.

    Power-of-two merged launches lower every root under the launch's
    combined edge flags so unlike roots still merge; aligned-N widths
    (``tcgen05_tile_n``) still require uniform edges so every root's
    ``dense_aligned_n_plan`` prices the same partial-output row stages.
    """
    return len({(m % bm != 0, n % bn != 0) for m, n, _k in shapes}) <= 1


def _sm_pairs(state: CuteTcgen05Config) -> int:
    """CTA pairs of one wave (B200's 148 SMs without a device count)."""
    return max(1, (state.device_sm_count or 148) // 2)


def _dense_aligned_n_clipped_widths(
    state: CuteTcgen05Config, *, search: bool = False
) -> frozenset[int]:
    """The physical widths with a partial last N tile that beat every
    reference width in wave-quantized pair-tile time: the power-of-two pair
    widths the N bounds admit (the ordinary tiles, clipped or not) and the
    aligned widths that divide N. The seeds (``search=False``) compare only
    the widths they may take (``_dense_aligned_n_seedable``) and take a
    clipped width from a ``TCGEN05_ALIGNED_N_CLIPPED_MIN_GAIN`` lead; the
    search compares every proved width and samples any lead
    (``TCGEN05_ALIGNED_N_CLIPPED_SEARCH_MIN_GAIN``). Computed once per problem
    and side (normalization asks for the widths on every fragment pass).

    A pair tile's time is ``_dense_aligned_n_wave_cost``'s
    (``pair_tile_wave_cost``'s for a rank-2 GEMM).
    3072x1024x6272 bf16 -> fp32 (C4_15) on 74 SM pairs: one wave of 72
    256x192 pairs against one of 48 256x256, 22% less (measured 36.4 ->
    33.9 us between the seeds); 256x224 12% less by the model but measured
    13% more, so the margin is wide. Small problems keep the narrow
    power-of-two pairs (1024x1024x512: 256x64 pairs measured 2.8 us
    against 3.5 us for the clipped 96).

    The seeds price the family's default pair M; the search, which keeps a
    sampled pair M the family runs (``_dense_aligned_n_block_ms``), takes
    the widths each of them ranks ahead of its own references. The
    transposed bf16 1000x1024x2048 (out.T 1024 x 1000) clips its last N tile
    at every width: on the 256-row pair none beats 64 pairs of 256x64, on
    the 128-row pair 72 pairs of 128x112 beat 64 of 128x128 (cuBLAS's
    swapped tile; 0.96 of cuBLAS against 0.94 as written, GB300).
    """
    facts = state.dense_gemm_facts
    bounds = _dense_aligned_n_bounds(state)
    default_block_m = _dense_aligned_n_block_m(state)
    fp8_pair256_search = search and _dense_aligned_n_fp8_general_pair256(state)
    if (
        facts is None
        or bounds is None
        or default_block_m is None
        # FP8 M128 takes whole N tiles only; FP8 M256 clipped search is
        # admitted separately (``dense_aligned_n_plan``).
        or (not _dense_aligned_n_sixteen_bit(state) and not fp8_pair256_search)
    ):
        return frozenset()
    # everything the proofs below read
    key = (
        facts,
        state.device_sm_count,
        bounds,
        tuple(state.allowed_pid_types),
        state.search_enabled,
        _tcgen05_mma_impl_allowed(),
    )
    cached = state._dense_aligned_n_clipped_cache.get(search)
    if cached is not None and cached[0] == key:
        return cached[1]
    rank_block_ms = (
        (TCGEN05_TWO_CTA_BLOCK_M,)
        if fp8_pair256_search and not _dense_aligned_n_sixteen_bit(state)
        else (_dense_aligned_n_block_ms(state) if search else (default_block_m,))
    )
    widths = frozenset(
        width
        for block_m in rank_block_ms
        for _cost, width in _dense_aligned_n_clipped_ranking(
            state, block_m, search=search
        )
    )
    state._dense_aligned_n_clipped_cache[search] = (key, widths)
    return widths


def _dense_aligned_n_wave_cost(
    state: CuteTcgen05Config, facts: DenseGemmFacts, width: int, block_m: int
) -> float:
    """The wave-quantized time the aligned-N family's rankings compare a
    ``block_m`` x ``width`` pair tile by: ``pair_tile_wave_cost`` over a
    rank-2 GEMM, ``batched_pair_tile_wave_cost`` over a batch of matrices
    (its tiles stop at each matrix's edges, and a skinny batched product is
    HBM-bound: bf16 32 x [128, 4096] transposed products of K = 4096, where
    one matrix's 26 tiles of 128x160 would price as part of one wave, runs
    832 of them, 10.95 waves on 76 pairs)."""
    m, n, k = facts.shape
    if facts.batch is None:
        return pair_tile_wave_cost(
            m, n, k, width=width, block_m=block_m, sm_pairs=_sm_pairs(state)
        )
    return batched_pair_tile_wave_cost(
        facts.batch, m, n, k, width=width, block_m=block_m, sm_pairs=_sm_pairs(state)
    )


def _dense_aligned_n_clipped_ranking(
    state: CuteTcgen05Config, block_m: int, *, search: bool
) -> list[tuple[float, int]]:
    """``(_dense_aligned_n_wave_cost, width)`` of the clipped widths a
    ``block_m``-row pair ranks ahead of every reference
    (``_dense_aligned_n_clipped_widths``), the best first."""
    return _dense_aligned_n_clipped_lead(state, block_m, search=search)[0]


def _dense_aligned_n_clipped_lead(
    state: CuteTcgen05Config, block_m: int, *, search: bool
) -> tuple[list[tuple[float, int]], float]:
    """``_dense_aligned_n_clipped_ranking`` and the least cost of its
    references (``inf`` where it has none): the power-of-two pair widths the
    N bounds admit and the proved aligned widths that divide N."""
    facts = state.dense_gemm_facts
    bounds = _dense_aligned_n_bounds(state)
    if facts is None or bounds is None:
        return [], math.inf
    min_gain = (
        TCGEN05_ALIGNED_N_CLIPPED_SEARCH_MIN_GAIN
        if search
        else TCGEN05_ALIGNED_N_CLIPPED_MIN_GAIN
    )
    n = facts.shape[1]
    low, high = bounds[1]

    def cost(width: int) -> float:
        return _dense_aligned_n_wave_cost(state, facts, width, block_m)

    references = [w for w in (64, 128, TCGEN05_TWO_CTA_BLOCK_N) if low <= w <= high]
    candidates = [
        width
        for width in ALIGNED_N_CHOICES
        if (search or _dense_aligned_n_seedable(state, width))
        and _dense_aligned_n_proved(state, width, block_m=block_m)
    ]
    references.extend(width for width in candidates if n % width == 0)
    if not references:
        return [], math.inf
    reference = min(map(cost, references))
    limit = (1.0 - min_gain) * reference
    # (on a tie the wider width, fewer tiles: the HBM-bound batched tiles of
    # 80 and 160 columns price alike over 22 and 11 waves)
    ranking = sorted(
        (
            (cost(width), width)
            for width in candidates
            if n % width and cost(width) <= limit
        ),
        key=lambda ranked: (ranked[0], -ranked[1]),
    )
    return ranking, reference


def batched_aligned_n_lead(state: CuteTcgen05Config) -> tuple[int, float] | None:
    """``(width, gain)``: the clipped aligned width a batched 16-bit GEMM's
    family ranks first on its default pair M (``batched_pair_tile_wave_cost``)
    among the tiles its default takes (``batched_aligned_n_default_tile``),
    and how much faster the model prices it than every reference width
    (``_dense_aligned_n_clipped_lead``), or None where no such width leads
    them or the GEMM is not batched."""
    dense = state.dense_gemm_facts
    block_m = _dense_aligned_n_block_m(state)
    if (
        dense is None
        or dense.batch is None
        or block_m is None
        or not _dense_aligned_n_sixteen_bit(state)
    ):
        return None
    ranking, reference = _dense_aligned_n_clipped_lead(state, block_m, search=True)
    m, n, k = dense.shape
    for cost, width in ranking:
        if batched_aligned_n_default_tile(m, n, k, width=width, block_m=block_m):
            return width, reference / cost
    return None


def _dense_aligned_n_skipped_whole_ranking(
    state: CuteTcgen05Config, block_m: int
) -> list[tuple[float, int]]:
    """``(_dense_aligned_n_wave_cost, width)`` of the widths that tile N whole but
    that the seeds skip (``_dense_aligned_n_seedable``: the 16-bit pair's
    odd multiples of 16), which a ``block_m``-row pair ranks ahead of every
    width the seeds may take, the best first.

    A width past N leaves every tile a fringe tile, which stores through
    the predicated SIMT epilogue instead of the TMA box, so the seeds' own
    best width there is the slowest the search can sample. bf16
    131072x144x288 seeds the clipped 160 (512 tiles of 256x160 over a
    144-column output), and 144, the one width that tiles N whole, only the
    search samples:

        tcgen05_simt_atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), cutlass.BFloat16, num_bits_per_copy=tcgen05_num_bits, ...)
        # (160 wide: one predicated 16-bit store per element; 144 wide: the
        # (128, 48) subtiles' TMA stores)

    GB300, of cuBLAS: 0.11 at 160 columns, 1.01-1.02 at 144."""
    facts = state.dense_gemm_facts
    bounds = _dense_aligned_n_bounds(state)
    if facts is None or bounds is None:
        return []
    n = facts.shape[1]
    low, high = bounds[1]

    def cost(width: int) -> float:
        return _dense_aligned_n_wave_cost(state, facts, width, block_m)

    seedable = [
        width
        for width in ALIGNED_N_CHOICES
        if _dense_aligned_n_seedable(state, width)
        and _dense_aligned_n_proved(state, width, block_m=block_m)
    ]
    references = [
        *(w for w in (64, 128, TCGEN05_TWO_CTA_BLOCK_N) if low <= w <= high),
        *seedable,
    ]
    if not references:
        return []
    limit = min(map(cost, references))
    return sorted(
        (cost(width), width)
        for width in ALIGNED_N_CHOICES
        if n % width == 0
        and not _dense_aligned_n_seedable(state, width)
        and cost(width) < limit
        and _dense_aligned_n_proved(state, width, block_m=block_m)
    )


def _dense_aligned_n_proved(
    state: CuteTcgen05Config, width: int, *, block_m: int | None = None
) -> bool:
    """Whether one physical width has a proved seed, clipped or not (on the
    default pair M or ``block_m``)."""
    return (
        next(_dense_aligned_n_proved_plans(state, width, block_m=block_m), None)
        is not None
    )


def _dense_aligned_n_widths(state: CuteTcgen05Config) -> tuple[int, ...]:
    """Physical widths the search samples, in seed order: every seeded width
    (``_dense_aligned_n_width_plans``) and the search's own
    (``search=True``: the 16-multiples, the clipped widths the model ranks
    ahead of every proved width, and ``_dense_aligned_n_odd16_roundup``), and
    the single-CTA tile's (``_one_cta_aligned_n_widths``)."""
    one_cta = _one_cta_aligned_n_widths(state)
    return tuple(
        width
        for width in ONE_CTA_ALIGNED_N_CHOICES
        if width in one_cta
        or (
            width in ALIGNED_N_CHOICES
            and (
                next(_dense_aligned_n_width_plans(state, width, search=True), None)
                is not None
                or next(_dense_aligned_n_width_plans(state, width), None) is not None
            )
        )
    )


def _swapped_m_paired_one_wave_admissible(
    m: int, n: int, k: int, *, sm_pairs: int
) -> bool:
    """Whether swapping an unbatched 16-bit GEMM unlocks a 1-wave M-paired
    ``512xN`` 4x1 B-multicast cluster (even 512-row M' tiles, whole K) while
    the as-written 256x256 grid exceeds one wave and M is not divisible by 512.

    Example: bf16 1000x5120x2880 on GB300 (76 SM pairs) or B200 (74 SM pairs):
    as-written 256x256 runs 4x20 = 80 pairs (> 1 wave) and M=1000 cannot M-pair
    without M-edge waste, whereas swapped 512x144 runs 10x7 = 70 pairs (35 4x1
    clusters, 1 wave, 0% M' waste, 0.8% N' pad).
    """
    pair_bm = 2 * TCGEN05_TWO_CTA_BLOCK_M
    if (
        sm_pairs <= 0
        or n < 2 * pair_bm
        or n % pair_bm != 0
        or (n // pair_bm) % 2 != 0
        or m % pair_bm == 0
        or k % DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K != 0
        or k // DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K <= TCGEN05_PAIR_TILE_FIXED_KBLOCKS
    ):
        return False
    as_written_256 = -(-m // TCGEN05_TWO_CTA_BLOCK_M) * -(-n // TCGEN05_TWO_CTA_BLOCK_N)
    if as_written_256 <= sm_pairs:
        return False
    m_pair_tiles = n // pair_bm
    return any(
        m_pair_tiles * -(-m // width) <= sm_pairs
        for width in ALIGNED_N_CHOICES
        if width <= m
    )


def register_swapped_dense_gemm_facts(
    state: CuteTcgen05Config,
    gemm: NativeGemm | None,
    graphs: Sequence[GraphInfo],
) -> None:
    """Register the optional ``tcgen05_swap_ab=True`` dense-GEMM facts when
    ``gemm`` is an unbatched plain or pointwise/single-rowvec-aux rank-2 16-bit
    GEMM with K-major A and either N-major or K-major B whose transposed
    orientation beats the as-written pair-tile wave model (or unlocks a 1-wave
    M-paired ``512xN`` 4x1 cluster).

    Always resets prior state first so repeated fact registration cannot retain
    stale swapped facts."""
    from ..cute_mma import _tcgen05_swap_ab_pair_admissible
    from ..dense_gemm import DenseGemmFacts
    from ..dense_gemm import is_swapped_pointwise_or_rowvec_epilogue

    if not state.dense_swap_ab_eligible:
        state.swap_ab_option_node = None
    state.swapped_dense_gemm_facts = None
    state._swapped_dense_aligned_n_widths_cache = None
    dense = state.dense_gemm_facts
    if (
        state.swap_ab
        or gemm is None
        or gemm.node is None
        or not gemm.transposed_output_ring
        or dense is None
        or dense.batch is not None
        or dense.output_column_major
        or dense.exchange_bytes != 0
        or bool(dense.row_reduction_partials)
    ):
        return
    is_swapped_colvec_bias = (
        not dense.plain_epilogue
        and is_swapped_pointwise_or_rowvec_epilogue(gemm.chain, dense.shape)
    )
    if not (dense.plain_epilogue or is_swapped_colvec_bias):
        return
    m, n, k = dense.shape
    bounds = _dense_aligned_n_bounds(state)
    sm_pairs = _sm_pairs(state)
    if (
        bounds is None
        or not (bounds[1][0] <= TCGEN05_TWO_CTA_BLOCK_M <= bounds[1][1])
        or not (bounds[0][0] <= TCGEN05_TWO_CTA_BLOCK_N <= bounds[0][1])
        or not (bounds[2][0] <= DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K <= bounds[2][1])
        or not _tcgen05_swap_ab_pair_admissible(gemm.candidate, gemm.node, graphs)
        or not (
            transposed_pair_tile_orientation(
                m, n, k, sm_pairs=sm_pairs, b_n_major=not dense.rhs_k_major
            ).transposes
            or _swapped_m_paired_one_wave_admissible(m, n, k, sm_pairs=sm_pairs)
        )
    ):
        return
    m_id, n_id, k_id = dense.block_ids
    state.swap_ab_option_node = gemm.node.name
    state.swapped_dense_gemm_facts = DenseGemmFacts(
        (n_id, m_id, k_id),
        (n, m, k),
        dense.input_dtype,
        dense.capacity_bytes,
        output_dtype=dense.output_dtype,
        output_column_major=True,
        plain_epilogue=dense.plain_epilogue,
        additive_aux=dense.additive_aux,
        swapped_colvec_bias=is_swapped_colvec_bias,
        pointwise_steps=dense.pointwise_steps,
        rhs_k_major=True,
    )


def _swapped_dense_aligned_n_m_paired(state: CuteTcgen05Config) -> bool:
    """Whether ``tcgen05_swap_ab=True`` admits the M-paired tile (swapped
    ``block_m=512``, mapped onto program N) for
    ``state.swapped_dense_gemm_facts`` (plain or ``swapped_colvec_bias``):
    two-CTA cluster search is active and not one-wave-only, swapped M is
    divisible by 512, and either swapped 512x256 outnumbers one wave
    (``m_pair_grid_outnumbers_pairs``) or an aligned width fits one wave via
    ``_m_pair_aligned_n_one_wave_fits(..., require_n_edge=False)`` (down to
    ``TCGEN05_SWAPPED_M_PAIR_4X1_ONE_WAVE_MIN_WIDTH`` (144) when the 512-row
    M' tile count is even so 4x1 B-multicast + hybrid 32+16 applies, else
    ``TCGEN05_M_PAIR_ONE_WAVE_MIN_WIDTH`` (192))."""
    dense = state.swapped_dense_gemm_facts
    constraints = state.cluster_m2_search_constraints
    if (
        dense is None
        or (state.aux_kernel_detected and not dense.swapped_colvec_bias)
        or dense.batch is not None
        or constraints is None
        or constraints.one_wave_only
    ):
        return False
    m, n, _k = dense.shape
    pair_bm = 2 * TCGEN05_TWO_CTA_BLOCK_M
    if m % pair_bm != 0 or n <= 0:
        return False
    min_width = (
        TCGEN05_SWAPPED_M_PAIR_4X1_ONE_WAVE_MIN_WIDTH
        if (m // pair_bm) % 2 == 0
        else TCGEN05_M_PAIR_ONE_WAVE_MIN_WIDTH
    )
    return m_pair_grid_outnumbers_pairs(state, m, n) or _m_pair_aligned_n_one_wave_fits(
        state, m, n, require_n_edge=False, min_width=min_width
    )


def _swapped_dense_aligned_n_block_ms(state: CuteTcgen05Config) -> tuple[int, ...]:
    """Pair Ms admitted for ``tcgen05_swap_ab=True`` inside the swapped M
    bounds (program N bounds, including 512-row M-paired tiles when
    ``_swapped_dense_aligned_n_m_paired`` holds), default 256 first."""
    dense = state.swapped_dense_gemm_facts
    bounds = _dense_aligned_n_bounds(state)
    if dense is None or bounds is None:
        return ()
    low, high = bounds[1]
    return tuple(
        bm
        for bm in dense_aligned_n_block_ms(
            dense.input_dtype,
            n=dense.shape[1],
            output_column_major=dense.output_column_major,
            plain_epilogue=dense.plain_epilogue,
            m_paired=_swapped_dense_aligned_n_m_paired(state),
        )
        if low <= bm <= high
    )


def _swapped_dense_aligned_n_proved_plans(
    state: CuteTcgen05Config,
    width: int,
    *,
    block_m: int = TCGEN05_TWO_CTA_BLOCK_M,
) -> Iterator[tuple[dict[str, Any], DenseAlignedNPlan]]:
    """Proved ``tcgen05_swap_ab=True`` aligned-N pair plans for one physical
    width on ``state.swapped_dense_gemm_facts``."""
    dense = state.swapped_dense_gemm_facts
    pid = _preferred_persistent_pid_type(state)
    if (
        not state.search_enabled
        or dense is None
        or pid is None
        or not _tcgen05_mma_impl_allowed()
        or (
            dense.shape[0] % block_m
            and dense.shape[2] % DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K != 0
        )
    ):
        return
    # Swapped block_sizes: program M (= MMA N) carries carrier_n(width),
    # program N (= MMA M) carries block_m.
    values: dict[str, Any] = {
        **_dense_aligned_n_surface(state, acc_stages=2),
        SWAP_AB_KEY: True,
        TILE_N_KEY: width,
        "block_sizes": _matmul_seed_block_sizes(
            state,
            bm=carrier_n(width),
            bn=block_m,
            bk=DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K,
        ),
        "pid_type": pid,
        "tcgen05_c_stages": 2,
    }
    plan = _dense_aligned_n_plan(state, values)
    if plan is not None:
        yield values, plan


def _swapped_dense_aligned_n_ranked_widths(
    state: CuteTcgen05Config, block_m: int
) -> list[tuple[float, int]]:
    """Ranked ``(wave_cost, width)`` of swapped aligned-N widths (whole or
    clipped) beating the swapped power-of-two pair references."""
    dense = state.swapped_dense_gemm_facts
    bounds = _dense_aligned_n_bounds(state)
    if dense is None or bounds is None:
        return []
    m, n, k = dense.shape
    low, high = bounds[0]
    references = [w for w in (64, 128, TCGEN05_TWO_CTA_BLOCK_N) if low <= w <= high]
    candidates = [
        width
        for width in ALIGNED_N_CHOICES
        if next(
            _swapped_dense_aligned_n_proved_plans(state, width, block_m=block_m), None
        )
        is not None
    ]
    if not references or not candidates:
        return []

    def cost(width: int) -> float:
        return pair_tile_wave_cost(
            m, n, k, width=width, block_m=block_m, sm_pairs=_sm_pairs(state)
        )

    whole_refs = [width for width in candidates if n % width == 0]
    ref_cost = min(map(cost, (*references, *whole_refs)))
    limit = (1.0 - TCGEN05_ALIGNED_N_CLIPPED_SEARCH_MIN_GAIN) * ref_cost
    picked = [
        (cost(width), width)
        for width in candidates
        if n % width == 0 or cost(width) <= limit
    ]
    return sorted(picked, key=lambda item: (item[0], -item[1]))


def _swapped_dense_aligned_n_n_paired_one_wave_widths(
    state: CuteTcgen05Config,
) -> tuple[int, ...]:
    """One-wave N-paired aligned-N widths (``N_PAIRED_ALIGNED_N_CHOICES``,
    e.g. ``352 = 2 x 176``) on ``state.swapped_dense_gemm_facts``: plain
    16-bit K-major-B swapped GEMMs whose whole 256-row M' tiles exceed one
    wave at ``256x256`` but fit within one wave at ``256 x width`` filling at
    least 7/8 of ``_sm_pairs`` with at most 1/16 N'-padding and both subtiles
    starting inside N' (``N' % width == 0 or N' % width > width // 2``).

    On GB300 bf16 ``1000x6144x4096`` (swapped ``6144x1000x4096``, 76 SM
    pairs): ``256x256`` takes 96 pairs (> 1 wave), while N-paired ``256x352``
    (``2x176``, ``ab=5``) runs 24x3 = 72 pairs (94.7% of 1 wave, 5.3% pad)
    reading the 50 MB weight matrix 3x instead of 4x."""
    from . import repair

    dense = state.swapped_dense_gemm_facts
    sm_pairs = _sm_pairs(state)
    if (
        dense is None
        or not dense.plain_epilogue
        or not dense.rhs_k_major
        or dense.batch is not None
        or not dense_aligned_n_sixteen_bit(dense.input_dtype)
        or sm_pairs <= 0
    ):
        return ()
    m, n, k = dense.shape
    if (
        m % TCGEN05_TWO_CTA_BLOCK_M != 0
        or k % DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K != 0
        or n <= 0
        or n % TCGEN05_TWO_CTA_BLOCK_N == 0
    ):
        return ()
    m_tiles = m // TCGEN05_TWO_CTA_BLOCK_M
    if m_tiles * -(-n // TCGEN05_TWO_CTA_BLOCK_N) <= sm_pairs:
        return ()
    candidates: list[tuple[float, int]] = []
    for width in N_PAIRED_ALIGNED_N_CHOICES:
        sub_w = width // 2
        if n <= sub_w or (n % width != 0 and n % width <= sub_w):
            continue
        n_tiles = -(-n // width)
        tiles = m_tiles * n_tiles
        padded = n_tiles * width
        if (
            tiles <= sm_pairs
            and tiles * TCGEN05_M_PAIR_ONE_WAVE_MIN_FILL_DEN
            >= sm_pairs * TCGEN05_M_PAIR_ONE_WAVE_MIN_FILL_NUM
            and padded - n <= padded * repair.TCGEN05_M_PAIR_N_EDGE_MAX_PAD_FRACTION
        ):
            candidates.append(((padded - n) / padded, width))
    candidates.sort()
    return tuple(width for _pad, width in candidates)


def _swapped_dense_aligned_n_widths(state: CuteTcgen05Config) -> tuple[int, ...]:
    """Aligned physical widths admitted for ``tcgen05_swap_ab=True``, cached
    on the facts, bounds, and device properties."""
    dense = state.swapped_dense_gemm_facts
    bounds = _dense_aligned_n_bounds(state)
    if dense is None or bounds is None:
        return ()
    key = (
        dense,
        state.device_sm_count,
        bounds,
        tuple(state.allowed_pid_types),
        state.search_enabled,
        _tcgen05_mma_impl_allowed(),
    )
    cached = state._swapped_dense_aligned_n_widths_cache
    if cached is not None and cached[0] == key:
        return cached[1]
    widths: list[int] = []
    for block_m in _swapped_dense_aligned_n_block_ms(state):
        for _cost, width in _swapped_dense_aligned_n_ranked_widths(state, block_m):
            if width not in widths:
                widths.append(width)
    for width in _swapped_dense_aligned_n_n_paired_one_wave_widths(state):
        if (
            next(
                _swapped_dense_aligned_n_proved_plans(
                    state, width, block_m=TCGEN05_TWO_CTA_BLOCK_M
                ),
                None,
            )
            is not None
            and width not in widths
        ):
            widths.append(width)
    result = tuple(widths)
    state._swapped_dense_aligned_n_widths_cache = (key, result)
    return result


def project_dense_aligned_n_codegen(state: CuteTcgen05Config, config: Config) -> Config:
    if config.get(TILE_N_KEY, 0) == 0:
        return config
    if state.render_region is None and state.materialized_matmul_block_ids:
        # Independent roots: each GEMM launch projects its own tile when
        # ``materialized_fission_codegen`` renders it (``render_region``).
        return config
    plan = _dense_aligned_n_plan(state, config.config)
    if plan is None:
        raise InvalidConfig("physical N projection lacks its typed dense plan")
    if state.render_region is None:
        specs = _matmul_axis_specs(state)
        if specs is not None and config.get(SWAP_AB_KEY) is True:
            specs = (specs[1], specs[0], specs[2])
    else:
        # (a GEMM launch of independent roots: its own block indices)
        view = _matmul_config_view(state, config.config, region=state.render_region)
        specs = (
            None
            if view is None
            else ((view[1], None), (view[2], None), (view[3], None))
        )
    assert specs is not None
    blocks = list(config.block_sizes)
    for axis_pos, ((index, fixed), value) in enumerate(
        zip(specs, plan.physical_tile, strict=True)
    ):
        if index is not None:
            blocks[index] = value
        else:
            effective_fixed = (
                _widened_fixed_tile(state, config.config, axis_pos, fixed)
                if isinstance(fixed, int)
                else fixed
            )
            if effective_fixed != value:
                raise InvalidConfig(
                    f"physical N projection tile {plan.physical_tile} conflicts with "
                    f"pinned block size {effective_fixed}"
                )
    return Config.from_dict(config.config | {"block_sizes": blocks})


def get_grouped_prefix_adaptive_n_profile(
    state: CuteTcgen05Config, config: Mapping[str, object]
) -> GroupedPrefixAdaptiveNProfile | None:
    source_m = config.get(TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY)
    if type(source_m) is not int:
        return None
    profile = state.grouped_prefix_adaptive_n_profiles.get(source_m)
    if profile is None and source_m == 128:
        # Preserve the existing single-profile interface for M128 callers.
        return state.grouped_prefix_adaptive_n_profile
    return profile


def register_grouped_worklist_smem_facts(
    state: CuteTcgen05Config,
    *,
    group_count: int,
    device_split_sizes: bool,
    output_dtype_bytes: int = 2,
    output_staging: str = TCGEN05_GROUPED_OUTPUT_RING,
) -> None:
    if group_count <= 0:
        raise ValueError("grouped worklist SMEM facts require a positive group count")
    facts = Tcgen05GroupedWorklistSmemFacts(
        group_count, device_split_sizes, output_dtype_bytes, output_staging
    )
    if state.grouped_worklist_smem_facts not in (None, facts):
        raise RuntimeError(
            "conflicting grouped worklist SMEM facts were registered for one ConfigSpec"
        )
    state.grouped_worklist_smem_facts = facts


def _static_full_tiles(
    state: CuteTcgen05Config, *, bm: int, bn: int, bk: int, region: int | None = None
) -> bool:
    """Whole tiles of the compile-time static problem on every axis.

    The config-level form of ``cute_mma._mma_tiles_are_static_full``:
    False (nothing proved) without compile-time static extents.  With
    ``region`` the problem is that GEMM launch of a materialized chain
    (``materialized_matmul_shapes``).
    """
    extents: tuple[object, object, object] | None
    if region is not None:
        extents = (
            state.materialized_matmul_shapes[region]
            if region < len(state.materialized_matmul_shapes)
            else None
        )
    else:
        extents = state.matmul_compile_time_static_extents
    if extents is None:
        return False
    m, n, k = extents
    return (
        isinstance(m, int)
        and isinstance(n, int)
        and isinstance(k, int)
        and m % bm == 0
        and n % bn == 0
        and k % bk == 0
    )


def _config_is_two_cta_mma(
    state: CuteTcgen05Config, config: dict[str, object], *, bm: int, cluster_m: int
) -> bool:
    """Whether ``config`` runs the tcgen05 CTA-pair MMA.

    Mirrors ``cute_mma._tcgen05_use_2cta_instrs``: ``tcgen05_cluster_m=2``
    with the ``bm=256`` pair tile, the fp8 small-grid ``bm=128`` tile, or
    an explicit ``tcgen05_cta_group='two'``. Any other clustered config is
    the clustered single-CTA (CtaGroup.ONE) family.
    """
    if cluster_m not in (2, 4):
        return False
    if config.get(TCGEN05_CTA_GROUP_CONFIG_KEY, "auto") == "two":
        return True
    if bm in (TCGEN05_TWO_CTA_BLOCK_M, 2 * TCGEN05_TWO_CTA_BLOCK_M):
        return True
    if (
        cluster_m == 2
        and bm in (32, 64, TCGEN05_ONE_CTA_MAX_BLOCK_M)
        and config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
        == TCGEN05_GROUPED_MODE_WORKLIST_NM
    ):
        return True
    return (
        cluster_m == 2
        and bm == TCGEN05_TWO_CTA_FP8_SMALL_GRID_BLOCK_M
        and state.matmul_input_dtype == torch.float8_e4m3fn
    )


def radix_store_renders(state: CuteTcgen05Config, config: dict[str, object]) -> bool:
    """Whether ``config``'s tile stores through the product's view/permute
    (``RadixStoreLayout.renders``) over whole k-blocks; True without one."""
    tiles = _matmul_config_tiles(state, config)
    extents = state.matmul_compile_time_static_extents
    if state.matmul_radix_store is None or tiles is None or extents is None:
        return True
    layout, element_bytes = state.matmul_radix_store
    bm, bn, bk = cast("tuple[int, int, int]", tiles)
    overrides = layout_overrides_from_config(config)
    return cast("int", extents[2]) % bk == 0 and layout.renders(
        bm,
        cast("int", config.get(TILE_N_KEY) or bn),
        two_cta=_config_is_two_cta_mma(
            state,
            config,
            bm=bm,
            cluster_m=cast("int", config.get("tcgen05_cluster_m", 1)),
        ),
        element_bytes=element_bytes,
        subtile=(
            overrides.epi_tile_m,
            overrides.epi_tile_n or epi_subtile_n_knob(config),
        ),
    )


PROLOGUE_PERSISTENT_PID_REASON = "operand prologues lower on persistent schedules"


def one_cta_prologue_edges(state: CuteTcgen05Config) -> bool:
    """The transform stays in the input TMA box and has no separate stores, and
    the epilogue stores its tile in place."""
    return (
        state.prologue_active
        and state.matmul_stores_tiles
        and state.prologue_side in ("A", "B")
        and state.prologue_raw_mode == "inplace"
        and not state.prologue_is_batched
        and not state.prologue_paired_k
        and not state.prologue_has_side_store
        and not state.prologue_side_2d_modes
        and not state.a_side_k_reduction
        and not state.swap_ab
        and not state.has_reduction_sink
        and not state.aux_kernel_detected
    )


def one_cta_clips(state: CuteTcgen05Config) -> bool:
    """Whether the persistent program of one CTA takes any tile of the product where TMA
    loads both operands: it fills what a tile has past M, N and K with zeros when it
    loads, and leaves it out when it stores."""
    return (
        state.one_cta_clips
        and state.matmul_stores_tiles
        and not state.prologue_active
        and not state.a_side_k_reduction
        and not state.swap_ab
        and not state.has_reduction_sink
        and not state.has_col_reduction_sink
        and not state.aux_kernel_detected
    )


def prologue_tile_bounds_admit_persistent(state: CuteTcgen05Config) -> bool:
    """Whether static extents and per-axis block bounds admit at least one
    persistent operand-prologue tile supported by
    ``_tcgen05_operand_prologue_planned``."""
    specs = _matmul_axis_specs(state)
    ext = state.matmul_compile_time_static_extents
    mb = state.matmul_block_ids
    if (
        specs is None
        or mb is None
        or ext is None
        or not all(isinstance(v, int) and v > 0 for v in ext)
    ):
        return False
    _m_dim, _n_dim, k_dim = cast("tuple[int, int, int]", ext)

    def _axis_admits(axis: int, candidates: tuple[int, ...]) -> list[int]:
        raw_idx, fixed = specs[axis]
        if raw_idx is None:
            return [fixed] if fixed in candidates else []
        try:
            blk_spec = state.config_spec.block_sizes.block_id_lookup(mb[axis])
        except KeyError:
            return []
        return [v for v in candidates if blk_spec.min_size <= v <= blk_spec.max_size]

    valid_ms = _axis_admits(0, (64, 128, 256))
    if not valid_ms:
        return False
    n_candidates = (64, 128, 256) if valid_ms == [256] else (8, 16, 32, 64, 128, 256)
    if not _axis_admits(1, n_candidates):
        return False
    if state.prologue_fixed_k:
        fixed_bk = specs[2][1]
        return fixed_bk in (64, 128) and (
            state.prologue_raw_mode == "tma_shifted"
            or (isinstance(fixed_bk, int) and k_dim % fixed_bk == 0)
        )
    if state.prologue_paired_k:
        hk = state.prologue_paired_half_k
        return (
            hk in (32, 64)
            and bool(_axis_admits(2, (hk,)))
            and (state.prologue_raw_mode == "tma_shifted" or k_dim % (2 * hk) == 0)
        )
    valid_ks = [
        bk
        for bk in _axis_admits(2, (64, 128))
        if state.prologue_raw_mode == "tma_shifted" or k_dim % bk == 0
    ]
    return bool(valid_ks)


def _tcgen05_min_block_n(state: CuteTcgen05Config) -> int:
    """The narrowest N tile the tcgen05 MMA of one CTA takes for the GEMM's
    operands.

    Mirrors the floor of ``cute_mma._mma_impl_matches_problem_shape``: 16
    for FP8, 32 for TF32 (64 on a pair), 8 for 16-bit operands. A narrower tile, which the
    search admits for a small-N GEMM's scalar fallback (``search_plan``),
    lowers through the SIMT MMA.
    """
    if state.matmul_input_dtype == torch.float8_e4m3fn:
        return 16
    return 32 if state.matmul_input_dtype == torch.float32 else 8


def plain_identity_store(state: CuteTcgen05Config) -> bool:
    """Whether the epilogue converts the accumulator and stores it once, to a
    single row-major 16-bit output, with no chain step (the dense GEMM facts'
    ``plain_epilogue``), broadcast row or auxiliary operand: the store
    lowering's rounds of several subtiles (``store_epilogue``'s
    ``_round_subtile_loop``) take only the plain single-output store with the
    identity epilogue."""
    rowvec_facts = state.rowvec_aux_facts
    dense_facts = state.dense_gemm_facts
    return (
        rowvec_facts is not None
        and rowvec_facts.output_itemsize == 2
        and rowvec_facts.output_count == 1
        and not rowvec_facts.rows
        and not rowvec_facts.exact_aux_itemsizes
        and not state.aux_kernel_detected
        and dense_facts is not None
        and dense_facts.plain_epilogue
        and not dense_facts.output_column_major
        # (a batch's plain store: its 3-D TMA store was not measured in rounds)
        and dense_facts.batch is None
    )


def _plain_narrow_subtile_facts(
    state: CuteTcgen05Config, *, bm: int, bn: int, cluster_m: int
) -> bool:
    """The epilogue facts of ``cute_mma``'s plain narrow-subtile rule.

    A plain 16-bit store on the 192- or 256-wide two-CTA tile (the
    aligned-N family's physical width, or the ordinary 256-wide tile) --
    one output, no broadcast rows, no auxiliary operand (an exact-shape
    one keeps the plan's with-source subtile) -- renders ``(128,
    TCGEN05_PLAIN_NARROW_SUBTILE_N)`` subtiles.  The plan also asks for
    static full tiles (the aligned-N physical tile: whole K tiles, and whole
    N tiles unless ``tcgen05_plain_narrow_subtile_covers_n`` admits a
    partial last one), a row-major output and a TMA-store epilogue; the
    callers that know those facts check them.
    """
    facts = state.rowvec_aux_facts
    constraints = state.ab_stages_three_search_constraints
    return (
        facts is not None
        and constraints is not None
        and facts.output_itemsize == 2
        and not facts.rows
        and facts.output_count == 1
        and not state.aux_kernel_detected
        and constraints.dtype_bytes == 2
        and cluster_m in (2, 4)
        and bn in TCGEN05_PLAIN_NARROW_SUBTILE_BLOCK_NS
        and not facts.exact_aux_itemsizes
        and tcgen05_explicit_epilogue_tile_supported(
            is_two_cta=True,
            bm=bm,
            bn=bn,
            tile_shape=(
                128,
                TCGEN05_PLAIN_NARROW_SUBTILE_N,
                TCGEN05_PLAIN_NARROW_SUBTILE_N,
            ),
        )
    )


def _is_default_layout_full_tile_config(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    # The canonical 256x256 DEFAULT-layout role-local tile, where the C-ring
    # AB+C SMEM model is calibrated. EXPLICIT_EPI_TILE configs use a separate
    # tile/admission and are excluded; an absent layout key defaults to
    # DEFAULT.
    layout = config.get(
        TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY,
        Tcgen05LayoutStrategy.DEFAULT.value,
    )
    if layout != Tcgen05LayoutStrategy.DEFAULT.value:
        return False
    config_view = _matmul_config_view(state, config)
    if config_view is None:
        return False
    block_sizes, m_index, n_index, _ = config_view
    return (
        block_sizes[m_index] == TCGEN05_TWO_CTA_BLOCK_M
        and block_sizes[n_index] == TCGEN05_TWO_CTA_BLOCK_N
    )


def _matmul_fact_has_edge_tile(
    state: CuteTcgen05Config, config: dict[str, object], *, fact_index: int
) -> bool:
    block_sizes = config.get("block_sizes")
    if not isinstance(block_sizes, list):
        return False
    fact = state.config_spec.matmul_facts[fact_index]
    for static_size, block_id in (
        (fact.static_m, fact.m_block_id),
        (fact.static_n, fact.n_block_id),
        (fact.static_k, fact.k_block_id),
    ):
        if static_size is None or block_id is None:
            continue
        try:
            block_idx = state.config_spec.block_sizes.block_id_to_index(block_id)
        except KeyError:
            continue
        if block_idx >= len(block_sizes):
            continue
        block_size = block_sizes[block_idx]
        if (
            not isinstance(block_size, int)
            or isinstance(block_size, bool)
            or block_size <= 0
        ):
            continue
        if static_size % block_size != 0:
            return True
    return False


def _has_any_matmul_fact_edge_tile(
    state: CuteTcgen05Config, config: dict[str, object]
) -> bool:
    return any(
        _matmul_fact_has_edge_tile(state, config, fact_index=i)
        for i in range(len(state.config_spec.matmul_facts))
    )


def _has_any_matmul_fact_n_edge_for_block_n(
    state: CuteTcgen05Config, block_n: int
) -> bool:
    for fact in state.config_spec.matmul_facts:
        if fact.static_n is None or fact.n_block_id is None:
            continue
        try:
            # Presence check: skip facts whose N block id is not registered
            # in this config spec.
            state.config_spec.block_sizes.block_id_to_index(fact.n_block_id)
        except KeyError:
            continue
        if fact.static_n % block_n != 0:
            return True
    return False
