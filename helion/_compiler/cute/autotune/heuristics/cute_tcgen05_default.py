"""Autotune-off default tile for dense tcgen05 GEMMs.

Inductor's native-matmul path runs Helion kernels with
``autotune_effort="none"``, so the default config is what such a GEMM runs.
Among the compiler's proved tcgen05 seeds (plus the one-CTA 128x256 tile on
whole or N-edge tiles -- 128x128 too for a single row of M tiles --, the
256-row pair over an M edge, one N tile or a wide N, and the 16-bit dense
aligned-N pairs at their physical widths) this heuristic promotes the one
whose tile minimizes wave-quantized MMA time; whole 256x256-tile shapes keep
the FFI direct-entry pair unless a candidate is clearly cheaper, with its
promoted bias rows staged (``pre_acc_wait``) where the heuristic promotes
that seed. A whole-tile pair stages its exact-shape operands through the
epilogue-issued TMA ring (``_epi_tma_aux_values``), and a grid with fewer
128x128 tiles than SMs takes the 128-row pair seed with the fewest waves
(``_small_grid_pair_default``). Plain GEMMs only the edge + K-tail family
runs (a 16-bit K tail on whole M and N tiles, or a K tail with ragged M and
N) take that family's plain pair seed. A small grid no pair serves takes the
persistent one-CTA small-grid tile where one side is skinny and the tile
fills at least half the SMs, or 0.4 of them with a small N's zero-filled
tile on the narrowest one-CTA tile (``_small_grid_one_cta_default``), else a
one-CTA 64x64 tile, split over a long K loop (``_split_k_default``). A
transcendental epilogue, or an exact-shape operand on the register loads
over a CTA pair's short K loop, runs two epilogue warp groups, and one that
reads an auxiliary operand reads it ahead in a register ring, on three
groups over a capped short K loop
(``_multi_group_epilogue_values``); where the direct-entry pair stays the
default, an exact ``erf`` epilogue over a short K loop on at most two tiles
per pair gets the role-local pair on two groups as a lead seed instead
(``exposed_epilogue_seed_configs``). A batched GEMM's pairs walk their
batches slowest (``_batch_slowest``); per-batch matrices narrower than a
pair tile, or not whole in its tiles, take a one-CTA tile
(``_narrow_batched_default``; its persistent loop walks the batches slowest
too), and so do many small matrices whose operands or output TMA cannot
address (``_small_matrix_batch_default``). A kernel with an atomic keeps the
flat base default: codegen refuses atomics beside the pairs' shared tiles
and the persistent CTAs' warp roles.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple
from typing import cast

import torch

from ....._utils import cdiv
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ...cp_async_operand import TCGEN05_CP_ASYNC_A_BLOCK_K
from ...cp_async_operand import TCGEN05_CP_ASYNC_A_TILE_M
from ...dense_aligned_n import TILE_N_KEY
from ...strategies import TCGEN05_BATCH_RASTER_CONFIG_KEY
from ...strategies import TCGEN05_BATCH_RASTER_SLOWEST
from ...strategies import TCGEN05_LAYOUT_OVERRIDES_KEYS
from ...strategies import TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY
from ...strategies import Tcgen05LayoutStrategy
from ...tcgen05_config import facts
from ...tcgen05_config import knobs
from ...tcgen05_config import repair
from ...tcgen05_config import seeds
from ...tcgen05_config import smem
from ...tcgen05_config import surface
from ...tcgen05_config.knobs import long_n_sweep_l2_grouping
from ...tcgen05_constants import RAGGED_BATCHED_MIN_BLOCK_N
from ...tcgen05_constants import TCGEN05_A_SOURCE_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_A_SOURCE_TMEM
from ...tcgen05_constants import TCGEN05_AUX_LOAD_MODE_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_AUX_LOAD_MODE_EPI_TMA
from ...tcgen05_constants import TCGEN05_AUX_LOAD_MODE_SIMT
from ...tcgen05_constants import TCGEN05_AUX_LOAD_MODE_TMA
from ...tcgen05_constants import TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT
from ...tcgen05_constants import TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
from ...tcgen05_constants import TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_AUX_STAGE_COUNT_DEFAULT
from ...tcgen05_constants import TCGEN05_AUX_STAGES_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_BATCHED_PAIR_TILE_MIN_GAIN
from ...tcgen05_constants import TCGEN05_C_STORE_MODE_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_C_STORE_MODE_DIRECT
from ...tcgen05_constants import TCGEN05_EPI_SUBTILE_N_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_EPI_TMA_AUX_STAGE_COUNT_CHOICES
from ...tcgen05_constants import TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_LONG_N_SWEEP_L2_GROUPING
from ...tcgen05_constants import TCGEN05_MANY_SMALL_BATCHES
from ...tcgen05_constants import TCGEN05_ONE_CTA_MIN_BLOCK_M
from ...tcgen05_constants import TCGEN05_ONE_ROW_TILE_BATCHED_BLOCK_N
from ...tcgen05_constants import TCGEN05_SPLIT_K_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_SPLIT_K_MIN_SLICE_K_TILES
from ...tcgen05_constants import TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_M
from ...tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_N
from ...tcgen05_constants import TCGEN05_TWO_CTA_MAX_K_TILES
from ...tcgen05_constants import TCGEN05_TWO_CTA_NARROW_BLOCK_N
from ...tcgen05_constants import TCGEN05_TWO_CTA_SEED_L2_GROUPING
from ...tcgen05_constants import tcgen05_ab_smem_bytes_per_cta
from .cute import CuteTcgen05ClusterM2Heuristic

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from .....autotuner.config_spec import ConfigSpec
    from .....runtime.config import PidTypeLiteral
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR
    from ...pipeline_smem import Tcgen05PipelineSmemFacts
    from ...radix_store import RadixStoreLayout
    from ...tcgen05_config import CuteTcgen05Config

# Per-SM MMA efficiency of a tile relative to the CtaGroup.TWO 256x256 tile,
# whose pair shares one B tile across both CTAs; narrower tiles move more
# operand bytes per MMA.  Calibrated on B200 bf16 inductor GEMMs
# (16384x384x768: 256x128 pair 0.89 vs 256x256 pair 0.68 of cuBLAS;
# 25216x768x3072: one-CTA 128x256 0.98 vs 256x256 pair 0.90).  Tiles below a
# 128x128 per-SM footprint are not candidates of the wave-quantized default:
# their operand traffic, not wave quantization, decides their speed (the
# small-grid default, ``_small_grid_pair_default``, takes the 128-row pair on
# grids that leave SMs idle).
_TILE_EFFICIENCY = {
    (2, 256, 256): 1.0,
    (2, 256, 128): 0.92,
    (1, 128, 256): 0.92,
    (1, 128, 128): 0.85,
}


def _aligned_n_efficiency(cluster_m: int, bm: int, width: int, n: int) -> float | None:
    """Per-SM MMA efficiency of a 16-bit dense aligned-N pair tile at its
    physical ``width`` (``tcgen05_tile_n``), interpolated between the 256x128
    and 256x256 pairs: bf16 1000x2560x2048 runs one wave of 64 256x160 pairs
    at 0.93 of cuBLAS where one wave of 40 256x256 pairs runs 0.72;
    4096x2560x2560: 256x160 pairs 0.96 against the 256x256 direct-entry
    default's 0.85. Narrower widths are not candidates of the wave-quantized
    default (16384x960x1024: the 96-wide pair runs 40-42 us against 38 for
    the 256x256 one), unless one of them covers N, which no wider tile then
    covers better: at the 256x128 pair's efficiency (bf16 51200x88x256, the
    96-wide pair 7.08 us, the default's flat 128x16 tile 27.1; GB300). Nor
    is the FP8 family's 128-row pair a candidate (64 rows per CTA: below the
    per-SM floor; only the small-grid default takes it)."""
    if (cluster_m, bm) != (2, TCGEN05_TWO_CTA_BLOCK_M):
        return None
    low = _TILE_EFFICIENCY[(2, TCGEN05_TWO_CTA_BLOCK_M, 128)]
    if width < 128:
        return low if n <= width else None
    high = _TILE_EFFICIENCY[(2, TCGEN05_TWO_CTA_BLOCK_M, TCGEN05_TWO_CTA_BLOCK_N)]
    return low + (high - low) * (width - 128) / (TCGEN05_TWO_CTA_BLOCK_N - 128)


# Tiles per CTA (waves) from which a bias GEMM's default stages a promoted
# row on an epilogue-bound pair (``pre_acc_wait`` beside the hybrid TMA
# store) or moves a row it cannot stage to ``post_acc_wait``'s hybrid TMA
# store, over the SIMT store; an output edge's partial-output store, where
# its rings hold the row stages, applies at any tile count (see ``_pick``).
_TMA_STORE_MIN_WAVES = 16
# K tiles per output tile up to which the epilogue bounds a pair GEMM, so its
# default stages promoted bias rows (``pre_acc_wait``; see ``_pick``).
_EPILOGUE_BOUND_MAX_K_TILES = 2
# An output-edge auxiliary GEMM's default grouping on sweeps shorter than
# the long-N-sweep grouping's (``TCGEN05_LONG_N_SWEEP_*``; see ``_pick``).
_SHORT_N_SWEEP_L2_GROUPING = 4
# The grouping of a long N sweep whose epilogue stages exact-shape operands
# through the epilogue-issued ring (see ``_pick``).
_STAGED_AUX_LONG_N_SWEEP_L2_GROUPING = 8
# AB stages the epilogue-issued auxiliary TMA ring must leave a pair's tile
# for the default to stage its exact-shape operands (``_epi_tma_aux_values``).
_EPI_TMA_MIN_AB_STAGES = 4
# K tiles from which the one-CTA N-edge candidates take an exact-shape
# auxiliary epilogue (see ``_one_cta_candidate``).
_ONE_CTA_N_EDGE_EXACT_AUX_MIN_K_TILES = 8
# K blocks from which a narrow batched GEMM's default runs the persistent loop
# at four AB stages (``_narrow_batched_default``).
_NARROW_BATCHED_PERSISTENT_MIN_K_TILES = 8
# The multi-group default's register prefetch ring: 32-column epilogue
# subtiles read up to two ahead (see ``_multi_group_epilogue_values``),
# and on a K loop of at most 16 k-blocks an AB ring within 96 KiB per CTA
# (``_ring_ab_stage_cap``).
_PREFETCH_EPI_SUBTILE_N = 32
_PREFETCH_SUBTILES = 2
_RING_SHORT_K_TILES = 16
_RING_AB_BYTES = 96 * 1024
# The epilogue warp groups the ring default runs where its AB ring is capped
# (see ``_multi_group_epilogue_values``).
_SHORT_K_EPI_WARP_GROUPS = 3
# K blocks up to which an exact-shape operand on the register loads bounds a
# CTA pair by its epilogue, which then runs two warp groups (see ``_pick``).
_REGISTER_OPERAND_MAX_K_TILES = 16
# The split-K default's tile edge, the AB stages it keeps at most and the
# CTAs per SM it launches at most (see ``_split_k_default``).
_SPLIT_K_TILE = 64
_SPLIT_K_AB_STAGES = 4
_SPLIT_K_MAX_CTAS_PER_SM = 3
# The shortest K loop (in k-blocks) the split-K default splits; see
# ``_split_k_default``.
_SPLIT_K_MIN_K_TILES = 32
# The fraction of the SMs from which the small-grid default runs the one-CTA
# persistent tile over the split-K tile, the lower fraction from which it runs
# a small N's zero-filled tile on the narrowest one-CTA tile (which no tile
# outgrows), and the N tile from which that tile stores through SMEM and TMA
# (``_small_grid_one_cta_default``).
_SMALL_GRID_ONE_CTA_MIN_SM_FRACTION = 0.5
_SMALL_GRID_ONE_CTA_NARROWEST_MIN_SM_FRACTION = 0.4
_SMALL_GRID_ONE_CTA_TMA_STORE_MIN_BN = 32
# The L2 grouping of that tile where several of its N tiles share rows.
_SMALL_GRID_ONE_CTA_L2_GROUPING = 4
# The longest M or N the one-CTA small-grid default takes as the skinny side,
# and the fewest whole K packets it streams.
_SMALL_GRID_ONE_CTA_MAX_SKINNY_EXTENT = 64
_SMALL_GRID_ONE_CTA_MIN_K_TILES = 16
# The K packet of the single-CTA aligned-N tile that default takes: the
# deepest AB ring (``_small_grid_one_cta_default``).
_SMALL_GRID_ONE_CTA_ALIGNED_N_BLOCK_K = 64
# A candidate replaces the FFI default only below this fraction of its cost.
_FFI_REPLACEMENT_MARGIN = 0.9
# The longest K loop and the most tiles per pair at which a second epilogue
# group was measured to pay on an exact ``erf`` beside the direct entry
# (``exposed_epilogue_seed_configs``); the largest measured, not where the
# gain was seen to end. The K extent is 48 of the pair tile's 64-deep
# k-blocks, bounded in elements: counted per candidate, a 128-deep K tile
# would halve the count.
_EXPOSED_ERF_MAX_K = 48 * 64
_EXPOSED_ERF_MAX_TILES_PER_PAIR = 2


def _promotable_seed_view(
    state: CuteTcgen05Config, values: dict[str, Any]
) -> tuple[list[object], int, int, int] | None:
    """The matmul block view of a seed the default may promote: one N CTA,
    the static persistence model, the monolithic role-local strategy and an
    allowed pid type; ``None`` for any other seed."""
    if (
        values.get("tcgen05_cluster_n", 1) != 1
        or values.get("tcgen05_persistence_model", "static_persistent")
        != "static_persistent"
        or values.get("tcgen05_strategy", "role_local_monolithic")
        != "role_local_monolithic"
        or values.get("tcgen05_c_stages", 2) < 2
        or values.get("pid_type") not in state.allowed_pid_types
    ):
        return None
    return facts._matmul_config_view(state, values)


class _TileCandidate(NamedTuple):
    """A seed the default may promote, on its tile (``_tile_candidates``):
    ``bn`` is an aligned-N seed's physical width, ``stages`` the AB ring,
    ``efficiency`` the tile's per-SM MMA efficiency and ``waves`` the tiles
    a CTA (a pair, for ``cluster_m`` two) runs with every SM of the device
    in the grid: the count ``_pick`` ranks tiles by, not what a persistent
    launch runs once ``persistent_reserved_sms`` keeps SMs out of it."""

    seed: Config
    cluster_m: int
    bm: int
    bn: int
    bk: int
    stages: int
    efficiency: float
    waves: int


def _tile_candidates(
    state: CuteTcgen05Config,
    configs: Iterable[Config],
    *,
    n_edge_one_cta: Sequence[Config] = (),
) -> Iterator[_TileCandidate]:
    """The seeds among ``configs`` whose tile the default may take, for a
    GEMM of static extents: a promotable seed (``_promotable_seed_view``) on
    a tile with a measured efficiency whose K tile divides K, within the
    searched cluster shapes and, when persistent, on a schedule the runtime
    validated (``n_edge_one_cta``: the one-CTA candidates validated on N-edge
    tiles)."""
    m, n, k = cast("tuple[int, int, int]", state.matmul_compile_time_static_extents)
    batch = state.matmul_leading_work_multiplier
    for seed in configs:
        values: dict[str, Any] = seed.config
        view = _promotable_seed_view(state, values)
        if view is None:
            continue
        blocks, mi, ni, ki = view
        bm, bn, bk = (cast("int", blocks[i]) for i in (mi, ni, ki))
        cluster_m = cast("int", values.get("tcgen05_cluster_m", 1))
        # an aligned-N seed stores its physical width behind the carrier
        width = cast("int", values.get(TILE_N_KEY) or 0)
        if width:
            bn = width
            efficiency = _aligned_n_efficiency(cluster_m, bm, width, n)
        elif bn > n:
            # A power-of-two tile wider than N (a 16-bit N between 128
            # and 256 searches the 256-wide aligned carrier) stores
            # predicated SIMT rows instead of its TMA box: bf16
            # 32768x192x192 with a bias row ran its (256, 256) pair at
            # 73.3 us against the flat (128, 16) tile's 24.0 (GB300).
            continue
        else:
            efficiency = _TILE_EFFICIENCY.get((cluster_m, bm, bn))
        if (
            efficiency is None
            or k % bk
            or (
                state.cluster_m_search_choices is not None
                and cluster_m not in state.cluster_m_search_choices
            )
        ):
            continue
        persistent = values.get("pid_type") in (
            "persistent_blocked",
            "persistent_interleaved",
        )
        # The runtime admits persistent tcgen05 bodies only on validated
        # schedules: one-CTA on static full tiles or N-edge tiles on the
        # partial-output TMA store, the role-local pair within its K-tile
        # cap (longer K is the split-K families' shape).
        if persistent and (
            (
                cluster_m == 1
                and not facts._static_full_tiles(state, bm=bm, bn=bn, bk=bk)
                # N-edge tiles only on the validated one-CTA candidate
                and not any(seed is candidate for candidate in n_edge_one_cta)
            )
            or (cluster_m == 2 and k // bk > TCGEN05_TWO_CTA_MAX_K_TILES)
        ):
            continue
        slots = max(1, state.device_sm_count // cluster_m)
        yield _TileCandidate(
            seed=seed,
            cluster_m=cluster_m,
            bm=bm,
            bn=bn,
            bk=bk,
            stages=cast("int", values.get("tcgen05_ab_stages", 2)),
            efficiency=efficiency,
            waves=cdiv(batch * cdiv(m, bm) * cdiv(n, bn), slots),
        )


def _batched_radix_store(device_ir: DeviceIR) -> tuple[RadixStoreLayout, int] | None:
    """The batched mixed-radix layout the MMA store analysis proved for the
    kernel's store (a head merge fused into a bmm's store,
    ``radix_store``), with the destination's element size."""
    # ``radix_store`` imports ``helion.language``, which imports this module.
    from ...radix_store import proven_radix_store_layout

    for graph in device_ir.graphs:
        for node in graph.graph.nodes:
            layout = proven_radix_store_layout(node)
            if layout is not None and layout.batch:
                tensor = cast("torch.fx.Node", node.args[0]).meta["val"]
                return layout, tensor.element_size()
    return None


def _batch_slowest(
    state: CuteTcgen05Config, values: Mapping[str, object]
) -> dict[str, Any]:
    """``values`` walking a batched grid's batches slowest
    (``TCGEN05_BATCH_RASTER_CONFIG_KEY``), ungrouped
    (``ungroup_batch_slowest_walk``): concurrent CTAs (pairs, or the narrow
    default's persistent one-CTA tiles) share one batch's A and B tiles at
    the same time, as cuBLAS's batched grids do. B200, of the
    ATen bmm, the 256x256 pair, batches fastest -> slowest: 256 x
    512x1024x64 0.78 -> 0.90, 256 x 512x512x64 0.86 -> 0.92, 192 x
    512x512x64 0.85 -> 0.90, 384 x 256x768x64 0.82 -> 0.87 (a batch of one
    128x128 tile is indifferent)."""
    walked: dict[str, Any] = {
        **values,
        TCGEN05_BATCH_RASTER_CONFIG_KEY: TCGEN05_BATCH_RASTER_SLOWEST,
    }
    surface.ungroup_batch_slowest_walk(state, walked)
    return walked


def _ring_ab_stage_cap(
    state: CuteTcgen05Config,
    pipeline_facts: Tcgen05PipelineSmemFacts,
    values: Mapping[str, object],
    *,
    k: int,
) -> int | None:
    """The AB stages the multi-group ring default keeps at most on a short K
    loop (at most ``_RING_SHORT_K_TILES`` k-blocks), else ``None``: the
    stages within ``_RING_AB_BYTES`` per CTA, so the SMEM the ring does not
    take stays L1 for the epilogue's global operand reads (B200, GELU
    backward, of the ATen GEMM, two groups, the 256x256 pair at 5 -> 3 stages:
    25088x2048x512 0.90 -> 0.93, 8192x4096x1024 1.10 -> 1.16,
    100352x1024x256 0.96 -> 1.00; the 256x128 pair at 8 -> 4: 8192x3072x768
    0.88 -> 0.91, 32768x384x192 0.76 -> 0.81; 16384x3072x768 1.01 -> 1.06,
    25344x3072x768 0.99 -> 1.01; the one-CTA 128x256 tile at 3 -> 2:
    25216x768x192 0.90 -> 0.95, 6272x4096x1024 0.95 -> 0.99,
    25216x3072x768 1.07 -> 1.09; the one-CTA 128x128 tile of M <= 128,
    indifferent: 128x51200x1024 at 6 -> 3 and 128x38400x256 at 4 -> 3 time
    alike). A long K loop keeps the deepest ring the
    arena fits (2048x10240x2560 on the 256x128 pair: 1.25 at 8 stages, 0.95
    at 4)."""
    view = facts._matmul_config_view(state, dict(values))
    assert view is not None
    blocks, mi, ni, ki = view
    bm, bn, bk = (cast("int", blocks[index]) for index in (mi, ni, ki))
    rings = (
        len(pipeline_facts.ring_aux_itemsizes)
        - pipeline_facts.rank2_bool_ring_aux_count
    )
    masks = len(pipeline_facts.exact_aux_itemsizes) - rings
    if (
        cdiv(k, bk) > _RING_SHORT_K_TILES
        # a ring-staged operand beside a second exact-shape operand wants the
        # deep ring on two groups (8192x4096x1024, one subtile ahead: GELU
        # backward under a dropout mask 133 us on two groups at five stages,
        # 139 us on three at three; beside a second bf16 operand 140 us
        # against 161 us)
        or (rings > 0 and rings + masks > 1)
        # so does a lone boolean mask (a byte per element on the direct read)
        # beside no transcendental op (8192x4096x1024: 1.26 at the five
        # stages the two groups' rings leave, 1.12 at three, 1.10 on three
        # groups); two masks keep the cap (8192x2048x512 on the 256x128
        # pair: 1.00 on three groups at four stages, 0.92 on two at eight,
        # 0.95 on two at four)
        or (rings == 0 and masks == 1 and not pipeline_facts.epilogue_transcendental)
        # (the ring default needs an exact-shape operand to prefetch)
        or rings + masks == 0
    ):
        return None
    stage_bytes = tcgen05_ab_smem_bytes_per_cta(
        bm=bm,
        bn=bn,
        bk=bk,
        dtype_bytes=pipeline_facts.input_dtype_bytes,
        ab_stages=1,
        cluster_m=cast("int", values.get("tcgen05_cluster_m", 1)),
    )
    return max(2, _RING_AB_BYTES // stage_bytes)


def _two_group_values(
    spec: ConfigSpec, values: Mapping[str, object]
) -> dict[str, Any] | None:
    """``values`` on two epilogue warp groups, at the AB and C rings the
    search fixups keep beside them; ``None`` where the fixups drop the second
    group (no role-local TMA-store epilogue to split)."""
    two = {**values, TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY: 2}
    projected = _rendered_values(spec, two)
    if projected.get(TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY) != 2:
        return None
    two["tcgen05_ab_stages"] = projected["tcgen05_ab_stages"]
    two["tcgen05_c_stages"] = projected["tcgen05_c_stages"]
    return two


def _one_cta_config(
    block_sizes: list[int],
    *,
    pid_type: PidTypeLiteral,
    ab_stages: int,
    split_k: int | None = None,
) -> Config:
    """A one-CTA tcgen05 config: ``block_sizes`` at ``ab_stages`` AB stages,
    two accumulator and two C stages, and ``split_k`` K slices if given."""
    values: dict[str, Any] = {
        "block_sizes": block_sizes,
        "pid_type": pid_type,
        "tcgen05_cluster_m": 1,
        "tcgen05_cluster_n": 1,
        "tcgen05_ab_stages": ab_stages,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
    }
    if split_k is not None:
        values[TCGEN05_SPLIT_K_CONFIG_KEY] = split_k
    return Config(**values)


def _rendered_values(spec: ConfigSpec, values: dict[str, Any]) -> dict[str, Any]:
    """``values`` as ``default_config()`` renders them: promoted onto the
    base default and repaired by the search fixups."""
    projected = spec.promoted_default_values(values)
    spec.normalize(projected, _fix_invalid=True)
    return projected


def _promoted_values(seed: Config) -> dict[str, Any]:
    """A promoted seed's values; PDL stays a target decision of the base
    default."""
    values = dict(seed.config)
    values.pop("cute_pdl", None)
    return values


# The fewest K rows a short K loop's cp.async-A ring keeps in flight
# (``_cp_async_a_default``): four 16-deep k-blocks.
_CP_ASYNC_A_SHORT_K_MIN_ROWS = 64


class CuteTcgen05DefaultTileHeuristic(AutotunerHeuristic):
    name = "cute_tcgen05_default_tile"
    backend = "cute"
    # Between the two-CTA cluster search and the grouped and thread-local
    # epilogue families: their promoted defaults, later in the order, keep
    # the kernels they claim.
    priority = 24
    promote_seed_to_default = True
    # The tile efficiencies and the FFI margin are B200 measurements.
    PROMOTE_TARGETS = (("cuda", "sm100"), ("cuda", "sm103"))
    CACHE_SPECIALIZATION_FACTS = frozenset({"device_num_sm"})

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        if env.config_spec.tcgen05.dual_b_count > 1:
            return False
        return cls._pick(env, device_ir) is not None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        picked = cls._pick(env, device_ir)
        if picked is None:
            return None
        state = env.config_spec._cute_tcgen05_config
        return seeds.size_row_stats_seeds(state, [picked])[0]

    @staticmethod
    def _direct_entry_staged_row(state: CuteTcgen05Config) -> Config | None:
        """The FFI direct-entry default with its promoted bias rows staged.

        Whole 256x256 tiles keep the direct-entry pair; under ``post_acc_wait``
        its epilogue loads the bias row from global memory on every subtile,
        which leaves the latency on each tile's epilogue and on the last
        tile's unoverlapped tail. ``pre_acc_wait`` stages the promoted row
        once per tile at the seed's own rings where the arena holds the stage.
        Inductor corpus, bf16 + bias on B200, of cuBLAS: 8192x2304x768 (3.9
        tiles per pair) 0.945 -> 0.983, 16384x2304x768 0.979 -> 1.000,
        32768x1536x768 (10.4 per pair) 0.980 -> 0.982.
        """
        seed = seeds.full_tile_direct_entry_seed_config(state)
        if seed is None or not repair.direct_entry_row_stage_fits(state):
            return None
        values: dict[str, Any] = dict(seed.config)
        values[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = (
            TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
        )
        return Config(**values)

    @staticmethod
    def _batched_aligned_n_default(state: CuteTcgen05Config) -> Config | None:
        """The 16-bit pair at the clipped aligned width a batch of matrices
        runs best (``facts.batched_aligned_n_lead``), at its deepest AB ring
        and batches slowest (``facts._dense_aligned_n_proved_plans``), where
        the batched pair-tile model prices it
        ``TCGEN05_BATCHED_PAIR_TILE_MIN_GAIN`` ahead of every reference width
        (the power-of-two ones and the aligned widths that divide N) in the
        regime that model was measured in: an HBM-bound tile at a width the
        seeds take (``dense_aligned_n.batched_aligned_n_default_tile``, the
        tiles the lead ranks). The family pins its own CTA
        pair (``tcgen05_cluster_m=2`` with ``tcgen05_tile_n``), which the
        search samples whatever its power-of-two pairs' cluster choices.
        bf16 32 x [128, 4096] transposed products of K = 4096
        (out[i].T of 32 x 4096x128x4096) run 832 tiles of 128x160, 10.95
        waves of 76 pairs (modeled 1.019 ahead of 128- and 256-wide tiles):
        GB300, one process, in us (burst / sustained), the 160-wide pair at
        twelve AB stages 165.85 / 165.04 (QuACK 165.47 / 164.60, cuBLAS
        168.41 / 166.51), at eight 175.93 / 175.06, the 256-wide pair 168.91
        / 166.66; the one-CTA 128x128 tile the default took before was not
        timed. A compute-bound tile stays with the generic choice below, as
        the rank-2 aligned-N seeds take a clipped width only from
        ``TCGEN05_ALIGNED_N_CLIPPED_MIN_GAIN``."""
        lead = facts.batched_aligned_n_lead(state)
        if lead is None or lead[1] < TCGEN05_BATCHED_PAIR_TILE_MIN_GAIN:
            return None
        plan = next(facts._dense_aligned_n_proved_plans(state, lead[0]), None)
        if plan is None:
            return None
        values, proved = plan
        return Config(
            **_promoted_values(
                Config.from_dict(values | {"tcgen05_ab_stages": proved.max_ab_stages})
            )
        )

    @staticmethod
    def _edge_k_tail_default(state: CuteTcgen05Config) -> Config | None:
        """The edge + K-tail family's plain pair seed (CLC-persistent where
        the CLC search is enabled, else static persistent): a K tail on whole
        tiles, and a K tail with ragged M and N, run nowhere else but the
        flat one-CTA kernel, whose default 128x16 tile is a tenth of
        cuBLAS. bf16 2048x2560x8008 (fp32 out): 0.92 of cuBLAS on the
        family's 256x256x64 ab=5 seed, 0.08 on the flat default."""
        seed = seeds._plain_edge_seed_config(state)
        if seed is None:
            return None
        return Config(**_promoted_values(seed))

    @staticmethod
    def _cp_async_a_default(env: CompileEnvironment) -> Config | None:
        """The flat one-CTA tile whose epilogue warps copy an unaligned A with
        ``cp.async`` (``cute_mma``'s ``tcgen05_cp_async_a``), at the deepest
        ring that fits.

        Two 128-row subtiles share each B stage (a 256-row tile) while the
        256-row tiles still occupy three quarters of the SMs: every M tile
        streams all of B, so 30522x128x32768 with ``x.T`` as A read 1.9 GB of
        B beside the 2 GB A on 239 128-row tiles and half that on 120 paired
        ones (0.93 -> 1.00 of the ATen GEMM). The flat SIMT base default ran
        0.24, the staged (transposing) copy of A 0.54. A batched GEMM counts
        the tiles of all its matrices, and a K tail rides one more k-block.

        A short K loop keeps about a quarter of it in flight: where the
        64-deep ring would ask for half the K loop or more at once, the ring
        holds max(64, K / 4) K rows instead (16-deep k-blocks on four stages
        at 64 rows). Every one-tile CTA asking for its whole K loop starts its
        first MMA behind every other CTA's last rows. GB300, bf16 M = 196
        (392-byte A rows), 256-row tiles, of stock Inductor (Triton), K rows
        in flight / result: 768 x 196x64x196 64 (bk 16 ab 4) 1.096, 256 (bk
        64 ab 4) 0.82; 768 x 196x128x196 64 1.052, 256 0.90; 256 x 196x64x512
        128 (bk 64 ab 2) 1.131, 256 1.054; 128 x 196x64x1024 keeps the
        deepest ring, 256 rows 1.335 (64: 0.995).
        """
        spec = env.config_spec
        state = spec._cute_tcgen05_config
        extents = state.matmul_compile_time_static_extents
        if extents is None or not all(isinstance(v, int) and v > 0 for v in extents):
            return None
        m, n, k = cast("tuple[int, int, int]", extents)
        bk = TCGEN05_CP_ASYNC_A_BLOCK_K
        # the narrowest power-of-two width covering N up to 128, 256 past it
        bn = 256 if n > 128 else 128 if n > 64 else 64
        paired_tiles = (
            state.matmul_leading_work_multiplier
            * cdiv(m, 2 * TCGEN05_CP_ASYNC_A_TILE_M)
            * cdiv(n, bn)
        )
        bm = (
            2 * TCGEN05_CP_ASYNC_A_TILE_M
            if 4 * paired_tiles >= 3 * state.device_sm_count
            and repair.cp_async_a_paired_rows_allowed(state)
            else TCGEN05_CP_ASYNC_A_TILE_M
        )
        stages = smem.max_ab_stages_that_fit(state, bm=bm, bn=bn, bk=bk, cluster_m=1)
        ab_stages = min(stages, cdiv(k, bk))
        if 2 * ab_stages * bk >= k:
            rows = max(_CP_ASYNC_A_SHORT_K_MIN_ROWS, k // 4)
            if rows <= _CP_ASYNC_A_SHORT_K_MIN_ROWS:
                # the shallowest k-block the A layout takes, four of them at 16
                bk = max(16, state.cp_async_a_min_block_k)
                ab_stages = max(2, _CP_ASYNC_A_SHORT_K_MIN_ROWS // bk)
            else:
                ab_stages = max(2, min(ab_stages, rows // bk))
        block_sizes = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
        if block_sizes is None or stages < 2 or "flat" not in spec.allowed_pid_types:
            return None
        return _one_cta_config(block_sizes, pid_type="flat", ab_stages=ab_stages)

    @staticmethod
    def _epi_tma_aux_values(
        env: CompileEnvironment, values: dict[str, Any], *, k: int
    ) -> dict[str, Any] | None:
        """A whole-tile pair's exact-shape auxiliary operands staged through
        the epilogue-issued TMA ring (``epi_tma``), on the widest N tile
        whose AB ring keeps ``_EPI_TMA_MIN_AB_STAGES`` beside it, or ``None``
        where none does. A grid whose CTAs each run one tile needs no more
        than the tile's K loop, where the search repair caps the AB ring
        (``repair.one_tile_ab_stage_cap``: bf16 2048x2048x192 + residual
        keeps its 64 256x256 pairs at three stages).

        Register (SIMT) loads leave each exact-shape operand's global latency
        on every epilogue subtile. B200, of the ATen GEMM, SIMT -> ``epi_tma``:
        8192x1024x1024 + residual 0.83 -> 1.05 (256x256, ab 6 -> 5);
        32768x256x256 + three operands 0.50 -> 0.90 on 256x128 (ab 6), where
        the 256x256 tile keeps 3 AB stages beside the ring (0.59).

        Where the AB ring still holds a whole tile's K beside a deeper ring,
        the ring takes the depth: such a short-K GEMM is bound by its
        epilogue, and stages past the tile's k-blocks only prefetch the next
        tile (32768x256x256 + three operands: four k-blocks, ab 6 -> 4 beside
        a four-stage ring, 0.92 -> 0.97; 8192x1024x1024 + three operands
        keeps two: ab 4 -> 3 beside three costs 0.99 -> 0.96).
        """
        spec = env.config_spec
        state = spec._cute_tcgen05_config
        view = facts._matmul_config_view(state, values, writable=True)
        if view is None:
            return None
        blocks, m_index, n_index, k_index = view
        bm, bn, bk = (
            cast("int", blocks[m_index]),
            cast("int", blocks[n_index]),
            cast("int", blocks[k_index]),
        )
        promoted = spec.promoted_default_values(values)

        def keeps_ring(
            normalized: dict[str, Any], block_sizes: list[object], min_ab_stages: int
        ) -> bool:
            """Whether the search fixups (``_normalize_epi_tma``) kept the
            ring and the tile, with ``min_ab_stages`` AB stages beside it, or
            the whole K loop where each CTA runs one tile and the repair
            caps the AB ring there (``repair.one_tile_ab_stage_cap``)."""
            one_tile_cap = repair.one_tile_ab_stage_cap(
                state, {**normalized, "tcgen05_ab_stages": min_ab_stages}
            )
            return (
                normalized.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY)
                == TCGEN05_AUX_LOAD_MODE_EPI_TMA
                and normalized["block_sizes"] == block_sizes
                and cast("int", normalized["tcgen05_ab_stages"])
                >= (min_ab_stages if one_tile_cap is None else one_tile_cap)
            )

        # The narrower pair tile where the 256x256 one keeps too few AB
        # stages beside the ring.
        for tile_n in (
            (bn, TCGEN05_TWO_CTA_NARROW_BLOCK_N)
            if bn == TCGEN05_TWO_CTA_BLOCK_N
            else (bn,)
        ):
            block_sizes = list(blocks)
            block_sizes[n_index] = tile_n
            projected = {
                **promoted,
                "block_sizes": block_sizes,
                "tcgen05_ab_stages": smem.max_ab_stages_that_fit(
                    state, bm=bm, bn=tile_n, bk=bk, cluster_m=2
                ),
                TCGEN05_AUX_LOAD_MODE_CONFIG_KEY: TCGEN05_AUX_LOAD_MODE_EPI_TMA,
            }
            # The search fixups judge the ring (``_normalize_epi_tma``) and
            # shorten the AB ring beside it.
            spec.normalize(projected, _fix_invalid=True)
            if not keeps_ring(projected, block_sizes, _EPI_TMA_MIN_AB_STAGES):
                continue
            chosen = {
                **values,
                "block_sizes": block_sizes,
                TCGEN05_AUX_LOAD_MODE_CONFIG_KEY: TCGEN05_AUX_LOAD_MODE_EPI_TMA,
                "tcgen05_ab_stages": projected["tcgen05_ab_stages"],
                "tcgen05_c_stages": projected["tcgen05_c_stages"],
            }
            # The AB ring only shortens as the ring deepens: deeper rings are
            # tried where the default one leaves a whole tile's K in flight.
            deeper_depths = (
                sorted(
                    (
                        depth
                        for depth in TCGEN05_EPI_TMA_AUX_STAGE_COUNT_CHOICES
                        if depth > TCGEN05_AUX_STAGE_COUNT_DEFAULT
                    ),
                    reverse=True,
                )
                if cast("int", projected["tcgen05_ab_stages"]) >= k // bk
                else []
            )
            for depth in deeper_depths:
                deeper = {**projected, TCGEN05_AUX_STAGES_CONFIG_KEY: depth}
                spec.normalize(deeper, _fix_invalid=True)
                # (normalization resets the depth only off ``epi_tma``)
                if keeps_ring(
                    deeper, block_sizes, max(k // bk, _EPI_TMA_MIN_AB_STAGES)
                ):
                    chosen[TCGEN05_AUX_STAGES_CONFIG_KEY] = depth
                    chosen["tcgen05_ab_stages"] = deeper["tcgen05_ab_stages"]
                    chosen["tcgen05_c_stages"] = deeper["tcgen05_c_stages"]
                    break
            return chosen
        return None

    @staticmethod
    def _small_grid_pair_default(
        env: CompileEnvironment, m: int, n: int, k: int, batch: int, rows: int = 128
    ) -> Config | None:
        """The 128-row CtaGroup.TWO pair seed (64 rows per CTA, persistent)
        that runs in the fewest waves and, among those, fills the most SMs,
        at its seed's AB ring capped at the K loop: a GEMM with fewer
        128x128 tiles than SMs leaves most of them idle on one-CTA tiles, and
        the flat base default ran a 64x16 SIMT kernel (B200, of the ATen
        GEMM: 128x9216x4096 + bias 0.19, the 128x128 pair at its seed's 13 AB
        stages 1.15; where no pair fits one wave, 128x9600x4096 137 -> 29 us
        and 1152x1152x1024 37 -> 12 us on the 128x128 pair's two, against
        ATen's 27 and 10.8 us).

        The pairs are the paired-pipeline seeds (and the 128x128 pairs of
        the ragged edge family and of the one-wave family, whose seed runs
        bf16 1000x1024x4096 at 8.3 us against cuBLAS's 7.7 on GB300, where
        the flat base default's 128x16 tile ran 83): the allocation proof
        validates them, not the ``cluster_m=2`` search projection, so the
        default takes them where the cluster search stays at one CTA, as the
        autotuner's initial population does. On ties the bias row loaded before the
        accumulator wait (``pre_acc_wait``) wins: one tile per CTA reads it
        once (128x9216x4096 + bias: 24.1 -> 23.2 us)."""
        state = env.config_spec._cute_tcgen05_config
        best: tuple[tuple[int, int, int, bool], Config] | None = None
        for seed in seeds.autotune_seed_configs(state):
            values = seed.config
            view = _promotable_seed_view(state, values)
            if (
                view is None
                or values.get("tcgen05_cluster_m", 1) != 2
                or values.get("pid_type") == "flat"
            ):
                continue
            blocks, m_index, n_index, k_index = view
            bm, bn, bk = blocks[m_index], blocks[n_index], blocks[k_index]
            if (
                bm != rows
                or bk != 64
                or not isinstance(bn, int)
                # the CtaGroup.TWO pair, not the clustered one-CTA family
                or not facts._config_is_two_cta_mma(state, values, bm=rows, cluster_m=2)
                # the persistent pair's validated K-tile envelope (the
                # runtime counts a K tail's tile)
                or cdiv(k, bk) > TCGEN05_TWO_CTA_MAX_K_TILES
            ):
                continue
            ctas = 2 * batch * cdiv(m, rows) * cdiv(n, bn)
            key = (
                -cdiv(ctas, state.device_sm_count),
                ctas,
                cast("int", values.get("tcgen05_ab_stages", 2)),
                values.get(TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY)
                == TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT,
            )
            if best is None or key > best[0]:
                best = (key, seed)
        if best is None:
            return None
        values = _promoted_values(best[1])
        # The K loop caps the seed's AB ring, never deepening it.
        values["tcgen05_ab_stages"] = min(
            cast("int", values.get("tcgen05_ab_stages", 2)), max(2, cdiv(k, 64))
        )
        return Config(**values)

    @staticmethod
    def _small_grid_one_cta_default(
        env: CompileEnvironment, m: int, n: int, k: int
    ) -> Config | None:
        """The persistent one-CTA small-grid seed
        (``seeds._small_grid_seed_configs``: a 64- or 128-row tile 8 to 64
        columns wide, the widest K packet, an AB ring as deep as SMEM
        holds), or the single-CTA aligned-N seed of a 64-row M at its
        first-ranked width and the 64-wide K packet
        (``seeds.one_cta_aligned_n_seed_configs``), with the most CTAs
        within one wave, where it fills at least
        ``_SMALL_GRID_ONE_CTA_MIN_SM_FRACTION`` of the SMs, or
        ``_SMALL_GRID_ONE_CTA_NARROWEST_MIN_SM_FRACTION`` of them with a
        small N's zero-filled tile on the narrowest tile (64 x 8,
        ``facts.small_n_persistent_zero_fill_tile``); narrow tiles store
        directly from registers (the seeds' direct-store twin). A skinny
        GEMM (decode, or the transposed product helion.inductor lowers for
        a skinny M) streams its wide operand once with every SM's ring
        full, where the split-K default's flat 64x64x64 tile keeps four
        64-deep stages in flight and adds the exchange.

        GB300, bf16, of the fastest cuBLASLt algorithm (CUDA graphs, PDL):
        64x4096x4096 as written: 64x32x128 x 8 stages, 128 CTAs, 8.1 us
        against cuBLAS's 7.9; the split-K default (64x64x64, four slices)
        12.1 us. 16x4096x4096 transposed (4096x16x4096): 64x8x128 x 11
        stages, 128 CTAs, 7.5 us against cuBLASLt's 8.7 (split-K 128x16 tiles
        and a reduction kernel); the split-K default 10.1 us. The other
        tiles of one wave: 16x6144x4096 transposed on 96 CTAs of 64x16x128,
        9.7 us against 9.9 (the split-K default 11.7); 16x14336x4096 on 112
        of 128x16x128, 19.4 against 19.1 (22.6). A grid below half the SMs
        keeps the split-K default, whose slices fill them, except a small
        N's narrowest tile over 0.4 of them: the decode GEMV computed
        transposed, 4096x1x4096 on 64 CTAs of 64x8x128 x 11 stages, 7.6 us
        sustained against cuBLASLt's 7.7 (the split-K default 9.6)."""
        state = env.config_spec._cute_tcgen05_config
        if (
            not surface.split_k_admissible_choices(state)
            or state.a_side_k_reduction
            or state.matmul_input_dtype not in (torch.float16, torch.bfloat16)
            or state.exact_shape_aux_kernel_detected
        ):
            # Only where the split-K default applied (an unbatched static
            # plain GEMM body), over the 16-bit operands measured; an
            # exact-shape epilogue operand keeps the split-K default's flat
            # tile, the only small-grid tile measured with one.
            return None
        if min(m, n) > _SMALL_GRID_ONE_CTA_MAX_SKINNY_EXTENT:
            # Two wide operands: a narrow tile multiplies the operand traffic
            # each SM pulls through L2 (256x512x196608 on 64x16 tiles reads
            # 80 rows per 64x16 outputs of every K step) where the split-K
            # default's square tiles read 128 rows per 64x64.
            return None
        fragments = facts._matmul_block_fragments(state)
        if fragments is None:
            return None
        widest_bk = fragments[2].high
        best: tuple[tuple[int, int, int, int], Config] | None = None
        for seed in seeds._small_grid_seed_configs(state):
            values = seed.config
            view = _promotable_seed_view(state, values)
            if view is None:
                continue
            blocks, m_index, n_index, k_index = view
            bm, bn, bk = blocks[m_index], blocks[n_index], blocks[k_index]
            if not (
                isinstance(bm, int) and isinstance(bn, int) and isinstance(bk, int)
            ):
                continue
            if bk != widest_bk or k % bk or k // bk < _SMALL_GRID_ONE_CTA_MIN_K_TILES:
                # (a K loop the widest packet does not tile whole, or a short
                # one, keeps the split-K default's flat tile, whose edges and
                # slices that default proves)
                continue
            direct = (
                values.get(TCGEN05_C_STORE_MODE_CONFIG_KEY)
                == TCGEN05_C_STORE_MODE_DIRECT
            )
            if direct != (bn < _SMALL_GRID_ONE_CTA_TMA_STORE_MIN_BN):
                # one store mode per tile: register-direct up to 16 columns
                # (4096x16x4096 on 64x8 tiles: 7.5 us direct, 7.6 through
                # TMA; on 64x16 tiles 7.8 and 7.9)
                continue
            ctas = cdiv(m, bm) * cdiv(n, bn)
            one_wave = ctas <= state.device_sm_count
            # (on equal grids the wider N tile, whose CTAs share fewer rows
            # of the wide operand: 6144x16x4096 on 96 CTAs of 64x16 reads
            # each weight row once, on 96 CTAs of 128x8 twice)
            key = (int(one_wave), ctas if one_wave else -ctas, bn, bm)
            if best is None or key > best[0]:
                best = (key, seed)
        for seed in seeds.one_cta_aligned_n_seed_configs(state, limit=1):
            # The single-CTA aligned-N tile of a 64-row M at the width whose
            # grid ranks first (``facts._one_cta_aligned_n_widths``): bf16
            # 64x14336x4096 runs one wave of 150 CTAs of 64x96, where no
            # power-of-two seed has a one-wave grid (64x64: 224 CTAs) and
            # the split-K default ran its flat tile. Its deep ring takes the
            # 64-wide K packet: GB300, in one process, 64x96x64 at ten
            # stages 20.0 us, 64x96x128 at five 20.2.
            values = seed.config
            view = _promotable_seed_view(state, values)
            if view is None:
                continue
            blocks, m_index, _n_index, k_index = view
            bm, bk = blocks[m_index], blocks[k_index]
            width = values[TILE_N_KEY]
            if not (
                isinstance(bm, int) and isinstance(bk, int) and isinstance(width, int)
            ):
                continue
            if (
                bk != _SMALL_GRID_ONE_CTA_ALIGNED_N_BLOCK_K
                or k % bk
                or k // bk < _SMALL_GRID_ONE_CTA_MIN_K_TILES
            ):
                continue
            ctas = cdiv(m, bm) * cdiv(n, width)
            one_wave = ctas <= state.device_sm_count
            key = (int(one_wave), ctas if one_wave else -ctas, width, bm)
            if best is None or key > best[0]:
                best = (key, seed)
        if best is None:
            return None
        (one_wave, ctas, bn, bm), seed = best
        if not one_wave:
            return None
        if ctas < _SMALL_GRID_ONE_CTA_MIN_SM_FRACTION * state.device_sm_count and not (
            # A small N's zero-filled tile on the narrowest one-CTA tile (64
            # rows by 8 columns): no tile adds CTAs, and over a grid of
            # ``_SMALL_GRID_ONE_CTA_NARROWEST_MIN_SM_FRACTION`` of the SMs the
            # split's slices pay their exchange without outrunning the deep
            # ring. A decode GEMV computed transposed (bf16 4096x1x4096,
            # K-major b; GB300, CUDA graphs, sustained, cuBLASLt 7.65 us): 64
            # CTAs of the persistent [64, 8, 128] tile on eleven AB stages
            # 7.57 us, the split-K default (64 x 8 x 64, four K slices) 9.59;
            # 4096x1x14336 20.60 against 23.22 (cuBLASLt 20.57).
            facts.small_n_persistent_zero_fill_tile(state)
            and bm == TCGEN05_ONE_CTA_MIN_BLOCK_M
            and bn == facts._tcgen05_min_block_n(state)
            and ctas
            >= _SMALL_GRID_ONE_CTA_NARROWEST_MIN_SM_FRACTION * state.device_sm_count
        ):
            return None
        values = _promoted_values(seed)
        spec = env.config_spec
        if (
            cdiv(n, bn) > 1
            and cdiv(m, bm) > _SMALL_GRID_ONE_CTA_L2_GROUPING
            and state.matmul_block_ids is not None
        ):
            # CTAs whose tiles share rows of the wide operand walk side by
            # side, so the row slab streams from HBM once: 4096x16x14336 on
            # 128 CTAs of 64x8, row-major (l2_groupings=[1]) 25.4 us, grouped
            # by four rows 20.9 (two or eight: 20.8, 21.0); 4096x16x4096 8.5
            # against 7.5.
            groupings: list[object] = list(
                values.get("l2_groupings") or [1] * len(spec.l2_groupings)
            )
            groupings[
                spec.l2_groupings.block_id_to_index(state.matmul_block_ids[0])
            ] = _SMALL_GRID_ONE_CTA_L2_GROUPING
            values["l2_groupings"] = groupings
        return Config(**values)

    @staticmethod
    def _split_k_default(
        env: CompileEnvironment, m: int, n: int, k: int
    ) -> Config | None:
        """A small grid no 128-row pair serves (a 32-row M, a K tail the
        pair families do not take, a K loop past the pairs' envelope) and no
        persistent one-CTA tile takes (``_small_grid_one_cta_default``): the
        flat one-CTA 64x64x64 tile at four AB stages (as many as K holds, at
        least two), splitting K (``tcgen05_split_k``) over a K loop of at
        least ``_SPLIT_K_MIN_K_TILES`` k-blocks into the most slices of at
        least four k-blocks whose CTAs three per SM hold; unsplit over a
        shorter loop, where no split qualifies, on a tile narrower than the
        tcgen05 MMA's N (``_tcgen05_min_block_n``), or where the tiles cannot
        split (``split_k_tiles_supported``: whole tiles only without the
        flat-edge TMA path). A kernel off the split-K surface
        (``split_k_admissible_choices``) keeps the base default; under
        ``split_k_reduction="none"`` (``split_k_search_choices`` empty) the
        tile runs unsplit. Each axis takes
        the 64 nearest its block-size range (a narrower N its width, a pinned
        K block its depth), and the slices are counted on that tile.

        A split pays the exchange: the partial slabs, the last arriver's
        reduction and the workspace counters' memset, which a CUDA graph
        replays with every launch (~1.6 us). B200, Inductor corpus, of the
        ATen GEMM, CUDA graphs with L2 flushed (4 rounds x 4 placements),
        unsplit -> split: 16 k-blocks lose, 128x4096x1000 0.96 -> 0.77 (two
        slices), 512x1280x1000 + mask 0.90 -> 0.64 (two), 64x4096x1000 + two
        operands 0.80 -> 0.66 (four), 128x512x1000 FP32 out 0.83 -> 0.71
        (four), 32x1280x1000 0.64 -> 0.57 (four), 128x1000x768 (12) 0.73 ->
        0.56 (two); long loops gain, 1000x32x2880 (45 k-blocks) 0.55 -> 0.78
        (eight), 64x4096x4096 (64) 0.59 -> 0.69 (four), 256x512x197952 0.11
        -> 0.62 (eight). The base default ran a 64x16 SIMT tile (0.01-0.35).
        Outside a CUDA graph a split launch also costs ~40-80 us more host
        time: its exchange workspace keeps it off the fast relaunch
        (``_cute_build_fast_relaunch`` refuses launcher-owned tensors)."""
        spec = env.config_spec
        state = spec._cute_tcgen05_config
        choices = surface.split_k_search_choices(state)
        fragments = facts._matmul_block_fragments(state)
        # Off the split-K surface (a body past one plain store, a leading
        # passthrough axis: ``split_k_admissible_choices``) the kernel keeps
        # the base default.
        if not surface.split_k_admissible_choices(state) or fragments is None:
            return None
        # The slices are counted on the tile that runs: 64 on each axis,
        # within its block-size range (a narrow N tiles at its width).
        bm, bn, bk = (
            min(max(_SPLIT_K_TILE, fragment.low), fragment.high)
            for fragment in fragments
        )
        block_sizes = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
        k_tiles = cdiv(k, bk)
        ab_stages = max(2, min(_SPLIT_K_AB_STAGES, k_tiles))
        if (
            bm != _SPLIT_K_TILE
            or block_sizes is None
            or "flat" not in spec.allowed_pid_types
            or smem.max_ab_stages_that_fit(state, bm=bm, bn=bn, bk=bk, cluster_m=1)
            < ab_stages
        ):
            return None
        # A short K loop, a tile narrower than the tcgen05 MMA's N (a
        # small-N GEMM's scalar fallback, which codegen does not split), or
        # ragged tiles off the flat-edge TMA path (``split_k_tiles_supported``)
        # runs the tile unsplit.
        tiles = cdiv(m, bm) * cdiv(n, bn)
        splittable = (
            k_tiles >= _SPLIT_K_MIN_K_TILES
            and bn >= facts._tcgen05_min_block_n(state)
            and surface.split_k_tiles_supported(state, bm=bm, bn=bn, bk=bk)
        )
        split = max(
            (
                choice
                for choice in choices
                # the flat exchange takes power-of-two splits
                if not choice & (choice - 1)
                and splittable
                and tiles * choice <= _SPLIT_K_MAX_CTAS_PER_SM * state.device_sm_count
                and k_tiles >= TCGEN05_SPLIT_K_MIN_SLICE_K_TILES * choice
            ),
            default=1,
        )
        return _one_cta_config(
            block_sizes, pid_type="flat", ab_stages=ab_stages, split_k=split
        )

    @staticmethod
    def _narrow_batched_default(
        env: CompileEnvironment,
        m: int,
        n: int,
        k: int,
        radix: tuple[RadixStoreLayout, int] | None = None,
        *,
        rows: tuple[int, ...] = (128, 64),
        flat_only: bool = False,
        fit_search: bool = False,
    ) -> Config | None:
        """The one-CTA tile of a batched GEMM whose per-batch matrices are
        narrower than 128 rows or columns (attention's ``[B * H, S, 64]``
        bmms) or whose K is not whole in 64-deep k-blocks (a 32-, 96- or
        160-wide head: 1024 x 128x128x32 0.17 -> 0.98 of the ATen bmm), or
        whose store merges heads (``radix``: the proved layout and the
        element size): 128 rows (64 where M is not whole in them) by the
        widest of 256, 128, 64 or 32 columns dividing N, else the narrowest
        power of two holding N up to 128 columns, else 128 (at most 64 where
        the search caps N there: ``one_row_tile_narrow_n``; a head merge's:
        the widest tile partitioning its layout whose store boxes sit inside
        its runs, ``RadixStoreLayout.one_cta_tile``), the deepest of 64-,
        32- or 16-deep k-blocks dividing K, else 64 (32 below 64); flat with
        two AB stages (one over a single k-block), the persistent loop with
        four from eight k-blocks on over whole tiles, walking the batches
        slowest (``_batch_slowest``).

        With fit_search, cap each tile dimension at the search ceiling
        and require at least the flat batched edge producer's N width.
        GB300, bf16 [3, 67, 64] @ [3, 57, 64].mT, the default went
        from 20.28 us on the scalar tile to 1.82 us on [64, 32, 64].

        The base default ran a 64x16 tile; B200, Inductor corpus, of the ATen
        GEMM (many batches of one or two tiles each): 1024 x 256x64x256
        + scale 1.09 (persistent: 1.08), 3072 x 128x64x128 1.35 (1.08),
        3072 x 64x128x128 1.40 (1.19); eight k-blocks, 64x256 tiles over a
        row-major A (an M-major one takes 64-wide tiles there,
        ``search_plan.tcgen05_one_row_tile_batched_narrow_n``): 384 x
        64x512x512 flat 1.00 (four AB stages 0.93, two CTAs fit an SM at
        two), persistent 1.03, 192 x 64x512x512 1.07. A head merge takes
        it on small grids too, where the 128-row pairs render no radix store
        subtile; a plain narrow GEMM's small grid keeps the pairs' deep rings
        (32 x 128x64x4096: 18.8 us against 31.4 us here)."""
        spec = env.config_spec
        state = spec._cute_tcgen05_config
        # A K tail: 64-deep k-blocks, or two 32-deep ones inside one, the last
        # zero-filled past K (window attention's 32768 x 32x49x49: 3.6 ms on
        # the base 64x16x16 tile, 0.18 ms here).
        bk = next(
            (depth for depth in (64, 32, 16) if k % depth == 0),
            32 if k < 64 else 64,
        )
        if radix is not None:
            layout, element_bytes = radix
            tile = layout.one_cta_tile(element_bytes)
        else:
            # Rows not whole in ``rows`` take 64-row tiles, the last partial
            # in each matrix, and columns not whole in a tile width the
            # narrowest power of two holding them up to 128 columns, else
            # 128-wide tiles (window attention's 32768 x 56x56x32: 14.0 ms on
            # the SIMT lowering, 0.23 ms on 64x64x32; 768 x 200x64x200: 2.55
            # ms on the base 64x16x16 tile, 30 us on 64x64x64; 768 x
            # 196x196x64: 0.27 of the ATen bmm on 128x256, 0.79 on 64x128).
            bm = next((tile for tile in rows if m % tile == 0), 64)
            bn = next(
                (cols for cols in (256, 128, 64, 32) if n % cols == 0),
                max(32, 1 << (n - 1).bit_length()) if n <= 128 else 128,
            )
            if state.one_row_tile_narrow_n:
                # the search's N ceiling for these products: 64-wide tiles
                bn = min(bn, TCGEN05_ONE_ROW_TILE_BATCHED_BLOCK_N)
            tile = (bm, bn)
        if tile is None:
            return None
        bm, bn = tile
        if fit_search:
            fragments = facts._matmul_block_fragments(state)
            if fragments is None:
                return None
            bm, bn, bk = (
                min(size, fragment.high)
                for size, fragment in zip((bm, bn, bk), fragments, strict=True)
            )
            if bn < RAGGED_BATCHED_MIN_BLOCK_N or not facts.matmul_tile_admitted(
                state, (bm, bn, bk)
            ):
                return None
        persistent = (
            not flat_only
            and k // bk >= _NARROW_BATCHED_PERSISTENT_MIN_K_TILES
            and "persistent_blocked" in spec.allowed_pid_types
            # a partial batched tile runs only on the flat launch
            # (``cute_mma._ragged_batched_tcgen05_config``)
            and facts._static_full_tiles(state, bm=bm, bn=bn, bk=bk)
        )
        # A flat tile's ring holds no more stages than its K loop has
        # k-blocks: one k-block leaves the second stage empty, SMEM that
        # holds another CTA instead (64 x 1000x1000x64 into 1001-element
        # rows, beside the staged store's tile: 135 -> 103 us).
        stages = 4 if persistent else min(2, cdiv(k, bk))
        block_sizes = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
        if (
            block_sizes is None
            or (not persistent and "flat" not in spec.allowed_pid_types)
            or smem.max_ab_stages_that_fit(state, bm=bm, bn=bn, bk=bk, cluster_m=1)
            < stages
        ):
            return None
        config = _one_cta_config(
            block_sizes,
            pid_type="persistent_blocked" if persistent else "flat",
            ab_stages=stages,
        )
        if persistent:
            # The persistent CTAs walk the batches slowest, as the pairs do
            # (``_batch_slowest``): concurrent tiles share one batch's A and
            # B tiles. B200, of the ATen bmm, 128x64x64 tiles: 512 x
            # 512x64x512 0.97 -> 1.17, 384 x 512x64x512 0.96 -> 1.10; 64x256
            # tiles (one M tile per batch) ~8%.
            return Config(**_batch_slowest(state, config.config))
        return config

    @classmethod
    def _unaligned_output_split_k_default(
        cls, env: CompileEnvironment
    ) -> Config | None:
        """TMA operands into an output no TensorMap addresses (rows of 65
        bf16: 130 bytes) over fewer 128x128 tiles than SMs, unbatched: the
        split-K default's one-CTA tile (``_split_k_default``), whose SIMT
        store takes such an output, where the base default ran its 64x16
        SIMT tile. B200, of the ATen GEMM, 96x65x512 + bias + sigmoid (eight
        k-blocks, unsplit): 0.29 -> 0.50."""
        state = env.config_spec._cute_tcgen05_config
        extents = state.matmul_compile_time_static_extents
        if (
            state.kernel_has_atomics
            or extents is None
            or not all(isinstance(v, int) and v > 0 for v in extents)
            or state.matmul_leading_work_multiplier != 1
        ):
            return None
        m, n, k = cast("tuple[int, int, int]", extents)
        if cdiv(m, 128) * cdiv(n, 128) >= state.device_sm_count:
            return None
        return cls._split_k_default(env, m, n, k)

    @classmethod
    def _small_matrix_batch_default(cls, env: CompileEnvironment) -> Config | None:
        """A batched GEMM with an operand or output TMA cannot address
        (49-column rows: 98 bytes; attention scores stored in 1001-element
        rows), over many matrices (``TCGEN05_MANY_SMALL_BATCHES``) or one-CTA
        tiles that fill the machine: the narrow batched default's one-CTA
        tile at 64 rows, which reaches such an operand without TMA. B200, of
        the ATen bmm: 32768 x 49x49x32 0.023 on the base 64x16x16 tile ->
        0.93 on 64x64x32, 32768 x 32x49x49 0.068 -> 1.34, 768 x 49x128x49
        0.079 -> 2.11 on 64x128x32; 64 x 1000x1000x64 + mask 0.008 -> 0.35
        on 64x128x64."""
        state = env.config_spec._cute_tcgen05_config
        extents = state.matmul_compile_time_static_extents
        if (
            state.kernel_has_atomics
            or extents is None
            or not all(isinstance(v, int) and v > 0 for v in extents)
        ):
            return None
        m, n, k = cast("tuple[int, int, int]", extents)
        batch = state.matmul_leading_work_multiplier
        if batch <= 1 or (
            batch < TCGEN05_MANY_SMALL_BATCHES
            and batch * cdiv(m, 64) * cdiv(n, 128) < state.device_sm_count
        ):
            # an unbatched GEMM keeps the base default (unmeasured here)
            return None
        # 64-row tiles: an operand loaded without TMA spreads over twice the
        # CTAs (768 x 128x49x49: 0.62 of the ATen bmm on 128x64x32, 1.29 on
        # 64x64x32). The kernel stays flat: beside an operand TMA cannot load
        # the persistent loop carries the multi-tile guard, which refuses a
        # launch of more than one tile (256 x 64x128x512 over an A one
        # element into its storage), and an output TMA cannot address was
        # measured on the flat kernel only.
        return cls._narrow_batched_default(
            env,
            m,
            n,
            k,
            rows=(64,),
            flat_only=True,
        )

    @staticmethod
    def _persistent_tile_values(
        env: CompileEnvironment,
        k: int,
        *,
        bm: int,
        bn: int,
        cluster_m: int,
        bk: int = 64,
        min_ab_stages: int = 1,
    ) -> dict[str, Any] | None:
        """A persistent ``bm x bn x bk`` tile at the deepest AB ring that
        fits, capped at the K loop's k-blocks but not below
        ``min_ab_stages``, or ``None`` where the search does not run it."""
        spec = env.config_spec
        state = spec._cute_tcgen05_config
        if "persistent_interleaved" not in spec.allowed_pid_types or (
            state.cluster_m_search_choices is not None
            and cluster_m not in state.cluster_m_search_choices
        ):
            return None
        fragments = facts._matmul_block_fragments(state)
        if fragments is not None and not knobs._tile_in_fragments(
            fragments, (bm, bn, bk)
        ):
            # outside the block sizes the kernel registered
            return None
        block_sizes = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
        stages = smem.max_ab_stages_that_fit(
            state, bm=bm, bn=bn, bk=bk, cluster_m=cluster_m
        )
        if block_sizes is None or stages < 2:
            return None
        return {
            "block_sizes": block_sizes,
            "pid_type": "persistent_interleaved",
            "tcgen05_cluster_m": cluster_m,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": max(min_ab_stages, min(stages, k // bk)),
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
        }

    @classmethod
    def _pair_m_edge_candidate(
        cls, env: CompileEnvironment, m: int, n: int, k: int
    ) -> list[Config]:
        """The persistent CtaGroup.TWO pair over an M edge, at the deepest
        ring that fits: ``256 x N`` for one whole N tile (N = 128 or 256),
        ``256 x 256`` for a wider N over rows that one-CTA 128-row tiles do
        not cover either. The proved-schedule seeds all ask for whole tiles,
        so such a GEMM fell to the flat 128x16 base default (B200, +
        residual: 30000x128x4096 0.19 of the ATen GEMM, the 256x128 pair
        0.86; 30000x256x4096 616 -> 122 us on the 256x256 pair, and
        1000x4096x4096 0.09 -> 0.93)."""
        if m % TCGEN05_TWO_CTA_BLOCK_M == 0 or k % 64:
            return []
        if n in (TCGEN05_TWO_CTA_NARROW_BLOCK_N, TCGEN05_TWO_CTA_BLOCK_N):
            bn = n
        elif n % TCGEN05_TWO_CTA_BLOCK_N == 0 and m % 128:
            # A wider N over rows that one-CTA 128-row tiles do not cover
            # either (where M is whole in 128-row tiles, the one-CTA 128x256
            # candidate's whole tiles cover it).
            bn = TCGEN05_TWO_CTA_BLOCK_N
        else:
            return []
        state = env.config_spec._cute_tcgen05_config
        bk = 64
        if bn == TCGEN05_TWO_CTA_BLOCK_N and surface._aux_tma_full_tile_search_enabled(
            state
        ):
            # The 256x256 pair runs an exact-shape operand on its TMA producer
            # warp, beside whose rings the SMEM arena fits the AB ring
            # (``aux_producer_ring_fits``, ``_fix_aux_tma_full_tile_search_config``):
            # the shallowest k-blocks within the pair's K-tile cap keep the
            # most loads in flight (1000x4096x4096 + residual, of the ATen
            # GEMM: bk=128 0.79, bk=64 0.91, bk=32 0.93); register loads keep
            # 64-deep ones.
            bk = next(
                (
                    depth
                    for depth in (32, 64, 128)
                    if k % depth == 0 and k // depth <= TCGEN05_TWO_CTA_MAX_K_TILES
                ),
                64,
            )
        # Two AB stages at least: over a single k-block the second stage
        # loads the pair's next tile while the MMA reads this one (the
        # one-CTA candidate keeps the cap its defaults were measured with).
        values = cls._persistent_tile_values(
            env,
            k,
            bm=TCGEN05_TWO_CTA_BLOCK_M,
            bn=bn,
            cluster_m=2,
            bk=bk,
            min_ab_stages=2,
        )
        if bk != 64 and (
            # a registered K block size range without the shallower tile
            values is None
            # the projection left register loads (no AB ring fits beside the
            # operands' rings)
            or _rendered_values(env.config_spec, values).get(
                TCGEN05_AUX_LOAD_MODE_CONFIG_KEY
            )
            != TCGEN05_AUX_LOAD_MODE_TMA
        ):
            # 64-deep k-blocks
            values = cls._persistent_tile_values(
                env, k, bm=TCGEN05_TWO_CTA_BLOCK_M, bn=bn, cluster_m=2, min_ab_stages=2
            )
        return [] if values is None else [Config(**values)]

    @classmethod
    def _one_cta_candidates(
        cls, env: CompileEnvironment, m: int, n: int, k: int
    ) -> list[Config]:
        """The one-CTA 128x256 persistent tile, and for a single row of M
        tiles the 128x128 one.

        The proved-schedule seeds carry it only when they had to restore the
        persistent pid types; a 128-row tile still quantizes M=25216 into
        whole waves where the 256-row pair tile leaves a half-empty last wave
        (0.98 vs 0.90 of cuBLAS).  The persistent one-CTA runtime runs whole
        tiles, and N-edge tiles where every tile takes the partial-output TMA
        store (``smem.one_cta_n_edge_partial_output``, at the
        deepest ring that leaves room for it): 25216x576x192 + bias, whose
        whole-tile seeds are 128x64, runs 0.99 of cuBLAS there against 0.94
        (cuBLAS: a 192x128 one-CTA tile).  With one row of M tiles (a decode
        GEMM streaming B: M = 128, as the one-CTA tiles need whole M tiles,
        so a decode step with M below 128 keeps its flat default) the MMA
        width buys nothing and the N tiles' wave quantization decides:
        128x50400x4096 + bias takes 394 128x128 tiles (2.66 waves of 148,
        0.99 of the ATen GEMM at ab=6) over 197 128x256 ones (1.33 waves,
        0.83).
        """
        return [
            candidate
            for bn in ((256, 128) if m <= 128 else (256,))
            if (candidate := cls._one_cta_candidate(env, k, bn=bn)) is not None
        ]

    @staticmethod
    def _one_cta_candidate(
        env: CompileEnvironment, k: int, *, bn: int
    ) -> Config | None:
        """The persistent one-CTA ``128 x bn`` tile at the deepest ring that
        fits (``_one_cta_candidates``), or ``None`` where it does not apply."""
        spec = env.config_spec
        state = spec._cute_tcgen05_config
        bm, bk = 128, 64
        values = CuteTcgen05DefaultTileHeuristic._persistent_tile_values(
            env, k, bm=bm, bn=bn, cluster_m=1
        )
        if values is None:
            return None
        if facts._static_full_tiles(state, bm=bm, bn=bn, bk=bk):
            return Config(**values)
        if (
            state.exact_shape_aux_kernel_detected
            and k // bk < _ONE_CTA_N_EDGE_EXACT_AUX_MIN_K_TILES
        ):
            # An exact-shape operand (a residual) read behind the full-tile
            # guard bounds the edge tiles' epilogue on few K tiles (measured
            # on the 256-wide tile; the 128-wide one keeps the same gate):
            # bf16 25216x576xK + residual, persistent 128x256 against the
            # flat 128x16 base default, K=256 88.0 vs 77.8 us, K=512 94.1 vs
            # 137.2, K=1024 100.3 vs 260.1, K=2048 126.8 vs 583.6.
            return None
        if state.aux_kernel_detected:
            values[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = (
                TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT
            )
        if not smem.one_cta_n_edge_tiles(state, values, bm=bm, bn=bn, bk=bk):
            # M-edge, K-tail and double-edge shapes never qualify; skip the
            # projection below.
            return None
        # ``default_config()`` runs the search fixups over the promoted
        # values: an auxiliary edge epilogue's C ring goes to 4 stages, and
        # the AB ring then shortens to the deepest that holds the
        # partial-output store (``_fix_one_cta_n_edge_rings_search_config``; bf16
        # 25216x576x768 + bias: ab=3). Promote the projected rings, where
        # the sample stays persistent on that store.
        projected = _rendered_values(spec, values)
        if projected.get(
            "pid_type"
        ) != "persistent_interleaved" or not smem.one_cta_n_edge_partial_output(
            state, projected, bm=bm, bn=bn, bk=bk
        ):
            return None
        values["tcgen05_ab_stages"] = projected["tcgen05_ab_stages"]
        values["tcgen05_c_stages"] = projected["tcgen05_c_stages"]
        return Config(**values)

    @classmethod
    def _pick(cls, env: CompileEnvironment, device_ir: DeviceIR) -> Config | None:
        state = env.config_spec._cute_tcgen05_config
        if not state.search_enabled or state.device_sm_count <= 0:
            return None
        picked = cls._pick_tile(env, device_ir)
        if (
            state.matmul_leading_work_multiplier <= 1
            or state.has_col_reduction_sink
            or state.kernel_has_atomics
            or state.prologue_active
            or not state.matmul_inputs_tma_provable
        ):
            return picked
        if (
            state.row_reduction_aux_rides_required
            and state.matmul_operands_tma_provable
            and (
                picked is None
                or picked.config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY)
                != TCGEN05_AUX_LOAD_MODE_EPI_TMA
            )
        ):
            # The returned tile and its rows share the same auxiliary
            # loads. Prefer a staged tile so both can use one TMA:
            #     out[z, y, x] = acc * aux
            #     partial[z, y, x.id] = sum(acc * aux, dim=1)
            for candidate in seeds.autotune_seed_configs(state):
                if (
                    candidate.config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY)
                    == TCGEN05_AUX_LOAD_MODE_EPI_TMA
                ):
                    return Config(**_promoted_values(candidate))
        if picked is not None:
            return picked
        if seeds._batched_matrix_edge(state):
            edge = seeds._matrix_reduction_seed_configs(state)
            if edge:
                return edge[0]
        if not state.has_reduction_sink:
            # The base 16-column tile uses a scalar loop on a partial
            # batch matrix. Keep the two-CTA seeds on M edges. With
            # no earlier pick, fit the flat tile to the search bounds.
            extents = state.matmul_compile_time_static_extents
            fragments = facts._matmul_block_fragments(state)
            if (
                state.matmul_has_leading_passthrough
                and state.matmul_output_matches_extents
                and state.flat_edge_tma
                and state.matmul_input_dtype in (torch.float16, torch.bfloat16)
                and extents is not None
                and all(isinstance(v, int) and v > 0 for v in extents)
                and fragments is not None
                and fragments[1].default() < RAGGED_BATCHED_MIN_BLOCK_N
                and not facts._static_full_tiles(
                    state,
                    bm=fragments[0].default(),
                    bn=fragments[1].default(),
                    bk=fragments[2].default(),
                )
            ):
                m, n, k = cast("tuple[int, int, int]", extents)
                if (
                    m % TCGEN05_ONE_CTA_MIN_BLOCK_M
                    and not seeds._batched_matrix_edge(state)
                    # No pair has a seed beside a residual:
                    #     out[z, y, x] = acc + residual[z, y, x]
                    and (
                        not state.exact_shape_aux_kernel_detected
                        or state.matmul_rhs_is_grouped
                        or state.grouped_worklist_smem_facts is not None
                    )
                ):
                    return None
                return cls._narrow_batched_default(
                    env, m, n, k, flat_only=True, fit_search=True
                )
            return None
        if (
            state.matmul_output_matches_extents
            or state.aux_kernel_detected
            or state.matmul_input_dtype not in (torch.bfloat16, torch.float16)
        ):
            return None
        # The narrow base tile would write a partial every 16 columns.
        # If no store is as large as the matrix, use the widest seed
        # for partial[z, y, x.id] = sum(acc, dim=1).
        if CuteTcgen05ClusterM2Heuristic.is_eligible(env, device_ir):
            picked = CuteTcgen05ClusterM2Heuristic.get_seed_config(env, device_ir)
        if picked is None:
            # register_block_size(n) can precede register_block_size(m)
            # even for a loop ordered [batch, m, n].
            widest = 0
            for candidate in seeds.autotune_seed_configs(state):
                tiles = facts._matmul_config_tiles(state, candidate.config)
                bn = tiles and tiles[1]
                if isinstance(bn, int) and bn > widest:
                    picked, widest = candidate, bn
        return Config(**_promoted_values(picked)) if picked is not None else None

    @classmethod
    def _pick_tile(cls, env: CompileEnvironment, device_ir: DeviceIR) -> Config | None:
        spec = env.config_spec
        state = spec._cute_tcgen05_config
        # Only kernels whose pipeline the compiler proved: TMA operands, and
        # the paired-pipeline allocation facts or, for the edge + K-tail
        # family, a plain dense GEMM body (``_edge_k_tail_default``).
        if not spec.tcgen05.matmul_operands_tma_provable:
            if state.prologue_active and state.swap_ab and not state.kernel_has_atomics:
                decode_pro = seeds.swapped_decode_prologue_seed_configs(state)
                if decode_pro:
                    return Config(**_promoted_values(decode_pro[0]))
            if state.cp_async_a_provable:
                return cls._cp_async_a_default(env)
            small = cls._small_matrix_batch_default(env)
            if small is not None or not state.matmul_inputs_tma_provable:
                return small
            unaligned = cls._unaligned_output_split_k_default(env)
            if unaligned is not None or state.kernel_has_atomics:
                return unaligned
            # A tall GEMM over rows no TMA store addresses: the persistent
            # one-CTA tile across N, whose staged store packs each tile's
            # rows into one bulk copy (``seeds.odd_row_tall_seed_configs``),
            # where the base default ran the flat 64x16x16 tile: bf16
            # 51200x85x256 45.1 -> 8.1 us (GB300).
            odd_rows = seeds.odd_row_tall_seed_configs(state)
            return odd_rows[0] if odd_rows else None
        if state.kernel_has_atomics:
            # Every tile below is a pair or a persistent CTA owning several
            # tiles, where codegen refuses atomics beside the warp roles
            # (``reject_atomics_beside_warp_roles``): an atomic kernel keeps
            # the flat base default (the ``cp.async`` tile above is flat, one
            # tile per CTA), as the FFI direct-entry seed does
            # (``full_tile_direct_entry_seed_eligible``).
            return None
        if state.has_col_reduction_sink:
            col_seeds = seeds._matrix_reduction_seed_configs(state)
            if state.matmul_has_leading_passthrough and col_seeds:
                # Keep the first GEMM tile. The widest fitting epilogue on
                # it needs the fewest auxiliary waits and TMA stores.
                return min(
                    (
                        seed
                        for seed in col_seeds
                        if seed.block_sizes == col_seeds[0].block_sizes
                    ),
                    key=lambda seed: (
                        smem.epilogue_subtile_count(state, seed.config) or math.inf
                    ),
                )
            return col_seeds[0] if col_seeds else None
        extents = state.matmul_compile_time_static_extents
        if extents is None or not all(isinstance(v, int) and v > 0 for v in extents):
            return None
        m, n, k = cast("tuple[int, int, int]", extents)
        decode_pro = seeds.swapped_decode_prologue_seed_configs(state)
        if decode_pro:
            return Config(**_promoted_values(decode_pro[0]))
        if state.prologue_active and state.prologue_raw_mode in (
            "tma_shifted",
            "compact_tma",
            "ldg",
        ):
            pro_seeds = seeds._prologue_seed_configs(state)
            if pro_seeds:
                pref = (
                    next(
                        (
                            s
                            for s in pro_seeds
                            if isinstance(bs := s.config.get("block_sizes"), list)
                            and bs[:2] == [256, 256]
                            and s.config.get(TCGEN05_A_SOURCE_CONFIG_KEY)
                            == TCGEN05_A_SOURCE_TMEM
                            and s.config.get("tcgen05_persistence_model")
                            == "clc_persistent"
                        ),
                        None,
                    )
                    if state.prologue_raw_mode in ("compact_tma", "ldg")
                    else None
                )
                if pref is None and state.prologue_raw_mode in ("compact_tma", "ldg"):
                    pref = next(
                        (
                            s
                            for s in pro_seeds
                            if isinstance(bs := s.config.get("block_sizes"), list)
                            and bs[:2] == [256, 256]
                            and s.config.get(TCGEN05_A_SOURCE_CONFIG_KEY)
                            == TCGEN05_A_SOURCE_TMEM
                        ),
                        None,
                    )
                if pref is None:
                    pref = next(
                        (
                            s
                            for s in pro_seeds
                            if isinstance(bs := s.config.get("block_sizes"), list)
                            and bs[:2] == [256, 256]
                        ),
                        pro_seeds[0],
                    )
                return Config(**_promoted_values(pref))
        unit_n = seeds.batched_unit_n_seed_configs(state)
        if unit_n:
            # A batched single column (a decode bmm computed transposed): its
            # flat 128 x 32 tile on an AB ring as deep as the K loop up to
            # four stages (``seeds.batched_unit_n_seed_configs``), where the
            # narrow default keeps two.
            return Config(**_promoted_values(unit_n[0]))
        batch = state.matmul_leading_work_multiplier
        small_grid = batch * cdiv(m, 128) * cdiv(n, 128) < state.device_sm_count
        # A batch of one still proves its batch mode (``((1, 0),)``), and its
        # default takes the narrow one-CTA tiles as for any batch.
        radix = _batched_radix_store(device_ir)
        if radix is not None or (
            batch > 1
            and (min(m, n) < 128 or k % 64 or m % 64 or n % 32)
            and not small_grid
        ):
            if state.prologue_active and radix is None:
                pro_seeds = seeds._prologue_seed_configs(state)
                if pro_seeds:
                    return Config(**_promoted_values(pro_seeds[0]))
            # A head merge fused into a batched store renders from a one-CTA
            # tile's store boxes (the 128-row pairs' epilogue subtiles do
            # not; the direct-entry 256x256 pair, when its seed takes a
            # whole-tile shape before this heuristic, does), and per-batch
            # matrices narrower than 128 rows or columns, not whole in 64
            # rows or 32 columns, or with a K that is not whole in 64-deep
            # k-blocks, fit no large-grid candidate below (each tiles K by
            # 64 over whole tiles).
            return cls._narrow_batched_default(env, m, n, k, radix)
        if small_grid:
            if state.prologue_active:
                for candidate_seed in (
                    *seeds._prologue_seed_configs(state),
                    *seeds.autotune_seed_configs(state),
                ):
                    cand_view = _promotable_seed_view(state, candidate_seed.config)
                    if cand_view is None:
                        continue
                    cand_blocks, _cmi, _cni, cki = cand_view
                    cand_bk = cast("int", cand_blocks[cki])
                    if k % cand_bk == 0:
                        return Config(**_promoted_values(candidate_seed))
                return None
            # Fewer 128x128 tiles than SMs: the 128-row pair with the fewest
            # waves, then the most CTAs (``_small_grid_pair_default``); where
            # no pair serves, the persistent one-CTA tile of a skinny GEMM
            # (``_small_grid_one_cta_default``), else the one-CTA tile
            # splitting K.
            pair = cls._small_grid_pair_default(env, m, n, k, batch)
            if pair is not None:
                return pair
            one_cta_tile = cls._small_grid_one_cta_default(env, m, n, k)
            if one_cta_tile is not None:
                return one_cta_tile
            split_k = cls._split_k_default(env, m, n, k)
            if split_k is not None or state.has_reduction_sink:
                return split_k
            # Of 530 rows no one-CTA tile is whole. Without a pair the default
            # is the flat [128, 16, 16] tile.
            return cls._small_grid_pair_default(env, m, n, k, batch, rows=256)
        batched_aligned_n = cls._batched_aligned_n_default(state)
        if batched_aligned_n is not None:
            return batched_aligned_n
        constraints = state.cluster_m2_search_constraints
        if (
            constraints is not None
            and constraints.allow_edge_k_tail_family
            and state.dense_gemm_facts is not None
            and state.dense_gemm_facts.batch is None
            and state.dense_gemm_facts.plain_epilogue
        ):
            # The edge + K-tail family proves its own schedule (no paired-
            # pipeline facts); the dense GEMM facts prove a plain body beside
            # the warp roles (no atomic, no side store, no scale epilogue),
            # the only one measured on it.
            return cls._edge_k_tail_default(state)
        if state.pipeline_smem_facts is None:
            return None
        # Whole 256x256 tiles already default to the FFI direct-entry pair
        # tile; replace it only where its wave quantization is clearly worse
        # (bf16 8192x768x3072: 96 pair tiles are 1.3 waves of 74 pairs).
        ffi_cost = None
        if seeds.full_tile_direct_entry_seed_eligible(state):
            ffi_cost = (
                cdiv(
                    batch * cdiv(m, 256) * cdiv(n, 256),
                    max(1, state.device_sm_count // 2),
                )
                * 128
                * 256
                * _FFI_REPLACEMENT_MARGIN
            )
        best: tuple[tuple[float, int, int], Config, int] | None = None
        best_tile = (0, 0, 0)
        one_cta = cls._one_cta_candidates(env, m, n, k)
        dense = state.dense_gemm_facts
        for candidate in _tile_candidates(
            state,
            [
                *seeds.autotune_seed_configs(state),
                *one_cta,
                *cls._pair_m_edge_candidate(env, m, n, k),
                # (a batch's aligned widths are the default's only in the regime
                # the batched model was measured in: ``_batched_aligned_n_default``,
                # and an epilogue that adds a residual or a bias row, or applies an
                # elementwise op, keeps the tile it was measured with: its aligned
                # widths are the search's, ``DenseGemmFacts.extended_epilogue``)
                *(
                    seeds.dense_aligned_n_seed_configs(state)
                    if dense is None
                    or (dense.batch is None and not dense.extended_epilogue)
                    else ()
                ),
                # and, for an N under 128 columns, the search's clipped width
                # that covers it (``seeds.dense_aligned_n_search_seed_configs``):
                # no wider tile covers it better (``_aligned_n_efficiency``)
                *(
                    seeds.dense_aligned_n_search_seed_configs(state)
                    if n < 128
                    and dense is not None
                    and dense.batch is None
                    and not dense.extended_epilogue
                    else ()
                ),
            ],
            n_edge_one_cta=one_cta,
        ):
            cost = (
                candidate.waves
                * (candidate.bm // candidate.cluster_m)
                * candidate.bn
                / candidate.efficiency
            )
            # Deeper AB rings and the 64-deep K tile (nvjet's staging) on ties.
            key = (cost, -candidate.stages, candidate.bk)
            if best is None or key < best[0]:
                best = (key, candidate.seed, candidate.waves)
                best_tile = (candidate.bm, candidate.bn, candidate.bk)
        if best is None or (ffi_cost is not None and best[0][0] >= ffi_cost):
            if ffi_cost is None:
                if bool(state.row_stats_stage_block_sizes) and (
                    m < 128 or state.swap_ab_nodes or state.prologue_active
                ):
                    # A row-stats-fissioned skinny-M wide-N GEMM (m < 128, or
                    # swapped skinny-M) or Stage-1 operand-prologue GEMM fits
                    # no plain-GEMM pair tile above; promote its first validated
                    # seed whose K packet divides k instead of falling back to
                    # an invalid non-tcgen05 generic tile (e.g. bn=8, bk=16).
                    prefer_one_cta = m < 128 or bool(state.swap_ab_nodes)
                    for candidate_seed in (
                        *seeds.one_cta_aligned_n_seed_configs(state),
                        *seeds.autotune_seed_configs(state),
                    ):
                        if (
                            prefer_one_cta
                            and candidate_seed.config.get("tcgen05_cluster_m", 1) != 1
                        ):
                            continue
                        cand_view = _promotable_seed_view(state, candidate_seed.config)
                        if cand_view is None:
                            continue
                        cand_blocks, _cmi, _cni, cki = cand_view
                        cand_bk = cast("int", cand_blocks[cki])
                        if k % cand_bk == 0:
                            return Config(**_promoted_values(candidate_seed))
                return None
            staged_row = cls._direct_entry_staged_row(state)
            if batch == 1:
                return staged_row
            seed = (
                staged_row
                if staged_row is not None
                else seeds.full_tile_direct_entry_seed_config(state)
            )
            return (
                None if seed is None else Config(**_batch_slowest(state, seed.config))
            )
        values = _promoted_values(best[1])
        if ffi_cost is not None:
            # The base default is the FFI direct-entry config; normalization
            # (``_fix_target1_tvm_ffi_search_config``) restores it unless the
            # promoted values turn its controls off.
            values[TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY] = False
            values[TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY] = False
            values[TCGEN05_LAYOUT_STRATEGY_CONFIG_KEY] = (
                Tcgen05LayoutStrategy.DEFAULT.value
            )
            for key in TCGEN05_LAYOUT_OVERRIDES_KEYS:
                values[key] = None
        pipeline_facts = state.pipeline_smem_facts
        assert pipeline_facts is not None
        many_tiles = best[2] >= _TMA_STORE_MIN_WAVES
        bm, bn, bk = best_tile
        # An output-edge epilogue with register auxiliary loads stores every
        # tile through TMA after the accumulator wait (``post_acc_wait``: the
        # partial-output store, see ``cute_mma``), where the rings hold its
        # row stages; any other placement keeps the fringe tiles, or every
        # tile, on the SIMT store (one 16-bit element per thread and
        # instruction). Inductor corpus on B200, + bias, of the ATen GEMM,
        # 256x256 pairs, SIMT store -> partial-output store: 32768x576x192
        # (6 tiles per pair) 0.50 -> 1.02, 25216x2304x768 (13) 0.69 -> 1.02,
        # 4096x30000x128 (26, the staged row) 0.79 -> 0.90, 32768x30528x128
        # (52, the staged row on the hybrid store) 0.93 -> 1.03.
        partial_output = False
        if (
            state.aux_kernel_detected
            and not values.get(TILE_N_KEY)
            and not facts._static_full_tiles(state, bm=bm, bn=bn, bk=bk)
        ):
            post: dict[str, Any] = {
                **values,
                TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY: (
                    TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT
                ),
            }
            if smem.simt_aux_partial_output_fits(
                state,
                post,
                bm=bm,
                bn=bn,
                bk=bk,
                cluster_m=cast("int", values.get("tcgen05_cluster_m", 1)),
                ab_stages=cast("int", values.get("tcgen05_ab_stages", 2)),
                c_stages=cast("int", values.get("tcgen05_c_stages", 2)),
            ):
                values = post
                partial_output = True
        staged_row = False
        if (
            not partial_output
            and many_tiles
            and k // bk <= _EPILOGUE_BOUND_MAX_K_TILES
            and values.get("tcgen05_cluster_m", 1) == 2
            and not values.get(TILE_N_KEY)
            # a column-major output reads its rows per subtile, unstaged
            and repair.promoted_row_epilogue(state)
        ):
            # With at most two K tiles per output tile the epilogue bounds the
            # pair, and loading a bias row from global memory per subtile
            # leaves its latency on every subtile; ``pre_acc_wait`` stages the
            # promoted row once per tile (the partial-output check above
            # skips static full tiles, so they reach this too). Beside a row
            # stage the hybrid TMA store is admitted through ``c_stages_fits``
            # alone (``output_edge_tma_store_smem_fits`` refuses row stages),
            # which costs one AB stage: the deepest ring it admits that also
            # fits the stage. Inductor corpus on B200, 256x256x64 pairs + bf16
            # bias, post ab6 -> pre ab5 (measured before the partial-output
            # store took the edge tiles): 4096x30000x128 (26 tiles per pair)
            # 136 -> 98 us, 32768x30528x128 746 -> 596 us; static full
            # 256x128 tiles, post ab8 -> pre ab7: promoted bias 65536x1152x128
            # 44.3 -> 42.0 us; at K=768 the shallower ring costs 0-4%, and
            # below 16 tiles per pair the SIMT store wins (32768x576x128: 36.9
            # us SIMT, 51.3 staged beside the TMA store).
            c_stages = cast("int", values.get("tcgen05_c_stages", 2))
            for depth in range(cast("int", values.get("tcgen05_ab_stages", 2)), 1, -1):
                fits = {"bm": bm, "bn": bn, "bk": bk, "cluster_m": 2}
                if smem.c_stages_fits(
                    state, **fits, ab_stages=depth, c_stages=c_stages, has_source_c=True
                ) and smem.rowvec_aux_stage_fits(
                    state, **fits, ab_stages=depth, c_stages=c_stages
                ):
                    values[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = (
                        TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
                    )
                    values["tcgen05_ab_stages"] = depth
                    staged_row = True
                    break
        if (
            many_tiles
            and not partial_output
            and not staged_row
            and values.get(TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY)
            == TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
            and pipeline_facts.rows
            and all(row.itemsize == 2 for row in pipeline_facts.rows)
            and not facts._static_full_tiles(state, bm=bm, bn=bn, bk=bk)
        ):
            # On an output edge a ``pre_acc_wait`` bias row the partial-output
            # store does not fit (five or more unpromoted 16-bit rows: 512 B a
            # row beside the 256x256x64 pair's six stages) keeps every tile on
            # the predicated SIMT store (``output_edge_tma_store_smem_fits``
            # refuses the hybrid TMA store beside row stages); ``post_acc_wait``
            # stores the full tiles through TMA. The TMA store wins from 16
            # tiles per CTA (pair) on: ``acc + r0..r4[cols]`` 16384x30528x768
            # 3284 -> 2539 us; 256x256x64 ab6 pairs + bf16 bias, of cuBLAS,
            # SIMT -> full-tile TMA store: 104 tiles per pair
            # (16384x30528x768) 0.63 -> 0.92, 26 (4096x30000x128) 0.41 ->
            # 0.52; 13 (25216x2304x768) 0.67 -> 0.61, 6 (32768x576x192) 0.50
            # -> 0.29.
            values[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = (
                TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT
            )
        waves = best[2]
        staged_aux = False
        if (
            surface.epi_tma_search_enabled(state)
            # Keep rank-2 boolean-mask-only kernels on their measured 2/3-group
            # SIMT default (rank-3 batched masks and companion-residual rings
            # keep their existing epi_tma defaults, while aligned rank-2 masks
            # remain available on the autotune search surface and seeds).
            and (
                len(pipeline_facts.ring_aux_itemsizes)
                > pipeline_facts.rank2_bool_ring_aux_count
            )
            # A math-bound epilogue gains nothing from the staged loads and
            # loses an AB stage to their ring (GELU backward's erf and exp,
            # 16384x4096x1024: 0.33 of the ATen GEMM on SIMT loads, 0.29
            # staged).
            and not pipeline_facts.epilogue_transcendental
            and values.get("tcgen05_cluster_m", 1) == 2
            and not values.get(TILE_N_KEY)
            and facts._static_full_tiles(state, bm=bm, bn=bn, bk=bk)
            and (staged := cls._epi_tma_aux_values(env, values, k=k)) is not None
        ):
            # The ring may narrow the tile: the grouping below reads its tiles.
            values = staged
            staged_aux = True
            view = facts._matmul_config_view(state, values)
            assert view is not None
            bn = cast("int", view[0][view[2]])
            waves = cdiv(
                batch * cdiv(m, bm) * cdiv(n, bn), max(1, state.device_sm_count // 2)
            )
        if state.aux_kernel_detected and facts._has_any_matmul_fact_edge_tile(
            state, values
        ):
            # An output-edge auxiliary GEMM walks its tiles in groups of M
            # tiles: 32 on long N sweeps (at least 32 N tiles: a group's A,
            # 12.6 MB at K=768, stays resident in L2 while the group sweeps N,
            # so B is re-read once per 32 M tiles), 4 on short ones (a wave
            # then covers every N tile of a few M tiles); a group as tall as
            # the M tiles decodes the plain raster. Inductor corpus on B200, +
            # bias, of the ATen GEMM, plain / grouped (4) / grouped (8) /
            # grouped (32): 16384x30528x768 0.96 / - / 0.94 / 0.98,
            # 32768x30528x768 0.86 / - / 0.94 / 0.96; 25216x2304x768 (9 N
            # tiles) 1.02 / 1.10 / 1.09 / 1.06, 32768x576x192 (3) 1.02 / 1.07
            # / 1.06 / -. Not measured past K=768, where a group's A panel
            # outgrows L2 (67 MB at K=4096).
            assert state.matmul_block_ids is not None
            groupings: list[object] = list(
                values.get("l2_groupings") or [1] * len(spec.l2_groupings)
            )
            grouping = long_n_sweep_l2_grouping(
                cdiv(n, bn), short=_SHORT_N_SWEEP_L2_GROUPING
            )
            groupings[
                spec.l2_groupings.block_id_to_index(state.matmul_block_ids[0])
            ] = grouping if cdiv(m, bm) > grouping else 1
            values["l2_groupings"] = groupings
        elif (
            waves > 1
            and len(spec.l2_groupings) == 1
            and values.get("l2_groupings", [1])
            in ([1], [TCGEN05_TWO_CTA_SEED_L2_GROUPING])
        ):
            # The proved-schedule seeds walk the grid ungrouped or by the
            # seed grouping; a multi-wave default needs the grouped raster so
            # concurrent tiles share their A/B panels in L2 (bf16
            # 10240x2560x4096 on 256x128 pair tiles: 0.80 -> 1.05 of cuBLAS),
            # and a long N sweep groups 32 M tiles
            # (``long_n_sweep_l2_grouping``; plain 16384x30528x768, which
            # takes this branch: 0.92 grouped by 4, 0.96 by 32; the direct
            # entry's 8192x32000x1024 + bias: 0.95 by 8, 1.00 by 32): the
            # group's A panels stay resident in L2. Staged exact-shape operands stream through
            # L2 beside them, so such a sweep groups 8 (eleven residuals on
            # 256x128 pairs, grouped by 32 / 8: 16384x4096x4096 0.74 / 0.85,
            # 4096x16384x4096 0.80 / 0.83, 4096^3 0.85 / 0.86; three, 4096^3:
            # 1.01 / 1.00).
            values["l2_groupings"] = [
                long_n_sweep_l2_grouping(
                    cdiv(n, bn),
                    short=TCGEN05_TWO_CTA_SEED_L2_GROUPING,
                    long=_STAGED_AUX_LONG_N_SWEEP_L2_GROUPING
                    if staged_aux
                    else TCGEN05_LONG_N_SWEEP_L2_GROUPING,
                )
            ]
        if pipeline_facts.epilogue_transcendental or (
            # An exact-shape operand read on registers over a short K loop
            # bounds the pair by its epilogue too (B200, of the ATen GEMM:
            # 8192x4096x1024 + a boolean mask 1.13 -> 1.26, 8192x2048x512 +
            # two masks 0.76 -> 0.94); over a long one the AB stages the
            # second group's rings take cost more (32128x512x8192 + two FP32
            # operands, one CTA: 0.91 -> 0.85).
            pipeline_facts.exact_aux_itemsizes
            and values.get("tcgen05_cluster_m", 1) == 2
            and values.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY)
            in (None, TCGEN05_AUX_LOAD_MODE_SIMT)
            and cdiv(k, bk) <= _REGISTER_OPERAND_MAX_K_TILES
        ):
            # A full-tile GELU store can replace the base default by
            # splitting the work across two groups. A row sum alongside
            # it keeps one group. Keep the base default there, before
            # search repairs two groups to one. Edge tiles already use
            # a single group and keep their own tile choice.
            if pipeline_facts.exchange_bytes and not state.aux_kernel_detected:
                tile = _rendered_values(spec, values)
                tile[TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY] = 2
                if repair.epi_warp_groups_schedule_refusal(state, tile) is None:
                    return None
            values = cls._multi_group_epilogue_values(env, values, pipeline_facts, k=k)
        if batch > 1 and values.get("tcgen05_cluster_m", 1) == 2:
            # (ungrouped: this overrides the M-tile grouping chosen above;
            # the small-grid pairs, about one wave, keep their walk)
            values = _batch_slowest(state, values)
        return Config(**values)

    @staticmethod
    def _multi_group_epilogue_values(
        env: CompileEnvironment,
        values: dict[str, Any],
        pipeline_facts: Tcgen05PipelineSmemFacts,
        *,
        k: int,
    ) -> dict[str, Any]:
        """Two epilogue warp groups for an epilogue that outlasts the tile's
        MMA -- a transcendental op (``epilogue_transcendental``: erf, exp,
        tanh, ...), or an exact-shape operand on the register loads over a
        short K loop (see ``_pick``) -- at the deepest AB ring that fits
        beside their C rings, where the search fixups keep them (the
        standard static-full TMA-store epilogue); beside an exact-shape
        operand, 32-column subtiles whose operand a register ring reads
        ahead, and over a short K loop the AB ring capped
        (``_ring_ab_stage_cap``) and a third group
        (``_SHORT_K_EPI_WARP_GROUPS``). A kernel without auxiliary loads has
        no operand for the ring and keeps the two groups alone, unless it
        stores row reductions or scatters its rows from the epilogue, which
        runs one group.

        One warp per scheduler issues the exact erf/exp polynomials one
        dependent step at a time, and waits each subtile's operand load; a
        second group overlaps two subtiles. B200, GELU backward (erf, exp),
        16384x4096x1024 on the 256x256 pair, of the ATen GEMM, 64-column
        subtiles without the ring: one group 0.33, two 1.02 (ab 6 -> 5; ab 4
        1.03, three groups at ab 4 0.75, four at ab 3 0.64)."""
        spec = env.config_spec
        two = _two_group_values(spec, values)
        if two is None:
            return values
        if (
            not spec._cute_tcgen05_config.aux_kernel_detected
            # (not beside row-scatter sinks, ``no_output_ring``, whose
            # ``exchange_bytes`` are 0: their walk stores from registers,
            # ``tcgen05.row_scatter_epilogue``, without the TMA-store
            # epilogue that code generation needs for a second group,
            # ``cute_mma``. The ring below drops the heuristic for them.)
            and not pipeline_facts.no_output_ring
        ):
            # No auxiliary operand for the ring below to read ahead
            # (``gelu(acc)``): its ``pre_acc_wait`` is an ``InvalidConfig``
            # for such a kernel under either normalization, not a sample the
            # fixups repair, and raised from here it would drop the heuristic
            # and leave the base default. B200, bf16, untuned, us per launch
            # under GELU / SiLU / tanh, that default -> the two groups. The
            # direct-entry 256x256 pair on one group -> the 256x128 pair:
            # 8192x768x3072 53.4 -> 38.7 / 50.9 -> 38.8 / 50.4 -> 39.3,
            # 8192x768x8192 149.1 -> 110.4 / 146.3 -> 111.6 / 145.9 -> 111.4.
            # The flat 128x16x16 tile -> the 256x128 pair: 32768x384x192 47.1
            # -> 17.0 / 46.5 -> 14.5 / 46.7 -> 14.5; -> the one-CTA 128x256
            # tile: 25216x768x192 71.5 -> 23.6 / 71.1 -> 19.3 / 72.0 -> 19.1.
            return two

        def admitted(
            candidate: dict[str, Any], groups: int, cap: int | None
        ) -> dict[str, Any] | None:
            """``candidate`` at ``groups`` groups with the rings the search
            fixups keep (the 32-column subtiles, ``pre_acc_wait``, at least
            one subtile read ahead), its AB ring at most ``cap``; ``None``
            where they drop any."""
            candidate = {**candidate, TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY: groups}
            rendered = _rendered_values(spec, candidate)
            if not (
                rendered.get(TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY) == groups
                and rendered.get(TCGEN05_EPI_SUBTILE_N_CONFIG_KEY)
                == _PREFETCH_EPI_SUBTILE_N
                and rendered.get(TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY)
                == TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
                and rendered.get(TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY, 0) >= 1
            ):
                return None
            for key in (TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY, "tcgen05_c_stages"):
                candidate[key] = rendered[key]
            candidate["tcgen05_ab_stages"] = (
                rendered["tcgen05_ab_stages"]
                if cap is None
                else min(rendered["tcgen05_ab_stages"], cap)
            )
            return candidate

        # An exact-shape operand the chain reads per subtile: each group's
        # read of it lands right before its first use, so the transcendental
        # chain waits a global load per subtile (ncu: the first use of the
        # loaded operand is the top stall). 32-column subtiles give each
        # group four of a 256-column tile, and a register ring
        # (``tcgen05_aux_prefetch_subtiles``) reads them ahead, from before
        # the accumulator wait: two ahead under two transcendental ops, one
        # under one or none (a boolean mask, 8192x4096x1024: 1.32 of the ATen
        # GEMM one ahead, 1.28 unread ahead). B200, of the ATen GEMM, two
        # groups: GELU backward (erf, exp) 32768x1024x256 0.78 -> 0.93 (a
        # one-deep ring 0.85, three-deep 0.86), 25216x768x192 (one-CTA
        # 128x256) 0.76 -> 0.88, 401408x512x128 0.82 -> 0.94, 6272x4096x1024
        # 0.84 -> 0.95, 8192x4096x1024 0.97 -> 1.04; tanh-GELU backward
        # 4096x8192x2048 1.23 -> 1.27 one-deep (1.19 two-deep), 8192x3072x768
        # (256x128) 0.81 -> 0.92; SiLU backward (sigmoid) 32768x384x192 0.71
        # -> 0.77.
        ring: dict[str, Any] = {
            **two,
            TCGEN05_EPI_SUBTILE_N_CONFIG_KEY: _PREFETCH_EPI_SUBTILE_N,
            TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY: TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT,
            # one ahead beside a boolean mask (GELU backward under a dropout
            # mask, 8192x4096x1024 on two groups: 133 us one ahead, 145 us
            # two; beside a second bf16 operand instead two ahead keeps
            # 140 us against 149 us)
            TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY: 1
            if len(pipeline_facts.exact_aux_itemsizes)
            > (
                len(pipeline_facts.ring_aux_itemsizes)
                - pipeline_facts.rank2_bool_ring_aux_count
            )
            else max(
                1, min(_PREFETCH_SUBTILES, pipeline_facts.epilogue_transcendental_ops)
            ),
        }
        if admitted(ring, 2, None) is None:
            return two
        cap = _ring_ab_stage_cap(spec._cute_tcgen05_config, pipeline_facts, ring, k=k)
        two_groups = admitted(ring, 2, cap)
        assert two_groups is not None
        if cap is None:
            return two_groups
        # Where the capped AB ring leaves the MMA idle anyway (a short K
        # loop: ``_ring_ab_stage_cap``), a third group overlaps a third
        # subtile's math. B200, of the ATen GEMM, two -> three groups:
        # GELU backward 25088x2048x512 0.93 -> 1.11, 100352x1024x256 1.00 ->
        # 1.13, 401408x512x128 0.97 -> 1.14, 32768x1024x256 0.97 -> 1.05,
        # one-CTA 25216x768x192 0.91 -> 1.00, 256x128 8192x3072x768 0.91 ->
        # 0.98; SiLU backward 32768x384x192 0.82 -> 1.00. It costs 1-3% where
        # the MMA weighs more: 16 k-blocks at N=4096 (16384x4096x1024 1.19 ->
        # 1.16, 8192x4096x1024 1.16 -> 1.15), one-CTA 25216x3072x768 1.10 ->
        # 1.06. Four groups: 0.89 at 25088x2048x512.
        return admitted(two_groups, _SHORT_K_EPI_WARP_GROUPS, cap) or two_groups

    @classmethod
    def exposed_epilogue_seed_configs(cls, env: CompileEnvironment) -> list[Config]:
        """The role-local 256x256 pair on two epilogue warp groups, as a seed
        for a GEMM that keeps the FFI direct-entry pair as its default and
        applies an exact ``erf`` (a GELU) to its accumulator, over a K loop
        and a grid within the measured ones (``_EXPOSED_ERF_MAX_K``,
        ``_EXPOSED_ERF_MAX_TILES_PER_PAIR``); nothing for any other kernel.

        ``_pick`` leaves whole 256x256-tile shapes to the direct entry
        unless a candidate's wave-quantized cost is below 0.9 of its own
        (``_FFI_REPLACEMENT_MARGIN``). The direct entry's explicit epilogue
        tile runs one group, so no seed of a kernel that keeps it carries
        the second group that ``_multi_group_epilogue_values`` gives a
        default the heuristic promotes. One group of four warps takes a
        finished tile out of TMEM, applies the chain and stores it; a second
        group halves that only where nothing else overlaps it. A tile's
        epilogue runs beside the pair's next K loop, which hides it while
        the epilogue is the shorter of the two, and the pair's last tile has
        no K loop behind it. So the exact ``erf`` (the libdevice form, per
        element) is exposed on every tile whose K loop it outlasts and on
        one tile per pair otherwise: a share of the launch that shrinks as
        the K loop and the tiles per pair grow. B200, 16-bit operands, two
        tiles per pair, in us, the direct entry / the seed below on one
        group / on two / on three: 1536x6144x1536 34.6 / 34.2 / 24.8 / 26.4,
        2048x4096x2048 37.1 / 36.2 / 30.9 / 31.1, 3072^3 53.5 / 50.6 / 42.4
        / 47.2.

        The gate keeps to that range: K=3072 and two tiles per pair are the
        largest measured, not where the gain was seen to end, and by the
        mechanism a shorter K loop or a single tile per pair exposes more of
        the epilogue (K below 1536 and one tile per pair were not measured).
        Beyond the bounds nothing was measured on this chain: a two-output
        ``fast_math`` bias + GELU at K=4096 on one tile per pair gained
        5-7%, a SiLU at K=4096 on ten nothing measurable. By the mechanism
        the exposed share only shrinks there: a longer K loop hides more of
        the tiles' epilogues, until the pair's last tile alone is exposed (at
        a K which three kernels of two tiles per pair do not place), and
        that tile is one in three or more on more tiles per pair. The tiles
        per pair are counted on the SMs the persistent launch keeps
        (``persistent_reserved_sms``).

        Of the 256x256 pair candidates of ``_pick`` (``_tile_candidates``)
        at the deepest AB ring and, there, the 64-deep K tile, the twin of
        the first whose second group the search fixups keep, at the rings
        they keep beside it (``_two_group_values``), so the search times
        both; nothing where they keep it for none. The direct entry stays
        the default; the caller ranks the seed first for the search.
        """
        spec = env.config_spec
        state = spec._cute_tcgen05_config
        pipeline_facts = state.pipeline_smem_facts
        if (
            # A default a heuristic promoted: the tile ``_pick`` takes in
            # the direct entry's place, which has its two groups
            # (``_multi_group_epilogue_values``; bf16 8192x768x3072), and
            # those beside which nothing was measured, a small grid's pair
            # and a batched GEMM's direct entry walking its batches slowest
            # (each of the two fails another term as well: no direct entry;
            # no second group, which needs a rank-2 matmul).
            spec.compiler_default_config is not None
            or pipeline_facts is None
            or not pipeline_facts.epilogue_erf
            # the approximate erf: not measured on a lone output
            or env.settings.fast_math
            # an auxiliary operand's chain was measured beside the defaults
            # the heuristic promotes only (``_multi_group_epilogue_values``)
            or pipeline_facts.has_auxiliary_loads
            # Row-reduction sinks require a single group of four warps.
            or pipeline_facts.exchange_bytes
            # row-scatter sinks: no TMA-store epilogue for the seed's second
            # group (``_multi_group_epilogue_values``). The term stands for
            # the sinks themselves: today such a kernel has no direct entry
            # either, and its facts record no ``epilogue_erf``.
            or pipeline_facts.no_output_ring
            or not surface.epilogue_group_search_enabled(state)
            # whole 256x256 tiles of static extents, on a grid the pair fills
            or not seeds.full_tile_direct_entry_seed_eligible(state)
            # (the tiles per pair are counted against the SMs)
            or state.device_sm_count <= 0
        ):
            return []
        m, n, k = cast("tuple[int, int, int]", state.matmul_compile_time_static_extents)
        # The K extent itself: a candidate's own k-block count would let the
        # 128-deep K tile through at twice the K.
        if k > _EXPOSED_ERF_MAX_K:
            return []
        # The tiles each pair runs, on the pairs of the SMs the persistent
        # launch keeps (``persistent_reserved_sms``; it runs one pair at
        # least, ``get_max_active_clusters``). ``_TileCandidate.waves``,
        # which ``_pick`` ranks tiles by, counts every SM.
        slots = max(1, (state.device_sm_count - state.persistent_reserved_sms) // 2)
        tiles = (
            state.matmul_leading_work_multiplier
            * cdiv(m, TCGEN05_TWO_CTA_BLOCK_M)
            * cdiv(n, TCGEN05_TWO_CTA_BLOCK_N)
        )
        if cdiv(tiles, slots) > _EXPOSED_ERF_MAX_TILES_PER_PAIR:
            return []
        pairs = [
            candidate
            for candidate in _tile_candidates(state, seeds.autotune_seed_configs(state))
            if (candidate.cluster_m, candidate.bm, candidate.bn)
            == (2, TCGEN05_TWO_CTA_BLOCK_M, TCGEN05_TWO_CTA_BLOCK_N)
            and not candidate.seed.config.get(TILE_N_KEY)
        ]
        if not pairs:
            return []
        # The deepest AB ring, then the 64-deep K tile, as ``_pick``. Two
        # seeds can stand there, in either order (bf16 2048x4096x3072, six
        # stages): the role-local pair's own
        # (``seeds._paired_pipeline_seed_configs``) and the 2x1 twin of the
        # deep 2x2 seed (``seeds.autotune_seed_configs``, from
        # ``_plain_cluster_n2_seed_config(deep=True)``). The latter names no
        # layout strategy, FFI launch or role coordinates, so promoted over
        # the default it keeps the direct entry's explicit epilogue tile, on
        # which the fixups drop a second group. The seed is the two-group
        # twin of the first that keeps it.
        deepest = min((-candidate.stages, candidate.bk) for candidate in pairs)
        for candidate in pairs:
            if (-candidate.stages, candidate.bk) != deepest:
                continue
            two = _two_group_values(spec, candidate.seed.config)
            if two is not None:
                return [Config(**two)]
        return []
