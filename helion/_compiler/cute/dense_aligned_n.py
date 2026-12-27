"""Aligned physical N tiles behind ordinary power-of-two public carriers."""

from __future__ import annotations

from dataclasses import dataclass
import functools
import math
from typing import TYPE_CHECKING
from typing import cast

import torch

from ..inductor_matmul import ReducedGrid
from .epilogue_fanout import FANOUT_CONFIG_KEY
from .one_cta_pipeline import one_cta_pipeline_defaults
from .pipeline_smem import TCGEN05_SMEM_AWARE_MAX_AB_STAGES
from .pipeline_smem import Tcgen05PipelineSmemFacts
from .pipeline_smem import deepest_fitting_ab_stages
from .pipeline_smem import max_one_cta_pipeline_ab_stages
from .pipeline_smem import paired_pipeline_max_ab_stages
from .pipeline_smem import pipeline_smem_bytes
from .pipeline_smem import row_reduction_partials_take
from .strategies import TCGEN05_LAYOUT_OVERRIDES_KEYS
from .strategies import TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY
from .strategies import TCGEN05_STRATEGY_CONFIG_KEY
from .strategies import TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY
from .strategies import Tcgen05PersistenceModel
from .strategies import Tcgen05Strategy
from .tcgen05_constants import TCGEN05_ALIGNED_N_MN_B_ROW_BYTES
from .tcgen05_constants import TCGEN05_AUX_LOAD_MODE_CONFIG_KEY
from .tcgen05_constants import TCGEN05_AUX_LOAD_MODE_EPI_TMA
from .tcgen05_constants import TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY
from .tcgen05_constants import TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
from .tcgen05_constants import TCGEN05_AUX_STAGE_COUNT_DEFAULT
from .tcgen05_constants import TCGEN05_AUX_STAGES_CONFIG_KEY
from .tcgen05_constants import TCGEN05_CLC_MAX_GRID_CLUSTERS
from .tcgen05_constants import TCGEN05_CLC_SCHEDULER_SMEM_BYTES
from .tcgen05_constants import TCGEN05_EPI_SUBTILE_N_CONFIG_KEY
from .tcgen05_constants import TCGEN05_EPI_TMA_AUX_STAGE_COUNT_CHOICES
from .tcgen05_constants import TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY
from .tcgen05_constants import TCGEN05_MN_B_64B_ATOM_STREAM_COST
from .tcgen05_constants import TCGEN05_ODD_WIDTH_SUBTILE_N
from .tcgen05_constants import TCGEN05_ONE_CTA_MAX_BLOCK_M
from .tcgen05_constants import TCGEN05_ONE_CTA_MIN_BLOCK_M
from .tcgen05_constants import TCGEN05_PAIR_TILE_FIXED_KBLOCKS
from .tcgen05_constants import TCGEN05_PAIR_TILE_HBM_RATIO
from .tcgen05_constants import TCGEN05_PAIR_TILE_STREAM_RATIO
from .tcgen05_constants import TCGEN05_PLAIN_NARROW_SUBTILE_BLOCK_NS
from .tcgen05_constants import TCGEN05_PLAIN_NARROW_SUBTILE_N
from .tcgen05_constants import TCGEN05_ROW_LOOKAHEAD_SLOTS
from .tcgen05_constants import TCGEN05_SPLIT_K_MIN_SLICE_K_TILES
from .tcgen05_constants import TCGEN05_SPLIT_K_SEARCH_CHOICES
from .tcgen05_constants import TCGEN05_TRANSPOSED_PRODUCT_MIN_GAIN
from .tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_M
from .tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_N
from .tcgen05_constants import TCGEN05_TWO_CTA_PAIR128_ONE_WAVE_BLOCK_NS
from .tcgen05_constants import TCGEN05_TWO_CTA_SIXTEEN_BIT_MAX_K_TILES
from .tcgen05_constants import tcgen05_odd_width_subtile
from .tcgen05_constants import tcgen05_pdl_l2_warmup_kblocks
from .tcgen05_constants import tcgen05_plain_narrow_subtile_covers_n
from .tcgen05_constants import tcgen05_round_up_smem_bytes
from .tcgen05_constants import tcgen05_two_cta_max_k_tiles

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from .dense_gemm import DenseGemmFacts
    from .tcgen05_constants import Tcgen05RowvecAuxFacts
    from .tcgen05_constants import Tcgen05RowvecAuxRow


TILE_N_KEY = "tcgen05_tile_n"
SWAP_AB_KEY = "tcgen05_swap_ab"
ALIGNED_N_CHOICES = tuple(n for n in range(64, 257, 16) if n & (n - 1))
# The single-CTA aligned-N family also admits 48 columns (carrier 64):
# between 32 columns (spills past one wave above 4864 columns on 152 SMs)
# and 64 columns (63% wave fill at 6144), 64x48x64 fills 128 CTAs in one
# wave (bf16 64x6144x4096: 11.15 -> 10.23 us, cuBLAS 10.18, GB300).
ONE_CTA_ALIGNED_N_CHOICES = (48, *ALIGNED_N_CHOICES)
# N-paired aligned-N CTA-pair tile widths: two identical ``width // 2``
# CtaGroup.TWO UMMA subtiles sharing each A stage (e.g. 352 = 2 x 176 on
# swapped 6144x1000x4096: 24x3 = 72 pairs = 1 wave, reading the 50 MB weight
# matrix 3x instead of 4x). Carrier block_n is 512.
N_PAIRED_ALIGNED_N_CHOICES: tuple[int, ...] = tuple(
    2 * n for n in ALIGNED_N_CHOICES if n >= 144
)
ALL_PAIR_ALIGNED_N_CHOICES: tuple[int, ...] = (
    *ALIGNED_N_CHOICES,
    *N_PAIRED_ALIGNED_N_CHOICES,
)
ALL_ALIGNED_N_CHOICES: tuple[int, ...] = (
    *ONE_CTA_ALIGNED_N_CHOICES,
    *N_PAIRED_ALIGNED_N_CHOICES,
)


def carrier_n(physical_n: int) -> int:
    return 1 << (physical_n - 1).bit_length()


def dense_aligned_n_fp8_general_pair256(
    input_dtype: torch.dtype, *, extended_epilogue: bool
) -> bool:
    """Whether an FP8 GEMM uses the 256-row CTA-pair aligned-N path
    (``bm=256, bk=128``): general fused epilogues (``extended_epilogue=True``)
    only, leaving plain and scale-only FP8 GEMMs on the 128-row pair."""
    return input_dtype == torch.float8_e4m3fn and extended_epilogue


def dense_aligned_n_block_m(input_dtype: torch.dtype) -> int | None:
    """Default pair M of the family: the paired M128 FP8 instruction (64 rows
    per CTA; general FP8 fused epilogues also admit the M256 pair via
    ``dense_aligned_n_block_ms``), or the paired M256 instruction for 16-bit
    inputs (128 rows per CTA)."""
    if input_dtype == torch.float8_e4m3fn:
        return 128
    if dense_aligned_n_sixteen_bit(input_dtype):
        return TCGEN05_TWO_CTA_BLOCK_M
    return None


def dense_aligned_n_block_ms(
    input_dtype: torch.dtype,
    *,
    n: int,
    output_column_major: bool,
    plain_epilogue: bool,
    extended_epilogue: bool = False,
    m_paired: bool = False,
) -> tuple[int, ...]:
    """Every pair M of the family, the default (``dense_aligned_n_block_m``)
    first. FP8 general fused epilogues (``extended_epilogue=True``) also run
    the 256-row CTA pair (``bm=256, bk=128``), leaving plain and scale-only
    FP8 GEMMs on the 128-row pair. A plain 16-bit pair over a row-major output
    whose N one pair tile spans (at most 256 columns) also runs the paired M128
    instruction, each CTA 64 rows of the tile (as the 128-row pairs of
    ``tcgen05_config.repair.plain_pair128_widths`` do, plain GEMMs only),
    where the 256-row pairs read A once per N tile but quantize M or the wave
    badly. bf16 25216x192x768
    (GB300, CUDA graphs over cold inputs, cuBLAS 10.47 us): 197 pairs of
    128x192 (one N tile: A read once) 10.14 us, 99 of 256x192 11.28 us (two
    rounds on 76 pairs for 1.3 rounds of work), 394 of the 128-row pair at
    128 + 64 columns (A read twice) 11.31 us.

    So does a plain 16-bit pair over a column-major output (the transposed
    product's out.T) at any N, where its CTA's last tile stages its
    16-column subtiles at once (``cute_mma``'s
    ``tcgen05_last_tile_staging``) instead of storing them in 16-column
    rounds. bf16 1000x1024xK transposed (out.T: 1024 x 1000) runs cuBLAS's
    swapped tile, 72 pairs of 128x112 (each CTA streams 64 + 56 operand
    rows per K step), against the as-written 64 pairs of 128x128 (64 + 64);
    GB300, in one process, two A/B-load warps, of cuBLAS: K=1024 0.950 ->
    0.955, 2048 0.937 -> 0.957, 4096 0.946 -> 0.970 (the 16-column rounds
    0.896 at K=1024, 0.918 at 2048).

    ``m_paired``: the kernel admits the M-paired tile (``block_m=512``, two
    256-row subtiles of a CTA pair sharing each B stage:
    ``tcgen05_config.repair._m_pair_block_m_is_valid``), which any 16-bit pair
    runs at the family's widths: a narrower N tile can fill
    the 512-row tiles' last wave where the 256-wide one leaves it short.
    bf16 512x30528x32768 with a [K, N] row-major b (a vocabulary
    projection's weight gradient), GB300, CUDA graphs over cold inputs, each
    timed alone at the ~1.36 kW power cap, of cuBLAS: 120 M-paired tiles of
    512x256 (1.58 waves on 76 pairs) 0.973-0.983, 137 of 512x224 (1.80 waves)
    0.989-1.008 (four AB stages each).
    """
    block_m = dense_aligned_n_block_m(input_dtype)
    if block_m is None:
        return ()
    block_ms = [block_m]
    sixteen_bit = dense_aligned_n_sixteen_bit(input_dtype)
    if dense_aligned_n_fp8_general_pair256(
        input_dtype, extended_epilogue=extended_epilogue
    ):
        block_ms.append(TCGEN05_TWO_CTA_BLOCK_M)
    sixteen_bit_plain = sixteen_bit and plain_epilogue
    if sixteen_bit_plain and (output_column_major or n <= TCGEN05_TWO_CTA_BLOCK_N):
        block_ms.append(TCGEN05_TWO_CTA_BLOCK_M // 2)
    if sixteen_bit and m_paired:
        block_ms.append(2 * TCGEN05_TWO_CTA_BLOCK_M)
    return tuple(block_ms)


def dense_aligned_n_sixteen_bit(input_dtype: torch.dtype) -> bool:
    """Whether the family runs the 16-bit paired instructions (M256, and M128
    where ``dense_aligned_n_block_ms`` admits it)."""
    return input_dtype in (torch.bfloat16, torch.float16)


def dense_aligned_n_mn_b_atom_bytes(width: int, itemsize: int) -> int:
    """The swizzle atom, in bytes, of the SMEM rows each CTA of the pair stages
    an N-major B in at a ``width``-column tile: the largest of 128, 64 and 32
    that divides the half row's bytes, as CuTe's ``make_smem_layout_b`` picks
    it (16: none)."""
    row_bytes = width // 2 * itemsize
    return next((atom for atom in (128, 64, 32) if row_bytes % atom == 0), 16)


def dense_aligned_n_mn_b_width(width: int, itemsize: int) -> bool:
    """Whether the pair runs a ``width``-column tile over an N-major B (a
    [K, N] row-major weight) at full speed: each CTA of the pair stages half
    of the tile's columns as one SMEM row of B, which must hold whole 64-byte
    swizzle atoms (``TCGEN05_ALIGNED_N_MN_B_ROW_BYTES``). The bf16 256x160
    pair's B ring over an N-major B is

        sB_layout = make_smem_layout_b(tiled_mma, (256, 160, 64), BFloat16, 8)
        # each CTA: 80-column rows of 160 B -> 32-byte swizzle atoms

    where 256 columns stage 256-byte rows (128-byte atoms) and 192 columns
    192-byte rows (64-byte atoms). GB300, of cuBLAS in one process: bf16
    2048x2560x2560 with B [K, N] row-major runs the 256x160 pair at 0.76
    (CUTLASS's dense_gemm_persistent at the same tile 0.77) and 256x192 at
    0.85; 8008x2560x4096 runs 160 columns at 0.74 and 256 at 1.09,
    20008x768x2048 96 columns at 0.66 and 256 at 0.88."""
    return (
        dense_aligned_n_mn_b_atom_bytes(width, itemsize)
        >= TCGEN05_ALIGNED_N_MN_B_ROW_BYTES
    )


# The 16-bit pair's short-K families run the deep 64-wide ring.
DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K = 64

# The partials' bytes per unit of ``pair_tile_wave_cost``, whose unit is one
# output column of a 256-row CTA pair over a 64-deep K block (2 x 256 x 64
# FLOP at a pair's ~30 TFLOP/s, ~1.1 ns on GB300; a 256x256 tile's K block
# costs 256): the epilogues of a split K store the partials after the last
# wave's K loop and the reducer reads them back, at about the HBM rate (~8
# TB/s, ~8.7 KB per 1.1 ns). Measured on GB300: bf16 2304 x 768 x 25344 on
# 256x192 tiles in four partitions (two waves of 99 K blocks) against two
# (one wave of 198), 28 MB more fp32 partials, 59.78 against 55.54 us.
PARTIAL_BYTES_PER_UNIT = 8700

# The stream of an N-major B slab on 32-byte swizzle atoms, relative to one on
# larger atoms. Row sums of bf16 16384 x N x 2048 on single CTAs took 1.8 ns per
# column and K block with N = 80, 144 and 208 and 0.8 ns with 96 and 160 (GB300).
MN_B_32B_ATOM_STREAM_COST = 2.4


def dense_aligned_n_defaults(
    *, acc_stages: int = 2, store_mode: str = "normal", batched: bool = False
) -> dict[str, object]:
    assert store_mode in ("normal", "direct")
    return {
        **one_cta_pipeline_defaults(),
        "tcgen05_cta_group": "two",
        "tcgen05_cluster_m": 2,
        "tcgen05_c_store_mode": store_mode,
        "tcgen05_acc_stages": acc_stages,
        "tcgen05_l2_swizzle_size": 1,
        "l2_groupings": [1],
        "loop_orders": [[0, 1, 2]] if batched else [[0, 1]],
        "num_sm_multiplier": 1,
        # The family's own epilogue tile: a seed merged onto a default that
        # names explicit layout overrides (the direct-entry default's
        # (128, 32) tile) must not inherit them.
        **dict.fromkeys(TCGEN05_LAYOUT_OVERRIDES_KEYS),
    }


# The single-CTA tile heights of the family (``one_cta_aligned_n_plan``):
# the M64 and M128 CtaGroup.ONE instructions, whose N is any multiple of 16
# up to 256 (``ONE_CTA_ALIGNED_N_CHOICES``).
ONE_CTA_ALIGNED_N_BLOCK_MS = (TCGEN05_ONE_CTA_MIN_BLOCK_M, TCGEN05_ONE_CTA_MAX_BLOCK_M)
# The K packets of the single-CTA tile: the one-CTA persistent kernel's
# 64- and 128-deep stages.
ONE_CTA_ALIGNED_N_BLOCK_KS = (64, 128)


def one_cta_aligned_n_defaults(
    *, acc_stages: int = 2, store_mode: str = "normal"
) -> dict[str, object]:
    """The single-CTA tile's pinned values: the role-local one-CTA schedule
    (one CTA per cluster, ``one_cta_pipeline_defaults``), no explicit
    epilogue tile."""
    assert store_mode in ("normal", "direct")
    return {
        **one_cta_pipeline_defaults(),
        "tcgen05_c_store_mode": store_mode,
        "tcgen05_acc_stages": acc_stages,
        "tcgen05_l2_swizzle_size": 1,
        "num_sm_multiplier": 1,
        **dict.fromkeys(TCGEN05_LAYOUT_OVERRIDES_KEYS),
    }


def one_cta_aligned_n_config(config: Mapping[str, object]) -> bool:
    """Whether an aligned-N config asks for the single-CTA tile: it names one
    CTA per cluster (``tcgen05_cluster_m=1``) and no CTA pair. A config that
    leaves the cluster out keeps the pair, whose plan pins it."""
    return (
        config.get("tcgen05_cluster_m") == 1
        and config.get("tcgen05_cta_group", "auto") != "two"
    )


def pair_tile_wave_cost(
    m: int,
    n: int,
    k: int,
    *,
    width: int,
    block_m: int,
    sm_pairs: int,
    stream_cost: float = 1.0,
) -> float:
    """Wave-quantized time of a 16-bit pair-tile grid over ``m`` x ``n``
    (arbitrary units: 256-column K-block MMAs). Each of the
    ``ceil(m / block_m) x ceil(n / width)`` tiles takes ``ceil(k / 64)`` K
    blocks, each the larger of its MMA time (its width, halved on the
    128-row pair's M128 instruction) and its operand stream
    (``TCGEN05_PAIR_TILE_STREAM_RATIO`` x (block_m + width): a narrow tile
    reloads the A tile per N tile), plus a fixed prologue and epilogue
    (``TCGEN05_PAIR_TILE_FIXED_KBLOCKS`` 256-wide K blocks); ``sm_pairs`` tiles
    run per wave. ``stream_cost`` scales the K blocks' time (an operand
    layout that slows them: ``TCGEN05_MN_B_64B_ATOM_STREAM_COST``)."""
    tiles = -(-m // block_m) * -(-n // width)
    return -(-tiles // sm_pairs) * _pair_tile_pipeline(
        k, width=width, block_m=block_m, stream_cost=stream_cost
    )


@functools.lru_cache(maxsize=4096)
def reduced_grid(
    m: int,
    n: int,
    k: int,
    *,
    widths: tuple[int, ...],
    sm_pairs: int,
    batch: int = 1,
    b_k_major: bool = False,
) -> ReducedGrid:
    """The pair tiles of a 16-bit GEMM whose epilogue reduces every tile to
    one value per row or column, and what it gives up for that.

    Such a kernel tiles N by the powers of two in ``widths`` and does not
    split K. A plain product can also run

    - aligned widths that fill the wave. For bf16 1280x2048x2048 with b
      stored [K, N], 5 x 11 pairs of 256x192 take one wave as 40 of 256x256
      do, with shorter tiles. On GB300 a sum over the rows took 11.6 us
      after such a product and 12.8 us with partial sums of 256 columns;
    - slices of K on the SMs that a small grid leaves idle, for the traffic
      of one fp32 matrix per slice. bf16 512x1024x4096 took 7.1 us with two
      slices of 32 pairs and 8.1 us with partial sums.

    With neither, e.g. on 64 pairs of 128x128 over 2048x1024x2048, both
    kernels run the same grid, and nothing is lost.

    An accumulator that holds whole rows of another width, e.g. 192, runs on
    single CTAs. Each streams its whole B slab, which a pair would share:
    8.8 us for a row sum of bf16 4096x192x2048, against 7.1 us apart. A slab
    of 208 columns with b stored [K, N] has rows of 416 bytes, on 32-byte
    swizzle atoms, and a plain product avoids those
    (``dense_aligned_n_mn_b_width``): 24.0 us for 16384x208x2048 against
    17.0 us apart, but 14.8 against 15.7 us with the 64-byte atoms of 160.
    """
    pairs = (64, 128, TCGEN05_TWO_CTA_BLOCK_N)

    def best(
        widths: Sequence[int], splits: Sequence[int], *, paired: bool = True
    ) -> tuple[float, int, int, int]:
        def cost(block_m: int, width: int, split: int) -> tuple[float, int]:
            tiles = batch * split * -(-m // block_m) * -(-n // width)
            waves = -(-tiles // sm_pairs)
            stream_cost = 1.0
            if not paired and width not in pairs:
                # The one CTA stages the full rows of B that a pair would halve.
                slab = 2.0 * width
                if not b_k_major and not dense_aligned_n_mn_b_width(2 * width, 2):
                    slab *= MN_B_32B_ATOM_STREAM_COST
                stream_cost = (block_m + slab) / (block_m + width)
            time = waves * _pair_tile_pipeline(
                -(-k // split),
                width=width,
                block_m=block_m,
                stream_cost=stream_cost,
            )
            if split > 1:
                time += 2 * split * m * n * 4 / PARTIAL_BYTES_PER_UNIT
            return time, waves

        return min(
            (*cost(block_m, width, split), block_m, width)
            for block_m in (TCGEN05_TWO_CTA_BLOCK_M // 2, TCGEN05_TWO_CTA_BLOCK_M)
            for width in widths
            for split in splits
        )

    k_tiles = -(-k // DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K)
    plain, *_ = best(
        [
            width
            for width in (*pairs, *ALIGNED_N_CHOICES)
            if width <= max(n, 64)
            and (batch == 1 or n % width == 0 or width in pairs)
            and (b_k_major or width == 64 or dense_aligned_n_mn_b_width(width, 2))
        ],
        [
            split
            for split in TCGEN05_SPLIT_K_SEARCH_CHOICES
            if split == 1
            or (
                batch == 1
                and split & (split - 1) == 0
                and k_tiles // split >= TCGEN05_SPLIT_K_MIN_SLICE_K_TILES
            )
        ],
    )
    time, waves, block_m, width = best(widths, (1,), paired=False)
    # The dot alone cannot outrun its reads either: 16384 rows of a take 10 us
    # to arrive for K = 2048, however few columns it has.
    reads = TCGEN05_PAIR_TILE_HBM_RATIO * k_tiles * batch * (m + n) / sm_pairs
    column = TCGEN05_TWO_CTA_BLOCK_M * DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K * sm_pairs
    return ReducedGrid(
        elements=waves * sm_pairs * block_m * width,
        lost_macs=max(0.0, time - max(plain, reads)) * column,
    )


def merged_pair_tile_wave_cost(
    shapes: Sequence[tuple[int, int, int]],
    *,
    width: int,
    block_m: int,
    sm_pairs: int,
    batches: Sequence[int] = (),
) -> float:
    """``pair_tile_wave_cost`` of a merged launch of independent GEMMs
    (``tcgen05_merge_roots``): one ``block_m x width`` tile over every
    ``m x n x k`` of ``shapes``, all their tiles dealt over ``sm_pairs``
    pairs a wave, each wave as long as the longest K's tile.  bf16 1000x2880
    into N = 4096, 512, 512 on 76 pairs: 148 tiles of 256x144 in 2 waves,
    18144; 80 tiles of 256x256, also 2 waves of wider tiles, 25344 (the
    merged launch measured 19.5 against cuBLAS's 25.2 us over the three
    GEMMs, GB300).  ``batches``: each GEMM's batch (a batched root runs
    its matrices' tiles)."""
    tiles = sum(
        -(-m // block_m) * -(-n // width) * max(batch, 1)
        for (m, n, _k), batch in zip(shapes, batches or (1,) * len(shapes), strict=True)
    )
    return -(-tiles // sm_pairs) * max(
        _pair_tile_pipeline(k, width=width, block_m=block_m) for _m, _n, k in shapes
    )


def batched_pair_tile_wave_cost(
    batch: int,
    m: int,
    n: int,
    k: int,
    *,
    width: int,
    block_m: int,
    sm_pairs: int,
    stream_cost: float = 1.0,
) -> float:
    """Wave-quantized time of a 16-bit pair-tile grid over ``batch``
    matrices of ``m`` x ``n`` x ``k`` (``pair_tile_wave_cost``'s units, ~1 ns
    of a pair): ``batch x ceil(m / block_m) x ceil(n / width)`` tiles, each
    matrix's tiles stopping at its edges, ``sm_pairs`` a wave. A tile takes
    the longer of its own pipeline (``pair_tile_wave_cost``'s K blocks, MMA
    or L2 stream, and its fixed prologue and epilogue) and its share of the
    HBM stream: ``TCGEN05_PAIR_TILE_HBM_RATIO`` x the operand rows it reads
    from HBM per K block, its A slab's ``min(block_m, m)`` rows shared by the
    tiles of its matrix's row and its B slab's ``min(width, n)`` rows by those
    of its column (the batch-slowest raster runs a matrix's tiles together,
    so a shared slab is read once). A memory-bound tile hides its prologue
    and epilogue under the other pairs' stream.

    A skinny product is memory-bound: bf16 32 x 4096x128x4096 reads 1 GB of
    a for 137 GFLOP. Computed transposed (out[i].T = b[i].T @ a[i].T, 128 x
    4096 a matrix), the 128-row pair at 160 columns runs 32 x 26 = 832 tiles,
    10.95 waves on 76 pairs, each streaming 160 rows of a and 128 rows of
    b[i].T shared by 26 tiles: 11 x 64 x 1.44 x (160 + 128 / 26) = 167.2k;
    256-row pairs as written (or 256 columns transposed) 7 waves of 512
    tiles reading 264 rows: 170.3k. CUTLASS's 2-CTA tiles transposed, one
    process, GB300 (us, burst / sustained): 128x160 166.68 / 165.83,
    128x256 169.93 / 167.73, 128x224 (8 waves, priced 170.1k) 170.28 /
    167.60, 128x128 (13.5 waves, 170.3k) 169.31 / 169.07, as written
    256x128 170.14 / 167.75. A short last wave runs faster than priced:
    128x192 (9.26 waves, 182.3k) 171.37 / 170.09."""
    tiles, pipeline, hbm = _batched_pair_tile_terms(
        batch, m, n, k, width=width, block_m=block_m, stream_cost=stream_cost
    )
    return -(-tiles // sm_pairs) * max(pipeline, hbm)


def batched_pair_tile_hbm_bound(
    m: int, n: int, k: int, *, width: int, block_m: int
) -> bool:
    """Whether a ``block_m`` x ``width`` pair tile over ``m`` x ``n`` x
    ``k`` matrices takes its share of the HBM stream longer than its own
    pipeline (``batched_pair_tile_wave_cost``'s two terms): the regime the
    batched model was measured in."""
    _tiles, pipeline, hbm = _batched_pair_tile_terms(
        1, m, n, k, width=width, block_m=block_m
    )
    return hbm >= pipeline


def batched_aligned_n_default_tile(
    m: int, n: int, k: int, *, width: int, block_m: int
) -> bool:
    """Whether the batched 16-bit aligned-N default takes a ``block_m`` x
    ``width`` pair tile over ``m`` x ``n`` x ``k`` matrices: a width of whole
    16-row groups of B per CTA (a multiple of 32, the widths the 16-bit
    seeds take) whose tile is HBM-bound (``batched_pair_tile_hbm_bound``),
    the regime the batched model was measured in."""
    return width % 32 == 0 and batched_pair_tile_hbm_bound(
        m, n, k, width=width, block_m=block_m
    )


def _batched_pair_tile_terms(
    batch: int,
    m: int,
    n: int,
    k: int,
    *,
    width: int,
    block_m: int,
    stream_cost: float = 1.0,
) -> tuple[int, float, float]:
    """``(tiles, pipeline, hbm)`` of ``batched_pair_tile_wave_cost``: the
    batch's tiles and one tile's own pipeline (``pair_tile_wave_cost``'s
    per-tile time) and HBM share."""
    m_tiles = -(-m // block_m)
    n_tiles = -(-n // width)
    k_blocks = -(-k // DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K)
    hbm_rows = min(block_m, m) / n_tiles + min(width, n) / m_tiles
    return (
        batch * m_tiles * n_tiles,
        _pair_tile_pipeline(k, width=width, block_m=block_m, stream_cost=stream_cost),
        k_blocks * TCGEN05_PAIR_TILE_HBM_RATIO * hbm_rows,
    )


PAIR_TILE_FIXED_WORK = TCGEN05_PAIR_TILE_FIXED_KBLOCKS * TCGEN05_TWO_CTA_BLOCK_N
# Cycles per instruction of a normalization's epilogue. Its 128 threads are
# one warp per scheduler, so nothing else issues while a warp waits for a
# result. With one K block per tile, the epilogues of softmax, log_softmax,
# LayerNorm, tanh and GELU (6 to 24 instructions per element) take 2.1 to 3.7
# cycles per instruction on GB300.
EPILOGUE_ISSUE_CYCLES = 2.5


def plain_pair_tile_cost(m: int, n: int, k: int, *, sm_pairs: int) -> float:
    """The least ``pair_tile_wave_cost`` of a K-major product that can take
    every width in either orientation."""
    return min(
        pair_tile_wave_cost(
            rows,
            cols,
            k,
            width=width,
            block_m=TCGEN05_TWO_CTA_BLOCK_M,
            sm_pairs=sm_pairs,
        )
        for rows, cols in ((m, n), (n, m))
        for width in (64, 128, TCGEN05_TWO_CTA_BLOCK_N, *ALIGNED_N_CHOICES)
    )


def column_group_tile_cost(
    m: int,
    width: int,
    groups: int,
    k: int,
    *,
    sm_pairs: int,
    factors: tuple[int, ...],
    epilogue_macs: float,
    row_bytes: int,
    reloads: bool,
) -> float:
    """The least time, in ``pair_tile_wave_cost``'s units, of a product whose
    tiles hold ``factors`` whole groups of ``width`` columns and reduce each
    group before they store it.

    One CTA per tile halves the rows and doubles the K loops an SM pair runs
    at a time. Each loads its own 128 rows of A and all of B:

        256 x 128 pair:           128 columns of MMA, 0.44 * (256 + 128) = 169
        two CTAs of 128 x 128:    128 columns of MMA, 2 * 0.44 * (128 + 128) = 225

    The reduction and the store of a tile run beside the K loop of the next
    one. They take one pipeline fill/drain or, if longer, the time of their
    instructions, given as the ``epilogue_macs`` that an MMA does per element
    while all 128 lanes of an SM issue one per cycle. The longer of the two
    stages sets the time of a wave and the shorter one shows once:

        K loop    | 1 | 2 | 3 |            K loop    | 1 || 2 |
        epilogue      |1| |2| |3|          epilogue      |  1  |  2  |

    A store that ``reloads`` part of a matrix after the K loop adds a fill to
    every tile.

    Each group reads the same ``row_bytes`` of cos[row, :] and sin[row, :]. A
    kernel of its own reads them for every group, a tile of two groups once.
    """
    half = TCGEN05_TWO_CTA_BLOCK_M // 2
    # TCGEN05_PAIR_TILE_HBM_RATIO counts rows of a K block, 64 16-bit items.
    row_reads = (
        TCGEN05_PAIR_TILE_HBM_RATIO
        * row_bytes
        / (2 * DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K)
        / sm_pairs
    )
    costs = []
    for factor in factors:
        columns = factor * width
        # Both CTAs of a pair hold 128 rows of the accumulator.
        epilogue = max(
            PAIR_TILE_FIXED_WORK,
            EPILOGUE_ISSUE_CYCLES
            * epilogue_macs
            * columns
            / DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K,
        )
        for rows, slots in (
            (TCGEN05_TWO_CTA_BLOCK_M, sm_pairs),
            (half, 2 * sm_pairs),
        ):
            loop = _pair_tile_pipeline(k, width=columns, block_m=rows)
            if rows == half:
                loop += loop - PAIR_TILE_FIXED_WORK
            columns_of_tiles = -(-groups // factor)
            waves = -(-(-(-m // rows) * columns_of_tiles) // slots)
            wave = max(loop, epilogue) + PAIR_TILE_FIXED_WORK * reloads
            costs.append(
                waves * wave
                + min(loop, epilogue)
                - (groups - columns_of_tiles) * row_reads
            )
    return min(costs)


def _pair_tile_pipeline(
    k: int, *, width: int, block_m: int, stream_cost: float = 1.0
) -> float:
    """One pair tile's time in ``pair_tile_wave_cost``: its K blocks, each
    the larger of its MMA time and its operand stream, and its fixed
    prologue and epilogue."""
    k_blocks = -(-k // DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K)
    k_block = max(
        width * block_m / TCGEN05_TWO_CTA_BLOCK_M,
        TCGEN05_PAIR_TILE_STREAM_RATIO * (block_m + width),
    )
    fixed = TCGEN05_PAIR_TILE_FIXED_KBLOCKS * TCGEN05_TWO_CTA_BLOCK_N
    return k_blocks * k_block * stream_cost + fixed


def batched_transposed_pair_tile_gain(
    batch: int, m: int, n: int, k: int, *, sm_pairs: int, b_n_major: bool = False
) -> float:
    """How much faster ``batched_pair_tile_wave_cost`` prices the tile a
    batched 16-bit ``batch x (m x n x k)`` product over a K-major ``a`` runs
    transposed than the best tiling as written and every other tiling
    transposed: the transposed product's default takes a clipped aligned
    width (``batched_aligned_n_default_tile``) where it leads every other
    tiling, as ``tcgen05_config.facts.batched_aligned_n_lead`` ranks them.
    Each orientation tiles with the 128-row pair, or the 256-row pair over
    sides of more than 128 rows, at a width no wider than its side (or 64):
    the power-of-two ones, the aligned widths that divide the side and the
    clipped aligned widths its default takes, over an N-major B only those
    whose half rows hold 64-byte swizzle atoms
    (``dense_aligned_n_mn_b_width``). As written B is ``b`` (N-major with
    ``b_n_major``), transposed it is a[i].T, K-major; the transposed product
    tiles out[i].T, ``n x m``.

    The pair tiles its M side in 128-row steps and its N side in 16-column
    ones, so a product whose long side is m tiles it finer transposed. bf16
    32 x 4096x128x4096 with b stored [K, N]: as written 512 tiles of 256x128
    (6.74 waves of 76 pairs), transposed 832 of 128x160 (10.95): 1.019."""
    power_of_two = (64, 128, TCGEN05_TWO_CTA_BLOCK_N)
    pair128_m = TCGEN05_TWO_CTA_BLOCK_M // 2

    def tilings(
        rows: int, cols: int, *, n_major_b: bool
    ) -> Iterator[tuple[float, bool]]:
        # (cost, whether the tile is a clipped aligned width)
        for block_m in (pair128_m, TCGEN05_TWO_CTA_BLOCK_M):
            if block_m != pair128_m and rows <= pair128_m:
                continue
            for width in (*power_of_two, *ALIGNED_N_CHOICES):
                clipped = width not in power_of_two and cols % width != 0
                if (
                    width > max(cols, 64)
                    or (n_major_b and not dense_aligned_n_mn_b_width(width, 2))
                    or (
                        clipped
                        and not batched_aligned_n_default_tile(
                            rows, cols, k, width=width, block_m=block_m
                        )
                    )
                ):
                    continue
                cost = batched_pair_tile_wave_cost(
                    batch,
                    rows,
                    cols,
                    k,
                    width=width,
                    block_m=block_m,
                    sm_pairs=sm_pairs,
                    stream_cost=(
                        TCGEN05_MN_B_64B_ATOM_STREAM_COST
                        if n_major_b and dense_aligned_n_mn_b_atom_bytes(width, 2) == 64
                        else 1.0
                    ),
                )
                yield cost, clipped

    written = min(cost for cost, _ in tilings(m, n, n_major_b=b_n_major))
    transposed = list(tilings(n, m, n_major_b=False))
    lead = min((cost for cost, clipped in transposed if clipped), default=math.inf)
    others = min(
        (cost for cost, clipped in transposed if not clipped), default=math.inf
    )
    return min(written, others) / lead


def transposed_double_edge_without_pairs(m: int, n: int) -> bool:
    """Whether the transposed product (out.T = b.T @ a.T, ``n`` x ``m``) of a
    16-bit ``m`` x ``n`` output is a double edge whose M (``n``) a 64-row
    one-CTA tile divides: ragged in both against the 256x256 pair tile. Over
    whole K tiles the search keeps the 256-row pairs on a double edge only
    where no one-CTA tile height divides its M
    (``search_plan._double_edge_pair_shape``) and caps any other M at 128
    rows, leaving it no CTA pair; over a K tail both orientations run the
    edge + K-tail pairs (unmeasured either way). bf16 2040x20032x512: as
    written (M = 2040 = 31 x 64 + 56) the pairs; transposed (M = 20032 =
    313 x 64) no ``cluster_m2_search_constraints``, only one-CTA tiles, where
    20008 rows (312 x 64 + 40) would keep the pairs."""
    return (
        m % TCGEN05_TWO_CTA_BLOCK_N != 0
        and n % TCGEN05_TWO_CTA_BLOCK_M != 0
        # a one-CTA tile height divides it (the opposite of
        # ``search_plan._one_cta_heights_miss_m``)
        and n % (TCGEN05_ONE_CTA_MAX_BLOCK_M // 2) == 0
    )


@dataclass(frozen=True)
class PairTileOrientation:
    """The pair-tile model's two orientations of a 16-bit GEMM over a K-major
    a (``transposed_pair_tile_orientation``)."""

    # as written / transposed ``pair_tile_wave_cost`` of each orientation's
    # best tiling; 1.0 where the model prices neither
    gain: float
    # whether the dependent-launch L2 warm-up runs on that best grid of
    # 256-row pairs (``tcgen05_pdl_l2_warmup_kblocks``: over the SMs its
    # previous call's last wave leaves idle)
    written_warms: bool = False
    transposed_warms: bool = False

    @property
    def transposes(self) -> bool:
        """Whether helion.inductor lowers the GEMM as its transposed product
        (``HelionChoices.transpose_matmul``): a gain of at least
        ``TCGEN05_TRANSPOSED_PRODUCT_MIN_GAIN``, or a tie the warm-up breaks.

        The model prices a wave by its tiles' K loop, so two grids of one
        wave tie however many SMs each leaves idle. Under a dependent launch
        the grid that leaves eight or more idle gets the warm-up: the early
        CTAs on those SMs pull the first k-blocks into L2 while the previous
        call runs. bf16 1000x2048x2304: as written 4 x 19 = 76 tiles of
        256x112 fill GB300's 76 SM pairs; transposed 8 x 9 = 72 leave 8 SMs
        idle. The same config either way round, in one process, of cuBLAS,
        back to back: 0.979/0.982 -> 1.002/1.003 (the transposed product
        without its warm-up 0.986/0.979); x2560 0.980/0.978 -> 1.009/1.013;
        the two-wave 6272x1024xK on 256x176 (150 tiles leave 4 idle, 144
        transposed 16) K=1024 0.972/0.973 -> 1.034/1.031, K=2048 0.998/0.998
        -> 1.035/1.043, K=4096 1.001/0.998 -> 1.011/1.015.
        """
        if self.gain >= TCGEN05_TRANSPOSED_PRODUCT_MIN_GAIN:
            return True
        return self.gain >= 1.0 and self.transposed_warms and not self.written_warms


def transposed_pair_tile_orientation(
    m: int, n: int, k: int, *, sm_pairs: int, b_n_major: bool = False
) -> PairTileOrientation:
    """How the 16-bit pair runs an ``m`` x ``n`` x ``k`` GEMM over a K-major
    ``a`` as written and as its transpose (``n`` x ``m`` x ``k``, out.T =
    b.T @ a.T): the ratio of the two orientations' best
    ``pair_tile_wave_cost`` over the pair's widths (the power-of-two ones
    and ``ALIGNED_N_CHOICES``; a partial last 256-row tile needs whole K
    tiles), and whether the dependent-launch warm-up runs on each best grid.

    The pair tiles its M side in 256-row steps and its N side in 16-column
    ones, so a tall output tiles finer transposed. bf16 16384x1024x4096 on
    76 SM pairs: 64 x 4 = 256 tiles of 256x256 (four waves) against 4 x 74
    = 296 tiles of 256x224 transposed (four waves of 7/8 the work): 1.13
    (measured: ``HelionChoices.transpose_matmul``).

    Over an N-major ``b`` (``b_n_major``: b stored [K, N]) the as-written
    pair runs only the widths whose half rows of B hold whole 64-byte
    swizzle atoms (``dense_aligned_n_mn_b_width``: 64, 128, 192 and 256
    columns of bf16), while the transposed product takes every width: its A
    operand is b.T, whose 128-row CTA slabs stage 256-byte rows whatever the
    width, and its B operand a.T, K-major. bf16 2048x2560x2560 with b stored
    [K, N]:

        for tile_y, tile_x in hl.tile([2048, 2560]):  # 8 x 14 = 112 tiles of
            ...                                       # 256x192: two waves
            tmp1 = in1[tile_r, tile_x]  # b: 96-column half rows per CTA
        for tile_y, tile_x in hl.tile([2560, 2048]):  # transposed: 10 x 15 =
            ...                                       # 150 tiles of 256x144
            tmp0 = in0[tile_y, tile_r]  # b.T: 128-row slabs, 256-byte rows

    two waves of 3/4 the work: 1.12. GB300, of cuBLAS in one process: 0.85
    as written (256x192), 1.02 transposed (256x144). A half row of 64-byte
    atoms (64 or 192 columns) also streams B slower than a K-major B
    (``TCGEN05_MN_B_64B_ATOM_STREAM_COST``, measured at 192).
    """
    if b_n_major and (
        min(m, n) < TCGEN05_TWO_CTA_BLOCK_M
        or -(-k // DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K)
        > TCGEN05_TWO_CTA_SIXTEEN_BIT_MAX_K_TILES
        or -(-m // TCGEN05_TWO_CTA_BLOCK_M) * -(-n // TCGEN05_TWO_CTA_BLOCK_N)
        < sm_pairs
    ):
        # The model prices 256-row pair tiles at the aligned widths in both
        # orientations, which these products do not run: an m under 256 runs
        # as written on the 128-row pair or one-CTA tiles
        # (``tcgen05_transposes_skinny_product`` weighs a skinny m); an n
        # under 256 leaves rows of every transposed tile empty; a K loop past
        # the pair's ``TCGEN05_TWO_CTA_SIXTEEN_BIT_MAX_K_TILES`` K blocks of 64
        # is no aligned-N plan at that depth (``dense_aligned_n_plan``) and no
        # pair at all; and a grid of 256x256 tiles under one per SM pair
        # (the one-wave regime ``pair128_tilings`` below prices for a K-major
        # b) runs one tile per CTA, which a short K loop leaves to the fixed
        # prologue and epilogue, while the as-written search runs narrower
        # pairs over two waves. GB300, bf16 with b stored [K, N], both
        # orientations autotuned at full effort in one process, as written /
        # transposed of stock Inductor: 128x16384x4096 (modeled 1.47) 1.162 /
        # 1.153, 128x9216x4096 (1.18) 1.071 / 1.068; 25216x192x768 1.002 /
        # 0.964, 25216x192x576 0.987 / 0.936; 4096x1024x512 (1.09: 64 tiles
        # of 256x256; as written the search runs 128 of 256x128) 1.104-1.114
        # / 1.064-1.074. Deeper K loops follow the model, the pair running
        # them both ways: 4096x4096x16384 (1.12, 256 K blocks) 0.998 / 1.102,
        # 16384x768x30528 (1.14) 0.988 / 1.126, 32768x512x30528 (1.14) 1.001
        # / 1.123, 8192x1024x29056 (1.14) 1.001 / 1.097, 32768x768x30528
        # (1.05) 1.110 / 1.123; over a K tail on the clipped widths (below),
        # 4096x2048x50264 (1.14) 0.98-1.01 / 1.10-1.11, 16384x768x50272
        # (1.14) 1.01-1.03 / 1.10-1.13, 8192x768x50272 (1.06) 0.96-1.05 /
        # 1.00-1.06, and 4096x1536x128104 (1.06) 1.05-1.07 / 1.03-1.05, the
        # miss: as written its search splits K three ways, which the model
        # does not price. These guards cover an N-major b only:
        # the K-major rule was measured on its own products (it transposes
        # the column-major-b twin of 4096x1024x512: 1.112 as written,
        # 1.056-1.064 transposed).
        return PairTileOrientation(1.0)
    whole_k = k % DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K == 0
    if -(-k // DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K) <= TCGEN05_PAIR_TILE_FIXED_KBLOCKS:
        # A K loop no longer than the fixed prologue and epilogue charged
        # per tile ranks the orientations by that charge alone, which the
        # persistent pair overlaps with its neighbouring tiles. bf16
        # 32768x256x256 (four K blocks), modeled 1.06 for the transposed
        # product: GB300, the same 128x256x64 CTA pair in one process, of
        # cuBLAS, 1.04 as written and 0.98 transposed (the full-effort
        # transposed picks 0.97-1.00 over four runs).
        return PairTileOrientation(1.0)
    if transposed_double_edge_without_pairs(m, n):
        # The model prices CTA pairs, which the search does not run on a
        # transposed double edge whose M 64-row tiles divide
        # (``transposed_double_edge_without_pairs``): bf16 264x2496x1024,
        # modeled 1.03, runs the pairs as written and only one-CTA tiles
        # transposed (2496 = 39 x 64 rows).
        return PairTileOrientation(1.0)
    widths = (64, 128, TCGEN05_TWO_CTA_BLOCK_N, *ALIGNED_N_CHOICES)
    pair128_m = TCGEN05_TWO_CTA_BLOCK_M // 2

    def stream_cost(width: int, n_major_b: bool) -> float:
        # (an N-major B half row of 64-byte atoms: 64 or 192 bf16 columns)
        if n_major_b and dense_aligned_n_mn_b_atom_bytes(width, 2) == 64:
            return TCGEN05_MN_B_64B_ATOM_STREAM_COST
        return 1.0

    def pair128_tilings(
        rows: int, cols: int, *, output_column_major: bool, n_major_b: bool
    ) -> list[tuple[int, int]]:
        # The 128-row pairs (each CTA 64 rows) on a grid the 256-row pairs
        # leave short of one pair per SM pair and the 128-row tiles fill to
        # at least a quarter of the SMs (``search_plan``'s gate) within one
        # wave:
        # - the one-wave family's (``repair.plain_pair128_widths``): a ragged
        #   M under whole N tiles of its widths. bf16 512x1000x1280: as
        #   written no pair tiles its N (1000 = 15.6 x 64; the flat one-CTA
        #   kernel runs 0.86 of cuBLAS), transposed 64 pairs of 128x64 do
        #   (0.96 with two A/B-load warps);
        # - the aligned-N family's, where it runs the 128-row pair over the
        #   output (``dense_aligned_n_block_ms``): an N no 64-column tile
        #   divides, under an aligned width that clips only its last tile
        #   (cuBLAS's swapped tile), on the whole 256-row M tiles whose
        #   single N edge the one-wave search takes (``search_plan``: its
        #   M ceiling divides such an M, and its quarter-wave gate counts
        #   256x64 tiles). bf16 1000x1024x2048: as written 64 pairs of
        #   128x128 (each CTA streams 64 + 64 operand rows per K step),
        #   transposed 72 pairs of 128x112 (64 + 56), 0.93 -> 0.96 of
        #   cuBLAS;
        # GB300, in one process.
        if not whole_k or rows < pair128_m:
            # (an M under one 128-row tile is no M tile the search reaches)
            return []
        if (
            -(-rows // TCGEN05_TWO_CTA_BLOCK_M) * -(-cols // TCGEN05_TWO_CTA_BLOCK_N)
            >= sm_pairs
        ):
            return []
        pair_widths = [
            width
            for width in TCGEN05_TWO_CTA_PAIR128_ONE_WAVE_BLOCK_NS
            if rows % pair128_m and cols % width == 0
        ]
        if (
            cols % 64
            and rows % TCGEN05_TWO_CTA_BLOCK_M == 0
            and -(-rows // TCGEN05_TWO_CTA_BLOCK_M) * -(-cols // 64) >= sm_pairs // 2
            and pair128_m
            in dense_aligned_n_block_ms(
                torch.bfloat16,
                n=cols,
                output_column_major=output_column_major,
                plain_epilogue=True,
            )
        ):
            pair_widths.extend(width for width in ALIGNED_N_CHOICES if width <= cols)
        return [
            (width, pair128_m)
            for width in pair_widths
            if sm_pairs // 2 <= -(-rows // pair128_m) * -(-cols // width) <= sm_pairs
            and (not n_major_b or dense_aligned_n_mn_b_width(width, 2))
        ]

    def best(
        rows: int, cols: int, *, output_column_major: bool, n_major_b: bool
    ) -> tuple[float, bool]:
        """The orientation's least cost, and whether the warm-up runs on a
        256-row pair grid of that cost: the plain pair the search runs either
        way round, unlike the 128-row pairs priced above (bf16 320x1600x384
        transposed admits none)."""
        if rows % TCGEN05_TWO_CTA_BLOCK_M and not whole_k:
            return math.inf, False
        tilings = [
            *(
                (width, TCGEN05_TWO_CTA_BLOCK_M)
                for width in widths
                if not n_major_b or dense_aligned_n_mn_b_width(width, 2)
            ),
            *pair128_tilings(
                rows,
                cols,
                output_column_major=output_column_major,
                n_major_b=n_major_b,
            ),
        ]
        if not tilings:
            return math.inf, False
        costs = [
            pair_tile_wave_cost(
                rows,
                cols,
                k,
                width=width,
                block_m=block_m,
                sm_pairs=sm_pairs,
                stream_cost=stream_cost(width, n_major_b),
            )
            for width, block_m in tilings
        ]
        cost = min(costs)

        def warms(width: int, block_m: int) -> bool:
            # (On a grid of whole tiles, more CTAs than SMs and at most two
            # tiles per pair, the kernel bulk-prefetches each CTA's first
            # tile ahead of the release instead of warming every row
            # (``tcgen05_tma_l2_prefetch_kblocks``): the warm L2 this
            # predicts, by another prefetch.)
            tiles = -(-rows // block_m) * -(-cols // width)
            return bool(
                tcgen05_pdl_l2_warmup_kblocks(
                    m=rows,
                    n=cols,
                    k=k,
                    bk=DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K,
                    block_m=block_m,
                    block_n=width,
                    itemsize=2,
                    work_ctas=2 * tiles,
                    num_sm=2 * sm_pairs,
                    one_tile_per_cta=tiles <= sm_pairs,
                )
            )

        return cost, any(
            warms(width, block_m)
            for (width, block_m), tiling_cost in zip(tilings, costs, strict=True)
            if tiling_cost == cost and block_m == TCGEN05_TWO_CTA_BLOCK_M
        )

    # (the transposed product stores out.T, a column-major output; its B
    # operand is a.T, K-major)
    as_written, written_warms = best(
        m, n, output_column_major=False, n_major_b=b_n_major
    )
    transposed, transposed_warms = best(n, m, output_column_major=True, n_major_b=False)
    if math.inf in (as_written, transposed):
        # an orientation the pair cannot tile (a partial last 256-row tile
        # over a K tail) runs other tiles, which the model does not price
        return PairTileOrientation(1.0)
    if b_n_major:
        # Only K-major operands warm (``cute_mma._tcgen05_pdl_l2_warmup_kblocks``):
        # as written b is an N-major B, and transposed b.T an M-major A.
        written_warms = transposed_warms = False
    return PairTileOrientation(as_written / transposed, written_warms, transposed_warms)


def n_major_b_one_wave_pair128_gain(
    m: int, n: int, k: int, *, sm_pairs: int
) -> float | None:
    """The as-written / transposed ``pair_tile_wave_cost`` of a 16-bit ``m``
    x ``n`` x ``k`` GEMM over a row-major ``a`` and an N-major ``b`` on the
    128-row CTA pairs (each CTA 64 rows of the tile) within one wave, each
    orientation at its best width: as written only the widths whose half
    rows of b hold 64-byte swizzle atoms or wider
    (``dense_aligned_n_mn_b_width``), transposed every 16-column multiple
    (its B operand is a.T, K-major) its search runs one-wave 128-row pairs
    at; None where either orientation runs no such grid. A width wider than
    its side (zero-filled columns) is left out, and so is an aligned width
    over a partial last 128-row tile with a K tail (``dense_aligned_n_plan``).
    bf16 512x1280x1000: as written 4 x 10 = 40 pairs of 128x128, each CTA
    streaming 64 + 64 operand rows per K step, transposed 10 x 7 = 70 of
    128x80 (64 + 40): 1.13.

    The transposed side, which the gain bets on, takes only the widths of its
    search's 128-row pairs (``repair.plain_pair128_widths``): the 128-wide
    pair, the 64-wide one over whole 64-column tiles
    (``tcgen05_edge_pair128_narrow_width_fits``), and an aligned width over
    whole 256-row tiles (the gate of the one-wave seeds' CTA pairs,
    ``seeds._one_wave_seed_configs``). Priced at every width, transposed
    264x1608x1000 read 1.18 on 128x64 pairs over its 264 columns and
    768x1152x1000 1.08 on 128x96 pairs over 1152 rows, neither of which its
    search runs: 128x128 pairs either way, 1.00 (GB300, both orientations
    autotuned: 768x1152x1000 0.831 as written, 0.826 transposed). The
    as-written side keeps every N-major width: a width its search cannot
    run only lowers the gain.

    The pricing alone does not rank the orientations: over sector-aligned
    rows of a the transposed search keeps the as-written pairs' grid and
    loses 2% (1024x768x1024, priced 1.08: 0.968 -> 0.952 of cuBLAS; GB300,
    both orientations autotuned).
    ``search_plan.tcgen05_transposes_misaligned_a_rows`` asks it
    for products whose rows of a straddle L2 sectors, which cost the
    as-written pairs more."""
    widths = (64, 128, TCGEN05_TWO_CTA_BLOCK_N, *ALIGNED_N_CHOICES)
    pair128_m = TCGEN05_TWO_CTA_BLOCK_M // 2
    whole_k = k % DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K == 0

    def best(rows: int, cols: int, *, n_major_b: bool) -> float:
        costs = []
        for width in widths:
            if width > cols or (n_major_b and not dense_aligned_n_mn_b_width(width, 2)):
                continue
            if width in ALIGNED_N_CHOICES and rows % pair128_m and not whole_k:
                continue
            if not n_major_b and (
                width == TCGEN05_TWO_CTA_BLOCK_N
                or (width == 64 and cols % 64)
                or (width in ALIGNED_N_CHOICES and rows % TCGEN05_TWO_CTA_BLOCK_M)
            ):
                # (the transposed side at its search's 128-row pair widths)
                continue
            if -(-rows // pair128_m) * -(-cols // width) > sm_pairs:
                continue
            stream_cost = (
                TCGEN05_MN_B_64B_ATOM_STREAM_COST
                if n_major_b and dense_aligned_n_mn_b_atom_bytes(width, 2) == 64
                else 1.0
            )
            costs.append(
                pair_tile_wave_cost(
                    rows,
                    cols,
                    k,
                    width=width,
                    block_m=pair128_m,
                    sm_pairs=sm_pairs,
                    stream_cost=stream_cost,
                )
            )
        return min(costs, default=math.inf)

    as_written = best(m, n, n_major_b=True)
    transposed = best(n, m, n_major_b=False)
    if math.inf in (as_written, transposed):
        return None
    return as_written / transposed


def transposed_pair_tile_gain(
    m: int, n: int, k: int, *, sm_pairs: int, b_n_major: bool = False
) -> float:
    """How much faster the 16-bit pair runs an ``m`` x ``n`` x ``k`` GEMM as
    its transpose: ``transposed_pair_tile_orientation``'s gain."""
    return transposed_pair_tile_orientation(
        m, n, k, sm_pairs=sm_pairs, b_n_major=b_n_major
    ).gain


@dataclass(frozen=True)
class DenseAlignedNPlan:
    block_ids: tuple[int, int, int]
    public_tile: tuple[int, int, int]
    physical_tile: tuple[int, int, int]
    max_ab_stages: int
    # The C-ring subtile width the configured AB ring was priced beside
    # (None: CuTe's own with-source tile); codegen takes the odd-width
    # (128, 48) subtile only where it was (``cute_mma``'s
    # ``tcgen05_odd_width_subtile_taken``).
    store_subtile_n: int | None = None
    # Deepest AB ring that fits the (128, 48) odd-width subtile when that ring
    # is shallower than ``max_ab_stages`` (e.g. 256x240: 6 stages with five
    # (128, 48) subtiles vs 7 stages with fifteen (128, 16) subtiles); None
    # otherwise.
    odd_width_max_ab_stages: int | None = None
    # Whether the column-major 16-bit pair stores through the hybrid
    # ``(128, 32) x 2 + (128, 16) x 1`` C ring (4x32 + 1x16 = 5 subtiles at
    # bn=144 instead of 9x16, using LDTM.16dp256bit.x4 on the 32-col prefix).
    col_major_hybrid_32_16: bool = False


def _effective_rowvec_smem_fields(
    smem_facts: Tcgen05PipelineSmemFacts | None,
    rowvec_facts: Tcgen05RowvecAuxFacts | None,
) -> tuple[
    tuple[Tcgen05RowvecAuxRow, ...],
    int,
    tuple[Tcgen05RowvecAuxRow, ...],
]:
    """Select ``(rows, hoisted_rowvec_expr_count, hoisted_rowvec_remaining_rows)``
    preferring ``smem_facts`` and falling back to ``rowvec_facts`` when
    non-floating aux operands omit ``pipeline_smem_facts``."""
    if smem_facts is not None:
        return (
            smem_facts.rows,
            smem_facts.hoisted_rowvec_expr_count,
            smem_facts.hoisted_rowvec_remaining_rows,
        )
    if rowvec_facts is not None:
        return (
            rowvec_facts.rows,
            rowvec_facts.hoisted_rowvec_expr_count,
            rowvec_facts.hoisted_rowvec_remaining_rows,
        )
    return (), 0, ()


def dense_aligned_n_plan(
    facts: DenseGemmFacts | None,
    config: Mapping[str, object],
    tile: tuple[int, int, int],
    *,
    bounds: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    sm_pairs: int,
    m_paired: bool = False,
    sm_count: int = 0,
    batched_partial_tiles: bool = True,
    smem_facts: Tcgen05PipelineSmemFacts | None = None,
    rowvec_facts: Tcgen05RowvecAuxFacts | None = None,
    row_stage_itemsizes: tuple[int, ...] = (),
    row_stage_promoted_count: int | None = None,
    partial_output_row_slots: int = 0,
) -> DenseAlignedNPlan | None:
    """Reuse the strict ordinary native epilogue facts (scales, a residual,
    a bias row, an elementwise op of the accumulator: ``DenseGemmFacts``).

    DenseGemmFacts describes the native graph in the frontend's coordinates;
    this family leaves every auxiliary expression and coordinate view unchanged.
    ``row_stage_itemsizes`` / ``row_stage_promoted_count``: byte sizes of
    row-vector aux operands and how many 16-bit rows promote to an extra FP32
    buffer under lookahead (``None`` conservatively counts every 16-bit row).
    ``smem_facts``: the kernel's pipeline SMEM facts
    (``Tcgen05PipelineSmemFacts``), whose staged auxiliary rings an
    epilogue that bulk-loads its residual (``tcgen05_aux_load_mode="epi_tma"``)
    keeps beside the AB and C rings; without them the residual reads its
    tiles into registers (``simt``), the family's default.
    ``m_paired``: the kernel admits the M-paired tile (``dense_aligned_n_block_ms``).
    A config of one CTA per cluster (``one_cta_aligned_n_config``) runs the
    single-CTA tile instead (``one_cta_aligned_n_plan``), on ``sm_count``
    SMs (0: two per pair).
    ``batched_partial_tiles``: a batched GEMM may run partial tiles (an M or
    N edge, a K tail), which its pairs take on the flat-edge TMA path only
    (``cute_flat_edge_tma``: ``cute_mma._ragged_batched_tcgen05_config``
    declines them without it, and the tile takes the generic lowering).
    ``row_stage_itemsizes``: the element sizes of the epilogue's row-vector
    operands, each of which the staged ring over a clipped last N tile
    stages beside its rings (below).
    ``partial_output_row_slots``: how many physical-width rows of each such
    operand, in total, the partial-output store stages beside the rings
    (``smem.partial_output_row_stage_fits``, for register loads; the staged
    ring's own row counts as one). Both the CTA pair's plan and the
    single-CTA plan price them alongside any hoisted row-expression buffers.
    """
    width = config.get(TILE_N_KEY, 0)
    if (
        facts is not None
        and type(width) is int
        and width > 0
        and not row_reduction_partials_take(
            facts.row_reduction_partials, facts.shape[1], width
        )
    ):
        # A row-reduction sink's partial buffer must take the physical N
        # tiles, the one-CTA tile's included (``row_reduction_partials_take``).
        return None
    if one_cta_aligned_n_config(config):
        return one_cta_aligned_n_plan(
            facts,
            config,
            tile,
            bounds=bounds,
            sm_count=sm_count or 2 * sm_pairs,
            smem_facts=smem_facts,
            rowvec_facts=rowvec_facts,
            row_stage_itemsizes=row_stage_itemsizes,
            row_stage_promoted_count=row_stage_promoted_count,
            partial_output_row_slots=partial_output_row_slots,
        )
    block_ms = (
        ()
        if facts is None
        else dense_aligned_n_block_ms(
            facts.input_dtype,
            n=facts.shape[1],
            output_column_major=facts.output_column_major,
            plain_epilogue=facts.plain_epilogue,
            extended_epilogue=facts.extended_epilogue,
            m_paired=m_paired,
        )
    )
    if (
        facts is None
        or not block_ms
        or facts.capacity_bytes <= 0
        or type(width) is not int
        or width not in ALL_PAIR_ALIGNED_N_CHOICES
        or any(type(value) is not int for value in tile)
    ):
        return None
    n_paired_tile = width in N_PAIRED_ALIGNED_N_CHOICES
    mma_width = width // 2 if n_paired_tile else width
    bm, _bn, bk = tile
    if bm not in block_ms:
        return None
    block_m = bm
    public = (block_m, carrier_n(width), bk)
    physical = (block_m, width, bk)
    m, n, k = facts.shape
    c_stages = config.get("tcgen05_c_stages", 2)
    acc_stages = config.get("tcgen05_acc_stages", 2)
    store_mode = config.get("tcgen05_c_store_mode", "normal")
    sixteen_bit = dense_aligned_n_sixteen_bit(facts.input_dtype)
    fp8_pair256 = (
        dense_aligned_n_fp8_general_pair256(
            facts.input_dtype, extended_epilogue=facts.extended_epilogue
        )
        and block_m == TCGEN05_TWO_CTA_BLOCK_M
        and bk == 128
    )
    pair256_clipped_ok = sixteen_bit or fp8_pair256
    if (
        # N-paired aligned-N tiles (256 x 2*subtile_n, e.g. 256x352 = 2x176):
        # plain 16-bit unbatched K-major-B CtaGroup.TWO pairs with whole M and
        # K tiles, both acc stages repurposed as the two subtiles' accumulators,
        # normal 2-stage C store, and every N-subtile starting inside N.
        (
            n_paired_tile
            and not (
                sixteen_bit
                and facts.plain_epilogue
                and facts.rhs_k_major
                and facts.batch is None
                and block_m == TCGEN05_TWO_CTA_BLOCK_M
                and bk == DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K
                and acc_stages == 2
                and c_stages == 2
                and store_mode == "normal"
                and m % block_m == 0
                and k % bk == 0
                and (n % width == 0 or n % width > mma_width)
            )
        )
        # Over a K-major B the 16-bit pair's physical width may stage an odd
        # count of 8-row swizzle atoms per CTA (144 -> 72 B rows: the TMA box
        # is the stage-0 ``select`` of the SMEM layout,
        # ``tcgen05_smem_stage_expr``); an N-major B keeps whole 16-row groups
        # (a multiple of 32). The output may be row- or column-major: the D
        # ring stages the tile in the destination's order either way (the
        # direct store, which skips the ring, row-major only).
        or (sixteen_bit and not facts.rhs_k_major and mma_width % 32)
        or (sixteen_bit and facts.output_column_major and store_mode == "direct")
        or bk not in (64, 128)
        or tile not in (public, physical)
        or any(
            not low <= value <= high
            for candidate in (public, physical)
            for value, (low, high) in zip(candidate, bounds, strict=True)
        )
        # The 16-bit pair clips a partial last M or N tile in its TMA store
        # (its loads zero-fill past the edge). A partial last N tile runs a K
        # tail too: one N tile per cluster (below), its producer issuing the
        # clipped N tile and the partial last K tile, both boxes zero-filled
        # past the edge (``cute_mma``'s single-edge K-tail family). The
        # transposed bf16 4096x2048x50264 with b stored [K, N] (2048 x 4096
        # on 256x224 pairs, 19 N tiles, K = 785 x 64 + 24):
        #
        #     tcgen05_tma_next_full_tile = tile_offset_0 + cutlass.Int32(256) <= cutlass.Int32(2048) and tile_offset_1 < cutlass.Int32(4096) and (tile_offset_2 + cutlass.Int32(448) < cutlass.Int32(50264))
        #
        # A partial last M tile keeps whole K tiles; the M-paired tile takes
        # whole 512-row tiles and both TMEM accumulator stages (one per
        # subtile, ``cute_mma``'s M-paired envelope).
        or (m % bm and not (sixteen_bit and k % bk == 0))
        or (block_m == 2 * TCGEN05_TWO_CTA_BLOCK_M and (m % bm or acc_stages != 2))
        or (n % width and not pair256_clipped_ok)
        or (
            facts.input_dtype == torch.float8_e4m3fn
            and (facts.extended_epilogue or block_m == TCGEN05_TWO_CTA_BLOCK_M)
            and not fp8_pair256
        )
        or k < bk
        or (
            facts.batch is not None
            and not batched_partial_tiles
            and bool(m % bm or n % width or k % bk)
        )
        or (k + bk - 1) // bk > tcgen05_two_cta_max_k_tiles(facts.input_dtype.itemsize)
        or type(c_stages) is not int
        or c_stages not in (1, 2, 4)
        or (c_stages == 1 and store_mode != "normal")
        or type(acc_stages) is not int
        or acc_stages not in (1, 2)
        or store_mode not in ("normal", "direct")
        or config.get("pid_type")
        not in ("persistent_blocked", "persistent_interleaved")
        or config.get("tcgen05_grouped_mode") is not None
        or config.get("cute_split_k_workspace")
    ):
        return None
    # Values the family pins; the 16-bit pair keeps the persistent raster's L2
    # grouping and may pair N tiles (A multicast) where they split evenly.
    pinned = dense_aligned_n_defaults(
        acc_stages=acc_stages,
        store_mode=cast("str", store_mode),
        batched=facts.batch is not None,
    )
    if facts.leading_batch:
        # (the batch's grid order is the kernel's: a rank-two order would
        # not name its leading axis)
        pinned.pop("loop_orders")
    # The family's producer is the role-local TMA producer, which one or two
    # A/B-load warps run (``cute_mma._build_shared_ring_producer``).
    pinned.pop("tcgen05_warp_spec_ab_load_warps")
    is_clc_aligned = False
    if pair256_clipped_ok:
        pinned.pop("l2_groupings")
        n_tiles = -(-n // width)
        double_edge = facts.rhs_k_major and m % bm != 0
        # Clipped N over whole K tiles on the 256-row CTA pair: K-major-B
        # double-edge admits 2x1 CLC at any N-tile count (and 2x2 when
        # ``n_tiles`` is even), while whole-M grids (both B orientations)
        # admit 2x2 and CLC when ``n_tiles`` is even so every peer's tile
        # origin stays in bounds (TMA loads zero-fill past N and the 2-D TMA
        # store clips the partial last N tile).
        clipped_n_clc_ok = (
            block_m == TCGEN05_TWO_CTA_BLOCK_M
            and k % bk == 0
            and (double_edge or (m % bm == 0 and n_tiles % 2 == 0))
        )
        # N pairing (A multicast) takes evenly split whole N tiles, or evenly
        # split partial-N whole-K 256-row tiles (whole M or K-major-B
        # double-edge; ``pinned`` keeps ``tcgen05_l2_swizzle_size=1``). A
        # column-major output keeps one N tile per cluster, as the power-of-two
        # pairs do (``seeds._paired_pipeline_parameters``).
        if (
            config.get("tcgen05_cluster_n") == 2
            and not n_paired_tile
            and not facts.output_column_major
            # In a batch the two peers must read the same A tile. Require
            # whole tile pairs on the plain raster, counting N tiles at
            # their physical width.
            and (
                facts.batch is None
                or (
                    facts.plain_epilogue
                    and sixteen_bit
                    and m % bm == 0
                    and n % (2 * width) == 0
                    and k % bk == 0
                    and block_m == TCGEN05_TWO_CTA_BLOCK_M
                    and store_mode == "normal"
                    and config.get("l2_groupings", [1]) == [1]
                )
            )
            and n_tiles % 2 == 0
            and (n % width == 0 or clipped_n_clc_ok)
        ):
            pinned.pop("tcgen05_cluster_n")
        # M pairing (B multicast across two CTA pairs: cluster_m=4, cluster_n=1)
        # takes unbatched whole-K grids with an even M-tile count on the plain
        # ungrouped static schedule (or swapped column-major 1-D bias, which
        # hoists 4 scalars per subtile with zero bias SMEM).
        if (
            config.get("tcgen05_cluster_m") == 4
            and not n_paired_tile
            and config.get("tcgen05_cluster_n", 1) == 1
            and (facts.plain_epilogue or facts.swapped_colvec_bias)
            and block_m in (TCGEN05_TWO_CTA_BLOCK_M, 2 * TCGEN05_TWO_CTA_BLOCK_M)
            and facts.batch is None
            and m % block_m == 0
            and (m // block_m) % 2 == 0
            and k % bk == 0
            and config.get("l2_groupings", [1]) == [1]
        ):
            pinned.pop("tcgen05_cluster_m")
        # 256-row and 512-row unbatched row-major aligned-N pairs may also run
        # the CLC scheduler (``role_local_with_scheduler``, 1 scheduler warp)
        # on whole K tiles when the cluster launch count fits CUDA's 65,535
        # grid-z cap (``TCGEN05_CLC_MAX_GRID_CLUSTERS``), pricing
        # ``TCGEN05_CLC_SCHEDULER_SMEM_BYTES`` beside the AB/C rings below.
        clc_cluster_n = 2 if "tcgen05_cluster_n" not in pinned else 1
        clc_clusters = -(-m // block_m) * -(-n_tiles // clc_cluster_n)
        if (
            block_m in (TCGEN05_TWO_CTA_BLOCK_M, 2 * TCGEN05_TWO_CTA_BLOCK_M)
            and not n_paired_tile
            and "tcgen05_cluster_m" in pinned
            and facts.batch is None
            and not facts.output_column_major
            and not facts.row_reduction_partials
            and k % bk == 0
            and (n % width == 0 or clipped_n_clc_ok)
            and clc_clusters <= TCGEN05_CLC_MAX_GRID_CLUSTERS
            and config.get(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
            == Tcgen05PersistenceModel.CLC_PERSISTENT.value
            and config.get(TCGEN05_STRATEGY_CONFIG_KEY)
            == Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value
            and config.get(TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY) == 1
        ):
            is_clc_aligned = True
            pinned.pop(TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY)
            pinned.pop(TCGEN05_STRATEGY_CONFIG_KEY)
            pinned.pop(TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY)
    # A residual (an exact-shape auxiliary tile) may be bulk-loaded through
    # the epilogue-issued ring of the 256- or 512-row pair, which its epilogue
    # warps fill without a producer warp (``TCGEN05_AUX_LOAD_MODE_EPI_TMA``);
    # its ring is priced below. bf16 4096x4032x4096 with a bf16 residual on the
    # 256x224 pair (18 whole N tiles), six AB stages, two aux stages:
    #
    #     out[tile_m, tile_n] = (acc + r[tile_m, tile_n].to(torch.float32)).to(out.dtype)
    aux_load_mode = config.get(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY, "simt")
    aux_stages = config.get(
        TCGEN05_AUX_STAGES_CONFIG_KEY, TCGEN05_AUX_STAGE_COUNT_DEFAULT
    )
    staged_aux = (
        aux_load_mode == TCGEN05_AUX_LOAD_MODE_EPI_TMA
        and sixteen_bit
        and not facts.plain_epilogue
        and block_m in (TCGEN05_TWO_CTA_BLOCK_M, 2 * TCGEN05_TWO_CTA_BLOCK_M)
        and smem_facts is not None
        and bool(smem_facts.ring_aux_itemsizes)
    )
    if staged_aux:
        if (
            type(aux_stages) is not int
            or aux_stages not in TCGEN05_EPI_TMA_AUX_STAGE_COUNT_CHOICES
        ):
            return None
        pinned.pop(TCGEN05_AUX_LOAD_MODE_CONFIG_KEY)
    has_rowvec_accounting = smem_facts is not None or rowvec_facts is not None
    aux_load_placement = config.get("tcgen05_aux_load_placement", "post_acc_wait")
    if (
        pair256_clipped_ok
        and not facts.plain_epilogue
        and (
            aux_load_placement == "post_acc_wait"
            # ``pre_acc_wait`` stages promoted row buffers in SMEM; admit it
            # only when complete SMEM or rowvec facts are present to price them.
            or (aux_load_placement == "pre_acc_wait" and has_rowvec_accounting)
        )
    ):
        pinned.pop("tcgen05_aux_load_placement", None)
    if facts.output_count > 1:
        if not sixteen_bit or config.get(FANOUT_CONFIG_KEY) != "shared":
            return None
        pinned.pop(FANOUT_CONFIG_KEY, None)
    # An added operand or an elementwise op is applied beside the normal
    # (TMA) store only, the store its codegen is tested with; the direct
    # (R2G) store keeps the plain and scaled products.
    if facts.extended_epilogue and store_mode != "normal":
        return None
    if any(config.get(key, value) != value for key, value in pinned.items()):
        return None
    # The physical tile is a paired instruction: M128 FP8 with a 64-row,
    # N-permuted per-CTA BF16 D ring, or 16-bit M256 with 128 rows per CTA
    # (M128 with 64: ``dense_aligned_n_block_ms``).
    # Its allocations are exactly those of the native paired pipeline at this
    # width and stored dtype, with the configured epilogue subtile and warp
    # groups; a plain 16-bit store on whole K tiles at a width ``cute_mma``'s
    # plain narrow rule covers takes the plan's (128, 32) subtile over whole
    # N tiles, and over a partial last N tile where
    # ``tcgen05_plain_narrow_subtile_covers_n`` admits one (the TMA store
    # clips a partial last M or N tile), a plain or SIMT additive-aux 16-bit
    # store at 144 or 240 columns the (128, 48) one where its ring fits beside
    # the configured AB ring (below), any other C stage (an FP32 output, a
    # partial last N tile
    # that rule leaves out, a column-major output) the model's own
    # with-source tile.
    (
        effective_rows,
        effective_hoisted_count,
        effective_hoisted_remaining,
    ) = _effective_rowvec_smem_fields(smem_facts, rowvec_facts)
    allocations = Tcgen05PipelineSmemFacts(
        facts.input_dtype.itemsize,
        facts.max_output_itemsize or facts.output_dtype.itemsize,
        facts.capacity_bytes,
        rows=effective_rows,
        output_column_major=facts.output_column_major,
        has_col_exchange=smem_facts is not None and smem_facts.has_col_exchange,
        col_reduction_sink_count=(
            smem_facts.col_reduction_sink_count if smem_facts is not None else 0
        ),
        exchange_bytes=facts.exchange_bytes,
        ring_aux_itemsizes=(
            smem_facts.ring_aux_itemsizes
            if staged_aux and smem_facts is not None
            else ()
        ),
        hoisted_rowvec_expr_count=effective_hoisted_count,
        hoisted_rowvec_remaining_rows=effective_hoisted_remaining,
        output_count=facts.output_count,
    )
    epi_warp_groups = config.get(TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY, 1)
    configured_subtile_n = config.get(TCGEN05_EPI_SUBTILE_N_CONFIG_KEY)
    if type(epi_warp_groups) is not int or epi_warp_groups < 1:
        return None
    # The 16-bit pair's configured subtile partitions the physical width, not
    # the carrier (the FP8 M128 epilogue ignores the knob); a non-positive one
    # is left to the epilogue validation.
    if (
        not sixteen_bit
        or type(configured_subtile_n) is not int
        or configured_subtile_n <= 0
    ):
        configured_subtile_n = None
    elif (
        n_paired_tile
        or width % configured_subtile_n
        or block_m != TCGEN05_TWO_CTA_BLOCK_M
    ):
        # (the 128-row pair and N-paired tiles keep CuTe's with-source tile)
        return None
    # Mirrors ``cute_mma``'s ``tcgen05_plain_narrow_subtile`` decision (and
    # ``_paired_pipeline_store_subtile_n`` for power-of-two pairs): pricing a
    # (128, 32) ring that codegen then renders at (128, 64) would overflow
    # the seven-stage ring (``test_cute_dense_aligned_n`` renders the
    # 192-wide plain pair, whole and over an M or N tail, at the priced
    # subtile). Over an N tail the (128, 64) ring would leave room for six
    # stages only: bf16 1000x10240x2560 on the 192-wide pair (53.3 N tiles),
    # GB300, of cuBLAS in one process, 0.985-0.989 at six AB stages and
    # 1.001-1.009 at seven.
    # Those rules (and the odd-width one below) retile the row-major store
    # only; a column-major output keeps CuTe's with-source tile, which the
    # model prices itself:
    #
    #     tcgen05_store_epi_tile = compute_epilogue_tile_shape(
    #         (256, 224), False, LayoutEnum.COL_MAJOR, cutlass.BFloat16, ...)
    #     # (128, 32): a 128-row box, rows contiguous in the destination
    plain_sixteen_bit_store = (
        sixteen_bit
        and not n_paired_tile
        and facts.output_dtype in (torch.float16, torch.bfloat16)
        and facts.plain_epilogue
        and not facts.output_column_major
        and store_mode == "normal"
        # the narrow and odd-width subtiles retile the 256-row pair's 128-row
        # C tile; the 128-row pair keeps (and is priced at) CuTe's own
        and block_m == TCGEN05_TWO_CTA_BLOCK_M
    )
    store_subtile_n = (
        configured_subtile_n
        if configured_subtile_n is not None
        else TCGEN05_PLAIN_NARROW_SUBTILE_N
        if plain_sixteen_bit_store
        and width in TCGEN05_PLAIN_NARROW_SUBTILE_BLOCK_NS
        and k % bk == 0
        and tcgen05_plain_narrow_subtile_covers_n(
            m, n, k, bm=block_m, bn=width, bk=bk, sm_pairs=sm_pairs
        )
        else None
    )

    # A pair that runs one tile fills at most its K loop's stages
    # (``repair.one_tile_ab_stage_cap``); a persistent walk over more tiles
    # than pairs keeps a deeper ring, which its producer fills with the next
    # tile's k-blocks while the current tile's MMAs and epilogue drain. bf16
    # 131072x144x288 (512 tiles of 256x144 on 76 pairs, five k-blocks a tile)
    # at six stages:
    #
    #     tcgen05_ab_pipeline = _helion_tc_pro.make_tma_umma_pipeline(num_stages=6, ...)
    #     ...
    #     # (the next tile's first k-block takes the sixth slot while the
    #     # MMA warp still holds the current tile's five)
    #     tcgen05_ab_pipeline.producer_acquire(tcgen05_ab_producer_state)
    #
    # GB300, the same pair in one process, of cuBLAS at the K loop's depth /
    # past it: 131072x144x288 0.98 / 1.01-1.02 (6 stages; 8 stages 0.99-1.00),
    # 32768x192x384 1.09 / 1.12 (7), 32768x192x192 1.02 / 1.15 (5-7).
    max_stages = (
        paired_pipeline_max_ab_stages(allocations)
        if facts.plain_epilogue
        else TCGEN05_SMEM_AWARE_MAX_AB_STAGES
    )
    # (a batch's pairs walk every matrix's tiles)
    if facts.matrices * -(-m // block_m) * -(-n // width) <= sm_pairs:
        max_stages = min(max_stages, (k + bk - 1) // bk)
    # A plain 16-bit pair allocates the AB and C rings and nothing else, so
    # its arena is priced as ptxas lays it out (``plain_layout``, the
    # measured ``tcgen05_fixed_smem_overhead_bytes``): the 224-wide pair's
    # seventh AB stage beside two (128, 32) C stages takes 231 596 of the
    # 232 448 bytes, which the flat reserve (233 616) refuses. GB300, bf16
    # RC, the same kernel at six and seven stages in one process (median of
    # 15 per-round cuBLAS/Helion ratios), the transposed product's
    # column-major 256x224 tiles: 32768x768x768 0.981 -> 1.022,
    # 32768x512x512 0.980 -> 1.009.
    ring_bytes = functools.partial(
        pipeline_smem_bytes,
        allocations,
        bm=block_m,
        bn=width,
        bk=bk,
        c_stages=c_stages,
        acc_stages=acc_stages,
        epi_warp_groups=epi_warp_groups,
        aux_load_placement=cast("str", aux_load_placement),
        plain_layout=sixteen_bit
        and (facts.plain_epilogue or facts.swapped_colvec_bias),
        **(
            {"aux_load_mode": TCGEN05_AUX_LOAD_MODE_EPI_TMA, "aux_stages": aux_stages}
            if staged_aux
            else {}
        ),
    )
    # The staged ring over a clipped last N tile runs every tile through the
    # partial-output TMA store (``cute_mma``'s
    # ``tcgen05_partial_output_tma_store``), whose row-vector operands (a bias
    # row beside the residual) stage each N tile through the predicated row
    # copy (``store_epilogue``'s ``stage_partial_tma_rowvec``), one
    # physical-width row of each at 128-byte alignment; bf16 4096^3 + bias +
    # residual on the 256x224 pair:
    #
    #     tcgen05_aux_rowvec_smem_layout_0 = cute.make_layout((224,), stride=(1,))
    #     tcgen05_aux_rowvec_smem_ptr_0 = cute.arch.alloc_smem(cutlass.BFloat16, cute.cosize(tcgen05_aux_rowvec_smem_layout_0), alignment=128)
    #
    # (512 bytes priced beside six AB, two C and two aux stages).
    row_bytes = sum(-(-width * size // 128) * 128 for size in row_stage_itemsizes)
    promoted_count = (
        sum(size == 2 for size in row_stage_itemsizes)
        if row_stage_promoted_count is None
        else row_stage_promoted_count
    )
    promoted_row_bytes = promoted_count * (-(-width * 4 // 128) * 128)
    # Register (SIMT) auxiliary loads stage the same rows when every tile of
    # an output-edge pair takes the partial-output TMA store (``cute_mma``'s
    # ``tcgen05_partial_output_tma_store``): one slot per tile, or two plus
    # one promoted FP32 buffer per promoted 16-bit row when the next tile's
    # rows load ahead; the caller names the slots in total.
    row_slots = max(1 if staged_aux and n % width else 0, partial_output_row_slots)
    row_stage_bytes = row_slots * row_bytes + (
        promoted_row_bytes
        if partial_output_row_slots >= TCGEN05_ROW_LOOKAHEAD_SLOTS
        else 0
    )
    clc_bytes = TCGEN05_CLC_SCHEDULER_SMEM_BYTES if is_clc_aligned else 0
    maximum = deepest_fitting_ab_stages(
        lambda stages: (
            ring_bytes(ab_stages=stages, epi_subtile_n=store_subtile_n)
            + row_stage_bytes
            + clc_bytes
        ),
        facts.capacity_bytes,
        max_stages=max_stages,
    )
    if maximum == 0:
        return None
    # A plain or SIMT additive-aux 16-bit pair of a width 48 divides and 32
    # does not (144, 240) stores (128, 48) subtiles where that C ring fits
    # beside the configured AB ring (``cute_mma``'s
    # ``tcgen05_odd_width_subtile_taken``); a deeper ring keeps CuTe's
    # (128, 16), so no AB depth is lost (144 wide: two C stages fit beside
    # eight AB stages either way, four beside seven only). For additive-aux
    # pairs without staged aux rings, the row-stage allocations sit beside the
    # 1024-byte-aligned swizzle rings, so any non-zero row chunk rounds up to
    # a 1024-byte boundary plus 128 B of alignment slack on top of the
    # fixed-overhead layout (verified on GB300 cubins at 256x144x64 ab=8, c=2,
    # (128, 48): 1 bf16 bias row is 231 724 B modeled / 231 720 B measured of
    # 232 448 B opt-in, while 2 fp32 rows model 232 748 B > 232 448 B and drop
    # odd_width_stages to 7 instead of overflowing ptxas).
    odd_width_aux_store = (
        sixteen_bit
        and facts.output_dtype in (torch.float16, torch.bfloat16)
        and facts.additive_aux
        and not facts.pointwise_steps
        and not staged_aux
        and not facts.output_column_major
        and store_mode == "normal"
        and block_m == TCGEN05_TWO_CTA_BLOCK_M
        and tcgen05_odd_width_subtile(width)
    )
    odd_width_raw_row_bytes = (
        max(row_slots, TCGEN05_ROW_LOOKAHEAD_SLOTS) * row_bytes + promoted_row_bytes
        if odd_width_aux_store and row_stage_itemsizes
        else row_stage_bytes
    )
    odd_width_row_stage_bytes = (
        tcgen05_round_up_smem_bytes(odd_width_raw_row_bytes, 1024) + 128
        if odd_width_aux_store and odd_width_raw_row_bytes
        else odd_width_raw_row_bytes
    )
    odd_width_max_ab_stages: int | None = None
    if (
        store_subtile_n is None
        and (plain_sixteen_bit_store or odd_width_aux_store)
        and tcgen05_odd_width_subtile(width)
    ):
        odd_width_stages = deepest_fitting_ab_stages(
            lambda stages: (
                ring_bytes(
                    ab_stages=stages,
                    epi_subtile_n=TCGEN05_ODD_WIDTH_SUBTILE_N,
                    plain_layout=True,
                )
                + odd_width_row_stage_bytes
                + clc_bytes
            ),
            facts.capacity_bytes,
            max_stages=max_stages,
        )
        if 0 < odd_width_stages < maximum:
            odd_width_max_ab_stages = odd_width_stages
        ab_stages = config.get("tcgen05_ab_stages")
        if type(ab_stages) is int and 0 < ab_stages <= odd_width_stages:
            store_subtile_n = TCGEN05_ODD_WIDTH_SUBTILE_N
    col_major_hybrid_32_16 = False
    if (
        store_subtile_n is None
        and not n_paired_tile
        and facts.output_column_major
        and (facts.plain_epilogue or facts.swapped_colvec_bias)
        and not facts.pointwise_steps
        and sixteen_bit
        and facts.output_dtype in (torch.float16, torch.bfloat16)
        and store_mode == "normal"
        and c_stages == 2
        and epi_warp_groups == 1
        and config.get("tcgen05_epi_round_subtiles", 1) == 1
        and width >= 80
        and width % 32 == 16
        and block_m in (TCGEN05_TWO_CTA_BLOCK_M, 2 * TCGEN05_TWO_CTA_BLOCK_M)
    ):
        hybrid_tail_bytes = 128 * 16 * 2
        ab_stages_cfg = config.get("tcgen05_ab_stages")
        if type(ab_stages_cfg) is int and 0 < ab_stages_cfg <= maximum:
            hybrid_bytes = (
                ring_bytes(
                    ab_stages=ab_stages_cfg,
                    epi_subtile_n=32,
                    plain_layout=True,
                )
                + hybrid_tail_bytes
                + row_stage_bytes
                + clc_bytes
            )
            col_major_hybrid_32_16 = hybrid_bytes <= facts.capacity_bytes
    return DenseAlignedNPlan(
        facts.block_ids,
        public,
        physical,
        maximum,
        store_subtile_n,
        odd_width_max_ab_stages,
        col_major_hybrid_32_16,
    )


def one_cta_aligned_n_mn_b_width(width: int) -> bool:
    """Whether the single-CTA tile stages an N-major B (a [K, N] row-major
    weight) at a ``width``-column tile in whole swizzle atoms of at least
    ``TCGEN05_ALIGNED_N_MN_B_ROW_BYTES``: one CTA stages the whole width as
    one SMEM row of B, so 96, 160, 192 and 224 bf16 columns take 64- or
    128-byte atoms, and 80, 112, 144, 176, 208 and 240 only 32-byte ones,
    which the CTA pair streams at 0.66 of cuBLAS (``dense_aligned_n_mn_b_width``,
    whose CTAs stage half rows)."""
    return dense_aligned_n_mn_b_width(2 * width, 2)


def one_cta_aligned_n_plan(
    facts: DenseGemmFacts | None,
    config: Mapping[str, object],
    tile: tuple[int, int, int],
    *,
    bounds: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    sm_count: int,
    smem_facts: Tcgen05PipelineSmemFacts | None = None,
    rowvec_facts: Tcgen05RowvecAuxFacts | None = None,
    row_stage_itemsizes: tuple[int, ...] = (),
    row_stage_promoted_count: int | None = None,
    partial_output_row_slots: int = 0,
) -> DenseAlignedNPlan | None:
    """The single-CTA aligned-N tile: a 64- or 128-row CtaGroup.ONE tile
    whose MMA N is the physical width (``ONE_CTA_ALIGNED_N_CHOICES``) behind
    its power-of-two carrier, on the persistent one-CTA schedule, for a 16-bit
    single-output GEMM without exact-shape 2-D auxiliary operands over whole M
    and K tiles (plain, pointwise, or 1-D broadcast-aux epilogues). A partial
    last N tile runs that schedule's N edge: the producer issues the tile's B
    box whole (TMA zero-fills its rows past N) and the store clips the tile
    at N.

    A 16-bit output only (the normal TMA store for fused epilogues), and an
    N-major B only at widths whose SMEM rows hold 64-byte swizzle atoms or
    wider (``one_cta_aligned_n_mn_b_width``).

    A skinny GEMM tiles only its N side, so a power-of-two width quantizes
    the wave coarsely where a width in between fills it: bf16 64x14336x4096
    as written (one 64-row M tile) runs 224 tiles of 64x64 (1.47 waves of
    152 SMs) or 112 of 64x128 (0.74), and 150 of 64x96 in one wave; cuBLAS
    runs that grid (``nvjet ... 96x64 ... 10 stages``).

    The arena is the one-CTA byte model's at the physical width
    (``one_cta_pipeline_smem_bytes``: the AB ring, the default C ring and
    the barriers), minus the actual SMEM staged for any 1-D row-vector
    operands on partial-N / lookahead tiles; a grid of at most one tile per
    CTA fills at most its K loop's stages.
    """
    width = config.get(TILE_N_KEY, 0)
    if (
        facts is None
        # (a batch of matrices runs the CTA pairs: the one-CTA tile's grid
        # and edges were measured on rank-2 GEMMs only)
        or facts.batch is not None
        or not dense_aligned_n_sixteen_bit(facts.input_dtype)
        or facts.output_dtype not in (torch.float16, torch.bfloat16)
        # Single-CTA aligned-N handles plain, pointwise, and broadcast-aux
        # epilogues (no exact-shape 2-D aux ring or multi-output fanout).
        or facts.has_2d_aux
        or facts.output_count > 1
        or facts.capacity_bytes <= 0
        or type(width) is not int
        or width not in ONE_CTA_ALIGNED_N_CHOICES
        or any(type(value) is not int for value in tile)
        # (an N-major B: whole 64-byte swizzle atoms per SMEM row)
        or not (facts.rhs_k_major or one_cta_aligned_n_mn_b_width(width))
    ):
        return None
    bm, _bn, bk = tile
    public = (bm, carrier_n(width), bk)
    physical = (bm, width, bk)
    m, n, k = facts.shape
    c_stages = config.get("tcgen05_c_stages", 2)
    acc_stages = config.get("tcgen05_acc_stages", 2)
    store_mode = config.get("tcgen05_c_store_mode", "normal")
    subtile_n = config.get(TCGEN05_EPI_SUBTILE_N_CONFIG_KEY)
    epi_warp_groups = config.get(TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY, 1)
    if (
        bm not in ONE_CTA_ALIGNED_N_BLOCK_MS
        or bk not in ONE_CTA_ALIGNED_N_BLOCK_KS
        or tile not in (public, physical)
        or any(
            not low <= value <= high
            for candidate in (public, physical)
            for value, (low, high) in zip(candidate, bounds, strict=True)
        )
        # whole M and K tiles; N at least one tile wide (a partial last N
        # tile runs the one-CTA N edge)
        or m % bm
        or k % bk
        or n < width
        # (the direct store writes a plain row-major output only)
        or (
            (facts.output_column_major or facts.extended_epilogue)
            and store_mode == "direct"
        )
        or type(c_stages) is not int
        or c_stages not in (2, 4)
        or type(acc_stages) is not int
        or acc_stages not in (1, 2)
        or store_mode not in ("normal", "direct")
        # the default epilogue tile and one epilogue warp group
        or (type(subtile_n) is int and subtile_n > 0)
        or epi_warp_groups != 1
        or config.get("pid_type")
        not in ("persistent_blocked", "persistent_interleaved")
        or config.get("tcgen05_grouped_mode") is not None
        or config.get("cute_split_k_workspace")
        or config.get("tcgen05_split_k", 1) not in (1, None)
    ):
        return None
    pinned = one_cta_aligned_n_defaults(
        acc_stages=acc_stages, store_mode=cast("str", store_mode)
    )
    if (
        not facts.plain_epilogue
        and bm == TCGEN05_ONE_CTA_MIN_BLOCK_M
        and width <= 128
        and config.get(TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY)
        == TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
    ):
        pinned[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = (
            TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT
        )
    if any(config.get(key, value) != value for key, value in pinned.items()):
        return None
    # Fused one-CTA epilogues can allocate hoisted row-vector subexpression
    # buffers in SMEM; require complete SMEM or rowvec facts to price them.
    if not facts.plain_epilogue and smem_facts is None and rowvec_facts is None:
        return None
    # Price the actual SMEM staged for every 1-D row-vector operand (including
    # lookahead slots and promoted FP32 buffers) against the one-CTA arena.
    row_bytes = sum(-(-width * size // 128) * 128 for size in row_stage_itemsizes)
    promoted_count = (
        sum(size == 2 for size in row_stage_itemsizes)
        if row_stage_promoted_count is None
        else row_stage_promoted_count
    )
    promoted_row_bytes = promoted_count * (-(-width * 4 // 128) * 128)
    row_slots = max(
        1 if (n % width and row_stage_itemsizes) else 0, partial_output_row_slots
    )
    row_stage_bytes = row_slots * row_bytes + (
        promoted_row_bytes
        if partial_output_row_slots >= TCGEN05_ROW_LOOKAHEAD_SLOTS
        else 0
    )
    if row_stage_bytes >= facts.capacity_bytes:
        return None
    (
        effective_rows,
        effective_hoisted_count,
        effective_hoisted_remaining,
    ) = _effective_rowvec_smem_fields(smem_facts, rowvec_facts)
    allocations = Tcgen05PipelineSmemFacts(
        facts.input_dtype.itemsize,
        facts.output_dtype.itemsize,
        facts.capacity_bytes - row_stage_bytes,
        rows=effective_rows,
        output_column_major=facts.output_column_major,
        has_col_exchange=smem_facts is not None and smem_facts.has_col_exchange,
        col_reduction_sink_count=(
            smem_facts.col_reduction_sink_count if smem_facts is not None else 0
        ),
        hoisted_rowvec_expr_count=effective_hoisted_count,
        hoisted_rowvec_remaining_rows=effective_hoisted_remaining,
        output_count=facts.output_count,
    )
    max_stages = TCGEN05_SMEM_AWARE_MAX_AB_STAGES
    if (m // bm) * -(-n // width) <= sm_count:
        max_stages = min(max_stages, k // bk)
    # The ring is priced beside the C ring on either store. A 64-row tile
    # over a partial last N tile and the register-direct store allocate
    # none, but the stage that room would hold loses: bf16 64x14336x4096 on
    # 150 tiles of 64x96x64, GB300, in one process, nine / ten / eleven AB
    # stages 20.40 / 20.01 / 20.31 us.
    maximum = max_one_cta_pipeline_ab_stages(
        allocations,
        bm=bm,
        bn=width,
        bk=bk,
        c_stages=c_stages,
        acc_stages=acc_stages,
        max_stages=max_stages,
    )
    if maximum == 0:
        return None
    return DenseAlignedNPlan(facts.block_ids, public, physical, maximum)


# The power-of-two widths the single-CTA aligned-N widths are ranked against
# (``one_cta_aligned_n_widths``): the one-CTA tiles the small-grid seeds and
# the search run.
ONE_CTA_ALIGNED_N_REFERENCE_WIDTHS = (16, 32, 64, 128, 256)


def one_cta_aligned_n_widths(
    m: int, n: int, *, block_m: int, sm_count: int
) -> tuple[int, ...]:
    """The aligned widths (``ONE_CTA_ALIGNED_N_CHOICES``) whose single-CTA grid over
    an ``m`` x ``n`` output of ``block_m``-row tiles runs ahead of every
    power-of-two one-CTA width (``ONE_CTA_ALIGNED_N_REFERENCE_WIDTHS``), the
    best first. A skinny GEMM streams its operands: each tile reads its
    ``block_m`` rows of A and ``width`` rows of B per K step, so a width's
    time is its waves times ``block_m + width``. bf16 64x14336x4096 as
    written, 152 SMs: 150 tiles of 64x96 in one wave (160) and 128 of
    64x112 (176) rank ahead of 112 of 64x128 (192) and 224 of 64x64 in two
    waves (256); GB300, in one process, 20.00 / 20.38 / 20.96 us (64x64x128:
    21.61 us).
    """

    def cost(width: int) -> int:
        tiles = -(-m // block_m) * -(-n // width)
        return -(-tiles // sm_count) * (block_m + width)

    references = [w for w in ONE_CTA_ALIGNED_N_REFERENCE_WIDTHS if w <= n]
    if not references or sm_count <= 0:
        return ()
    limit = min(map(cost, references))
    return tuple(
        width
        for _cost, width in sorted(
            (cost(width), width)
            for width in ONE_CTA_ALIGNED_N_CHOICES
            if width <= n and cost(width) < limit
        )
    )


def merged_one_cta_aligned_n_widths(
    shapes: Sequence[tuple[int, int, int]],
    *,
    block_m: int,
    sm_count: int,
) -> tuple[int, ...]:
    """The single-CTA aligned widths (``ONE_CTA_ALIGNED_N_CHOICES``) whose
    merged one-CTA grid over ``shapes`` runs ahead of every power-of-two
    one-CTA width, the best first, under ``one_cta_aligned_n_widths``'s
    streaming cost model. bf16 64x8192 into N = (8192, 1024, 1024) on 152
    SMs: 64x80 runs 129 CTAs in one wave (cost 144 vs 192 at 64x128 and 256
    at 64x64; 28.39 us vs 40.80 on 128x64 pairs, GB300); 64x4096 into
    (4096, 1024, 1024): 64x48 runs 130 CTAs in one wave (cost 112 vs 128 at
    64x64; 10.22 us vs 10.73 on 128x128 pairs, GB300)."""
    if not shapes or sm_count <= 0:
        return ()
    min_n = min(n for _m, n, _k in shapes)

    def cost(width: int) -> int:
        tiles = sum(-(-m // block_m) * -(-n // width) for m, n, _k in shapes)
        return -(-tiles // sm_count) * (block_m + width)

    references = [w for w in ONE_CTA_ALIGNED_N_REFERENCE_WIDTHS if w <= min_n]
    if not references:
        return ()
    limit = min(map(cost, references))
    return tuple(
        width
        for _cost, width in sorted(
            (cost(width), width)
            for width in ONE_CTA_ALIGNED_N_CHOICES
            if width <= min_n and cost(width) < limit
        )
    )
