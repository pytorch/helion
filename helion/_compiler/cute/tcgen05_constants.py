"""Constants and byte models of the tcgen05 GEMM family (an import leaf).

Role: knob table.  The validated tile envelopes (``TCGEN05_TWO_CTA_BLOCK_M``,
...), the config-key names (``TCGEN05_*_CONFIG_KEY``) and the per-CTA SMEM /
per-thread fragment byte models the planners and the search surface price
schedules with (``tcgen05_ab_smem_bytes_per_cta``,
``tcgen05_c_smem_bytes_per_cta``, ``tcgen05_aux_ring_smem_bytes_per_cta``, the
grouped-worklist profiles of ``resolve_tcgen05_grouped_worklist_mma_profile``).
``state.py``, ``tcgen05_config/``, ``cute_mma`` and the heuristics import it;
it imports nothing from them.
"""

from __future__ import annotations

from enum import IntEnum
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

    import torch

# (M, N, K) tiles offered by CuteCollectiveMatmulHeuristic.
COLLECTIVE_SEED_TILES = (
    (64, 32, 64),
    (64, 64, 64),
    (32, 32, 64),
    (32, 32, 32),
    (128, 32, 64),
    (64, 32, 32),
    (128, 64, 128),
    (64, 64, 128),
    (32, 64, 32),
    (32, 64, 64),
)

# Validated CtaGroup.TWO autotune/runtime envelope for the B200 CuTe path.
# Re-verify the K-cap runtime and guard-boundary tests before raising the
# K-tile threshold or broadening the tile shape.
TCGEN05_TWO_CTA_BLOCK_M = 256
TCGEN05_TWO_CTA_BLOCK_N = 256
# The 5000x5000x5000 bias_residual_gelu CLC + aux-TMA scheduler family
# measures faster with a narrower N tile while keeping the validated
# CtaGroup.TWO M tile and K-tail shape. Autotune can admit the same
# narrow tile for other shapes that still have an N edge at this size.
TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_N = 128
# The N tile of a GEMM one narrow N tile wide (an N of more than half of
# it, up to all of it) that runs the 256 x N CtaGroup.TWO pair
# (``facts.narrow_n_pair_gemm``): the 256x256 projection would run half of
# every MMA past N.
TCGEN05_TWO_CTA_NARROW_BLOCK_N = 128
# The narrow-N Target8 row has enough SMEM headroom at ab=2 to double the
# K tile. B200 measurements put this ahead of the older narrow-N K=128 row.
TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_BLOCK_K = 256
# With partial-output TMA store and row-vector aux staging, the same narrow-N
# CLC + aux-TMA row runs faster with two accumulator stages than the historical
# edge-family default.
TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_ACC_STAGES = 2
# The K tiles a CtaGroup.TWO pair loops over (``k_tile_count``) where
# ``tcgen05_two_cta_max_k_tiles`` sets no deeper bound: the envelope the FP8,
# grouped, N-edge-cluster and default-heuristic families were validated in.
TCGEN05_TWO_CTA_MAX_K_TILES = 256
# A 16-bit dense pair's K-tile bound (the search's cluster_m=2 admission, the
# aligned-N plan, the role-local runtime). The pair's K loop is a runtime loop
# whatever its trip count:
#     for tile_offset_2 in range(cutlass.Int32(0), cutlass.Int32(50272), cutlass.Int32(_BLOCK_SIZE_2)):
# so the bound only covers what has been measured: twice the deepest GEMM
# timed (4096x1536x128104: 2002 tiles of 64). At 256 tiles (K = 16384 at
# bk = 64) every deeper GEMM ran one-CTA tiles: GB300, bf16, full-effort
# autotune, of stock Inductor (cuBLAS), one-CTA -> pair: 4096x1536x128104
# 0.63 -> 0.98, 8192x768x50272 0.75 -> 0.97, 32768x512x30528 0.90 -> 1.07,
# 16384x768x30528 0.93 -> 1.11, 32768x768x30528 0.93 -> 1.12.
TCGEN05_TWO_CTA_SIXTEEN_BIT_MAX_K_TILES = 4096


def tcgen05_two_cta_max_k_tiles(itemsize: int) -> int:
    """The K tiles a dense CtaGroup.TWO pair over operands of ``itemsize``
    bytes loops over at most (16-bit: ``TCGEN05_TWO_CTA_SIXTEEN_BIT_MAX_K_TILES``)."""
    if itemsize == 2:
        return TCGEN05_TWO_CTA_SIXTEEN_BIT_MAX_K_TILES
    return TCGEN05_TWO_CTA_MAX_K_TILES


# The edge + K-tail CtaGroup.TWO search family (ragged M with ragged N, or a
# 16-bit K tail on whole tiles; ``enable_cute_tcgen05_search``): originally
# validated on large square-ish GEMMs (5000^3), it holds on every ragged
# shape probed from 1000 to 4160 (bf16 3000^3 45 us against cuBLAS's 45,
# 1500x2500x3000 47.5 against 118.6, 2048x2048x2050 30.7 against 71.6, all
# matching torch within bf16 rounding) and, through its 128-row CTA pair
# (``tcgen05_config.repair.plain_pair128_admitted``), down to 1000^3 (the
# pair 7.2 us burst / 8.2 us sustained against cuBLAS's 6.5 / 7.4 in the
# interleaved runs; the flat one-CTA winner 8.4 burst). The quarter-wave
# work gate in ``enable_cute_tcgen05_search`` counts 128x128 tiles for
# 16-bit operands, so it keeps the family off grids too small to fill a
# quarter of the SMs even with those pairs; the floor only needs to exclude
# the launch-bound regime.
TCGEN05_TWO_CTA_EDGE_K_TAIL_MIN_DIM = 256
# Smallest K tile the planner caps a K-tail shape to so that whole K tiles
# keep the persistent and CtaGroup.TWO schedules (``enable_cute_tcgen05_search``);
# a K no such tile divides is the edge + K-tail family's K tail.
TCGEN05_WHOLE_K_TILE_MIN = 64
# The narrowest power-of-two N tile over which the persistent one-CTA K-tail
# kernel is admitted when N is no multiple of the search's widest N tile
# (``search_plan``'s ``allow_k_tail_persistent_pid_types``): the measured
# family's 128 columns (bf16 16384x384x54, N = 3 x 128).
TCGEN05_K_TAIL_PERSISTENT_MIN_N = 128
# The tile of the edge family's 128-row CTA pair (each CTA owns 64 rows of a
# 128 x 128 pair tile); the planner counts a 16-bit edge grid in these.
TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK = 128
# Narrowest N tile of the ragged batched tcgen05 path: at bn <= 16 the
# lowering emits no MMA body for a partial batched tile (the output stayed
# unwritten), so those configs keep the generic lowering in every gate, and
# a batched GEMM whose N admits no wider tile keeps the generic search.
RAGGED_BATCHED_MIN_BLOCK_N = 32
# That same family is validated only at this K/stage point. The output-edge
# full-tile TMA-store epilogue needs an extra SMEM tile, so the edge seed must
# stay within ``TCGEN05_TWO_CTA_EDGE_TMA_STORE_MAX_AB_STAGES``. Larger explicit
# AB-stage configs keep the TMA store where the arena model fits its C ring
# (``smem.output_edge_tma_store_smem_fits``) and take the SIMT store
# otherwise.
TCGEN05_TWO_CTA_EDGE_K_TAIL_BLOCK_K = 128
TCGEN05_TWO_CTA_EDGE_K_TAIL_AB_STAGES = 2
TCGEN05_TWO_CTA_EDGE_K_TAIL_ACC_STAGES = 1
# Half-depth K tile for the deep-AB edge family: bk=64 halves the per-stage
# AB SMEM so 16-bit operands fit a 5-stage AB pipeline within the B200 budget
# (bf16 5000^3 measures 948 vs 815 TFLOP/s against the bk=128 edge seed).
TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K = 64
# nvjet's ``64x6`` staging for the full-tile 256x256 cluster-2x2 family: six
# bk=64 stages hold the same 192 KB as three bk=128 stages, so the deep seed
# only trades stage granularity (earlier first MMA, shorter drain).
TCGEN05_TWO_CTA_DEEP_AB_STAGES = 6
# One-wave two-CTA tiles: 256 x {128, 64} CtaGroup.TWO tiles for GEMMs whose
# 256x256 grid leaves most SMs idle (cuBLAS's nvjet picks 2-CTA 128x64 tiles
# in 2x2 clusters with a 64x10 K ring for fp16 1024^3).  Admitted by the
# search projection and seeded when the 256x256 grid is below the SM count.
TCGEN05_TWO_CTA_ONE_WAVE_BLOCK_NS = (128, 64)
# N tiles of the one-wave family's 128-row CTA pair (each CTA owns 64 rows),
# widest first (``tcgen05_config.repair.plain_pair128_widths``). The 64-wide
# pair is cuBLAS's tile for the grids the 128-wide one leaves half empty
# (nvjet ``64x64_64x16_2x2_2cta`` on bf16 1500x384x384: 72 pairs of 128x64,
# against 36 of 128x128).
TCGEN05_TWO_CTA_PAIR128_ONE_WAVE_BLOCK_NS = (128, 64)


def tcgen05_edge_pair128_narrow_width_fits(*, rows: int, n: int, num_sms: int) -> bool:
    """Whether the edge K-tail family's 128-row CTA pairs also run the
    narrowest one-wave width (``TCGEN05_TWO_CTA_PAIR128_ONE_WAVE_BLOCK_NS``,
    64; ``repair.plain_pair128_widths``): ``n`` whole 64-wide N tiles whose
    grid of ``rows`` 128-row pair rows holds at most one CTA per SM, as the
    one-wave family's 64-wide pair. bf16 128x4096x1000 with b stored [K, N]
    (K = 15 x 64 + 40): 64 pairs of 128x64 (128 CTAs) in one wave, where the
    128x128 pair puts 64 CTAs on GB300's 152 SMs; bf16 1000x1024x1000 would
    take 128 pairs of 128x64, two waves, and keeps the 128x128 pair."""
    narrow = min(TCGEN05_TWO_CTA_PAIR128_ONE_WAVE_BLOCK_NS)
    return num_sms > 0 and n % narrow == 0 and 2 * rows * (n // narrow) <= num_sms


# The N tiles the tcgen05 CTA pair (``tcgen05_cluster_m=2`` on the 256-row
# pair tile) runs its MMA at throughout the backend: the paired pipeline, the
# materialized two-CTA regions and the cluster_m=2 search projection all take
# ``bn in (64, 128, 256)``.
TCGEN05_TWO_CTA_PAIR_BLOCK_NS = (256, 128, 64)
# The post row-vector-staging Target8 CLC + aux-TMA edge rows now measure
# fastest with two accumulator stages. Keep the historical edge-family default
# above for non-CLC/non-aux variants. Narrow-N keeps a separate value above.
TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_ACC_STAGES = 2
# The 5000x5000x5000 bias_residual_gelu edge+K-tail reference sweep on B200
# showed the hybrid TMA/SIMT store running faster with two C-store stages than
# with the earlier four-stage seed.
TCGEN05_TWO_CTA_EDGE_K_TAIL_C_STAGES = 2
# The same reference sweep converged on a smaller L2 scheduler group plus the
# four-tile L2 swizzle. Keep these with the edge+K-tail stage tuple so the
# seeded/fixed CtaGroup.TWO family starts at the measured production row.
TCGEN05_TWO_CTA_EDGE_K_TAIL_L2_GROUPING = 2
# The wide-N CLC + aux-TMA Target8 row prefers an intermediate tile scheduler
# group. Narrow-N keeps its separate grouping below.
TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_L2_GROUPING = 8
# CLC + aux-TMA edge rows measure faster when the matmul K loop is flattened,
# has accumulator multi-buffering disabled, and is warp specialized.
TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_K_RANGE_FLATTEN = True
TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_K_RANGE_MULTI_BUFFER = False
TCGEN05_TWO_CTA_EDGE_K_TAIL_CLC_AUX_TMA_K_RANGE_WARP_SPECIALIZE = True
TCGEN05_TWO_CTA_EDGE_K_TAIL_NARROW_L2_GROUPING = 16
TCGEN05_TWO_CTA_EDGE_K_TAIL_L2_SWIZZLE_SIZE = 4
# The scheduler full/edge split scans the same static tile space twice. On the
# 5000x5000x5000 bias_residual_gelu target, keeping the split path at size=1
# (no scheduler swizzle) measured faster than the monolithic edge seed's size=4.
TCGEN05_TWO_CTA_EDGE_K_TAIL_SCHEDULER_L2_SWIZZLE_SIZE = 1
TCGEN05_TWO_CTA_EDGE_TMA_STORE_MAX_AB_STAGES = 2
# Plain 16-bit two-CTA epilogues take the (128, 32) subtile (and the
# explicit-store family's no-unroll K loop) on these N tiles, where CuTe's
# with-source rule would give (128, 64); narrower tiles already get (128, 32)
# from the default rule. Measured in ``cute_mma`` next to the decision
# (``tcgen05_plain_narrow_subtile``); 192 is the aligned-N physical tile.
TCGEN05_PLAIN_NARROW_SUBTILE_BLOCK_N = 256
TCGEN05_PLAIN_NARROW_SUBTILE_BLOCK_NS = (192, TCGEN05_PLAIN_NARROW_SUBTILE_BLOCK_N)
# The C-ring subtile width of that rule: ``(128, 32)`` stages.
TCGEN05_PLAIN_NARROW_SUBTILE_N = 32
# Plain 16-bit pairs whose physical width 48 divides and 32 does not (the
# aligned-N family's 144 and 240) take ``(128, 48)`` subtiles, where CuTe's
# with-source rule halves its 64-column target down to (128, 16). Measured in
# ``cute_mma`` next to the decision (``tcgen05_odd_width_subtile``).
TCGEN05_ODD_WIDTH_SUBTILE_N = 48


def tcgen05_m_pair_keeps_wide_epilogue_subtile(*, bm: int, c_stages: int) -> bool:
    """Whether an M-paired 512-row tile skips the narrow (128, 32) subtile
    and keeps CuTe's default (128, 64) epilogue subtile."""
    return bm == 2 * TCGEN05_TWO_CTA_BLOCK_M and c_stages <= 2


def tcgen05_odd_width_subtile(width: int) -> bool:
    """Whether a plain 16-bit pair of physical ``width`` stores (128, 48)
    subtiles: 144 = 3 x 48, 240 = 5 x 48 (a width 32 divides keeps CuTe's
    rule, and 112 or 176 have no wider 16-column multiple than the whole
    tile, which costs AB stages)."""
    return width % TCGEN05_ODD_WIDTH_SUBTILE_N == 0 and width % 32 != 0


# The radix-store admission box, (the 64-row MMA tile's accumulator rows, the
# plain narrow rule's 32 columns): the pre-filter admits a hierarchical
# destination whose innermost runs hold whole boxes of it, the smallest
# epilogue tile a tcgen05 tile renders (the store lowering checks the
# configured tile, and refuses one that crosses a run: a batched head merge's
# 64-row runs, ``[B * H, 64, S]`` tiles stored transposed, take 64-row tiles).
TCGEN05_RADIX_STORE_BOX_M = 64
TCGEN05_RADIX_STORE_BOX_N = TCGEN05_PLAIN_NARROW_SUBTILE_N
# The wave-quantized pair-tile time that ranks 16-bit pair widths
# (``facts._dense_aligned_n_clipped_widths``; rough constants). The
# operand stream per K block relative to the MMA time per column: (256 +
# width) x 64 x 2 B from L2 at ~270 GB/s per SM pair (~20 TB/s over 74)
# against 2 x 256 x width x 64 FLOP at ~30 TFLOP/s per pair, so tiles narrower
# than ~200 columns are stream-bound. A tile's fixed prologue and epilogue, in
# 256-wide K blocks (~2.4k cycles measured at 1000x4096x2880). A width that
# clips its last N tile must save at least the minimum gain over every
# reference width to be seeded (the autotune-off default picks among the
# seeds): the model ranked a clipped 256x224 tile 12% ahead of 256x256 where
# it measured 13% behind (B200, bf16 -> fp32 3072x1024x6272). The search,
# which measures its samples, tries every clipped width the model ranks ahead
# of the references: on GB300 the model ranked bf16 1000x4096x2880's clipped
# 256x224 tile (one wave of 76 pairs) 11% ahead of 256x256 and it measured
# 10% ahead, and 2048x2560x2560's 256x144 tile (two waves of 72 pairs, as
# nvjet tiles it) 4% ahead of 256x160, measured 3% ahead.
TCGEN05_PAIR_TILE_STREAM_RATIO = 0.44
TCGEN05_PAIR_TILE_FIXED_KBLOCKS = 4.5
TCGEN05_ALIGNED_N_CLIPPED_MIN_GAIN = 0.15
TCGEN05_ALIGNED_N_CLIPPED_SEARCH_MIN_GAIN = 0.0
# The operand rows a pair tile reads from HBM per K block, relative to the
# MMA time per column (``dense_aligned_n.batched_pair_tile_wave_cost``): a
# CTA pair's share of the HBM stream, ~89 GB/s (6.8 TB/s over GB300's 76
# pairs, the rate bf16 32 x 4096x128x4096 runs at), against the ~290 GB/s of
# its L2 stream (``TCGEN05_PAIR_TILE_STREAM_RATIO``). The model's units are
# then ~1 ns of a pair: its 704 K blocks a pair on 128x160 tiles priced
# 167.2k and ran 166.7 us (CUTLASS's 2-CTA tile, one process, GB300).
TCGEN05_PAIR_TILE_HBM_RATIO = 1.44
# The lead in ``batched_pair_tile_wave_cost`` from which a batched 16-bit
# GEMM's autotune-off default takes the clipped aligned width that model
# ranks first (``CuteTcgen05DefaultTileHeuristic._batched_aligned_n_default``)
# and helion.inductor lowers a batched product as its transposed product
# (``search_plan.tcgen05_transposes_wave_quantized_batched_product``). The
# model prices HBM-bound tiles within 0.6% of their measured time where
# the last wave is half full or more (above): bf16 32 x 4096x128x4096 models
# a 1.019 lead for 128x160 transposed and ran 1.012 / 1.021 (sustained /
# burst) ahead of 256x128 as written.
TCGEN05_BATCHED_PAIR_TILE_MIN_GAIN = 1.01


def tcgen05_plain_narrow_subtile_covers_n(
    m: int, n: int, k: int, *, bm: int, bn: int, bk: int, sm_pairs: int
) -> bool:
    """Whether the plain narrow ``(128, TCGEN05_PLAIN_NARROW_SUBTILE_N)``
    subtile takes a ``bm`` x ``bn`` pair tile over an ``m`` x ``n`` x ``k``
    product: whole N tiles, or a partial last N tile where a tile's epilogue
    hides behind the next tile's mainloop, so the narrower C ring pays (it
    leaves the 192-wide pair its seventh AB stage, and its 8 KiB rounds
    interleave with the mainloop's loads). That takes CTAs with a next tile
    (more tiles than ``sm_pairs`` CTA pairs) and a K loop longer than the
    pair tile's fixed prologue and epilogue (``TCGEN05_PAIR_TILE_FIXED_KBLOCKS``
    K blocks); otherwise the epilogue is on the critical path and twice the
    rounds cost more than they save. bf16, GB300, the old and new kernel of
    one config in one process, of cuBLAS: 1000x10240x2560 (216 192-wide
    tiles, 40 K blocks) 0.970 -> 1.005 at seven AB stages, 4096x8008x2560
    (512 256-wide tiles) 0.980 -> 0.993; but 4096x1000xK (64 256-wide tiles
    on 76 pairs, one wave) loses at every K from 64 to 2048 (-0.6..-3.4%),
    and the batched 768 x 200x200x64 (one K block per 200-of-256-column
    tile) reads 1.043 -> 0.950. ``m`` and ``n`` are one matrix's: a batched
    product counts one matrix's tiles, so a batch of 300 200x200x512
    matrices (300 pair tiles) keeps CuTe's tile too (not measured).
    """
    tiles = -(-m // bm) * -(-n // bn)
    return n % bn == 0 or (
        k // bk > TCGEN05_PAIR_TILE_FIXED_KBLOCKS and tiles > sm_pairs
    )


# The modeled gain (``dense_aligned_n.transposed_pair_tile_gain``) from which
# helion.inductor lowers a 16-bit matmul as its transposed product. GB300,
# bf16 RC, cuBLAS time / Helion time, both orientations autotuned in one
# process (quick), modeled gain: as written / transposed:
#   0.88 1000x4096x4096 1.03 / 0.95, 0.92 16384x384x768 1.06 / 0.97,
#   0.97 1000x2880x4096 1.06 / 0.56; 1.00 25344x768x3072 1.01 / 1.02,
#   1.03 8192x768x768 1.06 / 1.06, 1.04 32768x768x3072 1.00 / 1.00;
#   1.03 8192x768x3072 1.04 / 1.10, 1.11 8192x1024x1024 0.96 / 1.02;
# and full effort against 224-wide transposed pairs, modeled 1.11-1.13:
# 16384x1024x4096 0.92 / 1.04, 8192x1024x4096 0.98 / 1.09, 4096x1024x4096
# 0.99 / 1.07, 16384x768x3072 0.99 / 1.09, 25088x512x2048 1.03 / 1.11,
# 25088x512x1024 1.06 / 1.09, 8192x512x2048 1.01 / 1.04, 32768x256x1024
# 1.00 / 1.02. The model ranks the orientations by wave-quantized pair
# tiles alone: every loss sits below 1.0, the gains from 1.0 to 1.04 split
# (ties), and the first clear win is at 1.033.
TCGEN05_TRANSPOSED_PRODUCT_MIN_GAIN = 1.03
# The most K blocks (64 deep, the last one partial) of a one-wave GEMM of a
# row-major a whose rows straddle L2 sectors and an N-major b that
# ``search_plan.tcgen05_transposes_misaligned_a_rows`` prices on its 128-row
# pairs in both orientations. Its measurements are at 16 (bf16 K = 1000,
# both orientations autotuned on GB300); it takes K loops up to twice that,
# and longer ones, which nothing measured, stay as written.
TCGEN05_N_MAJOR_B_ONE_WAVE_MAX_K_BLOCKS = 32
# The most 128-byte lines a one-tile CTA's A and B rows may hold for the L2
# prefetch ahead of its dependent-launch wait
# (``cute_mma._tcgen05_operand_l2_prefetch_lines``): 96 KB, what one SM pulls
# in the ~400 ns its CTA waits for the release (a CTA whose K-major rows other
# tiles share pulls only its turns of them: ``cute_mma._build_operand_l2_prefetch``).
TCGEN05_OPERAND_L2_PREFETCH_MAX_LINES = 768
# The batches of lines per operand loop of that prefetch where an epilogue
# warp issues it (``cute_mma``'s ``tcgen05_side_l2_prefetch_warp``): the warp
# tests the release barrier in front of each batch
# (``cute_mma._gate_l2_prefetch_batches``), and a test takes it about 57
# cycles on GB300 (six tests of bf16 8x256x256x512's footprint: 340 cycles).
TCGEN05_SIDE_L2_PREFETCH_BATCHES = 4
# The warps of a flat one-CTA kernel that prefetch its CTA's operand footprint
# ahead of the dependent-launch wait (``cute_mma._build_flat_operand_l2_prefetch``):
# the epilogue warps, idle until the accumulator is ready.
TCGEN05_FLAT_L2_PREFETCH_WARPS = 4
# The shortest K loop, in 64-wide k-blocks, over which a flat one-CTA kernel
# prefetches its footprint: shorter loops lose to the prefetch, longer ones
# gain. GB300, bf16, the same flat config without and with the prefetch, of
# cuBLAS: transposed 128x192xK with b stored [K, N] on 48 CTAs of [64, 8,
# 128]: K 512 (8 k-blocks) 0.934 -> 0.867, 1000 (16) 0.885 -> 0.943, 2048 (32)
# 1.081 -> 1.154, 4096 (64) 0.771 -> 0.797; 32x1280x1000 RR (16, 40 CTAs)
# 0.901 -> 1.020; 128x1000x768 RC (12, 64 CTAs) 0.882 -> 0.874. The persistent
# one-tile kernel's prefetch (the TMA-load role's) gains over short loops too
# (bf16 256x512x512 RR, 8 k-blocks: 0.989 -> 1.048) and takes no such floor;
# issuing the flat kernel's prefetch from its TMA warp or releasing its
# dependents ahead of the prefetch changes none of these.
TCGEN05_FLAT_L2_PREFETCH_MIN_K_BLOCKS = 16
# The lines a one-tile one-CTA CTA prefetches when most of its grid starts
# early (``tcgen05_one_cta_l2_prefetch_max_lines``).
TCGEN05_ONE_CTA_L2_PREFETCH_EARLY_GRID_MAX_LINES = 2048
# The widest CTA pair tile (``tcgen05_mma_bn``) whose CTAs L2-prefetch a
# mixed-major one-tile footprint past the pair window
# (``TCGEN05_OPERAND_L2_PREFETCH_MAX_LINES``), up to
# ``TCGEN05_ONE_CTA_L2_PREFETCH_EARLY_GRID_MAX_LINES``
# (``cute_mma._tcgen05_operand_l2_prefetch_lines``). The 64-wide pairs gain
# up to 1544 lines per CTA (there). A wider pair's CTA, more rows of B, keeps
# the window: the transposed bf16 512x1280x1000 (a's rows 2000 bytes apart)
# on 60 pairs of 128x96, each CTA 1000 lines of b.T and 48 rows of a.T of 17
# lines (1816), runs 0.904 of cuBLAS without the prefetch and 0.822 with it,
# and on 70 pairs of 128x80 (1680 lines) 0.910 and 0.809 (GB300, CUDA graphs
# over cold inputs, the same config back to back).
TCGEN05_MIXED_MAJOR_PAIR_L2_PREFETCH_MAX_BN = 64
# How deep into its first tile's K loop the bulk L2 prefetch of a CTA that
# cannot share its SM with another CTA of its grid reaches, in the CTA's A
# and B bytes (``tcgen05_tma_l2_prefetch_kblocks``): the tiles reading the
# same boxes take turns over those k-blocks, so a CTA itself prefetches a
# share of them.
TCGEN05_TMA_L2_PREFETCH_MAX_BYTES = 96 * 1024


def tcgen05_tma_l2_prefetch_kblocks(
    *,
    k_tiles: int,
    stage_bytes: int,
    ab_ring_bytes: int,
    smem_capacity: int,
    work_ctas: int,
    num_sm: int,
) -> int:
    """The leading k-blocks of its first tile a CTA TMA-prefetches into L2
    ahead of its dependent-launch wait (``cute_mma._build_tma_l2_prefetch``),
    0 for none: as many ``stage_bytes`` (the CTA's A and B bytes of one
    k-block) as ``TCGEN05_TMA_L2_PREFETCH_MAX_BYTES`` holds, at most half of
    the ``k_tiles`` and at least one, on a grid of at most two tiles per CTA
    (``work_ctas`` over ``num_sm`` SMs) whose CTAs each fill more than half
    an SM's shared memory (``ab_ring_bytes``, its A/B ring alone, over
    ``smem_capacity``), most of whose CTAs start late (``3 * work_ctas > 2 *
    num_sm``).

    Under a dependent launch, a CTA that cannot share its SM starts only once
    the previous call's CTA there has exited, a few hundred nanoseconds
    before the dependency releases, with that CTA's loads done: the lines it
    prefetches then arrive while little else reads, and its first stages
    after the release hit L2.  A CTA that fits twice on an SM starts ~1 us
    earlier, beside the previous call's CTA, and a prefetch issued there runs
    into that call's own tail instead (see
    ``cute_mma._build_operand_l2_prefetch``).  The depth is the head of the
    K loop, not the footprint: the prefetched stages hit L2 while the rest
    streams behind them, and a deeper burst competes with the very loads it
    precedes.  GB300, bf16, CUDA graphs over cold inputs, of the best
    library, 1024x256x1024 on 128 one-CTA [64, 32, 128] tiles with 8 stages
    (24 KB a k-block, 8 k-blocks), every CTA all of its boxes' first 0, 2,
    3, 4, 5, 6 and 8 k-blocks: 0.990, 1.023, 1.030, 1.026, 1.003, 0.992,
    0.953 (burst; sustained 0.986 -> 1.035 at 3); the tiles' turns over the
    first 3 and 4 (``cute_mma._build_tma_l2_prefetch``): 1.041 and 1.049
    (1.043 and 1.055).  256x512x512 on 128 one-CTA [64, 16, 128] tiles (4
    k-blocks of 20 KB), no prefetch 0.983, turns over 2 and 3 1.001 and
    0.995.  8192x512x512 on persistent [256, 128, 64] pairs (8 stages, one
    or two tiles per CTA), every CTA its first tile's 2 or 4 k-blocks in
    place of the PDL warm-up: 0.922 -> 0.949 / 0.952 (0.920 -> 0.949 /
    0.953); beside the warm-up it gains nothing (0.919)."""
    if (
        smem_capacity <= 0
        or 2 * ab_ring_bytes <= smem_capacity
        or work_ctas > 2 * num_sm
        # Most of an early grid starts on the SMs the previous call leaves
        # idle, a whole kernel ahead of the release, and prefetches its
        # footprint line by line (``tcgen05_one_cta_l2_prefetch_max_lines``).
        or 3 * work_ctas <= 2 * num_sm
        or stage_bytes <= 0
    ):
        return 0
    return max(1, min(k_tiles // 2, TCGEN05_TMA_L2_PREFETCH_MAX_BYTES // stage_bytes))


# Hardware per-CTA SMEM driver reservation and allocation granularity on sm_100+.
_TCGEN05_CTA_SMEM_DRIVER_RESERVE_BYTES = 1024
_TCGEN05_CTA_SMEM_ALLOC_GRANULARITY_BYTES = 128


def tcgen05_flat_pdl_wait_before_tmem_applies(
    *,
    work_ctas: int,
    num_sm: int,
    ab_ring_bytes: int,
    c_ring_bytes: int,
    ab_stages: int,
    acc_stages: int,
    smem_capacity: int,
) -> bool:
    """Whether a flat one-CTA tcgen05 PDL kernel should issue
    ``griddepcontrol_wait`` ahead of ``tcgen05_tmem_allocator.allocate``:
    when the CTA's full shared-memory footprint fits twice per SM and its
    grid runs a partial second CTA per SM (``num_sm < work_ctas < 2 * num_sm``).

    On a back-to-back call of this kernel, ``2 * num_sm - work_ctas`` SMs hold
    one active primary CTA and one free second-CTA slot.  Launching the
    dependent grid early onto those slots and running ``tcgen05.alloc`` ahead
    of ``griddepcontrol_wait`` stalls the primary's TMEM/retirement path
    (GB200 bf16, rotating 4-bank / single CUDA graphs: 8x4096x64x4096 bmm
    128x64x64 ab4 c2 43.82/45.85 -> 42.66/43.54 us; 2-bank 44.52 -> 42.79 us;
    40-bank 43.83 -> 42.57 us; 32768x64x4096 43.94/42.63 -> 42.47/41.87 us;
    64x28672x4096 39.73/39.24 -> 38.78/38.32 us).  Grids with ``<= num_sm``
    CTAs (empty SMs), ``>= 2 * num_sm`` CTAs (no free slots), or one CTA per
    SM (``2 * allocated > sm_smem``) keep the wait after ``allocate`` so TMEM
    allocation overlaps the tail.

    Note: ``passes.pdl.pdl_resident_capacity`` conservatively models tcgen05
    kernels as one CTA per SM, so ``cute_pdl_release="auto"`` still emits a
    ``last_wave`` guard right after this wait.
    """
    if not (num_sm > 1 and num_sm < work_ctas < 2 * num_sm and smem_capacity > 0):
        return False
    # Exact static overhead (AB/acc mbarriers + TMEM holding buffer) plus the
    # 1 KiB per-CTA driver reservation, rounded to the 128 B hardware
    # allocation unit, against the SM's total SMEM (``smem_capacity + 1024``,
    # e.g. 228 KiB on SM100/SM103).
    fixed_bytes = tcgen05_fixed_smem_overhead_bytes(
        ab_stages=ab_stages, acc_stages=acc_stages, cluster_m=1
    )
    per_cta = (
        ab_ring_bytes
        + c_ring_bytes
        + fixed_bytes
        + _TCGEN05_CTA_SMEM_DRIVER_RESERVE_BYTES
    )
    granularity = _TCGEN05_CTA_SMEM_ALLOC_GRANULARITY_BYTES
    allocated = -(-per_cta // granularity) * granularity
    sm_smem = smem_capacity + _TCGEN05_CTA_SMEM_DRIVER_RESERVE_BYTES
    return 2 * allocated <= sm_smem


def tcgen05_transposed_pair_prefetch_fits(
    m: int,
    n: int,
    k: int,
    *,
    itemsize: int,
    a_row_bytes: int,
    b_row_bytes: int,
    num_sms: int,
    a_offset_bytes: int = 0,
    b_offset_bytes: int = 0,
) -> bool:
    """Whether the transposed product (out.T = b.T @ a.T) of a skinny
    ``m x n x k`` product with an N-major b runs a one-wave grid of 128x64
    CTA pairs (``cdiv(n, 128)`` pair rows by ``cdiv(m, 64)`` columns) whose
    CTAs' operand footprint fits the 64-wide mixed-major pair's L2 prefetch
    (``cute_mma._tcgen05_operand_l2_prefetch_lines``: up to
    ``TCGEN05_ONE_CTA_L2_PREFETCH_EARLY_GRID_MAX_LINES``, within
    ``TCGEN05_MIXED_MAJOR_PAIR_L2_PREFETCH_MAX_BN``), counted as
    ``cute_mma._flat_operand_l2_prefetch_footprint`` counts it: the CTA's 64
    M-contiguous elements of b.T at every K index, one line where b's rows
    (``b_row_bytes`` apart, from ``b_offset_bytes``) start on line
    boundaries and two where they do not, and its 32 rows of a.T, one more
    line each where a's rows are not whole lines apart. bf16 128x3072x1024:
    48 pairs, 1024 + 32 x 16 = 1536 lines; with b sliced from [1024, 3080]
    (rows 6160 bytes apart), 2 x 1024 + 32 x 16 = 2560, past the cap."""
    pairs = -(-n // 128) * -(-m // 64)
    if num_sms <= 0 or 2 * pairs > num_sms:
        return False
    b_lines = 1 if b_row_bytes % 128 == 0 and b_offset_bytes % 128 == 0 else 2
    a_lines = -(-(k * itemsize) // 128) + (
        1 if a_row_bytes % 128 or a_offset_bytes % 128 else 0
    )
    lines = k * b_lines + 32 * a_lines
    return lines <= TCGEN05_ONE_CTA_L2_PREFETCH_EARLY_GRID_MAX_LINES


def tcgen05_one_cta_l2_prefetch_max_lines(*, work_ctas: int, num_sm: int) -> int:
    """The most 128-byte lines a one-tile one-CTA CTA L2-prefetches ahead of
    its dependent-launch wait (``cute_mma._tcgen05_operand_l2_prefetch_lines``,
    ``cute_mma._build_flat_operand_l2_prefetch``).

    Under a dependent launch the previous call of a ``work_ctas``-CTA grid
    holds ``work_ctas`` SMs; this call's CTAs start on the other ones as soon
    as the previous call releases its dependents, a whole kernel ahead of the
    dependency, and the rest only as SMs free up (~400 ns ahead, the window
    ``TCGEN05_OPERAND_L2_PREFETCH_MAX_LINES`` is sized for). Where at least
    half the grid starts early (``3 * work_ctas <= 2 * num_sm``), a CTA
    prefetches up to ``TCGEN05_ONE_CTA_L2_PREFETCH_EARLY_GRID_MAX_LINES``.
    GB300 (152 SMs), bf16, CUDA graphs over cold inputs, the same config
    without and with the prefetch, of cuBLAS: 128x768x768 RR (48 CTAs, 1152
    lines) 0.982 -> 1.129, 32x1280x960 RC (80, 1080) 0.924 -> 1.037,
    128x640x1000 RR (80, 1272) 0.934 -> 0.982, 128x768x1000 RR (96, 1272)
    0.942 -> 0.966, 128x768x768 RC (96, 960) 1.006 -> 1.077; with 128 CTAs
    (24 start early) 640 lines still gain (256x512x512 RR 0.989 -> 1.048)
    and 1280 lose (256x512x1024 RR 1.034 -> 1.004, RC 1.011 -> 1.001)."""
    if num_sm > 0 and 3 * work_ctas <= 2 * num_sm:
        return TCGEN05_ONE_CTA_L2_PREFETCH_EARLY_GRID_MAX_LINES
    return TCGEN05_OPERAND_L2_PREFETCH_MAX_LINES


# The dependent-launch L2 warm-up (``cute_mma._tcgen05_pdl_l2_warmup_kblocks``):
# the grid's first CTAs in launch order, which sit on the SMs the previous
# call (or its last wave) leaves idle, prefetch the grid's first k-blocks of
# every A and B row. Eight of them: from 24 the burst competes with the
# previous call's DRAM reads. At most 8192 lines each (~4 us of issue at one
# line per clock): the release test stops the warm-up when the dependency
# resolves, so the cap bounds the issue work rather than an overrun into
# the warming CTA's own epilogue (which cost -12..-15% before that test).
# At least four 128-byte lines per row (four 64-deep 16-bit k-blocks, two
# 128-deep ones): fewer keep little of the gain (six keep about half). The
# bytes warmed count, not the k-blocks they split into: bf16 1500x1536x384 on
# the 256x128x128 pair (three 2-line k-blocks), CUDA graphs over cold inputs,
# of cuBLAS: 1.00 -> 1.13 with the warm-up; 4096x512x384 on 128x256x128 1.02 ->
# 1.18.
TCGEN05_PDL_L2_WARMUP_CTAS = 8
TCGEN05_PDL_L2_WARMUP_MAX_LINES_PER_CTA = 8192
TCGEN05_PDL_L2_WARMUP_MIN_LINES = 4
# A 128-row CTA pair whose grid leaves this many SMs idle or more warms only
# rows of at most TCGEN05_PDL_L2_WARMUP_WIDE_MAX_LINES lines over all of K:
# with 24 idle SMs, K of 512-1280 gains 2-14%, while K of 2048-4096 loses
# 0.4-2.9% on 128x128 and 128x64 pairs (256-row pairs gain there: 2048x768x3072
# +2%, 1000x9216x2304 +2%).
TCGEN05_PDL_L2_WARMUP_WIDE_IDLE_SMS = 16
TCGEN05_PDL_L2_WARMUP_WIDE_MAX_LINES = 24


def tcgen05_last_wave_idle_sms(
    work_ctas: int, *, num_sm: int, even_rounds: bool = False
) -> int:
    """The SMs a persistent CTA-pair grid of ``work_ctas`` tile CTAs leaves
    idle in its last wave, where the next call's first CTAs start while it
    still runs: one wave leaves ``num_sm - work_ctas``; with more tiles than
    pairs (``num_sm // 2`` pairs, one tile each per wave) the pairs short of
    a tile in the last wave exit a tile early. bf16 1000x9216x2304 on the
    256x256 pair: 144 tiles over 76 pairs, 68 in the second wave, 16 idle
    SMs. Zero on a device without an SM pair. ``even_rounds``: the grid of
    ``tcgen05_persistent_grid_rounds="even"``, the fewest pairs that walk
    the tiles in as many waves (that GEMM: 72 pairs in both waves, 8 idle
    SMs)."""
    grid_ctas = min(work_ctas, num_sm // 2 * 2)
    if grid_ctas <= 0:
        # no SM pair to launch on (a device whose SM count could not be
        # read reports one): no wave, and no idle SM to count on
        return 0
    waves = -(-work_ctas // grid_ctas)
    if even_rounds:
        grid_ctas = 2 * -(-(work_ctas // 2) // waves)
    return num_sm - (work_ctas - grid_ctas * (waves - 1))


def tcgen05_pdl_l2_warmup_cta_rows(m: int, n: int) -> int:
    """The rows of A and B (counted together, A's first) each of the grid's
    first ``TCGEN05_PDL_L2_WARMUP_CTAS`` CTAs warms
    (``cute_mma._build_pdl_l2_warmup``): a contiguous block of
    ``ceil(rows / CTAS)``."""
    return -(-(m + n) // TCGEN05_PDL_L2_WARMUP_CTAS)


def tcgen05_operand_l2_prefetch_lines(
    *,
    k: int,
    itemsize: int,
    cta_rows: int,
    max_lines: int = TCGEN05_OPERAND_L2_PREFETCH_MAX_LINES,
) -> int:
    """The 128-byte lines per row of a one-tile CTA's ``cta_rows`` K-major A
    and B rows that are L2-prefetched ahead of its dependent-launch wait
    (``cute_mma._tcgen05_operand_l2_prefetch_lines``, which has the study),
    by the CTA and the other tiles sharing the rows in turn: every line of
    its K extent where its rows hold at most ``max_lines`` lines in all
    (``TCGEN05_OPERAND_L2_PREFETCH_MAX_LINES``, or a one-CTA tile's
    ``tcgen05_one_cta_l2_prefetch_max_lines``), else none."""
    lines = -(-k * itemsize // 128)
    return lines if cta_rows * lines <= max_lines else 0


def tcgen05_pdl_l2_warmup_kblocks(
    *,
    m: int,
    n: int,
    k: int,
    bk: int,
    block_m: int,
    block_n: int,
    itemsize: int,
    work_ctas: int,
    num_sm: int,
    one_tile_per_cta: bool,
    ab_stages: int | None = None,
    even_rounds: bool = False,
) -> int:
    """The k-blocks of every A and B row the first
    ``TCGEN05_PDL_L2_WARMUP_CTAS`` CTAs of a CTA pair's persistent grid of
    ``work_ctas`` tile CTAs warm into L2 for an ``m`` x ``n`` x ``k`` GEMM
    with K-major operands on ``block_m`` x ``block_n`` pairs, 0 for none:
    the shape's part of ``cute_mma._tcgen05_pdl_l2_warmup_kblocks``, which
    adds the operand majors and the plan's gates, and which the pair-tile
    orientation model asks too (``dense_aligned_n``). A ring of ``ab_stages``
    stages (``None``: one deeper than the warm-up needs). None for:

    - fewer than ``TCGEN05_PDL_L2_WARMUP_CTAS`` work CTAs (each warming CTA
      takes its own block of ``tcgen05_pdl_l2_warmup_cta_rows`` rows);
    - a one-tile CTA whose operand footprint the one-tile prefetch covers
      (``tcgen05_operand_l2_prefetch_lines``);
    - fewer idle SMs than warming CTAs in the previous call's last wave
      (``tcgen05_last_wave_idle_sms``, on the grid of ``even_rounds``:
      ``tcgen05_persistent_grid_rounds``), or a ``block_m`` under 256 (the
      128-row pair) with ``TCGEN05_PDL_L2_WARMUP_WIDE_IDLE_SMS`` idle SMs and
      rows of more than ``TCGEN05_PDL_L2_WARMUP_WIDE_MAX_LINES`` lines;
    - a depth under ``TCGEN05_PDL_L2_WARMUP_MIN_LINES`` lines (the bytes
      warmed per row, whatever ``bk`` splits them into).

    bf16 1000x2048x2304 on 256x112 pairs: as written 76 tiles (152 CTAs)
    leave none of GB300's 152 SMs idle (0); transposed, 72 leave 8, whose
    eight CTAs warm the first k-blocks of all 3048 rows, 381 each (9 with
    the 9-stage ring)."""
    if work_ctas < TCGEN05_PDL_L2_WARMUP_CTAS:
        return 0
    if one_tile_per_cta and tcgen05_operand_l2_prefetch_lines(
        k=k, itemsize=itemsize, cta_rows=block_m // 2 + block_n // 2
    ):
        return 0
    idle_sms = tcgen05_last_wave_idle_sms(
        work_ctas, num_sm=num_sm, even_rounds=even_rounds
    )
    if idle_sms < TCGEN05_PDL_L2_WARMUP_CTAS:
        return 0
    line_elems = 128 // itemsize
    if bk % line_elems or (
        idle_sms >= TCGEN05_PDL_L2_WARMUP_WIDE_IDLE_SMS
        and -(-k // line_elems) > TCGEN05_PDL_L2_WARMUP_WIDE_MAX_LINES
        and block_m < 256
    ):
        return 0
    kblocks = min(
        k // bk,
        TCGEN05_PDL_L2_WARMUP_MAX_LINES_PER_CTA
        // (tcgen05_pdl_l2_warmup_cta_rows(m, n) * (bk // line_elems)),
    )
    if ab_stages is not None:
        kblocks = min(kblocks, ab_stages)
    return (
        kblocks
        if kblocks * (bk // line_elems) >= TCGEN05_PDL_L2_WARMUP_MIN_LINES
        else 0
    )


# An N-major B half row of the aligned-N pair must hold whole swizzle atoms
# of at least this many bytes to be seeded.
TCGEN05_ALIGNED_N_MN_B_ROW_BYTES = 64
# The as-written 16-bit pair's K-block time over an N-major B whose half rows
# hold 64-byte but not 128-byte swizzle atoms (64 or 192 bf16 columns: 32 or
# 96 per CTA, 64- or 192-byte rows), relative to a K-major B, in the
# orientation model (``dense_aligned_n.transposed_pair_tile_gain``). GB300,
# bf16, the same as-written configs on B [K, N] row-major vs column-major,
# alternating on one GPU, Helion us (RR / RC): 192 columns 2048x3072x768
# 8.82 / 8.63, 4096x1536x1536 14.84 / 14.57, 8192x768x768 9.12 / 8.97
# (+1.7..2.2%); 256 and 128 columns (128-byte atoms) within 0.8% either way
# (64 columns, the same atom, was not measured).
TCGEN05_MN_B_64B_ATOM_STREAM_COST = 1.02
# Tall 16-bit aligned-N problems (at least this many 256-row pair rows) also
# seed the grouped persistent raster at these L2 groupings.
TCGEN05_ALIGNED_N_TALL_PAIR_ROWS = 64
TCGEN05_ALIGNED_N_TALL_L2_GROUPINGS = (8, 16)
assert (
    TCGEN05_TWO_CTA_EDGE_K_TAIL_AB_STAGES
    <= TCGEN05_TWO_CTA_EDGE_TMA_STORE_MAX_AB_STAGES
), "edge K-tail seed must fit the full-tile TMA-store AB-stage limit"
# fp8 small-grid CtaGroup.TWO family. The bm=256 full-tile cluster_m=2 row
# produces only ``(M/256)*(N/256)`` output clusters, which badly underfills the
# device on the small/wave-limited fp8 serving GEMMs this kernel targets (e.g.
# 512x2048x4096 -> 16 clusters on a 148-SM B200).
TCGEN05_TWO_CTA_FP8_SMALL_GRID_BLOCK_M = 128
TCGEN05_TWO_CTA_FP8_SMALL_GRID_BLOCK_N = 128
# Best measured seed L2 grouping for the full-tile CtaGroup.TWO row.
TCGEN05_TWO_CTA_SEED_L2_GROUPING = 4
# AB stages of the batched one-K-tile seed (``seeds._batched_one_k_tile_seed_configs``,
# a 128x64 one-CTA tile: one 24 KB stage per tile): the ring six tiles deep,
# not the seven that also fit. In CUDA graphs over cold inputs the two run alike
# (bf16 512 x 512x512x64 RC, GB300, of cuBLAS: six 0.988-0.991, seven
# 0.978-0.987), but the final selection's per-call timing reads the seven-deep
# ring 6% slower than the six-deep one (55.4 us against 50.9), so a seed of
# seven lost its finalist slot to a 256x256 pair over 16-deep k-blocks that
# reads 51.6 per call and runs 55.2 in a graph (0.947).
TCGEN05_BATCHED_ONE_K_TILE_SEED_AB_STAGES = 6
# AB stages of the batched one-row-tile seed
# (``seeds._batched_one_row_tile_seed_configs``, a 64x64 one-CTA tile over
# 64-deep k-blocks: one 16 KB stage per k-block), 192 KB of operands in flight
# a CTA beside the tile's four-deep C ring.
TCGEN05_BATCHED_ONE_ROW_TILE_SEED_AB_STAGES = 12
# AB stages of a batched single column's seed (``seeds.batched_unit_n_seed_configs``:
# a decode bmm computed transposed, out[i].T = b[i].T @ a[i].T over a one-row
# a[i], whose column is one zero-filled 128 x 32 flat tile over 64-deep
# k-blocks of 20 KB), at most the K loop: two CTAs share an SM at four, and
# more where the K loop is shorter. GB300, CUDA graphs over cold inputs, us
# burst / sustained: bf16 2048 x 1x128x4096 with an N-major b (QuACK 290.8 /
# 287.3) on four stages 290.9 / 289.3, five 290.9 / 289.3, six 296.3 / 294.6
# (one CTA an SM); 2048 x 1x4096x128 with a K-major b (cuBLASLt 298.8 /
# 296.4) on its K loop's two 298.4 / 296.0, on four 451.2 / 448.9.
TCGEN05_BATCHED_UNIT_N_SEED_AB_STAGES = 4
# The epilogue of the CTA-pair seed twins of a plain GEMM whose output rows
# straddle L2 lines (``seeds.straddled_row_store_seed_configs``): 64-column
# subtiles, two to a round.
TCGEN05_STRADDLED_ROW_SUBTILE_N = 64
TCGEN05_STRADDLED_ROW_ROUND_SUBTILES = 2
# Bytes per L2 line, the granule a row of whole lines fills: a row off it
# splits lines between the TMA store rows of neighbouring output rows
# (``tcgen05_rows_straddle_l2_lines``).
TCGEN05_L2_LINE_BYTES = 128
# The row alignment a TMA descriptor needs (global strides in 16-byte units).
TCGEN05_TMA_ROW_ALIGN_BYTES = 16


def tcgen05_tma_store_extent(extent: int, itemsize: int) -> int:
    """Elements in whole packets along the contiguous mode of a TMA store."""
    return extent - extent % (TCGEN05_TMA_ROW_ALIGN_BYTES // itemsize)


def tcgen05_tma_store_run(tensor: torch.Tensor) -> int | None:
    """The dim along which a stored matrix is contiguous.

    A dim of one element can have stride 1 as well. A contiguous [M, N, 1]
    output runs along N and an [M, 1] output along M.
    """
    return next(
        (
            dim
            for dim in reversed(range(tensor.ndim))
            if tensor.stride(dim) == 1
            and not (isinstance(size := tensor.shape[dim], int) and size == 1)
        ),
        None,
    )


def tcgen05_rows_straddle_l2_lines(row_bytes: int) -> bool:
    """Whether output rows of ``row_bytes`` bytes are rows the TMA store
    addresses (a ``TCGEN05_TMA_ROW_ALIGN_BYTES`` multiple) that are not a
    whole number of L2 lines, so most rows start inside a line (bf16 N =
    50264: 100528-byte rows, 48 bytes past a line)."""
    return (
        row_bytes % TCGEN05_TMA_ROW_ALIGN_BYTES == 0
        and row_bytes % TCGEN05_L2_LINE_BYTES != 0
    )


# N tile ceiling of a batched 16-bit GEMM one 64-row tile tall over a short K
# loop (``search_plan.tcgen05_one_row_tile_batched_narrow_n``).
TCGEN05_ONE_ROW_TILE_BATCHED_BLOCK_N = 64
# The waves of pair tiles from which a persistent grid runs in the steady
# state, each tile's epilogue beside the next tile's loads: measured from 6.8
# waves of 256x256 tiles (``search_plan.tcgen05_transposes_epilogue_bound_product``);
# each rule that asks it counts the waves of its own pair tiles (a K-major copy
# of b repays itself there, 1.7 waves do not).
TCGEN05_EPILOGUE_BOUND_MIN_WAVES = 6
# Waves of the transposed product's 128-row tiles (one a matrix: a CTA pair or
# one CTA) a batch holds at least before
# ``search_plan.tcgen05_transposes_skinny_batched_product`` transposes it
# (384 x 64x128x128, 5.1 waves of pairs, ran the as-written tiles faster
# before the transposed search ran only the pairs).
TCGEN05_TRANSPOSED_BATCH_MIN_WAVES = 6
# Waves of one-CTA tiles (one a matrix) under which a batch of matrices each
# one 128-row CTA pair tile over a K loop of two or more 64-deep k-blocks runs
# only the pairs in the search (``repair.batched_pair128_one_tile_matrices``):
# the stored picks of that family at up to 512 matrices are all pairs, at
# 1024-3072 matrices one-CTA and flat tiles win too.
TCGEN05_BATCHED_ONE_TILE_PAIR_MAX_WAVES = 6
# The C stages of the 128-row CTA pair over a batch of matrices each one pair
# tile whose N it covers, over K <= 128 (``repair.batched_pair128_c_stages``),
# whatever the search samples. Its tile's K loop of a k-block or two cannot
# hide the epilogue, and a 128-wide tile's CTA stores its 64 x 128 output in
# four (64, 32) subtiles:
#     tcgen05_c_buffer = (tcgen05_tma_store_role_tile * cutlass.Int32(tcgen05_subtile_count) + cutlass.Int32(_tcgen05_subtile)) % cutlass.Int32(4)
# where with two C stages (``% cutlass.Int32(2)``) the third subtile waits
# until the first subtile's TMA store has left shared memory. GB300, CUDA
# graphs over cold inputs, of cuBLAS, at the same AB ring, two / four C
# stages: bf16 512 x [128, 128] @ [128, 128] 0.986-0.992 / 0.999-1.002 (b
# column-major 0.986-0.988 / 0.999-1.000), 512 x [128, 128] @ [128, 80]
# 1.034 / 1.048, 512 x [128, 80] @ [80, 128] 1.010-1.015 / 1.028-1.034,
# 1024 x [128, 128] @ [128, 64] 1.086-1.094 / 1.102-1.108, 192 x [128, 128]
# @ [128, 64] 1.054 / 1.063, 3072 x [128, 128] @ [128, 64] 0.982-0.991 /
# 0.984-0.987; a 64-wide tile (two subtiles) 0 to +1%. The final selection's
# per-call timing (an L2 flush before each launch) reads them alike (512 x
# 128^3: 14.98-15.01 us either way), so a seed alone would not keep the four.
# A taller matrix or a longer K loop, unmeasured, keeps the sampled C ring.
TCGEN05_BATCHED_PAIR128_C_STAGES = 4
# The M-tile grouping of a long N sweep (at least this many N tiles): a walk
# that groups fewer M tiles re-reads B once per group (bf16 8192x32000x1024 +
# bias, 125 N tiles, of the ATen GEMM: 0.84 grouped by 2, 0.94 by 8, 0.99 by
# 32; the Inductor corpus' vocabulary projections likewise).
TCGEN05_LONG_N_SWEEP_MIN_TILES = 32
TCGEN05_LONG_N_SWEEP_L2_GROUPING = 32
# Grouped raster for the resident-cluster 2x2 twin seeds: the co-resident
# wave walks this many pair rows per group across the cluster-N columns.
TCGEN05_CLUSTER_N2_SEED_L2_GROUPING = 8
# This pid order stays slightly ahead of persistent_blocked in the validated
# CtaGroup.TWO envelope.
TCGEN05_TWO_CTA_SEED_PID_TYPE = "persistent_interleaved"

# SMEM budget reserved for non-AB allocations on B200 when sampling the
# ``tcgen05_ab_stages=3`` search arm. The role-local persistent kernel also
# allocates space for the C accumulator stages, pipeline mailboxes, and TMEM
# bookkeeping; the canonical 256x256x128 cluster_m=2 ab=3 path measured
# 196 608 bytes (192 KiB) AB + ~24 KiB other under the 227 KiB optin cap.
# Hold 28 KiB back from the per-CTA budget so candidates we admit keep a
# comfortable margin against ptxas's hard limit. This is intentionally
# conservative because the search space cannot enumerate every C-stage /
# acc-stage variant cheaply and ``ptxas: shared > 232KB`` is bad UX during
# tuning.
TCGEN05_AB_STAGES_THREE_RESERVED_SMEM_BYTES = 28 * 1024
# The sm_100 opt-in shared memory per block (B200: 233472 B per SM, 232448 per
# CTA) the static profiles are bounded against.
SM100_SMEM_PER_BLOCK_OPTIN_BYTES = 232448
# Static SMEM model of the DEFAULT-layout role-local GEMM
# (``tcgen05_config.smem.default_layout_smem_bytes``), measured on B200 from the
# compiled cubins and the kept PTX. Every ``cute.arch.alloc_smem`` becomes one
# PTX ``.shared`` variable; ptxas places them in reverse allocation order,
# each at the next offset rounded up to its alignment, and the arena may fill
# the opt-in capacity exactly (a probe allocating the 232 448 B opt-in
# compiles and launches; 8 B more fails in NVVM). ``cuobjdump`` reports the
# arena plus the 1 KiB the system reserves per CTA. The kernel allocates, in
# order: the TMEM holding buffer (4 B), the two-CTA dealloc mbarrier (8 B,
# dropped from one-CTA kernels), the accumulator barriers (16 B per acc
# stage), the A and B rings (128 B aligned), the AB mbarriers (16 B per
# stage), the C ring (1 KiB aligned) and the ``pre_acc_wait`` row stages
# (128 B aligned). Laid out in reverse, the row stages are padded to the C
# ring's alignment and the AB mbarriers to the B ring's, so the arena is
#   round_up(row stages, 1 KiB) + C ring + round_up(16 B * ab_stages, 128 B)
#   + AB ring + 16 B * acc_stages + 4 B (+ 8 B on a CTA pair),
# which matches every calibrated kernel to the byte: 215 204 B for the
# one-CTA 128x128x64 ab=6 fp16 GEMM with a 2 KiB fp32 row stage
# (2 048 + 16 384 + 128 + 196 608 + 36), 231 596 B for the 2x1 256x128x64
# ab=8 c=4 twin (2 048 + 32 768 + 128 + 196 608 + 44), 214 180 B with a
# promoted bn=128 row (512 B staged, 1 KiB occupied), 231 716 B at ab=12
# (256 B of mbarriers).
TCGEN05_SMEM_MBARRIER_BYTES = 8
# The B ring's 128 B alignment follows the AB mbarriers in the arena.
TCGEN05_SMEM_AB_MBARRIER_CHUNK_BYTES = 128
# The C ring's 1 KiB alignment follows the row stages in the arena.
TCGEN05_SMEM_ROW_STAGE_CHUNK_BYTES = 1024
# SMEM slots of a row stage the epilogue loads one tile ahead (``cute_mma``'s
# ``tcgen05_partial_output_row_lookahead``): the current tile reads one while
# the next tile's copy fills the other. Each tile waits for all but the
# newest ``cp.async`` group (``wait_group 1``): the lookahead runs one tile
# ahead, so more slots would add room, not distance.
TCGEN05_ROW_LOOKAHEAD_SLOTS = 2
TCGEN05_SMEM_TMEM_HOLDING_BUFFER_BYTES = 4
TCGEN05_SMEM_TWO_CTA_TMEM_DEALLOC_MBARRIER_BYTES = 8
# Small allocations the model does not enumerate, all 8/16 B aligned and
# placed before or after the A ring: on the scheduler-warp mailbox path, the
# work-tile mailbox (``TCGEN05_SMEM_SCHED_MAILBOX_STAGE_BYTES`` per stage)
# plus the CLC response buffer and query mbarrier (24 B at 16 B alignment);
# on the direct-multicast CLC path (``PipelineClcFetchAsync``), two 16 B
# response slots and four 8 B mbarriers (64 B total, fitting inside the
# 128 B alignment pad ahead of ``smem_a`` at 0 B extra SMEM). Measured at
# +40 B on a scheduler-warp kernel and +68 B on a one-stage mailbox CLC
# kernel. One 128 B chunk covers them with up to
# ``TCGEN05_SMEM_ALLOWANCE_SCHED_STAGES`` stages; the model charges stages
# past those (``smem.default_layout_smem_bytes``).
TCGEN05_SMEM_SMALL_ALLOCATION_ALLOWANCE_BYTES = 128
# One stage of the scheduler warp's work-tile mailbox: its full and empty
# mbarriers and its four-field record,
#
#     tcgen05_sched_pipeline_mbars = cute.arch.alloc_smem(
#         cutlass.Int64, cutlass.Int32(2 * S))
#     tcgen05_work_tile_smem_ptr = cute.arch.alloc_smem(
#         cutlass.Int32, cutlass.Int32(4 * S), alignment=16)
TCGEN05_SMEM_SCHED_MAILBOX_STAGE_BYTES = 2 * 8 + 4 * 4
TCGEN05_SMEM_ALLOWANCE_SCHED_STAGES = 2
# Hard floor on the per-CTA SMEM optin cap required to admit
# ``tcgen05_ab_stages=3`` into autotune search. B200's optin reports
# 232 448 bytes (= 227 * 1024). Devices below this threshold sit
# outside the warp-specialized tcgen05 envelope this gate is designed
# for, so admission stays off — explicit user configs still go through
# the validation surface and get the loud cute_dsl ptxas error.
TCGEN05_AB_STAGES_THREE_MIN_DEVICE_SMEM_OPTIN = 227 * 1024


def tcgen05_ab_smem_bytes_per_cta(
    *,
    bm: int,
    bn: int,
    bk: int,
    dtype_bytes: int,
    ab_stages: int,
    cluster_m: int,
) -> int:
    """Return per-CTA AB-SMEM bytes for a tcgen05 matmul tile / staging.

    The role-local lowering allocates the tcgen05 A/B SMEM staging via
    ``cutlass.utils.blackwell_helpers.make_smem_layout_a/b`` whose per-CTA
    ``cosize`` is the partitioned tile-shape times ``num_stages``. For
    ``cluster_m=2`` (CtaGroup.TWO) the tiled MMA partitions A and B across
    the two cluster CTAs so each CTA holds half of each operand. For
    ``cluster_m=1`` (CtaGroup.ONE) each CTA holds the full A/B operand.

    The autotune search-space gate uses this helper to admit
    ``tcgen05_ab_stages=3`` candidates only when the per-CTA cost fits
    the B200 SMEM optin budget after the non-AB reservation in
    ``TCGEN05_AB_STAGES_THREE_RESERVED_SMEM_BYTES``. The numbers were
    cross-checked against ``cute.cosize`` for the canonical tile shapes
    (256x256x128 CtaGroup.TWO ab=3 = 196 608 bytes; 128x256x128
    CtaGroup.ONE ab=3 = 294 912 bytes / overflows the 232 KB optin cap).
    """
    assert ab_stages >= 1
    assert cluster_m in (1, 2, 4)
    a_per_stage = bm * bk * dtype_bytes
    b_per_stage = bn * bk * dtype_bytes
    if cluster_m in (2, 4):
        # CtaGroup.TWO: tiled MMA partitions both operands across the two
        # pair CTAs (at cluster_m=4 two pairs share B by TMA multicast, keeping
        # each CTA's per-stage A/B SMEM unchanged).
        a_per_stage //= 2
        b_per_stage //= 2
    return ab_stages * (a_per_stage + b_per_stage)


def tcgen05_round_up_smem_bytes(value: int, alignment: int) -> int:
    """Round ``value`` up to a multiple of ``alignment`` (both positive)."""
    assert alignment > 0
    return -(-value // alignment) * alignment


def tcgen05_fixed_smem_overhead_bytes(
    *,
    ab_stages: int,
    acc_stages: int,
    cluster_m: int,
    aux_ring_offset_bytes: int = 0,
) -> int:
    """Static SMEM the role-local GEMM allocates besides its rings and stages.

    The AB mbarriers as the arena lays them out (padded to the B ring's
    128 B alignment: 128 B up to eight stages, 256 B up to sixteen), the
    accumulator barriers, the TMEM holding buffer and, on a CTA pair, the
    dealloc mbarrier. With a staged auxiliary ring, count the alignment
    gap after its barriers too. Without it the measured kernels use 164 B
    one-CTA / 172 B two-CTA up to eight AB stages, 292 B / 300 B at nine
    to sixteen. This leaves out the 8 B dependent-launch L2 warm-up barrier
    (``cute_mma._build_pdl_l2_warmup``). After the last aligned ring the
    remaining barriers, TMEM pointer and warm-up barrier with its padding
    fit within one KiB. The opt-in capacity is a whole number of KiB.
    """
    assert ab_stages > 0 and acc_stages > 0
    assert cluster_m in (1, 2, 4)
    ab_mbarriers = tcgen05_round_up_smem_bytes(
        2 * ab_stages * TCGEN05_SMEM_MBARRIER_BYTES,
        TCGEN05_SMEM_AB_MBARRIER_CHUNK_BYTES,
    )
    aux_padding = 0
    if aux_ring_offset_bytes:
        # In reverse allocation order ptxas lays out AB barriers, A/B,
        # auxiliary barriers, then 1 KiB aligned auxiliary rings. The
        # caller includes the whole-KiB ring payload in the offset, which
        # preserves the gap. At five AB stages 128 + 32 B become 1 KiB.
        offset = ab_mbarriers + aux_ring_offset_bytes
        aux_padding = (
            tcgen05_round_up_smem_bytes(offset, TCGEN05_SMEM_ROW_STAGE_CHUNK_BYTES)
            - offset
        )
    acc_mbarriers = 2 * acc_stages * TCGEN05_SMEM_MBARRIER_BYTES
    dealloc = (
        TCGEN05_SMEM_TWO_CTA_TMEM_DEALLOC_MBARRIER_BYTES if cluster_m in (2, 4) else 0
    )
    return (
        ab_mbarriers
        + aux_padding
        + acc_mbarriers
        + TCGEN05_SMEM_TMEM_HOLDING_BUFFER_BYTES
        + dealloc
    )


# The staged SIMT store's SMEM tile at most (a 128x128 bf16 tile with its
# padding is 34 KiB; an fp32 padded tile exceeds 64 KiB and does not stage).
TCGEN05_STAGED_STORE_MAX_BYTES = 64 * 1024
# Power-of-two one-CTA N tiles that satisfy ``store_epilogue``'s ``bn % 32 == 0``
# staged-store precondition for rows no TMA store addresses.
TCGEN05_ONE_CTA_ODD_ROW_BULK_BLOCK_NS: tuple[int, ...] = (32, 64, 128)
# Slack for the staged store's SMEM tile's alignment padding
# (``store_epilogue._staged_simt_store_lines``).
TCGEN05_STAGED_STORE_ALIGN_SLACK_BYTES = 1024


def tcgen05_staged_store_fits(
    *,
    bm: int,
    bn: int,
    bk: int,
    dtype_bytes: int,
    ab_stages: int,
    acc_stages: int,
    cluster_m: int,
    staged_bytes: int,
) -> bool:
    """Whether the staged store's SMEM tile of ``staged_bytes`` is within
    the staged-tile cap (``TCGEN05_STAGED_STORE_MAX_BYTES``) and fits beside
    the AB ring and the fixed reservations (the SIMT store allocates no C
    ring) in one CTA's opt-in shared memory."""
    if staged_bytes > TCGEN05_STAGED_STORE_MAX_BYTES:
        return False
    used = (
        tcgen05_ab_smem_bytes_per_cta(
            bm=bm,
            bn=bn,
            bk=bk,
            dtype_bytes=dtype_bytes,
            ab_stages=ab_stages,
            cluster_m=cluster_m,
        )
        + tcgen05_fixed_smem_overhead_bytes(
            ab_stages=ab_stages, acc_stages=acc_stages, cluster_m=cluster_m
        )
        + staged_bytes
        + TCGEN05_STAGED_STORE_ALIGN_SLACK_BYTES
    )
    return used <= SM100_SMEM_PER_BLOCK_OPTIN_BYTES


# Workstream A Stage 2 (cycle 90): the residual full-tile family gets a deeper
# C-store ring (foundation for the Stage-4 store-warp split, which drains tile N
# while the epi warps run tile N+1). The validated deeper depth is 4 — the only
# other ``EnumFragment((2, 4))`` choice — and it fits at ab=2 under the 232 KB
# B200 SMEM cap (256x256x128 CtaGroup.TWO bf16: 128 KB AB + 64 KB C = 192 KB).
# ab=3 + c=4 overflows (192 KB AB + 64 KB C = 256 KB → raw ``ptxas: too much
# shared``), so the deeper ring is admitted only behind the c-stages SMEM budget
# gate in ``CuteTcgen05Config``.
TCGEN05_RESIDUAL_FULL_TILE_DEEP_C_STAGES = 4
# The AB depth an aux producer warp keeps where the arena model cannot price
# its rings (no store facts): the regime the cycle-86/88 producer
# measurements ran.
TCGEN05_AUX_PRODUCER_UNMODELED_AB_STAGES = 2


def tcgen05_default_epilogue_tile_size(
    bm: int,
    bn: int,
    *,
    elem_width_d: int,
    elem_width_c: int | None,
    is_two_cta: bool = False,
) -> tuple[int, int]:
    """Return the DEFAULT (auto) epilogue subtile ``(tile_m, tile_n)`` in elems.

    Pass the per-CTA shape for a paired 64-row CTA.

    The role-local ``Tcgen05LayoutStrategy.DEFAULT`` path sizes its epilogue
    subtile via ``cutlass.utils.blackwell_helpers.compute_epilogue_tile_shape``
    (``tcgen05_default_epilogue_tile_expr``), whose tile choice is the pure
    Python ``compute_epilogue_tile_size``. The tile depends on whether the
    epilogue reads a source-C tensor: ``compute_epilogue_tile_size`` shrinks N
    when a C tile competes for SMEM. For a 256x256 CTA tile with 16-bit elements
    it is ``(128, 64)`` WITH a source C (residual family, ``elem_width_c`` set)
    but ``(128, 32)`` WITHOUT one (plain matmul, ``elem_width_c=None``) — and in
    both cases NOT the ``(128, 32)`` EXPLICIT_EPI_TILE direct-entry (TVM-FFI)
    tile, which is a separate codepath. Pass ``elem_width_c`` matching the
    config's real source-C presence so the SMEM budget gate matches codegen (and
    tracks any future CuTe tile-rule change rather than a hard-coded guess).
    """
    # Lazy import: ``cutlass`` is only loaded on the cute backend, while this
    # module is imported on the general autotuner path too.
    from cutlass.utils.blackwell_helpers import compute_epilogue_tile_size

    # The role-local epilogue D/C tensors are row-major (LayoutEnum.ROW_MAJOR,
    # see ``cute_mma.py`` ``tcgen05_c_layout``), i.e. NOT M-major.
    tile_m, tile_n = compute_epilogue_tile_size(
        bm,
        bn,
        is_two_cta,
        elem_width_d,
        elem_width_c,
        d_is_m_major=False,
        c_is_m_major=False,
    )
    return tile_m, tile_n


def tcgen05_c_smem_bytes_per_cta(
    *,
    epi_tile_m: int,
    epi_tile_n: int,
    dtype_bytes: int,
    c_stages: int,
) -> int:
    """Return per-CTA C-store-ring SMEM bytes for a tcgen05 epilogue.

    The role-local TMA-store epilogue allocates a multistage SMEM ring whose
    per-stage cosize is ``epi_tile_m * epi_tile_n * dtype_bytes``. The autotune
    search-space gate sums this against the AB pipeline cost to admit a deeper
    C ring (``tcgen05_c_stages=4``) only when the combined AB+C SMEM fits the
    B200 optin budget after the same non-AB reservation the
    ``tcgen05_ab_stages=3`` gate uses. For the residual full-tile family
    (256x256 CTA tile, 16-bit, DEFAULT epi tile ``(128, 64)``): each C stage is
    128*64*2 = 16 KB, so ab=2 + c=4 = 128 KB AB + 64 KB C = 192 KB (fits the
    232 KB cap), while ab=3 + c=4 = 192 KB AB + 64 KB C = 256 KB (overflows).
    """
    assert c_stages >= 1
    assert epi_tile_m > 0 and epi_tile_n > 0 and dtype_bytes > 0
    return c_stages * epi_tile_m * epi_tile_n * dtype_bytes


def tcgen05_aux_ring_smem_bytes_per_cta(
    *,
    epi_tile_m: int,
    epi_tile_n: int,
    aux_stages: int,
    ring_itemsizes: tuple[int, ...],
) -> int:
    """Per-CTA SMEM of the staged exact-shape auxiliary rings plus barriers.

    The staged aux load modes (``tcgen05_aux_load_mode`` in
    ``TCGEN05_AUX_LOAD_MODES_STAGED``) allocate one ``make_smem_layout_epi``
    ring of ``aux_stages`` epilogue subtiles per exact-shape operand, in the
    operand's dtype (``ring_itemsizes``, one element size per operand;
    ``cute_mma._emit_tcgen05_aux_pipeline_setup``), each 1 KiB aligned, and
    one full/empty mbarrier pair per stage. Zero without staged operands.
    """
    assert aux_stages >= 1
    if not ring_itemsizes:
        return 0
    return (
        sum(
            aux_stages
            * tcgen05_round_up_smem_bytes(
                epi_tile_m * epi_tile_n * itemsize, TCGEN05_SMEM_ROW_STAGE_CHUNK_BYTES
            )
            for itemsize in ring_itemsizes
        )
        + 2 * aux_stages * TCGEN05_SMEM_MBARRIER_BYTES
    )


# C-store epilogue placement knobs. Keeping these in Config makes generated-code
# changes visible to BoundKernel's Config-keyed compile cache; most values are
# used for diagnostics, while the output-edge + K-tail seed uses the measured
# faster first-in-loop / before-subtile-loop pair.
TCGEN05_C_ACQUIRE_PLACEMENT_CONFIG_KEY = "tcgen05_c_acquire_placement"
TCGEN05_C_ACQUIRE_PLACEMENT_PRE_LOOP = "pre_loop"
TCGEN05_C_ACQUIRE_PLACEMENT_BEFORE_STORE = "before_store"
TCGEN05_C_ACQUIRE_PLACEMENT_FIRST_IN_LOOP = "first_in_loop"
TCGEN05_C_ACQUIRE_PLACEMENT_LATER_BEFORE_BARRIER = "later_before_barrier"
TCGEN05_C_ACQUIRE_PLACEMENTS = (
    TCGEN05_C_ACQUIRE_PLACEMENT_PRE_LOOP,
    TCGEN05_C_ACQUIRE_PLACEMENT_FIRST_IN_LOOP,
    TCGEN05_C_ACQUIRE_PLACEMENT_LATER_BEFORE_BARRIER,
    TCGEN05_C_ACQUIRE_PLACEMENT_BEFORE_STORE,
)
TCGEN05_ACC_WAIT_PLACEMENT_CONFIG_KEY = "tcgen05_acc_wait_placement"
TCGEN05_ACC_WAIT_PLACEMENT_SUBTILE_LOOP = "subtile_loop"
TCGEN05_ACC_WAIT_PLACEMENT_BEFORE_SUBTILE_LOOP = "before_subtile_loop"
TCGEN05_ACC_WAIT_PLACEMENTS = (
    TCGEN05_ACC_WAIT_PLACEMENT_SUBTILE_LOOP,
    TCGEN05_ACC_WAIT_PLACEMENT_BEFORE_SUBTILE_LOOP,
)
# Placement of independent per-subtile auxiliary-tensor loads (for example,
# scales, bias, or residuals) relative to the accumulator pipeline's consumer
# wait. Both TMA-store and full-tile SIMT epilogues honor this setting. The
# pre-wait form issues the auxiliary loads while tcgen05 MMA may still be
# producing the accumulator, hiding their latency; the TMEM-to-register copy
# and all accumulator-dependent epilogue arithmetic remain after the wait.
# Keeping auxiliary fragments live across the wait can increase register
# pressure, so post-wait is the conservative default in most cases.
# SIMT edge-only fallback loads are scheduled early
# independently of this setting because that path has been validated as a
# family. So are the loads of a flat kernel that fit a thread's registers
# (``TCGEN05_AUX_FRAGMENT_HOIST_MAX_BYTES_PER_THREAD``): its epilogue warps are
# idle until the accumulator is ready.
TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY = "tcgen05_aux_load_placement"
TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT = "pre_acc_wait"
TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT = "post_acc_wait"
TCGEN05_AUX_LOAD_PLACEMENTS = (
    TCGEN05_AUX_LOAD_PLACEMENT_POST_ACC_WAIT,
    TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT,
)
# The pid type of each GEMM launch of an ordered ``hl.barrier()`` chain (one
# entry per ``materialized_matmul_block_ids`` triple, like
# ``tcgen05_region_ab_stages``).  The chain's own ``pid_type`` is ``flat``
# (one ordered launch per phase, the SIMT phases flat); ``inherit`` keeps a
# GEMM launch flat, while a persistent value runs it as a static persistent
# pipeline of the standalone single-GEMM surface: the two-CTA pipeline
# (``tcgen05_cta_group="two"``, ``tcgen05_cluster_m=2``) or, on the narrow
# tiles no CTA pair runs, the one-CTA pipeline (``tcgen05_cta_group`` left
# ``auto``, no cluster), its ring depths per region
# (``tcgen05_region_ab_stages`` / ``tcgen05_region_c_stages``);
# ``persistent_clc`` deals a plain two-CTA launch's tiles through the hardware
# tile scheduler instead.  Pure scheduling: the same tiles, operands and
# epilogue arithmetic, each tile computed by one CTA pair.
TCGEN05_REGION_PID_TYPES_CONFIG_KEY = "tcgen05_region_pid_types"
TCGEN05_REGION_PID_TYPE_INHERIT = "inherit"
# The GEMM launch's tiles dealt by the hardware tile scheduler (cluster launch
# control): a scheduler warp hands each CTA pair the next tile in launch order
# as it frees up, instead of the static sweep's fixed stride
# (``TCGEN05_REGION_CLC_LAUNCH_PROJECTION``).
TCGEN05_REGION_PID_TYPE_CLC = "persistent_clc"
TCGEN05_REGION_PID_TYPE_PERSISTENT_BLOCKED = "persistent_blocked"
TCGEN05_REGION_PID_TYPE_CHOICES: tuple[str, ...] = (
    TCGEN05_REGION_PID_TYPE_INHERIT,
    TCGEN05_REGION_PID_TYPE_PERSISTENT_BLOCKED,
    "persistent_interleaved",
    TCGEN05_REGION_PID_TYPE_CLC,
)
# The GEMM launches of independent roots (several top-level ``hl.tile`` loops
# with no dependency between them) as ONE persistent launch over their
# concatenated tile list instead of one launch per root
# (``merged_roots.merge_stage_launches``).  Every launch then runs the same
# region pipeline, two-CTA or one-CTA: the first root's tile sizes, ring
# depths and pid type (``repair._normalize_region_merge``).
TCGEN05_MERGE_ROOTS_CONFIG_KEY = "tcgen05_merge_roots"
# The merged seed's CLC twin (``persistent_clc``) is seeded where the
# tile-cost model (``seeds._merged_dealing_stats``) finishes the greedy
# dealing this much sooner than the static round-robin sweep; a tile costs
# its K blocks plus ``TCGEN05_MERGED_TILE_FIXED_BLOCKS``.  The model
# overstates the gain: on GB300 a modelled 1.39-1.44 measured 1.05-1.07
# (on imbalanced multi-root GEMMs) and a modelled 1.0 lost 5-10% to
# the CLC queries and the one-cluster-per-tile launch (on balanced roots),
# so on short launches the twin pays from about 1.25.
TCGEN05_MERGED_CLC_MIN_GAIN = 1.3
# On long multi-wave merged independent-root launches, CLC's fixed launch and
# query overhead is negligible compared to the K-elements saved per CTA pair,
# so a ~5% makespan reduction pays off once greedy dealing saves at least
# ``TCGEN05_MERGED_CLC_LONG_MIN_SAVED_K`` K-elements per pair (e.g.
# dual_glu_bwd 8192x2048x8192: 710 -> 685 us; 4096x4096x14336: 1234 -> 1183 us).
TCGEN05_MERGED_CLC_LONG_MIN_GAIN = 1.05
TCGEN05_MERGED_CLC_LONG_MIN_SAVED_K = 4096
TCGEN05_MERGED_TILE_FIXED_BLOCKS = 3
# The tile-cost model's price of a split unit's partial exchange
# (``seeds._merged_makespans``), in K blocks of a 128x256x64 pair (~0.15 us
# on GB200): 8192x1024x1024 dX beside 1024x1024x8192 dW split in two ran 24.7 us merged against
# 23.4 for the same units without the exchange, about 1.3 us.
TCGEN05_MERGED_SPLIT_EXCHANGE_BLOCKS = 6
# How much sooner the model must finish a merged launch with its long-K
# root split (``seeds._merged_split``) for the split twin to join its seed.
TCGEN05_MERGED_SPLIT_MIN_GAIN = 1.1
# The merged seed's tile score (``seeds.region_merge_seed_configs``) credits
# tiles whose useful share sits within this tolerance of the cleanest
# admitted tile alike: within it the extra padding costs
# less than a wider tile gains.  a ViT qkv projection (12608 x 768 into 3 x 768 +
# bias): the 256-row pair pads 1.5% (its last M tile holds 64 of 256 rows),
# the 128-row pair 0.5%, and the exact score (0.739 vs 0.746) seeded the
# 128 x 256 pair, though the GB300 search measured 256 x 256 x 64 at
# 28.4 us against 32.0 for the best 128 x 256 x 128.
TCGEN05_MERGED_SEED_PADDING_TOLERANCE = 0.03
# A CLC launch starts one cluster per tile on grid z, which CUDA caps at
# 65535; launches above that grid limit keep static persistence.
TCGEN05_CLC_MAX_GRID_CLUSTERS = 65535
# The CLC pipeline's own SMEM beside the rings: on the mailbox path, the 16 B
# mailbox, 16 B query response, 8 B query mbarrier, and two 8 B scheduler
# mbarriers; on direct-multicast (``PipelineClcFetchAsync``), two 16 B
# ``Uint128`` response slots and four 8 B mbarriers (64 B total), bounded
# above by this 128 B allowance.
TCGEN05_CLC_SCHEDULER_SMEM_BYTES = 128
# The monolithic role-local schedule the proved tcgen05 families start from:
# one AB-load (TMA) warp, one MMA warp, four epilogue warps and no scheduler,
# C-input, epilogue-load or store warps, static persistent, the default
# layout.  Each family's surface -- ``one_cta_pipeline_defaults``,
# ``n_edge_cluster_schedule_defaults``, the two-CTA region projection below,
# the fanout and row-union admission -- composes its own pins over it.  A
# plain static GEMM's search also samples two AB-load warps
# (``surface.shared_ring_producer_search_enabled``), which the aligned-N plan
# admits.
TCGEN05_ROLE_LOCAL_SCHEDULE: tuple[tuple[str, object], ...] = (
    ("tcgen05_strategy", "role_local_monolithic"),
    ("tcgen05_persistence_model", "static_persistent"),
    ("tcgen05_layout_strategy", "default"),
    ("tcgen05_warp_spec_ab_load_warps", 1),
    ("tcgen05_warp_spec_mma_warps", 1),
    ("tcgen05_warp_spec_epi_load_warps", 0),
    ("tcgen05_warp_spec_scheduler_warps", 0),
    ("tcgen05_warp_spec_c_input_warps", 0),
    ("tcgen05_warp_spec_store_warps", 0),
    ("tcgen05_num_epi_warps", 4),
)


def tcgen05_role_local_schedule(*, without: tuple[str, ...] = ()) -> dict[str, object]:
    """``TCGEN05_ROLE_LOCAL_SCHEDULE`` as a dict, minus the keys a surface leaves open."""
    return {
        key: value for key, value in TCGEN05_ROLE_LOCAL_SCHEDULE if key not in without
    }


# The recipe a persistent GEMM launch of a chain runs under, on either region
# schedule (the CTA group and the cluster stay the config's: two-CTA, or
# one-CTA with no cluster), projected onto its launch config by
# ``tcgen05_config.facts.region_launch_config`` (the
# standalone paired pipeline's fixed coordinates, ``_paired_pipeline_parameters``;
# ``materialized_fission_codegen._stage_config`` renders exactly that config).
# The chain's whole-kernel config keeps the flat recipe of its ``inherit``
# launches (a scheduler warp, a one-slot accumulator ring, direct stores ...),
# which these launches do not see.  The auxiliary load mode is not projected:
# the chain's whole-kernel config carries the launch's register (``simt``) or
# epilogue-issued (``epi_tma``) aux reads, judged per launch by the
# normalizer, and a launch without an exact-shape auxiliary operand takes
# the register reads whatever the kernel's knob says.
TCGEN05_REGION_PERSISTENT_LAUNCH_PROJECTION: tuple[tuple[str, object], ...] = (
    *TCGEN05_ROLE_LOCAL_SCHEDULE,
    ("tcgen05_acc_stages", 2),
    ("tcgen05_c_store_mode", "normal"),
    ("tcgen05_acc_wait_placement", "subtile_loop"),
    ("tcgen05_epilogue_layout", "normal"),
    ("tcgen05_tvm_ffi_launch", False),
    ("tcgen05_flat_role_coordinates", False),
    ("tcgen05_layout_overrides_epi_tile_m", None),
    ("tcgen05_layout_overrides_epi_tile_n", None),
    ("tcgen05_layout_overrides_smem_swizzle_a", None),
    ("tcgen05_layout_overrides_smem_swizzle_b", None),
    ("tcgen05_layout_overrides_d_store_box_n", None),
)
# A ``persistent_clc`` region launch: the persistent projection above, then the
# CLC schedule of a plain GEMM (``tcgen05_persistence_model="clc_persistent"``:
# one scheduler warp queries the hardware scheduler and publishes each work tile
# to both CTAs' mailboxes) over the launch's interleaved tile order.
TCGEN05_REGION_CLC_LAUNCH_PROJECTION: tuple[tuple[str, object], ...] = (
    ("pid_type", "persistent_interleaved"),
    ("tcgen05_strategy", "role_local_with_scheduler"),
    ("tcgen05_persistence_model", "clc_persistent"),
    ("tcgen05_warp_spec_scheduler_warps", 1),
)
# ``pre_acc_wait`` on an exact-shape auxiliary operand (a full ``(m, n)``
# residual / gate input) normally issues each subtile's global read just ahead
# of that subtile's accumulator wait; the named barriers between subtiles
# expose every read's latency. With the whole-fragment hoist on, the epilogue
# warps read the tile's entire auxiliary fragment into registers once, before
# the accumulator wait, where the latency hides under the tile's MMA (the
# register hoist the two-CTA row-vector family already takes). Off keeps the
# per-subtile reads; the budget below bounds the live fragment so the hoist
# cannot spill (64 32-bit registers per thread at the 256-register epilogue
# ceiling).
TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY = "tcgen05_aux_fragment_hoist"
TCGEN05_AUX_FRAGMENT_HOIST_MAX_BYTES_PER_THREAD = 256


def tcgen05_aux_fragment_bytes_per_thread(
    *, bm: int, bn: int, itemsize: int, epi_warps: int
) -> int:
    """Bytes of one exact-shape auxiliary tile fragment held per epilogue thread.

    The epilogue partitions the ``(bm, bn)`` tile evenly over its
    ``epi_warps * 32`` threads; the hoist keeps every element of the thread's
    share live across the accumulator wait.
    """
    assert bm > 0 and bn > 0 and itemsize > 0 and epi_warps > 0
    return -(-bm * bn * itemsize // (epi_warps * 32))


# Register prefetch ring of an exact-shape auxiliary tile
# (``tcgen05_aux_prefetch_subtiles``): the fragment of epilogue subtile
# ``i + d`` is read at the top of subtile ``i`` (the first ``d`` fragments ahead
# of the accumulator wait), so each read lands ``d`` subtiles of TMEM load,
# math, barriers and TMA-store issue later. ``0`` is the per-subtile read at
# the subtile itself; a depth that reaches the group's last subtile is the
# whole-fragment hoist (``tcgen05_aux_fragment_hoist``), which keeps its own
# key. The ring holds ``d + 1`` subtile fragments per thread, bounded by the
# hoist's register budget (``tcgen05_aux_prefetch_bytes_per_thread``).
TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY = "tcgen05_aux_prefetch_subtiles"
TCGEN05_AUX_PREFETCH_MAX_SUBTILES = 4


def tcgen05_aux_subtile_fragment_bytes_per_thread(
    *, epi_tile_m: int, epi_tile_n: int, itemsize: int
) -> int:
    """Bytes of one epilogue subtile of an exact-shape auxiliary tile per thread.

    The four epilogue warps of a group partition the ``(epi_tile_m,
    epi_tile_n)`` subtile over their 128 threads.
    """
    assert epi_tile_m > 0 and epi_tile_n > 0 and itemsize > 0
    return -(-epi_tile_m * epi_tile_n * itemsize // 128)


def tcgen05_aux_prefetch_bytes_per_thread(
    *, epi_tile_m: int, epi_tile_n: int, itemsize: int, depth: int
) -> int:
    """Register bytes per thread of a ``depth``-deep auxiliary prefetch ring."""
    assert depth >= 0
    return (depth + 1) * tcgen05_aux_subtile_fragment_bytes_per_thread(
        epi_tile_m=epi_tile_m, epi_tile_n=epi_tile_n, itemsize=itemsize
    )


# Epilogue warp groups of the role-local TMA-store epilogue
# (``tcgen05_epi_warp_groups``): ``G`` groups of four epilogue warps, where
# warps ``w`` and ``w + 4`` own the same 32 TMEM lanes and group ``g`` walks
# the epilogue subtiles congruent to ``g`` modulo ``G`` with its own named
# barrier (id ``TCGEN05_EPI_GROUP_BARRIER_BASE_ID + g``), its own C stages of a
# ``G x tcgen05_c_stages`` ring per output and its own bulk-store groups.
# While one group sits in its TMEM-load latency, barriers and store issue the
# other group's math keeps the MUFU/FMA pipes busy; a heavy epilogue (two
# 16-bit outputs, an exact-shape auxiliary read, a sigmoid) that a one-tile
# per-CTA grid leaves fully exposed shortens (the 256x256 CTA-pair two-output
# epilogue: 16.9 -> 14.5 us with two groups at the (128, 32) subtile). More
# groups add SMEM and barrier traffic without more pipe throughput (warps
# ``w``, ``w + 4``, ``w + 8`` share one SMSP), so 3 and 4 are admitted but
# unseeded. The block grows to ``4G + 2`` warps with no ``setmaxnreg`` split
# (every split of the 10-warp block hung: the CTA register pool is the launch
# allocation ptxas picks after seeing the split) and ``min_blocks_per_mp=1``
# so ptxas caps the per-thread allocation at ``65536 / threads``.
TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY = "tcgen05_epi_warp_groups"
TCGEN05_TILE_FACTOR_CONFIG_KEY = "tcgen05_tile_factor"
TCGEN05_FIXED_N_TWO_CTA_TILES = frozenset({64, 128, 256})
TCGEN05_EPI_WARP_GROUP_CHOICES = (1, 2, 3, 4)
TCGEN05_EPI_WARPS_PER_GROUP = 4
TCGEN05_EPILOG_SYNC_BARRIER_ID = 2
# Named barrier of the split-K partial exchange (the epilogue warps only).
# It lies in the 6..9 range of the epilogue warp-group barriers below, which
# the split-K envelope never allocates (it admits one epilogue warp group).
TCGEN05_SPLIT_K_BARRIER_ID = 7
# ``tcgen05_split_k``: CTAs per output tile along K (1 = no split). On the
# flat one-CTA kernel every split stores an fp32 partial tile to a
# launcher-owned workspace and the last arriver reduces them into its TMEM
# accumulator before the epilogue. On a persistent pid type each (output
# tile, split) is a unit of the static persistent scheduler, and the tile's
# last split adds the others' partials in its store
# (``split_k_exchange.render_split_k_exchange_persistent``). On a
# CtaGroup.TWO kernel with a 4-CTA
# cluster (``tcgen05_cluster_m=2, tcgen05_cluster_n=2``), ``tcgen05_split_k=2``
# gives the cluster's two CTA pairs the two K halves of one output tile
# instead of two N tiles, reduced through DSMEM
# (``tcgen05_cluster_split_k``).
TCGEN05_SPLIT_K_CONFIG_KEY = "tcgen05_split_k"
# ``tcgen05_member_major``: run a members loop whose members stack into one
# MMA on member-major tiles instead (one member's tile each, on the
# persistent scheduler's leading axis, ``cute_mma.tcgen05_member_major``):
# twice the tiles at two members, the tiles of one GEMM over the
# concatenated weight, which a small launch fills more SMs with.  Searched
# where both forms are admissible (``CuteTcgen05Config.member_major_offered``).
TCGEN05_MEMBER_MAJOR_CONFIG_KEY = "tcgen05_member_major"
# ``tcgen05_split_k_cluster``: on a one-CTA tile (``tcgen05_cluster_m=1,
# tcgen05_cluster_n=1``), run ``tcgen05_split_k`` = S's K splits of one
# output tile on the S CTAs of a ``(1, S, 1)`` cluster, reduced through DSMEM
# (``tcgen05_cluster_split_k``), instead of the flat grid's split.  The
# cluster is gang-scheduled, so a CTA that waits for its peers' partials
# never waits on a CTA that has not started.
TCGEN05_SPLIT_K_CLUSTER_CONFIG_KEY = "tcgen05_split_k_cluster"
# Stage unaligned operands before the GEMM or read the original views directly.
TCGEN05_PROLOGUE_PRECOPY_CONFIG_KEY = "tcgen05_prologue_precopy"
# Dedicated transform-warp count (4 or 8) for unified operand-A / operand-B
# pointwise and weight-dequant prologues.
TCGEN05_PROLOGUE_XFORM_WARPS_CONFIG_KEY = "tcgen05_prologue_xform_warps"
TCGEN05_PROLOGUE_XFORM_WARPS_CHOICES: tuple[int, ...] = (4, 8)
# Row-stats cache for read-only SMEM side K-reductions (publish row stats
# once on tile N=0 and reuse across N>0 tiles of the same M block).
TCGEN05_A_SIDE_K_STATS_CACHE_CONFIG_KEY = "tcgen05_a_side_k_stats_cache"
# Operand-A staging source for Blackwell (sm_100a) A-prologues & side-K:
# ``"smem"`` (in-place SS MMA rewrite) or ``"tmem"`` (4-stage TS MMA ring).
TCGEN05_A_SOURCE_CONFIG_KEY = "tcgen05_a_source"
TCGEN05_A_SOURCE_SMEM = "smem"
TCGEN05_A_SOURCE_TMEM = "tmem"
TCGEN05_A_SOURCE_CHOICES: tuple[str, ...] = (
    TCGEN05_A_SOURCE_SMEM,
    TCGEN05_A_SOURCE_TMEM,
)
TCGEN05_TMEM_A_STAGES = 4
TCGEN05_MAX_TMEM_COLS = 512
# TMEM columns reserved for accumulators when 2 CTAs/SM share Blackwell's 512
# TMEM columns (256 cols/CTA: 64 acc + 192 TMEM-A ring).
TCGEN05_TMEM_A_TWO_CTA_ACC_COLS = 64
# Upper M bound for bind-time swap-AB on decode operand prologues (1 <= M <= 32).
TCGEN05_PROLOGUE_SWAP_AB_MAX_M = 32
# The splits a one-CTA K-split cluster takes: power-of-two cluster sizes up to
# SM100's 16-CTA cluster (non-portable above 8, enabled by the CuTe launcher).
TCGEN05_ONE_CTA_CLUSTER_SPLIT_K_CHOICES: tuple[int, ...] = (2, 4, 8, 16)
# K tiles (64 deep) a one-CTA K-split cluster seed's slices hold at least
# (``seeds._one_cta_cluster_split_k_seed_configs``): the reduce-scatter costs
# about a microsecond, which shorter slices would not amortize.
TCGEN05_ONE_CTA_CLUSTER_SPLIT_K_SEED_MIN_SLICE_K_TILES = 8


def tcgen05_cluster_split_k(config: Mapping[str, object]) -> int:
    """The K splits of one output tile a config runs on one cluster: 2 for
    ``tcgen05_split_k=2`` on ``tcgen05_cluster_m=2, tcgen05_cluster_n=2`` (the
    4-CTA cluster's two pairs), S for ``tcgen05_split_k=S`` with
    ``tcgen05_split_k_cluster`` on a one-CTA tile (the ``(1, S, 1)`` cluster's
    S CTAs, ``tcgen05_cluster_split_k_one_cta``), else 1 (a
    ``tcgen05_split_k`` above 1 is then the flat grid's split).

    A cluster's two CTA pairs sit on the scheduler's N axis.  With
    ``tcgen05_cluster_n=2`` alone they take N tiles ``2j`` and ``2j + 1`` and
    share one A multicast; with the split they take the same output tile,
    pair 0 the first K half and pair 1 the second, and each adds the other's
    fp32 partial of half the tile's subtiles (1024x512x4096 bf16 on 128x128
    pairs, the 32 output tiles' 128 CTAs of GB300's 152 SMs)::

        cluster_n=2:  pair 0 -> tile (i, 2j),  K [0, 4096)
                      pair 1 -> tile (i, 2j+1), K [0, 4096)
        split:        pair 0 -> tile (i, j),  K [0, 2048),    stores subtile 0
                      pair 1 -> tile (i, j),  K [2048, 4096), stores subtile 1
    """
    if (
        config.get(TCGEN05_SPLIT_K_CONFIG_KEY, 1) == 2
        and config.get("tcgen05_cluster_m", 1) == 2
        and config.get("tcgen05_cluster_n", 1) == 2
    ):
        return 2
    if tcgen05_cluster_split_k_one_cta(config):
        return cast("int", config[TCGEN05_SPLIT_K_CONFIG_KEY])
    return 1


def tcgen05_cluster_split_k_one_cta(config: Mapping[str, object]) -> bool:
    """Whether ``config`` splits a one-CTA tile's K over a ``(1, S, 1)``
    cluster (``tcgen05_split_k_cluster``): CTA ``s`` of the cluster (its
    rank) runs K tiles ``[s * K / S, (s + 1) * K / S)`` of the cluster's
    output tile, then the S CTAs reduce-scatter their fp32 partials through
    DSMEM, each storing either ``1 / S`` of the TMA-store epilogue subtiles
    (``tcgen05_one_cta_cluster_split_k_subtile``) or ``1 / S`` of the 128
    epilogue threads' direct-store fragments
    (``tcgen05_one_cta_cluster_split_k_thread_owned``).  bf16 128x512x32768 on
    128x128 tiles in 8 splits, 4 tiles on 32 CTAs::

        CTA s of cluster j -> tile (0, j), K [4096 s, 4096 (s + 1)),
                              stores subtile s of 8 (128 x 16 each)
    """
    return (
        config.get(TCGEN05_SPLIT_K_CLUSTER_CONFIG_KEY) is True
        and config.get(TCGEN05_SPLIT_K_CONFIG_KEY, 1)
        in TCGEN05_ONE_CTA_CLUSTER_SPLIT_K_CHOICES
        and config.get("tcgen05_cluster_m", 1) == 1
        and config.get("tcgen05_cluster_n", 1) == 1
    )


# K tiles (64 deep) from which the one-wave seeds include the K-split
# cluster (``seeds._cluster_split_k_seed_exchanges``): its exchange costs about
# what 40 k-blocks of the 128x64 pair's extra operand traffic do.
TCGEN05_CLUSTER_SPLIT_K_SEED_MIN_K_TILES = 48
# The same for the seed exchanging 16-bit partials
# (``tcgen05_split_k_exchange="output"``), half the bytes: bf16 768x768x2048
# CR (32 K tiles) on GB300 ran 1.033 of cuBLAS on it against 0.971 with fp32
# partials (one process; the full-effort unsplit pick read 0.977).
TCGEN05_CLUSTER_SPLIT_K_OUTPUT_EXCHANGE_SEED_MIN_K_TILES = 32


def tcgen05_cluster_split_k_exchange_smem_bytes(
    *, bm: int, bn: int, itemsize: int = 4, splits: int = 2, one_cta: bool = False
) -> int:
    """Per-CTA shared memory of a K-split cluster's partial exchange: the
    receive buffer of the peers' partials of this CTA's ``1 / splits`` of
    the epilogue subtiles (``(splits - 1) / splits`` of the CTA's tile, its
    ``bm // 2 x bn`` half of a pair's or a one-CTA tile's ``bm x bn``) in
    ``itemsize``-byte elements, 128-byte aligned, and its transaction
    mbarrier.  The 128x128 pair: 64 x 128 / 2 x 4 B = 16 KiB of fp32
    partials, 8 KiB of 16-bit ones (``tcgen05_split_k_exchange="output"``);
    the one-CTA 128x128 tile in 8 splits: 128 x 128 x 7 / 8 x 4 B = 56 KiB.
    """
    return (
        tcgen05_cluster_split_k_recv_elements(
            bm=bm, bn=bn, splits=splits, one_cta=one_cta
        )
        * itemsize
        + 128
    )


def tcgen05_one_cta_cluster_split_k_subtile(
    *, bm: int, bn: int, splits: int
) -> tuple[int, int] | None:
    """The epilogue subtile of a one-CTA K-split cluster's ``bm x bn`` tile
    in ``splits`` lanes (``tcgen05_cluster_split_k_one_cta``), or None: each
    CTA stores ``1 / splits`` of the subtiles, so their count must be a
    multiple of ``splits``.  The tile's rows (at most 128: half-row subtiles,
    (64, n) of a 128-row tile, fail to launch on the one-CTA TMA-store
    epilogue) by the wider of 32 and 16 columns whose count is: 128x64 in 2
    splits on (128, 32), in 4 on (128, 16); 128x128 in 8 on (128, 16).
    Codegen renders it, the normalizer admits on it, and the SMEM models
    price its C ring.  Narrow tiles with fewer subtiles than ``splits``
    (e.g. ``bn in (8, 16)`` or ``64x64`` in 8/16 splits) return None and take
    the thread-owned direct-store exchange instead
    (``tcgen05_one_cta_cluster_split_k_thread_owned``)."""
    rows = min(bm, 128)
    for columns in (32, 16):
        if (
            bm % rows == 0
            and bn % columns == 0
            and (bm // rows) * (bn // columns) % splits == 0
        ):
            return rows, columns
    return None


# Largest one-CTA tile area (elements) whose thread-owned cluster split-K
# exchange keeps each thread's own partial fragment in registers across all
# subtiles without spilling (64 * 128 / 128 = 64 fp32 values per thread;
# measured on GB200: 64x128 S=16 and 128x64 S=16 compile with 0 STL spills,
# while 128x128 S=16 holds 128 own floats and spills 35-40 registers).
# Wider tiles (128x128 at S<=8, 128x256 at S<=16) have enough 16-column
# subtiles for the subtile-owned TMA-store exchange.
TCGEN05_ONE_CTA_CLUSTER_SPLIT_K_THREAD_OWNED_MAX_ELEMS = 64 * 128


def tcgen05_one_cta_cluster_split_k_thread_owned(
    *, bm: int, bn: int, splits: int, direct_store: bool = False
) -> bool:
    """Whether a one-CTA K-split cluster partitions ownership across its 128
    epilogue threads (``128 // splits`` threads per CTA) and stores directly
    with ``CopyR2GOp`` (``split_k_exchange.render_split_k_cluster_thread_exchange``)
    instead of partitioning TMA-store subtiles.

    Selected automatically when ``tcgen05_one_cta_cluster_split_k_subtile``
    has no subtile partition (``bn in (8, 16)``, ``bn=32`` at ``S>=4``,
    ``bn=64`` at ``S>=8``, ``64x128`` at ``S=16``), or when the config
    explicitly requests ``tcgen05_c_store_mode='direct'`` on a tile within the
    per-thread register budget (``bm * bn <= 64 * 128``). Skipping the TMA
    store also frees the C staging ring from SMEM.
    """
    if not (
        bm in (64, TCGEN05_ONE_CTA_MAX_BLOCK_M)
        and bn >= 8
        and bn % 8 == 0
        and bm * bn <= TCGEN05_ONE_CTA_CLUSTER_SPLIT_K_THREAD_OWNED_MAX_ELEMS
        and splits in TCGEN05_ONE_CTA_CLUSTER_SPLIT_K_CHOICES
    ):
        return False
    return (
        direct_store
        or tcgen05_one_cta_cluster_split_k_subtile(bm=bm, bn=bn, splits=splits) is None
    )


def tcgen05_one_cta_cluster_split_k_config_thread_owned(
    config: Mapping[str, object], *, bm: int, bn: int, splits: int | None = None
) -> bool:
    """``tcgen05_one_cta_cluster_split_k_thread_owned`` with ``splits`` and
    ``tcgen05_c_store_mode`` read from ``config``."""
    return tcgen05_one_cta_cluster_split_k_thread_owned(
        bm=bm,
        bn=bn,
        splits=tcgen05_cluster_split_k(config) if splits is None else splits,
        direct_store=config.get(TCGEN05_C_STORE_MODE_CONFIG_KEY)
        == TCGEN05_C_STORE_MODE_DIRECT,
    )


def tcgen05_cluster_split_k_recv_elements(
    *, bm: int, bn: int, splits: int, one_cta: bool
) -> int:
    """Elements of a K-split cluster CTA's receive buffer: each of its
    ``splits - 1`` peers' partials of its ``1 / splits`` of the CTA's tile
    (a pair's ``bm // 2 x bn`` half, a one-CTA ``bm x bn`` tile)."""
    rows = bm if one_cta else bm // 2
    return rows * bn * (splits - 1) // splits


# ``tcgen05_split_k_exchange``: the element type a K-split cluster's pairs
# exchange their partials in (``tcgen05_cluster_split_k``).  "accumulator"
# sends fp32; "output" rounds them to the 16-bit output dtype first, half the
# bytes, offered only under ``Settings.split_k_reduction="output"`` (torch's
# reduced-precision reduction flags, through helion.inductor)::
#
#     # "accumulator": 4 fp32 per 16-byte store
#     _helion_skc.st_async_f32x4(addr, bar, acc[4 * j], ..., acc[4 * j + 3])
#     # "output": 8 bf16 per 16-byte store, the receiver adds them in fp32
#     _helion_skc.st_async_b32x4(addr, bar, _helion_skc.pack_bf16x2(acc[8 * j], acc[8 * j + 1]), ...)
TCGEN05_SPLIT_K_EXCHANGE_CONFIG_KEY = "tcgen05_split_k_exchange"
TCGEN05_SPLIT_K_EXCHANGE_ACCUMULATOR = "accumulator"
TCGEN05_SPLIT_K_EXCHANGE_OUTPUT = "output"
TCGEN05_SPLIT_K_EXCHANGE_CHOICES: tuple[str, ...] = (
    TCGEN05_SPLIT_K_EXCHANGE_ACCUMULATOR,
    TCGEN05_SPLIT_K_EXCHANGE_OUTPUT,
)


# ``tcgen05_fallback_cluster``: launch a 4-CTA pair cluster
# (``tcgen05_cluster_m=2, tcgen05_cluster_n=2``) as the preferred cluster with
# its pair (2, 1, 1) as the fallback (``cudaLaunchAttributePreferredClusterDimension``).
# GB300 co-schedules 36 4-CTA clusters (144 of its 152 SMs); the GPU forms
# pairs on the SMs left over.  The kernel holds one body per cluster shape and
# both walk the preferred schedule: a pair runs the N lane (``block_idx.y``)
# of the 2x2 slot it occupies, without the A multicast across the lanes::
#
#     @cute.kernel
#     def _helion_mm(..., tma_atom_a, ..., tma_atom_a_fb, ...):
#         if cute.experimental.is_preferred_cluster((2, 2, 1)):
#             _helion_mm_body(..., tma_atom_a, ..., False)
#         else:
#             _helion_mm_body(..., tma_atom_a_fb, ..., True)
#     ...launch(grid=..., cluster=[2, 2, 1], fallback_cluster=[2, 1, 1], smem_merge_branch_allocs=True)
#
# A grouped N,M worklist (``tcgen05_grouped_mode="worklist_nm"``) takes the
# knob with ``tcgen05_cluster_n=2`` as well: its cluster's two pairs run two
# output column tiles of one source-row tile and multicast the packed rows.
# Those tiles lie along the physical M axis of that orientation, so the launch
# is ``cluster=[4, 1, 1], fallback_cluster=[2, 1, 1]``.
TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY = "tcgen05_fallback_cluster"
TCGEN05_SWAP_AB_CONFIG_KEY = "tcgen05_swap_ab"
TCGEN05_SWAP_AB_BLOCK_MS: tuple[int, ...] = (8, 16, 32, 64)
# FP8 tcgen05 requires MMA N >= 16 (swapped logical M >= 16) and a full
# 128-byte K-major swizzle atom (128 FP8 elements along K).
TCGEN05_SWAP_AB_FP8_BLOCK_MS: tuple[int, ...] = (16, 32, 64)
TCGEN05_SWAP_AB_BLOCK_NKS: tuple[int, ...] = (64, 128)
TCGEN05_SWAP_AB_FP8_BLOCK_KS: tuple[int, ...] = (128,)
# Minimum logical N for M=64 16-bit 2-CTA swapped ``128x64x{128,64}`` search
# admission (``dense_swap_ab_eligible``): 8192 gives >= 64 CTA pairs (>= 128
# SMs, ~1 full wave on Blackwell) where 2-CTA ab=8 beats plain 1-CTA ab=3;
# narrower M=64 shapes stay plain with zero search overhead.
TCGEN05_SWAP_AB_M64_MIN_N = 8192


def tcgen05_swap_ab_block_ms(is_fp8: bool) -> tuple[int, ...]:
    """Valid logical M (swapped MMA N) tiles for one-CTA skinny ``tcgen05_swap_ab``."""
    return TCGEN05_SWAP_AB_FP8_BLOCK_MS if is_fp8 else TCGEN05_SWAP_AB_BLOCK_MS


def tcgen05_swap_ab_block_ks(is_fp8: bool) -> tuple[int, ...]:
    """Valid K tiles for one-CTA skinny ``tcgen05_swap_ab``."""
    return TCGEN05_SWAP_AB_FP8_BLOCK_KS if is_fp8 else TCGEN05_SWAP_AB_BLOCK_NKS


# Pipeline coordinates required by the sequential K-parts TMA producer
# (``tcgen05/k_parts.py``): single A/B-load warp, no split-K, no cp.async A.
# Shared by single-root repair and per-region launch projection.
TCGEN05_K_PARTS_FIXED_COORDS: tuple[tuple[str, object], ...] = (
    (TCGEN05_SPLIT_K_CONFIG_KEY, 1),
    ("tcgen05_cp_async_a", False),
    ("tcgen05_warp_spec_ab_load_warps", 1),
)
# Upper wave bound (in 2x2 cluster slots) where static_persistent twins of 2x2
# seeds are also emitted under ``tcgen05_fallback_cluster``: on moderate grids
# (1..8 waves of 2x2 slots, e.g. bf16 1000x28672x4096: 224 slots = 5.89 waves
# on GB300's 38 slots), static_persistent beats CLC (122.69 / 146.53 us vs
# 123.68 / 147.01 us; QuACK 123.48 / 145.36) because the 4 fallback pairs take
# only 5-6 tiles while CLC pays a larger cluster grid launch and scheduler warp.
# On deep grids (>8 waves, e.g. 50264x4096: 1576 slots = 41.5 waves), CLC load
# balancing wins (0.994 vs 0.976) and only CLC twins are seeded.
TCGEN05_FALLBACK_CLUSTER_STATIC_MAX_WAVES = 8


def tcgen05_fallback_cluster_shape(
    config: Mapping[str, object],
) -> tuple[int, int, int] | None:
    """The fallback cluster of a ``tcgen05_fallback_cluster`` config: the
    (2, 1, 1) pair of its 4-CTA cluster, else ``None``."""
    if (
        config.get(TCGEN05_FALLBACK_CLUSTER_CONFIG_KEY) is True
        and config.get("tcgen05_cluster_m", 1) == 2
        and config.get("tcgen05_cluster_n", 1) == 2
        and tcgen05_cluster_split_k(config) == 1
    ):
        return (2, 1, 1)
    return None


# The flat grid's split takes the powers of two (its exchange counters only
# grow, so a launch's arrivals are the ticket's low bits); a persistent pid
# type's split resets each tile's counter and takes 3 and 6 as well, which
# fill the waves the powers of two cannot: GB300's 76 CTA pairs over 24
# output tiles (72 units in three splits) or 12 (72 in six).
TCGEN05_SPLIT_K_SEARCH_CHOICES: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 16)
# K tiles each split-K slice keeps at least (the seeds and the default): a
# shorter slice loses its AB pipeline.
TCGEN05_SPLIT_K_MIN_SLICE_K_TILES = 4
# A static batch from which a batched GEMM of matrices smaller than one tile
# (fewer than 64 rows, with under 128 columns or a K under 128) takes the
# tcgen05 search: one zero-filled tile per matrix fills the machine, where
# the SIMT lowering re-reads every operand per output element. Also the
# batch count from which a batched GEMM with an operand or output TMA cannot
# address takes the one-CTA default (``_small_matrix_batch_default``).
TCGEN05_MANY_SMALL_BATCHES = 256
# The groups' named barriers: ids 6 .. 9, disjoint from the role-local
# kernel's TMEM-alloc (1), one-group epilogue (2), pipeline-init (3),
# row-union publication (4) and CLC throttle (5) barriers (``cute_mma``
# asserts the disjointness); a one-group epilogue keeps
# ``TCGEN05_EPILOG_SYNC_BARRIER_ID``.
TCGEN05_EPI_GROUP_BARRIER_BASE_ID = 6


def tcgen05_role_launch_n_width(epi_warp_groups: int) -> int:
    """SIMT N width covering the ``4G + 2`` role warps: a power of two, at least 8.

    The tcgen05 role launch is one warp per row of the SIMT N axis, whose width
    has to divide the N tile; the launch clamps the spare rows to the role
    count (``cute_mma._tcgen05_root_n_threads``).
    """
    width = 8
    while width < TCGEN05_EPI_WARPS_PER_GROUP * epi_warp_groups + 2:
        width *= 2
    return width


# Epilogue subtile width of the role-local TMA-store epilogue
# (``tcgen05_epi_subtile_n``): ``None`` keeps the matmul plan's rule (CuTe's
# with-source ``compute_epilogue_tile_shape`` -- (128, 64) on a 256-wide
# 16-bit tile -- or the plan's own (128, 32) for plain and promoted-row
# epilogues); 32 or 64 pins the subtile ``(per-CTA M, n)`` with ``n`` as the
# TMA store box width through the explicit-tile path. The narrow subtile
# halves the registers a heavy epilogue keeps live per subtile (the (128, 64)
# subtile of a two-output + auxiliary epilogue holds 64 accumulator, 32
# auxiliary and 64 output registers and spills) at the cost of twice the
# TMEM-load / barrier / store iterations; it is what lets the auxiliary
# prefetch ring and the per-group hoist fit their register budget on the
# 256-wide CTA-pair tile. On the producer warp's pair
# (``tcgen05_aux_load_mode="tma"`` behind the C-input warp) the ring that
# stages the exact-shape operands takes the same subtile, so the narrow one
# halves both rings and frees an AB stage
# (``tcgen05_config.repair._producer_pair_subtile_refusal``).
TCGEN05_EPI_SUBTILE_N_CONFIG_KEY = "tcgen05_epi_subtile_n"
TCGEN05_EPI_SUBTILE_N_CHOICES = (None, 16, 32, 64)
# The narrow subtile the producer warp's pair is seeded at: half of CuTe's
# with-source (128, 64) on a 256-wide 16-bit tile, for its ring and the C
# ring alike (``tcgen05.knobs.producer_ring_epi_subtile_n``).
TCGEN05_PRODUCER_PAIR_NARROW_SUBTILE_N = 32
# Subtiles of the role-local TMA-store epilogue staged and stored per round
# (one async-proxy fence, one named barrier and one bulk commit per round;
# ``tcgen05_epilogue_rounds``).  1 is the per-subtile loop.  The C ring keeps
# ``tcgen05_c_stages`` subtile buffers, so the value must divide it; the
# grouped row-union profiles size their ring from it.
TCGEN05_EPI_ROUND_SUBTILES_CONFIG_KEY = "tcgen05_epi_round_subtiles"
TCGEN05_EPI_ROUND_SUBTILES_CHOICES = (1, 2, 4)
# How the role-local TMA-store epilogue's per-subtile loop is compiled.
# ``unrolled`` asks LLVM for one copy of the body per subtile
# (``cutlass.range(n, unroll_full=True)``), which lets the next subtile's
# TMEM load overlap the current one's barriers and store; ``rolled`` keeps
# one copy that every subtile runs (``cutlass.range(n, unroll=1)``). A plain
# body is short and runs fastest unrolled; a math-bound one (an exact erf
# over a 64-column subtile is about 1800 SASS instructions, four copies of
# it 115 KB) runs each copy slower than the single one. GB300, the same
# pinned config either way, us per call (the benchmark's event timer):
#
#     bf16 5000^3 bias + residual + GELU (256x256x64 CLC pair)  203.6 -> 197.5
#     fp32 4096^3 bias + residual + GELU                        183.9 -> 180.3
#     bf16 4096x11008x4096 SiLU                                 234.8 -> 233.5
#     bf16 4096x4096x512 bias                                    17.6 ->  18.4
#     bf16 4096^3 plain                                          84.2 ->  85.5
#     bf16 1024x16384x4096 residual add                          96.5 ->  97.5
#
# ``auto``, the default, leaves the form to the store lowering's own rule
# (``cute_epilogue.epilogue_chain_prefers_rolled_subtile_loop``): it rolls
# the loop of a heavy chain (two transcendental ops, eight steps, or an erf
# or GELU) over more than two subtiles and unrolls every other, so a config
# without the key renders what it rendered before the knob. The two named
# forms override the rule in either direction: ``rolled`` reaches the chains
# of one transcendental op (SiLU above, a sigmoid) and the two-subtile loops
# it leaves unrolled, ``unrolled`` the heavy chains it rolls.
#
# The loops the epilogue warp groups, the auxiliary prefetch ring and the
# store rounds walk at trace time (their index selects ring buffers) have
# no rolled form.
TCGEN05_EPI_SUBTILE_LOOP_CONFIG_KEY = "tcgen05_epi_subtile_loop"
TCGEN05_EPI_SUBTILE_LOOP_AUTO = "auto"
TCGEN05_EPI_SUBTILE_LOOP_UNROLLED = "unrolled"
TCGEN05_EPI_SUBTILE_LOOP_ROLLED = "rolled"
# (``auto`` first: a fragment's default is its first choice)
TCGEN05_EPI_SUBTILE_LOOPS = (
    TCGEN05_EPI_SUBTILE_LOOP_AUTO,
    TCGEN05_EPI_SUBTILE_LOOP_UNROLLED,
    TCGEN05_EPI_SUBTILE_LOOP_ROLLED,
)
# What a search draws: the named forms (``auto`` renders as one of them on
# every kernel).
TCGEN05_EPI_SUBTILE_LOOP_SEARCH_CHOICES = (
    TCGEN05_EPI_SUBTILE_LOOP_UNROLLED,
    TCGEN05_EPI_SUBTILE_LOOP_ROLLED,
)
# The fraction of the SMs from which a small grid's default runs the
# persistent one-CTA tile over the split-K tile
# (``CuteTcgen05DefaultTileHeuristic._small_grid_one_cta_default``, which
# has the measurements), and the K tile and the shortest K loop (in
# k-blocks) of that split-K default (``_split_k_default``).  A short-M GEMM
# over K-contiguous weights whose bind-time swap's default splits K, a K
# loop that long on a grid below the fraction, keeps that swap and default
# (``search_surface._config_swap_default_serves``): the plain bind's
# default is the one-CTA tile as a config's ``tcgen05_swap_ab``, which
# cannot split K.
TCGEN05_SMALL_GRID_ONE_CTA_MIN_SM_FRACTION = 0.5
TCGEN05_SPLIT_K_DEFAULT_TILE = 64
TCGEN05_SPLIT_K_DEFAULT_MIN_K_TILES = 32
# The L2 cache policy of an operand's TMA loads in the AB pipeline
# (``tcgen05_l2_policy_a`` / ``tcgen05_l2_policy_b``): the word of
# ``createpolicy.fractional.L2::evict_first`` / ``evict_last`` passed to
# every ``cp.async.bulk.tensor`` of that operand, or none. A GEMM whose
# output is one tile tall reads every panel of B once, and one whose output
# is one tile wide every panel of A: the lines of that operand are of no
# further use to the launch, and without a policy each of them displaces a
# line the L2 holds for someone else (behind another kernel's output those
# are dirty lines, written back before they can be replaced), where under
# ``evict_first`` the stream replaces its own earlier lines. GB300, bf16,
# one pinned config with and without ``evict_first`` on the streamed
# operand, us per call on the matmul sweep's steady timer (a flushed L2
# before every call), each kernel in a process of its own:
#
#     16x14336x4096   B  (64x128x128 tiles, 4 stages)           27.3 -> 22.6
#     64x8192x8192    B  (64x64x64 static persistent, 12)       30.7 -> 24.6
#     256x32768x4096  B  (256x256x64 2x2 pair clusters, 6)      58.4 -> 51.2
#     16384x256x4096  A  (256x256x64 pairs, 6)                  33.8 -> 28.0
#
# Helion's Triton backend reads 21.2, 25.9 and 51.2 on the first three with
# its ``load_eviction_policies`` at ``first`` for B, and 25.9, 32.7 and 66.1
# without. The policy costs on the operand whose panels other tiles read
# again (the last row with it on B instead: 34.5; bf16 bmm 16x512x768x1024
# on 128x128 pairs with it on B: 16.4 -> 17.4), so it is a choice of the
# search, per operand. ``evict_last`` is a legal value that no search
# draws: lines loaded under it survive the L2 flush of the autotuner's
# timers (``autotune_l2_flush_sweep``), so a search would rank it by
# operands that its second timed call reads warm. The policies name the
# copies of a dense GEMM's own pipeline: a grouped schedule refuses them
# (its copies take ``load_eviction_policies``, as a batched GEMM's may: a
# batch's config names a policy or such a hint, and a search that draws
# the hint draws the policies for the register-MMA family's packets
# alone), so does a kernel with an
# operand prologue, a TMEM-A ring or a side K-reduction (copies of their
# own; the TMEM-A ring's take ``tmem_a_evict_first``),
# and they are inert where an operand is staged without such a copy (a
# scalar producer, the ``cp.async`` A, the split-K workspace schedule's
# producer). The register-MMA family's packets carry them where a hinted
# ``cp.async`` can be assembled and checked
# (``cutedsl_compat.hinted_cp_async_available``); elsewhere it pins them.
TCGEN05_L2_POLICY_A_CONFIG_KEY = "tcgen05_l2_policy_a"
TCGEN05_L2_POLICY_B_CONFIG_KEY = "tcgen05_l2_policy_b"
TCGEN05_L2_POLICY_NONE = "none"
TCGEN05_L2_POLICY_EVICT_FIRST = "evict_first"
TCGEN05_L2_POLICY_EVICT_LAST = "evict_last"
TCGEN05_L2_POLICIES = (
    TCGEN05_L2_POLICY_NONE,
    TCGEN05_L2_POLICY_EVICT_FIRST,
    TCGEN05_L2_POLICY_EVICT_LAST,
)
TCGEN05_L2_POLICY_SEARCH_CHOICES = (
    TCGEN05_L2_POLICY_NONE,
    TCGEN05_L2_POLICY_EVICT_FIRST,
)
TCGEN05_L2_POLICY_CONFIG_KEYS = (
    TCGEN05_L2_POLICY_A_CONFIG_KEY,
    TCGEN05_L2_POLICY_B_CONFIG_KEY,
)

# Stages moved between the two operands' rings of the AB pipeline
# (``tcgen05_ab_ring_shift``). At 0 the pipeline stages A and B of a k-block
# behind one barrier in a ring of ``tcgen05_ab_stages`` stages, so both
# operands get the same depth. A positive value takes that many stages from
# A and gives their bytes to B (a negative one the reverse): the operands
# then ride a pipeline each, one TMA-load warp issuing every stage of A and
# the other every stage of B, and the MMA warp waits for and releases both.
# Shared memory holds no more operand bytes than the ring it was cut from
# (``tcgen05_split_ring_depths``).
#
# The depth of a ring is how much of its operand a CTA holds in flight, and
# an operand read from DRAM needs more of it than one the L2 holds: on a
# stream-bound GEMM whose other operand is small, half of the ring's bytes
# stage the operand that is never late. GB300, bf16 512x65536x512 (A 0.5 MB,
# B 67 MB) on persistent 256x256x64 pairs, six stages (192 KiB of 16 KiB
# operand stages), kernel time behind an L2 flush, one process: 28.70 us as
# one ring; A 5 / B 7 27.65; A 4 / B 8 (B's whole tile in flight) 27.30; 3 /
# 9 28.45; the reverse shift, A 8 / B 4, 33.09; cuBLAS (the same tile, ring
# and cluster) 27.74. Over a long K the operand the L2 holds needs its depth
# too: 256x32768x4096 on the same tile reads 50.9 as one ring, 51.6 at 5 / 7
# and 53.8 at 4 / 8. So the shift is a choice of the search; the seeds name
# it where it puts the larger operand's whole tile in flight.
TCGEN05_AB_RING_SHIFT_CONFIG_KEY = "tcgen05_ab_ring_shift"
TCGEN05_AB_RING_SHIFT_MAX = 6
# (0, the one ring, first: a fragment's default is its first choice)
TCGEN05_AB_RING_SHIFTS = (
    0,
    *range(1, TCGEN05_AB_RING_SHIFT_MAX + 1),
    *range(-1, -TCGEN05_AB_RING_SHIFT_MAX - 1, -1),
)
# What a search draws: a shift past three stages leaves the giving ring too
# shallow on every ring a 16-bit tile fits (twelve stages at most).
TCGEN05_AB_RING_SHIFT_SEARCH_CHOICES = (0, 1, 2, 3, -1, -2, -3)
# The shallower ring keeps two stages: one in the MMA, one in flight.
TCGEN05_SPLIT_RING_MIN_STAGES = 2


def tcgen05_split_ring_depths(
    ab_stages: int, shift: int, *, bm: int, bn: int
) -> tuple[int, int] | None:
    """The (A, B) ring depths of ``tcgen05_ab_ring_shift=shift`` on a ring of
    ``ab_stages`` stages of a ``bm`` x ``bn`` tile, or None where the shift
    names no split: zero, a giving ring below
    ``TCGEN05_SPLIT_RING_MIN_STAGES`` stages, or a gain of no whole stage.

    A stage of A holds ``bm`` rows of a k-block and a stage of B ``bn``
    columns (per CTA of a pair, half of each), so ``n`` stages of A are the
    bytes of ``n * bm // bn`` stages of B: the split ring never holds more
    operand bytes than the one it was cut from.
    """
    if shift == 0 or ab_stages <= 0 or bm <= 0 or bn <= 0:
        return None
    moved = abs(shift)
    giving = ab_stages - moved
    if giving < TCGEN05_SPLIT_RING_MIN_STAGES:
        return None
    gain = moved * bm // bn if shift > 0 else moved * bn // bm
    if gain <= 0:
        return None
    taking = ab_stages + gain
    return (giving, taking) if shift > 0 else (taking, giving)


class Tcgen05RowvecAuxRow(NamedTuple):
    """One N-broadcast (row-vector) aux operand of a tcgen05 epilogue."""

    itemsize: int
    # The store lowering stages the row converted to FP32 once per tile
    # (``store_epilogue`` ``rowvec_stage_promotes_to_f32``): a 16-bit row that
    # the epilogue chain always reads as FP32.
    promoted: bool
    # Whether the store lowering can stage this row in SMEM (False for
    # per-batch rows whose trailing N axis is non-contiguous or whose leading
    # batch stride is not statically 16-byte aligned).
    stageable: bool = True


class Tcgen05RowvecAuxFacts(NamedTuple):
    """Pre-codegen facts about the row-vector aux rows of a matmul's stores.

    ``output_itemsize`` is the element size of the stored output(s); ``rows``
    lists every N-broadcast aux leaf the analyzed epilogue chains load. The
    autotune seeds use them to model the SMEM the ``pre_acc_wait`` row stages
    add (``tcgen05_config.smem.rowvec_aux_stage_fits``). ``output_count`` is the
    number of analyzed output stores: the store lowering allocates one
    TMA-store C ring per output, so the SMEM model charges the ring that many
    times (two fresh outputs of one accumulator keep two rings, with or
    without the shared fanout epilogue).
    """

    output_itemsize: int
    rows: tuple[Tcgen05RowvecAuxRow, ...]
    output_count: int = 1
    # Element sizes of the exact-shape rank-2 or rank-3 auxiliary operands on
    # the store that reads the most bytes of them (whose presence keeps the
    # plan's with-source epilogue subtile).
    exact_aux_itemsizes: tuple[int, ...] = ()
    # Those the epilogue-issued ``epi_tma`` ring carries
    # (``stages_through_epi_tma_ring``: rank-2 or rank-3; sole row-aligned bool as Uint8),
    # on the store that stages the most bytes: one ``tcgen05_aux_stages``-deep
    # ring of epilogue subtiles per operand, in its own dtype.
    ring_aux_itemsizes: tuple[int, ...] = ()
    # Pure 1D row-vector subexpressions cooperatively evaluated once per column
    # into CTA-shared FP32 SMEM (``tcgen05.rowvec_hoist``), regardless of
    # ``tcgen05_aux_load_placement``, and the subset of ``rows`` still staged
    # when hoisting suppresses exclusive leaves.
    hoisted_rowvec_expr_count: int = 0
    hoisted_rowvec_remaining_rows: tuple[Tcgen05RowvecAuxRow, ...] = ()
    # Whether every analyzed matmul reads at least two auxiliary tensor loads
    # (deduplicated per store value, matching
    # ``discover_tcgen05_aux_tensor_descriptors``) and whether any analyzed
    # output store is column-major, so ``smem.epilogue_subtile`` mirrors
    # ``cute_mma``'s ``tcgen05_multi_aux_subtile`` (128, 32) narrowing.
    multi_aux_operands: bool = False
    output_column_major: bool = False
    # Those the producer-warp aux ring carries (``stages_through_smem_ring``:
    # rank-2 only, not a boolean mask), priced by ``aux_producer_ring_smem``.
    producer_ring_aux_itemsizes: tuple[int, ...] = ()
    # The most transcendental unary ops any analyzed store's chain applies
    # per element (``Tcgen05UnaryEpilogueChain.transcendental_op_count``):
    # what the paired pipeline's facts record as
    # ``epilogue_transcendental_ops``, for the kernels those facts do not
    # cover (32-bit operands).
    transcendental_ops: int = 0
    # Whether an analyzed store's chain is one whose subtile loop the store
    # lowering rolls by itself
    # (``cute_epilogue.epilogue_chain_prefers_rolled_subtile_loop``, under
    # ``tcgen05_epi_subtile_loop="auto"``): its seeds leave the loop to that
    # rule, which keeps a two-subtile loop unrolled.
    chain_rolls_subtile_loop: bool = False
    # How many of ``transcendental_ops`` the row-vector hoist computes once
    # per column of a tile (``hoisted_rowvec_expr_count``), outside the
    # store's subtile loop (``cute_epilogue.hoisted_transcendental_op_count``),
    # on the tiles where the store lowering hoists (``store_epilogue``'s
    # ``can_hoist_rowvec_subexprs``: 128 rows or more per CTA).
    hoisted_transcendental_ops: int = 0


def tcgen05_rowvec_stage_smem_bytes(
    *, rows: tuple[Tcgen05RowvecAuxRow, ...], bn: int, epi_warps: int
) -> int:
    """Per-CTA SMEM of the ``pre_acc_wait`` row stages for an N tile of ``bn``.

    Charges every stage the store lowering (``memory_ops``) may take: a
    promoted 16-bit row becomes one CTA-shared FP32 row (``bn * 4`` B, rows a
    multiple of 32 wide); a 32-bit row is staged once per epilogue warp
    (``epi_warps * bn * 4`` B) when it covers whole 128-bit copy tiles
    (``bn % 128 == 0``), is at least 64 wide and the stage stays within 4 KiB;
    every other row is read from GMEM per subtile and needs no SMEM.
    """
    total = 0
    for row in rows:
        if not row.stageable:
            continue
        if row.promoted and bn % 32 == 0:
            total += bn * 4
        elif row.itemsize == 4 and bn % 128 == 0 and bn >= 64:
            stage_bytes = epi_warps * bn * 4
            if stage_bytes <= 4 * 1024:
                total += stage_bytes
    return total


def tcgen05_partial_output_row_stage_smem_bytes(
    *,
    rows: tuple[Tcgen05RowvecAuxRow, ...],
    bn: int,
    slots: int = 1,
    promote_f32: bool = True,
) -> int:
    """An upper bound on the per-CTA SMEM of the partial-output TMA store's row
    stages for an N tile of ``bn`` across ``slots`` slots: each row-vector
    operand at its own dtype (``store_epilogue``'s ``stage_partial_tma_rowvec``
    stages those its predicated copy covers, promoted or not; boolean masks and
    rows off the 128-bit copy width read behind the full-tile guard instead,
    and the facts count every tcgen05 matmul's rows), plus one 128-byte-aligned
    FP32 promotion buffer per promoted 16-bit row when lookahead prefetching is
    active (``slots >= TCGEN05_ROW_LOOKAHEAD_SLOTS``)."""
    raw = slots * sum(bn * row.itemsize for row in rows)
    promoted = (
        sum(tcgen05_round_up_smem_bytes(bn * 4, 128) for row in rows if row.promoted)
        if promote_f32 and slots >= TCGEN05_ROW_LOOKAHEAD_SLOTS
        else 0
    )
    return raw + promoted


def tcgen05_two_cta_edge_k_tail_seed_overrides() -> dict[str, object]:
    """Return the measured CtaGroup.TWO edge+K-tail seed/fixup knobs."""
    return {
        "tcgen05_ab_stages": TCGEN05_TWO_CTA_EDGE_K_TAIL_AB_STAGES,
        "tcgen05_acc_stages": TCGEN05_TWO_CTA_EDGE_K_TAIL_ACC_STAGES,
        "tcgen05_c_stages": TCGEN05_TWO_CTA_EDGE_K_TAIL_C_STAGES,
        "l2_groupings": [TCGEN05_TWO_CTA_EDGE_K_TAIL_L2_GROUPING],
        "tcgen05_l2_swizzle_size": TCGEN05_TWO_CTA_EDGE_K_TAIL_L2_SWIZZLE_SIZE,
        TCGEN05_ACC_WAIT_PLACEMENT_CONFIG_KEY: (
            TCGEN05_ACC_WAIT_PLACEMENT_BEFORE_SUBTILE_LOOP
        ),
        TCGEN05_C_ACQUIRE_PLACEMENT_CONFIG_KEY: (
            TCGEN05_C_ACQUIRE_PLACEMENT_FIRST_IN_LOOP
        ),
    }


TCGEN05_EPILOGUE_LAYOUT_CONFIG_KEY = "tcgen05_epilogue_layout"
TCGEN05_EPILOGUE_LAYOUT_NORMAL = "normal"
# Diagnostic-only layout split for the role-local TMA-store epilogue.
TCGEN05_EPILOGUE_LAYOUT_SPLIT_FIRST_T2R = "split_first_t2r"
TCGEN05_EPILOGUE_LAYOUT_SPLIT_ACC_T2R_STORE_TAIL = "split_acc_t2r_store_tail"
TCGEN05_EPILOGUE_LAYOUT_MODULE_HELPER_ACC_T2R = "module_helper_acc_t2r"
TCGEN05_EPILOGUE_LAYOUT_MODULE_HELPER_STORE_TAIL = "module_helper_store_tail"
TCGEN05_EPILOGUE_LAYOUTS = (
    TCGEN05_EPILOGUE_LAYOUT_NORMAL,
    TCGEN05_EPILOGUE_LAYOUT_SPLIT_FIRST_T2R,
    TCGEN05_EPILOGUE_LAYOUT_SPLIT_ACC_T2R_STORE_TAIL,
    TCGEN05_EPILOGUE_LAYOUT_MODULE_HELPER_ACC_T2R,
    TCGEN05_EPILOGUE_LAYOUT_MODULE_HELPER_STORE_TAIL,
)
TCGEN05_C_STORE_MODE_CONFIG_KEY = "tcgen05_c_store_mode"
TCGEN05_DIAGNOSTIC_INVALID_OUTPUT_CONFIG_KEY = "tcgen05_diagnostic_invalid_output"
TCGEN05_C_STORE_MODE_NORMAL = "normal"
# Invalid-output diagnostic modes intentionally change correctness. General
# config validation requires the explicit diagnostic-invalid-output opt-in above.
TCGEN05_C_STORE_MODE_SKIP_EPILOGUE_STORE = "skip_epilogue_store"
# Register-direct output store: the epilogue warps write the converted
# accumulator fragments straight to global memory (the SIMT ``CopyR2GOp``
# body) instead of staging them through the C ring for a TMA store.  Exact
# (same conversion, same values); it trades the TMA store's coalescing for a
# shorter per-tile chain (no named barriers, no async-proxy fence, no
# bulk-store drain), which pays off when a CTA's whole epilogue is exposed.
TCGEN05_C_STORE_MODE_DIRECT = "direct"
# Small-grid seeds up to this N tile get a register-direct twin: at 16-bit
# output widths a thread's chunk is at most two 16-byte stores per tile.
TCGEN05_SMALL_GRID_DIRECT_STORE_MAX_BN = 32
# The K tile depth, in bytes, an 8-column tile's K-major B stage needs: CuTe
# refuses an 8-row TMA box of 32-byte K rows (``cute_mma``: "tcgen05 K-major
# B TMA with block_n=8 needs block_k * itemsize >= 64"); the zero-filled
# 8-column tile of a small N searches from it (``search_plan``), and the
# small-grid seeds take 8-wide tiles only at it (``seeds``).
TCGEN05_SMALL_N_MIN_K_BYTES = 64
TCGEN05_C_STORE_MODES = (
    TCGEN05_C_STORE_MODE_NORMAL,
    TCGEN05_C_STORE_MODE_DIRECT,
    TCGEN05_C_STORE_MODE_SKIP_EPILOGUE_STORE,
)
TCGEN05_AUX_LOAD_MODE_CONFIG_KEY = "tcgen05_aux_load_mode"
TCGEN05_AUX_LOAD_MODE_SIMT = "simt"
TCGEN05_AUX_LOAD_MODE_TMA = "tma"
# Exact-shape auxiliary tiles of the epilogue chain (a residual or a gate of
# the output's shape, in any dtype but a boolean mask's) staged per subtile
# through a TMA ring that the epilogue warps fill themselves: warp 0 issues
# the first ``tcgen05_aux_stages`` subtiles' bulk loads before the
# accumulator wait (they land under the tile's MMA) and refills the ring one
# subtile ahead of the reads. Unlike ``tma`` it needs no producer warp or
# scheduler, so the monolithic strategy, the static two-CTA pair and the
# fanout family take it, and the AB ring keeps every stage the SMEM model
# (``pipeline_smem``, ``default_layout_smem_bytes``) proves fits beside the
# aux ring.
TCGEN05_AUX_LOAD_MODE_EPI_TMA = "epi_tma"
TCGEN05_AUX_LOAD_MODES = (
    TCGEN05_AUX_LOAD_MODE_SIMT,
    TCGEN05_AUX_LOAD_MODE_TMA,
    TCGEN05_AUX_LOAD_MODE_EPI_TMA,
)
# Modes that stage exact-shape auxiliary tiles through the per-subtile SMEM
# aux rings (one ring per staged operand, ``tcgen05_aux_stages`` deep).
TCGEN05_AUX_LOAD_MODES_STAGED = (
    TCGEN05_AUX_LOAD_MODE_TMA,
    TCGEN05_AUX_LOAD_MODE_EPI_TMA,
)
# Both staged modes accept row-major TensorMaps. The epilogue also accepts
# a column-major residual on a matching paired aligned-N tile. Both layouts
# need the same TensorMap base and outer-stride alignment.
TCGEN05_AUX_TMA_ILLEGAL_TENSOR_REASON = (
    "requires TMA-legal auxiliary tensors (a 16-byte base, 16-byte outer "
    "strides and contiguous rows, or a matching column-major residual "
    "for the paired aligned-N epilogue)"
)
TCGEN05_SCHED_CONSUMER_WAIT_MODE_CONFIG_KEY = "tcgen05_sched_consumer_wait_mode"
TCGEN05_SCHED_CONSUMER_WAIT_MODE_NORMAL = "normal"
# Diagnostic-only scheduler-broadcast wait topology. Lane 0 waits on the
# sched-pipeline full barrier, then the warp reconverges before all lanes fence
# and read the SMEM mailbox. B200 profiling measured this slower than the
# normal whole-warp wait path; keep it opt-in for scheduler-wait experiments.
TCGEN05_SCHED_CONSUMER_WAIT_MODE_WARP_LEADER = "warp_leader"
TCGEN05_SCHED_CONSUMER_WAIT_MODES = (
    TCGEN05_SCHED_CONSUMER_WAIT_MODE_NORMAL,
    TCGEN05_SCHED_CONSUMER_WAIT_MODE_WARP_LEADER,
)
TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY = "tcgen05_sched_stage_count"
# Depth S of the scheduler warp's work-tile mailbox.  The scheduler warp
# writes the record of its k-th tile into stage k % S and every role
# (TMA-load, MMA, epilogue) reads the stage its own pipeline state names:
#
#     tcgen05_work_tile_smem_tensor = cute.make_tensor(
#         tcgen05_work_tile_smem_ptr, cute.make_layout((4, S), stride=(1, 4)))
#     # scheduler warp, after its CLC query named the next tile
#     tcgen05_sched_pipeline.producer_acquire(tcgen05_sched_pipeline_producer_state)
#     tcgen05_work_tile_smem[cutlass.Int32(0),
#         tcgen05_sched_pipeline_producer_state.index] = tcgen05_clc_cluster_bidx
#     # each role, at the top of its next tile
#     tcgen05_sched_pipeline.consumer_wait(tcgen05_sched_pipeline_consumer_state)
#     virtual_pid = tcgen05_work_tile_smem[cutlass.Int32(2),
#         tcgen05_sched_pipeline_consumer_state.index] + ...
#     tcgen05_sched_pipeline.consumer_release(tcgen05_sched_pipeline_consumer_state)
#
# With one stage, ``producer_acquire`` for tile k+1 waits until the epilogue
# has read tile k's record, i.e. until the epilogue starts tile k; the
# TMA-load warp, which wants tile k+1's record as soon as it has issued tile
# k's loads, waits with it, and the AB ring prefetches about one tile.  A
# short K loop then exposes the load latency of every tile: bf16 384 x
# 512x512x64 (one 64-deep k-block a tile) on 128x64 one-CTA CLC tiles over a
# seven-deep AB ring, GB300, 53.9 / 44.8 / 39.8 us at S = 2 / 4 / 8 against
# 39.2 for the static schedule in the same process (66.0 at S = 1).
TCGEN05_SCHED_STAGE_COUNTS = (1, 2, 4, 8)
# The mailbox depth of the batched CLC search candidates
# (``repair._fix_clc_persistence_search_config``) and seeds
# (``seeds._batched_clc_seed_config``): bf16 384 x 512x512x64 on 256x256 CTA
# pairs over a four-deep AB ring, GB300, of QuACK in one process: S = 1 0.877,
# S = 4 0.984-0.988, S = 8 0.973; 32 x 4096x4096x128 on the same pair over a
# six-deep AB and a four-deep C ring: S = 4 1.006 / 0.994 (burst / sustained),
# S = 8 1.003 / 0.995, the static schedule (two C stages, its search's pick)
# 0.993 / 0.975.
TCGEN05_CLC_SEARCH_SCHED_STAGE_COUNT = 4
# Pacing of the scheduler warp's CLC (``clusterlaunchcontrol.try_cancel``)
# queries.  ``"tile"`` issues the query for the next tile only once the
# leader CTA's TMA-load warp has started the current one: a named barrier the
# TMA-load warp arrives at per tile and the scheduler warp syncs on before
# every query (CUTLASS's CLCThrottlePipeline, Quack's throttle barrier).
# ``"eager"`` issues it as soon as a scheduler-pipeline stage frees.  With a
# two-stage scheduler pipeline eager pacing lets every resident cluster fire
# its second query within ~1 us of launch; under that burst ``try_cancel``
# answers "no pending cluster" to a third of the clusters while tiles are
# still pending (quack/AI/clc_spurious_invalid_investigation.md), those
# clusters retire after two tiles and others run four: the grouped_gemm s2
# row union (216 pair tiles on 74 resident pairs) took 19.2 us instead of the
# balanced 15.6 us in two of three calls.
TCGEN05_CLC_QUERY_PACING_CONFIG_KEY = "tcgen05_clc_query_pacing"
TCGEN05_CLC_QUERY_PACING_TILE = "tile"
TCGEN05_CLC_QUERY_PACING_EAGER = "eager"
TCGEN05_CLC_QUERY_PACINGS = (
    TCGEN05_CLC_QUERY_PACING_TILE,
    TCGEN05_CLC_QUERY_PACING_EAGER,
)
TCGEN05_CUBIN_LINEINFO_CONFIG_KEY = "tcgen05_cubin_lineinfo"
TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY = "tcgen05_tvm_ffi_launch"

# Per-config knob for the C-input warp's auxiliary-tensor SMEM-ring pipeline
# stage count. Exposed as an autotune knob for ablation. Cycle-10 ablation
# (``cute_plan.md`` §6 Target 8) measured the 3-stage variant ~2% slower
# than the 2-stage default on T8, so the default 2 stays the autotuner's
# measured optimum; the knob remains in the search surface so future
# targets can re-explore. The arena model admits three stages only where
# the AB ring leaves room; the narrow CLC seed's samples, beside a 256-deep
# pair ring, take two (``repair._take_two_stage_aux_ring``). The autotune gate
# (``aux_stages_autotune_fragments`` in ``tcgen05_config/surface.py``)
# searches the knob only for the ``_aux_tma_edge_search_enabled`` family so
# other paths stay byte-identical at the default; elsewhere it only encodes a
# compiler seed's other depth (search-only; the ``epi_tma`` default's or
# short-K batched CLC ``tma`` seed's deeper ring).
# (Cycle 46 widened ``_aux_tma_search_enabled`` to also admit
# the full-tile cluster_m=2 family, but this stage-count knob remains scoped
# to the edge gate because its choices were measured only on the T8/CLC
# edge rows.)
TCGEN05_AUX_STAGES_CONFIG_KEY = "tcgen05_aux_stages"
TCGEN05_AUX_STAGE_COUNT_DEFAULT = 2
TCGEN05_AUX_STAGE_COUNT_CHOICES = (2, 3)
# The epilogue-issued ring (``tcgen05_aux_load_mode="epi_tma"``) may also
# hold a whole four-subtile per-CTA tile ahead of the accumulator wait; its
# SMEM model (``tcgen05_config.smem.epi_tma_ab_stage_limit``) prices the depth.
TCGEN05_EPI_TMA_AUX_STAGE_COUNT_CHOICES = (2, 3, 4)
TCGEN05_AUX_STAGE_COUNT_VALIDATION_CHOICES = tuple(
    dict.fromkeys(
        (*TCGEN05_AUX_STAGE_COUNT_CHOICES, *TCGEN05_EPI_TMA_AUX_STAGE_COUNT_CHOICES)
    )
)

# Cycle 15 hypothesis 2 (``cute_plan.md`` §6 Target 8): per-config
# knob for the consumer-warp ``setmaxregister_increase`` ceiling. The
# default (256) preserves cycle-14 baseline emission; lower values
# cap the per-thread register budget that the consumer warps request,
# which forces ``ptxas`` to spill rather than reserve at the full
# 255-reg peak. The cycle-13 Deep Replan ranking flagged this as the
# most direct lever after H1 (rmem-allocation fold) was falsified in
# cycle 14 (NCU reg count stayed at 255). Surface: the call site is
# ``cute_mma.py`` ``_emit_mma_pipeline`` consumer branch; the
# autotune gate (``consumer_regs_autotune_fragments`` in
# ``tcgen05_config/surface.py``) admits the knob only for the
# ``_aux_tma_edge_search_enabled`` family (mirroring the aux_stages
# gate) so other paths stay byte-identical at the 256 default. (Cycle
# 46 widened ``_aux_tma_search_enabled`` to also admit the full-tile
# cluster_m=2 family, but this register-cap knob stays scoped to the
# edge gate because its choices were measured only on the T8/CLC edge
# rows.) The choices include 256 so the default-with-knob configuration
# matches the default-without-knob emission byte-for-byte.
TCGEN05_CONSUMER_REGS_CONFIG_KEY = "tcgen05_consumer_regs"
TCGEN05_CONSUMER_REGS_DEFAULT = 256
TCGEN05_GROUPED_CONSUMER_REGS_DEFAULT = 240
TCGEN05_CONSUMER_REGS_CHOICES = (224, 232, 240, 256)

# Independent single-CTA grouped worklists can use ptxas's static register
# allocation instead of reserving a separate producer/consumer warpgroup budget.
# Keep the existing reallocation by default; the static alternative changes no
# MMA, pipeline, or memory ownership and remains subject to compiled resources.
TCGEN05_WARP_REGISTER_REALLOCATION_CONFIG_KEY = "tcgen05_warp_register_reallocation"

# Stage tuples that the TVM-FFI flat-role seed accepts, keyed by ``bk``. The
# general FFI seed eligibility (``tcgen05_config/seeds.py``) and the FFI
# AB-stage repair (``tcgen05_config/repair.py``) consume this table via
# ``tcgen05_direct_entry_stage_tuple_allowed``. ``bk=64`` admits the shallow
# ``(3, 2)`` and the deep ``(6, 2)`` / ``(6, 4)`` A/B pipelines; ``bk=128``
# admits the ``(3, 2)`` pipeline. The admission is otherwise structural (any
# CtaGroup.TWO ``bm=bn=256`` shape) — these stage tuples are the only
# per-``bk`` constraint.
TCGEN05_DIRECT_ENTRY_STAGE_TUPLES_BY_BK: dict[int, tuple[tuple[int, int], ...]] = {
    64: ((3, 2), (6, 2), (6, 4)),
    128: ((3, 2),),
}


def tcgen05_direct_entry_stage_tuple_allowed(
    *, bk: int, ab_stage_count: int, c_stage_count: int
) -> bool:
    """Return True iff ``(ab_stage_count, c_stage_count)`` is admitted for ``bk``."""
    return (
        ab_stage_count,
        c_stage_count,
    ) in TCGEN05_DIRECT_ENTRY_STAGE_TUPLES_BY_BK.get(bk, ())


# Diagnostic-only G4 admission proof. This key lets tests exercise the
# smallest larger-BN tcgen05 codegen candidate without broadening production
# selector/search defaults.
TCGEN05_LARGE_BN_PROOF_CONFIG_KEY = "tcgen05_large_bn_proof"
# Diagnostic Target1 topology probe: keep role predicates warp-based while
# deriving logical MMA coordinates from flat threadIdx.x / warp / lane values.
TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY = "tcgen05_flat_role_coordinates"
# Grouped persistent scheduler/codegen mode for rank3 RHS grouped GEMM.
# Codegen owns the narrow envelope check before admitting generated kernels.
TCGEN05_GROUPED_MODE_CONFIG_KEY = "tcgen05_grouped_mode"
TCGEN05_GROUPED_FULL_COVERAGE_CONFIG_KEY = "tcgen05_grouped_full_coverage"
TCGEN05_GROUPED_FULL_COVERAGE_OFF = "off"
TCGEN05_GROUPED_FULL_COVERAGE_DENSE = "fixed_tma_dense"
TCGEN05_GROUPED_FULL_COVERAGE_DENSE_LOCAL = "fixed_tma_dense_local"
TCGEN05_GROUPED_FULL_COVERAGE_MODES = (
    TCGEN05_GROUPED_FULL_COVERAGE_OFF,
    TCGEN05_GROUPED_FULL_COVERAGE_DENSE,
    TCGEN05_GROUPED_FULL_COVERAGE_DENSE_LOCAL,
)
TCGEN05_GROUPED_MODE_STATIC = "static"
TCGEN05_GROUPED_MODE_DYNAMIC = "dynamic"
TCGEN05_GROUPED_MODE_DIRECT = "direct"
TCGEN05_GROUPED_MODE_WORKLIST_NM = "worklist_nm"
TCGEN05_GROUPED_MODES = (
    TCGEN05_GROUPED_MODE_STATIC,
    TCGEN05_GROUPED_MODE_DYNAMIC,
    TCGEN05_GROUPED_MODE_DIRECT,
    TCGEN05_GROUPED_MODE_WORKLIST_NM,
)
TCGEN05_GROUPED_DYNAMIC_MODES = (
    TCGEN05_GROUPED_MODE_DYNAMIC,
    TCGEN05_GROUPED_MODE_DIRECT,
    TCGEN05_GROUPED_MODE_WORKLIST_NM,
)
TCGEN05_GROUPED_STATIC_BLOCK_K_CHOICES = (16, 32, 64, 128)
TCGEN05_GROUPED_STATIC_COMMON_K_BLOCK_PAIRS = (
    (16, 16),
    (32, 32),
    (64, 64),
    (96, 32),
    (160, 32),
    (192, 64),
)
TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY = "tcgen05_grouped_static_reserved_sms"
TCGEN05_GROUPED_STATIC_RESERVED_SMS_SEARCH_CHOICES = (0, 2, 3, 4, 5, 8, 16)
TCGEN05_GROUPED_STATIC_RESERVED_SMS_MAX = 1024
# Exact per-group M/N/K values embedded by an AOT specialization.  The runtime
# validates these values against the scheduler metadata before launch; codegen
# can then replace the generic warp-wide group search with constant branches.
TCGEN05_GROUPED_STATIC_PROBLEM_SIGNATURE_CONFIG_KEY = (
    "tcgen05_grouped_static_problem_signature"
)
# The specialized scheduler emits one constant branch per group in each
# warp-specialized role. Larger signatures use the generic scheduler to bound
# generated source and compile time.
TCGEN05_GROUPED_STATIC_SPECIALIZATION_MAX_GROUPS = 8
# Direct pointer/stride metadata for grouped dynamic TensorMap updates. This
# keeps A/B/D payload tensors in place and only passes small per-group metadata
# tensors to generated tcgen05 code.
TCGEN05_GROUPED_EXTERNAL_DIRECT_POINTERS_CONFIG_KEY = (
    "tcgen05_grouped_external_direct_pointers"
)
TCGEN05_GROUPED_EXTERNAL_DIRECT_STRIDES_CONFIG_KEY = (
    "tcgen05_grouped_external_direct_strides"
)
# Validated source-row tiles for compact N,M worklist schedules.  The selected
# tile is carried explicitly by the schedule plan; it is independent of the
# CTA K tile and must not leak into general grouped-GEMM tiling decisions.
TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY = (
    "tcgen05_grouped_worklist_source_m_tile"
)
# The physical UMMA M dimension is the logical output-column tile in N,M
# orientation. None retains the established CTA-group-dependent geometry.
TCGEN05_GROUPED_WORKLIST_MMA_M_CONFIG_KEY = "tcgen05_grouped_worklist_mma_m"
TCGEN05_GROUPED_WORKLIST_MMA_N_CONFIG_KEY = "tcgen05_grouped_worklist_mma_n"
# The per-region pipeline depths of a materialized-fission chain (one entry
# per tcgen05 region; see ``TCGEN05_REGION_PID_TYPES_CONFIG_KEY``).
TCGEN05_REGION_AB_STAGES_CONFIG_KEY = "tcgen05_region_ab_stages"
TCGEN05_REGION_C_STAGES_CONFIG_KEY = "tcgen05_region_c_stages"
# Each GEMM launch's K splits (``tcgen05_split_k`` per region, one entry per
# launch, 1 for an unsplit one): the persistent scheduler's (tile, split)
# units of that launch, alone or in the merged launch of independent roots.
TCGEN05_REGION_SPLIT_K_CONFIG_KEY = "tcgen05_region_split_k"
TCGEN05_GROUPED_WORKLIST_MMA_M_CHOICES = (None, 64, 128, 256)
TCGEN05_GROUPED_A_PRODUCER_CONFIG_KEY = "tcgen05_grouped_a_producer"
TCGEN05_GROUPED_A_PRODUCER_CPASYNC = "cpasync"
TCGEN05_GROUPED_A_PRODUCER_GATHER4 = "gather4"
TCGEN05_GROUPED_A_PRODUCER_LDST = "ldst"
TCGEN05_GROUPED_A_PRODUCER_MODES: tuple[str | None, ...] = (
    None,
    TCGEN05_GROUPED_A_PRODUCER_CPASYNC,
    TCGEN05_GROUPED_A_PRODUCER_GATHER4,
    TCGEN05_GROUPED_A_PRODUCER_LDST,
)
TCGEN05_GROUPED_A_WARPS_CONFIG_KEY = "tcgen05_grouped_a_warps"
TCGEN05_GROUPED_A_WARP_CHOICES: tuple[int, ...] = (0, 4, 8, 16)
# Named barrier ID synchronizing the grouped A-producer warpgroup before
# cooperative N-cluster SMEM->DSMEM bulk copy. Mutually exclusive with the
# CLC query throttle barrier (ID 5 in cute_mma.py): cooperative LDST
# prologues use the static persistent scheduler, never CLC pacing.
TCGEN05_GROUPED_COOP_BARRIER_ID = 5
# Independent AB staging may combine two pure logical K64 iterations. The
# registered logical block and its caller-declared search ceiling stay intact.
TCGEN05_GROUPED_AB_TILE_K_CONFIG_KEY = "tcgen05_grouped_ab_tile_k"
TCGEN05_GROUPED_D_SHIFT_CONFIG_KEY = "tcgen05_grouped_d_shift"
TCGEN05_GROUPED_BALANCED_WORKERS_CONFIG_KEY = "tcgen05_grouped_balanced_workers"
# The existing opt-in selects a validated paired width recipe from the
# configured physical source M tile. Absence/False keeps the native path.
TCGEN05_GROUPED_PREFIX_ADAPTIVE_N_CONFIG_KEY = "tcgen05_grouped_prefix_adaptive_n"
TCGEN05_GROUPED_FULL_ALLOCATION_A_CONFIG_KEY = "tcgen05_grouped_full_allocation_a"
# Reviewed runtime-variable-M profiles may opt into the host-expanded direct
# tile table.  Absence or explicit ``False`` retains the established
# scheduler-warp/SMEM-mailbox path, so profiles can choose between the two
# generic schedulers without specializing on the runtime M vector.
TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY = "tcgen05_grouped_runtime_direct"
# CUDA exposes grid.z as an unsigned 16-bit launch dimension. Runtime-direct
# CLC emits one exact tile record per cluster into that dimension.
TCGEN05_GROUPED_RUNTIME_DIRECT_CLC_MAX_CLUSTERS = (1 << 16) - 1
# Compact source rows avoid padding small-M experts to the historical 224-row
# default while retaining the 32-row granularity of the validated store wave.
TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE = 32
# 64-row tile: used by 1-CTA M,N decode worklists (mma_m=64, mma_n in (128, 256))
# and, in N,M orientation, by the proved dense-local source64 profile.
TCGEN05_GROUPED_WORKLIST_WIDE_SOURCE_M_TILE = 64
TCGEN05_GROUPED_WORKLIST_MEDIUM_SOURCE_M_TILE = 128
TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT = 224
TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE = 256
TCGEN05_GROUPED_WORKLIST_BLOCK_K_CHOICES = (64, 128)
# An M,N worklist issues the packed rows as the physical MMA M tile and its
# own N width; the N,M tiles (32, 224) are not M,N row tiles.
TCGEN05_GROUPED_MN_WORKLIST_SOURCE_M_TILE_CHOICES = (
    TCGEN05_GROUPED_WORKLIST_WIDE_SOURCE_M_TILE,
    TCGEN05_GROUPED_WORKLIST_MEDIUM_SOURCE_M_TILE,
    TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE,
)
TCGEN05_GROUPED_MN_WORKLIST_MMA_N_CHOICES = (128, 192, 224, 256, 512)


# The schema bound of a worklist's AB ring in either orientation. The ring a
# device runs is bounded by the worklist's exact per-CTA footprint
# (``tcgen05_grouped_worklist_smem_bytes``), checked at normalization when
# the target is known and again at codegen.
TCGEN05_GROUPED_WORKLIST_MAX_AB_STAGES = 32
# The deepest N,M ring of a worklist whose root loop holds a statement of the
# kernel's own beside the contraction: the depth every N,M ring was bounded
# by before the footprint bounded it. The collective path runs such a
# statement once a thread, and no proof of the worklist looks at it, so the
# worklist beside one keeps the rings it had.
TCGEN05_GROUPED_WORKLIST_NM_BESIDE_MAX_AB_STAGES = 7
TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CHOICES = (
    TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE,
    TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT,
    TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE,
)
# The compute capabilities that the grouped worklist heuristic seeds
# (``CuteTcgen05GroupedWorklistHeuristic``): both Blackwell datacenter ones.
TCGEN05_GROUPED_SUPPORTED_CAPABILITIES = frozenset({"sm100", "sm103"})
TCGEN05_GROUPED_WORKLIST_ONE_CTA_SOURCE_M_TILE_CHOICES = (
    8,
    16,
    TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE,
    TCGEN05_GROUPED_WORKLIST_WIDE_SOURCE_M_TILE,
    TCGEN05_GROUPED_WORKLIST_MEDIUM_SOURCE_M_TILE,
)
TCGEN05_GROUPED_WORKLIST_TWO_CTA_SOURCE_M_TILE_CHOICES = (
    *TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CHOICES,
    TCGEN05_GROUPED_WORKLIST_MEDIUM_SOURCE_M_TILE,
)
TCGEN05_GROUPED_WORKLIST_DEVICE_SOURCE_M_TILE_CHOICES = (
    8,
    16,
    *TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CHOICES,
    TCGEN05_GROUPED_WORKLIST_WIDE_SOURCE_M_TILE,
    TCGEN05_GROUPED_WORKLIST_MEDIUM_SOURCE_M_TILE,
)
TCGEN05_GROUPED_WORKLIST_MMA_N_CHOICES = (
    TCGEN05_GROUPED_WORKLIST_TWO_CTA_SOURCE_M_TILE_CHOICES
)
TCGEN05_GROUPED_WORKLIST_MMA_M_TILE = 256
TCGEN05_GROUPED_WORKLIST_STORE_SHAPE = (128, 32, 32)


def tcgen05_grouped_worklist_store_shape(
    mma_m: int, mma_n: int
) -> tuple[int, int, int]:
    """Epilogue tile and store box for one physical MMA.

    The physical N dimension is routed rows. Small N tiles must keep their
    actual routed extent through TMEM loads, C staging and the TMA store box.
    """
    return (
        min(mma_m, TCGEN05_GROUPED_WORKLIST_STORE_SHAPE[0]),
        min(mma_n, TCGEN05_GROUPED_WORKLIST_STORE_SHAPE[1]),
        min(mma_n, TCGEN05_GROUPED_WORKLIST_STORE_SHAPE[2]),
    )


# The grouped scheduler mailbox reserves slots for CTA M/N, validity,
# metadata/group indices, problem M/N/K, and the packed-output row start.
# Generated consumers determine which non-validity slots are published.
TCGEN05_GROUPED_WORKLIST_MAILBOX_FIELD_COUNT = 9


# Runtime-direct N,M scheduling expands one row per logical output tile on the
# host. It deliberately contains no validity sentinel: the runtime
# ``total_clusters`` scalar bounds every role-local loop. This shared enum is
# the schema contract between the host table builder and generated device loads.
class Tcgen05GroupedRuntimeTileField(IntEnum):
    CTA_M = 0
    CTA_N = 1
    METADATA_IDX = 2
    GROUP_IDX = 3
    PROBLEM_M = 4
    PROBLEM_N = 5
    PROBLEM_K = 6
    GLOBAL_M_START = 7
    VALID_M = 8
    STORE_M = 9


TCGEN05_GROUPED_RUNTIME_TILE_FIELD_COUNT = len(Tcgen05GroupedRuntimeTileField)


TCGEN05_LARGE_BN_PROOF_PROBLEM_SHAPE = (64, 512, 16)
TCGEN05_LARGE_BN_PROOF_BLOCK_SIZES = (64, 512, 16)
TCGEN05_LARGE_BN_PROOF_CLUSTER_M = 1
TCGEN05_LARGE_BN_PROOF_PID_TYPE = "flat"
TCGEN05_LARGE_BN_PROOF_STAGE_CONFIGS = (
    ("tcgen05_ab_stages", 2),
    ("tcgen05_acc_stages", 1),
    ("tcgen05_c_stages", 2),
)

# CtaGroup.ONE tcgen05 MMA covers 64/128 M tiles; 256 M tiles are validated only
# after projecting onto the CtaGroup.TWO path.
TCGEN05_ONE_CTA_MIN_BLOCK_M = 64
TCGEN05_ONE_CTA_MAX_BLOCK_M = 128


def tcgen05_grouped_worklist_block_sizes(
    block_k: int,
    *,
    block_m: int = TCGEN05_TWO_CTA_BLOCK_M,
    block_n: int = 128,
) -> list[int]:
    """The block sizes of a grouped N,M worklist config: the DSL carrier tile
    that every such config keeps
    (:func:`resolve_tcgen05_grouped_worklist_mma_shape`), and its K block.

    The seed heuristics build each worklist config from it, and the grouped
    worklist's plan reads a branch that block sizes decide under it."""
    return [block_m, block_n, block_k]


def resolve_tcgen05_grouped_worklist_mma_shape(
    *,
    cluster_m: object,
    block_k: object,
    source_m_tile: object,
    mma_m: object | None = None,
) -> tuple[int, int] | None:
    """Resolve the physical ``(M, N)`` UMMA tile for a worklist profile.

    The public DSL tile remains 256x128 for every grouped N,M worklist.  The
    physical collective is instead 256x``source_m_tile`` for CtaGroup.TWO, or
    M128x8/16/32/128, M64x32, or the BK128-only M128x64 CtaGroup.ONE profile.
    Keep this shared by MMA selection, codegen, and SMEM validation so logical
    tile dimensions do not leak into physical resource accounting.
    """
    if (
        type(cluster_m) is not int
        or type(block_k) is not int
        or type(source_m_tile) is not int
        or block_k not in TCGEN05_GROUPED_WORKLIST_BLOCK_K_CHOICES
        or source_m_tile not in TCGEN05_GROUPED_WORKLIST_DEVICE_SOURCE_M_TILE_CHOICES
    ):
        return None
    if cluster_m == 1:
        if source_m_tile not in TCGEN05_GROUPED_WORKLIST_ONE_CTA_SOURCE_M_TILE_CHOICES:
            return None
        if (
            source_m_tile == TCGEN05_GROUPED_WORKLIST_WIDE_SOURCE_M_TILE
            and block_k != 128
        ):
            return None
        if mma_m is None:
            mma_m = TCGEN05_ONE_CTA_MAX_BLOCK_M
        if type(mma_m) is not int or mma_m not in (64, 128):
            return None
        if (
            mma_m == 64
            and source_m_tile != TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE
        ):
            return None
        return mma_m, source_m_tile
    if (
        cluster_m == 2
        and source_m_tile in TCGEN05_GROUPED_WORKLIST_TWO_CTA_SOURCE_M_TILE_CHOICES
        and (mma_m is None or mma_m == TCGEN05_GROUPED_WORKLIST_MMA_M_TILE)
    ):
        return TCGEN05_GROUPED_WORKLIST_MMA_M_TILE, source_m_tile
    return None


class Tcgen05GroupedWorklistMmaProfile(NamedTuple):
    cluster_m: int
    source_m_tile: int
    mma_m: int
    mma_n: int


def resolve_tcgen05_grouped_worklist_mma_profile(
    config: Mapping[str, object],
    *,
    block_k: object,
) -> Tcgen05GroupedWorklistMmaProfile | None:
    """Resolve one normalized worklist config to its physical MMA profile."""
    if config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) != TCGEN05_GROUPED_MODE_WORKLIST_NM:
        return None
    if config.get("tcgen05_grouped_worklist_orientation", "nm") == "mn":
        source_m = config.get(TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY, 128)
        mma_n = config.get(TCGEN05_GROUPED_WORKLIST_MMA_N_CONFIG_KEY, 256)
        cluster_m = config.get("tcgen05_cluster_m", 1)
        cluster_n = config.get("tcgen05_cluster_n", 1)
        if (
            type(source_m) is int
            and source_m in TCGEN05_GROUPED_MN_WORKLIST_SOURCE_M_TILE_CHOICES
            and type(mma_n) is int
            and mma_n in TCGEN05_GROUPED_MN_WORKLIST_MMA_N_CHOICES
            and (
                (
                    cluster_m == 2
                    and cluster_n in (1, 2)
                    and source_m
                    in (
                        TCGEN05_GROUPED_WORKLIST_MEDIUM_SOURCE_M_TILE,
                        TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE,
                    )
                    and (
                        mma_n != 512
                        or (
                            source_m == TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE
                            and block_k == 64
                        )
                    )
                )
                or (
                    cluster_m == 1
                    and cluster_n == 1
                    and source_m
                    in (
                        TCGEN05_GROUPED_WORKLIST_WIDE_SOURCE_M_TILE,
                        TCGEN05_GROUPED_WORKLIST_MEDIUM_SOURCE_M_TILE,
                    )
                    and mma_n in (128, 256)
                )
            )
            and block_k in (64, 128)
            and config.get(TCGEN05_GROUPED_WORKLIST_MMA_M_CONFIG_KEY)
            in (None, source_m)
        ):
            assert type(cluster_m) is int
            return Tcgen05GroupedWorklistMmaProfile(
                cluster_m, source_m, source_m, mma_n
            )
        return None
    cluster_m = config.get("tcgen05_cluster_m", 1)
    source_m_tile = config.get(
        TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY,
        TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT,
    )
    shape = resolve_tcgen05_grouped_worklist_mma_shape(
        cluster_m=cluster_m,
        block_k=block_k,
        source_m_tile=source_m_tile,
        mma_m=config.get(TCGEN05_GROUPED_WORKLIST_MMA_M_CONFIG_KEY),
    )
    if shape is None:
        return None
    assert type(cluster_m) is int and type(source_m_tile) is int
    return Tcgen05GroupedWorklistMmaProfile(
        cluster_m,
        source_m_tile,
        *shape,
    )


def tcgen05_smem_layout_bytes(arrays: Sequence[tuple[int, int]]) -> int:
    """The shared memory of a CTA whose kernel allocates ``arrays``, each of ``(bytes,
    alignment)``, in this order. The PTX declares the last one first, and ptxas lays
    them out as they are declared."""
    offset = 0
    for size, alignment in reversed(arrays):
        offset = tcgen05_round_up_smem_bytes(offset, alignment) + size
    return offset


def tcgen05_grouped_worklist_epilogue_shape(
    *,
    bm: int,
    bn: int,
    cluster_m: int,
    output_dtype_bytes: int,
    orientation: str = "nm",
    explicit_shape: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Resolve the same epilogue dimensions as the device and D wrapper.

    N,M worklists keep their established explicit store tile. M,N worklists
    use the CuTe helper, including its divisibility and TWO/M128 permutation
    rules. Its pure-Python sizing entry point needs neither MLIR nor CUDA.
    """
    if explicit_shape is not None:
        return explicit_shape
    if orientation == "nm":
        return tcgen05_grouped_worklist_store_shape(bm, bn)[:2]
    assert orientation == "mn" and cluster_m in (1, 2)
    # Wide-N (bn=512) pairs two 256-col UMMA subtiles, each drained through a
    # 256-col epilogue tile.
    eff_bn = 256 if bn == 512 else bn
    if not (cluster_m == 2 and bm == 128):
        return tcgen05_default_epilogue_tile_size(
            bm,
            eff_bn,
            elem_width_d=output_dtype_bytes * 8,
            elem_width_c=output_dtype_bytes * 8,
        )
    # CuTe remains a lazy dependency for the backend-neutral config schema.
    from cutlass.utils.blackwell_helpers import compute_epilogue_tile_size

    return compute_epilogue_tile_size(
        bm // 2,
        bn,
        True,
        output_dtype_bytes * 8,
        None,
        False,
        False,
    )


# What the store of a grouped worklist keeps in shared memory
# (``tcgen05_grouped_worklist_smem_bytes``): the TMA store's output ring and
# mutable output TensorMap; the one staged epilogue subtile of placed rows
# (``grouped_row_placement``); nothing, where the epilogue lanes store a
# program of the accumulator from their registers (``worklist_program``);
# or, of such a program that stores into rows of a flat buffer, the source's
# first row of every group, eight bytes a group beside the schedule's own
# start (``worklist_program_store``).
TCGEN05_GROUPED_OUTPUT_RING = "ring"
TCGEN05_GROUPED_OUTPUT_STAGED_SUBTILE = "subtile"
TCGEN05_GROUPED_OUTPUT_REGISTERS = "registers"
TCGEN05_GROUPED_OUTPUT_SOURCE_ROWS = "source_rows"
TCGEN05_GROUPED_OUTPUT_STAGINGS = (
    TCGEN05_GROUPED_OUTPUT_RING,
    TCGEN05_GROUPED_OUTPUT_STAGED_SUBTILE,
    TCGEN05_GROUPED_OUTPUT_REGISTERS,
    TCGEN05_GROUPED_OUTPUT_SOURCE_ROWS,
)
# A placed worklist is seeded panels with mixed rows
# (``grouped_panel_raster.GROUPED_MIXED_ROWS_KEY``) where its groups average
# this many 256-row tiles or more: below that a launch's window of tiles
# spans the rows of both destinations in any order.
TCGEN05_GROUPED_MIXED_ROWS_SEED_ROW_TILES = 8
# A worklist program of this many math library calls an output
# (``program_library_calls``) is expensive: one pass of four epilogue warps
# over a tile then outlasts the tile's matmul, which the role-local protocol
# lets run one tile ahead of them at most, and the worklist's seeds offer a
# second group of epilogue warps (``tcgen05_epi_warp_groups``). A lane runs
# an output's chain one instruction behind the other, so the calls set the
# pass. On a GB300, over a 256x224 tile of a BF16 contraction 3,072 deep (15
# us of matmul), a gate of one ``exp`` and a reciprocal takes four warps
# about 3 us, and a gate of two ``tanh`` and a division about 18. Two groups
# took a two-rank call of 24,576 rows around that worklist from 1,042 to 940
# us under the second gate (9.8%) and from 957 to 948 under the first (0.9%).
TCGEN05_WORKLIST_PROGRAM_EXPENSIVE_LIBRARY_CALLS = 2

# How the epilogue lanes of a worklist program walk the subtiles of a tile
# (``tcgen05_worklist_program_subtiles``).  ``"unrolled"`` writes the program
# out once for every subtile a lane walks (for every round, where several
# warp groups share them): no loop index and no branch, and code that grows
# with the tile.  ``"looped"`` writes it once, inside a loop over the
# subtiles.  A kernel keeps the code of its warps near them while it is
# small; on a GB300 that ends at about 8,000 instructions (128 KB), and past
# it the lanes of every tile wait for their own instructions.  Kernels alone
# on a device at 24,576 rows of 3,072 columns (kernel microseconds, unrolled
# and looped; the instructions of the whole unrolled kernel): a gate of one
# exponential over 224 columns, 5,617, 596 and 594; a gate of two ``tanh``,
# 8,353, 677 to 713 and 631.  Two longer and one shorter lane program of
# the same walk, measured the same way (programs that also read a saved
# tile, which these worklists do not take): 4,060 instructions, 520 and
# 550; 10,484, 1,207 and 626; 12,980, 1,505 and 822.
# A config names either form; one that names none takes the loop where
# the lanes' unrolled code is estimated above
# ``TCGEN05_WORKLIST_PROGRAM_UNROLLED_INSTRUCTIONS``
# (``tcgen05_worklist_program_looped``).
TCGEN05_WORKLIST_PROGRAM_SUBTILES_CONFIG_KEY = "tcgen05_worklist_program_subtiles"
TCGEN05_WORKLIST_PROGRAM_SUBTILES_UNROLLED = "unrolled"
TCGEN05_WORKLIST_PROGRAM_SUBTILES_LOOPED = "looped"
TCGEN05_WORKLIST_PROGRAM_SUBTILES_CHOICES = (
    None,
    TCGEN05_WORKLIST_PROGRAM_SUBTILES_UNROLLED,
    TCGEN05_WORKLIST_PROGRAM_SUBTILES_LOOPED,
)
# What the estimate charges an output of a program
# (``worklist_program.program_instructions``): a math library call (its range
# reduction, polynomial and fixups: an exponential is 9 instructions, a
# ``tanh`` about 20), a division (the reciprocal's refinement and its
# slow-path test) and any other node with a floating-point value (a
# multiply, a clamp, a cast, and equally a view or a literal, which emit
# nothing of their own).  It runs about half again above the assembler's
# count.
#
# The programs measured below are the gates of a caller of these worklists,
# kernels outside this repository: a gate of one exponential (SwiGLU,
# estimated at 57 an output), its clamped form (65), a gate of two ``tanh``
# (SiTU, 92).  The
# test module writes the same activations with other operators
# (``helion._testing.cute_epilogue.gate``), which the estimate counts: its
# SwiGLU is 57 too, its clamped form 73 and its SiTU 100
# (``test_cute_worklist_program``).
TCGEN05_WORKLIST_PROGRAM_LIBRARY_CALL_INSTRUCTIONS = 15
TCGEN05_WORKLIST_PROGRAM_DIVISION_INSTRUCTIONS = 12
TCGEN05_WORKLIST_PROGRAM_OPERATOR_INSTRUCTIONS = 2
# The estimated instructions of a lane's unrolled program over one tile past
# which a config that names no form loops.  Over the 112 outputs a lane has
# of a 256x224 tile of paired columns, saving both operands beside the gate:
# the gate of one exponential is estimated at 6,384 (measured level in both
# forms), its clamped form at 7,280, the gate of two ``tanh`` at 10,304 (7
# to 12% faster looped).  Over the 256 outputs of a 256x256 tile, the
# programs of the note above that read a saved tile: 6,144 (5% faster
# unrolled) and 26,624 (twice as fast looped).  Two warp groups walk four of
# the seven subtiles a round, which takes the second gate back below the
# threshold.
TCGEN05_WORKLIST_PROGRAM_UNROLLED_INSTRUCTIONS = 8000
# A program whose output is estimated to pay this many instructions has its
# forms seeded (``_tcgen05_grouped_program_seeds``): its lanes pass the
# threshold on some tiles and warp groups and not on others, and the search
# then measures the forms instead of trusting the estimate.  SiTU's gate
# (92) is; SwiGLU's gate (57) and its clamped form (65) keep their seeds.
# The seeds on two warp groups name both forms;
# a seed on one group names the loop alone, because one group walks every
# subtile of its tile and its unrolled form won nowhere it was measured from
# this size on (the kernels above).  The gate of two ``tanh`` at 256x224 as a
# kernel alone on a GB300, microseconds a launch at 24,576 and at 2,048 rows:
# one group unrolled 640.6 and 75.0, one group looped 607.0 and 70.3, two
# groups unrolled 605.9 and 70.0, two groups looped 603.4 and 69.1.
TCGEN05_WORKLIST_PROGRAM_BOTH_FORMS_INSTRUCTIONS = 80


def tcgen05_worklist_program_looped(
    form: object, *, instructions: int, outputs: int, copies: int
) -> bool:
    """Whether the lanes of a worklist program loop over their subtiles.

    ``form`` is the config's ``tcgen05_worklist_program_subtiles``; where it
    names none, the lanes loop when their unrolled code is estimated above
    ``TCGEN05_WORKLIST_PROGRAM_UNROLLED_INSTRUCTIONS``: ``instructions`` an
    output (``program_instructions``), ``outputs`` of a lane a subtile and
    ``copies`` of a subtile's code (the subtiles a lane walks: all of a CTA's
    with one warp group, a round's share with several).
    """
    if form is not None:
        return form == TCGEN05_WORKLIST_PROGRAM_SUBTILES_LOOPED
    return (
        instructions * outputs * copies > TCGEN05_WORKLIST_PROGRAM_UNROLLED_INSTRUCTIONS
    )


def tcgen05_grouped_mn_seed_smem_bytes(
    *,
    groups: int,
    row_tile: int,
    column_tile: int,
    dtype_bytes: int,
    output_dtype_bytes: int,
    ab_stages: int = 2,
    c_stages: int = 2,
    immutable: bool = False,
    output_staging: str = TCGEN05_GROUPED_OUTPUT_RING,
) -> int:
    """The shared memory a CTA of an M,N worklist seed allocates: a device
    worklist of ``groups`` on the CTA pair, K tiles of 64.  The worklist
    heuristic prices its M,N seeds with it, and so does a proof that asks
    ahead of the heuristic whether a tile gets one
    (``tcgen05_grouped_mn_tile_unseeded``)."""
    return tcgen05_grouped_worklist_smem_bytes(
        group_count=groups,
        device_split_sizes=True,
        sched_stage_count=1,
        bm=row_tile,
        bn=column_tile,
        bk=64,
        dtype_bytes=dtype_bytes,
        output_dtype_bytes=output_dtype_bytes,
        ab_stages=ab_stages,
        acc_stages=2,
        c_stages=c_stages,
        cluster_m=2,
        orientation="mn",
        immutable_ab_tensormaps=immutable,
        immutable_d_tensormap=immutable,
        output_staging=output_staging,
    )


def tcgen05_grouped_mn_bind_unseeded(
    *,
    groups: int,
    n: int,
    k: int,
    b_major: str,
    dtype_bytes: int,
    output_dtype_bytes: int,
    capacity_bytes: int,
    mn_major_b_offered: bool = False,
) -> str | None:
    """What of a bind keeps the worklist heuristic from seeding any M,N
    worklist, as a phrase about that orientation, or None: the facts
    ``_tcgen05_grouped_mn_device_tile_seeds`` asks before it prices a
    tile.  ``mn_major_b_offered`` says the bind is offered the M,N worklist
    on weights stored along N (``cute_mma._mn_major_b_worklist_offered``)."""
    if b_major != "k" and not (b_major == "n" and mn_major_b_offered):
        return (
            "has no worklist for weights stored along N but at a bind with "
            "static shapes, compact operands, every tensor within the reach of "
            "its row indices, a destination whose base is proved and whose "
            "last row is known to fit the index type, and no statement of the "
            "kernel's own beside the worklist"
        )
    if dtype_bytes != 2 or output_dtype_bytes not in (2, 4):
        return (
            "has no worklist for operands of other than 2 bytes or an output "
            "element of other than 2 or 4"
        )
    if min(groups, n, k, capacity_bytes) <= 0 or n % 32 or k % 64:
        return "has no worklist but for columns in whole 32s and K in whole 64s"
    if groups * n > (1 << 31) - 1:
        return "has no worklist where the columns of all groups pass 2**31 - 1"
    return None


def tcgen05_grouped_mn_tile_unseeded(
    *,
    groups: int,
    n: int,
    k: int,
    b_major: str,
    dtype_bytes: int,
    output_dtype_bytes: int,
    capacity_bytes: int,
    row_tile: int = 128,
    column_tile: int = 128,
    immutable: bool = False,
    output_staging: str = TCGEN05_GROUPED_OUTPUT_RING,
    mn_major_b_offered: bool = False,
) -> str | None:
    """What keeps the worklist heuristic from seeding an M,N worklist of
    this tile, as a phrase about the orientation, or None.

    A tile is seeded where the bind has the facts of every M,N seed
    (``tcgen05_grouped_mn_bind_unseeded``), where its columns are whole
    128-byte swizzle units if the weights are stored along N, and where two
    operand stages of the tile fit in a CTA's shared memory beside the
    layout of the groups, which several thousand groups exceed, and beside
    each of two stagings: an output ring and what the bind's own store
    keeps there
    (``output_staging``; the table of a program that stores into rows of a
    flat buffer, eight bytes a group, is the larger of the two from a few
    thousand groups on).  The first seed of a tile takes the shallower of
    the two rings (``tcgen05_grouped_mn_seed_smem_bytes`` prices them; the
    smallest tile is 128 rows by 128 columns).  The heuristic's seeds are
    these conditions, and a proof that gives a kernel a worklist ahead of
    the heuristic asks them of the tiles it needs: a bind without a seed
    would be left a worklist kernel that no seed renders.
    """
    fact = tcgen05_grouped_mn_bind_unseeded(
        groups=groups,
        n=n,
        k=k,
        b_major=b_major,
        dtype_bytes=dtype_bytes,
        output_dtype_bytes=output_dtype_bytes,
        capacity_bytes=capacity_bytes,
        mn_major_b_offered=mn_major_b_offered,
    )
    if fact is not None:
        return fact
    # A stage of weights stored along N is a column tile to a row of shared
    # memory, and such weights are seeded the column tiles that are whole
    # 128-byte swizzle units alone: 224 columns of 2-byte elements are none.
    if b_major == "n" and (column_tile * dtype_bytes) % 128:
        return (
            "has no seed on a column tile that is no whole 128-byte swizzle "
            "unit of weights stored along N"
        )
    if any(
        tcgen05_grouped_mn_seed_smem_bytes(
            groups=groups,
            row_tile=row_tile,
            column_tile=column_tile,
            dtype_bytes=dtype_bytes,
            output_dtype_bytes=output_dtype_bytes,
            immutable=immutable,
            output_staging=staging,
        )
        > capacity_bytes
        for staging in (TCGEN05_GROUPED_OUTPUT_RING, output_staging)
    ):
        return (
            f"has no seed where two operand stages of a tile and the layout of "
            f"{groups} groups pass the shared memory of a CTA"
        )
    return None


# What the heuristic's N,M device-tile seeds leave of a CTA's shared memory
# for CuTe's pipeline bookkeeping beyond the explicit shared arena. The code
# generator's resource validation still decides what is admitted.
TCGEN05_GROUPED_NM_SEED_SMEM_HEADROOM = 1024
# The source tiles those seeds are listed for, the K tile of the config's
# block (``_tcgen05_grouped_source128_seeds`` and the two device tiles of
# ``CuteTcgen05GroupedWorklistHeuristic._seed_configs``).
TCGEN05_GROUPED_NM_SEED_SOURCE_M_TILES = (
    TCGEN05_GROUPED_WORKLIST_MEDIUM_SOURCE_M_TILE,
    TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT,
    TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE,
)


def tcgen05_grouped_nm_seed_smem_bytes(
    *,
    groups: int,
    source_m_tile: int,
    block_k: int,
    cluster_m: int,
    dtype_bytes: int,
    output_dtype_bytes: int,
    ab_stages: int = 1,
    output_staging: str = TCGEN05_GROUPED_OUTPUT_RING,
) -> int:
    """The shared memory an N,M device-tile seed is priced at: a device
    worklist of ``groups`` on the physical tile of ``source_m_tile`` for a
    row cluster of ``cluster_m`` CTAs, K tiles of ``block_k``, beside an
    output ring of two stages or beside what the bind's own store keeps
    there (``output_staging``), whichever takes more: the table of a program
    that stores into rows of a flat buffer, eight bytes a group, is the
    larger from a few thousand groups on, and a seed that fits beside the
    ring alone asks more than a CTA holds.  The worklist heuristic prices
    those seeds with it
    (``_tcgen05_grouped_device_tile_seeds``), and so does a proof that asks
    ahead of the heuristic whether a row cluster gets one
    (``tcgen05_grouped_nm_tile_unseeded``).  The source tile has a physical
    tile for the cluster (``resolve_tcgen05_grouped_worklist_mma_shape``)."""
    shape = resolve_tcgen05_grouped_worklist_mma_shape(
        cluster_m=cluster_m, block_k=block_k, source_m_tile=source_m_tile
    )
    assert shape is not None
    mma_m, mma_n = shape
    return max(
        tcgen05_grouped_worklist_smem_bytes(
            group_count=groups,
            device_split_sizes=True,
            sched_stage_count=1,
            bm=mma_m,
            bn=mma_n,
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


def tcgen05_grouped_nm_tile_unseeded(
    *,
    groups: int,
    n: int,
    k: int,
    dtype_bytes: int,
    output_dtype_bytes: int,
    capacity_bytes: int,
    cluster_m: int = 2,
    output_staging: str = TCGEN05_GROUPED_OUTPUT_RING,
) -> str | None:
    """What keeps the worklist heuristic from seeding an N,M device worklist
    on row clusters of ``cluster_m`` CTAs, as a phrase about the orientation,
    or None.

    The heuristic lists an N,M device tile for a source tile, a K tile and
    a row cluster (``_tcgen05_grouped_device_tile_seeds``) on the deepest
    operand ring that fits a CTA's shared memory, less the seeds' headroom,
    beside the layout of the groups and beside each of two stagings, an
    output ring and what the bind's own store keeps there
    (``output_staging``): a row cluster is seeded where one of its device
    tiles has one operand stage.  The smallest is the 128-row source tile on
    a K tile of 64, on either cluster, and several thousand groups exceed
    it.  The heuristic's other N,M seeds take more where the output element
    is no wider than the operands', as that of a program's stores is: a
    family's candidates hold four operand stages or more and the seed that
    leads their ranking three
    (``_grouped_worklist_families_within_footprint``), and the output-ring
    witnesses hold four output stages on a 224-row or a 256-row source tile
    (``_tcgen05_grouped_output_ring_seeds``).  They go first as the groups
    grow, so the device tiles' condition is the cluster's.  (A family's
    candidates are judged beside what the bind's own store keeps, a device
    tile beside an output ring as well: beside the ring of a wider output
    element, three stages of the 32-row source tile can take less than a
    device tile's one.)  The seeds price with
    ``tcgen05_grouped_nm_seed_smem_bytes``, and a proof that gives a kernel
    a worklist ahead of the heuristic asks this function of the clusters it
    needs: a bind without a seed would be left a worklist kernel that no
    seed renders.  (Asked of a bind whose K block of 64 the search holds, as
    every worklist seed's is.)
    """
    if min(groups, n, k, dtype_bytes, output_dtype_bytes) <= 0 or n % 32:
        return "has no worklist but for columns in whole 32s"
    budget = capacity_bytes - TCGEN05_GROUPED_NM_SEED_SMEM_HEADROOM
    for source_m_tile in TCGEN05_GROUPED_NM_SEED_SOURCE_M_TILES:
        for block_k in TCGEN05_GROUPED_WORKLIST_BLOCK_K_CHOICES:
            if (
                k % block_k == 0
                and resolve_tcgen05_grouped_worklist_mma_shape(
                    cluster_m=cluster_m, block_k=block_k, source_m_tile=source_m_tile
                )
                is not None
                and tcgen05_grouped_nm_seed_smem_bytes(
                    groups=groups,
                    source_m_tile=source_m_tile,
                    block_k=block_k,
                    cluster_m=cluster_m,
                    dtype_bytes=dtype_bytes,
                    output_dtype_bytes=output_dtype_bytes,
                    output_staging=output_staging,
                )
                <= budget
            ):
                return None
    return (
        f"has no seed where one operand stage of a tile and the layout of "
        f"{groups} groups pass the shared memory of a CTA"
    )


def tcgen05_worklist_program_tile(config: Mapping[str, object]) -> tuple[bool, object]:
    """The physical tile of a worklist config, as a program's lanes are
    planned for it (``worklist_program_tiles``): whether the worklist is N,M,
    and its column tile, which is 128 columns a CTA of the row cluster in N,M
    and the MMA's width in M,N."""
    if config.get("tcgen05_grouped_worklist_orientation", "nm") != "mn":
        cluster_m = config.get("tcgen05_cluster_m", 1)
        return True, 128 * cluster_m if type(cluster_m) is int else None
    return False, config.get(TCGEN05_GROUPED_WORKLIST_MMA_N_CONFIG_KEY, 256)


def tcgen05_grouped_worklist_smem_bytes(
    *,
    group_count: int,
    device_split_sizes: bool,
    sched_stage_count: int,
    bm: int,
    bn: int,
    bk: int,
    dtype_bytes: int,
    ab_stages: int,
    acc_stages: int,
    c_stages: int,
    cluster_m: int,
    output_dtype_bytes: int | None = None,
    orientation: str = "nm",
    epi_tile_shape: tuple[int, int] | None = None,
    immutable_ab_tensormaps: bool = False,
    immutable_d_tensormap: bool = False,
    output_staging: str = TCGEN05_GROUPED_OUTPUT_RING,
    mailbox_clc: bool = False,
    grouped_dual_b: bool = False,
    n_subtile_count: int = 1,
    grouped_a_coop: bool = False,
    a_alignment: int = 128,
    b_alignment: int = 128,
    decoupled_a_pipeline: bool = False,
    pre_rows_cta_rows: int = 0,
) -> int:
    """Return the worklist allocation bound for the resolved physical modes.

    The defaults retain the conservative dynamic-TensorMap bound. Descriptor
    discounts require the caller's input ownership/padding and output masking
    proofs, and must match descriptors actually omitted by codegen.
    Keep allocation ordering synchronized with codegen because alignment padding
    makes reordering observable at the admission boundary. Seven stages of a pair's
    256 x 256 tile beside 129 groups, whose rows add up, are 232432 bytes in the order
    in which the kernel allocates them. ptxas lays them out from the last to the first
    (``tcgen05_smem_layout_bytes``) and counts 232452, 4 more than a CTA has.

    ``output_staging`` is what the worklist's store keeps in shared memory
    (``TCGEN05_GROUPED_OUTPUT_STAGINGS``): the TMA store's mutable output
    TensorMap and ring of ``c_stages`` epilogue subtiles, the one staged
    subtile of placed rows, or nothing where the epilogue lanes store a
    program of the accumulator from their registers, but for the table of
    the groups' source rows that a program keeps beside a device layout when
    it stores into rows of a flat buffer. The last three have no output
    descriptor and ignore ``c_stages``.
    """
    assert output_staging in TCGEN05_GROUPED_OUTPUT_STAGINGS
    assert group_count > 0 and sched_stage_count > 0 and cluster_m in (1, 2)
    assert bm > 0 and bn > 0 and bk > 0 and dtype_bytes > 0
    assert ab_stages > 0 and acc_stages > 0 and c_stages > 0
    if output_dtype_bytes is None:
        output_dtype_bytes = dtype_bytes
    assert output_dtype_bytes > 0
    a_stage_bytes = bm * bk * dtype_bytes
    b_stage_bytes = bn * n_subtile_count * bk * dtype_bytes
    assert a_stage_bytes % cluster_m == 0
    assert b_stage_bytes % cluster_m == 0

    # Scheduler work-tile mailbox, followed by optional device-derived problem
    # metadata. Host worklists supply problem sizes and starts from global
    # wrapper tensors, so they do not allocate either metadata array in SMEM.
    mailbox_words = TCGEN05_GROUPED_WORKLIST_MAILBOX_FIELD_COUNT * sched_stage_count
    arrays = [(mailbox_words * 4, 16)]
    if pre_rows_cta_rows > 0:
        arrays.append((pre_rows_cta_rows * sched_stage_count * 4, 16))
    if device_split_sizes:
        arrays += [(group_count * 4 * 4, 16), (group_count * 4, 16)]
        if output_staging == TCGEN05_GROUPED_OUTPUT_SOURCE_ROWS:
            arrays.append((group_count * 8, 16))
    # TMEM allocator state and accumulator/scheduler pipeline mbarriers.
    arrays += [(4, 4), (8, 8), (acc_stages * 2 * 8, 8), (sched_stage_count * 2 * 8, 8)]
    # GROUPED_MAILBOX CLC allocates its fetch/response state beside the
    # scheduler pipeline right before the A/B staging rings: 2-CTA allocates
    # 2-stage fetch barriers (4 x Int64) and 16-byte-aligned response slots
    # (2 x Uint128); 1-CTA allocates 1 response (4 x Int32, 16-byte aligned)
    # and 1 mbarrier (Int64) via ``_emit_clc_smem_setup``.
    if mailbox_clc:
        arrays += [(4 * 8, 8), (2 * 16, 16)] if cluster_m > 1 else [(4 * 4, 16), (8, 8)]
    # A/B stages, mutable input TensorMaps, and AB barriers.
    arrays += [
        (ab_stages * a_stage_bytes // cluster_m, a_alignment),
        (ab_stages * b_stage_bytes // cluster_m, b_alignment),
    ]
    if not immutable_ab_tensormaps:
        ab_tmap_count = 3 if grouped_dual_b and cluster_m == 1 else 2
        arrays.append((ab_tmap_count * 128, 128))
    # Cooperative N-cluster A-share owns a_full, a_empty, and a_rx mbarriers.
    if grouped_a_coop:
        arrays.append((ab_stages * 3 * 8, 8))
    # Decoupled PipelineAsyncUmma for cp.async A owns full/empty mbarriers.
    if decoupled_a_pipeline:
        arrays.append((ab_stages * 2 * 8, 8))
    # PipelineTmaUmma owns a full and an empty barrier for every AB stage.
    arrays.append((ab_stages * 2 * 8, 8))
    if output_staging in (
        TCGEN05_GROUPED_OUTPUT_REGISTERS,
        TCGEN05_GROUPED_OUTPUT_SOURCE_ROWS,
    ):
        return tcgen05_smem_layout_bytes(arrays)
    epi_tile_m, epi_tile_n = tcgen05_grouped_worklist_epilogue_shape(
        bm=bm,
        bn=bn,
        cluster_m=cluster_m,
        output_dtype_bytes=output_dtype_bytes,
        orientation=orientation,
        explicit_shape=epi_tile_shape,
    )
    if output_staging == TCGEN05_GROUPED_OUTPUT_STAGED_SUBTILE:
        arrays.append((epi_tile_m * epi_tile_n * output_dtype_bytes, 128))
        return tcgen05_smem_layout_bytes(arrays)
    # Mutable output TensorMap and the aligned TMA-store ring.
    if not immutable_d_tensormap:
        arrays.append((128, 128))
    c_smem_bytes = tcgen05_c_smem_bytes_per_cta(
        epi_tile_m=epi_tile_m,
        epi_tile_n=epi_tile_n,
        dtype_bytes=output_dtype_bytes,
        c_stages=c_stages,
    )
    arrays.append((c_smem_bytes, 1024))
    return tcgen05_smem_layout_bytes(arrays)


# Shared memory a row-reduction sink's walk hands a half row through on the
# bm=128 CTA pair, whose warps w and w + 2 hold the two column halves of each
# of the CTA's 64 rows: one FP32 value per row
# (``tcgen05.row_reduction_epilogue``).
TCGEN05_ROW_REDUCTION_EXCHANGE_BYTES = 64 * 4

# Base 128-row-per-CTA column/tile exchange buffer: 4 epilogue warps x 64
# columns x 4 bytes = 1024 bytes. Per-tile batched column reductions scale
# this to ``4 * bn * 4 * col_sink_count`` bytes via
# :func:`tcgen05_col_reduction_exchange_bytes`.
TCGEN05_COL_REDUCTION_EXCHANGE_BYTES = 4 * 64 * 4
# Two 8-byte cluster mbarriers plus one 4-byte phase word (rounded to 16-byte
# alignment) synchronizing CTA 0 and CTA 1 on 2-CTA (bm=256) column reductions.
TCGEN05_COL_REDUCTION_TWO_CTA_SYNC_BYTES = 32


def tcgen05_col_reduction_exchange_bytes(bn: int, col_sink_count: int) -> int:
    """SMEM bytes for the 128-row-per-CTA column/tile reduction exchange buffer.

    Each ``axis=0`` column sink reserves ``4 * bn`` FP32 slots (one row per
    epilogue warp across all ``bn`` tile columns) so every epilogue subtile
    scatters its warp-reduced partial columns into disjoint slots with zero
    in-loop CTA barriers or cluster roundtrips, then combines all sinks once at
    tile exit. ``axis=2`` tile-only kernels (``col_sink_count == 0``) keep the
    1024-byte base buffer.
    """
    return max(TCGEN05_COL_REDUCTION_EXCHANGE_BYTES, 4 * bn * 4 * col_sink_count)


# Named barrier ids 8 and 9 sync the 1 or 2 transform warpgroups in coop_n=2
# (disjoint from TMEM=1, epi=2, pipe_init=3, row_union=4, clc=5, split_k=7, and
# multi-group epi barriers 6..9 since coop_n=2 requires epi_warp_groups=1 and
# split_k=1).
TCGEN05_PROLOGUE_XFORM_BARRIER_ID = 8


def tcgen05_swapped_prologue_padded_n(
    *,
    is_swapped_prologue: bool,
    is_two_cta: bool,
    m: int,
    n: int,
    k: int,
    bm: int,
    bn: int,
    bk: int,
) -> bool:
    """Whether a 1-CTA swapped decode prologue tile covers a narrow N extent
    (``0 < n < bn`` with ``bn in (8, 16, 32)``) via zero-filled TMA loads and
    hardware-clipped TMA D stores over whole M and K tiles."""
    return (
        is_swapped_prologue
        and not is_two_cta
        and bn in (8, 16, 32)
        and m % bm == 0
        and 0 < n < bn
        and k % bk == 0
    )
