"""
M-range configs of the dynamic-M ``int4_int8_gemm_cute`` (Helion CuTe backend,
``static_shapes=False``) on RTX 50-series (sm120), picked on the RTX 5090, with
the RTX 5080's sweep kept for reference.

Maps a weight shape (N, K, gs) to ((last M, config), ..., (None, config)):
the config of each range of M, ranges in ascending M. ``m_range_sweep.py``
timed 12 register-MMA candidates (tile, warps, ring stages, slot release,
group-loop unroll; one that fails to compile or to match the exact result gets
no time) under CUDA graphs at 22 values of M on each GPU (the RTX 5090: only
the candidates a plan listed, its regrets there against the best of them) and
picked each range's config on the RTX 5090: candidates ranked by their worst
regret over the range's M (time over the best candidate's at that M), then by
its geometric mean; the earlier config stays unless a candidate's worst regret
is more than 2% smaller, its geometric mean no larger, and it is at most 5%
slower at every M. Where the earlier ranges split a range into different
configs, or the earlier config has no time at one of its M, the best-ranked
candidate at most 5% slower than the earlier configs (where they have times)
takes it, and a layout where none does is skipped. Where both layouts are
feasible, a weight takes 7 ranges instead of 4 only where that lowers its worst
or geometric-mean regret over M of 128 and up by more than 5%. Each range's
comment gives its worst regret on each GPU. An unlisted weight takes the ranges
of the nearest listed one of its group size; smaller group sizes take Helion's
default config (``select_m_range``).
"""

from __future__ import annotations

M_RANGES = {
    (8704, 6656, 256): (
        # M <= 64: 32x64w4s3 (worst regret 1.16 RTX 5090, 1.03 RTX 5080)
        (
            64,
            {
                "block_sizes": [32, 64],
                "cute_mma_dag": "warp",
                "cute_mma_dag_warps": 4,
                "cute_mma_dag_stages": 3,
                "cute_mma_dag_slot_release": "barrier",
                "cute_mma_dag_unroll": 1,
            },
        ),
        # M <= 128: 32x128w4s2 (worst regret 1.00 RTX 5090, 1.21 RTX 5080)
        (
            128,
            {
                "block_sizes": [32, 128],
                "cute_mma_dag": "warp",
                "cute_mma_dag_warps": 4,
                "cute_mma_dag_stages": 2,
                "cute_mma_dag_slot_release": "barrier",
                "cute_mma_dag_unroll": 1,
            },
        ),
        # M <= 256: 128x128w8s2m_u2 (worst regret 1.34 RTX 5090, 1.34 RTX 5080)
        (
            256,
            {
                "block_sizes": [128, 128],
                "cute_mma_dag": "warp",
                "cute_mma_dag_warps": 8,
                "cute_mma_dag_stages": 2,
                "cute_mma_dag_slot_release": "mbarrier",
                "cute_mma_dag_unroll": 2,
            },
        ),
        # M <= 300: 64x128w8s2m_u2 (worst regret 1.00 RTX 5090, 1.13 RTX 5080)
        (
            300,
            {
                "block_sizes": [64, 128],
                "cute_mma_dag": "warp",
                "cute_mma_dag_warps": 8,
                "cute_mma_dag_stages": 2,
                "cute_mma_dag_slot_release": "mbarrier",
                "cute_mma_dag_unroll": 2,
            },
        ),
        # M <= 512: 128x128w8s2m_u2 (worst regret 1.65 RTX 5090, 1.11 RTX 5080)
        (
            512,
            {
                "block_sizes": [128, 128],
                "cute_mma_dag": "warp",
                "cute_mma_dag_warps": 8,
                "cute_mma_dag_stages": 2,
                "cute_mma_dag_slot_release": "mbarrier",
                "cute_mma_dag_unroll": 2,
            },
        ),
        # M <= 1024: 128x128w8s2m_u2 (worst regret 1.04 RTX 5090, 1.10 RTX 5080)
        (
            1024,
            {
                "block_sizes": [128, 128],
                "cute_mma_dag": "warp",
                "cute_mma_dag_warps": 8,
                "cute_mma_dag_stages": 2,
                "cute_mma_dag_slot_release": "mbarrier",
                "cute_mma_dag_unroll": 2,
            },
        ),
        # M > 1024: 128x128w8s2m_u2 (worst regret 1.00 RTX 5090, 1.01 RTX 5080)
        (
            None,
            {
                "block_sizes": [128, 128],
                "cute_mma_dag": "warp",
                "cute_mma_dag_warps": 8,
                "cute_mma_dag_stages": 2,
                "cute_mma_dag_slot_release": "mbarrier",
                "cute_mma_dag_unroll": 2,
            },
        ),
    ),
    (6656, 4096, 256): (
        # M <= 64: 32x128w4s2 (worst regret 1.08 RTX 5090, 1.05 RTX 5080)
        (
            64,
            {
                "block_sizes": [32, 128],
                "cute_mma_dag": "warp",
                "cute_mma_dag_warps": 4,
                "cute_mma_dag_stages": 2,
                "cute_mma_dag_slot_release": "barrier",
                "cute_mma_dag_unroll": 1,
            },
        ),
        # M <= 256: 32x128w4s2 (worst regret 1.40 RTX 5090, 1.06 RTX 5080)
        (
            256,
            {
                "block_sizes": [32, 128],
                "cute_mma_dag": "warp",
                "cute_mma_dag_warps": 4,
                "cute_mma_dag_stages": 2,
                "cute_mma_dag_slot_release": "barrier",
                "cute_mma_dag_unroll": 1,
            },
        ),
        # M <= 1024: 128x128w8s2m_u2 (worst regret 1.19 RTX 5090, 1.25 RTX 5080)
        (
            1024,
            {
                "block_sizes": [128, 128],
                "cute_mma_dag": "warp",
                "cute_mma_dag_warps": 8,
                "cute_mma_dag_stages": 2,
                "cute_mma_dag_slot_release": "mbarrier",
                "cute_mma_dag_unroll": 2,
            },
        ),
        # M > 1024: 128x128w8s2m_u2 (worst regret 1.00 RTX 5090, 1.01 RTX 5080)
        (
            None,
            {
                "block_sizes": [128, 128],
                "cute_mma_dag": "warp",
                "cute_mma_dag_warps": 8,
                "cute_mma_dag_stages": 2,
                "cute_mma_dag_slot_release": "mbarrier",
                "cute_mma_dag_unroll": 2,
            },
        ),
    ),
    (6656, 19968, 256): (
        # M <= 64: 32x64w4s3 (worst regret 1.11 RTX 5090, 1.12 RTX 5080)
        (
            64,
            {
                "block_sizes": [32, 64],
                "cute_mma_dag": "warp",
                "cute_mma_dag_warps": 4,
                "cute_mma_dag_stages": 3,
                "cute_mma_dag_slot_release": "barrier",
                "cute_mma_dag_unroll": 1,
            },
        ),
        # M <= 256: 64x128w8s2m (worst regret 1.24 RTX 5090, 1.71 RTX 5080)
        (
            256,
            {
                "block_sizes": [64, 128],
                "cute_mma_dag": "warp",
                "cute_mma_dag_warps": 8,
                "cute_mma_dag_stages": 2,
                "cute_mma_dag_slot_release": "mbarrier",
                "cute_mma_dag_unroll": 1,
            },
        ),
        # M <= 1024: 128x128w8s2m_u2 (worst regret 1.18 RTX 5090, 1.20 RTX 5080)
        (
            1024,
            {
                "block_sizes": [128, 128],
                "cute_mma_dag": "warp",
                "cute_mma_dag_warps": 8,
                "cute_mma_dag_stages": 2,
                "cute_mma_dag_slot_release": "mbarrier",
                "cute_mma_dag_unroll": 2,
            },
        ),
        # M > 1024: 128x128w8s2m_u2 (worst regret 1.00 RTX 5090, 1.00 RTX 5080)
        (
            None,
            {
                "block_sizes": [128, 128],
                "cute_mma_dag": "warp",
                "cute_mma_dag_warps": 8,
                "cute_mma_dag_stages": 2,
                "cute_mma_dag_slot_release": "mbarrier",
                "cute_mma_dag_unroll": 2,
            },
        ),
    ),
    (202048, 6656, 256): (
        # M <= 64: 32x128w4s2 (worst regret 1.03 RTX 5090, 1.01 RTX 5080)
        (
            64,
            {
                "block_sizes": [32, 128],
                "cute_mma_dag": "warp",
                "cute_mma_dag_warps": 4,
                "cute_mma_dag_stages": 2,
                "cute_mma_dag_slot_release": "barrier",
                "cute_mma_dag_unroll": 1,
            },
        ),
        # M <= 256: 128x128w8s2m_u2 (worst regret 1.15 RTX 5090, 1.21 RTX 5080)
        (
            256,
            {
                "block_sizes": [128, 128],
                "cute_mma_dag": "warp",
                "cute_mma_dag_warps": 8,
                "cute_mma_dag_stages": 2,
                "cute_mma_dag_slot_release": "mbarrier",
                "cute_mma_dag_unroll": 2,
            },
        ),
        # M <= 1024: 128x128w8s2m_u2 (worst regret 1.03 RTX 5090, 1.05 RTX 5080)
        (
            1024,
            {
                "block_sizes": [128, 128],
                "cute_mma_dag": "warp",
                "cute_mma_dag_warps": 8,
                "cute_mma_dag_stages": 2,
                "cute_mma_dag_slot_release": "mbarrier",
                "cute_mma_dag_unroll": 2,
            },
        ),
        # M > 1024: 128x128w8s2m_u2 (worst regret 1.01 RTX 5090, 1.00 RTX 5080)
        (
            None,
            {
                "block_sizes": [128, 128],
                "cute_mma_dag": "warp",
                "cute_mma_dag_warps": 8,
                "cute_mma_dag_stages": 2,
                "cute_mma_dag_slot_release": "mbarrier",
                "cute_mma_dag_unroll": 2,
            },
        ),
    ),
}
