"""
M-range configs of the dynamic-M ``int4_int8_gate_up_cute`` (Helion CuTe backend,
``static_shapes=False``) on RTX 50-series (sm120), measured on an RTX 5080.

Maps a weight shape (F, K, gs) to ((last M, config), ..., (None, config)):
the config of each range of M, ranges in ascending M.  Each config is the
register-MMA program's (tile, warps, ring stages, slot release, group-loop
unroll) with the smallest geometric mean of its time over the best of twelve
such configs at M = 5, 16, 32 and 64 (the first range), 96 to 256, 300 to
1024 and 1536 to 4096 (``triton.testing.do_bench``, L2 flushed, median; three
interleaved passes, the minimum, up to M = 300), each output checked against
the exact result first.  An unlisted weight takes the ranges of the nearest
listed one of its group size; smaller group sizes take Helion's default config
(``select_m_range``).
"""

from __future__ import annotations

M_RANGES = {
    (19968, 6656, 256): (
        # M <= 64: 64x128w8s2m
        (
            64,
            {
                "block_sizes": [64, 128],
                "cute_mma_dag": "warp",
                "cute_mma_dag_warps": 8,
                "cute_mma_dag_stages": 2,
                "cute_mma_dag_slot_release": "mbarrier",
                "cute_mma_dag_unroll": 1,
            },
        ),
        # M <= 256: 64x128w8s2m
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
        # M <= 1024: 64x128w8s2m
        (
            1024,
            {
                "block_sizes": [64, 128],
                "cute_mma_dag": "warp",
                "cute_mma_dag_warps": 8,
                "cute_mma_dag_stages": 2,
                "cute_mma_dag_slot_release": "mbarrier",
                "cute_mma_dag_unroll": 1,
            },
        ),
        # M > 1024: 128x64w8s2m
        (
            None,
            {
                "block_sizes": [128, 64],
                "cute_mma_dag": "warp",
                "cute_mma_dag_warps": 8,
                "cute_mma_dag_stages": 2,
                "cute_mma_dag_slot_release": "mbarrier",
                "cute_mma_dag_unroll": 1,
            },
        ),
    ),
}
