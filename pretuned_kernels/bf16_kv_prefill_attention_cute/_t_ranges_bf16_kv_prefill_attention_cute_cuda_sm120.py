"""
T-range configs of the runtime-length ``bf16_kv_prefill_attention_cute``
(Helion CuTe backend, ``static_shapes=False``: the query length T a runtime
size) on RTX 50-series (sm120), checked across the RTX 5080 and the RTX 5090.

Maps a pool (sliding, rows, H_kv) to ((last T, config), ..., (None, config)):
the config of each range of T, ranges in ascending T. The block sizes are
ignored while the plan is taken: they size the lowering it displaces. Each
config is one of 12 sets of the SM120 BF16-KV attention plan's knobs (keys per
block, newest keys first, warps, CTAs per SM, tail split). A config's regret on
a GPU is its time over the best candidate's at each point of the range,
geometric mean over the points: T = 256, 320, 512 and 768 (the first range) and
1024, 1536, 2048, 3072 and 4096 (the second), each at several histories, a
sliding layer at kv_end = T and 4096 + T over a 6143-row two-column ring
(window 2048), a global layer at kv_end = T, 8192 + T, 65536 + T and 126976 + T
over a 131072-row one-column flat history (the BF16 scratch a q4_gs32_zpf16
layer decodes into). A range keeps its config unless another's geometric mean
regret over the GPUs is more than 1% smaller and it is at most 5% slower at
every point on every GPU. ``t_range_sweep.py`` measures and picks them from the
sweeps in ``t_range_sweeps/``. An unlisted pool takes the ranges of the nearest
listed one of its layer kind (``nearest_t_ranges``).

Regret of each config on RTX 5080 / RTX 5090:
- sliding T <= 1023: bn48_newest_w4_c2_t16, 1.030 / 1.046 (geometric mean 1.038)
- sliding T > 1023: bn16_newest_w4_c3_t16, 1.004 / 1.021 (geometric mean 1.012)
- global T <= 1023: bn48_newest_w4_c2_t16, 1.032 / 1.077 (geometric mean 1.054)
- global T > 1023: bn32_oldest_w4_c3_t16, 1.003 / 1.023 (geometric mean 1.013)
"""

from __future__ import annotations

T_RANGES = {
    (True, 6143, 2): (
        # T <= 1023: bn48_newest_w4_c2_t16
        (
            1023,
            {
                "block_sizes": [64, 8],
                "cute_bf16_kv_attn_bn": 48,
                "cute_bf16_kv_attn_rev": True,
                "cute_bf16_kv_attn_warps": 4,
                "cute_bf16_kv_attn_ctas": 2,
                "cute_bf16_kv_attn_tail": 16,
            },
        ),
        # T > 1023: bn16_newest_w4_c3_t16
        (
            None,
            {
                "block_sizes": [64, 8],
                "cute_bf16_kv_attn_bn": 16,
                "cute_bf16_kv_attn_rev": True,
                "cute_bf16_kv_attn_warps": 4,
                "cute_bf16_kv_attn_ctas": 3,
                "cute_bf16_kv_attn_tail": 16,
            },
        ),
    ),
    (False, 131072, 2): (
        # T <= 1023: bn48_newest_w4_c2_t16
        (
            1023,
            {
                "block_sizes": [64, 8],
                "cute_bf16_kv_attn_bn": 48,
                "cute_bf16_kv_attn_rev": True,
                "cute_bf16_kv_attn_warps": 4,
                "cute_bf16_kv_attn_ctas": 2,
                "cute_bf16_kv_attn_tail": 16,
            },
        ),
        # T > 1023: bn32_oldest_w4_c3_t16
        (
            None,
            {
                "block_sizes": [64, 8],
                "cute_bf16_kv_attn_bn": 32,
                "cute_bf16_kv_attn_rev": False,
                "cute_bf16_kv_attn_warps": 4,
                "cute_bf16_kv_attn_ctas": 3,
                "cute_bf16_kv_attn_tail": 16,
            },
        ),
    ),
}
