"""
T-range configs of the runtime-length ``bf16_kv_prefill_attention_cute``
(Helion CuTe backend, ``static_shapes=False``: the query length T a runtime
size) on RTX 50-series (sm120), picked on the RTX 5090, with a sweep of the RTX
5080 kept for reference.

Maps a pool (sliding, rows, H_kv) to ((last T, config), ..., (None, config)):
the config of each range of T, ranges in ascending T. The block sizes are
ignored while the plan is taken: they size the lowering it displaces. Each
config is one of 12 sets of the SM120 BF16-KV attention plan's knobs (keys per
block, newest keys first, warps, CTAs per SM, tail split). A config's regret at
a point is its time over the best candidate's there; the points of a range are
T = 256, 320, 512 and 768 (the first range) and 1024, 1536, 2048, 3072 and 4096
(the second), each at several histories, a sliding layer at kv_end = T and 4096
+ T over a 6143-row two-column ring (window 2048), a global layer at kv_end =
T, 8192 + T, 65536 + T and 126976 + T over a 131072-row one-column flat history
(the BF16 scratch a q4_gs32_zpf16 layer decodes into). A range keeps its config
unless its worst regret over the range's points on the RTX 5090 is more than 2%
above another's whose geometric mean regret there is no larger and which is at
most 5% slower there at every point; a config whose output failed the check on
any GPU is never picked. ``t_range_sweep.py`` measures and picks them from the
sweeps in ``t_range_sweeps/``. An unlisted pool takes the ranges of the nearest
listed one of its layer kind (``nearest_t_ranges``).

Regret of each config, worst / geometric mean on RTX 5090; geometric mean on
RTX 5080:
- sliding T <= 1023: bn48_newest_w4_c2_t16, 1.289 / 1.046; 1.030
- sliding T > 1023: bn16_newest_w4_c3_t16, 1.050 / 1.021; 1.004
- global T <= 1023: bn48_newest_w4_c2_t16, 1.248 / 1.077; 1.032
- global T > 1023: bn32_newest_w4_c3_t16, 1.032 / 1.006; 1.008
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
        # T > 1023: bn32_newest_w4_c3_t16
        (
            None,
            {
                "block_sizes": [64, 8],
                "cute_bf16_kv_attn_bn": 32,
                "cute_bf16_kv_attn_rev": True,
                "cute_bf16_kv_attn_warps": 4,
                "cute_bf16_kv_attn_ctas": 3,
                "cute_bf16_kv_attn_tail": 16,
            },
        ),
    ),
}
