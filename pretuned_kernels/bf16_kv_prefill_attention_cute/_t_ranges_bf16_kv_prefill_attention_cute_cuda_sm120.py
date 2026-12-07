"""
T-range configs of the runtime-length ``bf16_kv_prefill_attention_cute``
(Helion CuTe backend, ``static_shapes=False``: the query length T a runtime
size) on RTX 50-series (sm120), measured on an RTX 5080.

Maps a pool (sliding, rows, H_kv) to ((last T, config), ..., (None, config)):
the config of each range of T, ranges in ascending T.  The block sizes are
ignored while the plan is taken: they size the lowering it displaces.  Each config is the
SM120 BF16-KV attention plan's knobs (keys per block, newest keys first,
warps, CTAs per SM, tail split) with the smallest geometric mean of its time
over the best of twelve such configs at T = 256, 320, 512 and 768 (the first
range) and 1024, 1536, 2048, 3072 and 4096 (the second), each at several
histories: a sliding layer at kv_end = T and 4096 + T over a 6143-row
two-column ring (window 2048), a global layer at kv_end = T, 8192 + T,
65536 + T and 126976 + T over a 131072-row one-column flat history (the BF16
scratch a q4_gs32_zpf16 layer decodes into).  Times are
``triton.testing.do_bench`` medians, L2 flushed, each output checked against
the fp32 reference first.  Below T = 1024 the best configs take 48 keys per
block at 2 CTAs per SM (a geometric mean of 1.08x over the defaults on the
sliding layer, 1.02x on the global one); above, the defaults are within 1% of
the best.  An unlisted pool takes the ranges of the nearest listed one of its
layer kind (``nearest_t_ranges``).
"""

from __future__ import annotations

T_RANGES = {
    (True, 6143, 2): (
        # T <= 1023: 48 keys per block, 2 CTAs per SM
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
        # T > 1023: 16 keys per block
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
        # T <= 1023: 48 keys per block, 2 CTAs per SM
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
        # T > 1023: oldest keys first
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
