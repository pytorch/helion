"""
Pretuned configs for the BF16-KV pool prefill attention ``bf16_kv_prefill_attention_cute`` (Helion CuTe backend).
Backend: explicit per-shape table (tuned (layer kind, Lq, rows, H_kv) -> config)

Tuned on an NVIDIA RTX 5090 (sm120, 170 SMs).  Every config takes the whole-root SM120 BF16-KV attention plan
(``bf16_kv_attention_sm120``), which picks its own launch from its knobs: the other entries (block sizes, the generic
CuTe lowering's keys) only size the lowering it displaces.  The configs are stored normalized on the modelled RTX 5090.
The plan's knobs are at their defaults (32 keys per block, newest keys first, 4 warps and 3 CTAs per SM) except
``cute_bf16_kv_attn_tail``, the position groups per kv head whose keys are split across a CTA's 4 warps: the value
with the best mean of two passes of a sweep over 0, 16, 32 and 64, timed with ``triton.testing.do_bench`` (L2 flushed)
and checked against the fp32 reference.  The sliding layer's best is 16 (kv_end 8192: 640.5 us against 642.6 at 32;
kv_end 4096 ties), the global layer's 32 (kv_end 4096, 8192 and 16384: 622.1, 1821.1 and 4249.1 us).

``kv_end`` is read at run time, so one config serves every chunk of a layer kind.  An unseen shape falls back to the
nearest tuned one of the same layer kind (smallest sum of absolute log-ratios over Lq, rows and H_kv).

Provides, for kernel bf16_kv_prefill_attention_cute:
- key_bf16_kv_prefill_attention_cute(*args): config index (also the runtime cache key)
- autotune_bf16_kv_prefill_attention_cute(*args): config dict for the given arguments
"""

import math


def _key(args):
    """(sliding, Lq, rows, H_kv) from raw kernel args: q[Hq, Lq, D], k_cache[rows, columns, Hkv, D], window."""
    q, k_cache, window = args[0], args[1], args[4]
    return (
        int(window) > 0,
        int(q.shape[1]),
        int(k_cache.shape[0]),
        int(k_cache.shape[2]),
    )


def _select(keys, key):
    """Exact match if tuned, else the nearest tuned shape of the same layer kind."""
    for i, tuned in enumerate(keys):
        if tuple(tuned) == key:
            return i
    best_i, best_d = 0, float("inf")
    for i, tuned in enumerate(keys):
        if tuned[0] != key[0]:
            continue
        d = sum(
            abs(math.log(max(x, 1)) - math.log(max(y, 1)))
            for x, y in zip(tuned[1:], key[1:])
        )
        if d < best_d:
            best_i, best_d = i, d
    return best_i


# Tuned (sliding, Lq, rows, H_kv), parallel to _CONFIGS_bf16_kv_prefill_attention_cute.
_KEYS_bf16_kv_prefill_attention_cute = [
    (True, 4096, 6143, 2),
    (False, 4096, 16384, 2),
]

_CONFIGS_bf16_kv_prefill_attention_cute = [
    # sliding: window 2048 over a 6143-row ring
    {
        "block_sizes": [32, 32],
        "cute_bf16_kv_attn_bn": 32,
        "cute_bf16_kv_attn_rev": True,
        "cute_bf16_kv_attn_warps": 4,
        "cute_bf16_kv_attn_ctas": 3,
        "cute_bf16_kv_attn_tail": 16,
        "cute_collective_mma": False,
        "cute_collective_native_seeded": False,
        "cute_collective_tmem_seed": False,
        "cute_collective_tmem_a": False,
        "cute_collective_copy": "scalar",
        "cute_collective_compute": "warp",
        "cute_vector_widths": [1, 1, 1, 1, 1],
        "cute_lane_layouts": ["blocked", "blocked", "blocked", "blocked", "blocked"],
        "cute_reduction_reloads": ["auto", "auto"],
    },
    # global: a flat history of 16384 rows
    {
        "block_sizes": [32, 32],
        "cute_bf16_kv_attn_bn": 32,
        "cute_bf16_kv_attn_rev": True,
        "cute_bf16_kv_attn_warps": 4,
        "cute_bf16_kv_attn_ctas": 3,
        "cute_bf16_kv_attn_tail": 32,
        "cute_collective_mma": False,
        "cute_collective_native_seeded": False,
        "cute_collective_tmem_seed": False,
        "cute_collective_tmem_a": False,
        "cute_collective_copy": "scalar",
        "cute_collective_compute": "warp",
        "cute_vector_widths": [1, 1, 1, 1, 1],
        "cute_lane_layouts": ["blocked", "blocked", "blocked", "blocked", "blocked"],
        "cute_reduction_reloads": ["auto", "auto"],
    },
]


def key_bf16_kv_prefill_attention_cute(*args):
    """Config index for the given arguments (also the runtime cache key)."""
    return _select(_KEYS_bf16_kv_prefill_attention_cute, _key(args))


def autotune_bf16_kv_prefill_attention_cute(*args):
    """Config dict for the given arguments."""
    return dict(
        _CONFIGS_bf16_kv_prefill_attention_cute[
            key_bf16_kv_prefill_attention_cute(*args)
        ]
    )
