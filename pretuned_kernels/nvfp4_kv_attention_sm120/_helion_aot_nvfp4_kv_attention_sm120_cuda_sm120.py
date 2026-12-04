"""
Pretuned SM120 config for the NVFP4-KV prefill attention ``nvfp4_kv_attention_sm120`` (Helion CuTe backend).

The kernel lowers to the SM120 attention plan, whose knobs are the key block (``cute_nvfp4_attn_bn``), the sweep
direction (``cute_nvfp4_attn_rev``: newest keys first) and the warps per CTA (``cute_nvfp4_attn_warps``).  On an
RTX 5080, of their 16 combinations, BN 64, newest keys first and 4 warps (the plan's defaults) was the fastest, or
within 1% of it, at each of the entry's four cases (sliding and global layers at kv_len 4096 and 8192; three
interleaved rounds of ``do_bench`` with the L2 flushed), so both layer kinds take it.  The plan replaces the
kernel's whole root, so ``block_sizes`` (which a config must still give, one per block size of the kernel) are
inert: normalization collapses them to their defaults.

Provides, for kernel nvfp4_kv_attention_sm120:
- key_nvfp4_kv_attention_sm120(*args): config index (also the runtime cache key)
- autotune_nvfp4_kv_attention_sm120(*args): config dict for the given arguments
"""

_CONFIG = {
    "block_sizes": [32, 32],
    "cute_nvfp4_attn_bn": 64,
    "cute_nvfp4_attn_rev": True,
    "cute_nvfp4_attn_warps": 4,
}


def key_nvfp4_kv_attention_sm120(*args) -> int:
    """Config index for the given args (also the cache key)."""
    return 0


def autotune_nvfp4_kv_attention_sm120(*args) -> dict:
    """Config dict for the given args."""
    return _CONFIG
