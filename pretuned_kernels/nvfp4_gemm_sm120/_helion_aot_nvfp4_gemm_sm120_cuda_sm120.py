"""
Pretuned SM120 config for the NVFP4 W4A4 GEMM ``nvfp4_gemm_sm120`` (Helion CuTe backend).

The kernel lowers to the SM120 native plan (``cute_scaled_mma``), whose one knob is the CTA tile K
(``cute_scaled_tile_k``, 128 or 256 E2M1 elements).  On an RTX 5080 (``do_bench`` with the L2 flushed, interleaved
rounds), 128 was the faster at five of the entry's six shapes, by 0.8-6%; at M = 16, N = 19968, K = 6656, 256 was
1.7% faster, within the run-to-run spread, so every shape takes 128.  The plan replaces the kernel's whole root, so
``block_sizes`` (which a config must still give, one per ``hl.tile`` dimension) are inert: normalization collapses
them to their defaults.

Provides, for kernel nvfp4_gemm_sm120:
- key_nvfp4_gemm_sm120(*args): config index (also the runtime cache key)
- autotune_nvfp4_gemm_sm120(*args): config dict for the given arguments
"""

_CONFIG = {"block_sizes": [32, 32], "cute_scaled_mma": True, "cute_scaled_tile_k": 128}


def key_nvfp4_gemm_sm120(*args) -> int:
    """Config index for the given args (also the cache key)."""
    return 0


def autotune_nvfp4_gemm_sm120(*args) -> dict:
    """Config dict for the given args."""
    return _CONFIG
