"""
Pretuned SM120 config for the MXFP8 GEMM ``mxfp8_gemm_sm120`` (Helion CuTe backend).

The kernel lowers to the SM120 native plan (``cute_scaled_mma``), whose CTA tile and schedule are fixed: no knob
of the plan is left to choose, so every shape takes the same config.  The plan replaces the kernel's whole
root, so ``block_sizes`` (which a config must still give, one per ``hl.tile`` dimension) are inert: normalization
collapses them to their defaults.

Provides, for kernel mxfp8_gemm_sm120:
- key_mxfp8_gemm_sm120(*args): config index (also the runtime cache key)
- autotune_mxfp8_gemm_sm120(*args): config dict for the given arguments
"""

_CONFIG = {"block_sizes": [32, 32], "cute_scaled_mma": True}


def key_mxfp8_gemm_sm120(*args) -> int:
    """Config index for the given args (also the cache key)."""
    return 0


def autotune_mxfp8_gemm_sm120(*args) -> dict:
    """Config dict for the given args."""
    return _CONFIG
