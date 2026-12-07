"""
Pretuned SM120 config for the W4A8 GEMM ``w4a8_gemm_sm120`` (Helion CuTe backend).

The kernel lowers to the SM120 W4A8 plan, whose knobs are the weight pre-pass (``cute_w4a8_decode``: "vec",
"vec_gs" or "scalar"), the GEMM's tile scheduler (``cute_sm120_swizzle`` 1, 2, 4 or 8 and ``cute_sm120_raster_m``)
and whether the GEMM launches as a programmatic dependent of the pre-pass (``cute_pdl``).  On an RTX 5080, of
their 48 combinations, the "vec" pre-pass, swizzle 1, rasterization along M and no PDL (the plan's defaults) was
the fastest, or within 0.7% of it, at each of the entry's six shapes (three interleaved rounds of ``do_bench`` with
the L2 flushed), so every shape takes it.  The plan replaces the kernel's whole root, so ``block_sizes`` (which a
config must still give, one per ``hl.tile`` dimension) are inert: normalization collapses them to their defaults.

Provides, for kernel w4a8_gemm_sm120:
- key_w4a8_gemm_sm120(*args): config index (also the runtime cache key)
- autotune_w4a8_gemm_sm120(*args): config dict for the given arguments
"""

_CONFIG = {
    "block_sizes": [32, 32],
    "cute_scaled_mma": True,
    "cute_w4a8_decode": "vec",
    "cute_sm120_swizzle": 1,
    "cute_sm120_raster_m": True,
    "cute_pdl": False,
}


def key_w4a8_gemm_sm120(*args) -> int:
    """Config index for the given args (also the cache key)."""
    return 0


def autotune_w4a8_gemm_sm120(*args) -> dict:
    """Config dict for the given args."""
    return _CONFIG
