"""
Pretuned configs for the packed MXFP4 GEMM ``mxfp4_gemm`` (Helion Triton
backend).
Backend: explicit per-shape table (exact (M, N, K) -> tuned config)

Tuned on AMD MI350X (gfx950). For each shape the candidate space was the
cross product of block sizes (M: 16..256, N: 32..256, K groups: 4..32),
``num_warps`` in {4, 8} and ``num_stages`` in {2, 3}; every candidate was
checked against the FP32 dequantization reference and then timed under
CUDA-graph replay with the L2 cache flushed before every replay (Triton 3.9).
The checked-in config is the fastest correct candidate per shape; the table
was re-timed against the final masked-load kernel and confirmed unchanged.
The 32-group candidates (a 1024-element K block) were dropped: they compile
but return infinities from ``tl.dot_scaled`` on gfx950, and the kernel
asserts that every config keeps the K block at or below 512 elements.

The M = 16 decode shapes are weight-bandwidth bound and pick small tiles;
the prefill shapes pick 256x256 tiles at ~2.2 PFLOP/s. Against a BF16
``torch.matmul`` over the dequantized operands the checked-in configs win all
six shapes, geomean 1.56x (1.86-1.87x at the M=4096 shapes, 1.2-1.7x at the
M=16 shapes).

Each tuned (M, N, K) maps to its own config; an unseen shape falls back to the
nearest tuned (M, N, K) (smallest sum of absolute log-ratios over M, N, K).

Provides, for kernel mxfp4_gemm:
- key_mxfp4_gemm(*args): config index for the cache key
- autotune_mxfp4_gemm(*args): the config dict for the given args
"""

from __future__ import annotations

import math


def _mnk(args):
    """(M, N, K) from raw kernel args: x[M, K / 2], w[N, K / 2]."""
    x, w = args[0], args[2]
    return int(x.shape[0]), int(w.shape[0]), int(x.shape[1]) * 2


def _select(keys, mnk):
    """Exact (M, N, K) match if tuned, else the nearest tuned shape."""
    for i, key in enumerate(keys):
        if tuple(key) == mnk:
            return i
    best_i, best_d = 0, float("inf")
    for i, key in enumerate(keys):
        d = sum(
            abs(math.log(max(x, 1)) - math.log(max(y, 1))) for x, y in zip(key, mnk)
        )
        if d < best_d:
            best_i, best_d = i, d
    return best_i


# Tuned (M, N, K) shapes, parallel to _CONFIGS_mxfp4_gemm.
_KEYS_mxfp4_gemm = [
    (16, 19968, 6656),
    (16, 6656, 19968),
    (512, 19968, 6656),
    (512, 6656, 19968),
    (4096, 19968, 6656),
    (4096, 6656, 19968),
]

_CONFIGS_mxfp4_gemm = [
    # (M, N, K) = (16, 19968, 6656)
    {
        "block_sizes": [32, 32, 16],
        "num_warps": 4,
        "num_stages": 2,
    },
    # (M, N, K) = (16, 6656, 19968)
    {
        "block_sizes": [16, 32, 16],
        "num_warps": 4,
        "num_stages": 2,
    },
    # (M, N, K) = (512, 19968, 6656)
    {
        "block_sizes": [256, 256, 8],
        "num_warps": 4,
        "num_stages": 2,
    },
    # (M, N, K) = (512, 6656, 19968)
    {
        "block_sizes": [128, 128, 16],
        "num_warps": 8,
        "num_stages": 2,
    },
    # (M, N, K) = (4096, 19968, 6656)
    {
        "block_sizes": [256, 256, 8],
        "num_warps": 4,
        "num_stages": 2,
    },
    # (M, N, K) = (4096, 6656, 19968)
    {
        "block_sizes": [256, 256, 8],
        "num_warps": 4,
        "num_stages": 2,
    },
]


def key_mxfp4_gemm(*args) -> int:
    """Config index for the given args (also the cache key)."""
    return _select(_KEYS_mxfp4_gemm, _mnk(args))


def autotune_mxfp4_gemm(*args) -> dict:
    """Config dict for the given args."""
    return _CONFIGS_mxfp4_gemm[key_mxfp4_gemm(*args)]
