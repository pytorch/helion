# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# See linear_kernels.py for the BSD license and notices.

"""M5 Max W4A8 linear recipes, with no export/runtime dependencies.

``cases()`` allocates no tensors. Each ``make()`` draws independent inputs from
PyTorch's RNG and returns two reusable, asynchronous MPS callables. Seed torch
once in the driver if desired. ``bytes`` counts packed weights and coefficients;
the reference additionally retains 2*N*K bytes of dense BF16 weights per copy.

Both paths start with the same BF16 activation. For short M, the Helion
w4a8_quant kernel (1024/32) produces FP16 codes. M=16 uses a split or whole
pipeline. M=12/24/32/48 use per-256-group sums and the centered INT8 NAX
pipeline. All projection configs are fixed in this module.

The baseline is dense torch.matmul, not a packed operator. Weight unpacking,
affine dequantization in FP32 and conversion to BF16 occur once in make(). Each
reference call recomputes per-token activation quantization, materializes its
BF16 reconstruction and performs the BF16 matmul. Compare whole BF16 outputs
by ||actual - reference||_2 / ||reference||_2, accumulating in FP32 or higher.
"""

from __future__ import annotations

from functools import cache
from functools import partial
from typing import TYPE_CHECKING

import torch

from . import linear_kernels as kernels
import helion

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

GROUP = 256

F0 = {"block_sizes": [8, 16, 128], "metal_matmul": "fragment", "num_warps": 8}
F1 = {"block_sizes": [8, 32, 128], "metal_matmul": "fragment", "num_warps": 8}
F2 = {"block_sizes": [8, 64, 128], "metal_matmul": "fragment", "num_warps": 8}
Q0 = {"block_sizes": [32, 1], "num_threads": [32, 1], "num_warps": 1}
Q1 = {"block_sizes": [32, 2], "num_threads": [32, 2], "num_warps": 2}
Q2 = {"block_sizes": [32, 4], "num_threads": [32, 4], "num_warps": 4}
QG = {"block_sizes": [16, 16], "num_warps": 16, "num_threads": [16, 16]}
S0 = {"block_sizes": [16, 64], "num_warps": 2, "metal_matmul": "mpp"}
S1 = {"block_sizes": [16, 128], "num_warps": 2, "metal_matmul": "mpp"}
S2 = {"block_sizes": [16, 128], "num_warps": 4, "metal_matmul": "mpp"}
R0 = {"block_sizes": [16, 64], "num_warps": 4}
QUANT = {"block_sizes": [1024], "num_warps": 32}

# N, K, M=1..8 configs (None means absent), M=16 GEMM config, K splits.
_MATRIX = {
    "linear_qkv": (8704, 6656, (None, Q0, Q0, Q1, F0, F0, F0, F0), S0, 2),
    "linear_o": (6656, 4096, (None, Q1, Q1, Q1, F0, F0, F0, F0), S2, 2),
    "linear_gate_up": (39936, 6656, (None, Q0, Q1, Q1, F0, F0, F0, F0), S1, 1),
    "linear_down": (6656, 19968, (None, Q1, Q0, Q1, F0, F0, F0, F0), S2, 3),
    "linear_lm_head": (202048, 6656, (Q1, Q0, Q2, Q1, F1, F1, F2, F1), S0, 1),
}
# Stepped NAX tiles: (block_m, block_n, warps) for M = 12, 24, 32, 48.
BATCHED_ROWS = (12, 24, 32, 48)
CENTERED_QUANT = {"block_sizes": [2], "num_warps": 8}
_CENTERED = {
    "linear_qkv": ((16, 32, 2), (32, 32, 2), (32, 32, 2), (64, 64, 4)),
    "linear_o": ((16, 64, 2), (32, 32, 2), (32, 64, 4), (64, 64, 4)),
    "linear_gate_up": ((16, 64, 2), (32, 32, 2), (32, 32, 2), (64, 64, 4)),
    "linear_down": ((16, 64, 2), (32, 64, 4), (32, 64, 4), (32, 32, 2)),
    "linear_lm_head": ((16, 64, 2), (32, 32, 2), (32, 64, 4), (64, 64, 4)),
}


def centered_config(tile: tuple[int, int, int]) -> dict:
    bm, bn, warps = tile
    return {
        "block_sizes": [bm, bn],
        "metal_flat_threadgroup": True,
        "metal_matmul": "mpp",
        "metal_mpp_stage_buffers": 2,
        "metal_mpp_stage_nibbles": 3,
        "num_warps": warps,
    }


_MATVEC = {
    1: (kernels.w4a8_qmvc_v8_m1_r4, 4),
    2: (kernels.w4a8_qmvc_v8_m2_r8, 8),
    3: (kernels.w4a8_qmvc_v8_m3_r8, 8),
    4: (kernels.w4a8_qmvc_v8_m4_r4, 4),
}


@cache
def _kernel(fn: Callable, config: helion.Config) -> helion.Kernel:
    return helion.kernel(fn, backend="metal", static_shapes=True, config=config)


def _compile(fn: Callable, cfg: dict) -> helion.Kernel:
    return _kernel(fn, helion.Config(**cfg))


def _pipeline(
    x: torch.Tensor,
    packed: torch.Tensor,
    sc: torch.Tensor,
    off: torch.Tensor,
    cfg: dict,
    splits: int,
) -> Callable:
    m, k = x.shape
    n = packed.shape[0]
    if m in BATCHED_ROWS:
        quant = _compile(kernels.w4a8_quant_i8_g256, CENTERED_QUANT)
        project = _compile(kernels.w4a8_i8_centered, cfg)
        x3 = x.view(m, k // GROUP, GROUP)

        def centered() -> torch.Tensor:
            xq3, s, xsum = quant(x3)
            return project(xq3.view(m, k), s, xsum, packed, sc, off)

        return centered

    if m <= 8:
        quant = _compile(kernels.w4a8_quant, QUANT)
        words = packed.view(torch.int16)
        if m in _MATVEC:
            fn, r = _MATVEC[m]
            words = words.view(n // r, r, k // 4)
            sc = sc.view(k // GROUP, n // r, r)
            off = off.view(k // GROUP, n // r, r)
        else:
            fn = kernels.w4a8_fragq2
        project = _compile(fn, cfg)

        def short() -> torch.Tensor:
            xq, s = quant(x)
            return project(xq, s, words, sc, off).view(m, n)

        return short

    quant = _compile(kernels.w4a8_quant_groups, QG)
    x4 = x.view(m, k // GROUP, 32, 8)
    if splits == 1:
        project = _compile(kernels.w4a8_i4_bf16, cfg)

        def whole() -> torch.Tensor:
            xq, sx, xs = quant(x4)
            return project(xq.view(m, k), sx, xs, packed, sc, off)

        return whole

    project = _compile(kernels.w4a8_i4_split, cfg)
    reduce_parts = _compile(kernels.w4a8_split_sum_bf16, R0)
    part = torch.empty((splits, m, n), dtype=torch.float32, device=x.device)

    def split() -> torch.Tensor:
        xq, sx, xs = quant(x4)
        # All partial sums are overwritten, and the reducer returns a fresh tensor.
        project(xq.view(m, k), xs, packed, sc, off, part)
        return reduce_parts(part, sx)

    return split


def _dequantize(
    packed: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor
) -> torch.Tensor:
    """Independent low-nibble-first decoder. Bound temporary storage for the head."""
    n, half_k = packed.shape
    dense = torch.empty((n, 2 * half_k), dtype=torch.bfloat16, device=packed.device)
    for start in range(0, n, 2048):
        rows = slice(start, start + 2048)
        p = packed[rows]
        codes = torch.stack((p & 15, p >> 4), dim=-1).view(len(p), -1, GROUP)
        w = (codes.float() + offset[rows, :, None].float()) * scale[
            rows, :, None
        ].float()
        dense[rows].copy_(w.flatten(1))
    return dense


def _reference(x: torch.Tensor, dense: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    scale = (
        (xf.abs().amax(-1, keepdim=True) * (1 / 127)).clamp_min(2**-24).half().float()
    )
    q = (xf / scale).round().clamp(-127, 127)
    return torch.matmul((q * scale).bfloat16(), dense.T)


def _make(m: int, n: int, k: int, cfg: dict, splits: int) -> tuple[Callable, Callable]:
    x = torch.randn(m, k, device="mps")
    x = (x * (1 + 3 * (torch.rand(m, k, device="mps") < 0.01))).bfloat16()
    packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="mps")
    scale = (torch.rand(n, k // GROUP, device="mps") * 0.004 + 0.001).half()
    offset = (-15 * torch.rand(n, k // GROUP, device="mps")).half()
    dense = _dequantize(packed, scale, offset)
    run = _pipeline(x, packed, scale.T.contiguous(), offset.T.contiguous(), cfg, splits)
    return run, partial(_reference, x, dense)


def cases() -> Iterator[dict]:
    """61 exact M5 Max cases. Repeated make() calls allocate distinct weights."""
    for kernel, (n, k, short, gemm, splits) in _MATRIX.items():
        batched = zip(
            BATCHED_ROWS, map(centered_config, _CENTERED[kernel]), strict=True
        )
        for m, cfg in [*enumerate(short, 1), (16, gemm), *batched]:
            if cfg is not None:
                yield {
                    "kernel": kernel,
                    "case": f"M{m}_N{n}_K{k}_G{GROUP}",
                    "baseline": "torch_matmul",
                    "bytes": n * k // 2 + 4 * n * (k // GROUP),
                    "tol": 0.01,
                    "make": partial(_make, m, n, k, cfg, splits),
                }
