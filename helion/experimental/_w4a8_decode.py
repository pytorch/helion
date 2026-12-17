"""The NVFP4 -> MXFP8 weight decode of the SM120 W4A8 plan's canonical source, in one definition.

``decode_nvfp4_weight`` is the in-kernel decode the CuTe SM120 W4A8 lowering (``helion._compiler.cute.w4a8_sm120``)
matches op for op: a kernel that decodes its weight with it takes the native plan, and a change of its arithmetic
needs the lowering's matcher and CuTe decode changed with it.  ``helion._testing.w4a8_mx`` (the canonical kernel
``w4a8_mx``, its test inputs and reference) re-exports it.  It lives here, outside ``helion._testing``, so that an
integration can import it without Helion's test dependencies (``helion._testing``
imports pytest).  A private module: not public API, and its contract follows the CuTe backend's W4A8 plan.
Its exponent helpers ``ceil_log2`` / ``pow2`` and ``W4A8_WEIGHT_RATIO`` are shared with the host form of the
decode, ``helion.experimental.sm120_prepared.nvfp4_weight_to_mxfp8``.

The arithmetic is the full-K NVFP4 -> MXFP8 weight decode of a W4A8 GEMM: per group of 32 K
values a shared UE8M0 exponent ``e = ceil(log2(max(s16 pair) * 6 / 448))`` and each element ``e4m3(fp16(e2m1 *
fp16(s16 * 2^-e)))``, with ``cvt.rn.f16x2.e2m1x2`` decoding the E2M1 pairs.
"""

from __future__ import annotations

import torch

import helion.language as hl

# |e2m1 * s16| <= 6 * max(s16 pair): the shared exponent leaves the decoded weight within E4M3's 448.
W4A8_WEIGHT_RATIO = 6.0 / 448.0
_CVT_E2M1X2 = "{ .reg .b8 tmp,z1,z2,z3; mov.b32 {tmp,z1,z2,z3}, $1; cvt.rn.f16x2.e2m1x2 $0, tmp; }"


def ceil_log2(r: torch.Tensor) -> torch.Tensor:
    """ceil(log2(r)) for r >= 0 (r == 0 -> -127), clamped to the UE8M0 range, from the FP32 bits (tiles in a
    kernel, or host tensors)."""
    bits = r.view(torch.int32)
    exponent = (bits >> 23) & 255
    e = exponent - 127 + ((bits & 8388607) != 0).to(torch.int32)
    e = torch.where(exponent == 0, -127, e)
    return torch.clamp(e, -127, 127)


def pow2(e: torch.Tensor) -> torch.Tensor:
    """2**e for integer e in [-126, 127] as an exact float32."""
    return ((torch.clamp(e, -126, 127) + 127) << 23).view(torch.float32)


def decode_nvfp4_weight(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    rows: int,
    ratio: float = W4A8_WEIGHT_RATIO,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The NVFP4 -> MXFP8 decode of full-K weight tiles inside a kernel: packed E2M1 ``qdata`` [rows, K / 2] (low
    nibble first) and E4M3 scale bytes ``scale`` [rows, K / 16] -> (E4M3 weight [rows, K], UE8M0 scale bytes
    [rows, K / 32]).  ``ratio`` other than ``W4A8_WEIGHT_RATIO`` is another decode (tests use it as a negative
    case)."""
    s16 = scale.view(torch.float8_e4m3fn).to(torch.float32).reshape(rows, -1, 2)
    packed = qdata.to(torch.int32).reshape(rows, -1, 16)
    e = ceil_log2(torch.amax(s16, dim=-1) * ratio)
    mult = (s16 * pow2(-e).unsqueeze(-1)).to(torch.float16).unsqueeze(-1)
    f16x2 = hl.inline_asm_elementwise(
        _CVT_E2M1X2, "=r,r", [packed], torch.int32, True, 1
    )
    low = (f16x2 & 0xFFFF).to(torch.int16).view(torch.float16)
    high = (f16x2 >> 16).to(torch.int16).view(torch.float16)
    low = (low.reshape(rows, -1, 2, 8) * mult).reshape(rows, -1)
    high = (high.reshape(rows, -1, 2, 8) * mult).reshape(rows, -1)
    weight = hl.join(low, high).reshape(rows, -1).to(torch.float8_e4m3fn)
    return weight, (e + 127).to(torch.uint8)
