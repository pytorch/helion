"""W4A8 GEMM (NVFP4 weight decoded to MXFP8, MXFP8 activation), and its test inputs and reference.

``w4a8_mx`` is the Helion source the CuTe SM120 lowering ``helion._compiler.cute.w4a8_sm120`` proves: the planner
matches its weight decode ``decode_nvfp4_weight`` (defined in ``helion.experimental._w4a8_decode``, which an
integration can import without Helion's test dependencies, and re-exported here) op for op, so a kernel takes the
native plan when it decodes its weight this way.  Wrap ``w4a8_mx`` in ``helion.kernel`` to run it.
"""

from __future__ import annotations

import torch

from ..experimental._w4a8_decode import W4A8_WEIGHT_RATIO
from ..experimental._w4a8_decode import ceil_log2
from ..experimental._w4a8_decode import decode_nvfp4_weight
from ..experimental._w4a8_decode import pow2
import helion.language as hl

__all__ = [
    "decode_nvfp4_weight",
    "decoded_weight",
    "w4a8_inputs",
    "w4a8_mx",
    "w4a8_reference",
]

_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def w4a8_mx(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    per_row_scale: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """out[M, N] = (a @ W.T) * per_row_scale[N] with W = ``decode_nvfp4_weight(qdata, scale)``.

    ``a``: E4M3 codes [M, K] as uint8 (viewed as float8_e4m3fn here) with UE8M0 scales ``a_scale`` [M, K / 32];
    ``qdata`` [N, K / 2] packed E2M1, ``scale`` [N, K / 16] E4M3 bytes; ``per_row_scale`` FP32 [N]; ``out`` bf16 /
    fp16 [M, N].
    """
    m, _ = a.size()
    n = qdata.size(0)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        weight, weight_scale = decode_nvfp4_weight(
            qdata[tile_n, :], scale[tile_n, :], tile_n.block_size
        )
        acc = hl.dot_scaled(
            a[tile_m, :].view(torch.float8_e4m3fn),
            a_scale[tile_m, :],
            "e4m3",
            weight.T,
            weight_scale,
            "e4m3",
            acc=acc,
        )
        out[tile_m, tile_n] = (acc * per_row_scale[tile_n][None, :]).to(out.dtype)
    return out


def w4a8_inputs(
    m: int,
    n: int,
    k: int,
    *,
    device: torch.device | str = "cpu",
    out_dtype: torch.dtype = torch.bfloat16,
    fp8: bool = False,
    random: bool = True,
) -> list[torch.Tensor]:
    """``w4a8_mx``'s arguments ``[a, a_scale, qdata, scale, per_row_scale, out]``: finite random E4M3 codes (uint8,
    or float8_e4m3fn with ``fp8``), activation scale exponents low enough for a finite ``out_dtype`` result at
    K <= 283 (fp16) or any K used in tests (bf16), E4M3 weight scales in [0.25, 1.75].  ``random=False`` gives
    uninitialized tensors of the same metadata (for binding on CPU)."""
    if not random:
        codes = torch.empty((m, k), dtype=torch.uint8, device=device)
        a_scale = torch.empty((m, k // 32), dtype=torch.uint8, device=device)
        qdata = torch.empty((n, k // 2), dtype=torch.uint8, device=device)
        scale = torch.empty((n, k // 16), dtype=torch.uint8, device=device)
        column = torch.empty(n, device=device)
    else:
        codes = torch.randint(0, 256, (m, k), dtype=torch.uint8, device=device)
        codes[(codes & 0x7F) == 0x7F] = 0  # E4M3 NaN
        # |a| <= 448 * 2^(sa - 127) and |W| <= 11 (6 * 1.75 after the E4M3 rounding), so |out| <= K * 448 * 11 *
        # 1.5 * 2^(sa - 127): exponents up to 2^-5 keep every fp16 output finite up to K = 283 (K * 231 <= 65504);
        # bf16 has the range for 2^7.
        low, high = (114, 123) if out_dtype == torch.float16 else (120, 135)
        a_scale = torch.randint(
            low, high, (m, k // 32), dtype=torch.uint8, device=device
        )
        qdata = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=device)
        scale = (torch.rand(n, k // 16, device=device) * 1.5 + 0.25).to(
            torch.float8_e4m3fn
        )
        scale = scale.view(torch.uint8)
        column = torch.rand(n, device=device) + 0.5
    return [
        codes.view(torch.float8_e4m3fn) if fp8 else codes,
        a_scale,
        qdata,
        scale,
        column,
        torch.empty((m, n), dtype=out_dtype, device=device),
    ]


def decoded_weight(qdata: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """float64 [N, K]: ``decode_nvfp4_weight``'s E4M3 weight times its UE8M0 group scale, in plain torch."""
    rows = qdata.shape[0]
    s16 = scale.view(torch.float8_e4m3fn).float().reshape(rows, -1, 2)
    e = ceil_log2(s16.amax(-1) * W4A8_WEIGHT_RATIO)
    mult = (s16 * pow2(-e)[..., None]).half().float()
    nibbles = torch.stack((qdata & 15, qdata >> 4), -1).reshape(rows, -1).long()
    table = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=qdata.device)
    values = table[nibbles & 7] * (1 - 2 * (nibbles >> 3)).float()
    weight = (values.reshape(rows, -1, 2, 16) * mult[..., None]).half().float()
    weight = weight.to(torch.float8_e4m3fn).double().reshape(rows, -1, 32)
    return (weight * torch.exp2(e.double())[..., None]).reshape(rows, -1)


def w4a8_reference(args: list[torch.Tensor]) -> torch.Tensor:
    """``w4a8_mx(*args)`` from the float64 product of the dequantized operands, its FP32 epilogue rounded once.

    The activation scales are UE8M0 in either storage (uint8 bytes or float8_e8m0fnu): ``2 ** (byte - 127)``, byte
    255 NaN."""
    a, a_scale, qdata, scale, column, out = args
    activation = a.view(torch.float8_e4m3fn).double() * a_scale.view(
        torch.float8_e8m0fnu
    ).double().repeat_interleave(32, 1)
    accumulator = (activation @ decoded_weight(qdata, scale).T).float()
    return (accumulator * column).to(out.dtype)
