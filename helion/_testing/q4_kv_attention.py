"""The q4_gs32_zpf16 KV storage format's PyTorch definition: quantization and decode.

The format is ExecuTorch's off-graph KV cache's (``backends/cuda/triton/kernels/quant_kv.py``): one packed row per
token-head of ``D`` values (``D`` a multiple of 32), ``D/2 + D/8`` bytes::

    codes  D/2 bytes   unsigned 4-bit codes, element 2m in the low nibble of byte m
    pairs  D/8 bytes   per group g of 32 elements: fp16 scale, then fp16 offset (little-endian)

    x[d] = bf16(rn(rn(fp32(code[d]) + fp32(offset[g])) * fp32(scale[g])))        g = d // 32

``helion._compiler.cute.q4_gs32_zpf16.decode_chunk`` decodes it bit for bit.
"""

from __future__ import annotations

import torch

# Elements per (scale, offset) group.
GROUP = 32


def quantize_q4_gs32_zpf16_rows(x: torch.Tensor) -> torch.Tensor:
    """Packed rows ``uint8 [..., D/2 + D/8]`` of ``x [..., D]`` (ExecuTorch's
    ``quant_kv.q4_gs32_zpf16_kv_quantize_reference``): per group, ``scale = fp16(max(span * fl32(1/15), 2**-24))``
    with ``span = max - min`` (``|max|`` when 0), ``offset = fp16(min / scale)``, ``code = clamp(rint(x / scale -
    offset), 0, 15)``."""
    d = x.shape[-1]
    groups = x.float().unflatten(-1, (d // GROUP, GROUP))
    # amin's sign for a +-0 minimum is implementation-defined; + 0.0 stores +0.
    low = groups.amin(-1, keepdim=True) + 0.0
    high = groups.amax(-1, keepdim=True)
    span = high - low
    span = torch.where(span > 0, span, high.abs())
    rcp15 = torch.tensor(1 / 15, dtype=torch.float32, device=span.device)
    scale = (span * rcp15).clamp_min(2**-24).to(torch.float16)
    offset = (low / scale.float()).to(torch.float16)
    codes = torch.round(groups / scale.float() - offset.float()).clamp(0, 15)
    codes = codes.to(torch.uint8).flatten(-2)
    pairs = torch.cat([scale, offset], -1).view(torch.uint8).flatten(-2)
    return torch.cat([codes[..., 0::2] | (codes[..., 1::2] << 4), pairs], -1)


def decode_q4_gs32_zpf16_rows(rows: torch.Tensor) -> torch.Tensor:
    """The BF16 values ``[..., D]`` of packed rows ``uint8 [..., D/2 + D/8]`` (ExecuTorch's
    ``quant_kv.q4_gs32_zpf16_kv_dequantize_reference``, line for line)."""
    if rows.dtype != torch.uint8 or rows.shape[-1] % 20:
        raise ValueError(
            "q4_gs32_zpf16 rows must be uint8 [..., D/2 + D/8], D a multiple of 32"
        )
    d = rows.shape[-1] * 8 // 5
    q = rows[..., : d // 2]
    codes = torch.stack([q & 15, q >> 4], -1).flatten(-2).float()
    pairs = rows[..., d // 2 :].contiguous().view(torch.float16).float()
    pairs = pairs.unflatten(-1, (d // GROUP, 2))
    x = (codes.unflatten(-1, (d // GROUP, GROUP)) + pairs[..., 1:]) * pairs[..., :1]
    return x.flatten(-2).to(torch.bfloat16)
