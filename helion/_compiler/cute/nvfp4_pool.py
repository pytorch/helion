"""The NVFP4 KV storage format the SM120 BF16-KV attention plan's NVFP4 mode reads: its layout and its exact decode, a
PTX row its runtime uses.

The format is ExecuTorch's off-graph KV cache's (``backends/cuda/triton/kernels/nvfp4_kv.py``, and the cache layer's
reference codec ``extension/llm/cache/kv_codec.h``).  A token-head row of ``D`` values (``D`` a multiple of 16) is
``D/2 + D/16`` bytes, 72 at ``D = 128``::

    codes   D/2 bytes   E2M1 codes, element 2m in the low nibble of byte m
    scales  D/16 bytes  one E4M3 scale per block of 16 elements (dims [16b, 16b + 16)); the global scale is 1

    x[d] = bf16(e2m1(code[d]) * fp32(e4m3(scale[d // 16])))

``helion._testing.nvfp4_pool_attention.decode_nvfp4_pool_rows`` is that definition in PyTorch
(``nvfp4_kv.nvfp4_kv_dequantize_reference``, rounded to BF16).  The product is exact in fp32 and in BF16: an E2M1
value has at most 2 significant bits and an E4M3 value at most 4, and their nonzero products lie in
``[2**-10, 2688]``, normal in fp16, fp32 and BF16.

``decode_chunk`` decodes the 8 elements of one 32-bit code word (dims ``8j .. 8j + 7`` of a row, all in block
``j // 2``) under their block's scale byte to the 4 bf16x2 words a 16-byte BF16 row chunk holds, for the runtime to
store as a BF16 tile's chunk (``sm120_bf16_kv_attention_runtime``'s NVFP4 mode).  Each code pair widens to fp16
exactly (``cvt.rn.f16x2.e2m1x2``), the scale too (``cvt.rn.f16x2.e4m3x2``), their product is exact in fp16
(``mul.rn.f16x2``: at most 6 significant bits, within fp16's normal range), and it widens to fp32 and rounds to BF16
exactly: the PyTorch definition's value, bit for bit, signed zeros included, for every code and every scale byte but
the two E4M3 NaN encodings (``0x7F``, ``0xFF``; a NaN product's payload may differ), which ExecuTorch's store never
writes (its scales are non-negative and at most 448).  ``cvt.rn.f16x2.e2m1x2`` needs SM100 or SM120.

The proof of the Helion source's spelling of a tile's decode is host analysis, in ``nvfp4_pool_proof``: this module is
device code, which imports cutlass, and the plans' analysis runs without it.
"""

from __future__ import annotations

import cutlass

from .device.ptx import ptx_op

# Elements per E4M3 scale.
BLOCK = 16
# The smallest head dimension the format stores.
MIN_HEAD_DIM = 16


def row_bytes(head_dim: int) -> int:
    """Bytes of one token-head row: ``D/2`` code bytes, then ``D/16`` E4M3 scale bytes."""
    return head_dim // 2 + head_dim // 16


def scales_offset(head_dim: int) -> int:
    """Byte offset of a row's first scale: its code bytes come first."""
    return head_dim // 2


def _pair(j: int) -> str:
    """PTX of code byte ``j`` (elements ``2j`` and ``2j + 1``) under the fp16x2 scale ``s`` into the bf16x2 word
    ``$j``: widened to fp16 (exact), scaled (exact), widened to fp32 and rounded to BF16 (exact)."""
    return (
        f"cvt.rn.f16x2.e2m1x2 h{j}, b{j}; mul.rn.f16x2 h{j}, h{j}, s; "
        f"mov.b32 {{l{j}, u{j}}}, h{j}; cvt.f32.f16 xl{j}, l{j}; cvt.f32.f16 xu{j}, u{j}; "
        f"cvt.rn.bf16x2.f32 ${j}, xu{j}, xl{j}; "
    )


decode_chunk = ptx_op(
    "nvfp4_pool_decode_chunk",
    "{.reg .b8 b0, b1, b2, b3; .reg .b32 h0, h1, h2, h3, s, sw; .reg .b16 sl, sh, l0, l1, l2, l3, u0, u1, u2, u3; "
    ".reg .f32 xl0, xl1, xl2, xl3, xu0, xu1, xu2, xu3; "
    "mov.b32 {b0, b1, b2, b3}, $4; "
    # the scale byte of the chunk's block, twice, as an e4m3x2 pair: byte $6 of the scale word $5
    "prmt.b32 sw, $5, 0, $6; mov.b32 {sl, sh}, sw; cvt.rn.f16x2.e4m3x2 s, sl; "
    + "".join(_pair(j) for j in range(4))
    + "}",
    (cutlass.Uint32, cutlass.Uint32, cutlass.Uint32),
    (cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32),
    side_effects=False,
    memory=False,
    doc=(
        "The 4 bf16x2 words (element 2i low, 2i + 1 high) of the 8 E2M1 codes of the code word $4 (element k in bits "
        "4k .. 4k + 3) under the E4M3 scale in byte sel of the scale word $5, where $6 = sel * 0x11 (a prmt selector "
        "that copies the byte into the two low bytes): bf16(e2m1(code) * e4m3(scale)), the PyTorch definition bit for "
        "bit (the module docstring)."
    ),
)
