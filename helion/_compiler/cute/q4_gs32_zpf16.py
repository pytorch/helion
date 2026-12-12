"""The q4_gs32_zpf16 KV storage format the SM120 q4-KV attention plans read: its layout and its exact decode, a PTX row
their runtimes share.

The format is ExecuTorch's off-graph KV cache's (``backends/cuda/triton/kernels/quant_kv.py``, and the cache layer's
reference codec ``extension/llm/cache/kv_codec.h``).  A token-head row of ``D`` values (``D`` a multiple of 32; the
CUDA cache's store writes power-of-two ``D`` only) is ``D/2 + D/8`` bytes, 80 at ``D = 128``::

    codes  D/2 bytes   unsigned 4-bit codes, element 2m in the low nibble of byte m
    pairs  D/8 bytes   per group g of 32 elements (dims [32g, 32g + 32)): its fp16 scale, then its fp16 offset,
                       little-endian (one 32-bit word)

    x[d] = bf16(rn(rn(fp32(code[d]) + fp32(offset[g])) * fp32(scale[g])))        g = d // 32

each fp32 operation rounded to nearest even and neither contracted into an FMA nor reassociated: ``code + offset``
itself rounds for some offsets (an fp16 offset carries bits down to 2**-24, a code up to 2**3, more than fp32's 24).
``helion._testing.q4_kv_attention.decode_q4_gs32_zpf16_rows`` is that definition in PyTorch
(``quant_kv.q4_gs32_zpf16_kv_dequantize_reference``, line for line).

``decode_chunk`` decodes the 8 elements of one 32-bit code word (dims ``8j .. 8j + 7`` of a row, all in one group) with
its group's pair word to the 4 bf16x2 words a 16-byte BF16 row chunk holds, for a runtime to store as a BF16 tile's
chunk (the BF16-KV attention plan's q4 mode, ``sm120_bf16_kv_attention_runtime``) or to keep in registers.  Its results
are the PyTorch definition's, bit for bit, for every code and every finite scale and offset: ``offset * 2**-24`` and
``scale * 2**24`` are exact; ``code + offset`` is 0 or at least 2**-24 in magnitude (an fp16 offset's grain), so the
scaled sum is 0 or a normal fp32 of at least 2**-48 and rounds as the unscaled sum times 2**-24 (signed zeros alike);
the product has the real value of the definition's ``rn(code + offset) * scale``: 0, or in the normal fp32 range (at
least 2**-48, below 2**33), so it rounds as the definition's.  The one hardware property this relies on, that ``add.rn.f32.f16`` keeps its subnormal fp16 operand
(``code * 2**-24``), the GPU test checks for every code.  It uses that mixed-precision add, so it needs SM100 or
SM120.

The proof of the Helion sources' spelling of a tile's decode is host analysis, in ``q4_gs32_zpf16_proof``: this module
is device code, which imports cutlass, and the plans' analysis runs without it.
"""

from __future__ import annotations

import cutlass

from .device.ptx import ptx_op

# Elements per (scale, offset) group.
GROUP = 32
# The smallest head dimension the format stores.
MIN_HEAD_DIM = 32


def row_bytes(head_dim: int) -> int:
    """Bytes of one token-head row: ``D/2`` code bytes, then ``D/8`` bytes of (scale, offset) pairs."""
    return head_dim // 2 + head_dim // 8


def pairs_offset(head_dim: int) -> int:
    """Byte offset of a row's first (scale, offset) pair: its code bytes come first."""
    return head_dim // 2


def _pair(k: int) -> str:
    """PTX of elements ``k`` and ``k + 4`` of the code word ``$4`` into ``x{k}`` and ``x{k+4}``: their nibbles masked
    into the two halves of a word (``(w >> 4k) & 0x000F000F``) are the fp16 subnormals ``code * 2**-24``, which the
    mixed-precision add (``add.rn.f32.f16``, an fp16 operand converted exactly) adds to the offset times 2**-24 in fp32;
    times the scale times 2**24 that is ``rn(rn(code + offset) * scale)`` (the power-of-two rescalings are exact and keep
    every value a normal fp32, so each rounding is the unscaled one's)."""
    shifted = "$4" if k == 0 else f"p{k}"
    shift = "" if k == 0 else f"shr.b32 p{k}, $4, {4 * k}; "
    return (
        f"{shift}and.b32 p{k}, {shifted}, 0x000F000F; mov.b32 {{c{k}, c{k + 4}}}, p{k}; "
        f"add.rn.f32.f16 x{k}, c{k}, o; mul.rn.f32 x{k}, x{k}, s; "
        f"add.rn.f32.f16 x{k + 4}, c{k + 4}, o; mul.rn.f32 x{k + 4}, x{k + 4}, s; "
    )


decode_chunk = ptx_op(
    "q4_gs32_zpf16_decode_chunk",
    "{.reg .b16 sh, oh, c0, c1, c2, c3, c4, c5, c6, c7; .reg .b32 p0, p1, p2, p3; "
    ".reg .f32 s, o, x0, x1, x2, x3, x4, x5, x6, x7; "
    "mov.b32 {sh, oh}, $5; cvt.f32.f16 s, sh; cvt.f32.f16 o, oh; "
    "mul.rn.f32 o, o, 0f33800000; mul.rn.f32 s, s, 0f4B800000; "
    + "".join(_pair(k) for k in range(4))
    + "cvt.rn.bf16x2.f32 $0, x1, x0; cvt.rn.bf16x2.f32 $1, x3, x2; "
    "cvt.rn.bf16x2.f32 $2, x5, x4; cvt.rn.bf16x2.f32 $3, x7, x6;}",
    (cutlass.Uint32, cutlass.Uint32),
    (cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32),
    side_effects=False,
    memory=False,
    doc=(
        "The 4 bf16x2 words (element 2i low, 2i + 1 high) of the 8 elements of the code word $4 (element k in bits "
        "4k .. 4k + 3) under the pair word $5 (fp16 scale low, fp16 offset high): bf16(rn(rn(code + offset) * scale)) "
        "in fp32, the PyTorch definition bit for bit."
    ),
)
