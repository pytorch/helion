"""The Metal benchmark's Helion kernel for int4_gemm (see int4_gemm.py)."""

from __future__ import annotations

import torch
from torch import Tensor

import helion
import helion.language as hl


@helion.kernel(backend="metal", static_shapes=True)
def matmul_bf16_int4(A: Tensor, B: Tensor) -> Tensor:
    """``examples/int4_gemm.py``'s ``matmul_bf16_int4`` with its output from
    ``torch.empty`` rather than ``torch.zeros``.

    Written for the Metal benchmark separately from the example, which the
    Triton and CuTe backends and their tests also run.  The kernel stores
    every tile of C, so the example's zero fill is a launch the matmul
    doesn't need: on an M5 Max it took 141 us of a 1.78 ms call at 4096 x
    1024 x 8192.  The rest of the body is the example's; keep it so."""
    M, K = A.shape
    _, N = B.shape

    C = torch.empty(M, N, dtype=torch.bfloat16, device=A.device)
    block_size_k_packed = hl.register_block_size(K // 2)

    # Use Helion to tile the computation
    for tile_m, tile_n in hl.tile([M, N]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)

        for tile_k_packed in hl.tile(K // 2, block_size=block_size_k_packed):
            # Load corresponding tiles from A (need to load twice the packed tile size).
            # We map tile_k_packed to the corresponding (factor-2 widened) range in A.
            # This affine-widened slice is lowered as an affine ``hl.arange()`` index and,
            # on the CuTe backend, is consumed by the packed-affine matmul load fusion
            # below (the affine A load feeds directly into ``hl.dot``).
            a_tile_begin = tile_k_packed.begin * 2
            a_tile_len = block_size_k_packed * 2
            a_tile = A[
                tile_m, a_tile_begin : (a_tile_begin + a_tile_len)
            ]  # [BLOCK_SIZE_M, BLOCK_SIZE_K]

            # Load packed int8 data from B
            b_tile = B[tile_k_packed, tile_n]  # [BLOCK_SIZE_K//2, BLOCK_SIZE_N]

            # Extract low and high 4-bit values with sign extension.
            # The low nibble is sign-extended arithmetically (mask to 4 bits, then
            # subtract 16 when the sign bit is set) rather than via ``(x << 4) >> 4``;
            # the explicit arithmetic form is portable across backends and avoids
            # relying on narrow-int (int8) shift truncation semantics.
            b_lo_raw = (b_tile & 0xF).to(torch.int32)
            b_lo = torch.where(b_lo_raw >= 8, b_lo_raw - 16, b_lo_raw)  # low 4 bits
            b_hi = (b_tile >> 4).to(torch.int32)  # high 4 bits (arithmetic >>)

            # Stack and reshape to interleave low and high bits.
            # Stack along a new dimension to get [BLOCK_SIZE_K//2, 2, BLOCK_SIZE_N],
            # then reshape to interleave into [BLOCK_SIZE_K, BLOCK_SIZE_N] in the order
            # b_lo[0], b_hi[0], b_lo[1], b_hi[1], ..., matching the A[2*kp]/A[2*kp+1] pairs.
            b_stacked = torch.stack([b_lo.to(A.dtype), b_hi.to(A.dtype)], dim=1)
            b_unpacked = b_stacked.reshape(
                tile_k_packed.block_size * 2, tile_n.block_size
            )

            # Matmul over the widened K dimension.  Using ``hl.dot`` lets the affine
            # A load and the interleaved B unpack fuse into a single packed-affine
            # matmul (the supported lowering for factor-widened affine loads).
            acc = hl.dot(a_tile, b_unpacked, acc=acc)  # [BLOCK_SIZE_M, BLOCK_SIZE_N]

        C[tile_m, tile_n] = acc.to(torch.bfloat16)

    return C
