"""
INT4 General Matrix Multiplication (GEMM) with Helion
=====================================================
This example demonstrates INT4 GEMM kernels implemented in Helion. They perform
matrix multiplication where the second matrix B is packed with two 4-bit values per byte.
The kernels unpack the int4 values, convert them to bfloat16, and perform matmul with
the bfloat16 matrix A.

``matmul_bf16_int4`` reads B with rows ``2k`` and ``2k + 1`` packed into byte row
``k`` (``_pack_int4_matrix``) and interleaves the unpacked nibbles along K. The
TritonBench wrapper runs it on the backends other than Triton.

``int4_gemm`` is written for the Triton backend. Its weights pack rows ``k`` and
``k + K/2`` into byte row ``k`` (``pack_int4_halves``), so the two nibbles of a byte
meet two contiguous halves of A in two dots and nothing is reordered in registers.
It picks one of two strategies by the number of rows of A:

- fewer than ``UNPACK_ONCE_MIN_M`` rows: a kernel that unpacks B in its K loop,
  with K split into chunks so that the few output tiles still keep enough loads
  of B in flight, and a second kernel that adds the chunks;
- ``UNPACK_ONCE_MIN_M`` rows or more: unpack B into a bfloat16 matrix once, then
  run a bfloat16 GEMM, which is cheaper than unpacking B again for every row
  block of the output. The unpacked matrix is a temporary of K x N bfloat16
  elements on every call.

Its kernels use ``static_shapes=True``: a new M or weight shape compiles the
kernels that take it again, and autotunes those that have no fixed config.
"""

# %%
# Imports
# -------

# %%
from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

import helion
from helion._testing import DEVICE
from helion._testing import run_example
import helion.language as hl
from helion.runtime.settings import _get_backend

# %%
# INT4 GEMM Kernel
# ----------------


# %%
@helion.kernel(static_shapes=False)
def matmul_bf16_int4(A: Tensor, B: Tensor) -> Tensor:
    """
    BFloat16 x INT4 General Matrix Multiplication (GEMM).

    This kernel performs matrix multiplication where:
    - A is a bfloat16 matrix of shape [M, K]
    - B is an int8 matrix of shape [K//2, N] containing packed int4 values
      (two 4-bit values packed into each int8)

    Args:
        A (Tensor): Input tensor of shape [M, K] in bfloat16 format.
        B (Tensor): Packed int4 tensor of shape [K//2, N] in int8 format.

    Returns:
        Tensor: Output tensor of shape [M, N] in bfloat16 format.
    """
    M, K = A.shape
    _, N = B.shape

    C = torch.zeros(M, N, dtype=torch.bfloat16, device=A.device)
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


# %%
# Triton Kernels
# --------------
# These kernels read weights packed by ``pack_int4_halves``: byte ``B[k, n]``
# holds ``W[k, n]`` in its low and ``W[k + K // 2, n]`` in its high nibble.
# Unpacking is exact, and every kernel accumulates in float32.


# %%
@helion.kernel(static_shapes=True)
def matmul_bf16_int4_halves_split_k(A: Tensor, B: Tensor, splits: int) -> Tensor:
    """
    BFloat16 x INT4 GEMM that unpacks B in its K loop, in ``splits`` chunks of K.

    With few rows of A there are few output tiles, so each one is computed in
    ``splits`` chunks of K by separate programs, which keeps enough loads of B
    in flight; ``sum_partials`` adds the chunks.

    Args:
        A (Tensor): Input tensor of shape [M, K] in bfloat16 format.
        B (Tensor): Tensor of shape [K//2, N] in int8 format, packed by
            ``pack_int4_halves``.
        splits (int): Number of chunks of K; it divides K//2.

    Returns:
        Tensor: Float32 tensor of shape [splits, M, N] holding the product of
        each chunk of K.
    """
    M, K = A.shape
    K_half, N = B.shape
    splits = hl.specialize(splits)
    assert K_half % splits == 0, f"{splits} chunks do not divide K//2 = {K_half}"
    K_chunk = K_half // splits
    P = torch.empty(splits, M, N, dtype=torch.float32, device=A.device)
    for tile_s, tile_m, tile_n in hl.tile([splits, M, N], block_size=[1, None, None]):
        k_begin = tile_s.begin * K_chunk
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(K_chunk):
            k = tile_k.index + k_begin
            # Sign-extend the nibbles with int16 shifts: Triton (3.9 on ROCm)
            # then stages the int8 tile for the dot and unpacks it in the dot
            # operand layout, while for int8 shifts it unpacks first and
            # stages both bfloat16 tiles, four times the bytes.
            b_tile = B[k, tile_n].to(torch.int16)
            b_lo = ((b_tile << 12) >> 12).to(torch.int8).to(torch.bfloat16)
            b_hi = (b_tile >> 4).to(torch.int8).to(torch.bfloat16)
            acc = hl.dot(A[tile_m, k], b_lo, acc=acc)
            acc = hl.dot(A[tile_m, k + K_half], b_hi, acc=acc)
        P[tile_s.begin, tile_m, tile_n] = acc
    return P


# %%
@helion.kernel(static_shapes=True)
def sum_partials(P: Tensor) -> Tensor:
    """
    Add the chunks of ``matmul_bf16_int4_halves_split_k`` and round to bfloat16.

    Args:
        P (Tensor): Float32 tensor of shape [splits, M, N].

    Returns:
        Tensor: Output tensor of shape [M, N] in bfloat16 format.
    """
    _, M, N = P.shape
    C = torch.empty(M, N, dtype=torch.bfloat16, device=P.device)
    for tile_m, tile_n in hl.tile([M, N]):
        C[tile_m, tile_n] = P[:, tile_m, tile_n].sum(0).to(torch.bfloat16)
    return C


# %%
# The unpack is elementwise and close to memory bandwidth with any reasonable
# tile: on MI350 this one is within 12% of the fastest of eight tiles (the
# full search's pick among them) for the benchmark's weight shapes. So it
# takes a fixed config instead of an autotuning search per weight shape.
@helion.kernel(
    static_shapes=True,
    config=helion.Config(block_sizes=[16, 256], num_warps=4),
)
def unpack_int4_halves(B: Tensor) -> Tensor:
    """
    Unpack weights packed by ``pack_int4_halves`` into bfloat16.

    Args:
        B (Tensor): Tensor of shape [K//2, N] in int8 format.

    Returns:
        Tensor: Tensor of shape [2, K//2, N] in bfloat16 format, whose
        ``view(K, N)`` is the unpacked matrix.
    """
    K_half, N = B.shape
    W = torch.empty(2, K_half, N, dtype=torch.bfloat16, device=B.device)
    for tile_k, tile_n in hl.tile([K_half, N]):
        b_tile = B[tile_k, tile_n]
        W[0, tile_k, tile_n] = ((b_tile << 4) >> 4).to(torch.bfloat16)
        W[1, tile_k, tile_n] = (b_tile >> 4).to(torch.bfloat16)
    return W


# %%
@helion.kernel(static_shapes=True)
def matmul_bf16(A: Tensor, W: Tensor) -> Tensor:
    """
    BFloat16 GEMM with a float32 accumulator.

    Args:
        A (Tensor): Input tensor of shape [M, K] in bfloat16 format.
        W (Tensor): Input tensor of shape [K, N] in bfloat16 format.

    Returns:
        Tensor: Output tensor of shape [M, N] in bfloat16 format.
    """
    M, K = A.shape
    _, N = W.shape
    C = torch.empty(M, N, dtype=torch.bfloat16, device=A.device)
    for tile_m, tile_n in hl.tile([M, N]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(K):
            acc = hl.dot(A[tile_m, tile_k], W[tile_k, tile_n], acc=acc)
        C[tile_m, tile_n] = acc.to(torch.bfloat16)
    return C


# %%
# From this many rows of A on, unpacking B once and running a bfloat16 GEMM
# is faster than unpacking B in the GEMM's K loop.  Measured on MI350 only,
# with N, K of 1280, 8192 (crossover between 128 and 256 rows) and 7168, 8192
# (at 256 rows); for 8192, 1024 the two are within 3% of each other from 1024
# to 4096 rows.  Other GPUs use the same threshold, unmeasured.
UNPACK_ONCE_MIN_M = 256


# %%
def split_k_chunks(M: int, N: int, K_half: int, programs: int) -> int:
    """
    Number of chunks of K for ``matmul_bf16_int4_halves_split_k``.

    The fewest chunks that make at least ``programs`` programs of 64 x 64
    output tiles, where a chunk is all of K or a power of two of at least 256
    rows of B.  ``int4_gemm`` asks for one program per compute unit of the
    device (256 on MI350, where the split was measured).
    """
    tiles = helion.cdiv(M, 64) * helion.cdiv(N, 64)
    choices = [1] + [
        K_half // chunk
        for chunk in (2**i for i in range(8, K_half.bit_length()))
        if K_half % chunk == 0
    ]
    wanted = [splits for splits in choices if splits * tiles >= programs]
    return min(wanted, default=max(choices))


# %%
def int4_gemm(A: Tensor, B: Tensor) -> Tensor:
    """
    BFloat16 x INT4 GEMM on the Triton backend, choosing the kernels by M.

    Args:
        A (Tensor): Input tensor of shape [M, K] in bfloat16 format.
        B (Tensor): Tensor of shape [K//2, N] in int8 format, packed by
            ``pack_int4_halves``.

    Returns:
        Tensor: Output tensor of shape [M, N] in bfloat16 format.
    """
    M, K = A.shape
    K_half, N = B.shape
    assert 2 * K_half == K, f"A has K = {K}, B packs {2 * K_half} rows"
    if M >= UNPACK_ONCE_MIN_M:
        return matmul_bf16(A, unpack_int4_halves(B).view(K, N))
    splits = split_k_chunks(M, N, K_half, helion.runtime.get_num_sm(A.device))
    return sum_partials(matmul_bf16_int4_halves_split_k(A, B, splits))


# %%
# TritonBench Wrapper
# -------------------


# %%
def int4_gemm_tritonbench(tb_op: object, x: torch.Tensor, w: torch.Tensor) -> Callable:
    """
    Wrapper for TritonBench compatibility.

    Args:
        tb_op: TritonBench operator instance
        x (torch.Tensor): Left input tensor in bfloat16 format.
        w (torch.Tensor): Right input tensor of shape [K, N] containing int4 values.
                          Packed two values per int8 byte before timing: rows
                          ``k`` and ``k + K/2`` per byte (``pack_int4_halves``)
                          on the Triton backend, rows ``2i`` and ``2i + 1`` on
                          the others.

    Returns:
        Callable: A function that performs the int4 gemm.
    """

    x_2d = x.reshape(-1, x.size(-1))
    if _get_backend() == "triton":
        # Rows k and k + K/2 in one byte, for int4_gemm.
        w_halves = pack_int4_halves(w)
        return lambda: int4_gemm(x_2d, w_halves)

    # Rows 2i and 2i + 1 in one byte, for matmul_bf16_int4.
    w_int8 = w.to(torch.int8)
    w_reshaped = w_int8.reshape(w.shape[0] // 2, 2, w.shape[1]).permute(1, 0, 2)
    w_packed = ((w_reshaped[0] & 0xF) | (w_reshaped[1] << 4)).to(torch.int8)

    def run_kernel() -> torch.Tensor:
        return matmul_bf16_int4(x_2d, w_packed)

    return run_kernel


# %%
# Verification Function
# ---------------------


# %%
def _pack_int4_matrix(unpacked: torch.Tensor) -> torch.Tensor:
    """
    Pack int4 matrix into int8 container with two values per byte.

    Args:
        unpacked (torch.Tensor): Tensor of shape [K, N] with values in [-8, 7].

    Returns:
        torch.Tensor: Packed tensor of shape [K//2, N] in int8 format.
    """
    k, n = unpacked.shape
    assert k % 2 == 0, "K dimension must be even for int4 packing"
    reshaped = unpacked.reshape(k // 2, 2, n).permute(1, 0, 2)
    return ((reshaped[0] & 0xF) | (reshaped[1] << 4)).to(torch.int8)


def pack_int4_halves(unpacked: torch.Tensor) -> torch.Tensor:
    """
    Pack an int4 matrix for ``int4_gemm``: rows ``k`` and ``k + K//2`` share a byte.

    Args:
        unpacked (torch.Tensor): Integer tensor of shape [K, N] with values in [-8, 7].

    Returns:
        torch.Tensor: Packed tensor of shape [K//2, N] in int8 format, holding row
        ``k`` in its low and row ``k + K//2`` in its high nibble.
    """
    k, n = unpacked.shape
    assert k % 2 == 0, "K dimension must be even for int4 packing"
    w = unpacked.to(torch.int8)
    lo, hi = w[: k // 2], w[k // 2 :]
    return ((lo & 0xF) | (hi << 4)).to(torch.int8)


def _unpack_int4_matrix(packed: torch.Tensor) -> torch.Tensor:
    """
    Unpack an int4 matrix stored as two 4-bit values per int8 byte.

    Args:
        packed (torch.Tensor): Packed tensor of shape [K//2, N] in int8 format.

    Returns:
        torch.Tensor: Unpacked tensor of shape [K, N] in int8 format.
    """
    b_lo = ((packed << 4) >> 4).to(torch.int8)
    b_hi = (packed >> 4).to(torch.int8)
    stacked = torch.stack([b_lo, b_hi], dim=1)
    return stacked.reshape(packed.shape[0] * 2, packed.shape[1])


def reference_matmul_bf16_int4(A: Tensor, B_packed: Tensor) -> Tensor:
    """
    Reference implementation that unpacks the int4 weights and performs matmul.

    Args:
        A (Tensor): Input tensor in bfloat16 format.
        B_packed (Tensor): Packed int4 tensor.

    Returns:
        Tensor: Output tensor in bfloat16 format.
    """
    B_unpacked = _unpack_int4_matrix(B_packed).to(torch.bfloat16)
    return torch.matmul(A, B_unpacked)


def check(m: int, k: int, n: int) -> None:
    """
    Test the INT4 GEMM implementation using the run_example utility.

    Args:
        m (int): Number of rows in the left input matrix.
        k (int): Shared dimension (must be even).
        n (int): Number of columns in the right input matrix.
    """
    A = torch.randn(m, k, dtype=torch.bfloat16, device=DEVICE)
    B_unpacked = torch.randint(-8, 8, (k, n), dtype=torch.int8, device=DEVICE)
    B_packed = _pack_int4_matrix(B_unpacked)
    run_example(
        matmul_bf16_int4,
        reference_matmul_bf16_int4,
        (A, B_packed),
        rtol=2e-1,
        atol=1.0,
    )
    print(f"Test passed for shapes: M={m}, K={k}, N={n}")


def check_int4_gemm(m: int, k: int, n: int) -> None:
    """
    Test ``int4_gemm`` (Triton backend) using the run_example utility.

    Args:
        m (int): Number of rows in the left input matrix.
        k (int): Shared dimension (must be even).
        n (int): Number of columns in the right input matrix.
    """
    A = torch.randn(m, k, dtype=torch.bfloat16, device=DEVICE)
    B_unpacked = torch.randint(-8, 8, (k, n), dtype=torch.int8, device=DEVICE)
    B_halves = pack_int4_halves(B_unpacked)
    run_example(
        lambda A, _: int4_gemm(A, B_halves),
        reference_matmul_bf16_int4,
        (A, _pack_int4_matrix(B_unpacked)),
        kernel_name="int4_gemm",
        rtol=2e-1,
        atol=1.0,
    )
    print(f"int4_gemm test passed for shapes: M={m}, K={k}, N={n}")


# %%
# Main Function
# -------------


# %%
def main() -> None:
    """
    Main function to run tests with different matrix sizes.
    """
    shapes = [(1, 8192, 7168), (4, 8192, 7168), (8192, 8192, 8192)]
    for shape in shapes:
        check(*shape)
    if _get_backend() == "triton":
        for shape in shapes:
            check_int4_gemm(*shape)


# %%
# Run Example
# -----------

# %%
if __name__ == "__main__":
    main()
