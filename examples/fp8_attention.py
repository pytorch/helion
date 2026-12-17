"""
FP8 Attention Example
=====================
This example demonstrates how to implement a scaled dot-product attention using FP8 precision in Helion.
"""

# %%
# Imports
# -------

# %%
from __future__ import annotations

import math
from typing import Callable

import torch

import helion
from helion._testing import DEVICE
from helion._testing import HALF_DTYPE
from helion._testing import run_example
import helion.language as hl
from helion.runtime.settings import _get_backend


# %%
# fast_math: the Triton backend lowers torch.exp2 to the hardware tl.exp2
# (results below 2**-126 flush to zero, far below fp8's smallest value), the
# output normalization to the approximate divide, and the row max to
# tl.max / tl.maximum without NaN propagation.
@helion.kernel(static_shapes=True, fast_math=True)
def fp8_attention_kernel(
    q: torch.Tensor,  # [batch*heads, seq, dim]
    k: torch.Tensor,  # [batch*heads, seq, dim]
    v: torch.Tensor,  # [batch*heads, dim, seq] - a transposed view
    batch: int,
    heads: int,
) -> torch.Tensor:
    """
    Computes scaled dot-product attention using FP8 precision.
    Implements the attention with FP8 tensors for improved performance and memory efficiency.
    Args:
        q: Query tensor of shape [batch*heads, seq, dim] in FP8 format
        k: Key tensor of shape [batch*heads, seq, dim] in FP8 format
        v: Value tensor of shape [batch*heads, dim, seq] in FP8 format; any
            strides (preprocess_fp8_attention_inputs passes a transposed view)
        batch: Number of batches
        heads: Number of attention heads
    Returns:
        Output tensor of shape [batch, heads, seq_len, head_dim] in FP8 format
    """
    batch_heads = q.size(0)
    seq_len = q.size(1)
    head_dim = q.size(2)
    # Output tensor with 4D shape in FP8 format
    out = torch.empty(
        [batch, heads, seq_len, head_dim], dtype=torch.float8_e4m3fn, device=q.device
    )
    # Scale factor for attention
    sm_scale = 1.0 / math.sqrt(float(head_dim))
    # Triton kernel multiplies sm_scale by 1.44269504 (1/log(2)) for exp2
    sm_scale = sm_scale * 1.44269504
    # One program per (batch*head, query tile).  The batch*head tile has
    # block size 1, so tile_bh.begin is a scalar index and the tiles below
    # stay 2-D.  At long sequences the query tiles of a head should run on
    # consecutive programs, which then share its K and V in the cache; the
    # autotuner reaches that order through loop_orders, l2_groupings and
    # xcd_remap.
    for tile_bh, tile_m in hl.tile([batch_heads, seq_len], block_size=[1, None]):
        # Calculate batch and head indices
        b = tile_bh.begin // heads
        h = tile_bh.begin % heads
        # Initialize for online softmax
        m_i = hl.full([tile_m], float("-inf"), dtype=torch.float32)
        l_i = hl.full([tile_m], 0.0, dtype=torch.float32)
        acc = hl.zeros([tile_m, head_dim], dtype=torch.float32)
        # Load query tile - keep in FP8
        q_tile = q[tile_bh.begin, tile_m, :]  # [tile_m, dim]
        # Compute attention scores for all keys
        for tile_n in hl.tile(seq_len):
            # Load key tile and transpose for Q @ K^T
            k_tile = k[tile_bh.begin, tile_n, :]  # [tile_n, dim] - keep in FP8
            k_tile_t = k_tile.transpose(0, 1)  # [dim, tile_n]
            # Compute Q @ K^T with FP8 inputs, result in FP32
            qk = hl.dot(q_tile, k_tile_t)  # [tile_m, tile_n]
            # Max of the unscaled scores; the scale is positive, so it
            # commutes with the max
            qk_max = torch.amax(qk, dim=-1)  # [tile_m]
            # Update the running max of the scaled scores
            m_new = torch.maximum(m_i, qk_max * sm_scale)
            # Scale and shift by the max in one multiply-add per score, then
            # use exp2 to match Triton kernel's implementation
            # Note: Triton kernel already multiplies sm_scale by 1.44269504
            p = torch.exp2(qk * sm_scale - m_new[:, None])  # [tile_m, tile_n]
            # Sum of exponentials for this block
            l_ij = torch.sum(p, dim=-1)  # [tile_m]
            # Update accumulators with correction factor
            # Correction factor for previous blocks
            alpha = torch.exp2(m_i - m_new)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, None]
            # Load values - V is [dim, seq]
            v_tile = v[tile_bh.begin, :, tile_n]  # [dim, tile_n] - keep in FP8
            # Convert p to FP8 for FP8 GEMM
            p_fp8 = p.to(v.dtype)  # Convert to same FP8 type as V
            # Accumulate attention @ V with FP8 GEMM
            # v_tile is [dim, tile_n], we need to transpose for P @ V^T
            v_t = v_tile.t()  # [tile_n, dim]
            acc = hl.dot(p_fp8, v_t, acc=acc)  # [tile_m, dim]

            # Update max tracker
            m_i = m_new
        # Final normalization
        acc = acc / l_i[:, None]
        # Convert to FP8 before writing to output
        # pyrefly: ignore [unsupported-operation]
        out[b, h, tile_m, :] = acc.to(torch.float8_e4m3fn)
    return out


# %%
# The Pallas backend takes the loop form below: one program per batch*head,
# which walks its query tiles in a device loop and keeps the whole output in
# VMEM.  Over the root above, Pallas blocks ``out`` by the query tile alone
# (``b`` and ``h``, computed from ``tile_bh.begin``, leave the batch and head
# dims whole), so the programs of all heads share each output block, and
# each one's write-back of the whole block carries stale rows over the other
# heads' (a TPU pipeline does not support coming back to an output block
# once a program has left it; KNOWN_GAPS.md,
# pallas-output-block-revisited-after-other-blocks).
@helion.kernel(
    # Known collapse: the query tiles under ``hl.grid`` run one after another
    # in each batch*head's program.  Pallas needs this form (above); the
    # other backends take the root of ``fp8_attention_kernel``.
    ignore_warnings=[helion.exc.NestedTileUnderGridCollapse],
    static_shapes=True,
)
def _fp8_attention_kernel_pallas(
    q: torch.Tensor,  # [batch*heads, seq, dim]
    k: torch.Tensor,  # [batch*heads, seq, dim]
    v: torch.Tensor,  # [batch*heads, dim, seq] - a transposed view
    batch: int,
    heads: int,
) -> torch.Tensor:
    """
    ``fp8_attention_kernel`` for the Pallas backend: the same arguments and
    result, the batch*heads on the grid and the query tiles in a device loop.
    """
    batch_heads = q.size(0)
    seq_len = q.size(1)
    head_dim = q.size(2)
    # Output tensor with 4D shape in FP8 format
    out = torch.empty(
        [batch, heads, seq_len, head_dim], dtype=torch.float8_e4m3fn, device=q.device
    )
    # Scale factor for attention
    sm_scale = 1.0 / math.sqrt(float(head_dim))
    # Triton kernel multiplies sm_scale by 1.44269504 (1/log(2)) for exp2
    sm_scale = sm_scale * 1.44269504
    # Process each batch*head in parallel
    for bh in hl.grid(batch_heads):
        # Calculate batch and head indices
        b = bh // heads
        h = bh % heads
        # Process each query position
        for tile_m in hl.tile(seq_len):
            # Initialize for online softmax
            m_i = hl.full([tile_m], float("-inf"), dtype=torch.float32)
            l_i = hl.full([tile_m], 0.0, dtype=torch.float32)
            acc = hl.zeros([tile_m, head_dim], dtype=torch.float32)
            # Load query tile - keep in FP8
            q_tile = q[bh, tile_m, :]  # [tile_m, dim]
            # Compute attention scores for all keys
            for tile_n in hl.tile(seq_len):
                # Load key tile and transpose for Q @ K^T
                k_tile = k[bh, tile_n, :]  # [tile_n, dim] - keep in FP8
                k_tile_t = k_tile.transpose(0, 1)  # [dim, tile_n]
                # Compute Q @ K^T with FP8 inputs, result in FP32
                qk = hl.dot(q_tile, k_tile_t)  # [tile_m, tile_n]
                # Scale QK scores first
                qk_scaled = qk * sm_scale  # [tile_m, tile_n]
                # Compute max of scaled scores
                qk_max = torch.amax(qk_scaled, dim=-1)  # [tile_m]
                # Update global max
                m_new = torch.maximum(m_i, qk_max)
                # Shift by max for numerical stability
                qk_shifted = qk_scaled - m_new[:, None]
                # Use exp2 to match Triton kernel's implementation
                # Note: Triton kernel already multiplies sm_scale by 1.44269504
                p = torch.exp2(qk_shifted)  # [tile_m, tile_n]
                # Sum of exponentials for this block
                l_ij = torch.sum(p, dim=-1)  # [tile_m]
                # Update accumulators with correction factor
                # Correction factor for previous blocks
                alpha = torch.exp2(m_i - m_new)
                l_i = l_i * alpha + l_ij
                acc = acc * alpha[:, None]
                # Load values - V is [dim, seq]
                v_tile = v[bh, :, tile_n]  # [dim, tile_n] - keep in FP8
                # Convert p to FP8 for FP8 GEMM
                p_fp8 = p.to(v.dtype)  # Convert to same FP8 type as V
                # Accumulate attention @ V with FP8 GEMM
                # v_tile is [dim, tile_n], we need to transpose for P @ V^T
                v_t = v_tile.t()  # [tile_n, dim]
                acc = hl.dot(p_fp8, v_t, acc=acc)  # [tile_m, dim]

                # Update max tracker
                m_i = m_new
            # Final normalization
            acc = acc / l_i[:, None]
            # Convert to FP8 before writing to output
            # pyrefly: ignore [unsupported-operation]
            out[b, h, tile_m, :] = acc.to(torch.float8_e4m3fn)
    return out


# The loop form on the Pallas backend, the root form elsewhere.  An alias (not
# a wrapper fn) keeps ``fp8_attention_kernel`` a Kernel.
if _get_backend() == "pallas":
    fp8_attention_kernel = _fp8_attention_kernel_pallas


# %%
def preprocess_fp8_attention_inputs(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Preprocesses attention inputs by converting them to FP8 format and reshaping.
    Args:
        q: Query tensor of shape [batch, heads, seq_len, head_dim]
        k: Key tensor of shape [batch, heads, seq_len, head_dim]
        v: Value tensor of shape [batch, heads, seq_len, head_dim]
    Returns:
        Tuple of (q_fp8, k_fp8, v_fp8) where:
            - q_fp8: Query tensor in FP8 format with shape [batch*heads, seq_len, head_dim]
            - k_fp8: Key tensor in FP8 format with shape [batch*heads, seq_len, head_dim]
            - v_fp8: Value tensor in FP8 format with shape [batch*heads, head_dim, seq_len],
              a transposed view (for a contiguous v its memory stays
              [batch*heads, seq_len, head_dim])
    """
    q_fp8 = q.to(torch.float8_e4m3fn)
    k_fp8 = k.to(torch.float8_e4m3fn)
    v = v.permute(0, 1, 3, 2)
    v_fp8 = v.to(torch.float8_e4m3fn)
    batch, heads, seq_len, head_dim = q.shape
    q_fp8_reshaped = q_fp8.reshape(batch * heads, seq_len, head_dim)
    k_fp8_reshaped = k_fp8.reshape(batch * heads, seq_len, head_dim)
    v_fp8_reshaped = v_fp8.reshape(batch * heads, head_dim, seq_len)
    return q_fp8_reshaped, k_fp8_reshaped, v_fp8_reshaped


# %%
def fp8_attention_tritonbench(
    tb_op: object, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> Callable[[], torch.Tensor]:
    """
    Creates a callable function for benchmarking FP8 attention with tritonbench.
    Preprocesses inputs and returns a lambda function that calls the FP8 attention kernel.
    Args:
        tb_op: TritonBench operator instance
        q: Query tensor of shape [batch, heads, seq_len, head_dim]
        k: Key tensor of shape [batch, heads, seq_len, head_dim]
        v: Value tensor of shape [batch, heads, seq_len, head_dim]
    Returns:
        A callable function that executes the FP8 attention kernel
    """
    batch, heads, seq_len, head_dim = q.shape
    q_fp8, k_fp8, v_fp8 = preprocess_fp8_attention_inputs(q, k, v)
    # Return lambda that calls the kernel - preprocessing is done outside.
    # This matches the tritonbench kernel timing measurement setup.
    return lambda: fp8_attention_kernel(q_fp8, k_fp8, v_fp8, batch, heads)


# %%
def fp8_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """End-to-end FP8 attention: preprocess bf16 (q,k,v) and run the kernel.

    Tensor-returning entry point used by `benchmarks/run_tpu.py` (the
    harness expects `fn(*args) -> Tensor`, while `fp8_attention_tritonbench`
    returns a callable factory).
    """
    batch, heads, *_ = q.shape
    q_fp8, k_fp8, v_fp8 = preprocess_fp8_attention_inputs(q, k, v)
    return fp8_attention_kernel(q_fp8, k_fp8, v_fp8, batch, heads)


# %%
def _fp8_attention_pytorch_impl(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    batch: int,
    heads: int,
    seq_len: int,
    head_dim: int,
) -> torch.Tensor:
    """
    PyTorch implementation of FP8 attention for comparison with the kernel version.
    Like the kernel, it casts the softmax weights to FP8 relative to the row
    max (each in (0, 1]), accumulates their product with V in FP32 and divides
    by the FP32 sum of the unquantized weights.  Normalized weights cast to
    FP8 would underflow at long sequences: with 2048 equal scores each is
    2**-11, which rounds to zero (FP8's smallest subnormal is 2**-9).
    Args:
        q_fp8: Query tensor in FP8 format with shape [batch*heads, seq_len, head_dim]
        k_fp8: Key tensor in FP8 format with shape [batch*heads, seq_len, head_dim]
        v_fp8: Value tensor in FP8 format with shape [batch*heads, head_dim, seq_len]
        batch: Number of batches
        heads: Number of attention heads
        seq_len: Sequence length
        head_dim: Dimension of each attention head
    Returns:
        Output tensor of shape [batch, heads, seq_len, head_dim] in FP8 format
    """
    # The kernel's scale: 1/sqrt(head_dim) times 1/log(2), for exp2
    sm_scale = 1.0 / math.sqrt(float(head_dim)) * 1.44269504
    # torch._scaled_mm takes its scales as device scalars; fill them on the
    # device once per call (``torch.tensor(1.0, device=...)`` copies from the
    # host, which CUDA-graph capture refuses).
    one = torch.ones((), device=q_fp8.device, dtype=torch.float32)
    outputs = []
    for i in range(batch * heads):
        q_i = q_fp8[i]  # [seq, dim] - already FP8
        k_i = k_fp8[i]  # [seq, dim] - already FP8
        v_i = v_fp8[i]  # [dim, seq] - already FP8
        # For Q @ K^T using torch._scaled_mm
        # torch._scaled_mm requires column-major for second operand
        # k_i is [seq, dim], we need K^T as [dim, seq] in column-major
        # Direct conversion: k_i -> contiguous -> transpose view
        kt_fp8_col_major = k_i.contiguous().t()  # [dim, seq] in column-major

        # Q @ K^T using torch._scaled_mm
        qk = torch._scaled_mm(
            q_i,
            kt_fp8_col_major,
            one,
            one,
            use_fast_accum=False,
            out_dtype=torch.float32,
        )
        # Compute max before scaling (the scale is positive)
        qk_max = torch.amax(qk, dim=-1, keepdim=True)
        # Weights relative to the row max, in (0, 1], as the kernel's
        p = torch.exp2(qk * sm_scale - qk_max * sm_scale)
        # Step 2: Attention @ V using FP8
        # P is [seq, seq], V is [dim, seq]
        # We want P @ V^T = [seq, seq] @ [seq, dim] = [seq, dim]
        p_fp8 = p.to(torch.float8_e4m3fn)  # row-major [seq, seq]

        # v_i is [dim, seq], already FP8
        # Direct conversion: v_i -> contiguous -> transpose view
        vt_fp8_col_major = v_i.contiguous().t()  # [seq, dim] in column-major

        # P @ V^T using torch._scaled_mm, accumulated in FP32
        out_i = torch._scaled_mm(
            p_fp8,
            vt_fp8_col_major,
            one,
            one,
            use_fast_accum=False,
            out_dtype=torch.float32,
        )
        # Normalize by the FP32 sum of the unquantized weights
        out_i = out_i / p.sum(dim=-1, keepdim=True)
        out_i = out_i.to(torch.float8_e4m3fn)  # convert back to FP8 to match kernel
        outputs.append(out_i)
    # Stack and reshape back
    out_stacked = torch.stack(outputs, dim=0)  # [batch*heads, seq, dim]
    return out_stacked.reshape(batch, heads, seq_len, head_dim)


# %%
def fp8_attention_pytorch(
    q: torch.Tensor,  # [batch, heads, seq, dim]
    k: torch.Tensor,  # [batch, heads, seq, dim]
    v: torch.Tensor,  # [batch, heads, seq, dim]
) -> Callable[[], torch.Tensor]:
    """
    Baseline PyTorch implementation of FP8 attention using torch._scaled_mm.
    """
    batch, heads, seq_len, head_dim = q.shape
    q_fp8, k_fp8, v_fp8 = preprocess_fp8_attention_inputs(q, k, v)
    # Return lambda that calls the kernel - preprocessing is done outside.
    # This matches the Helion kernel timing measurement setup.
    return lambda: _fp8_attention_pytorch_impl(
        q_fp8, k_fp8, v_fp8, batch, heads, seq_len, head_dim
    )


# %%
def check(batch: int, heads: int, seq_len: int, head_dim: int) -> None:
    """
    Verifies the FP8 attention kernel implementation against the PyTorch reference implementation.
    Args:
        batch: Number of batches
        heads: Number of attention heads
        seq_len: Sequence length
        head_dim: Dimension of each attention head
    """
    torch.manual_seed(42)
    q = torch.randn(batch, heads, seq_len, head_dim, dtype=HALF_DTYPE, device=DEVICE)
    k = torch.randn(batch, heads, seq_len, head_dim, dtype=HALF_DTYPE, device=DEVICE)
    v = torch.randn(batch, heads, seq_len, head_dim, dtype=HALF_DTYPE, device=DEVICE)

    helion_fn = fp8_attention_tritonbench(None, q, k, v)
    pytorch_fn = fp8_attention_pytorch(q, k, v)
    run_example(
        helion_fn,
        pytorch_fn,
        (),
        atol=0.1,
        rtol=0.1,
    )


# %%
def main() -> None:
    """
    Main entry point that runs the FP8 attention kernel verification with different configurations.
    Tests with small, medium, and large attention configurations.
    """
    # TODO(adam-smnk): generalize to XPU
    check(1, 2, 128, 64)
    check(2, 4, 256, 64)
    check(4, 8, 512, 128)


# %%
if __name__ == "__main__":
    main()
