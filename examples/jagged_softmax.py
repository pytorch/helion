"""
Jagged Softmax Example
======================

This example demonstrates how to compute the softmax across each batch in a jagged tensor using Helion.
"""

# %%
# Imports
# -------

# %%
from __future__ import annotations

import itertools
from typing import Callable

import torch

import helion
from helion._testing import DEVICE
from helion._testing import run_example
from helion.autotuner import PowerOfTwoFragment
import helion.language as hl

# %%
# Reference Implementation
# ------------------------


# %%
def reference_jagged_softmax_pytorch(
    x_data: torch.Tensor,
    x_offsets: torch.Tensor,
) -> torch.Tensor:
    """
    PyTorch reference implementation for jagged softmax.

    Args:
        x_data: 2-D tensor holding all elements
        x_offsets: Offsets tensor for row indexing

    Returns:
        Tensor containing the per-batch softmax scores (same shape as x_data)
    """
    vals = []
    for i, j in itertools.pairwise(x_offsets):
        y = x_data[i:j]
        vals.append(torch.softmax(y, dim=0))
    return torch.cat(vals, dim=0)


# %%
# Jagged Softmax Kernel
# ---------------------


# %%
# fast_math: approximate exp and division.
@helion.kernel(fast_math=True)
def jagged_softmax_kernel(
    x_data: torch.Tensor,
    x_offsets: torch.Tensor,
) -> torch.Tensor:
    """
    Compute the per-batch softmax in a jagged tensor.

    Args:
        x_data: 2-D tensor of shape (total_elements, max_M) holding all elements
        x_offsets: (num_rows + 1) tensor. Row i is the slice
                   x_data[x_offsets[i] : x_offsets[i+1], :]; the rows must
                   cover x_data, from x_offsets[0] = 0 to
                   x_offsets[-1] = total_elements.

    Returns:
        2-D tensor of shape (total_elements, max_M), containing the per-batch softmax scores.
    """
    assert x_data.dtype in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ), "jagged_softmax_kernel needs floating-point values"
    N = x_data.size(0)
    num_rows, M = x_offsets.size(0) - 1, x_data.size(1)
    # The rows cover x_data and each (row, feature) tile below stores its
    # elements, so every element is written and no zero fill is needed.
    out = torch.empty(N * M, dtype=x_data.dtype, device=x_data.device)

    # flatten
    x_flat = x_data.view(-1)
    # The running maximum and sum in float32 for half-precision values.
    acc_dtype = torch.promote_types(x_data.dtype, torch.float32)

    # Rows per tile, one by default: a tile of several rows runs its sequence
    # loops to the longest of them, which pays off only for many short rows. A
    # tunable rather than a block size: the search floors a grid block size by
    # the batch (ConfigSpec.raise_grid_block_minimums), which would keep
    # one-row tiles out of it at large batches.
    rows_per_tile = hl.register_tunable("rows_per_tile", PowerOfTwoFragment(1, 128, 1))

    # Rows and feature tiles both form the launch grid: a batch of a few long
    # rows still gives the GPU many programs to run.
    for tile_b, tile_m in hl.tile([num_rows, M], block_size=[rows_per_tile, None]):
        starts = x_offsets[tile_b]
        ends = x_offsets[tile_b.index + 1]
        seqlens = ends - starts

        block_max = hl.full([tile_b, tile_m], float("-inf"), dtype=acc_dtype)
        block_L = hl.full([tile_b, tile_m], 0.0, dtype=acc_dtype)

        for tile_k in hl.jagged_tile(seqlens):
            base_indices = starts[:, None] + tile_k.index[None, :]
            flat_indices = base_indices[:, :, None] * M + tile_m.index[None, None, :]
            x_slice = hl.load(x_flat, [flat_indices])
            slice_max = x_slice.amax(dim=1)
            block_new_max = torch.maximum(block_max, slice_max)
            # Shift by 0 where every element so far is -inf, whose sum stays
            # 0, rather than by -inf (-inf - -inf is NaN).
            shift = torch.where(block_new_max == float("-inf"), 0.0, block_new_max)
            block_L *= torch.exp(block_max - shift)
            block_L += torch.exp(x_slice - shift[:, None, :]).sum(dim=1)
            block_max = block_new_max

        for tile_k in hl.jagged_tile(seqlens):
            base_indices = starts[:, None] + tile_k.index[None, :]
            flat_indices = base_indices[:, :, None] * M + tile_m.index[None, None, :]
            x_slice = hl.load(x_flat, [flat_indices])
            block_out = torch.exp(x_slice - block_max[:, None, :]) / block_L[:, None, :]
            hl.store(out, [flat_indices], block_out.to(x_data.dtype))

    return out.reshape(N, M)


# The tiled kernel, the module's ``jagged_softmax_kernel`` on the backends
# other than CuTe (chosen below).
_jagged_softmax_kernel_tiled = jagged_softmax_kernel


# %%
# The CuTe backend takes the kernel below, as the example first wrote it:
# only the rows on the launch grid, the features in a device loop inside each
# program. The tiled kernel above runs its jagged loops to the longest row of
# a tile of ``rows_per_tile`` rows, a max across threads whose count is a
# kernel argument, which CuTe does not lower. It has the tiled kernel's name,
# which names the code CuTe generates for it.
# fast_math: approximate exp and division.
@helion.kernel(fast_math=True)
def jagged_softmax_kernel(
    x_data: torch.Tensor,
    x_offsets: torch.Tensor,
) -> torch.Tensor:
    """Compute jagged softmax on CuTe with only rows on the launch grid."""
    assert x_data.dtype in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ), "jagged_softmax_kernel needs floating-point values"
    N = x_data.size(0)
    num_rows, M = x_offsets.size(0) - 1, x_data.size(1)
    out = torch.zeros(N * M, dtype=x_data.dtype, device=x_data.device)

    # flatten
    x_flat = x_data.view(-1)
    acc_dtype = torch.promote_types(x_data.dtype, torch.float32)

    for tile_b in hl.tile(num_rows):
        starts = x_offsets[tile_b]
        ends = x_offsets[tile_b.index + 1]
        seqlens = ends - starts

        for tile_m in hl.tile(M):
            block_max = hl.full([tile_b, tile_m], float("-inf"), dtype=acc_dtype)
            block_L = hl.full([tile_b, tile_m], 0.0, dtype=acc_dtype)

            for tile_k in hl.jagged_tile(seqlens):
                base_indices = starts[:, None] + tile_k.index[None, :]
                flat_indices = (
                    base_indices[:, :, None] * M + tile_m.index[None, None, :]
                )
                x_slice = hl.load(x_flat, [flat_indices])
                slice_max = x_slice.amax(dim=1)
                block_new_max = torch.maximum(block_max, slice_max)
                # A leading tile of -inf contributes zero to the denominator.
                shift = torch.where(block_new_max == float("-inf"), 0.0, block_new_max)
                block_L *= torch.exp(block_max - shift)
                block_L += torch.exp(x_slice - shift[:, None, :]).sum(dim=1)
                block_max = block_new_max

            for tile_k in hl.jagged_tile(seqlens):
                base_indices = starts[:, None] + tile_k.index[None, :]
                flat_indices = (
                    base_indices[:, :, None] * M + tile_m.index[None, None, :]
                )
                x_slice = hl.load(x_flat, [flat_indices])
                block_out = (
                    torch.exp(x_slice - block_max[:, None, :]) / block_L[:, None, :]
                )
                hl.store(out, [flat_indices], block_out.to(x_data.dtype))

    return out.reshape(N, M)


_jagged_softmax_kernel_cute = jagged_softmax_kernel

# The backend that HELION_BACKEND selects when this module is imported picks
# the module's ``jagged_softmax_kernel``. Rebinding the name (not a wrapper
# function) keeps it a Kernel.
jagged_softmax_kernel = (
    _jagged_softmax_kernel_cute
    if _jagged_softmax_kernel_cute.settings.backend == "cute"
    else _jagged_softmax_kernel_tiled
)


# %%
# Benchmark Wrapper
# -----------------


# %%
def jagged_softmax_tritonbench(
    tb_op: object, x: torch.Tensor, B: int, M: int, seqlen: int, sparsity: float
) -> Callable[[], torch.Tensor]:
    """
    Wrapper for tritonbench that matches the expected interface.

    Args:
        tb_op: TritonBench operator instance
        x: Nested tensor in jagged format with shape (B, *, M)
        B: Batch size (unused)
        M: Number of features (unused)
        seqlen: Maximum sequence length (unused)
        sparsity: Sparsity factor (unused)

    Returns:
        Callable that returns tensor of shape (N, M), where N = total number of rows in the jagged tensor
    """
    x_values = x._values
    # pyrefly: ignore [missing-attribute]
    x_offsets = x._offsets
    # The kernel reads x._offsets, not the x._lengths of a narrowed view, and
    # writes only the values that the offsets cover.
    covered = (
        x.is_contiguous()
        and int(x_offsets[0]) == 0
        # pyrefly: ignore [missing-attribute]
        and int(x_offsets[-1]) == x_values.size(0)
    )
    if not covered:
        raise ValueError("jagged_softmax_tritonbench needs offsets that cover x")
    return lambda: jagged_softmax_kernel(x_values, x_offsets)


# %%
# Main Function
# -------------


# %%
def main() -> None:
    """
    Main entry point for jagged softmax kernel verification.
    """
    num_rows, max_cols = 512, 64
    device = DEVICE

    lengths = torch.randint(1, max_cols + 1, (num_rows,), device=device)
    x_offsets = torch.cat(
        [torch.zeros(1, dtype=torch.long, device=device), torch.cumsum(lengths, dim=0)]
    )
    nnz = int(x_offsets[-1])
    M = 128  # number of features
    x_data = torch.randn(nnz, M, dtype=torch.float32, device=device)

    out_eager = reference_jagged_softmax_pytorch(x_data, x_offsets)
    out_hl = jagged_softmax_kernel(x_data, x_offsets)
    assert torch.allclose(out_eager, out_hl)

    run_example(
        lambda x, o: jagged_softmax_kernel(x, o),
        lambda x, o: reference_jagged_softmax_pytorch(x, o),
        (x_data, x_offsets),
    )


if __name__ == "__main__":
    main()
