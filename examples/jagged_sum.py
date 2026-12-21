"""
Jagged Sum Example
==================

This example demonstrates how to sum each row of a jagged tensor over its
sequence dimension using Helion.
"""

# %%
# Imports
# -------

# %%
from __future__ import annotations

from typing import Callable

import torch

import helion
from helion._testing import DEVICE
from helion._testing import run_example
from helion.autotuner import PowerOfTwoFragment
import helion.language as hl

# %%
# Jagged Sum Kernel
# -----------------


# %%
@helion.kernel()
def jagged_sum_kernel(
    x_data: torch.Tensor,
    x_offsets: torch.Tensor,
) -> torch.Tensor:
    """
    Compute the sum of each row in a jagged tensor over its sequence dimension.

    Args:
        x_data: 2-D tensor of shape (total_elements, M) holding all elements
        x_offsets: (num_rows + 1) tensor. Row i is the slice
                   x_data[x_offsets[i] : x_offsets[i+1], :]

    Returns:
        2-D tensor of shape (num_rows, M) containing the sum of jagged dimension.
    """
    M = x_data.shape[1]
    num_rows = x_offsets.size(0) - 1

    # Every (row, feature) tile below stores its sums, empty rows' zeros
    # included, so no zero fill is needed.
    out = torch.empty([num_rows, M], dtype=x_data.dtype, device=x_data.device)

    # Flatten x_data for easier indexing
    x_flat = x_data.view(-1)
    # Half-precision values add up in float32; float32, float64 and integer
    # values in their own dtype, which keeps integer sums exact.
    acc_dtype = (
        torch.float32
        if x_data.dtype in (torch.float16, torch.bfloat16)
        else x_data.dtype
    )

    # The sequence tile, shared by the accumulator and the loop over each row.
    block_k = hl.register_block_size(x_data.size(0))
    # Rows per tile, one by default: a tile of several rows runs its sequence
    # loop to the longest of them, which pays off only for many short rows. A
    # tunable rather than a block size: the search floors a grid block size by
    # the batch (ConfigSpec.raise_grid_block_minimums), which would keep
    # one-row tiles out of it at large batches.
    rows_per_tile = hl.register_tunable("rows_per_tile", PowerOfTwoFragment(1, 128, 1))

    # Rows and feature tiles both form the launch grid: a batch of a few long
    # rows still gives the GPU many programs to run.
    for tile_b, tile_m in hl.tile([num_rows, M], block_size=[rows_per_tile, None]):
        starts = x_offsets[tile_b]
        ends = x_offsets[tile_b.index + 1]
        nnz = ends - starts

        # Add whole tiles of elements in the loop and sum across the sequence
        # once after it, instead of a cross-lane sum in every iteration.
        acc = hl.zeros([tile_b, block_k, tile_m], dtype=acc_dtype)
        for tile_k in hl.tile(0, nnz.amax(), block_size=block_k):
            # Positions of a whole block, masked to each row's length. In ref
            # mode block_k is x_data.size(0) and tile_k stops at the loop's
            # end, so tile_k.index would not match acc's extent (acc then
            # spans all of x_data's rows: ref mode suits small inputs).
            k = tile_k.begin + hl.arange(block_k)
            flat_indices = (starts[:, None] + k[None, :])[:, :, None] * M
            flat_indices = flat_indices + tile_m.index[None, None, :]
            in_row = (k[None, :] < nnz[:, None])[:, :, None]
            acc = acc + hl.load(x_flat, [flat_indices], extra_mask=in_row)

        out[tile_b, tile_m] = acc.sum(dim=1).to(x_data.dtype)

    return out


# The tiled kernel, the module's ``jagged_sum_kernel`` on the backends other
# than CuTe (chosen below).
_jagged_sum_kernel_tiled = jagged_sum_kernel


# %%
# The CuTe backend takes the kernel below, as the example first wrote it:
# only the rows on the launch grid, the features in a device loop inside each
# program. The tiled kernel above bounds its sequence loop by ``nnz.amax()``
# over a tile of ``rows_per_tile`` rows, a combine across threads whose count
# is a kernel argument, which CuTe does not lower. It has the tiled kernel's
# name, which names the code CuTe generates for it.
@helion.kernel()
def jagged_sum_kernel(
    x_data: torch.Tensor,
    x_offsets: torch.Tensor,
) -> torch.Tensor:
    """Compute jagged sum on CuTe with only rows on the launch grid."""
    M = x_data.shape[1]
    num_rows = x_offsets.size(0) - 1

    out = torch.zeros([num_rows, M], dtype=x_data.dtype, device=x_data.device)

    # Flatten x_data for easier indexing
    x_flat = x_data.view(-1)
    # torch.sum promotes integral inputs to int64 inside each tile.
    acc_dtype = (
        torch.float32
        if x_data.dtype in (torch.float16, torch.bfloat16)
        else torch.int64
        if x_data.dtype
        in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.bool)
        else x_data.dtype
    )

    # Process rows in tiles
    for tile_b in hl.tile(num_rows):
        starts = x_offsets[tile_b]
        ends = x_offsets[tile_b.index + 1]
        nnz = ends - starts

        for tile_m in hl.tile(M):
            row_sums = hl.zeros([tile_b, tile_m], dtype=acc_dtype)

            for tile_k in hl.jagged_tile(nnz):
                base_indices = starts[:, None] + tile_k.index[None, :]
                flat_indices = (
                    base_indices[:, :, None] * M + tile_m.index[None, None, :]
                )
                x_slice = hl.load(x_flat, [flat_indices])
                row_sums = row_sums + x_slice.to(acc_dtype).sum(dim=1)

            out[tile_b, tile_m] = row_sums.to(x_data.dtype)

    return out


_jagged_sum_kernel_cute = jagged_sum_kernel

# The backend that HELION_BACKEND selects when this module is imported picks
# the module's ``jagged_sum_kernel``. Rebinding the name (not a wrapper
# function) keeps it a Kernel.
jagged_sum_kernel = (
    _jagged_sum_kernel_cute
    if _jagged_sum_kernel_cute.settings.backend == "cute"
    else _jagged_sum_kernel_tiled
)


# %%
# Reference Implementation
# ------------------------


# %%
def reference_jagged_sum_kernel_pytorch(
    x_data: torch.Tensor,
    x_offsets: torch.Tensor,
) -> torch.Tensor:
    """
    PyTorch reference implementation for jagged sum.

    Args:
        x_data: 2-D tensor holding all elements
        x_offsets: Offsets tensor for row indexing

    Returns:
        Tensor containing the sum of each row
    """
    num_rows = x_offsets.numel() - 1
    M = x_data.size(1)
    out = torch.zeros((num_rows, M), dtype=x_data.dtype, device=x_data.device)
    for i in range(num_rows):
        start = int(x_offsets[i])
        end = int(x_offsets[i + 1])
        if end > start:
            out[i, :] = x_data[start:end, :].sum(dim=0)
    return out


# %%
# Benchmark Wrapper
# -----------------


# %%
def jagged_sum_tritonbench(
    tb_op: object, x: torch.Tensor, B: int, M: int, seqlen: int, sparsity: float
) -> Callable[[], torch.Tensor]:
    """
    Wrapper for tritonbench that matches the expected interface.

    Args:
        tb_op: TritonBench operator instance
        x: Nested tensor in jagged format with shape (B, *, M)
        B: Batch size
        M: Number of features
        seqlen: Maximum sequence length
        sparsity: Sparsity factor (not used)

    Returns:
        Callable that returns tensor of shape (B, M) with sums per row and feature
    """
    # The kernel reads x._offsets, not the x._lengths of a narrowed view.
    if not x.is_contiguous():
        raise ValueError("jagged_sum_tritonbench needs a contiguous x")
    x_values = x._values
    # pyrefly: ignore [missing-attribute]
    x_offsets = x._offsets

    return lambda: jagged_sum_kernel(x_values, x_offsets)


# %%
# Helper function to create test data
# -----------------------------------


# %%
def create_test_jagged_tensor(
    B: int,
    M: int,
    max_seqlen: int,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create test jagged tensor data."""

    # Generate random sequence lengths
    seq_lengths = torch.randint(1, max_seqlen + 1, (B,), device=device)

    # Create offsets
    x_offsets = torch.cat(
        [
            torch.zeros(1, dtype=torch.long, device=device),
            torch.cumsum(seq_lengths, dim=0),
        ]
    )

    # Create values
    nnz = int(x_offsets[-1])
    x_data = torch.randn(nnz, M, dtype=dtype, device=device)

    return x_data, x_offsets


# %%
# Main Function
# -------------


# %%
def main() -> None:
    """
    Main entry point that runs the jagged sum kernel verification.

    Creates test data with random jagged tensors, then compares
    the kernel implementation against the PyTorch reference implementation.
    """
    B, M, max_seqlen = 8, 128, 64
    device = DEVICE

    x_data, x_offsets = create_test_jagged_tensor(
        B, M, max_seqlen, device, dtype=torch.float32
    )

    run_example(
        lambda x, o: jagged_sum_kernel(x, o),
        lambda x, o: reference_jagged_sum_kernel_pytorch(x, o),
        (x_data, x_offsets),
    )


if __name__ == "__main__":
    main()
