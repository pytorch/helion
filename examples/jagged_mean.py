"""
Jagged Mean Example
===================

This example demonstrates how to compute the mean of each row in a jagged tensor
with variable features per row using Helion.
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
# Jagged Mean Kernel
# ------------------


# %%
# fast_math: approximate division by each row's length.
@helion.kernel(fast_math=True)
def jagged_mean_kernel(
    x_data: torch.Tensor,
    x_offsets: torch.Tensor,
    x_feature_counts: torch.Tensor,  # [num_rows] - number of features per row
    max_M: int,  # Maximum number of features
) -> torch.Tensor:
    """
    Compute the mean of each row in a jagged tensor with variable features per row.

    Args:
        x_data: 2-D tensor of shape (total_elements, max_M) holding all elements
        x_offsets: (num_rows + 1) tensor. Row i is the slice
                   x_data[x_offsets[i] : x_offsets[i+1], :]
        x_feature_counts: (num_rows) tensor. Number of valid features for each row
        max_M: Maximum number of features

    Returns:
        2-D tensor of shape (num_rows, max_M) containing the mean of each row.
        Invalid features (beyond x_feature_counts[i]) are set to 0.
    """
    # Floating-point values only (torch.mean rejects integers too): an integer
    # output would truncate each mean.
    assert x_data.is_floating_point(), "jagged_mean_kernel needs floating-point values"
    num_rows = x_offsets.size(0) - 1

    # Every (row, feature) tile below stores its means, zeros included, so no
    # zero fill is needed.
    out = torch.empty([num_rows, max_M], dtype=x_data.dtype, device=x_data.device)

    # Flatten x_data for easier indexing
    x_flat = x_data.view(-1)
    # Sums and the division by each row's length in float32 for half-precision
    # values (float64 stays float64).
    acc_dtype = torch.promote_types(x_data.dtype, torch.float32)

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
    for tile_b, tile_m in hl.tile([num_rows, max_M], block_size=[rows_per_tile, None]):
        starts = x_offsets[tile_b]
        ends = x_offsets[tile_b.index + 1]
        nnz = ends - starts
        feature_counts = x_feature_counts[tile_b]
        # A row whose valid features all lie before this feature tile reads
        # none of its elements.
        nnz_read = torch.where(feature_counts > tile_m.begin, nnz, 0)

        # Add whole tiles of elements in the loop and sum across the sequence
        # once after it, instead of a cross-lane sum in every iteration.
        acc = hl.zeros([tile_b, block_k, tile_m], dtype=acc_dtype)
        for tile_k in hl.tile(0, nnz_read.amax(), block_size=block_k):
            # Positions of a whole block, masked to each row's length. In ref
            # mode block_k is x_data.size(0) and tile_k stops at the loop's
            # end, so tile_k.index would not match acc's extent (acc then
            # spans all of x_data's rows: ref mode suits small inputs).
            k = tile_k.begin + hl.arange(block_k)
            flat_indices = (starts[:, None] + k[None, :])[:, :, None] * max_M
            flat_indices = flat_indices + tile_m.index[None, None, :]
            in_row = (k[None, :] < nnz_read[:, None])[:, :, None]
            acc = acc + hl.load(x_flat, [flat_indices], extra_mask=in_row)
        row_sums = acc.sum(dim=1)

        nnz_expanded = nnz.to(acc_dtype)[:, None]
        # Features past a row's count, and rows without elements, are zero.
        valid = (nnz_expanded > 0) & (tile_m.index[None, :] < feature_counts[:, None])
        result = torch.where(valid, row_sums / nnz_expanded, 0.0)
        out[tile_b, tile_m] = result

    return out


# The tiled kernel, the module's ``jagged_mean_kernel`` on the backends other
# than CuTe (chosen below).
_jagged_mean_kernel_tiled = jagged_mean_kernel


# %%
# The CuTe backend takes the kernel below, as the example first wrote it but
# for its dtype assert: only the rows on the launch grid, the valid features
# in a jagged device loop inside each program. The tiled kernel above bounds
# its sequence loop by ``nnz_read.amax()`` over a tile of ``rows_per_tile``
# rows, a combine across threads whose count is a kernel argument, which CuTe
# does not lower. It has the tiled kernel's name, which names CuTe's code for it.
# fast_math: approximate division by each row's length.
@helion.kernel(fast_math=True)
def jagged_mean_kernel(
    x_data: torch.Tensor,
    x_offsets: torch.Tensor,
    x_feature_counts: torch.Tensor,  # [num_rows] - number of features per row
    max_M: int,  # Maximum number of features
) -> torch.Tensor:
    """
    ``jagged_mean_kernel`` for the CuTe backend, with only the rows on the
    launch grid: the same arguments and result, but half-precision values add
    up in their own dtype (KNOWN_GAPS.md,
    cute-jagged-example-kernels-statistics).
    """
    # Floating-point values only (torch.mean rejects integers too), checked
    # on the host by dtype, a form CuTe's flatten_nested_reductions accepts.
    assert x_data.dtype in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ), "jagged_mean_kernel needs floating-point values"
    num_rows = x_offsets.size(0) - 1

    out = torch.zeros([num_rows, max_M], dtype=x_data.dtype, device=x_data.device)

    # Flatten x_data for easier indexing
    x_flat = x_data.view(-1)

    # Process rows in tiles
    for tile_b in hl.tile(num_rows):
        starts = x_offsets[tile_b]
        ends = x_offsets[tile_b.index + 1]
        nnz = ends - starts
        feature_counts = x_feature_counts[tile_b]

        for tile_m in hl.jagged_tile(feature_counts):
            row_sums = hl.zeros([tile_b, tile_m], dtype=x_data.dtype)

            for tile_k in hl.jagged_tile(nnz):
                flat_indices = (starts[:, None] + tile_k.index[None, :])[
                    :, :, None
                ] * max_M
                flat_indices = flat_indices + tile_m.index[None, None, :]

                x_slice = hl.load(x_flat, [flat_indices])
                row_sums = row_sums + x_slice.sum(dim=1)

            nnz_float = nnz.to(x_data.dtype)
            nnz_expanded = nnz_float[:, None]
            result = torch.where(nnz_expanded > 0, row_sums / nnz_expanded, 0.0)
            out[tile_b, tile_m] = result

    return out


_jagged_mean_kernel_cute = jagged_mean_kernel

# The backend that HELION_BACKEND selects when this module is imported picks
# the module's ``jagged_mean_kernel``. Rebinding the name (not a wrapper
# function) keeps it a Kernel.
jagged_mean_kernel = (
    _jagged_mean_kernel_cute
    if _jagged_mean_kernel_cute.settings.backend == "cute"
    else _jagged_mean_kernel_tiled
)


# %%
# Reference Implementation
# ------------------------


# %%
def reference_jagged_mean_kernel_pytorch(
    x_data: torch.Tensor,
    x_offsets: torch.Tensor,
    x_feature_counts: torch.Tensor,
    max_M: int,
) -> torch.Tensor:
    """
    PyTorch reference implementation for jagged mean with variable features.

    Args:
        x_data: 2-D tensor holding all elements
        x_offsets: Offsets tensor for row indexing
        x_feature_counts: Number of valid features per row
        max_M: Maximum number of features

    Returns:
        Tensor containing the mean of each row
    """
    num_rows = x_offsets.numel() - 1
    out = torch.zeros((num_rows, max_M), dtype=x_data.dtype, device=x_data.device)
    for i in range(num_rows):
        start = int(x_offsets[i])
        end = int(x_offsets[i + 1])
        num_features = int(x_feature_counts[i])
        if end > start and num_features > 0:
            out[i, :num_features] = x_data[start:end, :num_features].mean(dim=0)
    return out


# %%
# Benchmark Wrapper
# -----------------


# %%
def jagged_mean_tritonbench(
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
        Callable that returns tensor of shape (B, M) with mean values per row and feature
    """
    # The kernel reads x._offsets, not the x._lengths of a narrowed view.
    if not x.is_contiguous():
        raise ValueError("jagged_mean_tritonbench needs a contiguous x")
    x_values = x._values
    # pyrefly: ignore [missing-attribute]
    x_offsets = x._offsets

    feature_counts = torch.full(
        (B,),
        M,
        dtype=torch.int32,
        # pyrefly: ignore [missing-attribute]
        device=x_values.device,
    )
    return lambda: jagged_mean_kernel(x_values, x_offsets, feature_counts, M)


# %%
# Main Function
# -------------


# %%
def main() -> None:
    """
    Main entry point that runs the jagged mean kernel verification.

    Creates test data with random jagged tensors and feature counts, then compares
    the kernel implementation against the PyTorch reference implementation.
    """
    num_rows, max_cols = 32, 64
    device = DEVICE

    lengths = torch.randint(1, max_cols + 1, (num_rows,), device=device)
    x_offsets = torch.cat(
        [torch.zeros(1, dtype=torch.long, device=device), torch.cumsum(lengths, dim=0)]
    )
    nnz = int(x_offsets[-1])
    M = 8  # number of features
    x_data = torch.randn(nnz, M, dtype=torch.float32, device=device)
    feature_counts = torch.randint(
        1, M + 1, (num_rows,), dtype=torch.int32, device=device
    )

    run_example(
        lambda x, o, fc, m: jagged_mean_kernel(x, o, fc, m),
        lambda x, o, fc, m: reference_jagged_mean_kernel_pytorch(x, o, fc, m),
        (x_data, x_offsets, feature_counts, M),
    )


if __name__ == "__main__":
    main()
