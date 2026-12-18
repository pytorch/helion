"""
Sum Reduction Example
=====================

This example demonstrates how to implement a sum reduction operation along the last dimension using Helion.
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
import helion.language as hl

# %%
# Sum Kernel
# ----------


# %%
@helion.kernel()
def sum_kernel(x: torch.Tensor) -> torch.Tensor:
    """
    Sums a 2D tensor along the last dimension.

    Args:
        x: Input tensor of shape [M, N]

    Returns:
        Output tensor of shape [M] containing the sum of each row. Boolean and
        integer inputs narrower than 32 bits sum to int32, where ``torch.sum``
        gives int64, a dtype that not every backend takes (Pallas refuses
        int64 tensors); every other input sums to its own dtype.
    """
    m, n = x.shape
    narrow = (torch.bool, torch.uint8, torch.int8, torch.int16, torch.uint16)
    out_dtype = torch.int32 if x.dtype in narrow else x.dtype
    out = torch.empty([m], dtype=out_dtype, device=x.device)

    for tile_m in hl.tile(m):
        out[tile_m] = x[tile_m, :].sum(-1)

    return out


# %%
# Summing a Long 1D Tensor
# ------------------------


# %%
# ``sum_kernel`` gives each program whole rows, so a 1D tensor summed as one
# ``[1, n]`` row is read by a single program on one compute unit, however long
# it is. Past this many elements, ``sum_1d`` splits the sum across programs.
SPLIT_MIN_NUMEL = 32768


# %%
def sum_1d(x: torch.Tensor) -> torch.Tensor:
    """
    Sums all elements of a 1D tensor with ``sum_kernel``.

    A tensor longer than ``SPLIT_MIN_NUMEL`` elements is summed in two launches
    of ``sum_kernel``: it first sums ``x`` viewed as ``splits`` rows (a power of
    two near ``n / 4096``, from 16 to 512), which many programs read in
    parallel, and then sums those partial sums. Elements beyond the last full
    row are concatenated to the partial sums, one more launch between the two.
    Only float32 and float64 tensors are split, whose partial sums keep their
    dtype: ``sum_kernel`` rounds a half-precision tensor's partial sums to its
    dtype, which would lose precision, so such a tensor is summed in one launch
    as before, and so are integer and boolean tensors.

    Args:
        x: Input tensor of shape [n]

    Returns:
        A 0-dimensional tensor holding the sum of ``x``
    """
    (n,) = x.shape
    if n <= SPLIT_MIN_NUMEL or x.dtype not in (torch.float32, torch.float64):
        return sum_kernel(x.view(1, n)).squeeze()
    splits = min(512, max(16, helion.next_power_of_2(n // 4096)))
    row = n // splits
    partials = sum_kernel(x[: splits * row].view(splits, row))
    if splits * row != n:
        partials = torch.cat([partials, x[splits * row :]])
    return sum_kernel(partials.view(1, -1)).squeeze()


# %%
# Benchmark Wrapper
# -----------------


# %%
def sum_tritonbench(tb_op: object, x: torch.Tensor) -> Callable[[], torch.Tensor]:
    """
    Wrapper for tritonbench that handles 1D input.

    Args:
        tb_op: TritonBench operator instance
        x: Input tensor (1D or 2D)

    Returns:
        Callable that returns sum of the tensor along the last dimension
    """

    def compute_sum() -> torch.Tensor:
        if x.ndim == 1:
            return sum_1d(x)
        return sum_kernel(x)

    return compute_sum


# %%
# Verification Function
# ---------------------


# %%
def check(m: int, n: int) -> None:
    """
    Verify the sum kernel implementation against PyTorch's native sum function.

    Args:
        m: First dimension of the test tensor
        n: Second dimension of the test tensor
    """
    x = torch.randn([m, n], device=DEVICE, dtype=torch.float32)
    kernels = {"helion": sum_kernel}
    run_example(kernels, lambda x: x.sum(-1), (x,))


# %%
def check_1d(n: int) -> None:
    """
    Verify ``sum_1d`` against PyTorch's sum of all elements.

    Args:
        n: Number of elements of the 1D test tensor
    """
    x = torch.randn([n], device=DEVICE, dtype=torch.float32)
    run_example(sum_1d, torch.sum, (x,))


# %%
# Main Function
# -------------


# %%
def main() -> None:
    """
    Main entry point that runs the sum kernel verification with different tensor sizes.
    """
    check(5120, 2560)
    check(10240, 10240)
    check_1d(1 << 21)
    # A length that leaves elements beyond the last full row.
    check_1d((1 << 21) + 3)


if __name__ == "__main__":
    main()
