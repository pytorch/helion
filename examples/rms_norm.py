"""
Root Mean Square Normalization Example
======================================

This example demonstrates how to implement a Root Mean Square (RMS) normalization
operation using Helion.
"""

# %%
# Imports
# -------

# %%
from __future__ import annotations

from typing import Any
from typing import Callable

import torch

import helion
from helion._testing import DEVICE
from helion._testing import HALF_DTYPE
from helion._testing import run_example
import helion.language as hl

# %%
# RMS Normalization Kernel
# ------------------------


# %%
@helion.kernel
def rms_norm_fwd(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Performs Root Mean Square (RMS) normalization on the input tensor.

    RMS normalization normalizes by the root mean square of the elements:
    output = x / sqrt(mean(x^2) + eps) * weight

    Args:
        x: Input tensor of shape [M, N]
        weight: Scale parameter of shape [N]
        eps: Small constant for numerical stability

    Returns:
        Output tensor of shape [M, N] with RMS normalization applied
        RMS tensor of shape [M, 1] with RMS values for each element
    """
    m, n = x.size()
    assert weight.size(0) == n, f"weight size mismatch {weight.size(0)} != {n}"

    out = torch.empty_like(x)
    inv_rms = torch.empty([m], dtype=torch.float32, device=x.device)

    for tile_m in hl.tile(m):
        x_tile = x[tile_m, :].to(torch.float32)

        # Compute inverse RMS: 1/sqrt(mean(x^2) + eps)
        x_squared = x_tile * x_tile
        mean_x_squared = torch.mean(x_squared, dim=-1)
        inv_rms_tile = torch.rsqrt(mean_x_squared + eps)

        # Apply normalization and weight
        normalized = x_tile * inv_rms_tile[:, None]
        out[tile_m, :] = (normalized * weight[:].to(torch.float32)).to(out.dtype)
        inv_rms[tile_m] = inv_rms_tile

    return out, inv_rms.reshape(-1, 1)


@helion.kernel(ignore_warnings=[helion.exc.TensorOperationInWrapper])
def rms_norm_bwd(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rsqrt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute gradient for input tensor (dX) and weights (dW).

    This kernel computes per-sample gradients by performing reductions across
    the feature dimension (N) for each sample in the batch and across the batches
    in a split fashion.

    Args:
        grad_out: Gradient w.r.t rms norm output [M, N]
        x: Original input tensor [M, N]
        weight: Weight parameter [N]
        inv_rms: Inverse RMS tensor [M, 1]

    Returns:
        grad_x: Gradient w.r.t input tensor, shape [M, N]
        grad_weight: Gradient w.r.t eight tensor, shape [N]
    """
    m_block = hl.register_block_size(x.size(0))
    grad_x = torch.empty_like(x)
    grad_weight = x.new_empty(
        [(x.size(0) + m_block - 1) // m_block, *weight.shape], dtype=torch.float32
    )
    weight_shape = hl.specialize(weight.size(0))
    for mb_cta in hl.tile(x.size(0), block_size=m_block):
        grad_w_m = weight.new_zeros(weight_shape, dtype=torch.float32)
        for mb in hl.tile(mb_cta.begin, mb_cta.end):
            x_m = x[mb, :].to(torch.float32)
            do_m = grad_out[mb, :].to(torch.float32)
            rsqrt_m = rsqrt[mb, :].to(torch.float32)
            grad_w_m += (x_m * do_m * rsqrt_m).sum(0)
            w_m = weight[None, :].to(torch.float32)
            grad_x[mb, :] = (
                w_m * do_m * rsqrt_m
                - x_m * rsqrt_m**3 * (w_m * do_m * x_m).mean(-1)[:, None]
            ).to(x.dtype)
        grad_weight[mb_cta.id, :] = grad_w_m
    return grad_x, grad_weight.sum(0).to(weight.dtype)


# %%
@helion.kernel
def rms_norm_bwd_partials(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rsqrt: torch.Tensor,
    rows_per_block: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    ``rms_norm_bwd`` with blocks of ``rows_per_block`` rows, returning the
    partial weight gradients of the blocks instead of their host sum.

    The caller chooses the block, not the config (``rms_norm_bwd_rows_per_block``),
    so the partials' shape is that of every config the autotuner tries; the
    rows of a block are taken in tiles of a tuned size.

    Args:
        grad_out: Gradient w.r.t rms norm output [M, N]
        x: Original input tensor [M, N]
        weight: Weight parameter [N]
        rsqrt: Inverse RMS tensor [M, 1]
        rows_per_block: Rows of ``x`` per partial weight gradient

    Returns:
        grad_x: Gradient w.r.t input tensor, shape [M, N]
        grad_weight_blocks: The FP32 partial weight gradients of the blocks
            of rows, shape [ceil(M / rows_per_block), N], whose column sums are
            the weight gradient (``rms_norm_bwd_sum_partials``)
    """
    rows_per_block = hl.specialize(rows_per_block)
    rows_per_tile = hl.register_block_size(rows_per_block)
    grad_x = torch.empty_like(x)
    grad_weight_blocks = x.new_empty(
        [(x.size(0) + rows_per_block - 1) // rows_per_block, *weight.shape],
        dtype=torch.float32,
    )
    weight_shape = hl.specialize(weight.size(0))
    for mb_cta in hl.tile(x.size(0), block_size=rows_per_block):
        grad_w_m = weight.new_zeros(weight_shape, dtype=torch.float32)
        for mb in hl.tile(mb_cta.begin, mb_cta.end, block_size=rows_per_tile):
            x_m = x[mb, :].to(torch.float32)
            do_m = grad_out[mb, :].to(torch.float32)
            rsqrt_m = rsqrt[mb, :].to(torch.float32)
            grad_w_m += (x_m * do_m * rsqrt_m).sum(0)
            w_m = weight[None, :].to(torch.float32)
            # ``.sum(-1) / weight_shape``: beside the accumulator of N
            # elements, ``.mean(-1)`` divides by N rounded up to a power of
            # two on Triton (KNOWN_GAPS.md,
            # mean-and-var-beside-a-padded-factory-tensor-divide-by-its-padded-size).
            grad_x[mb, :] = (
                w_m * do_m * rsqrt_m
                - x_m
                * rsqrt_m**3
                * ((w_m * do_m * x_m).sum(-1) / weight_shape)[:, None]
            ).to(x.dtype)
        grad_weight_blocks[mb_cta.id, :] = grad_w_m
    return grad_x, grad_weight_blocks


# %%
@helion.kernel
def rms_norm_bwd_sum_partials(
    partials: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """
    Sum the rows of ``partials`` in FP32 into one row of ``weight``'s dtype.

    Args:
        partials: FP32 partial gradients, shape [num_blocks, N]
        weight: The parameter the gradient is for, shape [N]

    Returns:
        The column sums of ``partials``, shape [N], in ``weight``'s dtype
    """
    grad_weight = torch.empty_like(weight)
    for tile_n in hl.tile(partials.size(1)):
        grad_weight[tile_n] = partials[:, tile_n].sum(0).to(grad_weight.dtype)
    return grad_weight


# %%
_RMS_NORM_BWD_ROWS_PER_BLOCK: dict[tuple[int, torch.device, bool], int] = {}


def rms_norm_bwd_rows_per_block(m: int, device: torch.device, helion_sum: bool) -> int:
    """
    The ``rows_per_block`` of ``rms_norm_bwd_partials`` for ``m`` rows on
    ``device``: the fewest rows, a power of two, that make at most one block
    per compute unit where ``rms_norm_bwd_sum_partials`` sums the partials
    (``helion_sum``), or a quarter as many for ATen's column sum, whose time
    grows with its rows (on an MI350 13 us for 128 rows of 1024, 9 us for
    64). Cached, since the backward asks on every call.
    """
    key = (m, device, helion_sum)
    rows = _RMS_NORM_BWD_ROWS_PER_BLOCK.get(key)
    if rows is None:
        # The Triton interpreter takes CPU tensors, whose compute units
        # get_num_sm does not count.
        num_sm = 1 if device.type == "cpu" else helion.runtime.get_num_sm(device)
        max_blocks = num_sm if helion_sum else max(num_sm // 4, 1)
        rows = helion.next_power_of_2(helion.cdiv(m, max_blocks))
        _RMS_NORM_BWD_ROWS_PER_BLOCK[key] = rows
    return rows


# %%
# Up to this many bytes of ``x``, ``RMSNormFunction`` sums the partial rows with
# ATen in host code, as ``rms_norm_bwd`` does: there the backward is bound by
# host time, and the launch of ``rms_norm_bwd_sum_partials`` costs more of it
# than the ATen sum (on an MI350 host without CUDA graphs, 9 us against 5 us per
# call).
_RMS_NORM_BWD_HOST_SUM_MAX_BYTES = 8 * 2**20


def _rms_norm_bwd_on_triton() -> bool:
    """
    Whether ``RMSNormFunction`` launches ``rms_norm_bwd_partials``, then
    ``rms_norm_bwd_sum_partials`` for inputs of more than
    ``_RMS_NORM_BWD_HOST_SUM_MAX_BYTES``, instead of ``rms_norm_bwd``.

    Only on Triton, where ``rms_norm_bwd_sum_partials`` takes less device time
    than the host's column sum. The other backends launch ``rms_norm_bwd`` as
    written: CuTe, for one, tunes where its host sum is taken. The choice reads
    the kernels' backends when the backward runs, which a caller can set after
    importing this module (the Metal benchmark sets the backend of the kernels
    it runs), and takes the new kernels only where all three are Triton.
    """
    return all(
        kernel.settings.backend == "triton"
        for kernel in (rms_norm_bwd, rms_norm_bwd_partials, rms_norm_bwd_sum_partials)
    )


# %%
class RMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx: Any,  # noqa: ANN401
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float = 1e-5,
    ) -> torch.Tensor:
        """Forward pass for rms normalization."""
        y, rms = rms_norm_fwd(x, weight, eps)
        ctx.save_for_backward(x, weight)
        ctx.rms = rms  # type: ignore[attr-defined]
        return y

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,  # noqa: ANN401
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        """Backward pass for rms normalization split into two separate kernels for efficiency."""
        x, weight = ctx.saved_tensors  # type: ignore[attr-defined]
        rms = ctx.rms  # type: ignore[attr-defined]
        # Under torch.compile rms_norm_bwd, as before these kernels: Dynamo
        # cannot read the kernels' settings, and rms_norm_bwd_partials takes
        # its block of rows as a constant, which a dynamic row count is not.
        if not torch.compiler.is_compiling() and _rms_norm_bwd_on_triton():
            helion_sum = x.numel() * x.element_size() > _RMS_NORM_BWD_HOST_SUM_MAX_BYTES
            grad_x, grad_weight_blocks = rms_norm_bwd_partials(
                grad_out,
                x,
                weight,
                rms,
                rms_norm_bwd_rows_per_block(x.size(0), x.device, helion_sum),
            )
            if helion_sum:
                grad_weight = rms_norm_bwd_sum_partials(grad_weight_blocks, weight)
            else:
                grad_weight = grad_weight_blocks.sum(0).to(weight.dtype)
        else:
            grad_x, grad_weight = rms_norm_bwd(grad_out, x, weight, rms)
        return grad_x, grad_weight, None


# %%
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """RMS normalization with forward + backward support."""
    return RMSNormFunction.apply(x, weight, eps)  # type: ignore[no-any-return]


# %%
# Benchmark Wrapper
# -----------------


# %%
def rms_norm_tritonbench(
    tb_op: object, H: int, inp: torch.Tensor, weight: torch.Tensor
) -> Callable[[], torch.Tensor]:
    """
    Wrapper for tritonbench that matches expected interface.

    Args:
        tb_op: TritonBench operator instance
        H: Hidden dimension size
        inp: Input tensor
        weight: Weight tensor

    Returns:
        Callable that returns normalized tensor
    """
    return lambda: rms_norm(inp, weight, eps=1e-6)


# %%
# Reference Implementation
# ------------------------


# %%
def rms_norm_pytorch(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5
) -> torch.Tensor:
    """
    PyTorch reference implementation of RMS normalization.

    Args:
        x: Input tensor
        weight: Scale parameter
        eps: Small constant for numerical stability

    Returns:
        Normalized tensor
    """
    input_dtype = x.dtype
    hidden_states = x.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + eps)
    return (weight * hidden_states).to(input_dtype)


# %%
# Verification Function
# ---------------------


# %%
def check(m: int, n: int) -> None:
    """
    Verify the RMS norm kernel implementation against the PyTorch reference implementation.

    Args:
        m: First dimension of the test tensor
        n: Second dimension of the test tensor
    """
    x = torch.randn([m, n], device=DEVICE, dtype=HALF_DTYPE)
    weight = torch.randn([n], device=DEVICE, dtype=HALF_DTYPE)

    # Test forward pass only
    print("\n=== Forward Pass Test ===")
    run_example(
        rms_norm,
        rms_norm_pytorch,
        (x, weight, 1e-5),
        kernel_name="helion_fwd_kernel",
        baseline_name="torch",
        rtol=1e-2,
        atol=1e-2,
    )

    # Test forward + backward pass
    print("\n\n=== Forward + Backward Pass Test ===")
    x_grad = torch.randn([m, n], device=DEVICE, dtype=HALF_DTYPE, requires_grad=True)
    weight_grad = torch.randn([n], device=DEVICE, dtype=HALF_DTYPE, requires_grad=True)

    run_example(
        rms_norm,
        rms_norm_pytorch,
        (x_grad, weight_grad, 1e-5),
        kernel_name="helion_autograd",
        baseline_name="torch",
        rtol=1e-2,
        atol=1e-2,
        bwd=True,
    )


# %%
# Main Function
# -------------


# %%
def main() -> None:
    """
    Main entry point that runs the RMS norm kernel verification with different tensor sizes.
    """
    check(2048, 4096)
    check(2048, 8192)


if __name__ == "__main__":
    main()
