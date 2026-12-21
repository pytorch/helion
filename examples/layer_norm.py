"""
Helion Layer Normalization Forward and Backward Example
=======================================================
This example demonstrates a Helion kernel implementation of 1D layer normalization
with both forward and backward passes using FP16 inputs and compares it against
PyTorch's built-in layer_norm function.
"""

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
@helion.kernel
def layer_norm_fwd(
    x: torch.Tensor,
    normalized_shape: list[int],
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Performs 1D layer normalization on the input tensor using Helion.
    Args:
        x (torch.Tensor): Input tensor of shape [batch_size, dim], expected to be FP16.
        normalized_shape (list[int]): List containing the dimension to normalize over (should be length 1).
        weight (torch.Tensor): Learnable scale parameter of shape [dim].
        bias (torch.Tensor | None): Optional learnable bias parameter of shape [dim].
        eps (float, optional): Small value added to variance for numerical stability. Default is 1e-5.
    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            - The layer-normalized output tensor of shape [batch_size, dim], in FP16.
            - Mean tensor of shape [batch_size], in FP32.
            - Reciprocal standard deviation tensor of shape [batch_size], in FP32.
    """
    m, n = x.size()
    assert weight.size(0) == n, f"weight size mismatch {weight.size(0)} != {n}"
    if bias is not None:
        assert bias.size(0) == n, f"bias size mismatch {bias.size(0)} != {n}"
    assert len(normalized_shape) == 1, (
        "Helion layer norm only supports 1D layer norm currently"
    )
    assert normalized_shape[0] == n, (
        f"normalized shape mismatch {normalized_shape[0]} != {n}"
    )
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    mean = torch.empty([m], dtype=torch.float32, device=x.device)
    rstd = torch.empty([m], dtype=torch.float32, device=x.device)

    for tile_m in hl.tile(m):
        acc = x[tile_m, :].to(torch.float32)
        # Compute mean
        mean_val = torch.sum(acc, dim=-1) / n
        # Compute variance
        centered = acc - mean_val[:, None]
        var_val = torch.sum(centered * centered, dim=-1) / n
        # Compute reciprocal standard deviation
        rstd_val = torch.rsqrt(var_val + eps)
        # Normalize
        normalized = centered * rstd_val[:, None]
        # Apply affine transformation
        if bias is not None:
            acc = normalized * (weight[:].to(torch.float32)) + (
                bias[:].to(torch.float32)
            )
        else:
            acc = normalized * (weight[:].to(torch.float32))
        out[tile_m, :] = acc.to(x.dtype)
        mean[tile_m] = mean_val
        rstd[tile_m] = rstd_val
    return out, mean, rstd


# %%
@helion.kernel
def layer_norm_bwd(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    compute_bias_grad: hl.constexpr = True,  # type: ignore[valid-type]
    # pyrefly: ignore [bad-function-definition]
    bias_dtype: hl.constexpr = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """
    Compute gradients for weight (dW) and optionally bias (dB) parameters.

    This kernel performs reduction across the batch dimension (M) to accumulate
    gradients for each feature dimension's weight and bias parameters.

    Args:
        grad_out: Gradient w.r.t layer norm output [M, N]
        x: Original input tensor [M, N]
        mean: Per-sample mean computed in forward pass [M]
        rstd: Per-sample reciprocal standard deviation from forward pass [M]
        weight: Scale applied to the output gradient when computing grad_x [N]
        compute_bias_grad: Whether to compute bias gradient (default: True)
        bias_dtype: Bias gradient dtype, defaulting to the weight's dtype.
            Pass the bias's dtype when the two parameters differ.

    Returns:
        (grad_x, grad_weight, grad_bias): Gradients for input, weight, and bias (if computed)
            grad_bias is None if compute_bias_grad is False
    """

    m_block = hl.register_block_size(x.size(0))
    n = hl.specialize(x.size(1))

    grad_x = torch.empty_like(x)
    num_blocks = (x.size(0) + m_block - 1) // m_block
    grad_weight_blocks = x.new_empty([num_blocks, n], dtype=torch.float32)
    grad_bias_blocks = x.new_empty([num_blocks, n], dtype=torch.float32)

    for mb_cta in hl.tile(x.size(0), block_size=m_block):
        grad_w_acc = weight.new_zeros(n, dtype=torch.float32)
        if compute_bias_grad:
            grad_b_acc = weight.new_zeros(n, dtype=torch.float32)
        weight_cta = weight[None, :].to(torch.float32)
        for mb in hl.tile(mb_cta.begin, mb_cta.end):
            x_mb = x[mb, :].to(torch.float32)
            dy_mb = grad_out[mb, :].to(torch.float32)
            mean_mb = mean[mb].to(torch.float32)
            rstd_mb = rstd[mb].to(torch.float32)

            x_hat = (x_mb - mean_mb[:, None]) * rstd_mb[:, None]

            grad_w_acc += torch.sum(dy_mb * x_hat, dim=0)
            if compute_bias_grad:
                # pyrefly: ignore [unbound-name]
                grad_b_acc += torch.sum(dy_mb, dim=0)

            wdy = weight_cta * dy_mb
            c1 = torch.sum(x_hat * wdy, dim=-1) / n
            c2 = torch.sum(wdy, dim=-1) / n
            dx = (wdy - (x_hat * c1[:, None] + c2[:, None])) * rstd_mb[:, None]
            grad_x[mb, :] = dx.to(x.dtype)

        grad_weight_blocks[mb_cta.id, :] = grad_w_acc
        if compute_bias_grad:
            grad_bias_blocks[mb_cta.id, :] = grad_b_acc  # type: ignore[index]

    # A named condition lets CuTe fold the default branch and pair the
    # two adjacent sums when both cast to the weight dtype.
    use_weight_dtype = bias_dtype is None
    grad_weight = grad_weight_blocks.sum(0).to(weight.dtype)
    if compute_bias_grad:
        if use_weight_dtype:
            grad_bias = grad_bias_blocks.sum(0).to(weight.dtype)
        else:
            # pyrefly: ignore [no-matching-overload]
            grad_bias = grad_bias_blocks.sum(0).to(bias_dtype)
        return grad_x, grad_weight, grad_bias
    return grad_x, grad_weight, None


# %%
@helion.kernel(ignore_warnings=[helion.exc.TensorOperationInWrapper])
def layer_norm_bwd_one_sum(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    compute_bias_grad: hl.constexpr = True,  # type: ignore[valid-type]
    # pyrefly: ignore [bad-function-definition]
    bias_dtype: hl.constexpr = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """
    ``layer_norm_bwd`` with one host sum for the weight and bias gradients.

    The partial dW rows of all blocks of rows and their partial dB rows are
    the two halves of one ``[2, num_blocks, n]`` buffer, so a single
    ``.sum(1)`` after the kernel reduces both: one launch where
    ``layer_norm_bwd`` takes two.

    Args and returns are those of ``layer_norm_bwd``. When the weight and
    bias gradients have the same dtype, they share the summed tensor's
    storage. With different dtypes, each row is converted separately.
    """

    m_block = hl.register_block_size(x.size(0))
    n = hl.specialize(x.size(1))

    grad_x = torch.empty_like(x)
    num_blocks = (x.size(0) + m_block - 1) // m_block
    grad_blocks = x.new_empty(
        [2 if compute_bias_grad else 1, num_blocks, n], dtype=torch.float32
    )
    # The kernel stores through a view of each half, whose offsets stay below
    # ``num_blocks * n``, within an input's size as in ``layer_norm_bwd``, so
    # the index width chosen for the inputs holds them. Offsets into the whole
    # buffer reach twice that.
    grad_weight_blocks = grad_blocks[0, :, :]
    if compute_bias_grad:
        grad_bias_blocks = grad_blocks[1, :, :]

    for mb_cta in hl.tile(x.size(0), block_size=m_block):
        grad_w_acc = weight.new_zeros(n, dtype=torch.float32)
        if compute_bias_grad:
            grad_b_acc = weight.new_zeros(n, dtype=torch.float32)
        weight_cta = weight[None, :].to(torch.float32)
        for mb in hl.tile(mb_cta.begin, mb_cta.end):
            x_mb = x[mb, :].to(torch.float32)
            dy_mb = grad_out[mb, :].to(torch.float32)
            mean_mb = mean[mb].to(torch.float32)
            rstd_mb = rstd[mb].to(torch.float32)

            x_hat = (x_mb - mean_mb[:, None]) * rstd_mb[:, None]

            grad_w_acc += torch.sum(dy_mb * x_hat, dim=0)
            if compute_bias_grad:
                # pyrefly: ignore [unbound-name]
                grad_b_acc += torch.sum(dy_mb, dim=0)

            wdy = weight_cta * dy_mb
            c1 = torch.sum(x_hat * wdy, dim=-1) / n
            c2 = torch.sum(wdy, dim=-1) / n
            dx = (wdy - (x_hat * c1[:, None] + c2[:, None])) * rstd_mb[:, None]
            grad_x[mb, :] = dx.to(x.dtype)

        grad_weight_blocks[mb_cta.id, :] = grad_w_acc
        if compute_bias_grad:
            # pyrefly: ignore [unbound-name]
            grad_bias_blocks[mb_cta.id, :] = grad_b_acc

    if compute_bias_grad and bias_dtype is not None and bias_dtype != weight.dtype:
        # Convert each row directly from FP32 so a narrow weight cannot
        # round or overflow the bias gradient first.
        sums = grad_blocks.sum(1)
        # pyrefly: ignore [no-matching-overload]
        return grad_x, sums[0, :].to(weight.dtype), sums[1, :].to(bias_dtype)
    grads = grad_blocks.sum(1).to(weight.dtype)
    if compute_bias_grad:
        return grad_x, grads[0, :], grads[1, :]
    return grad_x, grads[0, :], None


# %%
@helion.kernel
def layer_norm_bwd_partials(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    rows_per_block: int,
    compute_bias_grad: hl.constexpr = True,  # type: ignore[valid-type]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """
    ``layer_norm_bwd`` with blocks of ``rows_per_block`` rows, returning the
    partial weight and bias gradients of the blocks instead of their host sums.

    The caller chooses the block, not the config
    (``layer_norm_bwd_rows_per_block``), so the partials' shape is that of
    every config the autotuner tries; the rows of a block are taken in tiles
    of a tuned size.

    Args:
        grad_out: Gradient w.r.t layer norm output [M, N]
        x: Original input tensor [M, N]
        mean: Per-sample mean computed in forward pass [M]
        rstd: Per-sample reciprocal standard deviation from forward pass [M]
        weight: Weight parameter [N]
        rows_per_block: Rows of ``x`` per partial weight and bias gradient
        compute_bias_grad: Whether to compute the bias gradient (default: True)

    Returns:
        (grad_x, grad_weight_blocks, grad_bias_blocks): the gradient for the
            input and the FP32 partial weight and bias gradients of the blocks
            of rows, shape [ceil(M / rows_per_block), N] each, which
            ``layer_norm_bwd_sum_partials`` sums. grad_bias_blocks is None if
            compute_bias_grad is False.
    """

    rows_per_block = hl.specialize(rows_per_block)
    rows_per_tile = hl.register_block_size(rows_per_block)
    n = hl.specialize(x.size(1))

    grad_x = torch.empty_like(x)
    num_blocks = (x.size(0) + rows_per_block - 1) // rows_per_block
    grad_weight_blocks = x.new_empty([num_blocks, n], dtype=torch.float32)
    grad_bias_blocks = (
        x.new_empty([num_blocks, n], dtype=torch.float32) if compute_bias_grad else None
    )

    for mb_cta in hl.tile(x.size(0), block_size=rows_per_block):
        grad_w_acc = weight.new_zeros(n, dtype=torch.float32)
        if compute_bias_grad:
            grad_b_acc = weight.new_zeros(n, dtype=torch.float32)
        weight_cta = weight[None, :].to(torch.float32)
        for mb in hl.tile(mb_cta.begin, mb_cta.end, block_size=rows_per_tile):
            x_mb = x[mb, :].to(torch.float32)
            dy_mb = grad_out[mb, :].to(torch.float32)
            mean_mb = mean[mb].to(torch.float32)
            rstd_mb = rstd[mb].to(torch.float32)

            x_hat = (x_mb - mean_mb[:, None]) * rstd_mb[:, None]

            grad_w_acc += torch.sum(dy_mb * x_hat, dim=0)
            if compute_bias_grad:
                # pyrefly: ignore [unbound-name]
                grad_b_acc += torch.sum(dy_mb, dim=0)

            wdy = weight_cta * dy_mb
            c1 = torch.sum(x_hat * wdy, dim=-1) / n
            c2 = torch.sum(wdy, dim=-1) / n
            dx = (wdy - (x_hat * c1[:, None] + c2[:, None])) * rstd_mb[:, None]
            grad_x[mb, :] = dx.to(x.dtype)

        grad_weight_blocks[mb_cta.id, :] = grad_w_acc
        if compute_bias_grad:
            # pyrefly: ignore [unbound-name]
            grad_bias_blocks[mb_cta.id, :] = grad_b_acc  # type: ignore[index]

    # One return, which torch.compile requires of a Helion kernel.
    return grad_x, grad_weight_blocks, grad_bias_blocks


# %%
@helion.kernel
def layer_norm_bwd_sum_partials(
    grad_weight_blocks: torch.Tensor,
    grad_bias_blocks: torch.Tensor | None,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Sum the rows of the partial weight and bias gradients in FP32.

    Args:
        grad_weight_blocks: FP32 partial weight gradients, shape [num_blocks, N]
        grad_bias_blocks: FP32 partial bias gradients, shape [num_blocks, N],
            or None
        weight: Weight parameter (used only for dtype/device info) [N]
        bias: Bias parameter (used only for dtype info) [N], given with
            grad_bias_blocks

    Returns:
        (grad_weight, grad_bias): the column sums, shape [N] each, in the
            dtypes of ``weight`` and ``bias``; grad_bias is None without
            grad_bias_blocks
    """
    grad_weight = torch.empty_like(weight)
    # Type propagation reads both arms of a conditional expression: the
    # weight stands in for an absent bias.
    bias_like = weight if bias is None else bias
    grad_bias = None if grad_bias_blocks is None else torch.empty_like(bias_like)
    for tile_n in hl.tile(weight.size(0)):
        grad_weight[tile_n] = grad_weight_blocks[:, tile_n].sum(0).to(weight.dtype)
        if grad_bias_blocks is not None:
            grad_bias[tile_n] = (  # type: ignore[index]
                grad_bias_blocks[:, tile_n].sum(0).to(bias_like.dtype)
            )
    # One return, which torch.compile requires of a Helion kernel.
    return grad_weight, grad_bias


# %%
_LAYER_NORM_BWD_ROWS_PER_BLOCK: dict[tuple[int, torch.device], int] = {}


def layer_norm_bwd_rows_per_block(m: int, device: torch.device) -> int:
    """
    The ``rows_per_block`` of ``layer_norm_bwd_partials`` for ``m`` rows on
    ``device``: the fewest rows, a power of two, that make at most one block
    per compute unit. The blocks fill the device, and
    ``layer_norm_bwd_sum_partials`` reads one partial row per compute unit.
    Cached, since the backward asks on every call.
    """
    key = (m, device)
    rows = _LAYER_NORM_BWD_ROWS_PER_BLOCK.get(key)
    if rows is None:
        # The Triton interpreter takes CPU tensors, whose compute units
        # get_num_sm does not count.
        num_sm = 1 if device.type == "cpu" else helion.runtime.get_num_sm(device)
        rows = helion.next_power_of_2(helion.cdiv(m, num_sm))
        _LAYER_NORM_BWD_ROWS_PER_BLOCK[key] = rows
    return rows


# %%
def _layer_norm_bwd_kernel() -> helion.Kernel:
    """
    The backward kernel that ``LayerNormFunction`` launches where it does not
    finish the partial sums with ``layer_norm_bwd_sum_partials``
    (``_layer_norm_bwd_sums_partials_in_helion``).

    On Triton, ``layer_norm_bwd_one_sum``: its one host sum replaces the two
    sums that ``layer_norm_bwd`` launches after the kernel. The other backends
    launch ``layer_norm_bwd`` as written: CuTe, for one, tunes where its two
    partial sums are taken (``cute_host_paired_sum``). The choice reads both
    kernels' backends when the backward runs, which a caller can set after
    importing this module (the Metal benchmark sets the backend of the kernels
    it runs), and takes ``layer_norm_bwd_one_sum`` only where both are Triton.
    """
    if (
        layer_norm_bwd.settings.backend == "triton"
        and layer_norm_bwd_one_sum.settings.backend == "triton"
    ):
        return layer_norm_bwd_one_sum
    return layer_norm_bwd


# %%
# Inputs of at most this many bytes keep the host sum of ``_layer_norm_bwd_kernel()``:
# there the backward is bound by host time, and the second Helion launch costs
# more of it than the ATen sum it replaces (on an MI350 host without CUDA
# graphs, about 4 us more than the 5 us of ``.sum(1)``).
_LAYER_NORM_BWD_HOST_SUM_MAX_BYTES = 16 * 2**20


def _layer_norm_bwd_partials_on_triton() -> bool:
    """
    Whether ``layer_norm_bwd``, ``layer_norm_bwd_partials`` and
    ``layer_norm_bwd_sum_partials`` are all Triton kernels. It reads their
    backends when the backward runs, as ``_layer_norm_bwd_kernel()`` does,
    which a caller can set after importing this module.
    """
    return all(
        kernel.settings.backend == "triton"
        for kernel in (
            layer_norm_bwd,
            layer_norm_bwd_partials,
            layer_norm_bwd_sum_partials,
        )
    )


def _layer_norm_bwd_sums_partials_in_helion(x: torch.Tensor) -> bool:
    """
    Whether ``LayerNormFunction`` finishes the weight and bias gradients of
    ``x`` with a second kernel (``layer_norm_bwd_partials`` then
    ``layer_norm_bwd_sum_partials``) instead of the host sum of the kernel that
    ``_layer_norm_bwd_kernel()`` returns.

    Only on Triton (``_layer_norm_bwd_partials_on_triton()``), where
    ``layer_norm_bwd_sum_partials`` takes less device time than the host's
    column sum, and for inputs larger than
    ``_LAYER_NORM_BWD_HOST_SUM_MAX_BYTES``. Not under torch.compile, which
    keeps ``_layer_norm_bwd_kernel()`` as before these kernels: Dynamo cannot
    read the kernels' settings.
    """
    return (
        not torch.compiler.is_compiling()
        and x.numel() * x.element_size() > _LAYER_NORM_BWD_HOST_SUM_MAX_BYTES
        and _layer_norm_bwd_partials_on_triton()
    )


# %%
class LayerNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx: Any,  # noqa: ANN401
        x: torch.Tensor,
        normalized_shape: list[int],
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        eps: float,
    ) -> torch.Tensor:
        """Forward pass for layer normalization."""
        y, mean, rstd = layer_norm_fwd(x, normalized_shape, weight, bias, eps)
        ctx.save_for_backward(x, weight, bias, mean, rstd)  # type: ignore[arg-type]
        ctx.normalized_shape = normalized_shape  # type: ignore[attr-defined]
        return y

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,  # noqa: ANN401
        grad_output: torch.Tensor,
    ) -> tuple[
        torch.Tensor | None, None, torch.Tensor | None, torch.Tensor | None, None
    ]:
        """Backward pass for layer normalization split into two separate kernels for efficiency."""
        # A raw kernel pointer sees the underlying storage of a lazy
        # negative view. All three gradients need its logical values.
        grad_out = grad_output.resolve_neg()
        x, weight, bias, mean, rstd = ctx.saved_tensors  # type: ignore[attr-defined]

        # Check if bias gradient is needed
        compute_bias_grad = bias is not None

        if _layer_norm_bwd_sums_partials_in_helion(x):
            grad_x, grad_weight_blocks, grad_bias_blocks = layer_norm_bwd_partials(
                grad_out,
                x,
                mean,
                rstd,
                weight,
                layer_norm_bwd_rows_per_block(x.size(0), x.device),
                compute_bias_grad,
            )
            grad_weight, grad_bias = layer_norm_bwd_sum_partials(
                grad_weight_blocks, grad_bias_blocks, weight, bias
            )
        else:
            # The default preserves CuTe's paired sums and pretuned configs.
            bias_dtype = (
                bias.dtype if bias is not None and bias.dtype != weight.dtype else None
            )
            # Keep the differentiable sum for callers that request a graph
            # through the mixed-dtype bias gradient.
            eager_bias = bias_dtype is not None and torch.is_grad_enabled()
            grad_x, grad_weight, grad_bias = _layer_norm_bwd_kernel()(
                grad_out,
                x,
                mean,
                rstd,
                weight,
                compute_bias_grad and not eager_bias,
                bias_dtype,
            )
            if eager_bias:
                grad_bias = grad_out.sum(0, dtype=torch.float32).to(bias_dtype)

        return grad_x, None, grad_weight, grad_bias, None


# %%
def layer_norm(
    x: torch.Tensor,
    normalized_shape: list[int],
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Layer normalization with forward + backward support."""
    return LayerNormFunction.apply(x, normalized_shape, weight, bias, eps)  # type: ignore[no-any-return]


# %%
# Benchmark Wrapper
# -----------------


# %%
def layer_norm_tritonbench(
    tb_op: object,
    x: torch.Tensor,
    normalized_shape: list[int],
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> Callable[[], torch.Tensor]:
    """
    Wrapper for tritonbench that matches expected interface.

    Args:
        tb_op: TritonBench operator instance
        x: Input tensor
        normalized_shape: Shape to normalize over
        weight: Weight parameter
        bias: Bias parameter (optional)
        eps: Small constant for numerical stability

    Returns:
        Callable that returns normalized tensor
    """
    return lambda: layer_norm(x, normalized_shape, weight, bias, eps)


# %%
def main() -> None:
    """
    Main execution function for the layer normalization example.
    - Generates random input, weight, and bias tensors.
    - Runs the Helion layer normalization kernel and compares its output to PyTorch's
      built-in layer_norm function using the run_example utility.
    - Prints comparison results and checks for correctness within specified tolerances.
    """
    batch_size = 4096
    dim = 10240
    device = DEVICE

    # Test forward pass only
    print("\n=== Forward Pass Test ===")
    x = -2.3 + 0.5 * torch.randn([batch_size, dim], device=device, dtype=HALF_DTYPE)
    weight = torch.randn([dim], device=device, dtype=HALF_DTYPE)
    bias = torch.randn([dim], device=device, dtype=HALF_DTYPE)
    eps = 1e-4
    for b in [bias, None]:
        run_example(
            layer_norm,
            torch.nn.functional.layer_norm,
            (x, [dim], weight, b, eps),
            rtol=1e-2,
            atol=1e-2,
        )

    # Test forward + backward pass
    print("\n\n=== Forward + Backward Pass Test ===")
    x_grad = torch.randn(
        [batch_size, dim], device=device, dtype=HALF_DTYPE, requires_grad=True
    )
    weight_grad = torch.randn(
        [dim], device=device, dtype=HALF_DTYPE, requires_grad=True
    )
    bias_grad = torch.randn([dim], device=device, dtype=HALF_DTYPE, requires_grad=True)
    for b in [bias_grad, None]:
        run_example(
            layer_norm,
            torch.nn.functional.layer_norm,
            (x_grad, [dim], weight_grad, b, eps),
            rtol=1e-2,
            atol=1e-2,
            bwd=True,
        )


# %%
if __name__ == "__main__":
    main()
