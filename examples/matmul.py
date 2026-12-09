"""
Helion Matmul Kernel Example
============================
This example demonstrates a Helion kernel implementation of matrix multiplication
with support for a customizable epilogue function. It includes autotuning,
correctness checks against PyTorch baselines, and integration with tritonbench.
"""

# %%
from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

import torch
from torch import Tensor

import helion
from helion._compat import use_tileir_tunables
from helion._testing import DEVICE
from helion._testing import HALF_DTYPE
from helion._testing import run_example
from helion.autotuner import PowerOfTwoFragment
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable


# %%
@helion.kernel(
    # static_shapes=True gives a performance boost for matmuls
    static_shapes=True,
    # Disable autotung over unrolling/range_num_stages
    # tl.dot is pipelined with num_stages
    # Note: range_unroll_factors and range_num_stages are not supported for tileir backend
    autotune_config_overrides={
        "range_unroll_factors": [0, 0],
        "range_num_stages": [0, 0],
    }
    if not use_tileir_tunables()
    else {},
)
def matmul(
    x: Tensor,
    y: Tensor,
    epilogue: Callable[[Tensor, tuple[Tensor, ...]], Tensor] = lambda acc, tile: acc,
) -> Tensor:
    """
    Performs matrix multiplication of x and y with an optional epilogue function.
    Args:
        x (Tensor): Left matrix of shape [m, k].
        y (Tensor): Right matrix of shape [k, n].
        epilogue (Callable, optional): Function applied to the accumulator and tile indices
            after the matmul. Defaults to identity (no change).
    Returns:
        Tensor: Resulting matrix of shape [m, n].
    """
    m, k = x.size()
    k2, n = y.size()
    assert k == k2, f"size mismatch {k} != {k2}"
    out = torch.empty(
        [m, n], dtype=torch.promote_types(x.dtype, y.dtype), device=x.device
    )
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = epilogue(acc, (tile_m, tile_n))
    return out


# %%
@helion.kernel(
    static_shapes=True,
    # As for matmul: tl.dot is pipelined with num_stages.
    autotune_config_overrides={
        "range_unroll_factors": [0, 0],
        "range_num_stages": [0, 0],
    }
    if not use_tileir_tunables()
    else {},
    # Seeds for the search, which from the default (16x16 tiles, no split)
    # does not reach large tiles split many ways: more splits for fewer
    # output tiles, and none for many.
    autotune_seed_configs=[
        helion.Config(block_sizes=[128, 128, 64], num_warps=4, num_stages=2, split_k=8),
        helion.Config(
            block_sizes=[128, 256, 64], num_warps=8, num_stages=2, split_k=16
        ),
        helion.Config(
            block_sizes=[256, 256, 64], num_warps=8, num_stages=2, split_k=64
        ),
        helion.Config(block_sizes=[256, 256, 64], num_warps=8, num_stages=2, split_k=1),
    ],
    # The partial sums of a split are added up by torch after the kernel.
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def matmul_split_k_partials(x: Tensor, y: Tensor, alpha: float = 1.0) -> Tensor:
    """
    Computes ``alpha * (x @ y)``, splitting the reduction over k across programs.

    A product with a long reduction and a small output, such as the weight
    gradient of a linear layer (``x`` is the transposed activations, k the
    batch), has too few output tiles to fill the GPU. The ``split_k`` tunable
    lets the autotuner cut k into chunks computed by separate programs: each
    writes its fp32 partial sum and torch adds them up, so the result is as
    accurate as one pass over k and deterministic. With ``split_k == 1`` each
    program covers all of k and stores its tile, as ``matmul`` does.

    Supported on the Triton backend (Pallas lowers its device ``if`` as
    ``lax.cond``, tracing the dead branch) for k >= 2: k = 0 divides by zero,
    and at k = 1 type propagation does not merge its two k loops' tiles. The
    backward computes other cases with ``matmul`` (``_splits_weight_grad``).
    Args:
        x (Tensor): Left matrix of shape [m, k].
        y (Tensor): Right matrix of shape [k, n].
        alpha (float, optional): Scale applied to the product. Defaults to 1.0.
    Returns:
        Tensor: Resulting matrix of shape [m, n].
    """
    m, k = x.size()
    k2, n = y.size()
    assert k == k2, f"size mismatch {k} != {k2}"
    out = torch.empty(
        [m, n], dtype=torch.promote_types(x.dtype, y.dtype), device=x.device
    )
    split_k = hl.register_tunable("split_k", PowerOfTwoFragment(1, 256))
    # block_k serves the k loops of both paths below.
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(k)
    # split_k chunks of whole k tiles (fewer if k has fewer tiles), each
    # program's fp32 partial sum in its own slice of partials. Beyond one
    # slice, the partials hold no more elements than the inputs (more splits
    # of a large output cost more memory than they could save in time) and
    # fewer than 2**31: the kernel's index type is chosen from its inputs.
    max_splits = max(1, min((m + n) * k, 2**31 - 1) // max(m * n, 1))
    k_block = helion.cdiv(helion.cdiv(k, min(split_k, max_splits)), block_k) * block_k
    num_splits = helion.cdiv(k, k_block)
    partials = torch.empty(
        [num_splits if split_k > 1 else 0, m, n],
        dtype=torch.float32,
        device=x.device,
    )
    for tile_m, tile_n, outer_k in hl.tile(
        [m, n, k], block_size=[block_m, block_n, k_block]
    ):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        if split_k == 1:
            # A loop over all of k has static bounds, which the split's does not.
            for tile_k in hl.tile(k, block_size=block_k):
                acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
            out[tile_m, tile_n] = alpha * acc
        else:
            for tile_k in hl.tile(outer_k.begin, outer_k.end, block_size=block_k):
                acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
            partials[outer_k.id, tile_m, tile_n] = acc
    if split_k > 1:
        # alpha scales the sum, as it scales acc above: scaling each partial
        # could overflow where the sum does not.
        total = partials.sum(0)
        if alpha != 1.0:
            total = alpha * total
        out = total.to(out.dtype)
    return out


def _splits_weight_grad(mat1: Tensor, grad_out: Tensor) -> bool:
    """
    Whether the backward computes ``mat1.T @ grad_out``, the gradient of
    ``mat1 @ mat2`` with respect to ``mat2``, with ``matmul_split_k_partials``.

    That gradient reduces over the rows of ``mat1`` (the batch), usually the
    long dimension, which the split kernel cuts across programs: on the
    Triton backend, where it was tuned and measured, for a batch of at least
    2 rows and a gradient with something to compute (no empty dimension).
    Other backends and shapes compute the gradient with ``matmul``. Both
    kernels must be on Triton, so that a backend set on ``matmul`` alone
    still moves the whole backward.
    Args:
        mat1 (Tensor): Left matrix of the product, of shape [k, m].
        grad_out (Tensor): Gradient of the product, of shape [k, n].
    Returns:
        bool: True for the split kernel, False for ``matmul``.
    """
    k, m = mat1.size()
    return (
        matmul.settings.backend == "triton"
        and matmul_split_k_partials.settings.backend == "triton"
        and k >= 2
        and m >= 1
        and grad_out.size(1) >= 1
    )


# %%
class MatMulFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx: Any,  # noqa: ANN401
        mat1: Tensor,
        mat2: Tensor,
    ) -> Tensor:
        """Forward pass for matrix multiplication."""
        result = matmul(mat1, mat2)
        ctx.save_for_backward(mat1, mat2)
        return result

    @staticmethod
    def backward(
        ctx: Any,  # noqa: ANN401
        *grad_outputs: Tensor,
    ) -> tuple[Tensor | None, Tensor | None]:
        grad_out = grad_outputs[0]
        mat1, mat2 = ctx.saved_tensors
        grad_mat1 = matmul(grad_out, mat2.T) if ctx.needs_input_grad[0] else None
        grad_mat2 = None
        if ctx.needs_input_grad[1]:
            grad_mat2 = (
                matmul_split_k_partials(mat1.T, grad_out)
                if _splits_weight_grad(mat1, grad_out)
                else matmul(mat1.T, grad_out)
            )
        return grad_mat1, grad_mat2


def matmul_autograd(mat1: Tensor, mat2: Tensor) -> Tensor:
    """Matrix multiplication with forward + backward support."""
    return MatMulFunction.apply(mat1, mat2)  # type: ignore[no-any-return]


class AddMMFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx: Any,  # noqa: ANN401
        bias: Tensor,
        mat1: Tensor,
        mat2: Tensor,
        alpha: float = 1.0,
        beta: float = 1.0,
    ) -> Tensor:
        """Forward pass for addmm operation using helion matmul with epilogue."""
        m, k = mat1.size()
        k2, n = mat2.size()
        input_broadcasted = torch.broadcast_to(bias, [m, n])

        # Define epilogue that adds bias: alpha * acc + beta * bias
        def addmm_epilogue(acc: Tensor, tile: tuple[Tensor, ...]) -> Tensor:
            return alpha * acc + beta * input_broadcasted[tile[0], tile[1]]

        result = matmul(mat1, mat2, addmm_epilogue)
        ctx.save_for_backward(bias, mat1, mat2)
        ctx.alpha = alpha
        ctx.beta = beta
        return result

    @staticmethod
    def backward(
        ctx: Any,  # noqa: ANN401
        *grad_outputs: Tensor,
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None, None, None]:
        grad_out = grad_outputs[0]
        bias, mat1, mat2 = ctx.saved_tensors
        alpha = ctx.alpha
        beta = ctx.beta

        def scale_by_alpha(acc: Tensor, tile: tuple[Tensor, ...]) -> Tensor:
            return alpha * acc

        # Like torch.addmm's backward, scale only when alpha / beta are not
        # 1.0: grad_out is grad_bias itself and the GEMMs need no epilogue.
        grad_bias = None
        if ctx.needs_input_grad[0]:
            grad_bias = grad_out if beta == 1.0 else beta * grad_out
        grad_mat1 = None
        if ctx.needs_input_grad[1]:
            grad_mat1 = (
                matmul(grad_out, mat2.T)
                if alpha == 1.0
                else matmul(grad_out, mat2.T, scale_by_alpha)
            )
        grad_mat2 = None
        if ctx.needs_input_grad[2]:
            if _splits_weight_grad(mat1, grad_out):
                grad_mat2 = matmul_split_k_partials(mat1.T, grad_out, alpha)
            else:
                grad_mat2 = (
                    matmul(mat1.T, grad_out)
                    if alpha == 1.0
                    else matmul(mat1.T, grad_out, scale_by_alpha)
                )
        return grad_bias, grad_mat1, grad_mat2, None, None


def addmm_autograd(
    bias: Tensor, mat1: Tensor, mat2: Tensor, alpha: float = 1.0, beta: float = 1.0
) -> Tensor:
    """AddMM operation with forward + backward support."""
    return AddMMFunction.apply(bias, mat1, mat2, alpha, beta)  # type: ignore[no-any-return]


# %%
def autotune(m: int, k: int, n: int) -> None:
    """
    Runs autotuning on the matmul kernel with a ReLU epilogue and saves the best config.
    Args:
        m (int): Number of rows in matrix x.
        k (int): Number of columns in matrix x and rows in matrix y.
        n (int): Number of columns in matrix y.
    """
    x = torch.randn([m, k], device=DEVICE, dtype=HALF_DTYPE)
    y = torch.randn([k, n], device=DEVICE, dtype=HALF_DTYPE)
    bias = torch.randn([n], device=DEVICE, dtype=HALF_DTYPE)
    args = (x, y, lambda acc, tile: torch.relu(acc + bias[tile[1]]))
    best_config = matmul.autotune(args, force=True)
    print(f"Best config: {best_config}")
    best_config.save("best_config.json")


# %%
def check(m: int, k: int, n: int) -> None:
    """
    Checks the correctness of the matmul kernel against PyTorch baselines.
    Tests:
    - Plain matmul without bias.
    - Matmul with bias added in the epilogue.
    - Matmul with a more complex epilogue applying ReLU after bias addition.
    Args:
        m (int): Number of rows in matrix x.
        k (int): Number of columns in matrix x and rows in matrix y.
        n (int): Number of columns in matrix y.
    """
    x = torch.randn([m, k], device=DEVICE, dtype=HALF_DTYPE)
    y = torch.randn([k, n], device=DEVICE, dtype=HALF_DTYPE)
    bias = torch.randn([n], device=DEVICE, dtype=HALF_DTYPE)
    bias_scalar = torch.randn([1], device=DEVICE, dtype=HALF_DTYPE)
    # Test without bias
    run_example(matmul, torch.matmul, (x, y))

    # Test for addmm with scalar bias
    def addmm(bias: Tensor, mat1: Tensor, mat2: Tensor) -> Tensor:
        m, k = mat1.size()
        k2, n = mat2.size()
        bias = torch.broadcast_to(bias, [m, n])
        return matmul(mat1, mat2, lambda acc, tile: acc + bias[tile[0], tile[1]])

    run_example(addmm, torch.addmm, (bias_scalar, x, y))

    # Test with bias
    def helion_linear(x: Tensor, y: Tensor, bias: Tensor) -> Tensor:
        return matmul(x, y, lambda acc, tile: acc + bias[tile[1]])

    def baseline_linear(x: Tensor, y: Tensor, bias: Tensor) -> Tensor:
        return torch.nn.functional.linear(x, y.T, bias)

    run_example(helion_linear, baseline_linear, (x, y, bias))

    # Test more complex epilogue
    def epilogue(acc: Tensor, tile: tuple[Tensor, ...]) -> Tensor:
        # The epilogue can use the captured bias tensor that is implicitly lifted to a kernel arg
        return torch.relu(acc + bias[tile[1]])

    def kernel_wrapper(x: Tensor, y: Tensor) -> Tensor:
        return matmul(x, y, epilogue)

    def baseline_wrapper(x: Tensor, y: Tensor) -> Tensor:
        return torch.relu(x @ y + bias)

    run_example(
        kernel_wrapper,
        baseline_wrapper,
        (x, y),
    )

    # Test matmul forward + backward pass
    print("\n\n=== MatMul Forward + Backward Pass Test ===")
    x_grad = torch.randn([m, k], device=DEVICE, dtype=HALF_DTYPE, requires_grad=True)
    y_grad = torch.randn([k, n], device=DEVICE, dtype=HALF_DTYPE, requires_grad=True)

    run_example(
        matmul_autograd,
        torch.matmul,
        (x_grad, y_grad),
        kernel_name="helion_matmul_autograd",
        baseline_name="torch",
        rtol=1e-2,
        atol=1e-2,
        bwd=True,
    )

    # Test addmm forward + backward pass
    print("\n\n=== AddMM Forward + Backward Pass Test ===")
    input_grad = torch.randn(
        [m, n], device=DEVICE, dtype=HALF_DTYPE, requires_grad=True
    )
    mat1_grad = torch.randn([m, k], device=DEVICE, dtype=HALF_DTYPE, requires_grad=True)
    mat2_grad = torch.randn([k, n], device=DEVICE, dtype=HALF_DTYPE, requires_grad=True)

    # Use lambda to handle the keyword argument format for torch.addmm
    run_example(
        addmm_autograd,
        lambda bias, mat1, mat2, alpha, beta: torch.addmm(
            bias, mat1, mat2, alpha=alpha, beta=beta
        ),
        (input_grad, mat1_grad, mat2_grad, 1.0, 1.0),
        kernel_name="helion_addmm_autograd",
        baseline_name="torch",
        rtol=1e-2,
        atol=1e-2,
        bwd=True,
    )

    # Test addmm forward + backward with different alpha/beta values
    print("\n\n=== AddMM Forward + Backward Test (Alpha=2.0, Beta=0.5) ===")
    run_example(
        addmm_autograd,
        lambda bias, mat1, mat2, alpha, beta: torch.addmm(
            bias, mat1, mat2, alpha=alpha, beta=beta
        ),
        (input_grad, mat1_grad, mat2_grad, 2.0, 0.5),
        kernel_name="helion_addmm_autograd_scaled",
        baseline_name="torch",
        rtol=1e-2,
        atol=1e-2,
        bwd=True,
    )


# %%
def matmul_tritonbench(
    tb_op: object, a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor | None
) -> Callable:
    """
    Wrapper for tritonbench that matches its interface.
    Args:
        tb_op: TritonBench operator instance
        a (torch.Tensor): Left matrix.
        b (torch.Tensor): Right matrix.
        bias (torch.Tensor or None): Optional bias to add in the epilogue.
    Returns:
        Callable: A callable that runs the matmul kernel with or without bias.
    """
    if bias is not None:
        # For gemm with bias, use matmul_autograd and add bias
        return lambda: matmul_autograd(a, b) + bias
    return lambda: matmul_autograd(a, b)


def addmm_tritonbench(
    tb_op: object, bias: Tensor, mat1: Tensor, mat2: Tensor
) -> Callable:
    """
    Wrapper for tritonbench that performs a matrix multiplication of the matrices
    `mat1` and `mat2` followed by adding `bias` to the result.
    Args:
        bias (torch.Tensor): Bias to add in the epilogue.
        mat1 (torch.Tensor): Left matrix.
        mat2 (torch.Tensor): Right matrix.
    Returns:
        Callable: A callable that runs the addmm autograd function with bias.
    """
    return lambda: addmm_autograd(bias, mat1, mat2)


# %%
def main() -> None:
    """
    Main function to run autotuning (commented out) and correctness checks.
    """
    # autotune(1024, 1024, 1024)
    check(1024, 1024, 1024)


# %%
if __name__ == "__main__":
    main()
