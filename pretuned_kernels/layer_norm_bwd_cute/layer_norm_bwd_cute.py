"""Layer norm backward for Blackwell (sm100) -- Helion CuTe backend.

The kernel is ``layer_norm_bwd`` of ``examples/layer_norm.py``, the kernel that
TritonBench runs as layer_norm-bwd: the gradients of the input, the weight and
the bias in one call.  This entry does not define it again.  It compiles the
example's function for the CuTe backend with the checked-in configs of the
benchmark's inputs (FP32, contiguous, 4096 rows).  At three of them (N of 1024,
2560 and 15872) the config has the kernel sum its partial weight and bias rows
itself (``cute_host_paired_sum="epilogue"``); at the other seven the host sums
them after the launch.  Any other input searches as the example's kernel does.

``main()`` times what the benchmark times: a backward call through autograd,
without CUDA graphs, so the host's time in the call counts.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING
from typing import Any

import torch
import torch.nn.functional as F

from helion._testing import import_path

if TYPE_CHECKING:
    from collections.abc import Callable

_PRETUNED_KERNELS = Path(__file__).resolve().parents[1]
_example = import_path(_PRETUNED_KERNELS.parent / "examples" / "layer_norm.py")
_example_kernel = import_path(_PRETUNED_KERNELS / "_example_kernel.py")

layer_norm_bwd_cute = _example_kernel.pretuned_cute_kernel(
    _example.layer_norm_bwd, __file__
)

# The inputs of TritonBench's layer_norm-bwd that the benchmark runs: (M, N).
SHAPES = [
    (4096, 1024),
    (4096, 2560),
    (4096, 4096),
    (4096, 6144),
    (4096, 7680),
    (4096, 9216),
    (4096, 10752),
    (4096, 12800),
    (4096, 14336),
    (4096, 15872),
]
EPS = 1e-5
# Passes of main() over the shapes: the calls at the small inputs are
# host-bound, and each call reports the median of its readings.
ROUNDS = 7


def _layer_norm_torch(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    return F.layer_norm(x, [x.size(1)], weight, bias, EPS)


def _statistics(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The mean and the reciprocal standard deviation of each row, which the
    example's forward kernel hands to the backward."""
    mean = x.mean(dim=-1)
    return mean, torch.rsqrt(x.var(dim=-1, correction=0) + EPS)


class _LayerNorm(torch.autograd.Function):
    """``F.layer_norm`` whose backward is the pretuned kernel."""

    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx: Any,  # noqa: ANN401
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, weight, *_statistics(x))
        return _layer_norm_torch(x, weight, bias)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,  # noqa: ANN401
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        x, weight, mean, rstd = ctx.saved_tensors
        return layer_norm_bwd_cute(grad_out, x, mean, rstd, weight, True, None)


def _inputs(shape: tuple[int, int]) -> tuple[torch.Tensor, ...]:
    """The benchmark's leaves for one input: ``x``, the weight and the bias."""
    m, n = shape
    fp32 = {"device": "cuda", "dtype": torch.float32}
    x = (-2.3 + 0.5 * torch.randn(m, n, **fp32)).requires_grad_()
    weight = torch.rand(n, requires_grad=True, **fp32)
    bias = torch.rand(n, requires_grad=True, **fp32)
    return x, weight, bias


def _baselines() -> list[tuple[str, Callable[..., torch.Tensor]]]:
    """Baselines main() benchmarks against: eager PyTorch, and ``torch.compile``
    of it as the benchmark compiles it."""
    return [
        ("torch", _layer_norm_torch),
        (
            "torch_compile",
            torch.compile(_layer_norm_torch, mode="max-autotune-no-cudagraphs"),
        ),
    ]


def use_cudagraph() -> bool:
    """Whether main() benchmarks under CUDA graphs (read by pretuned_kernels/run.py)."""
    return False


def correctness_check(shapes: list[tuple[int, int]] | None = None) -> None:
    """Check the kernel's three gradients against autograd's of ``F.layer_norm``."""
    for shape in SHAPES[:1] if shapes is None else shapes:
        x, weight, bias = _inputs(shape)
        grad_out = 0.1 * torch.randn_like(x)
        expected = torch.autograd.grad(
            _layer_norm_torch(x, weight, bias), (x, weight, bias), grad_out
        )
        with torch.no_grad():
            actual = layer_norm_bwd_cute(
                grad_out, x, *_statistics(x), weight, True, None
            )
        for got, want in zip(actual, expected, strict=True):
            torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


def main(verbose: bool = True) -> dict:
    from torch._functorch import config as functorch_config

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from _bench import backward_call
    from _bench import run_sweep

    baselines = _baselines()

    def make_calls(shape: tuple[int, int]) -> tuple:
        leaves = _inputs(shape)
        grad_out = 0.1 * torch.randn_like(leaves[0])
        helion_call = backward_call(_LayerNorm.apply, leaves, grad_out)
        base_calls = [
            (name, backward_call(fn, leaves, grad_out)) for name, fn in baselines
        ]
        m, n = shape
        return helion_call, base_calls, f"{m:>5d}  {n:>6d}"

    # A compiled backward that runs more than once cannot donate its buffers.
    with functorch_config.patch(donated_buffer=False):
        return run_sweep(
            SHAPES,
            make_calls,
            use_cudagraph=use_cudagraph(),
            rounds=ROUNDS,
            verbose=verbose,
            shape_header=f"{'M':>5s}  {'N':>6s}",
        )


if __name__ == "__main__":
    main()
