"""RMS norm backward for Blackwell (sm100) -- Helion CuTe backend.

The kernel is ``rms_norm_bwd`` of ``examples/rms_norm.py``, the kernel that
TritonBench runs as rms_norm-bwd: the gradients of the input and the weight in
one call.  This entry does not define it again.  It compiles the example's
function for the CuTe backend with the checked-in configs of the benchmark's
inputs (FP32, contiguous, 2048 rows).  At all but the largest of them the
config has the kernel sum its partial weight rows itself
(``cute_host_paired_sum="epilogue"``); at the largest the host sums them after
the launch.  Any other input searches as the example's kernel does.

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
_example = import_path(_PRETUNED_KERNELS.parent / "examples" / "rms_norm.py")
_example_kernel = import_path(_PRETUNED_KERNELS / "_example_kernel.py")

rms_norm_bwd_cute = _example_kernel.pretuned_cute_kernel(
    _example.rms_norm_bwd, __file__
)

# The inputs of TritonBench's rms_norm-bwd that the benchmark runs: (M, N).
SHAPES = [
    (2048, 1024),
    (2048, 2048),
    (2048, 4096),
    (2048, 16384),
    (2048, 32768),
]
EPS = 1e-6
# Passes of main() over the shapes: the calls at the small inputs are
# host-bound, and each call reports the median of its readings.
ROUNDS = 7


def _rms_norm_torch(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, [x.size(1)], weight, eps=EPS)


def _inverse_rms(x: torch.Tensor) -> torch.Tensor:
    """The reciprocal RMS of each row, ``[M, 1]``, which the example's forward
    kernel hands to the backward."""
    return torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + EPS)


class _RMSNorm(torch.autograd.Function):
    """RMS norm whose backward is the pretuned kernel."""

    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx: Any,  # noqa: ANN401
        x: torch.Tensor,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        rsqrt = _inverse_rms(x)
        ctx.save_for_backward(x, weight)
        ctx.rsqrt = rsqrt
        return x * rsqrt * weight

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,  # noqa: ANN401
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x, weight = ctx.saved_tensors
        return rms_norm_bwd_cute(grad_out, x, weight, ctx.rsqrt)


def _inputs(shape: tuple[int, int]) -> tuple[torch.Tensor, ...]:
    """The benchmark's leaves for one input: ``x`` and the weight, a module's
    parameter of ones."""
    m, n = shape
    fp32 = {"device": "cuda", "dtype": torch.float32}
    x = torch.randn(m, n, requires_grad=True, **fp32)
    weight = torch.nn.Parameter(torch.ones(n, **fp32))
    return x, weight


def _baselines() -> list[tuple[str, Callable[..., torch.Tensor]]]:
    """Baselines main() benchmarks against: eager PyTorch, and ``torch.compile``
    of it as the benchmark compiles it."""
    return [
        ("torch", _rms_norm_torch),
        (
            "torch_compile",
            torch.compile(_rms_norm_torch, mode="max-autotune-no-cudagraphs"),
        ),
    ]


def use_cudagraph() -> bool:
    """Whether main() benchmarks under CUDA graphs (read by pretuned_kernels/run.py)."""
    return False


def correctness_check(shapes: list[tuple[int, int]] | None = None) -> None:
    """Check the kernel's two gradients against autograd's of ``F.rms_norm``."""
    for shape in SHAPES[:1] if shapes is None else shapes:
        x, weight = _inputs(shape)
        # (The benchmark's weight of ones would hide a kernel that reads the
        # wrong elements of it.)
        with torch.no_grad():
            weight.uniform_()
        grad_out = 0.1 * torch.randn_like(x)
        expected = torch.autograd.grad(
            _rms_norm_torch(x, weight), (x, weight), grad_out
        )
        with torch.no_grad():
            actual = rms_norm_bwd_cute(grad_out, x, weight, _inverse_rms(x))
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
        helion_call = backward_call(_RMSNorm.apply, leaves, grad_out)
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
