"""Shared inputs and references for the dense and batched GB300 examples."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping
from importlib.util import find_spec
from pathlib import Path
import sys

import torch

Case = tuple[tuple[int, ...], str]
Product = Callable[..., torch.Tensor]
# Tile N, swap operands, dynamic persistence, and optional cluster N.
QuackConfig = tuple[int, bool, bool] | tuple[int, bool, bool, int]


def inputs(case: Case) -> tuple[torch.Tensor, torch.Tensor]:
    shape, layout = case
    *batch, m, n, k = shape
    a = torch.randn(*batch, m, k, dtype=torch.bfloat16, device="cuda")
    rhs = (k, n) if layout == "NN" else (n, k)
    b = torch.randn(*batch, *rhs, dtype=a.dtype, device=a.device)
    return a, b if layout == "NN" else b.mT


def _quack(
    a: torch.Tensor,
    b: torch.Tensor,
    settings: QuackConfig,
    residual: torch.Tensor | None,
) -> Callable[[], torch.Tensor]:
    """Replay the Quack sweep winner for this input."""
    from quack.gemm_config import GemmConfig  # pyrefly: ignore [missing-import]
    from quack.gemm_interface import gemm_tuned  # pyrefly: ignore [missing-import]

    width, swap, dynamic = settings[:3]
    config = GemmConfig(
        tile_m=256,
        tile_n=width,
        cluster_m=2,
        cluster_n=settings[3] if len(settings) == 4 else 1,
        pingpong=False,
        swap_ab=swap,
        is_dynamic_persistent=dynamic,
        device_capacity=10,
    )
    out = a.new_empty((*a.shape[:-1], b.size(-1)))

    def call() -> torch.Tensor:
        gemm_tuned.fn(a, b, out, C=residual, config=config)
        return out

    return call


def measure(
    kernel: Product,
    reference: Product,
    cases: Mapping[Case, QuackConfig],
    *,
    verbose: bool,
    add_residual: bool = False,
) -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _bench import run_sweep

    compiled = torch.compile(
        reference,
        fullgraph=True,
        dynamic=False,
        options={
            "max_autotune": True,
            "coordinate_descent_tuning": True,
            "triton.multi_kernel": 1,
            "triton.cudagraphs": False,
        },
    )

    def make_calls(case: Case) -> tuple:
        a, b = inputs(case)
        residual = None
        args: tuple[torch.Tensor, ...] = (a, b)
        if add_residual:
            residual = torch.randn(
                *a.shape[:-1], b.size(-1), dtype=a.dtype, device=a.device
            )
            args = (residual, a, b)
        baselines = [
            ("torch", lambda: reference(*args)),
            ("torch_compile", lambda: compiled(*args)),
        ]
        if find_spec("quack") is not None:
            call = _quack(a, b, cases[case], residual)
            torch.testing.assert_close(call(), reference(*args), rtol=1e-2, atol=0.1)
            baselines.append(("quack", call))
        shape, layout = case
        label = "x".join(map(str, shape))
        return lambda: kernel(*args), baselines, f"{label} {layout}"

    return run_sweep(
        list(cases),
        make_calls,
        shape_header="[B x] M x N x K, layout",
        use_cudagraph=True,
        rounds=5,
        verbose=verbose,
    )
