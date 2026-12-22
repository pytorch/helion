"""Shared inputs and references for the dense and batched GB300 examples."""

from __future__ import annotations

from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path
import sys

import torch

Case = tuple[tuple[int, ...], str]
Product = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def inputs(case: Case) -> tuple[torch.Tensor, torch.Tensor]:
    shape, layout = case
    *batch, m, n, k = shape
    a = torch.randn(*batch, m, k, dtype=torch.bfloat16, device="cuda")
    rhs = (k, n) if layout == "NN" else (n, k)
    b = torch.randn(*batch, *rhs, dtype=a.dtype, device=a.device)
    return a, b if layout == "NN" else b.mT


def _quack(
    a: torch.Tensor, b: torch.Tensor, settings: tuple[int, bool, bool]
) -> Callable[[], torch.Tensor]:
    """Replay the Quack sweep winner for this input."""
    from quack.gemm_config import GemmConfig  # pyrefly: ignore [missing-import]
    from quack.gemm_interface import gemm_tuned  # pyrefly: ignore [missing-import]

    width, swap, dynamic = settings
    config = GemmConfig(
        tile_m=256,
        tile_n=width,
        cluster_m=2,
        pingpong=False,
        swap_ab=swap,
        is_dynamic_persistent=dynamic,
        device_capacity=10,
    )
    out = a.new_empty((*a.shape[:-1], b.size(-1)))

    def call() -> torch.Tensor:
        gemm_tuned.fn(a, b, out, config=config)
        return out

    return call


def measure(
    kernel: Product,
    reference: Product,
    cases: dict[Case, tuple[int, bool, bool]],
    *,
    verbose: bool,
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
        baselines = [
            ("torch", lambda: reference(a, b)),
            ("torch_compile", lambda: compiled(a, b)),
        ]
        if find_spec("quack") is not None:
            call = _quack(a, b, cases[case])
            torch.testing.assert_close(call(), reference(a, b), rtol=1e-2, atol=0.1)
            baselines.append(("quack", call))
        shape, layout = case
        label = "x".join(map(str, shape))
        return lambda: kernel(a, b), baselines, f"{label} {layout}"

    return run_sweep(
        list(cases),
        make_calls,
        shape_header="[B x] M x N x K, layout",
        use_cudagraph=True,
        rounds=5,
        verbose=verbose,
    )
