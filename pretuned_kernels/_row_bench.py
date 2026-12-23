"""Time standalone row reductions on the same inputs and CUDA graph timer."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

import helion
from helion._testing import import_path

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.runtime.kernel import Kernel


def measure(
    kernel: Kernel,
    triton_kernel: Kernel,
    args: tuple,
    reference: Callable,
    triton_config: dict,
    *,
    verbose: bool,
) -> dict:
    run_sweep = import_path(Path(__file__).with_name("_bench.py")).run_sweep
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
    bound = triton_kernel.bind(args)
    bound.set_config(helion.Config.from_dict(triton_config))

    def calls(shape: tuple[int, int]) -> tuple:
        m, n = shape
        baselines = [
            ("torch", lambda: reference(*args)),
            ("torch_compile", lambda: compiled(*args)),
            ("helion_triton", lambda: bound(*args)),
        ]
        return lambda: kernel(*args), baselines, f"{m:>7d}  {n:>5d}"

    return run_sweep(
        [tuple(args[0].shape)],
        calls,
        use_cudagraph=True,
        rounds=5,
        shape_header=f"{'M':>7s}  {'N':>5s}",
        verbose=verbose,
    )
