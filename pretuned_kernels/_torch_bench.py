"""Compare CuTe with eager PyTorch and both stock Inductor settings on GB300."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from helion._testing import import_path
from helion.autotuner.benchmarking import release_l2_pins

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence


def measure(
    kernel: Callable,
    reference: Callable,
    inputs: Callable,
    shapes: Sequence[tuple[int, ...]],
    *,
    verbose: bool,
    rtol: float,
    atol: float,
) -> dict:
    bench = import_path(Path(__file__).with_name("_bench.py"))
    # The faster Inductor setting can change with the shape. Capture all
    # implementations once and rotate their replays on the same inputs.
    compiled = torch.compile(
        reference, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    tuned = torch.compile(
        reference,
        fullgraph=True,
        dynamic=False,
        options={
            "triton.cudagraphs": False,
            "max_autotune": True,
            "coordinate_descent_tuning": True,
            "triton.multi_kernel": 1,
        },
    )

    references = (
        ("torch", reference),
        ("torch_compile", compiled),
        ("torch_compile_tuned", tuned),
    )

    def make_calls(shape: tuple[int, ...]) -> tuple:
        args = inputs(*shape)
        expected = reference(*args)

        def capture(fn: Callable) -> Callable:
            if fn is not reference:
                torch.testing.assert_close(fn(*args), expected, rtol=rtol, atol=atol)
            return bench.captured_replay(lambda: fn(*args))

        baselines = [(name, capture(fn)) for name, fn in references]
        return capture(kernel), baselines, "x".join(map(str, shape))

    return bench.run_sweep(
        shapes,
        make_calls,
        use_cudagraph=False,
        pre_captured_cudagraph=True,
        # A cache clear alone can leave evict-last operands warm. Sweep
        # before every replay, including the references, outside the timer.
        make_resets=lambda shape: [release_l2_pins] * (1 + len(references)),
        shape_header="Shape",
        verbose=verbose,
    )
