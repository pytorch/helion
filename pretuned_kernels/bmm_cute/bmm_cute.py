"""Benchmark examples/bmm.py on GB300 with contiguous and transposed weights."""

from __future__ import annotations

from pathlib import Path
import sys

import torch

from helion._testing import import_path

_HOME = Path(__file__).resolve().parents[1]
_example = import_path(_HOME.parent / "examples/bmm.py")
_example_kernel = import_path(_HOME / "_example_kernel.py")
bmm_cute = _example_kernel.pretuned_cute_kernel(_example.bmm, __file__)

_LAYOUTS = ("NN", "NT")


def _inputs(layout: str) -> tuple[torch.Tensor, torch.Tensor]:
    a = torch.randn(16, 512, 1024, dtype=torch.bfloat16, device="cuda")
    shape = (1024, 768) if layout == "NN" else (768, 1024)
    b = torch.randn(16, *shape, dtype=a.dtype, device=a.device)
    return a, b if layout == "NN" else b.mT


def correctness_check() -> None:
    for layout in _LAYOUTS:
        a, b = _inputs(layout)
        torch.testing.assert_close(bmm_cute(a, b), torch.bmm(a, b), rtol=1e-2, atol=0.1)


def use_cudagraph() -> bool:
    return True


def main(verbose: bool = True) -> dict:
    sys.path.insert(0, str(_HOME))
    from _bench import run_sweep

    compiled = torch.compile(
        torch.bmm,
        fullgraph=True,
        dynamic=False,
        options={
            "max_autotune": True,
            "coordinate_descent_tuning": True,
            "triton.multi_kernel": 1,
            "triton.cudagraphs": False,
        },
    )

    def make_calls(layout: str) -> tuple:
        a, b = _inputs(layout)
        baselines = [
            ("torch", lambda: torch.bmm(a, b)),
            ("torch_compile", lambda: compiled(a, b)),
        ]
        return lambda: bmm_cute(a, b), baselines, layout

    return run_sweep(
        _LAYOUTS,
        make_calls,
        shape_header="B=16 M=512 N=768 K=1024",
        use_cudagraph=use_cudagraph(),
        rounds=5,
        verbose=verbose,
    )


if __name__ == "__main__":
    main()
