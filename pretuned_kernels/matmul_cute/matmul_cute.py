"""Benchmark the public Helion matrix multiplication example on GB300."""

from __future__ import annotations

from pathlib import Path

import torch

from helion._testing import import_path

_HOME = Path(__file__).resolve().parents[1]
_example = import_path(_HOME.parent / "examples/matmul.py")
_example_kernel = import_path(_HOME / "_example_kernel.py")
_bench = import_path(_HOME / "_matrix_bench.py")
matmul_cute = _example_kernel.pretuned_cute_kernel(_example.matmul, __file__)
matmul_cute.settings.autotune_config_overrides = (
    _example.matmul.settings.autotune_config_overrides
)

# Input shape and layout map to Quack's tile N, swap_ab and dynamic persistence.
CASES = {
    ((4096, 4096, 4096), "NN"): (512, False, False),
    ((2048, 14336, 4096), "NT"): (256, False, True),
    ((8192, 1024, 4096), "NN"): (512, False, False),
    ((2048, 4096, 14336), "NN"): (256, True, False),
}


def correctness_check(cases: tuple | None = None) -> None:
    for case in tuple(CASES) if cases is None else cases:
        a, b = _bench.inputs(case)
        torch.testing.assert_close(
            matmul_cute(a, b), torch.mm(a, b), rtol=1e-2, atol=0.1
        )


def use_cudagraph() -> bool:
    return True


def main(verbose: bool = True) -> dict:
    return _bench.measure(matmul_cute, torch.mm, CASES, verbose=verbose)


if __name__ == "__main__":
    main()
