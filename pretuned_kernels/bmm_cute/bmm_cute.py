"""Benchmark the public Helion batched matrix multiplication example on GB300."""

from __future__ import annotations

from pathlib import Path

import torch

from helion._testing import import_path

_HOME = Path(__file__).resolve().parents[1]
_example = import_path(_HOME.parent / "examples/bmm.py")
_example_kernel = import_path(_HOME / "_example_kernel.py")
_bench = import_path(_HOME / "_matrix_bench.py")
bmm_cute = _example_kernel.pretuned_cute_kernel(_example.bmm, __file__)

# Input shape and layout map to Quack's tile N, swap_ab and dynamic persistence.
CASES = {
    ((32, 1024, 1024, 1024), "NN"): (256, False, True),
    ((16, 512, 768, 1024), "NN"): (192, True, True),
    ((8, 4096, 4096, 128), "NN"): (256, False, True),
    ((16, 512, 768, 1024), "NT"): (192, True, False),
}


def correctness_check(cases: tuple | None = None) -> None:
    for case in tuple(CASES) if cases is None else cases:
        a, b = _bench.inputs(case)
        torch.testing.assert_close(bmm_cute(a, b), torch.bmm(a, b), rtol=1e-2, atol=0.1)


def use_cudagraph() -> bool:
    return True


def main(verbose: bool = True) -> dict:
    return _bench.measure(bmm_cute, torch.bmm, CASES, verbose=verbose)


if __name__ == "__main__":
    main()
