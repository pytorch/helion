"""GB300 pointwise sweeps over contiguous FP32 and BF16 vectors."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import torch

import helion
from helion._testing import import_path
import helion.language as hl

LENGTHS = {torch.float32: 67108864, torch.bfloat16: 33554432}


@helion.aot_kernel(backend="cute", static_shapes=True)
def threshold(x: torch.Tensor) -> torch.Tensor:
    """Replace values at or below 0.25 with -0.5, preserving NaNs."""
    assert x.ndim == 1
    out = torch.empty_like(x)
    for pos in hl.tile(x.size(0)):
        v = x[pos]
        out[pos] = torch.where(v <= 0.25, -0.5, v)
    return out


@helion.aot_kernel(backend="cute", static_shapes=True)
def hardsigmoid(x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 1
    out = torch.empty_like(x)
    for pos in hl.tile(x.size(0)):
        v = x[pos].float()
        out[pos] = (torch.clamp(v + 3.0, 0.0, 6.0) * (1.0 / 6.0)).to(x.dtype)
    return out


@helion.aot_kernel(backend="cute", static_shapes=True)
def heaviside(x: torch.Tensor, zeros: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 1 and zeros.shape == x.shape and zeros.dtype == x.dtype
    out = torch.empty_like(x)
    for pos in hl.tile(x.size(0)):
        v = x[pos]
        out[pos] = torch.where(v == 0, zeros[pos], (v > 0).to(v.dtype))
    return out


@helion.aot_kernel(backend="cute", static_shapes=True)
def addcdiv(x: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Add half the elementwise quotient of b and c to x."""
    assert x.ndim == 1 and x.shape == b.shape and x.shape == c.shape
    assert x.dtype == b.dtype and x.dtype == c.dtype
    out = torch.empty_like(x)
    for pos in hl.tile(x.size(0)):
        out[pos] = torch.addcdiv(x[pos], b[pos], c[pos], value=0.5)
    return out


@helion.aot_kernel(backend="cute", static_shapes=True)
def cosh_(x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 1
    for pos in hl.tile(x.size(0)):
        x[pos] = torch.cosh(x[pos])
    return x


@helion.aot_kernel(backend="cute", static_shapes=True)
def log1p_(x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 1
    for pos in hl.tile(x.size(0)):
        x[pos] = torch.log1p(x[pos])
    return x


@helion.aot_kernel(backend="cute", static_shapes=True)
def rsqrt_(x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 1
    for pos in hl.tile(x.size(0)):
        x[pos] = torch.rsqrt(x[pos])
    return x


@helion.aot_kernel(backend="cute", static_shapes=True)
def sinc(x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 1
    out = torch.empty_like(x)
    for pos in hl.tile(x.size(0)):
        out[pos] = torch.sinc(x[pos])
    return out


@helion.aot_kernel(backend="cute", static_shapes=True)
def where(mask: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 1 and mask.shape == x.shape and y.shape == x.shape
    assert mask.dtype == torch.bool and y.dtype == x.dtype
    out = torch.empty_like(x)
    for pos in hl.tile(x.size(0)):
        out[pos] = torch.where(mask[pos], x[pos], y[pos])
    return out


# Give each baseline its own Dynamo cache. Compiling the builtins directly
# shares a recompile limit with the matrix benchmarks in the same process.
def _threshold(x: torch.Tensor) -> torch.Tensor:
    return torch.threshold(x, 0.25, -0.5)


def _hardsigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.hardsigmoid(x)


def _heaviside(x: torch.Tensor, zeros: torch.Tensor) -> torch.Tensor:
    return torch.heaviside(x, zeros)


def _addcdiv(x: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    return torch.addcdiv(x, b, c, value=0.5)


def _cosh_(x: torch.Tensor) -> torch.Tensor:
    return x.cosh_()


def _log1p_(x: torch.Tensor) -> torch.Tensor:
    return x.log1p_()


def _rsqrt_(x: torch.Tensor) -> torch.Tensor:
    return x.rsqrt_()


def _sinc(x: torch.Tensor) -> torch.Tensor:
    return torch.sinc(x)


def _where(mask: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.where(mask, x, y)


OPERATIONS = {
    "threshold": (threshold, _threshold),
    "hardsigmoid": (hardsigmoid, _hardsigmoid),
    "heaviside": (heaviside, _heaviside),
    "addcdiv": (addcdiv, _addcdiv),
    "cosh_": (cosh_, _cosh_),
    "log1p_": (log1p_, _log1p_),
    "rsqrt_": (rsqrt_, _rsqrt_),
    "sinc": (sinc, _sinc),
    "where": (where, _where),
}
# These write over their input, so the benchmark gives each launch the output of
# the one before. Their time does not depend on the values.
IN_PLACE = ("cosh_", "log1p_", "rsqrt_")


def inputs(name: str, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    x = torch.randn(LENGTHS[dtype], device="cuda", dtype=dtype)
    if name == "heaviside":
        x[::19] = 0
        return x, torch.rand_like(x)
    if name == "addcdiv":
        return x, torch.randn_like(x), torch.rand_like(x) + 0.5
    if name == "where":
        return torch.rand_like(x) > 0.25, x, torch.randn_like(x)
    if name == "cosh_":
        return (x * 2,)
    if name in ("log1p_", "rsqrt_"):
        return (x.abs() + 0.001,)
    return (x,)


def use_cudagraph() -> bool:
    return True


def main(verbose: bool = True) -> dict:
    bench = import_path(Path(__file__).resolve().parents[1] / "_bench.py")
    compiled = {
        name: torch.compile(reference, fullgraph=True, dynamic=False)
        for name, (_, reference) in OPERATIONS.items()
    }

    def calls(case: tuple[str, torch.dtype]) -> tuple:
        name, dtype = case
        kernel, reference = OPERATIONS[name]
        args = inputs(name, dtype)
        return (
            partial(kernel, *args),
            [
                ("torch", partial(reference, *args)),
                ("torch_compile", partial(compiled[name], *args)),
            ],
            f"{name:>12s}  {str(dtype).removeprefix('torch.'):>8s}",
        )

    return bench.run_sweep(
        [(name, dt) for name in OPERATIONS for dt in LENGTHS],
        calls,
        shape_header="   Operation     Dtype",
        use_cudagraph=True,
        rounds=3,
        verbose=verbose,
    )


if __name__ == "__main__":
    main()
