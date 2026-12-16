"""rms_norm-bwd: gradients of rms_norm for x and weight, backward only.

Its eager is the example's baseline, the Hugging Face formula
(``rms_norm_pytorch``) that autograd differentiates, and its weight is ones,
as the dashboard's; the forward cell, rms_norm, runs ``F.rms_norm`` on a
random weight instead (see rms_norm.py).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from . import f64
from . import rms_norm as fwd
from helion._testing import import_example

_examples_rms_norm = import_example("rms_norm")
rms_norm = _examples_rms_norm.rms_norm
rms_norm_bwd = _examples_rms_norm.rms_norm_bwd
rms_norm_fwd = _examples_rms_norm.rms_norm_fwd
rms_norm_pytorch = _examples_rms_norm.rms_norm_pytorch

if TYPE_CHECKING:
    from ..manifest import Case

MODE = "bwd"
GRAD_WRT = ("x", "weight")
HELION_KERNELS = (rms_norm_fwd, rms_norm_bwd)


def inputs(case: Case, gen: torch.Generator) -> dict[str, torch.Tensor]:
    m, h = case.params["M"], case.params["H"]
    x = torch.randn(m, h, generator=gen)
    return {
        "x": x,
        "weight": torch.ones(h),
        "dy": 0.1 * torch.randn(x.shape, generator=gen),
    }


def reference(
    x: torch.Tensor, weight: torch.Tensor, dy: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    x, weight = (t.requires_grad_() for t in f64(x, weight))
    (dy,) = f64(dy)
    y = fwd.reference(x, weight)
    return torch.autograd.grad(y, (x, weight), dy)


mlx = fwd.mlx


def eager(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return rms_norm_pytorch(x, weight, fwd.EPS)


def helion(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # The example's autograd wrapper: the harness differentiates it.
    return rms_norm(x, weight, eps=fwd.EPS)
