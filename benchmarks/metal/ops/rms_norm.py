"""rms_norm: ``y = weight * x * rsqrt(mean(x**2, -1) + eps)``.

- helion: the example's ``rms_norm_fwd``.
- torch_eager: ``F.rms_norm``, PyTorch's RMSNorm, one fused kernel on MPS
  (``aten._fused_rms_norm``), rather than the example's baseline, the
  Hugging Face formula of six kernels (``rms_norm_pytorch``);
  torch_compile compiles the same.
- mlx: ``mx.fast.rms_norm``.

The weight is random rather than ones, so a provider that drops its multiply
fails the check.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from . import f64
from helion._testing import import_example

_examples_rms_norm = import_example("rms_norm")
rms_norm_fwd = _examples_rms_norm.rms_norm_fwd

if TYPE_CHECKING:
    import mlx.core as mx

    from ..manifest import Case

MODE = "fwd"
HELION_KERNELS = (rms_norm_fwd,)
EPS = 1e-6


def inputs(case: Case, gen: torch.Generator) -> dict[str, torch.Tensor]:
    m, h = case.params["M"], case.params["H"]
    return {
        "x": torch.randn(m, h, generator=gen),
        "weight": 1 + 0.1 * torch.randn(h, generator=gen),
    }


def reference(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    x, weight = f64(x, weight)
    return weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)


def eager(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, [x.shape[-1]], weight, EPS)


def helion(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return rms_norm_fwd(x, weight, EPS)[0]


def mlx(x: mx.array, weight: mx.array) -> mx.array:
    import mlx.core as mx

    return mx.fast.rms_norm(x, weight, EPS)
