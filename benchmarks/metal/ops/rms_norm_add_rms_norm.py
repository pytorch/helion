"""rms_norm_add_rms_norm: the RMSNorm -> residual add -> RMSNorm between
decoder layers, ``h = res + rms_norm(x) * w1`` and ``rms_norm(h) * w2``.

An LLM's decoder layer ends with a post-norm whose output joins the residual
stream, and the next layer starts by normalizing that stream: three
row-wise passes that each read and write the hidden state.

- helion: ``rms_norm_add_rms_norm``, all three in one pass over each row.
- mlx: ``mx.fast.rms_norm``, an add and ``mx.fast.rms_norm`` (three kernels).
- torch_eager: ``F.rms_norm``, an add and ``F.rms_norm``; torch_compile
  fuses what it can.

Every provider returns (h, rms_norm(h) * w2) in fp16.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from . import f64
from ._llm_kernels import rms_norm_add_rms_norm

if TYPE_CHECKING:
    import mlx.core as mx

    from ..manifest import Case

MODE = "fwd"
HELION_KERNELS = (rms_norm_add_rms_norm,)
EPS1 = 1e-6
EPS2 = 1e-5


def inputs(case: Case, gen: torch.Generator) -> dict[str, torch.Tensor]:
    m, h = case.params["M"], case.params["H"]
    return {
        "x": torch.randn(m, h, generator=gen).to(torch.float16),
        "res": torch.randn(m, h, generator=gen).to(torch.float16),
        "w1": (1 + 0.1 * torch.randn(h, generator=gen)).to(torch.float16),
        "w2": (1 + 0.1 * torch.randn(h, generator=gen)).to(torch.float16),
    }


def _rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def reference(
    x: torch.Tensor, res: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    x, res, w1, w2 = f64(x, res, w1, w2)
    h = res + _rms(x, w1, EPS1)
    return h, _rms(h, w2, EPS2)


def eager(
    x: torch.Tensor, res: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    shape = [x.shape[-1]]
    h = res + F.rms_norm(x, shape, w1, EPS1)
    return h, F.rms_norm(h, shape, w2, EPS2)


def helion(
    x: torch.Tensor, res: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return rms_norm_add_rms_norm(x, res, w1, w2, EPS1, EPS2)


def mlx(
    x: mx.array, res: mx.array, w1: mx.array, w2: mx.array
) -> tuple[mx.array, mx.array]:
    import mlx.core as mx

    h = res + mx.fast.rms_norm(x, w1, EPS1)
    return h, mx.fast.rms_norm(h, w2, EPS2)
