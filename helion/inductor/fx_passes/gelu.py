"""Decompose the tanh approximation to GELU on CuTe.

The approximate operator specifies a function whose evaluation can
vary by backend. A program that spells out tanh specifies that operation
itself. Keep it intact. Different rounding of approximate GELU can still
change a following product, including whether it overflows.
"""

from __future__ import annotations

import math

import torch
from torch._inductor import config as inductor_config
from torch._inductor import decomposition

from .. import config
from ..support import HALF_DTYPES
from ..support import numerics_modes

_GELU = torch.ops.aten.gelu.default
_PREVIOUS = decomposition.decompositions[_GELU]


def gelu(a: torch.Tensor, approximate: str = "none") -> object:
    if (
        approximate != "tanh"
        or inductor_config.cuda_backend != "helion"
        or config.backend != "cute"
        or a.device.type != "cuda"
        or a.dtype not in HALF_DTYPES
        or inductor_config.emulate_precision_casts
        or numerics_modes()
    ):
        return _PREVIOUS(a, approximate=approximate)

    # (1 + tanh(t)) / 2 = sigmoid(2 * t). Avoid subtracting nearly
    # equal values in the negative tail. As in the original decomposition,
    # a fused pointwise consumer may read this result in FP32.
    x = a.float()
    t = math.sqrt(2 / math.pi) * (x + 0.044715 * (x * x * x))
    return (x * torch.sigmoid(t * 2.0)).to(a.dtype)


def register_gelu() -> None:
    decomposition.decompositions[_GELU] = gelu
    decomposition.fast_random_decomps.cache_clear()
