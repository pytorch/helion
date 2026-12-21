"""better-benchmark repro pointwise_47bdc8c7c0cd (hf DistillGPT2, GPT2ForSequenceClassification).

Inductor emits one pointwise kernel,
``triton_poi_fused_add_convert_element_type_mul_pow_tanh_view_0``: the
tanh-approximate GELU of a bf16 activation (GPT-2's ``NewGELUActivation``,
which autocast runs in fp32),
``(x * 0.5) * (tanh((x + x**3 * 0.044715) * 0.7978845608028654) + 1)``,
computed in fp32 and stored in bf16 (Inductor, and Helion on both backends,
expand ``pow(x, 3.0)`` into ``(x * x) * x``; the graph's bf16 ``x * 0.5`` is
not rounded before the last product, and it is exact in bf16 anyway). The
graph's views (``[rows, cols] -> [batch, seq, cols] -> [rows, cols]``) are
free and the input is contiguous, so Inductor indexes it as one flat
dimension of ``rows * cols`` elements (one load and one store per element);
the port tiles the same flat view. The repro returns the ``[rows, cols]``
activation and its transpose, a view of the same buffer in Inductor's wrapper
and here.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    flat = x.view(-1)
    n = flat.size(0)
    out = torch.empty([n], dtype=x.dtype, device=x.device)
    for tile_n in hl.tile(n):
        v = flat[tile_n].to(torch.float32)
        half = v * 0.5
        cube = torch.pow(v, 3.0)
        inner = (v + cube * 0.044715) * 0.7978845608028654
        out[tile_n] = (half * (torch.tanh(inner) + 1.0)).to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    arg0_1 = inputs[0]
    out_shape = inputs[2]  # _shape_param_1 = [-1, cols]
    out = gelu_tanh(arg0_1).view(out_shape)
    return (out, out.permute(1, 0))
