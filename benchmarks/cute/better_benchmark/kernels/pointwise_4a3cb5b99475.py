"""better-benchmark repro pointwise_4a3cb5b99475 (hf MobileBertForMaskedLM, M2M100 training).

Inductor emits one pointwise kernel, ``triton_poi_fused_le_relu_view_0``: the
ReLU of a bf16 activation, ``maximum(0, x)`` (NaN-propagating), computed in
fp32 and stored in bf16, together with the mask the ReLU's backward reads,
``relu(x) <= 0`` (compared in fp32 before the bf16 store, which is exact for a
ReLU; false for a NaN), stored as bool. The graph's views
(``[rows, cols] -> [batch, seq, cols] -> [rows, cols]``) are free and the input
is contiguous, so Inductor indexes it as one flat dimension of ``rows * cols``
elements (one load and two stores per element); the port tiles the same flat
view. The host views the activation as ``[rows, cols]`` and the mask as
``[batch, seq, cols]`` like the graph.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def relu_le_mask(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    flat = x.view(-1)
    n = flat.size(0)
    out = torch.empty([n], dtype=x.dtype, device=x.device)
    mask = torch.empty([n], dtype=torch.bool, device=x.device)
    for tile_n in hl.tile(n):
        v = torch.relu(flat[tile_n].to(torch.float32))
        out[tile_n] = v.to(out.dtype)
        mask[tile_n] = v <= 0.0
    return out, mask


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    arg0_1 = inputs[0]
    relu_shape = inputs[1]  # _shape_param_0 = [batch, seq, cols]
    out_shape = inputs[2]  # _shape_param_1 = [rows, cols]
    out, mask = relu_le_mask(arg0_1)
    return (out.view(out_shape), mask.view(relu_shape))
