"""better-benchmark repro pointwise_795cdbe23b17 (timm nfnet_l0, tf_efficientnet_b0).

Inductor emits one pointwise kernel,
``triton_poi_fused_add_convert_element_type_div_exp_neg_0``: the SiLU of a
bf16 activation written out as ``x / (exp(-x) + 1)`` (a true division, not
``x * sigmoid(x)``), computed in fp32 and stored in bf16 in the input's
layout. The activation is a dense ``[N, C, H, W]`` tensor, channels-last at
the ported shape point and at nfnet_l0's others, contiguous ``[N, C, 1, 1]``
at tf_efficientnet_b0's (its squeeze-excite), and Inductor indexes its storage
as one flat dimension of ``N * C * H * W`` elements (one load and one store
per element). The port tiles the same flat view of the storage, which the host
takes in either layout, and the host views the flat output back.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def silu_exp(x: torch.Tensor) -> torch.Tensor:
    # x: [n], the activation's dense storage as one flat dimension.
    n = x.size(0)
    out = torch.empty([n], dtype=x.dtype, device=x.device)
    for tile_n in hl.tile(n):
        v = x[tile_n].to(torch.float32)
        out[tile_n] = (v / (torch.exp(-v) + 1)).to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    arg0_1 = inputs[0]
    if arg0_1.is_contiguous():
        return (silu_exp(arg0_1.view(-1)).view(arg0_1.shape),)
    if not arg0_1.is_contiguous(memory_format=torch.channels_last):
        raise ValueError("this port handles contiguous and channels-last activations")
    n, c, h, w = arg0_1.shape
    out = silu_exp(arg0_1.permute(0, 2, 3, 1).view(-1))
    return (out.view(n, h, w, c).permute(0, 3, 1, 2),)
