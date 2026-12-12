"""better-benchmark repro pointwise_3ebefe8b6cfb (torchbench squeezenet1_1).

The end of a SqueezeNet Fire module: the ReLUs of the two expand branches
(contiguous bf16 ``[N, C_i, H, W]`` activations) concatenated along the
channels. Inductor emits one pointwise kernel, ``triton_poi_fused_cat_relu_0``,
over the contiguous ``[N, C0 + C1, H, W]`` output, indexed as one flat
dimension with the channel and the position in the plane recovered by
divisions and remainders (``channel = (index // (H * W)) % (C0 + C1)``,
``position = index % (H * W)``). Each branch is one load masked to the
branch's channel range, so an element reads one activation; the
NaN-propagating ReLUs (``maximum(0, x)``) are computed in fp32, merged with a
``where`` and stored in bf16.

The port tiles the same storage as ``[N, C0 + C1, H * W]`` (the activations
are ``[N, C_i, H * W]`` views) with the same masked loads, and returns the
``[N, C0 + C1, H, W]`` view of it.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def relu_cat(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    # x0, x1: [N, C_i, H*W] bf16 views of the contiguous activations.
    # Returns cat([relu(x0), relu(x1)], 1) as [N, C0 + C1, H*W].
    batch, channels0, plane = x0.shape
    channels = channels0 + x1.size(1)
    out = torch.empty([batch, channels, plane], dtype=x0.dtype, device=x0.device)
    for tile_n, tile_c, tile_s in hl.tile([batch, channels, plane]):
        c = tile_c.index
        from_x0 = (c < channels0)[None, :, None]
        from_x1 = (c >= channels0)[None, :, None]
        y0 = torch.relu(
            hl.load(x0, [tile_n, tile_c, tile_s], extra_mask=from_x0).to(torch.float32)
        )
        y1 = torch.relu(
            hl.load(x1, [tile_n, c - channels0, tile_s], extra_mask=from_x1).to(
                torch.float32
            )
        )
        out[tile_n, tile_c, tile_s] = torch.where(from_x0, y0, y1).to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    arg0_1, arg1_1 = inputs[:2]
    n, c0, h, w = arg0_1.shape
    c1 = arg1_1.size(1)
    plane = h * w
    cat = relu_cat(arg0_1.view(n, c0, plane), arg1_1.view(n, c1, plane))
    return (cat.view(n, c0 + c1, h, w),)
