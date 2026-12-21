"""better-benchmark repro pointwise_f11bfb86b6b6 (timm visformer_small).

Inductor emits one pointwise kernel,
``triton_poi_fused_add_convert_element_type_mul_sub_unsqueeze_0``: a residual
add of two channels-last bf16 ``[N, C, H, W]`` activations followed by the
next block's BatchNorm in inference,
``(sum - mean) * rsqrt(var + 1e-5) * weight + bias`` with per-channel bf16
statistics and affine parameters. Both the sum and the normalized activation
are outputs, stored in bf16 in the inputs' layout. Inductor indexes the dense
storage as one flat dimension with ``channel = index % C`` for the four
per-channel loads (six loads and two stores per element) and computes
everything in fp32: the graph's sqrt/reciprocal/``* 1`` becomes ``rsqrt``, and
the BatchNorm reads the fp32 sum, not the bf16 value the kernel stores for the
graph's ``add`` (no ``emulate_precision_casts``). Inductor's fp fusion
contracts the product with ``weight`` into the add of ``bias``,
``fma(y, weight, bias)``, which the port states with ``torch.addcmul``: both
backends' outputs then equal Inductor's bit for bit, where the product and the
add written out round twice on the Triton backend (215 of the 19.3M normalized
elements differ by one or two bf16 steps at 128x192x28x28). The port tiles the
same storage as ``[N*H*W, C]`` (a view of each channels-last input; the host
views both outputs back), with the per-channel vectors loaded once per channel
tile. Every shape point of the repro is channels-last; ``forward()`` rejects
other layouts.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def add_bn(
    x0: torch.Tensor,
    x1: torch.Tensor,
    mean: torch.Tensor,
    var: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # x0, x1: [N*H*W, C], views of the channels-last activations; the rest [C].
    rows, channels = x0.shape
    out_sum = torch.empty([rows, channels], dtype=x0.dtype, device=x0.device)
    out = torch.empty([rows, channels], dtype=x0.dtype, device=x0.device)
    for tile_r, tile_c in hl.tile([rows, channels]):
        total = x0[tile_r, tile_c].to(torch.float32) + x1[tile_r, tile_c].to(
            torch.float32
        )
        out_sum[tile_r, tile_c] = total.to(out_sum.dtype)
        y = total - mean[tile_c].to(torch.float32)
        y = y * torch.rsqrt(var[tile_c].to(torch.float32) + 1e-05)
        # y * weight + bias as Inductor's kernel computes it: fp fusion
        # contracts the product into the add, fma(y, weight, bias).
        y = torch.addcmul(
            bias[tile_c].to(torch.float32), y, weight[tile_c].to(torch.float32)
        )
        out[tile_r, tile_c] = y.to(out.dtype)
    return out_sum, out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    x0, x1, mean, var, weight, bias = inputs[:6]
    if not (
        x0.is_contiguous(memory_format=torch.channels_last)
        and x1.is_contiguous(memory_format=torch.channels_last)
    ):
        raise ValueError("this port handles channels-last activations")
    n, c, h, w = x0.shape
    rows = n * h * w
    out_sum, out = add_bn(
        x0.permute(0, 2, 3, 1).view(rows, c),
        x1.permute(0, 2, 3, 1).view(rows, c),
        mean,
        var,
        weight,
        bias,
    )
    return (
        out_sum.view(n, h, w, c).permute(0, 3, 1, 2),
        out.view(n, h, w, c).permute(0, 3, 1, 2),
    )
