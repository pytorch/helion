"""better-benchmark repro pointwise_7ebac70550be (torchbench pytorch_unet).

The end of a U-Net encoder stage: an inference BatchNorm + ReLU of the
contiguous bf16 activation ``[N, C, H, W]`` with per-channel bf16 statistics
and affine parameters, followed by the 2x2 max pooling that starts the next
stage (stride 2, no padding, dilation 1, floor mode at this shape point; the
pooling's offsets output is dead). The activation is returned (the decoder's
skip connection) as well as pooled, so Inductor materializes it and emits two
pointwise kernels:

- ``triton_poi_fused_add_convert_element_type_mul_relu_sub_unsqueeze_0``:
  ``relu((x - mean) * rsqrt(var + 1e-05) * weight + bias)``, computed in fp32
  (the graph's sqrt/reciprocal/``* 1`` becomes ``rsqrt``, and its bf16
  rounding before the ReLU is not materialized) and stored in bf16: one load
  of the activation, four per-channel loads and one store per element.
  Inductor's fp fusion contracts the affine's last product into its add,
  ``fma((x - mean) * rsqrt(var + 1e-05), weight, bias)``, which the port
  states with ``torch.addcmul``: both backends' outputs then equal Inductor's
  bit for bit, where the product and the add written out round twice on the
  Triton backend (619 of the 39.3M activation elements and 8 of the 9.8M
  pooled ones differ by one bf16 step at 1x64x640x959). Inductor indexes the
  contiguous activation as one flat dimension and recovers the channel with
  a division; the port tiles the same storage as ``[N, C, H * W]``.
- ``triton_poi_fused__low_memory_max_pool_with_offsets_1``: each output
  element loads its ``kernel_h * kernel_w`` window of the stored bf16
  activation (four unmasked loads) and folds the fp32 values with a
  NaN-propagating maximum in row-major window order before the bf16 store.
  Inductor indexes the contiguous output as one flat dimension and recovers
  the window's position from it with a division and a remainder; the port
  tiles ``(n * C + c, oh, ow)`` of the same storage (``[N*C, H, W]`` and
  ``[N*C, OH, OW]`` views) and gathers the window with the same affine index
  math, ``(oh * stride_h + i, ow * stride_w + j)``.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def batchnorm_relu(
    x: torch.Tensor,
    mean: torch.Tensor,
    var: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    # x: [N, C, H*W] bf16; mean, var, weight, bias: [C] bf16.
    batch, channels, plane = x.shape
    out = torch.empty([batch, channels, plane], dtype=x.dtype, device=x.device)
    for tile_n, tile_c, tile_s in hl.tile([batch, channels, plane]):
        y = x[tile_n, tile_c, tile_s].to(torch.float32)
        y = y - mean[tile_c].to(torch.float32)[None, :, None]
        y = y * torch.rsqrt(var[tile_c].to(torch.float32) + 1e-05)[None, :, None]
        # y * weight + bias as Inductor's kernel computes it: fp fusion
        # contracts the product into the add, fma(y, weight, bias).
        y = torch.addcmul(
            bias[tile_c].to(torch.float32)[None, :, None],
            y,
            weight[tile_c].to(torch.float32)[None, :, None],
        )
        out[tile_n, tile_c, tile_s] = torch.relu(y).to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def max_pool(
    x: torch.Tensor,
    kernel_h: hl.constexpr,
    kernel_w: hl.constexpr,
    stride_h: hl.constexpr,
    stride_w: hl.constexpr,
) -> torch.Tensor:
    # x: [N*C, H, W], a view of the contiguous activation.
    planes, height, width = x.shape
    out_h = (height - kernel_h) // stride_h + 1
    out_w = (width - kernel_w) // stride_w + 1
    out = torch.empty([planes, out_h, out_w], dtype=x.dtype, device=x.device)
    for tile_p, tile_h, tile_w in hl.tile([planes, out_h, out_w]):
        # The window's first row and column.
        row = (tile_h.index * stride_h)[:, None]
        col = (tile_w.index * stride_w)[None, :]
        best = x[tile_p, row, col].to(torch.float32)
        for offset in hl.static_range(1, kernel_h * kernel_w):
            i = offset // kernel_w
            j = offset % kernel_w
            value = x[tile_p, row + i, col + j].to(torch.float32)
            best = torch.maximum(best, value)
        out[tile_p, tile_h, tile_w] = best.to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    mean, x, var, weight, bias = inputs[:5]
    kernel_h, kernel_w = inputs[5]  # _shape_param_0 = kernel_size
    stride_h, stride_w = inputs[6]  # _shape_param_1 = stride
    n, c, h, w = x.shape
    act = batchnorm_relu(x.view(n, c, h * w), mean, var, weight, bias)
    # The graph's padding is the literal [0, 0] (and its dilation [1, 1]).
    pooled = max_pool(act.view(n * c, h, w), kernel_h, kernel_w, stride_h, stride_w)
    return act.view(n, c, h, w), pooled.view(n, c, pooled.size(1), pooled.size(2))
