"""better-benchmark repro pointwise_48847cbfc2f6 (torchbench densenet121).

The DenseNet stem after its first convolution and the start of the first
dense block: an inference BatchNorm + ReLU of the contiguous bf16 activation
``[N, C, H, W]``, a max pooling with padding (3x3 window, stride 2, padding 1,
dilation 1, floor mode at this shape point; the pooling's offsets output is
dead), and the first dense layer's inference BatchNorm + ReLU of the pooled
activation. Both the pooled activation and its BatchNorm + ReLU are returned.
The pooling reads each activation element from several windows, so Inductor
materializes the activation and emits two pointwise kernels:

- ``triton_poi_fused_add_convert_element_type_mul_relu_sub_unsqueeze_0``:
  ``relu((x - mean) * rsqrt(var + 1e-05) * weight + bias)`` with the bf16
  per-channel statistics and affine parameters, computed in fp32 (the graph's
  sqrt/reciprocal/``* 1`` becomes ``rsqrt``, and its bf16 rounding before the
  ReLU is not materialized) and stored in bf16. Inductor indexes the
  contiguous activation as one flat dimension and recovers the channel with a
  division and a remainder; the port tiles the same storage as
  ``[N, C, H * W]``.
- ``triton_poi_fused__low_memory_max_pool_with_offsets_add_convert_element_type_mul_relu_sub_unsqueeze_1``:
  each output element loads its ``kernel_h * kernel_w`` window of the bf16
  activation (nine loads), every load masked to the image with ``-inf`` in
  the padding, and folds the fp32 values with a NaN-propagating maximum in
  row-major window order. It stores that maximum in bf16 (the first output)
  and, fused into the same kernel, the second BatchNorm + ReLU of it (four
  more per-channel bf16 loads, the same fp32 formula reading the fp32
  maximum; the second output, bf16). Inductor indexes the contiguous outputs
  as one flat dimension and recovers ``(n * C + c, oh, ow)`` and the channel
  from it; the port tiles the four dimensions ``(n, c, oh, ow)`` of the same
  storage and gathers the window with the same affine index math,
  ``(oh * stride_h - pad_h + i, ow * stride_w - pad_w + j)``.

Inductor's fp fusion contracts both BatchNorm affines into
``fma(normalized, weight, bias)``, which the port states with
``torch.addcmul``. The repro's inputs do not show it: with one set of
parameters per channel and a bf16 ``randn`` activation, the first kernel's 51
million elements are 225 thousand distinct computations, and both backends'
outputs equal Inductor's in every element with the affines written out as
well. On activations that hold every bf16 value of 61 binades per channel,
with parameters drawn again 20 times, the Triton backend with the affines
written out differs from Inductor in 6270 of 256901120 elements of the pooled
output and 256 of the second output, and with them stated in none; the CuTe
backend, whose compiler contracts the pairs itself, differs in none either
way.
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
        centered = (
            x[tile_n, tile_c, tile_s].to(torch.float32)
            - mean[tile_c].to(torch.float32)[None, :, None]
        )
        rstd = torch.rsqrt(var[tile_c].to(torch.float32) + 1e-05)
        y = centered * rstd[None, :, None]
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
def max_pool_padded_batchnorm_relu(
    x: torch.Tensor,
    mean: torch.Tensor,
    var: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    kernel_h: hl.constexpr,
    kernel_w: hl.constexpr,
    stride_h: hl.constexpr,
    stride_w: hl.constexpr,
    pad_h: hl.constexpr,
    pad_w: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    # x: [N, C, H, W] bf16, the contiguous activation; mean, var, weight,
    # bias: [C] bf16.
    batch, channels, height, width = x.shape
    out_h = (height + 2 * pad_h - kernel_h) // stride_h + 1
    out_w = (width + 2 * pad_w - kernel_w) // stride_w + 1
    pooled = torch.empty(
        [batch, channels, out_h, out_w], dtype=x.dtype, device=x.device
    )
    out = torch.empty([batch, channels, out_h, out_w], dtype=x.dtype, device=x.device)
    for tile_n, tile_c, tile_h, tile_w in hl.tile([batch, channels, out_h, out_w]):
        # The window's first row and column; negative in the padding.
        top = tile_h.index * stride_h - pad_h
        left = tile_w.index * stride_w - pad_w
        inside = ((top >= 0) & (top < height))[None, None, :, None] & (
            (left >= 0) & (left < width)
        )[None, None, None, :]
        value = hl.load(
            x, [tile_n, tile_c, top[:, None], left[None, :]], extra_mask=inside
        ).to(torch.float32)
        best = torch.where(inside, value, float("-inf"))
        for offset in hl.static_range(1, kernel_h * kernel_w):
            row = top + offset // kernel_w
            col = left + offset % kernel_w
            inside = ((row >= 0) & (row < height))[None, None, :, None] & (
                (col >= 0) & (col < width)
            )[None, None, None, :]
            value = hl.load(
                x, [tile_n, tile_c, row[:, None], col[None, :]], extra_mask=inside
            ).to(torch.float32)
            best = torch.maximum(best, torch.where(inside, value, float("-inf")))
        pooled[tile_n, tile_c, tile_h, tile_w] = best.to(pooled.dtype)
        centered = best - mean[tile_c].to(torch.float32)[None, :, None, None]
        rstd = torch.rsqrt(var[tile_c].to(torch.float32) + 1e-05)
        y = centered * rstd[None, :, None, None]
        # The same contraction as in the first kernel: fma(y, weight, bias).
        y = torch.addcmul(
            bias[tile_c].to(torch.float32)[None, :, None, None],
            y,
            weight[tile_c].to(torch.float32)[None, :, None, None],
        )
        out[tile_n, tile_c, tile_h, tile_w] = torch.relu(y).to(out.dtype)
    return pooled, out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    mean, x, var, weight, bias = inputs[:5]
    mean_1, var_1, weight_1, bias_1 = inputs[5:9]
    kernel_h, kernel_w = inputs[9]  # _shape_param_0 = kernel_size
    stride_h, stride_w = inputs[10]  # _shape_param_1 = stride
    n, c, h, w = x.shape
    act = batchnorm_relu(x.view(n, c, h * w), mean, var, weight, bias)
    # The graph's padding is the literal [1, 1] (and its dilation [1, 1]).
    pooled, out = max_pool_padded_batchnorm_relu(
        act.view(n, c, h, w),
        mean_1,
        var_1,
        weight_1,
        bias_1,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        1,
        1,
    )
    return pooled, out
