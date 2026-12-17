"""better-benchmark repro pointwise_46ffe591b5ee (timm tf_efficientnet_b0).

A BatchNorm in inference followed by SiLU and TensorFlow-style "same" padding
for the next stride-2 5x5 convolution (one zero row above and two below, one
zero column at the left and two at the right: the graph's
``constant_pad_nd(..., [1, 2, 1, 2], 0.0)``, its pad a shape parameter), of a
channels-last bf16 ``[N, C, H, W]`` activation with per-channel bf16
statistics and affine parameters. Inductor emits two pointwise kernels, the
BatchNorm over the image and the SiLU over the padded output:

- ``triton_poi_fused_add_convert_element_type_mul_sub_unsqueeze_0``:
  ``y = (x - mean) * rsqrt(var + 0.001) * weight + bias``, computed in fp32
  and stored in an fp32 channels-last ``[N, C, H, W]`` buffer (the graph's
  sqrt/reciprocal/``* 1`` becomes ``rsqrt``, and the graph's bf16 rounding of
  the BatchNorm output, a cast to bf16 and back, is not materialized: no
  ``emulate_precision_casts``). Inductor's fp fusion contracts the affine
  into ``fma(normalized, weight, bias)``, which the port states with
  ``torch.addcmul``. Inductor indexes the dense storage as one flat
  dimension with ``channel = index % C`` for the four per-channel loads
  (five loads and one store per element). The port tiles the same storage as
  ``[N*H*W, C]`` (a view of the channels-last input) and loads the
  per-channel vectors once per channel tile.
- ``triton_poi_fused_add_constant_pad_nd_convert_element_type_div_exp_neg_1``:
  a pointwise kernel over the dense channels-last
  ``[N, C, H + top + bottom, W + left + right]`` bf16 output, indexed as one
  flat dimension from which Inductor recovers the batch, row and column with
  divisions and remainders. Each element loads the fp32 buffer at
  ``(row - top, column - left)``, masked to the rows and columns inside the
  image (the masked lanes read as zero), computes ``y / (exp(-y) + 1)`` in
  fp32, selects zero in the padding and stores bf16. The port tiles the
  ``[N, H + top + bottom, W + left + right, C]`` storage view with the same
  shifted masked load and select.

The output is returned as the channels-last view of that storage.

With the fused affine stated, both backends' fp32 BatchNorm buffers are equal
and their outputs equal Inductor's in every element at the 128x144x56x56
shape point. With the product and the add written out, the CuTe backend's
does as well (its compiler contracts the pair itself), while the Triton
backend's buffer differs in 12% of its elements and 512 of the output's
64161792 elements differ from Inductor's.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def batchnorm_inference(
    x: torch.Tensor,
    mean: torch.Tensor,
    var: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    # x: [N*H*W, C], a view of the channels-last activation; the rest [C].
    rows, channels = x.shape
    out = torch.empty([rows, channels], dtype=torch.float32, device=x.device)
    for tile_r, tile_c in hl.tile([rows, channels]):
        y = x[tile_r, tile_c].to(torch.float32) - mean[tile_c].to(torch.float32)
        y = y * torch.rsqrt(var[tile_c].to(torch.float32) + 0.001)
        # y * weight + bias as Inductor's kernel computes it: fp fusion
        # contracts the product into the add, fma(y, weight, bias).
        y = torch.addcmul(
            bias[tile_c].to(torch.float32), y, weight[tile_c].to(torch.float32)
        )
        out[tile_r, tile_c] = y
    return out


@helion.kernel(static_shapes=True)
def silu_pad(
    y: torch.Tensor,
    pad_left: hl.constexpr,
    pad_right: hl.constexpr,
    pad_top: hl.constexpr,
    pad_bottom: hl.constexpr,
) -> torch.Tensor:
    # y: [N, H, W, C] fp32, the storage-order view of the channels-last
    # BatchNorm output. Writes constant_pad_nd(silu(y).to(bf16),
    # [pad_left, pad_right, pad_top, pad_bottom]) in the same storage order.
    n, height, width, channels = y.shape
    out_h = height + pad_top + pad_bottom
    out_w = width + pad_left + pad_right
    out = torch.empty(
        [n, out_h, out_w, channels], dtype=torch.bfloat16, device=y.device
    )
    for tile_n, tile_h, tile_w, tile_c in hl.tile([n, out_h, out_w, channels]):
        # The image row and column an output position reads.
        row = tile_h.index - pad_top
        col = tile_w.index - pad_left
        in_image = ((row >= 0) & (row < height))[None, :, None, None] & (
            (col >= 0) & (col < width)
        )[None, None, :, None]
        v = hl.load(y, [tile_n, row, col, tile_c], extra_mask=in_image)
        silu = v / (torch.exp(-v) + 1)
        out[tile_n, tile_h, tile_w, tile_c] = torch.where(in_image, silu, 0.0).to(
            out.dtype
        )
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    mean, x, var, weight, bias = inputs[:5]
    # _shape_param_0 = [left, right, top, bottom]: the pad of W and of H.
    pad_left, pad_right, pad_top, pad_bottom = inputs[5]
    n, c, h, w = x.shape
    act = batchnorm_inference(
        x.permute(0, 2, 3, 1).view(n * h * w, c), mean, var, weight, bias
    )
    out = silu_pad(act.view(n, h, w, c), pad_left, pad_right, pad_top, pad_bottom)
    return (out.permute(0, 3, 1, 2),)
