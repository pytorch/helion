"""better-benchmark repro pointwise_fbfd10a2d290 (torchbench alexnet and vgg16, training).

A ReLU feeding a max pooling whose offsets are live (no padding, dilation 1,
floor mode; a 3x3 window with stride 2 at this shape point), plus the mask
``relu(x) <= 0`` that the ReLU's backward reads. The ReLU is fused into both
users, so the bf16 activation is never stored, and Inductor emits two
pointwise kernels:

- ``triton_poi_fused__low_memory_max_pool_with_offsets_relu_0``: each output
  element loads its ``kernel_h * kernel_w`` window of the contiguous bf16
  ``[N, C, H, W]`` input (nine loads here), applies the NaN-propagating ReLU
  to each element in fp32 and folds the window twice in row-major order: with
  a NaN-propagating maximum for the pooled value (stored in bf16), and with
  Inductor's argmax combine for the offset of the maximum inside the window
  (stored in int8). The combine keeps the earlier element when it is greater
  or equal, a NaN counting as the greatest value, so the offset is that of the
  first maximum (the first NaN of a window that holds one, where eager returns
  another NaN's offset; the port follows Inductor's kernel there, element for
  element). Inductor indexes the contiguous outputs as one flat dimension
  and recovers ``(n * C + c, oh, ow)`` from it with div/mod; the port tiles
  those three dimensions of the same storage (``[N*C, H, W]`` and
  ``[N*C, OH, OW]`` views) and gathers the window with the same affine index
  math, ``(oh * stride_h + i, ow * stride_w + j)``.
- ``triton_poi_fused_le_relu_1``: ``relu(x) <= 0`` in fp32 over the input as
  one flat dimension, stored as bool (false for a NaN).
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def relu_max_pool_with_offsets(
    x: torch.Tensor,
    kernel_h: hl.constexpr,
    kernel_w: hl.constexpr,
    stride_h: hl.constexpr,
    stride_w: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    # x: [N*C, H, W], a view of the contiguous activation.
    planes, height, width = x.shape
    out_h = (height - kernel_h) // stride_h + 1
    out_w = (width - kernel_w) // stride_w + 1
    out = torch.empty([planes, out_h, out_w], dtype=x.dtype, device=x.device)
    offsets = torch.empty([planes, out_h, out_w], dtype=torch.int8, device=x.device)
    for tile_p, tile_h, tile_w in hl.tile([planes, out_h, out_w]):
        row = (tile_h.index * stride_h)[:, None]
        col = (tile_w.index * stride_w)[None, :]
        first = torch.relu(x[tile_p, row, col].to(torch.float32))
        # The max reduction of the window.
        best = first
        # The argmax reduction of the window: its leading value and offset.
        lead = first
        lead_offset = hl.zeros([tile_p, tile_h, tile_w], dtype=torch.int64)
        for offset in hl.static_range(1, kernel_h * kernel_w):
            i = offset // kernel_w
            j = offset % kernel_w
            value = torch.relu(x[tile_p, row + i, col + j].to(torch.float32))
            best = torch.maximum(best, value)
            # Inductor's argmax combine without its test of the offsets (the
            # leader's is always the lower one): the leader stays when it is
            # greater, when it alone is a NaN, or when the two are equal or
            # both NaNs.
            lead_nan = torch.isnan(lead)
            value_nan = torch.isnan(value)
            keep = (
                (lead > value)
                | (lead_nan & ~value_nan)
                | (lead == value)
                | (lead_nan & value_nan)
            )
            lead = torch.where(keep, lead, value)
            lead_offset = torch.where(keep, lead_offset, offset)
        out[tile_p, tile_h, tile_w] = best.to(out.dtype)
        offsets[tile_p, tile_h, tile_w] = lead_offset.to(offsets.dtype)
    return out, offsets


@helion.kernel(static_shapes=True)
def relu_le_zero(x: torch.Tensor) -> torch.Tensor:
    flat = x.view(-1)
    n = flat.size(0)
    out = torch.empty([n], dtype=torch.bool, device=x.device)
    for tile_n in hl.tile(n):
        out[tile_n] = torch.relu(flat[tile_n].to(torch.float32)) <= 0.0
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    arg0_1 = inputs[0]
    kernel_h, kernel_w = inputs[1]  # _shape_param_0 = kernel_size
    stride_h, stride_w = inputs[2]  # _shape_param_1 = stride
    n, c, h, w = arg0_1.shape
    # The graph's padding is the literal [0, 0] (dilation [1, 1], floor mode).
    pooled, offsets = relu_max_pool_with_offsets(
        arg0_1.view(n * c, h, w), kernel_h, kernel_w, stride_h, stride_w
    )
    mask = relu_le_zero(arg0_1)
    out_h, out_w = pooled.size(1), pooled.size(2)
    return (
        pooled.view(n, c, out_h, out_w),
        offsets.view(n, c, out_h, out_w),
        mask.view(n, c, h, w),
    )
