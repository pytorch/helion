"""better-benchmark repro sum_7cfdb80c54c5 (torchbench/train/vgg16 and others).

The ReLU (threshold) backward of a convolution's channels-last bf16 activation
and the bias gradient of that convolution: ``where(x <= 0, fill, grad)``
(``fill`` a 0-d bf16 tensor) is stored in bf16 channels-last, and its
per-channel sum over (N, H, W) is returned in fp32. Inductor emits three
kernels:

- ``triton_poi_fused_le_where_0``: the pointwise ``where``. Inputs and output
  are dense in the same channels-last layout, so Inductor indexes them as one
  flat dimension in storage order (two bf16 loads, the fill and one bf16 store
  per element); the port tiles the same flat views.
- ``triton_red_fused_sum_1``: the first level of the split per-channel sum
  over the ``[N*H*W, C]`` view of that output: blocks of ``ROWS_PER_SPLIT``
  (2048) consecutive rows write their per-channel partial to an fp32
  ``[splits, C]`` workspace.
- ``triton_red_fused_convert_element_type_sum_2``: sums the partials per
  channel into the fp32 ``[C]`` output. As in Inductor (no
  ``emulate_precision_casts``), the graph's bf16 round trip of that sum stays
  in fp32.

The split is Inductor's at shape point 2d5b3c9a: 1568 blocks of 2048 rows
(3211264 rows). The blocks divide the rows evenly there, so the split kernel
sums a whole dim of a ``[splits, 2048, C]`` view; ``forward()`` rejects shape
points whose rows are not a multiple of 2048, and inputs that are not dense
channels-last, before its first launch.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split at shape point 2d5b3c9a: blocks of 2048 rows (1568 of them).
ROWS_PER_SPLIT = 2048


@helion.kernel(static_shapes=True)
def relu_backward(
    x: torch.Tensor, fill: torch.Tensor, grad: torch.Tensor
) -> torch.Tensor:
    # x, grad: [N*H*W*C] bf16, flat views of the dense channels-last inputs in
    # storage order; fill: 0-d bf16.
    n = x.size(0)
    out = torch.empty([n], dtype=grad.dtype, device=grad.device)
    for tile_n in hl.tile(n):
        v = x[tile_n].to(torch.float32)
        g = grad[tile_n].to(torch.float32)
        out[tile_n] = torch.where(v <= 0, fill[()].to(torch.float32), g).to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def channel_partial_sums(x_blocks: torch.Tensor) -> torch.Tensor:
    # x_blocks: [splits, rows_per_split, C] bf16, a view of the channels-last
    # where output; returns each block's per-channel sum as fp32 [splits, C].
    splits, rows_per_split, channels = x_blocks.shape
    partials = torch.empty(
        [splits, channels], dtype=torch.float32, device=x_blocks.device
    )
    for tile_s, tile_c in hl.tile([splits, channels]):
        partials[tile_s, tile_c] = torch.sum(
            x_blocks[tile_s, :, tile_c].to(torch.float32), dim=1
        )
    return partials


@helion.kernel(static_shapes=True)
def sum_partials(partials: torch.Tensor) -> torch.Tensor:
    # The graph rounds this sum to bf16 and back; Inductor keeps it in fp32.
    splits, channels = partials.shape
    out = torch.empty([channels], dtype=torch.float32, device=partials.device)
    for tile_c in hl.tile(channels):
        out[tile_c] = torch.sum(partials[:, tile_c], dim=0)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    x, fill, grad = inputs[:3]
    n, c, h, w = grad.shape
    rows = n * h * w
    if rows % ROWS_PER_SPLIT != 0:
        raise ValueError(
            f"this port splits the channel sum into {ROWS_PER_SPLIT}-row blocks; "
            f"{rows} rows are not a multiple"
        )
    # Before the first launch: the inputs' [N, H, W, C] memory order, flat. An
    # input laid out otherwise has no such view.
    x_flat = x.permute(0, 2, 3, 1).view(-1)
    grad_flat = grad.permute(0, 2, 3, 1).view(-1)
    where = relu_backward(x_flat, fill, grad_flat)
    partials = channel_partial_sums(
        where.view(rows // ROWS_PER_SPLIT, ROWS_PER_SPLIT, c)
    )
    channel_sum = sum_partials(partials)
    return where.view(n, h, w, c).permute(0, 3, 1, 2), channel_sum
