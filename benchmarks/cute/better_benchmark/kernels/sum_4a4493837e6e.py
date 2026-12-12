"""better-benchmark repro sum_4a4493837e6e (timm nfnet_l0 / tf_efficientnet_b0; training).

The SiLU backward of a channels-last bf16 activation and the bias gradient of
the convolution before it: ``grad = (grad_out * sigmoid(x)) * (x * (1 -
sigmoid(x)) + 1)`` from the upstream gradient and the SiLU input, stored in
bf16 channels-last ``[N, C, H, W]``, plus its per-channel sum over (N, H, W)
in fp32. Inductor emits three kernels:

- ``triton_poi_fused_add_convert_element_type_mul_sigmoid_sub_0``: the
  pointwise SiLU backward. Inputs and output are dense, so Inductor indexes
  them as one flat dimension (two loads and one store per element); the port
  tiles the same flat views.
- ``triton_red_fused_sum_1``: the first level of the split per-channel sum
  over the ``[N*H*W, C]`` view of the bf16 gradient: blocks of
  ``ROWS_PER_SPLIT`` (128) consecutive rows write their per-channel partial
  to an fp32 ``[splits, C]`` workspace (a looped reduction over a block's
  rows).
- ``triton_red_fused_convert_element_type_sum_2``: sums the partials per
  channel into the fp32 ``[C]`` output. As in Inductor (no
  ``emulate_precision_casts``), the graph's bf16 round trip of that sum stays
  in fp32.

The split is Inductor's at shape point 7c24d0c8: 196 blocks of 128 rows
(25088 rows). The blocks divide the rows evenly there, so the split kernel
sums a whole dim of a ``[splits, 128, C]`` view; ``forward()`` rejects shape
points whose rows are not a multiple of 128 before its first launch. The
kernels read views of channels-last activations, which every shape point has
(the ``[N, C, 1, 1]`` points are dense in either order); for another layout
the view fails before the first launch.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split at shape point 7c24d0c8: blocks of 128 rows (196 of them).
ROWS_PER_SPLIT = 128


@helion.kernel(static_shapes=True)
def silu_backward(grad_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # grad_out, x: [N*H*W*C] bf16, flat views of the dense channels-last inputs.
    n = x.size(0)
    out = torch.empty([n], dtype=grad_out.dtype, device=grad_out.device)
    for tile_n in hl.tile(n):
        g = grad_out[tile_n].to(torch.float32)
        v = x[tile_n].to(torch.float32)
        sig = torch.sigmoid(v)
        out[tile_n] = ((g * sig) * (v * (1 - sig) + 1)).to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def channel_partial_sums(grad_blocks: torch.Tensor) -> torch.Tensor:
    # grad_blocks: [splits, rows_per_split, C] bf16, a view of the
    # channels-last gradient; returns each block's per-channel sum as fp32
    # [splits, C].
    splits, rows_per_split, channels = grad_blocks.shape
    partials = torch.empty(
        [splits, channels], dtype=torch.float32, device=grad_blocks.device
    )
    for tile_s, tile_c in hl.tile([splits, channels]):
        partials[tile_s, tile_c] = torch.sum(
            grad_blocks[tile_s, :, tile_c].to(torch.float32), dim=1
        )
    return partials


@helion.kernel(static_shapes=True)
def sum_partials(partials: torch.Tensor) -> torch.Tensor:
    # partials: [splits, C] fp32; returns their per-channel sum as fp32 [C].
    # The graph rounds this sum to bf16 and back; Inductor keeps it in fp32.
    splits, channels = partials.shape
    out = torch.empty([channels], dtype=torch.float32, device=partials.device)
    for tile_c in hl.tile(channels):
        out[tile_c] = torch.sum(partials[:, tile_c], dim=0)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    grad_out, x = inputs[:2]
    n, c, h, w = x.shape
    rows = n * h * w
    if rows % ROWS_PER_SPLIT != 0:
        raise ValueError(
            f"this port splits the channel sum into {ROWS_PER_SPLIT}-row blocks; "
            f"{rows} rows are not a multiple"
        )
    grad = silu_backward(
        grad_out.permute(0, 2, 3, 1).view(-1), x.permute(0, 2, 3, 1).view(-1)
    )
    partials = channel_partial_sums(
        grad.view(rows // ROWS_PER_SPLIT, ROWS_PER_SPLIT, c)
    )
    channel_sum = sum_partials(partials)
    return grad.view(n, h, w, c).permute(0, 3, 1, 2), channel_sum
