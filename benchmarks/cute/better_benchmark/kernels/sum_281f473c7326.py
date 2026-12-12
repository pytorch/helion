"""better-benchmark repro sum_281f473c7326 (timm dm_nfnet_f0).

The backward of an NFNet's scaled exact (erf) GELU on a channels-last bf16
activation ``[N, C, H, W]``, and the per-channel sum of the result (the bias
gradient of the convolution before it): ``grad = (grad_out *
1.7015043497085571) * (0.5 * (erf(x * 0.7071067811865476) + 1) + x * (exp(x *
x * -0.5) * 0.3989422804014327))`` (the upstream gradient times the
activation's gain, times the normal CDF plus ``x`` times the normal PDF)
stored in bf16 channels-last, plus its sums over the batch and the image in
fp32 ``[C]``. Inductor emits three kernels:

- ``triton_poi_fused_add_convert_element_type_erf_exp_mul_0``: the pointwise
  GELU backward. Inputs and output are dense in the channels-last order, so
  Inductor indexes them as one flat dimension (two loads and one store per
  element); the port tiles the same flat views. As in Inductor (no
  ``emulate_precision_casts``), the graph's bf16 rounding of the scaled
  upstream gradient stays in fp32.
- ``triton_red_fused_sum_1``: the first level of a split sum per channel. The
  ``N * H * W`` rows of the bf16 gradient (``[N * H * W, C]`` in memory) are
  cut into blocks of ``ROWS_PER_SPLIT`` (128) consecutive rows, and a looped
  reduction writes each block's per-channel sum to an fp32 ``[splits, C]``
  workspace.
- ``triton_red_fused_convert_element_type_sum_2``: a reduction of the partial
  sums per channel into the fp32 ``[C]`` output. The graph sums in bf16 and
  widens the result; as in Inductor the sums accumulate in fp32 and are never
  rounded to bf16.

The split is Inductor's at shape point 1b161b98: 144 blocks of 128 rows
(18432 rows of 768 channels). The blocks divide the rows evenly there, so the
split kernel reads a ``[splits, rows_per_split, C]`` view of the gradient and
sums a whole dim of it; ``forward()`` rejects row counts the blocks do not
divide.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split at shape point 1b161b98: blocks of 128 rows (144 of them).
ROWS_PER_SPLIT = 128


@helion.kernel(static_shapes=True)
def scaled_gelu_backward(grad_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # grad_out, x: [N * H * W * C] bf16, flat views of the dense channels-last
    # inputs.
    n = x.size(0)
    out = torch.empty([n], dtype=grad_out.dtype, device=grad_out.device)
    for tile_n in hl.tile(n):
        g = grad_out[tile_n].to(torch.float32) * 1.7015043497085571
        v = x[tile_n].to(torch.float32)
        cdf = (torch.erf(v * 0.7071067811865476) + 1) * 0.5
        pdf = torch.exp(v * v * -0.5) * 0.3989422804014327
        out[tile_n] = (g * (cdf + v * pdf)).to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def channel_partial_sums(grad_rows: torch.Tensor) -> torch.Tensor:
    # grad_rows: [splits, rows_per_split, C] bf16, a view of the
    # [N * H * W, C] gradient; returns each block's per-channel sum as fp32
    # [splits, C].
    splits, rows_per_split, channels = grad_rows.shape
    partials = torch.empty(
        [splits, channels], dtype=torch.float32, device=grad_rows.device
    )
    for tile_s, tile_c in hl.tile([splits, channels]):
        partials[tile_s, tile_c] = torch.sum(
            grad_rows[tile_s, :, tile_c].to(torch.float32), dim=1
        )
    return partials


@helion.kernel(static_shapes=True)
def sum_partials(partials: torch.Tensor) -> torch.Tensor:
    # partials: [splits, C] fp32; returns their per-channel sum as fp32 [C].
    splits, channels = partials.shape
    out = torch.empty([channels], dtype=torch.float32, device=partials.device)
    for tile_c in hl.tile(channels):
        out[tile_c] = torch.sum(partials[:, tile_c], dim=0)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    grad_out, x = inputs[:2]
    batch, channels, height, width = x.shape
    rows = batch * height * width
    if rows % ROWS_PER_SPLIT != 0:
        raise ValueError(f"{rows} rows are not whole blocks of {ROWS_PER_SPLIT}")
    # Before the first launch: the flat views in the channels-last memory
    # order; an input laid out otherwise has no such view.
    grad_out_flat = grad_out.permute(0, 2, 3, 1).view(-1)
    x_flat = x.permute(0, 2, 3, 1).view(-1)
    grad = scaled_gelu_backward(grad_out_flat, x_flat)
    partials = channel_partial_sums(
        grad.view(rows // ROWS_PER_SPLIT, ROWS_PER_SPLIT, channels)
    )
    channel_sum = sum_partials(partials)
    grad_nhwc = grad.view(batch, height, width, channels)
    return grad_nhwc.permute(0, 3, 1, 2), channel_sum
