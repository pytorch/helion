"""better-benchmark repro sum_94c812035160 (torchbench demucs).

The backward of a gated linear unit over the channels (``a * sigmoid(b)`` of
the two channel halves ``a`` and ``b`` of a bf16 ``[N, 2C, L]`` activation)
and the bias gradient of the convolution before it: with the bf16 upstream
gradient ``grad_out`` (``[N, C, L]``), ``cat([sigmoid(b) * grad_out, (1 -
sigmoid(b)) * sigmoid(b) * a * grad_out], 1)`` is stored in bf16 as
``[N, 2C, L]`` and returned with its per-channel sums over (N, L) in fp32.
Inductor emits three kernels:

- ``triton_poi_fused_cat_convert_element_type_mul_sigmoid_slice_sub_0``: the
  pointwise gradient over the dense output, indexed as one flat dimension
  with the channel taken from the index. An element of the first ``C``
  channels loads ``b`` (the activation ``C`` channels up) and ``grad_out``;
  one of the other channels loads ``b`` (the activation at its own channel),
  ``a`` and ``grad_out`` (both ``C`` channels down). The five bf16 loads are
  masked to their half, the math is fp32 and a ``where`` joins the halves.
- ``triton_red_fused_sum_1``: the first level of a split per-channel sum.
  Each channel's ``N * L`` elements, flattened in (n, l) order, are cut into
  ``SPLITS`` (5) blocks of ``ceil(N * L / SPLITS)`` consecutive elements, the
  last one partial, and a looped reduction writes each block's sum to an fp32
  ``[2C, splits]`` workspace. A block runs across the ends of the batch
  entries, so its elements are loaded at ``[r // L, c, r % L]``.
- ``triton_per_fused_convert_element_type_sum_2``: a persistent reduction of
  the partial sums per channel into the fp32 ``[2C]`` output. As in Inductor
  (no ``emulate_precision_casts``), the graph's bf16 sum stays in fp32.

The split is Inductor's at shape point be14a97f: 5 blocks of 74274 elements
(371368 elements per channel). Elsewhere the port keeps 5 blocks. The port
tiles the gradient kernel's own dims where Inductor flattens them.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split at shape point be14a97f: 5 blocks per channel.
SPLITS = 5


@helion.kernel(static_shapes=True)
def glu_backward(grad_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # grad_out: [N, C, L] bf16; x: [N, 2C, L] bf16, the gated unit's input
    # (channels [0, C) are a, channels [C, 2C) are b).
    batch, half, length = grad_out.shape
    out = torch.empty([batch, 2 * half, length], dtype=x.dtype, device=x.device)
    for tile_n, tile_c, tile_l in hl.tile([batch, 2 * half, length]):
        c = tile_c.index
        first = (c < half)[None, :, None]
        second = (c >= half)[None, :, None]

        # mul_3 = sigmoid(b) * grad_out, the first C channels of the cat.
        gate = torch.sigmoid(
            hl.load(x, [tile_n, c + half, tile_l], extra_mask=first).to(torch.float32)
        )
        g = hl.load(grad_out, [tile_n, tile_c, tile_l], extra_mask=first).to(
            torch.float32
        )
        grad_a = gate * g

        # mul_2 = (1 - sigmoid(b)) * sigmoid(b) * a * grad_out, the others.
        gate = torch.sigmoid(
            hl.load(x, [tile_n, tile_c, tile_l], extra_mask=second).to(torch.float32)
        )
        a = hl.load(x, [tile_n, c - half, tile_l], extra_mask=second).to(torch.float32)
        g = hl.load(grad_out, [tile_n, c - half, tile_l], extra_mask=second).to(
            torch.float32
        )
        grad_b = (1.0 - gate) * gate * a * g

        out[tile_n, tile_c, tile_l] = torch.where(first, grad_a, grad_b).to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def channel_partial_sums(grad: torch.Tensor, splits: hl.constexpr) -> torch.Tensor:
    # grad: [N, C, L] bf16; returns the sums of each channel's blocks of
    # rows_per_split consecutive (n, l) elements as fp32 [C, splits].
    batch, channels, length = grad.shape
    total = batch * length
    rows_per_split = (total + splits - 1) // splits
    partials = torch.empty([channels, splits], dtype=torch.float32, device=grad.device)
    for tile_c, tile_s in hl.tile([channels, splits]):
        acc = hl.zeros([tile_c, tile_s], dtype=torch.float32)
        for tile_r in hl.tile(rows_per_split):
            # r: indices into the channel's flattened (n, l) elements.
            r = tile_s.index[:, None] * rows_per_split + tile_r.index[None, :]
            valid = (r < total) & (tile_r.index[None, :] < rows_per_split)
            mask = valid[None, :, :]
            values = hl.load(
                grad,
                [
                    (r // length)[None, :, :],
                    tile_c.index[:, None, None],
                    (r % length)[None, :, :],
                ],
                extra_mask=mask,
            ).to(torch.float32)
            values = torch.where(mask, values, 0.0)
            acc = acc + torch.sum(values, dim=2)
        partials[tile_c, tile_s] = acc
    return partials


@helion.kernel(static_shapes=True)
def sum_partials(partials: torch.Tensor) -> torch.Tensor:
    # partials: [C, splits] fp32; returns their per-channel sum as fp32 [C].
    channels, splits = partials.shape
    out = torch.empty([channels], dtype=torch.float32, device=partials.device)
    for tile_c in hl.tile(channels):
        out[tile_c] = torch.sum(partials[tile_c, :], dim=1)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    grad_out, x = inputs[:2]
    grad = glu_backward(grad_out, x)
    partials = channel_partial_sums(grad, SPLITS)
    channel_sum = sum_partials(partials)
    return grad, channel_sum
