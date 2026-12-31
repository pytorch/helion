"""better-benchmark repro sum_48d151f02740 (torchbench demucs).

The backward of a gated linear unit over the channels (``a * sigmoid(b)`` of
the two channel halves ``a`` and ``b`` of a bf16 ``[N, 2C, L]`` activation)
whose output has two consumers, and the bias gradient of the convolution
before it: with ``grad_out`` the sum of the two bf16 upstream gradients
(``[N, C, L]`` each), ``cat([sigmoid(b) * grad_out, (1 - sigmoid(b)) *
sigmoid(b) * a * grad_out], 1)`` is stored in bf16 as ``[N, 2C, L]`` and
returned with its per-channel sums over (N, L) in fp32. This is
sum_9680481803dd's graph at a deeper layer (twice the channels, a shorter
length). Inductor emits two kernels:

- ``triton_red_fused_add_cat_convert_element_type_mul_sigmoid_slice_sub_sum_0``:
  a looped reduction over the ``L`` elements of each of the ``N * 2C`` rows
  of the dense output. A row of the first ``C`` channels loads ``b`` (the
  activation ``C`` channels up) and the two upstream gradients; one of the
  other channels loads ``b`` (the activation at its own channel), ``a`` and
  the two upstream gradients (all three ``C`` channels down). The seven bf16
  loads are masked to their half, the math is fp32 and a ``where`` joins the
  halves. The kernel stores the gradient in bf16 and writes each row's sum
  of the fp32 gradients, taken before the store rounds them, to an fp32
  ``[N, 2C]`` workspace: the first level of the per-channel sum, split along
  the batch. As in Inductor (no ``emulate_precision_casts``), the graph's
  bf16 sum of the upstream gradients stays in fp32, and so does the value
  the row sum adds, where the graph sums the stored bf16 gradient.
- ``triton_per_fused_convert_element_type_sum_1``: a persistent reduction of
  the row sums over the batch per channel into the fp32 ``[2C]`` output. The
  graph's bf16 sum stays in fp32 too.

These are Inductor's kernels at PyTorch b652de4476f. An earlier Inductor
stored the gradient from a pointwise kernel and read it back in a split
reduction over ``[3, 2C]`` blocks; the port followed that form, with three
kernels, until it was ported again. The port tiles the first kernel's
``[N, 2C]`` rows where Inductor indexes them as one flat dimension.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def glu_backward_row_sums(
    grad_0: torch.Tensor, grad_1: torch.Tensor, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # grad_0, grad_1: [N, C, L] bf16, the upstream gradients; x: [N, 2C, L]
    # bf16, the gated unit's input (channels [0, C) are a, channels [C, 2C)
    # are b). Returns the gradient as bf16 [N, 2C, L] and its sums over L as
    # fp32 [N, 2C].
    batch, half, length = grad_0.shape
    channels = 2 * half
    out = torch.empty([batch, channels, length], dtype=x.dtype, device=x.device)
    row_sums = torch.empty([batch, channels], dtype=torch.float32, device=x.device)
    for tile_n, tile_c in hl.tile([batch, channels]):
        c = tile_c.index
        first = (c < half)[None, :, None]
        second = (c >= half)[None, :, None]

        # mul_3 = sigmoid(b) * (grad_0 + grad_1), the first C channels of the
        # cat.
        gate = torch.sigmoid(
            hl.load(x, [tile_n, c + half, slice(None)], extra_mask=first).to(
                torch.float32
            )
        )
        g = hl.load(grad_0, [tile_n, tile_c, slice(None)], extra_mask=first).to(
            torch.float32
        ) + hl.load(grad_1, [tile_n, tile_c, slice(None)], extra_mask=first).to(
            torch.float32
        )
        grad_a = gate * g

        # mul_2 = (1 - sigmoid(b)) * sigmoid(b) * a * (grad_0 + grad_1), the
        # others.
        gate = torch.sigmoid(
            hl.load(x, [tile_n, tile_c, slice(None)], extra_mask=second).to(
                torch.float32
            )
        )
        a = hl.load(x, [tile_n, c - half, slice(None)], extra_mask=second).to(
            torch.float32
        )
        g = hl.load(grad_0, [tile_n, c - half, slice(None)], extra_mask=second).to(
            torch.float32
        ) + hl.load(grad_1, [tile_n, c - half, slice(None)], extra_mask=second).to(
            torch.float32
        )
        grad_b = (1.0 - gate) * gate * a * g

        grad = torch.where(first, grad_a, grad_b)
        out[tile_n, tile_c, :] = grad.to(out.dtype)
        row_sums[tile_n, tile_c] = torch.sum(grad, dim=-1)
    return out, row_sums


@helion.kernel(static_shapes=True)
def sum_row_sums(row_sums: torch.Tensor) -> torch.Tensor:
    # row_sums: [N, C] fp32; returns their per-channel sum over the batch as
    # fp32 [C].
    batch, channels = row_sums.shape
    out = torch.empty([channels], dtype=torch.float32, device=row_sums.device)
    for tile_c in hl.tile(channels):
        out[tile_c] = torch.sum(row_sums[:, tile_c], dim=0)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    grad_0, grad_1, x = inputs[:3]
    grad, row_sums = glu_backward_row_sums(grad_0, grad_1, x)
    channel_sum = sum_row_sums(row_sums)
    return grad, channel_sum
