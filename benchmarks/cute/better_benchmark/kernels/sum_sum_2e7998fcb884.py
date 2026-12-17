"""better-benchmark repro sum_sum_2e7998fcb884 (hf/train/AlbertForMaskedLM).

ALBERT training backward: the upstream gradient of a LayerNorm output is the
sum of four contributions (one per use of that output), one fp32
``[batch, seq, hidden]`` and three bf16 ``[rows, hidden]``
(``rows = batch * seq``), ``g = ((g0 + g1) + g2) + g3`` in fp32, followed by
the LayerNorm backward. With the fp32 LayerNorm weight ``w`` ``[hidden]``, the
fp32 normalized activations ``x_hat`` ``[batch, seq, hidden]`` and the fp32
per-row ``scale`` ``[batch, seq, 1]``, the outputs are

- ``g`` in fp32,
- the LayerNorm input gradient ``scale * ((g * w * 4096 - sum(g * w, -1)) -
  x_hat * sum(g * w * x_hat, -1))`` in fp32 (``4096`` is the graph literal, the
  hidden size of the captured ALBERT),
- that gradient in bf16 as ``[rows, hidden]``, and its transposed view.

Inductor emits one looped reduction over ``hidden`` per row,
``triton_red_fused_add_convert_element_type_mul_sub_sum_view_0``, with two
passes over each row: the first loads the four contributions, the weight and
``x_hat``, stores ``g`` in fp32 and accumulates the two row sums; the second
reloads the stored ``g`` (not the four contributions) with the weight and
``x_hat`` and stores the input gradient in fp32 and in bf16. ``scale`` is
loaded once per row, between the passes. The port keeps that: the row sums
come from the computed ``g``, the input gradient from ``g`` read back from the
output buffer.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def grad_sum_layernorm_bwd(
    grad_res: torch.Tensor,
    grad_a: torch.Tensor,
    grad_b: torch.Tensor,
    grad_c: torch.Tensor,
    weight: torch.Tensor,
    x_hat: torch.Tensor,
    scale: torch.Tensor,
    norm_size: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # grad_res, x_hat (fp32) and grad_a, grad_b, grad_c (bf16): [rows, hidden],
    # views of the [batch, seq, hidden] / [rows, hidden] inputs; weight:
    # [hidden]; scale: [rows], a view of [batch, seq, 1].
    rows, hidden = grad_res.shape
    grad_sum = torch.empty([rows, hidden], dtype=torch.float32, device=grad_res.device)
    grad_input = torch.empty(
        [rows, hidden], dtype=torch.float32, device=grad_res.device
    )
    grad_input_lowp = torch.empty(
        [rows, hidden], dtype=grad_a.dtype, device=grad_res.device
    )
    for tile_r in hl.tile(rows):
        g = (
            (grad_res[tile_r, :] + grad_a[tile_r, :].to(torch.float32))
            + grad_b[tile_r, :].to(torch.float32)
        ) + grad_c[tile_r, :].to(torch.float32)
        grad_sum[tile_r, :] = g
        w = weight[None, :]
        xh = x_hat[tile_r, :]
        gw = g * w
        row_sum = torch.sum(gw, dim=-1, keepdim=True)
        row_dot = torch.sum(gw * xh, dim=-1, keepdim=True)
        # Like Inductor's second loop: the gradient sum comes back from the
        # fp32 output it was stored to, not from the four contributions.
        gw = grad_sum[tile_r, :] * w
        y = scale[tile_r][:, None] * ((gw * norm_size - row_sum) - xh * row_dot)
        grad_input[tile_r, :] = y
        grad_input_lowp[tile_r, :] = y.to(grad_input_lowp.dtype)
    return grad_sum, grad_input, grad_input_lowp


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    grad_a, grad_res, grad_b, grad_c, weight, x_hat, scale = inputs[:7]
    batch, seq, hidden = inputs[7]  # _shape_param_0 = [batch, seq, hidden]
    rows, _ = inputs[10]  # _shape_param_3 = [batch * seq, hidden]
    grad_sum, grad_input, grad_input_lowp = grad_sum_layernorm_bwd(
        grad_res.view(rows, hidden),
        grad_a,
        grad_b,
        grad_c,
        weight,
        x_hat.view(rows, hidden),
        scale.view(rows),
        4096,
    )
    return (
        grad_sum.view(batch, seq, hidden),
        grad_input.view(batch, seq, hidden),
        grad_input_lowp,
        grad_input_lowp.permute(1, 0),
    )
