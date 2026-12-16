"""better-benchmark repro sum_983bc7365627 (hf/train LayoutLMForMaskedLM).

Inductor emits one persistent reduction,
``triton_per_fused_convert_element_type_div_exp_fma_mul_neg_sub_sum_view_where_0``:
the attention-probability backward of a LayoutLM training step, through
dropout and the scaled softmax of amax_amax_any_80cdfb3610b6, whose saved row
results it reads. Per row of the last dim it loads the bf16 scores
(``[B*H, S, S]``, viewed as ``[B, H, S, S]``) and the row's fp32 ``amax``,
scaled ``amax_1``, bool ``all_finite`` and fp32 ``sum_1`` (``[B, H, S, 1]``)
and recomputes the probabilities
``probs = exp(where(all_finite, (x - amax) * 0.125, x * 0.125 - amax_1)) /
sum_1``. With the bf16 gradient of the dropped probabilities (``[B*H, S, S]``)
and the bool dropout mask (``[B, H, S, S]``) it forms
``product = grad * (keep * 1.1111111111111112) * probs`` in fp32, sums it over
the row and stores ``fma(-probs, sum, product) * 0.125`` in bf16, returned as
a ``[B*H, S, S]`` view. The probabilities and the row sum are not outputs.

As in Inductor's code (no ``emulate_precision_casts``), the graph's bf16
values stay in fp32 (the scaled scores ``mul_2``, the dropout scaling ``mul``
and ``mul_1``, the ``fma`` before its last ``* 0.125``); only the output is
rounded. Inductor drops the graph's ``* 1`` of the scores, an exact identity,
and so does the port. Like Inductor's kernel, which indexes the three
``[B, H, S, S]`` inputs as ``[B*H*S, S]`` and the four row inputs as
``[B*H*S]``, the port runs on contiguous two- and one-dimensional views.
"""

from __future__ import annotations

import torch
import torch._inductor.inductor_prims  # noqa: F401  (registers prims.fma)

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def scaled_softmax_dropout_backward(
    grad: torch.Tensor,
    keep: torch.Tensor,
    scores: torch.Tensor,
    amax: torch.Tensor,
    scaled_amax: torch.Tensor,
    all_finite: torch.Tensor,
    denom: torch.Tensor,
) -> torch.Tensor:
    # grad, scores: [rows, n] bf16; keep: [rows, n] bool (contiguous views of
    # the [B*H, S, S] and [B, H, S, S] inputs); amax, scaled_amax, denom:
    # [rows] fp32; all_finite: [rows] bool (views of the [B, H, S, 1] inputs).
    rows, n = scores.shape
    out = torch.empty([rows, n], dtype=grad.dtype, device=grad.device)
    for tile_r in hl.tile(rows):
        x = scores[tile_r, :].to(torch.float32)
        shifted = torch.where(
            all_finite[tile_r][:, None],
            (x - amax[tile_r][:, None]) * 0.125,
            x * 0.125 - scaled_amax[tile_r][:, None],
        )
        probs = torch.exp(shifted) / denom[tile_r][:, None]
        scaled_grad = grad[tile_r, :].to(torch.float32) * (
            keep[tile_r, :].to(torch.float32) * 1.1111111111111112
        )
        product = scaled_grad * probs
        total = torch.sum(product, dim=-1, keepdim=True)
        result = torch.ops.prims.fma(-probs, total, product) * 0.125
        out[tile_r, :] = result.to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    grad, keep, scores, amax, scaled_amax, all_finite, denom = inputs[:7]
    out_shape = inputs[9]  # _shape_param_2 = [B*H, S, S]
    n = keep.size(-1)
    out = scaled_softmax_dropout_backward(
        grad.view(-1, n),
        keep.view(-1, n),
        scores.view(-1, n),
        amax.view(-1),
        scaled_amax.view(-1),
        all_finite.view(-1),
        denom.view(-1),
    )
    return (out.view(out_shape),)
