"""better-benchmark repro sum_be521af00034 (hf/train/DebertaV2ForMaskedLM).

Inductor emits one persistent reduction,
``triton_per_fused_convert_element_type_div_exp_fma_mul_neg_sub_sum_view_where_0``:
the attention-probability backward of a DeBERTa-v2 training step, through
dropout, the softmax and the ``masked_fill`` of the probabilities' gradient.
Per row of the last dim it loads the bf16 gradient of the dropped
probabilities (``[B*H, Q, K]``, viewed as ``[B, H, Q, K]``), the bool dropout
mask and the bf16 scores (both ``[B, H, Q, K]``) and the row's saved fp32 max
and sum (``[B, H, Q, 1]``), recomputes the probabilities
``probs = exp(scores - max) / sum``, forms
``product = grad * (keep * 1.1111111111111112) * probs`` in fp32, sums it over
the row and stores ``where(mask, fill, fma(-probs, sum, product))`` in bf16,
returned as a ``[B*H, Q, K]`` view. ``mask`` is the bool attention mask
``[B, 1, Q, K]``, shared by a batch's heads, and ``fill`` a 0-d bf16 tensor.
The row sum (``sum_1``) is not an output.

The graph computes all of this in fp32 (it casts the gradient, the dropout
mask and the scores to fp32 first) and rounds the ``fma`` to bf16 before the
``where``. As in Inductor's code, the port selects in fp32, between the fill
widened to fp32 and the unrounded ``fma``, and rounds once at the store, which
gives the same bits. Like Inductor's kernel, which indexes the inputs as
``[B*H*Q, K]``, the port runs on contiguous two-dimensional views and reads
row ``r``'s mask row with Inductor's index math,
``mask[r // (H*Q), 0, r % Q, :]``, as row ``(r // (H*Q)) * Q + r % Q`` of the
mask's ``[B*Q, K]`` view (two tile-derived index tensors would index their
Cartesian product in Helion, not the pairs).
"""

from __future__ import annotations

import torch
import torch._inductor.inductor_prims  # noqa: F401  (registers prims.fma)

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def dropout_softmax_backward_masked_fill(
    grad: torch.Tensor,
    keep: torch.Tensor,
    scores: torch.Tensor,
    row_max: torch.Tensor,
    row_sum: torch.Tensor,
    mask: torch.Tensor,
    fill: torch.Tensor,
    heads: hl.constexpr,
    q_len: hl.constexpr,
) -> torch.Tensor:
    # grad, scores: [rows, K] bf16 and keep: [rows, K] bool (contiguous views
    # of the [B*H, Q, K] and [B, H, Q, K] inputs, rows = B*H*Q); row_max,
    # row_sum: [rows] fp32, views of [B, H, Q, 1]; mask: [B*Q, K] bool, a view
    # of [B, 1, Q, K]; fill: 0-d bf16.
    rows, k_len = scores.shape
    out = torch.empty([rows, k_len], dtype=scores.dtype, device=scores.device)
    for tile_r in hl.tile(rows):
        row = tile_r.index
        scaled_grad = grad[tile_r, :].to(torch.float32) * (
            keep[tile_r, :].to(torch.float32) * 1.1111111111111112
        )
        probs = (
            torch.exp(scores[tile_r, :].to(torch.float32) - row_max[tile_r][:, None])
            / row_sum[tile_r][:, None]
        )
        product = scaled_grad * probs
        total = torch.sum(product, dim=-1, keepdim=True)
        grad_scores = torch.ops.prims.fma(-probs, total, product)
        # mask[b, 0, q, :] at row = (b * heads + h) * q_len + q.
        masked = mask[row // (heads * q_len) * q_len + row % q_len, :]
        out[tile_r, :] = torch.where(
            masked, fill[()].to(torch.float32), grad_scores
        ).to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    grad, keep, scores, row_max, row_sum, mask, fill = inputs[:7]
    out_shape = inputs[8]  # _shape_param_1 = [B*H, Q, K]
    batch, heads, q_len, k_len = scores.shape
    rows = batch * heads * q_len
    out = dropout_softmax_backward_masked_fill(
        grad.view(rows, k_len),
        keep.view(rows, k_len),
        scores.view(rows, k_len),
        row_max.view(rows),
        row_sum.view(rows),
        mask.view(batch * q_len, k_len),
        fill,
        heads,
        q_len,
    )
    return (out.view(out_shape),)
