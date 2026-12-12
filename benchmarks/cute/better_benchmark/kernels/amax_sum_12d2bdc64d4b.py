"""better-benchmark repro amax_sum_12d2bdc64d4b (hf/train GPT-Neo).

Inductor emits one persistent reduction,
``triton_per_fused_add_convert_element_type_div_exp_prepare_softmax_online_slice_sub_view_where_0``:
the attention softmax of GPTNeoForCausalLM and
GPTNeoForSequenceClassification in training, with its causal mask and
additive attention mask. Per row of the bf16 scores ``[B*H, Q, K]`` (viewed as
``[B, H, Q, K]``) it selects ``where(causal, x, fill)`` in fp32 with the bool
causal mask (the ``[1, 1, 2048, 2048]`` buffer sliced to ``[1, 1, Q, K]``, so
rows 2048 apart in memory) and the 0-d bf16 ``fill`` input (one more load),
adds the fp32 attention mask ``[B, 1, Q, K]``, takes the row max and the sum
of ``exp(x - max)``, and stores ``exp(x - max) / sum`` twice: in fp32 (the
returned ``div`` ``[B, H, Q, K]``, which the backward pass reads) and in bf16.
Both masks broadcast over the heads (and the causal mask over the batch):
Inductor's flat row index ``x`` reads the causal mask at ``x % Q`` and the
attention mask at ``(x // (H*Q), x % Q)``; the port tiles ``[B, H, Q]`` and
broadcasts the two loads instead. The bf16 output ``[B, H, Q, K]`` is
returned as the contiguous view ``[B*H, Q, K]`` (the graph's ``expand`` is a
no-op) and as that view with its last two dims permuted.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def causal_masked_softmax(
    scores: torch.Tensor,
    causal: torch.Tensor,
    fill: torch.Tensor,
    attn_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # scores: [B, H, Q, K] bf16, a view of the [B*H, Q, K] input; causal:
    # [Q, K] bool, the strided slice of the causal buffer; fill: 0-d bf16;
    # attn_mask: [B, Q, K] fp32, a view of the [B, 1, Q, K] input.
    batch, heads, q_len, k_len = scores.shape
    probs_out = torch.empty(
        [batch, heads, q_len, k_len], dtype=torch.float32, device=scores.device
    )
    out = torch.empty(
        [batch, heads, q_len, k_len], dtype=scores.dtype, device=scores.device
    )
    for tile_b, tile_h, tile_q in hl.tile([batch, heads, q_len]):
        keep = causal[tile_q, :][None, None, :, :]
        # where(slice_2, view, arg2_1), both sides widened to fp32.
        x = torch.where(
            keep,
            scores[tile_b, tile_h, tile_q, :].to(torch.float32),
            fill[()].to(torch.float32),
        )
        x = x + attn_mask[tile_b, tile_q, :][:, None, :, :]
        row_max = torch.amax(x, dim=-1, keepdim=True)
        unnormalized = torch.exp(x - row_max)
        row_sum = torch.sum(unnormalized, dim=-1, keepdim=True)
        probs = unnormalized / row_sum
        probs_out[tile_b, tile_h, tile_q, :] = probs
        out[tile_b, tile_h, tile_q, :] = probs.to(out.dtype)
    return probs_out, out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    scores, causal, fill, attn_mask = inputs[:4]
    view_shape = inputs[4]  # _shape_param_0 = [B, H, Q, K]
    out_shape = inputs[6]  # _shape_param_2 = [B*H, Q, K]
    batch, _, q_len, k_len = view_shape
    # slice_1, slice_2: the first Q rows and K columns of the causal buffer,
    # whose two leading dims (like the attention mask's head dim) have size 1.
    causal = causal.view(causal.shape[-2:])[:q_len, :k_len]
    probs, probs_bf16 = causal_masked_softmax(
        scores.view(view_shape), causal, fill, attn_mask.view(batch, q_len, k_len)
    )
    view_1 = probs_bf16.view(out_shape)
    return probs, view_1, view_1.permute(0, 2, 1)
