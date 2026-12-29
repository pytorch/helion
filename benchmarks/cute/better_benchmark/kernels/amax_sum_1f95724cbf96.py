"""better-benchmark repro amax_sum_1f95724cbf96 (torchbench/infer/BERT_pytorch).

Inductor emits one looped reduction,
``triton_red_fused_convert_element_type_log_prepare_softmax_online_slice_sub_view_0``:
the log-softmax over the vocabulary of BERT's masked-LM head. The bf16 logits
``[B*S, V+3]`` are sliced to the vocabulary ``V`` (the rows keep the padded
stride) and the result is a contiguous bf16 ``[B, S, V]``. The first loop
over V blocks folds each block into a per-row (max, sum) state the way
Inductor's ``online_softmax_reduce_scalar_combine`` does: reduce the block to
its own max and its sum of ``exp(x - block_max)``, then combine with the
running state, rescaling whichever side has the smaller max by
``exp(-|max_a - max_b|)``. Inductor's state is fp32; the port's running sum
and the factor that rescales it are fp64, and the sum is rounded to fp32
after the loop (PORTING.md, "Long split sums").
The second loop reloads the input and stores ``(x - max) - log(sum)`` in
bf16. Only the output is written; the row statistics stay in registers.

The two vocabulary loops tile independently (Inductor uses one ``R0_BLOCK``
for both).
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def online_log_softmax(logits: torch.Tensor) -> torch.Tensor:
    # logits: [B*S, V], the sliced view of the padded [B*S, V+3] logits.
    rows, vocab = logits.shape
    out = torch.empty([rows, vocab], dtype=logits.dtype, device=logits.device)
    for tile_r in hl.tile(rows):
        row_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        # The running sum and the factor that rescales it are fp64
        # (PORTING.md, "Long split sums"): neither rounds in fp32, however
        # many blocks the row is folded in.
        row_sum = hl.zeros([tile_r], dtype=torch.float64)
        for tile_v in hl.tile(vocab):
            x = logits[tile_r, tile_v].to(torch.float32)
            # online_softmax_reduce: the block's max and sum of exp(x - max);
            # an all -inf block uses 0 instead of -inf - -inf = nan.
            block_max = torch.amax(x, dim=-1)
            delta = torch.where(
                block_max[:, None] == float("-inf"), 0.0, x - block_max[:, None]
            )
            block_sum = torch.sum(torch.exp(delta), dim=-1)
            # online_softmax_combine_with_sum
            new_max = torch.maximum(row_max, block_max)
            scale = torch.exp(-torch.abs(row_max.to(torch.float64) - block_max))
            row_scale = torch.where(row_max == new_max, 1.0, scale)
            block_scale = torch.where(block_max == new_max, 1.0, scale)
            new_sum = row_sum * row_scale + block_sum * block_scale
            row_sum = torch.where(new_max == float("inf"), float("nan"), new_sum)
            row_max = new_max
        row_log_sum = torch.log(row_sum.to(torch.float32))
        for tile_v in hl.tile(vocab):
            x = logits[tile_r, tile_v].to(torch.float32)
            logp = (x - row_max[:, None]) - row_log_sum[:, None]
            out[tile_r, tile_v] = logp.to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    padded_logits = inputs[0]
    view_shape = inputs[1]  # _shape_param_0 = [B, S, V]
    # slice_1: the graph's literal 0:-3 on the vocabulary dim.
    out = online_log_softmax(padded_logits[:, :-3])
    return (out.view(view_shape),)
