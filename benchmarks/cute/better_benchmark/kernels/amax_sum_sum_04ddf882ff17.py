"""better-benchmark repro amax_sum_sum_04ddf882ff17 (hf/train/MobileBertForMaskedLM).

MobileBERT's masked-LM head and loss in training: the bf16 logits
``[B*S, V+6]`` sliced to the vocabulary ``V`` plus the fp32 decoder bias
``[V]`` (returned in bf16 as the contiguous ``[B, S, V]`` biased logits),
their log-softmax over the vocabulary (returned in bf16, ``[B*S, V]``: the
backward pass needs it), and cross entropy with ``ignore_index=-100`` and
mean reduction, returned with the fp32 count of non-ignored labels. Inductor
emits two looped reductions:

- ``triton_red_fused_add_convert_element_type_log_prepare_softmax_online_slice_sub_view_0``:
  per row, two passes over V blocks of one size (both loops share an
  ``hl.register_block_size``, like Inductor's ``R0_BLOCK``). The first loads
  the sliced logits and the bias, adds them in fp32, stores the sum as the
  bf16 biased logits and runs an online softmax (``prepare_softmax_online``)
  over the fp32 sums (not over their bf16 rounding): it keeps running
  (max, sum of ``exp(x - max)``) pairs, which Inductor holds per lane of the
  block (``online_softmax_combine`` on every element, then
  ``online_softmax_reduce`` across the lanes after the loop) and the port per
  row (each block's max, then the sum rescaled to it: one ``exp`` per element
  either way). The port's sum is of ``exp(x - ceil(max))`` until the loop
  ends: Inductor's fp32 factor ``exp(old_max - new_max)`` rounds once per
  block that raises the maximum, the port's is 1 or the ``exp`` of an
  integer, and one division per row by ``exp(max - ceil(max))``, the
  sum's largest term, gives the sum the log reads. The second reloads the
  stored bf16 biased logits (not the two
  inputs) and stores ``(x - max) - log(sum)`` in bf16, the log-softmax
  output. So the statistics come from the fp32 sums and the log-softmax from
  their bf16 rounding, and the kernel reads the two inputs and its own first
  output and writes only the two bf16 outputs.
- ``triton_red_fused_convert_element_type_div_full_gather_ne_neg_squeeze_sum_unsqueeze_view_where_1``:
  one program reducing over all ``B*S`` rows: the row's stored bf16
  log-softmax gathered at its label (``where(label != -100, label, 0)``),
  negated in fp32, ignored rows zeroed, the losses summed in fp32 and the
  non-ignored labels counted in int64. The count converted to fp32 and
  ``loss_sum / count`` are stored as the two 0-d fp32 outputs.

The per-row pair costs two cross-lane reductions per V block that Inductor's
kernel does not do. Inductor's per-lane pair would be a loop carry with a dim
on the V loop's own block; the CuTe backend holds a loop carry as one scalar
per thread and refuses that unless each thread holds a single element of the
block (``helion/_compiler/cute/lane_merged_carries.py``), so both backends
keep the per-row pair and run one algorithm.

The gather indexes the log-softmax with two ``[1, B*S]`` index tensors (the
row and its target), which broadcast together to one element per row.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def bias_add_log_softmax(
    logits: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # logits: [B*S, V] bf16, the sliced view of the padded [B*S, V+6] logits;
    # bias: [V] fp32.
    rows, vocab = logits.shape
    biased = torch.empty([rows, vocab], dtype=logits.dtype, device=logits.device)
    log_probs = torch.empty([rows, vocab], dtype=logits.dtype, device=logits.device)
    block_v = hl.register_block_size(vocab)
    for tile_r in hl.tile(rows):
        row_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        # The running sum is fp64 and is held at the row maximum rounded up
        # to an integer (PORTING.md, "Long split sums"): the factor that
        # rescales it is exactly 1 until that integer moves and the fp32 exp
        # of an integer then, so neither rounds once per block.
        row_sum = hl.zeros([tile_r], dtype=torch.float64)
        for tile_v in hl.tile(vocab, block_size=block_v):
            x = logits[tile_r, tile_v].to(torch.float32) + bias[tile_v]
            biased[tile_r, tile_v] = x.to(biased.dtype)
            new_max = torch.maximum(row_max, torch.amax(x, dim=-1))
            # A row that is still all -inf shifts by 0 instead of -inf
            # (exp(-inf - -inf) = nan) and keeps a zero sum, where Inductor's
            # combine counts its elements; its log-softmax is NaN either
            # way, as in eager.
            shift = torch.where(new_max == float("-inf"), 0.0, torch.ceil(new_max))
            row_sum = row_sum * torch.exp(torch.ceil(row_max) - shift) + torch.sum(
                torch.exp(x - shift[:, None]), dim=-1
            )
            row_max = new_max
        # The sum of exp(x - row_max): the sum at the integer over the exp
        # that is its largest term, so the quotient is at least 1, as a sum
        # that holds exp(0) is.
        row_sum = row_sum / torch.exp(row_max - torch.ceil(row_max))
        log_sum = torch.log(row_sum.to(torch.float32))
        for tile_v in hl.tile(vocab, block_size=block_v):
            # Inductor's second loop reads the bf16 sums it stored back from
            # the output buffer.
            stored = biased[tile_r, tile_v].to(torch.float32)
            log_prob = (stored - row_max[:, None]) - log_sum[:, None]
            log_probs[tile_r, tile_v] = log_prob.to(log_probs.dtype)
    return biased, log_probs


@helion.kernel(static_shapes=True)
def masked_nll_count_mean(
    labels: torch.Tensor, log_probs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # labels: the int64 [B, S] labels viewed as [1, B*S]; log_probs: the bf16
    # [B*S, V] log-softmax.
    one = labels.size(0)
    count_out = torch.empty([one], dtype=torch.float32, device=log_probs.device)
    loss = torch.empty([one], dtype=torch.float32, device=log_probs.device)
    for tile_o in hl.tile(one):
        label = labels[tile_o, :]
        valid = label != -100
        target = torch.where(valid, label, 0)
        # Row r's log-probability at its target: the [1, B*S] row and target
        # index tensors broadcast together (a per-row gather, not a product).
        row = hl.arange(label.size(1))
        picked = log_probs[row[None, :], target].to(torch.float32)
        nll = torch.where(valid, -picked, 0.0)
        total = torch.sum(nll, dim=-1)
        count = torch.sum(valid.to(torch.int64), dim=-1).to(torch.float32)
        count_out[tile_o] = count
        loss[tile_o] = total / count
    return count_out, loss


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    padded_logits, bias, labels = inputs[:3]
    view_shape = inputs[3]  # _shape_param_0 = [B, S, V]
    matrix_shape = inputs[4]  # _shape_param_1 = [B*S, V]
    out_shape = inputs[5]  # _shape_param_2 = [B, S, V]
    logits = padded_logits[:, :-6].view(view_shape).view(matrix_shape)
    rows = logits.size(0)
    biased, log_probs = bias_add_log_softmax(logits, bias)
    count, loss = masked_nll_count_mean(labels.view(1, rows), log_probs)
    return biased.view(out_shape), log_probs, count.view(()), loss.view(())
