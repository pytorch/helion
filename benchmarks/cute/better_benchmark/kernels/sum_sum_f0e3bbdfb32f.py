"""better-benchmark repro sum_sum_f0e3bbdfb32f (hf/train/DebertaV2ForMaskedLM).

The masked-LM head's cross-entropy (``log_softmax`` + ``nll_loss``) backward
of DeBERTa-v2 training, accumulated into an existing bf16 logits gradient
``[B, S, V]`` (``V = 128100``). The summed gradient ``[B*S, V]`` is returned
zero-padded along the vocabulary (``V`` to ``V + 4``, a multiple of 8) for
the LM-head matmuls, as ``[B*S, V + 4]`` and transposed as ``[V + 4, B*S]``,
together with its fp32 column sums over the rows (the decoder bias
gradient). Inductor emits three kernels:

- ``triton_red_fused_add_convert_element_type_div_eq_exp_expand_full_iota_mul_ne_scalar_tensor_sub_sum_unsqueeze_view_where_0``:
  sum_sum_85ee747617a6's looped reduction over the vocabulary per token. The
  NLL backward builds
  ``grad_nll = where(target == iota, -1.0, 0.0) * where(valid, num / den, 0.0)``
  (``valid = label != -100``, ``target = where(valid, label, 0)``) and the
  first loop sums it per row without loading anything; the second loop
  recomputes ``grad_nll``, forms the log-softmax backward
  ``grad_nll - exp(logits - amax - logsumexp) * sum`` (the bf16 logits rows
  are padded to a stride of ``V + 4``), adds the incoming bf16 gradient and
  stores the bf16 logits gradient ``[B*S, V]`` to a temporary.
- ``triton_red_fused_convert_element_type_sum_view_1``: a looped reduction
  over the rows per vocabulary column, the fp32 column sums of the temporary.
- ``triton_poi_fused_constant_pad_nd_permute_view_2``: both
  ``constant_pad_nd`` results at once. Each element of the padded
  ``[B*S, V + 4]`` grid loads the temporary once (masked to the first ``V``
  columns, the masked lanes reading as the padding's zero) and stores it
  twice, to the padded output and transposed to the transposed padded
  output.

Like Inductor, the math stays in fp32 between loads and stores: the graph's
intermediate bf16 round trips (``convert_element_type`` to bf16 and back) are
not materialized, including the one on the fp32 bias gradient. The temporary
is dense, as Inductor allocates it here (it does not pad this one's row
stride).

The class iota is sized from the logits row (``hl.arange(x.size(1))``) so it
shares the row's reduction dim and takes each chunk's positions when the
reduction is looped.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def cross_entropy_backward_add(
    labels: torch.Tensor,
    numerator: torch.Tensor,
    denominator: torch.Tensor,
    grad_in: torch.Tensor,
    logits: torch.Tensor,
    amax: torch.Tensor,
    logsumexp: torch.Tensor,
) -> torch.Tensor:
    # labels: [rows] int64; amax, logsumexp: [rows] fp32; numerator,
    # denominator: 0-d fp32; grad_in, logits: [rows, vocab] bf16 (logits rows
    # strided by the padded width).
    rows, vocab = logits.shape
    out = torch.empty([rows, vocab], dtype=grad_in.dtype, device=grad_in.device)
    for tile_r in hl.tile(rows):
        label = labels[tile_r]
        valid = label != -100
        target = torch.where(valid, label, 0)
        scale = torch.where(valid, numerator[()] / denominator[()], 0.0)
        x = logits[tile_r, :].to(torch.float32)
        # Sized from the row, so a looped reduction gives the iota each
        # chunk's positions.
        classes = hl.arange(x.size(1), dtype=torch.int64)
        grad_nll = (
            torch.where(target[:, None] == classes[None, :], -1.0, 0.0) * scale[:, None]
        )
        grad_sum = torch.sum(grad_nll, dim=-1, keepdim=True)
        log_probs = x - amax[tile_r][:, None] - logsumexp[tile_r][:, None]
        grad_logits = grad_nll - torch.exp(log_probs) * grad_sum
        out[tile_r, :] = (grad_in[tile_r, :].to(torch.float32) + grad_logits).to(
            out.dtype
        )
    return out


@helion.kernel(static_shapes=True)
def bias_grad_column_sum(grad: torch.Tensor) -> torch.Tensor:
    # The graph rounds this sum to bf16 and back; Inductor keeps it in fp32.
    rows, vocab = grad.shape
    out = torch.empty([vocab], dtype=torch.float32, device=grad.device)
    for tile_v in hl.tile(vocab):
        out[tile_v] = torch.sum(grad[:, tile_v].to(torch.float32), dim=0)
    return out


@helion.kernel(static_shapes=True)
def pad_last_dim_and_transpose(
    src: torch.Tensor, pad_right: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor]:
    # src: [rows, vocab] bf16; returns it zero-padded to [rows, vocab + pad]
    # and that transposed, [vocab + pad, rows].
    rows, cols = src.shape
    padded = torch.empty([rows, cols + pad_right], dtype=src.dtype, device=src.device)
    padded_t = torch.empty([cols + pad_right, rows], dtype=src.dtype, device=src.device)
    for tile_r, tile_c in hl.tile([rows, cols + pad_right]):
        in_bounds = (tile_c.index < cols)[None, :]
        values = hl.load(src, [tile_r, tile_c], extra_mask=in_bounds)
        values = torch.where(in_bounds, values, 0.0)
        padded[tile_r, tile_c] = values
        padded_t[tile_c, tile_r] = values.permute(1, 0)
    return padded, padded_t


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    numerator, denominator, labels, logits, amax, logsumexp, grad_in = inputs[:7]
    pad = inputs[12]  # _shape_param_5 = [0, 4, 0, 0]: the last dim's right
    pad_t = inputs[13]  # _shape_param_6 = [0, 0, 0, 4]: the permuted dim 0's end
    sum_shape = inputs[14]  # _shape_param_7 = [V]
    if list(pad) != [0, pad[1], 0, 0] or list(pad_t) != [0, 0, 0, pad[1]]:
        raise ValueError(f"unexpected pads {pad} and {pad_t}")
    batch, seq, vocab = grad_in.shape
    rows = batch * seq
    grad = cross_entropy_backward_add(
        labels.view(rows),
        numerator,
        denominator,
        grad_in.view(rows, vocab),
        logits.view(rows, vocab),
        amax.view(rows),
        logsumexp.view(rows),
    )
    bias_grad = bias_grad_column_sum(grad)
    padded, padded_t = pad_last_dim_and_transpose(grad, pad[1])
    return padded, padded_t, bias_grad.view(sum_shape)
