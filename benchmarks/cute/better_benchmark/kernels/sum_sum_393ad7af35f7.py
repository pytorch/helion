"""better-benchmark repro sum_sum_393ad7af35f7 (hf/train/MobileBertForMaskedLM).

The masked-LM head's cross-entropy backward of MobileBERT training,
accumulated into an existing bf16 logits gradient ``[B, S, V]``
(``V = 30522``). Unlike sum_sum_85ee747617a6 (BERT), the forward's bf16
log-probabilities ``[B*S, V]`` are an input (their rows strided by the padded
width ``V + 6``), so the log-softmax backward is
``grad_nll - exp(log_probs) * sum(grad_nll)``. The graph returns the fp32
column sums of the summed gradient over all tokens (the decoder bias
gradient) and the summed gradient zero-padded on the right of the vocabulary
dim to ``V + 6``, a multiple of 8, for the LM-head matmuls. Inductor emits
three kernels:

- ``triton_red_fused_add_convert_element_type_div_eq_exp_expand_full_iota_mul_ne_scalar_tensor_sub_sum_unsqueeze_view_where_0``:
  a looped reduction over the vocabulary per token. The NLL backward builds
  ``grad_nll = where(target == iota, -1.0, 0.0) * where(valid, num / den, 0.0)``
  (``valid = label != -100``, ``target = where(valid, label, 0)``) and the
  first loop sums it per row without loading anything; the second loop
  recomputes ``grad_nll``, loads the bf16 log-probabilities and the bf16
  incoming gradient and stores
  ``grad_in + (grad_nll - exp(log_probs) * sum)`` in bf16 to a temporary.
- ``triton_red_fused_sum_1``: a looped reduction over the rows per vocabulary
  column, the fp32 column sums of the temporary.
- ``triton_poi_fused_constant_pad_nd_view_2``: the temporary zero-padded on
  the right of the vocabulary dim (``constant_pad_nd`` with ``[0, 6, 0, 0]``),
  a masked bf16 load and a bf16 store per element of the padded output.

Like Inductor, the math stays in fp32 between loads and stores: the graph's
intermediate bf16 round trips of ``grad_nll`` and of the log-softmax backward
(``convert_element_type`` to bf16 and back) are not materialized.

The temporary has Inductor's layout: comprehensive padding rounds its row
stride up to 128 bytes (``V = 30522`` to 30528 bf16 elements), so every row
the first kernel stores starts aligned, and the pad kernel loads each element
from the offset it stores it to. The port allocates that storage on the host
and passes the kernels its ``[B*S, V]`` alias.

The class iota is sized from the log-probabilities row
(``hl.arange(x.size(1))``) so it shares the row's reduction dim and takes
each chunk's positions when the reduction is looped.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's comprehensive padding (``padding_alignment_bytes`` and
# ``padding_stride_threshold``): a temporary's stride above 1024 elements is
# rounded up to a multiple of 128 bytes.
PADDING_ALIGNMENT_BYTES = 128
PADDING_STRIDE_THRESHOLD = 1024


@helion.kernel(static_shapes=True)
def cross_entropy_backward_add(
    labels: torch.Tensor,
    numerator: torch.Tensor,
    denominator: torch.Tensor,
    grad_in: torch.Tensor,
    log_probs: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    # labels: [rows] int64; numerator, denominator: 0-d fp32; grad_in,
    # log_probs: [rows, vocab] bf16 (log_probs rows strided by the padded
    # width); out: [rows, vocab] bf16, the temporary (padded row stride).
    rows, vocab = log_probs.shape
    for tile_r in hl.tile(rows):
        label = labels[tile_r]
        valid = label != -100
        target = torch.where(valid, label, 0)
        scale = torch.where(valid, numerator[()] / denominator[()], 0.0)
        x = log_probs[tile_r, :].to(torch.float32)
        # Sized from the row, so a looped reduction gives the iota each
        # chunk's positions.
        classes = hl.arange(x.size(1), dtype=torch.int64)
        grad_nll = (
            torch.where(target[:, None] == classes[None, :], -1.0, 0.0) * scale[:, None]
        )
        grad_sum = torch.sum(grad_nll, dim=-1, keepdim=True)
        grad_logits = grad_nll - torch.exp(x) * grad_sum
        out[tile_r, :] = (grad_in[tile_r, :].to(torch.float32) + grad_logits).to(
            out.dtype
        )
    return out


@helion.kernel(static_shapes=True)
def bias_grad_column_sum(grad: torch.Tensor) -> torch.Tensor:
    # grad: [rows, vocab] bf16, the temporary (padded row stride).
    rows, vocab = grad.shape
    out = torch.empty([vocab], dtype=torch.float32, device=grad.device)
    for tile_v in hl.tile(vocab):
        out[tile_v] = torch.sum(grad[:, tile_v].to(torch.float32), dim=0)
    return out


@helion.kernel(static_shapes=True)
def pad_last_dim(src: torch.Tensor, pad_right: hl.constexpr) -> torch.Tensor:
    # src: [rows, vocab] bf16, the temporary (padded row stride).
    rows, cols = src.shape
    out = torch.empty([rows, cols + pad_right], dtype=src.dtype, device=src.device)
    for tile_r, tile_c in hl.tile([rows, cols + pad_right]):
        in_bounds = (tile_c.index < cols)[None, :]
        values = hl.load(src, [tile_r, tile_c], extra_mask=in_bounds)
        out[tile_r, tile_c] = torch.where(in_bounds, values, 0.0)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    numerator, denominator, labels, log_probs, grad_in = inputs[:5]
    sum_shape = inputs[8]  # _shape_param_3 = [V]
    pad = inputs[10]  # _shape_param_5 = [0, 6, 0, 0]: constant_pad_nd widths
    if pad[0] != 0 or any(pad[2:]):
        raise ValueError(f"this port pads only the right of the last dim, not {pad}")
    batch, seq, vocab = grad_in.shape
    rows = batch * seq
    # The temporary's row stride, as Inductor pads it.
    align = PADDING_ALIGNMENT_BYTES // grad_in.dtype.itemsize
    row_stride = vocab
    if row_stride > PADDING_STRIDE_THRESHOLD:
        row_stride = (row_stride + align - 1) // align * align
    storage = torch.empty(
        [rows, row_stride], dtype=grad_in.dtype, device=grad_in.device
    )
    grad = storage[:, :vocab]
    cross_entropy_backward_add(
        labels.view(rows),
        numerator,
        denominator,
        grad_in.view(rows, vocab),
        log_probs,
        grad,
    )
    bias_grad = bias_grad_column_sum(grad)
    padded = pad_last_dim(grad, pad[1])
    return bias_grad.view(sum_shape), padded
