"""better-benchmark repro sum_e529e567d636 (hf XLNetLMHeadModel, torchbench BERT_pytorch; training).

The dropout backward and the exact (erf) GELU backward of an MLP's bf16
activation, and the bias gradient of the linear layer before it: ``grad =
grad_out * (keep * 1.1111111111111112) * (0.5 * (erf(x * 0.7071067811865476)
+ 1) + x * (exp(x * x * -0.5) * 0.3989422804014327))`` (the upstream gradient
through the dropout's bool keep mask, times the normal CDF plus ``x`` times
the normal PDF) stored in bf16 as ``[rows, hidden]`` and returned with its
transposed view, plus its column sums over the rows in fp32. This is
sum_139a3020e8bf's graph behind a dropout. Inductor emits three kernels:

- ``triton_poi_fused_add_convert_element_type_erf_exp_mul_view_0``: the
  pointwise dropout and GELU backward. Inputs and output are dense, so
  Inductor indexes them as one flat dimension (two bf16 loads, one bool load
  and one store per element); the port tiles the same flat views. As in
  Inductor (no ``emulate_precision_casts``), the graph's bf16 products
  ``keep * 1.1111111111111112`` and ``grad_out * (keep * 1.1111111111111112)``
  stay in fp32.
- ``triton_red_fused_add_convert_element_type_erf_exp_mul_sum_view_1``: the
  first level of a split column sum. The rows of the bf16 gradient are cut
  into ``SPLITS`` (32) blocks, and a looped reduction writes each block's
  per-column sum to an fp32 ``[splits, hidden]`` workspace.
- ``triton_per_fused_add_convert_element_type_erf_exp_mul_sum_view_2``: a
  persistent reduction of the partial sums per column into the fp32
  ``[hidden]`` output. The graph's bf16 round trip of that sum stays in fp32
  too.

The fusion and the split are Inductor's at shape point fea06368 (XLNet,
8192 rows of 4096): 32 blocks of 256 rows. The blocks divide the rows evenly,
so the split kernel reads a ``[splits, rows_per_split, hidden]`` view of the
gradient and sums a whole dim of it; ``forward()`` rejects row counts the
blocks do not divide. At the repro's other shape point (ed3cce87, BERT, 2048
rows of 3072) Inductor compiles another fusion: two kernels, the gradient
computed and stored inside the split reduction (16 blocks of 128 rows). The
port keeps the three kernels and the 32 blocks there.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split at shape point fea06368: 32 blocks of rows (256 rows each).
SPLITS = 32


@helion.kernel(static_shapes=True)
def dropout_gelu_backward(
    grad_out: torch.Tensor, keep: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    # grad_out, x: [rows * hidden] bf16; keep: [rows * hidden] bool; flat
    # views of the dense inputs.
    n = x.size(0)
    out = torch.empty([n], dtype=grad_out.dtype, device=grad_out.device)
    for tile_n in hl.tile(n):
        g = grad_out[tile_n].to(torch.float32) * (
            keep[tile_n].to(torch.float32) * 1.1111111111111112
        )
        v = x[tile_n].to(torch.float32)
        cdf = (torch.erf(v * 0.7071067811865476) + 1) * 0.5
        pdf = torch.exp(v * v * -0.5) * 0.3989422804014327
        out[tile_n] = (g * (cdf + v * pdf)).to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def column_partial_sums(grad_rows: torch.Tensor) -> torch.Tensor:
    # grad_rows: [splits, rows_per_split, hidden] bf16, a view of the
    # [rows, hidden] gradient; returns each block's per-column sum as fp32
    # [splits, hidden].
    splits, rows_per_split, hidden = grad_rows.shape
    partials = torch.empty(
        [splits, hidden], dtype=torch.float32, device=grad_rows.device
    )
    for tile_s, tile_c in hl.tile([splits, hidden]):
        partials[tile_s, tile_c] = torch.sum(
            grad_rows[tile_s, :, tile_c].to(torch.float32), dim=1
        )
    return partials


@helion.kernel(static_shapes=True)
def sum_partials(partials: torch.Tensor) -> torch.Tensor:
    # partials: [splits, hidden] fp32; returns their per-column sum as fp32
    # [hidden].
    splits, hidden = partials.shape
    out = torch.empty([hidden], dtype=torch.float32, device=partials.device)
    for tile_c in hl.tile(hidden):
        out[tile_c] = torch.sum(partials[:, tile_c], dim=0)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    grad_out, keep, x = inputs[:3]
    rows, hidden = inputs[5]  # _shape_param_2 = [B*S, hidden]
    bias_grad_shape = inputs[6]  # _shape_param_3 = [hidden]
    if rows % SPLITS != 0:
        raise ValueError(f"{rows} rows are not {SPLITS} whole blocks")
    grad = dropout_gelu_backward(grad_out.view(-1), keep.view(-1), x.view(-1)).view(
        rows, hidden
    )
    partials = column_partial_sums(grad.view(SPLITS, rows // SPLITS, hidden))
    bias_grad = sum_partials(partials)
    return grad, grad.permute(1, 0), bias_grad.view(bias_grad_shape)
