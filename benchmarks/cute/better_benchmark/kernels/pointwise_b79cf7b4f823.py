"""better-benchmark repro pointwise_b79cf7b4f823 (hf MobileBertForMaskedLM).

Inductor emits one pointwise kernel, ``triton_poi_fused_add_mul_view_0``: a
residual add followed by MobileBERT's ``NoNorm`` (an elementwise affine in
place of a LayerNorm), ``(x + y) * weight + bias``, of a bf16 ``[rows, cols]``
linear output ``x``, a bf16 ``[batch, seq, cols]`` residual ``y`` and bf16
``[cols]`` parameters, stored in bf16. Both activations are contiguous, so
Inductor indexes them as one flat dimension of ``rows * cols`` elements with
``col = index % cols`` for the two parameter loads (four loads and one store
per element), and computes in fp32: the graph's bf16 roundings of the sum and
of the product are not materialized (no ``emulate_precision_casts``), only the
result is rounded. Inductor's fp fusion contracts the product into the add of
``bias``, ``fma(x + y, weight, bias)``, which the port states with
``torch.addcmul``: both backends' outputs then equal Inductor's bit for bit.
The product of bf16 values is exact in fp32 unless the sum needs more than 16
bits, so written out it rounds another way on the Triton backend only rarely
(one element in the 50M of three input seeds). The port tiles the same storage
as ``[rows, cols]`` (the residual through a view), with the parameters loaded
once per column tile. The repro returns the ``[batch, seq, cols]`` result and
three ``[rows, cols]`` views of it, views of one buffer in Inductor's wrapper
and here.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def add_no_norm(
    x: torch.Tensor,
    y: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    # x, y: [rows, cols]; weight, bias: [cols].
    rows, cols = x.shape
    out = torch.empty([rows, cols], dtype=x.dtype, device=x.device)
    for tile_r, tile_c in hl.tile([rows, cols]):
        total = x[tile_r, tile_c].to(torch.float32) + y[tile_r, tile_c].to(
            torch.float32
        )
        # total * weight + bias as Inductor's kernel computes it: fp fusion
        # contracts the product into the add, fma(total, weight, bias).
        result = torch.addcmul(
            bias[tile_c].to(torch.float32), total, weight[tile_c].to(torch.float32)
        )
        out[tile_r, tile_c] = result.to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    x, y, weight, bias = inputs[:4]
    # _shape_param_0 = [batch, seq, cols]; _shape_param_1..3 = [rows, cols]
    seq_shape, flat_shape_1, flat_shape_2, flat_shape_3 = inputs[4:8]
    out = add_no_norm(x, y.view(x.shape), weight, bias).view(seq_shape)
    return (
        out,
        out.view(flat_shape_1),
        out.view(flat_shape_2),
        out.view(flat_shape_3),
    )
