"""better-benchmark repro pointwise_562635abba38 (hf/train AlbertForMaskedLM).

Inductor emits one pointwise kernel,
``triton_poi_fused_add_convert_element_type_mul_pow_sub_tanh_view_0``: the
tanh-approximate GELU backward of an MLP's bf16 activation. With ``t =
tanh((x + x * x * x * 0.044715) * 0.7978845608028654)`` and ``d = grad_out *
(x * 0.5) * (1 - t * t) * 0.7978845608028654``, the gradient is ``(d + d *
0.044715 * (x * x * 3.0)) + grad_out * (t + 1) * 0.5``, stored in bf16 as
``[rows, hidden]`` and returned with its transposed view. This is the
pointwise kernel of sum_851ae8199532's graph (GPT-Neo) without the bias
gradient's column sums.

The graph's views (``[rows, hidden] -> [batch, seq, hidden] -> [rows,
hidden]``) are free and the inputs are contiguous, so Inductor indexes them
and the output as one flat dimension of ``rows * hidden`` elements (two loads
and one store per element); the port tiles the same flat views. As in
Inductor (no ``emulate_precision_casts``), both inputs are widened to fp32 at
the load and the graph's bf16 round trips of intermediates (``x * 0.5``, the
three terms and their first sum) stay in fp32, and the powers are multiplies
(``x * x`` shared by the cube and the square).
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def gelu_tanh_backward(grad_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    flat_grad = grad_out.view(-1)
    flat_x = x.view(-1)
    n = flat_x.size(0)
    out = torch.empty([n], dtype=grad_out.dtype, device=grad_out.device)
    for tile_n in hl.tile(n):
        g = flat_grad[tile_n].to(torch.float32)
        v = flat_x[tile_n].to(torch.float32)
        g_half_v = g * (v * 0.5)
        square = v * v
        cube = square * v
        t = torch.tanh((v + cube * 0.044715) * 0.7978845608028654)
        d = g_half_v * (1 - t * t) * 0.7978845608028654
        cubic = (d * 0.044715) * (square * 3.0)
        out[tile_n] = ((d + cubic) + g * (t + 1) * 0.5).to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    grad_out, x = inputs[:2]
    out_shape = inputs[4]  # _shape_param_2 = [rows, hidden]
    grad = gelu_tanh_backward(grad_out, x).view(out_shape)
    return grad, grad.permute(1, 0)
