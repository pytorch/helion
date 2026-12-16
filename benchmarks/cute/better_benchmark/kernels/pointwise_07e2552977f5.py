"""better-benchmark repro pointwise_07e2552977f5 (hf/infer YituTechConvBert).

ConvBert's span-based dynamic convolution multiplies the separable
convolution of the hidden states (plus its per-channel bias) with the query
projection: ``((conv + bias).permute(0, 2, 1) * query).clone()`` of a bf16
``[batch, channels, seq]`` convolution output, a bf16 ``[channels, 1]`` bias
and a contiguous bf16 ``[batch * seq, channels]`` query, returned as
``[batch * seq, channels]``. The graph's other output, the query split into
heads (``query.view(batch, seq, heads, head_dim).permute(0, 2, 1, 3)``), is a
view of the input.

Inductor emits one pointwise kernel,
``triton_poi_fused_add_clone_mul_permute_view_0``. The views and the permute
are free; the kernel runs over the contiguous ``[batch * seq, channels]``
output in two dimensions (rows and channels), takes the batch and the
sequence position from the row (``row // seq``, ``row % seq``) and reads, per
element, the convolution output at ``s + seq * c + seq * channels * b``, the
channel's bias and the query at the output's position (three bf16 loads
widened to fp32). The sum and the product are taken in fp32 (the graph's
bf16 rounding of the sum is not materialized) and stored in bf16.

The port indexes the permuted ``[batch, seq, channels]`` view of the
convolution output directly, tiling the three dimensions of the output (the
query is a ``[batch, seq, channels]`` view as in the graph), with the same
three loads and the same store.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def add_bias_mul(
    conv: torch.Tensor, bias: torch.Tensor, query: torch.Tensor
) -> torch.Tensor:
    # conv: [batch, seq, channels], the permuted view of the convolution
    # output; bias: [channels]; query: [batch, seq, channels], contiguous.
    batch, seq, channels = query.shape
    out = torch.empty([batch, seq, channels], dtype=query.dtype, device=query.device)
    for tile_b, tile_s, tile_c in hl.tile([batch, seq, channels]):
        biased = (
            conv[tile_b, tile_s, tile_c].to(torch.float32)
            + bias[tile_c].to(torch.float32)[None, None, :]
        )
        scaled = biased * query[tile_b, tile_s, tile_c].to(torch.float32)
        out[tile_b, tile_s, tile_c] = scaled.to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    arg0_1, arg1_1, arg2_1 = inputs[:3]
    seq_shape = inputs[3]  # _shape_param_0 = [batch, seq, channels]
    heads_shape = inputs[4]  # _shape_param_1 = [batch, seq, heads, head_dim]
    out_shape = inputs[5]  # _shape_param_2 = [batch * seq, channels]
    view = arg0_1.view(seq_shape)
    permute = view.view(heads_shape).permute(0, 2, 1, 3)
    # add(arg1_1, arg2_1) broadcasts the [channels, 1] bias along the
    # sequence; permute_1 moves the channels last.
    out = add_bias_mul(arg1_1.permute(0, 2, 1), arg2_1.squeeze(1), view)
    return (permute, out.view(out_shape))
