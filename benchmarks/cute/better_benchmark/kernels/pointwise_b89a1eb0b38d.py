"""better-benchmark repro pointwise_b89a1eb0b38d (hf LayoutLMForMaskedLM and others).

Inductor emits one pointwise kernel, ``triton_poi_fused_clone_permute_0``: the
contiguous copy that merges the heads of an attention output,
``x.permute(0, 2, 1, 3).clone()``, of a bf16 ``[batch, heads, seq, head_dim]``
activation. The permute is free; the kernel runs over the contiguous
``[batch, seq, heads, head_dim]`` output as one flat dimension, decomposes the
index into the four coordinates and gathers the element at
``d + head_dim * s + seq * head_dim * h + heads * seq * head_dim * b`` of the
input (one bf16 load, widened to fp32, and one bf16 store per element). The
port indexes the same permuted view of the input directly, tiling its four
dimensions, and writes the contiguous output, which the host views as
``[batch, seq, hidden]`` and ``[batch * seq, hidden]`` like the graph.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def merge_heads_copy(x: torch.Tensor) -> torch.Tensor:
    # x: [batch, seq, heads, head_dim], the permuted view of the activation.
    batch, seq, heads, head_dim = x.shape
    out = torch.empty([batch, seq, heads, head_dim], dtype=x.dtype, device=x.device)
    for tile_b, tile_s, tile_h, tile_d in hl.tile([batch, seq, heads, head_dim]):
        v = x[tile_b, tile_s, tile_h, tile_d].to(torch.float32)
        out[tile_b, tile_s, tile_h, tile_d] = v.to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    arg0_1 = inputs[0]
    hidden_shape = inputs[1]  # _shape_param_0 = [batch, seq, hidden]
    out_shape = inputs[2]  # _shape_param_1 = [batch * seq, hidden]
    clone = merge_heads_copy(arg0_1.permute(0, 2, 1, 3))
    return (clone.view(hidden_shape).view(out_shape),)
