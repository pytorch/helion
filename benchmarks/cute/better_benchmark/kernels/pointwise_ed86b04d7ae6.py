"""better-benchmark repro pointwise_ed86b04d7ae6 (timm swin_base_patch4_window7_224).

Inductor emits one pointwise kernel,
``triton_poi_fused_clone_permute_slice_view_0``: the contiguous copy that
merges the heads of a Swin window-attention output,
``x[:, 0:-7].view(windows, heads, tokens, head_dim).permute(0, 2, 1, 3).clone()``,
of a contiguous bf16 ``[windows * heads, padded_tokens, head_dim]`` activation
whose last 7 token rows (padding of the attention's sequence) are dropped. The
slice, the view and the permute are free; the kernel runs over the contiguous
``[windows, tokens, heads, head_dim]`` output as one flat dimension, decomposes
the index into the four coordinates and gathers the element at
``d + head_dim * t + padded_tokens * head_dim * h
+ heads * padded_tokens * head_dim * w`` of the input (one bf16 load, widened
to fp32, and one bf16 store per element; the dropped rows are never read). The
port indexes the same sliced and permuted view of the input directly, tiling
its four dimensions, and writes the contiguous output, which the host views as
``[windows, tokens, hidden]`` and ``[windows * tokens, hidden]`` like the
graph.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def merge_heads_copy(x: torch.Tensor) -> torch.Tensor:
    # x: [windows, tokens, heads, head_dim], the sliced and permuted view of
    # the activation.
    windows, tokens, heads, head_dim = x.shape
    out = torch.empty(
        [windows, tokens, heads, head_dim], dtype=x.dtype, device=x.device
    )
    for tile_w, tile_t, tile_h, tile_d in hl.tile([windows, tokens, heads, head_dim]):
        v = x[tile_w, tile_t, tile_h, tile_d].to(torch.float32)
        out[tile_w, tile_t, tile_h, tile_d] = v.to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    arg0_1 = inputs[0]
    heads_shape = inputs[1]  # _shape_param_0 = [windows, heads, tokens, head_dim]
    hidden_shape = inputs[2]  # _shape_param_1 = [windows, tokens, hidden]
    out_shape = inputs[3]  # _shape_param_2 = [windows * tokens, hidden]
    permute = arg0_1[:, 0:-7].view(heads_shape).permute(0, 2, 1, 3)
    clone = merge_heads_copy(permute)
    return (clone.view(hidden_shape).view(out_shape),)
