"""better-benchmark repro pointwise_510489c34e35 (timm visformer_small).

The query, key and value of a Visformer attention block, split out of the
``qkv`` convolution's output: the channels-last bf16 ``[N, 3 * heads *
head_dim, H, W]`` activation is viewed as ``[N, 3, heads, head_dim, H * W]``,
permuted to ``[3, N, heads, H * W, head_dim]`` and unbound along its first dim,
and each of the three chunks is cloned into a contiguous
``[N, heads, H * W, head_dim]`` tensor. Inductor emits three pointwise kernels,
``triton_poi_fused_clone_permute_unbind_view_0``, ``_1`` and ``_2``, one per
chunk and identical up to the chunk's offset into the input (0, ``heads *
head_dim`` and twice that). The view, the permute and the unbind are free;
each kernel runs over its contiguous output as one flat dimension, decomposes
the index into the four coordinates and gathers the element at
``offset + d + head_dim * h + channels * p + H * W * channels * n`` of the
input (one bf16 load, widened to fp32, and one bf16 store per element).

The port is three kernels with one body, one per chunk in Inductor's order, so
that each is tuned behind the launches ahead of it as Inductor's three are:
each indexes its chunk's permuted view of the input directly, tiling its four
dimensions, and writes the contiguous output.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def copy_query_chunk(x: torch.Tensor) -> torch.Tensor:
    # x: [batch, heads, tokens, head_dim], the first chunk of the permuted
    # view.
    batch, heads, tokens, head_dim = x.shape
    out = torch.empty([batch, heads, tokens, head_dim], dtype=x.dtype, device=x.device)
    for tile_b, tile_h, tile_t, tile_d in hl.tile([batch, heads, tokens, head_dim]):
        v = x[tile_b, tile_h, tile_t, tile_d].to(torch.float32)
        out[tile_b, tile_h, tile_t, tile_d] = v.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def copy_key_chunk(x: torch.Tensor) -> torch.Tensor:
    # x: [batch, heads, tokens, head_dim], the second chunk.
    batch, heads, tokens, head_dim = x.shape
    out = torch.empty([batch, heads, tokens, head_dim], dtype=x.dtype, device=x.device)
    for tile_b, tile_h, tile_t, tile_d in hl.tile([batch, heads, tokens, head_dim]):
        v = x[tile_b, tile_h, tile_t, tile_d].to(torch.float32)
        out[tile_b, tile_h, tile_t, tile_d] = v.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def copy_value_chunk(x: torch.Tensor) -> torch.Tensor:
    # x: [batch, heads, tokens, head_dim], the third chunk.
    batch, heads, tokens, head_dim = x.shape
    out = torch.empty([batch, heads, tokens, head_dim], dtype=x.dtype, device=x.device)
    for tile_b, tile_h, tile_t, tile_d in hl.tile([batch, heads, tokens, head_dim]):
        v = x[tile_b, tile_h, tile_t, tile_d].to(torch.float32)
        out[tile_b, tile_h, tile_t, tile_d] = v.to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    arg0_1 = inputs[0]
    qkv_shape = inputs[1]  # _shape_param_0 = [N, 3, heads, head_dim, H * W]
    permute = arg0_1.view(qkv_shape).permute(1, 0, 2, 4, 3)
    query, key, value = permute.unbind(0)
    clone = copy_query_chunk(query)
    clone_1 = copy_key_chunk(key)
    clone_2 = copy_value_chunk(value)
    return clone, clone_1, clone_2
