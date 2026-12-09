"""better-benchmark repro pointwise_2db21af13668 (timm swin_base_patch4_window7_224).

The query, key and value of a Swin window attention, split out of the ``qkv``
linear layer's output and prepared for the attention's two matmuls, whose
token dim is zero-padded from S = 49 to 56 (a multiple of 8): the contiguous
bf16 ``[B * S, 3 * heads * D]`` activation is viewed as
``[B, S, 3, heads, D]``, permuted to ``[3, B, heads, S, D]`` and unbound along
its first dim. The query is scaled by ``D ** -0.5 = 0.1767766952966369``; the
key is transposed to ``[B, heads, D, S]``; each of the three is cloned into a
contiguous tensor, viewed with its batch and head dims merged, and padded
with 7 zeros along its token dim. Inductor emits three pointwise kernels, one
per output, that read the activation directly (the views, the permutes, the
unbind and the expands to the shape a tensor already has are free):

- ``triton_poi_fused_clone_constant_pad_nd_mul_permute_unbind_view_0``: runs
  over the contiguous ``[B * heads, S + 7, D]`` query output as one flat
  dimension, decomposes the index into the four coordinates and loads the
  element at ``d + D * h + 3 * heads * D * s + S * 3 * heads * D * b`` of
  the activation, masked to the first S tokens (one bf16 load, widened to
  fp32); stores ``x * 0.1767766952966369`` in bf16, and zero in the padded
  tokens.
- ``triton_poi_fused_clone_constant_pad_nd_permute_unbind_view_1``: a 2-D grid
  over ``[B * heads * D, S + 7]``, the contiguous ``[B * heads, D, S + 7]``
  key output. The same masked load at the key's offset (``heads * D`` further
  into a token's row), stored transposed, with zero in the padded tokens.
- ``triton_poi_fused_clone_constant_pad_nd_permute_unbind_view_2``: the first
  kernel without the scale, at the value's offset (``2 * heads * D``), for
  the ``[B * heads, S + 7, D]`` value output.

The port indexes each chunk's permuted view of the activation directly,
tiling the four dimensions of its output (the batch and the head dims are not
merged: the chunk's view has no such form) with the same masked load, and the
host returns the ``[B * heads, ...]`` views of the contiguous outputs.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def scale_query_pad_tokens(
    x: torch.Tensor, pad: hl.constexpr, scale: hl.constexpr
) -> torch.Tensor:
    # x: [B, heads, S, D] bf16, the query's permuted view of the activation;
    # the output scales it and pads the token dim with zeros.
    batch, heads, seq, dim = x.shape
    out = torch.empty([batch, heads, seq + pad, dim], dtype=x.dtype, device=x.device)
    for tile_b, tile_h, tile_s, tile_d in hl.tile([batch, heads, seq + pad, dim]):
        in_bounds = (tile_s.index < seq)[None, None, :, None]
        v = hl.load(x, [tile_b, tile_h, tile_s, tile_d], extra_mask=in_bounds).to(
            torch.float32
        )
        out[tile_b, tile_h, tile_s, tile_d] = torch.where(in_bounds, v * scale, 0.0).to(
            out.dtype
        )
    return out


@helion.kernel(static_shapes=True)
def transpose_key_pad_tokens(x: torch.Tensor, pad: hl.constexpr) -> torch.Tensor:
    # x: [B, heads, D, S] bf16, the key's transposed view of the activation;
    # the output pads the token dim with zeros.
    batch, heads, dim, seq = x.shape
    out = torch.empty([batch, heads, dim, seq + pad], dtype=x.dtype, device=x.device)
    for tile_b, tile_h, tile_d, tile_s in hl.tile([batch, heads, dim, seq + pad]):
        in_bounds = (tile_s.index < seq)[None, None, None, :]
        v = hl.load(x, [tile_b, tile_h, tile_d, tile_s], extra_mask=in_bounds).to(
            torch.float32
        )
        out[tile_b, tile_h, tile_d, tile_s] = torch.where(in_bounds, v, 0.0).to(
            out.dtype
        )
    return out


@helion.kernel(static_shapes=True)
def value_pad_tokens(x: torch.Tensor, pad: hl.constexpr) -> torch.Tensor:
    # x: [B, heads, S, D] bf16, the value's permuted view of the activation;
    # the output pads the token dim with zeros.
    batch, heads, seq, dim = x.shape
    out = torch.empty([batch, heads, seq + pad, dim], dtype=x.dtype, device=x.device)
    for tile_b, tile_h, tile_s, tile_d in hl.tile([batch, heads, seq + pad, dim]):
        in_bounds = (tile_s.index < seq)[None, None, :, None]
        v = hl.load(x, [tile_b, tile_h, tile_s, tile_d], extra_mask=in_bounds).to(
            torch.float32
        )
        out[tile_b, tile_h, tile_s, tile_d] = torch.where(in_bounds, v, 0.0).to(
            out.dtype
        )
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    arg0_1 = inputs[0]
    window_shape = inputs[1]  # _shape_param_0 = [B, S, 3 * heads * D]
    qkv_shape = inputs[2]  # _shape_param_1 = [B, S, 3, heads, -1]
    query_shape = inputs[3]  # _shape_param_2 = [B, heads, S, D]
    query_rows = inputs[4]  # _shape_param_3 = [B * heads, S, D]
    query_pad = inputs[5]  # _shape_param_4 = [0, 0, 0, pad, 0, 0]: the token dim
    key_shape = inputs[6]  # _shape_param_5 = [B, heads, D, S]
    key_rows = inputs[7]  # _shape_param_6 = [B * heads, D, S]
    key_pad = inputs[8]  # _shape_param_7 = [0, pad, 0, 0, 0, 0]: the token dim
    value_shape = inputs[9]  # _shape_param_8 = [B, heads, S, D]
    value_rows = inputs[10]  # _shape_param_9 = [B * heads, S, D]
    value_pad = inputs[11]  # _shape_param_10 = [0, 0, 0, pad, 0, 0]: the token dim
    pad = query_pad[3]
    if (
        list(query_pad) != [0, 0, 0, pad, 0, 0]
        or list(key_pad) != [0, pad, 0, 0, 0, 0]
        or list(value_pad) != [0, 0, 0, pad, 0, 0]
    ):
        raise ValueError(
            "this port pads only the end of the token dim: "
            f"{query_pad}, {key_pad}, {value_pad}"
        )
    permute = arg0_1.view(window_shape).view(qkv_shape).permute(2, 0, 3, 1, 4)
    query, key, value = permute.unbind(0)
    padded_query = scale_query_pad_tokens(
        query.expand(query_shape), pad, 0.1767766952966369
    )
    padded_key = transpose_key_pad_tokens(
        key.permute(0, 1, 3, 2).expand(key_shape), pad
    )
    padded_value = value_pad_tokens(value.expand(value_shape), pad)
    rows, seq, dim = query_rows
    return (
        padded_query.view(rows, seq + pad, dim),
        padded_key.view(key_rows[0], key_rows[1], key_rows[2] + pad),
        padded_value.view(value_rows[0], value_rows[1] + pad, value_rows[2]),
    )
