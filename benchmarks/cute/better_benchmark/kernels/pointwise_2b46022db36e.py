"""better-benchmark repro pointwise_2b46022db36e (hf/train YituTechConvBert).

Inductor emits one pointwise kernel,
``triton_poi_fused_clone_constant_pad_nd_index_permute_unsqueeze_view_0``: the
sliding windows of ConvBert's span-based dynamic convolution (an unfold with
kernel 9 and padding 4 along the sequence) of a contiguous bf16
``[batch * seq, channels]`` activation, in the training graph, where the
window positions are an input: an int64 ``[window, seq, 1, 1]`` table of
positions in the zero-padded sequence, ``out[b, s, c, k] = padded[b,
table[k, s], c]``. The graph's views, permutes, clones and the zero padding
all fold into the one kernel. It runs over the contiguous bf16
``[batch, seq, channels, window]`` output as one flat dimension and recovers
the four coordinates with divisions and remainders. Per element it loads the
int64 table entry ``table[k, s]``, wraps a negative one by the padded length
(``aten.index``), subtracts the left padding and loads the activation at
``[b, position, c]``, masked to positions inside the sequence (the masked
lanes read as the padding's zero), widens it to fp32 and stores it in bf16:
two loads and one store per element. The port tiles the four dimensions with
the same index math and the same masked load, reading the table through its
``[seq, window]`` permuted view.

The graph's second index tensor (int64 ``[1, 1]``) selects along the
unsqueezed last dim of the padded activation, of size 1 and not padded.
Inductor's kernel loads its one element once per thread, wraps it and checks
its bounds (``0 <= index < 1``); the gather's address does not depend on it.
The check is a ``tl.device_assert``, which Inductor's compile keeps (it turns
Triton's debug asserts on for indirect indexing), so the compiled kernel
holds the load. The port reads the element too, as the index of the
activation's unsqueezed last dim, and makes the bounds check part of the
load's mask: without a reader of its own, the Triton backend's compiler
drops the load, since a size-1 dim adds nothing to the address.

Both outputs are views of the one buffer: the graph's
``[batch * seq * heads, head_dim, window]`` view and its transpose.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def gather_windows(
    x: torch.Tensor,
    positions: torch.Tensor,
    last_index: torch.Tensor,
    pad_before: hl.constexpr,
    pad_after: hl.constexpr,
) -> torch.Tensor:
    # x: [batch, seq, channels, 1] bf16, contiguous, the unsqueezed
    # activation; positions: [seq, window] int64, the permuted view of the
    # table of padded positions; last_index: [1, 1] int64, the index into
    # x's last dim.
    batch, seq, channels, last_size = x.shape
    window = positions.size(1)
    padded_seq = pad_before + seq + pad_after
    out = torch.empty([batch, seq, channels, window], dtype=x.dtype, device=x.device)
    for tile_b, tile_s, tile_c, tile_k in hl.tile([batch, seq, channels, window]):
        # index(constant_pad_nd(x, [0, 0, pad_before, pad_after]),
        # [None, None, positions, last_index]): a position in the padded
        # sequence, the padding's zero outside the sequence itself.
        position = positions[tile_s, tile_k]
        position = torch.where(position < 0, position + padded_seq, position)
        src = position - pad_before
        in_seq = (src >= 0) & (src < seq)
        # The index into the last dim, wrapped like the position. Inductor's
        # kernel loads it for its bounds check alone, which its compile
        # keeps; here the check is part of the load's mask, so that the
        # element is read on both backends as well.
        last = last_index[0, 0]
        last = torch.where(last < 0, last + last_size, last)
        inside = in_seq & (last >= 0) & (last < last_size)
        v = hl.load(
            x,
            [tile_b, src[:, None, :], tile_c.index[None, :, None], last],
            extra_mask=inside[None, :, None, :],
        ).to(torch.float32)
        out[tile_b, tile_s, tile_c, tile_k] = v.to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    arg0_1, arg1_1, arg2_1 = inputs[:3]
    seq_shape = inputs[3]  # _shape_param_0 = [batch, seq, channels]
    padding = inputs[4]  # _shape_param_1 = [0, 0, pad_before, pad_after]
    if list(padding[:2]) != [0, 0]:
        raise ValueError(f"unexpected padding {padding}")
    window, seq = arg1_1.shape[:2]
    out = gather_windows(
        arg0_1.view(seq_shape).unsqueeze(-1),
        arg1_1.view(window, seq).permute(1, 0),
        arg2_1,
        padding[2],
        padding[3],
    )
    # view_3 and expand: [batch * seq * heads, head_dim, window].
    expand = out.view(inputs[7]).expand(inputs[8])
    return expand, expand.permute(0, 2, 1)
