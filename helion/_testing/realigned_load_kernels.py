"""Kernels shared by the ``cute_realign_packet_loads`` tests
(``test_cute_realign_packet_loads.py`` on CPU,
``test_cute_realign_packet_loads_cuda.py`` on the GPU): concatenations along
the channels, whose loads are masked to their branch's channels, into a
caller's tensor whose rows may be padded to a packet boundary while the
inputs' rows are not."""

from __future__ import annotations

import torch

import helion
import helion.language as hl


def padded_planes(
    batch: int, channels: int, plane: int, dtype: torch.dtype, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(storage, view)``: a ``[batch, channels, plane]`` output whose
    planes are a multiple of sixteen bytes apart (every row starts on a
    packet boundary), and its storage, filled with 7 so a store beside a
    row shows."""
    stride = -(-plane // 8) * 8
    storage = torch.full([batch, channels, stride], 7.0, dtype=dtype, device=device)
    return storage, storage[:, :, :plane]


@helion.kernel(backend="cute", static_shapes=True)
def relu_concat(x0: torch.Tensor, x1: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out = relu(cat([x0, x1], 1))`` over ``[N, C_i, S]`` inputs, as
    Inductor writes a concatenation: one load per input, masked to the
    input's channels."""
    batch, channels0, plane = x0.shape
    channels = channels0 + x1.size(1)
    for tile_n, tile_c, tile_s in hl.tile([batch, channels, plane]):
        c = tile_c.index
        from_x0 = (c < channels0)[None, :, None]
        from_x1 = (c >= channels0)[None, :, None]
        y0 = torch.relu(
            hl.load(x0, [tile_n, tile_c, tile_s], extra_mask=from_x0).to(torch.float32)
        )
        y1 = torch.relu(
            hl.load(x1, [tile_n, c - channels0, tile_s], extra_mask=from_x1).to(
                torch.float32
            )
        )
        out[tile_n, tile_c, tile_s] = torch.where(from_x0, y0, y1).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def concat3(
    x0: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``out = cat([x0, x1, x2], 1)``: the middle input's mask is a
    conjunction of two bounds, each shared with a neighbour."""
    batch, channels0, plane = x0.shape
    end1 = channels0 + x1.size(1)
    channels = end1 + x2.size(1)
    for tile_n, tile_c, tile_s in hl.tile([batch, channels, plane]):
        c = tile_c.index
        from_x0 = (c < channels0)[None, :, None]
        from_x1 = ((c >= channels0) & (c < end1))[None, :, None]
        from_x2 = (c >= end1)[None, :, None]
        y0 = hl.load(x0, [tile_n, tile_c, tile_s], extra_mask=from_x0)
        y1 = hl.load(x1, [tile_n, c - channels0, tile_s], extra_mask=from_x1)
        y2 = hl.load(x2, [tile_n, c - end1, tile_s], extra_mask=from_x2)
        out[tile_n, tile_c, tile_s] = torch.where(
            from_x0, y0, torch.where(from_x1, y1, y2)
        )
    return out
