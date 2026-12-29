"""Kernels and configs shared by the ``cute_merged_flat_packets`` tests
(``test_cute_merged_flat_packets.py`` on CPU,
``test_cute_merged_flat_packets_cuda.py`` on the GPU), beside the
concatenations of ``realigned_load_kernels``: a concatenation along the
channels whose tile walks the two dims of a plane, so that a flattened
tile's packet can cross a row and a plane."""

from __future__ import annotations

import torch

import helion
import helion.language as hl

KEY = "cute_merged_flat_packets"


def flat_config(width: int, threads: int = 32, **knobs: object) -> dict[str, object]:
    """A flattened tile of a three-dim loop: ``threads`` threads a CTA with
    one fragment of ``width`` lanes each."""
    return {
        "block_sizes": [1, 1, threads * width],
        "num_threads": [0, 0, threads],
        "cute_vector_widths": [1, 1, width],
        "flatten_loops": [True],
        **knobs,
    }


def flat_config4(width: int, threads: int = 32, **knobs: object) -> dict[str, object]:
    """``flat_config`` for a four-dim loop."""
    return {
        "block_sizes": [1, 1, 1, threads * width],
        "num_threads": [0, 0, 0, threads],
        "cute_vector_widths": [1, 1, 1, width],
        "flatten_loops": [True],
        **knobs,
    }


@helion.kernel(backend="cute", static_shapes=True)
def relu_concat_planes(
    x0: torch.Tensor, x1: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``out = relu(cat([x0, x1], 1))`` over ``[N, C_i, H, W]`` inputs, one
    load per input masked to the input's channels."""
    batch, channels0, height, width = x0.shape
    channels = channels0 + x1.size(1)
    for tile_n, tile_c, tile_h, tile_w in hl.tile([batch, channels, height, width]):
        c = tile_c.index
        from_x0 = (c < channels0)[None, :, None, None]
        from_x1 = (c >= channels0)[None, :, None, None]
        y0 = torch.relu(
            hl.load(x0, [tile_n, tile_c, tile_h, tile_w], extra_mask=from_x0).to(
                torch.float32
            )
        )
        y1 = torch.relu(
            hl.load(x1, [tile_n, c - channels0, tile_h, tile_w], extra_mask=from_x1).to(
                torch.float32
            )
        )
        out[tile_n, tile_c, tile_h, tile_w] = torch.where(from_x0, y0, y1).to(out.dtype)
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def relu_concat_of_a_placed_part(
    x0: torch.Tensor, x1: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``relu_concat`` whose first part is a tensor that the wrapper places
    in an allocation of its own by the storage offset of ``x0``: a number
    of the call, which a trace with static shapes reads as 0."""
    batch, channels0, plane = x0.shape
    channels = channels0 + x1.size(1)
    v0 = x0.new_zeros(x0.numel() + 2).as_strided(
        x0.shape, x0.stride(), x0.storage_offset()
    )
    for tile_n, tile_c, tile_s in hl.tile([batch, channels, plane]):
        c = tile_c.index
        from_x0 = (c < channels0)[None, :, None]
        from_x1 = (c >= channels0)[None, :, None]
        y0 = torch.relu(
            hl.load(v0, [tile_n, tile_c, tile_s], extra_mask=from_x0).to(torch.float32)
        )
        y1 = torch.relu(
            hl.load(x1, [tile_n, c - channels0, tile_s], extra_mask=from_x1).to(
                torch.float32
            )
        )
        out[tile_n, tile_c, tile_s] = torch.where(from_x0, y0, y1).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def relu_concat_of_a_cut_part(
    x0: torch.Tensor, x1: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``relu_concat`` whose first part the wrapper cuts from ``x0``, a
    batch longer than ``x1``: a view by literals, which every launch has
    with the layout of the trace and which the wrapper has placed."""
    batch, channels1, plane = x1.shape
    channels0 = x0.size(1)
    channels = channels0 + channels1
    v0 = x0[1:]
    for tile_n, tile_c, tile_s in hl.tile([batch, channels, plane]):
        c = tile_c.index
        from_x0 = (c < channels0)[None, :, None]
        from_x1 = (c >= channels0)[None, :, None]
        y0 = torch.relu(
            hl.load(v0, [tile_n, tile_c, tile_s], extra_mask=from_x0).to(torch.float32)
        )
        y1 = torch.relu(
            hl.load(x1, [tile_n, c - channels0, tile_s], extra_mask=from_x1).to(
                torch.float32
            )
        )
        out[tile_n, tile_c, tile_s] = torch.where(from_x0, y0, y1).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def relu_concat_rows_of_a_cut_part(
    x0: torch.Tensor, x1: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``out = relu(cat([x0[8:], x1], 0))`` over ``[R_i, S]`` inputs: the
    first part is a view that the wrapper cuts by a literal, and the tile
    covers the rows of both."""
    v0 = x0[8:]
    rows0 = v0.size(0)
    rows = rows0 + x1.size(0)
    for tile_r, tile_s in hl.tile([rows, x1.size(1)]):
        r = tile_r.index
        from_x0 = (r < rows0)[:, None]
        from_x1 = (r >= rows0)[:, None]
        y0 = torch.relu(
            hl.load(v0, [tile_r, tile_s], extra_mask=from_x0).to(torch.float32)
        )
        y1 = torch.relu(
            hl.load(x1, [r - rows0, tile_s], extra_mask=from_x1).to(torch.float32)
        )
        out[tile_r, tile_s] = torch.where(from_x0, y0, y1).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def relu_concat_with_a_spare_channel(
    x0: torch.Tensor, x1: torch.Tensor, spare: int
) -> torch.Tensor:
    """``relu_concat`` into an output that the wrapper makes with a channel
    more where ``spare`` is positive.  The trace has the channels of its
    call, and the key of a binding holds no more of ``spare`` than its type."""
    batch, channels0, plane = x0.shape
    channels = channels0 + x1.size(1)
    out = x0.new_empty((batch, channels + (spare > 0), plane))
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
