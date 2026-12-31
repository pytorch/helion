"""Kernels shared by the tests of ``cute_realign_reduction_rows``: rolled
reductions over rows that start off a 16-byte packet boundary."""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# A row a CTA of 128 threads, the row walked in chunks of 1024 elements, one
# 16-byte packet of bf16 a thread and trip.
ROW_CONFIG = {
    "block_sizes": [1],
    "num_threads": [1, 128],
    "reduction_loops": [1024],
    "cute_vector_widths": [8, 1],
}


@helion.kernel(backend="cute", static_shapes=True)
def scaled_row_sums(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``out = x * y`` row by row in fp32, stored in ``x``'s dtype, and the
    rows' fp32 sums: a rolled reduction whose body stores along its row."""
    rows, length = x.shape
    out = torch.empty([rows, length], dtype=x.dtype, device=x.device)
    row_sums = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        value = x[tile_r, :].to(torch.float32) * y[tile_r, :].to(torch.float32)
        out[tile_r, :] = value.to(out.dtype)
        row_sums[tile_r] = torch.sum(value, dim=-1)
    return out, row_sums


def scaled_row_sums_reference(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``scaled_row_sums`` in eager fp32 arithmetic."""
    value = x.to(torch.float32) * y.to(torch.float32)
    return value.to(x.dtype), value.sum(dim=-1)


@helion.kernel(backend="cute", static_shapes=True)
def negated_rows_then_sums(x: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """``dst = -x`` row by row, and behind that store the rows' fp32 sums of
    ``x``: with one tensor for ``x`` and ``dst`` the sums are those of the
    stored values."""
    rows, length = x.shape
    out = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        dst[tile_r, :] = (-x[tile_r, :].to(torch.float32)).to(dst.dtype)
        out[tile_r] = torch.sum(x[tile_r, :].to(torch.float32), dim=-1)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def rows_into_two_planes(x: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Every row of ``x`` into both planes of ``dst`` (``[2, rows,
    length]``), then its negative elements negated in the second plane, and
    the rows' fp32 sums: three stores through one tensor, the last at
    elements that the second stored."""
    rows, length = x.shape
    out = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        value = x[tile_r, :].to(torch.float32)
        dst[0, tile_r, :] = value.to(dst.dtype)
        dst[1, tile_r, :] = value.to(dst.dtype)
        hl.store(
            dst,
            [1, tile_r, slice(None)],
            (-value).to(dst.dtype),
            extra_mask=value < 0,
        )
        out[tile_r] = torch.sum(value, dim=-1)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def selected_rows_magnitudes(
    x: torch.Tensor, selector: torch.Tensor, dst: torch.Tensor
) -> torch.Tensor:
    """The rows of the plane of ``x`` that the rank-zero ``selector`` names,
    stored into ``dst`` and then negated where negative, and their sums:
    the lanes load ``selector`` as a coordinate of ``x``'s subscript."""
    rows, length = dst.shape
    out = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        value = x[selector, tile_r, :]
        dst[tile_r, :] = value
        hl.store(dst, [tile_r, slice(None)], -value, extra_mask=value < 0)
        out[tile_r] = torch.sum(value, dim=-1)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def doubled_rows_in_place(x: torch.Tensor) -> torch.Tensor:
    """``x *= 2`` row by row in fp32, and the rows' fp32 sums of the
    doubled values: one tensor loaded and stored through one name."""
    rows, length = x.shape
    out = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        value = x[tile_r, :].to(torch.float32) * 2.0
        x[tile_r, :] = value.to(x.dtype)
        out[tile_r] = torch.sum(value, dim=-1)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def row_sums(x: torch.Tensor) -> torch.Tensor:
    """The fp32 sum of every row: a rolled reduction that stores nothing
    along its row."""
    rows, length = x.shape
    out = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        out[tile_r] = torch.sum(x[tile_r, :].to(torch.float32), dim=-1)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def half_row_sums(x: torch.Tensor) -> torch.Tensor:
    """The fp32 sum of the first 2048 elements of every row: a rolled
    reduction whose load has a mask along its row."""
    rows, length = x.shape
    out = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        r = hl.arange(x[tile_r, :].size(1))
        value = hl.load(x, [tile_r, slice(None)], extra_mask=(r < 2048)[None, :])
        out[tile_r] = torch.sum(value.to(torch.float32), dim=-1)
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def placed_row_sums(x: torch.Tensor) -> torch.Tensor:
    """``row_sums`` over rows that the wrapper places in an allocation of
    its own by the storage offset of ``x``: a number of the call, which a
    trace with static shapes reads as 0."""
    rows, length = x.shape
    v = x.new_zeros(x.numel() + 8).as_strided(x.shape, x.stride(), x.storage_offset())
    out = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        out[tile_r] = torch.sum(v[tile_r, :].to(torch.float32), dim=-1)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def row_argmax(x: torch.Tensor) -> torch.Tensor:
    """The position of every row's maximum: a rolled reduction whose
    result is an index of the row."""
    rows, length = x.shape
    out = torch.empty([rows], dtype=torch.int64, device=x.device)
    for tile_r in hl.tile(rows):
        out[tile_r] = torch.argmax(x[tile_r, :], dim=-1)
    return out
