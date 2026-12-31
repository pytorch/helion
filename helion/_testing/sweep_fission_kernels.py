"""Kernels shared by the tests of the CuTe dependent sweep fission: column
loops whose slice store needs a reduction of the slice, and the loops beside
them that the rewrite leaves alone."""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(backend="cute", static_shapes=True, cute_region_fission=True)
def center_columns(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The column sums of ``x`` (``[rows, columns]``) and ``x`` less its
    column means: the sums are stored as they are reduced."""
    rows, columns = x.shape
    sums = torch.empty([columns], dtype=torch.float32, device=x.device)
    out = torch.empty([rows, columns], dtype=x.dtype, device=x.device)
    for tile_c in hl.tile(columns):
        v = x[:, tile_c].to(torch.float32)
        total = torch.sum(v, dim=0)
        sums[tile_c] = total
        out[:, tile_c] = (v - total * (1.0 / rows)).to(out.dtype)
    return sums, out


@helion.kernel(backend="cute", static_shapes=True, cute_region_fission=True)
def center_columns_inline(x: torch.Tensor) -> torch.Tensor:
    """``center_columns`` without a name for the slice or a store of the
    sums: the reduction and the stored value load the slice themselves."""
    rows, columns = x.shape
    out = torch.empty([rows, columns], dtype=x.dtype, device=x.device)
    for tile_c in hl.tile(columns):
        total = torch.sum(x[:, tile_c].to(torch.float32), dim=0)
        out[:, tile_c] = (x[:, tile_c].to(torch.float32) - total * (1.0 / rows)).to(
            out.dtype
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, cute_region_fission=True)
def scale_columns(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x`` over its columns' largest magnitudes, times a weight per column:
    the reduction is stored nowhere, and not in the dtype of an output."""
    rows, columns = x.shape
    out = torch.empty([rows, columns], dtype=x.dtype, device=x.device)
    for tile_c in hl.tile(columns):
        v = x[:, tile_c].to(torch.float32)
        peak = torch.amax(torch.abs(v), dim=0)
        scale = weight[tile_c] / torch.maximum(peak, weight[tile_c])
        out[:, tile_c] = (v * scale).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, cute_region_fission=True)
def center_planes(
    g: torch.Tensor, x: torch.Tensor, scale: torch.Tensor, shift: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor]:
    """``g``: ``[N, P, C]`` (any layout), ``x``: ``[N * P, C]``, ``scale``:
    ``[C]``.  The columns of ``g``, loaded by each row's sample and plane
    position, are summed; the output is ``g + x * scale`` less a share of
    the sum."""
    plane = g.size(1)
    rows, columns = x.shape
    sums = torch.empty([columns], dtype=torch.float32, device=x.device)
    out = torch.empty([rows, columns], dtype=x.dtype, device=x.device)
    for tile_c in hl.tile(columns):
        v = x[:, tile_c].to(torch.float32)
        row = hl.arange(v.size(0))[:, None]
        w = hl.load(g, [row // plane, row % plane, tile_c.index[None, :]])
        total = torch.sum(w, dim=0)
        sums[tile_c] = total
        y = torch.addcmul(w, v, scale[tile_c])
        # pyrefly: ignore [unsupported-operation]
        y = torch.add(y, total, alpha=-shift)
        out[:, tile_c] = y.to(out.dtype)
    return sums, out


@helion.kernel(backend="cute", static_shapes=True, cute_region_fission=True)
def center_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``center_columns`` over the rows: the slice is the inner dimension."""
    rows, columns = x.shape
    sums = torch.empty([rows], dtype=torch.float32, device=x.device)
    out = torch.empty([rows, columns], dtype=x.dtype, device=x.device)
    for tile_r in hl.tile(rows):
        v = x[tile_r, :].to(torch.float32)
        total = torch.sum(v, dim=1)
        sums[tile_r] = total
        out[tile_r, :] = (v - total[:, None] * (1.0 / columns)).to(out.dtype)
    return sums, out


@helion.kernel(backend="cute", static_shapes=True, cute_region_fission=True)
def double_columns(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Column sums beside a slice store that does not need them."""
    rows, columns = x.shape
    sums = torch.empty([columns], dtype=torch.float32, device=x.device)
    out = torch.empty([rows, columns], dtype=x.dtype, device=x.device)
    for tile_c in hl.tile(columns):
        v = x[:, tile_c].to(torch.float32)
        sums[tile_c] = torch.sum(v, dim=0)
        out[:, tile_c] = (v * 2.0).to(out.dtype)
    return sums, out


@helion.kernel(backend="cute", static_shapes=True, cute_region_fission=True)
def center_columns_in_place(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``center_columns`` into a tensor of the caller's, which may be ``x``."""
    rows, columns = x.shape
    for tile_c in hl.tile(columns):
        v = x[:, tile_c].to(torch.float32)
        total = torch.sum(v, dim=0)
        out[:, tile_c] = (v - total * (1.0 / rows)).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, cute_region_fission=True)
def running_columns(x: torch.Tensor) -> torch.Tensor:
    """A slice store that is no elementwise function of the slice."""
    rows, columns = x.shape
    out = torch.empty([rows, columns], dtype=x.dtype, device=x.device)
    for tile_c in hl.tile(columns):
        v = x[:, tile_c].to(torch.float32)
        total = torch.sum(v, dim=0)
        out[:, tile_c] = (torch.cumsum(v, dim=0) - total).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, cute_region_fission=True)
def center_columns_beside_a_longer_fill(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``center_columns`` beside a slice store into a tensor twice as long:
    the filled value has no rows, so only the stored tensor says how many
    rows its store sweeps."""
    rows, columns = x.shape
    out = torch.empty([rows, columns], dtype=x.dtype, device=x.device)
    longer = torch.empty([2 * rows, columns], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(columns):
        v = x[:, tile_c].to(torch.float32)
        total = torch.sum(v, dim=0)
        out[:, tile_c] = (v - total * (1.0 / rows)).to(out.dtype)
        longer[:, tile_c] = 0.0
    return out, longer


def _column_count(x: torch.Tensor) -> int:
    return x.shape[1]


@helion.kernel(backend="cute", static_shapes=True, cute_region_fission=True)
def center_columns_of_a_helper(x: torch.Tensor) -> torch.Tensor:
    """``center_columns`` whose tile's extent is a call of the user's."""
    rows, columns = x.shape
    out = torch.empty([rows, columns], dtype=x.dtype, device=x.device)
    for tile_c in hl.tile(_column_count(x)):
        v = x[:, tile_c].to(torch.float32)
        total = torch.sum(v, dim=0)
        out[:, tile_c] = (v - total * (1.0 / rows)).to(out.dtype)
    return out
