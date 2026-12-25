"""Kernels that write whole rows where an index tensor says."""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def write_rows(x: torch.Tensor, out: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """``out[index[i], :width] = x[i]``, where the index is not negative."""
    for rows in hl.tile(x.size(0)):
        at = index[rows]
        keep = (at >= 0)[:, None]
        hl.store(out, [at, slice(0, x.size(1))], x[rows, :], extra_mask=keep)
    return out


@helion.kernel(static_shapes=True)
def write_kept_rows(
    x: torch.Tensor, out: torch.Tensor, index: torch.Tensor, keep: torch.Tensor
) -> torch.Tensor:
    """``write_rows`` of the rows that a tensor of bools keeps."""
    for rows in hl.tile(x.size(0)):
        hl.store(
            out,
            [index[rows], slice(0, x.size(1))],
            x[rows, :],
            extra_mask=keep[rows][:, None],
        )
    return out


COPIES = 16


def copy_masks(
    keep: torch.Tensor, rows: torch.Tensor | slice, computed: object
) -> list[torch.Tensor]:
    """The rows that each of ``COPIES`` copies keeps: a row of ``keep`` of its own, or
    where that differs from the last one."""
    masks = [keep[copy, rows] for copy in range(COPIES)]
    return [mask ^ keep[COPIES, rows] for mask in masks] if computed else masks


def _store_copies(
    out: torch.Tensor, at: torch.Tensor, row: torch.Tensor, masks: list[torch.Tensor]
) -> None:
    for copy, mask in enumerate(masks):
        hl.store(out, [copy, at, slice(None)], row, extra_mask=mask[:, None])


@helion.kernel(static_shapes=True)
def write_copies(
    x: torch.Tensor,
    out: torch.Tensor,
    index: torch.Tensor,
    keep: torch.Tensor,
    computed: hl.constexpr,
) -> torch.Tensor:
    """``out[copy, index[i]] = x[i]`` in each copy whose mask (``copy_masks``) keeps the
    row."""
    for rows in hl.tile(x.size(0)):
        # All of the masks first: a load between two stores parts their loops.
        masks = copy_masks(keep, rows, computed)
        _store_copies(out, index[rows], x[rows, :], masks)
    return out


@helion.kernel(static_shapes=True)
def write_joined_rows(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor, index: torch.Tensor
) -> torch.Tensor:
    """``out[index[i]] = cat(x[i], y[i])``, as a cache of latent keys does."""
    wide, narrow = x.size(1), y.size(1)
    for rows in hl.tile(x.size(0)):
        at = index[rows]
        keep = (at >= 0)[:, None]
        hl.store(out, [at, slice(0, wide)], x[rows, :], extra_mask=keep)
        hl.store(out, [at, slice(wide, wide + narrow)], y[rows, :], extra_mask=keep)
    return out


@helion.kernel(
    static_shapes=True, ignore_warnings=[helion.exc.TensorOperationInWrapper]
)
def write_placed_rows(
    x: torch.Tensor, storage: torch.Tensor, index: torch.Tensor, copy: hl.constexpr
) -> torch.Tensor:
    """``write_rows``, or zeros in place of ``x``, into a copy of ``storage`` that
    starts as many elements into it as ``index`` does into its own storage: the
    trace does not know how many."""
    size = (storage.size(0) // x.size(1) - 1, x.size(1))
    out = storage.clone().as_strided(size, (x.size(1), 1), index.storage_offset())
    for rows in hl.tile(x.size(0)):
        if copy:
            out[index[rows], :] = x[rows, :]
        else:
            out[index[rows], :] = hl.zeros([rows, x.size(1)], dtype=x.dtype)
    return out


@helion.kernel(static_shapes=True)
def write_scaled_rows(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor, index: torch.Tensor
) -> torch.Tensor:
    """``write_joined_rows`` of ``x[i]`` over its sum and of ``y[i]``: two loops
    walk the first row, and one of them adds."""
    wide, narrow = x.size(1), y.size(1)
    for rows in hl.tile(x.size(0)):
        row = x[rows, :]
        hl.store(out, [index[rows], slice(0, wide)], row / row.sum(1, keepdim=True))
        hl.store(out, [index[rows], slice(wide, wide + narrow)], y[rows, :])
    return out


@helion.kernel(static_shapes=True)
def scale_rows(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``x[i] * scale[i]``.  Under ``JAMMED_ROWS`` one loop loads the factors and
    another one scales the rows, and each computes the mask of the rows."""
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        out[rows, :] = x[rows, :] * scale[rows][:, None]
    return out


@helion.kernel(
    static_shapes=True, ignore_warnings=[helion.exc.TensorOperationInWrapper]
)
def scale_placed_rows(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``scale_rows`` into rows that start as many elements into an allocation as
    ``scale`` does into its own storage."""
    storage = torch.empty([x.size(0) * x.size(1) + 1], dtype=x.dtype, device=x.device)
    out = storage.as_strided(x.size(), (x.size(1), 1), scale.storage_offset())
    for rows in hl.tile(x.size(0)):
        out[rows, :] = x[rows, :] * scale[rows][:, None]
    return out


# For 60 rows of 500: four rows per thread, in vectors of sixteen elements, with
# a bound for each of them.
JAMMED_ROWS: dict[str, object] = {
    "block_sizes": [64],
    "num_threads": [16, 16],
    "reduction_loops": [512],
    "cute_lane_unroll": 4,
    "cute_vector_widths": [16, 1],
}


def written(
    parts: tuple[torch.Tensor, ...], out: torch.Tensor, index: torch.Tensor
) -> torch.Tensor:
    """A copy of ``out`` with row ``i`` of the ``parts``, side by side, at ``index[i]``
    where that is a row of it."""
    result, rows = out.clone(), torch.cat(parts, dim=1)
    keep = (index >= 0) & (index < out.size(0))
    result[index[keep], : rows.size(1)] = rows[keep]
    return result
