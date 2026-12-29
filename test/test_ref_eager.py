from __future__ import annotations

import contextlib
import io
from itertools import starmap
import math
import operator
import unittest
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.compile_environment import CompileEnvironment
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import assert_ref_eager_mode
from helion._testing import onlyBackends
import helion.language as hl
from helion.runtime.ref_mode import RefModeContext
from helion.runtime.ref_mode import RefModeTorchFunctionMode


def _broadcast_index_forms(x: torch.Tensor, form: hl.constexpr) -> torch.Tensor:
    """One form of ``hl.load`` / ``hl.store`` whose index is a tile beside two
    index tensors that broadcast against each other, a row vector ``[H, 1]``
    and a column vector ``[1, W]``.  The masked forms address each element's
    upper right neighbour, masked where that is outside ``x``; the unmasked
    ones its mirror image.  ``cartesian`` is the masked load with
    one-dimensional index tensors, which take a dim each."""
    planes, height, width = x.shape
    out = torch.zeros_like(x)
    for tile_p, tile_h, tile_w in hl.tile([planes, height, width]):
        row = tile_h.index - 1
        col = tile_w.index + 1
        inside = (row >= 0)[None, :, None] & (col < width)[None, None, :]
        flip_row = height - 1 - tile_h.index
        flip_col = width - 1 - tile_w.index
        if form == "masked_load":
            out[tile_p, tile_h, tile_w] = hl.load(
                x, [tile_p, row[:, None], col[None, :]], extra_mask=inside
            )
        elif form == "load":
            out[tile_p, tile_h, tile_w] = hl.load(
                x, [tile_p, flip_row[:, None], flip_col[None, :]]
            )
        elif form == "masked_store":
            hl.store(
                out,
                [tile_p, row[:, None], col[None, :]],
                x[tile_p, tile_h, tile_w],
                extra_mask=inside,
            )
        elif form == "store":
            hl.store(
                out,
                [tile_p, flip_row[:, None], flip_col[None, :]],
                x[tile_p, tile_h, tile_w],
            )
        else:
            out[tile_p, tile_h, tile_w] = hl.load(
                x, [tile_p, row, col], extra_mask=inside
            )
    return out


def _broadcast_index_forms_expected(x: torch.Tensor, form: str) -> torch.Tensor:
    if form in ("load", "store"):
        return x.flip(1, 2)
    expected = torch.zeros_like(x)
    if form == "masked_store":
        expected[:, :-1, 1:] = x[:, 1:, :-1]
    else:
        expected[:, 1:, :-1] = x[:, :-1, 1:]
    return expected


def _sliced_index_forms(x: torch.Tensor, form: hl.constexpr) -> torch.Tensor:
    """A slice between two tiles in an unmasked ``hl.load`` or ``hl.store``,
    or between two one-dimensional index tensors in a subscript (each copies
    ``x``); or a masked ``hl.store`` whose value, one row of ``x``,
    broadcasts to the rows it indexes."""
    rows, _, cols = x.shape
    out = torch.zeros_like(x)
    for tile_r, tile_c in hl.tile([rows, cols]):
        if form == "slice_load":
            out[tile_r, :, tile_c] = hl.load(x, [tile_r, slice(None), tile_c])
        elif form == "slice_store":
            hl.store(out, [tile_r, slice(None), tile_c], x[tile_r, :, tile_c])
        elif form == "subscript_load":
            out[tile_r, :, tile_c] = x[tile_r.index, :, tile_c.index]
        elif form == "subscript_store":
            out[tile_r.index, :, tile_c.index] = x[tile_r, :, tile_c]
        else:
            hl.store(
                out,
                [tile_r, 0, tile_c],
                x[0, 0, tile_c][None, :],
                extra_mask=(tile_c.index >= 1)[None, :],
            )
    return out


def _sliced_index_forms_expected(x: torch.Tensor, form: str) -> torch.Tensor:
    if form != "broadcast_value_store":
        return x
    expected = torch.zeros_like(x)
    expected[:, 0, 1:] = x[0, 0, 1:]
    return expected


def _tile_between_forms(x: torch.Tensor, form: hl.constexpr) -> torch.Tensor:
    """A subscript with a tile between two one-dimensional index tensors, as
    a load or as a store; each copies ``x``.  The blocks of two leave last
    tiles of one element."""
    shape = [x.size(0), x.size(1), x.size(2)]
    out = torch.zeros_like(x)
    for tile_p, tile_h, tile_w in hl.tile(shape, block_size=[2, 2, 2]):
        if form == "tile_load":
            out[tile_p, tile_h, tile_w] = x[tile_p.index, tile_h, tile_w.index]
        else:
            out[tile_p.index, tile_h, tile_w.index] = x[tile_p, tile_h, tile_w]
    return out


def _copy_expected(x: torch.Tensor, form: str) -> torch.Tensor:
    return x


def _int64_index_forms(x: torch.Tensor, form: hl.constexpr) -> torch.Tensor:
    """A tile, whose index tensor is int32, beside an int64 index tensor (the
    columns in reverse): in ``hl.load`` and ``hl.store``, unmasked or masked
    to all columns of the tile but its first, and in a subscript."""
    rows, cols = x.shape
    reverse = torch.arange(cols - 1, -1, -1, device=x.device)
    out = torch.zeros_like(x)
    for tile_r, tile_c in hl.tile([rows, cols]):
        col = reverse[tile_c]
        keep = (tile_c.index >= 1)[None, :]
        if form == "load":
            out[tile_r, tile_c] = hl.load(x, [tile_r, col])
        elif form == "masked_load":
            out[tile_r, tile_c] = hl.load(x, [tile_r, col], extra_mask=keep)
        elif form == "store":
            hl.store(out, [tile_r, col], x[tile_r, tile_c])
        elif form == "masked_store":
            hl.store(out, [tile_r, col], x[tile_r, tile_c], extra_mask=keep)
        elif form == "subscript_load":
            out[tile_r, tile_c] = x[tile_r.index, col]
        else:
            out[tile_r.index, col] = x[tile_r, tile_c]
    return out


def _int64_index_forms_expected(x: torch.Tensor, form: str) -> torch.Tensor:
    expected = x.flip(1)
    if form == "masked_load":
        expected[:, 0] = 0
    elif form == "masked_store":
        expected[:, -1] = 0
    return expected


def _empty_source_load_forms(
    a: torch.Tensor, rows: int, form: hl.constexpr
) -> torch.Tensor:
    """A masked ``hl.load`` from ``a``, which has no rows, at rows past its
    end, which the mask leaves out: every element reads as zero.  The rows
    and the columns are one-dimensional index tensors (``cartesian``) or a
    column and a row vector that broadcast (``broadcast``)."""
    cols = a.size(1)
    out = torch.full([rows, cols], -1.0, device=a.device)
    for tile_r, tile_c in hl.tile([rows, cols]):
        row = tile_r.index
        keep = (row < a.size(0))[:, None]
        if form == "cartesian":
            out[tile_r, tile_c] = hl.load(a, [row, tile_c], extra_mask=keep)
        else:
            out[tile_r, tile_c] = hl.load(
                a, [row[:, None], tile_c.index[None, :]], extra_mask=keep
            )
    return out


def _empty_source_integer_load(
    a: torch.Tensor, rows: int, cols: int, form: hl.constexpr
) -> torch.Tensor:
    """A masked ``hl.load`` from ``a``, whose leading dim is empty, at the
    integer 0 there, which the mask leaves out everywhere: every element
    reads as zero.  ``a`` is 2-D, indexed by one index tensor besides
    (``cartesian``), or 3-D, by a column and a row vector that broadcast
    (``broadcast``)."""
    out = torch.full([rows, cols], -1.0, device=a.device)
    for tile_r, tile_c in hl.tile([rows, cols]):
        row = tile_r.index
        col = tile_c.index
        if form == "cartesian":
            out[tile_r, tile_c] = hl.load(a, [0, col], extra_mask=(col < 0))[
                None, :
            ].expand(row.size(0), col.size(0))
        else:
            none = (row < 0)[:, None] & (col < 0)[None, :]
            out[tile_r, tile_c] = hl.load(
                a, [0, row[:, None], col[None, :]], extra_mask=none
            )
    return out


def _host_index_forms(x: torch.Tensor, form: hl.constexpr) -> torch.Tensor:
    """A subscript in host code, outside the device loop, which only copies
    the result: one index tensor (the rows in reverse); two, which PyTorch
    pairs (with every other column), before the loop or after it; two around
    a slice; negative indices, which wrap; rows past the end, which raise;
    as a load or as a store."""
    rows, cols = x.shape
    back = torch.arange(rows - 1, -1, -1, device=x.device)
    even = torch.arange(0, 2 * rows, 2, device=x.device)
    wrapped_back = torch.arange(-1, -rows - 1, -1, device=x.device)
    wrapped_even = torch.arange(-cols, 2 * rows - cols, 2, device=x.device)
    past_the_end = torch.arange(rows, 0, -1, device=x.device)
    if form == "one":
        host = x[back, :]
    elif form == "two":
        host = x[back, even]
    elif form == "two_around_slice":
        host = x.reshape(rows, 1, cols)[back, :, even]
    elif form == "negative":
        host = x[wrapped_back, wrapped_even]
    elif form == "past_the_end":
        host = x[past_the_end, :]
    elif form == "store_two":
        host = torch.zeros_like(x)
        host[back, even] = 1.0
    elif form == "store_negative":
        host = torch.zeros_like(x)
        host[wrapped_back, wrapped_even] = 1.0
    elif form == "store_past_the_end":
        host = torch.zeros_like(x)
        host[past_the_end, :] = 1.0
    else:
        host = x
    flat = host.reshape(-1)
    out = torch.empty_like(flat)
    for tile in hl.tile(flat.size(0)):
        out[tile] = flat[tile]
    if form == "two_after_loop":
        return out.reshape(rows, cols)[back, even]
    return out


def _out_of_range_store_forms(
    out: torch.Tensor, x: torch.Tensor, idx: torch.Tensor, form: hl.constexpr
) -> torch.Tensor:
    """A store in a device loop through an index tensor with elements out of
    range, beside a tile: of a tensor or a scalar, as a subscript (with the
    tile, with its index tensor or behind a ``None``) or as ``hl.store``."""
    for tile_r, tile_c in hl.tile([out.size(0), idx.size(0)]):
        col = idx[tile_c]
        if form == "subscript":
            out[tile_r, col] = x[tile_r, tile_c]
        elif form == "new_axis":
            out[None, tile_r, col] = x[None, tile_r, tile_c]
        elif form == "subscript_scalar":
            out[tile_r, col] = 1.5
        elif form == "cartesian":
            out[tile_r.index, col] = x[tile_r, tile_c]
        elif form == "store":
            hl.store(out, [tile_r, col], x[tile_r, tile_c])
        else:
            hl.store(out, [tile_r, col], 1.5)
    return out


def _zero_dim_index_without_a_dim_forms(
    x: torch.Tensor,
    v: torch.Tensor,
    s: torch.Tensor,
    form: hl.constexpr,
    access: hl.constexpr,
) -> torch.Tensor:
    """``hl.load`` and ``hl.store``, with and without a mask, through a 0-d
    index tensor that stands behind a tile (a column of ``x``), beside a
    slice (a plane) or beside a ``None`` (a row).  ``s`` is the 0-d index, or
    has one dim and the body loads its element.  ``v`` has the shape of the
    indexed elements: the stores write it, the masks are ``v > 0``.  The
    loads return what they read, the stores ``x``."""
    out = torch.zeros_like(v)
    if form == "behind a tile":
        for tile in hl.tile(x.size(0)):
            col = s[0] if s.ndim else s
            if access == "load":
                out[tile] = hl.load(x, [tile, col])
            elif access == "masked_load":
                out[tile] = hl.load(x, [tile, col], extra_mask=v[tile] > 0)
            elif access == "store":
                hl.store(x, [tile, col], v[tile])
            else:
                hl.store(x, [tile, col], v[tile], extra_mask=v[tile] > 0)
    elif form == "beside a slice":
        for tile in hl.tile(x.size(0)):
            plane = s[0] if s.ndim else s
            if access == "load":
                out[tile, :] = hl.load(x, [tile, plane, slice(None)])
            elif access == "masked_load":
                out[tile, :] = hl.load(
                    x, [tile, plane, slice(None)], extra_mask=v[tile, :] > 0
                )
            elif access == "store":
                hl.store(x, [tile, plane, slice(None)], v[tile, :])
            else:
                hl.store(
                    x, [tile, plane, slice(None)], v[tile, :], extra_mask=v[tile, :] > 0
                )
    else:
        for tile in hl.tile(x.size(1)):
            row = s[0] if s.ndim else s
            if access == "load":
                out[:, tile] = hl.load(x, [row, None, tile])
            elif access == "masked_load":
                out[:, tile] = hl.load(x, [row, None, tile], extra_mask=v[:, tile] > 0)
            elif access == "store":
                hl.store(x, [row, None, tile], v[:, tile])
            else:
                hl.store(x, [row, None, tile], v[:, tile], extra_mask=v[:, tile] > 0)
    return out if access.endswith("load") else x


def _stores_under_a_mask_with_a_leading_dim(
    x: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``hl.store`` along one tile and along two, each under a mask that has
    a dim of one element ahead of the stored elements' dims."""
    out = torch.zeros_like(x)
    out2 = torch.zeros_like(w)
    for tile in hl.tile(x.size(0)):
        hl.store(out, [tile], x[tile], extra_mask=(x[tile] > 0)[None, :])
    for tile_m, tile_n in hl.tile(w.size()):
        mask = (w[tile_m, tile_n] > 0)[None, :, :]
        hl.store(out2, [tile_m, tile_n], w[tile_m, tile_n], extra_mask=mask)
    return out, out2


def _new_axis_index_forms(x: torch.Tensor, form: hl.constexpr) -> torch.Tensor:
    """A ``None`` (ahead of index tensors, between them, behind them, two of
    them) or an ``...``, so that the index tensors are not at the positions
    of the dims they index or have something between them: in a
    subscript, in ``hl.load`` and ``hl.store`` (the masked ones leave out
    column 0) and in the atomics, whose ``atomic_max_between`` has only the
    slice between its index tensors.  ``integer_load`` copies plane 0 of the
    middle dim and the two maxima the elements above zero; every other form
    copies all of ``x``."""
    rows, _, cols = x.shape
    out = torch.zeros_like(x)
    for tile_r, tile_c in hl.tile([rows, cols]):
        keep = (tile_c.index >= 1)[None, None, None, :]
        if form == "load_first":
            out[None, tile_r, :, tile_c] = x[None, tile_r.index, :, tile_c.index]
        elif form == "load_between":
            out[tile_r, None, :, tile_c] = x[tile_r.index, None, :, tile_c.index]
        elif form == "store_first":
            out[None, tile_r.index, :, tile_c.index] = x[None, tile_r, :, tile_c]
        elif form == "store_between":
            out[tile_r.index, None, :, tile_c.index] = x[tile_r, None, :, tile_c]
        elif form == "load_last":
            out[tile_r, :, tile_c, None] = x[tile_r.index, :, tile_c.index, None]
        elif form == "store_two":
            out[None, tile_r.index, None, :, tile_c.index] = x[
                None, tile_r, None, :, tile_c
            ]
        elif form == "ellipsis_load":
            out[:, :, tile_c] = x[..., tile_c.index]
        elif form == "ellipsis_store":
            out[..., tile_c.index] = x[:, :, tile_c]
        elif form == "integer_load":
            out[None, tile_r, 0, tile_c] = x[None, tile_r.index, 0, tile_c]
        elif form == "hl_load":
            out[None, tile_r, :, tile_c] = hl.load(
                x, [None, tile_r, slice(None), tile_c.index]
            )
        elif form == "masked_load":
            out[None, tile_r, :, tile_c] = hl.load(
                x, [None, tile_r, slice(None), tile_c], extra_mask=keep
            )
        elif form == "masked_store":
            hl.store(
                out,
                [None, tile_r, slice(None), tile_c],
                x[None, tile_r, :, tile_c],
                extra_mask=keep,
            )
        elif form == "atomic_add":
            hl.atomic_add(
                out,
                [None, tile_r.index, slice(None), tile_c.index],
                x[None, tile_r, :, tile_c],
            )
        elif form == "atomic_max":
            hl.atomic_max(
                out,
                [None, tile_r.index, slice(None), tile_c.index],
                x[None, tile_r, :, tile_c],
            )
        elif form == "atomic_max_between":
            hl.atomic_max(
                out,
                [tile_r.index, slice(None), tile_c.index],
                x[tile_r, :, tile_c],
            )
        else:
            hl.atomic_cas(
                out,
                [tile_r.index, None, slice(None), tile_c.index],
                0.0,
                x[tile_r, None, :, tile_c],
            )
    return out


def _new_axis_index_forms_expected(x: torch.Tensor, form: str) -> torch.Tensor:
    if form == "integer_load":
        expected = torch.zeros_like(x)
        expected[:, 0] = x[:, 0]
        return expected
    if form.startswith("atomic_max"):
        return x.clamp_min(0)
    expected = x.clone()
    if form.startswith("masked"):
        expected[:, :, 0] = 0
    return expected


def _store_of_too_few_dims_through_none(
    out: torch.Tensor, x: torch.Tensor, form: hl.constexpr
) -> torch.Tensor:
    """A value of rows x 3 stored where the index's ``None`` asks for rows x
    1 x 3 or rows x 3 x 1, and the value of the right shape."""
    for tile in hl.tile(out.size(0)):
        if form == "subscript, None in the middle":
            out[tile.index, None, :] = x[tile, :]
        elif form == "subscript, None at the end":
            out[tile.index, :, None] = x[tile, :]
        elif form == "hl.store, None in the middle":
            hl.store(out, [tile.index, None, slice(None)], x[tile, :])
        elif form == "hl.store through a tile":
            hl.store(out, [tile, None, slice(None)], x[tile, :])
        else:
            out[tile.index, None, :] = x[tile, :][:, None, :]
    return out


def _host_index_forms_expected(x: torch.Tensor, form: str) -> torch.Tensor:
    pairs = [(x.size(0) - 1 - i, 2 * i) for i in range(x.size(0))]
    if form == "one":
        return x.flip(0).reshape(-1)
    if form.startswith("store"):
        expected = torch.zeros_like(x)
        for row, col in pairs:
            expected[row, col] = 1.0
        return expected.reshape(-1)
    return torch.stack([x[row, col] for row, col in pairs])


# A kernel function, its expected result, its forms and its shapes.  For the
# first three kernels a layout that does not follow compiled code can still
# broadcast at the first shape, to other elements (as many planes as rows; a
# slice as long as a tile); at the second it cannot.  For the last kernel the
# dim at an index tensor's position is shorter than the dim it indexes at one
# of the first two shapes, where a bound taken from it would clamp elements;
# at the third every index tensor has one element, and keeps its dim.
_INDEX_FORM_CASES = (
    (
        _broadcast_index_forms,
        _broadcast_index_forms_expected,
        ("masked_load", "load", "masked_store", "store", "cartesian"),
        ((3, 3, 5), (2, 3, 5)),
    ),
    (
        _sliced_index_forms,
        _sliced_index_forms_expected,
        (
            "slice_load",
            "slice_store",
            "subscript_load",
            "subscript_store",
            "broadcast_value_store",
        ),
        ((2, 4, 4), (2, 3, 4)),
    ),
    (
        _tile_between_forms,
        _copy_expected,
        ("tile_load", "tile_store"),
        ((3, 3, 5), (2, 3, 5)),
    ),
    (
        _int64_index_forms,
        _int64_index_forms_expected,
        (
            "load",
            "masked_load",
            "store",
            "masked_store",
            "subscript_load",
            "subscript_store",
        ),
        ((3, 4), (2, 5)),
    ),
    (
        _host_index_forms,
        _host_index_forms_expected,
        (
            "one",
            "two",
            "two_around_slice",
            "negative",
            "store_two",
            "store_negative",
            "two_after_loop",
        ),
        ((3, 5), (2, 4)),
    ),
    (
        _new_axis_index_forms,
        _new_axis_index_forms_expected,
        (
            "load_first",
            "load_between",
            "store_first",
            "store_between",
            "load_last",
            "store_two",
            "ellipsis_load",
            "ellipsis_store",
            "integer_load",
            "hl_load",
            "masked_load",
            "masked_store",
            "atomic_add",
            "atomic_max",
            "atomic_max_between",
            "atomic_cas",
        ),
        ((5, 3, 2), (2, 3, 5), (1, 3, 1)),
    ),
)


# The atomics by name, and what each leaves in an element that held ``old``.
# The compare-and-swap expects 7, the value the tests' targets start with.
_ATOMICS = {
    "add": hl.atomic_add,
    "max": hl.atomic_max,
    "min": hl.atomic_min,
    "and": hl.atomic_and,
    "or": hl.atomic_or,
    "xor": hl.atomic_xor,
    "xchg": hl.atomic_xchg,
    "cas": lambda target, index, value: hl.atomic_cas(target, index, 7, value),
}
_ATOMIC_UPDATES = {
    "add": operator.add,
    "max": max,
    "min": min,
    "and": operator.and_,
    "or": operator.or_,
    "xor": operator.xor,
    "xchg": lambda old, value: value,
    "cas": lambda old, value: value if old == 7 else old,
}
# The ones that take a float target
_FLOAT_ATOMICS = ("add", "max", "min", "xchg", "cas")


def _atomic_gather(
    out: torch.Tensor, cells: torch.Tensor, x: torch.Tensor, op: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor]:
    old = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        old[tile] = _ATOMICS[op](out, [cells[tile]], x[tile])
    return out, old


def _atomic_at_tiles(
    out: torch.Tensor, x: torch.Tensor, op: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor]:
    old = torch.empty_like(x)
    for tile_r, tile_c in hl.tile([x.size(0), x.size(1)]):
        old[tile_r, tile_c] = _ATOMICS[op](out, [tile_r, tile_c], x[tile_r, tile_c])
    return out, old


def _atomic_at_a_tile_and_a_slice(
    out: torch.Tensor, x: torch.Tensor, op: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor]:
    old = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        old[tile, :] = _ATOMICS[op](out, [tile, slice(None)], x[tile, :])
    return out, old


def _atomic_pair(
    out: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    x: torch.Tensor,
    op: hl.constexpr,
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([x.size(0), x.size(1)], block_size=[4, 4]):
        _ATOMICS[op](out, [rows[tile_r], cols[tile_c]], x[tile_r, tile_c])
    return out


def _atomic_new_axis(
    out: torch.Tensor, x: torch.Tensor, form: hl.constexpr, op: hl.constexpr
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        if form == "index_last":
            _ATOMICS[op](out, [tile.index, None], x[tile][:, None])
        elif form == "index_first":
            _ATOMICS[op](out, [None, tile.index], x[tile][None, :])
        else:
            _ATOMICS[op](out, [tile.index], x[tile][None, :])
    return out


def _atomic_cas_expected(
    out: torch.Tensor, expected: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        hl.atomic_cas(out, [tile], expected[tile], x[tile])
    return out


def _atomic_at_element(
    out: torch.Tensor, cells: torch.Tensor, x: torch.Tensor, op: hl.constexpr
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        _ATOMICS[op](out, [cells[0]], x[tile].sum())
    return out


def _atomic_at_a_float_column(out: torch.Tensor, op: hl.constexpr) -> torch.Tensor:
    """An atomic whose index holds a float number."""
    for tile in hl.tile(out.size(0)):
        _ATOMICS[op](out, [tile.index, 1.5], 5)
    return out


def _bool_beside_two_index_tensors(
    out: torch.Tensor, flag: hl.constexpr, form: hl.constexpr, op: hl.constexpr
) -> torch.Tensor:
    """A subscript load or a subscript store through the indexes of two
    tiles and a Python bool in front of them, between them or behind them."""
    for tile_r, tile_c in hl.tile([out.size(0), out.size(1)]):
        rows, cols = tile_r.index, tile_c.index
        index = {
            "front": (flag, rows, cols),
            "between": (rows, flag, cols),
            "behind": (rows, cols, flag),
        }[form]
        if op == "load":
            out[tile_r, tile_c] = out[index].sum()
        else:
            out[index] = 5
    return out


def _bool_beside_one_index_tensor(
    out: torch.Tensor,
    flag: hl.constexpr,
    zero_dim: hl.constexpr,
    form: hl.constexpr,
    op: hl.constexpr,
) -> torch.Tensor:
    """A subscript load or a subscript store through a bool entry (a Python
    bool, or a zero-dimensional bool tensor) and one index tensor: on a 2-D
    target the second tile's index behind the first tile and the bool, on a
    1-D target the tile's index behind the bool or in front of it."""
    entry = torch.tensor(flag) if zero_dim else flag
    if form == "behind a tile":
        for tile_r, tile_c in hl.tile([out.size(0), out.size(1)]):
            index = (tile_r, entry, tile_c.index)
            if op == "load":
                out[tile_r, tile_c] = out[index].sum()
            else:
                out[index] = 5
        return out
    for tile in hl.tile(out.size(0)):
        if form == "behind the bool":
            index = (entry, tile.index)
        else:
            index = (tile.index, entry)
        if op == "load":
            out[tile] = out[index].sum()
        else:
            out[index] = 5
    return out


def _atomic_tile_sized_value(
    out: torch.Tensor, cells: torch.Tensor, form: hl.constexpr, op: hl.constexpr
) -> torch.Tensor:
    if form == "columns":
        for tile_m, tile_n in hl.tile([out.size(0), out.size(1)], block_size=[4, 4]):
            value = torch.full([tile_n], 3, dtype=out.dtype)
            _ATOMICS[op](out, [tile_m, tile_n], value)
        return out
    for tile in hl.tile(out.size(-1), block_size=4):
        if form == "tile":
            _ATOMICS[op](out, [tile], torch.full([tile], 3, dtype=out.dtype))
        elif form == "beside":
            value = torch.full([cells.size(0), tile], 3, dtype=out.dtype)
            _ATOMICS[op](out, [cells, tile], value)
        else:
            _ATOMICS[op](out, [cells, tile], torch.full([tile], 3, dtype=out.dtype))
    return out


def _atomic_mismatched_value(
    out: torch.Tensor,
    column: torch.Tensor,
    cells: torch.Tensor,
    x: torch.Tensor,
    wide: torch.Tensor,
    form: hl.constexpr,
    op: hl.constexpr,
) -> torch.Tensor:
    if form == "new_axis":
        for tile in hl.tile(x.size(0)):
            _ATOMICS[op](out, [tile.index, None], x[tile])
    elif form == "one_lane":
        for tile in hl.tile(x.size(0)):
            _ATOMICS[op](out, [cells[0:1]], x[tile])
    else:
        for tile_m, tile_n in hl.tile([column.size(0), column.size(1)]):
            if form == "lower_rank":
                _ATOMICS[op](column, [tile_m, tile_n], x[tile_m])
            else:
                _ATOMICS[op](column, [tile_m, tile_n], wide[tile_m, :])
    return out


def _atomic_cas_expected_at(
    out: torch.Tensor, cells: torch.Tensor, expected: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        hl.atomic_cas(out, [cells[tile]], expected[tile], x[tile])
    return out


def _atomic_rows(
    out: torch.Tensor, cells: torch.Tensor, x: torch.Tensor, op: hl.constexpr
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        _ATOMICS[op](out, [cells[tile]], x[tile, :])
    return out


def _load_through_none_between_index_tensors(
    out: torch.Tensor,
    x: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    form: hl.constexpr,
) -> torch.Tensor:
    """A subscript load through a ``None`` between two index tensors that
    are not both one-dimensional."""
    if form == "two Nones":
        for tile_r, tile_c in hl.tile([out.size(1), out.size(3)]):
            r = tile_r.index[:, None]
            c = tile_c.index[None, :]
            out[:, tile_r, :, tile_c] = x[None, r, None, c]
        return out
    for tile_r, tile_c in hl.tile([out.size(0), out.size(2)], block_size=[4, 4]):
        if form == "between":
            r = tile_r.index[:, None]
            out[tile_r, :, tile_c] = x[r, None, tile_c.index[None, :]]
        elif form == "other way":
            r = tile_r.index[None, :]
            out[tile_r, :, tile_c] = x[r, None, tile_c.index[:, None]]
        else:
            out[tile_r, :, tile_c] = x[rows[tile_r][:, None], None, cols[tile_c]]
    return out


def _store_through_none_between_index_tensors(
    out: torch.Tensor, form: hl.constexpr
) -> torch.Tensor:
    """A subscript store of a number through a ``None`` between two index
    tensors that are not both one-dimensional."""
    for tile_r, tile_c in hl.tile([out.size(0), out.size(1)], block_size=[2, 2]):
        if form == "two columns":
            out[tile_r.index[:, None], None, tile_c.index[:, None]] = 1
        elif form == "two rows":
            out[tile_r.index[None, :], None, tile_c.index[None, :]] = 1
        else:
            out[tile_r.index[:, None], None, tile_c.index[None, :]] = 1
    return out


def _index_tensor_past_the_last_dim(
    out: torch.Tensor, x: torch.Tensor, rows: torch.Tensor, form: hl.constexpr
) -> torch.Tensor:
    """A subscript whose last index tensor stands at a position past the
    tensor's last dim, behind an ``...`` that stands for no dim or behind a
    ``None`` in front of a zero-dimensional index tensor."""
    if form == "a load through an ... between two columns":
        for tile_r, tile_c in hl.tile([x.size(0), x.size(1)]):
            r = tile_r.index[:, None]
            out[tile_r, tile_c] = x[r, ..., tile_c.index[:, None]]
    elif form == "a store through an ... between a 1-D tensor and a row":
        for tile_r, tile_c in hl.tile([out.size(0), out.size(1)]):
            out[tile_r.index, ..., tile_c.index[None, :]] = 5
    elif form == "a load behind None and a zero-dimensional index tensor":
        for tile_r, tile_c in hl.tile([x.size(1), x.size(2)]):
            out[:, tile_r, tile_c] = x[None, rows[0], tile_r.index, tile_c.index]
    elif form == "a store behind None and a zero-dimensional index tensor":
        for tile_r, tile_c in hl.tile([out.size(1), out.size(2)]):
            out[None, rows[0], tile_r.index, tile_c.index] = 5
    elif form == "a load through an ... between a column and a row":
        for tile_r, tile_c in hl.tile([x.size(0), x.size(1)]):
            r = tile_r.index[:, None]
            out[tile_r, tile_c] = x[r, ..., tile_c.index[None, :]]
    elif form == "a number through an ... between a column and a row":
        for tile_r, tile_c in hl.tile([out.size(0), out.size(1)]):
            out[tile_r.index[:, None], ..., tile_c.index[None, :]] = 5
    elif form == "a number in blocks of one element":
        for tile_r, tile_c in hl.tile([out.size(0), out.size(1)], block_size=[1, 1]):
            out[tile_r.index, ..., tile_c.index[None, :]] = 5
    else:
        # One-dimensional index tensors are laid out as their product.
        for tile_r, tile_c in hl.tile([x.size(0), x.size(1)]):
            out[tile_r, tile_c] = x[tile_r.index, ..., tile_c.index]
    return out


def _load_through_none_beside_a_zero_dim_index_tensor(
    out: torch.Tensor, x: torch.Tensor, rows: torch.Tensor, form: hl.constexpr
) -> torch.Tensor:
    """A subscript load through a ``None`` between a zero-dimensional index
    tensor and one of two dims."""
    if form == "first":
        for tile_c in hl.tile(out.size(1)):
            out[:, tile_c] = x[rows[0], None, tile_c.index[None, :]]
    else:
        for tile_r in hl.tile(out.size(0)):
            out[tile_r, :] = x[tile_r.index[None, :], None, rows[1]]
    return out


def _through_none_behind_a_zero_dim_index_tensor(
    out: torch.Tensor, x: torch.Tensor, rows: torch.Tensor, form: hl.constexpr
) -> torch.Tensor:
    """A zero-dimensional index tensor, a ``None`` and two more index
    tensors: compiled code keeps the two apart, each with its own dim."""
    for tile_r, tile_c in hl.tile([x.size(1), x.size(2)]):
        if form == "load, two columns":
            columns = tile_c.index[:, None]
            out[:, tile_r, tile_c] = x[rows[0], None, tile_r.index[:, None], columns]
        elif form == "load, one-dimensional":
            out[:, tile_r, tile_c] = x[rows[0], None, tile_r.index, tile_c.index]
        elif form == "store, one-dimensional":
            out[rows[0], None, tile_r.index, tile_c.index] = 1
        elif form == "hl.store, None in front":
            hl.store(out, [None, rows[0], tile_r.index, tile_c.index], 1)
        else:
            hl.atomic_add(out, [rows[0], None, tile_r.index, tile_c.index], 1)
    return out


def _atomics_through_index_tensors_of_one_element(
    out: torch.Tensor, rows: torch.Tensor, form: hl.constexpr
) -> torch.Tensor:
    """An atomic through a zero-dimensional index tensor, a ``None`` and two
    more index tensors, in tiles of one element: one lane each."""
    for tile_r, tile_c in hl.tile([out.size(1), out.size(2)], block_size=[1, 1]):
        row = rows[0]
        column = tile_r.index[:, None]
        if form == "max, None between":
            hl.atomic_max(out, [row, None, column, tile_c.index[None, :]], 1)
        elif form == "max, None behind":
            hl.atomic_max(out, [row, tile_r.index, tile_c.index, None], 1)
        elif form == "max, None in front":
            hl.atomic_max(out, [None, row, tile_r.index, tile_c.index], 1)
        elif form == "cas, None between":
            hl.atomic_cas(out, [row, None, column, tile_c.index[None, :]], 0, 1)
        else:
            hl.atomic_add(out, [row, None, column, tile_c.index[None, :]], 1)
    return out


def _through_index_tensors_apart_beside_a_zero_dim_one(
    out: torch.Tensor, rows: torch.Tensor, form: hl.constexpr
) -> torch.Tensor:
    """A ``None``, a zero-dimensional index tensor, a slice or an integer,
    and two one-dimensional index tensors, which the slice and the integer
    keep apart from the zero-dimensional one."""
    for tile_r, tile_c in hl.tile([out.size(2), out.size(3)]):
        index = [None, rows[0], slice(None), tile_r.index, tile_c.index]
        if form == "atomic, a slice":
            hl.atomic_add(out, index, 1)
        elif form == "hl.store, a slice":
            hl.store(out, index, 1)
        else:
            hl.atomic_add(out, [None, rows[0], 1, tile_r.index, tile_c.index], 1)
    return out


def _through_none_with_dims_behind_the_index(
    out: torch.Tensor, x: torch.Tensor, rows: torch.Tensor, form: hl.constexpr
) -> torch.Tensor:
    """A ``None`` between index tensors in an index that leaves a dim of
    the tensor behind it: no index tensor stands past the last dim."""
    if form == "load, tiles of one":
        blocks = [1, 1]
        for tile_r, tile_c in hl.tile([out.size(0), out.size(2)], block_size=blocks):
            r = tile_r.index[:, None]
            out[tile_r, :, tile_c, :] = x[r, None, tile_c.index[None, :]]
        return out
    for tile_r, tile_c in hl.tile([out.size(0), out.size(1)]):
        if form == "store of a number, the 0-d tensor last":
            r = tile_r.index[:, None]
            out[r, tile_c.index[None, :], None, rows[0]] = 1
        elif form == "store of a tensor of no dim":
            r = tile_r.index[:, None]
            out[r, None, tile_c.index[None, :]] = rows[0] + 4
        else:
            value = x[:, tile_r, tile_c, :]
            out[rows[0], None, tile_r.index, tile_c.index[:, None]] = value
    return out


def _store_of_a_tile_sized_value_through_none(out: torch.Tensor) -> torch.Tensor:
    """A subscript store of a tensor that a tile sizes, through a ``None``
    between two index tensors of one element and that tile behind them."""
    for tile_r, tile_c in hl.tile([out.size(0), out.size(1)], block_size=[1, 1]):
        for tile_t in hl.tile(out.size(2), block_size=4):
            value = torch.full([1, 1, 1, tile_t], 7, dtype=out.dtype)
            r = tile_r.index[:, None]
            out[r, None, tile_c.index[:, None], tile_t] = value
    return out


def _store_through_none_and_a_gathered_index(
    out: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor, form: hl.constexpr
) -> torch.Tensor:
    """A subscript store of a tensor of no dim through a ``None`` between
    two columns, one of a tile's index and one gathered from ``cols``."""
    if form == "a slice in front":
        for tile_r, tile_c in hl.tile([out.size(1), cols.size(0)]):
            r = tile_r.index[:, None]
            out[:, r, None, cols[tile_c][:, None]] = rows[0] + 4
    else:
        for tile_r, tile_c in hl.tile([out.size(0), cols.size(0)]):
            r = (tile_r.index + 1)[:, None]
            out[r, None, cols[tile_c][:, None]] = rows[0] + 4
    return out


def _store_through_a_tile_beside_a_column(
    out: torch.Tensor, rows: torch.Tensor, x: torch.Tensor, form: hl.constexpr
) -> torch.Tensor:
    """A tensor stored through a tile between a column and a zero-dimensional
    index tensor: a constant, and a value that varies along the column."""
    for tile_r, tile_m in hl.tile([out.size(0), out.size(1)]):
        if form == "a constant":
            value = torch.full([tile_r, tile_m], 5, dtype=out.dtype)
            out[tile_r.index[:, None], tile_m, rows[0]] = value
        else:
            out[tile_r.index[:, None], tile_m, rows[0]] = x[tile_r, tile_m] + 0
    return out


def _store_of_a_number_through_none_and_a_gathered_index(
    out: torch.Tensor, cols: torch.Tensor
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([out.size(1), cols.size(0)]):
        out[:, tile_r.index[:, None], None, cols[tile_c][:, None]] = 7
    return out


def _atomics_beside_an_index_tensor_of_one_element(
    out: torch.Tensor, x: torch.Tensor, one: torch.Tensor, form: hl.constexpr
) -> torch.Tensor:
    """An atomic through an index tensor of one element and two dims that
    the shared reference lays out: between two ranges, and as a column
    beside a tile, in tiles of one element."""
    if form == "between two ranges":
        for _ in hl.grid(1):
            r = hl.arange(2)
            hl.atomic_max(out, [r, one, r], 5)
        return out
    for tile_m, tile_r in hl.tile([out.size(0), out.size(1)], block_size=[2, 1]):
        column = tile_r.index[:, None]
        hl.atomic_max(out, [tile_m, column], x[tile_m, column])
    return out


def _atomic_xor_of_repeated_rows_through_none(
    out: torch.Tensor, old: torch.Tensor, r: torch.Tensor, c: torch.Tensor
) -> torch.Tensor:
    """``hl.atomic_xor`` through a column, a ``None`` and a row; ``old``
    takes the values that the lanes replaced."""
    for _ in hl.grid(1):
        old[:, :, :] = hl.atomic_xor(out, [r, None, c, 0], 1)
    return out


def _through_a_mask_beside_two_index_tensors(
    out: torch.Tensor,
    got: torch.Tensor,
    mask: torch.Tensor,
    r: torch.Tensor,
    c: torch.Tensor,
    form: hl.constexpr,
) -> torch.Tensor:
    """A subscript store and a subscript load through a mask and two 1-D
    index tensors; ``got`` takes the loaded elements."""
    for _ in hl.grid(1):
        if form == "store":
            out[mask, r, c] = 5
        else:
            got[:] = out[mask, r, c]
    return out


def _atomic_xchg_through_a_gathered_row(
    out: torch.Tensor, old: torch.Tensor, r: torch.Tensor, cols: torch.Tensor
) -> torch.Tensor:
    """``hl.atomic_xchg`` through a column, a ``None`` and a gathered row;
    ``old`` takes the values that the lanes return."""
    for _ in hl.grid(1):
        old[:, :, :] = hl.atomic_xchg(out, [r, None, cols, 0], 5)
    return out


@onlyBackends(["triton", "cute"])
class TestRefEagerMisc(TestCase):
    @pytest.mark.cpu_only
    def test_narrow_integer_indices_are_offsets(self) -> None:
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def access(x: torch.Tensor, offsets: torch.Tensor) -> tuple[torch.Tensor, ...]:
            read = torch.zeros_like(x)
            written = torch.zeros_like(x)
            masked = torch.zeros_like(x)
            loaded = torch.zeros_like(x)
            added = torch.zeros_like(x)
            for tile in hl.tile(x.size(0), block_size=8):
                idx = offsets[tile]
                read[tile] = x[idx]
                written[idx] = x[tile]
                keep = tile.index % 2 == 0
                values = hl.load(x, [idx], extra_mask=keep)
                loaded[tile] = values
                hl.store(masked, [idx], values + 1, extra_mask=keep)
                hl.atomic_add(added, [idx], x[tile])
            return read, written, loaded, masked, added

        x = torch.arange(13, dtype=torch.int32) + 5
        reverse = x.flip(0)
        loaded = torch.zeros_like(x)
        loaded[::2] = reverse[::2]
        masked = torch.zeros_like(x)
        masked[::2] = x[::2] + 1
        for dtype in (
            torch.int8,
            torch.uint8,
            torch.int16,
            torch.uint16,
            torch.uint32,
            torch.uint64,
        ):
            with self.subTest(dtype=dtype):
                offsets = torch.arange(12, -1, -1).to(dtype)
                torch.testing.assert_close(
                    access(x, offsets), (reverse, reverse, loaded, masked, reverse)
                )

    @pytest.mark.cpu_only
    def test_narrow_scalar_index_and_mixed_dtypes(self) -> None:
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(
            x: torch.Tensor, col: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            result = torch.zeros_like(x)
            row = torch.zeros_like(x[0])
            for tile in hl.tile(x.size(0), block_size=4):
                idx = tile.index.to(torch.uint8)
                result[idx, col] = hl.load(x, [idx, col])
                hl.store(row, [tile], hl.load(x, [tile, col[0]]))
            return result, row

        x = torch.arange(16).reshape(4, 4)
        col = torch.tensor([2, 1, 3, 0], dtype=torch.int16)
        torch.testing.assert_close(read(x, col), (x, x[:, 2]))

    @pytest.mark.cpu_only
    def test_scalar_beside_masked_index_vector_takes_no_axis(self) -> None:
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x, rows, cols):
            result = torch.zeros_like(x)
            sums = torch.zeros(1, dtype=x.dtype)
            for tile in hl.tile(4, block_size=4):
                idx = rows[tile]
                mask = tile.index >= 0
                values = hl.load(x, [idx, cols[0]], extra_mask=mask)
                sums[0] = values.sum()
                hl.store(result, [idx, cols[0]], values, extra_mask=mask)
            return sums, result

        x = torch.arange(8.0).reshape(4, 2)
        expected = torch.zeros_like(x)
        expected[:, 1] = x[:, 1]
        for dtype in (torch.int16, torch.int32, torch.uint64):
            rows = torch.arange(4).to(dtype)
            cols = torch.tensor([1], dtype=dtype)
            torch.testing.assert_close(
                read(x, rows, cols), (torch.tensor([16.0]), expected)
            )

    @pytest.mark.cpu_only
    def test_parameter_index_uses_integer_offsets(self) -> None:
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x, row):
            out = torch.empty_like(x[0])
            for tile in hl.tile(4, block_size=4):
                out[tile] = x[row, tile]
            return out

        x = torch.arange(8).reshape(2, 4)
        row = torch.nn.Parameter(
            torch.tensor(1, dtype=torch.uint8), requires_grad=False
        )
        torch.testing.assert_close(read(x, row), x[1])

    @pytest.mark.cpu_only
    def test_narrow_indices_do_not_enable_ambiguous_stores(self) -> None:
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def store(out, rows, cols, scalar: hl.constexpr):
            for tile in hl.tile(4, block_size=4):
                c = cols[tile]
                if scalar:
                    hl.store(out, [c, c, rows[0]], 3.0)
                else:
                    out[c[:, None], :, c[:, None]] = 5.0

        cols = torch.arange(4, dtype=torch.int16)
        for scalar in (True, False):
            out = torch.zeros(4, 4, 4)
            with self.assertRaises(IndexError):
                store(out, cols, cols, scalar)
            self.assertEqual(out.count_nonzero().item(), 0)

    @pytest.mark.cpu_only
    def test_adjacent_narrow_broadcast_indices(self) -> None:
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x, rows, cols):
            plain = torch.zeros_like(x)
            called = torch.zeros_like(x)
            for i, j in hl.tile(x.shape, block_size=[4, 4]):
                r, c = rows[i][:, None], cols[j][None, :]
                plain[i, j] = x[r, c]
                called[i, j] = hl.load(x, [r, c])
            return plain, called

        x = torch.arange(16).reshape(4, 4)
        reverse = torch.arange(3, -1, -1, dtype=torch.int16)
        expected = x.flip((0, 1))
        torch.testing.assert_close(read(x, reverse, reverse), (expected, expected))

    @pytest.mark.cpu_only
    def test_masked_scalar_missing_or_past_int64(self) -> None:
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x, rows, col):
            dims = torch.zeros(2, dtype=torch.long)
            out = torch.zeros_like(x)
            for tile in hl.tile(4, block_size=4):
                mask = tile.index >= 0
                values = hl.load(x, [rows[tile], col], extra_mask=mask)
                dims[0] = values.numel()
                dims[1] = values.count_nonzero()
                hl.store(out, [rows[tile], col], values + 1, extra_mask=mask)
            return dims, out

        rows = torch.arange(4, dtype=torch.int16)
        for cols, index in ((0, 0), (2, -1)):
            x = torch.ones(4, cols)
            col = torch.tensor(index).to(torch.uint64)
            dims, out = read(x, rows, col)
            self.assertEqual(dims.tolist(), [4, 0])
            self.assertEqual(out.count_nonzero().item(), 0)

    @pytest.mark.cpu_only
    def test_parameter_index_beside_two_vectors_pairs(self) -> None:
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def write(out, cols, row):
            for tile in hl.tile(4, block_size=4):
                idx = cols[tile]
                out[idx, idx, row] = 3.0
            return out

        cols = torch.arange(4, dtype=torch.int32)
        row = torch.nn.Parameter(
            torch.tensor(1, dtype=torch.int32), requires_grad=False
        )
        actual = write(torch.zeros(4, 4, 2), cols, row)
        torch.testing.assert_close(actual[:, :, 1], 3 * torch.eye(4))
        self.assertEqual(actual[:, :, 0].count_nonzero().item(), 0)

    @pytest.mark.cpu_only
    def test_parameter_does_not_hide_an_ambiguous_store(self) -> None:
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def write(out, row):
            for tile in hl.tile(4, block_size=4):
                c = tile.index
                hl.store(out, [None, row, c, c], 3.0)

        row = torch.nn.Parameter(
            torch.tensor(1, dtype=torch.int32), requires_grad=False
        )
        with self.assertRaises(IndexError):
            write(torch.zeros(2, 4, 4), row)

    @pytest.mark.cpu_only
    def test_scalar_and_vectors_in_a_broadcast_group(self) -> None:
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x, rows):
            out = torch.empty(4, 4, dtype=x.dtype)
            for tile in hl.tile(4, block_size=4):
                c = rows[tile]
                out[tile, :] = x[c[:, None], c, c, rows[1]]
            return out

        x = torch.arange(256).reshape(4, 4, 4, 4)
        rows = torch.arange(4)
        torch.testing.assert_close(
            read(x, rows.short()), x[rows[:, None], rows, rows, 1]
        )

    @pytest.mark.cpu_only
    def test_unsigned_fallback_keeps_partial_accumulator_errors(self) -> None:
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def total(x, keyword: hl.constexpr):
            out = torch.empty(2)
            block = hl.register_block_size(4, 4)
            for m in hl.tile(2, block_size=2):
                acc = hl.zeros([m, block], dtype=x.dtype)
                for n in hl.tile(6, block_size=block):
                    if keyword:
                        acc = torch.add(input=acc, other=x[m, n])
                    else:
                        acc = acc + x[m, n]
                out[m] = acc.float().sum(-1)
            return out

        # Clipping the accumulator would silently lose two elements.
        with self.assertRaises(RuntimeError):
            total(torch.ones(2, 6), True)
        try:
            result = total(torch.ones(2, 6, dtype=torch.uint32), False)
        except RuntimeError:
            return
        torch.testing.assert_close(result, torch.full((2,), 6.0))

    @pytest.mark.cpu_only
    def test_unsigned_floor_division_and_remainder(self) -> None:
        def extract(x):
            out = torch.empty(8, 8, dtype=torch.int64)
            for t in hl.tile(8, block_size=8):
                lane = hl.arange(t.block_size)
                values = x[t]
                out[0, t] = (lane // 2).long()
                out[1, t] = (values % 7).long()
                out[2, t] = (values // -1).long()
                out[3, t] = (values % -1).long()
                before = values
                values //= 3
                out[4, t] = before.long()
                out[5, t] = torch.div(lane, 2, rounding_mode="floor").long()
                out[6, t] = torch.divide(values, 5, rounding_mode="trunc").long()
                values.div_(2, rounding_mode="floor")
                out[7, t] = before.long()
            return out

        for dtype in (torch.uint16, torch.uint32):
            limit = torch.iinfo(dtype).max
            x = torch.tensor([0, 1, 2, 3, limit, limit - 1, limit // 2, limit // 2 + 1])
            kernel = helion.kernel(
                extract,
                static_shapes=True,
                ref_mode=helion.RefMode.EAGER,
                index_dtype=dtype,
            )
            expected = torch.stack(
                (
                    torch.arange(8) // 2,
                    x % 7,
                    x // limit,
                    x % limit,
                    x // 3,
                    torch.arange(8) // 2,
                    x // 15,
                    x // 6,
                )
            )
            torch.testing.assert_close(kernel(x.to(dtype)), expected)

    @pytest.mark.cpu_only
    def test_uint64_division_full_range(self) -> None:
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def extract(x, y):
            for _ in hl.grid(1):
                q = torch.div(input=x, other=y, rounding_mode="trunc")
                via_alias = torch.div(x1=x, x2=y, rounding_mode="floor")
                r = torch.remainder(x, other=y)
                scalar = (x // -1, x % 7, -1 // y, -1 % y)
                alias = x
                x //= y
            return q, r, *scalar, alias, via_alias

        high = 1 << 63
        top = 2 * high - 1
        a = [0, 1, high - 1, high, high + 1, top, top, top]
        b = [1, 2, high, high - 1, high, top, high - 1, 3]
        x = torch.tensor(a, dtype=torch.uint64)
        y = torch.tensor(b, dtype=torch.uint64)
        with self.assertRaisesRegex(RuntimeError, "ZeroDivisionError"):
            extract(x, torch.zeros_like(y))
        results = extract(x, y)
        q = [u // v for u, v in zip(a, b, strict=True)]
        self.assertEqual(
            [t.tolist() for t in results],
            [
                q,
                [u % v for u, v in zip(a, b, strict=True)],
                [u // top for u in a],
                [u % 7 for u in a],
                [top // v for v in b],
                [top % v for v in b],
                q,
                q,
            ],
        )

    @pytest.mark.cpu_only
    def test_unsigned_fallback_does_not_repeat_a_single_tail_lane(self) -> None:
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def total(x, cast_first: hl.constexpr):
            out = torch.empty(5, dtype=torch.int64)
            for t in hl.tile(5, block_size=4):
                lane = hl.arange(t.block_size, dtype=torch.uint32)
                if cast_first:
                    v = x[t] * (lane.float() + 1)
                else:
                    v = x[t].to(torch.uint32) + (lane - lane)
                out[t] = v.to(torch.int64).sum()
            return out

        for cast_first in (True, False):
            try:
                result = total(torch.ones(5), cast_first)
            except NotImplementedError:
                continue
            self.assertEqual(result[-1].item(), 1)

    @pytest.mark.cpu_only
    def test_cast_and_outer_ranges_do_not_broadcast_the_tail(self) -> None:
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def total(x, outer: hl.constexpr):
            out = torch.empty_like(x)
            for m in hl.tile(2, block_size=2):
                if outer:
                    lane = hl.arange(4, dtype=torch.uint32)
                for n in hl.tile(5, block_size=4):
                    if not outer:
                        lane = hl.arange(n.block_size).to(torch.uint64) % 4
                    out[m, n] = (x[m, n] * (lane.float() + 1)).sum(-1, keepdim=True)
            return out

        for outer in (True, False):
            try:
                result = total(torch.ones(2, 5), outer)
            except NotImplementedError:
                continue
            torch.testing.assert_close(result[:, -1], torch.ones(2))

    @pytest.mark.cpu_only
    def test_unsigned_range_arithmetic(self) -> None:
        def gather(x):
            copied = torch.zeros_like(x)
            flipped = torch.zeros_like(x)
            for tile in hl.tile(x.size(0), block_size=4):
                idx = hl.arange(tile.block_size, out=None)
                offsets = torch.add(idx, other=tile.begin)
                offsets += 1
                offsets.sub_(1)
                copied[tile] = x[offsets + idx - idx]
                flipped[tile] = x[tile.end - 1 - idx]
            return copied, flipped

        x = torch.arange(8)
        for dtype in (torch.uint16, torch.uint32, torch.uint64):
            with self.subTest(dtype=dtype):
                kernel = helion.kernel(
                    gather,
                    index_dtype=dtype,
                    static_shapes=True,
                    ref_mode=helion.RefMode.EAGER,
                )
                torch.testing.assert_close(
                    kernel(x), (x, x.reshape(2, 4).flip(1).flatten())
                )

    @pytest.mark.cpu_only
    def test_narrow_arange_index(self) -> None:
        def gather(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(x)
            for tile in hl.tile(x.size(0), block_size=8):
                idx = hl.arange(tile.block_size) + tile.begin
                out[idx] = hl.load(x, [idx]) + x[idx]
            return out

        x = torch.arange(16, dtype=torch.int32)
        for dtype in (
            torch.int8,
            torch.uint8,
            torch.int16,
            torch.uint16,
            torch.uint32,
            torch.uint64,
        ):
            with self.subTest(dtype=dtype):
                kernel = helion.kernel(
                    gather,
                    index_dtype=dtype,
                    static_shapes=True,
                    ref_mode=helion.RefMode.EAGER,
                )
                torch.testing.assert_close(kernel(x), 2 * x)

    @pytest.mark.cpu_only
    def test_reduce_product_of_single_live_lane_and_gather(self) -> None:
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x, weights, byte: hl.constexpr):
            out = torch.empty(6, 5)
            for t in hl.tile(5, block_size=4):
                lane = hl.arange(t.block_size)
                idx = (lane == 0).to(torch.uint8 if byte else torch.int32)
                w = weights[idx]
                out[0, t] = (x[t] * w).sum()
                out[1, t] = (w * hl.load(x, [t])).amin()
                v = hl.load(x, [t], extra_mask=lane >= 0)
                out[2, t] = torch.sum(input=torch.mul(input=v, other=w), dim=0)
                out[3, t] = (x[t] * (lane + 1)).sum()
                out[4, t] = (x[t] * w * 2).sum()
                # An actual singleton still broadcasts over a full vector.
                out[5, t] = (weights[:1] * weights[:]).sum()
            return out

        for byte in (True, False):
            for x in (torch.arange(1.0, 6.0), torch.ones(1)):
                w = torch.tensor([2.0, 5.0, 1.0, 1.0])
                actual = read(x, w, byte)
                for start in (0, 4):
                    values = x.expand(5)[start : start + 4]
                    lanes = torch.arange(values.numel())
                    products = values * w[(lanes == 0).long()]
                    expected = torch.stack(
                        (
                            products.sum(),
                            products.amin(),
                            products.sum(),
                            (values * (lanes + 1)).sum(),
                            products.sum() * 2,
                            (w[0] * w).sum(),
                        )
                    )
                    torch.testing.assert_close(
                        actual[:, start : start + 4],
                        expected[:, None].expand(-1, values.numel()),
                    )

    @pytest.mark.cpu_only
    def test_product_tail_reductions_keep_the_block_for_other_uses(self) -> None:
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = torch.empty(7)
            for (t,) in hl.tile([5], block_size=[4]):
                if t.begin == 4:
                    lane = hl.arange(t.block_size) + 1
                    product = x[t] * lane
                    out[0] = product.amax()
                    out[1] = product.amin()
                    out[2] = product.prod()
                    out[3] = product.mean()
                    out[4] = product.numel()
                    replacement = x[t] * torch.full_like(lane, 2)
                    replacement.view(-1).fill_(2)
                    out[5] = replacement.sum()
            out[6] = product.sum()
            return out

        for inference in (False, True):
            with torch.inference_mode(inference):
                actual = read(torch.ones(10)[::2])
                torch.testing.assert_close(
                    actual, torch.tensor([1.0, 1.0, 1.0, 1.0, 4.0, 8.0, 10.0])
                )

    @pytest.mark.cpu_only
    def test_product_tail_keywords_and_mutations(self) -> None:
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = torch.empty(8, dtype=torch.long)
            for t in hl.tile(5, block_size=4):
                lane = hl.arange(t.block_size).long() + 1
                product = x[t] * lane
                buf = torch.empty((), dtype=torch.long)
                out[0] = torch.sum(product, 0, out=buf)
                out[1] = torch.max(product, out=buf)
                out[2] = torch.max(product, dim=0).values
                out[3] = torch.max(product, axis=0).values
                torch.fill_(input=product.view(-1), value=2)
                out[4] = product.sum()
                bits = x[t] * lane
                bits |= 1
                out[5] = bits.sum()
                values = x[t] * lane
                torch.sort(lane, out=[values, torch.empty_like(lane)])
                out[6] = values.sum()
                out[7] = torch.mul(x[t], lane, out=values).sum()
            return out

        for inference in (False, True):
            with torch.inference_mode(inference):
                actual = read(torch.ones(5, dtype=torch.long))
                self.assertEqual(actual.tolist(), [1, 1, 4, 4, 8, 12, 10, 1])

    @pytest.mark.cpu_only
    def test_product_tail_can_overwrite_its_input(self) -> None:
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = torch.empty(5, dtype=x.dtype)
            for t in hl.tile(5, block_size=4):
                lane = hl.arange(t.block_size).long() + 1
                product = x[t] * lane
                torch.mul(product, lane, out=product)
                out[0] = product.sum()
                product *= lane
                out[1] = product.sum()
                product.mul_(lane)
                out[2] = product.sum()
                product.multiply_(lane)
                out[3] = product.sum()
                torch.mul(lane, lane, out=product)
                out[4] = product.sum()
            return out

        for inference in (False, True):
            with torch.inference_mode(inference):
                actual = read(torch.ones(5, dtype=torch.long))
                self.assertEqual(actual.tolist(), [1, 1, 1, 1, 30])

    @pytest.mark.cpu_only
    def test_nested_product_tails(self) -> None:
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = torch.empty(5, 3)
            for m in hl.tile(5, block_size=4):
                for n in hl.tile(3, block_size=2):
                    lane = hl.arange(m.block_size)
                    product = x[m] * (lane + 1)
                    out[m, n] = product.sum() + product.max() - product.min()
            return out

        expected = torch.full((5, 3), 13.0)
        expected[-1] = 1
        torch.testing.assert_close(read(torch.ones(5)), expected)

    @pytest.mark.cpu_only
    def test_masked_tail_reduces_live_lanes_only(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            low = torch.empty(5)
            high = torch.empty(5)
            total = torch.empty(5)
            for t in hl.tile(5, block_size=4):
                lane = hl.arange(t.block_size)
                v = hl.load(x, [t], extra_mask=lane >= 0)
                low[t] = v.amin()
                high[t] = (-v).amax()
                total[t] = v.sum()
            return low, high, total

        for size in (1, 5):
            low, high, total = read(torch.ones(size))
            torch.testing.assert_close(low, torch.ones(5))
            torch.testing.assert_close(high, -torch.ones(5))
            torch.testing.assert_close(total, torch.tensor([4.0, 4.0, 4.0, 4.0, 1.0]))

    @pytest.mark.cpu_only
    def test_singleton_tile_load_clips_a_block_mask(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x: torch.Tensor, n: int) -> torch.Tensor:
            out = torch.empty(n, dtype=x.dtype)
            for t in hl.tile(n, block_size=4):
                mask = t.begin + hl.arange(t.block_size) >= n
                out[t] = hl.load(x, [t], extra_mask=mask).sum()
            return out

        for n in (5, 6, 7):
            for size in (1, n):
                torch.testing.assert_close(read(torch.ones(size), n), torch.zeros(n))

    @pytest.mark.cpu_only
    def test_singleton_tile_load_clips_a_mask_around_broadcast_indices(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty(3, 5)
            for i, j in hl.tile([3, 5], block_size=[4, 4]):
                r = hl.arange(2)
                mask = (hl.arange(i.block_size)[:, None, None, None] < 3) & (
                    j.begin + hl.arange(j.block_size)[None, None, None, :] >= 5
                )
                values = hl.load(x, [i, r[:, None], r[None, :], j], extra_mask=mask)
                out[i, j] = values.sum()
            return out

        torch.testing.assert_close(read(torch.ones(1, 2, 2, 1)), torch.zeros(3, 5))

    @pytest.mark.cpu_only
    def test_singleton_tile_load_copies_inference_tensors(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty(4)
            for t in hl.tile(4, block_size=4):
                v = x[t]
                v += 1
                out[t] = v
            return out

        with torch.inference_mode():
            for size in (1, 4):
                x = torch.ones(size)
                torch.testing.assert_close(read(x), torch.full((4,), 2.0))
                torch.testing.assert_close(x, torch.ones(size))

    @pytest.mark.cpu_only
    def test_tile_load_broadcasts_a_singleton_on_each_live_lane(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(
            x: torch.Tensor, keep: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            plain = torch.zeros_like(keep, dtype=x.dtype)
            loaded = torch.zeros_like(plain)
            masked = torch.zeros_like(plain)
            for t in hl.tile(1, keep.size(0), block_size=4):
                plain[t] = x[t].cumsum(0)
                loaded[t] = hl.load(x, [t]).cumsum(0)
                masked[t] = hl.load(x, [t], extra_mask=keep[t]).cumsum(0)
            return plain, loaded, masked

        x = torch.tensor([3.0])
        keep = torch.tensor([False, True, False, True, True, False, True])
        plain, loaded, masked = read(x, keep)
        expected = torch.tensor([0.0, 3.0, 6.0, 9.0, 12.0, 3.0, 6.0])
        torch.testing.assert_close(plain, expected)
        torch.testing.assert_close(loaded, expected)
        torch.testing.assert_close(
            masked, torch.tensor([0.0, 3.0, 3.0, 6.0, 9.0, 0.0, 3.0])
        )

    @pytest.mark.cpu_only
    def test_singleton_tile_load_keeps_new_axes_and_other_tiles(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(keep, dtype=x.dtype)
            for rows, cols in hl.tile(keep.shape, block_size=[2, 4]):
                values = hl.load(
                    x, [None, rows, cols], extra_mask=keep[rows, cols][None, :, :]
                )
                out[rows, cols] = values[0] + x[None, rows, cols][0]
            return out

        x = torch.arange(1, 6, dtype=torch.float32).view(1, 5)
        keep = torch.arange(15).view(3, 5) % 3 == 1
        torch.testing.assert_close(read(x, keep), torch.where(keep, x * 2, x))

    @pytest.mark.cpu_only
    def test_singleton_tile_load_does_not_expand_explicit_coordinates(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(keep, dtype=x.dtype)
            for t in hl.tile(4, block_size=4):
                out[t] = hl.load(x, [t.index], extra_mask=keep[t])
            return out

        x = torch.tensor([5.0])
        torch.testing.assert_close(
            read(x, torch.ones(4, dtype=torch.bool)), torch.tensor([5.0, 0.0, 0.0, 0.0])
        )

    @pytest.mark.cpu_only
    def test_load_store_index_forms(self):
        """``hl.load``, ``hl.store`` and subscripts lay their result out as
        compiled code does: index tensors that are not all one-dimensional
        broadcast against each other, a tile beside them keeps its own dim, a
        slice or tile between two one-dimensional index tensors stays between
        them, and a masked store's value broadcasts.  One-dimensional index
        tensors stay a Cartesian product in a device loop, whatever their
        integer dtypes; in host code a subscript is plain PyTorch indexing."""
        for fn, expected, forms, shapes in _INDEX_FORM_CASES:
            kernel = helion.kernel(
                fn, static_shapes=True, ref_mode=helion.RefMode.EAGER
            )
            for shape in shapes:
                x = torch.randn(shape)
                for form in forms:
                    with self.subTest(shape=shape, form=form):
                        torch.testing.assert_close(
                            kernel(x, form), expected(x, form), rtol=0, atol=0
                        )

    @pytest.mark.cpu_only
    def test_host_subscript_past_the_end_raises(self):
        """An index past the end raises in host code as in PyTorch: a load
        does not clamp it and a store does not skip it, as a device loop's
        do."""
        kernel = helion.kernel(
            _host_index_forms, static_shapes=True, ref_mode=helion.RefMode.EAGER
        )
        for form in ("past_the_end", "store_past_the_end"):
            with self.subTest(form=form), self.assertRaises(IndexError):
                kernel(torch.randn(3, 5), form)

    @pytest.mark.cpu_only
    def test_atomic_index_tensors_stay_cartesian(self):
        """The reference implementations index through the same mode: in a
        device loop their index tensors still form a Cartesian product, one
        of a single element included."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(x)
            for tile_r, tile_c in hl.tile([x.size(0), x.size(1)]):
                hl.atomic_xchg(out, [tile_r.index, tile_c.index], x[tile_r, tile_c])
            return out

        for shape in ((3, 5), (1, 5), (3, 1)):
            with self.subTest(shape=shape):
                x = torch.randn(shape)
                torch.testing.assert_close(fn(x), x, rtol=0, atol=0)

    @pytest.mark.cpu_only
    def test_atomics_apply_every_update_of_a_repeated_index(self):
        """An index tensor may name an element more than once.  Every update
        applies, one after another in the tile's order, and returns the value
        it replaced, where an indexed assignment would keep the last one.  A
        compare-and-swap of such an element succeeds once."""
        kernel = helion.kernel(_atomic_gather, ref_mode=helion.RefMode.EAGER)
        cells = torch.tensor([0, 2, 0, 0, 1, 2])
        values = [5, 12, 6, 3, 9, 10]
        # Every atomic has its own reference entry point; a float target has
        # no bitwise ops.
        cases = [(torch.int32, op) for op in _ATOMIC_UPDATES]
        cases += [(torch.float32, op) for op in _FLOAT_ATOMICS]
        for dtype, op in cases:
            with self.subTest(dtype=dtype, op=op):
                update = _ATOMIC_UPDATES[op]
                want, want_old = [7, 7, 7], []
                for cell, value in zip(cells.tolist(), values, strict=True):
                    want_old.append(want[cell])
                    want[cell] = update(want[cell], value)
                out, old = kernel(
                    torch.full((3,), 7, dtype=dtype),
                    cells,
                    torch.tensor(values, dtype=dtype),
                    op,
                )
                self.assertEqual(out.tolist(), want)
                self.assertEqual(old.tolist(), want_old)

    @pytest.mark.cpu_only
    def test_atomics_apply_every_lane_where_the_targets_elements_overlap(self):
        """Tiles and slices name every element of a target once, but the
        target may hold one element under several of them: a stride-0 dim
        that ``expand`` gave it (Inductor passes such a target), or strides
        of ``torch.as_strided`` that overlap.  Every lane's update applies,
        the lanes of an element in row-major order, and returns the value it
        replaced.  An indexed assignment would raise for the stride-0 dim and
        keep one lane's update where the strides overlap."""
        # The base's elements, the target as a view of the base, and the
        # element of the base under the lane (row, column).
        targets = {
            "column": (3, lambda base: base[:, None].expand(3, 2), lambda r, c: r),
            "row": (2, lambda base: base.expand(3, 2), lambda r, c: c),
            "both": (1, lambda base: base.expand(3, 2), lambda r, c: 0),
            "strides": (
                4,
                lambda base: torch.as_strided(base, (3, 2), (1, 1)),
                operator.add,
            ),
            "distinct": (6, lambda base: base.view(3, 2), lambda r, c: 2 * r + c),
        }
        values = [[5, 12], [6, 3], [9, 10]]
        cases = [(torch.int32, op) for op in _ATOMIC_UPDATES]
        cases += [(torch.float32, op) for op in _FLOAT_ATOMICS]
        for body in (_atomic_at_tiles, _atomic_at_a_tile_and_a_slice):
            kernel = helion.kernel(body, ref_mode=helion.RefMode.EAGER)
            for name, (size, view, element) in targets.items():
                for dtype, op in cases:
                    with self.subTest(body=body.__name__, target=name, op=op):
                        update = _ATOMIC_UPDATES[op]
                        want = [7] * size
                        want_old = [[0, 0] for _ in values]
                        for r, row in enumerate(values):
                            for c, value in enumerate(row):
                                want_old[r][c] = want[element(r, c)]
                                want[element(r, c)] = update(want_old[r][c], value)
                        base = torch.full((size,), 7, dtype=dtype)
                        _out, old = kernel(
                            view(base), torch.tensor(values, dtype=dtype), op
                        )
                        self.assertEqual(base.tolist(), want)
                        self.assertEqual(old.tolist(), want_old)

    @pytest.mark.cpu_only
    def test_atomics_keep_the_dim_of_a_one_element_index_tensor(self):
        """An index tensor of one element keeps its dim, as in compiled code:
        the index of a tensor with one row or one column, and of the last
        tile of a dim when it holds one element."""
        kernel = helion.kernel(_atomic_pair, ref_mode=helion.RefMode.EAGER)
        # Every atomic has its own reference entry point.  The shapes put the
        # single element in the first dim, in the second, in the last tile of
        # the first (5 in blocks of 4) and in the last tiles of both.
        for shape in ((1, 5), (3, 1), (5, 3), (5, 5)):
            rows = torch.arange(shape[0]).flip(0)
            cols = torch.arange(shape[1]).flip(0) + 1
            x = torch.arange(1, shape[0] * shape[1] + 1, dtype=torch.int32)
            x = x.reshape(shape)
            for op, update in _ATOMIC_UPDATES.items():
                with self.subTest(shape=shape, op=op):
                    want = torch.full((shape[0], shape[1] + 1), 7, dtype=torch.int32)
                    for i, row in enumerate(rows.tolist()):
                        for j, col in enumerate(cols.tolist()):
                            want[row, col] = update(7, int(x[i, j]))
                    out = kernel(torch.full_like(want, 7), rows, cols, x, op)
                    self.assertEqual(out.tolist(), want.tolist())

    @pytest.mark.cpu_only
    def test_atomics_take_a_new_axis(self):
        """``None`` in an atomic's index is a dim of one lane that names no
        dim of the target, after an index tensor or before it.  A value may
        have a leading dim of one element that the index does not have, as
        in an indexed assignment."""
        kernel = helion.kernel(_atomic_new_axis, ref_mode=helion.RefMode.EAGER)
        x = torch.tensor([5, 12, 6, 3], dtype=torch.int32)
        # Every atomic has its own reference entry point; the three forms
        # are the two places of the new axis and the value's.
        for form in ("index_last", "index_first", "value"):
            for op, update in _ATOMIC_UPDATES.items():
                with self.subTest(form=form, op=op):
                    out = kernel(torch.full((4,), 7, dtype=torch.int32), x, form, op)
                    self.assertEqual(
                        out.tolist(), [update(7, value) for value in x.tolist()]
                    )

    @pytest.mark.cpu_only
    def test_atomics_convert_their_operands_and_refuse_a_float_index(self):
        """As compiled code does, an atomic converts its value to the target's
        dtype before the update (an int64 value past int32 wraps first), and
        a compare-and-swap its expected value too.  An index tensor of
        floats raises, as in PyTorch."""
        kernel = helion.kernel(_atomic_gather, ref_mode=helion.RefMode.EAGER)
        at_element = helion.kernel(_atomic_at_element, ref_mode=helion.RefMode.EAGER)
        cells = torch.tensor([0, 2, 1])
        wide = torch.tensor([2**32 + 5, 12, -(2**32) + 9])
        narrow = torch.tensor([5, 12, 9], dtype=torch.int32)
        for op, update in _ATOMIC_UPDATES.items():
            with self.subTest(op=op):
                want = [7, 7, 7]
                for cell, value in zip(cells.tolist(), [5, 12, 9], strict=True):
                    want[cell] = update(7, value)
                out, _ = kernel(torch.full((3,), 7, dtype=torch.int32), cells, wide, op)
                self.assertEqual(out.tolist(), want)
                with self.assertRaisesRegex(IndexError, "tensors used as indices"):
                    kernel(
                        torch.full((3,), 7, dtype=torch.int32), cells.float(), wide, op
                    )
                # A 0-d index tensor of floats, where an integer one names
                # the element
                out = at_element(
                    torch.full((3,), 7, dtype=torch.int32), cells, narrow, op
                )
                self.assertEqual(out.tolist(), [update(7, 26), 7, 7])
                with self.assertRaisesRegex(IndexError, "tensors used as indices"):
                    at_element(
                        torch.full((3,), 7, dtype=torch.int32),
                        cells.float(),
                        narrow,
                        op,
                    )
        swap = helion.kernel(_atomic_cas_expected, ref_mode=helion.RefMode.EAGER)
        out = swap(
            torch.tensor([7, 7, 8], dtype=torch.int32),
            torch.tensor([7.5, 6.5, 8.0]),
            torch.tensor([1, 2, 3], dtype=torch.int32),
        )
        self.assertEqual(out.tolist(), [1, 7, 3])

    @pytest.mark.cpu_only
    def test_atomics_refuse_a_float_number_in_the_index(self):
        """A float number in an atomic's index raises, as a float index
        tensor does and as in PyTorch's indexing; the lanes' coordinates
        truncated it, to column 1 here.  Compiled code refuses it too."""
        kernel = helion.kernel(_atomic_at_a_float_column, ref_mode=helion.RefMode.EAGER)
        for op in _ATOMICS:
            with (
                self.subTest(op=op),
                self.assertRaisesRegex(IndexError, "must hold integers"),
            ):
                kernel(torch.full((2, 3), 7, dtype=torch.int32), op)

    @pytest.mark.cpu_only
    def test_a_bool_in_front_of_two_index_tensors_stays_an_error(self):
        """A Python bool takes no dim, so two index tensors behind or around
        it index dims that exist: the subscript would lay them out as their
        product with the axis that ``True`` adds, which is no reference's
        result (PyTorch pairs the index tensors beside a bool, and compiled
        code refuses a bool entry).  The index raised before the entries
        were matched with their dims, the bound of the last index tensor
        being taken from its position past the tensor's dims, and it still
        raises, in a load and in a store.  A bool behind both index tensors
        is laid out as it was."""
        kernel = helion.kernel(
            _bool_beside_two_index_tensors, ref_mode=helion.RefMode.EAGER
        )
        behind = {"load": [[15] * 3] * 2, "store": [[5] * 3] * 2}
        for op, expected in behind.items():
            for flag in (True, False):
                for form in ("front", "between"):
                    with (
                        self.subTest(op=op, flag=flag, form=form),
                        self.assertRaisesRegex(IndexError, "the bool"),
                    ):
                        kernel(
                            torch.arange(6, dtype=torch.int32).reshape(2, 3),
                            flag,
                            form,
                            op,
                        )
            with self.subTest(op=op, form="behind"):
                out = kernel(
                    torch.arange(6, dtype=torch.int32).reshape(2, 3), True, "behind", op
                )
                self.assertEqual(out.tolist(), expected)

    @pytest.mark.cpu_only
    def test_a_bool_in_front_of_one_index_tensor_past_the_dims_stays_an_error(self):
        """One index tensor behind a bool entry, a Python bool or a
        zero-dimensional bool tensor, stands at a position past the tensor's
        last dim when every dim in front of it has its entry: a 1-D tensor's
        ``x[True, tile.index]``, a 2-D one's ``x[tile_r, True,
        tile_c.index]``.  Matched with its dim it would index as PyTorch
        does.  The index raised before the entries were matched with their
        dims, compiled code refuses a bool entry, and it still raises, in a
        load and in a store.  The bool behind the index tensor is laid out
        as it was."""
        kernel = helion.kernel(
            _bool_beside_one_index_tensor, ref_mode=helion.RefMode.EAGER
        )
        behind = {"load": [15] * 6, "store": [5] * 6}
        for op, expected in behind.items():
            for zero_dim in (False, True):
                for flag in (True, False):
                    for form, shape in (
                        ("behind the bool", (6,)),
                        ("behind a tile", (2, 3)),
                    ):
                        with (
                            self.subTest(
                                op=op, zero_dim=zero_dim, flag=flag, form=form
                            ),
                            self.assertRaisesRegex(IndexError, "the bool"),
                        ):
                            kernel(
                                torch.arange(6, dtype=torch.int32).reshape(shape),
                                flag,
                                zero_dim,
                                form,
                                op,
                            )
                with self.subTest(op=op, zero_dim=zero_dim, form="in front"):
                    out = kernel(
                        torch.arange(6, dtype=torch.int32),
                        True,
                        zero_dim,
                        "in front of the bool",
                        op,
                    )
                    self.assertEqual(out.tolist(), expected)

    @pytest.mark.cpu_only
    def test_atomics_take_a_value_that_a_tile_sizes(self):
        """A value that a tile sizes (``torch.full([tile], 3)``) is as long
        as the block also in the last, shorter tile; an atomic at that tile
        drops its lanes past the tile's, as compiled code masks them.  The
        value may have fewer dims than the result: it lines up with the
        result's last dims."""
        kernel = helion.kernel(_atomic_tile_sized_value, ref_mode=helion.RefMode.EAGER)
        cells = torch.tensor([2, 0, 1])
        # Every atomic has its own reference entry point, at a tile alone (an
        # indexed assignment) and beside an index tensor (lane by lane), each
        # with a value of the result's rank and one of its last dim only.  In
        # tiles of 4, six elements leave a last tile of two, five one of one.
        for size in (6, 5):
            shapes = {
                "tile": (size,),
                "beside": (3, size),
                "columns": (5, size),
                "columns_beside": (3, size),
            }
            for form, shape in shapes.items():
                for op, update in _ATOMIC_UPDATES.items():
                    with self.subTest(size=size, form=form, op=op):
                        out = kernel(
                            torch.full(shape, 7, dtype=torch.int32), cells, form, op
                        )
                        want = torch.full(shape, update(7, 3), dtype=torch.int32)
                        self.assertEqual(out.tolist(), want.tolist())

    @pytest.mark.cpu_only
    def test_atomics_refuse_a_value_of_another_shape(self):
        """A value that does not broadcast to the result, and is not as long
        as a tile's block along that tile's dim, raises: a dim of the value
        beside a new axis of the index, more lanes than a sliced index tensor
        has, a tile's rows for a rows-by-one result, three columns for one
        and for two."""
        kernel = helion.kernel(_atomic_mismatched_value, ref_mode=helion.RefMode.EAGER)
        x = torch.tensor([5, 12, 6, 3], dtype=torch.int32)
        wide = torch.arange(12, dtype=torch.int32).reshape(4, 3)
        # Every atomic has its own reference entry point; each form is one
        # way for a value to be longer than the result.  Reference mode's
        # arithmetic cuts two operands of one rank to their overlap unless a
        # dim has one element, so the last two forms differ for an add.  The
        # error is the one of the operand's expansion to the elements.
        for form in ("new_axis", "one_lane", "lower_rank", "wider", "wider_of_two"):
            for op in _ATOMIC_UPDATES:
                with (
                    self.subTest(form=form, op=op),
                    self.assertRaisesRegex(RuntimeError, "expand"),
                ):
                    kernel(
                        torch.full((4,), 7, dtype=torch.int32),
                        torch.full(
                            (4, 2 if form == "wider_of_two" else 1),
                            7,
                            dtype=torch.int32,
                        ),
                        torch.tensor([0]),
                        x,
                        wide,
                        form,
                        op,
                    )

    @pytest.mark.cpu_only
    def test_atomic_cas_compares_bit_patterns(self):
        """A compare-and-swap compares bit patterns, as both backends' does:
        a NaN is swapped for the NaN it expects, and 0.0 is not the -0.0 it
        expects."""
        nan = float("nan")
        at_tile = helion.kernel(_atomic_cas_expected, ref_mode=helion.RefMode.EAGER)
        at_index = helion.kernel(_atomic_cas_expected_at, ref_mode=helion.RefMode.EAGER)
        for dtype, bits in ((torch.float32, torch.int32), (torch.float64, torch.int64)):
            with self.subTest(dtype=dtype):
                expected = torch.tensor([nan, -0.0, -0.0, 1.0], dtype=dtype)
                x = torch.tensor([5.0, 6.0, 7.0, 8.0], dtype=dtype)
                want = torch.tensor([5.0, 0.0, 7.0, 8.0], dtype=dtype).view(bits)
                target = torch.tensor([nan, 0.0, -0.0, 1.0], dtype=dtype)
                out = at_tile(target.clone(), expected, x)
                self.assertEqual(out.view(bits).tolist(), want.tolist())
                out = at_index(target.clone(), torch.arange(4), expected, x)
                self.assertEqual(out.view(bits).tolist(), want.tolist())

    @pytest.mark.cpu_only
    def test_atomics_take_the_dims_that_a_short_index_does_not_reach(self):
        """An index of fewer entries than the target has dims takes the other
        dims whole, as in an indexed assignment (compiled code refuses such
        an index)."""
        kernel = helion.kernel(_atomic_rows, ref_mode=helion.RefMode.EAGER)
        cells = torch.tensor([0, 2, 0])
        x = torch.arange(1, 7, dtype=torch.int32).reshape(3, 2)
        for op, update in _ATOMIC_UPDATES.items():
            with self.subTest(op=op):
                want = [[7, 7], [7, 7], [7, 7]]
                for cell, row in zip(cells.tolist(), x.tolist(), strict=True):
                    want[cell] = list(
                        starmap(update, zip(want[cell], row, strict=True))
                    )
                out = kernel(torch.full((3, 2), 7, dtype=torch.int32), cells, x, op)
                self.assertEqual(out.tolist(), want)

    @pytest.mark.cpu_only
    def test_a_load_through_none_between_index_tensors_of_two_dims_raises(self):
        """A ``None`` between two index tensors that are not both
        one-dimensional has no layout in reference mode.  Compiled code keeps
        each index tensor's dims and the ``None``'s at their places; the load
        took PyTorch's layout, the tensors broadcast together with their
        dims first, and returned other elements without an error."""
        kernel = helion.kernel(
            _load_through_none_between_index_tensors, ref_mode=helion.RefMode.EAGER
        )
        rows = torch.tensor([4, 2, 0, 1, 3])
        cols = torch.tensor([5, 0, 3, 1, 4, 2])
        # The index tensors of two dims both ways round, behind a second
        # ``None``, and one gathered tensor of two dims beside a
        # one-dimensional one in partial tiles.
        shapes = {
            "between": (2, 1, 4),
            "other way": (2, 1, 4),
            "two Nones": (1, 2, 1, 4),
            "gathered": (5, 1, 6),
        }
        for form, shape in shapes.items():
            count = shape[-3] * shape[-1]
            x = torch.arange(1, count + 1, dtype=torch.int32)
            x = x.reshape(shape[-3], shape[-1])
            with (
                self.subTest(form=form),
                self.assertRaisesRegex(IndexError, "None between index tensors"),
            ):
                kernel(torch.zeros(shape, dtype=torch.int32), x, rows, cols, form)

    @pytest.mark.cpu_only
    def test_a_store_through_none_between_index_tensors_of_two_dims_raises(self):
        """The store has no layout either.  Through two index tensors that
        broadcast together, matched with their dims alone, it would write a
        number to the diagonal alone, where compiled code writes every
        element; a value's shape does not catch a number.  Two tensors that
        form a product raise as well: no shape tells them from the others in
        a tile of one element."""
        kernel = helion.kernel(
            _store_through_none_between_index_tensors, ref_mode=helion.RefMode.EAGER
        )
        for form in ("two columns", "two rows", "a product"):
            with (
                self.subTest(form=form),
                self.assertRaisesRegex(IndexError, "None between index tensors"),
            ):
                kernel(torch.zeros((2, 2), dtype=torch.int32), form)

    @pytest.mark.cpu_only
    def test_an_index_tensor_past_the_last_dim_without_a_layout_raises(self):
        """An ``...`` that stands for no dim between index tensors that are
        not both one-dimensional, and a ``None`` in front of a
        zero-dimensional index tensor with two more beside it, put the last
        index tensor at a position past the tensor's last dim and have no
        layout in reference mode.  The index raised for that tensor's bound
        before the entries were matched with their dims, and stays an
        error: matched, PyTorch pairs the index tensors, and the two stores
        of a number that raise below wrote the pairs where Triton's code
        writes the product.

        A number through index tensors that form a product, a column and a
        row, has one result in every layout and is stored; a load through
        them is not.  A 1-D tensor and a row pair in a block of two
        elements and are a product in blocks of one.  One-dimensional index
        tensors with the ``...`` between them are laid out."""
        kernel = helion.kernel(
            _index_tensor_past_the_last_dim, ref_mode=helion.RefMode.EAGER
        )
        rows = torch.tensor([1, 0])
        square = torch.arange(1, 5, dtype=torch.int32).reshape(2, 2)
        cube = torch.arange(1, 9, dtype=torch.int32).reshape(2, 2, 2)
        refused = {
            "a load through an ... between two columns": ((2, 2), square),
            "a store through an ... between a 1-D tensor and a row": ((2, 2), square),
            "a load behind None and a zero-dimensional index tensor": ((1, 2, 2), cube),
            "a store behind None and a zero-dimensional index tensor": (
                (2, 2, 2),
                cube,
            ),
            "a load through an ... between a column and a row": ((2, 2), square),
        }
        for form, (shape, x) in refused.items():
            with (
                self.subTest(form=form),
                self.assertRaisesRegex(IndexError, "past the tensor's last dim"),
            ):
                kernel(torch.zeros(shape, dtype=torch.int32), x, rows, form)
        for form in (
            "a number through an ... between a column and a row",
            "a number in blocks of one element",
        ):
            with self.subTest(form=form):
                out = kernel(torch.zeros((2, 2), dtype=torch.int32), square, rows, form)
                self.assertEqual(out.tolist(), [[5, 5], [5, 5]])
        out = kernel(torch.zeros((2, 2), dtype=torch.int32), square, rows, "1-D")
        self.assertEqual(out.tolist(), square.tolist())

    @pytest.mark.cpu_only
    def test_a_zero_dim_index_tensor_beside_none_selects_as_an_integer(self):
        """A zero-dimensional index tensor selects one element and has no
        dim, in PyTorch and in compiled code, so a ``None`` between it and
        an index tensor of two dims stands between no two layouts."""
        kernel = helion.kernel(
            _load_through_none_beside_a_zero_dim_index_tensor,
            ref_mode=helion.RefMode.EAGER,
        )
        x = torch.arange(1, 9, dtype=torch.int32).reshape(2, 4)
        rows = torch.tensor([1, 0])
        first = kernel(torch.zeros((1, 4), dtype=torch.int32), x, rows, "first")
        self.assertEqual(first.tolist(), [[5, 6, 7, 8]])
        last = kernel(torch.zeros((2, 1), dtype=torch.int32), x, rows, "last")
        self.assertEqual(last.tolist(), [[1], [5]])

    @pytest.mark.cpu_only
    def test_none_behind_a_zero_dim_index_tensor_and_two_more_raises(self):
        """Behind a zero-dimensional index tensor and a ``None``, compiled
        code gives each of two more index tensors its own dim: the product
        of their elements.  The subscripts would take PyTorch's layout, which
        broadcasts the two together, also where both are one-dimensional
        (the zero-dimensional tensor keeps ``positional_index`` from laying
        them out), and raise.  The atomics lay one-dimensional index tensors
        out as a product themselves, which is the compiled result behind the
        ``None``.  With the ``None`` in front of all three, compiled code
        broadcasts the one-dimensional tensors next to the zero-dimensional
        one, ``hl.store`` would write the product, and it raises as it did
        before it took a ``None``."""
        kernel = helion.kernel(
            _through_none_behind_a_zero_dim_index_tensor,
            ref_mode=helion.RefMode.EAGER,
        )
        x = torch.arange(8, dtype=torch.int32).reshape(2, 2, 2)
        rows = torch.tensor([1, 0])
        between = "None between index tensors"
        beside = "None beside a zero-dimensional index tensor"
        forms = {
            "load, two columns": ((1, 2, 2), between),
            "load, one-dimensional": ((1, 2, 2), between),
            "store, one-dimensional": ((2, 2, 2), between),
            "hl.store, None in front": ((2, 2, 2), beside),
        }
        for form, (shape, message) in forms.items():
            with (
                self.subTest(form=form),
                self.assertRaisesRegex(IndexError, message),
            ):
                kernel(torch.zeros(shape, dtype=torch.int32), x, rows, form)
        out = kernel(torch.zeros((2, 2, 2), dtype=torch.int32), x, rows, "atomic")
        self.assertEqual(out.tolist(), [[[0, 0], [0, 0]], [[1, 1], [1, 1]]])

    @pytest.mark.cpu_only
    def test_atomics_through_index_tensors_of_one_element_and_none(self):
        """An index tensor of one element is one lane, the same update in
        every layout, and counts as an integer for an atomic: no ``None``
        beside it is refused."""
        kernel = helion.kernel(
            _atomics_through_index_tensors_of_one_element,
            ref_mode=helion.RefMode.EAGER,
        )
        rows = torch.tensor([1])
        for form in (
            "max, None between",
            "max, None behind",
            "max, None in front",
            "cas, None between",
            "add, None between",
        ):
            with self.subTest(form=form):
                out = kernel(torch.zeros((2, 2, 2), dtype=torch.int32), rows, form)
                self.assertEqual(out.tolist(), [[[0, 0], [0, 0]], [[1, 1], [1, 1]]])

    @pytest.mark.cpu_only
    def test_index_tensors_apart_beside_a_zero_dim_one_form_a_product(self):
        """A slice or an integer between a zero-dimensional index tensor and
        two one-dimensional ones keeps them apart for compiled code, which
        then gives the product of the two, as ``hl.store`` and the atomics
        lay them out: a ``None`` in front is not refused."""
        kernel = helion.kernel(
            _through_index_tensors_apart_beside_a_zero_dim_one,
            ref_mode=helion.RefMode.EAGER,
        )
        rows = torch.tensor([1, 0])
        whole = torch.zeros((2, 2, 2, 2), dtype=torch.int32)
        whole[1] = 1
        one = torch.zeros((2, 2, 2, 2), dtype=torch.int32)
        one[1, 1] = 1
        for form, expected in (
            ("atomic, a slice", whole),
            ("hl.store, a slice", whole),
            ("atomic, an integer", one),
        ):
            with self.subTest(form=form):
                out = kernel(torch.zeros((2, 2, 2, 2), dtype=torch.int32), rows, form)
                self.assertEqual(out.tolist(), expected.tolist())

    @pytest.mark.cpu_only
    def test_none_with_dims_behind_the_index(self):
        """The refusal goes by the position of the last index tensor: a
        ``None`` in front of it raises where it puts the tensor past the
        last dim, as the handlers did when they took an index tensor's
        bound from the dim at its position.  With a dim left behind the
        index, or the zero-dimensional tensor last, they took PyTorch's
        layout, which is the compiled one in a tile of one element and for
        a store of a number through a column and a row.  A store of a
        tensor through two index tensors with dims masks its value by
        their bounds, laid out behind the dims of the entries in front of
        them: a value of no dim fits PyTorch's layout and is stored, and
        one with the compiled layout's shape does not fit where a ``None``
        has moved the index tensors' dims, and raises."""
        kernel = helion.kernel(
            _through_none_with_dims_behind_the_index, ref_mode=helion.RefMode.EAGER
        )
        rows = torch.tensor([1, 0])
        x = torch.arange(1, 9, dtype=torch.int32).reshape(2, 2, 2)
        out = kernel(
            torch.zeros((2, 1, 2, 2), dtype=torch.int32), x, rows, "load, tiles of one"
        )
        self.assertEqual(out.tolist(), x[:, None].tolist())
        expected = torch.zeros((2, 2, 2, 2), dtype=torch.int32)
        expected[:, :, 1] = 1
        out = kernel(
            torch.zeros((2, 2, 2, 2), dtype=torch.int32),
            x,
            rows,
            "store of a number, the 0-d tensor last",
        )
        self.assertEqual(out.tolist(), expected.tolist())
        out = kernel(
            torch.zeros((2, 2, 2), dtype=torch.int64),
            x,
            rows,
            "store of a tensor of no dim",
        )
        self.assertEqual(out.tolist(), torch.full((2, 2, 2), 5).tolist())
        with self.assertRaisesRegex(RuntimeError, "shape mismatch"):
            kernel(
                torch.zeros((2, 2, 2, 2), dtype=torch.int32),
                x.reshape(1, 2, 2, 2),
                rows,
                "store of a tensor",
            )

    @pytest.mark.cpu_only
    def test_store_of_a_tile_sized_value_through_none_in_tiles_of_one(self):
        """A value that a tile sizes is as long as the tile's block; the
        store through that tile cuts it to the tile, also behind a ``None``
        between two index tensors, which are one lane each in tiles of one
        element."""
        kernel = helion.kernel(
            _store_of_a_tile_sized_value_through_none, ref_mode=helion.RefMode.EAGER
        )
        out = kernel(torch.zeros((1, 1, 1), dtype=torch.int32))
        self.assertEqual(out.tolist(), [[[7]]])

    @pytest.mark.cpu_only
    def test_store_through_none_with_a_gathered_index_out_of_range(self):
        """Whether a store of a tensor through a ``None`` between two
        columns raises does not depend on the bounds: the value is masked
        and assigned also where an element of a gathered index is out of
        range, and raises as it does with every index in range.  Where the
        value fits, the pair out of range is not stored, and does not
        disturb the store of the pair in range that it was clamped onto."""
        kernel = helion.kernel(
            _store_through_none_and_a_gathered_index, ref_mode=helion.RefMode.EAGER
        )
        rows = torch.tensor([1, 0])
        # Every column in range, one past the dim, one below it.
        for cols in ([0, 2], [0, 5], [0, -1]):
            with (
                self.subTest(cols=cols),
                self.assertRaisesRegex(RuntimeError, "shape mismatch"),
            ):
                kernel(
                    torch.zeros((2, 2, 3, 2), dtype=torch.int64),
                    rows,
                    torch.tensor(cols),
                    "a slice in front",
                )
        # Rows 1 and 2 with columns 0 and -1: the pair (1, 0) is in range,
        # and (2, -1), clamped, names the same elements.
        out = kernel(
            torch.zeros((2, 3, 2), dtype=torch.int64),
            rows,
            torch.tensor([0, -1]),
            "rows past the dim",
        )
        expected = torch.zeros((2, 3, 2), dtype=torch.int64)
        expected[1, 0] = 5
        self.assertEqual(out.tolist(), expected.tolist())

    @pytest.mark.cpu_only
    def test_store_through_a_tile_beside_a_column_as_before(self):
        """A tensor stored through a tile between a column and a
        zero-dimensional index tensor takes the handler's masked store where
        that store runs: the value is broadcast against the indexed elements
        and the tile cuts the result, which is right for a constant.

        A value that varies along the column is stored by its FIRST ROW, as
        it was: PyTorch's layout for the indexed elements, the gap of
        KNOWN_GAPS.md, reference-mode-index-tensors-apart-broadcast-together.
        CuTe's generated code stores each row, and Triton's code generation
        does not compile the store (the entry says how both were measured).
        The second half of this test pins the gap and changes with its fix."""
        kernel = helion.kernel(
            _store_through_a_tile_beside_a_column, ref_mode=helion.RefMode.EAGER
        )
        rows = torch.tensor([1, 0])
        x = torch.arange(1, 7, dtype=torch.int64).reshape(2, 3)
        out = kernel(torch.zeros((2, 3, 4), dtype=torch.int64), rows, x, "a constant")
        want = torch.zeros((2, 3, 4), dtype=torch.int64)
        want[:, :, 1] = 5
        self.assertEqual(out.tolist(), want.tolist())
        out = kernel(torch.zeros((2, 3, 4), dtype=torch.int64), rows, x, "varying")
        want[:, :, 1] = x[0]
        self.assertEqual(out.tolist(), want.tolist())

    @pytest.mark.cpu_only
    def test_store_of_a_number_through_none_keeps_the_clamped_store(self):
        """A number stored through an index that keeps a ``None``, with an
        element of a gathered index out of range, is stored at the clamped
        indices, each index tensor clamped to the dim at its position in the
        index, as it was (KNOWN_GAPS.md,
        reference-mode-index-tensors-apart-broadcast-together, which has a
        store of each kind and names the other choice).

        With columns 0 and -1 the pair out of range, clamped onto column 0,
        names an element that the layout with each index tensor's dims at
        its own place writes: right through the clamped store, and wrong if
        the pair is dropped.  With columns 0 and 5 it is clamped to column
        1, the last of the dim at the index tensor's POSITION, an element
        that no layout writes: wrong through the clamped store, and wrong
        if the pair is dropped as well, which leaves the second row
        unwritten.  Both halves change if a number takes the padded copy
        here."""
        kernel = helion.kernel(
            _store_of_a_number_through_none_and_a_gathered_index,
            ref_mode=helion.RefMode.EAGER,
        )
        out = kernel(
            torch.zeros((2, 2, 3, 2), dtype=torch.int64), torch.tensor([0, -1])
        )
        want = torch.zeros((2, 2, 3, 2), dtype=torch.int64)
        want[:, :, 0] = 7
        self.assertEqual(out.tolist(), want.tolist())
        out = kernel(torch.zeros((2, 2, 3, 2), dtype=torch.int64), torch.tensor([0, 5]))
        want = torch.zeros((2, 2, 3, 2), dtype=torch.int64)
        want[:, 0, 0] = 7
        want[:, 1, 1] = 7
        self.assertEqual(out.tolist(), want.tolist())
        # The clamped store is taken only where it ran.  Clamped to the last
        # of five (the dim at its position), column 3 stays outside its own
        # dim of two, where the assignment raised: the pair is dropped.
        out = kernel(torch.zeros((2, 2, 2, 5), dtype=torch.int64), torch.tensor([0, 3]))
        want = torch.zeros((2, 2, 2, 5), dtype=torch.int64)
        want[:, 0, 0] = 7
        self.assertEqual(out.tolist(), want.tolist())

    @pytest.mark.cpu_only
    def test_atomics_keep_their_lanes_beside_an_index_tensor_of_one_element(self):
        """An index tensor of one element and two dims is an integer only
        where the lanes raise.  Where they run, the layout is the compiled
        one and stays: between two ranges the three index tensors broadcast
        and name the diagonal, and a column of one element beside a tile
        keeps its dims for a value of that shape."""
        kernel = helion.kernel(
            _atomics_beside_an_index_tensor_of_one_element,
            ref_mode=helion.RefMode.EAGER,
        )
        one = torch.zeros((1, 1), dtype=torch.int64)
        x = torch.arange(6, dtype=torch.int32).reshape(2, 3)
        out = kernel(
            torch.zeros((2, 1, 2), dtype=torch.int32), x, one, "between two ranges"
        )
        self.assertEqual(out.tolist(), [[[5, 0]], [[0, 5]]])
        out = kernel(torch.zeros((2, 3), dtype=torch.int32), x, one, "a column")
        self.assertEqual(out.tolist(), x.tolist())

    @pytest.mark.cpu_only
    def test_atomics_without_a_layout_combine_repeated_elements(self):
        """Where the atomics index as a subscript does, they still update
        lane by lane: the lanes that name one element all apply, and each
        returns the value it replaced.  Three rows that are all row 0 flip
        each element three times."""
        kernel = helion.kernel(
            _atomic_xor_of_repeated_rows_through_none, ref_mode=helion.RefMode.EAGER
        )
        old = torch.full((3, 2, 1), -1, dtype=torch.int32)
        out = kernel(
            torch.zeros((1, 2, 2), dtype=torch.int32),
            old,
            torch.tensor([[0], [0], [0]]),
            torch.tensor([[0, 1]]),
        )
        self.assertEqual(out.tolist(), [[[1, 0], [1, 0]]])
        self.assertEqual(old.tolist(), [[[0], [0]], [[1], [1]], [[0], [0]]])

    @pytest.mark.cpu_only
    def test_index_tensors_beside_a_mask_pair_as_in_eager_indexing(self):
        """Two 1-D index tensors beside a mask are paired element by element,
        as eager indexing pairs them, in a subscript store and load.  Without
        a mask they are a product, the compiled layout; compiled code refuses
        a mask in an index, so there is no layout of its own to follow.  (An
        atomic reads a bool index tensor as the offsets 0 and 1.)"""
        kernel = helion.kernel(
            _through_a_mask_beside_two_index_tensors, ref_mode=helion.RefMode.EAGER
        )
        mask = torch.tensor([True, False])
        r = torch.tensor([2, 0])
        c = torch.tensor([1, 0])
        want = torch.arange(12, dtype=torch.int32).reshape(2, 3, 2)
        want[0, 2, 1] = 5
        want[0, 0, 0] = 5
        out = kernel(
            torch.arange(12, dtype=torch.int32).reshape(2, 3, 2),
            torch.zeros(2, dtype=torch.int32),
            mask,
            r,
            c,
            "store",
        )
        self.assertEqual(out.tolist(), want.tolist())
        got = torch.zeros(2, dtype=torch.int32)
        kernel(
            torch.arange(12, dtype=torch.int32).reshape(2, 3, 2),
            got,
            mask,
            r,
            c,
            "load",
        )
        self.assertEqual(got.tolist(), [5, 0])

    @pytest.mark.cpu_only
    def test_atomics_without_a_layout_skip_a_lane_out_of_range(self):
        """Where the atomics index as a subscript does, a lane with an
        element of a gathered index out of range stores nothing and returns
        the edge element that a load reads for it, and the lanes in range
        are stored.  Below zero the lane is clamped onto column 0, which a
        lane in range names: that store stays."""
        kernel = helion.kernel(
            _atomic_xchg_through_a_gathered_row, ref_mode=helion.RefMode.EAGER
        )
        r = torch.tensor([[0], [1]])
        want = torch.arange(12, dtype=torch.int32).reshape(2, 3, 2)
        want[:, 0, 0] = 5
        for cols, edge in (([[0, 5]], [4, 10]), ([[0, -1]], [0, 6])):
            with self.subTest(cols=cols):
                old = torch.full((2, 2, 1), -1, dtype=torch.int32)
                out = kernel(
                    torch.arange(12, dtype=torch.int32).reshape(2, 3, 2),
                    old,
                    r,
                    torch.tensor(cols),
                )
                self.assertEqual(out.tolist(), want.tolist())
                self.assertEqual(old.tolist(), [[[0], [edge[0]]], [[6], [edge[1]]]])

    @pytest.mark.cpu_only
    def test_atomics_without_a_layout_skip_a_lane_out_of_range_before_none(self):
        """As above with the element out of range in the index tensor in
        front of the ``None``."""
        kernel = helion.kernel(
            _atomic_xchg_through_a_gathered_row, ref_mode=helion.RefMode.EAGER
        )
        old = torch.full((2, 2, 1), -1, dtype=torch.int32)
        out = kernel(
            torch.arange(12, dtype=torch.int32).reshape(2, 3, 2),
            old,
            torch.tensor([[0], [5]]),
            torch.tensor([[0, 1]]),
        )
        want = torch.arange(12, dtype=torch.int32).reshape(2, 3, 2)
        want[0, :2, 0] = 5
        self.assertEqual(out.tolist(), want.tolist())
        self.assertEqual(old.tolist(), [[[0], [2]], [[6], [8]]])

    @pytest.mark.cpu_only
    def test_atomics_where_lanes_share_an_element(self):
        """Lanes that name one element of the target update it in turn, each
        finding what the lanes before it left, as the compiled atomics do:
        through a dim of stride 0, whose view a setitem refuses (more than
        one element of the written-to tensor refers to a single memory
        location), through strides that overlap, where it keeps one lane's
        update, and through either beside an index tensor."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def add(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            prev = torch.empty_like(x)
            for tile_r, tile_c in hl.tile([x.size(0), x.size(1)]):
                prev[tile_r, tile_c] = hl.atomic_add(
                    out, [tile_r, tile_c], x[tile_r, tile_c]
                )
            return prev

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def max_cas(
            x: torch.Tensor, top: torch.Tensor, swap: torch.Tensor
        ) -> torch.Tensor:
            prev = torch.empty_like(x)
            for tile_r, tile_c in hl.tile([x.size(0), x.size(1)]):
                hl.atomic_max(top, [tile_r, tile_c], x[tile_r, tile_c])
                prev[tile_r, tile_c] = hl.atomic_cas(
                    swap, [tile_r, tile_c], 0.0, x[tile_r, tile_c]
                )
            return prev

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def max_rows(
            x: torch.Tensor, rows: torch.Tensor, top: torch.Tensor
        ) -> torch.Tensor:
            for tile_r, tile_c in hl.tile([x.size(0), x.size(1)]):
                hl.atomic_max(top, [rows[tile_r], tile_c], x[tile_r, tile_c])
            return top

        def shared(size: int, stride: tuple[int, int]) -> torch.Tensor:
            return torch.zeros(size).as_strided((4, 2), stride)

        out = shared(4, (1, 0))
        prev = add(torch.ones(4, 2), out)
        torch.testing.assert_close(out[:, 0], torch.full((4,), 2.0), rtol=0, atol=0)
        torch.testing.assert_close(prev, torch.tensor([[0.0, 1.0]] * 4))
        out = shared(5, (1, 1))
        add(torch.ones(4, 2), out)
        torch.testing.assert_close(
            out.as_strided((5,), (1,)), torch.tensor([1.0, 2.0, 2.0, 2.0, 1.0])
        )
        # atomic_cas swaps on a row's first lane, whose value its second finds.
        x = torch.tensor([[1.0, 5.0], [6.0, 2.0], [3.0, 7.0], [8.0, 4.0]])
        top, swap = shared(4, (1, 0)), shared(4, (1, 0))
        prev = max_cas(x, top, swap)
        torch.testing.assert_close(top[:, 0], x.amax(1), rtol=0, atol=0)
        torch.testing.assert_close(swap[:, 0], x[:, 0], rtol=0, atol=0)
        torch.testing.assert_close(prev, torch.stack([torch.zeros(4), x[:, 0]], 1))
        top = shared(4, (1, 0))
        max_rows(x, torch.arange(4), top)
        torch.testing.assert_close(top[:, 0], x.amax(1), rtol=0, atol=0)

    @pytest.mark.cpu_only
    def test_atomics_at_an_index_tensor_that_repeats_an_element(self):
        """At an index tensor that names one element four times, each lane's
        atomic finds what the lanes before it left: atomic_max keeps the
        largest value, and atomic_xchg returns the chain of the values it
        swapped in, where one setitem keeps one lane's value and returns the
        element's first one to every lane."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def at(
            x: torch.Tensor, index: torch.Tensor, top: torch.Tensor, swap: torch.Tensor
        ) -> torch.Tensor:
            prev = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                hl.atomic_max(top, [index[tile]], x[tile])
                prev[tile] = hl.atomic_xchg(swap, [index[tile]], x[tile])
            return prev

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def add_at(
            x: torch.Tensor, index: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            prev = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                prev[tile] = hl.atomic_add(out, [index[tile], None], x[tile][:, None])[
                    :, 0
                ]
            return prev

        x = torch.tensor([4.0, 1.0, 3.0, 2.0])
        top, swap = torch.zeros(1), torch.zeros(1)
        prev = at(x, torch.zeros(4, dtype=torch.int64), top, swap)
        torch.testing.assert_close(top, torch.tensor([4.0]), rtol=0, atol=0)
        torch.testing.assert_close(swap, torch.tensor([2.0]), rtol=0, atol=0)
        torch.testing.assert_close(prev, torch.tensor([0.0, 4.0, 1.0, 3.0]))
        # Beside a None, an index tensor's lanes add in turn as well.
        out = torch.zeros(2)
        prev = add_at(torch.ones(4), torch.tensor([0, 0, 1, 0]), out)
        torch.testing.assert_close(out, torch.tensor([3.0, 1.0]), rtol=0, atol=0)
        torch.testing.assert_close(prev, torch.tensor([0.0, 1.0, 0.0, 2.0]))
        # A floating add rounds after each lane, as each atomic does: four adds
        # of 1 to 2**24 each round back to 2**24, where adding their sum, 4,
        # would not.
        out = torch.full((1,), 2.0**24)
        prev = add_at(torch.ones(4), torch.zeros(4, dtype=torch.int64), out)
        torch.testing.assert_close(out, torch.full((1,), 2.0**24), rtol=0, atol=0)
        torch.testing.assert_close(prev, torch.full((4,), 2.0**24), rtol=0, atol=0)

    @pytest.mark.cpu_only
    def test_atomic_index_forms_beside_shared_elements(self):
        """Index forms beside the shared elements: an index tensor's elements
        out of range leave their lanes out, the negative ones too, as a
        subscript store does; a one-element index tensor beside another
        keeps its dim, as in compiled code; a number and a ``None`` beside the
        tiles of a view whose rows share an element."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def at(x: torch.Tensor, index: torch.Tensor, top: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(x.size(0)):
                hl.atomic_max(top, [index[tile]], x[tile])
            return top

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def at_row(
            x: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor, top: torch.Tensor
        ) -> torch.Tensor:
            total = torch.empty_like(x[:, 0])
            for tile_r, tile_c in hl.tile([x.size(0), x.size(1)]):
                prev = hl.atomic_max(
                    top, [rows[tile_r], cols[tile_c]], x[tile_r, tile_c]
                )
                total[tile_r] = prev.sum(1)
            return total

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def numbers(
            x: torch.Tensor, out: torch.Tensor, flat: torch.Tensor
        ) -> torch.Tensor:
            prev = torch.empty_like(x)
            for tile_r, tile_c in hl.tile(x.size()):
                ones = x[tile_r, tile_c]
                prev[tile_r, tile_c] = hl.atomic_add(out, [0, tile_r, tile_c], ones)
                hl.atomic_add(flat, [tile_r, None, tile_c], ones[:, None, :])
            return prev

        x = torch.tensor([1.0, 2.0, 3.0])
        out = at(x, torch.tensor([0, 5, 1]), torch.zeros(2))
        torch.testing.assert_close(out, torch.tensor([1.0, 3.0]), rtol=0, atol=0)
        out = at(x, torch.tensor([0, -1, 1]), torch.zeros(3))
        torch.testing.assert_close(out, torch.tensor([1.0, 3.0, 0.0]), rtol=0, atol=0)
        x = torch.arange(1.0, 9.0).view(1, 8)
        top = torch.full((2, 8), 1.0)
        total = at_row(x, torch.tensor([1]), torch.arange(8), top)
        torch.testing.assert_close(top[1], x[0], rtol=0, atol=0)
        torch.testing.assert_close(total, torch.tensor([8.0]), rtol=0, atol=0)
        # A number and a None beside the tiles of a view whose rows share an
        # element: the lanes of a row still add in turn.
        base, flat = torch.zeros(4), torch.zeros(4)
        prev = numbers(
            torch.ones(4, 3),
            base.as_strided((2, 4, 3), (0, 1, 0)),
            flat.as_strided((4, 3), (1, 0)),
        )
        torch.testing.assert_close(base, torch.full((4,), 3.0), rtol=0, atol=0)
        torch.testing.assert_close(flat, torch.full((4,), 3.0), rtol=0, atol=0)
        expected = torch.tensor([0.0, 1.0, 2.0]).expand(4, 3)
        torch.testing.assert_close(prev, expected, rtol=0, atol=0)

    @pytest.mark.cpu_only
    def test_atomic_values_take_the_targets_dtype_and_lanes(self):
        """The atomics convert their values to the target's dtype, cut them to
        the lanes where a tile's padded value runs past them (blocks of 4 over
        a 2 x 3 target), take a bool index tensor as offsets, refuse a float
        one and take unsigned targets, whether they take the lanes in turn or
        in one setitem."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def max_into(x: torch.Tensor, top: torch.Tensor) -> torch.Tensor:
            for tile_r, tile_c in hl.tile([x.size(0), x.size(1)]):
                hl.atomic_max(top, [tile_r, tile_c], x[tile_r, tile_c])
            return top

        @helion.kernel(ref_mode=helion.RefMode.EAGER, static_shapes=True)
        def add_ones(out: torch.Tensor) -> torch.Tensor:
            for row, col in hl.tile(out.size(), block_size=[4, 4]):
                ones = hl.full([row.block_size, col.block_size], 1.0, out.dtype)
                hl.atomic_add(out, [row, col], ones)
            return out

        @helion.kernel(ref_mode=helion.RefMode.EAGER, static_shapes=True)
        def max_ones(out: torch.Tensor) -> torch.Tensor:
            for row, col in hl.tile(out.size(), block_size=[4, 4]):
                ones = hl.full([row.block_size, col.block_size], 1.0, out.dtype)
                hl.atomic_max(out, [row, col], ones)
            return out

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def numbers_into(out: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(out.size(0)):
                hl.atomic_and(out, [tile], 0xFFFFFFFF)
                hl.atomic_max(out, [tile], 2**32 + 1)
            return out

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def too_long_max(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(x.size(0)):
                hl.atomic_max(out, [tile, slice(None)], x[tile, :])
            return out

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def too_long_add(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(x.size(0)):
                hl.atomic_add(out, [tile, slice(None)], x[tile, :])
            return out

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def too_long_at(idx: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(idx.size(0)):
                hl.atomic_max(out, [idx[tile]], hl.full([3], 1.0, out.dtype))
            return out

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def cas_at(out: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(out.size(0)):
                hl.atomic_cas(out, [tile], expected[tile], 5)
            return out

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def max_at(
            x: torch.Tensor, index: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            for tile in hl.tile(x.size(0)):
                hl.atomic_max(out, [index[tile]], x[tile])
            return out

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def add_at(
            x: torch.Tensor, index: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            for tile in hl.tile(x.size(0)):
                hl.atomic_add(out, [index[tile]], x[tile])
            return out

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def add_tiles(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(x.size(0)):
                hl.atomic_add(out, [tile], x[tile])
            return out

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def xchg_at(
            x: torch.Tensor, index: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            prev = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                prev[tile] = hl.atomic_xchg(out, [index[tile]], x[tile])
            return prev

        for dtype, wide in ((torch.float32, torch.float64), (torch.int32, torch.int64)):
            with self.subTest(dtype=dtype):
                x = torch.tensor([[1, 5], [6, 2], [3, 7], [8, 4]], dtype=wide)
                top = torch.zeros(5, dtype=dtype)
                max_into(x, top.as_strided((4, 2), (1, 1)))
                expected = torch.tensor([1, 6, 3, 8, 4], dtype=dtype)
                torch.testing.assert_close(top, expected, rtol=0, atol=0)
        out = torch.zeros(8)
        add_ones(out.as_strided((2, 3), (3, 2)))
        expected = torch.tensor([1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0])
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        # The other atomics cut a padded value too, with one setitem or not.
        for out in (torch.zeros(2, 3), torch.zeros(2).as_strided((2, 3), (1, 0))):
            with self.subTest(stride=out.stride()):
                max_ones(out)
                torch.testing.assert_close(out, torch.ones(2, 3), rtol=0, atol=0)
        # A value converts to the target's dtype before it meets the element,
        # whatever the index: 2**32 + 1 is 1 to int32, under 7.
        wide = torch.full((4, 2), 2**32 + 1, dtype=torch.int64)
        for out in (
            torch.full((4, 2), 7, dtype=torch.int32),
            torch.full((1,), 7, dtype=torch.int32).as_strided((4, 2), (0, 0)),
        ):
            with self.subTest(stride=out.stride()):
                max_into(wide, out)
                torch.testing.assert_close(out, torch.full_like(out, 7))
        # So does a Python integer past the target's range: 0xFFFFFFFF is an
        # int32 -1, and 2**32 + 1 an int32 1.
        out = torch.full((2,), 7, dtype=torch.int32)
        numbers_into(out)
        torch.testing.assert_close(out, torch.full((2,), 7, dtype=torch.int32))
        # A value that runs past the lanes along a slice, not a tile's
        # padding, is refused, as compiled code refuses it.
        for op in (too_long_max, too_long_add):
            with self.subTest(op=op.fn.__name__), self.assertRaises(RuntimeError):
                op(torch.ones(2, 3), torch.zeros(2, 2))
        # Along an index tensor too: a value is cut only along a tile's slice.
        with self.assertRaises(RuntimeError):
            too_long_at(torch.arange(2), torch.zeros(4))
        # The expected value converts too: an int64 2**32 + 1 is an int32 1.
        ints = torch.tensor([1, 2], dtype=torch.int32)
        cas_at(ints, torch.tensor([2**32 + 1, 3]))
        torch.testing.assert_close(ints, torch.tensor([5, 2], dtype=torch.int32))
        # A float index tensor is refused, as PyTorch refuses it.
        with self.assertRaises(IndexError):
            max_at(torch.ones(2), torch.tensor([0.7, 1.9]), torch.zeros(2))
        # A bool index tensor is the offsets 0 and 1, as compiled code takes it.
        x = torch.tensor([1.0, 2.0, 3.0, 4.0])
        out = torch.zeros(4)
        max_at(x, torch.tensor([True, False, True, True]), out)
        torch.testing.assert_close(out, torch.tensor([2.0, 4.0, 0.0, 0.0]))
        # An unsigned target adds, and takes its lanes in turn, as well.
        three = torch.tensor([1, 2, 3], dtype=torch.uint32)
        total = add_at(
            three, torch.tensor([0, 1, 0]), torch.zeros(2, dtype=torch.uint32)
        )
        self.assertEqual(total.tolist(), [4, 2])
        total = add_tiles(three, torch.ones(3, dtype=torch.uint32))
        self.assertEqual(total.tolist(), [2, 3, 4])
        top = torch.zeros(1, dtype=torch.uint32)
        index = torch.zeros(4, dtype=torch.int64)
        x = torch.tensor([4, 1, 3, 2], dtype=torch.uint32)
        prev = xchg_at(x, index, top)
        self.assertEqual(top.tolist(), [2])
        self.assertEqual(prev.tolist(), [0, 4, 1, 3])

    @pytest.mark.cpu_only
    def test_subscript_store_trims_overrunning_tile(self):
        """A tile that runs past the stored tensor still stores the elements
        inside it when it sits between two index tensors, as it does in a
        store to tiles alone."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def fn(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            for tile_p, tile_h, tile_w in hl.tile([x.size(0), x.size(1), x.size(2)]):
                out[tile_p.index, tile_h, tile_w.index] = x[tile_p, tile_h, tile_w]
            return out

        x = torch.randn(2, 3, 4)
        torch.testing.assert_close(
            fn(x, torch.zeros(2, 2, 4)), x[:, :2, :], rtol=0, atol=0
        )

    @pytest.mark.cpu_only
    def test_store_leaves_out_index_elements_out_of_range(self):
        """A store in a device loop does not store the elements whose index
        is out of range, and they do not disturb a store to the edge element
        they were clamped to.  Compiled code has no mask for them: it stores
        them outside the tensor."""
        kernel = helion.kernel(
            _out_of_range_store_forms,
            static_shapes=True,
            ref_mode=helion.RefMode.EAGER,
        )
        x = torch.randn(2, 5)
        # The last column, one past it (on the last when clamped), one before
        # the first (on the first, which nothing else stores) and two others.
        idx = torch.tensor([3, 4, -1, 2, 1])
        for form in (
            "subscript",
            "new_axis",
            "subscript_scalar",
            "cartesian",
            "store",
            "store_scalar",
        ):
            with self.subTest(form=form):
                expected = torch.full((2, 4), -7.0)
                for lane, col in enumerate(idx.tolist()):
                    if 0 <= col < 4:
                        expected[:, col] = 1.5 if "scalar" in form else x[:, lane]
                out = kernel(torch.full((2, 4), -7.0), x, idx, form)
                torch.testing.assert_close(out, expected, rtol=0, atol=0)

    @pytest.mark.cpu_only
    def test_reshape_and_random_like_take_input_by_keyword(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty(2, 8)
            for t in hl.tile(8, block_size=4):
                row = torch.reshape(input=x[t], shape=(t,))
                out[0, t] = torch.rand_like(input=row)
                out[1, t] = torch.randn_like(input=row)
            return out

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(41)
            y = read(torch.zeros(8))
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue(((y[0] >= 0) & (y[0] < 1)).all())
        self.assertFalse(torch.equal(y[0], y[1]))

    @pytest.mark.cpu_only
    @unittest.skipUnless(
        hasattr(torch.ops.aten.rand_like, "generator"), "requires rand_like.generator"
    )
    def test_keyword_input_aliases_and_generators(self):
        x = torch.empty(6)
        generator = torch.Generator().manual_seed(7)
        expected = torch.Generator().manual_seed(7)
        with RefModeTorchFunctionMode():
            a = torch.rand_like(x=x, generator=generator)
            b = torch.randn_like(a=x, generator=generator)
            c = torch.rand(size=(6,), generator=generator)
            d = torch.randn(6, generator=generator)
            shaped = torch.reshape(x1=a, shape=(2, 3))
        torch.testing.assert_close(a, torch.rand_like(x, generator=expected))
        torch.testing.assert_close(b, torch.randn_like(x, generator=expected))
        torch.testing.assert_close(c, torch.rand(6, generator=expected))
        torch.testing.assert_close(d, torch.randn(6, generator=expected))
        torch.testing.assert_close(shaped, a.reshape(2, 3))

    @pytest.mark.cpu_only
    def test_random_out_and_default_generator_preserve_seed_replay(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(
            x: torch.Tensor, form: hl.constexpr
        ) -> tuple[torch.Tensor, torch.Tensor]:
            first = torch.empty_like(x)
            if form == "out":
                returned = torch.rand(8, out=first)
                assert returned is first
            elif form == "default":
                first = torch.rand(8, generator=torch.default_generator)
            else:
                first = torch.rand(8)
            second = torch.rand_like(input=x)
            return first, second

        with torch.random.fork_rng(devices=[]):
            x = torch.zeros(8)
            draws = []
            for form in ("plain", "out", "default"):
                torch.random.default_generator.manual_seed(41)
                first, second = read(x, form)
                draws.append((first, second, torch.random.get_rng_state()))
            torch.testing.assert_close(draws[1], draws[0])
            torch.testing.assert_close(draws[2], draws[0])

    @pytest.mark.cpu_only
    def test_reference_random_accepts_python_scalar_dtype(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return (
                torch.rand(8, dtype=float, out=x),
                torch.randn(8, dtype=float),
                torch.rand_like(input=x, dtype=float),
            )

        with torch.random.fork_rng(devices=[]):
            out = torch.zeros(8, dtype=torch.float64)
            draws = read(out)
            self.assertIs(draws[0], out)
            for draw in draws:
                self.assertEqual(draw.dtype, torch.float64)
                self.assertTrue(torch.isfinite(draw).all())

    @pytest.mark.cpu_only
    def test_independent_cpu_generator_does_not_advance_default(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x: torch.Tensor) -> torch.Tensor:
            generator = torch.Generator().manual_seed(23)
            return torch.rand(x.shape, generator=generator)

        state = torch.random.get_rng_state()
        y = read(torch.zeros(8))
        torch.testing.assert_close(
            y, torch.rand(8, generator=torch.Generator().manual_seed(23))
        )
        torch.testing.assert_close(torch.random.get_rng_state(), state)

    @pytest.mark.cpu_only
    def test_random_out_checks_arguments_before_drawing(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x: torch.Tensor, key: hl.constexpr) -> torch.Tensor:
            if key == "dtype":
                return torch.rand(8, dtype=torch.float32, out=x)
            if key == "device":
                return torch.rand(8, device=torch.device("meta"), out=x)
            return torch.rand(8, layout=torch.sparse_coo, out=x)

        with torch.random.fork_rng(devices=[]):
            state = torch.random.get_rng_state()
            x = torch.zeros(8, dtype=torch.float64)
            for key in ("dtype", "layout", "device"):
                with self.assertRaisesRegex(RuntimeError, key):
                    read(x, key)
                torch.testing.assert_close(torch.random.get_rng_state(), state)
                torch.testing.assert_close(x, torch.zeros_like(x))

    @unittest.skipUnless(
        DEVICE.type == "cuda" and torch.version.hip is None, "CUDA RNG"
    )
    def test_accelerator_generator_cannot_alias_seed_replay(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x: torch.Tensor, alias: hl.constexpr) -> torch.Tensor:
            generator = torch.cuda.default_generators[x.device.index]
            if alias:
                generator = generator.graphsafe_get_state()
            return torch.rand_like(input=x, generator=generator)

        x = torch.zeros(8, device=DEVICE)
        if not hasattr(torch.ops.aten.rand_like, "generator"):
            self.skipTest("requires rand_like.generator")
        self.assertEqual(read(x, False).shape, x.shape)
        with self.assertRaisesRegex(NotImplementedError, "seed replay"):
            read(x, True)

    @pytest.mark.cpu_only
    def test_keyword_reshape_refuses_a_partial_tile(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros(3)
            for t in hl.tile(3, block_size=4):
                out[t] = torch.reshape(input=x[t, :], shape=(t, -1)).sum(-1)
            return out

        with self.assertRaisesRegex(NotImplementedError, "partial tile"):
            read(torch.arange(24.0).reshape(3, 8))

    @pytest.mark.cpu_only
    def test_mm_with_bias_keywords_and_output(self):
        a = torch.arange(4, dtype=torch.float32).reshape(2, 2)
        b = a.unsqueeze(0)
        with RefModeTorchFunctionMode():
            result = torch.addmm(input=a, mat1=a, mat2=a)
            dest = torch.empty_like(b)
            written = torch.baddbmm(b, batch1=b, batch2=b, alpha=2, out=dest)
        torch.testing.assert_close(result, torch.addmm(a, a, a))
        self.assertIs(written, dest)
        torch.testing.assert_close(dest, torch.baddbmm(b, b, b, alpha=2))

    @unittest.skipUnless(
        DEVICE.type == "cuda"
        and hasattr(torch.ops.aten.addmm, "dtype")
        and hasattr(torch.ops.aten.baddbmm, "dtype"),
        "requires CUDA out_dtype",
    )
    def test_mm_with_bias_output_dtype(self):
        a = torch.ones(2, 2, dtype=torch.float16, device=DEVICE)
        b = a.unsqueeze(0)
        with RefModeTorchFunctionMode():
            result = torch.addmm(a, mat1=a, mat2=a, out_dtype=torch.float32)
            positional = torch.addmm(a, a, a, torch.float32)
            mixed = torch.addmm(x=a.float(), mat1=a, mat2=a)
            batched = torch.baddbmm(
                input=b, batch1=b, batch2=b, out_dtype=torch.float32
            )
        torch.testing.assert_close(result, torch.full_like(a, 3.0, dtype=torch.float32))
        torch.testing.assert_close(positional, result)
        torch.testing.assert_close(mixed, result)
        torch.testing.assert_close(batched, result.unsqueeze(0))

    @unittest.skipUnless(DEVICE.type == "cuda", "requires CUDA")
    def test_half_product_does_not_overflow_before_adding_bias(self):
        a = torch.full((16, 16), 64.0, dtype=torch.float16, device=DEVICE)
        bias = torch.full_like(a, -32768.0)

        def check() -> None:
            with RefModeTorchFunctionMode():
                single = torch.addmm(input=bias, mat1=a, mat2=a)
                batch = a.unsqueeze(0)
                batched = torch.baddbmm(bias.unsqueeze(0), batch, batch)
                mixed = torch.baddbmm(bias.float().unsqueeze(0), batch, batch)
                legacy = torch.addmm(1, bias, a, a)
                legacy_scaled = torch.baddbmm(
                    0.25, bias.unsqueeze(0), 0.5, batch1=batch, batch2=batch
                )
                scaled = torch.baddbmm(
                    input=bias.unsqueeze(0),
                    batch1=a.unsqueeze(0),
                    batch2=a.unsqueeze(0),
                    alpha=0.5,
                    beta=0.25,
                )
            torch.testing.assert_close(single, -bias)
            torch.testing.assert_close(batched, -bias[None])
            torch.testing.assert_close(mixed, -bias[None].float())
            torch.testing.assert_close(legacy, single)
            torch.testing.assert_close(scaled, torch.full_like(batched, 24576.0))
            torch.testing.assert_close(legacy_scaled, scaled)

        check()
        matmul = torch.backends.cuda.matmul
        if torch.version.hip is None and hasattr(matmul, "allow_fp16_accumulation"):
            # Reproduce the H100 overflow on devices whose default GEMM
            # algorithm would otherwise happen to keep the product finite.
            saved = matmul.allow_fp16_accumulation
            try:
                matmul.allow_fp16_accumulation = True
                with torch.autocast("cuda", dtype=torch.float16):
                    check()
            finally:
                matmul.allow_fp16_accumulation = saved

    @pytest.mark.cpu_only
    def test_half_dot_does_not_overflow_before_adding_the_accumulator(self):
        """``hl.dot`` adds to an fp16 accumulator in fp32, under autocast as well."""

        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def add(a: torch.Tensor, acc: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(acc)
            for i in hl.tile(a.size(0)):
                out[i, :] = hl.dot(a[i, :], a[:, :], acc=acc[i, :])
            return out

        # The product is 65612.5, and 65522 with factors rounded to bf16.
        a = torch.full((32, 32), 45.28125, dtype=torch.float16)
        acc = torch.full_like(a, -32768.0)
        for enabled in (False, True):
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled):
                out = add(a, acc)
            self.assertTrue(torch.equal(out, torch.full_like(a, 32832.0)))

    @pytest.mark.cpu_only
    def test_factories_take_size_by_keyword(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros(size=x.shape)
            for t in hl.tile(x.size(0), block_size=4):
                out[t] = torch.ones(size=[4]) + torch.full(size=(t,), fill_value=2.0)
            return out

        torch.testing.assert_close(read(torch.zeros(8)), torch.full((8,), 3.0))
        with self.assertRaisesRegex(NotImplementedError, "partial tile"):
            read(torch.zeros(7))

    @pytest.mark.cpu_only
    def test_masked_load_from_empty_dim_reads_zeros(self):
        """A masked load whose index tensor or integer addresses a dim of
        size zero masks every element, and reads zeros rather than failing to
        gather from the empty dim, as compiled code does."""
        kernel = helion.kernel(
            _empty_source_load_forms,
            static_shapes=True,
            ref_mode=helion.RefMode.EAGER,
        )
        a = torch.empty(0, 8)
        for form in ("cartesian", "broadcast"):
            with self.subTest(form=form):
                torch.testing.assert_close(
                    kernel(a, 4, form), torch.zeros(4, 8), rtol=0, atol=0
                )
        integer = helion.kernel(
            _empty_source_integer_load,
            static_shapes=True,
            ref_mode=helion.RefMode.EAGER,
        )
        for form, shape in (
            ("cartesian", (0, 0)),
            ("cartesian", (0, 8)),
            ("broadcast", (0, 0, 0)),
            ("broadcast", (0, 4, 8)),
        ):
            with self.subTest(form=f"integer_{form}", shape=shape):
                torch.testing.assert_close(
                    integer(torch.empty(shape), 4, 8, form),
                    torch.zeros(4, 8),
                    rtol=0,
                    atol=0,
                )

    @pytest.mark.cpu_only
    def test_zero_dim_index_takes_no_dim_in_hl_load_and_hl_store(self):
        """A 0-d index tensor indexes as the integer it holds, which takes no
        dim of the indexed elements, in ``hl.load`` and ``hl.store`` as in a
        subscript.  The two laid it out as an index tensor, with a dim of one
        element.  Ahead of a tile that dim broadcast away; behind a tile,
        beside a slice and beside a ``None`` the elements had another shape
        than the stored value or the load's target (six columns of one
        element for six elements), and the statement raised.  An index
        outside ``[0, size)`` is an element out of range, one below zero too
        (``KNOWN_GAPS.md``, ``index-tensor-out-of-bounds``; the next test
        holds it under a mask), so the accesses are asked at indices inside
        their dim here."""
        kernel = helion.kernel(
            _zero_dim_index_without_a_dim_forms,
            static_shapes=True,
            ref_mode=helion.RefMode.EAGER,
        )
        shapes = {
            "behind a tile": ((6, 4), lambda x, i: x[:, i]),
            "beside a slice": ((5, 4, 6), lambda x, i: x[:, i]),
            "beside a None": ((4, 6), lambda x, i: x[i : i + 1]),
        }
        for form, (shape, elements) in shapes.items():
            for access in ("load", "masked_load", "store", "masked_store"):
                # In the dim of 4: its second element as a host tensor, and
                # its last one loaded.
                for value, loaded in ((1, False), (3, True)):
                    with self.subTest(form=form, access=access, value=value):
                        x = torch.randn(shape)
                        expected = x.clone()
                        chosen = elements(expected, value % 4)
                        v = torch.randn(chosen.shape)
                        if access == "load":
                            expected = chosen.clone()
                        elif access == "masked_load":
                            expected = torch.where(v > 0, chosen, 0.0)
                        elif access == "store":
                            chosen.copy_(v)
                        else:
                            chosen.copy_(torch.where(v > 0, v, chosen))
                        s = torch.tensor([value] if loaded else value)
                        out = kernel(x, v, s, form, access)
                        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    @pytest.mark.cpu_only
    def test_zero_dim_index_out_of_range_under_a_mask_masks_the_access(self):
        """Under an ``extra_mask`` a 0-d index tensor outside ``[0, size)`` is
        an element out of range, one below zero too: the masked load reads
        zeros and the masked store stores nothing, wherever the index stands.
        The two did so only with the index ahead of a tile.  Behind a tile,
        beside a slice and beside a ``None`` the masked load raised for the
        shape of its result (a mask of six elements against six columns of
        one), and beside a ``None`` the masked store raised as well."""
        kernel = helion.kernel(
            _zero_dim_index_without_a_dim_forms,
            static_shapes=True,
            ref_mode=helion.RefMode.EAGER,
        )
        shapes = {
            "behind a tile": ((6, 4), (6,)),
            "beside a slice": ((5, 4, 6), (5, 6)),
            "beside a None": ((4, 6), (1, 6)),
        }
        for form, (shape, value_shape) in shapes.items():
            for access in ("masked_load", "masked_store"):
                # Below zero, where an integer would count from the end, and
                # past the end of the dim of 4; as a host tensor and loaded.
                for value, loaded in ((-1, False), (-4, True), (4, False)):
                    with self.subTest(form=form, access=access, value=value):
                        x = torch.randn(shape)
                        before = x.clone()
                        # The mask ``v > 0`` is true from the fourth element on.
                        count = torch.Size(value_shape).numel()
                        v = (torch.arange(count) - 2.0).reshape(value_shape)
                        s = torch.tensor([value] if loaded else value)
                        out = kernel(x, v, s, form, access)
                        expected = (
                            torch.zeros(value_shape)
                            if access == "masked_load"
                            else before
                        )
                        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    @pytest.mark.cpu_only
    def test_store_mask_with_a_leading_dim_of_one_element(self):
        """``hl.store`` takes a mask that has dims of one element ahead of
        the stored elements' without them, as an assignment takes its value
        and as compiled code takes the mask.  It raised ``IndexError: too
        many indices`` where it selected the indices by the mask."""
        kernel = helion.kernel(
            _stores_under_a_mask_with_a_leading_dim, ref_mode=helion.RefMode.EAGER
        )
        x = torch.randn(48)
        w = torch.randn(6, 10)
        out, out2 = kernel(x, w)
        torch.testing.assert_close(out, torch.where(x > 0, x, 0.0), rtol=0, atol=0)
        torch.testing.assert_close(out2, torch.where(w > 0, w, 0.0), rtol=0, atol=0)

    def test_masked_store_value_with_leading_dims_of_one_element(self):
        """A masked ``hl.store`` takes a value that has dims of one element
        ahead of the stored elements' without them, as it takes its mask and
        as compiled code takes the value: a value read over dims of one
        element has them (``flags[row, :, :] + 1``).  The value is indexed
        with the mask, and the store raised ``shape mismatch`` on such a
        value.  The dims that a short subscript leaves alone stay the
        value's."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def store_tiles(out: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(out.size(0), block_size=4):
                first = tile.begin
                hl.store(
                    out,
                    [tile],
                    flags[first, :, :] + 1,
                    extra_mask=flags[first, :, :] > 3,
                )
            return out

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def store_at_loaded_rows(
            out: torch.Tensor, rows: torch.Tensor, flags: torch.Tensor
        ) -> torch.Tensor:
            # A 0-d index tensor beside a mask and a value of one dim.
            for tile in hl.tile(rows.size(0), block_size=1):
                row = tile.begin
                hl.store(
                    out,
                    [rows[row]],
                    flags[row, :, 0] + 1,
                    extra_mask=flags[row, :, 0] > 3,
                )
            return out

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def store_at_rows(out: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
            # No index tensor: the value of two dims of one element is one
            # element, under a 0-d mask.
            for tile in hl.tile(out.size(0), block_size=1):
                row = tile.begin
                hl.store(
                    out, [row], flags[row, :, :] + 1, extra_mask=flags[row, 0, 0] > 3
                )
            return out

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def store_rows(
            out: torch.Tensor, src: torch.Tensor, keep: torch.Tensor
        ) -> torch.Tensor:
            # Tiles of one row: the value's leading dim is a row of the
            # stored elements, and stays.
            for tile in hl.tile(out.size(0), block_size=1):
                hl.store(out, [tile], src[tile, :] + 1, extra_mask=keep[tile] > 0)
            return out

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def store_row_under_wide_mask(
            out: torch.Tensor, src: torch.Tensor, keep: torch.Tensor
        ) -> torch.Tensor:
            # No index tensor and a mask of two elements, which then are the
            # stored elements' dim: the value's row dim stays.
            for _ in hl.grid(1):
                hl.store(out, [0], src[:, :], extra_mask=keep[:] > 0)
            return out

        with assert_ref_eager_mode():
            flags = torch.arange(8, device=DEVICE, dtype=torch.int32)[:, None, None]
            first = torch.arange(8, device=DEVICE, dtype=torch.int32) // 4 * 4
            zeros = torch.zeros(8, device=DEVICE, dtype=torch.int32)
            torch.testing.assert_close(
                store_tiles(zeros.clone(), flags), torch.where(first > 3, first + 1, 0)
            )
            rows = torch.tensor([7, 5, 3, 1, 6, 4, 2, 0], device=DEVICE)
            expected = zeros.clone()
            expected[rows[4:]] = flags[4:, 0, 0] + 1
            torch.testing.assert_close(
                store_at_loaded_rows(zeros.clone(), rows, flags), expected
            )
            rows = torch.arange(8, device=DEVICE, dtype=torch.int32)
            torch.testing.assert_close(
                store_at_rows(zeros.clone(), flags), torch.where(rows > 3, rows + 1, 0)
            )
            src = torch.arange(32, device=DEVICE, dtype=torch.int32).reshape(8, 4)
            keep = torch.tensor([1, 0, 1, 1, 0, 0, 1, 0], device=DEVICE)
            torch.testing.assert_close(
                store_rows(torch.zeros_like(src), src, keep),
                torch.where(keep[:, None] > 0, src + 1, 0),
            )
            src = torch.tensor([[7, 0]], device=DEVICE, dtype=torch.int32)
            keep = torch.tensor([1, 0], device=DEVICE)
            torch.testing.assert_close(
                store_row_under_wide_mask(torch.zeros_like(src), src, keep), src
            )

    def test_load_mask_with_leading_dims_of_one_element(self):
        """A masked ``hl.load`` takes a mask that has dims of one element
        ahead of the loaded elements' without them, as the store takes its
        mask and as compiled code takes this one: the value has the
        elements' dims.  With the mask's dims it was ``[1, 4]`` beside a
        tile of four, and its sum over the first dim the four elements."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def sum_tiles(
            out: torch.Tensor, x: torch.Tensor, flags: torch.Tensor
        ) -> torch.Tensor:
            for tile in hl.tile(out.size(0), block_size=4):
                first = tile.begin
                kept = hl.load(x, [tile], extra_mask=flags[first, :, :] > 3)
                out[tile] = kept.sum(0)
            return out

        with assert_ref_eager_mode():
            x = torch.arange(1, 9, device=DEVICE, dtype=torch.int32)
            flags = torch.arange(8, device=DEVICE, dtype=torch.int32)[:, None, None]
            result = sum_tiles(torch.zeros_like(x), x, flags)
            # The first tile's mask does not hold; the second sums 5..8.
            expected = torch.tensor([0, 0, 0, 0, 26, 26, 26, 26], device=DEVICE)
            torch.testing.assert_close(result, expected.to(torch.int32))

    @pytest.mark.cpu_only
    def test_store_through_none_refuses_a_value_of_too_few_dims(self):
        """A ``None`` of the index adds a dim of one element to the elements
        a store writes.  A value of rows x 3 does not broadcast to rows x 1 x
        3 or rows x 3 x 1: eager PyTorch raises, and compiled code refuses
        the subscript (``RankMismatch``).  With the ``None`` taken out of the
        index (``positional_index``) the value would have the shape of the
        elements that are left and would be stored."""
        kernel = helion.kernel(
            _store_of_too_few_dims_through_none, ref_mode=helion.RefMode.EAGER
        )
        x = torch.arange(6, dtype=torch.int32).reshape(2, 3)
        for form in (
            "subscript, None in the middle",
            "subscript, None at the end",
            "hl.store, None in the middle",
            "hl.store through a tile",
        ):
            with (
                self.subTest(form=form),
                self.assertRaisesRegex(RuntimeError, "shape mismatch"),
            ):
                kernel(torch.zeros((2, 3), dtype=torch.int32), x, form)
        out = kernel(torch.zeros((2, 3), dtype=torch.int32), x, "the right shape")
        self.assertEqual(out.tolist(), x.tolist())

    @pytest.mark.cpu_only
    def test_index_tensor_behind_a_mask_of_two_dims(self):
        """A mask indexes as many dims as it has, so an index tensor behind a
        mask of two dims is bounded by the third dim: a load reads, and a
        store writes, the elements PyTorch indexes, with a dim left behind
        the index tensor, and a store leaves out a lane that is out of
        range.  (Compiled code refuses a mask in a device loop; reference
        mode indexes as PyTorch does.)"""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def fn(
            x: torch.Tensor,
            keep: torch.Tensor,
            shift: hl.constexpr,
            new_axis: hl.constexpr,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out = torch.zeros_like(x)
            read = torch.zeros([x.size(2), x.size(3)], dtype=x.dtype)
            for tile in hl.tile(x.size(2)):
                value = x[0, 1, tile, :]
                if new_axis:
                    read[None, tile, :] = x[None, keep, tile.index, :]
                    out[None, keep, tile.index + shift, :] = value[None]
                else:
                    read[tile, :] = x[keep, tile.index, :]
                    out[keep, tile.index + shift, :] = value
            return out, read

        x = torch.randn(2, 3, 5, 4)
        keep = torch.zeros(2, 3, dtype=torch.bool)
        keep[1, 2] = True
        columns = torch.arange(5)
        # Elements in range and one lane out of it, without and with a None
        # ahead of the mask.
        for shift, new_axis in ((0, False), (1, False), (0, True), (1, True)):
            with self.subTest(shift=shift, new_axis=new_axis):
                out, read = fn(x, keep, shift, new_axis)
                expected = torch.zeros_like(x)
                inside = columns + shift < 5
                expected[1, 2, columns[inside] + shift] = x[0, 1, inside]
                torch.testing.assert_close(out, expected, rtol=0, atol=0)
                torch.testing.assert_close(read, x[1, 2], rtol=0, atol=0)

    @pytest.mark.cpu_only
    def test_atomics_combine_lanes_with_the_same_index(self):
        """Lanes that index the same element each apply their update, as
        the lanes of compiled code do: the element holds the largest of
        their values after ``hl.atomic_max`` and their sum after
        ``hl.atomic_add``, with or without a ``None`` ahead of the index
        tensor."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def fn(
            idx: torch.Tensor,
            values: torch.Tensor,
            op: hl.constexpr,
            new_axis: hl.constexpr,
        ) -> torch.Tensor:
            out = torch.zeros([4], dtype=values.dtype)
            for tile in hl.tile(idx.size(0)):
                if new_axis:
                    index = [None, idx[tile]]
                    value = values[tile][None, :]
                else:
                    index = [idx[tile]]
                    value = values[tile]
                if op == "max":
                    hl.atomic_max(out, index, value)
                else:
                    hl.atomic_add(out, index, value)
            return out

        idx = torch.tensor([0, 2, 0, 3, 2, 0])
        values = torch.tensor([5.0, 1.0, 2.0, 4.0, 7.0, 3.0])
        expected = {
            "max": torch.tensor([5.0, 0.0, 7.0, 4.0]),
            "add": torch.tensor([10.0, 0.0, 8.0, 4.0]),
        }
        for op in ("max", "add"):
            for new_axis in (False, True):
                with self.subTest(op=op, new_axis=new_axis):
                    torch.testing.assert_close(
                        fn(idx, values, op, new_axis), expected[op], rtol=0, atol=0
                    )

    @pytest.mark.cpu_only
    def test_atomic_operands_take_the_target_dtype(self):
        """An atomic's operands are cast to the target's dtype, as compiled
        code casts them: ``hl.atomic_cas`` compares in that dtype (a float64
        ``expected`` just above one equals the float32 one), also lane by
        lane through an index tensor, where each lane's operands are
        scalars, and ``hl.atomic_max`` takes float64 values."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def fn(
            out: torch.Tensor, operand: torch.Tensor, form: hl.constexpr
        ) -> torch.Tensor:
            for tile in hl.tile(out.size(0)):
                if form == "cas_index":
                    hl.atomic_cas(out, [tile.index], operand[0], 7.0)
                elif form == "cas_tile":
                    hl.atomic_cas(out, [tile], operand[0], 7.0)
                else:
                    hl.atomic_max(out, [tile.index], operand[tile])
            return out

        above_one = torch.tensor([1.0 + 2**-25] * 3, dtype=torch.float64)
        for form, expected in (
            ("cas_index", [7.0, 7.0, 7.0]),
            ("cas_tile", [7.0, 7.0, 7.0]),
            ("max_index", [1.0, 1.0, 1.0]),
        ):
            with self.subTest(form=form):
                out = fn(torch.ones(3), above_one, form)
                self.assertEqual(out.dtype, torch.float32)
                self.assertEqual(out.tolist(), expected)

    @pytest.mark.cpu_only
    def test_subscript_store_refuses_value_past_index_tensor(self):
        """Only a tile's dim is trimmed: a value that is too large along an
        index tensor's dim is still refused."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def fn(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            for tile_p, tile_h, tile_w in hl.tile([x.size(0), x.size(1), x.size(2)]):
                value = x[tile_p, tile_h, tile_w]
                out[tile_p.index, tile_h, tile_w.index] = torch.cat([value, value])
            return out

        x = torch.randn(2, 3, 4)
        with self.assertRaises(RuntimeError):
            fn(x, torch.zeros(2, 3, 4))

    @pytest.mark.cpu_only
    def test_subscript_empty_slice_between_index_tensors(self):
        """An empty slice between two index tensors selects nothing: the load
        is empty along its dim and the store leaves the tensor alone."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def fn(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            out = torch.zeros_like(x)
            picked = out
            for tile_r, tile_c in hl.tile([x.size(0), x.size(2)]):
                picked = x[tile_r.index, 2:1, tile_c.index]
                out[tile_r.index, 2:1, tile_c.index] = 1.0
            return picked, out

        picked, out = fn(torch.randn(2, 3, 4))
        self.assertEqual(picked.shape, (2, 0, 4))
        self.assertFalse(out.any())

    @pytest.mark.cpu_only
    def test_subscript_negative_slice_step_between_index_tensors(self):
        """A slice with a negative step between two index tensors is refused
        as in compiled code, in a load and in a store."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def fn(x: torch.Tensor, store: hl.constexpr) -> torch.Tensor:
            out = torch.zeros_like(x)
            for tile_r, tile_c in hl.tile([x.size(0), x.size(2)]):
                if store:
                    out[tile_r.index, ::-1, tile_c.index] = x[tile_r, :, tile_c]
                else:
                    out[tile_r, :, tile_c] = x[tile_r.index, ::-1, tile_c.index]
            return out

        for store in (False, True):
            with (
                self.subTest(store=store),
                self.assertRaises(helion.exc.InvalidSliceStep),
            ):
                fn(torch.randn(2, 3, 4), store)

    def test_load_store_index_forms_match_compiled(self):
        """The compiled kernel and reference mode agree on the forms of
        ``test_load_store_index_forms``."""
        for fn, expected, forms, shapes in _INDEX_FORM_CASES:
            kernels = (
                helion.kernel(
                    fn,
                    static_shapes=True,
                    autotune_effort="none",
                    # The host-code stores are what their forms are about.
                    ignore_warnings=[helion.exc.TensorOperationInWrapper],
                ),
                helion.kernel(fn, static_shapes=True, ref_mode=helion.RefMode.EAGER),
            )
            x = torch.randn(shapes[0], device=DEVICE)
            for form in forms:
                with self.subTest(form=form):
                    for kernel in kernels:
                        torch.testing.assert_close(
                            kernel(x, form), expected(x, form), rtol=0, atol=0
                        )

    def test_masked_slice_with_scalar_index(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.full_like(x, -7)
            for tile in hl.tile(x.size(0)):
                mask = tile.index < 3
                values = hl.load(x, [tile, 1, slice(None)], extra_mask=mask[:, None])
                hl.store(
                    out,
                    [tile, 0, slice(None)],
                    values + 1,
                    extra_mask=mask[:, None],
                )
            return out

        for shape in ((5, 2, 7), (7, 2, 5)):
            with self.subTest(shape=shape):
                x = torch.randn(shape, device=DEVICE)
                expected = torch.full_like(x, -7)
                expected[:3, 0, :] = x[:3, 1, :] + 1
                result = fn.bind((x,)).run_ref(x)
                torch.testing.assert_close(result, expected)

    def test_context_entry_failure_releases_context(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def fn(x: torch.Tensor) -> torch.Tensor:
            return x

        x = torch.randn(2, device=DEVICE)
        bound = fn.bind((x,))
        default_device = torch.get_default_device()
        with (
            patch.object(
                RefModeContext, "_get_rng_state", side_effect=RuntimeError("RNG probe")
            ),
            self.assertRaisesRegex(RuntimeError, "RNG probe"),
        ):
            bound.run_ref(x)
        self.assertFalse(RefModeContext.has_current())
        self.assertFalse(CompileEnvironment.has_current())
        self.assertEqual(torch.get_default_device(), default_device)
        torch.testing.assert_close(bound.run_ref(x), x)

    @pytest.mark.cpu_only
    def test_device_print_writes_values_individually(self) -> None:
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def show(x: torch.Tensor) -> None:
            for t in hl.tile(x.size(0), block_size=2):
                hl.device_print("begin")
                hl.device_print("one", x[t])
                hl.device_print("two", x[t], x[t] + 1)

        x = torch.tensor([2, 3])
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            show(x)
        self.assertEqual(captured.getvalue(), f"begin\none {x}\ntwo {x} {x + 1}\n")

    def test_print_intermediate_tensor(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def print_intermediate_tensor_kernel(
            x: torch.Tensor, y: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty_like(x)
            m, n = x.shape
            for tile_m, tile_n in hl.tile([m, n]):
                x_val = x[tile_m, tile_n]
                y_val = y[tile_m, tile_n]
                sum_val = x_val + y_val
                print("x: ", x_val)
                print("y: ", y_val)
                print("sum: ", sum_val)
                out[tile_m, tile_n] = sum_val
            return out

        x = torch.ones([2, 2], device=DEVICE, dtype=torch.float32) * 10.0
        y = torch.ones([2, 2], device=DEVICE, dtype=torch.float32) * 5.0
        expected = x + y

        # Capture stdout to check print output
        captured_output = io.StringIO()
        with contextlib.redirect_stdout(captured_output):
            result = print_intermediate_tensor_kernel(x, y)

        torch.testing.assert_close(result, expected, atol=1e-6, rtol=1e-6)

        # Check that the print statements produced output
        output = captured_output.getvalue()
        self.assertIn("x: ", output)
        self.assertIn("y: ", output)
        self.assertIn("sum: ", output)
        self.assertIn("[[10., 10.]", output)  # x values
        self.assertIn("[[5., 5.]", output)  # y values
        self.assertIn("[[15., 15.]", output)  # sum values

    def test_print_in_invalid_helion_kernel(self):
        """Test that print works even in invalid Helion kernels in ref eager mode."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def incorrect_kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            for tile_m, tile_n in hl.tile([m, n]):
                val = x[tile_m, tile_n]
                print("processing tile: ", val)
                # `pass` below causes this kernel to be invalid.
                # But we show that in ref-eager mode, the `print` statement above still works,
                # which is useful for debugging.
                pass  # noqa: PIE790
            return x

        x = torch.ones([2, 2], device=DEVICE, dtype=torch.float32) * math.pi

        # Capture stdout to check print output
        captured_output = io.StringIO()
        with contextlib.redirect_stdout(captured_output):
            _ = incorrect_kernel(x)

        # Check that the print statement produced output
        output = captured_output.getvalue()
        self.assertIn("processing tile: ", output)
        self.assertIn("[[3.14", output)  # The value printed

    def test_ref_eager_kernel_config(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty_like(x)
            for tile_m, tile_n in hl.tile([m, n]):
                out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
            return out

        with assert_ref_eager_mode():
            x = torch.randn(128, 128, device=DEVICE)
            result = kernel(x)
            expected = x * 2.0
            torch.testing.assert_close(result, expected)

    def test_block_size_support(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty_like(x)
            for tile_m, tile_n in hl.tile([m, n], block_size=2):
                out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
            return out

        with assert_ref_eager_mode():
            x = torch.randn(128, 128, device=DEVICE)
            result = kernel(x)
            expected = x * 2.0
            torch.testing.assert_close(result, expected)

    @pytest.mark.cpu_only
    def test_tile_count_uses_the_whole_iteration_space(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def counts(out, lo, hi):
            for tile in hl.tile(lo, hi, block_size=4):
                out[(tile.begin - lo) // 4] = tile.count

        for lo, hi in [(0, 9), (2, 10), (-5, 0)]:
            with self.subTest(lo=lo, hi=hi):
                count = len(range(lo, hi, 4))
                out = torch.full((count,), -1)
                counts(out, lo, hi)
                self.assertEqual(out.tolist(), [count] * count)

    def test_tile_begin_with_block_size_1(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def kernel(x: torch.Tensor) -> torch.Tensor:
            n = x.size(0)
            out = torch.empty_like(x)
            for tile in hl.tile(n, block_size=1):
                out[tile] = x[tile] + tile.begin
            return out

        with assert_ref_eager_mode():
            x = torch.zeros(8, device=DEVICE)
            result = kernel(x)
            expected = torch.arange(8, device=DEVICE, dtype=torch.float32)
            torch.testing.assert_close(result, expected)

    def test_tile_count_is_the_number_of_tiles_of_the_loop(self):
        """Ten elements in tiles of four are three tiles, and eight from
        element 2 are two, in every tile of the loop, as in compiled code:
        not the count of the tile's own slice, which is always one."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def kernel(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            n = x.size(0)
            whole = torch.zeros_like(x)
            rest = torch.zeros_like(x)
            for tile in hl.tile(n, block_size=4):
                whole[tile] = x[tile] + tile.count
            for tile in hl.tile(2, n, block_size=4):
                rest[tile] = x[tile] + tile.count
            return whole, rest

        with assert_ref_eager_mode():
            x = torch.zeros(10, device=DEVICE)
            whole, rest = kernel(x)
            torch.testing.assert_close(whole, torch.full_like(x, 3.0))
            expected = torch.full_like(x, 2.0)
            expected[:2] = 0.0
            torch.testing.assert_close(rest, expected)

    def test_tile_over_an_empty_dimension_runs_no_iterations(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.zeros_like(x)
            for tile_m, tile_n in hl.tile([m, n]):
                out[tile_m, tile_n] = x[tile_m, tile_n] + 1
            for tile_m, tile_n in hl.tile([m, n], block_size=[2, 2]):
                out[tile_m, tile_n] += 1
            return out

        with assert_ref_eager_mode():
            for shape in ((4, 0), (0, 4), (0, 0)):
                with self.subTest(shape=shape):
                    x = torch.randn(shape, device=DEVICE)
                    torch.testing.assert_close(kernel(x), x + 2)

    def test_store_with_duplicate_indices_raises_error(self):
        """Test that hl.store with duplicate indices raises an error in ref mode."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def kernel_with_dup_store(
            out: torch.Tensor, idx: torch.Tensor, val: torch.Tensor
        ):
            mask = torch.ones_like(idx, dtype=torch.bool)
            hl.store(out, [idx], val, extra_mask=mask)

        out = torch.zeros(4, device=DEVICE)
        idx = torch.tensor(
            [0, 0, 1], device=DEVICE, dtype=torch.int64
        )  # duplicate index
        val = torch.tensor([1.0, 2.0, 3.0], device=DEVICE)

        with self.assertRaises(helion.exc.DuplicateStoreIndicesError):
            kernel_with_dup_store(out, idx, val)

    def test_store_dtype_conversion(self):
        """Test that hl.store properly converts dtype in ref eager mode."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            # Output tensor is bfloat16 (same as input)
            out = torch.empty_like(x)
            out_flat = out.view(-1)

            for tile_m, tile_n in hl.tile([m, n]):
                # Accumulator is float32 for numeric precision
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                acc += x[tile_m, tile_n].to(torch.float32)

                # Compute flat indices for store
                flat_indices = tile_m.index[:, None] * n + tile_n.index[None, :]

                # Store float32 acc into bfloat16 out_flat
                # This requires dtype conversion in prepare_args
                hl.store(out_flat, [flat_indices], acc)

            return out

        with assert_ref_eager_mode():
            x = torch.randn(8, 8, device=DEVICE, dtype=torch.bfloat16)
            result = kernel(x)
            torch.testing.assert_close(
                result.to(torch.float32), x.to(torch.float32), atol=1e-2, rtol=1e-2
            )

    def test_store_with_offset_index_on_non_leading_dim(self):
        """Test that storing with tile.index + offset on a non-leading dimension works."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def kernel(x: torch.Tensor, offset: int) -> torch.Tensor:
            m, n = x.shape
            out = torch.zeros([m, n + offset], dtype=x.dtype, device=x.device)
            for tile_row, tile_col in hl.tile([m, n]):
                out[tile_row, tile_col.index + offset] = x[tile_row, tile_col]
            return out

        with assert_ref_eager_mode():
            x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device=DEVICE)
            result = kernel(x, 2)
            expected = torch.tensor(
                [[0.0, 0.0, 1.0, 2.0, 3.0], [0.0, 0.0, 4.0, 5.0, 6.0]],
                device=DEVICE,
            )
            torch.testing.assert_close(result, expected)

    def test_store_with_scalar_and_int_tensor_indices(self):
        """Multiple scalar (tile.begin) + int-tensor + tile indices must
        broadcast the mask correctly.  Mirrors the mamba2_chunk_scan pattern
        of [scalar, int_tensor, scalar, tile]."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def kernel(x: torch.Tensor) -> torch.Tensor:
            batch, seq, heads, feat = x.shape
            out = torch.zeros_like(x)
            for tile_b in hl.tile(batch, block_size=1):
                for tile_h in hl.tile(heads, block_size=1):
                    for tile_s, tile_f in hl.tile([seq, feat]):
                        out[tile_b.begin, tile_s.index, tile_h.begin, tile_f] = x[
                            tile_b.begin, tile_s.index, tile_h.begin, tile_f
                        ]
            return out

        with assert_ref_eager_mode():
            x = torch.randn(2, 8, 2, 4, device=DEVICE)
            result = kernel(x)
            torch.testing.assert_close(result, x)

    def test_load_2d_indexing_without_extra_mask(self):
        """Test that hl.load with two 1D tensor indices produces 2D output in ref eager mode."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def kernel(mask: torch.Tensor) -> torch.Tensor:
            n = mask.size(0)
            out = torch.zeros_like(mask)
            for tile_i, tile_j in hl.tile([n, n]):
                # Load with two 1D tensor indices - should produce [tile_I, tile_J] output
                vals = hl.load(mask, [tile_i.index, tile_j.index])
                out[tile_i, tile_j] = vals
            return out

        with assert_ref_eager_mode():
            mask = torch.tril(torch.ones(4, 4, device=DEVICE, dtype=torch.float32))
            result = kernel(mask)
            torch.testing.assert_close(result, mask)

    def test_load_3d_indexing_without_extra_mask(self):
        """Test that hl.load with three 1D tensor indices produces 3D output in ref eager mode."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def kernel(x: torch.Tensor) -> torch.Tensor:
            d0, d1, d2 = x.shape
            out = torch.zeros_like(x)
            for tile_i, tile_j, tile_k in hl.tile([d0, d1, d2]):
                # Load with three 1D tensor indices - should produce [tile_I, tile_J, tile_K] output
                vals = hl.load(x, [tile_i.index, tile_j.index, tile_k.index])
                out[tile_i, tile_j, tile_k] = vals
            return out

        with assert_ref_eager_mode():
            x = torch.arange(24, device=DEVICE, dtype=torch.float32).reshape(2, 3, 4)
            result = kernel(x)
            torch.testing.assert_close(result, x)

    def test_load_is_a_value_not_a_view(self):
        """A device load keeps its values when the kernel later stores to the
        loaded region, as in compiled code."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def swap_strided(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            for tile in hl.tile(m):
                a = x[tile, 0::2]
                b = x[tile, 1::2]
                x[tile, 0::2] = b
                x[tile, 1::2] = a
            return x

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def swap_halves(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            for i in hl.grid(m):
                a = x[i, 0 : n // 2]
                b = x[i, n // 2 : n]
                x[i, 0 : n // 2] = b
                x[i, n // 2 : n] = a
            return x

        with assert_ref_eager_mode():
            x = torch.arange(64, device=DEVICE, dtype=torch.float32).reshape(8, 8)
            torch.testing.assert_close(
                swap_strided(x.clone()), x.view(8, 4, 2).flip(-1).reshape(8, 8)
            )
            torch.testing.assert_close(
                swap_halves(x.clone()), x.view(8, 2, 4).flip(1).reshape(8, 8)
            )

    def test_inplace_op_on_load_leaves_input(self):
        """An in-place op on a loaded value does not write the input."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                v = x[tile, :]
                v += 1
                out[tile, :] = v
            return out

        with assert_ref_eager_mode():
            x = torch.randn(8, 8, device=DEVICE)
            x_before = x.clone()
            torch.testing.assert_close(kernel(x), x_before + 1)
            torch.testing.assert_close(x, x_before)

    def test_host_slice_still_aliases(self):
        """A slice taken in host code stays a view of the argument."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            left = x[:, : n // 2]
            for tile in hl.tile(m):
                left[tile, :] = left[tile, :] + 1
            return x

        with assert_ref_eager_mode():
            x = torch.zeros(8, 8, device=DEVICE)
            expected = x.clone()
            expected[:, :4] = 1
            torch.testing.assert_close(kernel(x), expected)

    def test_grid_scalar_swap(self):
        """A 0-d load is a value too: reversing in place with scalar loads."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def reverse_subscript(x: torch.Tensor) -> torch.Tensor:
            n = x.size(0)
            for i in hl.grid(n // 2):
                a = x[i]
                b = x[n - 1 - i]
                x[i] = b
                x[n - 1 - i] = a
            return x

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def reverse_hl_load(x: torch.Tensor) -> torch.Tensor:
            n = x.size(0)
            for i in hl.grid(n // 2):
                a = hl.load(x, [i])
                b = hl.load(x, [n - 1 - i])
                x[i] = b
                x[n - 1 - i] = a
            return x

        with assert_ref_eager_mode():
            x = torch.arange(8, device=DEVICE, dtype=torch.float32)
            torch.testing.assert_close(reverse_subscript(x.clone()), x.flip(0))
            torch.testing.assert_close(reverse_hl_load(x.clone()), x.flip(0))

    def test_store_into_load_raises(self):
        """A store or atomic into a load raises as in compiled code, rather
        than writing into the copy the load is."""

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def hl_store_into_load(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            for t in hl.tile(x.size(0)):
                hl.store(out[0], [t], x[t])
            return out

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def atomic_into_load(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            for t in hl.tile(x.size(0)):
                hl.atomic_add(out[0], [t], x[t])
            return out

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def setitem_into_load(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            for t in hl.tile(x.size(0)):
                left = out[:, :4]
                left[t, :] = x[t, :4]
            return out

        with assert_ref_eager_mode():
            x = torch.randn(8, 8, device=DEVICE)
            out = torch.zeros(8, 8, device=DEVICE)
            with self.assertRaises(
                helion.exc.DeviceTensorSubscriptAssignmentNotAllowed
            ):
                hl_store_into_load(x[0], out)
            with self.assertRaises(helion.exc.AtomicOnDeviceTensor):
                atomic_into_load(x[0], out)
            with self.assertRaises(
                helion.exc.DeviceTensorSubscriptAssignmentNotAllowed
            ):
                setitem_into_load(x, out)


if __name__ == "__main__":
    unittest.main()
