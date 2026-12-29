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
from helion._testing import cpu_render_target
from helion._testing import matchesBackends
from helion._testing import onlyBackends
from helion._testing import skipUnlessBackends
from helion._testing.triton_codegen import interpret_triton_kernel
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


def _combine_extremes(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.maximum(a, c), torch.minimum(b, d)


def _independent_factory_lanes(x: torch.Tensor) -> torch.Tensor:
    out = x.new_zeros(33, 8)
    for t in hl.tile(x.numel(), block_size=4):
        pos = t.begin + hl.arange(4)
        lane = hl.arange(t.block_size).float()
        out[0, pos] = torch.ones([t]) * 3 + lane
        out[1, pos] = (
            hl.full([t], 2.0) + hl.arange(t.begin, t.begin + t.block_size).float()
        )
        out[2, pos] = torch.full([t], 2.0)
        out[3, pos] = lane / torch.full([t], 2.0)
        out[4, pos] = torch.ones_like(x[t]) + lane
        out[5, pos] = x.new_full([t], 5.0).to(torch.float16).float() + lane
        out[6, pos] = (x[t] + torch.ones([t])) + hl.arange(4)
        out[7, pos] = lane / torch.full_like(input=x[t], fill_value=2.0)
        out[8, pos] = torch.ones([t, 2]).sum(1)
        out[9, pos] = torch.ones([1]).expand(t)
        v = torch.full([t, 2], 3.0)
        out[10, pos] = v.amax(1)
        out[11, pos] = v.amin(1)
        out[12, pos] = v.prod(1)
        out[13, pos] = v.mean(1)
        out[14, pos] = torch.ones(x[t].shape)
        out[15, pos] = hl.full(v.sum(1).shape, 3.0)
        out[16, pos] = torch.ones([1]).expand(x[t].size(0))
        out[17, pos] = torch.ones([1]).expand_as(x[t])
        out[18, pos] = torch.ones([t.block_size, 2]).sum(1)
        out[19, pos] = (v + lane[:, None]).sum(1)
        out[20, pos] = torch.ones([t, 1]).sum(1)
        out[21, pos] = torch.broadcast_to(torch.ones([1]), (t,))
        out[22, pos] = torch.ones([t, 2]).sum(1) + lane
        out[23, pos] = (x[t] + lane) + hl.arange(4)
        extrema = torch.aminmax(v, dim=1)
        out[24, pos] = extrema.min
        out[25, pos] = extrema.max
        dims = torch.Size([t])
        out[26, pos] = torch.ones(dims)
        out[27, pos] = torch.full(size=dims, fill_value=3.0)
        out[28, pos] = x.new_full(dims, 7.0)
        out[29, pos] = torch.ones(torch.Size([t])).clone() * 2 + lane
        out[30, pos] = hl.full(torch.Size([t]), 3.0)
        out[31, pos] = hl.zeros(dims) + 5.0
        out[32, pos] = hl.full(dims, 2.0).sum()
    return out


def _interpret_on_cpu(monkeypatch, fn, *args):
    with monkeypatch.context() as patcher, cpu_render_target():
        patcher.delenv("HELION_INTERPRET", raising=False)
        kernel = helion.kernel(fn, static_shapes=True, autotune_effort="none")
        compiled = kernel.bind(args).compile_config()
        return compiled(*args, _launcher=interpret_triton_kernel)


@pytest.mark.cpu_only
@skipUnlessBackends(["triton", "cute"])
def test_torch_tile_operands_use_block_size(monkeypatch):
    def read(x):
        out = x.new_empty(19, x.numel())
        for t in hl.tile(x.numel(), block_size=4):
            s = x[0]
            dims = torch.Size([t])
            v = torch.ones(dims, dtype=x.dtype)
            out[0, t] = torch.add(input=s, other=t)
            out[1, t] = torch.sub(input=3, other=t)
            out[2, t] = torch.add(input=t, other=1)
            out[3, t] = torch.sub(t, other=2)
            out[4, t] = s.add(t, alpha=2)
            out[5, t] = s.sub(other=t, alpha=2)
            out[6, t] = torch.add(v, t, alpha=2)
            out[7, t] = torch.sub(t, v)
            out[8, t] = v.add(other=t)
            out[9, t] = v.sub(dims[0])
            out[10, t] = t + s
            out[11, t] = s + t
            out[12, t] = t - v
            out[13, t] = v - t
            v.add_(other=t, alpha=2)
            out[14, t] = v
            v.sub_(other=t)
            out[15, t] = v
            out[16, t] = torch.add(t, v.size(0))
            out[17, t] = v.sub(other=t, alpha=v.shape[0])
            out[18, t] = t // 2
        return out

    x = torch.zeros(6, dtype=torch.int32)
    # Even on the two-lane tail, a tile in a torch call has width four.
    values = x.new_tensor(
        [4, -1, 5, 2, 8, -8, 9, 3, 5, -3, 4, 4, 3, -3, 9, 5, 8, -11, 2]
    )
    expected = values[:, None].expand(-1, x.numel())
    if matchesBackends(["triton"]):
        torch.testing.assert_close(_interpret_on_cpu(monkeypatch, read, x), expected)
    reference = helion.kernel(read, static_shapes=True, ref_mode=helion.RefMode.EAGER)
    torch.testing.assert_close(reference(x), expected)


@pytest.mark.cpu_only
@skipUnlessBackends(["triton", "cute"])
def test_pointwise_tile_operands_use_block_size(monkeypatch):
    def read(x):
        out = x.new_empty(21, x.numel())
        for t in hl.tile(x.numel(), block_size=4):
            v = x[t]
            n = v.size(0)
            out[0, t] = torch.floor_divide(v, t)
            out[1, t] = torch.mul(v, t)
            out[2, t] = v * t
            out[3, t] = torch.multiply(input=v, other=n)
            out[4, t] = t // n
            out[5, t] = t.block_size // t
            out[6, t] = (v - 5) < t
            out[7, t] = torch.less(v - 5, other=t)
            out[8, t] = torch.where(v > 0, t, 0)
            out[9, t] = v.clamp(max=t)
            out[10, t] = torch.add(x[0], 1, alpha=n)
            out[11, t] = torch.full_like(input=v, fill_value=n)
            out[12, t] = v.masked_fill(v > 0, t)
            # Only the fill value becomes a scalar width. The shape must
            # still carry the tile mask through the reduction.
            out[13, t] = torch.full(size=(t,), fill_value=t, dtype=x.dtype).sum()
            out[14, t] = x.new_full(v.shape, n).sum()
            out[15, t] = hl.full([t], t, dtype=x.dtype).sum()
            out[16, t] = torch.ops.aten.floor_divide.Scalar(v, n)
            out[17, t] = torch.where(v < 0, v, other=t)
            out[18, t] = torch.isclose(v, v - 3, atol=n)
            v.fill_(t)
            out[19, t] = v
            out[20, t] = v * v.shape[0]
        return out

    x = torch.full((6,), 8, dtype=torch.int32)
    values = x.new_tensor(
        [2, 32, 32, 32, 1, 1, 1, 1, 4, 4, 12, 4, 4, 16, 16, 16, 2, 4, 1, 4, 16]
    )
    expected = values[:, None].expand(-1, x.numel()).clone()
    expected[13:16, 4:] = 8
    if matchesBackends(["triton"]):
        torch.testing.assert_close(_interpret_on_cpu(monkeypatch, read, x), expected)
    reference = helion.kernel(read, static_shapes=True, ref_mode=helion.RefMode.EAGER)
    torch.testing.assert_close(reference(x), expected)


@pytest.mark.cpu_only
@skipUnlessBackends(["triton", "cute"])
def test_reflected_bitwise_tile_operands_use_block_size(monkeypatch):
    def read(x):
        out = x.new_empty(3, x.numel())
        for t in hl.tile(x.numel(), block_size=4):
            out[0, t] = t & x[t]
            out[1, t] = t | x[t]
            out[2, t] = t ^ x[t]
        return out

    x = torch.arange(6, dtype=torch.int32)
    expected = torch.stack((4 & x, 4 | x, 4 ^ x))
    if matchesBackends(["triton"]):
        torch.testing.assert_close(_interpret_on_cpu(monkeypatch, read, x), expected)
    reference = helion.kernel(read, static_shapes=True, ref_mode=helion.RefMode.EAGER)
    torch.testing.assert_close(reference(x), expected)


@pytest.mark.cpu_only
@skipUnlessBackends(["triton", "cute"])
def test_folded_sizes_as_tile_operands(monkeypatch):
    def read(x):
        out = x.new_empty(7, x.size(1))
        for t in hl.tile(x.size(1), block_size=4):
            v = x[:, t]
            k = v.view(v.numel()).size(0)
            out[0, t] = x[0, t] * k
            out[1, t] = t // k
            out[2, t] = v.flatten().size(0) // t
            out[3, t] = t + k
            out[4, t] = torch.add(x[0, t], 1, alpha=k)
            out[5, t] = t.block_size // v.size(1)
            out[6, t] = k // t.block_size
        return out

    x = torch.ones((2, 6), dtype=torch.int32)
    expected = x.new_tensor([8, 0, 2, 8, 9, 1, 2])[:, None].expand(-1, 6).clone()
    expected[3] += torch.arange(6)
    if matchesBackends(["triton"]):
        torch.testing.assert_close(_interpret_on_cpu(monkeypatch, read, x), expected)
    reference = helion.kernel(read, static_shapes=True, ref_mode=helion.RefMode.EAGER)
    torch.testing.assert_close(reference(x), expected)


@pytest.mark.cpu_only
@skipUnlessBackends(["triton"])
def test_independent_factory_lanes_match_triton(monkeypatch):
    x = torch.arange(1.0, 7.0)
    reference = helion.kernel(
        _independent_factory_lanes, static_shapes=True, ref_mode=helion.RefMode.EAGER
    )
    expected = _interpret_on_cpu(monkeypatch, _independent_factory_lanes, x)
    torch.testing.assert_close(expected[8], torch.tensor([2.0] * 6 + [0.0] * 2))
    torch.testing.assert_close(expected[9], torch.ones(8))
    torch.testing.assert_close(reference(x), expected)


@pytest.mark.cpu_only
@skipUnlessBackends(["triton"])
def test_folded_custom_reductions_match_triton(monkeypatch):
    def read(x):
        out = x.new_empty(10)
        for i, j in hl.tile(x.shape, block_size=[4, 4]):
            v = x[i, j]
            a = v.flatten()
            out[0] = hl.reduce(torch.add, a, other=3.0)
            out[1] = hl.reduce(torch.add, a + 1, other=0.0)
            out[2] = (a + 1).sum()
            out[3] = hl.reduce(torch.maximum, -a, other=-math.inf)
            out[4] = (-a).amax()
            out[5] = hl.reduce(torch.add, v, other=3.0)
            out[6], out[7] = hl.reduce(
                _combine_extremes, (-a, a), dim=0, other=(7.0, -3.0)
            )
            lane = hl.arange(j.block_size) + 1
            out[8] = (37 % ((v.int() + 1) * lane).view(-1)).sum()
            out[9] = hl.reduce(torch.add, (v * lane).flatten(), other=3.0)
        return out

    x = torch.arange(1.0, 7.0).reshape(2, 3)
    expected = _interpret_on_cpu(monkeypatch, read, x)
    padded = x.new_zeros(4, 4)
    padded[:2, :3] = x
    lane = torch.arange(1, 5)
    rem = (37 % ((padded.int() + 1) * lane)).sum()
    assert expected.tolist() == [21, 37, 37, 0, 0, 51, 0, 0, rem.item(), 46]
    reference = helion.kernel(read, static_shapes=True, ref_mode=helion.RefMode.EAGER)
    torch.testing.assert_close(reference(x), expected)


@pytest.mark.cpu_only
@skipUnlessBackends(["triton"])
def test_folded_load_aliases_use_one_block(monkeypatch):
    def read(x):
        out = x.new_empty(6)
        for t in hl.tile(x.size(1), block_size=4):
            base = x[:, t]
            previous = base.view(2, t)
            a = base.flatten()
            b = previous.flatten()
            a.add_(1)
            out[0] = a.sum()
            out[1] = b.sum()
            base.mul_(2)
            out[2] = a.sum()
            out[3] = b.sum()
            local = hl.zeros([2, t])
            flat = local.flatten()
            flat.add_(1)
            local.mul_(2)
            out[4] = flat.sum()
            out[5] = (x[:, t] + 1).flatten().sum()
        return out

    # The compiler still treats a second name as a copy
    # (in-place-update-of-a-tensor-with-two-names). Compare against
    # the same physical operations through a single name.
    def single_name(x):
        out = x.new_empty(2)
        for t in hl.tile(x.size(1), block_size=4):
            a = (x[:, t] + 1).flatten()
            out[0] = a.sum()
            a.mul_(2)
            out[1] = a.sum()
        return out

    x = torch.zeros(2, 2)
    expected = _interpret_on_cpu(monkeypatch, single_name, x)
    torch.testing.assert_close(expected, x.new_tensor([8, 16]))
    reference = helion.kernel(read, static_shapes=True, ref_mode=helion.RefMode.EAGER)
    torch.testing.assert_close(reference(x), expected[[0, 0, 1, 1, 1, 0]])


@pytest.mark.cpu_only
@skipUnlessBackends(["triton"])
def test_folded_shape_reuse_matches_triton(monkeypatch):
    def read(x):
        out = x.new_empty(10, x.size(1))
        for t in hl.tile(x.size(1), block_size=4):
            a = x[:, t].flatten()
            shape = a.shape
            y = torch.ones(shape)
            z = hl.full([a.size(0)], 1.0)
            out[0, t] = y.reshape(2, -1).sum(-1).sum()
            out[1, t] = y.reshape(2, t).sum(-1).sum()
            out[2, t] = y.reshape(2, t.block_size).sum(-1).sum()
            out[3, t] = y.reshape(2, 4).sum(-1).sum()
            out[4, t] = (x[:, t] + 1).flatten().sum()
            out[5, t] = z.reshape(2, t).sum(-1).sum()
            out[6, t] = (a + 1).reshape(2, -1).sum(-1).sum()
            out[7, t] = (a + 1).reshape(2, t).sum(-1).sum()
            out[8, t] = (a + 1).reshape(2, t.block_size).sum(-1).sum()
            out[9, t] = (a + 1).reshape(2, 4).sum(-1).sum()
        return out

    x = torch.zeros(2, 6)
    expected = _interpret_on_cpu(monkeypatch, read, x)
    assert expected[:, -1].tolist() == [4, 4, 4, 8, 8, 4, 4, 4, 4, 8]
    reference = helion.kernel(read, static_shapes=True, ref_mode=helion.RefMode.EAGER)
    torch.testing.assert_close(reference(x), expected)


@pytest.mark.cpu_only
@skipUnlessBackends(["triton"])
def test_repeated_live_size_matches_triton(monkeypatch):
    def write(x, rows):
        out = x.new_empty(14, 8, 2)
        for t in hl.tile(x.numel(), block_size=4):
            pos = t.begin + hl.arange(4)
            dims = torch.Size([t, 2])
            out[0, pos, :] = torch.ones(dims)
            out[1, pos, :] = torch.full(dims, 2.0)
            out[2, pos, :] = x.new_full(torch.Size([2, t]), 3.0).T
            hl.store(out, [3, pos, slice(None)], hl.full(dims, 4.0))
            a = hl.zeros(dims)
            out[4, pos, :] = a.clone() + 5
            out[5, pos, :] = x.new_full(a.shape, 6.0)
            out[6, pos, :] = torch.ones(dims) + hl.arange(t.block_size)[:, None]
            out[7, pos, :] = torch.ones(1).expand(dims)
            loaded = x[t, None] + hl.arange(2)[None, :]
            out[8, pos, :] = loaded.view(dims)
            out[9, pos, :] = loaded.flatten().reshape(dims)
            v = torch.ones(dims)
            v.add_(hl.arange(t.block_size)[:, None])
            out[10, pos, :] = v
            acc = torch.zeros(dims)
            acc += rows[t, :]
            out[11, pos, :] = acc
            total = hl.reduce(torch.add, torch.ones(dims), dim=0, other=3.0)
            out[12, pos, :] = total[None, :]
            out[13, pos, :] = torch.ones(dims).flatten().sum()
        return out

    x = torch.arange(6.0)
    rows = torch.arange(12.0).view(6, 2)
    expected = _interpret_on_cpu(monkeypatch, write, x, rows)
    torch.testing.assert_close(
        expected[:6], torch.arange(1.0, 7.0)[:, None, None].expand(6, 8, 2)
    )
    torch.testing.assert_close(
        expected[10], torch.arange(1.0, 5.0)[:, None].repeat(2, 2)
    )
    torch.testing.assert_close(expected[11], torch.cat((rows, torch.zeros(2, 2))))
    torch.testing.assert_close(expected[12, 4:], torch.full((4, 2), 8.0))
    torch.testing.assert_close(expected[13], torch.full((8, 2), 8.0))
    reference = helion.kernel(write, static_shapes=True, ref_mode=helion.RefMode.EAGER)
    torch.testing.assert_close(reference(x, rows), expected)


@pytest.mark.cpu_only
@skipUnlessBackends(["triton"])
def test_equal_live_tiles_in_size_match_triton(monkeypatch):
    def read(x):
        out = x.new_empty(6)
        for i, j in hl.tile(x.shape, block_size=[4, 8]):
            # Every live length is two. Only the outer axes need padding,
            # and they have different numbers of masked lanes.
            dims = torch.Size([i, 2, j])
            v = torch.ones(size=dims)
            out[0] = hl.reduce(torch.add, v, dim=0, other=3.0).sum(-1).sum()
            out[1] = hl.reduce(torch.add, v, dim=1, other=3.0).sum(-1).sum()
            out[2] = hl.reduce(torch.add, v, dim=2, other=3.0).sum(-1).sum()
            out[3] = hl.full(dims, 1.0).flatten().sum()
            out[4] = x.new_ones(v.shape).flatten().sum()
            out[5] = torch.ones(torch.Size([2, 2])).flatten().sum()
        return out

    x = torch.empty(2, 2)
    expected = _interpret_on_cpu(monkeypatch, read, x)
    torch.testing.assert_close(expected, x.new_tensor([32, 8, 80, 64, 64, 4]))
    reference = helion.kernel(read, static_shapes=True, ref_mode=helion.RefMode.EAGER)
    torch.testing.assert_close(reference(x), expected)


@pytest.mark.cpu_only
@skipUnlessBackends(["triton"])
def test_folded_outer_tile_matches_triton(monkeypatch):
    def read(x, y):
        out = x.new_empty(4)
        for i, j in hl.tile(x.shape, block_size=[4, 4]):
            a = (x[i, j] * (hl.arange(i.block_size)[:, None] + 1)).flatten()
            b = y[i, j].flatten()
            out[0] = (a + b).sum()
            out[1] = (b + a).sum()
            a.add_(b)
            out[2] = a.sum()
            b.add_(a)
            out[3] = b.sum()
        return out

    x = torch.arange(1.0, 7.0).reshape(2, 3)
    y = x.flip(1)
    expected = _interpret_on_cpu(monkeypatch, read, x, y)
    reference = helion.kernel(read, ref_mode=helion.RefMode.EAGER)
    torch.testing.assert_close(reference(x, y), expected)
    for part in (x[:1], x[:, :1], x.T):
        y = part.flip(1)
        total = (part * torch.arange(1, part.size(0) + 1)[:, None] + y).sum()
        torch.testing.assert_close(
            reference(part, y), torch.stack((total, total, total, total + y.sum()))
        )


def _folded_factory_and_load(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = x.new_empty(5, x.size(1))
    block = x.new_empty(8)
    for t in hl.tile(x.size(1), block_size=4):
        acc = hl.zeros([2, t])
        acc += x[:, t]
        a = acc.reshape(-1)
        b = y[:, t].reshape(-1)
        out[0, t] = (a + b).sum()
        out[1, t] = (b + a).sum()
        out[2, t] = (a / b).sum()
        out[4, t] = (a / b.int()).sum()
        block[:] = a + b
        b.add_(a)
        out[3, t] = b.sum()
    return out, block


@pytest.mark.cpu_only
@skipUnlessBackends(["triton"])
def test_folded_division_matches_triton(monkeypatch):
    x = torch.arange(1.0, 13.0).reshape(2, 6)
    y = x.flip(1)
    expected, _ = _interpret_on_cpu(monkeypatch, _folded_factory_and_load, x, y)
    assert expected[[2, 4], 4:].isnan().all()
    reference = helion.kernel(_folded_factory_and_load, ref_mode=helion.RefMode.EAGER)
    actual, _ = reference(x, y)
    torch.testing.assert_close(actual, expected, equal_nan=True)


@pytest.mark.cpu_only
@skipUnlessBackends(["triton"])
def test_folded_arithmetic_and_aliases_match_triton(monkeypatch):
    def read(x, y):
        out = x.new_empty(10, x.size(1))
        for t in hl.tile(x.size(1), block_size=4):
            a = x[:, t].flatten()
            b = y[:, t].flatten()
            out[0, t] = ((a + b) + 1).sum()
            out[1, t] = ((a + 1) + b).sum()
            local = hl.full([2, t], 1.0).flatten()
            alias = local.view(-1)
            local.add_(torch.zeros_like(local))
            out[2, t] = local.sum()
            out[3, t] = alias.sum()
            shape = a.shape
            out[4, t] = (a + torch.ones(shape)).sum()
            out[5, t] = (a + hl.full(shape, 1.0)).sum()
            out[6, t] = x.new_ones(shape).reshape(2, t).sum(-1).sum()
            out[7, t] = (a + 1).view(2, t).sum(-1).sum()
            a.add_(1)
            out[8, t] = a.sum()
            out[9, t] = torch.ones_like(a).sum()
        return out

    x = torch.zeros(2, 6)
    y = torch.zeros_like(x)
    expected = _interpret_on_cpu(monkeypatch, read, x, y)
    assert (expected[:, -1] == torch.tensor([8] * 6 + [4, 4, 8, 8])).all()
    reference = helion.kernel(read, ref_mode=helion.RefMode.EAGER)
    torch.testing.assert_close(reference(x, y), expected)


@pytest.mark.cpu_only
@skipUnlessBackends(["triton"])
def test_folded_pointwise_over_two_tiles_matches_triton(monkeypatch):
    def read(x, y):
        out = x.new_empty(6)
        for i, j in hl.tile(x.shape, block_size=[4, 4]):
            a = x[i, j].flatten()
            b = y[i, j].flatten()
            out[0] = (1.0 / a).sum()
            out[1] = a.reciprocal().sum()
            out[2] = (a + b + 1).sum()
            out[3] = (a + 1).sum()
            out[4] = a.mean()
            out[5] = (a + b).mean()
        return out

    x = torch.arange(1.0, 7.0).reshape(2, 3)
    y = torch.zeros_like(x)
    expected = _interpret_on_cpu(monkeypatch, read, x, y)
    assert expected[:2].isposinf().all()
    assert (expected[2:4] == x.sum() + 16).all()
    reference = helion.kernel(read, ref_mode=helion.RefMode.EAGER)
    actual = reference(x, y)
    torch.testing.assert_close(actual[:4], expected[:4])
    # Reference statistics still use the live elements of a merged
    # dimension, including after pointwise operations (KNOWN_GAPS.md).
    torch.testing.assert_close(actual[4:], x.mean().expand(2))


@pytest.mark.cpu_only
@skipUnlessBackends(["triton", "cute"])
def test_numel_matches_live_vector_size(monkeypatch):
    def read(x):
        out = x.new_empty(5, x.numel())
        for t in hl.tile(x.numel(), block_size=4):
            v = x[t]
            out[0, t] = v * v.numel()
            out[1, t] = v * v.size(0)
            out[2, t] = torch.ones(v.numel()).sum()
            out[3, t] = v * torch.stack((v, v)).numel()
            out[4, t] = v * (v[:, None] * v[None, :]).numel()
        return out

    x = torch.ones(6)
    expected = torch.full((5, 6), 4.0)
    expected[2, 4:] = 2
    expected[3] = 8
    expected[4] = 16
    if matchesBackends(["triton"]):
        torch.testing.assert_close(_interpret_on_cpu(monkeypatch, read, x), expected)
    reference = helion.kernel(read, static_shapes=True, ref_mode=helion.RefMode.EAGER)
    torch.testing.assert_close(reference(x), expected)


@pytest.mark.cpu_only
@skipUnlessBackends(["triton", "cute"])
def test_numel_after_join_matches_the_full_shape(monkeypatch):
    def read(x):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(1), block_size=4):
            v = x[:, t]
            a = v.view(v.numel())
            z = a.expand(t, -1)
            stacked = torch.stack((z, z))
            out[:, t] = v * stacked.numel()
        return out

    x = torch.ones(2, 2)
    expected = torch.full_like(x, 64.0)
    if matchesBackends(["triton"]):
        torch.testing.assert_close(_interpret_on_cpu(monkeypatch, read, x), expected)
    reference = helion.kernel(read, static_shapes=True, ref_mode=helion.RefMode.EAGER)
    torch.testing.assert_close(reference(x), expected)


@pytest.mark.cpu_only
@skipUnlessBackends(["triton"])
def test_numel_factory_matches_folded_shape_on_partial_tiles(monkeypatch):
    def read(x):
        out = x.new_empty(5, *x.shape)
        for i, j in hl.tile(x.shape, block_size=[2, 4]):
            v = x[i, j]
            a = v.view(v.numel())
            by_count = torch.ones(v.numel())
            by_shape = torch.ones(a.shape)
            out[0, i, j] = by_count.sum()
            out[1, i, j] = by_shape.sum()
            out[2, i, j] = torch.stack((a, by_count)).sum(1).sum()
            out[3, i, j] = torch.stack((a, by_shape)).sum(1).sum()
            out[4, i, j] = torch.ones(a.numel()).sum()
        return out

    x = torch.zeros(3, 5)
    expected = _interpret_on_cpu(monkeypatch, read, x)
    # The merged dimension has no tile mask, even at the 1x1 corner.
    torch.testing.assert_close(expected, x.new_full((5, 3, 5), 8))
    reference = helion.kernel(read, static_shapes=True, ref_mode=helion.RefMode.EAGER)
    torch.testing.assert_close(reference(x), expected)


@pytest.mark.cpu_only
@skipUnlessBackends(["triton"])
def test_reshaped_live_sizes_match_triton(monkeypatch):
    def read(x):
        out = x.new_empty(4, x.size(0))
        for t in hl.tile(x.size(0), block_size=4):
            v = x[t, :]
            grouped = v.reshape(v.size(0) * 4, v.size(1) // 4)
            flat = v.view(v.numel())
            out[0, t] = grouped.sum(-1).reshape(v.size(0), 4).sum(-1)
            out[1, t] = flat.view(v.shape).sum(-1)
            out[2, t] = (flat + 1).sum()
            out[3, t] = torch.ones(grouped.shape).sum(-1).sum()
        return out

    x = torch.arange(48.0).reshape(6, 8)
    expected = _interpret_on_cpu(monkeypatch, read, x)
    torch.testing.assert_close(expected[:2], x.sum(-1).expand(2, 6))
    torch.testing.assert_close(expected[2, -1], x[4:].sum() + 32)
    torch.testing.assert_close(expected[3], x.new_full((6,), 32))
    reference = helion.kernel(read, static_shapes=True, ref_mode=helion.RefMode.EAGER)
    torch.testing.assert_close(reference(x), expected)


@pytest.mark.cpu_only
@skipUnlessBackends(["triton"])
def test_inplace_product_padding_matches_triton(monkeypatch):
    def read(x):
        out = x.new_empty(2, 8)
        for t in hl.tile(x.numel(), block_size=4):
            pos = t.begin + hl.arange(4)
            product = x[t] * (hl.arange(t.block_size) + 1)
            out[0, pos] = product + 1
            product.add_(1)
            out[1, pos] = product
        return out

    x = torch.arange(1.0, 6.0)
    expected = _interpret_on_cpu(monkeypatch, read, x)
    torch.testing.assert_close(expected[0], expected[1])
    torch.testing.assert_close(expected[1, 5:], torch.ones(3))
    reference = helion.kernel(read, static_shapes=True, ref_mode=helion.RefMode.EAGER)
    torch.testing.assert_close(reference(x), expected)


@onlyBackends(["triton", "cute"])
class TestRefEagerMisc(TestCase):
    @pytest.mark.cpu_only
    def test_folded_alias_keeps_an_unmerged_tile(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def read(x):
            for i, j in hl.tile(x.shape[:2], block_size=[4, 4]):
                base = hl.load(x, [i, j, slice(None)])
                previous = base.view(i, j, 2)
                flat = base.flatten(1)
                alias = previous.reshape(i, -1)
                flat.add_(1)
                previous.mul_(2)
                result = (
                    hl.reduce(torch.add, alias, dim=1, other=3.0),
                    hl.reduce(torch.add, flat, other=3.0),
                    base.flatten().sum(),
                    alias.view(i, j, 2).sum(),
                )
            return result

        x = torch.arange(12.0).reshape(2, 3, 2)
        block = torch.zeros(4, 4, 2)
        block[:2, :3] = x
        block = (block + 1) * 2
        rows = block[:2].flatten(1).sum(1)
        torch.testing.assert_close(
            read(x),
            (rows, rows.sum() + 2 * 8 * 3, block.sum(), block[:2, :3].sum()),
        )

    @pytest.mark.cpu_only
    def test_folded_load_writes_and_reused_shape(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def read(x):
            for t in hl.tile(x.size(1), block_size=4):
                base = x[:, t]
                previous = base.view(2, t)
                flat = base.flatten()
                alias = flat.view(-1)
                other = base.reshape(-1)
                flat.add_(torch.ones_like(flat))
                previous.mul_(2)
                # The tile has different strides in these two vectors.
                # Only their physical width is common to both.
                combined = flat + previous.T.flatten()
                # The two literal rows re-expose the tile in a new
                # factory, even if only size(0) is used.
                factory = hl.full([flat.size(0)], 1.0)
                result = (
                    base.sum(-1),
                    flat.sum(),
                    alias.sum(),
                    other.sum(),
                    alias.view(2, t).flatten().sum(),
                    factory.sum(),
                    factory.reshape(2, -1).sum(-1),
                    combined.mean(),
                )
            return result

        for inference in (False, True):
            with torch.inference_mode(inference):
                for n in (1, 2, 3):
                    x = torch.arange(2.0 * n).reshape(2, n)
                    rows = ((x + 1) * 2).sum(-1)
                    total = rows.sum() + 2 * (8 - x.numel())
                    torch.testing.assert_close(
                        read(x),
                        (
                            rows,
                            total,
                            total,
                            total,
                            total,
                            x.new_tensor(8),
                            x.new_full((2,), n),
                            total / 4,
                        ),
                    )

    @pytest.mark.cpu_only
    def test_reused_size_keeps_literal_singletons(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(4, *x.shape)
            for t in hl.tile(x.size(0), block_size=4):
                shape = torch.Size([t, 1])
                out[0, t, :] = x[t, :] + torch.zeros(shape)
                out[1, t, :] = x[t, :] + hl.full(shape, 1.0)
                out[2, t, :] = x[t, :] + hl.zeros(shape)
                out[3, t, :] = x[t, :] + x.new_ones(torch.Size([1, t])).T
            return out

        x = torch.arange(40.0).reshape(5, 8)
        torch.testing.assert_close(read(x), torch.stack((x, x + 1, x, x + 1)))

    @pytest.mark.cpu_only
    def test_repeated_size_writes_keep_live_aliases(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(2, *x.shape)
            blocks = x.new_empty(2, 8, 2)
            for t in hl.tile(x.size(0), block_size=4):
                pos = t.begin + hl.arange(4)
                dims = torch.Size([t, 2])
                v = torch.ones(dims)
                alias = v.T
                v.add_(x[t, :])
                out[0, t, :] = alias.T
                blocks[0, pos, :] = alias.T
                torch.add(x[t, :], 2, out=v)
                out[1, t, :] = alias.T
                blocks[1, pos, :] = alias.T
            return out, blocks

        x = torch.arange(12.0).reshape(6, 2)
        padded = torch.cat((x, torch.zeros(2, 2)))
        torch.testing.assert_close(
            read(x),
            (torch.stack((x + 1, x + 2)), torch.stack((padded + 1, padded + 2))),
        )

    @pytest.mark.cpu_only
    def test_tile_offsets_keep_index_semantics(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(12, x.numel())
            for t in hl.tile(x.numel(), block_size=4):
                out[0, t] = t + 1
                out[1, t] = 2 + t
                out[2, t] = t - 3
                out[3, t] = 4 - t
                out[4, t] = t.block_size + t
                out[5, t] = t.block_size - t
                out[6, t] = torch.add(input=t.index, other=1)
                out[7, t] = torch.sub(t.index, other=2)
                out[8, t] = torch.sub(input=3, other=t.index)
                out[9, t] = t + x[t].size(0)
                out[10, t] = x[t].size(0) + t
                out[11, t] = x[t].size(0) - t
            return out

        x = torch.arange(6.0)
        torch.testing.assert_close(
            read(x),
            torch.stack(
                (
                    x + 1,
                    2 + x,
                    x - 3,
                    4 - x,
                    4 + x,
                    4 - x,
                    x + 1,
                    x - 2,
                    3 - x,
                    x + 4,
                    x + 4,
                    4 - x,
                )
            ),
        )

    @pytest.mark.cpu_only
    def test_folded_size_offsets_keep_index_semantics(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(3, x.size(1))
            for t in hl.tile(x.size(1), block_size=4):
                v = x[:, t]
                k = v.flatten().size(0)
                out[0, t] = k + t
                out[1, t] = k - t
                out[2, t] = v.view(v.numel()).shape[0] + t
            return out

        x = torch.ones(2, 6)
        i = torch.arange(6.0)
        torch.testing.assert_close(read(x), torch.stack((8 + i, 8 - i, 8 + i)))

    @pytest.mark.cpu_only
    def test_repeat_and_roll_tile_operands_use_block_size(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def read(x, y):
            sums = x.new_empty(3, x.numel())
            rolled = y.new_empty(3, *y.shape)
            for t in hl.tile(x.numel(), block_size=4):
                sums[0, t] = x[t].repeat(t).sum()
                sums[1, t] = x[t].repeat((t,)).sum()
                sums[2, t] = x[t].repeat(x[t].size(0)).sum()
                rolled[0, t, :] = torch.roll(y[t, :], t, 1)
                rolled[1, t, :] = torch.roll(y[t, :], (t,), (1,))
                rolled[2, t, :] = y[t, :].roll(shifts=(t,), dims=(1,))
            return sums, rolled

        x = torch.arange(1.0, 7.0)
        y = torch.arange(48.0).reshape(6, 8)
        sums, rolled = read(x, y)
        # The tail repeats just the two live values four times.
        torch.testing.assert_close(
            sums, x.new_tensor([40, 40, 40, 40, 44, 44]).expand(3, -1)
        )
        torch.testing.assert_close(rolled, torch.roll(y, 4, 1).expand(3, -1, -1))

    @pytest.mark.cpu_only
    def test_tile_width_for_data_only(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def read(x):
            for t in hl.tile(x.size(0), block_size=4):
                v = x[t, :]
                n = v.size(0)
                # The same size used as a dimension or length stays live.
                result = (
                    v * t,
                    torch.full_like(v, t),
                    torch.full(v.shape, n),
                    v.max(dim=n).values,
                    v.narrow(0, 0, n),
                )
            return result

        x = torch.arange(3.0).reshape(1, 3)
        torch.testing.assert_close(
            read(x),
            (x * 4, torch.full_like(x, 4), torch.full(x.shape, 4), x.amax(1), x),
        )

    @pytest.mark.cpu_only
    def test_unsupported_tile_operands(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def read(x, use_alpha: hl.constexpr):
            for t in hl.tile(x.numel(), block_size=4):
                if use_alpha:
                    torch.add(x[t], 1, alpha=t)
                else:
                    torch.ops.aten.sub.Tensor(x[t], other=t)

        for use_alpha in (False, True):
            with self.assertRaises(helion.exc.IncorrectTileUsage):
                read(torch.zeros(2), use_alpha)

    @pytest.mark.cpu_only
    def test_tile_is_not_a_value_to_store(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def write(x, explicit: hl.constexpr):
            for t in hl.tile(x.numel(), block_size=4):
                if explicit:
                    hl.store(x, [t], t)
                else:
                    x[t] = t

        x = torch.zeros(6)
        for explicit in (False, True):
            with self.assertRaises(helion.exc.IncorrectTileUsage):
                write(x, explicit)
            torch.testing.assert_close(x, torch.zeros_like(x))

    @pytest.mark.cpu_only
    def test_inplace_product_padding_through_views(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(3, 4, 2)
            for t in hl.tile(x.size(0), block_size=4):
                lane = hl.arange(t.block_size) + 1
                product = x[t, :] * lane[:, None]
                alias = product.T
                alias.select(0, 0).add_(1)
                out[0, :, :] = product
                product.add_(2)
                out[1, :, :] = alias.T
                torch.add(alias, 3, out=alias)
                out[2, :, :] = product
            return out

        for inference in (False, True):
            with torch.inference_mode(inference):
                x = torch.tensor([[5.0, 7.0]])
                first = x.new_zeros(4, 2)
                first[0] = x[0]
                first[:, 0] += 1
                torch.testing.assert_close(
                    read(x), torch.stack((first, first + 2, first + 5))
                )

    @pytest.mark.cpu_only
    def test_reuse_converted_tile_size_in_helion_factories(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(5, 4)
            for t in hl.tile(x.size(0), block_size=4):
                p = hl.arange(4)
                lane = hl.arange(t.block_size)
                dims = torch.Size([t])
                local = hl.zeros(dims)
                local.add_(lane)
                out[0, p] = local
                # A later conversion of the same length in a different
                # block must not change the meaning of the saved size.
                for u in hl.tile(x.size(0), block_size=8):
                    torch.Size([u])
                    out[1, p] = hl.full(dims, 2.0)
                out[2, p] = hl.full(local.shape, 3.0)
                out[3, p] = local.sum()
                # The second dimension is literal even when t has two lanes.
                shape = hl.zeros([t, 2]).shape
                out[4, p] = hl.full(shape, 1.0).flatten().numel()
            return out

        for n in (1, 2, 3, 4):
            lane = torch.arange(4.0)
            expected = torch.stack(
                (
                    lane,
                    torch.full_like(lane, 2),
                    torch.full_like(lane, 3),
                    lane[:n].sum().expand(4),
                    torch.full_like(lane, 8),
                )
            )
            torch.testing.assert_close(read(torch.empty(n)), expected)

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
    def test_narrow_indices_broadcast_only_when_adjacent(self) -> None:
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def store(out, rows, cols, scalar: hl.constexpr):
            for tile in hl.tile(4, block_size=4):
                c = cols[tile]
                if scalar:
                    hl.store(out, [c, c, rows[0]], 3.0)
                else:
                    out[c[:, None], :, c[:, None]] = 5.0

        cols = torch.arange(4, dtype=torch.int16)
        out = torch.zeros(4, 4, 4)
        with self.assertRaises(IndexError):
            store(out, cols, cols, True)
        self.assertEqual(out.count_nonzero().item(), 0)
        store(out, cols, cols, False)
        torch.testing.assert_close(out, torch.full_like(out, 5))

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
    def test_partial_accumulator_keeps_earlier_lanes(self) -> None:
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
        for keyword in (True, False):
            x = torch.arange(12.0).reshape(2, 6)
            torch.testing.assert_close(total(x, keyword), x.sum(-1))
            torch.testing.assert_close(total(x.to(torch.uint32), keyword), x.sum(-1))

    @pytest.mark.cpu_only
    def test_masked_rows_and_partial_accumulator(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def total(x, lengths, rows: hl.constexpr, width: hl.constexpr):
            out = x.new_empty((3, x.size(0)))
            block = hl.register_block_size(width)
            for m in hl.tile(x.size(0), block_size=rows):
                n = lengths[m]
                a = hl.zeros([m, block], dtype=x.dtype)
                b = torch.zeros((m, block), dtype=x.dtype)
                c = torch.zeros((block,), dtype=x.dtype)
                for k in hl.tile(0, n.amax(), block_size=block):
                    keep = k.index[None, :] < n[:, None]
                    v = hl.load(x, [m, k], extra_mask=keep)
                    a = a + v
                    b += v.clone()
                    c = v.sum(0) + c
                out[0, m] = a.sum(-1)
                out[1, m] = b.sum(-1)
                out[2, m] = c.sum()
            return out

        lengths = torch.tensor([1, 0, 16, 9, 5, 2, 1])
        x = torch.arange(1.0, 113.0).reshape(7, 16)
        expected = (x * (torch.arange(16) < lengths[:, None])).sum(-1)
        for rows, width in ((1, 16), (1, 4), (2, 4), (4, 16)):
            groups = torch.cat(
                [part.sum().expand_as(part) for part in expected.split(rows)]
            )
            torch.testing.assert_close(
                total(x, lengths, rows, width),
                torch.stack((expected, expected, groups)),
            )

    @pytest.mark.cpu_only
    def test_tail_range_and_independent_block(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x, weights):
            out = x.new_empty((9, x.size(0)))
            for t in hl.tile(x.size(0), block_size=4):
                lane = hl.arange(t.block_size)
                w = weights[(lane == 0).int()]
                v = x[t]
                out[0, t] = (v + w).sum()
                out[1, t] = (v * w + lane).sum()
                out[2, t] = (v * w).view(-1).sum()
                # A literal range doesn't share the tile mask.
                other = weights[(hl.arange(4) == 0).int()]
                out[3, t] = (v + other).sum()
                out[4, t] = (weights[:1] + other).sum()
                product = v * (hl.arange(4) + 1)
                out[5, t] = product.amin()
                out[6, t] = product.amax()
                out[7, t] = product.mean()
                out[8, t] = product.prod()
            return out

        weights = torch.tensor([2.0, 5.0, 1.0, 1.0])
        w = torch.tensor([5.0, 2.0, 2.0, 2.0])
        for n in (1, 5, 6, 7):
            x = torch.arange(1.0, n + 1)
            actual = read(x, weights)
            for start in range(0, n, 4):
                v = x[start : start + 4]
                width = v.numel()
                product = v * w[:width]
                scaled = v * (torch.arange(width) + 1)
                expected = torch.stack(
                    (
                        (v + w[:width]).sum(),
                        (product + torch.arange(width)).sum(),
                        product.sum(),
                        v.sum() + w.sum(),
                        (weights[0] + w).sum(),
                        scaled.amin(),
                        scaled.amax(),
                        scaled.mean(),
                        scaled.prod(),
                    )
                )
                torch.testing.assert_close(
                    actual[:, start : start + 4], expected[:, None].expand(-1, width)
                )

    @pytest.mark.cpu_only
    def test_tail_reductions_and_softmax_use_only_live_lanes(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(14, x.numel())
            for t in hl.tile(x.numel(), block_size=4):
                lane = hl.arange(t.block_size)
                v = x[t] + lane
                high = torch.max(input=v, axis=0)
                low = (-v).min(0)
                out[0, t] = high.values
                out[1, t] = high.indices
                out[2, t] = low.values
                out[3, t] = low.indices
                out[4, t] = v.argmax()
                out[5, t] = torch.argmin(-v, dim=-1)
                out[6, t] = torch.softmax(v, dim=0)
                out[7, t] = torch.nn.functional.log_softmax(v, dim=-1)
                out[8, t] = v.logsumexp(0)
                out[9, t] = torch.var(v, unbiased=False)
                out[10, t] = v.std(0, False)
                out[11, t] = (v >= 0).any()
                out[12, t] = torch.all(v < 0)
                # The binary overload still compares corresponding lanes.
                out[13, t] = torch.max(v, v - 1)
            return out

        for n in (5, 6, 7):
            x = torch.full((n,), -10.0)
            expected = torch.empty(14, n)
            for start in (0, 4):
                v = x[start : start + 4] + torch.arange(min(n - start, 4))
                expected[:, start : start + 4] = torch.stack(
                    torch.broadcast_tensors(
                        v.max(),
                        v.argmax(),
                        (-v).min(),
                        (-v).argmin(),
                        v.argmax(),
                        (-v).argmin(),
                        v.softmax(0),
                        v.log_softmax(0),
                        v.logsumexp(0),
                        v.var(unbiased=False),
                        v.std(unbiased=False),
                        (v >= 0).any(),
                        (v < 0).all(),
                        v,
                    )
                )
            torch.testing.assert_close(read(x), expected)

    @pytest.mark.cpu_only
    def test_reduction_results_keep_other_partial_axes(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(7)
            for i, j in hl.tile(x.shape, block_size=[4, 4]):
                row = hl.arange(i.block_size)[:, None] + 1
                col = hl.arange(j.block_size)[None, :] + 1
                v = x[i, j] * (row * col)
                maximum = v.max(0)
                var, mean = torch.var_mean(v, -1, False, True)
                out[0] = maximum.values.sum()
                out[1] = (maximum.indices + 1).sum()
                out[2] = var.sum()
                out[3] = mean.sum()
                out[4] = v.softmax(-1).sum()
                out[5] = v.argmax(0).sum()
                out[6] = torch.quantile(v, torch.tensor([0.25, 0.75]), dim=0).sum()
            return out

        x = torch.tensor([[-4.0, -2.0, -3.0], [-1.0, -3.0, -2.0]])
        v = x * torch.arange(1, 3)[:, None] * torch.arange(1, 4)
        maximum = v.max(0)
        expected = torch.stack(
            (
                maximum.values.sum(),
                (maximum.indices + 1).sum(),
                v.var(-1, unbiased=False).sum(),
                v.mean(-1).sum(),
                v.softmax(-1).sum(),
                v.argmax(0).sum(),
                torch.quantile(v, torch.tensor([0.25, 0.75]), dim=0).sum(),
            )
        )
        torch.testing.assert_close(read(x), expected)

    @pytest.mark.cpu_only
    def test_tail_divisors_exclude_padding(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(9, x.numel())
            for t in hl.tile(x.numel(), block_size=4):
                lane = hl.arange(t.block_size, dtype=x.dtype) + 5
                divisor = x[t]
                out[0, t] = torch.remainder(lane, divisor)
                out[1, t] = lane // divisor
                out[2, t] = torch.div(lane, divisor, rounding_mode="trunc")
                out[3, t] = torch.remainder(other=divisor, input=lane)
                inplace = lane.clone()
                buf = torch.empty_like(lane)
                inplace.remainder_(divisor)
                torch.remainder(lane, divisor, out=buf)
                out[4, t] = inplace
                out[5, t] = buf
                # A physically full product can itself be a divisor.
                product = divisor * lane
                out[6, t] = 41 % product
                out[7, t] = 41 // product
                out[8, t] = torch.fmod(lane, divisor)
            return out

        for n in (5, 6, 7):
            x = torch.arange(n, dtype=torch.int32) % 3 + 1
            lane = torch.arange(n, dtype=torch.int32) % 4 + 5
            r, q = lane % x, lane // x
            product = x * lane
            torch.testing.assert_close(
                read(x), torch.stack((r, q, q, r, r, r, 41 % product, 41 // product, r))
            )
        with self.assertRaisesRegex(RuntimeError, "ZeroDivisionError"):
            read(torch.tensor([1, 0], dtype=torch.int32))

    @pytest.mark.cpu_only
    def test_partial_tile_width_as_unsigned_divisor(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            quot = torch.empty_like(x)
            rem = torch.empty_like(x)
            for t in hl.tile(x.numel(), block_size=4):
                quot[t] = x[t] // t.block_size
                rem[t] = x[t] % t.block_size
            return quot, rem

        for dtype in (torch.uint16, torch.uint32, torch.uint64):
            values = [9, 13, 0, 7, torch.iinfo(dtype).max, 30]
            torch.testing.assert_close(
                read(torch.tensor(values, dtype=dtype)),
                (
                    torch.tensor([v // 4 for v in values], dtype=dtype),
                    torch.tensor([v % 4 for v in values], dtype=dtype),
                ),
            )

    @pytest.mark.cpu_only
    def test_partial_axes_move_on_square_blocks(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(6, x.size(0))
            for i, j in hl.tile(x.shape, block_size=[4, 4]):
                v = x[i, j] * (hl.arange(i.block_size)[:, None] + 1)
                out[0, i] = v.t().sum(0)
                out[1, i] = v.movedim(-1, 0).sum(0)
                out[2, i] = torch.moveaxis(v, (0, 1), (1, 0)).sum(0)
                out[3, i] = torch.transpose(input=v, dim0=0, dim1=1).sum(0)
                out[4, i] = v.T.sum(0).mean()
                out[5, i] = v[None, :, :].mT.sum(1).mean()
            return out

        for n in (5, 6, 7):
            x = torch.arange(1.0, 4 * n + 1).reshape(n, 4)
            expected = x.sum(-1) * (torch.arange(n) % 4 + 1)
            means = torch.cat(
                [part.mean().expand_as(part) for part in expected.split(4)]
            )
            torch.testing.assert_close(
                read(x), torch.stack([expected] * 4 + [means] * 2)
            )

    @pytest.mark.cpu_only
    def test_two_partial_axes_survive_views_and_reductions(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = torch.empty_like(x)
            other = torch.empty_like(x)
            for i, j in hl.tile(x.shape, block_size=[4, 4]):
                row = hl.arange(i.block_size)[:, None] + 1
                col = hl.arange(j.block_size)[None, :] + 1
                product = x[i, j] * (row * col)
                out[i, j] = product.permute(1, 0).sum(dim=0).sum()
                other[i, j] = product.transpose(0, 1).sum(dim=1, keepdim=True).sum()
            return out, other

        for shape in ((5, 6), (7, 5)):
            x = torch.arange(1.0, math.prod(shape) + 1).reshape(shape)
            expected = torch.empty_like(x)
            for i in range(0, shape[0], 4):
                for j in range(0, shape[1], 4):
                    v = x[i : i + 4, j : j + 4]
                    row = torch.arange(1, v.size(0) + 1)[:, None]
                    col = torch.arange(1, v.size(1) + 1)[None, :]
                    expected[i : i + 4, j : j + 4] = (v * row * col).sum()
            torch.testing.assert_close(read(x), (expected, expected))

    @pytest.mark.cpu_only
    def test_stack_and_cat_partial_load_with_lanes(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty((2, x.size(0)))
            other = torch.empty_like(out)
            for t in hl.tile(x.size(0), block_size=4):
                lane = hl.arange(t.block_size)
                keep = t.begin + lane < x.size(0)
                v = hl.load(x, [t], extra_mask=keep)
                out[:, t] = torch.stack((v, lane.float()))
                other[:, t] = torch.cat((x[t][None, :], lane[None, :].float()), dim=0)
            return out, other

        for n in (1, 5, 6, 7):
            x = torch.arange(1.0, n + 1)
            expected = torch.stack((x, torch.arange(n) % 4))
            for result in read(x):
                torch.testing.assert_close(result, expected)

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
            result = total(torch.ones(5), cast_first)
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
            result = total(torch.ones(2, 5), outer)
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
                    actual, torch.tensor([1.0, 1.0, 1.0, 1.0, 4.0, 2.0, 10.0])
                )

    @pytest.mark.cpu_only
    def test_product_tail_keywords_and_mutations(self) -> None:
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = torch.empty(10, dtype=torch.long)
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
                # A separate, literal-width result replaces the old layout.
                whole = hl.arange(4).long() + 1
                torch.sort(whole, out=[values, torch.empty_like(whole)])
                out[8] = values.sum()
                out[9] = product.clamp_(min=3).sum()
            return out

        for inference in (False, True):
            with torch.inference_mode(inference):
                actual = read(torch.ones(5, dtype=torch.long))
                self.assertEqual(actual.tolist(), [1, 1, 1, 1, 2, 1, 1, 1, 10, 3])

    @pytest.mark.cpu_only
    def test_product_tail_can_overwrite_its_input(self) -> None:
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = torch.empty(6, dtype=x.dtype)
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
                whole = hl.arange(4).long() + 1
                torch.mul(whole, whole, out=product)
                out[5] = product.sum()
            return out

        for inference in (False, True):
            with torch.inference_mode(inference):
                actual = read(torch.ones(5, dtype=torch.long))
                self.assertEqual(actual.tolist(), [1, 1, 1, 1, 1, 30])

    @pytest.mark.cpu_only
    def test_custom_reduce_fills_clipped_lanes(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(6, x.numel())
            for t in hl.tile(x.numel(), block_size=4):
                v = x[t]
                product = v * (hl.arange(t.block_size) * 0 + 1)
                out[0, t] = hl.reduce(torch.add, v, dim=0, other=3.0)
                out[1, t] = hl.reduce(torch.add, product, dim=0, other=3.0)
                out[2, t], out[3, t] = hl.reduce(
                    _combine_extremes, (v, v), dim=-1, other=(7.0, -2.0)
                )
                out[4, t] = v.sum()
                out[5, t] = hl.reduce(torch.mul, v, other=-0.0)
            return out

        for n in (5, 6, 7):
            x = torch.ones(n)
            total = (n - 4) + 3 * (8 - n)
            zero = -0.0 if (8 - n) % 2 else 0.0
            expected = torch.tensor(
                [[4, total], [4, total], [1, 7], [1, -2], [4, n - 4], [1, zero]],
                dtype=x.dtype,
            )[:, torch.arange(n) // 4]
            actual = read(x)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(actual.signbit(), expected.signbit())

    @pytest.mark.cpu_only
    def test_custom_reduce_fills_clipped_axes_in_views(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            for i, j in hl.tile(x.shape, block_size=[4, 4]):
                v = x[i, j]
                cols = v * (hl.arange(j.block_size) + 1)
                rows = v * (hl.arange(i.block_size)[:, None] + 1)
                result = (
                    hl.reduce(torch.add, v, dim=-1, other=3.0, keep_dims=True),
                    hl.reduce(torch.add, v, other=3.0),
                    hl.reduce(torch.add, v.flatten(), other=3.0),
                    hl.reduce(torch.add, cols.flatten(), other=3.0),
                    hl.reduce(torch.add, rows.flatten(), other=3.0),
                )
            return result

        x = torch.arange(1.0, 7.0).reshape(2, 3)
        padding = (4 * 4 - x.numel()) * 3
        expected = (
            x.sum(-1, keepdim=True) + 3,
            x.sum() + padding,
            x.sum(),
            (x * torch.arange(1, 4)).sum(),
            (x * torch.arange(1, 3)[:, None]).sum(),
        )
        torch.testing.assert_close(read(x), expected)

    @pytest.mark.cpu_only
    def test_custom_reduce_masks_products_and_keeps_the_other_axis(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(4, x.numel())
            for t in hl.tile(x.numel(), block_size=4):
                product = x[t] * (hl.arange(t.block_size) + 1)
                out[0, t] = hl.reduce(torch.maximum, product, dim=0, other=-math.inf)
                out[1, t] = hl.reduce(torch.add, product, other=3.0)
                # Same logical tile, but only the product has full storage.
                # Non-neutral fills make both halves of the mask observable.
                out[2, t], out[3, t] = hl.reduce(
                    _combine_extremes,
                    (product, -x[t]),
                    dim=-1,
                    other=(-2.0, 0.0),
                )
            return out

        x = -torch.arange(1.0, 7.0)
        expected = torch.tensor([[-1, -5], [-30, -11], [-1, -2], [1, 0]], dtype=x.dtype)
        torch.testing.assert_close(read(x), expected[:, [0, 0, 0, 0, 1, 1]])

        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def matrix(x):
            out = x.new_empty(5)
            for i, j in hl.tile(x.shape, block_size=[4, 4]):
                row = hl.arange(i.block_size)[:, None] + 1
                col = hl.arange(j.block_size)[None, :] + 1
                v = x[i, j] * (row * col)
                out[0] = hl.reduce(torch.maximum, v, dim=1, other=-math.inf).sum()
                out[1] = hl.reduce(
                    torch.maximum, v, dim=0, keep_dims=True, other=-math.inf
                ).sum()
                out[2] = hl.reduce(torch.maximum, v.flatten(), other=-math.inf)
                out[3] = hl.reduce(torch.add, v, other=2.0)
                out[4] = v.sum()
            return out

        torch.testing.assert_close(
            matrix(x.view(2, 3)), torch.tensor([-9.0, -14.0, 0.0, -58.0, -78.0])
        )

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
        """A value that a tile sizes (``torch.full([tile], 3)``) has the
        tile's live lanes, including in a partial last block. The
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
    def test_separated_columns_keep_their_axes(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def access(x):
            loaded = torch.zeros_like(x)
            stored = torch.zeros_like(x)
            counts = torch.zeros_like(x)
            masked = torch.zeros_like(x)
            masked_store = torch.zeros_like(x)
            plain_store = torch.zeros_like(x)
            plain_load = torch.zeros_like(x)
            for i, j, k in hl.tile(x.shape, block_size=[2, 4, 4]):
                r = (x.size(0) - 1 - i.index)[:, None]
                c = (x.size(2) - 1 - k.index)[:, None]
                loaded[i, j, k] = x[r, j, c]
                stored[r, j, c] = x[i, j, k]
                hl.atomic_add(counts, [r, j, c], 1)
                keep = (j.begin + hl.arange(j.block_size))[None, :, None] != 1
                masked[i, j, k] = hl.load(x, [r, j, c], extra_mask=keep)
                hl.store(masked_store, [r, j, c], x[i, j, k], extra_mask=keep)
                hl.store(plain_store, [r, j, c], x[i, j, k])
                plain_load[i, j, k] = hl.load(x, [r, j, c])
            return loaded, stored, counts, masked, masked_store, plain_store, plain_load

        for shape in ((2, 3, 2), (3, 5, 5), (1, 1, 1)):
            x = torch.arange(1, math.prod(shape) + 1, dtype=torch.int32).reshape(shape)
            expected = x.flip(0, 2)
            masked = expected.clone()
            masked[:, 1:2] = 0
            torch.testing.assert_close(
                access(x),
                (
                    expected,
                    expected,
                    torch.ones_like(x),
                    masked,
                    masked,
                    expected,
                    expected,
                ),
            )

    @pytest.mark.cpu_only
    def test_separated_index_slice_ellipsis_and_integer(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def access(x):
            sliced = torch.zeros_like(x)
            ellipsis = torch.zeros_like(x)
            row = torch.zeros_like(x)
            updated = torch.zeros_like(x)
            for i, k in hl.tile([x.size(0), x.size(2)], block_size=[2, 2]):
                r = i.index[:, None]
                c = k.index[:, None]
                sliced[i, :, k] = x[r, :, c]
                ellipsis[r, ..., c] = x[i, :, k]
                row[r, 1, c] = x[r, 1, c]
                hl.atomic_add(updated, [r, slice(None), c], x[i, :, k])
                hl.atomic_add(updated, [r, 1, c], 1)
            return sliced, ellipsis, row, updated

        x = torch.arange(27, dtype=torch.int32).reshape(3, 3, 3)
        row = torch.zeros_like(x)
        row[:, 1] = x[:, 1]
        updated = x.clone()
        updated[:, 1] += 1
        torch.testing.assert_close(access(x), (x, x, row, updated))

    @pytest.mark.cpu_only
    def test_separated_matrix_indices_follow_backend_layout(self):
        """Triton's paired lanes versus independent axes in CuTe."""

        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def write(out, rows, r):
            paired = out.new_zeros(6, 3, 6, 2)
            added = torch.zeros_like(paired)
            tiled = torch.zeros_like(out)
            for t in hl.tile(r.numel(), block_size=8):
                a = hl.arange(6)
                x = hl.arange(4)[:, None] * 0 + a[None, :]
                out[x, 1, x] = 1.0
                paired[x, 1, a, rows[0]] = 1.0
                hl.atomic_add(added, [x, 1, a, rows[0]], 1.0)
                tiled[x, t, r[t]] = 1.0
            return out, paired, added, tiled

        rows = torch.tensor([1, 0], dtype=torch.int32)
        r = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.int32)
        expected = torch.zeros(6, 6, 6)
        diagonal = torch.arange(6)
        paired = torch.zeros(6, 3, 6, 2)
        tiled = torch.zeros_like(expected)
        if matchesBackends(["triton"]):
            # The three interpreter cases in test_index_tensor_broadcast.
            expected[diagonal, 1, diagonal] = 1
            paired[diagonal, 1, diagonal, 1] = 1
            tiled[diagonal, :, r] = 1
        else:
            expected[:, 1, :] = 1
            paired[:, 1, :, 1] = 1
            tiled.fill_(1)
        torch.testing.assert_close(
            write(torch.zeros_like(expected), rows, r),
            (expected, paired, 4 * paired, tiled),
        )

    @pytest.mark.cpu_only
    @skipUnlessBackends(["triton"])
    def test_separated_matrix_indices_masked_access(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def access(x, rows, cols):
            gathered = x.new_empty(rows.shape)
            masked = torch.empty_like(gathered)
            stored = torch.zeros_like(x)
            added = torch.zeros_like(x)
            for i, j in hl.tile(rows.shape, block_size=[4, 4]):
                r, c = rows[i, j], cols[i, j]
                keep = hl.arange(j.block_size) != 1
                gathered[i, j] = x[r, 1, c]
                v = hl.load(x, [r, 1, c], extra_mask=keep)
                masked[i, j] = v
                hl.store(stored, [r, 1, c], v + 1, extra_mask=keep)
                hl.atomic_add(added, [r, 1, c], v + 1, extra_mask=keep)
            return gathered, masked, stored, added

        x = torch.arange(60.0).reshape(5, 2, 6)
        order = torch.arange(30).view(5, 6).flip(0, 1)
        rows, cols = order // 6, order % 6
        gathered = x[rows, 1, cols]
        keep = torch.arange(6) % 4 != 1
        masked = torch.where(keep, gathered, 0)
        stored = torch.zeros_like(x)
        stored[rows, 1, cols] = torch.where(keep, gathered + 1, 0)
        torch.testing.assert_close(
            access(x, rows.short(), cols.int()), (gathered, masked, stored, stored)
        )

    @pytest.mark.cpu_only
    def test_independent_matrix_index_keeps_a_clipped_axis(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def access(x, rows):
            out = torch.zeros((3, 2, 1, 3), dtype=x.dtype)
            for i, j, k in hl.tile([3, 2, 3], block_size=[2, 2, 2]):
                matrix = rows[i, j]
                c = k.index[:, None]
                out[i, j, :, k] = x[matrix, None, c]
            return out

        x = torch.arange(18, dtype=torch.int32).reshape(6, 3)
        rows = torch.tensor([[1, 5], [4, 0], [2, 3]], dtype=torch.int16)
        torch.testing.assert_close(access(x, rows), x[rows.long()][:, :, None, :])

    @pytest.mark.cpu_only
    def test_a_load_through_none_between_index_tensors_of_two_dims(self):
        """The new axis separates index tensors even when both are columns."""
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
            with self.subTest(form=form):
                actual = kernel(
                    torch.zeros(shape, dtype=torch.int32), x, rows, cols, form
                )
                expected = x[rows][:, cols] if form == "gathered" else x
                torch.testing.assert_close(actual, expected.reshape(shape))

    @pytest.mark.cpu_only
    def test_a_store_through_none_between_index_tensors_of_two_dims(self):
        """A number reaches the full product, including off-diagonal elements."""
        kernel = helion.kernel(
            _store_through_none_between_index_tensors, ref_mode=helion.RefMode.EAGER
        )
        for form in ("two columns", "two rows", "a product"):
            with self.subTest(form=form):
                actual = kernel(torch.zeros((2, 2), dtype=torch.int32), form)
                torch.testing.assert_close(actual, torch.ones_like(actual))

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
    def test_none_behind_a_zero_dim_index_tensor_and_two_more(self):
        """A separator anywhere in the group makes all tensors independent."""
        kernel = helion.kernel(
            _through_none_behind_a_zero_dim_index_tensor,
            ref_mode=helion.RefMode.EAGER,
        )
        x = torch.arange(8, dtype=torch.int32).reshape(2, 2, 2)
        rows = torch.tensor([1, 0])
        for form in ("load, two columns", "load, one-dimensional"):
            out = kernel(torch.zeros((1, 2, 2), dtype=torch.int32), x, rows, form)
            torch.testing.assert_close(out, x[1:2])
        for form in ("store, one-dimensional", "atomic"):
            out = kernel(torch.zeros((2, 2, 2), dtype=torch.int32), x, rows, form)
            self.assertEqual(out.tolist(), [[[0, 0], [0, 0]], [[1, 1], [1, 1]]])
        with self.assertRaisesRegex(
            IndexError, "None beside a zero-dimensional index tensor"
        ):
            kernel(torch.zeros_like(x), x, rows, "hl.store, None in front")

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
        """Keep any unindexed trailing dimensions behind the product."""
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
        out = kernel(
            torch.zeros((2, 2, 2, 2), dtype=torch.int32),
            x.reshape(1, 2, 2, 2),
            rows,
            "store of a tensor",
        )
        torch.testing.assert_close(out[1], x)
        self.assertEqual(out[0].count_nonzero().item(), 0)

    @pytest.mark.cpu_only
    def test_store_of_a_tile_sized_value_through_none_in_tiles_of_one(self):
        """A tile-sized value also fits behind a ``None`` between two
        index tensors of one lane each."""
        kernel = helion.kernel(
            _store_of_a_tile_sized_value_through_none, ref_mode=helion.RefMode.EAGER
        )
        out = kernel(torch.zeros((1, 1, 1), dtype=torch.int32))
        self.assertEqual(out.tolist(), [[[7]]])

    @pytest.mark.cpu_only
    def test_store_through_none_with_a_gathered_index_out_of_range(self):
        """Each valid column reaches both rows, even beside an invalid column."""
        kernel = helion.kernel(
            _store_through_none_and_a_gathered_index, ref_mode=helion.RefMode.EAGER
        )
        rows = torch.tensor([1, 0])
        # Every column in range, one past the dim, one below it.
        for cols in ([0, 2], [0, 5], [0, -1]):
            with self.subTest(cols=cols):
                out = kernel(
                    torch.zeros((2, 2, 3, 2), dtype=torch.int64),
                    rows,
                    torch.tensor(cols),
                    "a slice in front",
                )
                want = torch.zeros_like(out)
                want[:, :, 0] = 5
                if cols[1] == 2:
                    want[:, :, 2] = 5
                torch.testing.assert_close(out, want)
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
    def test_store_through_a_tile_beside_a_column(self):
        """A tile separates a column from a scalar. Store each row's own values."""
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
        want[:, :, 1] = x
        self.assertEqual(out.tolist(), want.tolist())

    @pytest.mark.cpu_only
    def test_store_of_a_number_through_none_drops_out_of_bounds(self):
        """Use the actual indexed dimension, dropping invalid columns."""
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
        self.assertEqual(out.tolist(), want.tolist())
        out = kernel(torch.zeros((2, 2, 2, 5), dtype=torch.int64), torch.tensor([0, 3]))
        want = torch.zeros_like(out)
        want[:, :, 0] = 7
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
    def test_atomics_with_separated_indices_combine_repeated_elements(self):
        """Where the atomics index as a subscript does, they still update
        lane by lane: the lanes that name one element all apply, and each
        returns the value it replaced.  Three rows that are all row 0 flip
        each element three times."""
        kernel = helion.kernel(
            _atomic_xor_of_repeated_rows_through_none, ref_mode=helion.RefMode.EAGER
        )
        old = torch.full((3, 1, 2), -1, dtype=torch.int32)
        out = kernel(
            torch.zeros((1, 2, 2), dtype=torch.int32),
            old,
            torch.tensor([[0], [0], [0]]),
            torch.tensor([[0, 1]]),
        )
        self.assertEqual(out.tolist(), [[[1, 0], [1, 0]]])
        self.assertEqual(old.tolist(), [[[0, 0]], [[1, 1]], [[0, 0]]])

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
    def test_atomics_with_separated_indices_skip_a_lane_out_of_range(self):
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
                old = torch.full((2, 1, 2), -1, dtype=torch.int32)
                out = kernel(
                    torch.arange(12, dtype=torch.int32).reshape(2, 3, 2),
                    old,
                    r,
                    torch.tensor(cols),
                )
                self.assertEqual(out.tolist(), want.tolist())
                self.assertEqual(old.tolist(), [[[0, edge[0]]], [[6, edge[1]]]])

    @pytest.mark.cpu_only
    def test_atomics_with_separated_indices_skip_a_lane_out_of_range_before_none(self):
        """As above with the element out of range in the index tensor in
        front of the ``None``."""
        kernel = helion.kernel(
            _atomic_xchg_through_a_gathered_row, ref_mode=helion.RefMode.EAGER
        )
        old = torch.full((2, 1, 2), -1, dtype=torch.int32)
        out = kernel(
            torch.arange(12, dtype=torch.int32).reshape(2, 3, 2),
            old,
            torch.tensor([[0], [5]]),
            torch.tensor([[0, 1]]),
        )
        want = torch.arange(12, dtype=torch.int32).reshape(2, 3, 2)
        want[0, :2, 0] = 5
        self.assertEqual(out.tolist(), want.tolist())
        self.assertEqual(old.tolist(), [[[0, 2]], [[6, 8]]])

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
    def test_keyword_reshape_keeps_partial_rows(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros(3)
            for t in hl.tile(3, block_size=4):
                out[t] = torch.reshape(input=x[t, :], shape=(t, -1)).sum(-1)
            return out

        x = torch.arange(24.0).reshape(3, 8)
        torch.testing.assert_close(read(x), x.sum(-1))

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
        torch.testing.assert_close(read(torch.zeros(7)), torch.full((7,), 3.0))

    @pytest.mark.cpu_only
    def test_live_sizes_in_views_and_factories(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty((10, x.size(0)))
            for i, j in hl.tile([x.size(0), 3], block_size=[4, 4]):
                v = x[i, :].reshape([i, 1, 8]).expand(i, j, 8)
                out[0, i] = v.sum(-1).sum(-1)
                out[1, i] = x[i, :].view(i, -1).sum(-1)
                out[2, i] = x[i, 0].reshape([i, 1]).expand(i, 8).sum(-1)
                out[3, i] = torch.ones(size=torch.Size([i])).sum()
                out[4, i] = torch.full([i], 2.0).sum()
                out[5, i] = x.new_ones(size=[i]).sum()
                out[6, i] = torch.ones(i, j).sum()
                out[7, i] = torch.ones([i.block_size]).sum()
                out[8, i] = torch.ones([i]).view(i.block_size, 1).sum()
                out[9, i] = torch.reshape(input=x[i, :], shape=(i.block_size, -1)).sum(
                    -1
                )
            return out

        for size in (1, 3, 5, 6, 7, 8):
            x = torch.arange(size * 8, dtype=torch.float32).reshape(size, 8)
            live = torch.full((size,), 4.0)
            live[size // 4 * 4 :] = size % 4
            expected = torch.stack(
                (
                    x.sum(-1) * 3,
                    x.sum(-1),
                    x[:, 0] * 8,
                    live,
                    live * 2,
                    live,
                    live * 3,
                    live,
                    live,
                    x.sum(-1),
                )
            )
            torch.testing.assert_close(read(x), expected)

    @pytest.mark.cpu_only
    def test_single_live_lane_survives_view(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(6, x.numel())
            for t in hl.tile(x.numel(), block_size=4):
                lane = hl.arange(t.block_size) + 1
                v = x[t]
                out[0, t] = (v.view(1, -1) * lane).sum()
                out[1, t] = (v.reshape(-1, 1) * lane[:, None]).sum()
                row = torch.reshape(input=v, shape=(1, -1))
                out[2, t] = (row.squeeze(0) + lane).sum()
                out[3, t] = (v.view(-1, 1).expand(-1, 2) * lane[:, None]).sum()
                # A real singleton broadcasts over either range. Only the
                # tile's range carries its mask through the reduction.
                out[4, t] = (x[:1].view(1, -1) * lane).sum()
                out[5, t] = (x[:1].view(1, -1) * (hl.arange(4) + 1)).sum()
            return out

        for n in (1, 5, 6, 7):
            x = torch.arange(1.0, n + 1)
            expected = torch.empty(6, n)
            for start in range(0, n, 4):
                v = x[start : start + 4]
                lane = torch.arange(1, v.numel() + 1)
                total = (v * lane).sum()
                expected[:, start : start + 4] = torch.stack(
                    (
                        total,
                        total,
                        (v + lane).sum(),
                        2 * total,
                        lane.sum() * x[0],
                        10 * x[0],
                    )
                )[:, None]
            torch.testing.assert_close(read(x), expected)

    @pytest.mark.cpu_only
    def test_views_with_derived_block_sizes(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(3, *x.shape)
            for t in hl.tile(x.size(0), block_size=4):
                v = torch.ones([t, 2]).reshape(t.block_size * 2).reshape(t, 2)
                out[0, t, :] = v
                flat = x[t, :].view(2 * t.block_size)
                out[1, t, :] = flat.reshape(t, -1)
                out[2, t, :] = flat.reshape(-1, 2)
            return out

        for n in (1, 5, 6, 7):
            x = torch.arange(1.0, n * 2 + 1).reshape(n, 2)
            torch.testing.assert_close(read(x), torch.stack((torch.ones_like(x), x, x)))

    @pytest.mark.cpu_only
    def test_explicit_block_widths_keep_storage_and_mask_reductions(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x, idx):
            out = x.new_empty(8, x.numel())
            for t in hl.tile(x.numel(), block_size=4):
                v = x[t]
                out[0, idx[t]] = v + torch.zeros([t.block_size])
                out[1, idx[t]] = hl.zeros([t.block_size]) + v
                out[2, idx[t]] = x.new_full([t.block_size], 2.0)
                r = hl.arange(t.begin, t.begin + t.block_size)
                out[3, t] = (v + r).sum()
                out[4, t] = (v + torch.ones(size=[t.block_size])).sum()
                out[5, t] = hl.full([t.block_size], 2.0).sum()
                out[6, t] = torch.full([4], 2.0).sum()
                out[7, t] = r.sum()
            return out

        for n in (5, 6, 7):
            x = torch.arange(1.0, n + 1)
            idx = torch.arange(n).flip(0)
            expected = torch.empty(8, n)
            expected[:2] = x[idx]
            expected[2] = 2
            for start in (0, 4):
                v = x[start : start + 4]
                r = torch.arange(start, start + v.numel())
                expected[3:, start : start + 4] = torch.tensor(
                    [(v + r).sum(), (v + 1).sum(), 2 * v.numel(), 8, r.sum()]
                )[:, None]
            torch.testing.assert_close(read(x, idx), expected)

        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def widths(x):
            for i, j in hl.tile(x.shape, block_size=[4, 4]):
                rows = hl.arange(i.begin, i.begin + i.block_size)
                cols = hl.arange(j.begin, j.block_size + j.begin)
                ones = hl.full([j.block_size], 1.0)
                scan = hl.associative_scan(torch.add, ones, dim=0, reverse=True)
                literal = hl.arange(i.block_size, i.block_size + 4)
                sums = (
                    rows.sum(),
                    cols.sum(),
                    ones.sum(),
                    literal.sum(),
                    torch.stack((ones, ones)).sum(1).sum(0),
                    torch.ones([2 * i.block_size // 2]).sum(),
                    torch.ones([i.block_size // 2 * 2]).sum(),
                )
            return sums, scan

        # Equal physical widths, distinct masks. An explicit block scan
        # still runs over all four lanes.
        sums, scan = widths(torch.ones(2, 3))
        self.assertEqual([v.item() for v in sums], [1, 3, 3, 22, 6, 2, 4])
        torch.testing.assert_close(scan, torch.arange(4.0, 0.0, -1))

    @pytest.mark.cpu_only
    def test_partial_pointwise_results_at_independent_block_indices(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(10, 8)
            for t in hl.tile(x.numel(), block_size=4):
                # The literal range stores even the lanes past the tile.
                pos = t.begin + hl.arange(4)
                lane = hl.arange(t.block_size).float()
                w = torch.ones([t.block_size])
                out[0, pos] = x[t] + w
                out[1, pos] = x[t] + hl.arange(t.begin, t.begin + t.block_size)
                out[2, pos] = torch.addcmul(torch.ones([t]), lane, lane)
                out[3, pos] = torch.addcdiv(x.new_full([t], 2.0), lane, w)
                v = torch.ones([t])
                copied = v.clone()
                v.fill_(2)
                out[4, pos] = torch.addcmul(copied, lane, lane)
                out[5, pos] = torch.addcmul(v, lane, lane)
                out[6, pos] = (x[t] + lane) + hl.arange(4)
                product = x[t] * (lane + 1)
                out[7, pos] = product + hl.arange(4)
                out[8, pos] = product
                out[9, pos] = (product + 1) + hl.arange(4)
            return out

        for n in (5, 6, 7):
            x = torch.arange(1.0, n + 1)
            padded = torch.cat((x, x.new_zeros(8 - n)))
            pos = torch.arange(8)
            lane = pos % 4
            expected = torch.stack(
                (
                    padded + 1,
                    padded + pos,
                    1 + lane * lane,
                    2 + lane,
                    1 + lane * lane,
                    2 + lane * lane,
                    padded + 2 * lane,
                    padded * (lane + 1) + lane,
                    padded * (lane + 1),
                    padded * (lane + 1) + 1 + lane,
                )
            )
            torch.testing.assert_close(read(x), expected)

    @pytest.mark.cpu_only
    def test_partial_factory_folded_with_a_short_load(self):
        read = helion.kernel(_folded_factory_and_load, ref_mode=helion.RefMode.EAGER)
        for n in (5, 6, 7):
            x = torch.arange(1.0, 2 * n + 1).reshape(2, n)
            y = x.flip(1)
            expected = x.new_empty(5, n)
            for start in (0, 4):
                a, b = x[:, start : start + 4], y[:, start : start + 4]
                expected[:, start : start + 4] = (a + b).sum()
                # Flattening merges the tile dimension into a physical
                # width. The last quotient includes zero divided by zero.
                expected[[2, 4], start : start + 4] = (
                    (a / b).sum() if a.size(1) == 4 else torch.nan
                )
            padded = x.new_zeros(2, 4)
            padded[:, : n - 4] = (x + y)[:, 4:]
            torch.testing.assert_close(
                read(x, y), (expected, padded.flatten()), equal_nan=True
            )

    @pytest.mark.cpu_only
    def test_partial_factory_integer_subscript(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(8)
            for t in hl.tile(x.numel(), block_size=4):
                pos = t.begin + hl.arange(4)
                v = torch.ones([t, 2])
                out[pos] = v[:, 0]
            return out

        torch.testing.assert_close(read(torch.empty(6)), torch.ones(8))

    @pytest.mark.cpu_only
    def test_partial_factory_narrow_keeps_other_axes(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def read(x):
            for t in hl.tile(x.numel(), block_size=4):
                total = torch.ones([t, 2]).narrow(1, 0, 1).sum()
            return total

        torch.testing.assert_close(read(torch.empty(6)), torch.tensor(2.0))

    @pytest.mark.cpu_only
    def test_partial_factory_reductions_keep_live_views(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_zeros(5, 4)
            for i, j in hl.tile(x.shape, block_size=[4, 4]):
                p = hl.arange(4)
                v = hl.full([i, j], 2.0)
                v.add_(10 * hl.arange(i.block_size)[:, None] + hl.arange(j.block_size))
                total = torch.sum(input=v, dim=-1, keepdim=True)
                maximum = v.max(0)
                out[0, p] = total.squeeze(-1)
                out[1, p] = maximum.values
                out[2, p] = maximum.indices.float()
                out[3, p] = total.mean()
                out[4, p] = maximum.values.sum()
            return out, total, maximum.values, v

        for m, n in ((1, 3), (2, 2), (3, 1), (4, 4)):
            v = 2.0 + 10 * torch.arange(m)[:, None] + torch.arange(n)
            total = v.sum(-1, keepdim=True)
            maximum = v.max(0)
            expected = torch.zeros(5, 4)
            expected[0, :m] = total[:, 0]
            expected[1] = -torch.inf
            expected[1, :n] = maximum.values
            expected[2, :n] = maximum.indices
            expected[3] = total.mean()
            expected[4] = maximum.values.sum()
            torch.testing.assert_close(
                read(torch.empty(m, n)), (expected, total, maximum.values, v)
            )

    @pytest.mark.cpu_only
    def test_partial_factory_reduction_out_and_views(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(4, 4)
            for t in hl.tile(x.numel(), block_size=4):
                p = hl.arange(4)
                v = torch.full([t, 2], 3.0)
                buf = torch.ones([t])
                alias = buf.view(-1)
                total = torch.sum(v, dim=1, out=buf)
                out[0, p] = total
                alias.add_(1)
                out[1, p] = buf
                out[2, p] = total
                out[3, p] = total.sum()
                # An ordinary buffer of the live shape must not resize.
                live = torch.empty_like(x)
                torch.sum(v, dim=1, out=live)
                full = torch.empty([t.block_size])
                torch.sum(v, dim=1, out=full)
            return out, live, total, full

        for n in (1, 2, 3):
            total = torch.zeros(4)
            total[:n] = 6
            expected = torch.stack(
                (total, total + 1, total + 1, torch.full((4,), 7.0 * n))
            )
            torch.testing.assert_close(
                read(torch.empty(n)),
                (expected, total[:n], total[:n] + 1, total),
            )

    @pytest.mark.cpu_only
    def test_partial_factory_reuses_live_sizes(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(6, 4, 4)
            for i, j in hl.tile(x.shape, block_size=[4, 4]):
                p = hl.arange(4)
                tile = x[i, j]
                row = torch.full([1], 2.0).expand(tile.size(-1))
                expanded = row.expand(i, -1)
                out[0, p, p] = expanded
                out[1, p, p] = hl.full([i, row.size(0)], 3.0)
                out[2, p, p] = x.new_ones(size=expanded.T.shape)
                out[3, p, p] = torch.ones(1).expand_as(tile)
                out[4, p, p] = torch.ones(1).broadcast_to(tile.size())
                out[5, p, p] = torch.broadcast_to(input=torch.ones(1), size=tile.shape)
                # A size that came from the literal dimension in the
                # factory must stay a literal even when it equals i or j.
                shape = torch.ones([i, 2]).size()
                literal = torch.ones(1).expand(size=shape)
                loaded = tile.expand(i, j)
                matching = expanded.expand_as(x)
            return out, expanded, literal, loaded, matching

        for m, n in ((1, 2), (2, 3), (2, 2), (3, 1)):
            x = torch.arange(m * n, dtype=torch.float32).reshape(m, n)
            expected = torch.tensor([2.0, 3.0, 1.0, 1.0, 1.0, 1.0])
            torch.testing.assert_close(
                read(x),
                (
                    expected[:, None, None].expand(-1, 4, 4),
                    torch.full_like(x, 2.0),
                    torch.ones(m, 2),
                    x,
                    torch.full_like(x, 2.0),
                ),
            )

    @pytest.mark.cpu_only
    def test_partial_factory_mutations_keep_physical_lanes(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_full((12, 8), -1)
            for t in hl.tile(x.numel(), block_size=4):
                pos = t.begin + hl.arange(4)
                lane = hl.arange(t.block_size).float()
                v = torch.ones([t])
                alias = v.view(-1)
                v *= 3
                out[0, pos] = alias + lane
                saved = alias.clone()
                alias.add_(lane)
                out[1, pos] = v
                out[2, pos] = saved
                torch.mul(lane, v, out=alias)
                out[3, pos] = v + hl.arange(4)
                torch.fill_(input=alias, value=2.0)
                out[4, pos] = lane / v
                alias.zero_()
                out[5, pos] = v + lane
                alias.copy_(x[t])
                out[6, pos] = v
                out[7, t] = v.sum()
                torch.add(x[t], 1.0, out=v)
                out[8, pos] = alias + lane
                out[9, pos] = v
                alias.fill_(2)
                out[10, pos] = lane / alias
                out[11, pos] = v[None, :].clone().squeeze(0) + lane
            return out

        for inference in (True, False):
            with torch.inference_mode(inference):
                x = torch.arange(1.0, 7.0)
                lane = torch.arange(8) % 4
                padded = torch.cat((x, torch.zeros(2)))
                torch.testing.assert_close(
                    read(x),
                    torch.stack(
                        (
                            lane + 3,
                            lane + 3,
                            torch.full_like(lane, 3),
                            lane * (lane + 3) + lane,
                            lane / 2,
                            lane,
                            padded,
                            torch.tensor([10.0] * 4 + [11.0] * 2 + [-1.0] * 2),
                            padded + 1 + lane,
                            padded + 1,
                            lane / 2,
                            2 + lane,
                        )
                    ),
                )

    @pytest.mark.cpu_only
    def test_partial_factory_divisor_after_copy(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = torch.full((4, 4), -1, dtype=torch.int64)
            for t in hl.tile(x.numel(), block_size=4):
                lane = hl.arange(t.block_size, dtype=x.dtype) + 7
                divisor = x.new_ones([t])
                alias = divisor.view(-1)
                alias.copy_(x[t])
                out[0, t] = (lane // divisor).long()
                out[1, :] = alias.long()
                divisor.fill_(3)
                out[2, :] = (lane // alias).long()
                out[3, :] = (lane % alias).long()
            return out

        for dtype in (torch.int32, torch.uint32):
            torch.testing.assert_close(
                read(torch.tensor([2, 4], dtype=dtype)),
                torch.tensor(
                    [[3, 2, -1, -1], [2, 4, 0, 0], [2, 2, 3, 3], [1, 2, 0, 1]]
                ),
            )
        with self.assertRaisesRegex(RuntimeError, "ZeroDivisionError"):
            read(torch.tensor([2, 0], dtype=torch.int32))

    @pytest.mark.cpu_only
    def test_partial_factory_stores_restore_only_independently_indexed_axes(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def write(x):
            out = x.new_full((4, 4, 4), -1)
            for i, j in hl.tile(x.shape, block_size=[4, 4]):
                p = hl.arange(4)
                row = hl.arange(i.block_size)[:, None]
                col = hl.arange(j.block_size)[None, :]
                v = hl.full([i, j], 2.0)
                v.add_(10 * row + col)
                out[0, p, p] = v
                out[1, i, p] = v
                hl.store(out, [2, p, j], v)
                out[3, i, j] = v.sum()
            return out

        x = torch.empty(2, 3)
        expected = torch.full((4, 4, 4), -1.0)
        block = 2 + torch.arange(4)[:, None] * 10 + torch.arange(4)
        expected[0] = block
        expected[1, :2] = block[:2]
        expected[2, :, :3] = block[:, :3]
        expected[3, :2, :3] = block[:2, :3].sum()
        torch.testing.assert_close(write(x), expected)

    @pytest.mark.cpu_only
    def test_partial_factory_live_consumers(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x, w):
            for t in hl.tile(x.size(0), block_size=4):
                rows = x[t, :]
                v = hl.full([t, 2], 2.0)
                scan = hl.associative_scan(torch.add, v, dim=0, reverse=True)
                # A plain slice has the right live shape but supplies
                # no values for the rest of the block.
                local = v.clone()
                local.copy_(x[:, :])
                result = (
                    scan,
                    torch.addmm(v, rows, w),
                    rows.T @ v,
                    hl.dot(rows, w, acc=v),
                    torch.cat((v, rows), dim=0),
                    local,
                    torch.addcmul(v, x[:, :], x[:, :]),
                )
            return result

        w = torch.tensor([[1.0, -2.0], [3.0, 4.0]])
        for n in (1, 2, 3):
            x = torch.arange(n * 2.0).reshape(n, 2)
            v = torch.full_like(x, 2.0)
            # CPU lacks the out_dtype overload used by hl.dot. Keep its
            # input and accumulator checks and use the same fp32 matmul.
            with patch.object(
                torch, "mm", lambda a, b, out_dtype: a.to(out_dtype) @ b.to(out_dtype)
            ):
                actual = read(x, w)
            torch.testing.assert_close(
                actual,
                (
                    v.flip(0).cumsum(0).flip(0),
                    v + x @ w,
                    x.T @ v,
                    v + x @ w,
                    torch.cat((v, x)),
                    x,
                    v + x.square(),
                ),
            )

    @pytest.mark.cpu_only
    def test_partial_factory_views_and_divisors(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x, scalar):
            out = x.new_empty(9, 2, 4)
            for t in hl.tile(x.size(0), block_size=4):
                lane = hl.arange(t.block_size).float()
                v = torch.zeros([t, 2])
                alias = v.transpose(0, 1)
                alias.copy_(lane + 2)
                alias.select(0, 1).mul_(2)
                out[0, :, :] = v.T + lane
                out[1, :, :] = lane / alias
                out[2, :, :] = (8 / alias.flatten()).reshape(2, -1)
                out[3, :, :] = alias / scalar
                out[4, :, :] = torch.full_like(x[t, :].T.flatten(), 7.0).reshape(2, -1)
                out[5, :, :] = alias.to(scalar).sum(-1, keepdim=True)
                out[6, :, :] = v.reshape(t, 2).T + lane
                out[7, :, :] = torch.ones([t, 1]).expand(t, 2).T + lane
                v.view(int(t.block_size), -1).add_(1)
                out[8, :, :] = alias
            return out

        lane = torch.arange(4.0)
        v = torch.stack((lane + 2, 2 * (lane + 2)))
        for n in (1, 2, 3):
            x = torch.arange(n * 2.0).reshape(n, 2)
            want = torch.stack(
                (
                    v + lane,
                    lane / v,
                    8 / v,
                    v / 3,
                    torch.full_like(v, 7),
                    v[:, :n].sum(-1, keepdim=True).expand_as(v),
                    v + lane,
                    torch.ones_like(v) + lane,
                    v + 1,
                )
            )
            torch.testing.assert_close(read(x, torch.tensor(3)), want)

    @pytest.mark.cpu_only
    def test_padded_pointwise_indices_only_access_live_lanes(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def write(x, offsets):
            out = x.new_zeros(4, 8)
            for t in hl.tile(x.numel(), block_size=4):
                lane = hl.arange(t.block_size)
                index = offsets[t] + lane
                out[0, index] = x[t]
                out[1, index] = x[t] + lane
                hl.store(out, [2, index], x[t] + lane, extra_mask=lane >= 0)
                hl.atomic_add(out, [3, index], x[t] + lane)
            return out

        for n in (5, 6, 7):
            x = torch.arange(1.0, n + 1)
            offsets = torch.arange(n, dtype=torch.int32) // 4 * 4
            expected = torch.zeros(4, 8)
            expected[0, :n] = x
            expected[1:, :n] = x + torch.arange(n) % 4
            torch.testing.assert_close(write(x, offsets), expected)

    @pytest.mark.cpu_only
    def test_compound_pointwise_over_a_partial_tile(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(8, x.numel())
            for t in hl.tile(x.numel(), block_size=4):
                lane = hl.arange(t.block_size).float()
                v = torch.ones([t])
                out[0, t] = torch.addcmul(v, lane, lane)
                out[1, t] = torch.addcdiv(v, lane, v)
                out[2, t] = v.addcmul(lane, lane).sum()
                out[3, t] = torch.addcdiv(input=lane, tensor1=lane, tensor2=v).sum()
                out[4, t] = torch.lerp(v, lane, 0.5)
                out[5, t] = lane.clone().addcdiv_(lane, v).sum()
                out[6, t] = v.clone().addcmul_(lane, lane)
                out[7, t] = torch.addcmul(v, lane, lane, out=torch.empty_like(v))
            return out

        for n in (5, 6, 7):
            expected = torch.empty(8, n)
            for start in range(0, n, 4):
                size = min(4, n - start)
                lane = torch.arange(size).float()
                expected[0, start : start + 4] = 1 + lane * lane
                expected[1, start : start + 4] = 1 + lane
                expected[2, start : start + 4] = (1 + lane * lane).sum()
                expected[3, start : start + 4] = 2 * lane.sum()
                expected[4, start : start + 4] = (1 + lane) / 2
            expected[5] = expected[3]
            expected[6:] = expected[0]
            torch.testing.assert_close(read(torch.ones(n)), expected)

    @pytest.mark.cpu_only
    def test_derived_width_with_an_inferred_dimension(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(4, x.numel())
            for t in hl.tile(x.numel(), block_size=4):
                v = torch.ones([t, 4])
                out[0, t] = v.reshape(t.block_size * 2 // 2, -1).sum(-1)
                out[1, t] = v.reshape(+t.block_size, -1).sum(-1)
                out[2, t] = v.reshape(int(t.block_size), -1).sum(-1)
                w = x.new_full((4, t), 2.0).T
                out[3, t] = (w + 1).view(int(t.block_size), -1).sum(-1)
            return out

        for n in range(5, 8):
            expected = torch.full((4, n), 4.0)
            expected[3] = 12
            torch.testing.assert_close(read(torch.ones(n)), expected)

    @pytest.mark.cpu_only
    def test_plain_width_follows_the_source_of_the_axis(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            for t in hl.tile(x.size(0), block_size=4):
                width = int(t.block_size)
                rows = x[t, :]
                # A factory uses its size argument even if its receiver
                # happens to have the same live shape.
                factory = rows.new_ones(size=(t, 4))
                local = hl.full([t, 4], 2.0)
                views = (
                    factory.view(width, -1),
                    rows.view(width, -1),
                    local.view(4, -1),
                )
            return views

        x = torch.arange(8.0).reshape(2, 4)
        torch.testing.assert_close(
            read(x), (torch.ones_like(x), x.view(4, 2), torch.full((4, 2), 2.0))
        )

    @pytest.mark.cpu_only
    def test_integer_width_operations_on_loaded_rows(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            for t in hl.tile(x.size(0), block_size=4):
                v = x[t, :]
                b = t.block_size
                views = (
                    v.view(+b, -1),
                    v.reshape(8 + (-b), -1),
                    v.view(abs(b), -1),
                    v.view(b % 5, -1),
                    v.reshape(20 % (b + 4), -1),
                    v.view(divmod(b, 5)[1], -1),
                    v.view((b | 1) & 6, -1),
                    v.view(1 << (b // 2), -1),
                    v.reshape(b**1, -1),
                    v.view(1 << (b - 1).bit_length(), -1),
                )
            return views

        x = torch.arange(8.0).reshape(2, 4)
        torch.testing.assert_close(read(x), (x,) * 10)

    @pytest.mark.cpu_only
    def test_squeeze_keeps_a_clipped_axis(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(3, x.numel())
            for t in hl.tile(x.numel(), block_size=4):
                lane = hl.arange(t.block_size) + 1
                v = x[t].view(1, -1)
                out[0, t] = (v.squeeze() * lane).sum()
                out[1, t] = (torch.squeeze(v, (0, 1)) * lane).sum()
                out[2, t] = (x[t].squeeze(-1) * lane).sum()
            return out

        x = torch.ones(5)
        expected = torch.tensor([10.0, 10.0, 10.0, 10.0, 1.0])
        torch.testing.assert_close(read(x), expected.expand(3, 5))

    @pytest.mark.cpu_only
    def test_subscript_keeps_folded_axis(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(3)
            for t in hl.tile(x.size(0), block_size=4):
                v = (x[t, :] * torch.ones([t.block_size, 2])).flatten()
                out[0] = v[:].mean()
                out[1] = v[None, ..., None].mean()
                out[2] = (41 // v.int()[:]).sum()
            return out

        torch.testing.assert_close(
            read(torch.ones(6, 2)), torch.tensor([1.0, 1.0, 164.0])
        )

    @pytest.mark.cpu_only
    def test_boolean_index_keeps_partial_axes(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x, flag, mask):
            for t in hl.tile(x.numel(), block_size=4):
                v = x[t] * (hl.arange(t.block_size) + 1)
                flat = (v[:, None] * torch.ones(2)).flatten()
                grid = v[None, None, :].expand(2, 3, -1)
                values = (
                    x[True, :],
                    x[False, :],
                    v[True, :].mean(-1),
                    v[flag, ...].mean(-1),
                    flat[True, :].mean(-1),
                    flat[flag, :, None].mean(1),
                    grid[mask, :].mean(-1),
                    grid[t.index, True, :, :].mean(-1),
                    grid.movedim(-1, 0)[:, True, :, flag, :].mean(1),
                )
            return values

        x = torch.tensor([3.0, 7.0])
        mean = (x * torch.arange(1, 3)).mean().view(1)
        mask = torch.tensor([[True, False, False], [False, True, True]])
        torch.testing.assert_close(
            read(x, torch.tensor(True), mask),
            (
                x[True, :],
                x[False, :],
                mean,
                mean,
                mean,
                mean[:, None],
                mean.expand(3),
                mean.expand(2, 3),
                mean.expand(1, 2, 3),
            ),
        )

    @pytest.mark.cpu_only
    def test_reshape_partial_load_by_live_size(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            for t in hl.tile(x.size(0), block_size=4):
                v = x[t, :]
                flat = v.view(v.numel())
                grouped = v.reshape(v.size(0) * 3, 2)
                regrouped = flat.reshape(grouped.shape)
                grouped.add_(1)
                total = regrouped.sum(-1).sum()
            return flat, grouped, regrouped, total

        x = torch.arange(36.0).reshape(6, 6)
        tail = x[4:]
        torch.testing.assert_close(
            read(x),
            (
                (tail + 1).flatten(),
                (tail + 1).reshape(6, 2),
                (tail + 1).reshape(6, 2),
                tail.sum() + 24,
            ),
        )

    @pytest.mark.cpu_only
    def test_live_reshape_reuses_its_shape_and_storage(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(x.numel())
            for t in hl.tile(x.size(1), block_size=4):
                base = x[:, t]
                alias = torch.reshape(input=base, shape=(base.numel(),))
                saved = alias.size()
                physical = base.flatten()
                alias.add_(2)
                out[:] = alias
                stats = alias.mean(), alias.sum(), physical.sum()
                other = torch.ones(saved)
                other.add_(1)
                unmerged = other.reshape(base.shape)
                duplicate = physical.view(saved)
                restored = alias.reshape(base.size())
                totals = torch.stack(
                    (other.sum(), hl.reduce(torch.add, alias, other=3.0))
                )
            return stats, base, alias, duplicate, restored, unmerged, other, totals, out

        for n in (1, 2, 3):
            x = torch.arange(2.0 * n).reshape(2, n)
            stats, base, alias, duplicate, restored, unmerged, other, totals, out = (
                read(x)
            )
            torch.testing.assert_close(out, x.flatten() + 2)
            torch.testing.assert_close(
                stats, (x.mean() + 2, x.sum() + 16, x.sum() + 16)
            )
            torch.testing.assert_close(unmerged, torch.full_like(x, 2))
            torch.testing.assert_close(other, torch.full_like(x.flatten(), 2))
            torch.testing.assert_close(
                totals, torch.stack((x.new_tensor(16), x.sum() + 16))
            )
            for v in (alias, duplicate, restored):
                self.assertIs(v.untyped_storage(), base.untyped_storage())
            alias.add_(1)
            torch.testing.assert_close(restored, x + 3)

    @pytest.mark.cpu_only
    def test_copy_of_live_reshape_keeps_folded_shape(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def read(x):
            for t in hl.tile(x.size(1), block_size=4):
                v = x[:, t]
                a = v.view(v.numel())
                stacked = torch.stack((a, a.clone()))
                # Give the padding a value that a live-only copy would lose.
                a.add_(1)
                copied = a.clone().double()
                copied.add_(1)
                other = torch.ones(copied.shape)
                regrouped = copied.view(-1, a.size(0))
                stats = copied.sum(), copied.mean(), other.sum(), a.sum()
            return stacked, copied, other, regrouped, stats

        for n in (1, 2, 3):
            x = torch.arange(2.0 * n).reshape(2, n)
            copied = x.double().flatten() + 2
            torch.testing.assert_close(
                read(x),
                (
                    x.flatten().expand(2, -1),
                    copied,
                    torch.ones(x.numel()),
                    copied.view(1, -1),
                    (
                        x.double().sum() + 16,
                        copied.mean(),
                        x.new_tensor(8),
                        x.sum() + 8,
                    ),
                ),
            )

    @pytest.mark.cpu_only
    def test_expand_as_a_folded_view(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def read(x):
            for t in hl.tile(x.size(1), block_size=4):
                v = x[:, t]
                a = v.view(v.numel())
                same = a.expand_as(a)
                same.add_(1)
                rows = a.expand(2, -1)
                repeated = a.expand(2, a.size(0))
                scalar = x.new_ones(1).expand_as(a)
                both = scalar.expand(t, a.size(0))
                sums = same.sum(), rows.sum(-1), repeated.sum(-1), scalar.sum()
            return v, same, rows, repeated, scalar, sums, both

        for n in (1, 2, 3):
            x = torch.arange(2.0 * n).reshape(2, n)
            flat = x.flatten() + 1
            rows = flat.expand(2, -1)
            total = x.sum() + 8
            torch.testing.assert_close(
                read(x),
                (
                    x + 1,
                    flat,
                    rows,
                    rows,
                    torch.ones_like(flat),
                    (total, total.expand(2), total.expand(2), x.new_tensor(8)),
                    torch.ones(n, 2 * n),
                ),
            )

    @pytest.mark.cpu_only
    def test_joins_keep_folded_lanes(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def read(x):
            for t in hl.tile(x.size(1), block_size=4):
                v = x[:, t]
                a = v.view(v.numel())
                a.add_(1)
                copied = torch.stack((a, a.clone()))
                b = a + 1
                stacked = torch.stack((a, b), dim=-1)
                joined = torch.cat((a, b))
                rows = torch.concat(tensors=(a[None, :], b[None, :]), dim=0)
                totals = (
                    copied.sum(-1),
                    stacked.sum(0),
                    joined.sum(),
                    joined.mean(),
                    torch.ones(joined.shape).sum(),
                    torch.ones(stacked.shape).sum(0),
                    rows.sum(1),
                )
            return b, stacked, joined, rows, totals

        for n in (1, 2, 3):
            x = torch.arange(2.0 * n).view(2, n)
            a = x.flatten() + 1
            rows = torch.stack((a, a + 1))
            # Each row has eight physical lanes, including the padding
            # between the two live runs of n elements.
            sums = x.sum() + x.new_tensor([8, 16])
            torch.testing.assert_close(
                read(x),
                (
                    a + 1,
                    rows.T,
                    rows.flatten(),
                    rows,
                    (
                        sums[0].expand(2),
                        sums,
                        sums.sum(),
                        rows.mean(),
                        x.new_tensor(16),
                        x.new_full((2,), 8),
                        sums,
                    ),
                ),
            )

    @pytest.mark.cpu_only
    def test_folded_join_with_plain_live_lanes(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def read(x):
            for t in hl.tile(x.size(1), block_size=4):
                v = x[:, t]
                a = v.view(v.numel())
                a.add_(1)
                ones = torch.ones(4)
                mixed = torch.stack((a, ones))
                dst = torch.empty(4, 2)
                stacked = torch.stack((ones, a), dim=-1, out=dst)
                flat = torch.empty(8)
                joined = torch.cat((a, a + ones), out=flat)
                sums = mixed.sum(1), stacked.sum(0), joined.sum()
            return mixed, dst, stacked, flat, joined, sums

        x = torch.arange(4.0).view(2, 2)
        mixed, dst, stacked, flat, joined, sums = read(x)
        self.assertIs(stacked, dst)
        self.assertIs(joined, flat)
        a = x.flatten() + 1
        torch.testing.assert_close(mixed, torch.stack((a, torch.ones(4))))
        torch.testing.assert_close(dst, mixed.flip(0).T)
        torch.testing.assert_close(flat, torch.cat((a, a + 1)))
        # Only the folded input has nonzero padding.
        expected = x.new_tensor([14, 4])
        torch.testing.assert_close(sums, (expected, expected.flip(0), x.new_tensor(32)))

    @pytest.mark.cpu_only
    def test_folded_join_boundaries(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def mixed(x):
            for t in hl.tile(x.size(1), block_size=4):
                v = x[:, t]
                a = v.view(v.numel()) + 1
                b = torch.ones(2 * t.block_size)
                total = torch.cat((a, b)).sum()
            return total

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def singleton(x):
            for i, j in hl.tile(x.shape, block_size=[2, 4]):
                v = x[i, j]
                a = v.view(v.numel())
                stacked = torch.stack((a, torch.ones(v.numel()), torch.ones(1)))
                totals = stacked.sum(1)
            return stacked, totals

        torch.testing.assert_close(mixed(torch.zeros(2, 2)), torch.tensor(16.0))
        torch.testing.assert_close(
            singleton(torch.full((1, 1), 2.0)),
            (torch.tensor([[2.0], [1.0], [1.0]]), torch.tensor([2.0, 8.0, 1.0])),
        )

    @pytest.mark.cpu_only
    def test_cat_into_a_compact_output_with_different_folds(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def read(x):
            for t in hl.tile(x.size(1), block_size=4):
                u, v = x[:, t], x[t, :]
                a, b = u.view(u.numel()), v.view(v.numel())
                dst = torch.empty(8)
                alias = dst.view(2, 4)
                written = torch.cat((a, b), out=dst)
                physical = torch.cat((a, b))
                rows = torch.empty(2, 8)
                torch.cat(
                    (a.expand(t, -1), b.expand(t.block_size, -1)), dim=1, out=rows
                )
                wider = torch.empty(8, 8)
                torch.cat((a.expand(a.size(0), -1), b.expand(8, -1)), dim=1, out=wider)
            return dst, written, alias, physical, rows, wider

        x = torch.arange(4.0).view(2, 2)
        dst, written, alias, physical, rows, wider = read(x)
        torch.testing.assert_close(wider, x.flatten().repeat(8, 2))
        torch.testing.assert_close(rows, x.flatten().repeat(2, 2))
        self.assertIs(dst, written)
        torch.testing.assert_close(dst, x.flatten().repeat(2))
        torch.testing.assert_close(alias, x.flatten().expand(2, -1))
        z = torch.zeros_like(x)
        expected = torch.cat(
            (torch.cat((x, z), dim=1).flatten(), torch.cat((x, z)).flatten())
        )
        torch.testing.assert_close(physical, expected)

    @pytest.mark.cpu_only
    def test_cat_writes_through_a_folded_destination(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def read(x):
            for t in hl.tile(x.size(1), block_size=4):
                u, v = x[:, t], x[t, :]
                a, b = u.view(u.numel()), v.view(v.numel())
                dst = torch.full_like(torch.cat((a, a)), float("nan"))
                alias = dst.view(2, 4)
                torch.cat((a, b), out=dst)
                initial = dst.sum()
                written = torch.cat((a, b + 1), out=dst)
                left = a.expand(a.size(0), -1)
                right = (b + 1).expand(a.size(0), -1)
                matrix = torch.cat((left, left), dim=1)
                torch.cat((left, right), dim=1, out=matrix)
                total = matrix.sum()
                torch.cat((left, right + 1), dim=1, out=matrix)
                again = matrix.sum()
                mixed = torch.cat((left, left), dim=1)
                torch.cat((left, (b + 1).expand(8, -1)), dim=1, out=mixed)
                columns = torch.cat((left, left), dim=1)
                other = b.unsqueeze(1).expand(-1, b.size(0))
                torch.cat((left, other), dim=1, out=columns)
                pad = torch.zeros(8, 1)
                torch.cat((left, other + pad), dim=1, out=columns)
                p = a.unsqueeze(0)
                rows = torch.empty(t, a.size(0))
                torch.cat((p, p + 1), out=rows)
            return (
                dst,
                written,
                alias,
                matrix,
                rows,
                (initial, total, again),
                columns,
                mixed,
            )

        x = torch.arange(4.0).view(2, 2)
        dst, written, alias, matrix, rows, total, columns, mixed = read(x)
        torch.testing.assert_close(
            total, (x.new_tensor(12), x.new_tensor(64), x.new_tensor(80))
        )
        left = x.flatten().expand(4, -1)
        torch.testing.assert_close(columns, torch.cat((left, left.T), dim=1))
        self.assertIs(dst, written)
        expected = torch.stack((x.flatten(), x.flatten() + 1))
        torch.testing.assert_close(dst, expected.flatten())
        torch.testing.assert_close(alias, expected)
        torch.testing.assert_close(mixed, expected.flatten().expand(4, -1))
        torch.testing.assert_close(matrix, torch.cat((left, left + 2), dim=1))
        torch.testing.assert_close(rows, expected)

    @pytest.mark.cpu_only
    def test_compact_cat_into_a_view_respects_existing_aliases(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def write(x):
            for t in hl.tile(x.size(1), block_size=4):
                u, v = x[:, t], x[t, :]
                a, b = u.view(u.numel()), v.view(v.numel())
                left = a.expand(a.size(0), -1)
                right = b.expand(a.size(0), -1)
                dst = torch.cat((left, left), dim=1).unsqueeze(0)
                torch.cat((left.unsqueeze(0), right.unsqueeze(0)), dim=2, out=dst)
                torch.cat((left.unsqueeze(0), (right + 1).unsqueeze(0)), dim=2, out=dst)
                w = torch.full((4, t), 9.0)
                physical = w.flatten()
                compact = w.view(w.numel())
                torch.cat((a, b), out=compact)
                total = compact.sum()
                torch.cat((a, b + 1), out=compact)
                torch.cat((a, a + 2), out=compact)
            return dst, physical, w, compact, total

        x = torch.arange(4.0).view(2, 2)
        expected = torch.cat((x.flatten(), x.flatten() + 1))
        for inference in (False, True):
            with torch.inference_mode(inference):
                dst, physical, w, compact, total = write(x)
                torch.testing.assert_close(dst, expected.expand(1, 4, -1))
                torch.testing.assert_close(total, x.new_tensor(12))
                final = torch.cat((x.flatten(), x.flatten() + 2))
                torch.testing.assert_close(compact, final)
                torch.testing.assert_close(w, final.view(4, 2))
                wanted = torch.cat((w, torch.full_like(w, 9.0)), dim=1)
                torch.testing.assert_close(physical, wanted.flatten())

    @pytest.mark.cpu_only
    def test_cat_into_physical_view_keeps_tile_mask(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def write(x):
            for t in hl.tile(x.size(1), block_size=4):
                w = torch.full((4, t), 9.0)
                physical = w.flatten()
                r = torch.full((2, t), 1.0).flatten()
                torch.cat((r, r), out=physical)
                # An inferred split recovers the tile, a literal
                # split deliberately exposes all four columns.
                sums = physical.view(4, -1).sum(1), physical.view(4, 4).sum(1)
            return sums, w

        x = torch.ones(4, 2)
        sums, visible = write(x)
        torch.testing.assert_close(sums, (x.sum(1), x.new_full((4,), 4)))
        torch.testing.assert_close(visible, x)

    @pytest.mark.cpu_only
    def test_cat_into_an_expanded_fold_keeps_live_rows(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def write(x):
            for t in hl.tile(1, block_size=4):
                u, v = x[:, t], x[t, :]
                a, b = u.view(u.numel()), v.view(v.numel())
                w = torch.zeros((t, 4))
                height = torch.empty((t, t)).numel()
                dst = w.view(w.numel()).expand(height, -1)
                torch.cat((a.unsqueeze(0), b.unsqueeze(0)), dim=1, out=dst)
            return dst, w

        for inference in (False, True):
            with torch.inference_mode(inference):
                expected = torch.ones(1, 4)
                torch.testing.assert_close(
                    write(torch.ones(2, 2)), (expected, expected)
                )

    @pytest.mark.cpu_only
    def test_cat_skips_one_dimensional_empty_input(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def read(x):
            for t in hl.tile(x.size(1), block_size=4):
                v = x[:, t]
                a = v.view(v.numel()).unsqueeze(1)
                empty = torch.empty(0, dtype=torch.float64)
                first = torch.cat((a, empty), dim=1)
                second = torch.cat((empty, a), dim=-1)
            return first, second

        x = torch.arange(4.0).view(2, 2)
        col = x.double().reshape(-1, 1)
        torch.testing.assert_close(read(x), (col, col))

    @pytest.mark.cpu_only
    def test_temporary_join_outputs_are_released(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def write(x):
            counts = []
            for t in hl.tile(x.size(1), block_size=4):
                v = x[:, t]
                a = v.view(v.numel())
                for _ in range(8):
                    dst = torch.empty(2, 4)
                    torch.stack((a, a), out=dst)
                    counts.append(len(RefModeContext.current().func_mode._packed))
            return counts

        counts = write(torch.zeros(2, 2))
        self.assertEqual(counts, [counts[0]] * 8)

    @pytest.mark.cpu_only
    def test_folded_join_out_keeps_aliases(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def write(x):
            for t in hl.tile(x.size(1), block_size=4):
                v = x[:, t]
                a = v.view(v.numel())
                b = torch.empty_like(a)
                torch.add(a, 1, out=b)
                dst = torch.empty((2, a.size(0)))
                block = dst.view(2, 2, 4)
                stacked = torch.stack((a, b), out=dst)
                sums = stacked.sum(-1)
                flat = dst.view(dst.numel())
                joined = torch.cat((b, a), out=flat)
                total = flat.sum()
            return dst, stacked, flat, joined, block, sums, total

        x = torch.arange(4.0).view(2, 2)
        padded = torch.cat((x, torch.zeros_like(x)), dim=1)
        for inference in (False, True):
            with torch.inference_mode(inference):
                dst, stacked, flat, joined, block, sums, total = write(x)
                self.assertIs(stacked, dst)
                self.assertIs(joined, flat)
                rows = torch.stack((x + 1, x))
                torch.testing.assert_close(dst, rows.flatten(1))
                torch.testing.assert_close(flat, rows.flatten())
                torch.testing.assert_close(block, torch.stack((padded + 1, padded)))
                torch.testing.assert_close(sums, x.sum() + x.new_tensor([0, 8]))
                torch.testing.assert_close(total, 2 * x.sum() + 8)

    @pytest.mark.cpu_only
    def test_literal_view_of_transposed_partial_load(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def read(x):
            for t in hl.tile(x.size(1), block_size=4):
                base = x[:, t]
                copied = base.reshape(-1, 4)
                regrouped = base.reshape(base.numel())
                alias = base.T.view(base.numel())
                copied.add_(10)
                regrouped.add_(5)
                alias.add_(1)
            return base, copied, alias, regrouped

        x = torch.arange(4.0).view(2, 2).T
        base, copied, alias, regrouped = read(x)
        torch.testing.assert_close(base, x + 1, check_stride=True)
        torch.testing.assert_close(copied, x.reshape(1, 4) + 10)
        torch.testing.assert_close(regrouped, x.flatten() + 5)
        self.assertIs(base.untyped_storage(), alias.untyped_storage())
        self.assertIsNot(base.untyped_storage(), copied.untyped_storage())

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def singleton(x):
            for t in hl.tile(x.size(1), block_size=4):
                base = x[:, t]
                alias = base.T.view(base.numel())
                alias.mul_(2)
            return base, alias

        y = torch.arange(4.0).view(4, 1)
        base, alias = singleton(y)
        self.assertIs(base.untyped_storage(), alias.untyped_storage())
        torch.testing.assert_close(base, y * 2)

    @pytest.mark.cpu_only
    def test_literal_reshape_dimension_is_not_a_tile(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(2, 4)
            for t in hl.tile(x.size(0), block_size=4):
                out[0, :] = x[t, :].view(4, -1).sum(-1)
                out[1, :] = x[t, :].view(4, -1, t.block_size // 2).sum(-1).sum(-1)
            return out

        x = torch.arange(8.0).reshape(2, 4)
        torch.testing.assert_close(read(x), x.view(4, 2).sum(-1).expand(2, 4))

        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def inner(x):
            for t in hl.tile(x.size(1), block_size=4):
                v = x[:, t]
                result = v.view(-1, 4), v.reshape(-1, 4), v.view(2, t)
            return result

        x = torch.arange(4.0).view(2, 2)
        torch.testing.assert_close(inner(x), (x.view(-1, 4), x.view(-1, 4), x))

        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def mutate(x, add):
            for t in hl.tile(x.size(1), block_size=4):
                base = x[:, t]
                if add:
                    base = base + 1
                previous = base.view(2, t)
                flat = base.flatten()
                alias = base.view(-1, 4)
                regrouped = flat.view(-1, 4)
                alias.add_(1)
                total = base.sum()
                flat.mul_(2)
                torch.add(alias, 1, out=regrouped)
                previous.T.add_(3)
            return total, base, alias, previous, flat

        for inference in (False, True):
            with torch.inference_mode(inference):
                for add in (False, True):
                    x = torch.zeros(2, 2)
                    total, base, alias, previous, flat = mutate(x, add)
                    self.assertEqual(total.item(), 4 * (1 + add))
                    self.assertIs(base.untyped_storage(), alias.untyped_storage())
                    self.assertIs(base.untyped_storage(), previous.untyped_storage())
                    torch.testing.assert_close(x, torch.zeros_like(x))
                    torch.testing.assert_close(
                        base, torch.full_like(x, 6 + 2 * add), check_stride=True
                    )
                    torch.testing.assert_close(
                        flat.view(2, 4), torch.cat((base, x + 3 + 2 * add), dim=1)
                    )

        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def merged(x):
            for t in hl.tile(x.size(2), block_size=4):
                base = x[:, :, t]
                flat = base.flatten()
                alias = flat.view(-1, 4)
                alias.add_(1)
                total = base.sum()
            return total, base, alias, flat

        total, base, alias, flat = merged(torch.zeros(2, 2, 2))
        self.assertEqual(total.item(), 8)
        self.assertIs(base.untyped_storage(), alias.untyped_storage())
        torch.testing.assert_close(
            flat.view(4, 4), torch.tensor([1.0, 1.0, 0.0, 0.0]).expand(4, 4)
        )

    @pytest.mark.cpu_only
    def test_folded_alias_out_writes(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def write(x):
            for t in hl.tile(x.size(1), block_size=4):
                base = x[:, t]
                flat = base.flatten()
                alias = base.view(-1, 4)
                torch.ones((1, 4), out=alias)
                factory = base.sum(), flat.sum()
                torch.stack((torch.full((4,), 2.0),), out=alias)
                stacked = flat.sum()
                torch.cat((torch.ones(4), torch.full((4,), 3.0)), out=flat)
                joined = base.sum()
                v = x[:, t]
                copy = v.view(v.numel()).clone()
                block = copy.view(2, 4)
                returned = torch.ones(copy.shape, out=copy)
            return (factory, stacked, joined, base), copy, returned, block

        x = torch.zeros(2, 2)
        for inference in (False, True):
            with torch.inference_mode(inference):
                writes, copy, returned, block = write(x)
                self.assertIs(copy, returned)
                torch.testing.assert_close(copy, torch.ones(4))
                torch.testing.assert_close(block, torch.ones(2, 4))
                torch.testing.assert_close(
                    writes,
                    (
                        (x.new_tensor(4), x.new_tensor(4)),
                        x.new_tensor(8),
                        x.new_tensor(8),
                        torch.tensor([[1.0, 1.0], [3.0, 3.0]]),
                    ),
                )

    @pytest.mark.cpu_only
    def test_factory_out_keeps_a_live_tile_view(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def write(x):
            for t in hl.tile(x.size(1), block_size=4):
                v = torch.zeros((2, t))
                flat = v.flatten()
                first = torch.ones(v.shape, out=v)
                total = flat.sum()
                again = torch.full(size=(2, t), fill_value=3.0, out=v)
                updated = flat.sum()
                base = x[:, t]
                physical = base.flatten()
                returned = torch.ones(2, t, out=base)
            return v, first, again, total, updated, base, returned, physical

        x = torch.zeros(2, 2)
        for inference in (False, True):
            with torch.inference_mode(inference):
                v, first, again, total, updated, base, returned, physical = write(x)
                self.assertIs(first, v)
                self.assertIs(again, v)
                self.assertIs(returned, base)
                torch.testing.assert_close(v, torch.full_like(x, 3.0))
                torch.testing.assert_close(total, x.new_tensor(8))
                torch.testing.assert_close(updated, x.new_tensor(24))
                torch.testing.assert_close(base, torch.ones_like(x))
                torch.testing.assert_close(physical, torch.ones(8))

    @pytest.mark.cpu_only
    def test_factory_out_on_folded_shape(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def write(x):
            for t in hl.tile(x.size(1), block_size=4):
                v = x[:, t]
                a = v.view(v.numel())
                dst = torch.empty(4)
                returned = torch.ones(a.shape, out=dst)
                dst.add_(torch.arange(8.0))
            return dst, returned

        dst, returned = write(torch.zeros(2, 2))
        self.assertIs(dst, returned)
        torch.testing.assert_close(dst, torch.tensor([1.0, 2.0, 5.0, 6.0]))

    @pytest.mark.cpu_only
    def test_factory_out_on_vector_load(self):
        @helion.kernel(ref_mode=helion.RefMode.EAGER)
        def write(x):
            out = x.new_empty(8)
            for t in hl.tile(x.numel(), block_size=4):
                v = x[t]
                result = torch.ones(v.shape, out=v)
                out[t.begin + hl.arange(4)] = v
                total = v.sum()
            return v, result, out, total

        for inference in (False, True):
            with torch.inference_mode(inference):
                v, result, out, total = write(torch.zeros(6))
                self.assertIs(v, result)
                torch.testing.assert_close(v, torch.ones(2))
                torch.testing.assert_close(out, torch.ones(8))
                torch.testing.assert_close(total, torch.tensor(2.0))

    @pytest.mark.cpu_only
    def test_literal_and_tile_widths_on_two_partial_axes(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            for i, j in hl.tile([2, 2], block_size=[4, 4]):
                v = x[i, 0, None, :] + torch.ones([1, j, 4])
                mixed = v.flatten()[:].view(4, int(j.block_size), -1)
                loaded = x[i, j, :].reshape(+i.block_size, 4, -1)
            return mixed, loaded

        x = torch.arange(16.0).reshape(2, 2, 4)
        expected = x[:, :1, :] + torch.ones(1, 2, 4)
        torch.testing.assert_close(read(x), (expected.view(4, 2, 2), x.view(2, 4, 2)))

    @pytest.mark.cpu_only
    def test_view_adjusts_a_shared_tile_axis_once(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(4)
            for i, j in hl.tile([3, 3], block_size=[4, 4]):
                v = (x[i] + x[j]).view(1, -1)
                w = v * (hl.arange(i.block_size) + 1)
                out[0] = w.sum()
                out[1] = w.expand(2, -1).reshape(-1).mean()
                matrix = x[i, None] + x[j, None]
                out[2] = matrix.mean(0)
                out[3] = matrix.expand(-1, 2).flatten().mean()
            return out

        x = torch.tensor([1.0, 4.0, 9.0])
        expected = 2 * x * torch.arange(1, 4)
        torch.testing.assert_close(
            read(x),
            torch.stack((expected.sum(), expected.mean(), 2 * x.mean(), 2 * x.mean())),
        )

    @pytest.mark.cpu_only
    def test_reshape_folds_two_partial_axes(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = torch.empty_like(x)
            other = torch.empty_like(x)
            totals = x.new_empty(4)
            for i, j in hl.tile(x.shape, block_size=[4, 4]):
                flat = x[i, j].reshape(i.block_size * j.block_size)
                v = flat.reshape(i, -1)
                lane = hl.arange(j.block_size)
                out[i, j] = (v + lane).sum(1, keepdim=True)
                other[i, j] = (flat + 1).reshape(i.block_size, j.block_size)
                padded = x[i, j] * (lane + 1)
                both = padded * (hl.arange(i.block_size)[:, None] + 1)
                totals[0] = padded.view(-1).mean()
                totals[1] = (both.reshape(1, -1) + 1).sum()
                totals[2] = both.flatten().mean()
                totals[3] = (37 % ((x[i, j].int() + 1) * (lane + 1)).view(-1)).sum()
            return out, other, totals

        for shape in ((1, 3), (2, 2), (3, 1)):
            x = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
            expected = (x + torch.arange(shape[1])).sum(1, keepdim=True)
            padded = x * torch.arange(1, shape[1] + 1)
            both = padded * torch.arange(1, shape[0] + 1)[:, None]
            # The addition before flattening turns even the masked
            # zeros into nonzero divisors, as in Triton's interpreter.
            block = x.new_zeros(4, 4)
            block[: x.size(0), : x.size(1)] = x
            rem = 37 % ((block.int() + 1) * torch.arange(1, 5))
            totals = torch.stack(
                (padded.mean(), (both + 1).sum(), both.mean(), rem.sum())
            )
            torch.testing.assert_close(read(x), (expected.expand_as(x), x + 1, totals))

    @pytest.mark.cpu_only
    def test_partial_views_of_whole_blocks_and_masked_stores(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def read(x):
            out = x.new_empty(5, x.numel())
            for t in hl.tile(x.numel(), block_size=4):
                whole = hl.arange(t.block_size * 3)
                v = whole.view(t, -1).float()
                out[0, t] = v.sum(-1)
                lane = hl.arange(t.block_size)
                out[1, t] = lane[:, None].expand(t, 2).sum(-1).float()
                product = x[t] * lane
                out[2, t] = product.reshape(t, 1).sum()
                out[3, t] = (product.view(1, -1) + 1).sum()
                hl.store(out, [4, t], product, extra_mask=t.begin + lane < x.numel())
            return out

        for n in (1, 5, 6, 7):
            x = torch.arange(1.0, n + 1)
            actual = read(x)
            for start in range(0, n, 4):
                v = x[start : start + 4]
                lane = torch.arange(v.numel())
                product = v * lane
                expected = torch.stack(
                    (
                        lane * 9 + 3,
                        lane * 2,
                        product.sum().expand_as(v),
                        (product + 1).sum().expand_as(v),
                        product,
                    )
                )
                torch.testing.assert_close(actual[:, start : start + 4], expected)

    @pytest.mark.cpu_only
    def test_masked_product_at_a_partial_indirect_index(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def write(x, idx):
            out = torch.zeros(5, idx.size(0))
            for t in hl.tile(idx.size(0), block_size=4):
                lane = hl.arange(t.block_size)
                keep = lane != 1
                values = x[t] * (lane + 1)
                out[0, idx[t]] = values
                hl.store(out, [1, idx[t]], values, extra_mask=keep)
                old = hl.atomic_add(out, [2, idx[t]], values.long())
                out[3, t] = hl.load(x, [t.index], extra_mask=keep).sum()
                out[4, t] = (old + lane).sum()
            return out

        for n in (1, 5, 6, 7):
            idx = torch.arange(n).flip(0)
            x = torch.arange(1.0, n + 1)
            lane = torch.arange(n) % 4
            unmasked = x * (lane + 1)
            masked = unmasked * (lane != 1)
            sums = torch.cat(
                [part.sum().expand_as(part) for part in (x * (lane != 1)).split(4)]
            )
            lanes = torch.cat([part.sum().expand_as(part) for part in lane.split(4)])
            expected = torch.stack(
                (unmasked[idx], masked[idx], unmasked[idx], sums, lanes)
            )
            torch.testing.assert_close(write(x, idx), expected)

    @pytest.mark.cpu_only
    @skipUnlessBackends(["triton"])
    def test_masked_atomic_at_a_partial_indirect_index(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def write(x):
            out = torch.zeros_like(x)
            for t in hl.tile(x.size(0), block_size=4):
                lane = hl.arange(t.block_size)
                hl.atomic_add(out, [t.index], x[t] * (lane + 1), extra_mask=lane != 1)
            return out

        x = torch.arange(1.0, 8.0)
        lane = torch.arange(7) % 4
        torch.testing.assert_close(write(x), x * (lane + 1) * (lane != 1))

    @pytest.mark.cpu_only
    def test_live_factory_sizes_at_indirect_indices(self):
        @helion.kernel(static_shapes=True, ref_mode=helion.RefMode.EAGER)
        def write(idx):
            out = torch.zeros(4, idx.size(0))
            for t in hl.tile(idx.size(0), block_size=4):
                out[0, idx[t]] = torch.full([t], 3.0)
                hl.store(out, [1, idx[t]], out.new_full([t], 2.0))
                hl.atomic_add(out, [2, t.index], torch.ones([t]))
                hl.atomic_add(out, [3, idx[t]], torch.ones(size=[t]))
            return out

        for n in (1, 5, 6, 7):
            idx = torch.arange(n).flip(0)
            expected = torch.tensor([3.0, 2.0, 1.0, 1.0])[:, None].expand(-1, n)
            torch.testing.assert_close(write(idx), expected)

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
