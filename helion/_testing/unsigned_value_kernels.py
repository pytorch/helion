"""Kernels over unsigned integer tensors, and inputs in both halves of a
dtype's range, shared by ``test/test_cute_unsigned_values.py`` (the
generated code) and ``test/test_cute_integer_extrema_cuda.py`` (the values).

Every operation here gives another result when the elements are read as
signed: an element of 2**(bits - 1) and above is then a negative number.
"""

from __future__ import annotations

import numpy as np
import torch

import helion
import helion.language as hl


def unsigned_values(dtype: torch.dtype) -> tuple[np.ndarray, np.ndarray]:
    """Two vectors of ``dtype`` pairing small values, values next to the
    middle of the range, and values next to its end."""
    bits = torch.iinfo(dtype).bits
    half, top = 1 << (bits - 1), 1 << bits
    values = [0, 1, 2, 3, 5, 7, 8, 100, half - 2, half - 1, half, half + 1]
    values += [half + 100, top - 100, top - 6, top - 2, top - 1, half // 2 + 3]
    numpy_dtype = np.dtype(f"uint{bits}")
    count = len(values)
    x = np.array(values * 4, dtype=numpy_dtype)
    y = np.array([values[(i * 7 + 3) % count] for i in range(4 * count)], numpy_dtype)
    return x, y


def unsigned_rows_input(dtype: torch.dtype) -> np.ndarray:
    """Eight rows of sixteen distinct values of ``dtype``, each a rotation of
    ``unsigned_values``'s."""
    x, _ = unsigned_values(dtype)
    distinct = x[:18]
    return np.stack([np.roll(distinct, shift)[:16] for shift in range(0, 16, 2)])


# ``unsigned_column_maxima`` over eight rows with four consecutive rows on
# each of two threads: no register scan applies to that split, so the scan
# re-reads the rows above each element (its serial fallback).
SERIAL_RESCAN = {
    "block_sizes": [8, 16],
    "num_threads": [2, 16],
    "cute_lane_layouts": ["blocked", "blocked"],
}
# ``unsigned_column_maxima`` over 128 rows of one column on 128 threads: the
# four warps exchange their totals through a shared-memory buffer.
CROSS_WARP = {"block_sizes": [128, 1], "num_threads": [128, 1]}


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def unsigned_elementwise(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compares, extrema, a clamp by tensors, a select, division, remainder,
    right shifts and a conversion to fp64 of two unsigned vectors."""
    n = x.size(0)
    ordered = torch.empty([5, n], dtype=torch.bool, device=x.device)
    values = torch.empty([8, n], dtype=x.dtype, device=x.device)
    floats = torch.empty([n], dtype=torch.float64, device=x.device)
    for tile in hl.tile(n):
        a = x[tile]
        b = y[tile]
        ordered[0, tile] = a > b
        ordered[1, tile] = a >= b
        ordered[2, tile] = a < b
        ordered[3, tile] = a <= b
        ordered[4, tile] = a > 5
        values[0, tile] = torch.maximum(a, b)
        values[1, tile] = torch.minimum(a, b)
        values[2, tile] = torch.clamp(a, b >> 1, b)
        values[3, tile] = torch.where(a > b, a, b)
        values[4, tile] = a // (b | 1)
        values[5, tile] = a % (b | 1)
        values[6, tile] = a >> 1
        values[7, tile] = a >> (b & 7)
        floats[tile] = a.to(torch.float64)
    return ordered, values, floats


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def unsigned_row_extrema(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The maximum and the minimum of each row, and where they are."""
    rows = x.size(0)
    extrema = torch.empty([2, rows], dtype=x.dtype, device=x.device)
    positions = torch.empty([2, rows], dtype=torch.int64, device=x.device)
    for tile in hl.tile(rows):
        r = x[tile, :]
        extrema[0, tile] = torch.amax(r, dim=-1)
        extrema[1, tile] = torch.amin(r, dim=-1)
        positions[0, tile] = torch.argmax(r, dim=-1)
        positions[1, tile] = torch.argmin(r, dim=-1)
    return extrema, positions


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def unsigned_row_sort(x: torch.Tensor) -> torch.Tensor:
    """Each row in ascending order."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile, :] = torch.sort(x[tile, :], dim=-1).values
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def unsigned_row_topk(x: torch.Tensor) -> torch.Tensor:
    """The three largest elements of each row."""
    out = torch.empty([x.size(0), 3], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile, :] = torch.topk(x[tile, :], 3, dim=-1).values
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def unsigned_row_gather(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Each row's elements at the positions ``index`` names."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile, :] = torch.gather(x[tile, :], 1, index[tile, :])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def gathered_rows_as_int64(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """The same elements, converted to int64: an element that is read as a
    signed value shows in the conversion (a uint8 of 200 as -56)."""
    out = torch.empty(x.size(), dtype=torch.int64, device=x.device)
    for tile in hl.tile(x.size(0)):
        gathered = torch.gather(x[tile, :], 1, index[tile, :])
        out[tile, :] = gathered.to(torch.int64)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def gathered_after_a_scalar_index(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """The rows of each block of ``x`` at the positions ``index`` names
    along the block's first dim: a gather of a load behind a scalar index."""
    out = torch.empty_like(x)
    for block in hl.grid(x.size(0)):
        out[block, :, :] = torch.gather(x[block, :, :], 0, index[block, :, :])
    return out


def _larger(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.maximum(left, right)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def unsigned_column_maxima(x: torch.Tensor) -> torch.Tensor:
    """The running maximum down each column."""
    out = torch.empty_like(x)
    for tile_r, tile_c in hl.tile(x.size()):
        out[tile_r, tile_c] = hl.associative_scan(_larger, x[tile_r, tile_c], dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def unsigned_row_lookup(table: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """The rows of ``table`` that ``index`` names."""
    out = torch.empty(
        [index.size(0), table.size(1)], dtype=table.dtype, device=table.device
    )
    for tile in hl.tile(index.size(0)):
        out[tile, :] = table[index[tile], :]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def unsigned_masked_row_lookup(
    table: torch.Tensor, index: torch.Tensor
) -> torch.Tensor:
    """The rows of ``table`` that ``index`` names, read with an ``extra_mask``
    that leaves out row 3: the rows that name it read zeros."""
    out = torch.empty(
        [index.size(0), table.size(1)], dtype=table.dtype, device=table.device
    )
    for tile in hl.tile(index.size(0)):
        rows = index[tile]
        out[tile, :] = hl.load(
            table, [rows, slice(None)], extra_mask=(rows != 3)[:, None]
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def unsigned_leader_compare(acc: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Whether half of each row's element of ``acc``, as it was before the
    row's first element was added to it, is above the row's elements.  One
    thread of a row adds and hands the previous value to the others."""
    m, n = x.size()
    out = torch.empty([m, n], dtype=torch.bool, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        before = hl.atomic_add(acc, [tile_m], x[tile_m, 0])
        out[tile_m, tile_n] = (before[:, None] >> 1) > x[tile_m, tile_n]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def unsigned_arange_maxima(x: torch.Tensor) -> torch.Tensor:
    """The elements of the vector ``x`` at the even positions of a tensor of
    zeros, by an atomic maximum over an ``hl.arange`` index: one thread walks
    the entries and reads an element of ``x`` for each."""
    count = x.size(0)
    out = torch.zeros([2 * count], dtype=x.dtype, device=x.device)
    for _tile in hl.tile(1):
        hl.atomic_max(out, [hl.arange(0, 2 * count, step=2)], x)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def arange_maxima_into(out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """The same atomic maximum into ``out``, whose dtype can be another than
    the vector's: the operand is the element converted to ``out``'s dtype."""
    for _tile in hl.tile(1):
        hl.atomic_max(out, [hl.arange(0, 2 * x.size(0), step=2)], x)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def tile_maxima_into(out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """The maximum of each element of ``out`` and the element of ``x`` at
    its place, by an atomic of the tile's threads: the operand is the
    element converted to ``out``'s dtype."""
    for tile in hl.tile(x.size(0)):
        hl.atomic_max(out, [tile], x[tile])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def masked_adds_into(
    out: torch.Tensor, x: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """The elements of ``x`` under ``mask`` added to ``out``'s, by an atomic
    whose zeros the backend skips: it adds the element itself under the
    mask, converted to ``out``'s dtype."""
    for tile_m, tile_n in hl.tile(x.size()):
        v = x[tile_m, tile_n]
        hl.atomic_add(out, [tile_m, tile_n], torch.where(mask[tile_m, tile_n], v, 0))
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def filled_with_an_element(fills: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Sixteen elements of ``like``'s dtype, each the second element of
    ``fills``: a fill that a tile's threads make (``hl.full``'s own
    lowering)."""
    out = torch.empty([16], dtype=like.dtype, device=fills.device)
    for tile in hl.tile(16):
        out[tile] = hl.full([tile], fills[1], dtype=like.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def converted_rows(x: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """The 4 x 4 rows of ``x`` as values of ``like``'s dtype.  A grid loop
    that converts whole rows is a register program, a lowering with a
    conversion of its own."""
    out = torch.empty(x.size(), dtype=like.dtype, device=x.device)
    for row in hl.grid(x.size(0)):
        out[row, :, :] = x[row, :, :].to(like.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def converted_and_filled_rows(
    x: torch.Tensor, fills: torch.Tensor, like: torch.Tensor
) -> torch.Tensor:
    """The same rows, and rows filled with an element of the vector
    ``fills``.  A grid loop with two such results is a computed fragment,
    another lowering with conversions of its own."""
    out = torch.empty([2, *x.size()], dtype=like.dtype, device=x.device)
    for row in hl.grid(x.size(0)):
        out[0, row, :, :] = x[row, :, :].to(like.dtype)
        out[1, row, :, :] = hl.full([4, 4], fills[row], dtype=like.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def converted_and_stored(x: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """The elements of ``x`` as values of ``like``'s dtype: converted, and
    stored as they are into a tensor of that dtype."""
    out = torch.empty([2, x.size(0)], dtype=like.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile].to(like.dtype)
        out[1, tile] = x[tile]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def converted_column_sums(x: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """The running sum down each column of ``x`` as values of ``like``'s
    dtype.  Under ``SERIAL_RESCAN`` the scan re-reads the rows above each
    element and converts what it reads, with code of its own."""
    out = torch.empty(x.size(), dtype=like.dtype, device=x.device)
    for tile_r, tile_c in hl.tile(x.size()):
        converted = x[tile_r, tile_c].to(like.dtype)
        out[tile_r, tile_c] = hl.associative_scan(torch.add, converted, dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def row_sums_into(x: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """The sums of the 4 x 4 rows of ``x`` in ``like``'s dtype.  The grid
    loop is a register program, whose reduction converts each summand."""
    out = torch.empty([x.size(0), x.size(1), 1], dtype=like.dtype, device=x.device)
    for row in hl.grid(x.size(0)):
        out[row, :, :] = x[row, :, :].sum(-1, keepdim=True, dtype=like.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def converted_split_halves(x: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """The even columns of ``x`` as values of ``like``'s dtype, through
    ``hl.split``: its halves re-read the load and build its conversion
    again."""
    n, d = x.shape
    out = torch.empty([n, d // 2], dtype=like.dtype, device=x.device)
    for tile_n in hl.tile(n):
        converted = x[tile_n, :].to(like.dtype)
        pair = converted.reshape([tile_n, d // 2, 2])  # pyrefly: ignore[no-matching-overload]
        lo, _ = hl.split(pair)
        out[tile_n, :] = lo
    return out


def _larger_as_int16(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.maximum(left.to(torch.int16), right.to(torch.int16))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def column_maxima_as_int16(x: torch.Tensor) -> torch.Tensor:
    """The running maximum down each column of the elements of ``x`` read
    as int16 values.  The scan's function returns another dtype than its
    stream's, and the scan converts each result back to the stream's."""
    out = torch.empty_like(x)
    for tile_r, tile_c in hl.tile(x.size()):
        column = x[tile_r, tile_c]
        out[tile_r, tile_c] = hl.associative_scan(_larger_as_int16, column, dim=0)
    return out


def _larger_int8_as_uint32(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    larger = torch.maximum(left.to(torch.int8), right.to(torch.int8))
    return larger.to(torch.uint32).to(torch.int64)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def column_maxima_through_uint32(x: torch.Tensor) -> torch.Tensor:
    """The running maximum down each column of the int64 elements of ``x``
    read as int8 values, which the scan's function converts to uint32 (and
    back to int64): a conversion that the function writes, of a signed
    value narrower than its unsigned target."""
    out = torch.empty_like(x)
    for tile_r, tile_c in hl.tile(x.size()):
        column = x[tile_r, tile_c]
        out[tile_r, tile_c] = hl.associative_scan(_larger_int8_as_uint32, column, dim=0)
    return out


# ``largest_pair_sums_into`` with its rows in row fragments, two lanes a row.
ROW_FRAGMENTS = {
    "cute_topk_lanes_per_row": 2,
    "cute_topk_rows_per_block": 16,
    "cute_topk_selection_layout": "replicated",
}


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def largest_pair_sums_into(
    x: torch.Tensor, via: torch.Tensor, like: torch.Tensor
) -> torch.Tensor:
    """The sum of the two largest elements of each row of the float tensor
    ``x``, taken as values of ``via``'s dtype and summed in ``like``'s.
    Under ``ROW_FRAGMENTS`` the top-k's rows are row fragments, whose
    reduction converts each element with code of its own."""
    out = torch.empty((x.size(0), 1), dtype=like.dtype, device=x.device)
    for row in hl.tile(x.size(0)):
        values, _ = torch.topk(x[row, :], 2, dim=-1)
        out[row, :] = values.to(via.dtype).sum(-1, keepdim=True, dtype=like.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def unsigned_stack_copy(example: torch.Tensor, dev_ptrs: torch.Tensor) -> torch.Tensor:
    """The vectors whose addresses ``dev_ptrs`` holds, read through a stack
    tensor of ``example``'s dtype and size."""
    count = example.size(0)
    out = torch.empty(
        [dev_ptrs.size(0), count], dtype=example.dtype, device=dev_ptrs.device
    )
    for tile in hl.tile(count):
        vectors = hl.stacktensor_like(example, dev_ptrs[:])
        out[:, tile] = vectors[tile]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def unsigned_from_floats(x: torch.Tensor) -> torch.Tensor:
    """The float elements of ``x`` as uint64 values: converted, and stored
    as they are into a uint64 tensor."""
    out = torch.empty([2, x.size(0)], dtype=torch.uint64, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile].to(torch.uint64)
        out[1, tile] = x[tile]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def packed_zero_bytes(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Four copies of the rows of ``x``, a ``float4_e2m1fn_x2`` tensor, with
    zero bytes where ``mask`` is unset (set, for the masked fill), each by
    one of the ways a kernel writes them: the number, a masked fill, a
    tensor of zeros and ``hl.zeros``; and a block of zero bytes that a store
    of the number writes."""
    m, n = x.size()
    out = torch.empty([5, m, n], dtype=x.dtype, device=x.device)
    for tile in hl.tile(m):
        rows = x[tile, :]
        kept = mask[tile, :]
        out[0, tile, :] = torch.where(kept, rows, 0)
        out[1, tile, :] = rows.masked_fill(kept, 0)
        out[2, tile, :] = torch.where(kept, rows, torch.zeros_like(rows))
        zeros = hl.zeros([tile, n], dtype=torch.float4_e2m1fn_x2)
        out[3, tile, :] = torch.where(kept, rows, zeros)
        out[4, tile, :] = 0
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def unsigned_stack_halves(
    example: torch.Tensor, dev_ptrs: torch.Tensor
) -> torch.Tensor:
    """Half of every element of the vectors whose addresses ``dev_ptrs``
    holds, read through a stack tensor of ``example``'s dtype and size."""
    count = example.size(0)
    out = torch.empty(
        [dev_ptrs.size(0), count], dtype=example.dtype, device=dev_ptrs.device
    )
    for tile in hl.tile(count):
        vectors = hl.stacktensor_like(example, dev_ptrs[:])
        out[:, tile] = vectors[tile] >> 1
    return out
