"""Barriers between accesses of one element by different threads.

Two accesses of an element by different threads, one of them a write, race
unless a CTA barrier comes between (``mark_intra_loop_raw_barriers``): a
read after a write, and on Triton a write after a read or after a write.  A
loop body starts with the accesses of its earlier iterations pending, and a
sibling loop with those of the loops before it (``needs_barrier_before``).
Accesses take none when their indices never meet on some dimension, when
they are the same store or index the loop's own tile in another iteration,
or when a store writes back what a load at its index read
(``x[t] = f(x[t])``).  The kernels render on CPU (TileIR emits no barriers,
and ref-eager mode generates no code); the last tests run two across warps.
"""

from __future__ import annotations

import ast
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import pytest
import torch

import helion
from helion import _compat
from helion._compiler.cross_loop_codegen import _allocation
from helion._compiler.device_function import SyncRole
from helion._compiler.loop_dependency_checker import INTRA_LOOP_RAW_BARRIER_META
from helion._compiler.loop_dependency_checker import _Access
from helion._compiler.loop_dependency_checker import _Pending
from helion._compiler.loop_dependency_checker import _Proofs
from helion._compiler.loop_dependency_checker import emit_intra_loop_raw_barrier
from helion._compiler.loop_dependency_checker import graph_accesses
from helion._compiler.loop_dependency_checker import mark_intra_loop_raw_barriers
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessTritonBarriers
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = pytest.mark.cpu_only

_BARRIER = "tl.debug_barrier()"


def _overwrites_what_it_read(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), 64], device=x.device)
    for tile_m in hl.tile(x.size(0)):
        # Each thread reads the row's upper half, which other threads own in
        # the whole-row store.
        upper = x[tile_m, hl.arange(64) + 64]
        x[tile_m, :] = x.new_zeros([tile_m, 128])
        out[tile_m, :] = upper
    return out


def _reads_what_it_overwrote(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), 64], device=x.device)
    for tile_m in hl.tile(x.size(0)):
        x[tile_m, :] = x.new_zeros([tile_m, 128])
        out[tile_m, :] = x[tile_m, hl.arange(64) + 64]
    return out


def _releases_into_what_it_read(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), 64], device=x.device)
    for tile_m in hl.tile(x.size(0)):
        half = hl.arange(64)
        upper = x[tile_m, half + 64]
        hl.atomic_add(x, [tile_m, half + 64], x.new_ones([tile_m, 64]), sem="release")
        out[tile_m, :] = upper
    return out


def _resets_what_it_added_into(x: torch.Tensor) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0)):
        hl.atomic_add(x, [tile_m, hl.arange(64) + 64], x.new_ones([tile_m, 64]))
        x[tile_m, :] = x.new_zeros([tile_m, 128])
    return x


def _reads_a_range_of_a_reshaped_tile_it_stored(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    first = torch.empty([x.size(0), 32], device=x.device)
    for tile_m, tile_n in hl.tile(x.size(), block_size=[None, 64]):
        # The reshape of the tile to its own shape makes the shape
        # environment replace the tile's block size by 64: the store's index
        # is still the tile, not the single index 64.
        out[tile_m, tile_n] = x[tile_m, tile_n].reshape([tile_m, 64]) * 2.0
        first[tile_m, :] = out[tile_m, 0:32]
    return first


def _gathers_and_updates(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(indices.size(0)):
        # Repeated indices put one element in several threads.
        idx = indices[tile]
        x[idx] = x[idx] + 1.0
    return x


def _transposes_its_own_tile(x: torch.Tensor) -> torch.Tensor:
    for tile_a, tile_b in hl.tile([x.size(0), x.size(1)], block_size=[32, 32]):
        # The thread that stores an element may have loaded its mirror.
        x[tile_a, tile_b] = x[tile_a, tile_b].T
    return x


def _packed_load_after_a_store(x: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    out = torch.empty([offsets.size(0), 16], dtype=torch.float16, device=x.device)
    for tile in hl.tile(offsets.size(0)):
        x[:] = x.new_zeros([128])
        # A packed load reads anywhere in its tensor.
        lanes = hl.load_bfloat16_x16_to_float16(x, offsets[tile])
        for i in hl.static_range(16):
            out[tile, i] = lanes[i]
    return out


def _fp4_load_after_a_store(x: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    out = torch.empty([offsets.size(0), 16], dtype=torch.float16, device=x.device)
    for tile in hl.tile(offsets.size(0)):
        x[:] = x.new_zeros([128])
        lanes = hl.load_float4_e2m1fn_x16_to_float16(x, offsets[tile])
        for i in hl.static_range(16):
            out[tile, i] = lanes[i]
    return out


def _restores_part_of_what_it_stored(x: torch.Tensor) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0)):
        x[tile_m, :] = x.new_ones([tile_m, 128])
        # Other threads own the upper half in the whole-row store.
        x[tile_m, hl.arange(64) + 64] = x.new_full([tile_m, 64], 2.0)
    return x


def _stores_wrapping_halves(x: torch.Tensor) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0)):
        x[tile_m, hl.arange(128, dtype=torch.uint8)] = x.new_ones([tile_m, 128])
        # 224 + 32 wraps to 0: the upper half's tail lands on the first.
        x[tile_m, hl.arange(64, dtype=torch.uint8) + 224] = x.new_zeros([tile_m, 64])
    return x


def _stores_the_halves_of_a_row(x: torch.Tensor) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0)):
        half = hl.arange(64)
        x[tile_m, half] = x.new_ones([tile_m, 64])
        x[tile_m, half + 64] = x.new_zeros([tile_m, 64])
    return x


def _stores_the_even_and_odd_columns(x: torch.Tensor) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0)):
        even = hl.arange(64) * 2
        x[tile_m, even] = x.new_ones([tile_m, 64])
        x[tile_m, even + 1] = x.new_zeros([tile_m, 64])
    return x


def _stores_the_halves_an_if_picks(x: torch.Tensor, neox: bool) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0)):
        # A rotary embedding's pairs: the row's halves, or its even and odd
        # columns.  Apart in each branch, though not across them.
        if neox:
            first = hl.arange(64)
            second = first + 64
        else:
            first = hl.arange(64) * 2
            second = first + 1
        x[tile_m, first] = x.new_ones([tile_m, 64])
        x[tile_m, second] = x.new_zeros([tile_m, 64])
    return x


def _stores_columns_an_if_may_overlap(x: torch.Tensor, neox: bool) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0)):
        if neox:
            first = hl.arange(64)
            second = first + 64
        else:
            # Even columns twice: column 2 is in both.
            first = hl.arange(64) * 2
            second = first + 2
        x[tile_m, first] = x.new_ones([tile_m, 64])
        x[tile_m, second] = x.new_zeros([tile_m, 64])
    return x


def _stores_offsets_one_branch_moves(x: torch.Tensor, neox: bool) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0)):
        # ``first`` is reassigned in the if branch alone, so its phi takes the
        # else value first; the two offsets are equal in each branch.
        first = hl.arange(64)
        if neox:
            first = hl.arange(64) + 64
            second = hl.arange(64) + 64
        else:
            second = hl.arange(64)
        x[tile_m, first] = x.new_ones([tile_m, 64])
        x[tile_m, second] = x.new_zeros([tile_m, 64])
    return x


def _stores_odd_columns_past_a_clip(x: torch.Tensor) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0)):
        # ``even - 1`` runs from -1, which the mask cuts: odd columns, as
        # ``even + 1`` stores.
        even = hl.arange(64) * 2
        hl.store(
            x,
            [tile_m, even - 1],
            x.new_ones([tile_m, 64]),
            extra_mask=(even > 0)[None, :],
        )
        x[tile_m, even + 1] = x.new_zeros([tile_m, 64])
    return x


def _reads_what_the_last_iteration_stored(
    x: torch.Tensor, scratch: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        for tile_n in hl.tile(x.size(1)):
            # The first 16 columns, which the first iteration stores.
            first = scratch[tile_m, 0:16].sum(-1, keepdim=True)
            out[tile_m, tile_n] = first + x[tile_m, tile_n]
            scratch[tile_m, tile_n] = x[tile_m, tile_n]
    return out


def _writes_a_shifted_view(x: torch.Tensor, scratch: torch.Tensor) -> torch.Tensor:
    shifted = scratch[:, 1:]
    for tile_m in hl.tile(x.size(0)):
        for tile_n in hl.tile(x.size(1) - 1):
            # The next iteration reads the column this one writes last.
            shifted[tile_m, tile_n] = scratch[tile_m, tile_n] + 1
    return scratch


def _stores_reversed_every_other_iteration(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0)):
        columns = hl.arange(64)
        for tile_k in hl.tile(y.size(1)):
            # The loop carries the index: other threads store the columns.
            x[tile_m, columns] = y[tile_m, tile_k]
            columns = 63 - columns
    return x


def _reads_the_slot_the_last_iteration_stored(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(y)
    for tile_m in hl.tile(x.size(0)):
        for i in hl.grid(y.size(1)):
            # The last iteration's ``i + 1`` is this one's ``i``.
            value = x[tile_m, i]
            out[tile_m, i] = value + y[tile_m, i]
            x[tile_m, i + 1] = value + 1.0
    return out


def _stores_windows_that_overlap(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0)):
        for k in hl.grid(4):
            # Each window begins 3 columns on: its elements move to other
            # threads.
            for tile_n in hl.tile(k * 3, k * 3 + 64, block_size=64):
                x[tile_m, tile_n] = y[tile_m, k][:, None] + x.new_zeros(
                    [tile_m, tile_n]
                )
    return x


def _updates_its_own_tile(x: torch.Tensor) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0)):
        x[tile_m, :] = x[tile_m, :] * 2.0 + 1.0
    return x


def _updates_its_head_block(x: torch.Tensor) -> torch.Tensor:
    for tile_m, tile_h in hl.tile([x.size(0), 2], block_size=[None, 1]):
        columns = tile_h.begin * 64 + hl.arange(64)
        x[tile_m, columns] = x[tile_m, columns] * 2.0
    return x


def _updates_a_block_per_iteration(x: torch.Tensor) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0)):
        for tile_n in hl.tile(x.size(1), block_size=16):
            columns = tile_n.begin + hl.arange(16)
            x[tile_m, columns] = x[tile_m, columns] * 2.0
    return x


def _updates_a_block_per_grid_index(x: torch.Tensor) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0)):
        for h in hl.grid(2):
            columns = hl.arange(64) + h * 64
            x[tile_m, columns] = x[tile_m, columns] * 2.0
    return x


def _updates_in_a_loop(x: torch.Tensor) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0), block_size=1):
        for tile_n in hl.tile(x.size(1)):
            x[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
    return x


def _overwrites_in_a_loop(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty_like(x)
    for tile_m in hl.tile(m, block_size=1):
        for tile_n in hl.tile(n):
            mirrored = x[tile_m, n - 1 - tile_n.index]
            x[tile_m, tile_n] = x.new_zeros([tile_m, tile_n])
            out[tile_m, tile_n] = mirrored
    return out


def _stores_two_slots(x: torch.Tensor) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0)):
        x[tile_m, 0, :] = x.new_ones([tile_m, 128])
        x[tile_m, 1, :] = x.new_zeros([tile_m, 128])
    return x


def _stores_slots_through_a_zero_stride(x: torch.Tensor) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0)):
        rows = tile_m.index[:, None]
        # A zero-stride slot index (the broadcast spelling of a constant).
        zero = rows * 0
        columns = hl.arange(128)[None, :]
        hl.store(x, [rows, zero, columns], x.new_ones([tile_m, 128]))
        hl.store(x, [rows, zero + 1, columns], x.new_zeros([tile_m, 128]))
    return x


def _stores_shifted_column_blocks(x: torch.Tensor) -> torch.Tensor:
    for tile_m, tile_h in hl.tile([x.size(0), 2], block_size=[None, 1]):
        # A block per head: the head's offset is in both indices.
        columns = tile_h.begin * 128 + hl.arange(128)
        x[tile_m, columns] = x.new_ones([tile_m, 128])
        x[tile_m, 256 + columns] = x.new_zeros([tile_m, 128])
    return x


def _stores_a_block_past_the_first(x: torch.Tensor) -> torch.Tensor:
    for tile_m, tile_v in hl.tile([x.size(0), 128], block_size=[None, 16]):
        x[tile_m, hl.arange(128)] = x.new_ones([tile_m, 128])
        # The loop runs from 0: its tile begins at 0 or later.
        x[tile_m, 128 + tile_v.begin + hl.arange(16)] = x.new_zeros([tile_m, 16])
    return x


def _stores_a_block_per_iteration(x: torch.Tensor) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0)):
        for tile_n in hl.tile(x.size(1), block_size=16):
            # The next tile begins past this block.
            x[tile_m, tile_n.begin + hl.arange(16)] = x.new_ones([tile_m, 16])
    return x


def _stores_a_block_into_the_first(x: torch.Tensor) -> torch.Tensor:
    for tile_m, tile_v in hl.tile([x.size(0), 128], block_size=[None, 16]):
        x[tile_m, hl.arange(128)] = x.new_ones([tile_m, 128])
        # Columns 120 to 127 of the first block, in the first tile.
        x[tile_m, 120 + tile_v.begin + hl.arange(16)] = x.new_zeros([tile_m, 16])
    return x


def _doubles_one_half_into_the_other(x: torch.Tensor) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0)):
        x[tile_m, 64:128] = x[tile_m, 0:64] * 2.0
    return x


def _stores_its_rows_each_iteration(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0)):
        for tile_k in hl.tile(y.size(1)):
            # Each iteration overwrites the block the one before stored, from
            # the same threads.
            x[tile_m, 0:64] = y[tile_m, tile_k]
    return x


def _stores_its_tile_each_iteration(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0)):
        for tile_k in hl.tile(x.size(1)):
            x[tile_m, tile_k] = y[tile_m, tile_k]
    return x


def _stores_a_new_tensor_each_iteration(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        for tile_k in hl.tile(x.size(1)):
            out[tile_m, tile_k] = x[tile_m, tile_k] + 1
    return out


def _stores_the_halves_of_its_rows(x: torch.Tensor) -> torch.Tensor:
    # The row's width is fixed; its count and strides are not.
    hl.specialize(x.size(1))
    for tile_m in hl.tile(x.size(0)):
        half = hl.arange(64)
        x[tile_m, half] = x.new_ones([tile_m, 64])
        x[tile_m, half + 64] = x.new_zeros([tile_m, 64])
    return x


def _stores_the_halves_of_its_contiguous_rows(x: torch.Tensor) -> torch.Tensor:
    assert x.is_contiguous()
    hl.specialize(x.size(1))
    for tile_m in hl.tile(x.size(0)):
        half = hl.arange(64)
        x[tile_m, half] = x.new_ones([tile_m, 64])
        x[tile_m, half + 64] = x.new_zeros([tile_m, 64])
    return x


def _asserts_contiguity_after_its_loop(x: torch.Tensor) -> torch.Tensor:
    hl.specialize(x.size(1))
    for tile_m in hl.tile(x.size(0)):
        half = hl.arange(64)
        x[tile_m, half] = x.new_ones([tile_m, 64])
        x[tile_m, half + 64] = x.new_zeros([tile_m, 64])
    # Runs after the device code.
    assert x.is_contiguous()
    return x


_lay_out_by_strides = torch.as_strided

# An operator whose implementations lay a view of its input out by strides,
# which the host code's text does not show.
_ROWS_LIBRARY = torch.library.Library("helion_barrier_hazards", "FRAGMENT")
_ROWS_LIBRARY.define("rows(Tensor(a) x) -> Tensor(a)")


def _rows_by_strides(x: torch.Tensor) -> torch.Tensor:
    return x.as_strided((x.size(0), 128), (128, 1))


_ROWS_LIBRARY.impl("rows", _rows_by_strides, "CompositeExplicitAutograd")
torch.library.register_fake("helion_barrier_hazards::rows", _rows_by_strides)


def _lays_out_a_view_by_strides_beside_its_assert(x: torch.Tensor) -> torch.Tensor:
    assert x.is_contiguous()
    hl.specialize(x.size(1))
    # An alias the host code's text does not name.
    rows = _lay_out_by_strides(x, (x.size(0), 128), (128, 1))
    for tile_m in hl.tile(rows.size(0)):
        half = hl.arange(64)
        rows[tile_m, half] = rows.new_ones([tile_m, 64])
        rows[tile_m, half + 64] = rows.new_zeros([tile_m, 64])
    return x


def _lays_out_a_view_in_an_operator_beside_its_assert(
    x: torch.Tensor,
) -> torch.Tensor:
    assert x.is_contiguous()
    hl.specialize(x.size(1))
    rows = torch.ops.helion_barrier_hazards.rows(x)
    for tile_m in hl.tile(rows.size(0)):
        half = hl.arange(64)
        rows[tile_m, half] = rows.new_ones([tile_m, 64])
        rows[tile_m, half + 64] = rows.new_zeros([tile_m, 64])
    return x


def _reads_a_stride_beside_its_assert(x: torch.Tensor) -> torch.Tensor:
    assert x.is_contiguous()
    # A stride of a dimension that may have one element is any.
    assert x.stride(1) == 1
    hl.specialize(x.size(1))
    for tile_m in hl.tile(x.size(0)):
        half = hl.arange(64)
        x[tile_m, half] = x.new_ones([tile_m, 64])
        x[tile_m, half + 64] = x.new_zeros([tile_m, 64])
    return x


def _stores_its_head_blocks_each_iteration(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    for tile_m, tile_h in hl.tile([x.size(0), 2], block_size=[None, 1]):
        for tile_k in hl.tile(y.size(1)):
            # The head's offset holds through the loop: each iteration
            # overwrites the blocks the one before stored, from the same
            # threads, and neither block meets the other.
            for i in hl.static_range(2):
                columns = tile_h.begin * 128 + 64 * i + hl.arange(64)
                x[tile_m, columns] = y[tile_m, tile_k]
    return x


def _stores_its_tile_while_counting(
    x: torch.Tensor, y: torch.Tensor, count: torch.Tensor
) -> torch.Tensor:
    for tile_m, tile_n in hl.tile([x.size(0), x.size(1)]):
        left = count[0]
        while left > 0:
            x[tile_m, tile_n] = y[tile_m, tile_n] + left
            left = left - 1
    return x


def _sibling_loop_overwrites(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty_like(x)
    for tile_m in hl.tile(m, block_size=1):
        for tile_n in hl.tile(n, block_size=32):
            out[tile_m, tile_n] = x[tile_m, n - 1 - tile_n.index]
        for tile_n in hl.tile(n, block_size=32):
            x[tile_m, tile_n] = x.new_zeros([tile_m, tile_n])
    return out


def _sibling_loop_restores(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    for tile_m in hl.tile(m, block_size=1):
        for tile_n in hl.tile(n, block_size=32):
            x[tile_m, tile_n] = x.new_ones([tile_m, tile_n])
        for tile_n in hl.tile(n, block_size=64):
            x[tile_m, tile_n] = x.new_zeros([tile_m, tile_n])
    return x


def _sibling_loop_reads_the_next_tiles(x: torch.Tensor) -> torch.Tensor:
    block = hl.register_block_size(16, 16)
    out = torch.empty([x.size(0), 32], device=x.device)
    for tile_m in hl.tile(x.size(0)):
        for tile_n in hl.tile(64, block_size=block):
            x[tile_m, tile_n.begin + hl.arange(16)] = x.new_ones([tile_m, 16])
        # The loops share a block size, so a tile's begin: this loop's tile
        # at ``b`` reads what the first's at ``b + 16`` and ``b + 32`` stored.
        for tile_n in hl.tile(64, block_size=block):
            out[tile_m, :] = x[tile_m, tile_n.begin + 16 + hl.arange(32)]
    return out


def _sibling_loop_reads_a_later_tile(x: torch.Tensor) -> torch.Tensor:
    block = hl.register_block_size(16, 16)
    out = torch.empty([x.size(0), 64], device=x.device)
    for tile_m in hl.tile(x.size(0)):
        for tile_n in hl.tile(64, block_size=block):
            x[tile_m, tile_n.begin] = x.new_ones([tile_m])
        # A finished loop's tile begin is not this loop's: the first loop
        # stored at every block, so ``b + 16`` may be one of its stores.
        for tile_n in hl.tile(64, block_size=block):
            out[tile_m, tile_n.begin] = x[tile_m, tile_n.begin + 16]
    return out


def _sibling_loop_reads_the_other_row(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0) // 2, x.size(1)], device=x.device)
    for tile_m in hl.tile(x.size(0) // 2, block_size=1):
        for tile_n in hl.tile(x.size(1)):
            x[tile_m.begin * 2, tile_n] = x.new_ones([tile_n])
        # The root's index holds its value through the finished loop: rows
        # 2b and 2b + 1 never meet.
        for tile_n in hl.tile(x.size(1)):
            out[tile_m.begin, tile_n] = x[tile_m.begin * 2 + 1, tile_n]
    return out


def _reads_the_other_row_after_the_loop(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0) // 2, x.size(1)], device=x.device)
    for tile_m, tile_n in hl.tile([x.size(0) // 2, x.size(1)], block_size=[1, None]):
        for _ in hl.tile(4):
            x[tile_m.begin * 2, tile_n] = x.new_ones([tile_n])
        out[tile_m.begin, tile_n] = x[tile_m.begin * 2 + 1, tile_n]
    return out


def _stores_a_slot_per_token(x: torch.Tensor) -> torch.Tensor:
    for tile_b in hl.tile(x.size(0), block_size=1):
        columns = hl.arange(128)
        zeros = columns * 0
        for tile_t in hl.tile(x.size(1), block_size=1):
            # The token's slot, through a zero-stride broadcast (KDA's state).
            index = [tile_b.begin + zeros, tile_t.begin + zeros, columns]
            hl.store(x, index, columns.to(x.dtype))
    return x


def _reads_what_a_carried_index_stored(x: torch.Tensor) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0)):
        columns = hl.arange(64)
        for _ in hl.tile(4):
            # The loop carries the index: the second iteration stores the
            # upper half, from other threads, which the third reads.
            upper = x[tile_m, hl.arange(64) + 64]
            x[tile_m, columns] = upper + 1.0
            columns = 127 - columns
    return x


def _mirrors_what_a_sibling_loop_stored(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    block = hl.register_block_size(16, 16)
    for g in hl.grid(x.size(0)):
        columns = hl.arange(16)
        for tile in hl.tile(0, 64, block_size=block):
            x[g, tile] = columns.to(x.dtype)
        # One block size, another begin: lane j reads what lane 15 - j stored.
        for tile in hl.tile(64, 128, block_size=block):
            out[g, tile] = x[g, 127 - tile.index]
    return out


def _mirrors_its_tile_beside_a_root_sharing_its_block(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    block = hl.register_block_size(16, 16)
    for tile in hl.tile(0, 64, block_size=block):
        x[0, tile] = tile.index.to(x.dtype)
        out[0, tile] = x[0, 15 - hl.arange(16)]
    # Another root's loop over the block begins at 64.
    for g in hl.grid(4):
        for later in hl.tile(64, 128, block_size=block):
            out[g + 1, later] = x[g + 1, later] * 2
    return out


def _stores_reshaped_pairs_of_a_run(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), 32], device=x.device)
    block = hl.register_block_size(32, 32)
    for g in hl.grid(x.size(0)):
        for tile in hl.tile(48, block_size=block):
            run = tile.begin + hl.arange(block)
            pairs = (run[:, None] * 2 + hl.arange(2)[None, :]).reshape([block * 2])
            x[g, pairs] = hl.zeros([block * 2], dtype=x.dtype)
        out[g, :] = x[g, 96 + hl.arange(32)]
    return out


def _stores_reshaped_pairs_of_a_tile(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), 32], device=x.device)
    block = hl.register_block_size(32, 32)
    for g in hl.grid(x.size(0)):
        for tile in hl.tile(48, block_size=block):
            pairs = (tile.index[:, None] * 2 + hl.arange(2)[None, :]).reshape(
                [block * 2]
            )
            x[g, pairs] = hl.zeros([block * 2], dtype=x.dtype)
        out[g, :] = x[g, 96 + hl.arange(32)]
    return out


def _stores_a_block_of_lanes_after_its_loop(
    x: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    out = torch.empty([x.size(0), 16], device=x.device)
    block = hl.register_block_size(64, 64)
    for g in hl.grid(x.size(0)):
        acc = hl.zeros([block], dtype=torch.float32)
        for tile in hl.tile(48, block_size=block):
            acc = acc + w[g, tile]
        # Past the loop no tile mask is in scope: all 64 lanes store, the
        # last 16 where other threads then read.
        x[g, hl.arange(block)] = acc
        out[g, :] = x[g, hl.arange(16) + 48]
    return out


def _stores_a_block_of_lanes_beside_its_loop(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), 16], device=x.device)
    ids = torch.empty([48], device=x.device)
    block = hl.register_block_size(64, 64)
    for tile in hl.tile(48, block_size=block):
        ids[tile] = tile.index.to(ids.dtype)
    # A root without a loop over the block: all 64 lanes store.
    for g in hl.grid(x.size(0)):
        x[g, hl.arange(block)] = hl.zeros([block], dtype=x.dtype)
        out[g, :] = x[g, hl.arange(16) + 48]
    return out


def _stores_tiles_spread_over_a_block(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), 28], device=x.device)
    block = hl.register_block_size(64, 64)
    for r in hl.tile(x.size(0)):
        for tile in hl.tile(100, block_size=64):
            # A position the registered block sizes, which no loop runs: no
            # tile mask, so the second tile stores up to 127.
            spread = hl.zeros([block], dtype=torch.int32) + tile.index
            x[r, spread] = w[r, tile]
        out[r, :] = x[r, hl.arange(28) + 100]
    return out


def _stores_a_permuted_tile(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), 28], device=x.device)
    for r in hl.tile(x.size(0)):
        for tile in hl.tile(100, block_size=64):
            # The mask cuts lanes, not values: the second tile stores 64 to
            # 81 and 96 to 113.
            j = tile.index.reshape(2, 32).permute(1, 0).reshape([tile.block_size])
            x[r, j] = w[r, tile]
        out[r, :] = x[r, hl.arange(28) + 100]
    return out


def _stores_a_tile_aligned_by_its_block(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([32, 16], device=x.device)
    for _g in hl.grid(1):
        for tile in hl.tile(48, block_size=32):
            # Codegen lines the tile's lanes up with the [block, 1] point's
            # first dim, which the column index o sizes (no tile mask): the
            # second tile stores x[i, 32 + i] for every i.
            v = tile.index + hl.zeros([tile.block_size, 1], dtype=torch.int32)
            o = hl.arange(32)[:, None]
            x[o, v] = hl.zeros([32, tile.block_size], dtype=x.dtype)
        out[:, :] = x[hl.arange(32)[:, None], 48 + hl.arange(16)[None, :]]
    return out


def _stores_a_tile_beside_a_column(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([32, 32], device=x.device)
    for _g in hl.grid(1):
        for tile in hl.tile(48, block_size=32):
            # A Cartesian group: codegen runs the tile's rows along the
            # first position, which the column sizes (no tile mask).
            column = hl.arange(32)[:, None]
            x[tile.index * 2, column] = hl.zeros([32, 32], dtype=x.dtype)
        out[:, :] = x[96 + hl.arange(32), :]
    return out


def _stores_pairs_past_a_short_row(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), 32], device=x.device)
    for r in hl.tile(x.size(0), block_size=4):
        for tile in hl.tile(16, block_size=32):
            # The lanes past the loop's end store past the row's end: the
            # next row's first 32 elements.
            pairs = (tile.index[:, None] * 2 + hl.arange(2)[None, :]).reshape([64])
            x[r, 64 + pairs] = hl.zeros([4, 64], dtype=x.dtype)
        out[r, :] = x[r, hl.arange(32)]
    return out


def _stores_a_narrowed_tile(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), 32], device=x.device)
    for g in hl.grid(x.size(0)):
        for tile in hl.tile(120, block_size=256):
            # Lanes 128 to 255 wrap in int8 to 0 to 127, and the reshape
            # moves some onto lanes the tile mask keeps.
            w = tile.index.to(torch.int8).to(torch.int32) + 128
            j = w.reshape(2, 128).permute(1, 0).reshape([256])
            x[g, j] = hl.zeros([256], dtype=x.dtype)
        out[g, :] = x[g, hl.arange(32)]
    return out


def _stores_a_squeezed_permuted_tile(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), 16], device=x.device)
    for g in hl.grid(x.size(0)):
        for tile in hl.tile(48, block_size=32):
            # Squeezed back and permuted in place: still masked below 48.
            w = tile.index[:, None].squeeze(1).permute(0)
            x[g, w] = hl.zeros([tile.block_size], dtype=x.dtype)
        out[g, :] = x[g, 48 + hl.arange(16)]
    return out


def _stores_a_wrapped_product_of_a_tile(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([16], device=x.device)
    for _g in hl.grid(1):
        for tile in hl.tile(32, block_size=64):
            # Lanes 32 to 63 wrap int32 in the product (-2048 to -64 after
            # the quotient), and the permute takes them off the mask: the
            # store reaches x[0, 2048:].
            w = (tile.index * 67108864) // 1048576
            j = w.reshape(2, 32).permute(1, 0).reshape([64])
            x[1, j] = hl.zeros([64], dtype=x.dtype)
        out[:] = x[0, 2048 + hl.arange(16)]
    return out


def _stores_a_wrapped_shift_of_a_tile(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([16], device=x.device)
    for _g in hl.grid(1):
        for tile in hl.tile(48, block_size=64):
            # Lanes 0 to 47 add up to 2**31 - 1; lanes 48 to 63 wrap int32
            # (-128 after the quotient), and the permute takes them off the
            # mask: the store reaches x[0:2].
            w = (tile.index + 2147483600) // 16777216 + 128
            j = w.reshape(2, 32).permute(1, 0).reshape([64])
            x[j] = hl.zeros([64], dtype=x.dtype)
        out[:] = x[hl.arange(16)]
    return out


def _stores_through_a_squeezed_scalar(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([16], device=x.device)
    for _g in hl.grid(1):
        for i in hl.grid(4):
            # A 0-d tensor's squeeze keeps its one element.
            slot = (hl.full([], 3, dtype=torch.int32) + i).squeeze(0)
            x[slot // 2] = 1.0
        out[:] = x[hl.arange(16)]
    return out


def _stores_in_a_loop_that_runs_no_task(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.zeros([x.size(0), 16], device=x.device)
    for g in hl.grid(x.size(0)):
        for tile in hl.tile(n, n, block_size=16):
            x[g, (tile.index - tile.begin) // 3] = hl.zeros([16], dtype=x.dtype) + 1
        out[g, :] = x[g, hl.arange(16)]
    return out


def _stores_a_tile_shifted_down(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), 8], device=x.device)
    for g in hl.grid(x.size(0)):
        for tile in hl.tile(8, 48, block_size=32):
            # A descriptor's box takes the shifted tile whole, cut at the
            # tensor's end only: lanes 48 to 55 land on 40 to 47.
            x[g, tile.index + (-8)] = hl.zeros([tile.block_size], dtype=x.dtype)
        out[g, :] = x[g, 40 + hl.arange(8)]
    return out


def _stores_a_run_past_its_loop(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), 16], device=x.device)
    for g in hl.grid(x.size(0)):
        for tile in hl.tile(48, block_size=32):
            run = tile.begin + hl.arange(tile.block_size)
            x[g, run] = y[g, run] + 1
        out[g, :] = x[g, hl.arange(16) + 48]
    return out


def _reads_a_slot_down_a_grid(x: torch.Tensor, step: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for g in hl.grid(x.size(0)):
        columns = hl.arange(16)
        # A step of -1 counts down to the slots other lanes store.
        for i in hl.grid(63, -1, step):
            x[g, columns] = columns.to(x.dtype) + i
            out[g, i] = x[g, i]
    return out


def _reads_the_slot_of_its_tile_id(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for g in hl.grid(x.size(0)):
        columns = hl.arange(4)
        x[g, columns + 4] = columns.to(x.dtype)
        # The tiles begin at 64, so their ids count from 4.
        for tile in hl.tile(64, 128, block_size=16):
            out[g, tile] = x[g, tile.id] + tile.index.to(x.dtype) * 0
    return out


def _reads_through_a_bool(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for g in hl.grid(x.size(0)):
        columns = hl.arange(16)
        one = (columns * 0 + 5).to(torch.bool).to(torch.int32)
        x[g, columns] = columns.to(x.dtype)
        out[g, columns] = x[g, one * 16 - columns]
    return out


def _reads_where_its_index_wraps(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for g in hl.grid(x.size(0)):
        columns = hl.arange(16)
        x[g, columns] = columns.to(x.dtype)
        # 2**30 * 4 wraps to 0 in 32 bits: the slots the other lanes stored.
        out[g, columns] = x[g, (columns * 0 + 2**30) * 4 + 15 - columns]
    return out


def _reads_a_digit_inside_a_quotient(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for g in hl.grid(x.size(0)):
        columns = hl.arange(16)
        # ((g % 16) // 2) % 16 is (g // 2) % 16 less 8 from g = 16 on.
        shift = ((g % 16) // 2) % 16 - (g // 2) % 16 + 8
        x[g, columns] = columns.to(x.dtype)
        out[g, columns] = x[g, 4 * shift + 15 - columns]
    return out


def _reads_a_wrapped_index_widened(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for g in hl.grid(x.size(0)):
        columns = hl.arange(16)
        x[g, columns] = columns.to(x.dtype)
        # The 32-bit sum wraps before the 64-bit zero widens it.
        wrapped = (columns * 0 + 2**30) * 4 + 15 - columns
        out[g, columns] = x[g, wrapped + columns.to(torch.int64) * 0]
    return out


def _reads_a_quotient_of_a_grid_from_the_minimum(x: torch.Tensor) -> torch.Tensor:
    for g in hl.grid(x.size(0)):
        columns = hl.arange(16)
        for i in hl.grid(-(2**31) + 16, 2**31 - 2**28, 2**28):
            x[g, 16 + columns] = columns.to(x.dtype)
            # From iteration 8 on, i + 2**31 - 16 wraps: the slot is 16 + c.
            slot = (columns * 0 + i + 2**31 - 16) // 2**28 + 32
            x[g, columns] = x[g, slot]
    return x


def _reads_through_a_wrapped_iota(x: torch.Tensor) -> torch.Tensor:
    for g in hl.grid(x.size(0)):
        lanes = hl.arange(16)
        x[g, lanes] = lanes.to(x.dtype)
        # int32 lanes 16 and up wrap negative: (w >> 27) + 16 is 0 there.
        w = hl.arange(2**31 - 16, 2**31 + 16)
        x[g, hl.arange(32) + 32] = x[g, (w >> 27) + 16]
    return x


def _reads_through_an_int_argument(x: torch.Tensor, k: int) -> torch.Tensor:
    for g in hl.grid(x.size(0)):
        lanes = hl.arange(16)
        x[g, lanes] = lanes.to(x.dtype)
        # k = 2**31 is -2**31 in int32: the slot is 15 - lanes.
        x[g, lanes + 32] = x[g, (lanes * 0 + max(k, 0)) // 2**27 + 31 - lanes]
    return x


def _reads_a_tile_shifted_by_an_int_argument(x: torch.Tensor, u: int) -> torch.Tensor:
    buf = torch.empty([x.size(0), 64], dtype=x.dtype, device=x.device)
    for g in hl.grid(x.size(0)):
        lanes = hl.arange(4)
        buf[g, lanes] = lanes + 100
        for t in hl.tile(60 - u):
            # u may be negative: u = -2 reads buf[g, 2:4] in the first tile.
            x[g, t] = buf[g, t.index + u + 4]
    return buf


def _reads_through_a_shifted_grid_index(x: torch.Tensor) -> torch.Tensor:
    for g in hl.grid(x.size(0)):
        lanes = hl.arange(16)
        x[g, lanes] = lanes.to(x.dtype)
        # g << 28 wraps in int32 from g = 8 on: the slot dips below 16.
        k = (g << 28) // 3
        x[g, lanes + 64] = x[g, k // 89478485 + 31 - lanes]
    return x


def _reads_through_a_wrapped_clamp_bound(x: torch.Tensor) -> torch.Tensor:
    for g in hl.grid(x.size(0)):
        lanes = hl.arange(16)
        x[g, lanes] = lanes.to(x.dtype)
        # For odd g the int32 bound is -2**31 + 16: the slot is 15 - lanes.
        x[g, lanes + 32] = x[g, torch.clamp(15 - lanes, min=g * 2**31 + 16)]
    return x


def _reads_through_a_one_iteration_grid_index(x: torch.Tensor) -> torch.Tensor:
    for r in hl.grid(x.size(0)):
        lanes = hl.arange(16)
        for g in hl.grid(2**30, 2**30 + 1):
            x[r, lanes] = lanes.to(x.dtype)
            # The int32 2 g + 1 is -2**31 + 1: its quotient is -16, the slot
            # 15 - lanes.
            k = (g * 2 + 1) // 2**27 + 16
            x[r, lanes + 64] = x[r, k + 15 - lanes]
    return x


def _reads_past_a_wrapped_tile_count(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    for g in hl.grid(y.size(0)):
        lanes = hl.arange(16)
        for t in hl.tile(x.size(0), block_size=1024):
            y[g, 16 + lanes] = lanes.to(y.dtype)
            # cdiv(2**31 - 1 + 1023, 1024) wraps in int32: m is 0, not 16.
            m = torch.clamp(lanes * 0 + t.count, 0, 16)
            y[g, lanes + 48] = y[g, 31 - lanes + m]
    return y


def _reads_past_a_wrapped_tile_end(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    for g in hl.grid(y.size(0)):
        lanes = hl.arange(16)
        for t in hl.tile(x.size(0), block_size=1024):
            y[g, 16 + lanes] = lanes.to(y.dtype)
            # The last tile's begin + 1024 wraps in int32: m is 0, not 16.
            m = torch.clamp(lanes * 0 + t.end, 0, 16)
            y[g, lanes + 48] = y[g, 31 - lanes + m]
    return y


def _reads_past_a_count_from_a_negative_begin(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    hl.specialize(y.size(1))
    z = torch.zeros([4, 128], dtype=torch.float32, device=x.device)
    w = torch.zeros([4, 16], dtype=torch.float32, device=x.device)
    for g in hl.grid(4):
        lanes = hl.arange(16)
        z[g, lanes] = lanes.to(z.dtype)
        for t in hl.tile(-x.size(0), y.size(0), block_size=8):
            # For x.size(0) == 2**31 - 1 and y.size(0) == 8 the int32
            # end - begin wraps: the count is -2**28 + 2, c >> 25 is -8.
            c = lanes * 0 + t.count
            w[g, lanes] = z[g, lanes + 16 + (c >> 25)]
    return w


def _reads_through_a_minimum_of_a_one_iteration_index(
    x: torch.Tensor,
) -> torch.Tensor:
    for g in hl.grid(x.size(0)):
        lanes = hl.arange(16)
        for h in hl.grid(4096, 4097):
            x[g, lanes] = lanes.to(x.dtype)
            # The device's int32 h * 2**20 is 0: q is 0, not 31.
            q = min(h * 2**20, 2**31 - 1) // 2**26
            x[g, lanes + 64] = x[g, 16 - lanes + q]
    return x


def _reads_three_then_overwrites_two(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.empty([x.size(0), 64], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        upper = hl.arange(64) + 64
        out[tile_m, :] = x[tile_m, upper] + y[tile_m, upper] + z[tile_m, upper]
        x[tile_m, :] = x.new_zeros([tile_m, 128])
        # The barrier before the store to ``x`` completed the read of ``y``.
        y[tile_m, :] = y.new_zeros([tile_m, 128])
    return out


def _pair() -> tuple[torch.Tensor, torch.Tensor]:
    return torch.randn(32, 128), torch.randn(32, 128)


# The arguments of the kernels that take other than one 32 x 128 tensor.
_ARGS: dict[object, tuple[object, ...]] = {
    _stores_the_halves_an_if_picks: (torch.randn(32, 128), True),
    _stores_columns_an_if_may_overlap: (torch.randn(32, 128), True),
    _gathers_and_updates: (torch.randn(64), torch.randint(0, 64, [32])),
    _transposes_its_own_tile: (torch.randn(64, 64),),
    _packed_load_after_a_store: (torch.randn(128).bfloat16(), torch.randint(0, 8, [8])),
    _fp4_load_after_a_store: (
        torch.randint(0, 256, [128], dtype=torch.uint8),
        torch.randint(0, 16, [8]),
    ),
    _reads_what_the_last_iteration_stored: _pair(),
    _writes_a_shifted_view: _pair(),
    _stores_reversed_every_other_iteration: (torch.randn(32, 64), torch.randn(32, 128)),
    _stores_two_slots: (torch.randn(32, 2, 128),),
    _stores_slots_through_a_zero_stride: (torch.randn(32, 2, 128),),
    _stores_shifted_column_blocks: (torch.randn(32, 512),),
    _stores_a_block_past_the_first: (torch.randn(32, 256),),
    _stores_a_block_into_the_first: (torch.randn(32, 256),),
    _reads_the_slot_the_last_iteration_stored: (
        torch.randn(32, 33),
        torch.randn(32, 32),
    ),
    _stores_windows_that_overlap: (torch.randn(32, 128), torch.randn(32, 4)),
    _stores_its_rows_each_iteration: (torch.randn(128, 128), torch.randn(128, 128)),
    _stores_its_head_blocks_each_iteration: (
        torch.randn(32, 256),
        torch.randn(32, 128),
    ),
    _stores_its_tile_while_counting: (
        torch.randn(128, 128),
        torch.randn(128, 128),
        torch.tensor([3], dtype=torch.int32),
    ),
    _reads_three_then_overwrites_two: (*_pair(), torch.randn(32, 128)),
    _stores_a_slot_per_token: (torch.randn(4, 6, 128),),
}


def _bind(fn: object, args: tuple[object, ...] = ()) -> object:
    with cpu_render_target():
        return cpu_bind(
            helion.kernel(fn, static_shapes=True),
            args or _ARGS.get(fn, (torch.randn(32, 128),)),
        )


def _code(fn: object, args: tuple[object, ...] = (), **config: object) -> str:
    bound = _bind(fn, args)
    default = bound.config_spec.default_config()
    with cpu_render_target():
        # A row per program, a whole row per access, unless ``config`` says.
        return bound.to_code(
            helion.Config(
                **{
                    **default.config,
                    "block_sizes": [1] * len(default.block_sizes),
                    **config,
                }
            )
        )


def _tma_code(fn: object, indexing: list[str], **config: object) -> str:
    """``fn`` rendered with 64 x 64 blocks, ``indexing`` and the rest of
    ``config``, its ``tensor_descriptor`` accesses through TMA."""
    with (
        patch(
            "helion._compiler.device_function._selects_tma_access", return_value=True
        ),
        # CPU tensors take no TMA; render the descriptor stores anyway.
        patch(
            "helion._compiler.indexing_strategy."
            "TensorDescriptorIndexingStrategy.is_supported",
            return_value=True,
        ),
    ):
        return _code(fn, block_sizes=[64, 64], indexing=indexing, **config)


@skipUnlessTritonBarriers
@pytest.mark.parametrize(
    ("fn", "first", "second", "args"),
    [
        # A store, an atomic and a packed load after another thread's access.
        (_overwrites_what_it_read, "tl.load(x", "tl.store(x", ()),
        (_reads_what_it_overwrote, "tl.store(x", "tl.load(x", ()),
        (_resets_what_it_added_into, "tl.atomic_add(x", "tl.store(x", ()),
        (_packed_load_after_a_store, "tl.store(x", "tl.load(x.to(", ()),
        (_fp4_load_after_a_store, "tl.store(x", "tl.load(x.to(", ()),
        # A store through a tile whose block size became a literal.
        (
            _reads_a_range_of_a_reshaped_tile_it_stored,
            "tl.store(out",
            "tl.load(out",
            (),
        ),
        # Loaded indices may name one element twice; a transpose moves values.
        (_gathers_and_updates, "tl.load(x", "tl.store(x", ()),
        (_transposes_its_own_tile, "tl.load(x", "tl.store(x", ()),
        # Stores that meet: narrow indices wrap, and a dimension of one
        # element takes both halves to it.
        (_restores_part_of_what_it_stored, "tl.store(x", "tl.store(x", ()),
        (_stores_wrapping_halves, "tl.store(x", "tl.store(x", ()),
        (_stores_a_block_into_the_first, "tl.store(x", "tl.store(x", ()),
        (
            _stores_the_halves_of_a_row,
            "tl.store(x",
            "tl.store(x",
            (torch.randn(32, 1),),
        ),
        # A load of what an earlier iteration stored, through the same view
        # or another, and a store whose index the loop carries.
        (_reads_what_the_last_iteration_stored, None, "tl.load(scratch", ()),
        (_writes_a_shifted_view, None, "tl.load(scratch", ()),
        (_stores_reversed_every_other_iteration, None, "tl.store(x", ()),
        (_reads_what_a_carried_index_stored, None, "tl.load(x", ()),
        # A loop's begin, step or tile id another loop's would misplace.
        (_mirrors_what_a_sibling_loop_stored, "tl.store(x", "tl.load(x", ()),
        (
            _reads_a_slot_down_a_grid,
            None,
            "tl.load(x",
            (torch.randn(4, 128), -1),
        ),
        (_reads_the_slot_of_its_tile_id, "tl.store(x", "tl.load(x", ()),
        (
            _mirrors_its_tile_beside_a_root_sharing_its_block,
            "tl.store(x",
            "tl.load(x",
            (torch.randn(8, 128),),
        ),
        (_reads_through_a_bool, "tl.store(x", "tl.load(x", ()),
        # A block's lanes outside a loop over the block take no tile mask.
        (
            _stores_a_block_of_lanes_after_its_loop,
            "tl.store(x",
            "tl.load(x",
            (torch.randn(4, 64), torch.randn(4, 64)),
        ),
        (
            _stores_a_block_of_lanes_beside_its_loop,
            "tl.store(x",
            "tl.load(x",
            (torch.randn(4, 64),),
        ),
        # An index the device's integers wrap, a remainder inside a quotient.
        (_reads_where_its_index_wraps, "tl.store(x", "tl.load(x", ()),
        # Offsets an ``if`` picks that meet in one branch, in either order of
        # the phi's operands, and a strided run whose clipped start the mask
        # cuts.
        (
            _stores_columns_an_if_may_overlap,
            "tl.store(x",
            "tl.store(x",
            (torch.randn(32, 128), True),
        ),
        (
            _stores_offsets_one_branch_moves,
            "tl.store(x",
            "tl.store(x",
            (torch.randn(32, 128), True),
        ),
        (_stores_odd_columns_past_a_clip, "tl.store(x", "tl.store(x", ()),
        (_reads_a_digit_inside_a_quotient, "tl.store(x", "tl.load(x", ()),
        (_reads_a_wrapped_index_widened, "tl.store(x", "tl.load(x", ()),
        (
            _reads_a_quotient_of_a_grid_from_the_minimum,
            "tl.store(x",
            "tl.load(x",
            (torch.randn(4, 64),),
        ),
        # Values the device's integers wrap: an iota, an int argument, a
        # shifted grid index, a clamp bound.
        (
            _reads_through_a_wrapped_iota,
            "tl.store(x",
            "tl.load(x",
            (torch.randn(4, 64),),
        ),
        (
            _reads_through_an_int_argument,
            "tl.store(x",
            "tl.load(x",
            (torch.randn(4, 64), 2**31),
        ),
        (
            _reads_a_tile_shifted_by_an_int_argument,
            "tl.store(buf",
            "tl.load(buf",
            (torch.zeros(2, 64, dtype=torch.int32), 0),
        ),
        (
            _reads_through_a_shifted_grid_index,
            "tl.store(x",
            "tl.load(x",
            (torch.randn(16, 128),),
        ),
        (
            _reads_through_a_one_iteration_grid_index,
            "tl.store(x",
            "tl.load(x",
            (torch.randn(4, 128),),
        ),
        (
            _reads_past_a_wrapped_tile_count,
            "tl.store(y",
            "tl.load(y",
            (torch.empty(2**31 - 1, 0), torch.randn(4, 64)),
        ),
        (
            _reads_past_a_wrapped_tile_end,
            "tl.store(y",
            "tl.load(y",
            (torch.empty(2**31 - 1, 0), torch.randn(4, 64)),
        ),
        (
            _reads_through_a_minimum_of_a_one_iteration_index,
            "tl.store(x",
            "tl.load(x",
            (torch.randn(4, 128),),
        ),
        (
            _reads_through_a_wrapped_clamp_bound,
            "tl.store(x",
            "tl.load(x",
            (torch.randn(16, 64),),
        ),
        # Another iteration's loop index, and a window that begins elsewhere.
        (_reads_the_slot_the_last_iteration_stored, None, "tl.load(x", ()),
        (_stores_windows_that_overlap, None, "tl.store(x", ()),
        # A view whose rows share elements: the next tile's store puts one on
        # another thread.
        (
            _stores_its_tile_each_iteration,
            None,
            "tl.store(x",
            (torch.randn(160).as_strided((32, 128), (1, 1)), torch.randn(32, 128)),
        ),
    ],
)
def test_accesses_that_may_meet_follow_a_barrier(
    fn: object, first: str | None, second: str, args: tuple[object, ...]
) -> None:
    code = _code(fn, args)
    barrier = code.index(_BARRIER)
    if first is not None:
        assert code.index(first) < barrier, code
    assert barrier < code.index(second, barrier), code


@skipUnlessTritonBarriers
@pytest.mark.parametrize(
    "fn", [_stores_reshaped_pairs_of_a_run, _stores_reshaped_pairs_of_a_tile]
)
def test_reshaped_lanes_store_past_their_loops_end(fn: object) -> None:
    # The reshape takes the pairs off the position the loop's block sizes, so
    # no tile mask cuts them: the second tile (32 to 47, its lanes past 47
    # included) stores 64 to 127, which the read of 96 to 127 after the loop
    # meets.  As upstream: the loop's stores also wait for each other.
    code = _code(fn, (torch.randn(4, 128),), block_sizes=[32])
    store = code.index("tl.store(x")
    assert code.index(_BARRIER, store) < code.index("tl.load(x", store), code
    assert code.count(_BARRIER) == 2, code


@skipUnlessTritonBarriers
@pytest.mark.parametrize(
    ("fn", "block_sizes"),
    [(_stores_tiles_spread_over_a_block, [64, 1]), (_stores_a_permuted_tile, [1])],
)
def test_a_tile_off_its_mask_stores_past_its_loop(
    fn: object, block_sizes: list[int]
) -> None:
    # A tile's indices where codegen masks none of its lanes, or masks lanes
    # the reshape moved: the read of 100 to 127 after the loop waits.
    code = _code(fn, (torch.randn(4, 128),) * 2, block_sizes=block_sizes)
    store = code.index("tl.store(x")
    assert code.index(_BARRIER, store) < code.index("tl.load(x", store), code


@skipUnlessTritonBarriers
@pytest.mark.parametrize(
    ("fn", "args"),
    [
        (_stores_a_tile_aligned_by_its_block, (torch.randn(32, 64),)),
        (_stores_a_tile_beside_a_column, (torch.randn(128, 32),)),
        (_stores_pairs_past_a_short_row, (torch.randn(4, 96),)),
        (_stores_a_narrowed_tile, (torch.randn(4, 384),)),
        (_stores_a_wrapped_product_of_a_tile, (torch.randn(2, 4096),)),
        (_stores_a_wrapped_shift_of_a_tile, (torch.randn(512),)),
    ],
)
def test_lanes_past_a_loops_end_codegen_does_not_mask_meet(
    fn: object, args: tuple[object, ...]
) -> None:
    # A tile's lanes past its loop's end where codegen's tile mask does not
    # cut them: laid out by block, run along a column's position, past the
    # row's end, wrapped by a narrowing cast, a product or a shift up. The
    # read after the loop waits.
    bound = _bind(fn, args)
    with cpu_render_target():
        code = bound.to_code(bound.config_spec.default_config())
    store = code.index("tl.store(x")
    assert code.index(_BARRIER, store) < code.index("tl.load(x", store), code


@skipUnlessTritonBarriers
@pytest.mark.parametrize("static_shapes", [True, False])
def test_a_loop_that_runs_no_task_compiles(static_shapes: bool) -> None:
    # hl.tile(n, n) has no coordinate to range over (bounding one raised):
    # the evaluator refuses, and the read after the loop keeps its barrier.
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(
                _stores_in_a_loop_that_runs_no_task, static_shapes=static_shapes
            ),
            (torch.randn(4, 64), 5),
        )
        code = bound.to_code(bound.config_spec.default_config())
    store = code.index("tl.store(x")
    assert code.index(_BARRIER, store) < code.index("tl.load(x", store), code


@skipUnlessTritonBarriers
def test_a_squeezed_scalar_indexes_its_one_element() -> None:
    # squeeze(0) of a 0-d tensor (it crashed the evaluator): the stores of
    # x[1:4] meet the read after the loop.
    code = _code(_stores_through_a_squeezed_scalar, (torch.randn(64),))
    store = code.index("tl.store(x")
    assert code.index(_BARRIER, store) < code.index("tl.load(x", store), code


@skipUnlessTritonBarriers
@pytest.mark.parametrize("indexing", ["tensor_descriptor", "block_ptr"])
def test_a_box_of_a_tile_shifted_down_meets_what_follows(indexing: str) -> None:
    # The second tile (40 to 71, of a loop ending at the dim's end) shifted
    # by -8: its box stores 32 to 47, lanes past the loop's end on 40 to 47,
    # which the read after the loop takes.  The code is only rendered, so
    # neither access form needs this Triton to lower it (main has no block
    # pointers).
    with (
        patch(
            "helion._compiler.device_function._selects_tma_access", return_value=True
        ),
        patch(
            "helion._compiler.indexing_strategy."
            "TensorDescriptorIndexingStrategy.is_supported",
            return_value=True,
        ),
        patch.object(_compat, "_supports_block_ptr", lambda: True),
        cpu_render_target(),
    ):
        bound = _bind(_stores_a_tile_shifted_down, (torch.randn(4, 48),))
        default = bound.config_spec.default_config()
        code = bound.to_code(
            helion.Config(
                **{**default.config, "indexing": [indexing] * len(default.indexing)}
            )
        )
    store = code.index(
        "x_desc.store("
        if indexing == "tensor_descriptor"
        else "tl.store(tl.make_block_ptr(x,"
    )
    load = min(
        found
        for marker in ("tl.load(x", "x_desc_1.load(", "tl.load(tl.make_block_ptr(x,")
        if (found := code.find(marker, store)) > 0
    )
    assert store < code.index(_BARRIER, store) < load, code


@skipUnlessTritonBarriers
def test_a_count_from_a_negative_begin_is_read_where_it_wraps() -> None:
    """A dynamic kernel computes a tile count as ``cdiv(end - begin, block)``
    in int32: from a negative begin, ``end - begin`` passes 2**31 though the
    loop's begins and end fit."""
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(
                _reads_past_a_count_from_a_negative_begin, static_shapes=False
            ),
            (torch.randn(64), torch.randn(8, 16)),
        )
        code = bound.to_code(bound.config_spec.default_config())
    barrier = code.index(_BARRIER)
    assert code.index("tl.store(z") < barrier < code.index("tl.load(z", barrier), code


def _stores_rows_of_a_zeros_like(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile_n in hl.tile(x.size(1)):
        for tile_m in hl.tile(x.size(0)):
            out[tile_m, tile_n] = x[tile_m, tile_n] * 2
    return out


def _stores_rows_of_an_empty_of_scalar_sizes(
    x: torch.Tensor, heads: int
) -> torch.Tensor:
    out = torch.empty(
        [x.size(0) // heads, heads, x.size(1)], dtype=x.dtype, device=x.device
    )
    for bh in hl.grid(x.size(0)):
        for tile_m in hl.tile(x.size(1)):
            out[bh // heads, bh % heads, tile_m] = x[bh, tile_m] * 2
    return out


@skipUnlessTritonBarriers
@pytest.mark.parametrize(
    ("fn", "args", "static"),
    [
        (_stores_rows_of_a_zeros_like, (torch.randn(32, 128),), False),
        (_stores_rows_of_an_empty_of_scalar_sizes, (torch.randn(8, 64), 4), True),
    ],
)
def test_a_torch_laid_out_allocation_takes_no_barrier(
    fn: object, args: tuple[object, ...], static: bool
) -> None:
    # torch lays out a fresh allocation itself (``*_like`` as a permutation of
    # a dense layout, ``empty`` contiguously), so distinct indices name
    # distinct elements whatever its symbolic sizes or its input's strides.
    with cpu_render_target():
        bound = cpu_bind(helion.kernel(fn, static_shapes=static), args)
        config = bound.config_spec.default_config().config
        config["block_sizes"] = [16] * len(config["block_sizes"])
        assert _BARRIER not in bound.to_code(helion.Config(**config))


@skipUnlessTritonBarriers
@pytest.mark.parametrize(
    "fn",
    [
        # ``x[t] = f(x[t])``, also in a loop over the row's tiles, and at a
        # block of a tile's begin or grid index (one value in an iteration;
        # the next iteration's block lies past it).
        _updates_its_own_tile,
        _updates_in_a_loop,
        _updates_its_head_block,
        _updates_a_block_per_iteration,
        _updates_a_block_per_grid_index,
        # Indices that never meet: ``hl.arange`` offsets, slots, slices.
        _stores_the_halves_of_a_row,
        _stores_two_slots,
        _doubles_one_half_into_the_other,
        # Runs of one stride from starts it does not divide, and offsets an
        # ``if`` picks that never meet in either branch.
        _stores_the_even_and_odd_columns,
        _stores_the_halves_an_if_picks,
        # A zero-stride slot, a shared symbolic offset, a tile's begin in a
        # loop from 0, and a block at each tile's begin.
        _stores_slots_through_a_zero_stride,
        _stores_a_squeezed_permuted_tile,
        _stores_shifted_column_blocks,
        _stores_a_block_past_the_first,
        _stores_a_block_per_iteration,
        # The same store each iteration, from the same threads, also at an
        # offset of an outer loop's index.
        _stores_its_rows_each_iteration,
        _stores_its_head_blocks_each_iteration,
        # Rows at the root's index apart from those a finished or sibling
        # loop stored.
        _sibling_loop_reads_the_other_row,
        _reads_the_other_row_after_the_loop,
        # Another iteration's slot, whatever the index's spelling.
        _stores_a_slot_per_token,
    ],
)
def test_accesses_that_never_meet_take_no_barrier(fn: object) -> None:
    assert _BARRIER not in _code(fn)


@skipUnlessTritonBarriers
def test_an_update_under_dynamic_shapes_follows_a_barrier() -> None:
    # The cache key leaves strides out: the binding may run on an expanded
    # view, whose rows share their elements.
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(_updates_its_own_tile, static_shapes=False),
            (torch.randn(32, 128),),
        )
        assert _BARRIER in bound.to_code(helion.Config(block_sizes=[1]))


@skipUnlessTritonBarriers
def test_an_allocation_under_dynamic_shapes_takes_no_barrier() -> None:
    # The wrapper allocates ``out`` from the symbolic sizes: its strides
    # (s1, 1) nest in every call, so the same store each iteration needs none.
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(_stores_a_new_tensor_each_iteration, static_shapes=False),
            (torch.randn(32, 128),),
        )
        assert _BARRIER not in bound.to_code(helion.Config(block_sizes=[1, 16]))


@skipUnlessTritonBarriers
def test_a_host_assert_of_contiguity_proves_the_layout() -> None:
    # Under dynamic shapes the key leaves strides open: a row-strided view's
    # rows may overlap, so the halves of a row are not provably apart.  Every
    # call reaches the device code past the host code's assert, which fixes
    # the strides as the contiguous strides of the sizes; no key is added.
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(
                _stores_the_halves_of_its_contiguous_rows, static_shapes=False
            ),
            (torch.randn(32, 128),),
        )
        assert [s.local_name for s in bound.env.asserted_contiguity_used] == ["x"]
        # The specialized width alone.
        assert [
            extra((torch.randn(8, 128),)) for extra in bound._specialize_extra()
        ] == [128]
        assert bound.reads_inductor_call_facts
        config = helion.Config(block_sizes=[1])
        assert _BARRIER not in bound.to_code(config)
        # An ahead-of-time export calls the generated host function.
        with bound.env.without_per_call_facts(keeps_host_function=True):
            assert _BARRIER not in bound.to_code(config)
        # Inductor's render, or a dependency-free export, may bypass it.
        with bound.env.without_per_call_facts():
            assert _BARRIER in bound.to_code(config)


@skipUnlessTritonBarriers
@pytest.mark.parametrize(
    "fn",
    [
        # No assert, an assert that runs after the device code, and one beside
        # a read of a stride or a layout by strides, through an alias or in an
        # operator's implementation.
        _stores_the_halves_of_its_rows,
        _asserts_contiguity_after_its_loop,
        _reads_a_stride_beside_its_assert,
        _lays_out_a_view_by_strides_beside_its_assert,
        _lays_out_a_view_in_an_operator_beside_its_assert,
    ],
)
def test_a_layout_no_host_assert_proves_keeps_its_barrier(fn: object) -> None:
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(fn, static_shapes=False), (torch.randn(32, 128),)
        )
        assert not bound.env.asserted_contiguity_used
        assert _BARRIER in bound.to_code(helion.Config(block_sizes=[1]))


@skipUnlessTritonBarriers
@pytest.mark.parametrize(
    "fn",
    [
        _sibling_loop_overwrites,
        _sibling_loop_restores,
        _sibling_loop_reads_the_next_tiles,
        _sibling_loop_reads_a_later_tile,
    ],
)
def test_a_sibling_loop_follows_one_barrier(fn: object) -> None:
    # One barrier between the loops, not one per iteration of the second.
    kernel = next(
        node
        for node in ast.parse(_code(fn)).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    loops = [statement for statement in kernel.body if isinstance(statement, ast.For)]
    assert len(loops) == 2
    before = kernel.body[kernel.body.index(loops[1]) - 1]
    assert ast.unparse(before) == _BARRIER
    assert _BARRIER not in ast.unparse(loops[1])


@skipUnlessTritonBarriers
@pytest.mark.parametrize(
    ("fn", "pinned"), [(_overwrites_in_a_loop, True), (_updates_in_a_loop, False)]
)
def test_a_loop_taking_a_barrier_is_not_warp_specialized(
    fn: object, pinned: bool
) -> None:
    # Warp specialization would split the loop's barrier per partition: a
    # saved config warp-specializing the inner loop loads with that entry
    # None.  (A CPU binding offers warp specialization as a B200 would.)
    with patch("helion.language.loops._supports_warp_specialize", return_value=True):
        spec = _bind(fn).config_spec
    config = {**spec.default_config().config, "range_warp_specializes": [None, True]}
    normalized = spec.normalized_config(config)["range_warp_specializes"]
    assert normalized == [None, None if pinned else True]


@skipUnlessTritonBarriers
def test_a_barrier_drains_tma_stores_after_writes_alone() -> None:
    # bar.sync completes other threads' loads, but not a TMA store: after
    # reads alone no drain comes first, after a write (and before a release)
    # it does.  A store each iteration repeats from the same threads drains
    # its earlier copy if it goes through TMA, and takes no barrier.
    with patch(
        "helion._compiler.device_function._selects_tma_access", return_value=True
    ):
        reads = _code(_overwrites_what_it_read)
        writes = [_code(_reads_what_it_overwrote), _code(_releases_into_what_it_read)]
    assert "async_store_drain" not in reads, reads
    for code in writes:
        assert code.index("async_store_drain") < code.index(_BARRIER), code
    tma = _tma_code(_stores_its_rows_each_iteration, ["pointer", "tensor_descriptor"])
    assert _BARRIER not in tma, tma
    assert tma.index("async_store_drain") < tma.index("x_desc.store"), tma
    pointer = _tma_code(_stores_its_rows_each_iteration, ["pointer", "pointer"])
    assert "async_store_drain" not in pointer, pointer
    counted = _tma_code(
        _stores_its_tile_while_counting, ["pointer", "pointer", "tensor_descriptor"]
    )
    assert counted.index("async_store_drain") < counted.index("x_desc.store"), counted


@skipUnlessTritonBarriers
def test_a_store_restoring_itself_in_a_warp_specialized_loop_skips_tma() -> None:
    # Its earlier copy would need a drain, which cannot reach a
    # warp-specialized worker's bulk group: the store goes through pointers
    # rather than refusing a config that picks TMA for it, as saved B200
    # configs do.  (A CPU binding offers warp specialization as a B200 would.)
    with patch("helion.language.loops._supports_warp_specialize", return_value=True):
        code = _tma_code(
            _stores_its_rows_each_iteration,
            ["pointer", "tensor_descriptor"],
            range_warp_specializes=[None, True],
        )
    assert "warp_specialize=True" in code, code
    assert "async_store_drain" not in code, code
    assert "x_desc.store" not in code, code
    assert "tl.store(x + " in code, code


@skipUnlessTritonBarriers
def test_a_run_through_a_descriptor_stores_its_whole_box() -> None:
    # A descriptor's box stores every lane of the loop's partial second tile
    # (rows 32 to 63, no tile mask): the read of rows 48 to 63 after the loop
    # drains the store and waits for it.
    bound = _bind(_stores_a_run_past_its_loop, (torch.randn(4, 64),) * 2)
    default = bound.config_spec.default_config()
    with (
        patch(
            "helion._compiler.device_function._selects_tma_access", return_value=True
        ),
        patch(
            "helion._compiler.indexing_strategy."
            "TensorDescriptorIndexingStrategy.is_supported",
            return_value=True,
        ),
        cpu_render_target(),
    ):
        code = bound.to_code(
            helion.Config(
                **{
                    **default.config,
                    "indexing": ["tensor_descriptor"] * len(default.indexing),
                }
            )
        )
    store = code.index("x_desc.store")
    assert store < code.index("async_store_drain", store), code
    assert store < code.index(_BARRIER, store), code


@skipUnlessTritonBarriers
def test_a_barrier_fence_covers_what_it_orders() -> None:
    # The fence orders reads of the access's tensor (``x``), of what the
    # barrier flushes (``out``) and of what it completes that the kernel
    # writes (``y``), not ``z``: a ring partition reading none drops it.
    bound = _bind(_reads_three_then_overwrites_two)
    device_ir = bound.host_function.device_ir
    graphs = [info.copy() for info in device_ir.graphs]
    host = bound.host_function
    with bound.env as env, host:
        mark_intra_loop_raw_barriers(graphs, device_ir.root_ids, env.backend)
    (marked,) = (
        node
        for info in graphs
        for node in info.graph.nodes
        if node.meta.get(INTRA_LOOP_RAW_BARRIER_META)
    )
    fakes = {origin.host_str(): fake for fake, origin in host.tensor_to_origin.items()}
    roles = {"barrier_fence": SyncRole("wait")}
    function = SimpleNamespace(
        cta_barrier=lambda: [ast.parse("barrier_fence = 0").body[0]],
        cta_read_barrier=lambda: [ast.parse("barrier_fence = 0").body[0]],
        sync_roles=roles,
        sync_names=lambda *kinds: {n for n, r in roles.items() if r.kind in kinds},
    )
    state = SimpleNamespace(
        fx_node=marked, device_function=function, add_statement=lambda _: None
    )
    with bound.env, host:
        emit_intra_loop_raw_barrier(state, fakes["x"])  # pyrefly: ignore
        assert roles["barrier_fence"].covers == {
            _allocation(fakes[name]) for name in ("x", "y", "out")
        }


def _stores_its_coordinate(
    x: torch.Tensor, table: torch.Tensor, i: torch.Tensor
) -> torch.Tensor:
    (n,) = x.size()
    out = torch.empty_like(x)
    for tile in hl.tile(n, block_size=16):
        i[()] = 3
        # Its subscript loads ``i``, which another thread stored.
        table[i, tile] = x[tile]
        out[tile] = x[tile] * i[()]
    return out


@skipUnlessTritonBarriers
@pytest.mark.parametrize("reads", [True, False])
def test_a_coordinate_waits_where_its_ops_codegen_places_barriers(
    reads: bool,
) -> None:
    # A store's subscript loads the rank-zero ``i`` another thread stored
    # (``memory_effects``): the store takes the barrier where its codegen
    # places one (``intra_loop_barriers_order_reads``, as Triton's); else
    # (CuTe's) the hazard stays pending and the load of ``i`` takes it.
    bound = _bind(
        _stores_its_coordinate,
        (torch.randn(256), torch.randn(8, 256), torch.tensor(1)),
    )
    device_ir = bound.host_function.device_ir
    graphs = [info.copy() for info in device_ir.graphs]
    with bound.env as env, bound.host_function:
        backend = type(env.backend)
        with patch.object(backend, "intra_loop_barriers_order_reads", reads):
            mark_intra_loop_raw_barriers(graphs, device_ir.root_ids, env.backend)
    marked = [
        (node.target.__name__, node.args[0].name)
        for info in graphs
        for node in info.graph.nodes
        if node.meta.get(INTRA_LOOP_RAW_BARRIER_META)
    ]
    assert marked == ([("store", "table")] if reads else [("load", "i")])


@skipIfRefEager("ref mode builds no device IR to walk")
def test_the_walk_runs_outside_a_compile() -> None:
    # A seed heuristic walks the device IR with no host function (packed
    # MXFP8's ``without_cross_thread_sync``): a rank-zero subscript entry
    # counts as a coordinate there too, and nothing else needs the host.
    bound = _bind(
        _stores_its_coordinate,
        (torch.randn(256), torch.randn(8, 256), torch.tensor(1)),
    )
    device_ir = bound.host_function.device_ir
    root = device_ir.root_ids[0]
    with bound.env, bound.host_function:
        inside = list(graph_accesses(device_ir.graphs, root).accesses)
    with bound.env:
        outside = list(graph_accesses(device_ir.graphs, root).accesses)
    assert outside == inside
    assert any(access.reach == "coordinate" for access in inside)


def test_the_walk_meets_pending_accesses_in_issue_order() -> None:
    # The walk compares a node's accesses with the pending ones in the order
    # they were issued.  In a set's order, the nodes' and storages'
    # addresses, which vary from run to run, the short-circuiting comparison
    # queried a run-dependent subset of the pairs; a query that reads a
    # specialized stride guards it, which can specialize a size it is
    # computed from (a contiguous view's), so the generated code varied.
    graph = torch.fx.Graph()
    nodes = [graph.placeholder(f"n{i}") for i in range(8)]
    pending, accesses = _Pending(), _Pending()
    for node in reversed(nodes[:4]):
        pending.add(node, "write", [7])
    for node in nodes[4:]:
        accesses.add(node, "read", [7, 3])
    met = []

    def meets(earlier: _Access, later: _Access, **kwargs: object) -> bool:
        met.append((earlier.node, later.node, later.storage))
        return False

    with patch("helion._compiler.loop_dependency_checker._meets", meets):
        proofs = cast("_Proofs", None)
        assert not pending.conflicts(accesses, reads=True, proofs=proofs)
    assert met == [
        (earlier, later, storage)
        for later in nodes[4:]
        for storage in (7, 3)
        for earlier in reversed(nodes[:4])
    ]
    issued = accesses.without(pending)
    assert [(a.node, a.storage) for a in issued.accesses] == [
        (node, storage) for node in nodes[4:] for storage in (7, 3)
    ]


@skipUnlessTritonBarriers
@pytest.mark.cuda
def test_a_write_after_a_read_runs_correctly_across_warps() -> None:
    # Each warp reads half a row other warps overwrite with zeros.
    kernel = helion.kernel(
        _overwrites_what_it_read, config=helion.Config(block_sizes=[1], num_warps=8)
    )
    x = torch.randn(4096, 128, device=DEVICE)
    torch.testing.assert_close(kernel(x.clone()), x[:, 64:])


@skipUnlessTritonBarriers
@pytest.mark.cuda
def test_a_store_over_another_threads_store_runs_correctly_across_warps() -> None:
    # Each warp stores twos over ones other warps stored.
    kernel = helion.kernel(
        _restores_part_of_what_it_stored,
        config=helion.Config(block_sizes=[1], num_warps=8),
    )
    x = kernel(torch.empty(4096, 128, device=DEVICE))
    expected = torch.ones_like(x)
    expected[:, 64:] = 2.0
    torch.testing.assert_close(x, expected)
