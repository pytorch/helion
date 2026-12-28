"""Which stores of a loop the program orders (``cute/store_order.py``)."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.cute.store_order import unordered_stores
from helion._compiler.device_ir import ForLoopGraphInfo
from helion._compiler.device_ir import ReductionLoopGraphInfo
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = pytest.mark.cpu_only

_KERNEL = {"backend": "cute", "static_shapes": True, "autotune_effort": "none"}


@helion.kernel(**_KERNEL)
def _an_element_each(x, p, v, m):
    # Two elements of ``j`` can be in one tile, which stores them in no order.
    for c in hl.tile(64):
        for j in hl.tile(8):
            hl.store(x, [p[j, c]], v[j, c] * 2, extra_mask=m[j, c] > 0)


@helion.kernel(**_KERNEL)
def _jagged_rows(x, p, v, m):
    for c in hl.tile(64):
        for j in hl.tile(8):
            x[p[0, c][None, :] + j.index[:, None]] = v[j, c]


@helion.kernel(**_KERNEL)
def _a_sum_of_each_element(x, p, v, m):
    for c in hl.tile(64):
        for j in hl.tile(8):
            total = v[j, :].sum(-1)
            x[p[j, c]] = total[:, None].expand(j, c)


@helion.kernel(**_KERNEL)
def _an_element_each_after_a_loop(x, p, v, m):
    for c in hl.tile(64):
        for j in hl.tile(8):
            acc = hl.zeros([j, c])
            for k in hl.tile(8):
                acc = acc + v[k, c].sum(0)[None, :]
            x[p[j, c]] = acc


@helion.kernel(**_KERNEL)
def _an_element_each_through_views(x, p, v, m):
    for c in hl.grid(64):
        for j in hl.tile(8):
            x[p[j, c][None, :].squeeze(0)] = v[j, c]


@helion.kernel(**_KERNEL)
def _the_same_in_each_iteration(x, p, v, m):
    for c in hl.tile(64):
        for _j in hl.tile(8, block_size=1):
            x[p[0, c]] = v[0, c]


@helion.kernel(**_KERNEL)
def _one_number(x, p, v, m):
    for c in hl.tile(64):
        for j in hl.grid(8):
            x[p[j, c]] = 1.0
            x[p[0, c] + j] = 1.0


@helion.kernel(**_KERNEL)
def _an_index_read_as_a_tensor(x, p, v, m):
    for c in hl.tile(64):
        for j in hl.tile(8, block_size=2):
            place = hl.load(j.index, [slice(None), None])
            x[p[0, c][None, :] + 32 * place] = v[0, c][None, :].expand(j, c)


@helion.kernel(**_KERNEL)
def _tiles_of_a_set_size(x, p, v, m):
    for c in hl.tile(64):
        for j in hl.tile(8, block_size=2):
            x[p[j, c]] = v[j, c]


@helion.kernel(**_KERNEL)
def _the_begin_of_the_tile(x, p, v, m):
    for c in hl.tile(64):
        for j in hl.tile(8):
            x[p[j.begin, c]] = v[0, c]


@helion.kernel(**_KERNEL)
def _the_value_of_the_tile(x, p, v, m):
    for c in hl.tile(64):
        for j in hl.tile(8):
            x[p[j, c]] = v[j.end - 1, c][None, :].expand(j, c)


@helion.kernel(**_KERNEL)
def _the_largest_of_the_tile(x, p, v, m):
    for c in hl.tile(64):
        for j in hl.tile(8):
            x[p[0, c]] = v[j, c].amax(0)


@helion.kernel(**_KERNEL)
def _a_product_with_the_tile(x, p, v, m):
    # It sums over ``j``, although both of its dims are ``j``.
    for _c in hl.tile(64):
        for j in hl.tile(8):
            x[p[j, 0][:, None] + 8 * j.index[None, :]] = v[j, j] @ v[j, j]


@helion.kernel(**_KERNEL)
def _a_product_for_each_element(x, p, v, m):
    for c in hl.tile(8):
        for j in hl.tile(8):
            x[p[j, c]] = v[j, :] @ m[c, :].T


@helion.kernel(**_KERNEL)
def _the_last_element_of_the_tile(x, p, v, m):
    for c in hl.tile(64):
        for j in hl.tile(8):
            last = j.index[:, None] == j.end - 1
            hl.store(x, [p[j, c]], v[j, c], extra_mask=last)


@helion.kernel(**_KERNEL)
def _where_a_test_of_the_tile_holds(x, p, v, m):
    for c in hl.tile(64):
        for j in hl.tile(8):
            if p[j.begin, 0] > 0:
                x[p[0, c]] = v[0, c]


@helion.kernel(**_KERNEL)
def _what_the_loop_carries(x, p, v, m):
    for c in hl.tile(64):
        offset = hl.zeros([c], dtype=torch.int32)
        for _j in hl.tile(8):
            x[offset + p[0, c]] = v[0, c]
            offset = offset + 1


@helion.kernel(**_KERNEL)
def _what_the_loop_stores(x, p, v, m):
    for c in hl.tile(64):
        for _j in hl.tile(8):
            x[p[0, c]] = m[0, c]
            m[0, c] = m[0, c] + 1


@helion.kernel(**_KERNEL)
def _two_numbers(x, p, v, m):
    for c in hl.tile(64):
        for j in hl.grid(8):
            x[p[j, c]] = 1.0
            x[p[0, c] + j] = 2.0


@helion.kernel(**_KERNEL)
def _what_an_inner_loop_makes_of_the_tile(x, p, v, m):
    for c in hl.tile(64):
        for j in hl.tile(8):
            acc = hl.zeros([c])
            for k in hl.tile(j.begin, j.end):
                acc = acc + v[k, c].sum(0)
            x[p[0, c]] = acc


@helion.kernel(**_KERNEL)
def _the_size_of_the_tile(x, p, v, m):
    # The last tile has one element.
    for c in hl.tile(64):
        for j in hl.tile(7):
            x[p[0, c]] = hl.full([j, c], 1.0).sum(0)


@helion.kernel(**_KERNEL)
def _two_stores_in_an_inner_loop(x, p, v, m):
    # Whatever the size of the tiles is, the second store of an element comes
    # after the first one of the element before it.
    for c in hl.tile(64):
        for j in hl.tile(8):
            for _i in hl.grid(2):
                x[p[j, c]] = v[j, c]
                x[p[j, c] + 1] = v[j, c] + 1


@helion.kernel(**_KERNEL)
def _an_element_each_in_a_while_loop(x, p, v, m):
    for c in hl.tile(64):
        for j in hl.tile(8):
            step = p[0, c.begin] * 0
            while step < p[0, c.begin]:
                x[p[j, c] + step] = v[j, c]
                step = step + 1


@helion.kernel(**_KERNEL)
def _an_element_each_beside_a_value_of_the_tile(x, p, v, m):
    # The branch makes a value of the tile, too, which the store does not read.
    for c in hl.tile(64):
        for j in hl.tile(8):
            address = p[j, c]
            largest = v[0, c]
            if p[0, 0] > 0:
                address = address + 1
                largest = v[j, c].amax(0)
            x[address] = v[j, c]
            m[7, c] = largest


def _unordered(kernel: object) -> bool:
    """Whether the loop around the store to ``x`` leaves its stores without an order."""
    args = (
        torch.empty(256),
        torch.empty(8, 64, dtype=torch.int32),
        torch.empty(8, 64),
        torch.empty(8, 64),
    )
    bound = cpu_bind(kernel, args)
    with bound.env, bound.host_function:
        graphs = bound.host_function.device_ir.graphs
        (loop, *_inner) = (
            info
            for info in reversed(graphs)
            if isinstance(info, ForLoopGraphInfo)
            and not isinstance(info, ReductionLoopGraphInfo)
            and info.block_ids
        )
        (target, *_others) = (
            node.args[0].meta["val"]
            for info in graphs
            for node in info.graph.nodes
            if node.target is hl.store and node.args[0].args == ("x",)
        )
        found = unordered_stores(loop, graphs, loop.block_ids)
    return target.untyped_storage()._cdata in found


# Each keeps the element through another operation (a load, a sum, a reduction or a
# product of another dim, an inner loop, views, a branch), or needs no order for
# another reason: its iterations are equal, or they write one number.
@pytest.mark.parametrize(
    "kernel",
    [
        _an_element_each,
        _jagged_rows,
        _a_sum_of_each_element,
        _a_product_for_each_element,
        _an_element_each_after_a_loop,
        _an_element_each_through_views,
        _an_element_each_beside_a_value_of_the_tile,
        _the_same_in_each_iteration,
        _one_number,
    ],
    ids=lambda kernel: kernel.name,
)
def test_stores_that_the_program_does_not_order(kernel: object) -> None:
    assert _unordered(kernel)


# Each has another reason: the size of the tiles (also for an index that is read
# as a tensor), or what depends on the tile
# (the address, the value, a reduction, a mask, a branch, a carried value, memory
# that the loop stores to, two numbers, an inner loop over the tile, how many
# elements it has), or the order that a loop inside gives.
@pytest.mark.parametrize(
    "kernel",
    [
        _tiles_of_a_set_size,
        _an_index_read_as_a_tensor,
        _the_begin_of_the_tile,
        _the_value_of_the_tile,
        _the_largest_of_the_tile,
        _a_product_with_the_tile,
        _the_last_element_of_the_tile,
        _where_a_test_of_the_tile_holds,
        _what_the_loop_carries,
        _what_the_loop_stores,
        _two_numbers,
        _what_an_inner_loop_makes_of_the_tile,
        _the_size_of_the_tile,
        _two_stores_in_an_inner_loop,
        _an_element_each_in_a_while_loop,
    ],
    ids=lambda kernel: kernel.name,
)
def test_stores_that_the_program_orders(kernel: object) -> None:
    assert not _unordered(kernel)
