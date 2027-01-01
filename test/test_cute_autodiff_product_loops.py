"""Which K loops the backward of a product may cut into other tiles than the forward has
(``helion.experimental.autodiff._keep_product_slices_apart``)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.device_ir import ForLoopGraphInfo
from helion._testing.cute_codegen import cpu_bind
from helion.experimental.autodiff import _keep_product_slices_apart
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only
pytest.importorskip("cutlass")


def _baddbmm(a, b, out):
    for i, m, n in hl.tile(out.shape):
        acc = hl.zeros([i, m, n], dtype=torch.float32)
        for k in hl.tile(a.size(2)):
            acc = torch.baddbmm(acc, a[i, m, k], b[i, k, n])
        out[i, m, n] = acc
    return out


def _cast_and_transposed(a, b, out):
    for i, m, n in hl.tile(out.shape):
        acc = hl.zeros([i, m, n], dtype=torch.float32)
        for k in hl.tile(a.size(2)):
            left = a[i, m, k].to(torch.float16)
            right = b[i, k, n].to(torch.float16).transpose(1, 2)
            acc = acc + (left @ right.transpose(1, 2)).to(torch.float32)
        out[i, m, n] = acc
    return out


def _dot(a, b, out):
    for i, m, n in hl.tile(out.shape):
        acc = hl.zeros([i, m, n], dtype=torch.float32)
        for k in hl.tile(a.size(2)):
            acc = hl.dot(a[i, m, k], b[i, k, n], acc=acc)
        out[i, m, n] = acc
    return out


def _computed_matrix(a, b, out):
    for i, m, n in hl.tile(out.shape):
        acc = hl.zeros([i, m, n], dtype=torch.float32)
        for k in hl.tile(a.size(2)):
            acc = torch.baddbmm(acc, a[i, m, k], b[i, k, n] + 1)
        out[i, m, n] = acc
    return out


def _doubled_sum(a, b, out):
    for i, m, n in hl.tile(out.shape):
        acc = hl.zeros([i, m, n], dtype=torch.float32)
        for k in hl.tile(a.size(2)):
            acc = torch.baddbmm(2 * acc, a[i, m, k], b[i, k, n])
        out[i, m, n] = acc
    return out


def _times_the_tile(a, b, out):
    for i, m, n in hl.tile(out.shape):
        acc = hl.zeros([i, m, n], dtype=torch.float32)
        for k in hl.tile(a.size(2)):
            acc = acc + (a[i, m, k] @ b[i, k, n]) * k.block_size
        out[i, m, n] = acc
    return out


def _times_the_place(a, b, out):
    for i, m, n in hl.tile(out.shape):
        acc = hl.zeros([i, m, n], dtype=torch.float32)
        for k in hl.tile(a.size(2)):
            acc = torch.baddbmm(acc, a[i, m, k] * k.begin, b[i, k, n])
        out[i, m, n] = acc
    return out


def _relu_of_each_product(a, b, out):
    for i, m, n in hl.tile(out.shape):
        acc = hl.zeros([i, m, n], dtype=torch.float32)
        for k in hl.tile(a.size(2)):
            acc = acc + torch.relu(a[i, m, k] @ b[i, k, n])
        out[i, m, n] = acc
    return out


def _last_product(a, b, out):
    for i, m, n in hl.tile(out.shape):
        acc = hl.zeros([i, m, n], dtype=torch.float32)
        for k in hl.tile(a.size(2)):
            acc = a[i, m, k] @ b[i, k, n]
        out[i, m, n] = acc
    return out


def _last_product_and_a_bias(a, b, out):
    for i, m, n in hl.tile(out.shape):
        bias = hl.zeros([i, m, n], dtype=torch.float32)
        acc = hl.zeros([i, m, n], dtype=torch.float32)
        for k in hl.tile(a.size(2)):
            acc = torch.baddbmm(bias, a[i, m, k], b[i, k, n])
        out[i, m, n] = acc
    return out


def _last_product_and_a_sum(a, b, out):
    # The second loop carries what the first one only reads.
    for i, m, n in hl.tile(out.shape):
        other = hl.zeros([i, m, n], dtype=torch.float32)
        acc = hl.zeros([i, m, n], dtype=torch.float32)
        for k in hl.tile(a.size(2)):
            acc = torch.baddbmm(other, a[i, m, k], b[i, k, n])
        for k2 in hl.tile(a.size(2), block_size=8):
            other = torch.baddbmm(other, a[i, m, k2], b[i, k2, n])
        out[i, m, n] = acc + other
    return out


def _truncated_sum(a, b, out):
    for i, m, n in hl.tile(out.shape):
        acc = hl.zeros([i, m, n], dtype=torch.float32)
        for k in hl.tile(a.size(2)):
            whole = acc.to(torch.int32).to(torch.float32)
            acc = torch.baddbmm(whole, a[i, m, k], b[i, k, n])
        out[i, m, n] = acc
    return out


def _plane_at_the_width(a, b, out):
    for m, n in hl.tile([out.size(1), out.size(2)]):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(2)):
            acc = torch.addmm(acc, a[k.block_size, m, k], b[0, k, n])
        out[0, m, n] = acc
    return out


def _sum_times_a_named_width(a, b, out):
    size = hl.register_block_size(16, 64)
    for i, m, n in hl.tile(out.shape):
        acc = hl.zeros([i, m, n], dtype=torch.float32)
        for k in hl.tile(a.size(2), block_size=size):
            acc = torch.baddbmm(acc, a[i, m, k], b[i, k, n])
        out[i, m, n] = acc * size
    return out


def _part_of_the_rows(a, b, out):
    for i, m, n in hl.tile([out.size(0), 32, out.size(2)]):
        acc = hl.zeros([i, m, n], dtype=torch.float32)
        for k in hl.tile(a.size(2)):
            acc = torch.baddbmm(acc, a[i, m, k], b[i, k, n])
        out[i, m, n] = acc
    return out


def _one_size_for_two_loops(a, b, out):
    size = hl.register_block_size(16, 64)
    for i, m, n in hl.tile(out.shape, block_size=[None, size, None]):
        acc = hl.zeros([i, m, n], dtype=torch.float32)
        for k in hl.tile(a.size(2), block_size=size):
            acc = torch.baddbmm(acc, a[i, m, k], b[i, k, n])
        out[i, m, n] = acc
    return out


def _bind(function: Callable[..., torch.Tensor], m: int, k: int, n: int) -> BoundKernel:
    a, b = torch.empty(80, m, k), torch.empty(80, k, n)
    kernel = helion.kernel(
        function, backend="cute", static_shapes=True, autotune_effort="none"
    )
    return cpu_bind(kernel, (a, b, torch.empty(80, m, n)))


def _loops(bound: BoundKernel) -> list[ForLoopGraphInfo]:
    assert bound.host_function is not None
    graphs = bound.host_function.device_ir.graphs
    return [info for info in graphs if isinstance(info, ForLoopGraphInfo)]


def _k_tile(bound: BoundKernel, tile: int) -> int:
    """The K tile of the backward if the forward has one of ``tile``."""
    assert bound.host_function is not None
    loop, *_ = _loops(bound)
    sizes = dict.fromkeys(bound.config_spec.block_sizes.valid_block_ids(), tile)
    before = dict(sizes)
    _keep_product_slices_apart(bound, bound.host_function.device_ir.graphs, sizes)
    (k,) = loop.block_ids
    assert {key: value for key, value in sizes.items() if key != k} == {
        key: value for key, value in before.items() if key != k
    }
    return sizes[k]


@pytest.mark.parametrize("function", [_baddbmm, _cast_and_transposed])
def test_a_sum_of_products_takes_k_tiles_of_another_size(
    function: Callable[..., torch.Tensor],
) -> None:
    # 16 rows, then 16 rows and 32 columns, and no dimension of the product.
    assert _k_tile(_bind(function, 16, 48, 64), 16) == 32
    assert _k_tile(_bind(function, 16, 48, 32), 16) == 64
    assert _k_tile(_bind(function, 48, 16, 64), 16) == 16


@pytest.mark.parametrize(
    "function",
    [
        _doubled_sum,
        _times_the_tile,
        _times_the_place,
        _relu_of_each_product,
        _last_product,
        _last_product_and_a_bias,
        _last_product_and_a_sum,
        _truncated_sum,
        _plane_at_the_width,
        _sum_times_a_named_width,
        # Other tiles would not change these two, but their backward has more to it (the
        # mask of a partial tile, the sum that ``hl.dot`` takes).
        _computed_matrix,
        _dot,
    ],
)
def test_a_loop_that_is_no_plain_sum_of_products_keeps_its_tiles(
    function: Callable[..., torch.Tensor],
) -> None:
    assert _k_tile(_bind(function, 16, 48, 64), 16) == 16


def test_the_dimensions_are_those_that_the_loops_cover() -> None:
    # 48 rows, of which the loop takes 32.
    assert _k_tile(_bind(_part_of_the_rows, 48, 64, 64), 48) == 48
    assert _k_tile(_bind(_part_of_the_rows, 48, 64, 64), 32) == 128


def test_a_size_that_two_loops_share_stays() -> None:
    assert _k_tile(_bind(_one_size_for_two_loops, 32, 64, 16), 32) == 32
