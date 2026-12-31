"""Consumers of ``hl.split`` view coordinates under CuTe.

A split view of ``x[tile, :]`` and the split's results have no block of their
own: every thread of the source block holds the element at a sub-coordinate
of its lane.  Ops that address such a dim by that sub-coordinate read the
right element; any other op would read the element its block coordinate
names (a bias loaded as ``bias[tile, :]``, a reduction over the split dim, a
reshape that interleaves the halves), so it is refused.  The kernels below
cover both sides.
"""

from __future__ import annotations

import unittest

import torch

import helion
from helion import exc
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import onlyBackends
from helion._testing import split_view_layout_kernels as layout_kernels
from helion._testing import split_view_store_kernels
import helion.language as hl


@helion.kernel(static_shapes=True)
def bias_after_split(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_empty([n, h])
    for tile in hl.tile(n):
        a, b = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        out[tile, :] = a * bias[tile, :] + b
    return out


@helion.kernel(static_shapes=True)
def amax_after_split(x: torch.Tensor) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_empty([n, h])
    for tile in hl.tile(n):
        a, b = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        gated = torch.sigmoid(a) * b
        out[tile, :] = gated - gated.amax(-1, keepdim=True)
    return out


@helion.kernel(static_shapes=True)
def cumsum_after_split(x: torch.Tensor) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_empty([n, h])
    for tile in hl.tile(n):
        a, _ = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        out[tile, :] = torch.cumsum(a, -1)
    return out


@helion.kernel(static_shapes=True)
def interleaving_reshape(x: torch.Tensor) -> torch.Tensor:
    """``join`` reshaped without the permute back: the halves interleave."""
    n, d = x.shape
    h = d // 2
    out = torch.empty_like(x)
    for tile in hl.tile(n):
        a, b = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        out[tile, :] = hl.join(b, a).reshape([tile, d])
    return out


@helion.kernel(static_shapes=True)
def interleaving_stack(x: torch.Tensor) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = torch.empty_like(x)
    for tile in hl.tile(n):
        a, b = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        out[tile, :] = torch.stack((b, a), dim=-1).reshape([tile, d])
    return out


@helion.kernel(static_shapes=True)
def partial_slice_store(x: torch.Tensor) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = torch.zeros_like(x)
    for tile in hl.tile(n):
        _, b = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        out[tile, 0:h] = b
    return out


@helion.kernel(static_shapes=True)
def masked_store_after_split(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([n, h])
    for tile in hl.tile(n):
        a, b = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        hl.store(out, [tile, slice(None)], a + b, extra_mask=m[tile, :] > 0)
    return out


@helion.kernel(static_shapes=True)
def masked_load_after_split(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([n, h])
    for tile in hl.tile(n):
        a, b = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        out[tile, :] = hl.load(y, [tile, slice(None)], extra_mask=a > 0) + b
    return out


@helion.kernel(static_shapes=True)
def self_masked_store_after_split(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([n, h])
    hi = x.new_empty([n, h])
    for tile in hl.tile(n):
        a, b = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        hi[tile, :] = b
        hl.store(out, [tile, slice(None)], a * b, extra_mask=a > 0)
    return out, hi


@helion.kernel(static_shapes=True)
def half_changed_in_a_loop(x: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_empty([n, h])
    for tile in hl.tile(n):
        a, b = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        if flags[tile][:, None] > 0:
            b = b + 1
        for _ in range(2):
            a = a * 2 + b
        out[tile, :] = a
    return out


@helion.kernel(static_shapes=True)
def split_into_loop(x: torch.Tensor) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_empty([n, h])
    for tile in hl.tile(n):
        a, b = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        acc = hl.zeros([tile, h])
        for _ in hl.tile(2, block_size=1):
            acc = acc + a * b
        out[tile, :] = acc
    return out


@helion.kernel(static_shapes=True)
def broadcast_after_split(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_empty([n, h, w.size(0)])
    for tile in hl.tile(n):
        a, b = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        out[tile, :, :] = (a + b)[:, :, None] * w[None, None, :]
    return out


@helion.kernel(static_shapes=True)
def row_scale_after_split(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    lo = x.new_empty([n, h])
    hi = x.new_empty([n, h])
    for tile in hl.tile(n):
        a, b = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        lo[tile, :] = torch.where(a > 0, a * scale[tile, None], b)
        hi[tile, :] = torch.sigmoid(a) * b
    return lo, hi


@helion.kernel(static_shapes=True)
def halves_used_in_a_branch(
    x: torch.Tensor, bias: torch.Tensor, flags: torch.Tensor
) -> torch.Tensor:
    """Both arms assign ``a`` and ``_``, which nothing reads behind the branch."""
    n, d = x.shape
    h = d // 2
    out = x.new_empty([n, h])
    for tile in hl.tile(n):
        if flags[tile.begin] > 0:
            a, _ = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
            out[tile, :] = a
        else:
            a = bias[tile, :]
            _ = a * 2
            out[tile, :] = a + _
    return out


@helion.kernel(static_shapes=True)
def products_of_halves_added(x: torch.Tensor) -> torch.Tensor:
    """``total`` has the coordinate of a half from the start."""
    n, d = x.shape
    out = x.new_empty([d // 2])
    for tile in hl.tile(d):
        half = tile.block_size // 2
        total = hl.zeros([half])
        for row in hl.grid(n):
            left, right = hl.split(x[row, tile].reshape([half, 2]))
            total = total + left * right
        out[tile.begin // 2 + hl.arange(half)] = total
    return out


# One element per thread along the split dim, and two synthetic lanes.
_WIDTHS = (16, 64)


@onlyBackends(["cute"])
class TestCuteSplitViewConsumers(TestCase):
    def _refused(self, kernel: object, args: tuple[object, ...], message: str) -> None:
        with self.assertRaisesRegex(exc.BackendUnsupported, message):
            code_and_output(kernel, args, block_sizes=[32])

    def test_halves_in_loops_and_branches(self) -> None:
        # ``test_cute_split_view_merges.py`` has what they give back.
        x = torch.arange(64.0 * 16, device=DEVICE).view(64, 16)
        bias = torch.arange(64.0 * 8, device=DEVICE).view(64, 8) + 2000
        flags = (torch.arange(64, device=DEVICE) // 32).float()
        rows = x[:4]
        for kernel, args, expected in (
            (
                halves_used_in_a_branch,
                (x, bias, flags),
                torch.cat([bias[:32] * 3, x[32:, :8]]),
            ),
            (products_of_halves_added, (rows,), (rows[:, ::2] * rows[:, 1::2]).sum(0)),
            (split_into_loop, (x,), x[:, :8] * x[:, 8:] * 2),
        ):
            with self.subTest(kernel=kernel.fn.__name__):
                _code, out = code_and_output(kernel, args, block_sizes=[8])
                torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_a_half_that_a_loop_and_a_branch_change(self) -> None:
        flags = torch.arange(32, device=DEVICE) % 2
        for d in _WIDTHS:
            with self.subTest(d=d):
                x = torch.arange(32.0 * d, device=DEVICE).view(32, d)
                low, high = x.chunk(2, dim=1)
                _code, out = code_and_output(
                    half_changed_in_a_loop, (x, flags), block_sizes=[32]
                )
                expected = low * 4 + (high + flags[:, None]) * 3
                torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_view_beside_another_lane_under_thread_layouts(self) -> None:
        # The view's dim rides the lane of the block of ``x``'s columns.  A
        # block that indexes the same thread axis beside it (the planes'
        # ``:`` with the same explicit thread count, or at the default
        # config beside a sum of the row) is refused unless every thread
        # has every coordinate; the other layouts are right.
        k = layout_kernels
        x, narrow = k.inputs(DEVICE, 65)
        half = k.halves(x)
        pairs = x[:, 1::2].expand(4, 65, 8)
        two = {"num_threads": [2] * 4, "cute_vector_widths": [1] * 4}
        for kernel, args, expected, config in (
            (k.planes_of_halves, (x,), half.expand(4, 65, 8), {}),
            (k.planes_of_halves, (x,), half.expand(4, 65, 8), {"num_threads": [8] * 4}),
            # Two threads each walk every pair: the shared axis stays.  So
            # it does for the quads on two threads of vector width 2.
            (k.planes_of_pairs, (x,), pairs, two),
            (
                k.planes_of_quads,
                (x,),
                x[:, 3::4].expand(6, 65, 4),
                {"num_threads": [2] * 4, "cute_vector_widths": [2] * 4},
            ),
            # Two views of two blocks on one axis of four threads, which
            # have every pair of their coordinates between them.
            (
                k.pairs_beside_halves,
                (x, narrow),
                x[:, 1::2, None] + narrow[:, None, 2:],
                {"num_threads": [4] * 5, "cute_vector_widths": [1] * 5},
            ),
            (
                k.halves_beside_a_row,
                (x, narrow),
                half[:, :, None] + narrow[:, None, :],
                {},
            ),
        ):
            with self.subTest(kernel=kernel.fn.__name__, config=config):
                _code, result = code_and_output(
                    kernel, args, block_sizes=[32], **config
                )
                torch.testing.assert_close(result, expected, rtol=0, atol=0)
        lane = "meets the lane of block"
        with self.assertRaisesRegex(exc.BackendUnsupported, lane):
            code_and_output(k.planes_of_halves, (x,), block_sizes=[32], **two)
        # The sum owns a thread axis at the default config; with one thread
        # for it the kernel compiles.
        self._refused(k.planes_of_scaled_halves, (x,), lane)
        _code, result = code_and_output(
            k.planes_of_scaled_halves,
            (x,),
            block_sizes=[32],
            num_threads=[1, 1, 4, 8],
        )
        scaled = half * x.sum(-1)[:, None]
        torch.testing.assert_close(
            result, scaled.expand(4, 65, 8), rtol=1e-5, atol=1e-5
        )
        # Without the planes the store's own ``:`` indexes the sum's axis,
        # and the address does not read its lane.
        _code, result = code_and_output(k.scaled_halves, (x,), block_sizes=[32])
        torch.testing.assert_close(result, scaled, rtol=1e-5, atol=1e-5)

    def test_operand_on_another_lane_refused(self) -> None:
        # ``bias[tile, :]`` is distributed by its own full-slice block; the
        # thread holding ``a[c]`` holds ``bias`` at another position.
        for d in _WIDTHS:
            with self.subTest(d=d):
                x = torch.randn([65, d], device=DEVICE)
                bias = torch.randn([65, d // 2], device=DEVICE)
                self._refused(
                    bias_after_split, (x, bias), "with different lane coordinates"
                )

    def test_reduction_and_scan_refused(self) -> None:
        for d in _WIDTHS:
            x = torch.randn([65, d], device=DEVICE)
            for kernel, message in (
                (amax_after_split, "operand masking of a reduction"),
                (cumsum_after_split, "_associative_scan reads"),
            ):
                with self.subTest(d=d, kernel=kernel.fn.__name__):
                    self._refused(kernel, (x,), message)

    def test_interleaving_views_refused(self) -> None:
        for d in _WIDTHS:
            x = torch.randn([65, d], device=DEVICE)
            for kernel, message in (
                (interleaving_reshape, "dims whose lanes are not its coordinates"),
                (interleaving_stack, "aten.stack.default reads"),
            ):
                with self.subTest(d=d, kernel=kernel.fn.__name__):
                    self._refused(kernel, (x,), message)

    def test_partial_slice_store_refused(self) -> None:
        x = torch.randn([65, 64], device=DEVICE)
        self._refused(partial_slice_store, (x,), "through a slice other than ':'")

    def test_mask_on_another_lane_refused(self) -> None:
        # The store is re-addressed by the value's split coordinate while
        # ``m[tile, :]`` is held at its own block's lane; the mask of a load
        # of ``y[tile, :]`` likewise.
        for d in _WIDTHS:
            with self.subTest(d=d):
                x = torch.randn([65, d], device=DEVICE)
                other = torch.randn([65, d // 2], device=DEVICE)
                self._refused(
                    masked_store_after_split,
                    (x, other),
                    "with different lane coordinates",
                )
                self._refused(
                    masked_load_after_split,
                    (x, other),
                    "with different lane coordinates",
                )

    def test_mask_from_the_split_value(self) -> None:
        for d in _WIDTHS:
            with self.subTest(d=d):
                x = torch.randn([65, d], device=DEVICE)
                _code, (result, hi) = code_and_output(
                    self_masked_store_after_split, (x,), block_sizes=[32]
                )
                a, b = x.chunk(2, dim=-1)
                torch.testing.assert_close(
                    result, torch.where(a > 0, a * b, torch.zeros_like(a))
                )
                torch.testing.assert_close(hi, b)

    def test_store_beside_a_tensor_index(self) -> None:
        # Only a store through tiles, ints and ``:`` is re-addressed by the
        # view's coordinate.  Beside a tensor index a view dim on ``:`` is
        # refused (``test_cute_split_view_stores.py``); a dim of one element
        # that ``expand`` broadcasts is no view dim and is stored.
        cols = torch.randperm(65, device=DEVICE)
        x = torch.randn([65, 16], device=DEVICE)
        narrow = torch.randn([65, 2], device=DEVICE)
        _code, result = code_and_output(
            split_view_store_kernels.pairs_expanded_through_tile_index,
            (narrow, cols),
            block_sizes=[32],
        )
        expected = torch.zeros([65, 8], device=DEVICE)
        expected[cols] = narrow[:, 1:].expand(65, 8)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        _code, result = code_and_output(
            split_view_store_kernels.behind_int, (x,), block_sizes=[32]
        )
        torch.testing.assert_close(result[3], x[:, 8:], rtol=0, atol=0)
        self.assertEqual(int(result[:3].count_nonzero()), 0)

    def test_one_element_view_dim_broadcast(self) -> None:
        # A view dim of one element that ``expand``, an element-wise op or
        # ``torch.where`` widens keeps no coordinate: the store addresses the
        # ``:`` by its own lanes, not all of it at 0.
        x = torch.randn([64, 2], device=DEVICE)
        wide = torch.randn([64, 8], device=DEVICE)
        w = torch.randn([8], device=DEVICE)
        _code, result = code_and_output(
            split_view_store_kernels.pair_column_widened,
            (x, wide, w),
            block_sizes=[32],
        )
        expected = split_view_store_kernels.pair_column_widened_reference(x, wide, w)
        for got, want in zip(result, expected, strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)

    def test_store_of_fewer_dims_than_its_subscript(self) -> None:
        # ``hl.store`` broadcasts the view over the leading dims; its own
        # are the trailing ones, re-addressed by the view's coordinate.
        x = torch.randn([64, 16], device=DEVICE)
        _code, (planes, plain) = code_and_output(
            split_view_store_kernels.over_leading_dims, (x,), block_sizes=[32]
        )
        torch.testing.assert_close(planes, x[:, 8:].expand(4, 64, 8), rtol=0, atol=0)
        torch.testing.assert_close(plain, x[:, 8:], rtol=0, atol=0)

    def test_broadcast_keeps_view_coordinates(self) -> None:
        # The broadcasting product keeps the split dim's coordinates, which
        # the store re-addresses.
        w = torch.randn([8], device=DEVICE)
        for d in _WIDTHS:
            with self.subTest(d=d):
                x = torch.randn([65, d], device=DEVICE)
                _code, result = code_and_output(
                    broadcast_after_split, (x, w), block_sizes=[32]
                )
                a, b = x.chunk(2, dim=-1)
                torch.testing.assert_close(result, (a + b)[:, :, None] * w)

    def test_row_scale_and_where(self) -> None:
        for d in _WIDTHS:
            with self.subTest(d=d):
                x = torch.randn([65, d], device=DEVICE)
                scale = torch.randn([65], device=DEVICE)
                _code, (lo, hi) = code_and_output(
                    row_scale_after_split, (x, scale), block_sizes=[32]
                )
                a, b = x.chunk(2, dim=-1)
                torch.testing.assert_close(
                    lo, torch.where(a > 0, a * scale[:, None], b)
                )
                torch.testing.assert_close(hi, torch.sigmoid(a) * b)


if __name__ == "__main__":
    unittest.main()
