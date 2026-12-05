"""The thread axis a tile block's collective takes when the block is reduced
after its loop, beside threaded sibling loops and with no grid execution
plan (``reduction.exited_block_thread_axis``).  Binds CPU tensors only."""

from __future__ import annotations

import re
import unittest

import pytest
import torch

import helion
from helion import exc
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


@helion.kernel(backend="metal", static_shapes=True)
def sibling_maxima(
    x: torch.Tensor, y: torch.Tensor, both: hl.constexpr
) -> torch.Tensor:
    """Row maxima over two threaded sibling loops: the first's reduced after
    its loop and read by the second, or (``both``) both reduced after the
    second."""
    m, n = x.shape
    k = y.shape[1]
    out = torch.empty([m, k], dtype=torch.float32, device=x.device)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(k)
    for tile_m in hl.tile(m):
        a = hl.zeros([tile_m, block_n], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            a = torch.maximum(a, x[tile_m, tile_n])
        if both:
            b = hl.zeros([tile_m, block_k], dtype=torch.float32)
            for tile_k in hl.tile(k, block_size=block_k):
                b = torch.maximum(b, y[tile_m, tile_k])
            out[tile_m, 0] = a.amax(-1) + b.amax(-1)
        else:
            top = a.amax(-1)
            for tile_k in hl.tile(k, block_size=block_k):
                out[tile_m, tile_k] = y[tile_m, tile_k] - top[:, None]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def maxima_read_in_a_third_loop(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    """Two sibling loops' row maxima, the second reduced inside a third
    threaded loop."""
    m, n = x.shape
    k = y.shape[1]
    j = z.shape[1]
    out = torch.empty([m, j], dtype=torch.float32, device=x.device)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(k)
    block_j = hl.register_block_size(j)
    for tile_m in hl.tile(m):
        a = hl.zeros([tile_m, block_n], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            a = torch.maximum(a, x[tile_m, tile_n])
        top = a.amax(-1)
        b = hl.zeros([tile_m, block_k], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            b = torch.maximum(b, y[tile_m, tile_k])
        for tile_j in hl.tile(j, block_size=block_j):
            out[tile_m, tile_j] = z[tile_m, tile_j] + top[:, None] - b.amax(-1)[:, None]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def loops_at_two_depths(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A row sum carried over a loop, whose block a later loop also tiles
    nested inside another threaded loop, on another axis."""
    m, n = x.shape
    k = y.shape[1]
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    grid = torch.empty([m, k, n], dtype=torch.float32, device=x.device)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(k)
    for tile_m in hl.tile(m):
        a = hl.zeros([tile_m, block_n], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            a = a + x[tile_m, tile_n]
        for tile_k in hl.tile(k, block_size=block_k):
            for tile_n in hl.tile(n, block_size=block_n):
                grid[tile_m, tile_k, tile_n] = (
                    y[tile_m, tile_k][:, :, None] + x[tile_m, tile_n][:, None, :]
                )
        out[tile_m] = a.sum(-1)
    return out, grid


@helion.kernel(backend="metal", static_shapes=True)
def exited_operands(
    x: torch.Tensor, y: torch.Tensor, mode: hl.constexpr
) -> torch.Tensor:
    """An operand over the exited ``block_n`` and a block on the same thread
    axis, reduced over ``block_n`` with the sibling loop running
    (``"with_active"``), over the running sibling's block first
    (``"active_first"``), or after both loops (``"both_exited"``); or an
    argmax over ``block_n`` after its loop, beside a threaded sibling loop
    (``"argmax"``)."""
    m, n = x.shape
    k = y.shape[1]
    out = torch.zeros([m, k], dtype=torch.float32, device=x.device)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(k)
    for tile_m in hl.tile(m):
        a = hl.zeros([tile_m, block_n], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            a = a + x[tile_m, tile_n]
        if mode == "with_active":
            for tile_k in hl.tile(k, block_size=block_k):
                out[tile_m, tile_k] = (
                    a[:, :, None] * y[tile_m, tile_k][:, None, :]
                ).sum(1)
        elif mode == "active_first":
            for tile_k in hl.tile(k, block_size=block_k):
                v = y[tile_m, tile_k]
                out[tile_m, tile_k] = (
                    v + (a[:, :, None] * v[:, None, :]).sum(-1).amax(-1)[:, None]
                )
        elif mode == "both_exited":
            b = hl.zeros([tile_m, block_k], dtype=torch.float32)
            for tile_k in hl.tile(k, block_size=block_k):
                b = b + y[tile_m, tile_k]
            out[tile_m, 0] = (a[:, :, None] + b[:, None, :]).amax(-1).amax(-1)
        else:
            for tile_k in hl.tile(k, block_size=block_k):
                out[tile_m, tile_k] = y[tile_m, tile_k]
            out[tile_m, 0] = a.argmax(-1).to(torch.float32)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def mixed_after_two_depths(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``loops_at_two_depths`` with a ``block_k`` carry: ``block_n``'s loops
    recorded two axes, one of them ``block_k``'s, and a product of both
    carries is reduced after the loops."""
    m, n = x.shape
    k = y.shape[1]
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(k)
    for tile_m in hl.tile(m):
        a = hl.zeros([tile_m, block_n], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            a = a + x[tile_m, tile_n]
        b = hl.zeros([tile_m, block_k], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            b = b + y[tile_m, tile_k]
            for tile_n in hl.tile(n, block_size=block_n):
                out[tile_m, tile_n] = x[tile_m, tile_n]
        mixed = (a[:, :, None] * b[:, None, :]).sum(-1)
        for tile_n in hl.tile(n, block_size=block_n):
            out[tile_m, tile_n] = mixed
    return out


@helion.kernel(backend="metal", static_shapes=True)
def product_in_a_reentered_loop(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    """Two sibling loops' carries, both on one axis, multiplied and reduced
    over the second's block inside a loop that re-enters the first's block on
    another axis."""
    m, n = x.shape
    k = y.shape[1]
    j = z.shape[1]
    out = torch.empty([m, j, n], dtype=torch.float32, device=x.device)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(k)
    block_j = hl.register_block_size(j)
    for tile_m in hl.tile(m):
        a = hl.zeros([tile_m, block_n], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            a = a + x[tile_m, tile_n]
        b = hl.zeros([tile_m, block_k], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            b = b + y[tile_m, tile_k]
        for tile_j in hl.tile(j, block_size=block_j):
            for tile_n in hl.tile(n, block_size=block_n):
                out[tile_m, tile_j, tile_n] = (a[:, :, None] * b[:, None, :]).sum(-1)[
                    :, None, :
                ] + z[tile_m, tile_j][:, :, None]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def running_block_product(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A carry over ``block_n`` from a loop nested in ``tile_k`` (another
    axis), reduced with ``tile_k``'s values over the running ``block_k``,
    after an unrelated loop over ``block_n`` on ``block_k``'s axis."""
    m, n = x.shape
    k = y.shape[1]
    copy = torch.empty_like(x)
    out = torch.empty([m, k, n], dtype=torch.float32, device=x.device)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(k)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n, block_size=block_n):
            copy[tile_m, tile_n] = x[tile_m, tile_n]
        for tile_k in hl.tile(k, block_size=block_k):
            a = hl.zeros([tile_m, block_n], dtype=torch.float32)
            for tile_n in hl.tile(n, block_size=block_n):
                a = a + x[tile_m, tile_n]
            v = y[tile_m, tile_k]
            r = (a[:, :, None] * v[:, None, :]).sum(-1)
            for tile_n in hl.tile(n, block_size=block_n):
                out[tile_m, tile_k, tile_n] = r[:, None, :] + v[:, :, None]
    return copy, out


@helion.kernel(backend="metal", static_shapes=True)
def diagonal_hidden_by_a_boundary(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, mode: hl.constexpr
) -> torch.Tensor:
    """A diagonal of the exited ``block_n`` carry and the sibling ``block_k``,
    reduced over ``block_k`` while that loop runs, then reduced over
    ``block_n`` past a graph boundary: carried out of the ``tile_k`` loop
    (``"loop"``), then read by a loop that re-enters ``block_n`` into its
    carry (``"reentered"``), or read inside a loop nested in it
    (``"placeholder"``)."""
    m, n = x.shape
    k = y.shape[1]
    j = z.shape[1]
    out = torch.zeros([m, k, j], dtype=torch.float32, device=x.device)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(k)
    block_j = hl.register_block_size(j)
    for tile_m in hl.tile(m):
        a = hl.zeros([tile_m, block_n], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            a = a + x[tile_m, tile_n]
        if mode in ("loop", "reentered"):
            r = hl.zeros([tile_m, block_n], dtype=torch.float32)
            for tile_k in hl.tile(k, block_size=block_k):
                v = y[tile_m, tile_k]
                r = r + (a[:, :, None] * v[:, None, :]).sum(-1)
            if mode == "loop":
                out[tile_m, 0, 0] = r.amax(-1)
            else:
                s = hl.zeros([tile_m, block_n], dtype=torch.float32)
                for tile_n in hl.tile(n, block_size=block_n):
                    s = s + r + x[tile_m, tile_n]
                out[tile_m, 0, 0] = s.amax(-1)
        else:
            for tile_k in hl.tile(k, block_size=block_k):
                v = y[tile_m, tile_k]
                c = (a[:, :, None] * v[:, None, :]).sum(-1)
                for tile_j in hl.tile(j, block_size=block_j):
                    out[tile_m, tile_k, tile_j] = (
                        c.sum(-1)[:, None, None] + z[tile_m, tile_j][:, None, :]
                    )
    return out


@helion.kernel(backend="metal", static_shapes=True)
def enclosing_block_moved(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    """A carry over ``block_n`` and ``block_k`` from nested loops, reduced
    over ``block_k`` in a later nest that runs ``block_n`` again on
    ``block_k``'s recorded axis."""
    m, n, k = x.shape
    j = z.shape[1]
    out = torch.empty([m, j, n], dtype=torch.float32, device=x.device)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(k)
    block_j = hl.register_block_size(j)
    for tile_m in hl.tile(m):
        a = hl.zeros([tile_m, block_n, block_k], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            for tile_k in hl.tile(k, block_size=block_k):
                a = a + x[tile_m, tile_n, tile_k]
        for tile_j in hl.tile(j, block_size=block_j):
            for tile_n in hl.tile(n, block_size=block_n):
                v = y[tile_m, tile_n]
                out[tile_m, tile_j, tile_n] = (a * v[:, :, None]).sum(-1)[
                    :, None, :
                ] + z[tile_m, tile_j][:, :, None]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def dot_over_an_exited_block(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A scalar dot over the exited ``block_n`` whose rhs varies along the
    running sibling ``block_k``: its product is a diagonal."""
    m, n = x.shape
    k = y.shape[1]
    out = torch.zeros([m, k], dtype=torch.float32, device=x.device)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(k)
    for tile_m in hl.tile(m):
        a = hl.zeros([tile_m, block_n], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            a = a + x[tile_m, tile_n]
        for tile_k in hl.tile(k, block_size=block_k):
            rhs = (
                hl.full([block_n, tile_k], 1.0, dtype=torch.float32)
                * y[0, tile_k][None, :]
            )
            out[tile_m, tile_k] = hl.dot(a, rhs)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def diagonal_inside_the_carry_loop(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Inside the loop that produces the ``block_n`` carry, two nested sibling
    loops over ``block_k`` and ``block_j`` share an axis; reductions over the
    running blocks fold their diagonal into the carry."""
    m, n, k = x.shape
    j = y.shape[2]
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(k)
    block_j = hl.register_block_size(j)
    for tile_m in hl.tile(m):
        a = hl.zeros([tile_m, block_n], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            b = hl.zeros([tile_m, tile_n, block_k], dtype=torch.float32)
            for tile_k in hl.tile(k, block_size=block_k):
                b = b + x[tile_m, tile_n, tile_k]
            c = hl.zeros([tile_m, tile_n, block_k], dtype=torch.float32)
            for tile_j in hl.tile(j, block_size=block_j):
                v = y[tile_m, tile_n, tile_j]
                c = c + (b[:, :, :, None] * v[:, :, None, :]).sum(-1)
            for _tile_k in hl.tile(k, block_size=block_k):
                a = a + c.sum(-1)
        out[tile_m] = a.sum(-1)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def two_pass_row_norm(
    x: torch.Tensor, first: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor]:
    """A row's sum of squares over one loop of its groups, reduced after it
    (``"sum"``, or ``"mean"`` through ``torch.mean``, whose lowering adds its
    sum as an extra node), scales the values a sibling loop carries, whose
    sum of squares and maximum are reduced after that loop: a fused RMS norm
    and per-row quant."""
    m, g, lanes = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    top = torch.empty([m], dtype=torch.float32, device=x.device)
    block_a = hl.register_block_size(g)
    block_b = hl.register_block_size(g)
    for tile_m in hl.tile(m, block_size=1):
        s = hl.zeros([tile_m, block_a, lanes], dtype=torch.float32)
        for tile_a in hl.tile(g, block_size=block_a):
            v = x[tile_m, tile_a, :]
            s = s + v * v
        if first == "mean":
            inv = torch.rsqrt(torch.mean(torch.sum(s, 1), -1) / g + 1e-6)
        else:
            inv = torch.rsqrt(torch.sum(torch.sum(s, -1), -1) / (g * lanes) + 1e-6)
        t = hl.zeros([tile_m, block_b, lanes], dtype=torch.float32)
        acc = hl.zeros([tile_m, block_b, lanes], dtype=torch.float32)
        for tile_b in hl.tile(g, block_size=block_b):
            h = x[tile_m, tile_b, :] * inv[:, None, None]
            t = t + h * h
            acc = torch.maximum(acc, torch.abs(h))
        total[tile_m] = torch.sum(torch.sum(t, -1), -1)
        top[tile_m] = torch.amax(torch.amax(acc, -1), -1)
    return total, top


@helion.kernel(backend="metal", static_shapes=True)
def sibling_sums_with_a_mean(
    x: torch.Tensor, over: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two threaded sibling loops' carries, reduced after both, the second
    through ``torch.mean`` over its ``:`` dim (``"lanes"``) or its block
    (``"block"``)."""
    m, g, lanes = x.shape
    a_out = torch.empty([m], dtype=torch.float32, device=x.device)
    b_out = torch.empty([m], dtype=torch.float32, device=x.device)
    block_a = hl.register_block_size(g)
    block_b = hl.register_block_size(g)
    for tile_m in hl.tile(m, block_size=1):
        s = hl.zeros([tile_m, block_a, lanes], dtype=torch.float32)
        for tile_a in hl.tile(g, block_size=block_a):
            s = s + x[tile_m, tile_a, :]
        t = hl.zeros([tile_m, block_b, lanes], dtype=torch.float32)
        for tile_b in hl.tile(g, block_size=block_b):
            t = t + x[tile_m, tile_b, :]
        a_out[tile_m] = s.sum(-1).sum(-1)
        if over == "lanes":
            b_out[tile_m] = t.mean(-1).sum(-1)
        else:
            b_out[tile_m] = t.sum(-1).mean(-1)
    return a_out, b_out


def _collectives(msl: str) -> list[str]:
    """Each ``helion_red::group_*`` call's axis and span."""
    return [
        ", ".join(call.split(", ")[-5:-3])
        for call in re.findall(r"helion_red::group_\w+\([^;]*", msl)
    ]


class TestReducedAfterItsLoop(unittest.TestCase):
    # Block ids: block_n 0, block_k 1, then tile_m.
    CONFIG = helion.Config(block_sizes=[2, 32, 32], num_threads=[2, 32, 32])

    def test_first_sibling(self) -> None:
        """The first loop's block, on the nesting level's first free axis.
        The combine spans its 2 threads, which the collective widens to the
        axis's 32 with the identity, so the sibling's threads read the row's
        maximum."""
        x, y = torch.randn(8, 64), torch.randn(8, 40)
        msl = render_msl(sibling_maxima, (x, y, False), self.CONFIG)
        self.assertIn("auto indices_0 = (offset_0 + tid[1]);", msl)
        self.assertIn("auto indices_1 = (offset_1 + tid[1]);", msl)
        self.assertEqual(_collectives(msl), ["1, 2"])

    def test_both_siblings(self) -> None:
        """The second loop's block takes the nesting level's axis too, where
        the dispatcher's layout puts it on the next axis: it combines on the
        axis its loop recorded."""
        x, y = torch.randn(8, 64), torch.randn(8, 40)
        msl = render_msl(sibling_maxima, (x, y, True), self.CONFIG)
        self.assertEqual(_collectives(msl), ["1, 2", "1, 32"])

    def test_inside_a_later_loop(self) -> None:
        """Reduced inside a third threaded loop, which the active loops'
        axes would place one axis higher, the second block still combines on
        the axis its own loop recorded."""
        x, y, z = torch.randn(8, 64), torch.randn(8, 40), torch.randn(8, 24)
        config = helion.Config(block_sizes=[8, 8, 8, 4], num_threads=[8, 8, 8, 4])
        msl = render_msl(maxima_read_in_a_third_loop, (x, y, z), config)
        self.assertIn("auto indices_2 = (offset_2 + tid[1]);", msl)
        self.assertEqual(_collectives(msl), ["1, 8", "1, 8"])

    def test_second_pass_reads_the_first_reduced_scalar(self) -> None:
        """The second loop's carries read the row scalar that the first
        loop's after-loop combine left in every thread of the axis: it holds
        no block's data, so they combine after their loop on the axis it
        recorded, as the first loop's carry did, whether the scalar's sums
        are written out or one comes from ``torch.mean``."""
        x = torch.randn(4, 16, 32)
        for form in ("sum", "mean"):
            for first, second in ((8, 8), (4, 8), (8, 2)):
                with self.subTest(form=form, block_sizes=[first, second]):
                    config = helion.Config(
                        block_sizes=[first, second],
                        num_threads=[first, second],
                        num_warps=8,
                    )
                    msl = render_msl(two_pass_row_norm, (x, form), config)
                    collectives = _collectives(msl)
                    self.assertCountEqual(collectives[:2], ["0, 32", f"1, {first}"])
                    self.assertEqual(collectives[2:], ["0, 32", f"1, {second}"] * 2)

    def test_sibling_carries_reduced_through_a_mean(self) -> None:
        """A carry reduced through ``torch.mean``, whose sum is an extra node
        of the mean's lowering with its inputs in a list, combines on its
        loop's recorded axis, the mean over the ``:`` dim or over the
        block."""
        x = torch.randn(4, 16, 32)
        config = helion.Config(block_sizes=[8, 8], num_threads=[8, 8], num_warps=8)
        for over in ("lanes", "block"):
            with self.subTest(over=over):
                msl = render_msl(sibling_sums_with_a_mean, (x, over), config)
                self.assertEqual(_collectives(msl), ["0, 32", "1, 8"] * 2)

    def test_loops_on_two_axes_refused(self) -> None:
        """Its loops gave the block two axes: neither is trusted."""
        x, y = torch.randn(4, 16), torch.randn(4, 8)
        config = helion.Config(block_sizes=[4, 4, 2], num_threads=[4, 4, 2])
        with self.assertRaisesRegex(exc.BackendUnsupported, "no layout plan"):
            render_msl(loops_at_two_depths, (x, y), config)

    def test_operand_shared_with_a_block_on_the_axis_refused(self) -> None:
        """An operand over the exited block and a block on the axis its loop
        recorded holds only their diagonal on each thread: refused, whether
        the other block's loop is running or has exited too."""
        x, y = torch.randn(8, 64), torch.randn(8, 40)
        config = helion.Config(block_sizes=[8, 8, 4], num_threads=[8, 8, 4])
        for mode in ("with_active", "active_first", "both_exited"):
            with (
                self.subTest(mode=mode),
                self.assertRaisesRegex(
                    exc.BackendUnsupported, "besides its loop's carry"
                ),
            ):
                render_msl(exited_operands, (x, y, mode), config)

    def test_record_of_two_axes_still_shares_refused(self) -> None:
        """``block_n``'s loops recorded two axes, so its axis is ambiguous,
        but one of them is ``block_k``'s: a product of the two carries is
        refused."""
        x, y = torch.randn(4, 16), torch.randn(4, 8)
        config = helion.Config(block_sizes=[4, 4, 2], num_threads=[4, 4, 2])
        with self.assertRaisesRegex(exc.BackendUnsupported, "besides its loop's carry"):
            render_msl(mixed_after_two_depths, (x, y), config)

    def test_product_in_a_reentered_loop_refused(self) -> None:
        """Re-entering ``block_n`` on another axis does not move the first
        carry's data off the axis it shares with the second's: refused."""
        x, y, z = torch.randn(4, 16), torch.randn(4, 8), torch.randn(4, 8)
        config = helion.Config(block_sizes=[4, 4, 4, 2], num_threads=[4, 4, 4, 2])
        with self.assertRaisesRegex(exc.BackendUnsupported, "besides its loop's carry"):
            render_msl(product_in_a_reentered_loop, (x, y, z), config)

    def test_diagonal_past_a_graph_boundary_refused(self) -> None:
        """A diagonal formed while ``tile_k`` runs is not hidden by the loop
        that carries it out, by a later loop over the reduced block that
        reads it into its carry, nor by the nested loop's placeholder."""
        x, y, z = torch.randn(8, 64), torch.randn(8, 40), torch.randn(8, 8)
        config = helion.Config(block_sizes=[8, 8, 8, 4], num_threads=[8, 8, 8, 4])
        for mode in ("loop", "reentered", "placeholder"):
            with (
                self.subTest(mode=mode),
                self.assertRaisesRegex(
                    exc.BackendUnsupported, "besides its loop's carry"
                ),
            ):
                render_msl(diagonal_hidden_by_a_boundary, (x, y, z, mode), config)

    def test_carry_loop_with_nested_loops_refused(self) -> None:
        """Nested sibling loops inside the loop that produces the carry may
        fold a diagonal into it: refused."""
        x, y = torch.randn(4, 8, 4), torch.randn(4, 8, 4)
        config = helion.Config(block_sizes=[4, 4, 4, 2], num_threads=[4, 4, 4, 2])
        with self.assertRaisesRegex(exc.BackendUnsupported, "besides its loop's carry"):
            render_msl(diagonal_inside_the_carry_loop, (x, y), config)

    def test_enclosing_block_on_the_recorded_axis_refused(self) -> None:
        """``block_n`` enclosed ``block_k``'s loop on another axis, but runs on
        ``block_k``'s recorded axis where the carry is reduced: refused."""
        x, y, z = torch.randn(4, 8, 8), torch.randn(4, 8), torch.randn(4, 8)
        config = helion.Config(block_sizes=[4, 4, 4, 2], num_threads=[4, 4, 4, 2])
        with self.assertRaisesRegex(exc.BackendUnsupported, "besides its loop's carry"):
            render_msl(enclosing_block_moved, (x, y, z), config)

    def test_scalar_dot_over_an_exited_block_refused(self) -> None:
        """A scalar dot reduces its product, not its first argument: refused
        on the recorded axis."""
        x, y = torch.randn(16, 64), torch.randn(16, 40)
        config = helion.Config(
            block_sizes=[16, 16, 16],
            num_threads=[16, 16, 16],
            num_warps=8,
            metal_matmul="scalar",
        )
        with self.assertRaisesRegex(exc.BackendUnsupported, "besides its loop's carry"):
            render_msl(dot_over_an_exited_block, (x, y), config)

    def test_reduction_over_a_running_block_unchecked(self) -> None:
        """A reduction over a running block keeps compiling as it did before
        the after-loop combine, whatever ``block_n``'s other loops recorded."""
        x, y = torch.randn(4, 16), torch.randn(4, 8)
        config = helion.Config(block_sizes=[4, 4, 2], num_threads=[4, 4, 2])
        msl = render_msl(running_block_product, (x, y), config)
        self.assertIn("helion_red::", msl)

    def test_argmax_refused(self) -> None:
        """An argmax's positions count from the loop's index, which ends with
        the loop: refused, where it used to fail in codegen, beside a threaded
        sibling loop without a grid plan and on one thread."""
        x, y = torch.randn(8, 64), torch.randn(8, 40)
        for config in (
            self.CONFIG,
            helion.Config(block_sizes=[32, 32, 4], num_threads=[32, 32, 0]),
            helion.Config(block_sizes=[32, 32, 4], num_threads=[1, 32, 0]),
        ):
            with (
                self.subTest(config=config),
                self.assertRaisesRegex(
                    exc.BackendUnsupported, "positions count from the loop's index"
                ),
            ):
                render_msl(exited_operands, (x, y, "argmax"), config)


if __name__ == "__main__":
    unittest.main()
