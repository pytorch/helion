"""Tests for the CuTe ``hoist_warp_reduce`` AST pass.

When the codegen emits a ``cute.arch.warp_reduction_*`` call inside a
constexpr ``range_constexpr(V)`` loop body, the reduce runs V times per
outer iter even though the result depends on values gathered across
ALL V lanes of the warp.

The pass moves the warp reduce OUT of the V-loop: build a per-thread
``_helion_vfold_acc_*`` accumulator with the V-loop iterates folding
into it, then call ``cute.arch.warp_reduction_*`` ONCE per outer iter
on the accumulator. The number of warp shuffles per outer iter drops
from V*K to K (where K is the number of reduce sites — 2 for online
softmax: one for max, one for sum).

Lives in ``helion/_compiler/cute/hoist_warp_reduce.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from test._cute_kernels import _reduction_kernel

import helion
from helion._testing import DEVICE
from helion._testing import HALF_DTYPE
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import onlyBackends
from helion._testing import output_only
from helion._testing.kept_row_kernels import KEPT_ROW_CHUNKS
from helion._testing.kept_row_kernels import KEPT_ROW_PACKETS
from helion._testing.kept_row_kernels import PRODUCT_PACKETS
from helion._testing.kept_row_kernels import SUMMED_ROW_LOOPED
from helion._testing.kept_row_kernels import kept_row_maxima
from helion._testing.kept_row_kernels import kept_row_maxima_summed
from helion._testing.kept_row_kernels import kept_row_means
from helion._testing.kept_row_kernels import kept_row_sums
from helion._testing.kept_row_kernels import kept_row_sums_less_maxima
from helion._testing.kept_row_kernels import rows_times_a_matrix
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from helion.runtime.kernel import Kernel

cutlass = pytest.importorskip("cutlass")
cute = pytest.importorskip("cutlass.cute")


@pytest.fixture(autouse=True)
def _disable_online_to_3pass(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests in this file pin codegen details of the ORIGINAL online
    two-pass form.  The ``online_to_3pass`` rewrite would change them,
    so disable it here; the rewrite itself is covered in
    ``test_cute_online_to_3pass.py``.
    """
    monkeypatch.setenv("HELION_DISABLE_ONLINE_TO_3PASS", "1")


@helion.kernel(backend="cute", static_shapes=True)
def _row_sum_and_max(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m = x.size(0)
    s = x.new_empty(m)
    mx = x.new_empty(m)
    for tile in hl.tile(m):
        v = x[tile, :]
        s[tile] = v.sum(-1)
        mx[tile] = v.amax(-1)
    return s, mx


@helion.kernel(backend="cute", static_shapes=True)
def _column_sums(x: torch.Tensor) -> torch.Tensor:
    out = x.new_empty(x.size(1))
    for tile in hl.tile(x.size(1)):
        out[tile] = x[:, tile].sum(0)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _above_minimum(x: torch.Tensor) -> torch.Tensor:
    out = x.new_empty(x.size(0))
    for tile in hl.tile(x.size(0)):
        acc = hl.zeros([tile], dtype=torch.float32)
        for tile_r in hl.tile(x.size(1)):
            row = x[tile, tile_r]
            acc = acc + torch.sum(row - torch.amin(row, -1)[:, None], -1)
        out[tile] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _over_product(x: torch.Tensor) -> torch.Tensor:
    out = x.new_empty(x.size(0))
    for tile in hl.tile(x.size(0)):
        acc = hl.zeros([tile], dtype=torch.float32)
        for tile_r in hl.tile(x.size(1)):
            row = x[tile, tile_r]
            acc = acc + torch.sum(row / torch.prod(row, -1)[:, None], -1)
        out[tile] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _where_any(x: torch.Tensor) -> torch.Tensor:
    out = x.new_empty(x.size(0))
    for tile in hl.tile(x.size(0)):
        acc = hl.zeros([tile], dtype=torch.float32)
        for tile_r in hl.tile(x.size(1)):
            row = x[tile, tile_r]
            some = torch.any(row > 1, -1)[:, None]
            acc = acc + torch.sum(torch.where(some, row, 0.0), -1)
        out[tile] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _where_all(x: torch.Tensor) -> torch.Tensor:
    out = x.new_empty(x.size(0))
    for tile in hl.tile(x.size(0)):
        acc = hl.zeros([tile], dtype=torch.float32)
        for tile_r in hl.tile(x.size(1)):
            row = x[tile, tile_r]
            every = torch.all(row <= 1, -1)[:, None]
            acc = acc + torch.sum(torch.where(every, row, 0.0), -1)
        out[tile] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _below_total(x: torch.Tensor) -> torch.Tensor:
    out = x.new_empty(x.size(0))
    for tile in hl.tile(x.size(0)):
        acc = hl.zeros([tile], dtype=torch.int32)
        for tile_r in hl.tile(x.size(1)):
            row = x[tile, tile_r]
            total = torch.sum(row, -1)[:, None].to(torch.int32)
            acc = acc + torch.sum(total - row, -1).to(torch.int32)
        out[tile] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _tiles_with_a_positive(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        count = hl.zeros([tile], dtype=torch.float32)
        for tile_r in hl.tile(x.size(1)):
            count = count + torch.any(x[tile, tile_r] > 0, dim=-1)
        out[tile] = count
    return out


def _shifted_columns(x: torch.Tensor, out: torch.Tensor) -> None:
    n, columns = x.shape
    for tile in hl.tile(columns - 1):
        acc = hl.zeros([tile], dtype=torch.float32)
        for tile_r in hl.tile(n):
            v = x[tile_r, tile.index + 1].to(torch.float32)
            x[tile_r, tile] = v.to(x.dtype)
            acc = acc + torch.sum(v, 0)
        out[tile] = acc


def _gathered_in_place(x: torch.Tensor, out: torch.Tensor) -> None:
    m, n = x.shape
    for tile in hl.tile(m):
        acc = hl.zeros([tile], dtype=torch.float32)
        for tile_r in hl.tile(n):
            mirrored = (m - 1 - tile.index)[:, None].expand(tile, tile_r)
            v = torch.gather(x[tile, tile_r], 0, mirrored)
            hl.store(x, [tile, tile_r], v, extra_mask=tile_r.index % 3 > 0)
            acc = acc + torch.sum(v.to(torch.float32), -1)
        out[tile] = acc


def _counted(x: torch.Tensor, out: torch.Tensor) -> None:
    m, n = x.shape
    for tile in hl.tile(m):
        acc = hl.zeros([tile], dtype=torch.float32)
        for tile_r in hl.tile(n):
            acc = acc + torch.sum(hl.atomic_add(x, [tile, tile_r], 1.0), -1)
        out[tile] = acc


def _exchanged_columns(x: torch.Tensor, out: torch.Tensor) -> None:
    n, columns = x.shape
    for tile in hl.tile(columns - 1):
        acc = hl.zeros([tile], dtype=torch.float32)
        for tile_r in hl.tile(n):
            v = x[tile_r, tile.index + 1]
            old = hl.atomic_xchg(x, [tile_r, tile], v)
            acc = acc + torch.sum(v + old, 0)
        out[tile] = acc


@onlyBackends(["cute"])
class TestCuteHoistWarpReduce(TestCase):
    def _sums(self, fn: Callable[..., None], x: torch.Tensor) -> torch.Tensor:
        """The sums that ``fn`` leaves in its second argument, one for each of 64 rows or
        columns.  128 threads, and packets of 8 along the summed dim."""
        kernel = helion.kernel(
            fn,
            backend="cute",
            static_shapes=True,
            ignore_warnings=[helion.exc.TensorOperationInWrapper],
        )
        out = torch.zeros(64, device=DEVICE)
        bound = kernel.bind((x, out))
        config = helion.Config(
            block_sizes=[64, 16], num_threads=[64, 2], cute_vector_widths=[1, 8]
        )
        bound.compile_config(bound.config_spec.normalized_config(config))(x, out)
        return out

    def test_an_update_in_place_loads_an_element_before_another_thread_stores_it(
        self,
    ) -> None:
        """Each column takes the next one's values.  The barrier between a packet's loads
        and its stores ran ahead of both, and some elements got the values of a column
        further on."""
        x = torch.randn(4096, 65, device=DEVICE).bfloat16()
        moved = x.clone()
        sums = self._sums(_shifted_columns, moved)
        torch.testing.assert_close(moved[:, :64], x[:, 1:], rtol=0, atol=0)
        torch.testing.assert_close(sums, x[:, 1:].float().sum(0), rtol=1e-3, atol=1e-2)

    def test_an_exchange_loads_an_element_before_another_thread_stores_it(self) -> None:
        """The same update by an atomic, whose result is summed as well."""
        x = torch.randint(-9, 9, (4096, 65), device=DEVICE).float()
        moved = x.clone()
        sums = self._sums(_exchanged_columns, moved)
        torch.testing.assert_close(moved[:, :64], x[:, 1:], rtol=0, atol=0)
        torch.testing.assert_close(sums, (x[:, 1:] + x[:, :64]).sum(0), rtol=0, atol=0)

    def test_an_atomic_add_whose_result_is_summed_adds_once(self) -> None:
        """Each element got 2, and the sum took what the second add returned."""
        x = torch.randint(-9, 9, (64, 4096), device=DEVICE).float()
        raised = x.clone()
        sums = self._sums(_counted, raised)
        torch.testing.assert_close(raised, x + 1, rtol=0, atol=0)
        torch.testing.assert_close(sums, x.sum(-1), rtol=0, atol=0)

    def test_a_gather_from_the_updated_tensor_runs_ahead_of_the_stores(self) -> None:
        """The rows mirrored, but for each third column.  The gather loads by a subscript,
        ``x[index, r]``, and not by a call."""
        x = torch.randn(64, 4096, device=DEVICE).bfloat16()
        moved = x.clone()
        sums = self._sums(_gathered_in_place, moved)
        kept = torch.arange(4096, device=DEVICE) % 3 == 0
        torch.testing.assert_close(
            moved, torch.where(kept, x, x.flip(0)), rtol=0, atol=0
        )
        torch.testing.assert_close(
            sums, x.flip(0).float().sum(-1), rtol=1e-3, atol=1e-2
        )

    def test_tile_vector_lanes_over_another_blocks_reduction_stay_separate(
        self,
    ) -> None:
        """A vector width on the tile of a reduction over the full-slice dim
        gives each V lane its own output element (a row of ``x[tile, :]``, a
        column of ``x[:, tile]``), so each lane reduces on its own rather than
        being folded with the others before the warp reduce."""
        x = torch.randn(40, 16, device=DEVICE)
        for block_size, threads, widths in (
            (16, [8, 0], [4, 2]),
            (16, [8, 0], [2, 2]),
            (16, [4, 0], [4, 2]),
            (8, [4, 0], [2, 2]),
        ):
            with self.subTest(block_size=block_size, widths=widths):
                code, (s, mx) = code_and_output(
                    _row_sum_and_max,
                    (x,),
                    block_sizes=[block_size],
                    num_threads=threads,
                    cute_vector_widths=widths,
                )
                self.assertNotIn("_helion_vfold_acc_", code)
                torch.testing.assert_close(s, x.sum(-1))
                torch.testing.assert_close(mx, x.amax(-1))
        xt = torch.randn(16, 64, device=DEVICE)
        code, out = code_and_output(
            _column_sums,
            (xt,),
            block_sizes=[16],
            num_threads=[8, 0],
            cute_vector_widths=[1, 2],
        )
        self.assertNotIn("_helion_vfold_acc_", code)
        torch.testing.assert_close(out, xt.sum(0))

    def _check_kept_row(
        self,
        kernel: Kernel[Any],
        reference: Callable[[torch.Tensor], torch.Tensor],
        layouts: dict[str, dict[str, object]],
    ) -> None:
        """``kernel`` stores ``reference(y)`` in every element of its output
        at each layout, without a V-fold."""
        y = torch.randn(3, 32, 4, device=DEVICE)
        for name, layout in layouts.items():
            with self.subTest(layout=name):
                out = torch.full((3, 32), float("nan"), device=DEVICE)
                code, result = code_and_output(kernel, (y, out), **layout)
                self.assertNotIn("_helion_vfold_acc_", code)
                torch.testing.assert_close(result, reference(y))

    def test_kept_row_vector_lanes_over_another_dims_sum_stay_separate(self) -> None:
        """The row that ``out[tile, :] = y[tile, :, :].sum(-1)`` keeps, on
        fewer threads than it has elements and in vector lanes: a thread's
        lanes are elements of the row, so each is reduced on its own and
        gives one element of the packet the thread stores (one packet per
        thread or several, the persistent strategy's lane loop and the looped
        strategy's)."""
        self._check_kept_row(
            kept_row_sums, lambda y: y.sum(-1), {**KEPT_ROW_PACKETS, **KEPT_ROW_CHUNKS}
        )

    def test_kept_row_vector_lanes_over_another_dims_maximum_stay_separate(
        self,
    ) -> None:
        self._check_kept_row(kept_row_maxima, lambda y: y.amax(-1), KEPT_ROW_PACKETS)

    def test_kept_row_vector_lanes_over_another_dims_mean_stay_separate(self) -> None:
        self._check_kept_row(kept_row_means, lambda y: y.mean(-1), KEPT_ROW_PACKETS)

    def test_kept_row_vector_lanes_over_two_reductions_stay_separate(self) -> None:
        self._check_kept_row(
            kept_row_sums_less_maxima,
            lambda y: y.sum(-1) - y.amax(-1),
            {
                "two_lanes": KEPT_ROW_PACKETS["two_lanes"],
                "looped": KEPT_ROW_CHUNKS["looped"],
            },
        )

    def test_columns_of_a_product_in_vector_lanes_stay_separate(self) -> None:
        """A matrix product sums each column on its own: the config did not
        compile, for the packets of all but one lane had no value."""
        x = torch.arange(-24.0, 24.0, device=DEVICE).reshape(3, 16)
        y = (torch.arange(512.0, device=DEVICE) % 13 - 6).reshape(16, 32)
        out = torch.full((3, 32), float("nan"), device=DEVICE)
        code, (product, copy) = code_and_output(
            rows_times_a_matrix, (x, y, out, torch.empty_like(x)), **PRODUCT_PACKETS
        )
        self.assertNotIn("_helion_vfold_acc_", code)
        self.assertTrue(torch.equal(product, x @ y))
        self.assertTrue(torch.equal(copy, x + 1))

    def test_a_kept_row_that_is_reduced_next_keeps_its_sum(self) -> None:
        """``y[tile, :, :].amax(-1).sum(-1)`` with the row in the looped
        strategy's vector lanes: each lane is reduced over the last dim,
        then the row is."""
        y = torch.randn(3, 32, 4, device=DEVICE)
        out = torch.full((3,), float("nan"), device=DEVICE)
        code, result = code_and_output(
            kept_row_maxima_summed, (y, out), **SUMMED_ROW_LOOPED
        )
        self.assertNotIn("_helion_vfold_acc_", code)
        torch.testing.assert_close(result, y.amax(-1).sum(-1))

    def test_warp_reduce_hoisted_out_of_v_loop(self) -> None:
        """The pass must remove the ``cute.arch.warp_reduction_max`` and
        ``cute.arch.warp_reduction_sum`` calls from inside the
        ``range_constexpr(V)`` loop body. Before the pass, the V-loop
        body contained V calls to each warp reduce (one per vec lane).
        After the pass, the V-loop body has zero warp reduces — they
        live OUTSIDE the loop with a per-thread local fold first.
        """
        x = torch.randn(4096, 6400, device=DEVICE, dtype=HALF_DTYPE)
        code, out = code_and_output(
            _reduction_kernel,
            (x,),
            block_sizes=[1, 128],
            num_threads=[0, 32],
            cute_vector_widths=[1, 4],
        )
        ref = torch.nn.functional.softmax(x, dim=1)
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
        # Both reduces still get emitted (correctness), just outside the V-loop.
        self.assertIn("warp_reduction_max", code)
        self.assertIn("warp_reduction_sum", code)
        # Sanity: the V-loop is still present.
        self.assertIn("cutlass.range_constexpr(", code)
        # The hoist creates a fresh accumulator var visible in the body.
        self.assertIn("_helion_vfold_acc_", code)

    def test_a_reduction_that_another_reads_is_that_of_all_lanes(self) -> None:
        """A warp reads 128 elements in one packet for each thread and 256 in
        two, and four warps read 512 in one.  The sum read the reduction of
        one lane of each thread, or the config was refused."""
        columns = torch.arange(512, device=DEVICE)
        rows = torch.arange(64, device=DEVICE)[:, None]
        # Sums and products of these are exact.  A lane's minimum is 0 to 3.
        steps = (rows + 3 * columns) % 64
        doubled = torch.where(columns % 16 == 0, 2.0, 1.0).expand(64, 512)
        spike = torch.where((columns == 3) & (rows % 2 == 0), 1.5, 0.5)
        zero = torch.zeros((), device=DEVICE)
        cases = (
            (_above_minimum, steps.float(), lambda v: v - v.amin(-1, keepdim=True)),
            (_over_product, doubled, lambda v: v / v.prod(-1, keepdim=True)),
            (
                _where_any,
                spike,
                lambda v: torch.where((v > 1).any(-1, keepdim=True), v, zero),
            ),
            (
                _where_all,
                spike,
                lambda v: torch.where((v <= 1).all(-1, keepdim=True), v, zero),
            ),
            (_below_total, steps.int(), lambda v: v.sum(-1, keepdim=True) - v),
        )
        for kernel, source, terms in cases:
            for n, threads in ((128, 32), (256, 32), (512, 128)):
                with self.subTest(kernel=kernel.name, columns=n):
                    row = source[:, :n].contiguous()
                    out = output_only(
                        kernel,
                        (row,),
                        block_sizes=[1, n],
                        num_threads=[1, threads],
                        cute_vector_widths=[1, 4],
                    )
                    expected = terms(row).sum(-1).to(out.dtype)
                    torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_an_any_that_a_sum_reads_counts_tiles(self) -> None:
        """One tile holds a row.  The sum counted the lanes with a positive
        element, up to four for each row."""
        x = torch.randn(16, 126, device=DEVICE)
        x[::4] = -x[::4].abs()
        out = output_only(
            _tiles_with_a_positive,
            (x,),
            block_sizes=[4, 128],
            num_threads=[0, 32],
            cute_vector_widths=[1, 4],
        )
        torch.testing.assert_close(out, (x > 0).any(-1).float(), rtol=0, atol=0)

    def test_no_hoist_when_v_loop_absent(self) -> None:
        """When V=1 there's no constexpr V-loop, so the hoist pass must be
        a no-op — the reduce stays where the strategy emitted it.
        """
        x = torch.randn(4096, 4096, device=DEVICE, dtype=HALF_DTYPE)
        code, out = code_and_output(
            _reduction_kernel,
            (x,),
            block_sizes=[1, 128],
            num_threads=[0, 32],
            cute_vector_widths=[1, 1],
        )
        ref = torch.nn.functional.softmax(x, dim=1)
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
        # No hoist accumulator names (no V-loop to hoist out of).
        self.assertNotIn("_helion_vfold_acc_", code)
