"""Pallas stores and atomics whose subscript holds a ``None``.

A ``None`` makes a unit axis of the stored value and indexes no dim of the
tensor: the ref takes the value without that axis, and an atomic gives its
previous value back with it.  A store through an index tensor and a store
on a carried row tile decline the form.
"""

from __future__ import annotations

import torch

import helion
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import onlyBackends
from helion._testing import skipIfPallasTpu
from helion._testing import skipUnlessPallas
from helion._testing import xfailIfPallasInterpret
from helion._testing import xfailIfPallasTpu
import helion.language as hl

M, N = 128, 128


@helion.kernel(backend="pallas", static_shapes=True)
def store_none_first(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile_m, tile_n in hl.tile(x.shape):
        out[None, tile_m, tile_n] = x[None, tile_m, tile_n] * 2
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def store_none_middle(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile_m, tile_n in hl.tile(x.shape):
        out[tile_m, None, tile_n] = x[tile_m, None, tile_n] * 2
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def store_none_twice(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile_m, tile_n in hl.tile(x.shape):
        out[None, tile_m, tile_n, None] = x[None, tile_m, tile_n, None] * 2
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def store_none_then_grid(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for i in hl.grid(x.size(0)):
        for tile_n in hl.tile(x.size(1)):
            out[None, i, tile_n] = x[None, i, tile_n] * 2
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def store_none_through_a_tile_twice(
    out: torch.Tensor, rows: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(y.size(0)):
        z = rows[0]
        out[z, tile.index, tile.index, None] = 1.0
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def store_tensor_through_a_tile_twice(
    out: torch.Tensor, rows: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(y.size(0)):
        z = rows[0]
        out[z, tile.index, tile.index] = y[tile]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def store_none_in_an_inner_loop(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile_m in hl.tile(x.size(0)):
        for tile_n in hl.tile(x.size(1)):
            out[tile_m, None, tile_n] = x[tile_m, None, tile_n] * 2
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def store_none_ahead_of_a_loop_on_the_tensor(x: torch.Tensor) -> torch.Tensor:
    # both loops stage ``out``
    m, n = x.size()
    out = torch.empty_like(x)
    for _ in hl.grid(1):
        for tile_m in hl.tile(m):
            out[tile_m, None, :] = (x[tile_m, :] + 1.0)[:, None, :]
            for tile_n in hl.tile(n):
                out[tile_m, tile_n] = out[tile_m, tile_n] + 2.0
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def store_none_inside_a_loop_on_the_tensor(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty_like(x)
    for _ in hl.grid(1):
        for tile_m in hl.tile(m):
            out[tile_m, :] = x[tile_m, :] + 1.0
            for tile_n in hl.tile(n):
                out[tile_m, None, tile_n] = (out[tile_m, tile_n] + 2.0)[:, None, :]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def store_none_beside_loops_on_the_tensor(x: torch.Tensor) -> torch.Tensor:
    # the store's own loop stages ``out`` once; the two loops after it do
    m, n = x.size()
    out = torch.empty_like(x)
    for _ in hl.grid(1):
        for tile_m in hl.tile(m):
            out[tile_m, None, :] = (x[tile_m, :] + 9.0)[:, None, :]
        for tile_m in hl.tile(m):
            out[tile_m, :] = x[tile_m, :] + 1.0
            for tile_n in hl.tile(n):
                out[tile_m, tile_n] = out[tile_m, tile_n] + 2.0
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def store_none_into_a_tensor_loaded_first(
    out: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    for tile_m in hl.tile(out.size(0)):
        for tile_n in hl.tile(out.size(1)):
            out[tile_m, tile_n, None] = (
                out[tile_m, tile_n, None] + x[tile_m, tile_n, None]
            )
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def store_none_into_a_tensor_stored_first(
    out: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    for tile_m in hl.tile(out.size(0)):
        for tile_n in hl.tile(out.size(1)):
            out[tile_m, tile_n, None] = x[tile_m, tile_n, None] * 2.0
            out[tile_m, tile_n, None] = out[tile_m, tile_n, None] + 1.0
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def store_none_beside_a_branch(
    out: torch.Tensor, x: torch.Tensor, y: torch.Tensor, flag: int
) -> tuple[torch.Tensor, torch.Tensor]:
    for tile_m in hl.tile(out.size(0)):
        for tile_n in hl.tile(out.size(1)):
            if flag > 0:
                y[tile_m, tile_n] = out[tile_m, tile_n] * 2.0
            out[tile_m, tile_n, None] = x[tile_m, tile_n, None]
    return out, y


@helion.kernel(backend="pallas", static_shapes=True)
def store_none_without_a_branch(
    out: torch.Tensor, x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    for tile_m in hl.tile(out.size(0)):
        for tile_n in hl.tile(out.size(1)):
            y[tile_m, tile_n] = out[tile_m, tile_n] * 2.0
            out[tile_m, tile_n, None] = x[tile_m, tile_n, None]
    return out, y


@helion.kernel(backend="pallas", static_shapes=True)
def store_none_in_a_branch(
    out: torch.Tensor, x: torch.Tensor, y: torch.Tensor, flag: int
) -> tuple[torch.Tensor, torch.Tensor]:
    for tile_m in hl.tile(out.size(0)):
        for tile_n in hl.tile(out.size(1)):
            y[tile_m, tile_n] = out[tile_m, tile_n] + x[tile_m, tile_n]
            if flag > 0:
                out[tile_m, tile_n, None] = y[tile_m, tile_n, None] + 1.0
    return out, y


@helion.kernel(backend="pallas", static_shapes=True)
def load_none_in_a_branch(
    out: torch.Tensor, x: torch.Tensor, y: torch.Tensor, flag: int
) -> tuple[torch.Tensor, torch.Tensor]:
    for tile_m in hl.tile(out.size(0)):
        for tile_n in hl.tile(out.size(1)):
            if flag > 0:
                y[tile_m, tile_n] = x[tile_m, tile_n, None][:, :, 0] * 2.0
            out[tile_m, tile_n] = x[tile_m, tile_n]
    return out, y


@helion.kernel(backend="pallas", static_shapes=True)
def atomic_add_none(x: torch.Tensor) -> torch.Tensor:
    out = torch.ones_like(x)
    for tile_m, tile_n in hl.tile(x.shape):
        hl.atomic_add(out, [tile_m, None, tile_n], x[tile_m, None, tile_n])
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def atomic_add_none_last(x: torch.Tensor) -> torch.Tensor:
    out = torch.ones_like(x)
    for tile_m, tile_n in hl.tile(x.shape):
        hl.atomic_add(out, [tile_m, tile_n, None], x[tile_m, tile_n, None])
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def atomic_previous_value(x: torch.Tensor) -> torch.Tensor:
    # the previous value is [m, 1, n], as a load through the subscript is
    out = torch.ones_like(x)
    seen = torch.zeros_like(x)
    for tile_m, tile_n in hl.tile(x.shape):
        prev = hl.atomic_add(out, [tile_m, None, tile_n], x[tile_m, None, tile_n])
        seen[tile_m, tile_n] = prev[:, 0, :] + 2
    return seen


@helion.kernel(backend="pallas", static_shapes=True)
def atomic_cas_none(x: torch.Tensor) -> torch.Tensor:
    out = torch.ones_like(x)
    for tile_m, tile_n in hl.tile(x.shape):
        expected = torch.ones_like(x[tile_m, None, tile_n])
        hl.atomic_cas(out, [tile_m, None, tile_n], expected, x[tile_m, None, tile_n])
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def scatter_none(values: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(values)
    for tile_m, tile_n in hl.tile(values.shape):
        out[idx[tile_m], None, tile_n] = values[tile_m, None, tile_n]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def scatter_rows(values: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(values)
    for tile_m, tile_n in hl.tile(values.shape):
        out[idx[tile_m], tile_n] = values[tile_m, tile_n]
    return out


@helion.kernel(backend="pallas")
def carried_none_first(seq_offsets: torch.Tensor, jagged: torch.Tensor):
    L, D = jagged.shape
    B = seq_offsets.shape[0] - 1
    out1 = torch.empty((L, D), dtype=jagged.dtype, device=jagged.device)
    out2 = torch.empty((L, D), dtype=jagged.dtype, device=jagged.device)
    for g in hl.grid(B):
        s, e = seq_offsets[g], seq_offsets[g + 1]
        for st in hl.tile(s, e):
            for dt in hl.tile(0, D):
                val = jagged[st, dt]
                out1[st, dt] = val + 1.0
                out2[None, st, dt] = (val + 2.0)[None, :, :]
    return out1, out2


@helion.kernel(backend="pallas")
def carried_none_middle(seq_offsets: torch.Tensor, jagged: torch.Tensor):
    L, D = jagged.shape
    B = seq_offsets.shape[0] - 1
    out1 = torch.empty((L, D), dtype=jagged.dtype, device=jagged.device)
    out2 = torch.empty((L, D), dtype=jagged.dtype, device=jagged.device)
    for g in hl.grid(B):
        s, e = seq_offsets[g], seq_offsets[g + 1]
        for st in hl.tile(s, e):
            for dt in hl.tile(0, D):
                val = jagged[st, dt]
                out1[st, dt] = val + 1.0
                out2[st, None, dt] = (val + 2.0)[:, None, :]
    return out1, out2


@helion.kernel(backend="pallas")
def carried_none_last(seq_offsets: torch.Tensor, jagged: torch.Tensor):
    L, D = jagged.shape
    B = seq_offsets.shape[0] - 1
    out1 = torch.empty((L, D), dtype=jagged.dtype, device=jagged.device)
    out2 = torch.empty((L, D), dtype=jagged.dtype, device=jagged.device)
    for g in hl.grid(B):
        s, e = seq_offsets[g], seq_offsets[g + 1]
        for st in hl.tile(s, e):
            for dt in hl.tile(0, D):
                val = jagged[st, dt]
                out1[st, dt] = val + 1.0
                out2[st, dt, None] = (val + 2.0)[:, :, None]
    return out1, out2


@onlyBackends(["pallas"])
@skipUnlessPallas("JAX/Pallas TPU not available")
class TestPallasSubscriptStores(TestCase):
    def test_new_axis_in_a_store(self) -> None:
        """The ref takes the stored value without the unit axes of the
        subscript's ``None`` entries; the value kept them and the store
        failed on its shape."""
        x = torch.randn(M, N, device=DEVICE)
        for kernel in (store_none_first, store_none_middle, store_none_twice):
            with self.subTest(kernel=kernel.name):
                _, out = code_and_output(kernel, (x,), block_sizes=[32, 128])
                torch.testing.assert_close(out, x * 2)
        with self.subTest(kernel="store_none_middle", ref="clamped"):
            # a dim of 100 under a block of 128: the value is sliced to the ref
            narrow = torch.randn(M, 100, device=DEVICE)
            code, out = code_and_output(
                store_none_middle, (narrow,), block_sizes=[32, 128]
            )
            self.assertIn("jnp.squeeze(v_1, axis=(1,))[:, :100]", code)
            torch.testing.assert_close(out, narrow * 2)
        with self.subTest(kernel="store_none_then_grid"):
            _, out = code_and_output(store_none_then_grid, (x,), block_sizes=[128])
            torch.testing.assert_close(out, x * 2)
        with self.subTest(kernel="store_none_in_an_inner_loop"):
            _, out = code_and_output(
                store_none_in_an_inner_loop,
                (x,),
                block_sizes=[32, 128],
                pallas_loop_type="fori_loop",
            )
            torch.testing.assert_close(out, x * 2)
        # A tensor value stored through two ``tile.index`` entries of one
        # tile is typed with the index tensors paired up, which is another
        # layout: declined (the new axis beside them:
        # test_new_axis_store_through_a_tile_twice).
        rows = torch.tensor([1, 0], dtype=torch.int32, device=DEVICE)
        y = torch.arange(8.0, device=DEVICE)
        with (
            self.subTest(kernel="store_tensor_through_a_tile_twice"),
            self.assertRaisesRegex(
                helion.exc.BackendUnsupported,
                "(?s)store of a tensor through a 0-d index tensor and one "
                "tile's index more than once",
            ),
        ):
            code_and_output(
                store_tensor_through_a_tile_twice,
                (torch.zeros(3, 8, 8, device=DEVICE), rows, y),
                block_sizes=[4],
            )
        # Two nested loops that each stage the stored tensor compute a
        # wrong result (KNOWN_GAPS.md,
        # pallas-nested-dma-scratch-binds-outer): a store with a new axis
        # into such a tensor is declined, in the outer loop, in the inner and
        # in a loop of its own beside the two.
        wide = torch.randn(128, 256, device=DEVICE)
        for kernel, loops in (
            (store_none_ahead_of_a_loop_on_the_tensor, 2),
            (store_none_inside_a_loop_on_the_tensor, 2),
            (store_none_beside_loops_on_the_tensor, 3),
        ):
            with (
                self.subTest(kernel=kernel.name),
                self.assertRaisesRegex(
                    helion.exc.BackendUnsupported,
                    "new axis .* into a tensor that two nested loops stage",
                ),
            ):
                code_and_output(
                    kernel,
                    (wide,),
                    block_sizes=[128] * loops,
                    pallas_loop_type="fori_loop",
                )

    @xfailIfPallasTpu(
        "Mosaic E2003: a block of the last dim at the tile's offset 4 is not "
        "provably a multiple of 128"
    )
    def test_new_axis_store_through_a_tile_twice(self) -> None:
        """A ``tile.index`` in a subscript is its tile, so two of them address
        the block of the tile, a dim each, also beside a 0-d index tensor and
        with a new axis, as compiled Helion writes the store (reference mode
        and PyTorch pair the two index tensors beside a 0-d one).  Tiles of
        4 along a last dim of 8, which the kernel takes as whole refs: on a
        TPU the offset 4 into the last dim is no multiple of 128.  Tiles of
        128 are the next test's."""
        rows = torch.tensor([1, 0], dtype=torch.int32, device=DEVICE)
        y = torch.arange(8.0, device=DEVICE)
        _, out = code_and_output(
            store_none_through_a_tile_twice,
            (torch.zeros(3, 8, 8, device=DEVICE), rows, y),
            block_sizes=[4],
        )
        expected = torch.zeros(3, 8, 8, device=DEVICE)
        expected[1, :4, :4] = 1.0
        expected[1, 4:, 4:] = 1.0
        torch.testing.assert_close(out, expected)

    @skipIfPallasTpu(
        "the blocks that no grid step visits hold what the output buffer held "
        "(KNOWN_GAPS.md, pallas-output-blocks-that-no-grid-step-visits)"
    )
    @xfailIfPallasInterpret(
        "the blocks that no grid step visits are NaN "
        "(KNOWN_GAPS.md, pallas-output-blocks-that-no-grid-step-visits)"
    )
    def test_new_axis_store_through_a_tile_twice_in_blocks_of_128(self) -> None:
        """Tiles of 128 make one grid dim the block index of dims 1 and 2,
        so no program visits the blocks off the diagonal, which compiled
        Helion's store leaves at zero (and so do reference mode's and
        PyTorch's, which pair the index tensors beside the 0-d one).  They
        come back as the launch's output buffer held them,
        NaN in interpret mode and by reading the device's memory on a TPU,
        with the new axis as without it on origin/main (KNOWN_GAPS.md,
        pallas-output-blocks-that-no-grid-step-visits).  This passes once
        the launch keeps them."""
        rows = torch.tensor([1, 0], dtype=torch.int32, device=DEVICE)
        y = torch.arange(256.0, device=DEVICE)
        _, out = code_and_output(
            store_none_through_a_tile_twice,
            (torch.zeros(3, 256, 256, device=DEVICE), rows, y),
            block_sizes=[128],
        )
        expected = torch.zeros(3, 256, 256)
        expected[1, :128, :128] = 1.0
        expected[1, 128:, 128:] = 1.0
        torch.testing.assert_close(out.cpu(), expected)

    def test_new_axis_store_into_a_tensor_an_inner_loop_loads_and_stores(
        self,
    ) -> None:
        """A store with a new axis into a tensor that an inner loop's body
        loads and stores: under ``fori_loop``, which fills its scratch, with
        the load ahead of the store, and under ``emit_pipeline`` with the
        loop's first statement storing the tensor."""
        x = torch.randn(128, 256, device=DEVICE)
        # The stored tensor is made anew from host values for each launch,
        # and the expected values from those: on a TPU a launch donates it,
        # and a lazy clone of one device tensor refers to its buffer.
        out = torch.randn(128, 256)
        _, result = code_and_output(
            store_none_into_a_tensor_loaded_first,
            (out.clone().to(DEVICE), x),
            block_sizes=[128, 128],
            pallas_loop_type="fori_loop",
        )
        torch.testing.assert_close(result.cpu(), out + x.cpu())
        _, result = code_and_output(
            store_none_into_a_tensor_stored_first,
            (out.clone().to(DEVICE), x),
            block_sizes=[128, 128],
            pallas_loop_type="emit_pipeline",
        )
        torch.testing.assert_close(result, x * 2.0 + 1.0)

    def test_new_axis_store_in_an_inner_loop_with_a_branch(self) -> None:
        """An inner loop stages what its own statements load and store, and
        not what only an ``if`` in its body does (KNOWN_GAPS.md,
        pallas-inner-loop-staging-misses-branch-accesses): a store with a new
        axis in such a loop is declined, in the loop's statements and in the
        branch.  It is lowered in a loop without an ``if`` and under
        ``unroll``, and a new axis in a load is no store."""
        x = torch.randn(128, 256, device=DEVICE)
        # The written tensors are made anew from host values for each launch,
        # and the expected values from those: on a TPU a launch donates them,
        # and a lazy clone of one device tensor refers to its buffer.
        out = torch.randn(128, 256)

        def written() -> tuple[torch.Tensor, torch.Tensor]:
            return out.clone().to(DEVICE), torch.zeros(128, 256, device=DEVICE)

        for kernel in (store_none_beside_a_branch, store_none_in_a_branch):
            for loop_type in ("fori_loop", "emit_pipeline"):
                with (
                    self.subTest(kernel=kernel.name, loop_type=loop_type),
                    self.assertRaisesRegex(
                        helion.exc.BackendUnsupported,
                        "new axis .* of a store in an inner loop whose body "
                        "holds an if",
                    ),
                ):
                    first, second = written()
                    code_and_output(
                        kernel,
                        (first, x, second, 1),
                        block_sizes=[128, 128],
                        pallas_loop_type=loop_type,
                    )
        first, second = written()
        _, (result, doubled) = code_and_output(
            store_none_without_a_branch,
            (first, x, second),
            block_sizes=[128, 128],
            pallas_loop_type="fori_loop",
        )
        torch.testing.assert_close(result, x)
        torch.testing.assert_close(doubled.cpu(), out * 2.0)
        first, second = written()
        _, (result, doubled) = code_and_output(
            store_none_beside_a_branch,
            (first, x, second, 1),
            block_sizes=[128, 128],
            pallas_loop_type="unroll",
        )
        torch.testing.assert_close(result, x)
        torch.testing.assert_close(doubled.cpu(), out * 2.0)
        first, second = written()
        _, (result, doubled) = code_and_output(
            load_none_in_a_branch,
            (first, x, second, 1),
            block_sizes=[128, 128],
            pallas_loop_type="fori_loop",
        )
        torch.testing.assert_close(result, x)
        torch.testing.assert_close(doubled, x * 2.0)

    def test_new_axis_in_an_atomic(self) -> None:
        """An atomic's operands lose the unit axes as a stored value does,
        and its result, the previous value, has them as a load has."""
        x = torch.randn(M, N, device=DEVICE)
        for kernel in (atomic_add_none, atomic_add_none_last):
            with self.subTest(kernel=kernel.name):
                _, out = code_and_output(kernel, (x,), block_sizes=[32, 128])
                torch.testing.assert_close(out, x + 1)
        with self.subTest(kernel="atomic_add_none", ref="clamped"):
            narrow = torch.randn(M, 100, device=DEVICE)
            _, out = code_and_output(atomic_add_none, (narrow,), block_sizes=[32, 128])
            torch.testing.assert_close(out, narrow + 1)
        with self.subTest(kernel="atomic_previous_value"):
            code, seen = code_and_output(
                atomic_previous_value, (x,), block_sizes=[32, 128]
            )
            self.assertIn("jnp.expand_dims(_prev, axis=1)", code)
            torch.testing.assert_close(seen, torch.full_like(x, 3.0))
        with self.subTest(kernel="atomic_cas_none"):
            _, out = code_and_output(atomic_cas_none, (x,), block_sizes=[32, 128])
            torch.testing.assert_close(out, x)

    def test_carried_store_declines_a_new_axis(self) -> None:
        """The ordered carry lays a store out by the dims of its tensor,
        which a ``None`` is none of: declined by name wherever the ``None``
        stands (two placements were declined for other reasons, the third
        failed in a ``zip``)."""
        seq_offsets = torch.tensor([0, 3, 16], dtype=torch.int32, device=DEVICE)
        jagged = torch.randn((16, 128), dtype=torch.float32, device=DEVICE)
        for kernel in (carried_none_first, carried_none_middle, carried_none_last):
            with (
                self.subTest(kernel=kernel.name),
                self.assertRaisesRegex(
                    helion.exc.BackendUnsupported, "ordered carry: a new axis"
                ),
            ):
                code_and_output(
                    kernel,
                    (seq_offsets, jagged),
                    block_sizes=[16, 128],
                    pallas_loop_type="fori_loop",
                )

    def test_store_through_an_index_tensor_declines_a_new_axis(self) -> None:
        """The one-hot scatter projects the value of the subscript's shape
        onto a block without the unit axis: declined by name where the store
        failed on its shape.  Without a ``None`` the store writes eager's
        rows, an index element below zero counted from the end."""
        values = torch.randn(M, N, device=DEVICE)
        idx = torch.randperm(M, device=DEVICE).to(torch.int32)
        with self.assertRaisesRegex(
            NotImplementedError, "Pallas scatter: a new axis .* is not supported"
        ):
            code_and_output(scatter_none, (values, idx), block_sizes=[32, 128])
        with self.subTest(kernel="scatter_rows"):
            signed = idx.clone()
            signed[::2] -= M
            _, out = code_and_output(
                scatter_rows, (values, signed), block_sizes=[32, 128]
            )
            expected = torch.zeros_like(values)
            expected[signed.long()] = values
            torch.testing.assert_close(out, expected)
