"""``extra_mask`` on a Pallas memory op: a load applies it, a store declines it."""

from __future__ import annotations

import torch

import helion
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import onlyBackends
from helion._testing import skipUnlessPallas
import helion.language as hl


@helion.kernel(backend="pallas", static_shapes=True)
def masked_load(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile_m, tile_n in hl.tile(x.shape):
        out[tile_m, tile_n] = hl.load(
            x, [tile_m, tile_n], extra_mask=(tile_n.index < 64)[None, :]
        )
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def masked_load_in_an_inner_loop(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(0)], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        acc = hl.zeros([tile_m], dtype=x.dtype)
        for tile_n in hl.tile(x.size(1)):
            acc = acc + hl.load(
                x, [tile_m, tile_n], extra_mask=(tile_n.index < 64)[None, :]
            ).sum(-1)
        out[tile_m] = acc
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def masked_store(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        hl.store(out, [tile], x[tile], extra_mask=tile.index < 64)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def loads_under_python_bools(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    kept = torch.zeros_like(x)
    dropped = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        kept[tile] = hl.load(x, [tile], extra_mask=True) + 1.0
        dropped[tile] = hl.load(x, [tile], extra_mask=False) + 1.0
    return kept, dropped


@helion.kernel(backend="pallas", static_shapes=True)
def store_under_true(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        hl.store(out, [tile], x[tile], extra_mask=True)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def store_under_false(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        hl.store(out, [tile], x[tile], extra_mask=False)
    return out


@helion.kernel(backend="pallas", static_shapes=False)
def store_under_a_symbolic_bool(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        hl.store(out, [tile], x[tile], extra_mask=x.size(0) > 100000)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def loads_under_masks_with_dims_ahead(
    x: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    kept = torch.zeros_like(x)
    selected = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        kept[tile] = hl.load(
            x, [tile], extra_mask=hl.full([1, 1], True, dtype=torch.bool)
        )
        selected[tile] = hl.load(x, [tile], extra_mask=mask[tile][None, None, :])
    return kept, selected


@helion.kernel(backend="pallas", static_shapes=True)
def load_under_two_rows_of_masks(x: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = hl.load(x, [tile], extra_mask=rows[:, tile])
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def load_under_a_mask_with_the_block_ahead(
    x: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = hl.load(x, [tile], extra_mask=mask[tile][:, None])
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def load_under_another_tiles_mask(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for outer in hl.tile(x.size(0)):
        for tile in hl.tile(x.size(0)):
            out[tile] = hl.load(x, [tile], extra_mask=mask[outer])
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def load_with_a_new_axis_under_the_tiles_mask(
    x: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile, None] = hl.load(x, [tile, None], extra_mask=mask[tile])
    return out


@onlyBackends(["pallas"])
@skipUnlessPallas("JAX/Pallas TPU not available")
class TestPallasExtraMask(TestCase):
    def test_load_gives_zero_where_its_extra_mask_is_false(self) -> None:
        # Two column tiles of 128: the mask is false in half of the first and
        # in all of the second.
        x = torch.randn(128, 256, device=DEVICE)
        expected = torch.zeros_like(x)
        expected[:, :64] = x[:, :64]
        _, out = code_and_output(masked_load, (x,), block_sizes=[128, 128])
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        for loop_type in ("fori_loop", "emit_pipeline"):
            with self.subTest(loop_type=loop_type):
                _, sums = code_and_output(
                    masked_load_in_an_inner_loop,
                    (x,),
                    block_sizes=[128, 128],
                    pallas_loop_type=loop_type,
                )
                torch.testing.assert_close(
                    sums, x[:, :64].sum(-1), rtol=1e-4, atol=1e-4
                )

    def test_load_takes_a_mask_with_dims_of_one_element_ahead(self) -> None:
        """The load has its block's shape under a mask of more dims: dims of
        one element ahead of the block's are dropped, as an assignment drops
        them from its value.  A mask that is known not to fit is declined:
        two rows of masks, the tile's block ahead (one element at a block
        size of 1, which the compiler does not know), and a mask of the
        tile's elements where the subscript's ``None`` has one.  A size at
        the block's rank that the compiler cannot compare with the block's,
        another tile's, is neither declined nor dropped: the select
        broadcasts when the kernel is traced."""
        x = torch.randn(256, device=DEVICE)
        mask = torch.arange(256, device=DEVICE) % 3 == 0
        expected = torch.where(mask, x, 0.0)
        for block_size in (128, 2, 1):
            with self.subTest(block_size=block_size):
                _, (kept, selected) = code_and_output(
                    loads_under_masks_with_dims_ahead,
                    (x, mask),
                    block_sizes=[block_size],
                )
                torch.testing.assert_close(kept, x, rtol=0, atol=0)
                torch.testing.assert_close(selected, expected, rtol=0, atol=0)
        _, out = code_and_output(
            load_under_another_tiles_mask,
            (x[:128], mask[:128]),
            block_sizes=[128, 128],
        )
        torch.testing.assert_close(out, expected[:128], rtol=0, atol=0)
        rows = torch.stack([mask, ~mask])
        for kernel, args in (
            (load_under_two_rows_of_masks, (x, rows)),
            (load_under_a_mask_with_the_block_ahead, (x, mask)),
            (load_with_a_new_axis_under_the_tiles_mask, (x, mask)),
        ):
            with (
                self.subTest(kernel=kernel.name),
                self.assertRaisesRegex(
                    helion.exc.BackendUnsupported,
                    "extra_mask on hl.load whose dims are not the block's",
                ),
            ):
                code_and_output(kernel, args, block_sizes=[1])

    def test_store_declines_an_extra_mask(self) -> None:
        """The store would write the elements that its mask excludes."""
        x = torch.randn(128, device=DEVICE)
        with self.assertRaisesRegex(
            helion.exc.BackendUnsupported, "extra_mask on stores is not supported"
        ):
            code_and_output(masked_store, (x,))

    def test_a_bool_is_a_mask_of_every_element(self) -> None:
        """``True`` is no mask.  A mask that is false as a whole masks every
        element: a load under it gives 0, and a store under it, which would
        leave its block, is declined as a store under a tensor is.  A
        symbolic bool's value is not known when the kernel is compiled."""
        x = torch.randn(128, device=DEVICE)
        _, (kept, dropped) = code_and_output(loads_under_python_bools, (x,))
        torch.testing.assert_close(kept, x + 1.0, rtol=0, atol=0)
        torch.testing.assert_close(dropped, torch.ones_like(x), rtol=0, atol=0)
        _, out = code_and_output(store_under_true, (x,))
        torch.testing.assert_close(out, x, rtol=0, atol=0)
        for kernel in (store_under_false, store_under_a_symbolic_bool):
            with (
                self.subTest(kernel=kernel.name),
                self.assertRaisesRegex(
                    helion.exc.BackendUnsupported,
                    "extra_mask on stores is not supported",
                ),
            ):
                code_and_output(kernel, (x,))
