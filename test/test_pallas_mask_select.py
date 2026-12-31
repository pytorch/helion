"""A Pallas tile mask is a select: what the tile excludes stays out of the value.

A load under a tile that covers part of a dim, the ordered carry's write of
a jagged row tile, a resident subview's tail and the value of a store
through an index tensor zero the elements that the tile excludes.  A
multiply by the mask does that only for finite values (``0 * nan`` and
``0 * inf`` are NaN), so each test has a NaN or an infinity in an excluded
element, in the input or in the stored value, and compares with eager
PyTorch.  The store through an index tensor also keeps the row that a lane
past its tile's range names, including when an inner loop stages its target.
"""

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
def masked_row_sums(x: torch.Tensor) -> torch.Tensor:
    # the column tile runs over 100 of the 128 columns
    out = torch.zeros([x.size(0)], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        acc = hl.zeros([tile_m], dtype=x.dtype)
        for tile_n in hl.tile(100):
            acc = acc + x[tile_m, tile_n].sum(-1)
        out[tile_m] = acc
    return out


@helion.kernel(backend="pallas")
def carried_reciprocal(
    seq_offsets: torch.Tensor, jagged: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    L, D = jagged.shape
    B = seq_offsets.shape[0] - 1
    out1 = torch.empty((L, D), dtype=jagged.dtype, device=jagged.device)
    out2 = torch.empty((L, D), dtype=jagged.dtype, device=jagged.device)
    for g in hl.grid(B):
        s, e = seq_offsets[g], seq_offsets[g + 1]
        for st in hl.tile(s, e):
            for dt in hl.tile(0, D):
                val = jagged[st, dt]
                # the masked load is 0 in the rows of another group: 1 / 0
                out1[st, dt] = 1.0 / val
                out2[st, dt] = val + 2.0
    return out1, out2


@helion.kernel(backend="pallas", static_shapes=True)
def ragged_tail(x: torch.Tensor, out: torch.Tensor) -> None:
    # three live rows tiled by two: the second run reads a padding row
    for _request in hl.grid(1):
        acc = hl.zeros([2, 128], dtype=torch.float32)
        for outer in hl.tile(3, block_size=4):
            x_block = x[outer, :, :]
            live = outer.end - outer.begin
            for local in hl.tile(live, block_size=2):
                acc = acc + x_block[local.index, :, :].float().sum(dim=0)
        out[0, :, :] = acc.to(out.dtype)


@helion.kernel(backend="pallas", static_shapes=True)
def scatter_elements(
    out: torch.Tensor, idx: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(idx.size(0)):
        out[idx[tile]] = x[tile]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def scatter_reciprocals(
    out: torch.Tensor, idx: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(idx.size(0)):
        out[idx[tile]] = 1.0 / x[tile]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def scatter_rows_of_reciprocals(
    out: torch.Tensor, idx: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(idx.size(0)):
        out[idx[tile], :] = 1.0 / x[tile, :]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def scatter_under_an_inner_tile(
    out: torch.Tensor, idx: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(idx.size(0)):
        for tile_n in hl.tile(out.size(1)):
            out[idx[tile], tile_n] = x[tile, tile_n]
    return out


@onlyBackends(["pallas"])
@skipUnlessPallas("JAX/Pallas TPU not available")
class TestPallasMaskSelect(TestCase):
    def test_masked_load_drops_what_its_tile_excludes(self) -> None:
        """A NaN and an infinity in columns that the tile of 100 never covers
        stay out of their rows' sums."""
        x = torch.randn(128, 128, device=DEVICE)
        x[0, 120] = float("nan")
        x[5, 101] = float("inf")
        code, out = code_and_output(masked_row_sums, (x,), block_sizes=[32, 128])
        self.assertIn("load = jnp.where(", code)
        torch.testing.assert_close(out, x[:, :100].sum(-1), rtol=1e-4, atol=1e-4)

    def test_carried_store_drops_what_another_group_owns(self) -> None:
        """Each group's window covers rows of the other.  The value a group
        stores there is an infinity although the input is finite, and the
        carry's write leaves it out: a multiply made it NaN, which the saved
        carry then folded into the rows the next group owns."""
        seq_offsets = torch.tensor([0, 3, 16], dtype=torch.int32, device=DEVICE)
        jagged = torch.ones((16, 128), dtype=torch.float32, device=DEVICE)
        _, (out1, out2) = code_and_output(
            carried_reciprocal,
            (seq_offsets, jagged),
            block_sizes=[16, 128],
            pallas_loop_type="fori_loop",
        )
        torch.testing.assert_close(out1, 1.0 / jagged)
        torch.testing.assert_close(out2, jagged + 2.0)

    def test_resident_subview_tail_drops_its_padding_row(self) -> None:
        """The fourth row is outside the live extent of three: an infinity
        there stays out of the sum of rows 0 to 2."""
        rows = torch.tensor([1.0, 2.0, 4.0, float("inf")], device=DEVICE)
        x = rows[:, None, None].expand(4, 2, 128).contiguous()
        out = torch.empty(1, 2, 128, device=DEVICE, dtype=torch.float32)
        code_and_output(ragged_tail, (x, out), pallas_loop_type="fori_loop")
        torch.testing.assert_close(out, torch.full_like(out, 7.0))

    def test_store_through_an_index_tensor_keeps_the_row_of_its_padding_lanes(
        self,
    ) -> None:
        """The six indices load into a block of eight, and the two lanes past
        them hold the index 0 and the value 0.  Those lanes name no row:
        left in, the last of them stored its 0 into row 0."""
        idx = torch.tensor([3, 4, 5, 1, 2, 6], dtype=torch.int32, device=DEVICE)
        x = torch.arange(1.0, 7.0, device=DEVICE)
        target = torch.full((8,), 7.0, device=DEVICE)
        expected = target.clone()
        expected[idx.long()] = x
        code, out = code_and_output(scatter_elements, (target, idx, x))
        torch.testing.assert_close(out, expected)
        self.assertIn("lane_rows", code)

    def test_store_through_an_index_tensor_drops_its_padding_lanes_value(self) -> None:
        """``1.0 / x[tile]`` is an infinity in the two lanes past the six
        indices.  Multiplied by the 0 of a lane without a row, that value
        made every row that the store names NaN."""
        idx = torch.tensor([3, 4, 5, 1, 2, 6], dtype=torch.int32, device=DEVICE)
        x = torch.arange(1.0, 7.0, device=DEVICE)
        wide = x[:, None] + torch.arange(4.0, device=DEVICE)
        for kernel, shape, source in (
            (scatter_reciprocals, (8,), x),
            (scatter_rows_of_reciprocals, (8, 4), wide),
        ):
            with self.subTest(kernel=kernel.name):
                target = 10 + torch.arange(
                    float(torch.Size(shape).numel()), device=DEVICE
                ).reshape(shape)
                expected = target.clone()
                expected[idx.long()] = 1.0 / source
                code, out = code_and_output(
                    kernel, (target, idx, source), block_sizes=[8]
                )
                torch.testing.assert_close(out, expected)
                self.assertIn("lane_values", code)

    def test_store_through_an_index_tensor_in_an_inner_loop(self) -> None:
        """Padded lanes name no row and unnamed rows retain the input."""
        for rows, start, step in [(128, 1, 1), (256, 0, 2)]:
            idx = torch.arange(start, rows, step, dtype=torch.int32)
            x = 1.0 + torch.arange(idx.numel() * 4, dtype=torch.float32).reshape(-1, 4)
            for loop_type in ("unroll", "fori_loop", "emit_pipeline"):
                with self.subTest(loop_type=loop_type, rows=rows):
                    target = torch.full((rows, 4), 7.0, device=DEVICE)
                    expected = torch.full((rows, 4), 7.0)
                    expected[idx.long()] = x
                    code, out = code_and_output(
                        scatter_under_an_inner_tile,
                        (target, idx.to(DEVICE), x.to(DEVICE)),
                        block_sizes=[128, 128],
                        pallas_loop_type=loop_type,
                    )
                    torch.testing.assert_close(out.cpu(), expected)
                    if rows == 128:
                        self.assertIn("lane_rows", code)

    def test_staged_scatter_into_a_scalar_panel(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def scatter(
            out: torch.Tensor, idx: torch.Tensor, panels: torch.Tensor, x: torch.Tensor
        ) -> torch.Tensor:
            for _g in hl.grid(1):
                for row in hl.tile(idx.size(0)):
                    out[idx[row], panels[row.begin], :, :] = x[row, :, :]
            return out

        target = torch.full((32, 2, 8, 128), 7.0, device=DEVICE)
        indices = torch.arange(32, dtype=torch.int32, device=DEVICE)
        panels = torch.ones(32, dtype=torch.int32, device=DEVICE)
        values = torch.ones((32, 8, 128), device=DEVICE)
        _, result = code_and_output(
            scatter,
            (target, indices, panels, values),
            block_sizes=[16],
            pallas_loop_type="fori_loop",
        )
        expected = torch.full((32, 2, 8, 128), 7.0)
        expected[:, 1] = 1
        torch.testing.assert_close(result.cpu(), expected)

    def test_scatter_into_a_clamped_symbolic_window(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=False)
        def scatter(
            out: torch.Tensor, idx: torch.Tensor, x: torch.Tensor
        ) -> torch.Tensor:
            for col in hl.tile(out.size(1)):
                for row in hl.tile(idx.size(0)):
                    out[idx[row], col] = x[row, col]
            return out

        target = torch.full((128, 4), 7.0, device=DEVICE)
        indices = torch.arange(128, dtype=torch.int32, device=DEVICE)
        values = torch.ones_like(target)
        _, result = code_and_output(
            scatter,
            (target, indices, values),
            block_sizes=[128, 128],
            pallas_loop_type="emit_pipeline",
        )
        torch.testing.assert_close(result, values)

    def test_scatter_into_a_bounded_slice(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def scatter(
            out: torch.Tensor, idx: torch.Tensor, x: torch.Tensor
        ) -> torch.Tensor:
            for _g in hl.grid(1):
                for row in hl.tile(idx.size(0)):
                    out[idx[row], 128:256] = x[row, :]
            return out

        target = torch.full((128, 256), 7.0, device=DEVICE)
        indices = torch.arange(128, dtype=torch.int32, device=DEVICE)
        values = torch.ones((128, 128), device=DEVICE)
        _, result = code_and_output(
            scatter,
            (target, indices, values),
            block_sizes=[128],
            pallas_loop_type="fori_loop",
        )
        torch.testing.assert_close(result[:, :128], torch.full_like(values, 7))
        torch.testing.assert_close(result[:, 128:], values)

    def test_bounded_load_uses_the_selected_columns(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def read(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty((128, 128), dtype=x.dtype, device=x.device)
            for _g in hl.grid(1):
                for row in hl.tile(128):
                    out[row, :] = x[row, 128:256]
            return out

        x = torch.arange(128 * 256, device=DEVICE, dtype=torch.float32).reshape(
            128, 256
        )
        for mode in ("fori_loop", "emit_pipeline"):
            code, result = code_and_output(
                read, (x,), block_sizes=[128], pallas_loop_type=mode
            )
            torch.testing.assert_close(result, x[:, 128:])
            if mode == "emit_pipeline":
                self.assertIn("in_specs=", code)

    def test_conditional_writes_to_other_operands(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def update(
            x: torch.Tensor, out: torch.Tensor, y: torch.Tensor, flag: int
        ) -> tuple[torch.Tensor, torch.Tensor]:
            for tm in hl.tile(out.size(0)):
                for tn in hl.tile(out.size(1)):
                    v = x[tm, tn]
                    if flag > 0:
                        y[tm, tn, None] = out[tm, tn, None] * 2
                        out[tm, tn] = v
            return out, y

        x = torch.ones((128, 256), device=DEVICE)
        _, (updated, old) = code_and_output(
            update,
            (x, torch.full_like(x, 7), torch.zeros_like(x), 1),
            block_sizes=[128, 128],
            pallas_loop_type="emit_pipeline",
        )
        torch.testing.assert_close(updated, x)
        torch.testing.assert_close(old, torch.full_like(x, 14))

    def test_symbolic_full_slice_beside_padded_loop(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=False)
        def copy(
            x: torch.Tensor, explicit: hl.constexpr
        ) -> tuple[torch.Tensor, torch.Tensor]:
            a, b = torch.empty_like(x), torch.empty_like(x)
            for _g in hl.grid(1):
                for col in hl.tile(x.size(1)):
                    if explicit:
                        a[:, col] = x[0:, col]
                    else:
                        a[:, col] = x[:, col]
                for row in hl.tile(x.size(0)):
                    b[row, :] = x[row, :]
            return a, b

        x = torch.randn(384, 128, device=DEVICE)
        for explicit in (False, True):
            _, (a, b) = code_and_output(
                copy,
                (x, explicit),
                block_sizes=[128, 256],
                pallas_loop_type="fori_loop",
            )
            torch.testing.assert_close(a, x)
            torch.testing.assert_close(b, x)
