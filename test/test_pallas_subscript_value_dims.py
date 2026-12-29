"""Pallas loads whose subscript holds an entry that is no dim of the value.

An int, ``tile.begin``, an ``hl.grid`` index or a rank-0 tensor index selects
one element and makes no dim of the loaded value; an index tensor makes as
many as it has.  The position of an entry in its subscript is therefore not
a dim of the value: these tests put a ``None`` or a masked or clamped tile
behind such an entry and compare with eager PyTorch.

One-hot gathers contract the indexed axis of the resident block and
insert new axes at their positions in the result.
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

M, N = 128, 128


@helion.kernel(backend="pallas", static_shapes=True)
def int_then_none(x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    # table[1, None, tile_n] is [1, n]
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.shape):
        out[tile_m, tile_n] = x[tile_m, tile_n] + table[1, None, tile_n]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def int_then_none_col(x: torch.Tensor, colt: torch.Tensor) -> torch.Tensor:
    # colt[1, tile_m, None] is [m, 1]
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.shape):
        out[tile_m, tile_n] = x[tile_m, tile_n] + colt[1, tile_m, None]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def begin_then_none(x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    # table[tile_m.begin, None, tile_n] is [1, n]
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.shape):
        out[tile_m, tile_n] = x[tile_m, tile_n] + table[tile_m.begin, None, tile_n]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def grid_then_none(x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.grid(x.size(0)):
        for tile_n in hl.tile(x.size(1)):
            out[i, tile_n] = (x[i, tile_n] + table[i, None, tile_n])[0, :]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def window_int_then_none(table3: torch.Tensor, starts: torch.Tensor) -> torch.Tensor:
    # table3[1, None, :, begin + arange(128)] is [1, rows, 128]
    rows = hl.specialize(table3.size(1))
    out = torch.empty(
        [starts.size(0), rows, 128], dtype=table3.dtype, device=table3.device
    )
    for tile in hl.tile(starts.size(0), block_size=1):
        begin = starts[tile.begin] * 128
        out[tile, :, :] = table3[1, None, :, begin + hl.arange(128)]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def gather_2d_index_then_none(
    table1: torch.Tensor, idx2: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    # table1[idx2[tile_a, tile_b], None] is [a, b, 1]
    out = torch.zeros(idx2.shape, dtype=table1.dtype, device=table1.device)
    for tile_a, tile_b in hl.tile(idx2.shape):
        out[tile_a, tile_b] = (
            table1[idx2[tile_a, tile_b], None] + x[tile_a, tile_b][:, :, None]
        ).sum(-1)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def gather_then_int_then_none(table: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    # table[idx[tile_m], 3, None] is [m, 1]
    out = torch.zeros([idx.size(0), 1], dtype=table.dtype, device=table.device)
    for tile_m in hl.tile(idx.size(0)):
        out[tile_m, :] = table[idx[tile_m], 3, None]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def gather_then_none(
    table: torch.Tensor, idx: torch.Tensor, x3: torch.Tensor
) -> torch.Tensor:
    # table[idx[tile_m], None, tile_n] is [m, 1, n]
    out = torch.empty_like(x3)
    for tile_m, tile_n in hl.tile([x3.size(0), x3.size(2)]):
        out[tile_m, :, tile_n] = (
            table[idx[tile_m], None, tile_n] + x3[tile_m, :, tile_n]
        )
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def none_then_gather(
    table: torch.Tensor, idx: torch.Tensor, y3: torch.Tensor
) -> torch.Tensor:
    # table[None, idx[tile_m], tile_n] is [1, m, n]
    out = torch.empty_like(y3)
    for tile_m, tile_n in hl.tile([y3.size(1), y3.size(2)]):
        out[:, tile_m, tile_n] = (
            table[None, idx[tile_m], tile_n] + y3[:, tile_m, tile_n]
        )
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def int_then_gather(table3: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    # table3[1, idx[tile_m], tile_n] is [m, n]
    out = torch.empty(
        [idx.size(0), table3.size(2)], dtype=table3.dtype, device=table3.device
    )
    for tile_m, tile_n in hl.tile(out.shape):
        out[tile_m, tile_n] = table3[1, idx[tile_m], tile_n]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def int32_gather_then_int(itable3: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    # itable3[idx[tile_m], 1, tile_n] is [m, n]
    out = torch.zeros(
        [idx.size(0), itable3.size(2)], dtype=itable3.dtype, device=itable3.device
    )
    for tile_m, tile_n in hl.tile(out.shape):
        out[tile_m, tile_n] = itable3[idx[tile_m], 1, tile_n]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def int32_gather_short_subscript(
    itable3: torch.Tensor, idx: torch.Tensor
) -> torch.Tensor:
    # itable3[idx[tile_m]] is [m, 8, n]: the subscript names one of three dims
    out = torch.zeros(
        [idx.size(0), itable3.size(1), itable3.size(2)],
        dtype=itable3.dtype,
        device=itable3.device,
    )
    for tile_m in hl.tile(idx.size(0)):
        out[tile_m, :, :] = itable3[idx[tile_m]]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def index_offset_then_masked(x: torch.Tensor) -> torch.Tensor:
    # the column tile runs over 100 of the 128 columns: its mask is a mask of
    # the value's second dim, behind `tile_m.index + 1`, which keeps the first
    out = torch.zeros([x.size(0) - 1], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(out.size(0)):
        acc = hl.zeros([tile_m], dtype=x.dtype)
        for tile_n in hl.tile(100):
            acc = acc + x[tile_m.index + 1, tile_n].sum(-1)
        out[tile_m] = acc
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def index_offset_then_clamped(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(0) - 1, x.size(1)], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile(out.shape):
        out[tile_m, tile_n] = x[tile_m.index + 1, tile_n]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def rank0_index_then_masked(table: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    out = torch.zeros(
        [ids.size(0), table.size(1)], dtype=table.dtype, device=table.device
    )
    for tile_i, tile_n in hl.tile([ids.size(0), 100], block_size=[1, None]):
        out[tile_i, tile_n] = table[ids[tile_i.begin], tile_n][None, :]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def rank0_index_then_clamped(table3: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    out = torch.zeros(
        [ids.size(0), table3.size(1), table3.size(2)],
        dtype=table3.dtype,
        device=table3.device,
    )
    for tile_i, tile_n in hl.tile([ids.size(0), table3.size(2)], block_size=[1, None]):
        out[tile_i, :, tile_n] = table3[ids[tile_i.begin], :, tile_n][None, :, :]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def none_then_masked(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    # w[None, tile_n] is [1, n], under a column tile over 100 of 128 columns
    out = torch.zeros([x.size(0)], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        acc = hl.zeros([tile_m], dtype=x.dtype)
        for tile_n in hl.tile(100):
            acc = acc + (x[tile_m, tile_n] * w[None, tile_n]).sum(-1)
        out[tile_m] = acc
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def none_between_tile_and_masked(x: torch.Tensor) -> torch.Tensor:
    # x[tile_m, None, tile_n] is [m, 1, n]
    out = torch.zeros([x.size(0)], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(out.size(0)):
        acc = hl.zeros([tile_m], dtype=x.dtype)
        for tile_n in hl.tile(100):
            acc = acc + x[tile_m, None, tile_n].sum(-1)[:, 0]
        out[tile_m] = acc
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def none_first_then_masked(x: torch.Tensor) -> torch.Tensor:
    # x[None, tile_m, tile_n] is [1, m, n]; right before this commit too,
    # through an extra unit axis that the mask's own shape gave the value
    out = torch.zeros([x.size(0)], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        acc = hl.zeros([tile_m], dtype=x.dtype)
        for tile_n in hl.tile(100):
            acc = acc + x[None, tile_m, tile_n].squeeze(0).sum(-1)
        out[tile_m] = acc
    return out


@onlyBackends(["pallas"])
@skipUnlessPallas("JAX/Pallas TPU not available")
class TestPallasSubscriptValueDims(TestCase):
    def test_none_behind_a_scalar_index(self) -> None:
        """The new axis is a dim of the value, not a position of the subscript.

        Each of these loads put its unit axis one dim too far: a column where
        the value is a row (a wrong result when the blocks are square, a shape
        error otherwise), or an axis the value does not have.
        """
        x = torch.randn(M, N, device=DEVICE)
        table = torch.randn(M, N, device=DEVICE)
        colt = torch.randn(4, M, device=DEVICE)
        for blocks in ([128, 128], [32, 128]):
            with self.subTest(kernel="int_then_none", blocks=blocks):
                code, out = code_and_output(
                    int_then_none, (x, table), block_sizes=blocks
                )
                self.assertIn("jnp.expand_dims(table[1, :], axis=0)", code)
                torch.testing.assert_close(out, x + table[1][None, :])
        with self.subTest(kernel="int_then_none_col"):
            code, out = code_and_output(
                int_then_none_col, (x, colt), block_sizes=[32, 128]
            )
            self.assertIn("jnp.expand_dims(colt[1, :], axis=1)", code)
            torch.testing.assert_close(out, x + colt[1][:, None])
        with self.subTest(kernel="begin_then_none"):
            _, out = code_and_output(begin_then_none, (x, table), block_sizes=[32, 128])
            begins = (torch.arange(M, device=DEVICE) // 32) * 32
            torch.testing.assert_close(out, x + table[begins, :])
        with self.subTest(kernel="grid_then_none"):
            _, out = code_and_output(grid_then_none, (x, table), block_sizes=[128])
            torch.testing.assert_close(out, x + table)

    def test_hbm_window_behind_a_scalar_index_and_none(self) -> None:
        """The scratch of a window loaded from HBM has the value's dims
        without its unit axes; the unit axis is the first dim here, not the
        second."""
        table3 = torch.randn(2, 8, 512, device=DEVICE)
        starts = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=DEVICE)
        _, out = code_and_output(
            window_int_then_none, (table3, starts), pallas_loop_type="fori_loop"
        )
        expected = torch.stack([table3[1, :, b : b + 128] for b in range(0, 512, 128)])
        torch.testing.assert_close(out, expected)

    def test_new_axis_in_an_int32_gather(self) -> None:
        """The new axes of an int32 gather sit at dims of the gathered value:
        an index tensor of rank two makes two dims ahead of a ``None``, a
        scalar index none, and a ``None`` ahead of a table dim is no dim of
        the table.  An index element below zero counts from the end."""
        ids = torch.randint(-16, 16, (M,), dtype=torch.int32, device=DEVICE)
        itable = torch.randint(0, 100, (16, N), dtype=torch.int32, device=DEVICE)
        with self.subTest(kernel="gather_2d_index_then_none"):
            itable1 = itable[:, 0].contiguous()
            ids2 = torch.randint(-16, 16, (M, N), dtype=torch.int32, device=DEVICE)
            ix = torch.randint(0, 100, (M, N), dtype=torch.int32, device=DEVICE)
            _, out = code_and_output(
                gather_2d_index_then_none, (itable1, ids2, ix), block_sizes=[32, 128]
            )
            self.assertTrue(torch.equal(out, itable1[ids2.long()] + ix))
        with self.subTest(kernel="gather_then_int_then_none"):
            _, out = code_and_output(gather_then_int_then_none, (itable, ids))
            self.assertTrue(torch.equal(out, itable[ids.long(), 3][:, None]))
        with self.subTest(kernel="gather_then_none"):
            ix3 = torch.randint(0, 100, (M, 4, N), dtype=torch.int32, device=DEVICE)
            _, out = code_and_output(
                gather_then_none, (itable, ids, ix3), block_sizes=[32, 128]
            )
            self.assertTrue(torch.equal(out, itable[ids.long(), None, :] + ix3))

    def test_new_axis_in_a_float_gather(self) -> None:
        """The float path puts a new axis at its dim of the gathered value as
        well.  Behind an index tensor of rank two and behind a scalar index
        that is not the entry's position in the subscript, where the axis
        stood: an error when the kernel was traced.  These gathers select
        their row by the one-hot mask and do not multiply by it, so a NaN
        and an infinity in rows that no index selects stay out of the
        result, and a selected ``-0.0`` keeps its sign.  An index element
        below zero counts from the end, as eager counts it; one outside
        ``[-16, 16)`` selects no row and gathers 0."""
        ids = torch.randint(1, 15, (M,), dtype=torch.int32, device=DEVICE)
        table = torch.randn(16, N, device=DEVICE)
        table[0, :] = float("nan")
        table[15, :] = float("inf")
        table[7, :] = -0.0
        with self.subTest(kernel="gather_2d_index_then_none"):
            table1 = table[:, 0].contiguous()
            ids2 = torch.randint(-15, 15, (M, N), dtype=torch.int32, device=DEVICE)
            ids2[ids2 == 0] = 1
            # -1 reads the last row (inf) and -16 the first (NaN); eager
            # raises for 16 and for -17, which select no row here.
            ids2[0, 0] = -1
            ids2[0, 1] = -16
            ids2[0, 2] = 16
            ids2[0, 3] = -17
            x = torch.randn(M, N, device=DEVICE)
            code, out = code_and_output(
                gather_2d_index_then_none, (table1, ids2, x), block_sizes=[32, 128]
            )
            self.assertIn("jnp.max(jnp.where(", code)
            self.assertNotIn("dot_general", code)
            expected = table1[ids2.clamp(-16, 15).long()] + x
            expected[0, 2:4] = x[0, 2:4]
            torch.testing.assert_close(out, expected, equal_nan=True)
        with self.subTest(kernel="gather_then_int_then_none"):
            ids[0] = -1
            ids[1] = -16
            ids[2] = -9
            code, out = code_and_output(gather_then_int_then_none, (table, ids))
            self.assertNotIn("dot_general", code)
            expected = table[ids.long(), 3][:, None]
            torch.testing.assert_close(out, expected, equal_nan=True)
            held = ~expected.isnan()
            self.assertTrue(
                torch.equal(torch.signbit(out)[held], torch.signbit(expected)[held])
            )

    def test_float_gather_with_a_new_axis_before_a_table_dim(self) -> None:
        table = torch.randn(16, N, device=DEVICE)
        table[0, 0] = float("inf")
        idx = torch.randint(0, 16, (M,), dtype=torch.int32, device=DEVICE)
        y3 = torch.randn(4, M, N, device=DEVICE)
        _, out = code_and_output(
            none_then_gather, (table, idx, y3), block_sizes=[32, 128]
        )
        torch.testing.assert_close(out, table[None, idx.long(), :] + y3)
        x3 = torch.randn(M, 4, N, device=DEVICE)
        _, out = code_and_output(
            gather_then_none, (table, idx, x3), block_sizes=[32, 128]
        )
        torch.testing.assert_close(out, table[idx.long(), None, :] + x3)

    def test_clamped_gather_with_a_new_axis(self) -> None:
        # Each load must supply the same block of 128 columns before addition.
        idx = torch.randint(0, 16, (M,), dtype=torch.int32, device=DEVICE)
        for dtype in (torch.float32, torch.int32):
            with self.subTest(dtype=dtype):
                table = torch.randint(0, 100, (16, 100), dtype=dtype, device=DEVICE)
                x = torch.randint(0, 100, (M, 4, 100), dtype=dtype, device=DEVICE)
                _, out = code_and_output(
                    gather_then_none, (table, idx, x), block_sizes=[32, 128]
                )
                torch.testing.assert_close(out, table[idx.long(), None, :] + x)

    def test_clamped_gather_after_a_rank_two_index(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=False)
        def gather(table, idx, x):
            out = torch.empty_like(x)
            for m, n in hl.tile([x.size(0), x.size(2)]):
                out[m, :, n] = table[idx[m, :], n] + x[m, :, n]
            return out

        # The symbolic width is axis 1 of the table and axis 2 of the value.
        table = torch.randn(16, 100, device=DEVICE)
        idx = torch.randint(0, 16, (32, 8), dtype=torch.int32, device=DEVICE)
        x = torch.randn(32, 8, 100, device=DEVICE)
        _, out = code_and_output(gather, (table, idx, x), block_sizes=[32, 128])
        torch.testing.assert_close(out, table[idx.long()] + x)

    def test_fp16_gather_with_a_new_axis_after_a_rank_two_index(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def gather(table, idx):
            out = torch.empty(
                (idx.size(0), idx.size(1), table.size(1)),
                device=table.device,
                dtype=table.dtype,
            )
            for m in hl.tile(idx.size(0)):
                out[m, :, torch.newaxis] = table[idx[m, :], None]
            return out

        # Both subscripts leave the column slice implicit. The new axis
        # follows both index dimensions in the projected value.
        table = torch.randn(16, N, dtype=torch.float16)
        table[0, 0] = -0.0
        table[1, 1] = float("nan")
        idx = torch.arange(8 * N, dtype=torch.int32).reshape(8, N) % 16
        code, out = code_and_output(
            gather, (table.to(DEVICE), idx.to(DEVICE)), block_sizes=[8]
        )
        self.assertIn("table.bitcast(jnp.int16)[:, :]", code)
        self.assertIn("out.bitcast(jnp.int16)[:, :, :] =", code)
        self.assertTrue(
            torch.equal(
                out.cpu().view(torch.int16), table.view(torch.int16)[idx.long()]
            )
        )

    def test_gather_beside_a_scalar_index(self) -> None:
        """A scalar index takes its dim out of the resident block."""
        ids = torch.randint(0, 16, (M,), dtype=torch.int32, device=DEVICE)
        itable3 = torch.randint(0, 100, (16, 8, N), dtype=torch.int32, device=DEVICE)
        with self.subTest(kernel="int32_gather_then_int"):
            _, out = code_and_output(
                int32_gather_then_int, (itable3, ids), block_sizes=[32, 128]
            )
            self.assertTrue(torch.equal(out, itable3[ids.long(), 1, :]))
        with self.subTest(kernel="int32_gather_short_subscript"):
            # the block keeps the dims that the subscript does not name
            _, out = code_and_output(int32_gather_short_subscript, (itable3, ids))
            self.assertTrue(torch.equal(out, itable3[ids.long()]))
        with self.subTest(kernel="int_then_gather"):
            idx = torch.randint(0, M, (M,), dtype=torch.int32, device=DEVICE)
            table3 = torch.randn(4, M, N, device=DEVICE)
            _, out = code_and_output(
                int_then_gather, (table3, idx), block_sizes=[32, 128]
            )
            torch.testing.assert_close(out, table3[1, idx.long(), :])

    def test_gather_beside_a_negative_scalar_tensor(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def gather(table, sel, idx, before: hl.constexpr):
            out = torch.empty(
                (idx.size(0), table.size(2)), device=table.device, dtype=table.dtype
            )
            for m, n in hl.tile(out.shape):
                if before:
                    out[m, n] = table[sel, idx[m], n]
                else:
                    out[m, n] = table[idx[m], sel, n]
            return out

        table = torch.randn(4, 16, N, device=DEVICE)
        sel = torch.tensor(-1, dtype=torch.int32, device=DEVICE)
        idx = torch.randint(0, 16, (M,), dtype=torch.int32, device=DEVICE)
        for before in (True, False):
            panels = table if before else table.transpose(0, 1).contiguous()
            code, out = code_and_output(
                gather, (panels, sel, idx, before), block_sizes=[128, 128]
            )
            torch.testing.assert_close(out, table[-1, idx.long()])
            # The interpreter wraps negative starts implicitly. Mosaic needs
            # the normalized panel coordinate in the generated ref access.
            self.assertIn("jnp.where(sel[0] < 0, sel[0] + jnp.int32(4), sel[0])", code)

    def test_mask_beside_a_new_axis(self) -> None:
        """A load's mask is shaped for the value with its unit axes, so it is
        applied once the value has them.  It selects: the NaN and the
        infinity in columns that the tile of 100 excludes stay out of the
        sums."""
        x = torch.randn(M, N, device=DEVICE)
        x[0, 120] = float("nan")
        x[1, 121] = float("inf")
        w = torch.randn(N, device=DEVICE)
        for blocks in ([128, 128], [32, 128]):
            with self.subTest(kernel="none_then_masked", blocks=blocks):
                _, out = code_and_output(none_then_masked, (x, w), block_sizes=blocks)
                torch.testing.assert_close(
                    out, (x[:, :100] * w[None, :100]).sum(-1), rtol=1e-4, atol=1e-4
                )
            with self.subTest(kernel="none_between_tile_and_masked", blocks=blocks):
                _, out = code_and_output(
                    none_between_tile_and_masked, (x,), block_sizes=blocks
                )
                torch.testing.assert_close(
                    out, x[:, :100].sum(-1), rtol=1e-4, atol=1e-4
                )
            with self.subTest(kernel="none_first_then_masked", blocks=blocks):
                _, out = code_and_output(
                    none_first_then_masked, (x,), block_sizes=blocks
                )
                torch.testing.assert_close(
                    out, x[:, :100].sum(-1), rtol=1e-4, atol=1e-4
                )

    def test_mask_and_clamp_behind_an_entry_that_is_no_tile(self) -> None:
        """A tile's mask and its clamp belong to the dim of the value the
        tile makes: ``tile.index + 1`` keeps its dim, and a rank-0 tensor
        index has none."""
        x = torch.randn(129, N, device=DEVICE)
        for blocks in ([128, 128], [32, 128]):
            with self.subTest(kernel="index_offset_then_masked", blocks=blocks):
                _, out = code_and_output(
                    index_offset_then_masked, (x,), block_sizes=blocks
                )
                torch.testing.assert_close(
                    out, x[1:, :100].sum(-1), rtol=1e-4, atol=1e-4
                )
        with self.subTest(kernel="index_offset_then_clamped"):
            narrow = torch.randn(129, 100, device=DEVICE)
            _, out = code_and_output(
                index_offset_then_clamped, (narrow,), block_sizes=[32, 128]
            )
            torch.testing.assert_close(out, narrow[1:])
        ids = torch.randint(0, 16, (8,), dtype=torch.int32, device=DEVICE)
        with self.subTest(kernel="rank0_index_then_masked"):
            table = torch.randn(16, N, device=DEVICE)
            # in a column that the tile of 100 excludes
            table[ids[0], 120] = float("inf")
            _, out = code_and_output(rank0_index_then_masked, (table, ids))
            expected = torch.zeros(8, N, device=DEVICE)
            expected[:, :100] = table[ids.long(), :100]
            torch.testing.assert_close(out, expected)
        with self.subTest(kernel="rank0_index_then_clamped"):
            table3 = torch.randn(16, 8, 100, device=DEVICE)
            _, out = code_and_output(rank0_index_then_clamped, (table3, ids))
            torch.testing.assert_close(out, table3[ids.long()])
