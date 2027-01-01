"""Tensor bounds and partial tile windows in the Pallas interpreter."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipIfPallasTpu
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
import helion.language as hl

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["pallas"]),
    skipIfRefEagerMark("checks errors of the compile and the launch"),
]

_INTERPRETER = "measured under Pallas's interpreter only"
_REFUSAL = "a 0-dim tensor as a bound of a loop outside device code"


@helion.kernel(backend="pallas", static_shapes=True, autotune_effort="none")
def _a_tensor_for_the_end(
    x: torch.Tensor, end: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(end):
        out[tile] = x[tile] + 1
    return out


@helion.kernel(backend="pallas", static_shapes=True, autotune_effort="none")
def _a_tensor_for_the_begin(
    x: torch.Tensor, begin: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(begin, 8):
        out[tile] = x[tile] + 1
    return out


@helion.kernel(backend="pallas", static_shapes=True, autotune_effort="none")
def _a_tensor_beside_an_empty_axis(
    end: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for rows, cols in hl.tile([0, end], block_size=[1, 4]):
        out[rows, cols] = 1
    return out


def _operands(bound: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.arange(64, dtype=torch.float32, device=DEVICE) / 8
    return x, bound.to(DEVICE), torch.zeros(64, device=DEVICE)


@pytest.mark.parametrize(
    "kernel", [_a_tensor_for_the_end, _a_tensor_for_the_begin], ids=["end", "begin"]
)
def test_a_0_dim_tensor_as_a_root_loops_bound_is_refused(
    kernel: helion.Kernel,
) -> None:
    """The refusal names the form and stands at the loop; the launch raised
    ``IndexError``."""
    with pytest.raises(helion.exc.BackendUnsupported, match=_REFUSAL) as refusal:
        kernel(*_operands(torch.tensor(3, dtype=torch.int32)))
    assert "hl.tile(" in str(refusal.value)


@skipIfPallasTpu(_INTERPRETER)
def test_a_0_dim_tensor_beside_a_literally_empty_axis_launches_nothing() -> None:
    """The control of the refusal: the count of a grid with a literally
    empty axis is 0 and reads no bound, so the kernel compiles, launches
    nothing and leaves ``out`` as it was."""
    end = torch.tensor(3, dtype=torch.int32, device=DEVICE)
    out = torch.full((8, 8), 7.0, device=DEVICE)
    result = _a_tensor_beside_an_empty_axis(end, out)
    torch.testing.assert_close(result, torch.full((8, 8), 7.0, device=DEVICE))


@skipIfPallasTpu(_INTERPRETER)
@pytest.mark.parametrize("kernel", [_a_tensor_for_the_end, _a_tensor_for_the_begin])
def test_a_one_element_tensor_as_a_root_loop_bound(kernel: helion.Kernel) -> None:
    x, bound, out = _operands(torch.tensor([3], dtype=torch.int32))
    for n in (3, 0, 7, 8, 4):
        bound.fill_(n)
        out.fill_(-73)
        expected = out.clone()
        window = slice(n) if kernel is _a_tensor_for_the_end else slice(n, 8)
        expected[window] = x[window] + 1
        torch.testing.assert_close(kernel(x, bound, out), expected)


@skipIfPallasTpu(_INTERPRETER)
def test_one_element_bound_keeps_other_block_specs() -> None:
    @helion.kernel(
        backend="pallas", static_shapes=False, config=helion.Config(block_sizes=[128])
    )
    def update(x, out, end):
        for t in hl.tile(end):
            out[t] = x[t] + 1
        return out

    x = torch.arange(384, dtype=torch.float32, device=DEVICE)
    code = update.bind(
        (x, torch.empty_like(x), torch.tensor([129], device=DEVICE, dtype=torch.int32))
    ).to_code()
    assert code.count("((128,), (0,))") == 2
    for n in (129, 0, 3, 384):
        out = torch.full_like(x, -73)
        expected = out.clone()
        expected[:n] = x[:n] + 1
        end = torch.tensor([n], dtype=torch.int32, device=DEVICE)
        torch.testing.assert_close(update(x, out, end), expected)


@skipIfPallasTpu(_INTERPRETER)
def test_tensor_stop_clips_each_operand_independently() -> None:
    @helion.kernel(
        backend="pallas", static_shapes=False, config=helion.Config(block_sizes=[])
    )
    def read(x, out, end):
        masked = torch.full_like(out, -73)
        sums = torch.full_like(out, -73)
        for t in hl.tile(end, block_size=4):
            out[t] = x[t.index]
            masked[t] = hl.load(x, [t.index], extra_mask=t.index >= 0)
            sums[t] = x[t].sum()
        return out, masked, sums

    eager = helion.kernel(read.fn, ref_mode=helion.RefMode.EAGER)
    end = torch.tensor([8], device=DEVICE, dtype=torch.int32)
    initial = torch.full((8,), -73.0, device=DEVICE)
    # The second program must see the edge, zero, and an empty slice
    # respectively. A bare tile alone broadcasts a one-word operand.
    for size, stop in ((4, 8), (4, 3), (4, 7), (1, 8), (6, 8)):
        end.fill_(stop)
        x = torch.arange(size, device=DEVICE, dtype=initial.dtype) + 1
        torch.testing.assert_close(
            read(x, initial.clone(), end), eager(x, initial.clone(), end)
        )


@skipIfPallasTpu(_INTERPRETER)
def test_empty_tile_slice_has_room_for_the_whole_transfer() -> None:
    import jax.numpy as jnp

    @helion.kernel(
        backend="pallas", static_shapes=False, config=helion.Config(block_sizes=[])
    )
    def reduce(x):
        out = x.new_zeros(4)
        for t in hl.tile(4, block_size=4):
            out[t] = (x[t] + 1).sum()
        return out

    for size in (0, 3, 0):
        x = torch.zeros(size, device=DEVICE, dtype=torch.float32)
        torch.testing.assert_close(reduce(x), x.new_full((4,), size))
    assert reduce.jax_fn(jnp.empty((0,), dtype=jnp.float32)).tolist() == [0] * 4


@skipIfPallasTpu(_INTERPRETER)
def test_empty_view_of_a_written_owner() -> None:
    @helion.kernel(
        backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
    )
    def update(x):
        empty = x[:0]
        for t in hl.tile(4, block_size=4):
            empty[t] = 9.0
            x[t] = (empty[t] + 1).sum()
        return x

    # The owner has room for the window. Its live view has no words
    # to update or reduce, even after the store to that view.
    x = torch.ones(8, device=DEVICE)
    torch.testing.assert_close(update(x), x.new_tensor([0] * 4 + [1] * 4))


@skipIfPallasTpu(_INTERPRETER)
@pytest.mark.parametrize("rows", [8, 4])
def test_runtime_prefix_preserves_grid_windows(rows: int) -> None:
    @helion.kernel(
        backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
    )
    def update(x, out, n: int, rows: hl.constexpr):
        for i, j in hl.tile([n, 512], block_size=[rows, 128]):
            out[i, j] = x[i, j] + 1
        return out

    x = torch.arange(64 * 512, dtype=torch.float32, device=DEVICE).reshape(64, 512)
    initial = torch.full_like(x, -73)
    # Eight rows fit a TPU block. Four rows require a resident axis,
    # so programs updating the same column block must stay consecutive.
    if rows == 8:
        code = update.bind((x, initial, 64, rows)).to_code()
        assert code.count("((8, 128), (0, 1))") == 2
        assert "_ds_pad_dims" not in code
    for n in (64, 13, 72, 63):
        expected = initial.clone()
        expected[:n] = x[:n] + 1
        torch.testing.assert_close(update(x, initial.clone(), n, rows), expected)


@skipIfPallasTpu(_INTERPRETER)
def test_constant_output_does_not_reorder_another_outputs_blocks() -> None:
    @helion.kernel(
        backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
    )
    def update(x, out, aux, n: int):
        for i, j in hl.tile([n, 256], block_size=[8, 64]):
            out[i, j] = x[i, j] + 1
            if j.begin == 0:
                aux[i] = 1.0
        return out, aux

    x = torch.arange(64 * 256, device=DEVICE, dtype=torch.float32).reshape(64, 256)
    # Each row block takes four column steps. The one resident vector
    # spans the entire launch and imposes no ordering on those steps.
    for n in (64, 13, 72):
        out = torch.full_like(x, -73)
        aux = x.new_full((64,), -73)
        expected, rows = out.clone(), aux.clone()
        expected[:n] = x[:n] + 1
        rows[:n] = 1
        if n == 64:
            code = update.bind((x, out, aux, n)).to_code()
            assert code.count("((8, None), (0, None))") == 2
        torch.testing.assert_close(update(x, out, aux, n), (expected, rows))


@skipIfPallasTpu(_INTERPRETER)
def test_conflicting_output_block_orders() -> None:
    @helion.kernel(
        backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
    )
    def update(x, out):
        transposed = torch.empty_like(x)
        for i, j in hl.tile([32, 32], block_size=[8, 8]):
            out[i, j] = x[i, j] + 1
            transposed[j, i] = x[i, j].T + 2
        return out, transposed

    # Both outputs are blocked by row alone, in opposite orientations.
    # Whichever axis runs fastest, one panel must be revisited.
    x = torch.arange(32 * 32, device=DEVICE, dtype=torch.float32).reshape(32, 32)
    result = update(x, torch.full_like(x, -73))
    torch.testing.assert_close(result, (x + 1, x.T + 2))


@skipIfPallasTpu(_INTERPRETER)
def test_computed_head_coordinates_share_each_row_block() -> None:
    @helion.kernel(
        backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
    )
    def update(x, out):
        for bh, rows in hl.tile([4, 64], block_size=[1, 16]):
            out[bh.begin // 2, bh.begin % 2, rows, :] = x[bh.begin, rows, :]
        return out

    x = torch.arange(4 * 64 * 128, device=DEVICE, dtype=torch.float32).reshape(
        4, 64, 128
    )
    out = x.new_full((2, 2, 64, 128), -73)
    code = update.bind((x, out)).to_code()
    assert "((None, None, 16, None), (None, None, 0, None))" in code
    torch.testing.assert_close(update(x, out), x.reshape_as(out))


@skipIfPallasTpu(_INTERPRETER)
def test_runtime_prefix_fits_a_singleton_output() -> None:
    @helion.kernel(
        backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
    )
    def update(x, out, n: int):
        for t in hl.tile(n, block_size=4):
            out[t] = x[t] + 1
        return out

    x = torch.tensor([3.0], device=DEVICE)
    for stop in (1, 0, 1):
        out = torch.full_like(x, -73)
        expected = x + 1 if stop else out.clone()
        torch.testing.assert_close(update(x, out, stop), expected)


@skipIfPallasTpu(_INTERPRETER)
def test_other_operands_extent_can_cross_the_grid_bound() -> None:
    @helion.kernel(
        backend="pallas", static_shapes=False, config=helion.Config(block_sizes=[])
    )
    def copy(x, out):
        for i, j in hl.tile(out.size(), block_size=[8, 128]):
            out[i, j] = x[i.index, j]
        return out

    rows = torch.arange(32, device=DEVICE)
    for size in (48, 32, 11, 40):
        x = torch.arange(size * 256, device=DEVICE, dtype=torch.float32).reshape(
            size, 256
        )
        out = x.new_full((32, 256), -73)
        if size == 48:
            code = copy.bind((x, out)).to_code()
            assert code.count("((8, 128), (0, 1))") == 2
            assert "_PallasOffsetRef" not in code
        torch.testing.assert_close(copy(x, out), x[rows.clamp_max(size - 1)])


@skipIfPallasTpu(_INTERPRETER)
@pytest.mark.parametrize("mode", ["fori_loop", "emit_pipeline"])
def test_runtime_prefix_streams_longer_inputs(mode: str) -> None:
    @helion.kernel(
        backend="pallas",
        static_shapes=False,
        config=helion.Config(block_sizes=[], pallas_loop_type=mode),
    )
    def copy(x, out, n: int):
        for _ in hl.grid(1):
            for t in hl.tile(n, block_size=8):
                out[t, :] = x[t.index, :]
        return out

    initial = torch.full((64, 128), -73.0, device=DEVICE)
    # Cross the comparison in both directions on the same kernel.
    for size, n in ((96, 63), (16, 63), (16, 15), (96, 64)):
        x = torch.arange(size * 128, device=DEVICE, dtype=initial.dtype).reshape(
            size, 128
        )
        if size == 96 and n == 63:
            code = copy.bind((x, initial, n)).to_code()
            assert "_hbm_arg_indices=[0, 1]" in code
            assert "_PallasOffsetRef" not in code
        expected = initial.clone()
        expected[:n] = x[torch.arange(n, device=DEVICE).clamp_max(size - 1)]
        torch.testing.assert_close(copy(x, initial.clone(), n), expected)


@skipIfPallasTpu(_INTERPRETER)
@pytest.mark.parametrize("mode", ["fori_loop", "emit_pipeline"])
def test_loaded_inner_stop_streams_only_physical_blocks(mode: str) -> None:
    @helion.kernel(
        backend="pallas",
        static_shapes=True,
        config=helion.Config(block_sizes=[], pallas_loop_type=mode),
    )
    def reduce(x, ends):
        out = x.new_zeros(ends.size(0))
        for i in hl.grid(ends.size(0)):
            for t in hl.tile(ends[i], block_size=8):
                out[i] = x[t.index, :].sum((0, 1))
        return out

    x = torch.arange(11 * 128, device=DEVICE, dtype=torch.float32).reshape(11, 128)
    ends = torch.tensor([8, 13, 24], dtype=torch.int32, device=DEVICE)
    code = reduce.bind((x, ends)).to_code()
    assert "_hbm_arg_indices" in code
    eager = helion.kernel(reduce.fn, ref_mode=helion.RefMode.EAGER)
    torch.testing.assert_close(reduce(x, ends), eager(x, ends))


@skipIfPallasTpu(_INTERPRETER)
@pytest.mark.parametrize("mode", ["fori_loop", "emit_pipeline"])
def test_loaded_inner_stop_streams_bounded_writes(mode: str) -> None:
    @helion.kernel(
        backend="pallas",
        static_shapes=True,
        config=helion.Config(block_sizes=[], pallas_loop_type=mode),
    )
    def update(x, out, rows, lengths):
        for b in hl.grid(lengths.size(0)):
            for t in hl.tile(lengths[b], block_size=8):
                out[b, t, :, :] = x[b, t, :, :] + 1
                rows[b, t.index, :] = t.index[:, None].float() + 1
        return out, rows

    # Leading dimensions allow exact DMA. A sublane needs a merge. A
    # stop beyond the last block must not restore its earlier contents.
    lengths = torch.tensor([0, 3, 11, 32], dtype=torch.int32, device=DEVICE)
    x = torch.arange(4 * 11 * 8 * 128, device=DEVICE, dtype=torch.float32).reshape(
        4, 11, 8, 128
    )
    out = torch.full_like(x, -73)
    rows = x.new_full((4, 11, 128), -73)
    code = update.bind((x, out, rows, lengths)).to_code()
    assert "_hbm_arg_indices=[1, 2, 3]" in code
    if mode == "fori_loop":
        assert "_copy_out" in code
    else:
        assert "out_specs=[pl.BlockSpec(" in code
    indices = torch.arange(11, device=DEVICE)
    for stops in (lengths, lengths.flip(0)):
        live = indices[None, :] < stops[:, None]
        expected = torch.where(live[:, :, None, None], x + 1, out)
        expected_rows = torch.where(live[:, :, None], indices[:, None] + 1, rows)
        torch.testing.assert_close(
            update(x, out.clone(), rows.clone(), stops), (expected, expected_rows)
        )


@skipIfPallasTpu(_INTERPRETER)
@pytest.mark.parametrize("device_stop", [True, False])
def test_pipeline_load_after_fully_dropped_store(device_stop: bool) -> None:
    @helion.kernel(
        backend="pallas",
        static_shapes=True,
        config=helion.Config(block_sizes=[], pallas_loop_type="emit_pipeline"),
    )
    def update(short, seen, lengths, device_stop: hl.constexpr):
        for b in hl.grid(1):
            stop = lengths[b] if device_stop else 24
            for t in hl.tile(stop, block_size=8):
                short[t.index, :, :] = t.index[:, None, None].float() + 2
                seen[t, :, :] = short[t.index, :, :]
        return short, seen

    # Read the newly written edge even several iterations after its
    # last live store, including when it lies inside a partial block.
    for capacity in (8, 11):
        short = torch.zeros((capacity, 8, 128), device=DEVICE)
        seen = short.new_full((24, 8, 128), -73)
        stop = 21 if device_stop else 24
        lengths = torch.tensor([stop], dtype=torch.int32, device=DEVICE)
        rows = torch.arange(24, dtype=short.dtype, device=DEVICE) + 2
        expected = seen.clone()
        expected[:stop] = rows[:stop].clamp_max(capacity + 1)[:, None, None]
        written = rows[:capacity, None, None].expand_as(short)
        torch.testing.assert_close(
            update(short, seen, lengths, device_stop), (written, expected)
        )


@skipIfPallasTpu(_INTERPRETER)
def test_ordered_pipeline_loads_bounded_slice() -> None:
    @helion.kernel(
        backend="pallas",
        static_shapes=True,
        config=helion.Config(block_sizes=[], pallas_loop_type="emit_pipeline"),
    )
    def update(short, seen, x, lengths):
        for b in hl.grid(1):
            for t in hl.tile(lengths[b], block_size=8):
                short[t.index, :, :] = 2.0
                seen[t, :, :] = short[t.index, :, :] + x[t, :, 128:256]
        return seen

    # Reading short after the last live store forces ordered DMA.
    # The transfer and the body must not both slice the columns of x.
    x = torch.arange(16 * 8 * 256, dtype=torch.float32, device=DEVICE).reshape(
        16, 8, 256
    )
    for stop in (16, 11):
        lengths = torch.tensor([stop], dtype=torch.int32, device=DEVICE)
        short = x.new_zeros((8, 8, 128))
        seen = x.new_full((16, 8, 128), -73)
        expected = seen.clone()
        expected[:stop] = 2.0 + x[:stop, :, 128:256]
        torch.testing.assert_close(update(short, seen, x, lengths), expected)


@skipIfPallasTpu(_INTERPRETER)
@pytest.mark.parametrize("static_shapes", [True, False])
@pytest.mark.parametrize("width", [4, 128])
def test_shifted_tile_and_masked_prefix(static_shapes: bool, width: int) -> None:
    @helion.kernel(
        backend="pallas",
        static_shapes=static_shapes,
        config=helion.Config(block_sizes=[]),
    )
    def update(x, out, prefix, total, b: int, e: int, width: hl.constexpr):
        for t in hl.tile(b, e, block_size=width):
            out[t] = x[t] + 1
            total[t] = x[t].sum()
        for t in hl.tile(5, block_size=width):
            hl.store(prefix, [t], x[t] + 1, extra_mask=True)
        return out, prefix, total

    x = torch.arange(12, device=DEVICE, dtype=torch.float32)
    original = torch.full_like(x, -73)
    for b, e in [(2, 6), (2, 7), (0, 12), (7, 12), (3, 3)]:
        expected = original.clone()
        expected[b:e] = x[b:e] + 1
        prefix = original.clone()
        prefix[:5] = x[:5] + 1
        sums = original.clone()
        for start in range(b, e, width):
            part = slice(start, min(start + width, e))
            sums[part] = x[part].sum()
        torch.testing.assert_close(
            update(
                x, original.clone(), original.clone(), original.clone(), b, e, width
            ),
            (expected, prefix, sums),
        )


@skipIfPallasTpu(_INTERPRETER)
def test_tensor_grid_checks_overflow_only_when_nonempty() -> None:
    @helion.kernel(
        backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
    )
    def assign(out, end, n: int, m: int):
        for t in hl.tile(end, block_size=4):
            out[t] = n * m
        return out

    x = torch.zeros(12, device=DEVICE, dtype=torch.int32)
    end = torch.tensor([3], dtype=torch.int32, device=DEVICE)
    with pytest.raises(RuntimeError, match="without overflow"):
        assign(x, end, 70000, 70000)
    end.zero_()
    torch.testing.assert_close(assign(x, end, 70000, 70000), torch.zeros_like(x))
    end.fill_(3)
    expected = x.clone()
    expected[:3] = 77
    torch.testing.assert_close(assign(x, end, 7, 11), expected)


@skipIfPallasTpu(_INTERPRETER)
def test_shifted_outer_axis_keeps_each_window_together() -> None:
    @helion.kernel(
        backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
    )
    def update(x, out, begin: int):
        for i, j in hl.tile([begin, 0], [64, 512], block_size=[8, 128]):
            out[i, j] = x[i, j] + 1
        return out

    x = torch.arange(64 * 512, device=DEVICE, dtype=torch.float32).reshape(64, 512)
    for begin in (0, 3, 24):
        out = torch.full_like(x, -73)
        expected = out.clone()
        expected[begin:] = x[begin:] + 1
        torch.testing.assert_close(update(x, out, begin), expected)


@skipIfPallasTpu(_INTERPRETER)
@pytest.mark.parametrize("static_shapes", [True, False])
def test_shifted_tile_broadcasts_singletons_and_indexes_its_begin(
    static_shapes: bool,
) -> None:
    @helion.kernel(
        backend="pallas",
        static_shapes=static_shapes,
        config=helion.Config(block_sizes=[]),
    )
    def update(x, out, bias, starts):
        copied = torch.full_like(x, -73)
        for t in hl.tile(128, 384, block_size=128):
            out[t] = x[t] + bias[t]
            copied[t] = bias[t]
            starts[t.begin] = x[t.begin] + 1
        return out, starts, copied

    x = torch.arange(512, device=DEVICE, dtype=torch.float32)
    initial = torch.full_like(x, -73)
    out = initial.clone()
    starts = initial.clone()
    starts[128:384:128] = x[128:384:128] + 1
    copied = initial.clone()
    for bias in (x + 1, torch.tensor([7.0], device=DEVICE), x - 1):
        copied[128:384] = bias.expand_as(x)[128:384]
        out[128:384] = x[128:384] + copied[128:384]
        torch.testing.assert_close(
            update(x, initial.clone(), bias, initial.clone()),
            (out, starts, copied),
        )


@skipIfPallasTpu(_INTERPRETER)
def test_flattened_tiles_broadcast_each_axis_at_its_own_width() -> None:
    @helion.kernel(
        backend="pallas",
        static_shapes=True,
        config=helion.Config(block_sizes=[8, 128], flatten_loops=[True]),
    )
    def add(x, rows, cols):
        out = torch.empty_like(x)
        filled = torch.empty_like(x)
        for i, j in hl.tile(x.size()):
            out[i, j] = x[i, j] + rows[i, j] + cols[i, j]
            filled[i, j] = 3.0
        return out, filled

    x = torch.arange(8 * 128, device=DEVICE, dtype=torch.float32).reshape(8, 128)
    rows = torch.arange(8, device=DEVICE, dtype=x.dtype)[:, None]
    cols = torch.arange(128, device=DEVICE, dtype=x.dtype)[None, :]
    torch.testing.assert_close(
        add(x, rows, cols), (x + rows + cols, torch.full_like(x, 3))
    )


@skipIfPallasTpu(_INTERPRETER)
def test_flattened_prefix_can_clip_a_short_output() -> None:
    @helion.kernel(
        backend="pallas",
        static_shapes=False,
        config=helion.Config(block_sizes=[8, 128], flatten_loops=[True]),
    )
    def assign(x):
        for i, j in hl.tile([32, 512]):
            x[i, j] = 2.0
        return x

    # The physical loops divide evenly, but a short operand requires
    # the individual row offset inside the last and repeated panels.
    for rows in (32, 11, 1, 40):
        x = torch.full((rows, 512), -73.0, device=DEVICE)
        expected = x.clone()
        expected[:32] = 2
        torch.testing.assert_close(assign(x), expected)


@skipIfPallasTpu(_INTERPRETER)
def test_atomics_preserve_the_tail() -> None:
    @helion.kernel(
        backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
    )
    def update(add, maximum, swap, cas, end):
        for t in hl.tile(end, block_size=4):
            hl.atomic_add(add, [t], 1)
            hl.atomic_max(maximum, [t], 1)
            hl.atomic_xchg(swap, [t], 1)
            hl.atomic_cas(cas, [t], 0, 1)
        return add, maximum, swap, cas

    initial = torch.zeros(12, device=DEVICE, dtype=torch.int32)
    for length in (5, 8, 0):
        expected = initial.clone()
        expected[:length] = 1
        end = torch.tensor([length], dtype=torch.int32, device=DEVICE)
        torch.testing.assert_close(
            update(*(initial.clone() for _ in range(4)), end), (expected,) * 4
        )


@skipIfPallasTpu(_INTERPRETER)
def test_offset_tile_stores_preserve_the_tail() -> None:
    @helion.kernel(
        backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
    )
    def update(x, add, stored, sums):
        for t in hl.tile(5, block_size=4):
            hl.atomic_add(add, [t.index + 1], 1.0)
            stored[t.index + 1] = 1.0
            sums[t.index + 1] = x[t.index + 1].sum()
        return add, stored, sums

    x = torch.arange(12, device=DEVICE, dtype=torch.float32)
    initial = torch.zeros_like(x)
    expected = initial.clone()
    expected[1:6] = 1
    sums = initial.clone()
    sums[1:5] = x[1:5].sum()
    sums[5] = x[5]
    torch.testing.assert_close(
        update(x, initial.clone(), initial.clone(), initial.clone()),
        (expected, expected, sums),
    )


@skipIfPallasTpu(_INTERPRETER)
@pytest.mark.parametrize("static_shapes", [True, False])
def test_full_slice_beside_offset_tile(static_shapes: bool) -> None:
    @helion.kernel(
        backend="pallas",
        static_shapes=static_shapes,
        config=helion.Config(block_sizes=[]),
    )
    def update(x, y, out):
        for t in hl.tile(5, block_size=4):
            total = (x[:] + y[:]).sum() + x[: x.size(0)].sum()
            out[t] = x[t.index + 1] + total
        return out

    # The final window fits at 16. At 6 its last live lane is the
    # last element and the rest of the window needs physical padding.
    for length in (16, 6):
        x = torch.arange(length, device=DEVICE, dtype=torch.float32)
        y = torch.ones_like(x)
        out = torch.full_like(x, -73)
        expected = out.clone()
        expected[:5] = x[1:6] + (x + y).sum() + x.sum()
        torch.testing.assert_close(update(x, y, out), expected)


@skipIfPallasTpu(_INTERPRETER)
def test_negative_offset_moves_inactive_lanes_into_live_storage() -> None:
    @helion.kernel(
        backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
    )
    def update(x, stored, added, delta: int):
        for t in hl.tile(5, block_size=4):
            if t.begin > 0:
                stored[t.index + delta] = 1.0
                hl.atomic_add(added, [t.index + delta], x[t.index + delta].sum())
        return stored, added

    x = torch.arange(5, device=DEVICE, dtype=torch.float32)
    for delta in (0, -1, -3):
        stored = torch.zeros_like(x)
        added = torch.full_like(x, -73)
        expected = stored.clone()
        expected[4 + delta] = 1
        torch.testing.assert_close(
            update(x, stored, added, delta), (expected, expected * x - 73)
        )


@skipIfPallasTpu(_INTERPRETER)
@pytest.mark.parametrize("length", [1, 5])
def test_negative_offset_window_crossing_zero(length: int) -> None:
    @helion.kernel(
        backend="pallas",
        static_shapes=length == 1,
        config=helion.Config(block_sizes=[]),
    )
    def update(x, out, added, delta: int):
        for t in hl.tile(x.size(0), block_size=4):
            out[t.index + delta] = x[t.index + delta] + 1.0
            hl.atomic_add(added, [t.index + delta], x[t.index + delta].sum())
        return out, added

    x = torch.arange(length, device=DEVICE, dtype=torch.float32) + 1
    eager = helion.kernel(update.fn, ref_mode=helion.RefMode.EAGER)
    for delta in (-1, -3, -5, 0) if length == 5 else (-1,):
        # A subscript clamps a read and drops a write below zero.
        # The add uses the same clamped sum but wraps its destinations.
        torch.testing.assert_close(
            update(x, torch.zeros_like(x), torch.zeros_like(x), delta),
            eager(x, torch.zeros_like(x), torch.zeros_like(x), delta),
        )


@skipIfPallasTpu(_INTERPRETER)
def test_wrapped_atomic_visits_repeated_elements_in_lane_order() -> None:
    @helion.kernel(
        backend="pallas", static_shapes=False, config=helion.Config(block_sizes=[])
    )
    def update(out, previous, delta: int):
        for t in hl.tile(8, block_size=8):
            previous[t] = hl.atomic_add(out, [t.index + delta], 1.0)
        return out, previous

    # -3, -2 and -1 visit the same elements as 2, 3 and 4.
    out = torch.zeros(5, device=DEVICE)
    old = torch.empty(8, device=DEVICE)
    torch.testing.assert_close(
        update(out, old, -3),
        (out.new_tensor([1, 1, 2, 2, 2]), old.new_tensor([0, 0, 0, 0, 0, 1, 1, 1])),
    )


@skipIfPallasTpu(_INTERPRETER)
def test_wrapped_atomic_preserves_first_write_under_a_partial_mask() -> None:
    @helion.kernel(
        backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
    )
    def update(out, swap, x):
        for t in hl.tile(6, block_size=8):
            hl.atomic_add(out, [t.index + (-3)], x[t])
            hl.atomic_xchg(swap, [t.index + (-3)], x[t])
        return out, swap

    x = torch.arange(1, 7, device=DEVICE, dtype=torch.float32)
    torch.testing.assert_close(
        update(x.new_zeros(5), x.new_zeros(5), x),
        (x.new_tensor([4, 5, 7, 2, 3]), x.new_tensor([4, 5, 6, 0, 0])),
    )


@skipIfPallasTpu(_INTERPRETER)
def test_signed_index_load_store_and_atomic_bounds() -> None:
    @helion.kernel(
        backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
    )
    def update(x):
        out = torch.zeros_like(x)
        shifted = x.new_zeros(4)
        read = torch.zeros_like(x)
        masked = torch.zeros_like(x)
        previous = torch.zeros_like(x)
        added = torch.zeros_like(x)
        for t in hl.tile(4, block_size=4):
            out[t.index - 1] = 1.0
            shifted[t.index + 1] = (t.index + 1).float()
            read[t] = x[t.index + (-1)]
            masked[t] = hl.load(x, [t.index - 1], extra_mask=t.index < 3)
            previous[t] = hl.atomic_xchg(x, [t.index - 1], 2.0)
            hl.atomic_add(added, [t.index - 1], 1.0)
        return out, shifted, read, masked, previous, x, added

    x = torch.arange(5, device=DEVICE, dtype=torch.float32) + 11
    eager = helion.kernel(update.fn, ref_mode=helion.RefMode.EAGER)
    torch.testing.assert_close(update(x.clone()), eager(x.clone()))


@skipIfPallasTpu(_INTERPRETER)
@pytest.mark.parametrize("mode", ["fori_loop", "emit_pipeline"])
def test_device_tile_origin_clips_both_slice_endpoints(mode: str) -> None:
    @helion.kernel(
        backend="pallas",
        static_shapes=True,
        config=helion.Config(block_sizes=[], pallas_loop_type=mode),
    )
    def update(starts, x):
        out = torch.full_like(x, -73)
        for i in hl.grid(1):
            for t in hl.tile(starts[i], -2, block_size=4):
                out[t] = (x[t] + 1.0).sum()
        return out

    x = torch.arange(8, device=DEVICE, dtype=torch.float32)
    eager = helion.kernel(update.fn, ref_mode=helion.RefMode.EAGER)
    # [-4:-2] writes positions 4 and 5. With -10 the first tile
    # clips at zero and the second has four live positions.
    for begin in (-4, -10, -2):
        starts = torch.tensor([begin], device=DEVICE, dtype=torch.int32)
        torch.testing.assert_close(update(starts, x), eager(starts, x))


@skipIfPallasTpu(_INTERPRETER)
def test_device_endpoints_select_the_same_rows_in_dma_and_reduction() -> None:
    @helion.kernel(
        backend="pallas",
        static_shapes=True,
        config=helion.Config(block_sizes=[], pallas_loop_type="fori_loop"),
    )
    def reduce_rows(starts, ends, x):
        out = x.new_zeros(1)
        for i in hl.grid(1):
            for t in hl.tile(starts[i], ends[i], block_size=8):
                out[i] = x[t, :].sum((0, 1))
        return out

    x = torch.arange(8 * 128, device=DEVICE, dtype=torch.float32).reshape(8, 128)
    starts = torch.tensor([-4], device=DEVICE, dtype=torch.int32)
    for end in (-2, 2):
        ends = torch.tensor([end], device=DEVICE, dtype=torch.int32)
        torch.testing.assert_close(
            reduce_rows(starts, ends, x), x[-4:end].sum().view(1)
        )


@skipIfPallasTpu(_INTERPRETER)
def test_fixed_length_dma_clips_at_a_device_selected_start() -> None:
    @helion.kernel(
        backend="pallas",
        static_shapes=True,
        config=helion.Config(block_sizes=[], pallas_loop_type="fori_loop"),
    )
    def reduce_rows(starts, x):
        out = x.new_zeros(1)
        for i in hl.grid(1):
            b = starts[i]
            for t in hl.tile(b, b + 8, block_size=8):
                out[i] = x[t, :].sum((0, 1))
        return out

    x = torch.arange(8 * 128, device=DEVICE, dtype=torch.float32).reshape(8, 128)
    for start in (6, 0, 8, -10):
        starts = torch.tensor([start], device=DEVICE, dtype=torch.int32)
        if start == 6:
            assert "make_async_copy(x.at" in reduce_rows.bind((starts, x)).to_code()
        torch.testing.assert_close(
            reduce_rows(starts, x), x[start : start + 8].sum().view(1)
        )


@skipIfPallasTpu(_INTERPRETER)
def test_fixed_length_dma_covers_the_aligned_enclosing_window() -> None:
    @helion.kernel(
        backend="pallas",
        static_shapes=True,
        config=helion.Config(block_sizes=[], pallas_loop_type="fori_loop"),
    )
    def reduce_rows(starts, x):
        out = x.new_zeros((1, 128))
        for i in hl.grid(1):
            begin = starts[i]
            total = hl.zeros([128], dtype=torch.float32)
            for t in hl.tile(begin, begin + 32, block_size=32):
                total += x[t, :].float().sum(0)
            out[i, :] = total.to(x.dtype)
        return out

    # Rows [31, 63) require two 32-row transfers starting at 16 and
    # 48. Without physical padding the latter gets moved back to 32.
    x = (
        torch.arange(1, 65, dtype=torch.bfloat16, device=DEVICE)[:, None]
        .expand(-1, 128)
        .contiguous()
    )
    starts = torch.tensor([31], device=DEVICE, dtype=torch.int32)
    torch.testing.assert_close(
        reduce_rows(starts, x),
        x[31:63].float().sum(0, keepdim=True).to(x.dtype),
        rtol=0,
        atol=0,
    )


@skipIfPallasTpu(_INTERPRETER)
def test_offset_load_from_shorter_buffered_operand() -> None:
    @helion.kernel(
        backend="pallas",
        static_shapes=False,
        config=helion.Config(block_sizes=[], pallas_loop_type="fori_loop"),
    )
    def copy(x):
        out = x.new_zeros(256)
        for _ in hl.grid(1):
            for t in hl.tile(256, block_size=256):
                out[t] = x[t.index + 1]
        return out

    # A 128-word source is DMA-aligned but too short to stage the
    # 256-word window. Reuse the binding on either side of that limit.
    for length in (512, 128, 256):
        x = torch.arange(length, device=DEVICE, dtype=torch.float32)
        indices = torch.arange(1, 257, device=DEVICE)
        torch.testing.assert_close(copy(x), x[indices.clamp_max(length - 1)])


@skipIfPallasTpu(_INTERPRETER)
def test_upper_edge_of_unmasked_coordinate_windows() -> None:
    @helion.kernel(
        backend="pallas", static_shapes=False, config=helion.Config(block_sizes=[])
    )
    def update(x):
        stored = torch.zeros_like(x)
        read = x.new_zeros(4)
        masked = x.new_zeros(4)
        previous = x.new_zeros(4)
        for t in hl.tile(4, 8, block_size=4):
            stored[t.index - 1] = t.index.float()
            read[t.index - 4] = x[t.index + 1]
            masked[t.index - 4] = hl.load(x, [t.index], extra_mask=t.index < 8)
            previous[t.index - 4] = hl.atomic_xchg(x, [t.index - 1], 2.0)
        return stored, read, masked, previous, x

    eager = helion.kernel(update.fn, ref_mode=helion.RefMode.EAGER)
    # All four loop lanes are live. Each memory operation has its own
    # bounds, including when a whole window lies beyond the last word.
    for length in (4, 6, 12):
        x = torch.arange(length, device=DEVICE, dtype=torch.float32) + 11
        torch.testing.assert_close(update(x.clone()), eager(x))


def _fetch_tile(x: torch.Tensor, tile: object) -> torch.Tensor:
    return hl.load(x, [tile])


@skipIfPallasTpu(_INTERPRETER)
def test_negative_tile_origin_with_positive_offset() -> None:
    @helion.kernel(
        backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
    )
    def update(x):
        out = torch.zeros_like(x)
        plain = torch.zeros_like(x)
        explicit = torch.zeros_like(x)
        stored = torch.zeros_like(x)
        add = torch.zeros_like(x)
        read = torch.zeros_like(x)
        helper = torch.zeros_like(x)
        for t in hl.tile(-2, 2, block_size=4):
            out[t.index + 1] = 1
            plain[t] = 1
            explicit[t.index] = 1
            hl.store(stored, [t], 1.0)
            hl.atomic_add(add, [t], 1.0)
            read[t.index + 2] = hl.load(x, [t])
            helper[t.index + 2] = _fetch_tile(x, t)
        return out, plain, explicit, stored, add, read, helper

    # The plain slice [-2:2] is empty. The explicit coordinates
    # [-2, -1, 0, 1] have two valid lanes, three after adding one.
    x = torch.arange(5, device=DEVICE, dtype=torch.float32) + 11
    eager = helion.kernel(update.fn, ref_mode=helion.RefMode.EAGER)
    torch.testing.assert_close(update(x), eager(x))


@skipIfPallasTpu(_INTERPRETER)
def test_signed_slice_reduction_uses_the_clipped_length() -> None:
    @helion.kernel(
        backend="pallas", static_shapes=False, config=helion.Config(block_sizes=[])
    )
    def update(x, begin: int):
        out = torch.zeros_like(x)
        for t in hl.tile(begin, begin + 6, block_size=4):
            out[t.index - begin] = (x[t] + 1.0).sum()
        return out

    x = torch.arange(6, device=DEVICE, dtype=torch.float32)
    eager = helion.kernel(update.fn, ref_mode=helion.RefMode.EAGER)
    # Clip the start, clip the final negative stop, cross zero, and
    # reuse the same dynamic binding on a nonnegative window.
    for begin in (-8, -7, -4, 0):
        torch.testing.assert_close(update(x, begin), eager(x, begin))


@skipIfPallasTpu(_INTERPRETER)
def test_signed_origin_keeps_singleton_broadcasts_on_rebind() -> None:
    @helion.kernel(
        backend="pallas", static_shapes=False, config=helion.Config(block_sizes=[])
    )
    def update(x, out, begin: int):
        for t in hl.tile(begin, 2, block_size=4):
            out[t] = x[t] + 1
        return out

    for length in (6, 1, 6):
        x = torch.arange(length, device=DEVICE, dtype=torch.float32) + 1
        for begin in (-5, -2, 1):
            expected = x.new_zeros(6)
            for start in range(begin, 2, 4):
                part = slice(start, min(start + 4, 2))
                expected[part] = x.expand(6)[part] + 1
            torch.testing.assert_close(update(x, x.new_zeros(6), begin), expected)


@skipIfPallasTpu(_INTERPRETER)
def test_unrolled_signed_windows_trace_only_the_selected_slice() -> None:
    @helion.kernel(
        backend="pallas",
        static_shapes=True,
        config=helion.Config(block_sizes=[], pallas_loop_type="unroll"),
    )
    def update(x, out):
        for _ in hl.grid(1):
            for t in hl.tile(-6, 3, block_size=4):
                out[t] = x[t] + 1
        return out

    x = torch.arange(6, device=DEVICE, dtype=torch.float32)
    expected = torch.zeros_like(x)
    for start in range(-6, 3, 4):
        part = slice(start, min(start + 4, 3))
        expected[part] = x[part] + 1
    torch.testing.assert_close(update(x, torch.zeros_like(x)), expected)


@skipIfPallasTpu(_INTERPRETER)
@pytest.mark.parametrize("mode", ["unroll", "emit_pipeline", "fori_loop"])
def test_offset_inner_window_at_physical_end(mode: str) -> None:
    @helion.kernel(
        backend="pallas",
        static_shapes=True,
        config=helion.Config(block_sizes=[], pallas_loop_type=mode),
    )
    def update(x, out):
        for _ in hl.grid(1):
            for t in hl.tile(255, block_size=128):
                out[t.index + 1] = x[t.index + 1] + 1
        return out

    x = torch.arange(256, device=DEVICE, dtype=torch.float32)
    expected = x + 1
    expected[0] = -73
    torch.testing.assert_close(update(x, torch.full_like(x, -73)), expected)


@skipIfPallasTpu(_INTERPRETER)
@pytest.mark.parametrize("mode", ["unroll", "emit_pipeline", "fori_loop"])
@pytest.mark.parametrize("static_shapes", [True, False])
def test_inner_loop_broadcasts_singleton_rows(mode: str, static_shapes: bool) -> None:
    @helion.kernel(
        backend="pallas",
        static_shapes=static_shapes,
        config=helion.Config(block_sizes=[], pallas_loop_type=mode),
    )
    def update(bias, out, sums, begin: hl.constexpr, end: hl.constexpr):
        for _ in hl.grid(1):
            for t in hl.tile(begin, end, block_size=8):
                rows = bias[t, :]
                out[t, :] = rows
                sums[t, :] = rows.sum(0)[None, :]
        return out, sums

    initial = torch.full((16, 128), -73.0, device=DEVICE)
    full = torch.arange(16 * 128, device=DEVICE, dtype=torch.float32).reshape(16, 128)
    for bias in (full, torch.full((1, 128), 7.0, device=DEVICE)):
        for begin, end in ((1, 8), (0, 13)):
            expected = initial.clone()
            expected[begin:end] = bias.expand_as(initial)[begin:end]
            sums = initial.clone()
            for start in range(begin, end, 8):
                part = slice(start, min(start + 8, end))
                sums[part] = expected[part].sum(0)
            torch.testing.assert_close(
                update(bias, initial.clone(), initial.clone(), begin, end),
                (expected, sums),
            )


@skipIfPallasTpu(_INTERPRETER)
@pytest.mark.parametrize("mode", ["unroll", "emit_pipeline", "fori_loop"])
def test_partial_nested_windows(mode: str) -> None:
    @helion.kernel(
        backend="pallas",
        static_shapes=True,
        config=helion.Config(block_sizes=[8, 128], pallas_loop_type=mode),
    )
    def update(x, out):
        for i in hl.tile(2, 13):
            for j in hl.tile(3, 155):
                out[i, j] = x[i, j] + 1
        return out

    @helion.kernel(
        backend="pallas",
        static_shapes=True,
        config=helion.Config(block_sizes=[8, 128], pallas_loop_type=mode),
    )
    def prefix(x, out):
        for i in hl.tile(x.size(0)):
            for j in hl.tile(129):
                out[i, j] = x[i, j] + 1
        return out

    x = torch.arange(16 * 256, device=DEVICE, dtype=torch.float32).reshape(16, 256)
    original = torch.full_like(x, -73)
    for kernel, rows, cols in [
        (update, slice(2, 13), slice(3, 155)),
        (prefix, slice(None), slice(129)),
    ]:
        expected = original.clone()
        expected[rows, cols] = x[rows, cols] + 1
        torch.testing.assert_close(kernel(x, original.clone()), expected)
