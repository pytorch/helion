"""GPU test: ``cute_realign_reduction_rows`` stores what the loop as written
stores (``test_cute_realign_reduction_rows.py`` pins the generated code on
CPU): rolled reductions over rows that start off a 16-byte packet boundary,
with and without a store along the row, at several lane layouts, with
tensors whose rows differ in phase, and beside the passes that peel or
unswitch the same loop."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing.off_grid_row_kernels import ROW_CONFIG
from helion._testing.off_grid_row_kernels import row_argmax
from helion._testing.off_grid_row_kernels import row_sums
from helion._testing.off_grid_row_kernels import scaled_row_sums
from helion._testing.off_grid_row_kernels import scaled_row_sums_reference
from helion._testing.select_loop_kernels import gated_halves_reference
from helion._testing.select_loop_kernels import gated_halves_row_sums

KEY = "cute_realign_reduction_rows"


def _both(
    kernel: helion.Kernel, args: tuple[torch.Tensor, ...], config: dict[str, object]
) -> list[tuple[torch.Tensor, ...]]:
    """``kernel`` at ``config`` with the knob off and on; the knob-on code
    runs the shifted loop from its two statement lists."""
    results = []
    for knob in (False, True):
        bound = helion.kernel(
            kernel.fn,
            backend="cute",
            static_shapes=True,
            config=helion.Config(**config, **{KEY: knob}),
        )
        code = bound.bind(args).to_code()
        assert ("reduction_row_shift_" in code) is knob
        if knob:
            assert "if reduction_grid_chunk_full_" in code
        out = bound(*args)
        results.append(out if isinstance(out, tuple) else (out,))
    return results


@pytest.mark.parametrize(
    "lanes",
    [
        {},
        {"cute_vector_widths": [4, 1]},
        {"reduction_loops": [2048], "cute_lane_layouts": ["strided", "blocked"]},
        {"reduction_loops": [4096], "cute_lane_unroll": 2},
    ],
    ids=[
        "a packet a thread",
        "half packets",
        "two packets a thread",
        "lanes loaded ahead",
    ],
)
def test_rows_off_the_grid_store_what_the_loop_as_written_stores(
    lanes: dict[str, object],
) -> None:
    """Rows of 4003 bf16: every phase of a packet of eight."""
    x = torch.randn(9, 4003, device=DEVICE, dtype=torch.bfloat16)
    y = torch.randn(9, 4003, device=DEVICE, dtype=torch.bfloat16)
    expected, expected_sums = scaled_row_sums_reference(x, y)
    (plain, plain_sums), (shifted, shifted_sums) = _both(
        scaled_row_sums, (x, y), {**ROW_CONFIG, **lanes}
    )
    # The same elements through the same arithmetic, bit for bit; a sum
    # adds its terms in another order.
    assert torch.equal(plain.view(torch.int16), shifted.view(torch.int16))
    assert torch.equal(shifted.view(torch.int16), expected.view(torch.int16))
    torch.testing.assert_close(shifted_sums, expected_sums, rtol=1e-3, atol=1e-2)
    torch.testing.assert_close(plain_sums, expected_sums, rtol=1e-3, atol=1e-2)


@pytest.mark.parametrize("width", [4011, 4012], ids=["the same phase", "another phase"])
def test_a_tensor_of_another_row_stride_is_checked_row_by_row(width: int) -> None:
    """``y`` is a view of wider rows.  Rows of 4011 start at the phase of
    ``x``'s rows; rows of 4012 at ``4 r`` for ``x``'s ``3 r``, so only rows
    0 and 8 of nine run whole chunks and the others move by element."""
    x = torch.randn(9, 4003, device=DEVICE, dtype=torch.bfloat16)
    y = torch.randn(9, width, device=DEVICE, dtype=torch.bfloat16)[:, :4003]
    expected, expected_sums = scaled_row_sums_reference(x, y)
    (plain, _), (shifted, shifted_sums) = _both(scaled_row_sums, (x, y), ROW_CONFIG)
    assert torch.equal(plain.view(torch.int16), shifted.view(torch.int16))
    assert torch.equal(shifted.view(torch.int16), expected.view(torch.int16))
    torch.testing.assert_close(shifted_sums, expected_sums, rtol=1e-3, atol=1e-2)


def test_fp32_rows_and_a_sum_alone() -> None:
    """Rows of 3001 fp32 (a packet of four), stored and summed, and the
    sum alone, which stores nothing along the row."""
    x = torch.randn(7, 3001, device=DEVICE)
    y = torch.randn(7, 3001, device=DEVICE)
    config = {**ROW_CONFIG, "cute_vector_widths": [4, 1]}
    expected, expected_sums = scaled_row_sums_reference(x, y)
    (plain, _), (shifted, shifted_sums) = _both(scaled_row_sums, (x, y), config)
    assert torch.equal(plain, shifted) and torch.equal(shifted, expected)
    torch.testing.assert_close(shifted_sums, expected_sums, rtol=1e-4, atol=1e-3)
    (_plain,), (sums,) = _both(row_sums, (x,), config)
    torch.testing.assert_close(sums, x.sum(-1), rtol=1e-4, atol=1e-3)


def test_a_row_loop_copied_per_side_of_a_select_is_shifted_in_both_copies() -> None:
    """The gated halves' rows (``cute_unswitch_selects``): each side's loop
    takes the shift, its masked loads exempt where their side is off, and a
    masked index below zero (``c - C``) has the phase of Python's modulo."""
    x = torch.randn(3, 8, 4003, device=DEVICE, dtype=torch.bfloat16)
    g = torch.randn(3, 4, 4003, device=DEVICE, dtype=torch.bfloat16)
    expected, expected_sums = gated_halves_reference(x, g)
    config = {
        "block_sizes": [1, 1],
        "num_threads": [1, 1, 128],
        "reduction_loops": [1024],
        "cute_vector_widths": [8, 1, 1],
        "cute_unswitch_selects": True,
    }
    (plain, _), (shifted, shifted_sums) = _both(gated_halves_row_sums, (x, g), config)
    assert torch.equal(plain.view(torch.int16), shifted.view(torch.int16))
    torch.testing.assert_close(
        shifted.to(torch.float32), expected.to(torch.float32), rtol=2e-2, atol=1e-3
    )
    torch.testing.assert_close(shifted_sums, expected_sums, rtol=1e-3, atol=1e-2)


def test_an_argmax_of_rows_of_the_identity_is_the_first_element() -> None:
    """Rows that are all ``-inf`` tie with the identity of every masked
    lane.  A shifted loop's masked lanes ahead of the row would win that
    tie with a position below zero; the loop of an argmax is not shifted,
    and a config that names the knob returns what eager returns."""
    x = torch.full((9, 4003), float("-inf"), device=DEVICE)
    x[3] = torch.randn(4003, device=DEVICE)
    bound = helion.kernel(
        row_argmax.fn,
        backend="cute",
        static_shapes=True,
        config=helion.Config(
            block_sizes=[1],
            num_threads=[1, 8],
            reduction_loops=[32],
            cute_vector_widths=[4, 1],
            **{KEY: True},
        ),
    )
    assert "reduction_row_shift_" not in bound.bind((x,)).to_code()
    assert torch.equal(bound(x), torch.argmax(x, dim=-1))
