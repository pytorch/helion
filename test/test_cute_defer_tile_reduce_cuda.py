"""GPU tests: ``cute_defer_tile_reduce`` sums every element once, whichever
way the rows' threads are laid out: exactly where every partial sum is exact,
and within the rounding of another summation order otherwise; and a loop that
runs no tile leaves its carry as it was, a ``-0.0`` included."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing.split_reduction_kernels import SPLIT_CONFIG
from helion._testing.split_reduction_kernels import bounded_column_sums
from helion._testing.split_reduction_kernels import bounded_column_sums_reference
from helion._testing.split_reduction_kernels import cross_thread_combines
from helion._testing.split_reduction_kernels import split_column_sums
from helion._testing.split_reduction_kernels import split_column_sums_reference

# 600-row splits of 4700 rows: the last split is partial (500 rows), and so
# is the last 128-row tile of every split.
_ROWS, _ROWS_PER_SPLIT = 4700, 600


# The row threads of a tile on one warp, on sixteen warps (they combine
# through shared memory), on one warp without the vector-loop sink, and on
# one warp with one column per column thread and no vector lanes.
_ONE_WARP: dict[str, object] = {}
_SHARED_MEMORY: dict[str, object] = {
    "block_sizes": [1, 32, 512],
    "num_threads": [1, 4, 128],
    "cute_lane_unroll": 4,
}
_UNSUNK: dict[str, object] = {"cute_vloop_sink": False, "cute_lane_unroll": 1}
_COLUMN_PER_THREAD: dict[str, object] = {
    "block_sizes": [1, 2, 128],
    "cute_vector_widths": [1, 1, 1],
}
_LAYOUTS = pytest.mark.parametrize(
    "layout",
    [_ONE_WARP, _SHARED_MEMORY, _UNSUNK, _COLUMN_PER_THREAD],
    ids=["one_warp", "shared_memory", "unsunk", "column_per_thread"],
)


@pytest.mark.parametrize(
    ("layout", "y_dtype"),
    [
        (_ONE_WARP, torch.bfloat16),
        (_SHARED_MEMORY, torch.bfloat16),
        (_UNSUNK, torch.bfloat16),
        # The split column heuristic's first seed beside an fp64 load, where
        # its grid leaves SMs idle: one column per column thread, no lanes.
        (_COLUMN_PER_THREAD, torch.float64),
    ],
    ids=["one_warp", "shared_memory", "unsunk", "column_per_thread_fp64"],
)
def test_deferred_sums_add_every_row_once(
    layout: dict[str, object], y_dtype: torch.dtype
) -> None:
    config = {**SPLIT_CONFIG, **layout}
    kernels = [
        helion.kernel(
            split_column_sums.fn,
            backend="cute",
            static_shapes=True,
            config=helion.Config.from_dict({**config, "cute_defer_tile_reduce": defer}),
        )
        for defer in (False, True)
    ]
    bound = kernels[1].bind(
        (
            torch.empty(_ROWS, 64, dtype=torch.bfloat16, device=DEVICE),
            torch.empty(_ROWS, 64, dtype=y_dtype, device=DEVICE),
            _ROWS_PER_SPLIT,
        )
    )
    code = bound.to_code(bound.config_spec.normalized_config(kernels[1].configs[0]))
    # No cross-thread combine is left inside the row loop.
    assert cross_thread_combines(code)[0] == 0

    torch.manual_seed(0)
    # Small integers: every product and partial sum is exact in fp32, so
    # the order of the adds cannot show.
    x = torch.randint(-4, 5, (_ROWS, 64), device=DEVICE).to(torch.bfloat16)
    y = torch.randint(-4, 5, (_ROWS, 64), device=DEVICE).to(y_dtype)
    expected = split_column_sums_reference(x, y, _ROWS_PER_SPLIT)
    for kernel in kernels:
        for actual, reference in zip(
            kernel(x, y, _ROWS_PER_SPLIT), expected, strict=True
        ):
            assert torch.equal(actual.double(), reference)
    # Random values: the deferred combine adds in another order.
    x = torch.randn(_ROWS, 64, device=DEVICE, dtype=torch.bfloat16)
    y = torch.randn(_ROWS, 64, device=DEVICE, dtype=y_dtype)
    expected = split_column_sums_reference(x, y, _ROWS_PER_SPLIT)
    for kernel in kernels:
        for actual, reference in zip(
            kernel(x, y, _ROWS_PER_SPLIT), expected, strict=True
        ):
            torch.testing.assert_close(actual.double(), reference, rtol=1e-4, atol=1e-3)


@_LAYOUTS
def test_a_deferred_loop_that_runs_no_tile_keeps_its_carry(
    layout: dict[str, object],
) -> None:
    kernel = helion.kernel(
        bounded_column_sums.fn,
        backend="cute",
        static_shapes=True,
        config=helion.Config.from_dict(
            {**SPLIT_CONFIG, **layout, "cute_defer_tile_reduce": True}
        ),
    )
    torch.manual_seed(0)
    # Small integers: every partial sum is exact in fp32.  The first column
    # is zero, so its sums are +0.0 wherever a row was added.
    x = torch.randint(-4, 5, (8, 600, 64), device=DEVICE).to(torch.bfloat16)
    x[:, :, 0] = 0
    bound = kernel.bind((x, 600))
    code = bound.to_code(bound.config_spec.normalized_config(kernel.configs[0]))
    # The combine stands after the row loop, where a loop that ran no tile
    # reaches it as well.
    assert cross_thread_combines(code) == (0, 1)
    # A bound of 0 runs no tile and leaves the carry at its -0.0, which adding
    # the combined +0.0 would turn into +0.0; one of 5 runs a partial tile.
    # The bound is a runtime value: one compiled kernel serves all three.
    for limit in (0, 5, 600):
        assert kernel.bind((x, limit)) is bound
        actual = kernel(x, limit)
        expected = bounded_column_sums_reference(x, limit)
        assert torch.equal(actual, expected)
        assert torch.equal(torch.signbit(actual), torch.signbit(expected))
        assert bool(torch.signbit(actual).all()) == (limit == 0)
