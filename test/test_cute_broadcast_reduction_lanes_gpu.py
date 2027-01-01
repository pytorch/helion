"""Exact repetition counts and changed-input CUDA graph replay."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessCuteAvailable
from helion._testing.cute_broadcast_reduction import BROADCAST_PHYSICAL_CONFIGS
from helion._testing.cute_broadcast_reduction import broadcast_count
from helion._testing.cute_broadcast_reduction import broadcast_rdim
from helion._testing.cute_broadcast_reduction import column_tile_config
from helion._testing.cute_broadcast_reduction import max_after_masking_first_positive
from helion._testing.cute_broadcast_reduction import repeated_and_own_row_sums
from helion._testing.cute_broadcast_reduction import repeated_nested_sums
from helion._testing.cute_broadcast_reduction import repeated_row_sums
from helion._testing.cute_broadcast_reduction import repeated_whole_row_means
from helion._testing.cute_broadcast_reduction import repeated_whole_row_variances
from helion._testing.cute_broadcast_reduction import repeated_whole_rows
from helion._testing.cute_broadcast_reduction import row_tile_config
from helion._testing.cute_broadcast_reduction import sums_of_a_carried_row
from helion._testing.cute_broadcast_reduction import window_peaks


@skipIfNotCUDA()
@skipIfRefEager("requires a compiled shuffle reduction")
@skipUnlessCuteAvailable("requires CuTe DSL")
@pytest.mark.parametrize(
    "use_sum,threads,permuted",
    [(op, width, False) for op in (False, True) for width in (None, 8)]
    + [(True, None, True), (False, 8, True)],
)
def test_broadcast_rdim_keeps_rows_separate(
    use_sum: bool, threads: int | None, permuted: bool
) -> None:
    x = torch.arange(48, device=DEVICE, dtype=torch.float64)
    bound = broadcast_rdim.bind((x, use_sum, permuted))
    config = bound.config_spec.default_config()
    if threads is not None:
        config.config.update(num_threads=[4, threads])
    result = bound.compile_config(config)(x, use_sum, permuted)
    torch.testing.assert_close(result, x * 8 if use_sum else x, rtol=0, atol=0)


@skipIfNotCUDA()
@skipUnlessCuteAvailable("requires CuTe DSL")
@pytest.mark.parametrize(
    ("copies", "threads", "vector_width"),
    [
        (8, None, None),
        (2, 1, 1),
        (2, 1, 2),
        (3, 1, 1),
        (8, 1, 4),
        *BROADCAST_PHYSICAL_CONFIGS,
    ],
)
def test_broadcast_reduction_counts_every_copy(
    copies: int, threads: int | None, vector_width: int | None
) -> None:
    _check_counts(copies, threads, vector_width)


@skipIfNotCUDA()
@skipUnlessCuteAvailable("requires CuTe DSL")
@pytest.mark.parametrize("reexpand", [1, 2])
def test_reexpansion_preserves_counts_and_replay(reexpand: int) -> None:
    _check_counts(8, 4, 1, reexpand)


def _check_counts(
    copies: int, threads: int | None, vector_width: int | None, reexpand: int = 0
) -> None:
    x = torch.tensor([-2, -1, 0, 1, 2, -3, 4, 0], device=DEVICE, dtype=torch.float32)
    bound = broadcast_count.bind((x, copies, reexpand))
    config = bound.config_spec.default_config()
    if threads is not None:
        config.config.update(
            num_threads=[2, threads], cute_vector_widths=[1, vector_width]
        )
    compiled = bound.compile_config(config)
    actual = compiled(x, copies, reexpand)
    torch.testing.assert_close(actual, (x > 0).long() * copies, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = compiled(x, copies, reexpand)
    x.neg_().add_(0.5)
    replay.fill_(-123)
    graph.replay()
    torch.testing.assert_close(replay, (x > 0).long() * copies, rtol=0, atol=0)


@skipIfNotCUDA()
@skipUnlessCuteAvailable("requires CuTe DSL")
def test_broadcast_reduction_writes_all_rows_after_retuning() -> None:
    x = torch.randn(512, 64, device=DEVICE)
    out = torch.full((512,), torch.nan, device=DEVICE)
    bound = max_after_masking_first_positive.bind((x, out))
    bound.compile_config(row_tile_config(16))
    bound.compile_config(row_tile_config(128))(x, out)
    col = torch.arange(x.size(1), device=DEVICE)
    first = torch.where(x > 0, col, x.size(1)).amin(-1)
    expected = torch.where(col == first[:, None], 0.0, x).amax(-1)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@skipIfNotCUDA()
@skipUnlessCuteAvailable("requires CuTe DSL")
@pytest.mark.parametrize("columns", [128, 1000])
@pytest.mark.parametrize(("rows", "threads"), [(32, 32), (32, 8), (8, 64), (1, 32)])
def test_a_reduction_that_reads_no_index_keeps_its_threads(
    columns: int, rows: int, threads: int
) -> None:
    # The launch dropped the threads of the reduction, and the warp sum added
    # up 32 rows.
    x = torch.arange(1.0, 97.0, device=DEVICE)
    y = torch.zeros(96, columns, device=DEVICE)
    sums = torch.full_like(x, torch.nan)
    config = helion.Config(
        block_sizes=[rows], reduction_loops=[64], num_threads=[0, threads]
    )
    bound = repeated_whole_rows.bind((x, y, sums))
    bound.compile_config(config)(x, y, sums)
    torch.testing.assert_close(sums, x * columns, rtol=0, atol=0)


@skipIfNotCUDA()
@skipUnlessCuteAvailable("requires CuTe DSL")
@pytest.mark.parametrize("threads", [8, 32])
def test_the_variance_of_a_repeated_value_and_the_sum_of_a_carried_one(
    threads: int,
) -> None:
    # They took the 32 rows of a tile for its columns, also in the default
    # config: the variances of rows of one value were 85.9.
    x = torch.arange(1.0, 97.0, device=DEVICE)
    y, out = torch.zeros(96, 128, device=DEVICE), torch.full_like(x, torch.nan)
    given = helion.Config(
        block_sizes=[32], reduction_loops=[64], num_threads=[0, threads]
    )
    for kernel, expected in (
        (repeated_whole_row_variances, torch.zeros_like(x)),
        (sums_of_a_carried_row, x * 4 * 128),
    ):
        bound = kernel.bind((x, y, out))
        for config in (bound.config_spec.default_config(), given):
            bound.compile_config(config)(x, y, out.fill_(torch.nan))
            torch.testing.assert_close(out, expected, rtol=0, atol=0)


@skipIfNotCUDA()
@skipUnlessCuteAvailable("requires CuTe DSL")
def test_the_columns_of_a_tile_are_reduced_by_their_threads() -> None:
    x = torch.randperm(24 * 128, device=DEVICE).view(24, 128).float()
    peaks = torch.full_like(x, torch.nan)
    bound = window_peaks.bind((x, peaks))
    bound.compile_config(helion.Config(block_sizes=[1, 32]))(x, peaks)
    expected = x.view(24, 4, 32).amax(-1, keepdim=True).expand(24, 4, 32)
    torch.testing.assert_close(peaks, expected.reshape(24, 128), rtol=0, atol=0)


@skipIfNotCUDA()
@skipUnlessCuteAvailable("requires CuTe DSL")
@pytest.mark.parametrize(
    ("columns", "threads", "width", "layout"),
    [
        (512, 32, 1, "blocked"),
        (1000, 32, 2, "strided"),
        (1000, 32, 8, "blocked"),
        (512, 8, 16, "blocked"),
        (512, 64, 4, "blocked"),
        (1000, 0, 8, "blocked"),
    ],
)
def test_a_value_that_repeats_along_a_tile_counts_once_per_element(
    columns: int, threads: int, width: int, layout: str
) -> None:
    # It counted once per thread: the sum was an eighth of this at width 8.
    x = torch.arange(1.0, 25.0, device=DEVICE)
    y = torch.zeros(24, columns, device=DEVICE)
    sums = torch.full_like(x, torch.nan)
    config = column_tile_config(threads, width, layout)
    for kernel in (repeated_row_sums, repeated_and_own_row_sums):
        bound = kernel.bind((x, y, sums.fill_(torch.nan)))
        bound.compile_config(config)(x, y, sums)
        torch.testing.assert_close(sums, x * columns, rtol=0, atol=0)


@skipIfNotCUDA()
@skipUnlessCuteAvailable("requires CuTe DSL")
@pytest.mark.parametrize("columns", [512, 1000])
def test_the_mean_of_a_value_that_repeats_along_a_row(columns: int) -> None:
    # With 32 threads for a row the config did not compile.
    x = torch.arange(1.0, 25.0, device=DEVICE)
    y = torch.zeros(24, columns, device=DEVICE)
    means = torch.full_like(x, torch.nan)
    config = helion.Config(
        block_sizes=[8],
        reduction_loops=[None],
        num_threads=[2, 32],
        cute_vector_widths=[1, 4],
    )
    bound = repeated_whole_row_means.bind((x, y, means))
    bound.compile_config(config)(x, y, means)
    # The sum is exact. Its product with 1 / 1000 is rounded.
    torch.testing.assert_close(means, x, rtol=2e-7, atol=0)


@skipIfNotCUDA()
@skipUnlessCuteAvailable("requires CuTe DSL")
@pytest.mark.parametrize("chunk", [None, 32])
def test_the_sum_of_repeated_sums(chunk: int | None) -> None:
    x = torch.arange(1.0, 25.0, device=DEVICE)
    y, sums = torch.zeros(24, 512, device=DEVICE), torch.full_like(x, torch.nan)
    config = helion.Config(
        block_sizes=[8], reduction_loops=[chunk], num_threads=[0, 1, 0]
    )
    bound = repeated_nested_sums.bind((x, y, sums))
    bound.compile_config(config)(x, y, sums)
    torch.testing.assert_close(sums, x * 512, rtol=0, atol=0)
