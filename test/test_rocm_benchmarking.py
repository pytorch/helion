from __future__ import annotations

import functools
import math

import pytest
import torch

from helion._testing import DEVICE
from helion.autotuner.benchmarking import interleaved_bench

pytestmark = pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(),
    reason="Requires the HIP event and graph runtime",
)


def test_interleaved_bench_large_repeat() -> None:
    # Unbounded live events crashed final autotune verification on ROCm 7.2;
    # interleaved_bench now reuses batches of _ROCM_INTERLEAVED_EVENT_PAIRS
    # (128 per function here). Several batches plus an uneven tail exercise
    # both the reuse and the last partially filled batch. Every timed
    # iteration also zeroes the 256 MiB benchmark cache, so keep the repeat
    # small enough to fit the per-test CI budget on a GPU shared by four
    # xdist workers.
    repeat = 1003
    counters = torch.zeros((8, 1024), device=DEVICE)
    functions = [functools.partial(row.add_, 1) for row in counters]
    timings = interleaved_bench(functions, repeat=repeat)
    assert len(timings) == len(functions)
    assert all(math.isfinite(value) and value > 0 for value in timings)
    # One initial warmup, followed by every requested repetition.
    torch.testing.assert_close(counters, torch.full_like(counters, repeat + 1))


def test_cold_cache_cudagraph_timing() -> None:
    pytest.importorskip("tritonbench.components.do_bench.run")
    from benchmarks.rocm_utils import do_bench_cudagraph_with_cache_clear

    # Each sample is a [flush, mm] graph's time less the flush graph's, timed
    # apart. Other work on the GPU (the lane's other tests) can push a sample
    # below zero, but not the median of a matmul that takes longer than the
    # flush. torch.median is the statistic the timer reports in median mode.
    a = torch.randn((4096, 4096), device=DEVICE, dtype=torch.float16)
    b = torch.randn_like(a)
    output = torch.empty_like(a)
    expected = a @ b
    times = do_bench_cudagraph_with_cache_clear(
        lambda: torch.mm(a, b, out=output), rep=100, return_mode="all"
    )
    assert isinstance(times, list)
    assert len(times) == 10
    assert all(math.isfinite(value) for value in times)
    assert torch.tensor(times).median().item() > 0
    torch.testing.assert_close(output, expected)
