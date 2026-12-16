from __future__ import annotations

import functools
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from helion._testing import DEVICE
from helion._testing.benchmark_timers import TIMER_SETTINGS
from helion.autotuner import benchmarking
from helion.autotuner.benchmarking import SEARCH_REPLAY_BATCH_US
from helion.autotuner.benchmarking import do_bench
from helion.autotuner.benchmarking import interleaved_bench

pytestmark = pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(),
    reason="Requires the HIP event and graph runtime",
)


@pytest.fixture(autouse=True)
def _timer_defaults(monkeypatch) -> None:
    """The timer settings unset (HELION_BENCHMARK_CUDAGRAPH=0 would refuse
    the graphs), whatever the shell exports; the subprocesses below copy
    this environment."""
    for name in TIMER_SETTINGS:
        monkeypatch.delenv(name, raising=False)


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


def test_do_bench_reads_a_short_kernel_from_batched_hip_graph_replays() -> None:
    # A search on ROCm reads its short kernels from batched graph replays
    # (``PopulationBasedSearch._settle_on_graph_replays``): HIP graphs are
    # available to the timers, and a window of a microsecond kernel is read
    # from batches of [flush, call] against batches of the flushes alone, of
    # which every replay ran its calls.
    assert benchmarking._cudagraph_unavailable_reason() is None
    counter = torch.zeros(1024, device=DEVICE)
    # (the window's samples: without its batches it reads a lone inf; its
    # median would read inf as well where other work on a shared GPU, a
    # lane's other workers, left no sample above zero, ``_positive_median``)
    samples = do_bench(
        functools.partial(counter.add_, 1),
        warmup=1,
        rep=20,
        return_mode="all",
        l2_flush_mode="call",
        default_cudagraph=True,
        replay_batch_us=SEARCH_REPLAY_BATCH_US,
        replay_batch_only=True,
    )
    assert isinstance(samples, list) and samples, samples
    assert all(math.isfinite(sample) for sample in samples), samples
    torch.cuda.synchronize()
    # (a batch of a microsecond kernel holds the most calls a batch holds)
    assert counter[0].item() > benchmarking._FINE_BATCH_MAX_CALLS


# A fresh process that times an hl.barrier (cooperative) kernel between CUDA
# events, after four graph captures of a plain kernel with ``captures``.
_BARRIER_AFTER_CAPTURES = """
from __future__ import annotations

import functools
import os
import sys

import torch

import helion
from helion.autotuner import benchmarking
import helion.language as hl


@helion.kernel(backend="triton", static_shapes=True)
def barrier_dep_single(x: torch.Tensor) -> torch.Tensor:
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        tmp[t] = x[t] * 2
    hl.barrier()
    for t in hl.tile(x.size(0)):
        out[t] = tmp[t] + 1
    return out


x = torch.randn(1 << 16, device="cuda")
if sys.argv[1] == "captures":
    for _ in range(4):
        y = torch.ones(1024, device="cuda")
        assert benchmarking.graph_replay_reads(functools.partial(y.mul_, 2.0))
    torch.cuda.synchronize()
bound = barrier_dep_single.bind((x,))
fn = bound.compile_config(bound.config_spec.default_config())
torch.testing.assert_close(fn(x), x * 2 + 1)
reading = benchmarking.do_bench(
    functools.partial(fn, x), warmup=1, rep=50, return_mode="median"
)
print(f"READING {reading}", flush=True)
# (ROCm 7.0.2 can crash in hsa_shut_down at the exit of a process that made a
# cooperative launch)
os._exit(0)
"""


@pytest.mark.slow
def test_graph_captures_leave_later_cooperative_launches_fast(tmp_path: Path) -> None:
    # On MI350 (ROCm 7.0.2) launches on three or more distinct side streams
    # ahead of a process's first cooperative launch slow every later one about
    # 4.5x (this barrier kernel read 190-251 us between events after them,
    # 49-56 us after 64 launches on one side stream). Four graph captures, as
    # four short-kernel searches of one process asked for, share the device's
    # one capture stream (``benchmarking._capture_stream``) and leave the
    # kernel as fast as a process that captured nothing.
    script = tmp_path / "barrier_after_captures.py"
    script.write_text(_BARRIER_AFTER_CAPTURES, encoding="utf-8")
    env = os.environ.copy()
    root = Path(__file__).resolve().parents[1]
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(root), env.get("PYTHONPATH")])
    )

    def reading(mode: str) -> float:
        result = subprocess.run(
            [sys.executable, str(script), mode],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        lines = [
            line for line in result.stdout.splitlines() if line.startswith("READING ")
        ]
        assert result.returncode == 0 and lines, result.stdout + result.stderr
        return float(lines[-1].split()[1])

    # (the least of three fresh processes of each kind, interleaved: a
    # cooperative launch waits for the whole device, so other work on a
    # shared GPU stretches single readings)
    readings: dict[str, list[float]] = {"alone": [], "captures": []}
    for _ in range(3):
        for mode, values in readings.items():
            values.append(reading(mode))
    alone = min(readings["alone"])
    after_captures = min(readings["captures"])
    assert after_captures < 2.0 * alone, readings
