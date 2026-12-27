"""The Metal autotuner's GPU timer (``helion._compiler.metal.autotune``) on
MPS: it reads the GPU's time for a call, not the host's; candidates the host
cannot keep up with rank by their GPU time; identical candidates read alike;
a call keeps the cheap ordering behind its feed only when its dispatches prove
it, and otherwise (a kernel that reads none of its arguments, other GPU work,
work outside Helion's launches) is ordered by the wait and still reads its GPU
time."""

from __future__ import annotations

import functools
import statistics
import sys
import time
import unittest
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.metal import autotune as metal_autotune
from helion._testing import skipUnlessBackends
import helion.language as hl

DEVICE = "mps"

pytestmark = [
    pytest.mark.skipif(sys.platform != "darwin", reason="Metal tests require macOS"),
    skipUnlessBackends(["metal"]),
]

_needs_gpu_timestamps = pytest.mark.skipif(
    not metal_autotune._GPU_EVENT_TIMESTAMPS,
    reason="MPS events time the GPU from PyTorch 2.15",
)

_CONFIG = helion.Config(block_sizes=[256])


@helion.kernel(backend="metal", static_shapes=True, config=_CONFIG)
def _scaled(x: torch.Tensor) -> torch.Tensor:
    """Reads its argument, so the feed that binds it orders the call."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * 2.0
    return out


@helion.kernel(backend="metal", static_shapes=True, config=_CONFIG)
def _ramp(x: torch.Tensor) -> torch.Tensor:
    """Reads none of its arguments: ``x`` gives only the length of the output
    it allocates, so its shader binds nothing the feed binds."""
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = (tile.index + 1).to(torch.float32)
    return out


@helion.kernel(backend="metal", static_shapes=True, config=_CONFIG)
def _spin(x: torch.Tensor) -> torch.Tensor:
    """Reads none of its arguments, like ``_ramp``, but spends its time in
    arithmetic rather than in its writes."""
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        v = (tile.index + 1).to(torch.float32)
        for _ in range(64):
            v = torch.sin(v) * 1.0001 + 0.5
        out[tile] = v
    return out


_COMPILED: dict[tuple[str, int], object] = {}


def _candidate(kernel: helion.Kernel, x: torch.Tensor) -> functools.partial:
    """A call of ``kernel`` on ``x`` as the autotuner times a candidate: its
    compiled host function bound to its arguments."""
    key = (kernel.name, x.numel())
    if key not in _COMPILED:
        _COMPILED[key] = kernel.bind((x,)).compile_config(_CONFIG)
    return functools.partial(_COMPILED[key], x)


#: GPU time (ms) of the filler queued ahead of each synchronized call that
#: :func:`_sync_each_call_ms` reads.
_FILLER_MS = 2.0


def _sync_each_call_ms(fn: object, baseline: object, reps: int = 32) -> float:
    """The GPU time of ``fn`` read on the wall clock one synchronized call at
    a time, less that of ``baseline``, a minimal launch on the same path
    (the host's launch and the synchronization).

    The GPU drops its clock when it idles, as it does between synchronized
    calls, so each call is queued right behind a filler of ``_FILLER_MS`` in
    the same command encoder, whose dispatches run in order: the call starts
    on a clocked GPU, and the filler's time cancels with the baseline's.
    Calls of ``fn`` and ``baseline`` alternate, and each side is the median
    of the shortest of each four of its ``reps`` calls in a row: other work
    sharing the GPU only adds time to a call."""
    feed = metal_autotune._feed()
    iters = feed.iters_for(_FILLER_MS)

    def once(f) -> float:  # type: ignore[no-untyped-def]
        torch.mps.synchronize()
        begin = time.perf_counter()
        feed.run(iters)
        f()
        torch.mps.synchronize()
        return (time.perf_counter() - begin) * 1000

    for _ in range(10):
        once(fn)
        once(baseline)
    called, base = [], []
    for _ in range(reps):
        called.append(once(fn))
        base.append(once(baseline))

    def shortest_of_fours(times: list[float]) -> float:
        return statistics.median(
            min(times[at : at + 4]) for at in range(0, len(times), 4)
        )

    return shortest_of_fours(called) - shortest_of_fours(base)


#: A kernel outside Helion's launches whose GPU time grows with ``reps``:
#: each thread runs ``reps`` dependent multiply-adds on its element.
_WORK_SOURCE = """
#include <metal_stdlib>
using namespace metal;
kernel void work(device float* x [[buffer(0)]],
                 constant int& reps [[buffer(1)]],
                 uint tid [[thread_position_in_grid]]) {
    float v = x[tid];
    for (int i = 0; i < reps; ++i) {
        v = fma(v, 0.999f, 0.001f);
    }
    x[tid] = v;
}
"""
_LIB = None


def _work(x: torch.Tensor, reps: int) -> None:
    global _LIB
    if _LIB is None:
        _LIB = torch.mps.compile_shader(_WORK_SOURCE)
    _LIB.work(x, reps, threads=x.numel(), group_size=256)


def _busy(us: float) -> None:
    """Keep the host busy for ``us`` microseconds."""
    end = time.perf_counter() + us * 1e-6
    while time.perf_counter() < end:
        pass


class _Hidden:
    """A callable whose tensors the timer cannot find."""

    def __init__(self, fn: object) -> None:
        self._fn = fn

    def __call__(self) -> object:
        return self._fn()


def _ordering(fn: object) -> str:
    """How the timer orders calls of ``fn`` after their feeds."""
    session = metal_autotune._Session([fn])
    session.start(metal_autotune._WARM_MS)
    (candidate,) = session.candidates
    return "bindings" if candidate.tensors else "wait"


class TestMetalAutotuneTimingMps(unittest.TestCase):
    @_needs_gpu_timestamps
    def test_reads_the_gpu_not_the_host(self) -> None:
        """A call that costs the host far more than the GPU reads as the
        GPU's time: the feed ahead of each call covers the host."""
        x = torch.zeros(1 << 14, device=DEVICE)
        scaled = _candidate(_scaled, x)

        def call() -> object:
            _busy(300)
            return scaled()

        self.assertLess(metal_autotune.do_bench_metal(call, warmup=1, rep=20), 0.1)

    @_needs_gpu_timestamps
    def test_host_bound_candidates_rank_by_gpu_time(self) -> None:
        """The host dispatches the cheap shader more slowly, but the GPU
        executes it faster. The two clocks must rank the candidates in
        opposite orders, even if the GPU-time ratio varies by device."""
        x = torch.zeros(1 << 14, device=DEVICE)

        def cheap() -> None:
            _busy(500)
            _work(x, 16)

        def pricey(reps: int) -> None:
            _busy(200)
            _work(x, reps)

        # Establish the host-bound fixture before checking the GPU timer. If
        # the pricey shader dominates the wall clock on this device, reduce
        # its work until the CPU delay gives the opposite order with room
        # for noise. Do not select a workload using the GPU timer's result.
        wall_times = []
        with patch.object(metal_autotune, "_GPU_EVENT_TIMESTAMPS", False):
            for reps in (4096, 2048, 1024, 512):
                pricey_call = functools.partial(pricey, reps)
                wall_cheap, wall_pricey = metal_autotune.interleaved_bench_metal(
                    [cheap, pricey_call], repeat=50
                )
                wall_times.append((reps, wall_cheap, wall_pricey))
                if wall_cheap - wall_pricey > 0.05:
                    break
            else:
                self.fail(f"No host-bound candidate pair (reps, wall ms): {wall_times}")

        gpu_cheap, gpu_pricey = metal_autotune.interleaved_bench_metal(
            [cheap, pricey_call], repeat=50
        )
        self.assertTrue(
            0 < gpu_cheap < gpu_pricey < float("inf"),
            "GPU timer ranked the candidates incorrectly. "
            f"{wall_times=}, GPU times (ms): {gpu_cheap=:.4f}, {gpu_pricey=:.4f}",
        )

    def test_identical_candidates_measure_the_same(self) -> None:
        """N copies of one kernel rank as a tie: the true ratio is exactly 1
        by construction, so any spread is the timer's (position in a round,
        drift).  Best of three attempts, as the GPU is shared."""
        same = _candidate(_scaled, torch.zeros(1 << 20, device=DEVICE))
        for count in (2, 4):
            with self.subTest(candidates=count):
                spreads = []
                for _ in range(3):
                    times = metal_autotune.interleaved_bench_metal(
                        [same] * count, repeat=60
                    )
                    self.assertEqual(len(times), count)
                    spreads.append(max(times) / min(times))
                self.assertLess(min(spreads), 1.1, f"spreads={spreads}")

    def test_interleaved_agrees_with_do_bench(self) -> None:
        """The interleaved bench ranks two candidates by the ratio the
        sequential one reads.  Best of three attempts, as the GPU is
        shared."""
        cheap = _candidate(_scaled, torch.zeros(1 << 16, device=DEVICE))
        pricey = _candidate(_scaled, torch.zeros(1 << 22, device=DEVICE))
        errors = []
        for _ in range(3):
            truth = float(metal_autotune.do_bench_metal(pricey)) / float(
                metal_autotune.do_bench_metal(cheap)
            )
            t_cheap, t_pricey = metal_autotune.interleaved_bench_metal(
                [cheap, pricey], repeat=30
            )
            self.assertGreater(truth, 2.0)
            errors.append(abs(t_pricey / t_cheap / truth - 1))
        self.assertLess(min(errors), 0.25, f"{errors=}")

    @_needs_gpu_timestamps
    def test_only_proven_calls_keep_the_bindings(self) -> None:
        """A Helion kernel whose shader binds a tensor its feed binds keeps the
        cheap ordering; a kernel that reads none of its arguments, a call
        that also runs an operator on the GPU or a shader of its own beside
        the launch, a function around a launch, work outside Helion's
        launches and a callable whose tensors are not found are ordered by
        the wait.  No sample of any is lost."""
        x = torch.zeros(1 << 16, device=DEVICE)
        y = torch.zeros(1 << 16, device=DEVICE)
        z = torch.zeros(1 << 16, device=DEVICE)
        scaled = _candidate(_scaled, x)

        def last_of(*tensors: torch.Tensor) -> object:
            return scaled()

        def zero_then_scale() -> object:
            y.zero_()
            return scaled()

        def shader_then_scale() -> object:
            _work(z, 64)
            return scaled()

        expected = {
            "reads its argument": (scaled, "bindings"),
            "reads none of its arguments": (_candidate(_ramp, x), "wait"),
            "another operator on the GPU": (zero_then_scale, "wait"),
            "a shader beside the launch": (shader_then_scale, "wait"),
            "a function around a launch": (functools.partial(last_of, x), "wait"),
            "outside Helion's launches": (functools.partial(_work, x, 64), "wait"),
            "tensors not found": (_Hidden(scaled), "wait"),
        }
        unreadable = 0
        gpu_ms = metal_autotune._Sample.gpu_ms

        def counting(sample: metal_autotune._Sample) -> float | None:
            nonlocal unreadable
            value = gpu_ms(sample)
            unreadable += value is None
            return value

        with patch.object(metal_autotune._Sample, "gpu_ms", counting):
            for name, (call, ordering) in expected.items():
                with self.subTest(call=name):
                    self.assertEqual(_ordering(call), ordering)
                    ms = metal_autotune.do_bench_metal(call, warmup=1, rep=20)
                    self.assertGreater(ms, 0.0)
                    self.assertLess(ms, 1.0)
        self.assertEqual(unreadable, 0)

    @_needs_gpu_timestamps
    def test_unordered_kernel_reads_its_sync_each_call_time(self) -> None:
        """A kernel whose shader reads none of its arguments would start
        during its feed; ordered by the wait, it reads the GPU time a
        synchronized call shows (a kernel that reads its argument, ordered by
        its feed, likewise).  The first is compute-bound: a memory-bound call
        reads several percent below even a clocked synchronized call, in the
        state its feed leaves, behind the wait as when bound."""
        baseline = _candidate(_scaled, torch.zeros(256, device=DEVICE))
        for kernel, size, ordering in (
            (_spin, 1 << 20, "wait"),
            (_scaled, 1 << 26, "bindings"),
        ):
            with self.subTest(kernel=kernel.name):
                call = _candidate(kernel, torch.zeros(size, device=DEVICE))
                self.assertEqual(_ordering(call), ordering)
                # Best of three attempts, as the GPU is shared.
                pairs = []
                for _ in range(3):
                    reference = _sync_each_call_ms(call, baseline)
                    reading = float(metal_autotune.do_bench_metal(call))
                    pairs.append((abs(reading / reference - 1), reading, reference))
                self.assertLess(
                    min(pairs)[0], 0.1, f"(error, reading, reference): {pairs}"
                )

    def test_wall_clock_fallback_ties_identical_candidates(self) -> None:
        """Before PyTorch 2.15 the benchmarks time batches on the wall clock;
        those too read copies of one kernel as a tie, and two kernels in the
        order of their work.  Best of three attempts, as the GPU is shared."""
        x = torch.zeros(1 << 20, device=DEVICE)

        def same() -> None:
            _work(x, 64)

        def pricey() -> None:
            _work(x, 1024)

        with patch.object(metal_autotune, "_GPU_EVENT_TIMESTAMPS", False):
            spreads = []
            for _ in range(3):
                times = metal_autotune.interleaved_bench_metal([same] * 3, repeat=20)
                spreads.append(max(times) / min(times))
            t_same, t_pricey = metal_autotune.interleaved_bench_metal(
                [same, pricey], repeat=20
            )
        self.assertLess(min(spreads), 1.25, f"spreads={spreads}")
        self.assertGreater(t_pricey / t_same, 2.0)


if __name__ == "__main__":
    unittest.main()
