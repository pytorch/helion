from __future__ import annotations

import contextlib
import gc
import logging
import math
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import NamedTuple
from unittest.mock import Mock

from benchmarks.cute.better_benchmark import bench
import pytest
import torch
from torch.profiler import ProfilerActivity
from torch.profiler import profile

from helion._dist_utils import all_ranks_agree
from helion._testing import DEVICE
from helion._testing import onlyOn
from helion._testing.benchmark_timers import TIMER_SETTINGS
from helion._testing.benchmark_timers import stand_in_trace
from helion._testing.benchmark_timers import trace_test
from helion.autotuner import benchmark_job
from helion.autotuner import benchmarking
from helion.autotuner.benchmark_job import KernelTimerProbeJob
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
from helion.autotuner.benchmark_worker import BenchmarkTimeout
from helion.autotuner.benchmark_worker import BenchmarkWorker
from helion.autotuner.benchmark_worker import BenchmarkWorkerUnkillable
from helion.runtime.cute import launch_caches
from helion.runtime.settings import _get_backend

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator


@pytest.fixture(autouse=True)
def _timer_defaults(monkeypatch) -> None:
    """Every test of this module starts with the timer settings unset, whatever
    the shell exports or an earlier test left in the worker; a test that
    needs a setting sets it itself."""
    for name in TIMER_SETTINGS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="class")
def _exported_timer_settings() -> Iterator[None]:
    """A shell that exports the four settings, named here so that the test
    below fails when ``TIMER_SETTINGS`` lacks one. (Class scope: built
    before the function fixtures of a test, ``_timer_defaults`` among them.)"""
    with pytest.MonkeyPatch.context() as shell:
        shell.setenv("HELION_BENCHMARK_CUDAGRAPH", "1")
        shell.setenv("HELION_AUTOTUNE_L2_FLUSH", "0")
        shell.setenv("HELION_AUTOTUNE_FINAL_L2_FLUSH", "0")
        shell.setenv("HELION_AUTOTUNE_TARGET_REGIME", "0")
        yield


@pytest.mark.cpu_only
@pytest.mark.usefixtures("_exported_timer_settings")
class TestExportedTimerSettings:
    def test_a_test_of_this_module_reads_the_defaults(self) -> None:
        """Under a shell that exports the four settings, a test of this
        module still starts from their defaults."""
        assert not benchmarking._env_get_bool(
            benchmarking._BENCHMARK_CUDAGRAPH_ENV, default=False
        )
        # (each of the three regimes would read ``off`` from the shell's ``0``)
        assert benchmarking._l2_flush_mode() == "call"
        assert benchmarking.final_selection_l2_flush_mode() == "call"
        assert benchmarking.final_selection_target_regime() == "auto"


def test_batched_replay_calls_fold_short_kernels_only() -> None:
    assert benchmarking._batched_replay_calls(math.inf) == 1
    assert benchmarking._batched_replay_calls(0.0) == 1
    assert benchmarking._batched_replay_calls(200.0) == 1
    assert benchmarking._batched_replay_calls(64.0) == 1
    assert benchmarking._batched_replay_calls(30.0) == 3
    # The single-replay floor (~6 us) still folds a bounded number of calls.
    assert benchmarking._batched_replay_calls(6.0) == 11
    assert (
        benchmarking._batched_replay_calls(0.5)
        == benchmarking._BATCHED_REPLAY_MAX_CALLS
    )


@pytest.mark.skipif(DEVICE.type != "cuda", reason="requires CUDA")
def test_kernels_below_the_launch_floor_are_timed_as_batched_flushed_graphs(
    monkeypatch,
) -> None:
    """A single graph replay per event pair reads the graph launch floor for
    any kernel shorter than it.  Such a kernel is timed as one graph holding
    ``calls`` x [L2 flush; call] against a graph of the flushes alone: every
    sample is one replay of each, and the per-call time is their difference
    over ``calls``.  The floor estimate is pinned so the batch is known, and
    the replays are counted rather than timed."""
    monkeypatch.setenv("HELION_BENCHMARK_CUDAGRAPH", "1")
    # Every single replay is estimated at 4 us: ceil(64 / 4) = 16 calls.
    monkeypatch.setattr(
        benchmarking, "_single_replay_estimate_us", lambda *args, **kwargs: 4.0
    )
    make_batched = benchmarking._make_batched_cudagraph_replay
    batches: list[int] = []
    replays = {"kernel": 0, "flush": 0}

    def counted_batched(
        fn: Callable[[], object] | None,
        clear_cache: Callable[[], None],
        calls: int,
        keep_outputs: bool = False,
    ) -> Callable[[], None]:
        replay = make_batched(fn, clear_cache, calls, keep_outputs=keep_outputs)
        kind = "flush" if fn is None else "kernel"
        if fn is not None:
            batches.append(calls)

        def counting_replay() -> None:
            replays[kind] += 1
            replay()

        return counting_replay

    monkeypatch.setattr(benchmarking, "_make_batched_cudagraph_replay", counted_batched)
    small = torch.randn(1 << 14, device=DEVICE)
    outs = [torch.empty_like(small), torch.empty_like(small)]

    def first() -> None:
        torch.add(small, 1.0, out=outs[0])

    def second() -> None:
        torch.add(small, 2.0, out=outs[1])

    times = benchmarking.interleaved_bench([first, second], repeat=40)
    assert batches == [16, 16]
    # 40 samples of 16 calls are more than needed: the loop shrinks to 20
    # samples, each one batched replay per kernel and one flush replay.
    assert replays == {"kernel": 40, "flush": 20}
    assert len(times) == 2

    # do_bench batches the same way; the flush-only graph is timed once per
    # _BATCHED_FLUSH_EVERY samples, next to the samples it corrects.
    benchmarking.do_bench(first, fixed_repetitions=10, return_mode="median")
    assert batches == [16, 16, 16]
    assert replays == {"kernel": 50, "flush": 23}


@pytest.mark.skipif(DEVICE.type != "cuda", reason="requires CUDA")
def test_a_searchs_batch_is_captured_and_timed_on_the_device(monkeypatch) -> None:
    """With ``replay_batch_us`` a call whose single replay is estimated far
    above the launch floor (200 us of kernel time, pinned) is timed as a
    batched flushed graph as well: ceil(1024 / 200) = 6 calls against the
    graph of their flushes, the timer of a search that reads its candidates
    from replays in its own process. A call longer than the batch (pinned at
    2 ms) is a batch of one call against the graph of its flush. Without the
    argument such a call is one replay per sample, and neither argument nor
    environment leaves CUDA events."""
    # what a single replay adds to a kernel, read on the device: 14-15 us on
    # an idle MI350. On ROCm the other workers of the run share the device
    # and stretch even the best of its three replays (96 us on a loaded
    # MI350), so there the reading is held to what the batch sizing needs of
    # it, room for kernel time in the search's batch; on NVIDIA to 64 us ...
    floor = benchmarking._replay_launch_floor_us(
        benchmarking._no_cache_clear, torch.cuda
    )
    bound = benchmarking.SEARCH_REPLAY_BATCH_US if torch.version.hip else 64.0
    assert 0.0 < floor < bound
    # ... and pinned with the estimate from here on
    monkeypatch.setattr(
        benchmarking, "_single_replay_estimate_us", lambda *args, **kwargs: 210.0
    )
    monkeypatch.setattr(benchmarking, "_replay_launch_floor_us", lambda *args: 10.0)
    make_batched = benchmarking._make_batched_cudagraph_replay
    batches: list[int] = []
    replays = {"kernel": 0, "flush": 0}

    def counted_batched(
        fn: Callable[[], object] | None,
        clear_cache: Callable[[], None],
        calls: int,
        keep_outputs: bool = False,
    ) -> Callable[[], None]:
        replay = make_batched(fn, clear_cache, calls, keep_outputs=keep_outputs)
        kind = "flush" if fn is None else "kernel"
        if fn is not None:
            batches.append(calls)

        def counting_replay() -> None:
            replays[kind] += 1
            replay()

        return counting_replay

    monkeypatch.setattr(benchmarking, "_make_batched_cudagraph_replay", counted_batched)
    small = torch.randn(1 << 14, device=DEVICE)
    outs = [torch.empty_like(small), torch.empty_like(small)]

    def first() -> None:
        torch.add(small, 1.0, out=outs[0])

    def second() -> None:
        torch.add(small, 2.0, out=outs[1])

    search = {
        "default_cudagraph": True,
        "replay_batch_us": benchmarking.SEARCH_REPLAY_BATCH_US,
    }
    reading = benchmarking.do_bench(
        first, fixed_repetitions=8, return_mode="median", **search
    )
    assert batches == [6]
    # eight samples, the flush graph next to every fourth
    assert replays == {"kernel": 8, "flush": 2}
    # (A reading is the difference of two graphs' times: positive, and
    # infinite where other work on the device swamps the difference in every
    # sample, ``_positive_median``. The test device is shared with the other
    # workers of the run.)
    assert isinstance(reading, float) and reading > 0
    readings = benchmarking.interleaved_bench([first, second], repeat=40, **search)
    assert batches == [6, 6, 6]
    assert replays == {"kernel": 8 + 2 * 20, "flush": 2 + 20}
    assert all(value > 0 for value in readings)
    # one replay per sample without the search's batch ...
    benchmarking.do_bench(
        first, fixed_repetitions=8, return_mode="median", default_cudagraph=True
    )
    # ... and CUDA events without a replay
    benchmarking.do_bench(first, fixed_repetitions=8, return_mode="median")
    assert batches == [6, 6, 6]
    # A call longer than the batch: one [flush, call] against that flush.
    # (Eight adds over 64 MB: a call that takes longer than its flush.)
    monkeypatch.setattr(
        benchmarking, "_single_replay_estimate_us", lambda *args, **kwargs: 2010.0
    )
    large = torch.randn(1 << 24, device=DEVICE)
    large_out = torch.empty_like(large)

    def long_call() -> None:
        for _ in range(8):
            torch.add(large, 1.0, out=large_out)

    replays.update(kernel=0, flush=0)
    reading = benchmarking.do_bench(
        long_call, fixed_repetitions=8, return_mode="median", **search
    )
    assert batches == [6, 6, 6, 1]
    assert replays == {"kernel": 8, "flush": 2}
    assert isinstance(reading, float) and reading > 0


@pytest.mark.skipif(DEVICE.type != "cuda", reason="requires CUDA")
def test_a_capture_warms_up_behind_what_the_caller_queued() -> None:
    """A capture runs its call once on a stream of its own before it
    captures it. That stream waits for the caller's: what the caller queued
    (a search clones the arguments its kernel writes into, then probes the
    capture) is written before the call reads it. Here the value the call
    reads is written behind a queue of matrix products."""
    benchmarking.steady_graph_dispatch()  # (its first call synchronizes)
    busy = torch.randn(2048, 2048, device=DEVICE)
    product = torch.empty_like(busy)
    value = torch.zeros(1, device=DEVICE)

    def queue_the_write(written: float) -> None:
        torch.cuda.synchronize()
        for _ in range(64):
            torch.mm(busy, busy, out=product)
        value.fill_(written)

    seen: list[torch.Tensor] = []

    def call() -> None:
        seen.append(value.clone())

    queue_the_write(7.0)
    benchmarking._make_cudagraph_replay(call)
    queue_the_write(9.0)
    benchmarking._make_batched_cudagraph_replay(call, benchmarking._no_cache_clear, 2)
    # the first call of each capture is its warm-up
    assert seen[0].item() == 7.0
    assert seen[2].item() == 9.0


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_a_capture_names_a_stream_of_the_current_device() -> None:
    """``torch.cuda.graph`` captures on one default stream for the process,
    a stream of the device that was current at the process's first capture.
    A capture on it of a call on another device records none of the call's
    launches, and its replays run nothing: timed, such a replay reads next
    to nothing for every config. The timers' captures name a stream of the
    current device."""
    first, second = torch.device("cuda", 0), torch.device("cuda", 1)
    with torch.cuda.device(first):
        count = torch.zeros(4, device=first)
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            count.add_(1)
    with torch.cuda.device(second):
        source = torch.ones(4, device=second)
        copy = torch.zeros(4, device=second)

        def call() -> None:
            copy.copy_(source)

        for capture in (
            benchmarking._make_cudagraph_replay,
            lambda fn: benchmarking._make_batched_cudagraph_replay(
                fn, benchmarking._no_cache_clear, 2
            ),
        ):
            source.fill_(1.0)
            replay = capture(call)
            source.fill_(5.0)
            replay()
            torch.cuda.synchronize()
            assert copy.tolist() == [5.0] * 4


@pytest.mark.skipif(DEVICE.type != "cuda", reason="requires CUDA")
def test_a_window_of_replays_starts_without_the_lines_earlier_windows_pinned(
    released_pins,
) -> None:
    """A search that times its candidates through batched graph replays in
    its own process runs every window on the same arguments, as one that
    reads them from the trace does: such a window displaces the L2 lines
    earlier windows pinned once, before its estimate and its timed replays,
    in each regime that flushes. Every other window keeps L2 as it is, as
    before: one that does not flush, a replay window that is not a search's
    batch, and one timed with CUDA events."""
    small = torch.randn(1 << 14, device=DEVICE)
    out = torch.empty_like(small)

    def call() -> None:
        torch.add(small, 1.0, out=out)

    def window(*, subtracts_flush: bool, **kwargs: object) -> None:
        reading = benchmarking.do_bench(
            call,
            fixed_repetitions=8,
            return_mode="median",
            **kwargs,  # pyrefly: ignore[bad-argument-type]
        )
        assert isinstance(reading, float) and reading > 0
        # (infinite only where the reading is a batch less its flushes:
        # other work on the shared test device can swamp that subtraction
        # in every sample, ``_positive_median``)
        assert subtracts_flush or math.isfinite(reading)

    search = {
        "default_cudagraph": True,
        "replay_batch_us": benchmarking.SEARCH_REPLAY_BATCH_US,
    }
    for windows in range(1, 3):
        window(subtracts_flush=True, **search)
        # a buffer of the flush's 256 MB, swept once before each window
        assert [buffer.numel() for buffer in released_pins] == [1 << 26] * windows
    window(subtracts_flush=False, **search, l2_flush_mode="replay")
    assert len(released_pins) == 3
    window(subtracts_flush=False, **search, l2_flush_mode="off")
    window(subtracts_flush=True, default_cudagraph=True)
    window(subtracts_flush=False)
    assert len(released_pins) == 3


@onlyOn(["cuda", "rocm", "xpu"])
def test_resident_batches_are_sized_from_back_to_back_calls(monkeypatch) -> None:
    """A one-call graph replay of a 2.8 us kernel reads ~11 us (graph launch
    latency), which sizes a 6-call batch in which that latency still hides the
    kernels' differences. When a batch's calls run back to back (``off`` and
    ``replay`` modes) it is re-sized from a probe batch's per-call time, the
    deployed regime, so the short kernel gets the full batch; the per-call
    flushed mode keeps its sizing; ``replay`` also fills the batch towards the
    harness's burst for kernels the single-replay sizing leaves unbatched."""
    probes: list[int] = []

    def fake_batched(fns, clear_cache, calls, keep_outputs=False):
        probes.append(calls)
        return ([object()] * len(fns), None)

    def fake_estimate(replay, clear_cache, di, samples=3):
        # The probe batch runs ``calls`` back-to-back 2.8 us kernels.
        return 2.8 * probes[-1]

    monkeypatch.setattr(benchmarking, "_batched_flushed_replays", fake_batched)
    monkeypatch.setattr(benchmarking, "_single_replay_estimate_us", fake_estimate)
    assert benchmarking._batched_replay_calls(10.78) == 6
    assert (
        benchmarking._back_to_back_batch_calls(
            [object()], benchmarking._no_cache_clear, None, 6, mode="off"
        )
        == benchmarking._BATCHED_REPLAY_MAX_CALLS
    )
    assert probes == [6]
    assert (
        benchmarking._back_to_back_batch_calls(
            [object()], benchmarking._no_cache_clear, None, 6, mode="call"
        )
        == 6
    )
    assert (
        benchmarking._back_to_back_batch_calls(
            [object()], benchmarking._no_cache_clear, None, 1, mode="off"
        )
        == 1
    )
    assert probes == [6]
    # A 70 us kernel: single replay 78 us -> 1 call; ``replay`` probes it and
    # fills the batch to ceil(1024 / 70) = 15 calls.
    monkeypatch.setattr(
        benchmarking,
        "_single_replay_estimate_us",
        lambda replay, clear_cache, di, samples=3: 70.0 * probes[-1],
    )
    assert (
        benchmarking._back_to_back_batch_calls(
            [object()], benchmarking._no_cache_clear, None, 1, mode="replay"
        )
        == 15
    )
    assert probes == [6, 1]
    # The probe's captures are agreed across the group
    # (``_batched_flushed_replays``): one that another rank could not capture
    # keeps every rank's single-replay sizing, before any rank replays it.
    groups: list[str | None] = []

    def failed_elsewhere(fns, clear_cache, calls, keep_outputs=False, **group):
        groups.append(group.get("process_group_name"))

    monkeypatch.setattr(benchmarking, "_batched_flushed_replays", failed_elsewhere)
    monkeypatch.setattr(
        benchmarking,
        "_single_replay_estimate_us",
        lambda replay, clear_cache, di, samples=3: pytest.fail("replayed the probe"),
    )
    assert (
        benchmarking._back_to_back_batch_calls(
            [object()],
            benchmarking._no_cache_clear,
            None,
            3,
            mode="off",
            process_group_name="pg",
        )
        == 3
    )
    assert groups == ["pg"]
    # A probe that cannot be captured keeps the single-replay sizing.
    monkeypatch.setattr(benchmarking, "_batched_flushed_replays", lambda *args: None)
    assert (
        benchmarking._back_to_back_batch_calls(
            [object()], benchmarking._no_cache_clear, None, 3, mode="off"
        )
        == 3
    )


@pytest.mark.cpu_only
def test_batch_captures_are_agreed_one_by_one(monkeypatch) -> None:
    """The ranks agree after each capture of a batch, before the next one
    warms its function up: a capture that failed on any rank fails the batch
    there and then, so no rank runs the next function's warm-up call (whose
    collective the failed rank would never join). Without a group nothing
    is agreed with anyone."""
    captured: list[object] = []
    agreed: list[tuple[bool, str | None]] = []
    peers_agree = [True]

    def capture(fn, clear_cache, calls, keep_outputs=False):
        captured.append(fn)
        if fn == "faults here":
            raise RuntimeError("out of memory")
        return lambda: None

    def all_ranks_agree(flag: bool, process_group_name: str | None = None) -> bool:
        agreed.append((flag, process_group_name))
        return flag and peers_agree[0]

    flush = lambda: None  # noqa: E731
    monkeypatch.setattr(benchmarking, "_make_batched_cudagraph_replay", capture)
    monkeypatch.setattr(benchmarking, "all_ranks_agree", all_ranks_agree)
    batched = benchmarking._batched_flushed_replays(
        ["a", "b"], flush, 4, process_group_name="pg"
    )
    assert batched is not None and len(batched[0]) == 2
    assert batched[1] is not None
    assert captured == ["a", "b", None]
    assert agreed == [(True, "pg")] * 3
    # another rank failed its first capture: nobody warms up "b"
    captured.clear()
    agreed.clear()
    peers_agree[0] = False
    assert (
        benchmarking._batched_flushed_replays(
            ["a", "b"], flush, 4, process_group_name="pg"
        )
        is None
    )
    assert captured == ["a"]
    assert agreed == [(True, "pg")]
    # this rank fails it, and says so
    captured.clear()
    agreed.clear()
    peers_agree[0] = True
    assert (
        benchmarking._batched_flushed_replays(
            ["faults here", "b"], flush, 4, process_group_name="pg"
        )
        is None
    )
    assert captured == ["faults here"]
    assert agreed == [(False, "pg")]


def test_replay_batches_grow_to_the_long_graph_rule(monkeypatch) -> None:
    """``replay`` mode doubles the batch past the 16-call burst until one
    replay lasts 400 us (the catalogue's graph_long_ms rule), at most 256
    calls and within the memory guard; ``off`` keeps the 16-call cap."""
    probes: list[int] = []
    per_call = {"us": 3.0}

    def fake_batched(fns, clear_cache, calls, keep_outputs=False):
        probes.append(calls)
        return ([object()] * len(fns), None)

    monkeypatch.setattr(benchmarking, "_batched_flushed_replays", fake_batched)
    monkeypatch.setattr(
        benchmarking,
        "_single_replay_estimate_us",
        lambda replay, clear_cache, di, samples=3: per_call["us"] * probes[-1],
    )

    def sized(mode: str, calls: int = 16) -> int:
        return benchmarking._back_to_back_batch_calls(
            [object()], benchmarking._no_cache_clear, None, calls, mode=mode
        )

    # 3 us: 16 calls are 48 us -> doubled four times to the 256-call cap
    assert sized("replay") == 256
    assert sized("off") == 16
    # 10 us: 160 us -> 64 calls (640 us); 30 us: 480 us already -> 16
    per_call["us"] = 10.0
    assert sized("replay") == 64
    per_call["us"] = 30.0
    assert sized("replay") == 16
    # 70 us single-replay sizing: filled to 15 calls (1050 us), no growth
    per_call["us"] = 70.0
    assert sized("replay", calls=1) == 15
    assert sized("off") == 16


def _fake_builder_parts(monkeypatch, *, per_call_us: float, fail_above: int | None):
    """Fakes for ``_build_batched_replays``: records executions and
    agreements in order, fails captures above ``fail_above`` calls."""
    events: list[tuple[str, object]] = []

    def fake_estimate(replay, clear_cache, di, samples=3):
        events.append(("estimate", replay))
        return 11.0  # one single replay of a ~3 us kernel reads ~11 us

    def fake_back_to_back(fns, clear_cache, di, calls, *, mode, process_group_name):
        events.append(("probe", calls))
        return 256 if mode == "replay" else 16

    def fake_memory(fns, calls, process_group_name=None):
        # the guard agrees its cap itself (the smallest of the ranks')
        events.append(("memory", (calls, process_group_name)))
        return calls

    def fake_batched(fns, clear_cache, calls, keep_outputs=False, **group):
        # (the captures agree across ``group`` themselves)
        events.append(("capture", (calls, keep_outputs, clear_cache)))
        if fail_above is not None and calls > fail_above:
            return None
        return ([("batch", calls)] * len(fns), None)

    def fake_sync(obj, process_group_name=None):
        events.append(("agree", obj))
        return obj

    monkeypatch.setattr(benchmarking, "_single_replay_estimate_us", fake_estimate)
    monkeypatch.setattr(benchmarking, "_back_to_back_batch_calls", fake_back_to_back)
    monkeypatch.setattr(benchmarking, "_batch_memory_calls", fake_memory)
    monkeypatch.setattr(benchmarking, "_batched_flushed_replays", fake_batched)
    monkeypatch.setattr(benchmarking, "sync_object", fake_sync)
    return events


def test_batch_sizes_are_agreed_before_anything_runs_on_them(monkeypatch) -> None:
    """Every rank agrees on a size before the probe, the memory guard or the
    capture run with it, so a kernel holding a collective is launched the
    same number of times everywhere."""
    events = _fake_builder_parts(monkeypatch, per_call_us=3.0, fail_above=None)
    fn = object()
    calls, replays, flush = benchmarking._build_batched_replays(
        [fn],
        [fn],
        benchmarking._no_cache_clear,
        None,
        mode="replay",
        process_group_name="pg",
    )
    assert calls == 256 and replays == [("batch", 256)] and flush is None
    kinds = [kind for kind, _ in events]
    # estimate -> agree(6) -> probe(6) -> agree(256) -> memory(256, agreed in
    # the guard among the group's ranks) -> capture
    assert kinds == [
        "estimate",
        "agree",
        "probe",
        "agree",
        "memory",
        "capture",
    ]
    assert events[1] == ("agree", 6)  # ceil(64 / 11) single-replay sizing
    assert events[2] == ("probe", 6)
    assert events[4] == ("memory", (256, "pg"))
    assert events[5][1] == (256, True, benchmarking._no_cache_clear)


def test_call_regime_keeps_its_batches_light(monkeypatch) -> None:
    """The per-call flush regime neither keeps outputs nor runs the memory
    guard's extra call; its batch flushes between calls and keeps the
    flush-only graph for the subtraction."""
    events = _fake_builder_parts(monkeypatch, per_call_us=3.0, fail_above=None)
    fn = object()

    def clear() -> None:
        pass

    calls, _replays, _flush = benchmarking._build_batched_replays(
        [fn], [fn], clear, None, mode="call", process_group_name=None
    )
    assert calls == 16
    kinds = [kind for kind, _ in events]
    assert "memory" not in kinds
    assert events[-1] == ("capture", (16, False, clear))
    events.clear()
    calls, _replays, _flush = benchmarking._build_batched_replays(
        [fn], [fn], clear, None, mode="off", process_group_name=None
    )
    assert calls == 16
    assert [kind for kind, _ in events].count("memory") == 1
    # a resident batch keeps its outputs and never flushes inside
    assert events[-1] == ("capture", (16, True, benchmarking._no_cache_clear))


@pytest.mark.cpu_only
def test_a_searchs_batch_holds_the_kernel_time_it_asks_for(monkeypatch) -> None:
    """A search that ranks the configs of one short kernel by graph replays
    in its own process asks for batches of ``SEARCH_REPLAY_BATCH_US`` of
    kernel time (``replay_batch_us``). The launch-floor rule folds two calls
    of a 35 us kernel, whose samples read in steps of 6% of it, and none of
    a kernel above the floor; the search's batch holds 30 and 6 calls there,
    read in steps under half a percent, and a kernel longer than the batch
    is a batch of one call beside its flush graph (no graph launch in its
    reading, as in the longer batches). The calls are counted from the
    kernel's time: a
    single replay's estimate (45 us) less what a single replay adds (10 us),
    so the batch is the one the search's tie rule takes its step from
    (``replay_batch_tick``). Without the argument the batches are as
    before."""
    assert benchmarking._fine_batch_calls(35.0, 1024.0) == 30
    assert benchmarking._fine_batch_calls(600.0, 1024.0) == 2
    assert benchmarking._fine_batch_calls(1024.0, 1024.0) == 1
    assert benchmarking._fine_batch_calls(5000.0, 1024.0) == 1
    assert (
        benchmarking._fine_batch_calls(2.0, 1024.0)
        == benchmarking._FINE_BATCH_MAX_CALLS
    )
    assert benchmarking._fine_batch_calls(math.inf, 1024.0) == 1
    assert benchmarking._fine_batch_calls(0.0, 1024.0) == 1
    # a sample is two event readings over the kernel time of its batch (in
    # CUDA event ticks: HIP's are 40 ns, ``event_tick_us``)
    tick = benchmarking.CUDA_EVENT_TICK_US
    monkeypatch.setattr(benchmarking, "event_tick_us", lambda: tick)
    assert benchmarking.replay_batch_tick(0.035) == pytest.approx(
        2 * tick / (30 * 35.0)
    )
    assert benchmarking.replay_batch_tick(0.035) < 0.004
    assert 2 * tick / (2 * 35.0) > 0.05  # the two-call batch
    assert benchmarking.replay_batch_tick(math.inf) == 0.0
    assert benchmarking.replay_batch_tick(0.0) == 0.0

    estimate = [45.0]  # one flushed replay of a 35 us kernel, graph launch included
    monkeypatch.setattr(
        benchmarking,
        "_single_replay_estimate_us",
        lambda replay, clear_cache, di, samples=3: estimate[0],
    )
    floors: list[object] = []

    def floor(clear_cache: object, di: object) -> float:
        floors.append(clear_cache)
        return 10.0

    monkeypatch.setattr(benchmarking, "_replay_launch_floor_us", floor)
    monkeypatch.setattr(
        benchmarking,
        "_batched_flushed_replays",
        lambda fns, clear_cache, calls, keep_outputs=False: (
            [("batch", calls)] * len(fns),
            ("flush", calls),
        ),
    )
    fn = object()

    def clear() -> None:
        pass

    def calls(mode: str = "call", **kwargs: object) -> int:
        batch, replays, flush = benchmarking._build_batched_replays(
            [fn], [fn], clear, None, mode=mode, process_group_name=None, **kwargs
        )
        # a search's batch in the per-call regime is captured at any count
        batched = batch > 1 or (bool(kwargs) and mode == "call")
        assert replays == ([("batch", batch)] if batched else [fn])
        assert flush == (("flush", batch) if batched and mode == "call" else None)
        return batch

    search = {"replay_batch_us": benchmarking.SEARCH_REPLAY_BATCH_US}
    assert (calls(), calls(**search)) == (2, 30)
    # (the batch the tie rule assumes for a 35 us kernel)
    assert benchmarking._fine_batch_calls(35.0, 1024.0) == 30
    estimate[0] = 200.0
    assert (calls(), calls(**search)) == (1, 6)
    estimate[0] = 2000.0
    assert (calls(), calls(**search)) == (1, 1)
    # (without a per-call flush the single replay is the batch of one call)
    assert calls("off", **search) == 1
    # the launch-floor rule still sizes a kernel far below the floor, and a
    # kernel that a single replay cannot tell from its launch gets the
    # largest batch
    estimate[0] = 0.5
    assert calls() == benchmarking._BATCHED_REPLAY_MAX_CALLS
    assert calls(**search) == benchmarking._FINE_BATCH_MAX_CALLS
    estimate[0] = 10.0
    assert calls(**search) == benchmarking._FINE_BATCH_MAX_CALLS
    # only a search's batch reads the floor, behind the timer's own flush
    assert floors == [clear] * 6


@pytest.mark.cpu_only
def test_timers_hand_the_searchs_batch_to_their_graph_replays(monkeypatch) -> None:
    """``do_bench`` and ``interleaved_bench`` pass ``replay_batch_us`` to the
    builder of their batched replays; a call timed with CUDA events builds
    none."""
    runtime = pytest.importorskip("triton.runtime")

    class Event:
        def __init__(self, enable_timing: bool) -> None:
            assert enable_timing

        def record(self) -> None:
            pass

        def elapsed_time(self, other: Event) -> float:
            return 2.0

    interface = SimpleNamespace(Event=Event, synchronize=lambda: None)
    driver = SimpleNamespace(
        get_device_interface=lambda: interface,
        get_empty_cache_for_benchmark=lambda: "buffer",
        clear_cache=lambda buffer: None,
    )
    monkeypatch.setattr(runtime.driver, "_active", driver)
    released: list[object] = []
    monkeypatch.setattr(benchmarking, "_release_l2_pins", released.append)
    # (the stand-in flush buffer is a name: a window's release reads the
    # buffer that stands beside it, ``_release_window_l2_pins``)
    monkeypatch.setattr(
        benchmarking, "_window_release_buffer", lambda buffer: f"beside the {buffer}"
    )
    asked: list[float | None] = []

    def build(
        fns, benchmark_functions, clear_cache, di, *, mode, process_group_name, **kwargs
    ):
        asked.append(kwargs["replay_batch_us"])
        return 1, list(benchmark_functions), None

    monkeypatch.setattr(benchmarking, "_build_batched_replays", build)
    monkeypatch.setattr(
        benchmarking,
        "_maybe_cudagraph_replay",
        lambda fn, default_enabled=False, replay_launches=False, process_group_name=None: (
            (lambda: fn()) if default_enabled else fn
        ),
    )

    def bench(**kwargs: object) -> None:
        benchmarking.do_bench(
            lambda: None,
            fixed_repetitions=2,
            pre_warmed=True,
            return_mode="median",
            **kwargs,
        )

    bench(default_cudagraph=True, replay_batch_us=1024.0)
    # (the search's batch starts on arguments no earlier window left pinned,
    # behind a sweep of a buffer that the batch's flushes do not write)
    assert released == ["beside the buffer"]
    bench(default_cudagraph=True)
    assert asked == [1024.0, None]
    bench(replay_batch_us=1024.0)  # timed with events: no replays to batch
    assert asked == [1024.0, None]
    assert released == ["beside the buffer"]
    # (a window that is asked to release, a finalist's on shared arguments,
    # has done so once when its batch starts)
    bench(
        default_cudagraph=True,
        replay_batch_us=1024.0,
        release_l2_pins=True,
        l2_flush_mode="call",
    )
    assert asked == [1024.0, None, 1024.0]
    assert released == ["beside the buffer"] * 2
    asked.clear()
    fns = [lambda: None, lambda: None]
    benchmarking.interleaved_bench(
        fns, repeat=3, default_cudagraph=True, replay_batch_us=1024.0
    )
    benchmarking.interleaved_bench(fns, repeat=3, default_cudagraph=True)
    benchmarking.interleaved_bench(fns, repeat=3, replay_batch_us=1024.0)
    assert asked == [1024.0, None]


@pytest.mark.cpu_only
def test_an_interleaved_pass_names_a_required_capture_only_where_asked(
    monkeypatch,
) -> None:
    """``interleaved_bench`` hands ``require_cudagraph`` to the capture of
    every function (``_maybe_cudagraph_replay``'s ``required``) and names
    nothing of it where the caller did not ask, so a capture is called as it
    was by every other pass."""
    runtime = pytest.importorskip("triton.runtime")

    class Event:
        def __init__(self, enable_timing: bool) -> None:
            assert enable_timing

        def record(self) -> None:
            pass

        def elapsed_time(self, other: Event) -> float:
            return 2.0

    interface = SimpleNamespace(Event=Event, synchronize=lambda: None)
    driver = SimpleNamespace(
        get_device_interface=lambda: interface,
        get_empty_cache_for_benchmark=lambda: "buffer",
        clear_cache=lambda buffer: None,
    )
    monkeypatch.setattr(runtime.driver, "_active", driver)
    asked: list[dict[str, object]] = []

    def capture(fn: Callable[[], object], **kwargs: object) -> Callable[[], object]:
        asked.append(kwargs)
        return fn

    monkeypatch.setattr(benchmarking, "_maybe_cudagraph_replay", capture)
    fns = [lambda: None, lambda: None]
    # (every capture is told the pass's process group, whose ranks agree on
    # it; none here)
    assert benchmarking.interleaved_bench(fns, repeat=3) == [2.0, 2.0]
    assert asked == [{"default_enabled": False, "process_group_name": None}] * 2
    asked.clear()
    benchmarking.interleaved_bench(fns, repeat=3, default_cudagraph=True)
    assert asked == [{"default_enabled": True, "process_group_name": None}] * 2
    asked.clear()
    benchmarking.interleaved_bench(fns, repeat=3, require_cudagraph=True)
    assert (
        asked
        == [{"default_enabled": False, "process_group_name": None, "required": True}]
        * 2
    )


@pytest.mark.cpu_only
def test_an_interleaved_pass_keeps_its_budget_in_batches_of_flushed_calls(
    monkeypatch,
) -> None:
    """``max_total_ms`` is a pass's budget, measured in sweeps of one flushed
    call per function. Where a sample is a batch of flushed calls (the
    per-call regime of a timer that reads graph replays), the twenty samples
    the timer keeps for its median are twenty batches of flushed calls per
    function: 6.3 s against a budget of 1 s for five functions whose flushed
    call takes 2 ms. The batches that fit the budget are timed.
    Timed on a device that is not there: a clock that every flush and every
    call moves forward, with a flush of 2 ms (a GB300's takes 0.04 ms; a
    search's sweep is that slow by the slow configs of its population)."""
    runtime = pytest.importorskip("triton.runtime")
    clock = [0.0]  # milliseconds
    count = {"batch": 0, "flush_graph": 0}
    flush_ms, call_ms, calls = 2.0, 0.04, 26

    class Event:
        def __init__(self, enable_timing: bool) -> None:
            self.at = math.nan

        def record(self) -> None:
            self.at = clock[0]

        def elapsed_time(self, other: Event) -> float:
            return other.at - self.at

    def flush(buffer: object) -> None:
        clock[0] += flush_ms

    def call() -> None:
        clock[0] += call_ms

    def batch() -> None:
        count["batch"] += 1
        clock[0] += calls * (flush_ms + call_ms)

    def flush_graph() -> None:
        count["flush_graph"] += 1
        clock[0] += calls * flush_ms

    interface = SimpleNamespace(Event=Event, synchronize=lambda: None)
    driver = SimpleNamespace(
        get_device_interface=lambda: interface,
        get_empty_cache_for_benchmark=lambda: "buffer",
        clear_cache=flush,
    )
    monkeypatch.setattr(runtime.driver, "_active", driver)
    # (the budget is measured with the host's clock)
    monkeypatch.setattr(
        benchmarking, "time", SimpleNamespace(perf_counter=lambda: clock[0] / 1000.0)
    )
    monkeypatch.setattr(benchmarking, "synchronize_device", lambda: None)
    monkeypatch.setattr(
        benchmarking,
        "_maybe_cudagraph_replay",
        lambda fn, default_enabled=False, replay_launches=False, process_group_name=None: (
            lambda: fn()
        ),
    )
    built_at = [0.0]

    def build(fns, replays, clear_cache, di, *, mode, **kwargs):
        built_at[0] = clock[0]
        # (only the per-call regime flushes inside its batches)
        return calls, [batch] * len(fns), flush_graph if mode == "call" else None

    monkeypatch.setattr(benchmarking, "_build_batched_replays", build)
    fns = [call] * 5

    def timed(regime: str, **kwargs: float) -> tuple[list[float], int, int, float]:
        count.update(batch=0, flush_graph=0)
        readings = benchmarking.interleaved_bench(
            fns,
            repeat=2500,
            default_cudagraph=True,
            l2_flush_mode=regime,
            replay_batch_us=1024.0,
            **kwargs,
        )
        return readings, count["batch"], count["flush_graph"], clock[0] - built_at[0]

    # A budget of 200 ms per function is 98 flushed calls each (a sweep is
    # five flushes and five calls, 10.2 ms). One iteration is five batches
    # and the flush-only graph, 156 flushes: three of them fit.
    readings, batches, flush_graphs, took_ms = timed("call", max_total_ms=1000.0)
    assert readings == pytest.approx([call_ms] * 5)
    assert (batches, flush_graphs) == (3 * 5, 3)
    assert took_ms <= 1000.0
    # A budget smaller than one batch still times one.
    readings, batches, flush_graphs, took_ms = timed("call", max_total_ms=100.0)
    assert readings == pytest.approx([call_ms] * 5)
    assert (batches, flush_graphs) == (5, 1)
    # Without a budget the samples are as before: as many calls as asked for.
    _, batches, flush_graphs, _ = timed("call")
    assert (batches, flush_graphs) == (97 * 5, 97)
    # A batch that holds no flush costs no more than its calls: as before.
    _, batches, flush_graphs, _ = timed("off", max_total_ms=1000.0)
    assert (batches, flush_graphs) == (97 * 5, 0)
    # A batch of one call (a kernel longer than the batch) has its flush
    # graph as well, which the sweep that sized the budget did not hold: a
    # single function whose call takes what a flush takes would run half as
    # long again as its budget. A budget of 1 s is 250 flushed calls of 4 ms;
    # one iteration is the batch and the flush graph, and 125 of them fit.
    calls, call_ms, fns = 1, 2.0, [call]
    readings, batches, flush_graphs, took_ms = timed("call", max_total_ms=1000.0)
    assert readings == pytest.approx([call_ms])
    assert (batches, flush_graphs) == (125, 125)
    assert took_ms <= 1000.0
    # (without a budget: as many calls as asked for)
    _, batches, flush_graphs, _ = timed("call")
    assert (batches, flush_graphs) == (2500, 2500)
    # A budget short of three sweeps: a pass of single calls takes three
    # samples under any budget, and the batches are not sized from those.
    # Two functions of 2 ms under a budget of 10 ms: a sweep is 8 ms, and
    # one iteration (two batches and the flush graph, 10 ms) is what fits.
    # Sized from three sweeps, two iterations ran: 20 ms.
    fns = [call] * 2
    readings, batches, flush_graphs, took_ms = timed("call", max_total_ms=10.0)
    assert readings == pytest.approx([call_ms] * 2)
    assert (batches, flush_graphs) == (2, 1)
    assert took_ms <= 10.0


@pytest.mark.cpu_only
def test_a_searchs_re_timing_reads_batched_replays_or_nothing(
    monkeypatch, caplog
) -> None:
    """A search that reads its candidates from batched graph replays compares
    a re-timing's readings with them (``replay_batch_us``). A function whose
    launch cannot be captured is left out of the pass, which batches the
    others, and has no reading there (``inf``); so has every function when
    the batch cannot be captured. Before, one such function put all of them
    on single calls: replays with their graph launch, and CUDA events for
    the one. Without the argument a pass is as before."""
    runtime = pytest.importorskip("triton.runtime")
    clock = [0.0]

    class Event:
        def __init__(self, enable_timing: bool) -> None:
            self.at = math.nan

        def record(self) -> None:
            self.at = clock[0]

        def elapsed_time(self, other: Event) -> float:
            return other.at - self.at

    def flush(buffer: object) -> None:
        clock[0] += 2.0

    interface = SimpleNamespace(Event=Event, synchronize=lambda: None)
    driver = SimpleNamespace(
        get_device_interface=lambda: interface,
        get_empty_cache_for_benchmark=lambda: "buffer",
        clear_cache=flush,
    )
    monkeypatch.setattr(runtime.driver, "_active", driver)
    calls = 4

    def kernel(ms: float) -> Callable[[], None]:
        def call() -> None:
            clock[0] += ms

        return call

    fns = [kernel(0.03), kernel(0.05), kernel(0.07)]
    captured = {id(fns[0]), id(fns[2])}
    replays = {id(fn): (lambda fn=fn: fn()) for fn in fns}
    monkeypatch.setattr(
        benchmarking,
        "_maybe_cudagraph_replay",
        lambda fn, default_enabled=False, replay_launches=False, process_group_name=None: (
            replays[id(fn)] if id(fn) in captured else fn
        ),
    )
    built: list[list[object]] = []
    fail = [False]

    def build(batched_fns, singles, clear_cache, di, *, mode, **kwargs):
        built.append(list(batched_fns))
        assert singles == [replays[id(fn)] for fn in batched_fns]
        if fail[0]:
            raise benchmarking.BatchedReplayUnavailable(calls)

        def batch_of(fn: Callable[[], None]) -> Callable[[], None]:
            def batch() -> None:
                for _ in range(calls):
                    flush("buffer")
                    fn()

            return batch

        def flush_graph() -> None:
            for _ in range(calls):
                flush("buffer")

        return calls, [batch_of(fn) for fn in batched_fns], flush_graph

    monkeypatch.setattr(benchmarking, "_build_batched_replays", build)
    search = {"default_cudagraph": True, "replay_batch_us": 1024.0}
    readings = benchmarking.interleaved_bench(fns, repeat=3, **search)
    assert built == [[fns[0], fns[2]]]
    assert readings == [pytest.approx(0.03), math.inf, pytest.approx(0.07)]
    # the batch cannot be captured: no function has a reading of this pass
    fail[0] = True
    with caplog.at_level(logging.WARNING, logger=benchmarking._log.name):
        readings = benchmarking.interleaved_bench(fns, repeat=3, **search)
    assert readings == [math.inf] * 3
    assert "No reading of the 2 functions of this pass" in caplog.text
    # no launch can be captured: nothing is built, nothing is read
    fail[0] = False
    built.clear()
    captured.clear()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=benchmarking._log.name):
        readings = benchmarking.interleaved_bench(fns, repeat=3, **search)
    assert readings == [math.inf] * 3
    assert built == []
    assert "none of them is read from a CUDA graph replay" in caplog.text
    # Without the search's argument one function without a replay keeps the
    # pass on single calls, each timed behind a flush, as before.
    captured.update({id(fns[0]), id(fns[2])})
    readings = benchmarking.interleaved_bench(fns, repeat=3, default_cudagraph=True)
    assert built == []
    assert readings == pytest.approx([0.03, 0.05, 0.07])


@pytest.mark.cpu_only
def test_a_window_reads_a_batched_replay_or_nothing_when_asked(
    monkeypatch, caplog
) -> None:
    """A window of ``do_bench`` whose reading a search compares with others
    taken from its batches (a re-timing, a final-selection window) asks for
    such a batch or no reading (``replay_batch_only``): ``inf`` where the
    launch is not captured, and where the batch is not. A batch of one call
    (a kernel longer than the batch) is read like one of several, less its
    flush graph. Without the argument the window is read as a candidate's
    first reading is: with CUDA events, or from single flushed replays, each
    with its graph launch."""
    runtime = pytest.importorskip("triton.runtime")
    clock = [0.0]

    class Event:
        def __init__(self, enable_timing: bool) -> None:
            self.at = math.nan

        def record(self) -> None:
            self.at = clock[0]

        def elapsed_time(self, other: Event) -> float:
            return other.at - self.at

    def flush(buffer: object) -> None:
        clock[0] += 2.0

    interface = SimpleNamespace(Event=Event, synchronize=lambda: None)
    driver = SimpleNamespace(
        get_device_interface=lambda: interface,
        get_empty_cache_for_benchmark=lambda: "buffer",
        clear_cache=flush,
    )
    monkeypatch.setattr(runtime.driver, "_active", driver)
    monkeypatch.setattr(benchmarking, "_release_l2_pins", lambda buffer: None)
    # (the stand-in flush buffer is a name: a window's release reads it)
    monkeypatch.setattr(benchmarking, "_window_release_buffer", lambda buffer: buffer)
    kernel_ms, graph_launch_ms, calls = 0.03, 0.005, [4]
    timed = [0]

    def call() -> None:
        timed[0] += 1
        clock[0] += kernel_ms

    def replay() -> None:
        clock[0] += graph_launch_ms
        call()

    captured = [True]
    monkeypatch.setattr(
        benchmarking,
        "_maybe_cudagraph_replay",
        lambda fn, default_enabled=False, replay_launches=False, process_group_name=None: (
            replay if captured[0] and default_enabled else fn
        ),
    )
    fail = [False]

    def build(fns, singles, clear_cache, di, *, mode, **kwargs):
        assert singles == [replay]
        count = calls[0]
        if fail[0]:
            raise benchmarking.BatchedReplayUnavailable(count)
        if mode == "off" and count == 1:
            return count, singles, None

        def batch() -> None:
            clock[0] += graph_launch_ms
            for _ in range(count):
                flush("buffer")
                call()

        def flush_graph() -> None:
            clock[0] += graph_launch_ms
            for _ in range(count):
                flush("buffer")

        return count, [batch], flush_graph

    monkeypatch.setattr(benchmarking, "_build_batched_replays", build)

    def window(**kwargs: object) -> float:
        reading = benchmarking.do_bench(
            call,
            fixed_repetitions=4,
            pre_warmed=True,
            return_mode="median",
            default_cudagraph=True,
            replay_batch_us=1024.0,
            **kwargs,  # pyrefly: ignore[bad-argument-type]
        )
        assert isinstance(reading, float)
        return reading

    # the batch: the kernel alone, with or without the argument
    assert window() == pytest.approx(kernel_ms)
    assert window(replay_batch_only=True) == pytest.approx(kernel_ms)
    # A batch of one call and its flush graph: the kernel alone as well,
    # where a single replay would read it with its graph launch.
    calls[0] = 1
    assert window(replay_batch_only=True) == pytest.approx(kernel_ms)
    calls[0] = 4
    # The batch cannot be captured: single replays read the kernel with a
    # graph launch, and a caller that compares the reading takes none.
    fail[0] = True
    with caplog.at_level(logging.WARNING, logger=benchmarking._log.name):
        assert window() == pytest.approx(kernel_ms + graph_launch_ms)
    assert "Timing single flushed replays instead" in caplog.text
    assert window(replay_batch_only=True) == math.inf
    # The launch cannot be captured: CUDA events time the call itself (on a
    # device, with its launch's time on the host); no reading when asked,
    # and nothing is timed for it.
    fail[0] = False
    captured[0] = False
    assert window() == pytest.approx(kernel_ms)
    before = timed[0]
    assert window(replay_batch_only=True) == math.inf
    assert timed[0] == before
    # (the argument belongs to a search's batch: without one it asks nothing)
    assert benchmarking.do_bench(
        call,
        fixed_repetitions=4,
        pre_warmed=True,
        return_mode="median",
        replay_batch_only=True,
    ) == pytest.approx(kernel_ms)
    # A first flushed replay that outlasts the windows (the long-kernel
    # probe of a candidate's timer) is the reading of a candidate, with its
    # flush and its graph launch. A caller that compares the reading gets the
    # batch of that one call instead: the kernel alone.
    captured[0] = True
    kernel_ms, calls[0] = 80.0, 1

    def probed(**kwargs: object) -> float:
        reading = benchmarking.do_bench(
            call,
            warmup=1,
            rep=50,
            probe_long_kernel=True,
            pre_warmed=True,
            return_mode="median",
            default_cudagraph=True,
            replay_batch_us=1024.0,
            **kwargs,  # pyrefly: ignore[bad-argument-type]
        )
        assert isinstance(reading, float)
        return reading

    assert probed() == pytest.approx(2.0 + graph_launch_ms + kernel_ms)
    assert probed(replay_batch_only=True) == pytest.approx(kernel_ms)

    monkeypatch.setenv("HELION_AUTOTUNE_L2_FLUSH", "off")
    # The unflushed graph is already a complete timing window. Keep its
    # single launch and do not run it again to size a batch.
    before = timed[0]
    assert probed(replay_batch_only=True) == pytest.approx(kernel_ms + graph_launch_ms)
    assert timed[0] == before + 2  # The fresh graph's warmup and the long sample.
    kernel_ms = 2.0
    assert window(replay_batch_only=True) == pytest.approx(kernel_ms + graph_launch_ms)
    kernel_ms = 0.03
    # Without a requested batch duration even an explicitly captured
    # single replay keeps its ordinary behavior.
    reading = benchmarking.do_bench(
        call,
        fixed_repetitions=4,
        pre_warmed=True,
        return_mode="median",
        default_cudagraph=True,
        replay_batch_only=True,
    )
    assert isinstance(reading, float) and math.isfinite(reading)

    def output_oom(*args, **kwargs):
        raise torch.OutOfMemoryError("second live output")

    monkeypatch.setattr(benchmarking, "_build_batched_replays", output_oom)
    assert window(replay_batch_only=True) == math.inf
    with pytest.raises(torch.OutOfMemoryError, match="second live output"):
        window()
    with pytest.raises(torch.OutOfMemoryError, match="second live output"):
        benchmarking.do_bench(
            call,
            fixed_repetitions=4,
            pre_warmed=True,
            default_cudagraph=True,
            replay_batch_only=True,
        )


@pytest.mark.cpu_only
def test_resident_batch_of_one_distinguishes_kernel_time_from_memory_limit(monkeypatch):
    micros = [2000.0]
    fn = Mock()
    replay = Mock()
    monkeypatch.setattr(
        benchmarking, "_single_replay_estimate_us", lambda *args: micros[0]
    )
    monkeypatch.setattr(benchmarking, "_replay_launch_floor_us", lambda *args: 1.0)
    monkeypatch.setattr(
        benchmarking,
        "_back_to_back_batch_calls",
        lambda fns, clear_cache, di, calls, *, mode, **group: calls,
    )
    memory_cap = Mock(return_value=1)
    monkeypatch.setattr(benchmarking, "_batch_memory_calls", memory_cap)

    def size(strict):
        return benchmarking._build_batched_replays(
            [fn],
            [replay],
            fn,
            None,
            mode="off",
            process_group_name=None,
            replay_batch_us=1024.0,
            replay_batch_only=strict,
        )

    assert size(True) == (1, [replay], None)
    memory_cap.assert_not_called()
    micros[0] = 20.0
    with pytest.raises(benchmarking.BatchedReplayUnavailable):
        size(True)
    memory_cap.assert_called_once()
    assert size(False) == (1, [replay], None)


@pytest.mark.cpu_only
def test_an_interleaved_pass_agrees_its_budget_across_ranks(monkeypatch) -> None:
    """Each rank of a process group measures the sweep that sizes a budgeted
    pass on its own clock. The ranks take rank 0's count before anything
    runs that many times, so they launch alike: the repeats of a pass of
    single calls, and the batches that fit the budget where a sample is a
    batch of flushed calls."""
    runtime = pytest.importorskip("triton.runtime")

    class Event:
        def __init__(self, enable_timing: bool) -> None:
            pass

        def record(self) -> None:
            pass

        def elapsed_time(self, other: Event) -> float:
            return 2.0

    interface = SimpleNamespace(Event=Event, synchronize=lambda: None)
    driver = SimpleNamespace(
        get_device_interface=lambda: interface,
        get_empty_cache_for_benchmark=lambda: "buffer",
        clear_cache=lambda buffer: None,
    )
    monkeypatch.setattr(runtime.driver, "_active", driver)
    # this rank's sweep fits 48.5 times, rank 0's 36.25 times
    monkeypatch.setattr(
        benchmarking, "_interleaved_budget_sweeps", lambda fns, clear_cache, ms: 48.5
    )
    synced: list[tuple[object, str | None]] = []

    def rank_zero(obj: object, process_group_name: str | None = None) -> object:
        synced.append((obj, process_group_name))
        return 36.25 if obj == 48.5 else obj

    monkeypatch.setattr(benchmarking, "sync_object", rank_zero)
    ran = {"call": 0, "batch": 0}

    def call() -> None:
        ran["call"] += 1

    def batch() -> None:
        ran["batch"] += 1

    def build(fns, singles, clear_cache, di, *, mode, process_group_name, **kwargs):
        assert process_group_name == "pg"
        return 8, [batch] * len(fns), lambda: None

    monkeypatch.setattr(benchmarking, "_build_batched_replays", build)
    monkeypatch.setattr(
        benchmarking,
        "_maybe_cudagraph_replay",
        lambda fn, default_enabled=False, replay_launches=False, process_group_name=None: (
            (lambda: fn()) if default_enabled else fn
        ),
    )

    def timed(**kwargs: object) -> None:
        ran.update(call=0, batch=0)
        benchmarking.interleaved_bench(
            [call],
            repeat=1000,
            max_total_ms=500.0,
            process_group_name="pg",
            **kwargs,  # pyrefly: ignore[bad-argument-type]
        )

    # single calls: the warm-up call and rank 0's 36 repeats
    timed()
    assert synced == [(48.5, "pg")]
    assert ran == {"call": 1 + 36, "batch": 0}
    # Batches of eight flushed calls: two of them and their flush graphs
    # fit rank 0's 36.25 sweeps (this rank's 48.5 would fit three).
    timed(default_cudagraph=True)
    assert ran["batch"] == 2
    # without a budget nothing is measured and nothing agreed
    synced.clear()
    ran.update(call=0, batch=0)
    benchmarking.interleaved_bench([call], repeat=7, process_group_name="pg")
    assert synced == []
    assert ran == {"call": 1 + 7, "batch": 0}


@pytest.mark.cpu_only
def test_a_launch_floor_that_cannot_be_captured_is_no_floor(monkeypatch) -> None:
    """The floor that a search's batch takes off its estimate is read from a
    graph of one trivial launch, captured once per device. Where that
    capture fails (here: out of memory) the batch is counted from the
    estimate as it is, 23 calls of a kernel that a single replay reads at
    45 us where the floor of 10 us gives 30, and nothing is raised into the
    pass that asked: the failure is the calibration's."""
    estimate = 45.0
    monkeypatch.setattr(
        benchmarking,
        "_single_replay_estimate_us",
        lambda replay, clear_cache, di, samples=3: (
            10.0 if replay == "floor" else estimate
        ),
    )
    monkeypatch.setattr(
        benchmarking,
        "_batched_flushed_replays",
        lambda fns, clear_cache, calls, keep_outputs=False: (
            [("batch", calls)] * len(fns),
            ("flush", calls),
        ),
    )
    monkeypatch.setattr(benchmarking, "_launch_floor_replays", {})
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch, "ones", lambda *args, **kwargs: torch.zeros(8))
    captures: list[object] = []

    def capture(fn: object) -> object:
        captures.append(fn)
        if len(captures) == 1:
            raise torch.OutOfMemoryError("no room for another graph")
        return "floor"

    monkeypatch.setattr(benchmarking, "_make_cudagraph_replay", capture)
    fn = object()

    def calls() -> int:
        batch, _replays, _flush = benchmarking._build_batched_replays(
            [fn],
            [fn],
            lambda: None,
            None,
            mode="call",
            process_group_name=None,
            replay_batch_us=benchmarking.SEARCH_REPLAY_BATCH_US,
        )
        return batch

    assert calls() == 23
    assert benchmarking._launch_floor_replays == {}
    # the next batch asks again, and a capture that works is kept
    assert calls() == 30
    assert benchmarking._launch_floor_replays == {0: "floor"}
    assert calls() == 30
    assert len(captures) == 2


@pytest.mark.cpu_only
def test_a_launch_floor_whose_capture_fails_leaves_the_callers_stream_current(
    monkeypatch,
) -> None:
    """The floor's capture puts no stream back itself: its warm-up runs
    under ``torch.cuda.stream`` and its graph under ``cute_cuda_graph``,
    which leaves the caller's stream current when the capture raises. Read
    through the real capture over a CPU shell of the streams: a capture
    whose begin fails, with the capture stream entered as torch enters it,
    is no floor, and the stream that is current afterwards is the
    caller's."""

    class Stream:
        def wait_stream(self, other: object) -> None:
            pass

    class Graph:
        pass

    callers, capturing = Stream(), Stream()
    current = [callers]

    @contextlib.contextmanager
    def entered(stream: Stream) -> Iterator[None]:
        current.append(stream)
        try:
            yield
        finally:
            current.pop()

    class TorchGraph:
        def __init__(self, graph: object, *, stream: Stream, **options: object) -> None:
            self.stream = stream

        def __enter__(self) -> None:
            # torch enters the capture stream ahead of the capture's begin
            # and skips the stream's exit when the begin raises
            current.append(self.stream)
            raise torch.OutOfMemoryError("no room for another graph")

        def __exit__(self, *exc_info: object) -> None:
            current.pop()

    monkeypatch.setattr(benchmarking, "_launch_floor_replays", {})
    monkeypatch.setattr(benchmarking, "steady_graph_dispatch", lambda: None)
    monkeypatch.setattr(benchmarking, "_capture_stream", lambda: capturing)
    monkeypatch.setattr(launch_caches, "CuteCUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current[-1])
    monkeypatch.setattr(torch.cuda, "set_stream", current.append)
    monkeypatch.setattr(torch.cuda, "stream", entered)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "graph", TorchGraph)
    monkeypatch.setattr(torch, "ones", lambda *args, **kwargs: torch.zeros(8))
    assert benchmarking._replay_launch_floor_us(lambda: None, None) == 0.0
    assert current[-1] is callers
    assert capturing in current
    assert benchmarking._launch_floor_replays == {}


def test_failed_batch_captures_halve_loudly_then_fall_back(monkeypatch, caplog) -> None:
    events = _fake_builder_parts(monkeypatch, per_call_us=3.0, fail_above=40)
    fn = object()
    with caplog.at_level(logging.WARNING, logger=benchmarking._log.name):
        calls, replays, _flush = benchmarking._build_batched_replays(
            [fn],
            [fn],
            benchmarking._no_cache_clear,
            None,
            mode="replay",
            process_group_name=None,
        )
    assert calls == 32 and replays == [("batch", 32)]
    captures = [payload[0] for kind, payload in events if kind == "capture"]
    assert captures == [256, 128, 64, 32]
    assert [r.getMessage() for r in caplog.records] == [
        "Batched CUDA graph capture of 256 calls failed; retrying with 128",
        "Batched CUDA graph capture of 128 calls failed; retrying with 64",
        "Batched CUDA graph capture of 64 calls failed; retrying with 32",
    ]
    caplog.clear()
    events = _fake_builder_parts(monkeypatch, per_call_us=3.0, fail_above=1)
    single = object()
    with caplog.at_level(logging.WARNING, logger=benchmarking._log.name):
        calls, replays, flush = benchmarking._build_batched_replays(
            [fn],
            [single],
            benchmarking._no_cache_clear,
            None,
            mode="off",
            process_group_name=None,
        )
    assert (calls, replays, flush) == (1, [single], None)
    assert "timing single flushed replays instead" in caplog.records[-1].getMessage()
    # A search's batch is not halved: its readings step by what that batch
    # resolves, so the caller is told that there is none.
    caplog.clear()
    events = _fake_builder_parts(monkeypatch, per_call_us=3.0, fail_above=1)
    monkeypatch.setattr(benchmarking, "_replay_launch_floor_us", lambda *args: 8.0)
    with (
        caplog.at_level(logging.WARNING, logger=benchmarking._log.name),
        pytest.raises(benchmarking.BatchedReplayUnavailable),
    ):
        benchmarking._build_batched_replays(
            [fn],
            [single],
            benchmarking._no_cache_clear,
            None,
            mode="call",
            process_group_name=None,
            replay_batch_us=1024.0,
        )
    # (the fake probe sizes the batch at 16 calls)
    assert [payload[0] for kind, payload in events if kind == "capture"] == [16]
    assert [r.getMessage() for r in caplog.records] == [
        "Batched CUDA graph capture of 16 calls failed"
    ]


def test_batched_repetitions_follow_the_batch_time() -> None:
    # a 256-call batch of a 3 us kernel replays in ~0.8 ms: a 25+100 ms
    # window is 31 warm-up and 125 timed replays, not two and eight
    assert benchmarking._batched_repetitions(25, 100, 0.8) == (31, 125)
    assert benchmarking._batched_repetitions(1000, 500, 0.8) == (1250, 625)
    assert benchmarking._batched_repetitions(25, 100, 500.0) == (1, 1)
    assert benchmarking._batched_repetitions(25, 100, math.inf) == (1, 1)


def test_batched_replay_keeps_every_calls_outputs() -> None:
    """The batched graph holds one output per call (distinct buffers, as a
    real sequence of calls writes), not one buffer the pool hands to every
    call; the flush-only graph keeps nothing."""
    if DEVICE.type != "cuda":
        pytest.skip("requires CUDA")

    def fn() -> torch.Tensor:
        return torch.empty(1 << 20, dtype=torch.uint8, device=DEVICE)

    replay = benchmarking._make_batched_cudagraph_replay(
        fn, benchmarking._no_cache_clear, 4, keep_outputs=True
    )
    outputs = replay.outputs  # type: ignore[attr-defined]
    assert len(outputs) == 4
    assert len({t.data_ptr() for t in outputs}) == 4
    light = benchmarking._make_batched_cudagraph_replay(
        fn, benchmarking._no_cache_clear, 4
    )
    assert light.outputs == []  # type: ignore[attr-defined]
    # a batch that does not flush captures no flush-only graph
    batched = benchmarking._batched_flushed_replays(
        [fn], benchmarking._no_cache_clear, 4, keep_outputs=True
    )
    assert batched is not None and batched[1] is None


@pytest.mark.skipif(DEVICE.type != "cuda", reason="requires CUDA")
def test_batch_memory_guard_counts_what_a_call_keeps(monkeypatch) -> None:
    """The batch is capped so ``calls`` x one call's allocations stay within
    a quarter of the free device memory; a call that keeps nothing and a
    single call are not capped."""
    kept: list[torch.Tensor] = []

    def allocating() -> torch.Tensor:
        return torch.empty(16 << 20, dtype=torch.uint8, device=DEVICE)  # 16 MiB

    def in_place() -> None:
        kept.append(torch.empty(0, device=DEVICE))

    # 560 MiB free, of which the guard takes a quarter, 140 MiB.  A 16 MiB
    # output reads as 16 to 17 MiB: the caching allocator hands a request a
    # free block that it cached whole when no more than 1 MiB of it would be
    # left over, and which blocks it has cached depends on the tests that ran
    # before in the process.  140 MiB holds eight outputs of either size,
    # and its quarter, 35 MiB, two.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *args: (560 << 20, 1 << 31))
    assert benchmarking._batch_memory_calls([allocating], 256) == 8
    assert benchmarking._batch_memory_calls([allocating], 4) == 4
    assert benchmarking._batch_memory_calls([allocating], 1) == 1
    # an interleaved population holds every candidate's batch at once
    assert benchmarking._batch_memory_calls([allocating] * 4, 256) == 2
    # a call that keeps nothing is not capped
    assert benchmarking._batch_memory_calls([in_place], 256) == 256


@pytest.mark.cpu_only
def test_async_allocator_pauses_and_restores_automatic_gc(monkeypatch) -> None:
    """Unrelated automatic collections cannot change the CUDA async batch size."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "cudaMallocAsync")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (512, 1024))
    monkeypatch.setattr(benchmarking, "all_gather_object", lambda n, group: [n])

    def allocated():
        assert not gc.isenabled()
        return next(readings), 0

    monkeypatch.setattr(benchmarking, "_allocated_bytes", allocated)
    was_enabled = gc.isenabled()
    try:
        for enabled in (True, False):
            (gc.enable if enabled else gc.disable)()
            readings = iter((0, 16, 0))
            assert benchmarking._batch_memory_calls([lambda: None], 256) == 8
            assert gc.isenabled() == enabled
            with pytest.raises(ValueError, match="probe"):
                benchmarking._batch_memory_calls(
                    [Mock(side_effect=ValueError("probe"))], 256
                )
            assert gc.isenabled() == enabled
    finally:
        (gc.enable if was_enabled else gc.disable)()


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend", ["pluggable", "cudaMallocAsync"])
def test_unreliable_allocator_readings_cap_all_ranks(monkeypatch, backend) -> None:
    """A rank without a bound still runs every probe and agrees on a single replay."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: backend)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(benchmarking, "_gc_collections", Mock(side_effect=range(4)))
    # A collection frees more than the probe kept. cudaMallocAsync has
    # no cumulative allocation count to recover the true cost.
    stats = Mock(side_effect=[(32, 0), (16, 0)] * 2)
    monkeypatch.setattr(benchmarking, "_allocated_bytes", stats)
    gather = Mock(side_effect=lambda n, group: [n, 4])
    monkeypatch.setattr(benchmarking, "all_gather_object", gather)
    first, second = Mock(), Mock()

    assert benchmarking._batch_memory_calls([first, second], 256, "ranks") == 1
    first.assert_called_once_with()
    second.assert_called_once_with()
    gather.assert_called_once_with(1, "ranks")
    if backend == "pluggable":
        stats.assert_not_called()


@pytest.mark.skipif(DEVICE.type != "cuda", reason="requires CUDA")
def test_batch_memory_guard_reads_a_collected_call_by_what_it_allocated(
    monkeypatch,
) -> None:
    """A garbage collection between a call's readings does not read as the
    call keeping less: 32 MB of cyclic garbage, freed by a collection in a
    call that keeps 16 MB, would read as -16 MB and leave the batch
    uncapped. A call whose readings a collection falls between reads as all
    that it allocated, a temporary included, so its cap can only be smaller
    than the one of what it keeps; a call that no collection meets reads as
    what it keeps. With ``cudaMallocAsync`` a collection leaves no reliable
    count, so the timer can keep only a single call."""
    native = torch.cuda.get_allocator_backend() == "native"

    def leave_cyclic_garbage() -> None:
        cycle = SimpleNamespace()
        cycle.me = cycle
        cycle.tensor = torch.empty(32 << 20, dtype=torch.uint8, device=DEVICE)

    def collecting() -> torch.Tensor:
        gc.collect()  # the guard counts it as it counts an automatic one
        return torch.empty(16 << 20, dtype=torch.uint8, device=DEVICE)

    def with_a_temporary() -> torch.Tensor:
        temporary = torch.empty(16 << 20, dtype=torch.uint8, device=DEVICE)
        del temporary
        return torch.empty(16 << 20, dtype=torch.uint8, device=DEVICE)

    def collecting_with_a_temporary() -> torch.Tensor:
        gc.collect()
        return with_a_temporary()

    # A quarter of 560 MiB, 140 MiB, holds eight outputs whether one reads
    # as 16 or as 17 MiB (the caching allocator hands a request a cached
    # free block whole when no more than 1 MiB of it would be left over, by
    # what the tests before left cached), and four of twice that.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *args: (560 << 20, 1 << 31))
    was_enabled = gc.isenabled()
    gc.disable()  # only the calls' own collections free the garbage
    try:
        leave_cyclic_garbage()
        # The live increase alone is negative despite the returned 16 MiB.
        assert benchmarking._batch_memory_calls([collecting], 256) == (
            8 if native else 1
        )
        # 32 MB allocated in all against 16 MB kept
        assert benchmarking._batch_memory_calls([collecting_with_a_temporary], 256) == (
            4 if native else 1
        )
        # without a collection the reading is the live one
        assert benchmarking._batch_memory_calls([with_a_temporary], 256) == 8
    finally:
        gc.collect()  # no garbage of this test is left for a later one
        if was_enabled:
            gc.enable()


@pytest.mark.skipif(DEVICE.type != "cuda", reason="requires CUDA")
def test_batch_memory_guard_caps_every_rank_alike(monkeypatch) -> None:
    """Every rank answers the smallest of the ranks' caps: a rank with room for
    16 calls and one with room for 4 both answer 4."""

    def allocating() -> torch.Tensor:
        return torch.empty(16 << 20, dtype=torch.uint8, device=DEVICE)  # 16 MB

    # this rank fits sixteen 16 MB outputs in a quarter of 1 GB, the other 4
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *args: (1 << 30, 1 << 31))
    monkeypatch.setattr(benchmarking, "all_gather_object", lambda obj, group: [obj, 4])
    assert benchmarking._batch_memory_calls([allocating], 256, "ranks") == 4
    # this rank fits 4 in a quarter of 280 MiB, outputs of 16 to 17 MiB (as
    # the allocator's cached blocks have it), the other 16
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *args: (280 << 20, 1 << 31))
    monkeypatch.setattr(benchmarking, "all_gather_object", lambda obj, group: [16, obj])
    assert benchmarking._batch_memory_calls([allocating], 256, "ranks") == 4


@pytest.mark.cpu_only
def test_l2_flush_mode_literals(monkeypatch) -> None:
    assert benchmarking._l2_flush_mode() == "call"
    monkeypatch.setenv("HELION_AUTOTUNE_L2_FLUSH", "0")
    assert benchmarking._l2_flush_mode() == "off"
    monkeypatch.setenv("HELION_AUTOTUNE_L2_FLUSH", "1")
    assert benchmarking._l2_flush_mode() == "call"
    monkeypatch.setenv("HELION_AUTOTUNE_L2_FLUSH", "replay")
    assert benchmarking._l2_flush_mode() == "replay"
    monkeypatch.setenv("HELION_AUTOTUNE_L2_FLUSH", " Burst ")
    assert benchmarking._l2_flush_mode() == "replay"
    monkeypatch.setenv("HELION_AUTOTUNE_L2_FLUSH", "call")
    assert benchmarking._l2_flush_mode() == "call"
    # the kernel timer serves the final selection only
    monkeypatch.setenv("HELION_AUTOTUNE_L2_FLUSH", "kernel")
    assert benchmarking._l2_flush_mode() == "call"


@pytest.mark.cpu_only
def test_bursts_are_timed_in_the_replay_regime_on_graph_replays(monkeypatch) -> None:
    """A search times bursts of back-to-back calls in the ``replay`` regime,
    and only as graph replays: without the graph a call is flushed and timed
    alone there too. The ``off`` regime's batches, back to back without any
    flush, are not such bursts."""
    assert not benchmarking.times_replay_bursts()
    monkeypatch.setenv("HELION_AUTOTUNE_L2_FLUSH", "replay")
    assert not benchmarking.times_replay_bursts()
    monkeypatch.setenv("HELION_BENCHMARK_CUDAGRAPH", "1")
    assert benchmarking.times_replay_bursts()
    monkeypatch.setenv("HELION_AUTOTUNE_L2_FLUSH", "burst")
    assert benchmarking.times_replay_bursts()
    for regime in ("call", "kernel", "1", "0"):
        monkeypatch.setenv("HELION_AUTOTUNE_L2_FLUSH", regime)
        assert not benchmarking.times_replay_bursts()
    monkeypatch.delenv("HELION_AUTOTUNE_L2_FLUSH")
    assert not benchmarking.times_replay_bursts()


@pytest.mark.cpu_only
def test_final_selection_regime_follows_the_search_regime(monkeypatch) -> None:
    """The final selection keeps the per-call flush and replay regimes of
    the search, but a resident search (HELION_AUTOTUNE_L2_FLUSH=0) hands its
    finalists to the replay regime, where configs that tie L2-resident
    separate; HELION_AUTOTUNE_FINAL_L2_FLUSH pins the regime explicitly."""
    assert benchmarking.final_selection_l2_flush_mode() == "call"
    monkeypatch.setenv("HELION_AUTOTUNE_L2_FLUSH", "1")
    assert benchmarking.final_selection_l2_flush_mode() == "call"
    monkeypatch.setenv("HELION_AUTOTUNE_L2_FLUSH", "replay")
    assert benchmarking.final_selection_l2_flush_mode() == "replay"
    monkeypatch.setenv("HELION_AUTOTUNE_L2_FLUSH", "0")
    assert benchmarking.final_selection_l2_flush_mode() == "replay"
    monkeypatch.setenv("HELION_AUTOTUNE_FINAL_L2_FLUSH", "0")
    assert benchmarking.final_selection_l2_flush_mode() == "off"
    monkeypatch.setenv("HELION_AUTOTUNE_FINAL_L2_FLUSH", "1")
    assert benchmarking.final_selection_l2_flush_mode() == "call"
    monkeypatch.setenv("HELION_AUTOTUNE_FINAL_L2_FLUSH", "")
    assert benchmarking.final_selection_l2_flush_mode() == "replay"
    # the timers take the regime as an argument; the search regime is the default
    assert benchmarking._resolve_l2_flush_mode(None) == "off"
    assert benchmarking._resolve_l2_flush_mode("call") == "call"
    assert benchmarking._resolve_l2_flush_mode("kernel") == "kernel"
    with pytest.raises(ValueError, match="l2_flush_mode"):
        benchmarking._resolve_l2_flush_mode("flush")


@pytest.mark.cpu_only
def test_backend_default_replaces_only_the_default_search_regime(
    monkeypatch,
) -> None:
    """A backend's final-selection regime (CuTe: ``kernel``) replaces the
    default per-call flush only; an explicit search or final regime wins."""
    assert benchmarking.final_selection_l2_flush_mode("kernel") == "kernel"
    monkeypatch.setenv("HELION_AUTOTUNE_L2_FLUSH", "1")
    assert benchmarking.final_selection_l2_flush_mode("kernel") == "call"
    monkeypatch.setenv("HELION_AUTOTUNE_L2_FLUSH", "0")
    assert benchmarking.final_selection_l2_flush_mode("kernel") == "replay"
    monkeypatch.delenv("HELION_AUTOTUNE_L2_FLUSH")
    monkeypatch.setenv("HELION_AUTOTUNE_FINAL_L2_FLUSH", "call")
    assert benchmarking.final_selection_l2_flush_mode("kernel") == "call"
    monkeypatch.setenv("HELION_AUTOTUNE_FINAL_L2_FLUSH", "kernel")
    assert benchmarking.final_selection_l2_flush_mode() == "kernel"
    # a search variable naming the kernel timer reaches the final selection
    monkeypatch.delenv("HELION_AUTOTUNE_FINAL_L2_FLUSH")
    monkeypatch.setenv("HELION_AUTOTUNE_L2_FLUSH", "kernel")
    assert benchmarking.final_selection_l2_flush_mode() == "kernel"
    # a per-call flushed regime takes no second (cold) column; a warm one's
    # cold column takes the backend's timer
    assert benchmarking.final_selection_second_regime("kernel") is None
    assert benchmarking.final_selection_second_regime("replay") == "call"
    assert benchmarking.final_selection_second_regime("replay", "kernel") == "kernel"


class _TraceSplit(NamedTuple):
    """One trace split of the kernel timer: the window's kernel events, its
    call count, the flush's kernels per call and the samples the timer made
    of them (``None`` where the events did not split)."""

    events: list[benchmarking._TraceEvent]
    count: int
    per_flush: int
    samples: list[tuple[int, float]] | None


class _TracedWindows(list[int]):
    """The call counts of the trace splits of a test, with each split as
    the timer made it in ``splits``."""

    def __init__(self) -> None:
        super().__init__()
        self.splits: list[_TraceSplit] = []

    def clear(self) -> None:
        """Forget the splits so far, in both views."""
        super().clear()
        self.splits.clear()


@pytest.fixture
def traced_windows(monkeypatch) -> _TracedWindows:
    """The call counts of the traces split during a test: the kernel
    timer's tests assert that the trace path ran, not the CUDA-event
    fallback. ``splits`` holds each split's events, call count, flush
    kernels per call and samples. (A long-kernel probe traces one call of
    its own. The timer splits that trace, and it is counted here, where
    the call outlasts the windows and is the sample; a probe's trace that
    is not split is not counted.)"""
    windows = _TracedWindows()
    split = benchmarking._kernel_trace_samples

    def recorded(
        events: list[benchmarking._TraceEvent],
        count: int,
        per_flush: int,
        work_events: int = 0,
        alone_runs: int = 0,
    ) -> list[tuple[int, float]] | None:
        windows.append(count)
        samples = split(events, count, per_flush, work_events, alone_runs)
        windows.splits.append(_TraceSplit(list(events), count, per_flush, samples))
        return samples

    monkeypatch.setattr(benchmarking, "_kernel_trace_samples", recorded)
    return windows


@trace_test
def test_kernel_timer_reads_each_calls_trace_durations(traced_windows) -> None:
    """``kernel`` samples are per-call spans of the call's kernels (graph
    replayed, as the final selection times them); a call that launches the
    flush's own memset still splits at the markers. The samples are checked
    against the kernels of the window's own trace, not against durations
    read at another moment: other work on the device stretches a kernel."""
    a = torch.randn(512, 512, device=DEVICE)
    out = torch.empty_like(a)
    # int32, like Triton's flush buffer: the call's memset is the flush's own
    scratch = torch.empty(1 << 20, dtype=torch.int32, device=DEVICE)

    def call() -> None:
        scratch.zero_()
        torch.mm(a, a, out=out)

    samples = benchmarking.do_bench(
        call,
        return_mode="all",
        fixed_repetitions=7,
        default_cudagraph=True,
        l2_flush_mode="kernel",
    )
    assert isinstance(samples, list)
    assert len(samples) == 7
    assert traced_windows == [7]

    ((events, _count, per_flush, _samples),) = traced_windows.splits
    # the window is seven times [flush, marker, call] and nothing else. What
    # one call launches (its memset and its mm, at the least) is read from
    # the window, which replays a captured graph of the call: an eager call
    # counted beside it need not launch the same kernels
    assert per_flush >= 1
    per_call, rest = divmod(len(events), 7)
    assert rest == 0
    launched = per_call - per_flush - 1
    assert launched >= 2
    markers = [
        index
        for index, event in enumerate(events)
        if event.name == benchmarking._TRACE_MARKER
    ]
    assert markers == [
        per_flush + index * (per_flush + 1 + launched) for index in range(7)
    ]
    # each sample is the span of the kernels behind its marker: the call's
    # memset and mm, never the flush in front of the marker
    spans = []
    for marker in markers:
        kernels = events[marker + 1 : marker + 1 + launched]
        assert kernels[0].start >= events[marker].end
        spans.append((max(event.end for event in kernels) - kernels[0].start) / 1e6)
    assert samples == pytest.approx(spans)


@trace_test
def test_kernel_timer_sizes_windows_with_the_flush(traced_windows) -> None:
    """The flush runs before every warmup and timed call, so it sizes the
    windows with the call (a short call sized alone runs thousands of 256 MB
    flushes)."""
    a = torch.randn(64, 64, device=DEVICE)
    calls: list[None] = []

    def short_call() -> None:
        calls.append(None)
        torch.mm(a, a)

    benchmarking.do_bench(short_call, warmup=20, rep=20, l2_flush_mode="kernel")
    # a flush takes tens of microseconds: 40 ms hold about a thousand (sized
    # by the call alone, over ten thousand)
    assert len(calls) < 3000
    assert traced_windows


@trace_test
def test_kernel_timer_probes_a_long_call_once(traced_windows) -> None:
    """A call longer than both windows is one traced call, estimate and
    sample at once (``do_bench``'s long-kernel probe)."""
    spans: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

    def long_call() -> None:
        # Events around every call: the spin counts cycles of the GPU's
        # clock, which other processes' work on the GPU slows, so only the
        # traced call's own events time what the trace read.
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        torch.cuda._sleep(50_000_000)
        end.record()
        spans.append((start, end))

    reading = benchmarking.do_bench(
        long_call, warmup=1, rep=1, probe_long_kernel=True, l2_flush_mode="kernel"
    )
    # the setup call, then the traced probe
    assert len(spans) == 2
    assert traced_windows == [1]
    torch.cuda.synchronize()
    start, end = spans[-1]
    assert reading == pytest.approx(start.elapsed_time(end), rel=0.2)


@trace_test
def test_kernel_timer_resets_gradients_before_every_call(traced_windows) -> None:
    x = torch.ones(4, device=DEVICE, requires_grad=True)
    seen: list[bool] = []

    def backward_call() -> None:
        seen.append(x.grad is None)
        x.sum().backward()

    benchmarking.do_bench(
        backward_call,
        grad_to_none=[x],  # pyrefly: ignore[bad-argument-type]
        fixed_repetitions=3,
        l2_flush_mode="kernel",
    )
    assert seen[-3:] == [True, True, True]
    assert traced_windows == [3]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("first_flush_ns", "next_flush_ns", "expected_windows", "expected_ms"),
    [
        (8_000, 8_000, [20, 301], 0.007),
        (24_000, 8_000, [20, 146], 0.007),
        (65_000, 12_000, [20, 63, 238], 0.007),
    ],
    ids=["stable-period", "few-settle-second-window", "faster-second-window"],
)
def test_kernel_timer_resizes_a_window_whose_estimate_ran_long(
    monkeypatch,
    traced_windows,
    caplog,
    first_flush_ns: int,
    next_flush_ns: int,
    expected_windows: list[int],
    expected_ms: float,
) -> None:
    """Resize from the first trace's period. A second window that settles
    some calls, even fewer than half (few-settle-second-window: 12 of 64),
    is read as before and is the last. Even the longer second window can
    end before warmup if its calls arrive much faster; only then, with
    neither session having settled a call (where the timer read inf), does
    a third session, sized by the second's period, run."""
    trace = stand_in_trace(monkeypatch)
    # The estimate times five calls at 1 ms total; both first traces are
    # faster. No fixed retry size fits both cases: at 15 us/call it takes
    # over 130 calls to settle, whereas at 19 us/call 110 calls suffice.
    first_flush = trace.launch("flush", first_flush_ns)
    next_flush = trace.launch("flush", next_flush_ns)

    def flush() -> None:
        # Learning, estimation and the first window use first_flush; only
        # the retry sees a window already recorded.
        (next_flush if traced_windows else first_flush)()

    with caplog.at_level(logging.WARNING, logger=benchmarking.__name__):
        reading = benchmarking._do_bench_kernel_durations(
            trace.launch("candidate", 7_000),
            flush,
            trace.device,
            warmup=2,
            rep=2,
            quantiles=None,
            return_mode="median",
            fixed_repetitions=None,
        )
    # The estimate (0.2 ms per call) sizes the first window: 10 warmup and
    # 10 timed calls, all inside the 2 ms warmup. The first window's traced
    # period sizes the second: 15 us per call gives ceil(1.25 * 2 / 0.015) + 1
    # = 168 warmup and int(2 / 0.015) = 133 timed calls, 72 us gives 36 and 27,
    # which end inside the warmup at 19 us each; 19 us sizes the third at 133
    # and 105.
    assert traced_windows == expected_windows
    assert reading == pytest.approx(expected_ms)
    assert ("traced no settled call" in caplog.text) == math.isinf(expected_ms)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("held_call", "expected_windows", "expected_ms"),
    [(15, [20], 0.007), (16, [20, 27], 0.007)],
    ids=["five-settle", "four-settle"],
)
def test_kernel_timer_keeps_a_window_once_half_its_timed_calls_settle(
    monkeypatch,
    traced_windows,
    caplog,
    held_call: int,
    expected_windows: list[int],
    expected_ms: float,
) -> None:
    """The stable-period case above, with its first session held up once:
    the session's ``held_call``-th call runs 3 ms, holding up the calls after
    it as a host stall would on a device. Held before its last five calls,
    half of its 10 timed calls settle past the warmup, enough for the one
    window to time them. Held before its last four, too few settle: the
    second session, sized by a traced period the hold stretched to 0.17 ms
    per call (16 warmup and 11 timed calls, of 15 us each), ends inside the
    warmup and settles none, and the first session's four settled calls are
    the window's reading (no third session: the first one settled calls)."""
    trace = stand_in_trace(monkeypatch)
    calls = [0]

    def candidate() -> None:
        calls[0] += 1
        # the estimate's calls, then the first session's
        held = calls[0] == benchmarking._KERNEL_TIMER_ESTIMATE_CALLS + held_call
        trace.launch("candidate", 3_000_000 if held else 7_000)()

    with caplog.at_level(logging.WARNING, logger=benchmarking.__name__):
        reading = benchmarking._do_bench_kernel_durations(
            candidate,
            trace.launch("flush", 8_000),
            trace.device,
            warmup=2,
            rep=2,
            quantiles=None,
            return_mode="median",
            fixed_repetitions=None,
        )
    assert traced_windows == expected_windows
    assert reading == pytest.approx(expected_ms)
    assert ("traced no settled call" in caplog.text) == math.isinf(expected_ms)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("quantiles", "expected"),
    [([0.5], math.inf), ([0.2, 0.8], [math.inf, math.inf]), ([1.1], ValueError)],
    ids=["one", "two", "out-of-range"],
)
def test_an_unreadable_window_reads_inf_at_every_quantile(
    monkeypatch, quantiles: list[float], expected: object
) -> None:
    """A window whose trace does not split into its calls reads inf at every
    quantile it is asked for (Triton's interpolated quantile of the lone inf
    sample would be nan), in the shape ``_summarize_statistics`` returns, and
    an out-of-range quantile still raises as for a readable window."""
    trace = stand_in_trace(monkeypatch)
    monkeypatch.setattr(benchmarking, "_kernel_trace_samples", lambda *args: None)

    def read() -> object:
        return benchmarking._do_bench_kernel_durations(
            trace.launch("candidate", 7_000),
            trace.launch("flush", 8_000),
            trace.device,
            warmup=2,
            rep=2,
            quantiles=quantiles,
            return_mode="median",
            fixed_repetitions=None,
        )

    if expected is ValueError:
        with pytest.raises(ValueError, match="Quantiles"):
            read()
    else:
        assert read() == expected


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("times", "quantiles", "return_mode", "expected"),
    [
        ([1.0, 9.0], [0.0], "mean", 1.0),
        ([1.0, 9.0], None, "all", [1.0, 9.0]),
        ([4.0, 1.0, 3.0, 2.0], [0.5], "median", 2.5),
        ([1.0, 9.0], [0.25, 0.75], "min", [3.0, 7.0]),
        ([3.0, 1.0, 2.0], None, "mean", 2.0),
        ([3.0, 1.0, 4.0, 2.0], None, "median", 2.5),
        ([3.0, 1.0, 2.0], None, "max", 3.0),
    ],
)
def test_the_fallback_summary_is_tritons(
    times: list[float],
    quantiles: list[float] | None,
    return_mode: str,
    expected: object,
) -> None:
    """The timers that do not import Triton summarize their samples as
    ``triton.testing._summarize_statistics`` does: quantiles win over the
    mode and interpolate, and ``"all"`` returns the samples (the expected
    values are Triton's, written out so the check runs without Triton)."""
    reading = benchmarking._summarize_statistics_fallback(
        list(times), quantiles, return_mode
    )
    if isinstance(expected, list):
        assert list(reading) == pytest.approx(expected)
    else:
        assert reading == pytest.approx(expected)
    with pytest.raises(ValueError, match="Quantiles"):
        benchmarking._summarize_statistics_fallback(list(times), [1.5], return_mode)


@pytest.mark.cpu_only
def test_the_fallback_reads_an_unreadable_window_as_inf_at_a_quantile() -> None:
    # do_bench_generic summarizes an unreadable window as the lone sample inf:
    # at a quantile it reads inf (Triton's interpolation would read nan).
    fallback = benchmarking._summarize_statistics_fallback
    assert fallback([math.inf], [0.5], "median") == math.inf
    assert list(fallback([math.inf], [0.2, 0.8], "mean")) == [math.inf, math.inf]


@trace_test
def test_kernel_timer_never_times_the_calls_of_its_estimate(
    traced_windows, caplog
) -> None:
    """On a device: the estimate's calls sleep, so the windows are sized by
    an estimate that ran long. How many windows follow, and whether the last
    one settles a call, depends on when the host launches the calls (the
    stand-in tests above pin each outcome), so this pins what holds either
    way: no sleeping call is timed, and a window that settles none reads
    infinite and says so."""
    a = torch.randn(64, 64, device=DEVICE)
    calls = [0]

    def call() -> None:
        calls[0] += 1
        # the setup call and the estimate
        if calls[0] <= 1 + benchmarking._KERNEL_TIMER_ESTIMATE_CALLS:
            torch.cuda._sleep(5_000_000)
        torch.mm(a, a)

    with caplog.at_level(logging.WARNING, logger=benchmarking.__name__):
        reading = benchmarking.do_bench(call, warmup=20, rep=20, l2_flush_mode="kernel")
    assert len(traced_windows) in (1, 2, 3)
    if reading == math.inf:
        # only a window whose three sessions all settled none reads inf
        assert len(traced_windows) == 3
        assert "traced no settled call" in caplog.text
    else:
        assert reading < 1.0  # milliseconds: no sleeping call is timed


@trace_test
def test_kernel_timer_builds_its_marker_outside_the_trace(
    monkeypatch, traced_windows
) -> None:
    """The marker of a device the process has not timed on yet is built
    before the session: its buffer would otherwise put a kernel of its own
    between the first flush and its marker."""
    a = torch.randn(64, 64, device=DEVICE)
    monkeypatch.setattr(benchmarking, "_trace_markers", {})
    reading = benchmarking.do_bench(
        lambda: torch.mm(a, a), fixed_repetitions=3, l2_flush_mode="kernel"
    )
    assert reading < math.inf
    assert traced_windows == [3]


@trace_test
def test_kernel_timer_yields_to_a_profiler_of_another_thread(monkeypatch) -> None:
    """A profiling session of any thread (the process-wide flag) keeps the
    process that times the windows off the trace (a second session would
    cancel the first one's); the parent's check, which starts no session,
    does not ask (a parent's profiler does not hold the worker's trace)."""
    monkeypatch.setattr(benchmarking.autograd_profiler, "_is_profiler_enabled", True)
    assert benchmarking.kernel_timer_unready_reason() is not None
    assert benchmarking.kernel_timer_available()


@trace_test
def test_worker_probe_learns_the_trace() -> None:
    """The final selection asks the benchmark worker whether it traces
    (``KernelTimerProbeJob``) before it labels a column ``kernel``."""
    assert KernelTimerProbeJob(torch.cuda.current_device())() is None
    assert benchmarking._flush_trace


@trace_test
@pytest.mark.slow
def test_worker_probe_runs_in_the_benchmark_worker() -> None:
    """The probe's profiling session runs in the killable worker, not here."""
    worker = BenchmarkWorker(device=None, log_warning=logging.getLogger().warning)
    try:
        assert worker.run(KernelTimerProbeJob(0), timeout=120.0) is None
    finally:
        worker.shutdown()


def _no_trace(run: Callable[[], None]) -> list[object]:
    """A trace that saw nothing: ``run`` runs, its activities are lost."""
    run()
    return []


@trace_test
def test_kernel_timer_falls_back_to_events(monkeypatch, caplog) -> None:
    """A running profiler (a second session would cancel its trace) and an
    empty flush trace (another tool holds the activity API; remembered and
    said once for the process) time per-call flushed with CUDA events; a
    trace that does not split into the flushed calls reads infinite."""
    a = torch.randn(64, 64, device=DEVICE)

    def call() -> None:
        torch.mm(a, a)

    with profile(activities=[ProfilerActivity.CUDA]) as outer:
        reading = benchmarking.do_bench(
            call, fixed_repetitions=3, l2_flush_mode="kernel"
        )
        torch.cuda.synchronize()
    assert isinstance(reading, float)
    assert reading > 0.0
    assert any(event.device_type.name == "CUDA" for event in outer.events())

    monkeypatch.setattr(benchmarking, "_flush_trace", 1)
    monkeypatch.setattr(benchmarking, "_cuda_kernel_events", _no_trace)
    with caplog.at_level(logging.WARNING, logger=benchmarking.__name__):
        reading = benchmarking.do_bench(
            call, fixed_repetitions=3, l2_flush_mode="kernel"
        )
    # another scale than its rivals' would mislead: the window cannot win
    assert reading == math.inf
    assert "could not split" in caplog.text

    caplog.clear()
    monkeypatch.setattr(benchmarking, "_flush_trace", None)
    with caplog.at_level(logging.WARNING, logger=benchmarking.__name__):
        for _ in range(2):
            reading = benchmarking.do_bench(
                call, fixed_repetitions=3, l2_flush_mode="kernel"
            )
    assert isinstance(reading, float)
    assert reading < math.inf
    assert benchmarking._flush_trace == 0
    assert caplog.text.count("timing per-call flushed with CUDA events") == 1


def _drop_trace_events(
    monkeypatch: pytest.MonkeyPatch, *drops: int | None
) -> list[int]:
    """Drop the indexed event in each session, returning the recorded sizes."""
    collect = benchmarking._cuda_kernel_events
    indices = iter(drops)
    counts: list[int] = []

    def traced(run: Callable[[], None]) -> list[benchmarking._TraceEvent]:
        events = collect(run)
        index = next(indices, None)
        if index is not None:
            events.pop(index)
        counts.append(len(events))
        return events

    monkeypatch.setattr(benchmarking, "_cuda_kernel_events", traced)
    return counts


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("drops", "sessions", "expected"),
    [
        ([], [4], 1),
        ([0], [3, 4], 1),
        ([1], [3, 4], 1),
        ([2], [3, 4], 1),
        ([3], [3, 4], 1),
        ([1, 0], [3, 3], 0),
    ],
)
def test_kernel_timer_retries_one_missing_flush_event_before_caching(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    drops: list[int],
    sessions: list[int],
    expected: int,
) -> None:
    trace = stand_in_trace(monkeypatch)
    counts = _drop_trace_events(monkeypatch, *drops)
    for _ in range(2):
        assert benchmarking._learn_flush_trace(trace.flush, trace.device) == expected
    assert counts == sessions
    assert caplog.text.count("3 events for two flushed markers") == (expected == 0)


@pytest.mark.cpu_only
@pytest.mark.parametrize("drops", [[0], [101], [202], [399], [399, 0]])
def test_kernel_timer_retries_a_short_cold_graph_trace(
    monkeypatch: pytest.MonkeyPatch, drops: list[int]
) -> None:
    """The cold timer's [flush, sweep, marker, replay] x 100, losing a
    flush, sweep, marker or replay. Only the fresh session contributes."""
    trace = stand_in_trace(monkeypatch)
    # Lose a sweep in calibration, recover it, then lose a timed activity.
    sessions = _drop_trace_events(monkeypatch, 1, None, *drops)

    class Graph:
        def replay(self) -> None:
            trace.launch("add", 7_000 if len(sessions) == 3 else 1_000)()

    class Sweep:
        def run(self) -> None:
            trace.launch("helion_l2_sweep_evict_last", 50_000)()

    sweep = Sweep()

    def clear() -> None:
        trace.flush()
        sweep.run()

    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)

    def window() -> object:
        return benchmarking._do_bench_kernel_durations(
            Graph().replay,
            clear,
            trace.device,
            warmup=0,
            rep=1,
            quantiles=None,
            return_mode="all",
            fixed_repetitions=100,
            unreadable_reads_infinite=False,
            prelude=sweep,
        )

    if len(drops) == 2:
        with pytest.raises(
            benchmarking.KernelTraceUnreadable, match="399 trace events"
        ):
            window()
        assert sessions == [5, 6, 399, 399]
    else:
        assert window() == pytest.approx([0.007] * 100)
        assert sessions == [5, 6, 399, 400]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "drops", [[], [0], [126], [252], [3], [499], [499, 499], [2, 499]]
)
def test_cold_trace_round_checks_both_kernels_of_each_replay(
    monkeypatch: pytest.MonkeyPatch, drops: list[int]
) -> None:
    """A lost flush, sweep, marker or either kernel of a two-kernel graph.
    Losing the final kernel still leaves 100 nonempty calls, even on retry.
    Parallel kernels need not start in the same order on each replay.
    """
    trace = stand_in_trace(monkeypatch)
    sessions = _drop_trace_events(monkeypatch, None, *drops)
    driver = SimpleNamespace(
        get_device_interface=lambda: trace.device,
        get_empty_cache_for_benchmark=lambda: "buffer",
        clear_cache=lambda buffer: trace.flush(),
    )
    monkeypatch.setattr(pytest.importorskip("triton.runtime").driver, "_active", driver)

    def release(buffer: object) -> None:
        trace.launch(benchmarking._TRACE_SWEEP, 50_000)()

    monkeypatch.setattr(bench, "_release_l2_pins", release)
    monkeypatch.setattr(benchmarking, "_release_l2_pins", release)

    class Graph:
        calls = 0

        def replay(self) -> None:
            self.calls += 1
            add = trace.launch("add", 7_000 if len(sessions) == 2 else 1_000)
            mul = trace.launch("mul", 2_000)
            for launch in (add, mul) if self.calls % 2 else (mul, add):
                launch()

    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    graph = Graph()
    prelude = bench.ReleaseL2Pins()
    if len(drops) == 2:
        with pytest.raises(
            benchmarking.KernelTraceUnreadable, match="499 trace events"
        ):
            bench.cold_trace_round([graph.replay], prelude)
        assert sessions == [6, 499, 499]
    else:
        reading = bench.cold_trace_round([graph.replay], prelude)
        # Both kernels and the 10 ns gap, from the complete session only.
        assert reading == pytest.approx([0.00901 if drops else 0.00301])
        assert sessions == ([6, 499, 500] if drops else [6, 500])


@pytest.mark.cpu_only
@pytest.mark.parametrize("fixed", [True, False])
def test_ordinary_calls_can_launch_fewer_kernels_on_the_last_call(
    monkeypatch: pytest.MonkeyPatch, fixed: bool
) -> None:
    trace = stand_in_trace(monkeypatch)
    sessions = _drop_trace_events(monkeypatch)

    class Sweep:
        def run(self) -> None:
            trace.launch(benchmarking._TRACE_SWEEP, 50_000)()

    sweep = Sweep()

    def clear() -> None:
        trace.flush()
        sweep.run()

    class Work:
        calls = 0

        def replay(self) -> None:
            self.calls += 1
            trace.launch("add", 1_000)()
            if self.calls % 5:
                trace.launch("mul", 2_000)()

    readings = benchmarking._do_bench_kernel_durations(
        Work().replay,
        clear,
        trace.device,
        warmup=0,
        rep=1,
        quantiles=None,
        return_mode="all",
        fixed_repetitions=5 if fixed else None,
        unreadable_reads_infinite=False,
        prelude=sweep,
    )
    assert readings == pytest.approx([0.00301] * 4 + [0.001])
    assert sessions == [6, 24]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("failure", "sessions"),
    [
        ("transient", 2),
        ("persistent", 2),
        ("different-retry", 2),
        ("foreign", 1),
        ("two-missing", 1),
        ("fixed", 1),
        ("probe", 1),
        ("profiler", 1),
    ],
)
def test_kernel_timer_bounds_retries_of_short_windows(
    monkeypatch: pytest.MonkeyPatch, failure: str, sessions: int
) -> None:
    trace = stand_in_trace(monkeypatch)
    monkeypatch.setattr(benchmarking, "_flush_trace", 1)
    collect = benchmarking._cuda_kernel_events
    counts: list[int] = []

    def traced(run: Callable[[], None]) -> list[benchmarking._TraceEvent]:
        events = collect(run)
        counts.append(len(events))
        if len(counts) == 1 or failure == "persistent":
            events.pop(1)
        if failure == "foreign" or (failure == "different-retry" and len(counts) == 2):
            events[-1] = events[-1]._replace(name="other")
        if failure == "two-missing":
            events.pop()
        if failure == "profiler":
            monkeypatch.setattr(
                benchmarking, "_kernel_timer_preconditions", lambda group: False
            )
        return events

    monkeypatch.setattr(benchmarking, "_cuda_kernel_events", traced)

    def window() -> object:
        return benchmarking._do_bench_kernel_durations(
            trace.launch("candidate", 7_000),
            trace.flush,
            trace.device,
            warmup=0,
            rep=1,
            quantiles=None,
            return_mode="median",
            fixed_repetitions=5 if failure == "fixed" else None,
            probe_long_kernel=failure == "probe",
            unreadable_reads_infinite=failure == "persistent",
        )

    if failure == "transient":
        assert window() == pytest.approx(0.007)
    elif failure == "persistent":
        assert window() == math.inf
    else:
        with pytest.raises(benchmarking.KernelTraceUnreadable, match="could not split"):
            window()
    assert counts == ([3] if failure == "probe" else [15] * sessions)


@pytest.mark.cpu_only
@pytest.mark.parametrize("failure", ["unsplit", "unsettled"])
def test_an_unreadable_trace_window_reads_infinite_or_raises(
    monkeypatch, caplog, failure: str
) -> None:
    """A window whose trace does not split into its calls, or holds no
    settled call, reads infinite for the final selection (a finalist's
    window cannot win) and raises for a search that reads its candidates
    from the trace (``unreadable_reads_infinite=False``): no reading, rather
    than an event reading among trace readings. Without a device: the
    trace and the event clock are stand-ins."""
    # the window summarizes its samples with ``triton.testing``
    pytest.importorskip("triton")
    monkeypatch.setattr(benchmarking, "_kernel_timer_preconditions", lambda group: True)
    monkeypatch.setattr(benchmarking, "_flush_trace", 1)
    monkeypatch.setattr(benchmarking, "_trace_marker", lambda: None)
    monkeypatch.setattr(benchmarking, "_cuda_kernel_events", _no_trace)
    if failure == "unsettled":
        # every traced call starts before the warmup has passed
        monkeypatch.setattr(
            benchmarking,
            "_kernel_trace_samples",
            lambda events, count, per_flush, work_events=0, alone_runs=0: (
                [(0, 0.001)] * count
            ),
        )
    event = SimpleNamespace(record=lambda: None, elapsed_time=lambda end: 1.0)
    device = SimpleNamespace(
        Event=lambda enable_timing: event, synchronize=lambda: None
    )

    def window(unreadable_reads_infinite: bool) -> object:
        return benchmarking._do_bench_kernel_durations(
            lambda: None,
            lambda: None,
            device,
            warmup=1,
            rep=20,
            quantiles=None,
            return_mode="median",
            fixed_repetitions=None,
            unreadable_reads_infinite=unreadable_reads_infinite,
        )

    message = "could not split" if failure == "unsplit" else "no settled call"
    with caplog.at_level(logging.WARNING, logger=benchmarking.__name__):
        assert window(True) == math.inf
    assert message in caplog.text
    assert "the window reads inf" in caplog.text
    with pytest.raises(benchmarking.KernelTraceUnreadable, match=message):
        window(False)


@pytest.fixture
def released_pins(monkeypatch) -> list[torch.Tensor]:
    """The buffers ``_release_l2_pins`` swept during a test."""
    buffers: list[torch.Tensor] = []
    release = benchmarking._release_l2_pins

    def recorded(buffer: torch.Tensor) -> None:
        buffers.append(buffer)
        release(buffer)

    monkeypatch.setattr(benchmarking, "_release_l2_pins", recorded)
    return buffers


@trace_test
@pytest.mark.parametrize("probe_long_kernel", [False, True])
def test_search_timer_traces_every_window_it_is_asked_to(
    monkeypatch, traced_windows, released_pins, probe_long_kernel: bool
) -> None:
    """With ``trace_kernel_durations`` (a candidate of a search that settled
    on the trace timer, whose estimate also probes for long kernels; the
    other estimate is every other caller's) a window is timed from the
    trace, which leaves the launch latency out, after the L2 lines earlier
    work pinned were displaced. The search chose the timer, not the launch:
    a short and a long launch are both traced, in every call, so one config
    never reads on two scales. Without it every launch keeps the event timer
    and L2 as it is.

    Each window is counted where it starts (``_traced_candidate_window``),
    and its reading must be one it split from the trace. How many profiling
    sessions that took is the host's doing: a stall of a few milliseconds
    inside the window's estimate resizes the window into a second session.
    The test below pins one session a window where no stall stretches the
    estimate. A traced reading is checked against its window's own, and the
    long launch's against four times the short one's; the event readings
    are only required to be positive."""
    small = torch.randn(64, device=DEVICE)
    large = torch.randn(2048, 2048, device=DEVICE)

    def short_call() -> None:
        torch.add(small, 1.0)

    def long_call() -> None:
        torch.mm(large, large)

    short_call()
    long_call()
    torch.cuda.synchronize()
    windows: list[object] = []
    window = benchmarking._traced_candidate_window

    def counted(*args: object, **kwargs: object) -> object:
        windows.append(window(*args, **kwargs))  # type: ignore[arg-type]
        return windows[-1]

    monkeypatch.setattr(benchmarking, "_traced_candidate_window", counted)

    def reading_us(call: Callable[[], object], trace: bool) -> float:
        return 1000.0 * benchmarking.do_bench(  # pyrefly: ignore[unsupported-operation]
            call,
            return_mode="median",
            warmup=1,
            rep=20,
            probe_long_kernel=probe_long_kernel,
            pre_warmed=True,
            trace_kernel_durations=trace,
        )

    def traced_us(call: Callable[[], object]) -> float:
        sessions = len(traced_windows)
        reading = reading_us(call, True)
        # the window's own reading, split from the trace (None: the window
        # fell back to the event timer)
        window_ms = windows[-1]
        assert isinstance(window_ms, float) and len(traced_windows) > sessions
        assert reading == 1000.0 * window_ms
        return reading

    for count in range(1, 4):
        traced = traced_us(short_call)
        assert len(windows) == count
        # a buffer of the flush's 256 MB, swept once before each window
        assert [buffer.numel() for buffer in released_pins] == [1 << 26] * count
        assert traced > 0.0
    # (a few hundred microseconds on a B200: far longer than the short launch)
    assert 4 * traced < traced_us(long_call) < math.inf
    assert len(windows) == 4
    assert len(released_pins) == 4
    sessions = len(traced_windows)
    assert reading_us(short_call, False) > 0.0
    assert reading_us(long_call, False) > 0.0
    assert len(windows) == 4
    assert len(traced_windows) == sessions
    assert len(released_pins) == 4


@pytest.mark.cpu_only
@pytest.mark.parametrize("probe_long_kernel", [False, True])
def test_search_timer_traces_each_window_once_where_its_estimate_holds(
    monkeypatch, traced_windows, probe_long_kernel: bool
) -> None:
    """The windows of the test above on stand-in timestamps, where no stall
    stretches the estimate: each window asked to be traced is one profiling
    session, sized by its own launch, after one release of the flush's
    buffer, and reads the call's own kernel; a window not asked keeps the
    event timer, traces nothing and releases nothing."""
    trace = stand_in_trace(monkeypatch)
    # The stand-in device's clock: every launch takes its time and 10 ns, and
    # an event pair reads the launches between its two records.
    clock = [0]

    def launch(name: str, nanoseconds: int) -> Callable[[], None]:
        traced = trace.launch(name, nanoseconds)

        def run() -> None:
            clock[0] += nanoseconds + 10
            traced()

        return run

    class Event:
        def __init__(self, enable_timing: bool) -> None:
            self.at = 0

        def record(self) -> None:
            self.at = clock[0]

        def elapsed_time(self, end: Event) -> float:
            return (end.at - self.at) / 1e6

    device = SimpleNamespace(Event=Event, synchronize=lambda: None)
    flush = launch("flush", 50_000)
    runtime = pytest.importorskip("triton.runtime")
    monkeypatch.setattr(
        runtime.driver,
        "_active",
        SimpleNamespace(
            get_device_interface=lambda: device,
            get_empty_cache_for_benchmark=lambda: "buffer",
            clear_cache=lambda buffer: flush(),
        ),
    )
    released: list[object] = []
    monkeypatch.setattr(benchmarking, "_release_l2_pins", released.append)
    for name in ("HELION_AUTOTUNE_L2_FLUSH", "HELION_BENCHMARK_CUDAGRAPH"):
        monkeypatch.delenv(name, raising=False)

    def reading_ms(call: Callable[[], None], trace_window: bool) -> object:
        return benchmarking.do_bench(
            call,
            return_mode="median",
            warmup=1,
            rep=20,
            probe_long_kernel=probe_long_kernel,
            pre_warmed=True,
            trace_kernel_durations=trace_window,
        )

    short_call, long_call = launch("short", 2_000), launch("long", 300_000)
    # A flushed short call reads 0.052 ms between events: its window traces
    # ceil(1 / 0.052) = 20 warmup and int(20 / 0.052) = 384 timed calls, and
    # every call from the 20th on settles. The long call's 0.35 ms: 3 and 57.
    for window in range(1, 4):
        assert reading_ms(short_call, True) == pytest.approx(0.002)
        assert traced_windows == [404] * window
        assert released == ["buffer"] * window
    assert reading_ms(long_call, True) == pytest.approx(0.3)
    assert traced_windows == [404, 404, 404, 60]
    assert released == ["buffer"] * 4
    # (an event pair here holds no launch latency: the call and its 10 ns)
    assert reading_ms(short_call, False) == pytest.approx(0.00201)
    assert reading_ms(long_call, False) == pytest.approx(0.30001)
    assert traced_windows == [404, 404, 404, 60]
    assert released == ["buffer"] * 4


@trace_test
def test_a_window_on_shared_arguments_releases_the_pins_first(
    traced_windows, released_pins
) -> None:
    """A window asked to (``release_l2_pins``: a finalist timed on the
    arguments its rivals ran on) displaces the L2 lines earlier windows
    pinned before it times anything, once, in the regimes that flush before
    every call; a warm regime, whose finalists read private copies, and a
    window that is not asked leave L2 as it is."""
    small = torch.randn(64, device=DEVICE)

    def call() -> None:
        torch.add(small, 1.0)

    call()
    torch.cuda.synchronize()

    def window(regime: str, **asked: bool) -> float:
        return 1000.0 * benchmarking.do_bench(  # pyrefly: ignore[unsupported-operation]
            call,
            return_mode="median",
            warmup=1,
            rep=5,
            pre_warmed=True,
            l2_flush_mode=regime,
            **asked,
        )

    released = 0
    for regime in ("call", "kernel"):
        assert 0.0 < window(regime, release_l2_pins=True) < math.inf
        released += 1
        # a buffer of the flush's 256 MB
        assert [buffer.numel() for buffer in released_pins] == [1 << 26] * released
        assert 0.0 < window(regime) < math.inf
        assert len(released_pins) == released
    # (the ``kernel`` windows were read from the trace)
    assert traced_windows
    for regime in ("replay", "off"):
        assert 0.0 < window(regime, release_l2_pins=True) < math.inf
        assert len(released_pins) == released


@trace_test
def test_search_trace_reads_the_replay_of_a_multi_launch_call(
    monkeypatch, traced_windows
) -> None:
    """A call that launches several kernels is timed as a CUDA graph replay
    without being asked (``_launches_several_kernels``: the replay keeps the
    host's launch gap out of the reading); a search that reads its
    candidates from the trace reads that replay there, like the eager calls
    of its one-kernel rivals, not with CUDA events on another scale."""
    small = torch.randn(64, device=DEVICE)

    def host() -> None:
        torch.add(small, 1.0)
        torch.mul(small, 2.0)

    host._helion_cute_launches = 2  # pyrefly: ignore [missing-attribute]
    host()
    torch.cuda.synchronize()
    windows: list[Callable[[], object]] = []
    window = benchmarking._traced_candidate_window

    def traced(fn: Callable[[], object], *args: object, **kwargs: object) -> object:
        windows.append(fn)
        return window(fn, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(benchmarking, "_traced_candidate_window", traced)
    reading = benchmarking.do_bench(
        host,
        return_mode="median",
        warmup=1,
        rep=20,
        pre_warmed=True,
        trace_kernel_durations=True,
    )
    assert 0.0 < reading < math.inf  # pyrefly: ignore[unsupported-operation]
    # the replay, not the eager call, was traced
    assert len(windows) == 1
    assert windows[0] is not host
    assert traced_windows


@trace_test
@pytest.mark.parametrize("probe_long_kernel", [False, True])
def test_a_traced_window_runs_no_event_estimate_first(
    monkeypatch, traced_windows, probe_long_kernel: bool
) -> None:
    """The trace timer sizes its own window: a window that is traced starts
    there, with the caller's long-kernel probe, before any CUDA-event
    estimate (five flushed calls, or the probe's batches) has run the
    kernel.  With the probe a launch longer than both windows is its own
    sample, read from the trace like every other reading of the search."""
    small = torch.randn(64, device=DEVICE)
    calls: list[None] = []

    def call() -> None:
        calls.append(None)
        torch.add(small, 1.0)

    call()
    torch.cuda.synchronize()
    calls.clear()
    entered: list[tuple[int, bool]] = []
    window = benchmarking._traced_candidate_window

    def traced(*args: object, **kwargs: object) -> object:
        entered.append((len(calls), bool(kwargs.get("probe_long_kernel"))))
        return window(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(benchmarking, "_traced_candidate_window", traced)
    monkeypatch.setattr(
        benchmarking,
        "_estimate_runtime_and_warmup",
        Mock(side_effect=AssertionError("the event estimate ran")),
    )

    def reading_us(warmup: int, rep: int) -> float:
        return 1000.0 * benchmarking.do_bench(  # pyrefly: ignore[unsupported-operation]
            call,
            return_mode="median",
            warmup=warmup,
            rep=rep,
            probe_long_kernel=probe_long_kernel,
            pre_warmed=True,
            trace_kernel_durations=True,
        )

    assert 0.0 < reading_us(1, 20) < math.inf
    assert entered == [(0, probe_long_kernel)]
    assert traced_windows

    if probe_long_kernel:
        # Windows of no length: the first launch is longer than both, so
        # the probe is the sample, one traced call.
        calls.clear()
        traced_windows.clear()
        assert 0.0 < reading_us(0, 0) < math.inf
        assert traced_windows == [1]
        assert len(calls) == 1


@trace_test
@pytest.mark.parametrize("probe_long_kernel", [False, True])
def test_search_timer_keeps_the_events_where_it_cannot_trace(
    monkeypatch, caplog, traced_windows, released_pins, probe_long_kernel: bool
) -> None:
    """A window asked to be traced is timed with CUDA events, on the
    arguments as they are, in a regime other than the per-call flush, as a
    graph replay (batched instead), in a backward benchmark, and when the
    process cannot trace (a profiler is running, or the flush's trace could
    not be learned): conditions the search knows when it chooses its timer.
    Fixed repetitions are no such condition: the retry of a seed that ran
    into the benchmark timeout is compared with the search's other readings,
    so its calls are traced, exactly as many as asked for. A window that was
    traced and does not split into its calls is no reading: an event reading
    would land among the search's trace readings, so it raises, whatever the
    caller summarizes."""
    small = torch.randn(64, device=DEVICE)
    weight = torch.ones(4, device=DEVICE, requires_grad=True)

    def short_call() -> None:
        torch.add(small, 1.0)

    def backward_call() -> None:
        weight.sum().backward()

    def reading(call: Callable[[], object] = short_call, **kwargs: object) -> float:
        return benchmarking.do_bench(  # pyrefly: ignore[bad-return]
            call,
            **{"return_mode": "median", **kwargs},  # pyrefly: ignore[bad-argument-type]
            warmup=1,
            rep=20,
            probe_long_kernel=probe_long_kernel,
            trace_kernel_durations=True,
        )

    # the process can trace: none of the readings below falls back for that
    assert benchmarking.kernel_timer_unready_reason() is None
    assert 0.0 < reading(l2_flush_mode="off") < math.inf
    assert 0.0 < reading(l2_flush_mode="replay") < math.inf
    # (its flush-corrected batch may read anything; it must not be traced)
    assert isinstance(reading(default_cudagraph=True), float)
    assert 0.0 < reading(backward_call, grad_to_none=[weight]) < math.inf
    assert traced_windows == []
    with monkeypatch.context() as patched:
        patched.setattr(
            benchmarking, "_kernel_timer_preconditions", lambda group: False
        )
        assert 0.0 < reading() < math.inf
    with monkeypatch.context() as patched:
        # another tool holds the activity API: learned once for the process
        patched.setattr(benchmarking, "_flush_trace", 0)
        assert 0.0 < reading() < math.inf
    assert traced_windows == []
    # no window was traced, so L2 was left as it was
    assert released_pins == []
    # fixed repetitions: one traced window of exactly that many calls
    assert 0.0 < reading(fixed_repetitions=3) < math.inf
    assert traced_windows == [3]
    assert len(released_pins) == 1
    monkeypatch.setattr(benchmarking, "_flush_trace", 1)
    monkeypatch.setattr(benchmarking, "_cuda_kernel_events", _no_trace)
    # the unsplit window was traced, and is no reading on either timer
    for window, return_mode in enumerate(("median", "all"), start=2):
        with pytest.raises(benchmarking.KernelTraceUnreadable, match="could not split"):
            reading(return_mode=return_mode)
        assert len(traced_windows) == window
    # the pins were released before each traced window
    assert len(released_pins) == 3


@trace_test
def test_a_windows_release_reads_a_buffer_its_flushes_do_not_write(
    monkeypatch, released_pins
) -> None:
    """The sweep leaves the lines of the buffer it reads in L2 with the
    evict-last hint, and they stay there for as long as something touches
    them. Ahead of a window it therefore reads a buffer of its own, of the
    flush's size and on its device: the lines of the buffer the window's
    flushes write would stay through the window, whose calls then run in
    an L2 that is partly taken (``_release_window_l2_pins``). That buffer
    lives as long as the window's flush buffer and goes with it, so no
    memory stays with the process behind its windows; where the device has
    no room for it, the sweep reads the flush's buffer. Three of the
    windows that release: a search's traced candidate, a window on shared
    arguments, a window behind a prelude (a search's window of batched
    graph replays is the fourth:
    ``test_timers_hand_the_searchs_batch_to_their_graph_replays``)."""
    from triton import runtime

    flushed: set[int] = set()
    clear = runtime.driver.active.clear_cache

    def recording_clear(buffer: torch.Tensor) -> None:
        flushed.add(buffer.data_ptr())
        clear(buffer)

    monkeypatch.setattr(runtime.driver.active, "clear_cache", recording_clear)
    small = torch.randn(64, device=DEVICE)

    def call() -> None:
        torch.add(small, 1.0)

    call()
    torch.cuda.synchronize()

    # (release buffers, flushed addresses) of each window: a window's two
    # buffers are distinct, while the allocator may give a later window's
    # release buffer the address an earlier window's flush buffer had.
    windows: list[tuple[list[torch.Tensor], set[int]]] = []

    def window(**asked: object) -> None:
        before = len(released_pins)
        flushed.clear()
        reading = benchmarking.do_bench(
            call, return_mode="median", warmup=1, rep=5, pre_warmed=True, **asked
        )
        assert 0.0 < reading < math.inf  # pyrefly: ignore[unsupported-operation]
        windows.append((list(released_pins[before:]), set(flushed)))

    window(trace_kernel_durations=True)
    window(l2_flush_mode="kernel", release_l2_pins=True)
    window(l2_flush_mode="call", release_l2_pins=True)

    class Work:
        def run(self) -> None:
            torch.mul(small, 2.0)

    window(l2_flush_mode="kernel", prelude=Work())
    assert len(released_pins) == 4
    flush = runtime.driver.active.get_empty_cache_for_benchmark()
    assert len(windows) == 4
    for buffers, addresses in windows:
        (buffer,) = buffers
        assert addresses and buffer.data_ptr() not in addresses
        assert (buffer.numel(), buffer.dtype, buffer.device) == (
            flush.numel(),
            flush.dtype,
            flush.device,
        )
    # Every window's flush buffer is gone, and its release buffer with it.
    assert benchmarking._window_release_buffers == {}
    # One buffer beside a flush buffer for as long as that one lives ...
    own = benchmarking._window_release_buffer(flush)
    assert own is not flush and benchmarking._window_release_buffer(flush) is own
    assert list(benchmarking._window_release_buffers.values()) == [own]
    del flush
    assert benchmarking._window_release_buffers == {}
    # ... and the flush's buffer where the device has no room for another.
    flush = runtime.driver.active.get_empty_cache_for_benchmark()

    def no_room(tensor: torch.Tensor) -> torch.Tensor:
        raise torch.OutOfMemoryError("no memory for the release buffer")

    with monkeypatch.context() as patched:
        patched.setattr(torch, "empty_like", no_room)
        assert benchmarking._window_release_buffer(flush) is flush
    assert benchmarking._window_release_buffers == {}
    # the sweep that follows every flush of an ``l2_flush_sweep`` block
    # reads the flush's own buffer, as it did
    with benchmarking.l2_flush_sweep(True):
        window(l2_flush_mode="kernel")
    swept, addresses = windows[-1]
    assert swept and {buffer.data_ptr() for buffer in swept} <= addresses


@trace_test
def test_release_l2_pins_reads_the_buffer_with_evict_last_loads(monkeypatch) -> None:
    """The pin release is one sweep of the whole buffer whose loads carry
    the evict-last hint: only such loads displace the lines earlier work
    pinned in L2 (an evict-first or a plain sweep leaves them)."""
    buffer = torch.empty(1 << 20, dtype=torch.int32, device=DEVICE)
    benchmarking._release_l2_pins(buffer)  # compiled outside the trace
    torch.cuda.synchronize()

    def release() -> None:
        benchmarking._release_l2_pins(buffer)
        torch.cuda.synchronize()

    assert [event.name for event in benchmarking._cuda_kernel_events(release)] == [
        "helion_l2_sweep_evict_last"
    ]
    programs = buffer.numel() // benchmarking._L2_SWEEP_WIDTH
    sink = benchmarking._l2_sweep_sinks[(buffer.device.index, programs)]
    assert sink.numel() == programs
    # Read the IR of a compile of its own. The kernel compiled above may come
    # from the Triton cache, where an autotune that ran it (another test, maybe
    # in another worker) left only the binary: autotuning sets
    # TRITON_STORE_BINARY_ONLY. A new JITFunction skips the in-memory cache.
    monkeypatch.setenv("TRITON_ALWAYS_COMPILE", "1")
    monkeypatch.setenv("TRITON_STORE_BINARY_ONLY", "0")
    kernel = benchmarking._l2_sweep_kernel()
    compiled = type(kernel)(kernel.fn)[(programs,)](
        buffer, sink, WIDTH=benchmarking._L2_SWEEP_WIDTH
    )
    # Triton 3.9 prints the load's policy as ``eviction_policy``, 3.8 and
    # older as ``evictionPolicy``
    assert re.search(
        r"\b(eviction_policy|evictionPolicy) = evict_last\b", compiled.asm["ttir"]
    )
    if _get_backend() != "tileir":  # the Tile IR toolchain emits no PTX
        assert "createpolicy.fractional.L2::evict_last" in compiled.asm["ptx"]


@pytest.mark.cpu_only
def test_worker_job_passes_the_searchs_timer_to_do_bench(monkeypatch) -> None:
    """A worker job asked to trace times its candidate with
    ``trace_kernel_durations`` (and a wall-clock job, whose timer has no
    trace path, without it); every other job calls its timer as before. A
    job asked to trace in a worker that cannot (it was respawned beside a
    tool that holds the activity API, say) fails instead of timing with CUDA
    events, whose reading the search would compare with trace readings.
    A job with fixed repetitions (the retry of a timed-out seed) is traced
    like any other and is refused the same way."""
    monkeypatch.setattr(
        benchmark_job, "_load_compiled_fn_for_worker", lambda spec: lambda: None
    )
    monkeypatch.setattr(benchmark_job, "_unload_compiled_fn", lambda fn: None)
    monkeypatch.setattr(benchmark_job, "load_trusted_kernel_args", lambda path: ())
    monkeypatch.setattr(benchmark_job, "steady_graph_dispatch", lambda device: None)
    monkeypatch.setattr(benchmark_job, "synchronize_device", lambda: None)
    seen: list[dict[str, object]] = []
    unready: list[str | None] = [None]
    asked: list[None] = []

    def bench(fn: Callable[[], object], **kwargs: object) -> float:
        seen.append(kwargs)
        return 1.0

    def unready_reason() -> str | None:
        asked.append(None)
        return unready[0]

    monkeypatch.setattr(benchmark_job, "do_bench", bench)
    monkeypatch.setattr(benchmark_job, "do_bench_generic", bench)
    monkeypatch.setattr(benchmark_job, "kernel_timer_unready_reason", unready_reason)

    def job(**kwargs: object) -> None:
        benchmark_job.BenchmarkJob(
            fn_spec=None,  # pyrefly: ignore[bad-argument-type]
            args_path="",
            **kwargs,  # pyrefly: ignore[bad-argument-type]
        )()

    job(trace_kernel_durations=True)
    assert len(asked) == 1
    job()
    job(trace_kernel_durations=True, use_wall_clock=True)
    assert len(asked) == 1
    assert [kwargs.get("trace_kernel_durations") for kwargs in seen] == [
        True,
        None,
        None,
    ]

    unready[0] = "the CUDA activity trace is held by another tool"
    with pytest.raises(benchmarking.KernelTraceUnreadable, match="another tool"):
        job(trace_kernel_durations=True)
    with pytest.raises(benchmarking.KernelTraceUnreadable, match="another tool"):
        job(trace_kernel_durations=True, fixed_repetitions=3)
    assert len(seen) == 3
    job()
    assert len(seen) == 4
    assert len(asked) == 3

    # A worker that can trace runs the retry's fixed repetitions traced.
    unready[0] = None
    job(trace_kernel_durations=True, fixed_repetitions=3)
    assert seen[-1]["trace_kernel_durations"] is True
    assert seen[-1]["fixed_repetitions"] == 3


@pytest.mark.cpu_only
def test_event_tick_follows_the_build(monkeypatch) -> None:
    """A batched replay sample steps by two event ticks of the build's
    devices (``replay_batch_tick``): 40 ns on ROCm (MI350), 1.953 us on
    NVIDIA (B200, GB300)."""
    monkeypatch.setattr(torch.version, "hip", "7.0")
    assert benchmarking.event_tick_us() == benchmarking.HIP_EVENT_TICK_US == 0.04
    hip_tick = benchmarking.replay_batch_tick(0.002)
    monkeypatch.setattr(torch.version, "hip", None)
    assert benchmarking.event_tick_us() == benchmarking.CUDA_EVENT_TICK_US
    assert benchmarking.replay_batch_tick(0.002) == pytest.approx(
        hip_tick * benchmarking.CUDA_EVENT_TICK_US / 0.04
    )


@pytest.mark.cpu_only
def test_worker_job_reads_graph_replays(monkeypatch) -> None:
    """A worker job of a search that settled on graph replays in the worker
    (ROCm, ``PopulationBasedSearch._settle_on_graph_replays``) asks
    ``do_bench`` for the search's batched replays, with or without
    ``replay_batch_only``; a job without them calls the timer as before.
    Such a job cannot combine them with the wall clock, input banks, a
    prelude or the trace."""
    monkeypatch.setattr(
        benchmark_job, "_load_compiled_fn_for_worker", lambda spec: lambda: None
    )
    monkeypatch.setattr(benchmark_job, "_unload_compiled_fn", lambda fn: None)
    monkeypatch.setattr(benchmark_job, "load_trusted_kernel_args", lambda path: ())
    monkeypatch.setattr(benchmark_job, "steady_graph_dispatch", lambda device: None)
    monkeypatch.setattr(benchmark_job, "synchronize_device", lambda: None)
    seen: list[dict[str, object]] = []

    def bench(fn: Callable[[], object], **kwargs: object) -> float:
        seen.append(kwargs)
        return 1.0

    monkeypatch.setattr(benchmark_job, "do_bench", bench)

    def job(**kwargs: object) -> float:
        return benchmark_job.BenchmarkJob(
            fn_spec=None,  # pyrefly: ignore[bad-argument-type]
            args_path="",
            **kwargs,  # pyrefly: ignore[bad-argument-type]
        )()

    replay_keys = ("default_cudagraph", "replay_batch_us", "replay_batch_only")
    job()
    assert not set(replay_keys) & seen[-1].keys()
    for only in (True, False):
        job(replay_batch_us=1024.0, replay_batch_only=only)
        assert {key: seen[-1][key] for key in replay_keys} == {
            "default_cudagraph": True,
            "replay_batch_us": 1024.0,
            "replay_batch_only": only,
        }
    for refused in (
        {"use_wall_clock": True},
        {"input_banks": 2},
        {"prelude_path": "prelude.pt"},
        {"trace_kernel_durations": True},
    ):
        with pytest.raises(ValueError, match="graph-replay windows"):
            job(replay_batch_us=1024.0, **refused)
    assert len(seen) == 3


@pytest.mark.cpu_only
def test_provider_asks_the_worker_for_the_searchs_replays(monkeypatch) -> None:
    """Once a search settled on graph replays in the worker
    (``replay_search_candidates``), the provider's jobs read its candidates,
    its re-timings and the final selection's per-call flushed windows from
    the search's batches; a window of another regime, or of a wall-clock
    worker, is timed as before. A candidate's first reading may fall back to
    the events (no ``replay_batch_only``); any other window that the replays
    did not read (``inf``) is no reading, as the in-process timers'."""
    jobs: list[benchmark_job.BenchmarkJob] = []
    readings = [0.002]
    provider = object.__new__(LocalBenchmarkProvider)
    provider._input_bank_count = 1
    provider._precompile_args_path = "unused"
    provider._subprocess_wrapper_unloadable = False
    provider.mutated_arg_indices = []
    provider.settings = SimpleNamespace(
        autotune_prelude_regime="flush", autotune_benchmark_timeout=60
    )
    provider._prelude_path = None
    wall_clock = [False]
    provider._subprocess_benchmark_uses_wall_clock = lambda: wall_clock[0]
    provider._probe_long_kernel = lambda: True
    provider._worker_compile_timeout = lambda: 30
    provider._get_benchmark_worker = lambda: SimpleNamespace(
        run=lambda job, **kwargs: jobs.append(job) or readings[0]
    )
    monkeypatch.setattr(
        "helion.autotuner.benchmark_provider._serialize_compiled_fn", lambda fn: None
    )

    def run(**kwargs: object) -> float | None:
        return provider._run_subprocess_benchmark_job(
            lambda: None,  # pyrefly: ignore[bad-argument-type]
            warmup=1,
            rep=50,
            **kwargs,  # pyrefly: ignore[bad-argument-type]
        )

    assert run() == 0.002
    assert jobs[-1].replay_batch_us is None
    provider.replay_search_candidates = True
    batch = benchmarking.SEARCH_REPLAY_BATCH_US
    for kwargs, expected in (
        ({"candidate": True}, (batch, False)),
        ({}, (batch, True)),
        ({"l2_flush_mode": "call"}, (batch, True)),
        ({"l2_flush_mode": "kernel"}, (None, False)),
        ({"l2_flush_mode": "off"}, (None, False)),
    ):
        assert run(**kwargs) == 0.002
        assert (jobs[-1].replay_batch_us, jobs[-1].replay_batch_only) == expected
    readings[0] = math.inf
    assert run() is None
    assert run(candidate=True) == math.inf
    assert run(l2_flush_mode="off") == math.inf
    wall_clock[0] = True
    assert run() == math.inf
    assert jobs[-1].replay_batch_us is None


@pytest.mark.cpu_only
def test_worker_probe_is_asked_once_and_explains_a_refusal() -> None:
    """``worker_kernel_timer_available`` runs the probe in the worker once,
    logs its reason (a raising probe as a warning), turns any failed probe
    into False and re-raises an unkillable worker."""

    def provider(run: Mock) -> LocalBenchmarkProvider:
        instance = object.__new__(LocalBenchmarkProvider)
        instance._worker_kernel_timer = None
        instance.args = ()
        instance.settings = SimpleNamespace(autotune_benchmark_timeout=60)
        instance.log = Mock()
        instance.steady_window_benchmark_available = Mock(return_value=True)  # type: ignore[method-assign]
        instance._get_benchmark_worker = Mock(return_value=Mock(run=run))  # type: ignore[method-assign]
        return instance

    ready = provider(Mock(return_value=None))
    assert ready.worker_kernel_timer_available()
    assert ready.worker_kernel_timer_available()
    ready._get_benchmark_worker().run.assert_called_once()  # type: ignore[attr-defined]
    held = provider(Mock(return_value="the CUDA activity trace is held"))
    assert not held.worker_kernel_timer_available()
    assert "is held" in held.log.debug.call_args.args[0]  # type: ignore[attr-defined]
    assert not provider(
        Mock(side_effect=BenchmarkTimeout("t"))
    ).worker_kernel_timer_available()
    # a torch nightly renaming a private profiler API the trace path reads:
    # a raising probe is said loudly, unlike a reason it returns
    failing = provider(Mock(side_effect=AttributeError("renamed")))
    assert not failing.worker_kernel_timer_available()
    assert "probe failed" in failing.log.warning.call_args.args[0]  # type: ignore[attr-defined]
    with pytest.raises(BenchmarkWorkerUnkillable):
        provider(
            Mock(side_effect=BenchmarkWorkerUnkillable("w"))
        ).worker_kernel_timer_available()


@trace_test
def test_worker_job_times_a_kernel_window(monkeypatch) -> None:
    """A worker job asked for a ``kernel`` window times the candidate from the
    trace, under its arguments' device."""
    a = torch.randn(256, 256, device=DEVICE)
    monkeypatch.setattr(
        benchmark_job,
        "_load_compiled_fn_for_worker",
        lambda spec: lambda x: torch.mm(x, x),
    )
    monkeypatch.setattr(benchmark_job, "_unload_compiled_fn", lambda fn: None)
    monkeypatch.setattr(benchmark_job, "load_trusted_kernel_args", lambda path: (a,))
    job = benchmark_job.BenchmarkJob(
        fn_spec=None,  # pyrefly: ignore[bad-argument-type]
        args_path="",
        l2_flush_mode="kernel",
        fixed_repetitions=3,
    )
    reading = job()
    assert 0.0 < reading < math.inf


@pytest.mark.cpu_only
def test_worker_job_refuses_an_untraceable_kernel_window(monkeypatch) -> None:
    """A worker job asked for a ``kernel`` window it cannot trace fails
    rather than time with CUDA events under the ``kernel`` label."""
    monkeypatch.setattr(
        benchmark_job, "_load_compiled_fn_for_worker", lambda spec: lambda: None
    )
    monkeypatch.setattr(benchmark_job, "_unload_compiled_fn", lambda fn: None)
    monkeypatch.setattr(benchmark_job, "load_trusted_kernel_args", lambda path: ())
    monkeypatch.setattr(benchmark_job, "steady_graph_dispatch", lambda device: None)
    monkeypatch.setattr(benchmark_job, "synchronize_device", lambda: None)
    monkeypatch.setattr(
        benchmark_job, "kernel_timer_unready_reason", lambda: "the trace is held"
    )
    job = benchmark_job.BenchmarkJob(
        fn_spec=None,  # pyrefly: ignore[bad-argument-type]
        args_path="",
        l2_flush_mode="kernel",
    )
    with pytest.raises(RuntimeError, match="the trace is held") as refused:
        job()
    # (not the "no reading" of a search's traced candidate, which the
    # provider would take for a window that could not be read)
    assert type(refused.value) is RuntimeError


@pytest.mark.cpu_only
def test_kernel_trace_samples_split_calls_at_the_markers() -> None:
    """The marker after each flush delimits the calls: a call's own fill may
    share the flush's name and size, calls may launch different kernels, and
    each sample is the call's first start and its span (first start to last
    end), exact on epoch-nanosecond timestamps. A trace whose markers do not
    match the calls is refused."""

    marker = benchmarking._TRACE_MARKER

    def event(name: str, start_us: int, end_us: int) -> benchmarking._TraceEvent:
        epoch = 1_794_110_432_668_685_631  # Kineto's clock, in ns
        return benchmarking._TraceEvent(
            name, epoch + 1000 * start_us, epoch + 1000 * end_us + 7
        )

    trace = [
        event("memset", 0, 45),
        event(marker, 46, 47),
        event("memset", 48, 93),  # the call's own 256 MB fill
        event("mm", 94, 105),
        event("memset", 106, 151),
        event(marker, 152, 153),
        event("mm", 154, 160),
        event("mm", 158, 170),  # a dependent launch overlapping its primary
    ]
    samples = benchmarking._kernel_trace_samples(trace, 2, 1)
    assert samples is not None
    assert [ms for _start, ms in samples] == [0.057007, 0.016007]
    assert samples[1][0] - samples[0][0] == 106_000
    assert benchmarking._kernel_trace_samples(trace, 3, 1) is None
    assert benchmarking._kernel_trace_samples(trace[1:], 2, 1) is None
    assert benchmarking._kernel_trace_samples(trace[:6], 2, 1) is None


@pytest.mark.skipif(DEVICE.type != "cuda", reason="requires CUDA")
def test_timer_regime_argument_overrides_the_environment(monkeypatch) -> None:
    """``l2_flush_mode`` names a timer's regime regardless of
    HELION_AUTOTUNE_L2_FLUSH: the final selection times its finalists in the
    replay regime while the search runs resident."""
    from triton import runtime

    monkeypatch.setenv("HELION_BENCHMARK_CUDAGRAPH", "1")
    monkeypatch.setenv("HELION_AUTOTUNE_L2_FLUSH", "0")
    monkeypatch.setattr(
        benchmarking, "_single_replay_estimate_us", lambda *args, **kwargs: 4.0
    )
    make_batched = benchmarking._make_batched_cudagraph_replay
    seen: list[tuple[bool, int, Callable[[], None]]] = []

    def recording_batched(
        fn: Callable[[], object] | None,
        clear_cache: Callable[[], None],
        calls: int,
        keep_outputs: bool = False,
    ) -> Callable[[], None]:
        seen.append((fn is None, calls, clear_cache))
        return make_batched(fn, clear_cache, calls, keep_outputs=keep_outputs)

    monkeypatch.setattr(
        benchmarking, "_make_batched_cudagraph_replay", recording_batched
    )
    flushes = {"count": 0}
    real_clear = runtime.driver.active.clear_cache

    def counting_clear(cache):
        flushes["count"] += 1
        return real_clear(cache)

    monkeypatch.setattr(runtime.driver.active, "clear_cache", counting_clear)
    small = torch.randn(1 << 14, device=DEVICE)
    out = torch.empty_like(small)

    def fn() -> None:
        torch.add(small, 1.0, out=out)

    # resident search regime: no flush anywhere
    benchmarking.do_bench(fn, fixed_repetitions=10, return_mode="median")
    assert flushes["count"] == 0
    # the final selection's replay regime: flush once before every replay
    median = benchmarking.do_bench(
        fn, fixed_repetitions=10, return_mode="median", l2_flush_mode="replay"
    )
    assert isinstance(median, float) and 0 < median < 0.05
    assert seen and all(clear is benchmarking._no_cache_clear for _, _, clear in seen)
    assert flushes["count"] >= 10
    # per-call regime on request: a flush-only graph is captured and subtracted
    seen.clear()
    timings = benchmarking.interleaved_bench([fn], repeat=4, l2_flush_mode="call")
    assert len(timings) == 1 and timings[0] > 0
    assert any(flush_only for flush_only, _, _ in seen)
    assert all(clear is not benchmarking._no_cache_clear for _, _, clear in seen)


@pytest.mark.skipif(DEVICE.type != "cuda", reason="requires CUDA")
def test_replay_regime_flushes_once_per_back_to_back_batch(monkeypatch) -> None:
    """HELION_AUTOTUNE_L2_FLUSH=replay: the batch holds ``calls`` back-to-back
    calls with no flush inside it, no flush-only graph is subtracted, and L2
    is flushed once before every timed replay — the sweep harness's regime."""
    from triton import runtime

    monkeypatch.setenv("HELION_BENCHMARK_CUDAGRAPH", "1")
    monkeypatch.setenv("HELION_AUTOTUNE_L2_FLUSH", "replay")
    monkeypatch.setattr(
        benchmarking, "_single_replay_estimate_us", lambda *args, **kwargs: 4.0
    )
    make_batched = benchmarking._make_batched_cudagraph_replay
    seen: list[tuple[bool, int, Callable[[], None]]] = []

    def recording_batched(
        fn: Callable[[], object] | None,
        clear_cache: Callable[[], None],
        calls: int,
        keep_outputs: bool = False,
    ) -> Callable[[], None]:
        seen.append((fn is None, calls, clear_cache))
        return make_batched(fn, clear_cache, calls, keep_outputs=keep_outputs)

    monkeypatch.setattr(
        benchmarking, "_make_batched_cudagraph_replay", recording_batched
    )
    flushes = {"count": 0}
    real_clear = runtime.driver.active.clear_cache

    def counting_clear(cache):
        flushes["count"] += 1
        return real_clear(cache)

    monkeypatch.setattr(runtime.driver.active, "clear_cache", counting_clear)
    small = torch.randn(1 << 14, device=DEVICE)
    out = torch.empty_like(small)

    def fn() -> None:
        torch.add(small, 1.0, out=out)

    median = benchmarking.do_bench(fn, fixed_repetitions=10, return_mode="median")
    assert seen and all(clear is benchmarking._no_cache_clear for _, _, clear in seen)
    # the 16-call probe batch, then the batch grown to the 256-call cap
    assert {calls for _, calls, _ in seen} == {16, 256}
    assert isinstance(median, float) and 0 < median < 0.05
    # Every timed replay (10) was preceded by a flush, plus the estimates.
    assert flushes["count"] >= 10


@pytest.mark.cpu_only
def test_interleaved_bench_of_nothing_is_empty() -> None:
    # An empty benchmark needs neither a GPU driver nor a flush buffer.
    assert benchmarking.interleaved_bench([], repeat=3) == []


def test_positive_median_ignores_poisoned_samples() -> None:
    assert benchmarking._positive_median([2.0, 3.0, 4.0]) == 3.0
    assert benchmarking._positive_median([-5.0, -4.0, 1.0]) == 1.0
    assert benchmarking._positive_median([-1.0, -2.0]) == math.inf


def test_positive_mean_ignores_poisoned_samples() -> None:
    assert benchmarking._positive_mean([2.0, 3.0, 4.0]) == 3.0
    assert benchmarking._positive_mean([-5.0, 1.0, 3.0]) == 2.0
    assert benchmarking._positive_mean([-1.0, 0.0]) == math.inf


def test_a_single_rank_agrees_with_itself() -> None:
    assert all_ranks_agree(True) is True
    assert all_ranks_agree(False) is False


@pytest.mark.skipif(DEVICE.type != "cuda", reason="requires CUDA")
def test_batched_timer_agrees_its_batch_across_ranks(monkeypatch) -> None:
    """The batch size and the capture outcome pass through the distributed
    helpers with the caller's process group, so every rank launches the same
    number of kernels; a capture that failed on any rank drops the batch."""
    monkeypatch.setenv("HELION_BENCHMARK_CUDAGRAPH", "1")
    # The single-replay estimate sizes the batch: 16 calls at 4 us. A real
    # one beside other work on the GPU (a full lane's other workers) can read
    # past the 64 us batching bound, and a one-call "batch" agrees nothing.
    monkeypatch.setattr(
        benchmarking, "_single_replay_estimate_us", lambda *args, **kwargs: 4.0
    )
    x = torch.randn(1 << 14, device=DEVICE)
    out = torch.empty_like(x)

    def fn() -> None:
        torch.add(x, 1.0, out=out)

    synced: list[tuple[object, str | None]] = []
    agreed: list[tuple[bool, str | None]] = []
    ahead: list[tuple[bool, str | None]] = []
    # the agreements still to come ahead of the batch's captures, which every
    # rank agrees to: for each timer call the one on the call's single-replay
    # capture (``_maybe_cudagraph_replay``)
    ahead_left = [1]

    def fake_sync(obj: object, process_group_name: str | None = None) -> object:
        synced.append((obj, process_group_name))
        return obj

    def fake_agree(flag: bool, process_group_name: str | None = None) -> bool:
        if ahead_left[0]:
            ahead_left[0] -= 1
            ahead.append((flag, process_group_name))
            return flag
        agreed.append((flag, process_group_name))
        return False  # another rank failed its batch's capture

    monkeypatch.setattr(benchmarking, "sync_object", fake_sync)
    monkeypatch.setattr(benchmarking, "all_ranks_agree", fake_agree)

    timings = benchmarking.interleaved_bench([fn], repeat=4, process_group_name="pg")
    assert len(timings) == 1 and timings[0] > 0
    assert ahead == [(True, "pg")]
    # the sizing steps are agreed through the group before anything runs on
    # them; the last agreed size is the batch the capture was attempted at
    assert all(group == "pg" for _obj, group in synced)
    calls, group = synced[-1]
    assert calls == 16 and group == "pg"
    # every local capture succeeded; the other rank's failure halves the
    # batch until the single replays remain, one agreement per attempt
    # (16, 8, 4 and 2 calls)
    assert agreed == [(True, "pg")] * 4
    agreed.clear()
    ahead.clear()
    # ``do_bench`` sizes its windows on flushed launches first, and its ranks
    # agree that no allocator took memory from the device during them
    # (``_settled_estimate_batch``)
    ahead_left[0] = 2

    timing = benchmarking.do_bench(fn, return_mode="median", process_group_name="pg")
    assert timing > 0
    assert ahead == [(True, "pg")] * 2
    calls, group = synced[-1]
    assert calls == 16 and group == "pg"
    assert agreed == [(True, "pg")] * 4


@pytest.mark.skipif(DEVICE.type != "cuda", reason="requires CUDA")
def test_l2_resident_regime_batches_without_a_flush_graph(monkeypatch) -> None:
    """HELION_AUTOTUNE_L2_FLUSH=0 keeps the operands L2-resident: no cache
    clear between calls, the short-kernel batch is ``calls`` back-to-back
    replays with no flush-only graph captured or subtracted, and the per-call time is
    the batch time over ``calls``."""
    monkeypatch.setenv("HELION_BENCHMARK_CUDAGRAPH", "1")
    monkeypatch.setenv("HELION_AUTOTUNE_L2_FLUSH", "0")
    monkeypatch.setattr(
        benchmarking, "_single_replay_estimate_us", lambda *args, **kwargs: 4.0
    )
    make_batched = benchmarking._make_batched_cudagraph_replay
    seen: list[tuple[bool, int, Callable[[], None]]] = []

    def recording_batched(
        fn: Callable[[], object] | None,
        clear_cache: Callable[[], None],
        calls: int,
        keep_outputs: bool = False,
    ) -> Callable[[], None]:
        seen.append((fn is None, calls, clear_cache))
        return make_batched(fn, clear_cache, calls, keep_outputs=keep_outputs)

    monkeypatch.setattr(
        benchmarking, "_make_batched_cudagraph_replay", recording_batched
    )
    small = torch.randn(1 << 14, device=DEVICE)
    out = torch.empty_like(small)

    def fn() -> None:
        torch.add(small, 1.0, out=out)

    # (the least of three passes of each timer: other work on a shared GPU,
    # a parallel lane's, stretches single passes)
    times = [benchmarking.interleaved_bench([fn], repeat=20) for _ in range(3)]
    assert [(flush_only, calls) for flush_only, calls, _ in seen] == [(False, 16)] * 3
    assert all(clear is benchmarking._no_cache_clear for _, _, clear in seen)
    assert all(len(pass_times) == 1 for pass_times in times)
    assert 0 < min(pass_times[0] for pass_times in times) < 0.05  # per call

    seen.clear()
    medians = [
        benchmarking.do_bench(fn, fixed_repetitions=10, return_mode="median")
        for _ in range(3)
    ]
    assert [(flush_only, calls) for flush_only, calls, _ in seen] == [(False, 16)] * 3
    assert all(isinstance(median, float) for median in medians)
    assert 0 < min(medians) < 0.05


@pytest.mark.skipif(DEVICE.type != "cuda", reason="requires a GPU")
@pytest.mark.parametrize("hip", [True, False])
def test_do_bench_drains_the_launch_queue_on_hip(monkeypatch, hip: bool) -> None:
    """HIP segfaults once tens of thousands of launches are queued, so on ROCm
    do_bench synchronizes every ``_HIP_MAX_QUEUED_CALLS`` calls of its warm-up
    and timed loops (each loop counts its own, so the end of the warm-up and the
    start of the timing queue under twice that); elsewhere those loops never
    wait on the device."""
    from triton import runtime

    # Triton picks its driver from ``torch.version.hip`` on first use: build
    # the device's own before the patch (alone in a process, the test would
    # otherwise hand do_bench the AMD driver on an NVIDIA device).
    runtime.driver.active.get_device_interface()
    monkeypatch.setattr(torch.version, "hip", "7.2" if hip else None)
    monkeypatch.setattr(benchmarking, "_HIP_MAX_QUEUED_CALLS", 10)
    trace: list[str] = []
    synchronize = torch.cuda.synchronize

    def traced_synchronize(*args: object, **kwargs: object) -> None:
        trace.append("sync")
        synchronize(*args, **kwargs)

    monkeypatch.setattr(torch.cuda, "synchronize", traced_synchronize)
    # The loops run int(20 / estimate) calls each, from a five-call estimate
    # that a GPU shared with other work (a test lane's other workers) can
    # stretch past 0.4 ms, below the counts checked here: pin it to 0.25 ms,
    # 80 calls per loop. The estimate is this path's only sync_object call.
    monkeypatch.setattr(
        benchmarking, "sync_object", lambda value, process_group_name=None: 0.25
    )
    x = torch.zeros(1024, device=DEVICE)

    def fn() -> None:
        trace.append("call")
        x.add_(1)

    benchmarking.do_bench(fn, warmup=20, rep=20, l2_flush_mode="off")
    longest = max(
        len(run)
        for run in "".join("c" if event == "call" else " " for event in trace).split()
    )
    assert trace.count("call") > 100
    if hip:
        assert longest < 2 * 10
    else:
        assert longest > 2 * 10
