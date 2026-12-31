"""``helion.autotuner.benchmark_prelude`` on a device: the timers leave a
prelude's work out of their readings, and a search started inside
``timed_behind`` times its candidates behind real kernels."""

from __future__ import annotations

import functools
import math
import statistics
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipIfRefEagerMark
from helion._testing import skipIfRocm
from helion.autotuner import benchmark_prelude
from helion.autotuner import benchmarking
from helion.autotuner.benchmark_prelude import BenchmarkPrelude
from helion.autotuner.benchmark_prelude import KernelSequence
from helion.autotuner.benchmark_prelude import PreludeOutput
from helion.autotuner.benchmark_prelude import PreludeStep
from helion.autotuner.benchmark_prelude import time_sequence_cycles
from helion.autotuner.benchmark_prelude import timed_behind
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Sequence

# DEVICE names "cuda" without asking whether a device is visible, so ask.
pytestmark = pytest.mark.skipif(
    DEVICE.type != "cuda" or not torch.cuda.is_available(), reason="requires CUDA"
)


def _produce(source: torch.Tensor, cycles: int, runs: torch.Tensor) -> torch.Tensor:
    """Work of a millisecond or so (a spin of ``cycles`` on the device, then
    launches over 16 MB), then the tensor the timed call reads: other values
    on every run, which ``runs`` counts in place. The device, not the host,
    sets the work's pace: behind work the host takes longer to queue than the
    device to run (hundreds of small launches), the device waits for the
    timed call's launch, which a reading from the end of a sequence's work
    counts (``KernelSequenceWork``), as the event timer always does."""
    torch.cuda._sleep(cycles)
    scratch = source * 1.0001
    runs += 1
    return scratch + runs


def _candidate(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    return torch.add(x, 2.0, out=out)


def _bench_us(call: object, regime: str, **kwargs: object) -> float:
    return 1000.0 * float(
        benchmarking.do_bench(
            call,
            warmup=5,
            rep=60,
            return_mode="median",
            pre_warmed=True,
            l2_flush_mode=regime,
            **kwargs,
        )
    )


def _own_spans_us(
    events: Sequence[benchmarking._TraceEvent],
    per_flush: int,
    work_events: int,
    alone_runs: int,
) -> list[float]:
    """The span of the candidate's own kernels in each call of a trace of
    [flush, marker, work, call] per call and then ``alone_runs`` x [flush,
    marker, work], in microseconds: the kernels after the work's
    ``work_events``. (The trace timer reads such a call from where the
    work's last kernel alone ends, the launch gap included.)"""
    markers = [
        index
        for index, event in enumerate(events)
        if event.name == benchmarking._TRACE_MARKER
    ]
    ends = [after - per_flush for after in markers[1:]] + [len(events)]
    spans = []
    calls = list(zip(markers, ends, strict=True))
    for marker, end in calls[: len(calls) - alone_runs]:
        own = events[marker + 1 + work_events : end]
        spans.append((max(event.end for event in own) - own[0].start) / 1000.0)
    return spans


# The two timers a search behind a prelude reads its candidates with: one
# CUDA event pair per flushed call, and the kernels after the marker in the
# CUDA activity trace. (CUDA graph replays are refused behind a prelude;
# test_benchmark_prelude.py checks that.)
@skipIfRocm("the kernel trace is NVIDIA-only")
@pytest.mark.parametrize("timer", ["events", "trace"])
def test_a_preludes_work_stays_out_of_the_reading(
    monkeypatch: pytest.MonkeyPatch, timer: str
) -> None:
    for name in ("HELION_AUTOTUNE_L2_FLUSH", "HELION_BENCHMARK_CUDAGRAPH"):
        monkeypatch.delenv(name, raising=False)
    regime = "kernel" if timer == "trace" else "call"
    if timer == "trace" and not benchmarking.kernel_timer_available():
        pytest.skip("this build collects no CUDA activity")
    elements = 1 << 22
    source = torch.randn(elements, device=DEVICE)
    out = torch.empty(elements, device=DEVICE)
    runs = torch.zeros((), dtype=torch.int64, device=DEVICE)
    prelude = BenchmarkPrelude(
        (PreludeStep(_produce, (source, 2_000_000, runs)),),
        (PreludeOutput(0, 0, (elements,), (1,), 0), out),
    ).loaded()
    prelude.run()
    timed = prelude.timed(_candidate)
    timed()
    torch.cuda.synchronize()

    alone_us = _bench_us(
        functools.partial(_candidate, prelude.args[0].clone(), out), regime
    )
    # The trace of the window behind the work: its last session's events.
    sessions: list[tuple[list[benchmarking._TraceEvent], int, int, int]] = []
    split = benchmarking._kernel_trace_samples

    def recorded(
        events: list[benchmarking._TraceEvent],
        count: int,
        per_flush: int,
        work_events: int = 0,
        alone_runs: int = 0,
    ) -> list[tuple[int, float]] | None:
        sessions.append((list(events), per_flush, work_events, alone_runs))
        return split(events, count, per_flush, work_events, alone_runs)

    monkeypatch.setattr(benchmarking, "_kernel_trace_samples", recorded)
    runs_before = int(runs)
    behind_us = _bench_us(timed, regime, prelude=prelude)
    monkeypatch.setattr(benchmarking, "_kernel_trace_samples", split)
    # The work ran before the timed calls, and the last of them read what
    # its latest run made: values no earlier run made (each run adds the
    # count of runs). A traced window closes with runs of the work alone
    # (``_SEQUENCE_WORK_ALONE_RUNS``), after its last call. Checked here,
    # before anything else runs the work or writes ``out``.
    assert int(runs) > runs_before
    alone_after = sessions[-1][3] if sessions else 0
    assert torch.equal(out, source * 1.0001 + (int(runs) - alone_after) + 2.0)
    # The work alone, timed the same way: far longer than the candidate.
    work_us = _bench_us(prelude.run, regime)
    assert work_us > 10 * alone_us, (work_us, alone_us)
    # Behind it the reading is the candidate's, not the work's: within a
    # twentieth of the work's time of its reading alone.
    assert 0 < behind_us < alone_us + work_us / 20, (behind_us, alone_us, work_us)
    # The candidate finds its 16 MB input in L2, where the work left it (the
    # sweep of pinned lines that opens the window does not take it out): it
    # runs shorter than alone, where the input is in memory (4.4 against 7.2
    # us on a B200). Checked in the trace, on the candidate's own kernels:
    # the reading behind a sequence's work also holds the launch gap after
    # the work, which a busy device stretches. Only on a device whose L2
    # holds the input and the output twice over (a B200's 126.5 MiB does;
    # the 32 MiB of the two are no more than that of an L2 under 64 MiB,
    # which is not asked), and only where the window was traced (a process
    # whose trace footprint could not be learned times it with events).
    l2_bytes = torch.cuda.get_device_properties(DEVICE).L2_cache_size
    if timer == "trace" and sessions and l2_bytes >= 2 * (source.nbytes + out.nbytes):
        events, per_flush, work_events, alone_runs = sessions[-1]
        assert work_events > 0  # [flush, marker, work, call] per call
        assert alone_runs == benchmarking._SEQUENCE_WORK_ALONE_RUNS
        own_us = statistics.median(
            _own_spans_us(events, per_flush, work_events, alone_runs)
        )
        assert own_us < alone_us, (own_us, behind_us, alone_us, l2_bytes)


@helion.kernel(static_shapes=True, autotune_effort="quick", force_autotune=True)
def _row_sums(x: torch.Tensor) -> torch.Tensor:
    rows, _columns = x.shape
    out = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile in hl.tile(rows):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
    return out


@helion.kernel(static_shapes=True, autotune_effort="quick", force_autotune=True)
def _scale_rows(x: torch.Tensor, sums: torch.Tensor) -> torch.Tensor:
    rows, columns = x.shape
    out = torch.empty([rows, columns], dtype=x.dtype, device=x.device)
    for tile_r, tile_c in hl.tile([rows, columns]):
        out[tile_r, tile_c] = x[tile_r, tile_c] / (sums[tile_r][:, None] + 1.0)
    return out


# Two real searches, each starting its own benchmark worker, outlast the H100
# job's 60 s per-test timeout when its four xdist workers share the GPU. A
# card with more memory gets more workers (``conftest.py`` sizes them to its
# free memory and the CPUs, up to 32), and the searches take longer beside
# them: the timeout leaves room for the slow tier of a GB300.
@pytest.mark.slow
@pytest.mark.timeout(300)
@skipIfRocm("the benchmark worker's CUDA timers")
@skipIfRefEagerMark("ref mode runs no autotuner search")
def test_a_search_inside_timed_behind_times_its_candidates_behind_the_sequence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two kernels as a harness runs them: the second searches inside
    ``timed_behind``, so every job of its benchmark worker carries the
    prelude (the first kernel at its config), and the search still returns
    a config that computes the right values."""
    for name in (
        "HELION_AUTOTUNE_L2_FLUSH",
        "HELION_AUTOTUNE_FINAL_L2_FLUSH",
        "HELION_AUTOTUNE_TARGET_REGIME",
    ):
        monkeypatch.delenv(name, raising=False)
    jobs: list[str | None] = []
    run_job = LocalBenchmarkProvider._run_subprocess_benchmark_job

    def recorded(
        self: LocalBenchmarkProvider, *args: object, **kwargs: object
    ) -> object:
        jobs.append(self._prelude_path)
        return run_job(self, *args, **kwargs)

    monkeypatch.setattr(
        LocalBenchmarkProvider, "_run_subprocess_benchmark_job", recorded
    )
    x = torch.rand(512, 256, device=DEVICE)
    sequence = KernelSequence()
    with timed_behind(sequence.prelude((x,))):
        sums = _row_sums(x)
    # The sequence's first kernel has no prelude: its jobs name none.
    assert jobs and set(jobs) == {None}
    bound = _row_sums.bind((x,))
    sequence.record(bound.compile_config(bound._config, allow_print=False), (x,), sums)
    jobs.clear()
    with timed_behind(sequence.prelude((x, sums))):
        scaled = _scale_rows(x, sums)
    assert jobs and None not in jobs and len(set(jobs)) == 1
    torch.testing.assert_close(
        scaled, x / (x.sum(-1)[:, None] + 1.0), rtol=1e-4, atol=1e-5
    )


@skipIfRocm("the spin kernel's clock rate is NVIDIA's")
def test_a_cycle_reading_counts_what_a_call_adds_to_the_work() -> None:
    """``time_sequence_cycles`` reads the time a call adds to back-to-back
    cycles of the work: a call that spins the device ``cycles`` longer reads
    about that much longer, and a call that costs little reads little."""
    source = torch.randn(1024, 1024, device=DEVICE)
    runs = torch.zeros(1, device=DEVICE)
    sequence = KernelSequence()
    made = _produce(source, 20_000, runs)
    sequence.record(_produce, (source, 20_000, runs), made)
    out = torch.empty_like(made)
    loaded = sequence.prelude((made, out)).loaded()
    loaded.run()
    spin = 200_000

    def spinning(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        torch.cuda._sleep(spin)
        return torch.add(x, 2.0, out=out)

    def reading() -> tuple[float, float, float]:
        cheap = 1000.0 * time_sequence_cycles(_candidate, loaded, rep=30)
        slow = 1000.0 * time_sequence_cycles(spinning, loaded, rep=30)
        # (the spin's own time, on the device's clock as it runs now)
        spin_us = 1000.0 * float(
            benchmarking.do_bench(
                functools.partial(torch.cuda._sleep, spin),
                warmup=5,
                rep=30,
                return_mode="median",
                l2_flush_mode="off",
            )
        )
        return cheap, slow, spin_us

    # (the CI jobs' xdist workers share the GPU, and a neighbour's kernels push
    # a reading up: the cheap call reads high in the rounds they land in, and
    # now and then the spinning call's reading jumps. So the test takes several
    # interleaved rounds and reads the cheap call's least disturbed round, the
    # spinning call's median round, and the range of the spin's own time over
    # the same rounds.)
    cheaps, slows, spins = zip(*(reading() for _ in range(9)), strict=True)
    cheap = min(cheaps)
    slow = statistics.median(slows)
    readings = (cheaps, slows, spins)
    assert 0.0 < cheap < min(spins) / 4, readings
    assert all(math.isfinite(s) for s in slows), readings
    assert 0.5 * min(spins) < slow - cheap < 2.0 * max(spins), readings


@skipIfRocm("the spin kernel's clock rate is NVIDIA's")
def test_every_call_of_a_cycle_replay_has_the_work_behind_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both of ``time_sequence_cycles``' graphs run the work once more after
    their last call, so every call has the next cycle's work behind it.
    What a call does to that work, such as letting it launch under the
    call's tail, shows only in the work's time. A cycle of a couple of
    milliseconds over operands that take the fewest copies leaves room for
    a single round of two calls in a replay, where the last call without
    the work behind it would be half of them."""
    # (operands that big take the fewest copies: these take two by fiat)
    monkeypatch.setattr(benchmark_prelude, "_CYCLE_COPIES", (2, 2))
    order: list[str] = []
    source = torch.randn(1024, 1024, device=DEVICE)

    def work(source: torch.Tensor) -> torch.Tensor:
        order.append("work")
        torch.cuda._sleep(4_000_000)
        return source * 1.0001

    def call(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        order.append("call")
        return torch.add(x, 2.0, out=out)

    sequence = KernelSequence()
    made = work(source)
    sequence.record(work, (source,), made)
    out = torch.empty_like(made)
    loaded = sequence.prelude((made, out)).loaded()
    loaded.run()
    order.clear()
    # The order is what this checks.  The reading may be ``inf``: interference
    # can leave no positive difference between the replays, and the timer then
    # reads ``inf`` by contract (``time_sequence_cycles``), as it did beside a
    # stress kernel on the machine's other GPU (alone, the test passed, its
    # order checks included).
    time_sequence_cycles(call, loaded, rep=5)
    # The host runs the steps in the order of the graphs' nodes, in each
    # capture and in the eager run ahead of it; the capture of the work and
    # the call comes last, one round of the two copies and the work.
    assert order[-5:] == ["work", "call", "work", "call", "work"]
    followers = [*order[1:], None]
    assert all(
        after == "work"
        for step, after in zip(order, followers, strict=True)
        if step == "call"
    )
