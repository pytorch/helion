from __future__ import annotations

import gc
import statistics
from types import SimpleNamespace
import weakref

import pytest
import torch

from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion.autotuner import cold_windows
from helion.autotuner.cold_windows import ColdWindows
from helion.autotuner.cold_windows import Window

pytestmark = pytest.mark.cpu_only


def test_a_sample_holds_about_a_millisecond_and_a_half_of_calls() -> None:
    # 77 us behind a 45 us flush: 13 calls are 1586 us, 12 are 1464
    assert cold_windows.sample_calls(77.0, 45.0) == 13
    assert cold_windows.sample_calls(1455.0, 45.0) == 1
    assert cold_windows.sample_calls(1454.9, 45.0) == 2
    assert cold_windows.sample_calls(705.0, 45.0) == 2
    assert cold_windows.sample_calls(704.9, 45.0) == 3
    # a function longer than a sample, and the largest batch
    assert cold_windows.sample_calls(3000.0, 45.0) == 1
    assert cold_windows.sample_calls(3.0, 45.0) == cold_windows.MAX_CALLS == 16


def test_the_smallest_step_between_two_values() -> None:
    assert cold_windows.smallest_step([77.0, 77.5, 77.0, 78.25, 77.5]) == 0.5
    assert cold_windows.smallest_step([78.25, 77.0]) == 1.25
    assert cold_windows.smallest_step([77.0, 77.0, 77.0]) == 0.0
    assert cold_windows.smallest_step([77.0]) == 0.0
    assert cold_windows.smallest_step([]) == 0.0


def test_a_windows_step_is_the_clocks_and_not_the_rounding_of_its_event_times() -> None:
    def event_ms(ticks: int) -> float:
        """An event time of that many 2 us steps, as CUDA gives it: float32."""
        return float(torch.tensor(ticks * 0.002, dtype=torch.float32))

    # 60 samples of 13 calls: graphs of about 1.586 ms beside flush-only
    # graphs of about 0.586 ms, each one to three steps apart
    calls = 13
    elapsed = [(event_ms(793 + n % 3), event_ms(293 + (n * 7) % 2)) for n in range(60)]
    window = cold_windows.window_of(elapsed, calls)
    assert window.us == statistics.median(window.samples)
    assert window.samples[0] == (elapsed[0][0] - elapsed[0][1]) * 1000.0 / calls
    # the clock resolves 2 us of a graph, 2 / 13 us of a call
    assert window.step_us == pytest.approx(2.0 / calls, rel=1e-4)
    # two samples of the same number of steps differ by the rounding of
    # their float32 event times: the samples' own smallest step is that
    # rounding, four orders of magnitude below the clock's
    rounding = cold_windows.smallest_step(window.samples)
    assert 0.0 < rounding < window.step_us * 1e-3
    # event times that never differ show no step
    still = cold_windows.window_of([(event_ms(793), event_ms(293))] * 8, calls)
    assert still.step_us == 0.0 and still.us == still.samples[0]
    # a reading's resolution: the smallest step one of its windows showed
    coarse = cold_windows.window_of([(1.6, 0.6), (1.606, 0.6)], calls)
    assert cold_windows.resolution_us([coarse, window, still]) == window.step_us
    assert cold_windows.resolution_us([coarse, still]) == coarse.step_us
    assert cold_windows.resolution_us([still]) == 0.0
    assert cold_windows.resolution_us([]) == 0.0


@pytest.mark.parametrize(
    ("windows", "order"),
    [(1, "ab"), (2, "abba"), (3, "abbaab"), (4, "abbaabba"), (0, "")],
)
def test_two_captures_windows_are_taken_in_mirrored_order(
    windows: int, order: str
) -> None:
    taken: list[str] = []

    def take(name: str) -> Window:
        taken.append(name)
        return Window(float(len(taken)), (float(len(taken)),))

    a, b = cold_windows.mirrored(lambda: take("a"), lambda: take("b"), windows)
    assert "".join(taken) == order
    # each side's windows, in the order they were taken
    assert [window.us for window in a] == [
        float(place + 1) for place, name in enumerate(order) if name == "a"
    ]
    assert [window.us for window in b] == [
        float(place + 1) for place, name in enumerate(order) if name == "b"
    ]


def test_a_regime_that_is_not_one_of_the_two_is_refused() -> None:
    assert cold_windows.REGIMES == ("standard", "swept")
    with pytest.raises(ValueError, match="regime 'warm': one of"):
        ColdWindows(3, "warm")


@pytest.mark.parametrize("regime", cold_windows.REGIMES)
def test_windows_give_their_flush_buffer_back_with_their_last_reference(
    regime: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A window's release buffer lives as long as the flush buffer it stands
    # beside (benchmarking._window_release_buffer). Windows that held
    # themselves through their flush would keep both, 256 MB each on a
    # device, until a collection.
    runtime = pytest.importorskip("triton.runtime")
    active = SimpleNamespace(
        get_empty_cache_for_benchmark=lambda: torch.empty(64, dtype=torch.int32),
        clear_cache=lambda buffer: None,
    )
    monkeypatch.setattr(runtime.driver, "_active", active)
    monkeypatch.setattr(cold_windows, "_release_l2_pins", lambda buffer: None)
    monkeypatch.setattr(
        cold_windows, "_make_batched_cudagraph_replay", lambda fn, clear, calls: clear
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    collecting = gc.isenabled()
    gc.disable()
    try:
        windows = ColdWindows(3, regime)
        flush = weakref.ref(windows._cache)
        release = weakref.ref(cold_windows._window_release_buffer(windows._cache))
        del windows
        assert flush() is None and release() is None
    finally:
        if collecting:
            gc.enable()


@pytest.mark.cuda
@skipIfNotCUDA()
def test_windows_read_a_functions_time_without_its_flushes_in_both_regimes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Every release of pinned L2 lines, counted where the windows call it.
    releases: list[int] = []
    release = cold_windows._release_l2_pins

    def counted(cache: torch.Tensor) -> None:
        releases.append(cache.numel())
        release(cache)

    monkeypatch.setattr(cold_windows, "_release_l2_pins", counted)
    small = torch.zeros(1024, device=DEVICE)
    source = torch.zeros(64 << 18, device=DEVICE)  # 64 MB
    target = torch.empty_like(source)

    def touch() -> torch.Tensor:
        return small.add_(1.0)

    def copy() -> torch.Tensor:
        return torch.add(source, 1.0, out=target)

    calls = 3
    with torch.no_grad():
        for regime, per_capture in (
            (cold_windows.STANDARD, 0),
            (cold_windows.SWEPT, calls),
        ):
            releases.clear()
            timer = ColdWindows(calls, regime, warm_ms=5.0, rep_ms=20.0, settle_ms=20.0)
            assert timer.regime == regime and timer.calls == calls
            # the swept regime releases before every flush: once when it is
            # made (a capture cannot compile the release) and once per call of
            # the flush-only graph
            made = len(releases)
            assert made == (1 + calls if regime == cold_windows.SWEPT else 0)
            replays = {"touch": timer.capture(touch), "copy": timer.capture(copy)}
            assert len(releases) == made + 2 * per_capture
            releases.clear()
            window = timer.window(replays["touch"])
            # one release, at the window's start (the replays launch the ones
            # they captured without calling back)
            assert len(releases) == 1
            assert len(window.samples) >= cold_windows.MIN_SAMPLES
            assert window.us == statistics.median(window.samples)
            flush_us = timer.flush_us()
            # the flush is a 256 MB fill (and, swept, a 256 MB read): it takes
            # several times what the 4 KB touch does, and is not in its time
            assert flush_us > 5.0
            assert window.us < flush_us / 2
            first, second = timer.reading(replays["touch"], replays["copy"], windows=2)
            assert len(first) == len(second) == 2
            # a 64 MB copy takes longer than a 4 KB touch, flushes left out
            assert min(w.us for w in second) > max(w.us for w in first) + 5.0
            # the event clock showed a step, which is not the whole of a
            # sample: a graph of three touches behind three flushes
            step_us = cold_windows.resolution_us((*first, *second))
            assert 0.0 < step_us < flush_us
