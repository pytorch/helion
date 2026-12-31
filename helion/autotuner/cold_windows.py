"""Windows of a function's cold time, to tell two functions a few percent apart.

Internal to the autotuner and its harnesses: not a setting, a decorator
argument or an environment variable, and free to change.

A search's timers rank many candidates from a few samples each. This module
answers a narrower question about two functions that run the same work (a
sequence of kernels at two sets of configs): does one beat the other by more
than two captures of the same function differ? It reads what the per-call
flushed regime reads (``benchmarking._l2_flush_mode``), in the form that
lets a difference of a percent show:

- A *sample* is the time of a CUDA graph of ``calls`` x [L2 flush; function]
  between two events, minus the time of the graph of the flushes alone, per
  call. ``sample_calls`` sizes the batch so that a sample holds about
  ``SAMPLE_US`` of work: the event clock moves in steps of about 2 us, which
  is more than a percent of a sample of two calls of a 77 us function.
- A *window* is the median of the samples of one function. Lines that a
  function loads with an L2 evict-last hint stay in L2 through the flush and
  serve, or crowd, whatever runs next, so two functions are not interleaved
  sample by sample: a window starts with the release of those lines
  (``benchmarking._release_l2_pins``, on a buffer that the window's flushes
  do not write: ``benchmarking._release_window_l2_pins`` says why), runs its
  function untimed for ``warm_ms``, then takes its samples, each beside a
  replay of the flush-only graph.
- A *reading* is ``windows`` windows of each of two captures in mirrored
  order (a b b a a b b a), behind ``settle_ms`` of untimed replays. A
  power-capped GPU that idled while a function was built reads its first
  windows fast and slows down over the next ones (3% across three windows of
  one 80 us function on a B200): the untimed replays take most of that ramp
  and the mirrored order cancels what is left of it.

Two regimes. ``STANDARD`` flushes L2 before every call, as the bench's cold
timer does: lines pinned by one call's evict-last loads are still in L2 for
the next call of the same graph, which every call of a replay shares its
buffers with. ``SWEPT`` runs the pin release before every flush: calls x
[release; flush; function] minus calls x [release; flush]. A gain that shows
in the first and not in the second comes from what the replay keeps pinned
between calls.

Two captures of one function place its buffers differently and can differ
by half a percent and more in either regime; ``ColdWindows.capture`` returns
a new capture every time, so a caller can read a function against a second
capture of itself and take that difference for its noise.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import math
import statistics
from typing import TYPE_CHECKING

import torch

from .benchmarking import _BATCHED_REPLAY_MAX_CALLS
from .benchmarking import _make_batched_cudagraph_replay
from .benchmarking import _release_l2_pins
from .benchmarking import _window_release_buffer

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Sequence

STANDARD = "standard"
SWEPT = "swept"
REGIMES = (STANDARD, SWEPT)

# A sample holds about this much work, the flushes among it, in at most as
# many calls as the largest batch of the search's timers.
SAMPLE_US = 1500.0
MAX_CALLS = _BATCHED_REPLAY_MAX_CALLS
# A window: untimed replays, then samples for about ``REP_MS`` and at least
# ``MIN_SAMPLES`` of them.
WARM_MS = 30.0
REP_MS = 120.0
MIN_SAMPLES = 8
# A reading: untimed replays, then this many windows of each capture.
SETTLE_MS = 400.0
WINDOWS = 4


def sample_calls(function_us: float, flush_us: float) -> int:
    """The calls of one sample for a function that takes ``function_us`` a
    call behind a flush of ``flush_us``."""
    return min(MAX_CALLS, max(1, math.ceil(SAMPLE_US / (function_us + flush_us))))


def smallest_step(values: Iterable[float]) -> float:
    """The smallest step between two of ``values`` (0 when no two differ)."""
    steps = (b - a for a, b in itertools.pairwise(sorted(set(values))))
    return min(steps, default=0.0)


@dataclasses.dataclass(frozen=True)
class Window:
    """One window: the median of its samples, in microseconds a call, and
    what the event clock that took them resolves, per call (``step_us``; 0
    when its event times showed no step)."""

    us: float
    samples: tuple[float, ...]
    step_us: float = 0.0


def window_of(elapsed_ms: Sequence[tuple[float, float]], calls: int) -> Window:
    """The window of the samples whose graphs took ``elapsed_ms``: per
    sample, the event times of the capture's graph and of the flush-only
    graph, in milliseconds.

    A sample is their difference per call. The clock's step is read from the
    event times themselves, which sit on the clock's grid: the smallest
    step between two times of the capture's graph, or between two of the
    flush-only graph. It cannot be read from the samples: two of the same
    number of steps still differ by the rounding of their float32 event
    times, far below a step."""
    samples = tuple((graph - flush) * 1000.0 / calls for graph, flush in elapsed_ms)
    steps = [smallest_step(times) for times in zip(*elapsed_ms, strict=True)]
    step_ms = min((step for step in steps if step > 0.0), default=0.0)
    return Window(statistics.median(samples), samples, step_ms * 1000.0 / calls)


def resolution_us(windows: Iterable[Window]) -> float:
    """What the clock behind ``windows`` resolves, per call: the smallest
    step that one of them showed (0 when none showed one)."""
    steps = (window.step_us for window in windows if window.step_us > 0.0)
    return min(steps, default=0.0)


def mirrored(
    first: Callable[[], Window], second: Callable[[], Window], windows: int
) -> tuple[list[Window], list[Window]]:
    """``windows`` windows of each of two captures (``first`` and ``second``
    take one window of theirs) in the order a b b a a b b a: the windows of
    each, in the order taken."""
    a: list[Window] = []
    b: list[Window] = []
    for index in range(windows):
        if index % 2 == 0:
            a.append(first())
            b.append(second())
        else:
            b.append(second())
            a.append(first())
    return a, b


def _elapsed_ms(replay: Callable[[], None], count: int) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(count):
        replay()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end))


def _replay_for(replay: Callable[[], None], ms: float) -> float:
    """Replay untimed for about ``ms`` milliseconds: the replay's period in
    milliseconds, read from three replays before them."""
    period_ms = max(_elapsed_ms(replay, 3) / 3, 1e-3)
    _elapsed_ms(replay, max(3, math.ceil(ms / period_ms)))
    return period_ms


class ColdWindows:
    """Windows of functions' cold times in one regime, on the current device,
    with ``calls`` calls a sample."""

    def __init__(
        self,
        calls: int,
        regime: str = STANDARD,
        *,
        warm_ms: float = WARM_MS,
        rep_ms: float = REP_MS,
        settle_ms: float = SETTLE_MS,
    ) -> None:
        if regime not in REGIMES:
            raise ValueError(f"regime {regime!r}: one of {REGIMES}")
        from triton import runtime

        self.calls = calls
        self.regime = regime
        self.warm_ms = warm_ms
        self.rep_ms = rep_ms
        self.settle_ms = settle_ms
        active = runtime.driver.active
        self._cache = active.get_empty_cache_for_benchmark()  # pyrefly: ignore
        flush = functools.partial(
            active.clear_cache,  # pyrefly: ignore
            self._cache,
        )
        if regime == SWEPT:
            # (launched once here: a capture cannot compile the release)
            _release_l2_pins(self._cache)
            torch.cuda.synchronize()
            # (the buffer, not ``self``: windows that their own flush holds
            # would keep the buffer, and a window's release buffer beside
            # it, until a collection)
            cache = self._cache

            def clear() -> None:
                _release_l2_pins(cache)
                flush()

            self._clear: Callable[[], None] = clear
        else:
            self._clear = flush
        self._flushes = _make_batched_cudagraph_replay(None, self._clear, calls)

    def capture(self, fn: Callable[[], object]) -> Callable[[], None]:
        """A new capture of ``calls`` x [this regime's flush; ``fn``]: its
        replay."""
        return _make_batched_cudagraph_replay(fn, self._clear, self.calls)

    def flush_us(self) -> float:
        """What this regime's flush takes, per call."""
        _elapsed_ms(self._flushes, 3)
        return _elapsed_ms(self._flushes, 8) * 1000.0 / 8 / self.calls

    def window(self, replay: Callable[[], None]) -> Window:
        """One window of a capture's ``replay``."""
        # (a buffer beside the flush's: the lines of the one that the
        # window's flushes write would stay in L2 through the window)
        _release_l2_pins(_window_release_buffer(self._cache))
        period_ms = _replay_for(replay, self.warm_ms)
        # (a sample replays the capture and the flush-only graph: about one
        # and a half periods)
        count = max(MIN_SAMPLES, math.ceil(self.rep_ms / (1.5 * period_ms)))
        events = [
            tuple(torch.cuda.Event(enable_timing=True) for _ in range(4))
            for _ in range(count)
        ]
        for start, end, flush_start, flush_end in events:
            start.record()
            replay()
            end.record()
            flush_start.record()
            self._flushes()
            flush_end.record()
        torch.cuda.synchronize()
        elapsed_ms = [
            (start.elapsed_time(end), flush_start.elapsed_time(flush_end))
            for start, end, flush_start, flush_end in events
        ]
        return window_of(elapsed_ms, self.calls)

    def reading(
        self,
        first: Callable[[], None],
        second: Callable[[], None],
        windows: int = WINDOWS,
    ) -> tuple[list[Window], list[Window]]:
        """``windows`` windows of each of two captures' replays in mirrored
        order, ``first`` leading, behind ``settle_ms`` of untimed replays of
        ``first``: the windows of each."""
        _replay_for(first, self.settle_ms)
        return mirrored(
            lambda: self.window(first), lambda: self.window(second), windows
        )
