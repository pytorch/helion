"""Benchmarking for Metal autotuning.

Neither shared benchmark works here.  The module-level ``do_bench`` is Triton's
CUDA-event timer and Triton is not installed on macOS, so every candidate
raises.  ``do_bench_generic`` times one call between two synchronizations,
which is mostly the cost of the synchronizations.

A candidate is ranked by the GPU time of one call as it runs on its own: the
span of the command buffer that carries it, which is also what a benchmark
harness that synchronizes after each call reads.  Three facts about Apple GPUs
decide how to measure it.

The host is slower than the kernels.  Dispatching a Helion kernel from Python
costs 5-15us on a warm CPU (60us and more on one that idled), more than many of
the kernels the autotuner compares, so a wall clock reads the host.  A call is
timed on the GPU instead, from ``torch.mps.Event`` timestamps, which are the
GPU end times of the command buffers that carry them (PyTorch 2.15 and later;
before, see :func:`_wall_clock_samples`).  An event pair also spans any time
the GPU waits for the host, so a feed kernel that occupies every core runs
ahead of each timed call, long enough that the host has encoded and committed
the call before the GPU reaches it.  A sample whose host took longer is read
only when no sample of its candidate was fed (see :meth:`_Session._read`).

Metal runs work in order only where it depends.  Two command buffers of one
queue that share no resource run concurrently, so a call that reads none of
the feed's buffers starts during the feed and reads short, or ends before the
timestamp it is timed from.  The feed binds the tensors the call is made with
(found among the callable's arguments, :func:`_tensors_of`) as buffers it may
write, which orders after the feed every shader dispatch that binds one of
them.  That a call's dispatches do is proved, not assumed (:func:`_proven`):
the call must be a Helion Metal host function's (:func:`_helion_call`), whose
GPU work is its launches and its aten operators; one call runs while the
launches record what their shaders bind and a dispatch mode watches the
operators, and every timed call records its launches again (``flush`` checks
them).  Unless every dispatch binds a buffer the feed binds and no operator
runs on the GPU, the stream waits for the feed instead: an event wait, after
which the call starts a few microseconds later than its timer's start
(``_Session._wait_gap``, measured in the steady state and taken off the
readings).  (A command buffer's GPU start time would show an overlap
directly, but ``torch.mps.Event`` reads only its end.)  An event is recorded right after a kernel, so that it shares that
kernel's command buffer: a command buffer that holds nothing but a signal
completes some 50us after the work before it, and work queued after it can
complete first.

The GPU steps its clock with load.  Measured on an M4 Max and an M5 Max: after
an idle of 20ms or more (an MSL compile is one) kernels run about twice as
slow; ~20ms of load brings the GPU to a steady state that idles of a few
milliseconds keep; and only after ~100ms of load without any idle does it
boost further, by 10-60% depending on the kernel, a state that any idle, even
a synchronization, ends.  A program that synchronizes now and then (a decode
loop; a benchmark that keeps the GPU busy with a spinner process) runs in the
steady state, and so does every measurement here: it starts with samples it
drops (``_WARM_MS``), the feeds keep the GPU busy between samples, and it
synchronizes after every ``_SEGMENT_MS`` of queued work, which keeps the boost
from starting part-way through some candidates and not others.  How long a
feed runs depends on the GPU (its cores and clock), so feeds are sized from
the rate they are measured to run at (:class:`_Feed`).

A reading is the shortest of ``_GROUP`` samples in a row: the feeds add a few
microseconds to some calls, and nothing makes an ordered call read short.
:func:`do_bench_metal` summarizes the readings of one candidate;
:func:`interleaved_bench_metal` samples several in turn and takes the median
reading of each.
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import inspect
import itertools
import math
import statistics
import time
from typing import TYPE_CHECKING
from typing import Any

from packaging.version import Version
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from ...autotuner.benchmarking import _summarize_statistics_fallback
from ...autotuner.benchmarking import synchronize_device
from ...autotuner.progress_bar import iter_with_progress
from .metal_jit import recording_dispatches
from .metal_launcher import default_metal_launcher

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

#: ``torch.mps.Event`` timestamps are command-buffer GPU end times from
#: PyTorch 2.15 (pytorch/pytorch#196395).  Earlier releases, and 2.15
#: development builds from before the change, time host callbacks, can order
#: two events' timestamps the wrong way round, and can hang on an event that
#: is waited for twice.
_GPU_EVENT_TIMESTAMPS = Version(torch.__version__) >= Version("2.15.0")

#: The feed covers this multiple of the host's time to encode one call, plus
#: ``_COMMIT_SLACK_MS``, within ``_MIN_FEED_MS`` to ``_MAX_FEED_MS``.  Feeds
#: stay short: after a long run of compute alone, memory-bound kernels run
#: several times slower for a while (an M4 Max read 17-40us for kernels of
#: 3-18us after 50ms feeds).
_FEED_MARGIN = 3.0
_MIN_FEED_MS = 0.5
_MAX_FEED_MS = 2.0
#: How much sooner than the feed's shortest duration the host has to finish
#: encoding a call for its sample to count (ms): the GPU starts a command
#: buffer committed just in time a few microseconds late.
_COMMIT_SLACK_MS = 0.1
#: Feed ahead of each probe call (ms).
_PROBE_FEED_MS = 0.5
#: Groups of ``_GROUP`` pairs of a one-iteration feed, timed ordered by a
#: buffer the feed ahead binds and by the wait, that measure what the wait
#: adds to a reading (``_Session._wait_gap``).
_WAIT_GAP_GROUPS = 4
#: Longest wait (s) for the GPU to signal an event before a synchronization
#: takes over, which raises the error of a command buffer that failed.
_EVENT_WAIT_S = 1.0

#: GPU time of the samples a measurement takes and drops before the first it
#: keeps (ms): enough load to bring an idle GPU to its steady state (~20ms on
#: M4 Max and M5 Max).  Samples, not a feed alone, so that the warm-up loads
#: memory as the candidates do.
_WARM_MS = 40.0

#: Queued GPU work between two synchronizations (ms), well under the ~100ms of
#: uninterrupted load after which the GPU boosts.
_SEGMENT_MS = 40.0
#: Samples the host queues ahead of the GPU (each a few command buffers; a
#: queue holds at most 64 uncompleted ones).
_QUEUED_SAMPLES = 2

#: Timed calls per reading: a reading is the shortest of this many calls in a
#: row.  The feeds add a few microseconds to some calls (an M4 Max read
#: 10-25% of 3.6us calls at 7us), and nothing makes an ordered call read
#: short.
_GROUP = 4
#: Timed calls :func:`do_bench_metal` takes, whatever its ``rep`` budget
#: asks: whole groups.
_MIN_SAMPLES = 4 * _GROUP
_MAX_SAMPLES = 16 * _GROUP
#: Rounds :func:`interleaved_bench_metal` takes (one timed call per candidate
#: per round), whatever its ``repeat`` budget asks.
_MIN_ROUNDS = 2 * _GROUP
_MAX_ROUNDS = 15 * _GROUP

#: Tensors of a timed call the feed binds: Metal's 31 buffer slots, less the
#: feed's own argument.  A callable with more is ordered by an event wait.
_FEED_BINDINGS = 30

#: The feed: every thread runs a dependent chain of ``iters`` integer
#: multiply-adds.  The stores no thread makes keep the chain alive and make
#: the bound buffers ones the kernel may write, which is what orders the call.
_FEED_SOURCE = (
    """
#include <metal_stdlib>
using namespace metal;
kernel void helion_bench_feed("""
    + "".join(f"device uchar* b{i} [[buffer({i})]], " for i in range(_FEED_BINDINGS))
    + f"""constant long& iters [[buffer({_FEED_BINDINGS})]],
                              uint tid [[thread_position_in_grid]]) {{
    uint x = tid;
    for (long i = 0; i < iters; ++i) {{
        x = x * 1664525u + 1013904223u;
    }}
    if (x == 7u && tid == 0xffffffffu) {{
"""
    + "".join(f"        b{i}[0] = uchar(x);\n" for i in range(_FEED_BINDINGS))
    + """    }
}
"""
)
#: Threads of one feed dispatch: several threadgroups on every core of the
#: largest GPUs.
_FEED_THREADS = 1 << 16
_FEED_GROUP = 256
#: Feed iterations per microsecond assumed before any is measured, about an
#: M4 Max's: it sizes the feeds that measure the rate (:meth:`_Feed._calibrate`).
_FEED_ITERS_PER_US = 12.0
#: Back-to-back feeds, of about ``_CALIBRATION_MS`` each, that measure the
#: rate when the feed is built, after feeds that bring the GPU to its steady
#: state: ``_WARM_MS`` of them at twice the rate a first pair measures (an
#: idle GPU runs about twice as slow).
_CALIBRATION_FEEDS = 6
_CALIBRATION_MS = 1.0
#: The rates of the most recent feeds, whose median sizes the feeds; a feed
#: shorter than ``_MIN_TIMED_FEED_MS`` teaches nothing (it mostly reads its
#: dispatch's cost, and learning from it would shorten later feeds further).
_RECENT_RATES = 64
_MIN_TIMED_FEED_MS = 0.1
#: The median rate times this bounds every feed's rate from above once the
#: recent rates have caught up with the GPU's clock, which deciding that a
#: sample was fed needs; a few short spans cannot move the median.
_RATE_MARGIN = 1.25
#: A feed that Metal orders after a call spans less than this fraction of its
#: shortest time only if it ran beside the call: a GPU whose clock rose since
#: the recent rates were measured runs the feed faster than ``_RATE_MARGIN``
#: allows (an M5 ran it 1.5x faster in the samples than when the feed was
#: built), and such spans teach the rate rather than mark the call.  With
#: rates that have caught up, the check sees such a feed that ran beside a
#: call when the overlap cut it below 40% of its time.
_BESIDE_FRACTION = 0.5


class _Feed:
    """The kernel that keeps every core busy for a requested GPU time.

    Its rate (iterations per microsecond) depends on the GPU's cores and
    clock: it is measured when the feed is built and from every pair of
    samples in a row whose order is certain (:meth:`_Session.flush`).
    """

    def __init__(self) -> None:
        self._lib = torch.mps.compile_shader(_FEED_SOURCE)  # type: ignore[attr-defined]
        self.sink = torch.zeros(4, dtype=torch.uint8, device="mps")
        self._rates: collections.deque[float] = collections.deque(maxlen=_RECENT_RATES)
        self._calibrate()

    def _calibrate(self) -> None:
        """Time back-to-back feeds: each event pair spans exactly one."""

        def timed_feeds(iters: int, count: int) -> list[float | None]:
            marks = []
            for _ in range(count + 1):
                self.run(iters)
                mark = _event()
                mark.record()
                marks.append(mark)
            synchronize_device()
            return list(itertools.starmap(_elapsed_ms, itertools.pairwise(marks)))

        iters = math.ceil(_CALIBRATION_MS * 1000 * _FEED_ITERS_PER_US)
        # The first dispatch builds the pipeline, which no feed may time.
        self.run(iters)
        synchronize_device()
        # A first rate from one feed, refined until a feed at it lasts about
        # ``_CALIBRATION_MS``: a feed far shorter reads its dispatch's cost.
        rate = _FEED_ITERS_PER_US
        for _ in range(_CALIBRATION_FEEDS):
            (ms,) = timed_feeds(iters, 1)
            if ms is None:
                continue
            rate = iters / (ms * 1000)
            sized = math.ceil(_CALIBRATION_MS * 1000 * rate)
            if iters / 2 <= sized <= 2 * iters:
                break
            iters = sized
        warm_iters = math.ceil(2 * rate * _WARM_MS * 1000)
        self.run(warm_iters)
        iters = math.ceil(_CALIBRATION_MS * 1000 * rate)
        for ms in timed_feeds(iters, _CALIBRATION_FEEDS):
            self.timed(iters, ms)
        if not self._rates:  # no pair read: keep the first one's rate
            self.timed(iters, iters / (rate * 1000))

    def iters_for(self, ms: float) -> int:
        """Iterations that run about ``ms`` at the recent median rate."""
        return max(1, math.ceil(ms * 1000 * statistics.median(self._rates)))

    def min_ms(self, iters: int) -> float:
        """The shortest a feed of ``iters`` can take."""
        return iters / (1000 * statistics.median(self._rates) * _RATE_MARGIN)

    def run(self, iters: int, tensors: Sequence[torch.Tensor] = ()) -> None:
        """Queue ``iters`` of feed with ``tensors`` bound."""
        bound = [*tensors[:_FEED_BINDINGS]]
        bound += [self.sink] * (_FEED_BINDINGS - len(bound))
        self._lib.helion_bench_feed(
            *bound, iters, threads=_FEED_THREADS, group_size=_FEED_GROUP
        )

    def timed(self, iters: int, ms: float | None) -> None:
        """Learn from a feed of ``iters`` that took ``ms`` on the GPU, unless
        it was too short to read anything but its dispatch's cost."""
        if ms is not None and ms >= _MIN_TIMED_FEED_MS:
            self._rates.append(iters / (ms * 1000))

    def ran_after(self, previous: _Sample, sample: _Sample) -> bool:
        """Whether ``sample``'s feed ran after ``previous``'s call, judged for
        a pair whose candidates share a storage this feed binds
        (:meth:`_Sample.feed_ms`): a span too short for the whole feed, or a
        feed that ended first, shows that the feed ran beside the call.  A
        pair that Metal orders (:meth:`_Sample.follows`) should never
        overlap, so it is marked only under ``_BESIDE_FRACTION`` of the
        feed's shortest time, which a GPU whose clock rose since the rates
        were measured does not reach, and it teaches the feed's rate, a fast
        one included (learning only the spans that reach ``min_ms`` would
        keep the rates of such a GPU).  Any other judged pair may overlap: a
        span under the whole ``min_ms`` marks it, and it teaches nothing."""
        feed_ms = sample.feed_ms(previous)
        if feed_ms is None:
            return True
        follows = sample.follows(previous)
        shortest = self.min_ms(sample.feed_iters)
        if feed_ms < (_BESIDE_FRACTION * shortest if follows else shortest):
            return False
        if follows:
            self.timed(sample.feed_iters, feed_ms)
        return True


@functools.cache
def _feed() -> _Feed:
    return _Feed()


def _tensors_of(fn: Callable[[], object]) -> list[torch.Tensor]:
    """The MPS tensors ``fn`` calls with, one per storage: the arguments of a
    ``functools.partial`` (as the autotuner's call sites pass a candidate),
    and the tensors, partials and sequences of them that a closure holds one
    level down (as its rebenchmark wraps one).  Empty for a callable that
    hides its tensors or holds more than ``_FEED_BINDINGS`` storages, whose
    calls :meth:`_Session._time` orders after their feeds with an event
    wait."""
    found: dict[int, torch.Tensor] = {}

    def visit(obj: object, closures: int) -> None:
        if isinstance(obj, torch.Tensor):
            if obj.device.type == "mps" and obj.numel() > 0:
                found.setdefault(obj.untyped_storage().data_ptr(), obj)
        elif isinstance(obj, functools.partial):
            for value in (*obj.args, *obj.keywords.values()):
                visit(value, closures)
        elif isinstance(obj, (list, tuple)):
            for value in obj:
                visit(value, closures)
        elif closures > 0 and callable(obj):
            for cell in getattr(obj, "__closure__", None) or ():
                try:
                    contents = cell.cell_contents
                except ValueError:  # an empty cell
                    continue
                visit(contents, closures - 1)

    visit(fn, 1)
    return [*found.values()] if len(found) <= _FEED_BINDINGS else []


_aten = torch.ops.aten
#: Operators that launch no GPU work besides views: allocations.
_ALLOCATIONS = frozenset(
    {
        _aten.empty,
        _aten.empty_like,
        _aten.empty_strided,
        _aten.new_empty,
        _aten.new_empty_strided,
        _aten._unsafe_view,
    }
)


def _launches_gpu_work(func: torch._ops.OpOverload) -> bool:
    """Whether ``func`` may launch GPU work on an MPS tensor: any operator but
    a view or an allocation."""
    return not (func.is_view or func.overloadpacket in _ALLOCATIONS)


class _OtherGpuWork(TorchDispatchMode):
    """Notes whether an operator that launches GPU work runs on an MPS tensor
    while active (``found``)."""

    def __init__(self) -> None:
        super().__init__()
        self.found = False

    def __torch_dispatch__(
        self,
        func: torch._ops.OpOverload,
        types: object,
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        out = func(*args, **(kwargs or {}))
        if not self.found and _launches_gpu_work(func):
            self.found = any(
                isinstance(t, torch.Tensor) and t.device.type == "mps"
                for t in tree_leaves((args, kwargs, out))
            )
        return out


def _ordered_by(
    dispatches: Sequence[Sequence[object]], other_work: bool, storages: frozenset[int]
) -> bool:
    """Whether a call that made ``dispatches`` (the arguments each of its
    shaders bound) runs after a feed that binds ``storages``: it made at least
    one, each bound one of those storages, and it ran no other GPU work."""
    return (
        bool(dispatches)
        and not other_work
        and all(
            any(
                isinstance(arg, torch.Tensor)
                and arg.untyped_storage().data_ptr() in storages
                for arg in dispatch
            )
            for dispatch in dispatches
        )
    )


def _storages_bound(dispatches: Sequence[Sequence[object]]) -> frozenset[int]:
    """The storages (data pointers) of the tensors ``dispatches`` bound."""
    return frozenset(
        arg.untyped_storage().data_ptr()
        for dispatch in dispatches
        for arg in dispatch
        if isinstance(arg, torch.Tensor)
    )


def _is_helion_host(obj: object) -> bool:
    """Whether ``obj`` is a host function Helion generated for Metal kernels:
    a plain function whose launches take ``default_metal_launcher``."""
    if not inspect.isfunction(obj):
        return False
    return (obj.__kwdefaults__ or {}).get("_launcher") is default_metal_launcher


#: The autotuner's rebenchmark wrapper (``BaseSearch.rebenchmark``): it calls
#: a partial of a candidate and does host-side bookkeeping only.
_REBENCHMARK_WRAPPER = (
    "helion.autotuner.base_search",
    "make_rebenchmark_callable.<locals>.wrapped",
)


def _helion_call(fn: Callable[[], object]) -> bool:
    """Whether ``fn`` calls a Helion Metal host function and runs nothing else
    on the GPU outside aten operators: the host function, a
    ``functools.partial`` of one (the autotuner's candidates), or the
    autotuner's rebenchmark wrapper of such a partial.  Any other callable
    may launch work nothing here sees (a shader of its own, named anywhere),
    so it gets no proof."""
    # Exact partials only: a subclass's ``__call__`` could launch work of its own.
    if type(fn) is functools.partial:
        return _launches_by_default(fn)
    if _is_helion_host(fn):
        return True
    module, qualname = _REBENCHMARK_WRAPPER
    if getattr(fn, "__module__", None) != module or not getattr(
        fn, "__qualname__", ""
    ).endswith(qualname):
        return False
    for cell in getattr(fn, "__closure__", None) or ():
        try:
            held = cell.cell_contents
        except ValueError:  # an empty cell
            continue
        if type(held) is functools.partial and _launches_by_default(held):
            return True
    return False


def _launches_by_default(member: functools.partial) -> bool:
    """Whether ``member`` partially applies a Helion Metal host function and
    leaves its launches to ``default_metal_launcher`` (a launcher of the
    caller's own could launch a shader nothing here sees)."""
    launcher = member.keywords.get("_launcher", default_metal_launcher)
    return _is_helion_host(member.func) and launcher is default_metal_launcher


def _proven(candidate: _Candidate) -> bool:
    """Whether a call of ``candidate`` runs after a feed that binds its
    tensors: a Helion call (:func:`_helion_call`) whose one call, made while
    the Metal launches record what their shaders bind and
    :class:`_OtherGpuWork` watches its operators, passes :func:`_ordered_by`."""
    if not _helion_call(candidate.fn):
        return False
    with recording_dispatches() as dispatches, _OtherGpuWork() as other:
        candidate.fn()
    return _ordered_by(dispatches, other.found, candidate.storages)


def _event() -> torch.mps.Event:
    return torch.mps.Event(enable_timing=True)


def _wait_for(event: torch.mps.Event) -> None:
    """Wait until the GPU has signaled ``event``, leaving the work queued after
    it in flight; past ``_EVENT_WAIT_S``, synchronize, which raises the error
    of a command buffer that failed before it signaled."""
    deadline = time.perf_counter() + _EVENT_WAIT_S
    while not event.query():
        if time.perf_counter() > deadline:
            synchronize_device()
            return


def _elapsed_ms(start: torch.mps.Event, end: torch.mps.Event) -> float | None:
    """GPU time (ms) from ``start`` to ``end``, or ``None`` when ``end``'s
    command buffer finished first (a call that overlapped its feed)."""
    try:
        ms = start.elapsed_time(end)
    except RuntimeError as err:
        if "was not recorded after start event" not in str(err):
            raise
        return None
    return ms if ms > 0 else None


@dataclasses.dataclass
class _Candidate:
    """One callable under measurement and the plan of its samples."""

    fn: Callable[[], object]
    #: The tensors its feeds bind (:func:`_tensors_of`).
    tensors: list[torch.Tensor] = dataclasses.field(default_factory=list)
    #: GPU time (ms) of the feed ahead of each call.
    feed_ms: float = _MIN_FEED_MS
    #: Probed per-call GPU and host times (ms).
    gpu_ms: float = 0.0
    host_ms: float = 0.0
    #: GPU times (ms) of the samples whose call never waited on the host, and
    #: of those that may have.
    fed: list[float] = dataclasses.field(default_factory=list)
    unfed: list[float] = dataclasses.field(default_factory=list)

    #: The storages of ``tensors``: samples of two candidates that share one
    #: run in the order they were queued.
    storages: frozenset[int] = dataclasses.field(init=False, default=frozenset())
    #: The tensors found in the callable, kept behind the wait for the marker
    #: and the link ahead of each call (:meth:`_Session._time`).
    found: list[torch.Tensor] = dataclasses.field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        self.storages = frozenset(t.untyped_storage().data_ptr() for t in self.tensors)
        self.found = list(self.tensors)

    @property
    def sample_ms(self) -> float:
        """GPU time one sample queues: the feed and the call."""
        return self.feed_ms + self.gpu_ms

    def use_wait(self) -> None:
        """Order this candidate's calls after their feeds by an event wait."""
        self.tensors = []
        self.storages = frozenset()

    def times(self) -> list[float]:
        """The readings: the shortest of each ``_GROUP`` fed samples in a
        row, or of every sample when none was fed (a callable that waits on
        the GPU itself can never run ahead of it, and its samples include that
        wait), or ``inf`` when no sample could be read."""
        samples = self.fed or self.unfed
        if not samples:
            return [math.inf]
        groups = range(0, len(samples) - _GROUP + 1, _GROUP)
        return [min(samples[i : i + _GROUP]) for i in groups] or [min(samples)]


@dataclasses.dataclass
class _Sample:
    """A timed call in flight: ``start`` is signaled at the end of the feed
    ahead of it, ``end`` at the end of the call."""

    candidate: _Candidate
    feed_iters: int
    start: torch.mps.Event
    end: torch.mps.Event
    host_ms: float
    #: Whether the call was ordered after its feed by the tensors the feed
    #: bound (rather than by an event wait).
    bound: bool
    #: Whether every shader of a bound call bound a tensor its feed binds
    #: (:func:`_ordered_by`), decided right after the call so that the
    #: record holds no tensor of the call's.
    ordered: bool = False
    #: The storages a bound call's shaders bound (data pointers only).
    dispatched: frozenset[int] = frozenset()

    def gpu_ms(self) -> float | None:
        """The call's GPU time, or ``None`` when it ended before its feed
        did (a call that reads none of the bound tensors may overlap it)."""
        return _elapsed_ms(self.start, self.end)

    def feed_ms(self, previous: _Sample) -> float | None:
        """GPU time from the end of ``previous``'s call to the end of this
        sample's feed (0 when the feed ended first), when both were bound and
        their candidates share a storage that this feed binds, its command
        buffer queued while the GPU was busy with that call (see
        ``_QUEUED_SAMPLES``; :meth:`_Feed.ran_after` judges it).  ``None``
        for any other pair."""
        if not (self.bound and previous.bound):
            return None
        if not self.candidate.storages & previous.candidate.storages:
            return None
        return _elapsed_ms(previous.end, self.start) or 0.0

    def follows(self, previous: _Sample) -> bool:
        """Whether Metal ran this sample's feed after ``previous``'s call: the
        feed binds a storage the call's shaders bound (a storage the two
        candidates share but the call never bound orders nothing)."""
        return bool(self.candidate.storages & previous.dispatched)


class _Session:
    """GPU-timed samples of one or more candidates in the steady state."""

    def __init__(
        self, fns: Sequence[Callable[[], object]], feed: _Feed | None = None
    ) -> None:
        self.feed = feed or _feed()
        self.candidates = [_Candidate(fn, _tensors_of(fn)) for fn in fns]
        self._pending: list[_Sample] = []
        self._queued_ms = 0.0
        #: Times the session switched to the wait (:meth:`flush`).
        self.switches = 0
        #: What the wait adds to a reading (ms; :meth:`_wait_gap`).
        self.wait_gap: float | None = None

    def _time(self, candidate: _Candidate, feed_iters: int) -> _Sample:
        """Queue a feed of ``feed_iters`` and then one call of ``candidate``."""
        begin = time.perf_counter()
        self.feed.run(feed_iters, candidate.tensors)
        start = _event()
        start.record()
        bound = bool(candidate.tensors)
        if not bound:
            # Nothing ties the call to the feed: the stream waits for the
            # feed, and the call is timed from a marker after the wait, a feed
            # of one iteration per thread.  The GPU idles for the wait (~0.1ms
            # on an M4 Max, ~0.5ms on an M5), as it does between synchronized
            # calls.  Nothing orders the call's command buffer after the
            # marker's either: the call may start first, and the marker, held
            # back behind the call's threads, then ends late (an M5 read a
            # 0.24ms call at 0.16ms).  So a link, another such feed, runs
            # ahead of the call.  The marker and the link both bind the
            # tensors found in the callable, with the sink in any slot left,
            # so Metal orders the link after the marker; and it orders after
            # the link every dispatch of the call in the command encoder they
            # share (whose dispatches run in order, an aten operator's fill
            # among them) or that binds one of those tensors.  Work that does
            # neither (it starts in another command buffer, as after a timing
            # event the callable records, or in another encoder, on tensors
            # the timer did not find) can still start before the marker ends:
            # its time is missed while it overlaps the one-iteration marker,
            # or longer if it holds the marker back behind its threads.
            # ``_wait_gap`` takes the link off.
            start.wait()
            self.feed.run(1, candidate.found)
            start = _event()
            start.record()
            self.feed.run(1, candidate.found)
        dispatches: list[list[object]] = []
        if bound:
            with recording_dispatches() as dispatches:
                candidate.fn()
        else:
            candidate.fn()
        end = _event()
        end.record()
        host_ms = (time.perf_counter() - begin) * 1000
        ordered = bound and _ordered_by(dispatches, False, candidate.storages)
        return _Sample(
            candidate,
            feed_iters,
            start,
            end,
            host_ms,
            bound,
            ordered,
            _storages_bound(dispatches),
        )

    def start(self, warm_ms: float) -> None:
        """Probe every candidate, plan its samples, and warm the GPU up."""
        for candidate in self.candidates:
            if candidate.tensors and not _proven(candidate):
                candidate.use_wait()
            probe = self._time(candidate, self.feed.iters_for(_PROBE_FEED_MS))
            candidate.host_ms = probe.host_ms
            candidate.feed_ms = self._feed_ms_for(probe.host_ms)
            candidate.gpu_ms = probe.gpu_ms() or 0.0
        self._agree()
        # Samples dropped as they come: ``warm_ms`` of steady load, the
        # candidates in turn, synchronized every ``_SEGMENT_MS`` like the
        # samples (it never boosts); they time the feed and check the order
        # of the calls.
        queued_ms = 0.0
        while queued_ms < warm_ms:
            for candidate in self.candidates:
                self.sample(candidate)
                queued_ms += candidate.sample_ms
        self.flush()
        for candidate in self.candidates:
            candidate.fed.clear()
            candidate.unfed.clear()

    def _wait_gap(self) -> float:
        """What the wait adds to a reading (ms), measured the first time a
        reading behind the wait needs it (:meth:`_measure_wait_gap`)."""
        if self.wait_gap is None:
            self.wait_gap = self._measure_wait_gap()
        return self.wait_gap

    def _measure_wait_gap(self) -> float:
        """What the wait adds to a reading (ms), in the steady state.

        One-iteration feeds stand in for calls, each binding only a buffer of
        its own: bound, the feed ahead binds that buffer too, as it binds a
        call's tensors; behind the wait, nothing queued binds it, as nothing
        binds the tensors of a call that reads none of the feed's.  Like the
        readings, each mode keeps the shortest of each ``_GROUP`` samples;
        the gap is the median difference of those, ``_WAIT_GAP_GROUPS`` of
        them (at least 0).  The call behind the wait starts a few
        microseconds after the marker it is timed from (M4 Max)."""
        own = torch.zeros_like(self.feed.sink)
        call = functools.partial(self.feed.run, 1, [own] * _FEED_BINDINGS)
        bound = _Candidate(call, [own])
        waited = _Candidate(call)
        iters = self.feed.iters_for(_MIN_FEED_MS)
        pairs: list[tuple[_Sample, _Sample]] = []
        for _ in range(_WAIT_GAP_GROUPS * _GROUP):
            if pairs:
                _wait_for(pairs[-1][0].end)
            pairs.append((self._time(bound, iters), self._time(waited, iters)))
        synchronize_device()
        spans = [(b.gpu_ms(), w.gpu_ms()) for b, w in pairs]
        gaps = []
        for at in range(0, len(spans), _GROUP):
            group = spans[at : at + _GROUP]
            bound_ms = [b for b, _ in group if b is not None]
            waited_ms = [w for _, w in group if w is not None]
            if bound_ms and waited_ms:
                gaps.append(min(waited_ms) - min(bound_ms))
        return max(0.0, statistics.median(gaps)) if gaps else 0.0

    def _agree(self) -> None:
        """Order every candidate by the wait once any is: the readings of one
        session compare in one mode."""
        if any(not c.tensors for c in self.candidates):
            for candidate in self.candidates:
                candidate.use_wait()

    @staticmethod
    def _feed_ms_for(host_ms: float) -> float:
        return min(
            _MAX_FEED_MS, max(_MIN_FEED_MS, _FEED_MARGIN * host_ms + _COMMIT_SLACK_MS)
        )

    def sample(self, candidate: _Candidate) -> None:
        """Queue one sample of ``candidate``: its feed, then its timed call."""
        if self._pending and self._queued_ms + candidate.sample_ms > _SEGMENT_MS:
            self.flush()
        if len(self._pending) >= _QUEUED_SAMPLES:
            # The host keeps only a few samples ahead of the GPU: far ahead,
            # it would block on the queue's limit of uncompleted command
            # buffers part-way through queueing a sample, and that sample
            # would read as unfed.  Waiting here, before the sample begins,
            # leaves the GPU busy with the samples still queued.
            _wait_for(self._pending[-_QUEUED_SAMPLES].end)
        sample = self._time(candidate, self.feed.iters_for(candidate.feed_ms))
        self._pending.append(sample)
        self._queued_ms += candidate.sample_ms

    def flush(self) -> None:
        """Wait for the queued samples and read them.

        A bound call that ended before its feed, whose shaders bound none of
        the tensors its feed binds this time, or whose next feed ran beside it
        (:meth:`_Feed.ran_after`), was not ordered by those tensors: its
        candidate's readings so far are dropped, and its calls are ordered by
        the wait from now on.
        """
        synchronize_device()
        readings = [sample.gpu_ms() for sample in self._pending]
        unordered: dict[int, _Candidate] = {}
        for previous, sample in itertools.pairwise(self._pending):
            if not self.feed.ran_after(previous, sample):
                unordered[id(previous.candidate)] = previous.candidate
        for sample, gpu_ms in zip(self._pending, readings, strict=True):
            if sample.bound and (gpu_ms is None or not sample.ordered):
                unordered[id(sample.candidate)] = sample.candidate
        for sample, gpu_ms in zip(self._pending, readings, strict=True):
            if id(sample.candidate) not in unordered and gpu_ms is not None:
                self._read(sample, gpu_ms)
        if unordered:
            # The session changes mode as a whole (see ``_agree``).
            unordered = {id(c): c for c in self.candidates}
            self.switches += 1
        for candidate in unordered.values():
            candidate.use_wait()
            candidate.fed.clear()
            candidate.unfed.clear()
        self._pending.clear()
        self._queued_ms = 0.0

    def _read(self, sample: _Sample, gpu_ms: float) -> None:
        """File one sample, whose call ran ``gpu_ms``, as fed or unfed.

        The GPU started the feed no earlier than the host began to encode it,
        and the feed took at least ``min_ms``.  A host that finished encoding
        the call sooner than that after it began had committed it before the
        GPU reached it, so the call never waited on the host.  A call ordered
        by the wait reads net of :meth:`_wait_gap` (at least half its span),
        so that it compares with calls ordered by their feeds' bindings.
        """
        candidate = sample.candidate
        if not sample.bound:
            gpu_ms = max(gpu_ms - self._wait_gap(), gpu_ms / 2)
        if sample.host_ms + _COMMIT_SLACK_MS < self.feed.min_ms(sample.feed_iters):
            candidate.fed.append(gpu_ms)
        else:
            candidate.unfed.append(gpu_ms)
            candidate.feed_ms = max(
                candidate.feed_ms, self._feed_ms_for(sample.host_ms)
            )

    def complete(self, wanted: int) -> None:
        """Sample each candidate again until it has ``wanted`` fed samples, at
        most ``wanted`` more times; again for all of them after a switch to
        the wait, which drops every candidate's readings (it happens once at
        most: then no call is bound)."""
        for _ in range(2):
            switches = self.switches
            for candidate in self.candidates:
                for _ in range(wanted):
                    if len(candidate.fed) >= wanted:
                        break
                    self.sample(candidate)
                    self.flush()
            if self.switches == switches:
                return


#: A sample of :func:`_wall_clock_samples` is the per-call wall time of a
#: batch of back-to-back calls lasting about this long (ms), at most
#: ``_MAX_BATCH_CALLS`` calls.
_BATCH_MS = 10.0
_MAX_BATCH_CALLS = 512


def _batch_ms(fn: Callable[[], object], calls: int) -> float:
    """Wall time (ms) per call of ``calls`` back-to-back calls of ``fn``."""
    synchronize_device()
    begin = time.perf_counter()
    for _ in range(calls):
        fn()
    synchronize_device()
    return (time.perf_counter() - begin) * 1000 / calls


def _calls_per_batch(fn: Callable[[], object]) -> int:
    """Calls of ``fn`` that last about ``_BATCH_MS``: the count doubles until
    a batch lasts a tenth of that, which amortizes its two synchronizations,
    and is then scaled to the target."""
    calls = 1
    while (ms := calls * _batch_ms(fn, calls)) < _BATCH_MS / 10:
        if calls >= _MAX_BATCH_CALLS:
            break
        calls *= 2
    return max(1, min(_MAX_BATCH_CALLS, round(calls * _BATCH_MS / max(ms, 1e-6))))


def _wall_clock_samples(
    fns: Sequence[Callable[[], object]],
    warm_ms: float,
    rounds_for: Callable[[float, int], int],
) -> list[list[float]]:
    """Per-call wall times (ms) of batches of back-to-back calls of each of
    ``fns``, one batch of each per round, after at least ``warm_ms`` of
    batches; the rounds are ``rounds_for`` the wall time (ms) of one and the
    calls of the largest batch.  For PyTorch before 2.15, whose MPS event
    timestamps are not the GPU's: a batch reads the host's dispatch rate
    wherever that is slower than the GPU."""
    calls = [_calls_per_batch(fn) for fn in fns]
    warm_until = time.perf_counter() + warm_ms / 1000
    while True:
        batch_ms = [n * _batch_ms(fn, n) for fn, n in zip(fns, calls, strict=True)]
        if time.perf_counter() >= warm_until:
            break
    samples: list[list[float]] = [[] for _ in fns]
    for r in range(rounds_for(sum(batch_ms), max(calls))):
        shift = r % len(fns)
        for i in [*range(shift, len(fns)), *range(shift)]:
            samples[i].append(_batch_ms(fns[i], calls[i]))
    return samples


def _samples_for(rep: float, sample_ms: float) -> int:
    """Samples that spend about ``rep`` ms of GPU time, each ``sample_ms``,
    within ``_MIN_SAMPLES`` to ``_MAX_SAMPLES``, in whole groups."""
    samples = _GROUP * math.ceil(rep / max(_GROUP * sample_ms, 1e-6))
    return max(_MIN_SAMPLES, min(_MAX_SAMPLES, samples))


def _rounds_for(repeat: int, round_ms: float, max_total_ms: float | None) -> int:
    """Rounds for a budget of ``repeat`` calls per candidate, and of
    ``max_total_ms`` ms of GPU time where given, each round ``round_ms``,
    within ``_MIN_ROUNDS`` to ``_MAX_ROUNDS``."""
    rounds = repeat
    if max_total_ms is not None:
        rounds = min(rounds, int(max_total_ms / max(round_ms, 1e-6)))
    return max(_MIN_ROUNDS, min(_MAX_ROUNDS, rounds))


def do_bench_metal(
    fn: Callable[[], Any],
    warmup: int = 25,
    rep: int = 100,
    grad_to_none: object = None,
    quantiles: list[float] | None = None,
    return_mode: str = "median",
    process_group_name: str | None = None,
    *,
    default_cudagraph: bool = False,  # accepted for API symmetry
) -> float | tuple[float, ...]:
    """GPU time (ms) of one call of ``fn`` on MPS, in the steady clock state:
    ``return_mode`` (or ``quantiles``) of its readings (``_Candidate.times``).

    ``warmup`` and ``rep`` are millisecond budgets, as in the shared
    benchmarks: the warm-up lasts at least ``warmup`` ms of GPU time, and the
    samples (each a feed and a call) about ``rep`` ms of it, within
    ``_MIN_SAMPLES`` to ``_MAX_SAMPLES`` samples.  Before PyTorch 2.15 the
    samples are batches timed on the wall clock (:func:`_wall_clock_samples`),
    under the same budgets.
    """
    assert return_mode in ["min", "max", "mean", "median", "all"]
    if not _GPU_EVENT_TIMESTAMPS:
        (times,) = _wall_clock_samples(
            [fn],
            max(_WARM_MS, warmup),
            lambda batch_ms, calls: max(
                _MIN_SAMPLES, min(_MAX_SAMPLES, math.ceil(rep / batch_ms))
            ),
        )
        return _summarize_statistics_fallback(times, quantiles, return_mode)
    session = _Session([fn])
    session.start(max(_WARM_MS, warmup))
    (candidate,) = session.candidates
    samples = _samples_for(rep, candidate.sample_ms)
    for _ in range(samples):
        session.sample(candidate)
    session.flush()
    session.complete(max(1, samples // 2))
    return _summarize_statistics_fallback(candidate.times(), quantiles, return_mode)


def interleaved_bench_metal(
    fns: list[Callable[[], object]],
    *,
    repeat: int,
    desc: str | None = None,
    default_cudagraph: bool = False,  # accepted for API symmetry
    max_total_ms: float | None = None,
) -> list[float]:
    """Interleaved counterpart of :func:`do_bench_metal`: the median reading
    of the GPU time (ms) of one call of each of ``fns``.

    Each round takes one sample of every candidate, starting one candidate
    later than the round before, so slow drift (heat, other GPU work) and
    the position in a round are common to all of them.

    ``repeat`` is a budget in calls, as in the shared benchmarks (one call per
    candidate per round; before PyTorch 2.15, a batch of calls, so that the
    rounds are ``repeat`` over the calls of the largest batch), within
    ``_MIN_ROUNDS`` to ``_MAX_ROUNDS`` rounds.
    ``max_total_ms`` caps the GPU time of the rounds (the caller,
    ``BaseSearch.rebenchmark``, keeps the pass near the budget of the
    sequential windows it replaced).
    """
    if not fns:
        return []
    if not _GPU_EVENT_TIMESTAMPS:
        samples = _wall_clock_samples(
            fns,
            _WARM_MS,
            lambda round_ms, calls: _rounds_for(
                repeat // calls, round_ms, max_total_ms
            ),
        )
        return [statistics.median(times) for times in samples]
    session = _Session(fns)
    session.start(_WARM_MS)
    candidates = session.candidates
    rounds = _rounds_for(repeat, sum(c.sample_ms for c in candidates), max_total_ms)
    iterator = iter_with_progress(
        range(rounds), total=rounds, description=desc, enabled=desc is not None
    )
    for r in iterator:
        shift = r % len(candidates)
        for candidate in [*candidates[shift:], *candidates[:shift]]:
            session.sample(candidate)
    session.flush()
    session.complete(max(1, rounds // 2))
    return [statistics.median(c.times()) for c in candidates]
